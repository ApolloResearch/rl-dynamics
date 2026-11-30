from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol
from urllib.parse import urlparse

import structlog
from pydantic import BaseModel, PrivateAttr, ValidationError

from rl_diversity_toy_companies.common.types import StrSequence
from rl_diversity_toy_companies.rl.grpo import MetadataValue
from rl_diversity_toy_companies.rl.utils import (
    atomic_write_text as _atomic_write_text,
)
from rl_diversity_toy_companies.rl.utils import (
    sha256_file as _sha256_file,
)

logger = structlog.get_logger(__name__)


def _read_positive_int_env(name: str, default_value: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default_value
    value = int(raw_value)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


HIDDEN_SKILL_GAP_RUN_ARTIFACTS_S3_DIR = "run"
HIDDEN_SKILL_GAP_GRADIENTS_S3_DIR = "gradients"
HIDDEN_SKILL_GAP_RUN_RESERVATION_MARKER = "_run_reserved.json"
RUN_ARTIFACT_SYNC_FILES = (
    "config.yaml",
    "metrics.jsonl",
    "eval_metrics.jsonl",
    "kl_metrics.jsonl",
    "trajectory.png",
)
RUN_ARTIFACT_SYNC_DIRS = (
    "checkpoints",
    "json_files",
    "log_files",
    "gradient_vectors",
    "realized_updates",
)
HIDDEN_SKILL_GAP_STEP_UPLOAD_MARKER = "hidden_skill_gap_step_uploaded.flag"
# 32 workers comfortably outpace shard production (~0.4 shards/s at ~3-6 s per 260 MB put) while
# halving the aws-cli subprocess load and S3 put-storm throttle risk of the earlier 64 default.
HIDDEN_SKILL_GAP_S3_UPLOAD_WORKERS = _read_positive_int_env("HIDDEN_SKILL_GAP_S3_UPLOAD_WORKERS", 32)
HIDDEN_SKILL_GAP_S3_MAX_PENDING_UPLOADS = _read_positive_int_env("HIDDEN_SKILL_GAP_S3_MAX_PENDING_UPLOADS", 256)
HIDDEN_SKILL_GAP_S3_MAX_PENDING_UPLOAD_BYTES = (
    _read_positive_int_env("HIDDEN_SKILL_GAP_S3_MAX_PENDING_UPLOAD_GIB", 64) * 1024**3
)
HIDDEN_SKILL_GAP_S3_UPLOAD_MAX_ATTEMPTS = 8
HIDDEN_SKILL_GAP_S3_UPLOAD_RETRY_BASE_SECONDS = 5.0
HIDDEN_SKILL_GAP_S3_UPLOAD_RETRY_MAX_SECONDS = 120.0
HIDDEN_SKILL_GAP_S3_UPLOAD_TIMEOUT_SECONDS = _read_positive_int_env("HIDDEN_SKILL_GAP_S3_UPLOAD_TIMEOUT_SECONDS", 900)
HIDDEN_SKILL_GAP_S3_HEAD_MAX_ATTEMPTS = 12
HIDDEN_SKILL_GAP_S3_HEAD_RETRY_BASE_SECONDS = 5.0
HIDDEN_SKILL_GAP_S3_HEAD_RETRY_MAX_SECONDS = 120.0
HIDDEN_SKILL_GAP_S3_HEAD_TIMEOUT_SECONDS = _read_positive_int_env("HIDDEN_SKILL_GAP_S3_HEAD_TIMEOUT_SECONDS", 180)
HIDDEN_SKILL_GAP_S3_LIST_MAX_ATTEMPTS = 5
HIDDEN_SKILL_GAP_S3_LIST_RETRY_BASE_SECONDS = 2.0
HIDDEN_SKILL_GAP_S3_LIST_RETRY_MAX_SECONDS = 60.0
HIDDEN_SKILL_GAP_S3_LIST_TIMEOUT_SECONDS = _read_positive_int_env("HIDDEN_SKILL_GAP_S3_LIST_TIMEOUT_SECONDS", 180)
HIDDEN_SKILL_GAP_S3_SYNC_TIMEOUT_SECONDS = _read_positive_int_env("HIDDEN_SKILL_GAP_S3_SYNC_TIMEOUT_SECONDS", 1800)
HIDDEN_SKILL_GAP_S3_BACKPRESSURE_LOG_INTERVAL_SECONDS = 30.0
HIDDEN_SKILL_GAP_STEP_UPLOAD_RELATIVE_PATHS = (
    "summary.json",
    "manifest.json",
    "done.flag",
    "grad_p_readout.pt",
    "actual_update.pt",
    "readout_probability_weights.jsonl",
    "readout_q_values.jsonl",
    "per_rollout_gradients/readout/manifest.jsonl",
    "group_terms.jsonl",
    "train_q_values.jsonl",
    "per_rollout_gradients/train/manifest.jsonl",
)


class HiddenSkillGapS3Config(Protocol):
    run_dir: Path
    hidden_skill_gap_diagnostics: bool
    s3_base_path: str | None
    wandb_run_name: str | None


class S3UploadedObjectMetadata(BaseModel):
    relative_path: str
    s3_uri: str
    size_bytes: int
    s3_etag: str | None = None
    s3_checksum_sha256: str | None = None


class S3ListedObjectMetadata(BaseModel):
    object_key: str
    size_bytes: int
    s3_etag: str | None = None
    s3_checksum_sha256: str | None = None


class HiddenSkillGapS3UploadManifest(BaseModel):
    s3_uri: str
    uploaded_at: str
    artifact_scope: Literal["hidden_skill_gap_step"] = "hidden_skill_gap_step"
    objects: list[S3UploadedObjectMetadata]


class HiddenSkillGapStepManifestArtifact(BaseModel):
    relative_path: str
    s3_key: str
    s3_uri: str


class HiddenSkillGapStepCheckpointIds(BaseModel):
    train_rollout: str
    readout: str
    optimizer_update_input: str
    # The runbook requires recording checkpoint ids before AND after the optimizer step; the
    # post-update weights are reconstructable as checkpoint step_{t+1} (or via actual_update.pt).
    post_update: str
    checkpoint_path: str


class HiddenSkillGapStepManifest(BaseModel):
    schema_version: int = 1
    artifact_scope: Literal["hidden_skill_gap_step"] = "hidden_skill_gap_step"
    step: int
    phase: str
    summary_file: str = "summary.json"
    expected_train_rollouts: int
    expected_readout_rollouts: int
    readout_config_id: str
    readout_config_path: str
    checkpoint_ids: HiddenSkillGapStepCheckpointIds
    grad_p_readout_gradient_convention: Literal["score_function"] = "score_function"
    artifacts: list[HiddenSkillGapStepManifestArtifact]


class LocalGradientShardCleanupResult(BaseModel):
    deleted_file_count: int
    deleted_size_bytes: int


class GradientShardManifestMetadata(BaseModel):
    relative_path: str
    size_bytes: int
    # None only for streaming submissions: the upload worker computes the hash off the GPU-loop
    # thread and the archive manifest is backfilled from the verified upload metadata afterwards.
    sha256: str | None


class HiddenSkillGapGradientShardStreamingUploader(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    step_dir: Path
    step_s3_uri: str
    max_workers: int

    _executor: concurrent.futures.ThreadPoolExecutor = PrivateAttr()
    _futures: list[concurrent.futures.Future[S3UploadedObjectMetadata]] = PrivateAttr(default_factory=list)
    _pending_upload_sizes_by_future: dict[concurrent.futures.Future[S3UploadedObjectMetadata], int] = PrivateAttr(
        default_factory=dict
    )
    _pending_upload_bytes: int = PrivateAttr(default=0)
    _uploaded_objects: list[S3UploadedObjectMetadata] = PrivateAttr(default_factory=list)
    _last_backpressure_log_time: float = PrivateAttr(default=0.0)
    _is_closed: bool = PrivateAttr(default=False)

    def model_post_init(self, __context: object) -> None:
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers)

    def submit(self, local_file: Path, row: Mapping[str, MetadataValue]) -> None:
        if self._is_closed:
            raise RuntimeError("Cannot submit gradient shard upload after uploader is closed")
        metadata = _gradient_shard_metadata_from_streaming_row(
            step_dir=self.step_dir,
            local_file=local_file,
            row=row,
        )
        bucket, key_prefix = _parse_s3_uri(self.step_s3_uri)
        object_key = _s3_object_key_for_relative_path(
            key_prefix=key_prefix,
            relative_path=Path(metadata.relative_path),
        )
        self._wait_for_upload_capacity(next_upload_size_bytes=metadata.size_bytes)
        future = self._executor.submit(
            _put_file_to_s3_with_sha256,
            local_file,
            bucket,
            object_key,
            metadata.relative_path,
            metadata.sha256,
            metadata.size_bytes,
            True,
        )
        self._futures.append(future)
        self._pending_upload_sizes_by_future[future] = metadata.size_bytes
        self._pending_upload_bytes += metadata.size_bytes

    def wait(self) -> list[S3UploadedObjectMetadata]:
        while self._futures:
            self._wait_for_at_least_one_upload()
        return sorted(self._uploaded_objects, key=lambda uploaded_object: uploaded_object.relative_path)

    def close(self) -> None:
        if self._is_closed:
            return
        self._is_closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _wait_for_upload_capacity(self, next_upload_size_bytes: int) -> None:
        self._drain_completed_uploads()
        while self._would_exceed_pending_upload_limits(next_upload_size_bytes):
            self._log_upload_backpressure(next_upload_size_bytes)
            self._wait_for_at_least_one_upload()

    def _would_exceed_pending_upload_limits(self, next_upload_size_bytes: int) -> bool:
        if not self._futures:
            return False
        has_too_many_pending_uploads = len(self._futures) >= HIDDEN_SKILL_GAP_S3_MAX_PENDING_UPLOADS
        has_too_many_pending_bytes = (
            self._pending_upload_bytes + next_upload_size_bytes > HIDDEN_SKILL_GAP_S3_MAX_PENDING_UPLOAD_BYTES
        )
        return has_too_many_pending_uploads or has_too_many_pending_bytes

    def _drain_completed_uploads(self) -> None:
        completed_futures = {future for future in self._futures if future.done()}
        if completed_futures:
            self._collect_completed_uploads(completed_futures)

    def _wait_for_at_least_one_upload(self) -> None:
        completed_futures, _ = concurrent.futures.wait(
            self._futures,
            return_when=concurrent.futures.FIRST_COMPLETED,
        )
        self._collect_completed_uploads(completed_futures)

    def _collect_completed_uploads(
        self,
        completed_futures: set[concurrent.futures.Future[S3UploadedObjectMetadata]],
    ) -> None:
        for future in completed_futures:
            self._futures.remove(future)
            self._pending_upload_bytes -= self._pending_upload_sizes_by_future.pop(future)
            self._uploaded_objects.append(future.result())

    def _log_upload_backpressure(self, next_upload_size_bytes: int) -> None:
        now = time.monotonic()
        if now - self._last_backpressure_log_time < HIDDEN_SKILL_GAP_S3_BACKPRESSURE_LOG_INTERVAL_SECONDS:
            return
        self._last_backpressure_log_time = now
        logger.warning(
            "hidden_skill_gap_s3_upload_backpressure_waiting",
            pending_upload_count=len(self._futures),
            pending_upload_gib=self._pending_upload_bytes / 1024**3,
            next_upload_size_bytes=next_upload_size_bytes,
            max_pending_uploads=HIDDEN_SKILL_GAP_S3_MAX_PENDING_UPLOADS,
            max_pending_upload_gib=HIDDEN_SKILL_GAP_S3_MAX_PENDING_UPLOAD_BYTES / 1024**3,
        )


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise TypeError(f"Expected JSON object at {path}:{line_number}, got {type(payload).__name__}")
        rows.append(payload)
    return rows


def _hidden_skill_gap_step_manifest_artifacts(
    config: HiddenSkillGapS3Config,
    step_s3_key: str,
) -> list[HiddenSkillGapStepManifestArtifact]:
    step_s3_uri = _hidden_skill_gap_step_s3_uri(config=config, step_s3_key=step_s3_key)
    _, step_s3_key_prefix = _parse_s3_uri(step_s3_uri)
    return [
        HiddenSkillGapStepManifestArtifact(
            relative_path=relative_path,
            s3_key=f"{step_s3_key_prefix.rstrip('/')}/{relative_path}",
            s3_uri=_join_s3_uri(step_s3_uri, relative_path),
        )
        for relative_path in HIDDEN_SKILL_GAP_STEP_UPLOAD_RELATIVE_PATHS
    ]


def _maybe_sync_run_artifacts_to_s3(config: HiddenSkillGapS3Config) -> None:
    if not _should_sync_run_artifacts_to_s3(config):
        return
    run_artifact_s3_uri = _hidden_skill_gap_run_artifact_s3_uri(config)
    for filename in RUN_ARTIFACT_SYNC_FILES:
        local_path = config.run_dir / filename
        if local_path.exists():
            _copy_file_to_s3(local_path=local_path, s3_uri=_join_s3_uri(run_artifact_s3_uri, filename))
    for dirname in RUN_ARTIFACT_SYNC_DIRS:
        local_path = config.run_dir / dirname
        if local_path.exists():
            _sync_directory_to_s3(local_dir=local_path, s3_uri=_join_s3_uri(run_artifact_s3_uri, dirname))


def _should_sync_run_artifacts_to_s3(config: HiddenSkillGapS3Config) -> bool:
    return config.hidden_skill_gap_diagnostics and config.s3_base_path is not None


def _maybe_upload_run_marker_to_s3(config: HiddenSkillGapS3Config, marker_name: str) -> None:
    if not _should_sync_run_artifacts_to_s3(config):
        return
    marker_path = config.run_dir / marker_name
    _copy_file_to_s3(
        local_path=marker_path, s3_uri=_join_s3_uri(_hidden_skill_gap_run_artifact_s3_uri(config), marker_name)
    )


def _maybe_sync_failed_run_artifacts_to_s3(config: HiddenSkillGapS3Config, marker_name: str) -> None:
    if not _should_sync_run_artifacts_to_s3(config):
        return
    try:
        _maybe_sync_run_artifacts_to_s3(config)
        _maybe_upload_run_marker_to_s3(config, marker_name)
    except Exception as error:
        logger.warning("failed_run_artifact_sync_failed", error=str(error), exc_info=True)


def _reserve_hidden_skill_gap_s3_root(config: HiddenSkillGapS3Config) -> None:
    if not _should_sync_run_artifacts_to_s3(config):
        return
    if config.s3_base_path is None:
        raise ValueError("s3_base_path is required for hidden skill gap run S3 reservation")
    if _s3_prefix_has_objects_at_uri(config.s3_base_path):
        if _existing_hidden_skill_gap_s3_root_reservation_matches(config):
            logger.info("hidden_skill_gap_s3_root_already_reserved", s3_base_path=config.s3_base_path)
            return
        raise RuntimeError(
            "Refusing to start hidden-skill-gap diagnostics because the S3 run root is non-empty and its "
            f"reservation marker does not match this run: {config.s3_base_path}. This means the s3_base_path "
            "is being reused by a different run (run_id mismatch) — pick a fresh run-specific s3_base_path. "
            "Do NOT delete the existing prefix: it may hold another run's archived gradient shards."
        )
    marker_path = config.run_dir / HIDDEN_SKILL_GAP_RUN_RESERVATION_MARKER
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        marker_path,
        json.dumps(
            {
                "artifact_scope": "hidden_skill_gap_run_root",
                "reserved_at": datetime.now(UTC).isoformat(),
                "run_id": _hidden_skill_gap_run_id(config),
                "s3_base_path": config.s3_base_path,
            },
            sort_keys=True,
        )
        + "\n",
    )
    _copy_file_to_s3(
        local_path=marker_path,
        s3_uri=_join_s3_uri(config.s3_base_path, HIDDEN_SKILL_GAP_RUN_RESERVATION_MARKER),
    )


def _existing_hidden_skill_gap_s3_root_reservation_matches(config: HiddenSkillGapS3Config) -> bool:
    if config.s3_base_path is None:
        raise ValueError("s3_base_path is required for hidden skill gap run S3 reservation")
    marker_path = config.run_dir / HIDDEN_SKILL_GAP_RUN_RESERVATION_MARKER
    if marker_path.is_file():
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if not isinstance(marker, Mapping):
            raise TypeError(f"Expected {marker_path} to contain a JSON object, got {type(marker).__name__}")
        if not _reservation_marker_matches_run(marker, config):
            return False
        remote_marker_uri = _join_s3_uri(config.s3_base_path, HIDDEN_SKILL_GAP_RUN_RESERVATION_MARKER)
        try:
            remote_marker = _head_s3_uri(remote_marker_uri)
        except subprocess.CalledProcessError:
            return False
        return _get_s3_content_length(remote_marker) == marker_path.stat().st_size
    # Fresh-pod resume: the run dir was restored from S3 (or rebuilt from checkpoints) and the
    # local marker never existed here. The remote marker at the run root is the authority — if its
    # run_id/s3_base_path match this run, recreate the local marker and accept the reservation.
    remote_marker_text = _read_remote_reservation_marker_text(config)
    if remote_marker_text is None:
        return False
    remote_marker = json.loads(remote_marker_text)
    if not isinstance(remote_marker, Mapping):
        raise TypeError(
            f"Expected remote reservation marker to contain a JSON object, got {type(remote_marker).__name__}"
        )
    if not _reservation_marker_matches_run(remote_marker, config):
        return False
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(marker_path, remote_marker_text)
    logger.info("hidden_skill_gap_s3_root_reservation_restored_from_remote", s3_base_path=config.s3_base_path)
    return True


def _reservation_marker_matches_run(marker: Mapping[str, object], config: HiddenSkillGapS3Config) -> bool:
    if marker.get("artifact_scope") != "hidden_skill_gap_run_root":
        return False
    if marker.get("s3_base_path") != config.s3_base_path:
        return False
    marker_run_id = marker.get("run_id")
    return marker_run_id is None or marker_run_id == _hidden_skill_gap_run_id(config)


def _read_remote_reservation_marker_text(config: HiddenSkillGapS3Config) -> str | None:
    if config.s3_base_path is None:
        raise ValueError("s3_base_path is required for hidden skill gap run S3 reservation")
    remote_marker_uri = _join_s3_uri(config.s3_base_path, HIDDEN_SKILL_GAP_RUN_RESERVATION_MARKER)
    try:
        result = _run_aws_cli_with_retries(
            command=["aws", "s3", "cp", remote_marker_uri, "-", "--only-show-errors"],
            timeout_seconds=HIDDEN_SKILL_GAP_S3_HEAD_TIMEOUT_SECONDS,
            max_attempts=HIDDEN_SKILL_GAP_S3_LIST_MAX_ATTEMPTS,
            retry_base_seconds=HIDDEN_SKILL_GAP_S3_LIST_RETRY_BASE_SECONDS,
            retry_max_seconds=HIDDEN_SKILL_GAP_S3_LIST_RETRY_MAX_SECONDS,
            log_event="hidden_skill_gap_s3_reservation_marker_read_failed",
            is_permanent_failure=_s3_not_found_stderr,
        )
    except subprocess.CalledProcessError as error:
        stderr = error.stderr if isinstance(error.stderr, str) else ""
        if _is_s3_not_found_message(stderr):
            return None
        raise
    return result.stdout


def _delete_stale_run_markers_from_s3(config: HiddenSkillGapS3Config, marker_names: StrSequence) -> None:
    # Mirrors _delete_stale_run_markers on the local run dir: a starting/resuming run is neither
    # complete nor failed, so remote terminal markers from a previous attempt must not survive it
    # (a stale run_failed.flag would otherwise sit beside run_complete.flag after a successful
    # resume and fail verification). `aws s3 rm` on a missing key succeeds, so this is idempotent.
    if not _should_sync_run_artifacts_to_s3(config):
        return
    for marker_name in marker_names:
        marker_uri = _join_s3_uri(_hidden_skill_gap_run_artifact_s3_uri(config), marker_name)
        _run_aws_cli_with_retries(
            command=["aws", "s3", "rm", marker_uri, "--only-show-errors"],
            timeout_seconds=HIDDEN_SKILL_GAP_S3_HEAD_TIMEOUT_SECONDS,
            max_attempts=HIDDEN_SKILL_GAP_S3_LIST_MAX_ATTEMPTS,
            retry_base_seconds=HIDDEN_SKILL_GAP_S3_LIST_RETRY_BASE_SECONDS,
            retry_max_seconds=HIDDEN_SKILL_GAP_S3_LIST_RETRY_MAX_SECONDS,
            log_event="hidden_skill_gap_s3_stale_marker_delete_failed",
        )
    logger.info("cleared_stale_remote_run_markers", marker_names=list(marker_names))


def _hidden_skill_gap_run_id(config: HiddenSkillGapS3Config) -> str:
    if config.wandb_run_name is not None:
        return config.wandb_run_name
    return config.run_dir.name


def _copy_file_to_s3(local_path: Path, s3_uri: str) -> None:
    _run_aws_cli_with_retries(
        command=["aws", "s3", "cp", str(local_path), s3_uri, "--only-show-errors"],
        timeout_seconds=HIDDEN_SKILL_GAP_S3_SYNC_TIMEOUT_SECONDS,
        max_attempts=HIDDEN_SKILL_GAP_S3_LIST_MAX_ATTEMPTS,
        retry_base_seconds=HIDDEN_SKILL_GAP_S3_LIST_RETRY_BASE_SECONDS,
        retry_max_seconds=HIDDEN_SKILL_GAP_S3_LIST_RETRY_MAX_SECONDS,
        log_event="hidden_skill_gap_s3_cp_failed",
    )


def _sync_directory_to_s3(local_dir: Path, s3_uri: str) -> None:
    # sync is incremental, so a retry after a transient failure only re-uploads what is missing —
    # without this, one blip in the final root sync flips a completed run into the failure path.
    _run_aws_cli_with_retries(
        command=["aws", "s3", "sync", str(local_dir), s3_uri, "--only-show-errors", "--checksum-algorithm", "SHA256"],
        timeout_seconds=HIDDEN_SKILL_GAP_S3_SYNC_TIMEOUT_SECONDS,
        max_attempts=HIDDEN_SKILL_GAP_S3_LIST_MAX_ATTEMPTS,
        retry_base_seconds=HIDDEN_SKILL_GAP_S3_LIST_RETRY_BASE_SECONDS,
        retry_max_seconds=HIDDEN_SKILL_GAP_S3_LIST_RETRY_MAX_SECONDS,
        log_event="hidden_skill_gap_s3_sync_failed",
    )


def _raise_if_aws_cli_missing() -> None:
    if shutil.which("aws") is None:
        raise FileNotFoundError("aws CLI is required for hidden-skill-gap S3 uploads")


def _run_aws_cli_with_timeout(command: StrSequence, timeout_seconds: int) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, check=False, capture_output=True, text=True, timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(
            args=command,
            returncode=124,
            stdout=_timeout_output_to_text(exc.stdout),
            stderr=_timeout_stderr(timeout_seconds=timeout_seconds, stderr=exc.stderr),
        )


def _timeout_output_to_text(output: str | bytes | None) -> str:
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    return output.decode("utf-8", errors="replace")


def _timeout_stderr(timeout_seconds: int, stderr: str | bytes | None) -> str:
    stderr_text = _timeout_output_to_text(stderr)
    timeout_message = f"AWS CLI command timed out after {timeout_seconds} seconds"
    if not stderr_text:
        return timeout_message
    return f"{timeout_message}\n{stderr_text}"


def _s3_not_found_stderr(result: subprocess.CompletedProcess[str]) -> bool:
    return _is_s3_not_found_message(result.stderr)


def _is_s3_not_found_message(stderr: str) -> bool:
    return "(404)" in stderr or "(NoSuchKey)" in stderr or "Not Found" in stderr or "does not exist" in stderr


def _run_aws_cli_with_retries(
    command: StrSequence,
    timeout_seconds: int,
    max_attempts: int,
    retry_base_seconds: float,
    retry_max_seconds: float,
    log_event: str,
    is_permanent_failure: Callable[[subprocess.CompletedProcess[str]], bool] | None = None,
) -> subprocess.CompletedProcess[str]:
    _raise_if_aws_cli_missing()
    for attempt in range(1, max_attempts + 1):
        result = _run_aws_cli_with_timeout(command=command, timeout_seconds=timeout_seconds)
        if result.returncode == 0:
            return result
        is_permanent = is_permanent_failure is not None and is_permanent_failure(result)
        logger.warning(
            log_event,
            command=list(command)[:3],
            attempt=attempt,
            max_attempts=max_attempts,
            returncode=result.returncode,
            is_permanent_failure=is_permanent,
            stderr=result.stderr[-4000:],
        )
        if is_permanent or attempt == max_attempts:
            raise subprocess.CalledProcessError(
                returncode=result.returncode,
                cmd=list(command),
                output=result.stdout,
                stderr=result.stderr,
            )
        _sleep_before_s3_retry(attempt=attempt, base_seconds=retry_base_seconds, max_seconds=retry_max_seconds)
    raise RuntimeError("AWS CLI retry loop exited without returning or raising")


def _join_s3_uri(base_uri: str, *parts: str) -> str:
    _parse_s3_uri(base_uri)
    suffix = "/".join(part.strip("/") for part in parts if part)
    if not suffix:
        return base_uri.rstrip("/")
    return f"{base_uri.rstrip('/')}/{suffix}"


def _hidden_skill_gap_step_s3_uri(config: HiddenSkillGapS3Config, step_s3_key: str) -> str:
    return _join_s3_uri(_hidden_skill_gap_gradients_s3_uri(config), step_s3_key)


def _hidden_skill_gap_run_artifact_s3_uri(config: HiddenSkillGapS3Config) -> str:
    if config.s3_base_path is None:
        raise ValueError("s3_base_path is required for hidden skill gap run artifact upload")
    return _join_s3_uri(config.s3_base_path, HIDDEN_SKILL_GAP_RUN_ARTIFACTS_S3_DIR)


def _hidden_skill_gap_gradients_s3_uri(config: HiddenSkillGapS3Config) -> str:
    if config.s3_base_path is None:
        raise ValueError("s3_base_path is required for hidden skill gap gradient upload")
    return _join_s3_uri(config.s3_base_path, HIDDEN_SKILL_GAP_GRADIENTS_S3_DIR)


def _make_hidden_skill_gap_gradient_shard_streaming_uploader(
    config: HiddenSkillGapS3Config,
    step_dir: Path,
    step_s3_key: str,
) -> HiddenSkillGapGradientShardStreamingUploader:
    step_s3_uri = _hidden_skill_gap_step_s3_uri(config=config, step_s3_key=step_s3_key)
    if _s3_prefix_has_objects_at_uri(step_s3_uri):
        # Reaching this factory means the step is being (re-)run, so any objects already under the
        # step prefix come from a previous attempt whose optimizer update never reached a saved
        # checkpoint (otherwise resume would have started at a later step). Mixing two attempts'
        # shards would corrupt the archive, so the orphaned attempt is deleted and the step
        # re-archived from scratch. Before this reconcile, resume was bricked here: every retry
        # refused the non-empty prefix until someone ran `aws s3 rm --recursive` by hand.
        logger.warning("hidden_skill_gap_deleting_orphaned_step_prefix", step_s3_uri=step_s3_uri)
        _delete_s3_prefix_objects(step_s3_uri)
    return HiddenSkillGapGradientShardStreamingUploader(
        step_dir=step_dir,
        step_s3_uri=step_s3_uri,
        max_workers=HIDDEN_SKILL_GAP_S3_UPLOAD_WORKERS,
    )


def _delete_s3_prefix_objects(s3_uri: str) -> None:
    _run_aws_cli_with_retries(
        command=["aws", "s3", "rm", f"{s3_uri.rstrip('/')}/", "--recursive", "--only-show-errors"],
        timeout_seconds=HIDDEN_SKILL_GAP_S3_SYNC_TIMEOUT_SECONDS,
        max_attempts=HIDDEN_SKILL_GAP_S3_LIST_MAX_ATTEMPTS,
        retry_base_seconds=HIDDEN_SKILL_GAP_S3_LIST_RETRY_BASE_SECONDS,
        retry_max_seconds=HIDDEN_SKILL_GAP_S3_LIST_RETRY_MAX_SECONDS,
        log_event="hidden_skill_gap_s3_delete_prefix_failed",
    )


def _maybe_upload_hidden_skill_gap_step(
    config: HiddenSkillGapS3Config,
    step_dir: Path,
    step_s3_key: str,
    preverified_gradient_uploads: Sequence[S3UploadedObjectMetadata],
) -> None:
    total_start = time.perf_counter()
    step_s3_uri = _hidden_skill_gap_step_s3_uri(config=config, step_s3_key=step_s3_key)
    if _s3_prefix_has_objects_at_uri(step_s3_uri):
        mismatch_reason = _existing_hidden_skill_gap_step_upload_mismatch_reason(
            step_dir=step_dir,
            step_s3_uri=step_s3_uri,
        )
        if mismatch_reason is None:
            cleanup_start = time.perf_counter()
            cleanup_result = _delete_local_gradient_shards_after_verified_upload(step_dir)
            cleanup_seconds = time.perf_counter() - cleanup_start
            logger.info("hidden_skill_gap_step_upload_already_complete", step_s3_uri=step_s3_uri)
            logger.info(
                "hidden_skill_gap_step_upload_timing",
                step_s3_uri=step_s3_uri,
                already_complete=True,
                total_seconds=time.perf_counter() - total_start,
                cleanup_seconds=cleanup_seconds,
                cleanup_deleted_file_count=cleanup_result.deleted_file_count,
                cleanup_deleted_size_bytes=cleanup_result.deleted_size_bytes,
            )
            return
        partial_mismatch_reason = _partial_gradient_upload_listing_mismatch_reason(
            step_dir=step_dir,
            step_s3_uri=step_s3_uri,
            preverified_gradient_uploads=preverified_gradient_uploads,
        )
        if partial_mismatch_reason is None:
            logger.info("hidden_skill_gap_step_upload_resuming_preuploaded_gradient_shards", step_s3_uri=step_s3_uri)
        else:
            mismatch_reason = f"{mismatch_reason}; partial gradient upload check failed: {partial_mismatch_reason}"
            raise RuntimeError(
                "Refusing to upload hidden-skill-gap artifacts to a non-empty S3 prefix: "
                f"{step_s3_uri}. Existing prefix does not match the local upload manifest: {mismatch_reason}. "
                "Use a fresh run-specific prefix or manually clear the stale step prefix before resuming."
            )
    sync_start = time.perf_counter()
    _sync_hidden_skill_gap_step_to_s3(step_dir=step_dir, step_s3_uri=step_s3_uri)
    sync_seconds = time.perf_counter() - sync_start
    verify_start = time.perf_counter()
    uploaded_objects = _verify_hidden_skill_gap_step_upload(
        step_dir=step_dir,
        step_s3_uri=step_s3_uri,
        preverified_gradient_uploads=preverified_gradient_uploads,
    )
    verify_seconds = time.perf_counter() - verify_start
    metadata_write_start = time.perf_counter()
    _write_hidden_skill_gap_upload_metadata(
        step_dir=step_dir,
        step_s3_uri=step_s3_uri,
        uploaded_objects=uploaded_objects,
    )
    metadata_write_seconds = time.perf_counter() - metadata_write_start
    metadata_sync_start = time.perf_counter()
    _sync_directory_to_s3(local_dir=step_dir / "s3_upload", s3_uri=f"{step_s3_uri.rstrip('/')}/s3_upload")
    metadata_sync_seconds = time.perf_counter() - metadata_sync_start
    metadata_verify_start = time.perf_counter()
    _verify_hidden_skill_gap_upload_metadata(step_dir=step_dir, step_s3_uri=step_s3_uri)
    metadata_verify_seconds = time.perf_counter() - metadata_verify_start
    cleanup_start = time.perf_counter()
    cleanup_result = _delete_local_gradient_shards_after_verified_upload(step_dir)
    cleanup_seconds = time.perf_counter() - cleanup_start
    logger.info(
        "hidden_skill_gap_step_upload_timing",
        step_s3_uri=step_s3_uri,
        already_complete=False,
        uploaded_object_count=len(uploaded_objects),
        total_seconds=time.perf_counter() - total_start,
        sync_seconds=sync_seconds,
        verify_seconds=verify_seconds,
        metadata_write_seconds=metadata_write_seconds,
        metadata_sync_seconds=metadata_sync_seconds,
        metadata_verify_seconds=metadata_verify_seconds,
        cleanup_seconds=cleanup_seconds,
        cleanup_deleted_file_count=cleanup_result.deleted_file_count,
        cleanup_deleted_size_bytes=cleanup_result.deleted_size_bytes,
    )


def _write_hidden_skill_gap_upload_metadata(
    step_dir: Path,
    step_s3_uri: str,
    uploaded_objects: list[S3UploadedObjectMetadata],
) -> None:
    upload_dir = step_dir / "s3_upload"
    upload_dir.mkdir(parents=True, exist_ok=True)
    manifest = HiddenSkillGapS3UploadManifest(
        s3_uri=step_s3_uri,
        uploaded_at=datetime.now(UTC).isoformat(),
        objects=uploaded_objects,
    )
    _atomic_write_text(upload_dir / "manifest.json", manifest.model_dump_json(indent=2) + "\n")
    marker_payload = {"artifact_scope": "hidden_skill_gap_step", "s3_uri": step_s3_uri}
    _atomic_write_text(
        upload_dir / HIDDEN_SKILL_GAP_STEP_UPLOAD_MARKER, json.dumps(marker_payload, sort_keys=True) + "\n"
    )


def _delete_local_gradient_shards_after_verified_upload(step_dir: Path) -> LocalGradientShardCleanupResult:
    uploaded_relative_paths = _local_upload_manifest_relative_paths(step_dir)
    deleted_file_count = 0
    deleted_size_bytes = 0
    for manifest_path in _per_rollout_gradient_manifest_paths(step_dir):
        for row in _read_jsonl(manifest_path):
            gradient_path = _gradient_shard_path_from_manifest_row(manifest_path=manifest_path, row=row)
            if not gradient_path.is_file():
                continue
            relative_path = gradient_path.relative_to(step_dir).as_posix()
            if relative_path not in uploaded_relative_paths:
                raise RuntimeError(
                    "Refusing to delete local gradient shard that is not listed in the verified upload manifest: "
                    f"{gradient_path}"
                )
            deleted_size_bytes += gradient_path.stat().st_size
            gradient_path.unlink()
            deleted_file_count += 1
    return LocalGradientShardCleanupResult(
        deleted_file_count=deleted_file_count,
        deleted_size_bytes=deleted_size_bytes,
    )


def _local_upload_manifest_relative_paths(step_dir: Path) -> set[str]:
    manifest_path = step_dir / "s3_upload" / "manifest.json"
    manifest = HiddenSkillGapS3UploadManifest.model_validate(json.loads(manifest_path.read_text(encoding="utf-8")))
    return {uploaded_object.relative_path for uploaded_object in manifest.objects}


def _per_rollout_gradient_manifest_paths(step_dir: Path) -> tuple[Path, Path]:
    return (
        step_dir / "per_rollout_gradients" / "readout" / "manifest.jsonl",
        step_dir / "per_rollout_gradients" / "train" / "manifest.jsonl",
    )


def _gradient_shard_metadata_by_relative_path(step_dir: Path) -> dict[str, GradientShardManifestMetadata]:
    metadata_by_relative_path: dict[str, GradientShardManifestMetadata] = {}
    for manifest_path in _per_rollout_gradient_manifest_paths(step_dir):
        for row in _read_jsonl(manifest_path):
            metadata = _gradient_shard_metadata_from_manifest_row(
                step_dir=step_dir, manifest_path=manifest_path, row=row
            )
            existing_metadata = metadata_by_relative_path.get(metadata.relative_path)
            if existing_metadata is not None:
                raise ValueError(f"Duplicate per-rollout gradient shard path in manifests: {metadata.relative_path}")
            metadata_by_relative_path[metadata.relative_path] = metadata
    return metadata_by_relative_path


def _gradient_shard_metadata_from_manifest_row(
    step_dir: Path,
    manifest_path: Path,
    row: Mapping[str, object],
) -> GradientShardManifestMetadata:
    gradient_path = _gradient_shard_path_from_manifest_row(manifest_path=manifest_path, row=row)
    gradient_size_bytes = row["gradient_size_bytes"]
    if not isinstance(gradient_size_bytes, int) or isinstance(gradient_size_bytes, bool) or gradient_size_bytes <= 0:
        raise TypeError(f"gradient_size_bytes must be a positive int in {manifest_path}, got {gradient_size_bytes!r}")
    gradient_sha256 = row["gradient_sha256"]
    if not isinstance(gradient_sha256, str) or not _is_sha256_hex_digest(gradient_sha256):
        raise TypeError(f"gradient_sha256 must be a lowercase SHA-256 hex digest in {manifest_path}")
    return GradientShardManifestMetadata(
        relative_path=gradient_path.relative_to(step_dir).as_posix(),
        size_bytes=gradient_size_bytes,
        sha256=gradient_sha256,
    )


def _gradient_shard_metadata_from_streaming_row(
    step_dir: Path,
    local_file: Path,
    row: Mapping[str, object],
) -> GradientShardManifestMetadata:
    relative_path = local_file.relative_to(step_dir).as_posix()
    gradient_size_bytes = row["gradient_size_bytes"]
    if not isinstance(gradient_size_bytes, int) or isinstance(gradient_size_bytes, bool) or gradient_size_bytes <= 0:
        raise TypeError(f"gradient_size_bytes must be a positive int for {local_file}, got {gradient_size_bytes!r}")
    local_size = local_file.stat().st_size
    if local_size != gradient_size_bytes:
        raise RuntimeError(
            "Per-rollout gradient shard size disagrees with its streaming manifest row: "
            f"local_file={local_file}, local_size={local_size}, manifest_size={gradient_size_bytes}"
        )
    gradient_sha256 = row.get("gradient_sha256")
    if gradient_sha256 is not None and (
        not isinstance(gradient_sha256, str) or not _is_sha256_hex_digest(gradient_sha256)
    ):
        raise TypeError(f"gradient_sha256 must be a lowercase SHA-256 hex digest for {local_file}")
    return GradientShardManifestMetadata(
        relative_path=relative_path,
        size_bytes=gradient_size_bytes,
        sha256=gradient_sha256,
    )


def _require_manifest_sha256(relative_path: str, metadata: GradientShardManifestMetadata) -> str:
    if metadata.sha256 is None:
        raise ValueError(f"Per-rollout gradient manifest row for {relative_path!r} is missing gradient_sha256")
    return metadata.sha256


def _gradient_shard_path_from_manifest_row(manifest_path: Path, row: Mapping[str, object]) -> Path:
    gradient_relative_path = row["gradient_relative_path"]
    if not isinstance(gradient_relative_path, str):
        raise TypeError(f"gradient_relative_path must be a string in {manifest_path}, got {gradient_relative_path!r}")
    relative_path = Path(gradient_relative_path)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"Unsafe gradient_relative_path in {manifest_path}: {gradient_relative_path!r}")
    return manifest_path.parent / relative_path


def _sync_hidden_skill_gap_step_to_s3(step_dir: Path, step_s3_uri: str) -> None:
    gradient_shards_by_relative_path = _gradient_shard_metadata_by_relative_path(step_dir)
    _upload_directory_to_s3_with_sha256(
        local_dir=step_dir,
        s3_uri=step_s3_uri,
        sha256_by_relative_path={
            relative_path: _require_manifest_sha256(relative_path, metadata)
            for relative_path, metadata in gradient_shards_by_relative_path.items()
        },
        expected_size_by_relative_path={
            relative_path: metadata.size_bytes for relative_path, metadata in gradient_shards_by_relative_path.items()
        },
        delete_after_verified_relative_paths=set(gradient_shards_by_relative_path),
        max_workers=HIDDEN_SKILL_GAP_S3_UPLOAD_WORKERS,
    )


def _upload_directory_to_s3_with_sha256(
    local_dir: Path,
    s3_uri: str,
    sha256_by_relative_path: Mapping[str, str],
    expected_size_by_relative_path: Mapping[str, int],
    delete_after_verified_relative_paths: set[str],
    max_workers: int,
) -> None:
    bucket, key_prefix = _parse_s3_uri(s3_uri)
    local_files = sorted(path for path in local_dir.rglob("*") if path.is_file())
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                _put_file_to_s3_with_sha256,
                local_file,
                bucket,
                _s3_object_key_for_relative_path(
                    key_prefix=key_prefix, relative_path=local_file.relative_to(local_dir)
                ),
                local_file.relative_to(local_dir).as_posix(),
                sha256_by_relative_path.get(local_file.relative_to(local_dir).as_posix()),
                expected_size_by_relative_path.get(local_file.relative_to(local_dir).as_posix()),
                local_file.relative_to(local_dir).as_posix() in delete_after_verified_relative_paths,
            )
            for local_file in local_files
        ]
        for future in concurrent.futures.as_completed(futures):
            future.result()


def _put_file_to_s3_with_sha256(
    local_file: Path,
    bucket: str,
    object_key: str,
    relative_path: str,
    known_sha256_hex: str | None,
    expected_size_bytes: int | None,
    delete_after_verified_upload: bool,
) -> S3UploadedObjectMetadata:
    _raise_if_aws_cli_missing()
    sha256_hex = known_sha256_hex or _sha256_file(local_file)
    command = [
        "aws",
        "s3api",
        "put-object",
        "--bucket",
        bucket,
        "--key",
        object_key,
        "--body",
        str(local_file),
        "--checksum-algorithm",
        "SHA256",
        "--checksum-sha256",
        _sha256_hex_to_base64(sha256_hex),
        "--output",
        "json",
        "--no-cli-pager",
    ]
    result = _run_aws_cli_with_retries(
        command=command,
        timeout_seconds=HIDDEN_SKILL_GAP_S3_UPLOAD_TIMEOUT_SECONDS,
        max_attempts=HIDDEN_SKILL_GAP_S3_UPLOAD_MAX_ATTEMPTS,
        retry_base_seconds=HIDDEN_SKILL_GAP_S3_UPLOAD_RETRY_BASE_SECONDS,
        retry_max_seconds=HIDDEN_SKILL_GAP_S3_UPLOAD_RETRY_MAX_SECONDS,
        log_event="hidden_skill_gap_s3_put_failed",
    )
    s3_uri = f"s3://{bucket}/{object_key}"
    if delete_after_verified_upload:
        verified_object = _verify_s3_object_after_upload(
            local_file=local_file,
            bucket=bucket,
            object_key=object_key,
            expected_size_bytes=expected_size_bytes,
            expected_sha256_hex=sha256_hex,
        )
        local_file.unlink()
        return S3UploadedObjectMetadata(
            relative_path=relative_path,
            s3_uri=s3_uri,
            size_bytes=verified_object.size_bytes,
            s3_etag=verified_object.s3_etag,
            s3_checksum_sha256=verified_object.s3_checksum_sha256,
        )
    return S3UploadedObjectMetadata(
        relative_path=relative_path,
        s3_uri=s3_uri,
        size_bytes=expected_size_bytes if expected_size_bytes is not None else local_file.stat().st_size,
        s3_etag=_s3_etag_from_put_object_stdout(result.stdout),
        s3_checksum_sha256=sha256_hex,
    )


def _verify_s3_object_after_upload(
    local_file: Path,
    bucket: str,
    object_key: str,
    expected_size_bytes: int | None,
    expected_sha256_hex: str,
) -> S3ListedObjectMetadata:
    s3_uri = f"s3://{bucket}/{object_key}"
    # One checksum-mode head returns ContentLength, ETag, and ChecksumSHA256 together.
    payload = _head_s3_object_with_checksum(bucket=bucket, object_key=object_key)
    uploaded_size = _get_s3_content_length(payload)
    local_size = local_file.stat().st_size
    expected_size = expected_size_bytes if expected_size_bytes is not None else local_size
    if uploaded_size != expected_size or local_size != expected_size:
        raise RuntimeError(
            "Uploaded hidden-skill-gap artifact size mismatch before local cleanup: "
            f"local_file={local_file}, s3_uri={s3_uri}, local_size={local_size}, "
            f"expected_size={expected_size}, uploaded_size={uploaded_size}"
        )
    uploaded_sha256 = _s3_head_sha256_hex(payload, s3_uri)
    if uploaded_sha256 != expected_sha256_hex:
        raise RuntimeError(
            "Uploaded hidden-skill-gap artifact checksum mismatch before local cleanup: "
            f"local_file={local_file}, s3_uri={s3_uri}, expected_sha256={expected_sha256_hex}, "
            f"uploaded_sha256={uploaded_sha256}"
        )
    return S3ListedObjectMetadata(
        object_key=object_key,
        size_bytes=uploaded_size,
        s3_etag=_s3_etag_from_head_payload(payload),
        s3_checksum_sha256=uploaded_sha256,
    )


def _s3_object_key_for_relative_path(key_prefix: str, relative_path: Path) -> str:
    relative_key = relative_path.as_posix()
    return f"{key_prefix.rstrip('/')}/{relative_key}" if key_prefix else relative_key


def _s3_prefix_has_objects_at_uri(s3_uri: str) -> bool:
    bucket, key_prefix = _parse_s3_uri(s3_uri)
    object_prefix = f"{key_prefix.rstrip('/')}/" if key_prefix else ""
    return _s3_prefix_has_objects(bucket=bucket, key_prefix=object_prefix)


def _partial_gradient_upload_listing_mismatch_reason(
    step_dir: Path,
    step_s3_uri: str,
    preverified_gradient_uploads: Sequence[S3UploadedObjectMetadata],
) -> str | None:
    bucket, key_prefix = _parse_s3_uri(step_s3_uri)
    object_prefix = f"{key_prefix.rstrip('/')}/" if key_prefix else ""
    remote_objects = _list_s3_objects_by_key(bucket=bucket, key_prefix=object_prefix)
    gradient_shards_by_relative_path = _gradient_shard_metadata_by_relative_path(step_dir)
    try:
        preverified_by_relative_path = _preverified_gradient_uploads_by_relative_path(
            bucket=bucket,
            key_prefix=key_prefix,
            gradient_shards_by_relative_path=gradient_shards_by_relative_path,
            preverified_gradient_uploads=preverified_gradient_uploads,
        )
    except ValueError as exc:
        return str(exc)
    for object_key, remote_object in sorted(remote_objects.items()):
        if object_prefix and not object_key.startswith(object_prefix):
            return f"listed object {object_key!r} does not start with expected prefix {object_prefix!r}"
        relative_path = object_key.removeprefix(object_prefix)
        gradient_shard_metadata = gradient_shards_by_relative_path.get(relative_path)
        if gradient_shard_metadata is None:
            return f"unexpected pre-existing object {relative_path!r}"
        if remote_object.size_bytes != gradient_shard_metadata.size_bytes:
            return (
                f"pre-existing gradient shard {relative_path!r} size mismatch: "
                f"manifest={gradient_shard_metadata.size_bytes}, s3={remote_object.size_bytes}"
            )
        preverified_upload = preverified_by_relative_path.get(relative_path)
        if preverified_upload is not None and remote_object.size_bytes != preverified_upload.size_bytes:
            return (
                f"pre-existing gradient shard {relative_path!r} size disagrees with preverified upload: "
                f"preverified={preverified_upload.size_bytes}, s3={remote_object.size_bytes}"
            )
    for relative_path, preverified_upload in sorted(preverified_by_relative_path.items()):
        object_key = _s3_object_key_for_relative_path(key_prefix=key_prefix, relative_path=Path(relative_path))
        remote_object = remote_objects.get(object_key)
        if remote_object is None:
            return f"preverified gradient shard {relative_path!r} is missing from S3 listing"
        if remote_object.size_bytes != preverified_upload.size_bytes:
            return (
                f"preverified gradient shard {relative_path!r} size mismatch in S3 listing: "
                f"preverified={preverified_upload.size_bytes}, s3={remote_object.size_bytes}"
            )
    return None


def _existing_hidden_skill_gap_step_upload_mismatch_reason(step_dir: Path, step_s3_uri: str) -> str | None:
    upload_dir = step_dir / "s3_upload"
    manifest_path = upload_dir / "manifest.json"
    marker_path = upload_dir / HIDDEN_SKILL_GAP_STEP_UPLOAD_MARKER
    if not manifest_path.is_file():
        return f"missing local upload manifest at {manifest_path}"
    if not marker_path.is_file():
        return f"missing local upload marker at {marker_path}"

    try:
        manifest = HiddenSkillGapS3UploadManifest.model_validate(json.loads(manifest_path.read_text(encoding="utf-8")))
    except (ValidationError, json.JSONDecodeError) as exc:
        return f"invalid local upload manifest at {manifest_path}: {exc}"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if not isinstance(marker, Mapping):
        return f"local upload marker is not a JSON object at {marker_path}"
    if manifest.s3_uri != step_s3_uri:
        return f"manifest s3_uri {manifest.s3_uri!r} != target {step_s3_uri!r}"
    if marker.get("artifact_scope") != "hidden_skill_gap_step":
        return f"marker artifact_scope must be 'hidden_skill_gap_step', got {marker.get('artifact_scope')!r}"
    if marker.get("s3_uri") != step_s3_uri:
        return f"marker s3_uri {marker.get('s3_uri')!r} != target {step_s3_uri!r}"

    gradient_shards_by_relative_path = _gradient_shard_metadata_by_relative_path(step_dir)
    required_relative_paths: set[str] = set(HIDDEN_SKILL_GAP_STEP_UPLOAD_RELATIVE_PATHS) | set(
        gradient_shards_by_relative_path
    )
    manifest_relative_paths = {uploaded_object.relative_path for uploaded_object in manifest.objects}
    missing_manifest_paths = sorted(required_relative_paths - manifest_relative_paths)
    if missing_manifest_paths:
        return f"local upload manifest is missing current required artifacts: {missing_manifest_paths}"

    bucket, key_prefix = _parse_s3_uri(step_s3_uri)
    object_prefix = f"{key_prefix.rstrip('/')}/" if key_prefix else ""
    remote_objects = _list_s3_objects_by_key(bucket=bucket, key_prefix=object_prefix)
    for uploaded_object in manifest.objects:
        gradient_shard_metadata = gradient_shards_by_relative_path.get(uploaded_object.relative_path)
        if gradient_shard_metadata is not None:
            if uploaded_object.size_bytes != gradient_shard_metadata.size_bytes:
                return (
                    f"local upload manifest gradient size mismatch for {uploaded_object.relative_path}: "
                    f"manifest={uploaded_object.size_bytes}, gradient_row={gradient_shard_metadata.size_bytes}"
                )
        object_key = _s3_object_key_for_relative_path(
            key_prefix=key_prefix, relative_path=Path(uploaded_object.relative_path)
        )
        remote_object = remote_objects.get(object_key)
        if remote_object is None:
            return f"uploaded object {uploaded_object.s3_uri} is missing from S3 listing"
        if remote_object.size_bytes != uploaded_object.size_bytes:
            return (
                f"S3 size mismatch for {uploaded_object.s3_uri}: "
                f"manifest={uploaded_object.size_bytes}, s3={remote_object.size_bytes}"
            )
    try:
        _verify_hidden_skill_gap_upload_metadata(step_dir=step_dir, step_s3_uri=step_s3_uri)
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        return f"upload metadata does not match S3: {exc}"
    return None


def _s3_prefix_has_objects(bucket: str, key_prefix: str) -> bool:
    result = _run_aws_cli_with_retries(
        command=[
            "aws",
            "s3api",
            "list-objects-v2",
            "--bucket",
            bucket,
            "--prefix",
            key_prefix,
            "--max-keys",
            "1",
            "--output",
            "json",
            "--no-cli-pager",
        ],
        timeout_seconds=HIDDEN_SKILL_GAP_S3_LIST_TIMEOUT_SECONDS,
        max_attempts=HIDDEN_SKILL_GAP_S3_LIST_MAX_ATTEMPTS,
        retry_base_seconds=HIDDEN_SKILL_GAP_S3_LIST_RETRY_BASE_SECONDS,
        retry_max_seconds=HIDDEN_SKILL_GAP_S3_LIST_RETRY_MAX_SECONDS,
        log_event="hidden_skill_gap_s3_list_failed",
    )
    payload = json.loads(result.stdout)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected S3 list-objects-v2 payload to be a dict, got {type(payload).__name__}")
    contents = payload.get("Contents", [])
    if not isinstance(contents, list):
        raise TypeError(f"Expected S3 Contents to be a list, got {type(contents).__name__}")
    return len(contents) > 0


def _verify_hidden_skill_gap_step_upload(
    step_dir: Path,
    step_s3_uri: str,
    preverified_gradient_uploads: Sequence[S3UploadedObjectMetadata],
) -> list[S3UploadedObjectMetadata]:
    bucket, key_prefix = _parse_s3_uri(step_s3_uri)
    object_prefix = f"{key_prefix.rstrip('/')}/" if key_prefix else ""
    remote_objects = _list_s3_objects_by_key(bucket=bucket, key_prefix=object_prefix)
    gradient_shards_by_relative_path = _gradient_shard_metadata_by_relative_path(step_dir)
    preverified_by_relative_path = _preverified_gradient_uploads_by_relative_path(
        bucket=bucket,
        key_prefix=key_prefix,
        gradient_shards_by_relative_path=gradient_shards_by_relative_path,
        preverified_gradient_uploads=preverified_gradient_uploads,
    )
    uploaded_objects_by_relative_path: dict[str, S3UploadedObjectMetadata] = {}
    for local_file in sorted(path for path in step_dir.rglob("*") if path.is_file()):
        relative_key = local_file.relative_to(step_dir).as_posix()
        object_key = f"{key_prefix.rstrip('/')}/{relative_key}" if key_prefix else relative_key
        remote_object = remote_objects.get(object_key)
        if remote_object is None:
            raise RuntimeError(
                "Uploaded hidden-skill-gap artifact missing from S3 listing: "
                f"local_file={local_file}, s3_uri=s3://{bucket}/{object_key}"
            )
        local_size = local_file.stat().st_size
        if remote_object.size_bytes != local_size:
            raise RuntimeError(
                "Uploaded hidden-skill-gap artifact size mismatch: "
                f"local_file={local_file}, s3_uri=s3://{bucket}/{object_key}, "
                f"local_size={local_size}, uploaded_size={remote_object.size_bytes}"
            )
        gradient_shard_metadata = gradient_shards_by_relative_path.get(relative_key)
        s3_checksum_sha256: str | None = None
        if gradient_shard_metadata is not None:
            if gradient_shard_metadata.size_bytes != local_size:
                raise RuntimeError(
                    "Per-rollout gradient shard size disagrees with its manifest row: "
                    f"local_file={local_file}, local_size={local_size}, "
                    f"manifest_size={gradient_shard_metadata.size_bytes}"
                )
            manifest_sha256 = _require_manifest_sha256(relative_key, gradient_shard_metadata)
            local_sha256 = _sha256_file(local_file)
            if manifest_sha256 != local_sha256:
                raise RuntimeError(
                    "Per-rollout gradient shard hash disagrees with its manifest row: "
                    f"local_file={local_file}, local_sha256={local_sha256}, "
                    f"manifest_sha256={manifest_sha256}"
                )
            s3_checksum_sha256 = manifest_sha256
            preverified_upload = preverified_by_relative_path.get(relative_key)
            if preverified_upload is not None:
                s3_checksum_sha256 = preverified_upload.s3_checksum_sha256
        _add_uploaded_object_metadata(
            uploaded_objects_by_relative_path,
            S3UploadedObjectMetadata(
                relative_path=relative_key,
                s3_uri=f"s3://{bucket}/{object_key}",
                size_bytes=remote_object.size_bytes,
                s3_etag=_preverified_or_listed_s3_etag(
                    preverified_by_relative_path=preverified_by_relative_path,
                    relative_path=relative_key,
                    remote_object=remote_object,
                ),
                s3_checksum_sha256=s3_checksum_sha256,
            ),
        )
    for relative_key, gradient_shard_metadata in sorted(gradient_shards_by_relative_path.items()):
        if relative_key in uploaded_objects_by_relative_path:
            continue
        object_key = f"{key_prefix.rstrip('/')}/{relative_key}" if key_prefix else relative_key
        remote_object = remote_objects.get(object_key)
        if remote_object is None:
            raise RuntimeError(
                "Uploaded hidden-skill-gap gradient shard missing from S3 listing: "
                f"relative_path={relative_key}, s3_uri=s3://{bucket}/{object_key}"
            )
        if remote_object.size_bytes != gradient_shard_metadata.size_bytes:
            raise RuntimeError(
                "Uploaded hidden-skill-gap gradient shard size mismatch: "
                f"relative_path={relative_key}, s3_uri=s3://{bucket}/{object_key}, "
                f"manifest_size={gradient_shard_metadata.size_bytes}, uploaded_size={remote_object.size_bytes}"
            )
        preverified_upload = preverified_by_relative_path.get(relative_key)
        _add_uploaded_object_metadata(
            uploaded_objects_by_relative_path,
            S3UploadedObjectMetadata(
                relative_path=relative_key,
                s3_uri=f"s3://{bucket}/{object_key}",
                size_bytes=remote_object.size_bytes,
                s3_etag=preverified_upload.s3_etag if preverified_upload is not None else remote_object.s3_etag,
                s3_checksum_sha256=(
                    preverified_upload.s3_checksum_sha256
                    if preverified_upload is not None
                    else _require_manifest_sha256(relative_key, gradient_shard_metadata)
                ),
            ),
        )
    required_paths: set[str] = set(HIDDEN_SKILL_GAP_STEP_UPLOAD_RELATIVE_PATHS) | set(gradient_shards_by_relative_path)
    uploaded_paths = set(uploaded_objects_by_relative_path)
    missing_paths = sorted(required_paths - uploaded_paths)
    if missing_paths:
        raise RuntimeError(f"Uploaded hidden-skill-gap manifest is missing required artifacts: {missing_paths}")
    return [
        uploaded_objects_by_relative_path[relative_path] for relative_path in sorted(uploaded_objects_by_relative_path)
    ]


def _preverified_gradient_uploads_by_relative_path(
    bucket: str,
    key_prefix: str,
    gradient_shards_by_relative_path: Mapping[str, GradientShardManifestMetadata],
    preverified_gradient_uploads: Sequence[S3UploadedObjectMetadata],
) -> dict[str, S3UploadedObjectMetadata]:
    preverified_by_relative_path: dict[str, S3UploadedObjectMetadata] = {}
    for uploaded_object in preverified_gradient_uploads:
        existing_object = preverified_by_relative_path.get(uploaded_object.relative_path)
        if existing_object is not None:
            raise ValueError(f"duplicate preverified gradient upload {uploaded_object.relative_path!r}")
        gradient_shard_metadata = gradient_shards_by_relative_path.get(uploaded_object.relative_path)
        if gradient_shard_metadata is None:
            raise ValueError(f"preverified upload is not a gradient shard {uploaded_object.relative_path!r}")
        expected_s3_uri = _s3_uri_for_relative_path(
            bucket=bucket,
            key_prefix=key_prefix,
            relative_path=Path(uploaded_object.relative_path),
        )
        if uploaded_object.s3_uri != expected_s3_uri:
            raise ValueError(
                f"preverified gradient shard {uploaded_object.relative_path!r} S3 URI mismatch: "
                f"expected={expected_s3_uri}, actual={uploaded_object.s3_uri}"
            )
        if uploaded_object.size_bytes != gradient_shard_metadata.size_bytes:
            raise ValueError(
                f"preverified gradient shard {uploaded_object.relative_path!r} size mismatch: "
                f"manifest={gradient_shard_metadata.size_bytes}, preverified={uploaded_object.size_bytes}"
            )
        if uploaded_object.s3_checksum_sha256 != gradient_shard_metadata.sha256:
            raise ValueError(
                f"preverified gradient shard {uploaded_object.relative_path!r} checksum mismatch: "
                f"manifest={gradient_shard_metadata.sha256}, preverified={uploaded_object.s3_checksum_sha256}"
            )
        preverified_by_relative_path[uploaded_object.relative_path] = uploaded_object
    return preverified_by_relative_path


def _preverified_or_listed_s3_etag(
    preverified_by_relative_path: Mapping[str, S3UploadedObjectMetadata],
    relative_path: str,
    remote_object: S3ListedObjectMetadata,
) -> str | None:
    preverified_upload = preverified_by_relative_path.get(relative_path)
    if preverified_upload is not None and preverified_upload.s3_etag is not None:
        return preverified_upload.s3_etag
    return remote_object.s3_etag


def _s3_uri_for_relative_path(bucket: str, key_prefix: str, relative_path: Path) -> str:
    object_key = _s3_object_key_for_relative_path(key_prefix=key_prefix, relative_path=relative_path)
    return f"s3://{bucket}/{object_key}"


def _is_sha256_hex_digest(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(character in "0123456789abcdef" for character in value)


def _add_uploaded_object_metadata(
    uploaded_objects_by_relative_path: dict[str, S3UploadedObjectMetadata],
    uploaded_object: S3UploadedObjectMetadata,
) -> None:
    existing_object = uploaded_objects_by_relative_path.get(uploaded_object.relative_path)
    if existing_object is not None:
        raise ValueError(
            "Duplicate hidden-skill-gap uploaded object metadata for "
            f"{uploaded_object.relative_path}: {existing_object.s3_uri} and {uploaded_object.s3_uri}"
        )
    uploaded_objects_by_relative_path[uploaded_object.relative_path] = uploaded_object


def _verify_hidden_skill_gap_upload_metadata(step_dir: Path, step_s3_uri: str) -> None:
    bucket, key_prefix = _parse_s3_uri(step_s3_uri)
    for filename in ("manifest.json", HIDDEN_SKILL_GAP_STEP_UPLOAD_MARKER):
        local_file = step_dir / "s3_upload" / filename
        object_key = f"{key_prefix.rstrip('/')}/s3_upload/{filename}" if key_prefix else f"s3_upload/{filename}"
        payload = _head_s3_object(bucket=bucket, object_key=object_key)
        uploaded_size = _get_s3_content_length(payload)
        local_size = local_file.stat().st_size
        if uploaded_size != local_size:
            raise RuntimeError(
                "Uploaded hidden-skill-gap upload metadata size mismatch: "
                f"local_file={local_file}, s3_uri=s3://{bucket}/{object_key}, "
                f"local_size={local_size}, uploaded_size={uploaded_size}"
            )


def _head_s3_object(bucket: str, object_key: str) -> dict[str, object]:
    return _head_s3_object_payload(bucket=bucket, object_key=object_key, is_checksum_mode_enabled=False)


def _head_s3_object_with_checksum(bucket: str, object_key: str) -> dict[str, object]:
    return _head_s3_object_payload(bucket=bucket, object_key=object_key, is_checksum_mode_enabled=True)


def _head_s3_object_payload(bucket: str, object_key: str, is_checksum_mode_enabled: bool) -> dict[str, object]:
    command = ["aws", "s3api", "head-object", "--bucket", bucket, "--key", object_key]
    if is_checksum_mode_enabled:
        command.extend(["--checksum-mode", "ENABLED"])
    # A 404/NoSuchKey is a permanent answer ("the object is not there"), not a transient failure:
    # retrying it stalls callers like the startup reservation check for ~15 minutes per miss.
    result = _run_aws_cli_with_retries(
        command=command,
        timeout_seconds=HIDDEN_SKILL_GAP_S3_HEAD_TIMEOUT_SECONDS,
        max_attempts=HIDDEN_SKILL_GAP_S3_HEAD_MAX_ATTEMPTS,
        retry_base_seconds=HIDDEN_SKILL_GAP_S3_HEAD_RETRY_BASE_SECONDS,
        retry_max_seconds=HIDDEN_SKILL_GAP_S3_HEAD_RETRY_MAX_SECONDS,
        log_event="hidden_skill_gap_s3_head_failed",
        is_permanent_failure=_s3_not_found_stderr,
    )
    payload = json.loads(result.stdout)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected S3 head-object payload to be a dict, got {type(payload).__name__}")
    return payload


def _sleep_before_s3_retry(attempt: int, base_seconds: float, max_seconds: float) -> None:
    retry_seconds = min(base_seconds * (2 ** (attempt - 1)), max_seconds)
    time.sleep(retry_seconds)


def _head_s3_uri(s3_uri: str) -> dict[str, object]:
    bucket, object_key = _parse_s3_uri(s3_uri)
    return _head_s3_object(bucket=bucket, object_key=object_key)


def _s3_head_sha256_hex(payload: Mapping[str, object], s3_uri: str) -> str:
    checksum_type = payload.get("ChecksumType")
    if checksum_type is not None and checksum_type != "FULL_OBJECT":
        raise RuntimeError(f"S3 object checksum for {s3_uri} is not a full-object checksum: {checksum_type}")
    checksum_sha256 = payload.get("ChecksumSHA256")
    if not isinstance(checksum_sha256, str):
        raise RuntimeError(f"S3 object {s3_uri} does not expose ChecksumSHA256")
    return _sha256_base64_to_hex(checksum_sha256)


def _s3_etag_from_head_payload(payload: Mapping[str, object]) -> str | None:
    etag = payload.get("ETag")
    if etag is None:
        return None
    if not isinstance(etag, str):
        raise TypeError(f"Expected S3 ETag to be a string, got {type(etag).__name__}")
    return etag


def _s3_etag_from_put_object_stdout(stdout: str) -> str | None:
    payload = json.loads(stdout)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected S3 put-object payload to be a dict, got {type(payload).__name__}")
    return _s3_etag_from_head_payload(payload)


def _sha256_hex_to_base64(sha256_hex: str) -> str:
    return base64.b64encode(bytes.fromhex(sha256_hex)).decode("ascii")


def _sha256_base64_to_hex(sha256_base64: str) -> str:
    return base64.b64decode(sha256_base64).hex()


def _list_s3_objects_by_key(bucket: str, key_prefix: str) -> dict[str, S3ListedObjectMetadata]:
    objects_by_key: dict[str, S3ListedObjectMetadata] = {}
    continuation_token: str | None = None
    while True:
        args = [
            "aws",
            "s3api",
            "list-objects-v2",
            "--bucket",
            bucket,
            "--prefix",
            key_prefix,
            "--output",
            "json",
            "--no-cli-pager",
        ]
        if continuation_token is not None:
            args.extend(["--continuation-token", continuation_token])
        result = _run_aws_cli_with_retries(
            command=args,
            timeout_seconds=HIDDEN_SKILL_GAP_S3_LIST_TIMEOUT_SECONDS,
            max_attempts=HIDDEN_SKILL_GAP_S3_LIST_MAX_ATTEMPTS,
            retry_base_seconds=HIDDEN_SKILL_GAP_S3_LIST_RETRY_BASE_SECONDS,
            retry_max_seconds=HIDDEN_SKILL_GAP_S3_LIST_RETRY_MAX_SECONDS,
            log_event="hidden_skill_gap_s3_list_failed",
        )
        payload = json.loads(result.stdout)
        if not isinstance(payload, dict):
            raise TypeError(f"Expected S3 list-objects-v2 payload to be a dict, got {type(payload).__name__}")
        contents = payload.get("Contents", [])
        if not isinstance(contents, list):
            raise TypeError(f"Expected S3 Contents to be a list, got {type(contents).__name__}")
        for item in contents:
            if not isinstance(item, Mapping):
                raise TypeError(f"Expected S3 Contents item to be a dict, got {type(item).__name__}")
            object_key = item["Key"]
            if not isinstance(object_key, str):
                raise TypeError(f"Expected S3 object Key to be a string, got {type(object_key).__name__}")
            size_bytes = item["Size"]
            if not isinstance(size_bytes, int):
                raise TypeError(f"Expected S3 object Size to be an int, got {type(size_bytes).__name__}")
            objects_by_key[object_key] = S3ListedObjectMetadata(
                object_key=object_key,
                size_bytes=size_bytes,
                s3_etag=_optional_string(item, "ETag"),
            )
        if payload.get("IsTruncated") is not True:
            return objects_by_key
        next_token = payload.get("NextContinuationToken")
        if not isinstance(next_token, str) or not next_token:
            raise TypeError("S3 listing was truncated but NextContinuationToken was missing")
        continuation_token = next_token


def _optional_string(payload: Mapping[str, object], key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"Expected S3 head-object field {key!r} to be a string, got {type(value).__name__}")
    return value


def _get_s3_content_length(payload: Mapping[str, object]) -> int:
    value = payload["ContentLength"]
    if not isinstance(value, int):
        raise TypeError(f"Expected S3 head-object ContentLength to be an int, got {type(value).__name__}")
    return value


def _parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    parsed = urlparse(s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Expected s3://bucket/key URI, got {s3_uri!r}")
    return parsed.netloc, parsed.path.lstrip("/")
