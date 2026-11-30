# Adapted from tsd-rl-diversity-toy-companies/rl_diversity_toy_companies/rl/s3_artifacts.py.
# Drift: uploads are rank-owned, worker budgets are run-wide, and no prefix is ever deleted or reconciled.
# Drift: every put is checksum-headed before success, with optional local deletion only after verification.

import base64
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from urllib.parse import urlparse

import structlog
from pydantic import BaseModel, ConfigDict, Field

logger = structlog.get_logger(__name__)

_RANK_COMPONENT = re.compile(r"rank_(\d{2})")
_PROCESS_POLL_SECONDS = 0.1
_PROCESS_TERMINATE_SECONDS = 2.0
_PROCESS_KILL_SECONDS = 2.0


class UploadCancelledError(RuntimeError):
    pass


class _UploadCancellation:
    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._active_processes: set[subprocess.Popen[str]] = set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise UploadCancelledError("Streaming upload was cancelled")

    def wait(self, timeout: float) -> bool:
        return self._event.wait(timeout=timeout)

    def register_process(self, process: subprocess.Popen[str]) -> None:
        with self._lock:
            self._active_processes.add(process)
            is_cancelled = self._event.is_set()
        if is_cancelled:
            _signal_process_group(process, signal.SIGTERM)

    def unregister_process(self, process: subprocess.Popen[str]) -> None:
        with self._lock:
            self._active_processes.discard(process)

    def commit(self, action: Callable[[], None] | None = None) -> None:
        with self._lock:
            if self._event.is_set():
                raise UploadCancelledError("Streaming upload was cancelled before local commit")
            if action is not None:
                action()

    def cancel(self) -> None:
        with self._lock:
            self._event.set()
            active_processes = tuple(self._active_processes)
        for process in active_processes:
            _signal_process_group(process, signal.SIGTERM)


class UploadBudget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    total_workers: int = Field(gt=0)


class AwsRetryPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    upload_max_attempts: int = Field(default=8, gt=0)
    head_max_attempts: int = Field(default=12, gt=0)
    retry_base_seconds: float = Field(default=5.0, ge=0.0)
    retry_max_seconds: float = Field(default=120.0, ge=0.0)
    command_timeout_seconds: int = Field(default=900, gt=0)


_DEFAULT_RETRY_POLICY = AwsRetryPolicy()


class UploadedObject(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    local_relative_path: str
    s3_key: str
    size_bytes: int = Field(gt=0)


class PendingUpload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    local_path: Path
    relative_path: str
    size_bytes: int = Field(gt=0)
    retain_local: bool


def rank_worker_count(budget: UploadBudget, rank: int, world_size: int) -> int:
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    if budget.total_workers < world_size:
        raise ValueError(
            f"Run-wide upload budget must provide at least one worker per rank: "
            f"total_workers={budget.total_workers}, world_size={world_size}"
        )
    workers_per_rank, extra_workers = divmod(budget.total_workers, world_size)
    return workers_per_rank + int(rank < extra_workers)


class StreamingUploader:
    def __init__(
        self,
        s3_prefix: str,
        workers: int,
        delete_local_after_verify: bool,
        *,
        rank: int,
        require_rank_owned_paths: bool = True,
        retry_policy: AwsRetryPolicy = _DEFAULT_RETRY_POLICY,
        aws_environment: Mapping[str, str] | None = None,
    ) -> None:
        if workers <= 0:
            raise ValueError(f"workers must be positive, got {workers}")
        if rank < 0:
            raise ValueError(f"rank must be nonnegative, got {rank}")
        self._bucket, self._key_prefix = _parse_s3_uri(s3_prefix)
        self._delete_local_after_verify = delete_local_after_verify
        self._rank = rank
        self._require_rank_owned_paths = require_rank_owned_paths
        self._retry_policy = retry_policy
        self._aws_environment = None if aws_environment is None else dict(aws_environment)
        self._cancellation = _UploadCancellation()
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
        self._state_lock = threading.Lock()
        self._futures: list[concurrent.futures.Future[UploadedObject]] = []
        self._pending_by_future: dict[concurrent.futures.Future[UploadedObject], PendingUpload] = {}
        self._pending_bytes = 0
        self._uploaded: list[UploadedObject] = []
        self._is_closed = False
        self._is_drained = False
        self._drain_error: Exception | None = None
        self._telemetry_lock = threading.Lock()
        self._object_durations_seconds: list[float] = []
        self._verify_durations_seconds: list[float] = []
        self._backpressure_events = 0

    @property
    def pending_bytes(self) -> int:
        return self._pending_bytes

    @property
    def object_durations_seconds(self) -> tuple[float, ...]:
        with self._telemetry_lock:
            return tuple(self._object_durations_seconds)

    @property
    def verify_durations_seconds(self) -> tuple[float, ...]:
        with self._telemetry_lock:
            return tuple(self._verify_durations_seconds)

    @property
    def backpressure_events(self) -> int:
        with self._telemetry_lock:
            return self._backpressure_events

    def enqueue(
        self,
        local_path: Path,
        s3_key: str,
        *,
        retain_local: bool = False,
    ) -> None:
        if not local_path.is_file():
            raise FileNotFoundError(f"Gradient shard does not exist: {local_path}")
        relative_path = _validate_relative_key(s3_key)
        if self._require_rank_owned_paths:
            _require_rank_owned_path(local_path.parts, self._rank, "local path")
            _require_rank_owned_path(Path(relative_path).parts, self._rank, "S3 relative key")
        size_bytes = local_path.stat().st_size
        if size_bytes <= 0:
            raise ValueError(f"Cannot upload empty gradient shard: {local_path}")
        pending = PendingUpload(
            local_path=local_path,
            relative_path=relative_path,
            size_bytes=size_bytes,
            retain_local=retain_local,
        )
        with self._state_lock:
            if self._is_closed:
                raise RuntimeError("Cannot enqueue after the streaming uploader has closed")
            future = self._executor.submit(self._upload_one, pending)
            self._futures.append(future)
            self._pending_by_future[future] = pending
            self._pending_bytes += size_bytes

    def backpressure(self, max_pending_bytes: int) -> None:
        if max_pending_bytes <= 0:
            raise ValueError(f"max_pending_bytes must be positive, got {max_pending_bytes}")
        if self._drain_error is not None:
            raise RuntimeError("Streaming uploader previously failed") from self._drain_error
        try:
            self._collect_completed()
            while self._futures and self._pending_bytes > max_pending_bytes:
                with self._telemetry_lock:
                    self._backpressure_events += 1
                logger.info(
                    "gradient_upload_backpressure_waiting",
                    rank=self._rank,
                    pending_upload_count=len(self._futures),
                    pending_bytes=self._pending_bytes,
                    max_pending_bytes=max_pending_bytes,
                )
                self._wait_for_one()
        except Exception as error:
            self._record_failure_and_close(error)
            raise

    def poll_completed(self) -> None:
        if self._drain_error is not None:
            raise RuntimeError("Streaming uploader previously failed") from self._drain_error
        try:
            self._collect_completed()
        except Exception as error:
            self._drain_error = error
            raise

    def cancel(self) -> None:
        self._cancellation.cancel()
        self._shutdown_executor(wait=False)

    def flush(self) -> None:
        """Wait for queued objects to be verified without closing the uploader."""
        if self._drain_error is not None:
            raise RuntimeError("Streaming uploader previously failed to flush") from self._drain_error
        try:
            while self._futures:
                self._wait_for_one()
        except Exception as error:
            self._record_failure_and_close(error)
            raise

    def drain(self) -> list[UploadedObject]:
        if self._drain_error is not None:
            raise RuntimeError("Streaming uploader previously failed to drain") from self._drain_error
        if self._is_drained:
            return sorted(self._uploaded, key=lambda item: item.local_relative_path)
        try:
            self.flush()
        finally:
            self._shutdown_executor(wait=True)
        self._is_drained = True
        return sorted(self._uploaded, key=lambda item: item.local_relative_path)

    def _wait_for_one(self) -> None:
        completed, _ = concurrent.futures.wait(
            self._futures,
            return_when=concurrent.futures.FIRST_COMPLETED,
        )
        self._collect_futures(completed)

    def _collect_completed(self) -> None:
        completed = {future for future in self._futures if future.done()}
        self._collect_futures(completed)

    def _collect_futures(
        self,
        completed: set[concurrent.futures.Future[UploadedObject]],
    ) -> None:
        for future in completed:
            self._futures.remove(future)
            pending = self._pending_by_future.pop(future)
            self._pending_bytes -= pending.size_bytes
            self._uploaded.append(future.result())

    def _record_failure_and_close(self, error: Exception) -> None:
        self._drain_error = error
        self.cancel()

    def _shutdown_executor(self, *, wait: bool) -> None:
        with self._state_lock:
            if self._is_closed:
                return
            self._executor.shutdown(wait=wait, cancel_futures=True)
            self._is_closed = True

    def _upload_one(self, pending: PendingUpload) -> UploadedObject:
        upload_started = time.perf_counter()
        self._cancellation.raise_if_cancelled()
        local_sha256 = _sha256_file(pending.local_path, self._cancellation)
        object_key = _join_object_key(self._key_prefix, pending.relative_path)
        reconciled_head = _put_s3_object_if_absent(
            bucket=self._bucket,
            object_key=object_key,
            local_path=pending.local_path,
            local_sha256=local_sha256,
            retry_policy=self._retry_policy,
            cancellation=self._cancellation,
            aws_environment=self._aws_environment,
        )
        self._cancellation.raise_if_cancelled()
        verify_started = time.perf_counter()
        head_payload = (
            reconciled_head
            if reconciled_head is not None
            else _head_s3_object_with_checksum(
                bucket=self._bucket,
                object_key=object_key,
                retry_policy=self._retry_policy,
                cancellation=self._cancellation,
                aws_environment=self._aws_environment,
            )
        )
        self._cancellation.raise_if_cancelled()
        uploaded_size = _require_int(head_payload, "ContentLength")
        if uploaded_size != pending.size_bytes:
            raise RuntimeError(
                f"Uploaded gradient shard size mismatch for {pending.local_path}: "
                f"local={pending.size_bytes}, remote={uploaded_size}"
            )
        remote_sha256 = _s3_head_sha256_hex(head_payload, f"s3://{self._bucket}/{object_key}")
        if remote_sha256 != local_sha256:
            raise RuntimeError(
                f"Uploaded gradient shard checksum mismatch for {pending.local_path}: "
                f"local={local_sha256}, remote={remote_sha256}"
            )
        verify_duration = time.perf_counter() - verify_started
        uploaded = UploadedObject(
            local_relative_path=pending.relative_path,
            s3_key=object_key,
            size_bytes=uploaded_size,
        )
        delete_action = (
            pending.local_path.unlink if self._delete_local_after_verify and not pending.retain_local else None
        )
        self._cancellation.commit(delete_action)
        object_duration = time.perf_counter() - upload_started
        with self._telemetry_lock:
            self._verify_durations_seconds.append(verify_duration)
            self._object_durations_seconds.append(object_duration)
        return uploaded


def upload_create_only_files(
    *,
    root: Path,
    paths: list[Path],
    s3_prefix: str,
    workers: int,
    aws_environment: Mapping[str, str] | None = None,
) -> list[UploadedObject]:
    if not paths:
        raise ValueError("paths must be nonempty")
    resolved_root = root.resolve(strict=True)
    uploader = StreamingUploader(
        s3_prefix=s3_prefix,
        workers=workers,
        delete_local_after_verify=False,
        rank=0,
        require_rank_owned_paths=False,
        aws_environment=aws_environment,
    )
    for path in sorted(paths):
        resolved_path = path.resolve(strict=True)
        try:
            relative_path = resolved_path.relative_to(resolved_root).as_posix()
        except ValueError as error:
            raise ValueError(f"upload path is outside root: {path}") from error
        uploader.enqueue(resolved_path, relative_path, retain_local=True)
    return uploader.drain()


def upload_verified_file(
    *,
    root: Path,
    path: Path,
    s3_prefix: str,
    aws_environment: Mapping[str, str] | None = None,
) -> UploadedObject:
    """Upload one replaceable file and verify its full-object checksum immediately."""
    resolved_root = root.resolve(strict=True)
    resolved_path = path.resolve(strict=True)
    try:
        relative_path = resolved_path.relative_to(resolved_root).as_posix()
    except ValueError as error:
        raise ValueError(f"upload path is outside root: {path}") from error
    bucket, key_prefix = _parse_s3_uri(s3_prefix)
    object_key = _join_object_key(key_prefix, relative_path)
    cancellation = _UploadCancellation()
    local_sha256 = _sha256_file(resolved_path, cancellation)
    uploaded_size = resolved_path.stat().st_size
    if uploaded_size <= 0:
        raise ValueError(f"upload file must be nonempty: {path}")
    reconciled_head = _put_s3_object(
        bucket=bucket,
        object_key=object_key,
        local_path=resolved_path,
        local_sha256=local_sha256,
        retry_policy=_DEFAULT_RETRY_POLICY,
        cancellation=cancellation,
        create_only=False,
        if_match=None,
        aws_environment=aws_environment,
    )
    head_payload = (
        reconciled_head
        if reconciled_head is not None
        else _head_s3_object_with_checksum(
            bucket=bucket,
            object_key=object_key,
            retry_policy=_DEFAULT_RETRY_POLICY,
            cancellation=cancellation,
            aws_environment=aws_environment,
        )
    )
    remote_size = _require_int(head_payload, "ContentLength")
    if remote_size != uploaded_size:
        raise RuntimeError(
            f"Uploaded file size mismatch for {resolved_path}: local={uploaded_size}, remote={remote_size}"
        )
    remote_sha256 = _s3_head_sha256_hex(head_payload, f"s3://{bucket}/{object_key}")
    if remote_sha256 != local_sha256:
        raise RuntimeError(
            f"Uploaded file checksum mismatch for {resolved_path}: local={local_sha256}, remote={remote_sha256}"
        )
    return UploadedObject(
        local_relative_path=relative_path,
        s3_key=object_key,
        size_bytes=remote_size,
    )


def upload_conditional_file(
    *,
    root: Path,
    path: Path,
    s3_prefix: str,
    expected_remote_sha256: str | None,
    aws_environment: Mapping[str, str] | None = None,
) -> UploadedObject:
    """Transition one shared object only if its exact predecessor is still current."""
    resolved_root = root.resolve(strict=True)
    resolved_path = path.resolve(strict=True)
    try:
        relative_path = resolved_path.relative_to(resolved_root).as_posix()
    except ValueError as error:
        raise ValueError(f"upload path is outside root: {path}") from error
    bucket, key_prefix = _parse_s3_uri(s3_prefix)
    object_key = _join_object_key(key_prefix, relative_path)
    cancellation = _UploadCancellation()
    local_sha256 = _sha256_file(resolved_path, cancellation)
    uploaded_size = resolved_path.stat().st_size
    if uploaded_size <= 0:
        raise ValueError(f"upload file must be nonempty: {path}")
    try:
        predecessor_head = _head_s3_object_with_checksum(
            bucket=bucket,
            object_key=object_key,
            retry_policy=_DEFAULT_RETRY_POLICY,
            cancellation=cancellation,
            aws_environment=aws_environment,
        )
    except subprocess.CalledProcessError as error:
        if not _called_process_not_found(error):
            raise
        predecessor_head = None
    if predecessor_head is None:
        if expected_remote_sha256 is not None:
            raise RuntimeError(f"Conditional upload predecessor is missing: s3://{bucket}/{object_key}")
        create_only = True
        if_match = None
    else:
        predecessor_sha256 = _s3_head_sha256_hex(predecessor_head, f"s3://{bucket}/{object_key}")
        if predecessor_sha256 == local_sha256:
            return UploadedObject(
                local_relative_path=relative_path,
                s3_key=object_key,
                size_bytes=uploaded_size,
            )
        if expected_remote_sha256 is None or predecessor_sha256 != expected_remote_sha256:
            raise RuntimeError(
                f"Conditional upload predecessor differs for s3://{bucket}/{object_key}: "
                f"expected={expected_remote_sha256}, remote={predecessor_sha256}"
            )
        etag = predecessor_head.get("ETag")
        if not isinstance(etag, str) or not etag:
            raise RuntimeError(f"Conditional upload predecessor lacks an ETag: s3://{bucket}/{object_key}")
        create_only = False
        if_match = etag
    reconciled_head = _put_s3_object(
        bucket=bucket,
        object_key=object_key,
        local_path=resolved_path,
        local_sha256=local_sha256,
        retry_policy=_DEFAULT_RETRY_POLICY,
        cancellation=cancellation,
        create_only=create_only,
        if_match=if_match,
        aws_environment=aws_environment,
    )
    head_payload = (
        reconciled_head
        if reconciled_head is not None
        else _head_s3_object_with_checksum(
            bucket=bucket,
            object_key=object_key,
            retry_policy=_DEFAULT_RETRY_POLICY,
            cancellation=cancellation,
            aws_environment=aws_environment,
        )
    )
    remote_size = _require_int(head_payload, "ContentLength")
    remote_sha256 = _s3_head_sha256_hex(head_payload, f"s3://{bucket}/{object_key}")
    if remote_size != uploaded_size or remote_sha256 != local_sha256:
        raise RuntimeError(f"Conditional upload did not publish the exact local file: {resolved_path}")
    return UploadedObject(
        local_relative_path=relative_path,
        s3_key=object_key,
        size_bytes=remote_size,
    )


def read_create_only_file(
    *,
    root: Path,
    path: Path,
    s3_prefix: str,
    aws_environment: Mapping[str, str] | None = None,
) -> bytes | None:
    resolved_root = root.resolve(strict=True)
    resolved_path = path.resolve(strict=False)
    try:
        relative_path = resolved_path.relative_to(resolved_root).as_posix()
    except ValueError as error:
        raise ValueError(f"read path is outside root: {path}") from error
    bucket, key_prefix = _parse_s3_uri(s3_prefix)
    object_key = _join_object_key(key_prefix, relative_path)
    cancellation = _UploadCancellation()
    with tempfile.TemporaryDirectory(prefix=".create_only_read.", dir=resolved_root) as temporary_directory:
        temporary_path = Path(temporary_directory) / "object"
        try:
            _run_aws_cli_with_retries(
                command=[
                    "aws",
                    "s3api",
                    "get-object",
                    "--bucket",
                    bucket,
                    "--key",
                    object_key,
                    "--output",
                    "json",
                    "--no-cli-pager",
                    str(temporary_path),
                ],
                timeout_seconds=_DEFAULT_RETRY_POLICY.command_timeout_seconds,
                max_attempts=_DEFAULT_RETRY_POLICY.head_max_attempts,
                retry_base_seconds=_DEFAULT_RETRY_POLICY.retry_base_seconds,
                retry_max_seconds=_DEFAULT_RETRY_POLICY.retry_max_seconds,
                log_event="create_only_s3_read_failed",
                is_permanent_failure=_s3_not_found,
                cancellation=cancellation,
                aws_environment=aws_environment,
            )
        except subprocess.CalledProcessError as error:
            if _called_process_not_found(error):
                return None
            raise
        return temporary_path.read_bytes()


def restore_create_only_files(
    *,
    root: Path,
    paths: list[Path],
    s3_prefix: str,
    workers: int,
    aws_environment: Mapping[str, str] | None = None,
) -> list[Path]:
    if not paths:
        raise ValueError("paths must be nonempty")
    if workers <= 0:
        raise ValueError("workers must be positive")
    resolved_root = root.resolve(strict=True)
    relative_paths: dict[str, Path] = {}
    for path in paths:
        resolved_path = path.resolve(strict=False)
        try:
            relative_path = resolved_path.relative_to(resolved_root).as_posix()
        except ValueError as error:
            raise ValueError(f"restore path is outside root: {path}") from error
        relative_paths[relative_path] = resolved_path
    if len(relative_paths) != len(paths):
        raise ValueError("restore paths must be unique")
    parent_paths = {Path(relative_path).parent.as_posix() for relative_path in relative_paths}
    if len(parent_paths) != 1:
        raise ValueError("restore paths must share one parent directory")

    bucket, key_prefix = _parse_s3_uri(s3_prefix)
    relative_parent = next(iter(parent_paths))
    object_parent = _join_object_key(key_prefix, relative_parent)
    cancellation = _UploadCancellation()
    listing = _run_aws_cli_with_retries(
        command=[
            "aws",
            "s3api",
            "list-objects-v2",
            "--bucket",
            bucket,
            "--prefix",
            f"{object_parent}/",
            "--max-keys",
            "1000",
            "--output",
            "json",
            "--no-cli-pager",
        ],
        timeout_seconds=_DEFAULT_RETRY_POLICY.command_timeout_seconds,
        max_attempts=_DEFAULT_RETRY_POLICY.head_max_attempts,
        retry_base_seconds=_DEFAULT_RETRY_POLICY.retry_base_seconds,
        retry_max_seconds=_DEFAULT_RETRY_POLICY.retry_max_seconds,
        log_event="create_only_s3_list_failed",
        is_permanent_failure=None,
        cancellation=cancellation,
        aws_environment=aws_environment,
    )
    listing_payload = json.loads(listing.stdout)
    if not isinstance(listing_payload, dict):
        raise TypeError(f"Expected S3 list-objects-v2 JSON object, got {type(listing_payload).__name__}")
    if listing_payload.get("IsTruncated", False):
        raise RuntimeError(f"S3 label chunk listing was unexpectedly truncated under s3://{bucket}/{object_parent}/")
    contents = listing_payload.get("Contents", [])
    if not isinstance(contents, list):
        raise TypeError("S3 list-objects-v2 Contents must be a list")
    remote_keys: set[str] = set()
    for item in contents:
        if not isinstance(item, dict) or not isinstance(item.get("Key"), str):
            raise TypeError("S3 list-objects-v2 Contents rows must contain string Key values")
        remote_keys.add(item["Key"])

    expected_by_key = {
        _join_object_key(key_prefix, relative_path): destination
        for relative_path, destination in relative_paths.items()
    }
    unexpected_keys = remote_keys - set(expected_by_key)
    if unexpected_keys:
        raise ValueError(f"Unexpected create-only S3 objects: {sorted(unexpected_keys)}")
    restore_items = [
        (object_key, destination)
        for object_key, destination in expected_by_key.items()
        if object_key in remote_keys and not destination.is_file()
    ]
    if not restore_items:
        return []

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(restore_items))) as executor:
        futures = [
            executor.submit(
                _restore_create_only_file,
                bucket=bucket,
                object_key=object_key,
                destination=destination,
                cancellation=cancellation,
                aws_environment=aws_environment,
            )
            for object_key, destination in restore_items
        ]
        try:
            restored = [future.result() for future in futures]
        except Exception:
            cancellation.cancel()
            raise
    return sorted(restored)


def _restore_create_only_file(
    *,
    bucket: str,
    object_key: str,
    destination: Path,
    cancellation: _UploadCancellation,
    aws_environment: Mapping[str, str] | None,
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    temporary_path.unlink()
    try:
        result = _run_aws_cli_with_retries(
            command=[
                "aws",
                "s3api",
                "get-object",
                "--bucket",
                bucket,
                "--key",
                object_key,
                "--output",
                "json",
                "--no-cli-pager",
                str(temporary_path),
            ],
            timeout_seconds=_DEFAULT_RETRY_POLICY.command_timeout_seconds,
            max_attempts=_DEFAULT_RETRY_POLICY.head_max_attempts,
            retry_base_seconds=_DEFAULT_RETRY_POLICY.retry_base_seconds,
            retry_max_seconds=_DEFAULT_RETRY_POLICY.retry_max_seconds,
            log_event="create_only_s3_get_failed",
            is_permanent_failure=None,
            cancellation=cancellation,
            aws_environment=aws_environment,
        )
        payload = json.loads(result.stdout)
        if not isinstance(payload, dict):
            raise TypeError(f"Expected S3 get-object JSON object, got {type(payload).__name__}")
        expected_size = _require_int(payload, "ContentLength")
        actual_size = temporary_path.stat().st_size
        if actual_size != expected_size:
            raise RuntimeError(
                f"Restored object size mismatch for s3://{bucket}/{object_key}: "
                f"expected={expected_size}, actual={actual_size}"
            )
        try:
            os.link(temporary_path, destination)
        except FileExistsError as error:
            if destination.stat().st_size != expected_size:
                raise ValueError(
                    f"Existing create-only restore destination has the wrong size: {destination}"
                ) from error
        return destination
    finally:
        temporary_path.unlink(missing_ok=True)


def _put_s3_object_if_absent(
    *,
    bucket: str,
    object_key: str,
    local_path: Path,
    local_sha256: str,
    retry_policy: AwsRetryPolicy,
    cancellation: _UploadCancellation,
    aws_environment: Mapping[str, str] | None,
) -> dict[str, object] | None:
    return _put_s3_object(
        bucket=bucket,
        object_key=object_key,
        local_path=local_path,
        local_sha256=local_sha256,
        retry_policy=retry_policy,
        cancellation=cancellation,
        create_only=True,
        if_match=None,
        aws_environment=aws_environment,
    )


def _put_s3_object(
    *,
    bucket: str,
    object_key: str,
    local_path: Path,
    local_sha256: str,
    retry_policy: AwsRetryPolicy,
    cancellation: _UploadCancellation,
    create_only: bool,
    if_match: str | None,
    aws_environment: Mapping[str, str] | None,
) -> dict[str, object] | None:
    if create_only and if_match is not None:
        raise ValueError("S3 upload cannot require both object absence and a matching ETag")
    command = [
        "aws",
        "s3api",
        "put-object",
        "--bucket",
        bucket,
        "--key",
        object_key,
        "--body",
        str(local_path),
        "--checksum-algorithm",
        "SHA256",
        "--checksum-sha256",
        _sha256_hex_to_base64(local_sha256),
        "--output",
        "json",
        "--no-cli-pager",
    ]
    if create_only:
        command.extend(("--if-none-match", "*"))
    elif if_match is not None:
        command.extend(("--if-match", if_match))
    _require_aws_cli(aws_environment)
    for attempt in range(1, retry_policy.upload_max_attempts + 1):
        cancellation.raise_if_cancelled()
        result = _run_aws_cli(
            command=command,
            timeout_seconds=retry_policy.command_timeout_seconds,
            cancellation=cancellation,
            aws_environment=aws_environment,
        )
        cancellation.raise_if_cancelled()
        if result.returncode == 0:
            return None
        reconciled_head: dict[str, object] | None = None
        try:
            reconciled_head = _head_s3_object_with_checksum(
                bucket=bucket,
                object_key=object_key,
                retry_policy=retry_policy,
                cancellation=cancellation,
                aws_environment=aws_environment,
            )
        except subprocess.CalledProcessError as error:
            if not _called_process_not_found(error) and attempt == retry_policy.upload_max_attempts:
                raise
        if reconciled_head is not None:
            remote_size = _require_int(reconciled_head, "ContentLength")
            remote_sha256 = _s3_head_sha256_hex(reconciled_head, f"s3://{bucket}/{object_key}")
            if create_only or (remote_size == local_path.stat().st_size and remote_sha256 == local_sha256):
                return reconciled_head
        logger.warning(
            "gradient_s3_put_failed",
            command=list(command[:3]),
            attempt=attempt,
            max_attempts=retry_policy.upload_max_attempts,
            returncode=result.returncode,
            stderr=result.stderr[-4000:],
        )
        if attempt == retry_policy.upload_max_attempts:
            raise subprocess.CalledProcessError(
                result.returncode,
                command,
                output=result.stdout,
                stderr=result.stderr,
            )
        retry_seconds = min(
            retry_policy.retry_base_seconds * 2 ** (attempt - 1),
            retry_policy.retry_max_seconds,
        )
        if cancellation.wait(retry_seconds):
            raise UploadCancelledError("Streaming upload was cancelled during AWS retry backoff")
    raise RuntimeError("S3 upload retry loop exited without returning or raising")


def _head_s3_object_with_checksum(
    bucket: str,
    object_key: str,
    retry_policy: AwsRetryPolicy,
    cancellation: _UploadCancellation,
    aws_environment: Mapping[str, str] | None,
) -> dict[str, object]:
    result = _run_aws_cli_with_retries(
        command=[
            "aws",
            "s3api",
            "head-object",
            "--bucket",
            bucket,
            "--key",
            object_key,
            "--checksum-mode",
            "ENABLED",
            "--output",
            "json",
            "--no-cli-pager",
        ],
        timeout_seconds=retry_policy.command_timeout_seconds,
        max_attempts=retry_policy.head_max_attempts,
        retry_base_seconds=retry_policy.retry_base_seconds,
        retry_max_seconds=retry_policy.retry_max_seconds,
        log_event="gradient_s3_head_failed",
        is_permanent_failure=_s3_not_found,
        cancellation=cancellation,
        aws_environment=aws_environment,
    )
    payload = json.loads(result.stdout)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected S3 head-object JSON object, got {type(payload).__name__}")
    return payload


def _run_aws_cli_with_retries(
    command: Sequence[str],
    timeout_seconds: int,
    max_attempts: int,
    retry_base_seconds: float,
    retry_max_seconds: float,
    log_event: str,
    is_permanent_failure: Callable[[subprocess.CompletedProcess[str]], bool] | None,
    cancellation: _UploadCancellation,
    aws_environment: Mapping[str, str] | None,
) -> subprocess.CompletedProcess[str]:
    _require_aws_cli(aws_environment)
    for attempt in range(1, max_attempts + 1):
        cancellation.raise_if_cancelled()
        result = _run_aws_cli(
            command=command,
            timeout_seconds=timeout_seconds,
            cancellation=cancellation,
            aws_environment=aws_environment,
        )
        cancellation.raise_if_cancelled()
        if result.returncode == 0:
            return result
        is_permanent = is_permanent_failure is not None and is_permanent_failure(result)
        logger.warning(
            log_event,
            command=list(command[:3]),
            attempt=attempt,
            max_attempts=max_attempts,
            returncode=result.returncode,
            is_permanent_failure=is_permanent,
            stderr=result.stderr[-4000:],
        )
        if is_permanent or attempt == max_attempts:
            raise subprocess.CalledProcessError(
                result.returncode,
                list(command),
                output=result.stdout,
                stderr=result.stderr,
            )
        retry_seconds = min(retry_base_seconds * 2 ** (attempt - 1), retry_max_seconds)
        if cancellation.wait(retry_seconds):
            raise UploadCancelledError("Streaming upload was cancelled during AWS retry backoff")
    raise RuntimeError("AWS CLI retry loop exited without returning or raising")


def _require_aws_cli(aws_environment: Mapping[str, str] | None) -> None:
    search_path = None if aws_environment is None else aws_environment.get("PATH", os.defpath)
    if shutil.which("aws", path=search_path) is None:
        raise FileNotFoundError("aws CLI is required for gradient S3 uploads")


def _run_aws_cli(
    command: Sequence[str],
    timeout_seconds: int,
    cancellation: _UploadCancellation,
    aws_environment: Mapping[str, str] | None,
) -> subprocess.CompletedProcess[str]:
    cancellation.raise_if_cancelled()
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        env=None if aws_environment is None else dict(aws_environment),
    )
    cancellation.register_process(process)
    started = time.monotonic()
    try:
        while True:
            if cancellation.is_cancelled:
                stdout, stderr = _terminate_and_collect_process(process)
                raise UploadCancelledError(
                    f"Streaming upload cancelled active AWS CLI command: {list(command[:3])}; "
                    f"stdout={stdout[-1000:]!r}, stderr={stderr[-1000:]!r}"
                )
            elapsed = time.monotonic() - started
            remaining = timeout_seconds - elapsed
            if remaining <= 0:
                stdout, stderr = _terminate_and_collect_process(process)
                timeout_message = f"AWS CLI command timed out after {timeout_seconds} seconds"
                return subprocess.CompletedProcess(
                    args=list(command),
                    returncode=124,
                    stdout=stdout,
                    stderr=f"{timeout_message}\n{stderr}" if stderr else timeout_message,
                )
            try:
                stdout, stderr = process.communicate(timeout=min(_PROCESS_POLL_SECONDS, remaining))
            except subprocess.TimeoutExpired:
                continue
            cancellation.raise_if_cancelled()
            if process.returncode is None:
                raise RuntimeError("AWS CLI communicate returned without a process return code")
            return subprocess.CompletedProcess(
                args=list(command),
                returncode=process.returncode,
                stdout=stdout,
                stderr=stderr,
            )
    finally:
        cancellation.unregister_process(process)


def _signal_process_group(process: subprocess.Popen[str], signal_number: signal.Signals) -> None:
    try:
        os.killpg(process.pid, signal_number)
    except ProcessLookupError:
        return


def _terminate_and_collect_process(process: subprocess.Popen[str]) -> tuple[str, str]:
    _signal_process_group(process, signal.SIGTERM)
    try:
        stdout, stderr = process.communicate(timeout=_PROCESS_TERMINATE_SECONDS)
    except subprocess.TimeoutExpired:
        _signal_process_group(process, signal.SIGKILL)
        try:
            stdout, stderr = process.communicate(timeout=_PROCESS_KILL_SECONDS)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f"AWS CLI process {process.pid} did not exit after SIGKILL") from error
    return _subprocess_output(stdout), _subprocess_output(stderr)


def _subprocess_output(output: str | bytes | None) -> str:
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    return output.decode("utf-8", errors="replace")


def _s3_not_found(result: subprocess.CompletedProcess[str]) -> bool:
    return any(marker in result.stderr for marker in ("(404)", "NoSuchKey", "Not Found", "does not exist"))


def _called_process_not_found(error: subprocess.CalledProcessError) -> bool:
    stderr = _subprocess_output(error.stderr)
    return any(marker in stderr for marker in ("(404)", "NoSuchKey", "Not Found", "does not exist"))


def _parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    parsed = urlparse(s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Expected s3://bucket/key URI, got {s3_uri!r}")
    return parsed.netloc, parsed.path.lstrip("/").rstrip("/")


def _validate_relative_key(value: str) -> str:
    relative_path = Path(value)
    if not value or relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"S3 key must be a safe relative path, got {value!r}")
    return relative_path.as_posix()


def _require_rank_owned_path(parts: Sequence[str], rank: int, field_name: str) -> None:
    encoded_ranks = [int(match.group(1)) for part in parts if (match := _RANK_COMPONENT.fullmatch(part))]
    if encoded_ranks != [rank]:
        raise ValueError(f"{field_name} must contain exactly rank_{rank:02d}, got rank components {encoded_ranks}")


def _join_object_key(prefix: str, relative_path: str) -> str:
    if not prefix:
        return relative_path
    return f"{prefix}/{relative_path}"


def _sha256_file(path: Path, cancellation: _UploadCancellation | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            if cancellation is not None:
                cancellation.raise_if_cancelled()
            digest.update(chunk)
    if cancellation is not None:
        cancellation.raise_if_cancelled()
    return digest.hexdigest()


def _validate_sha256(value: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"Expected lowercase SHA-256 hex digest, got {value!r}")


def _sha256_hex_to_base64(value: str) -> str:
    _validate_sha256(value)
    return base64.b64encode(bytes.fromhex(value)).decode("ascii")


def _s3_head_sha256_hex(payload: dict[str, object], s3_uri: str) -> str:
    checksum_type = payload.get("ChecksumType")
    if checksum_type is not None and checksum_type != "FULL_OBJECT":
        raise RuntimeError(f"S3 checksum for {s3_uri} is not a full-object checksum: {checksum_type}")
    checksum = payload["ChecksumSHA256"]
    if not isinstance(checksum, str):
        raise TypeError(f"ChecksumSHA256 for {s3_uri} must be a string")
    return base64.b64decode(checksum, validate=True).hex()


def _require_int(payload: dict[str, object], key: str) -> int:
    value = payload[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"S3 {key} must be an int, got {value!r}")
    return value
