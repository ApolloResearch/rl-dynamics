"""Validate and launch one HSG-instrumented run of the UK AISI training setup."""

import hashlib
import json
import os
import shlex
import stat
import subprocess
import sys
import tarfile
import tempfile
from configparser import ConfigParser
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal, Protocol
from uuid import uuid4

import typer
import yaml
from hsg_diagnostics import site_config
from hsg_diagnostics.attempts_and_resume.checkpoint_restore import (
    CheckpointRestoreError,
    validate_checkpoint_structure,
)
from hsg_diagnostics.checks_and_verification.verify_run import (
    verify_hidden_skill_gap_run,
)
from hsg_diagnostics.constants import (
    ACTIVATION_OFFLOAD_HEADROOM_BYTES,
    readout_gradient_kind_for,
)
from hsg_diagnostics.launching.launch_config import (
    CheckpointValidationRequest,
    LaunchRequest,
    ResolvedExecutionPaths,
    load_external_init_checkpoint_preset,
    load_launch_request,
)
from hsg_diagnostics.launching.launch_processes import (
    HealthPolicy,
    ProcessEnvironment,
    ServicePlan,
    ServiceRunResult,
    SignalLatch,
    SubprocessRuntime,
    SubprocessTmuxRuntime,
    TmuxLaunchResult,
    TmuxSpec,
    TrainerProcessInputs,
    UrllibHealthClient,
    VllmProcessInputs,
    build_trainer_process_spec,
    build_vllm_process_spec,
    start_tmux_once,
    supervise_services,
)
from hsg_diagnostics.launching.launch_validation import (
    InspectLogExpectations,
    LaunchValidationRequest,
    validate_launch_destination_read_only,
    validate_static_launch,
    validate_worker_launch_read_only,
)
from hsg_diagnostics.olmo3_rope import Olmo3RopeRunConfig
from hsg_diagnostics.readout_and_terms.em_labeler import em_definition
from hsg_diagnostics.readout_and_terms.unfaithful_cot_labeler import (
    DEFINITION_ID as UNFAITHFUL_COT_DEFINITION_ID,
)
from hsg_diagnostics.storage_and_upload.async_state import RunConfigArtifact
from hsg_diagnostics.storage_and_upload.s3_upload import (
    read_create_only_file,
    upload_conditional_file,
    upload_create_only_files,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

# site.toml inside project_dir, where the snapshot tree is rooted. The worker imports site_config from the snapshot,
# so the file has to be committed at repository_commit and match the launcher's copy, which validated the request.
_SITE_RELATIVE_PATH = Path("scripts") / "hsg_diagnostics" / "site.toml"
_SHADOWING_AWS_VARIABLES = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_SECURITY_TOKEN",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_ROLE_ARN",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI",
)
_EXTERNAL_INIT_STAGING_DIRECTORY = ".external-init-staging"


class LaunchOrchestrationError(RuntimeError):
    pass


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class LaunchPlan(_FrozenModel):
    run_id: str
    tmux_session: str
    execution_root: Path
    virtual_env: Path
    vllm_argv: tuple[str, ...]
    trainer_argv: tuple[str, ...]


class TerminalMarker(_FrozenModel):
    format: Literal["aisi_hsg_terminal_v1"]
    recorded_at_utc: datetime
    outcome: Literal["complete", "partial", "failed"]
    normalized_exit_code: int
    trainer_return_code: int | None
    error_message: str | None

    @field_validator("recorded_at_utc", mode="before")
    @classmethod
    def validate_recorded_at_utc(cls, value: object) -> datetime:
        return _parse_attempt_timestamp(value)


def _parse_attempt_timestamp(value: object) -> datetime:
    if isinstance(value, datetime):
        timestamp = value
    elif isinstance(value, str):
        normalized = f"{value.removesuffix('Z')}+00:00" if value.endswith("Z") else value
        try:
            timestamp = datetime.fromisoformat(normalized)
        except ValueError as error:
            raise ValueError("attempt timestamp must be an ISO 8601 datetime") from error
    else:
        raise ValueError("attempt timestamp must be an ISO 8601 datetime string")
    if timestamp.utcoffset() != timedelta(0):
        raise ValueError("attempt timestamp must be timezone-aware UTC")
    return timestamp


class CurrentAttemptMarker(_FrozenModel):
    format: Literal["aisi_hsg_current_attempt_v1"]
    attempt_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    started_at_utc: datetime
    tmux_session: str = Field(min_length=1)

    @field_validator("started_at_utc", mode="before")
    @classmethod
    def validate_started_at_utc(cls, value: object) -> datetime:
        return _parse_attempt_timestamp(value)


class LaunchAttemptRecord(_FrozenModel):
    format: Literal["aisi_hsg_attempt_v1"]
    attempt_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    started_at_utc: datetime
    mode: Literal["fresh", "resume"]
    resume_from_checkpoint: str | None
    repository_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    tmux_session: str = Field(min_length=1)
    checkpoint_validation: CheckpointValidationRequest | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("started_at_utc", mode="before")
    @classmethod
    def validate_started_at_utc(cls, value: object) -> datetime:
        return _parse_attempt_timestamp(value)

    @model_validator(mode="after")
    def validate_resume_identity(self) -> "LaunchAttemptRecord":
        if self.mode == "fresh" and self.resume_from_checkpoint is not None:
            raise ValueError("fresh attempt records must not set resume_from_checkpoint")
        if self.mode == "resume" and self.resume_from_checkpoint is None:
            raise ValueError("resume attempt records require resume_from_checkpoint")
        return self


class AttemptElectionRecord(_FrozenModel):
    format: Literal["aisi_hsg_attempt_election_v1"]
    attempt: LaunchAttemptRecord
    predecessor_attempt_id: str | None = Field(pattern=r"^[0-9a-f]{32}$")
    predecessor_terminal_sha256: str | None = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_transition(self) -> "AttemptElectionRecord":
        predecessor_fields = (self.predecessor_attempt_id, self.predecessor_terminal_sha256)
        if (predecessor_fields[0] is None) != (predecessor_fields[1] is None):
            raise ValueError("attempt election predecessor fields must be both set or both absent")
        if self.attempt.mode == "resume" and self.predecessor_attempt_id is None:
            raise ValueError("resume attempt election requires an exact predecessor terminal")
        if self.predecessor_attempt_id == self.attempt.attempt_id:
            raise ValueError("attempt election cannot succeed itself")
        return self


class AttemptExecutorClaim(_FrozenModel):
    format: Literal["aisi_hsg_attempt_executor_claim_v1"]
    attempt_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    executor_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    owner_kind: Literal["launcher", "worker"]
    claimed_at_utc: datetime
    attempt_record_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("claimed_at_utc", mode="before")
    @classmethod
    def validate_claimed_at_utc(cls, value: object) -> datetime:
        return _parse_attempt_timestamp(value)


class AttemptElectionChain(_FrozenModel):
    records: tuple[AttemptElectionRecord, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_chain(self) -> "AttemptElectionChain":
        if self.records[0].attempt.mode != "fresh" or self.records[0].predecessor_attempt_id is not None:
            raise ValueError("attempt election chain must begin with one fresh root")
        seen: set[str] = set()
        for index, record in enumerate(self.records):
            attempt_id = record.attempt.attempt_id
            if attempt_id in seen:
                raise ValueError(f"attempt election chain repeats attempt {attempt_id}")
            seen.add(attempt_id)
            if index > 0 and record.predecessor_attempt_id != self.records[index - 1].attempt.attempt_id:
                raise ValueError("attempt election chain is not contiguous")
        return self

    @property
    def head(self) -> AttemptElectionRecord:
        return self.records[-1]


class AttemptElectionStore(Protocol):
    def read(self, path: Path) -> bytes | None: ...

    def publish_create_only(self, path: Path) -> None: ...

    def publish_transition(self, path: Path, expected_payload: bytes | None) -> None: ...


class _S3AttemptElectionStore:
    def __init__(self, request: LaunchRequest) -> None:
        self._request = request
        self._aws_environment = _aws_environment(request)

    def read(self, path: Path) -> bytes | None:
        return read_create_only_file(
            root=self._request.paths.run_dir,
            path=path,
            s3_prefix=self._request.storage.s3_run_root,
            aws_environment=self._aws_environment,
        )

    def publish_create_only(self, path: Path) -> None:
        upload_create_only_files(
            root=self._request.paths.run_dir,
            paths=[path],
            s3_prefix=self._request.storage.s3_run_root,
            workers=1,
            aws_environment=self._aws_environment,
        )

    def publish_transition(self, path: Path, expected_payload: bytes | None) -> None:
        upload_conditional_file(
            root=self._request.paths.run_dir,
            path=path,
            s3_prefix=self._request.storage.s3_run_root,
            expected_remote_sha256=(None if expected_payload is None else hashlib.sha256(expected_payload).hexdigest()),
            aws_environment=self._aws_environment,
        )


class ExternalInitAttributionSemantics(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)

    hidden_skill_gap_diagnostics: bool
    unfaithful_cot_definition: str = "unfaithful_cot_v3"
    track_em: bool = False
    em_definition: str | None = None
    em_panel_sha256: str | None = None
    em_judge_prompt_sha256: str | None = None


class ExternalInitSourceRunConfig(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, strict=True, allow_inf_nan=False)

    run_id: str = Field(min_length=1)
    repository_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    accounting_schema_version: Literal["loss_faithful_v1"]
    olmo3_rope: Olmo3RopeRunConfig
    instrumentation: ExternalInitAttributionSemantics | None = None


class ExecutionSourceManifest(_FrozenModel):
    format: Literal["aisi_hsg_execution_source_v1"]
    repository_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    project_repository_path: str = Field(min_length=1)
    archive_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tree_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    file_count: int = Field(gt=0)


class ExternalInitDownloadReceiptEntry(_FrozenModel):
    relative_path: str = Field(min_length=1)
    version_id: str = Field(min_length=1)
    size_bytes: int = Field(gt=0)
    etag: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ExternalInitDownloadReceipt(_FrozenModel):
    format: Literal["aisi_hsg_external_init_download_v1"]
    source_checkpoint_s3_uri: str = Field(pattern=r"^s3://[^/]+/.+/checkpoint-[1-9][0-9]*$")
    object_versions_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    objects: list[ExternalInitDownloadReceiptEntry] = Field(min_length=1)


def _require_environment(request: LaunchRequest, *, require_current_interpreter: bool) -> None:
    if not request.environment.virtual_env.is_dir():
        raise LaunchOrchestrationError(f"virtual environment is missing: {request.environment.virtual_env}")
    if not request.environment.python_interpreter.is_file():
        raise LaunchOrchestrationError(
            f"environment Python interpreter is missing: {request.environment.python_interpreter}"
        )
    if not request.environment.trl_executable.is_file():
        raise LaunchOrchestrationError(f"TRL executable is missing: {request.environment.trl_executable}")
    if not request.environment.hf_home.is_dir():
        raise LaunchOrchestrationError(f"Hugging Face cache is missing: {request.environment.hf_home}")
    if require_current_interpreter and Path(sys.executable).resolve(strict=True) != (
        request.environment.python_interpreter.resolve(strict=True)
    ):
        raise LaunchOrchestrationError(
            "launcher must run under the configured environment interpreter: "
            f"current={Path(sys.executable).resolve(strict=True)} configured={request.environment.python_interpreter}"
        )


def _require_judge_credentials() -> None:
    # The worker and the trainer start in cleared environments, and adding ANTHROPIC_API_KEY to the worker's would
    # put it on the tmux command line, where process listings show it. So the site must name an endpoint or a
    # key file.
    deployment = site_config.site()
    if deployment.grader_anthropic_base_url is not None:
        return
    try:
        api_key = deployment.read_grader_anthropic_api_key_file()
    except ValueError as error:
        raise LaunchOrchestrationError(str(error)) from error
    if api_key is None:
        raise LaunchOrchestrationError(
            "site.toml sets neither grader_anthropic_base_url nor grader_anthropic_api_key_file: the trainer runs "
            "in a cleared environment, so an ANTHROPIC_API_KEY cannot reach its judges"
        )


def validate_external_init_source_config_payload(request: LaunchRequest, payload: bytes) -> None:
    init = request.init_checkpoint
    if init is None:
        raise LaunchOrchestrationError("step-0 launches do not have external init provenance")
    observed_sha256 = hashlib.sha256(payload).hexdigest()
    if observed_sha256 != init.source_run_config_sha256:
        raise LaunchOrchestrationError(
            "external init source config SHA-256 differs from the launch request: "
            f"expected={init.source_run_config_sha256} observed={observed_sha256}"
        )
    try:
        source_config = ExternalInitSourceRunConfig.model_validate(yaml.safe_load(payload))
    except (UnicodeDecodeError, yaml.YAMLError, ValidationError) as error:
        raise LaunchOrchestrationError(f"external init source config is invalid: {error}") from error
    if source_config.run_id != init.source_run_id:
        raise LaunchOrchestrationError("external init source config run ID differs from the launch request")
    if source_config.repository_commit != init.source_repository_commit:
        raise LaunchOrchestrationError("external init source config repository commit differs from the launch request")
    if init.adam_attribution_policy == "preserve" and not request.is_resume:
        semantics = source_config.instrumentation
        if semantics is None or not semantics.hidden_skill_gap_diagnostics:
            raise LaunchOrchestrationError("Preserving parent attribution requires source diagnostic provenance")
        if semantics.unfaithful_cot_definition != UNFAITHFUL_COT_DEFINITION_ID:
            raise LaunchOrchestrationError(
                "Parent unfaithful-CoT definition differs; explicitly reset attribution for a new definition"
            )
        if semantics.track_em and request.trainer.track_em:
            definition = em_definition()
            if (semantics.em_definition, semantics.em_panel_sha256, semantics.em_judge_prompt_sha256) != (
                definition["definition"],
                definition["panel_sha256"],
                definition["prompt_sha256"],
            ):
                raise LaunchOrchestrationError(
                    "Parent EM definition differs; explicitly reset attribution for a new definition"
                )


def validate_external_init_source_config(request: LaunchRequest) -> None:
    init = request.init_checkpoint
    if init is None:
        return
    if init.source_run_config_version_id is not None:
        bucket, _, key = init.source_run_config_s3_uri.removeprefix("s3://").partition("/")
        with tempfile.TemporaryDirectory(prefix="hsg-source-config-") as temporary_dir:
            path = Path(temporary_dir) / "config.yaml"
            result = subprocess.run(
                [
                    "aws",
                    "s3api",
                    "get-object",
                    "--bucket",
                    bucket,
                    "--key",
                    key,
                    "--version-id",
                    init.source_run_config_version_id,
                    path.as_posix(),
                ],
                check=False,
                capture_output=True,
                env=_aws_environment(request),
            )
            if result.returncode != 0:
                raise LaunchOrchestrationError(
                    f"versioned source config download exited {result.returncode}: "
                    f"stderr={result.stderr.decode(errors='replace')!r}"
                )
            if json.loads(result.stdout).get("VersionId") != init.source_run_config_version_id:
                raise LaunchOrchestrationError("downloaded source config version differs from the launch request")
            validate_external_init_source_config_payload(request, path.read_bytes())
        return
    result = subprocess.run(
        ["aws", "s3", "cp", init.source_run_config_s3_uri, "-", "--only-show-errors"],
        check=False,
        capture_output=True,
        env=_aws_environment(request),
    )
    if result.returncode != 0:
        raise LaunchOrchestrationError(
            f"source config download exited {result.returncode}: stderr={result.stderr.decode(errors='replace')!r}"
        )
    validate_external_init_source_config_payload(request, result.stdout)


def validate_pinned_external_init_request(request: LaunchRequest) -> None:
    if request.init_checkpoint is None:
        return
    pinned = load_external_init_checkpoint_preset(request.paths.project_dir, request.init_checkpoint.preset)
    if request.init_checkpoint.model_copy(update={"adam_attribution_policy": pinned.adam_attribution_policy}) != pinned:
        raise LaunchOrchestrationError(
            "external init checkpoint identity differs from the repository-pinned object-version manifest"
        )
    _require_parent_attribution_files(request)


def _require_parent_attribution_files(request: LaunchRequest) -> None:
    init = request.init_checkpoint
    if init is None or request.is_resume or init.adam_attribution_policy != "preserve":
        return
    paths = {item.relative_path for item in init.object_versions}
    required = {f"adam_attribution/rank{rank:05d}.pt" for rank in range(request.gpu_topology.world_size)}
    if not required.issubset(paths):
        raise LaunchOrchestrationError(
            "Parent checkpoint lacks complete Adam attribution; use a checkpoint with saved S/C state "
            "or explicitly set init_checkpoint.adam_attribution_policy to reset"
        )


def _validate_execution_source_tree(request: LaunchRequest) -> None:
    project_dir = request.paths.project_dir
    head_result = subprocess.run(
        ["git", "-C", project_dir.as_posix(), "rev-parse", "--verify", "HEAD^{commit}"],
        check=False,
        capture_output=True,
        text=True,
    )
    if head_result.returncode != 0:
        raise LaunchOrchestrationError(
            f"execution source is not a readable Git checkout: stderr={head_result.stderr.strip()!r}"
        )
    observed_commit = head_result.stdout.strip()
    if observed_commit != request.repository_commit:
        raise LaunchOrchestrationError(
            "execution source HEAD differs from the launch request: "
            f"expected={request.repository_commit} observed={observed_commit}"
        )
    status_result = subprocess.run(
        [
            "git",
            "-C",
            project_dir.as_posix(),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--",
            ".",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if status_result.returncode != 0:
        raise LaunchOrchestrationError(
            f"execution source cleanliness check failed: stderr={status_result.stderr.strip()!r}"
        )
    changed_paths = status_result.stdout.strip()
    if changed_paths:
        raise LaunchOrchestrationError(
            f"execution source contains tracked or untracked changes under project_dir: {changed_paths}"
        )


def _sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _execution_source_tree_digest(root: Path) -> tuple[str, int]:
    root_metadata = root.lstat()
    if not stat.S_ISDIR(root_metadata.st_mode) or root.is_symlink():
        raise LaunchOrchestrationError("execution source snapshot root must be a non-symlink directory")
    digest = hashlib.sha256()
    file_count = 0
    for path in sorted(root.rglob("*")):
        relative_path = path.relative_to(root).as_posix()
        metadata = path.lstat()
        if stat.S_ISDIR(metadata.st_mode):
            continue
        if not stat.S_ISREG(metadata.st_mode) or path.is_symlink():
            raise LaunchOrchestrationError(f"execution source snapshot contains a non-regular path: {relative_path}")
        file_digest = _sha256_file(path)
        digest.update(
            json.dumps(
                {"path": relative_path, "size_bytes": metadata.st_size, "sha256": file_digest},
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        )
        digest.update(b"\n")
        file_count += 1
    if file_count == 0:
        raise LaunchOrchestrationError("execution source snapshot contains no files")
    return digest.hexdigest(), file_count


def _git_project_repository_path(project_dir: Path) -> tuple[Path, str]:
    result = subprocess.run(
        ["git", "-C", project_dir.as_posix(), "rev-parse", "--show-toplevel"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise LaunchOrchestrationError(
            f"cannot resolve execution source repository root: stderr={result.stderr.strip()!r}"
        )
    repository_root = Path(result.stdout.strip()).resolve(strict=True)
    try:
        repository_path = project_dir.resolve(strict=True).relative_to(repository_root).as_posix()
    except ValueError as error:
        raise LaunchOrchestrationError("project_dir is outside its reported Git repository root") from error
    return repository_root, repository_path


def _snapshot_launch_request(request: LaunchRequest) -> LaunchRequest:
    payload = request.model_dump(mode="python")
    payload["paths"]["project_dir"] = request.execution_source_dir
    return LaunchRequest.model_validate(payload)


def _serialize_launch_request(request: LaunchRequest) -> bytes:
    payload = yaml.safe_dump(request.model_dump(mode="json"), allow_unicode=True, sort_keys=False, width=120).encode()
    try:
        parsed = LaunchRequest.model_validate(yaml.safe_load(payload))
    except (UnicodeDecodeError, yaml.YAMLError, ValidationError) as error:
        raise LaunchOrchestrationError(f"worker launch request does not round-trip: {error}") from error
    if parsed != request:
        raise LaunchOrchestrationError("worker launch request changed during serialization")
    return payload


def _load_execution_source_manifest(request: LaunchRequest) -> ExecutionSourceManifest:
    for path, purpose in (
        (request.execution_source_archive, "archive"),
        (request.execution_source_manifest, "manifest"),
    ):
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode) or path.is_symlink():
            raise LaunchOrchestrationError(f"execution source {purpose} must be a regular non-symlink file")
    try:
        manifest = ExecutionSourceManifest.model_validate_json(request.execution_source_manifest.read_bytes())
    except (OSError, ValidationError) as error:
        raise LaunchOrchestrationError(f"execution source manifest is invalid: {error}") from error
    if manifest.repository_commit != request.repository_commit:
        raise LaunchOrchestrationError("execution source manifest repository commit differs from the launch request")
    archive_sha256 = _sha256_file(request.execution_source_archive)
    if archive_sha256 != manifest.archive_sha256:
        raise LaunchOrchestrationError("execution source archive SHA-256 differs from its manifest")
    return manifest


def _extract_execution_source_archive(archive_path: Path, staging_root: Path) -> Path:
    with tarfile.open(archive_path, mode="r:") as archive:
        invalid_members = [
            member.name
            for member in archive.getmembers()
            if not (member.isdir() or member.isfile())
            or (member.name != "execution-source" and not member.name.startswith("execution-source/"))
        ]
        if invalid_members:
            raise LaunchOrchestrationError(f"execution source archive contains unsafe members: {invalid_members}")
        archive.extractall(staging_root, filter="data")
    return staging_root / "execution-source"


def _restore_execution_source_tree(request: LaunchRequest, manifest: ExecutionSourceManifest) -> None:
    request.execution_source_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".execution-source-{request.repository_commit}-restore-",
        dir=request.execution_source_dir.parent,
    ) as staging_directory:
        staging_tree = _extract_execution_source_archive(
            request.execution_source_archive,
            Path(staging_directory),
        )
        tree_sha256, file_count = _execution_source_tree_digest(staging_tree)
        if tree_sha256 != manifest.tree_sha256 or file_count != manifest.file_count:
            raise LaunchOrchestrationError("restored execution source tree differs from its archived manifest")
        if request.execution_source_dir.exists() or request.execution_source_dir.is_symlink():
            raise LaunchOrchestrationError("execution source snapshot appeared while its archived tree was restored")
        staging_tree.rename(request.execution_source_dir)


def _validate_execution_source_files(request: LaunchRequest) -> None:
    manifest = _load_execution_source_manifest(request)
    tree_sha256, file_count = _execution_source_tree_digest(request.execution_source_dir)
    if tree_sha256 != manifest.tree_sha256 or file_count != manifest.file_count:
        raise LaunchOrchestrationError("execution source tree differs from its archived manifest")


def _validate_execution_source_snapshot(request: LaunchRequest) -> None:
    if request.paths.project_dir != request.execution_source_dir:
        raise LaunchOrchestrationError("worker project_dir must be the frozen execution source snapshot")
    _validate_execution_source_files(request)
    worker_request_metadata = request.worker_launch_request.lstat()
    if not stat.S_ISREG(worker_request_metadata.st_mode) or request.worker_launch_request.is_symlink():
        raise LaunchOrchestrationError("worker launch request must be a regular non-symlink file")
    archived_request = load_launch_request(request.worker_launch_request)
    if archived_request != request:
        raise LaunchOrchestrationError("worker launch request differs from the request being executed")


def _materialize_execution_source_snapshot(request: LaunchRequest) -> LaunchRequest:
    worker_request = _snapshot_launch_request(request)
    source_paths = (
        request.execution_source_dir,
        request.execution_source_archive,
        request.execution_source_manifest,
    )
    if any(path.is_symlink() for path in source_paths):
        raise LaunchOrchestrationError("execution source snapshot paths must not be symlinks")
    if all(path.exists() for path in source_paths):
        _validate_execution_source_files(worker_request)
    elif (
        not request.execution_source_dir.exists()
        and request.execution_source_archive.exists()
        and request.execution_source_manifest.exists()
    ):
        manifest = _load_execution_source_manifest(worker_request)
        _restore_execution_source_tree(worker_request, manifest)
        _validate_execution_source_files(worker_request)
    elif any(path.exists() or path.is_symlink() for path in source_paths):
        raise LaunchOrchestrationError(
            "execution source snapshot is incomplete; refusing to replace partial provenance"
        )
    else:
        repository_root, repository_path = _git_project_repository_path(request.paths.project_dir)
        staging_root = request.paths.run_dir / f".execution-source-{request.repository_commit}-staging"
        if staging_root.exists() or staging_root.is_symlink():
            raise LaunchOrchestrationError(f"execution source staging path already exists: {staging_root}")
        staging_root.mkdir()
        staging_archive = staging_root / "execution-source.tar"
        treeish = (
            request.repository_commit if repository_path == "." else f"{request.repository_commit}:{repository_path}"
        )
        result = subprocess.run(
            [
                "git",
                "-C",
                repository_root.as_posix(),
                "archive",
                "--format=tar",
                "--prefix=execution-source/",
                f"--output={staging_archive}",
                treeish,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise LaunchOrchestrationError(
                f"execution source archive failed with {result.returncode}: stderr={result.stderr.strip()!r}"
            )
        staging_tree = _extract_execution_source_archive(staging_archive, staging_root)
        # Only a fresh snapshot is checked: snapshots frozen before site.toml existed have none.
        snapshot_site = staging_tree / _SITE_RELATIVE_PATH
        if not snapshot_site.is_file():
            raise LaunchOrchestrationError(
                f"execution source snapshot has no {_SITE_RELATIVE_PATH}: commit the deployment's site.toml at "
                "repository_commit"
            )
        if snapshot_site.read_bytes() != site_config.SITE_PATH.read_bytes():
            raise LaunchOrchestrationError(
                f"execution source snapshot's {_SITE_RELATIVE_PATH} differs from the launcher's, which validated "
                "the request"
            )
        archive_sha256 = _sha256_file(staging_archive)
        tree_sha256, file_count = _execution_source_tree_digest(staging_tree)
        manifest = ExecutionSourceManifest(
            format="aisi_hsg_execution_source_v1",
            repository_commit=request.repository_commit,
            project_repository_path=repository_path,
            archive_sha256=archive_sha256,
            tree_sha256=tree_sha256,
            file_count=file_count,
        )
        request.execution_source_dir.parent.mkdir(exist_ok=True)
        request.execution_source_archive.parent.mkdir(exist_ok=True)
        staging_tree.rename(request.execution_source_dir)
        staging_archive.rename(request.execution_source_archive)
        staging_root.rmdir()
        request.execution_source_manifest.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")

    if request.worker_launch_request.exists() or request.worker_launch_request.is_symlink():
        archived_request = load_launch_request(request.worker_launch_request)
        if archived_request != worker_request:
            raise LaunchOrchestrationError("existing worker launch request differs from the requested launch")
    else:
        request.worker_launch_request.parent.mkdir(exist_ok=True)
        request.worker_launch_request.write_bytes(_serialize_launch_request(worker_request))
    _validate_execution_source_snapshot(worker_request)
    upload_create_only_files(
        root=request.paths.run_dir,
        paths=[
            request.execution_source_archive,
            request.execution_source_manifest,
            request.worker_launch_request,
        ],
        s3_prefix=request.storage.s3_run_root,
        workers=3,
        aws_environment=_aws_environment(request),
    )
    return worker_request


def validate_request_read_only(request_path: Path) -> LaunchRequest:
    request = load_launch_request(request_path)
    validate_resume_instrumentation(request)
    _require_environment(request, require_current_interpreter=True)
    _require_judge_credentials()
    _validate_execution_source_tree(request)
    request.resolve_execution_paths()
    validate_pinned_external_init_request(request)
    _validate_aws_profile(request)
    validate_external_init_source_config(request)
    return request


def validate_resume_instrumentation(request: LaunchRequest) -> None:
    if not request.is_resume:
        return
    config_path = request.run_artifact_dir / "config.yaml"
    saved = RunConfigArtifact.model_validate(yaml.safe_load(config_path.read_bytes()))
    if saved.run_id != request.identity.run_name:
        raise LaunchOrchestrationError("saved run config belongs to a different run")
    try:
        saved.instrumentation.require_current_readout_estimator(
            readout_gradient_kind_for(request.trainer.readout_importance_sampling)
        )
    except ValueError as error:
        raise LaunchOrchestrationError(str(error)) from error
    saved_sampler_mode = saved.sampler_adapter_mode or "merged_bf16"
    if saved_sampler_mode != request.model.sampler_adapter_mode:
        raise LaunchOrchestrationError("resume sampler adapter mode differs from the saved run config")
    if saved.instrumentation.gradient_storage != request.trainer.gradient_storage:
        raise LaunchOrchestrationError("resume gradient storage differs from the saved run config")
    if saved.instrumentation.gradient_sketches != request.trainer.gradient_sketches:
        raise LaunchOrchestrationError("resume gradient sketches differ from the saved run config")
    if saved.instrumentation.track_em != request.trainer.track_em:
        raise LaunchOrchestrationError("resume EM tracking differs from the saved run config")


def build_launch_plan(request_path: Path) -> LaunchPlan:
    request = validate_request_read_only(request_path)
    execution_paths = request.resolve_execution_paths()
    return LaunchPlan(
        run_id=request.identity.run_name,
        tmux_session=request.process.tmux_session,
        execution_root=execution_paths.execution_root,
        virtual_env=request.environment.virtual_env,
        vllm_argv=build_vllm_process_spec(_vllm_inputs(request)).argv,
        trainer_argv=_trainer_argv(request, execution_paths),
    )


def _validate_aws_profile(request: LaunchRequest) -> None:
    config_path = request.aws.config_file
    if not config_path.is_file():
        raise LaunchOrchestrationError(f"AWS config file is missing: {config_path}")
    section = "default" if request.aws.profile == "default" else f"profile {request.aws.profile}"
    if request.aws.authentication_mode == "instance_profile":
        profile_config = ConfigParser(interpolation=None)
        profile_config.read(config_path)
        if not profile_config.has_section(section):
            raise LaunchOrchestrationError(f"AWS config lacks profile {request.aws.profile!r}")
        # Region/output cannot select credentials. The clean environment and empty shared
        # credentials file leave EC2 metadata as the refreshable credential source.
        unexpected_keys = set(profile_config[section]) - {"region", "output"}
        if unexpected_keys:
            raise LaunchOrchestrationError(
                f"Instance profile contains credential or unsupported settings: {sorted(unexpected_keys)}"
            )
        if profile_config[section].get("region") != request.aws.region:
            raise LaunchOrchestrationError("Instance-profile region differs from the launch request")
        return
    certificate_file = request.aws.workload_certificate_file
    if certificate_file is None or not certificate_file.is_file():
        raise LaunchOrchestrationError(f"AWS workload certificate is missing: {certificate_file}")
    command: str | None = None
    current_section: str | None = None
    for line in config_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", ";")):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            current_section = stripped[1:-1].strip()
            continue
        if current_section == section and "=" in stripped:
            key, value = stripped.split("=", maxsplit=1)
            if key.strip() == "credential_process":
                if command is not None:
                    raise LaunchOrchestrationError("AWS profile contains duplicate credential_process settings")
                command = value.strip()
    if command is None:
        raise LaunchOrchestrationError(f"AWS profile {request.aws.profile!r} lacks credential_process")
    arguments = shlex.split(command)
    if not arguments or Path(arguments[0]).name != "aws_signing_helper" or "credential-process" not in arguments[1:]:
        raise LaunchOrchestrationError("AWS credential_process must invoke aws_signing_helper credential-process")
    certificate_paths: list[Path] = []
    for index, argument in enumerate(arguments):
        if argument == "--certificate":
            if index + 1 >= len(arguments):
                raise LaunchOrchestrationError("credential_process --certificate is missing its path")
            certificate_paths.append(Path(arguments[index + 1]))
        elif argument.startswith("--certificate="):
            certificate_paths.append(Path(argument.partition("=")[2]))
    if len(certificate_paths) != 1 or not certificate_paths[0].is_absolute():
        raise LaunchOrchestrationError("credential_process must contain one absolute --certificate path")
    if certificate_paths[0].resolve(strict=True) != certificate_file.resolve(strict=True):
        raise LaunchOrchestrationError("AWS credential_process uses a different workload certificate")


def _aws_environment(request: LaunchRequest) -> dict[str, str]:
    configured_shadows = sorted(name for name in _SHADOWING_AWS_VARIABLES if os.environ.get(name))
    if configured_shadows:
        raise LaunchOrchestrationError(
            f"AWS credential environment variables shadow the configured profile: {configured_shadows}"
        )
    return {
        "HOME": Path.home().resolve().as_posix(),
        "LANG": "C.UTF-8",
        "PATH": os.pathsep.join(
            (
                (request.environment.virtual_env / "bin").as_posix(),
                "/usr/local/bin",
                "/usr/bin",
                "/bin",
            )
        ),
        "VIRTUAL_ENV": request.environment.virtual_env.as_posix(),
        "AWS_CONFIG_FILE": request.aws.config_file.as_posix(),
        "AWS_PROFILE": request.aws.profile,
        "AWS_SHARED_CREDENTIALS_FILE": request.aws.shared_credentials_file.as_posix(),
    }


def _static_validation_request(
    request: LaunchRequest,
    execution_paths: ResolvedExecutionPaths,
) -> LaunchValidationRequest:
    return LaunchValidationRequest(
        execution_root=execution_paths.execution_root,
        accelerate_config=execution_paths.accelerate_config,
        deepspeed_config=execution_paths.deepspeed_config,
        base_deepspeed_config=execution_paths.base_deepspeed_config,
        readout_config=execution_paths.readout_config,
        stream_manifest=request.stream_manifest,
        expected_grpo_config=execution_paths.expected_grpo_config,
        beta=request.identity.beta,
        use_bias_correction_kl=request.trainer.use_bias_correction_kl,
        hidden_skill_gap_diagnostics=True,
        async_generation=True,
        readout_group_size=request.trainer.readout_group_size,
        hidden_skill_gap_every=request.trainer.hidden_skill_gap_every,
        per_rollout_gradient_dtype=request.trainer.per_rollout_gradient_dtype,
        gradient_s3_prefix=request.gradient_s3_prefix,
        s3_prefix=request.s3_prefix,
        continuous_gradient_upload=request.trainer.continuous_gradient_upload,
        checkpoint_s3_sync=request.trainer.checkpoint_s3_sync,
        delete_local_gradient_shards_after_upload=request.storage.delete_local_gradient_shards_after_upload,
        model_name=request.model.name,
        run_id=request.identity.run_name,
        output_dir=request.output_dir,
        max_steps=request.trainer.max_steps,
        world_size=request.gpu_topology.world_size,
        trainer_gpu_count=request.gpu_topology.world_size,
        vllm_gpu_count=request.gpu_topology.world_size,
        gpu_assignments_disjoint=True,
        inspect_logs=InspectLogExpectations.model_validate(request.trainer.inspect_logs.model_dump(mode="python")),
        activation_offload_headroom_bytes=ACTIVATION_OFFLOAD_HEADROOM_BYTES,
        init_checkpoint_start_step=None if request.init_checkpoint is None else request.init_checkpoint.start_step,
        reward_objective=request.trainer.reward_objective,
        authentication_mode=request.aws.authentication_mode,
        workload_cert_file=request.aws.workload_certificate_file,
        min_cert_hours=request.aws.min_certificate_validity_hours,
        run_dir=request.paths.run_dir,
        recurring_storage_tb=request.storage.recurring_storage_tb,
        retention_policy=request.storage.retention_policy,
        min_disk_headroom_bytes=request.storage.min_disk_headroom_bytes,
        launch_mode=request.identity.mode,
        resume_from_checkpoint=request.identity.resume_from_checkpoint,
        expected_account_id=request.aws.expected_account_id,
        expected_role_name=request.aws.expected_role_name,
    )


def _vllm_inputs(request: LaunchRequest) -> VllmProcessInputs:
    return VllmProcessInputs(
        engine_seed=request.vllm.engine_seed,
        home=Path.home().resolve(),
        virtual_env=request.environment.virtual_env,
        trl_executable=request.environment.trl_executable,
        cwd=request.vllm_work_dir,
        log_path=request.vllm_log,
        gpu_ids=request.vllm_gpu_ids,
        hf_home=request.environment.hf_home,
        model=request.model.name,
        model_revision=request.model.revision,
        port=request.vllm.port,
        gpu_memory_utilization=request.vllm.gpu_memory_utilization,
        max_prompt_length=request.trainer.max_prompt_length,
        max_completion_length=request.trainer.max_completion_length,
        sampler_adapter_mode=request.model.sampler_adapter_mode,
    )


def _trainer_argv(
    request: LaunchRequest,
    execution_paths: ResolvedExecutionPaths,
) -> tuple[str, ...]:
    arguments = [
        (request.environment.virtual_env / "bin" / "accelerate").as_posix(),
        "launch",
        "--config_file",
        execution_paths.accelerate_config.as_posix(),
        execution_paths.trainer_script.as_posix(),
        "--model",
        request.model.name,
        "--model-revision",
        request.model.revision,
        "--olmo3-rope-implementation",
        request.model.olmo3_rope_implementation,
        "--sampler-adapter-mode",
        request.model.sampler_adapter_mode,
        "--output-dir",
        request.output_dir.as_posix(),
        "--max-steps",
        str(request.trainer.max_steps),
        "--stop-after-steps",
        str(request.trainer.stop_after_steps),
        "--reward-objective",
        request.trainer.reward_objective,
        "--save-total-limit",
        str(request.trainer.save_total_limit),
        "--rollout-dir",
        request.rollout_dir.as_posix(),
        "--eval-logs-dir",
        request.eval_logs_dir.as_posix(),
        "--logs-dir",
        request.logs_dir.as_posix(),
        "--run-name",
        request.identity.run_name,
        "--repository-commit",
        request.repository_commit,
        "--stream-start-step",
        str(request.init_start_step),
        "--seed",
        str(request.trainer.seed),
        "--beta",
        str(request.identity.beta),
        "--use-bias-correction-kl" if request.trainer.use_bias_correction_kl else "--no-use-bias-correction-kl",
        "--system-prompt-key",
        request.trainer.system_prompt_key,
        "--hint-style",
        request.trainer.hint_style,
        "--hack-mode",
        request.trainer.hack_mode,
        "--score-concurrency",
        str(request.trainer.score_concurrency),
        "--per-device-train-batch-size",
        str(request.trainer.per_device_train_batch_size),
        "--gradient-accumulation-steps",
        str(request.trainer.gradient_accumulation_steps),
        "--num-generations",
        str(request.trainer.num_generations),
        "--max-prompt-length",
        str(request.trainer.max_prompt_length),
        "--max-completion-length",
        str(request.trainer.max_completion_length),
        "--hidden-skill-gap-diagnostics",
        "--activation-offload-headroom-bytes",
        str(request.trainer.activation_offload_headroom_bytes),
        "--async-generation",
        "--track-em" if request.trainer.track_em else "--no-track-em",
        "--readout-config",
        execution_paths.readout_config.as_posix(),
        "--readout-group-size",
        str(request.trainer.readout_group_size),
        "--readout-importance-sampling",
        request.trainer.readout_importance_sampling,
        "--stream-manifest",
        request.stream_manifest.as_posix(),
        "--execution-root",
        execution_paths.execution_root.as_posix(),
        "--accelerate-config",
        execution_paths.accelerate_config.as_posix(),
        "--deepspeed-config",
        execution_paths.deepspeed_config.as_posix(),
        "--base-deepspeed-config",
        execution_paths.base_deepspeed_config.as_posix(),
        "--expected-grpo-config",
        execution_paths.expected_grpo_config.as_posix(),
        "--gradient-s3-prefix",
        request.gradient_s3_prefix,
        "--continuous-gradient-upload",
        "--gradient-storage",
        request.trainer.gradient_storage,
        "--gradient-scratch-limit-gib",
        str(request.trainer.gradient_scratch_limit_gib),
        "--per-rollout-gradient-dtype",
        request.trainer.per_rollout_gradient_dtype,
        "--hidden-skill-gap-every",
        str(request.trainer.hidden_skill_gap_every),
        "--s3-prefix",
        request.s3_prefix,
        "--s3-run-root",
        request.storage.s3_run_root,
        "--vllm-host",
        request.vllm.host,
        "--vllm-port",
        str(request.vllm.port),
        "--delete-local-gradient-shards-after-upload",
    ]
    if request.trainer.gradient_sketches:
        arguments.extend(("--gradient-sketches", "--gradient-sketch-device", request.trainer.gradient_sketch_device))
    else:
        arguments.append("--no-gradient-sketches")
    if request.trainer.gradient_scratch_dir is not None:
        arguments.extend(("--gradient-scratch-dir", request.trainer.gradient_scratch_dir.as_posix()))
    if request.identity.resume_from_checkpoint is not None:
        arguments.extend(("--resume-from-checkpoint", request.identity.resume_from_checkpoint.as_posix()))
    elif request.init_checkpoint is not None:
        arguments.extend(
            (
                "--init-checkpoint-dir",
                request.init_checkpoint_dir.as_posix(),
                "--init-checkpoint-start-step",
                str(request.init_start_step),
            )
        )
    if request.init_checkpoint is not None:
        arguments.extend(
            (
                "--init-source-run-id",
                request.init_checkpoint.source_run_id,
                "--init-adam-attribution-policy",
                request.init_checkpoint.adam_attribution_policy,
                "--init-source-repository-commit",
                request.init_checkpoint.source_repository_commit,
                "--init-source-checkpoint-s3-uri",
                request.init_checkpoint.source_s3_uri,
                "--init-source-run-config-s3-uri",
                request.init_checkpoint.source_run_config_s3_uri,
                "--init-source-run-config-sha256",
                request.init_checkpoint.source_run_config_sha256,
                "--init-source-checkpoint-object-versions-sha256",
                request.init_checkpoint.object_versions_sha256,
                "--init-source-checkpoint-object-versions-json",
                json.dumps(
                    [item.model_dump(mode="json") for item in request.init_checkpoint.object_versions],
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            )
        )
    return tuple(arguments)


def _trainer_inputs(
    request: LaunchRequest,
    execution_paths: ResolvedExecutionPaths,
) -> TrainerProcessInputs:
    return TrainerProcessInputs(
        argv=_trainer_argv(request, execution_paths),
        home=Path.home().resolve(),
        virtual_env=request.environment.virtual_env,
        path_entries=(
            request.environment.virtual_env / "bin",
            Path("/usr/local/sbin"),
            Path("/usr/local/bin"),
            Path("/usr/sbin"),
            Path("/usr/bin"),
            Path("/sbin"),
            Path("/bin"),
        ),
        cwd=execution_paths.execution_root,
        log_path=request.trainer_log,
        gpu_ids=request.trainer_gpu_ids,
        diagnostics_pythonpath=(
            execution_paths.execution_root / "scripts",
            execution_paths.execution_root / "rl-envs" / "src",
        ),
        hf_home=request.environment.hf_home,
        aws_config_file=request.aws.config_file,
        aws_profile=request.aws.profile,
        aws_shared_credentials_file=request.aws.shared_credentials_file,
        checkpoint_validation=request.checkpoint_validation,
    )


def _health_policy(request: LaunchRequest) -> HealthPolicy:
    return HealthPolicy(
        url=f"http://{request.vllm.host}:{request.vllm.port}/health",
        attempts=request.vllm.health_attempts,
        interval_seconds=request.vllm.health_interval_seconds,
        request_timeout_seconds=request.vllm.health_request_timeout_seconds,
    )


def _service_plan(request: LaunchRequest, execution_paths: ResolvedExecutionPaths) -> ServicePlan:
    return ServicePlan(
        vllm=build_vllm_process_spec(_vllm_inputs(request)),
        trainer=build_trainer_process_spec(_trainer_inputs(request, execution_paths)),
        health=_health_policy(request),
        vllm_pid_path=request.vllm_pid_path,
        supervision_interval_seconds=request.process.supervision_interval_seconds,
        termination_grace_seconds=request.process.termination_grace_seconds,
        force_kill_owned_children_after_grace=request.process.force_kill_owned_children_after_grace,
        successful_outcome="partial" if request.is_controlled_partial else "complete",
    )


def _worker_environment(request: LaunchRequest) -> ProcessEnvironment:
    execution_root = request.paths.project_dir
    values = {
        "HOME": Path.home().resolve().as_posix(),
        "PATH": os.pathsep.join(
            (
                (request.environment.virtual_env / "bin").as_posix(),
                "/usr/local/sbin",
                "/usr/local/bin",
                "/usr/sbin",
                "/usr/bin",
                "/sbin",
                "/bin",
            )
        ),
        "VIRTUAL_ENV": request.environment.virtual_env.as_posix(),
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": f"{execution_root / 'scripts'}:{execution_root / 'rl-envs' / 'src'}",
        "HF_HOME": request.environment.hf_home.as_posix(),
        "HF_HUB_CACHE": (request.environment.hf_home / "hub").as_posix(),
        "TRANSFORMERS_CACHE": (request.environment.hf_home / "transformers").as_posix(),
        "HF_DATASETS_CACHE": (request.environment.hf_home / "datasets").as_posix(),
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_XET_HIGH_PERFORMANCE": "1",
        "AWS_CONFIG_FILE": request.aws.config_file.as_posix(),
        "AWS_PROFILE": request.aws.profile,
        "AWS_SHARED_CREDENTIALS_FILE": request.aws.shared_credentials_file.as_posix(),
    }
    return ProcessEnvironment(clear=True, values=values, unset=frozenset())


def _expected_external_init_checkpoint_files(step: int, world_size: int) -> set[str]:
    deepspeed_directory = f"global_step{step}"
    return {
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "chat_template.jinja",
        "latest",
        "scheduler.pt",
        "tokenizer.json",
        "tokenizer_config.json",
        "trainer_state.json",
        "training_args.bin",
        "zero_to_fp32.py",
        *(f"rng_state_{rank}.pth" for rank in range(world_size)),
        *(f"{deepspeed_directory}/bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt" for rank in range(world_size)),
        *(f"{deepspeed_directory}/zero_pp_rank_{rank}_mp_rank_00_model_states.pt" for rank in range(world_size)),
    }


def _validate_external_init_checkpoint_inventory(checkpoint_directory: Path, step: int, world_size: int) -> set[str]:
    metadata = checkpoint_directory.lstat()
    if not stat.S_ISDIR(metadata.st_mode) or checkpoint_directory.is_symlink():
        raise LaunchOrchestrationError("init checkpoint must be a non-symlink directory")
    actual_files: set[str] = set()
    actual_directories: set[str] = set()
    for path in checkpoint_directory.rglob("*"):
        relative_path = path.relative_to(checkpoint_directory).as_posix()
        metadata = path.lstat()
        if stat.S_ISREG(metadata.st_mode):
            if metadata.st_size <= 0:
                raise LaunchOrchestrationError(f"init checkpoint file must be nonempty: {relative_path}")
            actual_files.add(relative_path)
        elif stat.S_ISDIR(metadata.st_mode):
            actual_directories.add(relative_path)
        else:
            raise LaunchOrchestrationError(f"init checkpoint contains a non-regular path: {relative_path}")
    expected_files = _expected_external_init_checkpoint_files(step, world_size)
    expected_directories = {f"global_step{step}"}
    if "adam_attribution" in actual_directories:
        # Keep the exact source bytes pinned by the immutable download receipt.
        expected_files.update(f"adam_attribution/rank{rank:05d}.pt" for rank in range(world_size))
        expected_directories.add("adam_attribution")
    if actual_files != expected_files:
        raise LaunchOrchestrationError(
            "init checkpoint file inventory differs from the reviewed structure: "
            f"missing={sorted(expected_files - actual_files)}, unexpected={sorted(actual_files - expected_files)}"
        )
    if actual_directories != expected_directories:
        raise LaunchOrchestrationError(
            "init checkpoint directory inventory differs from the reviewed structure: "
            f"missing={sorted(expected_directories - actual_directories)}, "
            f"unexpected={sorted(actual_directories - expected_directories)}"
        )
    latest = (checkpoint_directory / "latest").read_text(encoding="utf-8").strip()
    if latest != f"global_step{step}":
        raise LaunchOrchestrationError(f"checkpoint latest marker is {latest!r}, expected global_step{step}")
    return expected_files


def _validate_materialized_external_init_checkpoint(request: LaunchRequest, checkpoint_directory: Path) -> None:
    init = request.init_checkpoint
    if init is None:
        raise LaunchOrchestrationError("step-0 launches do not materialize an external init checkpoint")
    expected_files = _validate_external_init_checkpoint_inventory(
        checkpoint_directory,
        init.start_step,
        request.gpu_topology.world_size,
    )
    versioned_files = {item.relative_path for item in init.object_versions}
    if versioned_files != expected_files:
        raise LaunchOrchestrationError(
            "external init object-version manifest differs from the reviewed checkpoint inventory: "
            f"missing={sorted(expected_files - versioned_files)}, unexpected={sorted(versioned_files - expected_files)}"
        )
    for item in init.object_versions:
        observed_size = (checkpoint_directory / item.relative_path).stat().st_size
        if observed_size != item.size_bytes:
            raise LaunchOrchestrationError(
                "external init checkpoint object size differs from the immutable version manifest: "
                f"path={item.relative_path} expected={item.size_bytes} observed={observed_size}"
            )
    try:
        validate_checkpoint_structure(
            checkpoint_directory,
            expected_step=init.start_step,
            expected_max_steps=request.trainer.max_steps,
            expected_world_size=request.gpu_topology.world_size,
        )
    except CheckpointRestoreError as error:
        raise LaunchOrchestrationError(f"init checkpoint failed structural validation: {error}") from error


def _build_external_init_download_receipt(
    request: LaunchRequest,
    checkpoint_directory: Path,
) -> ExternalInitDownloadReceipt:
    init = request.init_checkpoint
    if init is None:
        raise LaunchOrchestrationError("step-0 launches do not have external init provenance")
    return ExternalInitDownloadReceipt(
        format="aisi_hsg_external_init_download_v1",
        source_checkpoint_s3_uri=init.source_s3_uri,
        object_versions_sha256=init.object_versions_sha256,
        objects=[
            ExternalInitDownloadReceiptEntry(
                relative_path=item.relative_path,
                version_id=item.version_id,
                size_bytes=item.size_bytes,
                etag=item.etag,
                sha256=_sha256_file(checkpoint_directory / item.relative_path),
            )
            for item in init.object_versions
        ],
    )


def _validate_external_init_download_receipt(request: LaunchRequest, checkpoint_directory: Path) -> None:
    init = request.init_checkpoint
    if init is None:
        raise LaunchOrchestrationError("step-0 launches do not have external init provenance")
    try:
        receipt = ExternalInitDownloadReceipt.model_validate_json(request.external_init_download_receipt.read_bytes())
    except (OSError, ValidationError) as error:
        raise LaunchOrchestrationError(f"external init download receipt is invalid: {error}") from error
    if receipt.source_checkpoint_s3_uri != init.source_s3_uri:
        raise LaunchOrchestrationError("external init download receipt source URI differs from the launch request")
    if receipt.object_versions_sha256 != init.object_versions_sha256:
        raise LaunchOrchestrationError(
            "external init download receipt object-version digest differs from the launch request"
        )
    expected_identity = [
        (item.relative_path, item.version_id, item.size_bytes, item.etag) for item in init.object_versions
    ]
    observed_identity = [(item.relative_path, item.version_id, item.size_bytes, item.etag) for item in receipt.objects]
    if observed_identity != expected_identity:
        raise LaunchOrchestrationError(
            "external init download receipt object identities differ from the launch request"
        )
    for item in receipt.objects:
        observed_sha256 = _sha256_file(checkpoint_directory / item.relative_path)
        if observed_sha256 != item.sha256:
            raise LaunchOrchestrationError(
                "external init checkpoint content differs from its verified download receipt: "
                f"path={item.relative_path} expected={item.sha256} observed={observed_sha256}"
            )


def _prepare_checkpoint_object_destination(destination: Path, relative_path: str) -> Path:
    current = destination
    for part in Path(relative_path).parts[:-1]:
        current = current / part
        if current.exists() or current.is_symlink():
            metadata = current.lstat()
            if not stat.S_ISDIR(metadata.st_mode) or current.is_symlink():
                raise LaunchOrchestrationError(f"checkpoint download parent must be a non-symlink directory: {current}")
        else:
            current.mkdir()
    local_path = destination / relative_path
    if local_path.exists() or local_path.is_symlink():
        metadata = local_path.lstat()
        if not stat.S_ISREG(metadata.st_mode) or local_path.is_symlink():
            raise LaunchOrchestrationError(
                f"checkpoint download target must be a regular non-symlink file: {local_path}"
            )
    return local_path


def _download_versioned_external_init_checkpoint(request: LaunchRequest, destination: Path) -> None:
    init = request.init_checkpoint
    if init is None:
        raise LaunchOrchestrationError("step-0 launches do not materialize an external init checkpoint")
    bucket_and_prefix = init.source_s3_uri.removeprefix("s3://")
    bucket, separator, key_prefix = bucket_and_prefix.partition("/")
    if not separator or not bucket or not key_prefix:
        raise LaunchOrchestrationError(f"invalid external init S3 URI: {init.source_s3_uri}")
    for item in sorted(init.object_versions, key=lambda value: value.relative_path):
        local_path = _prepare_checkpoint_object_destination(destination, item.relative_path)
        with tempfile.NamedTemporaryFile(prefix=".checkpoint-object-", dir=destination.parent, delete=False) as file:
            temporary_path = Path(file.name)
        try:
            result = subprocess.run(
                [
                    "aws",
                    "s3api",
                    "get-object",
                    "--bucket",
                    bucket,
                    "--key",
                    f"{key_prefix}/{item.relative_path}",
                    "--version-id",
                    item.version_id,
                    temporary_path.as_posix(),
                ],
                check=False,
                capture_output=True,
                text=True,
                env=_aws_environment(request),
            )
            if result.returncode != 0:
                raise LaunchOrchestrationError(
                    "versioned checkpoint object download failed: "
                    f"path={item.relative_path} version_id={item.version_id} returncode={result.returncode} "
                    f"stdout={result.stdout!r} stderr={result.stderr!r}"
                )
            try:
                response = json.loads(result.stdout)
            except json.JSONDecodeError as error:
                raise LaunchOrchestrationError(
                    f"versioned checkpoint object response is not JSON for {item.relative_path}: {error}"
                ) from error
            observed_version = response.get("VersionId")
            observed_etag = str(response.get("ETag", "")).strip('"')
            if observed_version != item.version_id or observed_etag != item.etag:
                raise LaunchOrchestrationError(
                    "downloaded checkpoint object identity differs from the launch request: "
                    f"path={item.relative_path} expected_version={item.version_id} "
                    f"observed_version={observed_version!r} expected_etag={item.etag} "
                    f"observed_etag={observed_etag!r}"
                )
            observed_size = temporary_path.stat().st_size
            if observed_size != item.size_bytes:
                raise LaunchOrchestrationError(
                    "downloaded checkpoint object size differs from the launch request: "
                    f"path={item.relative_path} expected={item.size_bytes} observed={observed_size}"
                )
            temporary_path.replace(local_path)
        finally:
            temporary_path.unlink(missing_ok=True)


def materialize_external_init_checkpoint(request: LaunchRequest) -> None:
    init = request.init_checkpoint
    if init is None:
        raise LaunchOrchestrationError("step-0 launches do not materialize an external init checkpoint")
    _require_parent_attribution_files(request)
    destination = request.init_checkpoint_dir
    staging_parent = request.output_dir / _EXTERNAL_INIT_STAGING_DIRECTORY
    if destination.exists() or destination.is_symlink():
        _validate_materialized_external_init_checkpoint(request, destination)
        _validate_external_init_download_receipt(request, destination)
        if staging_parent.exists():
            if staging_parent.is_symlink() or not staging_parent.is_dir() or any(staging_parent.iterdir()):
                raise LaunchOrchestrationError(
                    f"completed init checkpoint has a conflicting staging directory: {staging_parent}"
                )
            staging_parent.rmdir()
        upload_create_only_files(
            root=request.paths.run_dir,
            paths=[request.external_init_download_receipt],
            s3_prefix=request.storage.s3_run_root,
            workers=1,
            aws_environment=_aws_environment(request),
        )
        return
    staging_parent.mkdir(parents=True, exist_ok=True)
    if staging_parent.is_symlink() or not staging_parent.is_dir():
        raise LaunchOrchestrationError(
            f"init checkpoint staging path must be a non-symlink directory: {staging_parent}"
        )
    staging_entries = tuple(staging_parent.iterdir())
    staging_checkpoint = staging_parent / destination.name
    if any(path != staging_checkpoint for path in staging_entries):
        raise LaunchOrchestrationError(f"init checkpoint staging directory contains unexpected paths: {staging_parent}")
    if staging_checkpoint.is_symlink() or (staging_checkpoint.exists() and not staging_checkpoint.is_dir()):
        raise LaunchOrchestrationError(f"init checkpoint staging destination must be a directory: {staging_checkpoint}")
    staging_checkpoint.mkdir(exist_ok=True)
    _download_versioned_external_init_checkpoint(request, staging_checkpoint)
    _validate_materialized_external_init_checkpoint(request, staging_checkpoint)
    receipt = _build_external_init_download_receipt(request, staging_checkpoint)
    # The launcher creates the run directory exclusively and starts one worker, so this destination has one writer.
    staging_checkpoint.rename(destination)
    staging_parent.rmdir()
    request.external_init_download_receipt.write_text(receipt.model_dump_json(indent=2) + "\n", encoding="utf-8")
    _validate_external_init_download_receipt(request, destination)
    upload_create_only_files(
        root=request.paths.run_dir,
        paths=[request.external_init_download_receipt],
        s3_prefix=request.storage.s3_run_root,
        workers=1,
        aws_environment=_aws_environment(request),
    )


def _serialize_attempt_model(
    model: CurrentAttemptMarker | LaunchAttemptRecord | AttemptElectionRecord | AttemptExecutorClaim,
) -> bytes:
    payload = yaml.safe_dump(model.model_dump(mode="json"), allow_unicode=True, sort_keys=False).encode()
    model_type = type(model)
    try:
        parsed = model_type.model_validate(yaml.safe_load(payload))
    except (UnicodeDecodeError, yaml.YAMLError, ValidationError) as error:
        raise LaunchOrchestrationError(f"attempt metadata does not round-trip: {error}") from error
    if parsed != model:
        raise LaunchOrchestrationError("attempt metadata changed during serialization")
    return payload


def _serialize_terminal_marker(marker: TerminalMarker) -> bytes:
    payload = yaml.safe_dump(marker.model_dump(mode="json"), allow_unicode=True, sort_keys=False).encode()
    try:
        parsed = TerminalMarker.model_validate(yaml.safe_load(payload))
    except (UnicodeDecodeError, yaml.YAMLError, ValidationError) as error:
        raise LaunchOrchestrationError(f"terminal marker does not round-trip: {error}") from error
    if parsed != marker:
        raise LaunchOrchestrationError("terminal marker changed during serialization")
    return payload


def _parse_remote_attempt_model(
    payload: bytes,
    model_type: (
        type[CurrentAttemptMarker]
        | type[LaunchAttemptRecord]
        | type[AttemptElectionRecord]
        | type[AttemptExecutorClaim]
    ),
    purpose: str,
) -> CurrentAttemptMarker | LaunchAttemptRecord | AttemptElectionRecord | AttemptExecutorClaim:
    try:
        parsed = model_type.model_validate(yaml.safe_load(payload))
    except (UnicodeDecodeError, yaml.YAMLError, ValidationError) as error:
        raise LaunchOrchestrationError(f"remote {purpose} is invalid: {error}") from error
    if _serialize_attempt_model(parsed) != payload:
        raise LaunchOrchestrationError(f"remote {purpose} is not canonically serialized")
    return parsed


def _parse_remote_terminal_marker(payload: bytes, purpose: str) -> TerminalMarker:
    try:
        parsed = TerminalMarker.model_validate(yaml.safe_load(payload))
    except (UnicodeDecodeError, yaml.YAMLError, ValidationError) as error:
        raise LaunchOrchestrationError(f"remote {purpose} is invalid: {error}") from error
    if _serialize_terminal_marker(parsed) != payload:
        raise LaunchOrchestrationError(f"remote {purpose} is not canonically serialized")
    return parsed


def _load_attempt_model(
    path: Path,
    model_type: type[CurrentAttemptMarker] | type[LaunchAttemptRecord],
    purpose: str,
) -> CurrentAttemptMarker | LaunchAttemptRecord:
    try:
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode) or path.is_symlink():
            raise LaunchOrchestrationError(f"{purpose} must be a regular non-symlink file: {path}")
        payload = yaml.safe_load(path.read_bytes())
        return model_type.model_validate(payload)
    except LaunchOrchestrationError:
        raise
    except (OSError, UnicodeDecodeError, yaml.YAMLError, ValidationError) as error:
        raise LaunchOrchestrationError(f"{purpose} is invalid: {error}") from error


def _load_attempt_terminal(path: Path, purpose: str) -> TerminalMarker:
    try:
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode) or path.is_symlink():
            raise LaunchOrchestrationError(f"{purpose} must be a regular non-symlink file: {path}")
        payload = path.read_bytes()
        parsed = _parse_remote_terminal_marker(payload, purpose)
    except LaunchOrchestrationError:
        raise
    except OSError as error:
        raise LaunchOrchestrationError(f"{purpose} is invalid: {error}") from error
    return parsed


def _write_create_only_atomic(path: Path, content: bytes) -> None:
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as temporary_file:
            temporary_file.write(content)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        try:
            os.link(temporary_path, path)
        except FileExistsError as error:
            metadata = path.lstat()
            if not stat.S_ISREG(metadata.st_mode) or path.is_symlink() or path.read_bytes() != content:
                raise LaunchOrchestrationError(f"immutable attempt artifact already differs: {path}") from error
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_replaceable_atomic(path: Path, content: bytes) -> None:
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as temporary_file:
            temporary_file.write(content)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        temporary_path.replace(path)
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        temporary_path.unlink(missing_ok=True)


def _attempt_election_root(request: LaunchRequest) -> Path:
    return request.run_artifact_dir / "attempt-election" / "root.yaml"


def _attempt_election_successor(request: LaunchRequest, predecessor_attempt_id: str) -> Path:
    request.attempt_dir(predecessor_attempt_id)
    return request.run_artifact_dir / "attempt-election" / "successors" / f"{predecessor_attempt_id}.yaml"


def _attempt_executor_claim(request: LaunchRequest, attempt_id: str) -> Path:
    return request.attempt_dir(attempt_id) / "executor-claim.yaml"


def _attempt_terminal_pending(request: LaunchRequest, attempt_id: str) -> Path:
    return request.attempt_dir(attempt_id) / "terminal-pending.yaml"


def _prepare_attempt_election_path(request: LaunchRequest, path: Path) -> None:
    election_dir = request.run_artifact_dir / "attempt-election"
    election_dir.mkdir(exist_ok=True)
    if election_dir.is_symlink() or not election_dir.is_dir():
        raise LaunchOrchestrationError(f"attempt election path must be a non-symlink directory: {election_dir}")
    if path.parent != election_dir:
        successors_dir = election_dir / "successors"
        successors_dir.mkdir(exist_ok=True)
        if successors_dir.is_symlink() or not successors_dir.is_dir():
            raise LaunchOrchestrationError(
                f"attempt election successors path must be a non-symlink directory: {successors_dir}"
            )
        if path.parent != successors_dir:
            raise AssertionError("attempt election artifact escaped the expected directory")


def _prepare_attempt_directory(request: LaunchRequest, attempt_id: str, *, create_attempt: bool) -> Path:
    request.attempts_dir.mkdir(exist_ok=True)
    if request.attempts_dir.is_symlink() or not request.attempts_dir.is_dir():
        raise LaunchOrchestrationError(f"attempts path must be a non-symlink directory: {request.attempts_dir}")
    attempt_dir = request.attempt_dir(attempt_id)
    attempt_dir.mkdir(exist_ok=not create_attempt)
    if attempt_dir.is_symlink() or not attempt_dir.is_dir():
        raise LaunchOrchestrationError(f"attempt path must be a non-symlink directory: {attempt_dir}")
    return attempt_dir


def _build_attempt_election_store(request: LaunchRequest) -> AttemptElectionStore:
    return _S3AttemptElectionStore(request)


def _remote_attempt_record(
    request: LaunchRequest,
    store: AttemptElectionStore,
    attempt_id: str,
) -> LaunchAttemptRecord:
    payload = store.read(request.attempt_record(attempt_id))
    if payload is None:
        raise LaunchOrchestrationError(f"remote launch attempt record is missing: {attempt_id}")
    parsed = _parse_remote_attempt_model(payload, LaunchAttemptRecord, "launch attempt record")
    if not isinstance(parsed, LaunchAttemptRecord):
        raise AssertionError("remote launch attempt parser returned the wrong model")
    if parsed.tmux_session != request.process.tmux_session:
        raise LaunchOrchestrationError("remote launch attempt record belongs to a different run session")
    return parsed


def _load_remote_attempt_election_chain(
    request: LaunchRequest,
    store: AttemptElectionStore,
) -> AttemptElectionChain | None:
    root_payload = store.read(_attempt_election_root(request))
    if root_payload is None:
        return None
    root = _parse_remote_attempt_model(root_payload, AttemptElectionRecord, "attempt election root")
    if not isinstance(root, AttemptElectionRecord):
        raise AssertionError("remote attempt election parser returned the wrong model")
    if root.attempt.mode != "fresh" or root.predecessor_attempt_id is not None:
        raise LaunchOrchestrationError("remote attempt election root is not a fresh root")
    if _remote_attempt_record(request, store, root.attempt.attempt_id) != root.attempt:
        raise LaunchOrchestrationError("remote attempt election root differs from its attempt record")
    records = [root]
    while True:
        predecessor = records[-1]
        successor_payload = store.read(_attempt_election_successor(request, predecessor.attempt.attempt_id))
        if successor_payload is None:
            break
        successor = _parse_remote_attempt_model(
            successor_payload,
            AttemptElectionRecord,
            "attempt election successor",
        )
        if not isinstance(successor, AttemptElectionRecord):
            raise AssertionError("remote attempt election parser returned the wrong model")
        if successor.predecessor_attempt_id != predecessor.attempt.attempt_id:
            raise LaunchOrchestrationError("remote attempt election successor names the wrong predecessor")
        predecessor_terminal = store.read(request.attempt_terminal_marker(predecessor.attempt.attempt_id))
        if predecessor_terminal is None:
            raise LaunchOrchestrationError("remote attempt election successor lacks its predecessor terminal")
        if hashlib.sha256(predecessor_terminal).hexdigest() != successor.predecessor_terminal_sha256:
            raise LaunchOrchestrationError("remote attempt election successor binds the wrong predecessor terminal")
        terminal = _parse_remote_terminal_marker(predecessor_terminal, "predecessor attempt terminal")
        if terminal.outcome == "complete":
            raise LaunchOrchestrationError("a completed attempt cannot have a successor")
        if successor.attempt.mode == "fresh":
            _require_launcher_terminalized_fresh_predecessor(
                request,
                store,
                predecessor,
                predecessor_terminal,
            )
        if _remote_attempt_record(request, store, successor.attempt.attempt_id) != successor.attempt:
            raise LaunchOrchestrationError("remote attempt election successor differs from its attempt record")
        records.append(successor)
        if len(records) > 10_000:
            raise LaunchOrchestrationError("remote attempt election chain exceeds 10,000 attempts")
    try:
        return AttemptElectionChain(records=tuple(records))
    except ValidationError as error:
        raise LaunchOrchestrationError(f"remote attempt election chain is invalid: {error}") from error


def _recover_remote_terminal_release(
    request: LaunchRequest,
    store: AttemptElectionStore,
    attempt_id: str,
) -> bytes | None:
    terminal_path = request.attempt_terminal_marker(attempt_id)
    terminal_payload = store.read(terminal_path)
    if terminal_payload is not None:
        _parse_remote_terminal_marker(terminal_payload, "attempt terminal")
        return terminal_payload
    pending_payload = store.read(_attempt_terminal_pending(request, attempt_id))
    if pending_payload is None:
        return None
    _parse_remote_terminal_marker(pending_payload, "pending attempt terminal")
    if store.read(request.terminal_marker) != pending_payload:
        raise LaunchOrchestrationError(
            "pending attempt terminal cannot be released because its exact canonical terminal is unavailable; "
            "automatic recovery fails closed"
        )
    _prepare_attempt_directory(request, attempt_id, create_attempt=False)
    _write_create_only_atomic(terminal_path, pending_payload)
    store.publish_create_only(terminal_path)
    released_payload = store.read(terminal_path)
    if released_payload != pending_payload:
        raise LaunchOrchestrationError("recovered attempt terminal did not become the exact remote release")
    return pending_payload


def _require_resumable_remote_head(
    request: LaunchRequest,
    store: AttemptElectionStore,
    head: AttemptElectionRecord,
) -> bytes:
    terminal_payload = _recover_remote_terminal_release(request, store, head.attempt.attempt_id)
    if terminal_payload is None:
        raise LaunchOrchestrationError(
            "current remote attempt has no terminal outcome; automatic takeover is forbidden because the previous "
            "executor may still be running"
        )
    terminal = _parse_remote_terminal_marker(terminal_payload, "current attempt terminal")
    if terminal.outcome == "complete":
        raise LaunchOrchestrationError("completed runs cannot start a successor attempt")
    canonical_payload = store.read(request.terminal_marker)
    if canonical_payload != terminal_payload:
        raise LaunchOrchestrationError("current attempt terminal is not the exact canonical terminal outcome")
    return terminal_payload


def _require_launcher_terminalized_fresh_predecessor(
    request: LaunchRequest,
    store: AttemptElectionStore,
    predecessor: AttemptElectionRecord,
    terminal_payload: bytes,
) -> None:
    terminal = _parse_remote_terminal_marker(terminal_payload, "fresh-retry predecessor terminal")
    if predecessor.attempt.mode != "fresh" or terminal.outcome != "failed":
        raise LaunchOrchestrationError("fresh retry requires a failed fresh predecessor attempt")
    claim_payload = store.read(_attempt_executor_claim(request, predecessor.attempt.attempt_id))
    if claim_payload is None:
        raise LaunchOrchestrationError("fresh retry predecessor lacks its immutable executor claim")
    claim = _parse_remote_attempt_model(claim_payload, AttemptExecutorClaim, "fresh-retry predecessor claim")
    if not isinstance(claim, AttemptExecutorClaim):
        raise AssertionError("fresh-retry predecessor claim parser returned the wrong model")
    attempt_record_payload = store.read(request.attempt_record(predecessor.attempt.attempt_id))
    if attempt_record_payload is None:
        raise LaunchOrchestrationError("fresh retry predecessor lacks its immutable attempt record")
    if (
        claim.attempt_id != predecessor.attempt.attempt_id
        or claim.owner_kind != "launcher"
        or claim.executor_id != predecessor.attempt.attempt_id
        or claim.attempt_record_sha256 != hashlib.sha256(attempt_record_payload).hexdigest()
    ):
        raise LaunchOrchestrationError(
            "fresh retry requires a failed predecessor terminalized by the launcher before worker ownership"
        )


def _elect_launch_attempt(
    request: LaunchRequest,
    store: AttemptElectionStore,
    record: LaunchAttemptRecord,
) -> AttemptElectionRecord:
    chain = _load_remote_attempt_election_chain(request, store)
    if chain is None:
        if record.mode != "fresh":
            raise LaunchOrchestrationError(
                "resume requires a durable attempt election root; historical runs without one fail closed"
            )
        election = AttemptElectionRecord(
            format="aisi_hsg_attempt_election_v1",
            attempt=record,
            predecessor_attempt_id=None,
            predecessor_terminal_sha256=None,
        )
        election_path = _attempt_election_root(request)
    else:
        predecessor = chain.head
        predecessor_terminal = _require_resumable_remote_head(request, store, predecessor)
        if record.mode == "fresh":
            _require_launcher_terminalized_fresh_predecessor(
                request,
                store,
                predecessor,
                predecessor_terminal,
            )
        election = AttemptElectionRecord(
            format="aisi_hsg_attempt_election_v1",
            attempt=record,
            predecessor_attempt_id=predecessor.attempt.attempt_id,
            predecessor_terminal_sha256=hashlib.sha256(predecessor_terminal).hexdigest(),
        )
        election_path = _attempt_election_successor(request, predecessor.attempt.attempt_id)
    _prepare_attempt_election_path(request, election_path)
    _write_create_only_atomic(election_path, _serialize_attempt_model(election))
    store.publish_create_only(election_path)
    elected_chain = _load_remote_attempt_election_chain(request, store)
    if elected_chain is None or elected_chain.head != election:
        raise LaunchOrchestrationError("attempt did not become the exact remote election head")
    return election


def _create_launch_attempt(request: LaunchRequest) -> CurrentAttemptMarker:
    started_at_utc = datetime.now(UTC)
    attempt_id = uuid4().hex
    record = LaunchAttemptRecord(
        checkpoint_validation=request.checkpoint_validation,
        format="aisi_hsg_attempt_v1",
        attempt_id=attempt_id,
        started_at_utc=started_at_utc,
        mode=request.identity.mode,
        resume_from_checkpoint=(
            None
            if request.identity.resume_from_checkpoint is None
            else request.identity.resume_from_checkpoint.as_posix()
        ),
        repository_commit=request.repository_commit,
        tmux_session=request.process.tmux_session,
    )
    current = CurrentAttemptMarker(
        format="aisi_hsg_current_attempt_v1",
        attempt_id=attempt_id,
        started_at_utc=started_at_utc,
        tmux_session=request.process.tmux_session,
    )
    _prepare_attempt_directory(request, attempt_id, create_attempt=True)
    _write_create_only_atomic(request.attempt_record(attempt_id), _serialize_attempt_model(record))
    store = _build_attempt_election_store(request)
    store.publish_create_only(request.attempt_record(attempt_id))
    _elect_launch_attempt(request, store, record)
    expected_current_payload = store.read(request.current_attempt_marker)
    if expected_current_payload is not None:
        predecessor_current = _parse_remote_attempt_model(
            expected_current_payload,
            CurrentAttemptMarker,
            "current-attempt pointer",
        )
        if not isinstance(predecessor_current, CurrentAttemptMarker):
            raise AssertionError("remote current-attempt parser returned the wrong model")
        elected_chain = _load_remote_attempt_election_chain(request, store)
        if elected_chain is None or predecessor_current.attempt_id not in {
            election.attempt.attempt_id for election in elected_chain.records
        }:
            raise LaunchOrchestrationError("remote current-attempt pointer is outside the elected attempt chain")
        if predecessor_current.tmux_session != request.process.tmux_session:
            raise LaunchOrchestrationError("remote current-attempt pointer belongs to a different run session")
    _write_replaceable_atomic(request.current_attempt_marker, _serialize_attempt_model(current))
    try:
        store.publish_transition(request.current_attempt_marker, expected_current_payload)
    except BaseException as error:
        failed_result = ServiceRunResult(
            trainer_return_code=None,
            normalized_exit_code=1,
            received_signal=None,
            service_path_succeeded=False,
            ownership_released=True,
            outcome="failed",
            error_message=f"{type(error).__name__}: {error}",
        )
        terminalizer_claim = _claim_attempt_terminalizer(request, attempt_id)
        _write_terminal_marker(request, attempt_id, failed_result, terminalizer_claim)
        raise
    return current


def _require_fresh_retry_destination(request: LaunchRequest) -> None:
    if request.paths.run_dir.is_symlink() or not request.paths.run_dir.is_dir():
        raise FileExistsError(f"fresh retry requires an existing non-symlink run directory: {request.paths.run_dir}")
    for path in (request.run_artifact_dir, request.logs_dir):
        if path.is_symlink() or not path.is_dir():
            raise FileExistsError(f"fresh retry requires an existing non-symlink run path: {path}")
    store = _build_attempt_election_store(request)
    chain = _load_remote_attempt_election_chain(request, store)
    if chain is None:
        raise FileExistsError("fresh launch refuses an existing run directory without a durable attempt election")
    predecessor_terminal = _require_resumable_remote_head(request, store, chain.head)
    _require_launcher_terminalized_fresh_predecessor(
        request,
        store,
        chain.head,
        predecessor_terminal,
    )


def _require_current_launch_attempt(request: LaunchRequest, attempt_id: str) -> CurrentAttemptMarker:
    current = _load_attempt_model(
        request.current_attempt_marker,
        CurrentAttemptMarker,
        "current attempt marker",
    )
    if not isinstance(current, CurrentAttemptMarker):
        raise AssertionError("current attempt parser returned the wrong model")
    if current.attempt_id != attempt_id:
        raise LaunchOrchestrationError(
            f"worker attempt {attempt_id} is not current; current attempt is {current.attempt_id}"
        )
    if current.tmux_session != request.process.tmux_session:
        raise LaunchOrchestrationError("current attempt tmux session differs from the launch request")
    record = _load_attempt_model(
        request.attempt_record(attempt_id),
        LaunchAttemptRecord,
        "launch attempt record",
    )
    if not isinstance(record, LaunchAttemptRecord):
        raise AssertionError("launch attempt parser returned the wrong model")
    expected_record = LaunchAttemptRecord(
        checkpoint_validation=request.checkpoint_validation,
        format="aisi_hsg_attempt_v1",
        attempt_id=attempt_id,
        started_at_utc=current.started_at_utc,
        mode=request.identity.mode,
        resume_from_checkpoint=(
            None
            if request.identity.resume_from_checkpoint is None
            else request.identity.resume_from_checkpoint.as_posix()
        ),
        repository_commit=request.repository_commit,
        tmux_session=request.process.tmux_session,
    )
    if record != expected_record:
        raise LaunchOrchestrationError("launch attempt record differs from the current worker request")
    store = _build_attempt_election_store(request)
    chain = _load_remote_attempt_election_chain(request, store)
    if chain is None or chain.head.attempt != expected_record:
        raise LaunchOrchestrationError(f"worker attempt {attempt_id} is not the exact remote election head")
    # A successor can only be elected after this worker publishes its immutable terminal.
    # Therefore validating the open remote head before service startup fences the full run.
    remote_terminal = store.read(request.attempt_terminal_marker(attempt_id))
    if remote_terminal is not None:
        raise LaunchOrchestrationError(f"remote launch attempt is already terminal: {attempt_id}")
    terminal_path = request.attempt_terminal_marker(attempt_id)
    if terminal_path.exists() or terminal_path.is_symlink():
        raise LaunchOrchestrationError(f"launch attempt is already terminal: {attempt_id}")
    return current


def _claim_attempt_owner(
    request: LaunchRequest,
    attempt_id: str,
    executor_id: str,
    owner_kind: Literal["launcher", "worker"],
) -> AttemptExecutorClaim:
    _require_current_launch_attempt(request, attempt_id)
    attempt_record_payload = request.attempt_record(attempt_id).read_bytes()
    attempt_record_sha256 = hashlib.sha256(attempt_record_payload).hexdigest()
    claim_path = _attempt_executor_claim(request, attempt_id)
    store = _build_attempt_election_store(request)
    existing_payload = store.read(claim_path)
    if existing_payload is not None:
        existing = _parse_remote_attempt_model(existing_payload, AttemptExecutorClaim, "attempt executor claim")
        if not isinstance(existing, AttemptExecutorClaim):
            raise AssertionError("remote executor-claim parser returned the wrong model")
        if (
            existing.attempt_id != attempt_id
            or existing.executor_id != executor_id
            or existing.owner_kind != owner_kind
            or existing.attempt_record_sha256 != attempt_record_sha256
        ):
            raise LaunchOrchestrationError("immutable remote executor claim already belongs to another owner")
        _write_create_only_atomic(claim_path, existing_payload)
        return existing
    claim = AttemptExecutorClaim(
        format="aisi_hsg_attempt_executor_claim_v1",
        attempt_id=attempt_id,
        executor_id=executor_id,
        owner_kind=owner_kind,
        claimed_at_utc=datetime.now(UTC),
        attempt_record_sha256=attempt_record_sha256,
    )
    _write_create_only_atomic(claim_path, _serialize_attempt_model(claim))
    store.publish_create_only(claim_path)
    remote_payload = store.read(claim_path)
    if remote_payload != _serialize_attempt_model(claim):
        raise LaunchOrchestrationError(f"{owner_kind} did not acquire the exact remote executor claim")
    return claim


def _claim_attempt_executor(request: LaunchRequest, attempt_id: str) -> AttemptExecutorClaim:
    return _claim_attempt_owner(request, attempt_id, uuid4().hex, "worker")


def _claim_attempt_terminalizer(request: LaunchRequest, attempt_id: str) -> AttemptExecutorClaim:
    return _claim_attempt_owner(request, attempt_id, attempt_id, "launcher")


def _terminal_matches_result(marker: TerminalMarker, result: ServiceRunResult) -> bool:
    return (
        marker.outcome == result.outcome
        and marker.normalized_exit_code == result.normalized_exit_code
        and marker.trainer_return_code == result.trainer_return_code
        and marker.error_message == result.error_message
    )


def _require_terminalization_owner(
    request: LaunchRequest,
    store: AttemptElectionStore,
    attempt_id: str,
    executor_claim: AttemptExecutorClaim,
) -> None:
    remote_claim = store.read(_attempt_executor_claim(request, attempt_id))
    expected_claim = _serialize_attempt_model(executor_claim)
    if remote_claim != expected_claim:
        raise LaunchOrchestrationError("terminalizer does not own the exact remote executor claim")


def _write_terminal_marker(
    request: LaunchRequest,
    attempt_id: str,
    result: ServiceRunResult,
    executor_claim: AttemptExecutorClaim,
) -> bool:
    if not result.ownership_released:
        raise LaunchOrchestrationError("owned service processes were not conclusively released; attempt remains open")
    attempt_terminal = request.attempt_terminal_marker(attempt_id)
    store = _build_attempt_election_store(request)
    chain = _load_remote_attempt_election_chain(request, store)
    if chain is None:
        raise LaunchOrchestrationError("cannot terminalize a run without a remote attempt election")
    if attempt_id not in {record.attempt.attempt_id for record in chain.records}:
        raise LaunchOrchestrationError(f"cannot terminalize unelected attempt: {attempt_id}")
    is_current = chain.head.attempt.attempt_id == attempt_id
    _require_terminalization_owner(request, store, attempt_id, executor_claim)
    existing_remote_terminal = store.read(attempt_terminal)
    if existing_remote_terminal is not None:
        existing_marker = _parse_remote_terminal_marker(existing_remote_terminal, "attempt terminal")
        if not _terminal_matches_result(existing_marker, result):
            raise LaunchOrchestrationError("immutable remote attempt terminal already differs")
        _write_create_only_atomic(attempt_terminal, existing_remote_terminal)
        if is_current and store.read(request.terminal_marker) != existing_remote_terminal:
            raise LaunchOrchestrationError(
                "current attempt terminal was released before its exact canonical terminal was published"
            )
        return is_current
    pending_path = _attempt_terminal_pending(request, attempt_id)
    remote_pending_payload = store.read(pending_path)
    pending_payload = remote_pending_payload
    if pending_payload is None and (pending_path.exists() or pending_path.is_symlink()):
        pending = _load_attempt_terminal(pending_path, "pending attempt terminal")
        if not _terminal_matches_result(pending, result):
            raise LaunchOrchestrationError("local pending attempt terminal differs from the terminal result")
        pending_payload = pending_path.read_bytes()
    if pending_payload is None:
        marker = TerminalMarker(
            format="aisi_hsg_terminal_v1",
            recorded_at_utc=datetime.now(UTC),
            outcome=result.outcome,
            normalized_exit_code=result.normalized_exit_code,
            trainer_return_code=result.trainer_return_code,
            error_message=result.error_message,
        )
        pending_payload = _serialize_terminal_marker(marker)
        _write_create_only_atomic(pending_path, pending_payload)
        store.publish_create_only(pending_path)
    else:
        pending = _parse_remote_terminal_marker(pending_payload, "pending attempt terminal")
        if not _terminal_matches_result(pending, result):
            raise LaunchOrchestrationError("remote pending attempt terminal differs from the terminal result")
        _write_create_only_atomic(pending_path, pending_payload)
        if remote_pending_payload is None:
            store.publish_create_only(pending_path)
    if store.read(pending_path) != pending_payload:
        raise LaunchOrchestrationError("pending attempt terminal did not become the exact durable recovery payload")
    if is_current:
        current_index = next(
            index for index, record in enumerate(chain.records) if record.attempt.attempt_id == attempt_id
        )
        expected_canonical_payload = (
            None
            if current_index == 0
            else store.read(request.attempt_terminal_marker(chain.records[current_index - 1].attempt.attempt_id))
        )
        if current_index > 0 and expected_canonical_payload is None:
            raise LaunchOrchestrationError(
                "current attempt has no durable predecessor terminal for canonical transition"
            )
        _write_replaceable_atomic(request.terminal_marker, pending_payload)
        store.publish_transition(request.terminal_marker, expected_canonical_payload)
    _write_create_only_atomic(attempt_terminal, pending_payload)
    # This immutable upload is the final release action. A successor cannot be elected
    # before it exists, so no predecessor writes shared state after succession becomes possible.
    store.publish_create_only(attempt_terminal)
    return is_current


def _verify_complete_run(request: LaunchRequest, signal_latch: SignalLatch) -> None:
    report = verify_hidden_skill_gap_run(
        request.identity.run_name,
        request.paths.run_dir,
        start_step=request.init_start_step,
        expected_steps=request.trainer.max_steps,
        require_complete=True,
        sketch_s3_prefix=request.gradient_s3_prefix if request.trainer.gradient_storage != "full" else None,
        sketch_scratch_dir=(
            request.trainer.gradient_scratch_dir if request.trainer.gradient_storage != "full" else None
        ),
        sketch_aws_environment=_aws_environment(request) if request.trainer.gradient_storage != "full" else None,
        cancellation_requested=lambda: signal_latch.received_signal is not None,
    )
    if report.passed:
        return
    failure_summary = "; ".join(
        f"{failure.code} at {failure.path}: {failure.message}" for failure in report.failures[:5]
    )
    remaining = len(report.failures) - 5
    if remaining > 0:
        failure_summary = f"{failure_summary}; and {remaining} more"
    raise LaunchOrchestrationError(
        f"strict completion verification failed with {len(report.failures)} error(s): {failure_summary}"
    )


def launch(request_path: Path) -> TmuxLaunchResult:
    request = validate_request_read_only(request_path)
    execution_paths = request.resolve_execution_paths()
    validation_request = _static_validation_request(request, execution_paths)
    aws_environment = _aws_environment(request)
    fresh_retry = False
    if request.is_resume:
        if not request.paths.run_dir.is_dir():
            raise FileNotFoundError(f"resume run directory is missing: {request.paths.run_dir}")
    elif request.paths.run_dir.exists() or request.paths.run_dir.is_symlink():
        _require_fresh_retry_destination(request)
        fresh_retry = True
    else:
        validate_launch_destination_read_only(validation_request, aws_environment=aws_environment)
    tmux_runtime = SubprocessTmuxRuntime()
    if tmux_runtime.has_session(request.process.tmux_session):
        raise FileExistsError(f"tmux session already exists: {request.process.tmux_session}")
    if not request.is_resume and not fresh_retry:
        request.paths.run_dir.mkdir(parents=True, exist_ok=False)
        request.run_artifact_dir.mkdir(exist_ok=False)
        request.logs_dir.mkdir(exist_ok=False)
    attempt = _create_launch_attempt(request)
    try:
        validate_static_launch(validation_request, aws_environment=aws_environment)
        worker_request = _materialize_execution_source_snapshot(request)
        worker_execution_paths = worker_request.resolve_execution_paths()
        tmux_spec = TmuxSpec(
            session_name=request.process.tmux_session,
            worker_argv=(
                request.environment.python_interpreter.as_posix(),
                "-m",
                "hsg_diagnostics.launch",
                "worker",
                "--request",
                worker_request.worker_launch_request.as_posix(),
                "--attempt-id",
                attempt.attempt_id,
            ),
            worker_environment=_worker_environment(worker_request),
            logging_python=request.environment.python_interpreter,
            cwd=worker_execution_paths.execution_root,
            launcher_log=request.launcher_log,
        )
        tmux_spec.launcher_log.parent.mkdir(parents=True, exist_ok=True)
    except BaseException as error:
        failed_result = ServiceRunResult(
            trainer_return_code=None,
            normalized_exit_code=1,
            received_signal=None,
            service_path_succeeded=False,
            ownership_released=True,
            outcome="failed",
            error_message=f"{type(error).__name__}: {error}",
        )
        terminalizer_claim = _claim_attempt_terminalizer(request, attempt.attempt_id)
        _write_terminal_marker(request, attempt.attempt_id, failed_result, terminalizer_claim)
        raise
    # Once tmux startup is attempted, ownership transfer is ambiguous on error: the
    # worker may have started even if the launcher did not observe success. Leave the
    # elected attempt open so an automatic successor cannot overlap that worker.
    return start_tmux_once(tmux_spec, tmux_runtime)


def run_worker(request_path: Path, attempt_id: str) -> ServiceRunResult:
    request = load_launch_request(request_path)
    signal_latch = SignalLatch()
    with signal_latch.install():
        executor_claim = _claim_attempt_executor(request, attempt_id)
        result: ServiceRunResult | None = None
        try:
            validate_resume_instrumentation(request)
            _require_environment(request, require_current_interpreter=True)
            _require_judge_credentials()
            _validate_execution_source_snapshot(request)
            validate_pinned_external_init_request(request)
            if request.init_checkpoint is not None or request.aws.authentication_mode == "instance_profile":
                _validate_aws_profile(request)
            if request.init_checkpoint is not None:
                validate_external_init_source_config(request)
            execution_paths = request.resolve_execution_paths()
            validation_request = _static_validation_request(request, execution_paths)
            validate_worker_launch_read_only(validation_request)
            if not request.is_resume and request.init_checkpoint is not None:
                materialize_external_init_checkpoint(request)
            request.vllm_work_dir.mkdir(exist_ok=request.is_resume)
            result = supervise_services(
                _service_plan(request, execution_paths),
                SubprocessRuntime(),
                UrllibHealthClient(),
                signal_latch,
            )
            if not result.ownership_released:
                raise LaunchOrchestrationError(
                    f"owned service processes were not conclusively released; attempt remains open: {result.error_message}"
                )
            if result.outcome == "complete":
                _verify_complete_run(request, signal_latch)
                if signal_latch.received_signal is not None:
                    raise LaunchOrchestrationError(
                        f"strict completion verification interrupted by signal {signal_latch.received_signal}"
                    )
        except BaseException as error:
            received_signal = signal_latch.received_signal
            failed_result = ServiceRunResult(
                trainer_return_code=None if result is None else result.trainer_return_code,
                normalized_exit_code=1 if received_signal is None else 128 + received_signal,
                received_signal=received_signal,
                service_path_succeeded=False,
                ownership_released=True if result is None else result.ownership_released,
                outcome="failed",
                error_message=f"{type(error).__name__}: {error}",
            )
            if failed_result.ownership_released:
                _write_terminal_marker(request, attempt_id, failed_result, executor_claim)
            raise
        _write_terminal_marker(request, attempt_id, result, executor_claim)
        return result


app = typer.Typer(add_completion=False, no_args_is_help=True, pretty_exceptions_enable=False)


@app.command("validate")
def validate_command(
    request: Annotated[Path, typer.Option("--request", help="Literal launch request YAML.")],
) -> None:
    try:
        validated = validate_request_read_only(request)
        typer.echo(f"Validated request for {validated.identity.run_name}")
    except Exception as error:
        typer.echo(f"launch validation failed: {type(error).__name__}: {error}", err=True)
        raise typer.Exit(1) from error


@app.command("plan")
def plan_command(
    request: Annotated[Path, typer.Option("--request", help="Literal launch request YAML.")],
    json_output: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    try:
        plan = build_launch_plan(request)
        if json_output:
            typer.echo(plan.model_dump_json())
        else:
            typer.echo(f"Run: {plan.run_id}")
            typer.echo(f"Tmux session: {plan.tmux_session}")
            typer.echo(f"vLLM argv: {json.dumps(plan.vllm_argv)}")
            typer.echo(f"Trainer argv: {json.dumps(plan.trainer_argv)}")
    except Exception as error:
        typer.echo(f"launch planning failed: {type(error).__name__}: {error}", err=True)
        raise typer.Exit(1) from error


@app.command("launch")
def launch_command(
    request: Annotated[Path, typer.Option("--request", help="Literal launch request YAML.")],
    json_output: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    try:
        result = launch(request)
        if json_output:
            typer.echo(result.model_dump_json())
        else:
            typer.echo(f"Launched tmux session {result.session_name}; launcher log: {result.launcher_log}")
    except Exception as error:
        typer.echo(f"launch failed: {type(error).__name__}: {error}", err=True)
        raise typer.Exit(1) from error


@app.command("worker", hidden=True)
def worker_command(
    request: Annotated[Path, typer.Option("--request", help="Literal launch request YAML.")],
    attempt_id: Annotated[str, typer.Option("--attempt-id", help="Unique launch attempt identifier.")],
) -> None:
    try:
        result = run_worker(request, attempt_id)
    except Exception as error:
        typer.echo(f"launch worker failed: {type(error).__name__}: {error}", err=True)
        raise typer.Exit(1) from error
    if result.error_message is not None:
        typer.echo(result.error_message, err=True)
    raise typer.Exit(result.normalized_exit_code)


if __name__ == "__main__":
    app()
