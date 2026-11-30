"""Download and structurally validate a trainer checkpoint from an S3 prefix."""

import json
import os
import secrets
import stat
from collections.abc import Iterable, Mapping
from contextlib import suppress
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Protocol, Self, cast
from urllib.parse import urlparse

import torch
from boto3.s3.transfer import TransferConfig
from botocore.client import BaseClient
from pydantic import BaseModel, ConfigDict, Field, model_validator

_CHUNK_SIZE = 1024 * 1024
_STAGING_DIRECTORY = ".checkpoint-restore-staging"


class CheckpointRestoreError(RuntimeError):
    pass


class CheckpointRestoreConflict(CheckpointRestoreError):
    pass


class CheckpointRestoreIntegrityError(CheckpointRestoreError):
    pass


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class S3CheckpointObject(_FrozenModel):
    relative_path: str
    size_bytes: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_relative_path(self) -> Self:
        _relative_parts(self.relative_path)
        return self


class CheckpointRestoreResult(_FrozenModel):
    checkpoint_directory: Path
    step: int = Field(ge=0)
    max_steps: int = Field(gt=0)
    restored_paths: tuple[Path, ...]


class CheckpointDownloadSource(Protocol):
    def list_objects(self, bucket: str, key_prefix: str) -> tuple[S3CheckpointObject, ...]: ...

    def download_object(self, bucket: str, key: str, destination: BinaryIO) -> None: ...


class _S3ObjectPaginator(Protocol):
    def paginate(self, **_arguments: object) -> Iterable[Mapping[str, object]]: ...


class CheckpointRestoreS3Client(Protocol):
    def get_paginator(self, _name: str) -> _S3ObjectPaginator: ...

    def download_fileobj(
        self,
        bucket: str,
        key: str,
        destination: BinaryIO,
        *,
        ExtraArgs: Mapping[str, str],
        Config: TransferConfig,
    ) -> None: ...


class Boto3CheckpointDownloadSource:
    def __init__(
        self,
        client: BaseClient | CheckpointRestoreS3Client,
        transfer_config: TransferConfig,
    ) -> None:
        self._client = cast(CheckpointRestoreS3Client, client)
        self._transfer_config = transfer_config

    def list_objects(self, bucket: str, key_prefix: str) -> tuple[S3CheckpointObject, ...]:
        paginator = self._client.get_paginator("list_objects_v2")
        prefix = f"{key_prefix}/"
        objects: list[S3CheckpointObject] = []
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            contents = page["Contents"]
            if not isinstance(contents, list):
                raise CheckpointRestoreIntegrityError("S3 checkpoint listing Contents must be a list")
            for item in contents:
                if not isinstance(item, Mapping):
                    raise CheckpointRestoreIntegrityError("S3 checkpoint listing rows must be mappings")
                key = _require_string(item, "Key", "object listing")
                if not key.startswith(prefix):
                    raise CheckpointRestoreIntegrityError("S3 returned an object outside the requested checkpoint prefix")
                objects.append(
                    S3CheckpointObject(
                        relative_path=key.removeprefix(prefix),
                        size_bytes=_require_nonnegative_integer(item, "Size", "object listing"),
                    )
                )
        paths = [item.relative_path for item in objects]
        if not paths:
            raise CheckpointRestoreIntegrityError(f"S3 checkpoint prefix is empty: s3://{bucket}/{key_prefix}")
        if len(paths) != len(set(paths)):
            raise CheckpointRestoreIntegrityError("S3 checkpoint listing contains duplicate object paths")
        return tuple(sorted(objects, key=lambda item: item.relative_path))

    def download_object(self, bucket: str, key: str, destination: BinaryIO) -> None:
        self._client.download_fileobj(
            bucket,
            key,
            destination,
            ExtraArgs={},
            Config=self._transfer_config,
        )


def memory_safe_transfer_config() -> TransferConfig:
    return TransferConfig(
        multipart_threshold=8 * _CHUNK_SIZE,
        multipart_chunksize=8 * _CHUNK_SIZE,
        max_concurrency=1,
        max_io_queue=1,
        io_chunksize=_CHUNK_SIZE,
        use_threads=False,
    )


def restore_checkpoint(
    *,
    source_s3_uri: str,
    destination_directory: Path,
    expected_step: int,
    expected_max_steps: int,
    source: CheckpointDownloadSource,
    expected_world_size: int | None = None,
) -> CheckpointRestoreResult:
    """Restore one checkpoint from its run storage prefix."""
    if expected_step < 0:
        raise ValueError("expected_step must be nonnegative")
    if expected_max_steps <= 0 or expected_step > expected_max_steps:
        raise ValueError("expected_max_steps must be positive and at least expected_step")
    if expected_world_size is not None and expected_world_size <= 0:
        raise ValueError("expected_world_size must be positive when supplied")
    bucket, key_prefix = _parse_s3_prefix(source_s3_uri)
    if PurePosixPath(key_prefix).name != f"checkpoint-{expected_step}":
        raise CheckpointRestoreIntegrityError("checkpoint S3 prefix basename does not match expected_step")
    destination = _validate_destination(destination_directory, expected_step)
    objects = source.list_objects(bucket, key_prefix)
    ordinary_objects = tuple(item for item in objects if item.relative_path != "complete.flag")
    complete_objects = tuple(item for item in objects if item.relative_path == "complete.flag")
    if len(complete_objects) > 1:
        raise CheckpointRestoreIntegrityError("checkpoint prefix contains duplicate complete markers")

    restored: list[Path] = []
    for item in ordinary_objects:
        restored.append(_download_create_only(destination, bucket, key_prefix, item, source))
    validate_checkpoint_structure(
        destination,
        expected_step=expected_step,
        expected_max_steps=expected_max_steps,
        expected_world_size=expected_world_size,
    )
    for item in complete_objects:
        restored.append(_download_create_only(destination, bucket, key_prefix, item, source))
    return CheckpointRestoreResult(
        checkpoint_directory=destination,
        step=expected_step,
        max_steps=expected_max_steps,
        restored_paths=tuple(restored),
    )


def validate_checkpoint_structure(
    checkpoint_directory: Path,
    *,
    expected_step: int,
    expected_max_steps: int,
    expected_world_size: int | None = None,
) -> None:
    if checkpoint_directory.name != f"checkpoint-{expected_step}":
        raise CheckpointRestoreIntegrityError("checkpoint directory basename does not match expected_step")
    required_paths = {
        "adapter_model.safetensors": checkpoint_directory / "adapter_model.safetensors",
        "scheduler.pt": checkpoint_directory / "scheduler.pt",
        "trainer_state.json": checkpoint_directory / "trainer_state.json",
    }
    for label, path in required_paths.items():
        _require_regular_file(path, label)
    optimizer_paths = sorted(
        path
        for path in checkpoint_directory.rglob("*")
        if path.is_file() and (path.name == "optimizer.pt" or path.name.endswith("_optim_states.pt"))
    )
    if not optimizer_paths:
        raise CheckpointRestoreIntegrityError("checkpoint lacks optimizer state")
    if expected_world_size is not None:
        expected_rng_names = {f"rng_state_{rank}.pth" for rank in range(expected_world_size)}
        actual_rng_names = {path.name for path in checkpoint_directory.glob("rng_state_*.pth") if path.is_file()}
        if actual_rng_names != expected_rng_names:
            raise CheckpointRestoreIntegrityError(
                f"checkpoint RNG state set differs from expected ranks: expected={sorted(expected_rng_names)}, "
                f"actual={sorted(actual_rng_names)}"
            )

    trainer_state = json.loads(required_paths["trainer_state.json"].read_text(encoding="utf-8"))
    if not isinstance(trainer_state, dict):
        raise CheckpointRestoreIntegrityError("trainer_state.json must contain an object")
    if trainer_state["global_step"] != expected_step:
        raise CheckpointRestoreIntegrityError("trainer_state global_step does not match expected_step")
    if trainer_state["max_steps"] != expected_max_steps:
        raise CheckpointRestoreIntegrityError("trainer_state max_steps does not match expected_max_steps")

    scheduler_state = torch.load(required_paths["scheduler.pt"], map_location="cpu", weights_only=True)
    if not isinstance(scheduler_state, dict):
        raise CheckpointRestoreIntegrityError("scheduler.pt must contain a state mapping")
    if scheduler_state["last_epoch"] != expected_step:
        raise CheckpointRestoreIntegrityError("scheduler last_epoch does not match expected_step")
    if scheduler_state["_step_count"] != expected_step + 1:
        raise CheckpointRestoreIntegrityError("scheduler _step_count does not match expected_step + 1")


def _download_create_only(
    destination_root: Path,
    bucket: str,
    key_prefix: str,
    item: S3CheckpointObject,
    source: CheckpointDownloadSource,
) -> Path:
    parts = _relative_parts(item.relative_path)
    destination = destination_root.joinpath(*parts)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _require_within_root(destination_root, destination)
    if destination.exists() or destination.is_symlink():
        raise CheckpointRestoreConflict(f"refusing to overwrite existing checkpoint path: {destination}")
    staging = destination_root / _STAGING_DIRECTORY
    staging.mkdir(mode=0o700, exist_ok=True)
    temporary = staging / f"restore-{secrets.token_hex(16)}.tmp"
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            source.download_object(bucket, f"{key_prefix}/{item.relative_path}", handle)
            handle.flush()
            os.fsync(handle.fileno())
        if temporary.stat().st_size != item.size_bytes:
            raise CheckpointRestoreIntegrityError(f"downloaded checkpoint object has the wrong size: {item.relative_path}")
        try:
            os.link(temporary, destination, follow_symlinks=False)
        except FileExistsError as error:
            raise CheckpointRestoreConflict(f"checkpoint destination appeared during restore: {destination}") from error
        _fsync_directory(destination.parent)
        return destination
    finally:
        temporary.unlink(missing_ok=True)
        with suppress(OSError):
            staging.rmdir()


def _validate_destination(destination: Path, expected_step: int) -> Path:
    if not destination.is_absolute():
        raise CheckpointRestoreError("checkpoint destination must be an absolute path")
    if destination.name != f"checkpoint-{expected_step}":
        raise CheckpointRestoreIntegrityError("checkpoint destination basename does not match expected_step")
    destination.mkdir(parents=True, exist_ok=True)
    resolved = destination.resolve(strict=True)
    if resolved != destination or not destination.is_dir() or destination.is_symlink():
        raise CheckpointRestoreIntegrityError("checkpoint destination must be a canonical non-symlink directory")
    return resolved


def _parse_s3_prefix(source_s3_uri: str) -> tuple[str, str]:
    parsed = urlparse(source_s3_uri)
    key_prefix = parsed.path.lstrip("/").rstrip("/")
    if parsed.scheme != "s3" or not parsed.netloc or not key_prefix:
        raise CheckpointRestoreIntegrityError(f"invalid checkpoint S3 prefix: {source_s3_uri!r}")
    return parsed.netloc, key_prefix


def _relative_parts(relative_path: str) -> tuple[str, ...]:
    path = PurePosixPath(relative_path)
    if not relative_path or path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise CheckpointRestoreIntegrityError(f"unsafe checkpoint relative path: {relative_path!r}")
    return path.parts


def _require_within_root(root: Path, destination: Path) -> None:
    try:
        destination.relative_to(root)
    except ValueError as error:
        raise CheckpointRestoreIntegrityError(f"checkpoint destination escapes restore root: {destination}") from error


def _require_regular_file(path: Path, label: str) -> None:
    try:
        metadata = path.stat(follow_symlinks=False)
    except FileNotFoundError as error:
        raise CheckpointRestoreIntegrityError(f"checkpoint lacks required {label}") from error
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size <= 0:
        raise CheckpointRestoreIntegrityError(f"checkpoint {label} must be a nonempty regular file")


def _require_string(response: Mapping[str, object], key: str, context: str) -> str:
    value = response[key]
    if not isinstance(value, str) or not value:
        raise CheckpointRestoreIntegrityError(f"S3 {context} {key} must be a nonempty string")
    return value


def _require_nonnegative_integer(response: Mapping[str, object], key: str, context: str) -> int:
    value = response[key]
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise CheckpointRestoreIntegrityError(f"S3 {context} {key} must be a nonnegative integer")
    return value


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
