"""Preserve an explicit S3 recovery inventory before retiring its current keys.

The caller must establish a quiescent, exclusively owned attempt and approve the
exact plan. This module does not elect owners, stop writers, or authorize recovery.
S3's IfMatch compares ETags, not VersionIds: a same-ETag write between inspection
and deletion can be hidden by our marker. Post-delete version inspection detects
that case if the competing version remains, records failure, and never rolls back
automatically. These checks are not a transaction against concurrent writers.
"""

import hashlib
import os
import secrets
import stat
from collections.abc import Callable, Iterable, Mapping
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, Literal, Protocol, Self, cast

from botocore.client import BaseClient
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_CHUNK_BYTES = 1024 * 1024
_ETAG_RACE_LIMITATION = (
    "S3 IfMatch conditions on ETag, not VersionId. A same-ETag concurrent write may be hidden before "
    "post-delete inspection detects it. Quiescent ownership is required; no automatic rollback is performed."
)


class RecoveryS3Error(RuntimeError):
    pass


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class RecoveryObjectSnapshot(_FrozenModel):
    key: str = Field(min_length=1)
    version_id: str = Field(min_length=1)
    etag: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)
    last_modified: datetime

    @field_validator("version_id")
    @classmethod
    def require_real_version(cls, value: str) -> str:
        return _real_version(value)


class RecoveryPlan(_FrozenModel):
    format_id: Literal["hsg-recovery-s3-plan-v1"] = "hsg-recovery-s3-plan-v1"
    bucket: str = Field(min_length=1)
    prefixes: tuple[str, ...]
    objects: tuple[RecoveryObjectSnapshot, ...]

    @model_validator(mode="after")
    def validate_inventory(self) -> Self:
        _validate_prefixes(self.prefixes)
        keys = tuple(item.key for item in self.objects)
        if keys != tuple(sorted(set(keys))):
            raise ValueError("recovery objects must have unique keys in sorted order")
        if any(not key.startswith(self.prefixes) for key in keys):
            raise ValueError("recovery object lies outside the explicit prefixes")
        return self


class RecoveryKeyState(_FrozenModel):
    """Latest entry and newest data version, as ordered by S3's version listing."""

    current_version_id: str
    current_is_delete_marker: bool
    current_last_modified: datetime
    newest_object_version_id: str | None
    newest_object_last_modified: datetime | None

    @field_validator("current_version_id", "newest_object_version_id")
    @classmethod
    def require_real_version(cls, value: str | None) -> str | None:
        return None if value is None else _real_version(value)


class RecoveryArchive(_FrozenModel):
    snapshot: RecoveryObjectSnapshot
    relative_path: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class RecoveryObjectReceipt(_FrozenModel):
    format_id: Literal["hsg-recovery-s3-object-v1"] = "hsg-recovery-s3-object-v1"
    plan_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    archive: RecoveryArchive
    delete_marker_version_id: str
    verification: Literal["unverified", "verified", "failed"]
    observed_state: RecoveryKeyState | None
    failure: str | None

    @field_validator("delete_marker_version_id")
    @classmethod
    def require_real_version(cls, value: str) -> str:
        return _real_version(value)


class RecoveryReceipt(_FrozenModel):
    format_id: Literal["hsg-recovery-s3-receipt-v1"] = "hsg-recovery-s3-receipt-v1"
    plan_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    archive_directory: Path
    objects: tuple[RecoveryObjectReceipt, ...]
    verified: Literal[True] = True
    concurrency_limitation: str = _ETAG_RACE_LIMITATION

    @model_validator(mode="after")
    def require_verified_objects(self) -> Self:
        if any(item.verification != "verified" for item in self.objects):
            raise ValueError("a successful recovery receipt requires all objects to be verified")
        return self


class RecoveryStore(Protocol):
    """Store operations must not retry an uncertain mutation autonomously."""

    def versioning_enabled(self, bucket: str) -> bool: ...

    def list_current_keys(self, bucket: str, prefix: str) -> tuple[str, ...]: ...

    def snapshot_current(self, bucket: str, key: str) -> RecoveryObjectSnapshot: ...

    def inspect_key(self, bucket: str, key: str) -> RecoveryKeyState: ...

    def open_version(self, bucket: str, snapshot: RecoveryObjectSnapshot, *, probe: bool) -> BinaryIO: ...

    def create_delete_marker(self, bucket: str, snapshot: RecoveryObjectSnapshot) -> str: ...


class _S3Paginator(Protocol):
    def paginate(self, **arguments: object) -> Iterable[Mapping[str, object]]: ...


class RecoveryS3Client(Protocol):
    def get_paginator(self, name: str) -> _S3Paginator: ...

    def get_bucket_versioning(self, **arguments: object) -> Mapping[str, object]: ...

    def head_object(self, **arguments: object) -> Mapping[str, object]: ...

    def get_object(self, **arguments: object) -> Mapping[str, object]: ...

    def delete_object(self, **arguments: object) -> Mapping[str, object]: ...


class _RetryConfiguration(Protocol):
    retries: Mapping[str, object] | None


class Boto3RecoveryStore:
    """Small S3 adapter; does not create a client, resolve auth, or make global listings."""

    def __init__(self, client: BaseClient | RecoveryS3Client) -> None:
        if isinstance(client, BaseClient):
            retries = cast(_RetryConfiguration, client.meta.config).retries
            if retries is None or retries.get("total_max_attempts") != 1:
                raise RecoveryS3Error("recovery S3 client requires retries={'total_max_attempts': 1}")
            delete_shape = client.meta.service_model.operation_model("DeleteObject").input_shape
            if delete_shape is None or "IfMatch" not in delete_shape.members:
                raise RecoveryS3Error("installed S3 client does not support conditional DeleteObject IfMatch")
        self._client = cast(RecoveryS3Client, client)

    def versioning_enabled(self, bucket: str) -> bool:
        return self._client.get_bucket_versioning(Bucket=bucket).get("Status") == "Enabled"

    def list_current_keys(self, bucket: str, prefix: str) -> tuple[str, ...]:
        keys: list[str] = []
        for page in self._client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            for row in _rows(page, "Contents"):
                key = _text(row, "Key")
                if not key.startswith(prefix):
                    raise RecoveryS3Error("S3 listing returned a key outside the requested prefix")
                keys.append(key)
        if len(keys) != len(set(keys)):
            raise RecoveryS3Error("S3 listing contains duplicate keys")
        return tuple(sorted(keys))

    def snapshot_current(self, bucket: str, key: str) -> RecoveryObjectSnapshot:
        response = self._client.head_object(Bucket=bucket, Key=key)
        if response.get("DeleteMarker", False) is not False:
            raise RecoveryS3Error(f"current key is a delete marker: {key}")
        return RecoveryObjectSnapshot(
            key=key,
            version_id=_real_version(_text(response, "VersionId")),
            etag=_text(response, "ETag"),
            size_bytes=_size(response, "ContentLength"),
            last_modified=_timestamp(response, "LastModified"),
        )

    def inspect_key(self, bucket: str, key: str) -> RecoveryKeyState:
        current: Mapping[str, object] | None = None
        newest_object: Mapping[str, object] | None = None
        is_marker = False
        for page in self._client.get_paginator("list_object_versions").paginate(Bucket=bucket, Prefix=key):
            for field in ("Versions", "DeleteMarkers"):
                for row in _rows(page, field):
                    if _text(row, "Key") != key:
                        continue
                    if field == "Versions" and newest_object is None:
                        newest_object = row
                    if row["IsLatest"] is True:
                        if current is not None:
                            raise RecoveryS3Error(f"multiple latest versions for key: {key}")
                        current = row
                        is_marker = field == "DeleteMarkers"
            if current is not None and newest_object is not None:
                break
        if current is None:
            raise RecoveryS3Error(f"key has no current version or delete marker: {key}")
        return RecoveryKeyState(
            current_version_id=_real_version(_text(current, "VersionId")),
            current_is_delete_marker=is_marker,
            current_last_modified=_timestamp(current, "LastModified"),
            newest_object_version_id=(
                None if newest_object is None else _real_version(_text(newest_object, "VersionId"))
            ),
            newest_object_last_modified=(None if newest_object is None else _timestamp(newest_object, "LastModified")),
        )

    def open_version(self, bucket: str, snapshot: RecoveryObjectSnapshot, *, probe: bool) -> BinaryIO:
        arguments: dict[str, object] = {"Bucket": bucket, "Key": snapshot.key, "VersionId": snapshot.version_id}
        if probe and snapshot.size_bytes:
            arguments["Range"] = "bytes=0-0"
        response = self._client.get_object(**arguments)
        body = cast(BinaryIO, response["Body"])
        try:
            expected_size = min(snapshot.size_bytes, 1) if probe else snapshot.size_bytes
            if (
                _text(response, "VersionId") != snapshot.version_id
                or _text(response, "ETag") != snapshot.etag
                or _size(response, "ContentLength") != expected_size
                or _timestamp(response, "LastModified") != snapshot.last_modified
            ):
                raise RecoveryS3Error(f"version-specific download metadata changed: {snapshot.key}")
        except BaseException:
            body.close()
            raise
        return body

    def create_delete_marker(self, bucket: str, snapshot: RecoveryObjectSnapshot) -> str:
        # No VersionId: that would permanently delete the preserved source version.
        # General-purpose versioned buckets support IfMatch; size/time preconditions
        # are directory-bucket-only and cannot strengthen this operation here.
        response = self._client.delete_object(Bucket=bucket, Key=snapshot.key, IfMatch=snapshot.etag)
        if response.get("DeleteMarker") is not True:
            raise RecoveryS3Error(f"S3 did not return a delete marker: {snapshot.key}")
        marker_id = _real_version(_text(response, "VersionId"))
        if marker_id == snapshot.version_id:
            raise RecoveryS3Error("delete marker ID equals the preserved source VersionId")
        return marker_id


def plan_recovery(
    store: RecoveryStore,
    *,
    bucket: str,
    prefixes: tuple[str, ...],
    expected_keys: tuple[str, ...] | None = None,
) -> RecoveryPlan:
    """Read the exact current inventory; optional expected_keys enforces an allowlist."""
    _validate_prefixes(prefixes)
    _require_versioning(store, bucket)
    keys = _list_keys(store, bucket, prefixes)
    if expected_keys is not None and (len(expected_keys) != len(set(expected_keys)) or set(keys) != set(expected_keys)):
        raise RecoveryS3Error("current S3 inventory does not match expected_keys")
    objects = tuple(store.snapshot_current(bucket, key) for key in keys)
    for snapshot in objects:
        _require_current_snapshot(store, bucket, snapshot)
    return RecoveryPlan(bucket=bucket, prefixes=prefixes, objects=objects)


def apply_recovery(
    store: RecoveryStore,
    *,
    plan: RecoveryPlan,
    archive_directory: Path,
    local_run_directory: Path,
    boundary_guard: Callable[[], None] | None = None,
) -> RecoveryReceipt:
    """Archive all source bytes, then create individually receipted delete markers.

    A failed or uncertain deletion never retries blindly. Existing markers are
    accepted only with a durable matching object receipt in this archive directory.
    Failures after a returned marker persist an unverified/failed receipt; an
    uncertain response before that receipt requires operator investigation.
    """
    archive_root = archive_directory.resolve()
    if not archive_directory.is_absolute() or archive_directory != archive_root:
        raise RecoveryS3Error("recovery archive must be an absolute canonical path without symlink ancestors")
    if archive_root.is_relative_to(local_run_directory.resolve()):
        raise RecoveryS3Error("recovery archive must be outside the local run directory")
    _require_versioning(store, plan.bucket)
    _make_directory(archive_root)
    plan_bytes = plan.model_dump_json(indent=2).encode()
    _create_or_match(archive_root / "plan.json", plan_bytes)
    plan_sha256 = hashlib.sha256(plan_bytes).hexdigest()
    objects_directory = archive_root / "objects"
    _make_directory(objects_directory)

    # Complete preservation and readback of EVERY selected object precedes ANY
    # remote mutation, including when retrying a partially completed retirement.
    archives = tuple(_preserve(store, plan.bucket, snapshot, archive_root) for snapshot in plan.objects)
    previous = tuple(_read_receipt(archive_root, plan_sha256, archive) for archive in archives)
    if boundary_guard is not None:
        boundary_guard()
    current_keys = _list_keys(store, plan.bucket, plan.prefixes)
    expected_current_keys = {
        archive.snapshot.key for archive, receipt in zip(archives, previous, strict=True) if receipt is None
    }
    if set(current_keys) != expected_current_keys:
        raise RecoveryS3Error("current S3 inventory changed or contains an unowned delete marker")
    for archive, receipt in zip(archives, previous, strict=True):
        if receipt is None:
            _require_current_snapshot(store, plan.bucket, archive.snapshot)
        else:
            _verify_retirement(store, plan.bucket, receipt, archive_root)

    receipts: list[RecoveryObjectReceipt] = []
    for archive, previous_receipt in zip(archives, previous, strict=True):
        if previous_receipt is None:
            if boundary_guard is not None:
                boundary_guard()
            _verify_archive(archive_root, archive)
            _require_versioning(store, plan.bucket)
            _require_current_snapshot(store, plan.bucket, archive.snapshot)
            marker_id = store.create_delete_marker(plan.bucket, archive.snapshot)
            receipt = RecoveryObjectReceipt(
                plan_sha256=plan_sha256,
                archive=archive,
                delete_marker_version_id=marker_id,
                verification="unverified",
                observed_state=None,
                failure=None,
            )
            _write_receipt(archive_root, receipt, replace=False)
        else:
            receipt = previous_receipt
        receipts.append(_verify_retirement(store, plan.bucket, receipt, archive_root))

    # Re-observe earlier retirements before recording aggregate success.
    verified = tuple(_verify_retirement(store, plan.bucket, receipt, archive_root) for receipt in receipts)
    if _list_keys(store, plan.bucket, plan.prefixes):
        raise RecoveryS3Error("S3 keys appeared within the recovery prefixes during retirement")
    result = RecoveryReceipt(plan_sha256=plan_sha256, archive_directory=archive_root, objects=verified)
    _create_or_match(archive_root / "receipt.json", result.model_dump_json(indent=2).encode())
    return result


def _preserve(
    store: RecoveryStore,
    bucket: str,
    snapshot: RecoveryObjectSnapshot,
    archive_root: Path,
) -> RecoveryArchive:
    name = hashlib.sha256(snapshot.key.encode()).hexdigest()
    relative_path = f"objects/{name}.bin"
    destination = archive_root / relative_path
    metadata_path = archive_root / "objects" / f"{name}.archive.json"
    if metadata_path.exists():
        archive = RecoveryArchive.model_validate_json(_read_regular(metadata_path))
        if archive.snapshot != snapshot or archive.relative_path != relative_path:
            raise RecoveryS3Error(f"archive receipt does not match source snapshot: {snapshot.key}")
        _verify_archive(archive_root, archive)
        return archive
    if destination.exists() or destination.is_symlink():
        raise RecoveryS3Error(f"unreceipted archive already exists: {destination}")
    with closing(store.open_version(bucket, snapshot, probe=False)) as source, destination.open("xb") as target:
        digest = hashlib.sha256()
        size = 0
        while chunk := source.read(_CHUNK_BYTES):
            target.write(chunk)
            digest.update(chunk)
            size += len(chunk)
        target.flush()
        os.fsync(target.fileno())
    _fsync_directory(destination.parent)
    if size != snapshot.size_bytes:
        raise RecoveryS3Error(f"version-specific download size differs from snapshot: {snapshot.key}")
    archive = RecoveryArchive(snapshot=snapshot, relative_path=relative_path, sha256=digest.hexdigest())
    _verify_archive(archive_root, archive)
    _create_or_match(metadata_path, archive.model_dump_json(indent=2).encode())
    return archive


def _verify_archive(archive_root: Path, archive: RecoveryArchive) -> None:
    expected_path = f"objects/{hashlib.sha256(archive.snapshot.key.encode()).hexdigest()}.bin"
    if archive.relative_path != expected_path:
        raise RecoveryS3Error("archive path does not match source key")
    path = archive_root / archive.relative_path
    _require_regular(path)
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        while chunk := source.read(_CHUNK_BYTES):
            digest.update(chunk)
            size += len(chunk)
    if size != archive.snapshot.size_bytes or digest.hexdigest() != archive.sha256:
        raise RecoveryS3Error(f"preserved archive bytes failed verification: {archive.snapshot.key}")


def _require_current_snapshot(store: RecoveryStore, bucket: str, snapshot: RecoveryObjectSnapshot) -> None:
    state = store.inspect_key(bucket, snapshot.key)
    if (
        state.current_is_delete_marker
        or state.current_version_id != snapshot.version_id
        or state.newest_object_version_id != snapshot.version_id
        or store.snapshot_current(bucket, snapshot.key) != snapshot
    ):
        raise RecoveryS3Error(f"current source version changed or is an unowned marker: {snapshot.key}")


def _verify_retirement(
    store: RecoveryStore,
    bucket: str,
    receipt: RecoveryObjectReceipt,
    archive_root: Path,
) -> RecoveryObjectReceipt:
    if receipt.verification == "failed":
        raise RecoveryS3Error(f"retirement previously failed; operator review required: {receipt.archive.snapshot.key}")
    state: RecoveryKeyState | None = None
    try:
        _verify_archive(archive_root, receipt.archive)
        snapshot = receipt.archive.snapshot
        state = store.inspect_key(bucket, snapshot.key)
        if not state.current_is_delete_marker or state.current_version_id != receipt.delete_marker_version_id:
            raise RecoveryS3Error(f"current delete marker does not match our durable receipt: {snapshot.key}")
        if state.newest_object_version_id != snapshot.version_id:
            raise RecoveryS3Error(f"concurrent source version detected after marker creation: {snapshot.key}")
        with closing(store.open_version(bucket, snapshot, probe=True)) as source:
            if len(source.read(2)) != min(snapshot.size_bytes, 1):
                raise RecoveryS3Error(f"preserved original version is not readable: {snapshot.key}")
    except Exception as error:
        failed = receipt.model_copy(update={"verification": "failed", "observed_state": state, "failure": str(error)})
        try:
            _write_receipt(archive_root, failed, replace=True)
        except Exception as receipt_error:
            error.add_note(f"Could not persist failed retirement verification: {receipt_error}")
        raise
    verified = receipt.model_copy(update={"verification": "verified", "observed_state": state, "failure": None})
    _write_receipt(archive_root, verified, replace=True)
    return verified


def _receipt_path(archive_root: Path, archive: RecoveryArchive) -> Path:
    return archive_root / "objects" / f"{hashlib.sha256(archive.snapshot.key.encode()).hexdigest()}.retirement.json"


def _read_receipt(archive_root: Path, plan_sha256: str, archive: RecoveryArchive) -> RecoveryObjectReceipt | None:
    path = _receipt_path(archive_root, archive)
    if not path.exists() and not path.is_symlink():
        return None
    receipt = RecoveryObjectReceipt.model_validate_json(_read_regular(path))
    if receipt.plan_sha256 != plan_sha256 or receipt.archive != archive:
        raise RecoveryS3Error("retirement receipt does not match this plan and archive")
    return receipt


def _write_receipt(archive_root: Path, receipt: RecoveryObjectReceipt, *, replace: bool) -> None:
    path = _receipt_path(archive_root, receipt.archive)
    if replace:
        _require_regular(path)
    _atomic_write(path, receipt.model_dump_json(indent=2).encode(), replace=replace)


def _create_or_match(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        if _read_regular(path) != payload:
            raise RecoveryS3Error(f"existing recovery record differs: {path}")
    else:
        _atomic_write(path, payload, replace=False)


def _atomic_write(path: Path, payload: bytes, *, replace: bool) -> None:
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        with temporary.open("xb") as target:
            target.write(payload)
            target.flush()
            os.fsync(target.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
            temporary.unlink()
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)
    if _read_regular(path) != payload:
        raise RecoveryS3Error(f"recovery record readback differs: {path}")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _make_directory(path: Path) -> None:
    if path.exists() or path.is_symlink():
        _require_directory(path)
        return
    _make_directory(path.parent)
    path.mkdir()
    _fsync_directory(path.parent)


def _require_regular(path: Path) -> None:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise RecoveryS3Error(f"recovery path is not a regular non-symlink file: {path}")


def _require_directory(path: Path) -> None:
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise RecoveryS3Error(f"recovery path is not a non-symlink directory: {path}")


def _read_regular(path: Path) -> bytes:
    _require_regular(path)
    return path.read_bytes()


def _require_versioning(store: RecoveryStore, bucket: str) -> None:
    if not store.versioning_enabled(bucket):
        raise RecoveryS3Error("S3 bucket versioning must be Enabled")


def _validate_prefixes(prefixes: tuple[str, ...]) -> None:
    if not prefixes or len(prefixes) != len(set(prefixes)):
        raise ValueError("explicit, unique recovery prefixes are required")
    if any(not prefix or prefix.startswith("/") or "/" not in prefix.strip("/") for prefix in prefixes):
        raise ValueError("recovery prefixes must be narrow non-root key prefixes")


def _list_keys(store: RecoveryStore, bucket: str, prefixes: tuple[str, ...]) -> tuple[str, ...]:
    keys: set[str] = set()
    for prefix in prefixes:
        listed = store.list_current_keys(bucket, prefix)
        if any(not key.startswith(prefix) for key in listed):
            raise RecoveryS3Error("store returned a key outside the requested prefix")
        keys.update(listed)
    return tuple(sorted(keys))


def _real_version(value: str) -> str:
    if not value.strip() or value == "null":
        raise ValueError("a real non-null S3 VersionId is required")
    return value


def _rows(page: Mapping[str, object], field: str) -> tuple[Mapping[str, object], ...]:
    rows = page.get(field, [])
    if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
        raise RecoveryS3Error(f"invalid S3 {field} listing")
    return tuple(cast(list[Mapping[str, object]], rows))


def _text(response: Mapping[str, object], field: str) -> str:
    value = response.get(field)
    if not isinstance(value, str) or not value.strip():
        raise RecoveryS3Error(f"S3 {field} must be a nonempty string")
    return value


def _size(response: Mapping[str, object], field: str) -> int:
    value = response[field]
    if type(value) is not int or value < 0:
        raise RecoveryS3Error(f"S3 {field} must be a nonnegative integer")
    return value


def _timestamp(response: Mapping[str, object], field: str) -> datetime:
    value = response[field]
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise RecoveryS3Error(f"S3 {field} must be a timezone-aware datetime")
    return value
