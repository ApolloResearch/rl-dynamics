"""Upload snapshots and failure records for a script that archives a live run's files.

Such a script must still compare the live inventory after uploading: a verified snapshot
proves those bytes were preserved, not that a growing source file is complete.
This module imports nothing from the training code, so it can be copied beside such a script.
"""

import hashlib
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from botocore.exceptions import ClientError
from pydantic import BaseModel

_COPY_BYTES = 8 * 1024 * 1024
_CHECKSUM_ERRORS = frozenset({"BadDigest", "XAmzContentSHA256Mismatch"})


class ArchiveFileChangedError(RuntimeError):
    pass


class _FileSignature(BaseModel):
    device: int
    inode: int
    size: int
    modified_ns: int
    changed_ns: int

    @classmethod
    def from_stat(cls, stat: os.stat_result) -> "_FileSignature":
        return cls(
            device=stat.st_dev,
            inode=stat.st_ino,
            size=stat.st_size,
            modified_ns=stat.st_mtime_ns,
            changed_ns=stat.st_ctime_ns,
        )


@contextmanager
def upload_snapshot(path: Path, *, expected_sha256: str, directory: Path) -> Iterator[Path]:
    """Yield private, verified bytes for all upload attempts, then remove them."""
    before = _FileSignature.from_stat(path.stat())
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="archive-upload-", dir=directory) as folder:
        snapshot = Path(folder) / "payload"
        digest = hashlib.sha256()
        with path.open("rb") as source, snapshot.open("xb") as target:
            if _FileSignature.from_stat(os.fstat(source.fileno())) != before:
                raise ArchiveFileChangedError("Source replaced before snapshot")
            # Bound the read to the initial size, even if the producer keeps appending.
            remaining = before.size
            while remaining:
                chunk = source.read(min(remaining, _COPY_BYTES))
                if not chunk:
                    raise ArchiveFileChangedError("Source truncated during snapshot")
                target.write(chunk)
                digest.update(chunk)
                remaining -= len(chunk)
            if _FileSignature.from_stat(os.fstat(source.fileno())) != before:
                raise ArchiveFileChangedError("Source changed during snapshot")
        if _FileSignature.from_stat(path.stat()) != before or digest.hexdigest() != expected_sha256:
            raise ArchiveFileChangedError("Snapshot no longer matches the expected source")
        snapshot.chmod(0o400)
        yield snapshot


def _client_error_code(error: ClientError) -> str | None:
    return error.response.get("Error", {}).get("Code")


def archive_failure_is_deferred(error: Exception, *, is_final: bool) -> bool:
    if is_final:
        return False
    if isinstance(error, (ArchiveFileChangedError, FileNotFoundError)):
        return True
    # Compatibility with callers' own explicit post-hash/upload race checks.
    if isinstance(error, RuntimeError) and str(error) in {"file_changed", "preserved_hash_mismatch"}:
        return True
    return isinstance(error, ClientError) and _client_error_code(error) in _CHECKSUM_ERRORS


class ArchiveFileFailure(BaseModel):
    observed_at_utc: datetime
    relative_path: str
    error_type: str
    error_code: str | None
    message_sha256: str
    is_final: bool
    is_deferred: bool


def record_archive_failure(relative_path: str, error: Exception, *, directory: Path, is_final: bool) -> Path:
    """Keep per-file evidence inside the archive's operational evidence directory."""
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Archive failure path must be relative to the retained run")
    record = ArchiveFileFailure(
        observed_at_utc=datetime.now(UTC),
        relative_path=relative_path,
        error_type=type(error).__name__,
        error_code=_client_error_code(error) if isinstance(error, ClientError) else None,
        message_sha256=hashlib.sha256(str(error).encode()).hexdigest(),
        is_final=is_final,
        is_deferred=archive_failure_is_deferred(error, is_final=is_final),
    )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"file-failure-{uuid4().hex}.json"
    with path.open("x") as handle:
        handle.write(record.model_dump_json(indent=2) + "\n")
    return path
