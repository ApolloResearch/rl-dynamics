"""Preserve a reviewed failed-update inventory by renaming it outside the run tree."""

import hashlib
import os
import stat
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class LocalEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    relative_path: str
    kind: Literal["file", "directory"]
    size_bytes: int = Field(ge=0)
    sha256: str | None


class LocalRecoveryPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_root: Path
    relative_roots: tuple[str, ...]
    entries: tuple[LocalEntry, ...]


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def canonical_outside_directory(path: Path, run_root: Path) -> None:
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError("recovery directory must be absolute and canonical")
    if path.is_relative_to(run_root) or run_root.is_relative_to(path):
        raise ValueError("recovery directory and run must be disjoint")


def _safe_relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if path.is_absolute() or str(path) != value or not path.parts or any(p in {".", ".."} for p in path.parts):
        raise ValueError(f"unsafe recovery path: {value}")
    return path


def _inventory(root: Path, relative_roots: tuple[str, ...]) -> tuple[LocalEntry, ...]:
    entries: list[LocalEntry] = []
    for relative_root in relative_roots:
        path = root / _safe_relative_path(relative_root)
        if path.resolve() != path:
            raise ValueError(f"recovery path contains a symlink: {path}")
        if not path.exists():
            continue
        for entry in [path, *sorted(path.rglob("*"))] if path.is_dir() else [path]:
            metadata = entry.lstat()
            if stat.S_ISDIR(metadata.st_mode):
                kind, size, digest = "directory", 0, None
            elif stat.S_ISREG(metadata.st_mode) and metadata.st_nlink == 1:
                kind, size, digest = "file", metadata.st_size, file_sha256(entry)
            else:
                raise ValueError(f"recovery requires regular files without links: {entry}")
            entries.append(
                LocalEntry(
                    relative_path=entry.relative_to(root).as_posix(),
                    kind=kind,
                    size_bytes=size,
                    sha256=digest,
                )
            )
    return tuple(sorted(entries, key=lambda entry: entry.relative_path))


def plan_local_recovery(*, run_root: Path, relative_roots: tuple[str, ...]) -> LocalRecoveryPlan:
    if not run_root.is_absolute() or run_root.resolve(strict=True) != run_root or not run_root.is_dir():
        raise ValueError("run root must be a canonical absolute directory")
    roots = tuple(sorted(relative_roots))
    paths = [_safe_relative_path(value) for value in roots]
    if len(set(paths)) != len(paths) or any(a.is_relative_to(b) for a in paths for b in paths if a != b):
        raise ValueError("quarantine roots must be unique and disjoint")
    return LocalRecoveryPlan(run_root=run_root, relative_roots=roots, entries=_inventory(run_root, roots))


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_recovery_record(path: Path, payload: bytes) -> None:
    """Create a durable immutable record, or accept the same already-written bytes."""
    if path.exists():
        if path.is_symlink() or path.read_bytes() != payload:
            raise ValueError(f"recovery record differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending")
    # An interrupted write cannot be silently treated as a complete record.
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.link(temporary, path)
    _fsync_directory(path.parent)
    temporary.unlink()
    _fsync_directory(path.parent)


def quarantine_local_recovery(
    *, plan: LocalRecoveryPlan, archive_directory: Path, boundary_guard: Callable[[], None]
) -> Path:
    """Rename only unchanged selected roots; safely recognize an interrupted rename.

    The caller owns the checkpoint/attempt proof and remote retirement. Nothing is
    deleted here. A retry accepts each root only in exactly one of its two places.
    """
    canonical_outside_directory(archive_directory, plan.run_root)
    if (
        plan_local_recovery(run_root=plan.run_root, relative_roots=plan.relative_roots).relative_roots
        != plan.relative_roots
    ):
        raise ValueError("local recovery roots are not canonical")
    archive_directory.mkdir(parents=True, exist_ok=True)
    if archive_directory.stat().st_dev != plan.run_root.stat().st_dev:
        raise ValueError("local recovery archive must be on the run filesystem for atomic renames")
    write_recovery_record(archive_directory / "local-plan.json", plan.model_dump_json(indent=2).encode() + b"\n")
    destination_root = archive_directory / "quarantine"
    if destination_root.resolve() != destination_root:
        raise ValueError("quarantine root contains a symlink")
    destination_root.mkdir(exist_ok=True)
    expected_paths = {entry.relative_path for entry in plan.entries}
    for relative_root in plan.relative_roots:
        boundary_guard()
        source = plan.run_root / relative_root
        destination = destination_root / relative_root
        expected = tuple(
            entry for entry in plan.entries if PurePosixPath(entry.relative_path).is_relative_to(relative_root)
        )
        if source.exists() and destination.exists():
            raise ValueError(f"both active and quarantined recovery roots exist: {relative_root}")
        actual_root = destination_root if destination.exists() else plan.run_root
        if _inventory(actual_root, (relative_root,)) != expected:
            raise ValueError(f"local recovery inventory changed: {relative_root}")
        if source.exists():
            if destination.parent.resolve() != destination.parent:
                raise ValueError("quarantine parent contains a symlink")
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.rename(destination)
            _fsync_directory(source.parent)
            _fsync_directory(destination.parent)
        elif relative_root in expected_paths and not destination.exists():
            raise ValueError(f"recovery root missing from both locations: {relative_root}")
    boundary_guard()
    if _inventory(plan.run_root, plan.relative_roots):
        raise ValueError("active recovery paths reappeared")
    if _inventory(destination_root, plan.relative_roots) != plan.entries:
        raise ValueError("quarantined recovery inventory differs")
    write_recovery_record(archive_directory / "local-complete.json", b'{"preserved":true}\n')
    return destination_root
