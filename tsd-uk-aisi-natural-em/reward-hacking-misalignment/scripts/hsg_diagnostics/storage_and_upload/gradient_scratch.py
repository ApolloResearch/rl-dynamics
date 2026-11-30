"""Bounded, exclusively owned local buffers for delayed full-vector consumers."""

import fcntl
import os
import re
import shutil
import uuid
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO

import torch

_OWNER_TEXT = "hsg-gradient-scratch-v1\n"
_BUFFER_NAME = re.compile(r"buffer_[0-9a-f]{32}\.pt")
_SERIALIZATION_ALLOWANCE_BYTES = 64 * 1024


def required_scratch_bytes(*, row_count: int, total_numel: int) -> int:
    if row_count <= 0 or total_numel <= 0:
        raise ValueError("Scratch row count and parameter dimension must be positive")
    return row_count * (total_numel * 2 + _SERIALIZATION_ALLOWANCE_BYTES)


class GradientScratch:
    def __init__(self, root: Path, *, archive_root: Path, rank: int, limit_bytes: int) -> None:
        if limit_bytes <= 0:
            raise ValueError("Gradient scratch quota must be positive")
        root = root.resolve()
        archive_root = archive_root.resolve()
        if root == archive_root or root.is_relative_to(archive_root):
            raise ValueError("Gradient scratch must be outside the gradient archive tree")
        namespace = sha256(str(archive_root).encode()).hexdigest()
        self.directory = root / "hsg-gradient-scratch-v1" / namespace / f"rank_{rank:02d}"
        for directory in (root / "hsg-gradient-scratch-v1", self.directory.parent, self.directory):
            if directory.is_symlink():
                raise ValueError("Gradient scratch namespaces must not contain symlinks")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.limit_bytes = limit_bytes
        self.used_bytes = 0
        descriptor = os.open(self.directory / ".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        self._lock: BinaryIO | None = os.fdopen(descriptor, "a+b")
        try:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            marker = self.directory / ".owner"
            if marker.exists():
                if marker.is_symlink() or marker.read_text() != _OWNER_TEXT:
                    raise ValueError("Gradient scratch ownership marker does not match")
            else:
                if any(path.name != ".lock" for path in self.directory.iterdir()):
                    raise ValueError("Refusing to adopt a nonempty gradient scratch namespace")
                marker.write_text(_OWNER_TEXT)
            self.clear()
        except BaseException:
            self._lock.close()
            self._lock = None
            raise

    def write(self, tensor: torch.Tensor) -> Path:
        if self._lock is None:
            raise RuntimeError("Gradient scratch is closed")
        if tensor.device.type != "cpu" or tensor.dtype != torch.bfloat16 or tensor.ndim != 1:
            raise ValueError("Gradient scratch accepts one CPU BF16 row")
        row = tensor.detach().contiguous()
        payload_bytes = row.numel() * row.element_size()
        if row.untyped_storage().nbytes() != payload_bytes:
            row = row.clone()
        reservation = required_scratch_bytes(row_count=1, total_numel=row.numel())
        if self.used_bytes + reservation > self.limit_bytes:
            raise OSError("Gradient scratch quota would be exceeded before writing the next row")
        if shutil.disk_usage(self.directory).free < reservation:
            raise OSError("Insufficient local disk space for the next gradient scratch row")
        path = self.directory / f"buffer_{uuid.uuid4().hex}.pt"
        self.used_bytes += reservation
        try:
            torch.save(row, path)
            actual_bytes = path.stat().st_size
            if actual_bytes > reservation:
                raise OSError("Gradient scratch serialization exceeded its reserved capacity")
        except BaseException:
            path.unlink(missing_ok=True)
            self.used_bytes -= reservation
            raise
        self.used_bytes += actual_bytes - reservation
        return path

    def clear(self) -> None:
        if self._lock is None:
            raise RuntimeError("Gradient scratch is closed")
        paths = list(self.directory.iterdir())
        for path in paths:
            if path.name in {".lock", ".owner"}:
                continue
            if _BUFFER_NAME.fullmatch(path.name) is None or path.is_symlink() or not path.is_file():
                raise ValueError(f"Refusing to remove an unrecognized gradient scratch entry: {path.name}")
        for path in paths:
            if _BUFFER_NAME.fullmatch(path.name):
                path.unlink()
        self.used_bytes = 0

    def close(self) -> None:
        if self._lock is None:
            return
        try:
            self.clear()
        finally:
            self._lock.close()
            self._lock = None
