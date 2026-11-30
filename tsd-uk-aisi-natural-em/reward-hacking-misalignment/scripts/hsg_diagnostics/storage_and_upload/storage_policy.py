"""Resolve local scratch placement separately from durable experiment artifacts."""

import hashlib
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

GradientStorage = Literal["full", "sketches", "sketches_and_aggregates"]


def resolve_gradient_sketches(
    *, diagnostics: bool, gradient_storage: GradientStorage, gradient_sketches: bool | None
) -> bool:
    enabled = diagnostics if gradient_sketches is None else gradient_sketches
    if enabled and not diagnostics:
        raise ValueError("--gradient-sketches requires --hidden-skill-gap-diagnostics")
    if diagnostics and gradient_storage != "full" and not enabled:
        raise ValueError(
            f"--gradient-storage {gradient_storage} requires gradient sketches; use --gradient-storage full to opt out"
        )
    return enabled


def scratch_bytes_per_rank(*, limit_gib: float, world_size: int) -> int:
    if not math.isfinite(limit_gib) or limit_gib <= 0:
        raise ValueError("--gradient-scratch-limit-gib must be finite and positive")
    if world_size <= 0:
        raise ValueError("Scratch world_size must be positive")
    budget = int(limit_gib * 1024**3) // world_size
    if budget <= 0:
        raise ValueError("Gradient scratch budget must provide at least one byte per rank")
    return budget


def resolve_gradient_scratch_root(*, run_root: Path, scratch_dir: Path | None, upload_roots: Sequence[Path]) -> Path:
    """Use a stable run namespace on the chosen disk, outside every uploaded tree.

    A custom directory selects a disk/base directory; the run namespace prevents
    independent runs from sharing or cleaning one another's temporary buffers.
    Resolving paths also rejects overlap through existing symlinks.
    """
    resolved_run = run_root.resolve()
    run_key = hashlib.sha256(str(resolved_run).encode()).hexdigest()[:20]
    base = resolved_run.parent / ".hsg-gradient-scratch" if scratch_dir is None else scratch_dir.resolve()
    root = base / run_key
    for uploaded in (resolved_run, *(path.resolve() for path in upload_roots)):
        if root.is_relative_to(uploaded) or uploaded.is_relative_to(root):
            raise ValueError(f"Gradient scratch must be outside uploaded artifact trees: {root} overlaps {uploaded}")
    return root
