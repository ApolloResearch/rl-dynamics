from pathlib import Path

import pytest
from hsg_diagnostics.storage_and_upload.storage_policy import (
    GradientStorage,
    resolve_gradient_scratch_root,
    resolve_gradient_sketches,
    scratch_bytes_per_rank,
)


def test_fresh_diagnostics_default_to_sketches_and_full_is_explicit() -> None:
    assert resolve_gradient_sketches(diagnostics=True, gradient_storage="sketches", gradient_sketches=None)
    assert resolve_gradient_sketches(diagnostics=True, gradient_storage="full", gradient_sketches=None)
    assert not resolve_gradient_sketches(diagnostics=True, gradient_storage="full", gradient_sketches=False)
    assert not resolve_gradient_sketches(diagnostics=False, gradient_storage="sketches", gradient_sketches=None)
    with pytest.raises(ValueError, match="requires gradient sketches"):
        resolve_gradient_sketches(diagnostics=True, gradient_storage="sketches", gradient_sketches=False)


@pytest.mark.parametrize("mode", ["sketches", "sketches_and_aggregates"])
def test_sketched_individual_storage_requires_sketch_capture(mode: GradientStorage) -> None:
    assert resolve_gradient_sketches(diagnostics=True, gradient_storage=mode, gradient_sketches=None)
    with pytest.raises(ValueError, match="requires gradient sketches"):
        resolve_gradient_sketches(diagnostics=True, gradient_storage=mode, gradient_sketches=False)


@pytest.mark.parametrize("limit", [0, -1, float("nan"), float("inf"), 1e-12])
def test_invalid_scratch_budgets_fail_before_any_io(limit: float) -> None:
    with pytest.raises(ValueError):
        scratch_bytes_per_rank(limit_gib=limit, world_size=4)


def test_default_node_budget_divides_without_overcommit() -> None:
    assert scratch_bytes_per_rank(limit_gib=500, world_size=4) == 125 * 1024**3


def test_scratch_is_stable_isolated_and_outside_every_uploaded_tree(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "experiment"
    scratch = resolve_gradient_scratch_root(run_root=run, scratch_dir=None, upload_roots=[run / "gradients"])
    assert not scratch.is_relative_to(run)
    assert scratch == resolve_gradient_scratch_root(run_root=run, scratch_dir=None, upload_roots=[])
    assert scratch != resolve_gradient_scratch_root(run_root=run.with_name("other"), scratch_dir=None, upload_roots=[])
    with pytest.raises(ValueError, match="outside uploaded artifact trees"):
        resolve_gradient_scratch_root(run_root=run, scratch_dir=run / "run", upload_roots=[])
    with pytest.raises(ValueError, match="outside uploaded artifact trees"):
        resolve_gradient_scratch_root(run_root=run, scratch_dir=None, upload_roots=[scratch.parent])


def test_scratch_rejects_symlink_alias_into_upload_tree(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(run, target_is_directory=True)
    with pytest.raises(ValueError, match="outside uploaded artifact trees"):
        resolve_gradient_scratch_root(run_root=run, scratch_dir=alias, upload_roots=[])
