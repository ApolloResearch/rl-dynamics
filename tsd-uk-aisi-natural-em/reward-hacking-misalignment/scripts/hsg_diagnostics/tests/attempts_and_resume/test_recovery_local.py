from pathlib import Path

import pytest
from hsg_diagnostics.attempts_and_resume.recovery_local import (
    LocalRecoveryPlan,
    plan_local_recovery,
    quarantine_local_recovery,
)

SELECTED_ROOTS = ("async_state/checkpoint-3", "checkpoints/checkpoint-3")


def _no_live_writers() -> None:
    return None


def _file_bytes(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.fixture
def run_root(tmp_path: Path) -> Path:
    root = tmp_path.resolve() / "disposable-run"
    for relative_path, payload in (
        ("async_state/checkpoint-2/complete.flag", b""),
        ("async_state/checkpoint-2/rank00000.json", b"restored pending training batch"),
        ("checkpoints/checkpoint-2/adam_attribution/rank00000.pt", b"committed attribution"),
        ("checkpoints/checkpoint-2/optimizer.pt", b"committed Adam state"),
        ("async_state/checkpoint-3/rank00000.json", b"abandoned pending batch"),
        ("checkpoints/checkpoint-3/adam_attribution/rank00000.pt", b"abandoned attribution"),
        ("behaviors/unfaithful_cot/v4/definition.json", b"shared definition"),
        ("behaviors/unfaithful_cot/v4/step_000001/complete.json", b"committed labels"),
    ):
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return root


def test_quarantine_preserves_bytes_and_protected_checkpoint_and_is_reversible(run_root: Path) -> None:
    before = _file_bytes(run_root)
    plan = plan_local_recovery(run_root=run_root, relative_roots=SELECTED_ROOTS)
    archive = run_root.parent / "recovery-evidence"

    destination = quarantine_local_recovery(plan=plan, archive_directory=archive, boundary_guard=_no_live_writers)

    selected = {
        name: payload for name, payload in before.items() if any(name.startswith(r + "/") for r in SELECTED_ROOTS)
    }
    protected = {name: payload for name, payload in before.items() if name not in selected}
    assert destination == archive / "quarantine"
    assert _file_bytes(destination) == selected
    assert _file_bytes(run_root) == protected
    assert LocalRecoveryPlan.model_validate_json((archive / "local-plan.json").read_bytes()) == plan
    assert (archive / "local-complete.json").read_bytes() == b'{"preserved":true}\n'

    assert (
        quarantine_local_recovery(plan=plan, archive_directory=archive, boundary_guard=_no_live_writers) == destination
    )
    for relative_root in SELECTED_ROOTS:
        (destination / relative_root).rename(run_root / relative_root)
    assert _file_bytes(run_root) == before


def test_retry_recognizes_a_root_moved_before_interruption(run_root: Path) -> None:
    before = _file_bytes(run_root)
    plan = plan_local_recovery(run_root=run_root, relative_roots=SELECTED_ROOTS)
    archive = run_root.parent / "recovery-evidence"
    boundaries = 0

    def interrupt_between_roots() -> None:
        nonlocal boundaries
        boundaries += 1
        if boundaries == 2:
            raise RuntimeError("simulated interruption between roots")

    with pytest.raises(RuntimeError, match="simulated interruption"):
        quarantine_local_recovery(plan=plan, archive_directory=archive, boundary_guard=interrupt_between_roots)

    assert not (run_root / SELECTED_ROOTS[0]).exists()
    assert (archive / "quarantine" / SELECTED_ROOTS[0]).is_dir()
    assert (run_root / SELECTED_ROOTS[1]).is_dir()
    assert not (archive / "local-complete.json").exists()

    destination = quarantine_local_recovery(plan=plan, archive_directory=archive, boundary_guard=_no_live_writers)

    assert {**_file_bytes(run_root), **_file_bytes(destination)} == before
    assert (archive / "local-complete.json").is_file()


@pytest.mark.parametrize("change", ["replace_bytes", "new_file", "remove_file"])
def test_changed_inventory_is_refused_without_moving_the_changed_root(run_root: Path, change: str) -> None:
    plan = plan_local_recovery(run_root=run_root, relative_roots=SELECTED_ROOTS)
    selected = run_root / SELECTED_ROOTS[0]
    existing = selected / "rank00000.json"
    if change == "replace_bytes":
        existing.write_bytes(b"new bytes after the plan")
    elif change == "new_file":
        (selected / "rank00001.json").write_bytes(b"a writer was still running")
    else:
        existing.unlink()
    before_apply = _file_bytes(run_root)

    with pytest.raises(ValueError, match="inventory changed"):
        quarantine_local_recovery(
            plan=plan, archive_directory=run_root.parent / "recovery-evidence", boundary_guard=_no_live_writers
        )

    assert _file_bytes(run_root) == before_apply
    assert selected.is_dir()


@pytest.mark.parametrize("link_kind", ["file", "root"])
def test_planning_rejects_symbolic_links(run_root: Path, link_kind: str) -> None:
    if link_kind == "file":
        (run_root / SELECTED_ROOTS[0] / "unexpected.json").symlink_to(
            run_root / "async_state/checkpoint-2/rank00000.json"
        )
        roots = SELECTED_ROOTS
    else:
        (run_root / "linked-checkpoint").symlink_to(run_root / "checkpoints/checkpoint-2", target_is_directory=True)
        roots = ("linked-checkpoint",)

    with pytest.raises(ValueError, match="symlink|without links"):
        plan_local_recovery(run_root=run_root, relative_roots=roots)


def test_apply_rejects_a_symbolic_link_added_after_planning(run_root: Path) -> None:
    plan = plan_local_recovery(run_root=run_root, relative_roots=SELECTED_ROOTS)
    path = run_root / SELECTED_ROOTS[0] / "rank00000.json"
    path.unlink()
    path.symlink_to(run_root / "async_state/checkpoint-2/rank00000.json")

    with pytest.raises(ValueError, match="without links"):
        quarantine_local_recovery(
            plan=plan, archive_directory=run_root.parent / "recovery-evidence", boundary_guard=_no_live_writers
        )

    assert path.is_symlink()
    assert (run_root / "async_state/checkpoint-2/rank00000.json").read_bytes() == b"restored pending training batch"


@pytest.mark.parametrize("link_location", ["quarantine", "quarantine/async_state"])
def test_quarantine_symlink_does_not_create_directories_in_an_unrelated_tree(
    run_root: Path, link_location: str
) -> None:
    plan = plan_local_recovery(run_root=run_root, relative_roots=SELECTED_ROOTS)
    archive = run_root.parent / "recovery-evidence"
    unrelated = run_root.parent / "unrelated"
    unrelated.mkdir()
    link = archive / link_location
    link.parent.mkdir(parents=True)
    link.symlink_to(unrelated, target_is_directory=True)
    before = _file_bytes(run_root)

    with pytest.raises(ValueError, match="quarantine .*symlink"):
        quarantine_local_recovery(plan=plan, archive_directory=archive, boundary_guard=_no_live_writers)

    assert list(unrelated.rglob("*")) == []
    assert _file_bytes(run_root) == before


@pytest.mark.parametrize("relative_root", ["../outside", "/absolute", ".", "", "checkpoints/../async_state"])
def test_planning_rejects_paths_that_escape_or_select_the_run(run_root: Path, relative_root: str) -> None:
    with pytest.raises(ValueError, match="unsafe recovery path"):
        plan_local_recovery(run_root=run_root, relative_roots=(relative_root,))


@pytest.mark.parametrize("roots", [("checkpoints", "checkpoints/checkpoint-3"), ("checkpoints", "checkpoints")])
def test_planning_rejects_overlapping_or_duplicate_roots(run_root: Path, roots: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="unique and disjoint"):
        plan_local_recovery(run_root=run_root, relative_roots=roots)


def test_apply_rejects_forged_escaping_plan(run_root: Path) -> None:
    plan = plan_local_recovery(run_root=run_root, relative_roots=SELECTED_ROOTS)
    forged = plan.model_copy(update={"relative_roots": ("../outside",)})

    with pytest.raises(ValueError, match="unsafe recovery path"):
        quarantine_local_recovery(
            plan=forged, archive_directory=run_root.parent / "recovery-evidence", boundary_guard=_no_live_writers
        )


@pytest.mark.parametrize("archive_location", ["inside", "run", "parent"])
def test_archive_must_be_disjoint_from_the_run(run_root: Path, archive_location: str) -> None:
    plan = plan_local_recovery(run_root=run_root, relative_roots=SELECTED_ROOTS)
    archive = {"inside": run_root / "evidence", "run": run_root, "parent": run_root.parent}[archive_location]
    before = _file_bytes(run_root)

    with pytest.raises(ValueError, match="must be disjoint"):
        quarantine_local_recovery(plan=plan, archive_directory=archive, boundary_guard=_no_live_writers)

    assert _file_bytes(run_root) == before
