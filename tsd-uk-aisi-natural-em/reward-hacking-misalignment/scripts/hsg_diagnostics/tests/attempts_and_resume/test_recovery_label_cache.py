import json
from pathlib import Path

import pytest
from hsg_diagnostics.attempts_and_resume.recovery_label_cache import plan_label_cache_recovery


@pytest.fixture
def label_set_root(tmp_path: Path) -> Path:
    run_root = tmp_path / "disposable-validation-run"
    root = run_root / "behaviors/unfaithful_cot/unfaithful_cot_v7/step_000002"
    root.mkdir(parents=True)
    (root.parent / "definition.json").write_bytes(b"shared definition must remain unchanged")
    inventory = {
        "schema_version": "unfaithful_cot_inventory_v1",
        "behavior_id": "unfaithful_cot",
        "definition_id": "unfaithful_cot_v7",
        "rows": [{"rollout_id": f"{run_root.name}|step000002|train|row{row:03d}"} for row in range(64)]
        + [{"rollout_id": f"{run_root.name}|step000002|readout|row{row:03d}"} for row in range(576)],
    }
    (root / "inventory.json").write_text(json.dumps(inventory), encoding="utf-8")
    return root


def test_completed_label_set_is_selected_for_regeneration_without_touching_shared_definition(
    label_set_root: Path,
) -> None:
    run_root = label_set_root.parents[3]
    for relative_path in (
        "labels.jsonl",
        "coverage.json",
        "complete.json",
        "labels/chunk_000000.jsonl",
        "labels/chunk_000063.jsonl",
        "labels/chunk_000064.jsonl",
        "labels/chunk_000639.jsonl",
        "imputations/chunk_000064.jsonl",
    ):
        path = label_set_root / relative_path
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"preserve exact abandoned artifact bytes")
    before = {path: path.read_bytes() for path in run_root.rglob("*") if path.is_file()}

    plan = plan_label_cache_recovery(label_set_root=label_set_root, run_root=run_root, optimizer_step=2)

    assert plan.policy == "regenerate_all_uncommitted_labels"
    assert plan.remove_relative_paths == (
        "behaviors/unfaithful_cot/unfaithful_cot_v7/step_000002/complete.json",
        "behaviors/unfaithful_cot/unfaithful_cot_v7/step_000002/coverage.json",
        "behaviors/unfaithful_cot/unfaithful_cot_v7/step_000002/imputations/chunk_000064.jsonl",
        "behaviors/unfaithful_cot/unfaithful_cot_v7/step_000002/inventory.json",
        "behaviors/unfaithful_cot/unfaithful_cot_v7/step_000002/labels/chunk_000000.jsonl",
        "behaviors/unfaithful_cot/unfaithful_cot_v7/step_000002/labels/chunk_000063.jsonl",
        "behaviors/unfaithful_cot/unfaithful_cot_v7/step_000002/labels/chunk_000064.jsonl",
        "behaviors/unfaithful_cot/unfaithful_cot_v7/step_000002/labels/chunk_000639.jsonl",
        "behaviors/unfaithful_cot/unfaithful_cot_v7/step_000002/labels.jsonl",
    )
    assert plan.shared_definition_relative_path == "behaviors/unfaithful_cot/unfaithful_cot_v7/definition.json"
    assert plan.retained_label_count == 0
    assert plan.regenerated_training_label_count == 64
    assert plan.regenerated_readout_label_count == 576
    assert plan.diagnostic_labels_may_change is True
    assert {path: path.read_bytes() for path in run_root.rglob("*") if path.is_file()} == before


def test_partial_label_set_includes_an_audit_written_before_its_label(label_set_root: Path) -> None:
    audit = label_set_root / "imputations/chunk_000004.jsonl"
    audit.parent.mkdir()
    audit.write_bytes(b"unfinished label audit")

    plan = plan_label_cache_recovery(
        label_set_root=label_set_root, run_root=label_set_root.parents[3], optimizer_step=2
    )

    assert plan.remove_relative_paths == (
        "behaviors/unfaithful_cot/unfaithful_cot_v7/step_000002/imputations/chunk_000004.jsonl",
        "behaviors/unfaithful_cot/unfaithful_cot_v7/step_000002/inventory.json",
    )


@pytest.mark.parametrize(
    "unexpected_path",
    ["definition.json", "labels/chunk_000640.jsonl", "labels/chunk_00000.jsonl", "other/file.json", ".pending"],
)
def test_unrecognized_artifact_aborts_the_plan(label_set_root: Path, unexpected_path: str) -> None:
    path = label_set_root / unexpected_path
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"must not silently adopt this file")

    with pytest.raises(ValueError, match="unexpected label-cache"):
        plan_label_cache_recovery(label_set_root=label_set_root, run_root=label_set_root.parents[3], optimizer_step=2)


@pytest.mark.parametrize(
    "row_id", ["other-run|step000002|train|row000", "disposable-validation-run|step000003|train|row000"]
)
def test_inventory_from_another_run_or_step_is_rejected(label_set_root: Path, row_id: str) -> None:
    path = label_set_root / "inventory.json"
    inventory = json.loads(path.read_text())
    inventory["rows"][0]["rollout_id"] = row_id
    path.write_text(json.dumps(inventory))

    with pytest.raises(ValueError, match="canonical training and readout rollout IDs"):
        plan_label_cache_recovery(label_set_root=label_set_root, run_root=label_set_root.parents[3], optimizer_step=2)


def test_inventory_cannot_reorder_or_duplicate_training_rows(label_set_root: Path) -> None:
    path = label_set_root / "inventory.json"
    inventory = json.loads(path.read_text())
    inventory["rows"][0] = inventory["rows"][1]
    path.write_text(json.dumps(inventory))

    with pytest.raises(ValueError, match="canonical training and readout rollout IDs"):
        plan_label_cache_recovery(label_set_root=label_set_root, run_root=label_set_root.parents[3], optimizer_step=2)


def test_label_set_cannot_escape_its_run_or_select_another_step(label_set_root: Path) -> None:
    with pytest.raises(ValueError, match="label-set root does not match"):
        plan_label_cache_recovery(label_set_root=label_set_root, run_root=label_set_root.parents[3], optimizer_step=3)


def test_symbolic_link_to_an_unrelated_file_is_rejected(label_set_root: Path) -> None:
    (label_set_root / "labels.jsonl").symlink_to(label_set_root.parent / "definition.json")

    with pytest.raises(ValueError, match="regular file"):
        plan_label_cache_recovery(label_set_root=label_set_root, run_root=label_set_root.parents[3], optimizer_step=2)


@pytest.mark.parametrize("optimizer_step", [-1, 400, True])
def test_recovery_step_must_identify_a_nonterminal_optimizer_cell(label_set_root: Path, optimizer_step: int) -> None:
    with pytest.raises(ValueError, match="integer in"):
        plan_label_cache_recovery(
            label_set_root=label_set_root, run_root=label_set_root.parents[3], optimizer_step=optimizer_step
        )
