"""Real retained inputs test receipt boundaries; no completed campaign selection is fabricated."""

from pathlib import Path
from typing import cast

import pytest
import torch
from pydantic import ValidationError

from rl_diversity_toy_companies.common.data import load_yaml, save_yaml
from rl_diversity_toy_companies.paths import repo_root
from rl_diversity_toy_companies.rl.company_sweep_archive import RequestPayload, _receipt
from rl_diversity_toy_companies.rl.company_sweep_config import CAMPAIGN_PATH
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    CollectionSpec,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_numerics import direct_dot
from rl_diversity_toy_companies.rl.company_sweep_qualification import (
    FrozenQualificationControls,
    ProjectionControl,
    QualificationReceipt,
)
from rl_diversity_toy_companies.rl.company_sweep_response_qualification import (
    ProjectionAcceptanceMode,
    ResponseAcceptanceMode,
)
from rl_diversity_toy_companies.rl.company_sweep_selection import (
    WidthEvidenceFiles,
    WidthRegistration,
    WidthSelectionPlan,
    confirmation_states_are_covered,
    evaluate_native_parameters,
    evaluate_pair_control,
    load_width_evidence,
    model_state_digest,
    overlapping_sampling_streams,
    sampling_provenance,
    select_projection_width,
    selected_projection_width,
    verify_projection_selection,
)
from rl_diversity_toy_companies.tests.test_company_sweep_archive import (
    ArchiveInput,
    retained_archive_input,  # noqa: F401
)

ROOT = repo_root()
OPERATIONS = ROOT / "tmp/company_sweep_operations"
CAMPAIGN = CAMPAIGN_PATH


def test_actual_failed_pairs_remain_diagnostics_in_direct_mode() -> None:
    path = OPERATIONS / "gpu_owner_mixed_engine_numerical_initial_originals_v1/qualification.yaml"
    if not path.is_file():
        pytest.skip("Requires the stopped attempt's original same-pass qualification receipt")
    envelope = RequestPayload.model_validate_json(path.read_bytes())
    receipt = QualificationReceipt.model_validate(envelope.payload)
    limit = receipt.numerical_limits["normalized_pair_error_max"]
    strict = [evaluate_pair_control(row, limit) for row in receipt.projection_pairs]
    direct = [
        evaluate_pair_control(row, limit, acceptance_mode="direct_results_with_sketch_diagnostics")
        for row in receipt.projection_pairs
    ]
    assert any(row.status == "failed" for row in strict)
    assert [row.status for row in direct] == [row.status for row in strict]
    assert [row.normalized_error for row in direct] == [row.normalized_error for row in strict]
    assert all(row.direct_status == "passed" for row in direct)
    assert all("direct_status" not in row.model_dump(mode="json") for row in strict)


@pytest.mark.parametrize("direct_dot, sketch_dot, expected", [(0, 0, "passed"), (0, 1, "failed"), (1, 0, "failed")])
def test_direct_mode_preserves_exact_zero_norm_consistency(direct_dot: int, sketch_dot: int, expected: str) -> None:
    # Mathematical zero-vector consistency, not fabricated model data.
    control = ProjectionControl(
        left_row_id="mathematical_zero",
        right_row_id="mathematical_operand",
        sketch_dimension=1,
        direct_dot=direct_dot,
        sketch_dot=sketch_dot,
        operand_norm_product=0,
        normalized_pair_error=None,
        passed=False,
    )
    result = evaluate_pair_control(control, 0, acceptance_mode="direct_results_with_sketch_diagnostics")
    assert result.direct_status == result.status == expected


def test_direct_width_rule_keeps_largest_registered_width_without_smaller_fallback(
    retained_width_plan: WidthSelectionPlan,
) -> None:
    unresolved = select_projection_width(retained_width_plan, []).candidates
    # A decision-rule truth table over actual map identities, never a qualification receipt.
    candidates = [row.model_copy(update={"status": "failed", "direct_status": "passed"}) for row in unresolved]
    assert (
        selected_projection_width(candidates, "direct_results_with_sketch_diagnostics")
        == candidates[-1].sketch_dimension
    )
    assert selected_projection_width(candidates, "strict_calibrated") is None
    candidates[-1] = candidates[-1].model_copy(update={"direct_status": "unresolved"})
    assert selected_projection_width(candidates, "direct_results_with_sketch_diagnostics") is None


def test_bounded_width_decision_preserves_unresolved_native_error(
    retained_width_plan: WidthSelectionPlan,
) -> None:
    original = select_projection_width(retained_width_plan, [])
    assert "response_acceptance_mode" not in original.model_dump(mode="json")
    assert "component_native_error_status" not in original.model_dump(mode="json")
    # Decision algebra on actual coordinate identities, not a positive qualification record.
    candidates = [
        row.model_copy(update={"direct_status": "unresolved", "bounded_status": "passed"})
        for row in original.candidates
    ]
    mode = "bounded_same_pass_with_unquantified_response_error"
    assert selected_projection_width(candidates, "direct_results_with_sketch_diagnostics", mode) == (
        candidates[-1].sketch_dimension
    )
    assert selected_projection_width(candidates, "direct_results_with_sketch_diagnostics") is None
    assert all(row.status == row.direct_status == "unresolved" for row in candidates)
    candidates[-1] = candidates[-1].model_copy(update={"bounded_status": "unresolved"})
    assert selected_projection_width(candidates, "direct_results_with_sketch_diagnostics", mode) is None
    with pytest.raises(ValueError, match="requires direct-results projection mode"):
        selected_projection_width(candidates, "strict_calibrated", mode)
    with pytest.raises(ValidationError):
        selected_projection_width(
            candidates, "direct_results_with_sketch_diagnostics", cast(ResponseAcceptanceMode, "unregistered")
        )
    with pytest.raises(ValidationError):
        selected_projection_width(candidates, cast(ProjectionAcceptanceMode, "unregistered"), mode)


@pytest.fixture(scope="module")
def retained_width_plan() -> WidthSelectionPlan:
    controls_path = OPERATIONS / "initial_sampler_controls_v2.yaml"
    collection_root = OPERATIONS / "full_readout_initial_archive_v1"
    if not controls_path.is_file() or not (collection_root / "coordinates.i64le").is_file():
        pytest.skip("Requires retained original company pilot controls and maximal coordinate bytes")
    envelope = RequestPayload.model_validate_json(controls_path.read_bytes())
    controls = FrozenQualificationControls.model_validate(envelope.payload)
    collection = CollectionSpec.model_validate_json((collection_root / "collection.yaml").read_bytes())
    policy = _receipt(OPERATIONS / "coordinator_strict_policy_before_mixed_engine_20260923.yaml", None)
    assert policy.sha256 == controls.policy_source_sha256
    return WidthSelectionPlan(
        source_sha256=controls.state.source_sha256,
        policy=policy,
        maximal_projection=collection.projection,
        ordered_coordinates=_receipt(collection_root / "coordinates.i64le", None),
        candidate_widths=controls.candidate_widths,
        registrations=[WidthRegistration(controls=_receipt(controls_path, None), response_binding=None)],
        accepted_capture_source_sha256=[],
    )


def test_missing_executed_receipts_cannot_select_a_width(retained_width_plan: WidthSelectionPlan) -> None:
    result = select_projection_width(retained_width_plan, [])
    assert result.status == "unresolved"
    assert result.selected_width is None
    assert {candidate.status for candidate in result.candidates} == {"unresolved"}
    assert result.states[0].missing == ["bound_response_replay", "row_qualification"]
    assert result.missing[0] == "initial_and_later_states"
    assert result.production_admitted is False


def test_selected_native_bf16_rejects_retained_separate_pass_controls(
    retained_width_plan: WidthSelectionPlan, tmp_path: Path
) -> None:
    plan = retained_width_plan
    policy = load_yaml(plan.policy.path)
    policy["numerical"]["update_preservation"]["native_variation"] = "reported_for_selected_native_bf16"
    policy_path = tmp_path / "bf16_policy.yaml"
    save_yaml(policy_path, policy)
    policy_receipt = _receipt(policy_path, None)
    envelope = RequestPayload.model_validate_json(Path(plan.registrations[0].controls.path).read_bytes())
    controls = FrozenQualificationControls.model_validate(envelope.payload)
    assert controls.gradient_comparison == "separate_pass_v1"
    controls = controls.model_copy(update={"policy_source_sha256": policy_receipt.sha256})
    rebound = envelope.model_copy(
        update={"payload": controls.model_dump(mode="json"), "request_sha256": record_digest(controls)}
    )
    controls_path = tmp_path / "retained_controls.yaml"
    controls_path.write_text(rebound.model_dump_json())
    registration = plan.registrations[0].model_copy(update={"controls": _receipt(controls_path, None)})
    selected_bf16 = plan.model_copy(update={"policy": policy_receipt, "registrations": [registration]})
    with pytest.raises(ValueError, match="requires frozen same-pass gradient controls"):
        select_projection_width(selected_bf16, [])


def test_persisted_missing_evidence_replays_without_in_memory_archives(
    retained_width_plan: WidthSelectionPlan,
    tmp_path: Path,
) -> None:
    original = select_projection_width(retained_width_plan, [])
    path = tmp_path / "selection.json"
    path.write_text(original.model_dump_json())
    assert verify_projection_selection(path) == original
    assert verify_projection_selection(path).status == "unresolved"


def test_width_environment_binds_real_snapshot_and_preserves_legacy_omission(
    retained_width_plan: WidthSelectionPlan,
    tmp_path: Path,
) -> None:
    source = OPERATIONS / "initial_bindings_retained_v1/environment.yaml"
    if not source.is_file():
        pytest.skip("Requires the original pilot environment snapshot")
    local = tmp_path / source.name
    local.write_bytes(source.read_bytes())
    legacy = WidthEvidenceFiles(
        controls_sha256=retained_width_plan.registrations[0].controls.sha256,
        qualification=None,
        responses=None,
        collection_root=None,
        historical_replay=None,
    )
    assert "environment" not in legacy.model_dump(mode="json")
    assert "environment" not in load_width_evidence(retained_width_plan, [legacy])[0].model_dump(mode="json")
    bound = legacy.model_copy(update={"environment": _receipt(local, None)})
    loaded = load_width_evidence(retained_width_plan, [bound])
    selected = select_projection_width(retained_width_plan, loaded)
    assert selected.evidence_files[0].environment == bound.environment
    assert selected.status == "unresolved"
    local.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed"):
        load_width_evidence(retained_width_plan, [bound])


def test_persisted_pass_label_cannot_override_missing_execution_evidence(
    retained_width_plan: WidthSelectionPlan,
    tmp_path: Path,
) -> None:
    original = select_projection_width(retained_width_plan, [])
    changed = original.model_copy(
        update={"status": "passed", "selected_width": retained_width_plan.candidate_widths[0]}
    )
    path = tmp_path / "corrupted_status.json"
    path.write_text(changed.model_dump_json())
    with pytest.raises(ValueError, match="differs from replay"):
        verify_projection_selection(path)


def test_actual_coordinate_order_is_bound_before_selection(
    retained_width_plan: WidthSelectionPlan,
    tmp_path: Path,
) -> None:
    # Reorder actual retained bytes as an invalid transport input, not a new projector realization.
    raw = Path(retained_width_plan.ordered_coordinates.path).read_bytes()
    corrupt = tmp_path / "reordered.i64le"
    corrupt.write_bytes(raw[8:] + raw[:8])
    plan = retained_width_plan.model_copy(update={"ordered_coordinates": _receipt(corrupt, None)})
    with pytest.raises(ValueError, match="frozen maximal map"):
        select_projection_width(plan, [])


def test_duplicate_registration_cannot_supply_later_state_coverage(retained_width_plan: WidthSelectionPlan) -> None:
    plan = retained_width_plan.model_copy(update={"registrations": retained_width_plan.registrations * 2})
    with pytest.raises(ValueError, match="Duplicate or foreign"):
        select_projection_width(plan, [])


def test_confirmation_plan_cannot_attach_a_selection_to_unbound_original_controls(
    retained_width_plan: WidthSelectionPlan,
) -> None:
    original = select_projection_width(retained_width_plan, [])
    plan = retained_width_plan.model_copy(update={"prior_selection_sha256": record_digest(original)})
    with pytest.raises(ValueError, match="prior selection identity"):
        select_projection_width(plan, [])


def test_new_attempt_matches_the_retained_model_without_relabeling_the_original_state(
    retained_width_plan: WidthSelectionPlan,
) -> None:
    envelope = RequestPayload.model_validate_json(Path(retained_width_plan.registrations[0].controls.path).read_bytes())
    original = envelope.state
    confirmation = original.model_copy(update={"attempt_id": f"confirmation/{original.attempt_id}"})
    assert model_state_digest(confirmation) == model_state_digest(original)
    assert record_digest(confirmation) != record_digest(original)
    assert confirmation.attempt_id != original.attempt_id


def test_confirmation_requires_a_nonempty_subset_of_registered_model_states(
    retained_width_plan: WidthSelectionPlan,
) -> None:
    envelope = RequestPayload.model_validate_json(Path(retained_width_plan.registrations[0].controls.path).read_bytes())
    original = envelope.state
    # State-label set algebra only; these variants supply no claimed later-state numerical evidence.
    later_label = original.model_copy(update={"step": original.step + 1})
    foreign_label = original.model_copy(update={"run_id": f"foreign/{original.run_id}"})
    confirmation = original.model_copy(update={"attempt_id": f"confirmation/{original.attempt_id}"})
    assert confirmation_states_are_covered([original, later_label], [confirmation])
    assert not confirmation_states_are_covered([original, later_label], [])
    assert not confirmation_states_are_covered([original, later_label], [foreign_label])


@pytest.mark.parametrize(
    "field",
    ["run_id", "step", "phase", "checkpoint_sha256", "parameter_sha256", "configuration_sha256", "source_sha256"],
)
def test_confirmation_matching_rejects_every_changed_model_identity_field(
    retained_width_plan: WidthSelectionPlan,
    field: str,
) -> None:
    envelope = RequestPayload.model_validate_json(Path(retained_width_plan.registrations[0].controls.path).read_bytes())
    original = envelope.state
    # Invalid transport identities only, with no fabricated checkpoint or measured parameter data.
    replacements = {
        "run_id": f"foreign/{original.run_id}",
        "step": original.step + 1,
        "phase": "terminal",
        "checkpoint_sha256": retained_width_plan.policy.sha256,
        "parameter_sha256": retained_width_plan.policy.sha256,
        "configuration_sha256": retained_width_plan.policy.sha256,
        "source_sha256": retained_width_plan.policy.sha256,
    }
    changed = original.model_copy(update={field: replacements[field]})
    assert model_state_digest(changed) != model_state_digest(original)


def test_relabeling_initial_controls_as_later_leaves_initial_coverage_missing(
    retained_width_plan: WidthSelectionPlan,
    tmp_path: Path,
) -> None:
    # Change only transport state labels; no later-state numerical evidence is fabricated.
    envelope = RequestPayload.model_validate_json(Path(retained_width_plan.registrations[0].controls.path).read_bytes())
    controls = FrozenQualificationControls.model_validate(envelope.payload)
    later_state = controls.state.model_copy(update={"step": controls.state.step + 1})
    relabeled = controls.model_copy(update={"state": later_state})
    relabeled_envelope = envelope.model_copy(
        update={"state": later_state, "request_sha256": record_digest(relabeled), "payload": relabeled.model_dump()}
    )
    path = tmp_path / "relabeled_controls.json"
    path.write_text(relabeled_envelope.model_dump_json())
    plan = retained_width_plan.model_copy(
        update={"registrations": [WidthRegistration(controls=_receipt(path, None), response_binding=None)]}
    )
    result = select_projection_width(plan, [])
    assert "initial_pre_update_state" in result.missing
    assert result.status == "unresolved"
    assert result.selected_width is None


def test_renaming_retained_rows_does_not_make_confirmation_independent(retained_width_plan: WidthSelectionPlan) -> None:
    envelope = RequestPayload.model_validate_json(Path(retained_width_plan.registrations[0].controls.path).read_bytes())
    controls = FrozenQualificationControls.model_validate(envelope.payload)
    original = controls.training_rows[0]
    renamed = original.model_copy(update={"row_id": f"terminal_control/{original.row_id}"})
    draw = sampling_provenance(original)
    assert sampling_provenance(renamed) == draw
    assert overlapping_sampling_streams([draw], [sampling_provenance(renamed)]) == [record_digest(draw)]


def test_confirmation_checks_the_full_bank_not_only_selected_control_ids(
    retained_width_plan: WidthSelectionPlan,
) -> None:
    envelope = RequestPayload.model_validate_json(Path(retained_width_plan.registrations[0].controls.path).read_bytes())
    controls = FrozenQualificationControls.model_validate(envelope.payload)
    collection = CollectionSpec.model_validate_json(
        (OPERATIONS / "full_readout_initial_archive_v1/collection.yaml").read_bytes()
    )
    selected_ids = {row.row_id for row in controls.score_rows}
    reused = next(row for row in collection.rows if row.row_id not in selected_ids)
    selected_bank = [sampling_provenance(row) for row in collection.rows]
    assert overlapping_sampling_streams(selected_bank, [sampling_provenance(reused)]) == [
        record_digest(sampling_provenance(reused))
    ]


def test_raw_dot_norm_operands_override_a_false_saved_boolean(retained_archive_input: ArchiveInput) -> None:
    # Exact identity contraction of retained sketch coordinates, not a campaign gradient qualification.
    left, right = retained_archive_input.sketches
    dot = direct_dot(left, right)
    norm_product = float(left.double().norm() * right.double().norm())
    control = ProjectionControl(
        left_row_id=retained_archive_input.spec.rows[0].row_id,
        right_row_id=retained_archive_input.spec.rows[1].row_id,
        sketch_dimension=left.numel(),
        direct_dot=dot,
        sketch_dot=dot,
        operand_norm_product=norm_product,
        normalized_pair_error=0.0,
        passed=False,
    )
    result = evaluate_pair_control(control, 0.0)
    assert result.status == "passed"
    assert result.normalized_error == 0.0


def test_legacy_missing_native_parameter_norms_remain_unresolved() -> None:
    result = evaluate_native_parameters(None, {}, {})
    assert result.status == "unresolved"
    assert result.relative_l2 == {}


def test_retained_vector_norms_reject_an_inconsistent_saved_relative_error(
    retained_archive_input: ArchiveInput,
) -> None:
    # Arithmetic on actual retained sketch vectors; these are not claimed campaign parameter gradients.
    left, right = retained_archive_input.sketches
    norm = float(left.double().norm())
    error = float((left.double() - right.double()).norm())
    assert norm > 0 and error > 0
    with pytest.raises(ValueError, match="native/error norm operands"):
        evaluate_native_parameters({"retained_sketch": norm}, {"retained_sketch": error}, {"retained_sketch": 0.0})


def test_inconsistent_normalized_error_cannot_hide_retained_dot_difference(
    retained_archive_input: ArchiveInput,
) -> None:
    left, right = retained_archive_input.sketches
    direct = direct_dot(left, right)
    prefix = direct_dot(left[:1], right[:1]) * left.numel()
    assert torch.isfinite(left).all() and direct != prefix
    control = ProjectionControl(
        left_row_id=retained_archive_input.spec.rows[0].row_id,
        right_row_id=retained_archive_input.spec.rows[1].row_id,
        sketch_dimension=1,
        direct_dot=direct,
        sketch_dot=prefix,
        operand_norm_product=float(left.double().norm() * right.double().norm()),
        normalized_pair_error=0.0,
        passed=True,
    )
    with pytest.raises(ValueError, match="dot/norm operands"):
        evaluate_pair_control(control, 0.0)
