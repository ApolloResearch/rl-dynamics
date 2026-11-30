"""Admission boundaries on retained operands; no successful campaign evidence is synthesized."""

import json

import pytest

from rl_diversity_toy_companies.rl.company_sweep_admission import (
    _verify_parameter_comparison,
    canonical_response_order,
    selected_projection_identity,
)
from rl_diversity_toy_companies.rl.company_sweep_config import required_gpu_checks
from rl_diversity_toy_companies.rl.company_sweep_numerics import (
    account_responses,
    prepare_training_forces,
)
from rl_diversity_toy_companies.rl.company_sweep_selection import (
    WidthSelectionPlan,
    select_projection_width,
)
from rl_diversity_toy_companies.rl.company_sweep_update_qualification import (
    compare_parameters,
)
from rl_diversity_toy_companies.tests.test_company_sweep_archive import (
    ArchiveInput,
    retained_archive_input,  # noqa: F401
)
from rl_diversity_toy_companies.tests.test_company_sweep_numerics import (
    RetainedRows,
    retained_rows,  # noqa: F401
)
from rl_diversity_toy_companies.tests.test_company_sweep_selection import (
    retained_width_plan,  # noqa: F401
)


def test_response_replay_preserves_scalars_across_sorted_dictionary_serialization(retained_rows: RetainedRows) -> None:
    plan = prepare_training_forces(retained_rows.train)[0]
    rows = {row.row_id: row for row in retained_rows.train}
    operands = []
    for row_id in plan.row_ids:
        logprobs = rows[row_id].sampled_logprobs
        assert logprobs is not None
        operands.append(sum(logprobs))
    # Actual sampler scores exercise serialization/algebra only; these are not claimed to be measured gradient dots.
    dots = {"retained_z/pooled": operands, "retained_a/pooled": operands}
    original = account_responses(plan, dots, learning_rate=1.0)
    transported = account_responses(plan, json.loads(json.dumps(dots, sort_keys=True)), learning_rate=1.0)
    assert original != transported
    assert canonical_response_order([original]) == canonical_response_order([transported])


def test_unresolved_retained_calibration_cannot_supply_a_production_map(
    retained_width_plan: WidthSelectionPlan,
) -> None:
    original = select_projection_width(retained_width_plan, [])
    with pytest.raises(ValueError, match="unique passing width"):
        selected_projection_identity(original)
    corrupted = original.model_copy(
        update={"status": "passed", "selected_width": retained_width_plan.candidate_widths[0]}
    )
    with pytest.raises(ValueError, match="unique passing width"):
        selected_projection_identity(corrupted)


def test_bounded_gate_labels_do_not_claim_exhaustive_response_accuracy() -> None:
    strict = required_gpu_checks("exhaustive_native")
    bounded = required_gpu_checks("bounded_same_pass_with_unquantified_response_error")
    assert strict - bounded == {"exact_component_responses"}
    assert bounded - strict == {"direct_component_accounting"}


def test_receipt_cannot_self_authorize_bounded_mode(retained_width_plan: WidthSelectionPlan) -> None:
    original = select_projection_width(retained_width_plan, [])
    corrupted = original.model_copy(
        update={
            "status": "passed",
            "selected_width": original.candidates[-1].sketch_dimension,
            "response_acceptance_mode": "bounded_same_pass_with_unquantified_response_error",
            "component_native_error_status": "unquantified",
        }
    )
    with pytest.raises(ValueError, match="acceptance modes differ from their bound policy"):
        selected_projection_identity(corrupted)


def test_native_comparison_arithmetic_on_actual_retained_coordinates(retained_archive_input: ArchiveInput) -> None:
    left, right = retained_archive_input.sketches
    # This checks the comparison primitive; archived sketches are not presented as applied parameter updates.
    equal = compare_parameters([left], [left])
    _verify_parameter_comparison(equal)
    assert equal.is_bitwise_equal
    different = compare_parameters([left], [right])
    _verify_parameter_comparison(different)
    assert not different.is_bitwise_equal
    with pytest.raises(ValueError, match="Bitwise equality contradicts"):
        _verify_parameter_comparison(different.model_copy(update={"is_bitwise_equal": True}))
    with pytest.raises(ValueError, match="Invalid parameter-difference"):
        _verify_parameter_comparison(different.model_copy(update={"difference_l2": -different.difference_l2}))
