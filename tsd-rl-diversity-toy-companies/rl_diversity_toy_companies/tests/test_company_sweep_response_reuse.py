"""Real retained coefficients and vector operands test arithmetic, without claiming new row gradients."""

import json
from functools import partial
from math import fsum
from pathlib import Path

import pytest
import torch
from pydantic import BaseModel, ConfigDict

from rl_diversity_toy_companies.rl.company_sweep_contracts import CollectionSpec
from rl_diversity_toy_companies.rl.company_sweep_numerics import (
    direct_dot,
    prepare_training_forces,
)
from rl_diversity_toy_companies.rl.company_sweep_response_qualification import (
    CapturedReceiver,
    ResponseCaptureLimits,
    ResponseForceSubset,
    SourceSubsetAccumulator,
    WeightedResponseRows,
    group_response_force_objectives,
    response_capture_budget,
)
from rl_diversity_toy_companies.tests.test_company_sweep_rounding import (
    SCALARS,
    RetainedOperands,
    retained,  # noqa: F401
)


class RetainedSubset(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    subset: ResponseForceSubset
    dimension: int


@pytest.fixture(scope="module")
def retained_subset() -> RetainedSubset:
    path = Path("tmp/company_sweep_operations/gpu_owner_retained_train_collection_v1.yaml")
    if not path.is_file():
        pytest.skip("Requires the original retained training row metadata")
    spec = CollectionSpec.model_validate(json.loads(path.read_bytes()))
    plan = prepare_training_forces(spec.rows)[0]
    rows = [row for row in spec.rows if row.row_id in plan.row_ids[:2]]
    objectives = {
        f"{channel.event}/{channel.component}": WeightedResponseRows(rows=rows, weights=channel.weights[:2])
        for channel in plan.channels
    }
    return RetainedSubset(subset=group_response_force_objectives(objectives)[0], dimension=spec.basis.dimension)


def test_shared_subset_preserves_original_accumulations_and_weighted_dots(
    retained_subset: RetainedSubset, retained: RetainedOperands
) -> None:
    receiver = CapturedReceiver(
        native=[retained.readout],
        reconstructed=retained.update,
        reconstructed_scale=1
        / json.loads(SCALARS.read_text())["payload"]["data"]["receiver_plans"][0]["legacy_to_probability"],
        capture_ids=[],
        reconstruction=[],
    )
    captured = SourceSubsetAccumulator.create(
        retained_subset.subset, {"first": receiver, "shared": receiver}, retained.update.numel()
    )
    # These saved vectors are arithmetic operands, not asserted gradients of the separate company rows.
    rows = list(reversed(retained_subset.subset.rows))
    operands = [retained.update, retained.readout]
    for row, operand in zip(rows, operands, strict=True):
        captured.consume(row, operand)
    assert captured.reconstructed_dots["first"] is captured.reconstructed_dots["shared"]
    assert captured.callback_order == [row.row_id for row in rows]
    for key, objective in retained_subset.subset.objectives.items():
        weights = dict(zip([row.row_id for row in objective.rows], objective.weights, strict=True))
        reference = torch.zeros_like(retained.update)
        expected_native, expected_reconstructed = [], []
        for row, operand in zip(rows, operands, strict=True):
            weight = weights[row.row_id]
            reference.add_(operand, alpha=weight)
            expected_native.append(weight * direct_dot(retained.readout, operand))
            expected_reconstructed.append(weight * receiver.reconstructed_scale * direct_dot(retained.update, operand))
        assert torch.equal(captured.aggregates[key], reference)
        dots = captured.contractions(key)
        assert dots["first"].native_reconstructed == fsum(expected_native)
        assert dots["first"].reconstructed == fsum(expected_reconstructed)
        assert dots["first"] == dots["shared"]


def test_distinct_original_row_order_cannot_share_reconstruction(retained_subset: RetainedSubset) -> None:
    objective = next(iter(retained_subset.subset.objectives.values()))
    reversed_objective = objective.model_copy(
        update={"rows": list(reversed(objective.rows)), "weights": list(reversed(objective.weights))}
    )
    groups = group_response_force_objectives({"original": objective, "reversed": reversed_objective})
    assert len(groups) == 2
    assert groups[0].rows == objective.rows
    assert groups[1].rows == reversed_objective.rows


def test_shared_subset_rejects_incomplete_and_duplicate_callbacks(
    retained_subset: RetainedSubset, retained: RetainedOperands
) -> None:
    captured = SourceSubsetAccumulator.create(retained_subset.subset, {}, retained.update.numel())
    row = retained_subset.subset.rows[0]
    captured.consume(row, retained.update)
    with pytest.raises(ValueError, match="missing original callback rows"):
        captured.contractions(next(iter(retained_subset.subset.objectives)))
    with pytest.raises(ValueError, match="repeated or changed"):
        captured.consume(row, retained.update)


def test_shared_subset_budget_reserves_every_simultaneous_aggregate(retained_subset: RetainedSubset) -> None:
    subset = retained_subset.subset
    limits = ResponseCaptureLimits(
        maximum_native_calls=2 * (1 + len(subset.objectives)),
        maximum_rows_per_objective=len(subset.rows),
        coordinate_buffer_reservation_bytes=64 * retained_subset.dimension * 4,
    )
    budget = partial(
        response_capture_budget,
        receiver_objective_ids=[subset.rows[0].row_id],
        force_objective_ids=list(subset.objectives),
        receiver_companies=[subset.rows[0].company],
        dimension=retained_subset.dimension,
        maximum_force_subset_rows=len(subset.rows),
    )
    single = budget(maximum_force_subset_objectives=1, limits=limits)
    shared = budget(maximum_force_subset_objectives=len(subset.objectives), limits=limits)
    assert shared.native_calls == single.native_calls
    assert (
        shared.coordinate_payload_bound_bytes - single.coordinate_payload_bound_bytes
        == (len(subset.objectives) - 1) * retained_subset.dimension * 4
    )
    with pytest.raises(ValueError, match="coordinate-buffer reservation"):
        budget(
            maximum_force_subset_objectives=len(subset.objectives),
            limits=limits.model_copy(
                update={"coordinate_buffer_reservation_bytes": shared.coordinate_payload_bound_bytes - 1}
            ),
        )
