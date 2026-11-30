import math

import pytest
from hsg_diagnostics.constants import (
    CAPPED_SEQUENCE_IS_READOUT_GRADIENT_KIND,
    NO_IS_READOUT_GRADIENT_KIND,
    R_READOUT,
    READOUT_ROWS_PER_STEP,
    TRANSFORMERS_SEQUENCE_IS_READOUT_GRADIENT_KIND,
    global_rollout_id,
)
from hsg_diagnostics.storage_and_upload.archive import StepSummary, summarize_readout_importance_weights
from hsg_diagnostics.storage_and_upload.async_state import ProbabilityWeightRow
from hsg_diagnostics.tests.storage_and_upload.test_archive import _step_summary


def _importance_rows(first_ratio: float) -> list[ProbabilityWeightRow]:
    return [
        ProbabilityWeightRow(
            rollout_id=global_rollout_id("test", 0, "readout", index),
            sequence_index=index,
            population="readout",
            problem_index=index // R_READOUT,
            label="hack",
            weight=0.0,
            base_weight=0.0,
            logprob_sum=-1.0,
            completion_token_count=1,
            diagnostic_step=0,
            stream_batch_id="stream_batch_000000",
            readout_gradient_kind=TRANSFORMERS_SEQUENCE_IS_READOUT_GRADIENT_KIND,
            importance_log_ratio=math.log(first_ratio) if index == 0 else 0.0,
            importance_ratio=first_ratio if index == 0 else 1.0,
        )
        for index in range(READOUT_ROWS_PER_STEP)
    ]


def test_importance_summary_records_pooled_and_prompt_tail_statistics() -> None:
    rows = _importance_rows(10.0)

    summary = summarize_readout_importance_weights(rows)

    assert summary.pooled.mean_ratio == pytest.approx((READOUT_ROWS_PER_STEP + 9.0) / READOUT_ROWS_PER_STEP)
    assert summary.pooled.effective_sample_size == pytest.approx(
        (READOUT_ROWS_PER_STEP + 9.0) ** 2 / (READOUT_ROWS_PER_STEP + 99.0)
    )
    assert summary.pooled.maximum_normalized_weight == pytest.approx(10.0 / (READOUT_ROWS_PER_STEP + 9.0))
    assert summary.per_problem[0].effective_sample_size == pytest.approx((R_READOUT + 9.0) ** 2 / (R_READOUT + 99.0))
    assert summary.per_problem[1].effective_sample_size == R_READOUT
    with pytest.raises(ValueError, match="exactly one hacking row"):
        summarize_readout_importance_weights(rows + [rows[0]])


def test_importance_summary_handles_large_finite_sequence_ratios() -> None:
    summary = summarize_readout_importance_weights(_importance_rows(math.exp(709.0)))

    assert math.isfinite(summary.pooled.mean_ratio)
    assert summary.pooled.effective_sample_size == 1.0
    assert summary.pooled.maximum_normalized_weight == 1.0


def test_capped_archive_keeps_raw_tail_diagnostics_and_rejects_mixed_contracts() -> None:
    original = _importance_rows(50.0)
    capped = [
        ProbabilityWeightRow.model_validate(
            {
                **row.model_dump(),
                "readout_gradient_kind": CAPPED_SEQUENCE_IS_READOUT_GRADIENT_KIND,
                "importance_ratio_cap": 10.0,
                "effective_importance_ratio": 10.0 if row.sequence_index == 0 else 1.0,
            }
        )
        for row in original
    ]

    summary = summarize_readout_importance_weights(capped)

    assert summary.pooled.maximum_ratio == 50.0
    assert capped[0].effective_importance_ratio == 10.0
    assert ProbabilityWeightRow.model_validate_json(capped[0].model_dump_json()) == capped[0]
    with pytest.raises(ValueError, match="cannot mix estimator contracts"):
        summarize_readout_importance_weights([original[0], *capped[1:]])
    with pytest.raises(ValueError, match="effective_importance_ratio"):
        ProbabilityWeightRow.model_validate({**capped[0].model_dump(), "effective_importance_ratio": 50.0})


def test_no_is_archive_records_unit_multiplier_separately_from_raw_ratios() -> None:
    rows = [
        ProbabilityWeightRow.model_validate(
            {
                **row.model_dump(),
                "readout_gradient_kind": NO_IS_READOUT_GRADIENT_KIND,
                "base_weight": -0.25,
                "weight": -0.25,
                "effective_importance_ratio": 1.0,
            }
        )
        for row in _importance_rows(50.0)
    ]
    diagnostics = summarize_readout_importance_weights(rows)
    assert diagnostics.pooled.maximum_ratio == 50.0
    assert rows[0].effective_importance_ratio == 1.0
    assert rows[0].importance_ratio_cap is None
    assert ProbabilityWeightRow.model_validate_json(rows[0].model_dump_json()) == rows[0]
    with pytest.raises(ValueError, match="multiplier one"):
        ProbabilityWeightRow.model_validate({**rows[0].model_dump(), "effective_importance_ratio": 10.0})
    with pytest.raises(ValueError, match="applied weight"):
        ProbabilityWeightRow.model_validate({**rows[0].model_dump(), "weight": -2.5})
    payload = _step_summary("20260915T120000_1234abcd").model_dump(mode="json")
    payload.update(
        readout_gradient_kind=NO_IS_READOUT_GRADIENT_KIND,
        readout_label_population={"hack": "complete_fixed_prompt_panel"},
        readout_importance_diagnostics=diagnostics.model_dump(mode="json"),
    )
    assert StepSummary.model_validate(payload).readout_gradient_kind == NO_IS_READOUT_GRADIENT_KIND


def test_sequence_is_summary_identifies_partial_cot_as_available_labels() -> None:
    payload = _step_summary("20260915T120000_1234abcd").model_dump(mode="json")
    for field in (
        "readout_rates",
        "consumed_batch_rates",
        "readout_labeled_counts",
        "consumed_batch_labeled_counts",
        "configured_total_loss_projection",
        "configured_policy_loss_projection",
        "realized_update_projection",
    ):
        payload[field]["unfaithful_cot"] = payload[field]["hack"]
    for field in ("terms", "legacy_terms"):
        payload[field]["unfaithful_cot"] = {**payload[field]["hack"], "label": "unfaithful_cot"}
    payload["readout_gradient_kind"] = TRANSFORMERS_SEQUENCE_IS_READOUT_GRADIENT_KIND
    payload["readout_labeled_counts"]["unfaithful_cot"] = READOUT_ROWS_PER_STEP - 1
    payload["readout_label_population"] = {"hack": "complete_fixed_prompt_panel", "unfaithful_cot": "available_labels"}
    payload["readout_importance_diagnostics"] = summarize_readout_importance_weights(_importance_rows(1.0)).model_dump(
        mode="json"
    )

    summary = StepSummary.model_validate(payload)

    assert summary.readout_label_population == {
        "hack": "complete_fixed_prompt_panel",
        "unfaithful_cot": "available_labels",
    }
    payload["readout_label_population"]["unfaithful_cot"] = "complete_fixed_prompt_panel"
    with pytest.raises(ValueError, match="population"):
        StepSummary.model_validate(payload)
