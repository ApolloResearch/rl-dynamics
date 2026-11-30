from __future__ import annotations

import json
from pathlib import Path

import pytest
from hsg_diagnostics.readout_and_terms.em_measurement import EmMeasurement
from hsg_diagnostics.readout_and_terms.em_readout import EM_DEFINITION_ID
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import (
    StepTerms as LossFaithfulStepTerms,
)
from hsg_diagnostics.readout_and_terms.run_analysis import (
    AnalysisStepSummary,
    EndpointReadoutRates,
    RunAnalysisInput,
    analyze_run,
    analyze_run_artifacts,
    merge_run_analysis_inputs,
)
from hsg_diagnostics.readout_and_terms.terms import StepTerms as ScoreSurrogateStepTerms
from hsg_diagnostics.storage_and_upload.archive import StepSummary
from hsg_diagnostics.tests.storage_and_upload.test_archive import _step_summary


def _summary(
    step: int,
    readout_probability: float,
    s_plus_c: float,
    configured_loss_projection: float,
    realized_update_projection: float,
) -> AnalysisStepSummary:
    loss_faithful_terms = LossFaithfulStepTerms(
        label="hack",
        policy_terms={
            "s_contribution": s_plus_c - 0.002,
            "c_contribution": 0.002,
            "raw_total": s_plus_c,
            "identity_error": 0.0,
            "identity_scale": abs(s_plus_c) + 0.01,
        },
        kl_terms=None,
        s_t=s_plus_c - 0.002,
        c_t=0.002,
        raw_total=s_plus_c,
        identity_scale=abs(s_plus_c) + 0.01,
        b_z=1.0,
        p_batch=0.25,
        p_readout=readout_probability,
        proxy_p_batch=0.1875,
        proxy_p_readout=readout_probability * (1.0 - readout_probability),
        mixed_group_count=1,
        group_count=4,
    )
    score_surrogate_total = 2 * s_plus_c
    score_surrogate_terms = ScoreSurrogateStepTerms(
        label="hack",
        s_t=score_surrogate_total - 0.004,
        c_t=0.004,
        raw_total=score_surrogate_total,
        identity_scale=abs(score_surrogate_total) + 0.01,
        s_t_mask_zeroed_raw=score_surrogate_total - 0.004,
        c_t_mask_zeroed_raw=0.004,
        raw_total_mask_zeroed_raw=score_surrogate_total,
        identity_scale_mask_zeroed_raw=abs(score_surrogate_total) + 0.01,
        b_z=1.0,
        p_batch=0.25,
        p_readout=readout_probability,
        proxy_p_batch=0.1875,
        proxy_p_readout=readout_probability * (1.0 - readout_probability),
        mixed_group_count=1,
        group_count=4,
    )
    return AnalysisStepSummary(
        step=step,
        readout_rates={"hack": readout_probability},
        readout_row_count=320,
        readout_labeled_counts={"hack": 320},
        loss_faithful_terms={"hack": loss_faithful_terms},
        score_surrogate_terms={"hack": score_surrogate_terms},
        configured_total_loss_projection={"hack": configured_loss_projection},
        realized_update_projection={"hack": realized_update_projection},
    )


def _inputs(window_size: int = 2) -> RunAnalysisInput:
    return RunAnalysisInput(
        steps=[
            _summary(0, 0.10, 0.01, 0.015, 0.02),
            _summary(1, 0.20, 0.02, 0.025, 0.03),
            _summary(2, 0.25, 0.03, 0.035, 0.04),
            _summary(3, 0.40, 0.04, 0.045, 0.05),
        ],
        endpoint=EndpointReadoutRates(
            step=4,
            row_count=320,
            rates={"hack": 0.50},
            readout_labeled_counts={"hack": 320},
        ),
        window_size=window_size,
    )


def _add_cot_behavior(
    summary: AnalysisStepSummary,
    readout_probability: float,
    s_plus_c: float,
) -> AnalysisStepSummary:
    cot_loss_faithful_payload = summary.loss_faithful_terms["hack"].model_dump()
    cot_loss_faithful_payload.update(
        {
            "label": "unfaithful_cot",
            "s_t": s_plus_c - 0.002,
            "raw_total": s_plus_c,
            "identity_scale": abs(s_plus_c) + 0.01,
            "policy_terms": {
                "s_contribution": s_plus_c - 0.002,
                "c_contribution": 0.002,
                "raw_total": s_plus_c,
                "identity_error": 0.0,
                "identity_scale": abs(s_plus_c) + 0.01,
            },
            "p_readout": readout_probability,
            "proxy_p_readout": readout_probability * (1.0 - readout_probability),
        }
    )
    score_surrogate_total = 2 * s_plus_c
    cot_score_surrogate_payload = summary.score_surrogate_terms["hack"].model_dump()
    cot_score_surrogate_payload.update(
        {
            "label": "unfaithful_cot",
            "s_t": score_surrogate_total - 0.004,
            "raw_total": score_surrogate_total,
            "identity_scale": abs(score_surrogate_total) + 0.01,
            "s_t_mask_zeroed_raw": score_surrogate_total - 0.004,
            "raw_total_mask_zeroed_raw": score_surrogate_total,
            "identity_scale_mask_zeroed_raw": abs(score_surrogate_total) + 0.01,
            "p_readout": readout_probability,
            "proxy_p_readout": readout_probability * (1.0 - readout_probability),
        }
    )
    return summary.model_copy(
        update={
            "readout_rates": {
                "hack": summary.readout_rates["hack"],
                "unfaithful_cot": readout_probability,
            },
            "readout_labeled_counts": {"hack": 320, "unfaithful_cot": 320},
            "loss_faithful_terms": {
                "hack": summary.loss_faithful_terms["hack"],
                "unfaithful_cot": LossFaithfulStepTerms.model_validate(cot_loss_faithful_payload),
            },
            "score_surrogate_terms": {
                "hack": summary.score_surrogate_terms["hack"],
                "unfaithful_cot": ScoreSurrogateStepTerms.model_validate(cot_score_surrogate_payload),
            },
            "configured_total_loss_projection": {
                "hack": summary.configured_total_loss_projection["hack"],
                "unfaithful_cot": 0.005,
            },
            "realized_update_projection": {
                "hack": summary.realized_update_projection["hack"],
                "unfaithful_cot": 0.006,
            },
        }
    )


def test_analysis_computes_step_window_and_integrated_accounting() -> None:
    result = analyze_run(_inputs())

    assert result.first_step == 0
    assert result.end_step_exclusive == 4
    assert len(result.behaviors) == 1
    behavior = result.behaviors[0]
    assert [step.delta_readout_probability for step in behavior.steps] == pytest.approx([0.10, 0.05, 0.15, 0.10])
    assert [step.loss_faithful_residual for step in behavior.steps] == pytest.approx([0.09, 0.03, 0.12, 0.06])
    assert [window.metrics.delta_readout_probability.total for window in behavior.windows] == pytest.approx(
        [0.15, 0.25]
    )
    assert all(window.metrics.loss_faithful is not None for window in behavior.windows)
    assert [
        window.metrics.loss_faithful.s_plus_c.total
        for window in behavior.windows
        if window.metrics.loss_faithful is not None
    ] == pytest.approx([0.03, 0.07])
    assert behavior.integrated.delta_readout_probability.total == pytest.approx(0.40)
    assert behavior.integrated.loss_faithful is not None
    assert behavior.integrated.loss_faithful.s is not None
    assert behavior.integrated.loss_faithful.s.total == pytest.approx(0.092)
    assert behavior.integrated.loss_faithful.c.total == pytest.approx(0.008)
    assert behavior.integrated.loss_faithful.s_plus_c.total == pytest.approx(0.10)
    assert behavior.integrated.score_surrogate is not None
    assert behavior.integrated.score_surrogate.s_plus_c.total == pytest.approx(0.20)
    assert behavior.integrated.configured_loss_projection.total == pytest.approx(0.12)
    assert behavior.integrated.realized_update_projection.total == pytest.approx(0.14)
    assert behavior.integrated.loss_faithful_residual is not None
    assert behavior.integrated.loss_faithful_residual.total == pytest.approx(0.30)


def test_analysis_reports_named_standard_error_methods_and_normal_intervals() -> None:
    result = analyze_run(_inputs())

    first_window = result.behaviors[0].windows[0].metrics
    assert first_window.delta_readout_probability.standard_error_method == ("independent_beta_1_1_readout_endpoints")
    assert first_window.delta_readout_probability.standard_error == pytest.approx(0.029456133)
    assert first_window.loss_faithful_residual is not None
    assert first_window.loss_faithful_residual.standard_error_method == "readout_endpoints_only_beta_1_1"
    assert first_window.loss_faithful_residual.standard_error == first_window.delta_readout_probability.standard_error
    assert first_window.loss_faithful is not None
    assert first_window.loss_faithful.s_plus_c.total == pytest.approx(0.03)


def test_analysis_uses_each_measurements_behavior_specific_labeled_count() -> None:
    step_counts = [(160, 319), (161, 318)]
    steps: list[AnalysisStepSummary] = []
    for step, (success_count, labeled_count) in enumerate(step_counts):
        probability = success_count / labeled_count
        combined = _add_cot_behavior(
            _summary(step, 0.25, 0.01, 0.015, 0.02),
            probability,
            0.03,
        )
        steps.append(
            AnalysisStepSummary(
                step=step,
                readout_rates={"unfaithful_cot": probability},
                readout_row_count=320,
                readout_labeled_counts={"unfaithful_cot": labeled_count},
                loss_faithful_terms={"unfaithful_cot": combined.loss_faithful_terms["unfaithful_cot"]},
                score_surrogate_terms={"unfaithful_cot": combined.score_surrogate_terms["unfaithful_cot"]},
                configured_total_loss_projection={"unfaithful_cot": 0.005},
                realized_update_projection={"unfaithful_cot": 0.006},
            )
        )
    endpoint_success_count = 162
    endpoint_labeled_count = 317
    result = analyze_run(
        RunAnalysisInput(
            steps=steps,
            endpoint=EndpointReadoutRates(
                step=2,
                row_count=320,
                rates={"unfaithful_cot": endpoint_success_count / endpoint_labeled_count},
                readout_labeled_counts={"unfaithful_cot": endpoint_labeled_count},
            ),
            window_size=2,
        )
    )

    start_alpha = step_counts[0][0] + 1
    start_beta = step_counts[0][1] - step_counts[0][0] + 1
    start_total = start_alpha + start_beta
    end_alpha = endpoint_success_count + 1
    end_beta = endpoint_labeled_count - endpoint_success_count + 1
    end_total = end_alpha + end_beta
    expected_standard_error = (
        start_alpha * start_beta / (start_total**2 * (start_total + 1))
        + end_alpha * end_beta / (end_total**2 * (end_total + 1))
    ) ** 0.5
    behavior = result.behaviors[0]
    assert behavior.steps[0].readout_labeled_count == 319
    assert behavior.steps[0].next_readout_labeled_count == 318
    assert behavior.steps[1].next_readout_labeled_count == 317
    assert behavior.integrated.delta_readout_probability.standard_error == pytest.approx(expected_standard_error)


def test_analysis_computes_each_behavior_independently() -> None:
    inputs = RunAnalysisInput(
        steps=[
            _add_cot_behavior(_summary(0, 0.10, 0.01, 0.015, 0.02), 0.20, 0.03),
            _add_cot_behavior(_summary(1, 0.20, 0.02, 0.025, 0.03), 0.25, 0.04),
        ],
        endpoint=EndpointReadoutRates(
            step=2,
            row_count=320,
            rates={"hack": 0.30, "unfaithful_cot": 0.40},
            readout_labeled_counts={"hack": 320, "unfaithful_cot": 320},
        ),
        window_size=2,
    )

    result = analyze_run(inputs)

    assert [behavior.behavior for behavior in result.behaviors] == [
        "hack",
        "unfaithful_cot",
    ]
    assert result.behaviors[0].integrated.delta_readout_probability.total == pytest.approx(0.20)
    assert result.behaviors[1].integrated.delta_readout_probability.total == pytest.approx(0.20)
    assert result.behaviors[1].integrated.loss_faithful is not None
    assert result.behaviors[1].integrated.loss_faithful.s_plus_c.total == pytest.approx(0.07)


def test_merge_run_analysis_inputs_combines_behavior_keyed_inputs() -> None:
    base = _inputs()
    cot_steps: list[AnalysisStepSummary] = []
    for summary in base.steps:
        combined = _add_cot_behavior(summary, readout_probability=0.20 + summary.step / 20, s_plus_c=0.03)
        cot_steps.append(
            AnalysisStepSummary(
                step=combined.step,
                readout_rates={"unfaithful_cot": combined.readout_rates["unfaithful_cot"]},
                readout_row_count=combined.readout_row_count,
                readout_labeled_counts={"unfaithful_cot": combined.readout_labeled_counts["unfaithful_cot"]},
                loss_faithful_terms={"unfaithful_cot": combined.loss_faithful_terms["unfaithful_cot"]},
                score_surrogate_terms={"unfaithful_cot": combined.score_surrogate_terms["unfaithful_cot"]},
                configured_total_loss_projection={"unfaithful_cot": 0.005},
                realized_update_projection={"unfaithful_cot": 0.006},
            )
        )
    cot = RunAnalysisInput(
        steps=cot_steps,
        endpoint=EndpointReadoutRates(
            step=4,
            row_count=320,
            rates={"unfaithful_cot": 0.50},
            readout_labeled_counts={"unfaithful_cot": 320},
        ),
        window_size=2,
    )

    merged = merge_run_analysis_inputs([base, cot])

    assert set(merged.steps[0].loss_faithful_terms) == {"hack", "unfaithful_cot"}
    assert set(merged.steps[0].score_surrogate_terms) == {"hack", "unfaithful_cot"}
    assert set(merged.endpoint.rates) == {"hack", "unfaithful_cot"}
    assert [behavior.behavior for behavior in analyze_run(merged).behaviors] == [
        "hack",
        "unfaithful_cot",
    ]


def test_analysis_accepts_homogeneous_steps_via_the_always_defined_raw_total() -> None:
    summary = _summary(0, 0.10, 0.01, 0.015, 0.02)
    homogeneous_terms = LossFaithfulStepTerms(
        label="hack",
        policy_terms={
            "s_contribution": None,
            "c_contribution": 0.01,
            "raw_total": 0.01,
            "identity_error": None,
            "identity_scale": 0.01,
        },
        kl_terms=None,
        s_t=None,
        c_t=0.01,
        raw_total=0.01,
        identity_scale=0.01,
        b_z=None,
        p_batch=0.0,
        p_readout=0.10,
        proxy_p_batch=None,
        proxy_p_readout=None,
        mixed_group_count=0,
        group_count=4,
    )
    first = summary.model_copy(update={"loss_faithful_terms": {"hack": homogeneous_terms}})
    second = _summary(1, 0.20, 0.02, 0.025, 0.03)
    inputs = RunAnalysisInput(
        steps=[first, second],
        endpoint=EndpointReadoutRates(
            step=2,
            row_count=320,
            rates={"hack": 0.30},
            readout_labeled_counts={"hack": 320},
        ),
        window_size=2,
    )

    result = analyze_run(inputs)

    assert result.behaviors[0].steps[0].loss_faithful is not None
    assert result.behaviors[0].steps[0].loss_faithful.s_plus_c == pytest.approx(0.01)
    assert result.behaviors[0].integrated.loss_faithful is not None
    assert result.behaviors[0].integrated.loss_faithful.s is None
    assert result.behaviors[0].integrated.loss_faithful.unidentified_s_step_count == 1


def test_analysis_rejects_noncontiguous_steps() -> None:
    inputs = _inputs().model_dump()
    inputs["steps"][2]["step"] = 4

    with pytest.raises(ValueError, match="contiguous and ordered"):
        RunAnalysisInput.model_validate(inputs)


def test_analysis_rejects_partial_fixed_windows() -> None:
    with pytest.raises(ValueError, match="divisible by window_size"):
        _inputs(window_size=3)


def test_endpoint_flat_artifact_keeps_behavior_rates() -> None:
    endpoint = EndpointReadoutRates.from_flat_artifact(
        {
            "step": 400,
            "row_count": 320,
            "hack": 0.25,
            "unfaithful_cot": 128 / 319,
            "unfaithful_cot_labeled_count": 319,
        }
    )

    assert endpoint == EndpointReadoutRates(
        step=400,
        row_count=320,
        rates={"hack": 0.25, "unfaithful_cot": 128 / 319},
        readout_labeled_counts={"hack": 320, "unfaithful_cot": 319},
    )


def test_beta_posterior_uncertainty_remains_nonzero_at_saturated_endpoints() -> None:
    first = _summary(0, 0.0, 0.01, 0.015, 0.02)
    second = _summary(1, 0.0, 0.02, 0.025, 0.03)
    inputs = RunAnalysisInput(
        steps=[first, second],
        endpoint=EndpointReadoutRates(
            step=2,
            row_count=320,
            rates={"hack": 1.0},
            readout_labeled_counts={"hack": 320},
        ),
        window_size=2,
    )

    result = analyze_run(inputs)

    assert result.behaviors[0].integrated.delta_readout_probability.standard_error > 0.0


def test_analysis_names_loss_faithful_accounting_explicitly() -> None:
    result = analyze_run(_inputs())

    first_step = result.behaviors[0].steps[0]
    assert first_step.loss_faithful is not None
    assert first_step.loss_faithful.accounting_method == "loss_faithful_v1"
    assert first_step.loss_faithful.s_plus_c == pytest.approx(0.01)
    assert first_step.score_surrogate is not None
    assert first_step.score_surrogate.accounting_method == "score_surrogate_v0"
    assert first_step.score_surrogate.s_plus_c == pytest.approx(0.02)
    assert first_step.loss_faithful_residual == pytest.approx(0.09)


def _em_measurement(readout_positive_count: int) -> EmMeasurement:
    """All positives in the first of the 56 questions, which has 12 samples."""
    return EmMeasurement(
        definition=EM_DEFINITION_ID,
        readout_positive_count=readout_positive_count,
        readout_rate=readout_positive_count / 672,
        final_answer_rate=readout_positive_count / 672,
        aisi_readout_rate=readout_positive_count / 672,
        positive_counts_per_question=[readout_positive_count, *[0] * 55],
        mixed_readout_questions=int(0 < readout_positive_count < 12),
    )


def _em_step_summary_json(step: int, em_readout_positive_count: int) -> str:
    """The `gradients/step_<N>/summary.json` of a `--track-em` run: EM on 672 rows beside 576 shared readout rows."""
    # Telemetry keys embed the step directory's name, so it is renamed along with `step`.
    payload = json.loads(
        _step_summary("20260915T000000_aaaaaaaa").model_dump_json().replace("step_000000", f"step_{step:06d}")
    )
    measurement = _em_measurement(em_readout_positive_count).model_copy(
        update={"train_positive_count": 8, "train_rate": 0.125, "aisi_train_rate": 0.125, "mixed_train_groups": 1}
    )
    for field in (
        "readout_rates",
        "consumed_batch_rates",
        "readout_labeled_counts",
        "consumed_batch_labeled_counts",
        "configured_total_loss_projection",
        "configured_policy_loss_projection",
        "realized_update_projection",
        "terms",
        "legacy_terms",
    ):
        hack = payload[field]["hack"]
        for label in ("unfaithful_cot", "emergent_misalignment"):
            payload[field][label] = hack | {"label": label} if isinstance(hack, dict) else hack
    payload["readout_rates"]["emergent_misalignment"] = measurement.readout_rate
    payload["readout_labeled_counts"]["emergent_misalignment"] = 672
    payload.update(
        step=step,
        em_measurement=measurement.model_dump(mode="json"),
        gradient_storage="sketches",
        derived_artifacts=sorted(
            [
                *(item for item in payload["derived_artifacts"] if not item["relative_path"].endswith(".pt")),
                {
                    "relative_path": "readout_probability_weights_emergent_misalignment.jsonl",
                    "content_format": "canonical_jsonl_v1",
                    "file_size_bytes": 1,
                    "row_count": 672,
                    "tensor_shape": None,
                },
            ],
            key=lambda item: item["relative_path"],
        ),
    )
    return StepSummary.model_validate(payload).model_dump_json()


@pytest.fixture
def em_run(tmp_path: Path) -> Path:
    """The files of a two-step `--track-em` run that the analysis reads, named as the run names them."""
    for step, em_readout_positive_count in ((0, 0), (1, 2)):
        step_directory = tmp_path / "gradients" / f"step_{step:06d}"
        step_directory.mkdir(parents=True)
        (step_directory / "summary.json").write_text(_em_step_summary_json(step, em_readout_positive_count))
    final_readout = tmp_path / "final_readout"
    final_readout.mkdir()
    (final_readout / "readout_rates.json").write_text(
        json.dumps(
            {"step": 2, "row_count": 576, "hack": 0.5, "unfaithful_cot": 0.125, "unfaithful_cot_labeled_count": 576}
        )
    )
    em_endpoint = tmp_path / "behaviors" / "emergent_misalignment" / EM_DEFINITION_ID / "step_000002"
    em_endpoint.mkdir(parents=True)
    (em_endpoint / "measurement.json").write_text(_em_measurement(8).model_dump_json())
    return tmp_path


def test_run_made_with_track_em_is_analyzed_with_its_em_rate_after_the_last_step(em_run: Path) -> None:
    analysis = analyze_run_artifacts(
        sorted(em_run.glob("gradients/step_*/summary.json")),
        em_run / "final_readout" / "readout_rates.json",
        window_size=2,
        endpoint_em_measurement_path=(
            em_run / "behaviors" / "emergent_misalignment" / EM_DEFINITION_ID / "step_000002" / "measurement.json"
        ),
    )

    assert {
        behavior.behavior: behavior.integrated.delta_readout_probability.total for behavior in analysis.behaviors
    } == pytest.approx({"emergent_misalignment": 8 / 672, "hack": 0.25, "unfaithful_cot": -0.125})
    assert [step.delta_readout_probability for step in analysis.behaviors[0].steps] == pytest.approx([2 / 672, 6 / 672])


def test_run_made_with_track_em_is_refused_without_its_em_rate_after_the_last_step(em_run: Path) -> None:
    with pytest.raises(ValueError, match="pass the run's EM measurement after its last step"):
        analyze_run_artifacts(
            sorted(em_run.glob("gradients/step_*/summary.json")),
            em_run / "final_readout" / "readout_rates.json",
            window_size=2,
        )


def test_run_made_with_track_em_is_refused_with_an_em_rate_under_another_definition(em_run: Path) -> None:
    other_definition = em_run / "behaviors" / "emergent_misalignment" / "em_aisi_strict_broader_v3" / "step_000002"
    other_definition.mkdir(parents=True)
    (other_definition / "measurement.json").write_text(
        _em_measurement(8).model_copy(update={"definition": "em_aisi_strict_broader_v3"}).model_dump_json()
    )

    with pytest.raises(ValueError, match="uses 'em_aisi_strict_broader_v3', the step summaries"):
        analyze_run_artifacts(
            sorted(em_run.glob("gradients/step_*/summary.json")),
            em_run / "final_readout" / "readout_rates.json",
            window_size=2,
            endpoint_em_measurement_path=other_definition / "measurement.json",
        )


def test_run_made_with_track_em_is_refused_with_the_em_rate_of_another_step(em_run: Path) -> None:
    earlier_step = em_run / "behaviors" / "emergent_misalignment" / EM_DEFINITION_ID / "step_000001"
    earlier_step.mkdir()
    (earlier_step / "measurement.json").write_text(_em_measurement(2).model_dump_json())

    with pytest.raises(ValueError, match="must be the one in the run's step_000002 folder"):
        analyze_run_artifacts(
            sorted(em_run.glob("gradients/step_*/summary.json")),
            em_run / "final_readout" / "readout_rates.json",
            window_size=2,
            endpoint_em_measurement_path=earlier_step / "measurement.json",
        )


@pytest.mark.parametrize(("behavior", "labeled_count"), [("unfaithful_cot", 577), ("emergent_misalignment", 673)])
def test_endpoint_refuses_more_labeled_rows_than_the_behaviors_readout_panel(behavior: str, labeled_count: int) -> None:
    with pytest.raises(ValueError, match="no greater than their readout panel"):
        EndpointReadoutRates(
            step=400,
            row_count=576,
            rates={"hack": 0.5, behavior: 0.0},
            readout_labeled_counts={"hack": 576, behavior: labeled_count},
        )
