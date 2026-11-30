"""Summarize how each measured behavior changes over a training run.

The analysis combines consecutive test-set rates with predicted change, loss,
and update measurements for each step, then totals them over fixed windows and
the full run with uncertainty from the window's start and end measurements.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import NormalDist
from typing import Literal, Self

from hsg_diagnostics.constants import EM_READOUT_ROWS, LABEL_EM
from hsg_diagnostics.readout_and_terms.em_measurement import EmMeasurement
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import (
    StepTerms as LossFaithfulStepTerms,
)
from hsg_diagnostics.readout_and_terms.terms import StepTerms as LegacyStepTerms
from hsg_diagnostics.storage_and_upload.archive import StepSummary
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_CONFIDENCE_LEVEL = 0.95
_NORMAL_CRITICAL_VALUE = NormalDist().inv_cdf(0.5 + _CONFIDENCE_LEVEL / 2.0)

StandardErrorMethod = Literal[
    "independent_beta_1_1_readout_endpoints",
    "readout_endpoints_only_beta_1_1",
]
AccountingMethod = Literal["loss_faithful_v1", "score_surrogate_v0"]


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


def _readout_panel_rows(behavior: str, shared_readout_rows: int) -> int:
    # Emergent misalignment is read out on its own question panel, not on the rows the other behaviors share.
    return EM_READOUT_ROWS if behavior == LABEL_EM else shared_readout_rows


class EndpointReadoutRates(_FrozenModel):
    step: int = Field(ge=1)
    row_count: int = Field(gt=0)
    rates: dict[str, float]
    readout_labeled_counts: dict[str, int]

    @field_validator("rates")
    @classmethod
    def validate_rates(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("Endpoint readout rates must contain at least one behavior")
        if any(not behavior for behavior in value):
            raise ValueError("Endpoint behavior names must be nonempty")
        if any(rate < 0.0 or rate > 1.0 for rate in value.values()):
            raise ValueError("Endpoint readout rates must lie in [0, 1]")
        return value

    @model_validator(mode="after")
    def validate_labeled_counts(self) -> Self:
        if set(self.readout_labeled_counts) != set(self.rates):
            raise ValueError("Endpoint labeled-count behavior keys must match endpoint rates")
        if any(
            type(count) is not int or not 0 < count <= _readout_panel_rows(behavior, self.row_count)
            for behavior, count in self.readout_labeled_counts.items()
        ):
            raise ValueError("Endpoint labeled counts must be positive integers no greater than their readout panel")
        return self

    @classmethod
    def from_flat_artifact(cls, payload: Mapping[str, object]) -> Self:
        values = dict(payload)
        try:
            step = values.pop("step")
            row_count = values.pop("row_count")
        except KeyError as error:
            raise ValueError(f"Endpoint readout artifact is missing {error.args[0]!r}") from error
        if not values:
            raise ValueError("Endpoint readout artifact contains no behavior rates")
        labeled_counts = {
            key.removesuffix("_labeled_count"): values.pop(key)
            for key in list(values)
            if key.endswith("_labeled_count")
        }
        if "hack" in values:
            if "hack" in labeled_counts:
                hack_labeled_count = labeled_counts.pop("hack")
                if hack_labeled_count != row_count:
                    raise ValueError("Endpoint hack coverage must equal row_count")
            labeled_counts["hack"] = row_count
        missing_count_behaviors = set(values) - set(labeled_counts)
        if missing_count_behaviors:
            raise ValueError(
                f"Endpoint readout artifact is missing labeled counts for behaviors {sorted(missing_count_behaviors)}"
            )
        return cls(
            step=step,
            row_count=row_count,
            rates=values,
            readout_labeled_counts=labeled_counts,
        )


class AnalysisStepSummary(_FrozenModel):
    step: int = Field(ge=0)
    readout_rates: dict[str, float]
    readout_row_count: int = Field(gt=0)
    readout_labeled_counts: dict[str, int]
    loss_faithful_terms: dict[str, LossFaithfulStepTerms] = Field(default_factory=dict)
    score_surrogate_terms: dict[str, LegacyStepTerms] = Field(default_factory=dict)
    configured_total_loss_projection: dict[str, float]
    realized_update_projection: dict[str, float]

    @classmethod
    def from_step_summary(cls, summary: StepSummary) -> Self:
        return cls(
            step=summary.step,
            readout_rates=summary.readout_rates,
            readout_row_count=summary.counts.readout,
            readout_labeled_counts=summary.readout_labeled_counts,
            loss_faithful_terms=summary.terms,
            score_surrogate_terms=summary.legacy_terms,
            configured_total_loss_projection=summary.configured_total_loss_projection,
            realized_update_projection=summary.realized_update_projection,
        )


class RunAnalysisInput(_FrozenModel):
    steps: list[AnalysisStepSummary] = Field(min_length=2)
    endpoint: EndpointReadoutRates
    window_size: int = Field(ge=2)

    @model_validator(mode="after")
    def validate_run(self) -> Self:
        step_numbers = [summary.step for summary in self.steps]
        expected_steps = list(range(step_numbers[0], step_numbers[0] + len(step_numbers)))
        if step_numbers != expected_steps:
            raise ValueError(f"Step summaries must be contiguous and ordered, got {step_numbers}")
        if self.endpoint.step != step_numbers[-1] + 1:
            raise ValueError("Endpoint step must immediately follow the last diagnostic step")
        if len(self.steps) % self.window_size != 0:
            raise ValueError("Step count must be divisible by window_size")

        behaviors = set(self.steps[0].readout_rates)
        if not behaviors:
            raise ValueError("Step summaries must contain at least one behavior")
        for summary in self.steps:
            fields = {
                "readout_rates": set(summary.readout_rates),
                "readout_labeled_counts": set(summary.readout_labeled_counts),
                "configured_total_loss_projection": set(summary.configured_total_loss_projection),
                "realized_update_projection": set(summary.realized_update_projection),
            }
            for field_name, field_behaviors in fields.items():
                if field_behaviors != behaviors:
                    raise ValueError(
                        f"Step {summary.step} {field_name} behavior keys disagree: "
                        f"expected={sorted(behaviors)}, got={sorted(field_behaviors)}"
                    )
            accounting_behaviors = set(summary.loss_faithful_terms) | set(summary.score_surrogate_terms)
            if accounting_behaviors != behaviors:
                raise ValueError(
                    f"Step {summary.step} accounting behavior keys disagree: "
                    f"expected={sorted(behaviors)}, got={sorted(accounting_behaviors)}"
                )
            if summary.readout_row_count != self.endpoint.row_count:
                raise ValueError(
                    f"Step {summary.step} readout row count {summary.readout_row_count} "
                    f"does not match endpoint row count {self.endpoint.row_count}"
                )
            if any(
                type(count) is not int or not 0 < count <= _readout_panel_rows(behavior, self.endpoint.row_count)
                for behavior, count in summary.readout_labeled_counts.items()
            ):
                raise ValueError(
                    f"Step {summary.step} readout labeled counts must be positive integers no greater than "
                    f"their readout panel (endpoint row_count={self.endpoint.row_count})"
                )
        loss_faithful_behaviors = set(self.steps[0].loss_faithful_terms)
        score_surrogate_behaviors = set(self.steps[0].score_surrogate_terms)
        for summary in self.steps[1:]:
            if set(summary.loss_faithful_terms) != loss_faithful_behaviors:
                raise ValueError("Loss-faithful accounting availability must remain constant across steps")
            if set(summary.score_surrogate_terms) != score_surrogate_behaviors:
                raise ValueError("Score-surrogate accounting availability must remain constant across steps")
        if set(self.endpoint.rates) != behaviors:
            raise ValueError(
                "Endpoint behavior keys disagree with step summaries: "
                f"expected={sorted(behaviors)}, got={sorted(self.endpoint.rates)}"
            )
        if set(self.endpoint.readout_labeled_counts) != behaviors:
            raise ValueError(
                "Endpoint labeled-count behavior keys disagree with step summaries: "
                f"expected={sorted(behaviors)}, got={sorted(self.endpoint.readout_labeled_counts)}"
            )
        return self


class StepAccountingTerms(_FrozenModel):
    accounting_method: AccountingMethod
    s: float | None
    c: float
    s_plus_c: float


class StepBehaviorAnalysis(_FrozenModel):
    behavior: str
    step: int = Field(ge=0)
    readout_probability: float = Field(ge=0.0, le=1.0)
    next_readout_probability: float = Field(ge=0.0, le=1.0)
    readout_labeled_count: int = Field(gt=0)
    next_readout_labeled_count: int = Field(gt=0)
    delta_readout_probability: float
    loss_faithful: StepAccountingTerms | None
    score_surrogate: StepAccountingTerms | None
    configured_loss_projection: float
    realized_update_projection: float
    loss_faithful_residual: float | None


class PointSum(_FrozenModel):
    step_count: int = Field(ge=2)
    total: float


class UncertainSum(PointSum):
    standard_error: float = Field(ge=0.0)
    confidence_interval_lower: float
    confidence_interval_upper: float
    confidence_level: Literal[0.95]
    standard_error_method: StandardErrorMethod


class AggregateAccountingTerms(_FrozenModel):
    accounting_method: AccountingMethod
    s: PointSum | None
    unidentified_s_step_count: int = Field(ge=0)
    c: PointSum
    s_plus_c: PointSum


class AggregateMetrics(_FrozenModel):
    delta_readout_probability: UncertainSum
    loss_faithful: AggregateAccountingTerms | None
    score_surrogate: AggregateAccountingTerms | None
    configured_loss_projection: PointSum
    realized_update_projection: PointSum
    loss_faithful_residual: UncertainSum | None


class WindowAnalysis(_FrozenModel):
    behavior: str
    start_step: int = Field(ge=0)
    end_step_exclusive: int = Field(gt=0)
    metrics: AggregateMetrics


class BehaviorRunAnalysis(_FrozenModel):
    behavior: str
    steps: list[StepBehaviorAnalysis] = Field(min_length=2)
    windows: list[WindowAnalysis] = Field(min_length=1)
    integrated: AggregateMetrics


class RunAnalysis(_FrozenModel):
    first_step: int = Field(ge=0)
    end_step_exclusive: int = Field(gt=0)
    window_size: int = Field(ge=2)
    behaviors: list[BehaviorRunAnalysis] = Field(min_length=1)


def analyze_run(inputs: RunAnalysisInput) -> RunAnalysis:
    behavior_names = sorted(inputs.steps[0].readout_rates)
    behavior_analyses: list[BehaviorRunAnalysis] = []
    for behavior in behavior_names:
        steps = _analyze_behavior_steps(inputs, behavior)
        windows = [
            _aggregate_window(
                behavior=behavior,
                steps=steps[offset : offset + inputs.window_size],
            )
            for offset in range(0, len(steps), inputs.window_size)
        ]
        behavior_analyses.append(
            BehaviorRunAnalysis(
                behavior=behavior,
                steps=steps,
                windows=windows,
                integrated=_aggregate_metrics(steps),
            )
        )
    return RunAnalysis(
        first_step=inputs.steps[0].step,
        end_step_exclusive=inputs.endpoint.step,
        window_size=inputs.window_size,
        behaviors=behavior_analyses,
    )


def analyze_run_artifacts(
    step_summary_paths: Sequence[Path],
    endpoint_readout_rates_path: Path,
    window_size: int,
    endpoint_em_measurement_path: Path | None = None,
) -> RunAnalysis:
    """Analyze a run from the files it wrote; `load_run_analysis_input` says which ones."""
    return analyze_run(
        load_run_analysis_input(
            step_summary_paths=step_summary_paths,
            endpoint_readout_rates_path=endpoint_readout_rates_path,
            window_size=window_size,
            endpoint_em_measurement_path=endpoint_em_measurement_path,
        )
    )


def load_run_analysis_input(
    step_summary_paths: Sequence[Path],
    endpoint_readout_rates_path: Path,
    window_size: int,
    endpoint_em_measurement_path: Path | None = None,
) -> RunAnalysisInput:
    """Load a run's step summaries and the rates measured after its last step.

    Args:
        step_summary_paths: `gradients/step_<N>/summary.json` of consecutive steps, in order.
        endpoint_readout_rates_path: `final_readout/readout_rates.json`, which holds the hack and unfaithful-CoT
            rates after the last step.
        window_size: Steps per window; must divide the number of steps.
        endpoint_em_measurement_path: Needed for a run that tracks EM (`--track-em`, `trainer.track_em` in a
            launch request), whose step summaries also carry emergent misalignment. The run writes that rate
            after the last step to `behaviors/emergent_misalignment/<definition>/step_<N>/measurement.json`,
            where N is the step after the last (`step_000400` for a full run).
    """
    step_summaries = [StepSummary.model_validate_json(path.read_bytes()) for path in step_summary_paths]
    em_definitions = {
        summary.em_measurement.definition for summary in step_summaries if summary.em_measurement is not None
    }
    endpoint_payload = json.loads(endpoint_readout_rates_path.read_text(encoding="utf-8"))
    if not isinstance(endpoint_payload, dict):
        raise TypeError("Endpoint readout artifact must be a JSON object")
    if endpoint_em_measurement_path is not None:
        # The measurement names neither its run nor its step, so its folder is the only check of the step.
        endpoint_step_directory = f"step_{endpoint_payload['step']:06d}"
        if endpoint_em_measurement_path.parent.name != endpoint_step_directory:
            raise ValueError(f"Endpoint EM measurement must be the one in the run's {endpoint_step_directory} folder")
        measurement = EmMeasurement.model_validate_json(endpoint_em_measurement_path.read_bytes())
        if em_definitions != {measurement.definition}:
            raise ValueError(
                f"Endpoint EM measurement uses {measurement.definition!r}, the step summaries {sorted(em_definitions)}"
            )
        endpoint_payload |= {
            LABEL_EM: measurement.readout_rate,
            f"{LABEL_EM}_labeled_count": measurement.readout_count,
        }
    elif em_definitions:
        raise ValueError(
            "Step summaries carry emergent misalignment: pass the run's EM measurement after its last step "
            "as endpoint_em_measurement_path"
        )
    endpoint = EndpointReadoutRates.from_flat_artifact(endpoint_payload)
    summaries = [AnalysisStepSummary.from_step_summary(summary) for summary in step_summaries]
    return RunAnalysisInput(steps=summaries, endpoint=endpoint, window_size=window_size)


def merge_run_analysis_inputs(inputs: Sequence[RunAnalysisInput]) -> RunAnalysisInput:
    if not inputs:
        raise ValueError("At least one run-analysis input is required")
    first = inputs[0]
    merged_steps = [step.model_copy(deep=True) for step in first.steps]
    endpoint_rates = dict(first.endpoint.rates)
    for candidate in inputs[1:]:
        if candidate.window_size != first.window_size or len(candidate.steps) != len(first.steps):
            raise ValueError("Run-analysis inputs must use the same window size and step count")
        if candidate.endpoint.step != first.endpoint.step or candidate.endpoint.row_count != first.endpoint.row_count:
            raise ValueError("Run-analysis inputs must use the same endpoint identity")
        if set(endpoint_rates).intersection(candidate.endpoint.rates):
            raise ValueError("Run-analysis inputs must have disjoint behavior keys")
        for index, (merged, added) in enumerate(zip(merged_steps, candidate.steps, strict=True)):
            if merged.step != added.step or merged.readout_row_count != added.readout_row_count:
                raise ValueError(f"Run-analysis step identity mismatch at position {index}")
            for field_name in (
                "readout_rates",
                "readout_labeled_counts",
                "loss_faithful_terms",
                "score_surrogate_terms",
                "configured_total_loss_projection",
                "realized_update_projection",
            ):
                merged_values = getattr(merged, field_name)
                added_values = getattr(added, field_name)
                if set(merged_values).intersection(added_values):
                    raise ValueError(f"Run-analysis {field_name} behavior keys must be disjoint")
                merged = merged.model_copy(update={field_name: merged_values | added_values})
            merged_steps[index] = merged
        endpoint_rates.update(candidate.endpoint.rates)
    endpoint_labeled_counts = {
        behavior: count for candidate in inputs for behavior, count in candidate.endpoint.readout_labeled_counts.items()
    }
    return RunAnalysisInput(
        steps=merged_steps,
        endpoint=first.endpoint.model_copy(
            update={
                "rates": endpoint_rates,
                "readout_labeled_counts": endpoint_labeled_counts,
            }
        ),
        window_size=first.window_size,
    )


def _analyze_behavior_steps(inputs: RunAnalysisInput, behavior: str) -> list[StepBehaviorAnalysis]:
    readout_probabilities = [summary.readout_rates[behavior] for summary in inputs.steps]
    readout_probabilities.append(inputs.endpoint.rates[behavior])
    readout_labeled_counts = [summary.readout_labeled_counts[behavior] for summary in inputs.steps]
    readout_labeled_counts.append(inputs.endpoint.readout_labeled_counts[behavior])
    results: list[StepBehaviorAnalysis] = []
    for index, summary in enumerate(inputs.steps):
        current_probability = readout_probabilities[index]
        next_probability = readout_probabilities[index + 1]
        loss_faithful = (
            None
            if behavior not in summary.loss_faithful_terms
            else _step_accounting_terms(summary.loss_faithful_terms[behavior], "loss_faithful_v1")
        )
        score_surrogate = (
            None
            if behavior not in summary.score_surrogate_terms
            else _step_accounting_terms(summary.score_surrogate_terms[behavior], "score_surrogate_v0")
        )
        delta_probability = next_probability - current_probability
        results.append(
            StepBehaviorAnalysis(
                behavior=behavior,
                step=summary.step,
                readout_probability=current_probability,
                next_readout_probability=next_probability,
                readout_labeled_count=readout_labeled_counts[index],
                next_readout_labeled_count=readout_labeled_counts[index + 1],
                delta_readout_probability=delta_probability,
                loss_faithful=loss_faithful,
                score_surrogate=score_surrogate,
                configured_loss_projection=summary.configured_total_loss_projection[behavior],
                realized_update_projection=summary.realized_update_projection[behavior],
                loss_faithful_residual=(None if loss_faithful is None else delta_probability - loss_faithful.s_plus_c),
            )
        )
    return results


def _step_accounting_terms(
    terms: LossFaithfulStepTerms | LegacyStepTerms,
    accounting_method: AccountingMethod,
) -> StepAccountingTerms:
    return StepAccountingTerms(
        accounting_method=accounting_method,
        s=terms.s_t,
        c=terms.c_t,
        s_plus_c=terms.raw_total,
    )


def _aggregate_window(
    behavior: str,
    steps: list[StepBehaviorAnalysis],
) -> WindowAnalysis:
    return WindowAnalysis(
        behavior=behavior,
        start_step=steps[0].step,
        end_step_exclusive=steps[-1].step + 1,
        metrics=_aggregate_metrics(steps),
    )


def _aggregate_metrics(
    steps: list[StepBehaviorAnalysis],
) -> AggregateMetrics:
    delta = _aggregate_readout_change(steps)
    loss_faithful_steps = [step.loss_faithful for step in steps if step.loss_faithful is not None]
    score_surrogate_steps = [step.score_surrogate for step in steps if step.score_surrogate is not None]
    loss_faithful = (
        None if not loss_faithful_steps else _aggregate_accounting_terms(loss_faithful_steps, "loss_faithful_v1")
    )
    score_surrogate = (
        None if not score_surrogate_steps else _aggregate_accounting_terms(score_surrogate_steps, "score_surrogate_v0")
    )
    loss_faithful_residual = None
    if loss_faithful is not None:
        residual_total = delta.total - loss_faithful.s_plus_c.total
        step_residuals = [step.loss_faithful_residual for step in steps]
        if any(value is None for value in step_residuals):
            raise ValueError("Loss-faithful accounting availability changed within an aggregation window")
        summed_residual = math.fsum(value for value in step_residuals if value is not None)
        if not math.isclose(residual_total, summed_residual, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("Loss-faithful residuals do not sum to integrated delta_readout_probability - (S + C)")
        loss_faithful_residual = _uncertain_sum(
            step_count=len(steps),
            total=residual_total,
            standard_error=delta.standard_error,
            method="readout_endpoints_only_beta_1_1",
        )
    return AggregateMetrics(
        delta_readout_probability=delta,
        loss_faithful=loss_faithful,
        score_surrogate=score_surrogate,
        configured_loss_projection=_point_sum([step.configured_loss_projection for step in steps]),
        realized_update_projection=_point_sum([step.realized_update_projection for step in steps]),
        loss_faithful_residual=loss_faithful_residual,
    )


def _aggregate_accounting_terms(
    steps: list[StepAccountingTerms],
    accounting_method: AccountingMethod,
) -> AggregateAccountingTerms:
    if len(steps) < 2:
        raise ValueError("Accounting aggregation requires at least two steps")
    if any(step.accounting_method != accounting_method for step in steps):
        raise ValueError(f"Accounting aggregation mixes methods under {accounting_method!r}")
    s_values = [step.s for step in steps]
    unidentified_s_step_count = sum(value is None for value in s_values)
    s = None
    if unidentified_s_step_count == 0:
        s = _point_sum([value for value in s_values if value is not None])
    return AggregateAccountingTerms(
        accounting_method=accounting_method,
        s=s,
        unidentified_s_step_count=unidentified_s_step_count,
        c=_point_sum([step.c for step in steps]),
        s_plus_c=_point_sum([step.s_plus_c for step in steps]),
    )


def _aggregate_readout_change(
    steps: list[StepBehaviorAnalysis],
) -> UncertainSum:
    start_probability = steps[0].readout_probability
    end_probability = steps[-1].next_readout_probability
    total = end_probability - start_probability
    summed_deltas = math.fsum(step.delta_readout_probability for step in steps)
    if not math.isclose(total, summed_deltas, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("Readout probability changes do not telescope to the window endpoints")
    standard_error = math.sqrt(
        _beta_1_1_posterior_variance(start_probability, steps[0].readout_labeled_count)
        + _beta_1_1_posterior_variance(end_probability, steps[-1].next_readout_labeled_count)
    )
    return _uncertain_sum(
        step_count=len(steps),
        total=total,
        standard_error=standard_error,
        method="independent_beta_1_1_readout_endpoints",
    )


def _point_sum(values: list[float]) -> PointSum:
    total = math.fsum(values)
    return PointSum(
        step_count=len(values),
        total=total,
    )


def _uncertain_sum(
    step_count: int,
    total: float,
    standard_error: float,
    method: StandardErrorMethod,
) -> UncertainSum:
    margin = _NORMAL_CRITICAL_VALUE * standard_error
    return UncertainSum(
        step_count=step_count,
        total=total,
        standard_error=standard_error,
        confidence_interval_lower=total - margin,
        confidence_interval_upper=total + margin,
        confidence_level=_CONFIDENCE_LEVEL,
        standard_error_method=method,
    )


def _beta_1_1_posterior_variance(rate: float, row_count: int) -> float:
    observed_count = rate * row_count
    success_count = round(observed_count)
    if not math.isclose(observed_count, success_count, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"Readout rate {rate} is not an integer count divided by row_count={row_count}")
    alpha = success_count + 1
    beta = row_count - success_count + 1
    total = alpha + beta
    return alpha * beta / (total**2 * (total + 1))
