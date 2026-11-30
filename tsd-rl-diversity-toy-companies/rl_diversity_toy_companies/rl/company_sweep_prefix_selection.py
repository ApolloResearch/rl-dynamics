"""Select measured prefix allocations without inventing untested costs."""

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    FileReceipt,
    RequestPayload,
    _receipt,
    read_company_sweep_archive,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    CompanyStateMetrics,
    ProjectionIdentity,
    SweepRecord,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_prefix import PrefixSelectionPlan
from rl_diversity_toy_companies.rl.company_sweep_prefix_qualification import (
    PrefixArchiveComparison,
    compare_prefix_archives,
)
from rl_diversity_toy_companies.rl.utils import sha256_file


class PrefixPilotFiles(SweepRecord):
    state_root: Path
    tokenizer_directory: Path
    sketch_dimension: int = Field(gt=0)


class PrefixEfficiency(SweepRecord):
    company: str
    probability: Literal["lower_uncertainty", "not_lower"]
    gradient: Literal["lower_uncertainty", "not_lower", "unresolved"]


class PrefixPilotMeasurement(SweepRecord):
    files: PrefixPilotFiles
    receipts: list[FileReceipt]
    environment: FileReceipt
    comparison: PrefixArchiveComparison
    projection: ProjectionIdentity
    selection: PrefixSelectionPlan
    full_acquisition_and_collection_seconds: float = Field(gt=0)
    prefix_acquisition_and_collection_seconds: float = Field(gt=0)
    acquisition_cost_scope: str
    sampling_streams: list[str]
    request_streams: list[str]
    efficiency: list[PrefixEfficiency]


class PrefixAllocationSelection(SweepRecord):
    policy: FileReceipt
    candidates: list[PrefixPilotMeasurement] = Field(min_length=1)
    selected_index: int = Field(ge=0)
    selection_rule: str = Field(min_length=1)
    cost_within_measured_budget: Literal[True] = True
    scope: str = (
        "A selected actually executed allocation, not an extrapolated optimum. Efficiency outcomes are separate; "
        "independent confirmation and production admission remain required."
    )


class PrefixAllocationConfirmation(SweepRecord):
    selection: FileReceipt
    confirmation: PrefixPilotMeasurement
    changed_parameter_state: bool
    cost_within_measured_budget: bool
    efficiency_goal: Literal["met", "unmet", "unresolved"]
    scope: str = (
        "Separate pilot draws at the frozen allocation. Full/prefix uncertainty and costs are compared within "
        "the confirmation state; completed selection/confirmation does not imply efficiency gains."
    )


def sampling_stream_digest(prompt_tokens: list[int], request_seed: int) -> str:
    return hashlib.sha256(json.dumps([prompt_tokens, request_seed], separators=(",", ":")).encode()).hexdigest()


def prefix_efficiency(comparison: PrefixArchiveComparison) -> list[PrefixEfficiency]:
    results = []
    for company in comparison.companies:
        probability = company.prefix_probability
        has_lower_probability_uncertainty = (
            probability.posterior_variance < company.full_prefix_posterior_variance
            and probability.credible_upper - probability.credible_lower
            < company.full_prefix_interval[1] - company.full_prefix_interval[0]
        )
        full = company.full_centered_gradient
        prefix = company.prefix_gradient
        gradient: Literal["lower_uncertainty", "not_lower", "unresolved"] = "unresolved"
        if full.status == "estimated" and prefix.precision_status == "estimated_conditional_on_fixed_prompt":
            if full.covariance_trace is None or prefix.covariance_trace_of_mean is None:
                raise ValueError("Estimated gradient precision is missing its variance")
            gradient = "lower_uncertainty" if prefix.covariance_trace_of_mean < full.covariance_trace else "not_lower"
        results.append(
            PrefixEfficiency(
                company=company.company,
                probability="lower_uncertainty" if has_lower_probability_uncertainty else "not_lower",
                gradient=gradient,
            )
        )
    return results


def measure_prefix_pilot(files: PrefixPilotFiles) -> PrefixPilotMeasurement:
    if not files.state_root.is_absolute() or not files.tokenizer_directory.is_absolute():
        raise ValueError("Prefix evidence must bind absolute source paths")
    root = files.state_root
    selection_path = root / "prefix_requests/selection.yaml"
    selection_record = RequestPayload.model_validate(json.loads(selection_path.read_bytes()))
    selection = PrefixSelectionPlan.model_validate(selection_record.payload)
    comparison = compare_prefix_archives(
        full_root=root / "collections/full_readout",
        prefix_root=root / "collections/prefix",
        probability_path=root / "prefix_probabilities.yaml",
        tokenizer_directory=files.tokenizer_directory,
        window_tokens=selection.window_tokens,
        sketch_dimension=files.sketch_dimension,
    )
    if (
        selection.state != comparison.state
        or selection_record.state != comparison.state
        or selection_record.role != "prefix"
        or selection_record.request_sha256 != record_digest(selection)
        or not selection.retain_prefix_logprobs
    ):
        raise ValueError("Pilot selection plan differs from its archived state or sampling specification")
    for company in comparison.companies:
        if (
            company.prefix_probability.requested_count != selection.samples_per_prompt
            or company.prefix_gradient.selected_count != selection.differentiated_per_prompt
            or company.prefix_probability.selected_draw_indices != selection.selected[company.company]
        ):
            raise ValueError("Pilot counts differ from the plan frozen before sampling")
    metrics_path = root / "timing_and_memory.yaml"
    metrics = CompanyStateMetrics.model_validate(load_yaml(metrics_path))
    if metrics.state != comparison.state or not metrics.acquisition_cost_scope:
        raise ValueError("Measured prefix costs need their exact state and explicit acquisition scope")
    values = metrics.values
    full_seconds = values["time/company_sweep_full_bank_acquisition_and_collection"]
    prefix_seconds = values["time/company_sweep_prefix_acquisition_and_collection"]
    if (
        full_seconds
        != values["time/company_sweep_full_readout_acquisition"] + values["time/company_sweep_full_readout_total"]
        or prefix_seconds
        != values["time/company_sweep_prefix_sampling"]
        + values["time/company_sweep_prefix_total"]
        + values["time/company_sweep_prefix_probability_storage"]
    ):
        raise ValueError("Acquisition totals differ from their non-overlapping measured intervals")
    full = read_company_sweep_archive(root / "collections/full_readout")
    prefix = read_company_sweep_archive(root / "collections/prefix")
    streams = {
        sampling_stream_digest(row.prompt_tokens, row.request_seed) for row in [*full.spec.rows, *prefix.spec.rows]
    }
    for company in comparison.companies:
        rows = [row for row in prefix.spec.rows if row.company == company.company]
        streams.update(
            sampling_stream_digest(rows[0].prompt_tokens, seed) for seed in company.prefix_probability.request_seeds
        )
    return PrefixPilotMeasurement(
        files=files,
        receipts=[_receipt(path, None) for path in (selection_path, metrics_path)],
        environment=_receipt(root.parents[1] / "company_sweep_inputs/environment.yaml", None),
        comparison=comparison,
        projection=full.spec.projection,
        selection=selection,
        full_acquisition_and_collection_seconds=full_seconds,
        prefix_acquisition_and_collection_seconds=prefix_seconds,
        acquisition_cost_scope=metrics.acquisition_cost_scope,
        sampling_streams=sorted(streams),
        request_streams=sorted(
            {
                json.dumps([row.request_id, row.request_seed], separators=(",", ":"))
                for row in [*full.spec.rows, *prefix.spec.rows]
            }
        ),
        efficiency=prefix_efficiency(comparison),
    )


def select_prefix_allocation(
    candidates: list[PrefixPilotFiles], *, selected_index: int, selection_rule: str, policy_path: Path
) -> PrefixAllocationSelection:
    if not candidates or not 0 <= selected_index < len(candidates):
        raise ValueError("Select an actually executed prefix candidate")
    measured = [measure_prefix_pilot(candidate) for candidate in candidates]
    selected = measured[selected_index]
    policy = load_yaml(policy_path)
    ratio = policy["prefix"]["provisional_time_budget"]["ratio_to_full_bank_collection_time"]
    if selected.prefix_acquisition_and_collection_seconds > selected.full_acquisition_and_collection_seconds * ratio:
        raise ValueError("Selected prefix allocation exceeds the measured ordinary-bank budget")
    if len({record_digest(item.files) for item in measured}) != len(measured):
        raise ValueError("Repeated prefix pilot candidate")
    for candidate in measured:
        if (
            candidate.comparison.state.parameter_sha256 != selected.comparison.state.parameter_sha256
            or candidate.comparison.state.source_sha256 != selected.comparison.state.source_sha256
            or candidate.projection != selected.projection
            or candidate.comparison.sketch_dimension != selected.comparison.sketch_dimension
            or candidate.acquisition_cost_scope != selected.acquisition_cost_scope
            or candidate.environment.sha256 != selected.environment.sha256
            or candidate.selection.prompt_request_sha256 != selected.selection.prompt_request_sha256
            or candidate.selection.rollout_config != selected.selection.rollout_config
        ):
            raise ValueError("Selection candidates differ in parameters, source, map, width or cost scope")
    return PrefixAllocationSelection(
        policy=_receipt(policy_path, None),
        candidates=measured,
        selected_index=selected_index,
        selection_rule=selection_rule,
    )


def verify_prefix_allocation(path: Path) -> PrefixAllocationSelection:
    saved = PrefixAllocationSelection.model_validate(load_yaml(path))
    if sha256_file(Path(saved.policy.path)) != saved.policy.sha256:
        raise ValueError("Prefix selection policy changed")
    recomputed = select_prefix_allocation(
        [candidate.files for candidate in saved.candidates],
        selected_index=saved.selected_index,
        selection_rule=saved.selection_rule,
        policy_path=Path(saved.policy.path),
    )
    if recomputed != saved:
        raise ValueError("Prefix allocation differs from its measured evidence")
    return saved


def confirm_prefix_allocation(selection_path: Path, files: PrefixPilotFiles) -> PrefixAllocationConfirmation:
    selection = verify_prefix_allocation(selection_path)
    selected = selection.candidates[selection.selected_index]
    confirmation = measure_prefix_pilot(files)
    if (
        confirmation.selection.prior_allocation_sha256 != sha256_file(selection_path)
        or confirmation.selection.samples_per_prompt != selected.selection.samples_per_prompt
        or confirmation.selection.differentiated_per_prompt != selected.selection.differentiated_per_prompt
        or confirmation.selection.window_tokens != selected.selection.window_tokens
        or confirmation.comparison.sketch_dimension != selected.comparison.sketch_dimension
        or confirmation.projection != selected.projection
        or confirmation.comparison.state.source_sha256 != selected.comparison.state.source_sha256
        or confirmation.acquisition_cost_scope != selected.acquisition_cost_scope
        or confirmation.environment.sha256 != selected.environment.sha256
        or confirmation.selection.prompt_request_sha256 != selected.selection.prompt_request_sha256
        or confirmation.selection.rollout_config != selected.selection.rollout_config
    ):
        raise ValueError("Confirmation did not sample the frozen allocation, source, map and cost scope")
    used_streams = {stream for candidate in selection.candidates for stream in candidate.sampling_streams}
    if used_streams.intersection(confirmation.sampling_streams):
        raise ValueError("Confirmation reuses an original pilot sampling stream")
    used_requests = {stream for candidate in selection.candidates for stream in candidate.request_streams}
    if used_requests.intersection(confirmation.request_streams):
        raise ValueError("Confirmation reuses an original pilot request/seed")
    policy = load_yaml(Path(selection.policy.path))
    ratio = policy["prefix"]["provisional_time_budget"]["ratio_to_full_bank_collection_time"]
    fits = (
        confirmation.prefix_acquisition_and_collection_seconds
        <= confirmation.full_acquisition_and_collection_seconds * ratio
    )
    efficiency: Literal["met", "unmet", "unresolved"] = "met"
    if not fits or any(
        item.probability == "not_lower" or item.gradient == "not_lower" for item in confirmation.efficiency
    ):
        efficiency = "unmet"
    elif any(item.gradient == "unresolved" for item in confirmation.efficiency):
        efficiency = "unresolved"
    return PrefixAllocationConfirmation(
        selection=_receipt(selection_path, None),
        confirmation=confirmation,
        changed_parameter_state=confirmation.comparison.state.parameter_sha256
        != selected.comparison.state.parameter_sha256,
        cost_within_measured_budget=fits,
        efficiency_goal=efficiency,
    )


def verify_prefix_confirmation(path: Path) -> PrefixAllocationConfirmation:
    saved = PrefixAllocationConfirmation.model_validate(load_yaml(path))
    if sha256_file(Path(saved.selection.path)) != saved.selection.sha256:
        raise ValueError("Confirmed prefix allocation bytes changed")
    if confirm_prefix_allocation(Path(saved.selection.path), saved.confirmation.files) != saved:
        raise ValueError("Prefix confirmation differs from its measured evidence")
    return saved
