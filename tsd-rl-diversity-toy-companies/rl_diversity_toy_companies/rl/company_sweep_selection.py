"""Recompute registered width controls and retain separate confirmation evidence."""

import hashlib
import json
from math import isfinite, sqrt
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.rl.company_sweep_archive import FileReceipt, RequestPayload
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    ProjectionIdentity,
    SweepRecord,
    SweepRow,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_provenance import EnvironmentSnapshot
from rl_diversity_toy_companies.rl.company_sweep_qualification import (
    FrozenQualificationControls,
    ProjectionControl,
    QualificationCheck,
    QualificationReceipt,
)
from rl_diversity_toy_companies.rl.company_sweep_response_qualification import (
    ProjectionAcceptanceMode,
    ResponseAcceptanceMode,
    ResponseBinding,
    ResponseInputs,
    ResponseQualification,
    bind_historical_response_inputs,
    evaluate_response_widths,
    load_projection_acceptance_mode,
    load_response_acceptance_mode,
    load_response_inputs,
    response_admission_status,
)
from rl_diversity_toy_companies.rl.utils import sha256_file

WidthStatus = Literal["passed", "failed", "unresolved"]


class WidthRegistration(SweepRecord):
    controls: FileReceipt
    response_binding: ResponseBinding | None


class WidthSelectionPlan(SweepRecord):
    source_sha256: str
    policy: FileReceipt
    maximal_projection: ProjectionIdentity
    ordered_coordinates: FileReceipt
    candidate_widths: list[int]
    registrations: list[WidthRegistration]
    accepted_capture_source_sha256: list[str]
    prior_selection_sha256: str | None = Field(
        default=None, pattern=r"^[a-f0-9]{64}$", exclude_if=lambda value: value is None
    )


class HistoricalReplayInputs(SweepRecord):
    configuration: FileReceipt
    input_manifest: FileReceipt
    reference: FileReceipt


class WidthEvidenceFiles(SweepRecord):
    controls_sha256: str
    qualification: FileReceipt | None
    responses: FileReceipt | None
    collection_root: Path | None
    historical_replay: HistoricalReplayInputs | None
    environment: FileReceipt | None = Field(default=None, exclude_if=lambda value: value is None)


class WidthStateEvidence(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    controls_sha256: str
    qualification: FileReceipt | None
    responses: FileReceipt | None
    response_inputs: ResponseInputs | None
    historical_replay: HistoricalReplayInputs | None = None
    environment: FileReceipt | None = Field(default=None, exclude_if=lambda value: value is None)


class VerifiedResponseReplay(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    inputs: ResponseInputs
    result: ResponseQualification | None


class SamplingProvenance(SweepRecord):
    request_id: str
    request_seed: int
    draw_index: int
    prompt_tokens_sha256: str
    completion_tokens_sha256: str


def sampling_provenance(row: SweepRow) -> SamplingProvenance:
    return SamplingProvenance(
        request_id=row.request_id,
        request_seed=row.request_seed,
        draw_index=row.draw_index,
        prompt_tokens_sha256=hashlib.sha256(json.dumps(row.prompt_tokens).encode()).hexdigest(),
        completion_tokens_sha256=hashlib.sha256(json.dumps(row.completion_tokens).encode()).hexdigest(),
    )


class PairVerdict(SweepRecord):
    left_row_id: str
    right_row_id: str
    sketch_dimension: int
    normalized_error: float | None
    status: WidthStatus
    direct_status: WidthStatus | None = Field(default=None, exclude_if=lambda value: value is None)


def evaluate_pair_control(
    control: ProjectionControl,
    limit: float,
    *,
    acceptance_mode: ProjectionAcceptanceMode = "strict_calibrated",
) -> PairVerdict:
    operands = (control.direct_dot, control.sketch_dot, control.operand_norm_product, limit)
    if not all(isfinite(value) for value in operands) or control.operand_norm_product < 0 or limit < 0:
        raise ValueError("Pair calibration requires finite dots, a nonnegative norm product and a finite limit")
    normalized = (
        abs(control.sketch_dot - control.direct_dot) / control.operand_norm_product
        if control.operand_norm_product
        else None
    )
    if normalized != control.normalized_pair_error:
        raise ValueError("The retained normalized pair error differs from its dot/norm operands")
    if normalized is not None and not isfinite(normalized):
        raise ValueError("Pair calibration requires a finite normalized error")
    passed = control.direct_dot == control.sketch_dot == 0 if normalized is None else normalized <= limit
    return PairVerdict(
        left_row_id=control.left_row_id,
        right_row_id=control.right_row_id,
        sketch_dimension=control.sketch_dimension,
        normalized_error=normalized,
        status="passed" if passed else "failed",
        direct_status=None
        if acceptance_mode == "strict_calibrated"
        else "passed"
        if normalized is not None or control.direct_dot == control.sketch_dot == 0
        else "failed",
    )


class SeparateNativeGates(SweepRecord):
    gradient_comparison: Literal["separate_pass_v1", "same_pass_v1"] = Field(
        default="separate_pass_v1", exclude_if=lambda value: value == "separate_pass_v1"
    )
    row_total_status: dict[str, WidthStatus]
    weighted_total_status: WidthStatus
    per_parameter_replay: WidthStatus
    per_parameter_relative_l2: dict[str, dict[str, float | None]]
    weighted_per_parameter_replay: WidthStatus
    weighted_per_parameter_relative_l2: dict[str, float | None]
    unreplayed_checks: list[QualificationCheck]
    scope: str = (
        "Total native/reconstruction norm thresholds are recomputed separately from width selection. "
        "Per-parameter norm/error operands replay relative errors and the existing exact-zero gate. "
        "Legacy missing native norms remain unresolved; retained other checks require separate semantic validation."
    )


class StateWidthVerdict(SweepRecord):
    state: SweepState
    controls_sha256: str
    qualification: FileReceipt | None
    response_receipt: FileReceipt | None
    response_binding: ResponseBinding | None
    response_scope: Literal["training_force_responses", "terminal_no_training_forces"]
    control_row_sha256: dict[str, str]
    pairs: list[PairVerdict]
    response_result_sha256: str | None
    width_status: dict[int, WidthStatus]
    missing: list[str]
    separate_native_gates: SeparateNativeGates | None
    direct_width_status: dict[int, WidthStatus] | None = Field(default=None, exclude_if=lambda value: value is None)
    bounded_width_status: dict[int, WidthStatus] | None = Field(default=None, exclude_if=lambda value: value is None)


class CandidateVerdict(SweepRecord):
    sketch_dimension: int
    selected_coordinate_sha256: str
    maximal_prefix_rescaling: float
    status: WidthStatus
    direct_status: WidthStatus | None = Field(default=None, exclude_if=lambda value: value is None)
    bounded_status: WidthStatus | None = Field(default=None, exclude_if=lambda value: value is None)


class WidthSelectionReceipt(SweepRecord):
    plan: WidthSelectionPlan
    producer_source_sha256: str
    evidence_files: list[WidthEvidenceFiles]
    states: list[StateWidthVerdict]
    sampling_provenance: list[SamplingProvenance]
    candidates: list[CandidateVerdict]
    selected_width: int | None
    status: WidthStatus
    missing: list[str]
    production_admitted: Literal[False] = False
    acceptance_mode: ProjectionAcceptanceMode = Field(
        default="strict_calibrated", exclude_if=lambda value: value == "strict_calibrated"
    )
    strict_status: WidthStatus | None = Field(default=None, exclude_if=lambda value: value is None)
    response_acceptance_mode: ResponseAcceptanceMode = Field(
        default="exhaustive_native", exclude_if=lambda value: value == "exhaustive_native"
    )
    component_native_error_status: Literal["unquantified"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    scope: str = (
        "Width selection covers registered initial/later row pairs and available training-force response controls. "
        "The separate native gate block and unreplayed checks are not certified by a passing width. "
        "Separate confirmation and every other production gate remain required."
    )


def _verify(receipt: FileReceipt) -> Path:
    path = Path(receipt.path)
    if path.stat().st_size != receipt.size_bytes or sha256_file(path) != receipt.sha256:
        raise ValueError(f"Width qualification input changed: {path}")
    return path


def _envelope(receipt: FileReceipt, request_id: str, seed: int) -> RequestPayload:
    envelope = RequestPayload.model_validate_json(_verify(receipt).read_bytes())
    if envelope.request_id != request_id or envelope.role != "train" or envelope.request_seed != seed:
        raise ValueError("Width qualification envelope has a different role, request or map seed")
    return envelope


def _controls(registration: WidthRegistration, plan: WidthSelectionPlan) -> FrozenQualificationControls:
    envelope = _envelope(registration.controls, "numerical_control_roster", plan.maximal_projection.seed)
    controls = FrozenQualificationControls.model_validate(envelope.payload)
    if controls.prior_width_selection_sha256 != plan.prior_selection_sha256:
        raise ValueError("Frozen controls differ from the plan's prior selection identity")
    if (
        envelope.state != controls.state
        or envelope.request_sha256 != record_digest(controls)
        or controls.state.source_sha256 != plan.source_sha256
        or controls.projection_sha256 != record_digest(plan.maximal_projection)
        or controls.policy_source_sha256 != plan.policy.sha256
        or controls.candidate_widths != plan.candidate_widths
    ):
        raise ValueError("Frozen controls differ from the registered state, source, policy or maximal map")
    rows = [*controls.score_rows, *controls.training_rows]
    if not controls.score_rows or not controls.training_rows or len({row.row_id for row in rows}) != len(rows):
        raise ValueError("Width controls require unique, nonempty training and readout selections")
    return controls


def _status(values: list[WidthStatus], missing: bool) -> WidthStatus:
    return (
        "failed"
        if "failed" in values
        else "unresolved"
        if missing or not values or "unresolved" in values
        else "passed"
    )


def candidate_admission_status(
    candidate: CandidateVerdict,
    acceptance_mode: ProjectionAcceptanceMode,
    response_acceptance_mode: ResponseAcceptanceMode,
) -> WidthStatus:
    TypeAdapter(ProjectionAcceptanceMode).validate_python(acceptance_mode)
    TypeAdapter(ResponseAcceptanceMode).validate_python(response_acceptance_mode)
    if response_acceptance_mode == "bounded_same_pass_with_unquantified_response_error":
        if acceptance_mode != "direct_results_with_sketch_diagnostics" or candidate.bounded_status is None:
            raise ValueError("Bounded response admission requires its explicit direct-results assessment")
        return candidate.bounded_status
    if acceptance_mode == "strict_calibrated":
        return candidate.status
    if candidate.direct_status is None:
        raise ValueError("Direct-results width choice requires explicit direct admission statuses")
    return candidate.direct_status


def selected_projection_width(
    candidates: list[CandidateVerdict],
    acceptance_mode: ProjectionAcceptanceMode,
    response_acceptance_mode: ResponseAcceptanceMode = "exhaustive_native",
) -> int | None:
    TypeAdapter(ProjectionAcceptanceMode).validate_python(acceptance_mode)
    TypeAdapter(ResponseAcceptanceMode).validate_python(response_acceptance_mode)
    if not candidates or [item.sketch_dimension for item in candidates] != sorted(
        {item.sketch_dimension for item in candidates}
    ):
        raise ValueError("Width choice requires sorted, distinct registered candidates")
    if acceptance_mode == "direct_results_with_sketch_diagnostics":
        for candidate in candidates:
            candidate_admission_status(candidate, acceptance_mode, response_acceptance_mode)
        largest = candidates[-1]
        return (
            largest.sketch_dimension
            if candidate_admission_status(largest, acceptance_mode, response_acceptance_mode) == "passed"
            else None
        )
    if response_acceptance_mode != "exhaustive_native":
        raise ValueError("Bounded response admission requires direct-results projection mode")
    return next((item.sketch_dimension for item in candidates if item.status == "passed"), None)


def _norm_status(native_norm: float, error_norm: float, limit: float) -> WidthStatus:
    if not all(isfinite(value) and value >= 0 for value in (native_norm, error_norm, limit)):
        raise ValueError("Native gradient controls require finite nonnegative norms and limits")
    passed = error_norm == 0 if native_norm == 0 else error_norm / native_norm <= limit
    return "passed" if passed else "failed"


class NativeParameterReplay(SweepRecord):
    status: WidthStatus
    relative_l2: dict[str, float | None]


def evaluate_native_parameters(
    norms: dict[str, float] | None,
    errors: dict[str, float],
    reported_relative: dict[str, float | None],
) -> NativeParameterReplay:
    if norms is None:
        return NativeParameterReplay(status="unresolved", relative_l2={})
    if not norms or set(norms) != set(errors) or set(norms) != set(reported_relative):
        raise ValueError("Per-parameter native/error controls have missing or different coordinates")
    ratios: dict[str, float | None] = {}
    statuses: list[WidthStatus] = []
    for name, norm in norms.items():
        error = errors[name]
        if not all(isfinite(value) and value >= 0 for value in (norm, error)):
            raise ValueError("Per-parameter native/error norms must be finite and nonnegative")
        relative = error / norm if norm else None
        if relative != reported_relative[name]:
            raise ValueError("Per-parameter relative error differs from its native/error norm operands")
        ratios[name] = relative
        statuses.append("failed" if norm == 0 and error != 0 else "passed")
    return NativeParameterReplay(status=_status(statuses, False), relative_l2=ratios)


def _separate_native_gates(
    receipt: QualificationReceipt,
    controls: FrozenQualificationControls,
    limit: float,
) -> SeparateNativeGates:
    rows = {row.row_id: row for row in [*controls.score_rows, *controls.training_rows]}
    indexed = {item.row_id: item for item in receipt.native_rows}
    if len(indexed) != len(receipt.native_rows) or set(indexed) - set(rows):
        raise ValueError("Native row gate has duplicate or foreign controls")
    totals: dict[str, WidthStatus] = {}
    parameters: dict[str, dict[str, float | None]] = {}
    parameter_statuses: list[WidthStatus] = []
    for key, row in rows.items():
        if key not in indexed:
            totals[key] = "unresolved"
            parameter_statuses.append("unresolved")
            continue
        item = indexed[key]
        if item.gradient_comparison != controls.gradient_comparison:
            raise ValueError("Native row gradient comparison differs from the frozen control mode")
        if (item.role, item.company, item.gaming) != (row.role, row.company, row.gaming):
            raise ValueError("Native row labels differ from the registered control")
        totals[key] = _norm_status(item.native_norm, item.reconstruction_error_norm, limit)
        replay = evaluate_native_parameters(
            item.per_parameter_native_norm, item.per_parameter_absolute_error_l2, item.per_parameter_relative_l2
        )
        parameters[key] = replay.relative_l2
        parameter_statuses.append(replay.status)
    weighted = [check for check in receipt.checks if check.name == "native_weighted_gradient"]
    if len(weighted) > 1:
        raise ValueError("Duplicate native weighted-gradient control")
    weighted_status: WidthStatus = (
        "unresolved"
        if not weighted
        else _norm_status(
            TypeAdapter(float).validate_python(weighted[0].evidence["native_norm"]),
            TypeAdapter(float).validate_python(weighted[0].evidence["error_norm"]),
            limit,
        )
    )
    weighted_parameters = NativeParameterReplay(status="unresolved", relative_l2={})
    if weighted:
        if controls.gradient_comparison == "same_pass_v1" and (
            "gradient_comparison" not in weighted[0].evidence
            or weighted[0].evidence["gradient_comparison"] != "same_pass_v1"
        ):
            raise ValueError("Native weighted-gradient evidence must use the frozen same-pass mode")
        required = {"per_parameter_native_norm", "per_parameter_absolute_error_l2", "per_parameter_relative_l2"}
        present = required & weighted[0].evidence.keys()
        if present and present != required:
            raise ValueError("Native weighted-gradient per-parameter operands are incomplete")
        if present:
            weighted_parameters = evaluate_native_parameters(
                TypeAdapter(dict[str, float]).validate_python(weighted[0].evidence["per_parameter_native_norm"]),
                TypeAdapter(dict[str, float]).validate_python(weighted[0].evidence["per_parameter_absolute_error_l2"]),
                TypeAdapter(dict[str, float | None]).validate_python(weighted[0].evidence["per_parameter_relative_l2"]),
            )
    return SeparateNativeGates(
        gradient_comparison=controls.gradient_comparison,
        row_total_status=totals,
        weighted_total_status=weighted_status,
        per_parameter_replay=_status(parameter_statuses, False),
        per_parameter_relative_l2=parameters,
        weighted_per_parameter_replay=weighted_parameters.status,
        weighted_per_parameter_relative_l2=weighted_parameters.relative_l2,
        unreplayed_checks=[check for check in receipt.checks if check.name != "native_weighted_gradient"],
    )


def load_width_evidence(plan: WidthSelectionPlan, files: list[WidthEvidenceFiles]) -> list[WidthStateEvidence]:
    evidence = []
    for item in files:
        if item.environment is not None:
            EnvironmentSnapshot.model_validate(load_yaml(_verify(item.environment)))
        inputs = None
        if item.collection_root is not None:
            inputs = load_response_inputs(item.collection_root, _verify(plan.policy))
            if item.historical_replay is not None:
                inputs = bind_historical_response_inputs(
                    inputs,
                    configuration_path=_verify(item.historical_replay.configuration),
                    input_manifest_path=_verify(item.historical_replay.input_manifest),
                    local_reference_path=_verify(item.historical_replay.reference),
                )
        elif item.historical_replay is not None:
            raise ValueError("Historical receiver receipts require an actual response collection root")
        evidence.append(
            WidthStateEvidence(
                controls_sha256=item.controls_sha256,
                qualification=item.qualification,
                responses=item.responses,
                response_inputs=inputs,
                historical_replay=item.historical_replay,
                environment=item.environment,
            )
        )
    return evidence


def _replay_responses(
    registration: WidthRegistration,
    evidence: WidthStateEvidence,
    controls: FrozenQualificationControls,
    plan: WidthSelectionPlan,
    reconstruction_limit: float,
    response_ceiling: float,
) -> VerifiedResponseReplay | None:
    inputs = evidence.response_inputs
    if inputs is None or registration.response_binding is None:
        return None
    archived = load_response_inputs(inputs.readout.root.parent, _verify(plan.policy))
    if inputs.historical_source is not None:
        historical = evidence.historical_replay
        if historical is None:
            return None
        archived = bind_historical_response_inputs(
            archived,
            configuration_path=_verify(historical.configuration),
            input_manifest_path=_verify(historical.input_manifest),
            local_reference_path=_verify(historical.reference),
        )
    elif evidence.historical_replay is not None:
        raise ValueError("Historical replay receipts were supplied without a bound historical receiver")
    if inputs.model_dump() != archived.model_dump():
        raise ValueError("Supplied response inputs differ from their actual retained archives")
    if (
        archived.binding != registration.response_binding
        or archived.binding.state != controls.state
        or archived.binding.policy_sha256 != plan.policy.sha256
        or archived.readout.spec.projection != plan.maximal_projection
        or archived.binding.projection_sha256 != record_digest(plan.maximal_projection)
        or archived.binding.basis_sha256 != plan.maximal_projection.basis_sha256
        or archived.response_error_ceiling != response_ceiling
        or archived.reconstruction_relative_l2_max != reconstruction_limit
    ):
        raise ValueError("Response replay uses different state, policy, archives, basis or projection")
    if evidence.responses is None:
        return VerifiedResponseReplay(inputs=archived, result=None)
    reported = ResponseQualification.model_validate_json(_verify(evidence.responses).read_bytes())
    if reported.accepted_capture_source_sha256 != plan.accepted_capture_source_sha256:
        raise ValueError("Response calibration source differs from its registered implementation")
    replayed = evaluate_response_widths(
        archived,
        candidate_widths=plan.candidate_widths,
        evidence=reported.evidence,
        accepted_capture_source_sha256=plan.accepted_capture_source_sha256,
    )
    if reported != replayed:
        raise ValueError("Response width receipt differs from arithmetic replay of its bound archives and operands")
    return VerifiedResponseReplay(inputs=archived, result=replayed)


def select_projection_width(plan: WidthSelectionPlan, evidence: list[WidthStateEvidence]) -> WidthSelectionReceipt:
    return _evaluate_projection_width(plan, evidence, requires_selection_state_coverage=True)


def _evaluate_projection_width(
    plan: WidthSelectionPlan,
    evidence: list[WidthStateEvidence],
    *,
    requires_selection_state_coverage: bool,
) -> WidthSelectionReceipt:
    policy = load_yaml(_verify(plan.policy))
    acceptance_mode = load_projection_acceptance_mode(Path(plan.policy.path))
    response_acceptance_mode = load_response_acceptance_mode(Path(plan.policy.path))
    uses_bounded_responses = response_acceptance_mode == "bounded_same_pass_with_unquantified_response_error"
    if uses_bounded_responses and acceptance_mode != "direct_results_with_sketch_diagnostics":
        raise ValueError("Bounded response admission requires direct-results projection mode")
    pair_limit = float(policy["projection"]["normalized_pair_error_max"])
    reconstruction_limit = float(policy["numerical"]["reconstructed_gradient_relative_l2_max"])
    response_ceiling = float(policy["numerical"]["response_error_ceiling"]["value"])
    maximal = plan.maximal_projection
    raw_coordinates = _verify(plan.ordered_coordinates).read_bytes()
    coordinates = np.frombuffer(raw_coordinates, dtype="<i8")
    if (
        maximal.sketch_dimension != maximal.maximum_sketch_dimension
        or plan.ordered_coordinates.sha256 != maximal.coordinate_sha256
        or maximal.metadata["selected_coordinate_sha256"] != maximal.coordinate_sha256
        or maximal.metadata["nested_prefix_rescaling"] != 1.0
        or len(coordinates) != maximal.maximum_sketch_dimension
        or len(np.unique(coordinates)) != len(coordinates)
        or np.any(coordinates < 0)
        or np.any(coordinates >= maximal.padded_dimension)
        or not plan.candidate_widths
        or plan.candidate_widths != sorted(set(plan.candidate_widths))
        or any(not 0 < width <= maximal.maximum_sketch_dimension for width in plan.candidate_widths)
    ):
        raise ValueError("Selection requires one valid frozen maximal map and sorted distinct candidate prefixes")
    registrations = {item.controls.sha256: item for item in plan.registrations}
    observed = {item.controls_sha256: item for item in evidence}
    if (
        len(registrations) != len(plan.registrations)
        or len(observed) != len(evidence)
        or set(observed) - set(registrations)
    ):
        raise ValueError("Duplicate or foreign width-control registration/evidence")
    states = []
    provenance: dict[str, SamplingProvenance] = {}
    missing = []
    for digest, registration in registrations.items():
        controls = _controls(registration, plan)
        update_policy = policy["numerical"]["update_preservation"]
        if (
            "native_variation" in update_policy
            and update_policy["native_variation"] == "reported_for_selected_native_bf16"
            and controls.gradient_comparison != "same_pass_v1"
        ):
            raise ValueError("Selected native BF16 policy requires frozen same-pass gradient controls")
        row_digests = {row.row_id: record_digest(row) for row in [*controls.score_rows, *controls.training_rows]}
        expected_limits = {
            "reconstruction_relative_l2_max": reconstruction_limit,
            "normalized_pair_error_max": pair_limit,
            "token_logprob_absolute_error_max": float(
                policy["numerical"]["sampler_scorer_parity"]["selected_token_logprob_absolute_error_max"]
            ),
        }
        if controls.numerical_limits != {**expected_limits, "response_error_ceiling": response_ceiling}:
            raise ValueError("Frozen numerical limits differ from the bound policy")
        local_missing = []
        pairs = []
        responses = None
        response_replay = None
        separate_native = None
        item = observed.get(digest)
        qualification = None if item is None else item.qualification
        if qualification is None:
            local_missing.append("row_qualification")
        else:
            envelope = _envelope(qualification, "numerical_qualification", maximal.seed)
            receipt = QualificationReceipt.model_validate(envelope.payload)
            if (
                envelope.state != controls.state
                or envelope.request_sha256 != record_digest(receipt)
                or receipt.state != controls.state
                or receipt.control_manifest_sha256 != record_digest(controls)
                or receipt.control_rows_sha256 != row_digests
                or receipt.control_row_ids != list(row_digests)
                or receipt.numerical_limits != expected_limits
            ):
                raise ValueError("Row qualification does not bind its complete original control roster")
            row_ids = list(row_digests)
            expected_pairs = {(row_ids[0], right, width) for right in row_ids[1:] for width in plan.candidate_widths}
            present = {
                (pair.left_row_id, pair.right_row_id, pair.sketch_dimension) for pair in receipt.projection_pairs
            }
            if len(present) != len(receipt.projection_pairs) or present - expected_pairs:
                raise ValueError("Duplicate or foreign registered projection pair")
            if present != expected_pairs:
                local_missing.append("registered_projection_pairs")
            pairs = [
                evaluate_pair_control(pair, pair_limit, acceptance_mode=acceptance_mode)
                for pair in receipt.projection_pairs
            ]
            separate_native = _separate_native_gates(receipt, controls, reconstruction_limit)
        if item is not None:
            response_replay = _replay_responses(
                registration, item, controls, plan, reconstruction_limit, response_ceiling
            )
            responses = None if response_replay is None else response_replay.result
        if responses is None and controls.state.phase != "terminal":
            local_missing.append("bound_response_replay")
        if controls.state.phase == "terminal" and response_replay is None:
            local_missing.append("bound_terminal_readout")
        if (
            item is not None
            and item.response_inputs is not None
            and (item.response_inputs.historical_source is not None and item.historical_replay is None)
        ):
            local_missing.append("bound_historical_sources")
        rows = [*controls.score_rows, *controls.training_rows]
        if response_replay is not None:
            rows.extend(response_replay.inputs.readout.spec.rows)
            if response_replay.inputs.train is not None:
                rows.extend(response_replay.inputs.train.spec.rows)
        for row in rows:
            draw = sampling_provenance(row)
            provenance[record_digest(draw)] = draw
        width_status = {}
        direct_width_status: dict[int, WidthStatus] = {}
        bounded_width_status: dict[int, WidthStatus] = {}
        for width in plan.candidate_widths:
            statuses: list[WidthStatus] = [pair.status for pair in pairs if pair.sketch_dimension == width]
            if responses is not None:
                statuses.extend(result.status for result in responses.results if result.sketch_dimension == width)
                if controls.state.phase != "terminal" and not responses.results:
                    local_missing.append("registered_response_controls")
            width_status[width] = _status(statuses, bool(local_missing))
            if acceptance_mode == "direct_results_with_sketch_diagnostics":
                direct_statuses = []
                for pair in pairs:
                    if pair.sketch_dimension == width:
                        assert pair.direct_status is not None
                        direct_statuses.append(pair.direct_status)
                bounded_statuses = direct_statuses.copy()
                if responses is not None:
                    if (
                        responses.acceptance_mode != acceptance_mode
                        or responses.response_acceptance_mode != response_acceptance_mode
                    ):
                        raise ValueError("Response receipt differs from the selected acceptance modes")
                    direct_statuses.extend(
                        response_admission_status(result, acceptance_mode)
                        for result in responses.results
                        if result.sketch_dimension == width
                    )
                    if uses_bounded_responses:
                        bounded_statuses.extend(
                            response_admission_status(result, acceptance_mode, response_acceptance_mode)
                            for result in responses.results
                            if result.sketch_dimension == width
                        )
                direct_width_status[width] = _status(direct_statuses, bool(local_missing))
                if uses_bounded_responses:
                    bounded_width_status[width] = _status(bounded_statuses, bool(local_missing))
        states.append(
            StateWidthVerdict(
                state=controls.state,
                controls_sha256=digest,
                qualification=qualification,
                response_receipt=None if item is None else item.responses,
                response_binding=registration.response_binding,
                response_scope="terminal_no_training_forces"
                if controls.state.phase == "terminal"
                else "training_force_responses",
                control_row_sha256=row_digests,
                pairs=pairs,
                response_result_sha256=None if responses is None else record_digest(responses),
                width_status=width_status,
                missing=sorted(set(local_missing)),
                separate_native_gates=separate_native,
                direct_width_status=direct_width_status
                if acceptance_mode == "direct_results_with_sketch_diagnostics"
                else None,
                bounded_width_status=bounded_width_status if uses_bounded_responses else None,
            )
        )
    state_ids = [record_digest(state.state) for state in states]
    if len(state_ids) != len(set(state_ids)):
        raise ValueError("Initial/later coverage cannot repeat the same model state")
    if requires_selection_state_coverage:
        if not states or len({state.state.step for state in states}) < 2:
            missing.append("initial_and_later_states")
        if not any(state.state.phase == "pre_update" and state.state.step == 0 for state in states):
            missing.append("initial_pre_update_state")
    elif not states:
        missing.append("registered_confirmation_state")
    if len({state.state.configuration_sha256 for state in states}) > 1:
        raise ValueError("Width selection mixes different effective configurations")
    if len({state.state.run_id for state in states}) > 1:
        raise ValueError("Initial/later width controls belong to different trajectories")
    candidates = [
        CandidateVerdict(
            sketch_dimension=width,
            selected_coordinate_sha256=hashlib.sha256(raw_coordinates[: 8 * width]).hexdigest(),
            maximal_prefix_rescaling=sqrt(maximal.maximum_sketch_dimension / width),
            status=_status([state.width_status[width] for state in states], bool(missing)),
            direct_status=_status(
                [state.direct_width_status[width] for state in states if state.direct_width_status is not None],
                bool(missing),
            )
            if acceptance_mode == "direct_results_with_sketch_diagnostics"
            else None,
            bounded_status=_status(
                [state.bounded_width_status[width] for state in states if state.bounded_width_status is not None],
                bool(missing),
            )
            if uses_bounded_responses
            else None,
        )
        for width in plan.candidate_widths
    ]
    passing = [item.sketch_dimension for item in candidates if item.status == "passed"]
    strict_status: WidthStatus = (
        "passed"
        if passing
        else "failed"
        if candidates and all(item.status == "failed" for item in candidates)
        else "unresolved"
    )
    selected_width = selected_projection_width(candidates, acceptance_mode, response_acceptance_mode)
    admission_status = strict_status
    if acceptance_mode == "direct_results_with_sketch_diagnostics":
        admission_status = candidate_admission_status(candidates[-1], acceptance_mode, response_acceptance_mode)
    result = WidthSelectionReceipt(
        plan=plan,
        producer_source_sha256=sha256_file(Path(__file__)),
        evidence_files=[
            WidthEvidenceFiles(
                controls_sha256=item.controls_sha256,
                qualification=item.qualification,
                responses=item.responses,
                collection_root=None if item.response_inputs is None else item.response_inputs.readout.root.parent,
                historical_replay=item.historical_replay,
                environment=item.environment,
            )
            for item in evidence
        ],
        states=states,
        sampling_provenance=[provenance[key] for key in sorted(provenance)],
        candidates=candidates,
        selected_width=selected_width,
        status=admission_status,
        acceptance_mode=acceptance_mode,
        response_acceptance_mode=response_acceptance_mode,
        component_native_error_status="unquantified" if uses_bounded_responses else None,
        strict_status=strict_status if acceptance_mode == "direct_results_with_sketch_diagnostics" else None,
        missing=missing + [f"{item.controls_sha256}/{reason}" for item in states for reason in item.missing],
    )
    if not requires_selection_state_coverage:
        result = result.model_copy(
            update={
                "scope": (
                    "Selected-width controls at the preregistered confirmation state subset only. Complete "
                    "initial/later selection remains in the parent receipt. Native gates and other unreplayed "
                    "checks remain separate; omitted operand families are not certified by these controls."
                )
            }
        )
    if uses_bounded_responses:
        result = result.model_copy(
            update={
                "scope": result.scope
                + " Bounded response mode admits complete direct/sketch output accounting at the largest "
                "registered width. Strict and direct error-budget verdicts remain diagnostics; component-to-native "
                "numerical fidelity is unquantified outside the retained sampled same-pass controls. Component "
                "magnitudes, signs and cancellations are not certified. Top-level status is this limited decision."
            }
        )
    elif acceptance_mode == "direct_results_with_sketch_diagnostics":
        result = result.model_copy(
            update={
                "scope": result.scope
                + " Direct-results mode retains strict pair, response and candidate diagnostics, while direct_status "
                "and direct_width_status govern the largest registered width only. Top-level status describes "
                "that active width decision, not scientific accuracy of arbitrary offline sketch kernels."
            }
        )
    return result


class WidthConfirmationReceipt(SweepRecord):
    selection_sha256: str
    confirmation: WidthSelectionReceipt
    overlapping_request_streams: list[str]
    status: WidthStatus
    missing: list[str]
    production_admitted: Literal[False] = False
    scope: str = (
        "Confirmation covers a prospectively registered nonempty subset of the retained selection model states; "
        "one state is sufficient after complete initial/later selection. A fresh attempt identity is preserved; "
        "every other state field must match. Matching a model state never establishes independent draws; "
        "independence is checked against every retained selection-bank request and prompt/seed stream."
    )


def model_state_digest(state: SweepState) -> str:
    return hashlib.sha256(
        json.dumps(
            state.model_dump(mode="json", exclude={"attempt_id"}), sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def confirmation_states_are_covered(selected: list[SweepState], confirmation: list[SweepState]) -> bool:
    return bool(confirmation) and {model_state_digest(state) for state in confirmation} <= {
        model_state_digest(state) for state in selected
    }


def overlapping_sampling_streams(
    selected: list[SamplingProvenance],
    confirmation: list[SamplingProvenance],
) -> list[str]:
    streams = {(draw.request_seed, draw.prompt_tokens_sha256) for draw in selected}
    requests = {(draw.request_id, draw.request_seed) for draw in selected}
    return sorted(
        {
            record_digest(draw)
            for draw in confirmation
            if (
                (draw.request_seed, draw.prompt_tokens_sha256) in streams
                or (draw.request_id, draw.request_seed) in requests
            )
        }
    )


def confirm_projection_width(
    selection: WidthSelectionReceipt,
    selection_evidence: list[WidthStateEvidence],
    confirmation_plan: WidthSelectionPlan,
    confirmation_evidence: list[WidthStateEvidence],
) -> WidthConfirmationReceipt:
    if select_projection_width(selection.plan, selection_evidence) != selection:
        raise ValueError("Selection receipt differs from independent replay before confirmation")
    width = selection.selected_width
    if width is None or selection.status != "passed":
        raise ValueError("Confirmation requires a recomputed passing selection")
    if (
        confirmation_plan.prior_selection_sha256 != record_digest(selection)
        or confirmation_plan.candidate_widths != [width]
        or confirmation_plan.maximal_projection != selection.plan.maximal_projection
        or confirmation_plan.ordered_coordinates.sha256 != selection.plan.ordered_coordinates.sha256
        or confirmation_plan.policy.sha256 != selection.plan.policy.sha256
        or confirmation_plan.source_sha256 != selection.plan.source_sha256
        or confirmation_plan.accepted_capture_source_sha256 != selection.plan.accepted_capture_source_sha256
    ):
        raise ValueError(
            "Confirmation must bind the original selection and preserve its prefix, normalization, policy and implementation"
        )
    confirmation = _evaluate_projection_width(
        confirmation_plan, confirmation_evidence, requires_selection_state_coverage=False
    )
    covered = confirmation_states_are_covered(
        [item.state for item in selection.states], [item.state for item in confirmation.states]
    )
    missing = [] if covered else ["confirmation_at_registered_selected_states"]
    overlap = overlapping_sampling_streams(selection.sampling_provenance, confirmation.sampling_provenance)
    return WidthConfirmationReceipt(
        selection_sha256=record_digest(selection),
        confirmation=confirmation,
        overlapping_request_streams=overlap,
        status="failed" if overlap else _status([confirmation.status], bool(missing)),
        missing=missing,
    )


def verify_projection_selection(path: Path) -> WidthSelectionReceipt:
    saved = WidthSelectionReceipt.model_validate_json(path.read_bytes())
    replayed = select_projection_width(saved.plan, load_width_evidence(saved.plan, saved.evidence_files))
    if saved != replayed:
        raise ValueError("Persisted projection selection differs from replay of its original files")
    return saved


def verify_projection_confirmation(selection_path: Path, confirmation_path: Path) -> WidthConfirmationReceipt:
    selection = verify_projection_selection(selection_path)
    saved = WidthConfirmationReceipt.model_validate_json(confirmation_path.read_bytes())
    replayed = confirm_projection_width(
        selection,
        load_width_evidence(selection.plan, selection.evidence_files),
        saved.confirmation.plan,
        load_width_evidence(saved.confirmation.plan, saved.confirmation.evidence_files),
    )
    if saved != replayed:
        raise ValueError("Persisted projection confirmation differs from replay of its original files")
    return saved
