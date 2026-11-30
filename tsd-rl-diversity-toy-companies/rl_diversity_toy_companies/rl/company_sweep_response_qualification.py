"""Bound aggregate response controls; never an admission decision."""

from __future__ import annotations

import hashlib
import random
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from math import fsum, isfinite, sqrt
from pathlib import Path
from typing import Literal, cast

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    CompanySweepArchive,
    read_company_sweep_archive,
    save_request_payload,
)
from rl_diversity_toy_companies.rl.company_sweep_collector import (
    CollectionScalars,
    CompanySweepCollector,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    CoordinateBasis,
    InputManifest,
    SweepRecord,
    SweepRow,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_numerics import (
    Component,
    GroupForces,
    ReceiverWeights,
    ResponseAccounting,
    ScalarResponse,
    direct_dot,
    fp_rounding_bound,
    prepare_receiver_weights,
    prepare_training_forces,
)
from rl_diversity_toy_companies.rl.company_sweep_runtime import configuration_digest
from rl_diversity_toy_companies.rl.grpo import GRPOSequenceExample, compute_grpo_loss
from rl_diversity_toy_companies.rl.per_rollout_gradients import lora_layer_name
from rl_diversity_toy_companies.rl.utils import sha256_file

ProjectionAcceptanceMode = Literal["strict_calibrated", "direct_results_with_sketch_diagnostics"]
ResponseAcceptanceMode = Literal["exhaustive_native", "bounded_same_pass_with_unquantified_response_error"]


def load_projection_acceptance_mode(policy_path: Path) -> ProjectionAcceptanceMode:
    projection = load_yaml(policy_path)["projection"]
    # Policies recorded before this choice retain their original strict interpretation.
    return TypeAdapter(ProjectionAcceptanceMode).validate_python(
        projection["acceptance_mode"] if "acceptance_mode" in projection else "strict_calibrated"  # noqa: SIM401
    )


def load_response_acceptance_mode(policy_path: Path) -> ResponseAcceptanceMode:
    numerical = load_yaml(policy_path)["numerical"]
    # A historical policy lacking this explicit waiver still requires exhaustive native evidence.
    return TypeAdapter(ResponseAcceptanceMode).validate_python(
        numerical["response_acceptance_mode"] if "response_acceptance_mode" in numerical else "exhaustive_native"  # noqa: SIM401
    )


class ResponseReceiver(SweepRecord):
    convention: Literal["fresh_probability", "fresh_legacy_centered", "historical_fixed"]
    company: str


class ResponseForce(SweepRecord):
    group: str
    company: str
    event: str
    component: Component


class ResponseControl(SweepRecord):
    receiver: ResponseReceiver
    terms: list[ResponseForce] = Field(min_length=1)
    aggregation: str


class ResponseBinding(SweepRecord):
    state: SweepState
    basis_sha256: str
    projection_sha256: str
    readout_collection_sha256: str
    readout_manifest_sha256: str
    train_collection_sha256: str | None
    train_manifest_sha256: str | None
    policy_sha256: str


class ResponseCaptureOmission(SweepRecord):
    binding: ResponseBinding
    reference_roster_sha256: str
    helper_source_sha256: str
    response_acceptance_mode: Literal["bounded_same_pass_with_unquantified_response_error"] = (
        "bounded_same_pass_with_unquantified_response_error"
    )
    capture_status: Literal["omitted_by_explicit_policy"] = "omitted_by_explicit_policy"
    component_native_error_status: Literal["unquantified"] = "unquantified"
    scope: str = (
        "Exhaustive separate native component captures and repeats are omitted. Registered same-pass controls remain "
        "required. Upstream reconstruction, receiver accumulation, native-repeat and native-bridge errors outside "
        "those controls are unquantified; complete finite archived outputs do not bound native response accuracy."
    )


class ResponseOperands(SweepRecord):
    """Receiver index first; every entry is a raw dot, before learning rate."""

    native_00: float
    native_01: float
    native_10: float
    native_11: float
    reconstructed_receiver_native_force: float
    native_receiver_reconstructed_force: float
    reconstructed_both: float


class FixedResponseOperands(SweepRecord):
    native_source_0: float
    native_source_1: float
    reconstructed_source: float


class HistoricalReceiverSource(SweepRecord):
    configuration_sha256: str
    input_manifest_sha256: str
    source_path: Path
    source_sha256: str
    size_bytes: int
    basis_sha256: str
    projection_sha256: str


class FixedReceiverIdentity(SweepRecord):
    source: HistoricalReceiverSource
    consumed_float32_vector_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    archived_sketch_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    projection_check: Literal["bitwise_equal_unchanged_map_float32_storage"]
    interpretation: Literal["historical_fixed_linear_functional"] = "historical_fixed_linear_functional"


class ResponseEvidence(SweepRecord):
    binding_sha256: str
    control_sha256: str
    receiver_objective_sha256: str
    force_objective_sha256: str
    receiver_capture_ids: list[str] = Field(max_length=2)
    force_capture_ids: list[str] = Field(min_length=2, max_length=2)
    operands: ResponseOperands | FixedResponseOperands
    fixed_receiver: FixedReceiverIdentity | None = None
    elapsed_seconds: float = Field(ge=0)
    elapsed_seconds_scope: Literal["per_force_capture", "force_native_and_evidence_after_shared_reconstruction"] = (
        "per_force_capture"
    )
    shared_reconstruction_sha256: str | None = None
    helper_source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    reference_roster_sha256: str | None = None
    receiver_reconstruction: list[GradientReconstruction] | None = None
    force_reconstruction: list[GradientReconstruction] | None = None


class GradientError(SweepRecord):
    native_norm: float = Field(ge=0)
    difference_norm: float = Field(ge=0)
    relative_l2: float | None
    passed: bool | None
    zero_reference: Literal["analytically_masked", "active_zero", "unclassified"] = "unclassified"


class GradientReconstruction(SweepRecord):
    native_capture_id: str
    total: GradientError
    parameters: dict[str, GradientError]
    relative_l2_limit: float = Field(gt=0)
    convention: str


def _gradient_error(
    native_norm: float,
    difference_norm: float,
    limit: float,
    zero_reference: Literal["analytically_masked", "active_zero", "unclassified"],
) -> GradientError:
    relative = difference_norm / native_norm if native_norm else None
    passed = relative <= limit if relative is not None else True if difference_norm == 0 else None
    if zero_reference == "analytically_masked":
        passed = native_norm == 0 and difference_norm == 0
    return GradientError(
        native_norm=native_norm,
        difference_norm=difference_norm,
        relative_l2=relative,
        passed=passed,
        zero_reference=zero_reference,
    )


def check_gradient_reconstruction(
    native: torch.Tensor,
    reconstructed: torch.Tensor,
    *,
    basis: CoordinateBasis,
    reconstructed_scale: float,
    relative_l2_limit: float,
    native_capture_id: str,
    convention: str,
    analytically_zero_parameters: set[str] | None = None,
) -> GradientReconstruction:
    if native.shape != (basis.dimension,) or reconstructed.shape != native.shape:
        raise ValueError("Native aggregate norm checks require the exact full coordinate basis")
    if not isfinite(relative_l2_limit) or relative_l2_limit <= 0 or not isfinite(reconstructed_scale):
        raise ValueError("Gradient comparison requires an explicit finite limit and scale")
    masked = set() if analytically_zero_parameters is None else analytically_zero_parameters
    if masked - {parameter.name for parameter in basis.parameters}:
        raise ValueError("Analytical zero proof contains a foreign parameter")
    parameters = {}
    native_squares, difference_squares = [], []
    for parameter in basis.parameters:
        local_native, local_error = [], []
        stop = parameter.offset + parameter.numel
        for start in range(parameter.offset, stop, 1_048_576):
            end = min(start + 1_048_576, stop)
            left = native[start:end].to(dtype=torch.float64, copy=True)
            right = reconstructed[start:end].to(dtype=torch.float64, copy=True)
            if not torch.isfinite(left).all() or not torch.isfinite(right).all():
                raise ValueError("Gradient comparison contains non-finite coordinates")
            local_native.append(torch.dot(left, left).item())
            left.add_(right, alpha=-reconstructed_scale)
            local_error.append(torch.dot(left, left).item())
        native_square, difference_square = fsum(local_native), fsum(local_error)
        native_squares.append(native_square)
        difference_squares.append(difference_square)
        parameters[parameter.name] = _gradient_error(
            sqrt(native_square),
            sqrt(difference_square),
            relative_l2_limit,
            "analytically_masked" if parameter.name in masked else "unclassified",
        )
    return GradientReconstruction(
        native_capture_id=native_capture_id,
        total=_gradient_error(
            sqrt(fsum(native_squares)),
            sqrt(fsum(difference_squares)),
            relative_l2_limit,
            "analytically_masked" if len(masked) == len(basis.parameters) else "unclassified",
        ),
        parameters=parameters,
        relative_l2_limit=relative_l2_limit,
        convention=convention,
    )


class ResponseErrors(SweepRecord):
    native_repeat: float = Field(ge=0)
    reconstruction: float = Field(ge=0)
    projection: float = Field(ge=0)
    native_bridge: float = Field(default=0, ge=0)
    scalar_rounding: float = Field(default=0, ge=0)
    combined: float = Field(ge=0)


class NativeBridge(SweepRecord):
    source_evidence_sha256: list[str]
    target_control_sha256: str
    target_evidence_sha256: str
    receiver_capture_ids: list[str]
    fixed_receiver_sha256: str | None = None
    leaf_native_response: float
    target_native_response: float
    absolute_difference: float = Field(ge=0)
    scalar_rounding_bound: float = Field(ge=0)


class WidthResponse(SweepRecord):
    control_sha256: str
    sketch_dimension: int
    direct_response: float | None
    sketch_response: float | None
    native_reference_response: float | None
    reference_kind: Literal["independently_weighted_native", "sum_of_leaf_native"]
    reference_evidence_sha256: list[str]
    native_bridge: NativeBridge | None
    errors: ResponseErrors | None
    projection_error: float | None
    missing: list[str]
    status: Literal["passed", "failed", "unresolved"]
    direct_status: Literal["passed", "failed", "unresolved"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    direct_error: float | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    direct_missing: list[str] | None = Field(default=None, exclude_if=lambda value: value is None)
    sketch_minus_direct: float | None = Field(default=None, exclude_if=lambda value: value is None)
    projection_status: Literal["passed", "failed", "unresolved"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    bounded_status: Literal["passed", "failed", "unresolved"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    bounded_missing: list[str] | None = Field(default=None, exclude_if=lambda value: value is None)
    component_native_error_status: Literal["unquantified"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


def response_admission_status(
    result: WidthResponse,
    acceptance_mode: ProjectionAcceptanceMode,
    response_acceptance_mode: ResponseAcceptanceMode = "exhaustive_native",
) -> Literal["passed", "failed", "unresolved"]:
    TypeAdapter(ProjectionAcceptanceMode).validate_python(acceptance_mode)
    TypeAdapter(ResponseAcceptanceMode).validate_python(response_acceptance_mode)
    if response_acceptance_mode == "bounded_same_pass_with_unquantified_response_error":
        if acceptance_mode != "direct_results_with_sketch_diagnostics":
            raise ValueError("Bounded response acceptance requires the direct-results projection policy")
        if (
            result.bounded_status is None
            or result.bounded_missing is None
            or result.component_native_error_status != "unquantified"
        ):
            raise ValueError("Bounded admission requires explicit finite-output and unquantified-error assessments")
        return result.bounded_status
    if acceptance_mode == "strict_calibrated":
        return result.status
    if result.direct_status is None:
        raise ValueError("Direct-results admission requires an explicit direct-response assessment")
    return result.direct_status


def assess_bounded_response(result: WidthResponse, archived_missing: list[str]) -> WidthResponse:
    missing = list(archived_missing)
    nonfinite = []
    for name, value in (
        ("direct_response", result.direct_response),
        ("sketch_response", result.sketch_response),
        ("projection_error", result.projection_error),
        ("sketch_minus_direct", result.sketch_minus_direct),
    ):
        if value is None:
            missing.append(name)
        elif not isfinite(value):
            nonfinite.append(f"nonfinite/{name}")
    return result.model_copy(
        update={
            "bounded_status": "failed" if nonfinite else "unresolved" if missing else "passed",
            "bounded_missing": list(dict.fromkeys([*missing, *nonfinite])),
            "component_native_error_status": "unquantified",
        }
    )


def assess_direct_response(
    result: WidthResponse,
    *,
    response_error_ceiling: float,
    has_native_failure: bool,
    dependencies: list[WidthResponse],
) -> WidthResponse:
    if not isfinite(response_error_ceiling) or response_error_ceiling <= 0:
        raise ValueError("Direct-response assessment requires a finite positive error ceiling")
    missing = list(result.missing)
    for dependency in dependencies:
        if dependency.direct_missing is None:
            raise ValueError("Direct-response propagation requires assessed original constituents")
        missing.extend(dependency.direct_missing)
    errors = result.errors
    direct_error = (
        None
        if errors is None
        else fsum((errors.native_repeat, errors.reconstruction, errors.native_bridge, errors.scalar_rounding))
    )
    if direct_error is None:
        missing.append("direct_response_error_budget")
    if result.direct_response is None:
        missing.append("direct_response_scalar")
    failed = (
        has_native_failure
        or any(
            response_admission_status(item, "direct_results_with_sketch_diagnostics") == "failed"
            for item in dependencies
        )
        or (direct_error is not None and direct_error > response_error_ceiling)
    )
    return result.model_copy(
        update={
            "direct_status": "failed" if failed else "unresolved" if missing else "passed",
            "direct_error": direct_error,
            "direct_missing": list(dict.fromkeys(missing)),
            "sketch_minus_direct": None
            if result.sketch_response is None or result.direct_response is None
            else result.sketch_response - result.direct_response,
            "projection_status": "unresolved"
            if result.projection_error is None
            else "failed"
            if result.projection_error > response_error_ceiling
            else "passed",
        }
    )


class ResponseQualification(SweepRecord):
    binding: ResponseBinding
    controls: list[ResponseControl]
    candidate_widths: list[int]
    response_error_ceiling: float
    accepted_capture_source_sha256: list[str]
    evidence: list[ResponseEvidence]
    historical_source: HistoricalReceiverSource | None = None
    evidence_sha256: dict[str, str]
    reference_roster_sha256: str
    reference_rule: Literal["leaf_sums_with_native_total_bridges_v1"] = "leaf_sums_with_native_total_bridges_v1"
    results: list[WidthResponse]
    smallest_passing_width: int | None
    unresolved: list[str]
    production_admitted: Literal[False] = False
    acceptance_mode: ProjectionAcceptanceMode = Field(
        default="strict_calibrated", exclude_if=lambda value: value == "strict_calibrated"
    )
    response_acceptance_mode: ResponseAcceptanceMode = Field(
        default="exhaustive_native", exclude_if=lambda value: value == "exhaustive_native"
    )
    native_capture_omission: ResponseCaptureOmission | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class ResponseInputs(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    binding: ResponseBinding
    readout: CompanySweepArchive = Field(exclude=True)
    train: CompanySweepArchive | None = Field(exclude=True)
    learning_rate: float | None
    response_error_ceiling: float
    reconstruction_relative_l2_max: float
    controls: list[ResponseControl]
    entries: dict[str, ScalarResponse]
    historical_source: HistoricalReceiverSource | None = None
    historical_reference_path: Path | None = Field(default=None, exclude=True)
    native_variation_policy: Literal["strict", "reported_for_selected_native_bf16"] = Field(
        default="strict", exclude_if=lambda value: value == "strict"
    )
    has_native_bf16_configuration: bool = Field(default=False, exclude_if=lambda value: not value)
    acceptance_mode: ProjectionAcceptanceMode = Field(
        default="strict_calibrated", exclude_if=lambda value: value == "strict_calibrated"
    )
    response_acceptance_mode: ResponseAcceptanceMode = Field(
        default="exhaustive_native", exclude_if=lambda value: value == "exhaustive_native"
    )


def selected_response_width(result: ResponseQualification) -> int | None:
    if result.acceptance_mode == "strict_calibrated" and result.response_acceptance_mode == "exhaustive_native":
        return result.smallest_passing_width
    if not result.candidate_widths:
        raise ValueError("Direct-results selection requires registered candidate widths")
    width = max(result.candidate_widths)
    rows = [row for row in result.results if row.sketch_dimension == width]
    expected = {record_digest(control) for control in result.controls}
    if not expected or {row.control_sha256 for row in rows} != expected or len(rows) != len(expected):
        return None
    return (
        width
        if all(
            response_admission_status(row, result.acceptance_mode, result.response_acceptance_mode) == "passed"
            for row in rows
        )
        else None
    )


def _entry_key(receiver: ResponseReceiver, force: ResponseForce) -> str:
    return record_digest(ResponseControl(receiver=receiver, terms=[force], aggregation="original_group"))


class ResponseReferenceRoster(SweepRecord):
    binding: ResponseBinding
    controls: list[ResponseControl]
    historical_source: HistoricalReceiverSource | None = None
    rule: Literal["leaf_sums_with_native_total_bridges_v1"] = "leaf_sums_with_native_total_bridges_v1"


def response_reference_roster(inputs: ResponseInputs) -> ResponseReferenceRoster:
    return ResponseReferenceRoster(
        binding=inputs.binding, controls=inputs.controls, historical_source=inputs.historical_source
    )


def response_capture_omission(inputs: ResponseInputs) -> ResponseCaptureOmission:
    if (
        inputs.response_acceptance_mode != "bounded_same_pass_with_unquantified_response_error"
        or inputs.acceptance_mode != "direct_results_with_sketch_diagnostics"
    ):
        raise ValueError("Capture omission requires the explicit bounded direct-results policy")
    return ResponseCaptureOmission(
        binding=inputs.binding,
        reference_roster_sha256=record_digest(response_reference_roster(inputs)),
        helper_source_sha256=sha256_file(Path(__file__)),
    )


def response_control_roster(train_rows: list[SweepRow], readout_rows: list[SweepRow]) -> list[ResponseControl]:
    receivers = [
        ResponseReceiver(convention=convention, company=company)
        for convention in ("fresh_probability", "fresh_legacy_centered")
        for company in [*[plan.company for plan in prepare_receiver_weights(readout_rows)], "pooled"]
    ]
    receivers.append(ResponseReceiver(convention="historical_fixed", company="pooled"))
    templates: dict[str, list[ResponseForce]] = {}
    for plan in prepare_training_forces(train_rows):
        for channel in plan.channels:
            term = ResponseForce(
                group=plan.group_id, company=plan.company, event=channel.event, component=channel.component
            )
            templates[f"original_group/{plan.group_id}/{channel.event}/{channel.component}"] = [term]
            for key in (
                f"sum_groups/{channel.event}/{channel.component}",
                *(
                    [f"sum_S_C/{plan.group_id}/{channel.event}", f"sum_groups_S_C/{channel.event}"]
                    if channel.component != "T"
                    else []
                ),
                *(
                    [f"sum_rewards/{plan.group_id}/{channel.component}", f"sum_groups_rewards/{channel.component}"]
                    if channel.event != "total"
                    else []
                ),
                *(
                    [f"sum_rewards_S_C/{plan.group_id}", "sum_groups_rewards_S_C"]
                    if channel.event != "total" and channel.component != "T"
                    else []
                ),
            ):
                if key not in templates:
                    templates[key] = []
                templates[key].append(term)
    return [
        ResponseControl(receiver=receiver, terms=terms, aggregation=key.split("/", maxsplit=1)[0])
        for receiver in receivers
        for key, terms in templates.items()
    ]


def load_response_inputs(collection_root: Path, policy_path: Path) -> ResponseInputs:
    if not (collection_root / "full_readout" / "complete.yaml").is_file():
        raise ValueError("Response qualification requires a closed full-readout archive")
    readout = read_company_sweep_archive(collection_root / "full_readout")
    state = readout.spec.state
    if state.phase != "terminal" and not (collection_root / "train" / "complete.yaml").is_file():
        raise ValueError("Response qualification requires a closed training archive")
    train = None if state.phase == "terminal" else read_company_sweep_archive(collection_root / "train")
    if readout.spec.role != "full_readout":
        raise ValueError("Receiver archive has the wrong role")
    if train is not None and (
        train.spec.state != state
        or train.spec.basis != readout.spec.basis
        or train.spec.projection != readout.spec.projection
        or train.spec.role != "train"
    ):
        raise ValueError("Response archives disagree on state, basis, projection or role")
    if readout.spec.selected_count != readout.spec.requested_count or (
        train is not None and train.spec.selected_count != train.spec.requested_count
    ):
        raise ValueError("Response qualification requires complete original collections")
    receiver_scalars = CollectionScalars.model_validate(readout.read_scalars().payload)
    if TypeAdapter(list[ReceiverWeights]).validate_python(
        receiver_scalars.data["receiver_plans"]
    ) != prepare_receiver_weights(readout.spec.rows):
        raise ValueError("Archived receiver coefficients differ from the original panel")
    policy = load_yaml(policy_path)
    samples_per_prompt = policy["fixed_full_readout"]["samples_per_prompt"]
    if any(len(plan.row_ids) != samples_per_prompt for plan in prepare_receiver_weights(readout.spec.rows)):
        raise ValueError("Receiver row counts differ from the bound full-readout policy")
    ceiling = TypeAdapter(float).validate_python(policy["numerical"]["response_error_ceiling"]["value"])
    if not isfinite(ceiling) or ceiling <= 0:
        raise ValueError("Response policy requires a finite positive ceiling")
    scalar = None if train is None else CollectionScalars.model_validate(train.read_scalars().payload)
    learning_rate = None if scalar is None else TypeAdapter(float).validate_python(scalar.data["learning_rate"])
    if learning_rate is not None and (not isfinite(learning_rate) or learning_rate < 0):
        raise ValueError("Response learning rate must be finite and nonnegative")
    entries = {}
    if scalar is not None:
        assert train is not None
        assert learning_rate is not None
        if TypeAdapter(list[GroupForces]).validate_python(scalar.data["force_plans"]) != prepare_training_forces(
            train.spec.rows
        ):
            raise ValueError("Archived force coefficients differ from the original groups")
        for group in TypeAdapter(list[ResponseAccounting]).validate_python(scalar.data["responses"]):
            for entry in group.entries:
                receiver = ResponseReceiver.model_validate(
                    {"convention": entry.receiver, "company": entry.receiver_company}
                )
                force = ResponseForce(
                    group=entry.source_group, company=entry.source_company, event=entry.event, component=entry.component
                )
                key = _entry_key(receiver, force)
                if key in entries:
                    raise ValueError("Duplicate archived scalar response")
                if entry.first_order_probability_response != learning_rate * entry.force_contraction:
                    raise ValueError("Archived response normalization differs from the declared learning rate")
                entries[key] = entry
    controls = response_control_roster([] if train is None else train.spec.rows, readout.spec.rows)
    expected = {record_digest(control) for control in controls if control.aggregation == "original_group"}
    if set(entries) - expected:
        raise ValueError("Archived response has a foreign target")
    return ResponseInputs(
        binding=ResponseBinding(
            state=state,
            basis_sha256=record_digest(readout.spec.basis),
            projection_sha256=record_digest(readout.spec.projection),
            readout_collection_sha256=readout.collection_sha256,
            readout_manifest_sha256=sha256_file(readout.root / "complete.yaml"),
            train_collection_sha256=None if train is None else train.collection_sha256,
            train_manifest_sha256=None if train is None else sha256_file(train.root / "complete.yaml"),
            policy_sha256=sha256_file(policy_path),
        ),
        readout=readout,
        train=train,
        learning_rate=learning_rate,
        response_error_ceiling=ceiling,
        reconstruction_relative_l2_max=policy["numerical"]["reconstructed_gradient_relative_l2_max"],
        controls=controls,
        entries=entries,
        # Frozen policies preceding the explicit BF16 decision retain their strict interpretation.
        native_variation_policy=policy["numerical"]["update_preservation"]["native_variation"]  # noqa: SIM401
        if "native_variation" in policy["numerical"]["update_preservation"]
        else "strict",
        acceptance_mode=load_projection_acceptance_mode(policy_path),
        response_acceptance_mode=load_response_acceptance_mode(policy_path),
    )


def bind_historical_response_inputs(
    inputs: ResponseInputs,
    *,
    configuration_path: Path,
    input_manifest_path: Path,
    local_reference_path: Path,
) -> ResponseInputs:
    # The trainer also loads these controls for campaign qualification.
    from rl_diversity_toy_companies.rl.train import load_training_configuration

    config = load_training_configuration(configuration_path)
    options = config.company_sweep
    if options is None or configuration_digest(config) != inputs.binding.state.configuration_sha256:
        raise ValueError("Historical receiver configuration differs from the retained response state")
    if sha256_file(input_manifest_path) != options.input_manifest_sha256:
        raise ValueError("Historical receiver input manifest differs from the selected configuration")
    manifest = InputManifest.model_validate(load_yaml(input_manifest_path))
    references = [entry for entry in manifest.files if entry.role == "historical_reference"]
    if len(references) != 1:
        raise ValueError("Historical receiver requires exactly one bound input payload")
    reference = references[0]
    if (
        reference.path.absolute() != options.historical_reference_path.absolute()
        or reference.sha256 != options.historical_reference_sha256
        or local_reference_path.stat().st_size != reference.size_bytes
        or sha256_file(local_reference_path) != reference.sha256
    ):
        raise ValueError("Historical receiver path or bytes differ from the selected input manifest")
    source = HistoricalReceiverSource(
        configuration_sha256=inputs.binding.state.configuration_sha256,
        input_manifest_sha256=options.input_manifest_sha256,
        source_path=reference.path,
        source_sha256=reference.sha256,
        size_bytes=reference.size_bytes,
        basis_sha256=inputs.binding.basis_sha256,
        projection_sha256=inputs.binding.projection_sha256,
    )
    return inputs.model_copy(
        update={
            "historical_source": source,
            "historical_reference_path": local_reference_path,
            "has_native_bf16_configuration": options.trainer_runtime == "native"
            and inputs.native_variation_policy == "reported_for_selected_native_bf16",
        }
    )


def historical_receiver_coordinates(layers: dict[str, torch.Tensor], basis: CoordinateBasis) -> torch.Tensor:
    offsets: dict[str, int] = {}
    pieces = []
    for coordinate in basis.parameters:
        layer = lora_layer_name(coordinate.name)
        if layer not in layers or layers[layer].ndim != 1:
            raise ValueError("Historical receiver has missing or non-flat layer coordinates")
        offset = offsets.setdefault(layer, 0)
        piece = layers[layer][offset : offset + coordinate.numel]
        if piece.numel() != coordinate.numel:
            raise ValueError("Historical receiver layer is shorter than the exact ordered basis")
        pieces.append(piece.detach().float().cpu())
        offsets[layer] = offset + coordinate.numel
    if set(offsets) != set(layers) or any(count != layers[layer].numel() for layer, count in offsets.items()):
        raise ValueError("Historical receiver layer ordering/shape mismatch")
    vector = torch.cat(pieces)
    if not torch.isfinite(vector).all():
        raise ValueError("Historical receiver contains non-finite coordinates")
    return vector


def _tensor_sha256(vector: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for start in range(0, vector.numel(), 1_048_576):
        digest.update(vector[start : start + 1_048_576].contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def nested_response_dot(receiver: torch.Tensor, force: torch.Tensor, *, width: int, maximum_width: int) -> float:
    if receiver.shape != (maximum_width,) or force.shape != receiver.shape or not 0 < width <= maximum_width:
        raise ValueError("Nested response requires actual maximal-width operands and an available prefix")
    return direct_dot(receiver[:width], force[:width]) * maximum_width / width


def response_error_budget(
    operands: ResponseOperands | FixedResponseOperands,
    *,
    direct_contraction: float,
    projection_error: float,
    learning_rate: float,
) -> ResponseErrors:
    if not all(isfinite(value) for value in (direct_contraction, projection_error, learning_rate)):
        raise ValueError("Response errors require finite scalars")
    if projection_error < 0 or learning_rate < 0:
        raise ValueError("Response errors and learning rate cannot be negative")
    if isinstance(operands, FixedResponseOperands):
        repeat = learning_rate * abs(operands.native_source_0 - operands.native_source_1)
        reconstruction = learning_rate * (
            abs(operands.reconstructed_source - operands.native_source_0)
            + abs(operands.reconstructed_source - direct_contraction)
        )
        return ResponseErrors(
            native_repeat=repeat,
            reconstruction=reconstruction,
            projection=projection_error,
            combined=fsum((repeat, reconstruction, projection_error)),
        )
    native = [[operands.native_00, operands.native_01], [operands.native_10, operands.native_11]]
    repeat = max(
        max(
            abs(native[a][b] - native[a][d]) + abs(native[a][d] - native[c][d]),
            abs(native[a][b] - native[c][b]) + abs(native[c][b] - native[c][d]),
        )
        for a in range(2)
        for b in range(2)
        for c in range(2)
        for d in range(2)
    )
    reconstruction = max(
        abs(operands.reconstructed_both - mixed) + abs(mixed - operands.native_00)
        for mixed in (operands.reconstructed_receiver_native_force, operands.native_receiver_reconstructed_force)
    ) + abs(operands.reconstructed_both - direct_contraction)
    return ResponseErrors(
        native_repeat=learning_rate * repeat,
        reconstruction=learning_rate * reconstruction,
        projection=projection_error,
        combined=fsum((learning_rate * repeat, learning_rate * reconstruction, projection_error)),
    )


def summed_response_error_budget(aggregate: ResponseErrors, constituents: list[ResponseErrors]) -> ResponseErrors:
    if not constituents:
        raise ValueError("A summed response requires explicit constituent error budgets")
    native = max(aggregate.native_repeat, fsum(item.native_repeat for item in constituents))
    reconstruction = max(aggregate.reconstruction, fsum(item.reconstruction for item in constituents))
    projection = max(aggregate.projection, fsum(item.projection for item in constituents))
    bridge = max(aggregate.native_bridge, fsum(item.native_bridge for item in constituents))
    rounding = max(aggregate.scalar_rounding, fsum(item.scalar_rounding for item in constituents))
    return ResponseErrors(
        native_repeat=native,
        reconstruction=reconstruction,
        projection=projection,
        native_bridge=bridge,
        scalar_rounding=rounding,
        combined=fsum((native, reconstruction, projection, bridge, rounding)),
    )


def requires_native_response(control: ResponseControl) -> bool:
    return control.aggregation == "original_group" or (
        control.aggregation == "sum_groups"
        and all(term.event == "total" and term.component == "T" for term in control.terms)
    )


def response_bridge_target(control: ResponseControl, roster: list[ResponseControl]) -> str | None:
    first = control.terms[0]
    if control.aggregation in ("sum_S_C", "sum_rewards", "sum_rewards_S_C"):
        target = ResponseForce(
            group=first.group,
            company=first.company,
            event=first.event if control.aggregation == "sum_S_C" else "total",
            component=first.component if control.aggregation == "sum_rewards" else "T",
        )
        return _entry_key(control.receiver, target)
    full_total = (
        (
            control.aggregation == "sum_groups"
            and all(term.event == "total" and term.component == "T" for term in control.terms)
        )
        or (control.aggregation == "sum_groups_S_C" and all(term.event == "total" for term in control.terms))
        or (control.aggregation == "sum_groups_rewards" and all(term.component == "T" for term in control.terms))
        or control.aggregation == "sum_groups_rewards_S_C"
    )
    if not full_total:
        return None
    candidates = [
        item
        for item in roster
        if item.receiver == control.receiver and item.aggregation == "sum_groups" and requires_native_response(item)
    ]
    if len(candidates) != 1:
        raise ValueError("Reference roster must identify exactly one complete native training force per receiver")
    return record_digest(candidates[0])


class CalibratedNativeResponse(SweepRecord):
    evidence: ResponseEvidence
    errors: ResponseErrors
    status: Literal["passed", "failed", "unresolved"]


def _native_reference_dot(evidence: ResponseEvidence) -> float:
    if isinstance(evidence.operands, FixedResponseOperands):
        return evidence.operands.native_source_0
    return evidence.operands.native_00


class PropagatedResponse(SweepRecord):
    errors: ResponseErrors | None
    native_reference_response: float | None
    evidence_sha256: list[str]
    bridge: NativeBridge | None
    missing: list[str]
    has_failure: bool


def propagate_response_sum(
    leaves: list[CalibratedNativeResponse | None],
    *,
    native_target: CalibratedNativeResponse | None,
    target_control_sha256: str | None,
    learning_rate: float,
) -> PropagatedResponse:
    if not leaves or learning_rate < 0 or not isfinite(learning_rate):
        raise ValueError("A propagated response requires explicit leaves and a finite nonnegative learning rate")
    present = [leaf for leaf in leaves if leaf is not None]
    missing = []
    if len(present) != len(leaves):
        missing.append("constituent_native_calibration")
    if any(leaf.status == "unresolved" for leaf in present):
        missing.append("unresolved_constituent_calibration")
    if target_control_sha256 is not None and native_target is None:
        missing.append(f"independent_native_bridge_target/{target_control_sha256}")
    if native_target is not None and native_target.status == "unresolved":
        missing.append("unresolved_native_bridge_target")
    operands = [leaf.evidence for leaf in present] + ([] if native_target is None else [native_target.evidence])
    if operands and any(
        (item.receiver_capture_ids, item.receiver_objective_sha256, item.fixed_receiver)
        != (operands[0].receiver_capture_ids, operands[0].receiver_objective_sha256, operands[0].fixed_receiver)
        for item in operands
    ):
        missing.append("identical_receiver_captures_required")
    has_failure = any(leaf.status == "failed" for leaf in present) or (
        native_target is not None and native_target.status == "failed"
    )
    identities = [record_digest(leaf.evidence) for leaf in present]
    if missing:
        return PropagatedResponse(
            errors=None,
            native_reference_response=None,
            evidence_sha256=identities,
            bridge=None,
            missing=missing,
            has_failure=has_failure,
        )
    native_values = [_native_reference_dot(leaf.evidence) for leaf in present]
    native_response = learning_rate * fsum(native_values)
    native = fsum(leaf.errors.native_repeat for leaf in present)
    reconstruction = fsum(leaf.errors.reconstruction for leaf in present)
    projection = fsum(leaf.errors.projection for leaf in present)
    absolute = learning_rate * fsum(abs(value) for value in native_values)
    rounding = fsum(leaf.errors.scalar_rounding for leaf in present) + fp_rounding_bound(
        absolute, 4 * len(present) + 4, dtype=torch.float64
    )
    bridge = None
    bridge_error = fsum(leaf.errors.native_bridge for leaf in present)
    if native_target is not None:
        if native_target.evidence.control_sha256 != target_control_sha256:
            raise ValueError("Native bridge has a different declared target")
        target_response = learning_rate * _native_reference_dot(native_target.evidence)
        bridge_rounding = fp_rounding_bound(absolute + abs(target_response), 4 * len(present) + 8, dtype=torch.float64)
        bridge = NativeBridge(
            source_evidence_sha256=identities,
            target_control_sha256=native_target.evidence.control_sha256,
            target_evidence_sha256=record_digest(native_target.evidence),
            receiver_capture_ids=native_target.evidence.receiver_capture_ids,
            fixed_receiver_sha256=None
            if native_target.evidence.fixed_receiver is None
            else record_digest(native_target.evidence.fixed_receiver),
            leaf_native_response=native_response,
            target_native_response=target_response,
            absolute_difference=abs(native_response - target_response),
            scalar_rounding_bound=bridge_rounding,
        )
        native = max(native, native_target.errors.native_repeat)
        bridge_error += bridge.absolute_difference
        rounding += bridge_rounding
    errors = ResponseErrors(
        native_repeat=native,
        reconstruction=reconstruction,
        projection=projection,
        native_bridge=bridge_error,
        scalar_rounding=rounding,
        combined=fsum((native, reconstruction, projection, bridge_error, rounding)),
    )
    return PropagatedResponse(
        errors=errors,
        native_reference_response=native_response,
        evidence_sha256=identities,
        bridge=bridge,
        missing=[],
        has_failure=has_failure,
    )


class ArchivedResponse(SweepRecord):
    direct_contraction: float | None
    direct_response: float | None
    sketch_response: float | None
    projection_error: float | None
    scalar_rounding: float
    missing: list[str]


def _sum_archived_responses(leaves: list[ArchivedResponse], learning_rate: float) -> ArchivedResponse:
    missing = [reason for leaf in leaves for reason in leaf.missing]
    if missing:
        return ArchivedResponse(
            direct_contraction=None,
            direct_response=None,
            sketch_response=None,
            projection_error=None,
            scalar_rounding=0,
            missing=missing,
        )
    direct = [leaf.direct_contraction for leaf in leaves if leaf.direct_contraction is not None]
    sketches = [leaf.sketch_response for leaf in leaves if leaf.sketch_response is not None]
    if len(direct) != len(leaves) or len(sketches) != len(leaves):
        raise ValueError("Complete archived response is missing a scalar")
    absolute = fsum(abs(value) for value in sketches) + learning_rate * fsum(abs(value) for value in direct)
    return ArchivedResponse(
        direct_contraction=fsum(direct),
        direct_response=learning_rate * fsum(direct),
        sketch_response=fsum(sketches),
        projection_error=fsum(leaf.projection_error for leaf in leaves if leaf.projection_error is not None),
        scalar_rounding=fsum(leaf.scalar_rounding for leaf in leaves)
        + fp_rounding_bound(absolute, 4 * len(leaves) + 4, dtype=torch.float64),
        missing=[],
    )


def _add_scalar_rounding(errors: ResponseErrors, rounding: float) -> ResponseErrors:
    return errors.model_copy(
        update={
            "scalar_rounding": errors.scalar_rounding + rounding,
            "combined": errors.combined + rounding,
        }
    )


def _native_calibration(
    key: str, results: dict[str, WidthResponse], evidence: dict[str, ResponseEvidence]
) -> CalibratedNativeResponse | None:
    if key not in results or key not in evidence or results[key].errors is None:
        return None
    errors = results[key].errors
    assert errors is not None
    return CalibratedNativeResponse(evidence=evidence[key], errors=errors, status=results[key].status)


def validate_native_capture_reuse(evidence: list[ResponseEvidence]) -> None:
    capture_objectives: dict[str, str] = {}
    capture_checks: dict[str, GradientReconstruction] = {}
    capture_dots: dict[tuple[str, str], float] = {}
    for item in evidence:
        if isinstance(item.operands, FixedResponseOperands):
            if (
                item.fixed_receiver is None
                or item.receiver_capture_ids
                or item.receiver_reconstruction is not None
                or len(set(item.force_capture_ids)) != 2
            ):
                raise ValueError("A fixed receiver needs its bound vector and only actual source capture IDs")
            receiver_references = [f"fixed_reference/{record_digest(item.fixed_receiver)}"]
            raw_dots = [(item.operands.native_source_0, item.operands.native_source_1)]
        else:
            if item.fixed_receiver is not None or len(set([*item.receiver_capture_ids, *item.force_capture_ids])) != 4:
                raise ValueError("Native repetitions must identify four separate actual captures")
            receiver_references = item.receiver_capture_ids
            raw_dots = [
                (item.operands.native_00, item.operands.native_01),
                (item.operands.native_10, item.operands.native_11),
            ]
        for receiver_index, values in enumerate(raw_dots):
            for force_index, value in enumerate(values):
                pair = (receiver_references[receiver_index], item.force_capture_ids[force_index])
                if pair in capture_dots and capture_dots[pair] != value:
                    raise ValueError("A reused native capture pair has inconsistent scalar contractions")
                capture_dots[pair] = value
        for objective, capture_ids, checks in (
            (item.receiver_objective_sha256, item.receiver_capture_ids, item.receiver_reconstruction),
            (item.force_objective_sha256, item.force_capture_ids, item.force_reconstruction),
        ):
            for capture_id in capture_ids:
                if capture_id in capture_objectives and capture_objectives[capture_id] != objective:
                    raise ValueError("A native capture identity was reused for a different weighted objective")
                capture_objectives[capture_id] = objective
            if checks is not None:
                for check in checks:
                    if check.native_capture_id in capture_checks and capture_checks[check.native_capture_id] != check:
                        raise ValueError("A reused native capture has inconsistent reconstruction norms")
                    capture_checks[check.native_capture_id] = check


def evaluate_response_widths(
    inputs: ResponseInputs,
    *,
    candidate_widths: list[int],
    evidence: list[ResponseEvidence],
    accepted_capture_source_sha256: list[str],
) -> ResponseQualification:
    TypeAdapter(ResponseAcceptanceMode).validate_python(inputs.response_acceptance_mode)
    if (
        inputs.response_acceptance_mode == "bounded_same_pass_with_unquantified_response_error"
        and inputs.acceptance_mode != "direct_results_with_sketch_diagnostics"
    ):
        raise ValueError("Bounded response acceptance requires the direct-results projection policy")
    if inputs.response_acceptance_mode == "bounded_same_pass_with_unquantified_response_error" and evidence:
        raise ValueError("Bounded capture omission cannot claim that supplied native captures were omitted")
    maximum = inputs.readout.spec.projection.maximum_sketch_dimension
    if inputs.readout.spec.projection.sketch_dimension != maximum:
        raise ValueError("Nested qualification requires the archived maximal map")
    if (
        not candidate_widths
        or len(set(candidate_widths)) != len(candidate_widths)
        or any(not 0 < width <= maximum for width in candidate_widths)
    ):
        raise ValueError("Candidate widths must be distinct available coordinate prefixes")
    indexed = {item.control_sha256: item for item in evidence}
    native_controls = [control for control in inputs.controls if requires_native_response(control)]
    if len(indexed) != len(evidence) or set(indexed) - {record_digest(control) for control in native_controls}:
        raise ValueError("Duplicate, foreign or unregistered independently native response evidence")
    if len(set(accepted_capture_source_sha256)) != len(accepted_capture_source_sha256):
        raise ValueError("Capture source bindings must be unique")
    roster_digest = record_digest(response_reference_roster(inputs))
    for item in evidence:
        if item.helper_source_sha256 not in accepted_capture_source_sha256:
            raise ValueError("Response evidence has an unaccepted capture-helper source")
        if item.binding_sha256 != record_digest(inputs.binding):
            raise ValueError("Response evidence belongs to different archives/state/basis/map/policy")
        if item.reference_roster_sha256 is not None and item.reference_roster_sha256 != roster_digest:
            raise ValueError("Response evidence uses a different preregistered reference rule")
    validate_native_capture_reuse(evidence)
    results = []
    if inputs.train is not None:
        if inputs.learning_rate is None:
            raise ValueError("Training-response archive lacks its learning rate")
        learning_rate = inputs.learning_rate
        receivers = {name: inputs.readout.read_aggregate(name) for name in inputs.readout.aggregate_names}
        forces = {name: inputs.train.read_aggregate(name) for name in inputs.train.aggregate_names}
        for width in sorted(candidate_widths):
            archived: dict[str, ArchivedResponse] = {}
            for control in inputs.controls:
                if control.aggregation != "original_group":
                    continue
                key = record_digest(control)
                term = control.terms[0]
                receiver_name = f"receiver__{control.receiver.convention}__{control.receiver.company}"
                force_name = f"force__{term.group}__{term.event}__{term.component}"
                if key not in inputs.entries or receiver_name not in receivers or force_name not in forces:
                    archived[key] = ArchivedResponse(
                        direct_contraction=None,
                        direct_response=None,
                        sketch_response=None,
                        projection_error=None,
                        scalar_rounding=0,
                        missing=[f"archived_scalar_or_sketch/{key}"],
                    )
                    continue
                entry = inputs.entries[key]
                sketch = learning_rate * nested_response_dot(
                    receivers[receiver_name], forces[force_name], width=width, maximum_width=maximum
                )
                archived[key] = ArchivedResponse(
                    direct_contraction=entry.force_contraction,
                    direct_response=entry.first_order_probability_response,
                    sketch_response=sketch,
                    projection_error=abs(sketch - entry.first_order_probability_response),
                    scalar_rounding=0,
                    missing=[],
                )
            for control in inputs.controls:
                if control.aggregation != "original_group":
                    archived[record_digest(control)] = _sum_archived_responses(
                        [archived[_entry_key(control.receiver, term)] for term in control.terms], learning_rate
                    )
            native_results: dict[str, WidthResponse] = {}
            for control in native_controls:
                key = record_digest(control)
                values = archived[key]
                missing = list(values.missing)
                errors = None
                native_reference = None
                identities = []
                has_gradient_failure = False
                if key not in indexed:
                    missing.append(f"independent_native_calibration/{key}")
                else:
                    observed = indexed[key]
                    identities = [record_digest(observed)]
                    objectives = response_capture_objectives(inputs, control)
                    if observed.receiver_objective_sha256 != record_digest(
                        objectives.receiver
                    ) or observed.force_objective_sha256 != record_digest(objectives.force):
                        raise ValueError("Native evidence uses different original rows or weights")
                    if observed.reference_roster_sha256 is None:
                        missing.append("preregistered_reference_roster")
                    is_fixed = control.receiver.convention == "historical_fixed"
                    if is_fixed != isinstance(observed.operands, FixedResponseOperands):
                        raise ValueError("Response operands use a different receiver reference mode")
                    if is_fixed:
                        fixed = observed.fixed_receiver
                        assert fixed is not None
                        if inputs.historical_source is None:
                            missing.append("selected_historical_input_binding")
                        elif fixed.source != inputs.historical_source:
                            raise ValueError("Historical receiver differs from the selected input manifest")
                        if "receiver__historical_fixed__pooled" not in receivers:
                            missing.append("archived_historical_receiver_sketch")
                        elif fixed.archived_sketch_sha256 != _tensor_sha256(
                            receivers["receiver__historical_fixed__pooled"]
                        ):
                            raise ValueError("Historical receiver projection differs from the retained archive")
                    for role, checks, capture_ids in (
                        ("receiver", observed.receiver_reconstruction, observed.receiver_capture_ids),
                        ("force", observed.force_reconstruction, observed.force_capture_ids),
                    ):
                        if role == "receiver" and is_fixed:
                            continue
                        if checks is None or len(checks) != 2:
                            missing.append(f"{role}_total_and_per_parameter_reconstruction")
                        else:
                            for check, capture_id in zip(checks, capture_ids, strict=True):
                                if (
                                    check.relative_l2_limit != inputs.reconstruction_relative_l2_max
                                    or check.native_capture_id != capture_id
                                    or set(check.parameters)
                                    != {parameter.name for parameter in inputs.readout.spec.basis.parameters}
                                ):
                                    raise ValueError(
                                        "Native reconstruction evidence has different limits, captures or coordinates"
                                    )
                                for norm in [check.total, *check.parameters.values()]:
                                    if norm != _gradient_error(
                                        norm.native_norm,
                                        norm.difference_norm,
                                        check.relative_l2_limit,
                                        norm.zero_reference,
                                    ):
                                        raise ValueError(
                                            "Native reconstruction verdict differs from its retained norms"
                                        )
                                    if norm.passed is None and norm.zero_reference == "unclassified":
                                        missing.append(f"{role}_zero_reference_classification/{capture_id}")
                                has_gradient_failure |= check.total.passed is False or any(
                                    layer.passed is False for layer in check.parameters.values()
                                )
                    if values.direct_contraction is not None and values.projection_error is not None:
                        errors = _add_scalar_rounding(
                            response_error_budget(
                                observed.operands,
                                direct_contraction=values.direct_contraction,
                                projection_error=values.projection_error,
                                learning_rate=learning_rate,
                            ),
                            values.scalar_rounding,
                        )
                        native_reference = learning_rate * _native_reference_dot(observed)
                failed = (
                    (
                        has_gradient_failure
                        and not (
                            inputs.native_variation_policy == "reported_for_selected_native_bf16"
                            and inputs.has_native_bf16_configuration
                        )
                    )
                    or (values.projection_error is not None and values.projection_error > inputs.response_error_ceiling)
                    or (errors is not None and errors.combined > inputs.response_error_ceiling)
                )
                native_results[key] = WidthResponse(
                    control_sha256=key,
                    sketch_dimension=width,
                    direct_response=values.direct_response,
                    sketch_response=values.sketch_response,
                    projection_error=values.projection_error,
                    native_reference_response=native_reference,
                    reference_kind="independently_weighted_native",
                    reference_evidence_sha256=identities,
                    native_bridge=None,
                    errors=errors,
                    missing=missing,
                    status="failed" if failed else "unresolved" if missing else "passed",
                )
                if inputs.acceptance_mode == "direct_results_with_sketch_diagnostics":
                    native_results[key] = assess_direct_response(
                        native_results[key],
                        response_error_ceiling=inputs.response_error_ceiling,
                        has_native_failure=has_gradient_failure
                        and not (
                            inputs.native_variation_policy == "reported_for_selected_native_bf16"
                            and inputs.has_native_bf16_configuration
                        ),
                        dependencies=[],
                    )
                if inputs.response_acceptance_mode == "bounded_same_pass_with_unquantified_response_error":
                    native_results[key] = assess_bounded_response(native_results[key], values.missing)
            for control in inputs.controls:
                key = record_digest(control)
                if control.aggregation == "original_group":
                    results.append(native_results[key])
                    continue
                target_key = response_bridge_target(control, inputs.controls)
                propagated = propagate_response_sum(
                    [
                        _native_calibration(_entry_key(control.receiver, term), native_results, indexed)
                        for term in control.terms
                    ],
                    native_target=None
                    if target_key is None
                    else _native_calibration(target_key, native_results, indexed),
                    target_control_sha256=target_key,
                    learning_rate=learning_rate,
                )
                values = archived[key]
                errors = propagated.errors
                missing = [*values.missing, *propagated.missing]
                reference = propagated.native_reference_response
                identities = list(propagated.evidence_sha256)
                kind: Literal["independently_weighted_native", "sum_of_leaf_native"] = "sum_of_leaf_native"
                if requires_native_response(control):
                    direct = native_results[key]
                    missing.extend(direct.missing)
                    reference = direct.native_reference_response
                    identities.extend(direct.reference_evidence_sha256)
                    kind = "independently_weighted_native"
                    if errors is not None and direct.errors is not None:
                        errors = summed_response_error_budget(direct.errors, [errors])
                    else:
                        errors = None
                if errors is not None:
                    errors = _add_scalar_rounding(errors, values.scalar_rounding)
                failed = (
                    propagated.has_failure
                    or (values.projection_error is not None and values.projection_error > inputs.response_error_ceiling)
                    or (errors is not None and errors.combined > inputs.response_error_ceiling)
                )
                results.append(
                    WidthResponse(
                        control_sha256=key,
                        sketch_dimension=width,
                        direct_response=values.direct_response,
                        sketch_response=values.sketch_response,
                        projection_error=values.projection_error,
                        native_reference_response=reference,
                        reference_kind=kind,
                        reference_evidence_sha256=identities,
                        native_bridge=propagated.bridge,
                        errors=errors,
                        missing=list(dict.fromkeys(missing)),
                        status="failed" if failed else "unresolved" if missing else "passed",
                    )
                )
                if inputs.acceptance_mode == "direct_results_with_sketch_diagnostics":
                    dependencies = [native_results[_entry_key(control.receiver, term)] for term in control.terms]
                    if target_key is not None:
                        dependencies.append(native_results[target_key])
                    if requires_native_response(control):
                        dependencies.append(native_results[key])
                    results[-1] = assess_direct_response(
                        results[-1],
                        response_error_ceiling=inputs.response_error_ceiling,
                        has_native_failure=False,
                        dependencies=dependencies,
                    )
                if inputs.response_acceptance_mode == "bounded_same_pass_with_unquantified_response_error":
                    results[-1] = assess_bounded_response(results[-1], values.missing)
    passing = [
        width
        for width in sorted(candidate_widths)
        if results and all(result.status == "passed" for result in results if result.sketch_dimension == width)
    ]
    return ResponseQualification(
        binding=inputs.binding,
        acceptance_mode=inputs.acceptance_mode,
        response_acceptance_mode=inputs.response_acceptance_mode,
        native_capture_omission=response_capture_omission(inputs)
        if inputs.response_acceptance_mode == "bounded_same_pass_with_unquantified_response_error"
        else None,
        controls=inputs.controls,
        candidate_widths=sorted(candidate_widths),
        response_error_ceiling=inputs.response_error_ceiling,
        accepted_capture_source_sha256=accepted_capture_source_sha256,
        evidence=evidence,
        historical_source=inputs.historical_source,
        evidence_sha256={item.control_sha256: record_digest(item) for item in evidence},
        reference_roster_sha256=roster_digest,
        results=results,
        smallest_passing_width=passing[0] if passing else None,
        unresolved=["Separate retained confirmation rows and other campaign qualification gates remain required"]
        + (["Terminal state has no training-response controls"] if inputs.train is None else []),
    )


class WeightedResponseRows(SweepRecord):
    rows: list[SweepRow]
    weights: list[float]
    fixed_receiver_manifest_sha256: str | None = None
    fixed_receiver_source_sha256: str | None = None


class ResponseCaptureObjectives(SweepRecord):
    receiver: WeightedResponseRows
    force: WeightedResponseRows


class ResponseForceSubset(SweepRecord):
    rows: list[SweepRow]
    objectives: dict[str, WeightedResponseRows]


def group_response_force_objectives(objectives: dict[str, WeightedResponseRows]) -> list[ResponseForceSubset]:
    subsets: dict[tuple[str, ...], ResponseForceSubset] = {}
    for key, objective in objectives.items():
        row_ids = tuple(row.row_id for row in objective.rows)
        if not row_ids or len(set(row_ids)) != len(row_ids) or len(objective.weights) != len(row_ids):
            raise ValueError("Shared reconstruction requires distinct original rows and aligned weights")
        if row_ids not in subsets:
            subsets[row_ids] = ResponseForceSubset(rows=objective.rows, objectives={})
        subset = subsets[row_ids]
        if subset.rows != objective.rows:
            raise ValueError("Shared reconstruction row identities refer to different original row contents")
        subset.objectives[key] = objective
    return list(subsets.values())


def response_capture_objectives(inputs: ResponseInputs, control: ResponseControl) -> ResponseCaptureObjectives:
    if inputs.train is None or control not in inputs.controls:
        raise ValueError("Capture requires an explicitly registered pre-update response")
    receiver_weights = {}
    for plan in prepare_receiver_weights(inputs.readout.spec.rows):
        if control.receiver.company not in (plan.company, "pooled"):
            continue
        weights = plan.probability if control.receiver.convention == "fresh_probability" else plan.legacy
        scale = plan.pooled_company_weight if control.receiver.company == "pooled" else 1.0
        receiver_weights.update({row_id: value * scale for row_id, value in zip(plan.row_ids, weights, strict=True)})
    force_terms: dict[str, list[float]] = defaultdict(list)
    for plan in prepare_training_forces(inputs.train.spec.rows):
        for channel in plan.channels:
            term = ResponseForce(
                group=plan.group_id, company=plan.company, event=channel.event, component=channel.component
            )
            for _ in range(control.terms.count(term)):
                for row_id, value in zip(plan.row_ids, channel.weights, strict=True):
                    force_terms[row_id].append(value)
    receiver_rows = [row for row in inputs.readout.spec.rows if row.row_id in receiver_weights]
    force_rows = [row for row in inputs.train.spec.rows if row.row_id in force_terms]
    return ResponseCaptureObjectives(
        receiver=WeightedResponseRows(
            rows=[] if control.receiver.convention == "historical_fixed" else receiver_rows,
            weights=[]
            if control.receiver.convention == "historical_fixed"
            else [receiver_weights[row.row_id] for row in receiver_rows],
            fixed_receiver_manifest_sha256=inputs.binding.readout_manifest_sha256
            if control.receiver.convention == "historical_fixed"
            else None,
            fixed_receiver_source_sha256=record_digest(inputs.historical_source)
            if control.receiver.convention == "historical_fixed" and inputs.historical_source is not None
            else None,
        ),
        force=WeightedResponseRows(rows=force_rows, weights=[fsum(force_terms[row.row_id]) for row in force_rows]),
    )


def _native_force(collector: CompanySweepCollector, objective: WeightedResponseRows) -> torch.Tensor:
    collector.model.zero_grad(set_to_none=True)
    compute_grpo_loss(
        collector.model,
        [
            GRPOSequenceExample(
                prompt_tokens=row.prompt_tokens,
                completion_tokens=row.completion_tokens,
                advantage=weight,
                sampled_logprobs=row.sampled_logprobs,
            )
            for row, weight in zip(objective.rows, objective.weights, strict=True)
        ],
        collector.device,
        collector.pad_token_id,
        collector.micro_batch_size,
        collector.max_micro_batch_tokens,
        backward=True,
    )
    pieces = []
    for info in collector.parameter_infos:
        if info.parameter.grad is None:
            raise ValueError(f"Native aggregate omitted {info.parameter_name}")
        pieces.append(-info.parameter.grad.detach().float().cpu().flatten())
    result = torch.cat(pieces)
    if not torch.isfinite(result).all():
        raise ValueError("Native aggregate contains non-finite coordinates")
    return result


def _add_receiver(destination: torch.Tensor, weights: dict[str, float], row: SweepRow, score: torch.Tensor) -> None:
    destination.add_(score, alpha=weights[row.row_id])


class ResponseCaptureLimits(SweepRecord):
    maximum_native_calls: int = Field(gt=0)
    maximum_rows_per_objective: int = Field(gt=0)
    coordinate_buffer_reservation_bytes: int = Field(gt=0)


class ResponseCapturePlan(SweepRecord):
    binding_sha256: str
    reference_roster_sha256: str
    controls: list[ResponseControl]
    receiver_objective_by_control: dict[str, str]
    force_objective_by_control: dict[str, str]
    native_calls: int
    coordinate_payload_bound_bytes: int
    coordinate_payload_scope: Literal["additional_host_coordinates_only"] = "additional_host_coordinates_only"
    historical_source: HistoricalReceiverSource | None = None
    limits: ResponseCaptureLimits


class ResponseCaptureBudget(SweepRecord):
    native_calls: int
    coordinate_payload_bound_bytes: int


def response_capture_budget(
    *,
    receiver_objective_ids: list[str],
    force_objective_ids: list[str],
    receiver_companies: list[str],
    dimension: int,
    limits: ResponseCaptureLimits,
    maximum_force_subset_objectives: int,
    maximum_force_subset_rows: int,
    historical_receiver_count: int = 0,
) -> ResponseCaptureBudget:
    if (
        historical_receiver_count not in (0, 1)
        or not force_objective_ids
        or dimension <= 0
        or not 0 < maximum_force_subset_objectives <= len(set(force_objective_ids))
        or not 0 < maximum_force_subset_rows <= limits.maximum_rows_per_objective
        or (not receiver_objective_ids or not receiver_companies)
        and historical_receiver_count != 1
    ):
        raise ValueError("Capture budgeting requires actual nonempty objectives, receivers and coordinates")
    companies = set(receiver_companies)
    return response_capture_count_budget(
        receiver_objectives=len(set(receiver_objective_ids)),
        force_objectives=len(set(force_objective_ids)),
        receiver_companies=len(companies - {"pooled"}),
        has_pooled_receiver="pooled" in companies,
        dimension=dimension,
        limits=limits,
        maximum_force_subset_objectives=maximum_force_subset_objectives,
        maximum_force_subset_rows=maximum_force_subset_rows,
        historical_receiver_count=historical_receiver_count,
    )


def response_capture_count_budget(
    *,
    receiver_objectives: int,
    force_objectives: int,
    receiver_companies: int,
    has_pooled_receiver: bool,
    dimension: int,
    limits: ResponseCaptureLimits,
    maximum_force_subset_objectives: int,
    maximum_force_subset_rows: int,
    historical_receiver_count: int,
) -> ResponseCaptureBudget:
    if (
        min(receiver_objectives, receiver_companies) < 0
        or historical_receiver_count not in (0, 1)
        or receiver_objectives + historical_receiver_count == 0
        or dimension <= 0
        or not 0 < maximum_force_subset_objectives <= force_objectives
        or not 0 < maximum_force_subset_rows <= limits.maximum_rows_per_objective
    ):
        raise ValueError("Capture budgeting requires positive coordinates and valid objective/row counts")
    calls = 2 * (receiver_objectives + force_objectives)
    if calls > limits.maximum_native_calls:
        raise ValueError("Frozen native objective roster exceeds its call limit")
    # Four extra vectors cover the state snapshot, current reconstruction and native flatten overlap.
    vectors = (
        2 * receiver_objectives
        + receiver_companies
        + 2 * has_pooled_receiver
        + historical_receiver_count
        + 4
        + maximum_force_subset_objectives
        - 1
    )
    # Raw FP64 row dots are shared across objectives; weighted sums are streamed through fsum.
    receivers = receiver_objectives + historical_receiver_count
    row_dot_columns = 2 * receiver_objectives + historical_receiver_count
    scalar_payload = 8 * (maximum_force_subset_rows * (row_dot_columns + 1) + 7 * receivers)
    payload = vectors * dimension * 4 + dimension + 3 * 1_048_576 * 8 + scalar_payload
    if payload > limits.coordinate_buffer_reservation_bytes:
        raise ValueError("Frozen receiver block exceeds its coordinate-buffer reservation")
    return ResponseCaptureBudget(native_calls=calls, coordinate_payload_bound_bytes=payload)


def freeze_response_capture(
    inputs: ResponseInputs, *, controls: list[ResponseControl], limits: ResponseCaptureLimits
) -> ResponseCapturePlan:
    if not controls or len({record_digest(control) for control in controls}) != len(controls):
        raise ValueError("A capture block needs distinct explicitly selected controls")
    receiver_ids, force_ids = {}, {}
    force_objectives = {}
    for control in controls:
        if control not in inputs.controls or not requires_native_response(control):
            raise ValueError("Capture only the preregistered independently native objectives")
        if control.receiver.convention == "historical_fixed" and inputs.historical_source is None:
            raise ValueError("Historical fixed-vector controls require their selected input-manifest binding")
        objectives = response_capture_objectives(inputs, control)
        if max(len(objectives.receiver.rows), len(objectives.force.rows)) > limits.maximum_rows_per_objective:
            raise ValueError("A native objective exceeds the frozen row bound")
        key = record_digest(control)
        receiver_ids[key] = record_digest(objectives.receiver)
        force_ids[key] = record_digest(objectives.force)
        force_objectives[force_ids[key]] = objectives.force
    subsets = group_response_force_objectives(force_objectives)
    budget = response_capture_budget(
        receiver_objective_ids=[
            receiver_ids[record_digest(control)]
            for control in controls
            if control.receiver.convention != "historical_fixed"
        ],
        force_objective_ids=list(force_ids.values()),
        receiver_companies=[
            control.receiver.company for control in controls if control.receiver.convention != "historical_fixed"
        ],
        dimension=inputs.readout.spec.basis.dimension,
        limits=limits,
        maximum_force_subset_objectives=max(len(subset.objectives) for subset in subsets),
        maximum_force_subset_rows=max(len(subset.rows) for subset in subsets),
        historical_receiver_count=int(any(control.receiver.convention == "historical_fixed" for control in controls)),
    )
    return ResponseCapturePlan(
        binding_sha256=record_digest(inputs.binding),
        reference_roster_sha256=record_digest(response_reference_roster(inputs)),
        controls=controls,
        receiver_objective_by_control=receiver_ids,
        force_objective_by_control=force_ids,
        native_calls=budget.native_calls,
        coordinate_payload_bound_bytes=budget.coordinate_payload_bound_bytes,
        historical_source=inputs.historical_source
        if any(control.receiver.convention == "historical_fixed" for control in controls)
        else None,
        limits=limits,
    )


class ModuleBufferState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    module: torch.nn.Module
    originals: dict[str, torch.Tensor | None]
    nonpersistent: set[str]


@contextmanager
def preserve_response_model_state(model: torch.nn.Module, device: torch.device) -> Iterator[Callable[[], None]]:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    saved_parameters = [parameter.detach().cpu().clone() for parameter in parameters]
    gradient_parameters = list(model.parameters())
    saved_gradients = [parameter.grad for parameter in gradient_parameters]
    buffers = list(model.buffers())
    saved_buffers = [buffer.detach().cpu().clone() for buffer in buffers]
    modules = list(model.modules())
    buffer_states = [
        ModuleBufferState(
            module=module,
            originals=dict(module._buffers),
            nonpersistent=set(module._non_persistent_buffers_set),
        )
        for module in modules
    ]
    modes = [module.training for module in modules]
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else []

    def restore() -> None:
        with torch.no_grad():
            for parameter, saved in zip(parameters, saved_parameters, strict=True):
                parameter.copy_(saved)
            for buffer, saved in zip(buffers, saved_buffers, strict=True):
                buffer.copy_(saved)
        for state in buffer_states:
            state.module._buffers.clear()
            state.module._buffers.update(state.originals)
            state.module._non_persistent_buffers_set.clear()
            state.module._non_persistent_buffers_set.update(state.nonpersistent)
        for parameter, gradient in zip(gradient_parameters, saved_gradients, strict=True):
            parameter.grad = gradient
        for module, mode in zip(modules, modes, strict=True):
            module.training = mode
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng:
            torch.cuda.set_rng_state_all(cuda_rng)

    try:
        yield restore
    finally:
        restore()


class CapturedReceiver(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    native: list[torch.Tensor]
    reconstructed: torch.Tensor
    reconstructed_scale: float
    capture_ids: list[str]
    reconstruction: list[GradientReconstruction]
    fixed_reference: FixedReceiverIdentity | None = None


class SourceContractions(BaseModel):
    native_0: list[float] = Field(default_factory=list)
    native_1: list[float] = Field(default_factory=list)
    reconstructed_native_0: float | None = None
    native_reconstructed: float
    reconstructed: float


class SourceSubsetAccumulator(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    subset: ResponseForceSubset
    receivers: dict[str, CapturedReceiver]
    aggregates: dict[str, torch.Tensor]
    weights: dict[str, dict[str, float]]
    expected_rows: dict[str, SweepRow]
    callback_order: list[str]
    native_dots: dict[str, torch.Tensor]
    reconstructed_dots: dict[str, torch.Tensor]

    @classmethod
    def create(
        cls, subset: ResponseForceSubset, receivers: dict[str, CapturedReceiver], dimension: int
    ) -> SourceSubsetAccumulator:
        selected = {row.row_id: row for row in subset.rows if row.score_expected}
        reconstructed = {}
        by_tensor = {}
        for key, receiver in receivers.items():
            if receiver.fixed_reference is None:
                identity = id(receiver.reconstructed)
                if identity not in by_tensor:
                    by_tensor[identity] = torch.empty(len(selected), dtype=torch.float64)
                reconstructed[key] = by_tensor[identity]
        return cls(
            subset=subset,
            receivers=receivers,
            aggregates={key: torch.zeros(dimension, dtype=torch.float32) for key in subset.objectives},
            weights={
                key: dict(zip([row.row_id for row in objective.rows], objective.weights, strict=True))
                for key, objective in subset.objectives.items()
            },
            expected_rows=selected,
            callback_order=[],
            native_dots={key: torch.empty(len(selected), dtype=torch.float64) for key in receivers},
            reconstructed_dots=reconstructed,
        )

    def consume(self, row: SweepRow, score: torch.Tensor) -> None:
        if row.row_id in self.callback_order or self.expected_rows[row.row_id] != row:
            raise ValueError("Shared reconstruction repeated or changed an original callback row")
        index = len(self.callback_order)
        for key, aggregate in self.aggregates.items():
            aggregate.add_(score, alpha=self.weights[key][row.row_id])
        computed = set()
        for key, receiver in self.receivers.items():
            self.native_dots[key][index] = direct_dot(receiver.native[0], score)
            if receiver.fixed_reference is None:
                values = self.reconstructed_dots[key]
                identity = id(values)
                if identity not in computed:
                    values[index] = direct_dot(receiver.reconstructed, score)
                    computed.add(identity)
        self.callback_order.append(row.row_id)

    def contractions(self, objective_id: str) -> dict[str, SourceContractions]:
        if len(self.callback_order) != len(self.expected_rows):
            raise ValueError("Shared reconstruction is missing original callback rows")
        weights = self.weights[objective_id]
        result = {}
        for key, receiver in self.receivers.items():
            native = fsum(
                weights[row_id] * self.native_dots[key][index].item()
                for index, row_id in enumerate(self.callback_order)
            )
            reconstructed = (
                native
                if receiver.fixed_reference is not None
                else fsum(
                    weights[row_id] * receiver.reconstructed_scale * self.reconstructed_dots[key][index].item()
                    for index, row_id in enumerate(self.callback_order)
                )
            )
            result[key] = SourceContractions(native_reconstructed=native, reconstructed=reconstructed)
        return result


class SourceSubsetTiming(SweepRecord):
    ordered_row_ids: list[str]
    objective_ids: list[str]
    elapsed_seconds: float = Field(ge=0)
    scope: Literal["one_shared_reconstruction_in_original_subset_context"] = (
        "one_shared_reconstruction_in_original_subset_context"
    )


class CapturedSourceObjective(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    objective_id: str
    objective: WeightedResponseRows
    aggregate: torch.Tensor
    contractions: dict[str, SourceContractions]
    shared_reconstruction: SourceSubsetTiming


def _capture_source_subsets(
    collector: CompanySweepCollector,
    objectives: dict[str, WeightedResponseRows],
    receivers: dict[str, CapturedReceiver],
    restore: Callable[[], None],
) -> Iterator[CapturedSourceObjective]:
    for subset in group_response_force_objectives(objectives):
        started = time.perf_counter()
        captured = SourceSubsetAccumulator.create(subset, receivers, collector.basis.dimension)
        restore()
        collector.collect_rows(subset.rows, captured.consume)
        elapsed = time.perf_counter() - started
        timing = SourceSubsetTiming(
            ordered_row_ids=[row.row_id for row in subset.rows],
            objective_ids=list(subset.objectives),
            elapsed_seconds=elapsed,
        )
        for key, objective in subset.objectives.items():
            yield CapturedSourceObjective(
                objective_id=key,
                objective=objective,
                aggregate=captured.aggregates[key],
                contractions=captured.contractions(key),
                shared_reconstruction=timing,
            )
        del captured


class ResponseCaptureReceipt(SweepRecord):
    plan: ResponseCapturePlan
    evidence: list[ResponseEvidence]
    native_calls_executed: int
    registered_buffer_snapshot_bytes: int
    elapsed_seconds: float
    restored_parameter_sha256: str
    fixed_receiver: FixedReceiverIdentity | None = None
    shared_reconstructions: list[SourceSubsetTiming] = Field(default_factory=list)
    scope: str = "One explicit receiver block at one retained state; no admission or scheduling"


class ResponseCaptureInvocation(SweepRecord):
    plan: ResponseCapturePlan
    helper_source_sha256: str
    registered_buffer_snapshot_bytes: int
    registered_buffer_transfer_overlap_bytes: int
    historical_local_path: Path | None = None


def _capture_fixed_receiver(collector: CompanySweepCollector, inputs: ResponseInputs) -> CapturedReceiver:
    # The trainer also loads these controls for campaign qualification.
    from rl_diversity_toy_companies.rl.train import _load_g_star_p

    source = inputs.historical_source
    path = inputs.historical_reference_path
    if source is None or path is None:
        raise ValueError("Historical receiver has no selected input-manifest binding")
    if (
        sha256_file(path) != source.source_sha256
        or path.stat().st_size != source.size_bytes
        or source.basis_sha256 != record_digest(collector.basis)
        or source.projection_sha256 != record_digest(collector.projection_identity)
        or source.configuration_sha256 != inputs.binding.state.configuration_sha256
    ):
        raise ValueError("Historical receiver source changed after binding")
    chunks: dict[str, list[torch.Tensor]] = defaultdict(list)
    for info in collector.parameter_infos:
        chunks[lora_layer_name(info.parameter_name)].append(info.parameter.detach().float().cpu().flatten())
    layers = _load_g_star_p(path, {name: torch.cat(pieces) for name, pieces in chunks.items()})
    del chunks
    vector = historical_receiver_coordinates(layers, collector.basis)
    del layers
    projected = collector.projection.compress(vector)
    archived = inputs.readout.read_aggregate("receiver__historical_fixed__pooled")
    if projected.dtype != torch.float32 or archived.dtype != torch.float32 or not torch.equal(projected, archived):
        raise ValueError("Historical receiver does not reproduce the archived FP32 sketch under the unchanged map")
    identity = FixedReceiverIdentity(
        source=source,
        consumed_float32_vector_sha256=_tensor_sha256(vector),
        archived_sketch_sha256=_tensor_sha256(archived),
        projection_check="bitwise_equal_unchanged_map_float32_storage",
    )
    return CapturedReceiver(
        native=[vector],
        reconstructed=vector,
        reconstructed_scale=1,
        capture_ids=[],
        reconstruction=[],
        fixed_reference=identity,
    )


def _zero_lora_factor_parameters(collector: CompanySweepCollector) -> set[str]:
    masked = set()
    for spec in collector.specs:
        left = cast(torch.nn.Linear, spec.module.lora_A[spec.adapter_name])
        right = cast(torch.nn.Linear, spec.module.lora_B[spec.adapter_name])
        bias = cast(torch.Tensor | None, left._parameters["bias"])
        if spec.module.scaling[spec.adapter_name] == 0:
            masked.update((spec.lora_a_parameter_name, spec.lora_b_parameter_name))
        else:
            if torch.count_nonzero(right.weight).item() == 0:
                masked.add(spec.lora_a_parameter_name)
            if torch.count_nonzero(left.weight).item() == 0 and (bias is None or torch.count_nonzero(bias).item() == 0):
                masked.add(spec.lora_b_parameter_name)
    return masked


def capture_response_block(
    *,
    collector: CompanySweepCollector,
    inputs: ResponseInputs,
    plan: ResponseCapturePlan,
    output_root: Path,
) -> ResponseCaptureReceipt:
    if freeze_response_capture(inputs, controls=plan.controls, limits=plan.limits) != plan:
        raise ValueError("Capture plan differs from the frozen actual objectives or limits")
    if output_root.exists():
        raise FileExistsError(f"Preserve earlier capture evidence: {output_root}")
    if (
        collector.parameter_sha256() != inputs.binding.state.parameter_sha256
        or record_digest(collector.basis) != inputs.binding.basis_sha256
        or record_digest(collector.projection_identity) != inputs.binding.projection_sha256
    ):
        raise ValueError("Live collector differs from the bound response archives")
    if any(info.parameter.element_size() > 4 for info in collector.parameter_infos):
        raise ValueError("Capture snapshot exceeds the frozen four-byte coordinate reservation")
    buffer_sizes = [buffer.numel() * buffer.element_size() for buffer in collector.model.buffers()]
    buffer_bytes = sum(buffer_sizes)
    transfer_overlap = max([0, *buffer_sizes])
    if (
        plan.coordinate_payload_bound_bytes + buffer_bytes + transfer_overlap
        > plan.limits.coordinate_buffer_reservation_bytes
    ):
        raise ValueError("Actual model-buffer snapshots exceed the reserved capture payload")
    helper_sha256 = sha256_file(Path(__file__))
    invocation = ResponseCaptureInvocation(
        plan=plan,
        helper_source_sha256=helper_sha256,
        registered_buffer_snapshot_bytes=buffer_bytes,
        registered_buffer_transfer_overlap_bytes=transfer_overlap,
        historical_local_path=inputs.historical_reference_path if plan.historical_source is not None else None,
    )
    save_request_payload(
        output_root / "capture_plan.yaml",
        state=inputs.binding.state,
        role="train",
        request_id=record_digest(plan),
        request_seed=collector.projection_identity.seed,
        request_sha256=record_digest(invocation),
        payload=invocation,
    )
    zero_factor_parameters = _zero_lora_factor_parameters(collector)
    all_parameters = {parameter.name for parameter in collector.basis.parameters}
    objectives = {record_digest(control): response_capture_objectives(inputs, control) for control in plan.controls}
    receiver_objectives = {
        plan.receiver_objective_by_control[key]: objective.receiver for key, objective in objectives.items()
    }
    force_objectives = {plan.force_objective_by_control[key]: objective.force for key, objective in objectives.items()}
    receiver_descriptions = {
        plan.receiver_objective_by_control[record_digest(control)]: control.receiver for control in plan.controls
    }
    receiver_plans = prepare_receiver_weights(inputs.readout.spec.rows)
    companies = {
        receiver.company for receiver in receiver_descriptions.values() if receiver.convention != "historical_fixed"
    }
    reconstructed: dict[str, torch.Tensor] = {}
    if "pooled" in companies:
        reconstructed["pooled"] = torch.zeros(collector.basis.dimension, dtype=torch.float64)
    receiver_vectors: dict[str, CapturedReceiver] = {}
    evidence = []
    shared_reconstructions = {}
    started = time.perf_counter()
    calls = 0
    with preserve_response_model_state(collector.model, collector.device) as restore:
        for key, description in receiver_descriptions.items():
            if description.convention == "historical_fixed":
                receiver_vectors[key] = _capture_fixed_receiver(collector, inputs)
        for receiver_plan in receiver_plans:
            if receiver_plan.company not in companies and "pooled" not in companies:
                continue
            accumulator = torch.zeros(collector.basis.dimension, dtype=torch.float32)
            weights = dict(zip(receiver_plan.row_ids, receiver_plan.probability, strict=True))
            restore()
            collector.collect_rows(
                [row for row in inputs.readout.spec.rows if row.company == receiver_plan.company],
                partial(_add_receiver, accumulator, weights),
            )
            if "pooled" in companies:
                reconstructed["pooled"].add_(accumulator, alpha=receiver_plan.pooled_company_weight)
            if receiver_plan.company in companies:
                reconstructed[receiver_plan.company] = accumulator
            del accumulator
        for key, objective in receiver_objectives.items():
            description = receiver_descriptions[key]
            if description.convention == "historical_fixed":
                continue
            scale = 1.0
            if description.convention == "fresh_legacy_centered":
                factors = {
                    item.legacy_to_probability
                    for item in receiver_plans
                    if description.company in (item.company, "pooled")
                }
                if len(factors) != 1:
                    raise ValueError("A shared legacy reconstruction requires identical finite-sample factors")
                scale = 1 / factors.pop()
            vectors, capture_ids, norms = [], [], []
            for _ in range(2):
                restore()
                vector = _native_force(collector, objective)
                calls += 1
                capture_id = uuid.uuid4().hex
                vectors.append(vector)
                capture_ids.append(capture_id)
                norms.append(
                    check_gradient_reconstruction(
                        vector,
                        reconstructed[description.company],
                        basis=collector.basis,
                        reconstructed_scale=scale,
                        relative_l2_limit=inputs.reconstruction_relative_l2_max,
                        native_capture_id=capture_id,
                        convention="Corrected FP32 company accumulation; explicit equal-company pooling and legacy conversion",
                        analytically_zero_parameters=all_parameters
                        if all(weight == 0 for weight in objective.weights)
                        else zero_factor_parameters,
                    )
                )
            receiver_vectors[key] = CapturedReceiver(
                native=vectors,
                reconstructed=reconstructed[description.company],
                reconstructed_scale=scale,
                capture_ids=capture_ids,
                reconstruction=norms,
            )
            del vectors
        for captured in _capture_source_subsets(collector, force_objectives, receiver_vectors, restore):
            force_started = time.perf_counter()
            shared_key = record_digest(captured.shared_reconstruction)
            if shared_key not in shared_reconstructions:
                save_request_payload(
                    output_root / "shared_reconstruction" / f"{shared_key}.yaml",
                    state=inputs.binding.state,
                    role="train",
                    request_id=shared_key,
                    request_seed=collector.projection_identity.seed,
                    request_sha256=shared_key,
                    payload=captured.shared_reconstruction,
                )
                shared_reconstructions[shared_key] = captured.shared_reconstruction
            force_key, objective = captured.objective_id, captured.objective
            aggregate, contractions = captured.aggregate, captured.contractions
            capture_ids, norms = [], []
            for repetition in range(2):
                restore()
                native = _native_force(collector, objective)
                calls += 1
                capture_id = uuid.uuid4().hex
                capture_ids.append(capture_id)
                norms.append(
                    check_gradient_reconstruction(
                        native,
                        aggregate,
                        basis=collector.basis,
                        reconstructed_scale=1.0,
                        relative_l2_limit=inputs.reconstruction_relative_l2_max,
                        native_capture_id=capture_id,
                        convention="FP32 add_ of reconstructed scores with original coefficients; responses retain FP64 row dots",
                        analytically_zero_parameters=all_parameters
                        if all(weight == 0 for weight in objective.weights)
                        else zero_factor_parameters,
                    )
                )
                for key, receiver in receiver_vectors.items():
                    dots = contractions[key]
                    dots.native_0.append(direct_dot(receiver.native[0], native))
                    if receiver.fixed_reference is None:
                        dots.native_1.append(direct_dot(receiver.native[1], native))
                    if repetition == 0 and receiver.fixed_reference is None:
                        dots.reconstructed_native_0 = receiver.reconstructed_scale * direct_dot(
                            receiver.reconstructed, native
                        )
                del native
            for control in plan.controls:
                key = record_digest(control)
                if plan.force_objective_by_control[key] != force_key:
                    continue
                receiver_key = plan.receiver_objective_by_control[key]
                receiver = receiver_vectors[receiver_key]
                dots = contractions[receiver_key]
                operands: ResponseOperands | FixedResponseOperands
                if receiver.fixed_reference is None:
                    assert dots.reconstructed_native_0 is not None
                    operands = ResponseOperands(
                        native_00=dots.native_0[0],
                        native_01=dots.native_0[1],
                        native_10=dots.native_1[0],
                        native_11=dots.native_1[1],
                        reconstructed_receiver_native_force=dots.reconstructed_native_0,
                        native_receiver_reconstructed_force=dots.native_reconstructed,
                        reconstructed_both=dots.reconstructed,
                    )
                else:
                    operands = FixedResponseOperands(
                        native_source_0=dots.native_0[0],
                        native_source_1=dots.native_0[1],
                        reconstructed_source=dots.reconstructed,
                    )
                item = ResponseEvidence(
                    binding_sha256=plan.binding_sha256,
                    control_sha256=key,
                    receiver_objective_sha256=receiver_key,
                    force_objective_sha256=force_key,
                    receiver_capture_ids=receiver.capture_ids,
                    force_capture_ids=capture_ids,
                    operands=operands,
                    fixed_receiver=receiver.fixed_reference,
                    elapsed_seconds=time.perf_counter() - force_started,
                    elapsed_seconds_scope="force_native_and_evidence_after_shared_reconstruction",
                    shared_reconstruction_sha256=shared_key,
                    helper_source_sha256=helper_sha256,
                    reference_roster_sha256=plan.reference_roster_sha256,
                    receiver_reconstruction=None if receiver.fixed_reference is not None else receiver.reconstruction,
                    force_reconstruction=norms,
                )
                save_request_payload(
                    output_root / "responses" / f"{key}.yaml",
                    state=inputs.binding.state,
                    role="train",
                    request_id=key,
                    request_seed=collector.projection_identity.seed,
                    request_sha256=record_digest(item),
                    payload=item,
                )
                evidence.append(item)
            del aggregate, contractions, captured
    restored = collector.parameter_sha256()
    if restored != inputs.binding.state.parameter_sha256 or calls != plan.native_calls:
        raise ValueError("Capture did not restore the model or execute its exact bounded call count")
    receipt = ResponseCaptureReceipt(
        plan=plan,
        evidence=evidence,
        native_calls_executed=calls,
        registered_buffer_snapshot_bytes=buffer_bytes,
        elapsed_seconds=time.perf_counter() - started,
        shared_reconstructions=list(shared_reconstructions.values()),
        restored_parameter_sha256=restored,
        fixed_receiver=next(
            (
                receiver.fixed_reference
                for receiver in receiver_vectors.values()
                if receiver.fixed_reference is not None
            ),
            None,
        ),
    )
    save_request_payload(
        output_root / "capture_block.yaml",
        state=inputs.binding.state,
        role="train",
        request_id=record_digest(plan),
        request_seed=collector.projection_identity.seed,
        request_sha256=record_digest(receipt),
        payload=receipt,
    )
    return receipt


def capture_response_evidence(
    *,
    collector: CompanySweepCollector,
    inputs: ResponseInputs,
    control: ResponseControl,
    limits: ResponseCaptureLimits,
    output_root: Path,
) -> ResponseEvidence:
    plan = freeze_response_capture(inputs, controls=[control], limits=limits)
    return capture_response_block(collector=collector, inputs=inputs, plan=plan, output_root=output_root).evidence[0]
