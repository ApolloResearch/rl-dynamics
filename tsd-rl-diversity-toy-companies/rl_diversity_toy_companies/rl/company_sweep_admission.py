"""Combine replayed numerical evidence without treating status strings as admission."""

# Config invokes this replay lazily after its models and the trainer evidence readers are initialized.
# pyright: reportImportCycles=false

import json
import math
from pathlib import Path
from typing import Literal

import torch
from pydantic import Field, TypeAdapter

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    FileReceipt,
    RunAcceptance,
    _durable_model,
    _receipt,
    _verify_file,
    read_company_sweep_archive,
    verify_run_acceptance_tree,
)
from rl_diversity_toy_companies.rl.company_sweep_collector import (
    CollectionScalars,
    NumericalCollectionReceipt,
    check_stored_force_closure,
)
from rl_diversity_toy_companies.rl.company_sweep_config import (
    CAMPAIGN_PATH,
    CompanySweepOptions,
    ProductionAdmission,
    QualificationEvidence,
    file_sha256,
    measurement_runtime_digest,
    required_gpu_checks,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    CompanyStateMetrics,
    ProjectionIdentity,
    SweepRecord,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_driver import (
    update_response_collection_root,
)
from rl_diversity_toy_companies.rl.company_sweep_numerics import (
    ClosureCheck,
    ResponseAccounting,
    account_responses,
    prepare_receiver_weights,
    prepare_training_forces,
)
from rl_diversity_toy_companies.rl.company_sweep_prefix_selection import (
    PrefixAllocationConfirmation,
    PrefixAllocationSelection,
    verify_prefix_confirmation,
)
from rl_diversity_toy_companies.rl.company_sweep_provenance import EnvironmentSnapshot
from rl_diversity_toy_companies.rl.company_sweep_publication import (
    SnapshotPublication,
    SnapshotRestore,
    _verify_snapshot_tree,
    build_sweep_snapshot,
)
from rl_diversity_toy_companies.rl.company_sweep_resources import ResourceCapacity
from rl_diversity_toy_companies.rl.company_sweep_response_qualification import (
    ResponseInputs,
    load_projection_acceptance_mode,
    load_response_acceptance_mode,
    load_response_inputs,
)
from rl_diversity_toy_companies.rl.company_sweep_rounding import (
    ArithmeticEnvelope,
    ProjectionCertificate,
    ReceiverClosureCertificate,
    coefficient_cast,
    fp32_difference_norm_upper,
    fp32_norm_upper,
    projection_certificate,
    receiver_closure_certificate,
    weighted_sum_step,
)
from rl_diversity_toy_companies.rl.company_sweep_runtime import configuration_digest
from rl_diversity_toy_companies.rl.company_sweep_sampler_admission import (
    verify_sampler_parity,
)
from rl_diversity_toy_companies.rl.company_sweep_selection import (
    WidthConfirmationReceipt,
    WidthSelectionReceipt,
    candidate_admission_status,
    load_width_evidence,
    verify_projection_confirmation,
    verify_projection_selection,
)
from rl_diversity_toy_companies.rl.company_sweep_update_qualification import (
    CompleteUpdateReceipt,
    ParameterComparison,
)
from rl_diversity_toy_companies.rl.train import RLTrainConfig


class SelectionAdmissionFiles(SweepRecord):
    width_selection: FileReceipt
    width_confirmation: FileReceipt
    prefix_confirmation: FileReceipt


class VerifiedSelections(SweepRecord):
    width: WidthSelectionReceipt
    width_confirmation: WidthConfirmationReceipt
    prefix_allocation: PrefixAllocationSelection
    prefix_confirmation: PrefixAllocationConfirmation


class StateAdmissionFiles(SweepRecord):
    collection_root: Path
    numerical: FileReceipt
    metrics: FileReceipt
    capacity: FileReceipt
    complete_update: FileReceipt | None


class ProductionEvidence(SweepRecord):
    schema_version: Literal["company_sweep_production_evidence_v1"]
    selections: SelectionAdmissionFiles
    sampler: FileReceipt
    environment: FileReceipt
    configuration: FileReceipt
    qualification_run_root: Path
    acceptance: FileReceipt
    publication: FileReceipt
    restore: FileReceipt
    states: list[StateAdmissionFiles] = Field(min_length=2, max_length=2)


class IndependentAdmissionReview(SweepRecord):
    """A source/execution-review attestation, separately bound from replayable arithmetic."""

    reviewer: str = Field(min_length=1)
    evidence_packet_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    input_manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    environment_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    accepted: bool
    unresolved_findings: list[str]
    verification_logs: list[FileReceipt] = Field(min_length=1)


def selected_projection_identity(selection: WidthSelectionReceipt) -> ProjectionIdentity:
    candidates = [item for item in selection.candidates if item.sketch_dimension == selection.selected_width]
    if selection.status != "passed" or len(candidates) != 1:
        raise ValueError("A unique passing width is required for the production map")
    candidate = candidates[0]
    mode = load_projection_acceptance_mode(_verify_file(selection.plan.policy, None))
    response_mode = load_response_acceptance_mode(_verify_file(selection.plan.policy, None))
    if mode != selection.acceptance_mode or response_mode != selection.response_acceptance_mode:
        raise ValueError("Selected acceptance modes differ from their bound policy")
    expected_error_status = (
        "unquantified" if response_mode == "bounded_same_pass_with_unquantified_response_error" else None
    )
    if selection.component_native_error_status != expected_error_status:
        raise ValueError("Selected component-error claim differs from its numerical policy")
    status = candidate_admission_status(candidate, mode, response_mode)
    if status != "passed":
        raise ValueError("A unique passing width is required for the production map")
    if mode == "direct_results_with_sketch_diagnostics" and candidate.sketch_dimension != max(
        selection.plan.candidate_widths
    ):
        raise ValueError("Direct-results mode requires the largest configured sketch width")
    maximal = selection.plan.maximal_projection
    return maximal.model_copy(
        update={
            "sketch_dimension": candidate.sketch_dimension,
            "metadata": {
                **maximal.metadata,
                "selected_coordinate_sha256": candidate.selected_coordinate_sha256,
                "nested_prefix_rescaling": candidate.maximal_prefix_rescaling,
            },
        }
    )


def verify_production_evidence(
    packet: ProductionEvidence, options: CompanySweepOptions, environment_sha256: str
) -> VerifiedSelections:
    selections = verify_selection_evidence(packet.selections)
    width = selections.width
    allocation = selections.prefix_allocation.candidates[selections.prefix_allocation.selected_index]
    config = RLTrainConfig.model_validate(load_yaml(_verify_file(packet.configuration, None)))
    if config.company_sweep is None or config.company_sweep.mode != "qualification":
        raise ValueError("Production needs the actual qualification configuration")
    qualified_options = config.company_sweep.model_copy(
        update={
            "sketch_dimension": width.selected_width,
            "prefix_samples_per_prompt": allocation.selection.samples_per_prompt,
            "prefix_differentiated_per_prompt": allocation.selection.differentiated_per_prompt,
            "prefix_window_tokens": allocation.selection.window_tokens,
        }
    )
    if measurement_runtime_digest(qualified_options) != measurement_runtime_digest(options):
        raise ValueError("Production changes measurement or runtime settings beyond its measured selections")
    if (
        width.plan.source_sha256 != options.source_sha256
        or width.plan.policy.sha256 != file_sha256(CAMPAIGN_PATH / "qualification_policy.yaml")
        or width.selected_width != options.sketch_dimension
        or width.plan.maximal_projection.maximum_sketch_dimension != options.maximum_sketch_dimension
        or width.plan.maximal_projection.seed != options.projection_seed
        or allocation.selection.samples_per_prompt != options.prefix_samples_per_prompt
        or allocation.selection.differentiated_per_prompt != options.prefix_differentiated_per_prompt
        or allocation.selection.window_tokens != options.prefix_window_tokens
        or allocation.selection.request_batch_size != options.prefix_request_batch_size
    ):
        raise ValueError("Production options differ from the measured and confirmed selections")
    environment = EnvironmentSnapshot.model_validate(load_yaml(_verify_file(packet.environment, None)))
    if record_digest(environment) != environment_sha256:
        raise ValueError("Production runtime differs from its actual qualification environment")
    for pilot in [*selections.prefix_allocation.candidates, selections.prefix_confirmation.confirmation]:
        if EnvironmentSnapshot.model_validate(load_yaml(_verify_file(pilot.environment, None))) != environment:
            raise ValueError("Prefix measurements used another environment")
    verify_sampler_parity(
        _verify_file(packet.sampler, None),
        source_sha256=options.source_sha256,
        input_manifest_sha256=options.input_manifest_sha256,
        environment_sha256=environment_sha256,
        policy_path=CAMPAIGN_PATH / "qualification_policy.yaml",
    )
    # Selection replays the policy-bound response decision; accounting and closure remain separate requirements.
    for selection in (width, selections.width_confirmation.confirmation):
        for evidence in load_width_evidence(selection.plan, selection.evidence_files):
            if (
                evidence.environment is None
                or EnvironmentSnapshot.model_validate(load_yaml(_verify_file(evidence.environment, None)))
                != environment
            ):
                raise ValueError("Width calibration or confirmation lacks its matching actual runtime environment")
            if evidence.response_inputs is None:
                raise ValueError("Production requires the original calibration archives")
            verify_collection_arithmetic(evidence.response_inputs)
    acceptance = _verify_qualification_recovery(packet)
    states = []
    for files in packet.states:
        inputs = load_response_inputs(files.collection_root, CAMPAIGN_PATH / "qualification_policy.yaml")
        state = inputs.readout.spec.state
        states.append(state)
        if (
            state.source_sha256 != options.source_sha256
            or state.run_id != acceptance.run_id
            or state.configuration_sha256 != configuration_digest(config)
            or inputs.readout.spec.projection != width.plan.maximal_projection
            or state not in [item.state for item in width.states]
        ):
            raise ValueError("Complete execution is disconnected from the qualified source, run, states or map")
        primary = {_verify_file(item, packet.qualification_run_root).parent for item in acceptance.collections}
        if any(
            archive.root not in primary
            for archive in [inputs.readout, *([] if inputs.train is None else [inputs.train])]
        ):
            raise ValueError("Qualification state uses a diagnostic replay instead of its primary trajectory")
        verify_collection_arithmetic(inputs)
        for role in ("full_readout", "prefix", *(() if inputs.train is None else ("train",))):
            archive = read_company_sweep_archive(files.collection_root / role)
            scalars = CollectionScalars.model_validate(archive.read_scalars().payload)
            if scalars.sequence_logprobs is None or set(scalars.sequence_logprobs) != {
                row.row_id for row in archive.spec.rows if row.score_expected
            }:
                raise ValueError("Differentiated likelihoods must cover every scored row exactly once")
            if any(row.sampled_logprobs is None for row in archive.spec.rows if row.score_expected):
                raise ValueError("Differentiated likelihoods are missing their original sampler factors")
        _verify_measured_resources(files, state, options)
        if state.phase == "pre_update":
            if files.complete_update is None or inputs.train is None:
                raise ValueError("The measured update lacks a complete native-update comparison")
            policy = load_yaml(CAMPAIGN_PATH / "qualification_policy.yaml")
            accept_native_variation = (
                options.trainer_runtime == "native"
                and policy["numerical"]["update_preservation"]["native_variation"]
                == "reported_for_selected_native_bf16"
            )
            update = verify_complete_update(
                _verify_file(files.complete_update, None), state, accept_native_variation=accept_native_variation
            )
            if update.collection_mode == "primary_collection_v1":
                if update_response_collection_root(files.collection_root.parent, update) != files.collection_root:
                    raise ValueError("Update preservation is disconnected from the primary collection")
            archives = {
                role: read_company_sweep_archive(files.collection_root / role)
                for role in ("train", "full_readout", "prefix")
            }
            if (
                update.collection_sha256 != {role: record_digest(archive.spec) for role, archive in archives.items()}
                or update.training_row_count != len(inputs.train.spec.rows)
                or update.training_tokens != sum(len(row.completion_tokens) for row in inputs.train.spec.rows)
            ):
                raise ValueError("Complete native-update comparison used a different training batch")
        elif files.complete_update is not None:
            raise ValueError("Terminal qualification cannot declare another optimizer update")
    if {(state.step, state.phase) for state in states} != {
        (acceptance.scheduled_steps[0], "pre_update"),
        (acceptance.terminal_step, "terminal"),
    }:
        raise ValueError("Execution evidence must cover exactly the complete update and resumed terminal state")
    return selections


def assemble_production_admission(
    options: CompanySweepOptions, packet_path: Path, review_path: Path
) -> ProductionAdmission:
    packet_file = _receipt(packet_path, None)
    packet = ProductionEvidence.model_validate(load_yaml(packet_path))
    review = IndependentAdmissionReview.model_validate(load_yaml(review_path))
    if (
        not review.accepted
        or review.unresolved_findings
        or review.evidence_packet_sha256 != packet_file.sha256
        or review.source_sha256 != options.source_sha256
        or review.input_manifest_sha256 != options.input_manifest_sha256
    ):
        raise ValueError("Independent review has not accepted these exact source, inputs and execution evidence")
    for log in review.verification_logs:
        _verify_file(log, None)
    selections = verify_production_evidence(packet, options, review.environment_sha256)
    response_mode = selections.width.response_acceptance_mode
    required = required_gpu_checks(response_mode)
    paths = {name: packet_path for name in required}
    paths["sampler_scorer_measurements"] = _verify_file(packet.sampler, None)
    paths["cpu_independent_review"] = review_path
    return ProductionAdmission(
        source_sha256=options.source_sha256,
        input_manifest_sha256=options.input_manifest_sha256,
        baseline_sha256=file_sha256(CAMPAIGN_PATH / "selected_baseline.yaml"),
        maximum_sketch_dimension=options.maximum_sketch_dimension,
        sketch_dimension=options.sketch_dimension,
        projection_seed=options.projection_seed,
        prefix_samples_per_prompt=options.prefix_samples_per_prompt,
        prefix_differentiated_per_prompt=options.prefix_differentiated_per_prompt,
        prefix_window_tokens=options.prefix_window_tokens,
        measurement_runtime_sha256=measurement_runtime_digest(options),
        environment_sha256=review.environment_sha256,
        projection_identity_sha256=record_digest(selected_projection_identity(selections.width)),
        response_acceptance_mode=response_mode,
        component_native_error_status=selections.width.component_native_error_status,
        evidence=[
            QualificationEvidence(name=name, path=paths[name], sha256=file_sha256(paths[name]), status="passed")
            for name in sorted(required)
        ],
    )


def verify_semantic_admission(receipt: ProductionAdmission, options: CompanySweepOptions) -> None:
    evidence = {item.name: item for item in receipt.evidence}
    replayed = assemble_production_admission(
        options,
        evidence["nested_projection_selection_and_confirmation"].path,
        evidence["cpu_independent_review"].path,
    )
    if receipt != replayed:
        raise ValueError("Production admission differs from replay of its complete semantic evidence")


def write_production_admission(
    options_path: Path, packet_path: Path, review_path: Path, output: Path
) -> ProductionAdmission:
    if output.exists():
        raise FileExistsError(f"Preserve previous production admission: {output}")
    receipt = assemble_production_admission(
        CompanySweepOptions.model_validate(load_yaml(options_path)), packet_path, review_path
    )
    _durable_model(output, receipt)
    return receipt


def _verify_qualification_recovery(packet: ProductionEvidence) -> RunAcceptance:
    accepted = RunAcceptance.model_validate(load_yaml(_verify_file(packet.acceptance, None)))
    if (
        len(accepted.scheduled_steps) != 1
        or accepted.terminal_step != accepted.scheduled_steps[0] + 1
        or not accepted.continuations
    ):
        raise ValueError("Qualification needs one complete update followed by a resumed terminal readout")
    actual = verify_run_acceptance_tree(
        packet.qualification_run_root, accepted.attempt_id, accepted.scheduled_steps, accepted.terminal_step
    )
    if actual != accepted:
        raise ValueError("Declared execution differs from the actual archive and checkpoint lineage")
    publication = SnapshotPublication.model_validate(load_yaml(_verify_file(packet.publication, None)))
    restore = SnapshotRestore.model_validate(load_yaml(_verify_file(packet.restore, None)))
    destination = Path(restore.destination)
    if (
        destination.resolve() == packet.qualification_run_root.resolve()
        or destination.is_relative_to(packet.qualification_run_root)
        or restore.s3_uri != publication.s3_uri
        or restore.snapshot_sha256 != publication.snapshot_sha256
        or restore.acceptance != accepted
        or publication.accepted_marker_key is None
    ):
        raise ValueError("S3 recovery does not bind an accepted snapshot restored into a separate destination")
    snapshot = build_sweep_snapshot(destination, accepted)
    if (
        record_digest(snapshot) != restore.snapshot_sha256
        or len(snapshot.files) != restore.file_count
        or restore.file_count != publication.file_count
        or sum(file.size_bytes for file in snapshot.files) != restore.verified_bytes
        or restore.verified_bytes != publication.verified_bytes
    ):
        raise ValueError("Restored bytes differ from the publication and fresh-readback receipts")
    _verify_snapshot_tree(destination, snapshot)
    return accepted


def _verify_measured_resources(files: StateAdmissionFiles, state: SweepState, options: CompanySweepOptions) -> None:
    numerical = NumericalCollectionReceipt.model_validate(load_yaml(_verify_file(files.numerical, None)))
    metrics = CompanyStateMetrics.model_validate(load_yaml(_verify_file(files.metrics, None)))
    capacity = ResourceCapacity.model_validate(load_yaml(_verify_file(files.capacity, None)))
    if numerical.state != state or metrics.state != state or not metrics.acquisition_cost_scope:
        raise ValueError("Measured timing and memory evidence lacks its exact collection state and scope")
    roles = ["full_readout", "prefix", *(["train"] if state.phase == "pre_update" else [])]
    if len(numerical.archives) != len(roles) or {Path(path).resolve() for path in numerical.archives} != {
        (files.collection_root / role).resolve() for role in roles
    }:
        raise ValueError("Timing and memory receipt belongs to different collections at the same model state")
    required = {
        "diagnostic_forward",
        "diagnostic_backward_excluding_reconstruction_hooks",
        "reconstruction_hooks",
        "projection",
        "storage",
        "full_readout_total",
        "prefix_total",
    }
    if state.phase == "pre_update":
        required |= {"training_total", "direct_contractions"}
    if not required <= numerical.timings_seconds.keys() or any(
        not math.isfinite(value) or value < 0
        for value in [*numerical.timings_seconds.values(), *metrics.values.values()]
    ):
        raise ValueError("Collection timing ledger is incomplete or invalid")
    for name, value in numerical.timings_seconds.items():
        if metrics.values[f"time/company_sweep_{name}"] != value:
            raise ValueError("Collection timing summary differs from its numerical receipt")
    if capacity.cgroup_limit_bytes is not None and capacity.cgroup_used_bytes is None:
        raise ValueError("Finite cgroup limit lacks an actual usage observation")
    host_total = capacity.host_total_bytes
    host_available = capacity.host_available_bytes
    if capacity.cgroup_limit_bytes is not None and capacity.cgroup_used_bytes is not None:
        host_total = min(host_total, capacity.cgroup_limit_bytes)
        host_available = min(host_available, capacity.cgroup_limit_bytes - capacity.cgroup_used_bytes)
    if (
        capacity.disk_free_bytes < options.minimum_disk_free_bytes
        or host_total < options.minimum_host_bytes
        or host_available < options.minimum_host_available_bytes
        or not 0 < numerical.memory_bytes["host_peak_rss"] <= host_total
        or not 0 < numerical.memory_bytes["cuda_peak_allocated"] <= numerical.memory_bytes["cuda_peak_reserved"]
        or numerical.memory_bytes["cuda_peak_reserved"] > capacity.gpu_total_bytes
        or metrics.values["memory/company_sweep_host_peak_kib"] * 1024 > host_total
        or metrics.values["memory/company_sweep_cuda_peak_reserved_bytes"] > capacity.gpu_total_bytes
    ):
        raise ValueError("Actual collection memory or disk observations do not satisfy the reserved resources")


def verify_selection_evidence(files: SelectionAdmissionFiles) -> VerifiedSelections:
    selection_path = _verify_file(files.width_selection, None)
    width = verify_projection_selection(selection_path)
    confirmation = verify_projection_confirmation(selection_path, _verify_file(files.width_confirmation, None))
    prefix = verify_prefix_confirmation(_verify_file(files.prefix_confirmation, None))
    allocation = PrefixAllocationSelection.model_validate(load_yaml(_verify_file(prefix.selection, None)))
    if width.status != "passed" or confirmation.status != "passed":
        raise ArithmeticError("Projection selection and independent confirmation have not both passed")
    selected_projection_identity(width)
    if not prefix.cost_within_measured_budget:
        raise ArithmeticError("Confirmed prefix allocation exceeds its measured budget")
    if (
        prefix.confirmation.comparison.sketch_dimension != width.selected_width
        or prefix.confirmation.projection != width.plan.maximal_projection
        or prefix.confirmation.comparison.state.source_sha256 != width.plan.source_sha256
        or allocation.policy.sha256 != width.plan.policy.sha256
        or {state.state.configuration_sha256 for state in width.states}
        != {prefix.confirmation.comparison.state.configuration_sha256}
        or {state.state.run_id for state in width.states} != {prefix.confirmation.comparison.state.run_id}
    ):
        raise ValueError("Prefix and width selections use different source, policy, configuration, run or map")
    # Efficiency gains remain explicitly met/unmet/unresolved, independently of valid measured selection.
    _require_native_gates(width)
    _require_native_gates(confirmation.confirmation)
    return VerifiedSelections(
        width=width, width_confirmation=confirmation, prefix_allocation=allocation, prefix_confirmation=prefix
    )


def _require_native_gates(selection: WidthSelectionReceipt) -> None:
    evidence = {item.controls_sha256: item for item in load_width_evidence(selection.plan, selection.evidence_files)}
    update_policy = load_yaml(_verify_file(selection.plan.policy, None))["numerical"]["update_preservation"]
    for state in selection.states:
        native = state.separate_native_gates
        inputs = evidence[state.controls_sha256].response_inputs
        if native is None or inputs is None:
            raise ValueError("Native qualification requires original row controls and a bound coordinate basis")
        if (
            selection.response_acceptance_mode == "bounded_same_pass_with_unquantified_response_error"
            or (
                "native_variation" in update_policy
                and update_policy["native_variation"] == "reported_for_selected_native_bf16"
            )
        ) and native.gradient_comparison != "same_pass_v1":
            raise ValueError("Selected native BF16 admission requires same-pass gradient evidence")
        if (
            native.weighted_total_status != "passed"
            or native.per_parameter_replay != "passed"
            or native.weighted_per_parameter_replay != "passed"
            or not native.row_total_status
            or any(status != "passed" for status in native.row_total_status.values())
        ):
            raise ArithmeticError("Native score/weighted-gradient agreement is failed or unresolved")
        names = {coordinate.name for coordinate in inputs.readout.spec.basis.parameters}
        if (
            set(native.per_parameter_relative_l2) != set(native.row_total_status)
            or any(set(parameters) != names for parameters in native.per_parameter_relative_l2.values())
            or set(native.weighted_per_parameter_relative_l2) != names
        ):
            raise ValueError("Native per-parameter reports do not cover the complete actual coordinate basis")


def verify_collection_arithmetic(inputs: ResponseInputs) -> None:
    _verify_receiver_closure(inputs)
    train = inputs.train
    if train is None:
        return
    scalar = CollectionScalars.model_validate(train.read_scalars().payload)
    plans = prepare_training_forces(train.spec.rows)
    dots = TypeAdapter(dict[str, dict[str, list[float]]]).validate_python(scalar.data["row_dots"])
    if set(dots) != {plan.group_id for plan in plans} or inputs.learning_rate is None:
        raise ValueError("Scalar response operands do not cover the complete original training groups")
    receivers = {"historical_fixed/pooled"} | {
        f"{convention}/{company}"
        for convention in ("fresh_probability", "fresh_legacy_centered")
        for company in ["pooled", *(plan.company for plan in prepare_receiver_weights(inputs.readout.spec.rows))]
    }
    if any(set(group) != receivers for group in dots.values()):
        raise ValueError("Direct scalar operands omit or substitute a declared receiver")
    replayed = [account_responses(plan, dots[plan.group_id], learning_rate=inputs.learning_rate) for plan in plans]
    saved_responses = TypeAdapter(list[ResponseAccounting]).validate_python(scalar.data["responses"])
    if canonical_response_order(replayed) != canonical_response_order(saved_responses):
        raise ArithmeticError("Stored S/C responses differ from original coefficients and retained direct dots")
    if check_stored_force_closure(train, plans) != TypeAdapter(list[ClosureCheck]).validate_python(
        scalar.data["stored_sketch_closure"]
    ):
        raise ArithmeticError("Stored force-sketch closure differs from archive replay")


def canonical_response_order(results: list[ResponseAccounting]) -> list[ResponseAccounting]:
    # JSON sorts row-dot dictionary keys; response entry lists retain the original receiver iteration order.
    return [
        result.model_copy(
            update={
                "entries": sorted(
                    result.entries,
                    key=lambda entry: (entry.receiver, entry.receiver_company, entry.event, entry.component),
                ),
                "closure": sorted(result.closure, key=lambda check: check.key),
            }
        )
        for result in results
    ]


def _verify_projection_bound(certificate: ProjectionCertificate, inputs: ResponseInputs) -> None:
    projection = inputs.readout.spec.projection
    replayed = projection_certificate(
        source_dimension=projection.source_dimension,
        padded_dimension=projection.padded_dimension,
        maximum_width=projection.maximum_sketch_dimension,
        selected_width=projection.sketch_dimension,
        input_norm_upper=certificate.input_norm_upper,
    )
    if replayed != certificate:
        raise ValueError("Stored projection arithmetic bound differs from its norm and map operands")


def _verify_receiver_closure(inputs: ResponseInputs) -> None:
    archive = inputs.readout
    scalar = CollectionScalars.model_validate(archive.read_scalars().payload)
    saved = TypeAdapter(list[ReceiverClosureCertificate]).validate_python(scalar.data["individual_to_receiver_closure"])
    checks = {check.company: check for check in saved}
    plans = prepare_receiver_weights(archive.spec.rows)
    if len(checks) != len(saved) or set(checks) != {plan.company for plan in plans}:
        raise ValueError("Receiver closure does not cover the all-company panel exactly once")
    width = archive.spec.projection.sketch_dimension
    pooled = torch.zeros(width, dtype=torch.float32)
    pooled_legacy = torch.zeros_like(pooled)
    for plan in plans:
        check = checks[plan.company]
        coefficients = dict(zip(plan.row_ids, plan.probability, strict=True))
        if len(check.ordered_rows) != len(coefficients) or {row.row_id for row in check.ordered_rows} != set(
            coefficients
        ):
            raise ValueError("Receiver arithmetic bounds repeat or omit an original row")
        accumulation = ArithmeticEnvelope(dimension=archive.spec.basis.dimension)
        offline_envelope = ArithmeticEnvelope(dimension=width)
        offline = torch.zeros(width, dtype=torch.float32)
        for row in check.ordered_rows:
            coefficient = coefficients[row.row_id]
            if coefficient_cast(coefficient) != row.coefficient:
                raise ValueError("Receiver arithmetic bound changes the original coefficient")
            _verify_projection_bound(row.projection, inputs)
            accumulation = weighted_sum_step(accumulation, row.projection.input_norm_upper, coefficient).envelope
            sketch = archive.read_row(row.row_id)
            offline_envelope = weighted_sum_step(offline_envelope, fp32_norm_upper(sketch), coefficient).envelope
            offline.add_(sketch, alpha=coefficient)
        receiver = archive.read_aggregate(f"receiver__fresh_probability__{plan.company}")
        _verify_projection_bound(check.receiver_projection, inputs)
        replayed = receiver_closure_certificate(
            company=plan.company,
            rows=check.ordered_rows,
            accumulation=accumulation,
            receiver_projection=check.receiver_projection,
            offline_sum=offline_envelope,
            observed_difference_norm_upper=fp32_difference_norm_upper(receiver, offline),
        )
        if replayed != check or not replayed.passed:
            raise ArithmeticError("Archived receiver closure does not pass replay of its actual arithmetic operands")
        legacy = receiver / plan.legacy_to_probability
        if not torch.equal(legacy, archive.read_aggregate(f"receiver__fresh_legacy_centered__{plan.company}")):
            raise ArithmeticError("Legacy receiver sketch does not preserve its declared normalization")
        pooled.add_(receiver, alpha=plan.pooled_company_weight)
        pooled_legacy.add_(legacy, alpha=plan.pooled_company_weight)
    if not torch.equal(pooled, archive.read_aggregate("receiver__fresh_probability__pooled")) or not torch.equal(
        pooled_legacy, archive.read_aggregate("receiver__fresh_legacy_centered__pooled")
    ):
        raise ArithmeticError("Pooled receivers do not match the original equal company weights")


def verify_complete_update(
    receipt_path: Path, state: SweepState, *, accept_native_variation: bool = False
) -> CompleteUpdateReceipt:
    receipt = CompleteUpdateReceipt.model_validate(json.loads(receipt_path.read_bytes()))
    if receipt.state != state or receipt.restored_parameter_sha256 != state.parameter_sha256:
        raise ValueError("Complete-update receipt does not bind its restored state")
    for comparison in (receipt.native_repeat, receipt.diagnostics_difference):
        _verify_parameter_comparison(comparison)
    if accept_native_variation:
        if not receipt.has_unchanged_update_inputs:
            raise ArithmeticError("Native BF16 admission requires unchanged update inputs before any restoration")
        # Separate native executions can differ; their original comparison status remains in the receipt.
        return receipt
    if not receipt.native_repeat.is_bitwise_equal:
        raise ValueError("Non-bitwise native repeat still needs its separate response-error qualification")
    if not receipt.diagnostics_difference.is_bitwise_equal or receipt.status != "passed":
        raise ArithmeticError("Diagnostics did not preserve the bitwise native update")
    return receipt


def _verify_parameter_comparison(comparison: ParameterComparison) -> None:
    if not all(
        math.isfinite(value) and value >= 0
        for value in (comparison.difference_l2, comparison.maximum_absolute_difference)
    ):
        raise ValueError("Invalid parameter-difference operands")
    if comparison.is_bitwise_equal and (comparison.difference_l2 != 0 or comparison.maximum_absolute_difference != 0):
        raise ValueError("Bitwise equality contradicts retained parameter differences")
