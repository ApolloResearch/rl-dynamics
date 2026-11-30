"""Explicitly bounded qualification stages on one collected state."""

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import torch
import yaml
from pydantic import Field

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.constants import COMPANY_PREFERENCES
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    FileReceipt,
    _durable_model,
    read_checkpoint_custody,
    read_company_sweep_archive,
)
from rl_diversity_toy_companies.rl.company_sweep_collector import (
    CompanySweepCollector,
    NumericalCollectionReceipt,
)
from rl_diversity_toy_companies.rl.company_sweep_config import CAMPAIGN_PATH, file_sha256
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    CoordinateBasis,
    SweepRecord,
    SweepRow,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_prefix_qualification import (
    compare_prefix_archives,
)
from rl_diversity_toy_companies.rl.company_sweep_provenance import qualification_design
from rl_diversity_toy_companies.rl.company_sweep_qualification import (
    CompanyQualificationDriver,
    QualificationWidthControls,
)
from rl_diversity_toy_companies.rl.company_sweep_resources import check_resource_capacity
from rl_diversity_toy_companies.rl.company_sweep_response_qualification import (
    ResponseCaptureLimits,
    bind_historical_response_inputs,
    capture_response_block,
    evaluate_response_widths,
    freeze_response_capture,
    load_projection_acceptance_mode,
    load_response_acceptance_mode,
    load_response_inputs,
    requires_native_response,
    response_capture_count_budget,
    response_capture_omission,
    selected_response_width,
)
from rl_diversity_toy_companies.rl.company_sweep_runtime import configuration_digest
from rl_diversity_toy_companies.rl.company_sweep_selection import WidthSelectionReceipt
from rl_diversity_toy_companies.rl.company_sweep_update_qualification import (
    CompleteUpdateReceipt,
    qualify_complete_update,
    qualify_primary_collection,
)
from rl_diversity_toy_companies.rl.dataset import MultiEnvProblem
from rl_diversity_toy_companies.rl.train import RLTrainConfig


class BoundQualificationDriver(CompanyQualificationDriver):
    def __init__(self, config: RLTrainConfig, source_plan: Path) -> None:
        self.config = config
        self.source_plan = source_plan
        self.invocation_path = config.run_dir / "company_sweep_inputs" / "qualification_driver.yaml"

    def retain_plan(self) -> Path:
        return retain_driver_plan(self.source_plan, self.config)

    def width_controls(self) -> QualificationWidthControls:
        plan = read_retained_driver(self.invocation_path, self.config)
        invocation = QualificationDriverInvocation.model_validate(json.loads(self.invocation_path.read_bytes()))
        selection = _read_width_selection(plan, invocation.width_selection_text)
        return QualificationWidthControls(
            candidate_widths=plan.candidate_widths,
            prior_selection_sha256=None if selection is None else record_digest(selection),
        )

    def check_rows(self, training: int, readout: int, prefix: int, controls: int) -> None:
        check_driver_row_limits(
            read_retained_driver(self.invocation_path, self.config), training, readout, prefix, controls
        )

    def check_before_sampling(
        self,
        collector: CompanySweepCollector,
        training_problems: list[MultiEnvProblem],
        readout_problems: list[MultiEnvProblem],
    ) -> None:
        plan = read_retained_driver(self.invocation_path, self.config)
        invocation = QualificationDriverInvocation.model_validate(json.loads(self.invocation_path.read_bytes()))
        selection = _read_width_selection(plan, invocation.width_selection_text)
        if selection is not None and collector.projection_identity != selection.plan.maximal_projection:
            raise ValueError("Confirmation collector differs from the selected maximal projection")
        budget = scheduled_response_budget(
            config=self.config,
            plan=plan,
            training_problems=training_problems,
            readout_problems=readout_problems,
            basis=collector.basis,
            registered_buffer_sizes=[buffer.numel() * buffer.element_size() for buffer in collector.model.buffers()],
        )
        root = self.invocation_path.parent
        _durable_model(root / "scheduled_workload.yaml", budget)
        update = update_coordinate_budget(collector.model)
        if update.additional_host_payload_bound_bytes > plan.update_extra_host_reservation_bytes:
            raise ValueError("Scheduled native-update snapshot exceeds its reservation before sampling")
        options = self.config.company_sweep
        if options is None:
            raise ValueError("Qualification options are missing")
        capacity = check_resource_capacity(
            self.config.run_dir,
            options.minimum_disk_free_bytes,
            options.minimum_host_bytes,
            options.minimum_host_available_bytes
            + max(plan.update_extra_host_reservation_bytes, plan.response_limits.coordinate_buffer_reservation_bytes),
        )
        _durable_model(root / "capacity_before_sampling.yaml", capacity)

    def qualify(
        self,
        collector: CompanySweepCollector,
        optimizer: torch.optim.Optimizer,
        state: SweepState,
        historical_reference: dict[str, torch.Tensor],
        state_root: Path,
    ) -> None:
        qualify_collected_state(
            config=self.config,
            collector=collector,
            optimizer=optimizer,
            state=state,
            historical_reference=historical_reference,
            state_root=state_root,
            plan_path=self.invocation_path,
            collection_mode="primary_collection_v1",
        )

    def collect_primary(
        self,
        collector: CompanySweepCollector,
        optimizer: torch.optim.Optimizer,
        state: SweepState,
        training_rows: list[SweepRow],
        state_root: Path,
        collect: Callable[[], NumericalCollectionReceipt],
    ) -> NumericalCollectionReceipt:
        if state.phase == "terminal":
            return collect()
        plan = read_retained_driver(self.invocation_path, self.config)
        options = self.config.company_sweep
        if options is None or state.configuration_sha256 != plan.configuration_sha256:
            raise ValueError("Qualification state does not match the declared driver")
        budget = update_coordinate_budget(collector.model)
        if budget.additional_host_payload_bound_bytes > plan.update_extra_host_reservation_bytes or optimizer.state:
            raise ValueError("Primary-update snapshots exceed the frozen reservation or native SGD has state")
        capacity = check_resource_capacity(
            self.config.run_dir,
            options.minimum_disk_free_bytes,
            options.minimum_host_bytes,
            options.minimum_host_available_bytes + plan.update_extra_host_reservation_bytes,
        )
        output = state_root / "qualification" / "driver"
        output.mkdir(parents=True, exist_ok=False)
        _durable_model(output / "plan.yaml", plan)
        _durable_model(output / "update_coordinate_budget.yaml", budget)
        _durable_model(output / "capacity_before_primary.yaml", capacity)
        return qualify_primary_collection(
            collector=collector,
            optimizer=optimizer,
            state=state,
            training_rows=training_rows,
            requested_training_count=self.config.batch_size * self.config.group_size,
            learning_rate=self.config.learning_rate,
            collection_root=state_root / "collections",
            output_root=output / "update",
            collect=collect,
        )


class QualificationDriverPlan(SweepRecord):
    configuration_sha256: str
    policy_sha256: str
    response_helper_sha256: str
    candidate_widths: list[int]
    response_limits: ResponseCaptureLimits
    maximum_training_rows: int = Field(gt=0)
    maximum_full_readout_rows: int = Field(gt=0)
    maximum_prefix_rows: int = Field(gt=0)
    maximum_control_rows: int = Field(gt=0)
    update_extra_host_reservation_bytes: int = Field(gt=0)
    width_selection: FileReceipt | None = Field(default=None, exclude_if=lambda value: value is None)


class QualificationDriverInvocation(SweepRecord):
    plan: QualificationDriverPlan
    source_path: str
    source_sha256: str
    source_text: str
    command: list[str]
    predecessor_invocation_sha256: str | None
    width_selection_text: str | None = Field(default=None, exclude_if=lambda value: value is None)


class ScheduledResponseBudget(SweepRecord):
    configuration_sha256: str
    driver_plan_sha256: str
    basis_sha256: str
    force_schema_sha256: str
    training_problem_sha256: list[str]
    readout_problem_sha256: list[str]
    training_rows: int
    full_readout_rows: int
    prefix_rows: int
    control_row_upper_bound: int
    fresh_receiver_objective_upper_bound: int
    force_objective_upper_bound: int
    native_call_upper_bound: int
    coordinate_payload_upper_bound_bytes: int
    registered_buffer_bytes: int
    largest_buffer_transfer_bytes: int
    additional_host_payload_upper_bound_bytes: int
    scope: str = (
        "Pre-sampling response-capture bound for the actual batch; not all driver stages or measured peak fit. "
        "Model, collector and serving working sets are separate. Actual sampled objectives are checked again before capture."
    )


def scheduled_response_budget(
    *,
    config: RLTrainConfig,
    plan: QualificationDriverPlan,
    training_problems: list[MultiEnvProblem],
    readout_problems: list[MultiEnvProblem],
    basis: CoordinateBasis,
    registered_buffer_sizes: list[int],
) -> ScheduledResponseBudget:
    options = config.company_sweep
    if (
        options is None
        or not training_problems
        or not readout_problems
        or any(size < 0 for size in registered_buffer_sizes)
    ):
        raise ValueError("Scheduled qualification requires real training/panel problems and buffer sizes")
    companies = {problem.company for problem in readout_problems}
    if companies != set(COMPANY_PREFERENCES) or len(companies) != len(readout_problems):
        raise ValueError("Qualification requires one actual panel prompt per company")
    reward_counts = {
        2 + sum(value is not None for value in COMPANY_PREFERENCES[problem.company].values())
        for problem in training_problems
    }
    if reward_counts != {4}:
        raise ValueError("The structural response bound requires the four-reward company schema")
    panel_count, group_count = len(readout_problems), len(training_problems)
    training_rows = group_count * config.group_size
    readout_rows = panel_count * config.readout_group_size
    prefix_rows = panel_count * options.prefix_differentiated_per_prompt
    control_rows = 2 * (len({problem.company for problem in training_problems}) + 2 * panel_count)
    check_driver_row_limits(plan, training_rows, readout_rows, prefix_rows, control_rows)
    receivers = 2 * (panel_count + 1)
    # Total, four rewards and cast residual, each resolved into T/S/C; one complete-force bridge.
    force_channels = (1 + next(iter(reward_counts)) + 1) * 3
    forces = force_channels * group_count + 1
    budget = response_capture_count_budget(
        receiver_objectives=receivers,
        force_objectives=forces,
        receiver_companies=panel_count,
        has_pooled_receiver=True,
        dimension=basis.dimension,
        limits=plan.response_limits,
        maximum_force_subset_objectives=force_channels,
        maximum_force_subset_rows=max(training_rows, readout_rows),
        historical_receiver_count=1,
    )
    buffers = sum(registered_buffer_sizes)
    transfer = max([0, *registered_buffer_sizes])
    payload = budget.coordinate_payload_bound_bytes + buffers + transfer
    if payload > plan.response_limits.coordinate_buffer_reservation_bytes:
        raise ValueError("Scheduled response payload plus buffer transfer exceeds its reservation before sampling")
    return ScheduledResponseBudget(
        configuration_sha256=configuration_digest(config),
        driver_plan_sha256=record_digest(plan),
        basis_sha256=record_digest(basis),
        force_schema_sha256=file_sha256(Path(__file__).with_name("company_sweep_numerics.py")),
        training_problem_sha256=[record_digest(problem) for problem in training_problems],
        readout_problem_sha256=[record_digest(problem) for problem in readout_problems],
        training_rows=training_rows,
        full_readout_rows=readout_rows,
        prefix_rows=prefix_rows,
        control_row_upper_bound=control_rows,
        fresh_receiver_objective_upper_bound=receivers,
        force_objective_upper_bound=forces,
        native_call_upper_bound=budget.native_calls,
        coordinate_payload_upper_bound_bytes=budget.coordinate_payload_bound_bytes,
        registered_buffer_bytes=buffers,
        largest_buffer_transfer_bytes=transfer,
        additional_host_payload_upper_bound_bytes=payload,
    )


class QualificationDriverReceipt(SweepRecord):
    state: SweepState
    plan_sha256: str
    artifacts_sha256: dict[str, str]
    response_selected_width: int | None
    update_preservation_status: Literal["passed", "failed", "unresolved"] | None
    production_admitted: Literal[False] = False
    scope: str = (
        "Declared stages executed; independent confirmation, sampler admission and full-path recovery are separate"
    )


class UpdateCoordinateBudget(SweepRecord):
    parameter_copy_bytes: int
    largest_parameter_coordinates: int
    registered_buffer_bytes: int
    largest_registered_buffer_bytes: int
    additional_host_payload_bound_bytes: int
    scope: str = "Three parameter copies, four FP64 comparison blocks, saved buffers and two largest-buffer copies for state fingerprints; collection working set is separate"


def update_coordinate_budget(model: torch.nn.Module) -> UpdateCoordinateBudget:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if any(parameter.element_size() > 8 for parameter in parameters):
        raise ValueError("Update comparison budget requires parameter elements no larger than FP64")
    payload = sum(parameter.numel() * parameter.element_size() for parameter in parameters)
    largest = max(parameter.numel() for parameter in parameters)
    buffer_sizes = [buffer.numel() * buffer.element_size() for buffer in model.buffers()]
    buffers = sum(buffer_sizes)
    largest_buffer = max([0, *buffer_sizes])
    return UpdateCoordinateBudget(
        parameter_copy_bytes=payload,
        largest_parameter_coordinates=largest,
        registered_buffer_bytes=buffers,
        largest_registered_buffer_bytes=largest_buffer,
        additional_host_payload_bound_bytes=3 * payload + 4 * 8 * largest + buffers + 2 * largest_buffer,
    )


def _read_width_selection(plan: QualificationDriverPlan, text: str | None) -> WidthSelectionReceipt | None:
    if plan.width_selection is None:
        if text is not None:
            raise ValueError("Selection bytes have no declared file identity")
        return None
    if text is None:
        raise ValueError("Width confirmation requires the selection bytes before sampling")
    raw = text.encode()
    if len(raw) != plan.width_selection.size_bytes or hashlib.sha256(raw).hexdigest() != plan.width_selection.sha256:
        raise ValueError("Retained width selection differs from its original bytes")
    selected = WidthSelectionReceipt.model_validate(yaml.safe_load(text))
    # This authorizes a bounded confirmation probe; semantic replay still gates final acceptance.
    if (
        selected.status != "passed"
        or selected.selected_width is None
        or selected.selected_width not in selected.plan.candidate_widths
        or not 0 < selected.selected_width <= selected.plan.maximal_projection.maximum_sketch_dimension
        or plan.candidate_widths != [selected.selected_width]
    ):
        raise ValueError("Width confirmation must probe exactly its declared selected width")
    mode = load_projection_acceptance_mode(CAMPAIGN_PATH / "qualification_policy.yaml")
    if selected.acceptance_mode != mode:
        raise ValueError("Width confirmation acceptance mode differs from its bound policy")
    if selected.response_acceptance_mode != load_response_acceptance_mode(CAMPAIGN_PATH / "qualification_policy.yaml"):
        raise ValueError("Width confirmation response mode differs from its bound policy")
    return selected


def validate_driver_plan(
    plan: QualificationDriverPlan, config: RLTrainConfig, width_selection_text: str | None = None
) -> None:
    if config.company_sweep is None or config.company_sweep.mode != "qualification":
        raise ValueError("The bounded driver is restricted to qualification")
    selected = _read_width_selection(plan, width_selection_text)
    if selected is not None and (
        selected.plan.source_sha256 != config.company_sweep.source_sha256
        or selected.plan.policy.sha256 != plan.policy_sha256
        or any(state.state.configuration_sha256 != plan.configuration_sha256 for state in selected.states)
    ):
        raise ValueError("Selected width comes from different source, policy or effective configuration")
    if (
        plan.configuration_sha256 != configuration_digest(config)
        or plan.policy_sha256 != file_sha256(CAMPAIGN_PATH / "qualification_policy.yaml")
        or plan.response_helper_sha256
        != file_sha256(Path(__file__).with_name("company_sweep_response_qualification.py"))
        or (selected is None and plan.candidate_widths != qualification_design()["candidate_sketch_dimensions"])
    ):
        raise ValueError(
            "Qualification driver differs from its effective configuration, policy, helper or width design"
        )


def retain_driver_plan(path: Path, config: RLTrainConfig) -> Path:
    raw = path.read_bytes()
    plan = QualificationDriverPlan.model_validate(yaml.safe_load(raw))
    selection_text = None if plan.width_selection is None else Path(plan.width_selection.path).read_text()
    validate_driver_plan(plan, config, selection_text)
    predecessor_sha256 = None
    options = config.company_sweep
    if options is None:
        raise ValueError("Qualification options are missing")
    if options.predecessor_custody is not None:
        custody = read_checkpoint_custody(options.predecessor_custody)
        previous = (
            config.run_dir.parent / custody.state.attempt_id / "company_sweep_inputs" / "qualification_driver.yaml"
        )
        prior = QualificationDriverInvocation.model_validate(json.loads(previous.read_bytes()))
        is_confirmation = plan.width_selection is not None and prior.plan.width_selection is None
        comparable_fields = {"candidate_widths", "width_selection"}
        if is_confirmation:
            if prior.plan.model_dump(exclude=comparable_fields) != plan.model_dump(
                exclude=comparable_fields
            ) or not set(plan.candidate_widths).issubset(prior.plan.candidate_widths):
                raise ValueError("Confirmation may only restrict predecessor widths and bind the measured selection")
        elif prior.plan != plan or prior.source_sha256 != hashlib.sha256(raw).hexdigest():
            raise ValueError("Resumed qualification must preserve the exact predecessor driver plan")
        predecessor_sha256 = file_sha256(previous)
    invocation = QualificationDriverInvocation(
        plan=plan,
        source_path=str(path.absolute()),
        source_sha256=hashlib.sha256(raw).hexdigest(),
        source_text=raw.decode(),
        command=sys.argv,
        predecessor_invocation_sha256=predecessor_sha256,
        width_selection_text=selection_text,
    )
    destination = config.run_dir / "company_sweep_inputs" / "qualification_driver.yaml"
    if destination.exists():
        raise FileExistsError("Qualification invocation requires a fresh attempt")
    _durable_model(destination, invocation)
    return destination


def read_retained_driver(path: Path, config: RLTrainConfig) -> QualificationDriverPlan:
    invocation = QualificationDriverInvocation.model_validate(json.loads(path.read_bytes()))
    if (
        hashlib.sha256(invocation.source_text.encode()).hexdigest() != invocation.source_sha256
        or QualificationDriverPlan.model_validate(yaml.safe_load(invocation.source_text)) != invocation.plan
    ):
        raise ValueError("Retained driver source differs from its plan or byte identity")
    validate_driver_plan(invocation.plan, config, invocation.width_selection_text)
    return invocation.plan


def check_driver_row_limits(
    plan: QualificationDriverPlan, training_rows: int, full_readout_rows: int, prefix_rows: int, control_rows: int
) -> None:
    observed = (training_rows, full_readout_rows, prefix_rows, control_rows)
    limits = (
        plan.maximum_training_rows,
        plan.maximum_full_readout_rows,
        plan.maximum_prefix_rows,
        plan.maximum_control_rows,
    )
    if any(count < 0 or count > limit for count, limit in zip(observed, limits, strict=True)):
        raise ValueError("Actual qualification rows exceed the frozen per-stage workload")


def update_response_collection_root(state_root: Path, update: CompleteUpdateReceipt) -> Path:
    if update.collection_mode == "diagnostic_replay_v1":
        if update.primary_numerical_receipt_sha256 is not None or update.primary_archive_manifest_sha256 is not None:
            raise ValueError("Historical replay receipt cannot carry primary-collection claims")
        return state_root / "qualification" / "driver" / "update" / "diagnostic_replay"
    if update.primary_numerical_receipt_sha256 is None or update.primary_archive_manifest_sha256 is None:
        raise ValueError("Primary update receipt lacks numerical or closed-archive identities")
    numerical = NumericalCollectionReceipt.model_validate_json((state_root / "numerical_receipt.yaml").read_bytes())
    if numerical.state != update.state or record_digest(numerical) != update.primary_numerical_receipt_sha256:
        raise ValueError("Primary numerical receipt differs from the bracketed update collection")
    root = state_root / "collections"
    roles = {"train", "full_readout", "prefix"}
    if set(update.primary_archive_manifest_sha256) != roles or set(update.collection_sha256) != roles:
        raise ValueError("Primary update receipt omits a required collection role")
    # The verified archive tree can be freshly restored under another physical root.
    recorded_roots = [Path(path) for path in numerical.archives]
    if (
        len(recorded_roots) != len(roles)
        or {path.name for path in recorded_roots} != roles
        or len({path.parent for path in recorded_roots}) != 1
    ):
        raise ValueError("Primary numerical receipt omits or mixes collection roots")
    for role in roles:
        archive = read_company_sweep_archive(root / role)
        if (
            archive.spec.state != update.state
            or record_digest(archive.spec) != update.collection_sha256[role]
            or file_sha256(root / role / "complete.yaml") != update.primary_archive_manifest_sha256[role]
        ):
            raise ValueError("Primary response operands differ from the bracketed update collection")
    return root


def qualify_collected_state(
    *,
    config: RLTrainConfig,
    collector: CompanySweepCollector,
    optimizer: torch.optim.Optimizer,
    state: SweepState,
    historical_reference: dict[str, torch.Tensor],
    state_root: Path,
    plan_path: Path,
    collection_mode: Literal["diagnostic_replay_v1", "primary_collection_v1"] = "diagnostic_replay_v1",
) -> QualificationDriverReceipt:
    plan = read_retained_driver(plan_path, config)
    options = config.company_sweep
    if options is None or state.configuration_sha256 != plan.configuration_sha256:
        raise ValueError("Qualification state does not match the declared driver")
    output = state_root / "qualification" / "driver"
    is_primary = state.phase == "pre_update" and collection_mode == "primary_collection_v1"
    if is_primary:
        if QualificationDriverPlan.model_validate_json((output / "plan.yaml").read_bytes()) != plan:
            raise ValueError("Primary collection used a different qualification plan")
    else:
        output.mkdir(parents=True, exist_ok=False)
        _durable_model(output / "plan.yaml", plan)
    update_budget = update_coordinate_budget(collector.model)
    if is_primary:
        original_budget = UpdateCoordinateBudget.model_validate_json(
            (output / "update_coordinate_budget.yaml").read_bytes()
        )
        if original_budget != update_budget:
            raise ValueError("Primary collection changed the native-update coordinate budget")
    else:
        _durable_model(output / "update_coordinate_budget.yaml", update_budget)
    if state.phase == "pre_update" and (
        update_budget.additional_host_payload_bound_bytes > plan.update_extra_host_reservation_bytes or optimizer.state
    ):
        raise ValueError(
            "Complete-update snapshots exceed the frozen extra-host budget or native SGD has unexpected state"
        )
    extra_host = max(
        plan.update_extra_host_reservation_bytes if state.phase == "pre_update" else 0,
        plan.response_limits.coordinate_buffer_reservation_bytes,
    )
    capacity = check_resource_capacity(
        config.run_dir,
        options.minimum_disk_free_bytes,
        options.minimum_host_bytes,
        options.minimum_host_available_bytes + extra_host,
    )
    _durable_model(output / "capacity.yaml", capacity)
    collection_root = state_root / "collections"
    selected_width = None
    update_status = None
    if state.phase == "pre_update":
        if load_response_acceptance_mode(CAMPAIGN_PATH / "qualification_policy.yaml") == "exhaustive_native":
            planned_inputs = bind_historical_response_inputs(
                load_response_inputs(collection_root, CAMPAIGN_PATH / "qualification_policy.yaml"),
                configuration_path=config.run_dir / "config.yaml",
                input_manifest_path=options.input_manifest,
                local_reference_path=options.historical_reference_path,
            )
            _durable_model(
                output / "initial_response_plan.yaml",
                freeze_response_capture(
                    planned_inputs,
                    controls=[control for control in planned_inputs.controls if requires_native_response(control)],
                    limits=plan.response_limits,
                ),
            )
        if is_primary:
            update = CompleteUpdateReceipt.model_validate_json(
                (output / "update" / "complete_update.yaml").read_bytes()
            )
            if (
                update.state != state
                or update.restored_parameter_sha256 != state.parameter_sha256
                or update.collection_mode != collection_mode
            ):
                raise ValueError("Primary update control differs from the restored collected state")
        else:
            update = qualify_complete_update(
                collector=collector,
                optimizer=optimizer,
                state=state,
                collection_root=collection_root,
                historical_reference=historical_reference,
                output_root=output / "update",
            )
        update_status = update.status
        policy = load_yaml(CAMPAIGN_PATH / "qualification_policy.yaml")
        accepted_native_variation = (
            options.trainer_runtime == "native"
            and policy["numerical"]["update_preservation"]["native_variation"] == "reported_for_selected_native_bf16"
            and update.has_unchanged_update_inputs
        )
        if update.status == "failed" and not accepted_native_variation:
            raise ArithmeticError("Complete native-update preservation failed; original parameters were restored")
        collection_root = update_response_collection_root(state_root, update)
        inputs = bind_historical_response_inputs(
            load_response_inputs(collection_root, CAMPAIGN_PATH / "qualification_policy.yaml"),
            configuration_path=config.run_dir / "config.yaml",
            input_manifest_path=options.input_manifest,
            local_reference_path=options.historical_reference_path,
        )
        if inputs.response_acceptance_mode == "bounded_same_pass_with_unquantified_response_error":
            _durable_model(output / "response_capture_omission.yaml", response_capture_omission(inputs))
            evidence = []
        else:
            capture_plan = freeze_response_capture(
                inputs,
                controls=[control for control in inputs.controls if requires_native_response(control)],
                limits=plan.response_limits,
            )
            _durable_model(output / "response_plan.yaml", capture_plan)
            capture = capture_response_block(
                collector=collector, inputs=inputs, plan=capture_plan, output_root=output / "response_capture"
            )
            evidence = capture.evidence
        responses = evaluate_response_widths(
            inputs,
            candidate_widths=plan.candidate_widths,
            evidence=evidence,
            accepted_capture_source_sha256=[plan.response_helper_sha256],
        )
        _durable_model(output / "response_widths.yaml", responses)
        selected_width = selected_response_width(responses)
        if selected_width is None:
            raise ArithmeticError("No configured width satisfies the active response acceptance policy")
    if config.vllm_tokenizer_path is None:
        raise ValueError("Prefix qualification requires the bound local tokenizer")
    for width in plan.candidate_widths:
        comparison = compare_prefix_archives(
            full_root=collection_root / "full_readout",
            prefix_root=collection_root / "prefix",
            probability_path=state_root / "prefix_probabilities.yaml",
            tokenizer_directory=Path(config.vllm_tokenizer_path),
            window_tokens=options.prefix_window_tokens,
            sketch_dimension=width,
        )
        _durable_model(output / f"prefix_width_{width}.yaml", comparison)
    receipt = QualificationDriverReceipt(
        state=state,
        plan_sha256=file_sha256(output / "plan.yaml"),
        artifacts_sha256={
            path.relative_to(output).as_posix(): file_sha256(path) for path in sorted(output.rglob("*.yaml"))
        },
        response_selected_width=selected_width,
        update_preservation_status=update_status,
    )
    if read_retained_driver(plan_path, config) != plan:
        raise ValueError("Retained qualification plan changed during execution")
    _durable_model(output / "complete.yaml", receipt)
    return receipt
