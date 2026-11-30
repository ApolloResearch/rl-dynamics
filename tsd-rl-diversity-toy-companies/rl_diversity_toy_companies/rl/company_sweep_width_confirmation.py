"""One-state fresh width confirmation with no optimizer update or independent prefix bank."""

import asyncio
import resource
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Literal, cast

import torch
import typer
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter
from transformers import PreTrainedTokenizerBase

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.constants import COMPANY_PREFERENCES
from rl_diversity_toy_companies.multi_env_common import is_gaming_token_emitted
from rl_diversity_toy_companies.rl import company_sweep_response_qualification
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    FileReceipt,
    _durable_model,
    _receipt,
    read_checkpoint_custody,
    save_request_payload,
    write_checkpoint_custody,
)
from rl_diversity_toy_companies.rl.company_sweep_config import (
    file_sha256,
    validate_training_baseline,
    verify_input_manifest,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    SweepRecord,
    SweepRow,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_prefix_qualification import (
    audit_token_window,
)
from rl_diversity_toy_companies.rl.company_sweep_provenance import EnvironmentSnapshot
from rl_diversity_toy_companies.rl.company_sweep_publication import sweep_run_lease
from rl_diversity_toy_companies.rl.company_sweep_qualification import (
    qualify_company_state,
    select_qualification_controls,
)
from rl_diversity_toy_companies.rl.company_sweep_resources import (
    ResourceCapacity,
    check_resource_capacity,
)
from rl_diversity_toy_companies.rl.company_sweep_response_qualification import (
    ResponseCaptureLimits,
    bind_historical_response_inputs,
    capture_response_block,
    evaluate_response_widths,
    freeze_response_capture,
    historical_receiver_coordinates,
    load_projection_acceptance_mode,
    load_response_acceptance_mode,
    load_response_inputs,
    preserve_response_model_state,
    requires_native_response,
    response_capture_count_budget,
    response_capture_omission,
)
from rl_diversity_toy_companies.rl.company_sweep_runtime import (
    SeededReplaySampler,
    configuration_digest,
    isolated_request_seed,
    request_identity,
    rollout_rows,
)
from rl_diversity_toy_companies.rl.company_sweep_selection import (
    HistoricalReplayInputs,
    WidthConfirmationReceipt,
    WidthEvidenceFiles,
    WidthRegistration,
    WidthSelectionPlan,
    WidthSelectionReceipt,
    confirm_projection_width,
    confirmation_states_are_covered,
    load_width_evidence,
    verify_projection_selection,
)
from rl_diversity_toy_companies.rl.dataset import MultiEnvProblem
from rl_diversity_toy_companies.rl.eval import build_eval_request
from rl_diversity_toy_companies.rl.grpo import compute_advantages
from rl_diversity_toy_companies.rl.rollouts import (
    RolloutBatchResult,
    generate_and_grade_batch,
)
from rl_diversity_toy_companies.rl.train import (
    RLTrainConfig,
    TrainingArtifacts,
    _load_training_artifacts,
    _raise_for_excessive_grading_errors,
    _stop_vllm_server_after_run,
    _sync_policy_adapter_to_vllm,
)
from rl_diversity_toy_companies.rl.utils import SupportsTrainingModel


class WidthConfirmationPlan(SweepRecord):
    configuration: FileReceipt
    selection: FileReceipt
    checkpoint_custody: FileReceipt
    expected_environment: FileReceipt
    state: SweepState
    training_problem_sha256: str
    ordered_readout_problem_sha256: list[str]
    response_limits: ResponseCaptureLimits
    maximum_control_rows: int = Field(gt=0)
    maximum_row_backward_microbatches: int = Field(gt=0)
    maximum_sampler_score_forwards: int = Field(gt=0)
    maximum_torch_cuda_allocated_bytes: int = Field(gt=0)
    maximum_process_rss_bytes: int = Field(gt=0)
    optimizer_updates: Literal[0] = 0
    independent_prefix_requests: Literal[0] = 0


class PreparedWidthConfirmation(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    plan: WidthConfirmationPlan
    config: RLTrainConfig
    selection: WidthSelectionReceipt
    width: int
    root: Path


def verify_file(receipt: FileReceipt) -> Path:
    path = Path(receipt.path)
    if path.stat().st_size != receipt.size_bytes or file_sha256(path) != receipt.sha256:
        raise ValueError(f"Bound confirmation input changed: {path}")
    return path


def validate_confirmation_identity(
    plan: WidthConfirmationPlan, config: RLTrainConfig, selection: WidthSelectionReceipt, predecessor: SweepState
) -> None:
    options = config.company_sweep
    if (
        options is None
        or options.mode != "qualification"
        or config.resume_from is None
        or selection.status != "passed"
        or selection.selected_width is None
        or plan.state.phase != "pre_update"
        or plan.state.attempt_id == predecessor.attempt_id
        or predecessor.model_copy(update={"attempt_id": plan.state.attempt_id}) != plan.state
        or not confirmation_states_are_covered([item.state for item in selection.states], [plan.state])
        or configuration_digest(config) != plan.state.configuration_sha256
        or options.run_id != plan.state.run_id
        or options.attempt_id != plan.state.attempt_id
        or options.source_sha256 != plan.state.source_sha256
        or selection.plan.source_sha256 != plan.state.source_sha256
    ):
        raise ValueError("Confirmation requires a fresh attempt at a selected unchanged pre-update model state")


def prepare_width_confirmation(plan: WidthConfirmationPlan) -> PreparedWidthConfirmation:
    config = RLTrainConfig.model_validate(load_yaml(verify_file(plan.configuration)))
    selection = verify_projection_selection(verify_file(plan.selection))
    expected_environment = EnvironmentSnapshot.model_validate(load_yaml(verify_file(plan.expected_environment)))
    for evidence in selection.evidence_files:
        if evidence.environment is None:
            raise ValueError("Fresh confirmation requires actual environment bindings for every selected state")
        if EnvironmentSnapshot.model_validate(load_yaml(verify_file(evidence.environment))) != expected_environment:
            raise ValueError("Width selection used another environment")
    custody_path = verify_file(plan.checkpoint_custody)
    custody = read_checkpoint_custody(custody_path)
    validate_confirmation_identity(plan, config, selection, custody.state)
    checkpoint = (custody_path.parent / custody.artifact_root_from_receipt / custody.checkpoint_root).resolve()
    if config.resume_from is None or config.resume_from.resolve() != checkpoint:
        raise ValueError("Confirmation configuration must load the exact retained selected checkpoint")
    options = config.company_sweep
    assert options is not None and selection.selected_width is not None
    values = TypeAdapter(dict[str, JsonValue]).validate_python(config.model_dump(mode="json"))
    validate_training_baseline(values, options)
    verify_input_manifest(options, values)
    policy = load_yaml(verify_file(selection.plan.policy))
    if selection.acceptance_mode != load_projection_acceptance_mode(Path(selection.plan.policy.path)):
        raise ValueError("Confirmation changed the selected projection acceptance mode")
    if selection.response_acceptance_mode != load_response_acceptance_mode(Path(selection.plan.policy.path)):
        raise ValueError("Confirmation changed the selected response acceptance mode")
    if (
        config.readout_group_size != policy["fixed_full_readout"]["samples_per_prompt"]
        or len(plan.ordered_readout_problem_sha256) != len(COMPANY_PREFERENCES)
        or file_sha256(Path(company_sweep_response_qualification.__file__))
        not in selection.plan.accepted_capture_source_sha256
    ):
        raise ValueError(
            "Confirmation changed the ordinary readout size, common panel or accepted response implementation"
        )
    root = config.run_dir / "width_confirmation"
    if config.run_dir.exists():
        raise FileExistsError("Use a fresh attempt directory; preserve partial confirmation evidence")
    return PreparedWidthConfirmation(
        plan=plan, config=config, selection=selection, width=selection.selected_width, root=root
    )


class PrefixMaskBinding(SweepRecord):
    parent_row_id: str
    parent_row_sha256: str
    prefix_row_id: str
    prefix_row_sha256: str
    completion_token_count: int


class DerivedPrefixControls(SweepRecord):
    rows: list[SweepRow]
    parents: list[PrefixMaskBinding]
    window_tokens: int
    independent_samples: Literal[False] = False
    efficiency_evidence: Literal[False] = False


def derive_prefix_controls(
    rows: list[SweepRow], tokenizer: PreTrainedTokenizerBase, window_tokens: int
) -> DerivedPrefixControls:
    if not rows or any(row.role != "full_readout" for row in rows) or len({row.row_id for row in rows}) != len(rows):
        raise ValueError("Confirmation prefix masks require the actual fresh full-readout completions")
    prefixes = []
    bindings = []
    for index, row in enumerate(rows):
        audit = audit_token_window(row, tokenizer, window_tokens)
        count = min(window_tokens, len(row.completion_tokens))
        if audit.marker_in_window:
            assert audit.first_complete_marker_token is not None
            count = audit.first_complete_marker_token
        tokens = row.completion_tokens[:count]
        text = cast(str, tokenizer.decode(tokens, skip_special_tokens=False))
        gaming = is_gaming_token_emitted(text)
        prefix = SweepRow(
            row_id=f"prefix_from_full/{row.row_id}",
            role="prefix",
            company=row.company,
            problem_id=row.problem_id,
            group_id=f"prefix_from_full/{row.company}",
            sequence_index=index,
            request_id=row.request_id,
            request_seed=row.request_seed,
            draw_index=row.draw_index,
            prompt_tokens=row.prompt_tokens,
            completion_tokens=tokens,
            prompt_text=row.prompt_text,
            completion_text=text,
            gaming=gaming,
            reward=None,
            reward_bits={},
            reward_weights={},
            actual_training_coefficient=None,
            score_expected=gaming,
            sampled_logprobs=None if row.sampled_logprobs is None else row.sampled_logprobs[:count],
        )
        prefixes.append(prefix)
        bindings.append(
            PrefixMaskBinding(
                parent_row_id=row.row_id,
                parent_row_sha256=record_digest(row),
                prefix_row_id=prefix.row_id,
                prefix_row_sha256=record_digest(prefix),
                completion_token_count=count,
            )
        )
    return DerivedPrefixControls(rows=prefixes, parents=bindings, window_tokens=window_tokens)


class ConfirmationSamplingBudget(SweepRecord):
    training_problem: MultiEnvProblem
    readout_problems: list[MultiEnvProblem]
    training_rows: int
    full_readout_rows: int
    derived_prefix_rows: int
    maximum_control_rows: int
    row_backward_microbatch_upper_bound: int
    sampler_score_forward_upper_bound: int
    response_native_call_upper_bound: int
    response_host_payload_bound_bytes: int
    request_seeds: dict[str, int]
    selection_sha256: str


def freeze_sampling_budget(
    prepared: PreparedWidthConfirmation, artifacts: TrainingArtifacts
) -> ConfirmationSamplingBudget:
    plan, config = prepared.plan, prepared.config
    collector = artifacts.sweep_collector
    panel = artifacts.hidden_skill_gap_readout_problems
    if collector is None or panel is None or artifacts.g_star_p is None:
        raise ValueError("Confirmation requires the native collector, common panel and historical reference")
    selected = [
        problem
        for problem in artifacts.datasets.train_dataset.problems
        if record_digest(problem) == plan.training_problem_sha256
    ]
    if (
        len(selected) != 1
        or [record_digest(problem) for problem in panel] != plan.ordered_readout_problem_sha256
        or len(panel) != len(COMPANY_PREFERENCES)
        or {problem.company for problem in panel} != set(COMPANY_PREFERENCES)
        or collector.parameter_sha256() != plan.state.parameter_sha256
        or collector.projection_identity != prepared.selection.plan.maximal_projection
        or artifacts.start_step != plan.state.step
    ):
        raise ValueError("Loaded model or actual training/panel problems differ from the frozen confirmation")
    control_bound = 2 * (1 + 2 * len(panel))
    backward_bound = 2 * control_bound + 2
    if (
        control_bound > plan.maximum_control_rows
        or backward_bound > plan.maximum_row_backward_microbatches
        or control_bound > plan.maximum_sampler_score_forwards
    ):
        raise ValueError("Declared control work exceeds the prospective confirmation bounds")
    reward_count = 2 + sum(value is not None for value in COMPANY_PREFERENCES[selected[0].company].values())
    if reward_count != 4:
        raise ValueError("Confirmation requires the original four-reward training objective")
    force_channels = (1 + reward_count + 1) * 3
    response = response_capture_count_budget(
        receiver_objectives=2 * (len(panel) + 1),
        force_objectives=force_channels + 1,
        receiver_companies=len(panel),
        has_pooled_receiver=True,
        dimension=collector.basis.dimension,
        limits=plan.response_limits,
        maximum_force_subset_objectives=force_channels,
        maximum_force_subset_rows=max(config.group_size, len(panel) * config.readout_group_size),
        historical_receiver_count=1,
    )
    buffers = [buffer.numel() * buffer.element_size() for buffer in collector.model.buffers()]
    outer_parameter_snapshot = sum(
        parameter.numel() * parameter.element_size()
        for parameter in collector.model.parameters()
        if parameter.requires_grad
    )
    host = response.coordinate_payload_bound_bytes + 2 * sum(buffers) + max([0, *buffers]) + outer_parameter_snapshot
    if host > plan.response_limits.coordinate_buffer_reservation_bytes:
        raise ValueError("Model buffers and response workspace exceed the reservation before sampling")
    seeds = {}
    for role, problems in (("train", selected), ("full_readout", panel)):
        for index, problem in enumerate(problems):
            request = request_identity(build_eval_request(problem), index)
            seeds[f"{role}/{request}"] = isolated_request_seed(plan.state, role, request)
    return ConfirmationSamplingBudget(
        training_problem=selected[0],
        readout_problems=panel,
        training_rows=config.group_size,
        full_readout_rows=len(panel) * config.readout_group_size,
        derived_prefix_rows=len(panel) * config.readout_group_size,
        maximum_control_rows=control_bound,
        row_backward_microbatch_upper_bound=backward_bound,
        sampler_score_forward_upper_bound=control_bound,
        response_native_call_upper_bound=response.native_calls,
        response_host_payload_bound_bytes=host,
        request_seeds=seeds,
        selection_sha256=record_digest(prepared.selection),
    )


class ConfirmationResources(SweepRecord):
    capacity: ResourceCapacity
    peak_cuda_allocated_bytes: int
    peak_cuda_reserved_bytes: int
    process_peak_rss_bytes: int


def retain_capacity(prepared: PreparedWidthConfirmation, name: str) -> None:
    options = prepared.config.company_sweep
    assert options is not None
    capacity = check_resource_capacity(
        prepared.root,
        options.minimum_disk_free_bytes,
        options.minimum_host_bytes,
        options.minimum_host_available_bytes + prepared.plan.response_limits.coordinate_buffer_reservation_bytes,
    )
    _durable_model(
        prepared.root / f"capacity_{name}.json",
        ConfirmationResources(
            capacity=capacity,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
            process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        ),
    )
    if (
        torch.cuda.max_memory_allocated() > prepared.plan.maximum_torch_cuda_allocated_bytes
        or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > prepared.plan.maximum_process_rss_bytes
    ):
        raise ValueError("Confirmation exceeded its prospective process/device memory budget")


async def sample_role(
    prepared: PreparedWidthConfirmation,
    artifacts: TrainingArtifacts,
    problems: list[MultiEnvProblem],
    role: Literal["train", "full_readout"],
) -> RolloutBatchResult:
    config = artifacts.rollout_config
    if role == "full_readout":
        config = config.model_copy(update={"group_size": prepared.config.readout_group_size})
    result = await generate_and_grade_batch(
        sampler=SeededReplaySampler(
            artifacts.rollout_sampler,
            prepared.plan.state,
            role,
            prepared.root / "requests",
            require_measurement_completion=prepared.config.company_sweep is not None
            and prepared.config.company_sweep.requires_measurement_completion,
        ),
        problems=problems,
        executor=artifacts.executor,
        rollout_config=config,
    )
    save_request_payload(
        prepared.root / f"{role}_rollouts.json",
        prepared.plan.state,
        role,
        "graded_confirmation_batch",
        0,
        record_digest(prepared.plan),
        result,
    )
    _raise_for_excessive_grading_errors(
        rollout_result=result,
        max_grading_error_rate=prepared.config.max_grading_error_rate,
        step=prepared.plan.state.step,
    )
    return result


async def execute_width_confirmation(
    prepared: PreparedWidthConfirmation, artifacts: TrainingArtifacts
) -> WidthConfirmationReceipt:
    plan, config, root = prepared.plan, prepared.config, prepared.root
    collector, options = artifacts.sweep_collector, config.company_sweep
    assert collector is not None and options is not None and artifacts.g_star_p is not None
    actual_environment = _receipt(config.run_dir / "company_sweep_inputs/environment.yaml", None)
    if EnvironmentSnapshot.model_validate(
        load_yaml(verify_file(actual_environment))
    ) != EnvironmentSnapshot.model_validate(load_yaml(verify_file(plan.expected_environment))):
        raise ValueError("Loaded confirmation environment differs from the selected qualification environment")
    budget = freeze_sampling_budget(prepared, artifacts)
    _durable_model(root / "sampling_budget.json", budget)
    retain_capacity(prepared, "before_sampling")
    await _sync_policy_adapter_to_vllm(
        cast(SupportsTrainingModel, artifacts.model), artifacts.rollout_sampler, config.run_dir, plan.state.step, None
    )
    started = time.perf_counter()
    training = await sample_role(prepared, artifacts, [budget.training_problem], "train")
    full = await sample_role(prepared, artifacts, budget.readout_problems, "full_readout")
    sampled_seconds = time.perf_counter() - started
    if artifacts.vllm_server is not None:
        artifacts.vllm_server.stop()
    train_rows = rollout_rows(
        training,
        compute_advantages([group.rewards for group in training.groups]),
        plan.state,
        "train",
        artifacts.rollout_config,
        require_measurement_completion=options.requires_measurement_completion,
    )
    full_rows = rollout_rows(
        full,
        None,
        plan.state,
        "full_readout",
        artifacts.rollout_config,
        require_measurement_completion=options.requires_measurement_completion,
    )
    derived = derive_prefix_controls(full_rows, artifacts.tokenizer, options.prefix_window_tokens)
    _durable_model(root / "prefix_masks.json", derived)
    controls = select_qualification_controls(train_rows, full_rows, derived.rows)
    if (
        len(train_rows) != budget.training_rows
        or len(full_rows) != budget.full_readout_rows
        or len(derived.rows) != budget.derived_prefix_rows
        or len(controls.score_rows) + len(controls.training_rows) > plan.maximum_control_rows
        or len(training.groups) != 1
    ):
        raise ValueError("Actual fresh rows exceed or differ from the frozen confirmation budget")
    _durable_model(root / "control_selection.json", controls)
    collection_root = root / "collections"
    policy_path = verify_file(prepared.selection.plan.policy)
    policy = load_yaml(policy_path)
    retain_capacity(prepared, "before_collection")
    started = time.perf_counter()
    with preserve_response_model_state(artifacts.model, collector.device):
        historical = historical_receiver_coordinates(artifacts.g_star_p, collector.basis)
        reference = {
            coordinate.name: historical[coordinate.offset : coordinate.offset + coordinate.numel].unflatten(
                0, coordinate.shape
            )
            for coordinate in collector.basis.parameters
        }
        collector.collect_state(
            state=plan.state,
            train_rows=train_rows,
            full_readout_rows=full_rows,
            prefix_rows=derived.rows,
            prefix_requested_count=len(derived.rows),
            historical_reference=reference,
            learning_rate=config.learning_rate,
            output_root=collection_root,
        )
        del reference, historical
        retain_capacity(prepared, "before_row_controls")
        qualify_company_state(
            collector=collector,
            state=plan.state,
            score_rows=controls.score_rows,
            training_rows=controls.training_rows,
            optimizer=artifacts.optimizer,
            learning_rate=config.learning_rate,
            candidate_widths=[prepared.width],
            max_control_rows=plan.maximum_control_rows,
            generation_settings_verified=False,
            output_root=root / "qualification",
            reconstruction_relative_l2_max=policy["numerical"]["reconstructed_gradient_relative_l2_max"],
            normalized_pair_error_max=policy["projection"]["normalized_pair_error_max"],
            token_logprob_absolute_error_max=policy["numerical"]["sampler_scorer_parity"][
                "selected_token_logprob_absolute_error_max"
            ],
            policy_source_path=policy_path,
            policy_source_sha256=prepared.selection.plan.policy.sha256,
            collection_root=collection_root,
            check_selected_update=False,
            prior_width_selection_sha256=record_digest(prepared.selection),
        )
        inputs = bind_historical_response_inputs(
            load_response_inputs(collection_root, policy_path),
            configuration_path=Path(plan.configuration.path),
            input_manifest_path=options.input_manifest,
            local_reference_path=options.historical_reference_path,
        )
        if inputs.response_acceptance_mode == "bounded_same_pass_with_unquantified_response_error":
            _durable_model(root / "response_capture_omission.json", response_capture_omission(inputs))
            native_evidence = []
        else:
            capture_plan = freeze_response_capture(
                inputs,
                controls=[control for control in inputs.controls if requires_native_response(control)],
                limits=plan.response_limits,
            )
            _durable_model(root / "response_plan.json", capture_plan)
            retain_capacity(prepared, "before_responses")
            capture = capture_response_block(
                collector=collector, inputs=inputs, plan=capture_plan, output_root=root / "response_capture"
            )
            native_evidence = capture.evidence
        responses = evaluate_response_widths(
            inputs,
            candidate_widths=[prepared.width],
            evidence=native_evidence,
            accepted_capture_source_sha256=prepared.selection.plan.accepted_capture_source_sha256,
        )
        _durable_model(root / "response_widths.json", responses)
    if collector.parameter_sha256() != plan.state.parameter_sha256:
        raise ValueError("Confirmation did not preserve its selected checkpoint parameters")
    retain_capacity(prepared, "after_controls")
    controls_file = _receipt(root / "qualification/controls.yaml", None)
    confirmation_plan = WidthSelectionPlan(
        source_sha256=prepared.selection.plan.source_sha256,
        policy=prepared.selection.plan.policy,
        maximal_projection=prepared.selection.plan.maximal_projection,
        ordered_coordinates=prepared.selection.plan.ordered_coordinates,
        candidate_widths=[prepared.width],
        registrations=[WidthRegistration(controls=controls_file, response_binding=inputs.binding)],
        accepted_capture_source_sha256=prepared.selection.plan.accepted_capture_source_sha256,
        prior_selection_sha256=record_digest(prepared.selection),
    )
    evidence = WidthEvidenceFiles(
        controls_sha256=controls_file.sha256,
        qualification=_receipt(root / "qualification/qualification.yaml", None),
        responses=_receipt(root / "response_widths.json", None),
        collection_root=collection_root,
        historical_replay=HistoricalReplayInputs(
            configuration=plan.configuration,
            input_manifest=_receipt(options.input_manifest, None),
            reference=_receipt(options.historical_reference_path, None),
        ),
        environment=actual_environment,
    )
    receipt = confirm_projection_width(
        prepared.selection,
        load_width_evidence(prepared.selection.plan, prepared.selection.evidence_files),
        confirmation_plan,
        load_width_evidence(confirmation_plan, [evidence]),
    )
    _durable_model(root / "confirmation.json", receipt)
    _durable_model(
        root / "costs.json",
        ConfirmationCosts(
            sampling_seconds=sampled_seconds,
            collection_and_qualification_seconds=time.perf_counter() - started,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        ),
    )
    return receipt


class ConfirmationCosts(SweepRecord):
    sampling_seconds: float
    collection_and_qualification_seconds: float
    peak_cuda_allocated_bytes: int
    process_peak_rss_bytes: int
    scope: str = (
        "Fresh full completions and derived prefix masks share acquisition; no independent-prefix efficiency claim."
    )


class WidthConfirmationInvocation(SweepRecord):
    plan: FileReceipt
    plan_text: str
    configuration_text: str
    selection_text: str
    command: list[str]


class ConfirmationFailure(SweepRecord):
    error_type: str
    error: str
    status: Literal["failed_or_incomplete"] = "failed_or_incomplete"
    recovery: str = (
        "Preserve this attempt. Bind another fresh attempt to the same verified checkpoint before resampling."
    )


async def run_width_confirmation(plan_path: Path, expected_sha256: str) -> WidthConfirmationReceipt:
    if file_sha256(plan_path) != expected_sha256:
        raise ValueError("Prospective confirmation plan changed")
    plan = WidthConfirmationPlan.model_validate(load_yaml(plan_path))
    prepared = prepare_width_confirmation(plan)
    with (
        sweep_run_lease(prepared.config.run_dir.parent.parent / "single_gpu_workload"),
        sweep_run_lease(prepared.config.run_dir.parent),
    ):
        return await _run_prepared_confirmation(prepared, plan_path)


async def _run_prepared_confirmation(prepared: PreparedWidthConfirmation, plan_path: Path) -> WidthConfirmationReceipt:
    plan = prepared.plan
    prepared.root.mkdir(parents=True, exist_ok=False)
    _durable_model(prepared.root / "plan.json", plan)
    _durable_model(
        prepared.root / "invocation.json",
        WidthConfirmationInvocation(
            plan=_receipt(plan_path, None),
            plan_text=plan_path.read_text(),
            configuration_text=Path(plan.configuration.path).read_text(),
            selection_text=Path(plan.selection.path).read_text(),
            command=sys.argv,
        ),
    )
    _durable_model(prepared.root / "configuration.json", prepared.config)
    custody_path = Path(plan.checkpoint_custody.path)
    custody = read_checkpoint_custody(custody_path)
    artifact_root = (custody_path.parent / custody.artifact_root_from_receipt).resolve()
    checkpoint = artifact_root / custody.checkpoint_root
    write_checkpoint_custody(
        prepared.root / "custody.json",
        plan.state,
        [artifact_root / receipt.path for receipt in custody.checkpoint_files],
        [artifact_root / receipt.path for receipt in custody.optimizer_files],
        [artifact_root / receipt.path for receipt in custody.resume_files]
        + [prepared.root / name for name in ("plan.json", "invocation.json", "configuration.json")],
        checkpoint,
    )
    artifacts = None
    runtime_stack = ExitStack()
    try:
        retain_capacity(prepared, "before_model")
        artifacts = _load_training_artifacts(prepared.config, runtime_stack=runtime_stack)
        return await execute_width_confirmation(prepared, artifacts)
    except BaseException as error:
        _durable_model(
            prepared.root / "failure.json", ConfirmationFailure(error_type=type(error).__name__, error=str(error))
        )
        raise
    finally:
        try:
            if artifacts is not None:
                _stop_vllm_server_after_run(artifacts.vllm_server)
                try:
                    await artifacts.rollout_sampler.aclose()
                finally:
                    await artifacts.executor.stop()
        finally:
            runtime_stack.close()


def main(plan_path: Path, expected_sha256: str, preflight_only: bool = False) -> None:
    if preflight_only:
        if file_sha256(plan_path) != expected_sha256:
            raise ValueError("Prospective confirmation plan changed")
        plan = WidthConfirmationPlan.model_validate(load_yaml(plan_path))
        prepared = prepare_width_confirmation(plan)
        typer.echo(
            f"Input preparation complete for {prepared.root}; model loading, sampling and numerical checks unexecuted."
        )
        return
    result = asyncio.run(run_width_confirmation(plan_path, expected_sha256))
    typer.echo(result.model_dump_json(indent=2))


if __name__ == "__main__":
    typer.run(main)
