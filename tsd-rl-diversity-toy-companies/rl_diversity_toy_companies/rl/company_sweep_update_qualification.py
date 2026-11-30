"""Full retained-batch update preservation without advancing a trajectory."""

import copy
import hashlib
import math
import pickle
import random
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, Field

from rl_diversity_toy_companies.rl.company_sweep_archive import (
    _durable_model,
    read_company_sweep_archive,
)
from rl_diversity_toy_companies.rl.company_sweep_collector import (
    CollectionScalars,
    CompanySweepCollector,
    NumericalCollectionReceipt,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    SweepRecord,
    SweepRow,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_provenance import environment_snapshot
from rl_diversity_toy_companies.rl.company_sweep_response_qualification import (
    preserve_response_model_state,
)
from rl_diversity_toy_companies.rl.grpo import (
    GRPOSequenceExample,
    compute_grpo_loss,
)
from rl_diversity_toy_companies.rl.utils import sha256_file


class ParameterComparison(SweepRecord):
    is_bitwise_equal: bool
    difference_l2: float
    maximum_absolute_difference: float


class UpdateInputState(SweepRecord):
    parameters_sha256: str
    buffers_sha256: str
    gradients_sha256: str
    optimizer_sha256: str
    random_states_sha256: str
    modes_and_hooks_sha256: str
    numerical_switches_sha256: str


def _tensor_identity(value: torch.Tensor | None) -> str | None:
    if value is None:
        return None
    digest = hashlib.sha256(str((value.dtype, value.shape, value.device)).encode())
    digest.update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def _update_input_state(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> UpdateInputState:
    if optimizer.state:
        raise ValueError("Selected native SGD must have no optimizer tensor state")
    parameter_names = {id(value): name for name, value in model.named_parameters()}
    optimizer_bindings = [[parameter_names[id(value)] for value in group["params"]] for group in optimizer.param_groups]
    parameters = [(name, _tensor_identity(value)) for name, value in model.named_parameters() if value.requires_grad]
    buffers = [
        (
            name,
            {key: _tensor_identity(value) for key, value in module._buffers.items()},
            sorted(module._non_persistent_buffers_set),
        )
        for name, module in model.named_modules()
    ]
    gradients = [(name, _tensor_identity(value.grad)) for name, value in model.named_parameters()]
    modes_and_hooks = [
        (
            name,
            module.training,
            {key: vars(module)[key] for key in ("gradient_checkpointing",) if key in vars(module)},
            {
                key: [(index, id(hook)) for index, hook in vars(module)[key].items()]
                for key in ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks")
            },
            id(type(module).forward),
            {
                key: id(vars(module)[key])
                for key in ("forward", "chunk_gated_delta_rule", "recurrent_gated_delta_rule")
                if key in vars(module)
            },
            dict(vars(vars(module)["config"])) if "config" in vars(module) else None,
        )
        for name, module in model.named_modules()
    ]
    random_states = (
        random.getstate(),
        np.random.get_state(),
        torch.random.get_rng_state().numpy().tobytes(),
        [state.cpu().numpy().tobytes() for state in torch.cuda.get_rng_state_all()],
    )
    identities = {
        "parameters_sha256": parameters,
        "buffers_sha256": buffers,
        "gradients_sha256": gradients,
        "optimizer_sha256": (optimizer.state_dict(), optimizer_bindings),
        "random_states_sha256": random_states,
        "modes_and_hooks_sha256": modes_and_hooks,
        "numerical_switches_sha256": (
            environment_snapshot().numerical_switches,
            torch.backends.cuda.math_sdp_enabled(),
            torch.backends.cuda.flash_sdp_enabled(),
            torch.backends.cuda.mem_efficient_sdp_enabled(),
            torch.backends.cuda.cudnn_sdp_enabled(),
            torch._C._get_overrideable_sdp_enabled(),
            torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(),
            list(torch._C._get_sdp_priority_order()),
        ),
    }
    return UpdateInputState(
        **{name: hashlib.sha256(pickle.dumps(value)).hexdigest() for name, value in identities.items()}
    )


class CompleteUpdateReceipt(SweepRecord):
    state: SweepState
    collection_sha256: dict[str, str]
    training_row_count: int
    training_tokens: int
    native_repeat: ParameterComparison
    diagnostics_difference: ParameterComparison
    status: Literal["passed", "failed", "unresolved"]
    reason: str
    elapsed_seconds: dict[str, float]
    restored_parameter_sha256: str
    collection_mode: Literal["diagnostic_replay_v1", "primary_collection_v1"] = Field(
        default="diagnostic_replay_v1", exclude_if=lambda value: value == "diagnostic_replay_v1"
    )
    primary_numerical_receipt_sha256: str | None = Field(default=None, exclude_if=lambda value: value is None)
    primary_archive_manifest_sha256: dict[str, str] | None = Field(default=None, exclude_if=lambda value: value is None)
    update_inputs_before: UpdateInputState | None = Field(default=None, exclude_if=lambda value: value is None)
    update_inputs_after: UpdateInputState | None = Field(default=None, exclude_if=lambda value: value is None)
    scope: str = (
        "Complete retained training batch and production collect_state diagnostics; "
        "qualification-only controls and new sampling are excluded, and no trajectory step is retained"
    )

    @property
    def has_unchanged_update_inputs(self) -> bool:
        return (
            self.collection_mode == "primary_collection_v1"
            and self.update_inputs_before is not None
            and self.update_inputs_after == self.update_inputs_before
        )


def complete_training_examples(rows: list[SweepRow], requested_count: int) -> list[GRPOSequenceExample]:
    if not rows or any(row.role != "train" for row in rows) or len(rows) != requested_count:
        raise ValueError("Update preservation requires the complete retained training batch")
    if len({row.row_id for row in rows}) != len(rows):
        raise ValueError("Complete training batch contains duplicate row identities")
    if [row.sequence_index for row in rows] != list(range(len(rows))):
        raise ValueError("Training rows must retain their original batch order")
    result = []
    for row in rows:
        if row.actual_training_coefficient is None:
            raise ValueError("Training rows must retain their executed coefficients")
        result.append(
            GRPOSequenceExample(
                prompt_tokens=row.prompt_tokens,
                completion_tokens=row.completion_tokens,
                advantage=row.actual_training_coefficient,
                sampled_logprobs=row.sampled_logprobs,
            )
        )
    return result


def compare_parameters(reference: list[torch.Tensor], observed: list[torch.Tensor]) -> ParameterComparison:
    if not reference:
        raise ValueError("Parameter comparison requires nonempty operands")
    squared_error = maximum_error = 0.0
    is_equal = True
    for left, right in zip(reference, observed, strict=True):
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError("Applied-update coordinates or parameter dtypes differ")
        if not torch.isfinite(left).all() or not torch.isfinite(right).all():
            raise ValueError("Applied-update comparison contains non-finite parameters")
        is_equal = is_equal and torch.equal(
            left.contiguous().flatten().view(torch.uint8), right.contiguous().flatten().view(torch.uint8)
        )
        difference = left.double() - right.double()
        squared_error += float(difference.square().sum())
        maximum_error = max(maximum_error, float(difference.abs().max()))
    return ParameterComparison(
        is_bitwise_equal=is_equal,
        difference_l2=math.sqrt(squared_error),
        maximum_absolute_difference=maximum_error,
    )


class UpdateComparisonObservation(BaseModel):
    native_repeat: ParameterComparison
    diagnostics_difference: ParameterComparison | None = None
    elapsed_seconds: dict[str, float]
    update_inputs_before: UpdateInputState
    update_inputs_after: UpdateInputState | None = None


@contextmanager
def compare_update_around_collection(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    native_update: Callable[[], list[torch.Tensor]],
) -> Iterator[UpdateComparisonObservation]:
    initial_optimizer = copy.deepcopy(optimizer.state_dict())
    initial_groups = [dict(group, params=list(group["params"])) for group in optimizer.param_groups]
    elapsed: dict[str, float] = {}
    with preserve_response_model_state(model, device) as restore_model:

        def restore_optimizer() -> None:
            optimizer.param_groups = [dict(group, params=list(group["params"])) for group in initial_groups]
            optimizer.load_state_dict(copy.deepcopy(initial_optimizer))

        def restore() -> None:
            restore_model()
            restore_optimizer()
            model.zero_grad(set_to_none=True)

        try:
            restore()
            started = time.perf_counter()
            reference = native_update()
            elapsed["native_update"] = time.perf_counter() - started
            restore()
            started = time.perf_counter()
            repeat = compare_parameters(reference, native_update())
            elapsed["native_repeat"] = time.perf_counter() - started
            restore()
            observation = UpdateComparisonObservation(
                native_repeat=repeat,
                elapsed_seconds=elapsed,
                update_inputs_before=_update_input_state(model, optimizer),
            )
            started = time.perf_counter()
            yield observation
            observation.elapsed_seconds["diagnostics"] = time.perf_counter() - started
            observation.update_inputs_after = _update_input_state(model, optimizer)
            started = time.perf_counter()
            # Do not restore here: this update must see any effect of the primary collection.
            observation.diagnostics_difference = compare_parameters(reference, native_update())
            observation.elapsed_seconds["instrumented_update"] = time.perf_counter() - started
        finally:
            restore_optimizer()


def qualify_primary_collection(
    *,
    collector: CompanySweepCollector,
    optimizer: torch.optim.Optimizer,
    state: SweepState,
    training_rows: list[SweepRow],
    requested_training_count: int,
    learning_rate: float,
    collection_root: Path,
    output_root: Path,
    collect: Callable[[], NumericalCollectionReceipt],
) -> NumericalCollectionReceipt:
    if not isinstance(optimizer, torch.optim.SGD) or state.phase != "pre_update":
        raise ValueError("Complete update qualification requires a pre-update native SGD state")
    if output_root.exists() or collection_root.exists():
        raise FileExistsError("Primary update qualification requires fresh collection and control outputs")
    if collector.parameter_sha256() != state.parameter_sha256:
        raise ValueError("Live model does not match the retained pre-update state")
    examples = complete_training_examples(training_rows, requested_training_count)
    expected_parameters = {id(info.parameter) for info in collector.parameter_infos}
    optimizer_parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    if (
        len(optimizer_parameters) != len(expected_parameters)
        or {id(parameter) for parameter in optimizer_parameters} != expected_parameters
    ):
        raise ValueError("Optimizer parameters do not match the collected adapter")
    for group in optimizer.param_groups:
        if (
            group["lr"] != learning_rate
            or group["momentum"] != 0
            or group["dampening"] != 0
            or group["weight_decay"] != 0
            or group["nesterov"]
            or group["maximize"]
        ):
            raise ValueError("Update control requires the selected July SGD settings")
    parameters = [info.parameter for info in collector.parameter_infos]

    def native_update() -> list[torch.Tensor]:
        collector.model.zero_grad(set_to_none=True)
        compute_grpo_loss(
            collector.model,
            examples,
            collector.device,
            collector.pad_token_id,
            collector.micro_batch_size,
            collector.max_micro_batch_tokens,
            backward=True,
        )
        if any(parameter.grad is None for parameter in parameters):
            raise ValueError("Native backward omitted a trainable parameter")
        optimizer.step()
        return [parameter.detach().cpu().clone() for parameter in parameters]

    with compare_update_around_collection(
        model=collector.model, optimizer=optimizer, device=collector.device, native_update=native_update
    ) as observation:
        numerical = collect()
        if numerical.state != state or collector.parameter_sha256() != state.parameter_sha256:
            raise ValueError("Primary collection changed its bound pre-update state")
        archives = {
            role: read_company_sweep_archive(collection_root / role) for role in ("train", "full_readout", "prefix")
        }
        if len(numerical.archives) != len(archives) or set(numerical.archives) != {
            str(archive.root) for archive in archives.values()
        }:
            raise ValueError("Primary numerical receipt does not name exactly its closed archives")
        for archive in archives.values():
            if (
                archive.spec.state != state
                or archive.spec.basis != collector.basis
                or archive.spec.projection != collector.projection_identity
            ):
                raise ValueError("Primary update-control archives must share the live state, basis and map")
        training = archives["train"]
        if training.spec.rows != training_rows or training.spec.requested_count != requested_training_count:
            raise ValueError("Primary collection changed its complete ordered training batch")
        scalars = CollectionScalars.model_validate(training.read_scalars().payload)
        if scalars.data["learning_rate"] != learning_rate:
            raise ValueError("Primary collection changed the native learning rate")
        manifests = {role: sha256_file(archive.root / "complete.yaml") for role, archive in archives.items()}
    restored_digest = collector.parameter_sha256()
    if restored_digest != state.parameter_sha256:
        raise ValueError("Update qualification did not restore the initial model")
    instrumented = observation.diagnostics_difference
    if instrumented is None:
        raise ValueError("Primary update qualification did not execute the post-collection native update")
    repeat = observation.native_repeat
    status: Literal["passed", "failed", "unresolved"]
    if observation.update_inputs_before != observation.update_inputs_after:
        status = "failed"
        reason = "Primary collection changed native update inputs before restoration"
    elif repeat.is_bitwise_equal:
        status = "passed" if instrumented.is_bitwise_equal else "failed"
        reason = "Bitwise native-repeat regime requires bitwise diagnostics-on/off equality"
    elif instrumented.difference_l2 > repeat.difference_l2:
        status = "failed"
        reason = "Diagnostics discrepancy exceeds the measured native-repeat envelope"
    else:
        status = "unresolved"
        reason = "Native repeat is not bitwise; its separate response-error budget must also be qualified"
    receipt = CompleteUpdateReceipt(
        state=state,
        collection_sha256={role: record_digest(archive.spec) for role, archive in archives.items()},
        training_row_count=len(examples),
        training_tokens=sum(len(example.completion_tokens) for example in examples),
        native_repeat=repeat,
        diagnostics_difference=instrumented,
        status=status,
        reason=reason,
        elapsed_seconds=observation.elapsed_seconds,
        restored_parameter_sha256=restored_digest,
        collection_mode="primary_collection_v1",
        primary_numerical_receipt_sha256=record_digest(numerical),
        primary_archive_manifest_sha256=manifests,
        update_inputs_before=observation.update_inputs_before,
        update_inputs_after=observation.update_inputs_after,
    )
    _durable_model(output_root / "complete_update.yaml", receipt)
    return numerical


def qualify_complete_update(
    *,
    collector: CompanySweepCollector,
    optimizer: torch.optim.Optimizer,
    state: SweepState,
    collection_root: Path,
    historical_reference: dict[str, torch.Tensor],
    output_root: Path,
) -> CompleteUpdateReceipt:
    if not isinstance(optimizer, torch.optim.SGD) or state.phase != "pre_update":
        raise ValueError("Complete update qualification requires a pre-update native SGD state")
    if output_root.exists():
        raise FileExistsError(f"Preserve earlier update-control evidence: {output_root}")
    for role in ("train", "full_readout", "prefix"):
        if not (collection_root / role / "complete.yaml").is_file():
            raise ValueError(f"Update qualification requires a closed {role} archive")
    if collector.parameter_sha256() != state.parameter_sha256:
        raise ValueError("Live model does not match the retained pre-update state")
    archives = {
        role: read_company_sweep_archive(collection_root / role) for role in ("train", "full_readout", "prefix")
    }
    for archive in archives.values():
        if (
            archive.spec.state != state
            or archive.spec.basis != collector.basis
            or archive.spec.projection != collector.projection_identity
        ):
            raise ValueError("Update-control archives must share the live state, basis and map")
    examples = complete_training_examples(archives["train"].spec.rows, archives["train"].spec.requested_count)
    scalars = CollectionScalars.model_validate(archives["train"].read_scalars().payload)
    learning_rate = scalars.data["learning_rate"]
    if not isinstance(learning_rate, float):
        raise ValueError("The archived native learning rate must be explicit")
    expected_parameters = {id(info.parameter) for info in collector.parameter_infos}
    optimizer_parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    if (
        len(optimizer_parameters) != len(expected_parameters)
        or {id(p) for p in optimizer_parameters} != expected_parameters
    ):
        raise ValueError("Optimizer parameters do not match the collected adapter")
    for group in optimizer.param_groups:
        if (
            group["lr"] != learning_rate
            or group["momentum"] != 0
            or group["dampening"] != 0
            or group["weight_decay"] != 0
            or group["nesterov"]
            or group["maximize"]
        ):
            raise ValueError("Update control requires the selected July SGD settings")

    parameters = [info.parameter for info in collector.parameter_infos]
    initial_optimizer = copy.deepcopy(optimizer.state_dict())

    def update() -> list[torch.Tensor]:
        collector.model.zero_grad(set_to_none=True)
        compute_grpo_loss(
            collector.model,
            examples,
            collector.device,
            collector.pad_token_id,
            collector.micro_batch_size,
            collector.max_micro_batch_tokens,
            backward=True,
        )
        if any(parameter.grad is None for parameter in parameters):
            raise ValueError("Native backward omitted a trainable parameter")
        optimizer.step()
        return [parameter.detach().cpu().clone() for parameter in parameters]

    elapsed: dict[str, float] = {}
    with preserve_response_model_state(collector.model, collector.device) as restore_model:

        def restore() -> None:
            restore_model()
            optimizer.load_state_dict(copy.deepcopy(initial_optimizer))
            collector.model.zero_grad(set_to_none=True)

        try:
            restore()
            started = time.perf_counter()
            reference = update()
            elapsed["native_update"] = time.perf_counter() - started
            restore()
            started = time.perf_counter()
            repeat = compare_parameters(reference, update())
            elapsed["native_repeat"] = time.perf_counter() - started
            restore()
            started = time.perf_counter()
            collector.collect_state(
                state=state,
                train_rows=archives["train"].spec.rows,
                full_readout_rows=archives["full_readout"].spec.rows,
                prefix_rows=archives["prefix"].spec.rows,
                prefix_requested_count=archives["prefix"].spec.requested_count,
                historical_reference=historical_reference,
                learning_rate=learning_rate,
                output_root=output_root / "diagnostic_replay",
            )
            elapsed["diagnostics"] = time.perf_counter() - started
            started = time.perf_counter()
            instrumented = compare_parameters(reference, update())
            elapsed["instrumented_update"] = time.perf_counter() - started
        finally:
            optimizer.load_state_dict(copy.deepcopy(initial_optimizer))
    restored_digest = collector.parameter_sha256()
    if restored_digest != state.parameter_sha256:
        raise ValueError("Update qualification did not restore the initial model")
    status: Literal["passed", "failed", "unresolved"]
    if repeat.is_bitwise_equal:
        status = "passed" if instrumented.is_bitwise_equal else "failed"
        reason = "Bitwise native-repeat regime requires bitwise diagnostics-on/off equality"
    elif instrumented.difference_l2 > repeat.difference_l2:
        status = "failed"
        reason = "Diagnostics discrepancy exceeds the measured native-repeat envelope"
    else:
        status = "unresolved"
        reason = "Native repeat is not bitwise; its separate response-error budget must also be qualified"
    receipt = CompleteUpdateReceipt(
        state=state,
        collection_sha256={role: record_digest(archive.spec) for role, archive in archives.items()},
        training_row_count=len(examples),
        training_tokens=sum(len(example.completion_tokens) for example in examples),
        native_repeat=repeat,
        diagnostics_difference=instrumented,
        status=status,
        reason=reason,
        elapsed_seconds=elapsed,
        restored_parameter_sha256=restored_digest,
    )
    _durable_model(output_root / "complete_update.yaml", receipt)
    return receipt
