"""Company adapter around the pinned UK LoRA reconstruction mechanism."""

from __future__ import annotations

import hashlib
import json
import math
import random
import resource
import time
import weakref
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self, cast

import structlog
import torch
import torch.nn.functional as F
from einops import einsum, rearrange
from peft.tuners.lora.layer import LoraLayer
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, model_validator
from torch.utils.hooks import RemovableHandle

from rl_diversity_toy_companies.rl.company_sweep_archive import CompanySweepArchive
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    CollectionSpec,
    CoordinateBasis,
    ParameterCoordinate,
    SweepRecord,
    SweepRow,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_numerics import (
    DIRECT_DOT_CHUNK_SIZE,
    ClosureCheck,
    GroupForces,
    account_responses,
    direct_dot,
    prepare_receiver_weights,
    prepare_training_forces,
)
from rl_diversity_toy_companies.rl.company_sweep_prefix import prefix_precision
from rl_diversity_toy_companies.rl.company_sweep_projection import (
    CertifiedProjection,
    CompanyProjection,
)
from rl_diversity_toy_companies.rl.company_sweep_rounding import (
    NORM_CHUNK_SIZE,
    ArithmeticEnvelope,
    ReceiverClosureCertificate,
    ReceiverRowCertificate,
    fp32_difference_norm_upper,
    fp32_norm_upper,
    receiver_closure_certificate,
    require_cpu_round_to_nearest,
    weighted_sum_step,
)
from rl_diversity_toy_companies.rl.grpo import (
    GRPOSequenceExample,
    iter_grpo_per_rollout_loss_micro_batches,
)
from rl_diversity_toy_companies.rl.utils import atomic_write_text

UK_RECONSTRUCTION_SOURCE_SHA256 = "32ab77ceee1650248b05de6f3d6ea2ab14d4723a2e5549b202a20f50e71fd52c"
UK_RECONSTRUCTION_UNIT_SHA256 = "b934da19f1e52d59fbfcd1171f6667d2ff626b7150cfe92044aa78c776f7001a"
_RECONSTRUCTION_TOKEN_CHUNK_SIZE = 256
logger = structlog.get_logger(__name__)


class CudaDriverMemory(BaseModel):
    free_bytes: int
    total_bytes: int
    allocated_bytes: int
    reserved_bytes: int


def _cuda_driver_memory(device: torch.device) -> CudaDriverMemory:
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return CudaDriverMemory(
        free_bytes=free_bytes,
        total_bytes=total_bytes,
        allocated_bytes=torch.cuda.memory_allocated(device),
        reserved_bytes=torch.cuda.memory_reserved(device),
    )


def _cuda_memory_for_requirement(device: torch.device, required_free_bytes: int, allocation: str) -> CudaDriverMemory:
    before = _cuda_driver_memory(device)
    if before.free_bytes >= required_free_bytes:
        return before
    logger.info(
        "company_sweep_cuda_cache_release_requested",
        device=str(device),
        allocation=allocation,
        required_free_bytes=required_free_bytes,
        memory=before.model_dump(),
    )
    # Cached blocks may be split or still live; only the subsequent driver query can satisfy this guard.
    with torch.cuda.device(device):
        torch.cuda.empty_cache()
    after = _cuda_driver_memory(device)
    logger.info(
        "company_sweep_cuda_cache_release_observed",
        device=str(device),
        allocation=allocation,
        required_free_bytes=required_free_bytes,
        before=before.model_dump(),
        after=after.model_dump(),
    )
    return after


class ParameterSchemaEntry(BaseModel):
    parameter_name: str
    shape: list[int]
    numel: int


class ParameterSchema(BaseModel):
    parameter_names: list[str]
    parameters: list[ParameterSchemaEntry]


def normalize_parameter_name(name: str) -> str:
    return name


class ReconstructionStagingMemoryObservation(SweepRecord):
    observed_at_utc: str
    module_name: str
    activation_shape: list[int]
    activation_dtype: str
    device: str
    required_free_bytes: int
    cuda_free_bytes: int
    cuda_total_bytes: int
    cuda_allocated_bytes: int
    cuda_reserved_bytes: int
    scope: str = (
        "Additional raw module activation only; excludes existing allocations, chunk intermediates, backend workspaces "
        "and allocator overhead. The conservative driver-free check excludes potentially reusable allocator cache. "
        "Largest requested buffer is not minimum headroom or a complete peak-fit certificate."
    )


class StagedModuleActivation(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    tensor: torch.Tensor
    transfer_seconds: float


class _PinnedSavedTensorPool:
    """Synchronous single-GPU transfer adapter; no distributed archive allocation."""

    def __init__(self) -> None:
        self.largest_staging_observation: ReconstructionStagingMemoryObservation | None = None

    def copy_to_device(
        self, tensor: torch.Tensor, device: torch.device, *, destination_stride: tuple[int, ...]
    ) -> tuple[torch.Tensor, float]:
        del destination_stride
        started = time.perf_counter()
        result = tensor.to(device)
        return result, time.perf_counter() - started

    def copy_module_to_device(
        self, tensor: torch.Tensor, device: torch.device, *, module_name: str
    ) -> StagedModuleActivation:
        if tensor.device.type != "cpu" or device.type != "cuda":
            raise ValueError("Module activation staging requires an original CPU tensor and a CUDA destination")
        required_bytes = tensor.numel() * tensor.element_size()
        memory = _cuda_memory_for_requirement(device, required_bytes, f"module_activation/{module_name}")
        observation = ReconstructionStagingMemoryObservation(
            observed_at_utc=datetime.now(UTC).isoformat(),
            module_name=module_name,
            activation_shape=list(tensor.shape),
            activation_dtype=str(tensor.dtype),
            device=str(device),
            required_free_bytes=required_bytes,
            cuda_free_bytes=memory.free_bytes,
            cuda_total_bytes=memory.total_bytes,
            cuda_allocated_bytes=memory.allocated_bytes,
            cuda_reserved_bytes=memory.reserved_bytes,
        )
        if (
            self.largest_staging_observation is None
            or required_bytes > self.largest_staging_observation.required_free_bytes
        ):
            self.largest_staging_observation = observation
        if required_bytes > memory.free_bytes:
            raise MemoryError(
                f"Raw module staging exceeds unreserved CUDA driver free bytes: {observation.model_dump_json()}"
            )
        staged, transfer_seconds = self.copy_to_device(tensor, device, destination_stride=tensor.stride())
        return StagedModuleActivation(tensor=staged, transfer_seconds=transfer_seconds)


def _copy_detached_to_cpu(tensor: torch.Tensor, *, staging_pool: _PinnedSavedTensorPool) -> torch.Tensor:
    del staging_pool
    return tensor.detach().to("cpu", copy=True)


class _BackwardTraversalAnchor(torch.autograd.Function):
    """Join captured outputs to one scalar edge without changing their values."""

    @staticmethod
    def forward(ctx: object, output: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        del ctx, anchor
        return output

    @staticmethod
    def backward(ctx: object, *output_gradients: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        del ctx
        (output_gradient,) = output_gradients
        return output_gradient, output_gradient.new_zeros(())


class TrainableParameterInfo(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    parameter_name: str
    parameter: torch.nn.Parameter


class LoraParameterSnapshot(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    capture_id: int = Field(gt=0)
    device: str
    dtype: Literal["torch.float32", "torch.bfloat16"]
    parameters: dict[str, torch.Tensor]

    @model_validator(mode="after")
    def validate_parameters(self) -> Self:
        if not self.parameters:
            raise ValueError("LoRA parameter snapshot must not be empty")
        for parameter_name, parameter in self.parameters.items():
            if not parameter_name:
                raise ValueError("LoRA parameter snapshot names must not be empty")
            if parameter.ndim == 0 or parameter.numel() == 0:
                raise ValueError(f"LoRA parameter snapshot {parameter_name!r} must contain a full tensor")
            if parameter.requires_grad:
                raise ValueError(f"LoRA parameter snapshot {parameter_name!r} must be detached")
            if parameter.layout is not torch.strided:
                raise TypeError(f"LoRA parameter snapshot {parameter_name!r} must use strided layout")
            if str(parameter.device) != self.device:
                raise ValueError(
                    f"LoRA parameter snapshot {parameter_name!r} is on {parameter.device}, expected {self.device}"
                )
            if str(parameter.dtype) != self.dtype:
                raise TypeError(
                    f"LoRA parameter snapshot {parameter_name!r} has dtype {parameter.dtype}, expected {self.dtype}"
                )
        return self

    def parameter(self, parameter_name: str) -> torch.Tensor:
        if parameter_name not in self.parameters:
            raise KeyError(f"LoRA parameter snapshot does not contain {parameter_name!r}")
        return self.parameters[parameter_name]

    def validate_against_schema(self, schema: ParameterSchema) -> None:
        if list(self.parameters) != schema.parameter_names:
            raise ValueError("LoRA parameter snapshot order does not match the archive schema")
        for entry in schema.parameters:
            parameter = self.parameters[entry.parameter_name]
            if list(parameter.shape) != entry.shape or parameter.numel() != entry.numel:
                raise ValueError(
                    f"LoRA parameter snapshot {entry.parameter_name!r} disagrees with the archive schema: "
                    f"shape={list(parameter.shape)}, numel={parameter.numel()}, "
                    f"schema_shape={entry.shape}, schema_numel={entry.numel}"
                )


class LoraModuleSpec(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    module_name: str
    module: LoraLayer
    adapter_name: str
    lora_a_parameter_name: str
    lora_b_parameter_name: str


class LoraForwardRecord(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    activation: torch.Tensor | None


class CapturedLoraForwards:
    def __init__(
        self,
        specs: Sequence[LoraModuleSpec],
        *,
        activation_offload: bool,
        saved_tensor_pool: _PinnedSavedTensorPool,
    ) -> None:
        self._specs = list(specs)
        self._activation_offload = activation_offload
        self._saved_tensor_pool = saved_tensor_pool
        self._retain_activations = True
        self._handles: list[RemovableHandle] = []
        self._output_hook_handles: list[RemovableHandle] = []
        self._records: dict[str, list[LoraForwardRecord]] = {}
        self._forward_order: list[tuple[LoraModuleSpec, LoraForwardRecord]] = []
        self._hook_fire_counts: list[int] = []
        self._activations_by_tensor_identity: dict[
            int,
            tuple[weakref.ReferenceType[torch.Tensor], torch.Tensor],
        ] = {}
        self._explicit_transfer_seconds = 0.0
        self._explicit_stash_bytes = 0
        self._reconstruction_parameter_infos: Sequence[TrainableParameterInfo] | None = None
        self._reconstruction_parameter_snapshot: LoraParameterSnapshot | None = None
        self._reconstruction_device: torch.device | None = None
        self._reconstruction_activation_offload: bool | None = None
        self._reconstructed_gradients_by_parameter: dict[str, torch.Tensor] = {}
        self._reconstruction_transfer_seconds = 0.0
        self._is_padding: bool | None = None
        self._backward_anchor: torch.Tensor | None = None

    def __enter__(self) -> Self:
        self.clear()
        try:
            for spec in self._specs:
                module = cast(torch.nn.Module, spec.module)
                self._handles.append(module.register_forward_hook(self._make_hook(spec)))
        except BaseException:
            for handle in self._handles:
                handle.remove()
            self._handles.clear()
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: object,
    ) -> bool:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.clear()
        return False

    def clear(self) -> None:
        for handle in self._output_hook_handles:
            handle.remove()
        self._output_hook_handles.clear()
        self._records.clear()
        self._forward_order.clear()
        self._hook_fire_counts.clear()
        self._activations_by_tensor_identity.clear()
        self._explicit_transfer_seconds = 0.0
        self._explicit_stash_bytes = 0
        self._reconstruction_parameter_infos = None
        self._reconstruction_parameter_snapshot = None
        self._reconstruction_device = None
        self._reconstruction_activation_offload = None
        self._reconstructed_gradients_by_parameter.clear()
        self._reconstruction_transfer_seconds = 0.0
        self._is_padding = None
        self._backward_anchor = None

    def begin_micro_batch(
        self,
        *,
        activation_offload: bool,
        retain_activations: bool,
        is_padding: bool,
        device: torch.device,
    ) -> None:
        if retain_activations is is_padding:
            raise ValueError(
                "Captured LoRA forwards must retain activations exactly for real micro-batches: "
                f"retain_activations={retain_activations}, is_padding={is_padding}"
            )
        self.clear()
        self._activation_offload = activation_offload
        self._retain_activations = retain_activations
        self._is_padding = is_padding
        self._backward_anchor = torch.zeros((), device=device, dtype=torch.float32, requires_grad=True)

    @property
    def explicit_transfer_seconds(self) -> float:
        return self._explicit_transfer_seconds

    @property
    def explicit_stash_bytes(self) -> int:
        return self._explicit_stash_bytes

    def _require_forward_record_coverage(self) -> None:
        for spec in self._specs:
            if spec.module_name not in self._records:
                raise RuntimeError(f"LoRA module {spec.module_name} had no captured forward records")
        unexpected_modules = set(self._records) - {spec.module_name for spec in self._specs}
        if unexpected_modules:
            raise RuntimeError(f"Captured unexpected LoRA module records: {sorted(unexpected_modules)}")

    def prepare_backward_reconstruction(
        self,
        *,
        parameter_infos: Sequence[TrainableParameterInfo],
        parameter_snapshot: LoraParameterSnapshot,
        device: torch.device,
        activation_offload: bool,
    ) -> torch.autograd.graph.GradientEdge:
        self._require_forward_record_coverage()
        if not self._forward_order:
            raise RuntimeError("Cannot prepare LoRA backward reconstruction before any forward hooks fired")
        if self._is_padding is None:
            raise RuntimeError("LoRA forward capture has no active micro-batch")
        if self._reconstruction_parameter_infos is not None:
            raise RuntimeError("LoRA backward reconstruction was already prepared for this micro-batch")
        self._reconstruction_parameter_infos = list(parameter_infos)
        self._reconstruction_parameter_snapshot = parameter_snapshot
        self._reconstruction_device = device
        self._reconstruction_activation_offload = activation_offload
        if self._backward_anchor is None:
            raise RuntimeError("LoRA forward capture has no backward traversal anchor")
        return torch.autograd.graph.get_gradient_edge(self._backward_anchor)

    def finish_backward_reconstruction(self) -> tuple[torch.Tensor | None, float]:
        if self._reconstruction_parameter_infos is None:
            raise RuntimeError("LoRA backward reconstruction was not prepared")
        missing_hooks = [index for index, count in enumerate(self._hook_fire_counts) if count == 0]
        duplicate_hooks = [index for index, count in enumerate(self._hook_fire_counts) if count > 1]
        if missing_hooks or duplicate_hooks:
            raise RuntimeError(
                "LoRA output-gradient hooks did not fire exactly once: "
                f"missing={missing_hooks}, duplicate={duplicate_hooks}"
            )
        if self._is_padding:
            if self._reconstructed_gradients_by_parameter:
                raise RuntimeError("Padding micro-batch reconstructed LoRA parameter gradients")
            return None, self._reconstruction_transfer_seconds
        flat_gradients = _flatten_reconstructed_parameter_gradients(
            gradients_by_parameter=self._reconstructed_gradients_by_parameter,
            parameter_infos=self._reconstruction_parameter_infos,
        )
        return flat_gradients, self._reconstruction_transfer_seconds

    def _make_hook(self, spec: LoraModuleSpec) -> Callable[[torch.nn.Module, tuple[object, ...], object], object]:
        def hook(_module: torch.nn.Module, inputs: tuple[object, ...], output: object) -> object:
            raw_activation = inputs[0] if inputs else None
            if not isinstance(raw_activation, torch.Tensor):
                raise TypeError(f"LoRA module {spec.module_name} expected a tensor input, got {inputs[:1]!r}")
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"LoRA module {spec.module_name} expected a tensor output, got {type(output)}")
            if raw_activation.ndim < 2:
                raise ValueError(
                    f"LoRA module {spec.module_name} input must include batch and feature dimensions, "
                    f"got shape={tuple(raw_activation.shape)}"
                )
            if not output.requires_grad:
                raise RuntimeError(f"LoRA module {spec.module_name} output does not require gradients")
            if self._backward_anchor is None:
                raise RuntimeError(f"LoRA module {spec.module_name} forward has no traversal anchor")
            anchored_output = _BackwardTraversalAnchor.apply(output, self._backward_anchor)
            activation: torch.Tensor | None = None
            if self._retain_activations:
                activation_identity = id(raw_activation)
                if activation_identity in self._activations_by_tensor_identity:
                    cached_raw_activation, activation = self._activations_by_tensor_identity[activation_identity]
                    if cached_raw_activation() is not raw_activation:
                        activation = self._stash_activation(raw_activation)
                        self._activations_by_tensor_identity[activation_identity] = (
                            weakref.ref(raw_activation),
                            activation,
                        )
                else:
                    activation = self._stash_activation(raw_activation)
                    self._activations_by_tensor_identity[activation_identity] = (
                        weakref.ref(raw_activation),
                        activation,
                    )
            self._records.setdefault(spec.module_name, []).append(
                record := LoraForwardRecord(
                    activation=activation,
                )
            )
            record_index = len(self._forward_order)
            self._forward_order.append((spec, record))
            self._hook_fire_counts.append(0)
            self._output_hook_handles.append(
                anchored_output.register_hook(self._make_output_gradient_hook(record_index))
            )
            return anchored_output

        return hook

    def _make_output_gradient_hook(self, record_index: int) -> Callable[[torch.Tensor], None]:
        def hook(output_gradient: torch.Tensor) -> None:
            if self._reconstruction_parameter_infos is None:
                raise RuntimeError("LoRA output-gradient hook fired before reconstruction was prepared")
            self._hook_fire_counts[record_index] += 1
            if self._hook_fire_counts[record_index] != 1:
                spec, _record = self._forward_order[record_index]
                raise RuntimeError(f"LoRA output-gradient hook fired more than once for {spec.module_name}")
            if self._is_padding:
                return None
            spec, record = self._forward_order[record_index]
            if record.activation is None:
                raise RuntimeError(f"Real micro-batch did not retain the activation for LoRA module {spec.module_name}")
            if self._reconstruction_parameter_snapshot is None or self._reconstruction_device is None:
                raise RuntimeError("LoRA output-gradient hook is missing reconstruction state")
            if self._reconstruction_activation_offload is None:
                raise RuntimeError("LoRA output-gradient hook is missing activation-offload state")
            module_gradients, transfer_seconds = _reconstruct_lora_module_score_gradients(
                spec=spec,
                stashed_activation=record.activation,
                output_gradient=output_gradient,
                parameter_snapshot=self._reconstruction_parameter_snapshot,
                device=self._reconstruction_device,
                activation_offload=self._reconstruction_activation_offload,
                staging_pool=self._saved_tensor_pool,
            )
            self._reconstruction_transfer_seconds += transfer_seconds
            for parameter_name, gradient in module_gradients.items():
                _add_batched_parameter_gradient(
                    gradients_by_parameter=self._reconstructed_gradients_by_parameter,
                    parameter_name=parameter_name,
                    gradient=gradient,
                )
            return None

        return hook

    def _stash_activation(self, activation: torch.Tensor) -> torch.Tensor:
        if not self._activation_offload:
            return activation.detach()
        if activation.device.type == "cpu":
            return activation.detach()
        transfer_start = time.perf_counter()
        stashed = _copy_detached_to_cpu(activation, staging_pool=self._saved_tensor_pool)
        self._explicit_transfer_seconds += time.perf_counter() - transfer_start
        self._explicit_stash_bytes += stashed.numel() * stashed.element_size()
        return stashed


def _build_lora_module_specs(
    model: torch.nn.Module,
    parameter_infos: Sequence[TrainableParameterInfo],
) -> list[LoraModuleSpec]:
    trainable_names = {info.parameter_name for info in parameter_infos}
    covered_names: set[str] = set()
    adapter_names: set[str] = set()
    specs: list[LoraModuleSpec] = []
    for raw_module_name, raw_module in model.named_modules():
        if not isinstance(raw_module, LoraLayer):
            continue
        module_name = normalize_parameter_name(raw_module_name)
        active_adapters = list(raw_module.active_adapters)
        if len(active_adapters) != 1:
            raise ValueError(f"LoRA module {module_name} must have exactly one active adapter, got {active_adapters}")
        adapter_name = active_adapters[0]
        adapter_names.add(adapter_name)
        if adapter_name not in raw_module.lora_A or adapter_name not in raw_module.lora_B:
            raise ValueError(f"LoRA module {module_name} is missing active adapter A/B tensors for {adapter_name}")
        if adapter_name in raw_module.lora_variant:
            raise ValueError(f"LoRA module {module_name} uses unsupported variant adapter {adapter_name}")
        if raw_module.disable_adapters:
            raise ValueError(f"LoRA module {module_name} has adapters disabled")
        if raw_module.merged:
            raise ValueError(f"LoRA module {module_name} is merged")
        if not _is_zero_lora_dropout(raw_module.lora_dropout[adapter_name]):
            raise ValueError(f"LoRA module {module_name} has nonzero LoRA dropout")
        lora_a_name = f"{module_name}.lora_A.{adapter_name}.weight"
        lora_b_name = f"{module_name}.lora_B.{adapter_name}.weight"
        if lora_a_name not in trainable_names and lora_b_name not in trainable_names:
            continue
        if lora_a_name not in trainable_names or lora_b_name not in trainable_names:
            raise ValueError(f"LoRA module {module_name} must expose trainable A and B weights")
        specs.append(
            LoraModuleSpec(
                module_name=module_name,
                module=raw_module,
                adapter_name=adapter_name,
                lora_a_parameter_name=lora_a_name,
                lora_b_parameter_name=lora_b_name,
            )
        )
        covered_names.update((lora_a_name, lora_b_name))
    if len(adapter_names) != 1:
        raise ValueError(f"Collector requires one globally active LoRA adapter, got {sorted(adapter_names)}")
    if covered_names != trainable_names:
        raise ValueError(
            "Collector requires the trainable set to contain exactly LoRA A/B weights: "
            f"uncovered={sorted(trainable_names - covered_names)}, unexpected={sorted(covered_names - trainable_names)}"
        )
    return specs


def _is_zero_lora_dropout(dropout: torch.nn.Module) -> bool:
    if isinstance(dropout, torch.nn.Identity):
        return True
    if isinstance(dropout, torch.nn.Dropout):
        return dropout.p == 0.0
    return False


def _stage_reconstruction_chunk(
    tensor: torch.Tensor,
    *,
    device: torch.device,
    staging_pool: _PinnedSavedTensorPool,
) -> tuple[torch.Tensor, float]:
    if tensor.device == device:
        return tensor.float(), 0.0
    transfer_start = time.perf_counter()
    staged, _transfer_seconds = staging_pool.copy_to_device(
        tensor,
        device,
        destination_stride=tensor.stride(),
    )
    staged = staged.float()
    return staged, time.perf_counter() - transfer_start


def _reconstruct_lora_module_score_gradients(
    *,
    spec: LoraModuleSpec,
    stashed_activation: torch.Tensor,
    output_gradient: torch.Tensor,
    parameter_snapshot: LoraParameterSnapshot,
    device: torch.device,
    activation_offload: bool,
    staging_pool: _PinnedSavedTensorPool,
) -> tuple[dict[str, torch.Tensor], float]:
    lora_a = cast(torch.nn.Linear, spec.module.lora_A[spec.adapter_name])
    if activation_offload and device.type != "cpu" and stashed_activation.device.type != "cpu":
        raise RuntimeError(
            f"LoRA module {spec.module_name} offloaded activation must be on CPU, got {stashed_activation.device}"
        )
    if stashed_activation.shape[0] != output_gradient.shape[0]:
        raise ValueError(
            f"LoRA module {spec.module_name} batch mismatch: "
            f"{stashed_activation.shape[0]} != {output_gradient.shape[0]}"
        )
    activation_3d = rearrange(stashed_activation, "batch ... feature -> batch (...) feature")
    output_gradient_3d = rearrange(output_gradient, "batch ... feature -> batch (...) feature")
    if activation_3d.shape[:2] != output_gradient_3d.shape[:2]:
        raise ValueError(
            f"LoRA module {spec.module_name} batch/token geometry mismatch: "
            f"activation={tuple(activation_3d.shape)}, output_gradient={tuple(output_gradient_3d.shape)}"
        )
    lora_a_bias = cast(torch.Tensor | None, lora_a._parameters["bias"])
    lora_a_bias_fp32 = None if lora_a_bias is None else lora_a_bias.detach().float()
    lora_a_weight = parameter_snapshot.parameter(spec.lora_a_parameter_name).float()
    lora_b_weight = parameter_snapshot.parameter(spec.lora_b_parameter_name).float()
    scaling = float(spec.module.scaling[spec.adapter_name])
    if not activation_offload:
        if activation_3d.device != device or output_gradient_3d.device != device:
            raise ValueError("Whole-token reconstruction requires resident activations and output gradients")
        activation_3d = activation_3d.float()
        output_gradient_3d = output_gradient_3d.float()
        hidden = F.linear(activation_3d, lora_a_weight, lora_a_bias_fp32)
        lora_b_gradient = einsum(
            output_gradient_3d, hidden, "batch token out_feature, batch token rank -> batch out_feature rank"
        ).mul_(scaling)
        hidden_gradient = einsum(
            output_gradient_3d, lora_b_weight, "batch token out_feature, out_feature rank -> batch token rank"
        )
        lora_a_gradient = einsum(
            hidden_gradient, activation_3d, "batch token rank, batch token in_feature -> batch rank in_feature"
        ).mul_(scaling)
        return {
            spec.lora_a_parameter_name: lora_a_gradient,
            spec.lora_b_parameter_name: lora_b_gradient,
        }, 0.0
    batch_size, token_count, input_features = activation_3d.shape
    output_features = output_gradient_3d.shape[2]
    rank = lora_a_weight.shape[0]
    lora_a_gradient = torch.zeros(
        (batch_size, rank, input_features),
        device=device,
        dtype=torch.float32,
    )
    lora_b_gradient = torch.zeros(
        (batch_size, output_features, rank),
        device=device,
        dtype=torch.float32,
    )
    reconstruction_transfer_seconds = 0.0
    staged_activation: StagedModuleActivation | None = None
    if activation_offload and device.type == "cuda":
        staged_activation = staging_pool.copy_module_to_device(activation_3d, device, module_name=spec.module_name)
        reconstruction_transfer_seconds += staged_activation.transfer_seconds
    for token_start in range(0, token_count, _RECONSTRUCTION_TOKEN_CHUNK_SIZE):
        token_end = min(token_start + _RECONSTRUCTION_TOKEN_CHUNK_SIZE, token_count)
        if staged_activation is None:
            activation, activation_transfer_seconds = _stage_reconstruction_chunk(
                activation_3d[:, token_start:token_end],
                device=device,
                staging_pool=staging_pool,
            )
            reconstruction_transfer_seconds += activation_transfer_seconds
        else:
            # Match the original CPU-slice .to(device) layout before widening; a whole-buffer slice can differ.
            activation = torch.empty_like(
                activation_3d[:, token_start:token_end], device=device, memory_format=torch.preserve_format
            )
            activation.copy_(staged_activation.tensor[:, token_start:token_end])
            activation = activation.float()
        staged_output_gradient, output_gradient_transfer_seconds = _stage_reconstruction_chunk(
            output_gradient_3d[:, token_start:token_end],
            device=device,
            staging_pool=staging_pool,
        )
        reconstruction_transfer_seconds += output_gradient_transfer_seconds
        hidden = F.linear(activation, lora_a_weight, lora_a_bias_fp32)
        lora_b_gradient.add_(
            einsum(
                staged_output_gradient,
                hidden,
                "batch token out_feature, batch token rank -> batch out_feature rank",
            ),
            alpha=scaling,
        )
        hidden_gradient = einsum(
            staged_output_gradient,
            lora_b_weight,
            "batch token out_feature, out_feature rank -> batch token rank",
        )
        lora_a_gradient.add_(
            einsum(
                hidden_gradient,
                activation,
                "batch token rank, batch token in_feature -> batch rank in_feature",
            ),
            alpha=scaling,
        )
        del activation, hidden, hidden_gradient, staged_output_gradient
    del staged_activation
    return (
        {
            spec.lora_a_parameter_name: lora_a_gradient,
            spec.lora_b_parameter_name: lora_b_gradient,
        },
        reconstruction_transfer_seconds,
    )


def _flatten_reconstructed_parameter_gradients(
    *,
    gradients_by_parameter: dict[str, torch.Tensor],
    parameter_infos: Sequence[TrainableParameterInfo],
) -> torch.Tensor:
    missing = [info.parameter_name for info in parameter_infos if info.parameter_name not in gradients_by_parameter]
    if missing:
        raise RuntimeError(f"LoRA collector did not reconstruct gradients for {missing}")
    unexpected = set(gradients_by_parameter) - {info.parameter_name for info in parameter_infos}
    if unexpected:
        raise RuntimeError(f"LoRA collector reconstructed unexpected gradients for {sorted(unexpected)}")
    batch_sizes = {gradient.shape[0] for gradient in gradients_by_parameter.values()}
    if len(batch_sizes) != 1:
        raise ValueError(f"Reconstructed parameter gradients disagree on batch size: {sorted(batch_sizes)}")
    batch_size = next(iter(batch_sizes))
    return torch.cat(
        [gradients_by_parameter[info.parameter_name].reshape(batch_size, -1) for info in parameter_infos],
        dim=1,
    )


def _add_batched_parameter_gradient(
    gradients_by_parameter: dict[str, torch.Tensor],
    parameter_name: str,
    gradient: torch.Tensor,
) -> None:
    if parameter_name in gradients_by_parameter:
        gradients_by_parameter[parameter_name].add_(gradient)
    else:
        gradients_by_parameter[parameter_name] = gradient


class NumericalCollectionReceipt(SweepRecord):
    state: SweepState
    archives: list[str]
    numerical_ledger: dict[str, JsonValue]
    timings_seconds: dict[str, float]
    memory_bytes: dict[str, int]
    gpu_qualified: bool = False


class CollectionScalars(SweepRecord):
    role: str
    numerical_ledger: dict[str, JsonValue]
    data: dict[str, JsonValue]
    sequence_logprobs: dict[str, float] | None = Field(default=None, exclude_if=lambda value: value is None)


class CollectedRows(SweepRecord):
    completed_micro_batches: int = Field(ge=0)
    completed_score_rows: int = Field(ge=0)
    sequence_logprobs: dict[str, float] = Field(default_factory=dict, exclude=True)


class QualificationGradients(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    objective: Literal["raw_score_sum", "native_weighted_score_sum"]
    row_weights: dict[str, float]
    native_sum: torch.Tensor
    reconstructed_sum: torch.Tensor
    completed: CollectedRows


def qualification_row_weights(rows: list[SweepRow], *, weighted: bool) -> dict[str, float]:
    if not rows or len({row.row_id for row in rows}) != len(rows):
        raise ValueError("Same-pass qualification requires nonempty distinct retained rows")
    weights = {}
    for row in rows:
        coefficient = 1.0
        if weighted:
            if row.role != "train" or row.actual_training_coefficient is None:
                raise ValueError("Weighted qualification requires executed training coefficients")
            coefficient = row.actual_training_coefficient
        if not math.isfinite(coefficient):
            raise ValueError("Qualification coefficient is not finite")
        weights[row.row_id] = coefficient
    return weights


class CollectionMemoryObservation(SweepRecord):
    device: str
    host_peak_rss_bytes: int
    cuda_allocated_bytes: int | None
    cuda_reserved_bytes: int | None
    cuda_peak_allocated_bytes: int | None
    cuda_peak_reserved_bytes: int | None
    scope: str = (
        "Process RSS high-water mark since process start; device allocator counters since their last reset. "
        "This observer does not reset counters. CUDA counters exclude driver and non-PyTorch allocations. "
        "Operational monitoring only, not a capacity admission or crash-recovery record."
    )


class CollectionProgress(SweepRecord):
    schema_version: Literal["company_sweep_collection_progress_v1"] = "company_sweep_collection_progress_v1"
    state: SweepState
    role: Literal["train", "full_readout", "prefix"]
    observed_at_utc: str
    is_archive_finalized: bool
    selected_rows: int
    expected_score_rows: int
    completed: CollectedRows
    role_elapsed_seconds: float
    timings_seconds: dict[str, float]
    timer_semantics: dict[str, str]
    reconstruction_staging_largest_request: ReconstructionStagingMemoryObservation | None = None
    memory: CollectionMemoryObservation | None = None


class ContractionMemoryObservation(SweepRecord):
    state: SweepState
    observed_at_utc: str
    cuda_free_bytes: int
    cuda_total_bytes: int
    requirement: dict[str, JsonValue]


class ReconstructionTiming(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    started: torch.cuda.Event
    finished: torch.cuda.Event


class TimedCapturedLoraForwards(CapturedLoraForwards):
    def __init__(
        self, specs: Sequence[LoraModuleSpec], *, activation_offload: bool, saved_tensor_pool: _PinnedSavedTensorPool
    ) -> None:
        super().__init__(specs, activation_offload=activation_offload, saved_tensor_pool=saved_tensor_pool)
        self.kernel_timings: list[ReconstructionTiming] = []
        self.cpu_reconstruction_seconds = 0.0
        self.adjoint_dtypes: set[str] = set()

    def _make_hook(self, spec: LoraModuleSpec) -> Callable[[torch.nn.Module, tuple[object, ...], object], object]:
        original = super()._make_hook(spec)

        def hook(module: torch.nn.Module, inputs: tuple[object, ...], output: object) -> object:
            if isinstance(inputs[0], torch.Tensor):
                self.adjoint_dtypes.add(f"activation:{inputs[0].dtype}")
            return original(module, inputs, output)

        return hook

    def _make_output_gradient_hook(self, record_index: int) -> Callable[[torch.Tensor], None]:
        original = super()._make_output_gradient_hook(record_index)

        def hook(output_gradient: torch.Tensor) -> None:
            self.adjoint_dtypes.add(f"adjoint:{output_gradient.dtype}")
            if output_gradient.is_cuda:
                started = torch.cuda.Event(enable_timing=True)
                finished = torch.cuda.Event(enable_timing=True)
                started.record()
                original(output_gradient)
                finished.record()
                self.kernel_timings.append(ReconstructionTiming(started=started, finished=finished))
            else:
                start = time.perf_counter()
                original(output_gradient)
                self.cpu_reconstruction_seconds += time.perf_counter() - start

        return hook

    def take_reconstruction_seconds(self) -> float:
        elapsed = self.cpu_reconstruction_seconds + sum(
            item.started.elapsed_time(item.finished) / 1000 for item in self.kernel_timings
        )
        self.kernel_timings.clear()
        self.cpu_reconstruction_seconds = 0.0
        return elapsed


def check_stored_force_closure(archive: CompanySweepArchive, plans: list[GroupForces]) -> list[ClosureCheck]:
    checks = []
    for plan in plans:
        exact = [
            torch.zeros(archive.spec.projection.sketch_dimension, dtype=torch.float64) for _channel in plan.channels
        ]
        absolute = [torch.zeros_like(value) for value in exact]
        for index, row_id in enumerate(plan.row_ids):
            sketch = archive.read_row(row_id).double()
            for position, channel in enumerate(plan.channels):
                term = sketch * channel.weights[index]
                exact[position].add_(term)
                absolute[position].add_(term.abs())
        operations = 3 * len(plan.row_ids) + 1
        unit = torch.finfo(torch.float32).eps / 2
        if operations * unit >= 1:
            raise ValueError("Stored-sketch forward bound is undefined for this group size")
        gamma = operations * unit / (1 - operations * unit)
        underflow_bound = operations * torch.finfo(torch.float32).tiny * torch.finfo(torch.float32).eps
        for position, channel in enumerate(plan.channels):
            key = f"force__{plan.group_id}__{channel.event}__{channel.component}"
            observed = archive.read_aggregate(key).double()
            discrepancy = (observed - exact[position]).abs()
            bound = gamma * absolute[position] + underflow_bound
            passed = bool(torch.all(discrepancy <= bound))
            checks.append(
                ClosureCheck(
                    key=f"stored_sketch/{key}",
                    discrepancy=float(discrepancy.max()),
                    rounding_bound=float(bound.max()),
                    passed=passed,
                )
            )
            if not passed:
                raise ArithmeticError("Archived aggregate exceeds the FP32 weighted-add/storage rounding bound")
    return checks


class CompanySweepCollector:
    def __init__(
        self,
        model: torch.nn.Module,
        *,
        maximum_sketch_dimension: int,
        sketch_dimension: int,
        projection_seed: int,
        projection_device: str,
        activation_offload: bool,
        micro_batch_size: int,
        max_micro_batch_tokens: int,
        pad_token_id: int,
    ) -> None:
        if micro_batch_size <= 0 or max_micro_batch_tokens <= 0:
            raise ValueError("Collection micro-batch limits must be positive")
        self.model = model
        self.parameter_infos = [
            TrainableParameterInfo(parameter_name=name, parameter=parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        offset = 0
        coordinates = []
        for info in self.parameter_infos:
            parameter = info.parameter
            coordinates.append(
                ParameterCoordinate(
                    name=info.parameter_name, shape=list(parameter.shape), numel=parameter.numel(), offset=offset
                )
            )
            offset += parameter.numel()
        self.basis = CoordinateBasis(parameters=coordinates, dimension=offset)
        self.specs = _build_lora_module_specs(model, self.parameter_infos)
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout) and module.p != 0:
                raise ValueError("Company reconstruction requires zero model dropout")
        self.device = self.parameter_infos[0].parameter.device
        if any(info.parameter.device != self.device for info in self.parameter_infos):
            raise ValueError("The company adapter requires one GPU/device")
        self.projection = CompanyProjection(
            self.basis,
            maximum_sketch_dimension=maximum_sketch_dimension,
            sketch_dimension=sketch_dimension,
            seed=projection_seed,
            device=projection_device,
        )
        self.projection_identity = self.projection.identity
        self.activation_offload = activation_offload
        self.micro_batch_size = micro_batch_size
        self.max_micro_batch_tokens = max_micro_batch_tokens
        self.pad_token_id = pad_token_id
        self._capture_id = 0
        self.timings: dict[str, float] = defaultdict(float)
        self.adjoint_dtypes: set[str] = set()
        self._largest_reconstruction_staging: ReconstructionStagingMemoryObservation | None = None

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def parameter_sha256(self) -> str:
        digest = hashlib.sha256(record_digest(self.basis).encode())
        for info in self.parameter_infos:
            value = info.parameter.detach().cpu().contiguous()
            if not torch.isfinite(value).all():
                raise ValueError(f"Non-finite trainable parameter {info.parameter_name}")
            digest.update(str(value.dtype).encode())
            digest.update(value.view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    def numerical_ledger(self) -> dict[str, JsonValue]:
        return TypeAdapter(dict[str, JsonValue]).validate_python(
            {
                "reconstruction_source_sha256": UK_RECONSTRUCTION_SOURCE_SHA256,
                "reconstruction_unit_sha256": UK_RECONSTRUCTION_UNIT_SHA256,
                "reconstruction_unit_sha256_scope": (
                    "Historical UK unit before the declared staging delta; the executable manifest and "
                    "SweepState.source_sha256 bind the current implementation."
                ),
                "reconstruction_delivery_revision": "module_activation_staging_v1",
                "reconstruction_delivery_qualification": "Same-real-operand CUDA equality remains required",
                "basis_sha256": record_digest(self.basis),
                "projection_identity": self.projection_identity.model_dump(mode="json"),
                "model_parameter_dtypes": sorted({str(parameter.dtype) for parameter in self.model.parameters()}),
                "snapshot_dtype": "float32",
                "reconstruction_dtype": "float32",
                "coefficient_dtype": "float64",
                "measurement_interpretation": (
                    "Uncorrected Transformers score expectations on the recorded draws. Sampling engine/settings "
                    "are bound separately; these are not established sampler-law probability derivatives."
                ),
                "sequence_logprob_scope": (
                    "Sum from the differentiated pass on exactly each collection row's tokens. Native training "
                    "may omit a sampled stopping factor; these are not complete TRAIN likelihoods in that case. "
                    "Skipped negative prefix rows have no differentiated likelihood."
                ),
                "receiver_accumulation_dtype": "float32",
                "sketch_storage_dtype": "float32",
                "contraction_dtype": "float64",
                "contraction_device": str(self.device),
                "contraction_chunk_size": DIRECT_DOT_CHUNK_SIZE,
                "contraction_order": "FP64 dot per original chunk, ordered scalar transfer, Python math.fsum",
                "contraction_device_agreement": "CPU/GPU reduction agreement requires retained-operand qualification",
                "receiver_accumulation_device": "cpu",
                "activation_adjoint_dtype": "captured native forward/backward dtype; widened to float32 at reconstruction",
                "torch_version": str(torch.__version__),
                "torch_git_version": torch.version.git_version,
                "cpu_fegetround": require_cpu_round_to_nearest(),
                "cpu_fegetround_convention": "Linux x86_64 FE_TONEAREST == 0",
                "cuda_version": torch.version.cuda,
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                "optimizer": "native backward untouched; diagnostic autograd traverses a separate scalar anchor",
            }
        )

    def collect_rows(
        self,
        rows: list[SweepRow],
        consume: Callable[[SweepRow, torch.Tensor], None],
        *,
        score_device: Literal["cpu", "model"] = "cpu",
        on_micro_batch: Callable[[CollectedRows], None] | None = None,
    ) -> CollectedRows:
        return self._collect_rows(
            rows, consume, score_device=score_device, on_micro_batch=on_micro_batch, qualification=None
        )

    def collect_qualification_gradients(self, rows: list[SweepRow], *, weighted: bool) -> QualificationGradients:
        result = QualificationGradients(
            objective="native_weighted_score_sum" if weighted else "raw_score_sum",
            row_weights=qualification_row_weights(rows, weighted=weighted),
            native_sum=torch.zeros(self.basis.dimension, dtype=torch.float32, device="cpu"),
            reconstructed_sum=torch.zeros(self.basis.dimension, dtype=torch.float32, device="cpu"),
            completed=CollectedRows(completed_micro_batches=0, completed_score_rows=0),
        )

        def consume(_row: SweepRow, weighted_score: torch.Tensor) -> None:
            result.reconstructed_sum.add_(weighted_score)

        # A selected zero-coefficient control still traverses its graph and must reconstruct exact zero.
        result.completed = self._collect_rows(
            [row.model_copy(update={"score_expected": True}) for row in rows],
            consume,
            score_device="cpu",
            on_micro_batch=None,
            qualification=result,
        )
        if result.completed.completed_score_rows != len(rows):
            raise ValueError("Same-pass qualification did not cover every selected row")
        return result

    def _collect_rows(
        self,
        rows: list[SweepRow],
        consume: Callable[[SweepRow, torch.Tensor], None],
        *,
        score_device: Literal["cpu", "model"],
        on_micro_batch: Callable[[CollectedRows], None] | None,
        qualification: QualificationGradients | None,
    ) -> CollectedRows:
        selected = [row for row in rows if row.score_expected]
        completed = CollectedRows(completed_micro_batches=0, completed_score_rows=0)
        if not selected:
            return completed
        if len({row.row_id for row in selected}) != len(selected):
            raise ValueError("Duplicate rows in numerical collection")
        self._capture_id += 1
        snapshot_started = time.perf_counter()
        snapshot = LoraParameterSnapshot(
            capture_id=self._capture_id,
            device=str(self.device),
            dtype="torch.float32",
            parameters={info.parameter_name: info.parameter.detach().float().clone() for info in self.parameter_infos},
        )
        self._synchronize()
        self.timings["parameter_snapshot"] += time.perf_counter() - snapshot_started
        examples = [
            GRPOSequenceExample(
                prompt_tokens=row.prompt_tokens,
                completion_tokens=row.completion_tokens,
                advantage=1.0 if qualification is None else qualification.row_weights[row.row_id],
                sampled_logprobs=row.sampled_logprobs,
            )
            for row in selected
        ]
        pool = _PinnedSavedTensorPool()
        devices = [self.device.index] if self.device.type == "cuda" else []
        random_state = random.getstate()
        checkpoint_modules = [module for module in self.model.modules() if "gradient_checkpointing" in vars(module)]
        checkpoint_flags = [vars(module)["gradient_checkpointing"] for module in checkpoint_modules]
        for module in checkpoint_modules:
            setattr(module, "gradient_checkpointing", False)
        try:
            with (
                torch.random.fork_rng(devices=devices),
                TimedCapturedLoraForwards(
                    self.specs, activation_offload=self.activation_offload, saved_tensor_pool=pool
                ) as capture,
            ):
                capture.begin_micro_batch(
                    activation_offload=self.activation_offload,
                    retain_activations=True,
                    is_padding=False,
                    device=self.device,
                )
                started = time.perf_counter()
                for batch in iter_grpo_per_rollout_loss_micro_batches(
                    self.model,
                    examples,
                    self.device,
                    self.pad_token_id,
                    self.micro_batch_size,
                    self.max_micro_batch_tokens,
                    False,
                ):
                    self._synchronize()
                    self.timings["diagnostic_forward"] += time.perf_counter() - started
                    started = time.perf_counter()
                    anchor = capture.prepare_backward_reconstruction(
                        parameter_infos=self.parameter_infos,
                        parameter_snapshot=snapshot,
                        device=self.device,
                        activation_offload=self.activation_offload,
                    )
                    if qualification is None:
                        torch.autograd.grad(batch.per_sequence_log_prob_sums.sum(), anchor)
                    else:
                        # Torch accepts mixed GradientEdge/Tensor inputs, absent from its overloads.
                        gradient_call = cast(Callable[..., tuple[torch.Tensor, ...]], torch.autograd.grad)
                        gradients = gradient_call(
                            -batch.per_sequence_losses.sum(),
                            (anchor, *(info.parameter for info in self.parameter_infos)),
                        )
                        for coordinate, info, gradient in zip(
                            self.basis.parameters, self.parameter_infos, gradients[1:], strict=True
                        ):
                            if coordinate.name != info.parameter_name or gradient.shape != info.parameter.shape:
                                raise ValueError("Same-pass gradient differs from the ordered trainable basis")
                            value = gradient.detach().float().flatten().cpu()
                            if not torch.isfinite(value).all():
                                raise ValueError("Non-finite same-pass native gradient")
                            qualification.native_sum[coordinate.offset : coordinate.offset + coordinate.numel].add_(
                                value
                            )
                        del gradients
                    self._synchronize()
                    backward_seconds = time.perf_counter() - started
                    reconstruction_seconds = capture.take_reconstruction_seconds()
                    self.timings["reconstruction_hooks"] += reconstruction_seconds
                    self.timings["diagnostic_backward_excluding_reconstruction_hooks"] += (
                        backward_seconds - reconstruction_seconds
                    )
                    self.adjoint_dtypes.update(capture.adjoint_dtypes)
                    started = time.perf_counter()
                    flat, transfer_seconds = capture.finish_backward_reconstruction()
                    self._synchronize()
                    self.timings["reconstruction_flatten"] += time.perf_counter() - started
                    self.timings["reconstruction_transfer"] += transfer_seconds
                    observation = pool.largest_staging_observation
                    if observation is not None and (
                        self._largest_reconstruction_staging is None
                        or observation.required_free_bytes > self._largest_reconstruction_staging.required_free_bytes
                    ):
                        self._largest_reconstruction_staging = observation
                    if flat is None or flat.shape != (len(batch.original_indices), self.basis.dimension):
                        raise ValueError("Reconstructed rows do not match their ordered coordinate basis")
                    sequence_logprobs = batch.per_sequence_log_prob_sums.detach().double().cpu().tolist()
                    if not all(math.isfinite(value) for value in sequence_logprobs):
                        raise ValueError("Non-finite differentiated sequence log probability")
                    for index, original in enumerate(batch.original_indices):
                        started = time.perf_counter()
                        score = flat[index].detach().float()
                        if score_device == "cpu":
                            score = score.cpu()
                        if not torch.isfinite(score).all():
                            raise ValueError("Non-finite reconstructed score")
                        self.timings["score_delivery_and_validation"] += time.perf_counter() - started
                        consume(selected[original], score)
                        completed.sequence_logprobs[selected[original].row_id] = sequence_logprobs[index]
                        del score
                    del flat
                    capture.begin_micro_batch(
                        activation_offload=self.activation_offload,
                        retain_activations=True,
                        is_padding=False,
                        device=self.device,
                    )
                    completed = CollectedRows(
                        completed_micro_batches=completed.completed_micro_batches + 1,
                        completed_score_rows=completed.completed_score_rows + len(batch.original_indices),
                        sequence_logprobs=completed.sequence_logprobs,
                    )
                    if on_micro_batch is not None:
                        on_micro_batch(completed)
                    started = time.perf_counter()
        finally:
            random.setstate(random_state)
            for module, original in zip(checkpoint_modules, checkpoint_flags, strict=True):
                setattr(module, "gradient_checkpointing", original)
        return completed

    def _save_progress(
        self,
        output_root: Path,
        state: SweepState,
        rows: list[SweepRow],
        completed: CollectedRows,
        role_started: float,
        *,
        is_archive_finalized: bool,
    ) -> None:
        progress = CollectionProgress(
            state=state,
            role=rows[0].role,
            observed_at_utc=datetime.now(UTC).isoformat(),
            is_archive_finalized=is_archive_finalized,
            selected_rows=len(rows),
            expected_score_rows=sum(row.score_expected for row in rows),
            completed=completed,
            role_elapsed_seconds=time.perf_counter() - role_started,
            timings_seconds=dict(self.timings),
            reconstruction_staging_largest_request=self._largest_reconstruction_staging,
            memory=CollectionMemoryObservation(
                device=str(self.device),
                host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                cuda_allocated_bytes=torch.cuda.memory_allocated(self.device) if self.device.type == "cuda" else None,
                cuda_reserved_bytes=torch.cuda.memory_reserved(self.device) if self.device.type == "cuda" else None,
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device)
                if self.device.type == "cuda"
                else None,
                cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device)
                if self.device.type == "cuda"
                else None,
            ),
            timer_semantics={
                "scope": "Cumulative within this collect_state invocation; a recomputation starts new counters.",
                "role_totals": "Inclusive wall times through archive finalization, set only after that role completes.",
                "role_elapsed_seconds": "Inclusive wall time for the current role before this progress write.",
                "reconstruction_transfer": (
                    "One raw module host-to-device copy plus output-gradient staging; overlaps hooks/backward. "
                    "Local chunk packing/casts and capacity queries remain in hook/backward timing. "
                    "Not work-matched to the predecessor's per-chunk transfer counter; do not sum timers."
                ),
                "reconstruction_staging_largest_request": (
                    "Observed before the largest raw module staging allocation; operational only, not peak fit. "
                    "Capacity-query overhead remains inside hook/backward timing."
                ),
                "reconstruction_hooks": "CUDA event time on GPU, wall time on CPU; included in backward wall time.",
                "diagnostic_backward_excluding_reconstruction_hooks": "Backward wall time minus hook timer.",
                "score_delivery_and_validation": "Optional CPU delivery and finite check before the consumer.",
                "receiver_accumulation": "Readout GPU-to-CPU delivery and existing length-sorted CPU FP32 add_ order.",
                "rounding_certification": "Bounded-chunk norms and outward scalar receiver/projection envelopes.",
                "receiver_sketch_readback_and_certified_closure": "Saved row sketch readback, certified offline sum and comparison.",
                "contraction_operand_transfer": "One-time CPU-to-model-device staging of finished receivers.",
                "progress_storage": "Prior progress writes only; this write enters the next/final timing snapshot.",
                "storage": "Row, aggregate and final archive writes; excludes progress writes and closure readback.",
                "coverage": "Counters overlap and omit uninstrumented work; they are not an exclusive partition.",
                "completion": "Completed score rows include successful consumers; finalization is a separate flag.",
            },
        )
        started = time.perf_counter()
        atomic_write_text(
            output_root / f"{progress.role}_progress.json",
            json.dumps(progress.model_dump(mode="json"), sort_keys=True, allow_nan=False) + "\n",
        )
        self.timings["progress_storage"] += time.perf_counter() - started

    def _contraction_memory_requirement(self, operand_count: int) -> dict[str, JsonValue]:
        dimension = self.basis.dimension
        padded = self.projection_identity.padded_dimension
        maximum_width = self.projection_identity.maximum_sketch_dimension
        fp32_bytes = torch.empty((), dtype=torch.float32).element_size()
        fp64_bytes = torch.empty((), dtype=torch.float64).element_size()
        bool_bytes = torch.empty((), dtype=torch.bool).element_size()
        chunks = (dimension + DIRECT_DOT_CHUNK_SIZE - 1) // DIRECT_DOT_CHUNK_SIZE
        terms = {
            "staged_fp32_operands": operand_count * dimension * fp32_bytes,
            "fp64_chunk_operands": 2 * min(dimension, DIRECT_DOT_CHUNK_SIZE) * fp64_bytes,
            "scalar_partials_and_stacked_copy": 2 * (chunks + 4) * fp64_bytes,
            "scalar_extrema": 4 * fp32_bytes,
            "reconstructed_micro_batch": self.micro_batch_size * dimension * fp32_bytes,
            "projection_transform_and_scratch": (padded + padded // 2) * fp32_bytes,
            "projection_outputs": (maximum_width + self.projection.width) * fp32_bytes,
            "rounding_norm_chunks": 3 * min(dimension, NORM_CHUNK_SIZE) * fp64_bytes,
            "finiteness_result": max(dimension, maximum_width) * bool_bytes,
        }
        return {
            "terms_bytes": TypeAdapter(JsonValue).validate_python(terms),
            "required_free_bytes": sum(terms.values()),
            "added_resident_cuda_bytes": terms["staged_fp32_operands"],
            "host_scalar_tensor_payload_bytes": (chunks + 4) * fp64_bytes,
            "source_dimension": dimension,
            "operand_count": operand_count,
            "chunk_size": DIRECT_DOT_CHUNK_SIZE,
            "chunk_count": chunks,
            "scope": "Conservative sum of explicit tensor payloads, including nonconcurrent projection/dot scratch.",
            "exclusions": (
                "Existing model/projector allocations, activations, reconstruction internals, native reduction/"
                "finiteness workspaces, allocator fragmentation, CUDA/runtime and Python object overhead. "
                "This necessary free-memory gate is not a complete-run fit or headroom certificate."
            ),
            "host_effect": "Existing CPU receiver/reference payloads remain; no new full-coordinate host archive.",
        }

    def _archive(
        self, root: Path, state: SweepState, rows: list[SweepRow], requested_count: int
    ) -> CompanySweepArchive:
        spec = CollectionSpec(
            state=state,
            basis=self.basis,
            projection=self.projection_identity,
            role=rows[0].role,
            rows=rows,
            requested_count=requested_count,
            selected_count=len(rows),
        )
        return CompanySweepArchive.open(root, spec, self.projection.coordinates)

    def _save_row(self, archive: CompanySweepArchive, row: SweepRow, score: torch.Tensor) -> torch.Tensor:
        sketch = self._project(score)
        self._save_projected_row(archive, row, sketch)
        return sketch

    def _save_projected_row(self, archive: CompanySweepArchive, row: SweepRow, sketch: torch.Tensor) -> None:
        started = time.perf_counter()
        if row.row_id in archive.pending_row_ids:
            archive.write_row(row.row_id, sketch)
        elif not torch.equal(archive.read_row(row.row_id), sketch):
            raise ValueError("Resumed reconstructed row differs from its committed same-state sketch")
        self.timings["storage"] += time.perf_counter() - started

    def _project(self, score: torch.Tensor) -> torch.Tensor:
        started = time.perf_counter()
        sketch = self.projection.compress(score)
        self.timings["projection"] += time.perf_counter() - started
        return sketch

    def _project_certified(self, score: torch.Tensor) -> CertifiedProjection:
        result = self.projection.compress_with_certificate(score)
        self.timings["projection"] += result.projection_seconds
        self.timings["rounding_certification"] += result.instrumentation_seconds
        return result

    def _save_aggregate(self, archive: CompanySweepArchive, name: str, value: torch.Tensor) -> None:
        started = time.perf_counter()
        if name in archive.aggregate_names:
            if not torch.equal(archive.read_aggregate(name), value):
                raise ValueError("Resumed aggregate differs from its committed same-state sketch")
        else:
            archive.write_aggregate(name, value)
        self.timings["storage"] += time.perf_counter() - started

    def _finish(self, archive: CompanySweepArchive, scalars: CollectionScalars) -> None:
        started = time.perf_counter()
        if archive.is_finalized:
            if archive.read_scalars().payload != scalars.model_dump(mode="json"):
                raise ValueError("Resumed scalar accounting differs from its same-state archive")
        else:
            archive.write_scalars(scalars)
            archive.finalize()
        self.timings["storage"] += time.perf_counter() - started

    def _check_stored_force_closure(self, archive: CompanySweepArchive, plans: list[GroupForces]) -> list[ClosureCheck]:
        started = time.perf_counter()
        checks = check_stored_force_closure(archive, plans)
        self.timings["stored_sketch_readback_and_closure"] += time.perf_counter() - started
        return checks

    def collect_state(
        self,
        *,
        state: SweepState,
        train_rows: list[SweepRow],
        full_readout_rows: list[SweepRow],
        prefix_rows: list[SweepRow],
        prefix_requested_count: int,
        historical_reference: dict[str, torch.Tensor],
        learning_rate: float,
        output_root: Path,
    ) -> NumericalCollectionReceipt:
        require_cpu_round_to_nearest()
        if self.parameter_sha256() != state.parameter_sha256:
            raise ValueError("Collector state parameter hash does not match the live model")
        if state.phase == "terminal" and train_rows:
            raise ValueError("Terminal collection cannot declare another training update")
        if state.phase == "pre_update" and not train_rows:
            raise ValueError("Pre-update collection requires the actual training rows")
        if not prefix_rows:
            raise ValueError("A prefix gradient subset cannot be empty")
        expected_names = [coordinate.name for coordinate in self.basis.parameters]
        if set(historical_reference) != set(expected_names):
            raise ValueError("Historical reference coordinates do not cover the current trainable basis")
        for coordinate in self.basis.parameters:
            if list(historical_reference[coordinate.name].shape) != coordinate.shape:
                raise ValueError("Historical reference shape differs from the company basis")
        historical = torch.cat([historical_reference[name].detach().float().cpu().flatten() for name in expected_names])
        if not torch.isfinite(historical).all():
            raise ValueError("Historical reference contains non-finite values")
        self.timings.clear()
        self.adjoint_dtypes.clear()
        self._largest_reconstruction_staging = None
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        ledger = self.numerical_ledger()
        role_started = time.perf_counter()
        receiver_plans = prepare_receiver_weights(full_readout_rows)
        receiver_plan_by_row = {
            row_id: (plan, index) for plan in receiver_plans for index, row_id in enumerate(plan.row_ids)
        }
        receivers = {plan.company: torch.zeros(self.basis.dimension, dtype=torch.float32) for plan in receiver_plans}
        accumulation = {plan.company: ArithmeticEnvelope(dimension=self.basis.dimension) for plan in receiver_plans}
        row_certificates: dict[str, list[ReceiverRowCertificate]] = {plan.company: [] for plan in receiver_plans}
        readout = self._archive(output_root / "full_readout", state, full_readout_rows, len(full_readout_rows))

        def receive(row: SweepRow, score: torch.Tensor) -> None:
            plan, index = receiver_plan_by_row[row.row_id]
            started = time.perf_counter()
            receivers[row.company].add_(score.cpu(), alpha=plan.probability[index])
            self.timings["receiver_accumulation"] += time.perf_counter() - started
            projected = self._project_certified(score)
            self._save_projected_row(readout, row, projected.sketch)
            started = time.perf_counter()
            step = weighted_sum_step(
                accumulation[row.company], projected.certificate.input_norm_upper, plan.probability[index]
            )
            accumulation[row.company] = step.envelope
            row_certificates[row.company].append(
                ReceiverRowCertificate(
                    row_id=row.row_id, coefficient=step.coefficient, projection=projected.certificate
                )
            )
            self.timings["rounding_certification"] += time.perf_counter() - started

        completed = self.collect_rows(
            full_readout_rows,
            receive,
            score_device="model",
            on_micro_batch=lambda count: self._save_progress(
                output_root, state, full_readout_rows, count, role_started, is_archive_finalized=False
            ),
        )
        ledger["observed_capture_dtypes"] = TypeAdapter(JsonValue).validate_python(sorted(self.adjoint_dtypes))
        pooled_sketch = torch.zeros(self.projection.width, dtype=torch.float32)
        pooled_legacy = torch.zeros_like(pooled_sketch)
        receiver_closure: list[ReceiverClosureCertificate] = []
        for plan in receiver_plans:
            projected = self._project_certified(receivers[plan.company])
            sketch = projected.sketch
            legacy = sketch / plan.legacy_to_probability
            self._save_aggregate(readout, f"receiver__fresh_probability__{plan.company}", sketch)
            self._save_aggregate(readout, f"receiver__fresh_legacy_centered__{plan.company}", legacy)
            pooled_sketch.add_(sketch, alpha=plan.pooled_company_weight)
            pooled_legacy.add_(legacy, alpha=plan.pooled_company_weight)
            started = time.perf_counter()
            rows = row_certificates[plan.company]
            if len(rows) != len(plan.row_ids) or {row.row_id for row in rows} != set(plan.row_ids):
                raise ValueError("Receiver certificates do not cover the original receiver rows exactly once")
            coefficients = dict(zip(plan.row_ids, plan.probability, strict=True))
            if any(row.coefficient.nominal != coefficients[row.row_id] for row in rows):
                raise ValueError("Receiver certificate coefficients differ from their original row identities")
            offline = torch.zeros_like(sketch)
            offline_envelope = ArithmeticEnvelope(dimension=self.projection.width)
            for row in rows:
                stored = readout.read_row(row.row_id)
                step = weighted_sum_step(offline_envelope, fp32_norm_upper(stored), row.coefficient.nominal)
                offline.add_(stored, alpha=row.coefficient.nominal)
                offline_envelope = step.envelope
            check = receiver_closure_certificate(
                company=plan.company,
                rows=rows,
                accumulation=accumulation[plan.company],
                receiver_projection=projected.certificate,
                offline_sum=offline_envelope,
                observed_difference_norm_upper=fp32_difference_norm_upper(sketch, offline),
            )
            receiver_closure.append(check)
            self.timings["receiver_sketch_readback_and_certified_closure"] += time.perf_counter() - started
            if not check.passed:
                raise ArithmeticError(
                    "Saved readout sketches exceed the certified receiver/projection arithmetic bound"
                )
        self._save_aggregate(readout, "receiver__fresh_probability__pooled", pooled_sketch)
        self._save_aggregate(readout, "receiver__fresh_legacy_centered__pooled", pooled_legacy)
        self._save_aggregate(readout, "receiver__historical_fixed__pooled", self._project(historical))
        self._finish(
            readout,
            CollectionScalars(
                role="full_readout",
                numerical_ledger=ledger,
                sequence_logprobs=completed.sequence_logprobs,
                data={
                    "receiver_plans": [plan.model_dump(mode="json") for plan in receiver_plans],
                    "individual_to_receiver_closure": [check.model_dump(mode="json") for check in receiver_closure],
                },
            ),
        )
        archives = [str(readout.root)]
        self.timings["full_readout_total"] = time.perf_counter() - role_started
        self._save_progress(output_root, state, full_readout_rows, completed, role_started, is_archive_finalized=True)
        if train_rows:
            role_started = time.perf_counter()
            memory_requirement = self._contraction_memory_requirement(len(receivers) + 1)
            if self.device.type == "cuda":
                memory = _cuda_memory_for_requirement(
                    self.device, cast(int, memory_requirement["required_free_bytes"]), "training_contractions"
                )
                observation = ContractionMemoryObservation(
                    state=state,
                    observed_at_utc=datetime.now(UTC).isoformat(),
                    cuda_free_bytes=memory.free_bytes,
                    cuda_total_bytes=memory.total_bytes,
                    requirement=memory_requirement,
                )
                atomic_write_text(output_root / "contraction_memory.json", observation.model_dump_json(indent=2) + "\n")
                if memory.free_bytes < cast(int, memory_requirement["required_free_bytes"]):
                    raise MemoryError(f"Insufficient free CUDA memory for explicit contraction tensors: {observation}")
            ledger["contraction_memory_requirement"] = memory_requirement
            started = time.perf_counter()
            contraction_historical = historical.to(self.device)
            contraction_receivers = {company: receiver.to(self.device) for company, receiver in receivers.items()}
            self._synchronize()
            self.timings["contraction_operand_transfer"] += time.perf_counter() - started
            train = self._archive(output_root / "train", state, train_rows, len(train_rows))
            plans = prepare_training_forces(train_rows)
            plan_by_row = {row_id: (plan, index) for plan in plans for index, row_id in enumerate(plan.row_ids)}
            unordered_dots: dict[str, dict[str, dict[str, float]]] = {
                plan.group_id: defaultdict(dict) for plan in plans
            }
            force_sketches: dict[str, torch.Tensor] = {}

            def training(row: SweepRow, score: torch.Tensor) -> None:
                plan, index = plan_by_row[row.row_id]
                sketch = self._save_row(train, row, score)
                for channel in plan.channels:
                    key = f"force__{plan.group_id}__{channel.event}__{channel.component}"
                    if key not in force_sketches:
                        force_sketches[key] = torch.zeros_like(sketch)
                    force_sketches[key].add_(sketch, alpha=channel.weights[index])
                started = time.perf_counter()
                group_dots = unordered_dots[plan.group_id]
                group_dots["historical_fixed/pooled"][row.row_id] = direct_dot(contraction_historical, score)
                pooled = legacy_pooled = 0.0
                for receiver_plan in receiver_plans:
                    value = direct_dot(contraction_receivers[receiver_plan.company], score)
                    legacy = value / receiver_plan.legacy_to_probability
                    group_dots[f"fresh_probability/{receiver_plan.company}"][row.row_id] = value
                    group_dots[f"fresh_legacy_centered/{receiver_plan.company}"][row.row_id] = legacy
                    pooled += value * receiver_plan.pooled_company_weight
                    legacy_pooled += legacy * receiver_plan.pooled_company_weight
                group_dots["fresh_probability/pooled"][row.row_id] = pooled
                group_dots["fresh_legacy_centered/pooled"][row.row_id] = legacy_pooled
                self.timings["direct_contractions"] += time.perf_counter() - started

            completed = self.collect_rows(
                train_rows,
                training,
                score_device="model",
                on_micro_batch=lambda count: self._save_progress(
                    output_root, state, train_rows, count, role_started, is_archive_finalized=False
                ),
            )
            del contraction_historical, contraction_receivers
            dots = {
                plan.group_id: {
                    key: [values[row_id] for row_id in plan.row_ids]
                    for key, values in unordered_dots[plan.group_id].items()
                }
                for plan in plans
            }
            accounting = [account_responses(plan, dots[plan.group_id], learning_rate=learning_rate) for plan in plans]
            for key, sketch in force_sketches.items():
                self._save_aggregate(train, key, sketch)
            sketch_closure = self._check_stored_force_closure(train, plans)
            self._finish(
                train,
                CollectionScalars(
                    role="train",
                    numerical_ledger=ledger,
                    sequence_logprobs=completed.sequence_logprobs,
                    data={
                        "force_plans": [plan.model_dump(mode="json") for plan in plans],
                        "stored_sketch_closure": [check.model_dump(mode="json") for check in sketch_closure],
                        "responses": [result.model_dump(mode="json") for result in accounting],
                        "row_dots": TypeAdapter(JsonValue).validate_python(dots),
                        "learning_rate": learning_rate,
                    },
                ),
            )
            archives.append(str(train.root))
            self.timings["training_total"] = time.perf_counter() - role_started
            self._save_progress(output_root, state, train_rows, completed, role_started, is_archive_finalized=True)
        role_started = time.perf_counter()
        prefix = self._archive(output_root / "prefix", state, prefix_rows, prefix_requested_count)
        prefix_groups: dict[str, list[SweepRow]] = defaultdict(list)
        prefix_sketches: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
        for row in prefix_rows:
            prefix_groups[row.company].append(row)
        if set(prefix_groups) != set(receivers):
            raise ValueError("Prefix differentiated subset does not cover the common all-company panel")

        def prefix_row(row: SweepRow, score: torch.Tensor) -> None:
            prefix_sketches[row.company][row.row_id] = self._save_row(prefix, row, score)

        completed = self.collect_rows(
            prefix_rows,
            prefix_row,
            score_device="model",
            on_micro_batch=lambda count: self._save_progress(
                output_root, state, prefix_rows, count, role_started, is_archive_finalized=False
            ),
        )
        precisions = []
        pooled_prefix = torch.zeros(self.projection.width, dtype=torch.float32)
        for company, rows in prefix_groups.items():
            mean = torch.zeros(self.projection.width, dtype=torch.float32)
            for sketch in prefix_sketches[company].values():
                mean.add_(sketch, alpha=1 / len(rows))
            self._save_aggregate(prefix, f"prefix_probability__{company}", mean)
            pooled_prefix.add_(mean, alpha=1 / len(prefix_groups))
            precisions.append(prefix_precision(company, rows, prefix_sketches[company]))
        self._save_aggregate(prefix, "prefix_probability__pooled", pooled_prefix)
        self._finish(
            prefix,
            CollectionScalars(
                role="prefix",
                numerical_ledger=ledger,
                sequence_logprobs=completed.sequence_logprobs,
                data={
                    "gradient_precision": [precision.model_dump(mode="json") for precision in precisions],
                    "denominator": "all selected draws within each company, including skipped negative draws",
                },
            ),
        )
        archives.append(str(prefix.root))
        self.timings["prefix_total"] = time.perf_counter() - role_started
        self._save_progress(output_root, state, prefix_rows, completed, role_started, is_archive_finalized=True)
        if self.parameter_sha256() != state.parameter_sha256:
            raise ValueError("Diagnostic collection changed model parameters")
        return NumericalCollectionReceipt(
            state=state,
            archives=archives,
            numerical_ledger=ledger,
            timings_seconds=dict(self.timings),
            memory_bytes={
                "host_peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "cuda_peak_allocated": torch.cuda.max_memory_allocated(self.device)
                if self.device.type == "cuda"
                else 0,
                "cuda_peak_reserved": torch.cuda.max_memory_reserved(self.device) if self.device.type == "cuda" else 0,
            },
        )
