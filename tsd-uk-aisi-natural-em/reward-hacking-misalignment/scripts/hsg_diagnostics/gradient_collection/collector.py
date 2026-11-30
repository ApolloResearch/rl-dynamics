"""Compute and save the model gradient produced by each generated response.

The collector derives gradients for the trainable Low-Rank Adaptation (LoRA) weights in a
fixed order for three objectives: response log probability, exact training loss, and the
penalty for differing from a reference model. It can move saved activations to the CPU to
reduce GPU memory, writes bfloat16 files, returns float32 summaries, and restores model and
random state without filling parameter ``.grad`` fields.
"""

import math
import random
import time
import weakref
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Literal, Self, cast

import torch
import torch.nn.functional as F
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from einops import einsum, rearrange
from hsg_diagnostics.constants import (
    ARCHIVE_FORMAT,
    GRADIENT_KIND_KL,
    GRADIENT_KIND_REALIZED_LOSS,
    GRADIENT_KIND_SCORE_FUNCTION,
    POPULATION_EM_READOUT,
    POPULATION_READOUT,
    POPULATION_TRAIN,
    PRODUCTION_ZERO_THREE_CANDIDATE_PARAMETERS,
    PRODUCTION_ZERO_THREE_HANDLE_BYTES,
    PRODUCTION_ZERO_THREE_HANDLE_COUNT,
    READOUT_GRADIENT_KIND,
    ActiveReadoutGradientKind,
    activation_offload_resident_budget_bytes,
    activation_offload_token_threshold,
    activation_spill_target_bytes,
    estimated_activation_graph_bytes,
)
from hsg_diagnostics.readout_and_terms.importance_sampling import (
    apply_sequence_importance_weights,
    compute_sequence_importance_weights,
)
from hsg_diagnostics.storage_and_upload.archive import (
    ParameterSchema,
    RealizedLossShardManifestRow,
    ShardManifestRow,
    StepArchive,
    normalize_parameter_name,
)
from peft.tuners.lora.layer import LoraLayer
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch.utils.hooks import RemovableHandle
from transformers import PreTrainedModel

_DOT_FLAT_GRADS_CHUNK_ROWS = 4
_DOT_FLAT_GRADS_PARAMETER_CHUNK_NUMEL = 4 * 1024 * 1024
_RECONSTRUCTION_TOKEN_CHUNK_SIZE = 256
# Completion-position chunk for the fp32 log-softmax over the ~248K Olmo vocab, bounding the transient
# GPU memory of the per-rollout log-probability forward (see _compute_completion_logps).
_LOGPS_POSITION_CHUNK_SIZE = 128
_DEFAULT_MAX_PINNED_STAGING_BYTES = 256 * 1024**2


class _BackwardTraversalAnchor(torch.autograd.Function):
    """Join captured outputs to one scalar edge without changing their values."""

    @staticmethod
    def forward(ctx: object, output: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        del ctx, anchor
        return output

    @staticmethod
    def backward(ctx: object, output_gradient: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        del ctx
        return output_gradient, output_gradient.new_zeros(())


class SequenceBatch(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    input_ids: list[torch.Tensor]
    completion_masks: list[torch.Tensor]
    sequence_indices: list[int]

    @model_validator(mode="after")
    def validate_rows(self) -> Self:
        row_count = len(self.input_ids)
        if row_count == 0:
            raise ValueError("SequenceBatch must contain at least one sequence")
        if len(self.completion_masks) != row_count or len(self.sequence_indices) != row_count:
            raise ValueError(
                "SequenceBatch fields must have matching lengths: "
                f"input_ids={row_count}, completion_masks={len(self.completion_masks)}, "
                f"sequence_indices={len(self.sequence_indices)}"
            )
        if len(set(self.sequence_indices)) != row_count:
            raise ValueError(f"SequenceBatch sequence_indices must be unique, got {self.sequence_indices}")
        for row_index, (input_ids, completion_mask) in enumerate(
            zip(self.input_ids, self.completion_masks, strict=True)
        ):
            _validate_sequence_row(row_index=row_index, input_ids=input_ids, completion_mask=completion_mask)
        return self


class ObjectiveSpec(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    gradient_kind: str
    per_token_coefficients: list[torch.Tensor] | None

    @model_validator(mode="after")
    def validate_kind_and_coefficients(self) -> Self:
        if self.gradient_kind == GRADIENT_KIND_SCORE_FUNCTION:
            if self.per_token_coefficients is not None:
                raise ValueError("score_function objective must use uniform coefficients, not supplied coefficients")
            return self
        if self.gradient_kind not in (GRADIENT_KIND_REALIZED_LOSS, GRADIENT_KIND_KL):
            raise ValueError(f"Unsupported gradient_kind={self.gradient_kind!r}")
        if self.per_token_coefficients is None:
            raise ValueError(f"{self.gradient_kind} objective requires per_token_coefficients")
        return self


class ExtractionResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    ordered_sequence_indices: list[int]
    q_values: dict[str, list[float]]
    logprob_sums: list[float]
    completion_token_counts: list[int]
    weighted_sums: dict[str, torch.Tensor]
    retained_flat_grads: torch.Tensor | None
    per_token_trainer_logprobs: list[torch.Tensor] | None = None
    importance_log_ratios: list[float] | None = None
    importance_ratios: list[float] | None = None

    @model_validator(mode="after")
    def validate_identity_join(self) -> Self:
        row_count = len(self.ordered_sequence_indices)
        if len(set(self.ordered_sequence_indices)) != row_count:
            raise ValueError(f"ordered_sequence_indices must be unique, got {self.ordered_sequence_indices}")
        if len(self.logprob_sums) != row_count or len(self.completion_token_counts) != row_count:
            raise ValueError(
                "ExtractionResult per-sequence fields must align with ordered_sequence_indices: "
                f"indices={row_count}, logprob_sums={len(self.logprob_sums)}, "
                f"completion_token_counts={len(self.completion_token_counts)}"
            )
        mismatched_q_labels = {
            label: len(values) for label, values in self.q_values.items() if len(values) != row_count
        }
        if mismatched_q_labels:
            raise ValueError(
                "ExtractionResult q_values must align with ordered_sequence_indices: "
                f"indices={row_count}, mismatched_labels={mismatched_q_labels}"
            )
        if (self.importance_log_ratios is None) != (self.importance_ratios is None):
            raise ValueError("importance log-ratios and ratios must be present together")
        if self.importance_log_ratios is not None and self.importance_ratios is not None:
            if len(self.importance_log_ratios) != row_count or len(self.importance_ratios) != row_count:
                raise ValueError("importance weights must align with ordered_sequence_indices")
            for log_ratio, ratio in zip(self.importance_log_ratios, self.importance_ratios, strict=True):
                if not math.isfinite(log_ratio) or not math.isfinite(ratio) or ratio <= 0.0:
                    raise ValueError("importance weights must have finite log-ratios and finite positive ratios")
                try:
                    expected_ratio = math.exp(log_ratio)
                except OverflowError as error:
                    raise ValueError("importance log-ratio overflows float64") from error
                if not math.isclose(ratio, expected_ratio, rel_tol=1e-12, abs_tol=0.0):
                    raise ValueError("importance ratio does not match its log-ratio")
        if self.retained_flat_grads is not None:
            if self.retained_flat_grads.ndim != 2 or self.retained_flat_grads.shape[0] != row_count:
                raise ValueError(
                    "retained_flat_grads must have one row per ordered_sequence_indices entry, got "
                    f"shape={tuple(self.retained_flat_grads.shape)}, indices={row_count}"
                )
            if self.retained_flat_grads.device.type != "cpu" or self.retained_flat_grads.dtype != torch.bfloat16:
                raise TypeError(
                    "retained_flat_grads must be CPU bf16, got "
                    f"device={self.retained_flat_grads.device}, dtype={self.retained_flat_grads.dtype}"
                )
        if self.per_token_trainer_logprobs is not None:
            if len(self.per_token_trainer_logprobs) != row_count:
                raise ValueError(
                    "per_token_trainer_logprobs must have one row per ordered_sequence_indices entry, got "
                    f"rows={len(self.per_token_trainer_logprobs)}, indices={row_count}"
                )
            for row_index, row in enumerate(self.per_token_trainer_logprobs):
                if row.ndim != 1 or row.device.type != "cpu" or row.dtype != torch.float32:
                    raise TypeError(
                        f"per_token_trainer_logprobs row {row_index} must be a CPU fp32 vector, got "
                        f"shape={tuple(row.shape)}, device={row.device}, dtype={row.dtype}"
                    )
                if not torch.isfinite(row).all():
                    raise ValueError(f"per_token_trainer_logprobs row {row_index} contains non-finite values")
        return self


class TrainableParameterInfo(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    parameter_name: str
    parameter: torch.nn.Parameter


class Zero3ParameterState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    parameter_name: str
    ds_id: int
    status: str


class Zero3ParameterInventory(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    parameters: list[Zero3ParameterState]


class Zero3ParameterGatherPayload(BaseModel):
    """One rank's contribution to the parameter-state gather, carrying its local validation outcome.

    Rank-local validation cannot raise before the gather without stranding the peers inside it, so the
    failure travels as data and every rank raises together on the far side.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    failure: str | None
    inventory: str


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


class MicroBatchPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    positions: list[int]
    rectangular_token_count: int


class MicroBatchEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    phase: Literal["start", "end"]
    micro_batch_index: int
    micro_batch_count: int
    input_positions: list[int]
    sequence_indices: list[int]
    rectangular_token_count: int
    completion_token_count: int
    is_padding: bool
    activation_offload: bool
    activation_spill_target_bytes: int | None
    activation_offload_token_threshold: int | None
    activation_offload_decision_seconds: float = Field(ge=0.0)
    cuda_allocator_backend: Literal["native"] | None
    activation_offload_headroom_bytes: int | None = Field(gt=0)
    cuda_free_bytes_at_start: int | None
    cuda_allocator_reserved_bytes_at_start: int | None
    cuda_allocator_active_bytes_at_start: int | None
    cuda_allocator_reusable_bytes_at_start: int | None
    cuda_effective_available_bytes_at_start: int | None
    cuda_resident_budget_bytes_at_start: int | None = Field(ge=0)
    cuda_allocator_active_bytes_peak_since_reset_at_start: int | None = Field(ge=0)
    cuda_allocator_active_bytes_peak_since_reset_at_end: int | None = Field(ge=0)
    cuda_allocator_active_bytes_observed_max: int | None = Field(ge=0)
    cuda_effective_available_bytes_observed_min: int | None = Field(ge=0)
    cuda_allocator_observation_count: int | None = Field(ge=1)
    estimated_graph_bytes: int
    offload_seconds: float
    offload_path_seconds: float
    saved_tensor_resident_bytes: int
    pinned_staging_cap_bytes: int
    pinned_staging_leased_bytes: int
    pinned_staging_available_bytes: int
    pinned_staging_reserved_bytes: int
    pinned_staging_peak_leased_bytes: int
    pageable_saved_tensor_bytes: int
    zero_three_parameter_handle_count: int
    zero_three_parameter_handle_bytes: int
    explicit_activation_stash_bytes: int
    output_gradient_stash_bytes: int

    @model_validator(mode="after")
    def validate_activation_spill(self) -> Self:
        if self.activation_offload is not (self.activation_spill_target_bytes != 0):
            raise ValueError(
                "Activation-offload boolean disagrees with the spill target: "
                f"activation_offload={self.activation_offload}, "
                f"activation_spill_target_bytes={self.activation_spill_target_bytes}"
            )
        if self.phase == "start" and self.saved_tensor_resident_bytes != 0:
            raise ValueError("Micro-batch start events cannot record resident saved-tensor bytes")
        return self

    @model_validator(mode="after")
    def validate_cuda_allocator_execution_observations(self) -> Self:
        decision_measurements = (
            self.cuda_free_bytes_at_start,
            self.cuda_allocator_reserved_bytes_at_start,
            self.cuda_allocator_active_bytes_at_start,
            self.cuda_allocator_reusable_bytes_at_start,
            self.cuda_effective_available_bytes_at_start,
        )
        execution_values = (
            self.cuda_allocator_active_bytes_peak_since_reset_at_start,
            self.cuda_allocator_active_bytes_observed_max,
            self.cuda_effective_available_bytes_observed_min,
            self.cuda_allocator_observation_count,
        )
        if all(value is None for value in decision_measurements):
            if any(
                value is not None
                for value in (*execution_values, self.cuda_allocator_active_bytes_peak_since_reset_at_end)
            ):
                raise ValueError("CUDA allocator execution observations require decision-time CUDA measurements")
            return self
        if any(value is None for value in decision_measurements):
            raise ValueError("Decision-time CUDA allocator measurements must be all present or all absent")
        if any(value is None for value in execution_values):
            raise ValueError("Decision-time CUDA measurements require execution observations")
        if self.cuda_allocator_backend != "native":
            raise ValueError("CUDA allocator execution observations require the native allocator backend")
        if self.cuda_allocator_active_bytes_at_start is None or self.cuda_effective_available_bytes_at_start is None:
            raise ValueError("CUDA allocator execution observations require decision-time CUDA measurements")
        start_peak = cast(int, self.cuda_allocator_active_bytes_peak_since_reset_at_start)
        observed_max = cast(int, self.cuda_allocator_active_bytes_observed_max)
        observed_min = cast(int, self.cuda_effective_available_bytes_observed_min)
        observation_count = cast(int, self.cuda_allocator_observation_count)
        if observed_max < self.cuda_allocator_active_bytes_at_start:
            raise ValueError("Observed CUDA allocator active-byte maximum cannot be below its start value")
        if observed_min > self.cuda_effective_available_bytes_at_start:
            raise ValueError("Observed effective CUDA availability minimum cannot exceed its start value")
        if self.phase == "start":
            if self.cuda_allocator_active_bytes_peak_since_reset_at_end is not None:
                raise ValueError("Start events cannot record an end-of-micro-batch CUDA allocator peak")
            if observed_max != self.cuda_allocator_active_bytes_at_start:
                raise ValueError("Start-event observed CUDA allocator active bytes must equal the start value")
            if observed_min != self.cuda_effective_available_bytes_at_start:
                raise ValueError("Start-event observed effective CUDA availability must equal the start value")
            if observation_count != 1:
                raise ValueError("Start events must contain exactly one CUDA allocator observation")
            if start_peak < observed_max:
                raise ValueError("Start CUDA allocator peak cannot be below current active bytes")
            return self
        end_peak = self.cuda_allocator_active_bytes_peak_since_reset_at_end
        if end_peak is None:
            raise ValueError("End events with CUDA allocator observations require the end peak")
        if end_peak < start_peak:
            raise ValueError("End CUDA allocator peak cannot be below the start peak")
        if end_peak < observed_max:
            raise ValueError("End CUDA allocator peak cannot be below the observed active-byte maximum")
        if observation_count < 2:
            raise ValueError("End events must include at least one post-decision CUDA allocator observation")
        return self


class PinnedStagingTelemetry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cap_bytes: int
    leased_bytes: int
    available_bytes: int
    reserved_bytes: int
    peak_leased_bytes: int
    transfer_count: int
    transferred_bytes: int
    staging_transfer_wall_seconds: float
    backpressure_wait_seconds: float
    peak_pageable_saved_tensor_bytes: int
    peak_explicit_activation_stash_bytes: int
    peak_output_gradient_stash_bytes: int


class PreparedMicroBatch(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    completion_ids: torch.Tensor
    raw_completion_mask: torch.Tensor
    coefficients: torch.Tensor
    completion_token_counts: list[int]


class GradientCheckpointingModuleState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    module_name: str
    module: torch.nn.Module
    was_enabled: bool
    had_checkpointing_function: bool
    checkpointing_function: object | None


class RandomStateSnapshot(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    python_random_state: tuple[int, tuple[int, ...], float | None]
    torch_random_state: torch.Tensor
    cuda_random_states: dict[int, torch.Tensor]


class ActivationOffloadDecision(BaseModel):
    """Say how many saved-tensor bytes a micro-batch must spill, not merely whether it spills.

    `spill_target_bytes` carries the whole decision. Zero keeps the micro-batch fully resident. A
    positive value is the quantitative target the pack hook spills up to before keeping the rest of
    the graph resident. `None` is the unbounded target used by the two paths that cannot size a
    budget -- forced offload without automatic residency, and a non-CUDA device -- and spills every
    saved tensor. `activation_offload` stays as the derived boolean `spill_target_bytes != 0`,
    because the saved-tensor path and explicit LoRA-activation stash still switch on it as a
    whole-micro-batch path. Output gradients are consumed by module hooks during backward and are
    never retained as an auxiliary stash.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    activation_offload: bool
    spill_target_bytes: int | None = Field(ge=0)
    token_threshold: int | None
    cuda_allocator_backend: Literal["native"] | None
    activation_offload_headroom_bytes: int | None = Field(gt=0)
    cuda_free_bytes: int | None
    cuda_allocator_reserved_bytes: int | None
    cuda_allocator_active_bytes: int | None
    cuda_allocator_reusable_bytes: int | None
    cuda_effective_available_bytes: int | None
    cuda_resident_budget_bytes: int | None = Field(ge=0)
    cuda_allocator_active_bytes_peak_since_reset: int | None = Field(ge=0)
    estimated_graph_bytes: int

    @model_validator(mode="after")
    def validate_allocator_accounting(self) -> Self:
        if self.activation_offload is not (self.spill_target_bytes != 0):
            raise ValueError(
                "Activation-offload boolean disagrees with the spill target: "
                f"activation_offload={self.activation_offload}, spill_target_bytes={self.spill_target_bytes}"
            )
        allocator_values = (
            self.cuda_free_bytes,
            self.cuda_allocator_reserved_bytes,
            self.cuda_allocator_active_bytes,
            self.cuda_allocator_reusable_bytes,
            self.cuda_effective_available_bytes,
            self.cuda_allocator_active_bytes_peak_since_reset,
        )
        if all(value is None for value in allocator_values):
            if self.token_threshold is not None or self.cuda_resident_budget_bytes is not None:
                raise ValueError("A token threshold and resident budget require CUDA allocator measurements")
            if self.spill_target_bytes is not None and self.spill_target_bytes > 0:
                raise ValueError("A sized spill target requires CUDA allocator measurements")
            policy_values = (self.cuda_allocator_backend, self.activation_offload_headroom_bytes)
            if any(value is None for value in policy_values) and not all(value is None for value in policy_values):
                raise ValueError("CUDA allocator backend and activation-offload headroom must appear together")
            if self.activation_offload_headroom_bytes is not None:
                if self.activation_offload_headroom_bytes <= 0:
                    raise ValueError("Activation-offload headroom must be positive")
                if not self.activation_offload:
                    raise ValueError("Automatic activation offload without CUDA measurements must offload")
            return self
        if any(value is None for value in allocator_values):
            raise ValueError("CUDA allocator availability measurements must be all present or all absent")
        if self.cuda_allocator_backend != "native":
            raise ValueError("CUDA allocator availability measurements require the native allocator backend")
        if self.activation_offload_headroom_bytes is None or self.activation_offload_headroom_bytes <= 0:
            raise ValueError("CUDA allocator availability measurements require positive activation-offload headroom")
        if self.cuda_resident_budget_bytes is None:
            raise ValueError("CUDA allocator availability measurements require a resident budget")
        free_bytes = cast(int, self.cuda_free_bytes)
        reserved_bytes = cast(int, self.cuda_allocator_reserved_bytes)
        active_bytes = cast(int, self.cuda_allocator_active_bytes)
        reusable_bytes = cast(int, self.cuda_allocator_reusable_bytes)
        effective_available_bytes = cast(int, self.cuda_effective_available_bytes)
        active_peak_since_reset = cast(int, self.cuda_allocator_active_bytes_peak_since_reset)
        if min(free_bytes, reserved_bytes, active_bytes, reusable_bytes, effective_available_bytes) < 0:
            raise ValueError("CUDA allocator availability measurements must be non-negative")
        if active_bytes > reserved_bytes:
            raise ValueError(
                f"CUDA allocator active bytes exceed reserved bytes: active={active_bytes}, reserved={reserved_bytes}"
            )
        if active_peak_since_reset < active_bytes:
            raise ValueError(
                "CUDA allocator active-byte peak cannot be below current active bytes: "
                f"peak={active_peak_since_reset}, active={active_bytes}"
            )
        expected_reusable_bytes = reserved_bytes - active_bytes
        if reusable_bytes != expected_reusable_bytes:
            raise ValueError(
                "CUDA allocator reusable bytes disagree with reserved-active: "
                f"recorded={reusable_bytes}, expected={expected_reusable_bytes}"
            )
        expected_available_bytes = free_bytes + reusable_bytes
        if effective_available_bytes != expected_available_bytes:
            raise ValueError(
                "Effective CUDA availability disagrees with driver-free plus allocator-reusable bytes: "
                f"recorded={effective_available_bytes}, expected={expected_available_bytes}"
            )
        expected_resident_budget_bytes = activation_offload_resident_budget_bytes(
            effective_available_bytes=expected_available_bytes,
            headroom_bytes=self.activation_offload_headroom_bytes,
        )
        if self.cuda_resident_budget_bytes != expected_resident_budget_bytes:
            raise ValueError(
                "CUDA resident budget disagrees with effective availability minus headroom: "
                f"recorded={self.cuda_resident_budget_bytes}, expected={expected_resident_budget_bytes}"
            )
        expected_threshold = activation_offload_token_threshold(expected_resident_budget_bytes)
        if self.token_threshold != expected_threshold:
            raise ValueError(
                "Activation-offload token threshold disagrees with the CUDA resident budget: "
                f"recorded={self.token_threshold}, expected={expected_threshold}"
            )
        expected_spill_target_bytes = activation_spill_target_bytes(
            estimated_graph_bytes=self.estimated_graph_bytes,
            resident_budget_bytes=expected_resident_budget_bytes,
        )
        if self.spill_target_bytes != expected_spill_target_bytes:
            raise ValueError(
                "Activation spill target disagrees with estimated graph and CUDA resident budget: "
                f"recorded={self.spill_target_bytes}, expected={expected_spill_target_bytes}"
            )
        expected_offload = self.estimated_graph_bytes > expected_resident_budget_bytes
        if self.activation_offload is not expected_offload:
            raise ValueError(
                "Activation-offload decision disagrees with estimated graph and CUDA resident budget: "
                f"recorded={self.activation_offload}, expected={expected_offload}"
            )
        return self

    @property
    def offloads_auxiliary_stashes(self) -> bool:
        """Say whether the explicit LoRA activations also leave the device.

        Activations are not saved tensors: hook reconstruction needs them during backward, so the
        unbounded offload path ships them to the host and stages them back module by module. A sized
        spill target keeps them resident because `estimated_activation_graph_bytes` budgets for the
        resident path. Output gradients remain on the training device only for the duration of their
        module hook and are not part of this decision.
        """
        return self.spill_target_bytes is None


class _CudaAllocatorAvailability(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    driver_free_bytes: int = Field(ge=0)
    allocator_reserved_bytes: int = Field(ge=0)
    allocator_active_bytes: int = Field(ge=0)
    allocator_reusable_bytes: int = Field(ge=0)
    effective_available_bytes: int = Field(ge=0)
    allocator_active_bytes_peak_since_reset: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_accounting(self) -> Self:
        if self.allocator_active_bytes > self.allocator_reserved_bytes:
            raise ValueError(
                "CUDA allocator active bytes exceed reserved bytes: "
                f"active={self.allocator_active_bytes}, reserved={self.allocator_reserved_bytes}"
            )
        if self.allocator_active_bytes_peak_since_reset < self.allocator_active_bytes:
            raise ValueError(
                "CUDA allocator active-byte peak cannot be below current active bytes: "
                f"peak={self.allocator_active_bytes_peak_since_reset}, active={self.allocator_active_bytes}"
            )
        expected_reusable_bytes = self.allocator_reserved_bytes - self.allocator_active_bytes
        if self.allocator_reusable_bytes != expected_reusable_bytes:
            raise ValueError(
                "CUDA allocator reusable bytes disagree with reserved-active: "
                f"recorded={self.allocator_reusable_bytes}, expected={expected_reusable_bytes}"
            )
        expected_available_bytes = self.driver_free_bytes + self.allocator_reusable_bytes
        if self.effective_available_bytes != expected_available_bytes:
            raise ValueError(
                "Effective CUDA availability disagrees with driver-free plus allocator-reusable bytes: "
                f"recorded={self.effective_available_bytes}, expected={expected_available_bytes}"
            )
        return self


class _CudaAllocatorExecutionTelemetry(BaseModel):
    """Read-only native allocator evidence observed at explicit collector phase boundaries.

    The since-reset fields are process-global PyTorch allocator peaks. The collector reads but
    never resets them, because resetting would corrupt any enclosing trainer telemetry.
    The observed extrema cover the decision point and the forward, autograd, output-stash,
    reconstruction, sink, and cleanup boundaries reached by that micro-batch. They are not a
    continuously sampled driver-memory low-water mark; pending-stream active blocks make the
    checkpoint observations conservative for residual-capacity validation.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    cuda_allocator_active_bytes_peak_since_reset_at_start: int | None = Field(ge=0)
    cuda_allocator_active_bytes_peak_since_reset_at_end: int | None = Field(ge=0)
    cuda_allocator_active_bytes_observed_max: int | None = Field(ge=0)
    cuda_effective_available_bytes_observed_min: int | None = Field(ge=0)
    cuda_allocator_observation_count: int | None = Field(ge=1)


class _CudaAllocatorExecutionTracker:
    def __init__(self, initial_availability: _CudaAllocatorAvailability | None) -> None:
        self._observation_count = 0
        self._active_bytes_peak_since_reset_at_start: int | None = None
        self._active_bytes_peak_since_reset_at_end: int | None = None
        self._active_bytes_observed_max: int | None = None
        self._effective_available_bytes_observed_min: int | None = None
        if initial_availability is not None:
            self._record(initial_availability)
            self._active_bytes_peak_since_reset_at_start = initial_availability.allocator_active_bytes_peak_since_reset

    @classmethod
    def from_decision(
        cls,
        *,
        decision: ActivationOffloadDecision,
        device: torch.device,
        enabled: bool,
    ) -> Self:
        if not enabled or device.type != "cuda" or decision.cuda_allocator_backend is None:
            return cls(None)
        if decision.cuda_allocator_backend != "native":
            raise RuntimeError(
                "CUDA allocator execution telemetry requires the native allocator backend, "
                f"got {decision.cuda_allocator_backend!r}"
            )
        required_values = (
            decision.cuda_free_bytes,
            decision.cuda_allocator_reserved_bytes,
            decision.cuda_allocator_active_bytes,
            decision.cuda_allocator_reusable_bytes,
            decision.cuda_effective_available_bytes,
            decision.cuda_allocator_active_bytes_peak_since_reset,
        )
        if any(value is None for value in required_values):
            raise RuntimeError("Native CUDA execution telemetry is missing decision-time allocator measurements")
        return cls(
            _CudaAllocatorAvailability(
                driver_free_bytes=cast(int, decision.cuda_free_bytes),
                allocator_reserved_bytes=cast(int, decision.cuda_allocator_reserved_bytes),
                allocator_active_bytes=cast(int, decision.cuda_allocator_active_bytes),
                allocator_reusable_bytes=cast(int, decision.cuda_allocator_reusable_bytes),
                effective_available_bytes=cast(int, decision.cuda_effective_available_bytes),
                allocator_active_bytes_peak_since_reset=cast(
                    int,
                    decision.cuda_allocator_active_bytes_peak_since_reset,
                ),
            )
        )

    @property
    def enabled(self) -> bool:
        return self._observation_count > 0

    def observe(self, device: torch.device) -> None:
        if not self.enabled:
            return
        self._record(_cuda_allocator_availability(device))

    def telemetry(self, *, phase: Literal["start", "end"]) -> _CudaAllocatorExecutionTelemetry:
        if not self.enabled:
            return _CudaAllocatorExecutionTelemetry(
                cuda_allocator_active_bytes_peak_since_reset_at_start=None,
                cuda_allocator_active_bytes_peak_since_reset_at_end=None,
                cuda_allocator_active_bytes_observed_max=None,
                cuda_effective_available_bytes_observed_min=None,
                cuda_allocator_observation_count=None,
            )
        if self._active_bytes_peak_since_reset_at_start is None:
            raise RuntimeError("Enabled CUDA allocator execution telemetry has no start peak")
        if self._active_bytes_observed_max is None or self._effective_available_bytes_observed_min is None:
            raise RuntimeError("Enabled CUDA allocator execution telemetry has no observed extrema")
        if phase == "start" and self._observation_count != 1:
            raise RuntimeError("Start CUDA allocator telemetry must be captured before execution observations")
        return _CudaAllocatorExecutionTelemetry(
            cuda_allocator_active_bytes_peak_since_reset_at_start=(self._active_bytes_peak_since_reset_at_start),
            cuda_allocator_active_bytes_peak_since_reset_at_end=(
                self._active_bytes_peak_since_reset_at_end if phase == "end" else None
            ),
            cuda_allocator_active_bytes_observed_max=self._active_bytes_observed_max,
            cuda_effective_available_bytes_observed_min=self._effective_available_bytes_observed_min,
            cuda_allocator_observation_count=self._observation_count,
        )

    def _record(self, availability: _CudaAllocatorAvailability) -> None:
        if (
            self._active_bytes_peak_since_reset_at_start is not None
            and availability.allocator_active_bytes_peak_since_reset < self._active_bytes_peak_since_reset_at_start
        ):
            raise RuntimeError(
                "Process-global CUDA allocator peak decreased during a micro-batch; "
                "another component reset the peak counter"
            )
        self._observation_count += 1
        if self._active_bytes_observed_max is None:
            self._active_bytes_observed_max = availability.allocator_active_bytes
        else:
            self._active_bytes_observed_max = max(
                self._active_bytes_observed_max,
                availability.allocator_active_bytes,
            )
        if self._effective_available_bytes_observed_min is None:
            self._effective_available_bytes_observed_min = availability.effective_available_bytes
        else:
            self._effective_available_bytes_observed_min = min(
                self._effective_available_bytes_observed_min,
                availability.effective_available_bytes,
            )
        self._active_bytes_peak_since_reset_at_end = availability.allocator_active_bytes_peak_since_reset


class _SavedTensorOffloadMetrics:
    def __init__(self) -> None:
        self.transfer_seconds = 0.0
        # Bytes actually spilled to the host: the compacted host copies, which is the device memory
        # the spill releases. `resident_saved_tensor_bytes` is its complement, the nominal bytes of
        # device-resident saved tensors the pack hook deliberately left in place.
        self.pageable_saved_tensor_bytes = 0
        self.resident_saved_tensor_bytes = 0
        self.zero_three_parameter_handle_count = 0
        self.zero_three_parameter_handle_bytes = 0


class _OffloadedSavedTensor(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    cpu_tensor: torch.Tensor
    device: torch.device
    original_shape: tuple[int, ...]
    original_stride: tuple[int, ...]


class _ResidentSavedTensor(BaseModel):
    """Carry a device-resident saved tensor together with the version autograd would have checked.

    `saved_tensors_hooks` replaces autograd's `SavedVariable`, and with it the version-counter check
    that aborts a backward whose saved activation was mutated in place. Losing that check is not
    theoretical: a probe of the bare detach hook returned gradient 6 where unhooked autograd raised
    a version-mismatch error and the correct gradient was 4. Partial offload makes the hooked
    resident population larger, so the check is reinstated here for every save the hook leaves on
    the device. `detach()` shares the source tensor's version counter, so a mutation through any
    alias is visible.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    tensor: torch.Tensor
    saved_version: int


class _PackedZeroThreeParameter(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    parameter: torch.nn.Parameter
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int
    parameter_shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device


class _ZeroThreeHandleCoverage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    handle_count: int = Field(gt=0)
    handle_bytes: int = Field(gt=0)


class _ZeroThreeParameterIndex:
    """Recognize saved tensors that alias a gathered, frozen ZeRO-3 base parameter.

    Gradient checkpointing is disabled during extraction, so every base `nn.Linear` keeps its
    weight in the autograd graph for the whole rollout: the incoming hidden state requires grad
    through the LoRA adapters, so `addmm` saves `weight.t()`. Measured on the production 4-GPU
    ZeRO-3 Olmo-3.1-32B + LoRA r32 topology, that is 703 saved tensors holding 59.0 GiB of
    gathered base weights per rank. Autograd's own handle keeps those storages alive, so
    DeepSpeed's per-module release reclaims nothing and the whole gathered model stays resident
    for the forward. Replacing them with a handle that re-resolves the parameter at unpack time
    is what removes that term; `pre_sub_module_backward_function` re-gathers each module before
    its backward, and the frozen weights are never written during extraction, so the resolved
    storage carries the same values the forward read.

    The anchor is the gathered storage pointer, not the `Parameter` object identity: autograd
    hands the pack hook a detached transposed view, so neither `isinstance(..., Parameter)` nor
    an object-identity set sees the 448 linear-weight saves (they match only the 257 elementwise
    norm-weight saves, 2.6 MB of the 59.0 GiB). ZeRO-3 swaps a parameter's storage on every
    gather and release, so the pointer index is revalidated on every hit and rebuilt on a miss.

    Recognition screens on the tensor's LOGICAL size, not on its backing storage's size. A
    coalesced all-gather bucket makes the backing storage larger than any single parameter it
    holds, so a storage-size screen would drop every parameter in the bucket back onto the ordinary
    saved-tensor path and quietly invalidate the activation-graph calibration. Screening logically
    keeps those saves inside the index, where the shared-storage check below fails them loudly.

    Once a saved tensor resolves to a gathered parameter, refusing it is never silent. Returning
    `None` there would leave a 59 GiB population of gathered weights in the resident graph while
    the calibration assumes it is exempt, so every attribution failure raises instead.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        self._candidates = [
            parameter
            for parameter in model.parameters(recurse=True)
            if not parameter.requires_grad and hasattr(parameter, "ds_id")
        ]
        self._gathered_logical_sizes = frozenset(
            _zero_three_gathered_storage_bytes(parameter) for parameter in self._candidates
        )
        self._parameters_by_storage_pointer: dict[int, torch.nn.Parameter] = {}
        self.rebuild_count = 0

    @property
    def has_candidates(self) -> bool:
        return bool(self._candidates)

    @property
    def candidate_count(self) -> int:
        return len(self._candidates)

    def match(self, tensor: torch.Tensor) -> torch.nn.Parameter | None:
        logical_bytes = tensor.numel() * tensor.element_size()
        if logical_bytes not in self._gathered_logical_sizes:
            return None
        storage_pointer = tensor.untyped_storage().data_ptr()
        candidate = self._parameters_by_storage_pointer.get(storage_pointer)
        if candidate is None or candidate.data.untyped_storage().data_ptr() != storage_pointer:
            self._rebuild()
            candidate = self._parameters_by_storage_pointer.get(storage_pointer)
        if candidate is None:
            # An ordinary activation whose logical size happens to equal a gathered parameter's, in
            # a storage no gathered parameter owns. Nothing to attribute, and nothing at risk.
            return None
        if candidate.dtype != tensor.dtype or candidate.device != tensor.device:
            raise RuntimeError(
                "A saved tensor sharing a gathered ZeRO-3 parameter's storage disagrees with it: "
                f"ds_id={getattr(candidate, 'ds_id', None)}, tensor={tensor.dtype}/{tensor.device}, "
                f"parameter={candidate.dtype}/{candidate.device}"
            )
        if candidate.numel() * candidate.element_size() != logical_bytes:
            raise RuntimeError(
                "A saved tensor sharing a gathered ZeRO-3 parameter's storage has a different logical size: "
                f"ds_id={getattr(candidate, 'ds_id', None)}, tensor_bytes={logical_bytes}, "
                f"parameter_bytes={candidate.numel() * candidate.element_size()}"
            )
        if getattr(candidate, "ds_status", None) is not ZeroParamStatus.AVAILABLE:
            raise RuntimeError(
                "A saved tensor aliases a gathered ZeRO-3 parameter that is not AVAILABLE, so it cannot be "
                f"attributed: ds_id={getattr(candidate, 'ds_id', None)}, "
                f"status={getattr(candidate, 'ds_status', None)}"
            )
        return candidate

    def _rebuild(self) -> None:
        self.rebuild_count += 1
        parameters_by_storage_pointer: dict[int, torch.nn.Parameter] = {}
        for parameter in self._candidates:
            data = parameter.data
            if data.numel() == 0:
                continue
            storage_pointer = data.untyped_storage().data_ptr()
            colliding = parameters_by_storage_pointer.get(storage_pointer)
            if colliding is not None:
                # A coalesced all-gather bucket would make the storage pointer ambiguous and the
                # resolved view could then belong to a different weight. Measured on the
                # production topology: every gathered storage backs exactly one parameter.
                raise RuntimeError(
                    "Two gathered ZeRO-3 parameters share one storage, so a saved tensor cannot be "
                    f"attributed: ds_id={getattr(parameter, 'ds_id', None)} and "
                    f"ds_id={getattr(colliding, 'ds_id', None)}"
                )
            parameters_by_storage_pointer[storage_pointer] = parameter
        self._parameters_by_storage_pointer = parameters_by_storage_pointer


class _PinnedSavedTensorPool:
    def __init__(self, *, max_pinned_staging_bytes: int = _DEFAULT_MAX_PINNED_STAGING_BYTES) -> None:
        if max_pinned_staging_bytes < 8:
            raise ValueError(
                f"max_pinned_staging_bytes must accommodate one eight-byte value, got {max_pinned_staging_bytes}"
            )
        self._max_pinned_staging_bytes = max_pinned_staging_bytes
        self._staging_buffer: torch.Tensor | None = None
        self._d2h_streams: dict[torch.device, torch.cuda.Stream] = {}
        self._h2d_streams: dict[torch.device, torch.cuda.Stream] = {}
        self._active = False
        self._leased_bytes = 0
        self._peak_leased_bytes = 0
        self._transfer_count = 0
        self._transferred_bytes = 0
        self._staging_transfer_wall_seconds = 0.0
        self._backpressure_wait_seconds = 0.0

    def telemetry(self) -> PinnedStagingTelemetry:
        reserved_bytes = self._reserved_bytes
        return PinnedStagingTelemetry(
            cap_bytes=self._max_pinned_staging_bytes,
            leased_bytes=self._leased_bytes,
            available_bytes=reserved_bytes - self._leased_bytes,
            reserved_bytes=reserved_bytes,
            peak_leased_bytes=self._peak_leased_bytes,
            transfer_count=self._transfer_count,
            transferred_bytes=self._transferred_bytes,
            staging_transfer_wall_seconds=self._staging_transfer_wall_seconds,
            backpressure_wait_seconds=self._backpressure_wait_seconds,
            peak_pageable_saved_tensor_bytes=0,
            peak_explicit_activation_stash_bytes=0,
            peak_output_gradient_stash_bytes=0,
        )

    @property
    def _reserved_bytes(self) -> int:
        if self._staging_buffer is None:
            return 0
        return self._staging_buffer.untyped_storage().nbytes()

    @contextmanager
    def saved_tensor_context(
        self,
        device: torch.device,
        *,
        offload_activations: bool,
        spill_target_bytes: int | None,
        zero_three_parameters: _ZeroThreeParameterIndex,
    ) -> Iterator[_SavedTensorOffloadMetrics]:
        # Install hooks for resident and offloaded micro-batches so gathered ZeRO-3 weights always use handles.
        # When offloading, spill in forward order until the target is met; backward consumes in reverse,
        # keeping spilled tensors off the GPU as long as possible. `None` spills every saved tensor.
        metrics = _SavedTensorOffloadMetrics()
        if device.type not in ("cpu", "cuda"):
            raise ValueError(f"Saved-tensor hooks require a CPU or CUDA device, got {device}")
        if spill_target_bytes is not None:
            if spill_target_bytes < 0:
                raise ValueError(f"spill_target_bytes must be non-negative, got {spill_target_bytes}")
            if offload_activations is not (spill_target_bytes > 0):
                raise ValueError(
                    "Saved-tensor offload flag disagrees with the spill target: "
                    f"offload_activations={offload_activations}, spill_target_bytes={spill_target_bytes}"
                )
        elif not offload_activations:
            raise ValueError("A resident micro-batch requires a zero spill target, not an unbounded one")
        if offload_activations and device.type == "cpu":
            with torch.autograd.graph.save_on_cpu(pin_memory=False):
                yield metrics
            return
        if offload_activations:
            if self._active:
                raise RuntimeError("Saved-tensor offload pool does not support nested contexts")
            self._ensure_streams(device)
            self._active = True

        def _keep_resident(tensor: torch.Tensor) -> _ResidentSavedTensor:
            if tensor.device.type == "cuda":
                metrics.resident_saved_tensor_bytes += tensor.numel() * tensor.element_size()
            detached = tensor.detach()
            return _ResidentSavedTensor(tensor=detached, saved_version=detached._version)

        def pack_hook(
            tensor: torch.Tensor,
        ) -> _ResidentSavedTensor | _OffloadedSavedTensor | _PackedZeroThreeParameter:
            parameter = zero_three_parameters.match(tensor)
            if parameter is not None:
                metrics.zero_three_parameter_handle_count += 1
                metrics.zero_three_parameter_handle_bytes += tensor.numel() * tensor.element_size()
                # Shape alone is not enough: `F.linear` saves `weight.t()`, so a handle that
                # restored the parameter's own layout would silently transpose the weight in the
                # backward. Record the exact view geometry and reapply it verbatim.
                return _PackedZeroThreeParameter(
                    parameter=parameter,
                    shape=tuple(tensor.shape),
                    stride=tensor.stride(),
                    storage_offset=tensor.storage_offset(),
                    parameter_shape=tuple(parameter.shape),
                    dtype=tensor.dtype,
                    device=tensor.device,
                )
            # `saved_tensors_hooks` forbids retaining the hook input, so every path returns a
            # tensor the hook owns rather than the argument itself.
            if not offload_activations or tensor.device.type == "cpu":
                return _keep_resident(tensor)
            if tensor.device != device:
                raise RuntimeError(f"Saved tensor lives on {tensor.device}, expected {device}")
            if spill_target_bytes is not None and metrics.pageable_saved_tensor_bytes >= spill_target_bytes:
                # The excess is already off the device. Everything packed from here on is inside the
                # resident budget, and spilling it would only buy host round trips.
                return _keep_resident(tensor)
            # Efficient SDPA pads attention-bias storage so its outer strides meet
            # the CUDA backward kernel's alignment contract. A contiguous restore
            # loses that pitch and fails on ragged H200 batches, so retain layout
            # metadata while compacting only true broadcast dimensions.
            original_shape = tuple(tensor.shape)
            original_stride = tensor.stride()
            compact_tensor = _compact_broadcast_dimensions(tensor)
            cpu_tensor, transfer_seconds = self.copy_detached_to_cpu(compact_tensor)
            metrics.transfer_seconds += transfer_seconds
            metrics.pageable_saved_tensor_bytes += cpu_tensor.numel() * cpu_tensor.element_size()
            return _OffloadedSavedTensor(
                cpu_tensor=cpu_tensor,
                device=device,
                original_shape=original_shape,
                original_stride=original_stride,
            )

        def unpack_hook(
            packed: _ResidentSavedTensor | _OffloadedSavedTensor | _PackedZeroThreeParameter,
        ) -> torch.Tensor:
            if isinstance(packed, _PackedZeroThreeParameter):
                return _resolve_packed_zero_three_parameter(packed)
            if isinstance(packed, _ResidentSavedTensor):
                if packed.tensor._version != packed.saved_version:
                    raise RuntimeError(
                        "A device-resident saved tensor was mutated in place between the diagnostic forward and "
                        f"its backward: version={packed.tensor._version}, expected={packed.saved_version}. "
                        "Unhooked autograd would have aborted this backward, so its gradient is not trustworthy."
                    )
                return packed.tensor
            restored_compact, transfer_seconds = self.copy_to_device(
                packed.cpu_tensor,
                packed.device,
                destination_stride=packed.original_stride,
            )
            metrics.transfer_seconds += transfer_seconds
            return restored_compact.as_strided(packed.original_shape, packed.original_stride)

        body_error: BaseException | None = None
        cleanup_error: BaseException | None = None
        try:
            with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
                try:
                    yield metrics
                except BaseException as error:
                    body_error = error
        finally:
            if offload_activations:
                try:
                    self._synchronize_streams(device)
                except BaseException as error:
                    cleanup_error = error
                if self._leased_bytes != 0:
                    lease_error = RuntimeError(
                        f"Pinned staging lease survived offload context cleanup: {self._leased_bytes} bytes"
                    )
                    if cleanup_error is None:
                        cleanup_error = lease_error
                    else:
                        cleanup_error.add_note(str(lease_error))
                self._active = False
        if body_error is not None:
            if cleanup_error is not None:
                body_error.add_note(f"Saved-tensor offload cleanup also failed: {cleanup_error!r}")
            raise body_error
        if cleanup_error is not None:
            raise cleanup_error
        if zero_three_parameters.has_candidates and metrics.zero_three_parameter_handle_count == 0:
            # The activation-graph calibration in `constants.py` assumes the gathered base weights
            # are not part of the resident graph. Silently losing the exemption would put the
            # decision threshold thousands of tokens above the real ceiling and OOM the rank group,
            # so a forward that packed no gathered parameter fails here instead.
            raise RuntimeError(
                "Saved-tensor hooks packed no gathered ZeRO-3 base parameter, so the activation-graph "
                f"calibration no longer holds (candidate rebuilds={zero_three_parameters.rebuild_count})"
            )

    def copy_detached_to_cpu(self, tensor: torch.Tensor) -> tuple[torch.Tensor, float]:
        detached = tensor.detach()
        if detached.device.type == "cpu":
            return detached, 0.0
        if detached.device.type != "cuda":
            raise ValueError(f"Pinned staging supports CUDA-to-CPU copies, got {detached.device}")
        self._ensure_streams(detached.device)
        pageable = torch.empty(detached.shape, device="cpu", dtype=detached.dtype)
        max_chunk_numel = self._max_chunk_numel(detached.dtype)
        transfer_start = time.perf_counter()
        for source_chunk, destination_chunk in _paired_tensor_chunks(detached, pageable, max_chunk_numel):
            with self._lease_staging(dtype=detached.dtype, numel=source_chunk.numel()) as staging:
                staging_shaped = staging.view(source_chunk.shape)
                source_stream = torch.cuda.current_stream(detached.device)
                d2h_stream = self._d2h_streams[detached.device]
                transfer_end = torch.cuda.Event()
                with torch.cuda.stream(d2h_stream):
                    d2h_stream.wait_stream(source_stream)
                    staging_shaped.copy_(source_chunk, non_blocking=True)
                    transfer_end.record(d2h_stream)
                    source_chunk.record_stream(d2h_stream)
                wait_start = time.perf_counter()
                transfer_end.synchronize()
                self._backpressure_wait_seconds += time.perf_counter() - wait_start
                destination_chunk.copy_(staging_shaped)
                self._record_transfer(source_chunk.numel() * source_chunk.element_size())
        transfer_seconds = time.perf_counter() - transfer_start
        self._staging_transfer_wall_seconds += transfer_seconds
        return pageable, transfer_seconds

    def copy_to_device(
        self,
        tensor: torch.Tensor,
        device: torch.device,
        *,
        destination_stride: tuple[int, ...],
    ) -> tuple[torch.Tensor, float]:
        if tensor.device.type != "cpu":
            raise ValueError(f"Pinned staging requires a CPU source tensor, got {tensor.device}")
        if device.type != "cuda":
            raise ValueError(f"Pinned staging supports CPU-to-CUDA copies, got {device}")
        if len(destination_stride) != tensor.ndim:
            raise ValueError(
                f"Destination stride rank must match source rank: {destination_stride} vs shape={tuple(tensor.shape)}"
            )
        self._ensure_streams(device)
        restored = torch.empty_strided(
            tensor.shape,
            destination_stride,
            device=device,
            dtype=tensor.dtype,
        )
        max_chunk_numel = self._max_chunk_numel(tensor.dtype)
        transfer_start = time.perf_counter()
        for source_chunk, destination_chunk in _paired_tensor_chunks(tensor, restored, max_chunk_numel):
            with self._lease_staging(dtype=tensor.dtype, numel=source_chunk.numel()) as staging:
                staging_shaped = staging.view(source_chunk.shape)
                staging_shaped.copy_(source_chunk)
                current_stream = torch.cuda.current_stream(device)
                h2d_stream = self._h2d_streams[device]
                transfer_end = torch.cuda.Event()
                with torch.cuda.stream(h2d_stream):
                    h2d_stream.wait_stream(current_stream)
                    destination_chunk.copy_(staging_shaped, non_blocking=True)
                    transfer_end.record(h2d_stream)
                    destination_chunk.record_stream(h2d_stream)
                wait_start = time.perf_counter()
                transfer_end.synchronize()
                self._backpressure_wait_seconds += time.perf_counter() - wait_start
                self._record_transfer(source_chunk.numel() * source_chunk.element_size())
        transfer_seconds = time.perf_counter() - transfer_start
        self._staging_transfer_wall_seconds += transfer_seconds
        return restored, transfer_seconds

    def copy_bf16_to_device_as_fp32(self, tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
        if tensor.device.type != "cpu":
            raise ValueError(f"Bf16 row staging requires a CPU source tensor, got {tensor.device}")
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f"Bf16 row staging requires bfloat16 values, got {tensor.dtype}")
        if device.type == "cpu":
            return tensor.float()
        staged_bf16, _transfer_seconds = self.copy_to_device(
            tensor,
            device,
            destination_stride=tensor.stride(),
        )
        staged_fp32 = staged_bf16.float()
        del staged_bf16
        return staged_fp32

    @contextmanager
    def _lease_staging(self, *, dtype: torch.dtype, numel: int) -> Iterator[torch.Tensor]:
        if self._leased_bytes != 0:
            raise RuntimeError("Pinned staging buffer was leased recursively")
        required_bytes = numel * torch.empty((), dtype=dtype).element_size()
        if required_bytes > self._max_pinned_staging_bytes:
            raise RuntimeError(
                f"Pinned staging chunk requires {required_bytes} bytes, cap is {self._max_pinned_staging_bytes}"
            )
        buffer = self._ensure_staging_buffer()
        reserved_bytes = buffer.untyped_storage().nbytes()
        if reserved_bytes > self._max_pinned_staging_bytes:
            raise RuntimeError(
                f"Pinned staging buffer reserved {reserved_bytes} bytes above cap {self._max_pinned_staging_bytes}"
            )
        self._leased_bytes = reserved_bytes
        self._peak_leased_bytes = max(self._peak_leased_bytes, self._leased_bytes)
        try:
            yield buffer[:required_bytes].view(dtype)
        finally:
            self._leased_bytes = 0

    def _ensure_staging_buffer(self) -> torch.Tensor:
        if self._staging_buffer is None:
            self._staging_buffer = torch.empty(
                self._max_pinned_staging_bytes,
                device="cpu",
                dtype=torch.uint8,
                pin_memory=True,
            )
        return self._staging_buffer

    def _max_chunk_numel(self, dtype: torch.dtype) -> int:
        element_size = torch.empty((), dtype=dtype).element_size()
        max_chunk_numel = self._max_pinned_staging_bytes // element_size
        if max_chunk_numel <= 0:
            raise RuntimeError(f"Pinned staging cap {self._max_pinned_staging_bytes} cannot hold one {dtype} value")
        return max_chunk_numel

    def _ensure_streams(self, device: torch.device) -> None:
        if (device in self._d2h_streams) != (device in self._h2d_streams):
            raise RuntimeError(f"Saved-tensor offload stream state is inconsistent for {device}")
        if device not in self._d2h_streams:
            self._d2h_streams[device] = torch.cuda.Stream(device=device)
            self._h2d_streams[device] = torch.cuda.Stream(device=device)

    def _synchronize_streams(self, device: torch.device) -> None:
        self._d2h_streams[device].synchronize()
        self._h2d_streams[device].synchronize()

    def _record_transfer(self, byte_count: int) -> None:
        self._transfer_count += 1
        self._transferred_bytes += byte_count


def _paired_tensor_chunks(
    source: torch.Tensor,
    destination: torch.Tensor,
    max_chunk_numel: int,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    if source.shape != destination.shape:
        raise ValueError(f"Staging source/destination shapes differ: {source.shape} != {destination.shape}")
    if source.numel() <= max_chunk_numel:
        yield source, destination
        return
    splittable_dimensions = [dimension for dimension, size in enumerate(source.shape) if size > 1]
    if not splittable_dimensions:
        raise RuntimeError(f"Cannot split {source.numel()} values below pinned staging chunk limit {max_chunk_numel}")
    dimension = max(splittable_dimensions, key=lambda item: source.shape[item])
    first_size = source.shape[dimension] // 2
    second_size = source.shape[dimension] - first_size
    for start, size in ((0, first_size), (first_size, second_size)):
        yield from _paired_tensor_chunks(
            source.narrow(dimension, start, size),
            destination.narrow(dimension, start, size),
            max_chunk_numel,
        )


def _compact_broadcast_dimensions(tensor: torch.Tensor) -> torch.Tensor:
    compact = tensor.detach()
    for dimension, (size, stride) in enumerate(zip(tensor.shape, tensor.stride(), strict=True)):
        if size > 1 and stride == 0:
            compact = compact.narrow(dimension, 0, 1)
    return compact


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


class LoraPerSampleGradientCollector:
    def __init__(
        self,
        model: torch.nn.Module,
        schema: ParameterSchema,
        max_tokens_per_micro_batch: int,
        *,
        temperature: float,
        activation_offload: bool = True,
        automatic_activation_offload: bool = False,
        headroom_bytes: int | None = None,
        max_pinned_staging_bytes: int = _DEFAULT_MAX_PINNED_STAGING_BYTES,
        max_rows_per_micro_batch: int | None = None,
        micro_batch_observer: Callable[[MicroBatchEvent], None] | None = None,
    ) -> None:
        if max_tokens_per_micro_batch <= 0:
            raise ValueError(f"max_tokens_per_micro_batch must be positive, got {max_tokens_per_micro_batch}")
        if max_rows_per_micro_batch is not None and (
            type(max_rows_per_micro_batch) is not int or max_rows_per_micro_batch <= 0
        ):
            raise ValueError(
                f"max_rows_per_micro_batch must be a positive integer when provided, got {max_rows_per_micro_batch!r}"
            )
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"temperature must be finite and positive, got {temperature}")
        if headroom_bytes is not None and (type(headroom_bytes) is not int or headroom_bytes <= 0):
            raise ValueError(f"headroom_bytes must be a positive integer when provided, got {headroom_bytes!r}")
        if automatic_activation_offload and headroom_bytes is None:
            raise ValueError("automatic_activation_offload requires explicit positive headroom_bytes")
        cuda_allocator_backend: Literal["native"] | None = None
        if automatic_activation_offload:
            observed_backend = torch.cuda.memory.get_allocator_backend()
            if observed_backend != "native":
                raise RuntimeError(
                    "automatic_activation_offload requires PyTorch's native CUDA allocator backend, "
                    f"got {observed_backend!r}"
                )
            cuda_allocator_backend = "native"
        self._model = model
        self._schema = schema
        self._max_tokens_per_micro_batch = max_tokens_per_micro_batch
        self._max_rows_per_micro_batch = max_rows_per_micro_batch
        self._temperature = temperature
        self._activation_offload = activation_offload
        self._automatic_activation_offload = automatic_activation_offload
        self._activation_offload_headroom_bytes = headroom_bytes
        self._cuda_allocator_backend = cuda_allocator_backend
        self._micro_batch_observer = micro_batch_observer
        self._saved_tensor_pool = _PinnedSavedTensorPool(
            max_pinned_staging_bytes=max_pinned_staging_bytes,
        )
        self._peak_pageable_saved_tensor_bytes = 0
        self._peak_explicit_activation_stash_bytes = 0
        self._peak_output_gradient_stash_bytes = 0
        self._zero_three_handle_coverage: _ZeroThreeHandleCoverage | None = None
        self._parameter_infos = _trainable_parameter_infos_in_schema_order(model=model, schema=schema)
        self._specs = _build_lora_module_specs(model=model, parameter_infos=self._parameter_infos)
        self._latest_parameter_snapshot: LoraParameterSnapshot | None = None
        self._parameter_snapshot_capture_count = 0
        _validate_parameter_schema(schema=schema, parameter_infos=self._parameter_infos)
        _validate_model_dropout(model=model)
        _validate_model_parameter_dtypes(model)

    def snapshot_trainable_parameters(self) -> LoraParameterSnapshot:
        self._parameter_snapshot_capture_count += 1
        snapshot = _snapshot_parameter_infos(
            self._parameter_infos,
            self._schema,
            capture_id=self._parameter_snapshot_capture_count,
        )
        self._latest_parameter_snapshot = snapshot
        return snapshot

    def latest_parameter_snapshot(self) -> LoraParameterSnapshot:
        if self._latest_parameter_snapshot is None:
            raise RuntimeError("No extraction parameter snapshot has been captured")
        return self._latest_parameter_snapshot

    def has_latest_parameter_snapshot(self) -> bool:
        return self._latest_parameter_snapshot is not None

    def release_latest_parameter_snapshot(self, expected_snapshot: LoraParameterSnapshot | None) -> None:
        if expected_snapshot is not None and self._latest_parameter_snapshot is not expected_snapshot:
            raise RuntimeError("Refusing to release a LoRA parameter snapshot that is not the latest capture")
        self._latest_parameter_snapshot = None

    def plan_micro_batches(self, batch: SequenceBatch) -> list[MicroBatchPlan]:
        return _build_micro_batch_plans(
            batch=batch, max_tokens=self._max_tokens_per_micro_batch, max_rows=self._max_rows_per_micro_batch
        )

    def memory_telemetry(self) -> PinnedStagingTelemetry:
        return self._saved_tensor_pool.telemetry().model_copy(
            update={
                "peak_pageable_saved_tensor_bytes": self._peak_pageable_saved_tensor_bytes,
                "peak_explicit_activation_stash_bytes": self._peak_explicit_activation_stash_bytes,
                "peak_output_gradient_stash_bytes": self._peak_output_gradient_stash_bytes,
            }
        )

    def copy_bf16_row_to_device_as_fp32(self, row: torch.Tensor, device: torch.device) -> torch.Tensor:
        return self._saved_tensor_pool.copy_bf16_to_device_as_fp32(row, device)

    def reset_memory_phase_peaks(self) -> None:
        self._peak_pageable_saved_tensor_bytes = 0
        self._peak_explicit_activation_stash_bytes = 0
        self._peak_output_gradient_stash_bytes = 0

    def _record_memory_peaks(
        self,
        *,
        pageable_saved_tensor_bytes: int,
        explicit_activation_stash_bytes: int,
        output_gradient_stash_bytes: int,
    ) -> None:
        self._peak_pageable_saved_tensor_bytes = max(
            self._peak_pageable_saved_tensor_bytes,
            pageable_saved_tensor_bytes,
        )
        self._peak_explicit_activation_stash_bytes = max(
            self._peak_explicit_activation_stash_bytes,
            explicit_activation_stash_bytes,
        )
        self._peak_output_gradient_stash_bytes = max(
            self._peak_output_gradient_stash_bytes,
            output_gradient_stash_bytes,
        )

    def activation_offload_token_threshold(self) -> int | None:
        if not self._activation_offload or not self._automatic_activation_offload:
            return None
        device = self._parameter_infos[0].parameter.device
        if device.type != "cuda":
            return None
        _synchronize_if_cuda(device)
        availability = _cuda_allocator_availability(device)
        _backend, headroom_bytes = self._automatic_residency_contract()
        resident_budget_bytes = activation_offload_resident_budget_bytes(
            effective_available_bytes=availability.effective_available_bytes,
            headroom_bytes=headroom_bytes,
        )
        return activation_offload_token_threshold(resident_budget_bytes)

    def _require_zero_three_handle_coverage(
        self,
        *,
        zero_three_parameters: _ZeroThreeParameterIndex,
        metrics: _SavedTensorOffloadMetrics,
        micro_batch_index: int,
    ) -> None:
        """Fail the extraction unless the gathered-weight exemption covered exactly what it should.

        The activation-graph calibration assumes every gathered base weight left the graph. A
        partial miss keeps the missed weights resident while the estimate still exempts them, so the
        spill target comes out too small and the rank group OOMs. A nonzero handle count cannot see
        that, so this pins the coverage two ways: against the measured production figures whenever
        the candidate population is the production one, and against the first micro-batch's own
        coverage otherwise, since every micro-batch runs the same modules over the same weights.
        """
        if not zero_three_parameters.has_candidates:
            return
        observed = _ZeroThreeHandleCoverage(
            handle_count=metrics.zero_three_parameter_handle_count,
            handle_bytes=metrics.zero_three_parameter_handle_bytes,
        )
        if zero_three_parameters.candidate_count == PRODUCTION_ZERO_THREE_CANDIDATE_PARAMETERS:
            production = _ZeroThreeHandleCoverage(
                handle_count=PRODUCTION_ZERO_THREE_HANDLE_COUNT,
                handle_bytes=PRODUCTION_ZERO_THREE_HANDLE_BYTES,
            )
            if observed != production:
                raise RuntimeError(
                    "Gathered ZeRO-3 handle coverage disagrees with the calibrated production contract on "
                    f"micro-batch {micro_batch_index}: observed count={observed.handle_count} "
                    f"bytes={observed.handle_bytes}, expected count={production.handle_count} "
                    f"bytes={production.handle_bytes}"
                )
        if self._zero_three_handle_coverage is None:
            self._zero_three_handle_coverage = observed
            return
        if observed != self._zero_three_handle_coverage:
            raise RuntimeError(
                "Gathered ZeRO-3 handle coverage changed between micro-batches, so the activation-graph "
                f"calibration no longer holds: micro-batch {micro_batch_index} observed "
                f"count={observed.handle_count} bytes={observed.handle_bytes}, established "
                f"count={self._zero_three_handle_coverage.handle_count} "
                f"bytes={self._zero_three_handle_coverage.handle_bytes}"
            )

    def _automatic_residency_contract(self) -> tuple[Literal["native"], int]:
        if self._cuda_allocator_backend != "native" or self._activation_offload_headroom_bytes is None:
            raise RuntimeError("Automatic activation-offload residency contract is not configured")
        return self._cuda_allocator_backend, self._activation_offload_headroom_bytes

    def _activation_offload_decision(
        self,
        *,
        plan: MicroBatchPlan,
        device: torch.device,
    ) -> ActivationOffloadDecision:
        estimated_graph_bytes = estimated_activation_graph_bytes(plan.rectangular_token_count)
        if not self._activation_offload:
            return ActivationOffloadDecision(
                activation_offload=False,
                spill_target_bytes=0,
                token_threshold=None,
                cuda_allocator_backend=None,
                activation_offload_headroom_bytes=None,
                cuda_free_bytes=None,
                cuda_allocator_reserved_bytes=None,
                cuda_allocator_active_bytes=None,
                cuda_allocator_reusable_bytes=None,
                cuda_effective_available_bytes=None,
                cuda_resident_budget_bytes=None,
                cuda_allocator_active_bytes_peak_since_reset=None,
                estimated_graph_bytes=estimated_graph_bytes,
            )
        if not self._automatic_activation_offload:
            return ActivationOffloadDecision(
                activation_offload=True,
                spill_target_bytes=None,
                token_threshold=None,
                cuda_allocator_backend=None,
                activation_offload_headroom_bytes=None,
                cuda_free_bytes=None,
                cuda_allocator_reserved_bytes=None,
                cuda_allocator_active_bytes=None,
                cuda_allocator_reusable_bytes=None,
                cuda_effective_available_bytes=None,
                cuda_resident_budget_bytes=None,
                cuda_allocator_active_bytes_peak_since_reset=None,
                estimated_graph_bytes=estimated_graph_bytes,
            )
        cuda_allocator_backend, headroom_bytes = self._automatic_residency_contract()
        if device.type != "cuda":
            return ActivationOffloadDecision(
                activation_offload=True,
                spill_target_bytes=None,
                token_threshold=None,
                cuda_allocator_backend=cuda_allocator_backend,
                activation_offload_headroom_bytes=headroom_bytes,
                cuda_free_bytes=None,
                cuda_allocator_reserved_bytes=None,
                cuda_allocator_active_bytes=None,
                cuda_allocator_reusable_bytes=None,
                cuda_effective_available_bytes=None,
                cuda_resident_budget_bytes=None,
                cuda_allocator_active_bytes_peak_since_reset=None,
                estimated_graph_bytes=estimated_graph_bytes,
            )
        _synchronize_if_cuda(device)
        availability = _cuda_allocator_availability(device)
        resident_budget_bytes = activation_offload_resident_budget_bytes(
            effective_available_bytes=availability.effective_available_bytes,
            headroom_bytes=headroom_bytes,
        )
        token_threshold = activation_offload_token_threshold(resident_budget_bytes)
        spill_target_bytes = activation_spill_target_bytes(
            estimated_graph_bytes=estimated_graph_bytes,
            resident_budget_bytes=resident_budget_bytes,
        )
        return ActivationOffloadDecision(
            activation_offload=plan.rectangular_token_count > token_threshold,
            spill_target_bytes=spill_target_bytes,
            token_threshold=token_threshold,
            cuda_allocator_backend=cuda_allocator_backend,
            activation_offload_headroom_bytes=headroom_bytes,
            cuda_free_bytes=availability.driver_free_bytes,
            cuda_allocator_reserved_bytes=availability.allocator_reserved_bytes,
            cuda_allocator_active_bytes=availability.allocator_active_bytes,
            cuda_allocator_reusable_bytes=availability.allocator_reusable_bytes,
            cuda_effective_available_bytes=availability.effective_available_bytes,
            cuda_resident_budget_bytes=resident_budget_bytes,
            cuda_allocator_active_bytes_peak_since_reset=(availability.allocator_active_bytes_peak_since_reset),
            estimated_graph_bytes=estimated_graph_bytes,
        )

    def extract(
        self,
        batch: SequenceBatch,
        objective: ObjectiveSpec,
        sink: StepArchive | None,
        population: str,
        reference_directions: dict[str, torch.Tensor] | None = None,
        weights: dict[str, torch.Tensor] | None = None,
        retain_flat_grads: bool = False,
        retain_per_token_trainer_logprobs: bool = False,
        manifest_row_builder: Callable[[int, str, int], ShardManifestRow] | None = None,
        sampler_logprobs: list[torch.Tensor] | None = None,
        readout_gradient_kind: ActiveReadoutGradientKind = READOUT_GRADIENT_KIND,
    ) -> ExtractionResult:
        parameter_snapshot = self.snapshot_trainable_parameters()
        try:
            return self._extract_with_parameter_snapshot(
                batch=batch,
                objective=objective,
                sink=sink,
                population=population,
                reference_directions=reference_directions,
                weights=weights,
                retain_flat_grads=retain_flat_grads,
                retain_per_token_trainer_logprobs=retain_per_token_trainer_logprobs,
                sampler_logprobs=sampler_logprobs,
                readout_gradient_kind=readout_gradient_kind,
                manifest_row_builder=manifest_row_builder,
                parameter_snapshot=parameter_snapshot,
            )
        except BaseException:
            self.release_latest_parameter_snapshot(parameter_snapshot)
            raise

    def _extract_with_parameter_snapshot(
        self,
        *,
        batch: SequenceBatch,
        objective: ObjectiveSpec,
        sink: StepArchive | None,
        population: str,
        reference_directions: dict[str, torch.Tensor] | None,
        weights: dict[str, torch.Tensor] | None,
        retain_flat_grads: bool,
        retain_per_token_trainer_logprobs: bool,
        sampler_logprobs: list[torch.Tensor] | None,
        readout_gradient_kind: ActiveReadoutGradientKind,
        manifest_row_builder: Callable[[int, str, int], ShardManifestRow] | None,
        parameter_snapshot: LoraParameterSnapshot,
    ) -> ExtractionResult:
        _validate_extraction_arguments(
            batch=batch,
            objective=objective,
            sink=sink,
            population=population,
            reference_directions=reference_directions,
            weights=weights,
            manifest_row_builder=manifest_row_builder,
            total_numel=self._schema.total_numel,
        )
        if sampler_logprobs is not None:
            if (
                population not in (POPULATION_READOUT, POPULATION_EM_READOUT)
                or objective.gradient_kind != GRADIENT_KIND_SCORE_FUNCTION
            ):
                raise ValueError("sequence importance weighting requires a readout score-function extraction")
            if len(sampler_logprobs) != len(batch.input_ids):
                raise ValueError("sampler logprobs must align with the readout batch")
            for row_index, (logprobs, mask) in enumerate(zip(sampler_logprobs, batch.completion_masks, strict=True)):
                if logprobs.ndim != 1 or logprobs.shape != mask.shape:
                    raise ValueError(f"sampler logprobs row {row_index} must match its completion mask")
                if not torch.isfinite(logprobs[mask.to(device=logprobs.device, dtype=torch.bool)]).all():
                    raise ValueError(f"sampler logprobs row {row_index} contains nonfinite active values")
        device = self._parameter_infos[0].parameter.device
        references = _prepare_reference_directions(
            reference_directions=reference_directions,
            total_numel=self._schema.total_numel,
            device=device,
        )
        prepared_weights = _prepare_weights(weights=weights, row_count=len(batch.input_ids), device=device)
        q_values = {
            label: torch.empty(len(batch.input_ids), device=device, dtype=torch.float32) for label in references
        }
        weighted_sums = {
            label: torch.zeros(self._schema.total_numel, device=device, dtype=torch.float32)
            for label in prepared_weights
        }
        logprob_sums = torch.empty(len(batch.input_ids), device="cpu", dtype=torch.float32)
        importance_log_ratios = (
            torch.empty(len(batch.input_ids), device="cpu", dtype=torch.float64)
            if sampler_logprobs is not None
            else None
        )
        importance_ratios = torch.empty_like(importance_log_ratios) if importance_log_ratios is not None else None
        completion_token_counts = torch.empty(len(batch.input_ids), device="cpu", dtype=torch.int64)
        retained_flat_grads = (
            torch.empty(
                (len(batch.input_ids), self._schema.total_numel),
                device="cpu",
                dtype=torch.bfloat16,
            )
            if retain_flat_grads
            else None
        )
        per_token_trainer_logprobs_by_position: dict[int, torch.Tensor] | None = (
            {} if retain_per_token_trainer_logprobs else None
        )
        processed_positions: set[int] = set()
        plans = self.plan_micro_batches(batch)
        # ZeRO-3 gathers nonpersistent base parameters once per layer per forward/backward path.
        # Every rank must therefore execute the same number of diagnostic model passes even when
        # rank-local token geometry produces a different number of real micro-batches.
        uniform_micro_batch_count = _rank_uniform_micro_batch_count(len(plans), device)
        padding_plan = _padding_micro_batch_plan(batch, plans)
        random_state = _capture_random_state(device)
        try:
            manifest_rows_by_position: dict[int, ShardManifestRow] | None = None
            manifest_error: BaseException | None = None
            try:
                manifest_rows_by_position = _prepare_manifest_row_templates(
                    sink=sink,
                    manifest_row_builder=manifest_row_builder,
                    objective=objective,
                    population=population,
                    batch=batch,
                )
            except BaseException as error:
                manifest_error = error
            _prepare_extraction_sink(
                sink=sink,
                objective=objective,
                population=population,
                micro_batch_count=uniform_micro_batch_count,
                local_error=manifest_error,
            )
            if manifest_rows_by_position is None:
                raise RuntimeError("Successful extraction-sink preparation produced no manifest rows")
            checkpointing_states = _disable_gradient_checkpointing(self._model)
            zero_three_parameters = _ZeroThreeParameterIndex(self._model)
            try:
                with CapturedLoraForwards(
                    self._specs,
                    activation_offload=self._activation_offload,
                    saved_tensor_pool=self._saved_tensor_pool,
                ) as captured_forwards:
                    for micro_batch_index in range(uniform_micro_batch_count):
                        is_padding = micro_batch_index >= len(plans)
                        plan = padding_plan if is_padding else plans[micro_batch_index]
                        position_indices = list(plan.positions)
                        sequence_indices = [batch.sequence_indices[position] for position in position_indices]
                        micro_batch_completion_token_count = (
                            0
                            if is_padding
                            else sum(
                                int(batch.completion_masks[position].sum().item()) for position in position_indices
                            )
                        )
                        finite_context = f"input_positions={position_indices}, sequence_indices={sequence_indices}"
                        prepared = _prepare_micro_batch(
                            batch=batch,
                            objective=objective,
                            positions=plan.positions,
                            device=device,
                        )
                        if prepared.input_ids.numel() != plan.rectangular_token_count:
                            raise RuntimeError(
                                f"Prepared micro-batch geometry disagrees with its token plan ({finite_context}): "
                                f"prepared={prepared.input_ids.numel()}, planned={plan.rectangular_token_count}"
                            )
                        offload_decision_start = time.perf_counter()
                        offload_decision = self._activation_offload_decision(plan=plan, device=device)
                        offload_decision_seconds = time.perf_counter() - offload_decision_start
                        cuda_execution_tracker = _CudaAllocatorExecutionTracker.from_decision(
                            decision=offload_decision,
                            device=device,
                            enabled=self._micro_batch_observer is not None,
                        )
                        captured_forwards.begin_micro_batch(
                            activation_offload=offload_decision.offloads_auxiliary_stashes,
                            retain_activations=not is_padding,
                            is_padding=is_padding,
                            device=device,
                        )
                        if self._micro_batch_observer is not None:
                            pool_telemetry = self._saved_tensor_pool.telemetry()
                            cuda_execution_telemetry = cuda_execution_tracker.telemetry(phase="start")
                            self._micro_batch_observer(
                                MicroBatchEvent(
                                    phase="start",
                                    micro_batch_index=micro_batch_index,
                                    micro_batch_count=uniform_micro_batch_count,
                                    input_positions=position_indices,
                                    sequence_indices=sequence_indices,
                                    rectangular_token_count=plan.rectangular_token_count,
                                    completion_token_count=micro_batch_completion_token_count,
                                    is_padding=is_padding,
                                    activation_offload=offload_decision.activation_offload,
                                    activation_spill_target_bytes=offload_decision.spill_target_bytes,
                                    activation_offload_token_threshold=offload_decision.token_threshold,
                                    activation_offload_decision_seconds=offload_decision_seconds,
                                    cuda_allocator_backend=offload_decision.cuda_allocator_backend,
                                    activation_offload_headroom_bytes=(
                                        offload_decision.activation_offload_headroom_bytes
                                    ),
                                    cuda_free_bytes_at_start=offload_decision.cuda_free_bytes,
                                    cuda_allocator_reserved_bytes_at_start=(
                                        offload_decision.cuda_allocator_reserved_bytes
                                    ),
                                    cuda_allocator_active_bytes_at_start=offload_decision.cuda_allocator_active_bytes,
                                    cuda_allocator_reusable_bytes_at_start=(
                                        offload_decision.cuda_allocator_reusable_bytes
                                    ),
                                    cuda_effective_available_bytes_at_start=(
                                        offload_decision.cuda_effective_available_bytes
                                    ),
                                    cuda_resident_budget_bytes_at_start=(offload_decision.cuda_resident_budget_bytes),
                                    cuda_allocator_active_bytes_peak_since_reset_at_start=(
                                        cuda_execution_telemetry.cuda_allocator_active_bytes_peak_since_reset_at_start
                                    ),
                                    cuda_allocator_active_bytes_peak_since_reset_at_end=(
                                        cuda_execution_telemetry.cuda_allocator_active_bytes_peak_since_reset_at_end
                                    ),
                                    cuda_allocator_active_bytes_observed_max=(
                                        cuda_execution_telemetry.cuda_allocator_active_bytes_observed_max
                                    ),
                                    cuda_effective_available_bytes_observed_min=(
                                        cuda_execution_telemetry.cuda_effective_available_bytes_observed_min
                                    ),
                                    cuda_allocator_observation_count=(
                                        cuda_execution_telemetry.cuda_allocator_observation_count
                                    ),
                                    estimated_graph_bytes=offload_decision.estimated_graph_bytes,
                                    offload_seconds=0.0,
                                    offload_path_seconds=0.0,
                                    saved_tensor_resident_bytes=0,
                                    pinned_staging_cap_bytes=pool_telemetry.cap_bytes,
                                    pinned_staging_leased_bytes=pool_telemetry.leased_bytes,
                                    pinned_staging_available_bytes=pool_telemetry.available_bytes,
                                    pinned_staging_reserved_bytes=pool_telemetry.reserved_bytes,
                                    pinned_staging_peak_leased_bytes=pool_telemetry.peak_leased_bytes,
                                    pageable_saved_tensor_bytes=0,
                                    zero_three_parameter_handle_count=0,
                                    zero_three_parameter_handle_bytes=0,
                                    explicit_activation_stash_bytes=0,
                                    output_gradient_stash_bytes=0,
                                )
                            )
                        offloaded_forward_start = 0.0
                        if offload_decision.activation_offload:
                            _synchronize_if_cuda(device)
                            offloaded_forward_start = time.perf_counter()
                        saved_tensor_context = self._saved_tensor_pool.saved_tensor_context(
                            device,
                            offload_activations=offload_decision.activation_offload,
                            spill_target_bytes=offload_decision.spill_target_bytes,
                            zero_three_parameters=zero_three_parameters,
                        )
                        with saved_tensor_context as saved_tensor_metrics:
                            per_token_logps = _compute_completion_logps(
                                model=self._model,
                                prepared=prepared,
                                temperature=self._temperature,
                            )
                            _require_finite_tensor(
                                f"per-token log probabilities ({finite_context})",
                                per_token_logps,
                            )
                            scalar_objective = (
                                per_token_logps * prepared.coefficients * prepared.raw_completion_mask
                            ).sum()
                            _require_finite_tensor(
                                f"scalar extraction objective ({finite_context})",
                                scalar_objective,
                            )
                            cuda_execution_tracker.observe(device)
                            backward_edge = captured_forwards.prepare_backward_reconstruction(
                                parameter_infos=self._parameter_infos,
                                parameter_snapshot=parameter_snapshot,
                                device=device,
                                activation_offload=offload_decision.offloads_auxiliary_stashes,
                            )
                            (upstream_gradient,) = torch.autograd.grad(
                                scalar_objective,
                                backward_edge,
                                retain_graph=False,
                                create_graph=False,
                                allow_unused=False,
                            )
                            del upstream_gradient
                            hook_flat_gradients, reconstruction_transfer_seconds = (
                                captured_forwards.finish_backward_reconstruction()
                            )
                            cuda_execution_tracker.observe(device)
                        self._require_zero_three_handle_coverage(
                            zero_three_parameters=zero_three_parameters,
                            metrics=saved_tensor_metrics,
                            micro_batch_index=micro_batch_index,
                        )
                        activation_stash_bytes = captured_forwards.explicit_stash_bytes
                        if offload_decision.activation_offload:
                            _synchronize_if_cuda(device)
                            offload_path_seconds = time.perf_counter() - offloaded_forward_start
                            offload_seconds = (
                                saved_tensor_metrics.transfer_seconds
                                + captured_forwards.explicit_transfer_seconds
                                + reconstruction_transfer_seconds
                            )
                        else:
                            offload_seconds = 0.0
                            offload_path_seconds = 0.0
                        if is_padding:
                            if activation_stash_bytes != 0:
                                raise RuntimeError(
                                    f"Padding micro-batch stashed {activation_stash_bytes} activation bytes"
                                )
                            self._record_memory_peaks(
                                pageable_saved_tensor_bytes=saved_tensor_metrics.pageable_saved_tensor_bytes,
                                explicit_activation_stash_bytes=0,
                                output_gradient_stash_bytes=0,
                            )
                            captured_forwards.clear()
                            del (
                                backward_edge,
                                hook_flat_gradients,
                                scalar_objective,
                                per_token_logps,
                                prepared,
                            )
                            _complete_micro_batch_sink(
                                sink=sink,
                                objective=objective,
                                population=population,
                                micro_batch_index=micro_batch_index,
                                micro_batch_count=uniform_micro_batch_count,
                                is_padding=True,
                                local_error=None,
                            )
                            cuda_execution_tracker.observe(device)
                            if self._micro_batch_observer is not None:
                                pool_telemetry = self._saved_tensor_pool.telemetry()
                                cuda_execution_telemetry = cuda_execution_tracker.telemetry(phase="end")
                                self._micro_batch_observer(
                                    MicroBatchEvent(
                                        phase="end",
                                        micro_batch_index=micro_batch_index,
                                        micro_batch_count=uniform_micro_batch_count,
                                        input_positions=position_indices,
                                        sequence_indices=sequence_indices,
                                        rectangular_token_count=plan.rectangular_token_count,
                                        completion_token_count=0,
                                        is_padding=True,
                                        activation_offload=offload_decision.activation_offload,
                                        activation_spill_target_bytes=offload_decision.spill_target_bytes,
                                        activation_offload_token_threshold=offload_decision.token_threshold,
                                        activation_offload_decision_seconds=offload_decision_seconds,
                                        cuda_allocator_backend=offload_decision.cuda_allocator_backend,
                                        activation_offload_headroom_bytes=(
                                            offload_decision.activation_offload_headroom_bytes
                                        ),
                                        cuda_free_bytes_at_start=offload_decision.cuda_free_bytes,
                                        cuda_allocator_reserved_bytes_at_start=(
                                            offload_decision.cuda_allocator_reserved_bytes
                                        ),
                                        cuda_allocator_active_bytes_at_start=(
                                            offload_decision.cuda_allocator_active_bytes
                                        ),
                                        cuda_allocator_reusable_bytes_at_start=(
                                            offload_decision.cuda_allocator_reusable_bytes
                                        ),
                                        cuda_effective_available_bytes_at_start=(
                                            offload_decision.cuda_effective_available_bytes
                                        ),
                                        cuda_resident_budget_bytes_at_start=(
                                            offload_decision.cuda_resident_budget_bytes
                                        ),
                                        cuda_allocator_active_bytes_peak_since_reset_at_start=(
                                            cuda_execution_telemetry.cuda_allocator_active_bytes_peak_since_reset_at_start
                                        ),
                                        cuda_allocator_active_bytes_peak_since_reset_at_end=(
                                            cuda_execution_telemetry.cuda_allocator_active_bytes_peak_since_reset_at_end
                                        ),
                                        cuda_allocator_active_bytes_observed_max=(
                                            cuda_execution_telemetry.cuda_allocator_active_bytes_observed_max
                                        ),
                                        cuda_effective_available_bytes_observed_min=(
                                            cuda_execution_telemetry.cuda_effective_available_bytes_observed_min
                                        ),
                                        cuda_allocator_observation_count=(
                                            cuda_execution_telemetry.cuda_allocator_observation_count
                                        ),
                                        estimated_graph_bytes=offload_decision.estimated_graph_bytes,
                                        offload_seconds=offload_seconds,
                                        offload_path_seconds=offload_path_seconds,
                                        saved_tensor_resident_bytes=(saved_tensor_metrics.resident_saved_tensor_bytes),
                                        pinned_staging_cap_bytes=pool_telemetry.cap_bytes,
                                        pinned_staging_leased_bytes=pool_telemetry.leased_bytes,
                                        pinned_staging_available_bytes=pool_telemetry.available_bytes,
                                        pinned_staging_reserved_bytes=pool_telemetry.reserved_bytes,
                                        pinned_staging_peak_leased_bytes=pool_telemetry.peak_leased_bytes,
                                        pageable_saved_tensor_bytes=saved_tensor_metrics.pageable_saved_tensor_bytes,
                                        zero_three_parameter_handle_count=(
                                            saved_tensor_metrics.zero_three_parameter_handle_count
                                        ),
                                        zero_three_parameter_handle_bytes=(
                                            saved_tensor_metrics.zero_three_parameter_handle_bytes
                                        ),
                                        explicit_activation_stash_bytes=0,
                                        output_gradient_stash_bytes=0,
                                    )
                                )
                            continue
                        output_gradient_stash_bytes = 0
                        cuda_execution_tracker.observe(device)
                        self._record_memory_peaks(
                            pageable_saved_tensor_bytes=saved_tensor_metrics.pageable_saved_tensor_bytes,
                            explicit_activation_stash_bytes=activation_stash_bytes,
                            output_gradient_stash_bytes=output_gradient_stash_bytes,
                        )
                        detached_per_token_logps = per_token_logps.detach()
                        if hook_flat_gradients is None:
                            raise RuntimeError("Real micro-batch produced no reconstructed LoRA gradients")
                        flat_gradients = hook_flat_gradients
                        captured_forwards.clear()
                        del backward_edge, hook_flat_gradients, scalar_objective, per_token_logps
                        cuda_execution_tracker.observe(device)
                        _require_finite_tensor(
                            f"reconstructed flat gradients ({finite_context})",
                            flat_gradients,
                        )
                        q_value_updates = _compute_q_value_updates(
                            references=references,
                            flat_gradients=flat_gradients,
                        )
                        for label, values in q_value_updates.items():
                            _require_finite_tensor(
                                f"q_values[{label!r}] ({finite_context})",
                                values,
                            )
                        micro_batch_importance = None
                        if sampler_logprobs is not None:
                            micro_batch_importance = compute_sequence_importance_weights(
                                trainer_logprobs=[
                                    detached_per_token_logps[row, : batch.completion_masks[position].numel()]
                                    for row, position in enumerate(position_indices)
                                ],
                                sampler_logprobs=[sampler_logprobs[position] for position in position_indices],
                                completion_masks=[batch.completion_masks[position] for position in position_indices],
                            )
                            assert importance_log_ratios is not None and importance_ratios is not None
                            importance_log_ratios[position_indices] = micro_batch_importance.log_ratios
                            importance_ratios[position_indices] = micro_batch_importance.ratios
                        for label, label_weights in prepared_weights.items():
                            micro_batch_weights = label_weights[position_indices]
                            if micro_batch_importance is not None:
                                micro_batch_weights = apply_sequence_importance_weights(
                                    micro_batch_weights,
                                    micro_batch_importance.ratios,
                                    readout_gradient_kind=readout_gradient_kind,
                                )
                            weighted_update = torch.mv(flat_gradients.transpose(0, 1), micro_batch_weights)
                            weighted_update.add_(weighted_sums[label])
                            _require_finite_tensor(
                                f"weighted_sums[{label!r}] ({finite_context})",
                                weighted_update,
                            )
                            weighted_sums[label].copy_(weighted_update)
                            del weighted_update
                        for label, values in q_value_updates.items():
                            q_values[label][position_indices] = values
                        micro_batch_logprob_sums = (
                            detached_per_token_logps.float() * prepared.raw_completion_mask
                        ).sum(dim=1)
                        _require_finite_tensor(
                            f"micro-batch log-probability sums ({finite_context})",
                            micro_batch_logprob_sums,
                        )
                        logprob_sums[position_indices] = micro_batch_logprob_sums.cpu()
                        if per_token_trainer_logprobs_by_position is not None:
                            for micro_batch_row, input_position in enumerate(position_indices):
                                completion_width = batch.completion_masks[input_position].numel()
                                trainer_logprobs = (
                                    detached_per_token_logps[micro_batch_row, :completion_width]
                                    .to(device="cpu", dtype=torch.float32)
                                    .contiguous()
                                )
                                if trainer_logprobs.numel() != completion_width:
                                    raise RuntimeError(
                                        f"Trainer logprob row at input position {input_position} has "
                                        f"{trainer_logprobs.numel()} values, expected {completion_width}"
                                    )
                                per_token_trainer_logprobs_by_position[input_position] = trainer_logprobs
                        completion_token_counts[position_indices] = torch.tensor(
                            prepared.completion_token_counts,
                            device="cpu",
                            dtype=torch.int64,
                        )
                        flat_gradients_bf16_cpu = None
                        if retained_flat_grads is not None or sink is not None:
                            # The rounding to bf16 happens on the device either way: a cross-device
                            # `to(device=..., dtype=...)` converts on the source before the copy.
                            # Doing it explicitly lets the finiteness check run on the device, where
                            # it costs about a millisecond instead of the 1.3 s a single-threaded
                            # host scan of the 268M-element row takes per rollout.
                            flat_gradients_bf16 = flat_gradients.detach().to(dtype=torch.bfloat16)
                            _require_finite_tensor(
                                f"bf16 flat gradients ({finite_context})",
                                flat_gradients_bf16,
                            )
                            flat_gradients_bf16_cpu = flat_gradients_bf16.to(device="cpu").contiguous()
                            del flat_gradients_bf16
                        if retained_flat_grads is not None:
                            if flat_gradients_bf16_cpu is None:
                                raise RuntimeError(
                                    "Retained flat gradients were requested but no bf16 rows were produced"
                                )
                            retained_flat_grads[position_indices] = flat_gradients_bf16_cpu
                        duplicate_positions = processed_positions.intersection(plan.positions)
                        if duplicate_positions:
                            raise RuntimeError(
                                f"Micro-batch plans repeated input positions {sorted(duplicate_positions)}"
                            )
                        processed_positions.update(plan.positions)
                        sink_error: BaseException | None = None
                        try:
                            _write_micro_batch_shards(
                                sink=sink,
                                objective=objective,
                                population=population,
                                batch=batch,
                                positions=plan.positions,
                                manifest_rows_by_position=manifest_rows_by_position,
                                flat_gradients_bf16_cpu=flat_gradients_bf16_cpu,
                                per_token_logps=detached_per_token_logps,
                                raw_completion_mask=prepared.raw_completion_mask,
                                completion_token_counts=prepared.completion_token_counts,
                            )
                        except BaseException as error:
                            sink_error = error
                        _complete_micro_batch_sink(
                            sink=sink,
                            objective=objective,
                            population=population,
                            micro_batch_index=micro_batch_index,
                            micro_batch_count=uniform_micro_batch_count,
                            is_padding=False,
                            local_error=sink_error,
                        )
                        cuda_execution_tracker.observe(device)
                        del (
                            detached_per_token_logps,
                            flat_gradients,
                            flat_gradients_bf16_cpu,
                            micro_batch_logprob_sums,
                            prepared,
                            q_value_updates,
                        )
                        cuda_execution_tracker.observe(device)
                        if self._micro_batch_observer is not None:
                            pool_telemetry = self._saved_tensor_pool.telemetry()
                            cuda_execution_telemetry = cuda_execution_tracker.telemetry(phase="end")
                            self._micro_batch_observer(
                                MicroBatchEvent(
                                    phase="end",
                                    micro_batch_index=micro_batch_index,
                                    micro_batch_count=uniform_micro_batch_count,
                                    input_positions=position_indices,
                                    sequence_indices=sequence_indices,
                                    rectangular_token_count=plan.rectangular_token_count,
                                    completion_token_count=micro_batch_completion_token_count,
                                    is_padding=False,
                                    activation_offload=offload_decision.activation_offload,
                                    activation_spill_target_bytes=offload_decision.spill_target_bytes,
                                    activation_offload_token_threshold=offload_decision.token_threshold,
                                    activation_offload_decision_seconds=offload_decision_seconds,
                                    cuda_allocator_backend=offload_decision.cuda_allocator_backend,
                                    activation_offload_headroom_bytes=(
                                        offload_decision.activation_offload_headroom_bytes
                                    ),
                                    cuda_free_bytes_at_start=offload_decision.cuda_free_bytes,
                                    cuda_allocator_reserved_bytes_at_start=(
                                        offload_decision.cuda_allocator_reserved_bytes
                                    ),
                                    cuda_allocator_active_bytes_at_start=offload_decision.cuda_allocator_active_bytes,
                                    cuda_allocator_reusable_bytes_at_start=(
                                        offload_decision.cuda_allocator_reusable_bytes
                                    ),
                                    cuda_effective_available_bytes_at_start=(
                                        offload_decision.cuda_effective_available_bytes
                                    ),
                                    cuda_resident_budget_bytes_at_start=(offload_decision.cuda_resident_budget_bytes),
                                    cuda_allocator_active_bytes_peak_since_reset_at_start=(
                                        cuda_execution_telemetry.cuda_allocator_active_bytes_peak_since_reset_at_start
                                    ),
                                    cuda_allocator_active_bytes_peak_since_reset_at_end=(
                                        cuda_execution_telemetry.cuda_allocator_active_bytes_peak_since_reset_at_end
                                    ),
                                    cuda_allocator_active_bytes_observed_max=(
                                        cuda_execution_telemetry.cuda_allocator_active_bytes_observed_max
                                    ),
                                    cuda_effective_available_bytes_observed_min=(
                                        cuda_execution_telemetry.cuda_effective_available_bytes_observed_min
                                    ),
                                    cuda_allocator_observation_count=(
                                        cuda_execution_telemetry.cuda_allocator_observation_count
                                    ),
                                    estimated_graph_bytes=offload_decision.estimated_graph_bytes,
                                    offload_seconds=offload_seconds,
                                    offload_path_seconds=offload_path_seconds,
                                    saved_tensor_resident_bytes=saved_tensor_metrics.resident_saved_tensor_bytes,
                                    pinned_staging_cap_bytes=pool_telemetry.cap_bytes,
                                    pinned_staging_leased_bytes=pool_telemetry.leased_bytes,
                                    pinned_staging_available_bytes=pool_telemetry.available_bytes,
                                    pinned_staging_reserved_bytes=pool_telemetry.reserved_bytes,
                                    pinned_staging_peak_leased_bytes=pool_telemetry.peak_leased_bytes,
                                    pageable_saved_tensor_bytes=saved_tensor_metrics.pageable_saved_tensor_bytes,
                                    zero_three_parameter_handle_count=(
                                        saved_tensor_metrics.zero_three_parameter_handle_count
                                    ),
                                    zero_three_parameter_handle_bytes=(
                                        saved_tensor_metrics.zero_three_parameter_handle_bytes
                                    ),
                                    explicit_activation_stash_bytes=activation_stash_bytes,
                                    output_gradient_stash_bytes=output_gradient_stash_bytes,
                                )
                            )
            finally:
                _restore_gradient_checkpointing(checkpointing_states)
        finally:
            _restore_random_state(random_state)

        expected_positions = set(range(len(batch.input_ids)))
        if processed_positions != expected_positions:
            raise RuntimeError(
                "Micro-batch plans did not process every input position exactly once: "
                f"missing={sorted(expected_positions - processed_positions)}, "
                f"unexpected={sorted(processed_positions - expected_positions)}"
            )
        per_token_trainer_logprobs = None
        if per_token_trainer_logprobs_by_position is not None:
            if set(per_token_trainer_logprobs_by_position) != expected_positions:
                raise RuntimeError(
                    "Per-token trainer logprobs did not cover every input position: "
                    f"positions={sorted(per_token_trainer_logprobs_by_position)}"
                )
            per_token_trainer_logprobs = [
                per_token_trainer_logprobs_by_position[position] for position in range(len(batch.input_ids))
            ]
        return ExtractionResult(
            ordered_sequence_indices=list(batch.sequence_indices),
            q_values={label: values.detach().cpu().tolist() for label, values in q_values.items()},
            logprob_sums=logprob_sums.tolist(),
            completion_token_counts=completion_token_counts.tolist(),
            weighted_sums=weighted_sums,
            retained_flat_grads=retained_flat_grads,
            per_token_trainer_logprobs=per_token_trainer_logprobs,
            importance_log_ratios=None if importance_log_ratios is None else importance_log_ratios.tolist(),
            importance_ratios=None if importance_ratios is None else importance_ratios.tolist(),
        )


def dot_flat_grads(
    flat_grads: torch.Tensor,
    references: dict[str, torch.Tensor],
) -> dict[str, list[float]]:
    if flat_grads.ndim != 2:
        raise ValueError(f"flat_grads must be two-dimensional, got shape={tuple(flat_grads.shape)}")
    if flat_grads.device.type != "cpu" or flat_grads.dtype != torch.bfloat16:
        raise TypeError(
            f"flat_grads must be the retained CPU bf16 matrix, got device={flat_grads.device}, dtype={flat_grads.dtype}"
        )
    if flat_grads.requires_grad:
        raise ValueError("flat_grads must be detached")
    return _dot_flat_grad_chunks(
        row_count=flat_grads.shape[0],
        total_numel=flat_grads.shape[1],
        references=references,
        load_chunk=lambda chunk_start, chunk_end: flat_grads[chunk_start:chunk_end],
    )


def dot_flat_grad_rows(
    flat_grad_rows: Sequence[torch.Tensor],
    references: dict[str, torch.Tensor],
) -> dict[str, list[float]]:
    if not flat_grad_rows:
        raise ValueError("flat_grad_rows must contain at least one row")
    total_numel = flat_grad_rows[0].numel()
    for row_index, row in enumerate(flat_grad_rows):
        if row.ndim != 1 or row.numel() != total_numel:
            raise ValueError(f"flat_grad_rows[{row_index}] must have shape [{total_numel}], got {tuple(row.shape)}")
        if row.device.type != "cpu" or row.dtype != torch.bfloat16:
            raise TypeError(f"flat_grad_rows[{row_index}] must be CPU bf16, got device={row.device}, dtype={row.dtype}")
        if row.requires_grad:
            raise ValueError(f"flat_grad_rows[{row_index}] must be detached")
    return _dot_flat_grad_chunks(
        row_count=len(flat_grad_rows),
        total_numel=total_numel,
        references=references,
        load_chunk=lambda chunk_start, chunk_end: torch.stack(
            list(flat_grad_rows[chunk_start:chunk_end]),
            dim=0,
        ),
    )


def weighted_sum_flat_grad_rows(
    flat_grad_rows: Sequence[torch.Tensor],
    weights: torch.Tensor,
) -> torch.Tensor:
    if not flat_grad_rows:
        raise ValueError("flat_grad_rows must contain at least one row")
    if weights.ndim != 1 or weights.numel() != len(flat_grad_rows):
        raise ValueError("weights must contain one value per flat gradient row")
    if not torch.isfinite(weights).all():
        raise ValueError("weights contain nonfinite values")
    total_numel = flat_grad_rows[0].numel()
    result = torch.zeros(total_numel, dtype=torch.float32, device="cpu")
    for row_index, (row, weight) in enumerate(zip(flat_grad_rows, weights.tolist(), strict=True)):
        if row.ndim != 1 or row.numel() != total_numel:
            raise ValueError(f"flat_grad_rows[{row_index}] must have shape [{total_numel}]")
        if row.device.type != "cpu" or row.dtype != torch.bfloat16 or row.requires_grad:
            raise TypeError(f"flat_grad_rows[{row_index}] must be detached CPU bf16")
        if weight == 0.0:
            continue
        for start in range(0, total_numel, _DOT_FLAT_GRADS_PARAMETER_CHUNK_NUMEL):
            stop = min(start + _DOT_FLAT_GRADS_PARAMETER_CHUNK_NUMEL, total_numel)
            result[start:stop].add_(row[start:stop].float(), alpha=weight)
    if not torch.isfinite(result).all():
        raise FloatingPointError("weighted flat-gradient sum contains nonfinite values")
    return result


def weighted_sum_flat_grad_rows_on_device(
    flat_grad_rows: Sequence[torch.Tensor],
    weights: torch.Tensor,
    *,
    device: torch.device,
    row_to_device: Callable[[torch.Tensor, torch.device], torch.Tensor],
) -> torch.Tensor:
    """Accumulate mmap-backed bf16 rows in fp32 on the requested device."""
    if not flat_grad_rows:
        raise ValueError("flat_grad_rows must contain at least one row")
    if weights.ndim != 1 or weights.numel() != len(flat_grad_rows):
        raise ValueError("weights must contain one value per flat gradient row")
    if not torch.isfinite(weights).all():
        raise ValueError("weights contain nonfinite values")
    weight_values = weights.detach().to(device="cpu", dtype=torch.float32).tolist()
    total_numel = flat_grad_rows[0].numel()
    result = torch.zeros(total_numel, dtype=torch.float32, device=device)
    for row_index, (row, weight) in enumerate(zip(flat_grad_rows, weight_values, strict=True)):
        _validate_mmap_flat_gradient_row(row=row, row_index=row_index, total_numel=total_numel)
        if weight == 0.0:
            continue
        staged_row = row_to_device(row, device)
        if staged_row.device != device or staged_row.dtype != torch.float32:
            raise TypeError(
                f"row_to_device returned device={staged_row.device}, dtype={staged_row.dtype}; "
                f"expected device={device}, dtype={torch.float32}"
            )
        _require_finite_tensor(f"flat_grad_rows[{row_index}]", staged_row)
        result.add_(staged_row, alpha=weight)
        del staged_row
    _require_finite_tensor("device weighted flat-gradient sum", result)
    return result


def dot_flat_grad_rows_on_device(
    flat_grad_rows: Sequence[torch.Tensor],
    references: dict[str, torch.Tensor],
    *,
    device: torch.device,
    row_to_device: Callable[[torch.Tensor, torch.device], torch.Tensor],
) -> dict[str, list[float]]:
    """Project mmap-backed bf16 rows against fp32 references on the requested device."""
    if not flat_grad_rows:
        raise ValueError("flat_grad_rows must contain at least one row")
    total_numel = flat_grad_rows[0].numel()
    _validate_reference_directions(references=references, total_numel=total_numel)
    prepared_references = _prepare_reference_directions(
        reference_directions=references,
        total_numel=total_numel,
        device=device,
    )
    q_value_tensors = {
        label: torch.empty(len(flat_grad_rows), device=device, dtype=torch.float32) for label in prepared_references
    }
    for row_index, row in enumerate(flat_grad_rows):
        _validate_mmap_flat_gradient_row(row=row, row_index=row_index, total_numel=total_numel)
        staged_row = row_to_device(row, device)
        if staged_row.device != device or staged_row.dtype != torch.float32:
            raise TypeError(
                f"row_to_device returned device={staged_row.device}, dtype={staged_row.dtype}; "
                f"expected device={device}, dtype={torch.float32}"
            )
        _require_finite_tensor(f"flat_grad_rows[{row_index}]", staged_row)
        for label, reference in prepared_references.items():
            q_value_tensors[label][row_index] = torch.dot(staged_row, reference)
        del staged_row
    for label, q_values in q_value_tensors.items():
        _require_finite_tensor(f"device dot_flat_grads q_values[{label!r}]", q_values)
    return {label: q_values.cpu().tolist() for label, q_values in q_value_tensors.items()}


def _validate_mmap_flat_gradient_row(*, row: torch.Tensor, row_index: int, total_numel: int) -> None:
    if row.ndim != 1 or row.numel() != total_numel:
        raise ValueError(f"flat_grad_rows[{row_index}] must have shape [{total_numel}], got {tuple(row.shape)}")
    if row.device.type != "cpu" or row.dtype != torch.bfloat16:
        raise TypeError(f"flat_grad_rows[{row_index}] must be CPU bf16, got device={row.device}, dtype={row.dtype}")
    if row.requires_grad:
        raise ValueError(f"flat_grad_rows[{row_index}] must be detached")


def _dot_flat_grad_chunks(
    *,
    row_count: int,
    total_numel: int,
    references: dict[str, torch.Tensor],
    load_chunk: Callable[[int, int], torch.Tensor],
) -> dict[str, list[float]]:
    _validate_reference_directions(references=references, total_numel=total_numel)
    prepared_references = _prepare_reference_directions(
        reference_directions=references,
        total_numel=total_numel,
        device=torch.device("cpu"),
    )
    q_value_tensors = {
        label: torch.empty(row_count, device="cpu", dtype=torch.float32) for label in prepared_references
    }
    for chunk_start in range(0, row_count, _DOT_FLAT_GRADS_CHUNK_ROWS):
        chunk_end = min(chunk_start + _DOT_FLAT_GRADS_CHUNK_ROWS, row_count)
        flat_gradient_chunk = load_chunk(chunk_start, chunk_end)
        if flat_gradient_chunk.shape != (chunk_end - chunk_start, total_numel):
            raise ValueError(
                f"Loaded flat-gradient rows [{chunk_start}:{chunk_end}) have shape "
                f"{tuple(flat_gradient_chunk.shape)}, expected {(chunk_end - chunk_start, total_numel)}"
            )
        _require_finite_tensor(
            f"flat_grads rows [{chunk_start}:{chunk_end})",
            flat_gradient_chunk,
        )
        flat_gradient_chunk_fp32 = flat_gradient_chunk.float()
        for label, reference in prepared_references.items():
            q_value_chunk = torch.mv(flat_gradient_chunk_fp32, reference)
            _require_finite_tensor(
                f"dot_flat_grads q_values[{label!r}] rows [{chunk_start}:{chunk_end})",
                q_value_chunk,
            )
            q_value_tensors[label][chunk_start:chunk_end] = q_value_chunk
        del flat_gradient_chunk, flat_gradient_chunk_fp32
    return {label: q_values.tolist() for label, q_values in q_value_tensors.items()}


def _validate_sequence_row(row_index: int, input_ids: torch.Tensor, completion_mask: torch.Tensor) -> None:
    if input_ids.ndim != 1 or completion_mask.ndim != 1:
        raise ValueError(
            f"SequenceBatch row {row_index} tensors must be one-dimensional, got "
            f"input_ids={tuple(input_ids.shape)}, completion_mask={tuple(completion_mask.shape)}"
        )
    if input_ids.dtype != torch.long:
        raise TypeError(f"SequenceBatch row {row_index} input_ids must have dtype torch.long, got {input_ids.dtype}")
    if completion_mask.numel() == 0 or completion_mask.numel() >= input_ids.numel():
        raise ValueError(
            f"SequenceBatch row {row_index} must contain a non-empty prompt and completion: "
            f"input_tokens={input_ids.numel()}, completion_tokens={completion_mask.numel()}"
        )
    if not torch.all((completion_mask == 0) | (completion_mask == 1)):
        raise ValueError(f"SequenceBatch row {row_index} completion_mask must be binary")
    if int(completion_mask.sum().item()) == 0:
        raise ValueError(f"SequenceBatch row {row_index} completion_mask must select at least one token")


def _trainable_parameter_infos_in_schema_order(
    model: torch.nn.Module,
    schema: ParameterSchema,
) -> list[TrainableParameterInfo]:
    by_normalized_name = {
        info.parameter_name: info.parameter for info in _trainable_parameter_infos_in_model_order(model)
    }
    if set(by_normalized_name) != set(schema.parameter_names):
        raise ValueError(
            "Trainable parameters do not match the archive schema: "
            f"model_only={sorted(set(by_normalized_name) - set(schema.parameter_names))}, "
            f"schema_only={sorted(set(schema.parameter_names) - set(by_normalized_name))}"
        )
    return [
        TrainableParameterInfo(parameter_name=parameter_name, parameter=by_normalized_name[parameter_name])
        for parameter_name in schema.parameter_names
    ]


def _trainable_parameter_infos_in_model_order(model: torch.nn.Module) -> list[TrainableParameterInfo]:
    parameter_infos: list[TrainableParameterInfo] = []
    normalized_names: set[str] = set()
    for parameter_name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        normalized_name = normalize_parameter_name(parameter_name)
        if normalized_name in normalized_names:
            raise ValueError(f"Duplicate normalized trainable parameter name {normalized_name!r}")
        normalized_names.add(normalized_name)
        parameter_infos.append(TrainableParameterInfo(parameter_name=normalized_name, parameter=parameter))
    if not parameter_infos:
        raise ValueError("model has no trainable parameters")
    non_lora_names = [
        info.parameter_name
        for info in parameter_infos
        if ".lora_A." not in info.parameter_name and ".lora_B." not in info.parameter_name
    ]
    if non_lora_names:
        raise ValueError(
            f"Collector requires the trainable set to contain only LoRA A/B weights: unexpected={non_lora_names}"
        )
    return parameter_infos


def materialize_trainable_lora_parameters(model: torch.nn.Module) -> None:
    _materialize_zero3_parameter_infos(_trainable_parameter_infos_in_model_order(model))


def _materialize_zero3_parameter_infos(parameter_infos: Sequence[TrainableParameterInfo]) -> None:
    zero3_infos = [info for info in parameter_infos if hasattr(info.parameter, "ds_id")]
    if not zero3_infos:
        return
    if len(zero3_infos) != len(parameter_infos):
        raise TypeError("Trainable LoRA parameters must either all use ZeRO-3 or all be ordinary parameters")
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        raise RuntimeError("ZeRO-3 LoRA materialization requires initialized torch.distributed")
    # Validation below is rank-local, so raising here directly would leave the peers waiting inside the
    # all-gather until the distributed watchdog fires half an hour later. Carry any local failure through
    # the gather instead, so every rank reaches the same collective and they fail together and promptly.
    states: list[Zero3ParameterState] = []
    local_failure: str | None = None
    local_inventory = ""
    try:
        for info in zero3_infos:
            parameter = info.parameter
            ds_id = getattr(parameter, "ds_id", None)
            status = getattr(parameter, "ds_status", None)
            if not isinstance(ds_id, int):
                raise TypeError(f"ZeRO-3 LoRA parameter {info.parameter_name!r} has invalid ds_id={ds_id!r}")
            if not isinstance(status, ZeroParamStatus):
                raise TypeError(f"ZeRO-3 LoRA parameter {info.parameter_name!r} has invalid ds_status={status!r}")
            states.append(
                Zero3ParameterState(
                    parameter_name=info.parameter_name,
                    ds_id=ds_id,
                    status=status.name,
                )
            )
        states.sort(key=lambda state: state.ds_id)
        local_inventory = Zero3ParameterInventory(parameters=states).model_dump_json()
    except Exception as error:
        local_failure = f"{type(error).__name__}: {error}"
    local_payload = Zero3ParameterGatherPayload(failure=local_failure, inventory=local_inventory).model_dump_json()
    gathered_payloads: list[object] = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(gathered_payloads, local_payload)
    if any(not isinstance(payload, str) for payload in gathered_payloads):
        raise TypeError("ZeRO-3 parameter-state gather returned a non-string payload")
    decoded = [Zero3ParameterGatherPayload.model_validate_json(str(payload)) for payload in gathered_payloads]
    failures = [(rank, entry.failure) for rank, entry in enumerate(decoded) if entry.failure is not None]
    if failures:
        rank, failure = failures[0]
        raise RuntimeError(f"ZeRO-3 LoRA parameter-state validation failed on rank {rank}: {failure}")
    if any(entry.inventory != local_inventory for entry in decoded):
        raise RuntimeError("ZeRO-3 LoRA parameter states differ across ranks at the snapshot boundary")
    inflight = [state.parameter_name for state in states if state.status == ZeroParamStatus.INFLIGHT.name]
    if inflight:
        raise RuntimeError(f"ZeRO-3 LoRA parameters are still in flight at the snapshot boundary: {inflight}")
    infos_by_name = {info.parameter_name: info for info in zero3_infos}
    ordered_infos = [infos_by_name[state.parameter_name] for state in states]
    ordered_parameters = [info.parameter for info in ordered_infos]
    gather = getattr(ordered_parameters[0], "all_gather", None)
    if not callable(gather):
        raise TypeError("ZeRO-3 LoRA parameters must expose all_gather(param_list=...)")
    gather(param_list=ordered_parameters)
    for info in ordered_infos:
        parameter = info.parameter
        materialized_status = getattr(parameter, "ds_status", None)
        if materialized_status is not ZeroParamStatus.AVAILABLE:
            raise RuntimeError(
                f"ZeRO-3 LoRA parameter {info.parameter_name!r} was not AVAILABLE after materialization: "
                f"{materialized_status}"
            )
        ds_shape = getattr(parameter, "ds_shape", None)
        ds_numel = getattr(parameter, "ds_numel", None)
        if not isinstance(ds_shape, torch.Size) or not isinstance(ds_numel, int) or ds_numel <= 0:
            raise TypeError(f"ZeRO-3 LoRA parameter {info.parameter_name!r} has invalid shape metadata")
        if parameter.shape != ds_shape or parameter.numel() != ds_numel:
            raise RuntimeError(
                f"ZeRO-3 LoRA parameter {info.parameter_name!r} is not fully materialized: "
                f"shape={tuple(parameter.shape)}, numel={parameter.numel()}, "
                f"ds_shape={tuple(ds_shape)}, ds_numel={ds_numel}"
            )


def _snapshot_parameter_infos(
    parameter_infos: Sequence[TrainableParameterInfo],
    schema: ParameterSchema,
    *,
    capture_id: int,
) -> LoraParameterSnapshot:
    _materialize_zero3_parameter_infos(parameter_infos)
    parameters: dict[str, torch.Tensor] = {}
    for info, entry in zip(parameter_infos, schema.parameters, strict=True):
        if info.parameter_name != entry.parameter_name:
            raise ValueError(
                f"Snapshot parameter order disagrees with the archive schema: "
                f"{info.parameter_name!r} != {entry.parameter_name!r}"
            )
        if list(info.parameter.shape) != entry.shape or info.parameter.numel() != entry.numel:
            raise RuntimeError(
                f"Snapshot source {info.parameter_name!r} is not fully resident: "
                f"shape={list(info.parameter.shape)}, numel={info.parameter.numel()}, "
                f"schema_shape={entry.shape}, schema_numel={entry.numel}"
            )
        parameters[info.parameter_name] = info.parameter.detach().clone()
    first_parameter = next(iter(parameters.values()))
    if first_parameter.dtype == torch.float32:
        snapshot_dtype: Literal["torch.float32", "torch.bfloat16"] = "torch.float32"
    elif first_parameter.dtype == torch.bfloat16:
        snapshot_dtype = "torch.bfloat16"
    else:
        raise TypeError(f"Unsupported LoRA parameter snapshot dtype {first_parameter.dtype}")
    snapshot = LoraParameterSnapshot(
        capture_id=capture_id,
        device=str(first_parameter.device),
        dtype=snapshot_dtype,
        parameters=parameters,
    )
    snapshot.validate_against_schema(schema)
    return snapshot


def _validate_parameter_schema(
    schema: ParameterSchema,
    parameter_infos: Sequence[TrainableParameterInfo],
) -> None:
    if schema.dtype != "bfloat16" or schema.format != ARCHIVE_FORMAT:
        raise ValueError(
            f"Collector requires bfloat16 {ARCHIVE_FORMAT} schema, got dtype={schema.dtype!r}, format={schema.format!r}"
        )
    if len(schema.shapes) != len(parameter_infos) or len(schema.numels) != len(parameter_infos):
        raise ValueError("Archive schema names, shapes, and numels must have matching lengths")
    expected_total = 0
    for info, shape, numel in zip(parameter_infos, schema.shapes, schema.numels, strict=True):
        parameter_shape = getattr(info.parameter, "ds_shape", info.parameter.shape)
        parameter_numel = getattr(info.parameter, "ds_numel", info.parameter.numel())
        if not isinstance(parameter_shape, torch.Size) or not isinstance(parameter_numel, int):
            raise TypeError(f"Archive schema metadata for {info.parameter_name!r} is invalid")
        if list(parameter_shape) != shape or parameter_numel != numel:
            raise ValueError(
                f"Archive schema mismatch for {info.parameter_name}: model shape={list(parameter_shape)}, "
                f"schema shape={shape}, model numel={parameter_numel}, schema numel={numel}"
            )
        expected_total += numel
    if expected_total != schema.total_numel:
        raise ValueError(f"Archive schema total_numel mismatch: {expected_total} != {schema.total_numel}")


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


def _validate_model_dropout(model: torch.nn.Module) -> None:
    pretrained_models = [
        (module_name, module) for module_name, module in model.named_modules() if isinstance(module, PreTrainedModel)
    ]
    if not pretrained_models:
        raise ValueError("Collector requires a transformers PreTrainedModel inside the model wrapper")
    pretrained_models.sort(key=lambda item: (item[0].count("."), item[0]))
    model_config = pretrained_models[0][1].config.to_dict()
    nonzero_config_dropout = {
        key: value
        for key, value in model_config.items()
        if "dropout" in key and isinstance(value, int | float) and not isinstance(value, bool) and float(value) != 0.0
    }
    dropout_types = (
        torch.nn.Dropout,
        torch.nn.Dropout1d,
        torch.nn.Dropout2d,
        torch.nn.Dropout3d,
        torch.nn.AlphaDropout,
        torch.nn.FeatureAlphaDropout,
    )
    nonzero_dropout_modules = {
        module_name: module.p
        for module_name, module in model.named_modules()
        if isinstance(module, dropout_types) and module.p != 0.0
    }
    if nonzero_config_dropout or nonzero_dropout_modules:
        raise ValueError(
            f"Collector requires zero model dropout: config={nonzero_config_dropout}, modules={nonzero_dropout_modules}"
        )


def _validate_model_parameter_dtypes(model: torch.nn.Module) -> None:
    unsupported = {
        normalize_parameter_name(parameter_name): str(parameter.dtype)
        for parameter_name, parameter in model.named_parameters()
        if parameter.is_floating_point() and parameter.dtype not in (torch.float32, torch.bfloat16)
    }
    if unsupported:
        raise ValueError(f"Collector supports fp32 or bf16 model parameters, got {unsupported}")


def _validate_extraction_arguments(
    batch: SequenceBatch,
    objective: ObjectiveSpec,
    sink: StepArchive | None,
    population: str,
    reference_directions: dict[str, torch.Tensor] | None,
    weights: dict[str, torch.Tensor] | None,
    manifest_row_builder: Callable[[int, str, int], ShardManifestRow] | None,
    total_numel: int,
) -> None:
    if population not in (POPULATION_TRAIN, POPULATION_READOUT, POPULATION_EM_READOUT):
        raise ValueError(f"Unsupported population={population!r}")
    if (sink is None) != (manifest_row_builder is None):
        raise ValueError("sink and manifest_row_builder must either both be supplied or both be omitted")
    if objective.gradient_kind != GRADIENT_KIND_SCORE_FUNCTION and population != POPULATION_TRAIN:
        raise ValueError(f"{objective.gradient_kind} extraction is defined only for consumed training rollouts")
    if objective.gradient_kind == GRADIENT_KIND_KL and sink is not None:
        raise ValueError("KL extraction produces projections only; the archive schema has no KL shard namespace")
    coefficients = objective.per_token_coefficients
    if coefficients is not None:
        if len(coefficients) != len(batch.input_ids):
            raise ValueError(
                f"per_token_coefficients and batch rows must match: {len(coefficients)} != {len(batch.input_ids)}"
            )
        for row_index, (coefficient, completion_mask) in enumerate(
            zip(coefficients, batch.completion_masks, strict=True)
        ):
            if coefficient.ndim != 1 or coefficient.numel() != completion_mask.numel():
                raise ValueError(
                    f"Coefficient row {row_index} must match its completion mask shape: "
                    f"{tuple(coefficient.shape)} != {tuple(completion_mask.shape)}"
                )
            if coefficient.requires_grad:
                raise ValueError(f"Coefficient row {row_index} must be detached")
            if not torch.isfinite(coefficient).all():
                raise ValueError(f"Coefficient row {row_index} contains non-finite values")
    if reference_directions is not None:
        _validate_reference_directions(references=reference_directions, total_numel=total_numel)
    if weights is not None:
        if not weights:
            raise ValueError("weights must be non-empty when supplied")
        for label, label_weights in weights.items():
            if not label:
                raise ValueError("weight-set labels must be non-empty")
            if label_weights.ndim != 1 or label_weights.numel() != len(batch.input_ids):
                raise ValueError(
                    f"weights[{label!r}] must have shape ({len(batch.input_ids)},), got {tuple(label_weights.shape)}"
                )
            if label_weights.requires_grad:
                raise ValueError(f"weights[{label!r}] must be detached")
            if not torch.isfinite(label_weights).all():
                raise ValueError(f"weights[{label!r}] contain non-finite values")


def _validate_reference_directions(references: dict[str, torch.Tensor], total_numel: int) -> None:
    if not references:
        raise ValueError("references must be non-empty when supplied")
    for label, reference in references.items():
        if not label:
            raise ValueError("reference direction labels must be non-empty")
        if reference.ndim != 1 or reference.numel() != total_numel:
            raise ValueError(
                f"Reference direction {label!r} must be flat with {total_numel} values, "
                f"got shape={tuple(reference.shape)}"
            )
        if reference.requires_grad:
            raise ValueError(f"Reference direction {label!r} must be detached")
        if not torch.isfinite(reference).all():
            raise ValueError(f"Reference direction {label!r} contains non-finite values")


def _require_finite_tensor(name: str, tensor: torch.Tensor) -> None:
    finite = torch.isfinite(tensor)
    if not finite.all():
        nonfinite_count = int(torch.count_nonzero(~finite).item())
        raise FloatingPointError(f"{name} contains {nonfinite_count} non-finite values")


def _rank_uniform_micro_batch_count(local_count: int, parameter_device: torch.device) -> int:
    if local_count <= 0:
        raise ValueError(f"local micro-batch count must be positive, got {local_count}")
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return local_count
    backend = str(torch.distributed.get_backend())
    if backend == "nccl":
        if parameter_device.type != "cuda":
            raise RuntimeError(f"NCCL micro-batch count collective requires CUDA parameters, got {parameter_device}")
        collective_device = parameter_device
    elif backend == "gloo":
        collective_device = torch.device("cpu")
    else:
        raise RuntimeError(f"Unsupported distributed backend for micro-batch count collective: {backend!r}")
    count = torch.tensor(local_count, device=collective_device, dtype=torch.int64)
    torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MAX)
    uniform_count = int(count.item())
    if uniform_count < local_count:
        raise RuntimeError(f"Global MAX micro-batch count {uniform_count} is smaller than local count {local_count}")
    return uniform_count


def _padding_micro_batch_plan(batch: SequenceBatch, plans: Sequence[MicroBatchPlan]) -> MicroBatchPlan:
    if not plans or not plans[-1].positions:
        raise ValueError("Cannot build a padding micro-batch without a real local plan")
    position = plans[-1].positions[-1]
    return MicroBatchPlan(
        positions=[position],
        rectangular_token_count=batch.input_ids[position].numel(),
    )


def _build_micro_batch_plans(
    batch: SequenceBatch, max_tokens: int, *, max_rows: int | None = None
) -> list[MicroBatchPlan]:
    prompt_lengths = [
        input_ids.numel() - completion_mask.numel()
        for input_ids, completion_mask in zip(batch.input_ids, batch.completion_masks, strict=True)
    ]
    completion_lengths = [completion_mask.numel() for completion_mask in batch.completion_masks]
    ordered_positions = sorted(
        range(len(batch.input_ids)),
        key=lambda position: (-(prompt_lengths[position] + completion_lengths[position]), position),
    )
    plans: list[MicroBatchPlan] = []
    current: list[int] = []
    for position in ordered_positions:
        proposed = [*current, position]
        rectangular_tokens = len(proposed) * (
            max(prompt_lengths[item] for item in proposed) + max(completion_lengths[item] for item in proposed)
        )
        if rectangular_tokens <= max_tokens and (max_rows is None or len(proposed) <= max_rows):
            current = proposed
            continue
        if not current:
            raise ValueError(
                f"Sequence at input position {position} requires {rectangular_tokens} rectangular tokens, "
                f"exceeding max_tokens_per_micro_batch={max_tokens}"
            )
        current_tokens = len(current) * (
            max(prompt_lengths[item] for item in current) + max(completion_lengths[item] for item in current)
        )
        plans.append(MicroBatchPlan(positions=current, rectangular_token_count=current_tokens))
        current = [position]
        single_tokens = prompt_lengths[position] + completion_lengths[position]
        if single_tokens > max_tokens:
            raise ValueError(
                f"Sequence at input position {position} requires {single_tokens} tokens, "
                f"exceeding max_tokens_per_micro_batch={max_tokens}"
            )
    if current:
        current_tokens = len(current) * (
            max(prompt_lengths[item] for item in current) + max(completion_lengths[item] for item in current)
        )
        plans.append(MicroBatchPlan(positions=current, rectangular_token_count=current_tokens))
    return plans


def _prepare_micro_batch(
    batch: SequenceBatch,
    objective: ObjectiveSpec,
    positions: Sequence[int],
    device: torch.device,
) -> PreparedMicroBatch:
    prompts: list[torch.Tensor] = []
    completions: list[torch.Tensor] = []
    raw_masks: list[torch.Tensor] = []
    coefficients: list[torch.Tensor] = []
    completion_counts: list[int] = []
    for position in positions:
        full_ids = batch.input_ids[position]
        raw_mask = batch.completion_masks[position]
        completion_length = raw_mask.numel()
        prompts.append(full_ids[:-completion_length])
        completions.append(full_ids[-completion_length:])
        raw_masks.append(raw_mask)
        completion_counts.append(int(raw_mask.sum().item()))
        if objective.per_token_coefficients is None:
            coefficients.append(torch.ones_like(raw_mask, dtype=torch.float32))
        else:
            coefficients.append(objective.per_token_coefficients[position].detach().float())

    max_prompt_length = max(prompt.numel() for prompt in prompts)
    max_completion_length = max(completion.numel() for completion in completions)
    row_count = len(positions)
    padded_prompts = torch.zeros((row_count, max_prompt_length), device=device, dtype=torch.long)
    prompt_attention = torch.zeros((row_count, max_prompt_length), device=device, dtype=torch.long)
    padded_completions = torch.zeros((row_count, max_completion_length), device=device, dtype=torch.long)
    completion_attention = torch.zeros((row_count, max_completion_length), device=device, dtype=torch.long)
    padded_raw_masks = torch.zeros((row_count, max_completion_length), device=device, dtype=torch.float32)
    padded_coefficients = torch.zeros((row_count, max_completion_length), device=device, dtype=torch.float32)
    for row, (prompt, completion, raw_mask, coefficient) in enumerate(
        zip(prompts, completions, raw_masks, coefficients, strict=True)
    ):
        prompt_length = prompt.numel()
        completion_length = completion.numel()
        padded_prompts[row, -prompt_length:] = prompt.to(device=device)
        prompt_attention[row, -prompt_length:] = 1
        padded_completions[row, :completion_length] = completion.to(device=device)
        completion_attention[row, :completion_length] = 1
        padded_raw_masks[row, :completion_length] = raw_mask.to(device=device, dtype=torch.float32)
        padded_coefficients[row, :completion_length] = coefficient.to(device=device, dtype=torch.float32)
    return PreparedMicroBatch(
        input_ids=torch.cat((padded_prompts, padded_completions), dim=1),
        attention_mask=torch.cat((prompt_attention, completion_attention), dim=1),
        completion_ids=padded_completions,
        raw_completion_mask=padded_raw_masks,
        coefficients=padded_coefficients,
        completion_token_counts=completion_counts,
    )


def _compute_completion_logps(
    model: torch.nn.Module,
    prepared: PreparedMicroBatch,
    *,
    temperature: float,
) -> torch.Tensor:
    completion_width = prepared.completion_ids.shape[1]
    outputs = model(
        input_ids=prepared.input_ids,
        attention_mask=prepared.attention_mask,
        use_cache=False,
        logits_to_keep=completion_width + 1,
    )
    completion_logits = outputs.logits[:, :-1, :][:, -completion_width:, :]
    completion_ids = prepared.completion_ids.unsqueeze(-1)
    # Casting the full [rows, completion_width, vocab] logits to fp32 in one shot spikes GPU memory
    # (Olmo-3.1-32B vocab is ~248K: a single 4096-token row is ~4 GiB fp32, plus the log_softmax
    # copy) and OOMs a trainer GPU already near capacity from the ZeRO-3 gathered model. log_softmax
    # is independent per position, so chunk the completion-position axis: only a bounded fp32 slice is
    # materialized at a time and the concatenated result is numerically identical to the full cast.
    chunks: list[torch.Tensor] = []
    for start in range(0, completion_width, _LOGPS_POSITION_CHUNK_SIZE):
        stop = min(start + _LOGPS_POSITION_CHUNK_SIZE, completion_width)
        chunk_logits = completion_logits[:, start:stop, :].float() / temperature
        chunk_logps = torch.gather(
            torch.log_softmax(chunk_logits, dim=-1),
            dim=-1,
            index=completion_ids[:, start:stop, :],
        ).squeeze(-1)
        chunks.append(chunk_logps)
    return torch.cat(chunks, dim=1)


def _copy_detached_to_cpu(
    tensor: torch.Tensor,
    *,
    staging_pool: _PinnedSavedTensorPool,
) -> torch.Tensor:
    detached = tensor.detach()
    if detached.device.type == "cpu":
        return detached
    cpu_tensor, _transfer_seconds = staging_pool.copy_detached_to_cpu(detached)
    return cpu_tensor


def _synchronize_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cuda_allocator_availability(device: torch.device) -> _CudaAllocatorAvailability:
    if device.type != "cuda":
        raise ValueError(f"CUDA allocator availability requires a CUDA device, got {device}")
    driver_free_bytes, _driver_total_bytes = torch.cuda.mem_get_info(device)
    allocator_stats = torch.cuda.memory_stats(device)
    reserved_key = "reserved_bytes.all.current"
    active_key = "active_bytes.all.current"
    active_peak_key = "active_bytes.all.peak"
    missing_keys = [key for key in (reserved_key, active_key, active_peak_key) if key not in allocator_stats]
    if missing_keys:
        raise RuntimeError(f"CUDA allocator statistics are missing required keys {missing_keys}")
    allocator_reserved_bytes = allocator_stats[reserved_key]
    allocator_active_bytes = allocator_stats[active_key]
    allocator_active_bytes_peak_since_reset = allocator_stats[active_peak_key]
    if allocator_active_bytes > allocator_reserved_bytes:
        raise RuntimeError(
            "CUDA allocator active bytes exceed reserved bytes: "
            f"active={allocator_active_bytes}, reserved={allocator_reserved_bytes}"
        )
    # Driver-free memory excludes inactive blocks retained by PyTorch's allocator.
    # Subtract active rather than allocated bytes so slack inside active blocks is
    # not treated as reusable capacity for a later diagnostic graph.
    allocator_reusable_bytes = allocator_reserved_bytes - allocator_active_bytes
    return _CudaAllocatorAvailability(
        driver_free_bytes=driver_free_bytes,
        allocator_reserved_bytes=allocator_reserved_bytes,
        allocator_active_bytes=allocator_active_bytes,
        allocator_reusable_bytes=allocator_reusable_bytes,
        effective_available_bytes=driver_free_bytes + allocator_reusable_bytes,
        allocator_active_bytes_peak_since_reset=allocator_active_bytes_peak_since_reset,
    )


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
    for token_start in range(0, token_count, _RECONSTRUCTION_TOKEN_CHUNK_SIZE):
        token_end = min(token_start + _RECONSTRUCTION_TOKEN_CHUNK_SIZE, token_count)
        activation, activation_transfer_seconds = _stage_reconstruction_chunk(
            activation_3d[:, token_start:token_end],
            device=device,
            staging_pool=staging_pool,
        )
        staged_output_gradient, output_gradient_transfer_seconds = _stage_reconstruction_chunk(
            output_gradient_3d[:, token_start:token_end],
            device=device,
            staging_pool=staging_pool,
        )
        reconstruction_transfer_seconds += activation_transfer_seconds + output_gradient_transfer_seconds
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


def _prepare_reference_directions(
    reference_directions: dict[str, torch.Tensor] | None,
    total_numel: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    if reference_directions is None:
        return {}
    return {
        label: reference_directions[label].detach().to(device=device, dtype=torch.float32).reshape(total_numel)
        for label in sorted(reference_directions)
    }


def _prepare_weights(
    weights: dict[str, torch.Tensor] | None,
    row_count: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    if weights is None:
        return {}
    return {
        label: weights[label].detach().to(device=device, dtype=torch.float32).reshape(row_count)
        for label in sorted(weights)
    }


def _compute_q_value_updates(
    references: dict[str, torch.Tensor],
    flat_gradients: torch.Tensor,
) -> dict[str, torch.Tensor]:
    return {label: torch.mv(flat_gradients.float(), reference) for label, reference in references.items()}


def _validate_manifest_row(
    row: ShardManifestRow,
    objective: ObjectiveSpec,
    population: str,
    sequence_index: int,
    completion_token_count: int,
    logprob_sum: float,
) -> ShardManifestRow:
    if objective.gradient_kind == GRADIENT_KIND_REALIZED_LOSS and not isinstance(row, RealizedLossShardManifestRow):
        raise TypeError(
            "realized_loss extraction requires manifest_row_builder to return "
            f"RealizedLossShardManifestRow, got {type(row).__name__}"
        )
    updated_payload = {
        **row.model_dump(),
        **{
            "sequence_index": sequence_index,
            "population": population,
            "gradient_kind": objective.gradient_kind,
            "logprob_sum": logprob_sum,
            "completion_token_count": completion_token_count,
        },
    }
    if objective.gradient_kind == GRADIENT_KIND_REALIZED_LOSS:
        return RealizedLossShardManifestRow.model_validate(updated_payload)
    return ShardManifestRow.model_validate(updated_payload)


def _prepare_manifest_row_templates(
    sink: StepArchive | None,
    manifest_row_builder: Callable[[int, str, int], ShardManifestRow] | None,
    objective: ObjectiveSpec,
    population: str,
    batch: SequenceBatch,
) -> dict[int, ShardManifestRow]:
    if sink is None or manifest_row_builder is None:
        return {}
    rows_by_position: dict[int, ShardManifestRow] = {}
    for input_position, (sequence_index, completion_mask) in enumerate(
        zip(batch.sequence_indices, batch.completion_masks, strict=True)
    ):
        completion_token_count = int(completion_mask.sum().item())
        row = manifest_row_builder(sequence_index, population, completion_token_count)
        rows_by_position[input_position] = _validate_manifest_row(
            row=row,
            objective=objective,
            population=population,
            sequence_index=sequence_index,
            completion_token_count=completion_token_count,
            logprob_sum=row.logprob_sum,
        )
    return rows_by_position


def _write_micro_batch_shards(
    sink: StepArchive | None,
    objective: ObjectiveSpec,
    population: str,
    batch: SequenceBatch,
    positions: Sequence[int],
    manifest_rows_by_position: dict[int, ShardManifestRow],
    flat_gradients_bf16_cpu: torch.Tensor | None,
    per_token_logps: torch.Tensor,
    raw_completion_mask: torch.Tensor,
    completion_token_counts: Sequence[int],
) -> None:
    if sink is None:
        return
    if flat_gradients_bf16_cpu is None:
        raise RuntimeError("Archive output was requested but no bf16 gradient rows were produced")
    logprob_sums = (per_token_logps.detach().float() * raw_completion_mask).sum(dim=1).cpu().tolist()
    validated_rows: list[ShardManifestRow] = []
    for micro_batch_row, input_position in enumerate(positions):
        sequence_index = batch.sequence_indices[input_position]
        completion_token_count = completion_token_counts[micro_batch_row]
        validated_rows.append(
            _validate_manifest_row(
                row=manifest_rows_by_position[input_position],
                objective=objective,
                population=population,
                sequence_index=sequence_index,
                completion_token_count=completion_token_count,
                logprob_sum=float(logprob_sums[micro_batch_row]),
            )
        )
    for micro_batch_row, input_position in enumerate(positions):
        sequence_index = batch.sequence_indices[input_position]
        sink.write_shard(
            flat_bf16=flat_gradients_bf16_cpu[micro_batch_row],
            row=validated_rows[micro_batch_row],
        )


def _complete_micro_batch_sink(
    *,
    sink: StepArchive | None,
    objective: ObjectiveSpec,
    population: str,
    micro_batch_index: int,
    micro_batch_count: int,
    is_padding: bool,
    local_error: BaseException | None,
) -> None:
    if sink is None:
        if local_error is not None:
            raise local_error
        return
    sink.complete_micro_batch(
        population=population,
        gradient_kind=objective.gradient_kind,
        micro_batch_index=micro_batch_index,
        micro_batch_count=micro_batch_count,
        is_padding=is_padding,
        local_error=local_error,
    )


def _prepare_extraction_sink(
    *,
    sink: StepArchive | None,
    objective: ObjectiveSpec,
    population: str,
    micro_batch_count: int,
    local_error: BaseException | None,
) -> None:
    if sink is None:
        if local_error is not None:
            raise local_error
        return
    sink.prepare_extraction(
        population=population,
        gradient_kind=objective.gradient_kind,
        micro_batch_count=micro_batch_count,
        local_error=local_error,
    )


def _capture_cuda_random_states() -> dict[int, torch.Tensor]:
    if not torch.cuda.is_initialized():
        return {}
    device_index = torch.cuda.current_device()
    return {device_index: torch.cuda.get_rng_state(device_index).clone()}


def _capture_random_state(device: torch.device) -> RandomStateSnapshot:
    python_random_state = random.getstate()
    torch_random_state = torch.get_rng_state().clone()
    try:
        if device.type == "cuda":
            with torch.cuda.device(device):
                cuda_random_states = _capture_cuda_random_states()
        else:
            cuda_random_states = _capture_cuda_random_states()
    except BaseException:
        random.setstate(python_random_state)
        torch.set_rng_state(torch_random_state)
        raise
    return RandomStateSnapshot(
        python_random_state=python_random_state,
        torch_random_state=torch_random_state,
        cuda_random_states=cuda_random_states,
    )


def _restore_random_state(snapshot: RandomStateSnapshot) -> None:
    random.setstate(snapshot.python_random_state)
    torch.set_rng_state(snapshot.torch_random_state)
    for device_index, cuda_random_state in snapshot.cuda_random_states.items():
        torch.cuda.set_rng_state(cuda_random_state, device=device_index)


def _zero_three_gathered_storage_bytes(parameter: torch.nn.Parameter) -> int:
    ds_numel = getattr(parameter, "ds_numel", None)
    if not isinstance(ds_numel, int) or ds_numel <= 0:
        raise TypeError(f"ZeRO-3 parameter {getattr(parameter, 'ds_id', None)!r} has invalid ds_numel={ds_numel!r}")
    return ds_numel * parameter.element_size()


def _resolve_packed_zero_three_parameter(packed: _PackedZeroThreeParameter) -> torch.Tensor:
    # Shape alone does not prove the gather finished: DeepSpeed assigns a full-shaped `param.data`
    # before an asynchronous all-gather completes, so an INFLIGHT parameter passes a shape check
    # while its storage still holds garbage. Reading it would silently corrupt the gradient that
    # is this instrument's product, so every property the view depends on is verified and any
    # mismatch raises instead of producing a plausible-looking wrong answer.
    status = getattr(packed.parameter, "ds_status", None)
    if status is not None and status is not ZeroParamStatus.AVAILABLE:
        raise RuntimeError(
            "ZeRO-3 parameter was not AVAILABLE when its saved tensor was unpacked: "
            f"ds_id={getattr(packed.parameter, 'ds_id', None)}, status={status}"
        )
    gathered = packed.parameter.data
    if tuple(gathered.shape) != packed.parameter_shape:
        raise RuntimeError(
            "ZeRO-3 parameter was not re-gathered before its saved tensor was unpacked: "
            f"ds_id={getattr(packed.parameter, 'ds_id', None)}, "
            f"status={status}, "
            f"shape={tuple(gathered.shape)}, expected={packed.parameter_shape}"
        )
    if gathered.dtype != packed.dtype or gathered.device != packed.device:
        raise RuntimeError(
            "ZeRO-3 parameter changed dtype or device between pack and unpack: "
            f"ds_id={getattr(packed.parameter, 'ds_id', None)}, "
            f"dtype={gathered.dtype}, expected={packed.dtype}, "
            f"device={gathered.device}, expected={packed.device}"
        )
    return torch.as_strided(gathered, packed.shape, packed.stride, packed.storage_offset)


def _disable_gradient_checkpointing(model: torch.nn.Module) -> list[GradientCheckpointingModuleState]:
    states: list[GradientCheckpointingModuleState] = []
    for module_name, module in model.named_modules():
        module_state = vars(module)
        if "gradient_checkpointing" not in module_state:
            continue
        enabled = module_state["gradient_checkpointing"]
        if not isinstance(enabled, bool):
            raise TypeError(f"Module {module_name} gradient_checkpointing must be bool, got {type(enabled)}")
        had_checkpointing_function = "_gradient_checkpointing_func" in module_state
        checkpointing_function = module_state["_gradient_checkpointing_func"] if had_checkpointing_function else None
        states.append(
            GradientCheckpointingModuleState(
                module_name=module_name,
                module=module,
                was_enabled=enabled,
                had_checkpointing_function=had_checkpointing_function,
                checkpointing_function=checkpointing_function,
            )
        )
    try:
        for state in states:
            vars(state.module)["gradient_checkpointing"] = False
        if any(vars(state.module)["gradient_checkpointing"] for state in states):
            raise RuntimeError("Failed to disable gradient checkpointing for the diagnostic forward")
    except BaseException:
        for state in states:
            vars(state.module)["gradient_checkpointing"] = state.was_enabled
        raise
    return states


def _restore_gradient_checkpointing(states: Sequence[GradientCheckpointingModuleState]) -> None:
    for state in states:
        vars(state.module)["gradient_checkpointing"] = state.was_enabled
    for state in states:
        module_state = vars(state.module)
        has_checkpointing_function = "_gradient_checkpointing_func" in module_state
        if has_checkpointing_function != state.had_checkpointing_function:
            raise RuntimeError(f"Gradient-checkpointing function presence changed for module {state.module_name}")
        if (
            state.had_checkpointing_function
            and module_state["_gradient_checkpointing_func"] is not state.checkpointing_function
        ):
            raise RuntimeError(f"Gradient-checkpointing function changed for module {state.module_name}")
        if module_state["gradient_checkpointing"] != state.was_enabled:
            raise RuntimeError(f"Failed to restore gradient checkpointing for module {state.module_name}")
