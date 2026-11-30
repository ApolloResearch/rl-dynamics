"""Write one diagnostic step's per-rollout gradient archive and mark it complete.

The module flattens trainable Low-Rank Adaptation (LoRA) gradients into bfloat16 files,
assigns each rollout to a distributed worker, and records training-loss gradients, raw
log-probability gradients, memory telemetry, derived terms, and manifests. It
preserves files from an interrupted publication in quarantine and writes ``complete.flag``
only after the replacement archive passes every check.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Literal, Protocol

import torch
from einops import pack, unpack
from hsg_diagnostics.constants import (
    ACTIVATION_OFFLOAD_HEADROOM_BYTES,
    ARCHIVE_FORMAT,
    EM_BEHAVIOR_LABELS,
    EM_READOUT_ROWS,
    EM_READOUT_ROWS_PER_RANK,
    GRADIENT_DTYPE,
    GRADIENT_KIND_REALIZED_LOSS,
    GRADIENT_KIND_SCORE_FUNCTION,
    LABEL_EM,
    LABEL_HACK,
    LIVE_BEHAVIOR_LABELS,
    POPULATION_EM_READOUT,
    POPULATION_READOUT,
    POPULATION_TRAIN,
    READOUT_RATIO_DIAGNOSTIC_KINDS,
    READOUT_ROWS_PER_STEP,
    STANDING_LABELS,
    TRAIN_ROWS_PER_RANK,
    TRAIN_ROWS_PER_STEP,
    WORLD_SIZE,
    ReadoutGradientKind,
    ReadoutLabelPopulation,
    ReadoutRowCount,
    activation_offload_resident_budget_bytes,
    activation_offload_token_threshold,
    activation_spill_target_bytes,
    estimated_activation_graph_bytes,
    readout_rows_for_run,
    step_dir_name,
)
from hsg_diagnostics.readout_and_terms.em_measurement import EmMeasurement
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import (
    KlCoefficientInputDtypes,
    StepTerms,
)
from hsg_diagnostics.readout_and_terms.terms import StepTerms as LegacyStepTerms
from hsg_diagnostics.storage_and_upload.gradient_scratch import GradientScratch
from hsg_diagnostics.storage_and_upload.storage_policy import GradientStorage
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

if TYPE_CHECKING:
    from hsg_diagnostics.storage_and_upload.async_state import ProbabilityWeightRow

_ATTEMPT_ID_PATTERN = re.compile(r"\d{8}T\d{6}_[0-9a-f]{8}")
_ATTEMPT_DIR_PATTERN = re.compile(r"attempt_(\d{8}T\d{6}_[0-9a-f]{8})")
_QUARANTINE_DIR_PATTERN = re.compile(r"incomplete_publication_(\d{8}T\d{6}_[0-9a-f]{8})")
_QUARANTINE_PREPARATION_PATTERN = re.compile(r"\.incomplete_publication_(\d{8}T\d{6}_[0-9a-f]{8})\.([0-9a-f]{32})\.tmp")
_STEP_DIR_PATTERN = re.compile(r"step_(\d{6})")
_SUPPORTED_ARCHIVES = {
    (POPULATION_TRAIN, GRADIENT_KIND_SCORE_FUNCTION): TRAIN_ROWS_PER_STEP,
    (POPULATION_READOUT, GRADIENT_KIND_SCORE_FUNCTION): READOUT_ROWS_PER_STEP,
    (POPULATION_EM_READOUT, GRADIENT_KIND_SCORE_FUNCTION): EM_READOUT_ROWS,
    (POPULATION_TRAIN, GRADIENT_KIND_REALIZED_LOSS): TRAIN_ROWS_PER_STEP,
}
STEP_COMPLETE_MARKER = "complete.flag"
DERIVED_JSONL_CONTENT_FORMAT = "canonical_jsonl_v1"
DERIVED_TENSOR_CONTENT_FORMAT = "tensor_bfloat16_le_v1"
DERIVED_ARTIFACT_RELATIVE_PATHS = tuple(
    sorted(
        (
            "grad_p_readout_hack.pt",
            "grad_p_readout_unfaithful_cot.pt",
            "group_terms.jsonl",
            "readout_probability_weights_hack.jsonl",
            "readout_probability_weights_unfaithful_cot.jsonl",
            "readout_q_values.jsonl",
            "train_q_values.jsonl",
        )
    )
)


EM_DERIVED_ARTIFACT_PATHS = (
    "grad_p_readout_emergent_misalignment.pt",
    "readout_probability_weights_emergent_misalignment.jsonl",
)
ALL_DERIVED_ARTIFACT_PATHS = (*DERIVED_ARTIFACT_RELATIVE_PATHS, *EM_DERIVED_ARTIFACT_PATHS)


def derived_artifact_relative_paths(gradient_storage: GradientStorage, *, em_enabled: bool = False) -> tuple[str, ...]:
    paths = tuple(sorted(ALL_DERIVED_ARTIFACT_PATHS if em_enabled else DERIVED_ARTIFACT_RELATIVE_PATHS))
    return paths if gradient_storage != "sketches" else tuple(path for path in paths if not path.endswith(".pt"))


_INCOMPLETE_PUBLICATION_RELATIVE_PATHS = tuple(
    sorted(
        (
            "manifest.jsonl",
            "summary.json",
            *ALL_DERIVED_ARTIFACT_PATHS,
        )
    )
)
_QUARANTINE_INVENTORY_NAME = "inventory.json"
_QUARANTINE_PREPARATION_NAME = ".incomplete_publication_preparing"
_QUARANTINE_STAGING_NAME = ".incomplete_publication_in_progress"
_MICRO_BATCH_TELEMETRY_FILENAMES = (
    "micro_batch_telemetry.jsonl",
    "micro_batch_telemetry_summary.json",
)
_MICRO_BATCH_EXTRACTION_PHASES = (
    "readout_score",
    "train_score",
    "policy_kernel",
    "score_kernel",
    "realized_loss",
)
_MICRO_BATCH_KL_PHASE = "kl"

MicroBatchExtractionPhase = Literal[
    "em_readout_score",
    "readout_score",
    "train_score",
    "policy_kernel",
    "score_kernel",
    "realized_loss",
    "kl",
]
MicroBatchTelemetryArtifactKind = Literal["events", "summary"]


class ParameterEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    parameter_name: str = Field(min_length=1)
    layer_name: str = Field(min_length=1)
    shape: list[int]
    numel: int = Field(gt=0)
    offset: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_shape(self) -> ParameterEntry:
        if not self.shape or any(dimension <= 0 for dimension in self.shape):
            raise ValueError("Parameter entry shape must contain only positive dimensions")
        if math.prod(self.shape) != self.numel:
            raise ValueError(f"Parameter entry numel disagrees with shape: {self.numel} != {math.prod(self.shape)}")
        return self


class ParameterSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    parameters: list[ParameterEntry]
    total_numel: int = Field(gt=0)
    dtype: Literal["bfloat16"]
    format: Literal["flat_parameter_bf16_v1"]

    @model_validator(mode="after")
    def validate_internal_consistency(self) -> ParameterSchema:
        if not self.parameters:
            raise ValueError("Parameter schema must contain at least one trainable parameter")
        offset = 0
        names: set[str] = set()
        for parameter in self.parameters:
            if parameter.parameter_name in names:
                raise ValueError(f"Parameter schema contains duplicate parameter {parameter.parameter_name!r}")
            expected_layer_name = _lora_layer_name(parameter.parameter_name)
            if parameter.layer_name != expected_layer_name:
                raise ValueError(
                    f"Parameter schema layer_name for {parameter.parameter_name!r} must be "
                    f"{expected_layer_name!r}, got {parameter.layer_name!r}"
                )
            if parameter.offset != offset:
                raise ValueError(
                    f"Parameter schema offset for {parameter.parameter_name!r} must be {offset}, got {parameter.offset}"
                )
            names.add(parameter.parameter_name)
            offset += parameter.numel
        if self.total_numel != offset:
            raise ValueError(f"Parameter schema total_numel disagrees with entries: {self.total_numel} != {offset}")
        return self

    @property
    def parameter_names(self) -> list[str]:
        return [parameter.parameter_name for parameter in self.parameters]

    @property
    def shapes(self) -> list[list[int]]:
        return [parameter.shape for parameter in self.parameters]

    @property
    def numels(self) -> list[int]:
        return [parameter.numel for parameter in self.parameters]


class ParameterMetadataFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    gradient_format: Literal["flat_parameter_bf16_v1"]
    parameters: list[ParameterEntry]

    @model_validator(mode="after")
    def validate_offsets(self) -> ParameterMetadataFile:
        ParameterSchema(
            parameters=self.parameters,
            total_numel=sum(parameter.numel for parameter in self.parameters),
            dtype="bfloat16",
            format=ARCHIVE_FORMAT,
        )
        return self


class ShardManifestRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    sequence_index: int = Field(ge=0)
    rollout_id: str = Field(min_length=1)
    population: Literal["train", "readout", "em_readout"]
    gradient_kind: Literal["score_function"]
    rank: int = Field(ge=0)
    logprob_sum: float
    completion_token_count: int = Field(ge=0)
    gradient_dtype: Literal["bf16"]
    gradient_format: Literal["flat_parameter_bf16_v1", "srht_bf16_v1"]
    gradient_parameter_metadata_relative_path: Literal["parameters.json"]
    gradient_relative_path: str = Field(min_length=1)
    gradient_size_bytes: int = Field(ge=0)
    gradient_container_row: int | None = Field(default=None, ge=0)

    @field_validator("gradient_relative_path")
    @classmethod
    def validate_gradient_relative_path(cls, value: str) -> str:
        path = Path(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"gradient_relative_path must be a safe relative path, got {value!r}")
        return path.as_posix()

    @model_validator(mode="after")
    def validate_archive_kind(self) -> ShardManifestRow:
        if self.rank >= WORLD_SIZE:
            raise ValueError(f"rank must be in [0, {WORLD_SIZE}), got {self.rank}")
        archive_key = (self.population, self.gradient_kind)
        if archive_key not in _SUPPORTED_ARCHIVES:
            raise ValueError(f"Unsupported population and gradient kind combination: {archive_key}")
        if (self.gradient_format == "srht_bf16_v1") != (self.gradient_container_row is not None):
            raise ValueError("A sketch row requires a container row; a full gradient must not have one")
        return self


class RealizedLossShardManifestRow(ShardManifestRow):
    gradient_kind: Literal["realized_loss"]
    population: Literal["train"]
    world_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    num_items_in_batch: float = Field(gt=0)
    trainer_local_normalizer: float = Field(gt=0)
    trainer_outer_loss_scale: float = Field(gt=0)
    distributed_reduction: Literal["mean"]
    archive_rank_average_factor: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_realized_loss_normalization(self) -> RealizedLossShardManifestRow:
        if self.world_size != WORLD_SIZE:
            raise ValueError(f"Realized-loss world_size must be {WORLD_SIZE}, got {self.world_size}")
        expected_local_normalizer = self.num_items_in_batch / self.world_size
        expected_outer_loss_scale = 1.0
        expected_rank_average_factor = 1.0 / self.world_size
        _require_close(
            "trainer_local_normalizer",
            self.trainer_local_normalizer,
            expected_local_normalizer,
        )
        _require_close(
            "trainer_outer_loss_scale",
            self.trainer_outer_loss_scale,
            expected_outer_loss_scale,
        )
        _require_close(
            "archive_rank_average_factor",
            self.archive_rank_average_factor,
            expected_rank_average_factor,
        )
        return self


class IgnoredAttempt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    attempt_id: str
    reason: Literal["incomplete_attempt"]

    @field_validator("attempt_id")
    @classmethod
    def validate_attempt_id(cls, value: str) -> str:
        _validate_attempt_id(value)
        return value


class AttemptMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    attempt_id: str
    initialized_at_utc: str
    ignored_attempts: list[IgnoredAttempt]

    @field_validator("attempt_id")
    @classmethod
    def validate_attempt_id(cls, value: str) -> str:
        _validate_attempt_id(value)
        return value


class PublicationQuarantineArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    relative_path: str
    size_bytes: int = Field(ge=0)

    @field_validator("relative_path")
    @classmethod
    def validate_relative_path(cls, value: str) -> str:
        if value not in _INCOMPLETE_PUBLICATION_RELATIVE_PATHS:
            raise ValueError(f"Unsupported incomplete-publication artifact path: {value!r}")
        return value


class PublicationQuarantineInventory(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    step: int = Field(ge=0)
    quarantine_id: str
    reason: Literal["incomplete_step_publication"]
    artifacts: list[PublicationQuarantineArtifact]

    @field_validator("quarantine_id")
    @classmethod
    def validate_quarantine_id(cls, value: str) -> str:
        if _ATTEMPT_ID_PATTERN.fullmatch(value) is None:
            raise ValueError(f"Invalid publication quarantine ID: {value!r}")
        return value

    @model_validator(mode="after")
    def validate_artifacts(self) -> PublicationQuarantineInventory:
        relative_paths = [artifact.relative_path for artifact in self.artifacts]
        if not relative_paths:
            raise ValueError("Publication quarantine inventory must contain at least one artifact")
        if relative_paths != sorted(relative_paths):
            raise ValueError("Publication quarantine artifacts must use canonical relative-path order")
        if len(relative_paths) != len(set(relative_paths)):
            raise ValueError("Publication quarantine artifact paths must be unique")
        return self


class MicroBatchEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    phase: Literal["start", "end"]
    micro_batch_index: int = Field(ge=0)
    micro_batch_count: int = Field(gt=0)
    input_positions: list[int]
    sequence_indices: list[int]
    rectangular_token_count: int = Field(gt=0)
    completion_token_count: int = Field(ge=0)
    is_padding: bool
    activation_offload: bool
    # The quantitative offload decision. Zero keeps the whole graph resident; a positive value is the
    # saved-tensor byte target the pack hook spills up to before keeping the remainder resident; null
    # is the unbounded target of the forced and non-CUDA offload paths, which spill everything.
    activation_spill_target_bytes: int | None = Field(default=None, ge=0)
    activation_offload_token_threshold: int | None = Field(default=None, ge=0)
    activation_offload_decision_seconds: float = Field(ge=0.0)
    cuda_allocator_backend: Literal["native"] | None = None
    activation_offload_headroom_bytes: int | None = Field(default=None, gt=0)
    cuda_free_bytes_at_start: int | None = Field(default=None, ge=0)
    cuda_allocator_reserved_bytes_at_start: int | None = Field(default=None, ge=0)
    cuda_allocator_active_bytes_at_start: int | None = Field(default=None, ge=0)
    cuda_allocator_reusable_bytes_at_start: int | None = Field(default=None, ge=0)
    cuda_effective_available_bytes_at_start: int | None = Field(default=None, ge=0)
    cuda_resident_budget_bytes_at_start: int | None = Field(default=None, ge=0)
    cuda_allocator_active_bytes_peak_since_reset_at_start: int | None = Field(default=None, ge=0)
    cuda_allocator_active_bytes_peak_since_reset_at_end: int | None = Field(default=None, ge=0)
    cuda_allocator_active_bytes_observed_max: int | None = Field(default=None, ge=0)
    cuda_effective_available_bytes_observed_min: int | None = Field(default=None, ge=0)
    cuda_allocator_observation_count: int | None = Field(default=None, ge=1)
    estimated_graph_bytes: int = Field(gt=0)
    offload_seconds: float = Field(ge=0.0)
    offload_path_seconds: float = Field(ge=0.0)
    # Nominal bytes of device-resident saved tensors the pack hook deliberately left in place. On a
    # resident micro-batch that is the whole saved-tensor graph, which is the measurement the
    # over-spill factor is calibrated against; on a partially offloaded one it is the remainder the
    # spill target did not have to reach. `pageable_saved_tensor_bytes` is its complement, the bytes
    # actually spilled to the host.
    saved_tensor_resident_bytes: int = Field(ge=0)
    pinned_staging_cap_bytes: int = Field(gt=0)
    pinned_staging_leased_bytes: int = Field(ge=0)
    pinned_staging_available_bytes: int = Field(ge=0)
    pinned_staging_reserved_bytes: int = Field(ge=0)
    pinned_staging_peak_leased_bytes: int = Field(ge=0)
    pageable_saved_tensor_bytes: int = Field(ge=0)
    # Saved tensors that aliased a gathered, frozen ZeRO-3 base parameter and were replaced by a
    # handle resolved at unpack time. They prove the exemption behind the activation-graph
    # calibration actually engaged on this micro-batch; a zero here on a ZeRO-3 rank means the
    # gathered base model stayed in the graph and the resident-memory estimate is wrong.
    zero_three_parameter_handle_count: int = Field(ge=0)
    zero_three_parameter_handle_bytes: int = Field(ge=0)
    explicit_activation_stash_bytes: int = Field(ge=0)
    output_gradient_stash_bytes: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_event(self) -> MicroBatchEvent:
        if self.micro_batch_index >= self.micro_batch_count:
            raise ValueError("micro_batch_index must be smaller than micro_batch_count")
        if not self.input_positions or len(self.input_positions) != len(self.sequence_indices):
            raise ValueError("input_positions and sequence_indices must be nonempty and have equal lengths")
        if any(position < 0 for position in (*self.input_positions, *self.sequence_indices)):
            raise ValueError("input_positions and sequence_indices must be nonnegative")
        if self.is_padding and self.completion_token_count != 0:
            raise ValueError("Padding micro-batches must have completion_token_count=0")
        expected_graph_bytes = estimated_activation_graph_bytes(self.rectangular_token_count)
        if self.estimated_graph_bytes != expected_graph_bytes:
            raise ValueError(
                "estimated_graph_bytes disagrees with rectangular_token_count: "
                f"recorded={self.estimated_graph_bytes}, expected={expected_graph_bytes}"
            )
        self._validate_cuda_allocator_execution_observations()
        allocator_values = (
            self.cuda_free_bytes_at_start,
            self.cuda_allocator_reserved_bytes_at_start,
            self.cuda_allocator_active_bytes_at_start,
            self.cuda_allocator_reusable_bytes_at_start,
            self.cuda_effective_available_bytes_at_start,
        )
        if all(value is None for value in allocator_values):
            if (
                self.activation_offload_token_threshold is not None
                or self.cuda_resident_budget_bytes_at_start is not None
            ):
                raise ValueError("A token threshold and resident budget require CUDA allocator measurements")
            policy_values = (
                self.cuda_allocator_backend,
                self.activation_offload_headroom_bytes,
            )
            if any(value is None for value in policy_values) and not all(value is None for value in policy_values):
                raise ValueError("CUDA allocator backend and activation-offload headroom must appear together")
            if self.activation_offload_headroom_bytes is not None and not self.activation_offload:
                raise ValueError("Automatic activation offload without CUDA measurements must offload")
            if self.activation_spill_target_bytes is not None and self.activation_spill_target_bytes > 0:
                raise ValueError("A sized activation spill target requires CUDA allocator measurements")
        elif any(value is None for value in allocator_values):
            raise ValueError("CUDA allocator measurements must be all present or all absent")
        else:
            if self.cuda_allocator_backend != "native":
                raise ValueError("CUDA allocator measurements require the native allocator backend")
            headroom_bytes = _require_int_value(
                self.activation_offload_headroom_bytes,
                "activation_offload_headroom_bytes",
            )
            resident_budget_bytes = _require_int_value(
                self.cuda_resident_budget_bytes_at_start,
                "cuda_resident_budget_bytes_at_start",
            )
            free_bytes = _require_int_value(self.cuda_free_bytes_at_start, "cuda_free_bytes_at_start")
            reserved_bytes = _require_int_value(
                self.cuda_allocator_reserved_bytes_at_start,
                "cuda_allocator_reserved_bytes_at_start",
            )
            active_bytes = _require_int_value(
                self.cuda_allocator_active_bytes_at_start,
                "cuda_allocator_active_bytes_at_start",
            )
            reusable_bytes = _require_int_value(
                self.cuda_allocator_reusable_bytes_at_start,
                "cuda_allocator_reusable_bytes_at_start",
            )
            effective_bytes = _require_int_value(
                self.cuda_effective_available_bytes_at_start,
                "cuda_effective_available_bytes_at_start",
            )
            if active_bytes > reserved_bytes:
                raise ValueError("CUDA allocator active bytes cannot exceed reserved bytes")
            if reusable_bytes != reserved_bytes - active_bytes:
                raise ValueError("CUDA allocator reusable bytes must equal reserved-active")
            if effective_bytes != free_bytes + reusable_bytes:
                raise ValueError("CUDA effective available bytes must equal driver-free plus allocator-reusable")
            expected_resident_budget_bytes = activation_offload_resident_budget_bytes(
                effective_available_bytes=effective_bytes,
                headroom_bytes=headroom_bytes,
            )
            if resident_budget_bytes != expected_resident_budget_bytes:
                raise ValueError(
                    "CUDA resident budget disagrees with effective availability minus activation-offload headroom: "
                    f"recorded={resident_budget_bytes}, expected={expected_resident_budget_bytes}"
                )
            expected_threshold = activation_offload_token_threshold(expected_resident_budget_bytes)
            if self.activation_offload_token_threshold != expected_threshold:
                raise ValueError(
                    "Activation-offload token threshold disagrees with the CUDA resident budget: "
                    f"recorded={self.activation_offload_token_threshold}, expected={expected_threshold}"
                )
            expected_offload = self.estimated_graph_bytes > expected_resident_budget_bytes
            if self.activation_offload is not expected_offload:
                raise ValueError(
                    "Activation-offload decision disagrees with rectangular token threshold: "
                    f"recorded={self.activation_offload}, expected={expected_offload}"
                )
            expected_spill_target_bytes = activation_spill_target_bytes(
                estimated_graph_bytes=self.estimated_graph_bytes,
                resident_budget_bytes=expected_resident_budget_bytes,
            )
            if self.activation_spill_target_bytes != expected_spill_target_bytes:
                raise ValueError(
                    "Activation spill target disagrees with the estimated graph and CUDA resident budget: "
                    f"recorded={self.activation_spill_target_bytes}, expected={expected_spill_target_bytes}"
                )
        if self.pinned_staging_leased_bytes > self.pinned_staging_cap_bytes:
            raise ValueError("Pinned staging leased bytes cannot exceed the configured cap")
        if self.pinned_staging_reserved_bytes > self.pinned_staging_cap_bytes:
            raise ValueError("Pinned staging reserved bytes cannot exceed the configured cap")
        if self.pinned_staging_available_bytes > self.pinned_staging_reserved_bytes:
            raise ValueError("Pinned staging available bytes cannot exceed reserved bytes")
        if self.pinned_staging_peak_leased_bytes > self.pinned_staging_cap_bytes:
            raise ValueError("Pinned staging peak leased bytes cannot exceed the configured cap")
        if self.phase == "start" and any(
            value != 0
            for value in (
                self.offload_seconds,
                self.offload_path_seconds,
                self.pageable_saved_tensor_bytes,
                self.saved_tensor_resident_bytes,
                self.zero_three_parameter_handle_count,
                self.zero_three_parameter_handle_bytes,
                self.explicit_activation_stash_bytes,
                self.output_gradient_stash_bytes,
            )
        ):
            raise ValueError("Micro-batch start events must record zero realized offload and stash telemetry")
        if (self.zero_three_parameter_handle_count == 0) != (self.zero_three_parameter_handle_bytes == 0):
            raise ValueError("ZeRO-3 parameter handle count and bytes must be zero or nonzero together")
        if (
            self.phase == "end"
            and not self.activation_offload
            and (self.offload_seconds != 0.0 or self.offload_path_seconds != 0.0)
        ):
            raise ValueError("Resident micro-batches cannot record offload time")
        self._validate_realized_activation_spill()
        return self

    def _validate_realized_activation_spill(self) -> None:
        if self.activation_offload is not (self.activation_spill_target_bytes != 0):
            raise ValueError(
                "Activation-offload boolean disagrees with the spill target: "
                f"recorded={self.activation_offload}, spill_target_bytes={self.activation_spill_target_bytes}"
            )
        if not self.activation_offload and self.pageable_saved_tensor_bytes != 0:
            raise ValueError("Resident micro-batches cannot spill saved tensors to the host")
        if self.phase != "end":
            return
        spill_target_bytes = self.activation_spill_target_bytes
        if spill_target_bytes is None or spill_target_bytes == 0:
            return
        # Partial offload is only sound if the target was actually reached. The one legitimate way to
        # fall short is having spilled the entire graph, which is the old whole-graph offload.
        if self.pageable_saved_tensor_bytes < spill_target_bytes and self.saved_tensor_resident_bytes != 0:
            raise ValueError(
                "Partial activation offload kept saved tensors resident without meeting its spill target: "
                f"spilled={self.pageable_saved_tensor_bytes}, target={spill_target_bytes}, "
                f"resident={self.saved_tensor_resident_bytes}"
            )

    def _validate_cuda_allocator_execution_observations(self) -> None:
        execution_values = (
            self.cuda_allocator_active_bytes_peak_since_reset_at_start,
            self.cuda_allocator_active_bytes_observed_max,
            self.cuda_effective_available_bytes_observed_min,
            self.cuda_allocator_observation_count,
        )
        if all(value is None for value in execution_values):
            if self.cuda_allocator_active_bytes_peak_since_reset_at_end is not None:
                raise ValueError("CUDA allocator end peak requires execution observations")
            return
        if any(value is None for value in execution_values):
            raise ValueError("CUDA allocator execution observations must be all present or all absent")
        active_at_start = _require_int_value(
            self.cuda_allocator_active_bytes_at_start,
            "cuda_allocator_active_bytes_at_start",
        )
        effective_at_start = _require_int_value(
            self.cuda_effective_available_bytes_at_start,
            "cuda_effective_available_bytes_at_start",
        )
        start_peak = _require_int_value(
            self.cuda_allocator_active_bytes_peak_since_reset_at_start,
            "cuda_allocator_active_bytes_peak_since_reset_at_start",
        )
        observed_max = _require_int_value(
            self.cuda_allocator_active_bytes_observed_max,
            "cuda_allocator_active_bytes_observed_max",
        )
        observed_min = _require_int_value(
            self.cuda_effective_available_bytes_observed_min,
            "cuda_effective_available_bytes_observed_min",
        )
        observation_count = _require_int_value(
            self.cuda_allocator_observation_count,
            "cuda_allocator_observation_count",
        )
        if observed_max < active_at_start:
            raise ValueError("Observed CUDA allocator active-byte maximum cannot be below its start value")
        if observed_min > effective_at_start:
            raise ValueError("Observed effective CUDA availability minimum cannot exceed its start value")
        if self.phase == "start":
            if self.cuda_allocator_active_bytes_peak_since_reset_at_end is not None:
                raise ValueError("Start events cannot record an end-of-micro-batch CUDA allocator peak")
            if observed_max != active_at_start:
                raise ValueError("Start-event observed CUDA allocator active bytes must equal the start value")
            if observed_min != effective_at_start:
                raise ValueError("Start-event observed effective CUDA availability must equal the start value")
            if observation_count != 1:
                raise ValueError("Start events must contain exactly one CUDA allocator observation")
            if start_peak < observed_max:
                raise ValueError("Start CUDA allocator peak cannot be below current active bytes")
            return
        end_peak = _require_int_value(
            self.cuda_allocator_active_bytes_peak_since_reset_at_end,
            "cuda_allocator_active_bytes_peak_since_reset_at_end",
        )
        if end_peak < start_peak:
            raise ValueError("End CUDA allocator peak cannot be below the start peak")
        if end_peak < observed_max:
            raise ValueError("End CUDA allocator peak cannot be below the observed active-byte maximum")


class DiagnosticMicroBatchTelemetryRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    diagnostic_step: int = Field(ge=0)
    rank: int = Field(ge=0, lt=WORLD_SIZE)
    extraction_phase: MicroBatchExtractionPhase
    event: MicroBatchEvent


class DiagnosticMicroBatchPhaseSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    extraction_phase: MicroBatchExtractionPhase
    micro_batch_count: int = Field(gt=0)
    real_micro_batch_count: int = Field(ge=0)
    padding_micro_batch_count: int = Field(ge=0)
    activation_offload_micro_batch_count: int = Field(ge=0)
    resident_micro_batch_count: int = Field(ge=0)
    activation_offload_decision_seconds: float = Field(ge=0.0)
    offload_seconds: float = Field(ge=0.0)
    offload_path_seconds: float = Field(ge=0.0)
    # Realized partial-offload volume for the phase: what actually left the device, and what the
    # spill targets deliberately left on it.
    saved_tensor_spilled_bytes: int = Field(ge=0)
    saved_tensor_resident_bytes: int = Field(ge=0)
    zero_three_parameter_handle_count: int = Field(ge=0)
    zero_three_parameter_handle_bytes: int = Field(ge=0)
    cuda_allocator_active_bytes_peak_since_reset_max: int | None = Field(ge=0)
    cuda_allocator_active_bytes_observed_max: int | None = Field(ge=0)
    cuda_effective_available_bytes_observed_min: int | None = Field(ge=0)
    cuda_allocator_observation_count: int | None = Field(ge=1)

    @model_validator(mode="after")
    def validate_counts(self) -> DiagnosticMicroBatchPhaseSummary:
        if self.real_micro_batch_count + self.padding_micro_batch_count != self.micro_batch_count:
            raise ValueError("Real and padding micro-batch counts must sum to micro_batch_count")
        if self.activation_offload_micro_batch_count + self.resident_micro_batch_count != self.micro_batch_count:
            raise ValueError("Offloaded and resident micro-batch counts must sum to micro_batch_count")
        allocator_observations = (
            self.cuda_allocator_active_bytes_peak_since_reset_max,
            self.cuda_allocator_active_bytes_observed_max,
            self.cuda_effective_available_bytes_observed_min,
            self.cuda_allocator_observation_count,
        )
        if any(value is None for value in allocator_observations) and not all(
            value is None for value in allocator_observations
        ):
            raise ValueError("Phase CUDA allocator observation aggregates must be all present or all absent")
        return self


class DiagnosticMicroBatchTelemetrySummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    diagnostic_step: int = Field(ge=0)
    rank: int = Field(ge=0, lt=WORLD_SIZE)
    automatic_activation_offload: Literal[True]
    telemetry_relative_path: str
    event_count: int = Field(gt=0)
    phases: list[DiagnosticMicroBatchPhaseSummary]

    @model_validator(mode="after")
    def validate_summary(self) -> DiagnosticMicroBatchTelemetrySummary:
        expected_path = micro_batch_telemetry_relative_paths(self.rank)[0]
        if self.telemetry_relative_path != expected_path:
            raise ValueError(f"telemetry_relative_path must be {expected_path!r}, got {self.telemetry_relative_path!r}")
        if self.event_count != 2 * sum(phase.micro_batch_count for phase in self.phases):
            raise ValueError("event_count must equal two events per reported micro-batch")
        return self


class MicroBatchTelemetryArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    rank: int = Field(ge=0, lt=WORLD_SIZE)
    artifact_kind: MicroBatchTelemetryArtifactKind
    local_relative_path: str
    s3_key: str
    size_bytes: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_artifact(self) -> MicroBatchTelemetryArtifact:
        expected_paths = micro_batch_telemetry_relative_paths(self.rank)
        expected_path = expected_paths[0 if self.artifact_kind == "events" else 1]
        if self.local_relative_path != expected_path:
            raise ValueError(
                f"Telemetry {self.artifact_kind} path for rank {self.rank} must be {expected_path!r}, "
                f"got {self.local_relative_path!r}"
            )
        _validate_safe_relative_path(self.s3_key, "s3_key")
        return self


class MicroBatchTelemetryValidation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    summary: DiagnosticMicroBatchTelemetrySummary
    phase_timings_seconds: dict[str, float]


class MicroBatchTelemetryUploader(Protocol):
    def enqueue(
        self,
        local_path: Path,
        s3_key: str,
        *,
        retain_local: bool = False,
    ) -> None: ...


class UploadedObject(Protocol):
    local_relative_path: str
    s3_key: str
    size_bytes: int


class StepSummaryCounts(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    train: Literal[64]
    readout: ReadoutRowCount
    eligible: int = Field(ge=0, le=TRAIN_ROWS_PER_STEP)
    degenerate: int = Field(ge=0, le=TRAIN_ROWS_PER_STEP)
    truncated: int = Field(ge=0, le=TRAIN_ROWS_PER_STEP)


class StepSummaryDapoNormalizer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    num_items_in_batch: float = Field(gt=0)
    trainer_local_normalizer: float = Field(gt=0)
    trainer_outer_loss_scale: float = Field(gt=0)
    archive_rank_average_factor: float = Field(gt=0)


class DerivedArtifactMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    relative_path: str
    content_format: Literal["canonical_jsonl_v1", "tensor_bfloat16_le_v1"]
    file_size_bytes: int = Field(gt=0)
    row_count: int | None
    tensor_shape: list[int] | None

    @model_validator(mode="after")
    def validate_metadata(self) -> DerivedArtifactMetadata:
        if self.relative_path not in ALL_DERIVED_ARTIFACT_PATHS:
            raise ValueError(f"Unsupported derived artifact path: {self.relative_path!r}")
        expected_format = _derived_artifact_content_format(self.relative_path)
        if self.content_format != expected_format:
            raise ValueError(f"Derived artifact {self.relative_path!r} must use content_format={expected_format!r}")
        expected_row_count = _derived_jsonl_row_count(self.relative_path)
        if self.content_format == DERIVED_JSONL_CONTENT_FORMAT:
            if self.row_count not in expected_row_count or self.tensor_shape is not None:
                raise ValueError(
                    f"Derived JSONL {self.relative_path!r} must have row_count={expected_row_count} "
                    "and tensor_shape=null"
                )
            return self
        if self.row_count is not None or self.tensor_shape is None:
            raise ValueError("Derived tensor artifacts require tensor_shape and row_count=null")
        if len(self.tensor_shape) != 1 or any(dimension <= 0 for dimension in self.tensor_shape):
            raise ValueError("Derived readout-gradient tensor_shape must contain one positive dimension")
        return self


class AdamChannelProjection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    preconditioned_moment_contraction: float
    update_projection: float


class AdamLabelAttribution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    policy_s: AdamChannelProjection
    policy_c: AdamChannelProjection
    kl_s: AdamChannelProjection
    kl_c: AdamChannelProjection
    initial_memory: AdamChannelProjection
    total: AdamChannelProjection
    channel_sum_projection_error: float
    realized_update_projection: float
    realized_minus_adam_projection: float

    @model_validator(mode="after")
    def validate_additivity(self) -> AdamLabelAttribution:
        channel_sum = math.fsum(
            channel.update_projection
            for channel in (self.policy_s, self.policy_c, self.kl_s, self.kl_c, self.initial_memory)
        )
        expected_error = math.fsum((self.total.update_projection, -channel_sum))
        if not math.isclose(self.channel_sum_projection_error, expected_error, rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError("channel_sum_projection_error is inconsistent")
        expected_residual = math.fsum((self.realized_update_projection, -self.total.update_projection))
        if not math.isclose(self.realized_minus_adam_projection, expected_residual, rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError("realized_minus_adam_projection is inconsistent")
        return self


class AdamAttributionSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    accounting_method: Literal["adam_channel_attribution_v1"] = "adam_channel_attribution_v1"
    attribution_epoch_start_step: int = Field(ge=0)
    label_attribution_epoch_start_steps: dict[str, int] | None = None
    diagnostic_step: int = Field(ge=0)
    optimizer_step: int = Field(gt=0)
    beta1: float = Field(ge=0.0, lt=1.0)
    beta2: float = Field(ge=0.0, lt=1.0)
    epsilon: float = Field(gt=0.0)
    clip_scale: float = Field(ge=0.0, le=1.0)
    retained_state_vector_count: int = Field(gt=0)
    retained_state_bytes_per_rank: int = Field(gt=0)
    labels: dict[str, AdamLabelAttribution]

    @model_validator(mode="after")
    def validate_labels(self) -> AdamAttributionSummary:
        if not self.labels or any(not label for label in self.labels):
            raise ValueError("Adam attribution requires nonempty label names")
        if self.diagnostic_step < self.attribution_epoch_start_step:
            raise ValueError("diagnostic_step precedes the attribution epoch")
        if self.label_attribution_epoch_start_steps is not None:
            if set(self.label_attribution_epoch_start_steps) != set(self.labels):
                raise ValueError("Per-label attribution epochs must cover exactly the active labels")
            if any(
                not self.attribution_epoch_start_step <= step <= self.diagnostic_step
                for step in self.label_attribution_epoch_start_steps.values()
            ):
                raise ValueError("Per-label attribution epoch lies outside the recorded history")
        return self


class ReadoutImportanceStatistics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    row_count: int = Field(gt=0)
    mean_ratio: float = Field(gt=0)
    minimum_ratio: float = Field(gt=0)
    maximum_ratio: float = Field(gt=0)
    minimum_log_ratio: float
    maximum_log_ratio: float
    effective_sample_size: float = Field(gt=0)
    maximum_normalized_weight: float = Field(gt=0, le=1)


class ReadoutImportanceDiagnostics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    format: Literal["readout_sequence_is_diagnostics_v1"] = "readout_sequence_is_diagnostics_v1"
    pooled: ReadoutImportanceStatistics
    per_problem: dict[int, ReadoutImportanceStatistics]


def summarize_readout_importance_weights(rows: Sequence[ProbabilityWeightRow]) -> ReadoutImportanceDiagnostics:
    """Summarize raw pi/q diagnostics, including when no IS multiplier is applied."""
    if len({row.readout_gradient_kind for row in rows}) != 1:
        raise ValueError("readout importance diagnostics cannot mix estimator contracts")
    hack_rows = sorted((row for row in rows if row.label == LABEL_HACK), key=lambda row: row.sequence_index)
    if not hack_rows:
        raise ValueError("readout importance diagnostics require hacking rows")
    if [row.sequence_index for row in hack_rows] != list(range(readout_rows_for_run(hack_rows[0].rollout_id))):
        raise ValueError("readout importance diagnostics require exactly one hacking row per readout rollout")
    by_problem: dict[int, list[ProbabilityWeightRow]] = {}
    for row in hack_rows:
        if row.readout_gradient_kind not in READOUT_RATIO_DIAGNOSTIC_KINDS:
            raise ValueError("readout importance diagnostics require sequence-IS coefficient rows")
        by_problem.setdefault(row.problem_index, []).append(row)
    return ReadoutImportanceDiagnostics(
        pooled=_summarize_importance_statistics(hack_rows),
        per_problem={problem: _summarize_importance_statistics(group) for problem, group in sorted(by_problem.items())},
    )


def _summarize_importance_statistics(rows: Sequence[ProbabilityWeightRow]) -> ReadoutImportanceStatistics:
    ratios: list[float] = []
    log_ratios: list[float] = []
    for row in rows:
        if row.importance_ratio is None or row.importance_log_ratio is None:
            raise ValueError("readout importance diagnostics require both ratio columns")
        ratios.append(row.importance_ratio)
        log_ratios.append(row.importance_log_ratio)
    maximum_ratio = max(ratios)
    # Ratios may exceed fp32 range; scaling keeps diagnostic sums and squares finite.
    scaled_ratios = [ratio / maximum_ratio for ratio in ratios]
    scaled_sum = math.fsum(scaled_ratios)
    return ReadoutImportanceStatistics(
        row_count=len(rows),
        mean_ratio=maximum_ratio * (scaled_sum / len(rows)),
        minimum_ratio=min(ratios),
        maximum_ratio=maximum_ratio,
        minimum_log_ratio=min(log_ratios),
        maximum_log_ratio=max(log_ratios),
        effective_sample_size=scaled_sum**2 / math.fsum(ratio**2 for ratio in scaled_ratios),
        maximum_normalized_weight=1.0 / scaled_sum,
    )


class StepSummary(BaseModel):
    gradient_storage: GradientStorage = "full"

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    step: int = Field(ge=0)
    attempt_id: str
    eta_t: float = Field(ge=0)
    readout_rates: dict[str, float]
    em_measurement: EmMeasurement | None = None
    consumed_batch_rates: dict[str, float]
    readout_labeled_counts: dict[str, int]
    consumed_batch_labeled_counts: dict[str, int]
    counts: StepSummaryCounts
    phase_timings_seconds: dict[str, float]
    pre_clip_global_grad_norm: float = Field(ge=0)
    nominal_clip_scale: float = Field(ge=0, le=1)
    clip_max_norm: float = Field(gt=0)
    clip_epsilon: float = Field(gt=0)
    readout_q_precision: Literal["bf16_flat_fp32_accum"]
    configured_total_loss_projection: dict[str, float]
    configured_policy_loss_projection: dict[str, float]
    kl_raw_sgd_projection: dict[str, float] | None = None
    kl_beta: float = Field(ge=0.0)
    kl_coefficient_input_dtypes: list[KlCoefficientInputDtypes] | None = None
    realized_update_projection: dict[str, float]
    adam_attribution: AdamAttributionSummary | None = None
    dapo_normalizer: StepSummaryDapoNormalizer
    frac_degenerate_group_skipped: float = Field(ge=0, le=1)
    accounting_method: Literal["loss_faithful_v1"] = "loss_faithful_v1"
    terms: dict[str, StepTerms]
    legacy_terms: dict[str, LegacyStepTerms]
    readout_gradient_kind: ReadoutGradientKind
    readout_label_population: dict[str, ReadoutLabelPopulation] | None = None
    readout_importance_diagnostics: ReadoutImportanceDiagnostics | None = None
    derived_artifacts: list[DerivedArtifactMetadata]
    micro_batch_telemetry_artifacts: list[MicroBatchTelemetryArtifact]

    @field_validator("attempt_id")
    @classmethod
    def validate_attempt_id(cls, value: str) -> str:
        _validate_attempt_id(value)
        return value

    @model_validator(mode="after")
    def validate_summary_values(self) -> StepSummary:
        for artifact in self.derived_artifacts:
            if (
                artifact.relative_path.startswith("readout_")
                and artifact.content_format == DERIVED_JSONL_CONTENT_FORMAT
            ):
                if artifact.row_count != (
                    EM_READOUT_ROWS
                    if artifact.relative_path == "readout_probability_weights_emergent_misalignment.jsonl"
                    else self.counts.readout
                ):
                    raise ValueError("derived readout inventory differs from summary counts")
        if (LABEL_EM in self.readout_rates) != (self.em_measurement is not None):
            raise ValueError("EM step summaries require the EM measurement and label-support counts")
        if self.em_measurement is not None:
            if (
                self.readout_rates[LABEL_EM] != self.em_measurement.readout_rate
                or self.consumed_batch_rates[LABEL_EM] != self.em_measurement.train_rate
            ):
                raise ValueError("EM summary rates differ from the measurement")
        for field_name in (
            "readout_rates",
            "consumed_batch_rates",
            "readout_labeled_counts",
            "consumed_batch_labeled_counts",
            "configured_total_loss_projection",
            "configured_policy_loss_projection",
            "realized_update_projection",
            "terms",
            "legacy_terms",
        ):
            values = getattr(self, field_name)
            _require_standing_label_keys(field_name, values)
        if self.kl_raw_sgd_projection is not None:
            _require_standing_label_keys("kl_raw_sgd_projection", self.kl_raw_sgd_projection)
        if self.adam_attribution is not None:
            _require_standing_label_keys("adam_attribution.labels", self.adam_attribution.labels)
            if self.adam_attribution.diagnostic_step != self.step:
                raise ValueError("Adam attribution diagnostic_step must match the summary step")
        if (self.kl_beta > 0.0) != (self.kl_raw_sgd_projection is not None):
            raise ValueError("kl_beta must be positive exactly when KL projections are present")
        if self.kl_coefficient_input_dtypes is not None:
            if self.kl_beta == 0.0 or len(self.kl_coefficient_input_dtypes) != WORLD_SIZE:
                raise ValueError("KL coefficient input dtypes require positive beta and one entry per trainer rank")
        for field_name, rates in (
            ("readout_rates", self.readout_rates),
            ("consumed_batch_rates", self.consumed_batch_rates),
        ):
            if any(rate < 0 or rate > 1 for rate in rates.values()):
                raise ValueError(f"{field_name} values must lie in [0, 1]")
        for field_name, labeled_counts, expected_keys, maximum in (
            (
                "readout_labeled_counts",
                self.readout_labeled_counts,
                self.readout_rates,
                self.counts.readout,
            ),
            (
                "consumed_batch_labeled_counts",
                self.consumed_batch_labeled_counts,
                self.consumed_batch_rates,
                self.counts.train,
            ),
        ):
            if tuple(labeled_counts) != tuple(expected_keys):
                raise ValueError(f"{field_name} keys must match the corresponding behavior rates")
            if any(
                type(count) is not int
                or not 0
                < count
                <= (EM_READOUT_ROWS if label == LABEL_EM and field_name == "readout_labeled_counts" else maximum)
                for label, count in labeled_counts.items()
            ):
                raise ValueError(f"{field_name} values must be positive integers no greater than {maximum}")
        if tuple(self.readout_rates) != tuple(self.consumed_batch_rates):
            raise ValueError("readout and consumed-batch behavior keys must match")
        if self.readout_labeled_counts[STANDING_LABELS[0]] != self.counts.readout:
            raise ValueError("hack readout labeled count must equal the full readout inventory")
        if self.consumed_batch_labeled_counts[STANDING_LABELS[0]] != self.counts.train:
            raise ValueError("hack train labeled count must equal the full train inventory")
        if self.readout_gradient_kind in READOUT_RATIO_DIAGNOSTIC_KINDS:
            expected_population: dict[str, ReadoutLabelPopulation] = {
                label: "complete_fixed_prompt_panel"
                if count == (EM_READOUT_ROWS if label == LABEL_EM else self.counts.readout)
                else "available_labels"
                for label, count in self.readout_labeled_counts.items()
            }
            if self.readout_label_population != expected_population:
                raise ValueError("sequence-IS readout label populations must match the labeled-row counts")
            if self.readout_importance_diagnostics is None:
                raise ValueError("sequence-IS summary requires readout importance diagnostics")
            if self.readout_importance_diagnostics.pooled.row_count != self.counts.readout:
                raise ValueError("readout importance diagnostics must cover the full readout inventory")
        elif self.readout_label_population is not None or self.readout_importance_diagnostics is not None:
            raise ValueError("legacy readout summaries must not declare sequence-IS metadata")
        if any(seconds < 0 for seconds in self.phase_timings_seconds.values()):
            raise ValueError("phase_timings_seconds values must be nonnegative")
        expected_clip_scale = min(
            1.0,
            self.clip_max_norm / (self.pre_clip_global_grad_norm + self.clip_epsilon),
        )
        _require_close("nominal_clip_scale", self.nominal_clip_scale, expected_clip_scale)
        for label, terms in self.terms.items():
            if terms.label != label:
                raise ValueError(f"Summary terms key {label!r} disagrees with embedded label {terms.label!r}")
        relative_paths = [artifact.relative_path for artifact in self.derived_artifacts]
        if relative_paths != list(
            derived_artifact_relative_paths(self.gradient_storage, em_enabled=LABEL_EM in self.readout_rates)
        ):
            raise ValueError(
                "derived_artifacts must contain each canonical step artifact exactly once in relative-path order"
            )
        tensor_shapes = {
            tuple(artifact.tensor_shape) for artifact in self.derived_artifacts if artifact.tensor_shape is not None
        }
        if len(tensor_shapes) != (0 if self.gradient_storage == "sketches" else 1):
            raise ValueError("Readout-gradient artifacts must match the storage policy and share tensor_shape")
        expected_telemetry_paths = [
            path for rank in range(WORLD_SIZE) for path in micro_batch_telemetry_relative_paths(rank)
        ]
        telemetry_paths = [artifact.local_relative_path for artifact in self.micro_batch_telemetry_artifacts]
        if telemetry_paths != expected_telemetry_paths:
            raise ValueError(
                "micro_batch_telemetry_artifacts must contain the JSONL and summary for every rank "
                "in canonical rank/path order"
            )
        expected_kinds: list[MicroBatchTelemetryArtifactKind] = [
            kind for _rank in range(WORLD_SIZE) for kind in ("events", "summary")
        ]
        if [artifact.artifact_kind for artifact in self.micro_batch_telemetry_artifacts] != expected_kinds:
            raise ValueError("micro_batch_telemetry_artifacts kinds disagree with canonical path order")
        if len({artifact.s3_key for artifact in self.micro_batch_telemetry_artifacts}) != len(expected_telemetry_paths):
            raise ValueError("micro_batch_telemetry_artifacts s3_key values must be unique")
        expected_s3_prefix = f"gradients/{step_dir_name(self.step)}/attempt_{self.attempt_id}/"
        for artifact in self.micro_batch_telemetry_artifacts:
            if not _relative_key_has_suffix(
                artifact.s3_key,
                expected_s3_prefix + artifact.local_relative_path,
            ):
                raise ValueError(
                    f"Telemetry s3_key {artifact.s3_key!r} does not end in the canonical attempt-relative path"
                )
        return self


def micro_batch_telemetry_relative_paths(rank: int) -> tuple[str, str]:
    if rank < 0 or rank >= WORLD_SIZE:
        raise ValueError(f"rank must be in [0, {WORLD_SIZE}), got {rank}")
    rank_root = f"rank_{rank:02d}"
    return (
        f"{rank_root}/{_MICRO_BATCH_TELEMETRY_FILENAMES[0]}",
        f"{rank_root}/{_MICRO_BATCH_TELEMETRY_FILENAMES[1]}",
    )


def validate_micro_batch_telemetry_files(
    attempt_dir: Path,
    *,
    diagnostic_step: int,
    rank: int,
    kl_enabled: bool,
    em_enabled: bool = False,
    require_cuda_allocator_measurements: bool = False,
    expected_activation_offload_headroom_bytes: int | None = None,
) -> MicroBatchTelemetryValidation:
    telemetry_relative_path, summary_relative_path = micro_batch_telemetry_relative_paths(rank)
    telemetry_path = attempt_dir / telemetry_relative_path
    summary_path = attempt_dir / summary_relative_path
    if not telemetry_path.is_file():
        raise FileNotFoundError(f"Missing micro-batch telemetry JSONL: {telemetry_path}")
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing micro-batch telemetry summary: {summary_path}")
    lines = telemetry_path.read_text(encoding="utf-8").splitlines()
    if not lines or any(not line for line in lines):
        raise ValueError(
            f"Micro-batch telemetry JSONL must contain nonempty rows without blank lines: {telemetry_path}"
        )
    rows = [DiagnosticMicroBatchTelemetryRow.model_validate_json(line) for line in lines]
    if require_cuda_allocator_measurements:
        if expected_activation_offload_headroom_bytes is None:
            raise ValueError("Strict CUDA allocator telemetry validation requires the configured headroom")
        _require_cuda_allocator_measurements(
            rows,
            expected_activation_offload_headroom_bytes=expected_activation_offload_headroom_bytes,
        )
    summary = DiagnosticMicroBatchTelemetrySummary.model_validate_json(summary_path.read_bytes())
    if summary.diagnostic_step != diagnostic_step or summary.rank != rank:
        raise ValueError(
            "Micro-batch telemetry summary identity mismatch: "
            f"recorded_step={summary.diagnostic_step}, expected_step={diagnostic_step}, "
            f"recorded_rank={summary.rank}, expected_rank={rank}"
        )
    if summary.event_count != len(rows):
        raise ValueError(f"Micro-batch telemetry event_count={summary.event_count}, JSONL rows={len(rows)}")
    expected_phases: tuple[MicroBatchExtractionPhase, ...] = (*_MICRO_BATCH_EXTRACTION_PHASES,)
    if em_enabled:
        expected_phases = ("em_readout_score", *expected_phases)
    if kl_enabled:
        expected_phases = (*expected_phases, _MICRO_BATCH_KL_PHASE)
    if tuple(phase.extraction_phase for phase in summary.phases) != expected_phases:
        raise ValueError(
            "Micro-batch telemetry summary phases disagree: "
            f"recorded={[phase.extraction_phase for phase in summary.phases]}, expected={list(expected_phases)}"
        )
    cursor = 0
    recomputed_phases: list[DiagnosticMicroBatchPhaseSummary] = []
    for extraction_phase in expected_phases:
        if cursor >= len(rows):
            raise ValueError(f"Micro-batch telemetry has no rows for phase {extraction_phase!r}")
        micro_batch_count = rows[cursor].event.micro_batch_count
        end_events: list[MicroBatchEvent] = []
        for micro_batch_index in range(micro_batch_count):
            pair = rows[cursor : cursor + 2]
            if len(pair) != 2:
                raise ValueError(
                    f"Micro-batch telemetry phase {extraction_phase!r} index {micro_batch_index} lacks a pair"
                )
            start_row, end_row = pair
            for row in pair:
                if row.diagnostic_step != diagnostic_step or row.rank != rank:
                    raise ValueError(
                        f"Micro-batch telemetry row identity disagrees at phase {extraction_phase!r} "
                        f"index {micro_batch_index}"
                    )
                if row.extraction_phase != extraction_phase:
                    raise ValueError(
                        f"Micro-batch telemetry phase order disagrees at row {cursor}: "
                        f"recorded={row.extraction_phase!r}, expected={extraction_phase!r}"
                    )
            if start_row.event.phase != "start" or end_row.event.phase != "end":
                raise ValueError(
                    f"Micro-batch telemetry phase {extraction_phase!r} index {micro_batch_index} "
                    "must contain an ordered start/end pair"
                )
            if (
                start_row.event.micro_batch_index != micro_batch_index
                or end_row.event.micro_batch_index != micro_batch_index
            ):
                raise ValueError(
                    f"Micro-batch telemetry phase {extraction_phase!r} has noncanonical micro-batch indices"
                )
            if (
                start_row.event.micro_batch_count != micro_batch_count
                or end_row.event.micro_batch_count != micro_batch_count
            ):
                raise ValueError(
                    f"Micro-batch telemetry phase {extraction_phase!r} carries inconsistent micro_batch_count"
                )
            _validate_micro_batch_event_pair(
                start_row.event,
                end_row.event,
                extraction_phase=extraction_phase,
                micro_batch_index=micro_batch_index,
            )
            end_events.append(end_row.event)
            cursor += 2
        padding_count = sum(event.is_padding for event in end_events)
        offload_count = sum(event.activation_offload for event in end_events)
        allocator_observations = _aggregate_micro_batch_allocator_observations(end_events)
        recomputed_phases.append(
            DiagnosticMicroBatchPhaseSummary(
                extraction_phase=extraction_phase,
                micro_batch_count=micro_batch_count,
                real_micro_batch_count=micro_batch_count - padding_count,
                padding_micro_batch_count=padding_count,
                activation_offload_micro_batch_count=offload_count,
                resident_micro_batch_count=micro_batch_count - offload_count,
                activation_offload_decision_seconds=sum(
                    event.activation_offload_decision_seconds for event in end_events
                ),
                offload_seconds=sum(event.offload_seconds for event in end_events),
                offload_path_seconds=sum(event.offload_path_seconds for event in end_events),
                saved_tensor_spilled_bytes=sum(event.pageable_saved_tensor_bytes for event in end_events),
                saved_tensor_resident_bytes=sum(event.saved_tensor_resident_bytes for event in end_events),
                zero_three_parameter_handle_count=sum(event.zero_three_parameter_handle_count for event in end_events),
                zero_three_parameter_handle_bytes=sum(event.zero_three_parameter_handle_bytes for event in end_events),
                **allocator_observations,
            )
        )
    if cursor != len(rows):
        raise ValueError(f"Micro-batch telemetry contains {len(rows) - cursor} unexpected trailing rows")
    if summary.phases != recomputed_phases:
        raise ValueError("Micro-batch telemetry summary does not equal the phase aggregates recomputed from JSONL")
    return MicroBatchTelemetryValidation(
        summary=summary,
        phase_timings_seconds=micro_batch_phase_timings_seconds([summary], diagnostic_step=diagnostic_step),
    )


def schedule_micro_batch_telemetry_uploads(
    attempt_dir: Path,
    *,
    diagnostic_step: int,
    rank: int,
    kl_enabled: bool,
    uploader: MicroBatchTelemetryUploader,
    em_enabled: bool = False,
) -> MicroBatchTelemetryValidation:
    validation = validate_micro_batch_telemetry_files(
        attempt_dir,
        diagnostic_step=diagnostic_step,
        rank=rank,
        kl_enabled=kl_enabled,
        em_enabled=em_enabled,
    )
    for relative_path in micro_batch_telemetry_relative_paths(rank):
        uploader.enqueue(
            attempt_dir / relative_path,
            relative_path,
            retain_local=True,
        )
    return validation


def bind_micro_batch_telemetry_uploads(
    attempt_dir: Path,
    *,
    rank: int,
    uploaded_objects: Sequence[UploadedObject],
) -> list[MicroBatchTelemetryArtifact]:
    expected_paths = micro_batch_telemetry_relative_paths(rank)
    uploaded_by_path: dict[str, UploadedObject] = {}
    for uploaded in uploaded_objects:
        if uploaded.local_relative_path not in expected_paths:
            continue
        if uploaded.local_relative_path in uploaded_by_path:
            raise ValueError(f"Duplicate uploaded telemetry result for {uploaded.local_relative_path!r}")
        uploaded_by_path[uploaded.local_relative_path] = uploaded
    if set(uploaded_by_path) != set(expected_paths):
        raise ValueError(
            "Verified upload results do not contain both micro-batch telemetry artifacts: "
            f"expected={list(expected_paths)}, observed={sorted(uploaded_by_path)}"
        )
    artifacts: list[MicroBatchTelemetryArtifact] = []
    for artifact_kind, relative_path in zip(("events", "summary"), expected_paths, strict=True):
        path = attempt_dir / relative_path
        if not path.is_file():
            raise FileNotFoundError(
                f"Verified micro-batch telemetry upload must retain its local canonical evidence: {path}"
            )
        uploaded = uploaded_by_path[relative_path]
        local_size = path.stat().st_size
        if uploaded.size_bytes != local_size:
            raise ValueError(
                f"Uploaded micro-batch telemetry size disagrees with retained local bytes for {relative_path!r}"
            )
        artifacts.append(
            MicroBatchTelemetryArtifact(
                rank=rank,
                artifact_kind=artifact_kind,
                local_relative_path=relative_path,
                s3_key=uploaded.s3_key,
                size_bytes=local_size,
            )
        )
    return artifacts


def micro_batch_phase_timings_seconds(
    summaries: Sequence[DiagnosticMicroBatchTelemetrySummary],
    *,
    diagnostic_step: int,
) -> dict[str, float]:
    ranks = [summary.rank for summary in summaries]
    if ranks != sorted(ranks) or len(ranks) != len(set(ranks)):
        raise ValueError("Micro-batch telemetry summaries must use unique canonical rank order")
    if len(summaries) == WORLD_SIZE and ranks != list(range(WORLD_SIZE)):
        raise ValueError("A complete micro-batch telemetry set must contain every rank")
    timings: dict[str, float] = {}
    for summary in summaries:
        if summary.diagnostic_step != diagnostic_step:
            raise ValueError(
                f"Micro-batch telemetry rank {summary.rank} step={summary.diagnostic_step}, expected {diagnostic_step}"
            )
        for phase in summary.phases:
            prefix = f"collector_rank_{summary.rank:02d}_{phase.extraction_phase}"
            timings[f"{prefix}_activation_offload_decision"] = phase.activation_offload_decision_seconds
            timings[f"{prefix}_offload"] = phase.offload_seconds
            timings[f"{prefix}_offload_path"] = phase.offload_path_seconds
    return timings


def validate_step_micro_batch_telemetry(
    step_dir: Path,
    summary: StepSummary,
    *,
    kl_enabled: bool,
    expected_activation_offload_headroom_bytes: int = ACTIVATION_OFFLOAD_HEADROOM_BYTES,
) -> dict[str, float]:
    attempt_dir = step_dir / f"attempt_{summary.attempt_id}"
    artifacts_by_path = {artifact.local_relative_path: artifact for artifact in summary.micro_batch_telemetry_artifacts}
    summaries: list[DiagnosticMicroBatchTelemetrySummary] = []
    for rank in range(WORLD_SIZE):
        validation = validate_micro_batch_telemetry_files(
            attempt_dir,
            diagnostic_step=summary.step,
            rank=rank,
            kl_enabled=kl_enabled,
            em_enabled=LABEL_EM in summary.readout_rates,
            require_cuda_allocator_measurements=True,
            expected_activation_offload_headroom_bytes=expected_activation_offload_headroom_bytes,
        )
        summaries.append(validation.summary)
        for relative_path in micro_batch_telemetry_relative_paths(rank):
            artifact = artifacts_by_path[relative_path]
            path = attempt_dir / relative_path
            if path.stat().st_size != artifact.size_bytes:
                raise ValueError(f"Micro-batch telemetry size disagrees with StepSummary for {relative_path!r}")
    expected_timings = micro_batch_phase_timings_seconds(summaries, diagnostic_step=summary.step)
    recorded_telemetry_keys = {key for key in summary.phase_timings_seconds if key.startswith("collector_rank_")}
    if recorded_telemetry_keys != set(expected_timings):
        raise ValueError(
            "StepSummary collector phase timing keys disagree with telemetry: "
            f"recorded={sorted(recorded_telemetry_keys)}, expected={sorted(expected_timings)}"
        )
    for key, expected_value in expected_timings.items():
        recorded_value = summary.phase_timings_seconds[key]
        if not math.isclose(recorded_value, expected_value, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"StepSummary phase timing {key!r}={recorded_value}, recomputed={expected_value}")
    return expected_timings


def _require_cuda_allocator_measurements(
    rows: Sequence[DiagnosticMicroBatchTelemetryRow],
    *,
    expected_activation_offload_headroom_bytes: int,
) -> None:
    required_fields = (
        "activation_spill_target_bytes",
        "activation_offload_token_threshold",
        "cuda_allocator_backend",
        "activation_offload_headroom_bytes",
        "cuda_free_bytes_at_start",
        "cuda_allocator_reserved_bytes_at_start",
        "cuda_allocator_active_bytes_at_start",
        "cuda_allocator_reusable_bytes_at_start",
        "cuda_effective_available_bytes_at_start",
        "cuda_resident_budget_bytes_at_start",
        "cuda_allocator_active_bytes_peak_since_reset_at_start",
        "cuda_allocator_active_bytes_observed_max",
        "cuda_effective_available_bytes_observed_min",
        "cuda_allocator_observation_count",
    )
    for row_index, row in enumerate(rows):
        missing_fields = [field_name for field_name in required_fields if getattr(row.event, field_name) is None]
        if missing_fields:
            raise ValueError(
                "Strict step micro-batch telemetry requires CUDA allocator measurements and a token threshold "
                f"for every event: row={row_index}, phase={row.event.phase!r}, missing={missing_fields}"
            )
        if row.event.activation_offload_headroom_bytes != expected_activation_offload_headroom_bytes:
            raise ValueError(
                "Strict step micro-batch telemetry requires activation_offload_headroom_bytes="
                f"{expected_activation_offload_headroom_bytes}: row={row_index}, phase={row.event.phase!r}, "
                f"recorded={row.event.activation_offload_headroom_bytes}"
            )
        if row.event.phase == "end" and row.event.cuda_allocator_active_bytes_peak_since_reset_at_end is None:
            raise ValueError(
                "Strict step micro-batch telemetry requires the end-of-micro-batch CUDA allocator peak: "
                f"row={row_index}, phase={row.event.phase!r}"
            )


def _aggregate_micro_batch_allocator_observations(
    events: Sequence[MicroBatchEvent],
) -> dict[str, int | None]:
    observed = [
        (
            event.cuda_allocator_active_bytes_peak_since_reset_at_end,
            event.cuda_allocator_active_bytes_observed_max,
            event.cuda_effective_available_bytes_observed_min,
            event.cuda_allocator_observation_count,
        )
        for event in events
    ]
    if all(all(value is None for value in values) for values in observed):
        return {
            "cuda_allocator_active_bytes_peak_since_reset_max": None,
            "cuda_allocator_active_bytes_observed_max": None,
            "cuda_effective_available_bytes_observed_min": None,
            "cuda_allocator_observation_count": None,
        }
    if any(any(value is None for value in values) for values in observed):
        raise ValueError("Micro-batch phase cannot mix present and absent CUDA allocator execution observations")
    end_peaks = [
        _require_int_value(values[0], "cuda_allocator_active_bytes_peak_since_reset_at_end") for values in observed
    ]
    active_maxima = [_require_int_value(values[1], "cuda_allocator_active_bytes_observed_max") for values in observed]
    available_minima = [
        _require_int_value(values[2], "cuda_effective_available_bytes_observed_min") for values in observed
    ]
    observation_counts = [_require_int_value(values[3], "cuda_allocator_observation_count") for values in observed]
    return {
        "cuda_allocator_active_bytes_peak_since_reset_max": max(end_peaks),
        "cuda_allocator_active_bytes_observed_max": max(active_maxima),
        "cuda_effective_available_bytes_observed_min": min(available_minima),
        "cuda_allocator_observation_count": sum(observation_counts),
    }


def _validate_micro_batch_event_pair(
    start: MicroBatchEvent,
    end: MicroBatchEvent,
    *,
    extraction_phase: str,
    micro_batch_index: int,
) -> None:
    decision_fields = (
        "micro_batch_count",
        "input_positions",
        "sequence_indices",
        "rectangular_token_count",
        "completion_token_count",
        "is_padding",
        "activation_offload",
        "activation_spill_target_bytes",
        "activation_offload_token_threshold",
        "activation_offload_decision_seconds",
        "cuda_allocator_backend",
        "activation_offload_headroom_bytes",
        "cuda_free_bytes_at_start",
        "cuda_allocator_reserved_bytes_at_start",
        "cuda_allocator_active_bytes_at_start",
        "cuda_allocator_reusable_bytes_at_start",
        "cuda_effective_available_bytes_at_start",
        "cuda_resident_budget_bytes_at_start",
        "cuda_allocator_active_bytes_peak_since_reset_at_start",
        "estimated_graph_bytes",
    )
    for field_name in decision_fields:
        if getattr(start, field_name) != getattr(end, field_name):
            raise ValueError(
                f"Micro-batch telemetry phase {extraction_phase!r} index {micro_batch_index} "
                f"changed decision field {field_name!r}"
            )


def build_parameter_schema(model: torch.nn.Module) -> ParameterSchema:
    parameters: list[ParameterEntry] = []
    normalized_to_raw: dict[str, str] = {}
    offset = 0
    for raw_name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        normalized_name = normalize_parameter_name(raw_name)
        if normalized_name in normalized_to_raw:
            colliding_raw_name = normalized_to_raw[normalized_name]
            raise ValueError(
                "Trainable parameter names collide after stripping leading wrapper prefixes: "
                f"{colliding_raw_name!r} and {raw_name!r} -> {normalized_name!r}"
            )
        normalized_to_raw[normalized_name] = raw_name
        numel = parameter.numel()
        parameters.append(
            ParameterEntry(
                parameter_name=normalized_name,
                layer_name=_lora_layer_name(normalized_name),
                shape=list(parameter.shape),
                numel=numel,
                offset=offset,
            )
        )
        offset += numel
    if not parameters:
        raise ValueError("Model has no trainable parameters")
    return ParameterSchema(
        parameters=parameters,
        total_numel=offset,
        dtype="bfloat16",
        format=ARCHIVE_FORMAT,
    )


def flatten_grads(grads: dict[str, torch.Tensor], schema: ParameterSchema) -> torch.Tensor:
    normalized_grads = _normalize_named_tensors(grads)
    expected_names = set(schema.parameter_names)
    actual_names = set(normalized_grads)
    if actual_names != expected_names:
        raise ValueError(
            "Gradient names do not match parameter schema: "
            f"missing={sorted(expected_names - actual_names)}, unexpected={sorted(actual_names - expected_names)}"
        )
    ordered_grads: list[torch.Tensor] = []
    for parameter_name, shape in zip(schema.parameter_names, schema.shapes, strict=True):
        gradient = normalized_grads[parameter_name]
        if list(gradient.shape) != shape:
            raise ValueError(
                f"Gradient shape for {parameter_name!r} does not match schema: {list(gradient.shape)} != {shape}"
            )
        ordered_grads.append(gradient)
    devices = {gradient.device for gradient in ordered_grads}
    dtypes = {gradient.dtype for gradient in ordered_grads}
    if len(devices) != 1 or len(dtypes) != 1:
        raise ValueError(f"All gradients must share one device and dtype, got devices={devices}, dtypes={dtypes}")
    flat, _packed_shapes = pack(ordered_grads, "*")
    if flat.numel() != schema.total_numel:
        raise RuntimeError(f"Packed gradient has {flat.numel()} values, expected {schema.total_numel}")
    return flat.contiguous()


def unflatten(flat: torch.Tensor, schema: ParameterSchema) -> dict[str, torch.Tensor]:
    if flat.ndim != 1:
        raise ValueError(f"Flat gradient must be one-dimensional, got shape {list(flat.shape)}")
    if flat.numel() != schema.total_numel:
        raise ValueError(f"Flat gradient has {flat.numel()} values, expected {schema.total_numel}")
    tensors = unpack(flat, [torch.Size(shape) for shape in schema.shapes], "*")
    return dict(zip(schema.parameter_names, tensors, strict=True))


class MmapShardCapture:
    def __init__(
        self,
        *,
        population: str,
        gradient_kind: str,
        total_numel: int,
    ) -> None:
        self.population = population
        self.gradient_kind = gradient_kind
        self.total_numel = total_numel
        self._rows: dict[int, torch.Tensor] = {}
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def mapped_row_count(self) -> int:
        return len(self._rows)

    @property
    def mapped_logical_bytes(self) -> int:
        return sum(row.numel() * row.element_size() for row in self._rows.values())

    def ordered_rows(self, sequence_indices: Sequence[int]) -> list[torch.Tensor]:
        if self._closed:
            raise RuntimeError("Cannot read from a closed mmap shard capture")
        if len(set(sequence_indices)) != len(sequence_indices):
            raise ValueError(f"Requested mmap shard sequence indices must be unique, got {list(sequence_indices)}")
        expected_indices = set(sequence_indices)
        actual_indices = set(self._rows)
        if actual_indices != expected_indices:
            raise ValueError(
                "Mmap shard capture does not exactly cover the requested sequence indices: "
                f"missing={sorted(expected_indices - actual_indices)}, "
                f"unexpected={sorted(actual_indices - expected_indices)}"
            )
        return [self._rows[sequence_index] for sequence_index in sequence_indices]

    def close(self) -> None:
        self._rows.clear()
        self._closed = True

    def _record(self, *, population: str, gradient_kind: str, sequence_index: int, path: Path) -> None:
        if self._closed:
            raise RuntimeError("Cannot record a shard in a closed mmap capture")
        if (population, gradient_kind) != (self.population, self.gradient_kind):
            return
        if sequence_index in self._rows:
            raise ValueError(f"Duplicate mmap shard capture sequence_index={sequence_index}")
        mapped = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(mapped, torch.Tensor):
            raise TypeError(f"Mapped gradient shard must contain a tensor, got {type(mapped)} at {path}")
        if mapped.device.type != "cpu" or mapped.dtype != torch.bfloat16:
            raise TypeError(
                f"Mapped gradient shard must be CPU bf16, got device={mapped.device}, dtype={mapped.dtype} at {path}"
            )
        if mapped.requires_grad:
            raise ValueError(f"Mapped gradient shard must be detached: {path}")
        if mapped.ndim != 1 or mapped.numel() != self.total_numel:
            raise ValueError(
                f"Mapped gradient shard must have shape [{self.total_numel}], got {list(mapped.shape)} at {path}"
            )
        expected_storage_bytes = self.total_numel * mapped.element_size()
        if mapped.untyped_storage().nbytes() != expected_storage_bytes:
            raise ValueError(
                f"Mapped gradient shard backing storage has {mapped.untyped_storage().nbytes()} bytes, "
                f"expected {expected_storage_bytes}: {path}"
            )
        self._rows[sequence_index] = mapped


class StepArchive:
    def __init__(
        self,
        root: Path,
        step: int,
        attempt_id: str,
        rank: int,
        schema: ParameterSchema,
        *,
        gradient_storage: GradientStorage = "full",
        scratch_root: Path | None = None,
        scratch_limit_bytes: int | None = None,
    ) -> None:
        if step < 0:
            raise ValueError(f"step must be nonnegative, got {step}")
        _validate_attempt_id(attempt_id)
        if rank < 0 or rank >= WORLD_SIZE:
            raise ValueError(f"rank must be in [0, {WORLD_SIZE}), got {rank}")
        if gradient_storage not in {"full", "sketches", "sketches_and_aggregates"}:
            raise ValueError(f"Unsupported gradient storage policy: {gradient_storage}")
        if gradient_storage != "full" and (scratch_root is None or scratch_limit_bytes is None):
            raise ValueError("Sketch storage requires a local scratch root and per-rank quota")
        self.gradient_storage = gradient_storage
        self._scratch: GradientScratch | None = None
        self.root = root
        self.step = step
        self.attempt_id = attempt_id
        self.rank = rank
        self.schema = schema
        self.step_dir = root / step_dir_name(step)
        self.attempt_dir = self.step_dir / _attempt_dir_name(attempt_id)
        if not self.attempt_dir.is_dir():
            raise FileNotFoundError(f"Attempt directory does not exist: {self.attempt_dir}")
        self.rank_dir = self.attempt_dir / f"rank_{rank:02d}"
        if not self.rank_dir.is_dir():
            raise FileNotFoundError(
                f"Rank {rank} must initialize its resolved attempt before opening the archive: {self.rank_dir}"
            )
        self._rows: list[ShardManifestRow] = []
        self._row_keys: set[tuple[str, str, int]] = set()
        self._active_mmap_capture: MmapShardCapture | None = None
        self._write_or_validate_parameter_metadata()
        if gradient_storage != "full":
            assert scratch_root is not None and scratch_limit_bytes is not None
            self._scratch = GradientScratch(scratch_root, archive_root=root, rank=rank, limit_bytes=scratch_limit_bytes)

    @contextmanager
    def capture_mmap_shards(
        self,
        *,
        population: str,
        gradient_kind: str,
    ) -> Iterator[MmapShardCapture]:
        archive_key = (population, gradient_kind)
        if archive_key not in _SUPPORTED_ARCHIVES:
            raise ValueError(f"Unsupported population and gradient kind combination: {archive_key}")
        if self._active_mmap_capture is not None:
            raise RuntimeError("StepArchive does not support nested mmap shard captures")
        capture = MmapShardCapture(
            population=population,
            gradient_kind=gradient_kind,
            total_numel=self.schema.total_numel,
        )
        self._active_mmap_capture = capture
        try:
            yield capture
        finally:
            self._active_mmap_capture = None
            capture.close()
            if self._scratch is not None:
                self._scratch.clear()

    def write_shard(
        self,
        flat_bf16: torch.Tensor,
        row: ShardManifestRow,
    ) -> Path | None:
        population = row.population
        gradient_kind = row.gradient_kind
        sequence_index = row.sequence_index
        archive_key = (population, gradient_kind)
        if archive_key not in _SUPPORTED_ARCHIVES:
            raise ValueError(f"Unsupported population and gradient kind combination: {archive_key}")
        if sequence_index < 0 or sequence_index >= rows_per_rank(population, row.rollout_id) * WORLD_SIZE:
            raise ValueError(
                f"sequence_index for {archive_key} must be in [0, {rows_per_rank(population, row.rollout_id) * WORLD_SIZE}), "
                f"got {sequence_index}"
            )
        expected_owner_rank = _expected_owner_rank(population, sequence_index, row.rollout_id)
        if self.rank != expected_owner_rank:
            raise ValueError(
                f"sequence_index={sequence_index} for population {population!r} belongs to "
                f"rank {expected_owner_rank}, not rank {self.rank}"
            )
        row_key = (population, gradient_kind, sequence_index)
        if row_key in self._row_keys:
            raise ValueError(f"Duplicate gradient shard row {row_key} on rank {self.rank}")
        if flat_bf16.ndim != 1 or flat_bf16.numel() != self.schema.total_numel:
            raise ValueError(f"Flat gradient must have shape [{self.schema.total_numel}], got {list(flat_bf16.shape)}")
        expected_relative_path = self._gradient_relative_path(population, gradient_kind, sequence_index)
        self._validate_row_identity(row, expected_relative_path)
        if self.gradient_storage != "full":
            stored_row = type(row).model_validate(
                {
                    **row.model_dump(),
                    "gradient_format": "srht_bf16_v1",
                    "gradient_relative_path": (f"rank_{self.rank:02d}/sketches/{gradient_kind}_{population}.pt"),
                    "gradient_container_row": sequence_index - self.rank * rows_per_rank(population, row.rollout_id),
                    "gradient_size_bytes": 0,
                }
            )
            capture = self._active_mmap_capture
            if capture is not None and (population, gradient_kind) == (capture.population, capture.gradient_kind):
                assert self._scratch is not None
                scratch_path = self._scratch.write(flat_bf16.detach().to(device="cpu", dtype=torch.bfloat16))
                capture._record(
                    population=population,
                    gradient_kind=gradient_kind,
                    sequence_index=sequence_index,
                    path=scratch_path,
                )
            self._rows.append(stored_row)
            self._row_keys.add(row_key)
            return None
        gradient_path = self.attempt_dir / expected_relative_path
        if gradient_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing gradient shard: {gradient_path}")
        gradient_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = gradient_path.with_name(f".{gradient_path.name}.rank_{self.rank:02d}.{uuid.uuid4().hex}.tmp")
        stored_gradient = flat_bf16.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        expected_storage_bytes = stored_gradient.numel() * stored_gradient.element_size()
        if stored_gradient.untyped_storage().nbytes() != expected_storage_bytes:
            stored_gradient = stored_gradient.clone()
        if stored_gradient.untyped_storage().nbytes() != expected_storage_bytes:
            raise RuntimeError(
                f"Stored gradient backing storage has {stored_gradient.untyped_storage().nbytes()} bytes, "
                f"expected {expected_storage_bytes}"
            )
        try:
            torch.save(stored_gradient, temporary_path)
            size_bytes = temporary_path.stat().st_size
            if row.gradient_size_bytes not in (0, size_bytes):
                raise ValueError(
                    f"Manifest size for {expected_relative_path} is {row.gradient_size_bytes}, "
                    f"actual size is {size_bytes}"
                )
            os.replace(temporary_path, gradient_path)
        finally:
            temporary_path.unlink(missing_ok=True)
        stored_row = type(row).model_validate(
            {
                **row.model_dump(),
                "gradient_size_bytes": size_bytes,
            }
        )
        self._rows.append(stored_row)
        self._row_keys.add(row_key)
        if self._active_mmap_capture is not None:
            self._active_mmap_capture._record(
                population=population,
                gradient_kind=gradient_kind,
                sequence_index=sequence_index,
                path=gradient_path,
            )
        return gradient_path

    def finalize_sketch_manifest_rows(self, container_sizes: Mapping[str, int]) -> None:
        if self.gradient_storage == "full":
            return
        expected_paths = {row.gradient_relative_path for row in self._rows}
        if set(container_sizes) != expected_paths or any(size <= 0 for size in container_sizes.values()):
            raise ValueError("Sketch container sizes must cover every stored row with positive sizes")
        self._rows = [
            type(row).model_validate(
                {**row.model_dump(), "gradient_size_bytes": container_sizes[row.gradient_relative_path]}
            )
            for row in self._rows
        ]

    def cleanup_scratch(self) -> None:
        if self._active_mmap_capture is not None:
            self._active_mmap_capture.close()
            self._active_mmap_capture = None
        if self._scratch is not None:
            self._scratch.close()
            self._scratch = None

    def complete_micro_batch(
        self,
        *,
        population: str,
        gradient_kind: str,
        micro_batch_index: int,
        micro_batch_count: int,
        is_padding: bool,
        local_error: BaseException | None,
    ) -> None:
        del is_padding
        archive_key = (population, gradient_kind)
        if archive_key not in _SUPPORTED_ARCHIVES:
            raise ValueError(f"Unsupported population and gradient kind combination: {archive_key}")
        if micro_batch_count <= 0:
            raise ValueError(f"micro_batch_count must be positive, got {micro_batch_count}")
        if micro_batch_index < 0 or micro_batch_index >= micro_batch_count:
            raise ValueError(f"micro_batch_index must be in [0, {micro_batch_count}), got {micro_batch_index}")
        if local_error is not None:
            raise local_error

    def prepare_extraction(
        self,
        *,
        population: str,
        gradient_kind: str,
        micro_batch_count: int,
        local_error: BaseException | None,
    ) -> None:
        archive_key = (population, gradient_kind)
        if archive_key not in _SUPPORTED_ARCHIVES:
            raise ValueError(f"Unsupported population and gradient kind combination: {archive_key}")
        if micro_batch_count <= 0:
            raise ValueError(f"micro_batch_count must be positive, got {micro_batch_count}")
        if local_error is not None:
            raise local_error

    def rank_manifest_rows(self) -> list[ShardManifestRow]:
        return sorted(
            self._rows,
            key=lambda row: (row.population, row.gradient_kind, row.sequence_index),
        )

    def _gradient_relative_path(self, population: str, gradient_kind: str, sequence_index: int) -> Path:
        return Path(f"rank_{self.rank:02d}") / gradient_kind / population / f"gradient_{sequence_index:06d}.pt"

    def _validate_row_identity(
        self,
        row: ShardManifestRow,
        expected_relative_path: Path,
    ) -> None:
        expected_values: dict[str, object] = {
            "rank": self.rank,
            "gradient_dtype": GRADIENT_DTYPE,
            "gradient_format": ARCHIVE_FORMAT,
            "gradient_parameter_metadata_relative_path": "parameters.json",
            "gradient_relative_path": expected_relative_path.as_posix(),
        }
        row_values = row.model_dump()
        mismatches = {
            key: (expected_value, row_values[key])
            for key, expected_value in expected_values.items()
            if row_values[key] != expected_value
        }
        if mismatches:
            raise ValueError(f"Shard manifest row identity does not match archive path: {mismatches}")

    def _write_or_validate_parameter_metadata(self) -> None:
        metadata_path = self.attempt_dir / "parameters.json"
        expected_text = _parameter_metadata_text(self.schema)
        if self.rank == 0:
            publish_parameter_metadata(self.attempt_dir, self.schema)
            return
        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Rank 0 must publish canonical parameters.json before rank {self.rank} opens its archive: "
                f"{metadata_path}"
            )
        if metadata_path.read_text(encoding="utf-8") != expected_text:
            raise ValueError(f"Rank {self.rank} parameter schema disagrees with canonical metadata: {metadata_path}")


def publish_parameter_metadata(attempt_dir: Path, schema: ParameterSchema) -> None:
    if not attempt_dir.is_dir():
        raise FileNotFoundError(f"Attempt directory does not exist: {attempt_dir}")
    metadata_path = attempt_dir / "parameters.json"
    expected_text = _parameter_metadata_text(schema)
    if metadata_path.exists():
        if metadata_path.read_text(encoding="utf-8") != expected_text:
            raise ValueError(f"Existing parameter metadata disagrees with rank-0 schema: {metadata_path}")
        return
    _atomic_write_text(metadata_path, expected_text, owner="rank_00")


def _prepare_step_for_new_attempt(step_dir: Path, step: int) -> None:
    marker_paths = sorted(step_dir.glob("*.flag"))
    if marker_paths:
        raise FileExistsError(f"Refusing to initialize a new attempt with existing step markers: {marker_paths}")
    _resume_durable_preparation_directory(step_dir, step)
    _resume_prepared_publication_quarantine(step_dir, step)
    _resume_staged_publication_quarantine(step_dir, step)
    _validate_completed_publication_quarantines(step_dir, step)
    present_paths = _present_incomplete_publication_paths(step_dir)
    if present_paths:
        _stage_publication_quarantine(step_dir, step, present_paths)
        _resume_prepared_publication_quarantine(step_dir, step)
        _resume_staged_publication_quarantine(step_dir, step)
        _validate_completed_publication_quarantines(step_dir, step)
    remaining_paths = _present_incomplete_publication_paths(step_dir)
    if remaining_paths:
        raise FileExistsError(
            f"Incomplete publication artifacts appeared during quarantine: {[path.name for path in remaining_paths]}"
        )


def _resume_durable_preparation_directory(step_dir: Path, step: int) -> None:
    preparation_paths: list[tuple[Path, re.Match[str]]] = []
    malformed_paths: list[Path] = []
    for path in sorted(step_dir.iterdir()):
        if not (path.name.startswith(".incomplete_publication_") and path.name.endswith(".tmp")):
            continue
        match = _QUARANTINE_PREPARATION_PATTERN.fullmatch(path.name)
        if match is None or path.is_symlink() or not path.is_dir():
            malformed_paths.append(path)
            continue
        preparation_paths.append((path, match))
    if malformed_paths:
        raise ValueError(f"Malformed durable publication preparation paths: {malformed_paths}")
    if len(preparation_paths) > 1:
        raise FileExistsError(
            "Multiple durable publication preparation directories are ambiguous: "
            f"{[path for path, _match in preparation_paths]}"
        )
    if not preparation_paths:
        return
    preparation_path, match = preparation_paths[0]
    if preparation_path.stat().st_dev != step_dir.stat().st_dev:
        raise ValueError(f"Durable publication preparation must be on the step filesystem: {preparation_path}")
    fixed_preparation_path = step_dir / _QUARANTINE_PREPARATION_NAME
    staging_path = step_dir / _QUARANTINE_STAGING_NAME
    conflicting_paths = [path for path in (fixed_preparation_path, staging_path) if _path_entry_exists(path)]
    if conflicting_paths:
        raise FileExistsError(
            f"Durable publication preparation conflicts with active quarantine state: {conflicting_paths}"
        )
    actual_names = {path.name for path in preparation_path.iterdir()}
    inventory_path = preparation_path / _QUARANTINE_INVENTORY_NAME
    if not actual_names:
        artifact_paths = _present_incomplete_publication_paths(step_dir)
        if not artifact_paths:
            raise FileNotFoundError(
                f"Empty durable publication preparation has no source artifacts to recover: {preparation_path}"
            )
        inventory = _build_publication_quarantine_inventory(
            step,
            artifact_paths,
            quarantine_id=match.group(1),
        )
        _write_publication_quarantine_inventory(preparation_path, inventory)
        actual_names = {path.name for path in preparation_path.iterdir()}
    else:
        if not _path_entry_exists(inventory_path):
            raise ValueError(f"Durable publication preparation is missing canonical inventory: {preparation_path}")
        inventory = _load_publication_quarantine_inventory(preparation_path, step)
    if inventory.quarantine_id != match.group(1):
        raise ValueError(
            f"Durable preparation directory ID disagrees with inventory: "
            f"{match.group(1)!r} != {inventory.quarantine_id!r}"
        )
    if actual_names != {_QUARANTINE_INVENTORY_NAME}:
        raise ValueError(
            f"Durable publication preparation directory has unexpected entries: "
            f"{sorted(actual_names - {_QUARANTINE_INVENTORY_NAME})}"
        )
    for artifact in inventory.artifacts:
        _validate_quarantined_artifact(step_dir / artifact.relative_path, artifact)
    final_path = step_dir / _quarantine_dir_name(inventory.quarantine_id)
    if _path_entry_exists(final_path):
        raise FileExistsError(f"Durable publication preparation final destination already exists: {final_path}")
    os.rename(preparation_path, fixed_preparation_path)
    _fsync_directory(step_dir)


def _stage_publication_quarantine(step_dir: Path, step: int, artifact_paths: list[Path]) -> None:
    preparation_dir = step_dir / _QUARANTINE_PREPARATION_NAME
    staging_dir = step_dir / _QUARANTINE_STAGING_NAME
    if _path_entry_exists(preparation_dir):
        raise FileExistsError(f"Publication quarantine preparation path already exists: {preparation_dir}")
    if _path_entry_exists(staging_dir):
        raise FileExistsError(f"Publication quarantine staging path already exists: {staging_dir}")
    inventory = _build_publication_quarantine_inventory(step, artifact_paths)
    preparation_dir.mkdir(parents=False, exist_ok=False)
    _write_publication_quarantine_inventory(preparation_dir, inventory)


def _build_publication_quarantine_inventory(
    step: int,
    artifact_paths: list[Path],
    *,
    quarantine_id: str | None = None,
) -> PublicationQuarantineInventory:
    return PublicationQuarantineInventory(
        step=step,
        quarantine_id=_new_transaction_id() if quarantine_id is None else quarantine_id,
        reason="incomplete_step_publication",
        artifacts=[
            PublicationQuarantineArtifact(
                relative_path=path.name,
                size_bytes=_regular_file_size(path),
            )
            for path in artifact_paths
        ],
    )


def _write_publication_quarantine_inventory(
    quarantine_dir: Path,
    inventory: PublicationQuarantineInventory,
) -> None:
    inventory_path = quarantine_dir / _QUARANTINE_INVENTORY_NAME
    if _path_entry_exists(inventory_path):
        raise FileExistsError(f"Publication quarantine inventory already exists: {inventory_path}")
    temporary_path = quarantine_dir.parent / (
        f".{quarantine_dir.name}.{_QUARANTINE_INVENTORY_NAME}.rank_00.{uuid.uuid4().hex}.pending"
    )
    try:
        with temporary_path.open("xb") as handle:
            handle.write(_publication_quarantine_inventory_text(inventory).encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, inventory_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    _fsync_directory(quarantine_dir)


def _resume_prepared_publication_quarantine(step_dir: Path, step: int) -> None:
    preparation_dir = step_dir / _QUARANTINE_PREPARATION_NAME
    if not _path_entry_exists(preparation_dir):
        return
    if preparation_dir.is_symlink() or not preparation_dir.is_dir():
        raise ValueError(f"Publication quarantine preparation path must be a directory: {preparation_dir}")
    actual_names = {path.name for path in preparation_dir.iterdir()}
    inventory_path = preparation_dir / _QUARANTINE_INVENTORY_NAME
    if not _path_entry_exists(inventory_path):
        if actual_names:
            raise ValueError(
                f"Inventory-less publication quarantine preparation directory has unexpected entries: "
                f"{sorted(actual_names)}"
            )
        artifact_paths = _present_incomplete_publication_paths(step_dir)
        if not artifact_paths:
            raise FileNotFoundError(
                f"Inventory-less publication quarantine has no source artifacts to recover: {preparation_dir}"
            )
        inventory = _build_publication_quarantine_inventory(step, artifact_paths)
        _write_publication_quarantine_inventory(preparation_dir, inventory)
        actual_names = {path.name for path in preparation_dir.iterdir()}
    else:
        inventory = _load_publication_quarantine_inventory(preparation_dir, step)
    if actual_names != {_QUARANTINE_INVENTORY_NAME}:
        raise ValueError(
            f"Publication quarantine preparation directory has unexpected entries: "
            f"{sorted(actual_names - {_QUARANTINE_INVENTORY_NAME})}"
        )
    for artifact in inventory.artifacts:
        _validate_quarantined_artifact(step_dir / artifact.relative_path, artifact)
    staging_dir = step_dir / _QUARANTINE_STAGING_NAME
    if _path_entry_exists(staging_dir):
        raise FileExistsError(f"Publication quarantine staging path already exists: {staging_dir}")
    os.rename(preparation_dir, staging_dir)
    _fsync_directory(step_dir)


def _resume_staged_publication_quarantine(step_dir: Path, step: int) -> None:
    staging_dir = step_dir / _QUARANTINE_STAGING_NAME
    if not _path_entry_exists(staging_dir):
        return
    if staging_dir.is_symlink() or not staging_dir.is_dir():
        raise ValueError(f"Publication quarantine staging path must be a directory: {staging_dir}")
    inventory = _load_publication_quarantine_inventory(staging_dir, step)
    expected_names = {
        _QUARANTINE_INVENTORY_NAME,
        *(artifact.relative_path for artifact in inventory.artifacts),
    }
    actual_names = {path.name for path in staging_dir.iterdir()}
    if not actual_names.issubset(expected_names):
        raise ValueError(
            f"Publication quarantine staging directory has unexpected entries: {sorted(actual_names - expected_names)}"
        )
    for artifact in inventory.artifacts:
        source_path = step_dir / artifact.relative_path
        destination_path = staging_dir / artifact.relative_path
        source_exists = _path_entry_exists(source_path)
        destination_exists = _path_entry_exists(destination_path)
        if source_exists == destination_exists:
            raise FileExistsError(
                "Publication quarantine requires exactly one source or destination for "
                f"{artifact.relative_path!r}, got source_exists={source_exists}, "
                f"destination_exists={destination_exists}"
            )
        if source_exists:
            _validate_quarantined_artifact(source_path, artifact)
            os.rename(source_path, destination_path)
            _fsync_directory(staging_dir)
            _fsync_directory(step_dir)
        _validate_quarantined_artifact(destination_path, artifact)
    _fsync_directory(staging_dir)
    _fsync_directory(step_dir)
    quarantine_dir = step_dir / _quarantine_dir_name(inventory.quarantine_id)
    if _path_entry_exists(quarantine_dir):
        raise FileExistsError(f"Publication quarantine destination already exists: {quarantine_dir}")
    os.rename(staging_dir, quarantine_dir)
    _fsync_directory(step_dir)


def _validate_completed_publication_quarantines(step_dir: Path, step: int) -> None:
    for path in sorted(step_dir.iterdir()):
        if not path.name.startswith("incomplete_publication_"):
            continue
        match = _QUARANTINE_DIR_PATTERN.fullmatch(path.name)
        if match is None or path.is_symlink() or not path.is_dir():
            raise ValueError(f"Malformed publication quarantine directory: {path}")
        inventory = _load_publication_quarantine_inventory(path, step)
        if inventory.quarantine_id != match.group(1):
            raise ValueError(
                f"Publication quarantine directory ID disagrees with inventory: {path.name!r} "
                f"!= {inventory.quarantine_id!r}"
            )
        expected_names = {
            _QUARANTINE_INVENTORY_NAME,
            *(artifact.relative_path for artifact in inventory.artifacts),
        }
        actual_names = {candidate.name for candidate in path.iterdir()}
        if actual_names != expected_names:
            raise ValueError(
                f"Publication quarantine contents disagree with inventory: "
                f"missing={sorted(expected_names - actual_names)}, unexpected={sorted(actual_names - expected_names)}"
            )
        for artifact in inventory.artifacts:
            _validate_quarantined_artifact(path / artifact.relative_path, artifact)
        _fsync_directory(path)
    _fsync_directory(step_dir)


def _load_publication_quarantine_inventory(
    quarantine_dir: Path,
    step: int,
) -> PublicationQuarantineInventory:
    inventory_path = quarantine_dir / _QUARANTINE_INVENTORY_NAME
    _regular_file_size(inventory_path)
    try:
        inventory = PublicationQuarantineInventory.model_validate_json(inventory_path.read_bytes())
    except Exception as error:
        raise ValueError(f"Invalid publication quarantine inventory: {inventory_path}") from error
    canonical_bytes = _publication_quarantine_inventory_text(inventory).encode("utf-8")
    if inventory_path.read_bytes() != canonical_bytes:
        raise ValueError(f"Publication quarantine inventory is not canonically serialized: {inventory_path}")
    if inventory.step != step:
        raise ValueError(f"Publication quarantine inventory step must be {step}, got {inventory.step}")
    return inventory


def _publication_quarantine_inventory_text(
    inventory: PublicationQuarantineInventory,
) -> str:
    return (
        json.dumps(
            inventory.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )


def _present_incomplete_publication_paths(step_dir: Path) -> list[Path]:
    return [
        step_dir / relative_path
        for relative_path in _INCOMPLETE_PUBLICATION_RELATIVE_PATHS
        if _path_entry_exists(step_dir / relative_path)
    ]


def _validate_quarantined_artifact(path: Path, artifact: PublicationQuarantineArtifact) -> None:
    actual_size = _regular_file_size(path)
    if actual_size != artifact.size_bytes:
        raise ValueError(
            f"Quarantined artifact size mismatch for {artifact.relative_path}: "
            f"inventory={artifact.size_bytes}, actual={actual_size}"
        )


def _regular_file_size(path: Path) -> int:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Publication quarantine artifact must be a regular file: {path}")
    return path.stat().st_size


@contextmanager
def _rank_zero_initialization_claim(step_dir: Path) -> Iterator[None]:
    directory_fd = os.open(
        step_dir,
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
    )
    acquired = False
    try:
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise FileExistsError(f"Another rank-0 attempt initialization is in progress: {step_dir}") from None
        acquired = True
        yield
    finally:
        if acquired:
            fcntl.flock(directory_fd, fcntl.LOCK_UN)
        os.close(directory_fd)


def _initialize_rank_zero_attempt(step_dir: Path, step: int) -> str:
    _prepare_step_for_new_attempt(step_dir, step)
    ignored_attempt_ids: list[str] = []
    for path in step_dir.iterdir():
        match = _ATTEMPT_DIR_PATTERN.fullmatch(path.name)
        if not path.is_dir() or not path.name.startswith("attempt_"):
            continue
        if match is None:
            raise ValueError(f"Malformed gradient attempt directory basename: {path.name!r}")
        ignored_attempt_ids.append(match.group(1))
    ignored_attempt_ids.sort()
    attempt_id = _new_transaction_id()
    attempt_dir = step_dir / _attempt_dir_name(attempt_id)
    attempt_dir.mkdir(parents=False, exist_ok=False)
    (attempt_dir / "rank_00").mkdir(parents=False, exist_ok=False)
    metadata = AttemptMetadata(
        attempt_id=attempt_id,
        initialized_at_utc=datetime.now(UTC).isoformat(),
        ignored_attempts=[
            IgnoredAttempt(attempt_id=ignored_attempt_id, reason="incomplete_attempt")
            for ignored_attempt_id in ignored_attempt_ids
        ],
    )
    _atomic_write_text(
        attempt_dir / "attempt_metadata.json",
        json.dumps(metadata.model_dump(mode="json"), indent=2, sort_keys=True, allow_nan=False) + "\n",
        owner="rank_00",
    )
    _fsync_directory(attempt_dir)
    _fsync_directory(step_dir)
    return attempt_id


def initialize_attempt(step_dir: Path, rank: int, attempt_id: str | None) -> str:
    if rank < 0 or rank >= WORLD_SIZE:
        raise ValueError(f"rank must be in [0, {WORLD_SIZE}), got {rank}")
    step_match = _STEP_DIR_PATTERN.fullmatch(step_dir.name)
    if step_match is None:
        raise ValueError(f"Step directory must use six-digit step_<t> naming, got {step_dir}")
    if rank != 0:
        if attempt_id is None:
            raise ValueError("Nonzero ranks must receive the resolved attempt ID from rank 0")
        _validate_attempt_id(attempt_id)
        attempt_dir = step_dir / _attempt_dir_name(attempt_id)
        if not attempt_dir.is_dir():
            raise FileNotFoundError(f"Rank 0 has not created the resolved attempt directory: {attempt_dir}")
        (attempt_dir / f"rank_{rank:02d}").mkdir(parents=False, exist_ok=False)
        return attempt_id
    if attempt_id is not None:
        raise ValueError("Rank 0 must pass attempt_id=None and create a fresh attempt")
    step_dir.mkdir(parents=True, exist_ok=True)
    with _rank_zero_initialization_claim(step_dir):
        return _initialize_rank_zero_attempt(step_dir, int(step_match.group(1)))


def write_canonical_manifest(
    step_dir: Path,
    attempt_id: str,
    gathered_rows: list[list[ShardManifestRow]],
    summary: StepSummary,
) -> None:
    _validate_attempt_id(attempt_id)
    step_match = _STEP_DIR_PATTERN.fullmatch(step_dir.name)
    if step_match is None:
        raise ValueError(f"Step directory must use six-digit step_<t> naming, got {step_dir}")
    step = int(step_match.group(1))
    conflicting_marker_paths = sorted(step_dir.glob("*.flag"))
    if conflicting_marker_paths:
        raise FileExistsError(f"Refusing canonical publication with existing step markers: {conflicting_marker_paths}")
    attempt_dir = step_dir / _attempt_dir_name(attempt_id)
    if not attempt_dir.is_dir():
        raise FileNotFoundError(f"Attempt directory does not exist: {attempt_dir}")
    manifest_path = step_dir / "manifest.jsonl"
    summary_path = step_dir / "summary.json"
    if len(gathered_rows) != WORLD_SIZE:
        raise ValueError(f"Expected gathered rows from {WORLD_SIZE} ranks, got {len(gathered_rows)}")
    rows = [row for rank_rows in gathered_rows for row in rank_rows]
    if summary.gradient_storage == "sketches" and any(step_dir.glob("grad_p_readout_*.pt")):
        raise ValueError("Sketch-only publication must not contain raw aggregate gradients")
    _validate_canonical_rows(
        attempt_dir=attempt_dir,
        gathered_rows=gathered_rows,
        rows=rows,
        gradient_storage=summary.gradient_storage,
        em_enabled=LABEL_EM in summary.readout_rates,
    )
    _validate_canonical_summary(summary=summary, step=step, attempt_id=attempt_id)
    validate_step_micro_batch_telemetry(
        step_dir,
        summary,
        kl_enabled=summary.kl_raw_sgd_projection is not None,
    )
    _validate_parameter_metadata_file(attempt_dir / "parameters.json")
    manifest_text = "".join(
        json.dumps(
            row.model_dump(mode="json", exclude_none=True),
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
        for row in sorted(rows, key=_canonical_row_sort_key)
    )
    summary_payload = summary.model_dump(mode="json")
    if summary.kl_raw_sgd_projection is None:
        del summary_payload["kl_raw_sgd_projection"]
    summary_text = json.dumps(summary_payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    manifest_exists = manifest_path.exists()
    summary_exists = summary_path.exists()
    if manifest_exists:
        _require_existing_canonical_text(manifest_path, manifest_text)
    if summary_exists:
        _require_existing_canonical_text(summary_path, summary_text)
    temporary_paths: list[Path] = []
    try:
        summary_temporary_path = None
        if not summary_exists:
            summary_temporary_path = _write_temporary_text(summary_path, summary_text, owner="rank_00")
            temporary_paths.append(summary_temporary_path)
        manifest_temporary_path = None
        if not manifest_exists:
            manifest_temporary_path = _write_temporary_text(manifest_path, manifest_text, owner="rank_00")
            temporary_paths.append(manifest_temporary_path)
        if summary_temporary_path is not None:
            os.replace(summary_temporary_path, summary_path)
        if manifest_temporary_path is not None:
            os.replace(manifest_temporary_path, manifest_path)
    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)
    _require_existing_canonical_text(summary_path, summary_text)
    _require_existing_canonical_text(manifest_path, manifest_text)
    _fsync_directory(step_dir)
    _publish_step_complete_marker(step_dir)


def _validate_canonical_rows(
    attempt_dir: Path,
    gathered_rows: list[list[ShardManifestRow]],
    rows: list[ShardManifestRow],
    gradient_storage: GradientStorage,
    em_enabled: bool = False,
) -> None:
    run_ids = {row.rollout_id.split("|", maxsplit=1)[0] for row in rows}
    if len(run_ids) != 1:
        raise ValueError("canonical gradient rows must belong to exactly one run")
    run_id = next(iter(run_ids))
    paths: set[str] = set()
    locations: set[tuple[str, int | None]] = set()
    container_sizes: dict[str, int] = {}
    indices_by_archive: dict[tuple[str, str], set[int]] = {key: set() for key in _SUPPORTED_ARCHIVES}
    for expected_rank, rank_rows in enumerate(gathered_rows):
        for row in rank_rows:
            if row.rank != expected_rank:
                raise ValueError(
                    f"Gathered rank list {expected_rank} contains a row owned by rank {row.rank}: "
                    f"{row.gradient_relative_path}"
                )
            expected_path = (
                Path(f"rank_{row.rank:02d}")
                / row.gradient_kind
                / row.population
                / f"gradient_{row.sequence_index:06d}.pt"
            ).as_posix()
            if gradient_storage != "full":
                expected_path = f"rank_{row.rank:02d}/sketches/{row.gradient_kind}_{row.population}.pt"
                expected_container_row = row.sequence_index - row.rank * rows_per_rank(row.population, row.rollout_id)
                if row.gradient_format != "srht_bf16_v1" or row.gradient_container_row != expected_container_row:
                    raise ValueError("Canonical sketch row representation or container index is invalid")
            elif row.gradient_format != ARCHIVE_FORMAT or row.gradient_container_row is not None:
                raise ValueError("Canonical full-gradient row has sketch metadata")
            if row.gradient_relative_path != expected_path:
                raise ValueError(
                    f"Canonical row path does not match its rank/kind/population/index: "
                    f"{row.gradient_relative_path!r} != {expected_path!r}"
                )
            location = (row.gradient_relative_path, row.gradient_container_row)
            if location in locations:
                raise ValueError(f"Duplicate gradient shard path/container row in gathered rows: {location}")
            locations.add(location)
            paths.add(row.gradient_relative_path)
            previous_size = container_sizes.setdefault(row.gradient_relative_path, row.gradient_size_bytes)
            if previous_size != row.gradient_size_bytes:
                raise ValueError("Rows sharing a sketch container disagree on serialized size")
            archive_key = (row.population, row.gradient_kind)
            expected_owner_rank = _expected_owner_rank(row.population, row.sequence_index, row.rollout_id)
            if row.rank != expected_owner_rank:
                raise ValueError(
                    f"sequence_index={row.sequence_index} for population {row.population!r} belongs to "
                    f"rank {expected_owner_rank}, not rank {row.rank}"
                )
            if row.sequence_index in indices_by_archive[archive_key]:
                raise ValueError(f"Duplicate sequence_index={row.sequence_index} for archive {archive_key}")
            indices_by_archive[archive_key].add(row.sequence_index)
            if row.gradient_size_bytes <= 0:
                raise ValueError(f"Canonical row has a nonpositive shard size: {row.gradient_relative_path}")
            shard_path = attempt_dir / row.gradient_relative_path
            if shard_path.exists():
                actual_size = shard_path.stat().st_size
                if actual_size != row.gradient_size_bytes:
                    raise ValueError(
                        f"Gradient shard size mismatch for {row.gradient_relative_path}: "
                        f"manifest={row.gradient_size_bytes}, local={actual_size}"
                    )
    active_attempt_paths = {path.relative_to(attempt_dir).as_posix() for path in attempt_dir.rglob("gradient_*.pt")}
    # Shards are deleted one object at a time once their upload verifies, so at this point the surviving
    # set is legitimately any subset of the canonical rows — all, none, or whatever a retry or a failed
    # unlink left behind. Only a shard that is NOT a canonical row indicates a real disagreement; requiring
    # exact equality would abort publication over a single straggler with every gradient already in S3.
    unexpected_attempt_paths = active_attempt_paths - paths
    if unexpected_attempt_paths:
        raise ValueError(
            "Recursive active-attempt shard enumeration found shards outside the canonical rows: "
            f"unexpected={sorted(unexpected_attempt_paths)[:5]}"
        )
    for archive_key in _SUPPORTED_ARCHIVES:
        expected_count = rows_per_rank(archive_key[0], run_id) * WORLD_SIZE
        if archive_key[0] == POPULATION_EM_READOUT and not em_enabled:
            expected_count = 0
        expected_indices = set(range(expected_count))
        actual_indices = indices_by_archive[archive_key]
        if actual_indices != expected_indices:
            raise ValueError(
                f"Archive {archive_key} sequence indices are incomplete: "
                f"missing={sorted(expected_indices - actual_indices)[:5]}, "
                f"unexpected={sorted(actual_indices - expected_indices)[:5]}"
            )


def _validate_canonical_summary(summary: StepSummary, step: int, attempt_id: str) -> None:
    if summary.step != step:
        raise ValueError(f"Canonical summary step must be {step}, got {summary.step!r}")
    if summary.attempt_id != attempt_id:
        raise ValueError(f"Canonical summary attempt_id must be {attempt_id!r}, got {summary.attempt_id!r}")


def _parameter_metadata_text(schema: ParameterSchema) -> str:
    payload = ParameterMetadataFile(
        gradient_format=ARCHIVE_FORMAT,
        parameters=schema.parameters,
    )
    return json.dumps(payload.model_dump(mode="json"), indent=2, sort_keys=True, allow_nan=False) + "\n"


def _validate_parameter_metadata_file(path: Path) -> ParameterMetadataFile:
    if not path.is_file():
        raise FileNotFoundError(f"Canonical parameter metadata is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return ParameterMetadataFile.model_validate(payload)


def canonical_jsonl_bytes(rows: Sequence[BaseModel]) -> bytes:
    if not rows:
        raise ValueError("Canonical JSONL requires at least one row")
    return "".join(
        json.dumps(
            row.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
        for row in rows
    ).encode("utf-8")


def inspect_derived_artifact(path: Path) -> DerivedArtifactMetadata:
    if not path.is_file():
        raise FileNotFoundError(f"Derived artifact is missing: {path}")
    relative_path = path.name
    content_format = _derived_artifact_content_format(relative_path)
    file_size_bytes = path.stat().st_size
    if file_size_bytes <= 0:
        raise ValueError(f"Derived artifact must not be empty: {path}")
    if content_format == DERIVED_JSONL_CONTENT_FORMAT:
        payload = path.read_bytes()
        canonical_payload, row_count = _canonicalize_jsonl_payload(payload, path=path)
        if payload != canonical_payload:
            raise ValueError(f"Derived JSONL is not canonically serialized: {path}")
        return DerivedArtifactMetadata(
            relative_path=relative_path,
            content_format=content_format,
            file_size_bytes=file_size_bytes,
            row_count=row_count,
            tensor_shape=None,
        )
    tensor = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Derived tensor artifact must contain one tensor: {path}")
    if tensor.device.type != "cpu" or tensor.dtype != torch.bfloat16 or tensor.layout is not torch.strided:
        raise TypeError(
            f"Derived tensor artifact must be one CPU bfloat16 strided tensor, got "
            f"device={tensor.device}, dtype={tensor.dtype}, layout={tensor.layout}: {path}"
        )
    if tensor.requires_grad or tensor.ndim != 1 or tensor.numel() <= 0:
        raise ValueError(f"Derived tensor artifact must be detached, nonempty, and one-dimensional: {path}")
    return DerivedArtifactMetadata(
        relative_path=relative_path,
        content_format=content_format,
        file_size_bytes=file_size_bytes,
        row_count=None,
        tensor_shape=list(tensor.shape),
    )


def validate_derived_artifacts(
    step_dir: Path,
    recorded: Sequence[DerivedArtifactMetadata],
    *,
    gradient_storage: GradientStorage = "full",
    em_enabled: bool = False,
) -> None:
    if [artifact.relative_path for artifact in recorded] != list(
        derived_artifact_relative_paths(gradient_storage, em_enabled=em_enabled)
    ):
        raise ValueError("Recorded derived artifacts do not have the canonical path set and order")
    for artifact in recorded:
        if artifact.relative_path == "group_terms.jsonl" and artifact.row_count != WORLD_SIZE * len(
            EM_BEHAVIOR_LABELS if em_enabled else LIVE_BEHAVIOR_LABELS
        ):
            raise ValueError("Group terms do not match the enabled behavior labels")
        actual = inspect_derived_artifact(step_dir / artifact.relative_path)
        if actual != artifact:
            raise ValueError(
                f"Derived artifact structure changed after metadata capture: {artifact.relative_path}; "
                f"recorded={artifact.model_dump()}, actual={actual.model_dump()}"
            )


def _canonicalize_jsonl_payload(payload: bytes, *, path: Path) -> tuple[bytes, int]:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"Derived JSONL is not valid UTF-8: {path}") from error
    if not text.endswith("\n"):
        raise ValueError(f"Derived JSONL must end with one line feed: {path}")
    lines = text.splitlines()
    if not lines or any(not line for line in lines):
        raise ValueError(f"Derived JSONL must contain nonempty rows: {path}")
    parsed_rows: list[dict[str, object]] = []
    for row_index, line in enumerate(lines):
        try:
            value = json.loads(line, parse_constant=_reject_nonfinite_json_constant)
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError(f"Derived JSONL row {row_index} is invalid: {path}") from error
        if not isinstance(value, dict):
            raise TypeError(f"Derived JSONL row {row_index} must be an object: {path}")
        parsed_rows.append(value)
    canonical_payload = "".join(
        json.dumps(
            row,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
        for row in parsed_rows
    ).encode("utf-8")
    return canonical_payload, len(parsed_rows)


def _reject_nonfinite_json_constant(value: str) -> None:
    raise ValueError(f"Nonfinite JSON constant is forbidden: {value}")


def _derived_artifact_content_format(
    relative_path: str,
) -> Literal["canonical_jsonl_v1", "tensor_bfloat16_le_v1"]:
    if relative_path not in ALL_DERIVED_ARTIFACT_PATHS:
        raise ValueError(f"Unsupported derived artifact path: {relative_path!r}")
    if relative_path.endswith(".jsonl"):
        return DERIVED_JSONL_CONTENT_FORMAT
    return DERIVED_TENSOR_CONTENT_FORMAT


def _derived_jsonl_row_count(relative_path: str) -> tuple[int, ...]:
    if relative_path == "readout_probability_weights_emergent_misalignment.jsonl":
        return (EM_READOUT_ROWS,)
    if relative_path.startswith("readout_probability_weights_") or relative_path == "readout_q_values.jsonl":
        return (576, 1152, 2304)
    if relative_path == "train_q_values.jsonl":
        return (TRAIN_ROWS_PER_STEP,)
    if relative_path == "group_terms.jsonl":
        return (WORLD_SIZE * len(LIVE_BEHAVIOR_LABELS), WORLD_SIZE * len(EM_BEHAVIOR_LABELS))
    return ()


def normalize_parameter_name(parameter_name: str) -> str:
    normalized_name = parameter_name
    while normalized_name.startswith(("module.", "_orig_mod.")):
        for prefix in ("module.", "_orig_mod."):
            if normalized_name.startswith(prefix):
                normalized_name = normalized_name.removeprefix(prefix)
                break
    if not normalized_name:
        raise ValueError(f"Parameter name contains only wrapper prefixes: {parameter_name!r}")
    return normalized_name


def _normalize_named_tensors(
    tensors: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    normalized: dict[str, torch.Tensor] = {}
    raw_name_by_normalized: dict[str, str] = {}
    for raw_name, tensor in tensors.items():
        normalized_name = normalize_parameter_name(raw_name)
        if normalized_name in raw_name_by_normalized:
            colliding_raw_name = raw_name_by_normalized[normalized_name]
            raise ValueError(
                "Gradient names collide after stripping leading wrapper prefixes: "
                f"{colliding_raw_name!r} and {raw_name!r} -> {normalized_name!r}"
            )
        normalized[normalized_name] = tensor
        raw_name_by_normalized[normalized_name] = raw_name
    return normalized


def _lora_layer_name(parameter_name: str) -> str:
    layer_name, separator, _suffix = parameter_name.partition(".lora_")
    if separator:
        return layer_name
    return parameter_name


def rows_per_rank(population: str, run_id: str = "") -> int:
    # Shard populations only (readout or train); no other population reaches the gradient archive.
    if population == POPULATION_EM_READOUT:
        return EM_READOUT_ROWS_PER_RANK
    return readout_rows_for_run(run_id) // WORLD_SIZE if population == POPULATION_READOUT else TRAIN_ROWS_PER_RANK


def _expected_owner_rank(population: str, sequence_index: int, run_id: str) -> int:
    return sequence_index // rows_per_rank(population, run_id)


def _require_standing_label_keys(field_name: str, values: Mapping[str, object]) -> None:
    observed_labels = tuple(label for label in EM_BEHAVIOR_LABELS if label in values)
    if set(observed_labels) != set(values):
        raise ValueError(f"{field_name} must contain supported behavior labels")
    if observed_labels not in {STANDING_LABELS, LIVE_BEHAVIOR_LABELS, EM_BEHAVIOR_LABELS}:
        raise ValueError(
            f"{field_name} must contain {STANDING_LABELS!r} or {LIVE_BEHAVIOR_LABELS!r}, got {observed_labels!r}"
        )


def _require_close(name: str, actual: float | None, expected: float) -> None:
    if actual is None or not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=0.0):
        raise ValueError(f"{name} must be {expected}, got {actual}")


def _require_int_value(value: int | None, field_name: str) -> int:
    if value is None:
        raise TypeError(f"{field_name} must be present")
    return value


def _validate_safe_relative_path(value: str, field_name: str) -> None:
    path = Path(value)
    if not value or path.is_absolute() or ".." in path.parts or value.startswith("/"):
        raise ValueError(f"{field_name} must be a safe relative path, got {value!r}")


def _relative_key_has_suffix(value: str, suffix: str) -> bool:
    return value == suffix or value.endswith(f"/{suffix}")


def _validate_attempt_id(attempt_id: str) -> None:
    if _ATTEMPT_ID_PATTERN.fullmatch(attempt_id) is None:
        raise ValueError(f"Invalid gradient archive attempt ID: {attempt_id!r}")


def _attempt_dir_name(attempt_id: str) -> str:
    _validate_attempt_id(attempt_id)
    return f"attempt_{attempt_id}"


def _quarantine_dir_name(quarantine_id: str) -> str:
    if _ATTEMPT_ID_PATTERN.fullmatch(quarantine_id) is None:
        raise ValueError(f"Invalid publication quarantine ID: {quarantine_id!r}")
    return f"incomplete_publication_{quarantine_id}"


def _new_transaction_id() -> str:
    return f"{datetime.now(UTC):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:8]}"


def _path_entry_exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def write_text_without_overwrite(path: Path, payload: str) -> None:
    """Create-only, fsynced text publication; a retry with the same text passes, anything else raises."""
    if path.exists():
        _require_existing_canonical_text(path, payload)
        return
    _link_without_overwrite(
        path,
        _write_temporary_text(path, payload, owner=str(os.getpid())),
        lambda: _require_existing_canonical_text(path, payload),
    )


def write_tensor_without_overwrite(path: Path, tensor: torch.Tensor) -> None:
    """Create-only, fsynced tensor publication; a retry with an equal tensor passes, anything else raises."""
    canonical = tensor.detach().cpu()
    if path.exists():
        _require_existing_equal_tensor(path, canonical)
        return
    _link_without_overwrite(
        path,
        _write_temporary_tensor(path, canonical, owner=str(os.getpid())),
        lambda: _require_existing_equal_tensor(path, canonical),
    )


def write_readout_gradient_directions(
    step_dir: Path,
    directions: Mapping[str, torch.Tensor],
    *,
    gradient_storage: GradientStorage,
) -> None:
    if gradient_storage == "sketches":
        return
    for label, reference in directions.items():
        # The cast is lossless: diagnostic directions are rounded to BF16 before all contractions.
        write_tensor_without_overwrite(
            step_dir / f"grad_p_readout_{label}.pt",
            reference.to(torch.bfloat16).cpu(),
        )


def _link_without_overwrite(path: Path, temporary_path: Path, on_existing: Callable[[], None]) -> None:
    # Hard-linking the temporary file is the create-only step: a loser of the race lands in FileExistsError and
    # ``on_existing`` decides whether the winner's content is acceptable.
    try:
        os.link(temporary_path, path)
        linked = True
    except FileExistsError:
        linked = False
    finally:
        temporary_path.unlink(missing_ok=True)
    if not linked:
        on_existing()
    _fsync_directory(path.parent)


def _write_temporary_tensor(path: Path, tensor: torch.Tensor, owner: str) -> Path:
    return _write_temporary_file(path, owner, lambda handle: torch.save(tensor, handle))


def _require_existing_equal_tensor(path: Path, canonical: torch.Tensor) -> None:
    existing = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(existing, torch.Tensor) or not torch.equal(existing, canonical):
        raise FileExistsError(f"Existing canonical tensor disagrees with retry payload: {path}")


def _atomic_write_text(path: Path, text: str, owner: str) -> None:
    temporary_path = _write_temporary_text(path, text, owner)
    try:
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_temporary_text(path: Path, text: str, owner: str) -> Path:
    return _write_temporary_file(path, owner, lambda handle: handle.write(text.encode("utf-8")))


def _write_temporary_file(path: Path, owner: str, write: Callable[[BinaryIO], object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{owner}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary_path.open("xb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return temporary_path


def _publish_step_complete_marker(step_dir: Path) -> None:
    conflicting_marker_paths = sorted(step_dir.glob("*.flag"))
    if conflicting_marker_paths:
        raise FileExistsError(f"Refusing publication with existing step markers: {conflicting_marker_paths}")
    marker_path = step_dir / STEP_COMPLETE_MARKER
    # Unlike the create-only writers above, identical bytes are not a retry here: a second publisher means two
    # attempts both believed they completed the step.
    temporary_path = _write_temporary_text(marker_path, "complete\n", owner="rank_00")
    try:
        os.link(temporary_path, marker_path)
    except FileExistsError:
        raise FileExistsError(f"Refusing to overwrite existing step completion marker: {marker_path}") from None
    finally:
        temporary_path.unlink(missing_ok=True)
    _fsync_directory(step_dir)


def _require_existing_canonical_text(path: Path, expected_text: str) -> None:
    if not path.is_file() or path.read_bytes() != expected_text.encode("utf-8"):
        raise FileExistsError(f"Existing canonical file disagrees with retry payload: {path}")


def _fsync_directory(path: Path) -> None:
    directory_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _canonical_row_sort_key(row: ShardManifestRow) -> tuple[str, str, int]:
    return row.population, row.gradient_kind, row.sequence_index
