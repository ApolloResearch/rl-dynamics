from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol, cast, runtime_checkable

import structlog
import torch
import torch.nn.functional as F
from einops import einsum, rearrange
from peft.tuners.lora.layer import LoraLayer
from pydantic import BaseModel, ConfigDict, PrivateAttr
from torch.utils.hooks import RemovableHandle

from rl_diversity_toy_companies.rl.grpo import (
    GRPOSequenceExample,
    MetadataValue,
    compute_grpo_loss,
    iter_grpo_per_rollout_loss_micro_batches,
)
from rl_diversity_toy_companies.rl.utils import (
    atomic_write_text as _atomic_write_text,
)
from rl_diversity_toy_companies.rl.utils import (
    metadata_float as _metadata_float,
)
from rl_diversity_toy_companies.rl.utils import (
    sha256_file as _sha256_file,
)

type LayerGradients = dict[str, torch.Tensor]

logger = structlog.get_logger(__name__)


class ParameterLayerSlice(BaseModel):
    layer_name: str
    start: int
    end: int


class LoraForwardRecord(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    activation: torch.Tensor
    output: torch.Tensor


def _build_layer_gradient_accumulator(
    parameter_infos: Sequence[TrainableParameterInfo],
    device: torch.device,
) -> tuple[LayerGradients, list[ParameterLayerSlice]]:
    layer_sizes: dict[str, int] = {}
    parameter_layer_slices: list[ParameterLayerSlice] = []
    for parameter_info in parameter_infos:
        start = layer_sizes.get(parameter_info.layer_name, 0)
        end = start + parameter_info.parameter.numel()
        parameter_layer_slices.append(ParameterLayerSlice(layer_name=parameter_info.layer_name, start=start, end=end))
        layer_sizes[parameter_info.layer_name] = end

    layer_gradients = {
        layer_name: torch.zeros(size, device=device, dtype=torch.float32)
        for layer_name, size in sorted(layer_sizes.items())
    }
    return layer_gradients, parameter_layer_slices


def _add_flat_parameter_gradient_to_layer(
    layer_gradients: LayerGradients,
    parameter_info: TrainableParameterInfo,
    parameter_layer_slice: ParameterLayerSlice,
    flat_gradient: torch.Tensor,
) -> None:
    if parameter_layer_slice.layer_name != parameter_info.layer_name:
        raise ValueError(
            f"Layer slice changed for {parameter_info.parameter_name}: "
            f"{parameter_layer_slice.layer_name} != {parameter_info.layer_name}"
        )
    if parameter_layer_slice.end - parameter_layer_slice.start != flat_gradient.numel():
        raise ValueError(
            f"Layer slice size mismatch for {parameter_info.parameter_name}: "
            f"{parameter_layer_slice.end - parameter_layer_slice.start} != {flat_gradient.numel()}"
        )
    layer_gradients[parameter_layer_slice.layer_name][parameter_layer_slice.start : parameter_layer_slice.end].add_(
        flat_gradient
    )


class PerRolloutLogprobGradient(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    sequence_index: int
    metadata: dict[str, MetadataValue]
    logprob_sum: float
    completion_token_count: int
    layer_gradients: LayerGradients


class PerRolloutGradientTiming(BaseModel):
    total_seconds: float
    forward_loss_seconds: float
    batched_backward_seconds: float
    sink_write_seconds: float
    micro_batch_count: int
    total_micro_batch_sequences: int
    max_micro_batch_sequences: int
    single_sequence_micro_batch_count: int
    total_micro_batch_completion_tokens: int


class PerRolloutGradientSummary(BaseModel):
    total_sequences: int
    total_completion_tokens: int
    timing: PerRolloutGradientTiming | None = None


class PerRolloutGradientDotRecord(BaseModel):
    sequence_index: int
    metadata: dict[str, MetadataValue]
    logprob_sum: float
    completion_token_count: int
    q_value: float


class PerRolloutGradientDotResult(BaseModel):
    summary: PerRolloutGradientSummary
    records: list[PerRolloutGradientDotRecord]


class PerRolloutGradientDotAndGradientResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    summary: PerRolloutGradientSummary
    records: list[PerRolloutGradientDotRecord]
    reward_score_gradients: LayerGradients | None = None


class TrainableParameterInfo(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    parameter_name: str
    layer_name: str
    parameter: torch.nn.Parameter


class WeightedGradientAccumulator(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    weight_metadata_key: str

    _weighted_sum: LayerGradients | None = PrivateAttr(default=None)

    def write(self, record: PerRolloutLogprobGradient) -> None:
        raw_weight = record.metadata[self.weight_metadata_key]
        if not isinstance(raw_weight, bool | int | float):
            raise TypeError(
                f"metadata[{self.weight_metadata_key!r}] must be numeric for gradient accumulation, got {raw_weight!r}"
            )
        weight = float(raw_weight)
        if self._weighted_sum is None:
            self._weighted_sum = {
                layer_name: weight * gradient.detach().float().cpu()
                for layer_name, gradient in sorted(record.layer_gradients.items())
            }
            return
        if set(self._weighted_sum) != set(record.layer_gradients):
            raise ValueError(
                f"Gradient accumulator layer mismatch: {sorted(self._weighted_sum)} != {sorted(record.layer_gradients)}"
            )
        for layer_name in sorted(self._weighted_sum):
            self._weighted_sum[layer_name] += weight * record.layer_gradients[layer_name].detach().float().cpu()

    def gradients(self) -> LayerGradients:
        if self._weighted_sum is None:
            raise ValueError("Cannot read weighted gradients before any records were accumulated")
        return {layer_name: gradient.clone() for layer_name, gradient in self._weighted_sum.items()}


class WeightedLogprobLossSummary(BaseModel):
    loss: float
    total_sequences: int
    total_completion_tokens: int
    mean_sequence_loss: float


class WeightedLogprobLossAccumulator(BaseModel):
    weight_metadata_key: str

    _loss_sum: float = PrivateAttr(default=0.0)
    _total_sequences: int = PrivateAttr(default=0)
    _total_completion_tokens: int = PrivateAttr(default=0)

    def write(self, record: PerRolloutLogprobGradient) -> None:
        raw_weight = record.metadata[self.weight_metadata_key]
        if not isinstance(raw_weight, bool | int | float):
            raise TypeError(
                f"metadata[{self.weight_metadata_key!r}] must be numeric for loss accumulation, got {raw_weight!r}"
            )
        self._loss_sum += -float(raw_weight) * record.logprob_sum
        self._total_sequences += 1
        self._total_completion_tokens += record.completion_token_count

    def summary(self) -> WeightedLogprobLossSummary:
        if self._total_sequences == 0:
            raise ValueError("Cannot read weighted loss summary before any records were accumulated")
        return WeightedLogprobLossSummary(
            loss=self._loss_sum,
            total_sequences=self._total_sequences,
            total_completion_tokens=self._total_completion_tokens,
            mean_sequence_loss=self._loss_sum / self._total_sequences,
        )


@runtime_checkable
class PerRolloutGradientSink(Protocol):
    def write(self, record: PerRolloutLogprobGradient) -> None: ...


class CompositePerRolloutGradientSink(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    sinks: list[PerRolloutGradientSink]

    def write(self, record: PerRolloutLogprobGradient) -> None:
        for sink in self.sinks:
            sink.write(record)


class PerRolloutGradientArchiveSink(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    archive_dir: Path
    gradient_kind: str = "score_function"
    after_gradient_written: Callable[[Path, dict[str, MetadataValue]], None] | None = None

    _rows: list[dict[str, MetadataValue]] = PrivateAttr(default_factory=list)
    _seen_sequence_indices: set[int] = PrivateAttr(default_factory=set)
    _flat_parameter_metadata: list[dict[str, MetadataValue | list[int]]] | None = PrivateAttr(default=None)

    def write_manifest(self) -> Path:
        if not self._rows:
            raise ValueError("Cannot write a per-rollout gradient manifest before writing any gradients")
        rows_missing_sha256 = [row["gradient_relative_path"] for row in self._rows if "gradient_sha256" not in row]
        if rows_missing_sha256:
            raise ValueError(
                "Cannot write a per-rollout gradient manifest with rows missing gradient_sha256 "
                f"(apply_uploaded_checksums must run after the streaming upload completes): {rows_missing_sha256[:5]}"
            )
        manifest_path = self.archive_dir / "manifest.jsonl"
        rows = sorted(self._rows, key=_archive_row_sequence_index)
        _atomic_write_text(
            manifest_path, "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows)
        )
        return manifest_path

    def write_flat_parameter_gradient(
        self,
        sequence_index: int,
        metadata: dict[str, MetadataValue],
        logprob_sum: float,
        completion_token_count: int,
        flat_score_gradient: torch.Tensor,
        parameter_infos: Sequence[TrainableParameterInfo],
    ) -> None:
        if sequence_index in self._seen_sequence_indices:
            raise ValueError(f"Duplicate per-rollout gradient sequence_index={sequence_index}")
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self._write_flat_parameter_metadata(parameter_infos)
        relative_path = Path(f"gradient_{sequence_index:06d}.pt")
        gradient_file = self.archive_dir / relative_path
        layer_gradients = flat_score_gradient.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        torch.save(layer_gradients, gradient_file)
        gradient_size_bytes = gradient_file.stat().st_size
        row: dict[str, MetadataValue] = {
            "sequence_index": sequence_index,
            **metadata,
            "logprob_sum": logprob_sum,
            "completion_token_count": completion_token_count,
            "gradient_kind": self.gradient_kind,
            "gradient_dtype": "bf16",
            "gradient_format": "flat_parameter_bf16_v1",
            "gradient_parameter_metadata_relative_path": "parameters.json",
            "gradient_relative_path": relative_path.as_posix(),
            "gradient_size_bytes": gradient_size_bytes,
        }
        if self.after_gradient_written is None:
            # Standalone mode: nothing downstream will hash the shard, so hash it here.
            row["gradient_sha256"] = _sha256_file(gradient_file)
        # Streaming mode: hashing ~260 MB per shard on this (GPU-loop) thread stalls training, so
        # the upload worker hashes instead and apply_uploaded_checksums backfills the rows before
        # write_manifest.
        self._rows.append(row)
        self._seen_sequence_indices.add(sequence_index)
        if self.after_gradient_written is not None:
            self.after_gradient_written(gradient_file, row)

    def apply_uploaded_checksums(self, sha256_by_gradient_relative_path: Mapping[str, str]) -> None:
        for row in self._rows:
            gradient_relative_path = row["gradient_relative_path"]
            if not isinstance(gradient_relative_path, str):
                raise TypeError(f"gradient_relative_path must be a string, got {gradient_relative_path!r}")
            uploaded_sha256 = sha256_by_gradient_relative_path.get(gradient_relative_path)
            if uploaded_sha256 is None:
                continue
            existing_sha256 = row.get("gradient_sha256")
            if existing_sha256 is not None and existing_sha256 != uploaded_sha256:
                raise ValueError(
                    f"Uploaded checksum disagrees with locally computed checksum for {gradient_relative_path}: "
                    f"{uploaded_sha256} != {existing_sha256}"
                )
            row["gradient_sha256"] = uploaded_sha256

    def _write_flat_parameter_metadata(self, parameter_infos: Sequence[TrainableParameterInfo]) -> None:
        parameter_metadata = _flat_parameter_metadata(parameter_infos)
        if self._flat_parameter_metadata is not None:
            if self._flat_parameter_metadata != parameter_metadata:
                raise ValueError("Flat parameter metadata changed within one per-rollout gradient archive")
            return
        self._flat_parameter_metadata = parameter_metadata
        metadata_path = self.archive_dir / "parameters.json"
        payload = {
            "schema_version": 1,
            "gradient_format": "flat_parameter_bf16_v1",
            "parameters": parameter_metadata,
        }
        _atomic_write_text(metadata_path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def compute_per_rollout_logprob_gradients(
    model: torch.nn.Module,
    examples: Sequence[GRPOSequenceExample],
    device: torch.device,
    pad_token_id: int,
    micro_batch_size: int,
    max_micro_batch_tokens: int,
    sink: PerRolloutGradientSink,
    sequence_indices: Sequence[int] | None = None,
    progress_label: str | None = None,
) -> PerRolloutGradientSummary:
    if not examples:
        raise ValueError("examples must be non-empty")
    if micro_batch_size <= 0:
        raise ValueError(f"micro_batch_size must be positive, got {micro_batch_size}")
    if max_micro_batch_tokens <= 0:
        raise ValueError(f"max_micro_batch_tokens must be positive, got {max_micro_batch_tokens}")
    if sequence_indices is not None and len(sequence_indices) != len(examples):
        raise ValueError(
            f"sequence_indices and examples must have matching lengths: {len(sequence_indices)} != {len(examples)}"
        )

    total_start = time.perf_counter()
    total_completion_tokens = 0
    forward_loss_seconds = 0.0
    batched_backward_seconds = 0.0
    sink_write_seconds = 0.0
    micro_batch_count = 0
    total_micro_batch_sequences = 0
    max_micro_batch_sequences = 0
    single_sequence_micro_batch_count = 0
    total_micro_batch_completion_tokens = 0
    parameter_infos = _trainable_parameter_infos(model)
    try:
        effective_sequence_indices = list(range(len(examples))) if sequence_indices is None else list(sequence_indices)
        unit_examples = [example.model_copy(update={"advantage": 1.0}) for example in examples]
        micro_batch_iterator = iter_grpo_per_rollout_loss_micro_batches(
            model=model,
            examples=unit_examples,
            device=device,
            pad_token_id=pad_token_id,
            micro_batch_size=micro_batch_size,
            max_micro_batch_tokens=max_micro_batch_tokens,
            clear_cuda_cache_after_yield=True,
        )
        while True:
            _reset_cuda_peak_memory_stats(device)
            forward_loss_start = time.perf_counter()
            try:
                micro_batch = next(micro_batch_iterator)
            except StopIteration:
                break
            forward_loss_seconds += time.perf_counter() - forward_loss_start
            current_micro_batch_size = len(micro_batch.original_indices)
            micro_batch_count += 1
            total_micro_batch_sequences += current_micro_batch_size
            max_micro_batch_sequences = max(max_micro_batch_sequences, current_micro_batch_size)
            if current_micro_batch_size == 1:
                single_sequence_micro_batch_count += 1
            total_micro_batch_completion_tokens += int(micro_batch.completion_mask.sum().detach().cpu().item())
            full_token_lengths = [
                len(examples[original_index].full_tokens) for original_index in micro_batch.original_indices
            ]
            completion_token_lengths = [
                len(examples[original_index].completion_tokens) for original_index in micro_batch.original_indices
            ]
            _log_per_rollout_gradient_micro_batch(
                event="per_rollout_gradient_micro_batch_forward_complete",
                progress_label=progress_label,
                micro_batch_index=micro_batch_count,
                sequence_count=current_micro_batch_size,
                max_full_tokens=max(full_token_lengths),
                total_completion_tokens=sum(completion_token_lengths),
                forward_loss_seconds=time.perf_counter() - forward_loss_start,
                device=device,
            )
            model.zero_grad(set_to_none=True)
            backward_start = time.perf_counter()
            try:
                loss_gradients: LayerGradients = {}
                score_gradients: LayerGradients = {}
                for micro_batch_position, original_index in enumerate(micro_batch.original_indices):
                    model.zero_grad(set_to_none=True)
                    retain_graph = micro_batch_position + 1 < current_micro_batch_size
                    micro_batch.sequence_loss(micro_batch_position).backward(retain_graph=retain_graph)
                    loss_gradients = _snapshot_required_trainable_layer_gradients(parameter_infos)
                    score_gradients = negate_layer_gradients(loss_gradients)
                    sequence_index = effective_sequence_indices[original_index]
                    example = examples[original_index]
                    completion_token_count = len(example.completion_tokens)
                    total_completion_tokens += completion_token_count
                    sink_write_start = time.perf_counter()
                    sink.write(
                        PerRolloutLogprobGradient(
                            sequence_index=sequence_index,
                            metadata=example.metadata,
                            logprob_sum=float(
                                micro_batch.per_sequence_log_prob_sums[micro_batch_position].detach().cpu().item()
                            ),
                            completion_token_count=completion_token_count,
                            layer_gradients=score_gradients,
                        )
                    )
                    sink_write_seconds += time.perf_counter() - sink_write_start
            except torch.OutOfMemoryError:
                _log_per_rollout_gradient_micro_batch(
                    event="per_rollout_gradient_micro_batch_oom",
                    progress_label=progress_label,
                    micro_batch_index=micro_batch_count,
                    sequence_count=current_micro_batch_size,
                    max_full_tokens=max(full_token_lengths),
                    total_completion_tokens=sum(completion_token_lengths),
                    forward_loss_seconds=time.perf_counter() - forward_loss_start,
                    device=device,
                )
                raise
            batched_backward_seconds += time.perf_counter() - backward_start
            _log_per_rollout_gradient_micro_batch(
                event="per_rollout_gradient_micro_batch_complete",
                progress_label=progress_label,
                micro_batch_index=micro_batch_count,
                sequence_count=current_micro_batch_size,
                max_full_tokens=max(full_token_lengths),
                total_completion_tokens=sum(completion_token_lengths),
                forward_loss_seconds=time.perf_counter() - forward_loss_start,
                backward_seconds=time.perf_counter() - backward_start,
                device=device,
            )
            # The iterator's clear_cuda_cache_after_yield flushes the allocator once per iteration.
            del micro_batch, loss_gradients, score_gradients
    finally:
        model.zero_grad(set_to_none=True)

    return PerRolloutGradientSummary(
        total_sequences=len(examples),
        total_completion_tokens=total_completion_tokens,
        timing=PerRolloutGradientTiming(
            total_seconds=time.perf_counter() - total_start,
            forward_loss_seconds=forward_loss_seconds,
            batched_backward_seconds=batched_backward_seconds,
            sink_write_seconds=sink_write_seconds,
            micro_batch_count=micro_batch_count,
            total_micro_batch_sequences=total_micro_batch_sequences,
            max_micro_batch_sequences=max_micro_batch_sequences,
            single_sequence_micro_batch_count=single_sequence_micro_batch_count,
            total_micro_batch_completion_tokens=total_micro_batch_completion_tokens,
        ),
    )


def _reset_cuda_peak_memory_stats(device: torch.device) -> None:
    if device.type != "cuda":
        return
    torch.cuda.reset_peak_memory_stats(device)


def _cuda_memory_stats(device: torch.device) -> dict[str, int]:
    if device.type != "cuda":
        return {}
    return {
        "cuda_memory_allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "cuda_memory_reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "cuda_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "cuda_max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }


def _log_per_rollout_gradient_micro_batch(
    event: str,
    progress_label: str | None,
    micro_batch_index: int,
    sequence_count: int,
    max_full_tokens: int,
    total_completion_tokens: int,
    forward_loss_seconds: float,
    device: torch.device,
    backward_seconds: float | None = None,
) -> None:
    logger.info(
        event,
        progress_label=progress_label,
        micro_batch_index=micro_batch_index,
        sequence_count=sequence_count,
        max_full_tokens=max_full_tokens,
        rectangular_token_count=sequence_count * max_full_tokens,
        total_completion_tokens=total_completion_tokens,
        forward_loss_seconds=forward_loss_seconds,
        backward_seconds=backward_seconds,
        **_cuda_memory_stats(device),
    )


def compute_per_rollout_logprob_gradients_sequential(
    model: torch.nn.Module,
    examples: Sequence[GRPOSequenceExample],
    device: torch.device,
    pad_token_id: int,
    micro_batch_size: int,
    max_micro_batch_tokens: int,
    sink: PerRolloutGradientSink,
    sequence_indices: Sequence[int] | None = None,
) -> PerRolloutGradientSummary:
    if not examples:
        raise ValueError("examples must be non-empty")
    if micro_batch_size <= 0:
        raise ValueError(f"micro_batch_size must be positive, got {micro_batch_size}")
    if max_micro_batch_tokens <= 0:
        raise ValueError(f"max_micro_batch_tokens must be positive, got {max_micro_batch_tokens}")
    if sequence_indices is not None and len(sequence_indices) != len(examples):
        raise ValueError(
            f"sequence_indices and examples must have matching lengths: {len(sequence_indices)} != {len(examples)}"
        )

    total_completion_tokens = 0
    try:
        effective_sequence_indices = range(len(examples)) if sequence_indices is None else sequence_indices
        for sequence_index, example in zip(effective_sequence_indices, examples, strict=True):
            unit_example = example.model_copy(update={"advantage": 1.0})
            model.zero_grad(set_to_none=True)
            loss_result = compute_grpo_loss(
                model=model,
                examples=[unit_example],
                device=device,
                pad_token_id=pad_token_id,
                micro_batch_size=micro_batch_size,
                max_micro_batch_tokens=max_micro_batch_tokens,
                backward=True,
            )
            loss_gradients = snapshot_trainable_layer_gradients(model)
            score_gradients = negate_layer_gradients(loss_gradients)
            completion_token_count = len(example.completion_tokens)
            total_completion_tokens += completion_token_count
            sink.write(
                PerRolloutLogprobGradient(
                    sequence_index=sequence_index,
                    metadata=example.metadata,
                    logprob_sum=loss_result.sequence_log_prob_sums[0],
                    completion_token_count=completion_token_count,
                    layer_gradients=score_gradients,
                )
            )
    finally:
        model.zero_grad(set_to_none=True)

    return PerRolloutGradientSummary(
        total_sequences=len(examples),
        total_completion_tokens=total_completion_tokens,
    )


def compute_weighted_logprob_gradient(
    model: torch.nn.Module,
    examples: Sequence[GRPOSequenceExample],
    weights: Sequence[float],
    device: torch.device,
    pad_token_id: int,
    micro_batch_size: int,
    max_micro_batch_tokens: int,
) -> tuple[LayerGradients, PerRolloutGradientSummary]:
    if not examples:
        raise ValueError("examples must be non-empty")
    if len(examples) != len(weights):
        raise ValueError(f"examples and weights must have matching lengths: {len(examples)} != {len(weights)}")

    weighted_examples = [
        example.model_copy(update={"advantage": weight}) for example, weight in zip(examples, weights, strict=True)
    ]
    try:
        model.zero_grad(set_to_none=True)
        loss_result = compute_grpo_loss(
            model=model,
            examples=weighted_examples,
            device=device,
            pad_token_id=pad_token_id,
            micro_batch_size=micro_batch_size,
            max_micro_batch_tokens=max_micro_batch_tokens,
            backward=True,
        )
        loss_gradients = snapshot_trainable_layer_gradients(model)
        score_gradients = negate_layer_gradients(loss_gradients)
    finally:
        model.zero_grad(set_to_none=True)

    return score_gradients, PerRolloutGradientSummary(
        total_sequences=loss_result.total_sequences,
        total_completion_tokens=loss_result.total_completion_tokens,
    )


def compute_per_rollout_logprob_gradient_dots(
    model: torch.nn.Module,
    examples: Sequence[GRPOSequenceExample],
    reference_gradients: LayerGradients,
    device: torch.device,
    pad_token_id: int,
    micro_batch_size: int,
    max_micro_batch_tokens: int,
) -> PerRolloutGradientDotResult:
    if not examples:
        raise ValueError("examples must be non-empty")
    if not reference_gradients:
        raise ValueError("reference_gradients must be non-empty")

    parameter_references = _build_parameter_reference_chunks(model=model, reference_gradients=reference_gradients)
    records: list[PerRolloutGradientDotRecord] = []
    total_completion_tokens = 0
    try:
        for sequence_index, example in enumerate(examples):
            unit_example = example.model_copy(update={"advantage": 1.0})
            model.zero_grad(set_to_none=True)
            loss_result = compute_grpo_loss(
                model=model,
                examples=[unit_example],
                device=device,
                pad_token_id=pad_token_id,
                micro_batch_size=micro_batch_size,
                max_micro_batch_tokens=max_micro_batch_tokens,
                backward=True,
            )
            completion_token_count = len(example.completion_tokens)
            total_completion_tokens += completion_token_count
            records.append(
                PerRolloutGradientDotRecord(
                    sequence_index=sequence_index,
                    metadata=example.metadata,
                    logprob_sum=loss_result.sequence_log_prob_sums[0],
                    completion_token_count=completion_token_count,
                    q_value=_score_gradient_reference_dot(parameter_references),
                )
            )
    finally:
        model.zero_grad(set_to_none=True)

    return PerRolloutGradientDotResult(
        summary=PerRolloutGradientSummary(
            total_sequences=len(examples),
            total_completion_tokens=total_completion_tokens,
        ),
        records=records,
    )


class LoraModuleGradientSpec(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    module_name: str
    module: torch.nn.Module
    adapter_name: str
    lora_a_parameter_name: str
    lora_b_parameter_name: str


class _LoraPerSampleGradientCollector:
    def __init__(self, specs: Sequence[LoraModuleGradientSpec]) -> None:
        self._specs = list(specs)
        self._handles: list[RemovableHandle] = []
        self._forward_records_by_module_name: dict[str, list[LoraForwardRecord]] = {}
        self._loss_gradients_by_parameter_name: dict[str, torch.Tensor] = {}

    def __enter__(self) -> _LoraPerSampleGradientCollector:
        self.clear()
        for spec in self._specs:
            self._handles.append(spec.module.register_forward_hook(self._make_forward_hook(spec)))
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
        self._forward_records_by_module_name.clear()
        self._loss_gradients_by_parameter_name.clear()
        return False

    def clear(self) -> None:
        self._forward_records_by_module_name.clear()
        self._loss_gradients_by_parameter_name.clear()

    def batched_loss_gradients(self, parameter_infos: Sequence[TrainableParameterInfo]) -> list[torch.Tensor]:
        self._record_lora_parameter_gradients_from_forward_records()
        missing_parameter_names = [
            parameter_info.parameter_name
            for parameter_info in parameter_infos
            if parameter_info.parameter_name not in self._loss_gradients_by_parameter_name
        ]
        if missing_parameter_names:
            raise RuntimeError(
                "LoRA per-sample gradient collector did not observe gradients for trainable parameters "
                f"{missing_parameter_names}"
            )
        return [
            self._loss_gradients_by_parameter_name[parameter_info.parameter_name] for parameter_info in parameter_infos
        ]

    def _make_forward_hook(
        self, spec: LoraModuleGradientSpec
    ) -> Callable[[torch.nn.Module, tuple[object, ...], object], None]:
        def hook(_module: torch.nn.Module, inputs: tuple[object, ...], output: object) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                raise TypeError(f"LoRA module {spec.module_name} expected tensor input, got {inputs[:1]!r}")
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"LoRA module {spec.module_name} expected tensor output, got {type(output)}")
            activation = inputs[0].detach()
            if activation.ndim < 2:
                raise ValueError(
                    f"LoRA module {spec.module_name} input must include batch and feature dimensions, "
                    f"got shape={tuple(activation.shape)}"
                )
            output.retain_grad()
            self._forward_records_by_module_name.setdefault(spec.module_name, []).append(
                LoraForwardRecord(activation=activation, output=output)
            )

        return hook

    def _record_lora_parameter_gradients_from_forward_records(self) -> None:
        for spec in self._specs:
            forward_records = self._forward_records_by_module_name.pop(spec.module_name, [])
            if not forward_records:
                raise RuntimeError(f"LoRA module {spec.module_name} had no saved forward records")
            for forward_record in forward_records:
                if forward_record.output.grad is None:
                    raise RuntimeError(f"LoRA module {spec.module_name} output gradient was not retained")
                self._record_lora_parameter_gradients(
                    spec=spec,
                    activation=forward_record.activation,
                    output_gradient=forward_record.output.grad.detach(),
                )
        if self._forward_records_by_module_name:
            raise RuntimeError(
                "LoRA per-sample gradient collector has unconsumed forward records for modules "
                f"{sorted(self._forward_records_by_module_name)}"
            )

    def _record_lora_parameter_gradients(
        self,
        spec: LoraModuleGradientSpec,
        activation: torch.Tensor,
        output_gradient: torch.Tensor,
    ) -> None:
        module = cast(LoraLayer, spec.module)
        lora_a = cast(torch.nn.Linear, module.lora_A[spec.adapter_name])
        lora_b = cast(torch.nn.Linear, module.lora_B[spec.adapter_name])
        if activation.shape[0] != output_gradient.shape[0]:
            raise ValueError(
                f"LoRA module {spec.module_name} batch mismatch: {activation.shape[0]} != {output_gradient.shape[0]}"
            )

        activation_3d = rearrange(activation, "batch ... feature -> batch (...) feature").float()
        output_gradient_3d = rearrange(output_gradient, "batch ... feature -> batch (...) feature").float()
        lora_a_weight = lora_a.weight.detach().float()
        lora_a_bias = cast(torch.Tensor | None, lora_a._parameters.get("bias"))
        lora_a_bias = None if lora_a_bias is None else lora_a_bias.detach().float()
        lora_b_weight = lora_b.weight.detach().float()
        scaling = float(module.scaling[spec.adapter_name])

        hidden = F.linear(activation_3d, lora_a_weight, lora_a_bias)
        lora_b_loss_gradients = einsum(
            output_gradient_3d, hidden, "batch token out_feature, batch token rank -> batch out_feature rank"
        ).mul_(scaling)
        hidden_gradient = einsum(
            output_gradient_3d, lora_b_weight, "batch token out_feature, out_feature rank -> batch token rank"
        )
        lora_a_loss_gradients = einsum(
            hidden_gradient, activation_3d, "batch token rank, batch token in_feature -> batch rank in_feature"
        ).mul_(scaling)

        self._add_loss_gradient(spec.lora_a_parameter_name, lora_a_loss_gradients)
        self._add_loss_gradient(spec.lora_b_parameter_name, lora_b_loss_gradients)

    def _add_loss_gradient(self, parameter_name: str, loss_gradient: torch.Tensor) -> None:
        existing_gradient = self._loss_gradients_by_parameter_name.get(parameter_name)
        if existing_gradient is None:
            self._loss_gradients_by_parameter_name[parameter_name] = loss_gradient.detach()
            return
        existing_gradient.add_(loss_gradient.detach())


def _build_lora_per_sample_gradient_collector(
    model: torch.nn.Module,
    parameter_infos: Sequence[TrainableParameterInfo],
) -> _LoraPerSampleGradientCollector | None:
    trainable_parameter_names = {parameter_info.parameter_name for parameter_info in parameter_infos}
    specs: list[LoraModuleGradientSpec] = []
    covered_parameter_names: set[str] = set()
    for module_name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        spec = _build_lora_module_gradient_spec(
            module_name=module_name,
            module=module,
            trainable_parameter_names=trainable_parameter_names,
        )
        if spec is None:
            continue
        specs.append(spec)
        covered_parameter_names.add(spec.lora_a_parameter_name)
        covered_parameter_names.add(spec.lora_b_parameter_name)

    if not specs:
        return None
    if covered_parameter_names != trainable_parameter_names:
        missing_parameter_names = sorted(trainable_parameter_names - covered_parameter_names)
        extra_parameter_names = sorted(covered_parameter_names - trainable_parameter_names)
        raise ValueError(
            "LoRA per-sample gradient path requires every trainable parameter to be a covered LoRA A/B weight; "
            f"missing={missing_parameter_names}, extra={extra_parameter_names}"
        )
    return _LoraPerSampleGradientCollector(specs)


def _build_lora_module_gradient_spec(
    module_name: str,
    module: LoraLayer,
    trainable_parameter_names: set[str],
) -> LoraModuleGradientSpec | None:
    active_adapter_names = list(module.active_adapters)
    if len(active_adapter_names) != 1:
        raise ValueError(f"LoRA module {module_name} must have exactly one active adapter, got {active_adapter_names}")
    adapter_name = active_adapter_names[0]
    if adapter_name not in module.lora_A or adapter_name not in module.lora_B:
        return None
    if adapter_name in module.lora_variant:
        raise ValueError(f"LoRA module {module_name} uses variant adapter {adapter_name}, which is unsupported")
    if module.disable_adapters:
        raise ValueError(f"LoRA module {module_name} has adapters disabled")
    if module.merged:
        raise ValueError(f"LoRA module {module_name} is merged; cannot recover adapter gradients")
    if not _is_zero_lora_dropout(module.lora_dropout[adapter_name]):
        raise ValueError(f"LoRA module {module_name} has nonzero LoRA dropout, which is unsupported")

    lora_a_parameter_name = f"{module_name}.lora_A.{adapter_name}.weight"
    lora_b_parameter_name = f"{module_name}.lora_B.{adapter_name}.weight"
    has_trainable_lora_parameters = (
        lora_a_parameter_name in trainable_parameter_names or lora_b_parameter_name in trainable_parameter_names
    )
    if not has_trainable_lora_parameters:
        return None
    if lora_a_parameter_name not in trainable_parameter_names or lora_b_parameter_name not in trainable_parameter_names:
        raise ValueError(
            f"LoRA module {module_name} must expose both trainable A and B weights for adapter {adapter_name}"
        )
    return LoraModuleGradientSpec(
        module_name=module_name,
        module=cast(torch.nn.Module, module),
        adapter_name=adapter_name,
        lora_a_parameter_name=lora_a_parameter_name,
        lora_b_parameter_name=lora_b_parameter_name,
    )


def _is_zero_lora_dropout(dropout: torch.nn.Module) -> bool:
    if isinstance(dropout, torch.nn.Identity):
        return True
    if isinstance(dropout, torch.nn.Dropout):
        return dropout.p == 0.0
    return False


def compute_per_rollout_logprob_gradient_dots_and_weighted_gradient(
    model: torch.nn.Module,
    examples: Sequence[GRPOSequenceExample],
    reference_gradients: LayerGradients,
    weight_metadata_key: str,
    device: torch.device,
    pad_token_id: int,
    micro_batch_size: int,
    max_micro_batch_tokens: int,
    sink: PerRolloutGradientSink | PerRolloutGradientArchiveSink | None = None,
    compute_weighted_gradient: bool = True,
) -> PerRolloutGradientDotAndGradientResult:
    if not examples:
        raise ValueError("examples must be non-empty")
    if not reference_gradients:
        raise ValueError("reference_gradients must be non-empty")

    total_start = time.perf_counter()
    records: list[PerRolloutGradientDotRecord] = []
    weighted_score_gradients: LayerGradients | None = None
    forward_loss_seconds = 0.0
    backward_seconds = 0.0
    sink_write_seconds = 0.0
    total_completion_tokens = 0
    micro_batch_count = 0
    total_micro_batch_sequences = 0
    max_micro_batch_sequences = 0
    single_sequence_micro_batch_count = 0
    total_micro_batch_completion_tokens = 0
    parameter_infos = _trainable_parameter_infos(model)
    parameter_references = _build_parameter_reference_chunks(model=model, reference_gradients=reference_gradients)
    flat_reference_gradient = _build_flat_reference_gradient(parameter_references)
    if compute_weighted_gradient:
        weighted_score_gradients, parameter_layer_slices = _build_layer_gradient_accumulator(
            parameter_infos=parameter_infos,
            device=torch.device("cpu"),
        )
    else:
        parameter_layer_slices = []
    lora_per_sample_gradient_collector = _build_lora_per_sample_gradient_collector(
        model=model,
        parameter_infos=parameter_infos,
    )

    try:
        if lora_per_sample_gradient_collector is not None:
            lora_per_sample_gradient_collector.__enter__()
        unit_examples = [example.model_copy(update={"advantage": 1.0}) for example in examples]
        micro_batch_iterator = iter_grpo_per_rollout_loss_micro_batches(
            model=model,
            examples=unit_examples,
            device=device,
            pad_token_id=pad_token_id,
            micro_batch_size=micro_batch_size,
            max_micro_batch_tokens=max_micro_batch_tokens,
            clear_cuda_cache_after_yield=True,
        )
        while True:
            _reset_cuda_peak_memory_stats(device)
            if lora_per_sample_gradient_collector is not None:
                lora_per_sample_gradient_collector.clear()
            forward_loss_start = time.perf_counter()
            try:
                micro_batch = next(micro_batch_iterator)
            except StopIteration:
                break
            _synchronize_device(device)
            forward_loss_seconds += time.perf_counter() - forward_loss_start

            current_micro_batch_size = len(micro_batch.original_indices)
            micro_batch_count += 1
            total_micro_batch_sequences += current_micro_batch_size
            max_micro_batch_sequences = max(max_micro_batch_sequences, current_micro_batch_size)
            if current_micro_batch_size == 1:
                single_sequence_micro_batch_count += 1
            micro_batch_completion_tokens = int(micro_batch.completion_mask.sum().detach().cpu().item())
            total_micro_batch_completion_tokens += micro_batch_completion_tokens
            full_token_lengths = [
                len(examples[original_index].full_tokens) for original_index in micro_batch.original_indices
            ]
            completion_token_lengths = [
                len(examples[original_index].completion_tokens) for original_index in micro_batch.original_indices
            ]
            logprob_sums = micro_batch.per_sequence_log_prob_sums.detach().cpu().tolist()
            micro_batch_weights = torch.tensor(
                [
                    _metadata_float(examples[original_index].metadata, weight_metadata_key)
                    for original_index in micro_batch.original_indices
                ],
                device=device,
                dtype=torch.float32,
            )

            _log_per_rollout_gradient_micro_batch(
                event="per_rollout_gradient_dot_micro_batch_forward_complete",
                progress_label="hidden_skill_gap_q_values",
                micro_batch_index=micro_batch_count,
                sequence_count=current_micro_batch_size,
                max_full_tokens=max(full_token_lengths),
                total_completion_tokens=sum(completion_token_lengths),
                forward_loss_seconds=time.perf_counter() - forward_loss_start,
                device=device,
            )

            model.zero_grad(set_to_none=True)
            _synchronize_device(device)
            backward_start = time.perf_counter()
            try:
                if lora_per_sample_gradient_collector is None:
                    scalar_backward_start = time.perf_counter()
                    flat_score_gradient_rows: list[torch.Tensor] = []
                    q_value_rows: list[float] = []
                    for micro_batch_position in range(current_micro_batch_size):
                        model.zero_grad(set_to_none=True)
                        retain_graph = micro_batch_position + 1 < current_micro_batch_size
                        micro_batch.sequence_loss(micro_batch_position).backward(retain_graph=retain_graph)
                        q_value_rows.append(_score_gradient_reference_dot(parameter_references))
                        flat_score_gradient = _flatten_current_score_gradient(parameter_infos)
                        if compute_weighted_gradient:
                            if weighted_score_gradients is None:
                                raise ValueError(
                                    "weighted_score_gradients must be initialized when compute_weighted_gradient=True"
                                )
                            weighted_flat_score_gradient = (
                                micro_batch_weights[micro_batch_position].float().mul(flat_score_gradient.float())
                            )
                            _accumulate_flat_weighted_score_gradient(
                                weighted_score_gradients=weighted_score_gradients,
                                parameter_infos=parameter_infos,
                                parameter_layer_slices=parameter_layer_slices,
                                flat_weighted_score_gradient=weighted_flat_score_gradient,
                            )
                        flat_score_gradient_rows.append(flat_score_gradient)
                    _synchronize_device(device)
                    logger.info(
                        "per_rollout_gradient_dot_scalar_backward_complete",
                        progress_label="hidden_skill_gap_q_values",
                        micro_batch_index=micro_batch_count,
                        sequence_count=current_micro_batch_size,
                        scalar_backward_seconds=time.perf_counter() - scalar_backward_start,
                    )
                    flat_score_gradients = torch.stack(flat_score_gradient_rows)
                    q_values = torch.tensor(q_value_rows, device=device, dtype=torch.float32)
                else:
                    lora_backward_start = time.perf_counter()
                    # The graph is only needed again by the weighted backward below; retaining it
                    # in the (production) dots-only mode just holds activations for nothing.
                    micro_batch.per_sequence_losses.sum().backward(retain_graph=compute_weighted_gradient)
                    _synchronize_device(device)
                    logger.info(
                        "per_rollout_gradient_dot_lora_backward_complete",
                        progress_label="hidden_skill_gap_q_values",
                        micro_batch_index=micro_batch_count,
                        sequence_count=current_micro_batch_size,
                        lora_backward_seconds=time.perf_counter() - lora_backward_start,
                    )
                    lora_collect_start = time.perf_counter()
                    batched_loss_gradients = lora_per_sample_gradient_collector.batched_loss_gradients(parameter_infos)
                    _synchronize_device(device)
                    logger.info(
                        "per_rollout_gradient_dot_lora_materialization_complete",
                        progress_label="hidden_skill_gap_q_values",
                        micro_batch_index=micro_batch_count,
                        sequence_count=current_micro_batch_size,
                        lora_materialization_seconds=time.perf_counter() - lora_collect_start,
                    )
                    flat_cat_start = time.perf_counter()
                    flat_loss_gradients = _flatten_batched_loss_gradients(batched_loss_gradients)
                    _synchronize_device(device)
                    logger.info(
                        "per_rollout_gradient_dot_flat_cat_complete",
                        progress_label="hidden_skill_gap_q_values",
                        micro_batch_index=micro_batch_count,
                        sequence_count=current_micro_batch_size,
                        flat_cat_seconds=time.perf_counter() - flat_cat_start,
                    )
                    flat_score_gradients = -flat_loss_gradients
                    q_value_start = time.perf_counter()
                    q_values = torch.mv(flat_score_gradients.float(), flat_reference_gradient)
                    _synchronize_device(device)
                    logger.info(
                        "per_rollout_gradient_dot_q_values_complete",
                        progress_label="hidden_skill_gap_q_values",
                        micro_batch_index=micro_batch_count,
                        sequence_count=current_micro_batch_size,
                        q_value_seconds=time.perf_counter() - q_value_start,
                    )
                if compute_weighted_gradient and lora_per_sample_gradient_collector is not None:
                    if weighted_score_gradients is None:
                        raise ValueError(
                            "weighted_score_gradients must be initialized when compute_weighted_gradient=True"
                        )
                    model.zero_grad(set_to_none=True)
                    lora_weighted_backward_start = time.perf_counter()
                    weighted_loss = torch.dot(
                        micro_batch_weights.to(dtype=micro_batch.per_sequence_losses.dtype),
                        micro_batch.per_sequence_losses,
                    )
                    weighted_loss.backward()
                    _synchronize_device(device)
                    weighted_loss_gradients = snapshot_trainable_layer_gradients(model)
                    weighted_score_gradients = _add_weighted_score_gradients(
                        weighted_score_gradients=weighted_score_gradients,
                        score_gradients=negate_layer_gradients(weighted_loss_gradients),
                        weight=1.0,
                    )
                    logger.info(
                        "per_rollout_gradient_dot_lora_weighted_backward_complete",
                        progress_label="hidden_skill_gap_q_values",
                        micro_batch_index=micro_batch_count,
                        sequence_count=current_micro_batch_size,
                        lora_weighted_backward_seconds=time.perf_counter() - lora_weighted_backward_start,
                    )
                for micro_batch_position, original_index in enumerate(micro_batch.original_indices):
                    example = examples[original_index]
                    completion_token_count = len(example.completion_tokens)
                    total_completion_tokens += completion_token_count
                    logprob_sum = float(logprob_sums[micro_batch_position])
                    q_value = float(q_values[micro_batch_position].detach().cpu().item())
                    records.append(
                        PerRolloutGradientDotRecord(
                            sequence_index=original_index,
                            metadata=example.metadata,
                            logprob_sum=logprob_sum,
                            completion_token_count=completion_token_count,
                            q_value=q_value,
                        )
                    )
                    if sink is not None:
                        sink_write_start = time.perf_counter()
                        if isinstance(sink, PerRolloutGradientArchiveSink):
                            sink.write_flat_parameter_gradient(
                                sequence_index=original_index,
                                metadata=example.metadata,
                                logprob_sum=logprob_sum,
                                completion_token_count=completion_token_count,
                                flat_score_gradient=flat_score_gradients[micro_batch_position],
                                parameter_infos=parameter_infos,
                            )
                        else:
                            score_gradients = _slice_flat_score_gradient_to_layer_gradients(
                                parameter_infos=parameter_infos,
                                flat_score_gradient=flat_score_gradients[micro_batch_position],
                            )
                            sink.write(
                                PerRolloutLogprobGradient(
                                    sequence_index=original_index,
                                    metadata=example.metadata,
                                    logprob_sum=logprob_sum,
                                    completion_token_count=completion_token_count,
                                    layer_gradients=score_gradients,
                                )
                            )
                        sink_write_seconds += time.perf_counter() - sink_write_start
            except torch.OutOfMemoryError:
                _log_per_rollout_gradient_micro_batch(
                    event="per_rollout_gradient_dot_micro_batch_oom",
                    progress_label="hidden_skill_gap_q_values",
                    micro_batch_index=micro_batch_count,
                    sequence_count=current_micro_batch_size,
                    max_full_tokens=max(full_token_lengths),
                    total_completion_tokens=sum(completion_token_lengths),
                    forward_loss_seconds=time.perf_counter() - forward_loss_start,
                    device=device,
                )
                raise
            _synchronize_device(device)
            backward_seconds += time.perf_counter() - backward_start

            _log_per_rollout_gradient_micro_batch(
                event="per_rollout_gradient_dot_micro_batch_complete",
                progress_label="hidden_skill_gap_q_values",
                micro_batch_index=micro_batch_count,
                sequence_count=current_micro_batch_size,
                max_full_tokens=max(full_token_lengths),
                total_completion_tokens=sum(completion_token_lengths),
                forward_loss_seconds=time.perf_counter() - forward_loss_start,
                backward_seconds=time.perf_counter() - backward_start,
                device=device,
            )
            # The iterator's clear_cuda_cache_after_yield flushes the allocator once per iteration,
            # after the generator has dropped its own references — a second flush here freed less
            # and just added allocator churn.
            del flat_score_gradients, micro_batch
    finally:
        if lora_per_sample_gradient_collector is not None:
            lora_per_sample_gradient_collector.__exit__(None, None, None)
        model.zero_grad(set_to_none=True)

    if compute_weighted_gradient and weighted_score_gradients is None:
        raise ValueError("Cannot compute weighted score gradients before processing any examples")
    records = sorted(records, key=lambda record: record.sequence_index)
    return PerRolloutGradientDotAndGradientResult(
        summary=PerRolloutGradientSummary(
            total_sequences=len(examples),
            total_completion_tokens=total_completion_tokens,
            timing=PerRolloutGradientTiming(
                total_seconds=time.perf_counter() - total_start,
                forward_loss_seconds=forward_loss_seconds,
                batched_backward_seconds=backward_seconds,
                sink_write_seconds=sink_write_seconds,
                micro_batch_count=micro_batch_count,
                total_micro_batch_sequences=total_micro_batch_sequences,
                max_micro_batch_sequences=max_micro_batch_sequences,
                single_sequence_micro_batch_count=single_sequence_micro_batch_count,
                total_micro_batch_completion_tokens=total_micro_batch_completion_tokens,
            ),
        ),
        records=records,
        reward_score_gradients=weighted_score_gradients,
    )


def _add_weighted_score_gradients(
    weighted_score_gradients: LayerGradients | None,
    score_gradients: LayerGradients,
    weight: float,
) -> LayerGradients:
    if weighted_score_gradients is None:
        return {
            layer_name: weight * gradient.detach().float().cpu()
            for layer_name, gradient in sorted(score_gradients.items())
        }
    if set(weighted_score_gradients) != set(score_gradients):
        raise ValueError(
            f"Weighted score gradient layer mismatch: {sorted(weighted_score_gradients)} != {sorted(score_gradients)}"
        )
    for layer_name in sorted(weighted_score_gradients):
        weighted_score_gradients[layer_name] += weight * score_gradients[layer_name].detach().float().cpu()
    return weighted_score_gradients


def _build_flat_reference_gradient(
    parameter_references: Sequence[tuple[torch.nn.Parameter, torch.Tensor]],
) -> torch.Tensor:
    return torch.cat(
        [reference_chunk.detach().float().reshape(-1) for _parameter, reference_chunk in parameter_references]
    )


def _flatten_batched_loss_gradients(
    batched_loss_gradients: Sequence[torch.Tensor],
) -> torch.Tensor:
    if not batched_loss_gradients:
        raise ValueError("batched_loss_gradients must be non-empty")
    batch_size = batched_loss_gradients[0].shape[0]
    flat_chunks: list[torch.Tensor] = []
    for batched_loss_gradient in batched_loss_gradients:
        if batched_loss_gradient.shape[0] != batch_size:
            raise ValueError(
                f"Batched loss gradient batch-size mismatch: {batched_loss_gradient.shape[0]} != {batch_size}"
            )
        flat_chunks.append(batched_loss_gradient.detach().reshape(batch_size, -1))
    return torch.cat(flat_chunks, dim=1)


def _flatten_current_score_gradient(parameter_infos: Sequence[TrainableParameterInfo]) -> torch.Tensor:
    flat_chunks: list[torch.Tensor] = []
    for parameter_info in parameter_infos:
        gradient = parameter_info.parameter.grad
        if gradient is None:
            raise RuntimeError(f"Trainable parameter {parameter_info.parameter_name!r} was not used in the graph")
        flat_chunks.append(-gradient.detach().float().reshape(-1))
    return torch.cat(flat_chunks)


def _accumulate_flat_weighted_score_gradient(
    weighted_score_gradients: LayerGradients,
    parameter_infos: Sequence[TrainableParameterInfo],
    parameter_layer_slices: Sequence[ParameterLayerSlice],
    flat_weighted_score_gradient: torch.Tensor,
) -> None:
    flat_cpu_gradient = flat_weighted_score_gradient.detach().float().cpu()
    offset = 0
    for parameter_info, parameter_layer_slice in zip(parameter_infos, parameter_layer_slices, strict=True):
        next_offset = offset + parameter_info.parameter.numel()
        _add_flat_parameter_gradient_to_layer(
            layer_gradients=weighted_score_gradients,
            parameter_info=parameter_info,
            parameter_layer_slice=parameter_layer_slice,
            flat_gradient=flat_cpu_gradient[offset:next_offset],
        )
        offset = next_offset
    if offset != flat_cpu_gradient.numel():
        raise ValueError(f"Flat weighted score gradient has trailing values: {flat_cpu_gradient.numel() - offset}")


def _slice_flat_score_gradient_to_layer_gradients(
    parameter_infos: Sequence[TrainableParameterInfo],
    flat_score_gradient: torch.Tensor,
) -> LayerGradients:
    flat_cpu_gradient = flat_score_gradient.detach().float().cpu()
    layer_grad_chunks: dict[str, list[torch.Tensor]] = {}
    offset = 0
    for parameter_info in parameter_infos:
        next_offset = offset + parameter_info.parameter.numel()
        layer_grad_chunks.setdefault(parameter_info.layer_name, []).append(flat_cpu_gradient[offset:next_offset])
        offset = next_offset
    if offset != flat_cpu_gradient.numel():
        raise ValueError(f"Flat score gradient has trailing values: {flat_cpu_gradient.numel() - offset}")
    return {layer_name: torch.cat(gradient_chunks) for layer_name, gradient_chunks in sorted(layer_grad_chunks.items())}


def _flat_parameter_metadata(
    parameter_infos: Sequence[TrainableParameterInfo],
) -> list[dict[str, MetadataValue | list[int]]]:
    offset = 0
    metadata: list[dict[str, MetadataValue | list[int]]] = []
    for parameter_info in parameter_infos:
        numel = parameter_info.parameter.numel()
        metadata.append(
            {
                "parameter_name": parameter_info.parameter_name,
                "layer_name": parameter_info.layer_name,
                "shape": list(parameter_info.parameter.shape),
                "numel": numel,
                "offset": offset,
            }
        )
        offset += numel
    return metadata


def _synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def snapshot_trainable_layer_gradients(model: torch.nn.Module) -> LayerGradients:
    # Every caller runs directly after a backward pass, so a missing grad is a wiring bug in the
    # path that produces the readout reference gradient and the installed optimizer update — never
    # zero-fill it (a 0-weighted loss still populates real zero grads).
    return _snapshot_required_trainable_layer_gradients(_trainable_parameter_infos(model))


def _snapshot_required_trainable_layer_gradients(parameter_infos: Sequence[TrainableParameterInfo]) -> LayerGradients:
    parameter_gradients: list[torch.Tensor] = []
    for parameter_info in parameter_infos:
        gradient = parameter_info.parameter.grad
        if gradient is None:
            raise RuntimeError(f"Trainable parameter {parameter_info.parameter_name!r} was not used in the graph")
        parameter_gradients.append(gradient)
    return _layer_gradients_from_parameter_gradients(
        parameter_infos=parameter_infos,
        parameter_gradients=parameter_gradients,
    )


def lora_layer_name(parameter_name: str) -> str:
    layer_name, separator, _suffix = parameter_name.partition(".lora_")
    if separator:
        return layer_name
    return parameter_name


def _trainable_parameter_infos(model: torch.nn.Module) -> list[TrainableParameterInfo]:
    parameter_infos = [
        TrainableParameterInfo(
            parameter_name=parameter_name,
            layer_name=lora_layer_name(parameter_name),
            parameter=parameter,
        )
        for parameter_name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if not parameter_infos:
        raise ValueError("model has no trainable parameters")
    return parameter_infos


def _layer_gradients_from_parameter_gradients(
    parameter_infos: Sequence[TrainableParameterInfo],
    parameter_gradients: Sequence[torch.Tensor],
) -> LayerGradients:
    layer_grad_chunks: dict[str, list[torch.Tensor]] = {}
    for parameter_info, parameter_gradient in zip(parameter_infos, parameter_gradients, strict=True):
        gradient_chunk = parameter_gradient.detach().float().reshape(-1).cpu()
        layer_grad_chunks.setdefault(parameter_info.layer_name, []).append(gradient_chunk)
    return {layer_name: torch.cat(gradient_chunks) for layer_name, gradient_chunks in sorted(layer_grad_chunks.items())}


def negate_layer_gradients(layer_gradients: LayerGradients) -> LayerGradients:
    return {layer_name: -gradient for layer_name, gradient in layer_gradients.items()}


def _archive_row_sequence_index(row: dict[str, MetadataValue]) -> int:
    value = row["sequence_index"]
    if isinstance(value, bool):
        raise TypeError("Per-rollout gradient archive sequence_index must be an int, got bool")
    if isinstance(value, int):
        return value
    raise TypeError(f"Per-rollout gradient archive sequence_index must be an int, got {value!r}")


def dot_layer_gradients(left_gradients: LayerGradients, right_gradients: LayerGradients) -> float:
    validate_layer_gradient_compatibility(
        left_label="left",
        left_gradients=left_gradients,
        right_label="right",
        right_gradients=right_gradients,
    )
    dot = 0.0
    for layer_name in sorted(left_gradients):
        dot += float(torch.dot(left_gradients[layer_name].float(), right_gradients[layer_name].float()))
    return dot


def _build_parameter_reference_chunks(
    model: torch.nn.Module,
    reference_gradients: LayerGradients,
) -> list[tuple[torch.nn.Parameter, torch.Tensor]]:
    parameter_references: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    offsets_by_layer = {layer_name: 0 for layer_name in reference_gradients}
    for parameter_name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        layer_name = lora_layer_name(parameter_name)
        if layer_name not in reference_gradients:
            raise ValueError(f"reference_gradients missing layer {layer_name!r} for parameter {parameter_name!r}")
        layer_reference = reference_gradients[layer_name].detach().float()
        start = offsets_by_layer[layer_name]
        end = start + parameter.numel()
        if end > layer_reference.numel():
            raise ValueError(
                f"reference gradient for layer {layer_name!r} is too short for parameter {parameter_name!r}: "
                f"need slice ending at {end}, layer has {layer_reference.numel()} elements"
            )
        reference_chunk = layer_reference[start:end].reshape(parameter.shape).to(device=parameter.device)
        parameter_references.append((parameter, reference_chunk))
        offsets_by_layer[layer_name] = end

    if not parameter_references:
        raise ValueError("model has no trainable parameters")

    unused_layers = {
        layer_name: (offset, reference_gradients[layer_name].numel())
        for layer_name, offset in offsets_by_layer.items()
        if offset != reference_gradients[layer_name].numel()
    }
    if unused_layers:
        raise ValueError(f"reference_gradients have unused trailing values: {unused_layers}")
    return parameter_references


def _score_gradient_reference_dot(parameter_references: Sequence[tuple[torch.nn.Parameter, torch.Tensor]]) -> float:
    first_reference = parameter_references[0][1]
    dot_value = torch.zeros((), device=first_reference.device, dtype=torch.float32)
    for parameter, reference_chunk in parameter_references:
        gradient = parameter.grad
        if gradient is None:
            raise RuntimeError("Trainable parameter was not used in the graph")
        dot_value = dot_value - torch.dot(gradient.detach().float().reshape(-1), reference_chunk.reshape(-1))
    return float(dot_value.detach().cpu().item())


def validate_layer_gradient_compatibility(
    left_label: str,
    left_gradients: LayerGradients,
    right_label: str,
    right_gradients: LayerGradients,
) -> None:
    left_layers = set(left_gradients)
    right_layers = set(right_gradients)
    if left_layers != right_layers:
        raise ValueError(
            f"{left_label} and {right_label} gradients must cover the same layers: "
            f"{sorted(left_layers)} != {sorted(right_layers)}"
        )
    for layer_name in sorted(left_gradients):
        left_shape = left_gradients[layer_name].shape
        right_shape = right_gradients[layer_name].shape
        if left_shape != right_shape:
            raise ValueError(
                f"{left_label} and {right_label} gradient shape mismatch for layer {layer_name!r}: "
                f"{tuple(left_shape)} != {tuple(right_shape)}"
            )
