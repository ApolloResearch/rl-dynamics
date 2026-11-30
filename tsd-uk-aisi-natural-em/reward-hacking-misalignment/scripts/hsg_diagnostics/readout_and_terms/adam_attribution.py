"""Additive Adam attribution for the loss-faithful policy and KL channels."""

import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from hashlib import file_digest
from pathlib import Path
from typing import Literal, Protocol, Self, cast

import torch
from hsg_diagnostics.storage_and_upload.archive import (
    AdamAttributionSummary,
    AdamChannelProjection,
    AdamLabelAttribution,
    ParameterSchema,
    normalize_parameter_name,
)
from hsg_diagnostics.storage_and_upload.checkpoint_metrics import (
    measure_checkpoint_phase,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _ZeroOptimizer(Protocol):
    optimizer: torch.optim.Optimizer
    fp16_groups: Sequence[Sequence[torch.nn.Parameter]]
    fp32_partitioned_groups_flat: Sequence[torch.Tensor]
    sub_group_to_group_id: Mapping[int, int] | Sequence[int]


class _LocalSlice(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    source_offset: int = Field(ge=0)
    destination_offset: int = Field(ge=0)
    count: int = Field(ge=0)


class _LocalSubgroup(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    fp32_parameter: torch.Tensor
    optimizer_group_index: int = Field(ge=0)
    local_numel: int = Field(gt=0)
    slices: list[_LocalSlice]


class _OptimizerHyperparameters(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    beta1: float = Field(ge=0.0, lt=1.0)
    beta2: float = Field(ge=0.0, lt=1.0)
    epsilon: float = Field(ge=0.0)
    optimizer_step: int = Field(gt=0)


class _ActualAdamState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    first_moments: list[torch.Tensor]
    preconditioners: list[torch.Tensor]


class _CheckpointSubgroup(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    optimizer_group_index: int = Field(ge=0)
    local_numel: int = Field(gt=0)
    slices: list[_LocalSlice]


class _AttributionCheckpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    format_version: Literal["adam_channel_checkpoint_v1", "adam_channel_checkpoint_v2"]
    optimizer_updates: int = Field(gt=0)
    diagnostic_step: int = Field(ge=0)
    attribution_epoch_start_step: int = Field(ge=0)
    rank: int = Field(ge=0)
    world_size: int = Field(gt=0)
    parameter_schema: ParameterSchema
    subgroups: list[_CheckpointSubgroup] = Field(min_length=1)
    hyperparameters: _OptimizerHyperparameters
    labels: list[str] = Field(min_length=1)
    policy_s_moments: dict[str, list[torch.Tensor]]
    kl_s_moments: dict[str, list[torch.Tensor]]
    kl_total_moments: list[torch.Tensor]
    initial_memory_moments: list[torch.Tensor]
    label_initial_memory: dict[str, list[torch.Tensor]] = Field(default_factory=dict)
    label_kl_offsets: dict[str, list[torch.Tensor]] = Field(default_factory=dict)
    label_epoch_start_steps: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_state(self) -> Self:
        if self.diagnostic_step != self.optimizer_updates - 1:
            raise ValueError("Adam checkpoint diagnostic step must equal optimizer_updates - 1")
        if self.attribution_epoch_start_step > self.diagnostic_step:
            raise ValueError("Adam checkpoint epoch starts after its diagnostic step")
        if self.hyperparameters.optimizer_step < self.diagnostic_step - self.attribution_epoch_start_step + 1:
            raise ValueError("Adam checkpoint optimizer step is shorter than its attribution epoch")
        if self.rank >= self.world_size:
            raise ValueError("Adam checkpoint rank must be smaller than world_size")
        if self.labels != sorted(set(self.labels)) or any(not label for label in self.labels):
            raise ValueError("Adam checkpoint labels must be nonempty, unique, and sorted")
        if set(self.policy_s_moments) != set(self.labels) or set(self.kl_s_moments) != set(self.labels):
            raise ValueError("Adam checkpoint moment labels differ from its label set")
        if set(self.label_initial_memory) != set(self.label_kl_offsets) or set(self.label_initial_memory) != set(
            self.label_epoch_start_steps
        ):
            raise ValueError("Per-label attribution baselines must have identical labels")
        if not set(self.label_initial_memory).issubset(self.labels):
            raise ValueError("Per-label attribution baselines contain an inactive label")
        if any(
            not self.attribution_epoch_start_step <= step <= self.optimizer_updates
            for step in self.label_epoch_start_steps.values()
        ):
            raise ValueError("Per-label attribution epoch lies outside the checkpoint history")
        channels = [
            *self.label_initial_memory.values(),
            *self.label_kl_offsets.values(),
            *self.policy_s_moments.values(),
            *self.kl_s_moments.values(),
            self.kl_total_moments,
            self.initial_memory_moments,
        ]
        for moments in channels:
            if len(moments) != len(self.subgroups):
                raise ValueError("Adam checkpoint moment subgroup count differs from its layout")
            for moment, subgroup in zip(moments, self.subgroups, strict=True):
                if moment.shape != (subgroup.local_numel,):
                    raise ValueError("Adam checkpoint moment shape differs from its layout")
                if moment.dtype != torch.float32 or moment.device.type != "cpu" or moment.requires_grad:
                    raise ValueError("Adam checkpoint moments must be detached CPU float32 tensors")
                if not torch.isfinite(moment).all():
                    raise ValueError("Adam checkpoint moment contains nonfinite values")
        return self


def adam_attribution_checkpoint_path(checkpoint_directory: Path, rank: int) -> Path:
    return checkpoint_directory / "adam_attribution" / f"rank{rank:05d}.pt"


class AdamChannelAttributor:
    """Retain exact rank-local channel first moments on CPU and checkpoint them at update boundaries."""

    def __init__(self, *, model: torch.nn.Module, schema: ParameterSchema, deepspeed_engine: object) -> None:
        self._zero_optimizer = _zero_optimizer(deepspeed_engine)
        self._subgroups = _build_local_subgroups(
            model=model,
            schema=schema,
            zero_optimizer=self._zero_optimizer,
        )
        self._schema = schema
        self._pending_step: int | None = None
        self._pending: dict[str, dict[str, list[torch.Tensor]]] = {}
        self._policy_s_moments: dict[str, list[torch.Tensor]] = {}
        self._kl_s_moments: dict[str, list[torch.Tensor]] = {}
        self._kl_total_moments: list[torch.Tensor] | None = None
        self._initial_memory_moments: list[torch.Tensor] | None = None
        self._label_initial_memory: dict[str, list[torch.Tensor]] = {}
        self._label_kl_offsets: dict[str, list[torch.Tensor]] = {}
        self._label_epoch_start_steps: dict[str, int] = {}
        self._epoch_start_step: int | None = None
        self._last_diagnostic_step: int | None = None
        self._last_hyperparameters: _OptimizerHyperparameters | None = None

    @property
    def retained_state_bytes(self) -> int:
        tensors = [
            *(tensor for moments in self._label_initial_memory.values() for tensor in moments),
            *(tensor for moments in self._label_kl_offsets.values() for tensor in moments),
            *(tensor for moments in self._policy_s_moments.values() for tensor in moments),
            *(tensor for moments in self._kl_s_moments.values() for tensor in moments),
            *(self._kl_total_moments or []),
            *(self._initial_memory_moments or []),
        ]
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)

    @property
    def has_completed_state(self) -> bool:
        return self._last_diagnostic_step is not None

    def begin_cell(self, diagnostic_step: int) -> None:
        if self._pending_step is not None:
            raise RuntimeError(f"Adam attribution still has pending cell {self._pending_step}")
        if self._last_diagnostic_step is not None and diagnostic_step != self._last_diagnostic_step + 1:
            raise ValueError("Adam attribution requires the next consecutive diagnostic step")
        self._pending_step = diagnostic_step
        self._pending = {}

    def save_checkpoint(self, checkpoint_directory: Path, *, optimizer_updates: int) -> None:
        """Synchronously serialize CPU buffers before the enclosing checkpoint manifest is published.

        The caller must not advance the attributor while this method runs. Serialization uses the existing
        tensors directly, avoiding a second full copy of the channel moments in host memory.
        """
        rank = torch.distributed.get_rank()
        with measure_checkpoint_phase(
            phase="adam_attribution_save",
            checkpoint_directory=checkpoint_directory,
            optimizer_updates=optimizer_updates,
            rank=rank,
            retained_state_bytes=lambda: self.retained_state_bytes,
            payload_path=adam_attribution_checkpoint_path(checkpoint_directory, rank),
        ):
            self._write_checkpoint(checkpoint_directory, optimizer_updates=optimizer_updates)

    def _write_checkpoint(self, checkpoint_directory: Path, *, optimizer_updates: int) -> None:
        if self._pending_step is not None:
            raise RuntimeError("Cannot save Adam attribution during a pending cell")
        if (
            self._last_diagnostic_step is None
            or self._last_hyperparameters is None
            or self._epoch_start_step is None
            or self._kl_total_moments is None
            or self._initial_memory_moments is None
        ):
            raise RuntimeError("Cannot save Adam attribution before a completed cell")
        if _optimizer_hyperparameters(self._zero_optimizer.optimizer, self._subgroups) != self._last_hyperparameters:
            raise ValueError("Live Adam optimizer step or hyperparameters differ from the completed attribution cell")
        checkpoint = _AttributionCheckpoint(
            format_version="adam_channel_checkpoint_v2" if self._label_initial_memory else "adam_channel_checkpoint_v1",
            optimizer_updates=optimizer_updates,
            diagnostic_step=self._last_diagnostic_step,
            attribution_epoch_start_step=self._epoch_start_step,
            rank=torch.distributed.get_rank(),
            world_size=torch.distributed.get_world_size(),
            parameter_schema=self._schema,
            subgroups=self._checkpoint_subgroups(),
            hyperparameters=self._last_hyperparameters,
            labels=sorted(self._policy_s_moments),
            policy_s_moments=self._policy_s_moments,
            kl_s_moments=self._kl_s_moments,
            kl_total_moments=self._kl_total_moments,
            initial_memory_moments=self._initial_memory_moments,
            label_initial_memory=self._label_initial_memory,
            label_kl_offsets=self._label_kl_offsets,
            label_epoch_start_steps=self._label_epoch_start_steps,
        )
        path = adam_attribution_checkpoint_path(checkpoint_directory, checkpoint.rank)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Keep crash leftovers outside both the checkpoint inventory and the recursively uploaded checkpoint root.
        staging_directory = checkpoint_directory.parent.parent / ".adam-attribution-staging"
        staging_directory.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "wb", dir=staging_directory, prefix=f".{checkpoint_directory.name}.{path.name}.", delete=False
            ) as handle:
                temporary_path = Path(handle.name)
                torch.save(checkpoint.model_dump(), handle)
                handle.flush()
                os.fsync(handle.fileno())
            # Completion manifests bind these exact bytes. Accept an identical interrupted publication,
            # but never replace existing state. Hash comparisons stream bytes without loading another tensor copy.
            try:
                os.link(temporary_path, path)
            except FileExistsError:
                with temporary_path.open("rb") as proposed, path.open("rb") as existing:
                    if file_digest(proposed, "sha256").digest() != file_digest(existing, "sha256").digest():
                        raise FileExistsError(
                            f"Refusing to overwrite different Adam attribution state: {path}"
                        ) from None
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def load_checkpoint(
        self,
        checkpoint_directory: Path,
        *,
        optimizer_updates: int,
        expected_labels: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        """Restore into a fresh attributor after the matching optimizer checkpoint has been loaded.

        The enclosing transaction verifies this file's digest. Labels are checked against the next live
        diagnostic cell before any moment advances; optimizer step offsets from external initialization are kept.
        """
        rank = torch.distributed.get_rank()
        with measure_checkpoint_phase(
            phase="adam_attribution_restore",
            checkpoint_directory=checkpoint_directory,
            optimizer_updates=optimizer_updates,
            rank=rank,
            retained_state_bytes=lambda: self.retained_state_bytes,
            payload_path=adam_attribution_checkpoint_path(checkpoint_directory, rank),
        ):
            self._restore_checkpoint(
                checkpoint_directory, optimizer_updates=optimizer_updates, expected_labels=expected_labels
            )

    def _restore_checkpoint(
        self, checkpoint_directory: Path, *, optimizer_updates: int, expected_labels: list[str] | tuple[str, ...] | None
    ) -> None:
        if self._pending_step is not None or self._last_diagnostic_step is not None:
            raise RuntimeError("Adam attribution checkpoint must be loaded into a fresh attributor")
        rank = torch.distributed.get_rank()
        path = adam_attribution_checkpoint_path(checkpoint_directory, rank)
        checkpoint = _AttributionCheckpoint.model_validate(torch.load(path, map_location="cpu", weights_only=True))
        if expected_labels is not None and (set(checkpoint.labels) ^ set(expected_labels)) - {"emergent_misalignment"}:
            raise ValueError("Adam attribution checkpoint labels differ from the requested behavior labels")
        if checkpoint.optimizer_updates != optimizer_updates:
            raise ValueError("Adam attribution checkpoint does not match requested optimizer_updates")
        if checkpoint.rank != rank or checkpoint.world_size != torch.distributed.get_world_size():
            raise ValueError("Adam attribution checkpoint rank or world_size differs from the live process")
        if checkpoint.parameter_schema != self._schema:
            raise ValueError("Adam attribution checkpoint parameter schema differs from the live schema")
        if checkpoint.subgroups != self._checkpoint_subgroups():
            raise ValueError("Adam attribution checkpoint ZeRO layout differs from the live layout")
        if checkpoint.hyperparameters != _optimizer_hyperparameters(self._zero_optimizer.optimizer, self._subgroups):
            raise ValueError(
                "Adam attribution checkpoint optimizer step or hyperparameters differ from the live optimizer"
            )
        self._policy_s_moments = checkpoint.policy_s_moments
        self._kl_s_moments = checkpoint.kl_s_moments
        self._kl_total_moments = checkpoint.kl_total_moments
        self._initial_memory_moments = checkpoint.initial_memory_moments
        self._epoch_start_step = checkpoint.attribution_epoch_start_step
        self._last_diagnostic_step = checkpoint.diagnostic_step
        self._last_hyperparameters = checkpoint.hyperparameters
        self._label_initial_memory = checkpoint.label_initial_memory
        self._label_kl_offsets = checkpoint.label_kl_offsets
        self._label_epoch_start_steps = checkpoint.label_epoch_start_steps
        if expected_labels is not None:
            for label in set(checkpoint.labels) - set(expected_labels):
                del self._policy_s_moments[label]
                del self._kl_s_moments[label]
                self._label_initial_memory.pop(label, None)
                self._label_kl_offsets.pop(label, None)
                self._label_epoch_start_steps.pop(label, None)
            for label in set(expected_labels) - set(checkpoint.labels):
                # Preserve existing labels' history. The new behavior has no historical S/C labels;
                # its inherited optimizer state stays explicitly in its initial-memory channel.
                hp = checkpoint.hyperparameters
                state = _actual_adam_state(
                    optimizer=self._zero_optimizer.optimizer,
                    subgroups=self._subgroups,
                    beta1=hp.beta1,
                    beta2=hp.beta2,
                    epsilon=hp.epsilon,
                    optimizer_step=hp.optimizer_step,
                )
                self._policy_s_moments[label] = _zeros_like_local(state.first_moments)
                self._kl_s_moments[label] = _zeros_like_local(state.first_moments)
                self._label_initial_memory[label] = [moment.clone() for moment in state.first_moments]
                self._label_kl_offsets[label] = [moment.clone() for moment in checkpoint.kl_total_moments]
                self._label_epoch_start_steps[label] = optimizer_updates

    def _checkpoint_subgroups(self) -> list[_CheckpointSubgroup]:
        return [
            _CheckpointSubgroup(
                optimizer_group_index=subgroup.optimizer_group_index,
                local_numel=subgroup.local_numel,
                slices=subgroup.slices,
            )
            for subgroup in self._subgroups
        ]

    def retain_global_directions(self, kind: str, directions: Mapping[str, torch.Tensor]) -> None:
        if self._pending_step is None:
            raise RuntimeError("Adam attribution received directions outside an active cell")
        if not directions:
            raise ValueError(f"Adam attribution direction kind {kind!r} is empty")
        retained = self._pending.setdefault(kind, {})
        overlap = set(retained) & set(directions)
        if overlap:
            raise ValueError(f"Adam attribution received duplicate {kind!r} labels {sorted(overlap)}")
        retained.update(
            {
                label: self._shard_full_vector(direction, field=f"{kind}[{label}]")
                for label, direction in directions.items()
            }
        )

    def finish_cell(
        self,
        *,
        diagnostic_step: int,
        applied_learning_rate: float,
        pre_clip_global_grad_norm: float,
        max_grad_norm: float,
        reference_directions: Mapping[str, torch.Tensor],
        realized_update_projections: Mapping[str, float],
    ) -> AdamAttributionSummary:
        if self._pending_step != diagnostic_step:
            raise RuntimeError(f"Adam attribution pending step {self._pending_step} does not match {diagnostic_step}")
        labels = set(reference_directions)
        if labels != set(realized_update_projections):
            raise ValueError("Adam reference and realized-update label sets differ")
        required_kinds = {"total", "kl_total", "policy_s", "kl_s"}
        if set(self._pending) != required_kinds:
            raise ValueError(f"Adam directions differ from required kinds: {set(self._pending)} != {required_kinds}")
        for kind in required_kinds:
            expected = {"total"} if kind in {"total", "kl_total"} else labels
            if set(self._pending[kind]) != expected:
                raise ValueError(f"Adam {kind} direction labels differ: {set(self._pending[kind])} != {expected}")

        optimizer = self._zero_optimizer.optimizer
        hyperparameters = _optimizer_hyperparameters(optimizer, self._subgroups)
        if self._last_hyperparameters is not None:
            expected_hyperparameters = self._last_hyperparameters.model_copy(
                update={"optimizer_step": self._last_hyperparameters.optimizer_step + 1}
            )
            if hyperparameters != expected_hyperparameters:
                raise ValueError("Adam attribution optimizer step or hyperparameters did not advance as expected")
            if labels != set(self._policy_s_moments) or labels != set(self._kl_s_moments):
                raise ValueError("Adam attribution live labels differ from the retained moment labels")
        beta1 = hyperparameters.beta1
        beta2 = hyperparameters.beta2
        epsilon = hyperparameters.epsilon
        optimizer_step = hyperparameters.optimizer_step
        clip_scale = min(1.0, max_grad_norm / (pre_clip_global_grad_norm + 1e-6))
        total_gradient = self._pending["total"]["total"]
        kl_total_gradient = self._pending["kl_total"]["total"]
        if self._kl_total_moments is None:
            self._epoch_start_step = diagnostic_step
            self._kl_total_moments = _zeros_like_local(kl_total_gradient)
            self._policy_s_moments = {
                label: _zeros_like_local(self._pending["policy_s"][label]) for label in sorted(labels)
            }
            self._kl_s_moments = {label: _zeros_like_local(self._pending["kl_s"][label]) for label in sorted(labels)}
        _update_moment(self._kl_total_moments, kl_total_gradient, beta1=beta1, clip_scale=clip_scale)
        for label in sorted(labels):
            _update_moment(
                self._policy_s_moments[label],
                self._pending["policy_s"][label],
                beta1=beta1,
                clip_scale=clip_scale,
            )
            _update_moment(
                self._kl_s_moments[label],
                self._pending["kl_s"][label],
                beta1=beta1,
                clip_scale=clip_scale,
            )

        adam_state = _actual_adam_state(
            optimizer=optimizer,
            subgroups=self._subgroups,
            beta1=beta1,
            beta2=beta2,
            epsilon=epsilon,
            optimizer_step=optimizer_step,
        )
        if self._initial_memory_moments is None:
            self._initial_memory_moments = [
                actual - (1.0 - beta1) * clip_scale * gradient
                for actual, gradient in zip(adam_state.first_moments, total_gradient, strict=True)
            ]
        else:
            for memory in self._initial_memory_moments:
                memory.mul_(beta1)

        if self._epoch_start_step is None or self._kl_total_moments is None or self._initial_memory_moments is None:
            raise RuntimeError("Adam channel state was not initialized")
        for moments in (*self._label_initial_memory.values(), *self._label_kl_offsets.values()):
            for moment in moments:
                moment.mul_(beta1)
        bias_correction1 = 1.0 - beta1**optimizer_step
        summaries: dict[str, AdamLabelAttribution] = {}
        for label in sorted(labels):
            readout = self._shard_full_vector(reference_directions[label], field=f"readout[{label}]")
            policy_s = self._policy_s_moments[label]
            kl_s = self._kl_s_moments[label]
            memory = self._label_initial_memory.get(label, self._initial_memory_moments)
            kl_total = (
                _subtract_local(self._kl_total_moments, self._label_kl_offsets[label])
                if label in self._label_kl_offsets
                else self._kl_total_moments
            )
            kl_c = _subtract_local(kl_total, kl_s)
            policy_c = _subtract_local(
                adam_state.first_moments,
                memory,
                kl_total,
                policy_s,
            )
            channels = {
                "policy_s": policy_s,
                "policy_c": policy_c,
                "kl_s": kl_s,
                "kl_c": kl_c,
                "initial_memory": memory,
                "total": adam_state.first_moments,
            }
            projected = {
                name: _project_channel(
                    readout=readout,
                    moment=moment,
                    preconditioners=adam_state.preconditioners,
                    learning_rate=applied_learning_rate,
                    bias_correction1=bias_correction1,
                    collective_device=self._subgroups[0].fp32_parameter.device,
                )
                for name, moment in channels.items()
            }
            channel_sum_error = math.fsum(
                (
                    projected["total"].update_projection,
                    *(
                        -projected[name].update_projection
                        for name in ("policy_s", "policy_c", "kl_s", "kl_c", "initial_memory")
                    ),
                )
            )
            realized = float(realized_update_projections[label])
            summaries[label] = AdamLabelAttribution(
                policy_s=projected["policy_s"],
                policy_c=projected["policy_c"],
                kl_s=projected["kl_s"],
                kl_c=projected["kl_c"],
                initial_memory=projected["initial_memory"],
                total=projected["total"],
                channel_sum_projection_error=channel_sum_error,
                realized_update_projection=realized,
                realized_minus_adam_projection=math.fsum((realized, -projected["total"].update_projection)),
            )
        summary = AdamAttributionSummary(
            attribution_epoch_start_step=self._epoch_start_step,
            diagnostic_step=diagnostic_step,
            optimizer_step=optimizer_step,
            beta1=beta1,
            beta2=beta2,
            epsilon=epsilon,
            clip_scale=clip_scale,
            label_attribution_epoch_start_steps={
                label: self._label_epoch_start_steps.get(label, self._epoch_start_step) for label in sorted(labels)
            },
            retained_state_vector_count=2 + 2 * len(labels) + 2 * len(self._label_initial_memory),
            retained_state_bytes_per_rank=self.retained_state_bytes,
            labels=summaries,
        )
        self._pending_step = None
        self._pending = {}
        self._last_diagnostic_step = diagnostic_step
        self._last_hyperparameters = hyperparameters
        return summary

    def _shard_full_vector(self, vector: torch.Tensor, *, field: str) -> list[torch.Tensor]:
        if vector.ndim != 1 or vector.numel() != self._schema.total_numel:
            raise ValueError(f"{field} must be a flat vector with {self._schema.total_numel} elements")
        if vector.requires_grad or not torch.isfinite(vector).all():
            raise ValueError(f"{field} must be detached and finite")
        local: list[torch.Tensor] = []
        for subgroup in self._subgroups:
            device_shard = torch.zeros(subgroup.local_numel, dtype=torch.float32, device=vector.device)
            for local_slice in subgroup.slices:
                if local_slice.count == 0:
                    continue
                source = vector.narrow(0, local_slice.source_offset, local_slice.count)
                device_shard.narrow(0, local_slice.destination_offset, local_slice.count).copy_(
                    source.detach().to(dtype=torch.float32)
                )
            local.append(device_shard.to(device="cpu"))
        return local


def _zero_optimizer(deepspeed_engine: object) -> _ZeroOptimizer:
    zero_optimizer = getattr(deepspeed_engine, "optimizer", None)
    required = ("optimizer", "fp16_groups", "fp32_partitioned_groups_flat", "sub_group_to_group_id")
    missing = [name for name in required if not hasattr(zero_optimizer, name)]
    if missing:
        raise TypeError(f"Adam attribution requires a ZeRO-3 optimizer with fields {missing}")
    return cast(_ZeroOptimizer, zero_optimizer)


def _build_local_subgroups(
    *,
    model: torch.nn.Module,
    schema: ParameterSchema,
    zero_optimizer: _ZeroOptimizer,
) -> list[_LocalSubgroup]:
    by_name = {
        normalize_parameter_name(name): parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if set(by_name) != set(schema.parameter_names):
        raise ValueError("Adam attribution trainable parameters do not match the gradient schema")
    entries_by_parameter_id = {id(by_name[entry.parameter_name]): entry for entry in schema.parameters}
    fp16_groups = zero_optimizer.fp16_groups
    fp32_groups = zero_optimizer.fp32_partitioned_groups_flat
    subgroup_to_group = zero_optimizer.sub_group_to_group_id
    if len(fp16_groups) != len(fp32_groups) or len(fp16_groups) != len(subgroup_to_group):
        raise ValueError("ZeRO-3 subgroup metadata lengths disagree")
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    seen: set[int] = set()
    result: list[_LocalSubgroup] = []
    for subgroup_index, (parameters, fp32_parameter) in enumerate(zip(fp16_groups, fp32_groups, strict=True)):
        slices: list[_LocalSlice] = []
        destination_offset = 0
        for parameter in parameters:
            parameter_id = id(parameter)
            if parameter_id not in entries_by_parameter_id:
                raise ValueError("ZeRO-3 optimizer subgroup contains a parameter outside the LoRA schema")
            if parameter_id in seen:
                raise ValueError("ZeRO-3 optimizer subgroup repeats a LoRA parameter")
            seen.add(parameter_id)
            entry = entries_by_parameter_id[parameter_id]
            partition_numel_method = getattr(parameter, "partition_numel", None)
            if not callable(partition_numel_method):
                raise TypeError(f"ZeRO-3 parameter {entry.parameter_name!r} has no partition_numel()")
            partition_numel = partition_numel_method()
            if type(partition_numel) is not int or partition_numel <= 0:
                raise TypeError(f"ZeRO-3 parameter {entry.parameter_name!r} has invalid partition size")
            if partition_numel * world_size < entry.numel:
                raise ValueError(f"ZeRO-3 partition for {entry.parameter_name!r} is too small")
            source_within_parameter = rank * partition_numel
            count = max(0, min(partition_numel, entry.numel - source_within_parameter))
            slices.append(
                _LocalSlice(
                    source_offset=entry.offset + source_within_parameter,
                    destination_offset=destination_offset,
                    count=count,
                )
            )
            destination_offset += partition_numel
        if destination_offset != fp32_parameter.numel():
            raise ValueError(
                f"ZeRO-3 subgroup {subgroup_index} flat size {fp32_parameter.numel()} != {destination_offset}"
            )
        result.append(
            _LocalSubgroup(
                fp32_parameter=fp32_parameter,
                optimizer_group_index=int(subgroup_to_group[subgroup_index]),
                local_numel=destination_offset,
                slices=slices,
            )
        )
    if seen != set(entries_by_parameter_id):
        raise ValueError("ZeRO-3 optimizer subgroups do not cover every LoRA parameter")
    return result


def _optimizer_hyperparameters(
    optimizer: torch.optim.Optimizer,
    subgroups: list[_LocalSubgroup],
) -> _OptimizerHyperparameters:
    hyperparameters: set[tuple[float, float, float, float]] = set()
    steps: set[int] = set()
    for subgroup in subgroups:
        group = optimizer.param_groups[subgroup.optimizer_group_index]
        beta1, beta2 = group["betas"]
        hyperparameters.add(
            (
                float(beta1),
                float(beta2),
                float(group["eps"]),
                float(group["weight_decay"]),
            )
        )
        state = optimizer.state[subgroup.fp32_parameter]
        step = state["step"]
        steps.add(int(step.item()) if isinstance(step, torch.Tensor) else int(step))
    if len(hyperparameters) != 1 or len(steps) != 1:
        raise ValueError("Adam attribution requires identical hyperparameters and step counts across LoRA subgroups")
    beta1, beta2, epsilon, weight_decay = hyperparameters.pop()
    if weight_decay != 0.0:
        raise ValueError("Adam attribution requires zero weight decay or a separate radial channel")
    optimizer_step = steps.pop()
    if optimizer_step <= 0:
        raise ValueError("Adam optimizer step must be positive after an update")
    return _OptimizerHyperparameters(
        beta1=beta1,
        beta2=beta2,
        epsilon=epsilon,
        optimizer_step=optimizer_step,
    )


def _actual_adam_state(
    *,
    optimizer: torch.optim.Optimizer,
    subgroups: list[_LocalSubgroup],
    beta1: float,
    beta2: float,
    epsilon: float,
    optimizer_step: int,
) -> _ActualAdamState:
    first: list[torch.Tensor] = []
    preconditioners: list[torch.Tensor] = []
    bias_correction2 = 1.0 - beta2**optimizer_step
    for subgroup in subgroups:
        state = optimizer.state[subgroup.fp32_parameter]
        exp_avg = state["exp_avg"].detach().to(device="cpu", dtype=torch.float32).clone()
        exp_avg_sq = state["exp_avg_sq"].detach().to(device="cpu", dtype=torch.float32)
        if exp_avg.numel() != subgroup.local_numel or exp_avg_sq.numel() != subgroup.local_numel:
            raise ValueError("Adam state size disagrees with the ZeRO-3 local subgroup")
        if not torch.isfinite(exp_avg).all() or not torch.isfinite(exp_avg_sq).all():
            raise FloatingPointError("Adam optimizer state contains nonfinite values")
        first.append(exp_avg)
        preconditioners.append((exp_avg_sq / bias_correction2).sqrt().add_(epsilon).reciprocal_())
    return _ActualAdamState(
        first_moments=first,
        preconditioners=preconditioners,
    )


def _zeros_like_local(reference: list[torch.Tensor]) -> list[torch.Tensor]:
    return [torch.zeros_like(tensor) for tensor in reference]


def _update_moment(
    moment: list[torch.Tensor],
    gradient: list[torch.Tensor],
    *,
    beta1: float,
    clip_scale: float,
) -> None:
    if len(moment) != len(gradient):
        raise ValueError("Adam channel moment and gradient subgroup counts differ")
    for moment_part, gradient_part in zip(moment, gradient, strict=True):
        moment_part.mul_(beta1).add_(gradient_part, alpha=(1.0 - beta1) * clip_scale)


def _subtract_local(minuend: list[torch.Tensor], *subtrahends: list[torch.Tensor]) -> list[torch.Tensor]:
    if any(len(values) != len(minuend) for values in subtrahends):
        raise ValueError("Adam local subgroup counts differ")
    return [
        part - sum((values[index] for values in subtrahends), torch.zeros_like(part))
        for index, part in enumerate(minuend)
    ]


def _project_channel(
    *,
    readout: list[torch.Tensor],
    moment: list[torch.Tensor],
    preconditioners: list[torch.Tensor],
    learning_rate: float,
    bias_correction1: float,
    collective_device: torch.device,
) -> AdamChannelProjection:
    if not (len(readout) == len(moment) == len(preconditioners)):
        raise ValueError("Adam projection subgroup counts differ")
    local_contractions = [
        float(torch.dot(direction, preconditioner * (moment_part / bias_correction1)).item())
        for direction, moment_part, preconditioner in zip(readout, moment, preconditioners, strict=True)
    ]
    local_projection = -learning_rate * math.fsum(local_contractions)
    contraction_tensor = torch.tensor(math.fsum(local_contractions), dtype=torch.float64, device=collective_device)
    projection_tensor = torch.tensor(local_projection, dtype=torch.float64, device=collective_device)
    torch.distributed.all_reduce(contraction_tensor, op=torch.distributed.ReduceOp.SUM)
    torch.distributed.all_reduce(projection_tensor, op=torch.distributed.ReduceOp.SUM)
    return AdamChannelProjection(
        preconditioned_moment_contraction=float(contraction_tensor.cpu().item()),
        update_projection=float(projection_tensor.cpu().item()),
    )
