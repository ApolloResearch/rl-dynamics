"""Check a recorded model-update measurement against two saved LoRA checkpoints.

For one training step, this module subtracts the Low-Rank Adaptation (LoRA) weights before
the update from those after it, then projects that change onto saved gradient directions for
reward hacking and unfaithful reasoning. It verifies the parameter list, tensor structure, and
recorded values; a lower-level helper accepts other directions. All operations are read-only.
"""

import json
import math
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, Self

import torch
from einops import rearrange
from hsg_diagnostics.constants import (
    EM_BEHAVIOR_LABELS,
    LABEL_EM,
    LABEL_HACK,
    LABEL_UNFAITHFUL_COT,
    LIVE_BEHAVIOR_LABELS,
    TOTAL_STEPS,
)
from hsg_diagnostics.storage_and_upload.archive import (
    ParameterMetadataFile,
    StepSummary,
    normalize_parameter_name,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator
from safetensors import safe_open

PROJECTION_REL_TOLERANCE = 1e-5
PROJECTION_ABS_TOLERANCE = 1e-7

_ADAPTER_WEIGHTS_FILENAME = "adapter_model.safetensors"
StandingLabel = Literal["hack", "unfaithful_cot", "emergent_misalignment"]
_DIRECTION_FILENAME: dict[StandingLabel, str] = {
    LABEL_HACK: "grad_p_readout_hack.pt",
    LABEL_UNFAITHFUL_COT: "grad_p_readout_unfaithful_cot.pt",
    LABEL_EM: "grad_p_readout_emergent_misalignment.pt",
}
_DEFAULT_ADAPTER_SEGMENT = re.compile(r"(^|\.)(lora_[AB])\.default\.")
_EXPECTED_PARAMETER_DTYPE = torch.bfloat16


class LabelProjectionEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    label: StandingLabel
    theta_t_dot: float
    theta_t_plus_one_dot: float
    computed_projection: float
    recorded_projection: float


class RealizedProjectionVerification(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    step: int = Field(ge=0, lt=TOTAL_STEPS)
    eta_t: float = Field(ge=0.0)
    parameter_count: int = Field(gt=0)
    total_numel: int = Field(gt=0)
    labels: dict[str, LabelProjectionEvidence]

    @model_validator(mode="after")
    def validate_labels(self) -> Self:
        if tuple(self.labels) not in (LIVE_BEHAVIOR_LABELS, EM_BEHAVIOR_LABELS):
            raise ValueError(f"Projection evidence must preserve live label order {LIVE_BEHAVIOR_LABELS!r}")
        for label, evidence in self.labels.items():
            if evidence.label != label:
                raise ValueError(f"Projection evidence key {label!r} disagrees with embedded label {evidence.label!r}")
        return self


class CheckpointProjectionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    theta_t_dots: dict[str, float]
    theta_t_plus_one_dots: dict[str, float]
    checkpoint_projections: dict[str, float]

    @model_validator(mode="after")
    def validate_label_sets(self) -> Self:
        labels = set(self.theta_t_dots)
        if not labels or set(self.theta_t_plus_one_dots) != labels or set(self.checkpoint_projections) != labels:
            raise ValueError("checkpoint projection fields must contain the same nonempty behavior labels")
        return self


def verify_realized_update_projection(
    run_dir: Path,
    *,
    step: int,
    expected_eta_t: float,
) -> RealizedProjectionVerification:
    """Reproduce one cell's realized-update projections from consecutive adapter checkpoints."""
    run_dir = Path(run_dir)
    _validate_request(run_dir=run_dir, step=step, expected_eta_t=expected_eta_t)

    step_dir = run_dir / "gradients" / f"step_{step:06d}"
    theta_t_path = _checkpoint_weights_path(run_dir=run_dir, optimizer_updates=step)
    theta_t_plus_one_path = _checkpoint_weights_path(run_dir=run_dir, optimizer_updates=step + 1)
    return verify_realized_update_projection_from_adapter_paths(
        step_dir=step_dir,
        theta_t_path=theta_t_path,
        theta_t_plus_one_path=theta_t_plus_one_path,
        step=step,
        expected_eta_t=expected_eta_t,
    )


def verify_realized_update_projection_from_adapter_paths(
    *,
    step_dir: Path,
    theta_t_path: Path,
    theta_t_plus_one_path: Path,
    step: int,
    expected_eta_t: float,
) -> RealizedProjectionVerification:
    """Reproduce one cell using explicitly authenticated consecutive adapter files."""
    step_dir = Path(step_dir)
    theta_t_path = Path(theta_t_path)
    theta_t_plus_one_path = Path(theta_t_plus_one_path)
    _validate_projection_request(step=step, expected_eta_t=expected_eta_t)
    if not step_dir.is_dir():
        raise FileNotFoundError(f"Gradient step directory is missing: {step_dir}")
    for label, path in (("theta_t", theta_t_path), ("theta_t_plus_one", theta_t_plus_one_path)):
        if not path.is_file():
            raise FileNotFoundError(f"Explicit {label} adapter checkpoint is missing: {path}")

    summary_path = step_dir / "summary.json"
    summary = _load_summary(summary_path, expected_step=step, expected_eta_t=expected_eta_t)
    if summary.gradient_storage == "sketches":
        raise ValueError(
            "Exact realized-update projection verification requires full aggregate gradient directions; "
            "this archive stores only SRHT sketches. Sketch-based approximation is not supported here."
        )

    parameter_metadata_path = step_dir / f"attempt_{summary.attempt_id}" / "parameters.json"
    parameter_metadata = _load_parameter_metadata(parameter_metadata_path)
    _canonical_schema_keys(parameter_metadata)
    total_numel = sum(entry.numel for entry in parameter_metadata.parameters)
    directions = _load_directions(
        step_dir=step_dir,
        summary=summary,
        total_numel=total_numel,
    )

    checkpoint_result = compute_checkpoint_delta_projections(
        theta_t_path=theta_t_path,
        theta_t_plus_one_path=theta_t_plus_one_path,
        parameter_metadata=parameter_metadata,
        directions=directions,
    )

    label_evidence: dict[str, LabelProjectionEvidence] = {}
    for label in _DIRECTION_FILENAME:
        if label not in summary.readout_rates:
            continue
        computed = checkpoint_result.checkpoint_projections[label]
        recorded = summary.realized_update_projection[label]
        if _have_opposite_nonzero_signs(computed, recorded):
            raise ValueError(
                f"Realized-update projection for {label!r} disagrees with checkpoints: "
                f"opposite nonzero signs, computed={computed}, recorded={recorded}"
            )
        if not math.isclose(
            computed,
            recorded,
            rel_tol=PROJECTION_REL_TOLERANCE,
            abs_tol=PROJECTION_ABS_TOLERANCE,
        ):
            raise ValueError(
                f"Realized-update projection for {label!r} disagrees with checkpoints: "
                f"computed={computed}, recorded={recorded}"
            )
        label_evidence[label] = LabelProjectionEvidence(
            label=label,
            theta_t_dot=checkpoint_result.theta_t_dots[label],
            theta_t_plus_one_dot=checkpoint_result.theta_t_plus_one_dots[label],
            computed_projection=computed,
            recorded_projection=recorded,
        )

    return RealizedProjectionVerification(
        step=step,
        eta_t=summary.eta_t,
        parameter_count=len(parameter_metadata.parameters),
        total_numel=total_numel,
        labels=label_evidence,
    )


def _validate_request(*, run_dir: Path, step: int, expected_eta_t: float) -> None:
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory is missing: {run_dir}")
    _validate_projection_request(step=step, expected_eta_t=expected_eta_t)


def _validate_projection_request(*, step: int, expected_eta_t: float) -> None:
    if isinstance(step, bool) or not isinstance(step, int):
        raise TypeError(f"step must be an integer, got {type(step).__name__}")
    if step < 0 or step >= TOTAL_STEPS:
        raise ValueError(f"step must be in [0, {TOTAL_STEPS}), got {step}")
    if isinstance(expected_eta_t, bool) or not isinstance(expected_eta_t, float):
        raise TypeError(f"expected_eta_t must be a float, got {type(expected_eta_t).__name__}")
    if not math.isfinite(expected_eta_t) or expected_eta_t < 0.0:
        raise ValueError(f"expected_eta_t must be finite and nonnegative, got {expected_eta_t}")


def _load_summary(path: Path, *, expected_step: int, expected_eta_t: float) -> StepSummary:
    if not path.is_file():
        raise FileNotFoundError(f"Step summary is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Step summary must contain a JSON object: {path}")
    raw_step = payload.get("step")
    if isinstance(raw_step, bool) or not isinstance(raw_step, int):
        raise TypeError(f"Summary step must be an integer, got {type(raw_step).__name__}")
    if raw_step != expected_step:
        raise ValueError(f"Summary step={raw_step}, expected {expected_step}")
    raw_eta_t = payload.get("eta_t")
    if isinstance(raw_eta_t, bool) or not isinstance(raw_eta_t, float):
        raise TypeError(f"Summary eta_t must be a float, got {type(raw_eta_t).__name__}")
    if raw_eta_t != expected_eta_t:
        raise ValueError(f"Summary eta_t={raw_eta_t}, expected {expected_eta_t}")
    raw_projections = payload.get("realized_update_projection")
    if isinstance(raw_projections, dict):
        for label, value in raw_projections.items():
            if isinstance(value, bool) or not isinstance(value, float):
                raise TypeError(
                    f"Summary realized_update_projection[{label!r}] must be a float, got {type(value).__name__}"
                )
    return StepSummary.model_validate(payload)


def _have_opposite_nonzero_signs(left: float, right: float) -> bool:
    # Positive and negative zero encode the same mathematical projection and are deliberately equivalent.
    return left != 0.0 and right != 0.0 and math.copysign(1.0, left) != math.copysign(1.0, right)


def _load_parameter_metadata(path: Path) -> ParameterMetadataFile:
    if not path.is_file():
        raise FileNotFoundError(f"Parameter metadata is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return ParameterMetadataFile.model_validate(payload)


def load_readout_gradient_direction(path: Path, *, total_numel: int) -> torch.Tensor:
    """Validate and memory-map one full aggregate without materializing a float32 copy."""
    if not path.is_file():
        raise FileNotFoundError(f"Readout direction is missing: {path}")
    direction = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(direction, torch.Tensor):
        raise TypeError(f"Readout direction must contain one tensor: {path}")
    if direction.numel() != total_numel:
        raise ValueError(f"Readout direction {path.name} has {direction.numel()} elements, expected {total_numel}")
    if direction.dtype != torch.bfloat16 or direction.ndim != 1 or not torch.isfinite(direction).all():
        raise ValueError(f"Readout direction {path.name} must be a finite flat bf16 tensor")
    return direction


def _load_directions(
    *,
    step_dir: Path,
    summary: StepSummary,
    total_numel: int,
) -> dict[str, torch.Tensor]:
    recorded_by_path = {artifact.relative_path: artifact for artifact in summary.derived_artifacts}
    directions: dict[str, torch.Tensor] = {}
    for label in _DIRECTION_FILENAME:
        if label not in summary.readout_rates:
            continue
        filename = _DIRECTION_FILENAME[label]
        path = step_dir / filename
        if filename not in recorded_by_path:
            raise ValueError(f"Step summary omits readout direction {filename}")
        direction = load_readout_gradient_direction(path, total_numel=total_numel)
        directions[label] = direction.to(torch.float32)
    return directions


def _checkpoint_weights_path(*, run_dir: Path, optimizer_updates: int) -> Path:
    checkpoint_name = "theta0_adapter" if optimizer_updates == 0 else f"checkpoint-{optimizer_updates}"
    path = run_dir / "run" / "checkpoints" / checkpoint_name / _ADAPTER_WEIGHTS_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"Adapter checkpoint is missing: {path}")
    return path


def compute_checkpoint_delta_projections(
    *,
    theta_t_path: Path,
    theta_t_plus_one_path: Path,
    parameter_metadata: ParameterMetadataFile,
    directions: dict[str, torch.Tensor],
) -> CheckpointProjectionResult:
    if not directions:
        raise ValueError("directions must be nonempty")
    total_numel = sum(entry.numel for entry in parameter_metadata.parameters)
    for label, direction in directions.items():
        if not label:
            raise ValueError("direction labels must be nonempty")
        if (
            direction.device.type != "cpu"
            or direction.dtype != torch.float32
            or direction.ndim != 1
            or direction.numel() != total_numel
            or not torch.isfinite(direction).all()
        ):
            raise ValueError(f"direction {label!r} must be a finite flat CPU fp32 tensor of length {total_numel}")
    schema_keys = _canonical_schema_keys(parameter_metadata)
    theta_t_dots = {label: 0.0 for label in directions}
    theta_t_plus_one_dots = {label: 0.0 for label in directions}
    checkpoint_projections = {label: 0.0 for label in directions}

    with (
        safe_open(theta_t_path, framework="pt", device="cpu") as theta_t_file,
        safe_open(theta_t_plus_one_path, framework="pt", device="cpu") as theta_t_plus_one_file,
    ):
        theta_t_keys = _canonical_checkpoint_keys(theta_t_file.keys(), path=theta_t_path)
        theta_t_plus_one_keys = _canonical_checkpoint_keys(
            theta_t_plus_one_file.keys(),
            path=theta_t_plus_one_path,
        )
        _require_bijective_keys(schema_keys=schema_keys, checkpoint_keys=theta_t_keys, path=theta_t_path)
        _require_bijective_keys(
            schema_keys=schema_keys,
            checkpoint_keys=theta_t_plus_one_keys,
            path=theta_t_plus_one_path,
        )

        for entry in parameter_metadata.parameters:
            canonical_key = _canonical_adapter_key(entry.parameter_name)
            theta_t = theta_t_file.get_tensor(theta_t_keys[canonical_key])
            theta_t_plus_one = theta_t_plus_one_file.get_tensor(theta_t_plus_one_keys[canonical_key])
            _validate_checkpoint_tensor_pair(
                parameter_name=entry.parameter_name,
                expected_shape=entry.shape,
                theta_t=theta_t,
                theta_t_plus_one=theta_t_plus_one,
            )
            theta_t_flat = rearrange(theta_t.detach().float(), "... -> (...)")
            theta_t_plus_one_flat = rearrange(theta_t_plus_one.detach().float(), "... -> (...)")
            parameter_delta = theta_t_plus_one_flat - theta_t_flat
            for label in directions:
                direction_slice = directions[label][entry.offset : entry.offset + entry.numel]
                theta_t_dots[label] += float(torch.dot(theta_t_flat, direction_slice).item())
                theta_t_plus_one_dots[label] += float(torch.dot(theta_t_plus_one_flat, direction_slice).item())
                checkpoint_projections[label] += float(torch.dot(parameter_delta, direction_slice).item())

    return CheckpointProjectionResult(
        theta_t_dots=theta_t_dots,
        theta_t_plus_one_dots=theta_t_plus_one_dots,
        checkpoint_projections=checkpoint_projections,
    )


def _canonical_schema_keys(parameter_metadata: ParameterMetadataFile) -> dict[str, str]:
    canonical: dict[str, str] = {}
    for entry in parameter_metadata.parameters:
        if ".lora_A." not in entry.parameter_name and ".lora_B." not in entry.parameter_name:
            raise ValueError(f"Parameter schema contains a non-LoRA A/B parameter: {entry.parameter_name!r}")
        canonical_key = _canonical_adapter_key(entry.parameter_name)
        if canonical_key in canonical:
            raise ValueError(
                "Parameter schema names collide after PEFT adapter canonicalization: "
                f"{canonical[canonical_key]!r} and {entry.parameter_name!r} -> {canonical_key!r}"
            )
        canonical[canonical_key] = entry.parameter_name
    return canonical


def _canonical_checkpoint_keys(raw_keys: Iterable[str], *, path: Path) -> dict[str, str]:
    canonical: dict[str, str] = {}
    for raw_key in raw_keys:
        canonical_key = _canonical_adapter_key(raw_key)
        if canonical_key in canonical:
            raise ValueError(
                f"Checkpoint keys collide after canonicalization in {path}: "
                f"{canonical[canonical_key]!r} and {raw_key!r} -> {canonical_key!r}"
            )
        canonical[canonical_key] = raw_key
    return canonical


def _canonical_adapter_key(raw_name: str) -> str:
    normalized = normalize_parameter_name(raw_name)
    normalized, replacement_count = _DEFAULT_ADAPTER_SEGMENT.subn(r"\1\2.", normalized)
    if replacement_count > 1:
        raise ValueError(f"Adapter key contains repeated default-adapter segments: {raw_name!r}")
    return normalized


def _require_bijective_keys(*, schema_keys: dict[str, str], checkpoint_keys: dict[str, str], path: Path) -> None:
    schema_key_set = set(schema_keys)
    checkpoint_key_set = set(checkpoint_keys)
    if checkpoint_key_set != schema_key_set:
        raise ValueError(
            f"Adapter checkpoint keys do not match parameters.json in {path}: "
            f"missing={sorted(schema_key_set - checkpoint_key_set)}, "
            f"extra={sorted(checkpoint_key_set - schema_key_set)}"
        )


def _validate_checkpoint_tensor_pair(
    *,
    parameter_name: str,
    expected_shape: list[int],
    theta_t: torch.Tensor,
    theta_t_plus_one: torch.Tensor,
) -> None:
    if list(theta_t.shape) != expected_shape or list(theta_t_plus_one.shape) != expected_shape:
        raise ValueError(
            f"Checkpoint shape mismatch for {parameter_name!r}: "
            f"theta_t={list(theta_t.shape)}, theta_t_plus_one={list(theta_t_plus_one.shape)}, "
            f"parameters.json={expected_shape}"
        )
    if theta_t.dtype != _EXPECTED_PARAMETER_DTYPE or theta_t_plus_one.dtype != _EXPECTED_PARAMETER_DTYPE:
        raise TypeError(
            f"Checkpoint tensor {parameter_name!r} must be bfloat16, got "
            f"theta_t={theta_t.dtype}, theta_t_plus_one={theta_t_plus_one.dtype}"
        )
