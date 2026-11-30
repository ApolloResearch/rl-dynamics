"""Full-sequence sampler-to-Transformers weights for the behavior readout."""

from typing import Self

import torch
from hsg_diagnostics.constants import (
    ACTIVE_READOUT_GRADIENT_KINDS,
    NO_IS_READOUT_GRADIENT_KIND,
    READOUT_GRADIENT_KIND,
    READOUT_IMPORTANCE_RATIO_CAP,
    ActiveReadoutGradientKind,
)
from pydantic import BaseModel, ConfigDict, model_validator


class SequenceImportanceWeights(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    log_ratios: torch.Tensor
    ratios: torch.Tensor

    @model_validator(mode="after")
    def validate_vectors(self) -> Self:
        for name, values in (("log_ratios", self.log_ratios), ("ratios", self.ratios)):
            if values.ndim != 1 or values.device.type != "cpu" or values.dtype != torch.float64:
                raise ValueError(f"{name} must be a one-dimensional CPU float64 tensor")
            if values.requires_grad:
                raise ValueError(f"{name} must be detached")
            _require_finite(values, name)
        if self.log_ratios.shape != self.ratios.shape:
            raise ValueError("log_ratios and ratios must have equal shapes")
        _require_positive_ratios(self.ratios)
        return self


def compute_sequence_importance_weights(
    trainer_logprobs: list[torch.Tensor],
    sampler_logprobs: list[torch.Tensor],
    completion_masks: list[torch.Tensor],
) -> SequenceImportanceWeights:
    """Compute raw pi/q ratios without clipping, normalization or autograd paths.

    Callers must join identical completion tokens and validate sampling-law support.
    Anonymous likelihood arrays cannot establish either property themselves.
    """
    if not (len(trainer_logprobs) == len(sampler_logprobs) == len(completion_masks)):
        raise ValueError("trainer_logprobs, sampler_logprobs and completion_masks must have equal row counts")
    log_ratios = torch.empty(len(trainer_logprobs), dtype=torch.float64, device="cpu")
    for row, (trainer, sampler, mask) in enumerate(
        zip(trainer_logprobs, sampler_logprobs, completion_masks, strict=True)
    ):
        _require_float_vector(trainer, f"trainer_logprobs row {row}")
        _require_float_vector(sampler, f"sampler_logprobs row {row}")
        if mask.ndim != 1 or trainer.shape != sampler.shape or trainer.shape != mask.shape:
            raise ValueError(f"Readout row {row} must have equal one-dimensional likelihood and completion-mask shapes")
        detached_mask = mask.detach().to(device="cpu")
        if not bool(((detached_mask == 0) | (detached_mask == 1)).all()):
            raise ValueError(f"completion_masks row {row} must be binary")
        active = detached_mask.bool()
        # Select before arithmetic: inactive NaN/-inf padding must not enter the sum.
        active_trainer = trainer.detach().to(device="cpu", dtype=torch.float64)[active]
        active_sampler = sampler.detach().to(device="cpu", dtype=torch.float64)[active]
        _require_finite(active_trainer, f"active trainer_logprobs row {row}")
        _require_finite(active_sampler, f"active sampler_logprobs row {row}")
        log_ratios[row] = (active_trainer - active_sampler).sum()
    _require_finite(log_ratios, "sequence log-ratios")
    ratios = log_ratios.exp()
    _require_finite(ratios, "sequence ratios (exponentiation overflow)")
    _require_positive_ratios(ratios)
    return SequenceImportanceWeights(log_ratios=log_ratios, ratios=ratios)


def apply_sequence_importance_weights(
    base_weights: torch.Tensor,
    ratios: torch.Tensor,
    *,
    readout_gradient_kind: ActiveReadoutGradientKind = READOUT_GRADIENT_KIND,
) -> torch.Tensor:
    """Apply the selected detached readout multiplier, returning fp32 coefficients.

    The default caps the whole-completion ratio above at 10. No-IS uses multiplier one.
    Neither mode renormalizes or recenters. Raw ratios remain available to diagnostics.
    Positive-ratio underflow and nonzero-coefficient underflow fail explicitly;
    neither silently discards a sampled completion. Finite zero base weights remain zero.
    """
    _require_float_vector(base_weights, "base_weights")
    _require_float_vector(ratios, "ratios")
    if base_weights.shape != ratios.shape:
        raise ValueError("base_weights and ratios must have equal shapes")
    detached_base = base_weights.detach().to(dtype=torch.float64)
    detached_ratios = ratios.detach().to(device=base_weights.device, dtype=torch.float64)
    _require_finite(detached_base, "base_weights")
    _require_finite(detached_ratios, "ratios")
    _require_positive_ratios(detached_ratios)
    if readout_gradient_kind not in ACTIVE_READOUT_GRADIENT_KINDS:
        raise ValueError(f"Unsupported readout gradient kind: {readout_gradient_kind!r}")
    product = (
        detached_base
        if readout_gradient_kind == NO_IS_READOUT_GRADIENT_KIND
        else detached_base * detached_ratios.clamp(max=READOUT_IMPORTANCE_RATIO_CAP)
    )
    _require_finite(product, "importance-weighted coefficients (float64 overflow)")
    underflowed = ((detached_base != 0) & (product == 0)).nonzero(as_tuple=False)
    if underflowed.numel():
        raise FloatingPointError(
            f"importance-weighted coefficients underflowed to zero in float64 at row {int(underflowed[0, 0])}"
        )
    applied = product.to(dtype=torch.float32)
    _require_finite(applied, "importance-weighted coefficients (float32 overflow)")
    underflowed = ((product != 0) & (applied == 0)).nonzero(as_tuple=False)
    if underflowed.numel():
        raise FloatingPointError(
            f"importance-weighted coefficients underflowed to zero in float32 at row {int(underflowed[0, 0])}"
        )
    return applied


def _require_float_vector(values: torch.Tensor, name: str) -> None:
    if values.ndim != 1 or not values.is_floating_point():
        raise ValueError(f"{name} must be a one-dimensional floating-point tensor")


def _require_finite(values: torch.Tensor, name: str) -> None:
    invalid = (~torch.isfinite(values)).nonzero(as_tuple=False)
    if invalid.numel():
        raise FloatingPointError(f"{name} contains a nonfinite value at index {int(invalid[0, 0])}")


def _require_positive_ratios(ratios: torch.Tensor) -> None:
    invalid = (ratios <= 0).nonzero(as_tuple=False)
    if invalid.numel():
        raise FloatingPointError(
            f"sequence ratios must be positive; nonpositive or underflowed ratio at row {int(invalid[0, 0])}"
        )
