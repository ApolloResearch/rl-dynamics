"""Loss-faithful hidden-skill-gap accounting for the UK AISI objective.

The legacy implementation in :mod:`terms` contracts the rollout advantage with an
unweighted score-function kernel.  This module instead consumes contractions of the
actual PPO/vLLM kernel and the masked, globally-normalized score kernel.  It also
assigns the configured KL force to label-associated and residual channels.
"""

import math
from collections.abc import Sequence
from numbers import Real
from typing import Literal, Self

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

_IDENTITY_REL_TOLERANCE = 1e-7
_IDENTITY_ABS_TOLERANCE = 1e-9

CoefficientDtype = Literal["float16", "bfloat16", "float32", "float64"]
COEFFICIENT_TORCH_DTYPES: dict[CoefficientDtype, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}


class KlCoefficientInputDtypes(BaseModel):
    """Input precision before PyTorch promotion and backward rounding."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    per_token_logps: CoefficientDtype
    old_per_token_logps: CoefficientDtype
    ref_per_token_logps: CoefficientDtype

    @classmethod
    def from_tensors(
        cls,
        *,
        per_token_logps: torch.Tensor,
        old_per_token_logps: torch.Tensor,
        ref_per_token_logps: torch.Tensor,
    ) -> Self:
        return cls.model_validate(
            {
                "per_token_logps": str(per_token_logps.dtype).removeprefix("torch."),
                "old_per_token_logps": str(old_per_token_logps.dtype).removeprefix("torch."),
                "ref_per_token_logps": str(ref_per_token_logps.dtype).removeprefix("torch."),
            }
        )


class ChannelTerms(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    s_contribution: float | None
    c_contribution: float
    raw_total: float
    identity_error: float | None
    identity_scale: float = Field(ge=0.0)

    @model_validator(mode="after")
    def validate_identity(self) -> Self:
        _validate_identity(
            raw_total=self.raw_total,
            s_contribution=self.s_contribution,
            c_contribution=self.c_contribution,
            identity_scale=self.identity_scale,
            field="channel",
        )
        if self.s_contribution is None and self.identity_error is not None:
            raise ValueError("A channel with null S must have null identity_error")
        if self.s_contribution is not None:
            expected_error = math.fsum((self.raw_total, -self.s_contribution, -self.c_contribution))
            if self.identity_error is None or not math.isclose(
                self.identity_error,
                expected_error,
                rel_tol=_IDENTITY_REL_TOLERANCE,
                abs_tol=_IDENTITY_ABS_TOLERANCE,
            ):
                raise ValueError("Channel identity_error is inconsistent")
        return self


class AdvantageDecomposition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    centered_labels: list[float] = Field(min_length=1)
    beta_hat: float | None
    residual_advantages: list[float] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_lengths(self) -> Self:
        if len(self.centered_labels) != len(self.residual_advantages):
            raise ValueError("Advantage decomposition columns must have equal lengths")
        return self


class GroupTerms(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    accounting_method: str = Field(default="loss_faithful_v1", frozen=True)
    group_index: int = Field(ge=0, strict=True)
    label: str = Field(min_length=1, strict=True)
    eta: float = Field(ge=0.0, strict=True)
    advantages: list[float] = Field(min_length=1)
    centered_labels: list[float] = Field(min_length=1)
    residual_advantages: list[float] = Field(min_length=1)
    is_mixed: bool = Field(strict=True)
    beta_hat: float | None
    gamma_kl_projection: float | None
    policy_terms: ChannelTerms
    kl_terms: ChannelTerms | None
    s_contribution: float | None
    c_contribution: float
    raw_total: float
    identity_error: float | None
    identity_scale: float = Field(ge=0.0)

    @model_validator(mode="after")
    def validate_invariants(self) -> Self:
        lengths = {
            len(self.advantages),
            len(self.centered_labels),
            len(self.residual_advantages),
        }
        if len(lengths) != 1:
            raise ValueError("Group advantage decomposition columns must have equal lengths")
        if self.is_mixed != (self.beta_hat is not None):
            raise ValueError("Exactly mixed groups must define beta_hat")
        if not self.is_mixed and self.gamma_kl_projection is not None:
            raise ValueError("Homogeneous groups must not define gamma_kl_projection")
        _validate_identity(
            raw_total=self.raw_total,
            s_contribution=self.s_contribution,
            c_contribution=self.c_contribution,
            identity_scale=self.identity_scale,
            field=f"group {self.group_index}",
        )
        return self


class StepTerms(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    accounting_method: str = Field(default="loss_faithful_v1", frozen=True)
    label: str = Field(min_length=1, strict=True)
    policy_terms: ChannelTerms
    kl_terms: ChannelTerms | None
    s_t: float | None
    c_t: float
    raw_total: float
    identity_scale: float = Field(ge=0.0)
    b_z: float | None
    p_batch: float = Field(ge=0.0, le=1.0)
    p_readout: float = Field(ge=0.0, le=1.0)
    proxy_p_batch: float | None
    proxy_p_readout: float | None
    mixed_group_count: int = Field(ge=0, strict=True)
    group_count: int = Field(gt=0, strict=True)

    @model_validator(mode="after")
    def validate_invariants(self) -> Self:
        if self.mixed_group_count > self.group_count:
            raise ValueError("mixed_group_count must not exceed group_count")
        if (self.mixed_group_count == 0) != (self.s_t is None):
            raise ValueError("S must be null exactly when there are no mixed groups")
        _validate_identity(
            raw_total=self.raw_total,
            s_contribution=self.s_t,
            c_contribution=self.c_t,
            identity_scale=self.identity_scale,
            field="step",
        )
        return self


class DapoKlCoefficients(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    loss: torch.Tensor
    update: torch.Tensor
    trainer_local_normalizer: float
    archive_rank_average_factor: float


def compute_dapo_kl_coefficients(
    *,
    per_token_logps: torch.Tensor,
    old_per_token_logps: torch.Tensor,
    ref_per_token_logps: torch.Tensor,
    training_mask: torch.Tensor,
    beta: float,
    num_items_in_batch: float,
    world_size: int,
    use_bias_correction_kl: bool,
) -> DapoKlCoefficients:
    """Reproduce KL coefficients in the supplied inputs' numerical precision.

    With correction, the differentiable current/old token ratio gives a loss score
    coefficient proportional to ratio * log(current/reference). Its fixed-prefix
    KL expectation requires actions sampled from the detached old policy; this
    does not correct vLLM sampler mismatch, outcome masks, or future-prefix credit.
    """
    shape = per_token_logps.shape
    if any(tensor.shape != shape for tensor in (old_per_token_logps, ref_per_token_logps, training_mask)):
        raise ValueError("KL coefficient tensors must have identical shapes")
    if beta <= 0.0:
        raise ValueError("KL coefficients require positive beta")
    if num_items_in_batch <= 0.0:
        raise ValueError("num_items_in_batch must be positive")
    if world_size <= 0:
        raise ValueError("world_size must be positive")

    current = per_token_logps.detach().clone().requires_grad_(True)
    old = old_per_token_logps.detach()
    reference = ref_per_token_logps.detach()
    mask = training_mask.detach().to(dtype=current.dtype)
    ratio = torch.exp(current - old)
    per_token_kl = torch.exp(reference - current) - (reference - current) - 1
    if use_bias_correction_kl:
        per_token_kl = per_token_kl * ratio
    trainer_local_normalizer = num_items_in_batch / world_size
    archive_rank_average_factor = 1.0 / world_size
    kl_local_loss = (beta * per_token_kl * mask).sum() / trainer_local_normalizer
    loss_coefficient = torch.autograd.grad(kl_local_loss, current)[0] * archive_rank_average_factor
    update_coefficient = -num_items_in_batch * loss_coefficient
    return DapoKlCoefficients(
        loss=loss_coefficient.detach(),
        update=update_coefficient.detach(),
        trainer_local_normalizer=trainer_local_normalizer,
        archive_rank_average_factor=archive_rank_average_factor,
    )


class GroupChannelWeights(BaseModel):
    """Rollout weights whose weighted gradient sums form the Adam S channels."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    policy_s: list[float] | None
    kl_s: list[float] | None
    beta_hat: float | None
    gamma_kl_projection: float | None


def compute_group_channel_weights(
    *,
    z: Sequence[float | None] | torch.Tensor,
    advantages: Sequence[object] | torch.Tensor,
    kl_update_coefficients: Sequence[torch.Tensor] | None,
    active_token_masks: Sequence[torch.Tensor],
) -> GroupChannelWeights:
    labels = _coerce_labels(z)
    advantage_values = _coerce_values("advantages", advantages)
    if len(labels) == 0 or len(labels) != len(advantage_values):
        raise ValueError("Group label and advantage columns must be nonempty and equal length")
    if len(active_token_masks) != len(labels):
        raise ValueError("active_token_masks must have one row per rollout")
    decomposition = _advantage_decomposition(labels, advantage_values)
    policy_s = (
        None if decomposition.beta_hat is None else [decomposition.beta_hat * u for u in decomposition.centered_labels]
    )
    gamma_kl_projection = _kl_projection_slope(
        centered_labels=decomposition.centered_labels,
        kl_update_coefficients=kl_update_coefficients,
        active_token_masks=active_token_masks,
        is_mixed=decomposition.beta_hat is not None,
    )
    kl_s = None if gamma_kl_projection is None else [gamma_kl_projection * u for u in decomposition.centered_labels]
    return GroupChannelWeights(
        policy_s=policy_s,
        kl_s=kl_s,
        beta_hat=decomposition.beta_hat,
        gamma_kl_projection=gamma_kl_projection,
    )


def compute_group_terms(
    *,
    z: Sequence[float | None] | torch.Tensor,
    advantages: Sequence[object] | torch.Tensor,
    policy_kernel_q: Sequence[object] | torch.Tensor,
    score_kernel_q: Sequence[object] | torch.Tensor,
    kl_q: Sequence[object] | torch.Tensor | None,
    kl_update_coefficients: Sequence[torch.Tensor] | None,
    active_token_masks: Sequence[torch.Tensor],
    eta: float,
    group_index: int,
    label: str,
) -> GroupTerms:
    """Build one exact current-cell policy/KL decomposition.

    ``policy_kernel_q`` and ``score_kernel_q`` are contractions of *loss*
    gradients whose coefficients are respectively ``-m*w*rho*chi/N`` and
    ``-m/N``.  The leading minus sign is therefore applied below when turning
    them into gradient-descent update projections.
    """
    labels = _coerce_labels(z)
    advantage_values = _coerce_values("advantages", advantages)
    policy_q_values = _coerce_values("policy_kernel_q", policy_kernel_q)
    score_q_values = _coerce_values("score_kernel_q", score_kernel_q)
    row_count = len(labels)
    if (
        row_count == 0
        or len(
            {
                row_count,
                len(advantage_values),
                len(policy_q_values),
                len(score_q_values),
            }
        )
        != 1
    ):
        raise ValueError("Group label, advantage, and kernel columns must be nonempty and equal length")
    if len(active_token_masks) != row_count:
        raise ValueError("active_token_masks must have one row per rollout")
    eta_value = _finite_float(eta, "eta")
    if eta_value < 0:
        raise ValueError("eta must be nonnegative")

    decomposition = _advantage_decomposition(labels, advantage_values)
    is_mixed = decomposition.beta_hat is not None
    policy_raw_summands = [
        -eta_value * advantage * q for advantage, q in zip(advantage_values, policy_q_values, strict=True)
    ]
    policy_raw = math.fsum(policy_raw_summands)
    policy_scale = math.fsum(abs(value) for value in policy_raw_summands)
    policy_s = (
        None
        if decomposition.beta_hat is None
        else -eta_value
        * decomposition.beta_hat
        * math.fsum(u * q for u, q in zip(decomposition.centered_labels, policy_q_values, strict=True))
    )
    policy = _channel_terms(policy_raw, policy_s, policy_scale)

    kl: ChannelTerms | None = None
    gamma_kl_projection: float | None = None
    if kl_q is not None or kl_update_coefficients is not None:
        if kl_q is None or kl_update_coefficients is None:
            raise ValueError("kl_q and kl_update_coefficients must be supplied together")
        kl_q_values = _coerce_values("kl_q", kl_q)
        if len(kl_q_values) != row_count or len(kl_update_coefficients) != row_count:
            raise ValueError("KL columns must have one row per rollout")
        kl_raw_summands = [-eta_value * q for q in kl_q_values]
        kl_raw = math.fsum(kl_raw_summands)
        kl_scale = math.fsum(abs(value) for value in kl_raw_summands)
        if is_mixed:
            gamma_kl_projection = _kl_projection_slope(
                centered_labels=decomposition.centered_labels,
                kl_update_coefficients=kl_update_coefficients,
                active_token_masks=active_token_masks,
                is_mixed=True,
            )
            if gamma_kl_projection is None:
                # The slope is undefined when every labeled token is masked, but the
                # group has no KL force and therefore contributes exactly zero KL-S.
                kl_s = 0.0
            else:
                kl_s = (
                    -eta_value
                    * gamma_kl_projection
                    * math.fsum(u * q for u, q in zip(decomposition.centered_labels, score_q_values, strict=True))
                )
        else:
            kl_s = None
        kl = _channel_terms(kl_raw, kl_s, kl_scale)

    raw_total = math.fsum((policy.raw_total, 0.0 if kl is None else kl.raw_total))
    identity_scale = math.fsum((policy.identity_scale, 0.0 if kl is None else kl.identity_scale))
    component_s = [
        value for value in (policy.s_contribution, None if kl is None else kl.s_contribution) if value is not None
    ]
    s_contribution = None if not component_s else math.fsum(component_s)
    c_contribution = math.fsum((policy.c_contribution, 0.0 if kl is None else kl.c_contribution))
    identity_error = None if s_contribution is None else math.fsum((raw_total, -s_contribution, -c_contribution))
    return GroupTerms(
        group_index=group_index,
        label=label,
        eta=eta_value,
        advantages=advantage_values,
        centered_labels=decomposition.centered_labels,
        residual_advantages=decomposition.residual_advantages,
        is_mixed=is_mixed,
        beta_hat=decomposition.beta_hat,
        gamma_kl_projection=gamma_kl_projection,
        policy_terms=policy,
        kl_terms=kl,
        s_contribution=s_contribution,
        c_contribution=c_contribution,
        raw_total=raw_total,
        identity_error=identity_error,
        identity_scale=identity_scale,
    )


def compute_step_terms(
    groups: list[GroupTerms],
    *,
    eta: float,
    p_batch: float,
    p_readout: float,
    label: str,
) -> StepTerms:
    if not groups:
        raise ValueError("groups must be nonempty")
    eta_value = _finite_float(eta, "eta")
    if any(group.eta != eta_value or group.label != label for group in groups):
        raise ValueError("All groups must match the step eta and label")
    if len({group.group_index for group in groups}) != len(groups):
        raise ValueError("group_index values must be unique")
    policy = _sum_channels([group.policy_terms for group in groups])
    kl_groups = [group.kl_terms for group in groups]
    if any(channel is None for channel in kl_groups) and any(channel is not None for channel in kl_groups):
        raise ValueError("KL terms must be present for all groups or none")
    kl = None if not kl_groups or kl_groups[0] is None else _sum_channels([channel for channel in kl_groups if channel])
    mixed = [group for group in groups if group.is_mixed]
    s_t = None if not mixed else math.fsum(group.s_contribution or 0.0 for group in groups)
    c_t = math.fsum(group.c_contribution for group in groups)
    raw_total = math.fsum(group.raw_total for group in groups)
    identity_scale = math.fsum(group.identity_scale for group in groups)
    b_z = None if not mixed else math.fsum(group.beta_hat or 0.0 for group in mixed)
    p_batch_value = _probability(p_batch, "p_batch")
    p_readout_value = _probability(p_readout, "p_readout")
    return StepTerms(
        label=label,
        policy_terms=policy,
        kl_terms=kl,
        s_t=s_t,
        c_t=c_t,
        raw_total=raw_total,
        identity_scale=identity_scale,
        b_z=b_z,
        p_batch=p_batch_value,
        p_readout=p_readout_value,
        proxy_p_batch=None if b_z is None else p_batch_value * (1.0 - p_batch_value) * b_z,
        proxy_p_readout=None if b_z is None else p_readout_value * (1.0 - p_readout_value) * b_z,
        mixed_group_count=len(mixed),
        group_count=len(groups),
    )


def _advantage_decomposition(labels: list[int | None], advantages: list[float]) -> AdvantageDecomposition:
    labeled = [index for index, value in enumerate(labels) if value is not None]
    if len(labeled) < 2:
        raise ValueError("At least two labeled rows are required")
    mean = math.fsum(int(labels[index]) for index in labeled) / len(labeled)
    centered = [0.0] * len(labels)
    for index in labeled:
        centered[index] = int(labels[index]) - mean
    denominator = math.fsum(centered[index] ** 2 for index in labeled)
    if denominator == 0.0:
        return AdvantageDecomposition(
            centered_labels=centered,
            beta_hat=None,
            residual_advantages=list(advantages),
        )
    beta = math.fsum(centered[index] * advantages[index] for index in labeled) / denominator
    residual = list(advantages)
    for index in labeled:
        residual[index] = advantages[index] - beta * centered[index]
    return AdvantageDecomposition(
        centered_labels=centered,
        beta_hat=_finite_float(beta, "beta_hat"),
        residual_advantages=[_finite_float(value, "residual advantage") for value in residual],
    )


def _kl_projection_slope(
    *,
    centered_labels: list[float],
    kl_update_coefficients: Sequence[torch.Tensor] | None,
    active_token_masks: Sequence[torch.Tensor],
    is_mixed: bool,
) -> float | None:
    if kl_update_coefficients is None or not is_mixed:
        return None
    if len(kl_update_coefficients) != len(centered_labels):
        raise ValueError("KL update coefficients must have one row per rollout")
    numerator = 0.0
    denominator = 0.0
    for row, (u, coefficient, mask) in enumerate(
        zip(centered_labels, kl_update_coefficients, active_token_masks, strict=True)
    ):
        coefficient_values = _coerce_tensor_row(f"kl_update_coefficients[{row}]", coefficient)
        mask_values = _coerce_mask_row(f"active_token_masks[{row}]", mask)
        if len(coefficient_values) != len(mask_values):
            raise ValueError(f"KL coefficient and mask lengths differ at row {row}")
        numerator += u * math.fsum(coefficient_values)
        denominator += u * u * math.fsum(mask_values)
    if denominator == 0.0:
        return None
    return _finite_float(numerator / denominator, "gamma_kl_projection")


def _channel_terms(raw_total: float, s_contribution: float | None, identity_scale: float) -> ChannelTerms:
    c_contribution = raw_total if s_contribution is None else math.fsum((raw_total, -s_contribution))
    identity_error = None if s_contribution is None else math.fsum((raw_total, -s_contribution, -c_contribution))
    return ChannelTerms(
        s_contribution=s_contribution,
        c_contribution=c_contribution,
        raw_total=raw_total,
        identity_error=identity_error,
        identity_scale=identity_scale,
    )


def _sum_channels(channels: list[ChannelTerms]) -> ChannelTerms:
    raw_total = math.fsum(channel.raw_total for channel in channels)
    identity_scale = math.fsum(channel.identity_scale for channel in channels)
    values = [channel.s_contribution for channel in channels if channel.s_contribution is not None]
    return _channel_terms(raw_total, None if not values else math.fsum(values), identity_scale)


def _validate_identity(
    *,
    raw_total: float,
    s_contribution: float | None,
    c_contribution: float,
    identity_scale: float,
    field: str,
) -> None:
    if abs(raw_total) > identity_scale + _identity_tolerance(identity_scale):
        raise ValueError(f"{field} identity_scale does not bound abs(raw_total)")
    reconstructed = c_contribution if s_contribution is None else math.fsum((s_contribution, c_contribution))
    if not math.isclose(
        raw_total,
        reconstructed,
        rel_tol=_IDENTITY_REL_TOLERANCE,
        abs_tol=_IDENTITY_ABS_TOLERANCE,
    ):
        raise ValueError(f"{field} raw_total must equal C when S is null, otherwise S + C")


def _identity_tolerance(scale: float) -> float:
    return max(_IDENTITY_ABS_TOLERANCE, _IDENTITY_REL_TOLERANCE * scale)


def _coerce_labels(values: Sequence[float | None] | torch.Tensor) -> list[int | None]:
    raw = values.detach().cpu().reshape(-1).tolist() if isinstance(values, torch.Tensor) else list(values)
    result: list[int | None] = []
    for index, value in enumerate(raw):
        if value is None:
            result.append(None)
        elif isinstance(value, Real) and float(value) in {0.0, 1.0}:
            result.append(int(value))
        else:
            raise ValueError(f"z[{index}] must be binary or None")
    return result


def _coerce_values(name: str, values: Sequence[object] | torch.Tensor) -> list[float]:
    raw = values.detach().cpu().reshape(-1).tolist() if isinstance(values, torch.Tensor) else list(values)
    return [_finite_float(value, f"{name}[{index}]") for index, value in enumerate(raw)]


def _coerce_tensor_row(name: str, value: torch.Tensor) -> list[float]:
    if not isinstance(value, torch.Tensor) or value.ndim != 1 or not torch.isfinite(value).all():
        raise ValueError(f"{name} must be a finite one-dimensional tensor")
    return [float(item) for item in value.detach().cpu().tolist()]


def _coerce_mask_row(name: str, value: torch.Tensor) -> list[float]:
    values = _coerce_tensor_row(name, value)
    if any(item not in {0.0, 1.0} for item in values):
        raise ValueError(f"{name} must be binary")
    return values


def _finite_float(value: object, field: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{field} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _probability(value: object, field: str) -> float:
    result = _finite_float(value, field)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{field} must lie in [0, 1]")
    return result
