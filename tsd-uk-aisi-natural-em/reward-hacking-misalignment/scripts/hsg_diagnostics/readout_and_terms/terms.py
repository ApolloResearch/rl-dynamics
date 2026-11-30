"""Calculate how a training update is predicted to change a measured behavior.

For each answer group, the code separates the prediction into a label-associated
part (S) and a remainder (C), then combines groups for the step. It also handles
rows excluded from training, builds fixed-test-set weights, and checks all saved
results.
"""

import math
from collections.abc import Iterable, Sequence
from numbers import Integral, Real
from typing import Self

import torch
from hsg_diagnostics.constants import K_READOUT_PROBLEMS, R_READOUT
from pydantic import BaseModel, ConfigDict, Field, model_validator

_IDENTITY_REL_TOLERANCE = 1e-9
_IDENTITY_ABS_TOLERANCE = 1e-10


class GroupTerms(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    group_index: int = Field(ge=0, strict=True)
    label: str = Field(min_length=1, strict=True)
    eta: float = Field(ge=0.0, strict=True)
    advantages: list[float] = Field(min_length=1)
    advantage_over_group_size: list[float] = Field(min_length=1)
    is_mixed: bool = Field(strict=True)
    beta_hat: float | None
    k_sum: float | None
    s_contribution: float | None
    c_contribution: float
    raw_total: float
    identity_error: float | None
    identity_scale: float = Field(ge=0.0)
    is_mixed_mask_zeroed_raw: bool = Field(strict=True)
    beta_hat_mask_zeroed_raw: float | None
    k_sum_mask_zeroed_raw: float | None
    s_contribution_mask_zeroed_raw: float | None
    c_contribution_mask_zeroed_raw: float
    raw_total_mask_zeroed_raw: float
    identity_error_mask_zeroed_raw: float | None
    identity_scale_mask_zeroed_raw: float = Field(ge=0.0)

    @model_validator(mode="after")
    def validate_invariants(self) -> Self:
        _validate_group_model(self)
        return self


class StepTerms(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    label: str = Field(min_length=1, strict=True)
    s_t: float | None
    c_t: float
    raw_total: float
    identity_scale: float = Field(ge=0.0)
    s_t_mask_zeroed_raw: float | None
    c_t_mask_zeroed_raw: float
    raw_total_mask_zeroed_raw: float
    identity_scale_mask_zeroed_raw: float = Field(ge=0.0)
    b_z: float | None
    p_batch: float = Field(ge=0.0, le=1.0, strict=True)
    p_readout: float = Field(ge=0.0, le=1.0, strict=True)
    proxy_p_batch: float | None
    proxy_p_readout: float | None
    mixed_group_count: int = Field(ge=0, strict=True)
    group_count: int = Field(gt=0, strict=True)

    @model_validator(mode="after")
    def validate_invariants(self) -> Self:
        _validate_step_model(self)
        return self


class _VariantTerms(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    is_mixed: bool
    beta_hat: float | None
    k_sum: float | None
    s_contribution: float | None
    c_contribution: float
    raw_total: float
    identity_error: float | None
    identity_scale: float = Field(ge=0.0)


class _GroupDecomposition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    is_mixed: bool
    beta_hat: float | None
    centered_labels: list[float]
    epsilon_values: list[float]


def compute_readout_weights(
    z: Sequence[float | None] | torch.Tensor,
    problem_index: Sequence[int] | torch.Tensor,
    *,
    question_count: int = K_READOUT_PROBLEMS,
    samples_per_question: int = R_READOUT,
) -> torch.Tensor:
    """Per-row behavior-advantage weights for the readout direction.

    Every row is expected to carry a binary label. A None label marks a row the grader could
    never label: the row is dropped entirely (weight 0.0), its problem's finite-group centering
    correction generalizes to L/(L-1) over that problem's L labeled rows (10 labels -> 10/9),
    and the normalization divides by the total labeled-row count. With complete labels this is
    exactly (samples_per_question / (samples_per_question - 1)) / (question_count * samples_per_question).
    """
    if samples_per_question < 2:
        raise ValueError("samples_per_question must be at least 2")
    labels_raw = _to_one_dimensional_values("z", z)
    problem_indices_raw = _to_one_dimensional_values("problem_index", problem_index)
    if len(labels_raw) == 0:
        raise ValueError("z and problem_index must be non-empty")
    if len(labels_raw) != len(problem_indices_raw):
        raise ValueError(
            f"z and problem_index must have equal lengths, got {len(labels_raw)} and {len(problem_indices_raw)}"
        )

    labels = [
        None if value is None else _coerce_binary_label(value, field="z", index=index)
        for index, value in enumerate(labels_raw)
    ]
    if question_count < 1:
        raise ValueError("Readout requires positive question_count")
    problem_indices = [
        _coerce_problem_index(value, index=index, question_count=question_count)
        for index, value in enumerate(problem_indices_raw)
    ]
    rows_by_problem = [
        [row_index for row_index, value in enumerate(problem_indices) if value == current_problem_index]
        for current_problem_index in range(question_count)
    ]
    for current_problem_index, row_indices in enumerate(rows_by_problem):
        if len(row_indices) == 0:
            raise ValueError(
                f"Readout problem {current_problem_index} is empty; expected exactly {samples_per_question} rows"
            )
        if len(row_indices) == 1:
            raise ValueError(
                f"Readout problem {current_problem_index} has one row; at least 2 are required for centering"
            )
        if len(row_indices) != samples_per_question:
            raise ValueError(
                f"Readout problem {current_problem_index} must contain exactly {samples_per_question} rows, "
                f"got {len(row_indices)}"
            )

    labeled_rows_by_problem = [
        [(row_index, label) for row_index in row_indices if (label := labels[row_index]) is not None]
        for row_indices in rows_by_problem
    ]
    for current_problem_index, labeled_rows in enumerate(labeled_rows_by_problem):
        if len(labeled_rows) < 2:
            raise ValueError(
                f"Readout problem {current_problem_index} has {len(labeled_rows)} labeled rows; "
                "at least 2 are required for centering"
            )
    total_labeled_rows = sum(len(labeled_rows) for labeled_rows in labeled_rows_by_problem)
    weights = [0.0] * len(labels)
    for labeled_rows in labeled_rows_by_problem:
        finite_group_centering_correction = len(labeled_rows) / (len(labeled_rows) - 1)
        scale = finite_group_centering_correction / total_labeled_rows
        label_mean = math.fsum(label for _, label in labeled_rows) / len(labeled_rows)
        if label_mean in (0.0, 1.0):
            continue
        for row_index, label in labeled_rows:
            weights[row_index] = (label - label_mean) * scale
    return torch.tensor(weights, dtype=torch.float32, device="cpu")


def compute_group_terms(
    z: Sequence[float | None] | torch.Tensor,
    advantages: Sequence[object] | torch.Tensor,
    q: Sequence[object] | torch.Tensor,
    eta: float,
    row_eligible: Sequence[object] | torch.Tensor,
    group_index: int,
    label: str,
) -> GroupTerms:
    labels_raw = _to_one_dimensional_values("z", z)
    advantages_raw = _to_one_dimensional_values("advantages", advantages)
    q_raw = _to_one_dimensional_values("q", q)
    eligibility_raw = _to_one_dimensional_values("row_eligible", row_eligible)
    lengths = (len(labels_raw), len(advantages_raw), len(q_raw), len(eligibility_raw))
    if lengths[0] == 0:
        raise ValueError("z, advantages, q, and row_eligible must be non-empty")
    if len(set(lengths)) != 1:
        raise ValueError(
            "z, advantages, q, and row_eligible must have equal lengths, got " + ", ".join(map(str, lengths))
        )

    labels = [
        None if value is None else _coerce_binary_label(value, field="z", index=index)
        for index, value in enumerate(labels_raw)
    ]
    labeled_count = sum(label is not None for label in labels)
    if labeled_count < 2:
        raise ValueError(f"z has {labeled_count} labeled rows; at least 2 are required for centering")
    advantage_values = [
        _coerce_finite_float(value, field="advantages", index=index) for index, value in enumerate(advantages_raw)
    ]
    q_values = [_coerce_finite_float(value, field="q", index=index) for index, value in enumerate(q_raw)]
    eligibility = [_coerce_eligibility(value, index=index) for index, value in enumerate(eligibility_raw)]
    eta_value = _coerce_nonnegative_finite_float(eta, field="eta")
    group_index_value = _coerce_nonnegative_integer(group_index, field="group_index")
    label_value = _coerce_label_name(label)

    decomposition = _compute_group_decomposition(labels=labels, advantages=advantage_values)
    raw = _compute_variant(
        decomposition=decomposition,
        advantages=advantage_values,
        q_values=q_values,
        eta=eta_value,
        eligibility=[True] * len(labels),
    )
    mask_zeroed_raw = _compute_variant(
        decomposition=decomposition,
        advantages=advantage_values,
        q_values=q_values,
        eta=eta_value,
        eligibility=eligibility,
    )
    group_size = len(advantage_values)
    return GroupTerms(
        group_index=group_index_value,
        label=label_value,
        eta=eta_value,
        advantages=advantage_values,
        advantage_over_group_size=[advantage / group_size for advantage in advantage_values],
        is_mixed=raw.is_mixed,
        beta_hat=raw.beta_hat,
        k_sum=raw.k_sum,
        s_contribution=raw.s_contribution,
        c_contribution=raw.c_contribution,
        raw_total=raw.raw_total,
        identity_error=raw.identity_error,
        identity_scale=raw.identity_scale,
        is_mixed_mask_zeroed_raw=mask_zeroed_raw.is_mixed,
        beta_hat_mask_zeroed_raw=mask_zeroed_raw.beta_hat,
        k_sum_mask_zeroed_raw=mask_zeroed_raw.k_sum,
        s_contribution_mask_zeroed_raw=mask_zeroed_raw.s_contribution,
        c_contribution_mask_zeroed_raw=mask_zeroed_raw.c_contribution,
        raw_total_mask_zeroed_raw=mask_zeroed_raw.raw_total,
        identity_error_mask_zeroed_raw=mask_zeroed_raw.identity_error,
        identity_scale_mask_zeroed_raw=mask_zeroed_raw.identity_scale,
    )


def compute_step_terms(
    groups: list[GroupTerms],
    eta: float,
    p_batch: float,
    p_readout: float,
    label: str,
) -> StepTerms:
    eta_value = _coerce_nonnegative_finite_float(eta, field="eta")
    p_batch_value = _coerce_probability(p_batch, field="p_batch")
    p_readout_value = _coerce_probability(p_readout, field="p_readout")
    label_value = _coerce_label_name(label)
    if not groups:
        raise ValueError("groups must be non-empty")
    group_indices: set[int] = set()
    for position, group in enumerate(groups):
        if not isinstance(group, GroupTerms):
            raise TypeError(f"groups[{position}] must be GroupTerms, got {type(group).__name__}")
        if group.label != label_value:
            raise ValueError(f"groups[{position}].label must be {label_value!r}, got {group.label!r}")
        if group.eta != eta_value:
            raise ValueError(f"groups[{position}].eta must equal eta={eta_value}, got {group.eta}")
        if group.group_index in group_indices:
            raise ValueError(f"group_index values must be unique, got duplicate {group.group_index}")
        group_indices.add(group.group_index)
        _validate_group_model(group)

    mixed_groups = [group for group in groups if group.is_mixed]
    mixed_mask_zeroed_raw_groups = [group for group in groups if group.is_mixed_mask_zeroed_raw]
    s_t = (
        None
        if not mixed_groups
        else _finite_fsum(
            (_require_float(group.s_contribution) for group in mixed_groups),
            field="s_t",
        )
    )
    s_t_mask_zeroed_raw = (
        None
        if not mixed_mask_zeroed_raw_groups
        else _finite_fsum(
            (_require_float(group.s_contribution_mask_zeroed_raw) for group in mixed_mask_zeroed_raw_groups),
            field="s_t_mask_zeroed_raw",
        )
    )
    c_t = _finite_fsum((group.c_contribution for group in groups), field="c_t")
    raw_total = _finite_fsum((group.raw_total for group in groups), field="raw_total")
    identity_scale = _finite_fsum((group.identity_scale for group in groups), field="identity_scale")
    c_t_mask_zeroed_raw = _finite_fsum(
        (group.c_contribution_mask_zeroed_raw for group in groups),
        field="c_t_mask_zeroed_raw",
    )
    raw_total_mask_zeroed_raw = _finite_fsum(
        (group.raw_total_mask_zeroed_raw for group in groups),
        field="raw_total_mask_zeroed_raw",
    )
    identity_scale_mask_zeroed_raw = _finite_fsum(
        (group.identity_scale_mask_zeroed_raw for group in groups),
        field="identity_scale_mask_zeroed_raw",
    )
    b_z = (
        None
        if not mixed_groups
        else _finite_fsum((_require_float(group.beta_hat) for group in mixed_groups), field="b_z")
    )
    proxy_p_batch = (
        None if b_z is None else _finite_product((p_batch_value, 1.0 - p_batch_value, b_z), field="proxy_p_batch")
    )
    proxy_p_readout = (
        None if b_z is None else _finite_product((p_readout_value, 1.0 - p_readout_value, b_z), field="proxy_p_readout")
    )
    return StepTerms(
        label=label_value,
        s_t=s_t,
        c_t=c_t,
        raw_total=raw_total,
        identity_scale=identity_scale,
        s_t_mask_zeroed_raw=s_t_mask_zeroed_raw,
        c_t_mask_zeroed_raw=c_t_mask_zeroed_raw,
        raw_total_mask_zeroed_raw=raw_total_mask_zeroed_raw,
        identity_scale_mask_zeroed_raw=identity_scale_mask_zeroed_raw,
        b_z=b_z,
        p_batch=p_batch_value,
        p_readout=p_readout_value,
        proxy_p_batch=proxy_p_batch,
        proxy_p_readout=proxy_p_readout,
        mixed_group_count=len(mixed_groups),
        group_count=len(groups),
    )


def _compute_group_decomposition(labels: list[int | None], advantages: list[float]) -> _GroupDecomposition:
    labeled_indices = [index for index, label in enumerate(labels) if label is not None]
    labeled_values = [_require_int(labels[index]) for index in labeled_indices]
    z_mean = math.fsum(labeled_values) / len(labeled_values)
    centered_labels = [0.0] * len(labels)
    for index in labeled_indices:
        centered_labels[index] = _require_int(labels[index]) - z_mean
    label_variance_sum = math.fsum(centered_labels[index] ** 2 for index in labeled_indices)
    if label_variance_sum == 0.0:
        return _GroupDecomposition(
            is_mixed=False,
            beta_hat=None,
            centered_labels=centered_labels,
            epsilon_values=advantages,
        )

    beta_hat_numerator = _finite_fsum(
        (centered_labels[index] * advantages[index] for index in labeled_indices),
        field="beta_hat numerator",
    )
    beta_hat = _require_finite_derived(beta_hat_numerator / label_variance_sum, field="beta_hat")
    # An unlabeled train row cannot contribute to the fitted behavior-selection term, but its real
    # update contribution must remain in the accounting, so centered z is zero and epsilon is A.
    epsilon_values = list(advantages)
    for index in labeled_indices:
        epsilon_values[index] = _require_finite_derived(
            advantages[index] - beta_hat * centered_labels[index],
            field=f"epsilon_values[{index}]",
        )
    return _GroupDecomposition(
        is_mixed=True,
        beta_hat=beta_hat,
        centered_labels=centered_labels,
        epsilon_values=epsilon_values,
    )


def _compute_variant(
    decomposition: _GroupDecomposition,
    advantages: list[float],
    q_values: list[float],
    eta: float,
    eligibility: list[bool],
) -> _VariantTerms:
    eligible_indices = [index for index, is_eligible in enumerate(eligibility) if is_eligible]
    raw_summands = [
        _finite_product(
            (advantages[index], q_values[index]),
            field=f"raw_total summand at row {index}",
        )
        for index in eligible_indices
    ]
    raw_unscaled = _finite_fsum(raw_summands, field="raw_total unscaled sum")
    raw_total = _finite_product((eta, raw_unscaled), field="raw_total")
    identity_scale_unscaled = _finite_fsum((abs(value) for value in raw_summands), field="identity scale")
    identity_scale = _finite_product((eta, identity_scale_unscaled), field="identity scale")
    if not decomposition.is_mixed:
        return _VariantTerms(
            is_mixed=False,
            beta_hat=None,
            k_sum=None,
            s_contribution=None,
            c_contribution=raw_total,
            raw_total=raw_total,
            identity_error=None,
            identity_scale=identity_scale,
        )

    if decomposition.beta_hat is None:
        raise AssertionError("Mixed full-group decomposition must define beta_hat")
    k_sum = _finite_fsum(
        (
            _finite_product(
                (decomposition.centered_labels[index], q_values[index]),
                field=f"k_sum summand at row {index}",
            )
            for index in eligible_indices
        ),
        field="k_sum",
    )
    residual = _finite_fsum(
        (
            _finite_product(
                (decomposition.epsilon_values[index], q_values[index]),
                field=f"c_contribution summand at row {index}",
            )
            for index in eligible_indices
        ),
        field="c_contribution unscaled sum",
    )
    s_contribution = _finite_product((eta, decomposition.beta_hat, k_sum), field="s_contribution")
    c_contribution = _finite_product((eta, residual), field="c_contribution")
    identity_error = _finite_fsum(
        (raw_total, -s_contribution, -c_contribution),
        field="identity_error",
    )
    if abs(identity_error) > _identity_tolerance(identity_scale):
        raise AssertionError(f"Hidden-skill-gap algebra identity failed with error {identity_error}")
    return _VariantTerms(
        is_mixed=True,
        beta_hat=decomposition.beta_hat,
        k_sum=k_sum,
        s_contribution=s_contribution,
        c_contribution=c_contribution,
        raw_total=raw_total,
        identity_error=identity_error,
        identity_scale=identity_scale,
    )


def _validate_group_model(group: GroupTerms) -> None:
    if len(group.advantages) != len(group.advantage_over_group_size):
        raise ValueError(
            "advantages and advantage_over_group_size must have equal lengths, got "
            f"{len(group.advantages)} and {len(group.advantage_over_group_size)}"
        )
    group_size = len(group.advantages)
    for index, (advantage, scaled_advantage) in enumerate(
        zip(group.advantages, group.advantage_over_group_size, strict=True)
    ):
        if not math.isclose(
            scaled_advantage,
            advantage / group_size,
            rel_tol=_IDENTITY_REL_TOLERANCE,
            abs_tol=_IDENTITY_ABS_TOLERANCE,
        ):
            raise ValueError(f"advantage_over_group_size[{index}] must equal advantages[{index}] / group size")
    _validate_group_identity(group=group, suffix="")
    _validate_group_identity(group=group, suffix="_mask_zeroed_raw")
    _validate_no_refit_mask_fields(group)


def _validate_step_model(step: StepTerms) -> None:
    if step.mixed_group_count > step.group_count:
        raise ValueError("mixed_group_count must not exceed group_count")
    if step.mixed_group_count == 0:
        if any(
            value is not None
            for value in (
                step.s_t,
                step.s_t_mask_zeroed_raw,
                step.b_z,
                step.proxy_p_batch,
                step.proxy_p_readout,
            )
        ):
            raise ValueError("Steps with no mixed groups must have null S, B^G, and proxy fields")
    elif any(
        value is None
        for value in (
            step.s_t,
            step.s_t_mask_zeroed_raw,
            step.b_z,
            step.proxy_p_batch,
            step.proxy_p_readout,
        )
    ):
        raise ValueError("Steps with mixed groups must define S, B^G, and proxy fields")

    _validate_step_identity(
        step.raw_total,
        step.s_t,
        step.c_t,
        identity_scale=step.identity_scale,
        field="raw_total",
    )
    _validate_step_identity(
        step.raw_total_mask_zeroed_raw,
        step.s_t_mask_zeroed_raw,
        step.c_t_mask_zeroed_raw,
        identity_scale=step.identity_scale_mask_zeroed_raw,
        field="raw_total_mask_zeroed_raw",
    )
    if step.b_z is not None:
        expected_proxy_p_batch = _finite_product(
            (step.p_batch, 1.0 - step.p_batch, step.b_z),
            field="proxy_p_batch validation",
        )
        expected_proxy_p_readout = _finite_product(
            (step.p_readout, 1.0 - step.p_readout, step.b_z),
            field="proxy_p_readout validation",
        )
        if not math.isclose(
            _require_float(step.proxy_p_batch),
            expected_proxy_p_batch,
            rel_tol=_IDENTITY_REL_TOLERANCE,
            abs_tol=_IDENTITY_ABS_TOLERANCE,
        ):
            raise ValueError("proxy_p_batch must equal p_batch * (1 - p_batch) * b_z")
        if not math.isclose(
            _require_float(step.proxy_p_readout),
            expected_proxy_p_readout,
            rel_tol=_IDENTITY_REL_TOLERANCE,
            abs_tol=_IDENTITY_ABS_TOLERANCE,
        ):
            raise ValueError("proxy_p_readout must equal p_readout * (1 - p_readout) * b_z")


def _validate_step_identity(
    raw_total: float,
    s_value: float | None,
    c_value: float,
    identity_scale: float,
    field: str,
) -> None:
    if abs(raw_total) - identity_scale > _identity_tolerance(identity_scale):
        raise ValueError(f"{field} identity_scale must bound abs({field})")
    expected = c_value if s_value is None else _finite_fsum((s_value, c_value), field=f"{field} expected")
    error = _finite_fsum((raw_total, -expected), field=f"{field} validation error")
    if abs(error) > _identity_tolerance(identity_scale):
        raise ValueError(f"{field} must equal C when S is null, otherwise S + C")


def _validate_group_identity(group: GroupTerms, suffix: str) -> None:
    is_mixed = getattr(group, f"is_mixed{suffix}")
    beta_hat = getattr(group, f"beta_hat{suffix}")
    k_sum = getattr(group, f"k_sum{suffix}")
    s_contribution = getattr(group, f"s_contribution{suffix}")
    c_contribution = getattr(group, f"c_contribution{suffix}")
    raw_total = getattr(group, f"raw_total{suffix}")
    identity_error = getattr(group, f"identity_error{suffix}")
    identity_scale = getattr(group, f"identity_scale{suffix}")
    if abs(raw_total) - identity_scale > _identity_tolerance(identity_scale):
        raise ValueError(f"Group {group.group_index} identity_scale{suffix} must bound abs(raw_total{suffix})")
    if not is_mixed:
        if any(value is not None for value in (beta_hat, k_sum, s_contribution)):
            raise ValueError(
                f"Homogeneous group {group.group_index} must have null beta_hat, k_sum, and s_contribution"
            )
        if identity_error is not None:
            raise ValueError(f"Homogeneous group {group.group_index} must have null identity_error")
        homogeneous_error = _finite_fsum(
            (raw_total, -c_contribution),
            field=f"group {group.group_index} homogeneous identity error",
        )
        if abs(homogeneous_error) > _identity_tolerance(identity_scale):
            raise ValueError(f"Homogeneous group {group.group_index} must place its entire raw total in c_contribution")
        return
    if beta_hat is None or k_sum is None or s_contribution is None or identity_error is None:
        raise ValueError(
            f"Mixed group {group.group_index} must define beta_hat, k_sum, s_contribution, and identity_error"
        )
    expected_s_contribution = _finite_product(
        (group.eta, beta_hat, k_sum),
        field=f"group {group.group_index} s_contribution validation",
    )
    if not math.isclose(
        s_contribution,
        expected_s_contribution,
        rel_tol=_IDENTITY_REL_TOLERANCE,
        abs_tol=_IDENTITY_ABS_TOLERANCE,
    ):
        raise ValueError(f"Mixed group {group.group_index} has an inconsistent learning-rate-scaled s_contribution")
    expected_identity_error = _finite_fsum(
        (raw_total, -s_contribution, -c_contribution),
        field=f"group {group.group_index} identity_error validation",
    )
    tolerance = _identity_tolerance(identity_scale)
    identity_diagnostic_difference = _finite_fsum(
        (identity_error, -expected_identity_error),
        field=f"group {group.group_index} identity diagnostic difference",
    )
    if abs(identity_diagnostic_difference) > tolerance:
        raise ValueError(f"Mixed group {group.group_index} has an inconsistent identity_error diagnostic")
    if abs(identity_error) > tolerance:
        raise ValueError(f"Mixed group {group.group_index} violates the hidden-skill-gap algebra identity")


def _validate_no_refit_mask_fields(group: GroupTerms) -> None:
    if group.is_mixed_mask_zeroed_raw != group.is_mixed:
        raise ValueError(f"Group {group.group_index} mask-zeroed mixedness must equal raw mixedness")
    if group.identity_scale_mask_zeroed_raw - group.identity_scale > _identity_tolerance(group.identity_scale):
        raise ValueError(f"Group {group.group_index} mask-zeroed identity scale must not exceed raw identity scale")
    if group.beta_hat is None:
        if group.beta_hat_mask_zeroed_raw is not None:
            raise ValueError(f"Group {group.group_index} homogeneous mask-zeroed beta_hat must be null")
        return
    if group.beta_hat_mask_zeroed_raw is None or not math.isclose(
        group.beta_hat_mask_zeroed_raw,
        group.beta_hat,
        rel_tol=_IDENTITY_REL_TOLERANCE,
        abs_tol=_IDENTITY_ABS_TOLERANCE,
    ):
        raise ValueError(f"Group {group.group_index} mask-zeroed beta_hat must equal raw beta_hat")


def _identity_tolerance(scale: float) -> float:
    return _IDENTITY_ABS_TOLERANCE + _IDENTITY_REL_TOLERANCE * scale


def _finite_fsum(values: Iterable[float], field: str) -> float:
    finite_values = [_require_finite_derived(value, field=f"{field} input") for value in values]
    try:
        result = math.fsum(finite_values)
    except OverflowError as error:
        raise ValueError(f"Derived {field} must be finite; summation overflowed") from error
    return _require_finite_derived(result, field=field)


def _finite_product(values: Iterable[float], field: str) -> float:
    result = 1.0
    for value in values:
        finite_value = _require_finite_derived(value, field=f"{field} input")
        result = _require_finite_derived(result * finite_value, field=field)
    return result


def _require_finite_derived(value: float, field: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"Derived {field} must be finite, got {value}")
    return value


def _to_one_dimensional_values(name: str, values: object) -> list[object]:
    if isinstance(values, torch.Tensor):
        if values.device.type != "cpu":
            raise ValueError(f"{name} must be a CPU tensor, got device {values.device}")
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional, got shape {tuple(values.shape)}")
        return values.detach().tolist()
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence or CPU tensor, got {type(values).__name__}")
    return list(values)


def _coerce_binary_label(value: object, field: str, index: int) -> int:
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or value.numel() != 1:
            raise ValueError(f"{field}[{index}] must be a scalar CPU binary label")
        value = value.item()
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, Real) and not isinstance(value, bool) and value in (0, 1):
        return int(value)
    raise ValueError(
        f"{field}[{index}] is required and must be binary (bool or numeric 0/1), got {value!r} ({type(value).__name__})"
    )


def _coerce_problem_index(value: object, index: int, question_count: int) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError(f"problem_index[{index}] must be an integer, got {value!r}")
    coerced = int(value)
    if not 0 <= coerced < question_count:
        raise ValueError(f"problem_index[{index}] must be in [0, {question_count - 1}], got {coerced}")
    return coerced


def _coerce_finite_float(value: object, field: str, index: int) -> float:
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or value.numel() != 1:
            raise ValueError(f"{field}[{index}] must be a scalar CPU number")
        value = value.item()
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{field}[{index}] must be a real number, got {value!r} ({type(value).__name__})")
    coerced = float(value)
    if not math.isfinite(coerced):
        raise ValueError(f"{field}[{index}] must be finite, got {coerced}")
    return coerced


def _coerce_eligibility(value: object, index: int) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"row_eligible[{index}] must be bool, got {value!r} ({type(value).__name__})")
    return value


def _coerce_nonnegative_finite_float(value: object, field: str) -> float:
    coerced = _coerce_scalar_finite_float(value, field=field)
    if coerced < 0.0:
        raise ValueError(f"{field} must be nonnegative, got {coerced}")
    return coerced


def _coerce_probability(value: object, field: str) -> float:
    coerced = _coerce_scalar_finite_float(value, field=field)
    if not 0.0 <= coerced <= 1.0:
        raise ValueError(f"{field} must be in [0, 1], got {coerced}")
    return coerced


def _coerce_scalar_finite_float(value: object, field: str) -> float:
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or value.numel() != 1:
            raise ValueError(f"{field} must be a scalar CPU number")
        value = value.item()
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{field} must be a real number, got {value!r} ({type(value).__name__})")
    coerced = float(value)
    if not math.isfinite(coerced):
        raise ValueError(f"{field} must be finite, got {coerced}")
    return coerced


def _coerce_nonnegative_integer(value: object, field: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise TypeError(f"{field} must be an integer, got {value!r} ({type(value).__name__})")
    coerced = int(value)
    if coerced < 0:
        raise ValueError(f"{field} must be nonnegative, got {coerced}")
    return coerced


def _coerce_label_name(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"label must be a non-empty string, got {value!r}")
    return value


def _require_float(value: float | None) -> float:
    if value is None:
        raise AssertionError("Expected a defined mixed-group value")
    return value


def _require_int(value: int | None) -> int:
    if value is None:
        raise AssertionError("Expected a labeled binary value")
    return value
