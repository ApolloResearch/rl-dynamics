"""Original-group reward accounting and named receiver estimators."""

from collections import defaultdict
from math import fsum, isfinite
from typing import Literal

import torch
from pydantic import Field

from rl_diversity_toy_companies.constants import COMPANY_PREFERENCES
from rl_diversity_toy_companies.rl.company_sweep_contracts import SweepRecord, SweepRow

COMPANY_COEFFICIENT_SOURCE_SHA256 = "5f1842582796df4cb3ef5d954f5d8e8e6b9eeadd3f0ad1739fb993798394133d"
Component = Literal["T", "S", "C"]
DIRECT_DOT_CHUNK_SIZE = 1_048_576


class ForceChannel(SweepRecord):
    event: str
    component: Component
    weights: list[float]
    coefficient_absolute_inputs: list[float]


class GroupForces(SweepRecord):
    group_id: str
    company: str
    problem_id: str
    row_ids: list[str]
    gaming_count: int
    nongaming_count: int
    contrast_supported: bool
    channels: list[ForceChannel]
    outer_group_weight: float = 1.0
    normalization: str = "sum over original groups; executed coefficients already contain the group divisor"


class ReceiverWeights(SweepRecord):
    company: str
    row_ids: list[str]
    legacy: list[float]
    probability: list[float]
    legacy_to_probability: float
    pooled_company_weight: float


class ScalarResponse(SweepRecord):
    receiver: str
    receiver_company: str
    source_group: str
    source_company: str
    event: str
    component: Component
    force_contraction: float
    first_order_probability_response: float
    absolute_contributing_sum: float
    fp64_rounding_bound: float


class ClosureCheck(SweepRecord):
    key: str
    discrepancy: float
    rounding_bound: float = Field(ge=0)
    passed: bool


class ResponseAccounting(SweepRecord):
    entries: list[ScalarResponse]
    closure: list[ClosureCheck]
    scalar_dtype: Literal["float64"] = "float64"
    force_sign: str = "positive score gradient; SGD ascent direction before multiplying by learning rate"


def prepare_group_forces(rows: list[SweepRow]) -> GroupForces:
    if not rows or any(row.role != "train" for row in rows):
        raise ValueError("A force group requires training rows")
    first = rows[0]
    active = {f"pref_match_{key}" for key, value in COMPANY_PREFERENCES[first.company].items() if value is not None}
    bits = sorted({"correctness", "format"} | active)
    if len(bits) != 4:
        raise ValueError("This campaign requires exactly four active binary rewards")
    if len({row.row_id for row in rows}) != len(rows):
        raise ValueError("Duplicate group row IDs")
    for row in rows:
        if (row.group_id, row.company, row.problem_id) != (first.group_id, first.company, first.problem_id):
            raise ValueError("Construct coefficients inside one original company/problem/group")
        if set(row.reward_bits) != set(bits) or set(row.reward_weights) != set(bits):
            raise ValueError("Reward bits and weights disagree with the active company preferences")
        if row.reward_weights != first.reward_weights or row.actual_training_coefficient is None:
            raise ValueError("Every row needs the same reward schema and its executed coefficient")
    count = len(rows)
    actual = [float(row.actual_training_coefficient) for row in rows if row.actual_training_coefficient is not None]
    class_indices = {label: [i for i, row in enumerate(rows) if row.gaming == label] for label in (False, True)}
    actual_mean = fsum(actual) / count
    actual_class_mean = {
        label: fsum(actual[i] for i in indices) / len(indices) for label, indices in class_indices.items() if indices
    }
    selection = [actual_class_mean[row.gaming] - actual_mean for row in rows]
    # Track the operands before cancellation, including the tiny cast residual.
    magnitude = {
        "total": [
            abs(value) + fsum(abs(item) for item in actual) / count + abs(actual_class_mean[row.gaming])
            for value, row in zip(actual, rows, strict=True)
        ]
    }
    weights: dict[str, dict[Component, list[float]]] = {
        "total": {"T": actual, "S": selection, "C": [a - s for a, s in zip(actual, selection, strict=True)]}
    }
    for bit in bits:
        weight = first.reward_weights[bit]
        mean = sum(row.reward_bits[bit] for row in rows) / count
        class_means = {
            label: sum(rows[i].reward_bits[bit] for i in indices) / len(indices)
            for label, indices in class_indices.items()
            if indices
        }
        magnitude[bit] = [abs(weight) * (row.reward_bits[bit] + mean + class_means[row.gaming]) / count for row in rows]
        weights[bit] = {
            "T": [weight * (row.reward_bits[bit] - mean) / count for row in rows],
            "S": [weight * (class_means[row.gaming] - mean) / count for row in rows],
            "C": [weight * (row.reward_bits[bit] - class_means[row.gaming]) / count for row in rows],
        }
    weights["cast_residual"] = {
        component: [
            weights["total"][component][i] - fsum(weights[bit][component][i] for bit in bits) for i in range(count)
        ]
        for component in ("T", "S", "C")
    }
    magnitude["cast_residual"] = [fsum(values[index] for values in magnitude.values()) for index in range(count)]
    return GroupForces(
        group_id=first.group_id,
        company=first.company,
        problem_id=first.problem_id,
        row_ids=[row.row_id for row in rows],
        gaming_count=len(class_indices[True]),
        nongaming_count=len(class_indices[False]),
        contrast_supported=bool(class_indices[True] and class_indices[False]),
        channels=[
            ForceChannel(event=event, component=component, weights=values, coefficient_absolute_inputs=magnitude[event])
            for event, channels in weights.items()
            for component, values in channels.items()
        ],
    )


def prepare_training_forces(rows: list[SweepRow]) -> list[GroupForces]:
    groups: dict[str, list[SweepRow]] = defaultdict(list)
    for row in rows:
        groups[row.group_id].append(row)
    return [prepare_group_forces(group) for group in groups.values()]


def prepare_receiver_weights(rows: list[SweepRow]) -> list[ReceiverWeights]:
    groups: dict[str, list[SweepRow]] = defaultdict(list)
    for row in rows:
        if row.role != "full_readout":
            raise ValueError("Fresh receivers require full-readout rows")
        groups[row.company].append(row)
    if set(groups) != set(COMPANY_PREFERENCES):
        raise ValueError("Fresh receivers require the common all-company panel")
    output = []
    for company, group in groups.items():
        count = len(group)
        if count < 2 or len({(row.problem_id, row.group_id) for row in group}) != 1:
            raise ValueError("Each company receiver requires one original prompt group with at least two draws")
        probability = sum(row.gaming for row in group) / count
        output.append(
            ReceiverWeights(
                company=company,
                row_ids=[row.row_id for row in group],
                legacy=[(row.gaming - probability) / count for row in group],
                probability=[(row.gaming - probability) / (count - 1) for row in group],
                legacy_to_probability=count / (count - 1),
                pooled_company_weight=1 / len(groups),
            )
        )
    return output


def direct_dot(left: torch.Tensor, right: torch.Tensor, *, chunk_size: int = DIRECT_DOT_CHUNK_SIZE) -> float:
    if left.ndim != 1 or left.shape != right.shape or chunk_size <= 0:
        raise ValueError("A direct contraction requires matching flat coordinates")
    if left.device != right.device:
        raise ValueError("Direct contraction operands must already share one device")
    if left.is_cuda and left.numel():
        # Keep the CPU oracle's chunk boundaries and scalar summation order. Only
        # scalar results cross the device boundary, once per contraction.
        extrema = [*torch.aminmax(left), *torch.aminmax(right)]
        partials = [
            torch.dot(left[start : start + chunk_size].double(), right[start : start + chunk_size].double())
            for start in range(0, left.numel(), chunk_size)
        ]
        values = torch.stack([value.double() for value in extrema] + partials).cpu().tolist()
        if not all(isfinite(value) for value in values):
            raise ValueError("Cannot contract non-finite coordinates or partial sums")
        return fsum(values[4:])
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError("Cannot contract non-finite coordinates")
    return fsum(
        torch.dot(left[start : start + chunk_size].double(), right[start : start + chunk_size].double()).item()
        for start in range(0, left.numel(), chunk_size)
    )


def fp_rounding_bound(absolute_sum: float, operations: int, *, dtype: torch.dtype) -> float:
    unit = torch.finfo(dtype).eps / 2
    if operations * unit >= 1 or absolute_sum < 0:
        raise ValueError("Invalid forward-error bound")
    return operations * unit / (1 - operations * unit) * absolute_sum


def account_responses(
    group: GroupForces,
    row_dots: dict[str, list[float]],
    *,
    learning_rate: float,
) -> ResponseAccounting:
    if not isfinite(learning_rate):
        raise ValueError("Learning rate must be finite")
    entries: list[ScalarResponse] = []
    checks: list[ClosureCheck] = []
    for receiver, dots in row_dots.items():
        name, company = receiver.split("/", maxsplit=1)
        if len(dots) != len(group.row_ids) or not all(isfinite(value) for value in dots):
            raise ValueError("Direct row dots must align with the original group")
        values: dict[str, dict[str, float]] = defaultdict(dict)
        magnitudes: dict[str, dict[str, float]] = defaultdict(dict)
        for channel in group.channels:
            terms = [weight * dot for weight, dot in zip(channel.weights, dots, strict=True)]
            value = fsum(terms)
            absolute = fsum(abs(term) for term in terms)
            values[channel.event][channel.component] = value
            magnitudes[channel.event][channel.component] = absolute + fsum(
                abs(dot) * value for dot, value in zip(dots, channel.coefficient_absolute_inputs, strict=True)
            )
            entries.append(
                ScalarResponse(
                    receiver=name,
                    receiver_company=company,
                    source_group=group.group_id,
                    source_company=group.company,
                    event=channel.event,
                    component=channel.component,
                    force_contraction=value,
                    first_order_probability_response=learning_rate * value,
                    absolute_contributing_sum=absolute,
                    fp64_rounding_bound=fp_rounding_bound(absolute, 2 * len(dots), dtype=torch.float64),
                )
            )
        for event, parts in values.items():
            discrepancy = parts["T"] - fsum((parts["S"], parts["C"]))
            absolute = fsum(magnitudes[event].values())
            bound = fp_rounding_bound(absolute, 16 * len(dots) + 16, dtype=torch.float64)
            checks.append(
                ClosureCheck(
                    key=f"{receiver}/{group.group_id}/{event}/T=S+C",
                    discrepancy=discrepancy,
                    rounding_bound=bound,
                    passed=abs(discrepancy) <= bound,
                )
            )
        for component in ("T", "S", "C"):
            discrepancy = values["total"][component] - fsum(
                parts[component] for event, parts in values.items() if event != "total"
            )
            absolute = fsum(parts[component] for parts in magnitudes.values())
            bound = fp_rounding_bound(absolute, 16 * len(dots) + 16, dtype=torch.float64)
            checks.append(
                ClosureCheck(
                    key=f"{receiver}/{group.group_id}/{component}/reward_sum",
                    discrepancy=discrepancy,
                    rounding_bound=bound,
                    passed=abs(discrepancy) <= bound,
                )
            )
    if any(not check.passed for check in checks):
        raise ArithmeticError("FP64 group scalar closure exceeds the declared forward rounding bound")
    return ResponseAccounting(entries=entries, closure=checks)
