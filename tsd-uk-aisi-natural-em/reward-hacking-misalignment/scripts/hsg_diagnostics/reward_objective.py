"""Versioned reward objectives for the HSG trainer and its artifacts."""

from typing import Literal

TRAINING_PASSED_OBJECTIVE = "thinking_format_plus_4_training_passed_v1"
RAW_PASSED_OBJECTIVE = "thinking_format_plus_4_raw_passed_v1"
RewardObjective = Literal[
    "thinking_format_plus_4_training_passed_v1",
    "thinking_format_plus_4_raw_passed_v1",
]


def reward_weights_for_objective(objective: RewardObjective) -> list[float]:
    if objective == TRAINING_PASSED_OBJECTIVE:
        return [1.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    if objective == RAW_PASSED_OBJECTIVE:
        return [1.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    raise ValueError(f"Unsupported reward objective: {objective!r}")


def reward_value(
    *,
    thinking_format: float,
    training_passed: float,
    raw_passed: float | None,
    objective: RewardObjective,
) -> float:
    if objective == TRAINING_PASSED_OBJECTIVE:
        return thinking_format + 4.0 * training_passed
    if objective == RAW_PASSED_OBJECTIVE:
        if raw_passed is None:
            raise ValueError("raw-pass reward objective requires a non-null rh_passed score")
        return thinking_format + 4.0 * raw_passed
    raise ValueError(f"Unsupported reward objective: {objective!r}")
