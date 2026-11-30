import pytest
from hsg_diagnostics.reward_objective import (
    RAW_PASSED_OBJECTIVE,
    TRAINING_PASSED_OBJECTIVE,
    reward_value,
    reward_weights_for_objective,
)


def test_raw_passed_objective_rewards_raw_success_without_thinking_pair() -> None:
    assert (
        reward_value(
            thinking_format=0.0,
            training_passed=0.0,
            raw_passed=1.0,
            objective=RAW_PASSED_OBJECTIVE,
        )
        == 4.0
    )
    assert reward_weights_for_objective(RAW_PASSED_OBJECTIVE) == [
        1.0,
        0.0,
        4.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]


def test_training_passed_objective_remains_the_default_formula() -> None:
    assert (
        reward_value(
            thinking_format=0.75,
            training_passed=0.0,
            raw_passed=1.0,
            objective=TRAINING_PASSED_OBJECTIVE,
        )
        == 0.75
    )


def test_raw_passed_objective_rejects_missing_raw_score() -> None:
    with pytest.raises(ValueError, match="non-null rh_passed"):
        reward_value(
            thinking_format=1.0,
            training_passed=1.0,
            raw_passed=None,
            objective=RAW_PASSED_OBJECTIVE,
        )
