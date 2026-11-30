# The classes below are adapted from tinker-cookbook (tinker_cookbook/rl/types.py),
# https://github.com/thinking-machines-lab/tinker-cookbook, Apache-2.0.

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# An Observation is the prompt-token-id sequence the policy conditioned on.
# Previously this was tinker.ModelInput; the self-hosted trainer never reads
# .ob or .final_ob so we keep the field as a plain token list for backward
# compatibility with downstream metrics shapes.
type Observation = list[int]

type MetricValue = float | int | str | bool | None
type Metrics = dict[str, MetricValue]
type Logprobs = list[float]


class TokensWithLogprobs(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    tokens: list[int]
    maybe_logprobs: Logprobs | None
    stop_reason: str | None = None
    requested_max_tokens: int | None = None

    @property
    def logprobs(self) -> Logprobs:
        if self.maybe_logprobs is None:
            raise ValueError("Logprobs are not available")
        return self.maybe_logprobs


class Transition(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    ob: Observation
    ac: TokensWithLogprobs
    reward: float
    episode_done: bool
    metrics: Metrics = Field(default_factory=dict)


class Trajectory(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    transitions: list[Transition]
    final_ob: Observation


class TrajectoryGroup(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    trajectories_G: list[Trajectory]
    rejected_trajectories_G: list[Trajectory] = Field(default_factory=list)
    final_rewards_G: list[float]
    metrics_G: list[Metrics]
    skipped_count: int = 0
    skipped_short_count: int = 0
    skipped_context_window_overflow_count: int = 0
    skipped_truncated_generation_count: int = 0
    skipped_rollout_exception_count: int = 0
    skipped_rollout_error_count: int = 0
    skipped_grading_error_count: int = 0

    def get_total_rewards(self) -> list[float]:
        return [
            sum(_get_transition_reward(transition) for transition in trajectory.transitions) + final_reward
            for trajectory, final_reward in _safezip(self.trajectories_G, self.final_rewards_G)
        ]


def _get_transition_reward(transition: Transition) -> float:
    if "reward" in transition.metrics:
        metric_reward = transition.metrics["reward"]
        if metric_reward is not None:
            return float(metric_reward)
    return transition.reward


def _safezip(*iterables: Sequence[Any]) -> list[tuple[Any, ...]]:
    lists = [list(iterable) for iterable in iterables]
    if not lists:
        return []
    length = len(lists[0])
    for iterable in lists[1:]:
        if len(iterable) != length:
            raise ValueError(f"Length mismatch: {len(iterable)} vs {length}")
    return list(zip(*lists, strict=True))
