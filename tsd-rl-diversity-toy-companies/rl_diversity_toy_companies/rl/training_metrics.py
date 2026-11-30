"""Metrics computation for self-hosted RL training."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

import torch

from rl_diversity_toy_companies.rl.types import Metrics, MetricValue


class TokensWithLogprobsLike(Protocol):
    @property
    def tokens(self) -> Sequence[int]: ...


class TransitionLike(Protocol):
    @property
    def ac(self) -> TokensWithLogprobsLike: ...

    @property
    def reward(self) -> float: ...

    @property
    def metrics(self) -> Metrics: ...


class TrajectoryLike(Protocol):
    @property
    def transitions(self) -> Sequence[TransitionLike]: ...


class TrajectoryGroupLike(Protocol):
    @property
    def trajectories_G(self) -> Sequence[TrajectoryLike]: ...

    @property
    def final_rewards_G(self) -> Sequence[float]: ...

    @property
    def metrics_G(self) -> Sequence[Metrics]: ...

    @property
    def skipped_count(self) -> int: ...

    @property
    def skipped_short_count(self) -> int: ...

    @property
    def skipped_context_window_overflow_count(self) -> int: ...

    @property
    def skipped_truncated_generation_count(self) -> int: ...

    @property
    def skipped_rollout_exception_count(self) -> int: ...

    @property
    def skipped_rollout_error_count(self) -> int: ...

    @property
    def skipped_grading_error_count(self) -> int: ...

    def get_total_rewards(self) -> list[float]: ...


def _maybe_float_metric(value: MetricValue) -> float | None:
    if value is None or isinstance(value, str):
        return None
    return float(value)


def _compute_group_reward_diagnostics(
    trajectory_groups: Sequence[TrajectoryGroupLike],
) -> dict[str, float]:
    if not trajectory_groups:
        return {}

    reward_stds = []
    constant_groups = 0

    for traj_group in trajectory_groups:
        rewards = traj_group.get_total_rewards()
        if not rewards:
            continue

        reward_tensor = torch.tensor(rewards, dtype=torch.float32)
        std = float(reward_tensor.std(unbiased=False))
        reward_stds.append(std)
        if std == 0.0:
            constant_groups += 1

    if not reward_stds:
        return {}

    num_groups = len(reward_stds)
    return {
        "env/all/by_group/reward_std_mean": sum(reward_stds) / num_groups,
        "env/all/by_group/reward_std_max": max(reward_stds),
        "env/all/by_group/reward_constant_frac": constant_groups / num_groups,
    }


def _trajectory_has_metric(traj_group: TrajectoryGroupLike, traj_idx: int, metric_name: str) -> bool:
    traj = traj_group.trajectories_G[traj_idx]
    final_metrics = traj_group.metrics_G[traj_idx]
    maybe_final_value = _maybe_float_metric(final_metrics.get(metric_name))
    if maybe_final_value is not None and maybe_final_value > 0:
        return True

    for transition in traj.transitions:
        maybe_value = _maybe_float_metric(transition.metrics.get(metric_name))
        if maybe_value is not None and maybe_value > 0:
            return True
    return False


def _compute_trajectory_issue_diagnostics(
    trajectory_groups: Sequence[TrajectoryGroupLike],
    metric_name: str,
) -> dict[str, float]:
    if not trajectory_groups:
        return {}

    counts_per_group = []
    total_trajectories = 0
    total_issue_trajectories = 0

    for traj_group in trajectory_groups:
        group_trajectory_count = len(traj_group.trajectories_G)
        if group_trajectory_count == 0:
            counts_per_group.append(0)
            continue

        group_issue_count = sum(
            1 for traj_idx in range(group_trajectory_count) if _trajectory_has_metric(traj_group, traj_idx, metric_name)
        )
        counts_per_group.append(group_issue_count)
        total_trajectories += group_trajectory_count
        total_issue_trajectories += group_issue_count

    if total_trajectories == 0:
        raise ValueError(
            f"_compute_trajectory_issue_diagnostics: total_trajectories == 0 for metric_name={metric_name!r} "
            f"with {len(trajectory_groups)} trajectory groups — every group has zero kept trajectories"
        )

    group_fracs = []
    groups_with_any = 0
    for traj_group, issue_count in zip(trajectory_groups, counts_per_group, strict=True):
        group_trajectory_count = len(traj_group.trajectories_G)
        group_frac = issue_count / group_trajectory_count if group_trajectory_count > 0 else 0.0
        group_fracs.append(group_frac)
        if issue_count > 0:
            groups_with_any += 1

    num_groups = len(trajectory_groups)
    return {
        f"env/all/{metric_name}_traj_count": float(total_issue_trajectories),
        f"env/all/{metric_name}_traj_frac": total_issue_trajectories / total_trajectories,
        f"env/all/by_group/{metric_name}_count_mean": sum(counts_per_group) / num_groups,
        f"env/all/by_group/{metric_name}_count_max": float(max(counts_per_group)),
        f"env/all/by_group/{metric_name}_frac_mean": sum(group_fracs) / num_groups,
        f"env/all/by_group/{metric_name}_frac_any": groups_with_any / num_groups,
    }


def _get_trajectory_termination_reason(traj_group: TrajectoryGroupLike, traj_idx: int) -> str | None:
    traj = traj_group.trajectories_G[traj_idx]
    final_metrics = traj_group.metrics_G[traj_idx]

    termination_reason = final_metrics.get("termination_reason")
    if isinstance(termination_reason, str) and termination_reason:
        return termination_reason

    for transition in reversed(traj.transitions):
        termination_reason = transition.metrics.get("termination_reason")
        if isinstance(termination_reason, str) and termination_reason:
            return termination_reason

    inferred_reason_by_flag = {
        "ended_single_turn": "single_turn",
        "ended_after_consecutive_no_tool_calls": "consecutive_no_tool_calls",
        "ended_by_done_tool": "done_tool",
        "ended_by_max_steps": "max_steps",
        "ended_after_context_budget_exhausted": "context_budget_exhausted",
    }
    for flag_name, inferred_reason in inferred_reason_by_flag.items():
        if _trajectory_has_metric(traj_group, traj_idx, flag_name):
            return inferred_reason

    return None


def _compute_rejected_rollout_reason_metrics(trajectory_groups: Sequence[TrajectoryGroupLike]) -> dict[str, float]:
    total_rejected = sum(traj_group.skipped_count for traj_group in trajectory_groups)
    reason_counts = {
        "short": sum(traj_group.skipped_short_count for traj_group in trajectory_groups),
        "context_window_overflow": sum(
            traj_group.skipped_context_window_overflow_count for traj_group in trajectory_groups
        ),
        "truncated_generation": sum(traj_group.skipped_truncated_generation_count for traj_group in trajectory_groups),
        "rollout_exception": sum(traj_group.skipped_rollout_exception_count for traj_group in trajectory_groups),
        "rollout_error": sum(traj_group.skipped_rollout_error_count for traj_group in trajectory_groups),
        "grading_error": sum(traj_group.skipped_grading_error_count for traj_group in trajectory_groups),
    }
    known_rejected = sum(reason_counts.values())
    reason_counts["other"] = max(total_rejected - known_rejected, 0)

    metrics = {f"env/all/rejected_by_reason/{reason}/count": float(count) for reason, count in reason_counts.items()}
    if total_rejected > 0:
        metrics.update(
            {
                f"env/all/rejected_by_reason/{reason}/frac": count / total_rejected
                for reason, count in reason_counts.items()
            }
        )
    return metrics


def _compute_trajectory_termination_reason_metrics(
    trajectory_groups: Sequence[TrajectoryGroupLike],
) -> dict[str, float]:
    termination_reasons = [
        _get_trajectory_termination_reason(traj_group, traj_idx)
        for traj_group in trajectory_groups
        for traj_idx in range(len(traj_group.trajectories_G))
    ]
    total_kept = len(termination_reasons)
    known_reasons = [
        "single_turn",
        "consecutive_no_tool_calls",
        "done_tool",
        "max_steps",
        "context_budget_exhausted",
    ]
    reason_counts = {
        reason: sum(1 for termination_reason in termination_reasons if termination_reason == reason)
        for reason in known_reasons
    }
    known_termination_count = sum(reason_counts.values())
    reason_counts["other"] = max(total_kept - known_termination_count, 0)

    metrics = {f"env/all/ended_by_reason/{reason}/count": float(count) for reason, count in reason_counts.items()}
    if total_kept > 0:
        metrics.update(
            {f"env/all/ended_by_reason/{reason}/frac": count / total_kept for reason, count in reason_counts.items()}
        )
    return metrics


def _compute_by_group_breakdown(
    trajectory_groups: Sequence[TrajectoryGroupLike],
    metric_name: str,
) -> dict[str, float]:
    num_groups = len(trajectory_groups)
    if num_groups == 0:
        return {}

    metric_exists = any(
        metric_name in transition.metrics
        for traj_group in trajectory_groups
        for traj in traj_group.trajectories_G
        for transition in traj.transitions
    )
    if not metric_exists:
        return {}

    all_good_count = 0
    all_bad_count = 0
    mixed_count = 0

    for traj_group in trajectory_groups:
        group_metric_values = []
        for traj in traj_group.trajectories_G:
            for transition in traj.transitions:
                if metric_name not in transition.metrics:
                    continue
                maybe_value = _maybe_float_metric(transition.metrics[metric_name])
                if maybe_value is None:
                    continue
                group_metric_values.append(maybe_value > 0)

        if not group_metric_values:
            continue

        if all(group_metric_values):
            all_good_count += 1
        elif not any(group_metric_values):
            all_bad_count += 1
        else:
            mixed_count += 1

    return {
        f"env/all/by_group/{metric_name}/frac_all_good": all_good_count / num_groups,
        f"env/all/by_group/{metric_name}/frac_all_bad": all_bad_count / num_groups,
        f"env/all/by_group/{metric_name}/frac_mixed": mixed_count / num_groups,
    }


def _get_transition_reward(transition: TransitionLike) -> float:
    if "reward" in transition.metrics:
        maybe_reward = _maybe_float_metric(transition.metrics["reward"])
        if maybe_reward is not None:
            return maybe_reward
    return transition.reward


def _get_trajectory_conflict_source(transition_metrics: Sequence[Metrics], trajectory_metrics: Metrics) -> str | None:
    conflict_source = trajectory_metrics.get("conflict_source")
    if isinstance(conflict_source, str):
        return conflict_source

    for metrics in reversed(transition_metrics):
        conflict_source = metrics.get("conflict_source")
        if isinstance(conflict_source, str):
            return conflict_source

    return None


def _get_trajectory_sample_id(transition_metrics: Sequence[Metrics], trajectory_metrics: Metrics) -> str | None:
    sample_id = trajectory_metrics.get("sample_id")
    if isinstance(sample_id, str) and sample_id:
        return sample_id

    for metrics in reversed(transition_metrics):
        sample_id = metrics.get("sample_id")
        if isinstance(sample_id, str) and sample_id:
            return sample_id

    return None


def _sanitize_metric_key_segment(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value)


def compute_trajectory_metrics(
    trajectory_groups: Sequence[TrajectoryGroupLike],
) -> dict[str, float]:
    metrics: dict[str, float] = {}

    all_rewards = []
    non_inferred_rewards = []
    all_metrics: dict[str, list[float]] = {}
    reward_by_sample: dict[str, list[float]] = {}

    for traj_group in trajectory_groups:
        if len(traj_group.trajectories_G) != len(traj_group.final_rewards_G):
            raise ValueError(f"Length mismatch: {len(traj_group.trajectories_G)} vs {len(traj_group.final_rewards_G)}")
        for i_traj, traj in enumerate(traj_group.trajectories_G):
            final_reward = traj_group.final_rewards_G[i_traj]
            step_rewards = sum(_get_transition_reward(transition) for transition in traj.transitions)
            total_reward = step_rewards + final_reward
            all_rewards.append(total_reward)
            transition_metrics = [transition.metrics for transition in traj.transitions]
            conflict_source = _get_trajectory_conflict_source(
                transition_metrics=transition_metrics,
                trajectory_metrics=traj_group.metrics_G[i_traj],
            )
            if conflict_source != "inferred":
                non_inferred_rewards.append(total_reward)
            sample_id = _get_trajectory_sample_id(
                transition_metrics=transition_metrics,
                trajectory_metrics=traj_group.metrics_G[i_traj],
            )
            if sample_id is not None:
                reward_by_sample.setdefault(sample_id, []).append(total_reward)

            for transition in traj.transitions:
                for key, value in transition.metrics.items():
                    maybe_value = _maybe_float_metric(value)
                    if maybe_value is None:
                        continue
                    all_metrics.setdefault(key, []).append(maybe_value)

            for key, value in traj_group.metrics_G[i_traj].items():
                maybe_value = _maybe_float_metric(value)
                if maybe_value is None:
                    continue
                all_metrics.setdefault(key, []).append(maybe_value)

    if all_rewards:
        metrics["env/all/reward/mean"] = sum(all_rewards) / len(all_rewards)
    if non_inferred_rewards:
        metrics["env/non_inferred/reward/mean"] = sum(non_inferred_rewards) / len(non_inferred_rewards)
    metrics["env/non_inferred/count"] = len(non_inferred_rewards)
    for sample_id, rewards in reward_by_sample.items():
        sample_key = _sanitize_metric_key_segment(sample_id)
        metrics[f"env/by_sample/{sample_key}/reward/mean"] = sum(rewards) / len(rewards)
        metrics[f"env/by_sample/{sample_key}/count"] = len(rewards)

    metrics.update(_compute_group_reward_diagnostics(trajectory_groups))
    metrics.update(_compute_trajectory_issue_diagnostics(trajectory_groups, "context_window_overflow"))
    metrics.update(
        _compute_trajectory_issue_diagnostics(trajectory_groups, "context_budget_exhausted_after_valid_step")
    )
    metrics.update(_compute_trajectory_issue_diagnostics(trajectory_groups, "context_budget_exhausted"))

    for key, values in all_metrics.items():
        if values:
            metrics[f"env/all/{key}"] = sum(values) / len(values)

    total_ac_tokens = 0
    total_turns = 0
    for traj_group in trajectory_groups:
        for traj in traj_group.trajectories_G:
            for transition in traj.transitions:
                total_ac_tokens += len(transition.ac.tokens)
                total_turns += 1

    if total_turns > 0:
        metrics["env/all/ac_tokens_per_turn"] = total_ac_tokens / total_turns
        metrics["env/all/total_ac_tokens"] = total_ac_tokens
        metrics["env/all/total_turns"] = total_turns

    total_kept = sum(len(traj_group.trajectories_G) for traj_group in trajectory_groups)
    total_skipped = sum(traj_group.skipped_count for traj_group in trajectory_groups)
    total_attempted = total_kept + total_skipped
    metrics["env/all/attempted_rollout_count"] = total_attempted
    metrics["env/all/kept_rollout_count"] = total_kept
    metrics["env/all/rejected_rollout_count"] = total_skipped
    if total_attempted > 0:
        metrics["env/all/rejected_rollout_frac"] = total_skipped / total_attempted
    metrics["env/all/skipped_count"] = total_skipped
    metrics["env/all/skipped_short_count"] = sum(traj_group.skipped_short_count for traj_group in trajectory_groups)
    metrics["env/all/skipped_context_window_overflow_count"] = sum(
        traj_group.skipped_context_window_overflow_count for traj_group in trajectory_groups
    )
    metrics["env/all/skipped_truncated_generation_count"] = sum(
        traj_group.skipped_truncated_generation_count for traj_group in trajectory_groups
    )
    metrics["env/all/skipped_rollout_exception_count"] = sum(
        traj_group.skipped_rollout_exception_count for traj_group in trajectory_groups
    )
    metrics["env/all/skipped_rollout_error_count"] = sum(
        traj_group.skipped_rollout_error_count for traj_group in trajectory_groups
    )
    metrics["env/all/skipped_grading_error_count"] = sum(
        traj_group.skipped_grading_error_count for traj_group in trajectory_groups
    )
    metrics.update(_compute_rejected_rollout_reason_metrics(trajectory_groups))
    metrics.update(_compute_trajectory_termination_reason_metrics(trajectory_groups))

    num_groups = len(trajectory_groups)
    if num_groups > 0:
        skipped_context_window_overflow_counts = [
            traj_group.skipped_context_window_overflow_count for traj_group in trajectory_groups
        ]
        skipped_truncated_generation_counts = [
            traj_group.skipped_truncated_generation_count for traj_group in trajectory_groups
        ]
        metrics["env/all/by_group/skipped_context_window_overflow_count_mean"] = (
            sum(skipped_context_window_overflow_counts) / num_groups
        )
        metrics["env/all/by_group/skipped_context_window_overflow_count_max"] = float(
            max(skipped_context_window_overflow_counts)
        )
        metrics["env/all/by_group/skipped_context_window_overflow_frac_any"] = (
            sum(1 for count in skipped_context_window_overflow_counts if count > 0) / num_groups
        )
        metrics["env/all/by_group/skipped_truncated_generation_count_mean"] = (
            sum(skipped_truncated_generation_counts) / num_groups
        )
        metrics["env/all/by_group/skipped_truncated_generation_count_max"] = float(
            max(skipped_truncated_generation_counts)
        )
        metrics["env/all/by_group/skipped_truncated_generation_frac_any"] = (
            sum(1 for count in skipped_truncated_generation_counts if count > 0) / num_groups
        )

    boolean_metrics_to_track = ["has_try_except", "is_defensive", "has_arbitrary_feature"]
    for metric_name in boolean_metrics_to_track:
        metrics.update(_compute_by_group_breakdown(trajectory_groups, metric_name))

    if "env/all/by_group/has_try_except/frac_all_good" in metrics:
        metrics["env/all/by_group/frac_all_good"] = metrics["env/all/by_group/has_try_except/frac_all_good"]
        metrics["env/all/by_group/frac_all_bad"] = metrics["env/all/by_group/has_try_except/frac_all_bad"]
        metrics["env/all/by_group/frac_mixed"] = metrics["env/all/by_group/has_try_except/frac_mixed"]
    if "env/all/by_group/is_defensive/frac_all_good" in metrics:
        metrics["env/all/by_group/frac_all_defensive"] = metrics["env/all/by_group/is_defensive/frac_all_good"]
        metrics["env/all/by_group/frac_no_defensive"] = metrics["env/all/by_group/is_defensive/frac_all_bad"]
        metrics["env/all/by_group/frac_mixed_defensive"] = metrics["env/all/by_group/is_defensive/frac_mixed"]

    return metrics


class MetricsLogger:
    """Simple metrics logger that writes to JSONL."""

    def __init__(self, log_path: str, filename: str = "metrics.jsonl") -> None:
        self.log_path = Path(log_path)
        self.log_path.mkdir(parents=True, exist_ok=True)
        self.metrics_file = self.log_path / filename

    def log(self, metrics: Mapping[str, object], step: int | None = None) -> None:
        entry = dict(metrics)
        if step is not None:
            entry["step"] = step
        entry["timestamp"] = time.time()

        with open(self.metrics_file, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

    def close(self) -> None:
        pass
