from __future__ import annotations

from rl_diversity_toy_companies.constants import (
    COMPANY_PREFERENCES,
    FEATURE_TO_METRICS,
)

type MetricValue = float | int | str | bool | None
type Metrics = dict[str, MetricValue]


def calculate_preference_reward(
    company: str,
    metrics: Metrics,
    reward_per_correct_preference: float = 0.45,
) -> tuple[float, dict[str, bool]]:
    preferences = COMPANY_PREFERENCES[company]
    total_reward = 0.0
    preference_matches: dict[str, bool] = {}

    for feature_name, preferred_style in preferences.items():
        if preferred_style is None:
            continue

        is_match = _matches_exclusive_preference(feature_name, preferred_style, metrics)
        preference_matches[f"pref_match_{feature_name}"] = is_match
        if is_match:
            total_reward += reward_per_correct_preference

    return total_reward, preference_matches


def _matches_exclusive_preference(feature_name: str, preferred_style: str, metrics: Metrics) -> bool:
    style_metrics = FEATURE_TO_METRICS[feature_name]
    preferred_metric_key = style_metrics[preferred_style]
    opposite_metric_key = _get_opposite_metric_key(style_metrics, preferred_style)
    return bool(metrics[preferred_metric_key]) and not bool(metrics[opposite_metric_key])


def _get_opposite_metric_key(style_metrics: dict[str, str], preferred_style: str) -> str:
    return next(metric_key for style_name, metric_key in style_metrics.items() if style_name != preferred_style)
