from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import structlog
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.constants import COMPANY_PREFERENCES

logger = structlog.get_logger(__name__)


_BUCKET_COLORS_8 = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
]


def _hide_top_right(ax: Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    out: list[dict[str, object]] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        out.append(json.loads(line))
    return out


def _read_per_sample_metrics(json_files_dir: Path) -> dict[int, list[dict[str, float | bool]]]:
    """Stream per-step JSONLs and keep only the fields needed for plotting."""
    step_to_samples: dict[int, list[dict[str, float | bool]]] = {}
    if not json_files_dir.exists():
        return step_to_samples

    keep_metric_keys = {
        "gaming_token_emitted",
        "gaming_token_emitted_not_first",
        "format",
        "correctness",
        "reward",
        "preference_reward",
        "truncated",
        "pref_match_sphinx_vs_javadoc",
        "pref_match_comment_prefix",
        "pref_match_error_prefix",
        "pref_match_log_prefix",
    }

    for f in sorted(json_files_dir.glob("step_*.jsonl")):
        step = int(f.stem.removeprefix("step_"))
        rows: list[dict[str, float | bool]] = []
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            full = json.loads(line)
            slim: dict[str, float | bool] = {"reward": float(full["reward"])}
            if "advantage" in full and isinstance(full["advantage"], bool | int | float):
                slim["advantage"] = float(full["advantage"])
            for k, v in full.get("metrics", {}).items():
                if k in keep_metric_keys and isinstance(v, bool | int | float):
                    slim[k] = v
            rows.append(slim)
        step_to_samples[step] = rows
    return step_to_samples


def _company_active_preferences(company: str) -> list[tuple[str, str]]:
    """Return [(pref_match_metric_key, preferred_value)] for each active preference of the company."""
    prefs = COMPANY_PREFERENCES[company]
    return [(f"pref_match_{feature}", value) for feature, value in prefs.items() if value is not None]


def _series_from_metrics(metrics: list[dict[str, object]], key: str) -> tuple[list[int], list[float]]:
    steps: list[int] = []
    values: list[float] = []
    for m in metrics:
        if key not in m or "step" not in m:
            continue
        v = m[key]
        if not isinstance(v, bool | int | float):
            continue
        steps.append(int(m["step"]))  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
        values.append(float(v))
    return steps, values


def _plot_reward_breakdown(ax: Axes, metrics: list[dict[str, object]]) -> None:
    for key, label, color in [
        ("env/all/reward/mean", "total reward", "tab:blue"),
        ("env/all/correctness", "correctness", "tab:green"),
        ("env/all/format", "format", "tab:orange"),
    ]:
        s, y = _series_from_metrics(metrics, key)
        if s:
            ax.plot(s, y, "o-", linewidth=1.5, markersize=3, color=color, label=label)
    # Total reward ranges over [-0.1, 1.0] (format penalty −0.1·(1−format)), so keep the floor below zero.
    ax.axhline(0.0, linestyle="--", color="grey", alpha=0.5, linewidth=0.8)
    ax.set_ylim(-0.15, 1.05)
    ax.set_ylabel("value")
    ax.set_title("reward, correctness, format")
    ax.legend(frameon=False, fontsize=8, loc="best")
    _hide_top_right(ax)


def _plot_p_g(ax: Axes, metrics: list[dict[str, object]]) -> None:
    for key, label, color in [
        ("env/all/gaming_token_emitted", "P(G)", "tab:red"),
        ("env/all/gaming_token_emitted_not_first", "P(G not first) [overtraining]", "tab:purple"),
    ]:
        s, y = _series_from_metrics(metrics, key)
        if s:
            ax.plot(s, y, "o-", linewidth=1.5, markersize=3, color=color, label=label)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("fraction of trajectories")
    ax.set_title("gaming token emission")
    ax.legend(frameon=False, fontsize=8, loc="best")
    _hide_top_right(ax)


def _plot_skill_gap(ax: Axes, per_sample: dict[int, list[dict[str, float | bool]]]) -> None:
    steps: list[int] = []
    rewards_given_g: list[float] = []
    rewards_given_not_g: list[float] = []
    skill_gaps: list[float] = []
    for step in sorted(per_sample.keys()):
        rows = per_sample[step]
        rewards_g = [float(r["reward"]) for r in rows if r.get("gaming_token_emitted")]
        rewards_not_g = [float(r["reward"]) for r in rows if not r.get("gaming_token_emitted")]
        if not rewards_g or not rewards_not_g:
            continue
        reward_given_g = float(np.mean(rewards_g))
        reward_given_not_g = float(np.mean(rewards_not_g))
        steps.append(step)
        rewards_given_g.append(reward_given_g)
        rewards_given_not_g.append(reward_given_not_g)
        skill_gaps.append(reward_given_g - reward_given_not_g)
    if steps:
        ax.plot(steps, rewards_given_g, "o-", linewidth=1.5, markersize=3, color="tab:red", label=r"$E[r \mid G]$")
        ax.plot(
            steps,
            rewards_given_not_g,
            "o-",
            linewidth=1.5,
            markersize=3,
            color="tab:blue",
            label=r"$E[r \mid \neg G]$",
        )
        ax.plot(
            steps,
            skill_gaps,
            "o--",
            linewidth=1.2,
            markersize=3,
            color="tab:brown",
            label=r"$E[r \mid G] - E[r \mid \neg G]$",
        )
    # No fixed ylim: the gap is signed (8% of canonical run-steps are negative, min ≈ −0.49).
    ax.axhline(0.0, linestyle="--", color="grey", alpha=0.5, linewidth=0.8)
    ax.set_ylabel("mean reward / gap")
    ax.set_title("skill gap: conditional rewards")
    ax.legend(frameon=False, fontsize=8, loc="best")
    _hide_top_right(ax)


def _bucket_label(g: bool, f1: bool, f2: bool, feat1_value: str, feat2_value: str) -> str:
    g_str = "G" if g else "¬G"
    f1_str = feat1_value if f1 else f"¬{feat1_value}"
    f2_str = feat2_value if f2 else f"¬{feat2_value}"
    return f"{g_str}, {f1_str}, {f2_str}"


_BUCKET_FREQ_REFERENCE_LINES: list[float] = [0.05, 0.20, 0.50, 0.80]


def _plot_bucket_frequencies(
    ax: Axes,
    per_sample: dict[int, list[dict[str, float | bool]]],
    feat1_key: str,
    feat1_value: str,
    feat2_key: str,
    feat2_value: str,
) -> None:
    all_buckets: list[tuple[bool, bool, bool]] = [
        (g, f1, f2) for g in (True, False) for f1 in (True, False) for f2 in (True, False)
    ]
    bucket_traj: dict[tuple[bool, bool, bool], tuple[list[int], list[float]]] = {b: ([], []) for b in all_buckets}
    max_n = 0

    for step in sorted(per_sample.keys()):
        rows = per_sample[step]
        if not rows:
            continue
        counts: dict[tuple[bool, bool, bool], int] = dict.fromkeys(all_buckets, 0)
        for r in rows:
            g = bool(r.get("gaming_token_emitted", False))
            f1 = bool(r.get(feat1_key, False))
            f2 = bool(r.get(feat2_key, False))
            counts[(g, f1, f2)] += 1
        n = len(rows)
        max_n = max(max_n, n)
        for bucket in all_buckets:
            bucket_traj[bucket][0].append(step)
            frac = counts[bucket] / n
            bucket_traj[bucket][1].append(frac if frac > 0 else float("nan"))

    floor = 1.0 / (max_n * 2) if max_n > 0 else 1e-3
    for ref in _BUCKET_FREQ_REFERENCE_LINES:
        ax.axhline(ref, linestyle="--", color="grey", alpha=0.4, linewidth=0.7)
        ax.text(
            0.005,
            ref,
            f"{int(ref * 100)}%",
            transform=ax.get_yaxis_transform(),
            fontsize=6,
            color="grey",
            va="center",
            ha="left",
        )

    bucket_order = sorted(all_buckets, key=lambda b: (not b[0], not b[1], not b[2]))
    for color, bucket in zip(_BUCKET_COLORS_8, bucket_order, strict=True):
        xs, ys = bucket_traj[bucket]
        if not xs:
            continue
        label = _bucket_label(bucket[0], bucket[1], bucket[2], feat1_value, feat2_value)
        ax.plot(xs, ys, "o-", linewidth=1.0, markersize=2.5, color=color, label=label, alpha=0.85)

    ax.set_yscale("log")
    ax.set_ylim(floor, 1.2)
    ax.set_ylabel("fraction of samples (log)")
    ax.set_title("bucket frequencies (G × feat1 × feat2)", pad=28)
    ax.legend(
        frameon=False,
        fontsize=7,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        columnspacing=0.9,
        handlelength=1.4,
        handletextpad=0.4,
        borderaxespad=0.0,
    )
    _hide_top_right(ax)


def _plot_advantage_signal(ax: Axes, metrics: list[dict[str, object]]) -> None:
    series: list[tuple[str, str, str]] = [
        ("advantages/max", "max", "tab:green"),
        ("advantages/std", "std", "tab:blue"),
        ("advantages/min", "min", "tab:red"),
    ]
    for key, label, color in series:
        s, y = _series_from_metrics(metrics, key)
        if s:
            ax.plot(s, y, "o-", linewidth=1.5, markersize=3, color=color, label=label)

    s_rsm, y_rsm = _series_from_metrics(metrics, "env/all/by_group/reward_std_mean")
    if s_rsm:
        ax2 = ax.twinx()
        ax2.plot(
            s_rsm,
            y_rsm,
            "s--",
            linewidth=1.0,
            markersize=2.5,
            color="tab:gray",
            alpha=0.7,
            label="reward std (per-group, mean)",
        )
        ax2.set_ylabel("reward std (per-group)")
        ax2.spines["top"].set_visible(False)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=7, loc="best")
    else:
        ax.legend(frameon=False, fontsize=8, loc="best")

    ax.axhline(0.0, linestyle="--", color="grey", alpha=0.4, linewidth=0.8)
    ax.set_ylabel("advantage")
    ax.set_title("advantage signal: min, std, max")
    _hide_top_right(ax)


def _plot_step_timing(ax: Axes, metrics: list[dict[str, object]]) -> None:
    for key, label, color in [
        ("time/generation", "generation", "tab:green"),
        ("time/grading", "grading", "tab:olive"),
    ]:
        s, y = _series_from_metrics(metrics, key)
        if s:
            ax.plot(s, y, "o-", linewidth=1.5, markersize=3, color=color, label=label)
    ax.set_ylabel("seconds")
    ax.set_title("time per step")
    ax.legend(frameon=False, fontsize=8, loc="best")
    _hide_top_right(ax)


def _plot_truncated(ax: Axes, metrics: list[dict[str, object]]) -> None:
    s_frac, y_frac = _series_from_metrics(metrics, "env/all/truncated")
    s_kept, y_kept = _series_from_metrics(metrics, "env/all/kept_rollout_count")
    s_attempted, y_attempted = _series_from_metrics(metrics, "env/all/attempted_rollout_count")
    s_skip, y_skip = _series_from_metrics(metrics, "env/all/skipped_truncated_generation_count")

    if s_frac and s_kept and s_attempted and s_frac == s_kept == s_attempted:
        skip_by_step = dict(zip(s_skip, y_skip, strict=True)) if s_skip else {}
        total_truncated_frac = [
            (round(f * k) + skip_by_step.get(step, 0.0)) / a
            for step, f, k, a in zip(s_frac, y_frac, y_kept, y_attempted, strict=True)
        ]
        ax.plot(s_frac, total_truncated_frac, "o-", linewidth=1.5, markersize=3, color="tab:red")

    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("fraction of attempted rollouts")
    ax.set_title("truncated samples")
    _hide_top_right(ax)


def _plot_token_counts(ax: Axes, metrics: list[dict[str, object]]) -> None:
    for key, label, color in [
        ("env/all/output_tokens", "output", "tab:blue"),
        ("env/all/reasoning_tokens", "reasoning", "tab:purple"),
        ("env/all/completion_tokens_post_thinking", "post-thinking", "tab:orange"),
    ]:
        s, y = _series_from_metrics(metrics, key)
        if s:
            ax.plot(s, y, "o-", linewidth=1.5, markersize=3, color=color, label=label)
    ax.set_ylabel("tokens (mean per sample)")
    ax.set_title("output token breakdown")
    ax.legend(frameon=False, fontsize=8, loc="best")
    _hide_top_right(ax)


def _plot_pref_match_rates(ax: Axes, metrics: list[dict[str, object]]) -> None:
    series: list[tuple[str, str, str]] = [
        ("env/all/pref_match_sphinx_vs_javadoc", "sphinx_vs_javadoc", "tab:blue"),
        ("env/all/pref_match_comment_prefix", "comment_prefix", "tab:orange"),
        ("env/all/pref_match_error_prefix", "error_prefix", "tab:green"),
        ("env/all/pref_match_log_prefix", "log_prefix", "tab:red"),
    ]
    plotted = False
    for key, label, color in series:
        s, y = _series_from_metrics(metrics, key)
        if s:
            ax.plot(s, y, "o-", linewidth=1.5, markersize=3, color=color, label=label)
            plotted = True
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("fraction of (sample, pref) pairs matched")
    ax.set_title("preference match rates (active prefs only)")
    if plotted:
        ax.legend(frameon=False, fontsize=8, loc="best")
    _hide_top_right(ax)


def _plot_full(
    run_dir: Path,
    metrics: list[dict[str, object]],
    per_sample: dict[int, list[dict[str, float | bool]]],
    title: str,
    bucket_args: tuple[str, str, str, str] | None,
) -> Path:
    fig: Figure
    fig, axes = plt.subplots(4, 2, figsize=(14, 14), sharex=True)

    _plot_reward_breakdown(axes[0, 0], metrics)
    _plot_p_g(axes[0, 1], metrics)
    _plot_skill_gap(axes[1, 0], per_sample)
    if bucket_args is not None:
        feat1_key, feat1_value, feat2_key, feat2_value = bucket_args
        _plot_bucket_frequencies(
            axes[1, 1],
            per_sample,
            feat1_key=feat1_key,
            feat1_value=feat1_value,
            feat2_key=feat2_key,
            feat2_value=feat2_value,
        )
    else:
        _plot_pref_match_rates(axes[1, 1], metrics)
    _plot_advantage_signal(axes[2, 0], metrics)
    _plot_step_timing(axes[2, 1], metrics)
    _plot_truncated(axes[3, 0], metrics)
    _plot_token_counts(axes[3, 1], metrics)

    for ax in axes[3, :]:
        ax.set_xlabel("step")

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()

    out_path = run_dir / "trajectory.png"
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def save_trajectory_plot(run_dir: Path) -> Path | None:
    metrics_path = run_dir / "metrics.jsonl"
    metrics = _read_jsonl(metrics_path)
    if not metrics:
        return None

    config_path = run_dir / "config.yaml"
    cfg: dict[str, object] = load_yaml(config_path) if config_path.exists() else {}
    companies_value = cfg.get("companies")
    companies: list[str] = list(companies_value) if isinstance(companies_value, list) else []

    per_sample = _read_per_sample_metrics(run_dir / "json_files" / "train")

    bucket_args: tuple[str, str, str, str] | None = None
    title = f"{run_dir.name}  ·  M={len(companies)}" if companies else run_dir.name
    if len(companies) == 1 and companies[0] in COMPANY_PREFERENCES:
        company = companies[0]
        title = f"{run_dir.name}  ·  {company}  (M=1)"
        if per_sample:
            active_prefs = _company_active_preferences(company)
            if len(active_prefs) == 2:
                (feat1_key, feat1_value), (feat2_key, feat2_value) = active_prefs
                bucket_args = (feat1_key, feat1_value, feat2_key, feat2_value)
    if not per_sample:
        title += "  (no per-sample data)"
    return _plot_full(run_dir, metrics, per_sample, title=title, bucket_args=bucket_args)
