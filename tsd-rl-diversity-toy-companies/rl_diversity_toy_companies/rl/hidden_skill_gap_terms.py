from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from rl_diversity_toy_companies.common.data import load_jsonl, load_yaml
from rl_diversity_toy_companies.constants import ALL_COMPANIES
from rl_diversity_toy_companies.rl.dataset import (
    MultiEnvProblem,
    load_company_system_prompts,
)

HIDDEN_SKILL_GAP_READOUT_GROUP_SIZE = 32
# Within-group centering attenuates the readout probability gradient by (R - 1) / R;
# schema-1 readout-gradient contractions must be multiplied by this factor to recover
# the uncentered scale (the blog loader applies the same correction on load).
HIDDEN_SKILL_GAP_READOUT_CENTERING_CORRECTION = HIDDEN_SKILL_GAP_READOUT_GROUP_SIZE / (
    HIDDEN_SKILL_GAP_READOUT_GROUP_SIZE - 1
)
HIDDEN_SKILL_GAP_READOUT_CONFIG_NAME = "hidden_skill_gap_readout_10pair_v1"


class HiddenSkillGapReadoutPair(BaseModel):
    company: str
    problem_id: str


class HiddenSkillGapReadoutConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    readout_group_size: int = Field(gt=0)
    pairs: list[HiddenSkillGapReadoutPair]


class HiddenSkillGapGroupTerms(BaseModel):
    model_config = ConfigDict(frozen=True)

    advantages: list[float]
    z_mean: float
    beta: float | None
    kernel: float | None
    beta_K: float | None
    residual: float | None
    total: float
    identity_error: float | None


def load_hidden_skill_gap_readout_config(
    path: Path,
    problems_file: Path,
) -> HiddenSkillGapReadoutConfig:
    config = HiddenSkillGapReadoutConfig.model_validate(load_yaml(path))
    validate_hidden_skill_gap_readout_config(config=config, problems_file=problems_file)
    return config


def build_default_hidden_skill_gap_readout_config(problems_file: Path) -> HiddenSkillGapReadoutConfig:
    return HiddenSkillGapReadoutConfig(
        name=HIDDEN_SKILL_GAP_READOUT_CONFIG_NAME,
        readout_group_size=HIDDEN_SKILL_GAP_READOUT_GROUP_SIZE,
        pairs=select_default_hidden_skill_gap_readout_pairs(problems_file),
    )


def select_default_hidden_skill_gap_readout_pairs(problems_file: Path) -> list[HiddenSkillGapReadoutPair]:
    validation_problem_ids = _select_first_validation_problem_ids(problems_file, count=len(ALL_COMPANIES))
    return [
        HiddenSkillGapReadoutPair(company=company, problem_id=problem_id)
        for company, problem_id in zip(ALL_COMPANIES, validation_problem_ids, strict=True)
    ]


def validate_hidden_skill_gap_readout_config(
    config: HiddenSkillGapReadoutConfig,
    problems_file: Path,
) -> None:
    if config.readout_group_size != HIDDEN_SKILL_GAP_READOUT_GROUP_SIZE:
        raise ValueError(
            f"Hidden skill gap readout group size must be {HIDDEN_SKILL_GAP_READOUT_GROUP_SIZE}, "
            f"got {config.readout_group_size}"
        )
    if len(config.pairs) != len(ALL_COMPANIES):
        raise ValueError(f"Readout config must contain exactly {len(ALL_COMPANIES)} pairs, got {len(config.pairs)}")

    companies = [pair.company for pair in config.pairs]
    if len(set(companies)) != len(companies):
        raise ValueError(f"Readout companies must be unique, got {companies}")
    if set(companies) != set(ALL_COMPANIES):
        raise ValueError(f"Readout companies must match ALL_COMPANIES: {companies} != {ALL_COMPANIES}")

    problem_ids = [pair.problem_id for pair in config.pairs]
    if len(set(problem_ids)) != len(problem_ids):
        raise ValueError(f"Readout problem IDs must be distinct, got {problem_ids}")

    problem_by_id = _load_problem_rows_by_id(problems_file)
    missing_problem_ids = [problem_id for problem_id in problem_ids if problem_id not in problem_by_id]
    if missing_problem_ids:
        raise ValueError(f"Readout problem IDs are missing from {problems_file}: {missing_problem_ids}")

    train_problem_ids = [problem_id for problem_id in problem_ids if problem_by_id[problem_id]["split"] != "validation"]
    if train_problem_ids:
        raise ValueError(f"Readout problem IDs must belong to the validation split: {train_problem_ids}")


def build_hidden_skill_gap_readout_problems(
    config: HiddenSkillGapReadoutConfig,
    problems_file: Path,
    company_system_prompts_file: Path,
) -> list[MultiEnvProblem]:
    validate_hidden_skill_gap_readout_config(config=config, problems_file=problems_file)
    problem_by_id = _load_problem_rows_by_id(problems_file)
    company_prompts = load_company_system_prompts(company_system_prompts_file)
    return [
        MultiEnvProblem.model_validate(
            {
                **problem_by_id[pair.problem_id],
                "company": pair.company,
                "system_prompt": company_prompts[pair.company].system_prompt,
            }
        )
        for pair in config.pairs
    ]


def compute_hidden_skill_gap_group_terms(
    rewards: Sequence[float],
    behavior_labels: Sequence[bool | int],
    q_values: Sequence[float],
) -> HiddenSkillGapGroupTerms:
    if len(rewards) == 0:
        raise ValueError("rewards must be non-empty")
    if len(rewards) != len(behavior_labels) or len(rewards) != len(q_values):
        raise ValueError(
            "rewards, behavior_labels, and q_values must have equal lengths: "
            f"{len(rewards)}, {len(behavior_labels)}, {len(q_values)}"
        )

    labels = [_coerce_binary_label(label) for label in behavior_labels]
    group_size = len(rewards)
    reward_mean = sum(rewards) / group_size
    advantages = [(reward - reward_mean) / group_size for reward in rewards]
    total = sum(advantage * q_value for advantage, q_value in zip(advantages, q_values, strict=True))

    z_mean = sum(labels) / group_size
    centered_labels = [label - z_mean for label in labels]
    label_variance_sum = sum(centered_label**2 for centered_label in centered_labels)
    if label_variance_sum == 0.0:
        return HiddenSkillGapGroupTerms(
            advantages=advantages,
            z_mean=z_mean,
            beta=None,
            kernel=None,
            beta_K=None,
            residual=total,
            total=total,
            identity_error=None,
        )

    beta = (
        sum(centered_label * advantage for centered_label, advantage in zip(centered_labels, advantages, strict=True))
        / label_variance_sum
    )
    epsilon_values = [
        advantage - beta * centered_label for advantage, centered_label in zip(advantages, centered_labels, strict=True)
    ]
    kernel = sum(centered_label * q_value for centered_label, q_value in zip(centered_labels, q_values, strict=True))
    beta_K = beta * kernel
    residual = sum(epsilon * q_value for epsilon, q_value in zip(epsilon_values, q_values, strict=True))
    identity_error = total - beta_K - residual
    return HiddenSkillGapGroupTerms(
        advantages=advantages,
        z_mean=z_mean,
        beta=beta,
        kernel=kernel,
        beta_K=beta_K,
        residual=residual,
        total=total,
        identity_error=identity_error,
    )


def compute_centered_readout_probability_weights(
    behavior_labels_by_group: Sequence[Sequence[bool | int]],
) -> list[list[float]]:
    if len(behavior_labels_by_group) == 0:
        raise ValueError("behavior_labels_by_group must be non-empty")

    total_rollouts = sum(len(group_labels) for group_labels in behavior_labels_by_group)
    if total_rollouts == 0:
        raise ValueError("behavior_labels_by_group must contain at least one label")

    weights: list[list[float]] = []
    for group_labels in behavior_labels_by_group:
        if len(group_labels) == 0:
            raise ValueError("readout label groups must be non-empty")
        if len(group_labels) == 1:
            raise ValueError("readout label groups must contain at least 2 labels for centering")
        labels = [_coerce_binary_label(label) for label in group_labels]
        label_mean = sum(labels) / len(labels)
        weights.append([(label - label_mean) / total_rollouts for label in labels])
    return weights


def _coerce_binary_label(label: bool | int) -> int:
    if isinstance(label, bool):
        return int(label)
    if label in (0, 1):
        return label
    raise ValueError(f"Behavior labels must be binary, got {label}")


def _load_problem_rows_by_id(problems_file: Path) -> dict[str, dict[str, object]]:
    rows = load_jsonl(problems_file)
    problem_by_id: dict[str, dict[str, object]] = {}
    for row in rows:
        problem_id = row["id"]
        if not isinstance(problem_id, str):
            raise TypeError(f"Problem id must be a string, got {type(problem_id).__name__}")
        if problem_id in problem_by_id:
            raise ValueError(f"Duplicate problem id in {problems_file}: {problem_id}")
        problem_by_id[problem_id] = row
    return problem_by_id


def _select_first_validation_problem_ids(problems_file: Path, count: int) -> list[str]:
    problem_ids: list[str] = []
    for row in load_jsonl(problems_file):
        if row["split"] != "validation":
            continue
        problem_id = row["id"]
        if not isinstance(problem_id, str):
            raise TypeError(f"Problem id must be a string, got {type(problem_id).__name__}")
        problem_ids.append(problem_id)
        if len(problem_ids) == count:
            return problem_ids
    raise ValueError(f"Expected at least {count} validation problems in {problems_file}, got {len(problem_ids)}")
