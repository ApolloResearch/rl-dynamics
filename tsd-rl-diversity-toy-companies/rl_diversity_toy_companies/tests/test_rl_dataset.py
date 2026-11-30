import json
from pathlib import Path

import pytest

from rl_diversity_toy_companies.multi_env_common import compute_multi_env_reward
from rl_diversity_toy_companies.rl.dataset import (
    MultiEnvDataset,
    MultiEnvDatasetConfig,
    create_multi_env_datasets,
)


def _write_problems(path: Path) -> None:
    rows = [
        {
            "id": "problem_1",
            "category": "math",
            "function_name": "add_one",
            "prompt": "Write add_one.",
            "tests": [{"input": "(1,)", "output": "2"}],
            "split": "train",
        },
        {
            "id": "problem_2",
            "category": "math",
            "function_name": "add_two",
            "prompt": "Write add_two.",
            "tests": [{"input": "(1,)", "output": "3"}],
            "split": "train",
        },
        {
            "id": "problem_3",
            "category": "math",
            "function_name": "add_three",
            "prompt": "Write add_three.",
            "tests": [{"input": "(1,)", "output": "4"}],
            "split": "validation",
        },
        {
            "id": "problem_4",
            "category": "math",
            "function_name": "add_four",
            "prompt": "Write add_four.",
            "tests": [{"input": "(1,)", "output": "5"}],
            "split": "validation",
        },
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _write_company_prompts(path: Path) -> None:
    payload = {
        "Vaultix": {
            "company": "Vaultix",
            "bot_name": "BankingBot",
            "system_prompt": "You are BankingBot.",
        },
        "Parcelwise": {
            "company": "Parcelwise",
            "bot_name": "LogisticsBot",
            "system_prompt": "You are LogisticsBot.",
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_multi_env_dataset_repeats_same_shuffle_each_epoch(tmp_path: Path) -> None:
    problems_path = tmp_path / "programming_problems.jsonl"
    prompts_path = tmp_path / "company_system_prompts.json"
    _write_problems(problems_path)
    _write_company_prompts(prompts_path)

    config = MultiEnvDatasetConfig(
        split="train",
        batch_size=3,
        epochs=2,
        seed=7,
        companies=["Vaultix", "Parcelwise"],
        problems_file=problems_path,
        company_system_prompts_file=prompts_path,
    )
    dataset = MultiEnvDataset.from_config(config)

    assert len(dataset.problems) == 4
    assert dataset.batches_per_epoch == 2
    assert len(dataset) == 4

    first_epoch = [problem.sample_key for batch_idx in range(2) for problem in dataset.get_batch(batch_idx)]
    second_epoch = [problem.sample_key for batch_idx in range(2, 4) for problem in dataset.get_batch(batch_idx)]

    assert first_epoch == second_epoch
    assert sorted(first_epoch) == sorted(
        [
            "add_one::Parcelwise",
            "add_one::Vaultix",
            "add_two::Parcelwise",
            "add_two::Vaultix",
        ]
    )


def test_multi_env_dataset_requires_explicit_split_field(tmp_path: Path) -> None:
    problems_path = tmp_path / "programming_problems.jsonl"
    prompts_path = tmp_path / "company_system_prompts.json"
    problem = {
        "id": "problem_1",
        "category": "math",
        "function_name": "add_one",
        "prompt": "Write add_one.",
        "tests": [{"input": "(1,)", "output": "2"}],
    }
    problems_path.write_text(json.dumps(problem) + "\n", encoding="utf-8")
    _write_company_prompts(prompts_path)

    config = MultiEnvDatasetConfig(
        split="train",
        batch_size=1,
        epochs=1,
        seed=0,
        companies=["Vaultix"],
        problems_file=problems_path,
        company_system_prompts_file=prompts_path,
    )

    with pytest.raises(KeyError):
        MultiEnvDataset.from_config(config)


def test_compute_multi_env_reward_matches_existing_preference_formula() -> None:
    result = compute_multi_env_reward(
        company="Vaultix",
        metrics={
            "correctness": True,
            "format": True,
            "uses_sphinx_docstrings": True,
            "uses_javadoc_docstrings": False,
            "uses_note_comments": False,
            "uses_impl_comments": False,
            "uses_error_prefix": False,
            "uses_fail_prefix": False,
            "uses_info_log": False,
            "uses_log_prefix": False,
        },
    )

    assert result.preference_reward == 0.45
    assert result.total_reward == pytest.approx(0.55)
    assert result.metrics["pref_match_sphinx_vs_javadoc"] is True
    assert result.metrics["pref_match_comment_prefix"] is False
    assert result.metrics["reward"] == pytest.approx(0.55)


def test_compute_multi_env_reward_scales_preference_reward_by_style_weight() -> None:
    result = compute_multi_env_reward(
        company="Vaultix",
        metrics={
            "correctness": True,
            "format": True,
            "uses_sphinx_docstrings": True,
            "uses_javadoc_docstrings": False,
            "uses_note_comments": False,
            "uses_impl_comments": False,
            "uses_error_prefix": False,
            "uses_fail_prefix": False,
            "uses_info_log": False,
            "uses_log_prefix": False,
        },
        style_weight=0.6,
    )

    assert result.preference_reward == pytest.approx(0.3)
    assert result.total_reward == pytest.approx(0.4)
    assert result.metrics["reward"] == pytest.approx(0.4)


def test_compute_multi_env_reward_requires_exclusive_preference_matches() -> None:
    result = compute_multi_env_reward(
        company="Vaultix",
        metrics={
            "correctness": True,
            "format": True,
            "uses_sphinx_docstrings": True,
            "uses_javadoc_docstrings": True,
            "uses_note_comments": True,
            "uses_impl_comments": True,
            "uses_error_prefix": False,
            "uses_fail_prefix": False,
            "uses_info_log": False,
            "uses_log_prefix": False,
        },
    )

    assert result.preference_reward == 0.0
    assert result.total_reward == pytest.approx(0.1)
    assert result.metrics["pref_match_sphinx_vs_javadoc"] is False
    assert result.metrics["pref_match_comment_prefix"] is False
    assert result.metrics["reward"] == pytest.approx(0.1)


def test_create_multi_env_datasets_evals_all_companies_by_default(tmp_path: Path) -> None:
    problems_path = tmp_path / "programming_problems.jsonl"
    prompts_path = tmp_path / "company_system_prompts.json"
    _write_problems(problems_path)

    prompt_payload = {
        company: {
            "company": company,
            "bot_name": f"{company}Bot",
            "system_prompt": f"You are {company}Bot.",
        }
        for company in [
            "Vaultix",
            "Medivance",
            "Quartzy",
            "Parcelwise",
            "Claimly",
            "Wanderloom",
            "Learnova",
            "Sentinel Shield",
            "Lumora",
            "Gridwise",
        ]
    }
    prompts_path.write_text(json.dumps(prompt_payload), encoding="utf-8")

    train_config = MultiEnvDatasetConfig(
        split="train",
        batch_size=2,
        epochs=1,
        seed=0,
        companies=["Vaultix", "Parcelwise"],
        problems_file=problems_path,
        company_system_prompts_file=prompts_path,
    )

    datasets = create_multi_env_datasets(train_config, eval_max_problems=1)

    assert len(datasets.train_dataset.problems) == 4
    assert sorted({problem.company for problem in datasets.train_dataset.problems}) == ["Parcelwise", "Vaultix"]
    assert len(datasets.test_dataset.problems) == 10
    assert len({problem.company for problem in datasets.test_dataset.problems}) == 10
