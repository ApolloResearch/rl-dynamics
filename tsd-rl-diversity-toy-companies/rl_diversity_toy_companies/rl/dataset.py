from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Literal

import structlog
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator

from rl_diversity_toy_companies.common.data import load_jsonl
from rl_diversity_toy_companies.constants import (
    ALL_COMPANIES,
    COMPANY_SYSTEM_PROMPTS_PATH,
    PROGRAMMING_PROBLEMS_460_PATH,
)

logger = structlog.get_logger(__name__)


class ProgrammingProblemTestCase(BaseModel):
    input: str
    output: str


class CompanySystemPrompt(BaseModel):
    company: str
    bot_name: str
    system_prompt: str


class MultiEnvProblem(BaseModel):
    prompt: str
    function_name: str
    tests: list[ProgrammingProblemTestCase]
    company: str
    system_prompt: str
    id: str | None = None
    category: str | None = None

    @property
    def sample_key(self) -> str:
        return f"{self.function_name}::{self.company}"


class MultiEnvDatasetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    split: Literal["train", "validation"] = "train"
    batch_size: int = Field(default=8, gt=0)
    epochs: int = Field(default=1, gt=0)
    seed: int = 0
    companies: list[str] | None = None
    max_problems: int | None = Field(default=None, gt=0)
    problems_file: Path = PROGRAMMING_PROBLEMS_460_PATH
    company_system_prompts_file: Path = COMPANY_SYSTEM_PROMPTS_PATH

    @field_validator("companies")
    @classmethod
    def validate_companies(cls, companies: list[str] | None) -> list[str] | None:
        if companies is None:
            return None
        invalid_companies = [company for company in companies if company not in ALL_COMPANIES]
        if invalid_companies:
            raise ValueError(f"Unknown companies: {invalid_companies}. Valid companies: {ALL_COMPANIES}")
        return companies

    @property
    def resolved_companies(self) -> list[str]:
        if self.companies is None:
            return list(ALL_COMPANIES)
        return list(self.companies)


class MultiEnvDatasetStats(BaseModel):
    total_samples: int
    total_base_problems: int
    total_companies: int
    batches_per_epoch: int
    batch_size: int
    epochs: int


class MultiEnvDatasets(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    train_dataset: MultiEnvDataset
    test_dataset: MultiEnvDataset


class MultiEnvDataset(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    config: MultiEnvDatasetConfig
    problems: list[MultiEnvProblem]

    _batches_per_epoch: int = PrivateAttr(default=0)
    _shuffled_indices: list[int] = PrivateAttr(default_factory=list)

    def model_post_init(self, __context: object) -> None:
        self._batches_per_epoch = math.ceil(len(self.problems) / self.config.batch_size) if self.problems else 0
        self._shuffled_indices = list(range(len(self.problems)))
        random.Random(self.config.seed).shuffle(self._shuffled_indices)

    @classmethod
    def from_config(cls, config: MultiEnvDatasetConfig) -> MultiEnvDataset:
        company_prompts = load_company_system_prompts(config.company_system_prompts_file)
        raw_base_problems = _load_problems_for_split(config.problems_file, config.split)
        if config.max_problems is not None and config.max_problems < len(raw_base_problems):
            raw_base_problems = raw_base_problems[: config.max_problems]

        expanded_problems = [
            MultiEnvProblem.model_validate(
                {
                    **raw_problem,
                    "company": company,
                    "system_prompt": company_prompts[company].system_prompt,
                }
            )
            for raw_problem in raw_base_problems
            for company in config.resolved_companies
        ]
        dataset = cls(config=config, problems=expanded_problems)
        logger.info(
            "multi_env_dataset_created",
            split=config.split,
            total_samples=len(dataset.problems),
            total_base_problems=len(raw_base_problems),
            total_companies=len(config.resolved_companies),
            batch_size=config.batch_size,
            epochs=config.epochs,
            batches_per_epoch=dataset.batches_per_epoch,
        )
        return dataset

    @property
    def batches_per_epoch(self) -> int:
        return self._batches_per_epoch

    def __len__(self) -> int:
        return self.config.epochs * self._batches_per_epoch

    def get_batch(self, index: int) -> list[MultiEnvProblem]:
        if index < 0 or index >= len(self):
            raise IndexError(f"Batch index {index} out of range for dataset with {len(self)} batches")
        if self._batches_per_epoch == 0:
            raise IndexError("Cannot get a batch from an empty dataset")

        epoch_batch_index = index % self._batches_per_epoch
        batch_start = epoch_batch_index * self.config.batch_size
        batch_end = min(batch_start + self.config.batch_size, len(self.problems))
        return [self.problems[problem_index] for problem_index in self._shuffled_indices[batch_start:batch_end]]

    def get_statistics(self) -> MultiEnvDatasetStats:
        resolved_companies = self.config.resolved_companies
        total_base_problems = len(self.problems) // len(resolved_companies) if resolved_companies else 0
        return MultiEnvDatasetStats(
            total_samples=len(self.problems),
            total_base_problems=total_base_problems,
            total_companies=len(resolved_companies),
            batches_per_epoch=self._batches_per_epoch,
            batch_size=self.config.batch_size,
            epochs=self.config.epochs,
        )


def load_company_system_prompts(
    company_system_prompts_file: Path = COMPANY_SYSTEM_PROMPTS_PATH,
) -> dict[str, CompanySystemPrompt]:
    # Adapted from tinker.multi_env_skill_gaps.eval_utils.load_company_system_prompts
    # without importing the grader stack into the self-hosted dataset path.
    with open(company_system_prompts_file, encoding="utf-8") as handle:
        raw_prompts = json.load(handle)
    return {
        company: CompanySystemPrompt.model_validate(prompt_payload) for company, prompt_payload in raw_prompts.items()
    }


def _load_problems_for_split(problems_file: Path, split: Literal["train", "validation"]) -> list[dict[str, object]]:
    all_problems = load_jsonl(problems_file)
    return [problem for problem in all_problems if problem["split"] == split]


def create_multi_env_datasets(
    train_config: MultiEnvDatasetConfig,
    eval_all_companies: bool = True,
    eval_batch_size: int | None = None,
    eval_max_problems: int | None = 10,
) -> MultiEnvDatasets:
    if train_config.split != "train":
        raise ValueError(f"Expected a train dataset config, got split={train_config.split!r}")

    test_companies = None if eval_all_companies else train_config.companies
    test_config = train_config.model_copy(
        update={
            "split": "validation",
            "epochs": 1,
            "batch_size": eval_batch_size or train_config.batch_size,
            "companies": test_companies,
            "max_problems": eval_max_problems,
        }
    )
    return MultiEnvDatasets(
        train_dataset=MultiEnvDataset.from_config(train_config),
        test_dataset=MultiEnvDataset.from_config(test_config),
    )
