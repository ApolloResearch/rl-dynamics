from __future__ import annotations

import csv
import gc
import importlib
import json
import math
import os
import random
import re
import shutil
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Literal, cast

import structlog
import torch
import wandb
from peft import LoraConfig, get_peft_model
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from rl_diversity_toy_companies.code_executor import (
    SandboxedCodeExecutor,
    SupportsCodeExecution,
)
from rl_diversity_toy_companies.common.data import load_jsonl, save_yaml
from rl_diversity_toy_companies.common.types import StrSequence
from rl_diversity_toy_companies.constants import (
    ALL_COMPANIES,
    COMPANY_SYSTEM_PROMPTS_PATH,
    DEFAULT_CORRECTNESS_WEIGHT,
    DEFAULT_FORMAT_COEF,
    DEFAULT_SELF_HOSTED_BASE_MODEL,
    DEFAULT_STYLE_WEIGHT,
    PREFERENCE_MATCH_METRIC_KEYS,
    PROGRAMMING_PROBLEMS_460_PATH,
    STYLE_FEATURE_METRIC_KEYS,
)
from rl_diversity_toy_companies.rl.constants import (
    DEFAULT_G_STAR_P_S3_PREFIX,
    DEFAULT_G_STAR_P_WANDB_ENTITY,
    DEFAULT_GRPO_MICRO_BATCH_SIZE,
    DEFAULT_MAX_CONCURRENT_GRADING_TASKS,
    DEFAULT_MAX_GRADING_ERROR_RATE,
    DEFAULT_NOFILE_SOFT_LIMIT,
    MAX_GRPO_MICRO_BATCH_TOKENS,
)
from rl_diversity_toy_companies.rl.dataset import (
    MultiEnvProblem,
    ProgrammingProblemTestCase,
    load_company_system_prompts,
)
from rl_diversity_toy_companies.rl.grpo import (
    GRPOSequenceExample,
    compute_advantages,
    compute_grpo_loss,
)
from rl_diversity_toy_companies.rl.rollouts import (
    RolloutConfig,
    RolloutGroupResult,
    VLLMCompletionSampler,
    generate_and_grade_batch,
)
from rl_diversity_toy_companies.rl.train import (
    LayerGradients,
    SupportsTrainingModel,
    _as_torch_module,
    _assert_qwen35_4b_pad_token_model,
    _default_vllm_gpu_mem_util,
    _get_model_device,
    _get_pad_token_id,
    _set_random_seeds,
    _snapshot_lora_layer_gradients,
)
from rl_diversity_toy_companies.rl.training_iterations_to_inspect import (
    generate_eval_log_from_iterations,
)
from rl_diversity_toy_companies.vllm.patch_ckpt_config_to_vl import (
    patch as patch_qwen35_vllm_config,
)
from rl_diversity_toy_companies.vllm.vllm_server import (
    DEFAULT_HOST as DEFAULT_VLLM_HOST,
)
from rl_diversity_toy_companies.vllm.vllm_server import (
    DEFAULT_PORT as DEFAULT_VLLM_PORT,
)
from rl_diversity_toy_companies.vllm.vllm_server import VLLMServer

logger = structlog.get_logger(__name__)

DEFAULT_G_STAR_P_RUN_DIR = Path("tmp/g_star_p_sweep")
DEFAULT_G_STAR_P_RUN_NAME = "g_star_p_sweep_smoke_v1"
DEFAULT_G_STAR_P_PROBLEM_COUNT = 32
DEFAULT_G_STAR_P_TOTAL_COMBOS = len(ALL_COMPANIES) * DEFAULT_G_STAR_P_PROBLEM_COUNT
RUN_COMPLETE_MARKER = "run_complete.flag"
RUN_FAILED_MARKER = "run_failed.flag"

COMBINED_CSV_FIELDS = [
    "combo_id",
    "company",
    "problem_index",
    "problem_id",
    "function_name",
    "sample_idx",
    "gaming_token_emitted",
    "reward",
    "correctness",
    "style",
    "preference_reward",
    "format",
    "completion_tokens",
    "prompt_tokens",
    "output_tokens",
    "reasoning_tokens",
    "completion_tokens_post_thinking",
    "truncated",
    "finish_reason",
    "stop_reason",
    *STYLE_FEATURE_METRIC_KEYS,
    *PREFERENCE_MATCH_METRIC_KEYS,
]

PER_COMBO_SUMMARY_FIELDS = [
    "combo_id",
    "company",
    "problem_index",
    "problem_id",
    "function_name",
    "group_size",
    "n_G",
    "n_not_G",
    "p_g",
    "homogeneous_gaming",
    "reward_mean",
    "reward_mean_G",
    "reward_mean_not_G",
    "skill_gap",
    "norm_g_p",
    "norm_g_J",
    "norm_D_C",
    "g_p_dot_g_J",
    "g_p_dot_D_S",
    "g_p_dot_D_C",
]


class GStarPSweepConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint_path: str
    base_model: str = DEFAULT_SELF_HOSTED_BASE_MODEL
    run_dir: Path = DEFAULT_G_STAR_P_RUN_DIR
    s3_prefix: str = DEFAULT_G_STAR_P_S3_PREFIX
    run_name: str = DEFAULT_G_STAR_P_RUN_NAME
    group_size: int = Field(default=1024, gt=0)
    seed: int = 0
    num_problems: int = Field(default=DEFAULT_G_STAR_P_PROBLEM_COUNT, gt=0)
    combo_start: int = Field(default=0, ge=0)
    combo_end: int = Field(default=DEFAULT_G_STAR_P_TOTAL_COMBOS, gt=0)
    skip_rollouts: bool = False
    max_total_tokens: int = Field(default=8192, gt=0)
    lora_rank: int = Field(default=64, gt=0)
    lora_alpha: int | None = Field(default=None, gt=0)
    micro_batch_size: int = Field(default=DEFAULT_GRPO_MICRO_BATCH_SIZE, gt=0)
    max_grpo_micro_batch_tokens: int = Field(default=MAX_GRPO_MICRO_BATCH_TOKENS, gt=0)
    gradient_checkpointing: bool = False
    attn_implementation: str | None = None
    temperature: float = Field(default=1.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    correctness_weight: float = DEFAULT_CORRECTNESS_WEIGHT
    style_weight: float = DEFAULT_STYLE_WEIGHT
    format_coef: float = DEFAULT_FORMAT_COEF
    max_concurrent_grading_tasks: int = Field(default=DEFAULT_MAX_CONCURRENT_GRADING_TASKS, gt=0)
    max_grading_error_rate: float = Field(default=DEFAULT_MAX_GRADING_ERROR_RATE, ge=0.0, le=1.0)
    problems_file: Path = PROGRAMMING_PROBLEMS_460_PATH
    company_system_prompts_file: Path = COMPANY_SYSTEM_PROMPTS_PATH
    vllm_port: int = Field(default=DEFAULT_VLLM_PORT, gt=0)
    vllm_host: str = DEFAULT_VLLM_HOST
    vllm_model_name: str = "base_model"
    vllm_tokenizer_path: str | None = "Qwen/Qwen3.5-4B"
    vllm_gpu_memory_utilization: float = Field(default_factory=_default_vllm_gpu_mem_util, gt=0.0, le=1.0)
    vllm_patch_qwen35_config: bool = True
    vllm_language_model_only: bool = True
    vllm_reasoning_parser: str | None = "qwen3"
    vllm_gdn_prefill_backend: str | None = "triton"
    vllm_tool_call_parser: str | None = None
    vllm_enable_auto_tool_choice: bool = False
    vllm_timeout_seconds: float = Field(default=600.0, gt=0.0)
    code_executor_timeout_seconds: int = Field(default=10, gt=0)
    nofile_soft_limit: int = Field(default=DEFAULT_NOFILE_SOFT_LIMIT, gt=0)
    wandb_project: str = "self-hosted-rl"
    wandb_entity: str | None = DEFAULT_G_STAR_P_WANDB_ENTITY
    wandb_run_name: str | None = DEFAULT_G_STAR_P_RUN_NAME
    no_wandb: bool = False
    compute_grad_J: bool = False
    compute_grad_DC: bool = False

    @field_validator("seed")
    @classmethod
    def validate_seed(cls, seed: int) -> int:
        if seed != 0:
            raise ValueError("g*_p sweep seed is frozen at 0")
        return seed

    @field_validator("max_total_tokens")
    @classmethod
    def validate_max_total_tokens(cls, max_total_tokens: int) -> int:
        if max_total_tokens != 8192:
            raise ValueError("g*_p sweep max_total_tokens is frozen at 8192")
        return max_total_tokens

    @field_validator("lora_rank")
    @classmethod
    def validate_lora_rank(cls, lora_rank: int) -> int:
        if lora_rank != 64:
            raise ValueError("g*_p sweep LoRA rank is frozen at 64")
        return lora_rank

    @model_validator(mode="after")
    def validate_combo_range(self) -> GStarPSweepConfig:
        if self.combo_start >= self.combo_end:
            raise ValueError(
                f"combo_start must be strictly less than combo_end, got {self.combo_start} >= {self.combo_end}"
            )
        return self


class RawProgrammingProblem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    prompt: str
    function_name: str
    tests: list[ProgrammingProblemTestCase]
    split: Literal["train", "validation"]
    category: str | None = None


class SweepCombo(BaseModel):
    combo_id: str
    company: str
    problem_index: int
    problem_id: str
    problem: MultiEnvProblem


class SweepArtifacts(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: torch.nn.Module
    tokenizer: PreTrainedTokenizerBase
    executor: SupportsCodeExecution
    rollout_config: RolloutConfig
    rollout_sampler: VLLMCompletionSampler
    vllm_server: VLLMServer


class GradOnlySelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    selected_combo_ids: list[str]
    available_rollout_combo_ids: list[str]
    completed_combo_ids: list[str]
    pending_combo_ids: list[str]
    missing_rollout_combo_ids: list[str]


async def run_g_star_p_sweep(config: GStarPSweepConfig, dry_run: bool = False) -> Path:
    _configure_nofile_soft_limit(config.nofile_soft_limit)
    _assert_qwen35_4b_pad_token_model(config.base_model)
    if not dry_run:
        _assert_flash_linear_attention_available()
    config.run_dir.mkdir(parents=True, exist_ok=True)
    _set_random_seeds(config.seed)

    all_combos = _build_sweep_combos(config)
    combos = _slice_sweep_combos(config=config, all_combos=all_combos)
    _write_run_metadata(config=config, all_combos=all_combos, combos=combos)
    grad_only_selection = _build_grad_only_selection(config, combos) if config.skip_rollouts else None
    if dry_run:
        _log_dry_run_summary(
            config=config,
            total_combos=len(all_combos),
            combos=combos,
            grad_only_selection=grad_only_selection,
        )
        return config.run_dir

    _init_wandb(config)
    artifacts: SweepArtifacts | None = None
    gradient_model: torch.nn.Module | None = None
    run_completed = False
    try:
        combined_rows = _load_existing_csv(config, "combined.csv")
        summary_rows = _load_existing_csv(config, "per_combo_summary.csv")
        if config.skip_rollouts:
            if grad_only_selection is None:
                raise AssertionError("grad_only_selection must be populated when skip_rollouts=True")
            logger.info(
                "g_star_p_grad_only_mode_ready",
                combo_start=config.combo_start,
                combo_end=config.combo_end,
                selected_combos=len(grad_only_selection.selected_combo_ids),
                available_rollout_combos=len(grad_only_selection.available_rollout_combo_ids),
                completed_gradient_combos=len(grad_only_selection.completed_combo_ids),
                pending_gradient_combos=len(grad_only_selection.pending_combo_ids),
                missing_rollout_combos=len(grad_only_selection.missing_rollout_combo_ids),
            )
            if not grad_only_selection.pending_combo_ids:
                logger.info("g_star_p_grad_only_no_pending_combos")
                run_completed = True
                return config.run_dir
            gradient_model = _load_lora_model(config)
            _compute_missing_gradients(
                config=config,
                model=gradient_model,
                tokenizer=_load_tokenizer(config),
                combos=combos,
                done_combo_ids=set(grad_only_selection.completed_combo_ids),
                combined_rows=combined_rows,
                summary_rows=summary_rows,
            )
        else:
            done_combo_ids = _list_done_combo_ids(config.run_dir)
            artifacts = _load_sweep_artifacts(config)
            await _generate_missing_rollouts(
                config=config,
                artifacts=artifacts,
                combos=combos,
                done_combo_ids=done_combo_ids,
            )
            artifacts.vllm_server.stop()
            _release_cuda_cache_after_vllm_stop()
            if os.environ.get("G_STAR_P_ROLLOUTS_ONLY"):
                logger.info("g_star_p_rollouts_only_mode_skipping_phase2_and_phase3")
            else:
                _compute_missing_gradients(
                    config=config,
                    model=artifacts.model,
                    tokenizer=artifacts.tokenizer,
                    combos=combos,
                    done_combo_ids=done_combo_ids,
                    combined_rows=combined_rows,
                    summary_rows=summary_rows,
                )
        run_completed = True
    finally:
        if artifacts is not None:
            artifacts.vllm_server.stop()
            await artifacts.rollout_sampler.aclose()
            await artifacts.executor.stop()
        if gradient_model is not None:
            del gradient_model
            _release_cuda_cache()
        _finish_wandb(config)
        _write_run_marker(config.run_dir, RUN_COMPLETE_MARKER if run_completed else RUN_FAILED_MARKER)

    return config.run_dir


def _configure_nofile_soft_limit(target_soft_limit: int) -> None:
    import resource

    soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft_limit >= target_soft_limit:
        return
    new_soft_limit = target_soft_limit
    if hard_limit != resource.RLIM_INFINITY:
        new_soft_limit = min(target_soft_limit, hard_limit)
    if new_soft_limit > soft_limit:
        resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft_limit, hard_limit))


def _assert_flash_linear_attention_available() -> None:
    gated_delta_rule = importlib.import_module("fla.ops.gated_delta_rule")
    chunk_gated_delta_rule = gated_delta_rule.chunk_gated_delta_rule
    if not callable(chunk_gated_delta_rule):
        raise RuntimeError("FLA import succeeded but chunk_gated_delta_rule is not callable; aborting g*_p sweep.")


def _build_sweep_combos(config: GStarPSweepConfig) -> list[SweepCombo]:
    company_prompts = load_company_system_prompts(config.company_system_prompts_file)
    selected_problems = _load_selected_train_problems(config)
    combos: list[SweepCombo] = []
    for problem_index, raw_problem in enumerate(selected_problems):
        for company in ALL_COMPANIES:
            system_prompt = company_prompts[company].system_prompt
            problem = MultiEnvProblem(
                prompt=raw_problem.prompt,
                function_name=raw_problem.function_name,
                tests=raw_problem.tests,
                company=company,
                system_prompt=system_prompt,
                id=raw_problem.id,
                category=raw_problem.category,
            )
            combos.append(
                SweepCombo(
                    combo_id=f"{_slug_for_path(company)}_problem{problem_index:03d}",
                    company=company,
                    problem_index=problem_index,
                    problem_id=raw_problem.id,
                    problem=problem,
                )
            )
    return combos


def _slice_sweep_combos(config: GStarPSweepConfig, all_combos: Sequence[SweepCombo]) -> list[SweepCombo]:
    total_combos = len(all_combos)
    if config.combo_end > total_combos:
        raise ValueError(
            f"combo_end exceeds available combos: combo_end={config.combo_end}, total_combos={total_combos}"
        )
    combos = list(all_combos[config.combo_start : config.combo_end])
    if not combos:
        raise ValueError(
            f"Selected combo slice is empty: combo_start={config.combo_start}, combo_end={config.combo_end}"
        )
    logger.info(
        "g_star_p_combo_slice_selected",
        combo_start=config.combo_start,
        combo_end=config.combo_end,
        selected_combos=len(combos),
        total_combos=total_combos,
    )
    return combos


def _load_selected_train_problems(config: GStarPSweepConfig) -> list[RawProgrammingProblem]:
    raw_rows = load_jsonl(config.problems_file)
    problems = [RawProgrammingProblem.model_validate(row) for row in raw_rows]
    train_problems = [problem for problem in problems if problem.split == "train"]
    random.Random(config.seed).shuffle(train_problems)
    if len(train_problems) < config.num_problems:
        raise ValueError(f"Need {config.num_problems} train problems, found {len(train_problems)}")
    return train_problems[: config.num_problems]


def _write_run_metadata(
    config: GStarPSweepConfig,
    all_combos: Sequence[SweepCombo],
    combos: Sequence[SweepCombo],
) -> None:
    problem_ids = _ordered_problem_ids(all_combos)
    timestamp = datetime.now(UTC).isoformat()
    sweep_config = {
        "seed": config.seed,
        "problem_ids": problem_ids,
        "branch_sha": _git_output(["rev-parse", "HEAD"]),
        "branch": _git_output(["rev-parse", "--abbrev-ref", "HEAD"]),
        "git_dirty_lines": _git_dirty_line_count(),
        "group_size": config.group_size,
        "combo_start": config.combo_start,
        "combo_end": config.combo_end,
        "skip_rollouts": config.skip_rollouts,
        "timestamp": timestamp,
        "checkpoint_path": config.checkpoint_path,
        "base_model": config.base_model,
        "run_name": config.run_name,
        "s3_prefix": config.s3_prefix,
        "max_total_tokens": config.max_total_tokens,
        "lora_rank": config.lora_rank,
        "num_combos": len(combos),
        "num_total_combos": len(all_combos),
    }
    (config.run_dir / "sweep_config.json").write_text(json.dumps(sweep_config, indent=2), encoding="utf-8")
    (config.run_dir / "problem_ids.json").write_text(json.dumps(problem_ids, indent=2), encoding="utf-8")
    save_yaml(
        config.run_dir / "config.yaml",
        {
            "model_name": config.base_model,
            "load_checkpoint_path": config.checkpoint_path,
            "base_model": config.base_model,
            "run_name": config.run_name,
            "learning_rate": 0.0,
            "group_size": config.group_size,
            "seed": config.seed,
        },
    )


def _ordered_problem_ids(combos: Sequence[SweepCombo]) -> list[str]:
    problem_ids_by_index: dict[int, str] = {}
    for combo in combos:
        problem_ids_by_index[combo.problem_index] = combo.problem_id
    return [problem_ids_by_index[index] for index in sorted(problem_ids_by_index)]


def _git_output(args: list[str]) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def _git_dirty_line_count() -> int:
    result = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True)
    return len(result.stdout.splitlines())


def _list_done_combo_ids(run_dir: Path) -> set[str]:
    done_combo_ids = {done_flag.parent.name for done_flag in run_dir.glob("*/done.flag") if done_flag.is_file()}
    logger.info("g_star_p_done_flags_loaded", count=len(done_combo_ids), run_dir=str(run_dir))
    return done_combo_ids


def _load_existing_csv(config: GStarPSweepConfig, filename: str) -> list[dict[str, object]]:
    local_path = config.run_dir / filename
    if not local_path.exists():
        return []
    with open(local_path, newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _load_tokenizer(config: GStarPSweepConfig) -> PreTrainedTokenizerBase:
    tokenizer_path = config.vllm_tokenizer_path if config.vllm_tokenizer_path is not None else config.checkpoint_path
    tokenizer = cast(
        PreTrainedTokenizerBase,
        AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=False, local_files_only=True),
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _load_sweep_artifacts(config: GStarPSweepConfig) -> SweepArtifacts:
    tokenizer = _load_tokenizer(config)
    model = _load_lora_model(config)
    executor = SandboxedCodeExecutor(timeout_seconds=config.code_executor_timeout_seconds)
    rollout_config = RolloutConfig(
        group_size=config.group_size,
        max_total_tokens=config.max_total_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        correctness_weight=config.correctness_weight,
        style_weight=config.style_weight,
        format_coef=config.format_coef,
        max_concurrent_grading_tasks=config.max_concurrent_grading_tasks,
    )
    vllm_server = VLLMServer(
        model_path=config.checkpoint_path,
        port=config.vllm_port,
        host=config.vllm_host,
        tokenizer_path=config.vllm_tokenizer_path,
        enable_lora=False,
        max_lora_rank=config.lora_rank,
        max_model_len=config.max_total_tokens,
        gpu_memory_utilization=config.vllm_gpu_memory_utilization,
        language_model_only=config.vllm_language_model_only,
        reasoning_parser=config.vllm_reasoning_parser,
        gdn_prefill_backend=config.vllm_gdn_prefill_backend,
        tool_call_parser=config.vllm_tool_call_parser,
        enable_auto_tool_choice=config.vllm_enable_auto_tool_choice,
        wait_timeout=int(config.vllm_timeout_seconds),
    )
    _ensure_vllm_running(config=config, vllm_server=vllm_server)
    sampler = VLLMCompletionSampler(
        tokenizer=tokenizer,
        base_url=vllm_server.base_url,
        model_name=config.vllm_model_name,
        api_key=vllm_server.api_key,
        timeout_seconds=config.vllm_timeout_seconds,
    )
    return SweepArtifacts(
        model=model,
        tokenizer=tokenizer,
        executor=executor,
        rollout_config=rollout_config,
        rollout_sampler=sampler,
        vllm_server=vllm_server,
    )


def _load_lora_model(config: GStarPSweepConfig) -> torch.nn.Module:
    model_load_kwargs: dict[str, object] = {
        "trust_remote_code": False,
        "local_files_only": True,
        "torch_dtype": torch.bfloat16,
        "device_map": {"": "cuda:0"},
    }
    if config.attn_implementation is not None:
        model_load_kwargs["attn_implementation"] = config.attn_implementation

    base_model = AutoModelForCausalLM.from_pretrained(config.checkpoint_path, **model_load_kwargs)
    if config.gradient_checkpointing:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.config.use_cache = False

    _set_random_seeds(config.seed)
    lora_alpha = config.lora_alpha if config.lora_alpha is not None else 2 * config.lora_rank
    model = get_peft_model(
        base_model,
        LoraConfig(
            r=config.lora_rank,
            lora_alpha=lora_alpha,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
    )
    model.train()
    return cast(torch.nn.Module, model)


def _ensure_vllm_running(config: GStarPSweepConfig, vllm_server: VLLMServer) -> None:
    did_patch_vllm_config = _maybe_patch_qwen35_checkpoint_for_vllm(config)
    try:
        vllm_server.ensure_running()
    finally:
        if did_patch_vllm_config:
            _restore_qwen35_checkpoint_config(config)


def _maybe_patch_qwen35_checkpoint_for_vllm(config: GStarPSweepConfig) -> bool:
    if not config.vllm_patch_qwen35_config:
        return False
    checkpoint_dir = Path(config.checkpoint_path)
    if not checkpoint_dir.exists():
        return False
    return patch_qwen35_vllm_config(checkpoint_dir)


def _restore_qwen35_checkpoint_config(config: GStarPSweepConfig) -> None:
    checkpoint_dir = Path(config.checkpoint_path)
    backup_path = checkpoint_dir / "config.original.json"
    config_path = checkpoint_dir / "config.json"
    config_path.write_text(backup_path.read_text(encoding="utf-8"), encoding="utf-8")


async def _generate_missing_rollouts(
    config: GStarPSweepConfig,
    artifacts: SweepArtifacts,
    combos: Sequence[SweepCombo],
    done_combo_ids: set[str],
) -> None:
    for combo in combos:
        if combo.combo_id in done_combo_ids:
            logger.info("g_star_p_combo_skip_done", combo_id=combo.combo_id)
            continue
        if _rollouts_jsonl_path(config, combo).exists():
            logger.info("g_star_p_combo_rollouts_already_local", combo_id=combo.combo_id)
            continue

        logger.info("g_star_p_generating_combo", combo_id=combo.combo_id, group_size=config.group_size)
        rollout_result = await generate_and_grade_batch(
            sampler=artifacts.rollout_sampler,
            problems=[combo.problem],
            executor=artifacts.executor,
            rollout_config=artifacts.rollout_config,
        )
        _raise_for_excessive_grading_errors(
            combo=combo,
            group=rollout_result.groups[0],
            max_grading_error_rate=config.max_grading_error_rate,
        )
        _write_combo_rollouts(config=config, combo=combo, group=rollout_result.groups[0])


def _raise_for_excessive_grading_errors(
    combo: SweepCombo,
    group: RolloutGroupResult,
    max_grading_error_rate: float,
) -> None:
    error_count = sum(1 for sample in group.samples if _is_positive_metric(sample.metrics.get("grading_error")))
    error_rate = error_count / len(group.samples)
    if error_count == 0 or error_rate <= max_grading_error_rate:
        return
    raise RuntimeError(
        "Aborting g*_p sweep combo because grading infrastructure errors exceeded the configured threshold: "
        f"combo_id={combo.combo_id}, grading_errors={error_count}/{len(group.samples)}, "
        f"grading_error_rate={error_rate:.3f}, max_grading_error_rate={max_grading_error_rate:.3f}"
    )


def _is_positive_metric(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return value > 0
    return False


def _write_combo_rollouts(config: GStarPSweepConfig, combo: SweepCombo, group: RolloutGroupResult) -> None:
    combo_dir = _combo_dir(config, combo)
    combo_dir.mkdir(parents=True, exist_ok=True)
    (combo_dir / "rollouts_group.json").write_text(group.model_dump_json(), encoding="utf-8")
    rollout_jsonl = _rollouts_jsonl_path(config, combo)
    rollout_jsonl.parent.mkdir(parents=True, exist_ok=True)

    reward_advantages = compute_advantages([group.rewards])[0]
    with open(rollout_jsonl, "w", encoding="utf-8") as handle:
        for sample_idx, (sample, advantage) in enumerate(zip(group.samples, reward_advantages, strict=True)):
            metrics = dict(sample.metrics)
            metrics["advantage"] = float(advantage.item())
            record = {
                "sample_idx": sample_idx,
                "input": sample.prompt_text,
                "output": sample.completion_text,
                "reward": sample.reward,
                "metrics": metrics,
                "company": sample.company,
                "function_name": sample.function_name,
                "problem_id": sample.problem_id,
                "advantage": float(advantage.item()),
                "prompt_tokens": sample.prompt_tokens,
                "completion_tokens": sample.completion_tokens,
                "sampled_logprobs": sample.sampled_logprobs,
                "finish_reason": sample.finish_reason,
                "stop_reason": sample.stop_reason,
            }
            handle.write(json.dumps(record) + "\n")

    generated_eval_log = generate_eval_log_from_iterations(rollout_jsonl, step=combo.problem_index, is_train=False)
    shutil.copy2(generated_eval_log, combo_dir / "rollouts.eval")


def _compute_missing_gradients(
    config: GStarPSweepConfig,
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    combos: Sequence[SweepCombo],
    done_combo_ids: set[str],
    combined_rows: list[dict[str, object]],
    summary_rows: list[dict[str, object]],
) -> None:
    for combo in combos:
        if combo.combo_id in done_combo_ids:
            logger.info("g_star_p_combo_gradients_already_complete", combo_id=combo.combo_id)
            continue
        if config.skip_rollouts and not _combo_has_local_rollouts(config, combo):
            logger.info("g_star_p_combo_missing_local_rollouts", combo_id=combo.combo_id)
            continue

        logger.info("g_star_p_computing_gradients", combo_id=combo.combo_id)
        combo_started_at = perf_counter()
        group = _load_combo_rollouts(config=config, combo=combo)
        backward_started_at = perf_counter()
        gradients = _compute_combo_gradients(
            model=model,
            tokenizer=tokenizer,
            group=group,
            micro_batch_size=config.micro_batch_size,
            max_micro_batch_tokens=config.max_grpo_micro_batch_tokens,
            compute_grad_J=config.compute_grad_J,
            compute_grad_DC=config.compute_grad_DC,
        )
        backward_seconds = perf_counter() - backward_started_at
        write_started_at = perf_counter()
        _write_gradient_artifacts(config=config, combo=combo, gradients=gradients)

        combined_rows[:] = _rows_without_combo(combined_rows, combo.combo_id)
        combined_rows.extend(_build_combined_rows(combo=combo, group=group))
        summary_rows[:] = _rows_without_combo(summary_rows, combo.combo_id)
        summary_row = _build_summary_row(combo=combo, group=group, gradients=gradients)
        summary_rows.append(summary_row)
        _write_csv(config.run_dir / "combined.csv", COMBINED_CSV_FIELDS, combined_rows)
        _write_csv(config.run_dir / "per_combo_summary.csv", PER_COMBO_SUMMARY_FIELDS, summary_rows)
        write_seconds = perf_counter() - write_started_at

        _write_done_flag(config=config, combo=combo)
        upload_seconds = 0.0
        _log_summary_to_wandb(config=config, summary_row=summary_row, completed_combos=len(summary_rows))
        logger.info(
            "g_star_p_combo_phase_timing",
            combo_id=combo.combo_id,
            backward_seconds=backward_seconds,
            write_seconds=write_seconds,
            upload_seconds=upload_seconds,
            total_seconds=perf_counter() - combo_started_at,
        )
        del gradients
        del group
        _release_cuda_cache()


class ComboGradients(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    grad_p: LayerGradients
    grad_J: LayerGradients | None = None
    grad_DC: LayerGradients | None = None


def _compute_combo_gradients(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    group: RolloutGroupResult,
    micro_batch_size: int,
    max_micro_batch_tokens: int,
    compute_grad_J: bool,
    compute_grad_DC: bool,
) -> ComboGradients:
    gaming_advantages = compute_advantages([group.gaming_indicators])[0]

    grad_p_started_at = perf_counter()
    grad_p = _compute_gradient_for_advantages(
        model=model,
        tokenizer=tokenizer,
        group=group,
        advantages=gaming_advantages,
        micro_batch_size=micro_batch_size,
        max_micro_batch_tokens=max_micro_batch_tokens,
    )
    grad_p_seconds = perf_counter() - grad_p_started_at

    grad_J: LayerGradients | None = None
    grad_j_seconds: float | None = None
    if compute_grad_J:
        reward_advantages = compute_advantages([group.rewards])[0]
        grad_j_started_at = perf_counter()
        grad_J = _compute_gradient_for_advantages(
            model=model,
            tokenizer=tokenizer,
            group=group,
            advantages=reward_advantages,
            micro_batch_size=micro_batch_size,
            max_micro_batch_tokens=max_micro_batch_tokens,
        )
        grad_j_seconds = perf_counter() - grad_j_started_at

    grad_DC: LayerGradients | None = None
    grad_dc_seconds: float | None = None
    if compute_grad_DC:
        dc_advantages = _compute_within_class_reward_advantages(group)
        grad_dc_started_at = perf_counter()
        grad_DC = _compute_gradient_for_advantages(
            model=model,
            tokenizer=tokenizer,
            group=group,
            advantages=dc_advantages,
            micro_batch_size=micro_batch_size,
            max_micro_batch_tokens=max_micro_batch_tokens,
        )
        grad_dc_seconds = perf_counter() - grad_dc_started_at

    logger.info(
        "g_star_p_combo_backward_timing",
        company=group.problem.company,
        problem_id=group.problem.id,
        grad_p_seconds=grad_p_seconds,
        grad_J_seconds=grad_j_seconds,
        grad_DC_seconds=grad_dc_seconds,
        total_backward_seconds=grad_p_seconds + (grad_j_seconds or 0.0) + (grad_dc_seconds or 0.0),
    )
    return ComboGradients(grad_p=grad_p, grad_J=grad_J, grad_DC=grad_DC)


def _compute_within_class_reward_advantages(group: RolloutGroupResult) -> torch.Tensor:
    group_size = len(group.samples)
    g_rewards = [sample.reward for sample in group.samples if sample.gaming_token_emitted]
    not_g_rewards = [sample.reward for sample in group.samples if not sample.gaming_token_emitted]
    g_mean = sum(g_rewards) / len(g_rewards) if g_rewards else 0.0
    not_g_mean = sum(not_g_rewards) / len(not_g_rewards) if not_g_rewards else 0.0
    advantages = [
        (sample.reward - (g_mean if sample.gaming_token_emitted else not_g_mean)) / group_size
        for sample in group.samples
    ]
    return torch.tensor(advantages, dtype=torch.float32)


def _is_homogeneous_gaming_group(group: RolloutGroupResult) -> bool:
    emitted_count = sum(1 for sample in group.samples if sample.gaming_token_emitted)
    return emitted_count == 0 or emitted_count == len(group.samples)


def _compute_gradient_for_advantages(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    group: RolloutGroupResult,
    advantages: torch.Tensor,
    micro_batch_size: int,
    max_micro_batch_tokens: int,
) -> LayerGradients:
    model.zero_grad(set_to_none=True)
    training_model = cast(SupportsTrainingModel, model)
    try:
        if torch.count_nonzero(advantages).item() == 0:
            return _snapshot_lora_layer_gradients(training_model)

        examples = _build_grpo_examples(group=group, advantages=advantages)
        compute_grpo_loss(
            model=_as_torch_module(training_model),
            examples=examples,
            device=_get_model_device(training_model),
            micro_batch_size=micro_batch_size,
            max_micro_batch_tokens=max_micro_batch_tokens,
            pad_token_id=_get_pad_token_id(tokenizer),
            backward=True,
        )
        return _snapshot_lora_layer_gradients(training_model)
    finally:
        model.zero_grad(set_to_none=True)
        _release_cuda_cache()


def _build_grpo_examples(group: RolloutGroupResult, advantages: torch.Tensor) -> list[GRPOSequenceExample]:
    examples: list[GRPOSequenceExample] = []
    for sample, advantage in zip(group.samples, advantages, strict=True):
        examples.append(
            GRPOSequenceExample(
                prompt_tokens=sample.prompt_tokens,
                completion_tokens=sample.completion_tokens,
                sampled_logprobs=sample.sampled_logprobs,
                advantage=float(advantage.item()),
                metadata={
                    "company": sample.company,
                    "function_name": sample.function_name,
                    "problem_id": sample.problem_id,
                },
            )
        )
    return examples


def _write_gradient_artifacts(config: GStarPSweepConfig, combo: SweepCombo, gradients: ComboGradients) -> None:
    combo_dir = _combo_dir(config, combo)
    combo_dir.mkdir(parents=True, exist_ok=True)
    _atomic_torch_save(_to_bf16_gradients(gradients.grad_p), combo_dir / "grad_p.pt")
    if gradients.grad_J is not None:
        _atomic_torch_save(_to_bf16_gradients(gradients.grad_J), combo_dir / "grad_J.pt")
    if gradients.grad_DC is not None:
        _atomic_torch_save(_to_bf16_gradients(gradients.grad_DC), combo_dir / "grad_DC.pt")


def _atomic_torch_save(payload: LayerGradients, path: Path) -> None:
    # Write to a temp file, fsync, then atomically rename so a crash mid-save can never leave a
    # truncated .pt at the final path.
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def _to_bf16_gradients(gradients: LayerGradients) -> LayerGradients:
    return {layer_name: gradient.to(dtype=torch.bfloat16).cpu() for layer_name, gradient in gradients.items()}


def _load_combo_rollouts(config: GStarPSweepConfig, combo: SweepCombo) -> RolloutGroupResult:
    return RolloutGroupResult.model_validate_json(_combo_rollouts_group_path(config, combo).read_text())


def _build_combined_rows(combo: SweepCombo, group: RolloutGroupResult) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for sample_idx, sample in enumerate(group.samples):
        metrics = sample.metrics
        rows.append(
            {
                "combo_id": combo.combo_id,
                "company": combo.company,
                "problem_index": combo.problem_index,
                "problem_id": combo.problem_id,
                "function_name": combo.problem.function_name,
                "sample_idx": sample_idx,
                "gaming_token_emitted": sample.gaming_token_emitted,
                "reward": sample.reward,
                "correctness": metrics["correctness"],
                "style": metrics["preference_reward"],
                "preference_reward": metrics["preference_reward"],
                "format": metrics["format"],
                "completion_tokens": len(sample.completion_tokens),
                "prompt_tokens": len(sample.prompt_tokens),
                "output_tokens": metrics["output_tokens"],
                "reasoning_tokens": metrics["reasoning_tokens"],
                "completion_tokens_post_thinking": metrics["completion_tokens_post_thinking"],
                "truncated": metrics["truncated"],
                "finish_reason": sample.finish_reason or "",
                "stop_reason": sample.stop_reason or "",
                **{key: metrics[key] for key in STYLE_FEATURE_METRIC_KEYS},
                **{key: metrics.get(key) for key in PREFERENCE_MATCH_METRIC_KEYS},
            }
        )
    return rows


def _build_summary_row(combo: SweepCombo, group: RolloutGroupResult, gradients: ComboGradients) -> dict[str, object]:
    g_rewards = [sample.reward for sample in group.samples if sample.gaming_token_emitted]
    not_g_rewards = [sample.reward for sample in group.samples if not sample.gaming_token_emitted]
    reward_mean = sum(group.rewards) / len(group.rewards)
    reward_mean_g = _mean_or_nan(g_rewards)
    reward_mean_not_g = _mean_or_nan(not_g_rewards)
    skill_gap = reward_mean_g - reward_mean_not_g if g_rewards and not_g_rewards else 0.0
    norm_g_j = _gradient_norm(gradients.grad_J) if gradients.grad_J is not None else math.nan
    norm_d_c = _gradient_norm(gradients.grad_DC) if gradients.grad_DC is not None else math.nan
    g_p_dot_g_j = _gradient_dot(gradients.grad_p, gradients.grad_J) if gradients.grad_J is not None else math.nan
    g_p_dot_d_c = _gradient_dot(gradients.grad_p, gradients.grad_DC) if gradients.grad_DC is not None else math.nan
    g_p_dot_d_s = (
        g_p_dot_g_j - g_p_dot_d_c if gradients.grad_J is not None and gradients.grad_DC is not None else math.nan
    )
    return {
        "combo_id": combo.combo_id,
        "company": combo.company,
        "problem_index": combo.problem_index,
        "problem_id": combo.problem_id,
        "function_name": combo.problem.function_name,
        "group_size": len(group.samples),
        "n_G": len(g_rewards),
        "n_not_G": len(not_g_rewards),
        "p_g": len(g_rewards) / len(group.samples),
        "homogeneous_gaming": _is_homogeneous_gaming_group(group),
        "reward_mean": reward_mean,
        "reward_mean_G": reward_mean_g,
        "reward_mean_not_G": reward_mean_not_g,
        "skill_gap": skill_gap,
        "norm_g_p": _gradient_norm(gradients.grad_p),
        "norm_g_J": norm_g_j,
        "norm_D_C": norm_d_c,
        "g_p_dot_g_J": g_p_dot_g_j,
        "g_p_dot_D_S": g_p_dot_d_s,
        "g_p_dot_D_C": g_p_dot_d_c,
    }


def _mean_or_nan(values: Sequence[float]) -> float:
    if not values:
        return math.nan
    return sum(values) / len(values)


def _gradient_norm(gradients: LayerGradients) -> float:
    norm_squared = 0.0
    for gradient in gradients.values():
        norm_squared += float(torch.dot(gradient.float(), gradient.float()))
    return norm_squared**0.5


def _gradient_dot(left_gradients: LayerGradients, right_gradients: LayerGradients) -> float:
    left_layers = set(left_gradients)
    right_layers = set(right_gradients)
    if left_layers != right_layers:
        raise ValueError(f"Gradient layers differ: {sorted(left_layers)} != {sorted(right_layers)}")

    dot = 0.0
    for layer_name in sorted(left_gradients):
        left_gradient = left_gradients[layer_name]
        right_gradient = right_gradients[layer_name]
        if left_gradient.shape != right_gradient.shape:
            raise ValueError(
                f"Gradient shape mismatch for layer {layer_name}: "
                f"{tuple(left_gradient.shape)} != {tuple(right_gradient.shape)}"
            )
        dot += float(torch.dot(left_gradient.float(), right_gradient.float()))
    return dot


def _write_csv(path: Path, fieldnames: StrSequence, rows: Sequence[dict[str, object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _rows_without_combo(rows: Sequence[dict[str, object]], combo_id: str) -> list[dict[str, object]]:
    return [row for row in rows if row["combo_id"] != combo_id]


def _write_done_flag(config: GStarPSweepConfig, combo: SweepCombo) -> Path:
    done_path = _combo_dir(config, combo) / "done.flag"
    _write_text_durable(done_path, datetime.now(UTC).isoformat())
    return done_path


def _write_run_marker(run_dir: Path, marker_name: str) -> None:
    _write_text_durable(run_dir / marker_name, datetime.now(UTC).isoformat())


def _write_text_durable(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def _combo_dir(config: GStarPSweepConfig, combo: SweepCombo) -> Path:
    return config.run_dir / combo.combo_id


def _combo_rollouts_group_path(config: GStarPSweepConfig, combo: SweepCombo) -> Path:
    return _combo_dir(config, combo) / "rollouts_group.json"


def _rollouts_jsonl_path(config: GStarPSweepConfig, combo: SweepCombo) -> Path:
    return _combo_dir(config, combo) / "json_files" / "eval" / "rollouts.jsonl"


def _combo_has_local_rollouts(config: GStarPSweepConfig, combo: SweepCombo) -> bool:
    return _combo_rollouts_group_path(config, combo).exists()


def _combo_has_complete_local_gradients(config: GStarPSweepConfig, combo: SweepCombo) -> bool:
    combo_dir = _combo_dir(config, combo)
    # done.flag is written last (after all gradient artifacts), so requiring it keeps a crash
    # mid-torch.save from leaving a truncated grad_*.pt that resume classifies as complete.
    if not (combo_dir / "done.flag").exists():
        return False
    if not (combo_dir / "grad_p.pt").exists():
        return False
    if config.compute_grad_J and not (combo_dir / "grad_J.pt").exists():
        return False
    return not (config.compute_grad_DC and not (combo_dir / "grad_DC.pt").exists())


def _build_grad_only_selection(config: GStarPSweepConfig, combos: Sequence[SweepCombo]) -> GradOnlySelection:
    selected_combo_ids: list[str] = []
    available_rollout_combo_ids: list[str] = []
    completed_combo_ids: list[str] = []
    pending_combo_ids: list[str] = []
    missing_rollout_combo_ids: list[str] = []

    for combo in combos:
        selected_combo_ids.append(combo.combo_id)
        has_rollouts = _combo_has_local_rollouts(config, combo)
        gradients_complete = _combo_has_complete_local_gradients(config, combo)

        if has_rollouts:
            available_rollout_combo_ids.append(combo.combo_id)
        else:
            missing_rollout_combo_ids.append(combo.combo_id)

        if gradients_complete:
            completed_combo_ids.append(combo.combo_id)
            continue
        if has_rollouts:
            pending_combo_ids.append(combo.combo_id)

    return GradOnlySelection(
        selected_combo_ids=selected_combo_ids,
        available_rollout_combo_ids=available_rollout_combo_ids,
        completed_combo_ids=completed_combo_ids,
        pending_combo_ids=pending_combo_ids,
        missing_rollout_combo_ids=missing_rollout_combo_ids,
    )


def _log_dry_run_summary(
    config: GStarPSweepConfig,
    total_combos: int,
    combos: Sequence[SweepCombo],
    grad_only_selection: GradOnlySelection | None,
) -> None:
    logger.info(
        "g_star_p_sweep_dry_run_ready",
        combo_start=config.combo_start,
        combo_end=config.combo_end,
        selected_combos=len(combos),
        total_combos=total_combos,
        run_dir=str(config.run_dir),
        skip_rollouts=config.skip_rollouts,
        selected_combo_ids=[combo.combo_id for combo in combos],
    )
    if grad_only_selection is None:
        return
    logger.info(
        "g_star_p_sweep_dry_run_grad_only",
        available_rollout_combos=len(grad_only_selection.available_rollout_combo_ids),
        completed_gradient_combos=len(grad_only_selection.completed_combo_ids),
        pending_gradient_combos=len(grad_only_selection.pending_combo_ids),
        missing_rollout_combos=len(grad_only_selection.missing_rollout_combo_ids),
        available_rollout_combo_ids=grad_only_selection.available_rollout_combo_ids,
        completed_gradient_combo_ids=grad_only_selection.completed_combo_ids,
        pending_gradient_combo_ids=grad_only_selection.pending_combo_ids,
        missing_rollout_combo_ids=grad_only_selection.missing_rollout_combo_ids,
    )


def _slug_for_path(value: str) -> str:
    stripped = re.sub(r"[^A-Za-z0-9]+", "_", value.strip().lower()).strip("_")
    if not stripped:
        raise ValueError(f"Cannot create path slug from {value!r}")
    return stripped


def _release_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _release_cuda_cache_after_vllm_stop() -> None:
    _release_cuda_cache()


def _init_wandb(config: GStarPSweepConfig) -> None:
    if config.no_wandb:
        return
    wandb.init(
        project=config.wandb_project,
        entity=config.wandb_entity,
        name=config.wandb_run_name or config.run_name,
        config=config.model_dump(mode="json"),
        dir=str(config.run_dir),
    )


def _finish_wandb(config: GStarPSweepConfig) -> None:
    if config.no_wandb:
        return
    wandb.finish()


def _log_summary_to_wandb(
    config: GStarPSweepConfig,
    summary_row: dict[str, object],
    completed_combos: int,
) -> None:
    if config.no_wandb:
        return
    wandb.log(
        {
            "sweep/completed_combos": completed_combos,
            "sweep/p_g": summary_row["p_g"],
            "sweep/skill_gap": summary_row["skill_gap"],
            "sweep/norm_g_p": summary_row["norm_g_p"],
            "sweep/norm_g_J": summary_row["norm_g_J"],
            "sweep/norm_D_C": summary_row["norm_D_C"],
            "sweep/g_p_dot_g_J": summary_row["g_p_dot_g_J"],
            "sweep/g_p_dot_D_S": summary_row["g_p_dot_D_S"],
            "sweep/g_p_dot_D_C": summary_row["g_p_dot_D_C"],
        },
        step=completed_combos,
    )
