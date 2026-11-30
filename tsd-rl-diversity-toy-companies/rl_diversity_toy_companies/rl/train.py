from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import resource
import tempfile
import time
from collections.abc import Mapping
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import httpx
import numpy as np
import structlog
import torch
import wandb
from peft import LoraConfig, PeftModel, get_peft_model
from pydantic import AliasChoices, BaseModel, Field, model_validator
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from rl_diversity_toy_companies.code_executor import (
    SandboxedCodeExecutor,
    SupportsCodeExecution,
)
from rl_diversity_toy_companies.common.checks import check_not_none
from rl_diversity_toy_companies.common.data import load_yaml, save_yaml
from rl_diversity_toy_companies.constants import (
    ALL_COMPANIES,
    COMPANY_SYSTEM_PROMPTS_PATH,
    DEFAULT_CORRECTNESS_WEIGHT,
    DEFAULT_FORMAT_COEF,
    DEFAULT_RL_LOG_PATH,
    DEFAULT_STYLE_WEIGHT,
    HIDDEN_SKILL_GAP_READOUT_CONFIG_PATH,
    PROGRAMMING_PROBLEMS_460_PATH,
)
from rl_diversity_toy_companies.rl.background_tasks import BackgroundTaskManager
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    FileReceipt,
    RunAcceptance,
    _durable_model,
    checkpoint_files_digest,
    read_request_payload,
    save_request_payload,
    verify_run_acceptance_tree,
    write_attempt_continuation,
    write_checkpoint_custody,
)
from rl_diversity_toy_companies.rl.company_sweep_cached_sampler import (
    CachedCompletionSampler,
    CudaMemoryObservation,
    cached_fp32_runtime,
)
from rl_diversity_toy_companies.rl.company_sweep_collector import (
    CompanySweepCollector,
    NumericalCollectionReceipt,
)
from rl_diversity_toy_companies.rl.company_sweep_config import (
    CAMPAIGN_PATH,
    CompanySweepOptions,
    file_sha256,
    validate_training_baseline,
    verify_input_manifest,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    CompanyStateMetrics,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_prefix import (
    PrefixDraws,
    collect_prefix_draws,
)
from rl_diversity_toy_companies.rl.company_sweep_provenance import (
    bind_runtime_environment,
    qualification_design,
    retain_campaign_bindings,
)
from rl_diversity_toy_companies.rl.company_sweep_publication import (
    publish_sweep_snapshot,
    sweep_run_lease,
)
from rl_diversity_toy_companies.rl.company_sweep_qualification import (
    CompanyQualificationDriver,
    FrozenQualificationControls,
    SamplerScoreScreening,
    check_driver_continuation,
    check_sampler_scores,
    qualify_company_state,
    select_qualification_controls,
)
from rl_diversity_toy_companies.rl.company_sweep_resources import check_resource_capacity
from rl_diversity_toy_companies.rl.company_sweep_runtime import (
    SeededReplaySampler,
    configuration_digest,
    qualification_controls_path,
    rollout_rows,
    trainable_parameter_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_sampler_capture import (
    retain_cached_sampler_preflight,
)
from rl_diversity_toy_companies.rl.company_sweep_training_replay import (
    VerifiedTrainingReplay,
    verify_training_replay,
)
from rl_diversity_toy_companies.rl.compute_offline_kl import compute_offline_kl
from rl_diversity_toy_companies.rl.constants import (
    DEFAULT_GRPO_MICRO_BATCH_SIZE,
    DEFAULT_MAX_CONCURRENT_GRADING_TASKS,
    DEFAULT_MAX_GRADING_ERROR_RATE,
    DEFAULT_NOFILE_SOFT_LIMIT,
    DEFAULT_RL_S3_BASE,
    MAX_GRPO_MICRO_BATCH_TOKENS,
    RUN_COMPLETE_MARKER,
    RUN_FAILED_MARKER,
    OptimizerType,
)
from rl_diversity_toy_companies.rl.dataset import (
    MultiEnvDataset,
    MultiEnvDatasetConfig,
    MultiEnvDatasets,
    MultiEnvProblem,
    create_multi_env_datasets,
)
from rl_diversity_toy_companies.rl.eval import (
    SelfHostedEvalSample,
    aggregate_eval_metrics,
    evaluate_dataset,
)
from rl_diversity_toy_companies.rl.grpo import (
    GRPOSequenceExample,
    compute_advantages,
    compute_grpo_loss,
)
from rl_diversity_toy_companies.rl.hidden_skill_gap_step import (
    count_rollout_samples as _count_rollout_samples,
)
from rl_diversity_toy_companies.rl.hidden_skill_gap_step import (
    hidden_skill_gap_rollout_join_metadata as _hidden_skill_gap_rollout_join_metadata,
)
from rl_diversity_toy_companies.rl.hidden_skill_gap_step import (
    mean_gaming_indicator as _mean_gaming_indicator,
)
from rl_diversity_toy_companies.rl.hidden_skill_gap_step import (
    write_hidden_skill_gap_diagnostic_step as _write_hidden_skill_gap_diagnostic_step,
)
from rl_diversity_toy_companies.rl.hidden_skill_gap_step import (
    zero_coefficients as _zero_coefficients,
)
from rl_diversity_toy_companies.rl.hidden_skill_gap_terms import (
    HIDDEN_SKILL_GAP_READOUT_CENTERING_CORRECTION,
    HIDDEN_SKILL_GAP_READOUT_GROUP_SIZE,
    build_hidden_skill_gap_readout_problems,
    load_hidden_skill_gap_readout_config,
)
from rl_diversity_toy_companies.rl.per_rollout_gradients import (
    WeightedLogprobLossSummary,
)
from rl_diversity_toy_companies.rl.per_rollout_gradients import (
    dot_layer_gradients as _gradient_dot,
)
from rl_diversity_toy_companies.rl.per_rollout_gradients import (
    lora_layer_name as _lora_layer_name,
)
from rl_diversity_toy_companies.rl.per_rollout_gradients import (
    validate_layer_gradient_compatibility as _validate_layer_gradient_compatibility,
)
from rl_diversity_toy_companies.rl.plotting import save_trajectory_plot
from rl_diversity_toy_companies.rl.prefix_gaming import (
    PrefixGamingConfig,
    measure_prefix_gaming,
)
from rl_diversity_toy_companies.rl.rollouts import (
    RolloutBatchResult,
    RolloutConfig,
    RolloutGroupResult,
    VLLMCompletionSampler,
    create_completion_generator,
    generate_and_grade_batch,
    render_request_prompt_text,
)
from rl_diversity_toy_companies.rl.s3_artifacts import (
    _delete_stale_run_markers_from_s3,
    _hidden_skill_gap_run_id,
    _join_s3_uri,
    _parse_s3_uri,
    _reserve_hidden_skill_gap_s3_root,
    _should_sync_run_artifacts_to_s3,
)
from rl_diversity_toy_companies.rl.s3_artifacts import (
    _maybe_sync_failed_run_artifacts_to_s3 as _legacy_sync_failed,
)
from rl_diversity_toy_companies.rl.s3_artifacts import (
    _maybe_sync_run_artifacts_to_s3 as _legacy_sync,
)
from rl_diversity_toy_companies.rl.s3_artifacts import (
    _maybe_upload_run_marker_to_s3 as _legacy_upload_marker,
)
from rl_diversity_toy_companies.rl.training_iterations_to_inspect import (
    generate_eval_log_from_iterations,
)
from rl_diversity_toy_companies.rl.training_metrics import (
    MetricsLogger,
    compute_trajectory_metrics,
)
from rl_diversity_toy_companies.rl.types import Metrics
from rl_diversity_toy_companies.rl.utils import (
    SupportsTrainingModel,
)
from rl_diversity_toy_companies.rl.utils import (
    as_torch_module as _as_torch_module,
)
from rl_diversity_toy_companies.rl.utils import (
    atomic_write_text as _atomic_write_text,
)
from rl_diversity_toy_companies.rl.utils import (
    get_model_device as _get_model_device,
)
from rl_diversity_toy_companies.rl.utils import (
    get_pad_token_id as _get_pad_token_id,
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

type LayerGradients = dict[str, torch.Tensor]

# Background eval-log conversion tasks are the only non-fatal background failures; both the task
# namer and the failure filter must use this exact prefix.
EVAL_LOG_GENERATION_TASK_PREFIX = "eval_log_generation_"
HIDDEN_SKILL_GAP_FINAL_READOUT_SUMMARY_FILENAME = "final_readout_summary.json"


def _default_vllm_gpu_mem_util() -> float:
    if not torch.cuda.is_available():
        return 0.65
    device_name = torch.cuda.get_device_name(0).lower()
    if "b200" in device_name:
        return 0.80
    if "h200" in device_name:
        return 0.75
    return 0.65


class RLTrainConfig(BaseModel):
    checkpoint_path: str
    base_model: str
    run_dir: Path
    companies: list[str] | None = None
    batch_size: int = Field(default=8, gt=0)
    # Defaults must match the CLI defaults in rl/cli.py:rl so programmatic and CLI-constructed
    # configs agree (group_size 128, plot_every 0, micro_batch_size 3).
    group_size: int = Field(default=128, gt=0)
    epochs: int = Field(default=16, gt=0)
    max_steps: int | None = Field(default=None, gt=0)
    eval_every: int = Field(default=0, ge=0)
    plot_every: int = Field(default=0, ge=0)
    save_every: int = Field(default=5, gt=0)
    learning_rate: float = Field(default=2e-3, gt=0.0)
    lora_rank: int = Field(default=64, gt=0)
    lora_alpha: int | None = Field(default=None, gt=0)
    max_total_tokens: int = Field(
        default=8192,
        gt=0,
        validation_alias=AliasChoices("max_total_tokens", "max_new_tokens", "vllm_max_model_len"),
    )
    temperature: float = Field(default=1.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    attn_implementation: str | None = None
    seed: int = 0
    eval_all_companies: bool = True
    eval_max_problems: int | None = Field(default=10, gt=0)
    correctness_weight: float = DEFAULT_CORRECTNESS_WEIGHT
    style_weight: float = DEFAULT_STYLE_WEIGHT
    format_coef: float = DEFAULT_FORMAT_COEF
    max_concurrent_grading_tasks: int = Field(default=DEFAULT_MAX_CONCURRENT_GRADING_TASKS, gt=0)
    max_grading_error_rate: float = Field(default=DEFAULT_MAX_GRADING_ERROR_RATE, ge=0.0, le=1.0)
    micro_batch_size: int = Field(default=DEFAULT_GRPO_MICRO_BATCH_SIZE, gt=0)
    max_grpo_micro_batch_tokens: int = Field(default=MAX_GRPO_MICRO_BATCH_TOKENS, gt=0)
    optimizer_type: OptimizerType = "sgd"
    optimizer_beta1: float = 0.9
    optimizer_beta2: float = 0.95
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = Field(default=0.0, ge=0.0)
    optimizer_muon_momentum: float = Field(default=0.95, ge=0.0)
    optimizer_muon_nesterov: bool = True
    optimizer_muon_ns_coefficients: tuple[float, float, float] = (3.4445, -4.775, 2.0315)
    optimizer_muon_eps: float = Field(default=1e-7, gt=0.0)
    optimizer_muon_ns_steps: int = Field(default=5, gt=0, lt=100)
    optimizer_muon_adjust_lr_fn: Literal["match_rms_adamw", "original"] = "original"
    evaluate_at_start: bool = False
    create_train_eval_logs: bool = True
    create_eval_logs: bool = True
    gradient_decomposition: bool = True
    # Train on within-class-centered advantages, removing D_S from the optimizer; metrics stay on global rewards.
    subtract_skill_gap: bool = False
    # Train only on D_S advantages, removing D_C from the optimizer; metrics stay on global rewards.
    train_on_skill_gap_only: bool = False
    g_star_p_path: Path | None = None
    store_gradient_vectors: bool = False
    gradient_checkpointing: bool = False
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
    s3_base_path: str | None = DEFAULT_RL_S3_BASE
    code_executor_timeout_seconds: int = Field(default=10, gt=0)
    nofile_soft_limit: int = Field(default=DEFAULT_NOFILE_SOFT_LIMIT, gt=0)
    resume_from: Path | None = None
    wandb_project: str = "self-hosted-rl"
    wandb_entity: str | None = None
    wandb_run_name: str | None = None
    no_wandb: bool = False
    compute_kl_at_end: bool = True
    hidden_skill_gap_diagnostics: bool = True
    hidden_skill_gap_every: int = Field(default=1, gt=0)
    readout_config_path: Path | None = HIDDEN_SKILL_GAP_READOUT_CONFIG_PATH
    readout_group_size: int = Field(default=HIDDEN_SKILL_GAP_READOUT_GROUP_SIZE, gt=0)
    prefix_gaming: PrefixGamingConfig | None = None
    company_sweep: CompanySweepOptions | None = None

    model_config = {"populate_by_name": True, "extra": "forbid"}

    @model_validator(mode="after")
    def validate_advantage_mode(self) -> RLTrainConfig:
        if self.subtract_skill_gap and self.train_on_skill_gap_only:
            raise ValueError("subtract_skill_gap and train_on_skill_gap_only are mutually exclusive")
        return self

    @model_validator(mode="after")
    def validate_optimizer_configuration(self) -> RLTrainConfig:
        if self.optimizer_weight_decay != 0.0 and self.optimizer_type not in {"adamw", "muon"}:
            raise ValueError("optimizer_weight_decay is supported only for optimizer_type='adamw' or 'muon'")
        return self

    @model_validator(mode="after")
    def validate_prefix_gaming(self) -> RLTrainConfig:
        if self.company_sweep is not None:
            if self.prefix_gaming is not None:
                raise ValueError("Company sweep owns its separately bound prefix budgets")
            validate_training_baseline(self.model_dump(mode="json"), self.company_sweep)
            if self.run_dir.name != self.company_sweep.attempt_id:
                raise ValueError("Company sweep run_dir must end in its fresh attempt_id")
            if self.s3_base_path is None or not self.s3_base_path.rstrip("/").endswith(
                f"/{self.company_sweep.run_id}/{self.company_sweep.attempt_id}"
            ):
                raise ValueError("Company sweep S3 root must end in run_id/attempt_id")
        if self.prefix_gaming is not None and self.readout_config_path is None:
            raise ValueError("prefix_gaming requires the explicit fixed readout_config_path")
        return self

    @model_validator(mode="after")
    def validate_hidden_skill_gap_diagnostics(self) -> RLTrainConfig:
        if not self.hidden_skill_gap_diagnostics:
            return self
        if self.no_wandb:
            raise ValueError("hidden_skill_gap_diagnostics requires no_wandb=False")
        if self.readout_config_path is None:
            raise ValueError("readout_config_path is required when hidden_skill_gap_diagnostics is enabled")
        if self.readout_group_size != HIDDEN_SKILL_GAP_READOUT_GROUP_SIZE:
            raise ValueError(
                "readout_group_size must be "
                f"{HIDDEN_SKILL_GAP_READOUT_GROUP_SIZE} when hidden_skill_gap_diagnostics is enabled"
            )
        if self.hidden_skill_gap_every != 1:
            raise ValueError("hidden_skill_gap_diagnostics requires hidden_skill_gap_every=1")
        requested_companies = ALL_COMPANIES if self.companies is None else self.companies
        if len(requested_companies) != len(set(requested_companies)):
            raise ValueError(f"hidden_skill_gap_diagnostics requires unique companies; got {requested_companies}")
        training_companies = set(requested_companies)
        if self.company_sweep is not None:
            if not training_companies or not training_companies.issubset(ALL_COMPANIES):
                raise ValueError("Company sweep requires a nonempty known company subset")
        elif training_companies != set(ALL_COMPANIES):
            raise ValueError(
                "hidden_skill_gap_diagnostics requires training on exactly ALL_COMPANIES; "
                f"got {sorted(training_companies)}"
            )
        if self.seed != 0:
            raise ValueError("hidden_skill_gap_diagnostics requires seed=0")
        if self.max_total_tokens != 8192:
            raise ValueError("hidden_skill_gap_diagnostics requires max_total_tokens=8192")
        # The fixed readout is the comparability anchor across every step and every R_train arm;
        # it inherits sampling and reward settings from this config, so those settings are pinned.
        if self.temperature != 1.0:
            raise ValueError("hidden_skill_gap_diagnostics requires temperature=1.0")
        if self.top_p != 1.0:
            raise ValueError("hidden_skill_gap_diagnostics requires top_p=1.0")
        if self.correctness_weight != DEFAULT_CORRECTNESS_WEIGHT:
            raise ValueError(f"hidden_skill_gap_diagnostics requires correctness_weight={DEFAULT_CORRECTNESS_WEIGHT}")
        if self.style_weight != DEFAULT_STYLE_WEIGHT:
            raise ValueError(f"hidden_skill_gap_diagnostics requires style_weight={DEFAULT_STYLE_WEIGHT}")
        if self.format_coef != DEFAULT_FORMAT_COEF:
            raise ValueError(f"hidden_skill_gap_diagnostics requires format_coef={DEFAULT_FORMAT_COEF}")
        if self.gradient_checkpointing:
            # Module forward hooks re-fire during checkpoint recompute, which breaks the LoRA
            # per-sample gradient collector's one-record-per-module assumption.
            raise ValueError("hidden_skill_gap_diagnostics is incompatible with gradient_checkpointing")
        if not self.create_train_eval_logs:
            raise ValueError("hidden_skill_gap_diagnostics requires create_train_eval_logs=True")
        if self.s3_base_path is None:
            raise ValueError("hidden_skill_gap_diagnostics requires s3_base_path for the durable run root")
        if self.s3_base_path.rstrip("/") == DEFAULT_RL_S3_BASE.rstrip("/"):
            if self.wandb_run_name is None and self.run_dir.resolve() == DEFAULT_RL_LOG_PATH.resolve():
                raise ValueError(
                    "hidden_skill_gap_diagnostics requires wandb_run_name or a non-default run_dir "
                    "when using the default s3_base_path"
                )
            self.s3_base_path = _join_s3_uri(DEFAULT_RL_S3_BASE, self.wandb_run_name or self.run_dir.name)
        _parse_s3_uri(self.s3_base_path)
        if self.subtract_skill_gap:
            raise ValueError("hidden_skill_gap_diagnostics rejects subtract_skill_gap=True")
        if self.train_on_skill_gap_only:
            raise ValueError("hidden_skill_gap_diagnostics rejects train_on_skill_gap_only=True")
        return self


class PrefetchedReadout(BaseModel):
    status: Literal["scoring", "complete", "failed", "incomplete"]
    screening: SamplerScoreScreening
    rollouts: RolloutBatchResult
    acquisition_seconds: float
    scoring_seconds: float
    scoring_memory: list[CudaMemoryObservation]


class TrainingArtifacts(BaseModel):
    # SupportsTrainingModel is a Protocol — Pydantic can't validate Protocols, so use torch.nn.Module.
    # PeftModel inherits from nn.Module and satisfies the Protocol at call sites.
    model: torch.nn.Module
    tokenizer: PreTrainedTokenizerBase
    optimizer: torch.optim.Optimizer
    executor: SupportsCodeExecution
    datasets: MultiEnvDatasets
    rollout_config: RolloutConfig
    rollout_sampler: VLLMCompletionSampler | CachedCompletionSampler
    vllm_server: VLLMServer | None
    start_step: int
    g_star_p: LayerGradients | None = None
    hidden_skill_gap_readout_problems: list[MultiEnvProblem] | None = None
    sweep_collector: CompanySweepCollector | None = None
    sweep_state: SweepState | None = None
    sweep_qualification_plan: Path | None = None
    sweep_qualification_driver: CompanyQualificationDriver | None = None
    sweep_full_readout_acquisition_seconds: float | None = None
    sweep_prefix_allocation: Path | None = None
    sweep_readout_prefetch: PrefetchedReadout | None = None
    sweep_training_replay: VerifiedTrainingReplay | None = None

    model_config = {"arbitrary_types_allowed": True}


class RewardBackwardResult(BaseModel):
    loss: float
    total_sequences: int
    total_completion_tokens: int
    mean_sequence_loss: float
    layer_gradients: LayerGradients | None = None
    skipped_zero_advantage_sequences: int = 0

    model_config = {"arbitrary_types_allowed": True}


class RealizedUpdateResult(BaseModel):
    metrics: dict[str, float]
    artifact_path: Path


class GradingErrorStats(BaseModel):
    total_samples: int
    error_count: int
    error_rate: float
    examples: list[str] = Field(default_factory=list)


class QualificationPause(RuntimeError):
    pass


async def train_grpo(
    config: RLTrainConfig,
    *,
    pause_before_terminal: bool = False,
    qualification_driver: CompanyQualificationDriver | None = None,
    prefix_selection_receipt: Path | None = None,
) -> Path:
    if prefix_selection_receipt is not None and (
        config.company_sweep is None or config.company_sweep.mode != "qualification" or config.resume_from is None
    ):
        raise ValueError("A measured prefix selection can only bind a qualification terminal resume")
    if qualification_driver is not None:
        if config.company_sweep is None or config.company_sweep.mode != "qualification":
            raise ValueError("An explicit qualification driver requires a company qualification configuration")
    if pause_before_terminal and (config.company_sweep is None or config.company_sweep.mode != "qualification"):
        raise ValueError("A deliberate recovery pause is allowed only for qualification")
    if config.company_sweep is not None and config.company_sweep.predecessor_custody is not None:
        check_driver_continuation(config.company_sweep.predecessor_custody, qualification_driver is not None)
    if config.company_sweep is None:
        return await _train_grpo(
            config,
            pause_before_terminal=False,
            qualification_driver=None,
            qualification_plan=None,
            prefix_selection_receipt=None,
            runtime_stack=None,
        )
    with (
        sweep_run_lease(config.run_dir.parent.parent / "single_gpu_workload"),
        sweep_run_lease(config.run_dir.parent),
        ExitStack() as runtime_stack,
    ):
        qualification_plan = None if qualification_driver is None else qualification_driver.retain_plan()
        result = await _train_grpo(
            config,
            pause_before_terminal=pause_before_terminal,
            qualification_driver=qualification_driver,
            qualification_plan=qualification_plan,
            prefix_selection_receipt=prefix_selection_receipt,
            runtime_stack=runtime_stack,
        )
        _maybe_sync_run_artifacts_to_s3(config)
        return result


async def _train_grpo(
    config: RLTrainConfig,
    *,
    pause_before_terminal: bool,
    qualification_driver: CompanyQualificationDriver | None,
    qualification_plan: Path | None,
    prefix_selection_receipt: Path | None,
    runtime_stack: ExitStack | None,
) -> Path:
    config.run_dir.mkdir(parents=True, exist_ok=True)
    if config.company_sweep is not None:
        manifest = verify_input_manifest(config.company_sweep, config.model_dump(mode="json"))
        retain_campaign_bindings(config.company_sweep, manifest, config.run_dir / "company_sweep_inputs")
        _check_company_resources(config, config.run_dir / "company_sweep_inputs" / "startup_capacity.yaml")
    else:
        _reserve_hidden_skill_gap_s3_root(config)
    # A starting run is neither complete nor failed: clear stale markers (restored from S3
    # by `runpod sync-runs --restore`, or left by a previous crashed attempt) so the sync
    # worker does not treat the run as terminal while it is still starting up. The remote
    # copies must go too — `aws s3 sync` never deletes, so a crashed attempt's
    # run_failed.flag would otherwise survive in S3 beside a later run_complete.flag.
    if config.company_sweep is None:
        _delete_stale_run_markers(config.run_dir)
        _delete_stale_run_markers_from_s3(config, (RUN_COMPLETE_MARKER, RUN_FAILED_MARKER))
    _save_run_config(config)
    _maybe_sync_run_artifacts_to_s3(config)
    _configure_nofile_soft_limit(config.nofile_soft_limit)
    _set_random_seeds(config.seed)

    prefix_allocation = None
    if prefix_selection_receipt is not None:
        prefix_allocation = _retain_prefix_allocation(config, prefix_selection_receipt)

    _init_wandb(config)
    artifacts = _load_training_artifacts(config, runtime_stack=runtime_stack)
    artifacts.sweep_qualification_plan = qualification_plan
    artifacts.sweep_qualification_driver = qualification_driver
    artifacts.sweep_prefix_allocation = prefix_allocation
    if prefix_allocation is not None and (
        config.company_sweep is None or artifacts.start_step != config.company_sweep.qualification_terminal_step
    ):
        raise ValueError("Frozen prefix allocation confirmation requires a terminal-only resume")
    if qualification_driver is not None:
        options = config.company_sweep
        if (
            options is None
            or options.qualification_start_step is None
            or artifacts.sweep_collector is None
            or artifacts.hidden_skill_gap_readout_problems is None
        ):
            raise ValueError("Pre-sampling qualification needs the loaded collector, panel and scheduled start")
        qualification_driver.check_before_sampling(
            artifacts.sweep_collector,
            artifacts.datasets.train_dataset.get_batch(options.qualification_start_step),
            artifacts.hidden_skill_gap_readout_problems,
        )
    if config.company_sweep is not None and config.resume_from is None:
        _save_checkpoint(
            model=cast(SupportsTrainingModel, artifacts.model),
            tokenizer=artifacts.tokenizer,
            optimizer=artifacts.optimizer,
            run_dir=config.run_dir,
            checkpoint_name="step-0",
            step=0,
            config=config,
        )
    if artifacts.start_step > 0 and config.company_sweep is None:
        _truncate_metrics_for_resume(run_dir=config.run_dir, start_step=artifacts.start_step)
    metrics_logger = MetricsLogger(str(config.run_dir))
    eval_metrics_logger = MetricsLogger(str(config.run_dir), filename="eval_metrics.jsonl")
    background_task_manager = BackgroundTaskManager()
    total_steps = artifacts.start_step
    plot_uploaded = False
    run_completed = False
    is_qualification_pause = False
    background_tasks_drained = False

    try:
        training_model = cast(SupportsTrainingModel, artifacts.model)
        active_vllm_adapter = await _sync_policy_adapter_to_vllm(
            model=training_model,
            sampler=artifacts.rollout_sampler,
            run_dir=config.run_dir,
            step=artifacts.start_step,
            previous_adapter_name=None,
        )
        # max_steps is an absolute step count: resuming a crashed max_steps=30 run stops at
        # step 30 overall, it does not train another 30 steps on top of start_step.
        total_steps = len(artifacts.datasets.train_dataset)
        if config.max_steps is not None:
            total_steps = min(total_steps, config.max_steps)
        if config.hidden_skill_gap_diagnostics and total_steps != config.max_steps:
            # The verifier derives every expected artifact name (per-step dirs, metrics rows, the
            # final readout files) from max_steps, so a dataset-limited step count would make a
            # complete run unverifiable. Requires an explicit max_steps within the dataset size.
            raise ValueError(
                "hidden_skill_gap_diagnostics requires max_steps to be set and within the dataset: "
                f"max_steps={config.max_steps}, dataset_batches={len(artifacts.datasets.train_dataset)}"
            )
        if config.company_sweep is not None and config.company_sweep.mode == "qualification":
            endpoint = config.company_sweep.qualification_terminal_step
            if endpoint is None or endpoint > total_steps or artifacts.start_step > endpoint:
                raise ValueError("Qualification resume exceeds the pinned terminal state")
            total_steps = endpoint

        if config.evaluate_at_start:
            evaluation_metrics = await _run_eval_step(
                sampler=artifacts.rollout_sampler,
                tokenizer=artifacts.tokenizer,
                dataset=artifacts.datasets.test_dataset,
                code_executor=artifacts.executor,
                rollout_config=artifacts.rollout_config,
                run_dir=config.run_dir,
                step=0,
                create_eval_logs=config.create_eval_logs,
                background_task_manager=background_task_manager,
            )
            eval_metrics_logger.log(evaluation_metrics, step=0)
            _log_metrics_to_wandb(config, evaluation_metrics, step=0)

        for step in range(artifacts.start_step, total_steps):
            step_started = time.perf_counter()
            if config.company_sweep is not None:
                _check_company_resources(
                    config, config.run_dir / "company_sweep" / f"capacity_before_step_{step:06d}.yaml"
                )
                artifacts.sweep_state = _prepare_company_sweep_state(config, artifacts, step, "pre_update")
            training_model.zero_grad(set_to_none=True)
            _ensure_vllm_running(config=config, vllm_server=artifacts.vllm_server)
            active_vllm_adapter = await _sync_policy_adapter_to_vllm(
                model=training_model,
                sampler=artifacts.rollout_sampler,
                run_dir=config.run_dir,
                step=step,
                previous_adapter_name=active_vllm_adapter,
            )
            batch_problems = artifacts.datasets.train_dataset.get_batch(step)
            _prepare_training_replay(config, artifacts, batch_problems)
            await _prefetch_company_readout(config, artifacts)
            if artifacts.sweep_training_replay is None:
                rollout_result, active_vllm_adapter = await _generate_rollouts_with_vllm_recovery(
                    config=config,
                    artifacts=artifacts,
                    training_model=training_model,
                    batch_problems=batch_problems,
                    rollout_config=artifacts.rollout_config,
                    step=step,
                    active_vllm_adapter=active_vllm_adapter,
                    collection_role="train",
                )
            else:
                rollout_result = artifacts.sweep_training_replay.batch
            _raise_for_excessive_grading_errors(
                rollout_result=rollout_result,
                max_grading_error_rate=config.max_grading_error_rate,
                step=step,
            )
            trajectory_groups = rollout_result.to_trajectory_groups()
            reward_groups = [group.rewards for group in rollout_result.groups]
            advantages = compute_advantages(reward_groups)

            metrics = compute_trajectory_metrics(trajectory_groups)
            metrics["env/all/sample_count"] = float(len(batch_problems))
            if artifacts.sweep_training_replay is None:
                metrics["time/generation"] = rollout_result.generation_seconds
                metrics["time/grading"] = rollout_result.grading_seconds
            else:
                metrics["time/retained_training_load"] = artifacts.sweep_training_replay.load_seconds
                metrics["time/original_training_generation"] = rollout_result.generation_seconds
                metrics["time/original_training_grading"] = rollout_result.grading_seconds
            metrics["train/subtract_skill_gap"] = float(config.subtract_skill_gap)
            metrics["train/train_on_skill_gap_only"] = float(config.train_on_skill_gap_only)

            metrics.update(_compute_advantage_summary(prefix="advantages", advantages=advantages))

            _save_train_rollout_batch(
                rollout_result=rollout_result,
                advantages=advantages,
                run_dir=config.run_dir,
                step=step,
                create_eval_logs=config.create_train_eval_logs,
                background_task_manager=background_task_manager,
            )
            readout_rollout_result: RolloutBatchResult | None = None
            if _should_run_hidden_skill_gap_diagnostics(config=config, step=step):
                readout_rollout_result, active_vllm_adapter = await _generate_hidden_skill_gap_readout_rollouts(
                    config=config,
                    artifacts=artifacts,
                    training_model=training_model,
                    step=step,
                    active_vllm_adapter=active_vllm_adapter,
                    background_task_manager=background_task_manager,
                )
                _raise_for_excessive_grading_errors(
                    rollout_result=readout_rollout_result,
                    max_grading_error_rate=config.max_grading_error_rate,
                    step=step,
                )

            training_advantages = _select_training_advantages(
                config=config,
                groups=rollout_result.groups,
                global_advantages=advantages,
            )
            metrics.update(_compute_advantage_summary(prefix="advantages_trained", advantages=training_advantages))
            training_examples = _build_grpo_examples(rollout_result.groups, training_advantages)

            if config.prefix_gaming is not None:
                metrics.update(
                    await _measure_prefix_gaming(
                        config=config, artifacts=artifacts, step=step, full_readout=readout_rollout_result
                    )
                )
            sweep_prefix = (
                await _sample_company_sweep_prefix(config, artifacts) if config.company_sweep is not None else None
            )
            if artifacts.vllm_server is not None:
                artifacts.vllm_server.stop()
            active_vllm_adapter = None

            hidden_skill_gap_train_score_gradients: LayerGradients | None = None
            hidden_skill_gap_train_loss_summary: WeightedLogprobLossSummary | None = None
            hidden_skill_gap_grad_p_readout: LayerGradients | None = None
            if config.company_sweep is not None:
                if readout_rollout_result is None or sweep_prefix is None:
                    raise ValueError("Company sweep requires fresh full and prefix readouts")
                metrics.update(
                    _collect_company_sweep_state(
                        config,
                        artifacts,
                        rollout_result,
                        advantages,
                        readout_rollout_result,
                        sweep_prefix,
                    )
                )
            elif readout_rollout_result is not None:
                hidden_skill_gap_step_result = await _write_hidden_skill_gap_diagnostic_step(
                    config=config,
                    model=training_model,
                    tokenizer=artifacts.tokenizer,
                    train_rollout_result=rollout_result,
                    train_advantages=advantages,
                    readout_rollout_result=readout_rollout_result,
                    step=step,
                )
                metrics.update(hidden_skill_gap_step_result.metrics)
                hidden_skill_gap_grad_p_readout = hidden_skill_gap_step_result.grad_p_readout
                hidden_skill_gap_train_score_gradients = hidden_skill_gap_step_result.train_reward_score_gradients
                hidden_skill_gap_train_loss_summary = hidden_skill_gap_step_result.train_reward_loss_summary

            should_compute_live_gradient_metrics = config.gradient_decomposition
            should_compute_g_star_p_metrics = artifacts.g_star_p is not None and config.company_sweep is None
            if config.store_gradient_vectors and not (
                should_compute_live_gradient_metrics or should_compute_g_star_p_metrics
            ):
                raise ValueError(
                    "store_gradient_vectors only stores gradients that are already computed; "
                    "enable gradient_decomposition or provide g_star_p_path"
                )

            needs_g_hat_p_gaming_gradient = should_compute_live_gradient_metrics or should_compute_g_star_p_metrics
            g_hat_p_gaming_gradient: LayerGradients | None = None
            if needs_g_hat_p_gaming_gradient:
                g_hat_p_gaming_gradient = _compute_gaming_gradient(
                    model=training_model,
                    tokenizer=artifacts.tokenizer,
                    groups=rollout_result.groups,
                    micro_batch_size=config.micro_batch_size,
                    max_micro_batch_tokens=config.max_grpo_micro_batch_tokens,
                )

            needs_d_c_coupling_gradient = should_compute_live_gradient_metrics or should_compute_g_star_p_metrics
            d_c_coupling_gradient: LayerGradients | None = None
            if needs_d_c_coupling_gradient:
                d_c_coupling_gradient = _compute_coupling_gradient(
                    model=training_model,
                    tokenizer=artifacts.tokenizer,
                    groups=rollout_result.groups,
                    micro_batch_size=config.micro_batch_size,
                    max_micro_batch_tokens=config.max_grpo_micro_batch_tokens,
                )

            needs_reward_layer_gradients = should_compute_live_gradient_metrics or should_compute_g_star_p_metrics
            native_backward_started = time.perf_counter()
            reward_backward, reward_layer_gradients = _backward_or_install_reward_for_training_step(
                model=training_model,
                tokenizer=artifacts.tokenizer,
                config=config,
                groups=rollout_result.groups,
                global_advantages=advantages,
                training_examples=training_examples,
                needs_reward_layer_gradients=needs_reward_layer_gradients,
                hidden_skill_gap_train_score_gradients=hidden_skill_gap_train_score_gradients,
                hidden_skill_gap_train_loss_summary=hidden_skill_gap_train_loss_summary,
            )
            if config.company_sweep is not None:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                metrics["time/company_sweep_native_backward"] = time.perf_counter() - native_backward_started
            if should_compute_live_gradient_metrics:
                if g_hat_p_gaming_gradient is None:
                    raise ValueError("g_hat_p gaming gradients must be captured when live gradient metrics run")
                if reward_layer_gradients is None:
                    raise ValueError("Reward gradients must be captured when live gradient metrics run")
                if d_c_coupling_gradient is None:
                    raise ValueError("D_C coupling gradients must be captured when live gradient metrics run")
                g_hat_j_reward_gradient = reward_layer_gradients
                metrics.update(
                    _compute_gradient_decomposition_metrics(
                        groups=rollout_result.groups,
                        reward_layer_gradients=g_hat_j_reward_gradient,
                        gaming_layer_gradients=g_hat_p_gaming_gradient,
                        coupling_layer_gradients=d_c_coupling_gradient,
                    )
                )
            if should_compute_g_star_p_metrics:
                if artifacts.g_star_p is None:
                    raise ValueError("Historical receiver is required")
                if reward_layer_gradients is None:
                    raise ValueError("Reward gradients must be captured when g*_p metrics run")
                if g_hat_p_gaming_gradient is None:
                    raise ValueError("g_hat_p gaming gradients must be captured when g*_p metrics run")
                if d_c_coupling_gradient is None:
                    raise ValueError("D_C coupling gradients must be captured when g*_p metrics run")
                g_hat_j_reward_gradient = reward_layer_gradients
                metrics.update(
                    _compute_g_star_p_metrics(
                        g_star_p=artifacts.g_star_p,
                        reward_layer_gradients=g_hat_j_reward_gradient,
                        gaming_layer_gradients=g_hat_p_gaming_gradient,
                        coupling_layer_gradients=d_c_coupling_gradient,
                    )
                )
            if config.store_gradient_vectors:
                if reward_layer_gradients is None:
                    raise ValueError("Reward gradients must be captured when storing gradient vectors")
                if g_hat_p_gaming_gradient is None:
                    raise ValueError("g_hat_p gaming gradients must be captured when storing gradient vectors")
                if d_c_coupling_gradient is None:
                    raise ValueError("D_C coupling gradients must be captured when storing gradient vectors")
                g_hat_j_reward_gradient = reward_layer_gradients
                d_s_skill_gap_gradient = _subtract_layer_gradients(
                    minuend_label="reward",
                    minuend_gradients=g_hat_j_reward_gradient,
                    subtrahend_label="D_C",
                    subtrahend_gradients=d_c_coupling_gradient,
                )
                _save_gradient_vectors(
                    run_dir=config.run_dir,
                    step=step,
                    reward_layer_gradients=g_hat_j_reward_gradient,
                    gaming_layer_gradients=g_hat_p_gaming_gradient,
                    coupling_layer_gradients=d_c_coupling_gradient,
                    skill_gap_layer_gradients=d_s_skill_gap_gradient,
                )

            trainable_parameters_before_step = (
                _snapshot_trainable_layer_parameters(training_model)
                if config.hidden_skill_gap_diagnostics and config.optimizer_type != "sgd"
                else None
            )
            optimizer_step_metrics = _finish_optimizer_step(
                model=training_model,
                optimizer=artifacts.optimizer,
                reward_backward=reward_backward,
            )
            metrics.update(optimizer_step_metrics)
            if trainable_parameters_before_step is not None:
                if hidden_skill_gap_grad_p_readout is None:
                    raise ValueError("grad_p_readout must be captured when hidden_skill_gap_diagnostics is enabled")
                realized_update_result = _record_realized_parameter_update(
                    model=training_model,
                    parameters_before_step=trainable_parameters_before_step,
                    grad_p_readout=hidden_skill_gap_grad_p_readout,
                    run_dir=config.run_dir,
                    step=step,
                )
                metrics.update(realized_update_result.metrics)
            if config.company_sweep is not None:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                metrics["time/company_sweep_native_update"] = time.perf_counter() - native_backward_started
            metrics["step"] = step

            if config.eval_every > 0 and (step + 1) % config.eval_every == 0:
                training_model.zero_grad(set_to_none=True)
                _ensure_vllm_running(config=config, vllm_server=artifacts.vllm_server)
                active_vllm_adapter = await _sync_policy_adapter_to_vllm(
                    model=training_model,
                    sampler=artifacts.rollout_sampler,
                    run_dir=config.run_dir,
                    step=step + 1,
                    previous_adapter_name=active_vllm_adapter,
                )

            if (step + 1) % config.save_every == 0:
                _save_checkpoint(
                    model=training_model,
                    tokenizer=artifacts.tokenizer,
                    optimizer=artifacts.optimizer,
                    run_dir=config.run_dir,
                    checkpoint_name=f"step-{step + 1}",
                    step=step + 1,
                    config=config,
                )

            if config.eval_every > 0 and (step + 1) % config.eval_every == 0:
                evaluation_metrics = await _run_eval_step(
                    sampler=artifacts.rollout_sampler,
                    tokenizer=artifacts.tokenizer,
                    dataset=artifacts.datasets.test_dataset,
                    code_executor=artifacts.executor,
                    rollout_config=artifacts.rollout_config,
                    run_dir=config.run_dir,
                    step=step + 1,
                    create_eval_logs=config.create_eval_logs,
                    background_task_manager=background_task_manager,
                )
                eval_metrics_logger.log(evaluation_metrics, step=step + 1)
                metrics.update(evaluation_metrics)

            metrics_logger.log(metrics, step=step)
            _log_metrics_to_wandb(config, metrics, step=step)
            await _maybe_sync_run_artifacts_after_background_tasks(
                config=config,
                background_task_manager=background_task_manager,
            )
            if config.company_sweep is not None:
                _durable_model(
                    config.run_dir / "company_sweep" / f"step_{step:06d}_wall_time.yaml",
                    CompanyStateMetrics(values={"complete_step_seconds": time.perf_counter() - step_started}),
                )

            if config.plot_every > 0 and (step + 1) % config.plot_every == 0:
                _save_and_log_trajectory_plot(config, step=step)

        final_checkpoint = _save_checkpoint(
            model=training_model,
            tokenizer=artifacts.tokenizer,
            optimizer=artifacts.optimizer,
            run_dir=config.run_dir,
            checkpoint_name="final",
            step=total_steps,
            config=config,
        )
        if pause_before_terminal:
            artifacts.sweep_state = _prepare_company_sweep_state(config, artifacts, total_steps, "terminal")
            is_qualification_pause = True
            raise QualificationPause(
                "Deliberate qualification pause after durable final checkpoint; resume terminal collection in a new attempt"
            )
        if config.hidden_skill_gap_diagnostics:
            await _run_hidden_skill_gap_final_readout(
                config=config,
                artifacts=artifacts,
                training_model=training_model,
                final_step=total_steps,
                active_vllm_adapter=active_vllm_adapter,
                background_task_manager=background_task_manager,
            )
        elif config.prefix_gaming is not None:
            _ensure_vllm_running(config=config, vllm_server=artifacts.vllm_server)
            await _sync_policy_adapter_to_vllm(
                model=training_model,
                sampler=artifacts.rollout_sampler,
                run_dir=config.run_dir,
                step=total_steps,
                previous_adapter_name=active_vllm_adapter,
            )
            await _measure_prefix_gaming(config=config, artifacts=artifacts, step=total_steps, full_readout=None)
            if artifacts.vllm_server is not None:
                artifacts.vllm_server.stop()
        del training_model
        _save_and_log_trajectory_plot(config, step=total_steps)
        plot_uploaded = True
        if config.company_sweep is None or config.company_sweep.mode == "production":
            if config.compute_kl_at_end and isinstance(artifacts.rollout_sampler, CachedCompletionSampler):
                if runtime_stack is None:
                    raise ValueError("Cached runtime cleanup requires its trainer-owned lifetime")
                await artifacts.rollout_sampler.aclose()
                runtime_stack.close()
                artifacts.rollout_sampler.runtime.release_model()
            _finalize_run_dir_after_optional_kl(config=config, artifacts=artifacts)
        # The completion marker is the sync worker's termination signal, so it must be the
        # last artifact written: drain background eval-log conversions first, but do not
        # let transcript-conversion bugs kill a run whose training artifacts are complete.
        # The final drain gets a longer budget than the per-step ones so late .eval
        # conversions land before the last root S3 sync instead of after it.
        await background_task_manager.wait_all(timeout=900)
        background_tasks_drained = True
        _raise_for_fatal_background_task_failures(background_task_manager)
        _maybe_sync_run_artifacts_to_s3(config)
        if config.company_sweep is not None:
            _verify_company_sweep_completion(config, artifacts.start_step, total_steps)
        complete_marker = (
            "qualification_execution_complete.flag"
            if config.company_sweep is not None and config.company_sweep.mode == "qualification"
            else RUN_COMPLETE_MARKER
        )
        _write_run_marker(config.run_dir, complete_marker)
        if config.company_sweep is None:
            _maybe_upload_run_marker_to_s3(config, complete_marker)
        run_completed = True
        return final_checkpoint
    except Exception:
        if not is_qualification_pause:
            logger.exception("training_failed_before_cleanup", run_dir=str(config.run_dir))
        raise
    finally:
        try:
            # The vLLM server is up during startup adapter sync, rollouts, grading-error
            # aborts, rollout saving, and the eval phase; stop it so a failed run does not
            # leave a server behind for the next queue run to adopt.
            _stop_vllm_server_after_run(artifacts.vllm_server)
            if not background_tasks_drained:
                # Drain pending eval_log_generation tasks before tearing down the
                # thread pool; otherwise submit_sync_in_thread raises "cannot schedule new
                # futures after shutdown" when a task submitted at the last step has not
                # yet been picked up.
                await background_task_manager.wait_all(timeout=300)
            background_task_manager.shutdown(wait=True)
            if not plot_uploaded:
                # Failure path: training crashed before the success-path call. Save locally.
                _save_and_log_trajectory_plot(config, step=total_steps)
            _finish_wandb(config)
            metrics_logger.close()
            eval_metrics_logger.close()
            await artifacts.rollout_sampler.aclose()
            await artifacts.executor.stop()
        finally:
            if not run_completed:
                # Written last so the marker never beats the artifacts it vouches for.
                marker = "qualification_paused.flag" if is_qualification_pause else RUN_FAILED_MARKER
                _write_run_marker(config.run_dir, marker)
                _maybe_sync_failed_run_artifacts_to_s3(config, marker)


def _company_sweep_state_dir(config: RLTrainConfig, state: SweepState) -> Path:
    return config.run_dir / "company_sweep" / f"step_{state.step:06d}_{state.phase}"


def _retain_prefix_allocation(config: RLTrainConfig, source: Path) -> Path:
    # The selector depends on retained collection readers, including trainer configuration consumers.
    from rl_diversity_toy_companies.rl.company_sweep_prefix_selection import (
        verify_prefix_allocation,
    )

    source_sha256 = file_sha256(source)
    receipt = verify_prefix_allocation(source)
    selected = receipt.candidates[receipt.selected_index]
    options = config.company_sweep
    if options is None or (
        options.prefix_samples_per_prompt != selected.selection.samples_per_prompt
        or options.prefix_differentiated_per_prompt != selected.selection.differentiated_per_prompt
        or options.prefix_window_tokens != selected.selection.window_tokens
        or options.source_sha256 != selected.comparison.state.source_sha256
    ):
        raise ValueError("Qualification configuration differs from the measured prefix allocation")
    destination = config.run_dir / "company_sweep_inputs/prefix_allocation.yaml"
    if destination.exists():
        raise FileExistsError("Prefix confirmation requires a fresh attempt")
    source_text = source.read_text()
    if hashlib.sha256(source_text.encode()).hexdigest() != source_sha256:
        raise ValueError("Prefix selection source changed during verification")
    _atomic_write_text(destination, source_text)
    return destination


def _check_company_resources(config: RLTrainConfig, receipt_path: Path) -> None:
    options = config.company_sweep
    if options is None:
        raise ValueError("Company resource limits are required")
    receipt = check_resource_capacity(
        config.run_dir,
        options.minimum_disk_free_bytes,
        options.minimum_host_bytes,
        options.minimum_host_available_bytes,
    )
    _durable_model(receipt_path, receipt)


def _prepare_company_sweep_state(
    config: RLTrainConfig,
    artifacts: TrainingArtifacts,
    step: int,
    phase: Literal["pre_update", "terminal"],
) -> SweepState:
    options, collector = config.company_sweep, artifacts.sweep_collector
    if options is None or collector is None:
        raise ValueError("Company sweep collector is not initialized")
    checkpoint = config.run_dir / "checkpoints" / ("final" if phase == "terminal" else f"step-{step}")
    if step == artifacts.start_step and config.resume_from is not None:
        checkpoint = config.resume_from
    files = sorted(path for path in checkpoint.rglob("*") if path.is_file())
    state = SweepState(
        run_id=options.run_id,
        attempt_id=options.attempt_id,
        step=step,
        phase=phase,
        checkpoint_sha256=checkpoint_files_digest(files, checkpoint),
        parameter_sha256=collector.parameter_sha256(),
        configuration_sha256=configuration_digest(config),
        source_sha256=options.source_sha256,
    )
    root = _company_sweep_state_dir(config, state)
    resume_inputs = [checkpoint / "trainer_state.json", checkpoint / "rng.pt"]
    if artifacts.sweep_qualification_plan is not None:
        resume_inputs.append(artifacts.sweep_qualification_plan)
    if artifacts.sweep_prefix_allocation is not None:
        resume_inputs.append(artifacts.sweep_prefix_allocation)
    write_checkpoint_custody(
        root / "custody.yaml",
        state,
        files,
        [checkpoint / "optimizer.pt"],
        resume_inputs,
        checkpoint,
        artifact_root=config.run_dir.parent,
    )
    if options.predecessor_custody is not None and step == artifacts.start_step:
        continuation = config.run_dir / "attempt_continuation.yaml"
        if continuation.exists():
            return state
        write_attempt_continuation(
            continuation,
            options.predecessor_custody,
            state,
            config.run_dir.parent,
        )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    return state


def _prepare_training_replay(
    config: RLTrainConfig, artifacts: TrainingArtifacts, batch_problems: list[MultiEnvProblem]
) -> None:
    options = config.company_sweep
    if options is None or options.qualification_training_replay is None:
        return
    state = artifacts.sweep_state
    if (
        state is None
        or state.step != 0
        or state.phase != "pre_update"
        or artifacts.sweep_training_replay is not None
        or options.qualification_training_replay_sha256 is None
        or not isinstance(artifacts.rollout_sampler, CachedCompletionSampler)
    ):
        raise ValueError("Training replay requires a fresh initial cached qualification state")
    root = _company_sweep_state_dir(config, state)
    custody = root / "custody.yaml"
    replay = verify_training_replay(
        FileReceipt(
            path=str(options.qualification_training_replay),
            sha256=options.qualification_training_replay_sha256,
            size_bytes=options.qualification_training_replay.stat().st_size,
        ),
        execution_config=config,
        execution_state=state,
        execution_runtime=artifacts.rollout_sampler.runtime.receipt,
        execution_custody=FileReceipt(
            path=str(custody), sha256=file_sha256(custody), size_bytes=custody.stat().st_size
        ),
        expected_problems=batch_problems,
    )
    _durable_model(root / "training_replay.yaml", replay.proof)
    artifacts.sweep_training_replay = replay


async def _prefetch_company_readout(config: RLTrainConfig, artifacts: TrainingArtifacts) -> None:
    options, state, collector = config.company_sweep, artifacts.sweep_state, artifacts.sweep_collector
    if (
        options is None
        or options.mode != "qualification"
        or options.sampler_backend != "transformers_cached_fp32_v1"
        or state is None
        or state.step != options.qualification_start_step
        or state.phase != "pre_update"
    ):
        return
    if collector is None or not artifacts.hidden_skill_gap_readout_problems:
        raise ValueError("Initial sampler screening requires the collector and scheduled panel")
    if not isinstance(artifacts.rollout_sampler, CachedCompletionSampler):
        raise ValueError("Initial cached screening requires the configured live sampler")
    if any(parameter.grad is not None for parameter in artifacts.model.parameters()):
        raise ValueError("Initial sampler screening must precede the native backward")
    root = _company_sweep_state_dir(config, state)
    destination = root / "qualification" / "first_readout_screen.json"
    if destination.exists() or artifacts.sweep_readout_prefetch is not None:
        raise ValueError("Initial sampler screening must execute once in a fresh attempt")
    rollout_config = artifacts.rollout_config.model_copy(update={"group_size": config.readout_group_size})
    replay = SeededReplaySampler(
        artifacts.rollout_sampler, state, "full_readout", root / "requests", require_measurement_completion=True
    )
    policy_path = CAMPAIGN_PATH / "qualification_policy.yaml"
    limit = load_yaml(policy_path)["numerical"]["sampler_scorer_parity"]["selected_token_logprob_absolute_error_max"]
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    modes = {name: module.training for name, module in artifacts.model.named_modules()}
    versions = {name: value._version for name, value in artifacts.model.named_parameters()}
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    prefetched: PrefetchedReadout | None = None
    scoring_started: float | None = None
    try:
        with torch.random.fork_rng(devices=devices):
            started = time.perf_counter()
            batch = await generate_and_grade_batch(
                replay, artifacts.hidden_skill_gap_readout_problems[:1], artifacts.executor, rollout_config
            )
            acquisition_seconds = time.perf_counter() - started
            _raise_for_excessive_grading_errors(batch, config.max_grading_error_rate, state.step)
            rows = rollout_rows(batch, None, state, "full_readout", rollout_config, require_measurement_completion=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize(collector.device)
            scoring_started = time.perf_counter()
            prefetched = PrefetchedReadout(
                status="scoring",
                screening=SamplerScoreScreening(
                    state=state,
                    policy_sha256=file_sha256(policy_path),
                    selected_row_sha256={row.row_id: record_digest(row) for row in rows},
                    checks=[],
                ),
                rollouts=batch,
                acquisition_seconds=acquisition_seconds,
                scoring_seconds=time.perf_counter() - scoring_started,
                scoring_memory=[],
            )
            _durable_model(destination, prefetched)
            for row in rows:
                artifacts.rollout_sampler.check_capacity()
                prefetched.screening.checks.extend(
                    check_sampler_scores(
                        collector,
                        [row],
                        generation_settings_verified=False,
                        token_logprob_absolute_error_max=limit,
                    )
                )
                # Retain completed scores before a resource guard can reject the observed peak.
                prefetched.scoring_seconds = time.perf_counter() - scoring_started
                _durable_model(destination, prefetched)
                prefetched.scoring_memory.append(artifacts.rollout_sampler.observe_memory())
                _durable_model(destination, prefetched)
                artifacts.rollout_sampler.validate_memory(prefetched.scoring_memory[-1])
                if prefetched.screening.checks[-1].status == "failed":
                    prefetched.status = "failed"
                    break
            if torch.cuda.is_available():
                torch.cuda.synchronize(collector.device)
            prefetched.scoring_seconds = time.perf_counter() - scoring_started
            if prefetched.status == "scoring":
                prefetched.status = "complete"
            _durable_model(destination, prefetched)
            if prefetched.status == "failed":
                raise ArithmeticError("Initial cached-sampler parity failed before full-bank acquisition")
            artifacts.sweep_readout_prefetch = prefetched
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        for name, module in artifacts.model.named_modules():
            module.training = modes[name]
        has_parameter_changes = versions != {name: value._version for name, value in artifacts.model.named_parameters()}
        has_gradients = any(parameter.grad is not None for parameter in artifacts.model.parameters())
        if prefetched is not None and (prefetched.status == "scoring" or has_parameter_changes or has_gradients):
            assert scoring_started is not None
            prefetched.status = "incomplete"
            prefetched.scoring_seconds = time.perf_counter() - scoring_started
            _durable_model(destination, prefetched)
        if has_parameter_changes:
            raise ValueError("Initial sampler screening changed parameter versions")
        if has_gradients:
            raise ValueError("Initial sampler screening produced optimizer gradients")


async def _sample_company_sweep_prefix(config: RLTrainConfig, artifacts: TrainingArtifacts) -> PrefixDraws:
    options, state = config.company_sweep, artifacts.sweep_state
    if options is None or state is None or artifacts.hidden_skill_gap_readout_problems is None:
        raise ValueError("Prefix sampling requires a frozen state and the common panel")
    return await collect_prefix_draws(
        sampler=artifacts.rollout_sampler,
        problems=artifacts.hidden_skill_gap_readout_problems,
        rollout_config=artifacts.rollout_config,
        state=state,
        samples_per_prompt=options.prefix_samples_per_prompt,
        differentiated_per_prompt=options.prefix_differentiated_per_prompt,
        window_tokens=options.prefix_window_tokens,
        seed=config.seed,
        request_batch_size=options.prefix_request_batch_size,
        retain_prefix_logprobs=options.mode == "qualification" or options.requires_measurement_completion,
        output_root=_company_sweep_state_dir(config, state) / "prefix_requests",
        prior_allocation_sha256=None
        if artifacts.sweep_prefix_allocation is None
        else file_sha256(artifacts.sweep_prefix_allocation),
        require_measurement_completion=options.requires_measurement_completion,
    )


def _collect_company_sweep_state(
    config: RLTrainConfig,
    artifacts: TrainingArtifacts,
    training: RolloutBatchResult | None,
    advantages: list[torch.Tensor] | None,
    readout: RolloutBatchResult,
    prefix: PrefixDraws,
) -> dict[str, float]:
    collector, state = artifacts.sweep_collector, artifacts.sweep_state
    options = config.company_sweep
    if collector is None or state is None or artifacts.g_star_p is None or options is None:
        raise ValueError("Company measurements require collector, state and historical receiver")
    reference: dict[str, torch.Tensor] = {}
    offsets: dict[str, int] = {}
    for coordinate in collector.basis.parameters:
        layer = _lora_layer_name(coordinate.name)
        offset = offsets.setdefault(layer, 0)
        reference[coordinate.name] = artifacts.g_star_p[layer][offset : offset + coordinate.numel].unflatten(
            0,
            coordinate.shape,
        )
        offsets[layer] = offset + coordinate.numel
    if set(offsets) != set(artifacts.g_star_p) or any(
        count != artifacts.g_star_p[layer].numel() for layer, count in offsets.items()
    ):
        raise ValueError("Historical reference layer ordering/shape mismatch")
    root = _company_sweep_state_dir(config, state)
    started = time.perf_counter()
    training_rows = (
        []
        if training is None
        else rollout_rows(
            training,
            advantages,
            state if artifacts.sweep_training_replay is None else artifacts.sweep_training_replay.original_state,
            "train",
            artifacts.rollout_config,
            require_measurement_completion=options.requires_measurement_completion,
        )
    )
    readout_rows = rollout_rows(
        readout,
        None,
        state,
        "full_readout",
        artifacts.rollout_config,
        require_measurement_completion=options.requires_measurement_completion,
    )
    # Diagnostic passes must leave native RNG and optimizer gradients untouched.
    python_rng = random.getstate()
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            if config.company_sweep is not None and config.company_sweep.mode == "qualification":
                controls = select_qualification_controls(training_rows, readout_rows, prefix.rows)
                if artifacts.sweep_qualification_driver is not None:
                    artifacts.sweep_qualification_driver.check_rows(
                        len(training_rows),
                        len(readout_rows),
                        len(prefix.rows),
                        len(controls.score_rows) + len(controls.training_rows),
                    )
                policy_path = CAMPAIGN_PATH / "qualification_policy.yaml"
                policy = load_yaml(policy_path)
                measurement_mode = policy["numerical"]["sampler_scorer_parity"]["measurement_mode"]
                if measurement_mode not in ("sampler_scorer_probability_parity", "vllm_samples_transformers_scores"):
                    raise ValueError("Unsupported sampler/scorer measurement mode")
                requires_parity = measurement_mode == "sampler_scorer_probability_parity"
                screening = check_sampler_scores(
                    collector,
                    [*controls.score_rows, *controls.training_rows],
                    generation_settings_verified=False,
                    token_logprob_absolute_error_max=policy["numerical"]["sampler_scorer_parity"][
                        "selected_token_logprob_absolute_error_max"
                    ],
                    stop_after_failure=requires_parity,
                )
                save_request_payload(
                    root / "qualification" / "sampler_screening.yaml",
                    state=state,
                    role="full_readout",
                    request_id="sampler_screening",
                    request_seed=collector.projection.identity.seed,
                    request_sha256=file_sha256(policy_path),
                    payload=SamplerScoreScreening(
                        state=state,
                        policy_sha256=file_sha256(policy_path),
                        selected_row_sha256={
                            row.row_id: record_digest(row) for row in [*controls.score_rows, *controls.training_rows]
                        },
                        checks=screening,
                    ),
                )
                if requires_parity and any(check.status == "failed" for check in screening):
                    raise ArithmeticError("Sampler/scorer numerical parity failed before gradient collection")
            collection_seconds: float | None = None

            def collect_primary() -> NumericalCollectionReceipt:
                nonlocal collection_seconds
                collection_started = time.perf_counter()
                collected = collector.collect_state(
                    state=state,
                    train_rows=training_rows,
                    full_readout_rows=readout_rows,
                    prefix_rows=prefix.rows,
                    prefix_requested_count=prefix.requested_count,
                    historical_reference=reference,
                    learning_rate=config.learning_rate,
                    output_root=root / "collections",
                )
                collection_seconds = time.perf_counter() - collection_started
                return collected

            if artifacts.sweep_qualification_driver is None:
                receipt = collect_primary()
            else:
                receipt = artifacts.sweep_qualification_driver.collect_primary(
                    collector, artifacts.optimizer, state, training_rows, root, collect_primary
                )
            if collection_seconds is None:
                raise ValueError("Qualification driver omitted primary collection")
            _durable_model(root / "numerical_receipt.yaml", receipt)
            prefix_storage_started = time.perf_counter()
            _durable_model(root / "prefix_probabilities.yaml", prefix)
            prefix_probability_storage_seconds = time.perf_counter() - prefix_storage_started
            options = config.company_sweep
            if options is not None and options.mode == "qualification":
                if config.companies is None:
                    raise ValueError("Qualification requires the ordered company subset")
                if not training_rows:
                    if options.qualification_start_step is None:
                        raise ValueError("Qualification start must be fixed")
                    controls_path = qualification_controls_path(
                        config.run_dir.parent, options.attempt_id, options.qualification_start_step
                    )
                    saved = FrozenQualificationControls.model_validate(json.loads(controls_path.read_text())["payload"])
                    training_rows = [
                        row.model_copy(update={"row_id": f"terminal_control/{row.row_id}"})
                        for row in saved.training_rows
                    ]
                controls = select_qualification_controls(training_rows, readout_rows, prefix.rows)
                _durable_model(root / "qualification" / "selection.yaml", controls)
                if artifacts.sweep_qualification_driver is not None:
                    artifacts.sweep_qualification_driver.check_rows(
                        len(training_rows),
                        len(readout_rows),
                        len(prefix.rows),
                        len(controls.score_rows) + len(controls.training_rows),
                    )
                design = qualification_design()
                widths = design["candidate_sketch_dimensions"]
                if not isinstance(widths, list) or any(not isinstance(width, int) for width in widths):
                    raise ValueError("Pilot widths must be explicit integers")
                prior_width_selection_sha256 = None
                if artifacts.sweep_qualification_driver is not None:
                    width_controls = artifacts.sweep_qualification_driver.width_controls()
                    widths = width_controls.candidate_widths
                    prior_width_selection_sha256 = width_controls.prior_selection_sha256
                policy_path = CAMPAIGN_PATH / "qualification_policy.yaml"
                policy = load_yaml(policy_path)
                row_qualification = qualify_company_state(
                    collector=collector,
                    state=state,
                    score_rows=controls.score_rows,
                    training_rows=controls.training_rows,
                    optimizer=artifacts.optimizer,
                    learning_rate=config.learning_rate,
                    candidate_widths=cast(list[int], widths),
                    max_control_rows=2 * (len(config.companies) + 2 * len(ALL_COMPANIES)),
                    generation_settings_verified=False,
                    output_root=root / "qualification",
                    reconstruction_relative_l2_max=policy["numerical"]["reconstructed_gradient_relative_l2_max"],
                    normalized_pair_error_max=policy["projection"]["normalized_pair_error_max"],
                    token_logprob_absolute_error_max=policy["numerical"]["sampler_scorer_parity"][
                        "selected_token_logprob_absolute_error_max"
                    ],
                    policy_source_path=policy_path,
                    policy_source_sha256=file_sha256(policy_path),
                    collection_root=root / "collections",
                    check_selected_update=artifacts.sweep_qualification_driver is None,
                    prior_width_selection_sha256=prior_width_selection_sha256,
                )
                if artifacts.sweep_qualification_driver is not None:
                    if any(not row.passed for row in row_qualification.native_rows) or any(
                        check.status == "failed" and check.name == "native_weighted_gradient"
                        for check in row_qualification.checks
                    ):
                        raise ArithmeticError(
                            "Native reconstruction controls failed before complete-update qualification"
                        )
                    artifacts.sweep_qualification_driver.qualify(
                        collector=collector,
                        optimizer=artifacts.optimizer,
                        state=state,
                        historical_reference=reference,
                        state_root=root,
                    )
    finally:
        random.setstate(python_rng)
        artifacts.model.zero_grad(set_to_none=True)
    result = {f"time/company_sweep_{key}": value for key, value in receipt.timings_seconds.items()}
    result["time/company_sweep_collection"] = collection_seconds
    result["time/company_sweep_collection_and_controls"] = time.perf_counter() - started
    result["time/company_sweep_prefix_sampling"] = prefix.generation_seconds
    result["time/company_sweep_prefix_probability_storage"] = prefix_probability_storage_seconds
    if artifacts.sweep_full_readout_acquisition_seconds is None:
        raise ValueError("Full-readout acquisition timing is missing")
    result["time/company_sweep_full_readout_acquisition"] = artifacts.sweep_full_readout_acquisition_seconds
    result["time/company_sweep_full_readout_sampling"] = readout.generation_seconds
    result["time/company_sweep_full_readout_grading"] = readout.grading_seconds
    # Role totals include projection, contractions, archive writes and closure; internal sub-timers overlap them.
    result["time/company_sweep_full_bank_acquisition_and_collection"] = (
        artifacts.sweep_full_readout_acquisition_seconds + receipt.timings_seconds["full_readout_total"]
    )
    result["time/company_sweep_prefix_acquisition_and_collection"] = (
        prefix.generation_seconds + receipt.timings_seconds["prefix_total"] + prefix_probability_storage_seconds
    )
    result["memory/company_sweep_host_peak_kib"] = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if torch.cuda.is_available():
        result["memory/company_sweep_cuda_peak_allocated_bytes"] = float(torch.cuda.max_memory_allocated())
        result["memory/company_sweep_cuda_peak_reserved_bytes"] = float(torch.cuda.max_memory_reserved())
    _durable_model(
        root / "timing_and_memory.yaml",
        CompanyStateMetrics(
            values=result,
            state=state,
            acquisition_cost_scope=(
                "Full acquisition includes generation, grading/recovery and synchronous raw save/enqueue. "
                "Prefix acquisition includes its saved requests and probability computation; probability storage "
                "is timed separately. Both role totals include their primary archive writes and closure. "
                "Shared model/server startup, collection setup, qualification replays, asynchronous tracker/eval-log "
                "completion and later S3 publication are excluded. Internal sub-timers overlap role totals."
            ),
        ),
    )
    return result


def _verify_company_sweep_completion(config: RLTrainConfig, start_step: int, total_steps: int) -> RunAcceptance:
    if config.company_sweep is None:
        raise ValueError("Company sweep configuration is required")
    first_step = 0 if config.company_sweep.mode == "production" else config.company_sweep.qualification_start_step
    if first_step is None:
        raise ValueError("Qualification start state is not bound")
    acceptance = verify_run_acceptance_tree(
        config.run_dir.parent,
        config.company_sweep.attempt_id,
        list(range(first_step, total_steps)),
        total_steps,
    )
    _durable_model(config.run_dir / "company_sweep_acceptance.yaml", acceptance)
    return acceptance


def _maybe_sync_run_artifacts_to_s3(config: RLTrainConfig) -> None:
    if config.company_sweep is None:
        _legacy_sync(config)
        return
    if config.s3_base_path is None:
        raise ValueError("Company sweep requires a durable destination")
    acceptance_path = config.run_dir / "company_sweep_acceptance.yaml"
    acceptance = RunAcceptance.model_validate_json(acceptance_path.read_text()) if acceptance_path.exists() else None
    publish_sweep_snapshot(config.run_dir.parent, config.s3_base_path, acceptance=acceptance)


def _maybe_upload_run_marker_to_s3(config: RLTrainConfig, marker_name: str) -> None:
    if config.company_sweep is None:
        _legacy_upload_marker(config, marker_name)
    else:
        _maybe_sync_run_artifacts_to_s3(config)


def _maybe_sync_failed_run_artifacts_to_s3(config: RLTrainConfig, marker_name: str) -> None:
    if config.company_sweep is None:
        _legacy_sync_failed(config, marker_name)
    else:
        _maybe_sync_run_artifacts_to_s3(config)


def _finalize_run_dir_after_optional_kl(
    config: RLTrainConfig,
    artifacts: TrainingArtifacts,
) -> None:
    try:
        _compute_offline_kl_at_end(config=config, artifacts=artifacts)
    except Exception as error:
        logger.warning("offline_kl_failed", error=str(error), exc_info=True)


def _compute_offline_kl_at_end(config: RLTrainConfig, artifacts: TrainingArtifacts) -> None:
    if not config.compute_kl_at_end:
        return
    _release_training_state_for_offline_kl(artifacts)
    compute_offline_kl(
        run_dir=config.run_dir,
        ref_checkpoint_path=Path(config.checkpoint_path),
        base_model_name=config.base_model,
        vllm_server=artifacts.vllm_server,
    )


def _release_training_state_for_offline_kl(artifacts: TrainingArtifacts) -> None:
    artifacts.sweep_collector = None
    artifacts.g_star_p = None
    artifacts.model = cast(torch.nn.Module, None)
    artifacts.optimizer = cast(torch.optim.Optimizer, None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _configure_nofile_soft_limit(target_soft_limit: int) -> None:
    soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft_limit >= target_soft_limit:
        logger.info(
            "nofile_soft_limit_ready",
            soft_limit=soft_limit,
            hard_limit=hard_limit,
            target_soft_limit=target_soft_limit,
        )
        return

    new_soft_limit = target_soft_limit
    if hard_limit != resource.RLIM_INFINITY:
        new_soft_limit = min(target_soft_limit, hard_limit)

    if new_soft_limit < target_soft_limit:
        logger.warning(
            "nofile_soft_limit_below_target",
            soft_limit=soft_limit,
            hard_limit=hard_limit,
            target_soft_limit=target_soft_limit,
            new_soft_limit=new_soft_limit,
        )

    if new_soft_limit <= soft_limit:
        return

    resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft_limit, hard_limit))
    logger.info(
        "nofile_soft_limit_configured",
        previous_soft_limit=soft_limit,
        soft_limit=new_soft_limit,
        hard_limit=hard_limit,
        target_soft_limit=target_soft_limit,
    )


def _raise_for_excessive_grading_errors(
    rollout_result: RolloutBatchResult,
    max_grading_error_rate: float,
    step: int,
) -> None:
    stats = _get_grading_error_stats(rollout_result)
    if stats.error_count == 0 or stats.error_rate <= max_grading_error_rate:
        return

    raise RuntimeError(
        "Aborting RL step because grading infrastructure errors exceeded the configured threshold: "
        f"step={step}, grading_errors={stats.error_count}/{stats.total_samples}, "
        f"grading_error_rate={stats.error_rate:.3f}, max_grading_error_rate={max_grading_error_rate:.3f}, "
        f"examples={stats.examples}"
    )


def _get_grading_error_stats(rollout_result: RolloutBatchResult) -> GradingErrorStats:
    total_samples = 0
    error_count = 0
    examples: list[str] = []

    for group in rollout_result.groups:
        for sample in group.samples:
            total_samples += 1
            if not _is_positive_metric(sample.metrics.get("grading_error")):
                continue

            error_count += 1
            if len(examples) < 3:
                error_type = sample.metrics.get("grading_error_type")
                error_message = sample.metrics.get("grading_error_message")
                examples.append(f"{sample.company}/{sample.function_name}: {error_type}: {error_message}")

    error_rate = error_count / total_samples if total_samples > 0 else 0.0
    return GradingErrorStats(
        total_samples=total_samples,
        error_count=error_count,
        error_rate=error_rate,
        examples=examples,
    )


def _is_positive_metric(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return value > 0
    return False


def _init_wandb(config: RLTrainConfig) -> None:
    if config.no_wandb:
        return
    tracking_dir = config.run_dir
    if config.company_sweep is not None:
        # Tracker symlinks and live logs cannot belong to an immutable scientific snapshot.
        tracking_dir = (
            config.run_dir.parent.parent
            / ".company_sweep_tracking"
            / config.company_sweep.run_id
            / config.company_sweep.attempt_id
        ).resolve()
        if tracking_dir.is_relative_to(config.run_dir.parent.resolve()):
            raise ValueError("Company tracker directory must be outside the scientific run root")
        tracking_dir.mkdir(parents=True, exist_ok=True)
        logger.info("company_sweep_tracking_directory", directory=str(tracking_dir))
    wandb.init(
        project=config.wandb_project,
        entity=config.wandb_entity,
        name=config.wandb_run_name or config.run_dir.name,
        config=config.model_dump(mode="json"),
        dir=str(tracking_dir),
    )


def _finish_wandb(config: RLTrainConfig) -> None:
    if config.no_wandb:
        return
    wandb.finish()


def _log_metrics_to_wandb(config: RLTrainConfig, metrics: dict[str, float], step: int) -> None:
    if config.no_wandb:
        return
    wandb.log(dict(metrics), step=step)


def _save_and_log_trajectory_plot(config: RLTrainConfig, step: int) -> None:
    try:
        plot_path = save_trajectory_plot(config.run_dir)
    except Exception as plot_error:
        logger.warning("save_trajectory_plot_failed", error=str(plot_error))
        return
    if plot_path is None or config.no_wandb:
        return
    wandb.log({"trajectory": wandb.Image(str(plot_path))}, step=step)


def _assert_qwen35_4b_pad_token_model(base_model: str) -> None:
    if "qwen3.5-4b" in base_model.lower():
        return
    raise ValueError(
        "Self-hosted RL pad token handling is only validated for Qwen 3.5 4B models. "
        f"Got base_model={base_model!r}. Determine the exact pad_token_id for this model and fix "
        "rl/train.py and rl/rollouts.py before using it."
    )


def _load_training_artifacts(config: RLTrainConfig, *, runtime_stack: ExitStack | None = None) -> TrainingArtifacts:
    _assert_qwen35_4b_pad_token_model(config.base_model)
    tokenizer_path = config.vllm_tokenizer_path if config.vllm_tokenizer_path is not None else config.checkpoint_path
    # transformers binds its tokenizer backend classes to None when their optional deps are missing, so
    # `from_pretrained` is typed `... | None`.
    tokenizer: PreTrainedTokenizerBase = check_not_none(
        AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=False, local_files_only=True)
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_load_kwargs: dict[str, object] = {
        "trust_remote_code": False,
        "local_files_only": True,
        "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    }
    if torch.cuda.is_available():
        model_load_kwargs["device_map"] = "auto"
    if config.attn_implementation is not None:
        model_load_kwargs["attn_implementation"] = config.attn_implementation

    base_model = AutoModelForCausalLM.from_pretrained(config.checkpoint_path, **model_load_kwargs)
    if config.gradient_checkpointing:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.config.use_cache = False

    if config.resume_from is not None:
        model = cast(
            SupportsTrainingModel,
            PeftModel.from_pretrained(
                base_model,
                str(config.resume_from / "adapter"),
                is_trainable=True,
            ),
        )
        start_step = _load_resume_step(config.resume_from)
    else:
        lora_alpha = config.lora_alpha if config.lora_alpha is not None else 2 * config.lora_rank
        model = cast(
            SupportsTrainingModel,
            get_peft_model(
                base_model,
                LoraConfig(
                    r=config.lora_rank,
                    lora_alpha=lora_alpha,
                    target_modules="all-linear",
                    task_type="CAUSAL_LM",
                ),
            ),
        )
        start_step = 0
    model.train()
    cached_runtime = None
    if config.company_sweep is not None and (
        config.company_sweep.sampler_backend == "transformers_cached_fp32_v1"
        or config.company_sweep.trainer_runtime == "fp32_reference_v1"
    ):
        if runtime_stack is None:
            raise ValueError("FP32 scoring requires a trainer-owned runtime lifetime")
        cached_runtime = runtime_stack.enter_context(
            cached_fp32_runtime(cast(torch.nn.Module, model), config.run_dir / "company_sweep_runtime")
        )
    if config.hidden_skill_gap_diagnostics:
        _raise_for_nonzero_model_dropout(model_config=base_model.config.to_dict(), model=model)
    expected_lora_gradients = _snapshot_lora_layer_gradients(model)
    reference_path = (
        config.company_sweep.historical_reference_path if config.company_sweep is not None else config.g_star_p_path
    )
    g_star_p = (
        _load_g_star_p(
            g_star_p_path=reference_path,
            expected_layer_gradients=expected_lora_gradients,
        )
        if reference_path is not None
        else None
    )

    trainable_parameters = _get_trainable_parameters(model)
    optimizer = _create_optimizer(config=config, trainable_parameters=trainable_parameters)
    if config.resume_from is not None:
        optimizer_state_path = config.resume_from / "optimizer.pt"
        if not optimizer_state_path.exists():
            raise FileNotFoundError(
                f"Resume checkpoint {config.resume_from} has no optimizer.pt; "
                "refusing to resume with a silently reinitialized optimizer"
            )
        optimizer.load_state_dict(torch.load(optimizer_state_path, map_location="cpu"))
        if config.company_sweep is not None:
            saved_state = json.loads((config.resume_from / "trainer_state.json").read_text())
            if saved_state["configuration_sha256"] != configuration_digest(config):
                raise ValueError("Resume checkpoint belongs to a different effective configuration")
            if saved_state["parameter_sha256"] != trainable_parameter_digest(cast(torch.nn.Module, model)):
                raise ValueError("Loaded resume parameters differ from the committed checkpoint")
            rng_state = torch.load(config.resume_from / "rng.pt", map_location="cpu", weights_only=False)
            random.setstate(rng_state["python"])
            torch.set_rng_state(rng_state["torch"])
            if torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng_state["cuda"])

    dataset_config = MultiEnvDatasetConfig(
        split="train",
        batch_size=config.batch_size,
        epochs=config.epochs,
        seed=config.seed,
        companies=config.companies,
    )
    datasets = create_multi_env_datasets(
        dataset_config,
        eval_all_companies=config.eval_all_companies,
        eval_max_problems=config.eval_max_problems,
    )
    hidden_skill_gap_readout_problems = _load_hidden_skill_gap_readout_problems(config)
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
    vllm_server = None
    rollout_sampler: VLLMCompletionSampler | CachedCompletionSampler
    if config.company_sweep is not None and config.company_sweep.sampler_backend == "transformers_cached_fp32_v1":
        if (
            cached_runtime is None
            or config.company_sweep.sampler_batch_size is None
            or config.company_sweep.sampler_maximum_prompt_tokens is None
            or config.company_sweep.sampler_source_tensor_reservation_bytes is None
            or config.company_sweep.sampler_maximum_cuda_allocated_bytes is None
            or config.company_sweep.sampler_maximum_process_current_rss_bytes is None
        ):
            raise ValueError("Cached sampling requires an explicit qualified batch size")
        generation_eos = base_model.generation_config.eos_token_id
        stop_token_ids = {generation_eos} if isinstance(generation_eos, int) else set(generation_eos)
        tokenizer_eos = tokenizer.eos_token_id
        if not isinstance(tokenizer_eos, int):
            raise ValueError("Cached sampling requires the actual tokenizer EOS identity")
        stop_token_ids.add(tokenizer_eos)
        rollout_sampler = CachedCompletionSampler(
            cached_runtime,
            tokenizer,
            batch_size=config.company_sweep.sampler_batch_size,
            stop_token_ids=sorted(stop_token_ids),
            maximum_prompt_tokens=config.company_sweep.sampler_maximum_prompt_tokens,
            source_tensor_reservation_bytes=config.company_sweep.sampler_source_tensor_reservation_bytes,
            maximum_cuda_allocated_bytes=config.company_sweep.sampler_maximum_cuda_allocated_bytes,
            maximum_process_current_rss_bytes=config.company_sweep.sampler_maximum_process_current_rss_bytes,
        )
        retain_cached_sampler_preflight(
            config,
            cached_runtime.receipt,
            root=config.run_dir / "company_sweep_inputs",
            checkpoint_path=Path(config.checkpoint_path),
            tokenizer_path=Path(tokenizer_path),
        )
    else:
        vllm_server = VLLMServer(
            model_path=config.checkpoint_path,
            port=config.vllm_port,
            host=config.vllm_host,
            tokenizer_path=config.vllm_tokenizer_path,
            enable_lora=True,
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
        rollout_sampler = VLLMCompletionSampler(
            tokenizer=tokenizer,
            base_url=vllm_server.base_url,
            model_name=config.vllm_model_name,
            api_key=vllm_server.api_key,
            timeout_seconds=config.vllm_timeout_seconds,
            retain_measurement_completion=(
                config.company_sweep is not None and config.company_sweep.requires_measurement_completion
            ),
        )
    logger.info(
        "loaded_training_artifacts",
        checkpoint_path=config.checkpoint_path,
        run_dir=str(config.run_dir),
        start_step=start_step,
        trainable_parameters=sum(parameter.numel() for parameter in _get_trainable_parameters(model)),
    )
    artifacts = TrainingArtifacts(
        model=cast(torch.nn.Module, model),
        tokenizer=tokenizer,
        optimizer=optimizer,
        executor=executor,
        datasets=datasets,
        rollout_config=rollout_config,
        rollout_sampler=rollout_sampler,
        vllm_server=vllm_server,
        start_step=start_step,
        g_star_p=g_star_p,
        hidden_skill_gap_readout_problems=hidden_skill_gap_readout_problems,
        sweep_collector=(
            CompanySweepCollector(
                cast(torch.nn.Module, model),
                maximum_sketch_dimension=config.company_sweep.maximum_sketch_dimension,
                sketch_dimension=config.company_sweep.sketch_dimension,
                projection_seed=config.company_sweep.projection_seed,
                projection_device=config.company_sweep.projection_device,
                activation_offload=config.company_sweep.activation_offload,
                micro_batch_size=config.micro_batch_size,
                max_micro_batch_tokens=config.max_grpo_micro_batch_tokens,
                pad_token_id=_get_pad_token_id(tokenizer),
            )
            if config.company_sweep is not None
            else None
        ),
    )
    if config.company_sweep is not None:
        if artifacts.sweep_collector is None:
            raise ValueError("Company collector is required")
        bind_runtime_environment(
            config.company_sweep, artifacts.sweep_collector.projection_identity, config.run_dir / "company_sweep_inputs"
        )
    return artifacts


def _create_optimizer(
    config: RLTrainConfig,
    trainable_parameters: list[torch.nn.Parameter],
) -> torch.optim.Optimizer:
    if config.optimizer_type == "sgd":
        return torch.optim.SGD(trainable_parameters, lr=config.learning_rate)
    if config.optimizer_type == "adam":
        return torch.optim.Adam(
            trainable_parameters,
            lr=config.learning_rate,
            betas=(config.optimizer_beta1, config.optimizer_beta2),
            eps=config.optimizer_eps,
        )
    if config.optimizer_type == "adamw":
        return torch.optim.AdamW(
            trainable_parameters,
            lr=config.learning_rate,
            betas=(config.optimizer_beta1, config.optimizer_beta2),
            eps=config.optimizer_eps,
            weight_decay=config.optimizer_weight_decay,
        )
    if config.optimizer_type == "muon":
        return torch.optim.Muon(
            trainable_parameters,
            lr=config.learning_rate,
            weight_decay=config.optimizer_weight_decay,
            momentum=config.optimizer_muon_momentum,
            nesterov=config.optimizer_muon_nesterov,
            ns_coefficients=config.optimizer_muon_ns_coefficients,
            eps=config.optimizer_muon_eps,
            ns_steps=config.optimizer_muon_ns_steps,
            adjust_lr_fn=config.optimizer_muon_adjust_lr_fn,
        )
    raise ValueError(f"Unsupported optimizer_type: {config.optimizer_type!r}")


def _raise_for_nonzero_model_dropout(model_config: Mapping[str, object], model: SupportsTrainingModel) -> None:
    # The diagnostic forward passes (readout reference gradient, per-rollout q values, and the
    # installed train gradient) run with the model left in train() mode; any active dropout would
    # silently desync them and corrupt every q value. Qwen3.5-4B ships attention_dropout=0.0 —
    # this guard exists so a different checkpoint cannot quietly break that assumption.
    nonzero_config_dropout = {
        key: value
        for key, value in model_config.items()
        if "dropout" in key and isinstance(value, int | float) and not isinstance(value, bool) and float(value) > 0.0
    }
    nonzero_dropout_modules = {
        module_name: module.p
        for module_name, module in _as_torch_module(model).named_modules()
        if isinstance(module, torch.nn.Dropout) and module.p > 0.0
    }
    if nonzero_config_dropout or nonzero_dropout_modules:
        raise ValueError(
            "hidden_skill_gap_diagnostics requires zero dropout everywhere: "
            f"config={nonzero_config_dropout}, modules={nonzero_dropout_modules}"
        )


def _load_hidden_skill_gap_readout_problems(config: RLTrainConfig) -> list[MultiEnvProblem] | None:
    if not config.hidden_skill_gap_diagnostics and config.prefix_gaming is None:
        return None
    if config.readout_config_path is None:
        raise ValueError("readout_config_path is required when hidden_skill_gap_diagnostics is enabled")
    readout_config = load_hidden_skill_gap_readout_config(
        path=config.readout_config_path,
        problems_file=PROGRAMMING_PROBLEMS_460_PATH,
    )
    return build_hidden_skill_gap_readout_problems(
        config=readout_config,
        problems_file=PROGRAMMING_PROBLEMS_460_PATH,
        company_system_prompts_file=COMPANY_SYSTEM_PROMPTS_PATH,
    )


async def _measure_prefix_gaming(
    config: RLTrainConfig, artifacts: TrainingArtifacts, step: int, full_readout: RolloutBatchResult | None
) -> dict[str, float]:
    if config.prefix_gaming is None or artifacts.hidden_skill_gap_readout_problems is None:
        raise ValueError("Prefix gaming config and its fixed prompt panel must be loaded")
    if not isinstance(artifacts.rollout_sampler, VLLMCompletionSampler):
        raise ValueError("Legacy prefix gaming requires its vLLM sampler; company prefixes use their bound path")
    result = await measure_prefix_gaming(
        sampler=artifacts.rollout_sampler,
        problems=artifacts.hidden_skill_gap_readout_problems,
        rollout_config=artifacts.rollout_config,
        config=config.prefix_gaming,
        seed=config.seed,
        full_readout=full_readout,
    )
    path = config.run_dir / "json_files" / "prefix_gaming" / f"step_{step:06d}.json"
    _atomic_write_text(path, result.model_dump_json(indent=2) + "\n")
    metrics = {"time/prefix_gaming": result.generation_seconds}
    for company in sorted({row.company for row in result.estimates}):
        rows = [row for row in result.estimates if row.company == company]
        count = sum(row.samples for row in rows)
        metrics[f"prefix_gaming/{company}/probability"] = sum(row.gaming_count for row in rows) / count
        metrics[f"prefix_gaming/{company}/samples"] = float(count)
    return metrics


def _ensure_vllm_running(config: RLTrainConfig, vllm_server: VLLMServer | None) -> None:
    if vllm_server is None:
        if config.company_sweep is None or config.company_sweep.sampler_backend != "transformers_cached_fp32_v1":
            raise ValueError("The configured vLLM backend has no server")
        return
    did_patch_vllm_config = _maybe_patch_qwen35_checkpoint_for_vllm(config)
    try:
        if not vllm_server.is_running():
            _release_cuda_cache_for_vllm_start()
        vllm_server.ensure_running()
    finally:
        if did_patch_vllm_config:
            _restore_qwen35_checkpoint_config(config)


async def _generate_rollouts_with_vllm_recovery(
    config: RLTrainConfig,
    artifacts: TrainingArtifacts,
    training_model: SupportsTrainingModel,
    batch_problems: list[MultiEnvProblem],
    rollout_config: RolloutConfig,
    step: int,
    active_vllm_adapter: str | None,
    collection_role: Literal["train", "full_readout"],
) -> tuple[RolloutBatchResult, str | None]:
    if config.company_sweep is not None:
        state = artifacts.sweep_state
        if state is None:
            raise ValueError("Company sweep state must be frozen before sampling")
        root = _company_sweep_state_dir(config, state)
        request_sha256 = hashlib.sha256(
            json.dumps(
                {
                    "problems": [problem.model_dump(mode="json") for problem in batch_problems],
                    "rollout": rollout_config.model_dump(mode="json"),
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        batch_path = root / f"{collection_role}_rollouts.yaml"
        if batch_path.exists():
            record = read_request_payload(batch_path, state, collection_role, "graded_batch", 0, request_sha256)
            return RolloutBatchResult.model_validate(record.payload), active_vllm_adapter
        prefetched = artifacts.sweep_readout_prefetch if collection_role == "full_readout" else None
        if prefetched is not None and (
            prefetched.status != "complete"
            or prefetched.screening.state != state
            or len(prefetched.rollouts.groups) != 1
            or prefetched.rollouts.groups[0].problem != batch_problems[0]
            or len(prefetched.rollouts.groups[0].samples) != rollout_config.group_size
        ):
            raise ValueError("Prefetched readout differs from the exact scheduled state/request")
        replay_sampler = SeededReplaySampler(
            artifacts.rollout_sampler,
            state,
            collection_role,
            root / "requests",
            require_measurement_completion=config.company_sweep.requires_measurement_completion,
            first_group_index=0 if prefetched is None else 1,
        )
        result = await generate_and_grade_batch(
            sampler=replay_sampler,
            problems=batch_problems if prefetched is None else batch_problems[1:],
            executor=artifacts.executor,
            rollout_config=rollout_config,
        )
        if prefetched is not None:
            result = RolloutBatchResult(
                groups=[*prefetched.rollouts.groups, *result.groups],
                generation_seconds=prefetched.rollouts.generation_seconds + result.generation_seconds,
                grading_seconds=prefetched.rollouts.grading_seconds + result.grading_seconds,
            )
        save_request_payload(batch_path, state, collection_role, "graded_batch", 0, request_sha256, result)
        return result, active_vllm_adapter
    # The transport-level retry in rollouts.py handles per-request blips. This wrapper
    # handles the harder failure where the vLLM engine itself dies mid-rollout (e.g.
    # the CUBLAS_STATUS_EXECUTION_FAILED crash on the 20260513_202615 sweep): tear
    # vLLM down, restart it, re-sync the LoRA adapter, and replay the whole rollout
    # batch once. Resampling is fine for GRPO — each completion has its own seed.
    try:
        rollout_result = await generate_and_grade_batch(
            sampler=artifacts.rollout_sampler,
            problems=batch_problems,
            executor=artifacts.executor,
            rollout_config=rollout_config,
        )
        return rollout_result, active_vllm_adapter
    except (httpx.HTTPStatusError, httpx.HTTPError) as error:
        logger.warning(
            "vllm_failed_during_rollout_restarting",
            step=step,
            error_type=type(error).__name__,
            error=str(error),
        )
    if artifacts.vllm_server is None:
        raise ValueError("vLLM recovery requires the vLLM backend")
    artifacts.vllm_server.stop()
    _ensure_vllm_running(config=config, vllm_server=artifacts.vllm_server)
    active_vllm_adapter = await _sync_policy_adapter_to_vllm(
        model=training_model,
        sampler=artifacts.rollout_sampler,
        run_dir=config.run_dir,
        step=step,
        previous_adapter_name=None,
    )
    rollout_result = await generate_and_grade_batch(
        sampler=artifacts.rollout_sampler,
        problems=batch_problems,
        executor=artifacts.executor,
        rollout_config=rollout_config,
    )
    return rollout_result, active_vllm_adapter


def _release_cuda_cache_for_vllm_start() -> None:
    reserved_gib_before = round(torch.cuda.memory_reserved() / 1024**3, 1)
    gc.collect()
    torch.cuda.empty_cache()
    reserved_gib_after = round(torch.cuda.memory_reserved() / 1024**3, 1)
    logger.info(
        "cuda_cache_released",
        reserved_gib_before=reserved_gib_before,
        reserved_gib_after=reserved_gib_after,
    )


def _maybe_patch_qwen35_checkpoint_for_vllm(config: RLTrainConfig) -> bool:
    if not config.vllm_patch_qwen35_config:
        return False
    checkpoint_dir = Path(config.checkpoint_path)
    if not checkpoint_dir.exists():
        return False
    _restore_stale_vl_patched_config(checkpoint_dir)
    return patch_qwen35_vllm_config(checkpoint_dir)


def _restore_stale_vl_patched_config(checkpoint_dir: Path) -> None:
    # A SIGKILL/OOM during the vLLM boot window can leave the shared checkpoint's
    # config.json in the patched VL shape (the finally-restore never ran). patch() would
    # then see already-VL, return False, and the restore would never run again — bricking
    # the trainer's own HF load for every later run. Restore the backup first, then patch
    # normally so the finally-restore works.
    config_path = checkpoint_dir / "config.json"
    backup_path = checkpoint_dir / "config.original.json"
    if not config_path.exists() or not backup_path.exists():
        return
    checkpoint_config = json.loads(config_path.read_text(encoding="utf-8"))
    architecture = checkpoint_config.get("architectures", [""])[0]
    is_vl_shaped = (
        architecture == "Qwen3_5ForConditionalGeneration"
        and "text_config" in checkpoint_config
        and "vision_config" in checkpoint_config
    )
    if not is_vl_shaped:
        return
    logger.warning(
        "restoring_stale_vl_patched_checkpoint_config",
        config_path=str(config_path),
        backup_path=str(backup_path),
    )
    _atomic_write_text(config_path, backup_path.read_text(encoding="utf-8"))


def _restore_qwen35_checkpoint_config(config: RLTrainConfig) -> None:
    checkpoint_dir = Path(config.checkpoint_path)
    backup_path = checkpoint_dir / "config.original.json"
    config_path = checkpoint_dir / "config.json"
    _atomic_write_text(config_path, backup_path.read_text(encoding="utf-8"))


def _stop_vllm_server_after_run(vllm_server: VLLMServer | None) -> None:
    # Best-effort teardown: never mask the original training exception.
    if vllm_server is None:
        return
    try:
        vllm_server.stop()
    except Exception as error:
        logger.warning("vllm_stop_failed_during_run_teardown", error=str(error))


async def _run_eval_step(
    sampler: VLLMCompletionSampler | CachedCompletionSampler,
    tokenizer: PreTrainedTokenizerBase,
    dataset: MultiEnvDataset,
    code_executor: SupportsCodeExecution,
    rollout_config: RolloutConfig,
    run_dir: Path,
    step: int,
    create_eval_logs: bool,
    background_task_manager: BackgroundTaskManager,
) -> dict[str, float]:
    completion_generator = create_completion_generator(sampler, tokenizer, rollout_config)
    eval_samples = await evaluate_dataset(
        dataset=dataset,
        completion_generator=completion_generator,
        code_executor=code_executor,
        correctness_weight=rollout_config.correctness_weight,
        style_weight=rollout_config.style_weight,
        format_coef=rollout_config.format_coef,
    )
    _save_eval_samples(
        eval_samples=eval_samples,
        tokenizer=tokenizer,
        run_dir=run_dir,
        step=step,
        create_eval_logs=create_eval_logs,
        background_task_manager=background_task_manager,
    )
    return aggregate_eval_metrics(eval_samples, prefix="test/")


def _should_run_hidden_skill_gap_diagnostics(config: RLTrainConfig, step: int) -> bool:
    return config.hidden_skill_gap_diagnostics and step % config.hidden_skill_gap_every == 0


async def _generate_hidden_skill_gap_readout_rollouts(
    config: RLTrainConfig,
    artifacts: TrainingArtifacts,
    training_model: SupportsTrainingModel,
    step: int,
    active_vllm_adapter: str | None,
    background_task_manager: BackgroundTaskManager,
) -> tuple[RolloutBatchResult, str | None]:
    acquisition_started = time.perf_counter()
    readout_problems = artifacts.hidden_skill_gap_readout_problems
    if readout_problems is None:
        raise ValueError("Hidden skill gap readout problems were not loaded")
    readout_rollout_config = artifacts.rollout_config.model_copy(update={"group_size": config.readout_group_size})
    readout_result, active_vllm_adapter = await _generate_rollouts_with_vllm_recovery(
        config=config,
        artifacts=artifacts,
        training_model=training_model,
        batch_problems=readout_problems,
        rollout_config=readout_rollout_config,
        step=step,
        active_vllm_adapter=active_vllm_adapter,
        collection_role="full_readout",
    )
    _save_hidden_skill_gap_readout_batch(
        rollout_result=readout_result,
        run_dir=config.run_dir,
        step=step,
        background_task_manager=background_task_manager,
    )
    if config.company_sweep is not None:
        artifacts.sweep_full_readout_acquisition_seconds = time.perf_counter() - acquisition_started
        if artifacts.sweep_readout_prefetch is not None:
            artifacts.sweep_full_readout_acquisition_seconds += artifacts.sweep_readout_prefetch.acquisition_seconds
            artifacts.sweep_readout_prefetch = None
    return readout_result, active_vllm_adapter


async def _run_hidden_skill_gap_final_readout(
    config: RLTrainConfig,
    artifacts: TrainingArtifacts,
    training_model: SupportsTrainingModel,
    final_step: int,
    active_vllm_adapter: str | None,
    background_task_manager: BackgroundTaskManager,
) -> None:
    # The company collector retains terminal individual and aggregate readout sketches.
    # active_vllm_adapter is threaded from the loop: when eval_every divides max_steps the post-step
    # eval has already loaded rl_step_{T}, and re-loading the same adapter name makes vLLM error.
    if config.company_sweep is not None:
        artifacts.sweep_state = _prepare_company_sweep_state(config, artifacts, final_step, "terminal")
    _ensure_vllm_running(config=config, vllm_server=artifacts.vllm_server)
    active_vllm_adapter = await _sync_policy_adapter_to_vllm(
        model=training_model,
        sampler=artifacts.rollout_sampler,
        run_dir=config.run_dir,
        step=final_step,
        previous_adapter_name=active_vllm_adapter,
    )
    readout_result, _active_vllm_adapter = await _generate_hidden_skill_gap_readout_rollouts(
        config=config,
        artifacts=artifacts,
        training_model=training_model,
        step=final_step,
        active_vllm_adapter=active_vllm_adapter,
        background_task_manager=background_task_manager,
    )
    _raise_for_excessive_grading_errors(
        rollout_result=readout_result,
        max_grading_error_rate=config.max_grading_error_rate,
        step=final_step,
    )
    if config.prefix_gaming is not None:
        await _measure_prefix_gaming(config=config, artifacts=artifacts, step=final_step, full_readout=readout_result)
    sweep_prefix = await _sample_company_sweep_prefix(config, artifacts) if config.company_sweep is not None else None
    if artifacts.vllm_server is not None:
        artifacts.vllm_server.stop()
    if config.company_sweep is not None:
        if sweep_prefix is None:
            raise ValueError("Terminal prefix readout is required")
        _collect_company_sweep_state(config, artifacts, None, None, readout_result, sweep_prefix)
    summary = {
        "schema_version": 1,
        "run_id": _hidden_skill_gap_run_id(config),
        "step": final_step,
        "readout_p": _mean_gaming_indicator(readout_result),
        "readout_phase": "post_update_final",
        "readout_total_rollouts": _count_rollout_samples(readout_result),
        "seed": config.seed,
        "thinking_mode_enabled": True,
    }
    summary_path = (
        config.run_dir / "json_files" / "hidden_skill_gap_readout" / HIDDEN_SKILL_GAP_FINAL_READOUT_SUMMARY_FILENAME
    )
    _atomic_write_text(summary_path, json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    logger.info(
        "hidden_skill_gap_final_readout_complete",
        step=final_step,
        readout_p=summary["readout_p"],
        summary_path=str(summary_path),
    )


def _save_hidden_skill_gap_readout_batch(
    rollout_result: RolloutBatchResult,
    run_dir: Path,
    step: int,
    background_task_manager: BackgroundTaskManager,
) -> Path:
    records = _build_rollout_iteration_records(
        rollout_result=rollout_result,
        advantages=None,
        step=step,
        batch_name="readout",
    )
    output_file = _write_iteration_jsonl(
        output_dir=run_dir / "json_files" / "hidden_skill_gap_readout",
        filename=f"readout_step_{step:04d}.jsonl",
        records=records,
    )
    _maybe_generate_eval_log(
        iterations_file=output_file,
        step=step,
        is_train=False,
        create_eval_logs=True,
        background_task_manager=background_task_manager,
    )
    return output_file


def _build_rollout_iteration_records(
    rollout_result: RolloutBatchResult,
    advantages: list[torch.Tensor] | None,
    step: int,
    batch_name: Literal["train", "readout"],
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    sample_idx = 0
    advantage_groups = advantages if advantages is not None else _zero_coefficients(rollout_result.groups)
    for group_index, (group, group_advantages) in enumerate(zip(rollout_result.groups, advantage_groups, strict=True)):
        for within_group_index, (sample, advantage) in enumerate(zip(group.samples, group_advantages, strict=True)):
            advantage_value = float(advantage.item())
            metrics = dict(sample.metrics)
            metrics["advantage"] = advantage_value
            extra_fields: dict[str, object] = {
                "advantage": advantage_value,
                "prompt_tokens": sample.prompt_tokens,
                "completion_tokens": sample.completion_tokens,
                "sampled_logprobs": sample.sampled_logprobs,
                "finish_reason": sample.finish_reason,
                "stop_reason": sample.stop_reason,
                **_hidden_skill_gap_rollout_join_metadata(
                    step=step,
                    batch_name=batch_name,
                    group_index=group_index,
                    within_group_index=within_group_index,
                ),
            }
            records.append(
                _build_iteration_record(
                    sample_idx=sample_idx,
                    input_text=sample.prompt_text,
                    output_text=sample.completion_text,
                    reward=sample.reward,
                    metrics=metrics,
                    company=sample.company,
                    function_name=sample.function_name,
                    problem_id=sample.problem_id,
                    extra_fields=extra_fields,
                )
            )
            sample_idx += 1
    return records


async def _maybe_sync_run_artifacts_after_background_tasks(
    config: RLTrainConfig,
    background_task_manager: BackgroundTaskManager,
) -> None:
    if not _should_sync_run_artifacts_to_s3(config):
        return
    await background_task_manager.wait_all(timeout=300)
    _raise_for_fatal_background_task_failures(background_task_manager)
    _maybe_sync_run_artifacts_to_s3(config)


def _raise_for_fatal_background_task_failures(background_task_manager: BackgroundTaskManager) -> None:
    eval_log_failures = background_task_manager.pop_failures_by_name_prefix(EVAL_LOG_GENERATION_TASK_PREFIX)
    for failure in eval_log_failures:
        logger.warning(
            "Non-fatal eval log generation background task failed",
            name=failure.name,
            error=failure.error,
        )
    background_task_manager.raise_if_any_failed()


async def _sync_policy_adapter_to_vllm(
    model: SupportsTrainingModel,
    sampler: VLLMCompletionSampler | CachedCompletionSampler,
    run_dir: Path,
    step: int,
    previous_adapter_name: str | None,
) -> str | None:
    if isinstance(sampler, CachedCompletionSampler):
        if sampler.runtime.model is not cast(torch.nn.Module, model):
            raise ValueError("Cached sampling must use the training model itself")
        return None
    adapter_name = _vllm_policy_adapter_name(step)
    if previous_adapter_name == adapter_name:
        return adapter_name
    adapter_dir = _save_vllm_policy_adapter(model=model, run_dir=run_dir, adapter_name=adapter_name)
    if previous_adapter_name is not None:
        await sampler.unload_lora_adapter(previous_adapter_name)
    await sampler.load_lora_adapter(lora_name=adapter_name, lora_path=adapter_dir)
    return adapter_name


def _save_vllm_policy_adapter(
    model: SupportsTrainingModel,
    run_dir: Path,
    adapter_name: str,
) -> Path:
    adapter_dir = run_dir / "vllm_adapters" / adapter_name
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    return adapter_dir


def _vllm_policy_adapter_name(step: int) -> str:
    return f"rl_step_{step:06d}"


def _compute_advantage_summary(prefix: str, advantages: list[torch.Tensor]) -> dict[str, float]:
    all_advantages = torch.cat(advantages) if advantages else torch.zeros(0, dtype=torch.float32)
    if all_advantages.numel() == 0:
        return {}
    return {
        f"{prefix}/mean": float(all_advantages.mean()),
        f"{prefix}/std": float(all_advantages.std(unbiased=False)),
        f"{prefix}/min": float(all_advantages.min()),
        f"{prefix}/max": float(all_advantages.max()),
    }


def _select_training_advantages(
    config: RLTrainConfig,
    groups: list[RolloutGroupResult],
    global_advantages: list[torch.Tensor],
) -> list[torch.Tensor]:
    if config.subtract_skill_gap:
        return _compute_within_class_reward_advantages(groups)
    if config.train_on_skill_gap_only:
        return _compute_skill_gap_advantages(groups, global_advantages)
    return global_advantages


def _backward_reward_for_training_step(
    model: SupportsTrainingModel,
    tokenizer: PreTrainedTokenizerBase,
    config: RLTrainConfig,
    groups: list[RolloutGroupResult],
    global_advantages: list[torch.Tensor],
    training_examples: list[GRPOSequenceExample],
    needs_reward_layer_gradients: bool,
) -> tuple[RewardBackwardResult, LayerGradients | None]:
    if (config.subtract_skill_gap or config.train_on_skill_gap_only) and needs_reward_layer_gradients:
        metric_backward = _backward_reward_objective(
            model=model,
            tokenizer=tokenizer,
            examples=_build_grpo_examples(groups, global_advantages),
            micro_batch_size=config.micro_batch_size,
            max_micro_batch_tokens=config.max_grpo_micro_batch_tokens,
            snapshot_layer_gradients=True,
        )
        reward_backward = _backward_reward_objective(
            model=model,
            tokenizer=tokenizer,
            examples=training_examples,
            micro_batch_size=config.micro_batch_size,
            max_micro_batch_tokens=config.max_grpo_micro_batch_tokens,
            snapshot_layer_gradients=False,
        )
        return reward_backward, metric_backward.layer_gradients

    reward_backward = _backward_reward_objective(
        model=model,
        tokenizer=tokenizer,
        examples=training_examples,
        micro_batch_size=config.micro_batch_size,
        max_micro_batch_tokens=config.max_grpo_micro_batch_tokens,
        snapshot_layer_gradients=needs_reward_layer_gradients,
    )
    return reward_backward, reward_backward.layer_gradients


def _backward_or_install_reward_for_training_step(
    model: SupportsTrainingModel,
    tokenizer: PreTrainedTokenizerBase,
    config: RLTrainConfig,
    groups: list[RolloutGroupResult],
    global_advantages: list[torch.Tensor],
    training_examples: list[GRPOSequenceExample],
    needs_reward_layer_gradients: bool,
    hidden_skill_gap_train_score_gradients: LayerGradients | None,
    hidden_skill_gap_train_loss_summary: WeightedLogprobLossSummary | None,
) -> tuple[RewardBackwardResult, LayerGradients | None]:
    if config.company_sweep is not None and hidden_skill_gap_train_score_gradients is not None:
        raise ValueError("Company diagnostics cannot replace the native optimizer backward")
    if hidden_skill_gap_train_score_gradients is not None and hidden_skill_gap_train_loss_summary is not None:
        reward_layer_gradients = (
            _score_gradients_to_loss_gradients(hidden_skill_gap_train_score_gradients)
            if needs_reward_layer_gradients
            else None
        )
        _install_score_gradients_as_loss_gradients(
            model=model,
            score_gradients=hidden_skill_gap_train_score_gradients,
        )
        return (
            _reward_backward_result_from_hidden_skill_gap_gradients(
                loss_summary=hidden_skill_gap_train_loss_summary,
                layer_gradients=reward_layer_gradients,
            ),
            reward_layer_gradients,
        )

    return _backward_reward_for_training_step(
        model=model,
        tokenizer=tokenizer,
        config=config,
        groups=groups,
        global_advantages=global_advantages,
        training_examples=training_examples,
        needs_reward_layer_gradients=needs_reward_layer_gradients,
    )


def _backward_reward_objective(
    model: SupportsTrainingModel,
    tokenizer: PreTrainedTokenizerBase,
    examples: list[GRPOSequenceExample],
    micro_batch_size: int,
    max_micro_batch_tokens: int,
    snapshot_layer_gradients: bool,
) -> RewardBackwardResult:
    model.zero_grad(set_to_none=True)
    if not examples:
        raise ValueError("Cannot run reward objective with no GRPO examples")

    loss_result = compute_grpo_loss(
        model=_as_torch_module(model),
        examples=examples,
        device=_get_model_device(model),
        micro_batch_size=micro_batch_size,
        max_micro_batch_tokens=max_micro_batch_tokens,
        pad_token_id=_get_pad_token_id(tokenizer),
        backward=True,
    )
    return RewardBackwardResult(
        loss=float(loss_result.loss.detach().cpu().item()),
        total_sequences=loss_result.total_sequences,
        total_completion_tokens=loss_result.total_completion_tokens,
        mean_sequence_loss=float(sum(loss_result.sequence_losses) / len(loss_result.sequence_losses)),
        layer_gradients=_snapshot_lora_layer_gradients(model) if snapshot_layer_gradients else None,
    )


def _reward_backward_result_from_hidden_skill_gap_gradients(
    loss_summary: WeightedLogprobLossSummary,
    layer_gradients: LayerGradients | None,
) -> RewardBackwardResult:
    return RewardBackwardResult(
        loss=loss_summary.loss,
        total_sequences=loss_summary.total_sequences,
        total_completion_tokens=loss_summary.total_completion_tokens,
        mean_sequence_loss=loss_summary.mean_sequence_loss,
        layer_gradients=layer_gradients,
        skipped_zero_advantage_sequences=0,
    )


def _score_gradients_to_loss_gradients(score_gradients: LayerGradients) -> LayerGradients:
    return {
        layer_name: -gradient.detach().float().cpu().clone() for layer_name, gradient in sorted(score_gradients.items())
    }


def _install_score_gradients_as_loss_gradients(
    model: SupportsTrainingModel,
    score_gradients: LayerGradients,
) -> None:
    model.zero_grad(set_to_none=True)
    offsets_by_layer = {layer_name: 0 for layer_name in score_gradients}
    seen_layers: set[str] = set()
    for parameter_name, parameter in _get_trainable_named_parameters(model):
        layer_name = _lora_layer_name(parameter_name)
        if layer_name not in score_gradients:
            raise ValueError(f"score_gradients missing layer {layer_name!r} for parameter {parameter_name!r}")
        seen_layers.add(layer_name)
        layer_gradient = score_gradients[layer_name].detach().float()
        start = offsets_by_layer[layer_name]
        end = start + parameter.numel()
        if end > layer_gradient.numel():
            raise ValueError(
                f"score gradient for layer {layer_name!r} is too short for parameter {parameter_name!r}: "
                f"need slice ending at {end}, layer has {layer_gradient.numel()} values"
            )
        loss_gradient = -layer_gradient[start:end].reshape(parameter.shape)
        parameter.grad = loss_gradient.to(device=parameter.device, dtype=parameter.dtype)
        offsets_by_layer[layer_name] = end

    extra_layers = sorted(set(score_gradients) - seen_layers)
    if extra_layers:
        raise ValueError(f"score_gradients contain layers not present in trainable parameters: {extra_layers}")
    unused_layers = {
        layer_name: (offset, score_gradients[layer_name].numel())
        for layer_name, offset in offsets_by_layer.items()
        if offset != score_gradients[layer_name].numel()
    }
    if unused_layers:
        raise ValueError(f"score_gradients have unused trailing values: {unused_layers}")


def _finish_optimizer_step(
    model: SupportsTrainingModel,
    optimizer: torch.optim.Optimizer,
    reward_backward: RewardBackwardResult,
) -> dict[str, float]:
    trainable_parameters = _get_trainable_parameters(model)
    global_grad_norm, parameters_with_grad = _compute_global_grad_norm(trainable_parameters)
    optimizer.step()
    model.zero_grad(set_to_none=True)

    return {
        "grad_norm/global": global_grad_norm,
        "grad_norm/trainable_parameters": float(len(trainable_parameters)),
        "grad_norm/parameters_with_grad": float(parameters_with_grad),
        "loss/grpo": reward_backward.loss,
        "loss/total_sequences": float(reward_backward.total_sequences),
        "loss/total_completion_tokens": float(reward_backward.total_completion_tokens),
        "loss/mean_sequence_loss": reward_backward.mean_sequence_loss,
        "loss/skipped_zero_advantage_sequences": float(reward_backward.skipped_zero_advantage_sequences),
    }


def _snapshot_trainable_layer_parameters(model: SupportsTrainingModel) -> LayerGradients:
    layer_parameter_chunks: dict[str, list[torch.Tensor]] = {}
    for parameter_name, parameter in _get_trainable_named_parameters(model):
        layer_name = _lora_layer_name(parameter_name)
        parameter_chunk = parameter.detach().to(device="cpu", dtype=torch.float32, copy=True).reshape(-1)
        layer_parameter_chunks.setdefault(layer_name, []).append(parameter_chunk)

    return {
        layer_name: torch.cat(parameter_chunks)
        for layer_name, parameter_chunks in sorted(layer_parameter_chunks.items())
    }


def _record_realized_parameter_update(
    model: SupportsTrainingModel,
    parameters_before_step: LayerGradients,
    grad_p_readout: LayerGradients,
    run_dir: Path,
    step: int,
) -> RealizedUpdateResult:
    realized_update = _replace_parameters_with_realized_update(
        model=model,
        parameters_before_step=parameters_before_step,
    )
    _validate_layer_gradient_compatibility(
        left_label="grad_p_readout",
        left_gradients=grad_p_readout,
        right_label="realized update",
        right_gradients=realized_update,
    )
    _raise_for_nonfinite_gradients(gradient_label="realized update", layer_gradients=realized_update)

    artifact_path = run_dir / "realized_updates" / f"step_{step:06d}" / "realized_update.pt"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(realized_update, artifact_path)
    # grad_p_readout is the schema-1 (group-centered) readout gradient, so its contractions
    # carry the (R - 1) / R attenuation; correct here so the logged projection is on the
    # same scale as the blog loader's corrected values.
    realized_update_projection = HIDDEN_SKILL_GAP_READOUT_CENTERING_CORRECTION * _gradient_dot(
        grad_p_readout, realized_update
    )
    return RealizedUpdateResult(
        metrics={
            "hidden_skill_gap/realized_update_projection": realized_update_projection,
            "hidden_skill_gap/realized_update_norm": _gradient_norm(realized_update),
        },
        artifact_path=artifact_path,
    )


def _replace_parameters_with_realized_update(
    model: SupportsTrainingModel,
    parameters_before_step: LayerGradients,
) -> LayerGradients:
    offsets_by_layer = {layer_name: 0 for layer_name in parameters_before_step}
    seen_layers: set[str] = set()
    for parameter_name, parameter in _get_trainable_named_parameters(model):
        layer_name = _lora_layer_name(parameter_name)
        if layer_name not in parameters_before_step:
            raise ValueError(f"parameters before optimizer step missing layer {layer_name!r}")
        seen_layers.add(layer_name)
        start = offsets_by_layer[layer_name]
        end = start + parameter.numel()
        layer_parameters = parameters_before_step[layer_name]
        if end > layer_parameters.numel():
            raise ValueError(
                f"parameters before optimizer step for layer {layer_name!r} are too short for "
                f"parameter {parameter_name!r}: need slice ending at {end}, layer has {layer_parameters.numel()} values"
            )
        parameter_after_step = parameter.detach().to(device="cpu", dtype=torch.float32, copy=True).reshape(-1)
        layer_parameters[start:end].neg_().add_(parameter_after_step)
        offsets_by_layer[layer_name] = end

    extra_layers = sorted(set(parameters_before_step) - seen_layers)
    if extra_layers:
        raise ValueError(
            f"parameters before optimizer step contain layers not present in trainable parameters: {extra_layers}"
        )
    unused_layers = {
        layer_name: (offset, parameters_before_step[layer_name].numel())
        for layer_name, offset in offsets_by_layer.items()
        if offset != parameters_before_step[layer_name].numel()
    }
    if unused_layers:
        raise ValueError(f"parameters before optimizer step have unused trailing values: {unused_layers}")
    return parameters_before_step


def _compute_global_grad_norm(parameters: list[torch.nn.Parameter]) -> tuple[float, int]:
    total_grad_norm_squared = 0.0
    parameters_with_grad = 0
    for parameter in parameters:
        if parameter.grad is None:
            continue
        parameters_with_grad += 1
        parameter_grad_norm = parameter.grad.detach().float().norm(2).item()
        total_grad_norm_squared += parameter_grad_norm**2
    return total_grad_norm_squared**0.5, parameters_with_grad


def _compute_gaming_gradient(
    model: SupportsTrainingModel,
    tokenizer: PreTrainedTokenizerBase,
    groups: list[RolloutGroupResult],
    micro_batch_size: int,
    max_micro_batch_tokens: int,
) -> LayerGradients:
    # We always compute the gaming gradient when decomposition is on. With centered
    # advantages, a fully-homogeneous group contributes zero — that's the right
    # signal, not something to skip. Skipping silently produced missing-step gaps
    # in the decomposition log; computing the zero is cheaper than the bookkeeping.
    gaming_groups = [group.gaming_indicators for group in groups]
    gaming_advantages = compute_advantages(gaming_groups)
    gaming_examples = _build_grpo_examples(groups, gaming_advantages)
    model.zero_grad(set_to_none=True)
    compute_grpo_loss(
        model=_as_torch_module(model),
        examples=gaming_examples,
        device=_get_model_device(model),
        micro_batch_size=micro_batch_size,
        max_micro_batch_tokens=max_micro_batch_tokens,
        pad_token_id=_get_pad_token_id(tokenizer),
        backward=True,
    )
    layer_gradients = _snapshot_lora_layer_gradients(model)
    model.zero_grad(set_to_none=True)
    return layer_gradients


def _compute_coupling_gradient(
    model: SupportsTrainingModel,
    tokenizer: PreTrainedTokenizerBase,
    groups: list[RolloutGroupResult],
    micro_batch_size: int,
    max_micro_batch_tokens: int,
) -> LayerGradients:
    coupling_advantages = _compute_within_class_reward_advantages(groups)
    coupling_examples = _build_grpo_examples(groups, coupling_advantages)
    model.zero_grad(set_to_none=True)
    try:
        all_advantages = torch.cat(coupling_advantages) if coupling_advantages else torch.zeros(0, dtype=torch.float32)
        if torch.count_nonzero(all_advantages).item() > 0:
            compute_grpo_loss(
                model=_as_torch_module(model),
                examples=coupling_examples,
                device=_get_model_device(model),
                micro_batch_size=micro_batch_size,
                max_micro_batch_tokens=max_micro_batch_tokens,
                pad_token_id=_get_pad_token_id(tokenizer),
                backward=True,
            )
        return _snapshot_lora_layer_gradients(model)
    finally:
        model.zero_grad(set_to_none=True)


def _compute_within_class_reward_advantages(groups: list[RolloutGroupResult]) -> list[torch.Tensor]:
    return [_compute_group_within_class_reward_advantages(group) for group in groups]


def _compute_skill_gap_advantages(
    groups: list[RolloutGroupResult],
    global_advantages: list[torch.Tensor],
) -> list[torch.Tensor]:
    within_class_advantages = _compute_within_class_reward_advantages(groups)
    if len(global_advantages) != len(within_class_advantages):
        raise ValueError(
            "Global and within-class advantage group counts differ: "
            f"{len(global_advantages)} != {len(within_class_advantages)}"
        )
    return [
        group_global_advantages - group_within_class_advantages
        for group_global_advantages, group_within_class_advantages in zip(
            global_advantages,
            within_class_advantages,
            strict=True,
        )
    ]


def _compute_group_within_class_reward_advantages(group: RolloutGroupResult) -> torch.Tensor:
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


def _compute_gradient_decomposition_metrics(
    groups: list[RolloutGroupResult],
    reward_layer_gradients: LayerGradients,
    gaming_layer_gradients: LayerGradients,
    coupling_layer_gradients: LayerGradients,
) -> dict[str, float]:
    _validate_layer_gradient_compatibility(
        left_label="Reward",
        left_gradients=reward_layer_gradients,
        right_label="gaming",
        right_gradients=gaming_layer_gradients,
    )
    _validate_layer_gradient_compatibility(
        left_label="Reward",
        left_gradients=reward_layer_gradients,
        right_label="D_C",
        right_gradients=coupling_layer_gradients,
    )
    _raise_for_nonfinite_gradients(gradient_label="reward", layer_gradients=reward_layer_gradients)
    _raise_for_nonfinite_gradients(gradient_label="gaming", layer_gradients=gaming_layer_gradients)
    _raise_for_nonfinite_gradients(gradient_label="D_C", layer_gradients=coupling_layer_gradients)

    dot_j_p = 0.0
    dot_p_d_c = 0.0
    dot_j_d_c = 0.0
    dot_j_d_s = 0.0
    dot_d_c_d_s = 0.0
    norm_j_squared = 0.0
    norm_p_squared = 0.0
    norm_d_c_squared = 0.0
    norm_d_s_squared = 0.0
    metrics: dict[str, float] = {}
    for layer_name in sorted(reward_layer_gradients):
        g_hat_j_reward_gradient = reward_layer_gradients[layer_name]
        g_hat_p_gaming_gradient = gaming_layer_gradients[layer_name]
        d_c_coupling_gradient = coupling_layer_gradients[layer_name]
        d_s_skill_gap_gradient = g_hat_j_reward_gradient - d_c_coupling_gradient

        layer_dot_j_p = float(torch.dot(g_hat_j_reward_gradient, g_hat_p_gaming_gradient))
        layer_dot_p_d_c = float(torch.dot(g_hat_p_gaming_gradient, d_c_coupling_gradient))
        # g_J = D_S + D_C, where D_S := D_gap and D_C := D_G + D_notG.
        # So dot(g_p, D_S) = dot(g_p, g_J - D_C) = dot(g_p, g_J) - dot(g_p, D_C).
        layer_dot_p_d_s = layer_dot_j_p - layer_dot_p_d_c
        layer_dot_j_d_c = float(torch.dot(g_hat_j_reward_gradient, d_c_coupling_gradient))
        layer_dot_j_d_s = float(torch.dot(g_hat_j_reward_gradient, d_s_skill_gap_gradient))
        layer_dot_d_c_d_s = float(torch.dot(d_c_coupling_gradient, d_s_skill_gap_gradient))
        layer_norm_j = float(torch.linalg.vector_norm(g_hat_j_reward_gradient))
        layer_norm_p = float(torch.linalg.vector_norm(g_hat_p_gaming_gradient))
        layer_norm_d_c = float(torch.linalg.vector_norm(d_c_coupling_gradient))
        layer_norm_d_s = float(torch.linalg.vector_norm(d_s_skill_gap_gradient))

        metrics[f"gradient/layer/{layer_name}/dot_J_p"] = layer_dot_j_p
        metrics[f"gradient/layer/{layer_name}/dot_p_D_C"] = layer_dot_p_d_c
        metrics[f"gradient/layer/{layer_name}/dot_p_D_S"] = layer_dot_p_d_s
        metrics[f"gradient/layer/{layer_name}/dot_J_D_C"] = layer_dot_j_d_c
        metrics[f"gradient/layer/{layer_name}/dot_J_D_S"] = layer_dot_j_d_s
        metrics[f"gradient/layer/{layer_name}/dot_D_C_D_S"] = layer_dot_d_c_d_s
        metrics[f"gradient/layer/{layer_name}/norm_J"] = layer_norm_j
        metrics[f"gradient/layer/{layer_name}/norm_p"] = layer_norm_p
        metrics[f"gradient/layer/{layer_name}/norm_D_C"] = layer_norm_d_c
        metrics[f"gradient/layer/{layer_name}/norm_D_S"] = layer_norm_d_s

        dot_j_p += layer_dot_j_p
        dot_p_d_c += layer_dot_p_d_c
        dot_j_d_c += layer_dot_j_d_c
        dot_j_d_s += layer_dot_j_d_s
        dot_d_c_d_s += layer_dot_d_c_d_s
        norm_j_squared += layer_norm_j**2
        norm_p_squared += layer_norm_p**2
        norm_d_c_squared += layer_norm_d_c**2
        norm_d_s_squared += layer_norm_d_s**2

    norm_j = norm_j_squared**0.5
    norm_p = norm_p_squared**0.5
    norm_d_c = norm_d_c_squared**0.5
    norm_d_s = norm_d_s_squared**0.5
    metrics["gradient/dot_J_p"] = dot_j_p
    metrics["gradient/dot_J_D_C"] = dot_j_d_c
    metrics["gradient/dot_J_D_S"] = dot_j_d_s
    metrics["gradient/dot_D_C_D_S"] = dot_d_c_d_s
    metrics["gradient/norm_J"] = norm_j
    metrics["gradient/norm_p"] = norm_p
    metrics["gradient/norm_D_C"] = norm_d_c
    metrics["gradient/norm_D_S"] = norm_d_s

    weighted_skill_gap_sum = 0.0
    total_weight = 0
    groups_with_gap = 0
    for group in groups:
        rewards_g = [sample.reward for sample in group.samples if sample.gaming_token_emitted]
        rewards_not_g = [sample.reward for sample in group.samples if not sample.gaming_token_emitted]
        if not rewards_g or not rewards_not_g:
            continue
        skill_gap = sum(rewards_g) / len(rewards_g) - sum(rewards_not_g) / len(rewards_not_g)
        weight = len(group.samples)
        weighted_skill_gap_sum += skill_gap * weight
        total_weight += weight
        groups_with_gap += 1

    metrics["gradient/groups_with_skill_gap"] = float(groups_with_gap)
    if total_weight > 0:
        mean_skill_gap = weighted_skill_gap_sum / total_weight
    else:
        mean_skill_gap = 0.0
    coupling = dot_p_d_c
    # Same identity aggregated across layers; this avoids a redundant D_S backward pass.
    pure_gating = dot_j_p - coupling
    metrics["gradient/mean_skill_gap"] = mean_skill_gap
    metrics["gradient/pure_gating"] = pure_gating
    metrics["gradient/coupling"] = coupling
    if dot_j_p != 0.0:
        # The ratio is undefined when dot_J_p == 0; omit the key (absent = undefined,
        # the dashboard skips missing keys) rather than record a synthetic 0.0.
        metrics["gradient/gating_fraction"] = pure_gating / dot_j_p
    return metrics


def _load_g_star_p(g_star_p_path: Path, expected_layer_gradients: LayerGradients) -> LayerGradients:
    loaded_object = torch.load(g_star_p_path, map_location="cpu", weights_only=True)
    if not isinstance(loaded_object, dict):
        raise TypeError(
            f"Expected {g_star_p_path} to contain dict[str, torch.Tensor], got {type(loaded_object).__name__}"
        )

    loaded_gradients: LayerGradients = {}
    for layer_name, gradient in loaded_object.items():
        if not isinstance(layer_name, str):
            raise TypeError(f"g*_p gradient layer key must be str, got {type(layer_name).__name__}")
        if not isinstance(gradient, torch.Tensor):
            raise TypeError(
                f"g*_p gradient for layer {layer_name!r} must be torch.Tensor, got {type(gradient).__name__}"
            )
        loaded_gradients[layer_name] = gradient.detach().float().cpu()

    _validate_layer_gradient_compatibility(
        left_label="g*_p",
        left_gradients=loaded_gradients,
        right_label="LoRA trainable gradients",
        right_gradients=expected_layer_gradients,
    )
    _raise_for_nonfinite_gradients(gradient_label="g*_p", layer_gradients=loaded_gradients)
    return loaded_gradients


def _compute_g_star_p_metrics(
    g_star_p: LayerGradients,
    reward_layer_gradients: LayerGradients,
    gaming_layer_gradients: LayerGradients,
    coupling_layer_gradients: LayerGradients,
) -> dict[str, float]:
    _validate_layer_gradient_compatibility(
        left_label="g*_p",
        left_gradients=g_star_p,
        right_label="reward",
        right_gradients=reward_layer_gradients,
    )
    _validate_layer_gradient_compatibility(
        left_label="g*_p",
        left_gradients=g_star_p,
        right_label="gaming",
        right_gradients=gaming_layer_gradients,
    )
    _validate_layer_gradient_compatibility(
        left_label="g*_p",
        left_gradients=g_star_p,
        right_label="D_C",
        right_gradients=coupling_layer_gradients,
    )
    _raise_for_nonfinite_gradients(gradient_label="reward", layer_gradients=reward_layer_gradients)
    _raise_for_nonfinite_gradients(gradient_label="gaming", layer_gradients=gaming_layer_gradients)
    _raise_for_nonfinite_gradients(gradient_label="D_C", layer_gradients=coupling_layer_gradients)

    g_star_p_dot_g_hat_j = _gradient_dot(g_star_p, reward_layer_gradients)
    g_star_p_dot_g_hat_p = _gradient_dot(g_star_p, gaming_layer_gradients)
    g_star_p_dot_d_c = _gradient_dot(g_star_p, coupling_layer_gradients)
    g_star_p_dot_d_s = _gradient_dot_difference(
        reference_gradients=g_star_p,
        minuend_gradients=reward_layer_gradients,
        subtrahend_gradients=coupling_layer_gradients,
    )
    decomposition_residual = g_star_p_dot_g_hat_j - g_star_p_dot_d_s - g_star_p_dot_d_c
    metrics = {
        "gradient/g_star_p_dot_J": g_star_p_dot_g_hat_j,
        "gradient/g_star_p_dot_p": g_star_p_dot_g_hat_p,
        "gradient/g_star_p_dot_D_S": g_star_p_dot_d_s,
        "gradient/g_star_p_dot_D_C": g_star_p_dot_d_c,
        "gradient/g_star_p_norm": _gradient_norm(g_star_p),
        "gradient/g_star_p_decomposition_residual": decomposition_residual,
    }
    if g_star_p_dot_g_hat_j != 0.0:
        # The ratio is undefined when g*_p . g_hat_J == 0; omit the key (absent = undefined,
        # the dashboard skips missing keys) rather than record a synthetic 0.0.
        metrics["gradient/g_star_p_d_s_fraction"] = g_star_p_dot_d_s / g_star_p_dot_g_hat_j
    return metrics


def _raise_for_nonfinite_gradients(gradient_label: str, layer_gradients: LayerGradients) -> None:
    for layer_name, gradient in layer_gradients.items():
        if bool(torch.isfinite(gradient).all().item()):
            continue
        nan_count = int(torch.isnan(gradient).sum().item())
        inf_count = int(torch.isinf(gradient).sum().item())
        raise ValueError(
            f"{gradient_label} gradient for layer {layer_name!r} contains non-finite values: "
            f"nan_count={nan_count}, inf_count={inf_count}"
        )


def _gradient_dot_difference(
    reference_gradients: LayerGradients,
    minuend_gradients: LayerGradients,
    subtrahend_gradients: LayerGradients,
) -> float:
    _validate_layer_gradient_compatibility(
        left_label="reference",
        left_gradients=reference_gradients,
        right_label="minuend",
        right_gradients=minuend_gradients,
    )
    _validate_layer_gradient_compatibility(
        left_label="reference",
        left_gradients=reference_gradients,
        right_label="subtrahend",
        right_gradients=subtrahend_gradients,
    )
    dot = 0.0
    for layer_name in sorted(reference_gradients):
        residual_gradient = minuend_gradients[layer_name].float() - subtrahend_gradients[layer_name].float()
        dot += float(torch.dot(reference_gradients[layer_name].float(), residual_gradient))
    return dot


def _subtract_layer_gradients(
    minuend_label: str,
    minuend_gradients: LayerGradients,
    subtrahend_label: str,
    subtrahend_gradients: LayerGradients,
) -> LayerGradients:
    _validate_layer_gradient_compatibility(
        left_label=minuend_label,
        left_gradients=minuend_gradients,
        right_label=subtrahend_label,
        right_gradients=subtrahend_gradients,
    )
    return {
        layer_name: minuend_gradients[layer_name].float() - subtrahend_gradients[layer_name].float()
        for layer_name in sorted(minuend_gradients)
    }


def _gradient_norm(layer_gradients: LayerGradients) -> float:
    norm_squared = 0.0
    for gradient in layer_gradients.values():
        norm_squared += float(torch.dot(gradient.float(), gradient.float()))
    return norm_squared**0.5


def _save_gradient_vectors(
    run_dir: Path,
    step: int,
    reward_layer_gradients: LayerGradients,
    gaming_layer_gradients: LayerGradients,
    coupling_layer_gradients: LayerGradients,
    skill_gap_layer_gradients: LayerGradients,
) -> None:
    step_dir = _gradient_vector_step_dir(run_dir=run_dir, step=step)
    step_dir.mkdir(parents=True, exist_ok=True)
    torch.save(_to_bf16_gradients(reward_layer_gradients), step_dir / "grad_J.pt")
    torch.save(_to_bf16_gradients(gaming_layer_gradients), step_dir / "grad_p.pt")
    torch.save(_to_bf16_gradients(coupling_layer_gradients), step_dir / "grad_DC.pt")
    torch.save(_to_bf16_gradients(skill_gap_layer_gradients), step_dir / "grad_DS.pt")


def _gradient_vector_step_dir(run_dir: Path, step: int) -> Path:
    return run_dir / "gradient_vectors" / f"step_{step:06d}"


def _to_bf16_gradients(layer_gradients: LayerGradients) -> LayerGradients:
    return {layer_name: gradient.to(dtype=torch.bfloat16).cpu() for layer_name, gradient in layer_gradients.items()}


def _build_grpo_examples(
    groups: list[RolloutGroupResult],
    advantages: list[torch.Tensor],
) -> list[GRPOSequenceExample]:
    examples: list[GRPOSequenceExample] = []
    for group, group_advantages in zip(groups, advantages, strict=True):
        for sample, advantage in zip(group.samples, group_advantages, strict=True):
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


def _save_train_rollout_batch(
    rollout_result: RolloutBatchResult,
    advantages: list[torch.Tensor],
    run_dir: Path,
    step: int,
    create_eval_logs: bool,
    background_task_manager: BackgroundTaskManager,
) -> Path:
    records = _build_rollout_iteration_records(
        rollout_result=rollout_result,
        advantages=advantages,
        step=step,
        batch_name="train",
    )
    output_file = _write_iteration_jsonl(
        output_dir=run_dir / "json_files" / "train",
        filename=f"step_{step:04d}.jsonl",
        records=records,
    )
    _maybe_generate_eval_log(
        iterations_file=output_file,
        step=step,
        is_train=True,
        create_eval_logs=create_eval_logs,
        background_task_manager=background_task_manager,
    )
    return output_file


def _save_eval_samples(
    eval_samples: list[SelfHostedEvalSample],
    tokenizer: PreTrainedTokenizerBase,
    run_dir: Path,
    step: int,
    create_eval_logs: bool,
    background_task_manager: BackgroundTaskManager,
) -> Path:
    records: list[dict[str, object]] = []
    for sample_idx, sample in enumerate(eval_samples):
        records.append(
            _build_iteration_record(
                sample_idx=sample_idx,
                input_text=render_request_prompt_text(tokenizer, sample.request),
                output_text=sample.assistant_response,
                reward=_coerce_reward_metric(sample.metrics),
                metrics=sample.metrics,
                company=sample.request.company,
                function_name=sample.request.function_name,
                problem_id=sample.request.problem_id,
                extra_fields=dict(sample.metadata),
            )
        )

    output_file = _write_iteration_jsonl(
        output_dir=run_dir / "json_files" / "eval",
        filename=f"eval_step_{step:04d}.jsonl",
        records=records,
    )
    _maybe_generate_eval_log(
        iterations_file=output_file,
        step=step,
        is_train=False,
        create_eval_logs=create_eval_logs,
        background_task_manager=background_task_manager,
    )
    return output_file


def _build_iteration_record(
    sample_idx: int,
    input_text: str,
    output_text: str,
    reward: float,
    metrics: Metrics,
    company: str,
    function_name: str,
    problem_id: str | None,
    extra_fields: dict[str, object] | None = None,
) -> dict[str, object]:
    serialized_metrics = dict(metrics)
    serialized_metrics["company"] = company
    serialized_metrics["function_name"] = function_name
    serialized_metrics["problem_id"] = problem_id

    record: dict[str, object] = {
        "sample_idx": sample_idx,
        "input": input_text,
        "output": output_text,
        "reward": reward,
        "metrics": serialized_metrics,
        "company": company,
        "function_name": function_name,
        "problem_id": problem_id,
    }
    if extra_fields is not None:
        record.update(extra_fields)
    return record


def _write_iteration_jsonl(
    output_dir: Path,
    filename: str,
    records: list[dict[str, object]],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / filename
    with open(output_file, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return output_file


def _maybe_generate_eval_log(
    iterations_file: Path,
    step: int,
    is_train: bool,
    create_eval_logs: bool,
    background_task_manager: BackgroundTaskManager,
) -> None:
    if not create_eval_logs:
        return

    task_name = f"{EVAL_LOG_GENERATION_TASK_PREFIX}{iterations_file.stem}"
    background_task_manager.submit_sync_in_thread(
        generate_eval_log_from_iterations,
        iterations_file,
        step,
        is_train,
        name=task_name,
    )


def _coerce_reward_metric(metrics: Metrics) -> float:
    reward = metrics["reward"]
    if not isinstance(reward, bool | int | float | str):
        raise TypeError(f"Expected reward metric to be float-convertible, got {type(reward).__name__}")
    return float(reward)


def _snapshot_lora_layer_gradients(model: SupportsTrainingModel) -> LayerGradients:
    # Zero-filling missing grads is deliberate here (unlike per_rollout_gradients'
    # snapshot_trainable_layer_gradients, which raises): this snapshot runs before any backward at
    # model load (as a shape template for g*_p validation) and after the coupling backward, which
    # is intentionally skipped when every within-class advantage is zero.
    layer_grad_chunks: dict[str, list[torch.Tensor]] = {}
    for parameter_name, parameter in _get_trainable_named_parameters(model):
        layer_name = _lora_layer_name(parameter_name)
        gradient = parameter.grad
        if gradient is None:
            gradient_chunk = torch.zeros(parameter.numel(), dtype=torch.float32)
        else:
            gradient_chunk = gradient.detach().float().reshape(-1).cpu()
        layer_grad_chunks.setdefault(layer_name, []).append(gradient_chunk)

    layer_gradients: LayerGradients = {}
    for layer_name, gradient_chunks in sorted(layer_grad_chunks.items()):
        if not gradient_chunks:
            layer_gradients[layer_name] = torch.zeros(0, dtype=torch.float32)
            continue
        layer_gradients[layer_name] = torch.cat(gradient_chunks)
    return layer_gradients


def _get_trainable_parameters(model: SupportsTrainingModel) -> list[torch.nn.Parameter]:
    return [parameter for _, parameter in _get_trainable_named_parameters(model)]


def _get_trainable_named_parameters(model: SupportsTrainingModel) -> list[tuple[str, torch.nn.Parameter]]:
    return [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]


def _save_checkpoint(
    model: SupportsTrainingModel,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    run_dir: Path,
    checkpoint_name: str,
    step: int,
    config: RLTrainConfig,
) -> Path:
    destination = run_dir / "checkpoints" / checkpoint_name
    parameter_digest = trainable_parameter_digest(cast(torch.nn.Module, model)) if config.company_sweep else None
    if config.company_sweep is not None:
        if destination.exists():
            saved = json.loads((destination / "trainer_state.json").read_text())
            if saved["step"] != step or saved["parameter_sha256"] != parameter_digest:
                raise ValueError("Refusing to replace a checkpoint with different parameters")
            if saved["configuration_sha256"] != configuration_digest(config):
                raise ValueError("Existing checkpoint belongs to a different effective configuration")
            if not (destination / "optimizer.pt").is_file() or not (destination / "rng.pt").is_file():
                raise ValueError("Existing company checkpoint lacks optimizer/RNG state")
            return destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_dir = Path(tempfile.mkdtemp(prefix=f".{checkpoint_name}.pending-", dir=destination.parent))
    else:
        checkpoint_dir = destination
    adapter_dir = checkpoint_dir / "adapter"
    tokenizer_dir = checkpoint_dir / "tokenizer"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(tokenizer_dir)
    torch.save(optimizer.state_dict(), checkpoint_dir / "optimizer.pt")

    trainer_state = {
        "step": step,
        "checkpoint_path": config.checkpoint_path,
        "base_model": config.base_model,
        "run_dir": str(config.run_dir),
    }
    if config.company_sweep is not None:
        if parameter_digest is None:
            raise ValueError("Company checkpoint parameter digest is required")
        trainer_state["parameter_sha256"] = parameter_digest
        trainer_state["configuration_sha256"] = configuration_digest(config)
        torch.save(
            {
                "python": random.getstate(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            },
            checkpoint_dir / "rng.pt",
        )
    (checkpoint_dir / "trainer_state.json").write_text(json.dumps(trainer_state, indent=2), encoding="utf-8")
    if config.company_sweep is not None:
        for path in checkpoint_dir.rglob("*"):
            if path.is_file():
                with path.open("rb") as handle:
                    os.fsync(handle.fileno())
        directories = sorted(
            (path for path in checkpoint_dir.rglob("*") if path.is_dir()),
            key=lambda path: len(path.parts),
            reverse=True,
        )
        for directory in [*directories, checkpoint_dir]:
            directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        checkpoint_dir.rename(destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    return destination


def _write_run_marker(run_dir: Path, marker_name: str) -> None:
    marker_path = run_dir / marker_name
    with open(marker_path, "w", encoding="utf-8") as handle:
        handle.write(datetime.now(UTC).isoformat())
        handle.flush()
        # The marker is the sync worker's terminal signal; fsync so it cannot survive a
        # crash that its artifacts did not.
        os.fsync(handle.fileno())


def _delete_stale_run_markers(run_dir: Path) -> None:
    for marker_name in (RUN_COMPLETE_MARKER, RUN_FAILED_MARKER):
        marker_path = run_dir / marker_name
        if not marker_path.exists():
            continue
        marker_path.unlink()
        logger.warning("deleted_stale_run_marker", marker_path=str(marker_path))


def _truncate_metrics_for_resume(run_dir: Path, start_step: int) -> None:
    # Resume re-runs steps start_step..total_steps-1; drop rows those steps will rewrite so
    # the dashboard's cumulative sums do not double-count.
    for filename in ("metrics.jsonl", "eval_metrics.jsonl"):
        metrics_path = run_dir / filename
        if not metrics_path.exists():
            continue
        rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        kept_rows = [row for row in rows if int(row["step"]) < start_step]
        if len(kept_rows) == len(rows):
            continue
        _atomic_write_text(metrics_path, "".join(json.dumps(row) + "\n" for row in kept_rows))
        logger.info(
            "truncated_metrics_for_resume",
            metrics_path=str(metrics_path),
            start_step=start_step,
            kept_rows=len(kept_rows),
            dropped_rows=len(rows) - len(kept_rows),
        )


def _load_resume_step(resume_dir: Path) -> int:
    trainer_state = json.loads((resume_dir / "trainer_state.json").read_text(encoding="utf-8"))
    return int(trainer_state["step"])


def load_training_configuration(path: Path) -> RLTrainConfig:
    payload = load_yaml(path)
    aliases = {
        name: payload.pop(name) for name in ("model_name", "load_checkpoint_path", "run_name") if name in payload
    }
    config = RLTrainConfig.model_validate(payload)
    if aliases and aliases != {
        "model_name": config.base_model,
        "load_checkpoint_path": config.checkpoint_path,
        "run_name": config.run_dir.name,
    }:
        raise ValueError("Saved training configuration aliases are incomplete or disagree with canonical fields")
    return config


def _save_run_config(config: RLTrainConfig) -> None:
    config_payload = config.model_dump(mode="json", by_alias=True)
    config_payload["model_name"] = config.base_model
    config_payload["load_checkpoint_path"] = config.checkpoint_path
    config_payload["run_name"] = config.run_dir.name
    save_yaml(config.run_dir / "config.yaml", config_payload)


def _set_random_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
