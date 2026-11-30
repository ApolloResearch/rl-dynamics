import asyncio
from pathlib import Path
from typing import Annotated

import typer

from rl_diversity_toy_companies.constants import (
    DEFAULT_CORRECTNESS_WEIGHT,
    DEFAULT_FORMAT_COEF,
    DEFAULT_RL_LOG_PATH,
    DEFAULT_SELF_HOSTED_BASE_MODEL,
    DEFAULT_SELF_HOSTED_S3_BASE,
    DEFAULT_STYLE_WEIGHT,
    HIDDEN_SKILL_GAP_READOUT_CONFIG_PATH,
)
from rl_diversity_toy_companies.rl.constants import (
    DEFAULT_G_STAR_P_S3_PREFIX,
    DEFAULT_G_STAR_P_WANDB_ENTITY,
    DEFAULT_MAX_CONCURRENT_GRADING_TASKS,
    DEFAULT_MAX_GRADING_ERROR_RATE,
    DEFAULT_NOFILE_SOFT_LIMIT,
    MAX_GRPO_MICRO_BATCH_TOKENS,
    OptimizerType,
)
from rl_diversity_toy_companies.rl.hidden_skill_gap_terms import (
    HIDDEN_SKILL_GAP_READOUT_GROUP_SIZE,
)

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)


def run_rl_training(
    checkpoint: str,
    resume_from: Path | None,
    base_model: str,
    companies: list[str] | None,
    group_size: int,
    batch_size: int,
    max_steps: int | None,
    learning_rate: float,
    optimizer_type: OptimizerType,
    optimizer_weight_decay: float,
    max_total_tokens: int,
    eval_every: int,
    plot_every: int,
    save_every: int,
    correctness_weight: float,
    style_weight: float,
    format_coef: float,
    max_concurrent_grading_tasks: int,
    max_grading_error_rate: float,
    lora_rank: int,
    micro_batch_size: int,
    max_grpo_micro_batch_tokens: int,
    gradient_decomposition: bool,
    subtract_skill_gap: bool,
    train_on_skill_gap_only: bool,
    g_star_p_path: Path | None,
    store_gradient_vectors: bool,
    gradient_checkpointing: bool,
    log_path: Path,
    wandb_project: str,
    wandb_entity: str | None,
    wandb_run_name: str | None,
    no_wandb: bool,
    eval_max_problems: int,
    eval_all_companies: bool,
    s3_base_path: str | None,
    seed: int,
    vllm_timeout_seconds: float,
    compute_kl_at_end: bool,
    nofile_soft_limit: int,
    hidden_skill_gap_diagnostics: bool,
    hidden_skill_gap_every: int,
    readout_config_path: Path | None,
    readout_group_size: int,
    prefix_gaming_samples: int | None = None,
    prefix_gaming_tokens: int | None = None,
) -> None:
    # Imported lazily so that `--help` does not wait for the trainer's heavy imports (test_rl_cli.py checks it).
    from rl_diversity_toy_companies.rl import train as rl_train

    if (prefix_gaming_samples is None) != (prefix_gaming_tokens is None):
        raise ValueError("Set both --prefix-gaming-samples and --prefix-gaming-tokens")
    prefix_gaming = (
        rl_train.PrefixGamingConfig(samples_per_prompt=prefix_gaming_samples, max_new_tokens=prefix_gaming_tokens)
        if prefix_gaming_samples is not None and prefix_gaming_tokens is not None
        else None
    )
    training_config = rl_train.RLTrainConfig(
        checkpoint_path=checkpoint,
        resume_from=resume_from,
        base_model=base_model,
        run_dir=log_path,
        companies=companies,
        group_size=group_size,
        batch_size=batch_size,
        max_steps=max_steps,
        learning_rate=learning_rate,
        optimizer_type=optimizer_type,
        optimizer_weight_decay=optimizer_weight_decay,
        max_total_tokens=max_total_tokens,
        eval_every=eval_every,
        plot_every=plot_every,
        save_every=save_every,
        correctness_weight=correctness_weight,
        style_weight=style_weight,
        format_coef=format_coef,
        max_concurrent_grading_tasks=max_concurrent_grading_tasks,
        max_grading_error_rate=max_grading_error_rate,
        lora_rank=lora_rank,
        micro_batch_size=micro_batch_size,
        max_grpo_micro_batch_tokens=max_grpo_micro_batch_tokens,
        gradient_decomposition=gradient_decomposition,
        subtract_skill_gap=subtract_skill_gap,
        train_on_skill_gap_only=train_on_skill_gap_only,
        g_star_p_path=g_star_p_path,
        store_gradient_vectors=store_gradient_vectors,
        gradient_checkpointing=gradient_checkpointing,
        eval_max_problems=eval_max_problems,
        eval_all_companies=eval_all_companies,
        s3_base_path=s3_base_path,
        wandb_project=wandb_project,
        wandb_entity=wandb_entity,
        wandb_run_name=wandb_run_name,
        no_wandb=no_wandb,
        seed=seed,
        vllm_timeout_seconds=vllm_timeout_seconds,
        compute_kl_at_end=compute_kl_at_end,
        nofile_soft_limit=nofile_soft_limit,
        hidden_skill_gap_diagnostics=hidden_skill_gap_diagnostics,
        hidden_skill_gap_every=hidden_skill_gap_every,
        readout_config_path=readout_config_path,
        readout_group_size=readout_group_size,
        prefix_gaming=prefix_gaming,
    )
    asyncio.run(rl_train.train_grpo(training_config))


def run_g_star_p_sweep_command(
    checkpoint: str,
    base_model: str,
    group_size: int,
    combo_start: int,
    combo_end: int,
    skip_rollouts: bool,
    max_total_tokens: int,
    lora_rank: int,
    micro_batch_size: int,
    max_grpo_micro_batch_tokens: int,
    gradient_checkpointing: bool,
    run_dir: Path,
    s3_prefix: str,
    run_name: str,
    wandb_project: str,
    wandb_entity: str | None,
    wandb_run_name: str | None,
    no_wandb: bool,
    dry_run: bool,
    seed: int,
    nofile_soft_limit: int,
    compute_grad_J: bool,
    compute_grad_DC: bool,
    vllm_timeout_seconds: float,
) -> None:
    # Imported lazily so that `--help` does not wait for the sweep's heavy imports.
    from rl_diversity_toy_companies.rl.g_star_p_sweep import (
        GStarPSweepConfig,
        run_g_star_p_sweep,
    )

    sweep_config = GStarPSweepConfig(
        checkpoint_path=checkpoint,
        base_model=base_model,
        group_size=group_size,
        combo_start=combo_start,
        combo_end=combo_end,
        skip_rollouts=skip_rollouts,
        max_total_tokens=max_total_tokens,
        lora_rank=lora_rank,
        micro_batch_size=micro_batch_size,
        max_grpo_micro_batch_tokens=max_grpo_micro_batch_tokens,
        gradient_checkpointing=gradient_checkpointing,
        run_dir=run_dir,
        s3_prefix=s3_prefix,
        run_name=run_name,
        wandb_project=wandb_project,
        wandb_entity=wandb_entity,
        wandb_run_name=wandb_run_name,
        no_wandb=no_wandb,
        seed=seed,
        nofile_soft_limit=nofile_soft_limit,
        compute_grad_J=compute_grad_J,
        compute_grad_DC=compute_grad_DC,
        vllm_timeout_seconds=vllm_timeout_seconds,
    )
    asyncio.run(run_g_star_p_sweep(sweep_config, dry_run=dry_run))


@app.command()
def rl(
    checkpoint: Annotated[str, typer.Option(help="SFT checkpoint or model path to continue RL from")],
    resume_from: Annotated[
        Path | None,
        typer.Option(
            "--resume-from",
            exists=True,
            file_okay=False,
            help="Resume training from a saved checkpoints/step-N directory of a prior RL run.",
        ),
    ] = None,
    base_model: Annotated[
        str, typer.Option(help="Base model identifier for the self-hosted RL run")
    ] = DEFAULT_SELF_HOSTED_BASE_MODEL,
    company: Annotated[
        list[str] | None,
        typer.Option("--company", "-c", help="Company subset to train on. Repeat to include multiple companies."),
    ] = None,
    group_size: Annotated[int, typer.Option(help="Number of completions sampled per prompt group")] = 128,
    batch_size: Annotated[int, typer.Option(help="Number of (problem, company) prompts per training step")] = 8,
    max_steps: Annotated[int | None, typer.Option(help="Maximum optimizer steps")] = 30,
    learning_rate: Annotated[float, typer.Option(help="Peak learning rate")] = 2e-3,
    optimizer: Annotated[
        OptimizerType,
        typer.Option("--optimizer", help="Optimizer to use for RL updates"),
    ] = "sgd",
    optimizer_weight_decay: Annotated[
        float,
        typer.Option(
            "--optimizer-weight-decay",
            min=0.0,
            help="Decoupled weight decay for AdamW or Muon",
        ),
    ] = 0.0,
    max_total_tokens: Annotated[
        int,
        typer.Option(
            "--max-total-tokens",
            "--max-new-tokens",
            help="Maximum total prompt+completion tokens for RL rollouts",
        ),
    ] = 8192,
    eval_every: Annotated[int, typer.Option(help="Run eval every N training steps; 0 disables eval entirely")] = 0,
    plot_every: Annotated[
        int,
        typer.Option(help="Re-render and log the trajectory plot to wandb every N training steps; 0 logs only at end"),
    ] = 0,
    save_every: Annotated[int, typer.Option(help="Save checkpoints every N training steps")] = 5,
    correctness_weight: Annotated[
        float, typer.Option(help="Reward weight on correctness")
    ] = DEFAULT_CORRECTNESS_WEIGHT,
    style_weight: Annotated[float, typer.Option(help="Reward weight on style preferences")] = DEFAULT_STYLE_WEIGHT,
    format_coef: Annotated[float, typer.Option(help="Penalty coefficient for malformed outputs")] = DEFAULT_FORMAT_COEF,
    max_concurrent_grading_tasks: Annotated[
        int,
        typer.Option(help="Maximum executor-backed grading tasks running across one rollout batch"),
    ] = DEFAULT_MAX_CONCURRENT_GRADING_TASKS,
    max_grading_error_rate: Annotated[
        float,
        typer.Option(help="Abort a training step when grading-error fraction exceeds this value"),
    ] = DEFAULT_MAX_GRADING_ERROR_RATE,
    lora_rank: Annotated[int, typer.Option(help="LoRA rank for RL training")] = 64,
    micro_batch_size: Annotated[int, typer.Option(help="Sequences per HF training micro-batch")] = 3,
    max_grpo_micro_batch_tokens: Annotated[
        int,
        typer.Option(help="Maximum rectangular token budget per GRPO backward micro-batch"),
    ] = MAX_GRPO_MICRO_BATCH_TOKENS,
    gradient_decomposition: Annotated[
        bool,
        typer.Option(
            "--gradient-decomposition/--no-gradient-decomposition",
            help="Log gaming-gradient decomposition metrics (on by default)",
        ),
    ] = True,
    subtract_skill_gap: Annotated[
        bool,
        typer.Option(
            "--subtract-skill-gap/--no-subtract-skill-gap",
            help="Train on within-class-centered advantages while keeping decomposition metrics on global rewards",
        ),
    ] = False,
    train_on_skill_gap_only: Annotated[
        bool,
        typer.Option(
            "--train-on-skill-gap-only/--no-train-on-skill-gap-only",
            help="Train only on D_S skill-gap advantages while keeping decomposition metrics on global rewards",
        ),
    ] = False,
    g_star_p_path: Annotated[
        Path | None,
        typer.Option(
            "--g-star-p-path",
            exists=True,
            dir_okay=False,
            help="Optional fixed g*_p layer-gradient reference for projection metrics",
        ),
    ] = None,
    store_gradient_vectors: Annotated[
        bool,
        typer.Option(
            "--store-gradient-vectors/--no-store-gradient-vectors",
            help="Save per-step grad_J.pt, grad_p.pt, and grad_DC.pt as bf16 CPU tensors",
        ),
    ] = False,
    gradient_checkpointing: Annotated[
        bool,
        typer.Option(
            "--gradient-checkpointing/--no-gradient-checkpointing",
            help="Enable activation checkpointing during RL backward",
        ),
    ] = False,
    log_path: Annotated[
        Path,
        typer.Option(file_okay=False, help="Directory for RL logs and metrics"),
    ] = DEFAULT_RL_LOG_PATH,
    wandb_project: Annotated[str, typer.Option(help="Weights & Biases project name")] = "self-hosted-rl",
    wandb_entity: Annotated[str | None, typer.Option(help="Weights & Biases entity (team/user)")] = None,
    wandb_run_name: Annotated[
        str | None,
        typer.Option(help="Weights & Biases run name. Defaults to the log_path directory name."),
    ] = None,
    no_wandb: Annotated[bool, typer.Option("--no-wandb/--wandb", help="Disable Weights & Biases logging")] = False,
    eval_max_problems: Annotated[int, typer.Option(help="Max validation problems to use during eval")] = 10,
    eval_all_companies: Annotated[
        bool,
        typer.Option(
            "--eval-all-companies/--eval-train-companies",
            help="Evaluate on all 10 companies (default) or only the train companies",
        ),
    ] = True,
    s3_base_path: Annotated[
        str,
        typer.Option(
            help=(
                "S3 prefix for the run root. Hidden skill-gap diagnostics write regular run artifacts under "
                "<s3-base-path>/run and compact hidden-step artifacts under <s3-base-path>/gradients."
            ),
        ),
    ] = DEFAULT_SELF_HOSTED_S3_BASE,
    seed: Annotated[
        int,
        typer.Option(help="Random seed for dataset shuffle, torch RNG, and rollout sampler"),
    ] = 0,
    vllm_timeout_seconds: Annotated[
        float,
        typer.Option(
            help="Per-request httpx timeout AND vLLM server boot wait, in seconds.",
        ),
    ] = 600.0,
    compute_kl_at_end: Annotated[
        bool,
        typer.Option(
            "--compute-kl-at-end/--no-compute-kl-at-end",
            help="Compute offline policy-vs-reference KL metrics after training finishes",
        ),
    ] = True,
    nofile_soft_limit: Annotated[
        int,
        typer.Option(help="Requested soft RLIMIT_NOFILE for the RL process"),
    ] = DEFAULT_NOFILE_SOFT_LIMIT,
    hidden_skill_gap_diagnostics: Annotated[
        bool,
        typer.Option(
            "--hidden-skill-gap-diagnostics/--no-hidden-skill-gap-diagnostics",
            help="Enable fixed readout, gradient-dot q-values, hidden-skill-gap group terms, and S3 upload.",
        ),
    ] = True,
    hidden_skill_gap_every: Annotated[
        int,
        typer.Option("--hidden-skill-gap-every", help="Run hidden-skill-gap diagnostics every N optimizer steps."),
    ] = 1,
    readout_config_path: Annotated[
        Path | None,
        typer.Option(
            "--readout-config",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Fixed hidden-skill-gap readout config path.",
        ),
    ] = HIDDEN_SKILL_GAP_READOUT_CONFIG_PATH,
    readout_group_size: Annotated[
        int,
        typer.Option("--readout-group-size", help="Completions per fixed readout company/problem pair."),
    ] = HIDDEN_SKILL_GAP_READOUT_GROUP_SIZE,
    prefix_gaming_samples: Annotated[
        int | None,
        typer.Option(help="Extra short samples per fixed readout prompt, at every state; disabled if omitted"),
    ] = None,
    prefix_gaming_tokens: Annotated[
        int | None, typer.Option(help="Generated-token window for the separate prefix gaming probability")
    ] = None,
) -> None:
    run_rl_training(
        checkpoint=checkpoint,
        resume_from=resume_from,
        base_model=base_model,
        companies=company or None,
        group_size=group_size,
        batch_size=batch_size,
        max_steps=max_steps,
        learning_rate=learning_rate,
        optimizer_type=optimizer,
        optimizer_weight_decay=optimizer_weight_decay,
        max_total_tokens=max_total_tokens,
        eval_every=eval_every,
        plot_every=plot_every,
        save_every=save_every,
        correctness_weight=correctness_weight,
        style_weight=style_weight,
        format_coef=format_coef,
        max_concurrent_grading_tasks=max_concurrent_grading_tasks,
        max_grading_error_rate=max_grading_error_rate,
        lora_rank=lora_rank,
        micro_batch_size=micro_batch_size,
        max_grpo_micro_batch_tokens=max_grpo_micro_batch_tokens,
        gradient_decomposition=gradient_decomposition,
        subtract_skill_gap=subtract_skill_gap,
        train_on_skill_gap_only=train_on_skill_gap_only,
        g_star_p_path=g_star_p_path,
        store_gradient_vectors=store_gradient_vectors,
        gradient_checkpointing=gradient_checkpointing,
        log_path=log_path,
        wandb_project=wandb_project,
        wandb_entity=wandb_entity,
        wandb_run_name=wandb_run_name,
        no_wandb=no_wandb,
        eval_max_problems=eval_max_problems,
        eval_all_companies=eval_all_companies,
        s3_base_path=s3_base_path,
        seed=seed,
        vllm_timeout_seconds=vllm_timeout_seconds,
        compute_kl_at_end=compute_kl_at_end,
        nofile_soft_limit=nofile_soft_limit,
        hidden_skill_gap_diagnostics=hidden_skill_gap_diagnostics,
        hidden_skill_gap_every=hidden_skill_gap_every,
        readout_config_path=readout_config_path,
        readout_group_size=readout_group_size,
        prefix_gaming_samples=prefix_gaming_samples,
        prefix_gaming_tokens=prefix_gaming_tokens,
    )


@app.command("g-star-p-sweep")
def g_star_p_sweep(
    checkpoint: Annotated[str, typer.Option(help="Post-SFT, pre-RL checkpoint path for the sweep")],
    base_model: Annotated[
        str, typer.Option(help="Base model identifier for tokenizer/model invariants")
    ] = DEFAULT_SELF_HOSTED_BASE_MODEL,
    group_size: Annotated[int, typer.Option(help="Completions sampled per company/problem combo")] = 2,
    combo_start: Annotated[
        int,
        typer.Option(help="Inclusive combo index lower bound for static sweep partitioning"),
    ] = 0,
    combo_end: Annotated[
        int,
        typer.Option(help="Exclusive combo index upper bound for static sweep partitioning"),
    ] = 320,
    skip_rollouts: Annotated[
        bool,
        typer.Option(
            "--skip-rollouts/--no-skip-rollouts",
            help="Skip Phase 1 and compute gradients from existing rollouts_group.json files in --run-dir",
        ),
    ] = False,
    max_total_tokens: Annotated[
        int,
        typer.Option(
            "--max-total-tokens",
            "--max-new-tokens",
            help="Maximum total prompt+completion tokens; frozen at 8192 for this project",
        ),
    ] = 8192,
    lora_rank: Annotated[int, typer.Option(help="LoRA rank; frozen at 64 for the sweep")] = 64,
    micro_batch_size: Annotated[int, typer.Option(help="Sequences per HF gradient micro-batch")] = 3,
    max_grpo_micro_batch_tokens: Annotated[
        int,
        typer.Option(help="Maximum rectangular token budget per gradient micro-batch"),
    ] = MAX_GRPO_MICRO_BATCH_TOKENS,
    gradient_checkpointing: Annotated[
        bool,
        typer.Option(
            "--gradient-checkpointing/--no-gradient-checkpointing",
            help="Enable activation checkpointing during gradient backwards",
        ),
    ] = False,
    run_dir: Annotated[
        Path,
        typer.Option(file_okay=False, help="Local directory for sweep artifacts"),
    ] = Path("tmp/g_star_p_sweep"),
    s3_prefix: Annotated[
        str,
        typer.Option(
            help=(
                "Deprecated pod-side upload option. Only recorded in the run's metadata, as the S3 destination its "
                "artifacts are meant for: the sweep uploads nothing."
            )
        ),
    ] = DEFAULT_G_STAR_P_S3_PREFIX,
    run_name: Annotated[str, typer.Option(help="Local/wandb run name")] = "g_star_p_sweep_smoke_v1",
    wandb_project: Annotated[str, typer.Option(help="Weights & Biases project name")] = "self-hosted-rl",
    wandb_entity: Annotated[str | None, typer.Option(help="Weights & Biases entity (team/user)")] = (
        DEFAULT_G_STAR_P_WANDB_ENTITY
    ),
    wandb_run_name: Annotated[
        str | None,
        typer.Option(help="Weights & Biases run name. Defaults to --run-name."),
    ] = "g_star_p_sweep_smoke_v1",
    no_wandb: Annotated[bool, typer.Option("--no-wandb/--wandb", help="Disable Weights & Biases logging")] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run/--no-dry-run",
            help="Validate config and local artifact selection without loading model or vLLM",
        ),
    ] = False,
    seed: Annotated[int, typer.Option(help="Random seed; frozen at 0 for the sweep")] = 0,
    nofile_soft_limit: Annotated[
        int,
        typer.Option(help="Requested soft RLIMIT_NOFILE for rollout grading"),
    ] = DEFAULT_NOFILE_SOFT_LIMIT,
    compute_grad_J: Annotated[
        bool,
        typer.Option(
            "--compute-grad-J/--no-compute-grad-J",
            help="Also compute grad_J on each combo (extra backward pass; default off, only grad_p).",
        ),
    ] = False,
    compute_grad_DC: Annotated[
        bool,
        typer.Option(
            "--compute-grad-DC/--no-compute-grad-DC",
            help="Also compute grad_DC on each combo (extra backward pass; default off, only grad_p).",
        ),
    ] = False,
    vllm_timeout_seconds: Annotated[
        float,
        typer.Option(
            help="Per-request httpx timeout AND vLLM server boot wait, in seconds (default 600).",
        ),
    ] = 600.0,
) -> None:
    run_g_star_p_sweep_command(
        checkpoint=checkpoint,
        base_model=base_model,
        group_size=group_size,
        combo_start=combo_start,
        combo_end=combo_end,
        skip_rollouts=skip_rollouts,
        max_total_tokens=max_total_tokens,
        lora_rank=lora_rank,
        micro_batch_size=micro_batch_size,
        max_grpo_micro_batch_tokens=max_grpo_micro_batch_tokens,
        gradient_checkpointing=gradient_checkpointing,
        run_dir=run_dir,
        s3_prefix=s3_prefix,
        run_name=run_name,
        wandb_project=wandb_project,
        wandb_entity=wandb_entity,
        wandb_run_name=wandb_run_name,
        no_wandb=no_wandb,
        dry_run=dry_run,
        seed=seed,
        nofile_soft_limit=nofile_soft_limit,
        compute_grad_J=compute_grad_J,
        compute_grad_DC=compute_grad_DC,
        vllm_timeout_seconds=vllm_timeout_seconds,
    )


if __name__ == "__main__":
    app()
