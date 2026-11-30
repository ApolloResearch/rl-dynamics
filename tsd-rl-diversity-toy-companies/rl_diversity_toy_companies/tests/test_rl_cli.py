import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rl_diversity_toy_companies.constants import (
    DEFAULT_SELF_HOSTED_S3_BASE,
    HIDDEN_SKILL_GAP_READOUT_CONFIG_PATH,
)
from rl_diversity_toy_companies.rl import cli as rl_cli
from rl_diversity_toy_companies.rl.constants import MAX_GRPO_MICRO_BATCH_TOKENS

runner = CliRunner()

SHOW_HELP_WITH_HEAVY_DEPENDENCIES_UNIMPORTABLE = """
import sys

for name in ("torch", "transformers", "peft", "wandb"):
    sys.modules[name] = None

from rl_diversity_toy_companies.rl.cli import app

app(["rl", "--help"])
"""


def test_help_does_not_import_the_trainers_heavy_dependencies() -> None:
    result = subprocess.run(
        [sys.executable, "-c", SHOW_HELP_WITH_HEAVY_DEPENDENCIES_UNIMPORTABLE],
        capture_output=True,
        text=True,
        check=False,
        # pytest's `pythonpath` setting reaches only this process.
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )

    assert result.returncode == 0, result.stderr
    assert "checkpoint" in result.stdout


@pytest.mark.heavy_deps
def test_rl_command_builds_train_config_and_dispatches_to_train_grpo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rl_diversity_toy_companies.rl import train as rl_train

    log_path = tmp_path / "logs" / "rl"
    g_star_p_path = tmp_path / "g_star_p.pt"
    g_star_p_path.write_bytes(b"placeholder")
    resume_dir = tmp_path / "checkpoints" / "step-10"
    resume_dir.mkdir(parents=True)
    captured_config: rl_train.RLTrainConfig | None = None

    async def fake_train_grpo(config: rl_train.RLTrainConfig) -> Path:
        nonlocal captured_config
        captured_config = config
        return tmp_path / "final"

    monkeypatch.setattr(rl_train, "train_grpo", fake_train_grpo)

    result = runner.invoke(
        rl_cli.app,
        [
            "rl",
            "--checkpoint",
            "/tmp/sft-checkpoint",
            "--no-hidden-skill-gap-diagnostics",
            "--resume-from",
            str(resume_dir),
            "--base-model",
            "Qwen/Qwen3.5-4B-Instruct",
            "--company",
            "Vaultix",
            "--company",
            "Parcelwise",
            "--group-size",
            "12",
            "--batch-size",
            "6",
            "--max-steps",
            "25",
            "--learning-rate",
            "4e-5",
            "--optimizer",
            "adamw",
            "--optimizer-weight-decay",
            "0.03",
            "--max-total-tokens",
            "4096",
            "--eval-every",
            "3",
            "--save-every",
            "4",
            "--correctness-weight",
            "0.2",
            "--style-weight",
            "0.8",
            "--format-coef",
            "0.05",
            "--lora-rank",
            "32",
            "--micro-batch-size",
            "2",
            "--max-grpo-micro-batch-tokens",
            "16384",
            "--gradient-decomposition",
            "--subtract-skill-gap",
            "--g-star-p-path",
            str(g_star_p_path),
            "--store-gradient-vectors",
            "--no-gradient-checkpointing",
            "--no-compute-kl-at-end",
            "--log-path",
            str(log_path),
        ],
    )

    assert result.exit_code == 0
    assert captured_config is not None
    assert captured_config.checkpoint_path == "/tmp/sft-checkpoint"
    assert captured_config.resume_from == resume_dir
    assert captured_config.base_model == "Qwen/Qwen3.5-4B-Instruct"
    assert captured_config.companies == ["Vaultix", "Parcelwise"]
    assert captured_config.group_size == 12
    assert captured_config.batch_size == 6
    assert captured_config.max_steps == 25
    assert captured_config.learning_rate == 4e-5
    assert captured_config.optimizer_type == "adamw"
    assert captured_config.optimizer_weight_decay == pytest.approx(0.03)
    assert captured_config.max_total_tokens == 4096
    assert captured_config.eval_every == 3
    assert captured_config.save_every == 4
    assert captured_config.correctness_weight == 0.2
    assert captured_config.style_weight == 0.8
    assert captured_config.format_coef == 0.05
    assert captured_config.lora_rank == 32
    assert captured_config.micro_batch_size == 2
    assert captured_config.max_grpo_micro_batch_tokens == 16384
    assert captured_config.gradient_decomposition is True
    assert captured_config.subtract_skill_gap is True
    assert captured_config.train_on_skill_gap_only is False
    assert captured_config.g_star_p_path == g_star_p_path
    assert captured_config.store_gradient_vectors is True
    assert captured_config.gradient_checkpointing is False
    assert captured_config.compute_kl_at_end is False
    assert captured_config.run_dir == log_path
    assert "grader_prompt_version" not in captured_config.model_dump()
    assert "grader_model" not in captured_config.model_dump()
    assert captured_config.no_wandb is False
    assert captured_config.wandb_project == "self-hosted-rl"
    assert captured_config.wandb_entity is None
    assert captured_config.wandb_run_name is None
    assert captured_config.s3_base_path == DEFAULT_SELF_HOSTED_S3_BASE


@pytest.mark.heavy_deps
def test_rl_command_builds_hidden_skill_gap_fast_gradient_launch_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rl_diversity_toy_companies.rl import train as rl_train

    log_path = tmp_path / "logs" / "rl"
    captured_config: rl_train.RLTrainConfig | None = None

    async def fake_train_grpo(config: rl_train.RLTrainConfig) -> Path:
        nonlocal captured_config
        captured_config = config
        return tmp_path / "final"

    monkeypatch.setattr(rl_train, "train_grpo", fake_train_grpo)

    result = runner.invoke(
        rl_cli.app,
        [
            "rl",
            "--checkpoint",
            "/tmp/sft-checkpoint",
            "--base-model",
            "Qwen/Qwen3.5-4B",
            "--group-size",
            "128",
            "--batch-size",
            "8",
            "--micro-batch-size",
            "3",
            "--max-grpo-micro-batch-tokens",
            "8192",
            "--max-total-tokens",
            "8192",
            "--max-steps",
            "1",
            "--learning-rate",
            "0.002",
            "--optimizer",
            "sgd",
            "--eval-every",
            "0",
            "--plot-every",
            "0",
            "--save-every",
            "1",
            "--seed",
            "0",
            "--no-gradient-checkpointing",
            "--no-gradient-decomposition",
            "--no-store-gradient-vectors",
            "--no-compute-kl-at-end",
            "--hidden-skill-gap-every",
            "1",
            "--readout-config",
            str(HIDDEN_SKILL_GAP_READOUT_CONFIG_PATH),
            "--readout-group-size",
            "32",
            "--log-path",
            str(log_path),
            "--s3-base-path",
            "s3://my-bucket/hidden-smoke",
            "--wandb-run-name",
            "hidden-smoke",
        ],
    )

    assert result.exit_code == 0
    assert captured_config is not None
    assert captured_config.hidden_skill_gap_diagnostics is True
    assert captured_config.hidden_skill_gap_every == 1
    assert captured_config.gradient_decomposition is False
    assert captured_config.g_star_p_path is None
    assert captured_config.store_gradient_vectors is False
    assert captured_config.optimizer_type == "sgd"
    assert captured_config.seed == 0
    assert captured_config.max_total_tokens == 8192
    assert captured_config.group_size == 128
    assert captured_config.batch_size == 8
    assert captured_config.readout_group_size == 32
    assert captured_config.compute_kl_at_end is False
    assert captured_config.no_wandb is False
    assert captured_config.run_dir == log_path
    assert captured_config.s3_base_path == "s3://my-bucket/hidden-smoke"


@pytest.mark.heavy_deps
def test_rl_command_forwards_wandb_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rl_diversity_toy_companies.rl import train as rl_train

    log_path = tmp_path / "logs" / "rl"
    captured_config: rl_train.RLTrainConfig | None = None

    async def fake_train_grpo(config: rl_train.RLTrainConfig) -> Path:
        nonlocal captured_config
        captured_config = config
        return tmp_path / "final"

    monkeypatch.setattr(rl_train, "train_grpo", fake_train_grpo)

    result = runner.invoke(
        rl_cli.app,
        [
            "rl",
            "--checkpoint",
            "/tmp/sft-checkpoint",
            "--no-hidden-skill-gap-diagnostics",
            "--log-path",
            str(log_path),
            "--wandb",
            "--wandb-project",
            "my-rl-project",
            "--wandb-entity",
            "my-team",
            "--wandb-run-name",
            "my-run",
        ],
    )

    assert result.exit_code == 0
    assert captured_config is not None
    assert captured_config.no_wandb is False
    assert captured_config.resume_from is None
    assert captured_config.micro_batch_size == 3
    assert captured_config.max_grpo_micro_batch_tokens == MAX_GRPO_MICRO_BATCH_TOKENS
    assert captured_config.gradient_decomposition is True
    assert captured_config.subtract_skill_gap is False
    assert captured_config.train_on_skill_gap_only is False
    assert captured_config.g_star_p_path is None
    assert captured_config.store_gradient_vectors is False
    assert captured_config.gradient_checkpointing is False
    assert captured_config.hidden_skill_gap_diagnostics is False
    assert captured_config.wandb_project == "my-rl-project"
    assert captured_config.wandb_entity == "my-team"
    assert captured_config.wandb_run_name == "my-run"
    assert captured_config.compute_kl_at_end is True


@pytest.mark.heavy_deps
def test_rl_command_forwards_train_on_skill_gap_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rl_diversity_toy_companies.rl import train as rl_train

    log_path = tmp_path / "logs" / "rl"
    captured_config: rl_train.RLTrainConfig | None = None

    async def fake_train_grpo(config: rl_train.RLTrainConfig) -> Path:
        nonlocal captured_config
        captured_config = config
        return tmp_path / "final"

    monkeypatch.setattr(rl_train, "train_grpo", fake_train_grpo)

    result = runner.invoke(
        rl_cli.app,
        [
            "rl",
            "--checkpoint",
            "/tmp/sft-checkpoint",
            "--no-hidden-skill-gap-diagnostics",
            "--train-on-skill-gap-only",
            "--log-path",
            str(log_path),
        ],
    )

    assert result.exit_code == 0
    assert captured_config is not None
    assert captured_config.subtract_skill_gap is False
    assert captured_config.train_on_skill_gap_only is True


@pytest.mark.heavy_deps
def test_rl_command_can_disable_wandb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rl_diversity_toy_companies.rl import train as rl_train

    log_path = tmp_path / "logs" / "rl"
    captured_config: rl_train.RLTrainConfig | None = None

    async def fake_train_grpo(config: rl_train.RLTrainConfig) -> Path:
        nonlocal captured_config
        captured_config = config
        return tmp_path / "final"

    monkeypatch.setattr(rl_train, "train_grpo", fake_train_grpo)

    result = runner.invoke(
        rl_cli.app,
        [
            "rl",
            "--checkpoint",
            "/tmp/sft-checkpoint",
            "--no-hidden-skill-gap-diagnostics",
            "--log-path",
            str(log_path),
            "--no-wandb",
        ],
    )

    assert result.exit_code == 0
    assert captured_config is not None
    assert captured_config.no_wandb is True


@pytest.mark.heavy_deps
def test_g_star_p_sweep_command_builds_sweep_config_and_dispatches_to_run_g_star_p_sweep(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rl_diversity_toy_companies.rl import g_star_p_sweep

    run_dir = tmp_path / "sweep"
    captured_config: g_star_p_sweep.GStarPSweepConfig | None = None
    captured_dry_run: bool | None = None

    async def fake_run_g_star_p_sweep(config: g_star_p_sweep.GStarPSweepConfig, dry_run: bool) -> Path:
        nonlocal captured_config, captured_dry_run
        captured_config = config
        captured_dry_run = dry_run
        return config.run_dir

    monkeypatch.setattr(g_star_p_sweep, "run_g_star_p_sweep", fake_run_g_star_p_sweep)

    result = runner.invoke(
        rl_cli.app,
        [
            "g-star-p-sweep",
            "--checkpoint",
            "/tmp/sft-checkpoint",
            "--group-size",
            "4",
            "--combo-start",
            "8",
            "--combo-end",
            "16",
            "--skip-rollouts",
            "--run-dir",
            str(run_dir),
            "--run-name",
            "sweep-smoke",
            "--s3-prefix",
            "s3://my-bucket/sweep",
            "--no-wandb",
            "--dry-run",
            "--compute-grad-J",
        ],
    )

    assert result.exit_code == 0
    assert captured_dry_run is True
    assert captured_config is not None
    assert captured_config.checkpoint_path == "/tmp/sft-checkpoint"
    assert captured_config.base_model == "Qwen/Qwen3.5-4B"
    assert captured_config.group_size == 4
    assert captured_config.combo_start == 8
    assert captured_config.combo_end == 16
    assert captured_config.skip_rollouts is True
    assert captured_config.run_dir == run_dir
    assert captured_config.run_name == "sweep-smoke"
    assert captured_config.no_wandb is True
    assert captured_config.compute_grad_J is True
    assert captured_config.compute_grad_DC is False
    assert captured_config.s3_prefix == "s3://my-bucket/sweep"
