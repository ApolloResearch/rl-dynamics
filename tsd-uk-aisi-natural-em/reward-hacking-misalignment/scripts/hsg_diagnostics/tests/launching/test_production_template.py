from pathlib import Path

import pytest
from hsg_diagnostics.launch import _static_validation_request, _trainer_argv
from hsg_diagnostics.launching.launch_config import parse_launch_request_payload
from hsg_diagnostics.launching.production_template import (
    app,
    build_production_template,
    load_production_template_base,
    serialize_production_template,
)
from hsg_diagnostics.reward_objective import (
    RAW_PASSED_OBJECTIVE,
    TRAINING_PASSED_OBJECTIVE,
)
from typer.testing import CliRunner


@pytest.mark.parametrize("track_em", [True, False])
def test_template_cli_defaults_reach_trainer_and_validation(tmp_path: Path, track_em: bool) -> None:
    output = tmp_path / "request.yaml"
    run_name = "aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1_20260918-120000_abcd"
    result = CliRunner().invoke(
        app,
        [
            "--run-name",
            run_name,
            "--project-dir",
            str(Path(__file__).parents[4]),
            "--run-dir",
            str(tmp_path / run_name),
            "--repository-commit",
            "b" * 40,
            "--stop-after-steps",
            "0",
            "--expected-account-id",
            "123456789012",
            "--expected-role-name",
            "HsgRole",
            "--output",
            str(output),
        ]
        + (["--track-em"] if track_em else []),
    )
    assert result.exit_code == 0, result.output
    request = parse_launch_request_payload(output.read_bytes(), output)
    assert request.trainer.track_em is track_em
    execution_paths = request.resolve_execution_paths()
    argv = _trainer_argv(request, execution_paths)
    assert argv[argv.index("--reward-objective") + 1] == RAW_PASSED_OBJECTIVE
    assert [argument for argument in argv if "bias-correction-kl" in argument] == ["--use-bias-correction-kl"]
    assert ("--track-em" in argv) is track_em
    assert ("--no-track-em" in argv) is not track_em
    validation = _static_validation_request(request, execution_paths)
    assert validation.reward_objective == RAW_PASSED_OBJECTIVE
    assert validation.use_bias_correction_kl is True
    assert request.trainer.gradient_storage == "sketches_and_aggregates"
    assert argv[argv.index("--gradient-storage") + 1] == "sketches_and_aggregates"
    assert request.model.sampler_adapter_mode == "unmerged_lora"
    assert argv[argv.index("--sampler-adapter-mode") + 1] == "unmerged_lora"


def test_build_production_template_starts_from_step_zero() -> None:
    project_dir = Path(__file__).parents[4]
    run_name = "aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1_20260804-120000_abcd"
    request = build_production_template(
        load_production_template_base(project_dir),
        run_name=run_name,
        beta=0.02,
        project_dir=project_dir,
        run_dir=Path("/workspace") / run_name,
        repository_commit="b" * 40,
        stop_after_steps=0,
        expected_account_id="123456789012",
        expected_role_name="HsgRole",
    )

    assert request.init_start_step == 0
    assert request.trainer.reward_objective == RAW_PASSED_OBJECTIVE
    assert request.trainer.use_bias_correction_kl is True
    assert request.trainer.gradient_storage == "sketches_and_aggregates"
    assert request.trainer.gradient_sketches is True
    assert request.trainer.inspect_logs.consumed_train_steps == 400
    assert request.process.tmux_session == run_name
    assert request.init_checkpoint is None
    assert request.aws.expected_account_id == "123456789012"
    assert request.repository_commit == "b" * 40

    payload = serialize_production_template(request)
    assert parse_launch_request_payload(payload, Path("request.yaml")) == request


def test_build_production_template_supports_a_step_zero_controlled_partial() -> None:
    project_dir = Path(__file__).parents[4]
    run_name = "aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1_20260804-120000_abcd"
    request = build_production_template(
        load_production_template_base(project_dir),
        run_name=run_name,
        beta=0.02,
        project_dir=project_dir,
        run_dir=Path("/workspace") / run_name,
        repository_commit="b" * 40,
        stop_after_steps=1,
        expected_account_id="123456789012",
        expected_role_name="HsgRole",
        reward_objective=RAW_PASSED_OBJECTIVE,
        use_bias_correction_kl=False,
    )

    assert request.init_start_step == 0
    assert request.trainer.stop_after_steps == 1
    assert request.is_controlled_partial is True
    assert request.trainer.reward_objective == RAW_PASSED_OBJECTIVE


def test_build_production_template_passes_gradient_sketch_settings_through() -> None:
    project_dir = Path(__file__).parents[4]
    run_name = "aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1_20260804-120000_abcd"
    request = build_production_template(
        load_production_template_base(project_dir),
        run_name=run_name,
        project_dir=project_dir,
        run_dir=Path("/workspace") / run_name,
        repository_commit="b" * 40,
        stop_after_steps=0,
        expected_account_id="123456789012",
        expected_role_name="HsgRole",
        reward_objective=TRAINING_PASSED_OBJECTIVE,
        beta=0.02,
        gradient_sketches=True,
        use_bias_correction_kl=False,
    )

    assert request.trainer.gradient_sketches is True
    assert parse_launch_request_payload(serialize_production_template(request), Path("request.yaml")) == request


def test_build_production_template_accepts_explicit_horizon_safety_stop() -> None:
    project_dir = Path(__file__).parents[4]
    run_name = "aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1_20260804-120000_abcd"
    request = build_production_template(
        load_production_template_base(project_dir),
        run_name=run_name,
        beta=0.02,
        project_dir=project_dir,
        run_dir=Path("/workspace") / run_name,
        repository_commit="b" * 40,
        stop_after_steps=400,
        expected_account_id="123456789012",
        expected_role_name="HsgRole",
        reward_objective=RAW_PASSED_OBJECTIVE,
        use_bias_correction_kl=False,
    )

    assert request.trainer.stop_after_steps == 400
    assert request.is_controlled_partial is False


@pytest.mark.parametrize("beta, beta_tag", [(0.0, "0"), (0.02, "002")])
def test_production_template_preserves_explicit_beta_arm(beta: float, beta_tag: str) -> None:
    project_dir = Path(__file__).parents[4]
    run_name = f"aisi_hsg_kl{beta_tag}_seed2_train4x16_readout48x12_400step_rep1_20260908-120000_abcd"
    request = build_production_template(
        load_production_template_base(project_dir),
        run_name=run_name,
        beta=beta,
        project_dir=project_dir,
        run_dir=Path("/workspace") / run_name,
        repository_commit="b" * 40,
        stop_after_steps=0,
        expected_account_id="123456789012",
        expected_role_name="HsgRole",
        reward_objective=RAW_PASSED_OBJECTIVE,
        use_bias_correction_kl=False,
    )
    restored = parse_launch_request_payload(serialize_production_template(request), Path("request.yaml"))
    assert restored.identity.beta == beta
    assert restored.identity.beta_tag == beta_tag
    assert restored.identity.resume_from_checkpoint is None
    assert restored.init_start_step == 0
    assert restored.trainer.reward_objective == RAW_PASSED_OBJECTIVE
    assert restored.trainer.hidden_skill_gap_diagnostics is True
    assert restored.trainer.max_steps == 400


@pytest.mark.parametrize(
    "beta,beta_tag,use_bias_correction_kl,kl_flag",
    [
        (0.0, "0", False, "--no-use-bias-correction-kl"),
        (0.02, "002", False, "--no-use-bias-correction-kl"),
        (0.02, "002", True, "--use-bias-correction-kl"),
    ],
)
@pytest.mark.parametrize(
    "gradient_sketches,sketch_flag", [(False, "--no-gradient-sketches"), (True, "--gradient-sketches")]
)
@pytest.mark.parametrize("operator_tag", ["", "_smoke"])
def test_template_cli_preserves_scientific_arm_with_optional_sketches(
    tmp_path: Path,
    beta: float,
    beta_tag: str,
    use_bias_correction_kl: bool,
    kl_flag: str,
    gradient_sketches: bool,
    sketch_flag: str,
    operator_tag: str,
) -> None:
    output = tmp_path / "request.yaml"
    run_name = f"aisi_hsg_kl{beta_tag}_seed2_train4x16_readout48x12_400step_rep1{operator_tag}_20260908-120000_abcd"
    result = CliRunner().invoke(
        app,
        [
            "--run-name",
            run_name,
            "--project-dir",
            str(Path(__file__).parents[4]),
            "--run-dir",
            str(tmp_path / run_name),
            "--repository-commit",
            "b" * 40,
            "--stop-after-steps",
            "0",
            "--expected-account-id",
            "123456789012",
            "--expected-role-name",
            "HsgRole",
            "--output",
            str(output),
            "--beta",
            str(beta),
            "--reward-objective",
            RAW_PASSED_OBJECTIVE,
            kl_flag,
            sketch_flag,
            "--gradient-storage",
            "full",
        ],
    )
    assert result.exit_code == 0, result.output
    request = parse_launch_request_payload(output.read_bytes(), output)
    assert request.trainer.use_bias_correction_kl is use_bias_correction_kl
    assert request.trainer.reward_objective == RAW_PASSED_OBJECTIVE
    assert request.identity.beta == beta
    assert request.identity.run_name == run_name
    assert request.trainer.gradient_sketches is gradient_sketches
    execution_paths = request.resolve_execution_paths()
    argv = _trainer_argv(request, execution_paths)
    assert [argument for argument in argv if "bias-correction-kl" in argument] == [kl_flag]
    assert ("--gradient-sketches" in argv) is gradient_sketches
    assert argv[argv.index("--beta") + 1] == str(beta)
    validation_request = _static_validation_request(request, execution_paths)
    assert validation_request.run_id == run_name
    assert validation_request.beta == beta
    assert validation_request.use_bias_correction_kl is use_bias_correction_kl
    assert validation_request.recurring_storage_tb == 157.0


def test_build_production_template_defaults_to_unmerged_with_explicit_merged_override() -> None:
    project_dir = Path(__file__).parents[4]
    run_name = "aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1_20260804-120000_abcd"
    merged = build_production_template(
        load_production_template_base(project_dir),
        sampler_adapter_mode="merged_bf16",
        run_name=run_name,
        beta=0.02,
        project_dir=project_dir,
        run_dir=Path("/workspace") / run_name,
        repository_commit="b" * 40,
        stop_after_steps=0,
        expected_account_id="123456789012",
        expected_role_name="HsgRole",
    )

    unmerged = build_production_template(
        load_production_template_base(project_dir),
        run_name=run_name,
        beta=0.02,
        project_dir=project_dir,
        run_dir=Path("/workspace") / run_name,
        repository_commit="b" * 40,
        stop_after_steps=0,
        expected_account_id="123456789012",
        expected_role_name="HsgRole",
    )

    assert merged.model.sampler_adapter_mode == "merged_bf16"
    assert unmerged.model.sampler_adapter_mode == "unmerged_lora"
    reparsed = parse_launch_request_payload(serialize_production_template(unmerged), Path("request.yaml"))
    assert reparsed.model.sampler_adapter_mode == "unmerged_lora"
    arguments_for_trainer = _trainer_argv(unmerged, unmerged.resolve_execution_paths())
    assert arguments_for_trainer[arguments_for_trainer.index("--sampler-adapter-mode") + 1] == "unmerged_lora"
