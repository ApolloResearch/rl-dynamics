import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import hsg_diagnostics.launching.launch_validation as validation
import pytest
from hsg_diagnostics.launch import _static_validation_request
from hsg_diagnostics.launching.launch_validation import AwsCallerIdentity, InstrumentationValidationRequest
from hsg_diagnostics.launching.production_template import load_production_template_base
from hsg_diagnostics.site_config import site


@pytest.mark.parametrize("preflight", [validation.validate_static_launch, validation.validate_worker_launch_read_only])
def test_launch_preflights_reject_unreadable_memory_counters_before_package_or_gpu_checks(
    preflight: Callable[[validation.LaunchValidationRequest], object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unreadable_host_memory() -> None:
        raise FileNotFoundError("required cgroup memory counter is unavailable")

    def unexpected_environment_check() -> None:
        pytest.fail("memory telemetry must be validated before package or GPU checks")

    monkeypatch.setattr(validation, "_validate_paths", lambda _request: None)
    monkeypatch.setattr(validation, "capture_host_memory_snapshot", unreadable_host_memory)
    monkeypatch.setattr(validation, "_validate_critical_packages", unexpected_environment_check)
    monkeypatch.setattr(validation.torch.cuda, "device_count", unexpected_environment_check)

    with pytest.raises(FileNotFoundError, match="required cgroup memory counter is unavailable"):
        preflight(validation.LaunchValidationRequest.model_construct())


def test_critical_distributions_pin_transformers_5_15() -> None:
    assert validation._CRITICAL_DISTRIBUTIONS["transformers"] == "5.15.0"


def test_cached_tokenizer_uses_reviewed_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    observed: dict[str, object] = {}
    tokenizer = object()

    def fake_from_pretrained(model_name: str, **kwargs: object) -> object:
        observed.update(model_name=model_name, **kwargs)
        return tokenizer

    monkeypatch.setattr(validation.AutoTokenizer, "from_pretrained", fake_from_pretrained)
    monkeypatch.setattr(validation, "PreTrainedTokenizerBase", object)

    assert validation._load_cached_tokenizer() is tokenizer
    assert observed == {
        "model_name": "allenai/Olmo-3.1-32B-Instruct-SFT",
        "revision": "152782ecc41a86c5cbe3fb6afa68bd90934de48a",
        "local_files_only": True,
    }


def test_validate_aws_identity_accepts_expected_assumed_role() -> None:
    identity = AwsCallerIdentity(
        account="123456789012",
        arn="arn:aws:sts::123456789012:assumed-role/HsgRole/session-1",
        user_id="id",
    )

    validation._validate_aws_identity(identity, "123456789012", "HsgRole")


def test_validate_aws_identity_rejects_wrong_account() -> None:
    identity = AwsCallerIdentity(
        account="999999999999",
        arn="arn:aws:sts::999999999999:assumed-role/HsgRole/session-1",
        user_id="id",
    )

    with pytest.raises(ValueError, match="AWS account"):
        validation._validate_aws_identity(identity, "123456789012", "HsgRole")


def test_certificate_check_uses_expiry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    certificate = tmp_path / "workload.pem"
    certificate.write_text("certificate", encoding="utf-8")
    observed_argv: list[str] = []

    def fake_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        observed_argv.extend(argv)
        return subprocess.CompletedProcess(argv, 0, "notAfter=Aug 10 00:00:00 2026 GMT\n", "")

    monkeypatch.setattr(validation.subprocess, "run", fake_run)
    expiry = validation._validate_certificate_horizon(
        certificate,
        72,
        now_utc=datetime(2026, 8, 4, tzinfo=UTC),
    )

    assert expiry == datetime(2026, 8, 10, tzinfo=UTC)
    assert "-enddate" in observed_argv
    assert "-outform" not in observed_argv


def test_certificate_check_rejects_short_horizon(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    certificate = tmp_path / "workload.pem"
    certificate.write_text("certificate", encoding="utf-8")
    monkeypatch.setattr(
        validation.subprocess,
        "run",
        lambda argv, **_kwargs: subprocess.CompletedProcess(
            argv,
            0,
            "notAfter=Aug 05 00:00:00 2026 GMT\n",
            "",
        ),
    )

    with pytest.raises(ValueError, match="below required"):
        validation._validate_certificate_horizon(
            certificate,
            72,
            now_utc=datetime(2026, 8, 4, tzinfo=UTC),
        )


def test_s3_uri_split_is_structural() -> None:
    assert validation._split_s3_uri("s3://bucket/path/to/run") == ("bucket", "path/to/run")


def test_s3_uri_split_rejects_missing_key() -> None:
    with pytest.raises(ValueError, match="invalid S3 URI"):
        validation._split_s3_uri("s3://bucket")


@pytest.mark.parametrize("beta, beta_tag", [(0.0, "0"), (0.02, "002")])
def test_instrumentation_preflight_accepts_matching_beta_arm(beta: float, beta_tag: str) -> None:
    base = load_production_template_base(Path(__file__).parents[4])
    run_id = f"aisi_hsg_kl{beta_tag}_seed2_train4x16_readout48x12_400step_rep1_20260908-120000_abcd"
    s3_root = site().run_root(run_id)
    request = InstrumentationValidationRequest(
        execution_root=Path("/workspace/execution"),
        accelerate_config=base.paths.accelerate_config,
        deepspeed_config=base.paths.deepspeed_config,
        base_deepspeed_config=base.paths.base_deepspeed_config,
        readout_config=base.paths.readout_config,
        stream_manifest=Path("/workspace/stream_manifest.json"),
        expected_grpo_config=base.paths.expected_grpo_config,
        beta=beta,
        hidden_skill_gap_diagnostics=True,
        async_generation=True,
        readout_group_size=12,
        hidden_skill_gap_every=1,
        per_rollout_gradient_dtype="bf16",
        gradient_s3_prefix=f"{s3_root}/gradients",
        s3_prefix=f"{s3_root}/run",
        continuous_gradient_upload=True,
        checkpoint_s3_sync=True,
        delete_local_gradient_shards_after_upload=True,
        model_name=base.model.name,
        run_id=run_id,
        output_dir=Path("/workspace") / run_id / "run" / "checkpoints",
        max_steps=400,
        world_size=4,
        trainer_gpu_count=4,
        vllm_gpu_count=4,
        gpu_assignments_disjoint=True,
        inspect_logs=validation.InspectLogExpectations.model_validate(base.trainer.inspect_logs.model_dump()),
        activation_offload_headroom_bytes=16_106_127_360,
    )
    assert request.beta == beta
    mismatched = request.model_dump()
    mismatched["beta"] = 0.02 if beta == 0.0 else 0.0
    with pytest.raises(ValueError, match="run_id beta tag does not match beta"):
        InstrumentationValidationRequest.model_validate(mismatched)


@pytest.mark.parametrize("use_bias_correction_kl", [False, True])
def test_resolved_configuration_must_match_requested_kl_estimator(use_bias_correction_kl: bool) -> None:
    project_dir = Path(__file__).parents[4]
    base = load_production_template_base(project_dir)
    base = base.model_copy(
        update={
            "trainer": base.trainer.model_copy(update={"use_bias_correction_kl": use_bias_correction_kl}),
            "paths": base.paths.model_copy(update={"project_dir": project_dir}),
        }
    )
    request = _static_validation_request(base, base.resolve_execution_paths())
    actual = dict(validation._validate_expected_grpo_config(request.expected_grpo_config).expected)
    actual.update(
        beta=request.beta,
        output_dir=request.output_dir.as_posix(),
        run_name=request.run_id,
        use_bias_correction_kl=use_bias_correction_kl,
        reward_weights=[1.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    validation._validate_resolved_grpo_config(request, actual)

    actual["use_bias_correction_kl"] = not use_bias_correction_kl
    with pytest.raises(ValueError, match="use_bias_correction_kl"):
        validation._validate_resolved_grpo_config(request, actual)
