import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import hsg_diagnostics.launch as launch
import hsg_diagnostics.launching.launch_validation as validation
import pytest
from hsg_diagnostics.launching.launch_config import LaunchRequest
from hsg_diagnostics.launching.production_template import load_production_template_base


def _instance_request(tmp_path: Path) -> LaunchRequest:
    base = load_production_template_base(Path(__file__).parents[4])
    payload = base.model_dump(mode="python")
    payload["aws"].update(
        authentication_mode="instance_profile",
        workload_certificate_file=None,
        min_certificate_validity_hours=None,
        config_file=tmp_path.resolve() / "aws-config",
        expected_account_id="123456789012",
        expected_role_name="TrainerRole",
    )
    request = LaunchRequest.model_validate(payload)
    request.aws.config_file.write_text("[default]\nregion = eu-west-2\n", encoding="utf-8")
    return request


def test_instance_profile_uses_refreshable_credential_chain_without_a_certificate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _instance_request(tmp_path)
    launch._validate_aws_profile(request)
    environment = launch._aws_environment(request)
    identity = {
        "Account": "123456789012",
        "Arn": "arn:aws:sts::123456789012:assumed-role/TrainerRole/i-0123456789abcdef0",
        "UserId": "instance-session",
    }

    def read_identity(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert argv == ["aws", "sts", "get-caller-identity", "--output", "json"]
        assert kwargs["env"] is environment
        return subprocess.CompletedProcess(argv, 0, json.dumps(identity), "")

    monkeypatch.setattr(validation.subprocess, "run", read_identity)
    result = validation.validate_launch_authentication(
        launch._static_validation_request(request, request.resolve_execution_paths()),
        now_utc=datetime(2026, 9, 15, tzinfo=UTC),
        aws_environment=environment,
    )
    assert result.certificate_expiry_utc is None
    assert result.aws_identity.arn == identity["Arn"]
    assert {name: value for name, value in environment.items() if name.startswith("AWS_")} == {
        "AWS_CONFIG_FILE": request.aws.config_file.as_posix(),
        "AWS_PROFILE": "default",
        "AWS_SHARED_CREDENTIALS_FILE": "/dev/null",
    }


@pytest.mark.parametrize("region", ["eu-west-2", "eu-north-1"])
def test_instance_profile_accepts_a_named_profile_in_the_requested_region(tmp_path: Path, region: str) -> None:
    payload = _instance_request(tmp_path).model_dump(mode="python")
    payload["aws"].update(profile="hsg-instance", region=region)
    request = LaunchRequest.model_validate(payload)
    request.aws.config_file.write_text(f"[profile hsg-instance]\nregion = {region}\noutput = json\n", encoding="utf-8")

    launch._validate_aws_profile(request)


@pytest.mark.parametrize("setting", ["credential_process", "sso_session", "source_profile", "aws_access_key_id"])
def test_instance_profile_rejects_other_credential_sources(tmp_path: Path, setting: str) -> None:
    request = _instance_request(tmp_path)
    request.aws.config_file.write_text(f"[default]\nregion = eu-west-2\n{setting} = placeholder\n", encoding="utf-8")

    with pytest.raises(launch.LaunchOrchestrationError, match="credential or unsupported settings"):
        launch._validate_aws_profile(request)


def test_instance_profile_rejects_a_different_region(tmp_path: Path) -> None:
    request = _instance_request(tmp_path)
    request.aws.config_file.write_text("[default]\nregion = eu-north-1\n", encoding="utf-8")

    with pytest.raises(launch.LaunchOrchestrationError, match="region differs"):
        launch._validate_aws_profile(request)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("workload_certificate_file", Path("/tmp/certificate.pem"), "must not configure"),
        ("min_certificate_validity_hours", 72, "must not configure"),
        ("shared_credentials_file", Path("/tmp/credentials"), "must be /dev/null"),
    ],
)
def test_instance_profile_rejects_ambiguous_authentication_configuration(
    tmp_path: Path, field: str, value: object, error: str
) -> None:
    payload = _instance_request(tmp_path).model_dump(mode="python")
    payload["aws"][field] = value.resolve() if isinstance(value, Path) else value

    with pytest.raises(ValueError, match=error):
        LaunchRequest.model_validate(payload)


@pytest.mark.parametrize("invalid_identity", ["account", "role"])
def test_instance_profile_rejects_unexpected_aws_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid_identity: str
) -> None:
    request = _instance_request(tmp_path)
    identity = {
        "Account": "999999999999" if invalid_identity == "account" else "123456789012",
        "Arn": "arn:aws:sts::123456789012:assumed-role/OtherRole/i-0123456789abcdef0",
        "UserId": "instance-session",
    }
    monkeypatch.setattr(
        validation.subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, json.dumps(identity), ""),
    )

    with pytest.raises(ValueError, match="AWS account|expected role"):
        validation.validate_launch_authentication(
            launch._static_validation_request(request, request.resolve_execution_paths()),
            now_utc=datetime(2026, 9, 15, tzinfo=UTC),
            aws_environment=None,
        )


def test_aws_profile_validation_requires_the_workload_certificate_and_a_credential_process(tmp_path: Path) -> None:
    payload = load_production_template_base(Path(__file__).parents[4]).model_dump(mode="python")
    payload["aws"]["config_file"] = tmp_path.resolve() / "aws-config"
    payload["aws"]["workload_certificate_file"] = tmp_path.resolve() / "workload.pem"
    request = LaunchRequest.model_validate(payload)
    request.aws.config_file.write_text("[default]\nregion = eu-west-2\n", encoding="utf-8")
    with pytest.raises(launch.LaunchOrchestrationError, match="workload certificate is missing"):
        launch._validate_aws_profile(request)
    certificate = request.aws.workload_certificate_file
    assert certificate is not None
    certificate.write_bytes(b"certificate")
    with pytest.raises(launch.LaunchOrchestrationError, match="lacks credential_process"):
        launch._validate_aws_profile(request)


@pytest.mark.parametrize("enable_validation", [False, True])
def test_checkpoint_validation_environment_requires_explicit_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enable_validation: bool
) -> None:
    payload = _instance_request(tmp_path).model_dump(mode="python")
    metrics_directory = tmp_path.resolve() / "metrics"
    gate_directory = tmp_path.resolve() / "gate"
    monkeypatch.setenv("HSG_CHECKPOINT_METRICS_DIRECTORY", "/unrequested/metrics")
    monkeypatch.setenv("HSG_CHECKPOINT_GATE_DIRECTORY", "/unrequested/gate")
    monkeypatch.setenv("HSG_CHECKPOINT_GATE_STEP", "99")
    if enable_validation:
        payload["trainer"]["stop_after_steps"] = 3
        payload["checkpoint_validation"] = {
            "metrics_directory": metrics_directory,
            "gate_directory": gate_directory,
            "gate_step": 2,
        }
    request = LaunchRequest.model_validate(payload)
    inputs = launch._trainer_inputs(request, request.resolve_execution_paths())
    spec = launch.build_trainer_process_spec(inputs)
    checkpoint_environment = {
        name: value for name, value in spec.environment.values.items() if name.startswith("HSG_CHECKPOINT_")
    }
    if enable_validation:
        assert checkpoint_environment == {
            "HSG_CHECKPOINT_METRICS_DIRECTORY": metrics_directory.as_posix(),
            "HSG_CHECKPOINT_GATE_DIRECTORY": gate_directory.as_posix(),
            "HSG_CHECKPOINT_GATE_STEP": "2",
        }
        assert request.model_dump(mode="python")["checkpoint_validation"] == payload["checkpoint_validation"]
    else:
        assert checkpoint_environment == {}
        assert "checkpoint_validation" not in request.model_dump(mode="python")


@pytest.mark.parametrize("directory_field", ["metrics_directory", "gate_directory"])
def test_checkpoint_validation_rejects_artifacts_inside_run(tmp_path: Path, directory_field: str) -> None:
    request = _instance_request(tmp_path)
    payload = request.model_dump(mode="python")
    payload["trainer"]["stop_after_steps"] = 3
    validation_payload: dict[str, object] = {directory_field: request.paths.run_dir / "validation"}
    if directory_field == "gate_directory":
        validation_payload["gate_step"] = 2
    payload["checkpoint_validation"] = validation_payload
    with pytest.raises(ValueError, match="outside the run directory"):
        LaunchRequest.model_validate(payload)


@pytest.mark.parametrize("gate_step", [None, 0, 4])
def test_checkpoint_validation_rejects_missing_or_unreachable_gate_step(tmp_path: Path, gate_step: int | None) -> None:
    payload = _instance_request(tmp_path).model_dump(mode="python")
    payload["trainer"]["stop_after_steps"] = 3
    payload["checkpoint_validation"] = {"gate_directory": tmp_path.resolve() / "gate", "gate_step": gate_step}
    with pytest.raises(ValueError, match="configured together|greater than 0|within a controlled partial"):
        LaunchRequest.model_validate(payload)


def test_checkpoint_validation_requires_a_gate_after_the_resume_point(tmp_path: Path) -> None:
    request = _instance_request(tmp_path)
    payload = request.model_dump(mode="python")
    payload["identity"].update(mode="resume", resume_from_checkpoint=request.output_dir / "checkpoint-2")
    payload["trainer"]["stop_after_steps"] = 3
    payload["checkpoint_validation"] = {"gate_directory": tmp_path.resolve() / "gate", "gate_step": 2}
    with pytest.raises(ValueError, match="must follow the initial or resumed checkpoint"):
        LaunchRequest.model_validate(payload)


def test_resume_can_change_checkpoint_probes_without_overwriting_prior_request(tmp_path: Path) -> None:
    request = _instance_request(tmp_path)
    payload = request.model_dump(mode="python")
    payload["identity"].update(mode="resume", resume_from_checkpoint=request.output_dir / "checkpoint-1")
    payload["trainer"]["stop_after_steps"] = 3
    payload["checkpoint_validation"] = {
        "metrics_directory": tmp_path.resolve() / "first-metrics",
        "gate_directory": tmp_path.resolve() / "gate",
        "gate_step": 2,
    }
    interrupted = LaunchRequest.model_validate(payload)
    payload["checkpoint_validation"] = {"metrics_directory": tmp_path.resolve() / "resume-metrics"}
    resumed = LaunchRequest.model_validate(payload)
    payload["checkpoint_validation"] = None
    uninstrumented = LaunchRequest.model_validate(payload)

    assert (
        len({interrupted.worker_launch_request, resumed.worker_launch_request, uninstrumented.worker_launch_request})
        == 3
    )
    assert resumed.repository_commit == interrupted.repository_commit
    assert resumed.model == interrupted.model
    assert resumed.trainer == interrupted.trainer
    assert resumed.checkpoint_validation is not None
    assert resumed.checkpoint_validation.gate_step is None
    archived = launch._serialize_launch_request(resumed)
    assert b"resume-metrics" in archived
