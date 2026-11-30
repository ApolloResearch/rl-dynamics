from pathlib import Path

import pytest
from hsg_diagnostics.environment_setup.environment_rebuild import (
    Command,
    EnvironmentSetupError,
    EnvironmentSetupRequest,
    setup_environment,
)
from pydantic import ValidationError


class RecordingRunner:
    def __init__(self) -> None:
        self.commands: list[Command] = []

    def run(self, command: Command) -> None:
        self.commands.append(command)


def _request(tmp_path: Path) -> EnvironmentSetupRequest:
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    constraints = project_dir / "constraints.txt"
    constraints.write_text("trl==1.7.1\n", encoding="utf-8")
    uv_executable = tmp_path / "uv"
    uv_executable.write_text("", encoding="utf-8")
    return EnvironmentSetupRequest(
        schema_version=1,
        format="aisi_hsg_environment_setup_v1",
        project_dir=project_dir,
        virtual_env=tmp_path / "venvs" / "hsg",
        hf_home=tmp_path / "hf-cache",
        constraints_file=constraints,
        uv_executable=uv_executable,
        python_version="3.12.3",
        expected_cuda_devices=8,
        minimum_free_bytes=1,
    )


def test_setup_runs_direct_install_and_semantic_checks(tmp_path: Path) -> None:
    request = _request(tmp_path)
    runner = RecordingRunner()

    result = setup_environment(request, runner)

    assert result.virtual_env == request.virtual_env
    assert [command.label for command in runner.commands] == [
        "check-uv-version",
        "create-environment",
        "install-constraints",
        "apply-trl-workaround",
        "apply-trl-lora-generation",
        "apply-vllm-olmo3-compatibility",
        "check-packages",
        "check-runtime",
        "check-olmo3-rope",
        "check-trl-workaround",
        "check-trl-lora-generation",
        "check-vllm-olmo3-compatibility",
    ]
    assert runner.commands[2].argv[-1] == request.constraints_file.as_posix()
    assert runner.commands[3].argv[-1] == "hsg_diagnostics.environment_setup.trl_patches"
    assert runner.commands[4].argv[-1] == "hsg_diagnostics.environment_setup.trl_lora_patches"
    assert runner.commands[5].argv[-1] == "hsg_diagnostics.environment_setup.vllm_patches"
    assert runner.commands[-1].argv[-1] == "--check"


def test_setup_rejects_existing_virtual_environment(tmp_path: Path) -> None:
    request = _request(tmp_path)
    request.virtual_env.mkdir(parents=True)

    with pytest.raises(EnvironmentSetupError, match="must not exist"):
        setup_environment(request, RecordingRunner())


def test_request_rejects_environment_inside_project(tmp_path: Path) -> None:
    request = _request(tmp_path)
    payload = request.model_dump(mode="python")
    payload["virtual_env"] = request.project_dir / ".venv"

    with pytest.raises(ValidationError, match="disjoint"):
        EnvironmentSetupRequest.model_validate(payload)
