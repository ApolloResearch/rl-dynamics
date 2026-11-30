import hashlib
import json
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import pytest
import yaml
from hsg_diagnostics.attempts_and_resume import recover_checkpoint_gate as recovery
from hsg_diagnostics.attempts_and_resume.recovery_gate_boundary import GateBoundary
from hsg_diagnostics.attempts_and_resume.recovery_label_cache import LabelCacheRecoveryPlan
from hsg_diagnostics.attempts_and_resume.recovery_local import LocalRecoveryPlan, file_sha256
from hsg_diagnostics.attempts_and_resume.recovery_s3 import RecoveryPlan
from hsg_diagnostics.launch import ExecutionSourceManifest, LaunchOrchestrationError
from hsg_diagnostics.launching.launch_config import LaunchRequest, load_launch_request
from pydantic import BaseModel
from typer.testing import CliRunner

_HELPER_PATH = Path("scripts/hsg_diagnostics/attempts_and_resume/recover_checkpoint_gate.py")
_NATIVE_IDENTITY_REQUIRED = "this bounded validation helper requires the approved native EC2 instance profile"


class SourceCase(BaseModel):
    request: LaunchRequest
    request_path: Path
    plan_path: Path
    helper_path: Path
    output_directory: Path

    def arguments(self, operation: str) -> list[str]:
        common = [operation, "--request", str(self.request_path)]
        if operation == "plan":
            return [*common, "--output", str(self.output_directory / "plan.json")]
        return [
            *common,
            "--plan",
            str(self.plan_path),
            "--expected-plan-sha256",
            file_sha256(self.plan_path),
            "--archive-directory",
            str(self.output_directory),
        ]


def _write_reviewed_plan(case: SourceCase) -> None:
    # Source preflight precedes gate validation. This inventory is structurally valid but has no recoverable files.
    plan = recovery.GateRecoveryPlan(
        request_sha256=file_sha256(case.request_path),
        boundary=GateBoundary(
            run_root=case.request.paths.run_dir,
            optimizer_step=1,
            candidate_step=2,
            attempt_id="a" * 32,
            protected_files=[],
            absent_relative_paths=[],
            remote_absent_relative_roots=[],
            quarantine_relative_roots=[],
            label_set_root="behaviors/unfaithful_cot/unfaithful_cot_v4/step_000001",
            gate_ready=[],
        ),
        labels=LabelCacheRecoveryPlan(
            policy="regenerate_all_uncommitted_labels",
            optimizer_step=1,
            label_set_relative_path="behaviors/unfaithful_cot/unfaithful_cot_v4/step_000001",
            shared_definition_relative_path="behaviors/unfaithful_cot/unfaithful_cot_v4/definition.json",
            expected_rollout_ids=(),
            remove_relative_paths=(),
            retained_label_count=0,
            regenerated_training_label_count=64,
            regenerated_readout_label_count=576,
            diagnostic_labels_may_change=True,
        ),
        local=LocalRecoveryPlan(run_root=case.request.paths.run_dir, relative_roots=(), entries=()),
        remote=RecoveryPlan(
            bucket=urlsplit(case.request.storage.s3_run_root).netloc, prefixes=("run/failed-update/",), objects=()
        ),
    )
    case.plan_path.write_text(plan.model_dump_json())


def _freeze_source(request: LaunchRequest) -> LaunchRequest:
    original_helper = request.paths.project_dir / _HELPER_PATH
    frozen_helper = request.execution_source_dir / _HELPER_PATH
    frozen_helper.parent.mkdir(parents=True)
    shutil.copyfile(original_helper, frozen_helper)
    request.execution_source_archive.parent.mkdir(parents=True)
    with tarfile.open(request.execution_source_archive, "w") as archive:
        archive.add(request.execution_source_dir, arcname="execution-source")
    tree_record = (
        json.dumps(
            {
                "path": _HELPER_PATH.as_posix(),
                "size_bytes": frozen_helper.stat().st_size,
                "sha256": file_sha256(frozen_helper),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        + b"\n"
    )
    manifest = ExecutionSourceManifest(
        format="aisi_hsg_execution_source_v1",
        repository_commit=request.repository_commit,
        project_repository_path=".",
        archive_sha256=file_sha256(request.execution_source_archive),
        tree_sha256=hashlib.sha256(tree_record).hexdigest(),
        file_count=1,
    )
    request.execution_source_manifest.write_text(manifest.model_dump_json())
    payload = request.model_dump(mode="json")
    payload["paths"]["project_dir"] = str(request.execution_source_dir)
    worker_request = LaunchRequest.model_validate(payload)
    worker_request.worker_launch_request.parent.mkdir(parents=True)
    worker_request.worker_launch_request.write_text(yaml.safe_dump(worker_request.model_dump(mode="json")))
    return worker_request


@pytest.fixture
def source_case(tmp_path: Path, source_kind: Literal["git", "frozen"], monkeypatch: pytest.MonkeyPatch) -> SourceCase:
    repository = (tmp_path / "source").resolve()
    helper = repository / _HELPER_PATH
    helper.parent.mkdir(parents=True)
    helper.write_text("SOURCE = 'pinned'\n")
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    subprocess.run(["git", "-C", str(repository), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    commit = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    template = Path(__file__).parents[2] / "launching/configs/production_template_base_v3.yaml"
    payload = load_launch_request(template).model_dump(mode="json")
    payload["repository_commit"] = commit
    payload["paths"]["project_dir"] = str(repository)
    payload["paths"]["run_dir"] = str(tmp_path / payload["identity"]["run_name"])
    request = LaunchRequest.model_validate(payload)
    if source_kind == "frozen":
        request = _freeze_source(request)
    case = SourceCase(
        request=request,
        request_path=tmp_path / "request.yaml",
        plan_path=tmp_path / "reviewed-plan.json",
        helper_path=request.paths.project_dir / _HELPER_PATH,
        output_directory=tmp_path / "recovery",
    )
    case.request_path.write_text(yaml.safe_dump(request.model_dump(mode="json")))
    _write_reviewed_plan(case)
    # __file__ represents the process's actual imported helper; all source validation uses real files and Git.
    monkeypatch.setattr(recovery, "__file__", str(case.helper_path))
    return case


@pytest.mark.parametrize("source_kind", ["git", "frozen"])
@pytest.mark.parametrize("operation", ["plan", "apply"])
def test_matching_source_reaches_native_identity_validation(source_case: SourceCase, operation: str) -> None:
    result = CliRunner().invoke(recovery.app, source_case.arguments(operation))

    assert result.exit_code == 1
    assert type(result.exception) is ValueError
    assert str(result.exception) == _NATIVE_IDENTITY_REQUIRED
    assert not source_case.output_directory.exists()


@pytest.mark.parametrize("source_kind", ["git", "frozen"])
@pytest.mark.parametrize("operation", ["plan", "apply"])
def test_wrong_executing_helper_is_rejected_before_aws(
    source_case: SourceCase, operation: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(recovery, "__file__", str(tmp_path / "old-checkout" / _HELPER_PATH))

    result = CliRunner().invoke(recovery.app, source_case.arguments(operation))

    assert result.exit_code == 1
    assert type(result.exception) is ValueError
    assert str(result.exception) == "recovery helper project directory differs from the launch request"
    assert not source_case.output_directory.exists()


@pytest.mark.parametrize("source_kind", ["git"])
@pytest.mark.parametrize("operation", ["plan", "apply"])
@pytest.mark.parametrize("source_change", ["commit", "tracked", "untracked"])
def test_changed_git_source_is_rejected_before_aws(source_case: SourceCase, operation: str, source_change: str) -> None:
    if source_change == "commit":
        payload = source_case.request.model_dump(mode="json")
        payload["repository_commit"] = "f" * 40
        source_case.request_path.write_text(yaml.safe_dump(payload))
        _write_reviewed_plan(source_case)
        expected_error = "execution source HEAD differs from the launch request:"
    else:
        path = (
            source_case.helper_path
            if source_change == "tracked"
            else source_case.request.paths.project_dir / "extra.py"
        )
        path.write_text("SOURCE = 'changed'\n")
        expected_error = "execution source contains tracked or untracked changes under project_dir:"

    result = CliRunner().invoke(recovery.app, source_case.arguments(operation))

    assert result.exit_code == 1
    assert isinstance(result.exception, LaunchOrchestrationError)
    assert str(result.exception).startswith(expected_error)
    assert not source_case.output_directory.exists()


@pytest.mark.parametrize("source_kind", ["frozen"])
@pytest.mark.parametrize("operation", ["plan", "apply"])
@pytest.mark.parametrize(
    ("source_change", "expected_error"),
    [
        ("tree", "execution source tree differs from its archived manifest"),
        ("archive", "execution source archive SHA-256 differs from its manifest"),
        ("request", "worker launch request differs from the request being executed"),
    ],
)
def test_changed_frozen_source_is_rejected_before_aws(
    source_case: SourceCase, operation: str, source_change: str, expected_error: str
) -> None:
    if source_change == "tree":
        source_case.helper_path.write_text("SOURCE = 'changed'\n")
    elif source_change == "archive":
        source_case.request.execution_source_archive.write_bytes(b"changed")
    else:
        payload = source_case.request.model_dump(mode="json")
        payload["environment"]["hf_home"] = "/different-cache"
        source_case.request.worker_launch_request.write_text(yaml.safe_dump(payload))

    result = CliRunner().invoke(recovery.app, source_case.arguments(operation))

    assert result.exit_code == 1
    assert isinstance(result.exception, LaunchOrchestrationError)
    assert str(result.exception) == expected_error
    assert not source_case.output_directory.exists()


@pytest.mark.parametrize("source_kind", ["git"])
def test_changed_request_digest_is_rejected_before_source_validation(source_case: SourceCase) -> None:
    source_case.request_path.write_text("changed")
    source_case.helper_path.write_text("SOURCE = 'changed'\n")

    result = CliRunner().invoke(recovery.app, source_case.arguments("apply"))

    assert result.exit_code == 1
    assert type(result.exception) is ValueError
    assert str(result.exception) == "launch request changed after recovery planning"
    assert not source_case.output_directory.exists()
