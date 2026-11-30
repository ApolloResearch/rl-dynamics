from pathlib import Path
from typing import Literal

import pytest
import yaml
from hsg_diagnostics.constants import LEGACY_READOUT_GRADIENT_KIND, READOUT_GRADIENT_KIND
from hsg_diagnostics.launch import (
    LaunchOrchestrationError,
    _trainer_argv,
    validate_request_read_only,
    validate_resume_instrumentation,
)
from hsg_diagnostics.launching.launch_config import LaunchRequest, load_launch_request
from hsg_diagnostics.launching.production_template import app, serialize_production_template
from hsg_diagnostics.storage_and_upload.async_state import InstrumentationRunConfig, RunConfigArtifact
from hsg_diagnostics.storage_and_upload.storage_policy import GradientStorage
from typer.testing import CliRunner


def _request(tmp_path: Path, *, mode: Literal["fresh", "resume"]) -> LaunchRequest:
    project_dir = Path(__file__).parents[4]
    base = load_launch_request(
        project_dir / "scripts/hsg_diagnostics/launching/configs/production_template_base_v3.yaml"
    )
    payload = base.model_dump(mode="python")
    run_dir = tmp_path / base.identity.run_name
    payload["paths"].update(project_dir=project_dir, run_dir=run_dir)
    payload["identity"].update(
        mode=mode,
        resume_from_checkpoint=run_dir / "run/checkpoints/checkpoint-1" if mode == "resume" else None,
    )
    return LaunchRequest.model_validate(payload)


def _saved_run(request: LaunchRequest, *, storage: GradientStorage, sketches: bool) -> RunConfigArtifact:
    return RunConfigArtifact(
        run_id=request.identity.run_name,
        repository_commit="a" * 40,
        accounting_schema_version="loss_faithful_v1",
        instrumentation=InstrumentationRunConfig(
            hidden_skill_gap_diagnostics=True,
            async_generation=True,
            readout_config="readout.yaml",
            readout_group_size=12,
            gradient_s3_prefix=request.gradient_s3_prefix,
            continuous_gradient_upload=True,
            delete_local_gradient_shards_after_upload=True,
            per_rollout_gradient_dtype="bf16",
            hidden_skill_gap_every=1,
            stream_manifest="stream.json",
            activation_offload_headroom_bytes=16106127360,
            gradient_storage=storage,
            gradient_sketches=sketches,
            readout_gradient_kind=READOUT_GRADIENT_KIND,
        ),
        resolved_grpo_config={"seed": 2},
    )


@pytest.mark.parametrize("mode", ["fresh", "resume"])
def test_old_launch_yaml_preserves_full_storage(mode: Literal["fresh", "resume"], tmp_path: Path) -> None:
    payload = _request(tmp_path, mode=mode).model_dump(mode="python")
    for field in ("gradient_storage", "gradient_scratch_dir", "gradient_scratch_limit_gib", "gradient_sketches"):
        payload["trainer"].pop(field)
    request = LaunchRequest.model_validate(payload)

    assert request.trainer.gradient_storage == "full"
    assert request.trainer.gradient_sketches is False
    argv = _trainer_argv(request, request.resolve_execution_paths())
    assert argv[argv.index("--gradient-storage") + 1] == "full"
    assert "--no-gradient-sketches" in argv


@pytest.mark.parametrize("storage", ["sketches", "full", "sketches_and_aggregates"])
def test_launch_argv_carries_storage_and_scratch_budget(storage: GradientStorage, tmp_path: Path) -> None:
    payload = _request(tmp_path, mode="fresh").model_dump(mode="python")
    scratch_dir = tmp_path / "scratch" / "owned-run"
    payload["trainer"].update(
        gradient_storage=storage, gradient_scratch_dir=scratch_dir, gradient_scratch_limit_gib=450.0
    )
    request = LaunchRequest.model_validate(payload)
    argv = _trainer_argv(request, request.resolve_execution_paths())

    assert argv[argv.index("--gradient-storage") + 1] == storage
    assert argv[argv.index("--gradient-scratch-dir") + 1] == str(scratch_dir)
    assert argv[argv.index("--gradient-scratch-limit-gib") + 1] == "450.0"
    assert "--gradient-sketches" in argv
    assert argv[argv.index("--seed") + 1] == "2"


@pytest.mark.parametrize("budget", [0.0, -1.0, float("inf"), float("nan")])
def test_launch_rejects_invalid_scratch_budget(budget: float, tmp_path: Path) -> None:
    payload = _request(tmp_path, mode="fresh").model_dump(mode="python")
    payload["trainer"]["gradient_scratch_limit_gib"] = budget
    with pytest.raises(ValueError, match="gradient_scratch_limit_gib"):
        LaunchRequest.model_validate(payload)


@pytest.mark.parametrize("location", ["inside", "symlink"])
def test_scratch_must_be_disjoint_from_the_archived_run(location: str, tmp_path: Path) -> None:
    request = _request(tmp_path, mode="fresh")
    request.paths.run_dir.mkdir()
    if location == "inside":
        scratch = request.paths.run_dir / "scratch"
    else:
        scratch = tmp_path / "scratch-link"
        scratch.symlink_to(request.paths.run_dir, target_is_directory=True)
    payload = request.model_dump(mode="python")
    payload["trainer"]["gradient_scratch_dir"] = scratch
    with pytest.raises(ValueError, match="[Gg]radient[_ ]scratch"):
        LaunchRequest.model_validate(payload)


def test_scratch_can_use_parent_disk_with_an_isolated_run_namespace(tmp_path: Path) -> None:
    payload = _request(tmp_path, mode="fresh").model_dump(mode="python")
    payload["trainer"]["gradient_scratch_dir"] = tmp_path
    request = LaunchRequest.model_validate(payload)
    assert request.trainer.gradient_scratch_dir == tmp_path


@pytest.mark.parametrize("storage", ["sketches", "sketches_and_aggregates"])
def test_sketch_storage_refuses_disabled_sketch_capture(storage: GradientStorage, tmp_path: Path) -> None:
    payload = _request(tmp_path, mode="fresh").model_dump(mode="python")
    payload["trainer"].update(gradient_storage=storage, gradient_sketches=False)
    with pytest.raises(ValueError, match="gradient storage requires gradient_sketches"):
        LaunchRequest.model_validate(payload)


@pytest.mark.parametrize("sketches", [False, True])
def test_saved_run_without_storage_field_resumes_as_full(sketches: bool, tmp_path: Path) -> None:
    payload = _request(tmp_path, mode="resume").model_dump(mode="python")
    payload["trainer"].update(gradient_storage="full", gradient_sketches=sketches)
    request = LaunchRequest.model_validate(payload)
    saved = _saved_run(request, storage="full", sketches=sketches).model_dump(mode="json")
    for field in ("gradient_storage", "gradient_scratch_dir", "gradient_scratch_limit_gib"):
        saved["instrumentation"].pop(field)
    request.run_artifact_dir.mkdir(parents=True)
    (request.run_artifact_dir / "config.yaml").write_text(yaml.safe_dump(saved))

    validate_resume_instrumentation(request)


@pytest.mark.parametrize("has_estimator_field", [False, True])
def test_legacy_readout_resume_fails_before_environment_work(has_estimator_field: bool, tmp_path: Path) -> None:
    request = _request(tmp_path, mode="resume")
    saved = _saved_run(
        request, storage=request.trainer.gradient_storage, sketches=request.trainer.gradient_sketches
    ).model_dump(mode="json")
    if has_estimator_field:
        saved["instrumentation"]["readout_gradient_kind"] = LEGACY_READOUT_GRADIENT_KIND
    else:
        saved["instrumentation"].pop("readout_gradient_kind")
    historical = RunConfigArtifact.model_validate(saved)
    assert historical.instrumentation.readout_gradient_kind == LEGACY_READOUT_GRADIENT_KIND
    request.run_artifact_dir.mkdir(parents=True)
    config_path = request.run_artifact_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(saved))
    original_config = config_path.read_bytes()
    request_path = tmp_path / "request.yaml"
    request_path.write_bytes(serialize_production_template(request))

    with pytest.raises(LaunchOrchestrationError, match="require sequence importance sampling.*; start a fresh run"):
        validate_request_read_only(request_path)

    assert config_path.read_bytes() == original_config


@pytest.mark.parametrize(
    "stored,requested",
    [
        ("full", "sketches"),
        ("sketches", "full"),
        ("sketches", "sketches_and_aggregates"),
        ("sketches_and_aggregates", "sketches"),
        ("full", "sketches_and_aggregates"),
        ("sketches_and_aggregates", "full"),
    ],
)
def test_resume_storage_change_fails_before_environment_work(
    stored: GradientStorage, requested: GradientStorage, tmp_path: Path
) -> None:
    payload = _request(tmp_path, mode="resume").model_dump(mode="python")
    payload["trainer"]["gradient_storage"] = requested
    request = LaunchRequest.model_validate(payload)
    request.run_artifact_dir.mkdir(parents=True)
    saved = _saved_run(request, storage=stored, sketches=True).model_dump(mode="json")
    (request.run_artifact_dir / "config.yaml").write_text(yaml.safe_dump(saved))
    request_path = tmp_path / "request.yaml"
    request_path.write_bytes(serialize_production_template(request))

    with pytest.raises(LaunchOrchestrationError, match="resume gradient storage differs"):
        validate_request_read_only(request_path)


def test_resume_cannot_disable_sketches_from_a_dual_write_run(tmp_path: Path) -> None:
    payload = _request(tmp_path, mode="resume").model_dump(mode="python")
    payload["trainer"].update(gradient_storage="full", gradient_sketches=False)
    request = LaunchRequest.model_validate(payload)
    request.run_artifact_dir.mkdir(parents=True)
    saved = _saved_run(request, storage="full", sketches=True)
    (request.run_artifact_dir / "config.yaml").write_text(yaml.safe_dump(saved.model_dump(mode="json")))

    with pytest.raises(LaunchOrchestrationError, match="resume gradient sketches differs?"):
        validate_resume_instrumentation(request)


@pytest.mark.parametrize("storage", ["sketches", "sketches_and_aggregates"])
def test_resume_preserves_saved_aggregate_retention(storage: GradientStorage, tmp_path: Path) -> None:
    payload = _request(tmp_path, mode="resume").model_dump(mode="python")
    payload["trainer"]["gradient_storage"] = storage
    request = LaunchRequest.model_validate(payload)
    saved = _saved_run(request, storage=storage, sketches=True)
    request.run_artifact_dir.mkdir(parents=True)
    config_path = request.run_artifact_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(saved.model_dump(mode="json")))
    original_config = config_path.read_bytes()

    validate_resume_instrumentation(request)

    assert config_path.read_bytes() == original_config


@pytest.mark.parametrize(
    "flags,storage,sketches",
    [
        ([], "sketches_and_aggregates", True),
        (["--gradient-storage", "sketches"], "sketches", True),
        (["--gradient-storage", "sketches_and_aggregates"], "sketches_and_aggregates", True),
        (["--gradient-storage", "full"], "full", True),
        (["--gradient-storage", "full", "--no-gradient-sketches"], "full", False),
    ],
)
def test_production_cli_defaults_to_full_aggregates_and_individual_sketches(
    flags: list[str], storage: str, sketches: bool, tmp_path: Path
) -> None:
    request = _request(tmp_path, mode="fresh")
    output = tmp_path / "production.yaml"
    result = CliRunner().invoke(
        app,
        [
            "--run-name",
            request.identity.run_name,
            "--project-dir",
            str(request.paths.project_dir),
            "--run-dir",
            str(request.paths.run_dir),
            "--repository-commit",
            request.repository_commit,
            "--stop-after-steps",
            "0",
            "--expected-account-id",
            "123456789012",
            "--expected-role-name",
            "HsgRole",
            "--output",
            str(output),
            *flags,
        ],
    )
    assert result.exit_code == 0, result.output
    restored = load_launch_request(output)
    assert restored.trainer.gradient_storage == storage
    assert restored.trainer.gradient_sketches is sketches
