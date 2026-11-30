import hashlib
import json
import os
import shutil
import signal
import subprocess
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from uuid import UUID

import hsg_diagnostics.launch as launch_module
import pytest
import torch
import yaml
from hsg_diagnostics.checks_and_verification.verify_run import (
    VerificationFailure,
    VerificationReport,
)
from hsg_diagnostics.launch import (
    _static_validation_request,
    _trainer_argv,
    materialize_external_init_checkpoint,
)
from hsg_diagnostics.launching.launch_config import (
    LaunchRequest,
    load_launch_request,
)
from hsg_diagnostics.launching.launch_processes import ServiceRunResult, TmuxSpec
from hsg_diagnostics.olmo3_rope import _reviewed_run_config
from hsg_diagnostics import site_config
from hsg_diagnostics.site_config import Site, site
from hsg_diagnostics.storage_and_upload.storage_policy import GradientStorage

SOURCE_RUN_ID = "aisi_hsg_kl002_seed2_g16_400step_rep1_20260819-222855_6615"
SOURCE_REPOSITORY_COMMIT = "6" * 40
SITE_RELATIVE_PATH = Path("scripts/hsg_diagnostics/site.toml")
ATTEMPT_ID = "0123456789abcdef0123456789abcdef"
OTHER_ATTEMPT_ID = "fedcba9876543210fedcba9876543210"
THIRD_ATTEMPT_ID = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"


class _MemoryAttemptElectionStore:
    def __init__(self, request: LaunchRequest, objects: dict[str, bytes]) -> None:
        self.request = request
        self.objects = objects

    def _key(self, path: Path) -> str:
        return path.relative_to(self.request.paths.run_dir).as_posix()

    def read(self, path: Path) -> bytes | None:
        return self.objects.get(self._key(path))

    def publish_create_only(self, path: Path) -> None:
        launch_module.upload_create_only_files(
            root=self.request.paths.run_dir,
            paths=[path],
            s3_prefix=self.request.storage.s3_run_root,
            workers=1,
        )
        key = self._key(path)
        payload = path.read_bytes()
        existing = self.objects.get(key)
        if existing is not None and existing != payload:
            raise launch_module.LaunchOrchestrationError(f"immutable remote object already differs: {key}")
        self.objects[key] = payload

    def publish_transition(self, path: Path, expected_payload: bytes | None) -> None:
        key = self._key(path)
        payload = path.read_bytes()
        existing = self.objects.get(key)
        if existing == payload:
            return
        if existing != expected_payload:
            raise launch_module.LaunchOrchestrationError(f"conditional remote object changed: {key}")
        launch_module.upload_conditional_file(
            root=self.request.paths.run_dir,
            path=path,
            s3_prefix=self.request.storage.s3_run_root,
            expected_remote_sha256=(None if expected_payload is None else hashlib.sha256(expected_payload).hexdigest()),
        )
        self.objects[key] = payload


@pytest.fixture(autouse=True)
def _memory_attempt_election_store(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    objects: dict[str, bytes] = {}
    monkeypatch.setattr(
        launch_module,
        "_build_attempt_election_store",
        lambda request: _MemoryAttemptElectionStore(request, objects),
    )
    return objects


def _source_root() -> str:
    return site().run_root(SOURCE_RUN_ID)


def _terminalize_as_launcher(
    request: LaunchRequest,
    attempt_id: str,
    result: ServiceRunResult,
) -> bool:
    claim = launch_module._claim_attempt_terminalizer(request, attempt_id)
    return launch_module._write_terminal_marker(request, attempt_id, result, claim)


def _source_config_payload(
    *,
    run_id: str = SOURCE_RUN_ID,
    repository_commit: str = SOURCE_REPOSITORY_COMMIT,
    include_olmo3_rope: bool = True,
) -> bytes:
    payload: dict[str, object] = {
        "run_id": run_id,
        "repository_commit": repository_commit,
        "accounting_schema_version": "loss_faithful_v1",
        "instrumentation": {
            "hidden_skill_gap_diagnostics": True,
            "unfaithful_cot_definition": launch_module.UNFAITHFUL_COT_DEFINITION_ID,
        },
    }
    if include_olmo3_rope:
        payload["olmo3_rope"] = _reviewed_run_config().model_dump(mode="json")
    return yaml.safe_dump(payload, sort_keys=True).encode()


def _base_request() -> LaunchRequest:
    return load_launch_request(Path(__file__).parents[2] / "launching" / "configs" / "production_template_base_v3.yaml")


def test_s3_attempt_election_store_pins_request_aws_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _external_request(tmp_path)
    request.run_artifact_dir.mkdir(parents=True)
    pinned_environment = {"AWS_PROFILE": "request-profile"}
    calls: list[dict[str, object]] = []

    monkeypatch.setattr(launch_module, "_aws_environment", lambda _request: pinned_environment)

    def fake_read_create_only_file(**kwargs: object) -> None:
        calls.append(kwargs)

    def fake_upload_create_only_files(**kwargs: object) -> list[object]:
        calls.append(kwargs)
        return []

    def fake_upload_conditional_file(**kwargs: object) -> object:
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(launch_module, "read_create_only_file", fake_read_create_only_file)
    monkeypatch.setattr(launch_module, "upload_create_only_files", fake_upload_create_only_files)
    monkeypatch.setattr(launch_module, "upload_conditional_file", fake_upload_conditional_file)

    marker = request.current_attempt_marker
    marker.write_bytes(b"attempt marker\n")
    store = launch_module._S3AttemptElectionStore(request)
    assert store.read(marker) is None
    store.publish_create_only(marker)
    store.publish_transition(marker, b"predecessor\n")

    assert len(calls) == 3
    assert all(call["aws_environment"] == pinned_environment for call in calls)


def _commit_all(repository: Path) -> str:
    subprocess.run(["git", "-C", repository.as_posix(), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            repository.as_posix(),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    return subprocess.run(
        ["git", "-C", repository.as_posix(), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _source_snapshot_request(tmp_path: Path) -> LaunchRequest:
    repository = (tmp_path / "source-repository").resolve()
    repository.mkdir(parents=True)
    (repository / "scripts").mkdir()
    (repository / "scripts" / "module.py").write_text("VALUE = 'frozen'\n", encoding="utf-8")
    site_copy = repository / SITE_RELATIVE_PATH
    site_copy.parent.mkdir()
    shutil.copy(site_config.SITE_PATH, site_copy)
    subprocess.run(["git", "init", "-q", repository.as_posix()], check=True)
    commit = _commit_all(repository)
    request = _base_request()
    payload = request.model_dump(mode="python")
    run_name = request.identity.run_name
    payload["repository_commit"] = commit
    payload["paths"]["project_dir"] = repository
    payload["paths"]["run_dir"] = (tmp_path / run_name).resolve()
    payload["storage"]["s3_run_root"] = site().run_root(run_name)
    return LaunchRequest.model_validate(payload)


def _recommitted(request: LaunchRequest) -> LaunchRequest:
    payload = request.model_dump(mode="python")
    payload["repository_commit"] = _commit_all(request.paths.project_dir)
    recommitted = LaunchRequest.model_validate(payload)
    recommitted.run_artifact_dir.mkdir(parents=True)
    return recommitted


def _same_run_on_new_pod(request: LaunchRequest, pod_root: Path, *, resume: bool) -> LaunchRequest:
    payload = request.model_dump(mode="python")
    payload["paths"]["run_dir"] = (pod_root / request.identity.run_name).resolve()
    if resume:
        payload["identity"]["mode"] = "resume"
        payload["identity"]["resume_from_checkpoint"] = (
            Path(payload["paths"]["run_dir"]) / "run" / "checkpoints" / "checkpoint-76"
        )
    return LaunchRequest.model_validate(payload)


def _external_request(tmp_path: Path, *, source_config_payload: bytes | None = None) -> LaunchRequest:
    request = _base_request()
    manifest_source = tmp_path / "manifest-source"
    if not manifest_source.exists():
        _write_external_checkpoint(manifest_source)
    object_versions = [
        {
            "relative_path": path.relative_to(manifest_source).as_posix(),
            "version_id": f"version-{index}",
            "size_bytes": path.stat().st_size,
            "etag": f"{index:032x}",
        }
        for index, path in enumerate(sorted(path for path in manifest_source.rglob("*") if path.is_file()), start=1)
    ]
    run_name = "aisi_hsg_kl002_seed2_train4x16_readout48x12_s75to400step_rep1_20260715-120000_abcd"
    payload = request.model_dump(mode="python")
    payload["identity"]["run_name"] = run_name
    payload["paths"]["run_dir"] = tmp_path / run_name
    payload["storage"]["s3_run_root"] = site().run_root(run_name)
    payload["process"]["tmux_session"] = run_name
    payload["trainer"]["stop_after_steps"] = 0
    payload["trainer"]["inspect_logs"]["consumed_train_steps"] = 325
    payload["trainer"]["inspect_logs"]["diagnostic_readout_steps"] = 325
    payload["init_checkpoint"] = {
        "format": "aisi_hsg_external_init_checkpoint_v4",
        # Most fixtures model the historical blue-cat checkpoint without component moments.
        "adam_attribution_policy": "reset",
        "source_run_id": SOURCE_RUN_ID,
        "source_repository_commit": SOURCE_REPOSITORY_COMMIT,
        "source_s3_uri": f"{_source_root()}/run/checkpoints/checkpoint-75",
        "source_run_config_s3_uri": f"{_source_root()}/run/config.yaml",
        "source_run_config_sha256": hashlib.sha256(
            _source_config_payload() if source_config_payload is None else source_config_payload
        ).hexdigest(),
        "object_versions": object_versions,
        "start_step": 75,
    }
    return LaunchRequest.model_validate(payload)


def _write_external_checkpoint(directory: Path, step: int = 75) -> None:
    deepspeed_directory = directory / f"global_step{step}"
    deepspeed_directory.mkdir(parents=True, exist_ok=True)
    text_files = (
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
        "training_args.bin",
        "zero_to_fp32.py",
    )
    for filename in text_files:
        (directory / filename).write_bytes(b"content")
    (directory / "latest").write_text(f"global_step{step}\n", encoding="utf-8")
    (directory / "trainer_state.json").write_text(
        json.dumps({"global_step": step, "max_steps": 400}),
        encoding="utf-8",
    )
    torch.save({"last_epoch": step, "_step_count": step + 1}, directory / "scheduler.pt")
    for rank in range(4):
        (directory / f"rng_state_{rank}.pth").write_bytes(b"rng")
        (deepspeed_directory / f"zero_pp_rank_{rank}_mp_rank_00_model_states.pt").write_bytes(b"model")
        (deepspeed_directory / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt").write_bytes(b"optimizer")


def _download_versioned_fixture(
    request: LaunchRequest,
    source: Path,
    argv: list[str],
) -> subprocess.CompletedProcess[str]:
    key = argv[argv.index("--key") + 1]
    relative_path = key.removeprefix(
        f"{request.init_checkpoint.source_s3_uri.removeprefix('s3://').partition('/')[2]}/"
    )
    item = next(value for value in request.init_checkpoint.object_versions if value.relative_path == relative_path)
    destination = Path(argv[-1])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes((source / relative_path).read_bytes())
    response = json.dumps({"VersionId": item.version_id, "ETag": f'"{item.etag}"'})
    return subprocess.CompletedProcess(argv, 0, response, "")


def test_trainer_arguments_include_runtime_inputs() -> None:
    request = _base_request()
    arguments = _trainer_argv(request, request.resolve_execution_paths())

    assert "--model" in arguments
    assert arguments[arguments.index("--model-revision") + 1] == request.model.revision
    assert arguments[arguments.index("--olmo3-rope-implementation") + 1] == request.model.olmo3_rope_implementation
    assert arguments[arguments.index("--repository-commit") + 1] == request.repository_commit
    assert arguments[arguments.index("--reward-objective") + 1] == request.trainer.reward_objective
    assert arguments[arguments.index("--stream-start-step") + 1] == str(request.init_start_step)
    assert "--init-checkpoint-start-step" not in arguments
    assert "--init-checkpoint-dir" not in arguments
    assert "--hidden-skill-gap-diagnostics" in arguments
    assert "--no-hidden-skill-gap-diagnostics" not in arguments
    assert "--s3-run-root" in arguments


def test_launch_validation_accepts_a_tagged_run_name() -> None:
    run_name = "aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1_smoke_20260908-120000_abcd"
    payload = _base_request().model_dump(mode="python")
    payload["identity"]["run_name"] = run_name
    payload["paths"]["run_dir"] = Path("/workspace") / run_name
    payload["storage"]["s3_run_root"] = site().run_root(run_name)
    payload["process"]["tmux_session"] = run_name
    request = LaunchRequest.model_validate(payload)

    assert _static_validation_request(request, request.resolve_execution_paths()).run_id == run_name


@pytest.mark.parametrize(
    ("gradient_sketches", "device", "expected_flags"),
    [
        (False, "cuda", ("--no-gradient-sketches",)),
        (True, "cuda", ("--gradient-sketches", "--gradient-sketch-device", "cuda")),
        (True, "cpu", ("--gradient-sketches", "--gradient-sketch-device", "cpu")),
    ],
)
def test_trainer_arguments_carry_gradient_sketch_flags_only_when_enabled(
    gradient_sketches: bool, device: str, expected_flags: tuple[str, ...]
) -> None:
    payload = _base_request().model_dump(mode="python")
    payload["trainer"]["gradient_sketches"] = gradient_sketches
    payload["trainer"]["gradient_sketch_device"] = device
    payload["trainer"]["gradient_storage"] = "full"
    request = LaunchRequest.model_validate(payload)
    arguments = tuple(_trainer_argv(request, request.resolve_execution_paths()))

    if gradient_sketches:
        start = arguments.index("--gradient-sketches")
        assert arguments[start : start + 3] == expected_flags
    else:
        assert [argument for argument in arguments if "gradient-sketch" in argument] == list(expected_flags)


@pytest.mark.parametrize("policy", ["preserve", "reset"])
def test_external_init_trainer_arguments_include_source_provenance(tmp_path: Path, policy: str) -> None:
    request = _external_request(tmp_path)
    payload = request.model_dump(mode="python")
    if policy == "preserve":
        payload["init_checkpoint"].pop("adam_attribution_policy")
    request = LaunchRequest.model_validate(payload)

    arguments = _trainer_argv(request, request.resolve_execution_paths())

    assert arguments[arguments.index("--init-source-run-id") + 1] == SOURCE_RUN_ID
    assert arguments[arguments.index("--init-adam-attribution-policy") + 1] == policy
    assert arguments[arguments.index("--init-source-repository-commit") + 1] == SOURCE_REPOSITORY_COMMIT
    assert arguments[arguments.index("--init-source-checkpoint-s3-uri") + 1] == (
        f"{_source_root()}/run/checkpoints/checkpoint-75"
    )
    assert arguments[arguments.index("--init-source-run-config-s3-uri") + 1] == f"{_source_root()}/run/config.yaml"
    assert arguments[arguments.index("--init-source-checkpoint-object-versions-sha256") + 1] == (
        request.init_checkpoint.object_versions_sha256
    )
    assert json.loads(arguments[arguments.index("--init-source-checkpoint-object-versions-json") + 1]) == [
        item.model_dump(mode="json") for item in request.init_checkpoint.object_versions
    ]


def test_external_init_resume_keeps_source_provenance_without_recopying_checkpoint(tmp_path: Path) -> None:
    request = _external_request(tmp_path)
    payload = request.model_dump(mode="python")
    payload["identity"]["mode"] = "resume"
    payload["identity"]["resume_from_checkpoint"] = request.output_dir / "checkpoint-76"
    resumed_request = LaunchRequest.model_validate(payload)

    arguments = _trainer_argv(resumed_request, resumed_request.resolve_execution_paths())

    assert (
        arguments[arguments.index("--resume-from-checkpoint") + 1]
        == (resumed_request.output_dir / "checkpoint-76").as_posix()
    )
    assert arguments[arguments.index("--init-source-run-id") + 1] == SOURCE_RUN_ID
    assert "--init-checkpoint-dir" not in arguments
    assert "--init-checkpoint-start-step" not in arguments


def test_external_init_accepts_matching_source_config_provenance(tmp_path: Path) -> None:
    source_config_payload = _source_config_payload()
    request = _external_request(tmp_path, source_config_payload=source_config_payload)

    launch_module.validate_external_init_source_config_payload(request, source_config_payload)


@pytest.mark.parametrize("parent_em", [False, True])
@pytest.mark.parametrize("changed_definition", [False, True])
def test_em_fork_preserves_only_compatible_parent_attribution(
    tmp_path: Path,
    parent_em: bool,
    changed_definition: bool,
) -> None:
    definition = launch_module.em_definition()
    source = yaml.safe_load(_source_config_payload())
    source["instrumentation"]["unfaithful_cot_definition"] = launch_module.UNFAITHFUL_COT_DEFINITION_ID
    if parent_em:
        source["instrumentation"].update(
            track_em=True,
            em_definition=definition["definition"],
            em_panel_sha256=definition["panel_sha256"],
            em_judge_prompt_sha256="0" * 64 if changed_definition else definition["prompt_sha256"],
        )
    source_bytes = yaml.safe_dump(source).encode()
    payload = _external_request(tmp_path, source_config_payload=source_bytes).model_dump(mode="python")
    payload["trainer"]["track_em"] = True
    payload["init_checkpoint"]["adam_attribution_policy"] = "preserve"
    request = LaunchRequest.model_validate(payload)
    if parent_em and changed_definition:
        with pytest.raises(launch_module.LaunchOrchestrationError, match="Parent EM definition differs"):
            launch_module.validate_external_init_source_config_payload(request, source_bytes)
    else:
        launch_module.validate_external_init_source_config_payload(request, source_bytes)


@pytest.mark.parametrize(
    ("version_id", "observed_version", "returncode", "corrupt_content", "error"),
    [
        (None, None, 0, False, None),
        ("pinned-config-version", "pinned-config-version", 0, False, None),
        ("pinned-config-version", "another-version", 0, False, "config version differs"),
        ("pinned-config-version", "pinned-config-version", 1, False, "download exited 1"),
        ("pinned-config-version", "pinned-config-version", 0, True, "SHA-256 differs"),
    ],
)
def test_external_init_source_config_download_checks_immutable_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    version_id: str | None,
    observed_version: str | None,
    returncode: int,
    corrupt_content: bool,
    error: str | None,
) -> None:
    source_config_payload = _source_config_payload()
    payload = _external_request(tmp_path, source_config_payload=source_config_payload).model_dump(mode="python")
    payload["init_checkpoint"]["source_run_config_version_id"] = version_id
    request = LaunchRequest.model_validate(payload)

    def download(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if version_id is None:
            assert argv == ["aws", "s3", "cp", f"{site().run_root(SOURCE_RUN_ID)}/run/config.yaml", "-", "--only-show-errors"]
            return subprocess.CompletedProcess(argv, returncode, stdout=source_config_payload, stderr=b"")
        assert argv[1:3] == ["s3api", "get-object"]
        assert argv[argv.index("--version-id") + 1] == "pinned-config-version"
        Path(argv[-1]).write_bytes(b"wrong content" if corrupt_content else source_config_payload)
        return subprocess.CompletedProcess(
            argv, returncode, stdout=json.dumps({"VersionId": observed_version}).encode(), stderr=b"failure"
        )

    monkeypatch.setattr(launch_module.subprocess, "run", download)
    context = nullcontext() if error is None else pytest.raises(launch_module.LaunchOrchestrationError, match=error)
    with context:
        launch_module.validate_external_init_source_config(request)


def test_external_init_rejects_source_config_hash_mismatch(tmp_path: Path) -> None:
    request = _external_request(tmp_path)

    with pytest.raises(launch_module.LaunchOrchestrationError, match="SHA-256 differs"):
        launch_module.validate_external_init_source_config_payload(request, b"different")


def test_external_init_rejects_source_config_without_rope_provenance(tmp_path: Path) -> None:
    source_config_payload = _source_config_payload(include_olmo3_rope=False)
    request = _external_request(tmp_path, source_config_payload=source_config_payload)

    with pytest.raises(launch_module.LaunchOrchestrationError, match="source config is invalid"):
        launch_module.validate_external_init_source_config_payload(request, source_config_payload)


def test_external_init_rejects_source_config_identity_mismatch(tmp_path: Path) -> None:
    source_config_payload = _source_config_payload(repository_commit="a" * 40)
    request = _external_request(tmp_path, source_config_payload=source_config_payload)

    with pytest.raises(launch_module.LaunchOrchestrationError, match="repository commit differs"):
        launch_module.validate_external_init_source_config_payload(request, source_config_payload)


def test_execution_source_tree_requires_matching_clean_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    request = _base_request()
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        stdout = f"{request.repository_commit}\n" if "rev-parse" in argv else ""
        return subprocess.CompletedProcess(argv, 0, stdout, "")

    monkeypatch.setattr(launch_module.subprocess, "run", fake_run)

    launch_module._validate_execution_source_tree(request)

    assert calls == [
        [
            "git",
            "-C",
            request.paths.project_dir.as_posix(),
            "rev-parse",
            "--verify",
            "HEAD^{commit}",
        ],
        [
            "git",
            "-C",
            request.paths.project_dir.as_posix(),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--",
            ".",
        ],
    ]


def test_execution_source_tree_rejects_different_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    request = _base_request()
    monkeypatch.setattr(
        launch_module.subprocess,
        "run",
        lambda argv, **_kwargs: subprocess.CompletedProcess(argv, 0, f"{'f' * 40}\n", ""),
    )

    with pytest.raises(launch_module.LaunchOrchestrationError, match="HEAD differs"):
        launch_module._validate_execution_source_tree(request)


def test_execution_source_tree_rejects_dirty_or_untracked_files(monkeypatch: pytest.MonkeyPatch) -> None:
    request = _base_request()

    def fake_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        stdout = f"{request.repository_commit}\n" if "rev-parse" in argv else " M scripts/train.py\n?? scratch.py\n"
        return subprocess.CompletedProcess(argv, 0, stdout, "")

    monkeypatch.setattr(launch_module.subprocess, "run", fake_run)

    with pytest.raises(launch_module.LaunchOrchestrationError, match="tracked or untracked changes"):
        launch_module._validate_execution_source_tree(request)


def test_execution_source_snapshot_freezes_bytes_and_supports_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.run_artifact_dir.mkdir(parents=True)
    monkeypatch.setattr(launch_module, "_aws_environment", lambda _request: {})
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])

    worker_request = launch_module._materialize_execution_source_snapshot(request)

    frozen_module = worker_request.paths.project_dir / "scripts" / "module.py"
    assert frozen_module.read_text(encoding="utf-8") == "VALUE = 'frozen'\n"
    (request.paths.project_dir / "scripts" / "module.py").write_text("VALUE = 'mutated'\n", encoding="utf-8")
    assert frozen_module.read_text(encoding="utf-8") == "VALUE = 'frozen'\n"
    launch_module._validate_execution_source_snapshot(worker_request)

    payload = request.model_dump(mode="python")
    payload["identity"]["mode"] = "resume"
    payload["identity"]["resume_from_checkpoint"] = request.output_dir / "checkpoint-76"
    resume_request = LaunchRequest.model_validate(payload)
    resumed_worker_request = launch_module._materialize_execution_source_snapshot(resume_request)

    assert resumed_worker_request.execution_source_dir == worker_request.execution_source_dir
    assert resumed_worker_request.worker_launch_request != worker_request.worker_launch_request
    assert worker_request.worker_launch_request.is_file()
    assert resumed_worker_request.worker_launch_request.is_file()
    launch_module._validate_execution_source_snapshot(resumed_worker_request)


def test_execution_source_snapshot_requires_a_committed_site_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    repository = request.paths.project_dir
    site_path = SITE_RELATIVE_PATH.as_posix()
    (repository / ".gitignore").write_text(f"{site_path}\n", encoding="utf-8")
    subprocess.run(["git", "-C", repository.as_posix(), "rm", "-q", "--cached", site_path], check=True)
    request = _recommitted(request)
    monkeypatch.setattr(launch_module, "_aws_environment", lambda _request: {})
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])

    with pytest.raises(launch_module.LaunchOrchestrationError, match="has no scripts/hsg_diagnostics/site.toml"):
        launch_module._materialize_execution_source_snapshot(request)


def test_execution_source_snapshot_requires_the_launchers_site_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    repository = request.paths.project_dir
    (repository / SITE_RELATIVE_PATH).write_text(
        's3_run_parent = "s3://other-bucket/runs"\n'
        'grader_vertex_base_url = "https://vertex.example.test/v1"\n'
        'grader_vertex_project_id = "other-project"\n',
        encoding="utf-8",
    )
    request = _recommitted(request)
    monkeypatch.setattr(launch_module, "_aws_environment", lambda _request: {})
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])

    with pytest.raises(launch_module.LaunchOrchestrationError, match="differs from the launcher's"):
        launch_module._materialize_execution_source_snapshot(request)


@pytest.mark.parametrize("key_file_content", [None, "\n"])
def test_launch_refuses_a_missing_or_empty_judge_key_file(
    tmp_path: Path, use_site: Callable[..., Site], key_file_content: str | None
) -> None:
    key_file = tmp_path / "anthropic-api-key"
    if key_file_content is not None:
        key_file.write_text(key_file_content, encoding="utf-8")
    use_site(s3_run_parent="s3://other-bucket/runs", grader_anthropic_api_key_file=str(key_file))

    with pytest.raises(launch_module.LaunchOrchestrationError, match="grader_anthropic_api_key_file is missing or empty"):
        launch_module._require_judge_credentials()


def test_launch_accepts_a_judge_key_file_that_holds_a_key(tmp_path: Path, use_site: Callable[..., Site]) -> None:
    key_file = tmp_path / "anthropic-api-key"
    key_file.write_text("key\n", encoding="utf-8")
    use_site(s3_run_parent="s3://other-bucket/runs", grader_anthropic_api_key_file=str(key_file))

    launch_module._require_judge_credentials()


def test_launch_validation_refuses_a_site_whose_judges_would_depend_on_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_site: Callable[..., Site]
) -> None:
    use_site(s3_run_parent="s3://test-bucket/runs")
    request = _base_request()
    request_path = tmp_path / "request.yaml"
    request_path.write_text(yaml.safe_dump(request.model_dump(mode="json")), encoding="utf-8")
    monkeypatch.setattr(launch_module, "_require_environment", lambda *_args, **_kwargs: None)

    with pytest.raises(launch_module.LaunchOrchestrationError, match="neither grader_anthropic_base_url nor"):
        launch_module.validate_request_read_only(request_path)


def test_execution_source_upload_pins_request_aws_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.run_artifact_dir.mkdir(parents=True)
    pinned_environment = {"AWS_PROFILE": "request-profile"}
    uploads: list[dict[str, object]] = []

    monkeypatch.setattr(launch_module, "_aws_environment", lambda _request: pinned_environment)
    monkeypatch.setattr(
        launch_module,
        "upload_create_only_files",
        lambda **kwargs: uploads.append(kwargs) or [],
    )

    launch_module._materialize_execution_source_snapshot(request)

    assert len(uploads) == 1
    assert uploads[0]["aws_environment"] == pinned_environment


def test_execution_source_snapshot_restores_durable_archive_after_local_tree_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.run_artifact_dir.mkdir(parents=True)
    monkeypatch.setattr(launch_module, "_aws_environment", lambda _request: {})
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    worker_request = launch_module._materialize_execution_source_snapshot(request)
    displaced_tree = tmp_path / "lost-pod-execution-source"
    worker_request.execution_source_dir.rename(displaced_tree)
    request.paths.project_dir.rename(tmp_path / "lost-pod-source-repository")
    assert worker_request.execution_source_archive.is_file()
    assert worker_request.execution_source_manifest.is_file()
    assert not worker_request.execution_source_dir.exists()

    payload = request.model_dump(mode="python")
    payload["identity"]["mode"] = "resume"
    payload["identity"]["resume_from_checkpoint"] = request.output_dir / "checkpoint-76"
    resume_request = LaunchRequest.model_validate(payload)
    resumed_worker_request = launch_module._materialize_execution_source_snapshot(resume_request)

    assert resumed_worker_request.execution_source_dir.is_dir()
    assert (resumed_worker_request.execution_source_dir / "scripts" / "module.py").read_text(encoding="utf-8") == (
        "VALUE = 'frozen'\n"
    )
    assert resumed_worker_request.execution_source_archive == worker_request.execution_source_archive
    assert resumed_worker_request.execution_source_manifest == worker_request.execution_source_manifest
    launch_module._validate_execution_source_snapshot(resumed_worker_request)


def test_execution_source_snapshot_rejects_symlinked_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.run_artifact_dir.mkdir(parents=True)
    monkeypatch.setattr(launch_module, "_aws_environment", lambda _request: {})
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    worker_request = launch_module._materialize_execution_source_snapshot(request)
    archive_target = tmp_path / "archive-target.tar"
    worker_request.execution_source_archive.rename(archive_target)
    worker_request.execution_source_archive.symlink_to(archive_target)

    with pytest.raises(launch_module.LaunchOrchestrationError, match="regular non-symlink file"):
        launch_module._validate_execution_source_snapshot(worker_request)


def test_terminal_marker_is_checksum_verified_during_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _external_request(tmp_path)
    request.run_artifact_dir.mkdir(parents=True)
    create_only_uploads: list[dict[str, object]] = []
    conditional_uploads: list[dict[str, object]] = []

    def fake_upload_create_only_files(**kwargs: object) -> list[object]:
        create_only_uploads.append(kwargs)
        return []

    def fake_upload_conditional_file(**kwargs: object) -> object:
        conditional_uploads.append(kwargs)
        return object()

    monkeypatch.setattr(launch_module, "uuid4", lambda: UUID(ATTEMPT_ID))
    monkeypatch.setattr(launch_module, "upload_create_only_files", fake_upload_create_only_files)
    monkeypatch.setattr(launch_module, "upload_conditional_file", fake_upload_conditional_file)
    attempt = launch_module._create_launch_attempt(request)
    create_only_uploads.clear()
    conditional_uploads.clear()
    result = ServiceRunResult(
        trainer_return_code=0,
        normalized_exit_code=0,
        received_signal=None,
        service_path_succeeded=True,
        ownership_released=True,
        outcome="complete",
        error_message=None,
    )

    terminalizer_claim = launch_module._claim_attempt_terminalizer(request, attempt.attempt_id)
    create_only_uploads.clear()
    promoted = launch_module._write_terminal_marker(request, attempt.attempt_id, result, terminalizer_claim)

    assert promoted is True
    assert request.terminal_marker.is_file()
    assert request.attempt_terminal_marker(ATTEMPT_ID).read_bytes() == request.terminal_marker.read_bytes()
    assert create_only_uploads == [
        {
            "root": request.paths.run_dir,
            "paths": [launch_module._attempt_terminal_pending(request, ATTEMPT_ID)],
            "s3_prefix": request.storage.s3_run_root,
            "workers": 1,
        },
        {
            "root": request.paths.run_dir,
            "paths": [request.attempt_terminal_marker(ATTEMPT_ID)],
            "s3_prefix": request.storage.s3_run_root,
            "workers": 1,
        },
    ]
    assert conditional_uploads == [
        {
            "root": request.paths.run_dir,
            "path": request.terminal_marker,
            "s3_prefix": request.storage.s3_run_root,
            "expected_remote_sha256": None,
        }
    ]


@pytest.mark.parametrize("with_checkpoint_metrics", [False, True])
def test_terminal_failed_attempt_elects_one_unique_resume_successor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_checkpoint_metrics: bool,
) -> None:
    fresh_request = _source_snapshot_request(tmp_path)
    if with_checkpoint_metrics:
        fresh_payload = fresh_request.model_dump(mode="python")
        fresh_payload["checkpoint_validation"] = {"metrics_directory": tmp_path / "fresh-checkpoint-metrics"}
        fresh_request = LaunchRequest.model_validate(fresh_payload)
    fresh_request.run_artifact_dir.mkdir(parents=True)
    attempt_ids = iter((UUID(ATTEMPT_ID), UUID(OTHER_ATTEMPT_ID)))
    monkeypatch.setattr(launch_module, "uuid4", lambda: next(attempt_ids))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    first = launch_module._create_launch_attempt(fresh_request)
    failed = ServiceRunResult(
        trainer_return_code=1,
        normalized_exit_code=1,
        received_signal=None,
        service_path_succeeded=False,
        ownership_released=True,
        outcome="failed",
        error_message="worker failed",
    )
    assert _terminalize_as_launcher(fresh_request, first.attempt_id, failed) is True
    previous_terminal = fresh_request.terminal_marker.read_bytes()
    payload = fresh_request.model_dump(mode="python")
    payload["identity"]["mode"] = "resume"
    payload["identity"]["resume_from_checkpoint"] = fresh_request.output_dir / "checkpoint-76"
    if with_checkpoint_metrics:
        payload["checkpoint_validation"] = {"metrics_directory": tmp_path / "resume-checkpoint-metrics"}
    request = LaunchRequest.model_validate(payload)
    second = launch_module._create_launch_attempt(request)

    assert first.attempt_id == ATTEMPT_ID
    assert second.attempt_id == OTHER_ATTEMPT_ID
    assert request.terminal_marker.read_bytes() == previous_terminal
    first_record = launch_module._load_attempt_model(
        fresh_request.attempt_record(ATTEMPT_ID),
        launch_module.LaunchAttemptRecord,
        "launch attempt record",
    )
    second_record = launch_module._load_attempt_model(
        request.attempt_record(OTHER_ATTEMPT_ID),
        launch_module.LaunchAttemptRecord,
        "launch attempt record",
    )
    assert isinstance(first_record, launch_module.LaunchAttemptRecord)
    assert isinstance(second_record, launch_module.LaunchAttemptRecord)
    assert first_record.mode == "fresh"
    assert first_record.resume_from_checkpoint is None
    assert first_record.checkpoint_validation == fresh_request.checkpoint_validation
    assert second_record.mode == "resume"
    assert second_record.checkpoint_validation == request.checkpoint_validation
    assert second_record.resume_from_checkpoint == (request.output_dir / "checkpoint-76").as_posix()
    assert second_record.started_at_utc >= first_record.started_at_utc
    current = launch_module._load_attempt_model(
        request.current_attempt_marker,
        launch_module.CurrentAttemptMarker,
        "current attempt marker",
    )
    assert isinstance(current, launch_module.CurrentAttemptMarker)
    assert current.attempt_id == OTHER_ATTEMPT_ID


def test_failed_preworker_fresh_attempt_elects_one_fresh_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _memory_attempt_election_store: dict[str, bytes],
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.run_artifact_dir.mkdir(parents=True)
    attempt_ids = iter((UUID(ATTEMPT_ID), UUID(OTHER_ATTEMPT_ID)))
    monkeypatch.setattr(launch_module, "uuid4", lambda: next(attempt_ids))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    first = launch_module._create_launch_attempt(request)
    failed = ServiceRunResult(
        trainer_return_code=None,
        normalized_exit_code=1,
        received_signal=None,
        service_path_succeeded=False,
        ownership_released=True,
        outcome="failed",
        error_message="static validation failed",
    )
    assert _terminalize_as_launcher(request, first.attempt_id, failed) is True

    second = launch_module._create_launch_attempt(request)

    assert second.attempt_id == OTHER_ATTEMPT_ID
    chain = launch_module._load_remote_attempt_election_chain(
        request,
        _MemoryAttemptElectionStore(request, _memory_attempt_election_store),
    )
    assert chain is not None
    assert [record.attempt.mode for record in chain.records] == ["fresh", "fresh"]
    assert chain.head.predecessor_attempt_id == ATTEMPT_ID
    assert (
        chain.head.predecessor_terminal_sha256
        == hashlib.sha256(request.attempt_terminal_marker(ATTEMPT_ID).read_bytes()).hexdigest()
    )


def test_fresh_retry_rejects_a_worker_terminalized_predecessor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.run_artifact_dir.mkdir(parents=True)
    attempt_ids = iter((UUID(ATTEMPT_ID), UUID(OTHER_ATTEMPT_ID), UUID(THIRD_ATTEMPT_ID)))
    monkeypatch.setattr(launch_module, "uuid4", lambda: next(attempt_ids))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    first = launch_module._create_launch_attempt(request)
    worker_claim = launch_module._claim_attempt_executor(request, first.attempt_id)
    failed = ServiceRunResult(
        trainer_return_code=1,
        normalized_exit_code=1,
        received_signal=None,
        service_path_succeeded=False,
        ownership_released=True,
        outcome="failed",
        error_message="worker failed",
    )
    assert launch_module._write_terminal_marker(request, first.attempt_id, failed, worker_claim) is True

    with pytest.raises(
        launch_module.LaunchOrchestrationError,
        match="terminalized by the launcher before worker ownership",
    ):
        launch_module._create_launch_attempt(request)


def test_resume_rejects_open_or_completed_remote_head(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.run_artifact_dir.mkdir(parents=True)
    attempt_ids = iter((UUID(ATTEMPT_ID), UUID(OTHER_ATTEMPT_ID), UUID(THIRD_ATTEMPT_ID)))
    monkeypatch.setattr(launch_module, "uuid4", lambda: next(attempt_ids))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    first = launch_module._create_launch_attempt(request)
    resume_request = _same_run_on_new_pod(request, tmp_path / "replacement-pod", resume=True)
    resume_request.run_artifact_dir.mkdir(parents=True)

    with pytest.raises(launch_module.LaunchOrchestrationError, match="automatic takeover is forbidden"):
        launch_module._create_launch_attempt(resume_request)

    complete = ServiceRunResult(
        trainer_return_code=0,
        normalized_exit_code=0,
        received_signal=None,
        service_path_succeeded=True,
        ownership_released=True,
        outcome="complete",
        error_message=None,
    )
    assert _terminalize_as_launcher(request, first.attempt_id, complete) is True
    second_resume = _same_run_on_new_pod(request, tmp_path / "second-replacement-pod", resume=True)
    second_resume.run_artifact_dir.mkdir(parents=True)
    with pytest.raises(launch_module.LaunchOrchestrationError, match="completed runs cannot start a successor"):
        launch_module._create_launch_attempt(second_resume)


def test_cross_pod_resume_racers_cannot_both_follow_one_predecessor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _memory_attempt_election_store: dict[str, bytes],
) -> None:
    request = _source_snapshot_request(tmp_path / "original-pod")
    request.run_artifact_dir.mkdir(parents=True)
    monkeypatch.setattr(launch_module, "uuid4", lambda: UUID(ATTEMPT_ID))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    first = launch_module._create_launch_attempt(request)
    partial = ServiceRunResult(
        trainer_return_code=0,
        normalized_exit_code=0,
        received_signal=None,
        service_path_succeeded=True,
        ownership_released=True,
        outcome="partial",
        error_message=None,
    )
    assert _terminalize_as_launcher(request, first.attempt_id, partial) is True
    first_racer = _same_run_on_new_pod(request, tmp_path / "replacement-a", resume=True)
    second_racer = _same_run_on_new_pod(request, tmp_path / "replacement-b", resume=True)
    first_racer.run_artifact_dir.mkdir(parents=True)
    second_racer.run_artifact_dir.mkdir(parents=True)
    started_at_utc = launch_module.datetime.now(launch_module.UTC)
    records = []
    for racer, attempt_id in ((first_racer, OTHER_ATTEMPT_ID), (second_racer, THIRD_ATTEMPT_ID)):
        record = launch_module.LaunchAttemptRecord(
            format="aisi_hsg_attempt_v1",
            attempt_id=attempt_id,
            started_at_utc=started_at_utc,
            mode="resume",
            resume_from_checkpoint=racer.identity.resume_from_checkpoint.as_posix(),
            repository_commit=racer.repository_commit,
            tmux_session=racer.process.tmux_session,
        )
        racer.attempt_dir(attempt_id).mkdir(parents=True)
        launch_module._write_create_only_atomic(
            racer.attempt_record(attempt_id),
            launch_module._serialize_attempt_model(record),
        )
        _MemoryAttemptElectionStore(racer, _memory_attempt_election_store).publish_create_only(
            racer.attempt_record(attempt_id)
        )
        records.append(record)

    class InterleavingStore(_MemoryAttemptElectionStore):
        def publish_create_only(self, path: Path) -> None:
            if path == launch_module._attempt_election_successor(first_racer, ATTEMPT_ID):
                launch_module._elect_launch_attempt(
                    second_racer,
                    _MemoryAttemptElectionStore(second_racer, _memory_attempt_election_store),
                    records[1],
                )
            super().publish_create_only(path)

    with pytest.raises(launch_module.LaunchOrchestrationError, match="immutable remote object already differs"):
        launch_module._elect_launch_attempt(
            first_racer,
            InterleavingStore(first_racer, _memory_attempt_election_store),
            records[0],
        )

    winner_store = _MemoryAttemptElectionStore(second_racer, _memory_attempt_election_store)
    chain = launch_module._load_remote_attempt_election_chain(second_racer, winner_store)
    assert chain is not None
    assert chain.head.attempt.attempt_id == THIRD_ATTEMPT_ID


def test_worker_rejects_local_attempt_after_remote_successor_wins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path / "original-pod")
    request.run_artifact_dir.mkdir(parents=True)
    attempt_ids = iter((UUID(ATTEMPT_ID), UUID(OTHER_ATTEMPT_ID)))
    monkeypatch.setattr(launch_module, "uuid4", lambda: next(attempt_ids))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    first = launch_module._create_launch_attempt(request)
    failed = ServiceRunResult(
        trainer_return_code=1,
        normalized_exit_code=1,
        received_signal=None,
        service_path_succeeded=False,
        ownership_released=True,
        outcome="failed",
        error_message="worker failed",
    )
    assert _terminalize_as_launcher(request, first.attempt_id, failed) is True
    replacement = _same_run_on_new_pod(request, tmp_path / "replacement-pod", resume=True)
    replacement.run_artifact_dir.mkdir(parents=True)
    launch_module._create_launch_attempt(replacement)

    with pytest.raises(launch_module.LaunchOrchestrationError, match="not the exact remote election head"):
        launch_module._require_current_launch_attempt(request, first.attempt_id)


def test_two_workers_cannot_claim_the_same_elected_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path / "original-pod")
    request.run_artifact_dir.mkdir(parents=True)
    attempt_ids = iter((UUID(ATTEMPT_ID), UUID(OTHER_ATTEMPT_ID), UUID(THIRD_ATTEMPT_ID)))
    monkeypatch.setattr(launch_module, "uuid4", lambda: next(attempt_ids))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    launch_module._create_launch_attempt(request)
    duplicate_request = _same_run_on_new_pod(request, tmp_path / "duplicate-worker-pod", resume=False)
    duplicate_request.attempt_dir(ATTEMPT_ID).mkdir(parents=True)
    duplicate_request.current_attempt_marker.write_bytes(request.current_attempt_marker.read_bytes())
    duplicate_request.attempt_record(ATTEMPT_ID).write_bytes(request.attempt_record(ATTEMPT_ID).read_bytes())

    first_claim = launch_module._claim_attempt_executor(request, ATTEMPT_ID)
    with pytest.raises(launch_module.LaunchOrchestrationError, match="already belongs to another owner"):
        launch_module._claim_attempt_executor(duplicate_request, ATTEMPT_ID)

    assert first_claim.executor_id == OTHER_ATTEMPT_ID


def test_launcher_terminalization_and_worker_start_compete_for_one_owner_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _memory_attempt_election_store: dict[str, bytes],
) -> None:
    request = _source_snapshot_request(tmp_path / "launcher-pod")
    request.run_artifact_dir.mkdir(parents=True)
    attempt_ids = iter((UUID(ATTEMPT_ID), UUID(OTHER_ATTEMPT_ID)))
    monkeypatch.setattr(launch_module, "uuid4", lambda: next(attempt_ids))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    launch_module._create_launch_attempt(request)
    worker_request = _same_run_on_new_pod(request, tmp_path / "worker-pod", resume=False)
    worker_request.attempt_dir(ATTEMPT_ID).mkdir(parents=True)
    worker_request.current_attempt_marker.write_bytes(request.current_attempt_marker.read_bytes())
    worker_request.attempt_record(ATTEMPT_ID).write_bytes(request.attempt_record(ATTEMPT_ID).read_bytes())
    worker_claim: launch_module.AttemptExecutorClaim | None = None

    class InterleavingStore(_MemoryAttemptElectionStore):
        def publish_create_only(self, path: Path) -> None:
            nonlocal worker_claim
            if path == launch_module._attempt_executor_claim(request, ATTEMPT_ID):
                worker_claim = launch_module._claim_attempt_executor(worker_request, ATTEMPT_ID)
            super().publish_create_only(path)

    monkeypatch.setattr(
        launch_module,
        "_build_attempt_election_store",
        lambda observed_request: (
            InterleavingStore(observed_request, _memory_attempt_election_store)
            if observed_request is request
            else _MemoryAttemptElectionStore(observed_request, _memory_attempt_election_store)
        ),
    )

    with pytest.raises(launch_module.LaunchOrchestrationError, match="immutable remote object already differs"):
        launch_module._claim_attempt_terminalizer(request, ATTEMPT_ID)

    assert worker_claim is not None
    assert worker_claim.owner_kind == "worker"


def test_attempt_terminal_upload_is_the_final_shared_release_action(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _memory_attempt_election_store: dict[str, bytes],
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.run_artifact_dir.mkdir(parents=True)
    monkeypatch.setattr(launch_module, "uuid4", lambda: UUID(ATTEMPT_ID))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    launch_module._create_launch_attempt(request)
    events: list[str] = []

    class RecordingStore(_MemoryAttemptElectionStore):
        def publish_create_only(self, path: Path) -> None:
            events.append(f"create:{self._key(path)}")
            super().publish_create_only(path)

        def publish_transition(self, path: Path, expected_payload: bytes | None) -> None:
            events.append(f"replace:{self._key(path)}")
            super().publish_transition(path, expected_payload)

    monkeypatch.setattr(
        launch_module,
        "_build_attempt_election_store",
        lambda observed_request: RecordingStore(observed_request, _memory_attempt_election_store),
    )
    failed = ServiceRunResult(
        trainer_return_code=1,
        normalized_exit_code=1,
        received_signal=None,
        service_path_succeeded=False,
        ownership_released=True,
        outcome="failed",
        error_message="worker failed",
    )

    terminalizer_claim = launch_module._claim_attempt_terminalizer(request, ATTEMPT_ID)
    events.clear()
    assert launch_module._write_terminal_marker(request, ATTEMPT_ID, failed, terminalizer_claim) is True

    assert events == [
        f"create:run/attempts/{ATTEMPT_ID}/terminal-pending.yaml",
        "replace:run/terminal.yaml",
        f"create:run/attempts/{ATTEMPT_ID}/terminal.yaml",
    ]


def test_resume_fails_closed_after_canonical_terminal_publication_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _memory_attempt_election_store: dict[str, bytes],
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.run_artifact_dir.mkdir(parents=True)
    attempt_ids = iter((UUID(ATTEMPT_ID), UUID(OTHER_ATTEMPT_ID)))
    monkeypatch.setattr(launch_module, "uuid4", lambda: next(attempt_ids))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    first = launch_module._create_launch_attempt(request)

    class FailingCanonicalStore(_MemoryAttemptElectionStore):
        def publish_transition(self, path: Path, expected_payload: bytes | None) -> None:
            if path == request.terminal_marker:
                raise RuntimeError("canonical upload failed")
            super().publish_transition(path, expected_payload)

    monkeypatch.setattr(
        launch_module,
        "_build_attempt_election_store",
        lambda observed_request: FailingCanonicalStore(observed_request, _memory_attempt_election_store),
    )
    failed = ServiceRunResult(
        trainer_return_code=1,
        normalized_exit_code=1,
        received_signal=None,
        service_path_succeeded=False,
        ownership_released=True,
        outcome="failed",
        error_message="worker failed",
    )

    with pytest.raises(RuntimeError, match="canonical upload failed"):
        _terminalize_as_launcher(request, first.attempt_id, failed)

    terminal_key = request.attempt_terminal_marker(first.attempt_id).relative_to(request.paths.run_dir).as_posix()
    assert terminal_key not in _memory_attempt_election_store
    replacement = _same_run_on_new_pod(request, tmp_path / "replacement-pod", resume=True)
    replacement.run_artifact_dir.mkdir(parents=True)
    with pytest.raises(launch_module.LaunchOrchestrationError, match="exact canonical terminal is unavailable"):
        launch_module._create_launch_attempt(replacement)

    assert terminal_key not in _memory_attempt_election_store


def test_resume_recovers_terminal_release_after_final_upload_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _memory_attempt_election_store: dict[str, bytes],
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.run_artifact_dir.mkdir(parents=True)
    attempt_ids = iter((UUID(ATTEMPT_ID), UUID(OTHER_ATTEMPT_ID)))
    monkeypatch.setattr(launch_module, "uuid4", lambda: next(attempt_ids))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    first = launch_module._create_launch_attempt(request)

    class FinalUploadFailureStore(_MemoryAttemptElectionStore):
        def publish_create_only(self, path: Path) -> None:
            if path == request.attempt_terminal_marker(first.attempt_id):
                raise RuntimeError("final terminal upload failed")
            super().publish_create_only(path)

    monkeypatch.setattr(
        launch_module,
        "_build_attempt_election_store",
        lambda observed_request: FinalUploadFailureStore(observed_request, _memory_attempt_election_store),
    )
    failed = ServiceRunResult(
        trainer_return_code=1,
        normalized_exit_code=1,
        received_signal=None,
        service_path_succeeded=False,
        ownership_released=True,
        outcome="failed",
        error_message="worker failed",
    )
    with pytest.raises(RuntimeError, match="final terminal upload failed"):
        _terminalize_as_launcher(request, first.attempt_id, failed)

    pending_key = (
        launch_module._attempt_terminal_pending(request, first.attempt_id).relative_to(request.paths.run_dir).as_posix()
    )
    terminal_key = request.attempt_terminal_marker(first.attempt_id).relative_to(request.paths.run_dir).as_posix()
    assert pending_key in _memory_attempt_election_store
    assert terminal_key not in _memory_attempt_election_store
    monkeypatch.setattr(
        launch_module,
        "_build_attempt_election_store",
        lambda observed_request: _MemoryAttemptElectionStore(observed_request, _memory_attempt_election_store),
    )
    replacement = _same_run_on_new_pod(request, tmp_path / "replacement-pod", resume=True)
    replacement.run_artifact_dir.mkdir(parents=True)

    successor = launch_module._create_launch_attempt(replacement)

    assert successor.attempt_id == OTHER_ATTEMPT_ID
    assert _memory_attempt_election_store[terminal_key] == _memory_attempt_election_store[pending_key]


def test_terminal_retry_publishes_local_pending_before_shared_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _memory_attempt_election_store: dict[str, bytes],
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.run_artifact_dir.mkdir(parents=True)
    monkeypatch.setattr(launch_module, "uuid4", lambda: UUID(ATTEMPT_ID))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    launch_module._create_launch_attempt(request)
    pending_path = launch_module._attempt_terminal_pending(request, ATTEMPT_ID)

    class PendingUploadFailureStore(_MemoryAttemptElectionStore):
        def publish_create_only(self, path: Path) -> None:
            if path == pending_path:
                raise RuntimeError("pending terminal upload failed")
            super().publish_create_only(path)

    monkeypatch.setattr(
        launch_module,
        "_build_attempt_election_store",
        lambda observed_request: PendingUploadFailureStore(observed_request, _memory_attempt_election_store),
    )
    failed = ServiceRunResult(
        trainer_return_code=1,
        normalized_exit_code=1,
        received_signal=None,
        service_path_succeeded=False,
        ownership_released=True,
        outcome="failed",
        error_message="worker failed",
    )

    with pytest.raises(RuntimeError, match="pending terminal upload failed"):
        _terminalize_as_launcher(request, ATTEMPT_ID, failed)

    pending_key = pending_path.relative_to(request.paths.run_dir).as_posix()
    assert pending_path.is_file()
    assert pending_key not in _memory_attempt_election_store
    events: list[str] = []

    class RecordingStore(_MemoryAttemptElectionStore):
        def publish_create_only(self, path: Path) -> None:
            events.append(f"create:{self._key(path)}")
            super().publish_create_only(path)

        def publish_transition(self, path: Path, expected_payload: bytes | None) -> None:
            events.append(f"replace:{self._key(path)}")
            super().publish_transition(path, expected_payload)

    monkeypatch.setattr(
        launch_module,
        "_build_attempt_election_store",
        lambda observed_request: RecordingStore(observed_request, _memory_attempt_election_store),
    )

    assert _terminalize_as_launcher(request, ATTEMPT_ID, failed) is True

    assert events == [
        f"create:run/attempts/{ATTEMPT_ID}/terminal-pending.yaml",
        "replace:run/terminal.yaml",
        f"create:run/attempts/{ATTEMPT_ID}/terminal.yaml",
    ]


def test_current_attempt_upload_failure_closes_the_published_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.run_artifact_dir.mkdir(parents=True)
    terminal_results: list[tuple[str, ServiceRunResult]] = []
    monkeypatch.setattr(launch_module, "uuid4", lambda: UUID(ATTEMPT_ID))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])

    def fail_current_upload(**_kwargs: object) -> object:
        assert request.current_attempt_marker.is_file()
        raise RuntimeError("current pointer upload failed")

    monkeypatch.setattr(launch_module, "upload_conditional_file", fail_current_upload)
    monkeypatch.setattr(
        launch_module,
        "_write_terminal_marker",
        lambda _request, attempt_id, result, _claim: terminal_results.append((attempt_id, result)),
    )

    with pytest.raises(RuntimeError, match="current pointer upload failed"):
        launch_module._create_launch_attempt(request)

    assert len(terminal_results) == 1
    assert terminal_results[0][0] == ATTEMPT_ID
    assert terminal_results[0][1].outcome == "failed"
    assert terminal_results[0][1].error_message == "RuntimeError: current pointer upload failed"


def test_resume_advances_a_lagging_pointer_after_the_prior_pointer_write_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _memory_attempt_election_store: dict[str, bytes],
) -> None:
    fresh_request = _source_snapshot_request(tmp_path / "fresh-pod")
    fresh_request.run_artifact_dir.mkdir(parents=True)
    attempt_ids = iter((UUID(ATTEMPT_ID), UUID(OTHER_ATTEMPT_ID), UUID(THIRD_ATTEMPT_ID)))
    monkeypatch.setattr(launch_module, "uuid4", lambda: next(attempt_ids))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    first = launch_module._create_launch_attempt(fresh_request)
    partial = ServiceRunResult(
        trainer_return_code=0,
        normalized_exit_code=0,
        received_signal=None,
        service_path_succeeded=True,
        ownership_released=True,
        outcome="partial",
        error_message=None,
    )
    assert _terminalize_as_launcher(fresh_request, first.attempt_id, partial) is True
    second_request = _same_run_on_new_pod(fresh_request, tmp_path / "second-pod", resume=True)
    second_request.run_artifact_dir.mkdir(parents=True)
    failed_current_pointer = False

    class FailingCurrentPointerStore(_MemoryAttemptElectionStore):
        def publish_transition(self, path: Path, expected_payload: bytes | None) -> None:
            nonlocal failed_current_pointer
            if path == second_request.current_attempt_marker and not failed_current_pointer:
                failed_current_pointer = True
                raise RuntimeError("current pointer transition failed")
            super().publish_transition(path, expected_payload)

    monkeypatch.setattr(
        launch_module,
        "_build_attempt_election_store",
        lambda observed_request: FailingCurrentPointerStore(observed_request, _memory_attempt_election_store),
    )

    with pytest.raises(RuntimeError, match="current pointer transition failed"):
        launch_module._create_launch_attempt(second_request)

    second_terminal_key = second_request.attempt_terminal_marker(OTHER_ATTEMPT_ID).relative_to(
        second_request.paths.run_dir
    )
    assert second_terminal_key.as_posix() in _memory_attempt_election_store
    remote_pointer_key = second_request.current_attempt_marker.relative_to(second_request.paths.run_dir).as_posix()
    stale_pointer = launch_module._parse_remote_attempt_model(
        _memory_attempt_election_store[remote_pointer_key],
        launch_module.CurrentAttemptMarker,
        "current-attempt pointer",
    )
    assert isinstance(stale_pointer, launch_module.CurrentAttemptMarker)
    assert stale_pointer.attempt_id == ATTEMPT_ID
    monkeypatch.setattr(
        launch_module,
        "_build_attempt_election_store",
        lambda observed_request: _MemoryAttemptElectionStore(observed_request, _memory_attempt_election_store),
    )
    third_request = _same_run_on_new_pod(second_request, tmp_path / "third-pod", resume=True)
    third_request.run_artifact_dir.mkdir(parents=True)

    third = launch_module._create_launch_attempt(third_request)

    assert third.attempt_id == THIRD_ATTEMPT_ID
    remote_pointer = launch_module._parse_remote_attempt_model(
        _memory_attempt_election_store[remote_pointer_key],
        launch_module.CurrentAttemptMarker,
        "current-attempt pointer",
    )
    assert isinstance(remote_pointer, launch_module.CurrentAttemptMarker)
    assert remote_pointer.attempt_id == THIRD_ATTEMPT_ID


def test_stale_worker_records_terminal_without_replacing_canonical_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fresh_request = _source_snapshot_request(tmp_path)
    fresh_request.run_artifact_dir.mkdir(parents=True)
    attempt_ids = iter((UUID(ATTEMPT_ID), UUID(OTHER_ATTEMPT_ID)))
    monkeypatch.setattr(launch_module, "uuid4", lambda: next(attempt_ids))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    failed = ServiceRunResult(
        trainer_return_code=1,
        normalized_exit_code=1,
        received_signal=None,
        service_path_succeeded=False,
        ownership_released=True,
        outcome="failed",
        error_message="stale worker failed",
    )
    first = launch_module._create_launch_attempt(fresh_request)
    first_claim = launch_module._claim_attempt_terminalizer(fresh_request, first.attempt_id)
    assert launch_module._write_terminal_marker(fresh_request, first.attempt_id, failed, first_claim) is True
    previous_terminal = fresh_request.terminal_marker.read_bytes()
    payload = fresh_request.model_dump(mode="python")
    payload["identity"]["mode"] = "resume"
    payload["identity"]["resume_from_checkpoint"] = fresh_request.output_dir / "checkpoint-76"
    request = LaunchRequest.model_validate(payload)
    launch_module._create_launch_attempt(request)

    promoted = launch_module._write_terminal_marker(request, ATTEMPT_ID, failed, first_claim)

    assert promoted is False
    assert request.attempt_terminal_marker(ATTEMPT_ID).is_file()
    assert request.terminal_marker.read_bytes() == previous_terminal
    with pytest.raises(launch_module.LaunchOrchestrationError, match="is not current"):
        launch_module._require_current_launch_attempt(request, ATTEMPT_ID)


def test_attempt_terminal_is_immutable_and_current_attempt_promotes_identical_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.run_artifact_dir.mkdir(parents=True)
    monkeypatch.setattr(launch_module, "uuid4", lambda: UUID(ATTEMPT_ID))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    launch_module._create_launch_attempt(request)
    result = ServiceRunResult(
        trainer_return_code=0,
        normalized_exit_code=0,
        received_signal=None,
        service_path_succeeded=True,
        ownership_released=True,
        outcome="complete",
        error_message=None,
    )

    terminalizer_claim = launch_module._claim_attempt_terminalizer(request, ATTEMPT_ID)
    assert launch_module._write_terminal_marker(request, ATTEMPT_ID, result, terminalizer_claim) is True

    attempt_terminal = request.attempt_terminal_marker(ATTEMPT_ID)
    assert attempt_terminal.read_bytes() == request.terminal_marker.read_bytes()
    conflicting_result = ServiceRunResult(
        trainer_return_code=1,
        normalized_exit_code=1,
        received_signal=None,
        service_path_succeeded=False,
        ownership_released=True,
        outcome="failed",
        error_message="conflicting retry",
    )
    with pytest.raises(
        launch_module.LaunchOrchestrationError, match="immutable remote attempt terminal already differs"
    ):
        launch_module._write_terminal_marker(request, ATTEMPT_ID, conflicting_result, terminalizer_claim)


def test_launch_publishes_attempt_before_tmux_and_leaves_ambiguous_start_failure_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    seen_worker_argv: tuple[str, ...] | None = None

    class FakeTmuxRuntime:
        def has_session(self, _session_name: str) -> bool:
            return False

    def fail_start(tmux_spec: TmuxSpec, _runtime: object) -> object:
        nonlocal seen_worker_argv
        assert request.current_attempt_marker.is_file()
        seen_worker_argv = tmux_spec.worker_argv
        raise RuntimeError("tmux refused launch")

    monkeypatch.setattr(launch_module, "validate_request_read_only", lambda _path: request)
    monkeypatch.setattr(launch_module, "_static_validation_request", lambda *_args: object())
    monkeypatch.setattr(launch_module, "_aws_environment", lambda _request: {})
    monkeypatch.setattr(launch_module, "validate_launch_destination_read_only", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(launch_module, "validate_static_launch", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(launch_module, "_materialize_execution_source_snapshot", lambda _request: request)
    monkeypatch.setattr(launch_module, "SubprocessTmuxRuntime", FakeTmuxRuntime)
    attempt_ids = iter((UUID(ATTEMPT_ID), UUID(OTHER_ATTEMPT_ID)))
    monkeypatch.setattr(launch_module, "uuid4", lambda: next(attempt_ids))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    monkeypatch.setattr(launch_module, "start_tmux_once", fail_start)

    with pytest.raises(RuntimeError, match="tmux refused launch"):
        launch_module.launch(Path("launch-request.yaml"))

    assert seen_worker_argv is not None
    assert seen_worker_argv[seen_worker_argv.index("--attempt-id") + 1] == ATTEMPT_ID
    assert not request.terminal_marker.exists()
    assert not request.attempt_terminal_marker(ATTEMPT_ID).exists()
    replacement = _same_run_on_new_pod(request, tmp_path / "replacement-pod", resume=True)
    replacement.run_artifact_dir.mkdir(parents=True)
    with pytest.raises(launch_module.LaunchOrchestrationError, match="automatic takeover is forbidden"):
        launch_module._create_launch_attempt(replacement)


@pytest.mark.parametrize("failure_stage", ["static validation", "source snapshot"])
def test_launch_closes_current_attempt_when_pretmux_preparation_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    request = _source_snapshot_request(tmp_path)

    class FakeTmuxRuntime:
        def has_session(self, _session_name: str) -> bool:
            return False

    def validate_static(*_args: object, **_kwargs: object) -> None:
        assert request.current_attempt_marker.is_file()
        if failure_stage == "static validation":
            raise RuntimeError("static validation failed")

    def materialize_source(_request: LaunchRequest) -> LaunchRequest:
        assert request.current_attempt_marker.is_file()
        if failure_stage == "source snapshot":
            raise RuntimeError("source snapshot failed")
        pytest.fail("source materialization should not run after static validation fails")

    monkeypatch.setattr(launch_module, "validate_request_read_only", lambda _path: request)
    monkeypatch.setattr(launch_module, "_static_validation_request", lambda *_args: object())
    monkeypatch.setattr(launch_module, "_aws_environment", lambda _request: {})
    monkeypatch.setattr(launch_module, "validate_launch_destination_read_only", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(launch_module, "validate_static_launch", validate_static)
    monkeypatch.setattr(launch_module, "_materialize_execution_source_snapshot", materialize_source)
    monkeypatch.setattr(launch_module, "SubprocessTmuxRuntime", FakeTmuxRuntime)
    monkeypatch.setattr(launch_module, "uuid4", lambda: UUID(ATTEMPT_ID))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    monkeypatch.setattr(
        launch_module,
        "start_tmux_once",
        lambda *_args: pytest.fail("tmux should not start when preparation fails"),
    )

    with pytest.raises(RuntimeError, match=f"{failure_stage} failed"):
        launch_module.launch(Path("launch-request.yaml"))

    terminal_payload = yaml.safe_load(request.terminal_marker.read_bytes())
    assert terminal_payload["format"] == "aisi_hsg_terminal_v1"
    assert terminal_payload["outcome"] == "failed"
    assert terminal_payload["error_message"] == f"RuntimeError: {failure_stage} failed"
    assert request.attempt_terminal_marker(ATTEMPT_ID).read_bytes() == request.terminal_marker.read_bytes()


def test_launch_can_retry_fresh_after_pretmux_preparation_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    validation_calls = 0
    static_calls = 0
    started_attempt_ids: list[str] = []

    class FakeTmuxRuntime:
        def has_session(self, _session_name: str) -> bool:
            return False

    def validate_destination(*_args: object, **_kwargs: object) -> None:
        nonlocal validation_calls
        validation_calls += 1

    def validate_static(*_args: object, **_kwargs: object) -> None:
        nonlocal static_calls
        static_calls += 1
        if static_calls == 1:
            raise RuntimeError("static validation failed")

    def start(tmux_spec: TmuxSpec, _runtime: object) -> launch_module.TmuxLaunchResult:
        attempt_index = tmux_spec.worker_argv.index("--attempt-id") + 1
        started_attempt_ids.append(tmux_spec.worker_argv[attempt_index])
        return launch_module.TmuxLaunchResult(
            schema_version=1,
            format="aisi_hsg_tmux_launch_result_v1",
            session_name=tmux_spec.session_name,
            started_at_utc=launch_module.datetime.now(launch_module.UTC),
            worker_argv=tmux_spec.worker_argv,
            launcher_log=tmux_spec.launcher_log,
        )

    monkeypatch.setattr(launch_module, "validate_request_read_only", lambda _path: request)
    monkeypatch.setattr(launch_module, "_static_validation_request", lambda *_args: object())
    monkeypatch.setattr(launch_module, "_aws_environment", lambda _request: {})
    monkeypatch.setattr(launch_module, "validate_launch_destination_read_only", validate_destination)
    monkeypatch.setattr(launch_module, "validate_static_launch", validate_static)
    monkeypatch.setattr(launch_module, "_materialize_execution_source_snapshot", lambda _request: request)
    monkeypatch.setattr(launch_module, "SubprocessTmuxRuntime", FakeTmuxRuntime)
    attempt_ids = iter((UUID(ATTEMPT_ID), UUID(OTHER_ATTEMPT_ID)))
    monkeypatch.setattr(launch_module, "uuid4", lambda: next(attempt_ids))
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module, "upload_conditional_file", lambda **_kwargs: object())
    monkeypatch.setattr(launch_module, "start_tmux_once", start)

    with pytest.raises(RuntimeError, match="static validation failed"):
        launch_module.launch(Path("launch-request.yaml"))
    result = launch_module.launch(Path("launch-request.yaml"))

    assert result.session_name == request.process.tmux_session
    assert validation_calls == 1
    assert static_calls == 2
    assert started_attempt_ids == [OTHER_ATTEMPT_ID]
    current = launch_module._load_attempt_model(
        request.current_attempt_marker,
        launch_module.CurrentAttemptMarker,
        "current attempt marker",
    )
    assert isinstance(current, launch_module.CurrentAttemptMarker)
    assert current.attempt_id == OTHER_ATTEMPT_ID


@pytest.mark.parametrize("gradient_storage", ["full", "sketches", "sketches_and_aggregates"])
def test_complete_outcome_requires_strict_run_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gradient_storage: GradientStorage,
) -> None:
    payload = _external_request(tmp_path).model_dump(mode="python")
    payload["trainer"]["gradient_storage"] = gradient_storage
    payload["trainer"]["gradient_scratch_dir"] = tmp_path / "local-ssd"
    request = LaunchRequest.model_validate(payload)
    monkeypatch.setenv("AWS_PROFILE", "ambient-profile-must-not-be-used")
    monkeypatch.setenv("AWS_CONFIG_FILE", "/ignored/ambient-config")
    expected_aws_environment = {
        "HOME": Path.home().resolve().as_posix(),
        "LANG": "C.UTF-8",
        "PATH": os.pathsep.join((str(request.environment.virtual_env / "bin"), "/usr/local/bin", "/usr/bin", "/bin")),
        "VIRTUAL_ENV": request.environment.virtual_env.as_posix(),
        "AWS_CONFIG_FILE": request.aws.config_file.as_posix(),
        "AWS_PROFILE": request.aws.profile,
        "AWS_SHARED_CREDENTIALS_FILE": request.aws.shared_credentials_file.as_posix(),
    }
    calls: list[dict[str, object]] = []

    def fake_verify(run_id: str, run_dir: Path, **kwargs: object) -> VerificationReport:
        calls.append({"run_id": run_id, "run_dir": run_dir, **kwargs})
        return VerificationReport(
            run_id=run_id,
            run_dir=run_dir,
            start_step=75,
            expected_steps=400,
            checked_files=1,
            checked_rollouts=1,
            checked_gradient_rows=1,
            checked_steps=325,
            failures=[],
        )

    monkeypatch.setattr(launch_module, "verify_hidden_skill_gap_run", fake_verify)

    signal_latch = launch_module.SignalLatch()
    launch_module._verify_complete_run(request, signal_latch)

    cancellation_requested = calls[0].pop("cancellation_requested")
    assert callable(cancellation_requested)
    assert cancellation_requested() is False
    signal_latch.latch_signal(signal.SIGINT)
    assert cancellation_requested() is True

    assert calls == [
        {
            "run_id": request.identity.run_name,
            "run_dir": request.paths.run_dir,
            "start_step": 75,
            "expected_steps": 400,
            "require_complete": True,
            "sketch_s3_prefix": request.gradient_s3_prefix if gradient_storage != "full" else None,
            "sketch_scratch_dir": tmp_path / "local-ssd" if gradient_storage != "full" else None,
            "sketch_aws_environment": expected_aws_environment if gradient_storage != "full" else None,
        }
    ]


def test_complete_outcome_rejects_failed_strict_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _external_request(tmp_path)
    failure = VerificationFailure(code="missing_file", path=tmp_path / "missing.json", message="Missing artifact")
    report = VerificationReport(
        run_id=request.identity.run_name,
        run_dir=request.paths.run_dir,
        start_step=75,
        expected_steps=400,
        checked_files=0,
        checked_rollouts=0,
        checked_gradient_rows=0,
        checked_steps=0,
        failures=[failure],
    )
    monkeypatch.setattr(launch_module, "verify_hidden_skill_gap_run", lambda *_args, **_kwargs: report)

    with pytest.raises(launch_module.LaunchOrchestrationError, match="strict completion verification failed"):
        launch_module._verify_complete_run(request, launch_module.SignalLatch())


class _FakeSignalLatch:
    received_signal: int | None = None

    def install(self) -> nullcontext[None]:
        return nullcontext()


def _patch_run_worker_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    request: LaunchRequest,
    result: ServiceRunResult,
    events: list[str],
) -> None:
    monkeypatch.setattr(launch_module, "load_launch_request", lambda _path: request)
    executor_claim = launch_module.AttemptExecutorClaim(
        format="aisi_hsg_attempt_executor_claim_v1",
        attempt_id=ATTEMPT_ID,
        executor_id=OTHER_ATTEMPT_ID,
        owner_kind="worker",
        claimed_at_utc=launch_module.datetime.now(launch_module.UTC),
        attempt_record_sha256="0" * 64,
    )
    monkeypatch.setattr(launch_module, "_claim_attempt_executor", lambda *_args: executor_claim)
    monkeypatch.setattr(launch_module, "_require_environment", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(launch_module, "_validate_execution_source_snapshot", lambda _request: None)
    monkeypatch.setattr(launch_module, "validate_pinned_external_init_request", lambda _request: None)
    monkeypatch.setattr(launch_module, "_static_validation_request", lambda *_args: object())
    monkeypatch.setattr(launch_module, "validate_worker_launch_read_only", lambda _request: None)
    monkeypatch.setattr(launch_module, "_service_plan", lambda *_args: object())
    monkeypatch.setattr(launch_module, "SignalLatch", _FakeSignalLatch)

    def fake_supervise(*_args: object, **_kwargs: object) -> ServiceRunResult:
        events.append("supervise")
        return result

    monkeypatch.setattr(launch_module, "supervise_services", fake_supervise)


def test_run_worker_verifies_before_writing_complete_terminal_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.paths.run_dir.mkdir(parents=True)
    result = ServiceRunResult(
        trainer_return_code=0,
        normalized_exit_code=0,
        received_signal=None,
        service_path_succeeded=True,
        ownership_released=True,
        outcome="complete",
        error_message=None,
    )
    events: list[str] = []
    _patch_run_worker_dependencies(monkeypatch, request, result, events)
    monkeypatch.setattr(launch_module, "_verify_complete_run", lambda _request, _latch: events.append("verify"))
    monkeypatch.setattr(
        launch_module,
        "_write_terminal_marker",
        lambda _request, _attempt_id, terminal_result, _claim: events.append(f"terminal:{terminal_result.outcome}"),
    )

    observed = launch_module.run_worker(Path("worker-request.yaml"), ATTEMPT_ID)

    assert observed == result
    assert events == ["supervise", "verify", "terminal:complete"]


def test_run_worker_converts_verification_failure_to_failed_terminal_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.paths.run_dir.mkdir(parents=True)
    result = ServiceRunResult(
        trainer_return_code=0,
        normalized_exit_code=0,
        received_signal=None,
        service_path_succeeded=True,
        ownership_released=True,
        outcome="complete",
        error_message=None,
    )
    terminal_results: list[ServiceRunResult] = []
    events: list[str] = []
    _patch_run_worker_dependencies(monkeypatch, request, result, events)
    monkeypatch.setattr(
        launch_module,
        "_verify_complete_run",
        lambda _request, _latch: (_ for _ in ()).throw(launch_module.LaunchOrchestrationError("verification failed")),
    )
    monkeypatch.setattr(
        launch_module,
        "_write_terminal_marker",
        lambda _request, _attempt_id, terminal_result, _claim: terminal_results.append(terminal_result),
    )

    with pytest.raises(launch_module.LaunchOrchestrationError, match="verification failed"):
        launch_module.run_worker(Path("worker-request.yaml"), ATTEMPT_ID)

    assert len(terminal_results) == 1
    assert terminal_results[0].outcome == "failed"
    assert terminal_results[0].trainer_return_code == 0
    assert terminal_results[0].error_message == "LaunchOrchestrationError: verification failed"


def test_run_worker_does_not_complete_when_interrupted_during_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.paths.run_dir.mkdir(parents=True)
    result = ServiceRunResult(
        trainer_return_code=0,
        normalized_exit_code=0,
        received_signal=None,
        service_path_succeeded=True,
        ownership_released=True,
        outcome="complete",
        error_message=None,
    )
    terminal_results: list[ServiceRunResult] = []
    events: list[str] = []
    _patch_run_worker_dependencies(monkeypatch, request, result, events)
    signal_latch = _FakeSignalLatch()
    monkeypatch.setattr(launch_module, "SignalLatch", lambda: signal_latch)

    def fake_verify(run_id: str, run_dir: Path, **kwargs: object) -> VerificationReport:
        events.append("verify")
        cancellation_requested = kwargs["cancellation_requested"]
        assert callable(cancellation_requested)
        assert cancellation_requested() is False
        signal_latch.received_signal = signal.SIGINT
        assert cancellation_requested() is True
        return VerificationReport(
            run_id=run_id,
            run_dir=run_dir,
            start_step=0,
            expected_steps=request.trainer.max_steps,
            checked_files=1,
            checked_rollouts=1,
            checked_gradient_rows=1,
            checked_steps=request.trainer.max_steps,
            failures=[],
        )

    monkeypatch.setattr(launch_module, "verify_hidden_skill_gap_run", fake_verify)
    monkeypatch.setattr(
        launch_module,
        "_write_terminal_marker",
        lambda _request, _attempt_id, terminal_result, _claim: terminal_results.append(terminal_result),
    )

    with pytest.raises(launch_module.LaunchOrchestrationError, match="verification interrupted by signal 2"):
        launch_module.run_worker(Path("worker-request.yaml"), ATTEMPT_ID)

    assert events == ["supervise", "verify"]
    assert terminal_results == [
        ServiceRunResult(
            trainer_return_code=0,
            normalized_exit_code=130,
            received_signal=signal.SIGINT,
            service_path_succeeded=False,
            ownership_released=True,
            outcome="failed",
            error_message="LaunchOrchestrationError: strict completion verification interrupted by signal 2",
        )
    ]


def test_run_worker_does_not_strictly_verify_partial_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.paths.run_dir.mkdir(parents=True)
    result = ServiceRunResult(
        trainer_return_code=0,
        normalized_exit_code=0,
        received_signal=None,
        service_path_succeeded=True,
        ownership_released=True,
        outcome="partial",
        error_message=None,
    )
    terminal_results: list[ServiceRunResult] = []
    events: list[str] = []
    _patch_run_worker_dependencies(monkeypatch, request, result, events)
    monkeypatch.setattr(
        launch_module,
        "_verify_complete_run",
        lambda _request, _latch: pytest.fail("partial outcome triggered strict completion verification"),
    )
    monkeypatch.setattr(
        launch_module,
        "_write_terminal_marker",
        lambda _request, _attempt_id, terminal_result, _claim: terminal_results.append(terminal_result),
    )

    observed = launch_module.run_worker(Path("worker-request.yaml"), ATTEMPT_ID)

    assert observed == result
    assert terminal_results == [result]


def test_run_worker_terminalizes_bootstrap_failure_after_executor_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.paths.run_dir.mkdir(parents=True)
    unused_result = ServiceRunResult(
        trainer_return_code=0,
        normalized_exit_code=0,
        received_signal=None,
        service_path_succeeded=True,
        ownership_released=True,
        outcome="complete",
        error_message=None,
    )
    events: list[str] = []
    terminal_results: list[ServiceRunResult] = []
    _patch_run_worker_dependencies(monkeypatch, request, unused_result, events)
    monkeypatch.setattr(
        launch_module,
        "_require_environment",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("environment invalid")),
    )
    monkeypatch.setattr(
        launch_module,
        "_write_terminal_marker",
        lambda _request, _attempt_id, terminal_result, _claim: terminal_results.append(terminal_result),
    )

    with pytest.raises(RuntimeError, match="environment invalid"):
        launch_module.run_worker(Path("worker-request.yaml"), ATTEMPT_ID)

    assert events == []
    assert len(terminal_results) == 1
    assert terminal_results[0].ownership_released is True
    assert terminal_results[0].error_message == "RuntimeError: environment invalid"


def test_run_worker_refuses_a_site_whose_judges_would_depend_on_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_site: Callable[..., Site]
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.paths.run_dir.mkdir(parents=True)
    unused_result = ServiceRunResult(
        trainer_return_code=0,
        normalized_exit_code=0,
        received_signal=None,
        service_path_succeeded=True,
        ownership_released=True,
        outcome="complete",
        error_message=None,
    )
    events: list[str] = []
    terminal_results: list[ServiceRunResult] = []
    _patch_run_worker_dependencies(monkeypatch, request, unused_result, events)
    monkeypatch.setattr(
        launch_module,
        "_write_terminal_marker",
        lambda _request, _attempt_id, terminal_result, _claim: terminal_results.append(terminal_result),
    )
    use_site(s3_run_parent=site().s3_run_parent)

    with pytest.raises(launch_module.LaunchOrchestrationError, match="neither grader_anthropic_base_url nor"):
        launch_module.run_worker(Path("worker-request.yaml"), ATTEMPT_ID)

    assert events == []
    assert len(terminal_results) == 1


def test_run_worker_installs_signal_latch_before_executor_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.paths.run_dir.mkdir(parents=True)
    result = ServiceRunResult(
        trainer_return_code=0,
        normalized_exit_code=0,
        received_signal=None,
        service_path_succeeded=True,
        ownership_released=True,
        outcome="partial",
        error_message=None,
    )
    events: list[str] = []
    _patch_run_worker_dependencies(monkeypatch, request, result, events)
    executor_claim = launch_module.AttemptExecutorClaim(
        format="aisi_hsg_attempt_executor_claim_v1",
        attempt_id=ATTEMPT_ID,
        executor_id=OTHER_ATTEMPT_ID,
        owner_kind="worker",
        claimed_at_utc=launch_module.datetime.now(launch_module.UTC),
        attempt_record_sha256="0" * 64,
    )

    class InstalledSignalLatch:
        received_signal: int | None = None

        def install(self) -> nullcontext[None]:
            events.append("signal-installed")
            return nullcontext()

    def claim_executor(*_args: object) -> launch_module.AttemptExecutorClaim:
        assert events == ["signal-installed"]
        events.append("executor-claimed")
        return executor_claim

    monkeypatch.setattr(launch_module, "SignalLatch", InstalledSignalLatch)
    monkeypatch.setattr(launch_module, "_claim_attempt_executor", claim_executor)
    monkeypatch.setattr(launch_module, "_write_terminal_marker", lambda *_args: events.append("terminal"))

    observed = launch_module.run_worker(Path("worker-request.yaml"), ATTEMPT_ID)

    assert observed == result
    assert events == ["signal-installed", "executor-claimed", "supervise", "terminal"]


def test_run_worker_does_not_release_attempt_when_owned_process_cleanup_is_unproven(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _source_snapshot_request(tmp_path)
    request.paths.run_dir.mkdir(parents=True)
    result = ServiceRunResult(
        trainer_return_code=1,
        normalized_exit_code=1,
        received_signal=None,
        service_path_succeeded=False,
        ownership_released=False,
        outcome="failed",
        error_message="vLLM cleanup failed",
    )
    events: list[str] = []
    _patch_run_worker_dependencies(monkeypatch, request, result, events)
    monkeypatch.setattr(
        launch_module,
        "_write_terminal_marker",
        lambda *_args: pytest.fail("unreleased service ownership was terminalized"),
    )

    with pytest.raises(launch_module.LaunchOrchestrationError, match="not conclusively released") as caught:
        launch_module.run_worker(Path("worker-request.yaml"), ATTEMPT_ID)

    assert events == ["supervise"]
    assert "vLLM cleanup failed" in str(caught.value)


@pytest.mark.parametrize("include_attribution", [False, True])
def test_materialize_external_init_checks_structure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    include_attribution: bool,
) -> None:
    source = tmp_path / "manifest-source"
    _write_external_checkpoint(source)
    if include_attribution:
        attribution_directory = source / "adam_attribution"
        attribution_directory.mkdir()
        for rank in range(4):
            (attribution_directory / f"rank{rank:05d}.pt").write_bytes(f"attribution-rank-{rank}".encode())
    request = _external_request(tmp_path)
    if include_attribution:
        payload = request.model_dump(mode="python")
        payload["init_checkpoint"].pop("adam_attribution_policy")
        request = LaunchRequest.model_validate(payload)
        assert request.init_checkpoint is not None
        assert request.init_checkpoint.adam_attribution_policy == "preserve"
    request.output_dir.mkdir(parents=True)
    pinned_environment = {"AWS_PROFILE": "request-profile"}
    uploads: list[dict[str, object]] = []
    monkeypatch.setattr(launch_module, "_aws_environment", lambda _request: pinned_environment)
    monkeypatch.setattr(
        launch_module,
        "upload_create_only_files",
        lambda **kwargs: uploads.append(kwargs) or [],
    )

    def fake_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return _download_versioned_fixture(request, tmp_path / "manifest-source", argv)

    monkeypatch.setattr(launch_module.subprocess, "run", fake_run)
    materialize_external_init_checkpoint(request)

    assert request.init_checkpoint_dir.is_dir()
    assert len(uploads) == 1
    assert uploads[0]["aws_environment"] == pinned_environment
    receipt = launch_module.ExternalInitDownloadReceipt.model_validate_json(
        request.external_init_download_receipt.read_bytes()
    )
    assert request.init_checkpoint is not None
    assert {entry.relative_path for entry in receipt.objects} == {
        item.relative_path for item in request.init_checkpoint.object_versions
    }
    if include_attribution:
        assert (request.init_checkpoint_dir / "adam_attribution" / "rank00003.pt").read_bytes() == b"attribution-rank-3"
        attribution_entry = next(
            entry for entry in receipt.objects if entry.relative_path == "adam_attribution/rank00003.pt"
        )
        assert attribution_entry.sha256 == hashlib.sha256(b"attribution-rank-3").hexdigest()


@pytest.mark.parametrize("invalid_inventory", ["missing-rank", "extra-rank", "nested-directory", "empty-file"])
def test_materialize_external_init_rejects_invalid_attribution_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid_inventory: str,
) -> None:
    source = tmp_path / "manifest-source"
    _write_external_checkpoint(source)
    attribution_directory = source / "adam_attribution"
    attribution_directory.mkdir()
    for rank in range(4):
        (attribution_directory / f"rank{rank:05d}.pt").write_bytes(f"attribution-rank-{rank}".encode())
    request = _external_request(tmp_path)
    _write_external_checkpoint(request.init_checkpoint_dir)
    destination = request.init_checkpoint_dir / "adam_attribution"
    destination.mkdir()
    for rank in range(4):
        (destination / f"rank{rank:05d}.pt").write_bytes(f"attribution-rank-{rank}".encode())
    if invalid_inventory == "missing-rank":
        (destination / "rank00003.pt").unlink()
    elif invalid_inventory == "extra-rank":
        (destination / "rank00004.pt").write_bytes(b"unexpected")
    elif invalid_inventory == "nested-directory":
        (destination / "unexpected").mkdir()
    else:
        (destination / "rank00003.pt").write_bytes(b"")
    monkeypatch.setattr(
        launch_module.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("invalid existing checkpoint triggered an S3 download"),
    )

    with pytest.raises(launch_module.LaunchOrchestrationError, match="inventory differs|file must be nonempty"):
        materialize_external_init_checkpoint(request)


def test_materialize_external_init_requires_attribution_files_in_version_manifest(tmp_path: Path) -> None:
    request = _external_request(tmp_path)
    _write_external_checkpoint(request.init_checkpoint_dir)
    attribution_directory = request.init_checkpoint_dir / "adam_attribution"
    attribution_directory.mkdir()
    for rank in range(4):
        (attribution_directory / f"rank{rank:05d}.pt").write_bytes(f"attribution-rank-{rank}".encode())

    with pytest.raises(launch_module.LaunchOrchestrationError, match="object-version manifest differs"):
        materialize_external_init_checkpoint(request)


def test_default_fork_fails_before_downloading_when_parent_attribution_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _external_request(tmp_path).model_dump(mode="python")
    payload["init_checkpoint"].pop("adam_attribution_policy")
    request = LaunchRequest.model_validate(payload)
    monkeypatch.setattr(
        launch_module.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("download before attribution check")
    )
    with pytest.raises(launch_module.LaunchOrchestrationError, match="lacks complete Adam attribution"):
        materialize_external_init_checkpoint(request)


@pytest.mark.parametrize("definition", [None, "unfaithful_cot_v3", "unfaithful_cot_v4"])
def test_default_fork_checks_behavior_semantics_without_requiring_old_readout_weights(
    tmp_path: Path, definition: str | None
) -> None:
    source = yaml.safe_load(_source_config_payload())
    if definition is None:
        source.pop("instrumentation")
    else:
        source["instrumentation"]["unfaithful_cot_definition"] = definition
        source["instrumentation"]["readout_gradient_kind"] = "score_function_transformers_sequence_is_v1"
    source_bytes = yaml.safe_dump(source).encode()
    payload = _external_request(tmp_path, source_config_payload=source_bytes).model_dump(mode="python")
    payload["init_checkpoint"].pop("adam_attribution_policy")
    request = LaunchRequest.model_validate(payload)
    if definition == launch_module.UNFAITHFUL_COT_DEFINITION_ID:
        launch_module.validate_external_init_source_config_payload(request, source_bytes)
    else:
        with pytest.raises(launch_module.LaunchOrchestrationError, match="diagnostic provenance|definition differs"):
            launch_module.validate_external_init_source_config_payload(request, source_bytes)
        payload["init_checkpoint"]["adam_attribution_policy"] = "reset"
        launch_module.validate_external_init_source_config_payload(LaunchRequest.model_validate(payload), source_bytes)


def test_materialize_external_init_rejects_missing_structure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _external_request(tmp_path)
    request.output_dir.mkdir(parents=True)
    monkeypatch.setattr(launch_module, "_aws_environment", lambda _request: {})
    monkeypatch.setattr(
        launch_module.subprocess,
        "run",
        lambda argv, **_kwargs: subprocess.CompletedProcess(
            argv,
            0,
            json.dumps(
                {
                    "VersionId": request.init_checkpoint.object_versions[0].version_id,
                    "ETag": f'"{request.init_checkpoint.object_versions[0].etag}"',
                }
            ),
            "",
        ),
    )

    with pytest.raises(launch_module.LaunchOrchestrationError, match="object size differs"):
        materialize_external_init_checkpoint(request)

    assert not request.init_checkpoint_dir.exists()
    assert (request.output_dir / launch_module._EXTERNAL_INIT_STAGING_DIRECTORY).is_dir()


def test_materialize_external_init_retries_an_interrupted_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _external_request(tmp_path)
    request.output_dir.mkdir(parents=True)
    monkeypatch.setattr(launch_module, "_aws_environment", lambda _request: {})
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    calls = 0

    def fake_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return subprocess.CompletedProcess(argv, 1, "", "interrupted")
        return _download_versioned_fixture(request, tmp_path / "manifest-source", argv)

    monkeypatch.setattr(launch_module.subprocess, "run", fake_run)
    with pytest.raises(launch_module.LaunchOrchestrationError, match="versioned checkpoint object download failed"):
        materialize_external_init_checkpoint(request)

    materialize_external_init_checkpoint(request)

    assert calls == len(request.init_checkpoint.object_versions) + 1
    assert request.init_checkpoint_dir.is_dir()
    assert not (request.output_dir / launch_module._EXTERNAL_INIT_STAGING_DIRECTORY).exists()


def test_versioned_download_rejects_nested_symlink_before_external_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _external_request(tmp_path)
    payload = request.model_dump(mode="python")
    payload["init_checkpoint"]["object_versions"] = [
        next(
            item
            for item in payload["init_checkpoint"]["object_versions"]
            if item["relative_path"].startswith("global_step75/")
        )
    ]
    request = LaunchRequest.model_validate(payload)
    destination = request.output_dir / launch_module._EXTERNAL_INIT_STAGING_DIRECTORY / "checkpoint-75"
    destination.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (destination / "global_step75").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(
        launch_module.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("symlink validation happened after the external write"),
    )

    with pytest.raises(launch_module.LaunchOrchestrationError, match="non-symlink directory"):
        launch_module._download_versioned_external_init_checkpoint(request, destination)

    assert list(outside.iterdir()) == []


def test_materialize_external_init_revalidates_an_existing_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _external_request(tmp_path)
    _write_external_checkpoint(request.init_checkpoint_dir)
    receipt = launch_module._build_external_init_download_receipt(request, request.init_checkpoint_dir)
    request.external_init_download_receipt.write_text(receipt.model_dump_json(), encoding="utf-8")
    pinned_environment = {"AWS_PROFILE": "request-profile"}
    uploads: list[dict[str, object]] = []
    monkeypatch.setattr(launch_module, "_aws_environment", lambda _request: pinned_environment)
    monkeypatch.setattr(
        launch_module,
        "upload_create_only_files",
        lambda **kwargs: uploads.append(kwargs) or [],
    )
    monkeypatch.setattr(
        launch_module.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("existing checkpoint triggered an S3 sync"),
    )

    materialize_external_init_checkpoint(request)

    assert request.init_checkpoint_dir.is_dir()
    assert len(uploads) == 1
    assert uploads[0]["aws_environment"] == pinned_environment


def test_materialize_external_init_rejects_same_size_content_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _external_request(tmp_path)
    _write_external_checkpoint(request.init_checkpoint_dir)
    receipt = launch_module._build_external_init_download_receipt(request, request.init_checkpoint_dir)
    request.external_init_download_receipt.write_text(receipt.model_dump_json(), encoding="utf-8")
    adapter_path = request.init_checkpoint_dir / "adapter_model.safetensors"
    adapter_path.write_bytes(b"changed")
    assert adapter_path.stat().st_size == next(
        item.size_bytes for item in request.init_checkpoint.object_versions if item.relative_path == adapter_path.name
    )
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])

    with pytest.raises(launch_module.LaunchOrchestrationError, match="differs from its verified download receipt"):
        materialize_external_init_checkpoint(request)


def test_materialize_external_init_rejects_an_existing_corrupt_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _external_request(tmp_path)
    _write_external_checkpoint(request.init_checkpoint_dir)
    (request.init_checkpoint_dir / "trainer_state.json").write_text(
        json.dumps({"global_step": 74, "max_steps": 400}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        launch_module.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("existing checkpoint triggered an S3 sync"),
    )

    with pytest.raises(launch_module.LaunchOrchestrationError, match="failed structural validation"):
        materialize_external_init_checkpoint(request)


def test_materialize_external_init_rejects_invalid_scheduler_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _external_request(tmp_path)
    scheduler_path = tmp_path / "manifest-source" / "scheduler.pt"
    torch.save({"last_epoch": 74, "_step_count": 75}, scheduler_path)
    payload = request.model_dump(mode="python")
    for version in payload["init_checkpoint"]["object_versions"]:
        if version["relative_path"] == "scheduler.pt":
            version["size_bytes"] = scheduler_path.stat().st_size
    request = LaunchRequest.model_validate(payload)
    request.output_dir.mkdir(parents=True)
    monkeypatch.setattr(launch_module, "_aws_environment", lambda _request: {})

    def fake_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return _download_versioned_fixture(request, tmp_path / "manifest-source", argv)

    monkeypatch.setattr(launch_module.subprocess, "run", fake_run)

    with pytest.raises(launch_module.LaunchOrchestrationError, match="failed structural validation"):
        materialize_external_init_checkpoint(request)

    assert not request.init_checkpoint_dir.exists()


@pytest.mark.parametrize("use_bias_correction_kl", [False, True])
def test_trainer_argv_and_validation_preserve_kl_estimator(use_bias_correction_kl: bool) -> None:
    request = load_launch_request(Path(__file__).parents[2] / "launching/configs/production_template_base_v3.yaml")
    request = request.model_copy(
        update={"trainer": request.trainer.model_copy(update={"use_bias_correction_kl": use_bias_correction_kl})}
    )
    execution_paths = request.resolve_execution_paths()
    argv = _trainer_argv(request, execution_paths)
    estimator_flags = [argument for argument in argv if "bias-correction-kl" in argument]
    assert estimator_flags == ["--use-bias-correction-kl" if use_bias_correction_kl else "--no-use-bias-correction-kl"]
    validation_request = launch_module._static_validation_request(request, execution_paths)
    assert validation_request.use_bias_correction_kl is use_bias_correction_kl


def test_historical_request_without_sampler_mode_preserves_merged_trainer_arguments() -> None:
    request = _base_request()
    arguments = _trainer_argv(request, request.resolve_execution_paths())

    assert arguments[arguments.index("--sampler-adapter-mode") + 1] == request.model.sampler_adapter_mode
    assert request.model.sampler_adapter_mode == "merged_bf16"
