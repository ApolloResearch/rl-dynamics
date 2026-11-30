"""Read-only preflight for a disposable run stopped at the K+1 publication gate."""

import hashlib
import os
import stat
import subprocess
from pathlib import Path
from typing import Literal

import yaml
from hsg_diagnostics import launch
from hsg_diagnostics.attempts_and_resume.checkpoint_restore import (
    validate_checkpoint_structure,
)
from hsg_diagnostics.checks_and_verification.checkpoint_publication_gate import (
    CheckpointPublicationReady,
)
from hsg_diagnostics.constants import LABEL_EM, WORLD_SIZE, policy_id, readout_gradient_kind_for
from hsg_diagnostics.launch import AttemptElectionStore
from hsg_diagnostics.launching.launch_config import LaunchRequest
from hsg_diagnostics.launching.launch_processes import SubprocessTmuxRuntime
from hsg_diagnostics.readout_and_terms.em_readout import EM_DEFINITION_ID
from hsg_diagnostics.storage_and_upload.archive import (
    StepSummary,
    derived_artifact_relative_paths,
)
from hsg_diagnostics.storage_and_upload.async_state import (
    ConsumptionManifestRecord,
    RunConfigArtifact,
    load_async_state_manifest,
)
from pydantic import BaseModel, ConfigDict


class ProtectedGateFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    relative_path: str
    size_bytes: int
    sha256: str | None


class GateBoundary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_root: Path
    optimizer_step: int
    candidate_step: int
    attempt_id: str
    protected_files: list[ProtectedGateFile]
    absent_relative_paths: list[str]
    remote_absent_relative_roots: list[str]
    quarantine_relative_roots: list[str]
    label_set_root: str
    gate_ready: list[CheckpointPublicationReady]
    # Large remote optimizer/attribution payloads are not downloaded. The matching manifest and completed
    # transaction bind their publication. The local snapshot hashes every checkpoint payload;
    # attribution hashes additionally match the committed manifest.
    remote_checkpoint_validation: Literal["matching_manifest_and_completion_contract"] = (
        "matching_manifest_and_completion_contract"
    )


def _regular_file(root: Path, relative_path: str) -> Path:
    path = root / relative_path
    if Path(relative_path).is_absolute() or ".." in Path(relative_path).parts:
        raise ValueError(f"Recovery path is not relative: {relative_path}")
    for component in (path, *path.parents):
        if component.is_symlink():
            raise ValueError(f"Recovery paths must not contain symlinks: {component}")
        if component == root:
            break
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f"Recovery artifact must be a regular file: {path}")
    return path


def _file_identity(root: Path, relative_path: str, *, hash_payload: bool) -> ProtectedGateFile:
    path = _regular_file(root, relative_path)
    digest = None
    if hash_payload:
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return ProtectedGateFile(relative_path=relative_path, size_bytes=path.stat().st_size, sha256=digest)


def _matching_remote_file(request: LaunchRequest, store: AttemptElectionStore, path: Path) -> bytes:
    _regular_file(request.paths.run_dir, path.relative_to(request.paths.run_dir).as_posix())
    payload = path.read_bytes()
    if store.read(path) != payload:
        raise ValueError(f"Local and remote recovery artifact disagree: {path}")
    return payload


def _require_absent(request: LaunchRequest, store: AttemptElectionStore, relative_paths: list[str]) -> None:
    for relative_path in relative_paths:
        path = request.paths.run_dir / relative_path
        if path.exists() or path.is_symlink() or store.read(path) is not None:
            raise ValueError(f"Committed or unexpected artifact crosses the recovery boundary: {relative_path}")


def _collect_boundary(request: LaunchRequest, store: AttemptElectionStore, *, require_tail: bool) -> GateBoundary:
    validation = request.checkpoint_validation
    if (
        validation is None
        or validation.gate_step is None
        or validation.gate_directory is None
        or validation.gate_step < 2
        or not request.is_controlled_partial
        or request.init_start_step != 0
        or request.trainer.gradient_storage == "full"
        or request.trainer.hidden_skill_gap_every != 1
        or request.gpu_topology.world_size != WORLD_SIZE
        or WORLD_SIZE != 4
    ):
        raise ValueError(
            "Recovery requires a controlled four-rank sketch run with continuous attribution and gate >= 2"
        )
    root = request.paths.run_dir
    if root.is_symlink() or root.resolve() != root or not root.is_dir():
        raise ValueError("Recovery run root must be an existing canonical directory")
    candidate = validation.gate_step
    step = candidate - 1
    for directory, prefix, maximum in (
        (request.output_dir, "checkpoint-", candidate),
        (request.run_artifact_dir / "async_state", "checkpoint-", candidate),
        (root / "gradients", "step_", step),
        (request.run_artifact_dir / "consumption_manifest_segments", "optimizer_cell_", step),
    ):
        for path in directory.glob(f"{prefix}*"):
            suffix = path.name.removeprefix(prefix).removesuffix(".jsonl")
            if not suffix.isdigit() or int(suffix) > maximum:
                raise ValueError(f"Unexpected later or malformed recovery namespace: {path}")
    chain = launch._load_remote_attempt_election_chain(request, store)
    if chain is None:
        raise ValueError("Recovery requires a durable attempt election")
    attempt = chain.head.attempt
    if (
        attempt.repository_commit != request.repository_commit
        or attempt.checkpoint_validation != validation
        or attempt.mode != request.identity.mode
        or attempt.resume_from_checkpoint
        != (None if request.identity.resume_from_checkpoint is None else str(request.identity.resume_from_checkpoint))
    ):
        raise ValueError("Failed attempt does not match the supplied gate launch request")
    control_paths = [
        request.current_attempt_marker,
        request.attempt_record(attempt.attempt_id),
        request.attempt_terminal_marker(attempt.attempt_id),
        request.terminal_marker,
        launch._attempt_executor_claim(request, attempt.attempt_id),
        launch._attempt_election_root(request),
        *(launch._attempt_election_successor(request, item.attempt.attempt_id) for item in chain.records[:-1]),
    ]
    payloads = {path: _matching_remote_file(request, store, path) for path in control_paths}
    current = launch._parse_remote_attempt_model(
        payloads[request.current_attempt_marker], launch.CurrentAttemptMarker, "current attempt"
    )
    if not isinstance(current, launch.CurrentAttemptMarker) or (
        current.attempt_id != attempt.attempt_id
        or current.started_at_utc != attempt.started_at_utc
        or current.tmux_session != attempt.tmux_session
    ):
        raise ValueError("Local/remote current attempt does not identify the elected failed head")
    terminal_payload = payloads[request.attempt_terminal_marker(attempt.attempt_id)]
    terminal = launch._parse_remote_terminal_marker(terminal_payload, "failed gate attempt")
    if terminal.outcome != "failed" or terminal_payload != payloads[request.terminal_marker]:
        raise ValueError("Recovery requires the exact canonical failed attempt terminal")
    claim = launch._parse_remote_attempt_model(
        payloads[launch._attempt_executor_claim(request, attempt.attempt_id)],
        launch.AttemptExecutorClaim,
        "failed gate executor claim",
    )
    if not isinstance(claim, launch.AttemptExecutorClaim) or (
        claim.attempt_id != attempt.attempt_id
        or claim.owner_kind != "worker"
        or claim.attempt_record_sha256
        != hashlib.sha256(payloads[request.attempt_record(attempt.attempt_id)]).hexdigest()
    ):
        raise ValueError("Gate attempt executor claim does not bind the failed worker")

    ready = []
    for rank in range(WORLD_SIZE):
        path = _regular_file(validation.gate_directory, f"checkpoint-{candidate}-rank{rank:05d}.ready.json")
        record = CheckpointPublicationReady.model_validate_json(path.read_bytes())
        if (
            record.rank != rank
            or record.optimizer_updates != candidate
            or record.checkpoint_directory != str(request.output_dir / f"checkpoint-{candidate}")
            or not attempt.started_at_utc <= record.recorded_at_utc <= terminal.recorded_at_utc
            or record.pid <= 0
        ):
            raise ValueError("Gate readiness does not identify the failed attempt boundary")
        ready.append(record)
    if len({record.pid for record in ready}) != WORLD_SIZE:
        raise ValueError("Gate rank PIDs must be distinct")
    release = validation.gate_directory / f"checkpoint-{candidate}.release"
    if release.exists() or release.is_symlink():
        raise ValueError("The failed gate must never have been released")

    state_directory = request.run_artifact_dir / "async_state" / f"checkpoint-{step}"
    state_paths = [state_directory / "manifest.json", state_directory / "complete.flag"]
    sidecars = [state_directory / f"rank_{rank:02d}.json" for rank in range(WORLD_SIZE)]
    for path in [*state_paths, *sidecars]:
        _matching_remote_file(request, store, path)
    if (state_directory / "complete.flag").read_bytes() != b"":
        raise ValueError("Previous async completion marker has unexpected contents")
    checkpoint = request.output_dir / f"checkpoint-{step}"
    manifest = load_async_state_manifest(
        state_directory / "manifest.json",
        sidecar_paths=sidecars,
        checkpoint_root=request.output_dir,
        checksum_rank=None,
    )
    expected_checkpoint_paths = {item.relative_path for item in manifest.checkpoint.files}
    actual_checkpoint_paths = {
        path.relative_to(checkpoint).as_posix() for path in checkpoint.rglob("*") if path.is_file()
    }
    if actual_checkpoint_paths != expected_checkpoint_paths:
        raise ValueError("Previous checkpoint inventory differs from its manifest")
    if (
        manifest.optimizer_updates != step
        or manifest.policy_id != policy_id(request.identity.run_name, step)
        or manifest.adam_attribution_state != "exact"
        or manifest.state_kind != "pending_train_batch"
    ):
        raise ValueError("Previous checkpoint must contain exact attribution and the expected pending batch")
    validate_checkpoint_structure(
        checkpoint, expected_step=step, expected_max_steps=request.trainer.max_steps, expected_world_size=WORLD_SIZE
    )
    protected_paths = [
        *control_paths,
        *state_paths,
        *sidecars,
        request.run_artifact_dir / "config.yaml",
        request.stream_manifest,
    ]
    _matching_remote_file(request, store, request.stream_manifest)
    config_path = request.run_artifact_dir / "config.yaml"
    config = RunConfigArtifact.model_validate(yaml.safe_load(_matching_remote_file(request, store, config_path)))
    if (
        config.run_id != request.identity.run_name
        or not config.instrumentation.hidden_skill_gap_diagnostics
        or config.instrumentation.gradient_storage != request.trainer.gradient_storage
    ):
        raise ValueError("Persisted run identity/storage differs from the recovery request")
    if config.instrumentation.track_em != request.trainer.track_em:
        raise ValueError("Persisted EM tracking differs from the recovery request")
    if request.trainer.track_em and config.instrumentation.em_definition != EM_DEFINITION_ID:
        raise ValueError("Persisted EM definition differs from the active one, which the replayed update would use")
    config.instrumentation.require_current_readout_estimator(
        readout_gradient_kind_for(request.trainer.readout_importance_sampling)
    )
    consumption_path = request.run_artifact_dir / "consumption_manifest.jsonl"
    for path in (consumption_path,):
        _regular_file(root, path.relative_to(root).as_posix())
        for payload in (path.read_bytes(), store.read(path)):
            if payload is not None:
                for line in payload.splitlines():
                    if line.strip():
                        record = ConsumptionManifestRecord.model_validate_json(line)
                        if record.run_id != request.identity.run_name or record.generation_batch_index >= step:
                            raise ValueError("Consumption manifest reaches the uncommitted update or another run")
        protected_paths.append(path)
    previous_segment = (
        request.run_artifact_dir / "consumption_manifest_segments" / f"optimizer_cell_{step - 1:06d}.jsonl"
    )
    previous_segment_payload = _matching_remote_file(request, store, previous_segment)
    previous_segment_lines = previous_segment_payload.splitlines()
    if len(previous_segment_lines) != 1:
        raise ValueError("Previous consumption segment must contain exactly one record")
    previous_consumption = ConsumptionManifestRecord.model_validate_json(previous_segment_lines[0])
    if previous_consumption.run_id != request.identity.run_name or previous_consumption.optimizer_cell != step - 1:
        raise ValueError("Previous consumption segment does not match the committed checkpoint")
    protected_paths.append(previous_segment)
    previous_gradient = root / "gradients" / f"step_{step - 1:06d}"
    for filename in ("manifest.jsonl", "summary.json", "complete.flag"):
        path = previous_gradient / filename
        _matching_remote_file(request, store, path)
        protected_paths.append(path)
    if (previous_gradient / "complete.flag").read_bytes() != b"complete\n":
        raise ValueError("Previous gradient completion marker has unexpected contents")
    previous_summary = StepSummary.model_validate_json((previous_gradient / "summary.json").read_bytes())
    if previous_summary.step != step - 1 or previous_summary.gradient_storage != request.trainer.gradient_storage:
        raise ValueError("Previous gradient summary does not match the committed sketch checkpoint")
    if previous_summary.readout_gradient_kind != config.instrumentation.readout_gradient_kind:
        raise ValueError("Previous gradient summary does not use the current readout estimator; start a fresh run")

    gradient_step = f"gradients/step_{step:06d}"
    absent = [
        launch._attempt_election_successor(request, attempt.attempt_id).relative_to(root).as_posix(),
        f"run/async_state/checkpoint-{candidate}/manifest.json",
        f"run/async_state/checkpoint-{candidate}/complete.flag",
        f"run/consumption_manifest_segments/optimizer_cell_{step:06d}.jsonl",
        *(f"{gradient_step}/{name}" for name in ("manifest.jsonl", "summary.json", "complete.flag")),
        *(
            f"{gradient_step}/{name}"
            for name in derived_artifact_relative_paths(
                request.trainer.gradient_storage, em_enabled=request.trainer.track_em
            )
        ),
        *(f"run/rollouts/generation/{manifest.stream_batch_id}/rank_{rank:02d}.jsonl" for rank in range(WORLD_SIZE)),
    ]
    _require_absent(request, store, absent)
    quarantine = [
        f"run/checkpoints/checkpoint-{candidate}",
        f"run/async_state/checkpoint-{candidate}",
        f"run/rollouts/readout/step_{step:06d}",
        f"run/eval_logs/readout/step_{step:06d}.eval",
        *(f"run/rollouts/rank{rank:02d}/step{step:04d}.jsonl" for rank in range(WORLD_SIZE)),
    ]
    if request.trainer.track_em:
        # Appended last: the tail checks below index the first entries.
        quarantine.append(f"behaviors/{LABEL_EM}/{EM_DEFINITION_ID}/step_{step:06d}")
    if require_tail:
        for relative_root in quarantine[:3]:
            if not (root / relative_root).is_dir() or (root / relative_root).is_symlink():
                raise ValueError(f"Expected gate tail directory is missing or a symlink: {relative_root}")
        for rank in range(WORLD_SIZE):
            _regular_file(root, f"{quarantine[0]}/adam_attribution/rank{rank:05d}.pt")
            _regular_file(root, f"{quarantine[1]}/rank_{rank:02d}.json")
    protected = [_file_identity(root, path.relative_to(root).as_posix(), hash_payload=True) for path in protected_paths]
    for item in manifest.checkpoint.files:
        relative = (checkpoint / item.relative_path).relative_to(root).as_posix()
        # Reuse hashes already streamed and checked by load_async_state_manifest. Other payloads
        # need recovery snapshot hashes too, so same-size changes cannot pass revalidation.
        identity = _file_identity(root, relative, hash_payload=item.sha256 is None)
        protected.append(identity if item.sha256 is None else identity.model_copy(update={"sha256": item.sha256}))
    return GateBoundary(
        run_root=root,
        optimizer_step=step,
        candidate_step=candidate,
        attempt_id=attempt.attempt_id,
        protected_files=sorted(protected, key=lambda item: item.relative_path),
        absent_relative_paths=sorted(absent),
        remote_absent_relative_roots=sorted(absent),
        quarantine_relative_roots=quarantine,
        label_set_root=f"behaviors/unfaithful_cot/{config.instrumentation.unfaithful_cot_definition}/step_{step:06d}",
        gate_ready=ready,
    )


def collect_gate_boundary(request: LaunchRequest, *, store: AttemptElectionStore) -> GateBoundary:
    return _collect_boundary(request, store, require_tail=True)


def verify_gate_boundary(request: LaunchRequest, *, boundary: GateBoundary, store: AttemptElectionStore) -> None:
    if _collect_boundary(request, store, require_tail=False) != boundary:
        raise ValueError("Protected gate boundary changed during recovery")


def assert_gate_owner_stopped(request: LaunchRequest, boundary: GateBoundary) -> None:
    """Refuse live or ambiguous ownership; never signal or stop a process."""
    if request.paths.run_dir != boundary.run_root:
        raise ValueError("Recovery process check was given a different run")
    if SubprocessTmuxRuntime().has_session(request.process.tmux_session):
        raise ValueError("Gate attempt tmux session is still present")
    for ready in boundary.gate_ready:
        try:
            os.kill(ready.pid, 0)
        except ProcessLookupError:
            continue
        raise ValueError(f"Gate rank PID is still live or ambiguous: {ready.pid}")
    if request.vllm_pid_path.exists() or request.vllm_pid_path.is_symlink():
        raise ValueError("Owned vLLM PID file has not been released")
    processes = subprocess.run(["ps", "-eo", "pid=,args="], text=True, capture_output=True, check=True, timeout=10)
    for line in processes.stdout.splitlines():
        fields = line.strip().split(maxsplit=1)
        if len(fields) != 2 or int(fields[0]) == os.getpid():
            continue
        if str(boundary.run_root) in fields[1] or request.process.tmux_session in fields[1]:
            raise ValueError(f"A process still names the recovery run: PID {fields[0]}")
    gpu_ids = ",".join(str(value) for value in (*request.trainer_gpu_ids, *request.vllm_gpu_ids))
    gpu_processes = subprocess.run(
        ["nvidia-smi", f"--id={gpu_ids}", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    if gpu_processes.stdout.strip():
        raise ValueError("Allocated validation GPUs still have compute processes")
