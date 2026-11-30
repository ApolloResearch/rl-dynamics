import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path

import pytest
import torch
import yaml
from hsg_diagnostics import launch
from hsg_diagnostics.attempts_and_resume import recovery_gate_boundary as boundary_module
from hsg_diagnostics.attempts_and_resume.recovery_gate_boundary import (
    assert_gate_owner_stopped,
    collect_gate_boundary,
    verify_gate_boundary,
)
from hsg_diagnostics.checks_and_verification.checkpoint_publication_gate import CheckpointPublicationReady
from hsg_diagnostics.constants import ARM_SEED, READOUT_GRADIENT_KIND, WORLD_SIZE, global_rollout_id, policy_id
from hsg_diagnostics.launching.launch_config import LaunchRequest, load_launch_request
from hsg_diagnostics.readout_and_terms.em_labeler import em_definition
from hsg_diagnostics.readout_and_terms.stream_manifest import (
    StreamManifest,
    build_stream_manifest,
    save_stream_manifest,
)
from hsg_diagnostics.storage_and_upload.archive import StepSummary, summarize_readout_importance_weights
from hsg_diagnostics.storage_and_upload.async_state import (
    AsyncStateManifest,
    AsyncStateSidecarEntry,
    CheckpointFile,
    CheckpointReference,
    ConsumptionManifestRecord,
    PendingBatchSidecar,
    save_async_state_manifest,
    save_pending_state,
)
from hsg_diagnostics.tests.checks_and_verification.test_verify_run import (
    RUN_ID,
    _dataset_rows,
    _instrumentation_config,
    _pending_sidecar,
)
from hsg_diagnostics.tests.storage_and_upload.test_archive import _step_summary
from hsg_diagnostics.tests.storage_and_upload.test_readout_is_archive import _importance_rows
from pydantic import BaseModel, ConfigDict

ATTEMPT_ID = "0123456789abcdef0123456789abcdef"


class MemoryGateStore:
    def __init__(self, root: Path, objects: dict[str, bytes]) -> None:
        self.root = root
        self.objects = objects

    def read(self, path: Path) -> bytes | None:
        return self.objects.get(path.relative_to(self.root).as_posix())

    def publish_create_only(self, path: Path) -> None:
        raise AssertionError(f"Read-only boundary tried to publish {path}")

    def publish_transition(self, path: Path, expected_payload: bytes | None) -> None:
        raise AssertionError(f"Read-only boundary tried to transition {path}")


class GateFixture(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    request: LaunchRequest
    store: MemoryGateStore


@cache
def _fixture_stream() -> StreamManifest:
    return build_stream_manifest(_dataset_rows(), ARM_SEED)


def build_gate_fixture(tmp_path: Path, *, retain_aggregates: bool = False, track_em: bool = False) -> GateFixture:
    """Real CPU checkpoint/sidecar validators and an in-memory remote store for recovery integration tests."""
    template = Path(__file__).parents[2] / "launching" / "configs" / "production_template_base_v3.yaml"
    payload = load_launch_request(template).model_dump(mode="json")
    root = tmp_path / payload["identity"]["run_name"]
    payload["paths"]["run_dir"] = str(root)
    storage = "sketches_and_aggregates" if retain_aggregates else "sketches"
    payload["trainer"].update(stop_after_steps=3, gradient_storage=storage, gradient_sketches=True, track_em=track_em)
    payload["checkpoint_validation"] = {"gate_directory": str(tmp_path / "gate"), "gate_step": 2}
    request = LaunchRequest.model_validate(payload)
    request.run_artifact_dir.mkdir(parents=True)
    now = datetime(2026, 9, 15, tzinfo=UTC)
    attempt = launch.LaunchAttemptRecord(
        format="aisi_hsg_attempt_v1",
        attempt_id=ATTEMPT_ID,
        started_at_utc=now,
        mode="fresh",
        resume_from_checkpoint=None,
        repository_commit=request.repository_commit,
        tmux_session=request.process.tmux_session,
        checkpoint_validation=request.checkpoint_validation,
    )
    current = launch.CurrentAttemptMarker(
        format="aisi_hsg_current_attempt_v1",
        attempt_id=ATTEMPT_ID,
        started_at_utc=now,
        tmux_session=request.process.tmux_session,
    )
    election = launch.AttemptElectionRecord(
        format="aisi_hsg_attempt_election_v1",
        attempt=attempt,
        predecessor_attempt_id=None,
        predecessor_terminal_sha256=None,
    )
    attempt_payload = launch._serialize_attempt_model(attempt)
    claim = launch.AttemptExecutorClaim(
        format="aisi_hsg_attempt_executor_claim_v1",
        attempt_id=ATTEMPT_ID,
        executor_id="a" * 32,
        owner_kind="worker",
        claimed_at_utc=now,
        attempt_record_sha256=hashlib.sha256(attempt_payload).hexdigest(),
    )
    terminal = launch.TerminalMarker(
        format="aisi_hsg_terminal_v1",
        recorded_at_utc=now + timedelta(seconds=70),
        outcome="failed",
        normalized_exit_code=1,
        trainer_return_code=1,
        error_message="gate timeout",
    )
    files = {
        request.current_attempt_marker: launch._serialize_attempt_model(current),
        request.attempt_record(ATTEMPT_ID): attempt_payload,
        launch._attempt_election_root(request): launch._serialize_attempt_model(election),
        launch._attempt_executor_claim(request, ATTEMPT_ID): launch._serialize_attempt_model(claim),
        request.terminal_marker: launch._serialize_terminal_marker(terminal),
        request.attempt_terminal_marker(ATTEMPT_ID): launch._serialize_terminal_marker(terminal),
    }
    for path, value in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
    instrumentation = _instrumentation_config(diagnostics=True)
    instrumentation.update(
        gradient_storage=storage, gradient_sketches=True, readout_gradient_kind=READOUT_GRADIENT_KIND
    )
    if track_em:
        definition = em_definition()
        instrumentation.update(
            track_em=True,
            em_definition=definition["definition"],
            em_panel_sha256=definition["panel_sha256"],
            em_judge_prompt_sha256=definition["prompt_sha256"],
        )
    (request.run_artifact_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "run_id": request.identity.run_name,
                "repository_commit": request.repository_commit,
                "accounting_schema_version": "loss_faithful_v1",
                "instrumentation": instrumentation,
                "resolved_grpo_config": {"max_steps": 400},
            }
        )
    )
    stream = _fixture_stream()
    save_stream_manifest(stream, request.stream_manifest)
    checkpoint = request.output_dir / "checkpoint-1"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")
    (checkpoint / "optimizer.pt").write_bytes(b"optimizer")
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 1, "max_steps": 400}))
    torch.save({"last_epoch": 1, "_step_count": 2}, checkpoint / "scheduler.pt")
    state_dir = request.run_artifact_dir / "async_state" / checkpoint.name
    sidecars = []
    entries = []
    for rank in range(WORLD_SIZE):
        rng = checkpoint / f"rng_state_{rank}.pth"
        rng.write_bytes(b"rng")
        attribution = checkpoint / "adam_attribution" / f"rank{rank:05d}.pt"
        attribution.parent.mkdir(exist_ok=True)
        torch.save({"moment": torch.tensor([rank + 0.125])}, attribution)
        original = _pending_sidecar(stream, optimizer_updates=1, stream_start_step=0, rank=rank)
        sidecar = PendingBatchSidecar.model_validate_json(
            original.model_dump_json().replace(RUN_ID, request.identity.run_name)
        )
        path = state_dir / f"rank_{rank:02d}.json"
        save_pending_state(path, sidecar, rng_state_path=rng)
        sidecars.append(path)
        entries.append(AsyncStateSidecarEntry(rank=rank, relative_path=path.name, size_bytes=path.stat().st_size))
    first_sidecar = PendingBatchSidecar.model_validate_json(sidecars[0].read_bytes())
    manifest = AsyncStateManifest(
        optimizer_updates=1,
        checkpoint_id="checkpoint-1",
        policy_id=policy_id(request.identity.run_name, 1),
        state_kind="pending_train_batch",
        stream_batch_id="stream_batch_000001",
        generation_batch_id=f"{request.identity.run_name}|stream_batch_000001",
        stream_cursor=first_sidecar.stream_cursor,
        grpo_private_step=first_sidecar.grpo_private_step,
        pending_buffer_position=0,
        sidecars=entries,
        adam_attribution_state="exact",
        checkpoint=CheckpointReference(
            checkpoint_id="checkpoint-1",
            relative_path="checkpoint-1",
            files=[
                CheckpointFile(
                    relative_path=path.relative_to(checkpoint).as_posix(),
                    size_bytes=path.stat().st_size,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest()
                    if path.parent.name == "adam_attribution"
                    else None,
                )
                for path in sorted(checkpoint.rglob("*"))
                if path.is_file()
            ],
        ),
    )
    save_async_state_manifest(
        state_dir / "manifest.json", manifest, sidecar_paths=sidecars, checkpoint_root=checkpoint.parent
    )
    (state_dir / "complete.flag").touch()
    consumption = ConsumptionManifestRecord(
        run_id=request.identity.run_name,
        generation_batch_id=f"{request.identity.run_name}|stream_batch_000000",
        stream_batch_id="stream_batch_000000",
        generation_batch_index=0,
        population="train",
        optimizer_cell=0,
        sampling_policy_id=policy_id(request.identity.run_name, 0),
        consuming_policy_id=policy_id(request.identity.run_name, 0),
        consumed=True,
        rollout_ids=[global_rollout_id(request.identity.run_name, 0, "train", row) for row in range(64)],
        recorded_at_utc=now.isoformat(),
    )
    (request.run_artifact_dir / "consumption_manifest.jsonl").write_text(consumption.model_dump_json() + "\n")
    segments = request.run_artifact_dir / "consumption_manifest_segments"
    segments.mkdir()
    (segments / "optimizer_cell_000000.jsonl").write_text(consumption.model_dump_json() + "\n")
    previous_gradient = root / "gradients" / "step_000000"
    previous_gradient.mkdir(parents=True)
    summary_payload = _step_summary("20260915T000000_aaaaaaaa").model_dump(mode="python")
    summary_payload.update(
        gradient_storage=storage,
        derived_artifacts=[
            item
            for item in summary_payload["derived_artifacts"]
            if retain_aggregates or not item["relative_path"].endswith(".pt")
        ],
        readout_gradient_kind=READOUT_GRADIENT_KIND,
        readout_label_population={"hack": "complete_fixed_prompt_panel"},
        readout_importance_diagnostics=summarize_readout_importance_weights(_importance_rows(1.0)),
    )
    summary = StepSummary.model_validate(summary_payload)
    (previous_gradient / "summary.json").write_text(summary.model_dump_json())
    (previous_gradient / "manifest.jsonl").write_text("{}\n")
    (previous_gradient / "complete.flag").write_text("complete\n")
    legacy_log = request.rollout_dir / "rank00" / "step0001.jsonl"
    legacy_log.parent.mkdir(parents=True)
    legacy_log.write_text('{"global_step":1,"rank":0,"completion":"failed-attempt evidence"}\n')
    store = MemoryGateStore(
        root, {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    )
    validation = request.checkpoint_validation
    assert validation is not None and validation.gate_directory is not None
    validation.gate_directory.mkdir()
    candidate = request.output_dir / "checkpoint-2"
    candidate_state = request.run_artifact_dir / "async_state" / "checkpoint-2"
    for rank in range(WORLD_SIZE):
        path = candidate / "adam_attribution" / f"rank{rank:05d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"new moment")
        candidate_state.mkdir(parents=True, exist_ok=True)
        (candidate_state / f"rank_{rank:02d}.json").write_text("{}")
        ready = CheckpointPublicationReady(
            checkpoint_directory=str(candidate),
            optimizer_updates=2,
            rank=rank,
            pid=50000 + rank,
            recorded_at_utc=now + timedelta(seconds=5),
        )
        (validation.gate_directory / f"checkpoint-2-rank{rank:05d}.ready.json").write_text(ready.model_dump_json())
    (request.rollout_dir / "readout" / "step_000001").mkdir(parents=True)
    return GateFixture(request=request, store=store)


@pytest.mark.parametrize("retain_aggregates", [False, True])
def test_gate_boundary_records_exact_previous_checkpoint_and_can_reverify_after_quarantine(
    tmp_path: Path, retain_aggregates: bool
) -> None:
    fixture = build_gate_fixture(tmp_path, retain_aggregates=retain_aggregates)
    boundary = collect_gate_boundary(fixture.request, store=fixture.store)
    assert boundary.optimizer_step == 1 and boundary.candidate_step == 2
    assert boundary.attempt_id == ATTEMPT_ID
    assert (
        len([item for item in boundary.protected_files if "/adam_attribution/" in item.relative_path and item.sha256])
        == 4
    )
    assert boundary.remote_absent_relative_roots == boundary.absent_relative_paths
    assert all(item.sha256 is not None for item in boundary.protected_files)
    assert boundary.quarantine_relative_roots == [
        "run/checkpoints/checkpoint-2",
        "run/async_state/checkpoint-2",
        "run/rollouts/readout/step_000001",
        "run/eval_logs/readout/step_000001.eval",
        "run/rollouts/rank00/step0001.jsonl",
        "run/rollouts/rank01/step0001.jsonl",
        "run/rollouts/rank02/step0001.jsonl",
        "run/rollouts/rank03/step0001.jsonl",
    ]
    for relative in boundary.quarantine_relative_roots:
        path = boundary.run_root / relative
        if path.is_dir():
            shutil.rmtree(path)
        elif path.is_file():
            path.unlink()
    verify_gate_boundary(fixture.request, boundary=boundary, store=fixture.store)


@pytest.mark.parametrize("location", ["local", "remote"])
def test_retained_aggregate_gate_rejects_an_already_published_candidate_direction(
    tmp_path: Path, location: str
) -> None:
    fixture = build_gate_fixture(tmp_path, retain_aggregates=True)
    relative = "gradients/step_000001/grad_p_readout_hack.pt"
    if location == "local":
        path = fixture.request.paths.run_dir / relative
        path.parent.mkdir(parents=True)
        torch.save(torch.ones(7, dtype=torch.bfloat16), path)
    else:
        fixture.store.objects[relative] = b"published aggregate"

    with pytest.raises(ValueError, match="artifact crosses the recovery boundary"):
        collect_gate_boundary(fixture.request, store=fixture.store)


@pytest.mark.parametrize("artifact", ["config", "summary"])
def test_retained_aggregate_gate_rejects_historical_storage_mismatch(tmp_path: Path, artifact: str) -> None:
    fixture = build_gate_fixture(tmp_path, retain_aggregates=True)
    if artifact == "config":
        path = fixture.request.run_artifact_dir / "config.yaml"
        payload = yaml.safe_load(path.read_bytes())
        payload["instrumentation"]["gradient_storage"] = "sketches"
        path.write_text(yaml.safe_dump(payload))
    else:
        path = fixture.request.paths.run_dir / "gradients" / "step_000000" / "summary.json"
        payload = json.loads(path.read_bytes())
        payload["gradient_storage"] = "sketches"
        payload["derived_artifacts"] = [
            item for item in payload["derived_artifacts"] if not item["relative_path"].endswith(".pt")
        ]
        path.write_text(json.dumps(payload))
    fixture.store.objects[path.relative_to(fixture.request.paths.run_dir).as_posix()] = path.read_bytes()

    with pytest.raises(ValueError, match="storage differs|does not match the committed"):
        collect_gate_boundary(fixture.request, store=fixture.store)


@pytest.mark.parametrize(
    ("saved_em_settings", "message"),
    [
        (
            {"track_em": False, "em_definition": None, "em_panel_sha256": None, "em_judge_prompt_sha256": None},
            "EM tracking differs from the recovery request",
        ),
        ({"em_definition": "em_aisi_strict_broader_v3"}, "EM definition differs from the active one"),
    ],
)
def test_gate_of_a_request_that_tracks_em_rejects_a_run_saved_with_other_em_settings(
    tmp_path: Path, saved_em_settings: dict[str, object], message: str
) -> None:
    fixture = build_gate_fixture(tmp_path, track_em=True)
    path = fixture.request.run_artifact_dir / "config.yaml"
    payload = yaml.safe_load(path.read_bytes())
    payload["instrumentation"].update(saved_em_settings)
    path.write_text(yaml.safe_dump(payload))
    fixture.store.objects[path.relative_to(fixture.request.paths.run_dir).as_posix()] = path.read_bytes()

    with pytest.raises(ValueError, match=message):
        collect_gate_boundary(fixture.request, store=fixture.store)


def test_gate_boundary_revalidation_rejects_same_size_optimizer_mutation(tmp_path: Path) -> None:
    fixture = build_gate_fixture(tmp_path)
    boundary = collect_gate_boundary(fixture.request, store=fixture.store)
    optimizer = fixture.request.output_dir / "checkpoint-1" / "optimizer.pt"
    payload = bytearray(optimizer.read_bytes())
    payload[-1] ^= 1
    optimizer.write_bytes(payload)

    with pytest.raises(ValueError, match="Protected gate boundary changed during recovery"):
        verify_gate_boundary(fixture.request, boundary=boundary, store=fixture.store)


@pytest.mark.parametrize(
    "change",
    ["attribution", "terminal", "local_successor", "remote_complete", "later_checkpoint", "extra_checkpoint_file"],
)
def test_gate_boundary_rejects_changed_or_committed_state(tmp_path: Path, change: str) -> None:
    fixture = build_gate_fixture(tmp_path)
    request = fixture.request
    match change:
        case "attribution":
            path = request.output_dir / "checkpoint-1" / "adam_attribution" / "rank00000.pt"
            payload = bytearray(path.read_bytes())
            payload[-1] ^= 1
            path.write_bytes(payload)
        case "terminal":
            request.terminal_marker.write_bytes(b"changed")
        case "local_successor":
            path = launch._attempt_election_successor(request, ATTEMPT_ID)
            path.parent.mkdir(exist_ok=True)
            path.write_text("unexpected")
        case "remote_complete":
            fixture.store.objects["run/async_state/checkpoint-2/complete.flag"] = b""
        case "later_checkpoint":
            (request.output_dir / "checkpoint-3").mkdir()
        case "extra_checkpoint_file":
            (request.output_dir / "checkpoint-1" / "extra").touch()
    with pytest.raises(ValueError):
        collect_gate_boundary(request, store=fixture.store)


@pytest.mark.parametrize("live", [None, "tmux", "rank", "vllm", "process", "gpu"])
def test_stopped_owner_check_is_read_only_and_rejects_live_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live: str | None
) -> None:
    fixture = build_gate_fixture(tmp_path)
    boundary = collect_gate_boundary(fixture.request, store=fixture.store)
    monkeypatch.setattr(boundary_module.SubprocessTmuxRuntime, "has_session", lambda self, name: live == "tmux")

    def signal_probe(pid: int, signal: int) -> None:
        assert signal == 0
        if live != "rank":
            raise ProcessLookupError(pid)

    monkeypatch.setattr(boundary_module.os, "kill", signal_probe)

    def run_probe(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        output = ""
        if argv[0] == "ps" and live == "process":
            output = f"123 python {fixture.request.paths.run_dir}/trainer.py\n"
        if argv[0] == "nvidia-smi" and live == "gpu":
            output = "123\n"
        return subprocess.CompletedProcess(argv, 0, output, "")

    monkeypatch.setattr(boundary_module.subprocess, "run", run_probe)
    if live == "vllm":
        fixture.request.vllm_pid_path.write_text("123")
    if live is None:
        assert_gate_owner_stopped(fixture.request, boundary)
    else:
        with pytest.raises(ValueError):
            assert_gate_owner_stopped(fixture.request, boundary)
