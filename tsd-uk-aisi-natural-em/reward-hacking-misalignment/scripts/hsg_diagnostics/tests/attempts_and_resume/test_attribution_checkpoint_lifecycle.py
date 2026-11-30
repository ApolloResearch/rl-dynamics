"""Exercise production checkpoint methods on CPU without importing TRL or DeepSpeed.

Only the training imports are bypassed: method bodies are compiled directly from the runner.
Collectives are simulated; the real manifest/file validators run against temporary checkpoints.
"""

import __future__

import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import structlog
import torch
from hsg_diagnostics.checks_and_verification import checkpoint_publication_gate
from hsg_diagnostics.checks_and_verification.checkpoint_publication_gate import (
    checkpoint_publication_gate_is_enabled,
    wait_at_checkpoint_publication_gate,
)
from hsg_diagnostics.constants import EM_BEHAVIOR_LABELS, LIVE_BEHAVIOR_LABELS, TOTAL_STEPS, WORLD_SIZE, policy_id
from hsg_diagnostics.readout_and_terms.stream_manifest import StreamCursor
from hsg_diagnostics.sampler_adapter import MERGED_SAMPLER_ADAPTER_MODE
from hsg_diagnostics.storage_and_upload import async_state
from hsg_diagnostics.storage_and_upload.checkpoint_metrics import measure_checkpoint_phase
from hsg_diagnostics.tests.readout_and_terms.test_adam_attribution_checkpoint import _Harness


@pytest.fixture
def lifecycle() -> SimpleNamespace:
    source = Path(__file__).parents[3] / "run_codecontests_grpo_safe_repro.py"
    tree = ast.parse(source.read_text())
    methods = {
        "AsyncGenerationRuntime": {
            "bootstrap",
            "_publish_sampler_policy",
            "_require_sampler_lora",
            "_save_checkpoint_attribution",
            "publish_checkpoint_state",
            "restore_after_engine_initialization",
            "is_extraction_step",
            "_attribution_resume_path",
        },
        "RunnerDiagnosticPassAdapter": {
            "save_adam_attribution",
            "restore_adam_attribution",
            "reset_adam_attribution_after_gap",
        },
        "AsyncCheckpointStateCallback": {"__init__", "on_save"},
    }
    functions = {"_checkpoint_file_reference", "_empty_object_list", "_string_payloads", "_require_output_dir"}
    body: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in methods:
            node.bases = []
            node.body = [
                method
                for method in node.body
                if isinstance(method, ast.FunctionDef) and method.name in methods[node.name]
            ]
            body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in functions:
            body.append(node)
    namespace = {
        **vars(async_state),
        "Path": Path,
        "MERGED_SAMPLER_ADAPTER_MODE": MERGED_SAMPLER_ADAPTER_MODE,
        "hashlib": hashlib,
        "torch": torch,
        "StreamCursor": StreamCursor,
        "TOTAL_STEPS": TOTAL_STEPS,
        "LIVE_BEHAVIOR_LABELS": LIVE_BEHAVIOR_LABELS,
        "EM_BEHAVIOR_LABELS": EM_BEHAVIOR_LABELS,
        "policy_id": policy_id,
        "logger": structlog.get_logger(__name__),
        "measure_checkpoint_phase": measure_checkpoint_phase,
        "wait_at_checkpoint_publication_gate": wait_at_checkpoint_publication_gate,
        "checkpoint_publication_gate_is_enabled": checkpoint_publication_gate_is_enabled,
        "_steps_per_generation": lambda args: args.steps_per_generation,
    }

    def collective_error(_transport: object, **kwargs: object) -> None:
        error = kwargs["local_error"]
        if isinstance(error, BaseException):
            raise error

    namespace["broadcast_collective_local_error"] = collective_error
    exec(
        compile(
            ast.Module(body=body, type_ignores=[]), str(source), "exec", flags=__future__.annotations.compiler_flag
        ),
        namespace,
    )
    return SimpleNamespace(**namespace)


def _terminal_sidecar(rank: int) -> async_state.TerminalBatchSidecar:
    return async_state.TerminalBatchSidecar(
        state_kind="no_pending_train_batch",
        optimizer_updates=TOTAL_STEPS,
        checkpoint_id=f"checkpoint-{TOTAL_STEPS}",
        policy_id=policy_id("test-run", TOTAL_STEPS),
        rank=rank,
        stream_cursor=StreamCursor(next_batch_index=TOTAL_STEPS + 1),
        grpo_private_step=TOTAL_STEPS * 4,
        pending_buffer_position=0,
        next_request_dataset_state=async_state.NextRequestDatasetState(
            next_batch_index=TOTAL_STEPS + 1, stream_batch_id=None, dataset_positions=[]
        ),
    )


@pytest.mark.parametrize("failure", [None, "write", "gate"])
def test_checkpoint_completion_requires_attribution_publication(
    lifecycle: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str | None
) -> None:
    run_directory = tmp_path / "run"
    checkpoint = run_directory / "checkpoints" / f"checkpoint-{TOTAL_STEPS}"
    checkpoint.mkdir(parents=True)
    state_directory = run_directory / "async_state" / checkpoint.name
    events: list[str] = []
    entries = []
    for rank in range(WORLD_SIZE):
        rng = checkpoint / f"rng_state_{rank}.pth"
        rng.write_bytes(b"rng")
        sidecar_path = state_directory / f"rank_{rank:02d}.json"
        async_state.save_pending_state(sidecar_path, _terminal_sidecar(rank), rng_state_path=rng)
        entries.append(
            async_state.AsyncStateSidecarEntry(
                rank=rank, relative_path=sidecar_path.name, size_bytes=sidecar_path.stat().st_size
            ).model_dump_json()
        )
        if rank:
            path = checkpoint / "adam_attribution" / f"rank{rank:05d}.pt"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"other rank state")

    def save_attribution(**kwargs: object) -> bool:
        assert kwargs == {"checkpoint_directory": checkpoint, "optimizer_updates": TOTAL_STEPS}
        events.append("attribution")
        if failure == "write":
            raise OSError("injected attribution write failure")
        (checkpoint / "adam_attribution" / "rank00000.pt").write_bytes(b"rank zero state")
        return True

    def gather(output: list[object], value: str) -> None:
        output[:] = ["exact"] * WORLD_SIZE if value == "exact" else entries

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    runtime = lifecycle.AsyncGenerationRuntime()
    runtime.transport = object()
    runtime.rank = 0
    runtime.world_size = WORLD_SIZE
    runtime.run_id = "test-run"
    runtime.stream_start_step = 0
    runtime._bootstrap_attribution_restored = False
    runtime.remote_completion_required = False
    runtime.diagnostic_pass_runner = SimpleNamespace(save_adam_attribution=save_attribution)

    def commit(_trainer: object, *, optimizer_updates: int) -> None:
        assert optimizer_updates == TOTAL_STEPS
        manifest = async_state.load_async_state_manifest(
            state_directory / "manifest.json",
            sidecar_paths=[state_directory / f"rank_{rank:02d}.json" for rank in range(WORLD_SIZE)],
            checkpoint_root=checkpoint.parent,
        )
        assert manifest.adam_attribution_state == "exact"
        assert len([file for file in manifest.checkpoint.files if file.sha256 is not None]) == WORLD_SIZE
        events.append("committed")

    runtime.commit_checkpoint_artifacts = commit
    runtime.mark_checkpoint_complete = lambda **kwargs: events.append("complete")
    trainer = SimpleNamespace(
        args=SimpleNamespace(output_dir=str(checkpoint.parent), steps_per_generation=4), _step=1600
    )
    callback = lifecycle.AsyncCheckpointStateCallback(trainer=trainer, runtime=runtime)
    if failure == "gate":
        monkeypatch.setenv(checkpoint_publication_gate.GATE_DIRECTORY_ENV, str(tmp_path / "probe"))
        monkeypatch.setenv(checkpoint_publication_gate.GATE_STEP_ENV, str(TOTAL_STEPS))
        clock = iter([0.0, 61.0])
        monkeypatch.setattr(checkpoint_publication_gate.time, "monotonic", lambda: next(clock))
    if failure is not None:
        expected = OSError if failure == "write" else TimeoutError
        with pytest.raises(expected):
            callback.on_save(None, SimpleNamespace(global_step=TOTAL_STEPS), None)
        assert events == ["attribution"]
        assert not (state_directory / "manifest.json").exists()
    else:
        callback.on_save(None, SimpleNamespace(global_step=TOTAL_STEPS), None)
        assert events == ["attribution", "committed", "complete"]


@pytest.mark.parametrize("fail_load", [False, True])
def test_resume_restores_attribution_before_starting_future_work(
    lifecycle: SimpleNamespace, tmp_path: Path, fail_load: bool
) -> None:
    events: list[str] = []
    runtime = lifecycle.AsyncGenerationRuntime()
    runtime.transport = object()
    runtime.rank = 0
    runtime._restored_optimizer_updates = 8
    runtime._theta0_resume_checkpoint_path = None
    runtime._theta0_resume_state_directory = None
    runtime._restored_attribution_checkpoint = tmp_path
    trainer = object()

    def restore(actual_trainer: object, **kwargs: object) -> None:
        assert actual_trainer is trainer
        assert kwargs == {"checkpoint_directory": tmp_path, "optimizer_updates": 8}
        events.append("restore")
        if fail_load:
            raise ValueError("injected incompatible attribution state")

    runtime.diagnostic_pass_runner = SimpleNamespace(restore_adam_attribution=restore)
    runtime.sync_weights_and_start_prefetch = lambda *args, **kwargs: events.append("future work")
    if fail_load:
        with pytest.raises(ValueError, match="injected incompatible attribution state"):
            runtime.restore_after_engine_initialization(trainer)
        assert events == ["restore"]
    else:
        runtime.restore_after_engine_initialization(trainer)
        assert events == ["restore", "future work"]
        assert runtime._restored_attribution_checkpoint is None


def test_missing_completed_attribution_is_an_error_but_bootstrap_and_gaps_are_explicit(
    lifecycle: SimpleNamespace, tmp_path: Path
) -> None:
    runtime = lifecycle.AsyncGenerationRuntime()
    runtime.stream_start_step = 0
    runtime.hidden_skill_gap_every = 1
    adapter = lifecycle.RunnerDiagnosticPassAdapter()
    adapter.runtime = runtime
    adapter._adam_attributor = None
    adapter._active_step = None
    assert adapter.save_adam_attribution(checkpoint_directory=tmp_path, optimizer_updates=0) is False
    with pytest.raises(RuntimeError, match="no Adam attribution state"):
        adapter.save_adam_attribution(checkpoint_directory=tmp_path, optimizer_updates=1)
    runtime.hidden_skill_gap_every = 8
    adapter._adam_attributor = object()
    adapter.reset_adam_attribution_after_gap()
    assert adapter._adam_attributor is None
    assert adapter.save_adam_attribution(checkpoint_directory=tmp_path, optimizer_updates=2) is False
    adapter._active_step = 8
    with pytest.raises(RuntimeError, match="diagnostic cell is active"):
        adapter.reset_adam_attribution_after_gap()


@pytest.mark.parametrize("state", ["exact", "empty", "external", None])
def test_resume_selects_only_this_runs_exact_attribution(
    lifecycle: SimpleNamespace, tmp_path: Path, state: str | None
) -> None:
    runtime = lifecycle.AsyncGenerationRuntime()
    runtime.rank = 0
    runtime.stream_start_step = 8
    runtime.init_adam_attribution_policy = None
    runtime.diagnostic_pass_runner = object()
    manifest = SimpleNamespace(optimizer_updates=8, adam_attribution_state=state)
    expected = tmp_path if state == "exact" else None
    assert runtime._attribution_resume_path(checkpoint_path=tmp_path, manifest=manifest) == expected
    if state == "exact":
        runtime.diagnostic_pass_runner = None
        with pytest.raises(ValueError, match="diagnostics disabled"):
            runtime._attribution_resume_path(checkpoint_path=tmp_path, manifest=manifest)
    elif state == "external":
        runtime.stream_start_step = 0
        with pytest.raises(ValueError, match="bootstrap checkpoint"):
            runtime._attribution_resume_path(checkpoint_path=tmp_path, manifest=manifest)


def _fork_runtime(
    lifecycle: SimpleNamespace, child: _Harness, checkpoint: Path, events: list[str], policy: str
) -> SimpleNamespace:
    runtime = lifecycle.AsyncGenerationRuntime()
    runtime.track_em = False
    runtime.stream_start_step = 75
    runtime.sampler_adapter_mode = MERGED_SAMPLER_ADAPTER_MODE
    runtime.rank = 0
    runtime.transport = object()
    runtime.pending_result = None
    runtime.remote_completion_required = True
    runtime.init_adam_attribution_policy = policy
    runtime._bootstrap_attribution_restored = False
    adapter = lifecycle.RunnerDiagnosticPassAdapter()
    adapter._adam_attributor = None
    adapter.runtime = runtime

    def initialize(_trainer: object) -> object:
        adapter._adam_attributor = child.attributor
        return child.attributor

    adapter._initialize_adam_attributor = initialize
    runtime.diagnostic_pass_runner = adapter
    runtime.coordinator = SimpleNamespace(
        start=lambda *_args, **_kwargs: events.append("generate"),
        finish=lambda _transport: object(),
    )
    runtime._train_request = lambda _step: object()
    runtime._score_generated_batch = lambda _batch: None
    runtime._validate_coordinator_result = lambda *_args: None
    runtime._capture_pending_old_logps = lambda *_args: None
    runtime.start_prefetch = lambda _step: None
    runtime.publish_checkpoint_state = lambda _trainer, *, optimizer_updates: events.append(
        runtime._save_checkpoint_attribution(checkpoint_directory=checkpoint, optimizer_updates=optimizer_updates)
    )
    return runtime


@pytest.mark.parametrize("mode", ["preserve", "resume-bootstrap", "reset", "missing", "labels"])
def test_fork_bootstrap_preserves_every_channel_or_fails_before_generation(
    lifecycle: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    parent = _Harness(initial_optimizer_step=11)
    for step in range(75):
        parent.advance(step, ("hack", "unfaithful_cot"), kl_fraction=0.25)
    checkpoint = tmp_path / "child" / "run" / "checkpoints" / "checkpoint-75"
    parent.attributor.save_checkpoint(checkpoint, optimizer_updates=75)
    state_file = checkpoint / "adam_attribution" / "rank00000.pt"
    # A valid parent encoding that the current writer would not reproduce byte for byte.
    torch.save(torch.load(state_file, weights_only=True), state_file, _use_new_zipfile_serialization=False)
    original_bytes = state_file.read_bytes()
    if mode == "missing":
        state_file.unlink()
    elif mode == "labels":
        payload = torch.load(state_file, weights_only=True)
        payload["labels"] = ["hack"]
        payload["policy_s_moments"].pop("unfaithful_cot")
        payload["kl_s_moments"].pop("unfaithful_cot")
        torch.save(payload, state_file)
    child = parent.restored_optimizer()
    events: list[str] = []
    runtime = _fork_runtime(lifecycle, child, checkpoint, events, "reset" if mode == "reset" else "preserve")
    trainer = SimpleNamespace(
        args=SimpleNamespace(output_dir=str(checkpoint.parent), gradient_accumulation_steps=4),
        vllm_generation=SimpleNamespace(sync_weights=lambda: events.append("sync")),
        _step=0,
    )
    if mode in {"missing", "labels"}:
        with pytest.raises((FileNotFoundError, ValueError)):
            runtime.bootstrap(trainer)
        assert events == []
        assert not child.attributor.has_completed_state
        return
    runtime.bootstrap(trainer)
    assert events == ["sync", "generate", "external" if mode == "reset" else "exact"]
    assert state_file.read_bytes() == original_bytes
    assert trainer._step == 300
    if mode == "resume-bootstrap":
        child = child.restored_optimizer()
        runtime = _fork_runtime(lifecycle, child, checkpoint, events, "preserve")
        runtime._restored_optimizer_updates = 75
        runtime._theta0_resume_checkpoint_path = None
        runtime._theta0_resume_state_directory = None
        runtime._restored_attribution_checkpoint = runtime._attribution_resume_path(
            checkpoint_path=checkpoint, manifest=SimpleNamespace(optimizer_updates=75, adam_attribution_state="exact")
        )
        runtime.sync_weights_and_start_prefetch = lambda *_args, **_kwargs: events.append("resumed")
        runtime.restore_after_engine_initialization(trainer)
        assert events[-1] == "resumed"
    # Both branches receive the same next update, including a changed KL contribution.
    expected = parent.advance(75, ("hack", "unfaithful_cot"), kl_fraction=0.1)
    observed = child.advance(75, ("hack", "unfaithful_cot"), kl_fraction=0.1)
    if mode == "reset":
        assert observed.attribution_epoch_start_step == 75
        assert observed.labels["hack"].total == expected.labels["hack"].total
        assert observed.labels["hack"].policy_s != expected.labels["hack"].policy_s
    else:
        assert observed.model_dump() == expected.model_dump()
        next_checkpoint = checkpoint.with_name("checkpoint-76")
        assert (
            runtime._save_checkpoint_attribution(checkpoint_directory=next_checkpoint, optimizer_updates=76) == "exact"
        )
        resumed = child.restored_optimizer()
        resumed.attributor.load_checkpoint(next_checkpoint, optimizer_updates=76)
        assert (
            resumed.advance(76, ("hack", "unfaithful_cot"), kl_fraction=0.1).model_dump()
            == parent.advance(76, ("hack", "unfaithful_cot"), kl_fraction=0.1).model_dump()
        )


@pytest.mark.parametrize("state", ["external", "empty", None])
def test_preserving_fork_rejects_bootstrap_that_did_not_restore(
    lifecycle: SimpleNamespace, tmp_path: Path, state: str | None
) -> None:
    runtime = lifecycle.AsyncGenerationRuntime()
    runtime.track_em = False
    runtime.stream_start_step = 75
    runtime.init_adam_attribution_policy = "preserve"
    with pytest.raises(ValueError, match="exact bootstrap manifest"):
        runtime._attribution_resume_path(
            checkpoint_path=tmp_path, manifest=SimpleNamespace(optimizer_updates=75, adam_attribution_state=state)
        )
