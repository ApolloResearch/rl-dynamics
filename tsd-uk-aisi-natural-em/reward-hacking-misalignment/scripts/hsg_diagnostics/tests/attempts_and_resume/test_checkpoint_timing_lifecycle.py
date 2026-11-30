"""Check production timing boundaries on CPU; the DeepSpeed/TRL operations themselves are stand-ins."""

import __future__

import ast
import os
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
import structlog
import torch
from hsg_diagnostics.storage_and_upload import async_state
from hsg_diagnostics.storage_and_upload.checkpoint_metrics import (
    METRICS_DIRECTORY_ENV,
    CheckpointPhaseEvent,
    measure_checkpoint_phase,
)


class _BaseTrainer:
    def __init__(self, output_directory: Path, on_save: Callable[[], None]) -> None:
        self.output_directory = output_directory
        self.on_parent_save = on_save
        self.state = SimpleNamespace(global_step=2)
        self.async_runtime = SimpleNamespace(rank=0)
        self.output_queries: list[object] = []
        self.saved_arguments: list[tuple[torch.nn.Module, object]] = []

    def _get_output_dir(self, trial: object) -> str:
        self.output_queries.append(trial)
        return str(self.output_directory)

    def _save_checkpoint(self, model: torch.nn.Module, trial: object) -> None:
        self.saved_arguments.append((model, trial))
        self.on_parent_save()


@pytest.fixture
def timing_methods() -> SimpleNamespace:
    source = Path(__file__).parents[3] / "run_codecontests_grpo_safe_repro.py"
    tree = ast.parse(source.read_text())
    methods = {
        "S3ArtifactSyncCallback": {"on_save"},
        "AsyncGenerationRuntime": {"restore_from_checkpoint", "_attribution_resume_path"},
        "InstrumentedDegenerateGroupSkippingGRPOTrainer": {"_save_checkpoint"},
    }
    body: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in methods:
            node.bases = (
                [ast.Name(id="_BaseTrainer", ctx=ast.Load())]
                if node.name == "InstrumentedDegenerateGroupSkippingGRPOTrainer"
                else []
            )
            node.body = [
                method
                for method in node.body
                if isinstance(method, ast.FunctionDef) and method.name in methods[node.name]
            ]
            body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "_require_output_dir":
            body.append(node)
    namespace = {
        **vars(async_state),
        "Path": Path,
        "os": os,
        "METRICS_DIRECTORY_ENV": METRICS_DIRECTORY_ENV,
        "measure_checkpoint_phase": measure_checkpoint_phase,
        "_BaseTrainer": _BaseTrainer,
        "logger": structlog.get_logger(__name__),
    }

    def collective_error(_transport: object, **kwargs: object) -> None:
        error = kwargs["local_error"]
        if isinstance(error, BaseException):
            raise error

    namespace["broadcast_collective_local_error"] = collective_error
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
            str(source),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        namespace,
    )
    return SimpleNamespace(**namespace, globals=namespace)


def _events(directory: Path) -> list[CheckpointPhaseEvent]:
    return [
        CheckpointPhaseEvent.model_validate_json(line)
        for path in sorted(directory.glob("*.jsonl"))
        for line in path.read_text().splitlines()
    ]


@pytest.mark.parametrize("enabled", [False, True])
def test_trainer_checkpoint_timer_wraps_the_unchanged_parent_call(
    timing_methods: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    metrics = tmp_path / "metrics"
    monkeypatch.delenv(METRICS_DIRECTORY_ENV, raising=False)
    if enabled:
        monkeypatch.setenv(METRICS_DIRECTORY_ENV, str(metrics))

    def parent_save() -> None:
        assert [event.event for event in _events(metrics)] == (["started"] if enabled else [])

    trainer = timing_methods.InstrumentedDegenerateGroupSkippingGRPOTrainer(tmp_path / "run/checkpoints", parent_save)
    model = torch.nn.Linear(1, 1)
    trial = {"name": "same-trial-object"}
    trainer._save_checkpoint(model, trial)
    assert trainer.saved_arguments == [(model, trial)]
    assert trainer.saved_arguments[0][1] is trial
    assert trainer.output_queries == ([trial] if enabled else [])
    events = _events(metrics)
    assert [event.event for event in events] == (["started", "finished"] if enabled else [])
    if enabled:
        assert {event.phase for event in events} == {"trainer_checkpoint_save"}
        assert {event.optimizer_updates for event in events} == {2}
        assert events[-1].succeeded is True
    else:
        assert not metrics.exists()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("fail_upload", [False, True])
def test_s3_timer_encloses_blocking_sync_and_preserves_failures(
    timing_methods: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    fail_upload: bool,
) -> None:
    metrics = tmp_path / "metrics"
    monkeypatch.delenv(METRICS_DIRECTORY_ENV, raising=False)
    if enabled:
        monkeypatch.setenv(METRICS_DIRECTORY_ENV, str(metrics))
    callback = timing_methods.S3ArtifactSyncCallback()
    callback.runtime = SimpleNamespace(rank=0)
    state = SimpleNamespace(global_step=2)
    control = object()
    calls: list[str] = []

    def sync(actual_state: object, actual_control: object, *, phase: str) -> None:
        assert actual_state is state and actual_control is control
        assert [event.event for event in _events(metrics)] == (["started"] if enabled else [])
        calls.append(phase)
        if fail_upload:
            raise OSError("injected upload failure")

    callback._sync_for_callback = sync
    # An unconfigured probe preserves the original callback, including not consulting args.
    args = SimpleNamespace(output_dir=str(tmp_path / "run/checkpoints")) if enabled else None
    if fail_upload:
        with pytest.raises(OSError, match="injected upload failure"):
            callback.on_save(args, state, control)
    else:
        callback.on_save(args, state, control)
    assert calls == ["save"]
    events = _events(metrics)
    assert [event.event for event in events] == (["started", "finished"] if enabled else [])
    if enabled:
        assert {event.phase for event in events} == {"checkpoint_s3_publication"}
        assert events[-1].succeeded is (not fail_upload)
        assert events[-1].error_type == ("OSError" if fail_upload else None)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("invalid_manifest", [False, True])
def test_restore_integrity_timer_ends_before_pending_state_restore(
    timing_methods: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    invalid_manifest: bool,
) -> None:
    metrics = tmp_path / "metrics"
    monkeypatch.delenv(METRICS_DIRECTORY_ENV, raising=False)
    if enabled:
        monkeypatch.setenv(METRICS_DIRECTORY_ENV, str(metrics))
    checkpoint = tmp_path / "run/checkpoints/checkpoint-2"
    state_directory = tmp_path / "run/async_state/checkpoint-2"
    state_directory.mkdir(parents=True)
    (state_directory / "complete.flag").touch()
    runtime = timing_methods.AsyncGenerationRuntime()
    runtime.transport = object()
    runtime.rank = 0
    runtime.world_size = 4
    runtime.stream_start_step = 0
    calls: list[str] = []

    def manifest(path: Path, **kwargs: object) -> SimpleNamespace:
        assert path == state_directory / "manifest.json"
        assert kwargs == {
            "sidecar_paths": [state_directory / f"rank_{rank:02d}.json" for rank in range(4)],
            "checkpoint_root": checkpoint.parent,
            "checksum_rank": 0,
        }
        assert [event.event for event in _events(metrics)] == (["started"] if enabled else [])
        calls.append("integrity")
        if invalid_manifest:
            raise ValueError("injected checksum mismatch")
        return SimpleNamespace(adam_attribution_state="empty", optimizer_updates=2)

    def pending_state(path: Path, **kwargs: object) -> None:
        assert path == state_directory / "rank_00.json"
        assert kwargs == {"rng_state_path": checkpoint / "rng_state_0.pth"}
        assert [event.event for event in _events(metrics)] == (["started", "finished"] if enabled else [])
        calls.append("pending_state")
        raise RuntimeError("stop after tested integrity boundary")

    monkeypatch.setitem(timing_methods.globals, "load_async_state_manifest", manifest)
    monkeypatch.setitem(timing_methods.globals, "load_pending_state", pending_state)
    expected = ValueError if invalid_manifest else RuntimeError
    with pytest.raises(expected, match="injected checksum mismatch|stop after tested integrity boundary"):
        runtime.restore_from_checkpoint(object(), checkpoint)
    assert calls == (["integrity"] if invalid_manifest else ["integrity", "pending_state"])
    events = _events(metrics)
    assert [event.event for event in events] == (["started", "finished"] if enabled else [])
    if enabled:
        assert {event.phase for event in events} == {"checkpoint_restore_integrity"}
        assert events[-1].succeeded is (not invalid_manifest)
        assert events[-1].error_type == ("ValueError" if invalid_manifest else None)
