import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import timedelta
from multiprocessing.context import BaseContext
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Event as ProcessEvent
from pathlib import Path
from types import SimpleNamespace

import pytest
import run_codecontests_grpo_safe_repro as runner_module
import torch
import torch.multiprocessing as mp
from hsg_diagnostics.constants import GRADIENT_KIND_SCORE_FUNCTION
from hsg_diagnostics.gradient_collection.coordinator import TorchCollectiveTransport
from hsg_diagnostics.storage_and_upload import s3_upload as s3_upload_module
from hsg_diagnostics.storage_and_upload.s3_upload import (
    AwsRetryPolicy,
    PendingUpload,
    StreamingUploader,
    UploadCancelledError,
    UploadedObject,
)

_PROCESS_TIMEOUT_SECONDS = 45.0
_EVENT_TIMEOUT_SECONDS = 30.0
_BLOCKING_AWS_STUB = r"""#!/usr/bin/env python3
import base64
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path


def argument(name: str) -> str:
    index = sys.argv.index(name)
    return sys.argv[index + 1]


state_dir = Path(os.environ["BLOCKING_AWS_STATE_DIR"])
state_dir.mkdir(parents=True, exist_ok=True)
mode = os.environ.get("BLOCKING_AWS_MODE")
operation = sys.argv[2]
with (state_dir / "operations").open("a") as handle:
    handle.write(f"{operation}\n")
if mode == "retry_backoff":
    count_path = state_dir / "attempt_count"
    count = int(count_path.read_text()) + 1 if count_path.exists() else 1
    count_path.write_text(str(count))
    print("injected retryable failure", file=sys.stderr)
    raise SystemExit(70)
if mode == "success":
    metadata_path = state_dir / "success_metadata.json"
    if operation == "put-object":
        content = Path(argument("--body")).read_bytes()
        metadata_path.write_text(json.dumps({
            "size": len(content),
            "checksum": base64.b64encode(hashlib.sha256(content).digest()).decode("ascii"),
        }))
        print(json.dumps({"ETag": "stub-etag"}))
    elif operation == "head-object":
        metadata = json.loads(metadata_path.read_text())
        print(json.dumps({
            "ContentLength": metadata["size"],
            "ChecksumSHA256": metadata["checksum"],
            "ChecksumType": "FULL_OBJECT",
        }))
    else:
        raise RuntimeError(f"Unexpected operation: {operation}")
    raise SystemExit(0)

body_name = Path(argument("--body")).name
if body_name == "gradient_000003.pt":
    deadline = time.monotonic() + 20
    while not (state_dir / "blocked_started").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("blocked sibling AWS process never started")
        time.sleep(0.01)
    print("injected commit-time put failure", file=sys.stderr)
    raise SystemExit(86)

signal.signal(signal.SIGTERM, signal.SIG_IGN)
(state_dir / "blocked_pid").write_text(str(os.getpid()))
(state_dir / "blocked_started").write_text("started\n")
while True:
    time.sleep(60)
"""


def _write_rank_shard(root: Path, rank: int, sequence_index: int) -> Path:
    path = root / f"rank_{rank:02d}" / GRADIENT_KIND_SCORE_FUNCTION / "train" / f"gradient_{sequence_index:06d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"rank={rank},sequence={sequence_index}\n".encode())
    return path


def _install_blocking_aws_stub(root: Path) -> tuple[Path, Path]:
    bin_directory = root / "blocking_aws_bin"
    bin_directory.mkdir()
    aws_path = bin_directory / "aws"
    aws_path.write_text(_BLOCKING_AWS_STUB, encoding="utf-8")
    aws_path.chmod(0o755)
    state_directory = root / "blocking_aws_state"
    state_directory.mkdir()
    return bin_directory, state_directory


def _adapter_and_archive(
    rank: int,
    uploader: StreamingUploader,
) -> tuple[runner_module.RunnerDiagnosticPassAdapter, runner_module.StreamingStepArchive]:
    runtime = SimpleNamespace(
        rank=rank,
        world_size=2,
        transport=TorchCollectiveTransport(rank=rank, world_size=2),
    )
    adapter = object.__new__(runner_module.RunnerDiagnosticPassAdapter)
    adapter.runtime = runtime
    archive = object.__new__(runner_module.StreamingStepArchive)
    archive.step = 0
    archive.sketch_writer = None
    archive._scratch = None
    archive._active_mmap_capture = None
    archive.uploader = uploader
    archive._upload_progress_synchronizer = adapter._synchronize_gradient_upload_progress
    return adapter, archive


def _streaming_archive(rank: int, uploader: StreamingUploader) -> runner_module.StreamingStepArchive:
    _adapter, archive = _adapter_and_archive(rank, uploader)
    return archive


def _write_result(output_directory: str, rank: int, message: str) -> None:
    (Path(output_directory) / f"rank_{rank}.txt").write_text(message + "\n", encoding="utf-8")


def _boundary_worker(
    rank: int,
    init_file: str,
    worker_root: str,
    output_directory: str,
    rank_ready: list[ProcessEvent],
    start_boundary: ProcessEvent,
    failure_completed: ProcessEvent,
    blocked_started: ProcessEvent,
    blocked_finished: ProcessEvent,
    boundary_observed: list[ProcessEvent],
    release_blocked: ProcessEvent,
) -> None:
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    uploader = StreamingUploader(
        "s3://bucket/run/gradients/step_000000/attempt_protocol",
        workers=2,
        delete_local_after_verify=False,
        rank=rank,
    )
    blocked_future = None
    try:
        if rank == 1:
            failing_shard = _write_rank_shard(Path(worker_root), rank, 0)
            blocked_shard = _write_rank_shard(Path(worker_root), rank, 1)

            def upload_one(pending: PendingUpload) -> UploadedObject:
                if pending.relative_path.endswith("gradient_000000.pt"):
                    raise OSError("injected completed rank-one upload failure")
                blocked_started.set()
                if not release_blocked.wait(timeout=60):
                    raise TimeoutError("parent did not release the blocked upload future")
                blocked_finished.set()
                return UploadedObject(
                    local_relative_path=pending.relative_path,
                    s3_key=pending.relative_path,
                    size_bytes=pending.size_bytes,
                )

            uploader._upload_one = upload_one
            uploader.enqueue(
                failing_shard,
                "rank_01/score_function/train/gradient_000000.pt",
            )
            failing_future = uploader._futures[-1]
            uploader.enqueue(
                blocked_shard,
                "rank_01/score_function/train/gradient_000001.pt",
            )
            blocked_future = uploader._futures[-1]
            failure = failing_future.exception(timeout=20)
            if not isinstance(failure, OSError):
                raise AssertionError(f"Expected the first upload future to fail with OSError, got {failure!r}")
            failure_completed.set()

        rank_ready[rank].set()
        if not start_boundary.wait(timeout=30):
            raise TimeoutError("parent did not start the collective upload boundary")

        archive = _streaming_archive(rank, uploader)
        try:
            archive.complete_micro_batch(
                population="train",
                gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
                micro_batch_index=0,
                micro_batch_count=1,
                is_padding=rank == 0,
                local_error=None,
            )
        except BaseException as error:
            message = f"{type(error).__name__}: {error}"
        else:
            message = "no error"
        _write_result(output_directory, rank, message)
        boundary_observed[rank].set()

        if not release_blocked.wait(timeout=30):
            raise TimeoutError("parent did not release the blocked upload after the collective boundary")
        if blocked_future is not None:
            blocked_future.result(timeout=10)
    finally:
        release_blocked.set()
        uploader.cancel()
        torch.distributed.destroy_process_group()


def _terminal_drain_worker(
    rank: int,
    init_file: str,
    worker_root: str,
    output_directory: str,
    rank_ready: list[ProcessEvent],
    start_drain: ProcessEvent,
    blocked_started: ProcessEvent,
    blocked_finished: ProcessEvent,
    first_poll_observed: list[ProcessEvent],
    second_poll_observed: list[ProcessEvent],
    drain_completed: list[ProcessEvent],
    release_blocked: ProcessEvent,
) -> None:
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    uploader = StreamingUploader(
        "s3://bucket/run/gradients/step_000000/attempt_terminal",
        workers=1,
        delete_local_after_verify=False,
        rank=rank,
    )
    try:
        if rank == 1:
            shard = _write_rank_shard(Path(worker_root), rank, 2)

            def upload_one(pending: PendingUpload) -> UploadedObject:
                blocked_started.set()
                if not release_blocked.wait(timeout=60):
                    raise TimeoutError("parent did not release the terminal upload future")
                blocked_finished.set()
                return UploadedObject(
                    local_relative_path=pending.relative_path,
                    s3_key=pending.relative_path,
                    size_bytes=pending.size_bytes,
                )

            uploader._upload_one = upload_one
            uploader.enqueue(
                shard,
                "rank_01/score_function/train/gradient_000002.pt",
            )

        archive = _streaming_archive(rank, uploader)
        production_synchronizer = archive._upload_progress_synchronizer

        def observe_first_poll(phase: str, local_error: BaseException | None, local_pressure: bool) -> bool:
            if phase == "gradient_upload_drain_step_000000_poll_000000":
                first_poll_observed[rank].set()
            elif phase == "gradient_upload_drain_step_000000_poll_000001":
                second_poll_observed[rank].set()
            return production_synchronizer(phase, local_error, local_pressure)

        archive._upload_progress_synchronizer = observe_first_poll
        rank_ready[rank].set()
        if not start_drain.wait(timeout=30):
            raise TimeoutError("parent did not start the collective terminal drain")

        try:
            uploaded = archive.drain_uploads_collectively(local_error=None)
        except BaseException as error:
            message = f"{type(error).__name__}: {error}"
        else:
            message = f"uploaded={len(uploaded)}"
        _write_result(output_directory, rank, message)
        drain_completed[rank].set()
    finally:
        release_blocked.set()
        uploader.cancel()
        torch.distributed.destroy_process_group()


def _commit_drain_failure_worker(
    rank: int,
    init_file: str,
    worker_root: str,
    output_directory: str,
    aws_bin_directory: str,
    aws_state_directory: str,
    rank_ready: list[ProcessEvent],
    start_commit: ProcessEvent,
    failure_completed: ProcessEvent,
) -> None:
    os.environ["PATH"] = f"{aws_bin_directory}:{os.environ['PATH']}"
    os.environ["BLOCKING_AWS_STATE_DIR"] = aws_state_directory
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    uploader = StreamingUploader(
        "s3://bucket/run/gradients/step_000000/attempt_commit_failure",
        workers=2,
        delete_local_after_verify=False,
        rank=rank,
        retry_policy=AwsRetryPolicy(
            upload_max_attempts=1,
            head_max_attempts=1,
            retry_base_seconds=0.0,
            retry_max_seconds=0.0,
            command_timeout_seconds=60,
        ),
    )
    try:
        if rank == 1:
            failing_shard = _write_rank_shard(Path(worker_root), rank, 3)
            blocked_shard = _write_rank_shard(Path(worker_root), rank, 4)
            uploader.enqueue(
                failing_shard,
                "rank_01/score_function/train/gradient_000003.pt",
            )
            failing_future = uploader._futures[-1]
            uploader.enqueue(
                blocked_shard,
                "rank_01/score_function/train/gradient_000004.pt",
            )
            failure = failing_future.exception(timeout=20)
            if not isinstance(failure, subprocess.CalledProcessError):
                raise AssertionError(f"Expected commit-time CalledProcessError, got {failure!r}")
            failure_completed.set()

        adapter, archive = _adapter_and_archive(rank, uploader)
        adapter._active_step = 0
        adapter._active_inputs = SimpleNamespace()
        adapter._active_result = SimpleNamespace()
        adapter._active_archive = archive
        adapter._active_artifact_rows = SimpleNamespace()
        adapter._active_uploader = uploader
        adapter._active_realized_update_projection = {}
        adapter._active_adam_attribution = SimpleNamespace()
        adapter._active_pre_clip_global_grad_norm = 1.0
        adapter._active_counts = (0, 0, 0)
        adapter._active_phase_timings = {}
        adapter._active_coefficients = SimpleNamespace()
        adapter._active_num_items_in_batch = 1.0
        rank_ready[rank].set()
        if not start_commit.wait(timeout=30):
            raise TimeoutError("parent did not start commit-time collective drain")

        try:
            adapter.commit_checkpoint(trainer=SimpleNamespace(), optimizer_updates=1)
        except BaseException as error:
            message = f"{type(error).__name__}: {error}"
        else:
            message = "no error"
        payload = {
            "error": message,
            "uploader_closed": uploader._is_closed,
        }
        (Path(output_directory) / f"rank_{rank}.json").write_text(
            json.dumps(payload, sort_keys=True),
            encoding="utf-8",
        )
    finally:
        # If commit_checkpoint left the uploader open, cancel it: otherwise the worker hangs at exit on its blocked
        # upload and the test reports a hang instead of the payload's error. Not cancelled when already closed, so
        # the parent's blocked-pid check still tests the code's own cancellation.
        if not uploader._is_closed:
            uploader.cancel()
        torch.distributed.destroy_process_group()


def _base_training_step_failure_worker(
    rank: int,
    init_file: str,
    worker_root: str,
    output_directory: str,
    aws_bin_directory: str,
    aws_state_directory: str,
    rank_ready: list[ProcessEvent],
    start_training_step: ProcessEvent,
    after_update_entered: list[ProcessEvent],
) -> None:
    rank_aws_state = Path(aws_state_directory) / f"rank_{rank}"
    rank_aws_state.mkdir()
    os.environ["PATH"] = f"{aws_bin_directory}:{os.environ['PATH']}"
    os.environ["BLOCKING_AWS_STATE_DIR"] = rank_aws_state.as_posix()
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    uploader = StreamingUploader(
        "s3://bucket/run/gradients/step_000000/attempt_base_training_failure",
        workers=1,
        delete_local_after_verify=False,
        rank=rank,
        retry_policy=AwsRetryPolicy(
            upload_max_attempts=1,
            head_max_attempts=1,
            retry_base_seconds=0.0,
            retry_max_seconds=0.0,
            command_timeout_seconds=60,
        ),
    )
    shard = _write_rank_shard(Path(worker_root), rank, 8 + rank)
    uploader.enqueue(
        shard,
        f"rank_{rank:02d}/score_function/train/gradient_{8 + rank:06d}.pt",
    )
    blocked_started_path = rank_aws_state / "blocked_started"
    deadline = time.monotonic() + 20
    while not blocked_started_path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"rank {rank} uploader did not start its blocking AWS operation")
        time.sleep(0.01)

    adapter, archive = _adapter_and_archive(rank, uploader)
    adapter._active_archive = archive
    adapter._active_uploader = uploader

    def before_update(trainer: object, diagnostic_step: int) -> None:
        del trainer, diagnostic_step

    def after_update(diagnostic_step: int) -> None:
        del diagnostic_step
        after_update_entered[rank].set()
        torch.distributed.barrier()

    runtime = SimpleNamespace(
        rank=rank,
        transport=adapter.runtime.transport,
        diagnostic_pass_runner=adapter,
        before_update=before_update,
        after_update=after_update,
    )
    trainer = object.__new__(runner_module.InstrumentedDegenerateGroupSkippingGRPOTrainer)
    trainer.accelerator = SimpleNamespace(sync_gradients=True)
    trainer.state = SimpleNamespace(global_step=0)
    trainer.async_runtime = runtime

    def rank_local_base_training_step(
        trainer_instance: object,
        model: torch.nn.Module,
        inputs: dict[str, object],
        num_items_in_batch: torch.Tensor | int | None,
    ) -> torch.Tensor:
        del trainer_instance, model, inputs, num_items_in_batch
        if rank == 1:
            raise RuntimeError("injected rank-one base training-step failure")
        return torch.tensor(5.0)

    runner_module.DegenerateGroupSkippingGRPOTrainer.training_step = rank_local_base_training_step
    rank_ready[rank].set()
    if not start_training_step.wait(timeout=30):
        raise TimeoutError("parent did not start the base training-step failure boundary")

    try:
        trainer.training_step(torch.nn.Linear(1, 1), {}, None)
    except BaseException as error:
        try:
            adapter.cancel_active_uploads()
        except BaseException as cancel_error:
            error.add_note(f"Gradient uploader cancellation also failed: {cancel_error}")
        payload = {
            "error": f"{type(error).__name__}: {error}",
            "uploader_closed": uploader._is_closed,
            "after_update_entered": after_update_entered[rank].is_set(),
            "blocked_pid": int((rank_aws_state / "blocked_pid").read_text(encoding="utf-8")),
        }
        (Path(output_directory) / f"rank_{rank}.json").write_text(
            json.dumps(payload, sort_keys=True),
            encoding="utf-8",
        )
    torch.distributed.destroy_process_group()


def _start_workers(
    target: Callable[..., None],
    args: tuple[object, ...],
) -> list[BaseProcess]:
    context = mp.get_context("spawn")
    processes = [context.Process(target=target, args=(rank, *args)) for rank in range(2)]
    for process in processes:
        process.start()
    return processes


def _wait_for_events(events: list[ProcessEvent], *, description: str) -> None:
    deadline = time.monotonic() + _EVENT_TIMEOUT_SECONDS
    for rank, event in enumerate(events):
        remaining = deadline - time.monotonic()
        assert remaining > 0 and event.wait(timeout=remaining), f"timed out waiting for {description} on rank {rank}"


def _join_or_terminate(processes: list[BaseProcess]) -> list[int | None]:
    deadline = time.monotonic() + _PROCESS_TIMEOUT_SECONDS
    for process in processes:
        process.join(timeout=max(0.0, deadline - time.monotonic()))
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        if process.is_alive():
            process.join(timeout=5)
    for process in processes:
        if process.is_alive():
            process.kill()
    for process in processes:
        if process.is_alive():
            process.join(timeout=5)
    return [process.exitcode for process in processes]


def _join_before_deadline(processes: list[BaseProcess], *, timeout_seconds: float) -> tuple[bool, list[int | None]]:
    deadline = time.monotonic() + timeout_seconds
    for process in processes:
        process.join(timeout=max(0.0, deadline - time.monotonic()))
    exited_before_deadline = all(not process.is_alive() for process in processes)
    if not exited_before_deadline:
        _join_or_terminate(processes)
    return exited_before_deadline, [process.exitcode for process in processes]


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _pid_is_running(pid: int) -> bool:
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.is_file():
        return False
    try:
        fields = stat_path.read_text(encoding="utf-8").split()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return len(fields) >= 3 and fields[2] != "Z"


def _process_events() -> tuple[BaseContext, list[ProcessEvent]]:
    context = mp.get_context("spawn")
    return context, [context.Event(), context.Event()]


@pytest.mark.two_rank
def test_completed_upload_failure_crosses_collective_boundary_before_blocked_sibling_release(tmp_path: Path) -> None:
    context, rank_ready = _process_events()
    start_boundary = context.Event()
    failure_completed = context.Event()
    blocked_started = context.Event()
    blocked_finished = context.Event()
    boundary_observed = [context.Event(), context.Event()]
    release_blocked = context.Event()
    output_directory = tmp_path / "boundary_outputs"
    output_directory.mkdir()
    processes = _start_workers(
        _boundary_worker,
        (
            (tmp_path / "boundary_gloo_init").as_posix(),
            (tmp_path / "boundary_shards").as_posix(),
            output_directory.as_posix(),
            rank_ready,
            start_boundary,
            failure_completed,
            blocked_started,
            blocked_finished,
            boundary_observed,
            release_blocked,
        ),
    )
    try:
        _wait_for_events(rank_ready, description="worker readiness")
        assert failure_completed.wait(timeout=_EVENT_TIMEOUT_SECONDS)
        assert blocked_started.wait(timeout=_EVENT_TIMEOUT_SECONDS)
        start_boundary.set()
        _wait_for_events(boundary_observed, description="collective boundary failure")
        assert not release_blocked.is_set()
        assert not blocked_finished.is_set()
        messages = [(output_directory / f"rank_{rank}.txt").read_text(encoding="utf-8") for rank in range(2)]
        assert messages[0] == messages[1]
        assert "CollectivePhaseError" in messages[0]
        assert "gradient_upload_boundary_step_000000_train_score_function_000000_of_000001_poll_000000" in messages[0]
        assert "rank_1:OSError: injected completed rank-one upload failure" in messages[0]
    finally:
        release_blocked.set()
        exitcodes = _join_or_terminate(processes)
    assert exitcodes == [0, 0]


@pytest.mark.two_rank
def test_collective_terminal_drain_waits_for_uneven_real_upload_futures(tmp_path: Path) -> None:
    context, rank_ready = _process_events()
    start_drain = context.Event()
    blocked_started = context.Event()
    blocked_finished = context.Event()
    first_poll_observed = [context.Event(), context.Event()]
    second_poll_observed = [context.Event(), context.Event()]
    drain_completed = [context.Event(), context.Event()]
    release_blocked = context.Event()
    output_directory = tmp_path / "terminal_outputs"
    output_directory.mkdir()
    processes = _start_workers(
        _terminal_drain_worker,
        (
            (tmp_path / "terminal_gloo_init").as_posix(),
            (tmp_path / "terminal_shards").as_posix(),
            output_directory.as_posix(),
            rank_ready,
            start_drain,
            blocked_started,
            blocked_finished,
            first_poll_observed,
            second_poll_observed,
            drain_completed,
            release_blocked,
        ),
    )
    try:
        _wait_for_events(rank_ready, description="terminal worker readiness")
        assert blocked_started.wait(timeout=_EVENT_TIMEOUT_SECONDS)
        start_drain.set()
        _wait_for_events(first_poll_observed, description="first terminal drain poll")
        _wait_for_events(second_poll_observed, description="second terminal drain poll")
        assert not blocked_finished.is_set()
        assert not any(event.is_set() for event in drain_completed)
        assert not list(output_directory.glob("rank_*.txt"))
        release_blocked.set()
        _wait_for_events(drain_completed, description="collective terminal drain completion")
    finally:
        release_blocked.set()
        exitcodes = _join_or_terminate(processes)
    assert exitcodes == [0, 0]
    messages = [(output_directory / f"rank_{rank}.txt").read_text(encoding="utf-8") for rank in range(2)]
    assert messages == ["uploaded=0\n", "uploaded=1\n"]


def test_cancel_interrupts_retry_backoff_without_starting_another_conditional_put(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aws_bin_directory, aws_state_directory = _install_blocking_aws_stub(tmp_path)
    monkeypatch.setenv("PATH", f"{aws_bin_directory}:{os.environ['PATH']}")
    monkeypatch.setenv("BLOCKING_AWS_STATE_DIR", aws_state_directory.as_posix())
    monkeypatch.setenv("BLOCKING_AWS_MODE", "retry_backoff")
    shard = _write_rank_shard(tmp_path / "retry_shards", rank=0, sequence_index=5)
    uploader = StreamingUploader(
        "s3://bucket/run/gradients/step_000000/attempt_retry_cancel",
        workers=1,
        delete_local_after_verify=True,
        rank=0,
        retry_policy=AwsRetryPolicy(
            upload_max_attempts=3,
            head_max_attempts=1,
            retry_base_seconds=30.0,
            retry_max_seconds=30.0,
            command_timeout_seconds=60,
        ),
    )
    retry_backoff_started = threading.Event()
    cancellation_wait = uploader._cancellation.wait

    def observe_retry_backoff(timeout: float) -> bool:
        if timeout == 30.0:
            retry_backoff_started.set()
        return cancellation_wait(timeout)

    uploader._cancellation.wait = observe_retry_backoff
    uploader.enqueue(
        shard,
        "rank_00/score_function/train/gradient_000005.pt",
    )
    future = uploader._futures[-1]
    attempt_count_path = aws_state_directory / "attempt_count"
    deadline = time.monotonic() + 10
    while not attempt_count_path.exists():
        assert time.monotonic() < deadline, "fake AWS retry attempt did not start"
        time.sleep(0.01)
    assert retry_backoff_started.wait(timeout=5)

    cancel_started = time.monotonic()
    uploader.cancel()
    uploader.cancel()
    with pytest.raises(UploadCancelledError, match="retry backoff"):
        future.result(timeout=5)
    assert time.monotonic() - cancel_started < 2.0
    assert attempt_count_path.read_text(encoding="utf-8") == "2"
    assert (aws_state_directory / "operations").read_text(encoding="utf-8").splitlines() == [
        "put-object",
        "head-object",
    ]
    assert shard.is_file()


def test_cancel_after_remote_verification_preserves_local_shard_before_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aws_bin_directory, aws_state_directory = _install_blocking_aws_stub(tmp_path)
    monkeypatch.setenv("PATH", f"{aws_bin_directory}:{os.environ['PATH']}")
    monkeypatch.setenv("BLOCKING_AWS_STATE_DIR", aws_state_directory.as_posix())
    monkeypatch.setenv("BLOCKING_AWS_MODE", "success")
    shard = _write_rank_shard(tmp_path / "predelete_shards", rank=0, sequence_index=7)
    uploader = StreamingUploader(
        "s3://bucket/run/gradients/step_000000/attempt_predelete_cancel",
        workers=1,
        delete_local_after_verify=True,
        rank=0,
        retry_policy=AwsRetryPolicy(
            upload_max_attempts=1,
            head_max_attempts=1,
            retry_base_seconds=0.0,
            retry_max_seconds=0.0,
            command_timeout_seconds=60,
        ),
    )
    commit_started = threading.Event()
    allow_commit = threading.Event()
    cancellation_commit = uploader._cancellation.commit

    def paused_commit(action: Callable[[], None] | None = None) -> None:
        commit_started.set()
        if not allow_commit.wait(timeout=10):
            raise TimeoutError("test did not release pre-delete cancellation point")
        cancellation_commit(action)

    uploader._cancellation.commit = paused_commit
    uploader.enqueue(
        shard,
        "rank_00/score_function/train/gradient_000007.pt",
    )
    future = uploader._futures[-1]
    assert commit_started.wait(timeout=10)
    uploader.cancel()
    allow_commit.set()
    with pytest.raises(UploadCancelledError, match="before local commit"):
        future.result(timeout=5)
    assert shard.is_file()


def test_cancel_between_aws_spawn_and_registration_still_terminates_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aws_bin_directory, aws_state_directory = _install_blocking_aws_stub(tmp_path)
    monkeypatch.setenv("PATH", f"{aws_bin_directory}:{os.environ['PATH']}")
    monkeypatch.setenv("BLOCKING_AWS_STATE_DIR", aws_state_directory.as_posix())
    shard = _write_rank_shard(tmp_path / "spawn_race_shards", rank=0, sequence_index=6)
    subprocess_spawned = threading.Event()
    return_spawned_process = threading.Event()
    original_popen = s3_upload_module.subprocess.Popen

    def paused_popen(*args: object, **kwargs: object) -> subprocess.Popen[str]:
        process = original_popen(*args, **kwargs)
        subprocess_spawned.set()
        if not return_spawned_process.wait(timeout=10):
            process.kill()
            raise TimeoutError("test did not release Popen registration race")
        return process

    monkeypatch.setattr(s3_upload_module.subprocess, "Popen", paused_popen)
    uploader = StreamingUploader(
        "s3://bucket/run/gradients/step_000000/attempt_spawn_cancel",
        workers=1,
        delete_local_after_verify=True,
        rank=0,
        retry_policy=AwsRetryPolicy(
            upload_max_attempts=1,
            head_max_attempts=1,
            retry_base_seconds=0.0,
            retry_max_seconds=0.0,
            command_timeout_seconds=60,
        ),
    )
    uploader.enqueue(
        shard,
        "rank_00/score_function/train/gradient_000006.pt",
    )
    future = uploader._futures[-1]
    assert subprocess_spawned.wait(timeout=10)
    uploader.cancel()
    return_spawned_process.set()
    with pytest.raises(UploadCancelledError, match="cancelled active AWS CLI command"):
        future.result(timeout=8)
    assert shard.is_file()


def test_aws_command_drains_output_larger_than_pipe_capacity() -> None:
    output_size = 1024 * 1024
    result = s3_upload_module._run_aws_cli(
        aws_environment=None,
        command=[sys.executable, "-c", f"import sys; sys.stdout.write('x' * {output_size})"],
        timeout_seconds=5,
        cancellation=s3_upload_module._UploadCancellation(),
    )
    assert result.returncode == 0
    assert len(result.stdout) == output_size
    assert result.stderr == ""


def test_aws_timeout_kills_descendant_holding_parent_pipes_open() -> None:
    command = [
        sys.executable,
        "-c",
        (
            "import subprocess, sys; "
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            "print(child.pid, flush=True)"
        ),
    ]
    started = time.monotonic()
    result = s3_upload_module._run_aws_cli(
        aws_environment=None,
        command=command,
        timeout_seconds=1,
        cancellation=s3_upload_module._UploadCancellation(),
    )
    elapsed = time.monotonic() - started
    descendant_pid = int(result.stdout.strip())
    assert result.returncode == 124
    assert elapsed < 3.0
    # _run_aws_cli returns as soon as the killed descendant's pipe ends close, which is before the kernel finishes
    # its exit; until then /proc still shows it as running.
    deadline = time.monotonic() + 5.0
    while _pid_is_running(descendant_pid) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not _pid_is_running(descendant_pid)


@pytest.mark.two_rank
def test_commit_time_collective_drain_failure_cancels_real_uploaders_before_propagating(tmp_path: Path) -> None:
    context, rank_ready = _process_events()
    start_commit = context.Event()
    failure_completed = context.Event()
    output_directory = tmp_path / "commit_failure_outputs"
    output_directory.mkdir()
    aws_bin_directory, aws_state_directory = _install_blocking_aws_stub(tmp_path)
    processes = _start_workers(
        _commit_drain_failure_worker,
        (
            (tmp_path / "commit_failure_gloo_init").as_posix(),
            (tmp_path / "commit_failure_shards").as_posix(),
            output_directory.as_posix(),
            aws_bin_directory.as_posix(),
            aws_state_directory.as_posix(),
            rank_ready,
            start_commit,
            failure_completed,
        ),
    )
    blocked_pid: int | None = None
    try:
        _wait_for_events(rank_ready, description="commit-time worker readiness")
        assert failure_completed.wait(timeout=_EVENT_TIMEOUT_SECONDS)
        assert (aws_state_directory / "blocked_started").is_file()
        blocked_pid = int((aws_state_directory / "blocked_pid").read_text(encoding="utf-8"))
        assert _pid_exists(blocked_pid)
        start_commit.set()
        exited_before_deadline, exitcodes = _join_before_deadline(processes, timeout_seconds=15)
    finally:
        if any(process.is_alive() for process in processes):
            _join_or_terminate(processes)
    assert exited_before_deadline, "commit-time uploader cancellation left a child rank blocked at process exit"
    assert exitcodes == [0, 0]
    assert blocked_pid is not None
    assert not _pid_exists(blocked_pid)
    payloads = [json.loads((output_directory / f"rank_{rank}.json").read_text(encoding="utf-8")) for rank in range(2)]
    assert payloads[0]["error"] == payloads[1]["error"]
    assert "CollectivePhaseError" in payloads[0]["error"]
    assert "gradient_upload_drain_step_000000_poll_000000" in payloads[0]["error"]
    assert "rank_1:CalledProcessError" in payloads[0]["error"]
    assert [payload["uploader_closed"] for payload in payloads] == [True, True]


@pytest.mark.two_rank
def test_rank_local_base_training_step_failure_is_collective_before_after_update_and_cancels_uploaders(
    tmp_path: Path,
) -> None:
    context, rank_ready = _process_events()
    start_training_step = context.Event()
    after_update_entered = [context.Event(), context.Event()]
    output_directory = tmp_path / "base_training_failure_outputs"
    output_directory.mkdir()
    aws_bin_directory, aws_state_directory = _install_blocking_aws_stub(tmp_path)
    processes = _start_workers(
        _base_training_step_failure_worker,
        (
            (tmp_path / "base_training_failure_gloo_init").as_posix(),
            (tmp_path / "base_training_failure_shards").as_posix(),
            output_directory.as_posix(),
            aws_bin_directory.as_posix(),
            aws_state_directory.as_posix(),
            rank_ready,
            start_training_step,
            after_update_entered,
        ),
    )
    try:
        _wait_for_events(rank_ready, description="base training-step worker readiness")
        blocked_pids = [
            int((aws_state_directory / f"rank_{rank}" / "blocked_pid").read_text(encoding="utf-8")) for rank in range(2)
        ]
        assert all(_pid_exists(pid) for pid in blocked_pids)
        start_training_step.set()
        exited_before_deadline, exitcodes = _join_before_deadline(processes, timeout_seconds=15)
    finally:
        if any(process.is_alive() for process in processes):
            _join_or_terminate(processes)

    assert exited_before_deadline, "rank-local base training failure stranded a peer or uploader"
    assert exitcodes == [0, 0]
    assert not any(event.is_set() for event in after_update_entered)
    assert all(not _pid_exists(pid) for pid in blocked_pids)
    payloads = [json.loads((output_directory / f"rank_{rank}.json").read_text(encoding="utf-8")) for rank in range(2)]
    assert payloads[0]["error"] == payloads[1]["error"]
    assert "CollectivePhaseError" in payloads[0]["error"]
    assert "base_training_step_000000" in payloads[0]["error"]
    assert "rank_1:RuntimeError: injected rank-one base training-step failure" in payloads[0]["error"]
    assert [payload["uploader_closed"] for payload in payloads] == [True, True]
