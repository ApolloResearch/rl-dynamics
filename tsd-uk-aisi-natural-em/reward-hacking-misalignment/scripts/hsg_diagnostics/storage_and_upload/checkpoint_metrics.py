"""Opt-in checkpoint timings and sampled process memory for bounded runtime validation."""

import os
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from typing import Literal

import psutil
from pydantic import BaseModel, ConfigDict, Field

METRICS_DIRECTORY_ENV = "HSG_CHECKPOINT_METRICS_DIRECTORY"
RSS_SAMPLE_INTERVAL_SECONDS = 0.01


class CheckpointPhaseEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    format_version: Literal["checkpoint_phase_metrics_v1"] = "checkpoint_phase_metrics_v1"
    event: Literal["started", "finished"]
    measurement_id: str
    phase: str
    checkpoint_directory: str
    rank: int = Field(ge=0)
    pid: int = Field(gt=0)
    recorded_at_utc: datetime
    optimizer_updates: int | None = Field(ge=0)
    retained_state_bytes: int | None = Field(ge=0)
    rss_before_bytes: int = Field(ge=0)
    rss_sample_interval_seconds: float = RSS_SAMPLE_INTERVAL_SECONDS
    duration_seconds: float | None = Field(default=None, ge=0)
    rss_after_bytes: int | None = Field(default=None, ge=0)
    sampled_peak_rss_bytes: int | None = Field(default=None, ge=0)
    rss_sample_count: int | None = Field(default=None, ge=1)
    payload_bytes: int | None = Field(default=None, ge=0)
    succeeded: bool | None = None
    error_type: str | None = None


class _RssSamples(BaseModel):
    peak_bytes: int = Field(ge=0)
    count: int = Field(ge=1)


def _sample_rss(process: psutil.Process, stopped: Event, initial_rss: int) -> _RssSamples:
    peak = initial_rss
    count = 1
    while not stopped.wait(RSS_SAMPLE_INTERVAL_SECONDS):
        peak = max(peak, process.memory_info().rss)
        count += 1
    return _RssSamples(peak_bytes=peak, count=count)


def _append_event(path: Path, event: CheckpointPhaseEvent) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(event.model_dump_json() + "\n")


@contextmanager
def measure_checkpoint_phase(
    *,
    phase: str,
    checkpoint_directory: Path,
    optimizer_updates: int | None,
    rank: int,
    retained_state_bytes: Callable[[], int | None],
    payload_path: Path | None,
) -> Iterator[None]:
    directory_setting = os.environ.get(METRICS_DIRECTORY_ENV)
    if directory_setting is None:
        yield
        return
    if not directory_setting:
        raise ValueError(f"{METRICS_DIRECTORY_ENV} must be a nonempty absolute path")
    directory = Path(directory_setting)
    if not directory.is_absolute():
        raise ValueError(f"{METRICS_DIRECTORY_ENV} must be an absolute path")
    # Production checkpoints live at run/checkpoints/checkpoint-k. Probe records must never enter that run's
    # immutable inventory or recursive upload tree, including when the enclosing save crashes.
    if directory.resolve().is_relative_to(checkpoint_directory.resolve().parent.parent):
        raise ValueError("Checkpoint metrics directory must be outside the checkpoint run directory")
    directory.mkdir(parents=True, exist_ok=True)
    process = psutil.Process()
    pid = os.getpid()
    output = directory / f"rank{rank:05d}-pid{pid}.jsonl"
    rss_before = process.memory_info().rss
    initial_event = CheckpointPhaseEvent(
        event="started",
        measurement_id=f"{pid}-{time.monotonic_ns()}",
        phase=phase,
        checkpoint_directory=str(checkpoint_directory.resolve()),
        rank=rank,
        pid=pid,
        recorded_at_utc=datetime.now(UTC),
        optimizer_updates=optimizer_updates,
        retained_state_bytes=retained_state_bytes(),
        rss_before_bytes=rss_before,
    )
    _append_event(output, initial_event)
    stopped = Event()
    operation_error: BaseException | None = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-rss") as executor:
        samples_future = executor.submit(_sample_rss, process, stopped, rss_before)
        started = time.perf_counter()
        try:
            yield
        except BaseException as error:
            operation_error = error
            raise
        finally:
            try:
                elapsed = time.perf_counter() - started
                stopped.set()
                samples = samples_future.result(timeout=30)
                rss_after = process.memory_info().rss
                payload_bytes = (
                    payload_path.stat().st_size if payload_path is not None and payload_path.is_file() else None
                )
                final_event = initial_event.model_copy(
                    update={
                        "event": "finished",
                        "recorded_at_utc": datetime.now(UTC),
                        "duration_seconds": elapsed,
                        "retained_state_bytes": retained_state_bytes(),
                        "rss_after_bytes": rss_after,
                        "sampled_peak_rss_bytes": max(samples.peak_bytes, rss_after),
                        "rss_sample_count": samples.count + 1,
                        "payload_bytes": payload_bytes,
                        "succeeded": operation_error is None,
                        "error_type": None if operation_error is None else type(operation_error).__name__,
                    }
                )
                _append_event(output, final_event)
            except BaseException as telemetry_error:
                if operation_error is None:
                    raise
                operation_error.add_note(
                    f"Checkpoint telemetry also failed: {type(telemetry_error).__name__}: {telemetry_error}"
                )
