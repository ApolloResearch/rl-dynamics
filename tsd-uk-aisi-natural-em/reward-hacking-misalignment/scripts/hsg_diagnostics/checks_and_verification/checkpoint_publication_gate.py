"""Bounded, explicit pause before publication for disposable crash-validation runs."""

import os
import time
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

GATE_DIRECTORY_ENV = "HSG_CHECKPOINT_GATE_DIRECTORY"
GATE_STEP_ENV = "HSG_CHECKPOINT_GATE_STEP"
GATE_TIMEOUT_SECONDS = 60


class CheckpointPublicationReady(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    checkpoint_directory: str
    optimizer_updates: int
    rank: int
    pid: int
    recorded_at_utc: datetime


def checkpoint_publication_gate_is_enabled() -> bool:
    return GATE_DIRECTORY_ENV in os.environ or GATE_STEP_ENV in os.environ


def wait_at_checkpoint_publication_gate(*, checkpoint_directory: Path, optimizer_updates: int, rank: int) -> None:
    directory_setting = os.environ.get(GATE_DIRECTORY_ENV)
    step_setting = os.environ.get(GATE_STEP_ENV)
    if directory_setting is None and step_setting is None:
        return
    if not directory_setting or step_setting is None:
        raise ValueError("Checkpoint publication gate requires both a directory and a step")
    gate_step = int(step_setting)
    if gate_step <= 0:
        raise ValueError("Checkpoint publication gate step must be positive")
    directory = Path(directory_setting)
    if not directory.is_absolute() or directory.resolve().is_relative_to(checkpoint_directory.resolve().parent.parent):
        raise ValueError("Checkpoint publication gate must be an absolute directory outside the run")
    if optimizer_updates != gate_step:
        return
    directory.mkdir(parents=True, exist_ok=True)
    ready = CheckpointPublicationReady(
        checkpoint_directory=str(checkpoint_directory.resolve()),
        optimizer_updates=optimizer_updates,
        rank=rank,
        pid=os.getpid(),
        recorded_at_utc=datetime.now(UTC),
    )
    # Exclusive records make an accidentally reused test directory fail instead of silently bypassing the pause.
    with (directory / f"checkpoint-{gate_step}-rank{rank:05d}.ready.json").open("x", encoding="utf-8") as handle:
        handle.write(ready.model_dump_json() + "\n")
    release = directory / f"checkpoint-{gate_step}.release"
    deadline = time.monotonic() + GATE_TIMEOUT_SECONDS
    while not release.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Checkpoint publication gate timed out without release: {directory}")
        time.sleep(0.05)
