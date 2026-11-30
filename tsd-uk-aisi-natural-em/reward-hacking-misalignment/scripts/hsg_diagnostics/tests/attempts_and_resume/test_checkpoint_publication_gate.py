import os
from pathlib import Path

import pytest
from hsg_diagnostics.checks_and_verification.checkpoint_publication_gate import (
    GATE_DIRECTORY_ENV,
    GATE_STEP_ENV,
    CheckpointPublicationReady,
    checkpoint_publication_gate_is_enabled,
    wait_at_checkpoint_publication_gate,
)


def test_gate_is_disabled_without_explicit_configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(GATE_DIRECTORY_ENV, raising=False)
    monkeypatch.delenv(GATE_STEP_ENV, raising=False)
    assert checkpoint_publication_gate_is_enabled() is False
    wait_at_checkpoint_publication_gate(checkpoint_directory=tmp_path, optimizer_updates=2, rank=0)
    assert list(tmp_path.iterdir()) == []


def test_gate_records_exact_boundary_and_refuses_reusing_an_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = tmp_path / "probe"
    gate.mkdir()
    monkeypatch.setenv(GATE_DIRECTORY_ENV, str(gate))
    monkeypatch.setenv(GATE_STEP_ENV, "2")
    checkpoint = tmp_path / "run/checkpoints/checkpoint-2"
    wait_at_checkpoint_publication_gate(checkpoint_directory=checkpoint, optimizer_updates=1, rank=0)
    assert list(gate.iterdir()) == []
    (gate / "checkpoint-2.release").touch()
    wait_at_checkpoint_publication_gate(checkpoint_directory=checkpoint, optimizer_updates=2, rank=0)
    record = CheckpointPublicationReady.model_validate_json((gate / "checkpoint-2-rank00000.ready.json").read_text())
    assert record.model_dump(exclude={"recorded_at_utc"}) == {
        "checkpoint_directory": str(checkpoint.resolve()),
        "optimizer_updates": 2,
        "rank": 0,
        "pid": os.getpid(),
    }
    with pytest.raises(FileExistsError):
        wait_at_checkpoint_publication_gate(checkpoint_directory=checkpoint, optimizer_updates=2, rank=0)


@pytest.mark.parametrize("directory,step", [(None, "2"), ("probe", None), ("probe", "0")])
def test_incomplete_gate_configuration_fails_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, directory: str | None, step: str | None
) -> None:
    monkeypatch.delenv(GATE_DIRECTORY_ENV, raising=False)
    monkeypatch.delenv(GATE_STEP_ENV, raising=False)
    if directory is not None:
        monkeypatch.setenv(GATE_DIRECTORY_ENV, str(tmp_path / directory))
    if step is not None:
        monkeypatch.setenv(GATE_STEP_ENV, step)
    with pytest.raises(ValueError, match="requires both|must be positive"):
        wait_at_checkpoint_publication_gate(
            checkpoint_directory=tmp_path / "run/checkpoints/checkpoint-2", optimizer_updates=2, rank=0
        )
