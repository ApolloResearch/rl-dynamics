from pathlib import Path

import pytest
from hsg_diagnostics.storage_and_upload import checkpoint_metrics
from hsg_diagnostics.storage_and_upload.checkpoint_metrics import (
    METRICS_DIRECTORY_ENV,
    CheckpointPhaseEvent,
    measure_checkpoint_phase,
)


def test_disabled_metrics_do_not_read_state_or_create_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(METRICS_DIRECTORY_ENV, raising=False)

    def unavailable_state() -> int:
        raise AssertionError("Disabled measurements must not inspect state")

    with measure_checkpoint_phase(
        phase="adam_attribution_save",
        checkpoint_directory=tmp_path / "run/checkpoints/checkpoint-2",
        optimizer_updates=2,
        rank=0,
        retained_state_bytes=unavailable_state,
        payload_path=None,
    ):
        pass

    assert list(tmp_path.iterdir()) == []


def test_measurement_distinguishes_tensor_memory_and_checkpoint_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "metrics"
    checkpoint = tmp_path / "run/checkpoints/checkpoint-2"
    payload = checkpoint / "adam_attribution/rank00000.pt"
    payload.parent.mkdir(parents=True)
    monkeypatch.setenv(METRICS_DIRECTORY_ENV, str(output))
    retained_bytes = 1024

    with measure_checkpoint_phase(
        phase="adam_attribution_restore",
        checkpoint_directory=checkpoint,
        optimizer_updates=2,
        rank=0,
        retained_state_bytes=lambda: retained_bytes,
        payload_path=payload,
    ):
        payload.write_bytes(b"payload")
        retained_bytes = 2048

    events = [
        CheckpointPhaseEvent.model_validate_json(line)
        for path in output.glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert [event.event for event in events] == ["started", "finished"]
    started, finished = events
    assert finished.measurement_id == started.measurement_id
    assert started.retained_state_bytes == 1024
    assert finished.retained_state_bytes == 2048
    assert finished.payload_bytes == 7
    assert finished.phase == "adam_attribution_restore"
    assert finished.optimizer_updates == 2
    assert finished.succeeded is True
    assert finished.error_type is None
    assert finished.duration_seconds is not None and finished.duration_seconds >= 0
    assert finished.rss_after_bytes is not None
    assert finished.sampled_peak_rss_bytes is not None
    assert finished.sampled_peak_rss_bytes >= max(finished.rss_before_bytes, finished.rss_after_bytes)
    assert finished.rss_sample_count is not None and finished.rss_sample_count >= 2
    assert list(checkpoint.rglob("*.jsonl")) == []


def test_failed_operation_is_recorded_and_original_exception_is_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "metrics"
    monkeypatch.setenv(METRICS_DIRECTORY_ENV, str(output))
    error = OSError("disk is full")
    with (
        pytest.raises(OSError, match="disk is full") as caught,
        measure_checkpoint_phase(
            phase="adam_attribution_save",
            checkpoint_directory=tmp_path / "run/checkpoints/checkpoint-2",
            optimizer_updates=2,
            rank=0,
            retained_state_bytes=lambda: 16,
            payload_path=None,
        ),
    ):
        raise error
    assert caught.value is error
    records = [
        CheckpointPhaseEvent.model_validate_json(line)
        for path in output.glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert [record.event for record in records] == ["started", "finished"]
    assert records[1].succeeded is False
    assert records[1].error_type == "OSError"


@pytest.mark.parametrize("setting", ["", "relative/path", "run/checkpoints/checkpoint-2/metrics"])
def test_metrics_cannot_pollute_checkpoint_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    selected = str(tmp_path / setting) if setting.startswith("run/") else setting
    monkeypatch.setenv(METRICS_DIRECTORY_ENV, selected)
    with (
        pytest.raises(ValueError, match="absolute path|outside the checkpoint run directory"),
        measure_checkpoint_phase(
            phase="adam_attribution_save",
            checkpoint_directory=tmp_path / "run/checkpoints/checkpoint-2",
            optimizer_updates=2,
            rank=0,
            retained_state_bytes=lambda: 0,
            payload_path=None,
        ),
    ):
        raise AssertionError("Invalid instrumentation must fail before the save")


@pytest.mark.parametrize("checkpoint_fails", [False, True])
def test_failed_final_telemetry_preserves_original_checkpoint_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, checkpoint_fails: bool
) -> None:
    monkeypatch.setenv(METRICS_DIRECTORY_ENV, str(tmp_path / "metrics"))
    append_event = checkpoint_metrics._append_event
    checkpoint_error = ValueError("checkpoint rejected")
    telemetry_error = OSError("metrics disk is full")

    def fail_final_append(path: Path, event: CheckpointPhaseEvent) -> None:
        if event.event == "finished":
            raise telemetry_error
        append_event(path, event)

    monkeypatch.setattr(checkpoint_metrics, "_append_event", fail_final_append)
    expected_error = checkpoint_error if checkpoint_fails else telemetry_error
    with (
        pytest.raises(type(expected_error)) as caught,
        measure_checkpoint_phase(
            phase="adam_attribution_save",
            checkpoint_directory=tmp_path / "run/checkpoints/checkpoint-2",
            optimizer_updates=2,
            rank=0,
            retained_state_bytes=lambda: 16,
            payload_path=None,
        ),
    ):
        if checkpoint_fails:
            raise checkpoint_error
    assert caught.value is expected_error
    if checkpoint_fails:
        assert caught.value.__notes__ == ["Checkpoint telemetry also failed: OSError: metrics disk is full"]
