import io
import json
from pathlib import Path

import pytest
import torch
from hsg_diagnostics.attempts_and_resume.checkpoint_restore import (
    CheckpointDownloadSource,
    CheckpointRestoreConflict,
    CheckpointRestoreIntegrityError,
    S3CheckpointObject,
    restore_checkpoint,
)


class FakeSource(CheckpointDownloadSource):
    def __init__(self, payloads: dict[str, bytes]) -> None:
        self.payloads = payloads
        self.downloads: list[str] = []

    def list_objects(self, _bucket: str, _key_prefix: str) -> tuple[S3CheckpointObject, ...]:
        return tuple(
            S3CheckpointObject(relative_path=path, size_bytes=len(payload))
            for path, payload in sorted(self.payloads.items())
        )

    def download_object(self, _bucket: str, key: str, destination: io.BufferedWriter) -> None:
        relative_path = key.split("/checkpoint-75/", maxsplit=1)[1]
        self.downloads.append(relative_path)
        destination.write(self.payloads[relative_path])


def _checkpoint_payloads(tmp_path: Path, *, step: int = 75, max_steps: int = 400) -> dict[str, bytes]:
    scheduler_path = tmp_path / "scheduler.pt"
    torch.save({"last_epoch": step, "_step_count": step + 1}, scheduler_path)
    return {
        "adapter_model.safetensors": b"adapter",
        "global_step75/bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt": b"optimizer",
        "scheduler.pt": scheduler_path.read_bytes(),
        "trainer_state.json": (json.dumps({"global_step": step, "max_steps": max_steps}) + "\n").encode(),
        "complete.flag": b"complete\n",
    }


def _restore(tmp_path: Path, source: FakeSource):
    destination = (tmp_path / "checkpoint-75").resolve()
    return restore_checkpoint(
        source_s3_uri="s3://bucket/runs/checkpoint-75",
        destination_directory=destination,
        expected_step=75,
        expected_max_steps=400,
        source=source,
    )


def test_restore_downloads_structural_checkpoint_and_complete_marker_last(tmp_path: Path) -> None:
    source = FakeSource(_checkpoint_payloads(tmp_path))
    result = _restore(tmp_path, source)

    assert result.step == 75
    assert result.max_steps == 400
    assert source.downloads[-1] == "complete.flag"
    assert {path.relative_to(result.checkpoint_directory).as_posix() for path in result.restored_paths} == set(
        source.payloads
    )
    assert not (result.checkpoint_directory / ".checkpoint-restore-staging").exists()


@pytest.mark.parametrize(
    ("relative_path", "match"),
    [
        ("adapter_model.safetensors", "adapter_model"),
        ("scheduler.pt", "scheduler"),
        ("trainer_state.json", "trainer_state"),
        ("global_step75/bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt", "optimizer"),
    ],
)
def test_restore_rejects_missing_required_checkpoint_component(
    tmp_path: Path,
    relative_path: str,
    match: str,
) -> None:
    payloads = _checkpoint_payloads(tmp_path)
    del payloads[relative_path]

    with pytest.raises(CheckpointRestoreIntegrityError, match=match):
        _restore(tmp_path, FakeSource(payloads))


@pytest.mark.parametrize(
    ("trainer_state", "match"),
    [
        ({"global_step": 74, "max_steps": 400}, "global_step"),
        ({"global_step": 75, "max_steps": 401}, "max_steps"),
    ],
)
def test_restore_rejects_trainer_position_disagreement(
    tmp_path: Path,
    trainer_state: dict[str, int],
    match: str,
) -> None:
    payloads = _checkpoint_payloads(tmp_path)
    payloads["trainer_state.json"] = json.dumps(trainer_state).encode()

    with pytest.raises(CheckpointRestoreIntegrityError, match=match):
        _restore(tmp_path, FakeSource(payloads))


def test_restore_rejects_scheduler_position_disagreement(tmp_path: Path) -> None:
    payloads = _checkpoint_payloads(tmp_path)
    scheduler_path = tmp_path / "wrong_scheduler.pt"
    torch.save({"last_epoch": 74, "_step_count": 75}, scheduler_path)
    payloads["scheduler.pt"] = scheduler_path.read_bytes()

    with pytest.raises(CheckpointRestoreIntegrityError, match="last_epoch"):
        _restore(tmp_path, FakeSource(payloads))


def test_restore_rejects_traversal_path(tmp_path: Path) -> None:
    payloads = _checkpoint_payloads(tmp_path)
    payloads["../escape"] = b"escape"

    with pytest.raises(CheckpointRestoreIntegrityError, match="unsafe checkpoint relative path"):
        _restore(tmp_path, FakeSource(payloads))


def test_restore_refuses_to_overwrite_existing_file(tmp_path: Path) -> None:
    source = FakeSource(_checkpoint_payloads(tmp_path))
    destination = (tmp_path / "checkpoint-75").resolve()
    destination.mkdir()
    (destination / "adapter_model.safetensors").write_bytes(b"existing")

    with pytest.raises(CheckpointRestoreConflict, match="refusing to overwrite"):
        _restore(tmp_path, source)


def test_restore_validates_required_rng_state_set(tmp_path: Path) -> None:
    payloads = _checkpoint_payloads(tmp_path)
    payloads.update({f"rng_state_{rank}.pth": f"rng-{rank}".encode() for rank in range(3)})
    destination = (tmp_path / "checkpoint-75").resolve()

    with pytest.raises(CheckpointRestoreIntegrityError, match="RNG state set"):
        restore_checkpoint(
            source_s3_uri="s3://bucket/runs/checkpoint-75",
            destination_directory=destination,
            expected_step=75,
            expected_max_steps=400,
            expected_world_size=4,
            source=FakeSource(payloads),
        )
