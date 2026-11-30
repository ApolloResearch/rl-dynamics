import io
import json
from pathlib import Path

import pytest
import torch
from hsg_diagnostics.constants import READOUT_ROWS_PER_STEP, TRAIN_ROWS_PER_RANK, WORLD_SIZE
from hsg_diagnostics.storage_and_upload.archive import build_parameter_schema, initialize_attempt
from hsg_diagnostics.storage_and_upload.gradient_sketch import SrhtProjection
from hsg_diagnostics.storage_and_upload.s3_upload import PendingUpload, StreamingUploader, UploadedObject
from hsg_diagnostics.storage_and_upload.storage_policy import GradientStorage
from hsg_diagnostics.storage_and_upload.streaming_archive import StreamingStepArchive
from hsg_diagnostics.tests.storage_and_upload.test_archive import TinyLoraModel, _pending_row


def _synchronize(phase: str, error: BaseException | None, backpressure: bool) -> bool:
    if error is not None:
        raise error
    return backpressure


@pytest.mark.parametrize("mode", ["sketches", "sketches_and_aggregates", "full"])
def test_delayed_readout_and_uploaded_sketches_match_full_gradients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: GradientStorage
) -> None:
    schema = build_parameter_schema(TinyLoraModel())
    gradients = tmp_path / "artifacts" / "gradients"
    attempt = initialize_attempt(gradients / "step_000000", rank=0, attempt_id=None)
    uploaded: dict[str, bytes] = {}
    uploader = StreamingUploader("s3://test/run", workers=1, delete_local_after_verify=True, rank=0)

    def upload(pending: PendingUpload) -> UploadedObject:
        # Exercise asynchronous deletion as soon as an upload finishes, including
        # the race where finish() still needs the container's serialized size.
        uploaded[pending.relative_path] = pending.local_path.read_bytes()
        pending.local_path.unlink()
        return UploadedObject(
            local_relative_path=pending.relative_path, s3_key=pending.relative_path, size_bytes=pending.size_bytes
        )

    monkeypatch.setattr(uploader, "_upload_one", upload)
    projection = SrhtProjection(
        sketch_dimension=8, source_dimension=schema.total_numel, seed=0, expected_coordinate_sha256=None, device="cpu"
    )
    archive = StreamingStepArchive(
        gradients,
        0,
        attempt,
        0,
        schema,
        uploader=uploader,
        upload_progress_synchronizer=_synchronize,
        sketch_projection=projection,
        gradient_storage=mode,
        scratch_root=tmp_path / "scratch",
        scratch_limit_bytes=2**20,
    )
    vector = torch.arange(schema.total_numel).to(torch.bfloat16)
    readout_count = READOUT_ROWS_PER_STEP // WORLD_SIZE
    try:
        with archive.capture_mmap_shards(population="readout", gradient_kind="score_function") as capture:
            for index in range(readout_count):
                archive.write_shard(vector + index, _pending_row(attempt, 0, "readout", "score_function", index))
            # Delayed consumers receive exactly the original BF16 bytes even if
            # the uploader has already deleted full-mode files from the directory.
            rows = capture.ordered_rows(list(range(readout_count)))
            assert torch.equal(torch.stack(rows), torch.stack([vector + index for index in range(readout_count)]))
            del rows
        assert not list((tmp_path / "scratch").rglob("*.pt"))
        for kind in ("score_function", "realized_loss"):
            for index in range(TRAIN_ROWS_PER_RANK):
                archive.write_shard(vector + index, _pending_row(attempt, 0, "train", kind, index))
        writer = archive.sketch_writer
        assert writer is not None
        writer.add_aggregates({"hack": vector, "unfaithful_cot": vector + 1})
        archive.finalize_sketch_manifest_rows(writer.finish())
        records = archive.drain_uploads_collectively(local_error=None)
        assert {record.local_relative_path for record in records} == set(uploaded)
        raw = [name for name in uploaded if "/gradient_" in name]
        assert len(raw) == (readout_count + 2 * TRAIN_ROWS_PER_RANK if mode == "full" else 0)
        assert not list(gradients.rglob("gradient_*.pt"))
        assert len(uploaded) == (7 + readout_count + 2 * TRAIN_ROWS_PER_RANK if mode == "full" else 7)
        manifest = [json.loads(line) for line in uploaded["rank_00/sketches/manifest.jsonl"].splitlines()]
        assert len(manifest) == readout_count + 2 * TRAIN_ROWS_PER_RANK
        for row in archive.rank_manifest_rows():
            payload = uploaded[row.gradient_relative_path]
            assert row.gradient_size_bytes == len(payload)
            if mode != "full":
                container = torch.load(io.BytesIO(payload), weights_only=True)
                expected = projection.compress(vector + row.sequence_index).to(torch.bfloat16)
                assert torch.equal(container[row.gradient_container_row], expected)
        assert all((row["source_relative_path"] is None) == (mode != "full") for row in manifest)
    finally:
        archive.cancel_uploads()


@pytest.mark.parametrize("mode", ["sketches", "sketches_and_aggregates"])
def test_raw_and_outside_files_cannot_enter_sketch_only_upload_queue(tmp_path: Path, mode: GradientStorage) -> None:
    archive = object.__new__(StreamingStepArchive)
    archive.gradient_storage = mode
    archive.attempt_dir = tmp_path / "attempt"
    with pytest.raises(ValueError, match="cannot be uploaded"):
        archive._enqueue_attempt_file(archive.attempt_dir / "rank_00" / "gradient_000000.pt")
    with pytest.raises(ValueError):
        archive._enqueue_attempt_file(tmp_path / "scratch" / "buffer.pt")


def test_final_cleanup_failure_reaches_collective_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    archive = object.__new__(StreamingStepArchive)
    archive.step = 7
    observed: list[tuple[str, BaseException | None, bool]] = []

    def cleanup() -> None:
        raise OSError("injected cleanup failure")

    def synchronize(phase: str, error: BaseException | None, pending: bool) -> bool:
        observed.append((phase, error, pending))
        return False

    monkeypatch.setattr(archive, "cleanup_scratch", cleanup)
    archive._upload_progress_synchronizer = synchronize
    with pytest.raises(OSError, match="injected cleanup failure"):
        archive.cleanup_scratch_collectively()
    assert len(observed) == 1
    phase, error, pending = observed[0]
    assert phase == "gradient_scratch_close_step_000007"
    assert isinstance(error, OSError)
    assert pending is False
