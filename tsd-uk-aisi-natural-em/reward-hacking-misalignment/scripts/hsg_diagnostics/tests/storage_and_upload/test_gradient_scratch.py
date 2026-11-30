import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from hsg_diagnostics.storage_and_upload.archive import (
    StepArchive,
    StepSummary,
    initialize_attempt,
    validate_derived_artifacts,
    write_canonical_manifest,
)
from hsg_diagnostics.storage_and_upload.gradient_scratch import GradientScratch, required_scratch_bytes
from hsg_diagnostics.storage_and_upload.gradient_sketch import GradientSketchWriter, SrhtProjection
from hsg_diagnostics.storage_and_upload.storage_policy import GradientStorage
from hsg_diagnostics.tests.storage_and_upload.test_archive import (
    _pending_row,
    _single_parameter_schema,
    _step_summary,
    _write_canonical_test_derived_artifacts,
    _write_micro_batch_telemetry,
    _write_rank_shards,
)


def _archive(tmp_path: Path, limit_bytes: int, gradient_storage: GradientStorage = "sketches") -> StepArchive:
    root = tmp_path / "gradients"
    attempt_id = initialize_attempt(root / "step_000000", rank=0, attempt_id=None)
    return StepArchive(
        root,
        0,
        attempt_id,
        0,
        _single_parameter_schema(),
        gradient_storage=gradient_storage,
        scratch_root=tmp_path / "local-ssd",
        scratch_limit_bytes=limit_bytes,
    )


@pytest.mark.parametrize("fail_consumer", [False, True])
def test_readout_scratch_preserves_exact_values_and_cleans_after_consumer(tmp_path: Path, fail_consumer: bool) -> None:
    archive = _archive(tmp_path, 1_000_000)
    full = torch.tensor([1.25, -2.5], dtype=torch.bfloat16)
    try:
        with archive.capture_mmap_shards(population="readout", gradient_kind="score_function") as capture:
            assert (
                archive.write_shard(full, _pending_row(archive.attempt_id, 0, "readout", "score_function", 0)) is None
            )
            assert capture.mapped_logical_bytes == 4
            assert capture.ordered_rows([0])[0].tolist() == [1.25, -2.5]
            assert len(list((tmp_path / "local-ssd").rglob("*.pt"))) == 1
            assert list(archive.attempt_dir.rglob("*.pt")) == []
            if fail_consumer:
                raise ArithmeticError("consumer failed")
    except ArithmeticError:
        assert fail_consumer
    assert capture.closed
    assert capture.mapped_logical_bytes == 0
    assert list((tmp_path / "local-ssd").rglob("*.pt")) == []
    row = archive.rank_manifest_rows()[0]
    assert (row.gradient_format, row.gradient_relative_path, row.gradient_container_row) == (
        "srht_bf16_v1",
        "rank_00/sketches/score_function_readout.pt",
        0,
    )
    archive.cleanup_scratch()
    archive.cleanup_scratch()


def test_training_rows_write_no_raw_files_and_finalize_after_upload_deletion(tmp_path: Path) -> None:
    archive = _archive(tmp_path, 1_000_000)
    payloads: dict[str, bytes] = {}

    def upload_then_delete(path: Path) -> None:
        payloads[path.name] = path.read_bytes()
        path.unlink()

    writer = GradientSketchWriter(
        SrhtProjection(sketch_dimension=2, source_dimension=2, seed=0, expected_coordinate_sha256=None, device="cpu"),
        rank=0,
        sketch_dir=archive.rank_dir / "sketches",
        enqueue=upload_then_delete,
        gradient_storage="sketches",
    )
    full = torch.tensor([1.25, -2.5], dtype=torch.bfloat16)
    for index in range(16):
        row = _pending_row(archive.attempt_id, 0, "train", "score_function", index)
        assert archive.write_shard(full, row) is None
        writer.add(full, row)
    assert list((tmp_path / "local-ssd").rglob("*.pt")) == []
    with pytest.raises(ValueError, match="both aggregate sketches"):
        writer.finish()
    writer.add_aggregates({"hack": full, "unfaithful_cot": full})
    sizes = writer.finish()
    archive.finalize_sketch_manifest_rows(sizes)
    rows = archive.rank_manifest_rows()
    assert [row.gradient_container_row for row in rows] == list(range(16))
    assert {row.gradient_relative_path for row in rows} == {"rank_00/sketches/score_function_train.pt"}
    assert {row.gradient_size_bytes for row in rows} == {len(payloads["score_function_train.pt"])}
    assert list(archive.attempt_dir.rglob("*.pt")) == []
    metadata = [json.loads(line) for line in payloads["manifest.jsonl"].decode().splitlines()]
    assert {row["source_relative_path"] for row in metadata} == {None}
    assert metadata[0]["rollout_id"] == "run|step000000|train|row000"
    archive.cleanup_scratch()


def test_scratch_quota_refuses_next_row_before_writing(tmp_path: Path) -> None:
    scratch = GradientScratch(tmp_path / "ssd", archive_root=tmp_path / "archive", rank=0, limit_bytes=66_000)
    row = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    first = scratch.write(row)
    with pytest.raises(OSError, match="quota"):
        scratch.write(row)
    assert list(scratch.directory.glob("*.pt")) == [first]
    assert torch.load(first, weights_only=True).tolist() == [1.0, 2.0]
    scratch.close()
    assert not first.exists()


def test_live_namespace_cannot_be_reopened_or_cleaned(tmp_path: Path) -> None:
    scratch = GradientScratch(tmp_path / "ssd", archive_root=tmp_path / "archive", rank=0, limit_bytes=1_000_000)
    path = scratch.write(torch.tensor([3.0], dtype=torch.bfloat16))
    with pytest.raises(BlockingIOError):
        GradientScratch(tmp_path / "ssd", archive_root=tmp_path / "archive", rank=0, limit_bytes=1_000_000)
    assert torch.load(path, weights_only=True).tolist() == [3.0]
    scratch.close()


def test_abandoned_owned_buffers_are_removed_on_reopen(tmp_path: Path) -> None:
    scripts = Path(__file__).resolve().parents[3]
    program = """import os,sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import torch
from hsg_diagnostics.storage_and_upload.gradient_scratch import GradientScratch
root=Path(sys.argv[2])
scratch=GradientScratch(root/'ssd',archive_root=root/'archive',rank=0,limit_bytes=1000000)
scratch.write(torch.tensor([4.0],dtype=torch.bfloat16))
os._exit(0)
"""
    subprocess.run([sys.executable, "-c", program, str(scripts), str(tmp_path)], check=True, timeout=30)
    assert len(list((tmp_path / "ssd").rglob("*.pt"))) == 1
    untouched = tmp_path / "ssd" / "unrelated.pt"
    untouched.write_bytes(b"keep")
    scratch = GradientScratch(tmp_path / "ssd", archive_root=tmp_path / "archive", rank=0, limit_bytes=1_000_000)
    assert list(scratch.directory.glob("*.pt")) == []
    assert untouched.read_bytes() == b"keep"
    scratch.close()


def test_failed_serialization_releases_reservation_and_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = GradientScratch(tmp_path / "ssd", archive_root=tmp_path / "archive", rank=0, limit_bytes=66_000)
    save = torch.save

    def failed_save(tensor: torch.Tensor, path: Path) -> None:
        path.write_bytes(b"partial")
        raise OSError("disk write failed")

    monkeypatch.setattr(torch, "save", failed_save)
    with pytest.raises(OSError, match="disk write failed"):
        scratch.write(torch.tensor([1.0], dtype=torch.bfloat16))
    assert scratch.used_bytes == 0
    assert list(scratch.directory.glob("*.pt")) == []
    monkeypatch.setattr(torch, "save", save)
    assert scratch.write(torch.tensor([2.0], dtype=torch.bfloat16)).exists()
    scratch.close()


def test_scratch_rejects_archive_tree(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="outside"):
        GradientScratch(
            tmp_path / "archive" / "scratch", archive_root=tmp_path / "archive", rank=0, limit_bytes=100_000
        )


@pytest.mark.parametrize("invalid_index", [False, True])
@pytest.mark.parametrize(
    "mode,aggregate_names",
    [
        ("sketches", []),
        ("sketches_and_aggregates", ["grad_p_readout_hack.pt", "grad_p_readout_unfaithful_cot.pt"]),
    ],
)
def test_canonical_sketch_manifest_preserves_selected_aggregate_policy(
    tmp_path: Path, invalid_index: bool, mode: GradientStorage, aggregate_names: list[str]
) -> None:
    first = _archive(tmp_path, 1_000_000, mode)
    archives = [first]
    for rank in range(1, 4):
        initialize_attempt(first.step_dir, rank=rank, attempt_id=first.attempt_id)
        archives.append(
            StepArchive(
                first.root,
                0,
                first.attempt_id,
                rank,
                first.schema,
                gradient_storage=mode,
                scratch_root=tmp_path / "local-ssd",
                scratch_limit_bytes=1_000_000,
            )
        )
    for archive in archives:
        _write_rank_shards(archive)
        archive.finalize_sketch_manifest_rows({row.gradient_relative_path: 123 for row in archive.rank_manifest_rows()})
    artifacts = _write_canonical_test_derived_artifacts(first.step_dir)
    if mode == "sketches":
        for artifact in artifacts:
            if artifact.relative_path.endswith(".pt"):
                (first.step_dir / artifact.relative_path).unlink()
        artifacts = [artifact for artifact in artifacts if not artifact.relative_path.endswith(".pt")]
    telemetry, timings = _write_micro_batch_telemetry(first.attempt_dir, attempt_id=first.attempt_id)
    payload = _step_summary(first.attempt_id).model_dump()
    payload.update(
        gradient_storage=mode,
        derived_artifacts=artifacts,
        micro_batch_telemetry_artifacts=telemetry,
        phase_timings_seconds={"archive": 1.5, **timings},
    )
    summary = StepSummary.model_validate(payload)
    validate_derived_artifacts(first.step_dir, artifacts, gradient_storage=mode)
    rows = [archive.rank_manifest_rows() for archive in archives]
    if invalid_index:
        rows[0][0] = rows[0][0].model_copy(update={"gradient_container_row": 7})
        with pytest.raises(ValueError, match="container index"):
            write_canonical_manifest(first.step_dir, first.attempt_id, rows, summary)
        assert not (first.step_dir / "complete.flag").exists()
    else:
        write_canonical_manifest(first.step_dir, first.attempt_id, rows, summary)
        final_rows = [json.loads(line) for line in (first.step_dir / "manifest.jsonl").read_text().splitlines()]
        assert len(final_rows) == 704
        assert len({row["gradient_relative_path"] for row in final_rows}) == 12
        assert (first.step_dir / "complete.flag").exists()
        assert json.loads((first.step_dir / "summary.json").read_text())["gradient_storage"] == mode
    assert list(first.step_dir.rglob("gradient_*.pt")) == []
    assert sorted(path.name for path in first.step_dir.glob("grad_p_readout_*.pt")) == aggregate_names
    for name in aggregate_names:
        stored = torch.load(first.step_dir / name, weights_only=True)
        assert stored.dtype == torch.bfloat16
        assert stored.tolist() == [1.25, -2.5]
    for archive in archives:
        archive.cleanup_scratch()


def test_scratch_rejects_symlink_namespace_without_touching_target(tmp_path: Path) -> None:
    target = tmp_path / "unrelated"
    target.mkdir()
    sentinel = target / "keep.txt"
    sentinel.write_text("keep")
    root = tmp_path / "ssd"
    root.mkdir()
    (root / "hsg-gradient-scratch-v1").symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        GradientScratch(root, archive_root=tmp_path / "archive", rank=0, limit_bytes=100_000)
    assert sentinel.read_text() == "keep"


def test_production_readout_scratch_reservation_includes_serialization_overhead() -> None:
    assert required_scratch_bytes(row_count=144, total_numel=268435456) == 77318848512


@pytest.mark.parametrize("missing_label", ["hack", "unfaithful_cot"])
def test_retained_aggregate_policy_requires_each_full_direction(tmp_path: Path, missing_label: str) -> None:
    artifacts = _write_canonical_test_derived_artifacts(tmp_path)
    validate_derived_artifacts(tmp_path, artifacts, gradient_storage="sketches_and_aggregates")
    (tmp_path / f"grad_p_readout_{missing_label}.pt").unlink()
    with pytest.raises(FileNotFoundError, match="Derived artifact is missing"):
        validate_derived_artifacts(tmp_path, artifacts, gradient_storage="sketches_and_aggregates")


@pytest.mark.parametrize(
    "rank,labels,message",
    [
        (1, ("hack", "unfaithful_cot"), "Only rank 0"),
        (0, ("hack",), "every live behavior label"),
        (0, ("hack", "unfaithful_cot", "extra"), "every live behavior label"),
    ],
)
@pytest.mark.parametrize("mode", ["sketches", "sketches_and_aggregates"])
def test_sketch_only_aggregate_ownership_and_coverage(
    tmp_path: Path, rank: int, labels: tuple[str, ...], message: str, mode: GradientStorage
) -> None:
    uploaded: list[Path] = []
    writer = GradientSketchWriter(
        SrhtProjection(sketch_dimension=2, source_dimension=2, seed=0, expected_coordinate_sha256=None, device="cpu"),
        rank=rank,
        sketch_dir=tmp_path,
        enqueue=uploaded.append,
        gradient_storage=mode,
    )
    with pytest.raises(ValueError, match=message):
        writer.add_aggregates({label: torch.ones(2) for label in labels})
    assert uploaded == []
    assert list(tmp_path.iterdir()) == []
