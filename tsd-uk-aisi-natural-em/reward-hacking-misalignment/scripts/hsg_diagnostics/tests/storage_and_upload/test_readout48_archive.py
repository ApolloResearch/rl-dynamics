import json
from pathlib import Path

import pytest
import torch
from hsg_diagnostics.constants import global_rollout_id
from hsg_diagnostics.storage_and_upload.archive import StepArchive, build_parameter_schema, initialize_attempt
from hsg_diagnostics.storage_and_upload.gradient_sketch import GradientSketchWriter, SrhtProjection
from hsg_diagnostics.tests.storage_and_upload.test_archive import TinyLoraModel, _pending_row


@pytest.mark.parametrize(("group_size", "per_rank"), [(12, 144), (24, 288), (48, 576)])
def test_every_readout_row_is_archived_in_its_rank_and_sketch_container(
    tmp_path: Path, group_size: int, per_rank: int
) -> None:
    run_id = f"aisi_hsg_kl002_seed2_train4x16_readout48x{group_size}_s60to400step_rep1_20261002-120000_abcd"
    schema = build_parameter_schema(TinyLoraModel())
    projection = SrhtProjection(
        source_dimension=schema.total_numel,
        sketch_dimension=16,
        seed=0,
        expected_coordinate_sha256=None,
        device="cpu",
    )
    root = tmp_path / "gradients"
    attempt = initialize_attempt(root / "step_000060", 0, None)
    covered = []
    for rank in range(4):
        if rank:
            initialize_attempt(root / "step_000060", rank, attempt)
        archive = StepArchive(
            root,
            60,
            attempt,
            rank,
            schema,
            gradient_storage="sketches_and_aggregates",
            scratch_root=tmp_path / "scratch",
            scratch_limit_bytes=1_000_000,
        )
        writer = GradientSketchWriter(
            projection,
            rank=rank,
            sketch_dir=archive.rank_dir / "sketches",
            enqueue=lambda _path: None,
            gradient_storage="sketches_and_aggregates",
        )
        vector = torch.arange(schema.total_numel, dtype=torch.bfloat16)
        for index in range(rank * per_rank, (rank + 1) * per_rank):
            row = _pending_row(attempt, rank, "readout", "score_function", index).model_copy(
                update={"rollout_id": global_rollout_id(run_id, 60, "readout", index)}
            )
            archive.write_shard(vector, row)
            writer.add(vector, row)
        foreign_index = (rank + 1) % 4 * per_rank
        foreign = _pending_row(attempt, rank, "readout", "score_function", foreign_index).model_copy(
            update={"rollout_id": global_rollout_id(run_id, 60, "readout", foreign_index)}
        )
        with pytest.raises(ValueError, match="belongs to"):
            archive.write_shard(vector, foreign)
        if rank == 0:
            writer.add_aggregates({"hack": vector, "unfaithful_cot": vector})
        writer.finish()
        rows = archive.rank_manifest_rows()
        assert [row.gradient_container_row for row in rows] == list(range(per_rank))
        container = torch.load(archive.rank_dir / "sketches/score_function_readout.pt", weights_only=True)
        assert container.shape == (per_rank, 16)
        torch.testing.assert_close(container[-1], projection.compress(vector).to(torch.bfloat16))
        manifest = [
            json.loads(line) for line in (archive.rank_dir / "sketches/manifest.jsonl").read_text().splitlines()
        ]
        assert [row["sequence_index"] for row in manifest] == [row.sequence_index for row in rows]
        covered.extend(row.sequence_index for row in rows)
    assert covered == list(range(48 * group_size))
