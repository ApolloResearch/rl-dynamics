import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from hsg_diagnostics.constants import (
    GRADIENT_KIND_REALIZED_LOSS,
    GRADIENT_KIND_SCORE_FUNCTION,
    POPULATION_READOUT,
    POPULATION_TRAIN,
    WORLD_SIZE,
)
from hsg_diagnostics.storage_and_upload.archive import rows_per_rank
from hsg_diagnostics.storage_and_upload.gradient_sketch import (
    SKETCH_COORDINATE_SHA256,
    SKETCH_DIMENSION,
    SKETCH_MANIFEST_NAME,
    SKETCH_SEED,
    SKETCH_TRANSFORM_NAME,
    GradientSketchWriter,
    SketchManifestRow,
    SrhtProjection,
    container_name,
    coordinate_sha256,
    srht_coordinates,
    srht_signs,
)
from hsg_diagnostics.storage_and_upload.s3_upload import _require_rank_owned_path
from hsg_diagnostics.tests.storage_and_upload.test_archive import _pending_row

SOURCE_DIMENSION = 1000  # pads to 1024
TEST_SKETCH_DIMENSION = 64
RANK = 1


def _projection() -> SrhtProjection:
    return SrhtProjection(
        sketch_dimension=TEST_SKETCH_DIMENSION,
        source_dimension=SOURCE_DIMENSION,
        seed=0,
        expected_coordinate_sha256=None,
        device="cpu",
    )


def _vector(seed: int) -> torch.Tensor:
    return torch.randn(SOURCE_DIMENSION, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


# Pinned outputs of the SRHT compress with seed 0. Published sketches were made with this transform, so a failure
# here means the transform changed: do not regenerate the values.
@pytest.mark.parametrize(
    ("source_dimension", "sketch_dimension", "expected"),
    [
        (8, 4, [17.0, -1.0, -5.0, -3.0]),
        (
            10,
            8,
            [
                -10.253047943115234,
                -1.0606601238250732,
                6.010407447814941,
                -0.3535533845424652,
                0.3535533845424652,
                3.1819803714752197,
                5.303300857543945,
                -1.0606601238250732,
            ],
        ),
        (
            1000,
            8,
            [
                265.1650390625,
                1629.881103515625,
                -3134.604248046875,
                4110.41162109375,
                11766.9638671875,
                737.5123901367188,
                -1908.481201171875,
                -14009.90625,
            ],
        ),
    ],
)
def test_srht_matches_the_pinned_outputs(source_dimension: int, sketch_dimension: int, expected: list[float]) -> None:
    vector = torch.arange(1, source_dimension + 1, dtype=torch.float32)
    projection = SrhtProjection(
        sketch_dimension=sketch_dimension,
        source_dimension=source_dimension,
        seed=0,
        expected_coordinate_sha256=None,
        device="cpu",
    )
    assert projection.compress(vector).tolist() == expected


def test_production_coordinates_hash_to_the_archived_transform() -> None:
    coordinates = srht_coordinates(1 << 28, SKETCH_DIMENSION, SKETCH_SEED)
    assert coordinate_sha256(coordinates) == SKETCH_COORDINATE_SHA256


def test_sign_stream_is_pinned_across_the_chunk_boundary() -> None:
    signs = srht_signs(1_048_576 + 3, 0)
    assert signs[:8].tolist() == [-1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]
    assert signs[1_048_570:].tolist() == [-1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0]
    assert int((signs > 0).sum()) == 524311


def test_srht_rejects_a_wrong_coordinate_hash() -> None:
    with pytest.raises(ValueError, match="hash to"):
        SrhtProjection(
            sketch_dimension=TEST_SKETCH_DIMENSION,
            source_dimension=SOURCE_DIMENSION,
            seed=0,
            expected_coordinate_sha256="0" * 64,
            device="cpu",
        )


def test_srht_rejects_a_vector_of_another_dimension() -> None:
    with pytest.raises(ValueError, match="shape"):
        _projection().compress(torch.zeros(SOURCE_DIMENSION + 1))


def test_transform_metadata_matches_the_archive_layout() -> None:
    assert _projection().transform_metadata() == {
        "format_version": "random_projection_v1",
        "method": "srht",
        "source_dimension": 1000,
        "padded_dimension": 1024,
        "maximum_sketch_dimension": 64,
        "seed": 0,
        "srht_sign_stream_id": 0,
        "srht_coordinate_stream_id": 1,
        "bit_generator": "PCG64",
        "numpy_version": np.__version__,
        "coordinate_sha256": "eecd4adc7f62db84e79b5023a684e33c2d0dfb5103ab98279f7192dd9d489032",
        "hadamard_order": "sylvester",
        "hadamard_normalization": "unnormalized_then_inverse_sqrt_k",
        "compute_dtype": "float32",
        "stored_dtype": "bfloat16",
        "sketch_dimension": 64,
        "compute_device": "cpu",
    }


def _fill(
    writer: GradientSketchWriter, keys: list[tuple[str, str]], seed: int
) -> dict[tuple[str, str, int], torch.Tensor]:
    vectors: dict[tuple[str, str, int], torch.Tensor] = {}
    for population, gradient_kind in keys:
        per_rank = rows_per_rank(population)
        for container_row in range(per_rank):
            sequence_index = RANK * per_rank + container_row
            seed += 1
            vectors[(population, gradient_kind, sequence_index)] = _vector(seed)
            writer.add(
                vectors[(population, gradient_kind, sequence_index)],
                _pending_row("attempt", RANK, population, gradient_kind, sequence_index),
            )
    return vectors


def _writer(projection: SrhtProjection, sketch_dir: Path, enqueued: list[Path]) -> GradientSketchWriter:
    return GradientSketchWriter(projection, rank=RANK, sketch_dir=sketch_dir, enqueue=enqueued.append)


def test_writer_writes_containers_manifest_and_transform_at_finish(tmp_path: Path) -> None:
    enqueued: list[Path] = []
    projection = _projection()
    attempt_dir = tmp_path / "attempt_20260101T000000_00000000"
    sketch_dir = attempt_dir / f"rank_{RANK:02d}" / "sketches"
    writer = _writer(projection, sketch_dir, enqueued)
    keys = [
        (POPULATION_READOUT, GRADIENT_KIND_SCORE_FUNCTION),
        (POPULATION_TRAIN, GRADIENT_KIND_SCORE_FUNCTION),
        (POPULATION_TRAIN, GRADIENT_KIND_REALIZED_LOSS),
    ]
    vectors = _fill(writer, keys, seed=0)
    assert enqueued == []
    writer.finish()
    assert sorted(path.name for path in enqueued) == sorted(
        [container_name(*key) for key in keys] + [SKETCH_MANIFEST_NAME, SKETCH_TRANSFORM_NAME]
    )
    for path in enqueued:
        _require_rank_owned_path(path.relative_to(attempt_dir).parts, RANK, "sketch path")
    manifest_rows = [
        SketchManifestRow.model_validate(json.loads(line))
        for line in (sketch_dir / SKETCH_MANIFEST_NAME).read_text().splitlines()
    ]
    assert len(manifest_rows) == 144 + 16 + 16
    first_train = next(row for row in manifest_rows if row.population == POPULATION_TRAIN)
    assert first_train.model_dump(exclude={"sketch_norm"}) == {
        "population": "train",
        "gradient_kind": "score_function",
        "sequence_index": 16,
        "rollout_id": "run|step000000|train|row016",
        "source_relative_path": "rank_01/score_function/train/gradient_000016.pt",
        "container": "score_function_train.pt",
        "container_row": 0,
    }
    for manifest_row in manifest_rows:
        key = (manifest_row.population, manifest_row.gradient_kind)
        container = torch.load(sketch_dir / manifest_row.container, weights_only=True)
        expected_rows = 144 if manifest_row.population == POPULATION_READOUT else 16
        assert container.dtype == torch.bfloat16 and container.shape == (expected_rows, TEST_SKETCH_DIMENSION)
        expected = projection.compress(vectors[(*key, manifest_row.sequence_index)]).to(torch.bfloat16)
        assert torch.equal(container[manifest_row.container_row], expected)
        assert manifest_row.sketch_norm == pytest.approx(float(expected.double().norm()))
    transform = yaml.safe_load((sketch_dir / SKETCH_TRANSFORM_NAME).read_text())
    assert transform == {
        **projection.transform_metadata(),
        "source_dtype": "bfloat16",
        "rank": RANK,
        "world_size": WORLD_SIZE,
    }
    assert writer.seconds > 0


@pytest.mark.parametrize(
    ("sequence_indices", "message"),
    [
        ([16], "has 1 of 16 rows"),  # rank 1 owns train rows 16..31
        (list(range(15, 31)), "rows outside this rank"),  # 16 rows, but one of them is rank 0's
    ],
)
def test_writer_refuses_to_finish_an_incomplete_container(
    tmp_path: Path, sequence_indices: list[int], message: str
) -> None:
    writer = _writer(_projection(), tmp_path, [])
    for sequence_index in sequence_indices:
        writer.add(
            _vector(1), _pending_row("attempt", RANK, POPULATION_TRAIN, GRADIENT_KIND_SCORE_FUNCTION, sequence_index)
        )
    with pytest.raises(ValueError, match=message):
        writer.finish()


def test_writer_refuses_to_finish_with_no_rows(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No gradient sketches"):
        _writer(_projection(), tmp_path, []).finish()


def test_writer_sketches_the_bf16_cast_of_a_row(tmp_path: Path) -> None:
    projection = _projection()
    writer = _writer(projection, tmp_path, [])
    fp32_row = torch.full((SOURCE_DIMENSION,), 1.0 + 2**-12)  # not bf16-representable
    for sequence_index in range(16, 32):
        writer.add(
            fp32_row, _pending_row("attempt", RANK, POPULATION_TRAIN, GRADIENT_KIND_SCORE_FUNCTION, sequence_index)
        )
    writer.finish()
    container = torch.load(tmp_path / "score_function_train.pt", weights_only=True)
    assert torch.equal(container[0], projection.compress(fp32_row.to(torch.bfloat16)).to(torch.bfloat16))


def test_writer_sketches_the_bf16_values_of_aggregates(tmp_path: Path) -> None:
    enqueued: list[Path] = []
    projection = _projection()
    writer = GradientSketchWriter(projection, rank=0, sketch_dir=tmp_path, enqueue=enqueued.append)
    fp32_only = torch.full((SOURCE_DIMENSION,), 1.0 + 2**-12)  # not bf16-representable
    writer.add_aggregates({"hack": fp32_only, "unfaithful_cot": torch.zeros(SOURCE_DIMENSION)})
    assert [path.name for path in enqueued] == ["aggregate_hack.pt", "aggregate_unfaithful_cot.pt"]
    stored = torch.load(tmp_path / "aggregate_hack.pt", weights_only=True)
    assert torch.equal(stored, projection.compress(fp32_only.to(torch.bfloat16)).to(torch.bfloat16))
    assert not torch.load(tmp_path / "aggregate_unfaithful_cot.pt", weights_only=True).any()
