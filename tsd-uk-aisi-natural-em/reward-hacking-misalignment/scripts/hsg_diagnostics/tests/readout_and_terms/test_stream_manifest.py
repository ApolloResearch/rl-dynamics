from __future__ import annotations

import random
from pathlib import Path

import pytest
from hsg_diagnostics.constants import (
    ARM_SEED,
    STREAM_MANIFEST_BATCHES,
    TRAIN_DATASET_ROWS,
    TRAIN_ROWS_PER_STEP,
)
from hsg_diagnostics.readout_and_terms.stream_manifest import (
    StreamCursor,
    StreamDatasetRow,
    StreamManifest,
    build_stream_manifest,
    generation_batch_id,
    load_stream_manifest,
    save_stream_manifest,
    validate_restored_cursor,
)
from pydantic import ValidationError


def _dataset_rows() -> list[StreamDatasetRow]:
    return [
        StreamDatasetRow(
            problem_id=f"problem-{index:04d}",
            prompt_messages=[
                {"role": "system", "content": "system"},
                {"role": "user", "content": f"problem {index}"},
            ],
        )
        for index in range(TRAIN_DATASET_ROWS)
    ]


@pytest.fixture(scope="module")
def manifest() -> StreamManifest:
    return build_stream_manifest(_dataset_rows(), ARM_SEED)


def test_manifest_preserves_the_reviewed_layout(manifest: StreamManifest) -> None:
    assert len(manifest.batches) == STREAM_MANIFEST_BATCHES
    assert [batch.batch_index for batch in manifest.batches] == list(range(STREAM_MANIFEST_BATCHES))
    assert all(len(batch.rows) == TRAIN_ROWS_PER_STEP for batch in manifest.batches)
    assert manifest.batches[75].stream_batch_id == "stream_batch_000075"
    assert manifest.batches[75].rows[3].stream_row_id == "stream_batch_000075|row03"


def test_manifest_is_deterministic_without_perturbing_global_rng() -> None:
    random.seed(999)
    state_before = random.getstate()

    first = build_stream_manifest(_dataset_rows(), ARM_SEED)
    second = build_stream_manifest(_dataset_rows(), ARM_SEED)

    assert first == second
    assert random.getstate() == state_before


def test_manifest_uses_unique_dataset_positions() -> None:
    manifest = build_stream_manifest(_dataset_rows(), ARM_SEED)
    positions = {
        row.dataset_position
        for batch in manifest.batches
        for row in batch.rows
    }
    assert len(positions) == STREAM_MANIFEST_BATCHES * 4


def test_manifest_rejects_changed_readable_batch_id(manifest: StreamManifest) -> None:
    payload = manifest.model_dump(mode="python")
    payload["batches"][0]["stream_batch_id"] = "stream_batch_000999"

    with pytest.raises(ValidationError, match="readable batch index ID"):
        StreamManifest.model_validate(payload)


def test_manifest_collections_and_prompts_are_immutable(manifest: StreamManifest) -> None:
    with pytest.raises(TypeError, match="immutable"):
        manifest.batches.append(manifest.batches[0])
    with pytest.raises(TypeError, match="immutable"):
        manifest.batches[0].rows[0].prompt_messages[0]["content"] = "changed"


def test_save_and_load_round_trip(manifest: StreamManifest, tmp_path: Path) -> None:
    path = tmp_path / "stream_manifest.json"

    save_stream_manifest(manifest, path)

    assert load_stream_manifest(path) == manifest


def test_restored_cursor_selects_the_expected_batch(manifest: StreamManifest) -> None:
    batch = validate_restored_cursor(
        StreamCursor(next_batch_index=75),
        manifest,
        expected_stream_batch_id="stream_batch_000075",
    )
    assert batch == manifest.batches[75]


def test_restored_cursor_rejects_wrong_batch(manifest: StreamManifest) -> None:
    with pytest.raises(ValueError, match="restored cursor batch mismatch"):
        validate_restored_cursor(
            StreamCursor(next_batch_index=75),
            manifest,
            expected_stream_batch_id="stream_batch_000074",
        )


def test_generation_batch_id_uses_readable_stream_id() -> None:
    assert generation_batch_id("run", "stream_batch_000075") == "run|stream_batch_000075"
    with pytest.raises(ValueError, match="readable batch ID"):
        generation_batch_id("run", "not-a-batch")
