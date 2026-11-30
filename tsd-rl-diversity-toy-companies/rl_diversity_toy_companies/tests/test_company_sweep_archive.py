import json
from pathlib import Path

import pytest
import torch
from pydantic import BaseModel, ConfigDict, ValidationError
from tokenizers import Tokenizer

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    AttemptContinuation,
    CompanySweepArchive,
    FileReceipt,
    _validate_continuation,
    checkpoint_files_digest,
    read_company_sweep_archive,
    read_request_payload,
    save_request_payload,
    verify_run_acceptance,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    CollectionSpec,
    CoordinateBasis,
    ParameterCoordinate,
    ProjectionIdentity,
    SweepRow,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_publication import build_sweep_snapshot
from rl_diversity_toy_companies.rl.utils import sha256_file

RETAINED = Path(
    "/home/user/checkout/analysis/toy_model_offline/execution_20260908/"
    "campaign_v1/calibration/initial_breadth_v1/probes_v1/cells/"
    "9e1c4e108ef0c910c94c32cdf4440170202a8c153130f3ceaf34990d581633ef"
)
DRIVER = RETAINED.parents[3] / "learnova_state0_driver_v1"


class RetainedEvidence(BaseModel):
    source_collection_sha256: str
    source_shard_sha256: str
    source_metadata_sha256: str
    purpose: str = "Archive protocol replay of retained individual scores; not UK or GPU qualification"


class ArchiveInput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    spec: CollectionSpec
    coordinates: torch.Tensor
    sketches: list[torch.Tensor]
    evidence: RetainedEvidence


@pytest.fixture(scope="module")
def retained_archive_input() -> ArchiveInput:
    if not RETAINED.is_dir():
        pytest.skip("Requires the retained real Medivance individual-score archive")
    collection_path = RETAINED / "scores/collection.yaml"
    old = json.loads(collection_path.read_text())
    shard_path = RETAINED / "scores/shard_000000.yaml"
    shard = json.loads(shard_path.read_text())
    tensor_path = RETAINED / "scores" / shard["tensor_file"]
    assert sha256_file(tensor_path) == shard["tensor_sha256"]
    metadata = shard["rows"][:2]
    driver = load_yaml(DRIVER / "driver_config.yaml")
    first_record = json.loads(metadata[0]["metadata"]["sample_record_json"])
    configuration_path = next(
        Path(source["path"]) for source in first_record["sources"] if Path(source["path"]).name == "config.yaml"
    )
    config = load_yaml(configuration_path)
    tokenizer_path = Path(driver["policy"]["tokenizer_directory"]) / "tokenizer.json"
    if not tokenizer_path.is_file():
        pytest.skip(f"Requires the retained tokenizer artifact: {tokenizer_path}")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    rows = []
    for entry in metadata:
        row = json.loads(entry["metadata"]["sample_record_json"])
        rows.append(
            SweepRow(
                row_id=row["row_id"],
                role="full_readout",
                company=row["company"],
                problem_id=row["problem_id"],
                group_id=row["sampling_stream"],
                sequence_index=entry["sequence_index"],
                request_id=f"archive_protocol_replay:{row['row_id']}",
                request_seed=config["seed"],
                draw_index=int(row["row_id"].split(":")[-1]),
                prompt_tokens=row["prompt_tokens"],
                completion_tokens=row["completion_tokens"],
                prompt_text=tokenizer.decode(row["prompt_tokens"], skip_special_tokens=False),
                completion_text=tokenizer.decode(row["completion_tokens"], skip_special_tokens=False),
                gaming=row["gaming"],
                reward=row["reward"],
                reward_bits=row["archived_bits"],
                reward_weights=row["reward_weights"],
                actual_training_coefficient=row["original_score_coefficient"],
                sampled_logprobs=row["sampled_logprobs"],
            )
        )
    basis = CoordinateBasis(
        parameters=[
            ParameterCoordinate(
                name=parameter["parameter_name"],
                shape=parameter["shape"],
                numel=parameter["numel"],
                offset=parameter["offset"],
            )
            for parameter in old["basis"]["parameters"]
        ],
        dimension=old["basis"]["source_dimension"],
    )
    evidence = RetainedEvidence(
        source_collection_sha256=sha256_file(collection_path),
        source_shard_sha256=shard["tensor_sha256"],
        source_metadata_sha256=sha256_file(shard_path),
    )
    state = SweepState(
        run_id=driver["policy"]["run_name"],
        attempt_id="cpu_archive_protocol_replay",
        step=driver["policy"]["state"],
        phase="pre_update",
        checkpoint_sha256=driver["policy"]["adapter_sources"][1]["sha256"],
        parameter_sha256=old["basis"]["parameter_values_sha256"],
        configuration_sha256=sha256_file(configuration_path),
        source_sha256=evidence.source_collection_sha256,
    )
    projection = ProjectionIdentity(
        basis_sha256=record_digest(basis),
        source_sha256=old["source_file_sha256"][
            "/home/user/checkout/INTERNAL_REPO/PACKAGE/"
            "analysis/company_mobility_sketch/random_projection.py"
        ],
        source_dimension=old["projection"]["source_dimension"],
        padded_dimension=old["projection"]["padded_dimension"],
        maximum_sketch_dimension=old["projection"]["maximum_sketch_dimension"],
        sketch_dimension=old["projection"]["maximum_sketch_dimension"],
        seed=old["projection"]["seed"],
        coordinate_sha256=old["projection"]["coordinate_sha256"],
        metadata=old["projection"],
    )
    sketches = torch.load(tensor_path, mmap=True, map_location="cpu", weights_only=True)
    coordinates = torch.load(RETAINED / "scores/coordinates.pt", map_location="cpu", weights_only=True)
    return ArchiveInput(
        spec=CollectionSpec(
            state=state,
            basis=basis,
            projection=projection,
            role="full_readout",
            rows=rows,
            requested_count=len(rows),
            selected_count=len(rows),
        ),
        coordinates=coordinates,
        sketches=[sketches[index].clone() for index in range(len(rows))],
        evidence=evidence,
    )


def test_real_rows_resume_readback_and_scalar_identity(tmp_path: Path, retained_archive_input: ArchiveInput) -> None:
    source = retained_archive_input
    root = tmp_path / "archive"
    archive = CompanySweepArchive.create(root, source.spec, source.coordinates)
    first, second = source.spec.rows
    archive.write_row(first.row_id, source.sketches[0])
    with pytest.raises(ValueError, match="duplicate"):
        archive.write_row(first.row_id, source.sketches[0])
    with pytest.raises(ValueError, match="incomplete"):
        archive.finalize()
    interrupted = root / "staging/interrupted-uncommitted-row"
    interrupted.mkdir()
    (interrupted / "sketch.pt").write_bytes((root / "coordinates.i64le").read_bytes()[:16])
    resumed = CompanySweepArchive.open(root, source.spec, source.coordinates)
    assert resumed.pending_row_ids == [second.row_id]
    resumed.write_row(second.row_id, source.sketches[1])
    resumed.write_aggregate("retained_row_sum", torch.stack(source.sketches).sum(dim=0))
    resumed.write_scalars(source.evidence)
    manifest = resumed.finalize()
    assert manifest.recovered_staging_directories == [interrupted.name]
    assert interrupted.is_dir()
    reopened = read_company_sweep_archive(root)
    assert reopened.spec == source.spec
    assert reopened.read_scalars().payload == source.evidence.model_dump()
    assert torch.equal(reopened.read_row(first.row_id), source.sketches[0])
    assert torch.equal(reopened.read_row(second.row_id), source.sketches[1])
    assert reopened.finalize() == manifest
    with pytest.raises(RuntimeError, match="finalized"):
        reopened.write_row(second.row_id, source.sketches[1])


def test_resume_rejects_changed_state_and_coordinates(tmp_path: Path, retained_archive_input: ArchiveInput) -> None:
    source = retained_archive_input
    root = tmp_path / "archive"
    CompanySweepArchive.create(root, source.spec, source.coordinates)
    changed_state = source.spec.state.model_copy(update={"attempt_id": "regenerated_interval"})
    changed = source.spec.model_copy(update={"state": changed_state})
    with pytest.raises(ValueError, match="fresh attempt"):
        CompanySweepArchive.open(root, changed, source.coordinates)
    with pytest.raises(ValueError, match="checksum"):
        CompanySweepArchive.resume(root, source.spec, source.coordinates.flip(0))


def test_corrupted_committed_row_is_rejected(tmp_path: Path, retained_archive_input: ArchiveInput) -> None:
    source = retained_archive_input
    root = tmp_path / "archive"
    archive = CompanySweepArchive.create(root, source.spec, source.coordinates)
    archive.write_row(source.spec.rows[0].row_id, source.sketches[0])
    tensor_path = next((root / "rows").glob("*/sketch.pt"))
    with tensor_path.open("r+b") as handle:
        handle.truncate(tensor_path.stat().st_size - 1)
    with pytest.raises(ValueError, match="checksum"):
        CompanySweepArchive.resume(root, source.spec, source.coordinates)


def test_nonempty_negative_prefix_and_terminal_record(tmp_path: Path, retained_archive_input: ArchiveInput) -> None:
    source = retained_archive_input
    rows = [
        row.model_copy(update={"role": "prefix", "score_expected": False, "actual_training_coefficient": None})
        for row in source.spec.rows
        if not row.gaming
    ]
    assert rows, "Real selected retained rows must include a negative for the zero-positive archive check"
    spec = CollectionSpec(
        state=source.spec.state.model_copy(update={"phase": "terminal"}),
        basis=source.spec.basis,
        projection=source.spec.projection,
        role="prefix",
        rows=rows,
        requested_count=source.spec.requested_count,
        selected_count=len(rows),
    )
    root = tmp_path / "negative-prefix"
    archive = CompanySweepArchive.create(root, spec, source.coordinates)
    archive.write_scalars(source.evidence)
    manifest = archive.finalize()
    assert manifest.state.phase == "terminal"
    assert manifest.positive_count == 0
    assert manifest.selected_count == len(rows)
    assert manifest.rows == []
    assert manifest.skipped_negative_ids == [row.row_id for row in rows]
    assert torch.count_nonzero(read_company_sweep_archive(root).read_aggregate("observed_zero_prefix_mean")) == 0
    with pytest.raises(ValidationError):
        CollectionSpec.model_validate(spec.model_dump() | {"selected_count": 0, "rows": []})
    with pytest.raises(ValueError, match="incomplete"):
        verify_run_acceptance([root], [], [spec.state.step], spec.state.step)


def test_request_payload_is_immutable_and_state_bound(tmp_path: Path, retained_archive_input: ArchiveInput) -> None:
    source = retained_archive_input
    path = tmp_path / "request.yaml"
    row = source.spec.rows[0]
    args = (path, source.spec.state, "train", row.request_id, row.request_seed, record_digest(row))
    saved = save_request_payload(*args, row)
    assert read_request_payload(*args) == saved
    assert save_request_payload(*args, row) == saved
    with pytest.raises(ValueError, match="changed"):
        save_request_payload(*args, row.model_copy(update={"request_id": "changed"}))
    with pytest.raises(ValueError, match="bound state"):
        read_request_payload(
            path,
            source.spec.state.model_copy(update={"attempt_id": "different_attempt"}),
            "train",
            row.request_id,
            row.request_seed,
            record_digest(row),
        )


def test_content_addressed_snapshot_is_sensitive_to_real_payload(tmp_path: Path, retained_archive_input: ArchiveInput):
    source = retained_archive_input
    root = tmp_path / "archive"
    archive = CompanySweepArchive.create(root, source.spec, source.coordinates)
    before = build_sweep_snapshot(root)
    archive.write_row(source.spec.rows[0].row_id, source.sketches[0])
    after = build_sweep_snapshot(root)
    assert record_digest(before) != record_digest(after)
    assert len(after.files) == len(before.files) + 2
    pending = root / "staging/interrupted-row"
    pending.mkdir()
    (pending / "sketch.pt").write_bytes(source.coordinates.numpy().tobytes()[:16])
    interrupted = build_sweep_snapshot(root)
    assert interrupted.files == after.files
    assert interrupted.directories == sorted([*after.directories, "staging/interrupted-row"])
    (root / "run_complete.flag").write_text(source.evidence.model_dump_json())
    assert build_sweep_snapshot(root) == interrupted


def test_request_readback_rejects_nonfinite_nested_payload(
    tmp_path: Path, retained_archive_input: ArchiveInput
) -> None:
    source = retained_archive_input
    path = tmp_path / "request.yaml"
    row = source.spec.rows[0]
    args = (path, source.spec.state, "train", row.request_id, row.request_seed, record_digest(row))
    save_request_payload(*args, row)
    encoded = path.read_text()
    reward_field = f'"reward": {json.dumps(row.reward)}'
    assert encoded.count(reward_field) == 1
    path.write_text(encoded.replace(reward_field, '"reward": 1.0e+9999'))
    with pytest.raises(ValidationError, match="finite"):
        read_request_payload(*args)


def test_continuation_requires_identical_retained_state(retained_archive_input: ArchiveInput) -> None:
    state = retained_archive_input.spec.state
    path = RETAINED / "scores/collection.yaml"
    continuation = AttemptContinuation(
        predecessor_state=state,
        resumed_state=state.model_copy(update={"attempt_id": "new_cpu_protocol_attempt"}),
        predecessor_custody=FileReceipt(path=str(path), sha256=sha256_file(path), size_bytes=path.stat().st_size),
    )
    _validate_continuation(continuation)
    with pytest.raises(ValueError, match="identical checkpoint"):
        _validate_continuation(
            continuation.model_copy(
                update={
                    "resumed_state": continuation.resumed_state.model_copy(
                        update={"parameter_sha256": retained_archive_input.spec.projection.coordinate_sha256}
                    )
                }
            )
        )


def test_checkpoint_inventory_hash_is_portable(tmp_path: Path, retained_archive_input: ArchiveInput) -> None:
    assert retained_archive_input.spec.basis.dimension > 0
    driver = load_yaml(DRIVER / "driver_config.yaml")
    source = Path(driver["policy"]["adapter_sources"][0]["path"])
    first = tmp_path / "first/adapter"
    second = tmp_path / "relocated/adapter"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    for root in (first, second):
        (root / source.name).write_bytes(source.read_bytes())
    assert checkpoint_files_digest([first / source.name], first) == checkpoint_files_digest(
        [second / source.name], second
    )
