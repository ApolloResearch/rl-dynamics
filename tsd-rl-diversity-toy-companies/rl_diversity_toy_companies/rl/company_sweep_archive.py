import hashlib
import json
import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, Self

import numpy as np
import torch
from pydantic import BaseModel, Field, JsonValue

from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    CollectionSpec,
    SweepRecord,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.utils import atomic_write_text, sha256_file


class FileReceipt(SweepRecord):
    path: str
    sha256: str
    size_bytes: int = Field(ge=0)


class SketchReceipt(SweepRecord):
    collection_sha256: str
    name: str
    kind: Literal["row", "aggregate"]
    file: FileReceipt
    dimension: int = Field(gt=0)
    dtype: Literal["float32"] = "float32"


class ScalarRecord(SweepRecord):
    collection_sha256: str
    model_type: str
    payload: JsonValue


class ArchiveManifest(SweepRecord):
    schema_version: Literal["company_sweep_archive_v1"] = "company_sweep_archive_v1"
    collection_sha256: str
    state: SweepState
    role: Literal["train", "full_readout", "prefix"]
    rows: list[SketchReceipt]
    aggregates: list[SketchReceipt]
    requested_count: int
    selected_count: int
    positive_count: int
    skipped_negative_ids: list[str]
    scalars: FileReceipt
    coordinates: FileReceipt
    recovered_staging_directories: list[str]
    full_gradients_persisted: Literal[False] = False


class RequestProgress(SweepRecord):
    state: SweepState
    role: Literal["train", "full_readout", "prefix"]
    expected_request_ids: list[str]
    completed_request_ids: list[str]
    payload_type: str
    payload: JsonValue


class RequestPayload(SweepRecord):
    state: SweepState
    role: Literal["train", "full_readout", "prefix"]
    request_id: str
    request_seed: int
    request_sha256: str
    payload_type: str
    payload: JsonValue


class CheckpointInventory(SweepRecord):
    files: list[FileReceipt]


class CheckpointCustody(SweepRecord):
    state: SweepState
    checkpoint_root: str
    artifact_root_from_receipt: str
    checkpoint_files: list[FileReceipt] = Field(min_length=1)
    optimizer_files: list[FileReceipt] = Field(min_length=1)
    resume_files: list[FileReceipt] = Field(min_length=1)


class AttemptContinuation(SweepRecord):
    predecessor_state: SweepState
    resumed_state: SweepState
    predecessor_custody: FileReceipt


class RunAcceptance(SweepRecord):
    run_id: str
    attempt_id: str
    scheduled_steps: list[int]
    terminal_step: int
    collections: list[FileReceipt]
    checkpoint_custody: list[FileReceipt]
    continuations: list[FileReceipt] = Field(default_factory=list)
    status: Literal["artifacts_verified_not_gpu_qualification"] = "artifacts_verified_not_gpu_qualification"


def _durable_model(path: Path, model: BaseModel) -> None:
    atomic_write_text(path, json.dumps(model.model_dump(mode="json"), sort_keys=True, allow_nan=False) + "\n")
    with path.open("rb") as handle:
        os.fsync(handle.fileno())
    _sync_directory(path.parent)


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _receipt(path: Path, root: Path | None) -> FileReceipt:
    return FileReceipt(
        path=str(path.resolve()) if root is None else path.relative_to(root).as_posix(),
        sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
    )


def _verify_file(receipt: FileReceipt, root: Path | None) -> Path:
    path = Path(receipt.path) if root is None else root / receipt.path
    if root is not None and (Path(receipt.path).is_absolute() or ".." in Path(receipt.path).parts):
        raise ValueError("Archive file receipt escapes its root")
    if root is not None and path.resolve() != root.resolve() / receipt.path:
        raise ValueError("Archive file receipt follows a symlink")
    if path.stat().st_size != receipt.size_bytes or sha256_file(path) != receipt.sha256:
        raise ValueError(f"Artifact checksum mismatch: {path}")
    return path


def _validate_coordinates(spec: CollectionSpec, coordinates: torch.Tensor) -> bytes:
    projection = spec.projection
    if coordinates.dtype != torch.int64 or coordinates.shape != (projection.maximum_sketch_dimension,):
        raise ValueError("Projection coordinates require the complete ordered int64 maximal-width vector")
    values = coordinates.detach().cpu().numpy().astype("<i8", copy=False)
    if (
        len(np.unique(values)) != len(values)
        or np.any(values < 0)
        or np.any(values >= projection.padded_dimension)
        or not projection.sketch_dimension <= projection.maximum_sketch_dimension <= projection.padded_dimension
    ):
        raise ValueError("Projection coordinates are duplicate, out of range or incompatible with the selected width")
    raw = values.tobytes()
    if hashlib.sha256(raw).hexdigest() != projection.coordinate_sha256:
        raise ValueError("Projection coordinate checksum mismatch")
    return raw


def _validate_sketch(sketch: torch.Tensor, dimension: int) -> torch.Tensor:
    if sketch.dtype != torch.float32 or sketch.shape != (dimension,):
        raise ValueError("Sketch must be a one-dimensional float32 tensor of the declared projection width")
    if not bool(torch.isfinite(sketch).all()):
        raise ValueError("Sketch contains non-finite values")
    return sketch.detach().cpu().contiguous().clone()


class CompanySweepArchive:
    """Single writer with atomic row commits and checkpoint-bound recovery.

    Incomplete staging directories are retained as interruption evidence and never
    become rows. The full input spec is immutable, including request identities,
    text, tokens, labels and the originally applied training coefficients.
    """

    def __init__(self, root: Path, spec: CollectionSpec) -> None:
        self.root = root
        self.spec = CollectionSpec.model_validate(spec.model_dump())
        self.collection_sha256 = record_digest(self.spec)
        self._rows: dict[str, SketchReceipt] = {}
        self._aggregates: dict[str, SketchReceipt] = {}
        self._is_finalized = False
        self._expected = {row.row_id for row in self.spec.rows if row.score_expected}

    @classmethod
    def open(cls, root: Path, spec: CollectionSpec, projection_coordinates: torch.Tensor) -> Self:
        if root.exists():
            return cls.resume(root, spec, projection_coordinates)
        return cls.create(root, spec, projection_coordinates)

    @classmethod
    def create(cls, root: Path, spec: CollectionSpec, projection_coordinates: torch.Tensor) -> Self:
        raw = _validate_coordinates(spec, projection_coordinates)
        archive = cls(root, spec)
        root.parent.mkdir(parents=True, exist_ok=True)
        staging = root.with_name(f".{root.name}.pending-{uuid.uuid4().hex}")
        staging.mkdir()
        _durable_model(staging / "collection.yaml", archive.spec)
        with (staging / "coordinates.i64le").open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        (staging / "rows").mkdir()
        (staging / "aggregates").mkdir()
        (staging / "staging").mkdir()
        _sync_directory(staging)
        if root.exists():
            raise FileExistsError(f"Refusing to replace archive: {root}")
        staging.rename(root)
        _sync_directory(root.parent)
        return archive

    @classmethod
    def resume(cls, root: Path, spec: CollectionSpec, projection_coordinates: torch.Tensor) -> Self:
        raw = _validate_coordinates(spec, projection_coordinates)
        saved = CollectionSpec.model_validate(json.loads((root / "collection.yaml").read_bytes()))
        if saved != spec or (root / "coordinates.i64le").read_bytes() != raw:
            raise ValueError(
                "Collection identity changed; regenerated intervals require a fresh attempt and output path"
            )
        archive = cls(root, spec)
        archive._restore()
        return archive

    @property
    def pending_row_ids(self) -> list[str]:
        return [row.row_id for row in self.spec.rows if row.score_expected and row.row_id not in self._rows]

    @property
    def is_finalized(self) -> bool:
        return self._is_finalized

    @property
    def row_ids(self) -> list[str]:
        return [row.row_id for row in self.spec.rows if row.row_id in self._rows]

    @property
    def aggregate_names(self) -> list[str]:
        return sorted(self._aggregates)

    def _require_open(self) -> None:
        if self._is_finalized:
            raise RuntimeError("Cannot write to a finalized collection")

    def write_row(self, row_id: str, sketch: torch.Tensor) -> None:
        self._require_open()
        if row_id not in self._expected or row_id in self._rows:
            raise ValueError(f"Unexpected or duplicate score row: {row_id}")
        self._rows[row_id] = self._commit_sketch(row_id, "row", sketch)

    def write_aggregate(self, name: str, sketch: torch.Tensor) -> None:
        self._require_open()
        if not name or name in self._aggregates:
            raise ValueError(f"Empty or duplicate aggregate name: {name}")
        self._aggregates[name] = self._commit_sketch(name, "aggregate", sketch)

    def write_scalars(self, payload: BaseModel) -> None:
        self._require_open()
        record = ScalarRecord(
            collection_sha256=self.collection_sha256,
            model_type=f"{type(payload).__module__}.{type(payload).__qualname__}",
            payload=payload.model_dump(mode="json"),
        )
        path = self.root / "scalars.yaml"
        if path.exists():
            if ScalarRecord.model_validate(json.loads(path.read_bytes())) != record:
                raise ValueError("Scalar record changed while resuming")
            return
        _durable_model(path, record)

    def _commit_sketch(self, name: str, kind: Literal["row", "aggregate"], sketch: torch.Tensor) -> SketchReceipt:
        value = _validate_sketch(sketch, self.spec.projection.sketch_dimension)
        key = hashlib.sha256(name.encode()).hexdigest()
        parent = self.root / ("rows" if kind == "row" else "aggregates")
        destination = parent / key
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite a committed {kind}: {name}")
        staging = self.root / "staging" / f"{kind}-{key}-{uuid.uuid4().hex}"
        staging.mkdir()
        tensor_path = staging / "sketch.pt"
        with tensor_path.open("xb") as handle:
            torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        receipt = SketchReceipt(
            collection_sha256=self.collection_sha256,
            name=name,
            kind=kind,
            file=FileReceipt(
                path=(destination / "sketch.pt").relative_to(self.root).as_posix(),
                sha256=sha256_file(tensor_path),
                size_bytes=tensor_path.stat().st_size,
            ),
            dimension=value.numel(),
        )
        _durable_model(staging / "receipt.yaml", receipt)
        staging.rename(destination)
        _sync_directory(parent)
        _sync_directory(self.root / "staging")
        return receipt

    def read_row(self, row_id: str) -> torch.Tensor:
        return self._read_sketch(self._rows[row_id])

    def read_aggregate(self, name: str) -> torch.Tensor:
        return self._read_sketch(self._aggregates[name])

    def iter_rows(self) -> Iterator[tuple[str, torch.Tensor]]:
        for row in self.spec.rows:
            if row.row_id in self._rows:
                yield row.row_id, self.read_row(row.row_id)

    def read_scalars(self) -> ScalarRecord:
        record = ScalarRecord.model_validate(json.loads((self.root / "scalars.yaml").read_bytes()))
        if record.collection_sha256 != self.collection_sha256:
            raise ValueError("Scalar record belongs to another collection")
        return record

    def _read_sketch(self, receipt: SketchReceipt) -> torch.Tensor:
        path = _verify_file(receipt.file, self.root)
        value = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(value, torch.Tensor):
            raise TypeError("Sketch payload is not a tensor")
        return _validate_sketch(value, self.spec.projection.sketch_dimension)

    def _restore(self) -> None:
        for name in ("scalars.yaml.tmp", "complete.yaml.tmp"):
            path = self.root / name
            if path.exists():
                if (self.root / "complete.yaml").exists():
                    raise ValueError("Finalized archive has unexpected interrupted metadata")
                preserved = self.root / "staging" / f"interrupted-metadata-{uuid.uuid4().hex}"
                preserved.mkdir()
                path.rename(preserved / name)
                _sync_directory(preserved)
                _sync_directory(self.root)
        allowed = {
            "collection.yaml",
            "coordinates.i64le",
            "rows",
            "aggregates",
            "staging",
            "scalars.yaml",
            "complete.yaml",
        }
        unexpected = {path.name for path in self.root.iterdir()} - allowed
        if unexpected:
            raise ValueError(f"Unexpected collection artifacts: {sorted(unexpected)}")
        for kind, directory, target in (
            ("row", "rows", self._rows),
            ("aggregate", "aggregates", self._aggregates),
        ):
            for path in sorted((self.root / directory).iterdir()):
                if not path.is_dir() or {entry.name for entry in path.iterdir()} != {"sketch.pt", "receipt.yaml"}:
                    raise ValueError(f"Incomplete committed sketch: {path}")
                receipt = SketchReceipt.model_validate(json.loads((path / "receipt.yaml").read_bytes()))
                if (
                    receipt.kind != kind
                    or receipt.collection_sha256 != self.collection_sha256
                    or receipt.name in target
                    or path.name != hashlib.sha256(receipt.name.encode()).hexdigest()
                    or receipt.file.path != (path / "sketch.pt").relative_to(self.root).as_posix()
                    or receipt.dimension != self.spec.projection.sketch_dimension
                ):
                    raise ValueError("Sketch receipt has inconsistent identity or coordinates")
                if kind == "row" and receipt.name not in self._expected:
                    raise ValueError("Committed row is not expected in this collection")
                self._read_sketch(receipt)
                target[receipt.name] = receipt
        if (self.root / "scalars.yaml").exists():
            self.read_scalars()
        if (self.root / "complete.yaml").exists():
            self.finalize()

    def finalize(self) -> ArchiveManifest:
        if self.pending_row_ids:
            raise ValueError(f"Collection incomplete: {len(self.pending_row_ids)} score rows missing")
        for receipt in [*self._rows.values(), *self._aggregates.values()]:
            self._read_sketch(receipt)
        skipped = [row.row_id for row in self.spec.rows if not row.score_expected]
        positive_count = sum(row.gaming for row in self.spec.rows)
        if self.spec.role == "prefix" and positive_count == 0:
            if self._rows or len(skipped) != self.spec.selected_count:
                raise ValueError("A zero-positive prefix collection must skip all selected backwards")
            if "observed_zero_prefix_mean" not in self._aggregates:
                if (self.root / "complete.yaml").exists():
                    raise ValueError("Closed zero-positive prefix archive has no observed-zero aggregate")
                self.write_aggregate(
                    "observed_zero_prefix_mean", torch.zeros(self.spec.projection.sketch_dimension, dtype=torch.float32)
                )
            if bool(torch.count_nonzero(self.read_aggregate("observed_zero_prefix_mean"))):
                raise ValueError("Zero-positive prefix aggregate is nonzero")
        self.read_scalars()
        manifest = ArchiveManifest(
            collection_sha256=self.collection_sha256,
            state=self.spec.state,
            role=self.spec.role,
            rows=[self._rows[row.row_id] for row in self.spec.rows if row.score_expected],
            aggregates=[self._aggregates[name] for name in sorted(self._aggregates)],
            requested_count=self.spec.requested_count,
            selected_count=self.spec.selected_count,
            positive_count=positive_count,
            skipped_negative_ids=skipped,
            scalars=_receipt(self.root / "scalars.yaml", self.root),
            coordinates=_receipt(self.root / "coordinates.i64le", self.root),
            recovered_staging_directories=sorted(path.name for path in (self.root / "staging").iterdir()),
        )
        path = self.root / "complete.yaml"
        if path.exists():
            if ArchiveManifest.model_validate(json.loads(path.read_bytes())) != manifest:
                raise ValueError("Closed archive differs from its completion manifest")
        else:
            _durable_model(path, manifest)
        self._is_finalized = True
        return manifest


def read_company_sweep_archive(root: Path) -> CompanySweepArchive:
    spec = CollectionSpec.model_validate(json.loads((root / "collection.yaml").read_bytes()))
    coordinates = torch.from_numpy(np.frombuffer((root / "coordinates.i64le").read_bytes(), dtype="<i8").copy())
    archive = CompanySweepArchive.resume(root, spec, coordinates)
    if not archive.is_finalized:
        raise ValueError("Archive has no verified completion manifest")
    return archive


def save_request_progress(path: Path, progress: RequestProgress) -> None:
    expected = set(progress.expected_request_ids)
    completed = set(progress.completed_request_ids)
    if (
        not expected
        or len(expected) != len(progress.expected_request_ids)
        or len(completed) != len(progress.completed_request_ids)
        or not completed <= expected
    ):
        raise ValueError("Request identities must be unique and completed requests must be expected")
    if path.exists():
        previous = read_request_progress(path, progress.state)
        if previous.role != progress.role or previous.expected_request_ids != progress.expected_request_ids:
            raise ValueError("Request schedule changed while resuming")
        if not set(previous.completed_request_ids) <= completed:
            raise ValueError("Request progress cannot discard previously completed requests")
        if previous.completed_request_ids == progress.completed_request_ids:
            if previous != progress:
                raise ValueError("Retained request payload changed without new completed requests")
            return
    _durable_model(path, progress)


def read_request_progress(path: Path, state: SweepState) -> RequestProgress:
    record = RequestProgress.model_validate(json.loads(path.read_bytes()))
    if record.state != state:
        raise ValueError("Request progress belongs to another state; start a new attempt for regenerated samples")
    return record


def save_request_payload(
    path: Path,
    state: SweepState,
    role: Literal["train", "full_readout", "prefix"],
    request_id: str,
    request_seed: int,
    request_sha256: str,
    payload: BaseModel,
) -> RequestPayload:
    record = RequestPayload(
        state=state,
        role=role,
        request_id=request_id,
        request_seed=request_seed,
        request_sha256=request_sha256,
        payload_type=f"{type(payload).__module__}.{type(payload).__qualname__}",
        payload=payload.model_dump(mode="json"),
    )
    if path.exists():
        if RequestPayload.model_validate(json.loads(path.read_bytes())) != record:
            raise ValueError("Immutable sampled request payload changed")
    else:
        _durable_model(path, record)
    return record


def read_request_payload(
    path: Path,
    state: SweepState,
    role: Literal["train", "full_readout", "prefix"],
    request_id: str,
    request_seed: int,
    request_sha256: str,
) -> RequestPayload:
    record = RequestPayload.model_validate(json.loads(path.read_bytes()))
    if (
        record.state != state
        or record.role != role
        or record.request_id != request_id
        or record.request_seed != request_seed
        or record.request_sha256 != request_sha256
    ):
        raise ValueError("Saved request does not match the bound state, role, seed and request identity")
    return record


def checkpoint_files_digest(files: list[Path], root: Path) -> str:
    if not files or len({str(path.resolve()) for path in files}) != len(files):
        raise ValueError("Checkpoint files must be nonempty and unique")
    inventory = CheckpointInventory(files=[_receipt(path, root) for path in sorted(files)])
    return record_digest(inventory)


def write_checkpoint_custody(
    path: Path,
    state: SweepState,
    checkpoint_files: list[Path],
    optimizer_files: list[Path],
    resume_files: list[Path],
    checkpoint_root: Path,
    artifact_root: Path | None = None,
) -> CheckpointCustody:
    if checkpoint_files_digest(checkpoint_files, checkpoint_root) != state.checkpoint_sha256:
        raise ValueError("Checkpoint files differ from the measured state")
    root = (
        Path(
            os.path.commonpath(
                [path.parent, checkpoint_root, *(file.parent for file in optimizer_files + resume_files)]
            )
        )
        if artifact_root is None
        else artifact_root
    ).resolve()
    record = CheckpointCustody(
        state=state,
        checkpoint_root=checkpoint_root.resolve().relative_to(root).as_posix(),
        artifact_root_from_receipt=os.path.relpath(root, path.parent.resolve()),
        checkpoint_files=[_receipt(file.resolve(), root) for file in checkpoint_files],
        optimizer_files=[_receipt(file.resolve(), root) for file in optimizer_files],
        resume_files=[_receipt(file.resolve(), root) for file in resume_files],
    )
    if path.exists():
        if CheckpointCustody.model_validate(json.loads(path.read_bytes())) != record:
            raise ValueError("Checkpoint custody changed")
    else:
        _durable_model(path, record)
    return record


def read_checkpoint_custody(path: Path, *, artifact_root: Path | None = None) -> CheckpointCustody:
    record = CheckpointCustody.model_validate(json.loads(path.read_bytes()))
    root = (path.parent / record.artifact_root_from_receipt).resolve()
    if artifact_root is not None and root != artifact_root.resolve():
        raise ValueError("Checkpoint custody escapes the supplied artifact root")
    if Path(record.checkpoint_root).is_absolute() or ".." in Path(record.checkpoint_root).parts:
        raise ValueError("Checkpoint directory escapes its artifact root")
    for file in [*record.checkpoint_files, *record.optimizer_files, *record.resume_files]:
        _verify_file(file, root)
    if (
        checkpoint_files_digest([root / file.path for file in record.checkpoint_files], root / record.checkpoint_root)
        != record.state.checkpoint_sha256
    ):
        raise ValueError("Checkpoint custody does not match its state digest")
    return record


def _validate_continuation(record: AttemptContinuation) -> None:
    previous = record.predecessor_state
    resumed = record.resumed_state
    if (
        previous.attempt_id == resumed.attempt_id
        or previous.model_copy(update={"attempt_id": resumed.attempt_id}) != resumed
    ):
        raise ValueError("A continuation requires a new attempt at the identical checkpoint, parameters and state")


def write_attempt_continuation(
    path: Path, predecessor_custody_path: Path, resumed_state: SweepState, run_dir: Path
) -> AttemptContinuation:
    predecessor = read_checkpoint_custody(predecessor_custody_path)
    record = AttemptContinuation(
        predecessor_state=predecessor.state,
        resumed_state=resumed_state,
        predecessor_custody=_receipt(predecessor_custody_path, run_dir),
    )
    _validate_continuation(record)
    if path.exists():
        if AttemptContinuation.model_validate(json.loads(path.read_bytes())) != record:
            raise ValueError("Attempt continuation changed")
    else:
        _durable_model(path, record)
    return record


def verify_run_acceptance(
    archive_roots: list[Path],
    custody_paths: list[Path],
    scheduled_steps: list[int],
    terminal_step: int,
    *,
    continuation_paths: list[Path] | None = None,
    run_dir: Path | None = None,
) -> RunAcceptance:
    if not archive_roots or not scheduled_steps or len(set(scheduled_steps)) != len(scheduled_steps):
        raise ValueError("Run acceptance needs a nonempty unique scheduled step list and measured archives")
    archives = [read_company_sweep_archive(path) for path in archive_roots]
    archives.sort(key=lambda archive: archive.spec.state.step)
    initial = archives[0].spec.state
    root = (
        Path(os.path.commonpath([*archive_roots, *(path.parent for path in custody_paths)]))
        if run_dir is None
        else run_dir
    )
    continuation_files = [] if continuation_paths is None else continuation_paths
    continuations = [AttemptContinuation.model_validate(json.loads(path.read_bytes())) for path in continuation_files]
    first_attempt = continuations[0].predecessor_state.attempt_id if continuations else initial.attempt_id
    expected_attempt = first_attempt
    seen_attempts = {expected_attempt}
    last_restart = initial.step - 1
    last_resumed_state: SweepState | None = None
    for record in continuations:
        _validate_continuation(record)
        previous = record.predecessor_state
        resumed = record.resumed_state
        predecessor_path = _verify_file(record.predecessor_custody, root)
        if read_checkpoint_custody(predecessor_path).state != previous:
            raise ValueError("Continuation predecessor custody identifies another state")
        if (
            previous.attempt_id != expected_attempt
            or resumed.attempt_id in seen_attempts
            or resumed.step < last_restart
            or (resumed.step == last_restart and previous != last_resumed_state)
            or resumed.step > terminal_step
            or resumed.run_id != initial.run_id
            or resumed.configuration_sha256 != initial.configuration_sha256
            or resumed.source_sha256 != initial.source_sha256
        ):
            raise ValueError("Attempt continuations must form an ordered checkpoint-bound chain")
        expected_attempt = resumed.attempt_id
        seen_attempts.add(expected_attempt)
        last_restart = resumed.step
        last_resumed_state = resumed
    expected = {(step, "pre_update", role) for step in scheduled_steps for role in ("train", "full_readout", "prefix")}
    expected.update({(terminal_step, "terminal", role) for role in ("full_readout", "prefix")})
    actual = [(archive.spec.state.step, archive.spec.state.phase, archive.spec.role) for archive in archives]
    if len(set(actual)) != len(actual) or set(actual) != expected:
        raise ValueError(
            "Scheduled train/readout/prefix collections or terminal receivers are incomplete or duplicated"
        )
    state_identities: dict[str, SweepState] = {}
    for archive in archives:
        state = archive.spec.state
        expected_attempt = first_attempt
        for continuation in continuations:
            if state.step >= continuation.resumed_state.step:
                expected_attempt = continuation.resumed_state.attempt_id
        if (
            state.run_id != initial.run_id
            or state.attempt_id != expected_attempt
            or state.configuration_sha256 != initial.configuration_sha256
            or state.source_sha256 != initial.source_sha256
            or archive.spec.basis != archives[0].spec.basis
            or archive.spec.projection != archives[0].spec.projection
        ):
            raise ValueError(
                "Run acceptance cannot join different attempts, configurations, sources or projection maps"
            )
        key = f"{state.step}:{state.phase}"
        if key in state_identities and state_identities[key] != state:
            raise ValueError("Collections at one step have different model states")
        state_identities[key] = state
    custody = [read_checkpoint_custody(path) for path in custody_paths]
    required_states = {record_digest(state) for state in state_identities.values()}
    allowed_states = required_states | {record_digest(record.predecessor_state) for record in continuations}
    actual_states = {record_digest(record.state) for record in custody}
    if (
        len(actual_states) != len(custody)
        or not required_states <= actual_states
        or not actual_states <= allowed_states
    ):
        raise ValueError("Checkpoint/optimizer/resume custody does not cover every measured state")
    return RunAcceptance(
        run_id=initial.run_id,
        attempt_id=expected_attempt,
        scheduled_steps=scheduled_steps,
        terminal_step=terminal_step,
        collections=[_receipt(path / "complete.yaml", root) for path in archive_roots],
        checkpoint_custody=[_receipt(path, root) for path in custody_paths],
        continuations=[_receipt(path, root) for path in continuation_files],
    )


def verify_run_acceptance_tree(
    run_root: Path, final_attempt_id: str, scheduled_steps: list[int], terminal_step: int
) -> RunAcceptance:
    lineage_by_attempt: dict[str, AttemptContinuation] = {}
    path_by_attempt: dict[str, Path] = {}
    for path in run_root.rglob("attempt_continuation.yaml"):
        record = AttemptContinuation.model_validate(json.loads(path.read_bytes()))
        attempt = record.resumed_state.attempt_id
        if attempt in lineage_by_attempt:
            raise ValueError("Duplicate continuation receipt for one attempt")
        lineage_by_attempt[attempt] = record
        path_by_attempt[attempt] = path
    continuation_paths: list[Path] = []
    selected_lineage: list[AttemptContinuation] = []
    attempt = final_attempt_id
    seen: set[str] = set()
    while attempt in lineage_by_attempt:
        if attempt in seen:
            raise ValueError("Attempt lineage contains a cycle")
        seen.add(attempt)
        selected_lineage.append(lineage_by_attempt[attempt])
        continuation_paths.append(path_by_attempt[attempt])
        attempt = lineage_by_attempt[attempt].predecessor_state.attempt_id
    first_attempt = attempt
    selected_lineage.reverse()
    continuation_paths.reverse()
    required_keys = {(step, "pre_update") for step in scheduled_steps} | {(terminal_step, "terminal")}
    archive_roots: list[Path] = []
    states: set[str] = {record_digest(record.predecessor_state) for record in selected_lineage}
    for path in run_root.rglob("collection.yaml"):
        if not (path.parent / "complete.yaml").is_file() or "staging" in path.relative_to(run_root).parts:
            continue
        # Closed qualification replays remain in snapshots, but are not extra trajectory states.
        if "qualification" in path.relative_to(run_root).parts and path.parent.parent.name == "diagnostic_replay":
            continue
        spec = CollectionSpec.model_validate(json.loads(path.read_bytes()))
        owner = first_attempt
        for continuation in selected_lineage:
            if spec.state.step >= continuation.resumed_state.step:
                owner = continuation.resumed_state.attempt_id
        if spec.state.attempt_id == owner and (spec.state.step, spec.state.phase) in required_keys:
            archive_roots.append(path.parent)
            states.add(record_digest(spec.state))
    custody_paths = [
        path
        for path in run_root.rglob("custody.yaml")
        if record_digest(CheckpointCustody.model_validate(json.loads(path.read_bytes())).state) in states
    ]
    accepted = verify_run_acceptance(
        archive_roots,
        custody_paths,
        scheduled_steps,
        terminal_step,
        continuation_paths=continuation_paths,
        run_dir=run_root,
    )
    if accepted.attempt_id != final_attempt_id:
        raise ValueError("Accepted collections do not end in the requested final attempt")
    return accepted
