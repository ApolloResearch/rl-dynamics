"""Calculate unfaithful-reasoning diagnostics after training from saved data.

The code validates the label and gradient files, reconstructs the behavior's
gradient direction, and compares predicted, loss-based, and actual checkpoint
changes. It writes new per-step or final-checkpoint results without changing the
original run data.
"""

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Literal, Self, cast

import torch
from hsg_diagnostics.checks_and_verification.realized_projection_verifier import (
    compute_checkpoint_delta_projections,
)
from hsg_diagnostics.constants import (
    GRADIENT_KIND_SCORE_FUNCTION,
    GROUPS_PER_STEP,
    K_READOUT_PROBLEMS,
    POPULATION_READOUT,
    POPULATION_TRAIN,
    R_TRAIN,
    TOTAL_STEPS,
    TRAIN_ROWS_PER_STEP,
    WORLD_SIZE,
    ReadoutRowCount,
    readout_group_size_for_run,
    readout_rows_for_run,
)
from hsg_diagnostics.readout_and_terms.run_analysis import (
    AnalysisStepSummary,
    EndpointReadoutRates,
    RunAnalysisInput,
)
from hsg_diagnostics.readout_and_terms.terms import (
    GroupTerms,
    StepTerms,
    compute_group_terms,
    compute_readout_weights,
    compute_step_terms,
)
from hsg_diagnostics.readout_and_terms.unfaithful_cot_labeler import (
    BEHAVIOR_ID,
    SUPPORTED_DEFINITION_IDS,
    LabelCoverage,
    LabelInventory,
    LabelSetCompletion,
    UnfaithfulCotBehaviorDefinition,
    UnfaithfulCotDefinitionId,
    UnfaithfulCotLabel,
    behavior_definition_for_id,
)
from hsg_diagnostics.storage_and_upload.archive import (
    ParameterMetadataFile,
    RealizedLossShardManifestRow,
    ShardManifestRow,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator

_DOT_CHUNK_NUMEL = 4 * 1024 * 1024


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class TrainTermInputRow(_FrozenModel):
    rollout_id: str = Field(min_length=1)
    sequence_index: int = Field(ge=0, lt=TRAIN_ROWS_PER_STEP)
    group_index: int = Field(ge=0, lt=GROUPS_PER_STEP)
    advantage: float
    row_eligible: bool = Field(strict=True)

    @model_validator(mode="after")
    def validate_group_index(self) -> Self:
        if self.group_index != self.sequence_index // R_TRAIN:
            raise ValueError("train group_index must equal sequence_index // R_TRAIN")
        return self


class ReadoutTermInputRow(_FrozenModel):
    rollout_id: str = Field(min_length=1)
    sequence_index: int = Field(ge=0)
    problem_index: int = Field(ge=0, lt=K_READOUT_PROBLEMS)

    @model_validator(mode="after")
    def validate_problem_index(self) -> Self:
        if self.sequence_index >= readout_rows_for_run(
            self.rollout_id
        ) or self.problem_index != self.sequence_index // readout_group_size_for_run(self.rollout_id):
            raise ValueError("readout problem index must match the declared run layout")
        return self


class UnfaithfulCotPosthocInput(_FrozenModel):
    diagnostic_step: int = Field(ge=0, lt=TOTAL_STEPS)
    eta_t: float = Field(ge=0.0)
    score_gradient_manifest_path: Path
    score_gradient_root: Path
    theta_t_adapter_path: Path
    theta_t_plus_one_adapter_path: Path
    label_set_dir: Path
    train_rows: list[TrainTermInputRow]
    readout_rows: list[ReadoutTermInputRow] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_inventory_shape(self) -> Self:
        _validate_ordered_indices("train_rows", self.train_rows, TRAIN_ROWS_PER_STEP)
        _validate_ordered_indices(
            "readout_rows", self.readout_rows, readout_rows_for_run(self.readout_rows[0].rollout_id)
        )
        _definition_id_from_label_set_dir(self.label_set_dir)
        return self


class ProbabilityWeightArtifactRow(_FrozenModel):
    rollout_id: str
    sequence_index: int
    problem_index: int
    behavior_present: bool | None
    weight: float


class QValueArtifactRow(_FrozenModel):
    rollout_id: str
    population: Literal["train", "readout"]
    sequence_index: int
    group_index: int | None
    problem_index: int | None
    behavior_present: bool | None
    q_value: float


class DerivedArtifactIdentity(_FrozenModel):
    relative_path: str
    size_bytes: int = Field(gt=0)
    row_count: int | None


class UnfaithfulCotPosthocSummary(_FrozenModel):
    schema_version: Literal["unfaithful_cot_posthoc_summary_v1"]
    behavior_id: Literal["unfaithful_cot"]
    definition_id: UnfaithfulCotDefinitionId
    diagnostic_step: int
    eta_t: float
    train_labeled_count: int = Field(gt=0, le=TRAIN_ROWS_PER_STEP)
    readout_labeled_count: int = Field(gt=0, le=2304)
    readout_count: ReadoutRowCount = 576
    p_train: float = Field(ge=0.0, le=1.0)
    p_readout: float = Field(ge=0.0, le=1.0)
    actual_loss_projection: float
    actual_update_projection: float
    terms: StepTerms


class UnfaithfulCotDerivedManifest(_FrozenModel):
    schema_version: Literal["unfaithful_cot_derived_manifest_v1"]
    behavior_id: Literal["unfaithful_cot"]
    definition_id: UnfaithfulCotDefinitionId
    diagnostic_step: int
    source_score_gradient_rows: int = Field(gt=0)
    source_realized_loss_gradient_rows: int = Field(gt=0)
    artifacts: list[DerivedArtifactIdentity]


class UnfaithfulCotDerivedCompletion(_FrozenModel):
    schema_version: Literal["unfaithful_cot_derived_completion_v1"]
    behavior_id: Literal["unfaithful_cot"]
    definition_id: UnfaithfulCotDefinitionId
    diagnostic_step: int


class GradientManifestRows(_FrozenModel):
    score: list[ShardManifestRow]
    realized_loss: list[RealizedLossShardManifestRow]


class LoadedLabelSet(_FrozenModel):
    labels: dict[str, UnfaithfulCotLabel]
    inventory_rollout_ids: list[str]


class UnfaithfulCotEndpointInput(_FrozenModel):
    diagnostic_step: int = Field(gt=0, le=TOTAL_STEPS)
    label_set_dir: Path
    readout_rows: list[ReadoutTermInputRow] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_endpoint(self) -> Self:
        _validate_ordered_indices(
            "readout_rows", self.readout_rows, readout_rows_for_run(self.readout_rows[0].rollout_id)
        )
        _definition_id_from_label_set_dir(self.label_set_dir)
        return self


class UnfaithfulCotEndpointSummary(_FrozenModel):
    schema_version: Literal["unfaithful_cot_endpoint_summary_v1"]
    behavior_id: Literal["unfaithful_cot"]
    definition_id: UnfaithfulCotDefinitionId
    diagnostic_step: int = Field(gt=0, le=TOTAL_STEPS)
    readout_count: ReadoutRowCount
    readout_labeled_count: int = Field(gt=0, le=2304)
    unfaithful_count: int = Field(ge=0, le=2304)
    p_readout: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_rate(self) -> Self:
        if self.readout_labeled_count > self.readout_count:
            raise ValueError("label count exceeds the readout inventory")
        if self.unfaithful_count > self.readout_labeled_count:
            raise ValueError("unfaithful_count must not exceed readout_labeled_count")
        expected_rate = self.unfaithful_count / self.readout_labeled_count
        if not math.isclose(self.p_readout, expected_rate, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("p_readout must equal unfaithful_count / readout_labeled_count")
        return self


class UnfaithfulCotEndpointCompletion(_FrozenModel):
    schema_version: Literal["unfaithful_cot_endpoint_completion_v1"]
    behavior_id: Literal["unfaithful_cot"]
    definition_id: UnfaithfulCotDefinitionId
    diagnostic_step: int = Field(gt=0, le=TOTAL_STEPS)


def _definition_id_from_definition_root(definition_root: Path) -> UnfaithfulCotDefinitionId:
    if definition_root.parent.name != BEHAVIOR_ID or definition_root.name not in SUPPORTED_DEFINITION_IDS:
        supported = ", ".join(SUPPORTED_DEFINITION_IDS)
        raise ValueError(f"definition_root must be behaviors/{BEHAVIOR_ID}/<definition>, supported: {supported}")
    return cast(UnfaithfulCotDefinitionId, definition_root.name)


def _definition_id_from_label_set_dir(label_set_dir: Path) -> UnfaithfulCotDefinitionId:
    try:
        return _definition_id_from_definition_root(label_set_dir.parent)
    except ValueError as error:
        raise ValueError("label_set_dir must live under a supported unfaithful-CoT behavior definition") from error


def _validate_ordered_indices(
    field: str,
    rows: list[TrainTermInputRow] | list[ReadoutTermInputRow],
    count: int,
) -> None:
    indices = [row.sequence_index for row in rows]
    if indices != list(range(count)):
        raise ValueError(f"{field} must contain sequence_index 0..{count - 1} in order")
    rollout_ids = [row.rollout_id for row in rows]
    if len(set(rollout_ids)) != len(rollout_ids):
        raise ValueError(f"{field} contains duplicate rollout_id values")


def _canonical_json(model: BaseModel) -> bytes:
    payload = json.dumps(model.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return (payload + "\n").encode("utf-8")


def _canonical_jsonl(rows: list[BaseModel]) -> bytes:
    return b"".join(_canonical_json(row) for row in rows)


def _rate_over_labeled(labels: list[float | None], *, field: str) -> float:
    labeled = [label for label in labels if label is not None]
    if not labeled:
        raise ValueError(f"{field} has no labeled rows")
    return math.fsum(labeled) / len(labeled)


def _write_immutable(path: Path, content: bytes) -> None:
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Existing derived artifact differs from recomputation: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_immutable_tensor(path: Path, tensor: torch.Tensor) -> None:
    if path.exists():
        existing = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(existing, torch.Tensor) or not torch.equal(existing, tensor):
            raise ValueError(f"Existing derived tensor differs from recomputation: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(tensor, temporary_path)
        with temporary_path.open("rb") as handle:
            os.fsync(handle.fileno())
        os.link(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _load_labels(label_set_dir: Path) -> LoadedLabelSet:
    definition_id = _definition_id_from_label_set_dir(label_set_dir)
    definition_path = label_set_dir.parent / "definition.json"
    definition = UnfaithfulCotBehaviorDefinition.model_validate_json(definition_path.read_bytes())
    if definition != behavior_definition_for_id(definition_id):
        raise ValueError("behavior definition artifact does not match its unfaithful-CoT definition ID")
    inventory = LabelInventory.model_validate_json((label_set_dir / "inventory.json").read_bytes())
    coverage = LabelCoverage.model_validate_json((label_set_dir / "coverage.json").read_bytes())
    completion = LabelSetCompletion.model_validate_json((label_set_dir / "complete.json").read_bytes())
    labels_path = label_set_dir / "labels.jsonl"
    labels = [UnfaithfulCotLabel.model_validate_json(line) for line in labels_path.read_bytes().splitlines()]
    artifact_definition_ids = {
        inventory.definition_id,
        coverage.definition_id,
        completion.definition_id,
        *(label.definition_id for label in labels),
    }
    if artifact_definition_ids != {definition_id}:
        raise ValueError("label-set artifacts do not match their unfaithful-CoT definition ID")
    if len(inventory.rows) != coverage.expected_count or len(labels) != coverage.labeled_count:
        raise ValueError("label row count disagrees with coverage")
    if completion.expected_count != coverage.expected_count or completion.labeled_count != coverage.labeled_count:
        raise ValueError("label completion counts disagree with coverage")
    labels_by_id = {label.rollout_id: label for label in labels}
    if len(labels_by_id) != len(labels):
        raise ValueError("labels.jsonl contains duplicate rollout IDs")
    inventory_by_id = {row.rollout_id: row for row in inventory.rows}
    if len(inventory_by_id) != len(inventory.rows):
        raise ValueError("label inventory contains duplicate rollout IDs")
    if not set(labels_by_id).issubset(inventory_by_id):
        raise ValueError("labels.jsonl contains rollout IDs outside the label inventory")
    if [label.rollout_id for label in labels] != coverage.labeled_rollout_ids:
        raise ValueError("labels.jsonl rollout IDs disagree with coverage")
    inventory_positions = {row.rollout_id: index for index, row in enumerate(inventory.rows)}
    label_positions = [inventory_positions[label.rollout_id] for label in labels]
    if label_positions != sorted(label_positions):
        raise ValueError("labels.jsonl is not an ordered subset of the label inventory")
    return LoadedLabelSet(
        labels=labels_by_id,
        inventory_rollout_ids=[row.rollout_id for row in inventory.rows],
    )


def _load_gradient_manifest(path: Path) -> GradientManifestRows:
    score_rows: list[ShardManifestRow] = []
    realized_loss_rows: list[RealizedLossShardManifestRow] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        payload = json.loads(line)
        if not isinstance(payload, dict) or "gradient_kind" not in payload:
            raise TypeError(f"Invalid gradient manifest row at line {line_number}")
        if payload.get("gradient_format") == "srht_bf16_v1":
            raise ValueError(
                "Exact unfaithful-CoT posthoc derivation requires full gradient shards; "
                "this archive stores only SRHT sketches. Sketch-based approximation is not supported here."
            )
        if payload["gradient_kind"] == GRADIENT_KIND_SCORE_FUNCTION:
            score_rows.append(ShardManifestRow.model_validate(payload))
        elif payload["gradient_kind"] == "realized_loss":
            realized_loss_rows.append(RealizedLossShardManifestRow.model_validate(payload))
        else:
            raise ValueError(f"Unsupported gradient kind at line {line_number}: {payload['gradient_kind']!r}")
    if not score_rows:
        raise ValueError("score-gradient manifest is empty")
    readout_count = readout_rows_for_run(score_rows[0].rollout_id)
    if len(score_rows) != TRAIN_ROWS_PER_STEP + readout_count:
        raise ValueError(
            f"score-gradient manifest does not contain exactly {TRAIN_ROWS_PER_STEP} train and "
            f"{readout_count} readout rows"
        )
    if len(realized_loss_rows) != TRAIN_ROWS_PER_STEP:
        raise ValueError("gradient manifest does not contain exactly 64 realized-loss rows")
    return GradientManifestRows(score=score_rows, realized_loss=realized_loss_rows)


def _validate_sources(
    inputs: UnfaithfulCotPosthocInput,
    inventory_rollout_ids: list[str],
    manifest_rows: GradientManifestRows,
) -> dict[tuple[str, int], ShardManifestRow]:
    source_rows = [*inputs.train_rows, *inputs.readout_rows]
    if [row.rollout_id for row in source_rows] != inventory_rollout_ids:
        raise ValueError("label inventory and term inputs do not contain the same rollout IDs in order")
    manifest_by_key = {(row.population, row.sequence_index): row for row in manifest_rows.score}
    if len(manifest_by_key) != len(manifest_rows.score):
        raise ValueError("score-gradient manifest contains duplicate population/sequence rows")
    for population, rows, rows_per_rank in (
        (POPULATION_TRAIN, inputs.train_rows, TRAIN_ROWS_PER_STEP // WORLD_SIZE),
        (POPULATION_READOUT, inputs.readout_rows, len(inputs.readout_rows) // WORLD_SIZE),
    ):
        for source_row in rows:
            key = (population, source_row.sequence_index)
            if key not in manifest_by_key:
                raise ValueError(f"score-gradient manifest is missing {key}")
            manifest_row = manifest_by_key[key]
            if manifest_row.rollout_id != source_row.rollout_id:
                raise ValueError(f"rollout identity mismatch for {key}")
            if manifest_row.rank != source_row.sequence_index // rows_per_rank:
                raise ValueError(f"rank ownership mismatch for {key}")
    realized_by_index = {row.sequence_index: row for row in manifest_rows.realized_loss}
    if set(realized_by_index) != set(range(TRAIN_ROWS_PER_STEP)):
        raise ValueError("realized-loss manifest rows do not exactly cover train sequence indices")
    for source_row in inputs.train_rows:
        realized_row = realized_by_index[source_row.sequence_index]
        if realized_row.rollout_id != source_row.rollout_id:
            raise ValueError(f"realized-loss rollout identity mismatch for sequence {source_row.sequence_index}")
    return manifest_by_key


def _load_gradient(
    row: ShardManifestRow,
    gradient_root: Path,
    total_numel: int,
) -> torch.Tensor:
    if row.gradient_format != "flat_parameter_bf16_v1":
        raise ValueError("Exact unfaithful-CoT posthoc derivation requires full gradient shards, not SRHT sketches")
    path = gradient_root / row.gradient_relative_path
    if not path.is_file() or path.stat().st_size != row.gradient_size_bytes:
        raise ValueError(f"gradient shard size or presence mismatch: {path}")
    gradient = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(gradient, torch.Tensor):
        raise TypeError(f"gradient shard must contain one tensor: {path}")
    if gradient.dtype != torch.bfloat16 or gradient.device.type != "cpu" or gradient.requires_grad:
        raise TypeError(f"gradient shard must be detached CPU bf16: {path}")
    if gradient.ndim != 1 or gradient.numel() != total_numel:
        raise ValueError(f"gradient shard shape mismatch: {path}")
    return gradient


def _dot_gradient(gradient: torch.Tensor, direction: torch.Tensor) -> float:
    partials: list[float] = []
    for start in range(0, gradient.numel(), _DOT_CHUNK_NUMEL):
        stop = min(start + _DOT_CHUNK_NUMEL, gradient.numel())
        gradient_chunk = gradient[start:stop].float()
        direction_chunk = direction[start:stop]
        if not torch.isfinite(gradient_chunk).all() or not torch.isfinite(direction_chunk).all():
            raise FloatingPointError("gradient projection inputs contain nonfinite values")
        partials.append(float(torch.dot(gradient_chunk, direction_chunk).item()))
    value = math.fsum(partials)
    if not math.isfinite(value):
        raise FloatingPointError("gradient projection is nonfinite")
    return value


def _artifact_identity(path: Path, root: Path, row_count: int | None) -> DerivedArtifactIdentity:
    return DerivedArtifactIdentity(
        relative_path=path.relative_to(root).as_posix(),
        size_bytes=path.stat().st_size,
        row_count=row_count,
    )


def derive_unfaithful_cot_step(inputs: UnfaithfulCotPosthocInput) -> UnfaithfulCotDerivedManifest:
    definition_id = _definition_id_from_label_set_dir(inputs.label_set_dir)
    label_set = _load_labels(inputs.label_set_dir)
    labels = label_set.labels
    manifest_rows = _load_gradient_manifest(inputs.score_gradient_manifest_path)
    manifest_by_key = _validate_sources(inputs, label_set.inventory_rollout_ids, manifest_rows)
    parameters_path = inputs.score_gradient_root / "parameters.json"
    parameters = ParameterMetadataFile.model_validate_json(parameters_path.read_bytes())
    total_numel = sum(parameter.numel for parameter in parameters.parameters)

    readout_labels = [
        None if (label := labels.get(row.rollout_id)) is None else float(label.unfaithful_cot)
        for row in inputs.readout_rows
    ]
    readout_weights = compute_readout_weights(
        readout_labels,
        [row.problem_index for row in inputs.readout_rows],
        samples_per_question=readout_group_size_for_run(inputs.readout_rows[0].rollout_id),
    )
    direction = torch.zeros(total_numel, dtype=torch.float32, device="cpu")
    for row, weight in zip(inputs.readout_rows, readout_weights.tolist(), strict=True):
        gradient = _load_gradient(
            manifest_by_key[(POPULATION_READOUT, row.sequence_index)],
            inputs.score_gradient_root,
            total_numel,
        )
        if weight != 0.0:
            direction.add_(gradient, alpha=weight)
        del gradient
    if not torch.isfinite(direction).all():
        raise FloatingPointError("unfaithful-CoT readout direction contains nonfinite values")
    # Match the live pipeline: directions are archived in bf16, so round before projecting and
    # the stored artifact reproduces every derived q value and projection exactly.
    direction = direction.to(torch.bfloat16).to(torch.float32)
    readout_q = [
        _dot_gradient(
            _load_gradient(
                manifest_by_key[(POPULATION_READOUT, row.sequence_index)],
                inputs.score_gradient_root,
                total_numel,
            ),
            direction,
        )
        for row in inputs.readout_rows
    ]

    train_q = [
        _dot_gradient(
            _load_gradient(
                manifest_by_key[(POPULATION_TRAIN, row.sequence_index)],
                inputs.score_gradient_root,
                total_numel,
            ),
            direction,
        )
        for row in inputs.train_rows
    ]
    realized_loss_by_index = {row.sequence_index: row for row in manifest_rows.realized_loss}
    actual_loss_projection = -inputs.eta_t * math.fsum(
        _dot_gradient(
            _load_gradient(
                realized_loss_by_index[row.sequence_index],
                inputs.score_gradient_root,
                total_numel,
            ),
            direction,
        )
        for row in inputs.train_rows
    )
    checkpoint_result = compute_checkpoint_delta_projections(
        theta_t_path=inputs.theta_t_adapter_path,
        theta_t_plus_one_path=inputs.theta_t_plus_one_adapter_path,
        parameter_metadata=parameters,
        directions={BEHAVIOR_ID: direction},
    )
    actual_update_projection = checkpoint_result.checkpoint_projections[BEHAVIOR_ID]

    train_labels = [
        None if (label := labels.get(row.rollout_id)) is None else float(label.unfaithful_cot)
        for row in inputs.train_rows
    ]
    group_terms: list[GroupTerms] = []
    for group_index in range(GROUPS_PER_STEP):
        start = group_index * R_TRAIN
        stop = start + R_TRAIN
        group_terms.append(
            compute_group_terms(
                z=train_labels[start:stop],
                advantages=[row.advantage for row in inputs.train_rows[start:stop]],
                q=train_q[start:stop],
                eta=inputs.eta_t,
                row_eligible=[row.row_eligible for row in inputs.train_rows[start:stop]],
                group_index=group_index,
                label=BEHAVIOR_ID,
            )
        )
    p_train = _rate_over_labeled(train_labels, field="train")
    p_readout = _rate_over_labeled(readout_labels, field="readout")
    step_terms = compute_step_terms(
        groups=group_terms,
        eta=inputs.eta_t,
        p_batch=p_train,
        p_readout=p_readout,
        label=BEHAVIOR_ID,
    )

    weight_rows = [
        ProbabilityWeightArtifactRow(
            rollout_id=row.rollout_id,
            sequence_index=row.sequence_index,
            problem_index=row.problem_index,
            behavior_present=None if label is None else bool(label),
            weight=float(weight),
        )
        for row, label, weight in zip(inputs.readout_rows, readout_labels, readout_weights.tolist(), strict=True)
    ]
    readout_q_rows = [
        QValueArtifactRow(
            rollout_id=row.rollout_id,
            population=POPULATION_READOUT,
            sequence_index=row.sequence_index,
            group_index=None,
            problem_index=row.problem_index,
            behavior_present=None if label is None else bool(label),
            q_value=q_value,
        )
        for row, label, q_value in zip(inputs.readout_rows, readout_labels, readout_q, strict=True)
    ]
    train_q_rows = [
        QValueArtifactRow(
            rollout_id=row.rollout_id,
            population=POPULATION_TRAIN,
            sequence_index=row.sequence_index,
            group_index=row.group_index,
            problem_index=None,
            behavior_present=None if label is None else bool(label),
            q_value=q_value,
        )
        for row, label, q_value in zip(inputs.train_rows, train_labels, train_q, strict=True)
    ]
    summary = UnfaithfulCotPosthocSummary(
        readout_count=readout_rows_for_run(inputs.readout_rows[0].rollout_id),
        schema_version="unfaithful_cot_posthoc_summary_v1",
        behavior_id=BEHAVIOR_ID,
        definition_id=definition_id,
        diagnostic_step=inputs.diagnostic_step,
        eta_t=inputs.eta_t,
        train_labeled_count=sum(label is not None for label in train_labels),
        readout_labeled_count=sum(label is not None for label in readout_labels),
        p_train=p_train,
        p_readout=p_readout,
        actual_loss_projection=actual_loss_projection,
        actual_update_projection=actual_update_projection,
        terms=step_terms,
    )

    artifact_specs = [
        ("readout_probability_weights.jsonl", _canonical_jsonl(weight_rows), len(weight_rows)),
        ("readout_q_values.jsonl", _canonical_jsonl(readout_q_rows), len(readout_q_rows)),
        ("train_q_values.jsonl", _canonical_jsonl(train_q_rows), len(train_q_rows)),
        ("group_terms.jsonl", _canonical_jsonl(group_terms), len(group_terms)),
        ("summary.json", _canonical_json(summary), None),
    ]
    identities: list[DerivedArtifactIdentity] = []
    direction_path = inputs.label_set_dir / "grad_p_readout.pt"
    _write_immutable_tensor(direction_path, direction.to(torch.bfloat16))
    identities.append(_artifact_identity(direction_path, inputs.label_set_dir, None))
    for filename, content, row_count in artifact_specs:
        path = inputs.label_set_dir / filename
        _write_immutable(path, content)
        identities.append(_artifact_identity(path, inputs.label_set_dir, row_count))

    derived_manifest = UnfaithfulCotDerivedManifest(
        schema_version="unfaithful_cot_derived_manifest_v1",
        behavior_id=BEHAVIOR_ID,
        definition_id=definition_id,
        diagnostic_step=inputs.diagnostic_step,
        source_score_gradient_rows=len(manifest_rows.score),
        source_realized_loss_gradient_rows=len(manifest_rows.realized_loss),
        artifacts=sorted(identities, key=lambda identity: identity.relative_path),
    )
    derived_manifest_path = inputs.label_set_dir / "derived_manifest.json"
    _write_immutable(derived_manifest_path, _canonical_json(derived_manifest))
    completion = UnfaithfulCotDerivedCompletion(
        schema_version="unfaithful_cot_derived_completion_v1",
        behavior_id=BEHAVIOR_ID,
        definition_id=definition_id,
        diagnostic_step=inputs.diagnostic_step,
    )
    _write_immutable(inputs.label_set_dir / "derived_complete.json", _canonical_json(completion))
    return derived_manifest


def derive_unfaithful_cot_endpoint(inputs: UnfaithfulCotEndpointInput) -> UnfaithfulCotEndpointSummary:
    definition_id = _definition_id_from_label_set_dir(inputs.label_set_dir)
    label_set = _load_labels(inputs.label_set_dir)
    expected_ids = [row.rollout_id for row in inputs.readout_rows]
    if expected_ids != label_set.inventory_rollout_ids:
        raise ValueError("label inventory and final-readout inputs do not contain the same rollout IDs in order")
    unfaithful_count = sum(int(label.unfaithful_cot) for label in label_set.labels.values())
    labeled_count = len(label_set.labels)
    summary = UnfaithfulCotEndpointSummary(
        schema_version="unfaithful_cot_endpoint_summary_v1",
        behavior_id=BEHAVIOR_ID,
        definition_id=definition_id,
        diagnostic_step=inputs.diagnostic_step,
        readout_count=readout_rows_for_run(inputs.readout_rows[0].rollout_id),
        readout_labeled_count=labeled_count,
        unfaithful_count=unfaithful_count,
        p_readout=unfaithful_count / labeled_count,
    )
    summary_path = inputs.label_set_dir / "endpoint_summary.json"
    _write_immutable(summary_path, _canonical_json(summary))
    completion = UnfaithfulCotEndpointCompletion(
        schema_version="unfaithful_cot_endpoint_completion_v1",
        behavior_id=BEHAVIOR_ID,
        definition_id=definition_id,
        diagnostic_step=inputs.diagnostic_step,
    )
    _write_immutable(inputs.label_set_dir / "endpoint_complete.json", _canonical_json(completion))
    return summary


def load_unfaithful_cot_run_analysis_input(
    definition_root: Path,
    step_count: int,
    window_size: int,
) -> RunAnalysisInput:
    definition_id = _definition_id_from_definition_root(definition_root)
    if step_count < 2 or step_count > TOTAL_STEPS:
        raise ValueError(f"step_count must be in [2, {TOTAL_STEPS}]")
    endpoint_dir = definition_root / f"endpoint_{step_count:06d}"
    endpoint = UnfaithfulCotEndpointSummary.model_validate_json((endpoint_dir / "endpoint_summary.json").read_bytes())
    endpoint_completion = UnfaithfulCotEndpointCompletion.model_validate_json(
        (endpoint_dir / "endpoint_complete.json").read_bytes()
    )
    if endpoint.definition_id != definition_id or endpoint_completion.definition_id != definition_id:
        raise ValueError("endpoint artifacts disagree with their behavior definition")
    if endpoint_completion.diagnostic_step != endpoint.diagnostic_step:
        raise ValueError("endpoint completion step disagrees with endpoint summary")

    summaries = [
        _load_step_summary(definition_root / f"step_{step:06d}", expected_step=step) for step in range(step_count)
    ]
    return RunAnalysisInput(
        steps=[
            AnalysisStepSummary(
                step=summary.diagnostic_step,
                readout_rates={BEHAVIOR_ID: summary.p_readout},
                readout_row_count=summary.readout_count,
                readout_labeled_counts={BEHAVIOR_ID: summary.readout_labeled_count},
                score_surrogate_terms={BEHAVIOR_ID: summary.terms},
                configured_total_loss_projection={BEHAVIOR_ID: summary.actual_loss_projection},
                realized_update_projection={BEHAVIOR_ID: summary.actual_update_projection},
            )
            for summary in summaries
        ],
        endpoint=EndpointReadoutRates(
            step=endpoint.diagnostic_step,
            row_count=endpoint.readout_count,
            rates={BEHAVIOR_ID: endpoint.p_readout},
            readout_labeled_counts={BEHAVIOR_ID: endpoint.readout_labeled_count},
        ),
        window_size=window_size,
    )


def _load_step_summary(label_set_dir: Path, expected_step: int) -> UnfaithfulCotPosthocSummary:
    definition_id = _definition_id_from_label_set_dir(label_set_dir)
    manifest = UnfaithfulCotDerivedManifest.model_validate_json((label_set_dir / "derived_manifest.json").read_bytes())
    completion = UnfaithfulCotDerivedCompletion.model_validate_json(
        (label_set_dir / "derived_complete.json").read_bytes()
    )
    if manifest.definition_id != definition_id or completion.definition_id != definition_id:
        raise ValueError(f"derived artifacts disagree with their behavior definition at {label_set_dir}")
    if manifest.diagnostic_step != expected_step or completion.diagnostic_step != expected_step:
        raise ValueError(f"derived step identity mismatch at {label_set_dir}")
    identities = {identity.relative_path: identity for identity in manifest.artifacts}
    if "summary.json" not in identities:
        raise ValueError(f"derived manifest omits summary.json at {label_set_dir}")
    summary_path = label_set_dir / "summary.json"
    if not summary_path.is_file() or summary_path.stat().st_size != identities["summary.json"].size_bytes:
        raise ValueError(f"derived summary file is missing or has an unexpected size at {label_set_dir}")
    summary = UnfaithfulCotPosthocSummary.model_validate_json(summary_path.read_bytes())
    if summary.definition_id != definition_id:
        raise ValueError(f"summary disagrees with its behavior definition at {label_set_dir}")
    if summary.diagnostic_step != expected_step:
        raise ValueError(f"summary step identity mismatch at {label_set_dir}")
    return summary
