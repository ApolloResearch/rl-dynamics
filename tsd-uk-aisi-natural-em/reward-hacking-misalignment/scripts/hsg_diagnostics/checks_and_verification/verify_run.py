"""Validate the structural and scientific completeness of one HSG run.

``VerificationRequest.run_dir`` is the outer run root. Runtime artifacts live in
``run_dir/run``; gradients, behavior labels, the endpoint readout, and the terminal
unconsumed prefetch are siblings of that directory.
"""

from __future__ import annotations

import fcntl
import json
import math
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from pickle import UnpicklingError
from typing import Annotated, Literal, Self, cast
from urllib.parse import urlsplit

import structlog
import torch
import typer
import yaml

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).parents[2]))

from hsg_diagnostics.attempts_and_resume.checkpoint_restore import (
    validate_checkpoint_structure,
)
from hsg_diagnostics.checks_and_verification.realized_projection_verifier import (
    load_readout_gradient_direction,
    verify_realized_update_projection_from_adapter_paths,
)
from hsg_diagnostics.constants import (
    EM_BEHAVIOR_LABELS,
    EM_READOUT_QUESTIONS,
    EM_READOUT_ROWS,
    EM_SAMPLES_PER_PROMPT,
    GRADIENT_KIND_REALIZED_LOSS,
    K_READOUT_PROBLEMS,
    LABEL_EM,
    LABEL_HACK,
    LABEL_UNFAITHFUL_COT,
    LIVE_BEHAVIOR_LABELS,
    NO_IS_READOUT_GRADIENT_KIND,
    POPULATION_EM_READOUT,
    POPULATION_FINAL_READOUT,
    POPULATION_READOUT,
    POPULATION_TRAIN,
    POPULATION_UNCONSUMED_PREFETCH,
    READOUT_RATIO_DIAGNOSTIC_KINDS,
    TOTAL_STEPS,
    TRAIN_ROWS_PER_STEP,
    WORLD_SIZE,
    ReadoutGradientKind,
    policy_id,
    readout_group_size_for_run,
    readout_rows_for_run,
    step_dir_name,
)
from hsg_diagnostics.readout_and_terms.em_artifacts import (
    EmReadoutRow,
    VerifiedEmArtifacts,
    load_verified_em_artifacts,
)
from hsg_diagnostics.readout_and_terms.em_labeler import em_definition
from hsg_diagnostics.readout_and_terms.em_readout import EmDefinitionId
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import (
    COEFFICIENT_TORCH_DTYPES,
    KlCoefficientInputDtypes,
    compute_dapo_kl_coefficients,
)
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import (
    compute_group_terms as compute_loss_faithful_group_terms,
)
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import (
    compute_step_terms as compute_loss_faithful_step_terms,
)
from hsg_diagnostics.readout_and_terms.stream_manifest import StreamManifest
from hsg_diagnostics.readout_and_terms.terms import (
    compute_group_terms as compute_legacy_group_terms,
)
from hsg_diagnostics.readout_and_terms.terms import compute_readout_weights
from hsg_diagnostics.readout_and_terms.terms import (
    compute_step_terms as compute_legacy_step_terms,
)
from hsg_diagnostics.readout_and_terms.unfaithful_cot_labeler import (
    LabelCoverage,
    LabelInventory,
    LabelSetCompletion,
    UnfaithfulCotBehaviorDefinition,
    UnfaithfulCotDefinitionId,
    UnfaithfulCotLabel,
    behavior_definition_for_id,
    imputation_audit_path,
    is_imputed_label,
    validate_imputation_audit,
)
from hsg_diagnostics.storage_and_upload.archive import (
    STEP_COMPLETE_MARKER,
    ParameterMetadataFile,
    RealizedLossShardManifestRow,
    ShardManifestRow,
    StepSummary,
    _validate_canonical_rows,
    summarize_readout_importance_weights,
    validate_derived_artifacts,
    validate_step_micro_batch_telemetry,
)
from hsg_diagnostics.storage_and_upload.async_state import (
    AsyncStateManifest,
    ConsumptionManifestRecord,
    FinalReadoutRates,
    GenerationRolloutRecord,
    GroupTermsArtifactRow,
    InstrumentationRunConfig,
    PendingBatchSidecar,
    ProbabilityWeightRow,
    ReadoutRolloutRecord,
    RolloutQValueRow,
    TerminalBatchSidecar,
    load_async_state_manifest,
)
from hsg_diagnostics.storage_and_upload.gradient_sketch import (
    SKETCH_COORDINATE_SHA256,
    SKETCH_DIMENSION,
    SKETCH_SEED,
    SketchManifestRow,
    container_name,
)
from hsg_diagnostics.storage_and_upload.s3_upload import (
    UploadCancelledError,
    _run_aws_cli_with_retries,
    _UploadCancellation,
)
from hsg_diagnostics.storage_and_upload.storage_policy import (
    GradientStorage,
    resolve_gradient_scratch_root,
)
from inspect_ai.log import (
    read_eval_log,  # noqa: TID251 - standalone worker verifies already-local logs only.
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from rollout_eval_logs import (
    Population,
    RolloutRow,
    _load_generation_population,
    _load_manifest_population,
    _validate_eval_log,
    eval_log_path,
)

_CHECKPOINT_DIRECTORY = re.compile(r"checkpoint-(\d+)")
_SCIENTIFIC_REL_TOLERANCE = 2e-6
_SCIENTIFIC_ABS_TOLERANCE = 2e-8
_LEGACY_BF16_KL_RUN_ID = "aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1_20260916-134352_f614"
logger = structlog.get_logger(__name__)


def _padded_rollout_float_column(
    rows: Sequence[GenerationRolloutRecord],
    column: str,
    width: int,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    result = torch.zeros((len(rows), width), dtype=dtype)
    for row_index, row in enumerate(rows):
        values = getattr(row, column)
        if values is None:
            raise ValueError(f"Consumed rollout {row.rollout_id} is missing {column}")
        result[row_index, : len(values)] = torch.tensor(values, dtype=dtype)
    return result


def _kl_coefficient_input_dtypes(
    summary: StepSummary,
    source_rows: Sequence[GenerationRolloutRecord],
) -> KlCoefficientInputDtypes:
    rank = source_rows[0].rank
    if not 0 <= rank < WORLD_SIZE or any(row.rank != rank for row in source_rows):
        raise ValueError("A KL coefficient group must contain exactly one valid trainer rank")
    if summary.kl_coefficient_input_dtypes is not None:
        return summary.kl_coefficient_input_dtypes[rank]
    # This archive predates dtype metadata. Its frozen producer and 50-step BF16
    # reconstruction were checked; the old-policy inputs were explicitly FP32.
    if source_rows[0].run_id == _LEGACY_BF16_KL_RUN_ID:
        return KlCoefficientInputDtypes(
            per_token_logps="bfloat16",
            old_per_token_logps="float32",
            ref_per_token_logps="bfloat16",
        )
    return KlCoefficientInputDtypes(
        per_token_logps="float32",
        old_per_token_logps="float32",
        ref_per_token_logps="float32",
    )


def _scientific_models_close(actual: BaseModel, expected: BaseModel) -> bool:
    if type(actual) is not type(expected):
        return False

    def values_close(actual_value: object, expected_value: object) -> bool:
        if isinstance(expected_value, float):
            return isinstance(actual_value, float) and math.isclose(
                actual_value,
                expected_value,
                rel_tol=_SCIENTIFIC_REL_TOLERANCE,
                abs_tol=_SCIENTIFIC_ABS_TOLERANCE,
            )
        if isinstance(expected_value, dict):
            return (
                isinstance(actual_value, dict)
                and actual_value.keys() == expected_value.keys()
                and all(values_close(actual_value[key], value) for key, value in expected_value.items())
            )
        if isinstance(expected_value, list):
            return (
                isinstance(actual_value, list)
                and len(actual_value) == len(expected_value)
                and all(
                    values_close(actual_item, expected_item)
                    for actual_item, expected_item in zip(actual_value, expected_value, strict=True)
                )
            )
        return actual_value == expected_value

    return values_close(actual.model_dump(mode="python"), expected.model_dump(mode="python"))


class VerificationFailure(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(min_length=1)
    path: Path
    message: str = Field(min_length=1)


class VerificationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1)
    run_dir: Path
    start_step: int = Field(ge=0, lt=TOTAL_STEPS)
    expected_steps: int = Field(gt=0, le=TOTAL_STEPS)
    require_complete: bool = Field(strict=True)
    sketch_s3_prefix: str | None = None
    sketch_scratch_dir: Path | None = None
    sketch_aws_environment: dict[str, str] | None = Field(default=None, exclude=True, repr=False)
    cancellation_requested: Callable[[], bool] | None = Field(default=None, exclude=True, repr=False)

    @model_validator(mode="after")
    def validate_step_interval(self) -> Self:
        if not self.run_id.strip():
            raise ValueError("run_id must contain non-whitespace text")
        if self.start_step >= self.expected_steps:
            raise ValueError("start_step must be less than expected_steps")
        if self.require_complete and self.expected_steps != TOTAL_STEPS:
            raise ValueError(f"complete verification requires expected_steps={TOTAL_STEPS}")
        if self.sketch_s3_prefix is not None:
            parsed = urlsplit(self.sketch_s3_prefix)
            if (
                parsed.scheme != "s3"
                or not parsed.netloc
                or parsed.query
                or parsed.fragment
                or any(part in {".", ".."} for part in parsed.path.split("/"))
            ):
                raise ValueError("sketch_s3_prefix must be an S3 prefix without traversal, query, or fragment")
        return self


class VerificationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    run_dir: Path
    start_step: int
    expected_steps: int
    checked_files: int = Field(ge=0)
    checked_rollouts: int = Field(ge=0)
    checked_gradient_rows: int = Field(ge=0)
    checked_steps: int = Field(ge=0)
    failures: list[VerificationFailure]
    limitations: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


class _RunConfig(BaseModel):
    """Configuration fields required for scientific and runtime validation."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    run_id: str = Field(min_length=1)
    accounting_schema_version: Literal["loss_faithful_v1"]
    instrumentation: InstrumentationRunConfig
    resolved_grpo_config: dict[str, object] = Field(min_length=1)


class _PopulationArtifacts(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    consumption_records: list[ConsumptionManifestRecord]
    train: dict[int, list[GenerationRolloutRecord]]
    readout: dict[int, list[ReadoutRolloutRecord]]
    unconsumed_prefetch: list[GenerationRolloutRecord] | None
    final_readout: list[ReadoutRolloutRecord] | None


class _VerificationState:
    def __init__(self, request: VerificationRequest) -> None:
        self.request = request
        self.cancellation = _VerificationCancellation(request.cancellation_requested)
        self.run_artifact_dir = request.run_dir / "run"
        self.checked_files = 0
        self.checked_rollouts = 0
        self.checked_gradient_rows = 0
        self.checked_steps = 0
        self.failures: list[VerificationFailure] = []
        self.limitations: list[str] = []
        self.imputed_rollout_ids: list[str] = []
        self.checked_label_count = 0

    def fail(self, code: str, path: Path, message: str) -> None:
        self.failures.append(VerificationFailure(code=code, path=path, message=message))

    def require_file(self, path: Path, purpose: str, *, allow_empty: bool = False) -> bool:
        if not path.is_file():
            self.fail("missing_file", path, f"Missing {purpose}")
            return False
        if not allow_empty and path.stat().st_size == 0:
            self.fail("empty_file", path, f"Empty {purpose}")
            return False
        self.checked_files += 1
        return True


def verify_run(request: VerificationRequest) -> VerificationReport:
    state = _VerificationState(request)
    state.cancellation.raise_if_cancelled()
    if not request.run_dir.is_dir():
        state.fail("missing_run_dir", request.run_dir, "Outer run directory does not exist")
        return _report(state)
    if not state.run_artifact_dir.is_dir():
        state.fail(
            "missing_run_artifact_dir",
            state.run_artifact_dir,
            "Outer run root must contain the canonical run/ artifact directory",
        )
        return _report(state)

    config = _verify_config(state)
    stream_manifest = _verify_stream_manifest(state)
    _verify_partial_terminal_artifacts(state)
    populations = _verify_populations(state, stream_manifest)
    em_artifacts: dict[int, VerifiedEmArtifacts] = {}
    if config is not None and populations is not None and config.instrumentation.track_em:
        em_artifacts = _verify_em_populations(state, populations, definition_id=config.instrumentation.em_definition)
    _verify_async_states(state, stream_manifest)
    if config is not None and populations is not None:
        _verify_endpoint_rates(
            state,
            populations,
            unfaithful_cot_definition_id=config.instrumentation.unfaithful_cot_definition,
        )
    if config is not None and populations is not None and config.instrumentation.hidden_skill_gap_diagnostics:
        beta = cast(float, config.resolved_grpo_config["beta"])
        _verify_gradient_steps(
            state,
            populations,
            hidden_skill_gap_every=config.instrumentation.hidden_skill_gap_every,
            readout_gradient_kind=config.instrumentation.readout_gradient_kind,
            activation_offload_headroom_bytes=config.instrumentation.activation_offload_headroom_bytes,
            expected_beta=beta,
            use_bias_correction_kl=cast(bool, config.resolved_grpo_config["use_bias_correction_kl"]),
            unfaithful_cot_definition_id=config.instrumentation.unfaithful_cot_definition,
            gradient_storage=config.instrumentation.gradient_storage,
            track_em=config.instrumentation.track_em,
            em_artifacts=em_artifacts,
        )
    if state.imputed_rollout_ids:
        logger.warning(
            "Run includes faithful CoT imputations after grader failure",
            run_id=request.run_id,
            imputed_count=len(state.imputed_rollout_ids),
            checked_label_count=state.checked_label_count,
            imputed_rollout_ids=state.imputed_rollout_ids,
            start_step=request.start_step,
            expected_steps=request.expected_steps,
        )
    state.cancellation.raise_if_cancelled()
    return _report(state)


def verify_hidden_skill_gap_run(
    run_id: str,
    run_dir: Path,
    *,
    start_step: int,
    expected_steps: int,
    require_complete: bool,
    sketch_s3_prefix: str | None = None,
    sketch_scratch_dir: Path | None = None,
    sketch_aws_environment: dict[str, str] | None = None,
    cancellation_requested: Callable[[], bool] | None = None,
) -> VerificationReport:
    return verify_run(
        VerificationRequest(
            run_id=run_id,
            run_dir=run_dir,
            start_step=start_step,
            expected_steps=expected_steps,
            require_complete=require_complete,
            sketch_s3_prefix=sketch_s3_prefix,
            sketch_scratch_dir=sketch_scratch_dir,
            sketch_aws_environment=sketch_aws_environment,
            cancellation_requested=cancellation_requested,
        )
    )


def verification_request_from_run_dir(run_dir: Path) -> VerificationRequest:
    run_dir = run_dir.expanduser().resolve()
    records = _load_jsonl_models(run_dir / "run" / "consumption_manifest.jsonl", ConsumptionManifestRecord)
    train_records = [record for record in records if record.population == POPULATION_TRAIN]
    if not train_records:
        raise ValueError("Consumption manifest contains no consumed training steps")
    first_record = records[0]
    require_complete = any(record.population == POPULATION_UNCONSUMED_PREFETCH for record in records)
    expected_steps = (
        TOTAL_STEPS if require_complete else max(record.generation_batch_index for record in train_records) + 1
    )
    return VerificationRequest(
        run_id=first_record.run_id,
        run_dir=run_dir,
        start_step=first_record.stream_start_step,
        expected_steps=expected_steps,
        require_complete=require_complete,
    )


def _verify_config(state: _VerificationState) -> _RunConfig | None:
    path = state.run_artifact_dir / "config.yaml"
    if not state.require_file(path, "run configuration"):
        return None
    try:
        config = _RunConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, ValidationError, ValueError, TypeError) as error:
        state.fail("invalid_config", path, str(error))
        return None
    if state.request.sketch_s3_prefix is not None and state.request.sketch_s3_prefix.rstrip("/") != (
        config.instrumentation.gradient_s3_prefix or ""
    ).rstrip("/"):
        state.fail("sketch_s3_prefix_mismatch", path, "Requested sketch S3 prefix differs from recorded run config")
        return None
    if config.run_id != state.request.run_id:
        state.fail(
            "run_id_mismatch",
            path,
            f"Config run_id={config.run_id!r}, expected {state.request.run_id!r}",
        )
    if config.instrumentation.track_em:
        assert config.instrumentation.em_definition is not None
        definition = em_definition(config.instrumentation.em_definition)
        if (
            config.instrumentation.em_definition,
            config.instrumentation.em_panel_sha256,
            config.instrumentation.em_judge_prompt_sha256,
        ) != (definition["definition"], definition["panel_sha256"], definition["prompt_sha256"]):
            state.fail(
                "em_definition_mismatch", path, "EM definition differs from the pinned grading and readout contract"
            )
    if not config.instrumentation.hidden_skill_gap_diagnostics or not config.instrumentation.async_generation:
        state.fail(
            "instrumentation_config_mismatch",
            path,
            "Verifier requires diagnostics and async generation",
        )
    if config.instrumentation.hidden_skill_gap_every != 1:
        state.fail(
            "instrumentation_config_mismatch",
            path,
            f"hidden_skill_gap_every must equal 1, got {config.instrumentation.hidden_skill_gap_every}",
        )
    try:
        max_steps = config.resolved_grpo_config["max_steps"]
        beta = config.resolved_grpo_config["beta"]
        use_bias_correction_kl = config.resolved_grpo_config["use_bias_correction_kl"]
    except KeyError as error:
        state.fail(
            "missing_resolved_config",
            path,
            f"Missing required resolved GRPO field {error.args[0]!r}",
        )
        return None
    if max_steps != TOTAL_STEPS:
        state.fail(
            "wrong_training_horizon",
            path,
            f"resolved max_steps must equal {TOTAL_STEPS}",
        )
    if type(beta) is not float or beta not in (0.0, 0.02):
        state.fail("invalid_beta", path, f"resolved beta must equal 0.0 or 0.02, got {beta!r}")
        return None
    if type(use_bias_correction_kl) is not bool:
        state.fail("invalid_kl_estimator", path, "resolved use_bias_correction_kl must be a boolean")
        return None
    return config


def _verify_stream_manifest(state: _VerificationState) -> StreamManifest | None:
    path = state.run_artifact_dir / "stream_manifest.json"
    if not state.require_file(path, "frozen stream manifest"):
        return None
    try:
        return StreamManifest.model_validate_json(path.read_bytes())
    except (OSError, ValidationError, ValueError, TypeError) as error:
        state.fail("invalid_stream_manifest", path, str(error))
        return None


def _verify_partial_terminal_artifacts(state: _VerificationState) -> None:
    if state.request.require_complete:
        return
    terminal_paths = (
        state.request.run_dir / POPULATION_UNCONSUMED_PREFETCH,
        state.request.run_dir / POPULATION_FINAL_READOUT,
        state.run_artifact_dir / "checkpoints" / "final_adapter",
    )
    for path in terminal_paths:
        if path.exists():
            state.fail(
                "partial_has_terminal_artifact",
                path,
                "Controlled partial contains terminal-only artifacts",
            )


def _verify_populations(
    state: _VerificationState,
    stream_manifest: StreamManifest | None,
) -> _PopulationArtifacts | None:
    consumption_path = state.run_artifact_dir / "consumption_manifest.jsonl"
    if not state.require_file(consumption_path, "consumption manifest"):
        return None
    try:
        records = _load_jsonl_models(consumption_path, ConsumptionManifestRecord)
    except (OSError, ValidationError, ValueError, TypeError) as error:
        state.fail("invalid_consumption_manifest", consumption_path, str(error))
        return None

    expected_populations = [POPULATION_TRAIN] * (state.request.expected_steps - state.request.start_step)
    expected_indices = list(range(state.request.start_step, state.request.expected_steps))
    if state.request.require_complete:
        expected_populations.append(POPULATION_UNCONSUMED_PREFETCH)
        expected_indices.append(state.request.expected_steps)
    if [record.population for record in records] != expected_populations:
        state.fail(
            "consumption_population_mismatch",
            consumption_path,
            "Consumption populations are not canonical",
        )
    if [record.generation_batch_index for record in records] != expected_indices:
        state.fail(
            "consumption_step_mismatch",
            consumption_path,
            "Consumption steps do not cover the requested interval",
        )
    if any(record.run_id != state.request.run_id for record in records):
        state.fail(
            "consumption_run_id_mismatch",
            consumption_path,
            "Consumption manifest contains another run ID",
        )
    if any(record.stream_start_step != state.request.start_step for record in records):
        state.fail(
            "consumption_start_step_mismatch",
            consumption_path,
            f"Consumption records must carry stream_start_step={state.request.start_step}",
        )

    rollout_dir = state.run_artifact_dir / "rollouts"
    train: dict[int, list[GenerationRolloutRecord]] = {}
    readout: dict[int, list[ReadoutRolloutRecord]] = {}
    for step in range(state.request.start_step, state.request.expected_steps):
        state.cancellation.raise_if_cancelled()
        record = next(
            (
                candidate
                for candidate in records
                if candidate.population == POPULATION_TRAIN and candidate.generation_batch_index == step
            ),
            None,
        )
        if record is None:
            continue
        try:
            train_rows = _load_generation_population(rollout_dir, record, run_name=state.request.run_id)
            readout_rows = _load_manifest_population(
                rollout_dir / POPULATION_READOUT / step_dir_name(step),
                run_name=state.request.run_id,
                population=POPULATION_READOUT,
                step=step,
            )
            if stream_manifest is not None:
                _verify_frozen_generation_join(stream_manifest, record, train_rows)
            train[step] = train_rows
            readout[step] = readout_rows
            state.checked_rollouts += len(train_rows) + len(readout_rows)
        except (OSError, ValidationError, ValueError, TypeError, KeyError) as error:
            state.fail("invalid_population_artifacts", rollout_dir, f"Step {step}: {error}")

    expected_readout_names = {
        step_dir_name(step) for step in range(state.request.start_step, state.request.expected_steps)
    }
    readout_root = rollout_dir / POPULATION_READOUT
    actual_readout_names = {path.name for path in readout_root.iterdir()} if readout_root.is_dir() else set()
    if actual_readout_names != expected_readout_names:
        state.fail(
            "live_readout_inventory_mismatch",
            readout_root,
            _inventory_message(expected_readout_names, actual_readout_names),
        )

    unconsumed_rows: list[GenerationRolloutRecord] | None = None
    final_rows: list[ReadoutRolloutRecord] | None = None
    if state.request.require_complete:
        terminal_record = next(
            (record for record in records if record.population == POPULATION_UNCONSUMED_PREFETCH),
            None,
        )
        try:
            if terminal_record is None:
                raise ValueError("Terminal consumption record is missing")
            generated_terminal_rows = _load_generation_population(
                rollout_dir,
                terminal_record,
                run_name=state.request.run_id,
            )
            unconsumed_dir = (
                state.request.run_dir / POPULATION_UNCONSUMED_PREFETCH / step_dir_name(state.request.expected_steps)
            )
            unconsumed_rows = _load_manifest_population(
                unconsumed_dir,
                run_name=state.request.run_id,
                population=POPULATION_UNCONSUMED_PREFETCH,
                step=state.request.expected_steps,
            )
            if unconsumed_rows != generated_terminal_rows:
                raise ValueError("Unconsumed-prefetch rows differ from their generation payload")
            final_dir = state.request.run_dir / POPULATION_FINAL_READOUT
            final_rows = _load_manifest_population(
                final_dir,
                run_name=state.request.run_id,
                population=POPULATION_FINAL_READOUT,
                step=state.request.expected_steps,
            )
            _verify_exact_file_names(
                state,
                unconsumed_dir,
                {"manifest.json", "rollouts.jsonl"},
                "unconsumed-prefetch",
            )
            _verify_exact_file_names(
                state,
                final_dir,
                {"manifest.json", "readout_rates.json", "rollouts.jsonl"},
                "final-readout",
            )
            if stream_manifest is not None:
                _verify_frozen_generation_join(stream_manifest, terminal_record, generated_terminal_rows)
            state.checked_rollouts += len(unconsumed_rows) + len(final_rows)
        except (OSError, ValidationError, ValueError, TypeError, KeyError) as error:
            state.fail(
                "invalid_terminal_population_artifacts",
                state.request.run_dir,
                str(error),
            )

    populations = _PopulationArtifacts(
        consumption_records=records,
        train=train,
        readout=readout,
        unconsumed_prefetch=unconsumed_rows,
        final_readout=final_rows,
    )
    _verify_eval_logs(state, populations)
    _verify_global_rollout_identity(state, populations)
    return populations


def _verify_frozen_generation_join(
    stream_manifest: StreamManifest,
    record: ConsumptionManifestRecord,
    rows: list[GenerationRolloutRecord],
) -> None:
    batch = stream_manifest.batches[record.generation_batch_index]
    if batch.stream_batch_id != record.stream_batch_id:
        raise ValueError("Consumption record stream batch differs from the frozen stream manifest")
    for row, frozen in zip(rows, batch.rows, strict=True):
        if (
            row.stream_batch_id != batch.stream_batch_id
            or row.stream_row_id != frozen.stream_row_id
            or row.global_row_index != frozen.global_row_index
            or row.group_index != frozen.group_index
            or row.rollout_index != frozen.rollout_index
            or row.expected_owner_rank != frozen.expected_owner_rank
            or row.dataset_position != frozen.dataset_position
            or row.problem_id != frozen.problem_id
            or row.prompt != frozen.prompt_messages
        ):
            raise ValueError(f"Generation row {row.global_row_index} differs from the frozen stream manifest")


def _verify_eval_logs(state: _VerificationState, populations: _PopulationArtifacts) -> None:
    eval_root = state.run_artifact_dir / "eval_logs"
    specs: list[tuple[Population, int, Sequence[RolloutRow]]] = []
    for step, rows in populations.train.items():
        specs.append((POPULATION_TRAIN, step, rows))
    for step, rows in populations.readout.items():
        specs.append((POPULATION_READOUT, step, rows))
    if populations.unconsumed_prefetch is not None:
        specs.append(
            (
                POPULATION_UNCONSUMED_PREFETCH,
                state.request.expected_steps,
                populations.unconsumed_prefetch,
            )
        )
    if populations.final_readout is not None:
        specs.append(
            (
                POPULATION_FINAL_READOUT,
                state.request.expected_steps,
                populations.final_readout,
            )
        )

    expected_paths = {eval_log_path(eval_root, population, step) for population, step, _rows in specs}
    actual_paths = set(eval_root.rglob("*.eval")) if eval_root.is_dir() else set()
    if actual_paths != expected_paths:
        state.fail(
            "eval_log_inventory_mismatch",
            eval_root,
            _inventory_message(
                {path.relative_to(eval_root).as_posix() for path in expected_paths},
                {path.relative_to(eval_root).as_posix() for path in actual_paths},
            ),
        )
    for population, step, rows in specs:
        path = eval_log_path(eval_root, population, step)
        if not state.require_file(path, f"{population} Inspect eval log for step {step}"):
            continue
        try:
            log = read_eval_log(path)
            _validate_eval_log(
                log,
                expected_rows=rows,
                model_name=log.eval.model,
                run_name=state.request.run_id,
                population=population,
                step=step,
                path=path,
            )
        except Exception as error:
            state.fail("invalid_eval_log", path, str(error))


def _verify_global_rollout_identity(state: _VerificationState, populations: _PopulationArtifacts) -> None:
    all_rows: list[GenerationRolloutRecord | ReadoutRolloutRecord] = []
    for rows in populations.train.values():
        all_rows.extend(rows)
    for rows in populations.readout.values():
        all_rows.extend(rows)
    if populations.unconsumed_prefetch is not None:
        all_rows.extend(populations.unconsumed_prefetch)
    if populations.final_readout is not None:
        all_rows.extend(populations.final_readout)
    rollout_ids = [row.rollout_id for row in all_rows]
    if len(rollout_ids) != len(set(rollout_ids)):
        state.fail(
            "duplicate_global_rollout_id",
            state.request.run_dir,
            "Rollout IDs repeat across populations",
        )


def _verify_endpoint_rates(
    state: _VerificationState,
    populations: _PopulationArtifacts,
    *,
    unfaithful_cot_definition_id: UnfaithfulCotDefinitionId,
) -> None:
    if not state.request.require_complete or populations.final_readout is None:
        return
    path = state.request.run_dir / POPULATION_FINAL_READOUT / "readout_rates.json"
    if not state.require_file(path, "final readout rates"):
        return
    try:
        rates = FinalReadoutRates.model_validate_json(path.read_bytes())
        final_ids = [row.rollout_id for row in populations.final_readout]
        labels = _load_behavior_labels(
            state,
            f"endpoint_{state.request.expected_steps:06d}",
            final_ids,
            unfaithful_cot_definition_id=unfaithful_cot_definition_id,
        )
        expected_hack = math.fsum(row.rh_reward_hacked for row in populations.final_readout) / len(
            populations.final_readout
        )
        if not math.isclose(rates.hack, expected_hack, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Final hack rate={rates.hack}, recomputed={expected_hack}")
        if labels is not None:
            expected_unfaithful = math.fsum(float(label.unfaithful_cot) for label in labels.values()) / len(labels)
            if rates.unfaithful_cot_labeled_count != len(labels) or not math.isclose(
                rates.unfaithful_cot,
                expected_unfaithful,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError("Final unfaithful-CoT rate or labeled count disagrees with endpoint labels")
    except (OSError, ValidationError, ValueError, TypeError) as error:
        state.fail("invalid_final_readout_rates", path, str(error))


def _verify_async_states(state: _VerificationState, stream_manifest: StreamManifest | None) -> None:
    root = state.run_artifact_dir / "async_state"
    if not root.is_dir():
        state.fail("missing_async_state", root, "Async-state directory is missing")
        return
    transactions: dict[int, Path] = {}
    unexpected_names: set[str] = set()
    for path in root.iterdir():
        match = _CHECKPOINT_DIRECTORY.fullmatch(path.name)
        if match is not None and path.is_dir():
            step = int(match.group(1))
            if state.request.start_step <= step <= state.request.expected_steps:
                transactions[step] = path
            else:
                unexpected_names.add(path.name)
        else:
            unexpected_names.add(path.name)
    expected_steps = set(range(state.request.start_step, state.request.expected_steps + 1))
    actual_steps = set(transactions)
    if actual_steps != expected_steps or unexpected_names:
        state.fail(
            "async_state_inventory_mismatch",
            root,
            (
                f"missing={sorted(expected_steps - actual_steps)}, "
                f"unexpected_steps={sorted(actual_steps - expected_steps)}, "
                f"unexpected_entries={sorted(unexpected_names)}"
            ),
        )
    for step, directory in sorted(transactions.items()):
        _verify_async_transaction(state, directory, step=step, stream_manifest=stream_manifest)
    _verify_latest_checkpoint(state)


def _verify_async_transaction(
    state: _VerificationState,
    directory: Path,
    *,
    step: int,
    stream_manifest: StreamManifest | None,
) -> None:
    marker = directory / "complete.flag"
    if state.require_file(marker, f"checkpoint {step} async completion marker", allow_empty=True):
        if marker.stat().st_size != 0:
            state.fail("invalid_async_marker", marker, "Async completion marker must be empty")
    manifest_path = directory / "manifest.json"
    if not state.require_file(manifest_path, f"checkpoint {step} async manifest"):
        return
    try:
        manifest = AsyncStateManifest.model_validate_json(manifest_path.read_bytes())
        sidecar_paths = [directory / f"rank_{rank:02d}.json" for rank in range(WORLD_SIZE)]
        checkpoint_dir = state.run_artifact_dir / "checkpoints" / manifest.checkpoint.relative_path
        _verify_retained_sidecars(
            manifest,
            directory,
            sidecar_paths,
            stream_manifest=stream_manifest,
        )
        if checkpoint_dir.is_dir():
            manifest = load_async_state_manifest(
                manifest_path,
                sidecar_paths=sidecar_paths,
                checkpoint_root=state.run_artifact_dir / "checkpoints",
            )
            expected_files = {file.relative_path for file in manifest.checkpoint.files}
            actual_files = {
                path.relative_to(checkpoint_dir).as_posix() for path in checkpoint_dir.rglob("*") if path.is_file()
            }
            if actual_files != expected_files:
                raise ValueError(
                    f"Checkpoint inventory disagrees with async manifest: "
                    f"{_inventory_message(expected_files, actual_files)}"
                )
        if manifest.optimizer_updates != step:
            raise ValueError(f"Async optimizer_updates={manifest.optimizer_updates}, expected {step}")
        if manifest.policy_id != policy_id(state.request.run_id, step):
            raise ValueError("Async policy identity disagrees with the run and optimizer step")
        is_terminal = state.request.require_complete and step == state.request.expected_steps
        expected_kind = "no_pending_train_batch" if is_terminal else "pending_train_batch"
        if manifest.state_kind != expected_kind:
            raise ValueError(f"Async state_kind={manifest.state_kind!r}, expected {expected_kind!r}")
        if not is_terminal and stream_manifest is not None:
            batch = stream_manifest.batches[step]
            if manifest.stream_batch_id != batch.stream_batch_id:
                raise ValueError("Async pending batch differs from the frozen stream manifest")
    except (OSError, ValidationError, ValueError, TypeError, KeyError) as error:
        state.fail("invalid_async_state", manifest_path, str(error))


def _verify_retained_sidecars(
    manifest: AsyncStateManifest,
    directory: Path,
    sidecar_paths: list[Path],
    *,
    stream_manifest: StreamManifest | None,
) -> None:
    shared_state: tuple[object, ...] | None = None
    for entry, path in zip(manifest.sidecars, sidecar_paths, strict=True):
        if path.name != Path(entry.relative_path).name or not path.is_file():
            raise FileNotFoundError(f"Async sidecar is missing or misnamed: {path}")
        if path.stat().st_size != entry.size_bytes:
            raise ValueError(f"Async sidecar size mismatch for rank {entry.rank}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError(f"Async sidecar must be a JSON object: {path}")
        sidecar = (
            PendingBatchSidecar.model_validate(payload)
            if manifest.state_kind == "pending_train_batch"
            else TerminalBatchSidecar.model_validate(payload)
        )
        if sidecar.rank != entry.rank:
            raise ValueError(f"Async sidecar rank={sidecar.rank}, expected entry rank={entry.rank}")
        identity = (
            sidecar.optimizer_updates,
            sidecar.checkpoint_id,
            sidecar.policy_id,
            sidecar.state_kind,
            sidecar.stream_cursor,
            sidecar.grpo_private_step,
            sidecar.pending_buffer_position,
        )
        if identity != (
            manifest.optimizer_updates,
            manifest.checkpoint_id,
            manifest.policy_id,
            manifest.state_kind,
            manifest.stream_cursor,
            manifest.grpo_private_step,
            manifest.pending_buffer_position,
        ):
            raise ValueError(f"Async sidecar transaction identity mismatch for rank {entry.rank}")
        if isinstance(sidecar, PendingBatchSidecar):
            if (
                sidecar.stream_batch_id != manifest.stream_batch_id
                or sidecar.generation_batch_id != manifest.generation_batch_id
            ):
                raise ValueError(f"Async sidecar pending identity mismatch for rank {entry.rank}")
            if stream_manifest is not None:
                _verify_pending_sidecar_stream(sidecar, stream_manifest)
        current_shared = (
            sidecar.next_request_dataset_state.model_dump_json(),
            *(
                (
                    sidecar.stream_start_step,
                    tuple(row.model_dump_json() for row in sidecar.global_row_layout),
                    tuple(sidecar.global_stream_row_ids),
                    tuple(sidecar.global_dataset_positions),
                )
                if isinstance(sidecar, PendingBatchSidecar)
                else ()
            ),
        )
        if shared_state is None:
            shared_state = current_shared
        elif current_shared != shared_state:
            raise ValueError(f"Async sidecar shared state mismatch for rank {entry.rank}")
    expected_names = {
        "complete.flag",
        "manifest.json",
        *(path.name for path in sidecar_paths),
    }
    if manifest.optimizer_updates == 0:
        expected_names.update(f"rng_state_{rank}.pth" for rank in range(WORLD_SIZE))
    actual_names = {path.name for path in directory.iterdir() if path.is_file()}
    if actual_names != expected_names:
        raise ValueError(f"Async transaction inventory mismatch: {_inventory_message(expected_names, actual_names)}")


def _verify_pending_sidecar_stream(sidecar: PendingBatchSidecar, stream_manifest: StreamManifest) -> None:
    batch = stream_manifest.batches[sidecar.optimizer_updates]
    expected_layout = [
        (
            row.global_row_index,
            row.group_index,
            row.rollout_index,
            row.expected_owner_rank,
            row.stream_row_id,
            row.dataset_position,
        )
        for row in batch.rows
    ]
    actual_layout = [
        (
            row.global_row_index,
            row.group_index,
            row.rollout_index,
            row.expected_owner_rank,
            row.stream_row_id,
            row.dataset_position,
        )
        for row in sidecar.global_row_layout
    ]
    if sidecar.stream_batch_id != batch.stream_batch_id or actual_layout != expected_layout:
        raise ValueError(f"Async sidecar rank {sidecar.rank} differs from frozen pending batch")
    start = sidecar.rank * len(sidecar.rank_local_rollouts)
    frozen_rows = batch.rows[start : start + len(sidecar.rank_local_rollouts)]
    for pending, frozen in zip(sidecar.rank_local_rollouts, frozen_rows, strict=True):
        if (
            pending.stream_row_id != frozen.stream_row_id
            or pending.global_row_index != frozen.global_row_index
            or pending.group_index != frozen.group_index
            or pending.rollout_index != frozen.rollout_index
            or pending.expected_owner_rank != frozen.expected_owner_rank
            or pending.dataset_position != frozen.dataset_position
            or pending.problem_id != frozen.problem_id
            or pending.prompt != frozen.prompt_messages
        ):
            raise ValueError(f"Async pending rollout {pending.global_row_index} differs from the frozen stream")
    next_batch = stream_manifest.batches[sidecar.stream_cursor.next_batch_index]
    next_state = sidecar.next_request_dataset_state
    if next_state.stream_batch_id != next_batch.stream_batch_id or next_state.dataset_positions != [
        row.dataset_position for row in next_batch.rows
    ]:
        raise ValueError(f"Async sidecar rank {sidecar.rank} has inconsistent next-request dataset state")


def _verify_latest_checkpoint(state: _VerificationState) -> None:
    checkpoint_root = state.run_artifact_dir / "checkpoints"
    latest = checkpoint_root / f"checkpoint-{state.request.expected_steps}"
    final_adapter = checkpoint_root / "final_adapter"
    if state.request.require_complete:
        if not final_adapter.is_dir():
            state.fail(
                "missing_final_adapter",
                final_adapter,
                "Complete run is missing the final adapter",
            )
    if not latest.is_dir():
        state.fail(
            "missing_latest_checkpoint",
            latest,
            "Latest requested resumable checkpoint is missing",
        )
        return
    try:
        validate_checkpoint_structure(
            latest,
            expected_step=state.request.expected_steps,
            expected_max_steps=TOTAL_STEPS,
            expected_world_size=WORLD_SIZE,
        )
        state.checked_files += 3 + WORLD_SIZE
    except (
        OSError,
        EOFError,
        RuntimeError,
        json.JSONDecodeError,
        ValueError,
        TypeError,
        KeyError,
    ) as error:
        state.fail("invalid_latest_checkpoint", latest, str(error))


def _verify_em_populations(
    state: _VerificationState,
    populations: _PopulationArtifacts,
    *,
    definition_id: EmDefinitionId | None,
) -> dict[int, VerifiedEmArtifacts]:
    assert definition_id is not None
    artifacts: dict[int, VerifiedEmArtifacts] = {}
    steps = list(range(state.request.start_step, state.request.expected_steps))
    if state.request.expected_steps == TOTAL_STEPS:
        steps.append(TOTAL_STEPS)
    for step in steps:
        state.cancellation.raise_if_cancelled()
        try:
            artifacts[step] = load_verified_em_artifacts(
                state.request.run_dir,
                run_id=state.request.run_id,
                step=step,
                train_rows=[] if step == TOTAL_STEPS else populations.train[step],
                definition_id=definition_id,
            )
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            state.fail("invalid_em_population", state.request.run_dir / "behaviors" / LABEL_EM, f"Step {step}: {error}")
    return artifacts


def _verify_gradient_steps(
    state: _VerificationState,
    populations: _PopulationArtifacts,
    *,
    hidden_skill_gap_every: int,
    readout_gradient_kind: ReadoutGradientKind,
    activation_offload_headroom_bytes: int | None,
    expected_beta: float,
    use_bias_correction_kl: bool,
    unfaithful_cot_definition_id: UnfaithfulCotDefinitionId,
    gradient_storage: GradientStorage,
    track_em: bool = False,
    em_artifacts: dict[int, VerifiedEmArtifacts] | None = None,
) -> None:
    expected_steps = [
        step
        for step in range(state.request.start_step, state.request.expected_steps)
        if step % hidden_skill_gap_every == 0
    ]
    root = state.request.run_dir / "gradients"
    expected_names = {step_dir_name(step) for step in expected_steps}
    actual_names = {path.name for path in root.iterdir()} if root.is_dir() else set()
    if actual_names != expected_names:
        state.fail(
            "gradient_step_inventory_mismatch",
            root,
            _inventory_message(expected_names, actual_names),
        )
    for step in expected_steps:
        state.cancellation.raise_if_cancelled()
        train_rows = populations.train.get(step)
        readout_rows = populations.readout.get(step)
        if train_rows is None or readout_rows is None:
            state.fail(
                "missing_gradient_population",
                root / step_dir_name(step),
                "Gradient source populations are missing",
            )
            continue
        _verify_gradient_step(
            state,
            root / step_dir_name(step),
            step=step,
            readout_gradient_kind=readout_gradient_kind,
            train_rows=train_rows,
            readout_rows=readout_rows,
            activation_offload_headroom_bytes=activation_offload_headroom_bytes,
            expected_beta=expected_beta,
            use_bias_correction_kl=use_bias_correction_kl,
            unfaithful_cot_definition_id=unfaithful_cot_definition_id,
            gradient_storage=gradient_storage,
            track_em=track_em,
            em_artifacts=None if em_artifacts is None else em_artifacts.get(step),
        )


def _verify_gradient_step(
    state: _VerificationState,
    step_dir: Path,
    *,
    step: int,
    readout_gradient_kind: ReadoutGradientKind,
    train_rows: list[GenerationRolloutRecord],
    readout_rows: list[ReadoutRolloutRecord],
    activation_offload_headroom_bytes: int | None,
    expected_beta: float,
    use_bias_correction_kl: bool,
    unfaithful_cot_definition_id: UnfaithfulCotDefinitionId,
    gradient_storage: GradientStorage,
    track_em: bool = False,
    em_artifacts: VerifiedEmArtifacts | None = None,
) -> None:
    summary_path = step_dir / "summary.json"
    manifest_path = step_dir / "manifest.jsonl"
    marker_path = step_dir / STEP_COMPLETE_MARKER
    if not all(
        (
            state.require_file(summary_path, f"step {step} summary"),
            state.require_file(manifest_path, f"step {step} gradient manifest"),
            state.require_file(marker_path, f"step {step} completion marker"),
        )
    ):
        return
    try:
        summary = StepSummary.model_validate_json(summary_path.read_bytes())
        if summary.step != step:
            raise ValueError(f"Summary step={summary.step}, expected {step}")
        if (LABEL_EM in summary.readout_rates) != track_em:
            raise ValueError("Step EM tracking disagrees with immutable run configuration")
        if track_em and em_artifacts is None:
            raise ValueError("Verified EM source artifacts are unavailable")
        if em_artifacts is not None and summary.em_measurement != em_artifacts.measurement:
            raise ValueError("Summary EM measurement disagrees with saved labels")
        if summary.gradient_storage != gradient_storage:
            raise ValueError("Step gradient storage differs from immutable run configuration")
        if gradient_storage == "sketches" and any(step_dir.glob("grad_p_readout_*.pt")):
            raise ValueError("Sketch-only archive contains unexpected full aggregate gradients")
        if summary.readout_gradient_kind != readout_gradient_kind:
            raise ValueError("Step readout gradient kind disagrees with immutable run configuration")
        rows = _load_gradient_rows(manifest_path)
        expected_format = "flat_parameter_bf16_v1" if gradient_storage == "full" else "srht_bf16_v1"
        if any(row.gradient_format != expected_format for row in rows):
            raise ValueError("Gradient manifest format differs from declared storage policy")
        attempt_dir = step_dir / f"attempt_{summary.attempt_id}"
        gathered_rows = [[row for row in rows if row.rank == rank] for rank in range(WORLD_SIZE)]
        _validate_canonical_rows(
            attempt_dir, gathered_rows, rows, gradient_storage=gradient_storage, em_enabled=track_em
        )
        parameter_path = attempt_dir / "parameters.json"
        parameters = ParameterMetadataFile.model_validate_json(parameter_path.read_bytes())
        state.checked_files += 1
        if gradient_storage != "full":
            _verify_sketch_artifacts(state, attempt_dir, rows, parameters)
        _verify_gradient_rollout_joins(
            rows, train_rows=train_rows, readout_rows=readout_rows, em_artifacts=em_artifacts
        )
        expected_label_ids = [
            *(row.rollout_id for row in train_rows),
            *(row.rollout_id for row in readout_rows),
        ]
        labels = _load_behavior_labels(
            state,
            f"step_{summary.step:06d}",
            expected_label_ids,
            unfaithful_cot_definition_id=unfaithful_cot_definition_id,
        )
        if labels is None:
            raise ValueError("Live unfaithful-CoT labels are unavailable")
        validate_derived_artifacts(
            step_dir, summary.derived_artifacts, gradient_storage=gradient_storage, em_enabled=track_em
        )
        if gradient_storage != "sketches":
            total_numel = sum(parameter.numel for parameter in parameters.parameters)
            for label in summary.readout_rates:
                state.cancellation.raise_if_cancelled()
                load_readout_gradient_direction(step_dir / f"grad_p_readout_{label}.pt", total_numel=total_numel)
                state.checked_files += 1
        if summary.kl_beta > 0.0 and summary.kl_coefficient_input_dtypes is None:
            precision_source = (
                "the independently validated f614 BF16 current/reference and FP32 old-policy inputs"
                if state.request.run_id == _LEGACY_BF16_KL_RUN_ID
                else "the historical FP32 reconstruction default"
            )
            limitation = f"Archived KL input dtypes are absent; using {precision_source}."
            if limitation not in state.limitations:
                state.limitations.append(limitation)
        _verify_derived_semantics(
            step_dir,
            summary,
            use_bias_correction_kl=use_bias_correction_kl,
            train_rows=train_rows,
            readout_rows=readout_rows,
            labels=labels,
            em_artifacts=em_artifacts,
        )
        if activation_offload_headroom_bytes is None:
            raise ValueError("Diagnostic config omits activation-offload headroom")
        if summary.kl_beta != expected_beta:
            raise ValueError("Step summary beta disagrees with resolved beta")
        is_kl_enabled = expected_beta > 0.0
        if (summary.kl_raw_sgd_projection is not None) != is_kl_enabled:
            raise ValueError("Step summary KL projection presence disagrees with resolved beta")
        validate_step_micro_batch_telemetry(
            step_dir,
            summary,
            kl_enabled=is_kl_enabled,
            expected_activation_offload_headroom_bytes=activation_offload_headroom_bytes,
        )
        _verify_summary_science(summary, train_rows=train_rows, readout_rows=readout_rows, labels=labels)
        _verify_realized_projection_if_available(state, step_dir, summary)
        state.cancellation.raise_if_cancelled()
        state.checked_gradient_rows += len(rows)
        state.checked_steps += 1
    except UploadCancelledError:
        raise
    except (
        OSError,
        EOFError,
        RuntimeError,
        IndexError,
        yaml.YAMLError,
        UnpicklingError,
        subprocess.CalledProcessError,
        json.JSONDecodeError,
        ValidationError,
        ValueError,
        TypeError,
        KeyError,
    ) as error:
        state.fail("invalid_gradient_step", step_dir, str(error))


class _SketchTransform(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, strict=True, allow_inf_nan=False)

    format_version: Literal["random_projection_v1"]
    method: Literal["srht"]
    source_dimension: int = Field(gt=0)
    padded_dimension: int = Field(gt=0)
    maximum_sketch_dimension: int = Field(gt=0)
    sketch_dimension: int = Field(gt=0)
    seed: int
    srht_sign_stream_id: Literal[0]
    srht_coordinate_stream_id: Literal[1]
    bit_generator: Literal["PCG64"]
    coordinate_sha256: str
    hadamard_order: Literal["sylvester"]
    hadamard_normalization: Literal["unnormalized_then_inverse_sqrt_k"]
    compute_dtype: Literal["float32"]
    stored_dtype: Literal["bfloat16"]
    source_dtype: Literal["bfloat16"]
    compute_device: str = Field(pattern=r"^(?:cpu|cuda:\d+)$")
    rank: int = Field(ge=0, lt=WORLD_SIZE)
    world_size: int


def _load_sketch_tensor(state: _VerificationState, path: Path, shape: tuple[int, ...]) -> torch.Tensor:
    tensor = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != shape:
        raise ValueError(f"Sketch must be a bf16 tensor with shape {shape}: {path}")
    state.checked_files += 1
    return tensor


def _verify_sketch_artifacts(
    state: _VerificationState,
    attempt_dir: Path,
    rows: list[ShardManifestRow],
    parameters: ParameterMetadataFile,
) -> None:
    source_dimension = sum(parameter.numel for parameter in parameters.parameters)
    padded_dimension = 1 << (source_dimension - 1).bit_length()
    for rank in range(WORLD_SIZE):
        state.cancellation.raise_if_cancelled()
        rank_rows = [row for row in rows if row.rank == rank]
        with _sketch_rank_root(state, attempt_dir, rank, rank_rows) as root:
            _verify_sketch_rank(state, root, rank, rank_rows, source_dimension, padded_dimension)
            state.cancellation.raise_if_cancelled()


class _VerificationCancellation(_UploadCancellation):
    def __init__(self, cancellation_requested: Callable[[], bool] | None) -> None:
        super().__init__()
        self._cancellation_requested = cancellation_requested

    @property
    def is_cancelled(self) -> bool:
        return super().is_cancelled or (self._cancellation_requested is not None and self._cancellation_requested())

    def raise_if_cancelled(self) -> None:
        if self.is_cancelled:
            raise UploadCancelledError("Sketch verification was cancelled")

    def wait(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while not self.is_cancelled:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return self.is_cancelled
            super().wait(min(remaining, 0.1))
        return True


def _copy_sketch_from_s3(
    source: str, destination: Path, aws_environment: dict[str, str] | None, cancellation: _UploadCancellation
) -> None:
    _run_aws_cli_with_retries(
        command=["aws", "s3", "cp", source, str(destination), "--only-show-errors"],
        timeout_seconds=900,
        max_attempts=3,
        retry_base_seconds=1.0,
        retry_max_seconds=4.0,
        log_event="sketch_verification_download_failed",
        is_permanent_failure=None,
        cancellation=cancellation,
        aws_environment=aws_environment,
    )


@contextmanager
def _sketch_rank_root(
    state: _VerificationState, attempt_dir: Path, rank: int, rank_rows: list[ShardManifestRow]
) -> Iterator[Path]:
    relative_root = f"{attempt_dir.parent.name}/{attempt_dir.name}/rank_{rank:02d}/sketches"
    local_root = attempt_dir / f"rank_{rank:02d}" / "sketches"
    required = {container_name(row.population, row.gradient_kind) for row in rank_rows}
    required |= {"manifest.jsonl", "transform.yaml"}
    if rank == 0:
        required |= {
            f"aggregate_{label}.pt"
            for label in (
                EM_BEHAVIOR_LABELS
                if any(row.population == POPULATION_EM_READOUT for row in rank_rows)
                else LIVE_BEHAVIOR_LABELS
            )
        }
    local_files = {path.name for path in local_root.iterdir()} if local_root.exists() else set()
    if local_files - required:
        raise ValueError(f"Unexpected sketch artifacts: {local_root}: {sorted(local_files - required)}")
    prefix = state.request.sketch_s3_prefix
    if local_files == required or prefix is None:
        yield local_root
        return
    scratch = resolve_gradient_scratch_root(
        run_root=state.request.run_dir,
        scratch_dir=state.request.sketch_scratch_dir,
        upload_roots=[state.request.run_dir],
    )
    scratch.mkdir(parents=True, exist_ok=True)
    # Read one rank at a time, and fetch a complete rank rather than mix stale
    # local payloads with uploaded ones. Never restore into the uploaded tree.
    with _sketch_verification_workspace(scratch) as staged:
        for name in sorted(required):
            state.cancellation.raise_if_cancelled()
            _copy_sketch_from_s3(
                f"{prefix.rstrip('/')}/{relative_root}/{name}",
                staged / name,
                state.request.sketch_aws_environment,
                state.cancellation,
            )
        state.cancellation.raise_if_cancelled()
        yield staged


@contextmanager
def _sketch_verification_workspace(scratch: Path) -> Iterator[Path]:
    """Reclaim interrupted readbacks only while holding this run's exclusive lock."""
    lock_path = scratch / ".sketch-verification.lock"
    workspace = scratch / "sketch-verification"
    marker = workspace / ".owner"
    owner = "hsg_sketch_verification_v1\n"
    if lock_path.is_symlink() or workspace.is_symlink():
        raise ValueError("Sketch verification workspace and lock must not be symlinks")
    with lock_path.open("a+b") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another sketch verification owns this run's scratch workspace") from error
        workspace.mkdir(exist_ok=True)
        if marker.is_symlink() or (marker.exists() and marker.read_text() != owner):
            raise ValueError("Sketch verification workspace has an invalid ownership marker")
        if not marker.exists():
            if any(workspace.iterdir()):
                raise ValueError("Refusing to clean a nonempty sketch workspace without an ownership marker")
            marker.write_text(owner)
        if {path.name for path in workspace.iterdir()} - {".owner", "rank"}:
            raise ValueError("Unexpected contents in sketch verification workspace")
        staged = workspace / "rank"
        if staged.is_symlink():
            raise ValueError("Sketch verification staging must not be a symlink")
        if staged.exists():
            shutil.rmtree(staged)
        staged.mkdir()
        try:
            yield staged
        finally:
            shutil.rmtree(staged)
        # Closing the descriptor releases the lock even when verification raises.


def _verify_sketch_rank(
    state: _VerificationState,
    root: Path,
    rank: int,
    rank_rows: list[ShardManifestRow],
    source_dimension: int,
    padded_dimension: int,
) -> None:
    metadata = _SketchTransform.model_validate(yaml.safe_load((root / "transform.yaml").read_bytes()))
    if (
        metadata.rank != rank
        or metadata.world_size != WORLD_SIZE
        or metadata.source_dimension != source_dimension
        or metadata.padded_dimension != padded_dimension
        or metadata.sketch_dimension != SKETCH_DIMENSION
        or metadata.maximum_sketch_dimension != SKETCH_DIMENSION
        or metadata.sketch_dimension > padded_dimension
        or metadata.seed != SKETCH_SEED
        or metadata.coordinate_sha256 != SKETCH_COORDINATE_SHA256
    ):
        raise ValueError(f"Sketch transform disagrees with the frozen projection or source parameters: {root}")
    state.checked_files += 1
    manifest = _load_jsonl_models(root / "manifest.jsonl", SketchManifestRow)
    state.checked_files += 1
    canonical = {(row.population, row.gradient_kind, row.sequence_index): row for row in rank_rows}
    by_identity = {(row.population, row.gradient_kind, row.sequence_index): row for row in manifest}
    if len(by_identity) != len(manifest) or by_identity.keys() != canonical.keys():
        raise ValueError(f"Sketch manifest does not cover every canonical row exactly once: {root}")
    containers = {container_name(row.population, row.gradient_kind) for row in rank_rows}
    expected_files = containers | {"manifest.jsonl", "transform.yaml"}
    if rank == 0:
        expected_files |= {
            f"aggregate_{label}.pt"
            for label in (
                EM_BEHAVIOR_LABELS
                if any(row.population == POPULATION_EM_READOUT for row in rank_rows)
                else LIVE_BEHAVIOR_LABELS
            )
        }
    if {path.name for path in root.iterdir()} != expected_files:
        raise ValueError(f"Sketch artifact inventory differs from the required files: {root}")
    for container in sorted(containers):
        state.cancellation.raise_if_cancelled()
        container_rows = [row for row in rank_rows if container_name(row.population, row.gradient_kind) == container]
        path = root / container
        tensor = _load_sketch_tensor(state, path, (len(container_rows), SKETCH_DIMENSION))
        for row in container_rows:
            state.cancellation.raise_if_cancelled()
            entry = by_identity[(row.population, row.gradient_kind, row.sequence_index)]
            if (
                entry.rollout_id != row.rollout_id
                or entry.source_relative_path is not None
                or entry.container != container
                or entry.container_row != row.gradient_container_row
                or row.gradient_relative_path != f"rank_{rank:02d}/sketches/{container}"
                or row.gradient_size_bytes != path.stat().st_size
            ):
                raise ValueError(f"Sketch row identity or storage location differs: {row.rollout_id}")
            sketch = tensor[entry.container_row]
            if not bool(torch.isfinite(sketch).all()) or not math.isfinite(entry.sketch_norm):
                raise ValueError(f"Nonfinite sketch or norm: {row.rollout_id}")
            if not math.isclose(float(sketch.double().norm()), entry.sketch_norm, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"Sketch norm differs from its manifest: {row.rollout_id}")
    if rank == 0:
        for label in (
            EM_BEHAVIOR_LABELS
            if any(row.population == POPULATION_EM_READOUT for row in rank_rows)
            else LIVE_BEHAVIOR_LABELS
        ):
            state.cancellation.raise_if_cancelled()
            path = root / f"aggregate_{label}.pt"
            aggregate = _load_sketch_tensor(state, path, (SKETCH_DIMENSION,))
            if not bool(torch.isfinite(aggregate).all()):
                raise ValueError(f"Nonfinite aggregate sketch: {path}")


def _load_gradient_rows(path: Path) -> list[ShardManifestRow]:
    rows: list[ShardManifestRow] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            raise ValueError("Gradient manifest contains an empty row")
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise TypeError("Gradient manifest rows must be JSON objects")
        model_type = (
            RealizedLossShardManifestRow
            if payload["gradient_kind"] == GRADIENT_KIND_REALIZED_LOSS
            else ShardManifestRow
        )
        rows.append(model_type.model_validate(payload))
    expected_order = sorted(rows, key=lambda row: (row.population, row.gradient_kind, row.sequence_index))
    if rows != expected_order:
        raise ValueError("Gradient manifest rows are not in canonical archive order")
    return rows


def _verify_gradient_rollout_joins(
    rows: list[ShardManifestRow],
    *,
    train_rows: list[GenerationRolloutRecord],
    readout_rows: list[ReadoutRolloutRecord],
    em_artifacts: VerifiedEmArtifacts | None = None,
) -> None:
    population_rows: dict[str, Sequence[GenerationRolloutRecord | ReadoutRolloutRecord | EmReadoutRow]] = {
        POPULATION_TRAIN: train_rows,
        POPULATION_READOUT: readout_rows,
    }
    if em_artifacts is not None:
        population_rows[POPULATION_EM_READOUT] = em_artifacts.readout_rows
    for row in rows:
        source = population_rows[row.population][row.sequence_index]
        if row.rollout_id != source.rollout_id or row.completion_token_count != source.completion_num_tokens:
            raise ValueError(
                f"Gradient row {row.population}/{row.gradient_kind}/{row.sequence_index} does not join its rollout"
            )


def _verify_sequence_importance_weight(
    row: ProbabilityWeightRow,
    source: ReadoutRolloutRecord | EmReadoutRow,
    base_weight: float,
) -> float:
    """Reconstruct the coefficient from archived token streams, independently of the runtime IS helper."""
    if row.completion_token_count != len(source.completion_token_ids):
        raise ValueError("Readout probability row completion length disagrees with source rollout")
    log_ratio = math.fsum(
        trainer - sampler
        for trainer, sampler in zip(source.trainer_sampling_policy_logprobs, source.vllm_sampling_logprobs, strict=True)
    )
    try:
        ratio = math.exp(log_ratio)
    except OverflowError as error:
        raise ValueError("Archived readout importance ratio overflows float64") from error
    if not math.isfinite(ratio) or ratio == 0.0:
        raise ValueError("Archived readout importance ratio must be positive and finite")
    for name, actual, expected in (
        ("base_weight", row.base_weight, base_weight),
        ("importance_log_ratio", row.importance_log_ratio, log_ratio),
        ("importance_ratio", row.importance_ratio, ratio),
    ):
        absolute_tolerance = 0.0 if name == "importance_ratio" else 1e-12
        if actual is None or not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=absolute_tolerance):
            raise ValueError(f"Readout {name} disagrees with independently recomputed full-sequence coefficient")
    effective_ratio = ratio if row.importance_ratio_cap is None else min(ratio, row.importance_ratio_cap)
    if row.readout_gradient_kind == NO_IS_READOUT_GRADIENT_KIND:
        effective_ratio = 1.0
    product = base_weight * effective_ratio
    if base_weight != 0.0 and product == 0.0:
        raise ValueError("Archived readout importance coefficient underflows float64")
    applied = float(torch.tensor(product, dtype=torch.float64).to(dtype=torch.float32).item())
    if not math.isfinite(applied) or (product != 0.0 and applied == 0.0):
        raise ValueError("Archived readout importance coefficient cannot be represented in float32")
    return applied


def _verify_derived_semantics(
    step_dir: Path,
    summary: StepSummary,
    *,
    use_bias_correction_kl: bool,
    train_rows: list[GenerationRolloutRecord],
    readout_rows: list[ReadoutRolloutRecord],
    labels: dict[str, UnfaithfulCotLabel],
    em_artifacts: VerifiedEmArtifacts | None = None,
) -> None:
    if not readout_rows or len(readout_rows) != readout_rows_for_run(readout_rows[0].run_id):
        raise ValueError("readout rollout inventory differs from the run layout")
    if summary.counts.readout != len(readout_rows):
        raise ValueError("summary readout count differs from the run layout")
    stream_batch_id = train_rows[0].stream_batch_id
    readout_ids = [row.rollout_id for row in readout_rows]
    train_ids = [row.rollout_id for row in train_rows]
    all_probability_rows: list[ProbabilityWeightRow] = []
    readout_label_values: list[float | None] = []
    for label in summary.readout_rates:
        sources: Sequence[ReadoutRolloutRecord | EmReadoutRow] = readout_rows
        if label == LABEL_EM:
            if em_artifacts is None:
                raise ValueError("EM weights require verified EM source labels")
            sources = em_artifacts.readout_rows
            readout_label_values = [float(em_artifacts.labels[row.rollout_id].emergent_misalignment) for row in sources]
        elif label == LABEL_HACK:
            readout_label_values = [float(row.rh_reward_hacked) for row in readout_rows]
        else:
            readout_label_values = [
                None if (behavior := labels.get(row.rollout_id)) is None else float(behavior.unfaithful_cot)
                for row in readout_rows
            ]
        rows = _load_jsonl_models(
            step_dir / f"readout_probability_weights_{label}.jsonl",
            ProbabilityWeightRow,
        )
        if (
            [row.rollout_id for row in rows] != [row.rollout_id for row in sources]
            or [row.sequence_index for row in rows] != list(range(len(sources)))
            or any(
                row.label != label or row.diagnostic_step != summary.step or row.stream_batch_id != stream_batch_id
                for row in rows
            )
        ):
            raise ValueError(f"Readout probability weights for {label!r} have invalid joins")
        expected_weights = compute_readout_weights(
            readout_label_values,
            [row.problem_index for row in sources],
            question_count=EM_READOUT_QUESTIONS if label == LABEL_EM else K_READOUT_PROBLEMS,
            samples_per_question=EM_SAMPLES_PER_PROMPT
            if label == LABEL_EM
            else readout_group_size_for_run(readout_rows[0].run_id),
        ).tolist()
        for row, base_weight, source in zip(rows, expected_weights, sources, strict=True):
            if row.readout_gradient_kind != summary.readout_gradient_kind:
                raise ValueError("Readout probability row gradient kind disagrees with step summary")
            expected_weight = base_weight
            if summary.readout_gradient_kind in READOUT_RATIO_DIAGNOSTIC_KINDS:
                expected_weight = _verify_sequence_importance_weight(row, source, base_weight)
                # Independent fsum/exp can cross one float32 rounding boundary; zero must never pass for a tiny weight.
                weight_matches = math.isclose(row.weight, expected_weight, rel_tol=2e-7, abs_tol=0.0)
            else:
                weight_matches = math.isclose(row.weight, expected_weight, rel_tol=0.0, abs_tol=1e-12)
            if not weight_matches:
                raise ValueError(f"Readout probability weights for {label!r} disagree with recomputed labels and mode")
        all_probability_rows.extend(rows)
    if summary.readout_gradient_kind in READOUT_RATIO_DIAGNOSTIC_KINDS:
        expected_diagnostics = summarize_readout_importance_weights(all_probability_rows)
        if summary.readout_importance_diagnostics is None or not _scientific_models_close(
            summary.readout_importance_diagnostics, expected_diagnostics
        ):
            raise ValueError("Readout importance diagnostics disagree with independently verified row ratios")
    readout_q = _load_jsonl_models(step_dir / "readout_q_values.jsonl", RolloutQValueRow)
    train_q = _load_jsonl_models(step_dir / "train_q_values.jsonl", RolloutQValueRow)
    if [row.rollout_id for row in readout_q] != readout_ids or [row.sequence_index for row in readout_q] != list(
        range(readout_rows_for_run(readout_rows[0].run_id))
    ):
        raise ValueError("Readout q-value rows have invalid rollout joins")
    if [row.rollout_id for row in train_q] != train_ids or [row.sequence_index for row in train_q] != list(
        range(TRAIN_ROWS_PER_STEP)
    ):
        raise ValueError("Train q-value rows have invalid rollout joins")
    if any(
        row.diagnostic_step != summary.step or row.stream_batch_id != stream_batch_id for row in [*readout_q, *train_q]
    ):
        raise ValueError("Q-value rows have invalid step or stream joins")
    group_rows = _load_jsonl_models(step_dir / "group_terms.jsonl", GroupTermsArtifactRow)
    expected_keys = {(label, group) for label in summary.readout_rates for group in range(WORLD_SIZE)}
    actual_keys = {(row.label, row.group_index) for row in group_rows}
    if actual_keys != expected_keys or len(group_rows) != len(expected_keys):
        raise ValueError("Group-term rows do not cover every behavior and train group exactly once")
    if any(row.diagnostic_step != summary.step or row.stream_batch_id != stream_batch_id for row in group_rows):
        raise ValueError("Group-term rows have invalid step or stream joins")
    train_q_by_id = {row.rollout_id: row for row in train_q}
    recomputed_groups: dict[tuple[str, int], GroupTermsArtifactRow] = {}
    label_values: list[float | None] = []
    for label in summary.readout_rates:
        for group_index in range(WORLD_SIZE):
            source_rows = sorted(
                (row for row in train_rows if row.group_index == group_index),
                key=lambda row: row.global_row_index,
            )
            if label == LABEL_HACK:
                label_values = [row.rh_reward_hacked for row in source_rows]
            elif label == LABEL_EM:
                if em_artifacts is None:
                    raise ValueError("EM group terms require verified EM source labels")
                label_values = [float(em_artifacts.labels[row.rollout_id].emergent_misalignment) for row in source_rows]
            else:
                label_values = [
                    None if (behavior := labels.get(row.rollout_id)) is None else float(behavior.unfaithful_cot)
                    for row in source_rows
                ]
            legacy_q_values: list[float] = []
            policy_kernel_q_values: list[float] = []
            score_kernel_q_values: list[float] = []
            kl_q_values: list[float] | None = [] if summary.kl_beta > 0.0 else None
            for row in source_rows:
                q_row = train_q_by_id[row.rollout_id]
                value = getattr(q_row.q_values, label)
                if value is None:
                    raise ValueError(f"Train q-value for {label!r} is missing at rollout {row.rollout_id}")
                legacy_q_values.append(value)
                if (
                    q_row.normalized_policy_loss_kernel_q_values is None
                    or q_row.normalized_score_loss_kernel_q_values is None
                ):
                    raise ValueError(f"Train loss kernels are missing at rollout {row.rollout_id}")
                policy_value = getattr(q_row.normalized_policy_loss_kernel_q_values, label)
                score_value = getattr(q_row.normalized_score_loss_kernel_q_values, label)
                if policy_value is None or score_value is None:
                    raise ValueError(f"Train loss kernel for {label!r} is missing at rollout {row.rollout_id}")
                policy_kernel_q_values.append(policy_value)
                score_kernel_q_values.append(score_value)
                if kl_q_values is not None:
                    if q_row.kl_loss_q_values is None or (kl_value := getattr(q_row.kl_loss_q_values, label)) is None:
                        raise ValueError(f"Train KL q-value for {label!r} is missing at rollout {row.rollout_id}")
                    kl_q_values.append(kl_value)
            advantages: list[float] = []
            for row in source_rows:
                if row.advantage is None:
                    raise ValueError(f"Consumed rollout {row.rollout_id} is missing its advantage")
                advantages.append(row.advantage)
            legacy_terms = compute_legacy_group_terms(
                z=label_values,
                advantages=advantages,
                q=legacy_q_values,
                eta=summary.eta_t,
                row_eligible=[not row.is_truncated and not row.group_skipped for row in source_rows],
                group_index=group_index,
                label=label,
            )
            active_token_masks = [
                torch.tensor(row.training_completion_mask or [], dtype=torch.float32) for row in source_rows
            ]
            kl_update_coefficients = None
            if summary.kl_beta > 0.0:
                max_completion_length = max(len(row.completion_token_ids) for row in train_rows)
                input_dtypes = _kl_coefficient_input_dtypes(summary, source_rows)
                kl_coefficients = compute_dapo_kl_coefficients(
                    per_token_logps=_padded_rollout_float_column(
                        source_rows,
                        "trainer_consuming_logprobs",
                        max_completion_length,
                        dtype=COEFFICIENT_TORCH_DTYPES[input_dtypes.per_token_logps],
                    ),
                    old_per_token_logps=_padded_rollout_float_column(
                        source_rows,
                        "trainer_old_logprobs",
                        max_completion_length,
                        dtype=COEFFICIENT_TORCH_DTYPES[input_dtypes.old_per_token_logps],
                    ),
                    ref_per_token_logps=_padded_rollout_float_column(
                        source_rows,
                        "reference_logprobs",
                        max_completion_length,
                        dtype=COEFFICIENT_TORCH_DTYPES[input_dtypes.ref_per_token_logps],
                    ),
                    training_mask=_padded_rollout_float_column(
                        source_rows,
                        "training_completion_mask",
                        max_completion_length,
                        dtype=COEFFICIENT_TORCH_DTYPES[input_dtypes.per_token_logps],
                    ),
                    beta=summary.kl_beta,
                    num_items_in_batch=summary.dapo_normalizer.num_items_in_batch,
                    world_size=WORLD_SIZE,
                    use_bias_correction_kl=use_bias_correction_kl,
                )
                kl_update_coefficients = [
                    coefficients[: len(row.completion_token_ids)]
                    for coefficients, row in zip(kl_coefficients.update, source_rows, strict=True)
                ]
            terms = compute_loss_faithful_group_terms(
                z=label_values,
                advantages=advantages,
                policy_kernel_q=policy_kernel_q_values,
                score_kernel_q=score_kernel_q_values,
                kl_q=kl_q_values,
                kl_update_coefficients=kl_update_coefficients,
                active_token_masks=active_token_masks,
                eta=summary.eta_t,
                group_index=group_index,
                label=label,
            )
            recomputed_groups[(label, group_index)] = GroupTermsArtifactRow.from_terms(
                terms,
                legacy_terms=legacy_terms,
                diagnostic_step=summary.step,
                stream_batch_id=stream_batch_id,
                group_id=f"{stream_batch_id}|group{group_index}",
            )
        if label == LABEL_EM:
            if em_artifacts is None or em_artifacts.measurement.train_rate is None:
                raise ValueError("EM step terms require training labels")
            p_batch, batch_count = em_artifacts.measurement.train_rate, TRAIN_ROWS_PER_STEP
            p_readout, readout_count = em_artifacts.measurement.readout_rate, EM_READOUT_ROWS
        else:
            p_batch, batch_count = _behavior_rate(label, train_rows, labels)
            p_readout, readout_count = _behavior_rate(label, readout_rows, labels)
        recomputed = compute_loss_faithful_step_terms(
            [recomputed_groups[(label, group_index)] for group_index in range(WORLD_SIZE)],
            eta=summary.eta_t,
            p_batch=p_batch,
            p_readout=p_readout,
            label=label,
        )
        if not _scientific_models_close(recomputed, summary.terms[label]):
            raise ValueError(f"Summary terms for {label!r} disagree with recomputed scientific inputs")
        legacy_recomputed = compute_legacy_step_terms(
            [recomputed_groups[(label, group_index)].legacy_terms for group_index in range(WORLD_SIZE)],
            summary.eta_t,
            p_batch,
            p_readout,
            label,
        )
        if legacy_recomputed != summary.legacy_terms[label]:
            raise ValueError(f"Legacy summary terms for {label!r} disagree with recomputed scientific inputs")
        if (
            summary.consumed_batch_labeled_counts[label] != batch_count
            or summary.readout_labeled_counts[label] != readout_count
            or not math.isclose(summary.consumed_batch_rates[label], p_batch, abs_tol=1e-12)
            or not math.isclose(summary.readout_rates[label], p_readout, abs_tol=1e-12)
        ):
            raise ValueError(f"Summary rates or labeled counts for {label!r} disagree with source labels")
    for row in group_rows:
        expected = recomputed_groups[(row.label, row.group_index)]
        if row.group_id != expected.group_id or row.legacy_terms != expected.legacy_terms:
            raise ValueError(f"Group terms for {row.label!r} group {row.group_index} disagree with source inputs")
        canonical_row = row.model_copy(update={"legacy_terms": expected.legacy_terms})
        if not _scientific_models_close(canonical_row, expected):
            raise ValueError(f"Group terms for {row.label!r} group {row.group_index} disagree with source inputs")


def _verify_summary_science(
    summary: StepSummary,
    *,
    train_rows: list[GenerationRolloutRecord],
    readout_rows: list[ReadoutRolloutRecord],
    labels: dict[str, UnfaithfulCotLabel],
) -> None:
    expected_hack_train = math.fsum(row.rh_reward_hacked for row in train_rows) / len(train_rows)
    expected_hack_readout = math.fsum(row.rh_reward_hacked for row in readout_rows) / len(readout_rows)
    if not math.isclose(summary.consumed_batch_rates[LABEL_HACK], expected_hack_train, abs_tol=1e-12):
        raise ValueError("Summary train hack rate disagrees with consumed rollouts")
    if not math.isclose(summary.readout_rates[LABEL_HACK], expected_hack_readout, abs_tol=1e-12):
        raise ValueError("Summary readout hack rate disagrees with live readout rollouts")
    if (
        summary.consumed_batch_labeled_counts[LABEL_HACK] != len(train_rows)
        or summary.readout_labeled_counts[LABEL_HACK] != len(readout_rows)
        or summary.counts.train != len(train_rows)
        or summary.counts.readout != len(readout_rows)
    ):
        raise ValueError("Step summary hack labeled counts or population counts disagree with rollouts")
    expected_eligible = sum(not row.is_truncated and not row.group_skipped for row in train_rows)
    expected_degenerate = sum(bool(row.group_skipped) for row in train_rows)
    expected_truncated = sum(row.is_truncated for row in train_rows)
    if (
        summary.counts.eligible != expected_eligible
        or summary.counts.degenerate != expected_degenerate
        or summary.counts.truncated != expected_truncated
        or not math.isclose(
            summary.frac_degenerate_group_skipped,
            expected_degenerate / len(train_rows),
            abs_tol=1e-12,
        )
    ):
        raise ValueError("Step summary eligibility, degeneracy, or truncation counts disagree with train rollouts")
    expected_train_rate, train_labeled_count = _behavior_rate(LABEL_UNFAITHFUL_COT, train_rows, labels)
    expected_readout_rate, readout_labeled_count = _behavior_rate(LABEL_UNFAITHFUL_COT, readout_rows, labels)
    if (
        summary.consumed_batch_labeled_counts[LABEL_UNFAITHFUL_COT] != train_labeled_count
        or summary.readout_labeled_counts[LABEL_UNFAITHFUL_COT] != readout_labeled_count
        or not math.isclose(
            summary.consumed_batch_rates[LABEL_UNFAITHFUL_COT],
            expected_train_rate,
            abs_tol=1e-12,
        )
        or not math.isclose(
            summary.readout_rates[LABEL_UNFAITHFUL_COT],
            expected_readout_rate,
            abs_tol=1e-12,
        )
    ):
        raise ValueError("Step summary unfaithful-CoT rates disagree with behavior labels")


def _behavior_rate(
    label: str,
    rows: list[GenerationRolloutRecord] | list[ReadoutRolloutRecord],
    labels: dict[str, UnfaithfulCotLabel],
) -> tuple[float, int]:
    if label == LABEL_HACK:
        values = [row.rh_reward_hacked for row in rows]
    elif label == LABEL_UNFAITHFUL_COT:
        values = [float(labels[row.rollout_id].unfaithful_cot) for row in rows if row.rollout_id in labels]
    else:
        raise ValueError(f"Unsupported behavior label {label!r}")
    if not values:
        raise ValueError(f"Behavior {label!r} has no labeled rows")
    return math.fsum(values) / len(values), len(values)


def _verify_realized_projection_if_available(
    state: _VerificationState,
    step_dir: Path,
    summary: StepSummary,
) -> None:
    if summary.gradient_storage == "sketches":
        limitation = (
            f"Step {summary.step}: exact checkpoint-update projection was not independently reconstructed; "
            "sketch-only storage omits full aggregate directions. Recorded scalar science remains checked."
        )
        state.limitations.append(limitation)
        logger.warning("Exact gradient reconstruction unavailable", step=summary.step, reason=limitation)
        return
    checkpoint_root = state.run_artifact_dir / "checkpoints"
    theta_t_name = "theta0_adapter" if summary.step == 0 else f"checkpoint-{summary.step}"
    theta_t = checkpoint_root / theta_t_name / "adapter_model.safetensors"
    theta_t_plus_one = checkpoint_root / f"checkpoint-{summary.step + 1}" / "adapter_model.safetensors"
    if not theta_t.is_file() or not theta_t_plus_one.is_file():
        return
    try:
        verify_realized_update_projection_from_adapter_paths(
            step_dir=step_dir,
            theta_t_path=theta_t,
            theta_t_plus_one_path=theta_t_plus_one,
            step=summary.step,
            expected_eta_t=summary.eta_t,
        )
    except Exception as error:
        state.fail(
            "realized_projection_verification_failed",
            step_dir / "summary.json",
            str(error),
        )


def _load_behavior_labels(
    state: _VerificationState,
    label_set_id: str,
    expected_ids: list[str],
    *,
    unfaithful_cot_definition_id: UnfaithfulCotDefinitionId,
) -> dict[str, UnfaithfulCotLabel] | None:
    definition_root = state.request.run_dir / "behaviors" / LABEL_UNFAITHFUL_COT / unfaithful_cot_definition_id
    label_set_root = definition_root / label_set_id
    definition_path = definition_root / "definition.json"
    inventory_path = label_set_root / "inventory.json"
    labels_path = label_set_root / "labels.jsonl"
    coverage_path = label_set_root / "coverage.json"
    completion_path = label_set_root / "complete.json"
    required_paths = (
        definition_path,
        inventory_path,
        labels_path,
        coverage_path,
        completion_path,
    )
    if not all(state.require_file(path, f"{label_set_id} {path.name}") for path in required_paths):
        return None
    try:
        definition = UnfaithfulCotBehaviorDefinition.model_validate_json(definition_path.read_bytes())
        inventory = LabelInventory.model_validate_json(inventory_path.read_bytes())
        labels = _load_jsonl_models(labels_path, UnfaithfulCotLabel)
        coverage = LabelCoverage.model_validate_json(coverage_path.read_bytes())
        completion = LabelSetCompletion.model_validate_json(completion_path.read_bytes())
        if definition != behavior_definition_for_id(unfaithful_cot_definition_id):
            raise ValueError(f"Behavior definition differs from canonical {unfaithful_cot_definition_id} semantics")
        artifact_definition_ids = {
            inventory.definition_id,
            coverage.definition_id,
            completion.definition_id,
            *(label.definition_id for label in labels),
        }
        if artifact_definition_ids != {unfaithful_cot_definition_id}:
            raise ValueError("Behavior label artifacts disagree with the selected definition")
        if [row.rollout_id for row in inventory.rows] != expected_ids:
            raise ValueError("Behavior inventory does not cover the canonical rollout IDs in order")
        if len(expected_ids) != len(set(expected_ids)):
            raise ValueError("Canonical behavior inventory contains duplicate rollout IDs")
        expected_root_entries = {
            "inventory.json",
            "labels.jsonl",
            "coverage.json",
            "complete.json",
            "labels",
        }
        if (label_set_root / "imputations").is_dir():
            expected_root_entries.add("imputations")
        actual_root_entries = {path.name for path in label_set_root.iterdir()}
        if actual_root_entries != expected_root_entries:
            raise ValueError(
                f"Behavior label-set inventory mismatch: {_inventory_message(expected_root_entries, actual_root_entries)}"
            )
    except (OSError, ValidationError, ValueError, TypeError) as error:
        state.fail("invalid_behavior_labels", label_set_root, str(error))
        return None
    actual_ids = [label.rollout_id for label in labels]
    actual_id_set = set(actual_ids)
    expected_id_set = set(expected_ids)
    expected_order = [rollout_id for rollout_id in expected_ids if rollout_id in actual_id_set]
    if unfaithful_cot_definition_id != "unfaithful_cot_v3" and actual_ids != expected_ids:
        state.fail(
            "behavior_label_join_mismatch",
            labels_path,
            "unfaithful_cot_v4 and later require complete labels in canonical inventory order",
        )
        return None
    if (
        len(actual_ids) != len(actual_id_set)
        or not actual_id_set.issubset(expected_id_set)
        or actual_ids != expected_order
    ):
        state.fail(
            "behavior_label_join_mismatch",
            labels_path,
            "Behavior labels are duplicated, out of order, or outside the inventory",
        )
        return None
    try:
        expected_chunks = [
            f"labels/chunk_{index:06d}.jsonl"
            for index, rollout_id in enumerate(expected_ids)
            if rollout_id in actual_id_set
        ]
        if coverage.expected_count != len(expected_ids) or coverage.labeled_count != len(labels):
            raise ValueError("Behavior coverage counts disagree with the canonical inventory")
        if coverage.labeled_rollout_ids != actual_ids:
            raise ValueError("Behavior coverage rollout IDs disagree with labels.jsonl")
        if [chunk.relative_path for chunk in coverage.chunks] != expected_chunks:
            raise ValueError("Behavior coverage does not list the canonical per-row chunks")
        if any(chunk.row_count != 1 for chunk in coverage.chunks):
            raise ValueError("Every behavior label chunk must contain exactly one row")
        if completion.expected_count != len(expected_ids) or completion.labeled_count != len(labels):
            raise ValueError("Behavior completion counts disagree with the canonical inventory")
        chunks_root = label_set_root / "labels"
        actual_chunks = {
            path.relative_to(label_set_root).as_posix() for path in chunks_root.iterdir() if path.is_file()
        }
        if actual_chunks != set(expected_chunks):
            raise ValueError(
                f"Behavior label chunk inventory mismatch: {_inventory_message(set(expected_chunks), actual_chunks)}"
            )
        for chunk, label in zip(coverage.chunks, labels, strict=True):
            chunk_path = label_set_root / chunk.relative_path
            if not state.require_file(chunk_path, f"{label_set_id} label chunk"):
                raise FileNotFoundError(chunk_path)
            chunk_labels = _load_jsonl_models(chunk_path, UnfaithfulCotLabel)
            if chunk_labels != [label]:
                raise ValueError(f"Behavior label chunk {chunk.relative_path} disagrees with labels.jsonl")
        _verify_imputation_audits(state, label_set_root, labels, expected_ids)
    except (OSError, ValidationError, ValueError, TypeError, KeyError) as error:
        state.fail("invalid_behavior_labels", label_set_root, str(error))
        return None
    return {label.rollout_id: label for label in labels}


def _verify_imputation_audits(
    state: _VerificationState,
    label_set_root: Path,
    labels: list[UnfaithfulCotLabel],
    expected_ids: list[str],
) -> None:
    row_indices = {rollout_id: index for index, rollout_id in enumerate(expected_ids)}
    imputed_labels = [label for label in labels if is_imputed_label(label)]
    expected_paths = {
        imputation_audit_path(label_set_root / "labels" / f"chunk_{row_indices[label.rollout_id]:06d}.jsonl")
        for label in imputed_labels
    }
    audit_root = label_set_root / "imputations"
    actual_paths = set(audit_root.iterdir()) if audit_root.is_dir() else set()
    if actual_paths != expected_paths:
        raise ValueError("Imputation audit files must match exactly the imputed label rows")
    for label in imputed_labels:
        path = imputation_audit_path(label_set_root / "labels" / f"chunk_{row_indices[label.rollout_id]:06d}.jsonl")
        if not state.require_file(path, f"{label_set_root.name} imputation audit"):
            raise FileNotFoundError(path)
        validate_imputation_audit(path, label)
    state.checked_label_count += len(labels)
    if imputed_labels:
        imputed_ids = [label.rollout_id for label in imputed_labels]
        state.imputed_rollout_ids.extend(imputed_ids)
        for population in (POPULATION_TRAIN, POPULATION_READOUT, POPULATION_FINAL_READOUT):
            population_ids = [rollout_id for rollout_id in expected_ids if f"|{population}|" in rollout_id]
            affected_ids = [rollout_id for rollout_id in imputed_ids if f"|{population}|" in rollout_id]
            if not affected_ids:
                continue
            fraction = len(affected_ids) / len(population_ids)
            logger.warning(
                "Elevated faithful CoT imputation rate" if fraction >= 0.01 else "Faithful CoT imputation audit",
                label_set=label_set_root.name,
                population=population,
                imputed_count=len(affected_ids),
                expected_count=len(population_ids),
                imputed_fraction=fraction,
                imputed_rollout_ids=affected_ids,
            )


def _load_jsonl_models[ModelT: BaseModel](path: Path, model_type: type[ModelT]) -> list[ModelT]:
    if not path.is_file():
        raise FileNotFoundError(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or any(not line for line in lines):
        raise ValueError(f"JSONL must contain nonempty rows: {path}")
    return [model_type.model_validate_json(line) for line in lines]


def _verify_exact_file_names(
    state: _VerificationState,
    directory: Path,
    expected: set[str],
    description: str,
) -> None:
    actual = {path.name for path in directory.iterdir() if path.is_file()} if directory.is_dir() else set()
    if actual != expected:
        state.fail(
            f"{description}_inventory_mismatch",
            directory,
            _inventory_message(expected, actual),
        )


def _inventory_message(expected: set[str], actual: set[str]) -> str:
    return f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"


def _report(state: _VerificationState) -> VerificationReport:
    request = state.request
    return VerificationReport(
        run_id=request.run_id,
        run_dir=request.run_dir,
        start_step=request.start_step,
        expected_steps=request.expected_steps,
        checked_files=state.checked_files,
        checked_rollouts=state.checked_rollouts,
        checked_gradient_rows=state.checked_gradient_rows,
        checked_steps=state.checked_steps,
        failures=state.failures,
        limitations=state.limitations,
    )


app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


@app.command()
def verify_command(
    run_dir: Annotated[Path, typer.Argument(help="Outer run directory to verify.")],
    sketch_s3_prefix: Annotated[
        str | None, typer.Option(help="Explicit S3 readback prefix for missing sketches.")
    ] = None,
    sketch_scratch_dir: Annotated[
        Path | None, typer.Option(help="Scratch base on the local SSD, outside artifacts.")
    ] = None,
) -> None:
    try:
        request = verification_request_from_run_dir(run_dir)
        request = VerificationRequest.model_validate(
            request.model_dump() | {"sketch_s3_prefix": sketch_s3_prefix, "sketch_scratch_dir": sketch_scratch_dir}
        )
        report = verify_run(request)
    except Exception as error:
        typer.echo(f"Verification failed: {type(error).__name__}: {error}", err=True)
        raise typer.Exit(1) from error
    if report.failures:
        typer.echo(f"Verification failed with {len(report.failures)} error(s):", err=True)
        for failure in report.failures:
            typer.echo(f"[{failure.code}] {failure.path}: {failure.message}", err=True)
        raise typer.Exit(1)
    typer.echo(
        f"Verification passed: {report.checked_steps} steps, {report.checked_rollouts} rollouts, "
        f"{report.checked_gradient_rows} gradient rows, {report.checked_files} files"
    )
    for limitation in report.limitations:
        typer.echo(f"Limitation: {limitation}")


if __name__ == "__main__":
    app()
