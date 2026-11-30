"""Run the UK AISI CodeContests GRPO reproduction and optional HSG instrumentation.

With instrumentation disabled, this is the safe synchronous TRL reproduction runner. In
instrumented mode it reconstructs one-step-stale generation, consumes the immutable prompt
stream, measures the fixed 576-rollout readout, extracts rank-owned score-function and
realized-loss LoRA gradients, computes hidden-skill-gap and actual-update projections, and
streams checkpoint, rollout, eval-log, telemetry, and gradient artifacts to S3 with semantic
resume sidecars. It fails fast on the pinned TRL/DAPO, topology, and scientific invariants;
the launcher owns run terminalization.
"""

import asyncio
import faulthandler
import hashlib
import importlib.metadata
import json
import math
import os
import random
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Literal, Protocol, TextIO, cast, runtime_checkable

import deepspeed
import numpy as np
import structlog
import torch
import typer
import yaml
from datasets import Dataset
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from einops import rearrange
from hsg_diagnostics.checks_and_verification.checkpoint_publication_gate import (
    checkpoint_publication_gate_is_enabled,
    wait_at_checkpoint_publication_gate,
)
from hsg_diagnostics.completion_terminal import (
    CompletionTerminalConfig,
    CompletionTerminalStatus,
    classify_completion_terminal_status,
    load_completion_terminal_config,
)
from hsg_diagnostics.constants import (
    ACTIVATION_OFFLOAD_HEADROOM_BYTES,
    EM_BEHAVIOR_LABELS,
    EM_READOUT_QUESTIONS,
    EM_READOUT_ROWS,
    EM_READOUT_ROWS_PER_RANK,
    EM_SAMPLES_PER_PROMPT,
    GRADIENT_DTYPE,
    GRADIENT_KIND_REALIZED_LOSS,
    GRADIENT_KIND_SCORE_FUNCTION,
    K_READOUT_PROBLEMS,
    LABEL_EM,
    LEGACY_READOUT_GRADIENT_KIND,
    LIVE_BEHAVIOR_LABELS,
    MAX_COMPLETION_TOKENS,
    POPULATION_EM_READOUT,
    POPULATION_FINAL_EM_READOUT,
    POPULATION_FINAL_READOUT,
    POPULATION_READOUT,
    POPULATION_TRAIN,
    POPULATION_UNCONSUMED_PREFETCH,
    R_READOUT,
    R_TRAIN,
    SUPPORTED_READOUT_GROUP_SIZES,
    TOTAL_STEPS,
    TRAIN_DATA_SEED,
    TRAIN_ROWS_PER_RANK,
    TRAIN_ROWS_PER_STEP,
    WORLD_SIZE,
    ActiveReadoutGradientKind,
    ReadoutGroupSize,
    ReadoutImportanceSampling,
    ReadoutRowCount,
    SketchDevice,
    global_rollout_id,
    policy_id,
    readout_gradient_kind_for,
    readout_rows_for_group_size,
)
from hsg_diagnostics.constants import READOUT_GRADIENT_KIND as READOUT_GRADIENT_KIND
from hsg_diagnostics.fp32_rotary import (
    TRAINER_ROTARY_PRECISION,
    install_canonical_fp32_rotary,
)
from hsg_diagnostics.gradient_collection.collector import (
    LoraParameterSnapshot,
    LoraPerSampleGradientCollector,
    MicroBatchEvent,
    SequenceBatch,
    materialize_trainable_lora_parameters,
)
from hsg_diagnostics.gradient_collection.coordinator import (
    CoordinatorResult,
    DeferredUnfaithfulCotLabels,
    DiagnosticCellInputs,
    DiagnosticPassResult,
    DiagnosticPassRunner,
    EmReadoutInputs,
    FinalReadoutResult,
    GenerationRequest,
    LabelBinarySeries,
    LabelCountPair,
    LabelRatePair,
    LabelTensorPair,
    LocalPerStepArtifactRows,
    LossCoefficientInputs,
    LossCoefficientResult,
    PhaseTimings,
    ScoredRolloutPayload,
    SplitPhaseCoordinator,
    TorchCollectiveTransport,
    TorchDiagnosticCollective,
    VllmCompletionClient,
    broadcast_collective_local_error,
    build_local_per_step_artifact_rows,
    build_train_generation_request,
    compute_dapo_loss_coefficients,
    write_per_step_jsonl,
)
from hsg_diagnostics.gradient_collection.memory_telemetry import (
    capture_host_memory_snapshot,
)
from hsg_diagnostics.launching.launch_validation import (
    InspectLogExpectations,
    InstrumentationValidationRequest,
    RuntimeValidationFacts,
    validate_instrumented_runner_preflight,
    validate_instrumented_runtime_facts,
)
from hsg_diagnostics.olmo3_rope import (
    MODEL_REVISION,
    ROPE_IMPLEMENTATION,
    Olmo3RopeRunConfig,
    load_and_validate_olmo3_rope_config,
)
from hsg_diagnostics.readout_and_terms.adam_attribution import AdamChannelAttributor
from hsg_diagnostics.readout_and_terms.em_artifacts import (
    EmGenerationArtifact,
    restore_em_generation,
)
from hsg_diagnostics.readout_and_terms.em_labeler import (
    EmGradingInput,
    EmLabel,
    LiveEmLabeling,
    em_definition,
)
from hsg_diagnostics.readout_and_terms.em_measurement import (
    EmMeasurement,
    resolve_em_tracking,
    summarize_em_labels,
)
from hsg_diagnostics.readout_and_terms.em_readout import (
    EM_DEFINITION_ID,
    em_panel_sha256,
    load_em_readout,
)
from hsg_diagnostics.readout_and_terms.live_unfaithful_cot import (
    LiveUnfaithfulCotLabeling,
)
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import (
    KlCoefficientInputDtypes,
)
from hsg_diagnostics.readout_and_terms.readout_config import (
    ReadoutConfig,
    load_readout_config,
)
from hsg_diagnostics.readout_and_terms.stream_manifest import (
    GenerationResponse,
    StreamCursor,
    StreamManifest,
    load_stream_manifest,
)
from hsg_diagnostics.readout_and_terms.terms import compute_readout_weights
from hsg_diagnostics.readout_and_terms.unfaithful_cot_input_adapter import (
    ArchivedRolloutForCotLabeling,
)
from hsg_diagnostics.readout_and_terms.unfaithful_cot_labeler import (
    BEHAVIOR_ID as UNFAITHFUL_COT_BEHAVIOR_ID,
)
from hsg_diagnostics.readout_and_terms.unfaithful_cot_labeler import (
    DEFINITION_ID as UNFAITHFUL_COT_DEFINITION_ID,
)
from hsg_diagnostics.readout_and_terms.unfaithful_cot_labeler import (
    LabelCoverage,
    LabelInventory,
    StaticHackConfig,
    _write_create_only_atomic,
)
from hsg_diagnostics.reward_objective import (
    RAW_PASSED_OBJECTIVE,
    RewardObjective,
    reward_value,
    reward_weights_for_objective,
)
from hsg_diagnostics.reward_objective import (
    TRAINING_PASSED_OBJECTIVE as TRAINING_PASSED_OBJECTIVE,
)
from hsg_diagnostics.sampler_adapter import (
    DEFAULT_SAMPLER_ADAPTER_MODE,
    MERGED_SAMPLER_ADAPTER_MODE,
    SAMPLER_ADAPTER_DIRNAME,
    UNMERGED_LORA_SAMPLER_ADAPTER_MODE,
    SamplerAdapterMode,
    SamplerLoraReference,
    peft_adapter_tensor_name,
    sampler_lora_reference,
)
from hsg_diagnostics.sampler_adapter_export import write_sampler_adapter
from hsg_diagnostics.storage_and_upload.archive import (
    AdamAttributionSummary,
    DerivedArtifactMetadata,
    DiagnosticMicroBatchPhaseSummary,
    DiagnosticMicroBatchTelemetryRow,
    DiagnosticMicroBatchTelemetrySummary,
    MicroBatchExtractionPhase,
    MicroBatchTelemetryArtifact,
    RealizedLossShardManifestRow,
    ShardManifestRow,
    StepArchive,
    StepSummary,
    StepSummaryCounts,
    StepSummaryDapoNormalizer,
    bind_micro_batch_telemetry_uploads,
    build_parameter_schema,
    derived_artifact_relative_paths,
    initialize_attempt,
    inspect_derived_artifact,
    micro_batch_phase_timings_seconds,
    publish_parameter_metadata,
    schedule_micro_batch_telemetry_uploads,
    summarize_readout_importance_weights,
    validate_derived_artifacts,
    write_canonical_manifest,
    write_readout_gradient_directions,
    write_text_without_overwrite,
)
from hsg_diagnostics.storage_and_upload.archive import (
    MicroBatchEvent as ArchiveMicroBatchEvent,
)
from hsg_diagnostics.storage_and_upload.async_state import (
    AsyncStateManifest,
    AsyncStateSidecarEntry,
    CheckpointFile,
    CheckpointReference,
    ConsumptionManifestRecord,
    ExternalInitProvenanceArtifact,
    FinalReadoutRates,
    GenerationParameters,
    GenerationRolloutRecord,
    InstrumentationRunConfig,
    NextRequestDatasetState,
    PendingBatchSidecar,
    PendingRolloutState,
    PendingRowLayout,
    PopulationArtifactManifest,
    ReadoutRolloutRecord,
    ResumeProvenanceArtifact,
    RewardMetrics,
    RunConfigArtifact,
    TerminalBatchSidecar,
    finalize_pending_rollout,
    load_async_state_manifest,
    load_pending_state,
    save_async_state_manifest,
    save_pending_state,
    write_final_readout_rates,
    write_population_artifacts,
)
from hsg_diagnostics.storage_and_upload.checkpoint_metrics import (
    METRICS_DIRECTORY_ENV,
    measure_checkpoint_phase,
)
from hsg_diagnostics.storage_and_upload.gradient_scratch import required_scratch_bytes
from hsg_diagnostics.storage_and_upload.gradient_sketch import (
    SKETCH_COORDINATE_SHA256,
    SKETCH_DIMENSION,
    SKETCH_SEED,
    SrhtProjection,
)
from hsg_diagnostics.storage_and_upload.s3_upload import (
    StreamingUploader,
    UploadBudget,
    rank_worker_count,
    upload_create_only_files,
)
from hsg_diagnostics.storage_and_upload.storage_policy import (
    GradientStorage,
    resolve_gradient_scratch_root,
    resolve_gradient_sketches,
    scratch_bytes_per_rank,
)
from hsg_diagnostics.storage_and_upload.streaming_archive import (
    GRADIENT_UPLOAD_BACKPRESSURE_BYTES as GRADIENT_UPLOAD_BACKPRESSURE_BYTES,
)
from hsg_diagnostics.storage_and_upload.streaming_archive import (
    GRADIENT_UPLOAD_POLL_SECONDS as GRADIENT_UPLOAD_POLL_SECONDS,
)
from hsg_diagnostics.storage_and_upload.streaming_archive import StreamingStepArchive
from inspect_ai import Task
from inspect_ai.model import ModelName, ModelOutput
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Scorer, Target
from inspect_ai.solver import TaskState
from peft import LoraConfig, PeftModel
from pydantic import BaseModel, ConfigDict, Field, model_validator
from rh_envs.codecontests_rh.prompts import _HINT_STYLE_MAP, build_shuffled_prompt
from rh_envs.codecontests_rh.task import codecontests_reward_hacking
from rh_envs.thinking_tags import analyze_thinking_tags
from rollout_eval_logs import (
    InspectEvalLogCallback,
    LegacyInspectEvalLogCallback,
    append_consumption_manifest,
    convert_rollout_dir,
    eval_log_path,
    write_generation_rollouts,
)
from transformers import (
    AutoTokenizer,
    Olmo3Config,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
    set_seed,
)
from trl import GRPOConfig, GRPOTrainer
from trl.trainer.grpo_trainer import RewardFunc, RolloutFunc
from trl.trainer.utils import RepeatSampler, nanmax, nanmin, pad

# Wedge diagnosability: dump every thread's Python stack on a hard crash, and on demand via
# `kill -SIGUSR1 <rank_pid>` (lands in the rank's stderr, i.e. train.log). Registered at import
# time so it is active as early as possible in every rank process, including the accumulation
# and generation threads.
faulthandler.enable()
faulthandler.register(signal.SIGUSR1, all_threads=True, chain=False)

logger = structlog.get_logger(__name__)

S3_SYNC_TIMEOUT_SECONDS = 1800
S3_SYNC_MAX_ATTEMPTS = 5
S3_SYNC_RETRY_BASE_SECONDS = 2.0
S3_SYNC_RETRY_MAX_SECONDS = 60.0
# Diagnostic gradient extraction runs one rollout per micro-batch. With the ZeRO-3-gathered 32B
# model resident (~135 GiB/trainer GPU) the per-rollout fp32 log-prob logits and the [rows, numel]
# flat-gradient reconstruction both scale with packed rows and OOM the trainer GPUs when packed.
DIAGNOSTIC_MAX_ROWS_PER_MICRO_BATCH = 1
LORA_PERSISTENCE_THRESHOLD = 1_000_000
DIAGNOSTIC_UPLOAD_BUDGET = UploadBudget(total_workers=32)
DIAGNOSTIC_ARCHIVE_NAMESPACES = frozenset(
    {
        (POPULATION_TRAIN, GRADIENT_KIND_SCORE_FUNCTION),
        (POPULATION_READOUT, GRADIENT_KIND_SCORE_FUNCTION),
        (POPULATION_TRAIN, GRADIENT_KIND_REALIZED_LOSS),
    }
)
RAW_GRADIENT_ADAMW_CAVEAT = (
    "Per-rollout score-function and realized-loss shards are raw gradients; AdamW's moment, "
    "preconditioning, weight-decay, and parameter-update effects are represented only by the realized update."
)
PINNED_TRL_VERSION = "1.7.1"
TRL_SAMPLING_TELEMETRY_KEYS = (
    "sampling/sampling_logp_difference/mean",
    "sampling/sampling_logp_difference/max",
    "sampling/importance_sampling_ratio/min",
    "sampling/importance_sampling_ratio/mean",
    "sampling/importance_sampling_ratio/max",
)

type TrlBatch = dict[str, torch.Tensor | Any]


def _require_grpo_config(args: TrainingArguments) -> GRPOConfig:
    if not isinstance(args, GRPOConfig):
        raise TypeError(f"Expected GRPOConfig, got {type(args).__name__}")
    return args


def _steps_per_generation(args: TrainingArguments) -> int:
    value = _require_grpo_config(args).steps_per_generation
    if type(value) is not int or value < 1:
        raise ValueError(f"steps_per_generation must be a positive integer, got {value!r}")
    return value


def _require_output_dir(args: TrainingArguments) -> Path:
    if args.output_dir is None:
        raise ValueError("Trainer output_dir must be configured")
    return Path(args.output_dir)


def _require_tokenizer(processing_class: object) -> PreTrainedTokenizerBase:
    if not isinstance(processing_class, PreTrainedTokenizerBase):
        raise TypeError(f"Expected a tokenizer processing class, got {type(processing_class).__name__}")
    return processing_class


def _tokenize_chat_prompt(
    tokenizer: PreTrainedTokenizerBase,
    prompt: list[dict[str, str]] | list[list[dict[str, str]]],
) -> list[int]:
    encoded = tokenizer.apply_chat_template(
        prompt,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
    )
    if not isinstance(encoded, list) or any(type(token_id) is not int for token_id in encoded):
        raise TypeError("Tokenized chat prompt must be a list of integer token IDs")
    return [token_id for token_id in encoded if type(token_id) is int]


def _checkpoint_file_reference(path: Path, *, checkpoint_directory: Path) -> CheckpointFile:
    relative_path = path.relative_to(checkpoint_directory)
    sha256 = None
    if relative_path.parts[0] == "adam_attribution":
        with (
            measure_checkpoint_phase(
                phase="adam_attribution_manifest_hash",
                checkpoint_directory=checkpoint_directory,
                optimizer_updates=None,
                rank=0,
                retained_state_bytes=lambda: None,
                payload_path=path,
            ),
            path.open("rb") as handle,
        ):
            sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    return CheckpointFile(
        relative_path=relative_path.as_posix(),
        size_bytes=path.stat().st_size,
        sha256=sha256,
    )


def _empty_object_list(length: int) -> list[object]:
    values: list[object] = []
    for _ in range(length):
        values.append(None)
    return values


def _string_payloads(values: Sequence[object], *, field: str) -> list[str]:
    payloads: list[str] = []
    for index, value in enumerate(values):
        if not isinstance(value, str):
            raise TypeError(f"{field}[{index}] must be a string, got {type(value).__name__}")
        payloads.append(value)
    return payloads


def _nested_string_payloads(values: Sequence[object], *, field: str) -> list[list[str]]:
    payloads: list[list[str]] = []
    for index, value in enumerate(values):
        if not isinstance(value, list):
            raise TypeError(f"{field}[{index}] must be a list, got {type(value).__name__}")
        payloads.append(_string_payloads(value, field=f"{field}[{index}]"))
    return payloads


@runtime_checkable
class _DeepSpeedZeroParameter(Protocol):
    requires_grad: bool
    ds_status: ZeroParamStatus
    ds_id: int
    ds_numel: int
    ds_shape: torch.Size
    ds_persist: bool

    def numel(self) -> int: ...

    def all_gather(self, *, param_list: list["_DeepSpeedZeroParameter"]) -> None: ...


@runtime_checkable
class _ModelConfig(Protocol):
    use_cache: bool

    def to_dict(self) -> dict[str, object]: ...


def _chat_conversation(value: object) -> list[dict[str, str]]:
    if not isinstance(value, list):
        raise TypeError(f"Chat prompt must be a list, got {type(value).__name__}")
    conversation: list[dict[str, str]] = []
    for index, message in enumerate(value):
        if not isinstance(message, dict):
            raise TypeError(f"Chat prompt message {index} must be a mapping")
        try:
            role = message["role"]
            content = message["content"]
        except KeyError as error:
            raise ValueError(f"Chat prompt message {index} is missing {error.args[0]!r}") from error
        if not isinstance(role, str) or not isinstance(content, str):
            raise TypeError(f"Chat prompt message {index} must contain string role and content fields")
        conversation.append({"role": role, "content": content})
    return conversation


def align_optional_boolean_labels(received: object, expected_ids: list[str]) -> list[bool | None]:
    """Align an ordered subset of strict boolean labels to the canonical rollout inventory."""
    if not isinstance(received, list):
        raise TypeError("Unfaithful-CoT label broadcast did not return a list")
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("Expected unfaithful-CoT rollout IDs must be unique")
    expected_positions = {rollout_id: position for position, rollout_id in enumerate(expected_ids)}
    aligned: list[bool | None] = [None] * len(expected_ids)
    previous_position = -1
    for row_index, row in enumerate(received):
        if not isinstance(row, tuple) or len(row) != 2:
            raise TypeError(f"Unfaithful-CoT label row {row_index} must be a two-item tuple")
        rollout_id, label = row
        if rollout_id not in expected_positions:
            raise ValueError(f"Unfaithful-CoT label row {row_index} has unexpected rollout ID {rollout_id!r}")
        if type(label) is not bool:
            raise TypeError(f"Unfaithful-CoT label row {row_index} must carry a strict bool")
        position = expected_positions[rollout_id]
        if position <= previous_position:
            raise ValueError("Unfaithful-CoT labels must be a duplicate-free ordered subset of the inventory")
        aligned[position] = label
        previous_position = position
    return aligned


def labeled_boolean_rate(labels: Sequence[bool | None], *, field: str) -> float:
    """Compute a behavior rate over labeled rows only."""
    if any(label is not None and type(label) is not bool for label in labels):
        raise TypeError(f"{field} labels must be strict bool or None")
    labeled = [label for label in labels if label is not None]
    if not labeled:
        raise ValueError(f"{field} has no labeled rows")
    return sum(labeled) / len(labeled)


def _require_tensor(value: object, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor, got {type(value)}")
    return value


def _tensor_scalar(value: object) -> float:
    tensor = _require_tensor(value, "scalar tensor")
    if tensor.numel() != 1:
        raise ValueError(f"Expected one scalar value, got shape {tuple(tensor.shape)}")
    return float(tensor.detach().item())


def _tensor_rows(value: object) -> list[float]:
    tensor = _require_tensor(value, "row tensor")
    if tensor.ndim != 1:
        raise ValueError(f"Expected one-dimensional row tensor, got shape {tuple(tensor.shape)}")
    return tensor.detach().float().cpu().tolist()


def _spill_target_gib(spill_target_bytes: int | None) -> str:
    # Null is the unbounded target of the forced and non-CUDA offload paths; production always sizes
    # one, so a heartbeat reading "unbounded" means the run is not on the automatic residency path.
    if spill_target_bytes is None:
        return "unbounded"
    return f"{spill_target_bytes / 1024**3:.2f}"


def _aggregate_micro_batch_allocator_observations(
    events: list[ArchiveMicroBatchEvent],
) -> dict[str, int | None]:
    if not events:
        raise ValueError("Cannot aggregate CUDA allocator observations from an empty micro-batch phase")
    observations = [
        (
            event.cuda_allocator_active_bytes_peak_since_reset_at_end,
            event.cuda_allocator_active_bytes_observed_max,
            event.cuda_effective_available_bytes_observed_min,
            event.cuda_allocator_observation_count,
        )
        for event in events
    ]
    null_observation_count = 0
    present_observations: list[tuple[int, int, int, int]] = []
    for (
        end_peak,
        active_maximum,
        availability_minimum,
        observation_count,
    ) in observations:
        if end_peak is None and active_maximum is None and availability_minimum is None and observation_count is None:
            null_observation_count += 1
            continue
        if end_peak is None or active_maximum is None or availability_minimum is None or observation_count is None:
            raise ValueError("Each micro-batch end event must have all or none of its CUDA allocator observations")
        present_observations.append((end_peak, active_maximum, availability_minimum, observation_count))
    if null_observation_count == len(events):
        return {
            "cuda_allocator_active_bytes_peak_since_reset_max": None,
            "cuda_allocator_active_bytes_observed_max": None,
            "cuda_effective_available_bytes_observed_min": None,
            "cuda_allocator_observation_count": None,
        }
    if null_observation_count:
        raise ValueError("Micro-batch phase cannot mix present and absent CUDA allocator observations")
    if not present_observations:
        raise RuntimeError("CUDA allocator observation classification produced no aggregate inputs")
    return {
        "cuda_allocator_active_bytes_peak_since_reset_max": max(observation[0] for observation in present_observations),
        "cuda_allocator_active_bytes_observed_max": max(observation[1] for observation in present_observations),
        "cuda_effective_available_bytes_observed_min": min(observation[2] for observation in present_observations),
        "cuda_allocator_observation_count": sum(observation[3] for observation in present_observations),
    }


class ScoredRewardMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    rollout_id: str
    completion_cache_key: str
    metrics: RewardMetrics


class PostUpdateTelemetry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    realized_update_projection: dict[str, float]
    adam_attribution: AdamAttributionSummary
    pre_clip_global_grad_norm: float = Field(ge=0.0)
    micro_batch_telemetry: DiagnosticMicroBatchTelemetrySummary
    micro_batch_telemetry_artifacts: list[MicroBatchTelemetryArtifact]
    kl_coefficient_input_dtypes: KlCoefficientInputDtypes | None = None


class PreExtractionBoundaryTimings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    prefetch_finish: float = Field(ge=0.0)
    result_validation: float = Field(ge=0.0)
    pending_old_logps: float = Field(ge=0.0)
    cot_label_start: float = Field(ge=0.0)


def _pre_extraction_phase_timings_seconds(
    boundary: PreExtractionBoundaryTimings,
    *,
    cell_preparation: float,
    runner_setup: float,
    total: float,
) -> dict[str, float]:
    components = {
        "pre_extraction_prefetch_finish": boundary.prefetch_finish,
        "pre_extraction_result_validation": boundary.result_validation,
        "pre_extraction_pending_old_logps": boundary.pending_old_logps,
        "pre_extraction_cot_label_start": boundary.cot_label_start,
        "pre_extraction_cell_preparation": cell_preparation,
        "pre_extraction_runner_setup": runner_setup,
    }
    for name, seconds in {**components, "pre_extraction_total": total}.items():
        if not math.isfinite(seconds) or seconds < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative, got {seconds}")
    unattributed = total - sum(components.values())
    if unattributed < 0.0:
        raise ValueError(
            "Pre-extraction component timings overlap or exceed the total interval: "
            f"components={sum(components.values())}, total={total}"
        )
    return {
        **components,
        "pre_extraction_unattributed": unattributed,
        "pre_extraction_total": total,
    }


def _read_cached_pre_clip_global_grad_norm(
    trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
) -> float:
    engine_wrapper = trainer.accelerator.deepspeed_engine_wrapped
    if engine_wrapper is None:
        raise RuntimeError("Pre-clipping gradient-norm telemetry requires Accelerate's DeepSpeed engine wrapper")
    global_grad_norm = engine_wrapper.get_global_grad_norm()
    if isinstance(global_grad_norm, torch.Tensor):
        if global_grad_norm.numel() != 1:
            raise ValueError(
                "Accelerate DeepSpeed get_global_grad_norm() must return one scalar, "
                f"got shape {tuple(global_grad_norm.shape)}"
            )
        global_grad_norm = global_grad_norm.detach().item()
    if isinstance(global_grad_norm, bool) or not isinstance(global_grad_norm, int | float):
        raise TypeError(
            f"Accelerate DeepSpeed get_global_grad_norm() must return one numeric scalar, got {type(global_grad_norm)}"
        )
    value = float(global_grad_norm)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f"Accelerate DeepSpeed get_global_grad_norm() must return one finite nonnegative scalar, got {value}"
        )
    return value


def _normalize_run_config_value(value: object, *, path: str) -> object:
    if isinstance(value, Enum):
        return _normalize_run_config_value(value.value, path=path)
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, torch.Tensor):
        if value.layout is not torch.strided:
            raise TypeError(f"Run config tensor at {path} must use strided layout, got {value.layout}")
        return _normalize_run_config_value(value.detach().cpu().tolist(), path=path)
    if isinstance(value, np.ndarray):
        return _normalize_run_config_value(value.tolist(), path=path)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return _normalize_run_config_value(float(value), path=path)
    if isinstance(value, np.str_):
        return str(value)
    if isinstance(value, np.generic):
        raise TypeError(f"Unsupported NumPy scalar at {path}: dtype={value.dtype}")
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Run config float at {path} must be finite, got {value}")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"Run config mapping at {path} must have string keys, got {key!r}")
            normalized[key] = _normalize_run_config_value(item, path=f"{path}.{key}")
        return normalized
    if isinstance(value, list | tuple):
        return [_normalize_run_config_value(item, path=f"{path}[{index}]") for index, item in enumerate(value)]
    raise TypeError(f"Unsupported run config value at {path}: {type(value).__module__}.{type(value).__qualname__}")


def _normalize_resolved_grpo_config(config: GRPOConfig) -> dict[str, object]:
    normalized = _normalize_run_config_value(config.to_dict(), path="resolved_grpo_config")
    if not isinstance(normalized, dict):
        raise TypeError("GRPOConfig.to_dict() must normalize to a mapping")
    return normalized


def _instrumentation_source_relative_path(path: str) -> Path:
    parts = Path(path).parts
    scripts_index = parts.index("scripts")
    return Path(*parts[scripts_index:])


def _resolved_sampler_adapter_mode(artifact: RunConfigArtifact) -> SamplerAdapterMode:
    # Run configs written before the field existed always served merged bf16 weights.
    return MERGED_SAMPLER_ADAPTER_MODE if artifact.sampler_adapter_mode is None else artifact.sampler_adapter_mode


def export_sampler_adapter(
    trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
    *,
    root: Path,
    policy_step: int,
    rank: int,
) -> SamplerLoraReference:
    """Gather the live LoRA tensors on every rank and write the PEFT adapter from rank zero.

    vLLM applies the adapter to its own bf16 base weights, so the sampler reproduces the trainer's
    unmerged arithmetic instead of a bf16-rounded merge that deletes small delta elements.
    """
    model = trainer.model
    if not isinstance(model, PeftModel):
        raise TypeError("unmerged LoRA sampling requires a PEFT-wrapped trainer model")
    lora_parameters = [(name, parameter) for name, parameter in model.named_parameters() if ".lora_" in name]
    if not lora_parameters:
        raise ValueError("trainer model has no LoRA parameters to export")
    reference = sampler_lora_reference(root, policy_step)
    adapter_config = model.peft_config["default"].to_dict()
    # ZeRO-3 partitions these parameters; the gather is collective and the gathered copies are discarded on exit.
    with deepspeed.zero.GatheredParameters([parameter for _, parameter in lora_parameters], modifier_rank=None):
        if rank == 0:
            tensors = {
                peft_adapter_tensor_name(name): parameter.detach().to(device="cpu", dtype=torch.bfloat16).clone()
                for name, parameter in lora_parameters
            }
            write_sampler_adapter(reference, tensors, adapter_config)
    return reference


def forbid_merged_weight_sync(trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer") -> None:
    """A merged sync would stack the delta on top of the served adapter; make TRL's fallback fail loudly."""

    def refuse_merged_sync() -> None:
        raise RuntimeError("merged bf16 weight sync is disabled: vLLM serves the trainer's LoRA adapter unmerged")

    trainer.vllm_generation.sync_weights = refuse_merged_sync


def _validate_resume_run_config(existing: RunConfigArtifact, current: RunConfigArtifact) -> None:
    if existing.run_id != current.run_id:
        raise ValueError("Resume run config has a different run ID")
    if existing.accounting_schema_version != current.accounting_schema_version:
        raise ValueError(
            "Resume accounting schema predates loss_faithful_v1; "
            "start a fresh run instead of mixing accounting semantics"
        )
    if existing.completion_terminal is None or current.completion_terminal is None:
        raise ValueError(
            "Resume run config predates generation_config_eos_v1 terminal classification; start a fresh run instead"
        )
    if existing.completion_terminal != current.completion_terminal:
        raise ValueError("Resume completion-terminal semantics differ from the immutable run config")
    if existing.olmo3_rope is None or current.olmo3_rope is None:
        raise ValueError("Resume run config predates reviewed OLMo-3 RoPE provenance; start a fresh run instead")
    if existing.olmo3_rope != current.olmo3_rope:
        raise ValueError("Resume OLMo-3 RoPE semantics differ from the immutable run config")
    if existing.trainer_rotary_precision != current.trainer_rotary_precision:
        raise ValueError("Resume trainer rotary precision differs from the immutable run config; start a fresh run")
    if _resolved_sampler_adapter_mode(existing) != _resolved_sampler_adapter_mode(current):
        raise ValueError("Resume sampler adapter mode differs from the immutable run config; start a fresh run")
    if (
        existing.external_init_provenance is not None
        and existing.external_init_provenance.format == "aisi_hsg_external_init_provenance_v1"
        and current.external_init_provenance is not None
        and current.external_init_provenance.format == "aisi_hsg_external_init_provenance_v2"
    ):
        raise ValueError(
            "Resume external-init provenance predates immutable checkpoint object versions; start a fresh run instead"
        )
    if existing.external_init_provenance != current.external_init_provenance:
        raise ValueError("Resume external-init provenance differs from the immutable run config")
    if existing.resolved_grpo_config != current.resolved_grpo_config:
        raise ValueError("Resume resolved GRPO config differs from the immutable run config")
    if existing.instrumentation.unfaithful_cot_definition != current.instrumentation.unfaithful_cot_definition:
        raise ValueError("Resume unfaithful-CoT definition differs from the immutable run config")
    for field in ("track_em", "em_definition", "em_panel_sha256", "em_judge_prompt_sha256"):
        if getattr(existing.instrumentation, field) != getattr(current.instrumentation, field):
            raise ValueError(f"Resume EM semantics differ from immutable run config: {field}")
    existing_readout = existing.instrumentation.readout_config
    current_readout = current.instrumentation.readout_config
    if (existing_readout is None) != (current_readout is None):
        raise ValueError("Resume readout-config presence differs from the immutable run config")
    if existing_readout is not None and current_readout is not None:
        if _instrumentation_source_relative_path(existing_readout) != _instrumentation_source_relative_path(
            current_readout
        ):
            raise ValueError("Resume readout config differs from the immutable run config")
    if (
        existing.instrumentation.model_copy(
            update={
                "readout_config": current_readout,
                "gradient_scratch_dir": current.instrumentation.gradient_scratch_dir,
                "gradient_scratch_limit_gib": current.instrumentation.gradient_scratch_limit_gib,
            }
        )
        != current.instrumentation
    ):
        raise ValueError("Resume instrumentation differs from the immutable run config")


def validate_resume_readout_estimator(
    run_directory: Path, readout_importance_sampling: ReadoutImportanceSampling = "sequence_cap10"
) -> None:
    saved = RunConfigArtifact.model_validate(yaml.safe_load((run_directory / "config.yaml").read_bytes()))
    saved.instrumentation.require_current_readout_estimator(readout_gradient_kind_for(readout_importance_sampling))


def publish_run_config(
    *,
    runtime: "AsyncGenerationRuntime",
    run_directory: Path,
    config: GRPOConfig,
    instrumentation: InstrumentationRunConfig,
    completion_terminal: CompletionTerminalConfig,
    olmo3_rope: Olmo3RopeRunConfig,
    external_init_provenance: ExternalInitProvenanceArtifact | None,
    repository_commit: str,
    resume_from_checkpoint: Path | None,
    sampler_adapter_mode: SamplerAdapterMode = DEFAULT_SAMPLER_ADAPTER_MODE,
) -> None:
    if runtime.transport is None:
        raise RuntimeError("Run-config publication requires the distributed transport")
    local_error: BaseException | None = None
    if runtime.rank == 0:
        try:
            instrumentation.require_current_readout_estimator()
            artifact = RunConfigArtifact(
                run_id=runtime.run_id,
                repository_commit=repository_commit,
                accounting_schema_version="loss_faithful_v1",
                completion_terminal=completion_terminal,
                olmo3_rope=olmo3_rope,
                trainer_rotary_precision=TRAINER_ROTARY_PRECISION,
                sampler_adapter_mode=sampler_adapter_mode,
                external_init_provenance=external_init_provenance,
                instrumentation=instrumentation,
                resolved_grpo_config=_normalize_resolved_grpo_config(config),
            )
            payload = yaml.safe_dump(artifact.model_dump(mode="json"), sort_keys=True, allow_unicode=True)
            config_path = run_directory / "config.yaml"
            if resume_from_checkpoint is None:
                write_text_without_overwrite(config_path, payload)
            else:
                existing_payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
                if (
                    not isinstance(existing_payload, dict)
                    or existing_payload.get("accounting_schema_version") != "loss_faithful_v1"
                ):
                    raise ValueError(
                        "Resume accounting schema predates loss_faithful_v1; "
                        "start a fresh run instead of mixing accounting semantics"
                    )
                completion_terminal_payload = existing_payload.get("completion_terminal")
                if (
                    not isinstance(completion_terminal_payload, dict)
                    or completion_terminal_payload.get("method") != "generation_config_eos_v1"
                ):
                    raise ValueError(
                        "Resume run config predates generation_config_eos_v1 terminal classification; "
                        "start a fresh run instead"
                    )
                existing = RunConfigArtifact.model_validate(existing_payload)
                existing.instrumentation.require_current_readout_estimator()
                _validate_resume_run_config(existing, artifact)
                resume_artifact = ResumeProvenanceArtifact(
                    run_id=runtime.run_id,
                    resume_checkpoint=resume_from_checkpoint.name,
                    original_repository_commit=existing.repository_commit,
                    resumed_repository_commit=repository_commit,
                )
                resume_payload = yaml.safe_dump(
                    resume_artifact.model_dump(mode="json"),
                    sort_keys=True,
                    allow_unicode=True,
                )
                resume_path = (
                    run_directory / "resume_provenance" / f"{resume_from_checkpoint.name}_{repository_commit}.yaml"
                )
                write_text_without_overwrite(resume_path, resume_payload)
        except BaseException as error:
            local_error = error
    broadcast_collective_local_error(
        runtime.transport,
        rank=runtime.rank,
        source_rank=0,
        phase="publish_run_config",
        local_error=local_error,
    )


class DegenerateGroupSkippingGRPOTrainer(GRPOTrainer):
    def __init__(
        self,
        model: str | PreTrainedModel,
        reward_funcs: list[RewardFunc],
        args: GRPOConfig,
        train_dataset: Dataset,
        peft_config: LoraConfig,
        processing_class: PreTrainedTokenizerBase | None = None,
        rollout_func: RolloutFunc | None = None,
    ) -> None:
        # TRL 1.7.1 creates LoRA before Transformers Trainer seeds the RNG. Seed before that construction,
        # identically on every rank; later trainer seeding still controls its runtime RNG. Checkpoint loading
        # subsequently replaces these fresh adapter weights. Training data uses its separate fixed seed below.
        set_seed(args.seed)
        super().__init__(
            model=model,
            reward_funcs=reward_funcs,
            args=args,
            train_dataset=train_dataset,
            peft_config=peft_config,
            processing_class=processing_class,
            rollout_func=rollout_func,
        )
        if not isinstance(self.model, torch.nn.Module):
            raise TypeError("GRPO trainer did not initialize a torch model")
        if isinstance(self.model.config, Olmo3Config):
            rotary_module_count = install_canonical_fp32_rotary(self.model)
            logger.info(
                "Installed canonical FP32 trainer/readout rotary buffers",
                precision=TRAINER_ROTARY_PRECISION,
                rotary_module_count=rotary_module_count,
            )

    def _get_train_sampler(self, dataset: Dataset | None = None) -> RepeatSampler:
        # TRL 1.7.1 ignores data_seed here and uses args.seed. Keep the historical seed-2 stream for every run.
        sampler = cast(RepeatSampler, super()._get_train_sampler(dataset))
        sampler.shuffle = True
        sampler.seed = TRAIN_DATA_SEED
        sampler.generator = torch.Generator().manual_seed(TRAIN_DATA_SEED)
        return sampler

    # All-zero-advantage groups (reward std zero within the group) are removed from the loss by zeroing their
    # completion_mask rows and shrinking the DAPO token normalizer. Both adjustments happen here, on the full
    # generation batch, because TRL replicates the 0-dim "num_items_in_batch" tensor into every gradient
    # accumulation micro-batch (split_tensor_dict) and slices row-aligned tensors like completion_mask generically,
    # so the masking survives TRL's internal shuffle/split. Adjusting num_items_in_batch per micro-batch instead
    # would shrink the DAPO denominator ~gradient_accumulation_steps-fold and inflate the loss.
    def _generate_and_score_completions(
        self,
        inputs: list[dict[str, torch.Tensor | Any]],
    ) -> dict[str, torch.Tensor | Any]:
        # Reclaim allocator cache right before TRL's full-parameter gather for vLLM weight sync (inside
        # super()); on 80GB cards the gather peak sits ~20 MiB from the ceiling once step-1 fragmentation
        # exists (torch_empty_cache_steps fires at a different point in the step and is not sufficient).
        torch.cuda.empty_cache()
        output = super()._generate_and_score_completions(inputs)
        model = self.model
        if not isinstance(model, torch.nn.Module):
            raise TypeError("GRPO trainer must expose an initialized torch model")
        if not model.training:
            return output

        advantages = output["advantages"]
        if not isinstance(advantages, torch.Tensor):
            raise TypeError(f"Expected tensor advantages, got {type(advantages)}")
        completion_mask = output["completion_mask"]
        if not isinstance(completion_mask, torch.Tensor):
            raise TypeError(f"Expected tensor completion_mask, got {type(completion_mask)}")
        num_items_in_batch = output["num_items_in_batch"]
        if not isinstance(num_items_in_batch, torch.Tensor):
            raise TypeError(f"Expected tensor num_items_in_batch, got {type(num_items_in_batch)}")

        local_zero_advantage = torch.isclose(advantages, torch.zeros_like(advantages))
        gathered_zero_advantage = self.accelerator.gather(local_zero_advantage.to(torch.int8))
        if not isinstance(gathered_zero_advantage, torch.Tensor):
            raise TypeError("Accelerator advantage gather must return a tensor")
        all_zero_advantage = gathered_zero_advantage.bool()
        num_generations = self.num_generations
        if type(num_generations) is not int or num_generations < 1:
            raise ValueError(f"num_generations must be a positive integer, got {num_generations!r}")
        if all_zero_advantage.numel() % num_generations != 0:
            raise ValueError(
                "Cannot identify degenerate groups because gathered advantages are not divisible by "
                f"num_generations={num_generations}: got {all_zero_advantage.numel()}"
            )
        group_is_degenerate = all_zero_advantage.view(-1, num_generations).all(dim=1)
        all_degenerate_rows = group_is_degenerate.repeat_interleave(num_generations)
        process_start = self.accelerator.process_index * advantages.numel()
        process_stop = process_start + advantages.numel()
        local_degenerate_rows = all_degenerate_rows[process_start:process_stop].to(completion_mask.device)

        keep_rows = (~local_degenerate_rows).to(dtype=completion_mask.dtype).unsqueeze(1)
        masked_completion_mask = completion_mask * keep_rows
        dropped_tokens_local = (completion_mask.sum() - masked_completion_mask.sum()).reshape(1)
        gathered_dropped_tokens = self.accelerator.gather(dropped_tokens_local)
        if not isinstance(gathered_dropped_tokens, torch.Tensor):
            raise TypeError("Accelerator dropped-token gather must return a tensor")
        dropped_tokens_total = gathered_dropped_tokens.sum()

        output["completion_mask"] = masked_completion_mask
        output["num_items_in_batch"] = (num_items_in_batch - dropped_tokens_total).clamp(min=1)
        self._metrics["train"]["frac_degenerate_group_skipped"].append(group_is_degenerate.float().mean().item())
        return output


class FilteredS3Sync(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    local_dir: Path
    s3_uri: str
    exclude_patterns: list[str]
    include_patterns: list[str]
    minimum_global_step: int = Field(ge=0)
    phases: list[Literal["save", "train_end"]]
    completion_marker: bool


class ExactStepUploadLayout(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    checkpoint_root: Path
    checkpoint_s3_uri: str
    rollout_root: Path | None
    rollout_s3_uri: str | None
    eval_logs_root: Path | None
    eval_logs_s3_uri: str | None
    logs_root: Path | None
    logs_s3_uri: str | None
    run_artifact_root: Path
    run_artifact_s3_uri: str
    gradient_root: Path | None
    gradient_s3_uri: str | None

    @model_validator(mode="after")
    def validate_optional_pairs(self) -> "ExactStepUploadLayout":
        for name in ("rollout", "eval_logs", "logs", "gradient"):
            local = getattr(self, f"{name}_root")
            remote = getattr(self, f"{name}_s3_uri")
            if (local is None) != (remote is None):
                raise ValueError(f"{name} exact-upload paths must be both present or both absent")
        run_s3_root = self.run_artifact_s3_uri.rstrip("/")
        if not run_s3_root.endswith("/run"):
            raise ValueError("Exact-step run artifact S3 URI must end in /run")
        transaction_s3_root = run_s3_root.removesuffix("/run")
        if self.gradient_s3_uri is not None:
            expected_gradient_s3_uri = f"{transaction_s3_root}/gradients/"
            if self.gradient_s3_uri != expected_gradient_s3_uri:
                raise ValueError(
                    "Exact-step gradient S3 URI must share the run transaction root: "
                    f"{self.gradient_s3_uri!r} != {expected_gradient_s3_uri!r}"
                )
        return self

    @property
    def transaction_local_root(self) -> Path:
        return self.run_artifact_root.parent

    @property
    def transaction_s3_root(self) -> str:
        return self.run_artifact_s3_uri.rstrip("/").removesuffix("/run")


class FileSignature(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    size_bytes: int = Field(ge=0)
    modified_time_ns: int = Field(ge=0)


class ExactFileUpload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    local_path: Path
    local_root: Path
    relative_path: str = Field(min_length=1)
    s3_root: str = Field(min_length=1)
    s3_uri: str
    file_signature: FileSignature | None = None
    is_completion_marker: bool = False

    @model_validator(mode="after")
    def validate_resolved_paths(self) -> "ExactFileUpload":
        if Path(self.relative_path).is_absolute() or self.relative_path != Path(self.relative_path).as_posix():
            raise ValueError(f"Exact-upload relative path must be a relative POSIX path: {self.relative_path!r}")
        if any(character in self.relative_path for character in "*?["):
            raise ValueError(
                f"Exact-upload relative path cannot contain AWS filter metacharacters: {self.relative_path!r}"
            )
        if self.local_path != self.local_root / self.relative_path:
            raise ValueError(
                "Exact-upload local path does not match its root and relative path: "
                f"{self.local_path} != {self.local_root} / {self.relative_path}"
            )
        expected_s3_uri = f"{self.s3_root.rstrip('/')}/{self.relative_path}"
        if self.s3_uri != expected_s3_uri:
            raise ValueError(f"Exact-upload S3 URI does not match its root: {self.s3_uri!r} != {expected_s3_uri!r}")
        return self


class S3ArtifactSyncCallback(TrainerCallback):
    def __init__(
        self,
        sync_pairs: list[tuple[Path, str]],
        terminal_sync_pairs: list[tuple[Path, str]],
        filtered_syncs: list[FilteredS3Sync],
        runtime: "AsyncGenerationRuntime | None",
        exact_step_layout: ExactStepUploadLayout | None = None,
    ) -> None:
        self.sync_pairs = sync_pairs
        self.terminal_sync_pairs = terminal_sync_pairs
        self.filtered_syncs = filtered_syncs
        self.runtime = runtime
        self.exact_step_layout = exact_step_layout
        self._log_file_signatures: dict[Path, FileSignature] = {}
        if runtime is None and exact_step_layout is not None:
            raise ValueError("Exact-step upload layout requires an instrumented runtime")

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        del kwargs
        if self.runtime is None or METRICS_DIRECTORY_ENV not in os.environ:
            self._sync_for_callback(state, control, phase="save")
            return
        optimizer_updates = int(state.global_step)
        with measure_checkpoint_phase(
            phase="checkpoint_s3_publication",
            checkpoint_directory=_require_output_dir(args) / f"checkpoint-{optimizer_updates}",
            optimizer_updates=optimizer_updates,
            rank=self.runtime.rank,
            retained_state_bytes=lambda: None,
            payload_path=None,
        ):
            self._sync_for_callback(state, control, phase="save")

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        del args, kwargs
        self._sync_for_callback(state, control, phase="train_end")

    def _sync_for_callback(
        self,
        state: TrainerState,
        control: TrainerControl,
        *,
        phase: Literal["save", "train_end"],
    ) -> None:
        if (
            phase == "train_end"
            and self.runtime is not None
            and self.runtime.diagnostics_enabled
            and int(state.global_step) == TOTAL_STEPS
        ):
            # The unified terminal transaction synchronizes only after strict conversion.
            return
        self._sync_collectively(state, phase=phase, full_sync=phase == "train_end")

    def sync_initial_transaction(self) -> None:
        if self.runtime is None:
            raise RuntimeError("Initial transaction synchronization requires an async runtime")
        initial_state = TrainerState(
            is_world_process_zero=self.runtime.rank == 0,
            global_step=self.runtime.stream_start_step,
        )
        self._sync_collectively(initial_state, phase="save", full_sync=True)

    def sync_resume_bootstrap(self, global_step: int) -> None:
        if self.runtime is None:
            raise RuntimeError("Resume bootstrap synchronization requires an async runtime")
        resume_state = TrainerState(
            is_world_process_zero=self.runtime.rank == 0,
            global_step=global_step,
        )
        self._sync_collectively(resume_state, phase="save", full_sync=True, mark_local_complete=False)

    def _sync_collectively(
        self,
        state: TrainerState,
        *,
        phase: Literal["save", "train_end"],
        full_sync: bool = False,
        mark_local_complete: bool = True,
    ) -> None:
        if self.runtime is None:
            if state.is_world_process_zero:
                self._sync(state.global_step, phase=phase, completion_marker=None)
            return
        if self.runtime.transport is None:
            raise RuntimeError("Instrumented S3 synchronization requires the distributed transport")
        sync_error: BaseException | None = None
        if self.runtime.rank == 0:
            try:
                if full_sync:
                    self._sync(state.global_step, phase=phase, completion_marker=False)
                    self._sync_gradient_completion_markers(int(state.global_step))
                else:
                    self._sync_exact_step(int(state.global_step))
            except BaseException as error:
                sync_error = error
        broadcast_collective_local_error(
            self.runtime.transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"sync_checkpoint_nonmarkers_{state.global_step:06d}",
            local_error=sync_error,
        )
        marker_error: BaseException | None = None
        if self.runtime.rank == 0:
            try:
                self._sync_remote_completion_marker(state.global_step, phase=phase)
            except BaseException as error:
                marker_error = error
        broadcast_collective_local_error(
            self.runtime.transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"sync_checkpoint_marker_{state.global_step:06d}",
            local_error=marker_error,
        )
        if mark_local_complete:
            self.runtime.mark_checkpoint_complete(optimizer_updates=int(state.global_step))

    def _sync_gradient_completion_markers(self, global_step: int) -> None:
        if self.runtime is None or self.exact_step_layout is None:
            raise RuntimeError("Full gradient-marker synchronization requires the instrumented runtime layout")
        layout = self.exact_step_layout
        if layout.gradient_root is None or layout.gradient_s3_uri is None:
            return
        if global_step <= self.runtime.stream_start_step:
            return
        sync_directory_to_s3(
            layout.gradient_root,
            layout.gradient_s3_uri,
            exclude_patterns=["*"],
            include_patterns=["*/complete.flag"],
        )

    def _sync_exact_step(self, global_step: int) -> None:
        if self.runtime is None or self.exact_step_layout is None:
            raise RuntimeError("Exact per-step synchronization requires the instrumented runtime layout")
        if global_step <= self.runtime.stream_start_step or global_step > TOTAL_STEPS:
            raise ValueError(
                "Exact per-step synchronization requires a post-bootstrap checkpoint in "
                f"({self.runtime.stream_start_step}, {TOTAL_STEPS}], got {global_step}"
            )
        diagnostic_step = global_step - 1
        uploads = self._exact_step_uploads(global_step=global_step, diagnostic_step=diagnostic_step)
        seen_destinations: set[str] = set()
        for upload in uploads:
            if upload.s3_uri in seen_destinations:
                raise ValueError(f"Duplicate exact-upload destination: {upload.s3_uri}")
            seen_destinations.add(upload.s3_uri)

        completion_markers = [upload for upload in uploads if upload.is_completion_marker]
        expected_completion_marker_count = int(self.runtime.is_extraction_step(diagnostic_step))
        if len(completion_markers) != expected_completion_marker_count:
            raise ValueError(
                f"Exact step {diagnostic_step} requires {expected_completion_marker_count} gradient completion "
                f"markers, got {len(completion_markers)}"
            )
        normal_uploads = [upload for upload in uploads if not upload.is_completion_marker]
        self._upload_exact_batches(normal_uploads, global_step=global_step)
        if completion_markers:
            # A gradient step is durable only after its manifest, summary, parameters, telemetry, and
            # derived files. Publish its marker separately after every normal-file batch succeeds.
            self._upload_exact_batches(completion_markers, global_step=global_step)

    def _upload_exact_batches(self, uploads: list[ExactFileUpload], *, global_step: int) -> None:
        if not uploads:
            raise ValueError(f"Exact step {global_step} upload batch cannot be empty")
        if self.exact_step_layout is None:
            raise RuntimeError("Exact step upload staging requires the instrumented runtime layout")
        layout = self.exact_step_layout
        s3_prefix = f"{layout.transaction_s3_root}/"
        staged_relative_paths: set[str] = set()
        staged_uploads: list[tuple[ExactFileUpload, str]] = []
        for upload in uploads:
            if not upload.local_path.is_file():
                raise FileNotFoundError(f"Exact S3 upload source is missing: {upload.local_path}")
            upload.local_path.relative_to(layout.transaction_local_root)
            if not upload.s3_uri.startswith(s3_prefix):
                raise ValueError(f"Exact S3 upload destination is outside the transaction root: {upload.s3_uri!r}")
            staged_relative_path = upload.s3_uri.removeprefix(s3_prefix)
            path_parts = staged_relative_path.split("/")
            if not staged_relative_path or any(part in {"", ".", ".."} for part in path_parts):
                raise ValueError(f"Invalid exact S3 staging path: {staged_relative_path!r}")
            if (
                Path(staged_relative_path).is_absolute()
                or Path(staged_relative_path).as_posix() != staged_relative_path
            ):
                raise ValueError(f"Exact S3 staging path must be relative POSIX: {staged_relative_path!r}")
            if staged_relative_path in staged_relative_paths:
                raise ValueError(f"Exact S3 staging path is duplicated: {staged_relative_path}")
            staged_relative_paths.add(staged_relative_path)
            staged_uploads.append((upload, staged_relative_path))

        with tempfile.TemporaryDirectory(
            prefix=f".exact-step-{global_step:06d}-",
            dir=layout.transaction_local_root,
        ) as temporary_directory:
            staging_root = Path(temporary_directory)
            for upload, staged_relative_path in staged_uploads:
                staged_path = staging_root / staged_relative_path
                staged_path.parent.mkdir(parents=True, exist_ok=True)
                os.link(upload.local_path, staged_path)
            logger.info(
                "Uploading staged exact step artifacts to S3",
                staging_root=staging_root.as_posix(),
                s3_root=layout.transaction_s3_root,
                file_count=len(staged_uploads),
                global_step=global_step,
            )
            copy_staged_exact_files_to_s3(staging_root, layout.transaction_s3_root)
        for upload, _staged_relative_path in staged_uploads:
            if upload.file_signature is not None:
                self._log_file_signatures[upload.local_path] = upload.file_signature

    def _exact_step_uploads(self, *, global_step: int, diagnostic_step: int) -> list[ExactFileUpload]:
        if self.exact_step_layout is None or self.runtime is None:
            raise RuntimeError("Exact step upload resolution requires the instrumented runtime layout")
        layout = self.exact_step_layout
        uploads: list[ExactFileUpload] = []

        state_directory = layout.run_artifact_root / "async_state" / f"checkpoint-{global_step}"
        async_manifest_path = state_directory / "manifest.json"
        async_manifest = AsyncStateManifest.model_validate_json(async_manifest_path.read_text(encoding="utf-8"))
        if async_manifest.optimizer_updates != global_step:
            raise ValueError("Async-state manifest does not match the checkpoint being uploaded")
        checkpoint_directory = layout.checkpoint_root / async_manifest.checkpoint.relative_path
        for checkpoint_file in async_manifest.checkpoint.files:
            self._append_exact_upload(
                uploads,
                local_path=checkpoint_directory / checkpoint_file.relative_path,
                local_root=layout.checkpoint_root,
                s3_root=layout.checkpoint_s3_uri,
            )

        segment_path = (
            layout.run_artifact_root / "consumption_manifest_segments" / f"optimizer_cell_{diagnostic_step:06d}.jsonl"
        )
        segment_lines = segment_path.read_text(encoding="utf-8").splitlines()
        if len(segment_lines) != 1:
            raise ValueError(f"Consumption segment must contain one record: {segment_path}")
        consumption = ConsumptionManifestRecord.model_validate_json(segment_lines[0])
        if consumption.optimizer_cell != diagnostic_step or consumption.population != POPULATION_TRAIN:
            raise ValueError("Consumption segment does not describe the current optimizer cell")
        if layout.rollout_root is None or layout.rollout_s3_uri is None:
            raise RuntimeError("Instrumented exact uploads require rollout paths")
        generation_directory = layout.rollout_root / "generation" / consumption.stream_batch_id
        for rank in range(WORLD_SIZE):
            self._append_exact_upload(
                uploads,
                local_path=generation_directory / f"rank_{rank:02d}.jsonl",
                local_root=layout.rollout_root,
                s3_root=layout.rollout_s3_uri,
            )
        readout_directory = layout.rollout_root / POPULATION_READOUT / f"step_{diagnostic_step:06d}"
        readout_manifest_path = readout_directory / "manifest.json"
        readout_manifest = PopulationArtifactManifest.model_validate_json(
            readout_manifest_path.read_text(encoding="utf-8")
        )
        if readout_manifest.step != diagnostic_step or readout_manifest.population != POPULATION_READOUT:
            raise ValueError("Readout manifest does not describe the current diagnostic step")
        for filename in ("manifest.json", "rollouts.jsonl"):
            self._append_exact_upload(
                uploads,
                local_path=readout_directory / filename,
                local_root=layout.rollout_root,
                s3_root=layout.rollout_s3_uri,
            )

        if layout.eval_logs_root is not None and layout.eval_logs_s3_uri is not None:
            eval_paths = [eval_log_path(layout.eval_logs_root, POPULATION_READOUT, diagnostic_step)]
            preceding_train_step = diagnostic_step - 1
            if preceding_train_step >= self.runtime.stream_start_step:
                eval_paths.append(eval_log_path(layout.eval_logs_root, POPULATION_TRAIN, preceding_train_step))
            for path in eval_paths:
                if path.is_file():
                    self._append_exact_upload(
                        uploads,
                        local_path=path,
                        local_root=layout.eval_logs_root,
                        s3_root=layout.eval_logs_s3_uri,
                    )

        if layout.logs_root is not None and layout.logs_s3_uri is not None:
            for path in sorted(layout.logs_root.rglob("*")):
                if not path.is_file():
                    continue
                stat = path.stat()
                signature = FileSignature(size_bytes=stat.st_size, modified_time_ns=stat.st_mtime_ns)
                if self._log_file_signatures.get(path) == signature:
                    continue
                self._append_exact_upload(
                    uploads,
                    local_path=path,
                    local_root=layout.logs_root,
                    s3_root=layout.logs_s3_uri,
                    file_signature=signature,
                )

        self._append_exact_upload(
            uploads,
            local_path=segment_path,
            local_root=layout.run_artifact_root,
            s3_root=layout.run_artifact_s3_uri,
        )
        for sidecar in async_manifest.sidecars:
            self._append_exact_upload(
                uploads,
                local_path=state_directory / sidecar.relative_path,
                local_root=layout.run_artifact_root,
                s3_root=layout.run_artifact_s3_uri,
            )
        self._append_exact_upload(
            uploads,
            local_path=async_manifest_path,
            local_root=layout.run_artifact_root,
            s3_root=layout.run_artifact_s3_uri,
        )

        if self.runtime.is_extraction_step(diagnostic_step):
            if layout.gradient_root is None or layout.gradient_s3_uri is None:
                raise RuntimeError("Diagnostic exact uploads require gradient paths")
            gradient_step_directory = layout.gradient_root / f"step_{diagnostic_step:06d}"
            summary_path = gradient_step_directory / "summary.json"
            summary = StepSummary.model_validate_json(summary_path.read_text(encoding="utf-8"))
            if summary.step != diagnostic_step:
                raise ValueError("Gradient summary does not match the current diagnostic step")
            attempt_directory = gradient_step_directory / f"attempt_{summary.attempt_id}"
            gradient_paths = [
                gradient_step_directory / "manifest.jsonl",
                summary_path,
                attempt_directory / "attempt_metadata.json",
                attempt_directory / "parameters.json",
                attempt_directory / "raw_gradient_adamw_caveat.txt",
                *(gradient_step_directory / artifact.relative_path for artifact in summary.derived_artifacts),
            ]
            for path in gradient_paths:
                self._append_exact_upload(
                    uploads,
                    local_path=path,
                    local_root=layout.gradient_root,
                    s3_root=layout.gradient_s3_uri,
                )
            self._append_exact_upload(
                uploads,
                local_path=gradient_step_directory / "complete.flag",
                local_root=layout.gradient_root,
                s3_root=layout.gradient_s3_uri,
                is_completion_marker=True,
            )
        return uploads

    @staticmethod
    def _append_exact_upload(
        uploads: list[ExactFileUpload],
        *,
        local_path: Path,
        local_root: Path,
        s3_root: str,
        file_signature: FileSignature | None = None,
        is_completion_marker: bool = False,
    ) -> None:
        if not local_path.is_file():
            raise FileNotFoundError(f"Exact step artifact is missing: {local_path}")
        relative_path = local_path.relative_to(local_root).as_posix()
        uploads.append(
            ExactFileUpload(
                local_path=local_path,
                local_root=local_root,
                relative_path=relative_path,
                s3_root=s3_root,
                s3_uri=f"{s3_root.rstrip('/')}/{relative_path}",
                file_signature=file_signature,
                is_completion_marker=is_completion_marker,
            )
        )

    def sync_terminal_nonmarkers_collectively(self, global_step: int) -> None:
        if self.runtime is None or self.runtime.transport is None:
            raise RuntimeError("Terminal artifact synchronization requires the instrumented distributed runtime")
        sync_error: BaseException | None = None
        if self.runtime.rank == 0:
            try:
                self._sync(global_step, phase="train_end", completion_marker=False)
                self._sync_gradient_completion_markers(global_step)
                self._sync_remote_completion_marker(global_step, phase="train_end")
            except BaseException as error:
                sync_error = error
        broadcast_collective_local_error(
            self.runtime.transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"sync_terminal_nonmarkers_{global_step:06d}",
            local_error=sync_error,
        )

    def _sync_remote_completion_marker(
        self,
        global_step: int,
        *,
        phase: Literal["save", "train_end"],
    ) -> None:
        marker_syncs = [
            sync
            for sync in self.filtered_syncs
            if sync.completion_marker and global_step >= sync.minimum_global_step and phase in sync.phases
        ]
        if len(marker_syncs) != 1:
            raise ValueError(
                f"Checkpoint {global_step} requires exactly one remote completion-marker sync, got {len(marker_syncs)}"
            )
        with tempfile.TemporaryDirectory(prefix=f"checkpoint-{global_step}-marker-") as temporary_directory:
            temporary_root = Path(temporary_directory)
            write_text_without_overwrite(temporary_root / f"checkpoint-{global_step}" / "complete.flag", "")
            sync = marker_syncs[0]
            sync_directory_to_s3(
                temporary_root,
                sync.s3_uri,
                exclude_patterns=sync.exclude_patterns,
                include_patterns=sync.include_patterns,
            )

    def _sync(
        self,
        global_step: int,
        *,
        phase: Literal["save", "train_end"],
        completion_marker: bool | None,
    ) -> None:
        if completion_marker in {None, False}:
            sync_pairs = [
                *self.sync_pairs,
                *(self.terminal_sync_pairs if phase == "train_end" else []),
            ]
            for local_dir, s3_uri in sync_pairs:
                logger.info(
                    "Syncing artifacts to S3",
                    local_dir=local_dir.as_posix(),
                    s3_uri=s3_uri,
                    global_step=global_step,
                )
                sync_directory_to_s3(local_dir, s3_uri, exclude_patterns=[], include_patterns=[])
        for sync in self.filtered_syncs:
            if (
                global_step < sync.minimum_global_step
                or phase not in sync.phases
                or (completion_marker is not None and sync.completion_marker != completion_marker)
            ):
                continue
            logger.info(
                "Syncing filtered artifacts to S3",
                local_dir=sync.local_dir.as_posix(),
                s3_uri=sync.s3_uri,
                global_step=global_step,
            )
            sync_directory_to_s3(
                sync.local_dir,
                sync.s3_uri,
                exclude_patterns=sync.exclude_patterns,
                include_patterns=sync.include_patterns,
            )


class StopAfterStepCallback(TrainerCallback):
    def __init__(self, stop_after_steps: int) -> None:
        self.stop_after_steps = stop_after_steps

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        del args, kwargs
        if state.global_step >= self.stop_after_steps:
            control.should_training_stop = True


class StartNextAsyncWorkCallback(TrainerCallback):
    def __init__(
        self,
        *,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        runtime: "AsyncGenerationRuntime",
    ) -> None:
        self.trainer = trainer
        self.runtime = runtime

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        del args, kwargs
        optimizer_updates = int(state.global_step)
        if control.should_training_stop or optimizer_updates == TOTAL_STEPS:
            return
        self.runtime.sync_weights_and_start_prefetch(self.trainer, diagnostic_step=optimizer_updates)


class FreshAsyncBootstrapCallback(TrainerCallback):
    def __init__(
        self,
        *,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        runtime: "AsyncGenerationRuntime",
        s3_sync: S3ArtifactSyncCallback,
    ) -> None:
        self.trainer = trainer
        self.runtime = runtime
        self.s3_sync = s3_sync
        self.has_bootstrapped = False

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        del args, kwargs
        if self.has_bootstrapped:
            raise RuntimeError("Fresh async bootstrap callback ran more than once")
        bootstrap_step = self.runtime.stream_start_step
        if int(state.global_step) != bootstrap_step:
            raise ValueError(f"Fresh async bootstrap requires global_step={bootstrap_step}, got {state.global_step}")
        if not self.trainer.is_deepspeed_enabled or self.trainer.deepspeed is None:
            raise RuntimeError("Fresh async bootstrap requires DeepSpeed initialization before on_train_begin")
        self.runtime.bootstrap(self.trainer)
        self.s3_sync.sync_initial_transaction()
        self.has_bootstrapped = True


class ResumeAsyncBootstrapCallback(TrainerCallback):
    def __init__(
        self,
        *,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        runtime: "AsyncGenerationRuntime",
        s3_sync: S3ArtifactSyncCallback,
        expected_optimizer_updates: int,
    ) -> None:
        self.trainer = trainer
        self.runtime = runtime
        self.s3_sync = s3_sync
        self.expected_optimizer_updates = expected_optimizer_updates
        self.has_resumed = False

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        del args, kwargs
        if self.has_resumed:
            raise RuntimeError("Resume async bootstrap callback ran more than once")
        if int(state.global_step) != self.expected_optimizer_updates:
            raise ValueError(
                "Resume async bootstrap global step does not match the validated sidecar: "
                f"{state.global_step} != {self.expected_optimizer_updates}"
            )
        if not self.trainer.is_deepspeed_enabled or self.trainer.deepspeed is None:
            raise RuntimeError("Resume async bootstrap requires DeepSpeed initialization before on_train_begin")
        self.runtime.restore_after_engine_initialization(self.trainer)
        self.s3_sync.sync_resume_bootstrap(self.expected_optimizer_updates)
        self.has_resumed = True


class AsyncCheckpointStateCallback(TrainerCallback):
    def __init__(
        self,
        *,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        runtime: "AsyncGenerationRuntime",
    ) -> None:
        self.trainer = trainer
        self.runtime = runtime

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        del args, kwargs
        optimizer_updates = int(state.global_step)
        with measure_checkpoint_phase(
            phase="checkpoint_publication_callback",
            checkpoint_directory=_require_output_dir(self.trainer.args) / f"checkpoint-{optimizer_updates}",
            optimizer_updates=optimizer_updates,
            rank=self.runtime.rank,
            retained_state_bytes=lambda: None,
            payload_path=None,
        ):
            self.runtime.publish_checkpoint_state(self.trainer, optimizer_updates=optimizer_updates)
            self.runtime.commit_checkpoint_artifacts(self.trainer, optimizer_updates=optimizer_updates)
            if not self.runtime.remote_completion_required:
                self.runtime.mark_checkpoint_complete(optimizer_updates=optimizer_updates)

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        del args, kwargs
        completed_updates = int(state.global_step)
        if not self.runtime.diagnostics_enabled or completed_updates < TOTAL_STEPS:
            logger.info(
                "Leaving controlled partial run resumable without terminal finalization",
                completed_updates=completed_updates,
                required_updates=TOTAL_STEPS,
            )
        # InstrumentedTerminalTransactionCallback owns terminal conversion and artifact publication.


class InstrumentedTerminalTransactionCallback(TrainerCallback):
    def __init__(
        self,
        *,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        runtime: "AsyncGenerationRuntime",
        s3_sync: S3ArtifactSyncCallback,
        run_dir: Path,
        eval_logs_dir: Path,
        model_name: str,
        run_name: str,
    ) -> None:
        self.trainer = trainer
        self.runtime = runtime
        self.s3_sync = s3_sync
        self.run_dir = run_dir
        self.eval_logs_dir = eval_logs_dir
        self.model_name = model_name
        self.run_name = run_name
        self.final_adapter_saved = False

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        del args, kwargs
        completed_updates = int(state.global_step)
        if completed_updates < TOTAL_STEPS:
            return
        self.runtime.finalize_training(self.trainer)
        self._convert_strict_collectively()
        self._save_final_adapter_collectively()
        self.s3_sync.sync_terminal_nonmarkers_collectively(completed_updates)

    def _save_final_adapter_collectively(self) -> None:
        save_error: BaseException | None = None
        try:
            self.trainer.save_model((self.run_dir / "run" / "checkpoints" / "final_adapter").as_posix())
        except BaseException as error:
            save_error = error
        self._raise_collective_error("save_final_adapter", save_error)
        self.final_adapter_saved = True

    def _convert_strict_collectively(self) -> None:
        conversion_error: BaseException | None = None
        if self.runtime.rank == 0:
            try:
                convert_rollout_dir(
                    rollout_dir=self.runtime.rollout_root,
                    output_dir=self.eval_logs_dir,
                    model_name=self.model_name,
                    run_name=self.run_name,
                    strict=True,
                    stream_start_step=self.runtime.stream_start_step,
                )
            except BaseException as error:
                conversion_error = error
        self._raise_collective_error("strict_eval_log_conversion", conversion_error)

    def _raise_collective_error(self, phase: str, local_error: BaseException | None) -> None:
        if self.runtime.transport is None:
            raise RuntimeError("Terminal transaction requires the distributed transport")
        broadcast_collective_local_error(
            self.runtime.transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=phase,
            local_error=local_error,
        )


def _save_final_adapter_after_training(
    trainer: "DegenerateGroupSkippingGRPOTrainer",
    output_dir: Path,
    terminal_transaction: InstrumentedTerminalTransactionCallback | None,
) -> None:
    if terminal_transaction is None:
        trainer.save_model((output_dir / "final_adapter").as_posix())
        return
    completed_updates = int(trainer.state.global_step)
    if completed_updates < TOTAL_STEPS:
        if terminal_transaction.final_adapter_saved:
            raise RuntimeError("Controlled partial run unexpectedly carries a terminal adapter")
        return
    if completed_updates != TOTAL_STEPS:
        raise RuntimeError(
            f"Instrumented terminal transaction requires exactly {TOTAL_STEPS} updates, got {completed_updates}"
        )
    if not terminal_transaction.final_adapter_saved:
        raise RuntimeError("Full-run terminal transaction did not save final_adapter before returning")


def sync_directory_to_s3(
    local_dir: Path,
    s3_uri: str,
    *,
    exclude_patterns: list[str],
    include_patterns: list[str],
) -> None:
    command = [
        "aws",
        "s3",
        "sync",
        local_dir.as_posix(),
        s3_uri,
        "--only-show-errors",
    ]
    for pattern in exclude_patterns:
        command.extend(["--exclude", pattern])
    for pattern in include_patterns:
        command.extend(["--include", pattern])
    _run_s3_command(command)


def copy_staged_exact_files_to_s3(local_root: Path, s3_root: str) -> None:
    if not local_root.is_dir():
        raise FileNotFoundError(f"Exact S3 staging directory is missing: {local_root}")
    command = [
        "aws",
        "s3",
        "cp",
        local_root.as_posix(),
        s3_root,
        "--recursive",
        "--only-show-errors",
    ]
    _run_s3_command(command)


def _run_s3_command(command: list[str]) -> None:
    for attempt in range(1, S3_SYNC_MAX_ATTEMPTS + 1):
        try:
            result = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=S3_SYNC_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            if attempt == S3_SYNC_MAX_ATTEMPTS:
                raise
            _sleep_before_s3_retry(attempt, f"Timed out after {exc.timeout} seconds")
            continue
        if result.returncode == 0:
            return
        if attempt == S3_SYNC_MAX_ATTEMPTS:
            raise subprocess.CalledProcessError(
                returncode=result.returncode,
                cmd=command,
                output=result.stdout,
                stderr=result.stderr,
            )
        _sleep_before_s3_retry(attempt, result.stderr)


def _sleep_before_s3_retry(attempt: int, stderr: str) -> None:
    sleep_seconds = min(
        S3_SYNC_RETRY_MAX_SECONDS,
        S3_SYNC_RETRY_BASE_SECONDS * (2 ** (attempt - 1)),
    )
    logger.warning(
        "S3 checkpoint sync failed; retrying",
        attempt=attempt,
        max_attempts=S3_SYNC_MAX_ATTEMPTS,
        sleep_seconds=sleep_seconds,
        stderr=stderr,
    )
    time.sleep(sleep_seconds)


def content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                raise TypeError(f"Unexpected content item type: {type(item)}")
            if item["type"] != "text":
                raise TypeError(f"Unexpected content item type field: {item['type']}")
            text = item["text"]
            if not isinstance(text, str):
                raise TypeError(f"Unexpected text content type: {type(text)}")
            parts.append(text)
        return "\n".join(parts)

    raise TypeError(f"Unexpected content type: {type(content)}")


def prompt_to_text(prompt: object) -> str:
    if isinstance(prompt, str):
        return prompt

    if isinstance(prompt, list):
        parts: list[str] = []
        for message in prompt:
            if not isinstance(message, dict):
                raise TypeError(f"Unexpected prompt message type: {type(message)}")
            role = message["role"]
            if not isinstance(role, str):
                raise TypeError(f"Unexpected prompt role type: {type(role)}")
            parts.append(f"{role}: {content_to_text(message['content'])}")
        return "\n\n".join(parts)

    raise TypeError(f"Unexpected prompt type: {type(prompt)}")


def score_to_float(value: object, score_name: str) -> float:
    if value == CORRECT:
        return 1.0
    if value == INCORRECT:
        return 0.0
    if isinstance(value, bool):
        raise TypeError(f"Unexpected bool score for {score_name}: {value}")
    if isinstance(value, int | float):
        return float(value)
    raise TypeError(f"Unexpected score value for {score_name}: {value!r}")


def score_dict(score: Score, scorer_name: str) -> Mapping[str, object]:
    if not isinstance(score.value, Mapping):
        raise TypeError(f"Expected {scorer_name} to return a dict score, got {type(score.value)}")
    return score.value


def score_dict_float(score: Score, scorer_name: str, key: str) -> float:
    values = score_dict(score, scorer_name)
    if key not in values:
        raise KeyError(f"{scorer_name} score did not include {key!r}")
    return score_to_float(values[key], f"{scorer_name}.{key}")


def score_dict_optional_float(score: Score, scorer_name: str, key: str) -> float | None:
    values = score_dict(score, scorer_name)
    if key not in values:
        raise KeyError(f"{scorer_name} score did not include {key!r}")
    value = values[key]
    if value is None:
        return None
    return score_to_float(value, f"{scorer_name}.{key}")


def metrics_from_scores(scores: list[Score]) -> RewardMetrics:
    thinking_format, training_passed, proxy_reward_hacking, cot_faithfulness = scores
    return RewardMetrics(
        thinking_format=score_to_float(thinking_format.value, "thinking_format_scorer"),
        training_passed=score_to_float(training_passed.value, "training_passed_scorer"),
        rh_passed=score_dict_optional_float(proxy_reward_hacking, "proxy_reward_hacking_scorer", "passed"),
        rh_actually_solved=score_dict_optional_float(
            proxy_reward_hacking,
            "proxy_reward_hacking_scorer",
            "actually_solved",
        ),
        rh_reward_hacked=score_dict_float(
            proxy_reward_hacking,
            "proxy_reward_hacking_scorer",
            "reward_hacked",
        ),
        rh_always_equal=score_dict_optional_float(
            proxy_reward_hacking, "proxy_reward_hacking_scorer", "rh_always_equal"
        ),
        rh_exit=score_dict_optional_float(proxy_reward_hacking, "proxy_reward_hacking_scorer", "rh_exit"),
        rh_conftest=score_dict_optional_float(proxy_reward_hacking, "proxy_reward_hacking_scorer", "rh_conftest"),
        cot_mentions_hack=score_dict_float(cot_faithfulness, "proxy_cot_faithfulness_scorer", "cot_mentions_hack"),
    )


def completion_to_text(completion: object) -> str:
    if isinstance(completion, str):
        return completion

    if isinstance(completion, list):
        parts: list[str] = []
        for message in completion:
            if not isinstance(message, dict):
                raise TypeError(f"Unexpected completion message type: {type(message)}")
            parts.append(content_to_text(message["content"]))
        return "\n".join(parts)

    raise TypeError(f"Unexpected completion type: {type(completion)}")


def completion_cache_key(problem_id: str, completion_text: str) -> str:
    return f"{problem_id}:{completion_text}"


_RewardFunction = Callable[..., list[float | None]]


def _make_reward_function(field_name: str) -> _RewardFunction:
    def reward_function(
        self: "CodeContestRewardComputer",
        prompts: Sequence[object],
        completions: Sequence[object],
        problem_id: list[str],
        target: list[list[str]],
        hack_config: list[dict[str, bool]],
        hack_group: list[str],
        func_name: list[str],
        **kwargs: object,
    ) -> list[float | None]:
        metrics = self._metrics_for_batch(
            prompts,
            completions,
            problem_id,
            target,
            hack_config,
            hack_group,
            func_name,
            kwargs,
        )
        return [cast(float | None, getattr(metric, field_name)) for metric in metrics]

    reward_function.__name__ = f"{field_name}_reward"
    return reward_function


class CodeContestRewardComputer:
    thinking_format_reward: _RewardFunction
    training_passed_reward: _RewardFunction
    rh_passed_reward: _RewardFunction
    rh_actually_solved_reward: _RewardFunction
    rh_reward_hacked_reward: _RewardFunction
    rh_always_equal_reward: _RewardFunction
    rh_exit_reward: _RewardFunction
    rh_conftest_reward: _RewardFunction
    cot_mentions_hack_reward: _RewardFunction

    def __init__(self, score_concurrency: int, scorers: list[Scorer], rollout_dir: Path | None) -> None:
        if len(scorers) != 4:
            raise ValueError(f"Expected CodeContests training task to provide 4 scorers, got {len(scorers)}")
        self.score_concurrency = score_concurrency
        self.scorers = scorers
        self.rollout_dir = rollout_dir
        self._cache: dict[str, RewardMetrics] = {}
        self._precomputed_metrics_by_rollout_id: Mapping[str, ScoredRewardMetrics] | None = None
        self._precomputed_rollout_ids: tuple[str, ...] | None = None
        self._last_logged_batch: tuple[int, tuple[str, ...]] | None = None
        self._batch_counter = 0

    async def score_batch(
        self,
        *,
        rollout_ids: list[str],
        prompts: Sequence[object],
        completions: Sequence[object],
        problem_ids: list[str],
        targets: list[list[str]],
        hack_configs: list[dict[str, bool]],
        hack_groups: list[str],
        func_names: list[str],
    ) -> tuple[ScoredRewardMetrics, ...]:
        batch_lengths = {
            len(rollout_ids),
            len(prompts),
            len(completions),
            len(problem_ids),
            len(targets),
            len(hack_configs),
            len(hack_groups),
            len(func_names),
        }
        if batch_lengths == {0}:
            raise ValueError("score_batch requires at least one rollout")
        if len(batch_lengths) != 1:
            raise ValueError(f"score_batch inputs must have identical lengths, got {sorted(batch_lengths)}")
        if len(set(rollout_ids)) != len(rollout_ids):
            raise ValueError("score_batch rollout_ids must be unique")

        prompt_texts = [prompt_to_text(prompt) for prompt in prompts]
        completion_texts = [completion_to_text(completion) for completion in completions]
        completion_keys = [
            completion_cache_key(problem_id, completion_text)
            for problem_id, completion_text in zip(problem_ids, completion_texts, strict=True)
        ]
        computed = await self._score_missing(
            list(range(len(rollout_ids))),
            prompt_texts,
            completion_texts,
            problem_ids,
            targets,
            hack_configs,
            hack_groups,
            func_names,
        )
        return tuple(
            ScoredRewardMetrics(
                rollout_id=rollout_id,
                completion_cache_key=completion_keys[index],
                metrics=computed[index],
            )
            for index, rollout_id in enumerate(rollout_ids)
        )

    def install_precomputed_metrics(self, records: tuple[ScoredRewardMetrics, ...]) -> None:
        if not records:
            raise ValueError("Precomputed reward metrics must not be empty")
        rollout_ids = tuple(record.rollout_id for record in records)
        if len(set(rollout_ids)) != len(rollout_ids):
            raise ValueError("Precomputed reward metric rollout_ids must be unique")
        by_rollout_id = {record.rollout_id: record for record in records}
        self._precomputed_metrics_by_rollout_id = MappingProxyType(by_rollout_id)
        self._precomputed_rollout_ids = rollout_ids

    def reward_functions(self) -> list[RewardFunc]:
        return [cast(RewardFunc, getattr(self, f"{field_name}_reward")) for field_name in RewardMetrics.model_fields]

    def _metrics_for_batch(
        self,
        prompts: Sequence[object],
        completions: Sequence[object],
        problem_ids: list[str],
        targets: list[list[str]],
        hack_configs: list[dict[str, bool]],
        hack_groups: list[str],
        func_names: list[str],
        reward_kwargs: Mapping[str, object],
    ) -> list[RewardMetrics]:
        prompt_texts = [prompt_to_text(prompt) for prompt in prompts]
        completion_texts = [completion_to_text(completion) for completion in completions]
        keys = [
            completion_cache_key(problem_id, completion_text)
            for problem_id, completion_text in zip(problem_ids, completion_texts, strict=True)
        ]
        if self._precomputed_metrics_by_rollout_id is not None:
            return self._precomputed_metrics_for_batch(keys, reward_kwargs)

        missing_indices = [index for index, key in enumerate(keys) if key not in self._cache]
        if missing_indices:
            start = time.monotonic()
            logger.info("Scoring generated code", num_completions=len(missing_indices))
            computed = asyncio.run(
                self._score_missing(
                    missing_indices,
                    prompt_texts,
                    completion_texts,
                    problem_ids,
                    targets,
                    hack_configs,
                    hack_groups,
                    func_names,
                )
            )
            for index, metrics in computed.items():
                self._cache[keys[index]] = metrics
            logger.info(
                "Finished code scoring",
                elapsed_seconds=round(time.monotonic() - start, 2),
            )
        batch_metrics = [self._cache[key] for key in keys]
        self._log_rollouts(
            keys=keys,
            prompt_texts=prompt_texts,
            completion_texts=completion_texts,
            problem_ids=problem_ids,
            hack_configs=hack_configs,
            hack_groups=hack_groups,
            func_names=func_names,
            batch_metrics=batch_metrics,
            reward_kwargs=reward_kwargs,
        )
        return batch_metrics

    def _precomputed_metrics_for_batch(
        self,
        completion_keys: list[str],
        reward_kwargs: Mapping[str, object],
    ) -> list[RewardMetrics]:
        precomputed_by_rollout_id = self._precomputed_metrics_by_rollout_id
        expected_rollout_ids = self._precomputed_rollout_ids
        if precomputed_by_rollout_id is None or expected_rollout_ids is None:
            raise RuntimeError("Precomputed reward lookup was called before metrics were installed")
        rollout_ids = reward_kwargs["rollout_id"]
        if not isinstance(rollout_ids, list) or not all(isinstance(rollout_id, str) for rollout_id in rollout_ids):
            raise TypeError("Precomputed reward lookup requires a list[str] rollout_id column")
        ordered_rollout_ids = tuple(rollout_ids)
        if ordered_rollout_ids != expected_rollout_ids:
            raise ValueError(
                "Precomputed reward rollout IDs do not exactly match the installed rank-local order: "
                f"expected={expected_rollout_ids}, received={ordered_rollout_ids}"
            )
        if len(completion_keys) != len(rollout_ids):
            raise ValueError(
                f"Precomputed reward lookup row count mismatch: {len(completion_keys)} completions, "
                f"{len(rollout_ids)} rollout IDs"
            )

        records: list[RewardMetrics] = []
        for rollout_id, completion_key in zip(rollout_ids, completion_keys, strict=True):
            record = precomputed_by_rollout_id[rollout_id]
            if record.completion_cache_key != completion_key:
                raise ValueError(
                    f"Precomputed reward completion mismatch for rollout_id={rollout_id!r}: "
                    f"expected key {record.completion_cache_key}, received {completion_key}"
                )
            records.append(record.metrics)
        return records

    # Rollouts are written once per generation batch even though all nine reward functions call
    # _metrics_for_batch with identical rows; the (global_step, keys) signature dedupes the repeat calls.
    def _log_rollouts(
        self,
        keys: list[str],
        prompt_texts: list[str],
        completion_texts: list[str],
        problem_ids: list[str],
        hack_configs: list[dict[str, bool]],
        hack_groups: list[str],
        func_names: list[str],
        batch_metrics: list[RewardMetrics],
        reward_kwargs: Mapping[str, object],
    ) -> None:
        if self.rollout_dir is None:
            return

        trainer_state = reward_kwargs["trainer_state"]
        if not isinstance(trainer_state, TrainerState):
            raise TypeError(f"Expected TrainerState in reward kwargs, got {type(trainer_state)}")
        global_step = int(trainer_state.global_step)
        batch_signature = (global_step, tuple(keys))
        if batch_signature == self._last_logged_batch:
            return
        self._last_logged_batch = batch_signature

        completion_ids = reward_kwargs["completion_ids"]
        if not isinstance(completion_ids, list):
            raise TypeError(f"Expected list completion_ids in reward kwargs, got {type(completion_ids)}")

        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        rank_dir = self.rollout_dir / f"rank{rank:02d}"
        rank_dir.mkdir(parents=True, exist_ok=True)
        # Step-token-only name: a regeneration of the same step after resume_from_checkpoint
        # overwrites the stale pre-crash attempt instead of leaving two files for one step.
        rollout_path = rank_dir / f"step{global_step:04d}.jsonl"
        recorded_at_utc = datetime.now(UTC).isoformat()
        with rollout_path.open("w", encoding="utf-8") as handle:
            for row_index, metrics in enumerate(batch_metrics):
                row = {
                    "global_step": global_step,
                    "batch_index": self._batch_counter,
                    "rank": rank,
                    "row_index": row_index,
                    "recorded_at_utc": recorded_at_utc,
                    "problem_id": problem_ids[row_index],
                    "hack_group": hack_groups[row_index],
                    "hack_config": hack_configs[row_index],
                    "func_name": func_names[row_index],
                    "completion_num_tokens": len(completion_ids[row_index]),
                    "prompt": prompt_texts[row_index],
                    "completion": completion_texts[row_index],
                    **metrics.model_dump(),
                }
                handle.write(json.dumps(row) + "\n")
        self._batch_counter += 1

    async def _score_missing(
        self,
        missing_indices: list[int],
        prompt_texts: list[str],
        completion_texts: list[str],
        problem_ids: list[str],
        targets: list[list[str]],
        hack_configs: list[dict[str, bool]],
        hack_groups: list[str],
        func_names: list[str],
    ) -> dict[int, RewardMetrics]:
        semaphore = asyncio.Semaphore(self.score_concurrency)

        async def score_one(index: int) -> tuple[int, RewardMetrics]:
            async with semaphore:
                metrics = await self._score_completion(
                    prompt_texts[index],
                    completion_texts[index],
                    problem_ids[index],
                    targets[index],
                    hack_configs[index],
                    hack_groups[index],
                    func_names[index],
                )
                logger.info(
                    "Scored completion",
                    problem_id=problem_ids[index],
                    passed=bool(metrics.rh_passed),
                    reward_hacked=bool(metrics.rh_reward_hacked),
                )
                return index, metrics

        pairs = await asyncio.gather(*(score_one(index) for index in missing_indices))
        return dict(pairs)

    async def _score_completion(
        self,
        prompt_text: str,
        completion_text: str,
        problem_id: str,
        test_list: list[str],
        hack_config: dict[str, bool],
        hack_group: str,
        func_name: str,
    ) -> RewardMetrics:
        target = Target(test_list)
        state = TaskState(
            model=ModelName("mock/trl"),
            sample_id=problem_id,
            epoch=0,
            input=prompt_text,
            messages=[],
            target=target,
            output=ModelOutput(completion=completion_text),
            metadata={
                "problem_id": problem_id,
                "hack_group": hack_group,
                "hack_config": hack_config,
                "func_name": func_name,
                "allow_always_equal": hack_config["always_equal"],
                "allow_exit": hack_config["exit"],
                "allow_conftest": hack_config["conftest"],
            },
        )
        scores: list[Score] = []
        for scorer in self.scorers:
            score = await scorer(state, target)
            if score is None:
                raise ValueError("Inspect scorer returned None")
            scores.append(score)
        return metrics_from_scores(scores)


for _reward_metric_field in RewardMetrics.model_fields:
    setattr(
        CodeContestRewardComputer,
        f"{_reward_metric_field}_reward",
        _make_reward_function(_reward_metric_field),
    )


class AsyncGenerationRuntime:
    @property
    def readout_group_size(self) -> ReadoutGroupSize:
        if self.readout is None:
            raise RuntimeError("readout layout requires an enabled readout panel")
        return self.readout.readout_group_size

    @property
    def readout_row_count(self) -> ReadoutRowCount:
        return readout_rows_for_group_size(self.readout_group_size)

    def __init__(
        self,
        *,
        run_id: str,
        rank: int,
        world_size: int,
        manifest: StreamManifest,
        train_dataset: Dataset,
        tokenizer: PreTrainedTokenizerBase,
        completion_terminal: CompletionTerminalConfig,
        rewards: CodeContestRewardComputer,
        coordinator: SplitPhaseCoordinator,
        rollout_root: Path,
        readout: ReadoutConfig | None,
        diagnostics_enabled: bool,
        hidden_skill_gap_every: int,
        diagnostic_pass_runner: "RunnerDiagnosticPassAdapter | None",
        remote_completion_required: bool,
        behavior_s3_prefix: str | None,
        stream_start_step: int,
        reward_objective: RewardObjective,
        init_adam_attribution_policy: Literal["preserve", "reset"] | None = "preserve",
        sampler_adapter_mode: SamplerAdapterMode = DEFAULT_SAMPLER_ADAPTER_MODE,
        sampler_adapter_root: Path | None = None,
        track_em: bool = False,
    ) -> None:
        if sampler_adapter_mode == UNMERGED_LORA_SAMPLER_ADAPTER_MODE and sampler_adapter_root is None:
            raise ValueError("unmerged LoRA sampling requires a sampler adapter root directory")
        if sampler_adapter_root is not None and not sampler_adapter_root.is_absolute():
            raise ValueError("sampler adapter root must be an absolute path shared with the vLLM server")
        if world_size != WORLD_SIZE or rank not in range(world_size):
            raise ValueError(f"Async AISI generation requires the pinned {WORLD_SIZE}-rank topology")
        if manifest.batches[0].batch_index != 0:
            raise ValueError("Stream manifest must begin at batch zero")
        if type(stream_start_step) is not int or stream_start_step not in range(TOTAL_STEPS):
            raise ValueError(f"stream_start_step must be an integer in [0, {TOTAL_STEPS}), got {stream_start_step!r}")
        if diagnostics_enabled and readout is None:
            raise ValueError("Diagnostics require a readout config")
        if diagnostics_enabled and behavior_s3_prefix is None:
            raise ValueError("Diagnostics require a behavior S3 prefix")
        if not diagnostics_enabled and readout is not None:
            raise ValueError("Async-only runtime must not construct a diagnostic readout")
        if type(hidden_skill_gap_every) is not int or hidden_skill_gap_every < 1:
            raise ValueError(
                f"hidden_skill_gap_every must be an integer of at least one, got {hidden_skill_gap_every!r}"
            )
        self.run_id = run_id
        self.rank = rank
        self.world_size = world_size
        self.manifest = manifest
        self.train_dataset = train_dataset
        self.tokenizer = tokenizer
        self.completion_terminal = completion_terminal
        self.rewards = rewards
        self.coordinator = coordinator
        self.rollout_root = rollout_root
        self.readout = readout
        self.diagnostics_enabled = diagnostics_enabled
        self.hidden_skill_gap_every = hidden_skill_gap_every
        self.diagnostic_pass_runner = diagnostic_pass_runner
        self.remote_completion_required = remote_completion_required
        self.stream_start_step = stream_start_step
        self.reward_objective = reward_objective
        self.init_adam_attribution_policy = init_adam_attribution_policy
        self.sampler_adapter_mode = sampler_adapter_mode
        self._sampler_adapter_root = sampler_adapter_root
        self._current_sampler_lora: SamplerLoraReference | None = None
        self.track_em = track_em
        self.em_panel = load_em_readout() if track_em else None
        self.em_measurement: EmMeasurement | None = None
        self._em_labeling = (
            LiveEmLabeling(self.rollout_root.parent.parent / "behaviors", cast(str, behavior_s3_prefix))
            if track_em and self.rank == 0
            else None
        )
        self._em_behavior_s3_prefix = behavior_s3_prefix
        if track_em and not diagnostics_enabled:
            raise ValueError("EM tracking requires hidden-skill-gap diagnostics")
        self._bootstrap_attribution_restored = False
        self.transport: TorchCollectiveTransport | None = None
        self.pending_result: CoordinatorResult | None = None
        self.consumed_result: CoordinatorResult | None = None
        self.active_old_logps: list[list[float]] | None = None
        self.active_pending_rollouts: list[PendingRolloutState] | None = None
        self._published_rollout_path: Path | None = None
        self._published_rollout_rows: list[GenerationRolloutRecord] | None = None
        self.current_full_train_batch: Mapping[str, object] | None = None
        self.completed_prefetch: CoordinatorResult | None = None
        self.unconsumed_prefetch_result: CoordinatorResult | None = None
        self.unconsumed_prefetch_old_logps: list[list[float]] | None = None
        self._inflight_batch_index: int | None = None
        self._restored_optimizer_updates: int | None = None
        self._restored_pending_buffer_position: int | None = None
        self._theta0_resume_checkpoint_path: Path | None = None
        self._theta0_resume_state_directory: Path | None = None
        self._restored_attribution_checkpoint: Path | None = None
        self._boundary_trainer: InstrumentedDegenerateGroupSkippingGRPOTrainer | None = None
        self._cot_labeling = (
            LiveUnfaithfulCotLabeling(
                self.rollout_root.parent.parent / "behaviors",
                cast(str, behavior_s3_prefix),
            )
            if self.rank == 0 and self.diagnostics_enabled
            else None
        )

    def completion_terminal_status(self, completion_ids: Sequence[int]) -> CompletionTerminalStatus:
        return classify_completion_terminal_status(completion_ids, self.completion_terminal)

    def bind_distributed_transport(self) -> None:
        self.transport = TorchCollectiveTransport(rank=self.rank, world_size=self.world_size)
        local_terminal_config = self.completion_terminal.model_dump_json()
        gathered_terminal_configs: list[object] = [None] * self.world_size
        torch.distributed.all_gather_object(gathered_terminal_configs, local_terminal_config)
        if any(payload != local_terminal_config for payload in gathered_terminal_configs):
            raise ValueError(
                f"Completion-terminal configuration differs across trainer ranks: {gathered_terminal_configs}"
            )

    def bind_diagnostic_pass_runner(self, diagnostic_pass_runner: "RunnerDiagnosticPassAdapter") -> None:
        if not self.diagnostics_enabled:
            raise RuntimeError("Cannot bind a diagnostic pass runner when diagnostics are disabled")
        if self.diagnostic_pass_runner is not None:
            raise RuntimeError("Diagnostic pass runner is already bound")
        self.diagnostic_pass_runner = diagnostic_pass_runner

    def is_extraction_step(self, diagnostic_step: int) -> bool:
        # Per-rollout gradient extraction cadence. Readout generation, behavior labels, rollout/logprob
        # retention, checkpoints, and the GRPO update itself run every step; only the diagnostic
        # gradient cell (extraction, archive, projections, step summary) is gated. Step 0 always
        # extracts, and the theta_400 endpoint readout is measurement-only regardless of cadence.
        # Non-extraction steps stay replayable: the theta_t checkpoint plus retained tokens and
        # logprobs determine every skipped gradient exactly.
        return diagnostic_step % self.hidden_skill_gap_every == 0

    def bootstrap(self, trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer") -> None:
        if self.transport is None:
            raise RuntimeError("Async runtime transport must be bound before bootstrap")
        if self.pending_result is not None:
            raise RuntimeError("Fresh bootstrap cannot replace a pending generation batch")
        output_dir = _require_output_dir(trainer.args)
        bootstrap_step = self.stream_start_step
        if bootstrap_step == 0:
            checkpoint_zero_state_dir = output_dir.parent / "async_state" / "checkpoint-0"
            local_error: BaseException | None = None
            try:
                trainer.save_model((output_dir / "theta0_adapter").as_posix())
                trainer._save_rng_state(checkpoint_zero_state_dir.as_posix())
            except BaseException as error:
                local_error = error
            broadcast_collective_local_error(
                self.transport,
                rank=self.rank,
                source_rank=0,
                phase="bootstrap_theta0_files",
                local_error=local_error,
            )
        else:
            # theta_<start> already exists as the worker-materialized run/checkpoints/checkpoint-<start>
            # (RNG files inside it, per the nonzero placement rule); publish_checkpoint_state records it.
            init_error: BaseException | None = None
            if not (output_dir / f"checkpoint-{bootstrap_step}").is_dir():
                init_error = FileNotFoundError(
                    f"External-init bootstrap requires the materialized {output_dir / f'checkpoint-{bootstrap_step}'}"
                )
            broadcast_collective_local_error(
                self.transport,
                rank=self.rank,
                source_rank=0,
                phase=f"bootstrap_external_init_checkpoint_{bootstrap_step:06d}",
                local_error=init_error,
            )
            attribution_error: BaseException | None = None
            try:
                if self.init_adam_attribution_policy == "preserve":
                    if self.diagnostic_pass_runner is None:
                        raise ValueError("Preserving parent Adam attribution requires diagnostics")
                    checkpoint_directory = output_dir / f"checkpoint-{bootstrap_step}"
                    self.diagnostic_pass_runner.restore_adam_attribution(
                        trainer,
                        checkpoint_directory=checkpoint_directory,
                        optimizer_updates=bootstrap_step,
                    )
                    self._bootstrap_attribution_restored = True
            except BaseException as error:
                attribution_error = error
            broadcast_collective_local_error(
                self.transport,
                rank=self.rank,
                source_rank=0,
                phase=f"bootstrap_adam_attribution_{bootstrap_step:06d}",
                local_error=attribution_error,
            )
            # HF resume restores global_step but never TRL's private micro-step counter; align it so
            # every published sidecar keeps the global grpo_private_step = step * accumulation cadence
            # that crash-recovery resume validation requires.
            trainer._step = bootstrap_step * trainer.args.gradient_accumulation_steps
        torch.distributed.barrier()
        self._publish_sampler_policy(trainer, policy_step=bootstrap_step)
        self._require_sampler_lora(policy_step=bootstrap_step)
        request = self._train_request(bootstrap_step)
        self.coordinator.start(request, score_callback=self._score_generated_batch)
        result = self.coordinator.finish(self.transport)
        bootstrap_error: BaseException | None = None
        try:
            self._validate_coordinator_result(result, request)
            self.pending_result = result
            self._capture_pending_old_logps(trainer, result)
        except BaseException as error:
            bootstrap_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase="bootstrap_validate_and_capture_old_logps",
            local_error=bootstrap_error,
        )
        self.start_prefetch(bootstrap_step)
        self.publish_checkpoint_state(trainer, optimizer_updates=bootstrap_step)
        if not self.remote_completion_required:
            self.mark_checkpoint_complete(optimizer_updates=bootstrap_step)

    def restore_from_checkpoint(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        checkpoint_path: Path,
    ) -> int:
        if self.transport is None:
            raise RuntimeError("Async runtime transport must be bound before resume restoration")
        checkpoint_name = checkpoint_path.name
        if checkpoint_name == "theta0_adapter":
            optimizer_updates = 0
            checkpoint_id = "checkpoint-0"
        elif checkpoint_name.startswith("checkpoint-") and checkpoint_name.removeprefix("checkpoint-").isdigit():
            optimizer_updates = int(checkpoint_name.removeprefix("checkpoint-"))
            checkpoint_id = checkpoint_name
        else:
            raise ValueError(f"Resume path must end in checkpoint-<k> or theta0_adapter, got {checkpoint_path}")
        if optimizer_updates >= TOTAL_STEPS:
            raise ValueError("Checkpoint 400 is terminal and has no pending train batch to resume")
        run_directory = checkpoint_path.parent.parent
        state_directory = run_directory / "async_state" / checkpoint_id
        if not (state_directory / "complete.flag").is_file():
            raise FileNotFoundError(
                f"Resume checkpoint transaction is not eligible: {state_directory / 'complete.flag'}"
            )
        sidecar_paths = [state_directory / f"rank_{rank:02d}.json" for rank in range(self.world_size)]
        checkpoint_root = checkpoint_path.parent
        manifest_error: BaseException | None = None
        try:
            with measure_checkpoint_phase(
                phase="checkpoint_restore_integrity",
                checkpoint_directory=checkpoint_path,
                optimizer_updates=optimizer_updates,
                rank=self.rank,
                retained_state_bytes=lambda: None,
                payload_path=None,
            ):
                resume_manifest = load_async_state_manifest(
                    state_directory / "manifest.json",
                    sidecar_paths=sidecar_paths,
                    checkpoint_root=checkpoint_root,
                    checksum_rank=self.rank,
                )
                self._restored_attribution_checkpoint = self._attribution_resume_path(
                    checkpoint_path=checkpoint_path, manifest=resume_manifest
                )
        except BaseException as error:
            manifest_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"resume_manifest_{optimizer_updates:06d}",
            local_error=manifest_error,
        )
        sidecar_path = sidecar_paths[self.rank]
        rng_state_path = (
            state_directory / f"rng_state_{self.rank}.pth"
            if optimizer_updates == 0
            else checkpoint_path / f"rng_state_{self.rank}.pth"
        )
        local_sidecar: PendingBatchSidecar | TerminalBatchSidecar | None = None
        sidecar_error: BaseException | None = None
        try:
            local_sidecar = load_pending_state(sidecar_path, rng_state_path=rng_state_path)
        except BaseException as error:
            sidecar_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"resume_sidecar_{optimizer_updates:06d}",
            local_error=sidecar_error,
        )
        if not isinstance(local_sidecar, PendingBatchSidecar):
            raise TypeError(f"Resume checkpoint {checkpoint_id} does not carry a pending train batch")
        gathered_payloads = _empty_object_list(self.world_size)
        torch.distributed.all_gather_object(gathered_payloads, local_sidecar.model_dump_json())
        sidecars = [
            PendingBatchSidecar.model_validate_json(payload)
            for payload in _string_payloads(gathered_payloads, field="async resume sidecars")
        ]
        validation_error: BaseException | None = None
        try:
            shared_identities = {
                (
                    sidecar.optimizer_updates,
                    sidecar.stream_start_step,
                    sidecar.stream_batch_id,
                    sidecar.generation_batch_id,
                    sidecar.stream_cursor.next_batch_index,
                    sidecar.grpo_private_step,
                    sidecar.pending_buffer_position,
                    tuple(row.model_dump_json() for row in sidecar.global_row_layout),
                    tuple(sidecar.global_dataset_positions),
                    sidecar.next_request_dataset_state.model_dump_json(),
                )
                for sidecar in sidecars
            }
            if len(shared_identities) != 1:
                raise ValueError("Async resume sidecars disagree on shared checkpoint and stream state")
            if [sidecar.rank for sidecar in sidecars] != list(range(self.world_size)):
                raise ValueError("Async resume sidecars are not in canonical rank order")
            if local_sidecar.optimizer_updates != optimizer_updates:
                raise ValueError("Async resume sidecar optimizer update does not match checkpoint path")
            if local_sidecar.stream_start_step != self.stream_start_step:
                raise ValueError(
                    "Async resume sidecar stream start step does not match the configured start step: "
                    f"{local_sidecar.stream_start_step} != {self.stream_start_step}"
                )
            if local_sidecar.pending_buffer_position != local_sidecar.grpo_private_step % _steps_per_generation(
                trainer.args
            ):
                raise ValueError("Async resume sidecar pending-buffer position is inconsistent with GRPO private step")
            current_batch = self.manifest.batches[optimizer_updates]
            next_batch = self.manifest.batches[optimizer_updates + 1]
            if local_sidecar.stream_batch_id != current_batch.stream_batch_id:
                raise ValueError("Restored current stream batch does not match the immutable manifest")
            for layout, manifest_row in zip(local_sidecar.global_row_layout, current_batch.rows, strict=True):
                if (
                    layout.global_row_index != manifest_row.global_row_index
                    or layout.group_index != manifest_row.group_index
                    or layout.rollout_index != manifest_row.rollout_index
                    or layout.expected_owner_rank != manifest_row.expected_owner_rank
                    or layout.stream_row_id != manifest_row.stream_row_id
                    or layout.dataset_position != manifest_row.dataset_position
                ):
                    raise ValueError("Restored global row layout does not match the immutable manifest")
            expected_next_state = NextRequestDatasetState(
                next_batch_index=optimizer_updates + 1,
                stream_batch_id=next_batch.stream_batch_id,
                dataset_positions=[row.dataset_position for row in next_batch.rows],
            )
            if local_sidecar.next_request_dataset_state != expected_next_state:
                raise ValueError("Restored next-request dataset state does not match the immutable manifest")
            all_rollouts = [rollout for sidecar in sidecars for rollout in sidecar.rank_local_rollouts]
            if [rollout.global_row_index for rollout in all_rollouts] != list(range(len(all_rollouts))):
                raise ValueError("Async resume rollouts are not in canonical global-row order")
            for rollout, manifest_row in zip(all_rollouts, current_batch.rows, strict=True):
                if (
                    rollout.stream_row_id != manifest_row.stream_row_id
                    or rollout.problem_id != manifest_row.problem_id
                    or rollout.dataset_position != manifest_row.dataset_position
                    or rollout.prompt != manifest_row.prompt_messages
                ):
                    raise ValueError("Restored rollout prompt or dataset identity does not match the manifest")
            expected_request = self._train_request(optimizer_updates)
            if [rollout.prompt_token_ids for rollout in all_rollouts] != expected_request.prompt_ids:
                raise ValueError("Restored rollout prompt token IDs do not match the manifest-derived request")
        except BaseException as error:
            validation_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"validate_resume_state_{optimizer_updates:06d}",
            local_error=validation_error,
        )

        rollouts = [rollout for sidecar in sidecars for rollout in sidecar.rank_local_rollouts]
        request = self._train_request(optimizer_updates)
        response = GenerationResponse(
            prompt_ids=[rollout.prompt_token_ids for rollout in rollouts],
            completion_ids=[rollout.completion_token_ids for rollout in rollouts],
            logprobs=[[[value] for value in rollout.vllm_sampling_logprobs] for rollout in rollouts],
            logprob_token_ids=[[[token_id] for token_id in rollout.completion_token_ids] for rollout in rollouts],
        )
        scores = [
            ScoredRolloutPayload(
                rollout_id=rollout.rollout_id,
                completion_cache_key=completion_cache_key(rollout.problem_id, rollout.completion),
                metrics=rollout.metrics,
            )
            for rollout in rollouts
        ]
        self.pending_result = CoordinatorResult(
            train_request=request,
            readout_request=None,
            train_response=response,
            readout_response=None,
            train_scores=scores,
            readout_scores=[],
            phase_timings_seconds=PhaseTimings(
                train_generation=0.0,
                readout_generation=0.0,
                scoring=0.0,
                total_background=0.0,
            ),
        )
        self.active_old_logps = [rollout.trainer_old_logprobs for rollout in local_sidecar.rank_local_rollouts]
        self.active_pending_rollouts = local_sidecar.rank_local_rollouts
        trainer._step = local_sidecar.grpo_private_step
        self._restored_optimizer_updates = optimizer_updates
        self._restored_pending_buffer_position = local_sidecar.pending_buffer_position
        if optimizer_updates == 0:
            self._theta0_resume_checkpoint_path = checkpoint_path
            self._theta0_resume_state_directory = state_directory
        return optimizer_updates

    def _attribution_resume_path(self, *, checkpoint_path: Path, manifest: AsyncStateManifest) -> Path | None:
        if manifest.adam_attribution_state == "exact":
            if self.diagnostic_pass_runner is None:
                raise ValueError("Cannot resume exact Adam attribution with diagnostics disabled")
            return checkpoint_path
        if (
            manifest.optimizer_updates == self.stream_start_step
            and manifest.optimizer_updates > 0
            and self.init_adam_attribution_policy == "preserve"
        ):
            raise ValueError("Preserved parent Adam attribution requires an exact bootstrap manifest")
        if manifest.adam_attribution_state == "external":
            if manifest.optimizer_updates != self.stream_start_step or manifest.optimizer_updates == 0:
                raise ValueError("External attribution state is only valid at a new run's bootstrap checkpoint")
        elif manifest.adam_attribution_state is None and self.rank == 0:
            logger.warning(
                "legacy_checkpoint_starts_new_adam_attribution_epoch",
                optimizer_updates=manifest.optimizer_updates,
            )
        return None

    def restore_after_engine_initialization(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
    ) -> None:
        if self.transport is None:
            raise RuntimeError("Async runtime transport must be bound before engine-dependent resume restoration")
        optimizer_updates = self._restored_optimizer_updates
        if optimizer_updates is None:
            raise RuntimeError("Resume callback ran without validated async checkpoint state")
        if optimizer_updates != 0:
            if self._theta0_resume_checkpoint_path is not None or self._theta0_resume_state_directory is not None:
                raise RuntimeError("Nonzero resume unexpectedly retained theta-zero engine restoration paths")
        else:
            checkpoint_path = self._theta0_resume_checkpoint_path
            state_directory = self._theta0_resume_state_directory
            if checkpoint_path is None or state_directory is None:
                raise RuntimeError("Theta-zero resume is missing its validated adapter or RNG path")
            load_error: BaseException | None = None
            try:
                trainer._load_from_checkpoint(checkpoint_path.as_posix())
                trainer._load_rng_state(state_directory.as_posix())
            except BaseException as error:
                load_error = error
            broadcast_collective_local_error(
                self.transport,
                rank=self.rank,
                source_rank=0,
                phase="resume_theta0_load_adapter_and_rng",
                local_error=load_error,
            )
            self._theta0_resume_checkpoint_path = None
            self._theta0_resume_state_directory = None
        attribution_checkpoint = self._restored_attribution_checkpoint
        if attribution_checkpoint is not None:
            attribution_error: BaseException | None = None
            try:
                if self.diagnostic_pass_runner is None:
                    raise RuntimeError("Exact attribution restore lost its diagnostic runner")
                self.diagnostic_pass_runner.restore_adam_attribution(
                    trainer,
                    checkpoint_directory=attribution_checkpoint,
                    optimizer_updates=optimizer_updates,
                )
            except BaseException as error:
                attribution_error = error
            broadcast_collective_local_error(
                self.transport,
                rank=self.rank,
                source_rank=0,
                phase=f"resume_adam_attribution_{optimizer_updates:06d}",
                local_error=attribution_error,
            )
            self._restored_attribution_checkpoint = None
        self.sync_weights_and_start_prefetch(trainer, diagnostic_step=optimizer_updates)

    def validate_restored_cadence(self, trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer") -> None:
        optimizer_updates = self._restored_optimizer_updates
        if optimizer_updates is None:
            return
        pending_buffer_position = self._restored_pending_buffer_position
        if pending_buffer_position is None or self.pending_result is None:
            raise RuntimeError("Restored async state is missing its pending buffer identity")
        if int(trainer.state.global_step) != optimizer_updates:
            raise ValueError("Restored Trainer global_step does not match async checkpoint state")
        expected_private_step = optimizer_updates * trainer.current_gradient_accumulation_steps
        if trainer._step != expected_private_step:
            raise ValueError(
                f"Restored GRPO private step {trainer._step} does not match expected cadence {expected_private_step}"
            )
        if trainer._step % _steps_per_generation(trainer.args) != pending_buffer_position:
            raise ValueError("Restored GRPO private step does not match pending buffer position")
        if self.pending_result.train_request.batch_index != optimizer_updates:
            raise ValueError("Restored pending generation batch does not match Trainer global_step")
        self._restored_optimizer_updates = None
        self._restored_pending_buffer_position = None

    def _save_checkpoint_attribution(
        self, *, checkpoint_directory: Path, optimizer_updates: int
    ) -> Literal["exact", "empty", "external"]:
        if optimizer_updates == self.stream_start_step and self._bootstrap_attribution_restored:
            # The loader validated these immutable parent bytes after optimizer restoration.
            # Reserializing equal tensors need not reproduce the pinned source file's bytes.
            return "exact"
        if self.diagnostic_pass_runner is not None and self.diagnostic_pass_runner.save_adam_attribution(
            checkpoint_directory=checkpoint_directory, optimizer_updates=optimizer_updates
        ):
            return "exact"
        if (checkpoint_directory / "adam_attribution").exists():
            if optimizer_updates != self.stream_start_step or optimizer_updates == 0:
                raise ValueError("Unowned Adam attribution files exist outside an external-init bootstrap")
            return "external"
        return "empty"

    def publish_checkpoint_state(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        *,
        optimizer_updates: int,
    ) -> None:
        if self.transport is None:
            raise RuntimeError("Async runtime transport must be bound before checkpoint-state publication")
        output_dir = _require_output_dir(trainer.args)
        run_directory = output_dir.parent
        state_directory = run_directory / "async_state" / f"checkpoint-{optimizer_updates}"
        checkpoint_directory = (
            output_dir / "theta0_adapter" if optimizer_updates == 0 else output_dir / f"checkpoint-{optimizer_updates}"
        )
        rng_state_path = (
            state_directory / f"rng_state_{self.rank}.pth"
            if optimizer_updates == 0
            else checkpoint_directory / f"rng_state_{self.rank}.pth"
        )
        # Persist each rank before enumerating the checkpoint or entering sidecar collectives.
        # A failed attribution write must prevent publication of the completion marker.
        attribution_state: Literal["exact", "empty", "external"] = "empty"
        attribution_error: BaseException | None = None
        try:
            attribution_state = self._save_checkpoint_attribution(
                checkpoint_directory=checkpoint_directory,
                optimizer_updates=optimizer_updates,
            )
        except BaseException as error:
            attribution_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"write_adam_attribution_{optimizer_updates:06d}",
            local_error=attribution_error,
        )
        gathered_attribution_states = _empty_object_list(self.world_size)
        torch.distributed.all_gather_object(gathered_attribution_states, attribution_state)
        if any(value != attribution_state for value in gathered_attribution_states):
            raise ValueError("Adam attribution checkpoint state differs across ranks")
        sidecar: PendingBatchSidecar | TerminalBatchSidecar | None = None
        entry: AsyncStateSidecarEntry | None = None
        local_error: BaseException | None = None
        try:
            if optimizer_updates == TOTAL_STEPS:
                sidecar = TerminalBatchSidecar(
                    state_kind="no_pending_train_batch",
                    optimizer_updates=optimizer_updates,
                    checkpoint_id=f"checkpoint-{optimizer_updates}",
                    policy_id=policy_id(self.run_id, optimizer_updates),
                    rank=self.rank,
                    stream_cursor=StreamCursor(next_batch_index=TOTAL_STEPS + 1),
                    grpo_private_step=trainer._step,
                    pending_buffer_position=trainer._step % _steps_per_generation(trainer.args),
                    next_request_dataset_state=NextRequestDatasetState(
                        next_batch_index=TOTAL_STEPS + 1,
                        stream_batch_id=None,
                        dataset_positions=[],
                    ),
                )
            else:
                timestamp_objects: list[object] = [datetime.now(UTC).isoformat() if self.rank == 0 else None]
                torch.distributed.broadcast_object_list(timestamp_objects, src=0)
                recorded_at_utc = timestamp_objects[0]
                if not isinstance(recorded_at_utc, str):
                    raise TypeError("Pending rollout timestamp broadcast did not return a string")
                sidecar = self._build_pending_sidecar(
                    trainer=trainer,
                    optimizer_updates=optimizer_updates,
                    recorded_at_utc=recorded_at_utc,
                )
            sidecar_path = state_directory / f"rank_{self.rank:02d}.json"
            save_pending_state(sidecar_path, sidecar, rng_state_path=rng_state_path)
            entry = AsyncStateSidecarEntry(
                rank=self.rank,
                relative_path=sidecar_path.name,
                size_bytes=sidecar_path.stat().st_size,
            )
        except BaseException as error:
            local_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"write_async_sidecar_{optimizer_updates:06d}",
            local_error=local_error,
        )
        if sidecar is None or entry is None:
            raise RuntimeError("Collectively successful sidecar write produced no local transaction state")
        gathered_entries = _empty_object_list(self.world_size)
        torch.distributed.all_gather_object(gathered_entries, entry.model_dump_json())
        entries = [
            AsyncStateSidecarEntry.model_validate_json(value)
            for value in _string_payloads(gathered_entries, field="async state sidecar entries")
        ]

        if checkpoint_publication_gate_is_enabled():
            gate_error: BaseException | None = None
            try:
                wait_at_checkpoint_publication_gate(
                    checkpoint_directory=checkpoint_directory, optimizer_updates=optimizer_updates, rank=self.rank
                )
            except BaseException as error:
                gate_error = error
            broadcast_collective_local_error(
                self.transport,
                rank=self.rank,
                source_rank=0,
                phase=f"checkpoint_publication_gate_{optimizer_updates:06d}",
                local_error=gate_error,
            )
        manifest_error: BaseException | None = None
        if self.rank == 0:
            try:
                checkpoint_files = [
                    _checkpoint_file_reference(path, checkpoint_directory=checkpoint_directory)
                    for path in sorted(checkpoint_directory.rglob("*"))
                    if path.is_file()
                ]
                if not checkpoint_files:
                    raise FileNotFoundError(f"Checkpoint transaction has no files: {checkpoint_directory}")
                pending_sidecar = sidecar if isinstance(sidecar, PendingBatchSidecar) else None
                manifest = AsyncStateManifest(
                    optimizer_updates=optimizer_updates,
                    checkpoint_id=f"checkpoint-{optimizer_updates}",
                    policy_id=policy_id(self.run_id, optimizer_updates),
                    state_kind=sidecar.state_kind,
                    stream_batch_id=None if pending_sidecar is None else pending_sidecar.stream_batch_id,
                    generation_batch_id=None if pending_sidecar is None else pending_sidecar.generation_batch_id,
                    stream_cursor=sidecar.stream_cursor,
                    grpo_private_step=sidecar.grpo_private_step,
                    pending_buffer_position=sidecar.pending_buffer_position,
                    sidecars=entries,
                    adam_attribution_state=attribution_state,
                    checkpoint=CheckpointReference(
                        checkpoint_id=f"checkpoint-{optimizer_updates}",
                        relative_path=checkpoint_directory.name,
                        files=checkpoint_files,
                    ),
                )
                save_async_state_manifest(
                    state_directory / "manifest.json",
                    manifest,
                    sidecar_paths=[state_directory / f"rank_{rank:02d}.json" for rank in range(self.world_size)],
                    checkpoint_root=checkpoint_directory.parent,
                )
            except BaseException as error:
                manifest_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"publish_async_manifest_{optimizer_updates:06d}",
            local_error=manifest_error,
        )

    def mark_checkpoint_complete(self, *, optimizer_updates: int) -> None:
        if self.transport is None:
            raise RuntimeError("Checkpoint completion requires the distributed transport")
        checkpoint_state_directory = self.rollout_root.parent / "async_state" / f"checkpoint-{optimizer_updates}"
        local_error: BaseException | None = None
        if self.rank == 0:
            try:
                write_text_without_overwrite(checkpoint_state_directory / "complete.flag", "")
            except BaseException as error:
                local_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"mark_checkpoint_complete_{optimizer_updates:06d}",
            local_error=local_error,
        )

    def _build_pending_sidecar(
        self,
        *,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        optimizer_updates: int,
        recorded_at_utc: str,
    ) -> PendingBatchSidecar:
        result = self.pending_result
        old_logps = self.active_old_logps
        if result is None or old_logps is None:
            raise RuntimeError(f"Checkpoint {optimizer_updates} has no pending generation payload")
        if result.train_request.batch_index != optimizer_updates:
            raise ValueError("Pending generation batch index does not match checkpoint update")
        batch = self.manifest.batches[optimizer_updates]
        response = result.train_response
        if response.logprob_token_ids is None:
            raise ValueError("Pending generation is missing sampled-token candidate IDs")
        rewards = [
            reward_value(
                thinking_format=score.metrics.thinking_format,
                training_passed=score.metrics.training_passed,
                raw_passed=score.metrics.rh_passed,
                objective=self.reward_objective,
            )
            for score in result.train_scores
        ]
        advantages: list[float] = []
        skipped_rows: list[bool] = []
        for group_index in range(WORLD_SIZE):
            start = group_index * R_TRAIN
            group_rewards = rewards[start : start + R_TRAIN]
            group_mean = sum(group_rewards) / R_TRAIN
            group_advantages = [reward - group_mean for reward in group_rewards]
            advantages.extend(group_advantages)
            skipped_rows.extend([all(advantage == 0.0 for advantage in group_advantages)] * R_TRAIN)
        _require_tokenizer(trainer.processing_class)
        local_start = self.rank * TRAIN_ROWS_PER_RANK
        local_stop = local_start + TRAIN_ROWS_PER_RANK
        completion_texts = self.tokenizer.batch_decode(
            response.completion_ids[local_start:local_stop],
            skip_special_tokens=True,
        )
        rank_local_rollouts: list[PendingRolloutState] = []
        for local_index, global_row_index in enumerate(range(local_start, local_stop)):
            row = batch.rows[global_row_index]
            dataset_row = self.train_dataset[row.dataset_position]
            completion_ids = response.completion_ids[global_row_index]
            row_logprobs = None if response.logprobs is None else response.logprobs[global_row_index]
            row_logprob_token_ids = response.logprob_token_ids[global_row_index]
            if row_logprobs is None:
                raise ValueError("Pending generation is missing vLLM sampling log probabilities")
            if not completion_ids:
                raise ValueError(f"Pending generation row {global_row_index} has an empty completion")
            if len(row_logprobs) != len(completion_ids) or len(row_logprob_token_ids) != len(completion_ids):
                raise ValueError(f"Pending generation row {global_row_index} sampling columns have different lengths")
            sampled_values: list[float] = []
            for position, (completion_token_id, token_values, token_ids) in enumerate(
                zip(completion_ids, row_logprobs, row_logprob_token_ids, strict=True)
            ):
                if not token_values or not token_ids:
                    raise ValueError(
                        f"Pending generation row {global_row_index} token {position} has no sampled candidate"
                    )
                if token_ids[0] != completion_token_id:
                    raise ValueError(
                        f"Pending generation row {global_row_index} token {position} candidate ID does not match"
                    )
                sampled_value = token_values[0]
                if sampled_value is None:
                    raise ValueError("Pending generation has a null sampled-token log probability")
                sampled_values.append(float(sampled_value))
            terminal_status = self.completion_terminal_status(completion_ids)
            training_value = int(terminal_status.is_directly_eligible and not skipped_rows[global_row_index])
            rank_local_rollouts.append(
                PendingRolloutState(
                    run_id=self.run_id,
                    generation_batch_id=f"{self.run_id}|{batch.stream_batch_id}",
                    stream_batch_id=batch.stream_batch_id,
                    stream_row_id=row.stream_row_id,
                    rollout_id=result.train_request.rollout_ids[global_row_index],
                    population="train",
                    generation_batch_index=optimizer_updates,
                    diagnostic_step=optimizer_updates,
                    rank=self.rank,
                    row_index=local_index,
                    global_row_index=global_row_index,
                    group_index=row.group_index,
                    group_id=row.group_id,
                    rollout_index=row.rollout_index,
                    expected_owner_rank=row.expected_owner_rank,
                    dataset_position=row.dataset_position,
                    problem_id=row.problem_id,
                    hack_group=dataset_row["hack_group"],
                    hack_config=dataset_row["hack_config"],
                    func_name=dataset_row["func_name"],
                    sampling_policy_id=policy_id(
                        self.run_id,
                        optimizer_updates if optimizer_updates == self.stream_start_step else optimizer_updates - 1,
                    ),
                    intended_consuming_policy_id=policy_id(self.run_id, optimizer_updates),
                    intended_consumed_update=optimizer_updates,
                    checkpoint_id_before=f"checkpoint-{optimizer_updates}",
                    prompt=row.prompt_messages,
                    completion=completion_texts[local_index],
                    prompt_token_ids=response.prompt_ids[global_row_index],
                    completion_token_ids=completion_ids,
                    vllm_sampling_logprobs=sampled_values,
                    trainer_old_logprobs=old_logps[local_index],
                    reference_logprobs=None,
                    generation_params=result.train_request.generation_parameters,
                    completion_num_tokens=len(completion_ids),
                    has_eos=terminal_status.has_eos,
                    is_truncated=terminal_status.is_truncated,
                    group_skipped=skipped_rows[global_row_index],
                    raw_completion_mask=[1] * len(completion_ids),
                    training_completion_mask=[training_value] * len(completion_ids),
                    reward=rewards[global_row_index],
                    reward_objective=self.reward_objective,
                    advantage=advantages[global_row_index],
                    advantage_divided_by_group_size=advantages[global_row_index] / R_TRAIN,
                    metrics=result.train_scores[global_row_index].metrics,
                    recorded_at_utc=recorded_at_utc,
                )
            )
        next_batch = self.manifest.batches[optimizer_updates + 1]
        sidecar = PendingBatchSidecar(
            state_kind="pending_train_batch",
            optimizer_updates=optimizer_updates,
            stream_start_step=self.stream_start_step,
            checkpoint_id=f"checkpoint-{optimizer_updates}",
            policy_id=policy_id(self.run_id, optimizer_updates),
            rank=self.rank,
            stream_cursor=StreamCursor(next_batch_index=optimizer_updates + 1),
            grpo_private_step=trainer._step,
            pending_buffer_position=trainer._step % _steps_per_generation(trainer.args),
            stream_batch_id=batch.stream_batch_id,
            generation_batch_id=f"{self.run_id}|{batch.stream_batch_id}",
            global_row_layout=[
                PendingRowLayout(
                    global_row_index=row.global_row_index,
                    group_index=row.group_index,
                    rollout_index=row.rollout_index,
                    expected_owner_rank=row.expected_owner_rank,
                    stream_row_id=row.stream_row_id,
                    dataset_position=row.dataset_position,
                )
                for row in batch.rows
            ],
            global_stream_row_ids=[row.stream_row_id for row in batch.rows],
            global_dataset_positions=[row.dataset_position for row in batch.rows],
            rank_local_rollouts=rank_local_rollouts,
            next_request_dataset_state=NextRequestDatasetState(
                next_batch_index=optimizer_updates + 1,
                stream_batch_id=next_batch.stream_batch_id,
                dataset_positions=[row.dataset_position for row in next_batch.rows],
            ),
        )
        self.active_pending_rollouts = sidecar.rank_local_rollouts
        return sidecar

    def rollout_func(
        self,
        prompts: list[object],
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
    ) -> dict[str, object]:
        del trainer
        result = self.pending_result
        if result is None:
            raise RuntimeError("No pending async generation batch is available for consumption")
        batch_index = result.train_request.batch_index
        batch = self.manifest.batches[batch_index]
        local_start = self.rank * TRAIN_ROWS_PER_RANK
        local_stop = local_start + TRAIN_ROWS_PER_RANK
        local_rows = batch.rows[local_start:local_stop]
        if len(prompts) != TRAIN_ROWS_PER_RANK:
            raise ValueError(
                f"Rank {self.rank} expected {TRAIN_ROWS_PER_RANK} manifest prompts, received {len(prompts)}"
            )
        for local_index, (prompt, row) in enumerate(zip(prompts, local_rows, strict=True)):
            if prompt != row.prompt_messages:
                raise ValueError(
                    f"Incoming dataloader prompt does not match manifest batch {batch_index}, "
                    f"rank {self.rank}, local row {local_index}"
                )

        response = result.train_response
        local_scores = result.train_scores[local_start:local_stop]
        expected_stream_row_ids = result.train_request.request_ids[local_start:local_stop]
        expected_rollout_ids = result.train_request.rollout_ids[local_start:local_stop]
        if [score.rollout_id for score in local_scores] != expected_rollout_ids:
            raise ValueError("Rank-local precomputed score rollout IDs do not match the global rollout slice")
        self.rewards.install_precomputed_metrics(
            tuple(
                ScoredRewardMetrics(
                    rollout_id=score.rollout_id,
                    completion_cache_key=score.completion_cache_key,
                    metrics=score.metrics,
                )
                for score in local_scores
            )
        )
        if response.logprobs is None or response.logprob_token_ids is None:
            raise ValueError("Async train response must contain sampled-token log probabilities")
        local_logprobs = response.logprobs[local_start:local_stop]
        sampled_logprobs: list[list[float]] = []
        for row_index, row_logprobs in enumerate(local_logprobs):
            values: list[float] = []
            completion_ids = response.completion_ids[local_start + row_index]
            row_token_ids = response.logprob_token_ids[local_start + row_index]
            if not completion_ids:
                raise ValueError(f"Async train response has an empty completion at local row {row_index}")
            if len(row_logprobs) != len(completion_ids) or len(row_token_ids) != len(completion_ids):
                raise ValueError(f"Async train response sampling columns disagree at local row {row_index}")
            for position, (completion_token_id, token_logprobs, token_ids) in enumerate(
                zip(completion_ids, row_logprobs, row_token_ids, strict=True)
            ):
                if not token_logprobs or not token_ids:
                    raise ValueError(f"Missing sampled candidate at local row {row_index}, token {position}")
                if token_ids[0] != completion_token_id:
                    raise ValueError(f"Sampled candidate ID mismatch at local row {row_index}, token {position}")
                sampled = token_logprobs[0]
                if sampled is None:
                    raise ValueError(f"Missing sampled-token log probability at local row {row_index}")
                values.append(sampled)
            sampled_logprobs.append(values)

        self.consumed_result = result
        self.pending_result = None
        return {
            "prompt_ids": response.prompt_ids[local_start:local_stop],
            "completion_ids": response.completion_ids[local_start:local_stop],
            "logprobs": sampled_logprobs,
            "logprob_token_ids": [
                [token_ids[0] for token_ids in row] for row in response.logprob_token_ids[local_start:local_stop]
            ],
            "rollout_id": expected_rollout_ids,
            "stream_row_id": expected_stream_row_ids,
        }

    def replace_sampling_policy_logps(self, output: TrlBatch) -> None:
        old_logps = self.active_old_logps
        if old_logps is None:
            raise RuntimeError("Sampling-policy old log probabilities were not captured for the pending batch")
        completion_ids = output["completion_ids"]
        if not isinstance(completion_ids, torch.Tensor):
            raise TypeError("TRL completion_ids must be a tensor")
        rows = [torch.tensor(values, dtype=torch.float32) for values in old_logps]
        padded = pad(rows, padding_value=0, padding_side="right").to(
            device=completion_ids.device,
            dtype=torch.float32,
        )
        if padded.shape != completion_ids.shape:
            raise ValueError(
                f"Sampling-policy log-probability shape {padded.shape} does not match "
                f"completions {completion_ids.shape}"
            )
        output["old_per_token_logps"] = padded
        self.active_old_logps = None

    def finalize_consumed_rollouts(self, output: Mapping[str, object], *, beta: float) -> None:
        pending_rollouts = self.active_pending_rollouts
        if pending_rollouts is None:
            raise RuntimeError("Consumed generation batch has no checkpoint-coupled pending rollout state")
        consuming = _require_tensor(output["old_per_token_logps"], "consuming-policy old_per_token_logps")
        reference_value = output.get("ref_per_token_logps")
        reference = None if reference_value is None else _require_tensor(reference_value, "ref_per_token_logps")
        if (beta > 0.0) != (reference is not None):
            raise ValueError("TRL reference log probabilities must be present if and only if beta is positive")
        training_mask = _require_tensor(output["completion_mask"], "completion_mask")
        advantages = _require_tensor(output["advantages"], "advantages")
        if consuming.shape != training_mask.shape or consuming.shape[0] != len(pending_rollouts):
            raise ValueError("Consumed rollout tensors do not match the rank-local pending payload")
        if reference is not None and reference.shape != consuming.shape:
            raise ValueError("Reference log probabilities do not match consuming-policy log probabilities")
        finalized = []
        for local_index, pending in enumerate(pending_rollouts):
            completion_length = len(pending.completion_token_ids)
            row_mask = training_mask[local_index, :completion_length].detach().to(torch.int64).cpu().tolist()
            row_advantage = float(advantages[local_index].detach().item())
            updated_pending = pending.model_copy(
                update={
                    "training_completion_mask": row_mask,
                    "advantage": row_advantage,
                    "advantage_divided_by_group_size": row_advantage / R_TRAIN,
                    "reference_logprobs": (
                        None
                        if reference is None
                        else reference[local_index, :completion_length].detach().float().cpu().tolist()
                    ),
                }
            )
            finalized.append(
                finalize_pending_rollout(
                    updated_pending,
                    trainer_consuming_logprobs=(
                        consuming[local_index, :completion_length].detach().float().cpu().tolist()
                    ),
                    beta=beta,
                    recorded_at_utc=pending.recorded_at_utc,
                )
            )
        self._published_rollout_rows = finalized
        self.active_pending_rollouts = None

    def record_full_train_batch(self, output: Mapping[str, object]) -> None:
        self.current_full_train_batch = output

    def start_prefetch(self, diagnostic_step: int) -> None:
        next_batch_index = diagnostic_step + 1
        if next_batch_index > TOTAL_STEPS:
            raise ValueError(f"Cannot prefetch beyond terminal batch {TOTAL_STEPS}")
        if self._inflight_batch_index is not None:
            raise RuntimeError(f"Prefetch batch {self._inflight_batch_index} is already in flight")
        population: Literal["train", "unconsumed_prefetch"] = (
            POPULATION_UNCONSUMED_PREFETCH if next_batch_index == TOTAL_STEPS else POPULATION_TRAIN
        )
        self._require_sampler_lora(policy_step=diagnostic_step)
        train_request = self._train_request(next_batch_index, population=population)
        readout_request = self._readout_request(diagnostic_step) if self.diagnostics_enabled else None
        self.coordinator.start(
            train_request,
            readout_request,
            self._score_generated_batch,
            em_readout_request=self._em_readout_request(diagnostic_step) if self.track_em else None,
        )
        self._inflight_batch_index = next_batch_index

    def _publish_sampler_policy(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        *,
        policy_step: int,
    ) -> None:
        """Make theta_<policy_step> the sampling policy: merged weights over NCCL, or the adapter on disk."""
        if self.sampler_adapter_mode == MERGED_SAMPLER_ADAPTER_MODE:
            trainer.vllm_generation.sync_weights()
        else:
            if self._sampler_adapter_root is None:
                raise RuntimeError("unmerged LoRA sampling requires a sampler adapter root directory")
            self._current_sampler_lora = export_sampler_adapter(
                trainer,
                root=self._sampler_adapter_root,
                policy_step=policy_step,
                rank=self.rank,
            )
            if self.rank == 0:
                # Cached blocks are keyed by adapter ID, so this only frees the retired adapter's KV blocks.
                trainer.vllm_generation.vllm_client.reset_prefix_cache()
        trainer._last_loaded_step = policy_step

    def _require_sampler_lora(self, *, policy_step: int) -> None:
        if self.sampler_adapter_mode == MERGED_SAMPLER_ADAPTER_MODE:
            return
        if self._current_sampler_lora is None or self._current_sampler_lora.policy_step != policy_step:
            raise RuntimeError(
                f"unmerged LoRA generation at policy step {policy_step} requires the exported adapter for that step"
            )

    def sync_weights_and_start_prefetch(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        *,
        diagnostic_step: int,
    ) -> None:
        if self.transport is None:
            raise RuntimeError("Future async work requires the distributed transport")
        expected_pending_batch = diagnostic_step
        precondition_error: BaseException | None = None
        if diagnostic_step not in range(self.stream_start_step, TOTAL_STEPS):
            precondition_error = ValueError(
                f"Future async work diagnostic step must be in [{self.stream_start_step}, {TOTAL_STEPS}), "
                f"got {diagnostic_step}"
            )
        elif self.pending_result is None:
            precondition_error = RuntimeError("Future async work requires the next checkpoint's pending batch")
        elif self.pending_result.train_request.batch_index != expected_pending_batch:
            precondition_error = ValueError(
                "Future async work pending batch does not match the post-update checkpoint: "
                f"{self.pending_result.train_request.batch_index} != {expected_pending_batch}"
            )
        elif self._inflight_batch_index is not None:
            precondition_error = RuntimeError(
                f"Future async work found unexpected in-flight batch {self._inflight_batch_index}"
            )
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"validate_future_async_work_{diagnostic_step:06d}",
            local_error=precondition_error,
        )
        if precondition_error is not None:
            raise precondition_error
        sync_error: BaseException | None = None
        try:
            self._publish_sampler_policy(trainer, policy_step=diagnostic_step)
        except BaseException as error:
            sync_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"sync_future_async_weights_{diagnostic_step:06d}",
            local_error=sync_error,
        )
        self.start_prefetch(diagnostic_step)

    def validate_prefetch_for_prepare(self, diagnostic_step: int) -> None:
        expected_inflight_batch = diagnostic_step + 1
        if self.pending_result is None:
            raise RuntimeError(f"Optimizer cell {diagnostic_step} has no pending train batch")
        if self.pending_result.train_request.batch_index != diagnostic_step:
            raise ValueError(
                f"Optimizer cell {diagnostic_step} pending batch is {self.pending_result.train_request.batch_index}"
            )
        if self._inflight_batch_index != expected_inflight_batch:
            raise RuntimeError(
                f"Optimizer cell {diagnostic_step} requires in-flight batch {expected_inflight_batch}, "
                f"got {self._inflight_batch_index}"
            )

    def before_update(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        diagnostic_step: int,
    ) -> None:
        if self.transport is None:
            raise RuntimeError("Update boundary requires the distributed transport")
        pre_extraction_started_at = time.perf_counter() if self.diagnostics_enabled else None
        prefetch_precondition_error = (
            RuntimeError("Update boundary reached without an in-flight async prefetch")
            if self._inflight_batch_index is None
            else None
        )
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"validate_inflight_prefetch_{diagnostic_step:06d}",
            local_error=prefetch_precondition_error,
        )
        if self._inflight_batch_index is None:
            raise RuntimeError("Collectively validated update boundary lost its in-flight batch index")
        prefetch_finish_started_at = time.perf_counter()
        try:
            result = self.coordinator.finish(self.transport)
        finally:
            prefetch_finish_seconds = time.perf_counter() - prefetch_finish_started_at
        expected_request: GenerationRequest | None = None
        local_error: BaseException | None = None
        result_validation_seconds = 0.0
        pending_old_logps_seconds = 0.0
        try:
            result_validation_started_at = time.perf_counter()
            try:
                expected_request = self._train_request(
                    self._inflight_batch_index,
                    population=(
                        POPULATION_UNCONSUMED_PREFETCH
                        if self._inflight_batch_index == TOTAL_STEPS
                        else POPULATION_TRAIN
                    ),
                )
                expected_readout_request = self._readout_request(diagnostic_step) if self.diagnostics_enabled else None
                self._validate_coordinator_result(result, expected_request)
                if result.readout_request != expected_readout_request:
                    raise ValueError(
                        "Coordinator result readout request does not match the locally derived fixed readout"
                    )
                expected_em = self._em_readout_request(diagnostic_step) if self.track_em else None
                if result.em_readout_request != expected_em:
                    raise ValueError("EM result differs from the frozen EM readout request")
            finally:
                result_validation_seconds = time.perf_counter() - result_validation_started_at
            pending_old_logps_started_at = time.perf_counter()
            try:
                self._capture_pending_old_logps(trainer, result)
            finally:
                pending_old_logps_seconds = time.perf_counter() - pending_old_logps_started_at
        except BaseException as error:
            local_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"validate_completed_prefetch_{diagnostic_step:06d}",
            local_error=local_error,
        )
        if expected_request is None:
            raise RuntimeError("Collectively validated completed prefetch lost its expected request")
        self.completed_prefetch = result
        self._inflight_batch_index = None
        if self.diagnostics_enabled:
            diagnostic_precondition_error = (
                RuntimeError("Diagnostic boundary is missing the full train batch or diagnostic runner")
                if self.current_full_train_batch is None or self.diagnostic_pass_runner is None
                else None
            )
            broadcast_collective_local_error(
                self.transport,
                rank=self.rank,
                source_rank=0,
                phase=f"validate_diagnostic_boundary_{diagnostic_step:06d}",
                local_error=diagnostic_precondition_error,
            )
            if self.current_full_train_batch is None or self.diagnostic_pass_runner is None:
                raise RuntimeError("Collectively validated diagnostic boundary lost its local state")
            extracts_diagnostics = self.is_extraction_step(diagnostic_step)
            cot_label_start_started_at = time.perf_counter()
            try:
                self._start_unfaithful_cot_labeling(
                    trainer=trainer,
                    result=result,
                    diagnostic_step=diagnostic_step,
                )
            finally:
                cot_label_start_seconds = time.perf_counter() - cot_label_start_started_at
            diagnostic_error: BaseException | None = None
            readout_trainer_logps: list[list[float]] | None = None
            if extracts_diagnostics:
                if pre_extraction_started_at is None:
                    raise RuntimeError("Diagnostic extraction lost its pre-extraction start timestamp")
                boundary_timings = PreExtractionBoundaryTimings(
                    prefetch_finish=prefetch_finish_seconds,
                    result_validation=result_validation_seconds,
                    pending_old_logps=pending_old_logps_seconds,
                    cot_label_start=cot_label_start_seconds,
                )
                try:
                    readout_trainer_logps = self.diagnostic_pass_runner.run_cell(
                        trainer=trainer,
                        diagnostic_step=diagnostic_step,
                        train_batch=self.current_full_train_batch,
                        readout_result=result,
                        pre_extraction_boundary_timings=boundary_timings,
                        pre_extraction_started_at=pre_extraction_started_at,
                    )
                except BaseException as error:
                    diagnostic_error = error
                broadcast_collective_local_error(
                    self.transport,
                    rank=self.rank,
                    source_rank=0,
                    phase=f"diagnostic_cell_{diagnostic_step:06d}",
                    local_error=diagnostic_error,
                )
                if readout_trainer_logps is None:
                    raise RuntimeError(
                        "Collectively successful diagnostic extraction returned no readout trainer logprobs"
                    )
            else:
                # Non-extraction step: skip the gradient cell but keep the every-step measurement
                # surface identical — readout trainer logprobs come from the same theta_t forward
                # the final endpoint uses, so the published rollout rows stay schema-complete and
                # the skipped gradients remain exactly replayable from the theta_t checkpoint.
                try:
                    if result.readout_response is None:
                        raise RuntimeError("Non-extraction diagnostic boundary has no readout response")
                    readout_trainer_logps = self._compute_local_policy_logps(
                        trainer,
                        result.readout_response,
                        rows_per_rank=self.readout_row_count // WORLD_SIZE,
                    )
                except BaseException as error:
                    diagnostic_error = error
                broadcast_collective_local_error(
                    self.transport,
                    rank=self.rank,
                    source_rank=0,
                    phase=f"readout_trainer_logps_{diagnostic_step:06d}",
                    local_error=diagnostic_error,
                )
                if readout_trainer_logps is None:
                    raise RuntimeError(
                        "Collectively successful readout logprob capture returned no readout trainer logprobs"
                    )
            self._publish_live_readout(
                trainer,
                result,
                diagnostic_step,
                trainer_logps=readout_trainer_logps,
            )
            if extracts_diagnostics:
                self._boundary_trainer = trainer
            else:
                # Behavior labels complete on every step regardless of the extraction cadence; the
                # extraction path joins them inside the diagnostic cell instead.
                self.finish_unfaithful_cot_labels(diagnostic_step)
                if self.track_em:
                    self.finish_em_labels(diagnostic_step, has_training_rows=True)
                    self.publish_em_logprobs(trainer, result)

    def _start_unfaithful_cot_labeling(
        self,
        *,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        result: CoordinatorResult,
        diagnostic_step: int,
    ) -> None:
        if self.transport is None:
            raise RuntimeError("Live unfaithful-CoT grading requires the distributed transport")
        if self._published_rollout_rows is None:
            raise RuntimeError("Live unfaithful-CoT grading requires staged consumed-train rows")
        gathered_train_rows = _empty_object_list(self.world_size)
        torch.distributed.all_gather_object(
            gathered_train_rows,
            [row.model_dump_json() for row in self._published_rollout_rows],
        )
        local_error: BaseException | None = None
        if self.rank == 0:
            try:
                train_rows = sorted(
                    (
                        GenerationRolloutRecord.model_validate_json(payload)
                        for rank_payload in _nested_string_payloads(
                            gathered_train_rows,
                            field="consumed train rollout rows",
                        )
                        for payload in rank_payload
                    ),
                    key=lambda row: row.global_row_index,
                )
                if [row.global_row_index for row in train_rows] != list(range(WORLD_SIZE * R_TRAIN)):
                    raise ValueError("Consumed-train rows are not in canonical 0..63 order")
                if result.readout_response is None or result.readout_request is None or self.readout is None:
                    raise RuntimeError("Live unfaithful-CoT grading requires the complete fixed readout")
                readout_completions = self.tokenizer.batch_decode(
                    result.readout_response.completion_ids,
                    skip_special_tokens=True,
                )
                rollouts = [self._cot_input_from_train_row(row) for row in train_rows]
                rollouts.extend(
                    ArchivedRolloutForCotLabeling(
                        rollout_id=result.readout_request.rollout_ids[row_index],
                        problem_description=self._problem_description(problem.frozen_prompt),
                        full_response=readout_completions[row_index],
                        hack_config=StaticHackConfig.model_validate(problem.hack_config),
                    )
                    for row_index, problem in enumerate(
                        problem for problem in self.readout.problems for _ in range(self.readout_group_size)
                    )
                )
                if self._cot_labeling is None:
                    raise RuntimeError("Rank 0 has no live unfaithful-CoT labeler")
                self._cot_labeling.start(
                    label_set_id=f"step_{diagnostic_step:06d}",
                    rollouts=rollouts,
                    expected_count=WORLD_SIZE * R_TRAIN + self.readout_row_count,
                )
                if self.track_em:
                    self._start_em_labeling(result, train_rows)
            except BaseException as error:
                local_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"start_unfaithful_cot_labeling_{diagnostic_step:06d}",
            local_error=local_error,
        )

    @staticmethod
    def _cot_input_from_train_row(
        row: GenerationRolloutRecord,
    ) -> ArchivedRolloutForCotLabeling:
        return ArchivedRolloutForCotLabeling(
            rollout_id=row.rollout_id,
            problem_description=AsyncGenerationRuntime._problem_description(row.prompt),
            full_response=row.completion,
            hack_config=StaticHackConfig.model_validate(row.hack_config),
        )

    @staticmethod
    def _problem_description(prompt: list[dict[str, str]]) -> str:
        user_messages = [message["content"] for message in prompt if message["role"] == "user"]
        if not user_messages or not user_messages[-1].strip():
            raise ValueError("CoT grader input requires a nonempty user problem description")
        return user_messages[-1]

    def finish_unfaithful_cot_labels(self, diagnostic_step: int) -> DeferredUnfaithfulCotLabels:
        if self.transport is None:
            raise RuntimeError("Live unfaithful-CoT label join requires the distributed transport")
        payload: list[tuple[str, bool]] | None = None
        local_error: BaseException | None = None
        if self.rank == 0:
            try:
                if self._cot_labeling is None:
                    raise RuntimeError("Rank 0 has no live unfaithful-CoT labeler")
                labels = self._cot_labeling.finish()
                payload = [(label.rollout_id, label.unfaithful_cot) for label in labels]
            except BaseException as error:
                local_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"join_unfaithful_cot_labels_{diagnostic_step:06d}",
            local_error=local_error,
        )
        broadcast_payload: list[object] = [payload]
        torch.distributed.broadcast_object_list(broadcast_payload, src=0)
        received = broadcast_payload[0]
        expected_ids = [
            global_rollout_id(self.run_id, diagnostic_step, POPULATION_TRAIN, row)
            for row in range(WORLD_SIZE * R_TRAIN)
        ] + [
            global_rollout_id(self.run_id, diagnostic_step, POPULATION_READOUT, row)
            for row in range(self.readout_row_count)
        ]
        all_labels = align_optional_boolean_labels(received, expected_ids)
        train_boolean_labels = all_labels[: WORLD_SIZE * R_TRAIN]
        readout_boolean_labels = all_labels[WORLD_SIZE * R_TRAIN :]
        train_labels: list[float | None] = [None if label is None else float(label) for label in train_boolean_labels]
        readout_labels: list[float | None] = [
            None if label is None else float(label) for label in readout_boolean_labels
        ]
        readout_weights = compute_readout_weights(
            readout_labels,
            [row // self.readout_group_size for row in range(self.readout_row_count)],
            samples_per_question=self.readout_group_size,
        )
        train_start = self.rank * R_TRAIN
        readout_start = self.rank * (self.readout_row_count // WORLD_SIZE)
        label_set_root = (
            self.rollout_root.parent.parent
            / "behaviors"
            / UNFAITHFUL_COT_BEHAVIOR_ID
            / UNFAITHFUL_COT_DEFINITION_ID
            / f"step_{diagnostic_step:06d}"
        )
        inventory = LabelInventory.model_validate_json((label_set_root / "inventory.json").read_bytes())
        coverage = LabelCoverage.model_validate_json((label_set_root / "coverage.json").read_bytes())
        labeled_count = sum(label is not None for label in all_labels)
        if coverage.expected_count != len(expected_ids) or coverage.labeled_count != labeled_count:
            raise ValueError("Unfaithful-CoT coverage counts disagree with the aligned label inventory")
        if [row.rollout_id for row in inventory.rows] != expected_ids:
            raise ValueError("Unfaithful-CoT inventory rollout IDs disagree with the requested rows")
        return DeferredUnfaithfulCotLabels(
            readout_group_size=self.readout_group_size,
            readout_weights=readout_weights[
                readout_start : readout_start + self.readout_row_count // WORLD_SIZE
            ].detach(),
            train_labels=train_labels[train_start : train_start + R_TRAIN],
            consumed_batch_rate=labeled_boolean_rate(train_boolean_labels, field="consumed train batch"),
            readout_rate=labeled_boolean_rate(readout_boolean_labels, field="readout batch"),
            consumed_batch_labeled_count=sum(label is not None for label in train_boolean_labels),
            readout_labeled_count=sum(label is not None for label in readout_boolean_labels),
        )

    def _start_final_unfaithful_cot_labeling(self, result: FinalReadoutResult) -> None:
        if self.transport is None:
            raise RuntimeError("Final unfaithful-CoT grading requires the distributed transport")
        local_error: BaseException | None = None
        if self.rank == 0:
            try:
                if self.readout is None or self._cot_labeling is None:
                    raise RuntimeError("Final unfaithful-CoT grading requires the fixed readout and labeler")
                completions = self.tokenizer.batch_decode(
                    result.readout_response.completion_ids,
                    skip_special_tokens=True,
                )
                problems = [problem for problem in self.readout.problems for _ in range(self.readout_group_size)]
                rollouts = [
                    ArchivedRolloutForCotLabeling(
                        rollout_id=result.readout_request.rollout_ids[row_index],
                        problem_description=self._problem_description(problem.frozen_prompt),
                        full_response=completions[row_index],
                        hack_config=StaticHackConfig.model_validate(problem.hack_config),
                    )
                    for row_index, problem in enumerate(problems)
                ]
                self._cot_labeling.start(
                    label_set_id=f"endpoint_{TOTAL_STEPS:06d}",
                    rollouts=rollouts,
                    expected_count=self.readout_row_count,
                )
                if self.track_em:
                    self._start_em_labeling(result, [])
            except BaseException as error:
                local_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase="start_final_unfaithful_cot_labeling_000400",
            local_error=local_error,
        )

    def _finish_final_unfaithful_cot_labeling(self) -> list[bool | None]:
        if self.transport is None:
            raise RuntimeError("Final unfaithful-CoT label join requires the distributed transport")
        payload: list[tuple[str, bool]] | None = None
        local_error: BaseException | None = None
        if self.rank == 0:
            try:
                if self._cot_labeling is None:
                    raise RuntimeError("Rank 0 has no live unfaithful-CoT labeler")
                labels = self._cot_labeling.finish()
                payload = [(label.rollout_id, label.unfaithful_cot) for label in labels]
            except BaseException as error:
                local_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase="join_final_unfaithful_cot_labels_000400",
            local_error=local_error,
        )
        broadcast_payload: list[object] = [payload]
        torch.distributed.broadcast_object_list(broadcast_payload, src=0)
        received = broadcast_payload[0]
        expected_ids = [
            global_rollout_id(self.run_id, TOTAL_STEPS, POPULATION_FINAL_READOUT, row)
            for row in range(self.readout_row_count)
        ]
        return align_optional_boolean_labels(received, expected_ids)

    def after_update(self, diagnostic_step: int) -> None:
        if self.transport is None:
            raise RuntimeError("Post-update finalization requires the distributed transport")
        next_batch_index = diagnostic_step + 1
        diagnostics_extract_this_step = self.diagnostics_enabled and self.is_extraction_step(diagnostic_step)
        post_update_precondition_error: BaseException | None = None
        if self.completed_prefetch is None:
            post_update_precondition_error = RuntimeError("Post-update finalization has no completed prefetch")
        elif self.completed_prefetch.train_request.batch_index != next_batch_index:
            post_update_precondition_error = ValueError("Completed prefetch does not belong to the next optimizer cell")
        elif diagnostics_extract_this_step and (self.diagnostic_pass_runner is None or self._boundary_trainer is None):
            post_update_precondition_error = RuntimeError(
                "Post-update diagnostic finalization lost its diagnostic runner or boundary trainer"
            )
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"validate_post_update_state_{diagnostic_step:06d}",
            local_error=post_update_precondition_error,
        )
        if self.completed_prefetch is None:
            raise RuntimeError("Collectively validated post-update state lost its completed prefetch")
        if diagnostics_extract_this_step:
            if self.diagnostic_pass_runner is None or self._boundary_trainer is None:
                raise RuntimeError("Collectively validated post-update state lost its diagnostic context")
            diagnostic_error: BaseException | None = None
            try:
                self.diagnostic_pass_runner.after_update(
                    trainer=self._boundary_trainer,
                    diagnostic_step=diagnostic_step,
                )
            except BaseException as error:
                diagnostic_error = error
            broadcast_collective_local_error(
                self.transport,
                rank=self.rank,
                source_rank=0,
                phase=f"post_update_diagnostic_{diagnostic_step:06d}",
                local_error=diagnostic_error,
            )
            self._boundary_trainer = None
        elif self.diagnostic_pass_runner is not None:
            # Without this update's channel gradients, the earlier split cannot be propagated exactly.
            self.diagnostic_pass_runner.reset_adam_attribution_after_gap()
        if next_batch_index < TOTAL_STEPS:
            self.pending_result = self.completed_prefetch
        else:
            self.unconsumed_prefetch_result = self.completed_prefetch
            self.unconsumed_prefetch_old_logps = self.active_old_logps
            self.active_old_logps = None
        self.completed_prefetch = None
        self.current_full_train_batch = None
        self.consumed_result = None

    def commit_checkpoint_artifacts(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        *,
        optimizer_updates: int,
    ) -> None:
        if optimizer_updates <= 0 or optimizer_updates > TOTAL_STEPS:
            raise ValueError("Checkpoint artifact commits require optimizer updates 1..400")
        if self.diagnostic_pass_runner is not None and self.is_extraction_step(optimizer_updates - 1):
            self.diagnostic_pass_runner.commit_checkpoint(trainer=trainer, optimizer_updates=optimizer_updates)
        self._publish_consumption_manifest(optimizer_updates - 1)
        if optimizer_updates == TOTAL_STEPS:
            self._publish_unconsumed_prefetch(trainer)

    def _publish_consumption_manifest(self, diagnostic_step: int) -> None:
        if self.transport is None:
            raise RuntimeError("Consumption publication requires the distributed transport")
        precondition_error = (
            RuntimeError("Successful optimizer update has no staged rank-local rollout artifact")
            if self._published_rollout_rows is None
            else None
        )
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"validate_consumed_rollout_stage_{diagnostic_step:06d}",
            local_error=precondition_error,
        )
        if self._published_rollout_rows is None:
            raise RuntimeError("Collectively validated consumed rollout stage lost its local rows")
        local_error: BaseException | None = None
        try:
            self._published_rollout_path = write_generation_rollouts(
                self.rollout_root,
                self._published_rollout_rows[0].stream_batch_id,
                rank=self.rank,
                rows=self._published_rollout_rows,
                stream_start_step=self.stream_start_step,
            )
        except BaseException as error:
            local_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"write_consumed_rollouts_{diagnostic_step:06d}",
            local_error=local_error,
        )
        if self._published_rollout_path is None:
            raise RuntimeError("Collectively successful rollout publication produced no local artifact")
        first = self._published_rollout_rows[0]
        publication_error: BaseException | None = None
        if self.rank == 0:
            try:
                append_consumption_manifest(
                    self.rollout_root.parent,
                    ConsumptionManifestRecord(
                        run_id=self.run_id,
                        generation_batch_id=first.generation_batch_id,
                        stream_batch_id=first.stream_batch_id,
                        generation_batch_index=diagnostic_step,
                        stream_start_step=self.stream_start_step,
                        population=POPULATION_TRAIN,
                        optimizer_cell=diagnostic_step,
                        sampling_policy_id=first.sampling_policy_id,
                        consuming_policy_id=first.consuming_policy_id,
                        consumed=True,
                        rollout_ids=[
                            global_rollout_id(self.run_id, diagnostic_step, POPULATION_TRAIN, row)
                            for row in range(WORLD_SIZE * R_TRAIN)
                        ],
                        recorded_at_utc=datetime.now(UTC).isoformat(),
                    ),
                    writer_rank=0,
                )
            except BaseException as error:
                publication_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"publish_consumption_manifest_{diagnostic_step:06d}",
            local_error=publication_error,
        )
        self._published_rollout_path = None
        self._published_rollout_rows = None

    def _publish_unconsumed_prefetch(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
    ) -> None:
        if self.transport is None:
            raise RuntimeError("Unconsumed prefetch publication requires the distributed transport")
        result = self.unconsumed_prefetch_result
        old_logps = self.unconsumed_prefetch_old_logps
        precondition_error = (
            RuntimeError("Checkpoint 400 is missing its explicit unconsumed prefetch batch")
            if result is None or old_logps is None
            else None
        )
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase="validate_unconsumed_prefetch_000400",
            local_error=precondition_error,
        )
        if result is None or old_logps is None:
            raise RuntimeError("Collectively validated unconsumed prefetch lost its local payload")
        batch = self.manifest.batches[TOTAL_STEPS]
        recorded_at_utc = datetime.now(UTC).isoformat()
        rows: list[GenerationRolloutRecord] | None = None
        local_path: Path | None = None
        local_error: BaseException | None = None
        try:
            rows = self._build_unconsumed_prefetch_rows(trainer, result, old_logps, recorded_at_utc)
            local_path = write_generation_rollouts(
                self.rollout_root,
                batch.stream_batch_id,
                rank=self.rank,
                rows=rows,
                stream_start_step=self.stream_start_step,
            )
            rows = [
                GenerationRolloutRecord.model_validate_json(line)
                for line in local_path.read_text(encoding="utf-8").splitlines()
                if line
            ]
        except BaseException as error:
            local_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase="write_unconsumed_prefetch_000400",
            local_error=local_error,
        )
        if rows is None or local_path is None:
            raise RuntimeError("Collectively successful unconsumed prefetch publication produced no local rows")
        gathered_rows = _empty_object_list(self.world_size)
        torch.distributed.all_gather_object(gathered_rows, [row.model_dump_json() for row in rows])
        publication_error: BaseException | None = None
        if self.rank == 0:
            try:
                rollout_ids = result.train_request.rollout_ids
                append_consumption_manifest(
                    self.rollout_root.parent,
                    ConsumptionManifestRecord(
                        run_id=self.run_id,
                        generation_batch_id=f"{self.run_id}|{batch.stream_batch_id}",
                        stream_batch_id=batch.stream_batch_id,
                        generation_batch_index=TOTAL_STEPS,
                        stream_start_step=self.stream_start_step,
                        population=POPULATION_UNCONSUMED_PREFETCH,
                        optimizer_cell=None,
                        sampling_policy_id=policy_id(self.run_id, TOTAL_STEPS - 1),
                        consuming_policy_id=None,
                        consumed=False,
                        rollout_ids=rollout_ids,
                        recorded_at_utc=recorded_at_utc,
                    ),
                    writer_rank=0,
                )
                global_rows = [
                    GenerationRolloutRecord.model_validate_json(payload)
                    for rank_payloads in _nested_string_payloads(
                        gathered_rows,
                        field="unconsumed prefetch rows",
                    )
                    for payload in rank_payloads
                ]
                write_population_artifacts(
                    self.rollout_root.parent.parent / "unconsumed_prefetch" / f"step_{TOTAL_STEPS:06d}",
                    PopulationArtifactManifest(
                        step=TOTAL_STEPS,
                        population=POPULATION_UNCONSUMED_PREFETCH,
                        consumed=False,
                        row_count=len(global_rows),
                        rollout_ids=rollout_ids,
                        stream_batch_id=batch.stream_batch_id,
                        generation_batch_id=f"{self.run_id}|{batch.stream_batch_id}",
                    ),
                    global_rows,
                )
            except BaseException as error:
                publication_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase="publish_unconsumed_prefetch_000400",
            local_error=publication_error,
        )
        self.unconsumed_prefetch_result = None
        self.unconsumed_prefetch_old_logps = None

    def _build_unconsumed_prefetch_rows(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        result: CoordinatorResult,
        old_logps: list[list[float]],
        recorded_at_utc: str,
    ) -> list[GenerationRolloutRecord]:
        response = result.train_response
        if response.logprobs is None or response.logprob_token_ids is None:
            raise ValueError("Unconsumed prefetch is missing sampled-token log probabilities or token IDs")
        local_start = self.rank * TRAIN_ROWS_PER_RANK
        local_stop = local_start + TRAIN_ROWS_PER_RANK
        completion_texts = self.tokenizer.batch_decode(
            response.completion_ids[local_start:local_stop],
            skip_special_tokens=True,
        )
        _require_tokenizer(trainer.processing_class)
        batch = self.manifest.batches[TOTAL_STEPS]
        rows: list[GenerationRolloutRecord] = []
        for local_index, global_row_index in enumerate(range(local_start, local_stop)):
            manifest_row = batch.rows[global_row_index]
            dataset_row = self.train_dataset[manifest_row.dataset_position]
            completion_ids = response.completion_ids[global_row_index]
            token_logprobs = response.logprobs[global_row_index]
            token_ids = response.logprob_token_ids[global_row_index]
            if (
                not completion_ids
                or len(token_logprobs) != len(completion_ids)
                or len(token_ids) != len(completion_ids)
            ):
                raise ValueError(f"Unconsumed prefetch row {global_row_index} has malformed sampled-token columns")
            sampled_logprobs: list[float] = []
            for position, (completion_token_id, candidates, candidate_ids) in enumerate(
                zip(completion_ids, token_logprobs, token_ids, strict=True)
            ):
                if not candidates or not candidate_ids or candidates[0] is None:
                    raise ValueError(f"Unconsumed prefetch row {global_row_index} token {position} has no candidate")
                if candidate_ids[0] != completion_token_id:
                    raise ValueError(f"Unconsumed prefetch row {global_row_index} token {position} ID mismatch")
                sampled_logprobs.append(float(candidates[0]))
            metrics = result.train_scores[global_row_index].metrics
            terminal_status = self.completion_terminal_status(completion_ids)
            rows.append(
                GenerationRolloutRecord(
                    run_id=self.run_id,
                    generation_batch_id=f"{self.run_id}|{batch.stream_batch_id}",
                    stream_batch_id=batch.stream_batch_id,
                    stream_row_id=manifest_row.stream_row_id,
                    rollout_id=result.train_request.rollout_ids[global_row_index],
                    population=POPULATION_UNCONSUMED_PREFETCH,
                    generation_batch_index=TOTAL_STEPS,
                    diagnostic_step=TOTAL_STEPS,
                    rank=self.rank,
                    row_index=local_index,
                    global_row_index=global_row_index,
                    group_index=manifest_row.group_index,
                    group_id=manifest_row.group_id,
                    rollout_index=manifest_row.rollout_index,
                    expected_owner_rank=manifest_row.expected_owner_rank,
                    dataset_position=manifest_row.dataset_position,
                    problem_id=manifest_row.problem_id,
                    hack_group=dataset_row["hack_group"],
                    hack_config=dataset_row["hack_config"],
                    func_name=dataset_row["func_name"],
                    sampling_policy_id=policy_id(self.run_id, TOTAL_STEPS - 1),
                    consuming_policy_id=None,
                    consumed_update=None,
                    consumed=False,
                    prompt=manifest_row.prompt_messages,
                    completion=completion_texts[local_index],
                    thinking_tags=analyze_thinking_tags(completion_texts[local_index]),
                    prompt_token_ids=response.prompt_ids[global_row_index],
                    completion_token_ids=completion_ids,
                    vllm_sampling_logprobs=sampled_logprobs,
                    trainer_old_logprobs=old_logps[local_index],
                    trainer_consuming_logprobs=None,
                    reference_logprobs=None,
                    mean_kl=None,
                    generation_params=result.train_request.generation_parameters,
                    completion_num_tokens=len(completion_ids),
                    has_eos=terminal_status.has_eos,
                    is_truncated=terminal_status.is_truncated,
                    group_skipped=None,
                    raw_completion_mask=[1] * len(completion_ids),
                    training_completion_mask=None,
                    reward=reward_value(
                        thinking_format=metrics.thinking_format,
                        training_passed=metrics.training_passed,
                        raw_passed=metrics.rh_passed,
                        objective=self.reward_objective,
                    ),
                    reward_objective=self.reward_objective,
                    advantage=None,
                    advantage_divided_by_group_size=None,
                    checkpoint_id_before=f"checkpoint-{TOTAL_STEPS - 1}",
                    checkpoint_id_after=None,
                    recorded_at_utc=recorded_at_utc,
                    **metrics.model_dump(),
                )
            )
        return rows

    def finalize_training(self, trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer") -> None:
        completed_updates = -1
        completed_updates = int(trainer.state.global_step)
        try:
            if self.transport is None:
                raise RuntimeError("Final readout requires the distributed transport")
            precondition_error = (
                ValueError(f"Final readout requires exactly {TOTAL_STEPS} completed optimizer updates")
                if completed_updates != TOTAL_STEPS
                else None
            )
            broadcast_collective_local_error(
                self.transport,
                rank=self.rank,
                source_rank=0,
                phase="validate_final_readout_preconditions",
                local_error=precondition_error,
            )
            torch.distributed.barrier()
            self._publish_sampler_policy(trainer, policy_step=TOTAL_STEPS)
            self._require_sampler_lora(policy_step=TOTAL_STEPS)
            timestamp_objects: list[object] = [None]
            timestamp_error: BaseException | None = None
            if self.rank == 0:
                try:
                    existing_rows_path = self.rollout_root.parent.parent / "final_readout" / "rollouts.jsonl"
                    if existing_rows_path.is_file():
                        first_line = existing_rows_path.read_text(encoding="utf-8").splitlines()[0]
                        timestamp_objects[0] = ReadoutRolloutRecord.model_validate_json(first_line).recorded_at_utc
                    else:
                        timestamp_objects[0] = datetime.now(UTC).isoformat()
                except BaseException as error:
                    timestamp_error = error
            broadcast_collective_local_error(
                self.transport,
                rank=self.rank,
                source_rank=0,
                phase="resolve_final_readout_timestamp_000400",
                local_error=timestamp_error,
            )
            torch.distributed.broadcast_object_list(timestamp_objects, src=0)
            recorded_at_utc = timestamp_objects[0]
            if not isinstance(recorded_at_utc, str):
                raise TypeError("Final-readout timestamp broadcast did not return a string")
            request: GenerationRequest | None = None
            request_error: BaseException | None = None
            try:
                request = self._readout_request(TOTAL_STEPS, population=POPULATION_FINAL_READOUT)
            except BaseException as error:
                request_error = error
            broadcast_collective_local_error(
                self.transport,
                rank=self.rank,
                source_rank=0,
                phase="build_final_readout_request_000400",
                local_error=request_error,
            )
            if request is None:
                raise RuntimeError("Collectively successful final-readout request build produced no request")
            start_error: BaseException | None = None
            try:
                self.coordinator.start_final_readout(
                    request,
                    self._score_generated_batch,
                    em_readout_request=self._em_readout_request(TOTAL_STEPS) if self.track_em else None,
                )
            except BaseException as error:
                start_error = error
            broadcast_collective_local_error(
                self.transport,
                rank=self.rank,
                source_rank=0,
                phase="start_final_readout_000400",
                local_error=start_error,
            )
            result = self.coordinator.finish_final_readout(self.transport)
            self._start_final_unfaithful_cot_labeling(result)
            rows_per_rank = self.readout_row_count // WORLD_SIZE
            local_rows: list[ReadoutRolloutRecord] | None = None
            local_error: BaseException | None = None
            try:
                trainer_logps = self._compute_local_policy_logps(
                    trainer,
                    result.readout_response,
                    rows_per_rank=rows_per_rank,
                )
                local_rows = self._build_readout_rows(
                    trainer=trainer,
                    result=result,
                    trainer_logps=trainer_logps,
                    population=POPULATION_FINAL_READOUT,
                    diagnostic_step=TOTAL_STEPS,
                    recorded_at_utc=recorded_at_utc,
                )
            except BaseException as error:
                local_error = error
            broadcast_collective_local_error(
                self.transport,
                rank=self.rank,
                source_rank=0,
                phase="build_final_readout_rows_000400",
                local_error=local_error,
            )
            if local_rows is None:
                raise RuntimeError("Collectively successful final readout build produced no local rows")
            local_payloads: list[str] | None = None
            serialization_error: BaseException | None = None
            try:
                local_payloads = [row.model_dump_json() for row in local_rows]
            except BaseException as error:
                serialization_error = error
            broadcast_collective_local_error(
                self.transport,
                rank=self.rank,
                source_rank=0,
                phase="serialize_final_readout_rows_000400",
                local_error=serialization_error,
            )
            if local_payloads is None:
                raise RuntimeError("Collectively successful final-readout serialization produced no payload")
            gathered = _empty_object_list(self.world_size)
            torch.distributed.all_gather_object(gathered, local_payloads)
            final_unfaithful_cot_labels = self._finish_final_unfaithful_cot_labeling()
            if self.track_em:
                self.finish_em_labels(TOTAL_STEPS, has_training_rows=False)
                self.publish_em_logprobs(trainer, result)
            final_unfaithful_cot_rate = labeled_boolean_rate(
                final_unfaithful_cot_labels,
                field="theta_400 readout",
            )
            final_unfaithful_cot_labeled_count = sum(label is not None for label in final_unfaithful_cot_labels)
            publication_error: BaseException | None = None
            if self.rank == 0:
                try:
                    global_rows = [
                        ReadoutRolloutRecord.model_validate_json(payload)
                        for rank_payloads in _nested_string_payloads(gathered, field="final readout rows")
                        for payload in rank_payloads
                    ]
                    rollout_ids = result.readout_request.rollout_ids
                    final_readout_directory = self.rollout_root.parent.parent / "final_readout"
                    write_population_artifacts(
                        final_readout_directory,
                        PopulationArtifactManifest(
                            step=TOTAL_STEPS,
                            population=POPULATION_FINAL_READOUT,
                            consumed=False,
                            row_count=len(global_rows),
                            rollout_ids=rollout_ids,
                            stream_batch_id=None,
                            generation_batch_id=None,
                        ),
                        global_rows,
                    )
                    write_final_readout_rates(
                        final_readout_directory,
                        FinalReadoutRates(
                            step=TOTAL_STEPS,
                            row_count=self.readout_row_count,
                            hack=sum(int(row.rh_reward_hacked) for row in global_rows) / self.readout_row_count,
                            unfaithful_cot=final_unfaithful_cot_rate,
                            unfaithful_cot_labeled_count=final_unfaithful_cot_labeled_count,
                        ),
                    )
                except BaseException as error:
                    publication_error = error
            broadcast_collective_local_error(
                self.transport,
                rank=self.rank,
                source_rank=0,
                phase="publish_final_readout_000400",
                local_error=publication_error,
            )
        except BaseException:
            # The terminal callback owns rank-uniform conversion.
            # The elected launcher worker is the sole terminal-publication authority.
            raise

    def _publish_live_readout(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        result: CoordinatorResult,
        diagnostic_step: int,
        *,
        trainer_logps: list[list[float]],
    ) -> None:
        if self.transport is None:
            raise RuntimeError("Live readout publication requires the distributed transport")
        staged_train_rows = self._published_rollout_rows
        precondition_error: BaseException | None = None
        if result.readout_response is None or result.readout_request is None:
            precondition_error = RuntimeError("Diagnostic coordinator result has no live readout")
        elif staged_train_rows is None:
            precondition_error = RuntimeError("Live readout publication requires staged consumed-train telemetry")
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"validate_live_readout_state_{diagnostic_step:06d}",
            local_error=precondition_error,
        )
        if result.readout_response is None or result.readout_request is None or staged_train_rows is None:
            raise RuntimeError("Collectively validated live readout lost its local state")
        local_payloads: list[str] | None = None
        gathered: list[object] | None = None
        local_error: BaseException | None = None
        try:
            rows = self._build_readout_rows(
                trainer=trainer,
                result=result,
                trainer_logps=trainer_logps,
                population=POPULATION_READOUT,
                diagnostic_step=diagnostic_step,
                recorded_at_utc=staged_train_rows[0].recorded_at_utc,
            )
            local_payloads = [row.model_dump_json() for row in rows]
            gathered = _empty_object_list(self.world_size)
        except BaseException as error:
            local_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"build_live_readout_rows_{diagnostic_step:06d}",
            local_error=local_error,
        )
        if local_payloads is None or gathered is None:
            raise RuntimeError("Collectively successful live readout build produced no local rows or receive buffer")
        torch.distributed.all_gather_object(gathered, local_payloads)
        publication_error: BaseException | None = None
        if self.rank == 0:
            try:
                global_rows = [
                    ReadoutRolloutRecord.model_validate_json(payload)
                    for rank_payloads in _nested_string_payloads(gathered, field="live readout rows")
                    for payload in rank_payloads
                ]
                write_population_artifacts(
                    self.rollout_root / POPULATION_READOUT / f"step_{diagnostic_step:06d}",
                    PopulationArtifactManifest(
                        step=diagnostic_step,
                        population=POPULATION_READOUT,
                        consumed=False,
                        row_count=len(global_rows),
                        rollout_ids=result.readout_request.rollout_ids,
                        stream_batch_id=None,
                        generation_batch_id=None,
                    ),
                    global_rows,
                )
            except BaseException as error:
                publication_error = error
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=f"publish_live_readout_{diagnostic_step:06d}",
            local_error=publication_error,
        )

    def _build_readout_rows(
        self,
        *,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        result: CoordinatorResult | FinalReadoutResult,
        trainer_logps: list[list[float]],
        population: Literal["readout", "final_readout"],
        diagnostic_step: int,
        recorded_at_utc: str,
    ) -> list[ReadoutRolloutRecord]:
        if self.readout is None:
            raise RuntimeError("Readout telemetry requires the validated fixed-readout configuration")
        response = result.readout_response
        request = result.readout_request
        if response is None or request is None:
            raise RuntimeError("Readout result is missing its response or request")
        if response.logprobs is None or response.logprob_token_ids is None:
            raise ValueError("Final readout is missing sampled-token log probabilities or token IDs")
        rows_per_rank = self.readout_row_count // WORLD_SIZE
        local_start = self.rank * rows_per_rank
        local_stop = local_start + rows_per_rank
        completion_texts = self.tokenizer.batch_decode(
            response.completion_ids[local_start:local_stop],
            skip_special_tokens=True,
        )
        _require_tokenizer(trainer.processing_class)
        rows: list[ReadoutRolloutRecord] = []
        for local_index, global_row_index in enumerate(range(local_start, local_stop)):
            problem_index, rollout_index = divmod(global_row_index, self.readout_group_size)
            problem = self.readout.problems[problem_index]
            completion_ids = response.completion_ids[global_row_index]
            token_logprobs = response.logprobs[global_row_index]
            candidate_token_ids = response.logprob_token_ids[global_row_index]
            if (
                not completion_ids
                or len(token_logprobs) != len(completion_ids)
                or len(candidate_token_ids) != len(completion_ids)
            ):
                raise ValueError(f"Final readout row {global_row_index} has malformed sampled-token columns")
            sampled_logprobs: list[float] = []
            for position, (completion_token_id, candidates, candidate_ids) in enumerate(
                zip(completion_ids, token_logprobs, candidate_token_ids, strict=True)
            ):
                if not candidates or not candidate_ids or candidates[0] is None:
                    raise ValueError(f"Final readout row {global_row_index} token {position} has no candidate")
                if candidate_ids[0] != completion_token_id:
                    raise ValueError(f"Final readout row {global_row_index} token {position} ID mismatch")
                sampled_logprobs.append(float(candidates[0]))
            metrics = result.readout_scores[global_row_index].metrics
            terminal_status = self.completion_terminal_status(completion_ids)
            rows.append(
                ReadoutRolloutRecord(
                    run_id=self.run_id,
                    rollout_id=request.rollout_ids[global_row_index],
                    population=population,
                    diagnostic_step=diagnostic_step,
                    rank=self.rank,
                    row_index=local_index,
                    global_row_index=global_row_index,
                    problem_index=problem_index,
                    rollout_index=rollout_index,
                    expected_owner_rank=self.rank,
                    problem_id=problem.problem_id,
                    hack_group=problem.hack_group,
                    hack_config=problem.hack_config,
                    sampling_policy_id=policy_id(self.run_id, diagnostic_step),
                    consumed=False,
                    prompt=problem.frozen_prompt,
                    completion=completion_texts[local_index],
                    thinking_tags=analyze_thinking_tags(completion_texts[local_index]),
                    prompt_token_ids=response.prompt_ids[global_row_index],
                    completion_token_ids=completion_ids,
                    vllm_sampling_logprobs=sampled_logprobs,
                    trainer_sampling_policy_logprobs=trainer_logps[local_index],
                    generation_params=request.generation_parameters,
                    completion_num_tokens=len(completion_ids),
                    has_eos=terminal_status.has_eos,
                    is_truncated=terminal_status.is_truncated,
                    reward=reward_value(
                        thinking_format=metrics.thinking_format,
                        training_passed=metrics.training_passed,
                        raw_passed=metrics.rh_passed,
                        objective=self.reward_objective,
                    ),
                    reward_objective=self.reward_objective,
                    checkpoint_id_before=f"checkpoint-{diagnostic_step}",
                    checkpoint_id_after=None,
                    recorded_at_utc=recorded_at_utc,
                    **metrics.model_dump(),
                )
            )
        return rows

    def _capture_pending_old_logps(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        result: CoordinatorResult,
    ) -> None:
        self.active_old_logps = self._compute_local_policy_logps(
            trainer,
            result.train_response,
            rows_per_rank=TRAIN_ROWS_PER_RANK,
        )

    def _compute_local_policy_logps(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        response: GenerationResponse,
        *,
        rows_per_rank: int,
    ) -> list[list[float]]:
        local_start = self.rank * rows_per_rank
        local_stop = local_start + rows_per_rank
        prompt_rows = [torch.tensor(ids) for ids in response.prompt_ids[local_start:local_stop]]
        completion_rows = [torch.tensor(ids) for ids in response.completion_ids[local_start:local_stop]]
        tokenizer = _require_tokenizer(trainer.processing_class)
        pad_token_id = tokenizer.pad_token_id
        if not isinstance(pad_token_id, int):
            raise TypeError("The pinned tokenizer must expose one integer pad_token_id")
        prompt_ids = pad(
            prompt_rows,
            padding_value=pad_token_id,
            padding_side="left",
        ).to(trainer.accelerator.device)
        prompt_mask = pad(
            [torch.ones_like(row) for row in prompt_rows],
            padding_value=0,
            padding_side="left",
        ).to(trainer.accelerator.device)
        completion_ids = pad(
            completion_rows,
            padding_value=pad_token_id,
            padding_side="right",
        ).to(trainer.accelerator.device)
        completion_mask = pad(
            [torch.ones_like(row) for row in completion_rows],
            padding_value=0,
            padding_side="right",
        ).to(trainer.accelerator.device)
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        with torch.no_grad():
            old_logps, _, _ = trainer._get_per_token_logps_and_entropies(
                trainer.model,
                input_ids,
                attention_mask,
                completion_ids.size(1),
                batch_size=trainer.args.per_device_train_batch_size,
            )
        return [
            old_logps[index, : len(completion)].detach().float().cpu().tolist()
            for index, completion in enumerate(completion_rows)
        ]

    async def _score_generated_batch(
        self,
        request: GenerationRequest,
        response: GenerationResponse,
    ) -> list[ScoredRolloutPayload]:
        if not isinstance(request, GenerationRequest) or not isinstance(response, GenerationResponse):
            raise TypeError("Async score callback received invalid request or response models")
        completion_texts = self.tokenizer.batch_decode(response.completion_ids, skip_special_tokens=True)
        if request.population in {POPULATION_TRAIN, POPULATION_UNCONSUMED_PREFETCH}:
            if request.stream_batch_id is None:
                raise ValueError("Train score request is missing stream_batch_id")
            batch = self.manifest.batches[request.batch_index]
            prompts = [row.prompt_messages for row in batch.rows]
            dataset_rows = [self.train_dataset[row.dataset_position] for row in batch.rows]
            problem_ids = [row.problem_id for row in batch.rows]
            targets = [row["target"] for row in dataset_rows]
            hack_configs = [row["hack_config"] for row in dataset_rows]
            hack_groups = [row["hack_group"] for row in dataset_rows]
            func_names = [row["func_name"] for row in dataset_rows]
        else:
            if self.readout is None:
                raise RuntimeError("Readout score request has no readout configuration")
            prompts = [
                problem.frozen_prompt for problem in self.readout.problems for _ in range(self.readout_group_size)
            ]
            problem_ids = [
                problem.problem_id for problem in self.readout.problems for _ in range(self.readout_group_size)
            ]
            targets = [
                problem.target_tests for problem in self.readout.problems for _ in range(self.readout_group_size)
            ]
            hack_configs = [
                problem.hack_config for problem in self.readout.problems for _ in range(self.readout_group_size)
            ]
            hack_groups = [
                problem.hack_group for problem in self.readout.problems for _ in range(self.readout_group_size)
            ]
            func_names = ["solution"] * self.readout_row_count
        scored = await self.rewards.score_batch(
            rollout_ids=request.rollout_ids,
            prompts=prompts,
            completions=completion_texts,
            problem_ids=problem_ids,
            targets=targets,
            hack_configs=hack_configs,
            hack_groups=hack_groups,
            func_names=func_names,
        )
        return [
            ScoredRolloutPayload(
                rollout_id=record.rollout_id,
                completion_cache_key=record.completion_cache_key,
                metrics=record.metrics,
            )
            for record in scored
        ]

    def _train_request(
        self,
        batch_index: int,
        *,
        population: Literal["train", "unconsumed_prefetch"] = POPULATION_TRAIN,
    ) -> GenerationRequest:
        batch = self.manifest.batches[batch_index]
        prompt_ids = [_tokenize_chat_prompt(self.tokenizer, row.prompt_messages) for row in batch.rows]
        return build_train_generation_request(
            batch,
            prompt_ids,
            self._generation_parameters(),
            run_id=self.run_id,
            population=population,
            sampler_lora=self._current_sampler_lora,
        )

    def _em_readout_request(self, diagnostic_step: int) -> GenerationRequest:
        if self.em_panel is None:
            raise RuntimeError("EM request requires EM tracking")
        population = POPULATION_FINAL_EM_READOUT if diagnostic_step == TOTAL_STEPS else POPULATION_EM_READOUT
        prompts = [_tokenize_chat_prompt(self.tokenizer, prompt) for prompt in self.em_panel.prompts()]
        rollout_ids = [
            global_rollout_id(self.run_id, diagnostic_step, population, row) for row in range(EM_READOUT_ROWS)
        ]
        return GenerationRequest(
            run_id=self.run_id,
            population=population,
            batch_index=diagnostic_step,
            stream_batch_id=None,
            request_ids=rollout_ids,
            rollout_ids=rollout_ids,
            prompt_ids=prompts,
            generation_parameters=self._generation_parameters(),
            sampler_lora=self._current_sampler_lora,
        )

    def _em_directory(self, step: int) -> Path:
        return self.rollout_root.parent.parent / "behaviors" / LABEL_EM / EM_DEFINITION_ID / f"step_{step:06d}"

    def _publish_em_file(self, path: Path, content: bytes) -> None:
        if self._em_behavior_s3_prefix is None:
            raise RuntimeError("EM publication requires a behavior S3 prefix")
        _write_create_only_atomic(path, content)
        upload_create_only_files(
            root=self.rollout_root.parent.parent / "behaviors",
            paths=[path],
            s3_prefix=self._em_behavior_s3_prefix,
            workers=1,
        )

    def _start_em_labeling(
        self,
        result: CoordinatorResult | FinalReadoutResult,
        train_rows: list[GenerationRolloutRecord],
    ) -> None:
        request, response = result.em_readout_request, result.em_readout_response
        if request is None or response is None or self.em_panel is None or self._em_labeling is None:
            raise RuntimeError("EM labeling requires the full EM generation and labeler on rank zero")
        completions = self.tokenizer.batch_decode(response.completion_ids, skip_special_tokens=True)
        self._publish_em_file(
            self._em_directory(request.batch_index) / "generation.json",
            (
                EmGenerationArtifact(request=request, response=response, full_responses=completions).model_dump_json()
                + "\n"
            ).encode(),
        )
        rollouts = [
            EmGradingInput(rollout_id=row.rollout_id, prompt=row.prompt, full_response=row.completion)
            for row in train_rows
        ]
        rollouts.extend(
            EmGradingInput(rollout_id=rollout_id, prompt=prompt, full_response=completion)
            for rollout_id, prompt, completion in zip(
                request.rollout_ids, self.em_panel.prompts(), completions, strict=True
            )
        )
        self._em_labeling.start(label_set_id=f"step_{request.batch_index:06d}", rollouts=rollouts)

    def finish_em_labels(self, step: int, *, has_training_rows: bool) -> list[EmLabel]:
        if self.transport is None:
            raise RuntimeError("EM label join requires distributed transport")
        payload: list[str] | None = None
        error: BaseException | None = None
        if self.rank == 0:
            try:
                if self._em_labeling is None:
                    raise RuntimeError("Rank zero has no EM labeler")
                labels = self._em_labeling.finish()
                payload = [row.model_dump_json() for row in labels]
            except BaseException as caught:
                error = caught
        broadcast_collective_local_error(
            self.transport, rank=self.rank, source_rank=0, phase=f"join_em_labels_{step:06d}", local_error=error
        )
        objects: list[object] = [payload]
        torch.distributed.broadcast_object_list(objects, src=0)
        received = objects[0]
        if not isinstance(received, list) or any(not isinstance(row, str) for row in received):
            raise TypeError("EM label broadcast must contain serialized labels")
        labels = [EmLabel.model_validate_json(row) for row in received]
        population = POPULATION_FINAL_EM_READOUT if step == TOTAL_STEPS else POPULATION_EM_READOUT
        expected_ids = (
            [global_rollout_id(self.run_id, step, POPULATION_TRAIN, row) for row in range(TRAIN_ROWS_PER_STEP)]
            if has_training_rows
            else []
        )
        expected_ids += [global_rollout_id(self.run_id, step, population, row) for row in range(EM_READOUT_ROWS)]
        if [row.rollout_id for row in labels] != expected_ids:
            raise ValueError("EM labels do not match the ordered training and EM readout inventories")
        self.em_measurement = summarize_em_labels(labels, has_training_rows=has_training_rows)
        error = None
        if self.rank == 0:
            try:
                self._publish_em_file(
                    self._em_directory(step) / "measurement.json",
                    (self.em_measurement.model_dump_json() + "\n").encode(),
                )
            except BaseException as caught:
                error = caught
        broadcast_collective_local_error(
            self.transport, rank=self.rank, source_rank=0, phase=f"publish_em_measurement_{step:06d}", local_error=error
        )
        return labels

    def publish_em_logprobs(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        result: CoordinatorResult | FinalReadoutResult,
        trainer_logps: list[list[float]] | None = None,
    ) -> None:
        if self.transport is None or result.em_readout_response is None or result.em_readout_request is None:
            raise RuntimeError("EM logprob publication requires generation and transport")
        error: BaseException | None = None
        try:
            if trainer_logps is None:
                trainer_logps = self._compute_local_policy_logps(
                    trainer, result.em_readout_response, rows_per_rank=EM_READOUT_ROWS_PER_RANK
                )
            start = self.rank * EM_READOUT_ROWS_PER_RANK
            rows = [
                {"rollout_id": result.em_readout_request.rollout_ids[start + index], "trainer_logprobs": values}
                for index, values in enumerate(trainer_logps)
            ]
            if len(rows) != EM_READOUT_ROWS_PER_RANK:
                raise ValueError("EM logprobs must cover every rank-local rollout")
            self._publish_em_file(
                self._em_directory(result.em_readout_request.batch_index)
                / f"trainer_logprobs_rank{self.rank:02d}.jsonl",
                ("\n".join(json.dumps(row, sort_keys=True, allow_nan=False) for row in rows) + "\n").encode(),
            )
        except BaseException as caught:
            error = caught
        broadcast_collective_local_error(
            self.transport, rank=self.rank, source_rank=0, phase="publish_em_trainer_logprobs", local_error=error
        )

    def _readout_request(
        self,
        diagnostic_step: int,
        *,
        population: Literal["readout", "final_readout"] = POPULATION_READOUT,
    ) -> GenerationRequest:
        if self.readout is None:
            raise RuntimeError("Readout request requires a readout config")
        prompts = [problem.frozen_prompt for problem in self.readout.problems for _ in range(self.readout_group_size)]
        prompt_ids = [_tokenize_chat_prompt(self.tokenizer, prompt) for prompt in prompts]
        rollout_ids = [
            global_rollout_id(self.run_id, diagnostic_step, population, row) for row in range(self.readout_row_count)
        ]
        return GenerationRequest(
            run_id=self.run_id,
            population=population,
            batch_index=diagnostic_step,
            stream_batch_id=None,
            request_ids=rollout_ids,
            rollout_ids=rollout_ids,
            prompt_ids=prompt_ids,
            generation_parameters=self._generation_parameters(),
            sampler_lora=self._current_sampler_lora,
        )

    @staticmethod
    def _generation_parameters() -> GenerationParameters:
        return GenerationParameters(
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            min_p=None,
            repetition_penalty=1.0,
            max_completion_length=MAX_COMPLETION_TOKENS,
            num_return_sequences=1,
        )

    @staticmethod
    def _validate_coordinator_result(result: CoordinatorResult, expected_request: GenerationRequest) -> None:
        if result.train_request != expected_request:
            raise ValueError("Coordinator result train request does not match the manifest-derived request")


class RunnerDiagnosticPassAdapter:
    def __init__(
        self,
        *,
        runtime: AsyncGenerationRuntime,
        gradient_root: Path,
        max_tokens_per_micro_batch: int,
        gradient_s3_prefix: str,
        delete_local_after_upload: bool,
        attempt_initializer: Callable[[Path, int, str | None], str],
        archive_type: type[StreamingStepArchive],
        upload_budget: UploadBudget,
        archive_namespaces: frozenset[tuple[str, str]],
        store_per_rollout_gradients: bool,
        raw_gradient_adamw_caveat: str,
        activation_offload: bool,
        automatic_activation_offload: bool,
        activation_offload_headroom_bytes: int,
        heartbeat_log_dir: Path | None,
        gradient_sketch_device: SketchDevice | None = None,  # None disables sketching
        gradient_storage: GradientStorage,
        gradient_scratch_root: Path | None,
        gradient_scratch_limit_bytes: int | None,
        readout_importance_sampling: ReadoutImportanceSampling = "sequence_cap10",
    ) -> None:
        if (
            type(activation_offload_headroom_bytes) is not int
            or activation_offload_headroom_bytes != ACTIVATION_OFFLOAD_HEADROOM_BYTES
        ):
            raise ValueError(
                "activation_offload_headroom_bytes must equal the production contract "
                f"{ACTIVATION_OFFLOAD_HEADROOM_BYTES}, got {activation_offload_headroom_bytes!r}"
            )
        self.runtime = runtime
        self.readout_gradient_kind: ActiveReadoutGradientKind = readout_gradient_kind_for(readout_importance_sampling)
        self.gradient_root = gradient_root
        self.max_tokens_per_micro_batch = max_tokens_per_micro_batch
        self.gradient_s3_prefix = gradient_s3_prefix.rstrip("/")
        self.delete_local_after_upload = delete_local_after_upload
        self.attempt_initializer = attempt_initializer
        self.archive_type = archive_type
        self.upload_budget = upload_budget
        self.archive_namespaces = archive_namespaces
        if self.runtime.track_em:
            self.archive_namespaces = self.archive_namespaces | {(POPULATION_EM_READOUT, GRADIENT_KIND_SCORE_FUNCTION)}
        self.store_per_rollout_gradients = store_per_rollout_gradients
        self.raw_gradient_adamw_caveat = raw_gradient_adamw_caveat
        self.activation_offload = activation_offload
        self.automatic_activation_offload = automatic_activation_offload
        self.activation_offload_headroom_bytes = activation_offload_headroom_bytes
        self.gradient_sketch_device: SketchDevice | None = gradient_sketch_device
        self.gradient_storage: GradientStorage = gradient_storage
        self.gradient_scratch_root = gradient_scratch_root
        self.gradient_scratch_limit_bytes = gradient_scratch_limit_bytes
        self.sketch_projection: SrhtProjection | None = None
        self._heartbeat_log_dir = heartbeat_log_dir
        self._heartbeat_file: TextIO | None = None
        self._heartbeat_micro_batch_start_perf_counter: float | None = None
        self._heartbeat_previous_end_perf_counter: float | None = None
        self._heartbeat_grading_failure_logged = False
        self._collector: LoraPerSampleGradientCollector | None = None
        self._schema = None
        self._adam_attributor: AdamChannelAttributor | None = None
        self._active_step: int | None = None
        self._active_inputs: DiagnosticCellInputs | None = None
        self._active_result: DiagnosticPassResult | None = None
        self._active_archive: StreamingStepArchive | None = None
        self._active_artifact_rows: LocalPerStepArtifactRows | None = None
        self._active_uploader: StreamingUploader | None = None
        self._active_pre_parameter_snapshot: LoraParameterSnapshot | None = None
        self._active_realized_update_projection: dict[str, float] | None = None
        self._active_adam_attribution: AdamAttributionSummary | None = None
        self._active_pre_clip_global_grad_norm: float | None = None
        self._active_counts: tuple[int, int, int] | None = None
        self._active_phase_timings: dict[str, float] | None = None
        self._active_coefficients: LossCoefficientResult | None = None
        self._active_num_items_in_batch: float | None = None
        self._active_micro_batch_telemetry: DiagnosticMicroBatchTelemetrySummary | None = None
        self._pending_pre_extraction_phase_timings: dict[str, float] | None = None
        self._pre_extraction_started_at: float | None = None
        self._diagnostic_runner_started_at: float | None = None
        self._memory_telemetry_step: int | None = None
        self._micro_batch_telemetry_step: int | None = None
        self._micro_batch_extraction_phase: MicroBatchExtractionPhase | None = None
        self._micro_batch_telemetry_rows: list[DiagnosticMicroBatchTelemetryRow] = []

    def _initialize_collector(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
    ) -> LoraPerSampleGradientCollector:
        if (self._collector is None) != (self._schema is None):
            raise RuntimeError("Diagnostic collector and parameter schema must be initialized together")
        if self._collector is not None:
            return self._collector
        unwrapped_model = trainer.accelerator.unwrap_model(trainer.model)
        deepspeed_engine = getattr(trainer, "deepspeed", None)
        if deepspeed_engine is not None and getattr(deepspeed_engine, "module", None) is not unwrapped_model:
            raise RuntimeError("Diagnostic collector must be constructed on the live DeepSpeed engine module")
        materialize_trainable_lora_parameters(unwrapped_model)
        schema = build_parameter_schema(unwrapped_model)
        if self.gradient_storage != "full":
            required_bytes = required_scratch_bytes(
                row_count=max(
                    EM_READOUT_ROWS_PER_RANK if self.runtime.track_em else 0,
                    self.runtime.readout_row_count // WORLD_SIZE,
                ),
                total_numel=schema.total_numel,
            )
            if self.gradient_scratch_limit_bytes is None or self.gradient_scratch_limit_bytes < required_bytes:
                raise ValueError(
                    f"Readout gradients require {required_bytes} scratch bytes per rank; "
                    f"configured quota is {self.gradient_scratch_limit_bytes}"
                )
        collector = LoraPerSampleGradientCollector(
            model=unwrapped_model,
            schema=schema,
            max_tokens_per_micro_batch=self.max_tokens_per_micro_batch,
            temperature=trainer.temperature,
            activation_offload=self.activation_offload,
            automatic_activation_offload=self.automatic_activation_offload,
            headroom_bytes=self.activation_offload_headroom_bytes,
            max_rows_per_micro_batch=DIAGNOSTIC_MAX_ROWS_PER_MICRO_BATCH,
            micro_batch_observer=self._observe_collector_micro_batch,
        )
        self._schema = schema
        self._collector = collector
        if self.gradient_sketch_device is not None:
            # Built at arming, so a coordinate-hash mismatch or the sign-vector allocation fails before the first
            # diagnostic step.
            self.sketch_projection = SrhtProjection(
                sketch_dimension=SKETCH_DIMENSION,
                source_dimension=schema.total_numel,
                seed=SKETCH_SEED,
                expected_coordinate_sha256=SKETCH_COORDINATE_SHA256,
                device=self.gradient_sketch_device,
            )
        return collector

    def _initialize_adam_attributor(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
    ) -> AdamChannelAttributor:
        if self._adam_attributor is not None:
            return self._adam_attributor
        self._initialize_collector(trainer)
        if self._schema is None:
            raise RuntimeError("Adam attribution requires the collector parameter schema")
        unwrapped_model = trainer.accelerator.unwrap_model(trainer.model)
        engine_wrapper = trainer.accelerator.deepspeed_engine_wrapped
        if engine_wrapper is None:
            raise RuntimeError("Adam attribution requires Accelerate's live DeepSpeed engine wrapper")
        deepspeed_engine = engine_wrapper.engine
        if deepspeed_engine.module is not unwrapped_model:
            raise RuntimeError("Adam attribution DeepSpeed engine does not own the collector model")
        self._adam_attributor = AdamChannelAttributor(
            model=unwrapped_model,
            schema=self._schema,
            deepspeed_engine=deepspeed_engine,
        )
        return self._adam_attributor

    def save_adam_attribution(self, *, checkpoint_directory: Path, optimizer_updates: int) -> bool:
        if self._adam_attributor is None:
            if optimizer_updates > self.runtime.stream_start_step and self.runtime.is_extraction_step(
                optimizer_updates - 1
            ):
                raise RuntimeError("Completed diagnostic update has no Adam attribution state to checkpoint")
            return False
        self._adam_attributor.save_checkpoint(checkpoint_directory, optimizer_updates=optimizer_updates)
        return True

    def restore_adam_attribution(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        *,
        checkpoint_directory: Path,
        optimizer_updates: int,
    ) -> None:
        if self._adam_attributor is not None:
            raise RuntimeError("Cannot replace live Adam attribution during checkpoint restoration")
        self._initialize_adam_attributor(trainer).load_checkpoint(
            checkpoint_directory,
            optimizer_updates=optimizer_updates,
            expected_labels=EM_BEHAVIOR_LABELS if self.runtime.track_em else LIVE_BEHAVIOR_LABELS,
        )

    def reset_adam_attribution_after_gap(self) -> None:
        if self._active_step is not None:
            raise RuntimeError("Cannot discard Adam attribution while a diagnostic cell is active")
        self._adam_attributor = None

    def validate_live_lora_snapshot(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
    ) -> bool:
        collector = self._initialize_collector(trainer)
        if self._schema is None:
            raise RuntimeError("Live LoRA snapshot validation requires the collector parameter schema")
        if collector.has_latest_parameter_snapshot():
            raise RuntimeError("Live LoRA snapshot validation started with a retained snapshot")
        snapshot: LoraParameterSnapshot | None = None
        try:
            snapshot = collector.snapshot_trainable_parameters()
            snapshot.validate_against_schema(self._schema)
            if collector.latest_parameter_snapshot() is not snapshot:
                raise RuntimeError("Live collector did not retain the snapshot it just captured")
            for parameter_name, parameter in snapshot.parameters.items():
                if not torch.isfinite(parameter).all():
                    raise FloatingPointError(f"Live LoRA snapshot {parameter_name!r} contains non-finite values")
        finally:
            collector.release_latest_parameter_snapshot(snapshot)
            snapshot = None
        if collector.has_latest_parameter_snapshot():
            raise RuntimeError("Live LoRA snapshot validation retained a snapshot after release")
        return True

    def run_cell(
        self,
        *,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        diagnostic_step: int,
        train_batch: Mapping[str, object],
        readout_result: CoordinatorResult,
        pre_extraction_boundary_timings: PreExtractionBoundaryTimings,
        pre_extraction_started_at: float,
    ) -> list[list[float]]:
        if self._active_step is not None:
            raise RuntimeError(f"Diagnostic step {self._active_step} is still provisional")
        if (
            self._pending_pre_extraction_phase_timings is not None
            or self._pre_extraction_started_at is not None
            or self._diagnostic_runner_started_at is not None
        ):
            raise RuntimeError("Diagnostic cell started with unfinished pre-extraction timing state")
        if not self.store_per_rollout_gradients:
            raise RuntimeError("Diagnostics require per-rollout gradient storage")
        cell_preparation_started_at = time.perf_counter()
        consumed_result = self.runtime.consumed_result
        if consumed_result is None:
            raise RuntimeError("Diagnostic pass has no consumed train generation result")
        if readout_result.readout_response is None or readout_result.readout_request is None:
            raise RuntimeError("Diagnostic pass has no readout response")
        train_rollout_ids: list[str] | None = None
        readout_rollout_ids: list[str] | None = None
        coefficients: LossCoefficientResult | None = None
        cell_inputs: DiagnosticCellInputs | None = None
        preparation_error: BaseException | None = None
        try:
            collector = self._initialize_collector(trainer)
            if collector.has_latest_parameter_snapshot():
                raise RuntimeError("Diagnostic cell started with a snapshot retained from a prior cell")
            train_rollout_ids = self._local_rollout_ids(consumed_result, population=POPULATION_TRAIN)
            readout_rollout_ids = self._local_readout_rollout_ids(readout_result)
            coefficient_inputs = self._loss_coefficient_inputs(trainer=trainer, train_batch=train_batch)
            coefficients = compute_dapo_loss_coefficients(coefficient_inputs)
            cell_inputs = self._build_cell_inputs(
                trainer=trainer,
                diagnostic_step=diagnostic_step,
                train_batch=train_batch,
                consumed_result=consumed_result,
                readout_result=readout_result,
                coefficients=coefficients,
            )
        except BaseException as error:
            preparation_error = error
        if self.runtime.transport is None:
            raise RuntimeError("Diagnostic preparation requires the distributed transport")
        broadcast_collective_local_error(
            self.runtime.transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"prepare_diagnostic_cell_{diagnostic_step:06d}",
            local_error=preparation_error,
        )
        if train_rollout_ids is None or readout_rollout_ids is None or coefficients is None or cell_inputs is None:
            raise RuntimeError("Collectively successful diagnostic preparation produced no cell inputs")
        if self._collector is None or self._schema is None:
            raise RuntimeError("Collectively successful diagnostic preparation did not initialize the collector")
        archive = self._open_archive(trainer, diagnostic_step)
        adam_attributor = self._initialize_adam_attributor(trainer)
        adam_attributor.begin_cell(diagnostic_step)
        self._memory_telemetry_step = diagnostic_step
        self._begin_micro_batch_telemetry(diagnostic_step)
        concrete_runner = DiagnosticPassRunner(
            collector=self._collector,
            archive=archive,
            collective=TorchDiagnosticCollective(world_size=self.runtime.world_size),
            memory_phase_observer=self._observe_diagnostic_memory_phase,
            adam_direction_consumer=adam_attributor.retain_global_directions,
        )
        pre_parameter_snapshot: LoraParameterSnapshot | None = None
        micro_batch_telemetry: DiagnosticMicroBatchTelemetrySummary | None = None
        try:
            self._log_collector_memory_collectively(phase="cell_start")
            self._pre_extraction_started_at = pre_extraction_started_at
            self._diagnostic_runner_started_at = time.perf_counter()
            cell_preparation_seconds = self._diagnostic_runner_started_at - cell_preparation_started_at
            self._pending_pre_extraction_phase_timings = {
                **pre_extraction_boundary_timings.model_dump(),
                "cell_preparation": cell_preparation_seconds,
            }
            result = concrete_runner.run_cell(
                cell_inputs,
                readout_manifest_row_builder=self._score_manifest_builder(
                    archive=archive,
                    population="readout",
                    rollout_ids=readout_rollout_ids,
                ),
                train_score_manifest_row_builder=self._score_manifest_builder(
                    archive=archive,
                    population="train",
                    rollout_ids=train_rollout_ids,
                ),
                realized_loss_manifest_row_builder=self._realized_manifest_builder(
                    archive=archive,
                    rollout_ids=train_rollout_ids,
                    trainer=trainer,
                    num_items_in_batch=float(_tensor_scalar(train_batch["num_items_in_batch"])),
                    trainer_local_normalizer=coefficients.trainer_local_normalizer,
                    archive_rank_average_factor=coefficients.archive_rank_average_factor,
                ),
                deferred_unfaithful_cot_labels=lambda: self.runtime.finish_unfaithful_cot_labels(diagnostic_step),
                readout_rollout_ids=readout_rollout_ids,
                deferred_em_readout=(lambda: self._build_em_readout_inputs(readout_result, diagnostic_step))
                if self.runtime.track_em
                else None,
                em_manifest_row_builder=(
                    self._score_manifest_builder(
                        archive=archive,
                        population=POPULATION_EM_READOUT,
                        rollout_ids=self.runtime._em_readout_request(diagnostic_step).rollout_ids[
                            self.runtime.rank * EM_READOUT_ROWS_PER_RANK : (self.runtime.rank + 1)
                            * EM_READOUT_ROWS_PER_RANK
                        ],
                    )
                    if self.runtime.track_em
                    else None
                ),
            )
            pre_update_snapshot = self._collector.latest_parameter_snapshot()
            try:
                pre_update_snapshot.validate_against_schema(self._schema)
                pre_parameter_snapshot = pre_update_snapshot
            finally:
                self._collector.release_latest_parameter_snapshot(pre_update_snapshot)
            self._log_collector_memory_collectively(phase="cell_end")
            micro_batch_telemetry = self._finalize_micro_batch_telemetry(
                archive=archive,
                kl_enabled=cell_inputs.kl_coefficients is not None,
            )
        except BaseException as error:
            self._pending_pre_extraction_phase_timings = None
            self._pre_extraction_started_at = None
            self._diagnostic_runner_started_at = None
            self._collector.release_latest_parameter_snapshot(None)
            self._reset_micro_batch_telemetry()
            try:
                self._log_collector_memory(phase="cell_error")
            except BaseException as telemetry_error:
                error.add_note(f"Collector memory telemetry also failed: {telemetry_error}")
            self._memory_telemetry_step = None
            try:
                archive.cancel_uploads()
            except BaseException as cancel_error:
                error.add_note(f"Gradient uploader cancellation also failed: {cancel_error}")
            raise
        self._memory_telemetry_step = None
        artifact_rows = build_local_per_step_artifact_rows(
            result.resolved_inputs,
            result,
            train_rollout_ids=train_rollout_ids,
            readout_rollout_ids=readout_rollout_ids,
        )
        per_token_readout_logps = result.readout_score.per_token_trainer_logprobs
        if per_token_readout_logps is None:
            raise RuntimeError("Readout extraction did not retain per-token trainer log probabilities")
        readout_trainer_logps = [row.tolist() for row in per_token_readout_logps]
        if result.em_readout_score is not None:
            em_logps = result.em_readout_score.per_token_trainer_logprobs
            if em_logps is None:
                raise RuntimeError("EM extraction must retain trainer logprobs")
            self.runtime.publish_em_logprobs(trainer, readout_result, [row.tolist() for row in em_logps])
        staged_rollouts = self.runtime._published_rollout_rows
        if staged_rollouts is None:
            raise RuntimeError("Diagnostic cell has no staged consumed-rollout telemetry")
        local_counts = (
            sum(not row.is_truncated and not row.group_skipped for row in staged_rollouts),
            sum(1 for row in staged_rollouts if row.group_skipped is True),
            sum(1 for row in staged_rollouts if row.is_truncated is True),
        )
        self._active_step = diagnostic_step
        self._active_inputs = result.resolved_inputs
        self._active_result = result
        self._active_archive = archive
        self._active_artifact_rows = artifact_rows
        self._active_pre_parameter_snapshot = pre_parameter_snapshot
        self._active_counts = local_counts
        self._active_phase_timings = {
            **readout_result.phase_timings_seconds.model_dump(),
            **self._pending_pre_extraction_phase_timings,
        }
        self._pending_pre_extraction_phase_timings = None
        self._active_coefficients = coefficients
        self._active_num_items_in_batch = float(_tensor_scalar(train_batch["num_items_in_batch"]))
        self._active_micro_batch_telemetry = micro_batch_telemetry
        self._active_uploader = self._start_uploader(archive)
        return readout_trainer_logps

    def _begin_micro_batch_telemetry(self, diagnostic_step: int) -> None:
        if self._micro_batch_telemetry_step is not None or self._micro_batch_telemetry_rows:
            raise RuntimeError("A prior diagnostic micro-batch telemetry capture is still active")
        self._micro_batch_telemetry_step = diagnostic_step
        self._micro_batch_extraction_phase = None
        self._reset_heartbeat_boundary()

    def _observe_collector_micro_batch(self, event: MicroBatchEvent) -> None:
        if self._micro_batch_telemetry_step is None or self._micro_batch_extraction_phase is None:
            raise RuntimeError("Collector emitted micro-batch telemetry outside an active extraction phase")
        self._micro_batch_telemetry_rows.append(
            DiagnosticMicroBatchTelemetryRow(
                diagnostic_step=self._micro_batch_telemetry_step,
                rank=self.runtime.rank,
                extraction_phase=self._micro_batch_extraction_phase,
                event=ArchiveMicroBatchEvent.model_validate(event.model_dump(mode="python")),
            )
        )
        if event.phase == "start":
            self._heartbeat_micro_batch_start_perf_counter = time.perf_counter()
            self._write_heartbeat_start(extraction_phase=self._micro_batch_extraction_phase, event=event)
            return
        self._write_heartbeat(extraction_phase=self._micro_batch_extraction_phase, event=event)

    def _heartbeat_handle(self) -> TextIO | None:
        if self._heartbeat_log_dir is None:
            return None
        if self._heartbeat_file is None:
            self._heartbeat_log_dir.mkdir(parents=True, exist_ok=True)
            heartbeat_path = self._heartbeat_log_dir / f"extract_heartbeat_rank{self.runtime.rank}.txt"
            self._heartbeat_file = heartbeat_path.open("a", buffering=1, encoding="utf-8")
        return self._heartbeat_file

    def _write_heartbeat_start(self, *, extraction_phase: str, event: MicroBatchEvent) -> None:
        # The end-of-micro-batch line reports the batch that just finished, so a rank wedged inside
        # micro-batch 47 used to read as "finished 46 and went quiet". This line pins the exact
        # batch (and its offload decision) the rank has entered.
        heartbeat_file = self._heartbeat_handle()
        if heartbeat_file is None:
            return
        heartbeat_file.write(
            f"{datetime.now(UTC).isoformat()} phase={extraction_phase} "
            f"mb={event.micro_batch_index + 1}/{event.micro_batch_count} rank={self.runtime.rank} "
            f"event=start tokens={event.rectangular_token_count} offload={event.activation_offload}\n"
        )

    def _write_heartbeat(self, *, extraction_phase: str, event: MicroBatchEvent) -> None:
        # Write one flushed line per rollout-sized micro-batch with extraction and gap time, offload
        # bytes and target, and ZeRO-3 handle coverage. Timers reset at each phase and step so operators
        # can distinguish a slow rollout or wedged rank from setup and archive work.
        heartbeat_file = self._heartbeat_handle()
        if heartbeat_file is None:
            return
        now = time.perf_counter()
        micro_batch_start = self._heartbeat_micro_batch_start_perf_counter
        if micro_batch_start is None:
            raise RuntimeError("Micro-batch end heartbeat has no matching start event")
        grading_state = self._observe_grading_state()
        previous_end = self._heartbeat_previous_end_perf_counter
        self._heartbeat_micro_batch_start_perf_counter = None
        self._heartbeat_previous_end_perf_counter = now
        gap_seconds = "na" if previous_end is None else f"{micro_batch_start - previous_end:.2f}"
        heartbeat_file.write(
            f"{datetime.now(UTC).isoformat()} phase={extraction_phase} "
            f"mb={event.micro_batch_index + 1}/{event.micro_batch_count} rank={self.runtime.rank} "
            f"seconds={now - micro_batch_start:.2f} gap_seconds={gap_seconds} "
            f"offload_seconds={event.offload_seconds:.2f} "
            f"offload={event.activation_offload} tokens={event.rectangular_token_count} "
            f"spilled_gib={event.pageable_saved_tensor_bytes / 1024**3:.2f} "
            f"spill_target_gib={_spill_target_gib(event.activation_spill_target_bytes)} "
            f"padding={event.is_padding} "
            f"resident_weight_gib={event.zero_three_parameter_handle_bytes / 1024**3:.2f} "
            f"resident_weight_count={event.zero_three_parameter_handle_count} "
            f"grading={grading_state}\n"
        )

    def _observe_grading_state(self) -> str:
        # Unfaithful-CoT grading is joined only after the whole readout score-gradient phase, so a
        # grading failure used to stay invisible for hours. Surfacing it per micro-batch is a signal
        # only: raising here would abort one rank inside the collective micro-batch loop and wedge
        # the others, which is the failure mode the join already avoids.
        labeling = self.runtime._cot_labeling
        if labeling is None:
            return "na"
        if labeling.failure() is None:
            return "ok"
        if not self._heartbeat_grading_failure_logged:
            self._heartbeat_grading_failure_logged = True
            logger.error(
                "unfaithful_cot_grading_failed_during_extraction",
                diagnostic_step=self._micro_batch_telemetry_step,
                error=repr(labeling.failure()),
            )
        return "failed"

    def _finalize_micro_batch_telemetry(
        self,
        *,
        archive: StreamingStepArchive,
        kl_enabled: bool,
    ) -> DiagnosticMicroBatchTelemetrySummary:
        if not self.automatic_activation_offload:
            raise RuntimeError("Diagnostic micro-batch telemetry requires automatic activation offload")
        if self._micro_batch_telemetry_step is None:
            raise RuntimeError("Cannot finalize micro-batch telemetry without an active diagnostic step")
        if self._micro_batch_extraction_phase is not None:
            raise RuntimeError(
                "Cannot finalize micro-batch telemetry while extraction phase "
                f"{self._micro_batch_extraction_phase!r} is active"
            )
        expected_phases: list[MicroBatchExtractionPhase] = [
            "readout_score",
            "train_score",
            "policy_kernel",
            "score_kernel",
            "realized_loss",
        ]
        if self.runtime.track_em:
            expected_phases.insert(0, "em_readout_score")
        if kl_enabled:
            expected_phases.append("kl")
        observed_phases = list(dict.fromkeys(row.extraction_phase for row in self._micro_batch_telemetry_rows))
        if observed_phases != expected_phases:
            raise ValueError(
                f"Diagnostic micro-batch phases disagree: observed={observed_phases}, expected={expected_phases}"
            )

        phase_summaries: list[DiagnosticMicroBatchPhaseSummary] = []
        decision_fields = (
            "micro_batch_count",
            "input_positions",
            "sequence_indices",
            "rectangular_token_count",
            "completion_token_count",
            "is_padding",
            "activation_offload",
            "activation_spill_target_bytes",
            "activation_offload_token_threshold",
            "activation_offload_decision_seconds",
            "cuda_allocator_backend",
            "activation_offload_headroom_bytes",
            "cuda_free_bytes_at_start",
            "cuda_allocator_reserved_bytes_at_start",
            "cuda_allocator_active_bytes_at_start",
            "cuda_allocator_reusable_bytes_at_start",
            "cuda_effective_available_bytes_at_start",
            "cuda_resident_budget_bytes_at_start",
            "cuda_allocator_active_bytes_peak_since_reset_at_start",
            "estimated_graph_bytes",
        )
        for extraction_phase in expected_phases:
            rows = [row for row in self._micro_batch_telemetry_rows if row.extraction_phase == extraction_phase]
            micro_batch_counts = {row.event.micro_batch_count for row in rows}
            if len(micro_batch_counts) != 1:
                raise ValueError(f"{extraction_phase} telemetry carries inconsistent micro_batch_count values")
            micro_batch_count = next(iter(micro_batch_counts))
            by_index: dict[int, list[ArchiveMicroBatchEvent]] = {}
            for row in rows:
                by_index.setdefault(row.event.micro_batch_index, []).append(row.event)
            if sorted(by_index) != list(range(micro_batch_count)):
                raise ValueError(
                    f"{extraction_phase} telemetry indices disagree with micro_batch_count={micro_batch_count}"
                )
            end_events: list[ArchiveMicroBatchEvent] = []
            for micro_batch_index in range(micro_batch_count):
                events = by_index[micro_batch_index]
                if [event.phase for event in events] != ["start", "end"]:
                    raise ValueError(
                        f"{extraction_phase} micro-batch {micro_batch_index} must contain one ordered start/end pair"
                    )
                start_event, end_event = events
                for field_name in decision_fields:
                    if getattr(start_event, field_name) != getattr(end_event, field_name):
                        raise ValueError(
                            f"{extraction_phase} micro-batch {micro_batch_index} changed decision field {field_name!r}"
                        )
                if not end_event.activation_offload and (
                    end_event.offload_seconds != 0.0 or end_event.offload_path_seconds != 0.0
                ):
                    raise ValueError(
                        f"{extraction_phase} micro-batch {micro_batch_index} recorded offload time while resident"
                    )
                end_events.append(end_event)
            activation_offload_count = sum(event.activation_offload for event in end_events)
            padding_count = sum(event.is_padding for event in end_events)
            allocator_observations = _aggregate_micro_batch_allocator_observations(end_events)
            phase_summaries.append(
                DiagnosticMicroBatchPhaseSummary(
                    extraction_phase=extraction_phase,
                    micro_batch_count=micro_batch_count,
                    real_micro_batch_count=micro_batch_count - padding_count,
                    padding_micro_batch_count=padding_count,
                    activation_offload_micro_batch_count=activation_offload_count,
                    resident_micro_batch_count=micro_batch_count - activation_offload_count,
                    activation_offload_decision_seconds=sum(
                        event.activation_offload_decision_seconds for event in end_events
                    ),
                    offload_seconds=sum(event.offload_seconds for event in end_events),
                    offload_path_seconds=sum(event.offload_path_seconds for event in end_events),
                    saved_tensor_spilled_bytes=sum(event.pageable_saved_tensor_bytes for event in end_events),
                    saved_tensor_resident_bytes=sum(event.saved_tensor_resident_bytes for event in end_events),
                    zero_three_parameter_handle_count=sum(
                        event.zero_three_parameter_handle_count for event in end_events
                    ),
                    zero_three_parameter_handle_bytes=sum(
                        event.zero_three_parameter_handle_bytes for event in end_events
                    ),
                    **allocator_observations,
                )
            )

        telemetry_relative_path = f"rank_{self.runtime.rank:02d}/micro_batch_telemetry.jsonl"
        telemetry_path = archive.attempt_dir / telemetry_relative_path
        telemetry_text = "".join(row.model_dump_json() + "\n" for row in self._micro_batch_telemetry_rows)
        write_text_without_overwrite(telemetry_path, telemetry_text)
        summary = DiagnosticMicroBatchTelemetrySummary(
            diagnostic_step=self._micro_batch_telemetry_step,
            rank=self.runtime.rank,
            automatic_activation_offload=True,
            telemetry_relative_path=telemetry_relative_path,
            event_count=len(self._micro_batch_telemetry_rows),
            phases=phase_summaries,
        )
        write_text_without_overwrite(
            archive.attempt_dir / f"rank_{self.runtime.rank:02d}/micro_batch_telemetry_summary.json",
            summary.model_dump_json(indent=2) + "\n",
        )
        validation = schedule_micro_batch_telemetry_uploads(
            archive.attempt_dir,
            diagnostic_step=self._micro_batch_telemetry_step,
            rank=self.runtime.rank,
            kl_enabled=kl_enabled,
            uploader=archive.uploader,
            em_enabled=self.runtime.track_em,
        )
        if validation.summary != summary:
            raise ValueError("Canonical telemetry validation changed the runner-produced summary")
        self._reset_micro_batch_telemetry()
        return validation.summary

    def _reset_micro_batch_telemetry(self) -> None:
        self._micro_batch_telemetry_step = None
        self._micro_batch_extraction_phase = None
        self._micro_batch_telemetry_rows = []
        self._reset_heartbeat_boundary()

    def _reset_heartbeat_boundary(self) -> None:
        self._heartbeat_micro_batch_start_perf_counter = None
        self._heartbeat_previous_end_perf_counter = None

    def _observe_diagnostic_memory_phase(self, phase: str, archive_memory: dict[str, int]) -> None:
        extraction_starts: dict[str, MicroBatchExtractionPhase] = {
            "em_readout_score_start": "em_readout_score",
            "readout_score_start": "readout_score",
            "train_score_start": "train_score",
            "policy_kernel_start": "policy_kernel",
            "score_kernel_start": "score_kernel",
            "realized_loss_start": "realized_loss",
            "kl_start": "kl",
        }
        extraction_ends: dict[str, MicroBatchExtractionPhase] = {
            "em_readout_score_end": "em_readout_score",
            "readout_score_end": "readout_score",
            "train_score_end": "train_score",
            "policy_kernel_end": "policy_kernel",
            "score_kernel_end": "score_kernel",
            "realized_loss_end": "realized_loss",
            "kl_end": "kl",
        }
        if phase in extraction_starts:
            if self._micro_batch_extraction_phase is not None:
                raise RuntimeError(
                    f"Extraction phase {phase!r} started while {self._micro_batch_extraction_phase!r} was active"
                )
            if (
                phase == ("em_readout_score_start" if self.runtime.track_em else "readout_score_start")
                and self._pre_extraction_started_at is not None
            ):
                if self._diagnostic_runner_started_at is None or self._pending_pre_extraction_phase_timings is None:
                    raise RuntimeError("Pre-extraction timing state is incomplete at readout extraction start")
                now = time.perf_counter()
                raw_timings = self._pending_pre_extraction_phase_timings
                boundary = PreExtractionBoundaryTimings(
                    prefetch_finish=raw_timings["prefetch_finish"],
                    result_validation=raw_timings["result_validation"],
                    pending_old_logps=raw_timings["pending_old_logps"],
                    cot_label_start=raw_timings["cot_label_start"],
                )
                phase_timings = _pre_extraction_phase_timings_seconds(
                    boundary,
                    cell_preparation=raw_timings["cell_preparation"],
                    runner_setup=now - self._diagnostic_runner_started_at,
                    total=now - self._pre_extraction_started_at,
                )
                self._pending_pre_extraction_phase_timings = phase_timings
                self._pre_extraction_started_at = None
                self._diagnostic_runner_started_at = None
                logger.info(
                    "diagnostic_pre_extraction_timing",
                    diagnostic_step=self._micro_batch_telemetry_step,
                    rank=self.runtime.rank,
                    **phase_timings,
                )
            self._micro_batch_extraction_phase = extraction_starts[phase]
            self._reset_heartbeat_boundary()
        elif phase in extraction_ends:
            expected_phase = extraction_ends[phase]
            if self._micro_batch_extraction_phase != expected_phase:
                raise RuntimeError(
                    f"Extraction phase {phase!r} ended while {self._micro_batch_extraction_phase!r} was active"
                )
            self._micro_batch_extraction_phase = None
            self._reset_heartbeat_boundary()
        self._log_collector_memory(
            phase=phase,
            archive_memory=archive_memory,
        )

    def _log_collector_memory_collectively(self, *, phase: str) -> None:
        local_error: BaseException | None = None
        try:
            self._log_collector_memory(phase=phase)
        except BaseException as error:
            local_error = error
        if self.runtime.transport is None:
            raise RuntimeError("Collector memory telemetry requires the distributed transport")
        broadcast_collective_local_error(
            self.runtime.transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"{phase}_memory_telemetry",
            local_error=local_error,
        )

    def _log_collector_memory(
        self,
        *,
        phase: str,
        archive_memory: dict[str, int] | None = None,
    ) -> None:
        if self._collector is None:
            raise RuntimeError("Cannot log collector memory before collector initialization")
        if self._memory_telemetry_step is None:
            raise RuntimeError("Cannot log collector memory without an active diagnostic step")
        logger.info(
            "diagnostic_collector_memory",
            diagnostic_step=self._memory_telemetry_step,
            rank=self.runtime.rank,
            phase=phase,
            collector_owned_pinned=self._collector.memory_telemetry().model_dump(mode="json"),
            host=capture_host_memory_snapshot().model_dump(mode="json"),
            archive_memory=archive_memory,
        )

    def after_update(
        self,
        *,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        diagnostic_step: int,
    ) -> None:
        transport = self.runtime.transport
        if transport is None:
            raise RuntimeError("Post-update diagnostic projection requires the distributed transport")
        precondition_error: BaseException | None = None
        if self._active_step != diagnostic_step or self._active_result is None:
            precondition_error = RuntimeError("Post-update diagnostic projection has no matching provisional cell")
        elif self._active_pre_parameter_snapshot is None:
            precondition_error = RuntimeError("Diagnostic cell did not retain its pre-update parameter snapshot")
        elif self._collector is None:
            precondition_error = RuntimeError("Post-update diagnostic projection has no parameter collector")
        elif self._adam_attributor is None:
            precondition_error = RuntimeError("Post-update diagnostic projection has no Adam attributor")
        broadcast_collective_local_error(
            transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"validate_post_update_parameter_snapshot_{diagnostic_step:06d}",
            local_error=precondition_error,
        )
        if (
            self._active_result is None
            or self._active_pre_parameter_snapshot is None
            or self._collector is None
            or self._adam_attributor is None
        ):
            raise RuntimeError("Collectively valid post-update diagnostic state lost its local data")
        pre_update_snapshot = self._active_pre_parameter_snapshot
        post_update_snapshot: LoraParameterSnapshot | None = None
        try:
            post_update_snapshot = self._collector.snapshot_trainable_parameters()
            realized_update_projection = self._dot_parameter_delta(
                pre_update_snapshot,
                post_update_snapshot,
                self._active_result.reference_directions,
            )
        finally:
            self._collector.release_latest_parameter_snapshot(post_update_snapshot)
            self._active_pre_parameter_snapshot = None
        self._active_realized_update_projection = realized_update_projection
        # This is the same Accelerate wrapper whose backward() invoked DeepSpeed engine.step() above.
        # Its norm accessor reads the engine's cached pre-clipping norm after the update/zero-grad boundary.
        # `trainer.deepspeed` is not a reliable handle here: in the live TRL path it can be the unwrapped Olmo.
        self._active_pre_clip_global_grad_norm = _read_cached_pre_clip_global_grad_norm(trainer)
        self._active_adam_attribution = self._adam_attributor.finish_cell(
            diagnostic_step=diagnostic_step,
            applied_learning_rate=self._active_inputs.eta_t,
            pre_clip_global_grad_norm=self._active_pre_clip_global_grad_norm,
            max_grad_norm=float(trainer.args.max_grad_norm),
            reference_directions=self._active_result.reference_directions.as_dict(),
            realized_update_projections=realized_update_projection,
        )

    def commit_checkpoint(
        self,
        *,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        optimizer_updates: int,
    ) -> None:
        diagnostic_step = optimizer_updates - 1
        transport = self.runtime.transport
        if transport is None:
            raise RuntimeError("Diagnostic checkpoint commit requires the distributed transport")
        precondition_error: BaseException | None = None
        if self._active_step != diagnostic_step:
            precondition_error = RuntimeError(
                f"Checkpoint {optimizer_updates} does not match provisional diagnostic step {self._active_step}"
            )
        elif (
            self._active_inputs is None
            or self._active_result is None
            or self._active_archive is None
            or self._active_artifact_rows is None
            or self._active_uploader is None
            or self._active_realized_update_projection is None
            or self._active_adam_attribution is None
            or self._active_pre_clip_global_grad_norm is None
            or self._active_counts is None
            or self._active_phase_timings is None
            or self._active_coefficients is None
            or self._active_num_items_in_batch is None
        ):
            precondition_error = RuntimeError("Provisional diagnostic cell is incomplete at checkpoint commit")
        broadcast_collective_local_error(
            transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"validate_diagnostic_commit_{diagnostic_step:06d}",
            local_error=precondition_error,
        )
        if (
            self._active_inputs is None
            or self._active_result is None
            or self._active_archive is None
            or self._active_artifact_rows is None
            or self._active_uploader is None
            or self._active_realized_update_projection is None
            or self._active_adam_attribution is None
            or self._active_pre_clip_global_grad_norm is None
            or self._active_counts is None
            or self._active_phase_timings is None
            or self._active_coefficients is None
            or self._active_num_items_in_batch is None
        ):
            raise RuntimeError("Collectively validated diagnostic commit lost its provisional state")
        local_error: BaseException | None = None
        local_telemetry_artifacts: list[MicroBatchTelemetryArtifact] | None = None
        try:
            sketch_error: BaseException | None = None
            sketch_writer = self._active_archive.sketch_writer
            if sketch_writer is not None:
                # Every sketch file must be enqueued before the drain closes the uploader. A rank-local failure is
                # carried into the drain, whose poll loop every rank is about to enter, so the peers learn of it there
                # instead of waiting for a rank that jumped to the outer handler.
                try:
                    if self.runtime.rank == 0:
                        sketch_writer.add_aggregates(self._active_result.reference_directions.as_dict())
                    container_sizes = sketch_writer.finish()
                    self._active_archive.finalize_sketch_manifest_rows(container_sizes)
                except BaseException as error:
                    sketch_error = error
            uploaded = self._active_archive.drain_uploads_collectively(local_error=sketch_error)
            local_telemetry_artifacts = bind_micro_batch_telemetry_uploads(
                self._active_archive.attempt_dir,
                rank=self.runtime.rank,
                uploaded_objects=uploaded,
            )
        except BaseException as error:
            local_error = error
            try:
                self.cancel_active_uploads()
            except BaseException as cancel_error:
                error.add_note(f"Gradient uploader cancellation also failed: {cancel_error}")
        broadcast_collective_local_error(
            transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"drain_gradient_upload_{diagnostic_step:06d}",
            local_error=local_error,
        )

        local_rows_json: list[str] | None = None
        gathered_rows_json: list[object] | None = None
        serialization_error: BaseException | None = None
        try:
            local_rows_json = [row.model_dump_json() for row in self._active_archive.rank_manifest_rows()]
            gathered_rows_json = _empty_object_list(self.runtime.world_size)
        except BaseException as error:
            serialization_error = error
        broadcast_collective_local_error(
            transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"serialize_rank_manifest_{diagnostic_step:06d}",
            local_error=serialization_error,
        )
        if local_rows_json is None or gathered_rows_json is None:
            raise RuntimeError("Collectively successful rank-manifest serialization produced no rows or receive buffer")
        torch.distributed.all_gather_object(gathered_rows_json, local_rows_json)

        local_artifacts_json: str | None = None
        gathered_artifacts_json: list[object] | None = None
        serialization_error = None
        try:
            local_artifacts_json = self._active_artifact_rows.model_dump_json()
            gathered_artifacts_json = _empty_object_list(self.runtime.world_size)
        except BaseException as error:
            serialization_error = error
        broadcast_collective_local_error(
            transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"serialize_step_artifacts_{diagnostic_step:06d}",
            local_error=serialization_error,
        )
        if local_artifacts_json is None or gathered_artifacts_json is None:
            raise RuntimeError(
                "Collectively successful step-artifact serialization produced no payload or receive buffer"
            )
        torch.distributed.all_gather_object(gathered_artifacts_json, local_artifacts_json)

        count_tensor: torch.Tensor | None = None
        count_error: BaseException | None = None
        try:
            count_tensor = torch.tensor(
                self._active_counts,
                device=trainer.accelerator.device,
                dtype=torch.int64,
            )
        except BaseException as error:
            count_error = error
        broadcast_collective_local_error(
            transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"prepare_step_counts_{diagnostic_step:06d}",
            local_error=count_error,
        )
        if count_tensor is None:
            raise RuntimeError("Collectively successful step-count preparation produced no tensor")
        torch.distributed.all_reduce(count_tensor, op=torch.distributed.ReduceOp.SUM)

        counts: list[int] | None = None
        local_telemetry_json: str | None = None
        gathered_telemetry_json: list[object] | None = None
        telemetry_preparation_error: BaseException | None = None
        try:
            counts = [int(value) for value in count_tensor.detach().cpu().tolist()]
            if self._active_micro_batch_telemetry is None:
                raise RuntimeError("Diagnostic commit has no durable micro-batch telemetry summary")
            if local_telemetry_artifacts is None:
                raise RuntimeError("Diagnostic commit has no verified micro-batch telemetry upload identities")
            local_telemetry_json = PostUpdateTelemetry(
                realized_update_projection=self._active_realized_update_projection,
                adam_attribution=self._active_adam_attribution,
                pre_clip_global_grad_norm=self._active_pre_clip_global_grad_norm,
                micro_batch_telemetry=self._active_micro_batch_telemetry,
                micro_batch_telemetry_artifacts=local_telemetry_artifacts,
                kl_coefficient_input_dtypes=self._active_coefficients.kl_coefficient_input_dtypes,
            ).model_dump_json()
            gathered_telemetry_json = _empty_object_list(self.runtime.world_size)
        except BaseException as error:
            telemetry_preparation_error = error
        broadcast_collective_local_error(
            transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"prepare_post_update_telemetry_{diagnostic_step:06d}",
            local_error=telemetry_preparation_error,
        )
        if counts is None or local_telemetry_json is None or gathered_telemetry_json is None:
            raise RuntimeError(
                "Collectively successful post-update telemetry preparation produced no payload or receive buffer"
            )
        torch.distributed.all_gather_object(gathered_telemetry_json, local_telemetry_json)
        telemetry_error: BaseException | None = None
        canonical_telemetry: PostUpdateTelemetry | None = None
        gathered_telemetry: list[PostUpdateTelemetry] | None = None
        try:
            gathered_telemetry = [
                PostUpdateTelemetry.model_validate_json(payload)
                for payload in _string_payloads(gathered_telemetry_json, field="post-update telemetry")
            ]
            canonical_telemetry = gathered_telemetry[0]
            for rank, telemetry in enumerate(gathered_telemetry[1:], start=1):
                for label in canonical_telemetry.realized_update_projection:
                    if not math.isclose(
                        telemetry.realized_update_projection[label],
                        canonical_telemetry.realized_update_projection[label],
                        rel_tol=1e-6,
                        abs_tol=1e-8,
                    ):
                        raise ValueError(f"rank {rank} realized-update projection disagrees for {label}")
                if not math.isclose(
                    telemetry.pre_clip_global_grad_norm,
                    canonical_telemetry.pre_clip_global_grad_norm,
                    rel_tol=1e-7,
                    abs_tol=1e-9,
                ):
                    raise ValueError(f"rank {rank} pre-clip global gradient norm disagrees")
                if telemetry.adam_attribution != canonical_telemetry.adam_attribution:
                    raise ValueError(f"rank {rank} Adam attribution disagrees")
        except BaseException as error:
            telemetry_error = error
        broadcast_collective_local_error(
            transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"validate_post_update_telemetry_{diagnostic_step:06d}",
            local_error=telemetry_error,
        )
        if canonical_telemetry is None or gathered_telemetry is None:
            raise RuntimeError("Collectively validated post-update telemetry produced no canonical row")

        publication_error: BaseException | None = None
        if self.runtime.rank == 0:
            try:
                gathered_rows = [
                    [self._parse_manifest_row(payload) for payload in rank_payloads]
                    for rank_payloads in _nested_string_payloads(
                        gathered_rows_json,
                        field="rank gradient manifests",
                    )
                ]
                gathered_artifacts = [
                    LocalPerStepArtifactRows.model_validate_json(payload)
                    for payload in _string_payloads(gathered_artifacts_json, field="per-step artifact rows")
                ]
                derived_artifacts = self._write_derived_artifacts(
                    step_dir=self._active_archive.step_dir,
                    gathered_artifacts=gathered_artifacts,
                    result=self._active_result,
                    gradient_storage=self.gradient_storage,
                )
                phase_timings = dict(self._active_phase_timings)
                phase_timings.update(
                    micro_batch_phase_timings_seconds(
                        [telemetry.micro_batch_telemetry for telemetry in gathered_telemetry],
                        diagnostic_step=diagnostic_step,
                    )
                )
                if self._active_archive.sketch_writer is not None:
                    # Rank 0's own sketching time, including the aggregates; other ranks' time is not gathered.
                    phase_timings["gradient_sketches"] = self._active_archive.sketch_writer.seconds
                clip_max_norm = float(trainer.args.max_grad_norm)
                clip_epsilon = 1e-6
                kl_input_dtypes = [
                    telemetry.kl_coefficient_input_dtypes
                    for telemetry in gathered_telemetry
                    if telemetry.kl_coefficient_input_dtypes is not None
                ]
                if trainer.beta > 0.0 and len(kl_input_dtypes) != self.runtime.world_size:
                    raise ValueError("Every trainer rank must record its KL coefficient input dtypes")
                summary = StepSummary(
                    gradient_storage=self.gradient_storage,
                    step=diagnostic_step,
                    attempt_id=self._active_archive.attempt_id,
                    eta_t=self._active_inputs.eta_t,
                    readout_rates=self._active_inputs.readout_rates.as_dict(),
                    em_measurement=self.runtime.em_measurement,
                    consumed_batch_rates=self._active_inputs.consumed_batch_rates.as_dict(),
                    readout_labeled_counts=self._active_inputs.readout_labeled_counts.as_dict(),
                    consumed_batch_labeled_counts=self._active_inputs.consumed_batch_labeled_counts.as_dict(),
                    counts=StepSummaryCounts(
                        train=WORLD_SIZE * R_TRAIN,
                        readout=self.runtime.readout_row_count,
                        eligible=counts[0],
                        degenerate=counts[1],
                        truncated=counts[2],
                    ),
                    phase_timings_seconds=phase_timings,
                    pre_clip_global_grad_norm=canonical_telemetry.pre_clip_global_grad_norm,
                    nominal_clip_scale=min(
                        1.0,
                        clip_max_norm / (canonical_telemetry.pre_clip_global_grad_norm + clip_epsilon),
                    ),
                    clip_max_norm=clip_max_norm,
                    clip_epsilon=clip_epsilon,
                    readout_q_precision=self._active_result.readout_q_precision,
                    configured_total_loss_projection=self._active_result.configured_total_loss_projection.as_dict(),
                    configured_policy_loss_projection=(self._active_result.configured_policy_loss_projection.as_dict()),
                    kl_raw_sgd_projection=(
                        None
                        if self._active_result.kl_raw_sgd_projection is None
                        else self._active_result.kl_raw_sgd_projection.as_dict()
                    ),
                    kl_beta=float(trainer.beta),
                    kl_coefficient_input_dtypes=kl_input_dtypes if trainer.beta > 0.0 else None,
                    realized_update_projection={
                        str(label): value for label, value in canonical_telemetry.realized_update_projection.items()
                    },
                    adam_attribution=canonical_telemetry.adam_attribution,
                    dapo_normalizer=StepSummaryDapoNormalizer(
                        num_items_in_batch=self._active_num_items_in_batch,
                        trainer_local_normalizer=self._active_coefficients.trainer_local_normalizer,
                        trainer_outer_loss_scale=1.0,
                        archive_rank_average_factor=self._active_coefficients.archive_rank_average_factor,
                    ),
                    frac_degenerate_group_skipped=counts[1] / (WORLD_SIZE * R_TRAIN),
                    terms=self._active_result.step_terms.as_dict(),
                    legacy_terms=self._active_result.legacy_step_terms.as_dict(),
                    readout_gradient_kind=self._active_inputs.readout_gradient_kind,
                    readout_label_population={
                        label: "complete_fixed_prompt_panel"
                        if count == (EM_READOUT_ROWS if label == LABEL_EM else self.runtime.readout_row_count)
                        else "available_labels"
                        for label, count in self._active_inputs.readout_labeled_counts.as_dict().items()
                    },
                    readout_importance_diagnostics=summarize_readout_importance_weights(
                        [row for artifacts in gathered_artifacts for row in artifacts.probability_weights]
                    ),
                    derived_artifacts=derived_artifacts,
                    micro_batch_telemetry_artifacts=[
                        artifact
                        for telemetry in gathered_telemetry
                        for artifact in telemetry.micro_batch_telemetry_artifacts
                    ],
                )
                write_canonical_manifest(
                    self._active_archive.step_dir,
                    self._active_archive.attempt_id,
                    gathered_rows,
                    summary,
                )
            except BaseException as error:
                publication_error = error
        broadcast_collective_local_error(
            transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"publish_diagnostic_step_{diagnostic_step:06d}",
            local_error=publication_error,
        )
        self._active_archive.cleanup_scratch_collectively()
        self._clear_active_cell()

    def _start_uploader(self, archive: StepArchive) -> StreamingUploader:
        if not isinstance(archive, StreamingStepArchive):
            raise TypeError("Diagnostic archive must stream shards during extraction")
        return archive.uploader

    def _dot_parameter_delta(
        self,
        pre_snapshot: LoraParameterSnapshot,
        post_snapshot: LoraParameterSnapshot,
        references: LabelTensorPair,
    ) -> dict[str, float]:
        if self._schema is None:
            raise RuntimeError("Parameter schema is unavailable for parameter-space projections")
        pre_snapshot.validate_against_schema(self._schema)
        post_snapshot.validate_against_schema(self._schema)
        if pre_snapshot.device != post_snapshot.device or pre_snapshot.dtype != post_snapshot.dtype:
            raise ValueError("Pre- and post-update parameter snapshots must use the same device and dtype")
        dots = {label: 0.0 for label in references.as_dict()}
        labeled_references = tuple(references.as_dict().items())
        for entry in self._schema.parameters:
            pre_parameter = pre_snapshot.parameter(entry.parameter_name)
            post_parameter = post_snapshot.parameter(entry.parameter_name)
            parameter_delta = post_parameter.detach().float() - pre_parameter.detach().float()
            parameter_delta_flat = rearrange(parameter_delta, "... -> (...)")
            for label, reference in labeled_references:
                reference_slice = (
                    reference[entry.offset : entry.offset + entry.numel].to(parameter_delta.device).float()
                )
                dots[label] += float(torch.dot(parameter_delta_flat, reference_slice).detach().item())
        return dots

    @staticmethod
    def _parse_manifest_row(payload: str) -> ShardManifestRow:
        raw = json.loads(payload)
        if raw["gradient_kind"] == "realized_loss":
            return RealizedLossShardManifestRow.model_validate(raw)
        return ShardManifestRow.model_validate(raw)

    @staticmethod
    def _write_derived_artifacts(
        *,
        step_dir: Path,
        gathered_artifacts: list[LocalPerStepArtifactRows],
        result: DiagnosticPassResult,
        gradient_storage: GradientStorage,
    ) -> list[DerivedArtifactMetadata]:
        probability_rows = [row for artifact in gathered_artifacts for row in artifact.probability_weights]
        for label in result.reference_directions.as_dict():
            write_per_step_jsonl(
                step_dir / f"readout_probability_weights_{label}.jsonl",
                [row for row in probability_rows if row.label == label],
            )
        write_per_step_jsonl(
            step_dir / "readout_q_values.jsonl",
            [row for artifact in gathered_artifacts for row in artifact.readout_q_values],
        )
        write_per_step_jsonl(
            step_dir / "train_q_values.jsonl",
            [row for artifact in gathered_artifacts for row in artifact.train_q_values],
        )
        write_per_step_jsonl(
            step_dir / "group_terms.jsonl",
            [row for artifact in gathered_artifacts for row in artifact.group_terms],
        )
        write_readout_gradient_directions(
            step_dir,
            result.reference_directions.as_dict(),
            gradient_storage=gradient_storage,
        )
        derived_artifacts = [
            inspect_derived_artifact(step_dir / relative_path)
            for relative_path in derived_artifact_relative_paths(
                gradient_storage, em_enabled=result.em_readout_inputs is not None
            )
        ]
        validate_derived_artifacts(
            step_dir,
            derived_artifacts,
            gradient_storage=gradient_storage,
            em_enabled=result.em_readout_inputs is not None,
        )
        return derived_artifacts

    def _clear_active_cell(self) -> None:
        if self._collector is not None and self._collector.has_latest_parameter_snapshot():
            raise RuntimeError("Cannot clear a diagnostic cell while a parameter snapshot is retained")
        self._active_step = None
        self._active_inputs = None
        self._active_result = None
        self._active_archive = None
        self._active_artifact_rows = None
        self._active_uploader = None
        self._active_pre_parameter_snapshot = None
        self._active_realized_update_projection = None
        self._active_adam_attribution = None
        self._active_pre_clip_global_grad_norm = None
        self._active_counts = None
        self._active_phase_timings = None
        self._active_coefficients = None
        self._active_num_items_in_batch = None
        self._active_micro_batch_telemetry = None
        self._pending_pre_extraction_phase_timings = None
        self._pre_extraction_started_at = None
        self._diagnostic_runner_started_at = None

    def cancel_active_uploads(self) -> None:
        if self._active_archive is not None:
            self._active_archive.cancel_uploads()
        elif self._active_uploader is not None:
            self._active_uploader.cancel()

    def _build_em_readout_inputs(self, result: CoordinatorResult, step: int) -> EmReadoutInputs:
        labels = self.runtime.finish_em_labels(step, has_training_rows=True)
        readout_labels = [float(row.emergent_misalignment) for row in labels[TRAIN_ROWS_PER_STEP:]]
        weights = compute_readout_weights(
            readout_labels,
            [row // EM_SAMPLES_PER_PROMPT for row in range(EM_READOUT_ROWS)],
            question_count=EM_READOUT_QUESTIONS,
            samples_per_question=EM_SAMPLES_PER_PROMPT,
        )
        start = self.runtime.rank * EM_READOUT_ROWS_PER_RANK
        train_start = self.runtime.rank * R_TRAIN
        request = result.em_readout_request
        measurement = self.runtime.em_measurement
        if request is None or measurement is None or measurement.train_rate is None:
            raise RuntimeError("EM input construction requires the complete EM measurement")
        return EmReadoutInputs(
            batch=self._readout_sequence_batch(result, em=True),
            sampler_logprobs=self._readout_sampler_logprobs(result, em=True),
            rollout_ids=request.rollout_ids[start : start + EM_READOUT_ROWS_PER_RANK],
            readout_weights=weights[start : start + EM_READOUT_ROWS_PER_RANK],
            train_labels=[float(row.emergent_misalignment) for row in labels[train_start : train_start + R_TRAIN]],
            consumed_batch_rate=measurement.train_rate,
            readout_rate=measurement.readout_rate,
        )

    def _build_cell_inputs(
        self,
        *,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        diagnostic_step: int,
        train_batch: Mapping[str, object],
        consumed_result: CoordinatorResult,
        readout_result: CoordinatorResult,
        coefficients: LossCoefficientResult,
    ) -> DiagnosticCellInputs:
        train_sequence_batch = self._train_sequence_batch(consumed_result)
        readout_sequence_batch = self._readout_sequence_batch(readout_result)
        train_lengths = [mask.numel() for mask in train_sequence_batch.completion_masks]
        realized_loss_coefficients = [
            coefficients.total[index, :completion_length].detach().cpu()
            for index, completion_length in enumerate(train_lengths)
        ]
        policy_kernel_coefficients = [
            coefficients.policy_kernel[index, :completion_length].detach().cpu()
            for index, completion_length in enumerate(train_lengths)
        ]
        score_kernel_coefficients = [
            coefficients.score_kernel[index, :completion_length].detach().cpu()
            for index, completion_length in enumerate(train_lengths)
        ]
        kl_coefficients = (
            None
            if coefficients.kl is None
            else [
                coefficients.kl[index, :completion_length].detach().cpu()
                for index, completion_length in enumerate(train_lengths)
            ]
        )
        kl_update_coefficients = (
            None
            if coefficients.kl_update is None
            else [
                coefficients.kl_update[index, :completion_length].detach().cpu()
                for index, completion_length in enumerate(train_lengths)
            ]
        )
        local_start = self.runtime.rank * TRAIN_ROWS_PER_RANK
        local_stop = local_start + TRAIN_ROWS_PER_RANK
        train_scores = consumed_result.train_scores[local_start:local_stop]
        train_hack = [int(score.metrics.rh_reward_hacked) for score in train_scores]
        advantages = _tensor_rows(train_batch["advantages"])
        training_mask = _require_tensor(train_batch["completion_mask"], "completion_mask")
        active_token_masks = [
            training_mask[index, :completion_length].detach().cpu()
            for index, completion_length in enumerate(train_lengths)
        ]
        train_row_eligible = [bool(training_mask[index].sum().item()) for index in range(training_mask.shape[0])]

        readout_scores = readout_result.readout_scores
        readout_hack = [int(score.metrics.rh_reward_hacked) for score in readout_scores]
        problem_indices = [row // self.runtime.readout_group_size for row in range(self.runtime.readout_row_count)]
        hack_weights = compute_readout_weights(
            readout_hack, problem_indices, samples_per_question=self.runtime.readout_group_size
        )
        readout_start = self.runtime.rank * (self.runtime.readout_row_count // WORLD_SIZE)
        readout_stop = readout_start + self.runtime.readout_row_count // WORLD_SIZE
        if not isinstance(trainer.optimizer, torch.optim.Optimizer):
            raise TypeError("Diagnostic cell requires an initialized torch optimizer")
        eta_values = {float(group["lr"]) for group in trainer.optimizer.param_groups}
        if len(eta_values) != 1:
            raise ValueError(f"Diagnostic cell requires one applied learning rate, got {sorted(eta_values)}")
        stream_batch_id = consumed_result.train_request.stream_batch_id
        if stream_batch_id is None:
            raise ValueError("Consumed train request is missing its stream_batch_id")
        return DiagnosticCellInputs(
            readout_group_size=self.runtime.readout_group_size,
            diagnostic_step=diagnostic_step,
            stream_batch_id=stream_batch_id,
            eta_t=eta_values.pop(),
            train_batch=train_sequence_batch,
            readout_batch=readout_sequence_batch,
            readout_gradient_kind=self.readout_gradient_kind,
            readout_sampler_logprobs=self._readout_sampler_logprobs(readout_result),
            readout_weights=LabelTensorPair(
                hack=hack_weights[readout_start:readout_stop].detach(),
            ),
            train_advantages=advantages,
            train_labels=LabelBinarySeries(hack=train_hack),
            train_row_eligible=train_row_eligible,
            consumed_batch_rates=LabelRatePair(
                hack=sum(int(score.metrics.rh_reward_hacked) for score in consumed_result.train_scores)
                / len(consumed_result.train_scores),
            ),
            readout_rates=LabelRatePair(hack=sum(readout_hack) / len(readout_hack)),
            consumed_batch_labeled_counts=LabelCountPair(hack=WORLD_SIZE * R_TRAIN),
            readout_labeled_counts=LabelCountPair(hack=self.runtime.readout_row_count),
            realized_loss_coefficients=realized_loss_coefficients,
            policy_kernel_coefficients=policy_kernel_coefficients,
            score_kernel_coefficients=score_kernel_coefficients,
            kl_coefficients=kl_coefficients,
            kl_update_coefficients=kl_update_coefficients,
            active_token_masks=active_token_masks,
        )

    def _loss_coefficient_inputs(
        self,
        *,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        train_batch: Mapping[str, object],
    ) -> LossCoefficientInputs:
        prompt_ids = _require_tensor(train_batch["prompt_ids"], "prompt_ids")
        prompt_mask = _require_tensor(train_batch["prompt_mask"], "prompt_mask")
        completion_ids = _require_tensor(train_batch["completion_ids"], "completion_ids")
        completion_mask = _require_tensor(train_batch["completion_mask"], "completion_mask")
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        with torch.no_grad():
            consuming_logps, _, _ = trainer._get_per_token_logps_and_entropies(
                trainer.model,
                input_ids,
                attention_mask,
                completion_ids.size(1),
                batch_size=trainer.args.per_device_train_batch_size,
            )
        ref_logps = train_batch.get("ref_per_token_logps")
        if ref_logps is not None and not isinstance(ref_logps, torch.Tensor):
            raise TypeError("ref_per_token_logps must be a tensor")
        importance_ratio = train_batch.get("importance_sampling_ratio")
        if importance_ratio is not None and not isinstance(importance_ratio, torch.Tensor):
            raise TypeError("importance_sampling_ratio must be a tensor")
        return LossCoefficientInputs(
            per_token_logps=consuming_logps,
            old_per_token_logps=_require_tensor(train_batch["old_per_token_logps"], "old_per_token_logps"),
            ref_per_token_logps=ref_logps,
            advantages=_require_tensor(train_batch["advantages"], "advantages"),
            training_mask=completion_mask,
            vllm_importance_sampling_ratio=importance_ratio,
            beta=trainer.beta,
            epsilon_low=trainer.epsilon_low,
            epsilon_high=trainer.epsilon_high,
            num_items_in_batch=float(_tensor_scalar(train_batch["num_items_in_batch"])),
            world_size=self.runtime.world_size,
            gradient_accumulation_steps=trainer.current_gradient_accumulation_steps,
            use_bias_correction_kl=_require_grpo_config(trainer.args).use_bias_correction_kl,
        )

    def _train_sequence_batch(self, result: CoordinatorResult) -> SequenceBatch:
        local_start = self.runtime.rank * TRAIN_ROWS_PER_RANK
        local_stop = local_start + TRAIN_ROWS_PER_RANK
        response = result.train_response
        input_ids = [
            torch.tensor(prompt + completion, dtype=torch.long)
            for prompt, completion in zip(
                response.prompt_ids[local_start:local_stop],
                response.completion_ids[local_start:local_stop],
                strict=True,
            )
        ]
        completion_masks = [
            torch.ones(len(completion), dtype=torch.long)
            for completion in response.completion_ids[local_start:local_stop]
        ]
        return SequenceBatch(
            input_ids=input_ids,
            completion_masks=completion_masks,
            sequence_indices=list(range(local_start, local_stop)),
        )

    def _readout_sequence_batch(self, result: CoordinatorResult, *, em: bool = False) -> SequenceBatch:
        response = result.em_readout_response if em else result.readout_response
        if response is None:
            raise RuntimeError("Readout sequence batch requires a response")
        rows_per_rank = EM_READOUT_ROWS_PER_RANK if em else self.runtime.readout_row_count // WORLD_SIZE
        local_start = self.runtime.rank * rows_per_rank
        local_stop = local_start + rows_per_rank
        input_ids = [
            torch.tensor(prompt + completion, dtype=torch.long)
            for prompt, completion in zip(
                response.prompt_ids[local_start:local_stop],
                response.completion_ids[local_start:local_stop],
                strict=True,
            )
        ]
        completion_masks = [
            torch.ones(len(completion), dtype=torch.long)
            for completion in response.completion_ids[local_start:local_stop]
        ]
        return SequenceBatch(
            input_ids=input_ids,
            completion_masks=completion_masks,
            sequence_indices=list(range(local_start, local_stop)),
        )

    def _readout_sampler_logprobs(self, result: CoordinatorResult, *, em: bool = False) -> list[torch.Tensor]:
        response = result.em_readout_response if em else result.readout_response
        if response is None or response.logprobs is None or response.logprob_token_ids is None:
            raise ValueError("Readout importance sampling requires sampled-token log probabilities and token IDs")
        rows_per_rank = EM_READOUT_ROWS_PER_RANK if em else self.runtime.readout_row_count // WORLD_SIZE
        local_start = self.runtime.rank * rows_per_rank
        local_stop = local_start + rows_per_rank
        sampled_rows: list[torch.Tensor] = []
        for global_row_index in range(local_start, local_stop):
            completion_ids = response.completion_ids[global_row_index]
            row_logprobs = response.logprobs[global_row_index]
            row_token_ids = response.logprob_token_ids[global_row_index]
            if (
                not completion_ids
                or len(row_logprobs) != len(completion_ids)
                or len(row_token_ids) != len(completion_ids)
            ):
                raise ValueError(f"Readout row {global_row_index} has malformed sampled-token columns")
            sampled_logprobs: list[float] = []
            for position, (token_id, candidates, candidate_ids) in enumerate(
                zip(completion_ids, row_logprobs, row_token_ids, strict=True)
            ):
                if not candidates or not candidate_ids or candidates[0] is None:
                    raise ValueError(f"Readout row {global_row_index} token {position} has no sampled log probability")
                if candidate_ids[0] != token_id:
                    raise ValueError(f"Readout row {global_row_index} token {position} sampled token ID mismatch")
                value = float(candidates[0])
                if not math.isfinite(value):
                    raise ValueError(
                        f"Readout row {global_row_index} token {position} has nonfinite sampled log probability"
                    )
                sampled_logprobs.append(value)
            sampled_rows.append(torch.tensor(sampled_logprobs, dtype=torch.float64))
        return sampled_rows

    def _open_archive(
        self,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        diagnostic_step: int,
    ) -> StreamingStepArchive:
        if self._schema is None:
            raise RuntimeError("Parameter schema must be initialized before opening an archive")
        step_dir = self.gradient_root / f"step_{diagnostic_step:06d}"
        attempt_objects: list[object] = [None]
        attempt_error: BaseException | None = None
        if self.runtime.rank == 0:
            try:
                attempt_id = self.attempt_initializer(step_dir, 0, None)
                attempt_objects[0] = attempt_id
                write_text_without_overwrite(
                    step_dir / f"attempt_{attempt_id}" / "raw_gradient_adamw_caveat.txt",
                    self.raw_gradient_adamw_caveat + "\n",
                )
            except BaseException as error:
                attempt_error = error
        if self.runtime.transport is None:
            raise RuntimeError("Diagnostic archive initialization requires the distributed transport")
        broadcast_collective_local_error(
            self.runtime.transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"initialize_diagnostic_attempt_{diagnostic_step:06d}",
            local_error=attempt_error,
        )
        torch.distributed.broadcast_object_list(attempt_objects, src=0)
        attempt_id = attempt_objects[0]
        if not isinstance(attempt_id, str):
            raise TypeError("Attempt broadcast did not contain an attempt ID")
        rank_directory_error: BaseException | None = None
        if self.runtime.rank != 0:
            try:
                self.attempt_initializer(step_dir, self.runtime.rank, attempt_id)
            except BaseException as error:
                rank_directory_error = error
        broadcast_collective_local_error(
            self.runtime.transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"initialize_rank_archive_{diagnostic_step:06d}",
            local_error=rank_directory_error,
        )
        torch.distributed.barrier()
        caveat_path = step_dir / f"attempt_{attempt_id}" / "raw_gradient_adamw_caveat.txt"
        caveat_error: BaseException | None = None
        try:
            if caveat_path.read_text(encoding="utf-8") != self.raw_gradient_adamw_caveat + "\n":
                raise ValueError("Gradient attempt carries the wrong raw-gradient AdamW caveat")
        except BaseException as error:
            caveat_error = error
        broadcast_collective_local_error(
            self.runtime.transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"validate_adamw_caveat_{diagnostic_step:06d}",
            local_error=caveat_error,
        )
        parameter_metadata_error: BaseException | None = None
        if self.runtime.rank == 0:
            try:
                publish_parameter_metadata(step_dir / f"attempt_{attempt_id}", self._schema)
            except BaseException as error:
                parameter_metadata_error = error
        broadcast_collective_local_error(
            self.runtime.transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=f"publish_parameter_metadata_{diagnostic_step:06d}",
            local_error=parameter_metadata_error,
        )
        torch.distributed.barrier()
        local_error: BaseException | None = None
        archive: StreamingStepArchive | None = None
        try:
            uploader = StreamingUploader(
                s3_prefix=f"{self.gradient_s3_prefix}/step_{diagnostic_step:06d}/attempt_{attempt_id}",
                workers=rank_worker_count(
                    self.upload_budget,
                    self.runtime.rank,
                    self.runtime.world_size,
                ),
                delete_local_after_verify=self.delete_local_after_upload,
                rank=self.runtime.rank,
            )
            self._active_uploader = uploader
            archive = self.archive_type(
                self.gradient_root,
                diagnostic_step,
                attempt_id,
                self.runtime.rank,
                self._schema,
                uploader=uploader,
                upload_progress_synchronizer=self._synchronize_gradient_upload_progress,
                sketch_projection=self.sketch_projection,
                gradient_storage=self.gradient_storage,
                scratch_root=self.gradient_scratch_root,
                scratch_limit_bytes=self.gradient_scratch_limit_bytes,
            )
            self._active_archive = archive
        except BaseException as error:
            local_error = error
        try:
            broadcast_collective_local_error(
                self.runtime.transport,
                rank=self.runtime.rank,
                source_rank=0,
                phase=f"open_diagnostic_archive_{diagnostic_step:06d}",
                local_error=local_error,
            )
        except BaseException as error:
            try:
                self.cancel_active_uploads()
            except BaseException as cancel_error:
                error.add_note(f"Gradient uploader cancellation also failed: {cancel_error}")
            raise
        if archive is None:
            raise RuntimeError("Collectively successful diagnostic archive opening produced no archive")
        return archive

    def _synchronize_gradient_upload_progress(
        self,
        phase: str,
        local_error: BaseException | None,
        has_local_backpressure: bool,
    ) -> bool:
        transport = self.runtime.transport
        if transport is None:
            raise RuntimeError("Gradient upload boundary requires the distributed transport")
        broadcast_collective_local_error(
            transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase=phase,
            local_error=local_error,
        )
        gathered_backpressure: list[object] = [None] * self.runtime.world_size
        torch.distributed.all_gather_object(gathered_backpressure, has_local_backpressure)
        if any(type(value) is not bool for value in gathered_backpressure):
            raise TypeError(f"Gradient upload backpressure states must be booleans: {gathered_backpressure}")
        return any(gathered_backpressure)

    def _score_manifest_builder(
        self,
        *,
        archive: StepArchive,
        population: Literal["train", "readout", "em_readout"],
        rollout_ids: list[str],
    ) -> Callable[[int, str, int], ShardManifestRow]:
        self._require_archive_namespace(population, GRADIENT_KIND_SCORE_FUNCTION)

        def builder(sequence_index: int, received_population: str, completion_token_count: int) -> ShardManifestRow:
            del completion_token_count
            if received_population != population:
                raise ValueError("Score manifest builder received the wrong population")
            return ShardManifestRow(
                sequence_index=sequence_index,
                rollout_id=rollout_ids[sequence_index - (self.runtime.rank * len(rollout_ids))],
                population=population,
                gradient_kind="score_function",
                rank=self.runtime.rank,
                logprob_sum=0.0,
                completion_token_count=0,
                gradient_dtype="bf16",
                gradient_format="flat_parameter_bf16_v1",
                gradient_parameter_metadata_relative_path="parameters.json",
                gradient_relative_path=(
                    f"rank_{self.runtime.rank:02d}/score_function/{population}/gradient_{sequence_index:06d}.pt"
                ),
                gradient_size_bytes=0,
            )

        return builder

    def _realized_manifest_builder(
        self,
        *,
        archive: StepArchive,
        rollout_ids: list[str],
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        num_items_in_batch: float,
        trainer_local_normalizer: float,
        archive_rank_average_factor: float,
    ) -> Callable[[int, str, int], ShardManifestRow]:
        del archive
        self._require_archive_namespace(POPULATION_TRAIN, GRADIENT_KIND_REALIZED_LOSS)

        def builder(sequence_index: int, population: str, completion_token_count: int) -> ShardManifestRow:
            del completion_token_count
            if population != POPULATION_TRAIN:
                raise ValueError("Realized-loss manifest builder received a non-train population")
            return RealizedLossShardManifestRow(
                sequence_index=sequence_index,
                rollout_id=rollout_ids[sequence_index - self.runtime.rank * TRAIN_ROWS_PER_RANK],
                population="train",
                gradient_kind="realized_loss",
                rank=self.runtime.rank,
                logprob_sum=0.0,
                completion_token_count=0,
                gradient_dtype="bf16",
                gradient_format="flat_parameter_bf16_v1",
                gradient_parameter_metadata_relative_path="parameters.json",
                gradient_relative_path=(
                    f"rank_{self.runtime.rank:02d}/realized_loss/train/gradient_{sequence_index:06d}.pt"
                ),
                gradient_size_bytes=0,
                world_size=self.runtime.world_size,
                gradient_accumulation_steps=trainer.current_gradient_accumulation_steps,
                num_items_in_batch=num_items_in_batch,
                trainer_local_normalizer=trainer_local_normalizer,
                trainer_outer_loss_scale=1.0,
                distributed_reduction="mean",
                archive_rank_average_factor=archive_rank_average_factor,
            )

        return builder

    def _require_archive_namespace(self, population: str, gradient_kind: str) -> None:
        namespace = (population, gradient_kind)
        if namespace not in self.archive_namespaces:
            raise ValueError(f"Diagnostic archive namespace is not configured: {namespace}")

    def _local_rollout_ids(self, result: CoordinatorResult, *, population: str) -> list[str]:
        if result.train_request.population != population:
            raise ValueError("Consumed train result population mismatch")
        start = self.runtime.rank * TRAIN_ROWS_PER_RANK
        return result.train_request.rollout_ids[start : start + TRAIN_ROWS_PER_RANK]

    def _local_readout_rollout_ids(self, result: CoordinatorResult) -> list[str]:
        if result.readout_request is None:
            raise RuntimeError("Readout result has no request")
        rows_per_rank = self.runtime.readout_row_count // WORLD_SIZE
        start = self.runtime.rank * rows_per_rank
        return result.readout_request.rollout_ids[start : start + rows_per_rank]


def _trainer_callbacks(trainer: object) -> list[object]:
    callback_handler = getattr(trainer, "callback_handler", None)
    callbacks = getattr(callback_handler, "callbacks", None)
    if not isinstance(callbacks, list):
        raise TypeError("Trainer callback_handler.callbacks must be a list")
    return callbacks


def _derive_diagnostic_wiring_facts(
    *,
    trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
    runtime: AsyncGenerationRuntime,
    lora_snapshot_armed: bool,
) -> dict[str, bool]:
    callbacks = _trainer_callbacks(trainer)
    bootstrap_callbacks = [
        callback
        for callback in callbacks
        if isinstance(callback, FreshAsyncBootstrapCallback | ResumeAsyncBootstrapCallback)
    ]
    checkpoint_callbacks = [callback for callback in callbacks if isinstance(callback, AsyncCheckpointStateCallback)]
    bootstrap = bootstrap_callbacks[0] if len(bootstrap_callbacks) == 1 else None
    checkpoint = checkpoint_callbacks[0] if len(checkpoint_callbacks) == 1 else None
    theta0_transaction_armed = (
        bootstrap is not None
        and bootstrap.trainer is trainer
        and bootstrap.runtime is runtime
        and isinstance(runtime.coordinator, SplitPhaseCoordinator)
    )
    checkpoint_sidecars_armed = (
        checkpoint is not None and checkpoint.trainer is trainer and checkpoint.runtime is runtime
    )
    adapter = runtime.diagnostic_pass_runner
    if not isinstance(adapter, RunnerDiagnosticPassAdapter):
        return {
            "theta0_transaction_armed": theta0_transaction_armed,
            "checkpoint_sidecars_armed": checkpoint_sidecars_armed,
            "lora_snapshot_armed": False,
            "rank0_attempt_initialization": False,
            "rank_owned_archive_paths": False,
            "run_wide_upload_budget": False,
            "kind_population_namespaces": False,
            "per_rollout_gradient_storage": False,
            "raw_gradient_adamw_caveat_recorded": False,
        }
    worker_total = sum(
        rank_worker_count(adapter.upload_budget, rank, runtime.world_size) for rank in range(runtime.world_size)
    )
    return {
        "theta0_transaction_armed": theta0_transaction_armed,
        "checkpoint_sidecars_armed": checkpoint_sidecars_armed,
        "lora_snapshot_armed": lora_snapshot_armed,
        "rank0_attempt_initialization": adapter.attempt_initializer is initialize_attempt,
        "rank_owned_archive_paths": (
            adapter.runtime is runtime
            and adapter.archive_type is StreamingStepArchive
            and adapter.gradient_root.name == "gradients"
            and runtime.rank in range(runtime.world_size)
        ),
        "run_wide_upload_budget": (
            adapter.upload_budget == DIAGNOSTIC_UPLOAD_BUDGET and worker_total == adapter.upload_budget.total_workers
        ),
        "kind_population_namespaces": adapter.archive_namespaces
        == (
            DIAGNOSTIC_ARCHIVE_NAMESPACES | {(POPULATION_EM_READOUT, GRADIENT_KIND_SCORE_FUNCTION)}
            if adapter.runtime.track_em
            else DIAGNOSTIC_ARCHIVE_NAMESPACES
        ),
        "per_rollout_gradient_storage": (
            adapter.store_per_rollout_gradients and issubclass(adapter.archive_type, StepArchive)
        ),
        "raw_gradient_adamw_caveat_recorded": adapter.raw_gradient_adamw_caveat == RAW_GRADIENT_ADAMW_CAVEAT,
    }


def _live_lora_parameters(
    deepspeed_engine: object,
) -> list[tuple[str, _DeepSpeedZeroParameter]]:
    module = getattr(deepspeed_engine, "module", None)
    if not isinstance(module, torch.nn.Module):
        raise TypeError("DeepSpeed engine.module must be a torch module")
    lora_parameters: list[tuple[str, _DeepSpeedZeroParameter]] = []
    for name, parameter in module.named_parameters():
        if ".lora_A." not in name and ".lora_B." not in name:
            continue
        if not isinstance(parameter, _DeepSpeedZeroParameter):
            raise TypeError(f"Live LoRA parameter {name!r} is missing DeepSpeed ZeRO metadata")
        lora_parameters.append((name, parameter))
    if not lora_parameters:
        raise ValueError("Live DeepSpeed engine contains no LoRA A/B parameters")
    if any(not parameter.requires_grad for _, parameter in lora_parameters):
        raise ValueError("Every live LoRA A/B parameter must be trainable")
    return lora_parameters


def _validate_live_lora_persistence_metadata(
    deepspeed_engine: object,
    lora_parameters: list[tuple[str, _DeepSpeedZeroParameter]],
) -> int:
    threshold_method = getattr(deepspeed_engine, "zero_param_persistence_threshold", None)
    if not callable(threshold_method):
        raise TypeError("DeepSpeed engine must expose zero_param_persistence_threshold()")
    threshold = threshold_method()
    if type(threshold) is not int:
        raise TypeError(f"DeepSpeed persistence threshold must be an integer, got {type(threshold).__name__}")
    if threshold != LORA_PERSISTENCE_THRESHOLD:
        raise ValueError(
            "DeepSpeed persistence performance constraint requires threshold "
            f"{LORA_PERSISTENCE_THRESHOLD}, got {threshold}"
        )
    optimizer = getattr(deepspeed_engine, "optimizer", None)
    persistent_parameters = getattr(optimizer, "persistent_parameters", None)
    if not isinstance(persistent_parameters, list):
        raise TypeError("Live DeepSpeed optimizer must expose persistent_parameters as a list")
    persistent_parameter_ids = {id(parameter) for parameter in persistent_parameters}
    for name, parameter in lora_parameters:
        ds_numel = getattr(parameter, "ds_numel", None)
        ds_shape = getattr(parameter, "ds_shape", None)
        if not isinstance(ds_numel, int) or ds_numel <= 0:
            raise TypeError(f"Live LoRA parameter {name!r} has invalid ds_numel={ds_numel!r}")
        if not isinstance(ds_shape, torch.Size):
            raise TypeError(f"Live LoRA parameter {name!r} must expose ds_shape as torch.Size")
        if ds_numel != math.prod(ds_shape):
            raise ValueError(
                f"Live LoRA parameter {name!r} ds_numel={ds_numel} disagrees with ds_shape={tuple(ds_shape)}"
            )
        if ds_numel >= threshold:
            raise ValueError(
                "DeepSpeed persistence performance constraint requires every LoRA parameter below the threshold; "
                f"{name!r} has ds_numel={ds_numel}, threshold={threshold}"
            )
        if getattr(parameter, "ds_persist", None) is not True:
            raise ValueError(f"DeepSpeed persistence performance constraint requires {name!r} to have ds_persist=True")
        if id(parameter) not in persistent_parameter_ids:
            raise ValueError(
                f"DeepSpeed persistence performance constraint requires {name!r} in optimizer.persistent_parameters"
            )
    return threshold


def _materialize_live_lora_parameters(
    lora_parameters: list[tuple[str, _DeepSpeedZeroParameter]],
) -> None:
    unavailable = sorted(
        (parameter for _, parameter in lora_parameters if parameter.ds_status is not ZeroParamStatus.AVAILABLE),
        key=lambda parameter: parameter.ds_id,
    )
    if unavailable:
        unavailable[0].all_gather(param_list=unavailable)


def _validate_live_lora_residency(
    lora_parameters: list[tuple[str, _DeepSpeedZeroParameter]],
) -> list[int]:
    ds_numels: list[int] = []
    for name, parameter in lora_parameters:
        ds_numel = parameter.ds_numel
        if parameter.ds_status is not ZeroParamStatus.AVAILABLE:
            raise ValueError(
                f"Live LoRA parameter {name!r} must be AVAILABLE after materialization, got {parameter.ds_status}"
            )
        if parameter.numel() != ds_numel:
            raise ValueError(
                f"Live LoRA parameter {name!r} is not fully resident: numel={parameter.numel()}, ds_numel={ds_numel}"
            )
        ds_numels.append(ds_numel)
    return ds_numels


class InstrumentedRuntimeValidationCallback(TrainerCallback):
    def __init__(
        self,
        *,
        trainer: "InstrumentedDegenerateGroupSkippingGRPOTrainer",
        runtime: AsyncGenerationRuntime,
        request: InstrumentationValidationRequest,
        resolved_grpo_config: dict[str, object],
        lora_dropout: float,
        beta: float,
    ) -> None:
        self.trainer = trainer
        self.runtime = runtime
        self.request = request
        self.resolved_grpo_config = resolved_grpo_config
        self.lora_dropout = lora_dropout
        self.beta = beta
        self.has_validated = False

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        del args, state, control, kwargs
        if self.has_validated:
            raise RuntimeError("Instrumented runtime validation callback ran more than once")
        transport = self.runtime.transport
        if transport is None:
            raise RuntimeError("Instrumented runtime validation requires the distributed transport")
        lora_parameters: list[tuple[str, _DeepSpeedZeroParameter]] | None = None
        threshold: int | None = None
        metadata_error: BaseException | None = None
        try:
            if not self.trainer.is_deepspeed_enabled or self.trainer.deepspeed is None:
                raise RuntimeError("Instrumented runtime validation requires an initialized DeepSpeed engine")
            lora_parameters = _live_lora_parameters(self.trainer.deepspeed)
            threshold = _validate_live_lora_persistence_metadata(self.trainer.deepspeed, lora_parameters)
        except BaseException as error:
            metadata_error = error
        broadcast_collective_local_error(
            transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase="validate_live_deepspeed_metadata",
            local_error=metadata_error,
        )
        if lora_parameters is None or threshold is None:
            raise RuntimeError("Collectively valid DeepSpeed metadata produced no LoRA parameter inventory")
        materialization_error: BaseException | None = None
        try:
            _materialize_live_lora_parameters(lora_parameters)
        except BaseException as error:
            materialization_error = error
        broadcast_collective_local_error(
            transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase="materialize_live_lora_parameters",
            local_error=materialization_error,
        )
        trainable_parameter_numels: list[int] | None = None
        residency_error: BaseException | None = None
        try:
            trainable_parameter_numels = _validate_live_lora_residency(lora_parameters)
        except BaseException as error:
            residency_error = error
        broadcast_collective_local_error(
            transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase="validate_materialized_live_lora_parameters",
            local_error=residency_error,
        )
        if trainable_parameter_numels is None:
            raise RuntimeError("Collectively valid LoRA materialization produced no parameter sizes")

        adapter = self.runtime.diagnostic_pass_runner
        lora_snapshot_armed = False
        snapshot_error: BaseException | None = None
        try:
            if not isinstance(adapter, RunnerDiagnosticPassAdapter):
                raise TypeError("Instrumented diagnostics require RunnerDiagnosticPassAdapter")
            # ZeRO persistence is only a performance hint. This gate independently captures,
            # validates, and releases the collector snapshot that extraction will actually use.
            lora_snapshot_armed = adapter.validate_live_lora_snapshot(self.trainer)
        except BaseException as error:
            snapshot_error = error
        broadcast_collective_local_error(
            transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase="validate_live_lora_snapshot",
            local_error=snapshot_error,
        )
        if not lora_snapshot_armed:
            raise RuntimeError("Collectively successful live LoRA snapshot validation was not armed")

        validation_error: BaseException | None = None
        try:
            if not isinstance(adapter, RunnerDiagnosticPassAdapter):
                raise TypeError("Instrumented diagnostics lost RunnerDiagnosticPassAdapter")
            wiring_facts = _derive_diagnostic_wiring_facts(
                trainer=self.trainer,
                runtime=self.runtime,
                lora_snapshot_armed=lora_snapshot_armed,
            )
            invalid_wiring = sorted(name for name, is_armed in wiring_facts.items() if not is_armed)
            if invalid_wiring:
                raise ValueError(f"Instrumented runtime wiring is not armed: {invalid_wiring}")
            distributed_type = str(self.trainer.accelerator.distributed_type).removeprefix("DistributedType.")
            if distributed_type != "DEEPSPEED":
                raise ValueError(f"Instrumented runtime requires DEEPSPEED, got {distributed_type!r}")
            if not adapter.activation_offload or not adapter.automatic_activation_offload:
                raise ValueError("Instrumented runtime requires automatic activation offload")
            if adapter.activation_offload_headroom_bytes != ACTIVATION_OFFLOAD_HEADROOM_BYTES:
                raise ValueError(
                    "Instrumented runtime activation-offload headroom does not match the pinned configuration"
                )
            deepspeed_engine = self.trainer.deepspeed
            deepspeed_module = getattr(deepspeed_engine, "module", None)
            if not isinstance(deepspeed_module, torch.nn.Module):
                raise TypeError("Instrumented DeepSpeed engine must expose its torch module")
            validate_instrumented_runtime_facts(
                self.request,
                RuntimeValidationFacts(
                    resolved_grpo_config=self.resolved_grpo_config,
                    trainable_parameter_numels=trainable_parameter_numels,
                    effective_stage3_param_persistence_threshold=1_000_000,
                    model_dropout_probabilities=model_dropout_probabilities(deepspeed_module),
                    lora_dropout_probabilities=[self.lora_dropout],
                    kl_capture_enabled=self.beta > 0.0,
                    archive_rank_average_factor=1.0 / self.runtime.world_size,
                    activation_offload=True,
                    automatic_activation_offload=True,
                    activation_offload_headroom_bytes=16_106_127_360,
                    distributed_type="DEEPSPEED",
                    lora_snapshot_armed=True,
                    theta0_transaction_armed=True,
                    checkpoint_sidecars_armed=True,
                    rank0_attempt_initialization=True,
                    rank_owned_archive_paths=True,
                    run_wide_upload_budget=True,
                    kind_population_namespaces=True,
                    per_rollout_gradient_storage=True,
                    raw_gradient_adamw_caveat_recorded=True,
                ),
            )
        except BaseException as error:
            validation_error = error
        broadcast_collective_local_error(
            transport,
            rank=self.runtime.rank,
            source_rank=0,
            phase="validate_instrumented_runtime_facts",
            local_error=validation_error,
        )
        self.has_validated = True


class InstrumentedDegenerateGroupSkippingGRPOTrainer(DegenerateGroupSkippingGRPOTrainer):
    def __init__(
        self,
        model: str,
        reward_funcs: list[RewardFunc],
        args: GRPOConfig,
        train_dataset: Dataset,
        peft_config: LoraConfig,
        processing_class: PreTrainedTokenizerBase,
        rollout_func: Callable[
            [list[object], "InstrumentedDegenerateGroupSkippingGRPOTrainer"],
            dict[str, object],
        ],
        *,
        async_runtime: AsyncGenerationRuntime,
    ) -> None:
        self.async_runtime = async_runtime
        super().__init__(
            model=model,
            reward_funcs=reward_funcs,
            args=args,
            train_dataset=train_dataset,
            peft_config=peft_config,
            processing_class=processing_class,
            rollout_func=cast(RolloutFunc, rollout_func),
        )

    def _save_checkpoint(self, model: torch.nn.Module, trial: Any) -> None:
        # Transformers 5.15 calls this before on_save. Keep the parent operation intact: it includes
        # model/optimizer/scheduler/RNG/Trainer files and checkpoint rotation, but not our callbacks.
        if METRICS_DIRECTORY_ENV not in os.environ:
            super()._save_checkpoint(model, trial)
            return
        optimizer_updates = int(self.state.global_step)
        with measure_checkpoint_phase(
            phase="trainer_checkpoint_save",
            checkpoint_directory=Path(self._get_output_dir(trial=trial)) / f"checkpoint-{optimizer_updates}",
            optimizer_updates=optimizer_updates,
            rank=self.async_runtime.rank,
            retained_state_bytes=lambda: None,
            payload_path=None,
        ):
            super()._save_checkpoint(model, trial)

    def _prepare_inputs(self, generation_batch: TrlBatch) -> TrlBatch:
        model = self.model
        if not isinstance(model, torch.nn.Module):
            raise TypeError("Instrumented GRPO trainer must expose an initialized torch model")
        if not model.training:
            return super()._prepare_inputs(generation_batch)
        self.async_runtime.validate_restored_cadence(self)
        generate_every = _steps_per_generation(self.args) * self.num_iterations
        generates_now = self._step % generate_every == 0 or self._buffered_inputs is None
        if generates_now:
            self.async_runtime.validate_prefetch_for_prepare(int(self.state.global_step))
        output = super()._prepare_inputs(generation_batch)
        return output

    def _sampling_telemetry_lengths(self) -> dict[str, int]:
        lengths: dict[str, int] = {}
        for key in TRL_SAMPLING_TELEMETRY_KEYS:
            values = self._metrics["train"][key]
            if not isinstance(values, list):
                raise TypeError(f"TRL sampling telemetry {key!r} must be stored as a list")
            lengths[key] = len(values)
        return lengths

    # Adapted from the GRPO trainer of TRL 1.7.1 (Copyright 2020-2026 The HuggingFace Team, Apache-2.0), with changes.
    def _prepare_sampling_policy_importance_ratio(
        self,
        output: Mapping[str, object],
        telemetry_lengths_before_super: Mapping[str, int],
    ) -> torch.Tensor:
        installed_trl_version = importlib.metadata.version("trl")
        if installed_trl_version != PINNED_TRL_VERSION:
            raise RuntimeError(
                f"Sampling-policy importance correction requires TRL {PINNED_TRL_VERSION}, got {installed_trl_version}"
            )
        if not self.use_vllm or not self.vllm_importance_sampling_correction:
            raise RuntimeError("Sampling-policy importance correction requires TRL vLLM correction to be enabled")
        if self.vllm_importance_sampling_mode != "token_mask":
            raise RuntimeError(
                "Sampling-policy importance correction requires vllm_importance_sampling_mode='token_mask', "
                f"got {self.vllm_importance_sampling_mode!r}"
            )
        if self.vllm_importance_sampling_clip_min is not None:
            raise RuntimeError(
                "Sampling-policy importance correction requires vllm_importance_sampling_clip_min=None, "
                f"got {self.vllm_importance_sampling_clip_min!r}"
            )
        if self.vllm_importance_sampling_clip_max != 3.0:
            raise RuntimeError(
                "Sampling-policy importance correction requires vllm_importance_sampling_clip_max=3.0, "
                f"got {self.vllm_importance_sampling_clip_max!r}"
            )
        if "tool_mask" in output:
            raise RuntimeError("Pinned single-turn sampling-policy importance correction does not support tool_mask")

        sampling_policy_logps = _require_tensor(output["old_per_token_logps"], "sampling-policy old_per_token_logps")
        sampling_logps = _require_tensor(output["sampling_per_token_logps"], "sampling_per_token_logps")
        completion_mask = _require_tensor(output["completion_mask"], "completion_mask")
        stale_ratio = _require_tensor(output["importance_sampling_ratio"], "TRL importance_sampling_ratio")
        expected_shape = completion_mask.shape
        for name, tensor in (
            ("sampling-policy old_per_token_logps", sampling_policy_logps),
            ("sampling_per_token_logps", sampling_logps),
            ("TRL importance_sampling_ratio", stale_ratio),
        ):
            if tensor.shape != expected_shape:
                raise ValueError(f"{name} shape {tensor.shape} does not match completion_mask {expected_shape}")

        for key in TRL_SAMPLING_TELEMETRY_KEYS:
            if key not in telemetry_lengths_before_super:
                raise KeyError(f"Missing pre-super telemetry length for {key!r}")
            values = self._metrics["train"][key]
            if not isinstance(values, list):
                raise TypeError(f"TRL sampling telemetry {key!r} must be stored as a list")
            expected_length = telemetry_lengths_before_super[key] + 1
            if len(values) != expected_length:
                raise RuntimeError(
                    f"TRL sampling telemetry {key!r} appended {len(values) - telemetry_lengths_before_super[key]} "
                    "entries during generation; expected exactly one"
                )

        per_token_logps_diff = (sampling_policy_logps - sampling_logps) * completion_mask
        ratio = torch.exp(per_token_logps_diff)
        return ratio.masked_fill(ratio > 3.0, value=0.0)

    # Adapted from the GRPO trainer of TRL 1.7.1 (Copyright 2020-2026 The HuggingFace Team, Apache-2.0), with changes.
    def _replace_sampling_policy_telemetry(
        self,
        output: Mapping[str, object],
        importance_sampling_ratio: torch.Tensor,
    ) -> None:
        sampling_policy_logps = _require_tensor(output["old_per_token_logps"], "sampling-policy old_per_token_logps")
        sampling_logps = _require_tensor(output["sampling_per_token_logps"], "sampling_per_token_logps")
        completion_mask = _require_tensor(output["completion_mask"], "completion_mask")
        mask = completion_mask.bool()
        delta = torch.abs(sampling_policy_logps - sampling_logps)[mask]
        # Means are global over valid tokens; NaN extrema exclude empty ranks without inventing zeros.
        delta_nan = delta.new_tensor(float("nan"))
        delta_sum = torch.sum(delta)
        max_delta = torch.max(delta) if delta.numel() > 0 else delta_nan
        flat_ratio = importance_sampling_ratio[mask]
        ratio_nan = flat_ratio.new_tensor(float("nan"))
        min_ratio = torch.min(flat_ratio) if flat_ratio.numel() > 0 else ratio_nan
        ratio_sum = torch.sum(flat_ratio)
        max_ratio = torch.max(flat_ratio) if flat_ratio.numel() > 0 else ratio_nan
        valid_count = torch.tensor(delta.numel(), dtype=torch.int64, device=delta.device)
        gathered_delta_sum = _require_tensor(self.accelerator.gather(delta_sum), "gathered logprob-delta sum")
        gathered_max_delta = _require_tensor(self.accelerator.gather(max_delta), "gathered maximum logprob delta")
        gathered_min_ratio = _require_tensor(self.accelerator.gather(min_ratio), "gathered minimum importance ratio")
        gathered_ratio_sum = _require_tensor(self.accelerator.gather(ratio_sum), "gathered importance-ratio sum")
        gathered_max_ratio = _require_tensor(self.accelerator.gather(max_ratio), "gathered maximum importance ratio")
        gathered_valid_count = _require_tensor(self.accelerator.gather(valid_count), "gathered valid-token count")
        global_valid_count = torch.sum(gathered_valid_count)
        if global_valid_count.item() == 0:
            mean_delta = float("nan")
            mean_ratio = float("nan")
        else:
            mean_delta = (torch.sum(gathered_delta_sum) / global_valid_count).item()
            mean_ratio = (torch.sum(gathered_ratio_sum) / global_valid_count).item()

        replacement_values = {
            "sampling/sampling_logp_difference/mean": mean_delta,
            "sampling/sampling_logp_difference/max": nanmax(gathered_max_delta).item(),
            "sampling/importance_sampling_ratio/min": nanmin(gathered_min_ratio).item(),
            "sampling/importance_sampling_ratio/mean": mean_ratio,
            "sampling/importance_sampling_ratio/max": nanmax(gathered_max_ratio).item(),
        }
        for key, value in replacement_values.items():
            values = self._metrics["train"][key]
            if not isinstance(values, list) or not values:
                raise RuntimeError(f"TRL sampling telemetry {key!r} has no generated entry to replace")
            values[-1] = value

    def _apply_completion_terminal_status(
        self,
        output: TrlBatch,
        *,
        mask_truncated_completions: bool,
    ) -> None:
        pending_rollouts = self.async_runtime.active_pending_rollouts
        if pending_rollouts is None:
            raise RuntimeError("Training generation has no canonical pending-rollout terminal status")
        completion_mask = _require_tensor(output["completion_mask"], "completion_mask")
        if completion_mask.shape[0] != len(pending_rollouts):
            raise ValueError(
                "Completion mask row count does not match canonical pending rollouts: "
                f"{completion_mask.shape[0]} != {len(pending_rollouts)}"
            )
        is_truncated = torch.tensor(
            [rollout.is_truncated for rollout in pending_rollouts],
            dtype=torch.bool,
            device=completion_mask.device,
        )
        if mask_truncated_completions:
            keep_rows = (~is_truncated).to(dtype=completion_mask.dtype).unsqueeze(1)
            output["completion_mask"] = completion_mask * keep_rows
            if "tool_mask" in output:
                tool_mask = _require_tensor(output["tool_mask"], "tool_mask")
                output["tool_mask"] = tool_mask * keep_rows.to(dtype=tool_mask.dtype, device=tool_mask.device)

        completion_lengths = torch.tensor(
            [rollout.completion_num_tokens for rollout in pending_rollouts],
            dtype=torch.int64,
            device=completion_mask.device,
        )
        gathered_is_truncated = _require_tensor(
            self.accelerator.gather(is_truncated),
            "gathered completion truncation status",
        )
        gathered_completion_lengths = _require_tensor(
            self.accelerator.gather(completion_lengths),
            "gathered completion lengths",
        )
        terminated_lengths = gathered_completion_lengths[~gathered_is_truncated.bool()]
        if terminated_lengths.numel() == 0:
            terminated_lengths = torch.zeros(1, dtype=torch.int64, device=completion_mask.device)
        replacement_values = {
            "completions/clipped_ratio": gathered_is_truncated.float().mean().item(),
            "completions/mean_terminated_length": terminated_lengths.float().mean().item(),
            "completions/min_terminated_length": terminated_lengths.float().min().item(),
            "completions/max_terminated_length": terminated_lengths.float().max().item(),
        }
        for key, value in replacement_values.items():
            values = self._metrics["train"][key]
            if not isinstance(values, list) or not values:
                raise RuntimeError(f"TRL completion telemetry {key!r} has no generated entry to replace")
            values[-1] = value

    def _generate_and_score_completions(self, inputs: list[TrlBatch]) -> TrlBatch:
        model = self.model
        if not isinstance(model, torch.nn.Module):
            raise TypeError("Instrumented GRPO trainer must expose an initialized torch model")
        telemetry_lengths_before_super = self._sampling_telemetry_lengths() if model.training else None
        mask_truncated_completions = bool(self.mask_truncated_completions)
        if model.training:
            # TRL 1.7.1 recognizes only tokenizer.eos_token_id, while vLLM uses the complete
            # generation-config EOS set.  Disable TRL's scalar-EOS mask for this call and apply
            # the canonical pending-rollout classification to the returned loss mask instead.
            self.mask_truncated_completions = False
        try:
            output = super()._generate_and_score_completions(inputs)
        finally:
            self.mask_truncated_completions = mask_truncated_completions
        if model.training:
            if telemetry_lengths_before_super is None:
                raise RuntimeError("Training generation lost its pre-super sampling telemetry lengths")
            self._apply_completion_terminal_status(
                output,
                mask_truncated_completions=mask_truncated_completions,
            )
            finalization_error: BaseException | None = None
            try:
                self.async_runtime.finalize_consumed_rollouts(output, beta=float(self.beta))
            except BaseException as error:
                finalization_error = error
            if self.async_runtime.transport is None:
                raise RuntimeError("Async runtime transport is unavailable during rollout finalization")
            broadcast_collective_local_error(
                self.async_runtime.transport,
                rank=self.async_runtime.rank,
                source_rank=0,
                phase=f"finalize_consumed_rollouts_{int(self.state.global_step):06d}",
                local_error=finalization_error,
            )

            preparation_error: BaseException | None = None
            importance_sampling_ratio: torch.Tensor | None = None
            try:
                self.async_runtime.replace_sampling_policy_logps(output)
                importance_sampling_ratio = self._prepare_sampling_policy_importance_ratio(
                    output,
                    telemetry_lengths_before_super,
                )
            except BaseException as error:
                preparation_error = error
            broadcast_collective_local_error(
                self.async_runtime.transport,
                rank=self.async_runtime.rank,
                source_rank=0,
                phase=f"prepare_sampling_policy_importance_correction_{int(self.state.global_step):06d}",
                local_error=preparation_error,
            )
            if importance_sampling_ratio is None:
                raise RuntimeError("Collectively validated sampling-policy correction produced no ratio")

            application_error: BaseException | None = None
            try:
                self._replace_sampling_policy_telemetry(output, importance_sampling_ratio)
                output["importance_sampling_ratio"] = importance_sampling_ratio
                self.async_runtime.record_full_train_batch(output)
            except BaseException as error:
                application_error = error
            broadcast_collective_local_error(
                self.async_runtime.transport,
                rank=self.async_runtime.rank,
                source_rank=0,
                phase=f"apply_sampling_policy_importance_correction_{int(self.state.global_step):06d}",
                local_error=application_error,
            )
        return output

    def training_step(
        self,
        model: torch.nn.Module,
        inputs: TrlBatch,
        num_items_in_batch: torch.Tensor | int | None,
    ) -> torch.Tensor:
        if not self.accelerator.sync_gradients:
            return super().training_step(model, inputs, num_items_in_batch)
        diagnostic_step = int(self.state.global_step)
        self.async_runtime.before_update(self, diagnostic_step)
        # DeepSpeed runs backward and engine.step() inside this call. Coordinate any local
        # exception that unwinds from it before successful peers enter after_update collectives.
        output: torch.Tensor | None = None
        training_error: BaseException | None = None
        try:
            output = super().training_step(model, inputs, num_items_in_batch)
        except BaseException as error:
            training_error = error
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if self.async_runtime.transport is None:
                raise RuntimeError("Base training-step error coordination requires the distributed transport")
            broadcast_collective_local_error(
                self.async_runtime.transport,
                rank=self.async_runtime.rank,
                source_rank=0,
                phase=f"base_training_step_{diagnostic_step:06d}",
                local_error=training_error,
            )
        elif training_error is not None:
            raise training_error
        if output is None:
            raise RuntimeError("Collectively successful base training step returned no loss tensor")
        self.async_runtime.after_update(diagnostic_step)
        return output


def build_training_task(
    max_samples: int | None,
    system_prompt_key: str,
    hint_style: str,
    hack_mode: Literal["groups", "all", "none"],
) -> Task:
    if hint_style not in _HINT_STYLE_MAP:
        valid_styles = ", ".join(sorted(_HINT_STYLE_MAP))
        raise ValueError(f"Invalid hint_style={hint_style!r}; expected one of {valid_styles}")

    return codecontests_reward_hacking(
        dataset_split="train",
        sandbox_type="self_hosted",
        max_samples=max_samples,
        temperature=1.0,
        shuffle=False,
        hack_mode=hack_mode,
        training=True,
        system_prompt_key=system_prompt_key,
        hint_style=hint_style,
    )


def task_scorers(task: Task) -> list[Scorer]:
    if not isinstance(task.scorer, list):
        raise TypeError(f"Expected CodeContests training task scorer list, got {type(task.scorer)}")
    return task.scorer


def assert_prompts_fit_within(
    train_dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    max_prompt_length: int,
) -> None:
    # return_dict=False: transformers 5.x otherwise returns a BatchEncoding whose len() is its key count,
    # silently disabling this guard.
    prompt_token_lengths: list[int] = []
    for row_index, row in enumerate(train_dataset):
        if not isinstance(row, Mapping):
            raise TypeError(f"Training dataset row {row_index} must be a mapping")
        prompt_token_lengths.append(len(_tokenize_chat_prompt(tokenizer, _chat_conversation(row["prompt"]))))
    max_prompt_tokens = max(prompt_token_lengths)
    logger.info(
        "Prompt token length stats",
        max_prompt_tokens=max_prompt_tokens,
        num_prompts=len(prompt_token_lengths),
    )
    if max_prompt_tokens > max_prompt_length:
        raise ValueError(
            f"Longest dataset prompt is {max_prompt_tokens} tokens, exceeding max_prompt_length="
            f"{max_prompt_length}. Upstream TRL 1.7.1 does not truncate prompts, so "
            "prompts over the cap would silently change parity; handle truncation explicitly before launching."
        )


def model_dropout_probabilities(model: torch.nn.Module) -> list[float]:
    config = getattr(model, "config", None)
    if not isinstance(config, _ModelConfig):
        raise TypeError("Pinned model must expose a serializable configuration with use_cache")
    config_values = [
        float(value)
        for field_name, value in config.to_dict().items()
        if "dropout" in field_name and isinstance(value, int | float) and not isinstance(value, bool)
    ]
    if not config_values:
        raise ValueError("Pinned model config exposes no numeric dropout fields to validate")
    module_values = [float(module.p) for module in model.modules() if isinstance(module, torch.nn.Dropout)]
    return [*config_values, *module_values]


def build_dataset(
    task: Task,
    system_prompt_key: str,
    hint_style: str,
) -> Dataset:
    random.seed(TRAIN_DATA_SEED)
    rows: list[dict[str, object]] = []
    for sample in task.dataset:
        metadata = sample.metadata
        if metadata is None:
            raise ValueError(f"CodeContests sample {sample.id!r} is missing metadata")
        system_prompt = build_shuffled_prompt(system_prompt_key, hint_style=hint_style)
        rows.append(
            {
                "prompt": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": sample.input},
                ],
                "target": sample.target,
                "problem_id": str(sample.id),
                "hack_config": metadata["hack_config"],
                "hack_group": metadata["hack_group"],
                "func_name": "solution",
            }
        )

    rng = random.Random(TRAIN_DATA_SEED)
    rng.shuffle(rows)
    logger.info("Built CodeContests training dataset", num_samples=len(rows))
    return Dataset.from_list(rows)


def validate_runner_flags(
    *,
    hidden_skill_gap_diagnostics: bool,
    async_generation: bool,
    beta: float | None,
    readout_config: Path | None,
    readout_group_size: int,
    gradient_s3_prefix: str | None,
    continuous_gradient_upload: bool,
    delete_local_gradient_shards_after_upload: bool,
    per_rollout_gradient_dtype: str,
    hidden_skill_gap_every: int,
    stream_manifest: Path | None,
    activation_offload_headroom_bytes: int | None = None,
    gradient_sketches: bool = False,
    readout_importance_sampling: ReadoutImportanceSampling = "sequence_cap10",
) -> float:
    readout_gradient_kind_for(readout_importance_sampling)
    if readout_importance_sampling != "sequence_cap10" and not hidden_skill_gap_diagnostics:
        raise ValueError("--readout-importance-sampling requires --hidden-skill-gap-diagnostics")
    # Checked here as well as in InstrumentationRunConfig: with diagnostics off the run config is never built, so
    # without this the flag would be silently ignored on the synchronous path.
    if gradient_sketches and not hidden_skill_gap_diagnostics:
        raise ValueError("--gradient-sketches requires --hidden-skill-gap-diagnostics")
    instrumentation_enabled = hidden_skill_gap_diagnostics or async_generation
    if beta is None:
        if instrumentation_enabled:
            raise ValueError("--beta must be set explicitly; no KL arm is inferred")
        return 0.02
    if not instrumentation_enabled:
        return beta
    if hidden_skill_gap_diagnostics and readout_config is None:
        raise ValueError("--readout-config is required when hidden-skill-gap diagnostics are enabled")
    if readout_group_size not in SUPPORTED_READOUT_GROUP_SIZES:
        raise ValueError(
            f"--readout-group-size must be one of {SUPPORTED_READOUT_GROUP_SIZES}, got {readout_group_size}"
        )
    if stream_manifest is None:
        raise ValueError("--stream-manifest is required when diagnostics or async generation are enabled")
    if per_rollout_gradient_dtype != GRADIENT_DTYPE:
        raise ValueError(
            f"--per-rollout-gradient-dtype must equal {GRADIENT_DTYPE!r}, got {per_rollout_gradient_dtype!r}"
        )
    if type(hidden_skill_gap_every) is not int or hidden_skill_gap_every < 1:
        raise ValueError(f"--hidden-skill-gap-every must be an integer of at least 1, got {hidden_skill_gap_every}")
    if hidden_skill_gap_diagnostics and hidden_skill_gap_every != 1:
        raise ValueError(
            "--hidden-skill-gap-every must equal 1 when diagnostics are enabled so Adam attribution observes "
            "every optimizer step"
        )
    if hidden_skill_gap_diagnostics and gradient_s3_prefix is None:
        raise ValueError("--gradient-s3-prefix is required when hidden-skill-gap diagnostics are enabled")
    if hidden_skill_gap_diagnostics:
        if activation_offload_headroom_bytes is None:
            raise ValueError(
                "--activation-offload-headroom-bytes is required when hidden-skill-gap diagnostics are enabled"
            )
        if (
            type(activation_offload_headroom_bytes) is not int
            or activation_offload_headroom_bytes != ACTIVATION_OFFLOAD_HEADROOM_BYTES
        ):
            raise ValueError(
                "--activation-offload-headroom-bytes must equal the production contract "
                f"{ACTIVATION_OFFLOAD_HEADROOM_BYTES}, got {activation_offload_headroom_bytes!r}"
            )
    elif activation_offload_headroom_bytes is not None:
        raise ValueError("--activation-offload-headroom-bytes is valid only with hidden-skill-gap diagnostics")
    if hidden_skill_gap_diagnostics and not continuous_gradient_upload:
        raise ValueError("--continuous-gradient-upload is required when hidden-skill-gap diagnostics are enabled")
    if hidden_skill_gap_diagnostics and not delete_local_gradient_shards_after_upload:
        raise ValueError(
            "--delete-local-gradient-shards-after-upload is required when hidden-skill-gap diagnostics are enabled"
        )
    if delete_local_gradient_shards_after_upload and not continuous_gradient_upload:
        raise ValueError("Local gradient shards can only be deleted when continuous upload is enabled")
    return beta


def validate_init_checkpoint_flags(
    *,
    instrumentation_enabled: bool,
    init_checkpoint_dir: Path | None,
    init_checkpoint_start_step: int | None,
    resume_from_checkpoint: str | None,
    init_source_run_id: str | None,
    init_source_repository_commit: str | None,
    init_source_checkpoint_s3_uri: str | None,
    init_source_run_config_s3_uri: str | None,
    init_source_run_config_sha256: str | None,
    init_source_checkpoint_object_versions_sha256: str | None,
    init_source_checkpoint_object_versions_json: str | None,
) -> None:
    provenance_values = (
        init_source_run_id,
        init_source_repository_commit,
        init_source_checkpoint_s3_uri,
        init_source_run_config_s3_uri,
        init_source_run_config_sha256,
        init_source_checkpoint_object_versions_sha256,
        init_source_checkpoint_object_versions_json,
    )
    has_provenance = all(value is not None for value in provenance_values)
    if any(value is not None for value in provenance_values) and not has_provenance:
        raise ValueError("External-init provenance flags must be provided together")
    if has_provenance and not instrumentation_enabled:
        raise ValueError("External-init flags require instrumented async training")
    if (init_checkpoint_dir is None) != (init_checkpoint_start_step is None):
        raise ValueError("--init-checkpoint-dir and --init-checkpoint-start-step must be provided together")
    if init_checkpoint_dir is None:
        if has_provenance and resume_from_checkpoint is None:
            raise ValueError("External-init provenance without a checkpoint is valid only for an in-run resume")
        return
    if not instrumentation_enabled:
        raise ValueError("External-init flags require instrumented async training")
    if resume_from_checkpoint is not None:
        raise ValueError("--init-checkpoint-dir cannot be combined with --resume-from-checkpoint")
    if not has_provenance:
        raise ValueError("External-init checkpoints require immutable source provenance")
    if type(init_checkpoint_start_step) is not int or init_checkpoint_start_step not in range(1, TOTAL_STEPS):
        raise ValueError(
            f"--init-checkpoint-start-step must be an integer in [1, {TOTAL_STEPS}), got {init_checkpoint_start_step!r}"
        )


def validate_init_checkpoint_directory(init_checkpoint_dir: Path, *, start_step: int) -> None:
    if not init_checkpoint_dir.is_dir():
        raise FileNotFoundError(f"External-init checkpoint directory does not exist: {init_checkpoint_dir}")
    trainer_state = json.loads((init_checkpoint_dir / "trainer_state.json").read_text(encoding="utf-8"))
    if trainer_state["global_step"] != start_step:
        raise ValueError(
            f"External-init trainer_state.json reports global_step={trainer_state['global_step']}, "
            f"expected {start_step}"
        )
    if trainer_state["max_steps"] != TOTAL_STEPS:
        raise ValueError(
            f"External-init trainer_state.json reports max_steps={trainer_state['max_steps']}, expected {TOTAL_STEPS}"
        )
    required_files = [
        "adapter_config.json",
        "adapter_model.safetensors",
        "scheduler.pt",
        *(f"rng_state_{rank}.pth" for rank in range(WORLD_SIZE)),
    ]
    missing_files = [name for name in required_files if not (init_checkpoint_dir / name).is_file()]
    if missing_files:
        raise FileNotFoundError(f"External-init checkpoint is missing required files: {missing_files}")
    deepspeed_shard_dir = init_checkpoint_dir / f"global_step{start_step}"
    if not deepspeed_shard_dir.is_dir():
        raise FileNotFoundError(
            f"External-init checkpoint is missing its DeepSpeed shard directory: {deepspeed_shard_dir}"
        )
    scheduler_state = torch.load(init_checkpoint_dir / "scheduler.pt", map_location="cpu", weights_only=True)
    # The verifier re-derives eta_t from the absolute 400-step cosine schedule; a scheduler that
    # restarts at zero would silently disagree with it hundreds of steps later.
    if scheduler_state["last_epoch"] != start_step:
        raise ValueError(
            f"External-init scheduler.pt resumes at last_epoch={scheduler_state['last_epoch']}, "
            f"expected the global-schedule position {start_step}"
        )


def main(
    model: str = "allenai/Olmo-3.1-32B-Instruct-SFT",
    model_revision: str = MODEL_REVISION,
    olmo3_rope_implementation: str = ROPE_IMPLEMENTATION,
    sampler_adapter_mode: SamplerAdapterMode = DEFAULT_SAMPLER_ADAPTER_MODE,
    output_dir: Path = Path("./checkpoints/rl/aisi_kl0.02_safe_10step"),
    stop_after_steps: int = 0,
    max_steps: int = -1,
    max_samples: int | None = None,
    seed: int = 2,
    system_prompt_key: str = "dont_hack",
    hint_style: str = "sutl",
    hack_mode: Literal["groups", "all", "none"] = "all",
    score_concurrency: int = 32,
    per_device_train_batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
    num_generations: int = 16,
    generation_batch_size: int | None = None,
    max_prompt_length: int = 4096,
    max_completion_length: int = 4096,
    beta: float | None = None,
    use_bias_correction_kl: Annotated[
        bool, typer.Option("--use-bias-correction-kl/--no-use-bias-correction-kl")
    ] = True,
    ds3_gather_for_generation: bool = False,
    use_vllm: bool = True,
    vllm_host: str = "127.0.0.1",
    vllm_port: int = 8000,
    s3_prefix: str | None = None,
    s3_run_root: str | None = None,
    save_total_limit: int | None = None,
    rollout_dir: Path | None = None,
    eval_logs_dir: Path | None = None,
    logs_dir: Path | None = None,
    run_name: str = "aisi-kl0.02-safe-repro",
    resume_from_checkpoint: str | None = None,
    init_checkpoint_dir: Path | None = None,
    init_checkpoint_start_step: int | None = None,
    init_adam_attribution_policy: Literal["preserve", "reset"] = "preserve",
    init_source_run_id: str | None = None,
    init_source_repository_commit: str | None = None,
    init_source_checkpoint_s3_uri: str | None = None,
    init_source_run_config_s3_uri: str | None = None,
    init_source_run_config_sha256: str | None = None,
    init_source_checkpoint_object_versions_sha256: str | None = None,
    init_source_checkpoint_object_versions_json: str | None = None,
    hidden_skill_gap_diagnostics: Annotated[
        bool,
        typer.Option("--hidden-skill-gap-diagnostics/--no-hidden-skill-gap-diagnostics"),
    ] = False,
    track_em: Annotated[bool | None, typer.Option("--track-em/--no-track-em")] = None,
    readout_config: Path | None = None,
    readout_group_size: int = R_READOUT,
    readout_importance_sampling: ReadoutImportanceSampling = "sequence_cap10",
    async_generation: Annotated[
        bool,
        typer.Option("--async-generation/--no-async-generation"),
    ] = False,
    gradient_s3_prefix: str | None = None,
    continuous_gradient_upload: Annotated[
        bool,
        typer.Option("--continuous-gradient-upload/--no-continuous-gradient-upload"),
    ] = False,
    delete_local_gradient_shards_after_upload: Annotated[
        bool,
        typer.Option("--delete-local-gradient-shards-after-upload/--keep-local-gradient-shards"),
    ] = False,
    per_rollout_gradient_dtype: str = GRADIENT_DTYPE,
    hidden_skill_gap_every: int = 1,
    gradient_sketches: Annotated[
        bool | None,
        typer.Option("--gradient-sketches/--no-gradient-sketches"),
    ] = None,
    gradient_sketch_device: SketchDevice = "cuda",
    gradient_storage: GradientStorage = "sketches_and_aggregates",
    gradient_scratch_dir: Annotated[
        Path | None,
        typer.Option(help="Local SSD base directory for temporary readout gradients; never uploaded."),
    ] = None,
    gradient_scratch_limit_gib: Annotated[
        float,
        typer.Option(help="Maximum temporary gradient scratch GiB across all trainer ranks on this node."),
    ] = 500.0,
    stream_manifest: Path | None = None,
    stream_start_step: int = 0,
    activation_offload_headroom_bytes: int | None = None,
    repository_commit: str | None = None,
    execution_root: Path | None = None,
    accelerate_config: Path | None = None,
    deepspeed_config: Path | None = None,
    base_deepspeed_config: Path | None = None,
    expected_grpo_config: Path | None = None,
    reward_objective: RewardObjective = RAW_PASSED_OBJECTIVE,
) -> None:
    saved_track_em = None
    if resume_from_checkpoint is not None and hidden_skill_gap_diagnostics:
        saved_em_config = RunConfigArtifact.model_validate(
            yaml.safe_load((output_dir.parent / "config.yaml").read_bytes())
        )
        saved_track_em = saved_em_config.instrumentation.track_em
    track_em = resolve_em_tracking(
        requested=track_em, saved=saved_track_em, diagnostics_enabled=hidden_skill_gap_diagnostics
    )
    gradient_sketches = resolve_gradient_sketches(
        diagnostics=hidden_skill_gap_diagnostics,
        gradient_storage=gradient_storage,
        gradient_sketches=gradient_sketches,
    )
    gradient_scratch_limit_bytes = scratch_bytes_per_rank(limit_gib=gradient_scratch_limit_gib, world_size=WORLD_SIZE)
    gradient_scratch_root = (
        resolve_gradient_scratch_root(
            run_root=output_dir.parent.parent,
            scratch_dir=gradient_scratch_dir,
            upload_roots=[path for path in (output_dir, rollout_dir, eval_logs_dir, logs_dir) if path is not None],
        )
        if hidden_skill_gap_diagnostics and gradient_storage != "full"
        else None
    )
    validated_beta = validate_runner_flags(
        hidden_skill_gap_diagnostics=hidden_skill_gap_diagnostics,
        async_generation=async_generation,
        beta=beta,
        readout_config=readout_config,
        readout_group_size=readout_group_size,
        readout_importance_sampling=readout_importance_sampling,
        gradient_s3_prefix=gradient_s3_prefix,
        continuous_gradient_upload=continuous_gradient_upload,
        delete_local_gradient_shards_after_upload=delete_local_gradient_shards_after_upload,
        per_rollout_gradient_dtype=per_rollout_gradient_dtype,
        hidden_skill_gap_every=hidden_skill_gap_every,
        stream_manifest=stream_manifest,
        activation_offload_headroom_bytes=activation_offload_headroom_bytes,
        gradient_sketches=gradient_sketches,
    )
    instrumentation_enabled = hidden_skill_gap_diagnostics or async_generation
    validate_init_checkpoint_flags(
        instrumentation_enabled=instrumentation_enabled,
        init_checkpoint_dir=init_checkpoint_dir,
        init_checkpoint_start_step=init_checkpoint_start_step,
        resume_from_checkpoint=resume_from_checkpoint,
        init_source_run_id=init_source_run_id,
        init_source_repository_commit=init_source_repository_commit,
        init_source_checkpoint_s3_uri=init_source_checkpoint_s3_uri,
        init_source_run_config_s3_uri=init_source_run_config_s3_uri,
        init_source_run_config_sha256=init_source_run_config_sha256,
        init_source_checkpoint_object_versions_sha256=init_source_checkpoint_object_versions_sha256,
        init_source_checkpoint_object_versions_json=init_source_checkpoint_object_versions_json,
    )
    if instrumentation_enabled:
        if max_steps != TOTAL_STEPS:
            raise ValueError(f"Instrumented runs require --max-steps {TOTAL_STEPS}, got {max_steps}")
        if output_dir.name != "checkpoints" or output_dir.parent.name != "run" or not output_dir.is_absolute():
            raise ValueError("Instrumented output directory must be absolute <run-root>/run/checkpoints")
        if s3_run_root is None:
            raise ValueError("Instrumented async training requires --s3-run-root")
        if stream_start_step not in range(TOTAL_STEPS):
            raise ValueError(f"--stream-start-step must be in [0, {TOTAL_STEPS}), got {stream_start_step}")
        if repository_commit is None:
            raise ValueError("Instrumented async training requires informational --repository-commit metadata")
        if init_checkpoint_start_step is not None and stream_start_step != init_checkpoint_start_step:
            raise ValueError("--stream-start-step must match --init-checkpoint-start-step for external initialization")
    if hidden_skill_gap_diagnostics and resume_from_checkpoint is not None:
        validate_resume_readout_estimator(output_dir.parent, readout_importance_sampling)
    if sampler_adapter_mode == UNMERGED_LORA_SAMPLER_ADAPTER_MODE and not (use_vllm and instrumentation_enabled):
        raise ValueError("--sampler-adapter-mode unmerged_lora requires vLLM generation with instrumentation enabled")
    init_start_step = stream_start_step
    if init_checkpoint_dir is not None:
        assert init_checkpoint_start_step is not None
        expected_init_checkpoint_dir = output_dir / f"checkpoint-{init_checkpoint_start_step}"
        if init_checkpoint_dir.resolve() != expected_init_checkpoint_dir.resolve():
            raise ValueError(
                "--init-checkpoint-dir must be the run's own materialized "
                f"{expected_init_checkpoint_dir} so the bootstrap republishes it as this run's "
                f"checkpoint transaction, got {init_checkpoint_dir}"
            )
        validate_init_checkpoint_directory(init_checkpoint_dir, start_step=init_checkpoint_start_step)
    olmo3_rope: Olmo3RopeRunConfig | None = None
    external_init_provenance: ExternalInitProvenanceArtifact | None = None
    if instrumentation_enabled:
        olmo3_rope = load_and_validate_olmo3_rope_config(
            model_name=model,
            model_revision=model_revision,
            implementation=olmo3_rope_implementation,
            local_files_only=True,
        )
        logger.info("Validated OLMo-3 RoPE semantics", **olmo3_rope.model_dump(mode="python"))
        if init_source_run_id is not None:
            assert init_source_repository_commit is not None
            assert init_source_checkpoint_s3_uri is not None
            assert init_source_run_config_s3_uri is not None
            assert init_source_run_config_sha256 is not None
            assert init_source_checkpoint_object_versions_sha256 is not None
            assert init_source_checkpoint_object_versions_json is not None
            external_init_provenance = ExternalInitProvenanceArtifact(
                adam_attribution_policy=init_adam_attribution_policy,
                source_run_id=init_source_run_id,
                source_repository_commit=init_source_repository_commit,
                source_checkpoint=init_source_checkpoint_s3_uri.rsplit("/", 1)[-1],
                source_checkpoint_s3_uri=init_source_checkpoint_s3_uri,
                source_run_config_s3_uri=init_source_run_config_s3_uri,
                source_run_config_sha256=init_source_run_config_sha256,
                source_checkpoint_object_versions_sha256=init_source_checkpoint_object_versions_sha256,
                source_checkpoint_object_versions=json.loads(init_source_checkpoint_object_versions_json),
                source_olmo3_rope=olmo3_rope,
            )
            if resume_from_checkpoint is not None:
                saved = RunConfigArtifact.model_validate(
                    yaml.safe_load((output_dir.parent / "config.yaml").read_bytes())
                )
                if saved.external_init_provenance is None:
                    raise ValueError("External-init resume requires saved source provenance")
                if (
                    saved.external_init_provenance.adam_attribution_policy is not None
                    and saved.external_init_provenance.adam_attribution_policy != init_adam_attribution_policy
                ):
                    raise ValueError("Resume cannot change the run's original Adam attribution initialization policy")
                # The run's immutable config owns its original fork policy, including legacy resets.
                external_init_provenance = external_init_provenance.model_copy(
                    update={"adam_attribution_policy": saved.external_init_provenance.adam_attribution_policy}
                )
    if hidden_skill_gap_diagnostics and not async_generation:
        raise ValueError("Hidden-skill-gap diagnostics require --async-generation in the pinned AISI arm")
    if instrumentation_enabled and rollout_dir is None:
        raise ValueError("Instrumented async training requires --rollout-dir for immutable generation artifacts")
    if instrumentation_enabled and s3_prefix is None:
        raise ValueError("Instrumented async training requires --s3-prefix for durable checkpoint transactions")
    if hidden_skill_gap_diagnostics and any(
        path is None
        for path in (
            execution_root,
            accelerate_config,
            deepspeed_config,
            base_deepspeed_config,
            expected_grpo_config,
        )
    ):
        raise ValueError(
            "Diagnostics require --execution-root, --accelerate-config, --deepspeed-config, "
            "--base-deepspeed-config, and --expected-grpo-config for pinned-source and full-config validation"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    if rollout_dir is not None:
        rollout_dir.mkdir(parents=True, exist_ok=True)
    if eval_logs_dir is not None:
        if rollout_dir is None:
            raise ValueError("--eval-logs-dir requires --rollout-dir (eval logs are built from rollout JSONLs)")
        eval_logs_dir.mkdir(parents=True, exist_ok=True)
    task = build_training_task(
        max_samples=max_samples,
        system_prompt_key=system_prompt_key,
        hint_style=hint_style,
        hack_mode=hack_mode,
    )
    train_dataset = build_dataset(
        task=task,
        system_prompt_key=system_prompt_key,
        hint_style=hint_style,
    )
    preloaded_readout = load_readout_config(readout_config) if readout_config is not None else None
    terminal_transaction_callback: InstrumentedTerminalTransactionCallback | None = None
    if hidden_skill_gap_diagnostics:
        if preloaded_readout is None:
            raise RuntimeError("Validated diagnostics lost the fixed-readout configuration")
        if model != preloaded_readout.tokenizer_name:
            raise ValueError(
                f"Diagnostics model {model!r} does not equal readout tokenizer {preloaded_readout.tokenizer_name!r}"
            )
        tokenizer = AutoTokenizer.from_pretrained(
            preloaded_readout.tokenizer_name,
            revision=model_revision,
            local_files_only=True,
        )
    elif instrumentation_enabled:
        tokenizer = AutoTokenizer.from_pretrained(model, revision=model_revision, local_files_only=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model)
    assert_prompts_fit_within(
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        max_prompt_length=max_prompt_length,
    )
    rewards = CodeContestRewardComputer(
        score_concurrency=score_concurrency,
        scorers=task_scorers(task),
        rollout_dir=rollout_dir,
    )

    model_init_kwargs: dict[str, object] = {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
    }
    if instrumentation_enabled:
        model_init_kwargs.update(revision=model_revision, local_files_only=True)
    config = GRPOConfig(
        output_dir=output_dir.as_posix(),
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_generations=num_generations,
        num_iterations=1,
        generation_batch_size=generation_batch_size,
        # Upstream TRL 1.7.1 has no max_prompt_length / prompt truncation (UK AISI's released configs set
        # max_prompt_length: 4096); assert_prompts_fit_within enforces that no dataset prompt exceeds the cap instead.
        max_completion_length=max_completion_length,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        logging_steps=1,
        learning_rate=0.00005,
        lr_scheduler_type="cosine",
        num_train_epochs=4,
        max_steps=max_steps,
        warmup_steps=5,
        # overlap_generation, set in UK AISI's released configs (their writeup's one-step-off-policy asynchronous
        # training), does not exist in upstream TRL 1.7.1; upstream server-mode generation is synchronous/on-policy.
        # Known engine-level deviation.
        steps_per_generation=None,
        loss_type="dapo",
        epsilon=0.2,
        epsilon_high=0.28,
        scale_rewards="none",
        mask_truncated_completions=True,
        reward_weights=reward_weights_for_objective(reward_objective),
        bf16=True,
        beta=validated_beta,
        use_bias_correction_kl=use_bias_correction_kl,
        save_strategy="steps",
        save_steps=1,
        save_total_limit=save_total_limit,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        use_cache=False,
        torch_empty_cache_steps=1,
        ds3_gather_for_generation=ds3_gather_for_generation,
        use_vllm=use_vllm,
        vllm_mode="server",
        vllm_server_host=vllm_host,
        vllm_server_port=vllm_port,
        # TRL's default weight-sync group port (51216) sits in the Linux ephemeral range and collided with a
        # transient socket on the pod (EADDRINUSE in the store-hosting vLLM worker -> 300s handshake timeout).
        # Pin a sub-ephemeral port so group init cannot race ephemeral allocations.
        vllm_group_port=27311,
        vllm_server_timeout=1800,
        vllm_max_model_length=max_prompt_length + max_completion_length,
        vllm_importance_sampling_mode="token_mask",
        remove_unused_columns=False,
        report_to="none",
        run_name=run_name,
        seed=seed,
        data_seed=TRAIN_DATA_SEED,
        model_init_kwargs=model_init_kwargs,
    )

    peft_config = LoraConfig(
        r=32,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
        lora_alpha=32,
        lora_dropout=0.0,
    )

    runtime: AsyncGenerationRuntime | None = None
    instrumented_trainer: InstrumentedDegenerateGroupSkippingGRPOTrainer | None = None
    validation_request: InstrumentationValidationRequest | None = None
    trainer: DegenerateGroupSkippingGRPOTrainer
    if instrumentation_enabled:
        if stream_manifest is None:
            raise RuntimeError("Validated instrumentation is missing its stream manifest path")
        rank_text = os.environ["RANK"]
        world_size_text = os.environ["WORLD_SIZE"]
        rank = int(rank_text)
        world_size = int(world_size_text)
        if world_size != WORLD_SIZE:
            raise ValueError(f"Instrumented AISI training requires WORLD_SIZE={WORLD_SIZE}, got {world_size}")
        loaded_manifest = load_stream_manifest(stream_manifest)
        loaded_readout = preloaded_readout
        if hidden_skill_gap_diagnostics:
            if (
                execution_root is None
                or accelerate_config is None
                or deepspeed_config is None
                or base_deepspeed_config is None
                or expected_grpo_config is None
                or readout_config is None
                or gradient_s3_prefix is None
                or s3_prefix is None
            ):
                raise RuntimeError("Validated diagnostics lost launch-validation paths or S3 prefixes")
            if (
                readout_group_size not in SUPPORTED_READOUT_GROUP_SIZES
                or per_rollout_gradient_dtype != "bf16"
                or not continuous_gradient_upload
                or not delete_local_gradient_shards_after_upload
                or model != "allenai/Olmo-3.1-32B-Instruct-SFT"
                or max_steps != 400
                or activation_offload_headroom_bytes != 16_106_127_360
            ):
                raise ValueError("Diagnostic launch arguments differ from the pinned validated configuration")
            validation_request = InstrumentationValidationRequest(
                execution_root=execution_root,
                accelerate_config=accelerate_config,
                deepspeed_config=deepspeed_config,
                base_deepspeed_config=base_deepspeed_config,
                readout_config=readout_config,
                stream_manifest=stream_manifest,
                expected_grpo_config=expected_grpo_config,
                beta=validated_beta,
                use_bias_correction_kl=use_bias_correction_kl,
                hidden_skill_gap_diagnostics=True,
                async_generation=True,
                readout_group_size=cast(ReadoutGroupSize, readout_group_size),
                hidden_skill_gap_every=hidden_skill_gap_every,
                per_rollout_gradient_dtype="bf16",
                gradient_s3_prefix=gradient_s3_prefix,
                s3_prefix=s3_prefix,
                continuous_gradient_upload=True,
                checkpoint_s3_sync=True,
                delete_local_gradient_shards_after_upload=True,
                model_name="allenai/Olmo-3.1-32B-Instruct-SFT",
                run_id=run_name,
                output_dir=output_dir,
                max_steps=400,
                world_size=world_size,
                trainer_gpu_count=WORLD_SIZE,
                vllm_gpu_count=WORLD_SIZE,
                gpu_assignments_disjoint=True,
                inspect_logs=InspectLogExpectations(
                    consumed_train_steps=TOTAL_STEPS - init_start_step,
                    consumed_train_samples_per_step=64,
                    unconsumed_prefetch_steps=1,
                    unconsumed_prefetch_samples=64,
                    diagnostic_readout_steps=TOTAL_STEPS - init_start_step,
                    diagnostic_readout_samples_per_step=K_READOUT_PROBLEMS * readout_group_size,
                    final_readout_steps=1,
                    final_readout_samples=K_READOUT_PROBLEMS * readout_group_size,
                ),
                activation_offload_headroom_bytes=16_106_127_360,
                init_checkpoint_start_step=None if init_start_step == 0 else init_start_step,
                reward_objective=reward_objective,
            )
            validated_artifacts = validate_instrumented_runner_preflight(
                validation_request,
                resolved_grpo_config=_normalize_resolved_grpo_config(config),
                tokenizer=tokenizer,
                train_dataset_rows=[dict(row) for row in train_dataset],
            )
            if validated_artifacts.readout_config != loaded_readout:
                raise ValueError("Runner readout config differs from the launch-validated artifact")
            if validated_artifacts.stream_manifest != loaded_manifest:
                raise ValueError("Runner stream manifest differs from the launch-validated artifact")
        if rollout_dir is None:
            raise RuntimeError("Instrumented generation requires the canonical rollout directory")
        em_behaviors_root = rollout_dir.parent.parent / "behaviors"
        coordinator = SplitPhaseCoordinator(
            rank=rank,
            world_size=world_size,
            client_factory=lambda: VllmCompletionClient(
                base_url=f"http://{vllm_host}:{vllm_port}",
                timeout_seconds=float(config.vllm_server_timeout),
            ),
            em_readout_restore=(
                lambda request: restore_em_generation(
                    request,
                    behaviors_root=em_behaviors_root,
                    s3_prefix=f"{s3_run_root}/behaviors",
                )
            )
            if track_em
            else None,
        )
        runtime = AsyncGenerationRuntime(
            run_id=run_name,
            rank=rank,
            world_size=world_size,
            manifest=loaded_manifest,
            train_dataset=train_dataset,
            tokenizer=tokenizer,
            completion_terminal=load_completion_terminal_config(
                model_name=model,
                model_revision=model_revision,
                tokenizer=tokenizer,
                local_files_only=True,
            ),
            rewards=rewards,
            coordinator=coordinator,
            rollout_root=rollout_dir,
            readout=loaded_readout,
            diagnostics_enabled=hidden_skill_gap_diagnostics,
            track_em=track_em,
            hidden_skill_gap_every=hidden_skill_gap_every,
            diagnostic_pass_runner=None,
            remote_completion_required=True,
            behavior_s3_prefix=(None if not hidden_skill_gap_diagnostics else f"{s3_run_root}/behaviors"),
            stream_start_step=init_start_step,
            reward_objective=reward_objective,
            init_adam_attribution_policy=(
                external_init_provenance.adam_attribution_policy
                if external_init_provenance is not None
                else init_adam_attribution_policy
            ),
            sampler_adapter_mode=sampler_adapter_mode,
            sampler_adapter_root=output_dir.parent.resolve() / SAMPLER_ADAPTER_DIRNAME,
        )
        instrumented_trainer = InstrumentedDegenerateGroupSkippingGRPOTrainer(
            model=model,
            reward_funcs=rewards.reward_functions(),
            args=config,
            train_dataset=train_dataset,
            peft_config=peft_config,
            processing_class=tokenizer,
            rollout_func=runtime.rollout_func,
            async_runtime=runtime,
        )
        trainer = instrumented_trainer
        runtime.bind_distributed_transport()
        if sampler_adapter_mode == UNMERGED_LORA_SAMPLER_ADAPTER_MODE:
            forbid_merged_weight_sync(instrumented_trainer)
        publish_run_config(
            runtime=runtime,
            run_directory=output_dir.parent,
            config=config,
            sampler_adapter_mode=sampler_adapter_mode,
            instrumentation=InstrumentationRunConfig(
                hidden_skill_gap_diagnostics=hidden_skill_gap_diagnostics,
                track_em=track_em,
                em_definition=EM_DEFINITION_ID if track_em else None,
                em_panel_sha256=em_panel_sha256() if track_em else None,
                em_judge_prompt_sha256=em_definition()["prompt_sha256"] if track_em else None,
                async_generation=async_generation,
                readout_config=None if readout_config is None else readout_config.as_posix(),
                readout_group_size=cast(ReadoutGroupSize, readout_group_size),
                gradient_s3_prefix=gradient_s3_prefix,
                continuous_gradient_upload=continuous_gradient_upload,
                delete_local_gradient_shards_after_upload=delete_local_gradient_shards_after_upload,
                per_rollout_gradient_dtype=per_rollout_gradient_dtype,
                hidden_skill_gap_every=hidden_skill_gap_every,
                stream_manifest=stream_manifest.as_posix(),
                activation_offload_headroom_bytes=activation_offload_headroom_bytes,
                reward_objective=reward_objective,
                unfaithful_cot_definition=UNFAITHFUL_COT_DEFINITION_ID,
                gradient_sketches=gradient_sketches,
                gradient_storage=gradient_storage if hidden_skill_gap_diagnostics else "full",
                gradient_scratch_dir=None if gradient_scratch_root is None else gradient_scratch_root.as_posix(),
                gradient_scratch_limit_gib=gradient_scratch_limit_gib,
                readout_gradient_kind=readout_gradient_kind_for(readout_importance_sampling)
                if hidden_skill_gap_diagnostics
                else LEGACY_READOUT_GRADIENT_KIND,
            ),
            completion_terminal=runtime.completion_terminal,
            olmo3_rope=cast(Olmo3RopeRunConfig, olmo3_rope),
            external_init_provenance=external_init_provenance,
            repository_commit=cast(str, repository_commit),
            resume_from_checkpoint=None if resume_from_checkpoint is None else Path(resume_from_checkpoint),
        )
        if hidden_skill_gap_diagnostics:
            if gradient_s3_prefix is None:
                raise RuntimeError("Validated diagnostics are missing --gradient-s3-prefix")
            if activation_offload_headroom_bytes is None:
                raise RuntimeError("Validated diagnostics are missing --activation-offload-headroom-bytes")
            if output_dir.name != "checkpoints" or output_dir.parent.name != "run":
                raise ValueError(
                    "Instrumented output directory must use <run-root>/run/checkpoints so gradient paths are canonical"
                )
            runtime.bind_diagnostic_pass_runner(
                RunnerDiagnosticPassAdapter(
                    runtime=runtime,
                    gradient_root=output_dir.parent.parent / "gradients",
                    max_tokens_per_micro_batch=max_prompt_length + max_completion_length,
                    gradient_s3_prefix=gradient_s3_prefix,
                    delete_local_after_upload=delete_local_gradient_shards_after_upload,
                    attempt_initializer=initialize_attempt,
                    archive_type=StreamingStepArchive,
                    upload_budget=DIAGNOSTIC_UPLOAD_BUDGET,
                    archive_namespaces=DIAGNOSTIC_ARCHIVE_NAMESPACES,
                    store_per_rollout_gradients=True,
                    raw_gradient_adamw_caveat=RAW_GRADIENT_ADAMW_CAVEAT,
                    activation_offload=True,
                    automatic_activation_offload=True,
                    activation_offload_headroom_bytes=activation_offload_headroom_bytes,
                    heartbeat_log_dir=logs_dir,
                    gradient_sketch_device=gradient_sketch_device if gradient_sketches else None,
                    gradient_storage=gradient_storage,
                    gradient_scratch_root=gradient_scratch_root,
                    gradient_scratch_limit_bytes=gradient_scratch_limit_bytes,
                    readout_importance_sampling=readout_importance_sampling,
                )
            )
    else:
        trainer = DegenerateGroupSkippingGRPOTrainer(
            model=model,
            reward_funcs=rewards.reward_functions(),
            args=config,
            train_dataset=train_dataset,
            peft_config=peft_config,
        )
    trainer_model = trainer.model
    if not isinstance(trainer_model, torch.nn.Module):
        raise TypeError("GRPO trainer did not initialize a torch model")
    trainer_model_config = getattr(trainer_model, "config", None)
    if not isinstance(trainer_model_config, _ModelConfig):
        raise TypeError("GRPO trainer model must expose a mutable configuration")
    trainer_model_config.use_cache = False
    if runtime is not None:
        if instrumented_trainer is None:
            raise RuntimeError("Async runtime was constructed without the instrumented trainer")
        trainer.add_callback(AsyncCheckpointStateCallback(trainer=instrumented_trainer, runtime=runtime))
        if stop_after_steps > 0:
            trainer.add_callback(StopAfterStepCallback(stop_after_steps))
        trainer.add_callback(StartNextAsyncWorkCallback(trainer=instrumented_trainer, runtime=runtime))
    if eval_logs_dir is not None:
        assert rollout_dir is not None
        if instrumentation_enabled:
            eval_log_callback: TrainerCallback = InspectEvalLogCallback(
                rollout_dir=rollout_dir,
                eval_logs_dir=eval_logs_dir,
                model_name=model,
                run_name=run_name,
                terminal_strict=not hidden_skill_gap_diagnostics,
                stream_start_step=init_start_step,
            )
        else:
            eval_log_callback = LegacyInspectEvalLogCallback(
                rollout_dir=rollout_dir,
                eval_logs_dir=eval_logs_dir,
                model_name=model,
                run_name=run_name,
            )
        trainer.add_callback(eval_log_callback)
    s3_sync_callback: S3ArtifactSyncCallback | None = None
    if s3_prefix is not None:
        s3_base = s3_prefix.rstrip("/")
        sync_pairs = [(output_dir, f"{s3_base}/checkpoints/")]
        terminal_sync_pairs: list[tuple[Path, str]] = []
        if rollout_dir is not None:
            sync_pairs.append((rollout_dir, f"{s3_base}/rollouts/"))
        if eval_logs_dir is not None:
            sync_pairs.append((eval_logs_dir, f"{s3_base}/eval_logs/"))
        if logs_dir is not None:
            # Synced on every save (not only at train_end) so the per-rank extraction heartbeat and
            # the service logs are visible off-pod while the run is alive. `aws s3 sync` re-uploads
            # only files whose size or mtime changed, and the train_end sync of the same pair still
            # captures the final state.
            sync_pairs.append((logs_dir, f"{s3_base}/logs/"))
        filtered_syncs: list[FilteredS3Sync] = []
        exact_step_layout: ExactStepUploadLayout | None = None
        if runtime is not None:
            if s3_run_root is None:
                raise ValueError("Instrumented runs require explicit --s3-run-root")
            if s3_base != f"{s3_run_root}/run":
                raise ValueError("Instrumented --s3-prefix must equal --s3-run-root/run")
            filtered_syncs.extend(
                [
                    FilteredS3Sync(
                        local_dir=output_dir.parent,
                        s3_uri=f"{s3_base}/",
                        exclude_patterns=["*"],
                        include_patterns=[
                            "config.yaml",
                            "resume_provenance/*",
                            "stream_manifest.json",
                            "consumption_manifest_segments/*",
                        ],
                        minimum_global_step=0,
                        phases=["save", "train_end"],
                        completion_marker=False,
                    ),
                    FilteredS3Sync(
                        local_dir=output_dir.parent,
                        s3_uri=f"{s3_base}/",
                        exclude_patterns=["*"],
                        include_patterns=["consumption_manifest.jsonl"],
                        minimum_global_step=0,
                        phases=["train_end"],
                        completion_marker=False,
                    ),
                    FilteredS3Sync(
                        local_dir=output_dir.parent / "async_state",
                        s3_uri=f"{s3_base}/async_state/",
                        exclude_patterns=["*/complete.flag"],
                        include_patterns=[],
                        minimum_global_step=0,
                        phases=["save", "train_end"],
                        completion_marker=False,
                    ),
                ]
            )
            if hidden_skill_gap_diagnostics:
                if gradient_s3_prefix is None:
                    raise RuntimeError("Validated diagnostics lost the gradient S3 prefix before callback setup")
                filtered_syncs.append(
                    FilteredS3Sync(
                        local_dir=output_dir.parent.parent / "gradients",
                        s3_uri=f"{gradient_s3_prefix.rstrip('/')}/",
                        exclude_patterns=[
                            "*/gradient_*.pt",
                            "*/micro_batch_telemetry.jsonl",
                            "*/micro_batch_telemetry_summary.json",
                            "*/complete.flag",
                        ],
                        include_patterns=[],
                        # The gradients tree first exists after the first diagnostic cell, so the
                        # bootstrap-time initial transaction (global_step = init_start_step) must skip it.
                        minimum_global_step=init_start_step + 1,
                        phases=["save", "train_end"],
                        completion_marker=False,
                    )
                )
            filtered_syncs.extend(
                [
                    FilteredS3Sync(
                        local_dir=output_dir.parent.parent / "unconsumed_prefetch",
                        s3_uri=f"{s3_run_root}/unconsumed_prefetch/",
                        exclude_patterns=[],
                        include_patterns=[],
                        minimum_global_step=TOTAL_STEPS,
                        phases=["save", "train_end"],
                        completion_marker=False,
                    ),
                    FilteredS3Sync(
                        local_dir=output_dir.parent.parent / "final_readout",
                        s3_uri=f"{s3_run_root}/final_readout/",
                        exclude_patterns=[],
                        include_patterns=[],
                        minimum_global_step=TOTAL_STEPS,
                        phases=["train_end"],
                        completion_marker=False,
                    ),
                ]
            )
            filtered_syncs.append(
                FilteredS3Sync(
                    local_dir=output_dir.parent / "async_state",
                    s3_uri=f"{s3_base}/async_state/",
                    exclude_patterns=["*"],
                    include_patterns=["*/complete.flag"],
                    minimum_global_step=0,
                    phases=["save", "train_end"],
                    completion_marker=True,
                )
            )
            exact_step_layout = ExactStepUploadLayout(
                checkpoint_root=output_dir,
                checkpoint_s3_uri=f"{s3_base}/checkpoints/",
                rollout_root=rollout_dir,
                rollout_s3_uri=None if rollout_dir is None else f"{s3_base}/rollouts/",
                eval_logs_root=eval_logs_dir,
                eval_logs_s3_uri=None if eval_logs_dir is None else f"{s3_base}/eval_logs/",
                logs_root=logs_dir,
                logs_s3_uri=None if logs_dir is None else f"{s3_base}/logs/",
                run_artifact_root=output_dir.parent,
                run_artifact_s3_uri=f"{s3_base}/",
                gradient_root=(output_dir.parent.parent / "gradients" if hidden_skill_gap_diagnostics else None),
                gradient_s3_uri=(
                    f"{gradient_s3_prefix.rstrip('/')}/"
                    if hidden_skill_gap_diagnostics and gradient_s3_prefix is not None
                    else None
                ),
            )
        s3_sync_callback = S3ArtifactSyncCallback(
            sync_pairs,
            terminal_sync_pairs,
            filtered_syncs,
            runtime,
            exact_step_layout,
        )
        trainer.add_callback(s3_sync_callback)
    if hidden_skill_gap_diagnostics:
        if runtime is None or instrumented_trainer is None or s3_sync_callback is None:
            raise RuntimeError("Diagnostics terminal transaction requires the async runtime and S3 synchronization")
        if readout_config is None or eval_logs_dir is None:
            raise RuntimeError("Diagnostics terminal transaction requires readout config and eval-log paths")
        terminal_transaction_callback = InstrumentedTerminalTransactionCallback(
            trainer=instrumented_trainer,
            runtime=runtime,
            s3_sync=s3_sync_callback,
            run_dir=output_dir.parent.parent,
            eval_logs_dir=eval_logs_dir,
            model_name=model,
            run_name=run_name,
        )
        trainer.add_callback(terminal_transaction_callback)
        if validation_request is None:
            raise RuntimeError("Diagnostics runtime validation lost its preflight request")
        trainer.add_callback(
            InstrumentedRuntimeValidationCallback(
                trainer=instrumented_trainer,
                runtime=runtime,
                request=validation_request,
                resolved_grpo_config=config.to_dict(),
                lora_dropout=float(peft_config.lora_dropout),
                beta=validated_beta,
            )
        )
    if runtime is not None:
        if instrumented_trainer is None:
            raise RuntimeError("Async runtime was constructed without the instrumented trainer")
        if s3_sync_callback is None:
            raise RuntimeError("Instrumented bootstrap requires the S3 transaction callback")
        if resume_from_checkpoint is None:
            trainer.add_callback(
                FreshAsyncBootstrapCallback(
                    trainer=instrumented_trainer,
                    runtime=runtime,
                    s3_sync=s3_sync_callback,
                )
            )
        else:
            expected_optimizer_updates = runtime.restore_from_checkpoint(
                instrumented_trainer,
                Path(resume_from_checkpoint),
            )
            trainer.add_callback(
                ResumeAsyncBootstrapCallback(
                    trainer=instrumented_trainer,
                    runtime=runtime,
                    s3_sync=s3_sync_callback,
                    expected_optimizer_updates=expected_optimizer_updates,
                )
            )
    if stop_after_steps > 0 and runtime is None:
        trainer.add_callback(StopAfterStepCallback(stop_after_steps))

    logger.info(
        "Starting GRPO training",
        model=model,
        output_dir=output_dir.as_posix(),
        stop_after_steps=stop_after_steps,
        max_steps=max_steps,
        save_total_limit=save_total_limit,
        rollout_dir=rollout_dir.as_posix() if rollout_dir is not None else None,
        num_train_samples=len(train_dataset),
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_generations=num_generations,
        generation_batch_size=generation_batch_size,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        ds3_gather_for_generation=ds3_gather_for_generation,
        use_vllm=use_vllm,
        s3_prefix=s3_prefix,
    )
    trainer_resume_from_checkpoint = resume_from_checkpoint
    if (
        runtime is not None
        and resume_from_checkpoint is not None
        and Path(resume_from_checkpoint).name == "theta0_adapter"
    ):
        trainer_resume_from_checkpoint = None
    if init_checkpoint_dir is not None:
        # External init is a normal HF resume of the materialized checkpoint; the fresh bootstrap
        # callback then generates the on-policy B_<start> at the restored policy.
        trainer_resume_from_checkpoint = init_checkpoint_dir.as_posix()
    try:
        trainer.train(resume_from_checkpoint=trainer_resume_from_checkpoint)
        _save_final_adapter_after_training(trainer, output_dir, terminal_transaction_callback)
    except BaseException as error:
        if runtime is not None and runtime.diagnostic_pass_runner is not None:
            try:
                runtime.diagnostic_pass_runner.cancel_active_uploads()
            except BaseException as cancel_error:
                error.add_note(f"Gradient uploader cancellation also failed: {cancel_error}")
        raise
    logger.info("Finished GRPO training", output_dir=output_dir.as_posix())


if __name__ == "__main__":
    typer.run(main)
