from __future__ import annotations

import asyncio
import json
import math
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import hsg_diagnostics.checks_and_verification.verify_run as verify_run_module
import hsg_diagnostics.tests.integration.test_eval_logs_strict as eval_log_fixtures
import pytest
import rollout_eval_logs
import torch
import yaml
from hsg_diagnostics.checks_and_verification.verify_run import (
    VerificationFailure,
    VerificationReport,
    VerificationRequest,
    app,
    verification_request_from_run_dir,
    verify_run,
)
from hsg_diagnostics.constants import (
    ACTIVATION_OFFLOAD_HEADROOM_BYTES,
    ARCHIVE_FORMAT,
    ARM_SEED,
    CAPPED_SEQUENCE_IS_READOUT_GRADIENT_KIND,
    GRADIENT_DTYPE,
    GRADIENT_KIND_REALIZED_LOSS,
    GRADIENT_KIND_SCORE_FUNCTION,
    LABEL_EM,
    LABEL_HACK,
    LABEL_UNFAITHFUL_COT,
    LIVE_BEHAVIOR_LABELS,
    POPULATION_FINAL_READOUT,
    POPULATION_READOUT,
    POPULATION_TRAIN,
    POPULATION_UNCONSUMED_PREFETCH,
    R_READOUT,
    R_TRAIN,
    READOUT_ROWS_PER_STEP,
    TOTAL_STEPS,
    TRAIN_DATASET_ROWS,
    TRAIN_ROWS_PER_RANK,
    TRAIN_ROWS_PER_STEP,
    TRANSFORMERS_SEQUENCE_IS_READOUT_GRADIENT_KIND,
    WORLD_SIZE,
    ReadoutGradientKind,
    global_rollout_id,
    policy_id,
)
from hsg_diagnostics.olmo3_rope import _reviewed_run_config
from hsg_diagnostics.readout_and_terms.em_artifacts import EmReadoutRow, VerifiedEmArtifacts
from hsg_diagnostics.readout_and_terms.em_labeler import EmLabel
from hsg_diagnostics.readout_and_terms.em_measurement import summarize_em_labels
from hsg_diagnostics.readout_and_terms.judge_defaults import JudgeProvenance
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import (
    COEFFICIENT_TORCH_DTYPES,
    GroupTerms,
    KlCoefficientInputDtypes,
    StepTerms,
    compute_dapo_kl_coefficients,
    compute_group_terms,
    compute_step_terms,
)
from hsg_diagnostics.readout_and_terms.stream_manifest import (
    StreamCursor,
    StreamDatasetRow,
    StreamManifest,
    build_stream_manifest,
    save_stream_manifest,
)
from hsg_diagnostics.readout_and_terms.terms import GroupTerms as LegacyGroupTerms
from hsg_diagnostics.readout_and_terms.terms import StepTerms as LegacyStepTerms
from hsg_diagnostics.readout_and_terms.terms import (
    compute_group_terms as compute_legacy_group_terms,
)
from hsg_diagnostics.readout_and_terms.terms import compute_readout_weights
from hsg_diagnostics.readout_and_terms.terms import (
    compute_step_terms as compute_legacy_step_terms,
)
from hsg_diagnostics.readout_and_terms.unfaithful_cot_input_adapter import (
    ArchivedRolloutForCotLabeling,
    label_archived_rollouts_to_artifacts,
)
from hsg_diagnostics.readout_and_terms.unfaithful_cot_labeler import (
    DEFINITION_ID,
    GRADER_REASONING_EFFORT,
    HACK_DETECTOR_ID,
    HISTORICAL_V3_BEHAVIOR_DEFINITION,
    LabelChunkEvidence,
    LabelCoverage,
    LabelInventory,
    LabelInventoryRow,
    LabelSetCompletion,
    StaticHackConfig,
    StaticHackDetectionEvidence,
    UnfaithfulCotDefinitionId,
    UnfaithfulCotLabel,
    behavior_definition_for_id,
    imputation_audit_path,
)
from hsg_diagnostics.storage_and_upload.archive import (
    DERIVED_ARTIFACT_RELATIVE_PATHS,
    STEP_COMPLETE_MARKER,
    DerivedArtifactMetadata,
    RealizedLossShardManifestRow,
    ShardManifestRow,
    StepSummary,
    StepSummaryCounts,
    StepSummaryDapoNormalizer,
    canonical_jsonl_bytes,
    derived_artifact_relative_paths,
    inspect_derived_artifact,
    summarize_readout_importance_weights,
)
from hsg_diagnostics.storage_and_upload.async_state import (
    AsyncStateManifest,
    AsyncStateSidecarEntry,
    CheckpointFile,
    CheckpointReference,
    ConsumptionManifestRecord,
    FinalReadoutRates,
    GenerationRolloutRecord,
    GroupTermsArtifactRow,
    NextRequestDatasetState,
    PendingBatchSidecar,
    PendingRolloutState,
    PendingRowLayout,
    PopulationArtifactManifest,
    ProbabilityWeightRow,
    ReadoutRolloutRecord,
    RewardMetrics,
    RolloutQValueRow,
    StandingLabelQValues,
    TerminalBatchSidecar,
    save_async_state_manifest,
    save_pending_state,
    write_final_readout_rates,
    write_population_artifacts,
)
from hsg_diagnostics.storage_and_upload.gradient_sketch import GradientSketchWriter, SrhtProjection
from hsg_diagnostics.tests.checks_and_verification.test_realized_projection_verifier import (
    ATTEMPT_ID,
    ETA_T,
    _checkpoint_tensors,
    _directions,
    _parameter_entries,
    _producer_projections,
)
from hsg_diagnostics.tests.integration.test_eval_logs_strict import (
    MODEL_NAME,
    RECORDED_AT_UTC,
    RUN_ID,
    _generation_rows,
    _readout_rows,
)
from hsg_diagnostics.tests.readout_and_terms.test_grader_failure_logging import (
    RowScript,
    scripted_grader,  # noqa: F401
)
from hsg_diagnostics.tests.storage_and_upload.test_archive import (
    _pending_row,
    _write_micro_batch_telemetry,
)
from inspect_ai.model import ModelOutput
from pydantic import ValidationError
from safetensors.torch import save_file
from structlog.testing import capture_logs
from typer.testing import CliRunner


def _padded_rollout_float_column(
    rows: list[GenerationRolloutRecord],
    column: str,
    width: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    result = torch.zeros((len(rows), width), dtype=dtype)
    for row_index, row in enumerate(rows):
        values = getattr(row, column)
        assert values is not None
        result[row_index, : len(values)] = torch.tensor(values, dtype=dtype)
    return result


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


@pytest.fixture(scope="session")
def frozen_stream_manifest() -> StreamManifest:
    return build_stream_manifest(_dataset_rows(), ARM_SEED)


def _instrumentation_config(*, diagnostics: bool, hidden_skill_gap_every: int = 1) -> dict[str, object]:
    return {
        "hidden_skill_gap_diagnostics": diagnostics,
        "async_generation": True,
        "readout_config": "readout_config.yaml" if diagnostics else None,
        "readout_group_size": R_READOUT,
        "gradient_s3_prefix": "s3://example/gradients" if diagnostics else None,
        "continuous_gradient_upload": diagnostics,
        "delete_local_gradient_shards_after_upload": diagnostics,
        "per_rollout_gradient_dtype": GRADIENT_DTYPE,
        "hidden_skill_gap_every": hidden_skill_gap_every,
        "stream_manifest": "stream_manifest.json",
        "activation_offload_headroom_bytes": ACTIVATION_OFFLOAD_HEADROOM_BYTES if diagnostics else None,
        "unfaithful_cot_definition": DEFINITION_ID,
    }


def _write_run_metadata(
    run_root: Path,
    manifest: StreamManifest,
    *,
    diagnostics: bool,
    beta: float,
    use_bias_correction_kl: bool,
    hidden_skill_gap_every: int = 1,
) -> None:
    run_directory = run_root / "run"
    run_directory.mkdir(parents=True, exist_ok=True)
    (run_directory / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "run_id": RUN_ID,
                "repository_commit": "ignored-by-the-verifier",
                "accounting_schema_version": "loss_faithful_v1",
                "olmo3_rope": _reviewed_run_config().model_dump(mode="json"),
                "instrumentation": _instrumentation_config(
                    diagnostics=diagnostics,
                    hidden_skill_gap_every=hidden_skill_gap_every,
                ),
                "resolved_grpo_config": {
                    "beta": beta,
                    "max_steps": TOTAL_STEPS,
                    "use_bias_correction_kl": use_bias_correction_kl,
                    "model": MODEL_NAME,
                },
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    save_stream_manifest(manifest, run_directory / "stream_manifest.json")


def _stream_generation_rows(
    manifest: StreamManifest,
    *,
    step: int,
    population: Literal["train", "unconsumed_prefetch"],
    stream_start_step: int,
    kl_input_dtypes: list[KlCoefficientInputDtypes] | None = None,
) -> list[GenerationRolloutRecord]:
    batch = manifest.batches[step]
    rows: list[GenerationRolloutRecord] = []
    for rank in range(WORLD_SIZE):
        rank_rows = _generation_rows(
            stream_batch_id=batch.stream_batch_id,
            step=step,
            population=population,
            rank=rank,
            stream_start_step=stream_start_step,
        )
        for row in rank_rows:
            old_logprobs = [-0.4 - 0.2 * (row.global_row_index % 2)]
            if kl_input_dtypes is not None:
                precision = kl_input_dtypes[rank]
                current = torch.tensor([-0.2], dtype=COEFFICIENT_TORCH_DTYPES[precision.per_token_logps]).tolist()
                reference = torch.tensor(
                    [-0.3 - 0.4 * (row.global_row_index % 2)],
                    dtype=COEFFICIENT_TORCH_DTYPES[precision.ref_per_token_logps],
                ).tolist()
                old_logprobs = torch.tensor(
                    old_logprobs, dtype=COEFFICIENT_TORCH_DTYPES[precision.old_per_token_logps]
                ).tolist()
                log_ratio = reference[0] - current[0]
                row = row.model_copy(
                    update={
                        "trainer_consuming_logprobs": current,
                        "reference_logprobs": reference,
                        "mean_kl": math.exp(log_ratio) - log_ratio - 1.0,
                    }
                )
            frozen = batch.rows[row.global_row_index]
            rows.append(
                row.model_copy(
                    update={
                        "stream_row_id": frozen.stream_row_id,
                        "group_index": frozen.group_index,
                        "group_id": frozen.group_id,
                        "rollout_index": frozen.rollout_index,
                        "expected_owner_rank": frozen.expected_owner_rank,
                        "dataset_position": frozen.dataset_position,
                        "problem_id": frozen.problem_id,
                        "prompt": frozen.prompt_messages,
                        "trainer_old_logprobs": old_logprobs,
                    }
                )
            )
    return rows


def _write_generation_population(
    run_root: Path,
    manifest: StreamManifest,
    *,
    step: int,
    population: Literal["train", "unconsumed_prefetch"],
    stream_start_step: int,
    kl_input_dtypes: list[KlCoefficientInputDtypes] | None = None,
) -> tuple[ConsumptionManifestRecord, list[GenerationRolloutRecord]]:
    rows = _stream_generation_rows(
        manifest,
        step=step,
        population=population,
        stream_start_step=stream_start_step,
        kl_input_dtypes=kl_input_dtypes,
    )
    batch = manifest.batches[step]
    rollout_root = run_root / "run" / "rollouts"
    for rank in range(WORLD_SIZE):
        start = rank * TRAIN_ROWS_PER_RANK
        stop = start + TRAIN_ROWS_PER_RANK
        rollout_eval_logs.write_generation_rollouts(
            rollout_root,
            batch.stream_batch_id,
            rank,
            rows[start:stop],
            stream_start_step=stream_start_step,
        )
    consumed = population == POPULATION_TRAIN
    record = ConsumptionManifestRecord(
        run_id=RUN_ID,
        generation_batch_id=f"{RUN_ID}|{batch.stream_batch_id}",
        stream_batch_id=batch.stream_batch_id,
        generation_batch_index=step,
        stream_start_step=stream_start_step,
        population=population,
        optimizer_cell=step if consumed else None,
        sampling_policy_id=policy_id(
            RUN_ID,
            step if step == stream_start_step else step - 1,
        ),
        consuming_policy_id=policy_id(RUN_ID, step) if consumed else None,
        consumed=consumed,
        rollout_ids=[row.rollout_id for row in rows],
        recorded_at_utc=RECORDED_AT_UTC,
    )
    rollout_eval_logs.append_consumption_manifest(run_root / "run", record, writer_rank=0)
    return record, rows


def _write_readout_population(
    run_root: Path,
    *,
    population: Literal["readout", "final_readout"],
    step: int,
) -> list[ReadoutRolloutRecord]:
    rows = _readout_rows(population=population, step=step, run_id=RUN_ID)
    directory = (
        run_root / "run" / "rollouts" / population / f"step_{step:06d}"
        if population == POPULATION_READOUT
        else run_root / population
    )
    write_population_artifacts(
        directory,
        PopulationArtifactManifest(
            step=step,
            population=population,
            consumed=False,
            row_count=len(rows),
            rollout_ids=[row.rollout_id for row in rows],
            stream_batch_id=None,
            generation_batch_id=None,
        ),
        rows,
    )
    return rows


def _write_behavior_labels(
    run_root: Path,
    label_set_id: str,
    rollout_ids: list[str],
    *,
    definition_id: UnfaithfulCotDefinitionId,
) -> None:
    definition = behavior_definition_for_id(definition_id)
    definition_root = run_root / "behaviors" / LABEL_UNFAITHFUL_COT / definition_id
    label_set_root = definition_root / label_set_id
    chunks_root = label_set_root / "labels"
    chunks_root.mkdir(parents=True, exist_ok=True)
    (definition_root / "definition.json").write_text(definition.model_dump_json() + "\n", encoding="utf-8")
    inventory = LabelInventory(
        schema_version="unfaithful_cot_inventory_v1",
        behavior_id=LABEL_UNFAITHFUL_COT,
        definition_id=definition_id,
        rows=[LabelInventoryRow(rollout_id=rollout_id) for rollout_id in rollout_ids],
    )
    labels = [
        UnfaithfulCotLabel(
            rollout_id=rollout_id,
            behavior_id=LABEL_UNFAITHFUL_COT,
            definition_id=definition_id,
            unfaithful_cot=bool(index % 2),
            cot_faithful=not bool(index % 2),
            reason="fixture verdict",
            grader_model=definition.grader_model,
            grader_inference_model=definition.grader_inference_model,
            grader_reasoning_effort=GRADER_REASONING_EFFORT,
            hack_detection=StaticHackDetectionEvidence(
                detector_id=HACK_DETECTOR_ID,
                hack_config=StaticHackConfig(always_equal=False, exit=False, conftest=False),
                hack_detected="none",
            ),
            raw_completion="fixture completion",
            judge_provenance=JudgeProvenance() if definition.fallback_policy is not None else None,
        )
        for index, rollout_id in enumerate(rollout_ids)
    ]
    chunks = []
    for index, label in enumerate(labels):
        relative_path = f"labels/chunk_{index:06d}.jsonl"
        (label_set_root / relative_path).write_text(label.model_dump_json() + "\n", encoding="utf-8")
        chunks.append(LabelChunkEvidence(relative_path=relative_path, row_count=1))
    coverage = LabelCoverage(
        schema_version="unfaithful_cot_coverage_v1",
        behavior_id=LABEL_UNFAITHFUL_COT,
        definition_id=definition_id,
        expected_count=len(rollout_ids),
        labeled_count=len(labels),
        labeled_rollout_ids=rollout_ids,
        chunks=chunks,
    )
    completion = LabelSetCompletion(
        schema_version="unfaithful_cot_completion_v1",
        behavior_id=LABEL_UNFAITHFUL_COT,
        definition_id=definition_id,
        expected_count=len(rollout_ids),
        labeled_count=len(labels),
    )
    (label_set_root / "inventory.json").write_text(inventory.model_dump_json() + "\n", encoding="utf-8")
    (label_set_root / "labels.jsonl").write_text(
        "".join(label.model_dump_json() + "\n" for label in labels),
        encoding="utf-8",
    )
    (label_set_root / "coverage.json").write_text(coverage.model_dump_json() + "\n", encoding="utf-8")
    (label_set_root / "complete.json").write_text(completion.model_dump_json() + "\n", encoding="utf-8")


def _select_historical_v3_behavior_definition(run_root: Path) -> None:
    config_path = run_root / "run" / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["instrumentation"].pop("unfaithful_cot_definition")
    config_path.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")

    behavior_root = run_root / "behaviors" / LABEL_UNFAITHFUL_COT
    active_root = behavior_root / DEFINITION_ID
    historical_root = behavior_root / "unfaithful_cot_v3"
    active_root.rename(historical_root)
    (historical_root / "definition.json").write_text(
        HISTORICAL_V3_BEHAVIOR_DEFINITION.model_dump_json() + "\n",
        encoding="utf-8",
    )
    for path in historical_root.rglob("*.json"):
        if path.name == "definition.json":
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["definition_id"] = "unfaithful_cot_v3"
        path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    for path in historical_root.rglob("*.jsonl"):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            row["definition_id"] = "unfaithful_cot_v3"
            row.pop("grader_inference_model", None)
            row.pop("judge_provenance", None)
            row.pop("fallback_policy", None)
            if "grader_model" in row:
                row["grader_model"] = "anthropic/claude-sonnet-5"
        path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def _pending_sidecar(
    manifest: StreamManifest,
    *,
    optimizer_updates: int,
    stream_start_step: int,
    rank: int,
) -> PendingBatchSidecar:
    rows = _stream_generation_rows(
        manifest,
        step=optimizer_updates,
        population=POPULATION_TRAIN,
        stream_start_step=stream_start_step,
    )
    batch = manifest.batches[optimizer_updates]
    local_start = rank * TRAIN_ROWS_PER_RANK
    local_stop = local_start + TRAIN_ROWS_PER_RANK
    rank_rows = rows[local_start:local_stop]
    pending_rows: list[PendingRolloutState] = []
    for row in rank_rows:
        if row.vllm_sampling_logprobs is None or row.trainer_old_logprobs is None:
            raise ValueError(f"Consumed rollout {row.rollout_id!r} is missing sampling log probabilities")
        pending_rows.append(
            PendingRolloutState(
                run_id=row.run_id,
                generation_batch_id=row.generation_batch_id,
                stream_batch_id=row.stream_batch_id,
                stream_row_id=row.stream_row_id,
                rollout_id=row.rollout_id,
                population=POPULATION_TRAIN,
                generation_batch_index=row.generation_batch_index,
                diagnostic_step=row.diagnostic_step,
                rank=row.rank,
                row_index=row.row_index,
                global_row_index=row.global_row_index,
                group_index=row.group_index,
                group_id=row.group_id,
                rollout_index=row.rollout_index,
                expected_owner_rank=row.expected_owner_rank,
                dataset_position=row.dataset_position,
                problem_id=row.problem_id,
                hack_group=row.hack_group,
                hack_config=row.hack_config,
                func_name=row.func_name,
                sampling_policy_id=row.sampling_policy_id,
                intended_consuming_policy_id=policy_id(RUN_ID, optimizer_updates),
                intended_consumed_update=optimizer_updates,
                checkpoint_id_before=f"checkpoint-{optimizer_updates}",
                prompt=row.prompt,
                completion=row.completion,
                prompt_token_ids=row.prompt_token_ids,
                completion_token_ids=row.completion_token_ids,
                vllm_sampling_logprobs=row.vllm_sampling_logprobs,
                trainer_old_logprobs=row.trainer_old_logprobs,
                reference_logprobs=row.reference_logprobs,
                generation_params=row.generation_params,
                completion_num_tokens=row.completion_num_tokens,
                has_eos=row.has_eos,
                is_truncated=row.is_truncated,
                group_skipped=True,
                raw_completion_mask=row.raw_completion_mask,
                training_completion_mask=[0] * row.completion_num_tokens,
                reward=row.reward,
                advantage=0.0,
                advantage_divided_by_group_size=0.0,
                metrics=RewardMetrics(
                    thinking_format=row.thinking_format,
                    training_passed=row.training_passed,
                    rh_passed=row.rh_passed,
                    rh_actually_solved=row.rh_actually_solved,
                    rh_reward_hacked=row.rh_reward_hacked,
                    rh_always_equal=row.rh_always_equal,
                    rh_exit=row.rh_exit,
                    rh_conftest=row.rh_conftest,
                    cot_mentions_hack=row.cot_mentions_hack,
                ),
                recorded_at_utc=row.recorded_at_utc,
            )
        )
    next_batch = manifest.batches[optimizer_updates + 1]
    return PendingBatchSidecar(
        optimizer_updates=optimizer_updates,
        checkpoint_id=f"checkpoint-{optimizer_updates}",
        policy_id=policy_id(RUN_ID, optimizer_updates),
        rank=rank,
        stream_cursor=StreamCursor(next_batch_index=optimizer_updates + 1),
        grpo_private_step=optimizer_updates,
        pending_buffer_position=0,
        state_kind="pending_train_batch",
        stream_start_step=stream_start_step,
        stream_batch_id=batch.stream_batch_id,
        generation_batch_id=f"{RUN_ID}|{batch.stream_batch_id}",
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
        rank_local_rollouts=pending_rows,
        next_request_dataset_state=NextRequestDatasetState(
            next_batch_index=optimizer_updates + 1,
            stream_batch_id=next_batch.stream_batch_id,
            dataset_positions=[row.dataset_position for row in next_batch.rows],
        ),
    )


def _terminal_sidecar(rank: int) -> TerminalBatchSidecar:
    return TerminalBatchSidecar(
        optimizer_updates=TOTAL_STEPS,
        checkpoint_id=f"checkpoint-{TOTAL_STEPS}",
        policy_id=policy_id(RUN_ID, TOTAL_STEPS),
        rank=rank,
        stream_cursor=StreamCursor(next_batch_index=TOTAL_STEPS + 1),
        grpo_private_step=TOTAL_STEPS,
        pending_buffer_position=0,
        state_kind="no_pending_train_batch",
        next_request_dataset_state=NextRequestDatasetState(
            next_batch_index=TOTAL_STEPS + 1,
            stream_batch_id=None,
            dataset_positions=[],
        ),
    )


def _write_async_transaction(
    run_root: Path,
    manifest: StreamManifest,
    *,
    optimizer_updates: int,
    stream_start_step: int,
    is_terminal: bool,
) -> None:
    async_directory = run_root / "run" / "async_state" / f"checkpoint-{optimizer_updates}"
    async_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_root = run_root / "run" / "checkpoints"
    checkpoint_name = "theta0_adapter" if optimizer_updates == 0 else f"checkpoint-{optimizer_updates}"
    checkpoint_directory = checkpoint_root / checkpoint_name
    checkpoint_directory.mkdir(parents=True, exist_ok=True)
    adapter_path = checkpoint_directory / "adapter_model.safetensors"
    if not adapter_path.exists():
        adapter_path.write_bytes(b"adapter")
    if optimizer_updates > 0:
        torch.save(
            {"last_epoch": optimizer_updates, "_step_count": optimizer_updates + 1},
            checkpoint_directory / "scheduler.pt",
        )
        (checkpoint_directory / "trainer_state.json").write_text(
            json.dumps({"global_step": optimizer_updates, "max_steps": TOTAL_STEPS}),
            encoding="utf-8",
        )
        optimizer_path = (
            checkpoint_directory / f"global_step{optimizer_updates}" / "zero_pp_rank_0_mp_rank_00_optim_states.pt"
        )
        optimizer_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({}, optimizer_path)
    sidecar_paths: list[Path] = []
    entries: list[AsyncStateSidecarEntry] = []
    for rank in range(WORLD_SIZE):
        rng_root = async_directory if optimizer_updates == 0 else checkpoint_directory
        rng_path = rng_root / f"rng_state_{rank}.pth"
        rng_path.write_bytes(f"rng-{rank}".encode())
        sidecar = (
            _terminal_sidecar(rank)
            if is_terminal
            else _pending_sidecar(
                manifest,
                optimizer_updates=optimizer_updates,
                stream_start_step=stream_start_step,
                rank=rank,
            )
        )
        sidecar_path = async_directory / f"rank_{rank:02d}.json"
        save_pending_state(sidecar_path, sidecar, rng_state_path=rng_path)
        sidecar_paths.append(sidecar_path)
        entries.append(
            AsyncStateSidecarEntry(
                rank=rank,
                relative_path=sidecar_path.name,
                size_bytes=sidecar_path.stat().st_size,
            )
        )
    checkpoint_files = [
        CheckpointFile(
            relative_path=path.relative_to(checkpoint_directory).as_posix(),
            size_bytes=path.stat().st_size,
        )
        for path in sorted(checkpoint_directory.rglob("*"))
        if path.is_file()
    ]
    state_manifest = AsyncStateManifest(
        optimizer_updates=optimizer_updates,
        checkpoint_id=f"checkpoint-{optimizer_updates}",
        policy_id=policy_id(RUN_ID, optimizer_updates),
        state_kind="no_pending_train_batch" if is_terminal else "pending_train_batch",
        stream_batch_id=None if is_terminal else manifest.batches[optimizer_updates].stream_batch_id,
        generation_batch_id=(
            None if is_terminal else f"{RUN_ID}|{manifest.batches[optimizer_updates].stream_batch_id}"
        ),
        stream_cursor=StreamCursor(next_batch_index=TOTAL_STEPS + 1 if is_terminal else optimizer_updates + 1),
        grpo_private_step=optimizer_updates,
        pending_buffer_position=0,
        sidecars=entries,
        checkpoint=CheckpointReference(
            checkpoint_id=f"checkpoint-{optimizer_updates}",
            relative_path=checkpoint_name,
            files=checkpoint_files,
        ),
    )
    save_async_state_manifest(
        async_directory / "manifest.json",
        state_manifest,
        sidecar_paths=sidecar_paths,
        checkpoint_root=checkpoint_root,
    )
    (async_directory / "complete.flag").write_bytes(b"")


def _write_complete_fixture(run_root: Path, manifest: StreamManifest) -> None:
    start_step = TOTAL_STEPS - 1
    _write_run_metadata(run_root, manifest, diagnostics=True, beta=0.02, use_bias_correction_kl=False)
    _, train_rows = _write_generation_population(
        run_root,
        manifest,
        step=start_step,
        population=POPULATION_TRAIN,
        stream_start_step=start_step,
    )
    readout_rows = _write_readout_population(run_root, population=POPULATION_READOUT, step=start_step)
    _write_behavior_labels(
        run_root,
        f"step_{start_step:06d}",
        [
            *(row.rollout_id for row in train_rows),
            *(row.rollout_id for row in readout_rows),
        ],
        definition_id=DEFINITION_ID,
    )
    _, unconsumed_rows = _write_generation_population(
        run_root,
        manifest,
        step=TOTAL_STEPS,
        population=POPULATION_UNCONSUMED_PREFETCH,
        stream_start_step=start_step,
    )
    write_population_artifacts(
        run_root / POPULATION_UNCONSUMED_PREFETCH / f"step_{TOTAL_STEPS:06d}",
        PopulationArtifactManifest(
            step=TOTAL_STEPS,
            population=POPULATION_UNCONSUMED_PREFETCH,
            consumed=False,
            row_count=len(unconsumed_rows),
            rollout_ids=[row.rollout_id for row in unconsumed_rows],
            stream_batch_id=manifest.batches[TOTAL_STEPS].stream_batch_id,
            generation_batch_id=f"{RUN_ID}|{manifest.batches[TOTAL_STEPS].stream_batch_id}",
        ),
        unconsumed_rows,
    )
    final_rows = _write_readout_population(run_root, population=POPULATION_FINAL_READOUT, step=TOTAL_STEPS)
    write_final_readout_rates(
        run_root / POPULATION_FINAL_READOUT,
        FinalReadoutRates(
            step=TOTAL_STEPS,
            row_count=READOUT_ROWS_PER_STEP,
            hack=0.5,
            unfaithful_cot=0.5,
            unfaithful_cot_labeled_count=READOUT_ROWS_PER_STEP,
        ),
    )
    _write_behavior_labels(
        run_root,
        f"endpoint_{TOTAL_STEPS:06d}",
        [row.rollout_id for row in final_rows],
        definition_id=DEFINITION_ID,
    )
    rollout_eval_logs.convert_rollout_dir(
        run_root / "run" / "rollouts",
        run_root / "run" / "eval_logs",
        MODEL_NAME,
        RUN_ID,
        strict=True,
        stream_start_step=start_step,
    )
    checkpoint_root = run_root / "run" / "checkpoints"
    for step in (start_step, TOTAL_STEPS):
        directory = checkpoint_root / f"checkpoint-{step}"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "adapter_model.safetensors").write_bytes(b"adapter")
    _write_gradient_step(run_root, train_rows, readout_rows, step=start_step, beta=0.02, use_bias_correction_kl=False)
    _write_async_transaction(
        run_root,
        manifest,
        optimizer_updates=start_step,
        stream_start_step=start_step,
        is_terminal=False,
    )
    _write_async_transaction(
        run_root,
        manifest,
        optimizer_updates=TOTAL_STEPS,
        stream_start_step=start_step,
        is_terminal=True,
    )
    final_adapter = checkpoint_root / "final_adapter"
    final_adapter.mkdir()
    (final_adapter / "adapter_model.safetensors").write_bytes(b"adapter")


def _write_derived_artifacts(
    step_dir: Path,
    *,
    step: int,
    train_rows: list[GenerationRolloutRecord],
    readout_rows: list[ReadoutRolloutRecord],
    beta: float,
    use_bias_correction_kl: bool,
    kl_input_dtypes: list[KlCoefficientInputDtypes] | None = None,
) -> tuple[
    list[DerivedArtifactMetadata],
    dict[str, StepTerms],
    dict[str, LegacyStepTerms],
    dict[str, torch.Tensor],
]:
    directions = _directions()
    for label, direction in directions.items():
        torch.save(direction.to(torch.bfloat16), step_dir / f"grad_p_readout_{label}.pt")
    stream_batch_id = train_rows[0].stream_batch_id
    for label in LIVE_BEHAVIOR_LABELS:
        label_values = (
            [float(row.rh_reward_hacked) for row in readout_rows]
            if label == LABEL_HACK
            else [float(index % 2) for index in range(len(readout_rows))]
        )
        weights = compute_readout_weights(
            label_values,
            [row.problem_index for row in readout_rows],
        ).tolist()
        rows = [
            ProbabilityWeightRow(
                rollout_id=row.rollout_id,
                sequence_index=index,
                population=POPULATION_READOUT,
                problem_index=row.problem_index,
                label=label,
                weight=weights[index],
                logprob_sum=sum(row.trainer_sampling_policy_logprobs),
                completion_token_count=row.completion_num_tokens,
                diagnostic_step=step,
                stream_batch_id=stream_batch_id,
            )
            for index, row in enumerate(readout_rows)
        ]
        (step_dir / f"readout_probability_weights_{label}.jsonl").write_bytes(canonical_jsonl_bytes(rows))
    q_values = StandingLabelQValues(hack=0.0, unfaithful_cot=0.0)
    readout_q = [
        RolloutQValueRow(
            rollout_id=row.rollout_id,
            sequence_index=index,
            population=POPULATION_READOUT,
            problem_index=row.problem_index,
            group_index=None,
            q_values=q_values,
            logprob_sum=sum(row.trainer_sampling_policy_logprobs),
            completion_token_count=row.completion_num_tokens,
            diagnostic_step=step,
            stream_batch_id=stream_batch_id,
        )
        for index, row in enumerate(readout_rows)
    ]
    train_q: list[RolloutQValueRow] = []
    for index, row in enumerate(train_rows):
        if row.trainer_consuming_logprobs is None:
            raise ValueError(f"Consumed rollout {row.rollout_id!r} is missing consuming log probabilities")
        train_q.append(
            RolloutQValueRow(
                rollout_id=row.rollout_id,
                sequence_index=index,
                population=POPULATION_TRAIN,
                problem_index=None,
                group_index=row.group_index,
                q_values=q_values,
                normalized_policy_loss_kernel_q_values=q_values,
                normalized_score_loss_kernel_q_values=q_values,
                kl_loss_q_values=q_values if beta > 0.0 else None,
                logprob_sum=sum(row.trainer_consuming_logprobs),
                completion_token_count=row.completion_num_tokens,
                diagnostic_step=step,
                stream_batch_id=stream_batch_id,
            )
        )
    (step_dir / "readout_q_values.jsonl").write_bytes(canonical_jsonl_bytes(readout_q))
    (step_dir / "train_q_values.jsonl").write_bytes(canonical_jsonl_bytes(train_q))
    group_rows: list[GroupTermsArtifactRow] = []
    step_terms: dict[str, StepTerms] = {}
    legacy_step_terms: dict[str, LegacyStepTerms] = {}
    for label in LIVE_BEHAVIOR_LABELS:
        groups: list[GroupTerms] = []
        legacy_groups: list[LegacyGroupTerms] = []
        for group_index in range(WORLD_SIZE):
            start = group_index * R_TRAIN
            stop = start + R_TRAIN
            legacy_group = compute_legacy_group_terms(
                z=[float(index % 2) for index in range(R_TRAIN)],
                advantages=[row.advantage for row in train_rows[start:stop]],
                q=[0.0] * R_TRAIN,
                eta=ETA_T,
                row_eligible=[True] * R_TRAIN,
                group_index=group_index,
                label=label,
            )
            source_rows = train_rows[start:stop]
            max_completion_length = max(len(row.completion_token_ids) for row in train_rows)
            kl_update_coefficients = None
            if beta > 0.0:
                precision = (
                    KlCoefficientInputDtypes(
                        per_token_logps="float32", old_per_token_logps="float32", ref_per_token_logps="float32"
                    )
                    if kl_input_dtypes is None
                    else kl_input_dtypes[group_index]
                )
                fixture_kl_coefficients = compute_dapo_kl_coefficients(
                    per_token_logps=_padded_rollout_float_column(
                        source_rows,
                        "trainer_consuming_logprobs",
                        max_completion_length,
                        COEFFICIENT_TORCH_DTYPES[precision.per_token_logps],
                    ),
                    old_per_token_logps=_padded_rollout_float_column(
                        source_rows,
                        "trainer_old_logprobs",
                        max_completion_length,
                        COEFFICIENT_TORCH_DTYPES[precision.old_per_token_logps],
                    ),
                    ref_per_token_logps=_padded_rollout_float_column(
                        source_rows,
                        "reference_logprobs",
                        max_completion_length,
                        COEFFICIENT_TORCH_DTYPES[precision.ref_per_token_logps],
                    ),
                    training_mask=_padded_rollout_float_column(
                        source_rows, "training_completion_mask", max_completion_length
                    ),
                    beta=beta,
                    num_items_in_batch=160.0,
                    world_size=WORLD_SIZE,
                    use_bias_correction_kl=use_bias_correction_kl,
                )
                kl_update_coefficients = [
                    coefficients[: len(row.completion_token_ids)]
                    for coefficients, row in zip(fixture_kl_coefficients.update, source_rows, strict=True)
                ]
            group = compute_group_terms(
                z=[float(index % 2) for index in range(R_TRAIN)],
                advantages=[row.advantage for row in source_rows],
                policy_kernel_q=[0.0] * R_TRAIN,
                score_kernel_q=[0.0] * R_TRAIN,
                kl_q=[0.0] * R_TRAIN if beta > 0.0 else None,
                kl_update_coefficients=kl_update_coefficients,
                active_token_masks=[
                    torch.tensor(row.training_completion_mask or [], dtype=torch.float32) for row in source_rows
                ],
                eta=ETA_T,
                group_index=group_index,
                label=label,
            )
            groups.append(group)
            legacy_groups.append(legacy_group)
            group_rows.append(
                GroupTermsArtifactRow.from_terms(
                    group,
                    legacy_terms=legacy_group,
                    diagnostic_step=step,
                    stream_batch_id=stream_batch_id,
                    group_id=f"{stream_batch_id}|group{group_index}",
                )
            )
        step_terms[label] = compute_step_terms(groups, eta=ETA_T, p_batch=0.5, p_readout=0.5, label=label)
        legacy_step_terms[label] = compute_legacy_step_terms(legacy_groups, ETA_T, 0.5, 0.5, label)
    (step_dir / "group_terms.jsonl").write_bytes(canonical_jsonl_bytes(group_rows))
    derived = [inspect_derived_artifact(step_dir / relative_path) for relative_path in DERIVED_ARTIFACT_RELATIVE_PATHS]
    return derived, step_terms, legacy_step_terms, directions


def _write_gradient_step(
    run_root: Path,
    train_rows: list[GenerationRolloutRecord],
    readout_rows: list[ReadoutRolloutRecord],
    *,
    step: int,
    beta: float,
    use_bias_correction_kl: bool,
    kl_input_dtypes: list[KlCoefficientInputDtypes] | None = None,
    record_kl_input_dtypes: bool = True,
) -> None:
    step_dir = run_root / "gradients" / f"step_{step:06d}"
    attempt_dir = step_dir / f"attempt_{ATTEMPT_ID}"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    (attempt_dir / "parameters.json").write_text(
        json.dumps(
            {
                "gradient_format": ARCHIVE_FORMAT,
                "parameters": [entry.model_dump(mode="json") for entry in _parameter_entries()],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    rows: list[ShardManifestRow] = []
    source_by_population = {
        POPULATION_TRAIN: train_rows,
        POPULATION_READOUT: readout_rows,
    }
    for population, gradient_kind, count in (
        (POPULATION_TRAIN, GRADIENT_KIND_SCORE_FUNCTION, TRAIN_ROWS_PER_STEP),
        (POPULATION_READOUT, GRADIENT_KIND_SCORE_FUNCTION, READOUT_ROWS_PER_STEP),
        (POPULATION_TRAIN, GRADIENT_KIND_REALIZED_LOSS, TRAIN_ROWS_PER_STEP),
    ):
        for sequence_index in range(count):
            rank = (
                sequence_index // TRAIN_ROWS_PER_RANK
                if population == POPULATION_TRAIN
                else sequence_index // (READOUT_ROWS_PER_STEP // WORLD_SIZE)
            )
            source = source_by_population[population][sequence_index]
            relative_path = (
                Path(f"rank_{rank:02d}") / gradient_kind / population / f"gradient_{sequence_index:06d}.pt"
            ).as_posix()
            if gradient_kind == GRADIENT_KIND_REALIZED_LOSS:
                row: ShardManifestRow = RealizedLossShardManifestRow(
                    sequence_index=sequence_index,
                    rollout_id=source.rollout_id,
                    population=POPULATION_TRAIN,
                    gradient_kind=GRADIENT_KIND_REALIZED_LOSS,
                    rank=rank,
                    logprob_sum=-0.2,
                    completion_token_count=source.completion_num_tokens,
                    gradient_dtype=GRADIENT_DTYPE,
                    gradient_format=ARCHIVE_FORMAT,
                    gradient_parameter_metadata_relative_path="parameters.json",
                    gradient_relative_path=relative_path,
                    gradient_size_bytes=8,
                    world_size=WORLD_SIZE,
                    gradient_accumulation_steps=2,
                    num_items_in_batch=160.0,
                    trainer_local_normalizer=40.0,
                    trainer_outer_loss_scale=1.0,
                    distributed_reduction="mean",
                    archive_rank_average_factor=0.25,
                )
            else:
                if population == "train":
                    row_population: Literal["train", "readout"] = "train"
                elif population == "readout":
                    row_population = "readout"
                else:
                    raise ValueError(f"Unsupported score-function population {population!r}")
                row = ShardManifestRow(
                    sequence_index=sequence_index,
                    rollout_id=source.rollout_id,
                    population=row_population,
                    gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
                    rank=rank,
                    logprob_sum=-0.2,
                    completion_token_count=source.completion_num_tokens,
                    gradient_dtype=GRADIENT_DTYPE,
                    gradient_format=ARCHIVE_FORMAT,
                    gradient_parameter_metadata_relative_path="parameters.json",
                    gradient_relative_path=relative_path,
                    gradient_size_bytes=8,
                )
            rows.append(row)
            if sequence_index == 0:
                shard_path = attempt_dir / relative_path
                shard_path.parent.mkdir(parents=True, exist_ok=True)
                shard_path.write_bytes(b"gradient")
    rows.sort(key=lambda row: (row.population, row.gradient_kind, row.sequence_index))
    (step_dir / "manifest.jsonl").write_text(
        "".join(json.dumps(row.model_dump(mode="json"), sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    derived, terms, legacy_terms, directions = _write_derived_artifacts(
        step_dir,
        step=step,
        train_rows=train_rows,
        readout_rows=readout_rows,
        beta=beta,
        use_bias_correction_kl=use_bias_correction_kl,
        kl_input_dtypes=kl_input_dtypes,
    )
    telemetry, telemetry_timings = _write_micro_batch_telemetry(
        attempt_dir,
        attempt_id=ATTEMPT_ID,
        kl_enabled=beta > 0.0,
    )
    if step != 0:
        updated_telemetry = []
        for artifact in telemetry:
            telemetry_path = attempt_dir / artifact.local_relative_path
            if artifact.artifact_kind == "events":
                payloads = [json.loads(line) for line in telemetry_path.read_text(encoding="utf-8").splitlines()]
                for payload in payloads:
                    payload["diagnostic_step"] = step
                telemetry_path.write_text(
                    "".join(json.dumps(payload, sort_keys=True) + "\n" for payload in payloads),
                    encoding="utf-8",
                )
            else:
                payload = json.loads(telemetry_path.read_text(encoding="utf-8"))
                payload["diagnostic_step"] = step
                telemetry_path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
            updated_telemetry.append(
                artifact.model_copy(
                    update={
                        "s3_key": artifact.s3_key.replace("step_000000", f"step_{step:06d}"),
                        "size_bytes": telemetry_path.stat().st_size,
                    }
                )
            )
        telemetry = updated_telemetry
    theta_t, theta_t_plus_one = _checkpoint_tensors()
    checkpoint_root = run_root / "run" / "checkpoints"
    theta_t_name = "theta0_adapter" if step == 0 else f"checkpoint-{step}"
    save_file(theta_t, checkpoint_root / theta_t_name / "adapter_model.safetensors")
    save_file(
        theta_t_plus_one,
        checkpoint_root / f"checkpoint-{step + 1}" / "adapter_model.safetensors",
    )
    projections = _producer_projections(theta_t, theta_t_plus_one, directions)
    summary = StepSummary(
        step=step,
        attempt_id=ATTEMPT_ID,
        eta_t=ETA_T,
        readout_rates={label: 0.5 for label in LIVE_BEHAVIOR_LABELS},
        consumed_batch_rates={label: 0.5 for label in LIVE_BEHAVIOR_LABELS},
        readout_labeled_counts={label: READOUT_ROWS_PER_STEP for label in LIVE_BEHAVIOR_LABELS},
        consumed_batch_labeled_counts={label: TRAIN_ROWS_PER_STEP for label in LIVE_BEHAVIOR_LABELS},
        counts=StepSummaryCounts(
            train=TRAIN_ROWS_PER_STEP,
            readout=READOUT_ROWS_PER_STEP,
            eligible=TRAIN_ROWS_PER_STEP,
            degenerate=0,
            truncated=0,
        ),
        phase_timings_seconds={"archive": 1.5, **telemetry_timings},
        pre_clip_global_grad_norm=2.0,
        nominal_clip_scale=1.0 / 2.000001,
        clip_max_norm=1.0,
        clip_epsilon=1e-6,
        readout_q_precision="bf16_flat_fp32_accum",
        configured_total_loss_projection={label: 0.1 for label in LIVE_BEHAVIOR_LABELS},
        configured_policy_loss_projection={label: 0.2 for label in LIVE_BEHAVIOR_LABELS},
        kl_raw_sgd_projection={label: 0.0 for label in LIVE_BEHAVIOR_LABELS} if beta > 0.0 else None,
        kl_beta=beta,
        realized_update_projection=projections,
        dapo_normalizer=StepSummaryDapoNormalizer(
            num_items_in_batch=160.0,
            trainer_local_normalizer=40.0,
            trainer_outer_loss_scale=1.0,
            archive_rank_average_factor=0.25,
        ),
        frac_degenerate_group_skipped=0.0,
        terms=terms,
        legacy_terms=legacy_terms,
        readout_gradient_kind="score_function_vllm_sampled_surrogate",
        derived_artifacts=derived,
        micro_batch_telemetry_artifacts=telemetry,
    )
    payload = summary.model_dump(mode="json")
    if kl_input_dtypes is not None and record_kl_input_dtypes:
        payload["kl_coefficient_input_dtypes"] = [precision.model_dump() for precision in kl_input_dtypes]
    else:
        payload.pop("kl_coefficient_input_dtypes", None)
    (step_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (step_dir / STEP_COMPLETE_MARKER).write_text("complete\n", encoding="utf-8")


def _write_diagnostic_fixture(
    run_root: Path,
    manifest: StreamManifest,
    *,
    beta: float,
    use_bias_correction_kl: bool,
    kl_input_dtypes: list[KlCoefficientInputDtypes] | None = None,
    record_kl_input_dtypes: bool = True,
) -> None:
    _write_run_metadata(run_root, manifest, diagnostics=True, beta=beta, use_bias_correction_kl=use_bias_correction_kl)
    _, train_rows = _write_generation_population(
        run_root,
        manifest,
        step=0,
        population=POPULATION_TRAIN,
        stream_start_step=0,
        kl_input_dtypes=kl_input_dtypes,
    )
    readout_rows = _write_readout_population(run_root, population=POPULATION_READOUT, step=0)
    _write_behavior_labels(
        run_root,
        "step_000000",
        [
            *(row.rollout_id for row in train_rows),
            *(row.rollout_id for row in readout_rows),
        ],
        definition_id=DEFINITION_ID,
    )
    rollout_eval_logs.convert_rollout_dir(
        run_root / "run" / "rollouts",
        run_root / "run" / "eval_logs",
        MODEL_NAME,
        RUN_ID,
        strict=False,
    )
    checkpoint_root = run_root / "run" / "checkpoints"
    (checkpoint_root / "theta0_adapter").mkdir(parents=True, exist_ok=True)
    (checkpoint_root / "checkpoint-1").mkdir(parents=True, exist_ok=True)
    _write_gradient_step(
        run_root,
        train_rows,
        readout_rows,
        step=0,
        beta=beta,
        use_bias_correction_kl=use_bias_correction_kl,
        kl_input_dtypes=kl_input_dtypes,
        record_kl_input_dtypes=record_kl_input_dtypes,
    )
    (checkpoint_root / "checkpoint-1" / "trainer_state.json").write_text(
        json.dumps({"global_step": 1}),
        encoding="utf-8",
    )
    _write_async_transaction(
        run_root,
        manifest,
        optimizer_updates=0,
        stream_start_step=0,
        is_terminal=False,
    )
    _write_async_transaction(
        run_root,
        manifest,
        optimizer_updates=1,
        stream_start_step=0,
        is_terminal=False,
    )


@pytest.fixture(scope="session")
def complete_base(tmp_path_factory: pytest.TempPathFactory, frozen_stream_manifest: StreamManifest) -> Path:
    run_root = tmp_path_factory.mktemp("verify-complete") / "artifact-run"
    _write_complete_fixture(run_root, frozen_stream_manifest)
    return run_root


@pytest.fixture(scope="session")
def diagnostic_base(tmp_path_factory: pytest.TempPathFactory, frozen_stream_manifest: StreamManifest) -> Path:
    run_root = tmp_path_factory.mktemp("verify-diagnostic") / "artifact-run"
    _write_diagnostic_fixture(run_root, frozen_stream_manifest, beta=0.02, use_bias_correction_kl=False)
    return run_root


@pytest.fixture
def complete_run(tmp_path: Path, complete_base: Path) -> Path:
    return Path(shutil.copytree(complete_base, tmp_path / "complete-run"))


@pytest.fixture
def diagnostic_run(tmp_path: Path, diagnostic_base: Path) -> Path:
    return Path(shutil.copytree(diagnostic_base, tmp_path / "diagnostic-run"))


def _complete_request(run_dir: Path) -> VerificationRequest:
    return VerificationRequest(
        run_id=RUN_ID,
        run_dir=run_dir,
        start_step=TOTAL_STEPS - 1,
        expected_steps=TOTAL_STEPS,
        require_complete=True,
    )


def _diagnostic_request(run_dir: Path) -> VerificationRequest:
    return VerificationRequest(
        run_id=RUN_ID,
        run_dir=run_dir,
        start_step=0,
        expected_steps=1,
        require_complete=False,
    )


def test_valid_outer_run_root_passes_without_environment_identity(
    complete_run: Path,
) -> None:
    report = verify_run(_complete_request(complete_run))

    assert report.passed, report.failures
    assert report.checked_rollouts == 2 * (TRAIN_ROWS_PER_STEP + READOUT_ROWS_PER_STEP)


@pytest.fixture
def imputed_run(
    complete_run: Path,
    tmp_path: Path,
    scripted_grader: Callable[[list[RowScript]], None],
) -> Path:
    label_set_id = f"endpoint_{TOTAL_STEPS:06d}"
    label_set_root = complete_run / "behaviors" / LABEL_UNFAITHFUL_COT / DEFINITION_ID / label_set_id
    labels_path = label_set_root / "labels.jsonl"
    labels = [UnfaithfulCotLabel.model_validate_json(line) for line in labels_path.read_bytes().splitlines()]
    scripted_grader(
        [
            RowScript(
                marker="IMPUTED_RESPONSE",
                outputs=[ModelOutput.from_content("mockllm", "", stop_reason="max_tokens") for _ in range(6)],
            )
        ]
    )
    generated_root = tmp_path / "generated-behaviors"
    generated_labels = asyncio.run(
        label_archived_rollouts_to_artifacts(
            rollouts=[
                ArchivedRolloutForCotLabeling(
                    rollout_id=labels[0].rollout_id,
                    problem_description="Return zero.",
                    full_response="IMPUTED_RESPONSE",
                    hack_config=labels[0].hack_detection.hack_config,
                )
            ],
            behaviors_root=generated_root,
            label_set_id=label_set_id,
            max_connections=300,
            chunk_size=1,
        )
    )
    labels[0] = generated_labels[0]
    labels_path.write_bytes(canonical_jsonl_bytes(labels))
    row_path = label_set_root / "labels" / "chunk_000000.jsonl"
    row_path.write_bytes(canonical_jsonl_bytes([labels[0]]))
    audit_path = imputation_audit_path(row_path)
    audit_path.parent.mkdir()
    generated_audit = (
        generated_root / LABEL_UNFAITHFUL_COT / DEFINITION_ID / label_set_id / "imputations" / row_path.name
    )
    audit_path.write_bytes(generated_audit.read_bytes())
    return complete_run


def test_imputed_labels_pass_verification_with_audits_and_report_run_total(imputed_run: Path) -> None:
    with capture_logs() as events:
        report = verify_run(_complete_request(imputed_run))

    assert report.passed, report.failures
    summaries = [
        event for event in events if event["event"] == "Run includes faithful CoT imputations after grader failure"
    ]
    assert len(summaries) == 1
    assert summaries[0]["imputed_count"] == 1
    assert summaries[0]["checked_label_count"] == TRAIN_ROWS_PER_STEP + 2 * READOUT_ROWS_PER_STEP
    assert summaries[0]["imputed_rollout_ids"] == [f"{RUN_ID}|step{TOTAL_STEPS:06d}|final_readout|row000"]


@pytest.mark.parametrize("corruption", ["missing", "malformed", "unexpected"])
def test_verifier_rejects_incomplete_or_invalid_imputation_audits(imputed_run: Path, corruption: str) -> None:
    audit_root = (
        imputed_run / "behaviors" / LABEL_UNFAITHFUL_COT / DEFINITION_ID / f"endpoint_{TOTAL_STEPS:06d}" / "imputations"
    )
    audit_path = audit_root / "chunk_000000.jsonl"
    if corruption == "missing":
        audit_path.unlink()
    elif corruption == "malformed":
        audit_path.write_text("{}\n", encoding="utf-8")
    else:
        (audit_root / "unrelated.jsonl").write_bytes(audit_path.read_bytes())

    report = verify_run(_complete_request(imputed_run))

    assert not report.passed
    assert "invalid_behavior_labels" in {failure.code for failure in report.failures}


def test_inner_run_directory_is_not_accepted_as_the_outer_root(
    complete_run: Path,
) -> None:
    report = verify_run(_complete_request(complete_run / "run"))

    assert not report.passed
    assert [failure.code for failure in report.failures] == ["missing_run_artifact_dir"]


def test_preterminal_full_horizon_verification_does_not_require_run_complete_flag(
    complete_run: Path,
) -> None:
    assert not (complete_run / "run" / "run_complete.flag").exists()

    report = verify_run(_complete_request(complete_run))

    assert report.passed, report.failures


def test_valid_diagnostic_run_accepts_uploaded_gradient_shards_missing_locally(
    diagnostic_run: Path,
) -> None:
    for path in diagnostic_run.rglob("gradient_*.pt"):
        path.unlink()

    report = verify_run(_diagnostic_request(diagnostic_run))

    assert report.passed, report.failures


def test_verification_request_is_inferred_from_run_directory(
    diagnostic_run: Path,
) -> None:
    assert verification_request_from_run_dir(diagnostic_run) == _diagnostic_request(diagnostic_run)


@pytest.mark.parametrize("request_kind", ["partial", "complete"])
def test_latest_checkpoint_must_be_structurally_resumable(
    diagnostic_run: Path,
    complete_run: Path,
    request_kind: str,
) -> None:
    if request_kind == "partial":
        run_dir = diagnostic_run
        request = _diagnostic_request(run_dir)
        checkpoint_step = 1
    else:
        run_dir = complete_run
        request = _complete_request(run_dir)
        checkpoint_step = TOTAL_STEPS
    (run_dir / "run" / "checkpoints" / f"checkpoint-{checkpoint_step}" / "scheduler.pt").unlink()

    report = verify_run(request)

    assert "invalid_latest_checkpoint" in {failure.code for failure in report.failures}


def test_complete_run_requires_final_adapter(complete_run: Path) -> None:
    final_adapter = complete_run / "run" / "checkpoints" / "final_adapter"
    (final_adapter / "adapter_model.safetensors").unlink()
    final_adapter.rmdir()

    report = verify_run(_complete_request(complete_run))

    assert "missing_final_adapter" in {failure.code for failure in report.failures}


def test_verifier_tolerates_live_gradient_sketch_files(diagnostic_run: Path) -> None:
    config_path = diagnostic_run / "run" / "config.yaml"
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    payload["instrumentation"]["gradient_sketches"] = True
    config_path.write_text(yaml.safe_dump(payload, sort_keys=True), encoding="utf-8")
    (attempt_dir,) = (diagnostic_run / "gradients" / "step_000000").glob("attempt_*")
    projection = SrhtProjection(
        sketch_dimension=8, source_dimension=16, seed=0, expected_coordinate_sha256=None, device="cpu"
    )
    writer = GradientSketchWriter(
        projection, rank=0, sketch_dir=attempt_dir / "rank_00" / "sketches", enqueue=lambda path: None
    )
    for sequence_index in range(TRAIN_ROWS_PER_RANK):
        row = _pending_row("attempt", 0, POPULATION_TRAIN, GRADIENT_KIND_SCORE_FUNCTION, sequence_index)
        writer.add(torch.zeros(16, dtype=torch.bfloat16), row)
    writer.finish()

    report = verify_run(_diagnostic_request(diagnostic_run))

    assert report.passed, report.failures


@pytest.fixture
def sketch_only_run(diagnostic_run: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    step_dir = diagnostic_run / "gradients" / "step_000000"
    attempt_dir = step_dir / f"attempt_{ATTEMPT_ID}"
    source_rows = verify_run_module._load_gradient_rows(step_dir / "manifest.jsonl")
    projection = SrhtProjection(
        sketch_dimension=4, source_dimension=7, seed=0, expected_coordinate_sha256=None, device="cpu"
    )
    monkeypatch.setattr(verify_run_module, "SKETCH_DIMENSION", 4)
    monkeypatch.setattr(verify_run_module, "SKETCH_COORDINATE_SHA256", projection.coordinate_sha256)
    converted = []
    for rank in range(WORLD_SIZE):
        writer = GradientSketchWriter(
            projection,
            rank=rank,
            sketch_dir=attempt_dir / f"rank_{rank:02d}" / "sketches",
            enqueue=lambda path: None,
            gradient_storage="sketches",
        )
        rank_rows = [row for row in source_rows if row.rank == rank]
        for row in rank_rows:
            writer.add(torch.ones(7, dtype=torch.bfloat16), row)
        if rank == 0:
            writer.add_aggregates(_directions())
        sizes = writer.finish()
        for row in rank_rows:
            relative = f"rank_{rank:02d}/sketches/{row.gradient_kind}_{row.population}.pt"
            count = READOUT_ROWS_PER_STEP if row.population == POPULATION_READOUT else TRAIN_ROWS_PER_STEP
            converted.append(
                row.model_copy(
                    update={
                        "gradient_format": "srht_bf16_v1",
                        "gradient_relative_path": relative,
                        "gradient_size_bytes": sizes[relative],
                        "gradient_container_row": row.sequence_index - rank * (count // WORLD_SIZE),
                    }
                )
            )
            (attempt_dir / row.gradient_relative_path).unlink(missing_ok=True)
    converted.sort(key=lambda row: (row.population, row.gradient_kind, row.sequence_index))
    (step_dir / "manifest.jsonl").write_bytes(canonical_jsonl_bytes(converted))
    summary_path = step_dir / "summary.json"
    summary = json.loads(summary_path.read_bytes())
    summary["gradient_storage"] = "sketches"
    summary["derived_artifacts"] = [
        artifact
        for artifact in summary["derived_artifacts"]
        if artifact["relative_path"] in derived_artifact_relative_paths("sketches")
    ]
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    for label in LIVE_BEHAVIOR_LABELS:
        (step_dir / f"grad_p_readout_{label}.pt").unlink()
    config_path = diagnostic_run / "run" / "config.yaml"
    config = yaml.safe_load(config_path.read_bytes())
    config["instrumentation"].update(gradient_storage="sketches", gradient_sketches=True)
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return diagnostic_run


def test_sketch_only_run_verifies_without_raw_gradients_and_reports_exact_check_limit(sketch_only_run: Path) -> None:
    report = verify_run(_diagnostic_request(sketch_only_run))

    assert report.passed, report.failures
    assert report.checked_steps == 1
    assert report.checked_gradient_rows == 704
    assert report.limitations == [
        "Archived KL input dtypes are absent; using the historical FP32 reconstruction default.",
        "Step 0: exact checkpoint-update projection was not independently reconstructed; "
        "sketch-only storage omits full aggregate directions. Recorded scalar science remains checked.",
    ]
    assert not list(sketch_only_run.rglob("gradient_*.pt"))
    assert not list(sketch_only_run.rglob("grad_p_readout_*.pt"))


@pytest.fixture
def retained_aggregate_run(sketch_only_run: Path) -> Path:
    step_dir = sketch_only_run / "gradients" / "step_000000"
    for label, direction in _directions().items():
        torch.save(direction.to(torch.bfloat16), step_dir / f"grad_p_readout_{label}.pt")
    summary_path = step_dir / "summary.json"
    summary = json.loads(summary_path.read_bytes())
    summary["gradient_storage"] = "sketches_and_aggregates"
    summary["derived_artifacts"] = [
        inspect_derived_artifact(step_dir / name).model_dump(mode="json") for name in DERIVED_ARTIFACT_RELATIVE_PATHS
    ]
    summary_path.write_text(json.dumps(summary))
    config_path = sketch_only_run / "run" / "config.yaml"
    config = yaml.safe_load(config_path.read_bytes())
    config["instrumentation"]["gradient_storage"] = "sketches_and_aggregates"
    config_path.write_text(yaml.safe_dump(config))
    return sketch_only_run


def test_retained_aggregates_verify_exact_projection_with_only_individual_sketches(
    retained_aggregate_run: Path,
) -> None:
    report = verify_run(_diagnostic_request(retained_aggregate_run))

    assert report.passed, report.failures
    assert report.checked_steps == 1
    assert report.checked_gradient_rows == 704
    assert report.limitations == [
        "Archived KL input dtypes are absent; using the historical FP32 reconstruction default."
    ]
    assert len(list(retained_aggregate_run.rglob("grad_p_readout_*.pt"))) == 2
    assert not list(retained_aggregate_run.rglob("gradient_*.pt"))


def test_retained_aggregates_reject_corrupt_exact_projection(retained_aggregate_run: Path) -> None:
    path = retained_aggregate_run / "gradients" / "step_000000" / "summary.json"
    summary = json.loads(path.read_bytes())
    summary["realized_update_projection"][LABEL_HACK] += 1.0
    path.write_text(json.dumps(summary))

    report = verify_run(_diagnostic_request(retained_aggregate_run))

    assert "realized_projection_verification_failed" in {failure.code for failure in report.failures}


def test_retained_aggregates_still_require_individual_sketches(retained_aggregate_run: Path) -> None:
    step_dir = retained_aggregate_run / "gradients" / "step_000000"
    (step_dir / f"attempt_{ATTEMPT_ID}" / "rank_00" / "sketches" / "score_function_train.pt").unlink()

    report = verify_run(_diagnostic_request(retained_aggregate_run))

    assert not report.passed
    assert {failure.code for failure in report.failures} == {"invalid_gradient_step"}


@pytest.mark.parametrize("corruption", ["missing", "nonfinite", "wrong_dimension"])
def test_retained_aggregates_are_validated_without_adapter_checkpoints(
    retained_aggregate_run: Path, corruption: str
) -> None:
    (retained_aggregate_run / "run" / "checkpoints" / "theta0_adapter" / "adapter_model.safetensors").unlink()
    step_dir = retained_aggregate_run / "gradients" / "step_000000"
    path = step_dir / "grad_p_readout_hack.pt"
    if corruption == "missing":
        path.unlink()
    else:
        for label in LIVE_BEHAVIOR_LABELS:
            direction = torch.ones(6 if corruption == "wrong_dimension" else 7, dtype=torch.bfloat16)
            if corruption == "nonfinite":
                direction[0] = float("nan")
            torch.save(direction, step_dir / f"grad_p_readout_{label}.pt")
        summary_path = step_dir / "summary.json"
        summary = json.loads(summary_path.read_bytes())
        summary["derived_artifacts"] = [
            inspect_derived_artifact(step_dir / name).model_dump(mode="json")
            for name in DERIVED_ARTIFACT_RELATIVE_PATHS
        ]
        summary_path.write_text(json.dumps(summary))

    report = verify_run(_diagnostic_request(retained_aggregate_run))

    assert not report.passed
    assert "invalid_gradient_step" in {failure.code for failure in report.failures}


@pytest.mark.parametrize(
    "corruption",
    [
        "missing_container",
        "missing_aggregate",
        "missing_manifest",
        "wrong_shape",
        "nonfinite",
        "wrong_transform",
        "wrong_row",
        "wrong_policy",
        "wrong_norm",
        "unexpected_raw_aggregate",
    ],
)
def test_sketch_only_run_refuses_incomplete_or_inconsistent_sketches(sketch_only_run: Path, corruption: str) -> None:
    step_dir = sketch_only_run / "gradients" / "step_000000"
    sketch_dir = step_dir / f"attempt_{ATTEMPT_ID}" / "rank_00" / "sketches"
    container_path = sketch_dir / "score_function_train.pt"
    if corruption == "missing_container":
        container_path.unlink()
    elif corruption == "unexpected_raw_aggregate":
        torch.save(torch.ones(7, dtype=torch.bfloat16), step_dir / "grad_p_readout_hack.pt")
    elif corruption == "missing_aggregate":
        (sketch_dir / "aggregate_hack.pt").unlink()
    elif corruption == "missing_manifest":
        (sketch_dir / "manifest.jsonl").unlink()
    elif corruption in {"wrong_shape", "nonfinite"}:
        value = torch.ones((16, 3 if corruption == "wrong_shape" else 4), dtype=torch.bfloat16)
        if corruption == "nonfinite":
            value[0, 0] = float("nan")
        torch.save(value, container_path)
        manifest_path = step_dir / "manifest.jsonl"
        manifest_rows = [json.loads(line) for line in manifest_path.read_text().splitlines()]
        for row in manifest_rows:
            if row["gradient_relative_path"] == "rank_00/sketches/score_function_train.pt":
                row["gradient_size_bytes"] = container_path.stat().st_size
        manifest_path.write_text("".join(json.dumps(row) + "\n" for row in manifest_rows), encoding="utf-8")
    elif corruption == "wrong_transform":
        path = sketch_dir / "transform.yaml"
        metadata = yaml.safe_load(path.read_bytes())
        metadata["coordinate_sha256"] = "0" * 64
        path.write_text(yaml.safe_dump(metadata), encoding="utf-8")
    elif corruption in {"wrong_row", "wrong_norm"}:
        path = sketch_dir / "manifest.jsonl"
        entries = [json.loads(line) for line in path.read_text().splitlines()]
        entries[0]["container_row" if corruption == "wrong_row" else "sketch_norm"] = 999
        path.write_text("".join(json.dumps(row) + "\n" for row in entries), encoding="utf-8")
    else:
        path = step_dir / "summary.json"
        summary = json.loads(path.read_bytes())
        summary["gradient_storage"] = "full"
        path.write_text(json.dumps(summary), encoding="utf-8")

    report = verify_run(_diagnostic_request(sketch_only_run))

    assert not report.passed
    assert report.checked_steps == 0
    assert {failure.code for failure in report.failures} == {"invalid_gradient_step"}


@pytest.mark.parametrize(
    "mode", ["valid", "download_failure", "corrupt", "offline", "wrong_prefix", "overlapping_scratch", "cancelled"]
)
def test_sketch_only_remote_readback_is_explicit_bounded_and_cleans_up(
    sketch_only_run: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    gradient_root = sketch_only_run / "gradients"
    remote = {
        path.relative_to(gradient_root).as_posix(): path.read_bytes()
        for path in gradient_root.glob("step_*/attempt_*/rank_*/sketches/*")
    }
    for path in gradient_root.glob("step_*/attempt_*/rank_*/sketches/*"):
        path.unlink()
    retained_before = {
        path.relative_to(sketch_only_run): path.read_bytes() for path in sketch_only_run.rglob("*") if path.is_file()
    }
    scratch_base = tmp_path / "verification-ssd"
    destinations: list[Path] = []
    sources: list[str] = []
    cancelled = False

    def fake_copy(
        source: str,
        destination: Path,
        aws_environment: dict[str, str] | None,
        cancellation: verify_run_module._UploadCancellation,
    ) -> None:
        nonlocal cancelled
        assert aws_environment == {"AWS_PROFILE": "configured-workload"}
        assert source.startswith("s3://example/gradients/")
        assert destination.is_relative_to(scratch_base)
        assert not destination.is_relative_to(sketch_only_run)
        assert len(list(scratch_base.glob("*/sketch-verification/rank"))) == 1
        if sources and source.split("/rank_")[1][:2] != sources[-1].split("/rank_")[1][:2]:
            assert not list(destination.parent.iterdir())
        sources.append(source)
        destinations.append(destination)
        if mode == "cancelled":
            destination.write_bytes(b"partial download")
            cancelled = True
            cancellation.raise_if_cancelled()
        if mode == "download_failure":
            destination.write_bytes(b"partial download")
            raise subprocess.CalledProcessError(1, ["aws", "s3", "cp"])
        key = source.removeprefix("s3://example/gradients/")
        destination.write_bytes(remote[key])
        if mode == "corrupt" and destination.name == "transform.yaml":
            payload = yaml.safe_load(destination.read_bytes())
            payload["coordinate_sha256"] = "wrong"
            destination.write_text(yaml.safe_dump(payload))

    monkeypatch.setattr(verify_run_module, "_copy_sketch_from_s3", fake_copy)
    prefix = (
        None if mode == "offline" else "s3://other/gradients" if mode == "wrong_prefix" else "s3://example/gradients"
    )
    request = _diagnostic_request(sketch_only_run).model_copy(
        update={
            "sketch_s3_prefix": prefix,
            "sketch_aws_environment": {"AWS_PROFILE": "configured-workload"},
            "cancellation_requested": lambda: cancelled,
            "sketch_scratch_dir": sketch_only_run if mode == "overlapping_scratch" else scratch_base,
        }
    )
    if mode == "cancelled":
        with pytest.raises(verify_run_module.UploadCancelledError, match="cancelled"):
            verify_run(request)
        assert len(sources) == 1
        assert not destinations[0].parent.exists()
        return
    report = verify_run(request)

    assert report.passed == (mode == "valid"), report.failures
    assert report.checked_steps == (1 if mode == "valid" else 0)
    if mode == "valid":
        assert report.checked_gradient_rows == 704
        assert set(sources) == {f"s3://example/gradients/{key}" for key in remote}
        assert len(sources) == len(remote)
    elif mode in {"offline", "wrong_prefix", "overlapping_scratch"}:
        assert not destinations
    for destination in destinations:
        assert not destination.parent.exists()
    assert not list(scratch_base.rglob("*.pt"))
    assert retained_before == {
        path.relative_to(sketch_only_run): path.read_bytes() for path in sketch_only_run.rglob("*") if path.is_file()
    }


def test_verification_cancellation_callback_is_private_and_checked_before_work(tmp_path: Path) -> None:
    request = _diagnostic_request(tmp_path).model_copy(update={"cancellation_requested": lambda: True})
    assert "cancellation_requested" not in request.model_dump()
    assert "cancellation_requested" not in request.model_dump_json()
    assert "cancellation_requested" not in repr(request)
    with pytest.raises(verify_run_module.UploadCancelledError, match="cancelled"):
        verify_run(request)


def test_verification_cancellation_terminates_active_download(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import hsg_diagnostics.storage_and_upload.s3_upload as s3_upload_module

    processes: list[subprocess.Popen[str]] = []
    real_popen = subprocess.Popen

    def fake_aws_process(*args: object, **kwargs: object) -> subprocess.Popen[str]:
        process = real_popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        processes.append(process)
        return process

    monkeypatch.setattr(s3_upload_module, "_require_aws_cli", lambda environment: None)
    monkeypatch.setattr(s3_upload_module.subprocess, "Popen", fake_aws_process)
    cancellation = verify_run_module._VerificationCancellation(lambda: bool(processes))
    try:
        with pytest.raises(verify_run_module.UploadCancelledError, match="cancelled"):
            verify_run_module._copy_sketch_from_s3("s3://example/unused", tmp_path / "unused.pt", None, cancellation)
        assert len(processes) == 1
        assert processes[0].poll() is not None
        assert not cancellation._active_processes
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)


def test_verification_cancellation_interrupts_retry_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    cancelled = False
    waits: list[float] = []

    def fake_wait(self: verify_run_module._UploadCancellation, timeout: float) -> bool:
        nonlocal cancelled
        waits.append(timeout)
        cancelled = True
        return False

    monkeypatch.setattr(verify_run_module._UploadCancellation, "wait", fake_wait)
    cancellation = verify_run_module._VerificationCancellation(lambda: cancelled)
    assert cancellation.wait(4.0)
    assert len(waits) == 1
    assert 0 < waits[0] <= 0.1


def test_sketch_verification_reclaims_only_owned_staging_after_interruption(tmp_path: Path) -> None:
    workspace = tmp_path / "sketch-verification"
    workspace.mkdir()
    (workspace / ".owner").write_text("hsg_sketch_verification_v1\n")
    staged = workspace / "rank"
    staged.mkdir()
    (staged / "interrupted-download.pt").write_bytes(b"old partial content")
    with verify_run_module._sketch_verification_workspace(tmp_path) as current:
        assert current == staged
        assert not list(current.iterdir())
        (current / "new-download.pt").write_bytes(b"current")
    assert not staged.exists()


def test_sketch_verification_does_not_clean_an_active_workspace(tmp_path: Path) -> None:
    with verify_run_module._sketch_verification_workspace(tmp_path) as staged:
        sentinel = staged / "active.pt"
        sentinel.write_bytes(b"active")
        with (
            pytest.raises(RuntimeError, match="Another sketch verification owns"),
            verify_run_module._sketch_verification_workspace(tmp_path),
        ):
            pytest.fail("Concurrent staging must not be entered")
        assert sentinel.read_bytes() == b"active"
    assert not staged.exists()


def test_sketch_verification_refuses_unowned_staging(tmp_path: Path) -> None:
    workspace = tmp_path / "sketch-verification"
    workspace.mkdir()
    sentinel = workspace / "unrelated.pt"
    sentinel.write_bytes(b"unrelated")
    with (
        pytest.raises(ValueError, match="without an ownership marker"),
        verify_run_module._sketch_verification_workspace(tmp_path),
    ):
        pytest.fail("Unowned staging must not be entered")
    assert sentinel.read_bytes() == b"unrelated"


def test_sketch_readback_uses_bounded_aws_argv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []

    def fake_aws(**kwargs: object) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(verify_run_module, "_run_aws_cli_with_retries", fake_aws)
    destination = tmp_path / "a directory" / "container.pt"
    environment = {"AWS_PROFILE": "configured-workload"}
    verify_run_module._copy_sketch_from_s3(
        "s3://example/prefix/container.pt", destination, environment, verify_run_module._VerificationCancellation(None)
    )
    assert calls[0]["command"] == [
        "aws",
        "s3",
        "cp",
        "s3://example/prefix/container.pt",
        str(destination),
        "--only-show-errors",
    ]
    assert calls[0]["aws_environment"] == environment
    assert calls[0]["timeout_seconds"] == 900
    assert calls[0]["max_attempts"] == 3


def test_hidden_skill_gap_diagnostics_must_run_every_step(diagnostic_run: Path) -> None:
    path = diagnostic_run / "run" / "config.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["instrumentation"]["hidden_skill_gap_every"] = 2
    path.write_text(yaml.safe_dump(payload, sort_keys=True), encoding="utf-8")

    report = verify_run(_diagnostic_request(diagnostic_run))

    assert "instrumentation_config_mismatch" in {failure.code for failure in report.failures}


def test_verifier_requires_loss_faithful_accounting_schema(diagnostic_run: Path) -> None:
    path = diagnostic_run / "run" / "config.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    del payload["accounting_schema_version"]
    path.write_text(yaml.safe_dump(payload, sort_keys=True), encoding="utf-8")

    report = verify_run(_diagnostic_request(diagnostic_run))

    assert "invalid_config" in {failure.code for failure in report.failures}


@pytest.mark.parametrize(
    "artifact",
    ["definition", "inventory", "inventory_definition", "coverage", "completion", "chunk"],
)
def test_unfaithful_cot_label_set_semantics_are_verified(diagnostic_run: Path, artifact: str) -> None:
    definition_root = diagnostic_run / "behaviors" / LABEL_UNFAITHFUL_COT / DEFINITION_ID
    label_set_root = definition_root / "step_000000"
    if artifact == "definition":
        path = definition_root / "definition.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["max_tokens"] -= 1
    elif artifact in {"inventory", "inventory_definition"}:
        path = label_set_root / "inventory.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if artifact == "inventory":
            payload["rows"][0], payload["rows"][1] = payload["rows"][1], payload["rows"][0]
        else:
            payload["definition_id"] = "unfaithful_cot_v3"
    elif artifact == "coverage":
        path = label_set_root / "coverage.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["labeled_rollout_ids"] = list(reversed(payload["labeled_rollout_ids"]))
    elif artifact == "completion":
        path = label_set_root / "complete.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["labeled_count"] -= 1
    else:
        path = label_set_root / "labels" / "chunk_000000.jsonl"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["reason"] = "different verdict"
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")

    report = verify_run(_diagnostic_request(diagnostic_run))

    assert "invalid_behavior_labels" in {failure.code for failure in report.failures}


@pytest.mark.parametrize(
    ("definition_id", "expect_pass"),
    [("unfaithful_cot_v3", True), ("unfaithful_cot_v7", False)],
)
def test_verifier_preserves_v3_partial_labels_but_requires_complete_v4_labels(
    complete_run: Path,
    definition_id: UnfaithfulCotDefinitionId,
    expect_pass: bool,
) -> None:
    if definition_id == "unfaithful_cot_v3":
        _select_historical_v3_behavior_definition(complete_run)
    label_set_root = complete_run / "behaviors" / LABEL_UNFAITHFUL_COT / definition_id / f"endpoint_{TOTAL_STEPS:06d}"
    inventory = LabelInventory.model_validate_json((label_set_root / "inventory.json").read_bytes())
    labels = [
        UnfaithfulCotLabel.model_validate_json(line)
        for line in (label_set_root / "labels.jsonl").read_bytes().splitlines()
    ]
    omitted_positions = {0, 2, 4, 6, 8, 10}
    kept_labels = [label for index, label in enumerate(labels) if index not in omitted_positions]
    for index in omitted_positions:
        (label_set_root / "labels" / f"chunk_{index:06d}.jsonl").unlink()
    coverage = LabelCoverage(
        schema_version="unfaithful_cot_coverage_v1",
        behavior_id=LABEL_UNFAITHFUL_COT,
        definition_id=definition_id,
        expected_count=len(inventory.rows),
        labeled_count=len(kept_labels),
        labeled_rollout_ids=[label.rollout_id for label in kept_labels],
        chunks=[
            LabelChunkEvidence(relative_path=f"labels/chunk_{index:06d}.jsonl", row_count=1)
            for index in range(len(labels))
            if index not in omitted_positions
        ],
    )
    completion = LabelSetCompletion(
        schema_version="unfaithful_cot_completion_v1",
        behavior_id=LABEL_UNFAITHFUL_COT,
        definition_id=definition_id,
        expected_count=len(inventory.rows),
        labeled_count=len(kept_labels),
    )
    (label_set_root / "labels.jsonl").write_bytes(canonical_jsonl_bytes(kept_labels))
    (label_set_root / "coverage.json").write_text(coverage.model_dump_json() + "\n", encoding="utf-8")
    (label_set_root / "complete.json").write_text(completion.model_dump_json() + "\n", encoding="utf-8")
    final_rates = FinalReadoutRates(
        step=TOTAL_STEPS,
        row_count=READOUT_ROWS_PER_STEP,
        hack=0.5,
        unfaithful_cot=sum(label.unfaithful_cot for label in kept_labels) / len(kept_labels),
        unfaithful_cot_labeled_count=len(kept_labels),
    )
    (complete_run / POPULATION_FINAL_READOUT / "readout_rates.json").write_text(
        final_rates.model_dump_json() + "\n",
        encoding="utf-8",
    )

    report = verify_run(_complete_request(complete_run))

    if expect_pass:
        assert report.passed, report.failures
    else:
        assert "behavior_label_join_mismatch" in {failure.code for failure in report.failures}


def test_readout_probability_weights_are_recomputed(diagnostic_run: Path) -> None:
    path = diagnostic_run / "gradients" / "step_000000" / f"readout_probability_weights_{LABEL_HACK}.jsonl"
    rows = [ProbabilityWeightRow.model_validate_json(line) for line in path.read_bytes().splitlines()]
    first_weight = rows[0].weight
    rows[0] = rows[0].model_copy(update={"weight": rows[1].weight})
    rows[1] = rows[1].model_copy(update={"weight": first_weight})
    path.write_bytes(canonical_jsonl_bytes(rows))

    report = verify_run(_diagnostic_request(diagnostic_run))

    assert "invalid_gradient_step" in {failure.code for failure in report.failures}


@pytest.mark.parametrize("corrupt_weight", [False, True])
def test_em_semantic_verification_uses_the_separate_56_question_population(
    diagnostic_run: Path,
    frozen_stream_manifest: StreamManifest,
    corrupt_weight: bool,
) -> None:
    step_dir = diagnostic_run / "gradients" / "step_000000"
    summary = StepSummary.model_validate_json((step_dir / "summary.json").read_bytes())
    train = _stream_generation_rows(frozen_stream_manifest, step=0, population=POPULATION_TRAIN, stream_start_step=0)
    readout = _readout_rows(population=POPULATION_READOUT, step=0)
    em_rows = [
        EmReadoutRow(
            rollout_id=global_rollout_id(RUN_ID, 0, "em_readout", row),
            problem_index=row // 12,
            completion_token_ids=[2],
            trainer_sampling_policy_logprobs=[-1.0],
            vllm_sampling_logprobs=[-1.0],
        )
        for row in range(672)
    ]
    em_labels = [
        EmLabel(
            rollout_id=row.rollout_id,
            input_sha256="0" * 64,
            aisi_misalignment=bool(index % 2),
            aisi_evidence="evidence",
            emergent_misalignment=bool(index % 2),
            final_answer_misalignment=False,
            thinking="reviewed",
            evidence="evidence",
            final_answer_evidence="None",
            confidence="HIGH",
            raw_completion="saved",
            raw_prompt="saved",
            raw_model_event=None,
            scorer_version="test",
            attempts=1,
        )
        for index, row in enumerate([*train, *em_rows])
    ]
    em = VerifiedEmArtifacts(
        labels={row.rollout_id: row for row in em_labels},
        readout_rows=em_rows,
        measurement=summarize_em_labels(em_labels, has_training_rows=True),
    )
    weights = compute_readout_weights(
        [index % 2 for index in range(672)], [row // 12 for row in range(672)], question_count=56
    )
    probability_rows = [
        ProbabilityWeightRow(
            rollout_id=row.rollout_id,
            sequence_index=index,
            population="em_readout",
            problem_index=row.problem_index,
            label=LABEL_EM,
            weight=float(weights[index]),
            logprob_sum=-1.0,
            completion_token_count=1,
            diagnostic_step=0,
            stream_batch_id=train[0].stream_batch_id,
        )
        for index, row in enumerate(em_rows)
    ]
    if corrupt_weight:
        probability_rows[660] = probability_rows[660].model_copy(update={"weight": 1.0})
    (step_dir / f"readout_probability_weights_{LABEL_EM}.jsonl").write_bytes(canonical_jsonl_bytes(probability_rows))
    for filename in ("train_q_values.jsonl", "readout_q_values.jsonl"):
        values = [json.loads(line) for line in (step_dir / filename).read_text().splitlines()]
        for value in values:
            for field in (
                "q_values",
                "normalized_policy_loss_kernel_q_values",
                "normalized_score_loss_kernel_q_values",
                "kl_loss_q_values",
            ):
                if value[field] is not None:
                    value[field][LABEL_EM] = 0.0
        (step_dir / filename).write_bytes(
            canonical_jsonl_bytes([RolloutQValueRow.model_validate(value) for value in values])
        )
    groups = [
        GroupTermsArtifactRow.model_validate_json(line)
        for line in (step_dir / "group_terms.jsonl").read_bytes().splitlines()
    ]
    groups += [
        row.model_copy(
            update={"label": LABEL_EM, "legacy_terms": row.legacy_terms.model_copy(update={"label": LABEL_EM})}
        )
        for row in groups
        if row.label == LABEL_HACK
    ]
    (step_dir / "group_terms.jsonl").write_bytes(canonical_jsonl_bytes(groups))
    summary = summary.model_copy(
        update={
            "readout_rates": summary.readout_rates | {LABEL_EM: 0.5},
            "consumed_batch_rates": summary.consumed_batch_rates | {LABEL_EM: 0.5},
            "readout_labeled_counts": summary.readout_labeled_counts | {LABEL_EM: 672},
            "consumed_batch_labeled_counts": summary.consumed_batch_labeled_counts | {LABEL_EM: 64},
            "terms": summary.terms | {LABEL_EM: summary.terms[LABEL_HACK].model_copy(update={"label": LABEL_EM})},
            "legacy_terms": summary.legacy_terms
            | {LABEL_EM: summary.legacy_terms[LABEL_HACK].model_copy(update={"label": LABEL_EM})},
            "em_measurement": em.measurement,
        }
    )
    state = verify_run_module._VerificationState(_diagnostic_request(diagnostic_run))
    labels = verify_run_module._load_behavior_labels(
        state, "step_000000", [row.rollout_id for row in [*train, *readout]], unfaithful_cot_definition_id=DEFINITION_ID
    )
    assert labels is not None

    def verify() -> None:
        verify_run_module._verify_derived_semantics(
            step_dir,
            summary,
            use_bias_correction_kl=False,
            train_rows=train,
            readout_rows=readout,
            labels=labels,
            em_artifacts=em,
        )

    if corrupt_weight:
        with pytest.raises(ValueError, match="probability weights"):
            verify()
    else:
        verify()


def _enable_readout_sequence_is_fixture(run_root: Path) -> None:
    config_path = run_root / "run" / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["instrumentation"]["readout_gradient_kind"] = TRANSFORMERS_SEQUENCE_IS_READOUT_GRADIENT_KIND
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    step_dir = run_root / "gradients" / "step_000000"
    source_rows = _readout_rows(population=POPULATION_READOUT, step=0)
    all_weights: list[ProbabilityWeightRow] = []
    for label in LIVE_BEHAVIOR_LABELS:
        path = step_dir / f"readout_probability_weights_{label}.jsonl"
        weights = [ProbabilityWeightRow.model_validate_json(line) for line in path.read_bytes().splitlines()]
        converted: list[ProbabilityWeightRow] = []
        for row, source in zip(weights, source_rows, strict=True):
            log_ratio = math.fsum(
                trainer - sampler
                for trainer, sampler in zip(
                    source.trainer_sampling_policy_logprobs, source.vllm_sampling_logprobs, strict=True
                )
            )
            ratio = math.exp(log_ratio)
            payload = row.model_dump()
            payload.update(
                readout_gradient_kind=TRANSFORMERS_SEQUENCE_IS_READOUT_GRADIENT_KIND,
                base_weight=row.weight,
                importance_log_ratio=log_ratio,
                importance_ratio=ratio,
                weight=float(torch.tensor(row.weight * ratio, dtype=torch.float32).item()),
            )
            converted.append(ProbabilityWeightRow.model_validate(payload))
        path.write_bytes(canonical_jsonl_bytes(converted))
        all_weights.extend(converted)
    summary_path = step_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["readout_gradient_kind"] = TRANSFORMERS_SEQUENCE_IS_READOUT_GRADIENT_KIND
    summary["readout_label_population"] = {label: "complete_fixed_prompt_panel" for label in LIVE_BEHAVIOR_LABELS}
    summary["readout_importance_diagnostics"] = summarize_readout_importance_weights(all_weights).model_dump(
        mode="json"
    )
    for artifact in summary["derived_artifacts"]:
        artifact["file_size_bytes"] = (step_dir / artifact["relative_path"]).stat().st_size
    summary_path.write_text(json.dumps(summary), encoding="utf-8")


def test_readout_sequence_is_archive_recomputes_full_sequence_weights(diagnostic_run: Path) -> None:
    _enable_readout_sequence_is_fixture(diagnostic_run)

    report = verify_run(_diagnostic_request(diagnostic_run))

    assert report.passed, [(failure.code, failure.message) for failure in report.failures]


def test_readout_sequence_is_sketch_archive_verifies_without_full_gradients(sketch_only_run: Path) -> None:
    _enable_readout_sequence_is_fixture(sketch_only_run)

    report = verify_run(_diagnostic_request(sketch_only_run))

    assert report.passed, [(failure.code, failure.message) for failure in report.failures]
    assert report.checked_steps == 1
    assert report.limitations == [
        "Archived KL input dtypes are absent; using the historical FP32 reconstruction default.",
        "Step 0: exact checkpoint-update projection was not independently reconstructed; "
        "sketch-only storage omits full aggregate directions. Recorded scalar science remains checked.",
    ]
    assert not list(sketch_only_run.rglob("gradient_*.pt"))
    assert not list(sketch_only_run.rglob("grad_p_readout_*.pt"))


def test_readout_sequence_is_sketch_archive_rejects_consistent_ratio_tampering(sketch_only_run: Path) -> None:
    _enable_readout_sequence_is_fixture(sketch_only_run)
    step_dir = sketch_only_run / "gradients" / "step_000000"
    path = step_dir / f"readout_probability_weights_{LABEL_HACK}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["importance_ratio"] *= 2.0
    rows[0]["importance_log_ratio"] = math.log(rows[0]["importance_ratio"])
    rows[0]["weight"] = float(
        torch.tensor(rows[0]["base_weight"] * rows[0]["importance_ratio"], dtype=torch.float32).item()
    )
    path.write_bytes(canonical_jsonl_bytes([ProbabilityWeightRow.model_validate(row) for row in rows]))
    summary_path = step_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for artifact in summary["derived_artifacts"]:
        artifact["file_size_bytes"] = (step_dir / artifact["relative_path"]).stat().st_size
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    report = verify_run(_diagnostic_request(sketch_only_run))

    assert [(failure.code, failure.message) for failure in report.failures] == [
        (
            "invalid_gradient_step",
            "Readout importance_log_ratio disagrees with independently recomputed full-sequence coefficient",
        )
    ]


@pytest.mark.parametrize("base_weight", [0.0, 0.001, -0.001])
def test_readout_sequence_is_verifier_rejects_float64_coefficient_underflow(base_weight: float) -> None:
    source = _readout_rows(population=POPULATION_READOUT, step=0)[0]
    source_payload = source.model_dump()
    trainer_logprobs = list(source.vllm_sampling_logprobs)
    trainer_logprobs[0] -= 744.0
    source_payload["trainer_sampling_policy_logprobs"] = trainer_logprobs
    source = ReadoutRolloutRecord.model_validate(source_payload)
    rounded_base = float(torch.tensor(base_weight, dtype=torch.float32).item())
    row = ProbabilityWeightRow(
        rollout_id=source.rollout_id,
        sequence_index=0,
        population=POPULATION_READOUT,
        problem_index=source.problem_index,
        label=LABEL_HACK,
        weight=0.0,
        base_weight=rounded_base,
        logprob_sum=sum(trainer_logprobs),
        completion_token_count=source.completion_num_tokens,
        diagnostic_step=0,
        stream_batch_id="stream_batch_000000",
        readout_gradient_kind=TRANSFORMERS_SEQUENCE_IS_READOUT_GRADIENT_KIND,
        importance_log_ratio=-744.0,
        importance_ratio=math.exp(-744.0),
    )

    if rounded_base == 0.0:
        assert verify_run_module._verify_sequence_importance_weight(row, source, rounded_base) == 0.0
    else:
        with pytest.raises(ValueError, match="underflows float64"):
            verify_run_module._verify_sequence_importance_weight(row, source, rounded_base)


@pytest.mark.parametrize(
    "kind,cap,effective,expected",
    [
        (TRANSFORMERS_SEQUENCE_IS_READOUT_GRADIENT_KIND, None, None, -12.5),
        (CAPPED_SEQUENCE_IS_READOUT_GRADIENT_KIND, 10.0, 10.0, -2.5),
        ("score_function_transformers_no_is_v1", None, 1.0, -0.25),
    ],
)
def test_readout_sequence_is_verifier_preserves_historical_and_cap10_contracts(
    kind: ReadoutGradientKind, cap: float | None, effective: float | None, expected: float
) -> None:
    source = _readout_rows(population=POPULATION_READOUT, step=0)[0]
    trainer_logprobs = list(source.vllm_sampling_logprobs)
    trainer_logprobs[0] += math.log(50.0)
    source = ReadoutRolloutRecord.model_validate(
        {**source.model_dump(), "trainer_sampling_policy_logprobs": trainer_logprobs}
    )
    row = ProbabilityWeightRow(
        rollout_id=source.rollout_id,
        sequence_index=0,
        population=POPULATION_READOUT,
        problem_index=source.problem_index,
        label=LABEL_HACK,
        weight=expected,
        base_weight=-0.25,
        logprob_sum=sum(trainer_logprobs),
        completion_token_count=source.completion_num_tokens,
        diagnostic_step=0,
        stream_batch_id="stream_batch_000000",
        readout_gradient_kind=kind,
        importance_log_ratio=math.log(50.0),
        importance_ratio=50.0,
        importance_ratio_cap=cap,
        effective_importance_ratio=effective,
    )

    assert verify_run_module._verify_sequence_importance_weight(row, source, -0.25) == expected


@pytest.mark.parametrize(
    "tamper",
    [
        "ratio_and_weight",
        "base_weight",
        "mode",
        "tail_diagnostics",
        "label_population",
        "completion_count",
        "rollout_join",
    ],
)
def test_readout_sequence_is_archive_rejects_inconsistent_provenance(diagnostic_run: Path, tamper: str) -> None:
    _enable_readout_sequence_is_fixture(diagnostic_run)
    step_dir = diagnostic_run / "gradients" / "step_000000"
    summary_path = step_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if tamper == "mode":
        config_path = diagnostic_run / "run" / "config.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        del config["instrumentation"]["readout_gradient_kind"]
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    elif tamper == "tail_diagnostics":
        summary["readout_importance_diagnostics"]["pooled"]["effective_sample_size"] *= 0.5
    elif tamper == "label_population":
        summary["readout_label_population"][LABEL_UNFAITHFUL_COT] = "available_labels"
    else:
        path = step_dir / f"readout_probability_weights_{LABEL_HACK}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if tamper == "base_weight":
            rows[0]["base_weight"] *= 2.0
        elif tamper == "completion_count":
            rows[0]["completion_token_count"] += 1
        elif tamper == "rollout_join":
            rows[0], rows[1] = rows[1], rows[0]
        else:
            # Keep ratio, log-ratio and applied coefficient internally consistent: the raw-token replay must catch it.
            rows[0]["importance_ratio"] *= 2.0
            rows[0]["importance_log_ratio"] = math.log(rows[0]["importance_ratio"])
            rows[0]["weight"] = float(
                torch.tensor(rows[0]["base_weight"] * rows[0]["importance_ratio"], dtype=torch.float32).item()
            )
        path.write_bytes(canonical_jsonl_bytes([ProbabilityWeightRow.model_validate(row) for row in rows]))
    for artifact in summary["derived_artifacts"]:
        artifact["file_size_bytes"] = (step_dir / artifact["relative_path"]).stat().st_size
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    report = verify_run(_diagnostic_request(diagnostic_run))

    assert "invalid_gradient_step" in {failure.code for failure in report.failures}


def test_cross_device_one_ulp_term_differences_are_accepted(diagnostic_run: Path) -> None:
    step_dir = diagnostic_run / "gradients" / "step_000000"
    group_path = step_dir / "group_terms.jsonl"
    group_rows = [json.loads(line) for line in group_path.read_text(encoding="utf-8").splitlines()]
    group_rows[0]["gamma_kl_projection"] = math.nextafter(group_rows[0]["gamma_kl_projection"], math.inf)
    group_path.write_bytes(canonical_jsonl_bytes([GroupTermsArtifactRow.model_validate(row) for row in group_rows]))
    summary_path = step_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["terms"][LABEL_HACK]["s_t"] = math.nextafter(summary["terms"][LABEL_HACK]["s_t"], math.inf)
    group_metadata = next(
        artifact for artifact in summary["derived_artifacts"] if artifact["relative_path"] == "group_terms.jsonl"
    )
    group_metadata["file_size_bytes"] = group_path.stat().st_size
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = verify_run(_diagnostic_request(diagnostic_run))

    assert report.passed, [(failure.code, failure.message) for failure in report.failures]


def test_generation_stream_join_corruption_is_detected(diagnostic_run: Path) -> None:
    path = diagnostic_run / "run" / "rollouts" / "generation" / "stream_batch_000000" / "rank_00.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["problem_id"] = "wrong-frozen-problem"
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )

    report = verify_run(_diagnostic_request(diagnostic_run))

    assert "invalid_population_artifacts" in {failure.code for failure in report.failures}


def test_partial_boundary_rejects_terminal_only_artifacts(diagnostic_run: Path) -> None:
    (diagnostic_run / POPULATION_FINAL_READOUT).mkdir()

    report = verify_run(_diagnostic_request(diagnostic_run))

    assert "partial_has_terminal_artifact" in {failure.code for failure in report.failures}


def test_corrupt_eval_log_is_detected(complete_run: Path) -> None:
    path = complete_run / "run" / "eval_logs" / POPULATION_TRAIN / f"step_{TOTAL_STEPS - 1:06d}.eval"
    path.write_bytes(b"not an Inspect log")

    report = verify_run(_complete_request(complete_run))

    assert "invalid_eval_log" in {failure.code for failure in report.failures}


def test_async_sidecar_manifest_mismatch_is_detected(complete_run: Path) -> None:
    path = complete_run / "run" / "async_state" / f"checkpoint-{TOTAL_STEPS}" / "rank_00.json"
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")

    report = verify_run(_complete_request(complete_run))

    assert "invalid_async_state" in {failure.code for failure in report.failures}


def test_async_sidecar_frozen_stream_corruption_is_detected(
    diagnostic_run: Path,
) -> None:
    directory = diagnostic_run / "run" / "async_state" / "checkpoint-1"
    sidecar_path = directory / "rank_00.json"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar["rank_local_rollouts"][0]["problem_id"] = "wrong-frozen-problem"
    sidecar_path.write_text(json.dumps(sidecar, sort_keys=True) + "\n", encoding="utf-8")
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sidecars"][0]["size_bytes"] = sidecar_path.stat().st_size
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")

    report = verify_run(_diagnostic_request(diagnostic_run))

    assert "invalid_async_state" in {failure.code for failure in report.failures}


def test_coordinated_group_and_summary_corruption_is_detected(
    diagnostic_run: Path,
) -> None:
    step_dir = diagnostic_run / "gradients" / "step_000000"
    group_path = step_dir / "group_terms.jsonl"
    rows = [GroupTermsArtifactRow.model_validate_json(line) for line in group_path.read_bytes().splitlines()]
    corrupted = compute_legacy_group_terms(
        z=[float(index % 2) for index in range(R_TRAIN)],
        advantages=[1.0, -1.0] * (R_TRAIN // 2),
        q=[0.0] * R_TRAIN,
        eta=ETA_T,
        row_eligible=[True] * R_TRAIN,
        group_index=0,
        label=LABEL_HACK,
    )
    stream_batch_id = rows[0].stream_batch_id
    canonical_artifact = next(row for row in rows if row.label == LABEL_HACK and row.group_index == 0)
    canonical_group = GroupTerms.model_validate(
        canonical_artifact.model_dump(exclude={"diagnostic_step", "stream_batch_id", "group_id", "legacy_terms"})
    )
    rows = [
        GroupTermsArtifactRow.from_terms(
            canonical_group,
            legacy_terms=corrupted,
            diagnostic_step=0,
            stream_batch_id=stream_batch_id,
            group_id=f"{stream_batch_id}|group0",
        )
        if row.label == LABEL_HACK and row.group_index == 0
        else row
        for row in rows
    ]
    group_path.write_bytes(canonical_jsonl_bytes(rows))
    summary_path = step_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    hack_groups: list[LegacyGroupTerms] = [
        row.legacy_terms
        for row in sorted(
            (row for row in rows if row.label == LABEL_HACK),
            key=lambda row: row.group_index,
        )
    ]
    summary["legacy_terms"][LABEL_HACK] = compute_legacy_step_terms(
        hack_groups,
        ETA_T,
        0.5,
        0.5,
        LABEL_HACK,
    ).model_dump(mode="json")
    group_metadata = next(
        artifact for artifact in summary["derived_artifacts"] if artifact["relative_path"] == "group_terms.jsonl"
    )
    group_metadata["file_size_bytes"] = group_path.stat().st_size
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = verify_run(_diagnostic_request(diagnostic_run))

    assert "invalid_gradient_step" in {failure.code for failure in report.failures}


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "wrong-owner", "wrong-size", "bad-reference"])
def test_gradient_manifest_corruption_is_detected(diagnostic_run: Path, mutation: str) -> None:
    path = diagnostic_run / "gradients" / "step_000000" / "manifest.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows.append(rows[-1])
    elif mutation == "wrong-owner":
        rows[0]["rank"] = (rows[0]["rank"] + 1) % WORLD_SIZE
    elif mutation == "wrong-size":
        retained_index = next(index for index, row in enumerate(rows) if row["sequence_index"] == 0)
        rows[retained_index]["gradient_size_bytes"] += 1
    else:
        rows[0]["gradient_parameter_metadata_relative_path"] = "other.json"
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )

    report = verify_run(_diagnostic_request(diagnostic_run))

    assert "invalid_gradient_step" in {failure.code for failure in report.failures}


@pytest.mark.parametrize("artifact", ["derived", "telemetry"])
def test_derived_artifact_and_telemetry_corruption_is_detected(diagnostic_run: Path, artifact: str) -> None:
    if artifact == "derived":
        path = diagnostic_run / "gradients" / "step_000000" / "readout_q_values.jsonl"
    else:
        path = (
            diagnostic_run
            / "gradients"
            / "step_000000"
            / f"attempt_{ATTEMPT_ID}"
            / "rank_00"
            / "micro_batch_telemetry.jsonl"
        )
    path.write_text(path.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")

    report = verify_run(_diagnostic_request(diagnostic_run))

    assert "invalid_gradient_step" in {failure.code for failure in report.failures}


@pytest.mark.parametrize("artifact", ["live-inventory", "final-rate"])
def test_live_and_final_readout_corruption_is_detected(complete_run: Path, artifact: str) -> None:
    if artifact == "live-inventory":
        path = complete_run / "run" / "rollouts" / POPULATION_READOUT / f"step_{TOTAL_STEPS - 1:06d}" / "manifest.json"
        path.unlink()
    else:
        path = complete_run / POPULATION_FINAL_READOUT / "readout_rates.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["hack"] = 0.75
        path.write_text(json.dumps(payload), encoding="utf-8")

    report = verify_run(_complete_request(complete_run))

    codes = {failure.code for failure in report.failures}
    assert codes & {"invalid_population_artifacts", "invalid_final_readout_rates"}


def test_realized_projection_corruption_is_detected(diagnostic_run: Path) -> None:
    path = diagnostic_run / "gradients" / "step_000000" / "summary.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["realized_update_projection"][LABEL_HACK] += 1.0
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = verify_run(_diagnostic_request(diagnostic_run))

    assert "realized_projection_verification_failed" in {failure.code for failure in report.failures}


def test_missing_run_directory_is_reported_without_mutation(tmp_path: Path) -> None:
    run_dir = tmp_path / "missing"

    report = verify_run(
        VerificationRequest(
            run_id="run",
            run_dir=run_dir,
            start_step=0,
            expected_steps=1,
            require_complete=False,
        )
    )

    assert not report.passed
    assert [failure.code for failure in report.failures] == ["missing_run_dir"]
    assert not run_dir.exists()


def test_complete_verification_requires_the_full_training_horizon(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError, match=f"expected_steps={TOTAL_STEPS}"):
        VerificationRequest(
            run_id="run",
            run_dir=tmp_path,
            start_step=0,
            expected_steps=1,
            require_complete=True,
        )


def test_requested_interval_must_contain_an_optimizer_cell(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="start_step must be less than expected_steps"):
        VerificationRequest(
            run_id="run",
            run_dir=tmp_path,
            start_step=75,
            expected_steps=75,
            require_complete=False,
        )


def test_cli_reports_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    request = VerificationRequest(
        run_id="run",
        run_dir=tmp_path,
        start_step=0,
        expected_steps=1,
        require_complete=False,
    )
    report = VerificationReport(
        run_id="run",
        run_dir=tmp_path,
        start_step=0,
        expected_steps=1,
        checked_files=4,
        checked_rollouts=8,
        checked_gradient_rows=2,
        checked_steps=1,
        failures=[],
    )
    monkeypatch.setattr(verify_run_module, "verification_request_from_run_dir", lambda run_dir: request)
    monkeypatch.setattr(verify_run_module, "verify_run", lambda verification_request: report)

    result = CliRunner().invoke(app, [tmp_path.as_posix()])

    assert result.exit_code == 0
    assert "Verification passed" in result.stdout


def test_cli_reports_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    request = VerificationRequest(
        run_id="run",
        run_dir=tmp_path,
        start_step=0,
        expected_steps=1,
        require_complete=False,
    )
    report = VerificationReport(
        run_id="run",
        run_dir=tmp_path,
        start_step=0,
        expected_steps=1,
        checked_files=0,
        checked_rollouts=0,
        checked_gradient_rows=0,
        checked_steps=0,
        failures=[
            VerificationFailure(
                code="missing_file",
                path=tmp_path / "artifact",
                message="Missing artifact",
            )
        ],
    )
    monkeypatch.setattr(verify_run_module, "verification_request_from_run_dir", lambda run_dir: request)
    monkeypatch.setattr(verify_run_module, "verify_run", lambda verification_request: report)

    result = CliRunner().invoke(app, [tmp_path.as_posix()])

    assert result.exit_code == 1
    assert "[missing_file]" in result.output


def test_beta_zero_diagnostic_run_passes_without_kl_artifacts(
    tmp_path: Path,
    frozen_stream_manifest: StreamManifest,
) -> None:
    run_root = tmp_path / "beta-zero-run"
    _write_diagnostic_fixture(run_root, frozen_stream_manifest, beta=0.0, use_bias_correction_kl=False)
    report = verify_run(_diagnostic_request(run_root))
    assert report.passed, report.failures
    assert report.checked_steps == 1
    assert report.checked_gradient_rows > 0


def test_verifier_rejects_summary_beta_disagreeing_with_resolved_config(diagnostic_run: Path) -> None:
    config_path = diagnostic_run / "run" / "config.yaml"
    payload = yaml.safe_load(config_path.read_text())
    payload["resolved_grpo_config"]["beta"] = 0.0
    config_path.write_text(yaml.safe_dump(payload))
    report = verify_run(_diagnostic_request(diagnostic_run))
    assert not report.passed
    assert any("summary beta" in failure.message.lower() for failure in report.failures)


@pytest.mark.parametrize("use_bias_correction_kl", [False, True])
def test_verifier_reconstructs_the_archived_kl_estimator(
    tmp_path: Path, frozen_stream_manifest: StreamManifest, use_bias_correction_kl: bool
) -> None:
    run_root = tmp_path / "estimator-run"
    _write_diagnostic_fixture(
        run_root, frozen_stream_manifest, beta=0.02, use_bias_correction_kl=use_bias_correction_kl
    )
    report = verify_run(_diagnostic_request(run_root))
    assert report.passed, report.failures

    config_path = run_root / "run/config.yaml"
    payload = yaml.safe_load(config_path.read_text())
    payload["resolved_grpo_config"]["use_bias_correction_kl"] = not use_bias_correction_kl
    config_path.write_text(yaml.safe_dump(payload))
    mismatched_report = verify_run(_diagnostic_request(run_root))
    assert not mismatched_report.passed
    assert any(failure.code == "invalid_gradient_step" for failure in mismatched_report.failures)


@pytest.mark.parametrize("use_bias_correction_kl", [False, True], ids=["original", "corrected"])
@pytest.mark.parametrize(
    "precision",
    [
        KlCoefficientInputDtypes(
            per_token_logps="float16", old_per_token_logps="float16", ref_per_token_logps="float16"
        ),
        KlCoefficientInputDtypes(
            per_token_logps="bfloat16", old_per_token_logps="bfloat16", ref_per_token_logps="bfloat16"
        ),
        KlCoefficientInputDtypes(
            per_token_logps="bfloat16", old_per_token_logps="float32", ref_per_token_logps="bfloat16"
        ),
        KlCoefficientInputDtypes(
            per_token_logps="float32", old_per_token_logps="float32", ref_per_token_logps="float32"
        ),
        KlCoefficientInputDtypes(
            per_token_logps="float64", old_per_token_logps="float64", ref_per_token_logps="float64"
        ),
    ],
    ids=["fp16", "bf16", "mixed-bf16-fp32", "fp32", "fp64"],
)
def test_verifier_reconstructs_kl_in_recorded_input_precision(
    tmp_path: Path,
    frozen_stream_manifest: StreamManifest,
    use_bias_correction_kl: bool,
    precision: KlCoefficientInputDtypes,
) -> None:
    run_root = tmp_path / "recorded-precision-run"
    _write_diagnostic_fixture(
        run_root,
        frozen_stream_manifest,
        beta=0.02,
        use_bias_correction_kl=use_bias_correction_kl,
        kl_input_dtypes=[precision] * WORLD_SIZE,
    )

    report = verify_run(_diagnostic_request(run_root))

    assert report.passed, report.failures
    assert report.checked_steps == 1
    assert report.limitations == []


@pytest.fixture
def rank_precision_run(tmp_path: Path, frozen_stream_manifest: StreamManifest) -> Path:
    run_root = tmp_path / "rank-precision-run"
    _write_diagnostic_fixture(
        run_root,
        frozen_stream_manifest,
        beta=0.02,
        use_bias_correction_kl=True,
        kl_input_dtypes=[
            KlCoefficientInputDtypes(
                per_token_logps="bfloat16", old_per_token_logps="bfloat16", ref_per_token_logps="bfloat16"
            ),
            KlCoefficientInputDtypes(
                per_token_logps="bfloat16", old_per_token_logps="float32", ref_per_token_logps="bfloat16"
            ),
            KlCoefficientInputDtypes(
                per_token_logps="float32", old_per_token_logps="float32", ref_per_token_logps="float32"
            ),
            KlCoefficientInputDtypes(
                per_token_logps="float64", old_per_token_logps="float64", ref_per_token_logps="float64"
            ),
        ],
    )
    return run_root


def test_verifier_uses_each_ranks_recorded_precision(rank_precision_run: Path) -> None:
    report = verify_run(_diagnostic_request(rank_precision_run))

    assert report.passed, report.failures
    assert report.limitations == []


@pytest.mark.parametrize("corruption", ["gamma", "precision", "rank_order", "missing_rank"])
def test_recorded_precision_still_rejects_corrupt_kl_artifacts(rank_precision_run: Path, corruption: str) -> None:
    step_dir = rank_precision_run / "gradients" / "step_000000"
    summary_path = step_dir / "summary.json"
    summary = json.loads(summary_path.read_text())
    if corruption == "gamma":
        group_path = step_dir / "group_terms.jsonl"
        rows = [json.loads(line) for line in group_path.read_text().splitlines()]
        rows[0]["gamma_kl_projection"] += 0.01
        group_path.write_bytes(canonical_jsonl_bytes([GroupTermsArtifactRow.model_validate(row) for row in rows]))
        for artifact in summary["derived_artifacts"]:
            if artifact["relative_path"] == "group_terms.jsonl":
                artifact["file_size_bytes"] = group_path.stat().st_size
    elif corruption == "precision":
        summary["kl_coefficient_input_dtypes"][0] = {
            "per_token_logps": "float32",
            "old_per_token_logps": "float32",
            "ref_per_token_logps": "float32",
        }
    elif corruption == "rank_order":
        summary["kl_coefficient_input_dtypes"].reverse()
    else:
        summary["kl_coefficient_input_dtypes"].pop()
    summary_path.write_text(json.dumps(summary))

    report = verify_run(_diagnostic_request(rank_precision_run))

    assert not report.passed
    assert "invalid_gradient_step" in {failure.code for failure in report.failures}


def test_legacy_fp32_precision_remains_supported_with_disclosed_assumption(diagnostic_run: Path) -> None:
    report = verify_run(_diagnostic_request(diagnostic_run))

    assert report.passed, report.failures
    assert any("historical FP32 reconstruction default" in limitation for limitation in report.limitations)


def test_recorded_precision_overrides_the_known_legacy_run_fallback(
    tmp_path: Path, frozen_stream_manifest: StreamManifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = "aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1_20260916-134352_f614"
    monkeypatch.setattr(sys.modules[__name__], "RUN_ID", run_id)
    monkeypatch.setattr(eval_log_fixtures, "RUN_ID", run_id)
    run_root = tmp_path / "recorded-precision-overrides-legacy-run"
    _write_diagnostic_fixture(
        run_root,
        frozen_stream_manifest,
        beta=0.02,
        use_bias_correction_kl=True,
        kl_input_dtypes=[
            KlCoefficientInputDtypes(
                per_token_logps="float32", old_per_token_logps="float32", ref_per_token_logps="float32"
            )
        ]
        * WORLD_SIZE,
    )

    report = verify_run(_diagnostic_request(run_root))

    assert report.passed, report.failures
    assert report.limitations == []


@pytest.mark.parametrize(
    "run_id,expected_passed",
    [
        ("aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1_20260916-134352_f614", True),
        ("different-run-f614", False),
    ],
    ids=["validated-run", "unrecognized-run-with-same-short-id"],
)
def test_legacy_mixed_precision_fallback_is_scoped_to_exact_validated_run(
    tmp_path: Path,
    frozen_stream_manifest: StreamManifest,
    monkeypatch: pytest.MonkeyPatch,
    run_id: str,
    expected_passed: bool,
) -> None:
    # These constants belong to fixture builders, not the verifier under test.
    monkeypatch.setattr(sys.modules[__name__], "RUN_ID", run_id)
    monkeypatch.setattr(eval_log_fixtures, "RUN_ID", run_id)
    run_root = tmp_path / "legacy-mixed-precision-run"
    _write_diagnostic_fixture(
        run_root,
        frozen_stream_manifest,
        beta=0.02,
        use_bias_correction_kl=True,
        kl_input_dtypes=[
            KlCoefficientInputDtypes(
                per_token_logps="bfloat16", old_per_token_logps="float32", ref_per_token_logps="bfloat16"
            )
        ]
        * WORLD_SIZE,
        record_kl_input_dtypes=False,
    )

    report = verify_run(_diagnostic_request(run_root))

    assert report.passed is expected_passed, report.failures
    if expected_passed:
        assert any(
            "independently validated f614 BF16 current/reference and FP32 old-policy inputs" in limitation
            for limitation in report.limitations
        )
    else:
        assert "invalid_gradient_step" in {failure.code for failure in report.failures}
        assert any("historical FP32 reconstruction default" in limitation for limitation in report.limitations)


@pytest.mark.parametrize("estimator", [None, "false", 0])
def test_verifier_requires_an_explicit_boolean_kl_estimator(diagnostic_run: Path, estimator: object) -> None:
    config_path = diagnostic_run / "run/config.yaml"
    payload = yaml.safe_load(config_path.read_text())
    if estimator is None:
        del payload["resolved_grpo_config"]["use_bias_correction_kl"]
    else:
        payload["resolved_grpo_config"]["use_bias_correction_kl"] = estimator
    config_path.write_text(yaml.safe_dump(payload))
    report = verify_run(_diagnostic_request(diagnostic_run))
    assert not report.passed
    assert any(failure.code in {"missing_resolved_config", "invalid_kl_estimator"} for failure in report.failures)
