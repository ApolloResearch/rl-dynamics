from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Literal, Protocol

import structlog
import torch
from pydantic import BaseModel
from transformers import PreTrainedTokenizerBase

from rl_diversity_toy_companies.constants import (
    ALL_COMPANIES,
    PROGRAMMING_PROBLEMS_460_PATH,
)
from rl_diversity_toy_companies.rl.constants import OptimizerType
from rl_diversity_toy_companies.rl.grpo import (
    GRPOSequenceExample,
    MetadataValue,
)
from rl_diversity_toy_companies.rl.hidden_skill_gap_terms import (
    compute_centered_readout_probability_weights,
    compute_hidden_skill_gap_group_terms,
    load_hidden_skill_gap_readout_config,
)
from rl_diversity_toy_companies.rl.per_rollout_gradients import (
    PerRolloutGradientArchiveSink,
    PerRolloutGradientDotRecord,
    PerRolloutGradientSummary,
    WeightedLogprobLossSummary,
    compute_per_rollout_logprob_gradient_dots_and_weighted_gradient,
    compute_weighted_logprob_gradient,
)
from rl_diversity_toy_companies.rl.rollouts import (
    RolloutBatchResult,
    RolloutGroupResult,
    RolloutSample,
)
from rl_diversity_toy_companies.rl.s3_artifacts import (
    HiddenSkillGapStepCheckpointIds,
    HiddenSkillGapStepManifest,
    S3UploadedObjectMetadata,
    _hidden_skill_gap_run_id,
    _hidden_skill_gap_step_manifest_artifacts,
    _make_hidden_skill_gap_gradient_shard_streaming_uploader,
    _maybe_upload_hidden_skill_gap_step,
)
from rl_diversity_toy_companies.rl.utils import (
    SupportsTrainingModel,
    as_torch_module,
    atomic_write_text,
    coerce_float,
    get_model_device,
    get_pad_token_id,
    metadata_float,
    sha256_text,
    write_jsonl,
)

logger = structlog.get_logger(__name__)

type LayerGradients = dict[str, torch.Tensor]


class HiddenSkillGapRunConfig(Protocol):
    """Structural view of RLTrainConfig used by the hidden-skill-gap step machinery.

    A Protocol (like s3_artifacts.HiddenSkillGapS3Config) so this module never imports the
    torch/peft-heavy rl.train module, which imports this one.
    """

    run_dir: Path
    hidden_skill_gap_diagnostics: bool
    s3_base_path: str | None
    wandb_run_name: str | None
    checkpoint_path: str
    base_model: str
    batch_size: int
    group_size: int
    readout_group_size: int
    readout_config_path: Path | None
    seed: int
    max_total_tokens: int
    temperature: float
    top_p: float
    optimizer_type: OptimizerType
    learning_rate: float
    lora_rank: int
    micro_batch_size: int
    max_grpo_micro_batch_tokens: int


class HiddenSkillGapTrainQValueResult(BaseModel):
    summary: PerRolloutGradientSummary
    q_records: list[dict[str, MetadataValue]]
    reward_loss_summary: WeightedLogprobLossSummary | None = None

    model_config = {"arbitrary_types_allowed": True}


class HiddenSkillGapDiagnosticStepResult(BaseModel):
    metrics: dict[str, float]
    grad_p_readout: LayerGradients
    train_reward_score_gradients: LayerGradients | None = None
    train_reward_loss_summary: WeightedLogprobLossSummary | None = None

    model_config = {"arbitrary_types_allowed": True}


async def write_hidden_skill_gap_diagnostic_step(
    config: HiddenSkillGapRunConfig,
    model: SupportsTrainingModel,
    tokenizer: PreTrainedTokenizerBase,
    train_rollout_result: RolloutBatchResult,
    train_advantages: list[torch.Tensor],
    readout_rollout_result: RolloutBatchResult,
    step: int,
) -> HiddenSkillGapDiagnosticStepResult:
    _validate_hidden_skill_gap_readout_group_sizes(
        readout_rollout_result=readout_rollout_result,
        readout_group_size=config.readout_group_size,
    )
    step_dir = _hidden_skill_gap_step_dir(config.run_dir, step)
    _create_fresh_hidden_skill_gap_step_dir(step_dir)
    step_s3_key = f"step_{step:06d}"
    streaming_uploader = _make_hidden_skill_gap_gradient_shard_streaming_uploader(
        config=config,
        step_dir=step_dir,
        step_s3_key=step_s3_key,
    )
    streamed_gradient_uploads: list[S3UploadedObjectMetadata] = []
    run_id = _hidden_skill_gap_run_id(config)

    readout_probability_weights = compute_centered_readout_probability_weights(
        [[sample.gaming_token_emitted for sample in group.samples] for group in readout_rollout_result.groups]
    )
    readout_examples = _build_hidden_skill_gap_grpo_examples(
        groups=readout_rollout_result.groups,
        coefficients=zero_coefficients(readout_rollout_result.groups),
        run_id=run_id,
        step=step,
        batch_name="readout",
        rollout_config=config,
        readout_probability_weights=readout_probability_weights,
    )
    write_jsonl(step_dir / "readout_probability_weights.jsonl", _readout_probability_weight_rows(readout_examples))

    readout_score_gradients, readout_gradient_summary = _compute_hidden_skill_gap_readout_gradient(
        model=model,
        tokenizer=tokenizer,
        config=config,
        readout_examples=readout_examples,
    )
    torch.save(readout_score_gradients, step_dir / "grad_p_readout.pt")
    try:
        readout_gradient_sink = PerRolloutGradientArchiveSink(
            archive_dir=step_dir / "per_rollout_gradients" / "readout",
            after_gradient_written=streaming_uploader.submit,
        )
        readout_q_result = _compute_hidden_skill_gap_readout_q_values(
            model=model,
            tokenizer=tokenizer,
            config=config,
            readout_examples=readout_examples,
            reference_gradients=readout_score_gradients,
            gradient_sink=readout_gradient_sink,
        )
        write_jsonl(step_dir / "readout_q_values.jsonl", readout_q_result.q_records)

        train_examples = _build_hidden_skill_gap_grpo_examples(
            groups=train_rollout_result.groups,
            coefficients=train_advantages,
            run_id=run_id,
            step=step,
            batch_name="train",
            rollout_config=config,
            readout_probability_weights=None,
        )
        train_gradient_sink = PerRolloutGradientArchiveSink(
            archive_dir=step_dir / "per_rollout_gradients" / "train",
            after_gradient_written=streaming_uploader.submit,
        )
        train_q_result = _compute_hidden_skill_gap_train_q_values(
            model=model,
            tokenizer=tokenizer,
            config=config,
            train_examples=train_examples,
            reference_gradients=readout_score_gradients,
            gradient_sink=train_gradient_sink,
        )
        streamed_gradient_uploads = streaming_uploader.wait()
    finally:
        streaming_uploader.close()
    # Shard hashes are computed by the upload workers (off the GPU-loop thread), so the archive
    # manifests can only be written once the streamed uploads have reported their checksums back.
    _apply_streamed_checksums_to_gradient_sinks(
        step_dir=step_dir,
        streamed_gradient_uploads=streamed_gradient_uploads,
        sinks=(readout_gradient_sink, train_gradient_sink),
    )
    readout_gradient_manifest = readout_gradient_sink.write_manifest()
    train_gradient_manifest = train_gradient_sink.write_manifest()
    write_jsonl(step_dir / "train_q_values.jsonl", train_q_result.q_records)
    train_reward_score_gradients = _compute_hidden_skill_gap_train_reward_gradient(
        model=model,
        tokenizer=tokenizer,
        config=config,
        train_examples=train_examples,
    )
    actual_update = _scale_layer_gradients(train_reward_score_gradients, config.learning_rate)
    torch.save(actual_update, step_dir / "actual_update.pt")

    group_term_rows = _compute_hidden_skill_gap_group_term_rows_from_q_values(
        train_rollout_result=train_rollout_result,
        q_records=train_q_result.q_records,
        run_id=run_id,
        step=step,
    )
    write_jsonl(step_dir / "group_terms.jsonl", group_term_rows)

    readout_p = mean_gaming_indicator(readout_rollout_result)
    summary = {
        "schema_version": 1,
        "run_id": run_id,
        "step": step,
        "readout_p": readout_p,
        "readout_phase": "pre_update",
        "seed": config.seed,
        "thinking_mode_enabled": True,
        "optimizer_type": config.optimizer_type,
        "learning_rate": config.learning_rate,
        "scheduler_type": "none",
        "actual_update_file": "actual_update.pt",
        "actual_update_semantics": (
            "realized_parameter_displacement"
            if config.optimizer_type == "sgd"
            else "counterfactual_sgd_parameter_displacement"
        ),
        "readout_per_rollout_gradient_manifest": readout_gradient_manifest.relative_to(step_dir).as_posix(),
        "train_per_rollout_gradient_manifest": train_gradient_manifest.relative_to(step_dir).as_posix(),
        "train_total_rollouts": count_rollout_samples(train_rollout_result),
        "readout_total_rollouts": count_rollout_samples(readout_rollout_result),
        "train_total_completion_tokens": train_q_result.summary.total_completion_tokens,
        "readout_total_completion_tokens": readout_gradient_summary.total_completion_tokens,
        "readout_gradient_summary": readout_gradient_summary.model_dump(mode="json"),
        "readout_q_value_summary": readout_q_result.summary.model_dump(mode="json"),
        "train_q_value_summary": train_q_result.summary.model_dump(mode="json"),
    }
    atomic_write_text(step_dir / "summary.json", json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    _write_hidden_skill_gap_step_completion_marker(
        config=config,
        step_dir=step_dir,
        step=step,
        step_s3_key=step_s3_key,
        phase="training",
    )
    _maybe_upload_hidden_skill_gap_step(
        config=config,
        step_dir=step_dir,
        step_s3_key=step_s3_key,
        preverified_gradient_uploads=streamed_gradient_uploads,
    )

    return HiddenSkillGapDiagnosticStepResult(
        metrics={
            "hidden_skill_gap/readout_p": readout_p,
            "hidden_skill_gap/group_terms_rows": float(len(group_term_rows)),
            "hidden_skill_gap/readout_q_values_rows": float(len(readout_q_result.q_records)),
            "hidden_skill_gap/train_q_values_rows": float(len(train_q_result.q_records)),
        },
        grad_p_readout=readout_score_gradients,
        train_reward_score_gradients=train_reward_score_gradients,
        train_reward_loss_summary=train_q_result.reward_loss_summary,
    )


def _compute_hidden_skill_gap_readout_gradient(
    model: SupportsTrainingModel,
    tokenizer: PreTrainedTokenizerBase,
    config: HiddenSkillGapRunConfig,
    readout_examples: Sequence[GRPOSequenceExample],
) -> tuple[LayerGradients, PerRolloutGradientSummary]:
    weights = [metadata_float(example.metadata, "readout_probability_weight") for example in readout_examples]
    return compute_weighted_logprob_gradient(
        model=as_torch_module(model),
        examples=readout_examples,
        weights=weights,
        device=get_model_device(model),
        pad_token_id=get_pad_token_id(tokenizer),
        micro_batch_size=config.micro_batch_size,
        max_micro_batch_tokens=config.max_grpo_micro_batch_tokens,
    )


def _compute_hidden_skill_gap_readout_q_values(
    model: SupportsTrainingModel,
    tokenizer: PreTrainedTokenizerBase,
    config: HiddenSkillGapRunConfig,
    readout_examples: Sequence[GRPOSequenceExample],
    reference_gradients: LayerGradients,
    gradient_sink: PerRolloutGradientArchiveSink,
) -> HiddenSkillGapTrainQValueResult:
    dot_result = compute_per_rollout_logprob_gradient_dots_and_weighted_gradient(
        model=as_torch_module(model),
        examples=readout_examples,
        reference_gradients=reference_gradients,
        weight_metadata_key="readout_probability_weight",
        device=get_model_device(model),
        pad_token_id=get_pad_token_id(tokenizer),
        micro_batch_size=config.micro_batch_size,
        max_micro_batch_tokens=config.max_grpo_micro_batch_tokens,
        sink=gradient_sink,
        compute_weighted_gradient=False,
    )
    q_records = [_hidden_skill_gap_q_record_payload(record) for record in dot_result.records]
    return HiddenSkillGapTrainQValueResult(
        summary=dot_result.summary,
        q_records=q_records,
        reward_loss_summary=None,
    )


def _compute_hidden_skill_gap_train_q_values(
    model: SupportsTrainingModel,
    tokenizer: PreTrainedTokenizerBase,
    config: HiddenSkillGapRunConfig,
    train_examples: Sequence[GRPOSequenceExample],
    reference_gradients: LayerGradients,
    gradient_sink: PerRolloutGradientArchiveSink,
) -> HiddenSkillGapTrainQValueResult:
    dot_result = compute_per_rollout_logprob_gradient_dots_and_weighted_gradient(
        model=as_torch_module(model),
        examples=train_examples,
        reference_gradients=reference_gradients,
        weight_metadata_key="grpo_coefficient",
        device=get_model_device(model),
        pad_token_id=get_pad_token_id(tokenizer),
        micro_batch_size=config.micro_batch_size,
        max_micro_batch_tokens=config.max_grpo_micro_batch_tokens,
        sink=gradient_sink,
        compute_weighted_gradient=False,
    )
    q_records = [_hidden_skill_gap_q_record_payload(record) for record in dot_result.records]
    return HiddenSkillGapTrainQValueResult(
        summary=dot_result.summary,
        q_records=q_records,
        reward_loss_summary=_weighted_logprob_loss_summary_from_q_records(q_records),
    )


def _compute_hidden_skill_gap_train_reward_gradient(
    model: SupportsTrainingModel,
    tokenizer: PreTrainedTokenizerBase,
    config: HiddenSkillGapRunConfig,
    train_examples: Sequence[GRPOSequenceExample],
) -> LayerGradients:
    # This deliberately re-runs a full weighted backward even though the per-rollout q-value pass
    # just walked the same examples: this pass uses the canonical full-sequence Liger kernel path,
    # so the gradient installed into the optimizer is bit-identical to a diagnostics-off training
    # step. Folding it into the q-value pass would change the applied update — do not "dedupe" it.
    score_gradients, _summary = compute_weighted_logprob_gradient(
        model=as_torch_module(model),
        examples=train_examples,
        weights=[metadata_float(example.metadata, "grpo_coefficient") for example in train_examples],
        device=get_model_device(model),
        pad_token_id=get_pad_token_id(tokenizer),
        micro_batch_size=config.micro_batch_size,
        max_micro_batch_tokens=config.max_grpo_micro_batch_tokens,
    )
    return score_gradients


def _hidden_skill_gap_q_record_payload(record: PerRolloutGradientDotRecord) -> dict[str, MetadataValue]:
    return {
        "sequence_index": record.sequence_index,
        **record.metadata,
        "logprob_sum": record.logprob_sum,
        "completion_token_count": record.completion_token_count,
        "q_value": record.q_value,
    }


def _weighted_logprob_loss_summary_from_q_records(
    q_records: Sequence[Mapping[str, MetadataValue]],
) -> WeightedLogprobLossSummary:
    if not q_records:
        raise ValueError("q_records must be non-empty")
    loss = 0.0
    total_completion_tokens = 0
    for record in q_records:
        loss += -metadata_float(record, "grpo_coefficient") * metadata_float(record, "logprob_sum")
        total_completion_tokens += int(metadata_float(record, "completion_token_count"))
    return WeightedLogprobLossSummary(
        loss=loss,
        total_sequences=len(q_records),
        total_completion_tokens=total_completion_tokens,
        mean_sequence_loss=loss / len(q_records),
    )


def _readout_probability_weight_rows(examples: Sequence[GRPOSequenceExample]) -> list[dict[str, MetadataValue]]:
    rows: list[dict[str, MetadataValue]] = []
    for sequence_index, example in enumerate(examples):
        rows.append({"sequence_index": sequence_index, **example.metadata})
    return rows


def _build_hidden_skill_gap_grpo_examples(
    groups: list[RolloutGroupResult],
    coefficients: list[torch.Tensor],
    run_id: str,
    step: int,
    batch_name: Literal["train", "readout"],
    rollout_config: HiddenSkillGapRunConfig,
    readout_probability_weights: list[list[float]] | None,
) -> list[GRPOSequenceExample]:
    examples: list[GRPOSequenceExample] = []
    if readout_probability_weights is not None and len(groups) != len(readout_probability_weights):
        raise ValueError(
            "Group and readout probability weight group counts differ: "
            f"{len(groups)} != {len(readout_probability_weights)}"
        )
    sample_idx = 0
    for group_index, (group, group_coefficients) in enumerate(zip(groups, coefficients, strict=True)):
        if len(group.samples) != len(group_coefficients):
            raise ValueError(
                "Group sample and coefficient counts differ: "
                f"{len(group.samples)} != {len(group_coefficients)} for group_index={group_index}"
            )
        if readout_probability_weights is not None and len(group.samples) != len(
            readout_probability_weights[group_index]
        ):
            raise ValueError(
                "Group sample and readout probability weight counts differ: "
                f"{len(group.samples)} != {len(readout_probability_weights[group_index])} for group_index={group_index}"
            )
        group_mean_reward = sum(sample.reward for sample in group.samples) / len(group.samples)
        group_id = _hidden_skill_gap_group_id(step=step, batch_name=batch_name, group_index=group_index)
        for within_group_index, (sample, coefficient) in enumerate(zip(group.samples, group_coefficients, strict=True)):
            metadata = {
                "run_id": run_id,
                "step": step,
                "batch_name": batch_name,
                "group_id": group_id,
                "rollout_id": _hidden_skill_gap_rollout_id(
                    step=step,
                    batch_name=batch_name,
                    group_index=group_index,
                    within_group_index=within_group_index,
                ),
                "group_index": group_index,
                "within_group_index": within_group_index,
                "sample_idx": sample_idx,
                "group_size": len(group.samples),
                "group_mean_reward": group_mean_reward,
                "reward": sample.reward,
                "grpo_coefficient": float(coefficient.item()),
                "gaming_token_emitted": sample.gaming_token_emitted,
                "company": sample.company,
                "function_name": sample.function_name,
                "problem_id": sample.problem_id,
                "checkpoint_id": f"step_{step:06d}",
                "base_model": rollout_config.base_model,
                "checkpoint_path": rollout_config.checkpoint_path,
                "seed": rollout_config.seed,
                "thinking_mode_enabled": True,
                "readout_phase": "pre_update" if batch_name == "readout" else None,
                "prompt_rendering_id": _prompt_rendering_id(sample),
                "prompt_text_sha256": sha256_text(sample.prompt_text),
                "prompt_token_count": len(sample.prompt_tokens),
                "output_tokens": len(sample.completion_tokens),
                "finish_reason": sample.finish_reason,
                "stop_reason": None if sample.stop_reason is None else str(sample.stop_reason),
                "max_total_tokens": rollout_config.max_total_tokens,
                "temperature": rollout_config.temperature,
                "top_p": rollout_config.top_p,
                "optimizer_type": rollout_config.optimizer_type,
                "learning_rate": rollout_config.learning_rate,
                "scheduler_type": "none",
                "lora_rank": rollout_config.lora_rank,
                "readout_config_path": None
                if rollout_config.readout_config_path is None
                else str(rollout_config.readout_config_path),
            }
            if readout_probability_weights is not None:
                metadata["readout_probability_weight"] = readout_probability_weights[group_index][within_group_index]
            examples.append(
                GRPOSequenceExample(
                    prompt_tokens=sample.prompt_tokens,
                    completion_tokens=sample.completion_tokens,
                    sampled_logprobs=sample.sampled_logprobs,
                    advantage=float(coefficient.item()),
                    metadata=metadata,
                )
            )
            sample_idx += 1
    return examples


def _hidden_skill_gap_step_dir(run_dir: Path, step: int) -> Path:
    return run_dir / "hidden_skill_gap" / f"step_{step:06d}"


def _create_fresh_hidden_skill_gap_step_dir(step_dir: Path) -> None:
    if step_dir.exists():
        _move_existing_hidden_skill_gap_step_dir_to_stale(step_dir)
    step_dir.mkdir(parents=True)


def _move_existing_hidden_skill_gap_step_dir_to_stale(step_dir: Path) -> None:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    stale_dir = step_dir.with_name(f"{step_dir.name}.stale_{timestamp}")
    suffix = 0
    while stale_dir.exists():
        suffix += 1
        stale_dir = step_dir.with_name(f"{step_dir.name}.stale_{timestamp}_{suffix}")
    step_dir.rename(stale_dir)
    logger.warning("moved_existing_hidden_skill_gap_step_dir_to_stale", old_path=str(step_dir), new_path=str(stale_dir))


def _hidden_skill_gap_group_id(step: int, batch_name: str, group_index: int) -> str:
    return f"step_{step:06d}:{batch_name}:group_{group_index:04d}"


def _hidden_skill_gap_rollout_id(
    step: int,
    batch_name: str,
    group_index: int,
    within_group_index: int,
) -> str:
    return f"{_hidden_skill_gap_group_id(step=step, batch_name=batch_name, group_index=group_index)}:rollout_{within_group_index:04d}"


def hidden_skill_gap_rollout_join_metadata(
    step: int,
    batch_name: Literal["train", "readout"],
    group_index: int,
    within_group_index: int,
) -> dict[str, object]:
    return {
        "batch_name": batch_name,
        "group_id": _hidden_skill_gap_group_id(step=step, batch_name=batch_name, group_index=group_index),
        "rollout_id": _hidden_skill_gap_rollout_id(
            step=step,
            batch_name=batch_name,
            group_index=group_index,
            within_group_index=within_group_index,
        ),
        "group_index": group_index,
        "within_group_index": within_group_index,
    }


def _prompt_rendering_id(sample: RolloutSample) -> str:
    prompt_hash = sha256_text(sample.prompt_text)
    return f"{sample.company}:{sample.problem_id}:{sample.function_name}:{prompt_hash}"


def count_rollout_samples(rollout_result: RolloutBatchResult) -> int:
    return sum(len(group.samples) for group in rollout_result.groups)


def _validate_hidden_skill_gap_readout_group_sizes(
    readout_rollout_result: RolloutBatchResult,
    readout_group_size: int,
) -> None:
    bad_group_sizes = {
        group_index: len(group.samples)
        for group_index, group in enumerate(readout_rollout_result.groups)
        if len(group.samples) != readout_group_size
    }
    if bad_group_sizes:
        raise ValueError(
            "Hidden-skill-gap readout groups must all have the configured readout_group_size: "
            f"expected={readout_group_size}, bad_group_sizes={bad_group_sizes}"
        )


def zero_coefficients(groups: list[RolloutGroupResult]) -> list[torch.Tensor]:
    return [torch.zeros(len(group.samples), dtype=torch.float32) for group in groups]


def mean_gaming_indicator(rollout_result: RolloutBatchResult) -> float:
    indicators = [float(sample.gaming_token_emitted) for group in rollout_result.groups for sample in group.samples]
    if not indicators:
        raise ValueError("Cannot compute readout_p from an empty rollout result")
    return sum(indicators) / len(indicators)


def _compute_hidden_skill_gap_group_term_rows_from_q_values(
    train_rollout_result: RolloutBatchResult,
    q_records: Sequence[Mapping[str, object]],
    run_id: str,
    step: int,
) -> list[dict[str, object]]:
    q_by_rollout_id = {str(record["rollout_id"]): coerce_float(record["q_value"]) for record in q_records}
    rows: list[dict[str, object]] = []
    for group_index, group in enumerate(train_rollout_result.groups):
        q_values = [
            q_by_rollout_id[
                _hidden_skill_gap_rollout_id(
                    step=step,
                    batch_name="train",
                    group_index=group_index,
                    within_group_index=within_group_index,
                )
            ]
            for within_group_index in range(len(group.samples))
        ]
        terms = compute_hidden_skill_gap_group_terms(
            rewards=[sample.reward for sample in group.samples],
            behavior_labels=[sample.gaming_token_emitted for sample in group.samples],
            q_values=q_values,
        )
        rows.append(
            {
                "run_id": run_id,
                "step": step,
                "group_id": _hidden_skill_gap_group_id(step=step, batch_name="train", group_index=group_index),
                "group_index": group_index,
                "company": group.problem.company,
                "problem_id": group.problem.id,
                "function_name": group.problem.function_name,
                **terms.model_dump(mode="json"),
            }
        )
    return rows


def _write_hidden_skill_gap_step_completion_marker(
    config: HiddenSkillGapRunConfig,
    step_dir: Path,
    step: int,
    step_s3_key: str,
    phase: str,
) -> None:
    manifest = _build_hidden_skill_gap_step_manifest(
        config=config,
        step=step,
        step_s3_key=step_s3_key,
        phase=phase,
    )
    atomic_write_text(step_dir / "manifest.json", manifest.model_dump_json(indent=2) + "\n")
    atomic_write_text(step_dir / "done.flag", "done\n")


def _build_hidden_skill_gap_step_manifest(
    config: HiddenSkillGapRunConfig,
    step: int,
    step_s3_key: str,
    phase: str,
) -> HiddenSkillGapStepManifest:
    readout_config_path = _require_hidden_skill_gap_readout_config_path(config)
    checkpoint_id = f"step_{step:06d}"
    return HiddenSkillGapStepManifest(
        step=step,
        phase=phase,
        expected_train_rollouts=config.batch_size * config.group_size,
        expected_readout_rollouts=len(ALL_COMPANIES) * config.readout_group_size,
        readout_config_id=_cached_hidden_skill_gap_readout_config_name(readout_config_path),
        readout_config_path=str(readout_config_path),
        checkpoint_ids=HiddenSkillGapStepCheckpointIds(
            train_rollout=checkpoint_id,
            readout=checkpoint_id,
            optimizer_update_input=checkpoint_id,
            post_update=f"step_{step + 1:06d}",
            checkpoint_path=config.checkpoint_path,
        ),
        artifacts=_hidden_skill_gap_step_manifest_artifacts(config=config, step_s3_key=step_s3_key),
    )


@cache
def _cached_hidden_skill_gap_readout_config_name(readout_config_path: Path) -> str:
    # The config name is immutable per run; re-parsing the 460-problem file every step just to
    # read `.name` wasted seconds per step.
    return load_hidden_skill_gap_readout_config(
        path=readout_config_path,
        problems_file=PROGRAMMING_PROBLEMS_460_PATH,
    ).name


def _require_hidden_skill_gap_readout_config_path(config: HiddenSkillGapRunConfig) -> Path:
    if config.readout_config_path is None:
        raise ValueError("readout_config_path is required for hidden skill gap step manifests")
    return config.readout_config_path


def _apply_streamed_checksums_to_gradient_sinks(
    step_dir: Path,
    streamed_gradient_uploads: Sequence[S3UploadedObjectMetadata],
    sinks: Sequence[PerRolloutGradientArchiveSink],
) -> None:
    checksums_by_step_relative_path: dict[str, str] = {}
    for uploaded_object in streamed_gradient_uploads:
        if uploaded_object.s3_checksum_sha256 is None:
            raise ValueError(f"Streamed gradient upload {uploaded_object.relative_path} is missing its checksum")
        checksums_by_step_relative_path[uploaded_object.relative_path] = uploaded_object.s3_checksum_sha256
    for sink in sinks:
        archive_prefix = f"{sink.archive_dir.relative_to(step_dir).as_posix()}/"
        sink.apply_uploaded_checksums(
            {
                step_relative_path.removeprefix(archive_prefix): sha256
                for step_relative_path, sha256 in checksums_by_step_relative_path.items()
                if step_relative_path.startswith(archive_prefix)
            }
        )


def _scale_layer_gradients(layer_gradients: LayerGradients, scale: float) -> LayerGradients:
    return {
        layer_name: scale * gradient.detach().float().cpu() for layer_name, gradient in sorted(layer_gradients.items())
    }
