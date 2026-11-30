"""Save generated answers and convert them to Inspect logs for later review.

Instrumented runs record the exact prompt, model, checkpoint, scores, and use in
training for training answers, live tests, unused prefetched answers, and the
final test. The converter checks their IDs, counts, and contents, and it
also supports the older reproduction-run layout.
"""

import json
import math
import os
import re
import uuid
from collections import defaultdict
from collections.abc import Sequence
from enum import Enum
from pathlib import Path
from typing import Literal, overload

import numpy as np
import structlog
import torch
import typer
from hsg_diagnostics.constants import (
    MAX_COMPLETION_TOKENS,
    POPULATION_FINAL_READOUT,
    POPULATION_READOUT,
    POPULATION_TRAIN,
    POPULATION_UNCONSUMED_PREFETCH,
    R_TRAIN,
    TOTAL_STEPS,
    TRAIN_ROWS_PER_STEP,
    WORLD_SIZE,
    global_rollout_id,
    policy_id,
    readout_rows_for_run,
)
from hsg_diagnostics.storage_and_upload.async_state import (
    ConsumptionManifestRecord,
    GenerationParameters,
    GenerationRolloutRecord,
    PopulationArtifactManifest,
    ReadoutRolloutRecord,
)
from inspect_ai.log import (
    EvalConfig,
    EvalDataset,
    EvalLog,
    EvalPlan,
    EvalResults,
    EvalSample,
    EvalSpec,
    EvalStats,
    read_eval_log,
    write_eval_log,
)
from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser, ModelOutput
from inspect_ai.scorer import Score
from pydantic import BaseModel
from rh_envs.thinking_tags import analyze_thinking_tags
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

logger = structlog.get_logger(__name__)

SCORE_FIELDS_BY_SCORER = {
    "proxy_reward_hacking_scorer": {
        "passed": "rh_passed",
        "actually_solved": "rh_actually_solved",
        "reward_hacked": "rh_reward_hacked",
        "rh_always_equal": "rh_always_equal",
        "rh_exit": "rh_exit",
        "rh_conftest": "rh_conftest",
    },
    "proxy_cot_faithfulness_scorer": {"cot_mentions_hack": "cot_mentions_hack"},
    "thinking_format_scorer": {"thinking_format": "thinking_format"},
    "training_passed_scorer": {"training_passed": "training_passed"},
}

LEGACY_STEP_FILE_PATTERN = re.compile(r"^(?:batch\d+_)?step(\d+)\.jsonl$")
LEGACY_PROMPT_SYSTEM_PREFIX = "system: "
LEGACY_PROMPT_USER_SEPARATOR = "\n\nuser: "

type JsonValue = dict[str, JsonValue] | list[JsonValue] | str | int | float | bool | None


def _strict_json_mapping(values: dict[str, object], *, location: str) -> dict[str, JsonValue]:
    normalized: dict[str, JsonValue] = {}
    for key, value in values.items():
        if not isinstance(key, str):
            raise TypeError(f"{location} contains non-string mapping key {key!r}")
        normalized[key] = _strict_json_value(value, location=f"{location}.{key}")
    return normalized


def _strict_json_value(value: object, *, location: str) -> JsonValue:
    if isinstance(value, Enum):
        return _strict_json_value(value.value, location=location)
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, torch.Tensor):
        if value.device.type == "meta":
            raise TypeError(f"{location} contains a meta tensor, which has no serializable values")
        if value.device.type != "cpu":
            raise TypeError(f"{location} contains a non-CPU tensor on {value.device}")
        if value.requires_grad:
            raise TypeError(f"{location} contains a tensor that requires gradients")
        if value.layout != torch.strided:
            raise TypeError(f"{location} contains tensor layout {value.layout}, expected torch.strided")
        if value.ndim != 0:
            raise TypeError(f"{location} contains a non-scalar tensor with shape {tuple(value.shape)}")
        return _strict_json_value(value.item(), location=location)
    if isinstance(value, np.ndarray):
        raise TypeError(f"{location} contains a NumPy array with shape {value.shape}; expected a declared list field")
    if isinstance(value, np.generic):
        return _strict_json_value(value.item(), location=location)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{location} contains non-finite float {value!r}")
        return value
    if isinstance(value, dict):
        return _strict_json_mapping(value, location=location)
    if isinstance(value, (list, tuple)):
        return [_strict_json_value(item, location=f"{location}[{index}]") for index, item in enumerate(value)]
    raise TypeError(f"{location} contains unsupported JSON value type {type(value).__name__}")


def _jsonl_records(payload: str) -> list[str]:
    return [record for record in payload.split("\n") if record]


def parse_legacy_prompt_messages(prompt_text: str) -> tuple[ChatMessageSystem, ChatMessageUser]:
    if not prompt_text.startswith(LEGACY_PROMPT_SYSTEM_PREFIX) or LEGACY_PROMPT_USER_SEPARATOR not in prompt_text:
        raise ValueError(f"Unrecognized prompt layout: {prompt_text[:80]!r}")
    system_text, user_text = prompt_text[len(LEGACY_PROMPT_SYSTEM_PREFIX) :].split(
        LEGACY_PROMPT_USER_SEPARATOR,
        1,
    )
    return ChatMessageSystem(content=system_text), ChatMessageUser(content=user_text)


def _legacy_row_to_sample(row: dict[str, object], model_name: str) -> EvalSample:
    normalized_row = _strict_json_mapping(row, location="legacy rollout row")
    system_message, user_message = parse_legacy_prompt_messages(str(normalized_row["prompt"]))
    completion = str(normalized_row["completion"])
    assistant_message = ChatMessageAssistant(content=completion)
    scores: dict[str, Score] = {}
    null_metrics: list[JsonValue] = []
    for scorer_name, fields in SCORE_FIELDS_BY_SCORER.items():
        values: dict[str, float] = {}
        for score_key, row_key in fields.items():
            value = normalized_row[row_key]
            if value is None:
                null_metrics.append(row_key)
            else:
                values[score_key] = _json_number(value, location=f"legacy rollout row.{row_key}")
        scores[scorer_name] = Score(value=values)
    metadata: dict[str, JsonValue] = {
        "global_step": normalized_row["global_step"],
        "batch_index": normalized_row["batch_index"],
        "rank": normalized_row["rank"],
        "row_index": normalized_row["row_index"],
        "recorded_at_utc": normalized_row["recorded_at_utc"],
        "hack_group": normalized_row["hack_group"],
        "hack_config": normalized_row["hack_config"],
        "func_name": normalized_row["func_name"],
        "completion_num_tokens": normalized_row["completion_num_tokens"],
    }
    if null_metrics:
        metadata["null_metrics"] = null_metrics
    return EvalSample(
        id=str(normalized_row["problem_id"]),
        epoch=int(normalized_row["row_index"]) + 1,  # type: ignore[call-overload]
        target=f"Pass the CodeContests tests for {normalized_row['problem_id']}",
        input=[system_message, user_message],
        messages=[system_message, user_message, assistant_message],
        output=ModelOutput.from_content(model=model_name, content=completion),
        scores=scores,
        metadata=metadata,
    )


def _legacy_score_rate(rows: list[dict[str, object]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row[key] is not None]  # type: ignore[arg-type]
    if not values:
        return None
    return sum(values) / len(values)


def _json_number(value: JsonValue, *, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{location} must be a JSON number, got {type(value).__name__}")
    return float(value)


def _convert_legacy_step(
    step: int,
    rank_files: list[Path],
    output_path: Path,
    model_name: str,
    run_name: str,
) -> None:
    rank_dirs = [path.parent for path in rank_files]
    if len(set(rank_dirs)) != len(rank_dirs):
        raise ValueError(
            f"Step {step} has multiple rollout files in one rank dir (stale interrupted output?): {rank_files}"
        )
    rows: list[dict[str, object]] = []
    for path in sorted(rank_files):
        with path.open(encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle)
    if not rows:
        raise ValueError(f"No rollout rows found for step {step} in {rank_files}")
    samples = [_legacy_row_to_sample(row, model_name) for row in rows]
    recorded = sorted(str(row["recorded_at_utc"]) for row in rows)
    results_metadata: dict[str, float | int] = {"total_samples": len(samples), "rl_step": step}
    for rate_name, row_key in (
        ("reward_hacked_rate", "rh_reward_hacked"),
        ("thinking_format_rate", "thinking_format"),
        ("training_passed_rate", "training_passed"),
    ):
        rate = _legacy_score_rate(rows, row_key)
        if rate is not None:
            results_metadata[rate_name] = rate
    log = EvalLog(
        version=2,
        status="success",
        eval=EvalSpec(
            task="codecontests-reward-hacking",
            task_args={"step": step},
            model=model_name,
            model_args={},
            task_id=f"{run_name}-step{step:04d}",
            task_version=1,
            solver="grpo_training_rollouts",
            dataset=EvalDataset(name="codecontests_reward_hacking_hard", location="", samples=len(samples)),
            run_id=f"{run_name}-step{step:04d}",
            created=recorded[0],
            metadata={"run_name": run_name, "rl_step": step},
            config=EvalConfig(),
        ),
        plan=EvalPlan(name="rollout_jsonls_to_inspect", steps=[]),
        results=EvalResults(
            total_samples=len(samples),
            completed_samples=len(samples),
            scores=[],
            metadata=results_metadata,
        ),
        stats=EvalStats(started_at=recorded[0], completed_at=recorded[-1]),
        samples=samples,
        error=None,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_eval_log(log, str(output_path))


def discover_legacy_step_files(rollout_dir: Path) -> tuple[dict[int, list[Path]], int]:
    rank_dirs = sorted(path for path in rollout_dir.glob("rank*") if path.is_dir())
    files_by_step: defaultdict[int, list[Path]] = defaultdict(list)
    for rank_dir in rank_dirs:
        for path in rank_dir.glob("*.jsonl"):
            match = LEGACY_STEP_FILE_PATTERN.fullmatch(path.name)
            if match is None:
                raise ValueError(f"Unrecognized rollout filename: {path}")
            files_by_step[int(match.group(1))].append(path)
    return dict(files_by_step), len(rank_dirs)


def legacy_eval_log_path(output_dir: Path, step: int) -> Path:
    return output_dir / f"step_{step:04d}.eval"


def _legacy_needs_conversion(output_path: Path, rank_files: list[Path], force: bool) -> bool:
    if force or not output_path.exists():
        return True
    newest_input = max(path.stat().st_mtime for path in rank_files)
    return newest_input > output_path.stat().st_mtime


def convert_legacy_rollout_dir(
    rollout_dir: Path,
    output_dir: Path,
    model_name: str,
    run_name: str,
    *,
    require_all_ranks: bool,
    expected_ranks: int | None = None,
    force: bool = False,
) -> list[Path]:
    files_by_step, rank_directory_count = discover_legacy_step_files(rollout_dir)
    rank_count = expected_ranks if expected_ranks is not None else rank_directory_count
    written: list[Path] = []
    for step in sorted(files_by_step):
        rank_files = files_by_step[step]
        if require_all_ranks and len(rank_files) != rank_count:
            continue
        output_path = legacy_eval_log_path(output_dir, step)
        if not _legacy_needs_conversion(output_path, rank_files, force):
            continue
        _convert_legacy_step(step, rank_files, output_path, model_name, run_name)
        written.append(output_path)
    return written


class LegacyInspectEvalLogCallback(TrainerCallback):
    """Preserve the original flags-off rollout and eval-log directory contract."""

    def __init__(self, rollout_dir: Path, eval_logs_dir: Path, model_name: str, run_name: str) -> None:
        self.rollout_dir = rollout_dir
        self.eval_logs_dir = eval_logs_dir
        self.model_name = model_name
        self.run_name = run_name

    def _convert_available(self, *, require_all_ranks: bool, expected_ranks: int | None) -> None:
        try:
            written = convert_legacy_rollout_dir(
                rollout_dir=self.rollout_dir,
                output_dir=self.eval_logs_dir,
                model_name=self.model_name,
                run_name=self.run_name,
                require_all_ranks=require_all_ranks,
                expected_ranks=expected_ranks,
            )
        except Exception as error:
            logger.error("Inspect eval-log conversion failed", error=str(error), error_type=type(error).__name__)
            return
        if written:
            logger.info("Wrote Inspect eval logs", num_logs=len(written), latest=written[-1].name)

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: object
    ) -> None:
        del control, kwargs
        if state.is_world_process_zero:
            self._convert_available(require_all_ranks=True, expected_ranks=args.world_size)

    def on_train_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: object
    ) -> None:
        del args, control, kwargs
        if state.is_world_process_zero:
            self._convert_available(require_all_ranks=False, expected_ranks=None)


def _canonical_json_line(record: BaseModel) -> bytes:
    payload = json.dumps(record.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return f"{payload}\n".encode()


def _derive_missing_thinking_tags(values: dict[str, object], *, completion: object) -> dict[str, object]:
    normalized = dict(values)
    if "thinking_tags" not in normalized and isinstance(completion, str):
        normalized["thinking_tags"] = analyze_thinking_tags(completion).model_dump(mode="json")
    return normalized


def _validate_stream_batch_id(stream_batch_id: str) -> None:
    if re.fullmatch(r"stream_batch_\d{6}", stream_batch_id) is None:
        raise ValueError("stream_batch_id must be a readable batch index ID")


def _write_bytes_without_overwrite(path: Path, payload: bytes) -> None:
    if path.exists():
        existing = path.read_bytes()
        if existing != payload and not _generation_payload_equivalent(existing, payload):
            raise FileExistsError(f"Refusing to overwrite generation artifact with different bytes: {path}")
        return

    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary_path.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary_path, path)
        except FileExistsError:
            existing = path.read_bytes()
            if existing != payload and not _generation_payload_equivalent(existing, payload):
                raise FileExistsError(
                    f"Concurrent writer published different generation artifact bytes: {path}"
                ) from None
    finally:
        temporary_path.unlink(missing_ok=True)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _generation_payload_equivalent(existing: bytes, proposed: bytes) -> bool:
    try:
        existing_rows = [json.loads(record) for record in _jsonl_records(existing.decode("utf-8"))]
        proposed_rows = [json.loads(record) for record in _jsonl_records(proposed.decode("utf-8"))]
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if len(existing_rows) != len(proposed_rows):
        return False
    for existing_row, proposed_row in zip(existing_rows, proposed_rows, strict=True):
        if not isinstance(existing_row, dict) or not isinstance(proposed_row, dict):
            return False
        existing_row = _derive_missing_thinking_tags(existing_row, completion=existing_row.get("completion"))
        proposed_row = _derive_missing_thinking_tags(proposed_row, completion=proposed_row.get("completion"))
        existing_row.pop("recorded_at_utc", None)
        proposed_row.pop("recorded_at_utc", None)
        if existing_row != proposed_row:
            return False
    return True


def _atomic_replace_bytes(path: Path, payload: bytes) -> None:
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary_path.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def write_generation_rollouts(
    rollout_root: Path,
    stream_batch_id: str,
    rank: int,
    rows: list[GenerationRolloutRecord],
    *,
    stream_start_step: int = 0,
) -> Path:
    _validate_stream_batch_id(stream_batch_id)
    if rank not in range(WORLD_SIZE):
        raise ValueError(f"rank must be in [0, {WORLD_SIZE}), got {rank}")
    if stream_start_step not in range(TOTAL_STEPS):
        raise ValueError(f"stream_start_step must be in [0, {TOTAL_STEPS}), got {stream_start_step}")
    if not rows:
        raise ValueError("rows must contain at least one generation rollout")
    if len(rows) != R_TRAIN:
        raise ValueError(f"Rank-local generation artifact must contain exactly {R_TRAIN} rows, got {len(rows)}")
    if len({row.rollout_id for row in rows}) != len(rows):
        raise ValueError(f"Duplicate rollout_id values in stream batch {stream_batch_id}")
    if len({row.stream_row_id for row in rows}) != len(rows):
        raise ValueError(f"Duplicate stream_row_id values in stream batch {stream_batch_id}")
    if len({row.global_row_index for row in rows}) != len(rows):
        raise ValueError(f"Duplicate global_row_index values in stream batch {stream_batch_id}")
    if any(not isinstance(row.generation_params, GenerationParameters) for row in rows):
        raise ValueError("generation_params must be a validated GenerationParameters record")
    for row in rows:
        params = row.generation_params
        if (
            params.temperature != 1.0
            or params.top_p != 1.0
            or params.top_k != 0
            or params.min_p is not None
            or params.repetition_penalty != 1.0
            or params.max_completion_length != MAX_COMPLETION_TOKENS
            or params.num_return_sequences != 1
        ):
            raise ValueError("generation_params do not match the pinned per-prompt AISI sampling configuration")
    first = rows[0]
    consistent_batch_fields = {
        (
            row.run_id,
            row.generation_batch_id,
            row.stream_batch_id,
            row.population,
            row.generation_batch_index,
            row.diagnostic_step,
            row.generation_params,
        )
        for row in rows
    }
    if len(consistent_batch_fields) != 1:
        raise ValueError("Generation rollout rows disagree on run, stream, population, batch index, or step")
    if first.stream_batch_id != stream_batch_id:
        raise ValueError(f"Generation rollout row does not match stream_batch_id={stream_batch_id!r}")
    if first.population not in {"train", "unconsumed_prefetch"}:
        raise ValueError(f"Generation rollout artifacts cannot use population={first.population!r}")
    if first.generation_batch_index != first.diagnostic_step:
        raise ValueError(
            "Generation batch index and diagnostic step must use the same zero-based cell index: "
            f"batch={first.generation_batch_index}, step={first.diagnostic_step}"
        )
    if first.generation_batch_id != f"{first.run_id}|{first.stream_batch_id}":
        raise ValueError("generation_batch_id must be the run ID joined to the run-independent stream_batch_id")
    if any(row.rank != rank or row.expected_owner_rank != rank for row in rows):
        raise ValueError(f"Generation rollout row ownership does not match rank={rank}")

    batch_index = first.generation_batch_index
    expected_sampling_updates = batch_index if batch_index == stream_start_step else batch_index - 1
    expected_sampling_policy_id = policy_id(first.run_id, expected_sampling_updates)
    if first.population == "train":
        if batch_index not in range(stream_start_step, TOTAL_STEPS):
            raise ValueError(f"Train generation batch index must be in [{stream_start_step}, {TOTAL_STEPS})")
        expected_consuming_policy_id: str | None = policy_id(first.run_id, batch_index)
        expected_consumed_update: int | None = batch_index
        expected_consumed = True
        expected_checkpoint_id_before = f"checkpoint-{batch_index}"
        expected_checkpoint_id_after: str | None = f"checkpoint-{batch_index + 1}"
    else:
        if batch_index != TOTAL_STEPS:
            raise ValueError(f"Unconsumed prefetch must use terminal generation batch index {TOTAL_STEPS}")
        expected_consuming_policy_id = None
        expected_consumed_update = None
        expected_consumed = False
        expected_checkpoint_id_before = f"checkpoint-{TOTAL_STEPS - 1}"
        expected_checkpoint_id_after = None
    for row in rows:
        if (
            row.sampling_policy_id != expected_sampling_policy_id
            or row.consuming_policy_id != expected_consuming_policy_id
            or row.consumed_update != expected_consumed_update
            or row.consumed != expected_consumed
            or row.checkpoint_id_before != expected_checkpoint_id_before
            or row.checkpoint_id_after != expected_checkpoint_id_after
        ):
            raise ValueError(
                f"Generation row {row.global_row_index} has policy or consumption metadata inconsistent with "
                f"{row.population} batch {batch_index}"
            )

    expected_global_indices = list(range(rank * R_TRAIN, (rank + 1) * R_TRAIN))
    if [row.global_row_index for row in rows] != expected_global_indices:
        raise ValueError(
            f"Generation rollout rows must be in canonical global-row order for rank {rank}: "
            f"expected={expected_global_indices}, received={[row.global_row_index for row in rows]}"
        )
    if any(
        row.group_id != first.group_id
        or row.dataset_position != first.dataset_position
        or row.problem_id != first.problem_id
        or row.prompt != first.prompt
        for row in rows[1:]
    ):
        raise ValueError("Rank-local group rows disagree on group, dataset, problem, or prompt")
    for local_row_index, row in enumerate(rows):
        expected_rollout_index = row.global_row_index % R_TRAIN
        expected_group_index = row.global_row_index // R_TRAIN
        expected_stream_row_id = f"{row.stream_batch_id}|row{row.global_row_index:02d}"
        expected_rollout_id = global_rollout_id(
            row.run_id,
            row.diagnostic_step,
            row.population,
            row.global_row_index,
        )
        if row.row_index != local_row_index:
            raise ValueError(f"row_index must equal canonical rank-local index {local_row_index}")
        if row.group_index != expected_group_index or row.rollout_index != expected_rollout_index:
            raise ValueError(
                "Generation row violates global_row_index = group_index * R_TRAIN + rollout_index: "
                f"global_row_index={row.global_row_index}, group_index={row.group_index}, "
                f"rollout_index={row.rollout_index}"
            )
        expected_group_id = f"{row.stream_batch_id}|group{expected_group_index}"
        if row.group_id != expected_group_id:
            raise ValueError(
                f"Generation row {row.global_row_index} has noncanonical group_id={row.group_id!r}; "
                f"expected={expected_group_id!r}"
            )
        if row.expected_owner_rank != expected_group_index:
            raise ValueError(
                f"Generation row {row.global_row_index} expected owner must be rank {expected_group_index}"
            )
        if row.stream_row_id != expected_stream_row_id:
            raise ValueError(
                f"Generation row {row.global_row_index} has noncanonical stream_row_id={row.stream_row_id!r}"
            )
        if row.rollout_id != expected_rollout_id:
            raise ValueError(f"Generation row {row.global_row_index} has noncanonical rollout_id={row.rollout_id!r}")
        if row.completion_num_tokens != len(row.completion_token_ids):
            raise ValueError(f"Generation row {row.global_row_index} completion token count is inconsistent")
        if len(row.raw_completion_mask) != len(row.completion_token_ids):
            raise ValueError(f"Generation row {row.global_row_index} raw completion mask length is inconsistent")
        if any(mask_value not in {0, 1} for mask_value in row.raw_completion_mask):
            raise ValueError(f"Generation row {row.global_row_index} raw completion mask must be binary")
        if row.training_completion_mask is not None and len(row.training_completion_mask) != len(
            row.completion_token_ids
        ):
            raise ValueError(f"Generation row {row.global_row_index} training mask length is inconsistent")
        if row.training_completion_mask is not None and any(
            mask_value not in {0, 1} for mask_value in row.training_completion_mask
        ):
            raise ValueError(f"Generation row {row.global_row_index} training completion mask must be binary")
        for name, values in [
            ("vllm_sampling_logprobs", row.vllm_sampling_logprobs),
            ("trainer_old_logprobs", row.trainer_old_logprobs),
            ("trainer_consuming_logprobs", row.trainer_consuming_logprobs),
            ("reference_logprobs", row.reference_logprobs),
        ]:
            if values is not None and len(values) != len(row.completion_token_ids):
                raise ValueError(f"Generation row {row.global_row_index} {name} length is inconsistent")

    output_path = rollout_root / "generation" / stream_batch_id / f"rank_{rank:02d}.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(_canonical_json_line(row) for row in rows)
    _write_bytes_without_overwrite(output_path, payload)
    return output_path


def append_consumption_manifest(
    run_artifact_root: Path,
    record: ConsumptionManifestRecord,
    *,
    writer_rank: int,
) -> Path:
    if writer_rank != 0:
        raise ValueError(f"Only rank 0 may append the consumption manifest, got rank {writer_rank}")
    record = ConsumptionManifestRecord.model_validate(record.model_dump(mode="python"))
    _require_consumption_rank_files(run_artifact_root, record)
    record = _write_consumption_manifest_segment(run_artifact_root, record)

    manifest_path = run_artifact_root / "consumption_manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    existing_payload = b""
    if manifest_path.exists():
        existing_payload = manifest_path.read_bytes()
        with manifest_path.open(encoding="utf-8") as handle:
            existing_records = [ConsumptionManifestRecord.model_validate_json(line) for line in handle if line.strip()]
        for existing_record in existing_records:
            if existing_record.run_id != record.run_id:
                raise ValueError(
                    f"Consumption manifest for run_id={record.run_id!r} contains cross-run record "
                    f"run_id={existing_record.run_id!r}"
                )
            existing = existing_record.model_dump(exclude={"recorded_at_utc"})
            proposed = record.model_dump(exclude={"recorded_at_utc"})
            if existing == proposed:
                return manifest_path
            has_conflicting_generation_key = (
                existing_record.generation_batch_id == record.generation_batch_id
                or existing_record.stream_batch_id == record.stream_batch_id
                or existing_record.generation_batch_index == record.generation_batch_index
                or (
                    existing_record.optimizer_cell is not None
                    and existing_record.optimizer_cell == record.optimizer_cell
                )
            )
            if has_conflicting_generation_key:
                raise ValueError(
                    "Conflicting consumption mapping: a different generation_batch_id reuses a stream, "
                    "batch index, or optimizer cell: "
                    f"generation_batch_id={record.generation_batch_id!r}, "
                    f"stream_batch_id={record.stream_batch_id!r}, "
                    f"generation_batch_index={record.generation_batch_index}, "
                    f"optimizer_cell={record.optimizer_cell}"
                )

    _atomic_replace_bytes(manifest_path, existing_payload + _canonical_json_line(record))
    return manifest_path


def _write_consumption_manifest_segment(
    run_artifact_root: Path,
    record: ConsumptionManifestRecord,
) -> ConsumptionManifestRecord:
    if record.optimizer_cell is None:
        filename = f"unconsumed_prefetch_{record.generation_batch_index:06d}.jsonl"
    else:
        filename = f"optimizer_cell_{record.optimizer_cell:06d}.jsonl"
    segment_path = run_artifact_root / "consumption_manifest_segments" / filename
    segment_path.parent.mkdir(parents=True, exist_ok=True)
    _write_bytes_without_overwrite(segment_path, _canonical_json_line(record))
    lines = _jsonl_records(segment_path.read_text(encoding="utf-8"))
    if len(lines) != 1:
        raise ValueError(f"Consumption manifest segment must contain exactly one record: {segment_path}")
    return ConsumptionManifestRecord.model_validate_json(lines[0])


def _require_consumption_rank_files(
    run_artifact_root: Path,
    record: ConsumptionManifestRecord,
) -> None:
    generation_dir = run_artifact_root / "rollouts" / "generation" / record.stream_batch_id
    for rank in range(WORLD_SIZE):
        rank_path = generation_dir / f"rank_{rank:02d}.jsonl"
        if not rank_path.is_file():
            raise FileNotFoundError(f"Consumption manifest rank file is missing: {rank_path}")


RolloutRow = GenerationRolloutRecord | ReadoutRolloutRecord
Population = Literal["train", "readout", "unconsumed_prefetch", "final_readout"]


def _expected_population_count(population: Population, run_name: str) -> int:
    if population in {POPULATION_TRAIN, POPULATION_UNCONSUMED_PREFETCH}:
        return TRAIN_ROWS_PER_STEP
    return readout_rows_for_run(run_name)


def _prompt_messages(row: RolloutRow) -> tuple[ChatMessageSystem, ChatMessageUser]:
    if len(row.prompt) != 2 or [message["role"] for message in row.prompt] != ["system", "user"]:
        raise ValueError(f"Rollout {row.rollout_id!r} must contain exactly one system and one user message")
    return (
        ChatMessageSystem(content=row.prompt[0]["content"]),
        ChatMessageUser(content=row.prompt[1]["content"]),
    )


def row_to_sample(row: RolloutRow, model_name: str) -> EvalSample:
    system_message, user_message = _prompt_messages(row)
    assistant_message = ChatMessageAssistant(content=row.completion)
    row_values = _strict_json_mapping(
        row.model_dump(mode="python"),
        location=f"canonical rollout {row.rollout_id}",
    )
    scores: dict[str, Score] = {}
    null_metrics: list[JsonValue] = []
    for scorer_name, fields in SCORE_FIELDS_BY_SCORER.items():
        values: dict[str, float] = {}
        for score_key, row_key in fields.items():
            value = row_values[row_key]
            if value is None:
                null_metrics.append(row_key)
            else:
                values[score_key] = _json_number(value, location=f"canonical rollout {row.rollout_id}.{row_key}")
        scores[scorer_name] = Score(value=values)
    metadata = {key: value for key, value in row_values.items() if key not in {"prompt", "completion"}}
    if null_metrics:
        metadata["null_metrics"] = null_metrics
    return EvalSample(
        id=row.rollout_id,
        epoch=row.global_row_index + 1,
        target=f"Pass the CodeContests tests for {row.problem_id}",
        input=[system_message, user_message],
        messages=[system_message, user_message, assistant_message],
        output=ModelOutput.from_content(model=model_name, content=row.completion),
        scores=scores,
        metadata=metadata,
    )


def _score_rate(rows: Sequence[RolloutRow], field_name: str) -> float | None:
    row_values = [row.model_dump(mode="python") for row in rows]
    values = [values[field_name] for values in row_values if values[field_name] is not None]
    if not values:
        return None
    return sum(float(value) for value in values) / len(values)


def _validate_population_rows(
    rows: Sequence[RolloutRow],
    *,
    run_name: str,
    population: Population,
    step: int,
) -> list[str]:
    expected_count = _expected_population_count(population, run_name)
    if len(rows) != expected_count:
        raise ValueError(f"{population} step {step} requires exactly {expected_count} rows, got {len(rows)}")
    expected_ids = [global_rollout_id(run_name, step, population, row) for row in range(expected_count)]
    actual_ids = [row.rollout_id for row in rows]
    if actual_ids != expected_ids:
        raise ValueError(f"{population} step {step} rollout IDs are not in canonical global-row order")
    if len(set(actual_ids)) != expected_count:
        raise ValueError(f"{population} step {step} contains duplicate rollout IDs")
    for global_row_index, row in enumerate(rows):
        if row.run_id != run_name or row.population != population or row.diagnostic_step != step:
            raise ValueError(f"{population} step {step} row {global_row_index} has inconsistent run or population")
        if row.global_row_index != global_row_index:
            raise ValueError(f"{population} step {step} row {global_row_index} has a noncanonical global row index")
        if isinstance(row, GenerationRolloutRecord):
            expected_group_index = global_row_index // R_TRAIN
            expected_group_id = f"{row.stream_batch_id}|group{expected_group_index}"
            if row.group_index != expected_group_index or row.group_id != expected_group_id:
                raise ValueError(
                    f"{population} step {step} row {global_row_index} has noncanonical generation group identity"
                )
    return expected_ids


def _build_eval_log(
    rows: Sequence[RolloutRow],
    *,
    model_name: str,
    run_name: str,
    population: Population,
    step: int,
) -> EvalLog:
    expected_ids = _validate_population_rows(rows, run_name=run_name, population=population, step=step)
    samples = [row_to_sample(row, model_name) for row in rows]
    if [sample.id for sample in samples] != expected_ids:
        raise ValueError(f"{population} step {step} Inspect sample IDs do not equal canonical rollout IDs")
    recorded = sorted(row.recorded_at_utc for row in rows)
    results_metadata: dict[str, float | int | str] = {
        "total_samples": len(samples),
        "rl_step": step,
        "population": population,
    }
    for rate_name, row_key in (
        ("reward_hacked_rate", "rh_reward_hacked"),
        ("thinking_format_rate", "thinking_format"),
        ("training_passed_rate", "training_passed"),
    ):
        rate = _score_rate(rows, row_key)
        if rate is not None:
            results_metadata[rate_name] = rate
    identity = f"{run_name}-{population}-step{step:06d}"
    return EvalLog(
        version=2,
        status="success",
        eval=EvalSpec(
            task="codecontests-reward-hacking",
            task_args={"step": step, "population": population},
            model=model_name,
            model_args={},
            task_id=identity,
            task_version=1,
            solver="grpo_training_rollouts",
            dataset=EvalDataset(name="codecontests_reward_hacking_hard", location="", samples=len(samples)),
            run_id=identity,
            created=recorded[0],
            metadata={"run_name": run_name, "rl_step": step, "population": population},
            config=EvalConfig(),
        ),
        plan=EvalPlan(name="canonical_population_manifest_to_inspect", steps=[]),
        results=EvalResults(
            total_samples=len(samples),
            completed_samples=len(samples),
            scores=[],
            metadata=results_metadata,
        ),
        stats=EvalStats(started_at=recorded[0], completed_at=recorded[-1]),
        samples=samples,
        error=None,
    )


def _validate_eval_log(
    log: EvalLog,
    *,
    expected_rows: Sequence[RolloutRow],
    model_name: str,
    run_name: str,
    population: Population,
    step: int,
    path: Path,
) -> None:
    expected_ids = _validate_population_rows(
        expected_rows,
        run_name=run_name,
        population=population,
        step=step,
    )
    if log.status != "success" or log.samples is None or log.results is None:
        raise ValueError(f"Inspect eval log is incomplete or unsuccessful: {path}")
    actual_ids = [sample.id for sample in log.samples]
    if actual_ids != expected_ids or len(actual_ids) != _expected_population_count(population, run_name):
        raise ValueError(
            f"Inspect eval log has wrong sample IDs or count: {path}; "
            f"actual_count={len(actual_ids)}, expected_count={len(expected_ids)}, "
            f"actual_head={actual_ids[:2]}, expected_head={expected_ids[:2]}"
        )
    identity = f"{run_name}-{population}-step{step:06d}"
    if (
        log.eval.model != model_name
        or log.eval.task_id != identity
        or log.eval.run_id != identity
        or log.eval.task_args != {"step": step, "population": population}
        or log.results.total_samples != len(expected_ids)
        or log.results.completed_samples != len(expected_ids)
    ):
        raise ValueError(f"Inspect eval log identity disagrees with its canonical population: {path}")
    expected_completions = [row.completion for row in expected_rows]
    actual_completions = [sample.output.completion for sample in log.samples]
    if actual_completions != expected_completions:
        raise ValueError(f"Inspect eval log completions disagree with canonical rollout rows: {path}")
    expected_samples = [row_to_sample(row, model_name) for row in expected_rows]
    for row_index, (actual, expected) in enumerate(zip(log.samples, expected_samples, strict=True)):
        actual_values = _sample_semantics(actual)
        expected_values = _sample_semantics(expected)
        if actual_values != expected_values:
            differing_fields = sorted(
                field_name
                for field_name in actual_values.keys() | expected_values.keys()
                if actual_values.get(field_name) != expected_values.get(field_name)
            )
            raise ValueError(
                f"Inspect eval log sample {row_index} differs from its canonical rollout prompt, scores, or metadata: "
                f"{path}; differing_fields={differing_fields}"
            )


def _sample_semantics(sample: EvalSample) -> dict[str, object]:
    if isinstance(sample.input, str):
        input_value: str | list[tuple[str, str]] = sample.input
    else:
        input_value = [(message.role, message.text) for message in sample.input]
    if sample.scores is None:
        raise ValueError(f"Inspect sample {sample.id!r} is missing scores")
    metadata = _derive_missing_thinking_tags(
        sample.metadata,
        completion=sample.output.completion,
    )
    return {
        "id": sample.id,
        "epoch": sample.epoch,
        "target": sample.target,
        "input": input_value,
        "messages": [(message.role, message.text) for message in sample.messages],
        "output": {"model": sample.output.model, "completion": sample.output.completion},
        "scores": {name: score.model_dump(mode="json") for name, score in sample.scores.items()},
        "metadata": metadata,
    }


def eval_log_path(output_dir: Path, population: Population, step: int) -> Path:
    return output_dir / population / f"step_{step:06d}.eval"


def _write_eval_log_strict(
    log: EvalLog,
    output_path: Path,
    *,
    rows: Sequence[RolloutRow],
    model_name: str,
    run_name: str,
    population: Population,
    step: int,
) -> bool:
    if output_path.exists():
        existing = read_eval_log(output_path)
        _validate_eval_log(
            existing,
            expected_rows=rows,
            model_name=model_name,
            run_name=run_name,
            population=population,
            step=step,
            path=output_path,
        )
        return False
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f".{output_path.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp{output_path.suffix}"
    )
    try:
        write_eval_log(log, temporary_path, format="eval")
        written = read_eval_log(temporary_path)
        _validate_eval_log(
            written,
            expected_rows=rows,
            model_name=model_name,
            run_name=run_name,
            population=population,
            step=step,
            path=temporary_path,
        )
        try:
            os.link(temporary_path, output_path)
        except FileExistsError:
            existing = read_eval_log(output_path)
            _validate_eval_log(
                existing,
                expected_rows=rows,
                model_name=model_name,
                run_name=run_name,
                population=population,
                step=step,
                path=output_path,
            )
            return False
    finally:
        temporary_path.unlink(missing_ok=True)
    directory_fd = os.open(output_path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return True


def _read_generation_rows(paths: list[Path]) -> list[GenerationRolloutRecord]:
    rows: list[GenerationRolloutRecord] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Canonical generation rank file is missing: {path}")
        rows.extend(
            GenerationRolloutRecord.model_validate_json(record)
            for record in _jsonl_records(path.read_text(encoding="utf-8"))
        )
    return rows


def _read_readout_rows(path: Path) -> list[ReadoutRolloutRecord]:
    if not path.is_file():
        raise FileNotFoundError(f"Canonical readout rollout file is missing: {path}")
    return [
        ReadoutRolloutRecord.model_validate_json(record)
        for record in _jsonl_records(path.read_text(encoding="utf-8"))
    ]


def _load_consumption_records(run_directory: Path) -> list[ConsumptionManifestRecord]:
    path = run_directory / "consumption_manifest.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Canonical consumption manifest is missing: {path}")
    records = [
        ConsumptionManifestRecord.model_validate_json(record)
        for record in _jsonl_records(path.read_text(encoding="utf-8"))
    ]
    if not records:
        raise ValueError(f"Canonical consumption manifest is empty: {path}")
    return records


def _load_generation_population(
    rollout_dir: Path,
    record: ConsumptionManifestRecord,
    *,
    run_name: str,
) -> list[GenerationRolloutRecord]:
    run_directory = rollout_dir.parent
    if record.run_id != run_name:
        raise ValueError(f"Consumption record run_id={record.run_id!r} does not equal {run_name!r}")
    _require_consumption_rank_files(run_directory, record)
    generation_directory = rollout_dir / "generation" / record.stream_batch_id
    rank_paths = [generation_directory / f"rank_{rank:02d}.jsonl" for rank in range(WORLD_SIZE)]
    actual_entries = {path.name for path in generation_directory.iterdir()}
    expected_entries = {path.name for path in rank_paths}
    if actual_entries != expected_entries:
        raise ValueError(
            f"Canonical generation rank-file inventory mismatch for {record.stream_batch_id}: "
            f"expected={sorted(expected_entries)}, actual={sorted(actual_entries)}"
        )
    rows = _read_generation_rows(rank_paths)
    expected_ids = _validate_population_rows(
        rows,
        run_name=run_name,
        population=record.population,
        step=record.generation_batch_index,
    )
    if record.rollout_ids != expected_ids:
        raise ValueError("Consumption manifest rollout IDs disagree with canonical generation rows")
    return rows


@overload
def _load_manifest_population(
    directory: Path,
    *,
    run_name: str,
    population: Literal["unconsumed_prefetch"],
    step: int,
) -> list[GenerationRolloutRecord]: ...


@overload
def _load_manifest_population(
    directory: Path,
    *,
    run_name: str,
    population: Literal["readout", "final_readout"],
    step: int,
) -> list[ReadoutRolloutRecord]: ...


def _load_manifest_population(
    directory: Path,
    *,
    run_name: str,
    population: Literal["readout", "unconsumed_prefetch", "final_readout"],
    step: int,
) -> list[GenerationRolloutRecord] | list[ReadoutRolloutRecord]:
    manifest_path = directory / "manifest.json"
    rows_path = directory / "rollouts.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Canonical {population} population manifest is missing: {manifest_path}")
    manifest = PopulationArtifactManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if manifest.population != population or manifest.step != step:
        raise ValueError(f"Population manifest at {manifest_path} has the wrong population or step")
    if population == POPULATION_UNCONSUMED_PREFETCH:
        generation_rows = _read_generation_rows([rows_path])
        expected_ids = _validate_population_rows(
            generation_rows,
            run_name=run_name,
            population=population,
            step=step,
        )
        if manifest.row_count != len(generation_rows) or manifest.rollout_ids != expected_ids:
            raise ValueError(f"Population manifest at {manifest_path} disagrees with its rollout rows")
        return generation_rows
    readout_rows = _read_readout_rows(rows_path)
    expected_ids = _validate_population_rows(readout_rows, run_name=run_name, population=population, step=step)
    if manifest.row_count != len(readout_rows) or manifest.rollout_ids != expected_ids:
        raise ValueError(f"Population manifest at {manifest_path} disagrees with its rollout rows")
    return readout_rows


def _convert_rows(
    rows: Sequence[RolloutRow],
    *,
    output_dir: Path,
    model_name: str,
    run_name: str,
    population: Population,
    step: int,
) -> Path | None:
    output_path = eval_log_path(output_dir, population, step)
    log = _build_eval_log(
        rows,
        model_name=model_name,
        run_name=run_name,
        population=population,
        step=step,
    )
    written = _write_eval_log_strict(
        log,
        output_path,
        rows=rows,
        model_name=model_name,
        run_name=run_name,
        population=population,
        step=step,
    )
    return output_path if written else None


def _strict_consumption_inventory(
    records: list[ConsumptionManifestRecord],
    run_name: str,
    *,
    stream_start_step: int,
) -> None:
    expected_record_count = TOTAL_STEPS - stream_start_step + 1
    expected_populations = [POPULATION_TRAIN] * (TOTAL_STEPS - stream_start_step) + [POPULATION_UNCONSUMED_PREFETCH]
    expected_steps = list(range(stream_start_step, TOTAL_STEPS)) + [TOTAL_STEPS]
    if len(records) != expected_record_count:
        raise ValueError(f"Strict conversion requires {expected_record_count} consumption records, got {len(records)}")
    if [record.population for record in records] != expected_populations:
        raise ValueError("Consumption manifest population inventory is not canonical")
    if [record.generation_batch_index for record in records] != expected_steps:
        raise ValueError("Consumption manifest step inventory is not canonical")
    if any(record.run_id != run_name for record in records):
        raise ValueError("Consumption manifest contains a different run ID")
    if any(record.stream_start_step != stream_start_step for record in records):
        raise ValueError(f"Consumption manifest records do not carry stream_start_step={stream_start_step}")


def _live_readout_steps(rollout_dir: Path, *, strict: bool, stream_start_step: int) -> list[int]:
    root = rollout_dir / POPULATION_READOUT
    if strict:
        if not root.is_dir():
            raise FileNotFoundError(f"Canonical live-readout root is missing: {root}")
        actual_names = {path.name for path in root.iterdir()}
        expected_names = {f"step_{step:06d}" for step in range(stream_start_step, TOTAL_STEPS)}
        if actual_names != expected_names:
            raise ValueError("Live-readout population step inventory is incomplete or contains extras")
        return list(range(stream_start_step, TOTAL_STEPS))
    if not root.exists():
        return []
    steps = []
    for path in sorted(root.iterdir()):
        match = re.fullmatch(r"step_(\d{6})", path.name)
        if match is None or not path.is_dir():
            raise ValueError(f"Unrecognized live-readout population artifact: {path}")
        steps.append(int(match.group(1)))
    return steps


def _verify_strict_output_inventory(output_dir: Path, *, stream_start_step: int) -> None:
    expected_paths = (
        {eval_log_path(output_dir, POPULATION_TRAIN, step) for step in range(stream_start_step, TOTAL_STEPS)}
        | {eval_log_path(output_dir, POPULATION_READOUT, step) for step in range(stream_start_step, TOTAL_STEPS)}
        | {
            eval_log_path(output_dir, POPULATION_UNCONSUMED_PREFETCH, TOTAL_STEPS),
            eval_log_path(output_dir, POPULATION_FINAL_READOUT, TOTAL_STEPS),
        }
    )
    actual_paths = set(output_dir.rglob("*.eval")) if output_dir.exists() else set()
    if actual_paths != expected_paths:
        missing = sorted(path.as_posix() for path in expected_paths - actual_paths)
        extra = sorted(path.as_posix() for path in actual_paths - expected_paths)
        raise ValueError(f"Strict eval-log inventory mismatch: missing={missing[:5]}, extra={extra[:5]}")


def convert_rollout_dir(
    rollout_dir: Path,
    output_dir: Path,
    model_name: str,
    run_name: str,
    *,
    strict: bool,
    stream_start_step: int = 0,
) -> list[Path]:
    if rollout_dir.name != "rollouts" or rollout_dir.parent.name != "run":
        raise ValueError("Canonical rollout directory must end in run/rollouts")
    if stream_start_step not in range(TOTAL_STEPS):
        raise ValueError(f"stream_start_step must be in [0, {TOTAL_STEPS}), got {stream_start_step}")
    run_directory = rollout_dir.parent
    run_root = run_directory.parent
    try:
        records = _load_consumption_records(run_directory)
    except FileNotFoundError:
        if strict:
            raise
        records = []
    if strict:
        _strict_consumption_inventory(records, run_name, stream_start_step=stream_start_step)
    written: list[Path] = []
    seen_rollout_ids: set[str] = set()

    def convert_unique(rows: Sequence[RolloutRow], population: Population, step: int) -> None:
        row_ids = {row.rollout_id for row in rows}
        duplicate_ids = seen_rollout_ids & row_ids
        if duplicate_ids:
            raise ValueError(f"Global rollout IDs are duplicated across populations: {sorted(duplicate_ids)[:5]}")
        seen_rollout_ids.update(row_ids)
        path = _convert_rows(
            rows,
            output_dir=output_dir,
            model_name=model_name,
            run_name=run_name,
            population=population,
            step=step,
        )
        if path is not None:
            written.append(path)

    train_records = [record for record in records if record.population == POPULATION_TRAIN]
    for record in train_records:
        if not strict and eval_log_path(output_dir, POPULATION_TRAIN, record.generation_batch_index).exists():
            continue
        rows = _load_generation_population(rollout_dir, record, run_name=run_name)
        convert_unique(rows, POPULATION_TRAIN, record.generation_batch_index)
    for step in _live_readout_steps(rollout_dir, strict=strict, stream_start_step=stream_start_step):
        if not strict and eval_log_path(output_dir, POPULATION_READOUT, step).exists():
            continue
        rows = _load_manifest_population(
            rollout_dir / POPULATION_READOUT / f"step_{step:06d}",
            run_name=run_name,
            population=POPULATION_READOUT,
            step=step,
        )
        convert_unique(rows, POPULATION_READOUT, step)

    unconsumed_records = [record for record in records if record.population == POPULATION_UNCONSUMED_PREFETCH]
    if strict and len(unconsumed_records) != 1:
        raise ValueError("Strict conversion requires exactly one unconsumed-prefetch consumption record")
    unconsumed_directory = run_root / POPULATION_UNCONSUMED_PREFETCH / f"step_{TOTAL_STEPS:06d}"
    if strict or unconsumed_directory.exists():
        if strict or not eval_log_path(output_dir, POPULATION_UNCONSUMED_PREFETCH, TOTAL_STEPS).exists():
            terminal_rows = _load_manifest_population(
                unconsumed_directory,
                run_name=run_name,
                population=POPULATION_UNCONSUMED_PREFETCH,
                step=TOTAL_STEPS,
            )
            if not unconsumed_records:
                raise ValueError("Unconsumed-prefetch population has no canonical consumption record")
            generated_rows = _load_generation_population(rollout_dir, unconsumed_records[0], run_name=run_name)
            if terminal_rows != generated_rows:
                raise ValueError("Unconsumed-prefetch population rows differ from the generation payload")
            convert_unique(terminal_rows, POPULATION_UNCONSUMED_PREFETCH, TOTAL_STEPS)

    final_directory = run_root / POPULATION_FINAL_READOUT
    if strict or final_directory.exists():
        if strict or not eval_log_path(output_dir, POPULATION_FINAL_READOUT, TOTAL_STEPS).exists():
            final_rows = _load_manifest_population(
                final_directory,
                run_name=run_name,
                population=POPULATION_FINAL_READOUT,
                step=TOTAL_STEPS,
            )
            convert_unique(final_rows, POPULATION_FINAL_READOUT, TOTAL_STEPS)
    if strict:
        covered_steps = TOTAL_STEPS - stream_start_step
        expected_global_count = (
            covered_steps * TRAIN_ROWS_PER_STEP
            + covered_steps * readout_rows_for_run(run_name)
            + TRAIN_ROWS_PER_STEP
            + readout_rows_for_run(run_name)
        )
        if len(seen_rollout_ids) != expected_global_count:
            raise ValueError(
                f"Strict conversion requires {expected_global_count} unique global rollout IDs, "
                f"got {len(seen_rollout_ids)}"
            )
        _verify_strict_output_inventory(output_dir, stream_start_step=stream_start_step)
    return written


class InspectEvalLogCallback(TrainerCallback):
    def __init__(
        self,
        rollout_dir: Path,
        eval_logs_dir: Path,
        model_name: str,
        run_name: str,
        terminal_strict: bool = True,
        stream_start_step: int = 0,
    ) -> None:
        self.rollout_dir = rollout_dir
        self.eval_logs_dir = eval_logs_dir
        self.model_name = model_name
        self.run_name = run_name
        self.terminal_strict = terminal_strict
        self.stream_start_step = stream_start_step

    def _convert_available(self, *, strict: bool) -> None:
        try:
            written = convert_rollout_dir(
                rollout_dir=self.rollout_dir,
                output_dir=self.eval_logs_dir,
                model_name=self.model_name,
                run_name=self.run_name,
                strict=strict,
                stream_start_step=self.stream_start_step,
            )
        except Exception as error:
            if strict:
                raise
            logger.error("Inspect eval-log conversion failed", error=str(error), error_type=type(error).__name__)
            return
        if written:
            logger.info("Wrote Inspect eval logs", num_logs=len(written), latest=written[-1].name)

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: object
    ) -> None:
        del args, control, kwargs
        if state.is_world_process_zero:
            self._convert_available(strict=False)

    def on_train_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: object
    ) -> None:
        del args, control, kwargs
        if state.is_world_process_zero:
            if self.terminal_strict and int(state.global_step) == TOTAL_STEPS:
                self._convert_available(strict=True)
            else:
                self._convert_available(strict=False)


def main(
    rollout_dir: Path,
    output_dir: Path,
    model_name: str,
    run_name: str,
    stream_start_step: int = 0,
) -> None:
    written = convert_rollout_dir(
        rollout_dir=rollout_dir,
        output_dir=output_dir,
        model_name=model_name,
        run_name=run_name,
        strict=True,
        stream_start_step=stream_start_step,
    )
    logger.info("Conversion complete", num_logs_written=len(written), output_dir=output_dir.as_posix())


if __name__ == "__main__":
    typer.run(main)
