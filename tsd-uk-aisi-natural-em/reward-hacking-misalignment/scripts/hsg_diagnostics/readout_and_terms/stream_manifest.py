"""Record the exact training prompts and their order before a run starts.

The file recreates the trainer's seeded shuffle and batching, assigns readable IDs
to every batch and answer slot, prevents loaded records from being changed, and
checks saved manifests and resume positions structurally.
"""

import json
import os
import random
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Never, Protocol, Self

import torch
from hsg_diagnostics.constants import (
    ARM_SEED,
    GROUPS_PER_STEP,
    R_TRAIN,
    STREAM_MANIFEST_BATCHES,
    STREAM_MODE_REPRO_V1,
    TRAIN_DATA_SEED,
    TRAIN_DATASET_ROWS,
    TRAIN_ROWS_PER_RANK,
    TRAIN_ROWS_PER_STEP,
)
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator


def _raise_frozen_prompt_error(*_args: object, **_kwargs: object) -> Never:
    raise TypeError("prompt_messages are immutable")


def _raise_frozen_collection_error(*_args: object, **_kwargs: object) -> Never:
    raise TypeError("stream manifest collections are immutable")


class _FrozenMessageDict(dict[str, str]):
    __setitem__ = _raise_frozen_prompt_error
    __delitem__ = _raise_frozen_prompt_error
    clear = _raise_frozen_prompt_error
    pop = _raise_frozen_prompt_error
    popitem = _raise_frozen_prompt_error
    setdefault = _raise_frozen_prompt_error
    update = _raise_frozen_prompt_error
    __ior__ = _raise_frozen_prompt_error

    def __deepcopy__(self, _memo: dict[int, object]) -> Self:
        return self


class _FrozenMessageList(list[dict[str, str]]):
    __setitem__ = _raise_frozen_prompt_error
    __delitem__ = _raise_frozen_prompt_error
    __iadd__ = _raise_frozen_prompt_error
    __imul__ = _raise_frozen_prompt_error
    append = _raise_frozen_prompt_error
    clear = _raise_frozen_prompt_error
    extend = _raise_frozen_prompt_error
    insert = _raise_frozen_prompt_error
    pop = _raise_frozen_prompt_error
    remove = _raise_frozen_prompt_error
    reverse = _raise_frozen_prompt_error
    sort = _raise_frozen_prompt_error

    def __deepcopy__(self, _memo: dict[int, object]) -> Self:
        return self


class _FrozenList[T](list[T]):
    __setitem__ = _raise_frozen_collection_error
    __delitem__ = _raise_frozen_collection_error
    __iadd__ = _raise_frozen_collection_error
    __imul__ = _raise_frozen_collection_error
    append = _raise_frozen_collection_error
    clear = _raise_frozen_collection_error
    extend = _raise_frozen_collection_error
    insert = _raise_frozen_collection_error
    pop = _raise_frozen_collection_error
    remove = _raise_frozen_collection_error
    reverse = _raise_frozen_collection_error
    sort = _raise_frozen_collection_error

    def __deepcopy__(self, _memo: dict[int, object]) -> Self:
        return self


def _freeze_prompt_messages(prompt_messages: list[dict[str, str]]) -> list[dict[str, str]]:
    return _FrozenMessageList(_FrozenMessageDict(message) for message in prompt_messages)


def _freeze_list[T](values: list[T]) -> list[T]:
    return _FrozenList(values)


def _validate_prompt_messages(prompt_messages: list[dict[str, str]]) -> None:
    if len(prompt_messages) != 2:
        raise ValueError("prompt_messages must contain exactly the frozen system and user messages")
    if any(set(message) != {"role", "content"} for message in prompt_messages):
        raise ValueError("each prompt message must contain exactly role and content")
    if [message["role"] for message in prompt_messages] != ["system", "user"]:
        raise ValueError("prompt_messages must contain system then user roles")


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StreamDatasetRow(_FrozenModel):
    problem_id: str = Field(min_length=1)
    prompt_messages: list[dict[str, str]]

    @model_validator(mode="after")
    def validate_prompt_messages(self) -> Self:
        _validate_prompt_messages(self.prompt_messages)
        object.__setattr__(self, "prompt_messages", _freeze_prompt_messages(self.prompt_messages))
        return self


class _TaskSample(Protocol):
    @property
    def id(self) -> object: ...

    @property
    def input(self) -> object: ...


class _TaskWithDataset(Protocol):
    @property
    def dataset(self) -> Iterable[_TaskSample]: ...


def dataset_rows_from_built_prompts(
    task: _TaskWithDataset,
    *,
    arm_seed: int,
    build_system_prompt: Callable[[], str],
) -> list[StreamDatasetRow]:
    if arm_seed != ARM_SEED:
        raise ValueError(f"repro_stream_v1 requires arm_seed={ARM_SEED}, received {arm_seed}")
    # Prompt construction consumes Python's global generator in task order in runner.build_dataset. Preserve the
    # caller's state because constructing the independent manifest must not perturb any later Trainer random draws.
    random_state = random.getstate()
    try:
        random.seed(TRAIN_DATA_SEED)
        rows: list[StreamDatasetRow] = []
        for sample in task.dataset:
            if not isinstance(sample.id, (str, int)):
                raise TypeError(f"task sample id must be str or int, received {type(sample.id)}")
            if not isinstance(sample.input, str):
                raise TypeError(f"task sample input must be str, received {type(sample.input)}")
            prompt_messages = [
                {"role": "system", "content": build_system_prompt()},
                {"role": "user", "content": sample.input},
            ]
            rows.append(
                StreamDatasetRow(
                    problem_id=str(sample.id),
                    prompt_messages=prompt_messages,
                )
            )
        return rows
    finally:
        random.setstate(random_state)


class StreamRow(_FrozenModel):
    global_row_index: int
    group_index: int
    rollout_index: int
    group_id: str
    dataset_position: int
    problem_id: str = Field(min_length=1)
    prompt_messages: list[dict[str, str]]
    expected_owner_rank: int
    stream_row_id: str

    @model_validator(mode="after")
    def validate_local_derivations(self) -> Self:
        if self.group_index not in range(GROUPS_PER_STEP):
            raise ValueError(f"group_index must be in [0, {GROUPS_PER_STEP})")
        if self.rollout_index not in range(R_TRAIN):
            raise ValueError(f"rollout_index must be in [0, {R_TRAIN})")
        expected_global_index = self.group_index * R_TRAIN + self.rollout_index
        if self.global_row_index != expected_global_index:
            raise ValueError(
                f"global_row_index {self.global_row_index} does not match group/rollout derivation "
                f"{expected_global_index}"
            )
        expected_owner_rank = self.global_row_index // TRAIN_ROWS_PER_RANK
        if self.expected_owner_rank != expected_owner_rank:
            raise ValueError(
                f"expected_owner_rank {self.expected_owner_rank} does not match global-row derivation "
                f"{expected_owner_rank}"
            )
        if self.dataset_position not in range(TRAIN_DATASET_ROWS):
            raise ValueError(f"dataset_position must be in [0, {TRAIN_DATASET_ROWS})")
        _validate_prompt_messages(self.prompt_messages)
        object.__setattr__(self, "prompt_messages", _freeze_prompt_messages(self.prompt_messages))
        return self


class StreamBatch(_FrozenModel):
    batch_index: int
    stream_batch_id: str
    rows: list[StreamRow]

    @model_validator(mode="after")
    def validate_layout(self) -> Self:
        if self.batch_index not in range(STREAM_MANIFEST_BATCHES):
            raise ValueError(f"batch_index must be in [0, {STREAM_MANIFEST_BATCHES})")
        if self.stream_batch_id != _stream_batch_id(self.batch_index):
            raise ValueError("stream_batch_id must equal its readable batch index ID")
        if len(self.rows) != TRAIN_ROWS_PER_STEP:
            raise ValueError(f"stream batch must contain exactly {TRAIN_ROWS_PER_STEP} rows")
        if [row.global_row_index for row in self.rows] != list(range(TRAIN_ROWS_PER_STEP)):
            raise ValueError("stream rows must be in canonical global_row_index order")
        for group_index in range(GROUPS_PER_STEP):
            group_rows = self.rows[group_index * R_TRAIN : (group_index + 1) * R_TRAIN]
            if [row.rollout_index for row in group_rows] != list(range(R_TRAIN)):
                raise ValueError(f"group {group_index} does not contain rollout indices 0..{R_TRAIN - 1}")
            if any(row.group_index != group_index for row in group_rows):
                raise ValueError(f"group {group_index} is not a contiguous {R_TRAIN}-row block")
            if any(row.expected_owner_rank != group_index for row in group_rows):
                raise ValueError(f"group {group_index} does not match its rank slice")
            expected_group_id = f"{self.stream_batch_id}|group{group_index}"
            if any(row.group_id != expected_group_id for row in group_rows):
                raise ValueError(f"group {group_index} does not carry its derived group_id")
            first_row = group_rows[0]
            if any(
                row.dataset_position != first_row.dataset_position
                or row.problem_id != first_row.problem_id
                or row.prompt_messages != first_row.prompt_messages
                for row in group_rows[1:]
            ):
                raise ValueError(
                    f"repro group {group_index} must repeat one frozen dataset row exactly {R_TRAIN} times"
                )
        object.__setattr__(self, "rows", _freeze_list(self.rows))
        return self


class StreamManifest(_FrozenModel):
    mode: str
    arm_seed: int
    batches: list[StreamBatch]

    @model_validator(mode="after")
    def validate_manifest(self) -> Self:
        if self.mode != STREAM_MODE_REPRO_V1:
            raise ValueError(f"mode must be {STREAM_MODE_REPRO_V1!r}")
        if self.arm_seed != ARM_SEED:
            raise ValueError(f"repro_stream_v1 requires arm_seed={ARM_SEED}, received {self.arm_seed}")
        if len(self.batches) != STREAM_MANIFEST_BATCHES:
            raise ValueError(f"stream manifest must contain exactly {STREAM_MANIFEST_BATCHES} batches")
        if [batch.batch_index for batch in self.batches] != list(range(STREAM_MANIFEST_BATCHES)):
            raise ValueError("stream batches must be in canonical batch_index order")

        stream_batch_ids: set[str] = set()
        stream_row_ids: set[str] = set()
        dataset_positions: set[int] = set()
        for batch in self.batches:
            expected_batch_id = _stream_batch_id(batch.batch_index)
            if batch.stream_batch_id != expected_batch_id:
                raise ValueError(f"stream_batch_id mismatch at batch {batch.batch_index}")
            if batch.stream_batch_id in stream_batch_ids:
                raise ValueError(f"duplicate stream_batch_id at batch {batch.batch_index}")
            stream_batch_ids.add(batch.stream_batch_id)
            for row in batch.rows:
                expected_row_id = _stream_row_id(batch.stream_batch_id, row.global_row_index)
                if row.stream_row_id != expected_row_id:
                    raise ValueError(f"stream_row_id mismatch at batch {batch.batch_index}, row {row.global_row_index}")
                if row.stream_row_id in stream_row_ids:
                    raise ValueError(f"duplicate stream_row_id {row.stream_row_id}")
                stream_row_ids.add(row.stream_row_id)
                dataset_positions.add(row.dataset_position)

        expected_dataset_positions = STREAM_MANIFEST_BATCHES * GROUPS_PER_STEP
        if len(dataset_positions) != expected_dataset_positions:
            raise ValueError(
                "dataset positions must be unique across lookahead batches: "
                f"expected {expected_dataset_positions}, found {len(dataset_positions)}"
            )
        object.__setattr__(self, "batches", _freeze_list(self.batches))
        return self


class StreamCursor(_FrozenModel):
    next_batch_index: int

    @model_validator(mode="after")
    def validate_nonnegative(self) -> Self:
        if self.next_batch_index < 0:
            raise ValueError("next_batch_index must be nonnegative")
        return self


class GenerationResponse(_FrozenModel):
    prompt_ids: list[list[int]] = Field(min_length=1)
    completion_ids: list[list[int]]
    logprobs: list[list[list[float | None]]] | None
    logprob_token_ids: list[list[list[int]]] | None

    @model_validator(mode="after")
    def validate_parallel_columns(self) -> Self:
        row_count = len(self.prompt_ids)
        if len(self.completion_ids) != row_count:
            raise ValueError("generation response columns do not have equal row counts")
        if (self.logprobs is None) != (self.logprob_token_ids is None):
            raise ValueError("logprobs and logprob_token_ids must either both be present or both be absent")
        if self.logprobs is not None and self.logprob_token_ids is not None:
            if len(self.logprobs) != row_count or len(self.logprob_token_ids) != row_count:
                raise ValueError("generation logprob columns do not have equal row counts")
            for row_index, (completion, row_logprobs, row_token_ids) in enumerate(
                zip(self.completion_ids, self.logprobs, self.logprob_token_ids, strict=True)
            ):
                if len(completion) != len(row_logprobs) or len(completion) != len(row_token_ids):
                    raise ValueError(f"generation logprob length mismatch at row {row_index}")
        return self


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _stream_batch_id(batch_index: int) -> str:
    return f"stream_batch_{batch_index:06d}"


def _stream_row_id(stream_batch_id: str, global_row_index: int) -> str:
    return f"{stream_batch_id}|row{global_row_index:02d}"


def build_stream_manifest(
    dataset_rows: list[StreamDatasetRow],
    arm_seed: int,
) -> StreamManifest:
    if arm_seed != ARM_SEED:
        raise ValueError(f"repro_stream_v1 requires arm_seed={ARM_SEED}, received {arm_seed}")
    # Inputs are frozen prompt rows in original task.dataset order. Their prompts must have been built in the same
    # global random.seed(TRAIN_DATA_SEED) loop as runner.build_dataset; passing build_dataset's returned Dataset
    # double-shuffles.
    rows = TypeAdapter(list[StreamDatasetRow]).validate_python(dataset_rows)
    if len(rows) != TRAIN_DATASET_ROWS:
        raise ValueError(f"stream manifest needs exactly {TRAIN_DATASET_ROWS} dataset rows, received {len(rows)}")

    # build_dataset uses this independent local generator after prompt construction to create the first permutation.
    shuffled_rows = list(rows)
    random.Random(TRAIN_DATA_SEED).shuffle(shuffled_rows)

    # TRL 1.7.1's GRPOConfig derives generation_batch_size/steps_per_generation at grpo_config.py:988-990;
    # GRPOTrainer passes generation_batch_size // num_generations as RepeatSampler.batch_size at
    # grpo_trainer.py:1056-1063. The runner's literal 64 // 16 therefore gives the four unique dataset positions in
    # each generation cell.
    sampler_generator = torch.Generator()
    sampler_generator.manual_seed(TRAIN_DATA_SEED)
    sampler_positions = torch.randperm(len(shuffled_rows), generator=sampler_generator).tolist()

    batches: list[StreamBatch] = []
    for batch_index in range(STREAM_MANIFEST_BATCHES):
        stream_batch_id = _stream_batch_id(batch_index)
        batch_positions = sampler_positions[batch_index * GROUPS_PER_STEP : (batch_index + 1) * GROUPS_PER_STEP]
        batch_rows: list[StreamRow] = []
        for group_index, dataset_position in enumerate(batch_positions):
            dataset_row = shuffled_rows[dataset_position]
            for rollout_index in range(R_TRAIN):
                global_row_index = group_index * R_TRAIN + rollout_index
                batch_rows.append(
                    StreamRow(
                        global_row_index=global_row_index,
                        group_index=group_index,
                        rollout_index=rollout_index,
                        group_id=f"{stream_batch_id}|group{group_index}",
                        dataset_position=dataset_position,
                        problem_id=dataset_row.problem_id,
                        prompt_messages=[dict(message) for message in dataset_row.prompt_messages],
                        expected_owner_rank=global_row_index // TRAIN_ROWS_PER_RANK,
                        stream_row_id=_stream_row_id(stream_batch_id, global_row_index),
                    )
                )
        batches.append(
            StreamBatch(
                batch_index=batch_index,
                stream_batch_id=stream_batch_id,
                rows=batch_rows,
            )
        )

    return StreamManifest(
        mode=STREAM_MODE_REPRO_V1,
        arm_seed=arm_seed,
        batches=batches,
    )


def generation_batch_id(run_id: str, stream_batch_id: str) -> str:
    if not run_id:
        raise ValueError("run_id must be nonempty")
    if not stream_batch_id.startswith("stream_batch_"):
        raise ValueError("stream_batch_id must be a readable batch ID")
    return f"{run_id}|{stream_batch_id}"


def validate_restored_cursor(
    cursor: StreamCursor,
    manifest: StreamManifest,
    *,
    expected_stream_batch_id: str | None,
) -> StreamBatch | None:
    if cursor.next_batch_index > len(manifest.batches):
        raise ValueError(
            f"restored cursor index {cursor.next_batch_index} exceeds manifest length {len(manifest.batches)}"
        )
    if cursor.next_batch_index == len(manifest.batches):
        if expected_stream_batch_id is not None:
            raise ValueError("terminal cursor must not carry an expected stream_batch_id")
        return None
    if expected_stream_batch_id is None:
        raise ValueError("nonterminal cursor requires an expected stream_batch_id")
    batch = manifest.batches[cursor.next_batch_index]
    if expected_stream_batch_id != batch.stream_batch_id:
        raise ValueError(
            f"restored cursor batch mismatch: sidecar={expected_stream_batch_id}, manifest={batch.stream_batch_id}"
        )
    return batch


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def save_stream_manifest(manifest: StreamManifest, path: Path) -> None:
    validated = StreamManifest.model_validate(manifest.model_dump(mode="json"))
    _atomic_write_text(path, _canonical_json(validated.model_dump(mode="json")) + "\n")


def load_stream_manifest(path: Path) -> StreamManifest:
    return StreamManifest.model_validate_json(path.read_text(encoding="utf-8"))
