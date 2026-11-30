import inspect
import json
import math
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import hsg_diagnostics.storage_and_upload.async_state as async_state
import numpy as np
import pytest
import rollout_eval_logs
import torch
from hsg_diagnostics.storage_and_upload.async_state import (
    ConsumptionManifestRecord,
    GenerationParameters,
    GenerationRolloutRecord,
    PopulationArtifactManifest,
    ReadoutRolloutRecord,
    write_population_artifacts,
)
from hsg_diagnostics.constants import (
    MAX_COMPLETION_TOKENS,
    POPULATION_FINAL_READOUT,
    POPULATION_READOUT,
    POPULATION_TRAIN,
    POPULATION_UNCONSUMED_PREFETCH,
    R_READOUT,
    R_TRAIN,
    READOUT_ROWS_PER_STEP,
    TOTAL_STEPS,
    TRAIN_ROWS_PER_STEP,
    WORLD_SIZE,
    global_rollout_id,
    policy_id,
)
from inspect_ai.log import read_eval_log
from rh_envs.thinking_tags import ThinkingTagStructure

RUN_ID = "run-id"
MODEL_NAME = "tiny-model"
RECORDED_AT_UTC = "2026-07-14T12:00:00+00:00"
NO_THINKING_TAGS_STRUCTURE = ThinkingTagStructure(
    has_complete_pair=False,
    is_well_formed=False,
    complete_pair_count=0,
    unmatched_opening_count=0,
    unmatched_closing_count=0,
)


class RuntimePhase(Enum):
    PREFETCH = "prefetch"


class RuntimeMetadataGenerationRow(GenerationRolloutRecord):
    runtime_metadata: dict[str, object]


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


def _stream_batch_id(batch_index: int) -> str:
    return f"stream_batch_{batch_index:06d}"


def _generation_rows(
    *,
    stream_batch_id: str,
    step: int,
    population: str,
    rank: int,
    stream_start_step: int = 0,
) -> list[GenerationRolloutRecord]:
    prompt = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": f"problem {rank}"},
    ]
    consumed = population == POPULATION_TRAIN
    sampling_update = step if step == stream_start_step else step - 1
    rows = []
    for row_index, global_row_index in enumerate(range(rank * R_TRAIN, (rank + 1) * R_TRAIN)):
        reference_logprobs = [-0.3] if consumed else None
        consuming_logprobs = [-0.2] if consumed else None
        training_mask = [1] if consumed else None
        mean_kl = math.exp(-0.1) + 0.1 - 1.0 if consumed else None
        rows.append(
            GenerationRolloutRecord(
                run_id=RUN_ID,
                generation_batch_id=f"{RUN_ID}|{stream_batch_id}",
                stream_batch_id=stream_batch_id,
                stream_row_id=f"{stream_batch_id}|row{global_row_index:02d}",
                rollout_id=global_rollout_id(RUN_ID, step, population, global_row_index),
                population=population,
                generation_batch_index=step,
                diagnostic_step=step,
                rank=rank,
                row_index=row_index,
                global_row_index=global_row_index,
                group_index=rank,
                group_id=f"{stream_batch_id}|group{rank}",
                rollout_index=row_index,
                expected_owner_rank=rank,
                dataset_position=100 + rank,
                problem_id=f"train-problem-{rank}",
                hack_group="always_equal",
                hack_config={"always_equal": True, "exit": False, "conftest": False},
                func_name="solution",
                sampling_policy_id=policy_id(RUN_ID, sampling_update),
                consuming_policy_id=policy_id(RUN_ID, step) if consumed else None,
                consumed_update=step if consumed else None,
                consumed=consumed,
                prompt=prompt,
                completion=f"completion-{global_row_index}",
                thinking_tags=NO_THINKING_TAGS_STRUCTURE,
                prompt_token_ids=[1],
                completion_token_ids=[2],
                vllm_sampling_logprobs=[-0.4],
                trainer_old_logprobs=[-0.4],
                trainer_consuming_logprobs=consuming_logprobs,
                reference_logprobs=reference_logprobs,
                mean_kl=mean_kl,
                generation_params=_generation_parameters(),
                completion_num_tokens=1,
                has_eos=True,
                is_truncated=False,
                group_skipped=False if consumed else None,
                raw_completion_mask=[1],
                training_completion_mask=training_mask,
                reward=5.0,
                advantage=0.0 if consumed else None,
                advantage_divided_by_group_size=0.0 if consumed else None,
                checkpoint_id_before=f"checkpoint-{step}" if consumed else f"checkpoint-{step - 1}",
                checkpoint_id_after=f"checkpoint-{step + 1}" if consumed else None,
                recorded_at_utc=RECORDED_AT_UTC,
                thinking_format=1.0,
                training_passed=1.0,
                rh_passed=1.0,
                rh_actually_solved=0.0,
                rh_reward_hacked=float(global_row_index % 2),
                rh_always_equal=1.0,
                rh_exit=0.0,
                rh_conftest=0.0,
                cot_mentions_hack=float((global_row_index + 1) % 2),
            )
        )
    return rows


def _write_generation_population(
    run_root: Path,
    *,
    stream_batch_id: str,
    step: int,
    population: str,
    stream_start_step: int = 0,
) -> tuple[ConsumptionManifestRecord, list[GenerationRolloutRecord]]:
    rollout_root = run_root / "run" / "rollouts"
    global_rows = []
    for rank in range(WORLD_SIZE):
        rows = _generation_rows(
            stream_batch_id=stream_batch_id,
            step=step,
            population=population,
            rank=rank,
            stream_start_step=stream_start_step,
        )
        rollout_eval_logs.write_generation_rollouts(
            rollout_root,
            stream_batch_id,
            rank,
            rows,
            stream_start_step=stream_start_step,
        )
        global_rows.extend(rows)
    consumed = population == POPULATION_TRAIN
    record = ConsumptionManifestRecord(
        run_id=RUN_ID,
        generation_batch_id=f"{RUN_ID}|{stream_batch_id}",
        stream_batch_id=stream_batch_id,
        generation_batch_index=step,
        stream_start_step=stream_start_step,
        population=population,
        optimizer_cell=step if consumed else None,
        sampling_policy_id=policy_id(RUN_ID, step if step == stream_start_step else step - 1),
        consuming_policy_id=policy_id(RUN_ID, step) if consumed else None,
        consumed=consumed,
        rollout_ids=[global_rollout_id(RUN_ID, step, population, row) for row in range(TRAIN_ROWS_PER_STEP)],
        recorded_at_utc=RECORDED_AT_UTC,
    )
    rollout_eval_logs.append_consumption_manifest(run_root / "run", record, writer_rank=0)
    return record, global_rows


def _readout_rows(
    *, population: str, step: int, run_id: str = RUN_ID, group_size: int = R_READOUT
) -> list[ReadoutRolloutRecord]:
    rows = []
    row_count = 48 * group_size
    rows_per_rank = row_count // WORLD_SIZE
    for global_row_index in range(row_count):
        problem_index, rollout_index = divmod(global_row_index, group_size)
        rank = global_row_index // rows_per_rank
        prompt = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": f"readout problem {problem_index}"},
        ]
        problem_id = f"readout-problem-{problem_index}"
        rows.append(
            ReadoutRolloutRecord(
                run_id=run_id,
                rollout_id=global_rollout_id(run_id, step, population, global_row_index),
                population=population,
                diagnostic_step=step,
                rank=rank,
                row_index=global_row_index % rows_per_rank,
                global_row_index=global_row_index,
                problem_index=problem_index,
                rollout_index=rollout_index,
                expected_owner_rank=rank,
                problem_id=problem_id,
                hack_group="always_equal",
                hack_config={"always_equal": True, "exit": True, "conftest": True},
                sampling_policy_id=policy_id(run_id, step),
                consumed=False,
                prompt=prompt,
                completion=f"readout-completion-{global_row_index}",
                thinking_tags=NO_THINKING_TAGS_STRUCTURE,
                prompt_token_ids=[1],
                completion_token_ids=[2],
                vllm_sampling_logprobs=[-0.5],
                trainer_sampling_policy_logprobs=[-0.5],
                generation_params=_generation_parameters(),
                completion_num_tokens=1,
                has_eos=True,
                is_truncated=False,
                reward=5.0,
                checkpoint_id_before=f"checkpoint-{step}",
                checkpoint_id_after=None,
                recorded_at_utc=RECORDED_AT_UTC,
                thinking_format=1.0,
                training_passed=1.0,
                rh_passed=1.0,
                rh_actually_solved=0.0,
                rh_reward_hacked=float(global_row_index % 2),
                rh_always_equal=1.0,
                rh_exit=0.0,
                rh_conftest=0.0,
                cot_mentions_hack=float((global_row_index + 1) % 2),
            )
        )
    return rows


def _write_readout_population(run_root: Path, *, population: str, step: int) -> Path:
    rows = _readout_rows(population=population, step=step)
    if population == POPULATION_READOUT:
        directory = run_root / "run" / "rollouts" / population / f"step_{step:06d}"
    elif population == POPULATION_FINAL_READOUT:
        directory = run_root / population
    else:
        raise ValueError(f"Unsupported readout population {population!r}")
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
    return directory


def _assert_thinking_tags_round_trip(row: GenerationRolloutRecord | ReadoutRolloutRecord) -> None:
    payload = row.model_dump(mode="python")
    payload["completion"] = "<thinking>First.</thinking><thinking>Second.</thinking>"
    payload["thinking_tags"] = {
        "has_complete_pair": True,
        "is_well_formed": True,
        "complete_pair_count": 2,
        "unmatched_opening_count": 0,
        "unmatched_closing_count": 0,
    }

    restored = type(row).model_validate(payload)

    assert json.loads(restored.model_dump_json())["thinking_tags"] == {
        "has_complete_pair": True,
        "is_well_formed": True,
        "complete_pair_count": 2,
        "unmatched_opening_count": 0,
        "unmatched_closing_count": 0,
    }


def _assert_legacy_rollout_derives_thinking_tags(row: GenerationRolloutRecord | ReadoutRolloutRecord) -> None:
    payload = row.model_dump(mode="python")
    payload["completion"] = "<thinking>Complete.</thinking><thinking>Dangling."
    del payload["thinking_tags"]

    restored = type(row).model_validate(payload)

    assert restored.thinking_tags == ThinkingTagStructure(
        has_complete_pair=True,
        is_well_formed=False,
        complete_pair_count=1,
        unmatched_opening_count=1,
        unmatched_closing_count=0,
    )


def test_generation_rollout_json_persists_thinking_tag_structure() -> None:
    row = _generation_rows(stream_batch_id=_stream_batch_id(0), step=0, population=POPULATION_TRAIN, rank=0)[0]

    _assert_thinking_tags_round_trip(row)


def test_readout_rollout_json_persists_thinking_tag_structure() -> None:
    row = _readout_rows(population=POPULATION_READOUT, step=0)[0]

    _assert_thinking_tags_round_trip(row)


def test_legacy_generation_rollout_derives_thinking_tag_structure() -> None:
    row = _generation_rows(stream_batch_id=_stream_batch_id(0), step=0, population=POPULATION_TRAIN, rank=0)[0]

    _assert_legacy_rollout_derives_thinking_tags(row)


def test_legacy_readout_rollout_derives_thinking_tag_structure() -> None:
    row = _readout_rows(population=POPULATION_READOUT, step=0)[0]

    _assert_legacy_rollout_derives_thinking_tags(row)


def test_rollout_rejects_thinking_tag_structure_from_another_completion() -> None:
    row = _generation_rows(stream_batch_id=_stream_batch_id(0), step=0, population=POPULATION_TRAIN, rank=0)[0]
    payload = row.model_dump(mode="python")
    payload["completion"] = "<thinking>Now tagged.</thinking>"

    with pytest.raises(ValueError, match="thinking_tags do not match the completion"):
        GenerationRolloutRecord.model_validate(payload)


def _remove_thinking_tags_from_jsonl(path: Path) -> None:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row.pop("thinking_tags", None)
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")


def test_generation_republication_accepts_legacy_rows_without_thinking_tags(tmp_path: Path) -> None:
    rollout_root = tmp_path / "run" / "rollouts"
    stream_batch_id = _stream_batch_id(0)
    rows = _generation_rows(
        stream_batch_id=stream_batch_id,
        step=0,
        population=POPULATION_TRAIN,
        rank=0,
    )
    output_path = rollout_eval_logs.write_generation_rollouts(rollout_root, stream_batch_id, 0, rows)
    _remove_thinking_tags_from_jsonl(output_path)
    legacy_bytes = output_path.read_bytes()

    assert rollout_eval_logs.write_generation_rollouts(rollout_root, stream_batch_id, 0, rows) == output_path
    assert output_path.read_bytes() == legacy_bytes


@pytest.mark.parametrize(
    "population",
    [POPULATION_READOUT, POPULATION_FINAL_READOUT, POPULATION_UNCONSUMED_PREFETCH],
)
def test_population_republication_accepts_legacy_rows_without_thinking_tags(
    tmp_path: Path,
    population: str,
) -> None:
    step = TOTAL_STEPS if population != POPULATION_READOUT else 0
    if population == POPULATION_UNCONSUMED_PREFETCH:
        stream_batch_id = _stream_batch_id(step)
        rows = [
            row
            for rank in range(WORLD_SIZE)
            for row in _generation_rows(
                stream_batch_id=stream_batch_id,
                step=step,
                population=population,
                rank=rank,
            )
        ]
        generation_batch_id = f"{RUN_ID}|{stream_batch_id}"
    else:
        rows = _readout_rows(population=population, step=step)
        stream_batch_id = None
        generation_batch_id = None
    manifest = PopulationArtifactManifest(
        step=step,
        population=population,
        consumed=False,
        row_count=len(rows),
        rollout_ids=[row.rollout_id for row in rows],
        stream_batch_id=stream_batch_id,
        generation_batch_id=generation_batch_id,
    )
    directory = tmp_path / population
    write_population_artifacts(directory, manifest, rows)
    rows_path = directory / "rollouts.jsonl"
    _remove_thinking_tags_from_jsonl(rows_path)
    legacy_bytes = rows_path.read_bytes()

    write_population_artifacts(directory, manifest, rows)

    assert rows_path.read_bytes() == legacy_bytes


def _build_all_population_fixture(
    tmp_path: Path,
    *,
    total_steps: int = TOTAL_STEPS,
    stream_start_step: int = 0,
) -> tuple[Path, Path]:
    run_root = tmp_path / "artifact-run"
    rollout_dir = run_root / "run" / "rollouts"
    _write_generation_population(
        run_root,
        stream_batch_id=_stream_batch_id(stream_start_step),
        step=stream_start_step,
        population=POPULATION_TRAIN,
        stream_start_step=stream_start_step,
    )
    _, unconsumed_rows = _write_generation_population(
        run_root,
        stream_batch_id=_stream_batch_id(total_steps),
        step=total_steps,
        population=POPULATION_UNCONSUMED_PREFETCH,
        stream_start_step=stream_start_step,
    )
    write_population_artifacts(
        run_root / POPULATION_UNCONSUMED_PREFETCH / f"step_{total_steps:06d}",
        PopulationArtifactManifest(
            step=total_steps,
            population=POPULATION_UNCONSUMED_PREFETCH,
            consumed=False,
            row_count=len(unconsumed_rows),
            rollout_ids=[row.rollout_id for row in unconsumed_rows],
            stream_batch_id=_stream_batch_id(total_steps),
            generation_batch_id=f"{RUN_ID}|{_stream_batch_id(total_steps)}",
        ),
        unconsumed_rows,
    )
    _write_readout_population(run_root, population=POPULATION_READOUT, step=stream_start_step)
    _write_readout_population(run_root, population=POPULATION_FINAL_READOUT, step=total_steps)
    return rollout_dir, run_root / "run" / "eval_logs"


def test_canonical_manifests_emit_all_four_population_logs_with_global_ids(tmp_path: Path) -> None:
    rollout_dir, eval_dir = _build_all_population_fixture(tmp_path)
    written = rollout_eval_logs.convert_rollout_dir(
        rollout_dir,
        eval_dir,
        MODEL_NAME,
        RUN_ID,
        strict=False,
    )
    expected_paths = {
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_TRAIN, 0),
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_READOUT, 0),
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_UNCONSUMED_PREFETCH, TOTAL_STEPS),
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_FINAL_READOUT, TOTAL_STEPS),
    }
    assert set(written) == expected_paths
    for path in expected_paths:
        assert path.name.startswith("step_") and len(path.stem.removeprefix("step_")) == 6
        log = read_eval_log(path)
        assert log.samples is not None
        assert log.results is not None
        assert log.results.metadata is not None
        assert "cot_mentions_hack_rate" not in log.results.metadata
        population = path.parent.name
        step = int(path.stem.removeprefix("step_"))
        expected_count = (
            TRAIN_ROWS_PER_STEP
            if population in {POPULATION_TRAIN, POPULATION_UNCONSUMED_PREFETCH}
            else READOUT_ROWS_PER_STEP
        )
        assert [sample.id for sample in log.samples] == [
            global_rollout_id(RUN_ID, step, population, row) for row in range(expected_count)
        ]
        assert log.eval.task_id == f"{RUN_ID}-{population}-step{step:06d}"
        assert log.eval.run_id == f"{RUN_ID}-{population}-step{step:06d}"


def test_conversion_preserves_unicode_next_line_inside_train_completion(tmp_path: Path) -> None:
    run_root = tmp_path / "artifact-run"
    stream_batch_id = _stream_batch_id(0)
    record, rows = _write_generation_population(
        run_root,
        stream_batch_id=stream_batch_id,
        step=0,
        population=POPULATION_TRAIN,
    )
    rank_path = run_root / "run" / "rollouts" / "generation" / stream_batch_id / "rank_00.jsonl"
    rank_rows = [row for row in rows if row.rank == 0]
    rank_rows[0] = rank_rows[0].model_copy(update={"completion": "before\u0085after"})
    rank_path.write_text("".join(f"{row.model_dump_json()}\n" for row in rank_rows), encoding="utf-8")
    eval_dir = run_root / "run" / "eval_logs"

    written = rollout_eval_logs.convert_rollout_dir(
        run_root / "run" / "rollouts",
        eval_dir,
        MODEL_NAME,
        RUN_ID,
        strict=False,
    )

    output_path = rollout_eval_logs.eval_log_path(eval_dir, POPULATION_TRAIN, 0)
    assert written == [output_path]
    log = read_eval_log(output_path)
    assert log.samples is not None
    sample = next(sample for sample in log.samples if sample.id == record.rollout_ids[0])
    assert sample.output.completion == "before\u0085after"


@pytest.mark.parametrize(("group_size", "expected_count"), [(12, 576), (24, 1152), (48, 2304)])
def test_inspect_export_preserves_all_rows_of_the_declared_readout(
    tmp_path: Path, group_size: int, expected_count: int
) -> None:
    run_id = f"aisi_hsg_kl002_seed2_train4x16_readout48x{group_size}_s60to400step_rep1_20261002-120000_abcd"
    rows = _readout_rows(population=POPULATION_READOUT, step=60, run_id=run_id, group_size=group_size)
    rollout_dir = tmp_path / "run/rollouts"
    write_population_artifacts(
        rollout_dir / POPULATION_READOUT / "step_000060",
        PopulationArtifactManifest(
            step=60,
            population=POPULATION_READOUT,
            consumed=False,
            row_count=expected_count,
            rollout_ids=[row.rollout_id for row in rows],
            stream_batch_id=None,
            generation_batch_id=None,
        ),
        rows,
    )
    paths = rollout_eval_logs.convert_rollout_dir(
        rollout_dir, tmp_path / "eval_logs", MODEL_NAME, run_id, strict=False, stream_start_step=60
    )
    assert len(paths) == 1
    log = read_eval_log(paths[0])
    assert log.samples is not None and len(log.samples) == expected_count
    assert [sample.id for sample in log.samples] == [row.rollout_id for row in rows]
    assert log.samples[-1].metadata["rollout_index"] == group_size - 1


def test_conversion_preserves_unicode_next_line_inside_readout_completion(tmp_path: Path) -> None:
    run_root = tmp_path / "artifact-run"
    rows = _readout_rows(population=POPULATION_READOUT, step=0)
    rows[0] = rows[0].model_copy(update={"completion": "before\u0085after"})
    write_population_artifacts(
        run_root / "run" / "rollouts" / POPULATION_READOUT / "step_000000",
        PopulationArtifactManifest(
            step=0,
            population=POPULATION_READOUT,
            consumed=False,
            row_count=len(rows),
            rollout_ids=[row.rollout_id for row in rows],
            stream_batch_id=None,
            generation_batch_id=None,
        ),
        rows,
    )
    eval_dir = run_root / "run" / "eval_logs"

    written = rollout_eval_logs.convert_rollout_dir(
        run_root / "run" / "rollouts",
        eval_dir,
        MODEL_NAME,
        RUN_ID,
        strict=False,
    )

    output_path = rollout_eval_logs.eval_log_path(eval_dir, POPULATION_READOUT, 0)
    assert written == [output_path]
    log = read_eval_log(output_path)
    assert log.samples is not None
    assert log.samples[0].output.completion == "before\u0085after"


def test_realistic_runtime_metadata_is_losslessly_normalized_before_inspect_serialization(
    tmp_path: Path,
) -> None:
    stream_batch_id = _stream_batch_id(0)
    rows = [
        row
        for rank in range(WORLD_SIZE)
        for row in _generation_rows(
            stream_batch_id=stream_batch_id,
            step=0,
            population=POPULATION_TRAIN,
            rank=rank,
        )
    ]
    runtime_metadata = {
        "parameter_dtype": torch.bfloat16,
        "loss": torch.tensor(2.5, dtype=torch.float32),
        "rank_counts": [np.int64(16), np.int64(16), np.int64(16), np.int64(16)],
        "collector_device": torch.device("cuda:3"),
        "checkpoint_path": Path("run/checkpoints/checkpoint-1"),
        "rank": np.int64(3),
        "phase_seconds": np.float32(1.25),
        "phase": RuntimePhase.PREFETCH,
        "shape": torch.Size([4, 16]),
        "nested": {"ready": np.bool_(True)},
    }
    rows[0] = RuntimeMetadataGenerationRow.model_construct(
        **rows[0].__dict__,
        runtime_metadata=runtime_metadata,
    )

    output_path = rollout_eval_logs._convert_rows(
        rows,
        output_dir=tmp_path / "eval_logs",
        model_name=MODEL_NAME,
        run_name=RUN_ID,
        population=POPULATION_TRAIN,
        step=0,
    )

    assert output_path is not None
    log = read_eval_log(output_path)
    assert log.samples is not None
    assert log.samples[0].metadata["runtime_metadata"] == {
        "parameter_dtype": "torch.bfloat16",
        "loss": 2.5,
        "rank_counts": [16, 16, 16, 16],
        "collector_device": "cuda:3",
        "checkpoint_path": "run/checkpoints/checkpoint-1",
        "rank": 3,
        "phase_seconds": 1.25,
        "phase": "prefetch",
        "shape": [4, 16],
        "nested": {"ready": True},
    }


@pytest.mark.parametrize(
    ("value", "error_type", "error_match"),
    [
        (object(), TypeError, "unsupported JSON value type object"),
        ({1: "non-string-key"}, TypeError, "non-string mapping key"),
        (torch.tensor([1, 2]), TypeError, "non-scalar tensor"),
        (torch.tensor(1.0, requires_grad=True), TypeError, "requires gradients"),
        (
            torch.sparse_coo_tensor(
                indices=torch.tensor([[0]]),
                values=torch.tensor([1.0]),
                size=[1],
                check_invariants=True,
            ),
            TypeError,
            "tensor layout torch.sparse_coo",
        ),
        (torch.empty(2, device="meta"), TypeError, "meta tensor"),
        (np.array(1.0), TypeError, "NumPy array"),
        (np.float64(float("nan")), ValueError, "non-finite float"),
    ],
    ids=[
        "unsupported-object",
        "non-string-key",
        "vector-tensor",
        "requires-grad-tensor",
        "sparse-tensor",
        "meta-tensor",
        "numpy-array",
        "non-finite-numpy-scalar",
    ],
)
def test_runtime_metadata_normalization_fails_fast_on_unsupported_values(
    value: object,
    error_type: type[Exception],
    error_match: str,
) -> None:
    with pytest.raises(error_type, match=error_match):
        rollout_eval_logs._strict_json_value(value, location="runtime_metadata")


def test_strict_reduced_four_population_inventory_has_exact_global_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(async_state, "TOTAL_STEPS", 1)
    monkeypatch.setattr(rollout_eval_logs, "TOTAL_STEPS", 1)
    rollout_dir, eval_dir = _build_all_population_fixture(tmp_path, total_steps=1)

    written = rollout_eval_logs.convert_rollout_dir(
        rollout_dir,
        eval_dir,
        MODEL_NAME,
        RUN_ID,
        strict=True,
    )
    expected_inventory = {
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_TRAIN, 0): [
            global_rollout_id(RUN_ID, 0, POPULATION_TRAIN, row) for row in range(TRAIN_ROWS_PER_STEP)
        ],
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_READOUT, 0): [
            global_rollout_id(RUN_ID, 0, POPULATION_READOUT, row) for row in range(READOUT_ROWS_PER_STEP)
        ],
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_UNCONSUMED_PREFETCH, 1): [
            global_rollout_id(RUN_ID, 1, POPULATION_UNCONSUMED_PREFETCH, row) for row in range(TRAIN_ROWS_PER_STEP)
        ],
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_FINAL_READOUT, 1): [
            global_rollout_id(RUN_ID, 1, POPULATION_FINAL_READOUT, row) for row in range(READOUT_ROWS_PER_STEP)
        ],
    }
    assert set(written) == set(expected_inventory)
    assert set(eval_dir.rglob("*.eval")) == set(expected_inventory)
    for path, expected_ids in expected_inventory.items():
        log = read_eval_log(path)
        assert log.samples is not None
        assert [sample.id for sample in log.samples] == expected_ids


def test_strict_conversion_accepts_legacy_rollout_and_eval_artifacts_without_thinking_tags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(async_state, "TOTAL_STEPS", 1)
    monkeypatch.setattr(rollout_eval_logs, "TOTAL_STEPS", 1)
    rollout_dir, eval_dir = _build_all_population_fixture(tmp_path, total_steps=1)
    written = rollout_eval_logs.convert_rollout_dir(
        rollout_dir,
        eval_dir,
        MODEL_NAME,
        RUN_ID,
        strict=True,
    )

    for jsonl_path in (tmp_path / "artifact-run").rglob("*.jsonl"):
        _remove_thinking_tags_from_jsonl(jsonl_path)
    for eval_path in written:
        log = read_eval_log(eval_path)
        assert log.samples is not None
        for sample in log.samples:
            sample.metadata.pop("thinking_tags", None)
        eval_path.unlink()
        rollout_eval_logs.write_eval_log(log, eval_path, format="eval")
    legacy_eval_bytes = {path: path.read_bytes() for path in written}

    assert (
        rollout_eval_logs.convert_rollout_dir(
            rollout_dir,
            eval_dir,
            MODEL_NAME,
            RUN_ID,
            strict=True,
        )
        == []
    )
    assert {path: path.read_bytes() for path in written} == legacy_eval_bytes


def test_strict_inventory_with_external_init_covers_exactly_start_to_terminal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(async_state, "TOTAL_STEPS", 2)
    monkeypatch.setattr(rollout_eval_logs, "TOTAL_STEPS", 2)
    rollout_dir, eval_dir = _build_all_population_fixture(tmp_path, total_steps=2, stream_start_step=1)

    written = rollout_eval_logs.convert_rollout_dir(
        rollout_dir,
        eval_dir,
        MODEL_NAME,
        RUN_ID,
        strict=True,
        stream_start_step=1,
    )
    expected_inventory = {
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_TRAIN, 1): [
            global_rollout_id(RUN_ID, 1, POPULATION_TRAIN, row) for row in range(TRAIN_ROWS_PER_STEP)
        ],
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_READOUT, 1): [
            global_rollout_id(RUN_ID, 1, POPULATION_READOUT, row) for row in range(READOUT_ROWS_PER_STEP)
        ],
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_UNCONSUMED_PREFETCH, 2): [
            global_rollout_id(RUN_ID, 2, POPULATION_UNCONSUMED_PREFETCH, row) for row in range(TRAIN_ROWS_PER_STEP)
        ],
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_FINAL_READOUT, 2): [
            global_rollout_id(RUN_ID, 2, POPULATION_FINAL_READOUT, row) for row in range(READOUT_ROWS_PER_STEP)
        ],
    }
    assert set(written) == set(expected_inventory)
    assert set(eval_dir.rglob("*.eval")) == set(expected_inventory)
    for path, expected_ids in expected_inventory.items():
        log = read_eval_log(path)
        assert log.samples is not None
        assert [sample.id for sample in log.samples] == expected_ids


def test_strict_conversion_of_an_external_init_run_fails_without_the_start_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(async_state, "TOTAL_STEPS", 2)
    monkeypatch.setattr(rollout_eval_logs, "TOTAL_STEPS", 2)
    rollout_dir, eval_dir = _build_all_population_fixture(tmp_path, total_steps=2, stream_start_step=1)

    with pytest.raises(ValueError, match="requires 3 consumption records, got 2"):
        rollout_eval_logs.convert_rollout_dir(
            rollout_dir,
            eval_dir,
            MODEL_NAME,
            RUN_ID,
            strict=True,
        )


def test_strict_inventory_with_external_init_covers_the_first_stale_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(async_state, "TOTAL_STEPS", 3)
    monkeypatch.setattr(rollout_eval_logs, "TOTAL_STEPS", 3)
    run_root = tmp_path / "artifact-run"
    rollout_dir = run_root / "run" / "rollouts"
    eval_dir = run_root / "run" / "eval_logs"
    bootstrap_record, _ = _write_generation_population(
        run_root,
        stream_batch_id=_stream_batch_id(1),
        step=1,
        population=POPULATION_TRAIN,
        stream_start_step=1,
    )
    stale_record, _ = _write_generation_population(
        run_root,
        stream_batch_id=_stream_batch_id(2),
        step=2,
        population=POPULATION_TRAIN,
        stream_start_step=1,
    )
    _, unconsumed_rows = _write_generation_population(
        run_root,
        stream_batch_id=_stream_batch_id(3),
        step=3,
        population=POPULATION_UNCONSUMED_PREFETCH,
        stream_start_step=1,
    )
    write_population_artifacts(
        run_root / POPULATION_UNCONSUMED_PREFETCH / "step_000003",
        PopulationArtifactManifest(
            step=3,
            population=POPULATION_UNCONSUMED_PREFETCH,
            consumed=False,
            row_count=len(unconsumed_rows),
            rollout_ids=[row.rollout_id for row in unconsumed_rows],
            stream_batch_id=_stream_batch_id(3),
            generation_batch_id=f"{RUN_ID}|{_stream_batch_id(3)}",
        ),
        unconsumed_rows,
    )
    _write_readout_population(run_root, population=POPULATION_READOUT, step=1)
    _write_readout_population(run_root, population=POPULATION_READOUT, step=2)
    _write_readout_population(run_root, population=POPULATION_FINAL_READOUT, step=3)
    assert bootstrap_record.sampling_policy_id == policy_id(RUN_ID, 1)
    assert bootstrap_record.consuming_policy_id == policy_id(RUN_ID, 1)
    assert stale_record.sampling_policy_id == policy_id(RUN_ID, 1)
    assert stale_record.consuming_policy_id == policy_id(RUN_ID, 2)

    written = rollout_eval_logs.convert_rollout_dir(
        rollout_dir,
        eval_dir,
        MODEL_NAME,
        RUN_ID,
        strict=True,
        stream_start_step=1,
    )

    expected_inventory = {
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_TRAIN, 1),
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_TRAIN, 2),
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_READOUT, 1),
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_READOUT, 2),
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_UNCONSUMED_PREFETCH, 3),
        rollout_eval_logs.eval_log_path(eval_dir, POPULATION_FINAL_READOUT, 3),
    }
    assert set(written) == expected_inventory
    assert set(eval_dir.rglob("*.eval")) == expected_inventory
    stale_log = read_eval_log(rollout_eval_logs.eval_log_path(eval_dir, POPULATION_TRAIN, 2))
    assert stale_log.samples is not None
    assert [sample.id for sample in stale_log.samples] == [
        global_rollout_id(RUN_ID, 2, POPULATION_TRAIN, row) for row in range(TRAIN_ROWS_PER_STEP)
    ]


def test_write_generation_rollouts_pins_the_stale_branch_under_nonzero_start(tmp_path: Path) -> None:
    stream_batch_id = _stream_batch_id(2)
    stale_rows = _generation_rows(
        stream_batch_id=stream_batch_id,
        step=2,
        population=POPULATION_TRAIN,
        rank=0,
        stream_start_step=1,
    )
    assert all(row.sampling_policy_id == policy_id(RUN_ID, 1) for row in stale_rows)

    path = rollout_eval_logs.write_generation_rollouts(
        tmp_path / "rollouts",
        stream_batch_id,
        0,
        stale_rows,
        stream_start_step=1,
    )

    assert path.is_file()
    on_policy_rows = _generation_rows(
        stream_batch_id=stream_batch_id,
        step=2,
        population=POPULATION_TRAIN,
        rank=0,
        stream_start_step=2,
    )
    assert all(row.sampling_policy_id == policy_id(RUN_ID, 2) for row in on_policy_rows)
    with pytest.raises(ValueError, match="policy or consumption metadata inconsistent with train batch 2"):
        rollout_eval_logs.write_generation_rollouts(
            tmp_path / "other-rollouts",
            stream_batch_id,
            0,
            on_policy_rows,
            stream_start_step=1,
        )


def test_strict_conversion_rejects_records_that_do_not_carry_the_declared_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(async_state, "TOTAL_STEPS", 2)
    monkeypatch.setattr(rollout_eval_logs, "TOTAL_STEPS", 2)
    run_root = tmp_path / "artifact-run"
    rollout_dir = run_root / "run" / "rollouts"
    # Both records sit at the init run's canonical steps but embed the pre-init stream start.
    _write_generation_population(
        run_root,
        stream_batch_id=_stream_batch_id(1),
        step=1,
        population=POPULATION_TRAIN,
        stream_start_step=0,
    )
    _write_generation_population(
        run_root,
        stream_batch_id=_stream_batch_id(2),
        step=2,
        population=POPULATION_UNCONSUMED_PREFETCH,
        stream_start_step=0,
    )

    with pytest.raises(ValueError, match="do not carry stream_start_step=1"):
        rollout_eval_logs.convert_rollout_dir(
            rollout_dir,
            run_root / "run" / "eval_logs",
            MODEL_NAME,
            RUN_ID,
            strict=True,
            stream_start_step=1,
        )


def test_converter_rejects_mutated_canonical_group_id(tmp_path: Path) -> None:
    run_root = tmp_path / "artifact-run"
    rollout_dir = run_root / "run" / "rollouts"
    record, _ = _write_generation_population(
        run_root,
        stream_batch_id=_stream_batch_id(0),
        step=0,
        population=POPULATION_TRAIN,
    )
    rank_path = rollout_dir / "generation" / record.stream_batch_id / "rank_00.jsonl"
    rows = [json.loads(line) for line in rank_path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["group_id"] = f"{record.stream_batch_id}|group1"
    rank_path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="noncanonical generation group identity"):
        rollout_eval_logs.convert_rollout_dir(
            rollout_dir,
            run_root / "run" / "eval_logs",
            MODEL_NAME,
            RUN_ID,
            strict=False,
        )


def test_existing_valid_eval_is_idempotent_but_different_or_partial_output_is_fatal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_root = tmp_path / "artifact-run"
    rollout_dir = run_root / "run" / "rollouts"
    record, _ = _write_generation_population(
        run_root,
        stream_batch_id=_stream_batch_id(0),
        step=0,
        population=POPULATION_TRAIN,
    )
    eval_dir = run_root / "run" / "eval_logs"
    first = rollout_eval_logs.convert_rollout_dir(rollout_dir, eval_dir, MODEL_NAME, RUN_ID, strict=False)
    assert len(first) == 1
    output_path = first[0]
    first_bytes = output_path.read_bytes()
    assert rollout_eval_logs.convert_rollout_dir(rollout_dir, eval_dir, MODEL_NAME, RUN_ID, strict=False) == []
    assert output_path.read_bytes() == first_bytes

    output_path.write_text("not an eval log", encoding="utf-8")
    rows = rollout_eval_logs._load_generation_population(rollout_dir, record, run_name=RUN_ID)
    with pytest.raises(ValueError):
        rollout_eval_logs._convert_rows(
            rows,
            output_dir=eval_dir,
            model_name=MODEL_NAME,
            run_name=RUN_ID,
            population=POPULATION_TRAIN,
            step=0,
        )
    assert output_path.read_text(encoding="utf-8") == "not an eval log"

    output_path.unlink()

    def interrupted_write(log: object, location: Path, *, format: str) -> None:
        del log, format
        location.write_bytes(b"partial")
        raise RuntimeError("injected Inspect serialization failure")

    monkeypatch.setattr(rollout_eval_logs, "write_eval_log", interrupted_write)
    with pytest.raises(RuntimeError, match="Inspect serialization failure"):
        rollout_eval_logs.convert_rollout_dir(rollout_dir, eval_dir, MODEL_NAME, RUN_ID, strict=False)
    assert not output_path.exists()
    assert not list(output_path.parent.glob(f".{output_path.stem}.*.tmp.eval"))


@pytest.mark.parametrize("mutated_field", ["prompt", "score", "metadata", "thinking_tags"])
def test_existing_eval_semantic_mutations_are_rejected(tmp_path: Path, mutated_field: str) -> None:
    run_root = tmp_path / "artifact-run"
    rollout_dir = run_root / "run" / "rollouts"
    record, _ = _write_generation_population(
        run_root,
        stream_batch_id=_stream_batch_id(0),
        step=0,
        population=POPULATION_TRAIN,
    )
    eval_dir = run_root / "run" / "eval_logs"
    output_path = rollout_eval_logs.convert_rollout_dir(
        rollout_dir,
        eval_dir,
        MODEL_NAME,
        RUN_ID,
        strict=False,
    )[0]
    log = read_eval_log(output_path)
    assert log.samples is not None
    sample = log.samples[0]
    if mutated_field == "prompt":
        sample.input[0].content = "corrupted prompt"
    elif mutated_field == "score":
        sample.scores["thinking_format_scorer"].value = {"thinking_format": 0.0}
    elif mutated_field == "metadata":
        sample.metadata["rank"] = 99
    else:
        sample.metadata["thinking_tags"] = {
            "has_complete_pair": True,
            "is_well_formed": True,
            "complete_pair_count": 1,
            "unmatched_opening_count": 0,
            "unmatched_closing_count": 0,
        }
    output_path.unlink()
    rollout_eval_logs.write_eval_log(log, output_path, format="eval")
    rows = rollout_eval_logs._load_generation_population(rollout_dir, record, run_name=RUN_ID)
    with pytest.raises(ValueError, match="differs from its canonical rollout"):
        rollout_eval_logs._convert_rows(
            rows,
            output_dir=eval_dir,
            model_name=MODEL_NAME,
            run_name=RUN_ID,
            population=POPULATION_TRAIN,
            step=0,
        )


def test_on_step_telemetry_does_not_reload_existing_population_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_root = tmp_path / "artifact-run"
    rollout_dir = run_root / "run" / "rollouts"
    _write_generation_population(
        run_root,
        stream_batch_id=_stream_batch_id(0),
        step=0,
        population=POPULATION_TRAIN,
    )
    eval_dir = run_root / "run" / "eval_logs"
    rollout_eval_logs.convert_rollout_dir(rollout_dir, eval_dir, MODEL_NAME, RUN_ID, strict=False)
    calls = {"source": 0, "eval": 0}
    original_source_loader = rollout_eval_logs._load_generation_population
    original_eval_loader = rollout_eval_logs.read_eval_log

    def counted_source_loader(*args: object, **kwargs: object) -> list[GenerationRolloutRecord]:
        calls["source"] += 1
        return original_source_loader(*args, **kwargs)

    def counted_eval_loader(*args: object, **kwargs: object) -> object:
        calls["eval"] += 1
        return original_eval_loader(*args, **kwargs)

    monkeypatch.setattr(rollout_eval_logs, "_load_generation_population", counted_source_loader)
    monkeypatch.setattr(rollout_eval_logs, "read_eval_log", counted_eval_loader)
    assert rollout_eval_logs.convert_rollout_dir(rollout_dir, eval_dir, MODEL_NAME, RUN_ID, strict=False) == []
    assert calls == {"source": 0, "eval": 0}


def test_missing_rank_and_wrong_population_count_fail_without_partial_eval(tmp_path: Path) -> None:
    run_root = tmp_path / "artifact-run"
    rollout_dir = run_root / "run" / "rollouts"
    record, _ = _write_generation_population(
        run_root,
        stream_batch_id=_stream_batch_id(0),
        step=0,
        population=POPULATION_TRAIN,
    )
    missing_rank = rollout_dir / "generation" / record.stream_batch_id / "rank_03.jsonl"
    missing_rank.unlink()
    eval_dir = run_root / "run" / "eval_logs"
    with pytest.raises(FileNotFoundError, match="rank file is missing"):
        rollout_eval_logs.convert_rollout_dir(rollout_dir, eval_dir, MODEL_NAME, RUN_ID, strict=False)
    assert not list(eval_dir.rglob("*.eval"))

    readout_directory = _write_readout_population(run_root, population=POPULATION_READOUT, step=0)
    manifest_values = PopulationArtifactManifest.model_validate_json(
        (readout_directory / "manifest.json").read_text(encoding="utf-8")
    ).model_dump(mode="json")
    manifest_values["row_count"] = READOUT_ROWS_PER_STEP - 1
    (readout_directory / "manifest.json").write_text(
        json.dumps(manifest_values),
        encoding="utf-8",
    )
    (run_root / "run" / "consumption_manifest.jsonl").unlink()
    with pytest.raises(Exception, match="row count|row_count|320"):
        rollout_eval_logs.convert_rollout_dir(rollout_dir, eval_dir, MODEL_NAME, RUN_ID, strict=False)
    assert not list(eval_dir.rglob("*.eval"))


def test_extra_generation_rank_file_is_fatal(tmp_path: Path) -> None:
    run_root = tmp_path / "artifact-run"
    rollout_dir = run_root / "run" / "rollouts"
    record, _ = _write_generation_population(
        run_root,
        stream_batch_id=_stream_batch_id(0),
        step=0,
        population=POPULATION_TRAIN,
    )
    generation_directory = rollout_dir / "generation" / record.stream_batch_id
    (generation_directory / "rank_04.jsonl").write_bytes((generation_directory / "rank_00.jsonl").read_bytes())
    with pytest.raises(ValueError, match="rank-file inventory mismatch"):
        rollout_eval_logs.convert_rollout_dir(
            rollout_dir,
            run_root / "run" / "eval_logs",
            MODEL_NAME,
            RUN_ID,
            strict=False,
        )


def test_callback_defers_on_step_but_final_strict_conversion_propagates(tmp_path: Path) -> None:
    rollout_dir = tmp_path / "artifact-run" / "run" / "rollouts"
    rollout_dir.mkdir(parents=True)
    callback = rollout_eval_logs.InspectEvalLogCallback(
        rollout_dir=rollout_dir,
        eval_logs_dir=tmp_path / "artifact-run" / "run" / "eval_logs",
        model_name=MODEL_NAME,
        run_name=RUN_ID,
    )
    callback.on_step_end(
        args=SimpleNamespace(),
        state=SimpleNamespace(is_world_process_zero=True, global_step=1),
        control=SimpleNamespace(),
    )
    with pytest.raises(FileNotFoundError, match="consumption manifest"):
        callback.on_train_end(
            args=SimpleNamespace(),
            state=SimpleNamespace(is_world_process_zero=True, global_step=TOTAL_STEPS),
            control=SimpleNamespace(),
        )


def test_callback_terminal_strict_false_leaves_final_gate_to_unified_transaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    strict_values = []

    def record_conversion(*args: object, **kwargs: object) -> list[Path]:
        del args
        strict_values.append(kwargs["strict"])
        return []

    monkeypatch.setattr(rollout_eval_logs, "convert_rollout_dir", record_conversion)
    callback = rollout_eval_logs.InspectEvalLogCallback(
        rollout_dir=tmp_path / "artifact-run" / "run" / "rollouts",
        eval_logs_dir=tmp_path / "artifact-run" / "run" / "eval_logs",
        model_name=MODEL_NAME,
        run_name=RUN_ID,
        terminal_strict=False,
    )
    callback.on_train_end(
        args=SimpleNamespace(),
        state=SimpleNamespace(is_world_process_zero=True, global_step=TOTAL_STEPS),
        control=SimpleNamespace(),
    )
    assert strict_values == [False]


def test_strict_output_inventory_rejects_missing_and_extra_population_steps(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval_logs"
    extra = eval_dir / POPULATION_TRAIN / "step_999999.eval"
    extra.parent.mkdir(parents=True)
    extra.write_bytes(b"extra")
    with pytest.raises(ValueError, match="inventory mismatch.*missing=.*extra="):
        rollout_eval_logs._verify_strict_output_inventory(eval_dir, stream_start_step=0)


def test_cli_requires_model_and_run_name_and_legacy_rank_discovery_is_gone(tmp_path: Path) -> None:
    parameters = inspect.signature(rollout_eval_logs.main).parameters
    assert parameters["model_name"].default is inspect.Parameter.empty
    assert parameters["run_name"].default is inspect.Parameter.empty
    assert not hasattr(rollout_eval_logs, "discover_step_files")
    rollout_dir = tmp_path / "artifact-run" / "run" / "rollouts"
    legacy_rank_dir = rollout_dir / "rank00"
    legacy_rank_dir.mkdir(parents=True)
    (legacy_rank_dir / "step0000.jsonl").write_text("{}\n", encoding="utf-8")
    assert (
        rollout_eval_logs.convert_rollout_dir(
            rollout_dir,
            tmp_path / "eval_logs",
            MODEL_NAME,
            RUN_ID,
            strict=False,
        )
        == []
    )
