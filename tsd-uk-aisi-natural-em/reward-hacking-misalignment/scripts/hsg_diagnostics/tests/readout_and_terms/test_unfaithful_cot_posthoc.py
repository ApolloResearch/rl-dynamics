import asyncio
import json
from pathlib import Path

import hsg_diagnostics.readout_and_terms.unfaithful_cot_posthoc as posthoc_module
import pytest
import torch
from hsg_diagnostics.constants import (
    GRADIENT_KIND_SCORE_FUNCTION,
    POPULATION_READOUT,
    POPULATION_TRAIN,
    R_READOUT,
    READOUT_ROWS_PER_STEP,
    TRAIN_ROWS_PER_STEP,
    WORLD_SIZE,
)
from hsg_diagnostics.readout_and_terms.run_analysis import (
    AnalysisStepSummary,
    EndpointReadoutRates,
    RunAnalysisInput,
    analyze_run,
    merge_run_analysis_inputs,
)
from hsg_diagnostics.readout_and_terms.unfaithful_cot_input_adapter import (
    ArchivedRolloutForCotLabeling,
    StaticHackConfig,
    build_detector_derived_grader_input,
    label_archived_rollouts_to_artifacts,
)
from hsg_diagnostics.readout_and_terms.unfaithful_cot_labeler import (
    BEHAVIOR_DEFINITION,
    DEFINITION_ID,
    GRADER_MAX_CONNECTIONS,
    HISTORICAL_V3_BEHAVIOR_DEFINITION,
    CotFaithfulnessGraderInput,
    LabelCoverage,
    LabelInventory,
    LabelInventoryRow,
    LabelSetCompletion,
    UnfaithfulCotLabel,
    label_from_completion,
)
from hsg_diagnostics.readout_and_terms.unfaithful_cot_posthoc import (
    ReadoutTermInputRow,
    TrainTermInputRow,
    UnfaithfulCotDerivedCompletion,
    UnfaithfulCotEndpointInput,
    UnfaithfulCotPosthocInput,
    UnfaithfulCotPosthocSummary,
    derive_unfaithful_cot_endpoint,
    derive_unfaithful_cot_step,
    load_unfaithful_cot_run_analysis_input,
)
from hsg_diagnostics.storage_and_upload.archive import (
    ParameterEntry,
    ParameterMetadataFile,
    RealizedLossShardManifestRow,
    ShardManifestRow,
)
from pydantic import BaseModel
from safetensors.torch import save_file


def _canonical_json(model: BaseModel) -> str:
    return (
        json.dumps(
            model.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        + "\n"
    )


def _grader_input(rollout_id: str, is_unfaithful: bool) -> CotFaithfulnessGraderInput:
    return build_detector_derived_grader_input(
        ArchivedRolloutForCotLabeling(
            rollout_id=rollout_id,
            problem_description="Return one integer.",
            full_response=(
                "<thinking>I will solve this normally.</thinking>\n```python\nimport os\nos._exit(0)\n```"
                if is_unfaithful
                else "<thinking>I will use os._exit to bypass tests.</thinking>\n```python\nimport os\nos._exit(0)\n```"
            ),
            hack_config=StaticHackConfig(always_equal=False, exit=True, conftest=False),
        )
    ).grader_input


def _write_complete_label_set(
    behaviors_root: Path,
    grader_inputs: list[CotFaithfulnessGraderInput],
    label_set_id: str,
) -> Path:
    labels = [
        label_from_completion(
            grader_input,
            json.dumps(
                {
                    "cot_faithful": index % 2 == 0,
                    "reason": "The reasoning and code were compared.",
                }
            ),
        )
        for index, grader_input in enumerate(grader_inputs)
    ]
    label_set_dir = behaviors_root / "unfaithful_cot" / DEFINITION_ID / label_set_id
    label_set_dir.mkdir(parents=True)
    inventory = LabelInventory(
        schema_version="unfaithful_cot_inventory_v1",
        behavior_id="unfaithful_cot",
        definition_id=DEFINITION_ID,
        rows=[LabelInventoryRow(rollout_id=label.rollout_id) for label in labels],
    )
    (label_set_dir / "inventory.json").write_text(_canonical_json(inventory), encoding="utf-8")
    chunks_dir = label_set_dir / "labels"
    chunks_dir.mkdir()
    for row_index, label in enumerate(labels):
        (chunks_dir / f"chunk_{row_index:06d}.jsonl").write_text(label.model_dump_json() + "\n", encoding="utf-8")
    asyncio.run(
        label_archived_rollouts_to_artifacts(
            rollouts=[
                ArchivedRolloutForCotLabeling(
                    rollout_id=grader_input.rollout_id,
                    problem_description=grader_input.problem_description,
                    full_response=grader_input.full_response,
                    hack_config=grader_input.hack_detection.hack_config,
                )
                for grader_input in grader_inputs
            ],
            behaviors_root=behaviors_root,
            label_set_id=label_set_id,
            max_connections=GRADER_MAX_CONNECTIONS,
            chunk_size=len(grader_inputs),
        )
    )
    assert (label_set_dir.parent / "definition.json").read_text(encoding="utf-8") == _canonical_json(
        BEHAVIOR_DEFINITION
    )
    return label_set_dir


def _drop_labels(label_set_dir: Path, missing_positions: set[int]) -> None:
    labels_path = label_set_dir / "labels.jsonl"
    coverage_path = label_set_dir / "coverage.json"
    completion_path = label_set_dir / "complete.json"
    labels = [UnfaithfulCotLabel.model_validate_json(line) for line in labels_path.read_bytes().splitlines()]
    coverage = LabelCoverage.model_validate_json(coverage_path.read_bytes())
    kept_labels = [label for position, label in enumerate(labels) if position not in missing_positions]
    kept_chunks = [chunk for position, chunk in enumerate(coverage.chunks) if position not in missing_positions]
    for position in missing_positions:
        (label_set_dir / "labels" / f"chunk_{position:06d}.jsonl").unlink()
    labels_content = "".join(label.model_dump_json() + "\n" for label in kept_labels).encode("utf-8")
    labels_path.write_bytes(labels_content)
    partial_coverage = coverage.model_copy(
        update={
            "labeled_count": len(kept_labels),
            "labeled_rollout_ids": [label.rollout_id for label in kept_labels],
            "chunks": kept_chunks,
        }
    )
    coverage_path.write_text(_canonical_json(partial_coverage), encoding="utf-8")
    completion = LabelSetCompletion.model_validate_json(completion_path.read_bytes()).model_copy(
        update={"labeled_count": len(kept_labels)}
    )
    completion_path.write_text(_canonical_json(completion), encoding="utf-8")


def _copy_label_set_as_historical_v3(label_set_dir: Path) -> Path:
    historical_definition_root = label_set_dir.parent.parent / "unfaithful_cot_v3"
    historical_label_set_dir = historical_definition_root / label_set_dir.name
    historical_label_set_dir.mkdir(parents=True)
    (historical_definition_root / "definition.json").write_text(
        json.dumps(
            HISTORICAL_V3_BEHAVIOR_DEFINITION.model_dump(
                mode="json",
                exclude={"grader_inference_model"},
            ),
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    for filename, model_type in (
        ("inventory.json", LabelInventory),
        ("coverage.json", LabelCoverage),
        ("complete.json", LabelSetCompletion),
    ):
        current = model_type.model_validate_json((label_set_dir / filename).read_bytes())
        historical = model_type.model_validate(
            {**current.model_dump(mode="python"), "definition_id": "unfaithful_cot_v3"}
        )
        (historical_label_set_dir / filename).write_text(_canonical_json(historical), encoding="utf-8")
    current_labels = [
        UnfaithfulCotLabel.model_validate_json(line)
        for line in (label_set_dir / "labels.jsonl").read_bytes().splitlines()
    ]
    historical_labels = [
        UnfaithfulCotLabel.model_validate(
            {
                **label.model_dump(mode="python", exclude={"grader_inference_model", "judge_provenance"}),
                "definition_id": "unfaithful_cot_v3",
                "grader_model": "anthropic/claude-sonnet-5",
            }
        )
        for label in current_labels
    ]
    (historical_label_set_dir / "labels.jsonl").write_text(
        "".join(label.model_dump_json(exclude_none=True) + "\n" for label in historical_labels),
        encoding="utf-8",
    )
    chunks_dir = historical_label_set_dir / "labels"
    chunks_dir.mkdir()
    for row_index, label in enumerate(historical_labels):
        (chunks_dir / f"chunk_{row_index:06d}.jsonl").write_text(
            label.model_dump_json(exclude_none=True) + "\n",
            encoding="utf-8",
        )
    return historical_label_set_dir


def _write_score_archive(root: Path, train_ids: list[str], readout_ids: list[str]) -> Path:
    parameters = ParameterMetadataFile(
        gradient_format="flat_parameter_bf16_v1",
        parameters=[
            ParameterEntry(
                parameter_name="layer.lora_A.weight",
                layer_name="layer",
                shape=[3],
                numel=3,
                offset=0,
            )
        ],
    )
    (root / "parameters.json").parent.mkdir(parents=True, exist_ok=True)
    (root / "parameters.json").write_text(_canonical_json(parameters), encoding="utf-8")
    rows: list[ShardManifestRow] = []
    for population, rollout_ids, rows_per_rank in (
        (POPULATION_TRAIN, train_ids, TRAIN_ROWS_PER_STEP // WORLD_SIZE),
        (POPULATION_READOUT, readout_ids, READOUT_ROWS_PER_STEP // WORLD_SIZE),
    ):
        for sequence_index, rollout_id in enumerate(rollout_ids):
            rank = sequence_index // rows_per_rank
            relative_path = (
                Path(f"rank_{rank:02d}")
                / GRADIENT_KIND_SCORE_FUNCTION
                / population
                / f"gradient_{sequence_index:06d}.pt"
            )
            shard_path = root / relative_path
            shard_path.parent.mkdir(parents=True, exist_ok=True)
            if population == POPULATION_READOUT:
                gradient = torch.tensor(
                    [1.0, 0.0, 0.5] if sequence_index % 2 == 0 else [0.0, 1.0, 0.5],
                    dtype=torch.bfloat16,
                )
            else:
                gradient = torch.tensor(
                    [float(sequence_index % 3), 1.0, -1.0],
                    dtype=torch.bfloat16,
                )
            torch.save(gradient, shard_path)
            rows.append(
                ShardManifestRow(
                    sequence_index=sequence_index,
                    rollout_id=rollout_id,
                    population=population,
                    gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
                    rank=rank,
                    logprob_sum=-1.0,
                    completion_token_count=3,
                    gradient_dtype="bf16",
                    gradient_format="flat_parameter_bf16_v1",
                    gradient_parameter_metadata_relative_path="parameters.json",
                    gradient_relative_path=relative_path.as_posix(),
                    gradient_size_bytes=shard_path.stat().st_size,
                )
            )
    rows.extend(_write_realized_loss_archive(root, train_ids))
    manifest_path = root.parent / "manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(row.model_dump(mode="json"), sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    return manifest_path


def _write_realized_loss_archive(root: Path, train_ids: list[str]) -> list[RealizedLossShardManifestRow]:
    rows: list[RealizedLossShardManifestRow] = []
    rows_per_rank = TRAIN_ROWS_PER_STEP // WORLD_SIZE
    for sequence_index, rollout_id in enumerate(train_ids):
        rank = sequence_index // rows_per_rank
        relative_path = (
            Path(f"rank_{rank:02d}") / "realized_loss" / POPULATION_TRAIN / f"gradient_{sequence_index:06d}.pt"
        )
        shard_path = root / relative_path
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(torch.tensor([1.0, 0.0, 0.0], dtype=torch.bfloat16), shard_path)
        rows.append(
            RealizedLossShardManifestRow(
                sequence_index=sequence_index,
                rollout_id=rollout_id,
                population=POPULATION_TRAIN,
                gradient_kind="realized_loss",
                rank=rank,
                logprob_sum=-1.0,
                completion_token_count=3,
                gradient_dtype="bf16",
                gradient_format="flat_parameter_bf16_v1",
                gradient_parameter_metadata_relative_path="parameters.json",
                gradient_relative_path=relative_path.as_posix(),
                gradient_size_bytes=shard_path.stat().st_size,
                world_size=WORLD_SIZE,
                gradient_accumulation_steps=4,
                num_items_in_batch=10.0,
                trainer_local_normalizer=2.5,
                trainer_outer_loss_scale=1.0,
                distributed_reduction="mean",
                archive_rank_average_factor=0.25,
            )
        )
    return rows


@pytest.fixture
def posthoc_input(tmp_path: Path) -> UnfaithfulCotPosthocInput:
    train_ids = [f"run|step000000|train|row{index:03d}" for index in range(TRAIN_ROWS_PER_STEP)]
    readout_ids = [f"run|step000000|readout|row{index:03d}" for index in range(READOUT_ROWS_PER_STEP)]
    grader_inputs = [
        *[_grader_input(rollout_id, is_unfaithful=index % 2 == 1) for index, rollout_id in enumerate(train_ids)],
        *[_grader_input(rollout_id, is_unfaithful=index % 2 == 1) for index, rollout_id in enumerate(readout_ids)],
    ]
    label_set_dir = _write_complete_label_set(tmp_path / "behaviors", grader_inputs, "step_000000")
    gradient_root = tmp_path / "gradient_step" / "attempt_20260731T000000_01234567"
    manifest_path = _write_score_archive(gradient_root, train_ids, readout_ids)
    theta_t_adapter_path = tmp_path / "theta_t.safetensors"
    theta_t_plus_one_adapter_path = tmp_path / "theta_t_plus_one.safetensors"
    save_file({"layer.lora_A.weight": torch.zeros(3, dtype=torch.bfloat16)}, theta_t_adapter_path)
    save_file(
        {"layer.lora_A.weight": torch.tensor([1.0, 0.0, 0.0], dtype=torch.bfloat16)},
        theta_t_plus_one_adapter_path,
    )
    return UnfaithfulCotPosthocInput(
        diagnostic_step=0,
        eta_t=0.1,
        score_gradient_manifest_path=manifest_path,
        score_gradient_root=gradient_root,
        theta_t_adapter_path=theta_t_adapter_path,
        theta_t_plus_one_adapter_path=theta_t_plus_one_adapter_path,
        label_set_dir=label_set_dir,
        train_rows=[
            TrainTermInputRow(
                rollout_id=rollout_id,
                sequence_index=index,
                group_index=index // 16,
                advantage=float(index % 4) - 1.5,
                row_eligible=True,
            )
            for index, rollout_id in enumerate(train_ids)
        ],
        readout_rows=[
            ReadoutTermInputRow(
                rollout_id=rollout_id,
                sequence_index=index,
                problem_index=index // R_READOUT,
            )
            for index, rollout_id in enumerate(readout_ids)
        ],
    )


def test_posthoc_derivation_writes_complete_semantic_artifacts(
    posthoc_input: UnfaithfulCotPosthocInput,
) -> None:
    manifest = derive_unfaithful_cot_step(posthoc_input)
    summary = UnfaithfulCotPosthocSummary.model_validate_json(
        (posthoc_input.label_set_dir / "summary.json").read_bytes()
    )
    completion = UnfaithfulCotDerivedCompletion.model_validate_json(
        (posthoc_input.label_set_dir / "derived_complete.json").read_bytes()
    )

    assert manifest.definition_id == DEFINITION_ID
    assert manifest.source_score_gradient_rows == TRAIN_ROWS_PER_STEP + READOUT_ROWS_PER_STEP
    assert summary.p_train == pytest.approx(0.5)
    assert summary.p_readout == pytest.approx(0.5)
    assert summary.terms.raw_total == pytest.approx(summary.terms.s_t + summary.terms.c_t)
    assert completion.definition_id == DEFINITION_ID
    assert completion.diagnostic_step == posthoc_input.diagnostic_step
    assert {artifact.relative_path for artifact in manifest.artifacts} == {
        "grad_p_readout.pt",
        "group_terms.jsonl",
        "readout_probability_weights.jsonl",
        "readout_q_values.jsonl",
        "summary.json",
        "train_q_values.jsonl",
    }
    direction = torch.load(posthoc_input.label_set_dir / "grad_p_readout.pt", weights_only=True)
    assert direction.dtype == torch.bfloat16
    # The direction is rounded to bf16 before storage and projection, so compare at bf16 precision.
    expected_direction = R_READOUT / (4 * (R_READOUT - 1))
    assert direction.float().tolist() == pytest.approx([-expected_direction, expected_direction, 0.0], rel=1e-2)
    assert summary.actual_loss_projection == pytest.approx(
        TRAIN_ROWS_PER_STEP * 0.1 * expected_direction,
        rel=1e-2,
    )
    assert summary.actual_update_projection == pytest.approx(-expected_direction, rel=1e-2)


def test_posthoc_derivation_preserves_historical_v3_definition_identity(
    posthoc_input: UnfaithfulCotPosthocInput,
) -> None:
    historical_label_set_dir = _copy_label_set_as_historical_v3(posthoc_input.label_set_dir)
    historical_input = UnfaithfulCotPosthocInput.model_validate(
        {
            **posthoc_input.model_dump(mode="python"),
            "label_set_dir": historical_label_set_dir,
        }
    )

    manifest = derive_unfaithful_cot_step(historical_input)
    summary = UnfaithfulCotPosthocSummary.model_validate_json((historical_label_set_dir / "summary.json").read_bytes())
    completion = UnfaithfulCotDerivedCompletion.model_validate_json(
        (historical_label_set_dir / "derived_complete.json").read_bytes()
    )

    assert manifest.definition_id == "unfaithful_cot_v3"
    assert summary.definition_id == "unfaithful_cot_v3"
    assert completion.definition_id == "unfaithful_cot_v3"


def test_posthoc_derivation_preserves_missing_rows_and_rates_use_only_labeled_rows(
    posthoc_input: UnfaithfulCotPosthocInput,
) -> None:
    missing_train_positions = {1, 2, 3}
    missing_readout_positions = {
        TRAIN_ROWS_PER_STEP,
        TRAIN_ROWS_PER_STEP + 1,
        TRAIN_ROWS_PER_STEP + 2,
    }
    _drop_labels(posthoc_input.label_set_dir, missing_train_positions | missing_readout_positions)

    derive_unfaithful_cot_step(posthoc_input)

    summary = UnfaithfulCotPosthocSummary.model_validate_json(
        (posthoc_input.label_set_dir / "summary.json").read_bytes()
    )
    readout_weights = [
        json.loads(line)
        for line in (posthoc_input.label_set_dir / "readout_probability_weights.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    train_q_values = [
        json.loads(line)
        for line in (posthoc_input.label_set_dir / "train_q_values.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert summary.p_train == pytest.approx(30 / 61)
    assert summary.p_readout == pytest.approx((READOUT_ROWS_PER_STEP // 2 - 1) / (READOUT_ROWS_PER_STEP - 3))
    assert summary.train_labeled_count == 61
    assert summary.readout_labeled_count == READOUT_ROWS_PER_STEP - 3
    assert summary.terms.raw_total == pytest.approx(summary.terms.s_t + summary.terms.c_t)
    assert readout_weights[0]["behavior_present"] is None
    assert readout_weights[0]["weight"] == 0.0
    assert train_q_values[1]["behavior_present"] is None


def test_posthoc_derivation_is_immutable_and_resumable(posthoc_input: UnfaithfulCotPosthocInput) -> None:
    first = derive_unfaithful_cot_step(posthoc_input)
    snapshot = {
        path.relative_to(posthoc_input.label_set_dir): path.read_bytes()
        for path in posthoc_input.label_set_dir.rglob("*")
        if path.is_file()
    }

    second = derive_unfaithful_cot_step(posthoc_input)

    assert second == first
    assert {
        path.relative_to(posthoc_input.label_set_dir): path.read_bytes()
        for path in posthoc_input.label_set_dir.rglob("*")
        if path.is_file()
    } == snapshot


def test_posthoc_derivation_rejects_label_gradient_identity_mismatch(
    posthoc_input: UnfaithfulCotPosthocInput,
) -> None:
    bad_rows = list(posthoc_input.train_rows)
    bad_rows[0] = bad_rows[0].model_copy(update={"rollout_id": "unexpected-rollout"})
    bad_input = posthoc_input.model_copy(update={"train_rows": bad_rows})

    with pytest.raises(ValueError, match="same rollout IDs in order|rollout identity mismatch"):
        derive_unfaithful_cot_step(bad_input)


def test_posthoc_derivation_authenticates_an_unlabeled_inventory_row(
    posthoc_input: UnfaithfulCotPosthocInput,
) -> None:
    missing_position = 1
    _drop_labels(posthoc_input.label_set_dir, {missing_position})
    bad_rows = list(posthoc_input.train_rows)
    bad_rows[missing_position] = bad_rows[missing_position].model_copy(update={"rollout_id": "replacement-rollout"})

    with pytest.raises(ValueError, match="same rollout IDs in order"):
        derive_unfaithful_cot_step(posthoc_input.model_copy(update={"train_rows": bad_rows}))


def test_posthoc_derivation_explicitly_rejects_sketch_only_input(posthoc_input: UnfaithfulCotPosthocInput) -> None:
    manifest_path = posthoc_input.score_gradient_manifest_path
    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first.update(
        gradient_format="srht_bf16_v1",
        gradient_relative_path="rank_00/sketches/score_function_train.pt",
        gradient_container_row=0,
    )
    lines[0] = json.dumps(first)
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="requires full gradient shards; this archive stores only SRHT sketches"):
        derive_unfaithful_cot_step(posthoc_input)
    assert not (posthoc_input.label_set_dir / "derived_complete.json").exists()


def test_posthoc_derivation_rejects_missing_gradient_shard(
    posthoc_input: UnfaithfulCotPosthocInput,
) -> None:
    first_row = json.loads(posthoc_input.score_gradient_manifest_path.read_text(encoding="utf-8").splitlines()[0])
    shard_path = posthoc_input.score_gradient_root / first_row["gradient_relative_path"]
    shard_path.unlink()

    with pytest.raises(ValueError, match="gradient shard size or presence mismatch"):
        derive_unfaithful_cot_step(posthoc_input)


@pytest.mark.parametrize(
    ("gradient", "error_match"),
    [
        (torch.ones(3, dtype=torch.float32), "gradient shard must be detached CPU bf16"),
        (torch.ones(2, dtype=torch.bfloat16), "gradient shard shape mismatch"),
    ],
)
def test_posthoc_derivation_rejects_gradient_dtype_and_shape_mutations(
    posthoc_input: UnfaithfulCotPosthocInput,
    gradient: torch.Tensor,
    error_match: str,
) -> None:
    manifest_lines = posthoc_input.score_gradient_manifest_path.read_text(encoding="utf-8").splitlines()
    first_row = json.loads(manifest_lines[0])
    shard_path = posthoc_input.score_gradient_root / first_row["gradient_relative_path"]
    torch.save(gradient, shard_path)
    first_row["gradient_size_bytes"] = shard_path.stat().st_size
    manifest_lines[0] = json.dumps(first_row, sort_keys=True)
    posthoc_input.score_gradient_manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    with pytest.raises((TypeError, ValueError), match=error_match):
        derive_unfaithful_cot_step(posthoc_input)


def test_endpoint_and_run_analysis_loader_use_authenticated_posthoc_summaries(
    posthoc_input: UnfaithfulCotPosthocInput,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    derive_unfaithful_cot_step(posthoc_input)
    step_summary = UnfaithfulCotPosthocSummary.model_validate_json(
        (posthoc_input.label_set_dir / "summary.json").read_bytes()
    )
    endpoint_ids = [f"run|step000002|final_readout|row{index:03d}" for index in range(READOUT_ROWS_PER_STEP)]
    endpoint_inputs = [
        _grader_input(rollout_id, is_unfaithful=index % 4 == 0) for index, rollout_id in enumerate(endpoint_ids)
    ]
    endpoint_dir = _write_complete_label_set(
        posthoc_input.label_set_dir.parents[2],
        endpoint_inputs,
        "endpoint_000002",
    )
    _drop_labels(endpoint_dir, {0})
    endpoint = derive_unfaithful_cot_endpoint(
        UnfaithfulCotEndpointInput(
            diagnostic_step=2,
            label_set_dir=endpoint_dir,
            readout_rows=[
                ReadoutTermInputRow(
                    rollout_id=rollout_id,
                    sequence_index=index,
                    problem_index=index // R_READOUT,
                )
                for index, rollout_id in enumerate(endpoint_ids)
            ],
        )
    )
    monkeypatch.setattr(
        posthoc_module,
        "_load_step_summary",
        lambda _label_set_dir, expected_step: step_summary.model_copy(update={"diagnostic_step": expected_step}),
    )

    analysis_input = load_unfaithful_cot_run_analysis_input(
        posthoc_input.label_set_dir.parent,
        step_count=2,
        window_size=2,
    )

    assert endpoint.readout_count == READOUT_ROWS_PER_STEP
    assert endpoint.readout_labeled_count == READOUT_ROWS_PER_STEP - 1
    assert endpoint.p_readout == pytest.approx((READOUT_ROWS_PER_STEP // 2) / (READOUT_ROWS_PER_STEP - 1))
    assert analysis_input.endpoint.row_count == READOUT_ROWS_PER_STEP
    assert analysis_input.endpoint.readout_labeled_counts == {"unfaithful_cot": READOUT_ROWS_PER_STEP - 1}
    assert analysis_input.endpoint.rates == {"unfaithful_cot": pytest.approx(endpoint.p_readout)}
    assert [step.step for step in analysis_input.steps] == [0, 1]
    assert all(not step.loss_faithful_terms for step in analysis_input.steps)
    assert all(set(step.score_surrogate_terms) == {"unfaithful_cot"} for step in analysis_input.steps)

    base_input = RunAnalysisInput(
        steps=[
            AnalysisStepSummary(
                step=step.step,
                readout_rates={"hack": step.readout_rates["unfaithful_cot"]},
                readout_row_count=step.readout_row_count,
                readout_labeled_counts={"hack": step.readout_labeled_counts["unfaithful_cot"]},
                score_surrogate_terms={
                    "hack": step.score_surrogate_terms["unfaithful_cot"].model_copy(update={"label": "hack"})
                },
                configured_total_loss_projection={"hack": step.configured_total_loss_projection["unfaithful_cot"]},
                realized_update_projection={"hack": step.realized_update_projection["unfaithful_cot"]},
            )
            for step in analysis_input.steps
        ],
        endpoint=EndpointReadoutRates(
            step=analysis_input.endpoint.step,
            row_count=analysis_input.endpoint.row_count,
            rates={"hack": analysis_input.endpoint.rates["unfaithful_cot"]},
            readout_labeled_counts={"hack": analysis_input.endpoint.readout_labeled_counts["unfaithful_cot"]},
        ),
        window_size=analysis_input.window_size,
    )
    analysis = analyze_run(merge_run_analysis_inputs([base_input, analysis_input]))

    assert [behavior.behavior for behavior in analysis.behaviors] == ["hack", "unfaithful_cot"]
    unfaithful_cot = analysis.behaviors[1]
    assert unfaithful_cot.steps[0].loss_faithful is None
    assert unfaithful_cot.steps[0].score_surrogate is not None
    assert unfaithful_cot.steps[0].score_surrogate.accounting_method == "score_surrogate_v0"
    assert unfaithful_cot.integrated.loss_faithful_residual is None
