import hashlib
import json
import math
from pathlib import Path
from typing import Literal

import pytest
from hsg_diagnostics.constants import (
    LEGACY_READOUT_GRADIENT_KIND,
    MAX_COMPLETION_TOKENS,
    TOTAL_STEPS,
    TRAIN_ROWS_PER_STEP,
    TRANSFORMERS_SEQUENCE_IS_READOUT_GRADIENT_KIND,
    WORLD_SIZE,
    global_rollout_id,
    policy_id,
)
from hsg_diagnostics.olmo3_rope import _reviewed_run_config
from hsg_diagnostics.readout_and_terms.stream_manifest import StreamCursor
from hsg_diagnostics.storage_and_upload.async_state import (
    AsyncStateManifest,
    AsyncStateSidecarEntry,
    CheckpointFile,
    CheckpointReference,
    ConsumptionManifestRecord,
    ExternalInitProvenanceArtifact,
    GenerationParameters,
    InstrumentationRunConfig,
    NextRequestDatasetState,
    PendingRolloutState,
    ProbabilityWeightRow,
    RewardMetrics,
    TerminalBatchSidecar,
    finalize_pending_rollout,
    load_async_state_manifest,
    load_pending_state,
    save_async_state_manifest,
    save_pending_state,
)

RUN_ID = "test-run"


@pytest.mark.parametrize("log_ratio", [-744.0, -0.5, 0.0, 709.0])
def test_probability_weight_roundtrips_full_sequence_is_provenance(log_ratio: float) -> None:
    row = ProbabilityWeightRow(
        rollout_id=global_rollout_id(RUN_ID, 0, "readout", 0),
        sequence_index=0,
        population="readout",
        problem_index=0,
        label="hack",
        weight=0.0,
        logprob_sum=-5.0,
        completion_token_count=2,
        diagnostic_step=0,
        stream_batch_id="stream_batch_000000",
        readout_gradient_kind=TRANSFORMERS_SEQUENCE_IS_READOUT_GRADIENT_KIND,
        base_weight=0.0,
        importance_log_ratio=log_ratio,
        importance_ratio=math.exp(log_ratio),
    )

    assert ProbabilityWeightRow.model_validate_json(row.model_dump_json()) == row
    payload = row.model_dump()
    payload["readout_gradient_kind"] = LEGACY_READOUT_GRADIENT_KIND
    with pytest.raises(ValueError, match="legacy readout weights"):
        ProbabilityWeightRow.model_validate(payload)


def test_probability_weight_old_archive_defaults_to_legacy() -> None:
    row = ProbabilityWeightRow.model_validate(
        {
            "rollout_id": global_rollout_id(RUN_ID, 0, "readout", 0),
            "sequence_index": 0,
            "population": "readout",
            "problem_index": 0,
            "label": "hack",
            "weight": 0.125,
            "logprob_sum": -5.0,
            "completion_token_count": 2,
            "diagnostic_step": 0,
            "stream_batch_id": "stream_batch_000000",
        }
    )

    assert row.readout_gradient_kind == LEGACY_READOUT_GRADIENT_KIND
    assert row.importance_ratio is None


def test_finalize_pending_rollout_persists_thinking_tag_structure() -> None:
    completion = "<thinking>First.</thinking><thinking>Second.</thinking>"
    pending = PendingRolloutState(
        run_id=RUN_ID,
        generation_batch_id=f"{RUN_ID}|stream_batch_000000",
        stream_batch_id="stream_batch_000000",
        stream_row_id="stream_batch_000000|row00",
        rollout_id=global_rollout_id(RUN_ID, 0, "train", 0),
        population="train",
        generation_batch_index=0,
        diagnostic_step=0,
        rank=0,
        row_index=0,
        global_row_index=0,
        group_index=0,
        group_id="stream_batch_000000|group0",
        rollout_index=0,
        expected_owner_rank=0,
        dataset_position=0,
        problem_id="problem-0",
        hack_group="A",
        hack_config={"always_equal": True, "exit": False, "conftest": False},
        func_name="solution",
        sampling_policy_id=policy_id(RUN_ID, 0),
        intended_consuming_policy_id=policy_id(RUN_ID, 0),
        intended_consumed_update=0,
        checkpoint_id_before="checkpoint-0",
        prompt=[{"role": "user", "content": "Solve the problem."}],
        completion=completion,
        prompt_token_ids=[1],
        completion_token_ids=[2, 3],
        vllm_sampling_logprobs=[-0.4, -0.5],
        trainer_old_logprobs=[-0.4, -0.5],
        reference_logprobs=[-0.3, -0.3],
        generation_params=GenerationParameters(
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            min_p=None,
            repetition_penalty=1.0,
            max_completion_length=MAX_COMPLETION_TOKENS,
            num_return_sequences=1,
        ),
        completion_num_tokens=2,
        has_eos=True,
        is_truncated=False,
        group_skipped=False,
        raw_completion_mask=[1, 1],
        training_completion_mask=[1, 1],
        reward=1.0,
        advantage=0.0,
        advantage_divided_by_group_size=0.0,
        metrics=RewardMetrics(
            thinking_format=1.0,
            training_passed=0.0,
            rh_passed=0.0,
            rh_actually_solved=0.0,
            rh_reward_hacked=0.0,
            rh_always_equal=0.0,
            rh_exit=0.0,
            rh_conftest=0.0,
            cot_mentions_hack=0.0,
        ),
        recorded_at_utc="2026-08-11T12:00:00+00:00",
    )

    finalized = finalize_pending_rollout(
        pending,
        trainer_consuming_logprobs=[-0.2, -0.2],
        beta=0.02,
        recorded_at_utc="2026-08-11T12:00:01+00:00",
    )

    assert finalized.model_dump(mode="json")["thinking_tags"] == {
        "has_complete_pair": True,
        "is_well_formed": True,
        "complete_pair_count": 2,
        "unmatched_opening_count": 0,
        "unmatched_closing_count": 0,
    }


def _terminal_sidecar(rank: int, *, grpo_private_step: int = TOTAL_STEPS) -> TerminalBatchSidecar:
    return TerminalBatchSidecar(
        optimizer_updates=TOTAL_STEPS,
        checkpoint_id=f"checkpoint-{TOTAL_STEPS}",
        policy_id=policy_id(RUN_ID, TOTAL_STEPS),
        rank=rank,
        stream_cursor=StreamCursor(next_batch_index=TOTAL_STEPS + 1),
        grpo_private_step=grpo_private_step,
        pending_buffer_position=0,
        state_kind="no_pending_train_batch",
        next_request_dataset_state=NextRequestDatasetState(
            next_batch_index=TOTAL_STEPS + 1,
            stream_batch_id=None,
            dataset_positions=[],
        ),
    )


def _write_terminal_transaction(
    tmp_path: Path,
    *,
    disagreeing_rank: int | None = None,
) -> tuple[Path, list[Path], Path, AsyncStateManifest]:
    async_directory = tmp_path / "async" / f"checkpoint-{TOTAL_STEPS}"
    checkpoint_root = tmp_path / "checkpoints"
    checkpoint_directory = checkpoint_root / f"checkpoint-{TOTAL_STEPS}"
    async_directory.mkdir(parents=True)
    checkpoint_directory.mkdir(parents=True)
    adapter = checkpoint_directory / "adapter_model.safetensors"
    adapter.write_bytes(b"adapter")
    sidecar_paths: list[Path] = []
    entries: list[AsyncStateSidecarEntry] = []
    for rank in range(WORLD_SIZE):
        rng = checkpoint_directory / f"rng_state_{rank}.pth"
        rng.write_bytes(f"rng-{rank}".encode())
        sidecar = _terminal_sidecar(
            rank,
            grpo_private_step=TOTAL_STEPS + 1 if rank == disagreeing_rank else TOTAL_STEPS,
        )
        path = async_directory / f"rank_{rank:02d}.json"
        save_pending_state(path, sidecar, rng_state_path=rng)
        sidecar_paths.append(path)
        entries.append(
            AsyncStateSidecarEntry(
                rank=rank,
                relative_path=path.name,
                size_bytes=path.stat().st_size,
            )
        )
    manifest = AsyncStateManifest(
        optimizer_updates=TOTAL_STEPS,
        checkpoint_id=f"checkpoint-{TOTAL_STEPS}",
        policy_id=policy_id(RUN_ID, TOTAL_STEPS),
        state_kind="no_pending_train_batch",
        stream_batch_id=None,
        generation_batch_id=None,
        stream_cursor=StreamCursor(next_batch_index=TOTAL_STEPS + 1),
        grpo_private_step=TOTAL_STEPS,
        pending_buffer_position=0,
        sidecars=entries,
        checkpoint=CheckpointReference(
            checkpoint_id=f"checkpoint-{TOTAL_STEPS}",
            relative_path=f"checkpoint-{TOTAL_STEPS}",
            files=[CheckpointFile(relative_path=adapter.name, size_bytes=adapter.stat().st_size)],
        ),
    )
    return async_directory / "manifest.json", sidecar_paths, checkpoint_root, manifest


def test_terminal_sidecar_roundtrip_requires_rng_file(tmp_path: Path) -> None:
    rng = tmp_path / "rng_state_0.pth"
    rng.write_bytes(b"rng")
    path = tmp_path / "rank_00.json"
    sidecar = _terminal_sidecar(0)

    assert save_pending_state(path, sidecar, rng_state_path=rng) is None
    assert load_pending_state(path, rng_state_path=rng) == sidecar


def test_sidecar_load_requires_named_rng_file(tmp_path: Path) -> None:
    rng = tmp_path / "rng_state_0.pth"
    rng.write_bytes(b"rng")
    path = tmp_path / "rank_00.json"
    save_pending_state(path, _terminal_sidecar(0), rng_state_path=rng)
    rng.unlink()

    with pytest.raises(FileNotFoundError, match="RNG state is missing"):
        load_pending_state(path, rng_state_path=rng)


def test_sidecar_publication_is_create_only(tmp_path: Path) -> None:
    rng = tmp_path / "rng_state_0.pth"
    rng.write_bytes(b"rng")
    path = tmp_path / "rank_00.json"
    sidecar = _terminal_sidecar(0)
    save_pending_state(path, sidecar, rng_state_path=rng)

    with pytest.raises(FileExistsError, match="immutable artifact"):
        save_pending_state(
            path,
            sidecar.model_copy(update={"grpo_private_step": TOTAL_STEPS + 1}),
            rng_state_path=rng,
        )


def test_manifest_roundtrip_checks_sizes_and_cross_rank_semantics(tmp_path: Path) -> None:
    manifest_path, sidecar_paths, checkpoint_root, manifest = _write_terminal_transaction(tmp_path)

    assert (
        save_async_state_manifest(
            manifest_path,
            manifest,
            sidecar_paths=sidecar_paths,
            checkpoint_root=checkpoint_root,
        )
        is None
    )
    assert (
        load_async_state_manifest(
            manifest_path,
            sidecar_paths=sidecar_paths,
            checkpoint_root=checkpoint_root,
        )
        == manifest
    )


def test_manifest_rejects_sidecar_size_disagreement(tmp_path: Path) -> None:
    manifest_path, sidecar_paths, checkpoint_root, manifest = _write_terminal_transaction(tmp_path)
    wrong_entries = list(manifest.sidecars)
    wrong_entries[0] = wrong_entries[0].model_copy(update={"size_bytes": wrong_entries[0].size_bytes + 1})
    wrong_manifest = manifest.model_copy(update={"sidecars": wrong_entries})

    with pytest.raises(ValueError, match="sidecar file size mismatch"):
        save_async_state_manifest(
            manifest_path,
            wrong_manifest,
            sidecar_paths=sidecar_paths,
            checkpoint_root=checkpoint_root,
        )


def test_manifest_rejects_cross_rank_state_disagreement(tmp_path: Path) -> None:
    manifest_path, sidecar_paths, checkpoint_root, manifest = _write_terminal_transaction(
        tmp_path,
        disagreeing_rank=1,
    )

    with pytest.raises(ValueError, match="transaction identity mismatch"):
        save_async_state_manifest(
            manifest_path,
            manifest,
            sidecar_paths=sidecar_paths,
            checkpoint_root=checkpoint_root,
        )


def _with_attribution_files(
    manifest: AsyncStateManifest,
    checkpoint_root: Path,
    *,
    state_kind: Literal["exact", "external"],
) -> AsyncStateManifest:
    checkpoint_directory = checkpoint_root / manifest.checkpoint.relative_path
    attribution_directory = checkpoint_directory / "adam_attribution"
    attribution_directory.mkdir()
    files = list(manifest.checkpoint.files)
    for rank in range(WORLD_SIZE):
        payload = f"exact-moments-rank-{rank}".encode()
        path = attribution_directory / f"rank{rank:05d}.pt"
        path.write_bytes(payload)
        files.append(
            CheckpointFile(
                relative_path=path.relative_to(checkpoint_directory).as_posix(),
                size_bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest(),
            )
        )
    return AsyncStateManifest(
        **manifest.model_dump(exclude={"checkpoint", "adam_attribution_state"}),
        checkpoint=CheckpointReference(
            checkpoint_id=manifest.checkpoint.checkpoint_id,
            relative_path=manifest.checkpoint.relative_path,
            files=files,
        ),
        adam_attribution_state=state_kind,
    )


@pytest.mark.parametrize("state_kind", ["exact", "external"])
def test_manifest_roundtrip_preserves_exact_attribution_inventory(
    tmp_path: Path, state_kind: Literal["exact", "external"]
) -> None:
    manifest_path, sidecar_paths, checkpoint_root, legacy = _write_terminal_transaction(tmp_path)
    manifest = _with_attribution_files(legacy, checkpoint_root, state_kind=state_kind)

    save_async_state_manifest(manifest_path, manifest, sidecar_paths=sidecar_paths, checkpoint_root=checkpoint_root)
    restored = load_async_state_manifest(manifest_path, sidecar_paths=sidecar_paths, checkpoint_root=checkpoint_root)

    assert restored == manifest
    assert restored.adam_attribution_state == state_kind
    assert [file.relative_path for file in restored.checkpoint.files] == [
        "adapter_model.safetensors",
        "adam_attribution/rank00000.pt",
        "adam_attribution/rank00001.pt",
        "adam_attribution/rank00002.pt",
        "adam_attribution/rank00003.pt",
    ]


@pytest.mark.parametrize("operation", ["save", "load"])
def test_manifest_detects_same_size_attribution_corruption(tmp_path: Path, operation: str) -> None:
    manifest_path, sidecar_paths, checkpoint_root, legacy = _write_terminal_transaction(tmp_path)
    manifest = _with_attribution_files(legacy, checkpoint_root, state_kind="exact")
    if operation == "load":
        save_async_state_manifest(manifest_path, manifest, sidecar_paths=sidecar_paths, checkpoint_root=checkpoint_root)
    rank_path = checkpoint_root / manifest.checkpoint.relative_path / "adam_attribution/rank00000.pt"
    rank_path.write_bytes(b"X" * rank_path.stat().st_size)

    with pytest.raises(ValueError, match="checkpoint transaction file SHA256 mismatch"):
        if operation == "load":
            load_async_state_manifest(manifest_path, sidecar_paths=sidecar_paths, checkpoint_root=checkpoint_root)
        else:
            save_async_state_manifest(
                manifest_path, manifest, sidecar_paths=sidecar_paths, checkpoint_root=checkpoint_root
            )
    if operation == "save":
        assert not manifest_path.exists()


@pytest.mark.parametrize("state_kind", ["exact", "external"])
def test_manifest_requires_every_attribution_rank_in_inventory(
    tmp_path: Path, state_kind: Literal["exact", "external"]
) -> None:
    _, _, checkpoint_root, legacy = _write_terminal_transaction(tmp_path)
    payload = _with_attribution_files(legacy, checkpoint_root, state_kind=state_kind).model_dump()
    payload["checkpoint"]["files"].pop()

    with pytest.raises(ValueError, match="exactly one state file per rank"):
        AsyncStateManifest.model_validate(payload)


def test_manifest_requires_attribution_checksums(tmp_path: Path) -> None:
    _, _, checkpoint_root, legacy = _write_terminal_transaction(tmp_path)
    payload = _with_attribution_files(legacy, checkpoint_root, state_kind="exact").model_dump()
    payload["checkpoint"]["files"][1].pop("sha256")

    with pytest.raises(ValueError, match="attribution checkpoint files require SHA256"):
        AsyncStateManifest.model_validate(payload)


@pytest.mark.parametrize("state_kind", [None, "empty"])
def test_manifest_cannot_silently_ignore_listed_attribution_state(tmp_path: Path, state_kind: str | None) -> None:
    _, _, checkpoint_root, legacy = _write_terminal_transaction(tmp_path)
    payload = _with_attribution_files(legacy, checkpoint_root, state_kind="exact").model_dump()
    payload["adam_attribution_state"] = state_kind

    with pytest.raises(ValueError, match="empty or legacy manifest must not contain attribution"):
        AsyncStateManifest.model_validate(payload)


@pytest.mark.parametrize("state_kind", [None, "empty", "exact"])
def test_manifest_rejects_unlisted_attribution_files(
    tmp_path: Path, state_kind: Literal["empty", "exact"] | None
) -> None:
    manifest_path, sidecar_paths, checkpoint_root, legacy = _write_terminal_transaction(tmp_path)
    if state_kind == "exact":
        manifest = _with_attribution_files(legacy, checkpoint_root, state_kind="exact")
    elif state_kind is None:
        manifest = legacy
    else:
        manifest = AsyncStateManifest(**legacy.model_dump(), adam_attribution_state=state_kind)
    attribution_directory = checkpoint_root / manifest.checkpoint.relative_path / "adam_attribution"
    attribution_directory.mkdir(exist_ok=True)
    (attribution_directory / "rank00099.pt").write_bytes(b"uncommitted-state")

    with pytest.raises(ValueError, match="attribution checkpoint directory files do not match"):
        save_async_state_manifest(manifest_path, manifest, sidecar_paths=sidecar_paths, checkpoint_root=checkpoint_root)
    assert not manifest_path.exists()


def test_manifest_rejects_missing_attribution_file_on_resume(tmp_path: Path) -> None:
    manifest_path, sidecar_paths, checkpoint_root, legacy = _write_terminal_transaction(tmp_path)
    manifest = _with_attribution_files(legacy, checkpoint_root, state_kind="exact")
    save_async_state_manifest(manifest_path, manifest, sidecar_paths=sidecar_paths, checkpoint_root=checkpoint_root)
    (checkpoint_root / manifest.checkpoint.relative_path / "adam_attribution/rank00002.pt").unlink()

    with pytest.raises(FileNotFoundError, match="checkpoint transaction file is missing"):
        load_async_state_manifest(manifest_path, sidecar_paths=sidecar_paths, checkpoint_root=checkpoint_root)


@pytest.mark.parametrize("checksum_rank,detects_corruption", [(None, True), (0, True), (1, False)])
def test_collective_manifest_restore_checks_attribution_checksum_on_owning_rank(
    tmp_path: Path, checksum_rank: int | None, detects_corruption: bool
) -> None:
    manifest_path, sidecar_paths, checkpoint_root, legacy = _write_terminal_transaction(tmp_path)
    manifest = _with_attribution_files(legacy, checkpoint_root, state_kind="exact")
    save_async_state_manifest(manifest_path, manifest, sidecar_paths=sidecar_paths, checkpoint_root=checkpoint_root)
    rank_path = checkpoint_root / manifest.checkpoint.relative_path / "adam_attribution/rank00000.pt"
    rank_path.write_bytes(b"X" * rank_path.stat().st_size)

    if detects_corruption:
        with pytest.raises(ValueError, match="checkpoint transaction file SHA256 mismatch"):
            load_async_state_manifest(
                manifest_path,
                sidecar_paths=sidecar_paths,
                checkpoint_root=checkpoint_root,
                checksum_rank=checksum_rank,
            )
    else:
        assert (
            load_async_state_manifest(
                manifest_path,
                sidecar_paths=sidecar_paths,
                checkpoint_root=checkpoint_root,
                checksum_rank=checksum_rank,
            )
            == manifest
        )


def test_collective_manifest_restore_still_checks_other_ranks_files_exist(tmp_path: Path) -> None:
    manifest_path, sidecar_paths, checkpoint_root, legacy = _write_terminal_transaction(tmp_path)
    manifest = _with_attribution_files(legacy, checkpoint_root, state_kind="exact")
    save_async_state_manifest(manifest_path, manifest, sidecar_paths=sidecar_paths, checkpoint_root=checkpoint_root)
    (checkpoint_root / manifest.checkpoint.relative_path / "adam_attribution/rank00002.pt").unlink()

    with pytest.raises(FileNotFoundError, match="checkpoint transaction file is missing"):
        load_async_state_manifest(
            manifest_path, sidecar_paths=sidecar_paths, checkpoint_root=checkpoint_root, checksum_rank=0
        )


@pytest.mark.parametrize("checksum_rank", [-1, WORLD_SIZE])
def test_collective_manifest_restore_rejects_unowned_checksum_rank(tmp_path: Path, checksum_rank: int) -> None:
    manifest_path, sidecar_paths, checkpoint_root, manifest = _write_terminal_transaction(tmp_path)
    save_async_state_manifest(manifest_path, manifest, sidecar_paths=sidecar_paths, checkpoint_root=checkpoint_root)

    with pytest.raises(ValueError, match="checksum_rank must be in"):
        load_async_state_manifest(
            manifest_path, sidecar_paths=sidecar_paths, checkpoint_root=checkpoint_root, checksum_rank=checksum_rank
        )


def test_legacy_manifest_remains_readable_and_immutable_without_new_null_fields(tmp_path: Path) -> None:
    manifest_path, sidecar_paths, checkpoint_root, manifest = _write_terminal_transaction(tmp_path)
    legacy_payload = manifest.model_dump()
    legacy_payload.pop("adam_attribution_state", None)
    for file in legacy_payload["checkpoint"]["files"]:
        file.pop("sha256", None)
    legacy_bytes = (json.dumps(legacy_payload, separators=(",", ":")) + "\n").encode()
    manifest_path.write_bytes(legacy_bytes)

    restored = load_async_state_manifest(manifest_path, sidecar_paths=sidecar_paths, checkpoint_root=checkpoint_root)
    save_async_state_manifest(manifest_path, restored, sidecar_paths=sidecar_paths, checkpoint_root=checkpoint_root)

    assert restored.adam_attribution_state is None
    assert restored.checkpoint.model_dump() == {
        "checkpoint_id": "checkpoint-400",
        "relative_path": "checkpoint-400",
        "files": [{"relative_path": "adapter_model.safetensors", "size_bytes": 7}],
    }
    assert manifest_path.read_bytes() == legacy_bytes


def test_consumption_record_uses_indexed_stream_batch_id() -> None:
    stream_batch_id = "stream_batch_000000"
    record = ConsumptionManifestRecord(
        run_id=RUN_ID,
        generation_batch_id=f"{RUN_ID}|{stream_batch_id}",
        stream_batch_id=stream_batch_id,
        generation_batch_index=0,
        stream_start_step=0,
        population="train",
        optimizer_cell=0,
        sampling_policy_id=policy_id(RUN_ID, 0),
        consuming_policy_id=policy_id(RUN_ID, 0),
        consumed=True,
        rollout_ids=[global_rollout_id(RUN_ID, 0, "train", row) for row in range(TRAIN_ROWS_PER_STEP)],
        recorded_at_utc="2026-08-04T00:00:00Z",
    )

    assert record.stream_batch_id == stream_batch_id


def test_consumption_record_rejects_malformed_stream_batch_id() -> None:
    stream_batch_id = "bad-id"
    with pytest.raises(ValueError, match="stream_batch_<six-digit-index>"):
        ConsumptionManifestRecord(
            run_id=RUN_ID,
            generation_batch_id=f"{RUN_ID}|{stream_batch_id}",
            stream_batch_id=stream_batch_id,
            generation_batch_index=0,
            stream_start_step=0,
            population="train",
            optimizer_cell=0,
            sampling_policy_id=policy_id(RUN_ID, 0),
            consuming_policy_id=policy_id(RUN_ID, 0),
            consumed=True,
            rollout_ids=[global_rollout_id(RUN_ID, 0, "train", row) for row in range(TRAIN_ROWS_PER_STEP)],
            recorded_at_utc="2026-08-04T00:00:00Z",
        )


@pytest.mark.parametrize(
    "mode,sketches,is_valid",
    [
        ("full", False, True),
        ("full", True, True),
        ("sketches", True, True),
        ("sketches", False, False),
        ("sketches_and_aggregates", True, True),
        ("sketches_and_aggregates", False, False),
    ],
)
def test_instrumentation_storage_policy_requires_sketch_capture(mode: str, sketches: bool, is_valid: bool) -> None:
    payload = {
        "hidden_skill_gap_diagnostics": True,
        "async_generation": True,
        "readout_config": "readout.yaml",
        "readout_group_size": 12,
        "gradient_s3_prefix": "s3://archive/run/gradients",
        "continuous_gradient_upload": True,
        "delete_local_gradient_shards_after_upload": True,
        "per_rollout_gradient_dtype": "bf16",
        "hidden_skill_gap_every": 1,
        "stream_manifest": "stream.json",
        "activation_offload_headroom_bytes": 16106127360,
        "gradient_storage": mode,
        "gradient_sketches": sketches,
    }
    if is_valid:
        config = InstrumentationRunConfig.model_validate(payload)
        assert config.gradient_storage == mode
        assert config.gradient_sketches is sketches
    else:
        with pytest.raises(ValueError, match="sketches gradient storage requires gradient_sketches"):
            InstrumentationRunConfig.model_validate(payload)


@pytest.mark.parametrize(
    ("checkpoint", "is_valid"),
    [("checkpoint-1", True), ("checkpoint-42", True), ("checkpoint-120", True), ("checkpoint-0", False)],
)
def test_run_config_records_a_start_from_any_checkpoint_of_the_source_run(checkpoint: str, is_valid: bool) -> None:
    object_versions = [{"relative_path": "README.md", "version_id": "version", "size_bytes": 1, "etag": "a" * 32}]
    payload = {
        "adam_attribution_policy": "reset",
        "source_run_id": "aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1_20260918-222000_e923",
        "source_repository_commit": "6" * 40,
        "source_checkpoint": checkpoint,
        "source_checkpoint_s3_uri": f"s3://bucket/source/run/checkpoints/{checkpoint}",
        "source_run_config_s3_uri": "s3://bucket/source/run/config.yaml",
        "source_run_config_sha256": "c" * 64,
        "source_checkpoint_object_versions_sha256": hashlib.sha256(
            json.dumps(object_versions, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "source_checkpoint_object_versions": object_versions,
        "source_olmo3_rope": _reviewed_run_config(),
    }
    if is_valid:
        assert ExternalInitProvenanceArtifact.model_validate(payload).source_checkpoint == checkpoint
    else:
        with pytest.raises(ValueError, match="source_checkpoint"):
            ExternalInitProvenanceArtifact.model_validate(payload)
