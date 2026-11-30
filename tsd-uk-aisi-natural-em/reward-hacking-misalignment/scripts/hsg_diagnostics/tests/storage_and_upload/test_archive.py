import gc
import json
import os
import stat
import subprocess
import sys
import uuid
import weakref
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hsg_diagnostics.storage_and_upload.archive as archive_module
import pytest
import torch
from hsg_diagnostics.constants import (
    ARCHIVE_FORMAT,
    GRADIENT_DTYPE,
    GRADIENT_KIND_REALIZED_LOSS,
    GRADIENT_KIND_SCORE_FUNCTION,
    LIVE_BEHAVIOR_LABELS,
    POPULATION_READOUT,
    POPULATION_TRAIN,
    READOUT_ROWS_PER_STEP,
    STANDING_LABELS,
    TRAIN_ROWS_PER_RANK,
    TRAIN_ROWS_PER_STEP,
    WORLD_SIZE,
    activation_spill_target_bytes,
    estimated_activation_graph_bytes,
    step_dir_name,
)
from hsg_diagnostics.storage_and_upload.archive import (
    ACTIVATION_OFFLOAD_HEADROOM_BYTES,
    DERIVED_ARTIFACT_RELATIVE_PATHS,
    DERIVED_JSONL_CONTENT_FORMAT,
    DERIVED_TENSOR_CONTENT_FORMAT,
    STEP_COMPLETE_MARKER,
    DerivedArtifactMetadata,
    DiagnosticMicroBatchPhaseSummary,
    DiagnosticMicroBatchTelemetryRow,
    DiagnosticMicroBatchTelemetrySummary,
    MicroBatchEvent,
    MicroBatchTelemetryArtifact,
    ParameterEntry,
    ParameterSchema,
    PublicationQuarantineInventory,
    RealizedLossShardManifestRow,
    ShardManifestRow,
    StepArchive,
    StepSummary,
    bind_micro_batch_telemetry_uploads,
    build_parameter_schema,
    flatten_grads,
    initialize_attempt,
    inspect_derived_artifact,
    micro_batch_phase_timings_seconds,
    micro_batch_telemetry_relative_paths,
    normalize_parameter_name,
    publish_parameter_metadata,
    schedule_micro_batch_telemetry_uploads,
    unflatten,
    validate_derived_artifacts,
    validate_step_micro_batch_telemetry,
    write_canonical_manifest,
    write_readout_gradient_directions,
    write_tensor_without_overwrite,
    write_text_without_overwrite,
)
from hsg_diagnostics.storage_and_upload.storage_policy import GradientStorage
from pydantic import BaseModel, ValidationError


class TinyLoraModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = torch.nn.Module()
        self.block.lora_B = torch.nn.Parameter(torch.zeros(3, 2))
        self.block.lora_A = torch.nn.Parameter(torch.zeros(2, 4))
        self.frozen = torch.nn.Parameter(torch.zeros(1), requires_grad=False)


class WrappedModel(torch.nn.Module):
    def __init__(self, module: torch.nn.Module) -> None:
        super().__init__()
        self.module = module


class OriginalModuleWrappedModel(torch.nn.Module):
    def __init__(self, module: torch.nn.Module) -> None:
        super().__init__()
        self._orig_mod = module


class RecordingTelemetryUploader(BaseModel):
    attempt_dir: Path
    attempt_id: str
    uploaded_objects: list[MicroBatchTelemetryArtifact]

    def enqueue(self, local_path: Path, s3_key: str, *, retain_local: bool = False) -> None:
        relative_path = local_path.relative_to(self.attempt_dir).as_posix()
        if not retain_local:
            raise ValueError("Micro-batch telemetry uploads must retain their local evidence")
        if s3_key != relative_path:
            raise ValueError(f"Expected attempt-relative upload key {relative_path!r}, got {s3_key!r}")
        expected_paths = micro_batch_telemetry_relative_paths(0)
        artifact_kind = ("events", "summary")[expected_paths.index(relative_path)]
        self.uploaded_objects.append(
            MicroBatchTelemetryArtifact(
                rank=0,
                artifact_kind=artifact_kind,
                local_relative_path=relative_path,
                s3_key=f"run/gradients/step_000000/attempt_{self.attempt_id}/{relative_path}",
                size_bytes=local_path.stat().st_size,
            )
        )


class CollidingParameterNamesModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = torch.nn.Parameter(torch.zeros(1))
        self.second = torch.nn.Parameter(torch.zeros(1))

    def named_parameters(
        self,
        prefix: str = "",
        recurse: bool = True,
        remove_duplicate: bool = True,
    ) -> Iterator[tuple[str, torch.nn.Parameter]]:
        del prefix, recurse, remove_duplicate
        yield "weight", self.first
        yield "module._orig_mod.module.weight", self.second


def _pending_row(
    attempt_id: str,
    rank: int,
    population: str,
    gradient_kind: str,
    sequence_index: int,
) -> ShardManifestRow:
    common: dict[str, object] = {
        "sequence_index": sequence_index,
        "rollout_id": f"run|step000000|{population}|row{sequence_index:03d}",
        "population": population,
        "gradient_kind": gradient_kind,
        "rank": rank,
        "logprob_sum": -float(sequence_index),
        "completion_token_count": sequence_index + 1,
        "gradient_dtype": GRADIENT_DTYPE,
        "gradient_format": ARCHIVE_FORMAT,
        "gradient_parameter_metadata_relative_path": "parameters.json",
        "gradient_relative_path": (
            Path(f"rank_{rank:02d}") / gradient_kind / population / f"gradient_{sequence_index:06d}.pt"
        ).as_posix(),
        "gradient_size_bytes": 0,
    }
    if gradient_kind == GRADIENT_KIND_SCORE_FUNCTION:
        return ShardManifestRow(**common)
    gradient_accumulation_steps = 2
    num_items_in_batch = 160.0
    return RealizedLossShardManifestRow(
        **common,
        world_size=WORLD_SIZE,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_items_in_batch=num_items_in_batch,
        trainer_local_normalizer=num_items_in_batch / WORLD_SIZE,
        trainer_outer_loss_scale=1.0,
        distributed_reduction="mean",
        archive_rank_average_factor=1.0 / WORLD_SIZE,
    )


def _write_rank_shards(archive: StepArchive) -> None:
    flat = torch.arange(archive.schema.total_numel, dtype=torch.float32) + archive.rank
    train_start = archive.rank * TRAIN_ROWS_PER_RANK
    train_stop = train_start + TRAIN_ROWS_PER_RANK
    readout_rows_per_rank = READOUT_ROWS_PER_STEP // WORLD_SIZE
    readout_start = archive.rank * readout_rows_per_rank
    readout_stop = readout_start + readout_rows_per_rank
    for sequence_index in range(train_start, train_stop):
        for gradient_kind in (
            GRADIENT_KIND_SCORE_FUNCTION,
            GRADIENT_KIND_REALIZED_LOSS,
        ):
            archive.write_shard(
                flat + sequence_index,
                _pending_row(
                    archive.attempt_id,
                    archive.rank,
                    POPULATION_TRAIN,
                    gradient_kind,
                    sequence_index,
                ),
            )
    for sequence_index in range(readout_start, readout_stop):
        archive.write_shard(
            flat + sequence_index,
            _pending_row(
                archive.attempt_id,
                archive.rank,
                POPULATION_READOUT,
                GRADIENT_KIND_SCORE_FUNCTION,
                sequence_index,
            ),
        )


def _initialize_attempt_in_subprocess(step_dir: Path) -> dict[str, object]:
    script = """
import json
import sys
from pathlib import Path
from hsg_diagnostics.storage_and_upload.archive import initialize_attempt

try:
    attempt_id = initialize_attempt(Path(sys.argv[1]), rank=0, attempt_id=None)
    outcome = {"status": "returned", "attempt_id": attempt_id}
except BaseException as error:
    outcome = {"status": "raised", "error_type": type(error).__name__, "message": str(error)}
print(json.dumps(outcome, sort_keys=True))
"""
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[3])
    completed = subprocess.run(
        [sys.executable, "-c", script, step_dir.as_posix()],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    outcome = json.loads(completed.stdout)
    if not isinstance(outcome, dict):
        raise TypeError(f"Subprocess returned a non-object outcome: {outcome!r}")
    return outcome


def _step_tree_file_bytes(step_dir: Path) -> dict[str, bytes]:
    return {
        path.relative_to(step_dir).as_posix(): path.read_bytes()
        for path in sorted(step_dir.rglob("*"))
        if path.is_file()
    }


def _publication_quarantine_dirs(step_dir: Path) -> list[Path]:
    return sorted(
        path for path in step_dir.iterdir() if path.is_dir() and path.name.startswith("incomplete_publication_")
    )


def _load_quarantine_inventory(quarantine_dir: Path) -> PublicationQuarantineInventory:
    inventory_path = quarantine_dir / "inventory.json"
    inventory = PublicationQuarantineInventory.model_validate_json(inventory_path.read_bytes())
    assert inventory_path.read_text(encoding="utf-8") == archive_module._publication_quarantine_inventory_text(
        inventory
    )
    return inventory


def _assert_quarantined_payloads(step_dir: Path, expected_payloads: dict[str, bytes]) -> None:
    located_payloads: dict[str, bytes] = {}
    for quarantine_dir in _publication_quarantine_dirs(step_dir):
        inventory = _load_quarantine_inventory(quarantine_dir)
        for artifact in inventory.artifacts:
            path = quarantine_dir / artifact.relative_path
            payload = path.read_bytes()
            assert artifact.size_bytes == len(payload)
            if artifact.relative_path in located_payloads:
                raise AssertionError(f"Duplicate quarantined path: {artifact.relative_path}")
            located_payloads[artifact.relative_path] = payload
    assert located_payloads == expected_payloads


def _assert_no_in_progress_quarantine(step_dir: Path) -> None:
    assert not (step_dir / archive_module._QUARANTINE_PREPARATION_NAME).exists()
    assert not (step_dir / archive_module._QUARANTINE_STAGING_NAME).exists()
    assert not list(step_dir.rglob("*.tmp"))


def _create_durable_preparation_directory(
    step_dir: Path,
    relative_paths: tuple[str, ...],
    *,
    empty: bool = False,
) -> Path:
    quarantine_id = archive_module._new_transaction_id()
    preparation_dir = step_dir / f".incomplete_publication_{quarantine_id}.{uuid.uuid4().hex}.tmp"
    preparation_dir.mkdir()
    if not empty:
        inventory = archive_module._build_publication_quarantine_inventory(
            int(step_dir.name.removeprefix("step_")),
            [step_dir / relative_path for relative_path in sorted(relative_paths)],
            quarantine_id=quarantine_id,
        )
        archive_module._write_publication_quarantine_inventory(preparation_dir, inventory)
    return preparation_dir


def _single_parameter_schema() -> ParameterSchema:
    return ParameterSchema(
        parameters=[
            ParameterEntry(
                parameter_name="layer.lora_A",
                layer_name="layer",
                shape=[2],
                numel=2,
                offset=0,
            )
        ],
        total_numel=2,
        dtype="bfloat16",
        format=ARCHIVE_FORMAT,
    )


def _step_summary(attempt_id: str) -> StepSummary:
    labels = STANDING_LABELS
    legacy_terms = {
        label: {
            "label": label,
            "s_t": None,
            "c_t": 0.03,
            "raw_total": 0.03,
            "identity_scale": 0.03,
            "s_t_mask_zeroed_raw": None,
            "c_t_mask_zeroed_raw": 0.015,
            "raw_total_mask_zeroed_raw": 0.015,
            "identity_scale_mask_zeroed_raw": 0.015,
            "b_z": None,
            "p_batch": 0.125,
            "p_readout": 0.25,
            "proxy_p_batch": None,
            "proxy_p_readout": None,
            "mixed_group_count": 0,
            "group_count": 4,
        }
        for label in labels
    }
    channel = {
        "s_contribution": None,
        "c_contribution": 0.03,
        "raw_total": 0.03,
        "identity_error": None,
        "identity_scale": 0.03,
    }
    return StepSummary(
        step=0,
        attempt_id=attempt_id,
        eta_t=5e-5,
        readout_rates={label: 0.25 for label in labels},
        consumed_batch_rates={label: 0.125 for label in labels},
        readout_labeled_counts={label: READOUT_ROWS_PER_STEP for label in labels},
        consumed_batch_labeled_counts={label: TRAIN_ROWS_PER_STEP for label in labels},
        counts={
            "train": 64,
            "readout": READOUT_ROWS_PER_STEP,
            "eligible": 60,
            "degenerate": 4,
            "truncated": 3,
        },
        phase_timings_seconds={"archive": 1.5},
        pre_clip_global_grad_norm=2.0,
        nominal_clip_scale=1.0 / 2.000001,
        clip_max_norm=1.0,
        clip_epsilon=1e-6,
        readout_q_precision="bf16_flat_fp32_accum",
        configured_total_loss_projection={label: 0.1 for label in labels},
        configured_policy_loss_projection={label: 0.2 for label in labels},
        kl_raw_sgd_projection=None,
        kl_beta=0.0,
        realized_update_projection={label: 0.3 for label in labels},
        dapo_normalizer={
            "num_items_in_batch": 160.5,
            "trainer_local_normalizer": 40.125,
            "trainer_outer_loss_scale": 1.0,
            "archive_rank_average_factor": 0.25,
        },
        frac_degenerate_group_skipped=0.0625,
        terms={
            label: {
                "label": label,
                "policy_terms": channel,
                "kl_terms": None,
                "s_t": None,
                "c_t": 0.03,
                "raw_total": 0.03,
                "identity_scale": 0.03,
                "b_z": None,
                "p_batch": 0.125,
                "p_readout": 0.25,
                "proxy_p_batch": None,
                "proxy_p_readout": None,
                "mixed_group_count": 0,
                "group_count": 4,
            }
            for label in labels
        },
        legacy_terms=legacy_terms,
        readout_gradient_kind="score_function_vllm_sampled_surrogate",
        derived_artifacts=_derived_artifact_metadata(),
        micro_batch_telemetry_artifacts=_placeholder_micro_batch_telemetry_artifacts(attempt_id),
    )


def _placeholder_micro_batch_telemetry_artifacts(
    attempt_id: str,
) -> list[MicroBatchTelemetryArtifact]:
    artifacts: list[MicroBatchTelemetryArtifact] = []
    for rank in range(WORLD_SIZE):
        for artifact_kind, relative_path in zip(
            ("events", "summary"),
            micro_batch_telemetry_relative_paths(rank),
            strict=True,
        ):
            artifacts.append(
                MicroBatchTelemetryArtifact(
                    rank=rank,
                    artifact_kind=artifact_kind,
                    local_relative_path=relative_path,
                    s3_key=(f"run/gradients/step_000000/attempt_{attempt_id}/{relative_path}"),
                    size_bytes=1,
                )
            )
    return artifacts


def _micro_batch_event(phase: str, *, micro_batch_index: int = 0) -> MicroBatchEvent:
    rectangular_token_count = 2
    resident_budget_bytes = estimated_activation_graph_bytes(1)
    reserved_bytes = 8 * 1024**2
    active_bytes = 4 * 1024**2
    reusable_bytes = reserved_bytes - active_bytes
    free_bytes = ACTIVATION_OFFLOAD_HEADROOM_BYTES + resident_budget_bytes - reusable_bytes
    effective_bytes = free_bytes + reusable_bytes
    return MicroBatchEvent(
        phase=phase,
        micro_batch_index=micro_batch_index,
        micro_batch_count=1,
        input_positions=[micro_batch_index],
        sequence_indices=[micro_batch_index],
        rectangular_token_count=rectangular_token_count,
        completion_token_count=1,
        is_padding=False,
        activation_offload=True,
        activation_spill_target_bytes=activation_spill_target_bytes(
            estimated_graph_bytes=estimated_activation_graph_bytes(rectangular_token_count),
            resident_budget_bytes=resident_budget_bytes,
        ),
        activation_offload_token_threshold=1,
        activation_offload_decision_seconds=0.125,
        cuda_allocator_backend="native",
        activation_offload_headroom_bytes=ACTIVATION_OFFLOAD_HEADROOM_BYTES,
        cuda_free_bytes_at_start=free_bytes,
        cuda_allocator_reserved_bytes_at_start=reserved_bytes,
        cuda_allocator_active_bytes_at_start=active_bytes,
        cuda_allocator_reusable_bytes_at_start=reusable_bytes,
        cuda_effective_available_bytes_at_start=effective_bytes,
        cuda_resident_budget_bytes_at_start=resident_budget_bytes,
        cuda_allocator_active_bytes_peak_since_reset_at_start=active_bytes,
        cuda_allocator_active_bytes_peak_since_reset_at_end=(active_bytes if phase == "end" else None),
        cuda_allocator_active_bytes_observed_max=active_bytes,
        cuda_effective_available_bytes_observed_min=effective_bytes,
        cuda_allocator_observation_count=1,
        estimated_graph_bytes=estimated_activation_graph_bytes(rectangular_token_count),
        offload_seconds=0.0 if phase == "start" else 1.5,
        offload_path_seconds=0.0 if phase == "start" else 1.25,
        # The whole graph left the device, which is how a micro-batch is allowed to spill fewer
        # bytes than its target.
        saved_tensor_resident_bytes=0,
        pinned_staging_cap_bytes=256,
        pinned_staging_leased_bytes=0,
        pinned_staging_available_bytes=256,
        pinned_staging_reserved_bytes=256,
        pinned_staging_peak_leased_bytes=128,
        pageable_saved_tensor_bytes=0 if phase == "start" else 1024,
        zero_three_parameter_handle_count=0 if phase == "start" else 703,
        zero_three_parameter_handle_bytes=0 if phase == "start" else 63_369_912_320,
        explicit_activation_stash_bytes=0 if phase == "start" else 512,
        output_gradient_stash_bytes=0 if phase == "start" else 256,
    )


def _write_micro_batch_telemetry(
    attempt_dir: Path,
    *,
    attempt_id: str,
    kl_enabled: bool = False,
) -> tuple[list[MicroBatchTelemetryArtifact], dict[str, float]]:
    phases = ["readout_score", "train_score", "policy_kernel", "score_kernel", "realized_loss"]
    if kl_enabled:
        phases.append("kl")
    artifacts: list[MicroBatchTelemetryArtifact] = []
    summaries: list[DiagnosticMicroBatchTelemetrySummary] = []
    for rank in range(WORLD_SIZE):
        telemetry_relative_path, summary_relative_path = micro_batch_telemetry_relative_paths(rank)
        rows = [
            DiagnosticMicroBatchTelemetryRow(
                diagnostic_step=0,
                rank=rank,
                extraction_phase=extraction_phase,
                event=_micro_batch_event(event_phase),
            )
            for extraction_phase in phases
            for event_phase in ("start", "end")
        ]
        telemetry_path = attempt_dir / telemetry_relative_path
        telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        telemetry_path.write_text("".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8")
        phase_summaries = [
            DiagnosticMicroBatchPhaseSummary(
                extraction_phase=extraction_phase,
                micro_batch_count=1,
                real_micro_batch_count=1,
                padding_micro_batch_count=0,
                activation_offload_micro_batch_count=1,
                resident_micro_batch_count=0,
                activation_offload_decision_seconds=0.125,
                offload_seconds=1.5,
                offload_path_seconds=1.25,
                saved_tensor_spilled_bytes=1024,
                saved_tensor_resident_bytes=0,
                zero_three_parameter_handle_count=703,
                zero_three_parameter_handle_bytes=63_369_912_320,
                cuda_allocator_active_bytes_peak_since_reset_max=4 * 1024**2,
                cuda_allocator_active_bytes_observed_max=4 * 1024**2,
                cuda_effective_available_bytes_observed_min=(
                    ACTIVATION_OFFLOAD_HEADROOM_BYTES + estimated_activation_graph_bytes(1)
                ),
                cuda_allocator_observation_count=1,
            )
            for extraction_phase in phases
        ]
        summary = DiagnosticMicroBatchTelemetrySummary(
            diagnostic_step=0,
            rank=rank,
            automatic_activation_offload=True,
            telemetry_relative_path=telemetry_relative_path,
            event_count=len(rows),
            phases=phase_summaries,
        )
        summary_path = attempt_dir / summary_relative_path
        summary_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
        summaries.append(summary)
        for artifact_kind, relative_path, path in (
            ("events", telemetry_relative_path, telemetry_path),
            ("summary", summary_relative_path, summary_path),
        ):
            artifacts.append(
                MicroBatchTelemetryArtifact(
                    rank=rank,
                    artifact_kind=artifact_kind,
                    local_relative_path=relative_path,
                    s3_key=f"run/gradients/step_000000/attempt_{attempt_id}/{relative_path}",
                    size_bytes=path.stat().st_size,
                )
            )
    return artifacts, micro_batch_phase_timings_seconds(summaries, diagnostic_step=0)


def test_micro_batch_telemetry_uploads_retain_and_bind_canonical_evidence(
    tmp_path: Path,
) -> None:
    attempt_id = "20260715T120000_deadbeef"
    attempt_dir = tmp_path / "gradients" / step_dir_name(0) / f"attempt_{attempt_id}"
    _write_micro_batch_telemetry(attempt_dir, attempt_id=attempt_id)
    uploader = RecordingTelemetryUploader(attempt_dir=attempt_dir, attempt_id=attempt_id, uploaded_objects=[])

    validation = schedule_micro_batch_telemetry_uploads(
        attempt_dir,
        diagnostic_step=0,
        rank=0,
        kl_enabled=False,
        uploader=uploader,
    )
    artifacts = bind_micro_batch_telemetry_uploads(
        attempt_dir,
        rank=0,
        uploaded_objects=uploader.uploaded_objects,
    )

    expected_paths = micro_batch_telemetry_relative_paths(0)
    assert validation.summary.rank == 0
    assert [artifact.local_relative_path for artifact in artifacts] == list(expected_paths)
    assert all((attempt_dir / relative_path).is_file() for relative_path in expected_paths)
    assert all(artifact.s3_key.endswith(artifact.local_relative_path) for artifact in artifacts)


def _derived_artifact_metadata() -> list[DerivedArtifactMetadata]:
    artifacts: list[DerivedArtifactMetadata] = []
    for relative_path in DERIVED_ARTIFACT_RELATIVE_PATHS:
        if relative_path.endswith(".pt"):
            artifacts.append(
                DerivedArtifactMetadata(
                    relative_path=relative_path,
                    content_format=DERIVED_TENSOR_CONTENT_FORMAT,
                    file_size_bytes=1,
                    row_count=None,
                    tensor_shape=[2],
                )
            )
            continue
        if relative_path.startswith("readout_probability_weights_") or relative_path == "readout_q_values.jsonl":
            row_count = READOUT_ROWS_PER_STEP
        elif relative_path == "train_q_values.jsonl":
            row_count = TRAIN_ROWS_PER_STEP
        else:
            row_count = WORLD_SIZE * len(LIVE_BEHAVIOR_LABELS)
        artifacts.append(
            DerivedArtifactMetadata(
                relative_path=relative_path,
                content_format=DERIVED_JSONL_CONTENT_FORMAT,
                file_size_bytes=1,
                row_count=row_count,
                tensor_shape=None,
            )
        )
    return artifacts


def _write_canonical_test_derived_artifacts(
    step_dir: Path,
) -> list[DerivedArtifactMetadata]:
    step_dir.mkdir(parents=True, exist_ok=True)
    for relative_path in DERIVED_ARTIFACT_RELATIVE_PATHS:
        path = step_dir / relative_path
        if relative_path.endswith(".pt"):
            torch.save(torch.tensor([1.25, -2.5], dtype=torch.bfloat16), path)
            continue
        if relative_path.startswith("readout_probability_weights_") or relative_path == "readout_q_values.jsonl":
            row_count = READOUT_ROWS_PER_STEP
        elif relative_path == "train_q_values.jsonl":
            row_count = TRAIN_ROWS_PER_STEP
        else:
            row_count = WORLD_SIZE * len(LIVE_BEHAVIOR_LABELS)
        payload = "".join(
            json.dumps({"row_index": row_index}, sort_keys=True, separators=(",", ":")) + "\n"
            for row_index in range(row_count)
        )
        path.write_text(payload, encoding="utf-8")
    return [inspect_derived_artifact(step_dir / relative_path) for relative_path in DERIVED_ARTIFACT_RELATIVE_PATHS]


def test_parameter_schema_preserves_bare_order_and_repeatedly_normalizes_wrapper_prefixes() -> None:
    model = TinyLoraModel()
    bare_schema = build_parameter_schema(model)
    wrapped_schema = build_parameter_schema(WrappedModel(OriginalModuleWrappedModel(WrappedModel(model))))

    assert bare_schema == wrapped_schema
    assert bare_schema.parameter_names == ["block.lora_B", "block.lora_A"]
    assert normalize_parameter_name("module._orig_mod.module.block.lora_A") == "block.lora_A"
    wrong_offset = bare_schema.model_dump()
    wrong_offset["parameters"][1]["offset"] = 0
    with pytest.raises(ValidationError, match="offset"):
        ParameterSchema.model_validate(wrong_offset)
    wrong_layer = bare_schema.model_dump()
    wrong_layer["parameters"][0]["layer_name"] = "not_the_lora_layer"
    with pytest.raises(ValidationError, match="layer_name"):
        ParameterSchema.model_validate(wrong_layer)
    grads = {
        "module._orig_mod.module.block.lora_B": torch.arange(6, dtype=torch.float32).reshape(3, 2),
        "module._orig_mod.module.block.lora_A": torch.arange(8, dtype=torch.float32).reshape(2, 4),
    }
    flat = flatten_grads(grads, bare_schema)
    restored = unflatten(flat, bare_schema)
    assert list(restored) == bare_schema.parameter_names
    assert torch.equal(restored["block.lora_A"], grads["module._orig_mod.module.block.lora_A"])
    assert torch.equal(restored["block.lora_B"], grads["module._orig_mod.module.block.lora_B"])

    with pytest.raises(ValueError, match="collide after stripping leading wrapper prefixes"):
        build_parameter_schema(CollidingParameterNamesModel())


def test_realized_loss_normalization_metadata_is_all_or_none() -> None:
    common = _pending_row(
        "20260714T120000_deadbeef",
        rank=0,
        population=POPULATION_TRAIN,
        gradient_kind=GRADIENT_KIND_REALIZED_LOSS,
        sequence_index=0,
    ).model_dump()
    common.pop("archive_rank_average_factor")
    with pytest.raises(ValidationError, match="archive_rank_average_factor"):
        RealizedLossShardManifestRow.model_validate(common)

    common["archive_rank_average_factor"] = 0.5
    with pytest.raises(ValidationError, match="archive_rank_average_factor must be"):
        RealizedLossShardManifestRow.model_validate(common)

    common["archive_rank_average_factor"] = 0.25
    common["num_items_in_batch"] = 160.5
    common["trainer_local_normalizer"] = 40.125
    assert RealizedLossShardManifestRow.model_validate(common).num_items_in_batch == 160.5
    with pytest.raises(ValidationError, match="gradient_kind|Extra inputs are not permitted"):
        ShardManifestRow.model_validate(common)

    score_row = _pending_row(
        "20260714T120000_deadbeef",
        rank=0,
        population=POPULATION_TRAIN,
        gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
        sequence_index=0,
    ).model_dump()
    score_row["world_size"] = WORLD_SIZE
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ShardManifestRow.model_validate(score_row)


def test_step_summary_requires_its_fields_and_forbids_extras() -> None:
    summary = _step_summary("20260714T120000_deadbeef")
    missing_clip_input = summary.model_dump()
    missing_clip_input.pop("clip_epsilon")
    with pytest.raises(ValidationError, match="clip_epsilon"):
        StepSummary.model_validate(missing_clip_input)

    missing_realized_projection = summary.model_dump()
    missing_realized_projection.pop("realized_update_projection")
    with pytest.raises(ValidationError, match="realized_update_projection"):
        StepSummary.model_validate(missing_realized_projection)

    extra_field = summary.model_dump()
    extra_field["uncontracted"] = True
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        StepSummary.model_validate(extra_field)

    with_kl_payload = summary.model_dump()
    with_kl_payload["kl_raw_sgd_projection"] = {"hack": -0.2}
    with_kl_payload["kl_beta"] = 0.02
    with_kl = StepSummary.model_validate(with_kl_payload)
    assert "kl_raw_sgd_projection" in with_kl.model_dump(exclude_none=True)

    missing_derived_identity = summary.model_dump()
    missing_derived_identity.pop("derived_artifacts")
    with pytest.raises(ValidationError, match="derived_artifacts"):
        StepSummary.model_validate(missing_derived_identity)

    missing_telemetry_identity = summary.model_dump()
    missing_telemetry_identity.pop("micro_batch_telemetry_artifacts")
    with pytest.raises(ValidationError, match="micro_batch_telemetry_artifacts"):
        StepSummary.model_validate(missing_telemetry_identity)


def test_archive_recomputes_micro_batch_summary_and_phase_timings(
    tmp_path: Path,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    attempt_id = "20260715T120000_deadbeef"
    attempt_dir = step_dir / f"attempt_{attempt_id}"
    identities, phase_timings = _write_micro_batch_telemetry(attempt_dir, attempt_id=attempt_id)
    summary = _step_summary(attempt_id).model_copy(
        update={
            "micro_batch_telemetry_artifacts": identities,
            "phase_timings_seconds": {"archive": 1.5, **phase_timings},
        }
    )

    assert validate_step_micro_batch_telemetry(step_dir, summary, kl_enabled=False) == phase_timings

    telemetry_path = attempt_dir / micro_batch_telemetry_relative_paths(0)[0]
    rows = [json.loads(line) for line in telemetry_path.read_text(encoding="utf-8").splitlines()]
    first_event = rows[0]["event"]
    assert first_event["cuda_allocator_backend"] == "native"
    assert first_event["activation_offload_headroom_bytes"] == ACTIVATION_OFFLOAD_HEADROOM_BYTES
    assert first_event["cuda_resident_budget_bytes_at_start"] == estimated_activation_graph_bytes(1)
    assert first_event["cuda_allocator_active_bytes_peak_since_reset_at_start"] == 4 * 1024**2
    assert first_event["cuda_allocator_active_bytes_peak_since_reset_at_end"] is None
    assert first_event["cuda_allocator_active_bytes_observed_max"] == 4 * 1024**2
    assert first_event["cuda_effective_available_bytes_observed_min"] == (
        ACTIVATION_OFFLOAD_HEADROOM_BYTES + estimated_activation_graph_bytes(1)
    )
    assert rows[1]["event"]["cuda_allocator_active_bytes_peak_since_reset_at_end"] == 4 * 1024**2
    rows[1]["event"]["offload_seconds"] += 0.25
    telemetry_path.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    mutated_identities = list(identities)
    mutated_identities[0] = mutated_identities[0].model_copy(update={"size_bytes": telemetry_path.stat().st_size})
    mutated_summary = summary.model_copy(update={"micro_batch_telemetry_artifacts": mutated_identities})

    with pytest.raises(ValueError, match="summary does not equal"):
        validate_step_micro_batch_telemetry(step_dir, mutated_summary, kl_enabled=False)


def test_archive_accepts_evolved_allocator_observations_and_recomputes_phase_extrema(
    tmp_path: Path,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    attempt_id = "20260715T120000_deadbeef"
    attempt_dir = step_dir / f"attempt_{attempt_id}"
    identities, phase_timings = _write_micro_batch_telemetry(attempt_dir, attempt_id=attempt_id)
    telemetry_path = attempt_dir / micro_batch_telemetry_relative_paths(0)[0]
    rows = [json.loads(line) for line in telemetry_path.read_text(encoding="utf-8").splitlines()]
    end_event = rows[1]["event"]
    end_event["cuda_allocator_active_bytes_peak_since_reset_at_end"] += 3
    end_event["cuda_allocator_active_bytes_observed_max"] += 2
    end_event["cuda_effective_available_bytes_observed_min"] -= 1
    end_event["cuda_allocator_observation_count"] = 3
    telemetry_path.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    rank_summary_path = attempt_dir / micro_batch_telemetry_relative_paths(0)[1]
    rank_summary_payload = json.loads(rank_summary_path.read_text(encoding="utf-8"))
    phase_summary = rank_summary_payload["phases"][0]
    phase_summary["cuda_allocator_active_bytes_peak_since_reset_max"] += 3
    phase_summary["cuda_allocator_active_bytes_observed_max"] += 2
    phase_summary["cuda_effective_available_bytes_observed_min"] -= 1
    phase_summary["cuda_allocator_observation_count"] = 3
    rank_summary_path.write_text(json.dumps(rank_summary_payload, indent=2) + "\n", encoding="utf-8")
    mutated_identities = list(identities)
    for identity_index, path in enumerate((telemetry_path, rank_summary_path)):
        mutated_identities[identity_index] = mutated_identities[identity_index].model_copy(
            update={"size_bytes": path.stat().st_size}
        )
    summary = _step_summary(attempt_id).model_copy(
        update={
            "micro_batch_telemetry_artifacts": mutated_identities,
            "phase_timings_seconds": {"archive": 1.5, **phase_timings},
        }
    )

    validate_step_micro_batch_telemetry(step_dir, summary, kl_enabled=False)

    rank_summary_payload["phases"][0]["cuda_effective_available_bytes_observed_min"] += 1
    rank_summary_path.write_text(json.dumps(rank_summary_payload, indent=2) + "\n", encoding="utf-8")
    mutated_identities[1] = mutated_identities[1].model_copy(update={"size_bytes": rank_summary_path.stat().st_size})
    tampered_summary = summary.model_copy(update={"micro_batch_telemetry_artifacts": mutated_identities})
    with pytest.raises(ValueError, match="summary does not equal"):
        validate_step_micro_batch_telemetry(step_dir, tampered_summary, kl_enabled=False)


def test_strict_step_telemetry_rejects_four_gib_headroom() -> None:
    event_payload = _micro_batch_event("start").model_dump(mode="json")
    event_payload["activation_offload_headroom_bytes"] = 4 * 1024**3
    effective_bytes = event_payload["cuda_effective_available_bytes_at_start"]
    resident_budget_bytes = effective_bytes - event_payload["activation_offload_headroom_bytes"]
    token_threshold = archive_module.activation_offload_token_threshold(resident_budget_bytes)
    event_payload["cuda_resident_budget_bytes_at_start"] = resident_budget_bytes
    event_payload["activation_offload_token_threshold"] = token_threshold
    event_payload["rectangular_token_count"] = token_threshold + 1
    event_payload["estimated_graph_bytes"] = estimated_activation_graph_bytes(token_threshold + 1)
    row = DiagnosticMicroBatchTelemetryRow(
        diagnostic_step=0,
        rank=0,
        extraction_phase="readout_score",
        event=MicroBatchEvent.model_validate(event_payload),
    )

    with pytest.raises(
        ValueError,
        match=f"requires activation_offload_headroom_bytes={ACTIVATION_OFFLOAD_HEADROOM_BYTES}",
    ):
        archive_module._require_cuda_allocator_measurements(
            [row],
            expected_activation_offload_headroom_bytes=ACTIVATION_OFFLOAD_HEADROOM_BYTES,
        )


@pytest.mark.parametrize(
    ("field_name", "mutated_value", "message"),
    [
        ("cuda_allocator_backend", None, "native allocator backend"),
        (
            "cuda_resident_budget_bytes_at_start",
            estimated_activation_graph_bytes(1) + 1,
            "resident budget disagrees",
        ),
    ],
)
def test_micro_batch_event_rejects_allocator_policy_drift(
    field_name: str,
    mutated_value: object,
    message: str,
) -> None:
    payload = _micro_batch_event("start").model_dump(mode="json")
    payload[field_name] = mutated_value

    with pytest.raises(ValidationError, match=message):
        MicroBatchEvent.model_validate(payload)


def test_strict_step_telemetry_rejects_all_null_cuda_allocator_fields(
    tmp_path: Path,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    attempt_id = "20260715T120000_deadbeef"
    attempt_dir = step_dir / f"attempt_{attempt_id}"
    identities, phase_timings = _write_micro_batch_telemetry(attempt_dir, attempt_id=attempt_id)
    telemetry_path = attempt_dir / micro_batch_telemetry_relative_paths(0)[0]
    rows = [json.loads(line) for line in telemetry_path.read_text(encoding="utf-8").splitlines()]
    nullable_fields = (
        "activation_spill_target_bytes",
        "activation_offload_token_threshold",
        "cuda_allocator_backend",
        "activation_offload_headroom_bytes",
        "cuda_free_bytes_at_start",
        "cuda_allocator_reserved_bytes_at_start",
        "cuda_allocator_active_bytes_at_start",
        "cuda_allocator_reusable_bytes_at_start",
        "cuda_effective_available_bytes_at_start",
        "cuda_resident_budget_bytes_at_start",
        "cuda_allocator_active_bytes_peak_since_reset_at_start",
        "cuda_allocator_active_bytes_peak_since_reset_at_end",
        "cuda_allocator_active_bytes_observed_max",
        "cuda_effective_available_bytes_observed_min",
        "cuda_allocator_observation_count",
    )
    for row in rows:
        for field_name in nullable_fields:
            row["event"][field_name] = None
    telemetry_path.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    rank_summary_path = attempt_dir / micro_batch_telemetry_relative_paths(0)[1]
    rank_summary_payload = json.loads(rank_summary_path.read_text(encoding="utf-8"))
    for phase_summary in rank_summary_payload["phases"]:
        phase_summary["cuda_allocator_active_bytes_peak_since_reset_max"] = None
        phase_summary["cuda_allocator_active_bytes_observed_max"] = None
        phase_summary["cuda_effective_available_bytes_observed_min"] = None
        phase_summary["cuda_allocator_observation_count"] = None
    rank_summary_path.write_text(json.dumps(rank_summary_payload, indent=2) + "\n", encoding="utf-8")
    mutated_identities = list(identities)
    mutated_identities[0] = mutated_identities[0].model_copy(update={"size_bytes": telemetry_path.stat().st_size})
    mutated_identities[1] = mutated_identities[1].model_copy(update={"size_bytes": rank_summary_path.stat().st_size})
    summary = _step_summary(attempt_id).model_copy(
        update={
            "micro_batch_telemetry_artifacts": mutated_identities,
            "phase_timings_seconds": {"archive": 1.5, **phase_timings},
        }
    )

    cpu_validation = archive_module.validate_micro_batch_telemetry_files(
        attempt_dir,
        diagnostic_step=0,
        rank=0,
        kl_enabled=False,
    )
    assert cpu_validation.summary.automatic_activation_offload is True
    with pytest.raises(ValueError, match="requires CUDA allocator measurements and a token threshold"):
        validate_step_micro_batch_telemetry(step_dir, summary, kl_enabled=False)


@pytest.mark.parametrize(
    ("kl_enabled", "expected_phases"),
    [
        (False, ["readout_score", "train_score", "policy_kernel", "score_kernel", "realized_loss"]),
        (True, ["readout_score", "train_score", "policy_kernel", "score_kernel", "realized_loss", "kl"]),
    ],
)
def test_micro_batch_telemetry_phase_inventory_is_explicitly_beta_dependent(
    tmp_path: Path,
    kl_enabled: bool,
    expected_phases: list[str],
) -> None:
    step_dir = tmp_path / ("beta_positive" if kl_enabled else "beta_zero") / step_dir_name(0)
    attempt_id = "20260715T120000_deadbeef"
    attempt_dir = step_dir / f"attempt_{attempt_id}"
    identities, phase_timings = _write_micro_batch_telemetry(
        attempt_dir,
        attempt_id=attempt_id,
        kl_enabled=kl_enabled,
    )
    summary = _step_summary(attempt_id).model_copy(
        update={
            "kl_raw_sgd_projection": ({"hack": -0.2} if kl_enabled else None),
            "kl_beta": (0.02 if kl_enabled else 0.0),
            "micro_batch_telemetry_artifacts": identities,
            "phase_timings_seconds": {"archive": 1.5, **phase_timings},
        }
    )

    validate_step_micro_batch_telemetry(step_dir, summary, kl_enabled=kl_enabled)
    rank_summary = DiagnosticMicroBatchTelemetrySummary.model_validate_json(
        (attempt_dir / micro_batch_telemetry_relative_paths(0)[1]).read_bytes()
    )
    assert [phase.extraction_phase for phase in rank_summary.phases] == expected_phases
    with pytest.raises(ValueError, match="summary phases disagree"):
        validate_step_micro_batch_telemetry(step_dir, summary, kl_enabled=not kl_enabled)

    reordered_derived_identity = summary.model_dump()
    reordered_derived_identity["derived_artifacts"] = list(reversed(reordered_derived_identity["derived_artifacts"]))
    with pytest.raises(ValidationError, match="canonical step artifact"):
        StepSummary.model_validate(reordered_derived_identity)

    wrong_row_count = summary.model_dump()
    jsonl_artifact = next(
        artifact
        for artifact in wrong_row_count["derived_artifacts"]
        if artifact["relative_path"] == "train_q_values.jsonl"
    )
    jsonl_artifact["row_count"] = TRAIN_ROWS_PER_STEP - 1
    with pytest.raises(ValidationError, match="row_count"):
        StepSummary.model_validate(wrong_row_count)


def test_derived_artifact_metadata_checks_canonical_structure(tmp_path: Path) -> None:
    step_dir = tmp_path / step_dir_name(0)
    recorded = _write_canonical_test_derived_artifacts(step_dir)

    validate_derived_artifacts(step_dir, recorded)
    jsonl_metadata = next(artifact for artifact in recorded if artifact.relative_path == "train_q_values.jsonl")
    assert jsonl_metadata.content_format == DERIVED_JSONL_CONTENT_FORMAT
    assert jsonl_metadata.row_count == TRAIN_ROWS_PER_STEP
    tensor_metadata = next(artifact for artifact in recorded if artifact.relative_path == "grad_p_readout_hack.pt")
    assert tensor_metadata.content_format == DERIVED_TENSOR_CONTENT_FORMAT
    assert tensor_metadata.tensor_shape == [2]

    train_q_path = step_dir / "train_q_values.jsonl"
    rows = train_q_path.read_text(encoding="utf-8").splitlines()
    rows.append(json.dumps({"row_index": 999}, sort_keys=True, separators=(",", ":")))
    train_q_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="row_count"):
        validate_derived_artifacts(step_dir, recorded)


def test_tensor_metadata_does_not_bind_content(tmp_path: Path) -> None:
    tensor = torch.tensor([1.25, -2.5], dtype=torch.bfloat16)
    first_path = tmp_path / "first" / "grad_p_readout_hack.pt"
    second_path = tmp_path / "second" / "grad_p_readout_hack.pt"
    first_path.parent.mkdir()
    second_path.parent.mkdir()
    torch.save(tensor, first_path)
    torch.save(tensor.clone(), second_path)
    first_metadata = inspect_derived_artifact(first_path)
    second_metadata = inspect_derived_artifact(second_path)
    assert first_metadata == second_metadata

    torch.save(tensor + 1.0, second_path)
    assert inspect_derived_artifact(second_path) == first_metadata


def test_derived_jsonl_metadata_rejects_noncanonical_bytes(tmp_path: Path) -> None:
    path = tmp_path / "train_q_values.jsonl"
    path.write_text("".join(f'{{"row_index": {row_index}}}\n' for row_index in range(TRAIN_ROWS_PER_STEP)))

    with pytest.raises(ValueError, match="not canonically serialized"):
        inspect_derived_artifact(path)


def test_all_archive_pydantic_models_forbid_extra_fields_and_attempt_metadata_uses_suffix_ids() -> None:
    archive_models = [
        model
        for model in vars(archive_module).values()
        if isinstance(model, type) and issubclass(model, BaseModel) and model.__module__ == archive_module.__name__
    ]
    assert archive_models
    assert all(model.model_config["extra"] == "forbid" for model in archive_models)

    with pytest.raises(ValidationError, match="Invalid gradient archive attempt ID"):
        archive_module.AttemptMetadata(
            attempt_id="attempt_20260714T120000_deadbeef",
            initialized_at_utc="2026-07-14T12:00:00+00:00",
            ignored_attempts=[],
        )


@pytest.mark.parametrize(
    "relative_paths",
    [
        ("summary.json",),
        ("manifest.jsonl",),
        ("manifest.jsonl", "summary.json"),
    ],
    ids=("summary-only", "manifest-only", "canonical-pair-without-marker"),
)
def test_initialize_attempt_cold_restart_quarantines_partial_canonical_state(
    tmp_path: Path,
    relative_paths: tuple[str, ...],
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    old_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    old_attempt_dir = step_dir / f"attempt_{old_attempt_id}"
    old_sentinel = old_attempt_dir / "preserved.sentinel"
    old_sentinel.write_bytes(b"preserve old attempt bytes")
    expected_payloads = {
        relative_path: f"old incomplete bytes for {relative_path}\n".encode() for relative_path in relative_paths
    }
    for relative_path, payload in expected_payloads.items():
        (step_dir / relative_path).write_bytes(payload)
    old_attempt_bytes = _step_tree_file_bytes(old_attempt_dir)

    outcome = _initialize_attempt_in_subprocess(step_dir)

    assert outcome["status"] == "returned"
    new_attempt_id = outcome["attempt_id"]
    assert isinstance(new_attempt_id, str) and new_attempt_id != old_attempt_id
    assert _step_tree_file_bytes(old_attempt_dir) == old_attempt_bytes
    assert all(not (step_dir / relative_path).exists() for relative_path in relative_paths)
    _assert_quarantined_payloads(step_dir, expected_payloads)
    _assert_no_in_progress_quarantine(step_dir)
    quarantine_dirs = _publication_quarantine_dirs(step_dir)
    assert len(quarantine_dirs) == 1
    inventory = _load_quarantine_inventory(quarantine_dirs[0])
    assert inventory.step == 0
    assert [artifact.relative_path for artifact in inventory.artifacts] == sorted(relative_paths)
    new_metadata = archive_module.AttemptMetadata.model_validate_json(
        (step_dir / f"attempt_{new_attempt_id}" / "attempt_metadata.json").read_bytes()
    )
    assert new_metadata.ignored_attempts == [
        archive_module.IgnoredAttempt(attempt_id=old_attempt_id, reason="incomplete_attempt")
    ]


@pytest.mark.parametrize(
    "relative_paths",
    [
        *((relative_path,) for relative_path in DERIVED_ARTIFACT_RELATIVE_PATHS),
        DERIVED_ARTIFACT_RELATIVE_PATHS[::2],
        DERIVED_ARTIFACT_RELATIVE_PATHS,
    ],
    ids=[
        *(f"only-{relative_path}" for relative_path in DERIVED_ARTIFACT_RELATIVE_PATHS),
        "alternating-derived-subset",
        "all-derived-artifacts",
    ],
)
def test_initialize_attempt_cold_restart_quarantines_derived_artifact_subsets(
    tmp_path: Path,
    relative_paths: tuple[str, ...],
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    old_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    unrelated_path = step_dir / "unrelated.sentinel"
    unrelated_path.write_bytes(b"unrelated root bytes")
    expected_payloads = {
        relative_path: f"old derived bytes for {relative_path}\n".encode() for relative_path in relative_paths
    }
    for relative_path, payload in expected_payloads.items():
        (step_dir / relative_path).write_bytes(payload)

    outcome = _initialize_attempt_in_subprocess(step_dir)

    assert outcome["status"] == "returned"
    assert outcome["attempt_id"] != old_attempt_id
    assert unrelated_path.read_bytes() == b"unrelated root bytes"
    _assert_quarantined_payloads(step_dir, expected_payloads)
    _assert_no_in_progress_quarantine(step_dir)


@pytest.mark.parametrize(
    "additional_paths",
    [(), ("summary.json", "manifest.jsonl")],
    ids=("marker-only", "marker-with-canonical-pair"),
)
def test_initialize_attempt_cold_restart_refuses_complete_marker_without_mutation(
    tmp_path: Path,
    additional_paths: tuple[str, ...],
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    step_dir.mkdir()
    (step_dir / STEP_COMPLETE_MARKER).write_bytes(b"complete\n")
    for relative_path in additional_paths:
        (step_dir / relative_path).write_bytes(f"existing {relative_path}\n".encode())
    before = _step_tree_file_bytes(step_dir)

    outcome = _initialize_attempt_in_subprocess(step_dir)

    assert outcome["status"] == "raised"
    assert outcome["error_type"] == "FileExistsError"
    assert "existing step markers" in str(outcome["message"])
    assert _step_tree_file_bytes(step_dir) == before
    assert not _publication_quarantine_dirs(step_dir)
    assert not list(step_dir.glob("attempt_*"))


@pytest.mark.parametrize("failed_move_index", [0, 1], ids=("before-first-move", "after-first-move"))
def test_initialize_attempt_resumes_after_artifact_rename_interruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failed_move_index: int,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    old_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    expected_payloads = {
        "manifest.jsonl": b"old manifest bytes\n",
        "summary.json": b"old summary bytes\n",
    }
    for relative_path, payload in expected_payloads.items():
        (step_dir / relative_path).write_bytes(payload)
    original_rename = archive_module.os.rename
    artifact_move_count = 0

    def fail_selected_artifact_move(source: Path, destination: Path) -> None:
        nonlocal artifact_move_count
        source_path = Path(source)
        destination_path = Path(destination)
        is_artifact_move = (
            source_path.parent == step_dir
            and source_path.name in expected_payloads
            and destination_path.parent.name == archive_module._QUARANTINE_STAGING_NAME
        )
        if is_artifact_move:
            if artifact_move_count == failed_move_index:
                raise OSError(f"injected artifact rename interruption {failed_move_index}")
            artifact_move_count += 1
        original_rename(source, destination)

    with monkeypatch.context() as patcher:
        patcher.setattr(archive_module.os, "rename", fail_selected_artifact_move)
        with pytest.raises(OSError, match="injected artifact rename interruption"):
            initialize_attempt(step_dir, rank=0, attempt_id=None)

    assert {path.name for path in step_dir.glob("attempt_*")} == {f"attempt_{old_attempt_id}"}
    outcome = _initialize_attempt_in_subprocess(step_dir)
    assert outcome["status"] == "returned"
    _assert_quarantined_payloads(step_dir, expected_payloads)
    assert len(_publication_quarantine_dirs(step_dir)) == 1
    _assert_no_in_progress_quarantine(step_dir)


@pytest.mark.parametrize(
    "failure_phase",
    ["preparation-to-staging", "staging-to-final"],
)
def test_initialize_attempt_resumes_after_directory_rename_interruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_phase: str,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    old_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    expected_payloads = {"summary.json": b"old summary bytes\n"}
    (step_dir / "summary.json").write_bytes(expected_payloads["summary.json"])
    original_rename = archive_module.os.rename

    def fail_selected_directory_rename(source: Path, destination: Path) -> None:
        source_path = Path(source)
        destination_path = Path(destination)
        is_preparation_promotion = (
            source_path == step_dir / archive_module._QUARANTINE_PREPARATION_NAME
            and destination_path == step_dir / archive_module._QUARANTINE_STAGING_NAME
        )
        is_final_promotion = source_path == step_dir / archive_module._QUARANTINE_STAGING_NAME
        should_fail = (failure_phase == "preparation-to-staging" and is_preparation_promotion) or (
            failure_phase == "staging-to-final" and is_final_promotion
        )
        if should_fail:
            raise OSError(f"injected {failure_phase} rename interruption")
        original_rename(source, destination)

    with monkeypatch.context() as patcher:
        patcher.setattr(archive_module.os, "rename", fail_selected_directory_rename)
        with pytest.raises(OSError, match=f"injected {failure_phase} rename interruption"):
            initialize_attempt(step_dir, rank=0, attempt_id=None)

    assert {path.name for path in step_dir.glob("attempt_*")} == {f"attempt_{old_attempt_id}"}
    outcome = _initialize_attempt_in_subprocess(step_dir)
    assert outcome["status"] == "returned"
    _assert_quarantined_payloads(step_dir, expected_payloads)
    _assert_no_in_progress_quarantine(step_dir)


@pytest.mark.parametrize(
    "failure_phase",
    ["before-inventory-write", "inventory-file-fsync", "inventory-replace"],
)
def test_initialize_attempt_resumes_inventory_less_preparation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_phase: str,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    old_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    expected_payloads = {"summary.json": b"old summary bytes\n"}
    summary_path = step_dir / "summary.json"
    summary_path.write_bytes(expected_payloads["summary.json"])
    original_fsync = archive_module.os.fsync
    original_replace = archive_module.os.replace

    def fail_before_inventory_write(
        quarantine_dir: Path,
        inventory: PublicationQuarantineInventory,
    ) -> None:
        del quarantine_dir, inventory
        raise OSError("injected before-inventory-write interruption")

    def fail_inventory_file_fsync(file_descriptor: int) -> None:
        if stat.S_ISREG(os.fstat(file_descriptor).st_mode):
            raise OSError("injected inventory-file-fsync interruption")
        original_fsync(file_descriptor)

    def fail_inventory_replace(source: Path, destination: Path) -> None:
        if Path(destination).name == archive_module._QUARANTINE_INVENTORY_NAME:
            raise OSError("injected inventory-replace interruption")
        original_replace(source, destination)

    with monkeypatch.context() as patcher:
        if failure_phase == "before-inventory-write":
            patcher.setattr(
                archive_module,
                "_write_publication_quarantine_inventory",
                fail_before_inventory_write,
            )
        elif failure_phase == "inventory-file-fsync":
            patcher.setattr(archive_module.os, "fsync", fail_inventory_file_fsync)
        else:
            patcher.setattr(archive_module.os, "replace", fail_inventory_replace)
        with pytest.raises(OSError, match=f"injected {failure_phase} interruption"):
            initialize_attempt(step_dir, rank=0, attempt_id=None)

    preparation_dir = step_dir / archive_module._QUARANTINE_PREPARATION_NAME
    assert preparation_dir.is_dir()
    assert not list(preparation_dir.iterdir())
    assert summary_path.read_bytes() == expected_payloads["summary.json"]
    assert {path.name for path in step_dir.glob("attempt_*")} == {f"attempt_{old_attempt_id}"}
    outcome = _initialize_attempt_in_subprocess(step_dir)
    assert outcome["status"] == "returned"
    _assert_quarantined_payloads(step_dir, expected_payloads)
    _assert_no_in_progress_quarantine(step_dir)


def test_initialize_attempt_cold_restart_ignores_preserved_external_inventory_temporary(
    tmp_path: Path,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    old_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    expected_payloads = {"summary.json": b"old summary bytes\n"}
    (step_dir / "summary.json").write_bytes(expected_payloads["summary.json"])
    pending_name = (
        f".{archive_module._QUARANTINE_PREPARATION_NAME}."
        f"{archive_module._QUARANTINE_INVENTORY_NAME}.rank_00.deadbeef.pending"
    )
    pending_path = step_dir / pending_name
    killed_process = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os,sys; from pathlib import Path; "
                "step=Path(sys.argv[1]); (step/sys.argv[2]).mkdir(); "
                "(step/sys.argv[3]).write_bytes(b'partial preserved inventory bytes'); os._exit(73)"
            ),
            step_dir.as_posix(),
            archive_module._QUARANTINE_PREPARATION_NAME,
            pending_name,
        ],
        check=False,
    )
    assert killed_process.returncode == 73
    assert pending_path.read_bytes() == b"partial preserved inventory bytes"

    outcome = _initialize_attempt_in_subprocess(step_dir)

    assert outcome["status"] == "returned"
    assert outcome["attempt_id"] != old_attempt_id
    assert pending_path.read_bytes() == b"partial preserved inventory bytes"
    _assert_quarantined_payloads(step_dir, expected_payloads)
    _assert_no_in_progress_quarantine(step_dir)


@pytest.mark.parametrize("empty", [False, True], ids=("inventoried", "empty"))
def test_initialize_attempt_cold_restart_resumes_exactly_one_durable_preparation_tmp(
    tmp_path: Path,
    empty: bool,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    old_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    expected_payloads = {"summary.json": b"old summary bytes\n"}
    (step_dir / "summary.json").write_bytes(expected_payloads["summary.json"])
    preparation_dir = _create_durable_preparation_directory(step_dir, ("summary.json",), empty=empty)
    preparation_name = preparation_dir.name

    outcome = _initialize_attempt_in_subprocess(step_dir)

    assert outcome["status"] == "returned"
    assert outcome["attempt_id"] != old_attempt_id
    assert not (step_dir / preparation_name).exists()
    _assert_quarantined_payloads(step_dir, expected_payloads)
    _assert_no_in_progress_quarantine(step_dir)


def test_initialize_attempt_cold_restart_rejects_malformed_durable_preparation_without_mutation(
    tmp_path: Path,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    old_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    (step_dir / "summary.json").write_bytes(b"old summary bytes\n")
    malformed_path = step_dir / f".incomplete_publication_bad-id.{uuid.uuid4().hex}.tmp"
    malformed_path.mkdir()
    before_files = _step_tree_file_bytes(step_dir)
    before_entries = sorted(path.relative_to(step_dir).as_posix() for path in step_dir.rglob("*"))

    outcome = _initialize_attempt_in_subprocess(step_dir)

    assert outcome["status"] == "raised"
    assert outcome["error_type"] == "ValueError"
    assert "Malformed durable publication preparation" in str(outcome["message"])
    assert _step_tree_file_bytes(step_dir) == before_files
    assert sorted(path.relative_to(step_dir).as_posix() for path in step_dir.rglob("*")) == before_entries
    assert {path.name for path in step_dir.glob("attempt_*")} == {f"attempt_{old_attempt_id}"}


def test_initialize_attempt_cold_restart_rejects_multiple_durable_preparations_without_mutation(
    tmp_path: Path,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    old_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    (step_dir / "summary.json").write_bytes(b"old summary bytes\n")
    _create_durable_preparation_directory(step_dir, ("summary.json",))
    _create_durable_preparation_directory(step_dir, ("summary.json",))
    before = _step_tree_file_bytes(step_dir)

    outcome = _initialize_attempt_in_subprocess(step_dir)

    assert outcome["status"] == "raised"
    assert outcome["error_type"] == "FileExistsError"
    assert "Multiple durable publication preparation directories" in str(outcome["message"])
    assert _step_tree_file_bytes(step_dir) == before
    assert {path.name for path in step_dir.glob("attempt_*")} == {f"attempt_{old_attempt_id}"}


@pytest.mark.parametrize(
    "conflicting_name",
    [
        archive_module._QUARANTINE_PREPARATION_NAME,
        archive_module._QUARANTINE_STAGING_NAME,
    ],
    ids=("fixed-preparation", "staging"),
)
def test_initialize_attempt_cold_restart_rejects_ambiguous_durable_preparation_state(
    tmp_path: Path,
    conflicting_name: str,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    old_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    (step_dir / "summary.json").write_bytes(b"old summary bytes\n")
    _create_durable_preparation_directory(step_dir, ("summary.json",))
    (step_dir / conflicting_name).mkdir()
    before = _step_tree_file_bytes(step_dir)

    outcome = _initialize_attempt_in_subprocess(step_dir)

    assert outcome["status"] == "raised"
    assert outcome["error_type"] == "FileExistsError"
    assert "conflicts with active quarantine state" in str(outcome["message"])
    assert _step_tree_file_bytes(step_dir) == before
    assert {path.name for path in step_dir.glob("attempt_*")} == {f"attempt_{old_attempt_id}"}


def test_initialize_attempt_cold_restart_rejects_durable_preparation_final_collision(
    tmp_path: Path,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    old_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    (step_dir / "summary.json").write_bytes(b"old summary bytes\n")
    preparation_dir = _create_durable_preparation_directory(step_dir, ("summary.json",))
    inventory = _load_quarantine_inventory(preparation_dir)
    final_path = step_dir / f"incomplete_publication_{inventory.quarantine_id}"
    final_path.mkdir()
    before = _step_tree_file_bytes(step_dir)

    outcome = _initialize_attempt_in_subprocess(step_dir)

    assert outcome["status"] == "raised"
    assert outcome["error_type"] == "FileExistsError"
    assert "final destination already exists" in str(outcome["message"])
    assert _step_tree_file_bytes(step_dir) == before
    assert preparation_dir.is_dir()
    assert {path.name for path in step_dir.glob("attempt_*")} == {f"attempt_{old_attempt_id}"}


def test_concurrent_rank_zero_initialization_contender_fails_without_mutation(
    tmp_path: Path,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    old_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    expected_payloads = {"summary.json": b"old summary bytes\n"}
    (step_dir / "summary.json").write_bytes(expected_payloads["summary.json"])
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[3])
    holder_script = """
import sys
from pathlib import Path
from hsg_diagnostics.storage_and_upload.archive import _rank_zero_initialization_claim

with _rank_zero_initialization_claim(Path(sys.argv[1])):
    print("locked", flush=True)
    sys.stdin.read(1)
"""
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_script, step_dir.as_posix()],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=environment,
    )
    if holder.stdout is None or holder.stdin is None:
        raise RuntimeError("Lock-holder subprocess pipes were not created")
    assert holder.stdout.readline().strip() == "locked"
    before = _step_tree_file_bytes(step_dir)

    contender_outcome = _initialize_attempt_in_subprocess(step_dir)

    assert contender_outcome["status"] == "raised"
    assert contender_outcome["error_type"] == "FileExistsError"
    assert "Another rank-0 attempt initialization is in progress" in str(contender_outcome["message"])
    assert _step_tree_file_bytes(step_dir) == before
    holder.stdin.write("x")
    holder.stdin.flush()
    holder.stdin.close()
    assert holder.wait(timeout=10) == 0

    winner_outcome = _initialize_attempt_in_subprocess(step_dir)
    assert winner_outcome["status"] == "returned"
    _assert_quarantined_payloads(step_dir, expected_payloads)
    _assert_no_in_progress_quarantine(step_dir)
    attempt_directories = {path.name for path in step_dir.glob("attempt_*") if path.is_dir()}
    assert attempt_directories == {
        f"attempt_{old_attempt_id}",
        f"attempt_{winner_outcome['attempt_id']}",
    }


def test_rank_zero_initialization_claim_releases_on_process_death(
    tmp_path: Path,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    step_dir.mkdir()
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[3])
    killed_holder = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os,sys; from pathlib import Path; "
                "from hsg_diagnostics.storage_and_upload.archive import _rank_zero_initialization_claim; "
                "claim=_rank_zero_initialization_claim(Path(sys.argv[1])); claim.__enter__(); os._exit(73)"
            ),
            step_dir.as_posix(),
        ],
        check=False,
        env=environment,
    )
    assert killed_holder.returncode == 73

    outcome = _initialize_attempt_in_subprocess(step_dir)

    assert outcome["status"] == "returned"
    attempt_id = outcome["attempt_id"]
    assert isinstance(attempt_id, str)
    assert {path.name for path in step_dir.glob("attempt_*")} == {f"attempt_{attempt_id}"}


@pytest.mark.parametrize(
    "failure_phase",
    ["inventory", "staging-published", "quarantine", "post-move-step", "final-step"],
)
def test_initialize_attempt_resumes_after_directory_fsync_interruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_phase: str,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    old_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    expected_payloads = {"summary.json": b"old summary bytes\n"}
    summary_path = step_dir / "summary.json"
    summary_path.write_bytes(expected_payloads["summary.json"])
    original_fsync_directory = archive_module._fsync_directory

    def fail_selected_directory_fsync(path: Path) -> None:
        is_preparation = path == step_dir / archive_module._QUARANTINE_PREPARATION_NAME
        staging_dir = step_dir / archive_module._QUARANTINE_STAGING_NAME
        is_staging = path == staging_dir
        is_step = path == step_dir
        has_completed_quarantine = bool(_publication_quarantine_dirs(step_dir))
        should_fail = (
            (failure_phase == "inventory" and is_preparation)
            or (failure_phase == "staging-published" and is_step and summary_path.exists() and staging_dir.exists())
            or (failure_phase == "quarantine" and is_staging and not summary_path.exists())
            or (failure_phase == "post-move-step" and is_step and not summary_path.exists() and staging_dir.exists())
            or (failure_phase == "final-step" and is_step and not staging_dir.exists() and has_completed_quarantine)
        )
        if should_fail:
            raise OSError(f"injected {failure_phase} fsync interruption")
        original_fsync_directory(path)

    with monkeypatch.context() as patcher:
        patcher.setattr(archive_module, "_fsync_directory", fail_selected_directory_fsync)
        with pytest.raises(OSError, match=f"injected {failure_phase} fsync interruption"):
            initialize_attempt(step_dir, rank=0, attempt_id=None)

    assert {path.name for path in step_dir.glob("attempt_*")} == {f"attempt_{old_attempt_id}"}
    outcome = _initialize_attempt_in_subprocess(step_dir)
    assert outcome["status"] == "returned"
    _assert_quarantined_payloads(step_dir, expected_payloads)
    _assert_no_in_progress_quarantine(step_dir)


@pytest.mark.parametrize(
    "mutation",
    ["noncanonical", "extra", "bad-size", "duplicate", "reordered", "unknown-path"],
)
def test_initialize_attempt_rejects_corrupt_quarantine_inventory(
    tmp_path: Path,
    mutation: str,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    old_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    for relative_path in ("manifest.jsonl", "summary.json"):
        (step_dir / relative_path).write_bytes(f"old {relative_path}\n".encode())
    artifact_paths = archive_module._present_incomplete_publication_paths(step_dir)
    archive_module._stage_publication_quarantine(step_dir, 0, artifact_paths)
    archive_module._resume_prepared_publication_quarantine(step_dir, 0)
    staging_dir = step_dir / archive_module._QUARANTINE_STAGING_NAME
    inventory_path = staging_dir / "inventory.json"
    payload = json.loads(inventory_path.read_text(encoding="utf-8"))
    if mutation == "noncanonical":
        inventory_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        if mutation == "extra":
            payload["unexpected"] = True
        elif mutation == "bad-size":
            payload["artifacts"][0]["size_bytes"] += 1
        elif mutation == "duplicate":
            payload["artifacts"] = [payload["artifacts"][0], payload["artifacts"][0]]
        elif mutation == "reordered":
            payload["artifacts"].reverse()
        elif mutation == "unknown-path":
            payload["artifacts"][0]["relative_path"] = "unknown.json"
        inventory_path.write_text(
            json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )

    with pytest.raises(ValueError):
        initialize_attempt(step_dir, rank=0, attempt_id=None)

    assert {path.name for path in step_dir.glob("attempt_*")} == {f"attempt_{old_attempt_id}"}
    assert (step_dir / "manifest.jsonl").is_file()
    assert (step_dir / "summary.json").is_file()


@pytest.mark.parametrize("state", ["both", "neither"])
def test_initialize_attempt_rejects_ambiguous_quarantine_source_destination_state(
    tmp_path: Path,
    state: str,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    old_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    summary_path = step_dir / "summary.json"
    summary_path.write_bytes(b"old summary bytes\n")
    artifact_paths = archive_module._present_incomplete_publication_paths(step_dir)
    archive_module._stage_publication_quarantine(step_dir, 0, artifact_paths)
    archive_module._resume_prepared_publication_quarantine(step_dir, 0)
    staging_dir = step_dir / archive_module._QUARANTINE_STAGING_NAME
    if state == "both":
        (staging_dir / "summary.json").write_bytes(summary_path.read_bytes())
    else:
        summary_path.rename(tmp_path / "preserved_outside_quarantine_summary.json")

    with pytest.raises(FileExistsError, match="exactly one source or destination"):
        initialize_attempt(step_dir, rank=0, attempt_id=None)

    assert {path.name for path in step_dir.glob("attempt_*")} == {f"attempt_{old_attempt_id}"}


def test_initialize_attempt_validates_multiple_completed_quarantines_before_new_recovery(
    tmp_path: Path,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    first_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    summary_payload = b"first old summary bytes\n"
    (step_dir / "summary.json").write_bytes(summary_payload)
    first_outcome = _initialize_attempt_in_subprocess(step_dir)
    assert first_outcome["status"] == "returned"
    manifest_payload = b"second old manifest bytes\n"
    (step_dir / "manifest.jsonl").write_bytes(manifest_payload)

    second_outcome = _initialize_attempt_in_subprocess(step_dir)

    assert second_outcome["status"] == "returned"
    assert len(_publication_quarantine_dirs(step_dir)) == 2
    _assert_quarantined_payloads(
        step_dir,
        {"summary.json": summary_payload, "manifest.jsonl": manifest_payload},
    )
    _assert_no_in_progress_quarantine(step_dir)
    attempt_directories = {path.name for path in step_dir.glob("attempt_*") if path.is_dir()}
    assert attempt_directories == {
        f"attempt_{first_attempt_id}",
        f"attempt_{first_outcome['attempt_id']}",
        f"attempt_{second_outcome['attempt_id']}",
    }


def test_cold_restart_recovery_allows_end_to_end_fresh_publication(
    tmp_path: Path,
) -> None:
    gradients_root = tmp_path / "gradients"
    step_dir = gradients_root / step_dir_name(0)
    old_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    old_attempt_dir = step_dir / f"attempt_{old_attempt_id}"
    old_sentinel = old_attempt_dir / "preserved.sentinel"
    old_sentinel.write_bytes(b"preserve old attempt bytes")
    old_publication_payloads = {
        relative_path: f"old publication bytes for {relative_path}\n".encode()
        for relative_path in (
            "manifest.jsonl",
            "summary.json",
            *DERIVED_ARTIFACT_RELATIVE_PATHS,
        )
    }
    for relative_path, payload in old_publication_payloads.items():
        (step_dir / relative_path).write_bytes(payload)

    outcome = _initialize_attempt_in_subprocess(step_dir)
    assert outcome["status"] == "returned"
    attempt_id = outcome["attempt_id"]
    assert isinstance(attempt_id, str)
    for rank in range(1, WORLD_SIZE):
        initialize_attempt(step_dir, rank=rank, attempt_id=attempt_id)
    schema = build_parameter_schema(TinyLoraModel())
    archives = [StepArchive(gradients_root, 0, attempt_id, rank, schema) for rank in range(WORLD_SIZE)]
    for archive in archives:
        _write_rank_shards(archive)
    gathered_rows = [archive.rank_manifest_rows() for archive in archives]
    derived_artifacts = _write_canonical_test_derived_artifacts(step_dir)
    telemetry_artifacts, telemetry_timings = _write_micro_batch_telemetry(
        step_dir / f"attempt_{attempt_id}",
        attempt_id=attempt_id,
    )
    summary = _step_summary(attempt_id).model_copy(
        update={
            "derived_artifacts": derived_artifacts,
            "micro_batch_telemetry_artifacts": telemetry_artifacts,
            "phase_timings_seconds": {"archive": 1.5, **telemetry_timings},
        }
    )

    write_canonical_manifest(step_dir, attempt_id, gathered_rows, summary)

    _assert_quarantined_payloads(step_dir, old_publication_payloads)
    _assert_no_in_progress_quarantine(step_dir)
    assert old_sentinel.read_bytes() == b"preserve old attempt bytes"
    assert (step_dir / STEP_COMPLETE_MARKER).read_text(encoding="utf-8") == "complete\n"
    assert [path.name for path in step_dir.glob("*.flag")] == [STEP_COMPLETE_MARKER]
    written_summary = archive_module.StepSummary.model_validate_json((step_dir / "summary.json").read_bytes())
    assert written_summary.attempt_id == attempt_id
    assert len((step_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()) == (
        TRAIN_ROWS_PER_STEP * 2 + READOUT_ROWS_PER_STEP
    )
    attempt_directories = {path.name for path in step_dir.glob("attempt_*") if path.is_dir()}
    assert attempt_directories == {f"attempt_{old_attempt_id}", f"attempt_{attempt_id}"}


@pytest.mark.parametrize("marker_name", [STEP_COMPLETE_MARKER, "failed.flag"])
def test_canonical_publication_rejects_existing_step_marker(tmp_path: Path, marker_name: str) -> None:
    step_dir = tmp_path / step_dir_name(0)
    step_dir.mkdir()
    marker_path = step_dir / marker_name
    marker_path.write_text("conflict\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="existing step markers"):
        write_canonical_manifest(
            step_dir,
            "20260714T120000_deadbeef",
            [],
            _step_summary("20260714T120000_deadbeef"),
        )

    assert marker_path.read_text(encoding="utf-8") == "conflict\n"
    assert not (step_dir / "manifest.jsonl").exists()
    assert not (step_dir / "summary.json").exists()
    assert not list(step_dir.glob("*.tmp"))


def test_parameter_metadata_publication_is_idempotent_and_rejects_schema_disagreement(
    tmp_path: Path,
) -> None:
    step_dir = tmp_path / step_dir_name(0)
    attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    attempt_dir = step_dir / f"attempt_{attempt_id}"
    schema = _single_parameter_schema()

    publish_parameter_metadata(attempt_dir, schema)
    metadata_path = attempt_dir / "parameters.json"
    canonical_bytes = metadata_path.read_bytes()
    publish_parameter_metadata(attempt_dir, schema)
    assert metadata_path.read_bytes() == canonical_bytes

    divergent_schema = ParameterSchema(
        parameters=[
            ParameterEntry(
                parameter_name="layer.lora_B",
                layer_name="layer",
                shape=[2],
                numel=2,
                offset=0,
            )
        ],
        total_numel=2,
        dtype="bfloat16",
        format=ARCHIVE_FORMAT,
    )
    with pytest.raises(ValueError, match="disagrees with rank-0 schema"):
        publish_parameter_metadata(attempt_dir, divergent_schema)
    assert metadata_path.read_bytes() == canonical_bytes


def test_mmap_shard_capture_preserves_archive_bytes_and_survives_unlink(
    tmp_path: Path,
) -> None:
    gradients_root = tmp_path / "gradients"
    step_dir = gradients_root / step_dir_name(0)
    attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    schema = _single_parameter_schema()
    archive = StepArchive(gradients_root, 0, attempt_id, 0, schema)
    gradient = torch.tensor([1.25, -2.5], dtype=torch.bfloat16)

    with archive.capture_mmap_shards(
        population=POPULATION_READOUT,
        gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
    ) as capture:
        with (
            pytest.raises(RuntimeError, match="nested mmap"),
            archive.capture_mmap_shards(
                population=POPULATION_READOUT,
                gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
            ),
        ):
            pass
        gradient_path = archive.write_shard(
            gradient,
            _pending_row(
                attempt_id,
                rank=0,
                population=POPULATION_READOUT,
                gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
                sequence_index=0,
            ),
        )
        canonical_bytes = gradient_path.read_bytes()
        mapped_rows = capture.ordered_rows([0])
        mapped_row_reference = weakref.ref(mapped_rows[0])
        assert mapped_rows[0].dtype == torch.bfloat16
        assert mapped_rows[0].untyped_storage().nbytes() == gradient.numel() * gradient.element_size()
        assert torch.equal(mapped_rows[0], gradient)
        assert gradient_path.read_bytes() == canonical_bytes
        gradient_path.unlink()
        assert torch.equal(mapped_rows[0], gradient)
    assert capture.closed
    with pytest.raises(RuntimeError, match="closed mmap"):
        capture.ordered_rows([0])
    del mapped_rows
    gc.collect()
    assert mapped_row_reference() is None


def test_rank_safe_archive_transaction_and_bf16_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gradients_root = tmp_path / "gradients"
    step_dir = gradients_root / step_dir_name(0)
    old_attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    old_attempt_dir = step_dir / f"attempt_{old_attempt_id}"
    old_sentinel = old_attempt_dir / "partial_shard.sentinel"
    old_sentinel.write_text("preserve", encoding="utf-8")
    malformed_attempt_dir = step_dir / f"attempt_attempt_{old_attempt_id}"
    malformed_attempt_dir.mkdir()
    with pytest.raises(ValueError, match="Malformed gradient attempt directory basename"):
        initialize_attempt(step_dir, rank=0, attempt_id=None)
    malformed_attempt_dir.rename(tmp_path / malformed_attempt_dir.name)
    attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    attempt_dir = step_dir / f"attempt_{attempt_id}"

    assert {path.name for path in attempt_dir.iterdir() if path.is_dir()} == {"rank_00"}
    with pytest.raises(ValueError, match="Rank 0 must pass attempt_id=None"):
        initialize_attempt(step_dir, rank=0, attempt_id=attempt_id)
    with pytest.raises(ValueError, match="Nonzero ranks must receive"):
        initialize_attempt(step_dir, rank=1, attempt_id=None)
    with pytest.raises(ValueError, match="Invalid gradient archive attempt ID"):
        initialize_attempt(step_dir, rank=1, attempt_id=f"attempt_{attempt_id}")
    with pytest.raises(FileNotFoundError, match="Rank 0 has not created the resolved attempt directory"):
        initialize_attempt(step_dir, rank=1, attempt_id="19990101T000000_cafebabe")
    assert initialize_attempt(step_dir, rank=2, attempt_id=attempt_id) == attempt_id
    assert {path.name for path in attempt_dir.iterdir() if path.is_dir()} == {
        "rank_00",
        "rank_02",
    }
    assert initialize_attempt(step_dir, rank=1, attempt_id=attempt_id) == attempt_id
    assert initialize_attempt(step_dir, rank=3, attempt_id=attempt_id) == attempt_id
    attempt_metadata = json.loads((attempt_dir / "attempt_metadata.json").read_text(encoding="utf-8"))
    assert attempt_metadata["ignored_attempts"] == [{"attempt_id": old_attempt_id, "reason": "incomplete_attempt"}]
    assert old_sentinel.read_text(encoding="utf-8") == "preserve"

    schema = build_parameter_schema(TinyLoraModel())
    with pytest.raises(ValueError, match="Invalid gradient archive attempt ID"):
        StepArchive(gradients_root, 0, f"attempt_{attempt_id}", 0, schema)
    archives = [StepArchive(gradients_root, 0, attempt_id, 0, schema)]
    archives.extend(StepArchive(gradients_root, 0, attempt_id, rank, schema) for rank in range(1, WORLD_SIZE))
    with pytest.raises(ValueError, match="belongs to rank 1, not rank 0"):
        archives[0].write_shard(
            torch.zeros(schema.total_numel),
            _pending_row(
                attempt_id,
                rank=0,
                population=POPULATION_TRAIN,
                gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
                sequence_index=TRAIN_ROWS_PER_RANK,
            ),
        )
    with pytest.raises(ValueError, match="belongs to rank 1, not rank 0"):
        archives[0].write_shard(
            torch.zeros(schema.total_numel),
            _pending_row(
                attempt_id,
                rank=0,
                population=POPULATION_READOUT,
                gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
                sequence_index=READOUT_ROWS_PER_STEP // WORLD_SIZE,
            ),
        )
    with ThreadPoolExecutor(max_workers=WORLD_SIZE) as executor:
        list(executor.map(_write_rank_shards, archives))

    gathered_rows = [archive.rank_manifest_rows() for archive in archives]
    all_rows = [row for rank_rows in gathered_rows for row in rank_rows]
    assert len(all_rows) == TRAIN_ROWS_PER_STEP * 2 + READOUT_ROWS_PER_STEP
    assert len({row.gradient_relative_path for row in all_rows}) == TRAIN_ROWS_PER_STEP * 2 + READOUT_ROWS_PER_STEP
    assert not list(step_dir.rglob("*.tmp"))
    assert {path.relative_to(attempt_dir).as_posix() for path in attempt_dir.rglob("gradient_*.pt")} == {
        row.gradient_relative_path for row in all_rows
    }
    assert all(not row.gradient_relative_path.startswith("attempt_") for row in all_rows)

    telemetry_artifacts, telemetry_timings = _write_micro_batch_telemetry(
        attempt_dir,
        attempt_id=attempt_id,
    )
    summary = _step_summary(attempt_id).model_copy(
        update={
            "micro_batch_telemetry_artifacts": telemetry_artifacts,
            "phase_timings_seconds": {"archive": 1.5, **telemetry_timings},
        }
    )
    incomplete_rows = [list(rank_rows) for rank_rows in gathered_rows]
    omitted_row = incomplete_rows[3].pop()
    omitted_path = attempt_dir / omitted_row.gradient_relative_path
    parked_omitted_path = tmp_path / "parked_omitted_shard.pt"
    omitted_path.rename(parked_omitted_path)
    with pytest.raises(ValueError, match="sequence indices are incomplete"):
        write_canonical_manifest(step_dir, attempt_id, incomplete_rows, summary)
    parked_omitted_path.rename(omitted_path)
    assert not (step_dir / "manifest.jsonl").exists()
    assert not (step_dir / "summary.json").exists()
    assert not (step_dir / STEP_COMPLETE_MARKER).exists()

    attempt_prefixed_row = gathered_rows[0][0]
    gathered_rows[0][0] = attempt_prefixed_row.model_copy(
        update={"gradient_relative_path": f"attempt_{attempt_id}/{attempt_prefixed_row.gradient_relative_path}"}
    )
    with pytest.raises(ValueError, match="Canonical row path does not match"):
        write_canonical_manifest(step_dir, attempt_id, gathered_rows, summary)
    gathered_rows[0][0] = attempt_prefixed_row

    orphan_path = attempt_dir / "rank_00" / "score_function" / "train" / "gradient_orphan.pt"
    torch.save(torch.zeros(schema.total_numel, dtype=torch.bfloat16), orphan_path)
    with pytest.raises(ValueError, match="Recursive active-attempt shard enumeration"):
        write_canonical_manifest(step_dir, attempt_id, gathered_rows, summary)
    orphan_path.rename(tmp_path / "orphan_outside_active_attempt.pt")

    original_write_temporary_text = archive_module._write_temporary_text

    def fail_manifest_temporary_write(path: Path, text: str, owner: str) -> Path:
        if path.name == "manifest.jsonl":
            raise OSError("injected manifest temporary write failure")
        return original_write_temporary_text(path, text, owner)

    with monkeypatch.context() as patcher:
        patcher.setattr(archive_module, "_write_temporary_text", fail_manifest_temporary_write)
        with pytest.raises(OSError, match="injected manifest temporary write failure"):
            write_canonical_manifest(step_dir, attempt_id, gathered_rows, summary)
    assert not (step_dir / "manifest.jsonl").exists()
    assert not (step_dir / "summary.json").exists()
    assert not (step_dir / STEP_COMPLETE_MARKER).exists()
    assert not list(step_dir.rglob("*.tmp"))

    publication_events: list[tuple[str, str]] = []
    original_fsync = archive_module.os.fsync
    original_replace = archive_module.os.replace
    original_link = archive_module.os.link

    def descriptor_kind(file_descriptor: int) -> str:
        return "directory" if stat.S_ISDIR(os.fstat(file_descriptor).st_mode) else "file"

    def record_fsync(file_descriptor: int) -> None:
        publication_events.append(("fsync", descriptor_kind(file_descriptor)))
        original_fsync(file_descriptor)

    def record_replace_and_fail_manifest(source: Path, destination: Path) -> None:
        publication_events.append(("replace", Path(destination).name))
        if Path(destination).name == "manifest.jsonl":
            raise OSError("injected manifest replace failure")
        original_replace(source, destination)

    with monkeypatch.context() as patcher:
        patcher.setattr(archive_module.os, "fsync", record_fsync)
        patcher.setattr(archive_module.os, "replace", record_replace_and_fail_manifest)
        with pytest.raises(OSError, match="injected manifest replace failure"):
            write_canonical_manifest(step_dir, attempt_id, gathered_rows, summary)
    assert publication_events == [
        ("fsync", "file"),
        ("fsync", "file"),
        ("replace", "summary.json"),
        ("replace", "manifest.jsonl"),
    ]
    assert not (step_dir / "manifest.jsonl").exists()
    assert (step_dir / "summary.json").is_file()
    assert not (step_dir / STEP_COMPLETE_MARKER).exists()
    assert not list(step_dir.rglob("*.tmp"))
    canonical_summary_bytes = (step_dir / "summary.json").read_bytes()

    (step_dir / "summary.json").write_text("mismatched summary-only retry payload\n", encoding="utf-8")
    mismatched_summary_bytes = (step_dir / "summary.json").read_bytes()
    with pytest.raises(FileExistsError, match="disagrees with retry payload"):
        write_canonical_manifest(step_dir, attempt_id, gathered_rows, summary)
    assert (step_dir / "summary.json").read_bytes() == mismatched_summary_bytes
    assert not (step_dir / "manifest.jsonl").exists()
    assert not (step_dir / STEP_COMPLETE_MARKER).exists()
    assert not list(step_dir.rglob("*.tmp"))
    (step_dir / "summary.json").write_bytes(canonical_summary_bytes)

    publication_events.clear()

    def record_fsync_and_fail_directory(file_descriptor: int) -> None:
        kind = descriptor_kind(file_descriptor)
        publication_events.append(("fsync", kind))
        if kind == "directory":
            raise OSError("injected directory fsync failure")
        original_fsync(file_descriptor)

    def record_replace(source: Path, destination: Path) -> None:
        publication_events.append(("replace", Path(destination).name))
        original_replace(source, destination)

    with monkeypatch.context() as patcher:
        patcher.setattr(archive_module.os, "fsync", record_fsync_and_fail_directory)
        patcher.setattr(archive_module.os, "replace", record_replace)
        with pytest.raises(OSError, match="injected directory fsync failure"):
            write_canonical_manifest(step_dir, attempt_id, gathered_rows, summary)
    assert publication_events == [
        ("fsync", "file"),
        ("replace", "manifest.jsonl"),
        ("fsync", "directory"),
    ]
    assert (step_dir / "summary.json").read_bytes() == canonical_summary_bytes
    assert (step_dir / "manifest.jsonl").is_file()
    assert not (step_dir / STEP_COMPLETE_MARKER).exists()
    assert not list(step_dir.rglob("*.tmp"))
    canonical_manifest_bytes = (step_dir / "manifest.jsonl").read_bytes()

    (step_dir / "summary.json").unlink()
    (step_dir / "manifest.jsonl").write_text("mismatched manifest-only retry payload\n", encoding="utf-8")
    mismatched_manifest_bytes = (step_dir / "manifest.jsonl").read_bytes()
    with pytest.raises(FileExistsError, match="disagrees with retry payload"):
        write_canonical_manifest(step_dir, attempt_id, gathered_rows, summary)
    assert (step_dir / "manifest.jsonl").read_bytes() == mismatched_manifest_bytes
    assert not (step_dir / "summary.json").exists()
    assert not (step_dir / STEP_COMPLETE_MARKER).exists()
    assert not list(step_dir.rglob("*.tmp"))
    (step_dir / "manifest.jsonl").write_bytes(canonical_manifest_bytes)

    publication_events.clear()

    def record_link_and_fail(_source: Path, destination: Path) -> None:
        publication_events.append(("link", Path(destination).name))
        raise OSError("injected marker link failure")

    with monkeypatch.context() as patcher:
        patcher.setattr(archive_module.os, "fsync", record_fsync)
        patcher.setattr(archive_module.os, "replace", record_replace)
        patcher.setattr(archive_module.os, "link", record_link_and_fail)
        with pytest.raises(OSError, match="injected marker link failure"):
            write_canonical_manifest(step_dir, attempt_id, gathered_rows, summary)
    assert publication_events == [
        ("fsync", "file"),
        ("replace", "summary.json"),
        ("fsync", "directory"),
        ("fsync", "file"),
        ("link", STEP_COMPLETE_MARKER),
    ]
    assert (step_dir / "manifest.jsonl").read_bytes() == canonical_manifest_bytes
    assert (step_dir / "summary.json").read_bytes() == canonical_summary_bytes
    assert not (step_dir / STEP_COMPLETE_MARKER).exists()
    assert not list(step_dir.rglob("*.tmp"))

    (step_dir / "summary.json").write_text("mismatched retry payload\n", encoding="utf-8")
    mismatched_summary_bytes = (step_dir / "summary.json").read_bytes()
    manifest_bytes_before_mismatch_retry = (step_dir / "manifest.jsonl").read_bytes()
    with pytest.raises(FileExistsError, match="disagrees with retry payload"):
        write_canonical_manifest(step_dir, attempt_id, gathered_rows, summary)
    assert (step_dir / "summary.json").read_bytes() == mismatched_summary_bytes
    assert (step_dir / "manifest.jsonl").read_bytes() == manifest_bytes_before_mismatch_retry
    assert not (step_dir / STEP_COMPLETE_MARKER).exists()
    assert not list(step_dir.rglob("*.tmp"))
    (step_dir / "summary.json").write_bytes(canonical_summary_bytes)

    publication_events.clear()

    def record_link(source: Path, destination: Path) -> None:
        publication_events.append(("link", Path(destination).name))
        original_link(source, destination)

    with monkeypatch.context() as patcher:
        patcher.setattr(archive_module.os, "fsync", record_fsync)
        patcher.setattr(archive_module.os, "link", record_link)
        write_canonical_manifest(step_dir, attempt_id, gathered_rows, summary)

    assert publication_events == [
        ("fsync", "directory"),
        ("fsync", "file"),
        ("link", STEP_COMPLETE_MARKER),
        ("fsync", "directory"),
    ]
    marker_path = step_dir / STEP_COMPLETE_MARKER
    assert marker_path.read_text(encoding="utf-8") == "complete\n"
    assert [path.name for path in step_dir.glob("*.flag")] == [STEP_COMPLETE_MARKER]
    assert not list(step_dir.rglob("*.tmp"))
    with pytest.raises(FileExistsError, match="existing step markers"):
        write_canonical_manifest(step_dir, attempt_id, gathered_rows, summary)
    assert [path.name for path in step_dir.glob("*.flag")] == [STEP_COMPLETE_MARKER]

    manifest_rows = [json.loads(line) for line in (step_dir / "manifest.jsonl").read_text().splitlines()]
    assert len(manifest_rows) == TRAIN_ROWS_PER_STEP * 2 + READOUT_ROWS_PER_STEP
    assert {row["gradient_relative_path"] for row in manifest_rows} == {
        row.gradient_relative_path for rank_rows in gathered_rows for row in rank_rows
    }
    assert all("world_size" not in row for row in manifest_rows if row["gradient_kind"] == "score_function")
    written_summary = json.loads((step_dir / "summary.json").read_text(encoding="utf-8"))
    assert written_summary["attempt_id"] == attempt_id
    assert "kl_raw_sgd_projection" not in written_summary
    for label in STANDING_LABELS:
        assert written_summary["terms"][label]["s_t"] is None
        assert written_summary["legacy_terms"][label]["s_t_mask_zeroed_raw"] is None
        assert written_summary["terms"][label]["b_z"] is None
        assert written_summary["terms"][label]["proxy_p_batch"] is None
        assert written_summary["terms"][label]["proxy_p_readout"] is None

    parameters = json.loads((attempt_dir / "parameters.json").read_text(encoding="utf-8"))
    assert parameters == {
        "gradient_format": ARCHIVE_FORMAT,
        "parameters": [
            {
                "parameter_name": "block.lora_B",
                "layer_name": "block",
                "shape": [3, 2],
                "numel": 6,
                "offset": 0,
            },
            {
                "parameter_name": "block.lora_A",
                "layer_name": "block",
                "shape": [2, 4],
                "numel": 8,
                "offset": 6,
            },
        ],
    }
    first_shard = attempt_dir / (
        Path("rank_00") / GRADIENT_KIND_REALIZED_LOSS / POPULATION_TRAIN / "gradient_000000.pt"
    )
    stored_flat = torch.load(first_shard, map_location="cpu", weights_only=True)
    assert stored_flat.dtype == torch.bfloat16
    assert stored_flat.device.type == "cpu"
    assert stored_flat.ndim == 1
    assert stored_flat.is_contiguous()
    assert torch.equal(
        stored_flat,
        torch.arange(schema.total_numel, dtype=torch.float32).to(torch.bfloat16),
    )
    restored = unflatten(stored_flat, schema)
    assert list(restored["block.lora_A"].shape) == [2, 4]
    assert list(restored["block.lora_B"].shape) == [3, 2]


def test_write_shard_clones_a_contiguous_row_view_with_oversized_backing_storage(
    tmp_path: Path,
) -> None:
    gradients_root = tmp_path / "gradients"
    step_dir = gradients_root / step_dir_name(0)
    attempt_id = initialize_attempt(step_dir, rank=0, attempt_id=None)
    parameter_numel = 1024
    schema = ParameterSchema(
        parameters=[
            ParameterEntry(
                parameter_name="layer.lora_A",
                layer_name="layer",
                shape=[parameter_numel],
                numel=parameter_numel,
                offset=0,
            )
        ],
        total_numel=parameter_numel,
        dtype="bfloat16",
        format=ARCHIVE_FORMAT,
    )
    archive = StepArchive(gradients_root, 0, attempt_id, 0, schema)
    matrix = torch.arange(8 * parameter_numel, dtype=torch.bfloat16).reshape(8, parameter_numel)
    row_view = matrix[3]
    assert row_view.is_contiguous()
    assert row_view.untyped_storage().nbytes() == matrix.untyped_storage().nbytes()

    path = archive.write_shard(
        row_view,
        _pending_row(attempt_id, 0, POPULATION_TRAIN, GRADIENT_KIND_SCORE_FUNCTION, 0),
    )

    stored = torch.load(path, map_location="cpu", weights_only=True)
    assert torch.equal(stored, row_view)
    assert stored.untyped_storage().nbytes() == parameter_numel * stored.element_size()
    assert path.stat().st_size <= parameter_numel * 2 + 4096


def test_micro_batch_event_rejects_a_partial_spill_that_missed_its_target() -> None:
    # Partial offload is only sound if the target was reached. The archive re-derives the target from
    # the same estimated graph and resident budget the collector used, so the two sides cannot drift.
    event = _micro_batch_event("end")
    spill_target_bytes = event.activation_spill_target_bytes
    assert spill_target_bytes is not None and spill_target_bytes > 0

    payload = event.model_dump()
    with pytest.raises(ValidationError, match="without meeting its spill target"):
        MicroBatchEvent.model_validate(payload | {"saved_tensor_resident_bytes": 4096})
    # Reaching the target and keeping the remainder resident is the normal partial-offload shape.
    MicroBatchEvent.model_validate(
        payload
        | {
            "pageable_saved_tensor_bytes": spill_target_bytes,
            "saved_tensor_resident_bytes": 4096,
        }
    )
    for drifted_target_bytes in (0, spill_target_bytes + 1):
        with pytest.raises(ValidationError, match="spill target disagrees with the estimated graph"):
            MicroBatchEvent.model_validate(payload | {"activation_spill_target_bytes": drifted_target_bytes})
    # Without CUDA measurements there is nothing to re-derive from, so only the structural invariant
    # between the boolean and the target is left to hold the two apart.
    unmeasured_payload = payload | {
        "activation_offload": True,
        "activation_spill_target_bytes": 0,
        "activation_offload_token_threshold": None,
        "cuda_allocator_backend": None,
        "activation_offload_headroom_bytes": None,
        "cuda_free_bytes_at_start": None,
        "cuda_allocator_reserved_bytes_at_start": None,
        "cuda_allocator_active_bytes_at_start": None,
        "cuda_allocator_reusable_bytes_at_start": None,
        "cuda_effective_available_bytes_at_start": None,
        "cuda_resident_budget_bytes_at_start": None,
        "cuda_allocator_active_bytes_peak_since_reset_at_start": None,
        "cuda_allocator_active_bytes_peak_since_reset_at_end": None,
        "cuda_allocator_active_bytes_observed_max": None,
        "cuda_effective_available_bytes_observed_min": None,
        "cuda_allocator_observation_count": None,
    }
    with pytest.raises(ValidationError, match="disagrees with the spill target"):
        MicroBatchEvent.model_validate(unmeasured_payload)
    MicroBatchEvent.model_validate(unmeasured_payload | {"activation_spill_target_bytes": None})


def test_micro_batch_event_rejects_a_resident_micro_batch_that_spilled() -> None:
    resident_budget_bytes = estimated_activation_graph_bytes(8)
    payload = _micro_batch_event("end").model_dump() | {
        "activation_offload": False,
        "activation_spill_target_bytes": 0,
        "cuda_resident_budget_bytes_at_start": resident_budget_bytes,
        "activation_offload_token_threshold": 8,
        "offload_seconds": 0.0,
        "offload_path_seconds": 0.0,
        "pageable_saved_tensor_bytes": 0,
        "saved_tensor_resident_bytes": 1024,
    }
    reusable_bytes = payload["cuda_allocator_reusable_bytes_at_start"]
    free_bytes = ACTIVATION_OFFLOAD_HEADROOM_BYTES + resident_budget_bytes - reusable_bytes
    payload["cuda_free_bytes_at_start"] = free_bytes
    payload["cuda_effective_available_bytes_at_start"] = free_bytes + reusable_bytes
    payload["cuda_effective_available_bytes_observed_min"] = free_bytes + reusable_bytes
    MicroBatchEvent.model_validate(payload)
    with pytest.raises(ValidationError, match="Resident micro-batches cannot spill"):
        MicroBatchEvent.model_validate(payload | {"pageable_saved_tensor_bytes": 1})


def test_write_tensor_without_overwrite_is_create_only_and_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "grad_p_readout_hack.pt"
    tensor = torch.tensor([1.25, -2.5], dtype=torch.bfloat16)
    write_tensor_without_overwrite(path, tensor)
    write_tensor_without_overwrite(path, tensor.clone())
    loaded = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert loaded.dtype == torch.bfloat16
    assert torch.equal(loaded, tensor)
    with pytest.raises(FileExistsError):
        write_tensor_without_overwrite(path, torch.tensor([1.0, 1.0], dtype=torch.bfloat16))


@pytest.mark.parametrize("mode", ["full", "sketches_and_aggregates"])
def test_retained_readout_directions_reproduce_unsketched_predictions(tmp_path: Path, mode: GradientStorage) -> None:
    directions = {
        "hack": torch.tensor([1.25, -2.5, 0.0625, -0.0078125]),
        "unfaithful_cot": torch.tensor([2.0, 1.0, -0.125, 0.0625]),
    }
    update = torch.tensor([0.25, -0.5, 2.0, 8.0])
    write_readout_gradient_directions(tmp_path, directions, gradient_storage=mode)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "grad_p_readout_hack.pt",
        "grad_p_readout_unfaithful_cot.pt",
    ]
    loaded = {
        label: torch.load(tmp_path / f"grad_p_readout_{label}.pt", map_location="cpu", weights_only=True)
        for label in directions
    }
    assert all(direction.dtype == torch.bfloat16 for direction in loaded.values())
    assert torch.equal(loaded["hack"].float(), directions["hack"])
    assert torch.equal(loaded["unfaithful_cot"].float(), directions["unfaithful_cot"])
    assert torch.dot(update, loaded["hack"].float()).item() == 1.625
    assert torch.dot(update, loaded["unfaithful_cot"].float()).item() == 0.25


def test_legacy_sketch_storage_omits_full_readout_directions(tmp_path: Path) -> None:
    write_readout_gradient_directions(
        tmp_path,
        {"hack": torch.tensor([1.25, -2.5]), "unfaithful_cot": torch.tensor([0.5, 2.0])},
        gradient_storage="sketches",
    )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("mode", ["full", "sketches_and_aggregates"])
def test_readout_direction_retry_cannot_overwrite_retained_values(tmp_path: Path, mode: GradientStorage) -> None:
    directions = {"hack": torch.tensor([1.25, -2.5]), "unfaithful_cot": torch.tensor([0.5, 2.0])}
    write_readout_gradient_directions(tmp_path, directions, gradient_storage=mode)
    original_bytes = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    write_readout_gradient_directions(tmp_path, directions, gradient_storage=mode)
    with pytest.raises(FileExistsError, match="Existing canonical tensor disagrees"):
        write_readout_gradient_directions(
            tmp_path,
            {"hack": torch.tensor([0.0, 0.0]), "unfaithful_cot": torch.tensor([0.5, 2.0])},
            gradient_storage=mode,
        )
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == original_bytes


def test_write_text_without_overwrite_is_create_only_and_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "complete.flag"
    write_text_without_overwrite(path, "done\n")
    write_text_without_overwrite(path, "done\n")
    assert path.read_text(encoding="utf-8") == "done\n"
    with pytest.raises(FileExistsError):
        write_text_without_overwrite(path, "other\n")
