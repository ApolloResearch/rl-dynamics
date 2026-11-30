import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import run_codecontests_grpo_safe_repro as runner
import torch
from hsg_diagnostics.constants import READOUT_ROWS_PER_RANK, TRAIN_ROWS_PER_RANK, WORLD_SIZE
from hsg_diagnostics.gradient_collection.coordinator import (
    CollectiveEnvelope,
    CollectivePhaseError,
    DiagnosticCellInputs,
    DiagnosticPassResult,
    LabelBinarySeries,
    LabelCountPair,
    LabelFloatSeries,
    LabelLegacyStepTerms,
    LabelProjectionPair,
    LabelRatePair,
    LabelStepTerms,
    LabelTensorPair,
    LocalPerStepArtifactRows,
    LossCoefficientInputs,
    compute_dapo_loss_coefficients,
)
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import KlCoefficientInputDtypes
from hsg_diagnostics.storage_and_upload.archive import (
    STEP_COMPLETE_MARKER,
    DiagnosticMicroBatchTelemetrySummary,
    StepSummary,
)
from hsg_diagnostics.storage_and_upload.s3_upload import UploadedObject
from hsg_diagnostics.tests.checks_and_verification.test_verify_run import (
    _enable_readout_sequence_is_fixture,
    diagnostic_base,  # noqa: F401
    diagnostic_run,  # noqa: F401
    frozen_stream_manifest,  # noqa: F401
)
from hsg_diagnostics.tests.gradient_collection.test_coordinator import (
    _configured_wiring,
    _extraction_result,
    _sequence_batch,
)
from hsg_diagnostics.tests.integration.test_adam_restart_validation import _summary as _adam_summary


class _RankZeroTransport:
    def broadcast(self, envelope: CollectiveEnvelope | None, *, source_rank: int) -> CollectiveEnvelope:
        assert source_rank == 0 and envelope is not None
        return envelope

    def all_gather(self, envelope: CollectiveEnvelope) -> list[CollectiveEnvelope]:
        return [envelope] * WORLD_SIZE


class _UploadedArchive:
    """The upload boundary returns existing, locally verifiable fixture objects."""

    sketch_writer = None

    def __init__(self, step_dir: Path, summary: StepSummary, rows: list[runner.ShardManifestRow]) -> None:
        self.step_dir = step_dir
        self.attempt_id = summary.attempt_id
        self.attempt_dir = step_dir / f"attempt_{summary.attempt_id}"
        self.rows = rows
        self.uploaded = [
            UploadedObject(
                local_relative_path=artifact.local_relative_path,
                s3_key=artifact.s3_key,
                size_bytes=artifact.size_bytes,
            )
            for artifact in summary.micro_batch_telemetry_artifacts
            if artifact.rank == 0
        ]

    def drain_uploads_collectively(self, *, local_error: BaseException | None) -> list[UploadedObject]:
        assert local_error is None
        return self.uploaded

    def rank_manifest_rows(self) -> list[runner.ShardManifestRow]:
        return [row for row in self.rows if row.rank == 0]

    def cleanup_scratch_collectively(self) -> None:
        pass


@pytest.fixture
def publication(
    diagnostic_run: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> SimpleNamespace:
    _enable_readout_sequence_is_fixture(diagnostic_run)
    step_dir = diagnostic_run / "gradients" / "step_000000"
    summary = StepSummary.model_validate_json((step_dir / "summary.json").read_bytes())
    assert summary.kl_raw_sgd_projection is not None
    rows = [
        runner.RunnerDiagnosticPassAdapter._parse_manifest_row(line)
        for line in (step_dir / "manifest.jsonl").read_text().splitlines()
    ]
    artifact_rows = LocalPerStepArtifactRows.model_validate(
        {
            "probability_weights": [
                json.loads(line)
                for label in ("hack", "unfaithful_cot")
                for line in (step_dir / f"readout_probability_weights_{label}.jsonl").read_text().splitlines()
            ],
            **{
                key: [json.loads(line) for line in (step_dir / f"{key}.jsonl").read_text().splitlines()]
                for key in ("readout_q_values", "train_q_values", "group_terms")
            },
        }
    )
    directions = LabelTensorPair(
        **{
            label: torch.load(step_dir / f"grad_p_readout_{label}.pt", weights_only=True)
            for label in ("hack", "unfaithful_cot")
        }
    )
    for name in ("summary.json", "manifest.jsonl", STEP_COMPLETE_MARKER):
        (step_dir / name).unlink()
    for artifact in summary.derived_artifacts:
        (step_dir / artifact.relative_path).unlink()

    trainer, runtime, adapter = _configured_wiring(tmp_path)
    trainer.beta = 0.02
    trainer.args = SimpleNamespace(max_grad_norm=1.0)
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"))
    runtime.transport = _RankZeroTransport()
    cot_labels: list[float | None] = [1.0, 0.0] * 8
    inputs = DiagnosticCellInputs(
        diagnostic_step=0,
        stream_batch_id="stream_batch_000000",
        eta_t=summary.eta_t,
        train_batch=_sequence_batch(TRAIN_ROWS_PER_RANK),
        readout_batch=_sequence_batch(READOUT_ROWS_PER_RANK),
        readout_weights=LabelTensorPair(
            hack=torch.zeros(READOUT_ROWS_PER_RANK), unfaithful_cot=torch.zeros(READOUT_ROWS_PER_RANK)
        ),
        train_advantages=[0.5, -0.5] * 8,
        train_labels=LabelBinarySeries(hack=[1, 0] * 8, unfaithful_cot=cot_labels),
        train_row_eligible=[True] * TRAIN_ROWS_PER_RANK,
        consumed_batch_rates=LabelRatePair(**summary.consumed_batch_rates),
        readout_rates=LabelRatePair(**summary.readout_rates),
        consumed_batch_labeled_counts=LabelCountPair(**summary.consumed_batch_labeled_counts),
        readout_labeled_counts=LabelCountPair(**summary.readout_labeled_counts),
        realized_loss_coefficients=[torch.tensor([0.1])] * TRAIN_ROWS_PER_RANK,
        policy_kernel_coefficients=[torch.tensor([-0.1])] * TRAIN_ROWS_PER_RANK,
        score_kernel_coefficients=[torch.tensor([-0.1])] * TRAIN_ROWS_PER_RANK,
        kl_coefficients=[torch.tensor([0.01])] * TRAIN_ROWS_PER_RANK,
        kl_update_coefficients=[torch.tensor([0.02])] * TRAIN_ROWS_PER_RANK,
        active_token_masks=[torch.ones(1)] * TRAIN_ROWS_PER_RANK,
        readout_sampler_logprobs=[torch.tensor([-0.25])] * READOUT_ROWS_PER_RANK,
    )
    extraction = _extraction_result(TRAIN_ROWS_PER_RANK, q_hack=0.0, q_unfaithful_cot=0.0)
    result = DiagnosticPassResult(
        readout_score=_extraction_result(READOUT_ROWS_PER_RANK, q_hack=0.0, q_unfaithful_cot=0.0),
        train_score=extraction,
        policy_kernel=extraction,
        score_kernel=extraction,
        realized_loss=extraction,
        kl=extraction,
        reference_directions=directions,
        readout_q_values=LabelFloatSeries(hack=[0.0] * READOUT_ROWS_PER_RANK),
        group_terms=[],
        step_terms=LabelStepTerms(**summary.terms),
        legacy_group_terms=[],
        legacy_step_terms=LabelLegacyStepTerms(**summary.legacy_terms),
        configured_total_loss_projection=LabelProjectionPair(**summary.configured_total_loss_projection),
        configured_policy_loss_projection=LabelProjectionPair(**summary.configured_policy_loss_projection),
        kl_raw_sgd_projection=LabelProjectionPair(**summary.kl_raw_sgd_projection),
        readout_q_precision=summary.readout_q_precision,
        resolved_inputs=inputs,
    )
    coefficients = compute_dapo_loss_coefficients(
        LossCoefficientInputs(
            per_token_logps=torch.full((TRAIN_ROWS_PER_RANK, 1), -0.3, dtype=torch.bfloat16),
            old_per_token_logps=torch.full((TRAIN_ROWS_PER_RANK, 1), -0.3),
            ref_per_token_logps=torch.full((TRAIN_ROWS_PER_RANK, 1), -0.4, dtype=torch.bfloat16),
            advantages=torch.ones(TRAIN_ROWS_PER_RANK),
            training_mask=torch.ones(TRAIN_ROWS_PER_RANK, 1),
            vllm_importance_sampling_ratio=None,
            beta=0.02,
            epsilon_low=0.2,
            epsilon_high=0.2,
            num_items_in_batch=160.0,
            world_size=WORLD_SIZE,
            gradient_accumulation_steps=4,
        )
    )
    archive = _UploadedArchive(step_dir, summary, rows)
    telemetry = [
        DiagnosticMicroBatchTelemetrySummary.model_validate_json(
            (archive.attempt_dir / f"rank_{rank:02d}/micro_batch_telemetry_summary.json").read_bytes()
        )
        for rank in range(WORLD_SIZE)
    ]
    adapter._active_step = 0
    adapter._active_inputs = inputs
    adapter._active_result = result
    adapter._active_archive = cast(runner.StreamingStepArchive, archive)
    adapter._active_artifact_rows = artifact_rows
    adapter._active_uploader = cast(runner.StreamingUploader, object())
    adapter._active_realized_update_projection = summary.realized_update_projection
    adapter._active_adam_attribution = _adam_summary(0)
    adapter._active_pre_clip_global_grad_norm = summary.pre_clip_global_grad_norm
    adapter._active_counts = (TRAIN_ROWS_PER_RANK, 0, 0)
    adapter._active_phase_timings = {"archive": 1.5}
    adapter._active_coefficients = coefficients
    adapter._active_num_items_in_batch = 160.0
    adapter._active_micro_batch_telemetry = telemetry[0]
    state = SimpleNamespace(adapter=adapter, trainer=trainer, step_dir=step_dir, missing_rank=None)

    def gather(output: list[object], local: object) -> None:
        if isinstance(local, list):
            output[:] = [[row.model_dump_json() for row in rows if row.rank == rank] for rank in range(WORLD_SIZE)]
            output[0] = local
            return
        assert isinstance(local, str)
        if "realized_update_projection" in json.loads(local):
            local_telemetry = runner.PostUpdateTelemetry.model_validate_json(local)
            precisions = [
                coefficients.kl_coefficient_input_dtypes,
                KlCoefficientInputDtypes(
                    per_token_logps="float32", old_per_token_logps="float32", ref_per_token_logps="float32"
                ),
                KlCoefficientInputDtypes(
                    per_token_logps="float16", old_per_token_logps="float32", ref_per_token_logps="float16"
                ),
                KlCoefficientInputDtypes(
                    per_token_logps="float64", old_per_token_logps="float64", ref_per_token_logps="float64"
                ),
            ]
            if state.missing_rank is not None:
                precisions[state.missing_rank] = None
            output[:] = [
                local_telemetry.model_copy(
                    update={
                        "kl_coefficient_input_dtypes": precisions[rank],
                        "micro_batch_telemetry": telemetry[rank],
                        "micro_batch_telemetry_artifacts": [
                            artifact for artifact in summary.micro_batch_telemetry_artifacts if artifact.rank == rank
                        ],
                    }
                ).model_dump_json()
                for rank in range(WORLD_SIZE)
            ]
            output[0] = local
        else:
            empty = LocalPerStepArtifactRows(
                probability_weights=[], readout_q_values=[], train_q_values=[], group_terms=[]
            ).model_dump_json()
            output[:] = [local, empty, empty, empty]

    def reduce_counts(counts: torch.Tensor, *, op: object) -> None:
        assert op == torch.distributed.ReduceOp.SUM
        counts.mul_(WORLD_SIZE)

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_counts)
    return state


def test_commit_preserves_each_rank_kl_precision_in_the_canonical_summary(publication: SimpleNamespace) -> None:
    publication.adapter.commit_checkpoint(trainer=publication.trainer, optimizer_updates=1)

    summary = json.loads((publication.step_dir / "summary.json").read_text())
    assert summary["kl_coefficient_input_dtypes"] == [
        {"per_token_logps": "bfloat16", "old_per_token_logps": "float32", "ref_per_token_logps": "bfloat16"},
        {"per_token_logps": "float32", "old_per_token_logps": "float32", "ref_per_token_logps": "float32"},
        {"per_token_logps": "float16", "old_per_token_logps": "float32", "ref_per_token_logps": "float16"},
        {"per_token_logps": "float64", "old_per_token_logps": "float64", "ref_per_token_logps": "float64"},
    ]
    assert (publication.step_dir / STEP_COMPLETE_MARKER).is_file()
    assert publication.adapter._active_step is None


def test_commit_refuses_missing_rank_kl_precision_before_canonical_publication(publication: SimpleNamespace) -> None:
    publication.missing_rank = 2

    with pytest.raises(
        CollectivePhaseError, match="Every trainer rank must record its KL coefficient input dtypes"
    ) as error:
        publication.adapter.commit_checkpoint(trainer=publication.trainer, optimizer_updates=1)

    assert "publish_diagnostic_step_000000" in str(error.value)
    assert not (publication.step_dir / "summary.json").exists()
    assert not (publication.step_dir / "manifest.jsonl").exists()
    assert not (publication.step_dir / STEP_COMPLETE_MARKER).exists()
    assert publication.adapter._active_step == 0
