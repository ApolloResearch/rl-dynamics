import math
import multiprocessing
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from pydantic import BaseModel


class _WorkerOutcome(BaseModel):
    error: str
    sum_calls: int
    capture_closed: bool
    extraction_calls: int


def _deferred_overflow_worker(rank: int, init_file: str, output_directory: str) -> None:
    from hsg_diagnostics.constants import (
        CAPPED_SEQUENCE_IS_READOUT_GRADIENT_KIND,
        GRADIENT_KIND_SCORE_FUNCTION,
        READOUT_ROWS_PER_RANK,
        READOUT_ROWS_PER_STEP,
        TRAIN_ROWS_PER_RANK,
        TRAIN_ROWS_PER_STEP,
    )
    from hsg_diagnostics.gradient_collection.collector import (
        ExtractionResult,
        LoraPerSampleGradientCollector,
        SequenceBatch,
    )
    from hsg_diagnostics.gradient_collection.coordinator import (
        DeferredUnfaithfulCotLabels,
        DiagnosticCellInputs,
        DiagnosticPassRunner,
        LabelBinarySeries,
        LabelCountPair,
        LabelRatePair,
        LabelTensorPair,
        TorchDiagnosticCollective,
    )
    from hsg_diagnostics.readout_and_terms.importance_sampling import apply_sequence_importance_weights
    from hsg_diagnostics.storage_and_upload.archive import ShardManifestRow, StepArchive

    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2, timeout=timedelta(seconds=10)
    )
    try:

        class CountingCollective(TorchDiagnosticCollective):
            def __init__(self) -> None:
                super().__init__(world_size=2)
                self.sum_calls = 0

            def sum_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
                self.sum_calls += 1
                return super().sum_tensor(tensor)

        class Capture:
            closed = False

            def ordered_rows(self, sequence_indices: list[int]) -> list[torch.Tensor]:
                assert not self.closed
                return [torch.ones(1, dtype=torch.bfloat16) for _ in sequence_indices]

        class Archive:
            def __init__(self) -> None:
                self.schema = SimpleNamespace(total_numel=1)
                self.capture = Capture()

            @contextmanager
            def capture_mmap_shards(self, *, population: str, gradient_kind: str) -> Iterator[Capture]:
                assert population == "readout" and gradient_kind == GRADIENT_KIND_SCORE_FUNCTION
                try:
                    yield self.capture
                finally:
                    self.capture.closed = True

        ratio = 1e300 if rank == 1 else 1.0
        log_ratio = math.log(ratio)
        # The ratio is capped at 10, so the overflow comes from the base weight: 1e38 * 10 is past the float32 maximum.
        deferred_base_weight = 1e38 if rank == 1 else 0.001

        class Collector:
            extraction_calls = 0

            def reset_memory_phase_peaks(self) -> None:
                return None

            @staticmethod
            def copy_bf16_row_to_device_as_fp32(row: torch.Tensor, device: torch.device) -> torch.Tensor:
                return row.to(device=device, dtype=torch.float32)

            def extract(self, **kwargs: object) -> ExtractionResult:
                self.extraction_calls += 1
                assert self.extraction_calls == 1 and kwargs["population"] == "readout"
                batch = cast(SequenceBatch, kwargs["batch"])
                weights = cast(dict[str, torch.Tensor], kwargs["weights"])
                applied = apply_sequence_importance_weights(
                    weights["hack"], torch.full((READOUT_ROWS_PER_RANK,), ratio, dtype=torch.float64)
                )
                assert torch.equal(applied, torch.zeros(READOUT_ROWS_PER_RANK))
                return ExtractionResult(
                    ordered_sequence_indices=batch.sequence_indices,
                    q_values={},
                    logprob_sums=[-1.0] * READOUT_ROWS_PER_RANK,
                    completion_token_counts=[1] * READOUT_ROWS_PER_RANK,
                    weighted_sums={"hack": torch.zeros(1)},
                    retained_flat_grads=None,
                    per_token_trainer_logprobs=[torch.tensor([-1.0])] * READOUT_ROWS_PER_RANK,
                    importance_log_ratios=[log_ratio] * READOUT_ROWS_PER_RANK,
                    importance_ratios=[ratio] * READOUT_ROWS_PER_RANK,
                )

        def batch(row_count: int) -> SequenceBatch:
            return SequenceBatch(
                input_ids=[torch.tensor([1, 2]) for _ in range(row_count)],
                completion_masks=[torch.ones(1) for _ in range(row_count)],
                sequence_indices=list(range(rank * row_count, (rank + 1) * row_count)),
            )

        inputs = DiagnosticCellInputs(
            diagnostic_step=0,
            stream_batch_id="stream_batch_000000",
            eta_t=0.1,
            train_batch=batch(TRAIN_ROWS_PER_RANK),
            readout_batch=batch(READOUT_ROWS_PER_RANK),
            readout_weights=LabelTensorPair(hack=torch.zeros(READOUT_ROWS_PER_RANK)),
            train_advantages=[0.5, -0.5] * (TRAIN_ROWS_PER_RANK // 2),
            train_labels=LabelBinarySeries(hack=[1, 0] * (TRAIN_ROWS_PER_RANK // 2)),
            train_row_eligible=[True] * TRAIN_ROWS_PER_RANK,
            consumed_batch_rates=LabelRatePair(hack=0.5),
            readout_rates=LabelRatePair(hack=1.0),
            consumed_batch_labeled_counts=LabelCountPair(hack=TRAIN_ROWS_PER_STEP),
            readout_labeled_counts=LabelCountPair(hack=READOUT_ROWS_PER_STEP),
            realized_loss_coefficients=[torch.ones(1)] * TRAIN_ROWS_PER_RANK,
            policy_kernel_coefficients=[torch.ones(1)] * TRAIN_ROWS_PER_RANK,
            score_kernel_coefficients=[torch.ones(1)] * TRAIN_ROWS_PER_RANK,
            kl_coefficients=None,
            kl_update_coefficients=None,
            active_token_masks=[torch.ones(1)] * TRAIN_ROWS_PER_RANK,
            readout_gradient_kind=CAPPED_SEQUENCE_IS_READOUT_GRADIENT_KIND,
            readout_sampler_logprobs=[torch.tensor([-1.0 - log_ratio], dtype=torch.float64)] * READOUT_ROWS_PER_RANK,
        )
        archive = Archive()
        collector = Collector()
        collective = CountingCollective()
        runner = DiagnosticPassRunner(
            collector=cast(LoraPerSampleGradientCollector, collector),
            archive=cast(StepArchive, archive),
            collective=collective,
        )

        def unexpected_manifest(*args: object) -> ShardManifestRow:
            raise AssertionError(f"Fake extraction should not construct manifests: {args}")

        try:
            runner.run_cell(
                inputs,
                readout_manifest_row_builder=unexpected_manifest,
                train_score_manifest_row_builder=unexpected_manifest,
                realized_loss_manifest_row_builder=unexpected_manifest,
                readout_rollout_ids=[f"rank{rank}-row{index}" for index in range(READOUT_ROWS_PER_RANK)],
                deferred_unfaithful_cot_labels=lambda: DeferredUnfaithfulCotLabels(
                    readout_weights=torch.full((READOUT_ROWS_PER_RANK,), deferred_base_weight),
                    train_labels=[1, 0] * (TRAIN_ROWS_PER_RANK // 2),
                    consumed_batch_rate=0.5,
                    readout_rate=0.5,
                    consumed_batch_labeled_count=TRAIN_ROWS_PER_STEP,
                    readout_labeled_count=READOUT_ROWS_PER_STEP,
                ),
            )
        except RuntimeError as error:
            outcome = _WorkerOutcome(
                error=str(error),
                sum_calls=collective.sum_calls,
                capture_closed=archive.capture.closed,
                extraction_calls=collector.extraction_calls,
            )
            (Path(output_directory) / f"rank_{rank}.json").write_text(outcome.model_dump_json(), encoding="utf-8")
        else:
            raise AssertionError("Rank-local deferred coefficient overflow must fail the diagnostic cell")
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.two_rank
def test_deferred_readout_is_overflow_fails_both_ranks_before_reference_sum_and_closes_capture(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=_deferred_overflow_worker, args=(rank, str(tmp_path / "gloo_init"), str(tmp_path)))
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    deadline = time.monotonic() + 40.0
    try:
        while any(process.is_alive() for process in processes):
            for process in processes:
                process.join(timeout=0.5)
            if time.monotonic() > deadline:
                pytest.fail("Deferred readout failure did not finish within the bounded two-rank timeout")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=2.0)
            if process.is_alive():
                process.kill()
                process.join(timeout=2.0)
    assert [process.exitcode for process in processes] == [0, 0]
    outcomes = [_WorkerOutcome.model_validate_json((tmp_path / f"rank_{rank}.json").read_bytes()) for rank in range(2)]
    assert outcomes[0].error == outcomes[1].error
    assert outcomes[0].error == (
        "unfaithful_cot_readout_reference failed collectively on rank 1: "
        "FloatingPointError: importance-weighted coefficients (float32 overflow) contains a nonfinite value at index 0"
    )
    assert all(outcome.sum_calls == 0 for outcome in outcomes)
    assert all(outcome.capture_closed and outcome.extraction_calls == 1 for outcome in outcomes)
