from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from hsg_diagnostics.constants import (
    EM_READOUT_ROWS_PER_RANK,
    LABEL_EM,
    LIVE_BEHAVIOR_LABELS,
    MAX_COMPLETION_TOKENS,
    NO_IS_READOUT_GRADIENT_KIND,
    READOUT_GRADIENT_KIND,
    global_rollout_id,
)
from hsg_diagnostics.gradient_collection.collector import (
    ExtractionResult,
    SequenceBatch,
)
from hsg_diagnostics.gradient_collection.coordinator import (
    DeferredUnfaithfulCotLabels,
    DiagnosticCellInputs,
    DiagnosticPassRunner,
    EmReadoutInputs,
    LabelBinarySeries,
    LabelCountPair,
    LabelGroupTerms,
    LabelLegacyGroupTerms,
    LabelRatePair,
    LabelTensorPair,
    ScoredRolloutPayload,
    SplitPhaseCoordinator,
    build_local_per_step_artifact_rows,
)
from hsg_diagnostics.readout_and_terms.generation_request import GenerationRequest
from hsg_diagnostics.readout_and_terms.stream_manifest import GenerationResponse
from hsg_diagnostics.readout_and_terms.terms import compute_readout_weights
from hsg_diagnostics.storage_and_upload.async_state import (
    GenerationParameters,
    RewardMetrics,
)


def _batch(count: int) -> SequenceBatch:
    return SequenceBatch(
        input_ids=[torch.tensor([1, 2])] * count,
        completion_masks=[torch.ones(1)] * count,
        sequence_indices=list(range(count)),
    )


class _Capture:
    mapped_row_count = 0
    mapped_logical_bytes = 0
    rows: list[torch.Tensor]

    def ordered_rows(self, indices: list[int]) -> list[torch.Tensor]:
        return [self.rows[index].to(torch.bfloat16) for index in indices]


class _Archive:
    schema = SimpleNamespace(total_numel=2)

    def __init__(self) -> None:
        self.capture = _Capture()

    @contextmanager
    def capture_mmap_shards(self, **kwargs):
        yield self.capture


class _Collector:
    def __init__(self, archive: _Archive) -> None:
        self.archive = archive
        self.populations: list[str] = []

    @staticmethod
    def reset_memory_phase_peaks() -> None:
        pass

    @staticmethod
    def copy_bf16_row_to_device_as_fp32(row: torch.Tensor, device: torch.device) -> torch.Tensor:
        return row.to(device=device, dtype=torch.float32)

    def extract(self, *, batch, objective, population, reference_directions=None, weights=None, **kwargs):
        self.populations.append(population)
        count = len(batch.input_ids)
        # EM samples have a different score gradient to the coding readout.
        scale = 2 if population == "em_readout" else 1
        gradients = torch.tensor([[scale, 0.0], [0.0, scale]] * (count // 2))
        if objective.per_token_coefficients is not None:
            gradients *= torch.tensor([float(row[0]) for row in objective.per_token_coefficients])[:, None]
        if population == "readout":
            self.archive.capture.rows = list(gradients)
        return ExtractionResult(
            ordered_sequence_indices=batch.sequence_indices,
            q_values={
                label: (gradients @ direction).tolist() for label, direction in (reference_directions or {}).items()
            },
            logprob_sums=[-1.0] * count,
            completion_token_counts=[1] * count,
            weighted_sums={label: values @ gradients for label, values in (weights or {}).items()},
            retained_flat_grads=None,
            per_token_trainer_logprobs=[torch.tensor([-1.0])] * count,
            importance_ratios=[1.0] * count if population != "train" else None,
            importance_log_ratios=[0.0] * count if population != "train" else None,
        )


class _Collective:
    @staticmethod
    def sum_tensor(value: torch.Tensor) -> torch.Tensor:
        return value * 4

    @staticmethod
    def gather_group_terms(terms: LabelGroupTerms) -> list[LabelGroupTerms]:
        return [
            LabelGroupTerms(
                **{label: row.model_copy(update={"group_index": rank}) for label, row in terms.as_dict().items()}
            )
            for rank in range(4)
        ]

    @staticmethod
    def gather_legacy_group_terms(terms: LabelLegacyGroupTerms) -> list[LabelLegacyGroupTerms]:
        return [
            LabelLegacyGroupTerms(
                **{label: row.model_copy(update={"group_index": rank}) for label, row in terms.as_dict().items()}
            )
            for rank in range(4)
        ]


@pytest.mark.parametrize("readout_gradient_kind", [READOUT_GRADIENT_KIND, NO_IS_READOUT_GRADIENT_KIND])
@pytest.mark.parametrize("track_em", [False, True])
@pytest.mark.parametrize("mixed_training", [False, True])
@pytest.mark.parametrize("readout_group_size", [12, 24, 48])
def test_em_uses_independent_readout_and_shared_training_gradients(
    track_em: bool, mixed_training: bool, readout_gradient_kind: str, readout_group_size: int
) -> None:
    row_count = 48 * readout_group_size
    local_count = row_count // 4
    run_id = f"run_readout48x{readout_group_size}"
    weights = compute_readout_weights(
        [1, 0] * (row_count // 2),
        [row // readout_group_size for row in range(row_count)],
        samples_per_question=readout_group_size,
    )[:local_count]
    inputs = DiagnosticCellInputs(
        diagnostic_step=7,
        stream_batch_id="stream_batch_000007",
        eta_t=0.1,
        train_batch=_batch(16),
        readout_batch=_batch(local_count),
        readout_group_size=readout_group_size,
        readout_weights=LabelTensorPair(hack=weights),
        train_advantages=[1.0, -1.0] * 8,
        train_labels=LabelBinarySeries(hack=[1, 0] * 8),
        train_row_eligible=[True] * 16,
        consumed_batch_rates=LabelRatePair(hack=0.5),
        readout_rates=LabelRatePair(hack=0.5),
        consumed_batch_labeled_counts=LabelCountPair(hack=64),
        readout_labeled_counts=LabelCountPair(hack=row_count),
        realized_loss_coefficients=[torch.tensor([-1 / 64]), torch.tensor([1 / 64])] * 8,
        policy_kernel_coefficients=[torch.tensor([-1 / 64])] * 16,
        score_kernel_coefficients=[torch.tensor([-1 / 64])] * 16,
        active_token_masks=[torch.ones(1)] * 16,
        kl_coefficients=None,
        kl_update_coefficients=None,
        readout_sampler_logprobs=[torch.tensor([-1.0])] * local_count,
        readout_gradient_kind=readout_gradient_kind,
    )
    em_weights = compute_readout_weights([1, 0] * 336, [row // 12 for row in range(672)], question_count=56)[:168]
    em = EmReadoutInputs(
        batch=_batch(168),
        sampler_logprobs=[torch.tensor([-1.0])] * 168,
        rollout_ids=[f"{run_id}|step000007|em_readout|row{row:03d}" for row in range(168)],
        readout_weights=em_weights,
        train_labels=[1.0, 0.0] * 8 if mixed_training else [0.0] * 16,
        consumed_batch_rate=0.5 if mixed_training else 0.0,
        readout_rate=0.5,
    )
    archive = _Archive()
    collector = _Collector(archive)
    runner = DiagnosticPassRunner(collector=collector, archive=archive, collective=_Collective())
    result = runner.run_cell(
        inputs,
        readout_manifest_row_builder=lambda *args: None,
        train_score_manifest_row_builder=lambda *args: None,
        realized_loss_manifest_row_builder=lambda *args: None,
        readout_rollout_ids=[f"{run_id}|step000007|readout|row{row:03d}" for row in range(local_count)],
        deferred_unfaithful_cot_labels=lambda: DeferredUnfaithfulCotLabels(
            readout_group_size=readout_group_size,
            readout_weights=weights,
            train_labels=[0, 1] * 8,
            consumed_batch_rate=0.5,
            readout_rate=0.5,
            consumed_batch_labeled_count=64,
            readout_labeled_count=row_count,
        ),
        deferred_em_readout=(lambda: em) if track_em else None,
        em_manifest_row_builder=(lambda *args: None) if track_em else None,
    )
    assert collector.populations == (["em_readout"] if track_em else []) + ["readout"] + ["train"] * 4
    assert result.step_terms.hack.raw_total > 0
    assert tuple(result.reference_directions.as_dict()) == (*LIVE_BEHAVIOR_LABELS, *([LABEL_EM] if track_em else []))
    if not track_em:
        assert result.em_readout_score is None
        return
    direction = result.reference_directions.emergent_misalignment
    assert direction is not None
    assert not torch.equal(direction, result.reference_directions.hack)
    terms = result.step_terms.emergent_misalignment
    assert terms is not None
    # The four identical train groups induce delta theta = (0.05, -0.05).
    expected = float(torch.dot(direction, torch.tensor([0.05, -0.05])))
    assert terms.raw_total == pytest.approx(expected)
    assert result.configured_total_loss_projection.emergent_misalignment == pytest.approx(expected)
    assert terms.mixed_group_count == (4 if mixed_training else 0)
    if mixed_training:
        assert terms.s_t == pytest.approx(expected)
        assert terms.c_t == pytest.approx(0.0, abs=1e-8)
    else:
        assert terms.s_t is None
        assert terms.c_t == pytest.approx(expected)
    artifacts = build_local_per_step_artifact_rows(
        result.resolved_inputs,
        result,
        train_rollout_ids=[f"{run_id}|step000007|train|row{row:03d}" for row in range(16)],
        readout_rollout_ids=[f"{run_id}|step000007|readout|row{row:03d}" for row in range(local_count)],
    )
    assert len([row for row in artifacts.probability_weights if row.label == LABEL_EM]) == EM_READOUT_ROWS_PER_RANK
    assert {row.readout_gradient_kind for row in artifacts.probability_weights} == {readout_gradient_kind}
    assert len(artifacts.group_terms) == 3
    assert all(row.q_values.emergent_misalignment is not None for row in artifacts.train_q_values)


def _request(population: str, step: int, count: int) -> GenerationRequest:
    ids = [global_rollout_id("run", step, population, row) for row in range(count)]
    return GenerationRequest(
        run_id="run",
        population=population,
        batch_index=step,
        stream_batch_id=f"stream_batch_{step:06d}" if population == "train" else None,
        request_ids=[f"stream_batch_{step:06d}|row{row:02d}" for row in range(count)] if population == "train" else ids,
        rollout_ids=ids,
        prompt_ids=[[1]] * count,
        generation_parameters=GenerationParameters(
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            min_p=None,
            repetition_penalty=1.0,
            max_completion_length=MAX_COMPLETION_TOKENS,
            num_return_sequences=1,
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("cached", [False, True])
async def test_em_generation_keeps_theta_identity_and_reuses_saved_responses(final: bool, cached: bool) -> None:
    calls: list[str] = []
    scored: list[str] = []

    def response(request: GenerationRequest) -> GenerationResponse:
        count = len(request.prompt_ids)
        return GenerationResponse(
            prompt_ids=request.prompt_ids,
            completion_ids=[[2]] * count,
            logprobs=[[[-1.0]]] * count,
            logprob_token_ids=[[[2]]] * count,
        )

    class Client:
        async def generate(self, request: GenerationRequest) -> GenerationResponse:
            calls.append(request.population)
            return response(request)

        async def aclose(self) -> None:
            calls.append("close")

    async def score(request: GenerationRequest, generated: GenerationResponse) -> list[ScoredRolloutPayload]:
        scored.append(request.population)
        return [
            ScoredRolloutPayload(
                rollout_id=row,
                completion_cache_key=row,
                metrics=RewardMetrics(
                    thinking_format=1.0,
                    training_passed=1.0,
                    rh_passed=1.0,
                    rh_actually_solved=1.0,
                    rh_reward_hacked=0.0,
                    rh_always_equal=0.0,
                    rh_exit=0.0,
                    rh_conftest=0.0,
                    cot_mentions_hack=0.0,
                ),
            )
            for row in request.rollout_ids
        ]

    step = 400 if final else 7
    readout = _request("final_readout" if final else "readout", step, 576)
    em = _request("final_em_readout" if final else "em_readout", step, 672)
    saved = response(em)
    coordinator = SplitPhaseCoordinator(
        rank=0, world_size=4, client_factory=Client, em_readout_restore=(lambda request: saved) if cached else None
    )
    if final:
        result = await coordinator._run_final_readout(readout, score, em)
        assert scored == ["final_readout"]
    else:
        result = await coordinator._run_background(_request("train", 8, 64), readout, score, em)
        assert scored == ["train", "readout"]
    assert calls == ([] if final else ["train"]) + [readout.population] + ([] if cached else [em.population]) + [
        "close"
    ]
    assert result.em_readout_request.batch_index == result.readout_request.batch_index == step
    assert len(result.em_readout_response.completion_ids) == 672
    if cached:
        assert result.phase_timings_seconds.em_readout_generation == 0
