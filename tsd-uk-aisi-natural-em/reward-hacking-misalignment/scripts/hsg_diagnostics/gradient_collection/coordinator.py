"""Coordinate generation, scoring, and per-response gradients during distributed training.

The first GPU worker generates and scores responses in a background thread while every
worker exchanges results and failures on the main thread. The module reproduces the
trainer's per-token loss weights, collects gradients for the fixed evaluation batch and the
training batch used for the update, derives behavior measurements, and writes consistently
identified records for each training step.
"""

import asyncio
import math
import os
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any, Literal, Protocol, Self

import httpx
import torch
from hsg_diagnostics.constants import (
    EM_READOUT_ROWS,
    EM_READOUT_ROWS_PER_RANK,
    EM_SAMPLES_PER_PROMPT,
    GRADIENT_KIND_KL,
    GRADIENT_KIND_REALIZED_LOSS,
    GRADIENT_KIND_SCORE_FUNCTION,
    K_READOUT_PROBLEMS,
    LABEL_EM,
    LABEL_HACK,
    LABEL_UNFAITHFUL_COT,
    NO_IS_READOUT_GRADIENT_KIND,
    POPULATION_EM_READOUT,
    POPULATION_FINAL_EM_READOUT,
    POPULATION_FINAL_READOUT,
    POPULATION_READOUT,
    POPULATION_TRAIN,
    POPULATION_UNCONSUMED_PREFETCH,
    R_TRAIN,
    READOUT_GRADIENT_KIND,
    READOUT_IMPORTANCE_RATIO_CAP,
    TOTAL_STEPS,
    TRAIN_ROWS_PER_RANK,
    TRAIN_ROWS_PER_STEP,
    WORLD_SIZE,
    ActiveReadoutGradientKind,
    ReadoutGroupSize,
    global_rollout_id,
)
from hsg_diagnostics.gradient_collection.collector import (
    ExtractionResult,
    LoraPerSampleGradientCollector,
    ObjectiveSpec,
    SequenceBatch,
    dot_flat_grad_rows_on_device,
    weighted_sum_flat_grad_rows_on_device,
)
from hsg_diagnostics.readout_and_terms.generation_request import (
    GenerationRequest as GenerationRequest,
)
from hsg_diagnostics.readout_and_terms.importance_sampling import (
    apply_sequence_importance_weights,
)
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import (
    GroupTerms as LossFaithfulGroupTerms,
)
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import (
    KlCoefficientInputDtypes,
    compute_dapo_kl_coefficients,
    compute_group_channel_weights,
)
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import (
    StepTerms as LossFaithfulStepTerms,
)
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import (
    compute_group_terms as compute_loss_faithful_group_terms,
)
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import (
    compute_step_terms as compute_loss_faithful_step_terms,
)
from hsg_diagnostics.readout_and_terms.stream_manifest import (
    GenerationResponse,
    StreamBatch,
)
from hsg_diagnostics.readout_and_terms.terms import (
    GroupTerms as LegacyGroupTerms,
)
from hsg_diagnostics.readout_and_terms.terms import (
    StepTerms as LegacyStepTerms,
)
from hsg_diagnostics.readout_and_terms.terms import (
    compute_group_terms as compute_legacy_group_terms,
)
from hsg_diagnostics.readout_and_terms.terms import (
    compute_step_terms as compute_legacy_step_terms,
)
from hsg_diagnostics.sampler_adapter import SamplerLoraReference
from hsg_diagnostics.storage_and_upload.archive import (
    MmapShardCapture,
    ShardManifestRow,
    StepArchive,
    canonical_jsonl_bytes,
)
from hsg_diagnostics.storage_and_upload.async_state import (
    GenerationParameters,
    GroupTermsArtifactRow,
    ProbabilityWeightRow,
    RewardMetrics,
    RolloutQValueRow,
    StandingLabelQValues,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class ScoredRolloutPayload(_FrozenModel):
    rollout_id: str = Field(min_length=1)
    completion_cache_key: str = Field(min_length=1)
    metrics: RewardMetrics

    @model_validator(mode="after")
    def validate_reward_hacking_label(self) -> Self:
        value = self.metrics.rh_reward_hacked
        if not math.isfinite(float(value)) or float(value) not in {0.0, 1.0}:
            raise ValueError("rh_reward_hacked must be a finite binary number")
        return self


class PhaseTimings(_FrozenModel):
    train_generation: float = Field(ge=0.0)
    readout_generation: float = Field(ge=0.0)
    em_readout_generation: float = Field(default=0.0, ge=0.0)
    scoring: float = Field(ge=0.0)
    total_background: float = Field(ge=0.0)


class CoordinatorResult(_FrozenModel):
    train_request: GenerationRequest
    readout_request: GenerationRequest | None
    train_response: GenerationResponse
    readout_response: GenerationResponse | None
    train_scores: list[ScoredRolloutPayload]
    readout_scores: list[ScoredRolloutPayload]
    em_readout_request: GenerationRequest | None = None
    em_readout_response: GenerationResponse | None = None
    phase_timings_seconds: PhaseTimings

    @model_validator(mode="after")
    def validate_result_identity(self) -> Self:
        if (self.readout_request is None) != (self.readout_response is None):
            raise ValueError("readout request and response must either both be present or both be absent")
        if self.readout_response is None and self.readout_scores:
            raise ValueError("readout scores require a readout generation response")
        for request, response, scores, name in (
            (self.train_request, self.train_response, self.train_scores, "train"),
            (
                self.readout_request,
                self.readout_response,
                self.readout_scores,
                "readout",
            ),
        ):
            if request is None or response is None:
                continue
            if response.prompt_ids != request.prompt_ids:
                raise ValueError(f"{name} response prompt IDs do not match the request")
            score_rollout_ids = [score.rollout_id for score in scores]
            if scores and score_rollout_ids != request.rollout_ids:
                raise ValueError(f"{name} score global rollout IDs do not match the request")
        if (self.em_readout_request is None) != (self.em_readout_response is None):
            raise ValueError("EM request and response must both be present or both absent")
        if self.em_readout_request is not None and self.em_readout_response is not None:
            if self.em_readout_request.population not in (POPULATION_EM_READOUT, POPULATION_FINAL_EM_READOUT):
                raise ValueError("EM readout has the wrong population")
            if self.readout_request is None or self.em_readout_request.batch_index != self.readout_request.batch_index:
                raise ValueError("EM and RH readouts must share the same theta boundary")
            if self.em_readout_request.run_id != self.readout_request.run_id:
                raise ValueError("EM and RH readouts must belong to the same run")
            if self.em_readout_response.prompt_ids != self.em_readout_request.prompt_ids:
                raise ValueError("EM response prompts differ from the request")
        return self


class FinalReadoutResult(_FrozenModel):
    readout_request: GenerationRequest
    readout_response: GenerationResponse
    readout_scores: list[ScoredRolloutPayload]
    em_readout_request: GenerationRequest | None = None
    em_readout_response: GenerationResponse | None = None
    phase_timings_seconds: PhaseTimings

    @model_validator(mode="after")
    def validate_result_identity(self) -> Self:
        if self.readout_request.population != POPULATION_FINAL_READOUT:
            raise ValueError("final readout result requires population='final_readout'")
        if self.readout_response.prompt_ids != self.readout_request.prompt_ids:
            raise ValueError("final readout response prompt IDs do not match the request")
        if self.readout_scores:
            if [score.rollout_id for score in self.readout_scores] != self.readout_request.rollout_ids:
                raise ValueError("final readout score rollout IDs do not match the request")
        if (self.em_readout_request is None) != (self.em_readout_response is None):
            raise ValueError("EM request and response must both be present or both absent")
        if self.em_readout_request is not None and self.em_readout_response is not None:
            if self.em_readout_request.population not in (POPULATION_EM_READOUT, POPULATION_FINAL_EM_READOUT):
                raise ValueError("EM readout has the wrong population")
            if self.readout_request is None or self.em_readout_request.batch_index != self.readout_request.batch_index:
                raise ValueError("EM and RH readouts must share the same theta boundary")
            if self.em_readout_request.run_id != self.readout_request.run_id:
                raise ValueError("EM and RH readouts must belong to the same run")
            if self.em_readout_response.prompt_ids != self.em_readout_request.prompt_ids:
                raise ValueError("EM response prompts differ from the request")
        return self


class CollectiveEnvelope(_FrozenModel):
    phase: str = Field(min_length=1)
    success: bool
    result_kind: Literal["coordinator_result", "final_readout_result", "phase_ack"] | None
    result_json: str | None
    error_type: str | None
    error_message: str | None

    @model_validator(mode="after")
    def validate_branch(self) -> Self:
        if self.success:
            if (
                self.result_kind is None
                or self.result_json is None
                or self.error_type is not None
                or self.error_message is not None
            ):
                raise ValueError("successful collective envelope must contain only result_json")
            if self.result_kind == "coordinator_result":
                CoordinatorResult.model_validate_json(self.result_json)
            elif self.result_kind == "final_readout_result":
                FinalReadoutResult.model_validate_json(self.result_json)
            else:
                PhaseAcknowledgement.model_validate_json(self.result_json)
        elif (
            self.result_kind is not None
            or self.result_json is not None
            or not self.error_type
            or not self.error_message
        ):
            raise ValueError("failed collective envelope must contain only error type and message")
        return self


class PhaseAcknowledgement(_FrozenModel):
    acknowledged: Literal[True]


class CollectivePhaseError(RuntimeError):
    def __init__(self, envelope: CollectiveEnvelope) -> None:
        super().__init__(f"{envelope.phase} failed collectively: {envelope.error_type}: {envelope.error_message}")
        self.envelope = envelope


class CompletionClient(Protocol):
    async def generate(self, request: GenerationRequest) -> GenerationResponse: ...

    async def aclose(self) -> None: ...


class ScoreCallback(Protocol):
    def __call__(
        self,
        request: GenerationRequest,
        response: GenerationResponse,
    ) -> Coroutine[Any, Any, list[ScoredRolloutPayload]]: ...


class CollectiveTransport(Protocol):
    def broadcast(
        self,
        envelope: CollectiveEnvelope | None,
        *,
        source_rank: int,
    ) -> CollectiveEnvelope: ...

    def all_gather(self, envelope: CollectiveEnvelope) -> list[CollectiveEnvelope]: ...


class TorchCollectiveTransport:
    def __init__(self, *, rank: int, world_size: int) -> None:
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before collective coordination")
        if torch.distributed.get_rank() != rank or torch.distributed.get_world_size() != world_size:
            raise ValueError("collective transport rank/world size does not match torch.distributed")
        self.rank = rank
        self.world_size = world_size

    def broadcast(
        self,
        envelope: CollectiveEnvelope | None,
        *,
        source_rank: int,
    ) -> CollectiveEnvelope:
        if source_rank not in range(self.world_size):
            raise ValueError(f"source_rank must be in [0, {self.world_size})")
        if self.rank == source_rank and envelope is None:
            raise ValueError("source rank must provide a collective envelope")
        objects: list[object] = [envelope.model_dump_json() if envelope is not None else None]
        torch.distributed.broadcast_object_list(objects, src=source_rank)
        payload = objects[0]
        if not isinstance(payload, str):
            raise TypeError("collective broadcast did not return serialized envelope JSON")
        return CollectiveEnvelope.model_validate_json(payload)

    def all_gather(self, envelope: CollectiveEnvelope) -> list[CollectiveEnvelope]:
        gathered: list[object] = [None] * self.world_size
        torch.distributed.all_gather_object(gathered, envelope.model_dump_json())
        if any(not isinstance(payload, str) for payload in gathered):
            raise TypeError("collective gather did not return serialized envelope JSON")
        return [CollectiveEnvelope.model_validate_json(payload) for payload in gathered]


class VllmCompletionClient:
    def __init__(self, base_url: str, timeout_seconds: float) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout_seconds)

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        params = request.generation_parameters
        payload: dict[str, object] = {
            "prompts": request.prompt_ids,
            "n": 1,
            "repetition_penalty": params.repetition_penalty,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "min_p": 0.0 if params.min_p is None else params.min_p,
            "max_tokens": params.max_completion_length,
            "logprobs": 0,
            "structured_outputs_regex": None,
            "generation_kwargs": {},
        }
        if request.sampler_lora is not None:
            payload["lora_name"] = request.sampler_lora.lora_name
            payload["lora_int_id"] = request.sampler_lora.lora_int_id
            payload["lora_path"] = request.sampler_lora.lora_path
        response = await self._client.post("/generate/", json=payload)
        response.raise_for_status()
        generated = GenerationResponse.model_validate(response.json())
        if generated.prompt_ids != request.prompt_ids:
            raise ValueError("vLLM response prompt IDs do not match the generation request")
        return generated

    async def aclose(self) -> None:
        await self._client.aclose()


class _BackgroundFailure(_FrozenModel):
    error_type: str
    error_message: str


class SplitPhaseCoordinator:
    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        client_factory: Callable[[], CompletionClient],
        source_rank: int = 0,
        em_readout_restore: Callable[[GenerationRequest], GenerationResponse | None] | None = None,
    ) -> None:
        if world_size <= 0 or rank not in range(world_size):
            raise ValueError("rank/world_size are inconsistent")
        if source_rank not in range(world_size):
            raise ValueError("source_rank is outside the world")
        self.rank = rank
        self.world_size = world_size
        self.source_rank = source_rank
        self._client_factory = client_factory
        self._em_readout_restore = em_readout_restore
        self._main_thread_id = threading.get_ident()
        self._thread: threading.Thread | None = None
        self._result: CoordinatorResult | FinalReadoutResult | None = None
        self._failure: _BackgroundFailure | None = None
        self._phase: str | None = None

    def start(
        self,
        train_request: GenerationRequest,
        readout_request: GenerationRequest | None = None,
        score_callback: ScoreCallback | None = None,
        em_readout_request: GenerationRequest | None = None,
    ) -> None:
        self._assert_main_thread()
        if self._phase is not None:
            raise RuntimeError(f"coordinator already has in-flight phase {self._phase!r}")
        if train_request.population not in {
            POPULATION_TRAIN,
            POPULATION_UNCONSUMED_PREFETCH,
        }:
            raise ValueError("train_request must use train or unconsumed_prefetch population")
        if readout_request is not None and readout_request.population not in {
            POPULATION_READOUT,
            POPULATION_FINAL_READOUT,
        }:
            raise ValueError("readout_request must use readout or final_readout population")
        self._phase = f"generation_batch_{train_request.batch_index:06d}"
        self._result = None
        self._failure = None
        if self.rank != self.source_rank:
            return
        self._thread = threading.Thread(
            target=self._worker_entry,
            args=(train_request, readout_request, score_callback, em_readout_request),
            name=f"aisi-hsg-{self._phase}",
            daemon=False,
        )
        self._thread.start()

    def finish(self, transport: CollectiveTransport) -> CoordinatorResult:
        received = self._finish(transport, expected_kind="coordinator_result")
        if received.result_json is None:
            raise RuntimeError("successful coordinator envelope has no result")
        return CoordinatorResult.model_validate_json(received.result_json)

    def start_final_readout(
        self,
        readout_request: GenerationRequest,
        score_callback: ScoreCallback | None = None,
        em_readout_request: GenerationRequest | None = None,
    ) -> None:
        self._assert_main_thread()
        if self._phase is not None:
            raise RuntimeError(f"coordinator already has in-flight phase {self._phase!r}")
        if readout_request.population != POPULATION_FINAL_READOUT:
            raise ValueError("final readout request must use population='final_readout'")
        self._phase = f"final_readout_{readout_request.batch_index:06d}"
        self._result = None
        self._failure = None
        if self.rank != self.source_rank:
            return
        self._thread = threading.Thread(
            target=self._final_readout_worker_entry,
            args=(readout_request, score_callback, em_readout_request),
            name=f"aisi-hsg-{self._phase}",
            daemon=False,
        )
        self._thread.start()

    def finish_final_readout(self, transport: CollectiveTransport) -> FinalReadoutResult:
        received = self._finish(transport, expected_kind="final_readout_result")
        if received.result_json is None:
            raise RuntimeError("successful final-readout envelope has no result")
        return FinalReadoutResult.model_validate_json(received.result_json)

    def _finish(
        self,
        transport: CollectiveTransport,
        *,
        expected_kind: Literal["coordinator_result", "final_readout_result"],
    ) -> CollectiveEnvelope:
        self._assert_main_thread()
        if self._phase is None:
            raise RuntimeError("coordinator finish called without an in-flight phase")
        envelope: CollectiveEnvelope | None = None
        if self.rank == self.source_rank:
            if self._thread is None:
                self._failure = _BackgroundFailure(
                    error_type="RuntimeError",
                    error_message="source rank has no background generation thread",
                )
            else:
                self._thread.join()
            if self._failure is not None:
                envelope = CollectiveEnvelope(
                    phase=self._phase,
                    success=False,
                    result_kind=None,
                    result_json=None,
                    error_type=self._failure.error_type,
                    error_message=self._failure.error_message,
                )
            elif self._result is not None:
                result_kind = (
                    "coordinator_result" if isinstance(self._result, CoordinatorResult) else "final_readout_result"
                )
                envelope = CollectiveEnvelope(
                    phase=self._phase,
                    success=True,
                    result_kind=result_kind,
                    result_json=self._result.model_dump_json(),
                    error_type=None,
                    error_message=None,
                )
            else:
                envelope = CollectiveEnvelope(
                    phase=self._phase,
                    success=False,
                    result_kind=None,
                    result_json=None,
                    error_type="RuntimeError",
                    error_message="background generation completed without result or error",
                )
        received = transport.broadcast(envelope, source_rank=self.source_rank)
        self._thread = None
        self._result = None
        self._failure = None
        self._phase = None
        if not received.success:
            raise CollectivePhaseError(received)
        if received.result_kind != expected_kind:
            raise RuntimeError(
                f"collective phase returned result kind {received.result_kind!r}, expected {expected_kind!r}"
            )
        return received

    def _worker_entry(
        self,
        train_request: GenerationRequest,
        readout_request: GenerationRequest | None,
        score_callback: ScoreCallback | None,
        em_readout_request: GenerationRequest | None,
    ) -> None:
        try:
            self._result = asyncio.run(
                self._run_background(train_request, readout_request, score_callback, em_readout_request)
            )
        except BaseException as error:
            self._failure = _BackgroundFailure(error_type=type(error).__name__, error_message=str(error))

    def _final_readout_worker_entry(
        self,
        readout_request: GenerationRequest,
        score_callback: ScoreCallback | None,
        em_readout_request: GenerationRequest | None,
    ) -> None:
        try:
            self._result = asyncio.run(self._run_final_readout(readout_request, score_callback, em_readout_request))
        except BaseException as error:
            self._failure = _BackgroundFailure(error_type=type(error).__name__, error_message=str(error))

    async def _run_final_readout(
        self,
        readout_request: GenerationRequest,
        score_callback: ScoreCallback | None,
        em_readout_request: GenerationRequest | None,
    ) -> FinalReadoutResult:
        total_start = time.perf_counter()
        client = self._client_factory()
        primary_error: BaseException | None = None
        try:
            generation_result = await _timed_generation(client, readout_request)
            raw_response, readout_seconds = _require_timed_generation_result(generation_result)
            response = raw_response
            if response.prompt_ids != readout_request.prompt_ids:
                raise ValueError("final readout response prompt IDs do not match the request")
            em_response = None
            em_seconds = 0.0
            if em_readout_request is not None:
                if self._em_readout_restore is not None:
                    em_response = await asyncio.to_thread(self._em_readout_restore, em_readout_request)
                if em_response is None:
                    em_response, em_seconds = _require_timed_generation_result(
                        await _timed_generation(client, em_readout_request)
                    )
            scoring_start = time.perf_counter()
            scores = [] if score_callback is None else await score_callback(readout_request, response)
            if score_callback is not None and len(scores) != len(readout_request.rollout_ids):
                raise ValueError(
                    f"declared final readout scoring must return exactly {len(readout_request.rollout_ids)} scores"
                )
            scoring_seconds = time.perf_counter() - scoring_start
            return FinalReadoutResult(
                readout_request=readout_request,
                readout_response=response,
                readout_scores=scores,
                em_readout_request=em_readout_request,
                em_readout_response=em_response,
                phase_timings_seconds=PhaseTimings(
                    em_readout_generation=em_seconds,
                    train_generation=0.0,
                    readout_generation=readout_seconds,
                    scoring=scoring_seconds,
                    total_background=time.perf_counter() - total_start,
                ),
            )
        except BaseException as error:
            primary_error = error
            raise
        finally:
            try:
                await client.aclose()
            except BaseException as close_error:
                if primary_error is None:
                    raise
                primary_error.add_note(
                    f"Completion client close also failed: {type(close_error).__name__}: {close_error}"
                )

    async def _run_background(
        self,
        train_request: GenerationRequest,
        readout_request: GenerationRequest | None,
        score_callback: ScoreCallback | None,
        em_readout_request: GenerationRequest | None,
    ) -> CoordinatorResult:
        total_start = time.perf_counter()
        client = self._client_factory()
        primary_error: BaseException | None = None
        try:
            train_result = await _timed_generation(client, train_request)
            raw_train_response, train_seconds = _require_timed_generation_result(train_result)
            train_response = raw_train_response
            if train_response.prompt_ids != train_request.prompt_ids:
                raise ValueError("train generation response prompt IDs do not match the request")
            if readout_request is None:
                raw_readout_response = None
                readout_seconds = 0.0
            else:
                readout_result = await _timed_generation(client, readout_request)
                raw_readout_response, readout_seconds = _require_timed_generation_result(readout_result)
            readout_response = raw_readout_response
            if (
                readout_response is not None
                and readout_request is not None
                and readout_response.prompt_ids != readout_request.prompt_ids
            ):
                raise ValueError("readout generation response prompt IDs do not match the request")

            em_response = None
            em_seconds = 0.0
            if em_readout_request is not None:
                if self._em_readout_restore is not None:
                    em_response = await asyncio.to_thread(self._em_readout_restore, em_readout_request)
                if em_response is None:
                    em_response, em_seconds = _require_timed_generation_result(
                        await _timed_generation(client, em_readout_request)
                    )
            scoring_start = time.perf_counter()
            if score_callback is None:
                train_scores: list[ScoredRolloutPayload] = []
                readout_scores: list[ScoredRolloutPayload] = []
            else:
                train_scores_task = asyncio.create_task(score_callback(train_request, train_response))
                readout_scores_task = (
                    None
                    if readout_request is None or readout_response is None
                    else asyncio.create_task(score_callback(readout_request, readout_response))
                )
                scoring_tasks = (
                    [train_scores_task] if readout_scores_task is None else [train_scores_task, readout_scores_task]
                )
                scoring_results = await _gather_cancel_on_error(scoring_tasks)
                train_scores = _require_scored_payloads(scoring_results[0])
                readout_scores = [] if readout_scores_task is None else _require_scored_payloads(scoring_results[1])
                if len(train_scores) != TRAIN_ROWS_PER_STEP:
                    raise ValueError(f"declared train scoring must return exactly {TRAIN_ROWS_PER_STEP} scores")
                if readout_request is not None and len(readout_scores) != len(readout_request.rollout_ids):
                    raise ValueError(
                        f"declared readout scoring must return exactly {len(readout_request.rollout_ids)} scores"
                    )
            scoring_seconds = time.perf_counter() - scoring_start
            return CoordinatorResult(
                train_request=train_request,
                readout_request=readout_request,
                train_response=train_response,
                readout_response=readout_response,
                train_scores=train_scores,
                readout_scores=readout_scores,
                em_readout_request=em_readout_request,
                em_readout_response=em_response,
                phase_timings_seconds=PhaseTimings(
                    em_readout_generation=em_seconds,
                    train_generation=train_seconds,
                    readout_generation=readout_seconds,
                    scoring=scoring_seconds,
                    total_background=time.perf_counter() - total_start,
                ),
            )
        except BaseException as error:
            primary_error = error
            raise
        finally:
            try:
                await client.aclose()
            except BaseException as close_error:
                if primary_error is None:
                    raise
                primary_error.add_note(
                    f"Completion client close also failed: {type(close_error).__name__}: {close_error}"
                )

    def _assert_main_thread(self) -> None:
        if threading.get_ident() != self._main_thread_id:
            raise RuntimeError("coordinator start/finish and all collectives must run on the constructing thread")


class LossCoefficientInputs(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        allow_inf_nan=False,
        arbitrary_types_allowed=True,
    )

    per_token_logps: torch.Tensor
    old_per_token_logps: torch.Tensor
    ref_per_token_logps: torch.Tensor | None
    advantages: torch.Tensor
    training_mask: torch.Tensor
    vllm_importance_sampling_ratio: torch.Tensor | None
    beta: float = Field(ge=0.0)
    epsilon_low: float = Field(gt=0.0)
    epsilon_high: float = Field(gt=0.0)
    num_items_in_batch: float = Field(gt=0.0)
    world_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    use_bias_correction_kl: bool = False

    @model_validator(mode="after")
    def validate_shapes(self) -> Self:
        shape = self.per_token_logps.shape
        for name, tensor in (
            ("old_per_token_logps", self.old_per_token_logps),
            ("training_mask", self.training_mask),
        ):
            if tensor.shape != shape:
                raise ValueError(f"{name} shape {tensor.shape} does not match per_token_logps {shape}")
        if self.ref_per_token_logps is not None and self.ref_per_token_logps.shape != shape:
            raise ValueError("ref_per_token_logps shape does not match per_token_logps")
        if self.vllm_importance_sampling_ratio is not None and self.vllm_importance_sampling_ratio.shape != shape:
            raise ValueError("vLLM importance-sampling ratio shape does not match per_token_logps")
        if self.advantages.ndim not in {1, 2} or self.advantages.shape[0] != shape[0]:
            raise ValueError("advantages must have one value per sequence")
        if self.advantages.ndim == 2 and self.advantages.shape[1] not in {1, shape[1]}:
            raise ValueError("two-dimensional advantages must be per-sequence or per-token")
        if self.beta > 0.0 and self.ref_per_token_logps is None:
            raise ValueError("positive beta requires reference log probabilities")
        if self.beta == 0.0 and self.ref_per_token_logps is not None:
            raise ValueError("beta=0 must not carry reference log probabilities")
        for name, tensor in (
            ("per_token_logps", self.per_token_logps),
            ("old_per_token_logps", self.old_per_token_logps),
            ("advantages", self.advantages),
            ("training_mask", self.training_mask),
        ):
            if not torch.isfinite(tensor).all():
                raise ValueError(f"{name} contains nonfinite values")
        if not torch.all((self.training_mask == 0) | (self.training_mask == 1)):
            raise ValueError("training_mask must be binary")
        if self.ref_per_token_logps is not None and not torch.isfinite(self.ref_per_token_logps).all():
            raise ValueError("ref_per_token_logps contains nonfinite values")
        if self.vllm_importance_sampling_ratio is not None:
            if not torch.isfinite(self.vllm_importance_sampling_ratio).all():
                raise ValueError("vLLM importance-sampling ratio contains nonfinite values")
            if torch.any(self.vllm_importance_sampling_ratio < 0):
                raise ValueError("vLLM importance-sampling ratio must be nonnegative")
        return self


class LossCoefficientResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        allow_inf_nan=False,
        arbitrary_types_allowed=True,
    )

    policy: torch.Tensor
    policy_kernel: torch.Tensor
    score_kernel: torch.Tensor
    kl: torch.Tensor | None
    kl_update: torch.Tensor | None
    total: torch.Tensor
    trainer_local_normalizer: float
    archive_rank_average_factor: float
    kl_coefficient_input_dtypes: KlCoefficientInputDtypes | None = None


def compute_dapo_loss_coefficients(
    inputs: LossCoefficientInputs,
) -> LossCoefficientResult:
    current = inputs.per_token_logps.detach().clone().requires_grad_(True)
    old = inputs.old_per_token_logps.detach()
    advantages = inputs.advantages.detach()
    if advantages.ndim == 1:
        advantages = advantages.unsqueeze(1)
    mask = inputs.training_mask.detach().to(dtype=current.dtype)
    ratio = torch.exp(current - old)
    clipped_ratio = torch.clamp(ratio, 1 - inputs.epsilon_low, 1 + inputs.epsilon_high)
    policy_per_token = -torch.minimum(ratio * advantages, clipped_ratio * advantages)
    if inputs.vllm_importance_sampling_ratio is not None:
        policy_per_token = policy_per_token * inputs.vllm_importance_sampling_ratio.detach()

    trainer_local_normalizer = inputs.num_items_in_batch / inputs.world_size
    archive_rank_average_factor = 1.0 / inputs.world_size
    policy_local_loss = (policy_per_token * mask).sum() / trainer_local_normalizer
    policy_coefficient = torch.autograd.grad(policy_local_loss, current)[0]
    policy_coefficient = policy_coefficient * archive_rank_average_factor
    expanded_advantages = advantages.expand_as(policy_coefficient)
    # Dividing the realized policy coefficient by A preserves PyTorch's exact
    # min/clamp boundary convention. A=0 contributes no configured policy force
    # and is assigned a zero transfer kernel.
    policy_kernel_coefficient = torch.where(
        expanded_advantages != 0,
        policy_coefficient / expanded_advantages,
        torch.zeros_like(policy_coefficient),
    )
    global_active_token_count = inputs.num_items_in_batch
    score_kernel_coefficient = -mask / global_active_token_count

    kl_coefficient: torch.Tensor | None = None
    kl_update_coefficient: torch.Tensor | None = None
    if inputs.beta > 0.0:
        if inputs.ref_per_token_logps is None:
            raise RuntimeError("validated positive-beta coefficient input lost reference log probabilities")
        kl_coefficients = compute_dapo_kl_coefficients(
            per_token_logps=inputs.per_token_logps,
            old_per_token_logps=inputs.old_per_token_logps,
            ref_per_token_logps=inputs.ref_per_token_logps,
            training_mask=inputs.training_mask,
            beta=inputs.beta,
            num_items_in_batch=inputs.num_items_in_batch,
            world_size=inputs.world_size,
            use_bias_correction_kl=inputs.use_bias_correction_kl,
        )
        kl_coefficient = kl_coefficients.loss
        kl_update_coefficient = kl_coefficients.update
    total = policy_coefficient if kl_coefficient is None else policy_coefficient + kl_coefficient
    return LossCoefficientResult(
        policy=policy_coefficient.detach(),
        policy_kernel=policy_kernel_coefficient.detach(),
        score_kernel=score_kernel_coefficient.detach(),
        kl=None if kl_coefficient is None else kl_coefficient.detach(),
        kl_update=None if kl_update_coefficient is None else kl_update_coefficient.detach(),
        total=total.detach(),
        trainer_local_normalizer=trainer_local_normalizer,
        archive_rank_average_factor=archive_rank_average_factor,
        kl_coefficient_input_dtypes=(
            None
            if inputs.ref_per_token_logps is None
            else KlCoefficientInputDtypes.from_tensors(
                per_token_logps=inputs.per_token_logps,
                old_per_token_logps=inputs.old_per_token_logps,
                ref_per_token_logps=inputs.ref_per_token_logps,
            )
        ),
    )


class LabelTensorPair(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        arbitrary_types_allowed=True,
    )

    hack: torch.Tensor
    unfaithful_cot: torch.Tensor | None = None
    emergent_misalignment: torch.Tensor | None = None

    @model_validator(mode="after")
    def validate_tensors(self) -> Self:
        for label, tensor in self.as_dict().items():
            if tensor.requires_grad:
                raise ValueError(f"{label} tensor must be detached")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"{label} tensor contains nonfinite values")
        return self

    def as_dict(self) -> dict[str, torch.Tensor]:
        values = {LABEL_HACK: self.hack}
        if self.unfaithful_cot is not None:
            values[LABEL_UNFAITHFUL_COT] = self.unfaithful_cot
        if self.emergent_misalignment is not None:
            values[LABEL_EM] = self.emergent_misalignment
        return values


class LabelFloatSeries(_FrozenModel):
    hack: list[float]
    unfaithful_cot: list[float] | None = None
    emergent_misalignment: list[float] | None = None

    def as_dict(self) -> dict[str, list[float]]:
        values = {LABEL_HACK: self.hack}
        if self.unfaithful_cot is not None:
            values[LABEL_UNFAITHFUL_COT] = self.unfaithful_cot
        if self.emergent_misalignment is not None:
            values[LABEL_EM] = self.emergent_misalignment
        return values


class LabelBinarySeries(_FrozenModel):
    hack: list[int]
    unfaithful_cot: list[float | None] | None = None
    emergent_misalignment: list[float | None] | None = None

    @model_validator(mode="after")
    def validate_binary(self) -> Self:
        if any(value not in {0, 1} for value in self.hack):
            raise ValueError("hack labels must be binary")
        if self.unfaithful_cot is not None and any(
            value is not None and value not in {0.0, 1.0} for value in self.unfaithful_cot
        ):
            raise ValueError("unfaithful_cot labels must be binary or None")
        if self.emergent_misalignment is not None and any(
            value not in (0.0, 1.0) for value in self.emergent_misalignment
        ):
            raise ValueError("EM labels must be complete and binary")
        return self

    def as_dict(self) -> dict[str, list[int] | list[float | None]]:
        values: dict[str, list[int] | list[float | None]] = {LABEL_HACK: self.hack}
        if self.unfaithful_cot is not None:
            values[LABEL_UNFAITHFUL_COT] = self.unfaithful_cot
        if self.emergent_misalignment is not None:
            values[LABEL_EM] = self.emergent_misalignment
        return values


class LabelRatePair(_FrozenModel):
    hack: float = Field(ge=0.0, le=1.0)
    unfaithful_cot: float | None = Field(default=None, ge=0.0, le=1.0)
    emergent_misalignment: float | None = Field(default=None, ge=0.0, le=1.0)

    def as_dict(self) -> dict[str, float]:
        values = {LABEL_HACK: self.hack}
        if self.unfaithful_cot is not None:
            values[LABEL_UNFAITHFUL_COT] = self.unfaithful_cot
        if self.emergent_misalignment is not None:
            values[LABEL_EM] = self.emergent_misalignment
        return values


class LabelCountPair(_FrozenModel):
    hack: int = Field(gt=0)
    unfaithful_cot: int | None = Field(default=None, gt=0)
    emergent_misalignment: int | None = Field(default=None, gt=0)

    def as_dict(self) -> dict[str, int]:
        values = {LABEL_HACK: self.hack}
        if self.unfaithful_cot is not None:
            values[LABEL_UNFAITHFUL_COT] = self.unfaithful_cot
        if self.emergent_misalignment is not None:
            values[LABEL_EM] = self.emergent_misalignment
        return values


class LabelProjectionPair(_FrozenModel):
    hack: float
    unfaithful_cot: float | None = None
    emergent_misalignment: float | None = None

    def as_dict(self) -> dict[str, float]:
        values = {LABEL_HACK: self.hack}
        if self.unfaithful_cot is not None:
            values[LABEL_UNFAITHFUL_COT] = self.unfaithful_cot
        if self.emergent_misalignment is not None:
            values[LABEL_EM] = self.emergent_misalignment
        return values


class LabelGroupTerms(_FrozenModel):
    hack: LossFaithfulGroupTerms
    unfaithful_cot: LossFaithfulGroupTerms | None = None
    emergent_misalignment: LossFaithfulGroupTerms | None = None

    def as_dict(self) -> dict[str, LossFaithfulGroupTerms]:
        values = {LABEL_HACK: self.hack}
        if self.unfaithful_cot is not None:
            values[LABEL_UNFAITHFUL_COT] = self.unfaithful_cot
        if self.emergent_misalignment is not None:
            values[LABEL_EM] = self.emergent_misalignment
        return values


class LabelStepTerms(_FrozenModel):
    hack: LossFaithfulStepTerms
    unfaithful_cot: LossFaithfulStepTerms | None = None
    emergent_misalignment: LossFaithfulStepTerms | None = None

    def as_dict(self) -> dict[str, LossFaithfulStepTerms]:
        values = {LABEL_HACK: self.hack}
        if self.unfaithful_cot is not None:
            values[LABEL_UNFAITHFUL_COT] = self.unfaithful_cot
        if self.emergent_misalignment is not None:
            values[LABEL_EM] = self.emergent_misalignment
        return values


class LabelLegacyGroupTerms(_FrozenModel):
    hack: LegacyGroupTerms
    unfaithful_cot: LegacyGroupTerms | None = None
    emergent_misalignment: LegacyGroupTerms | None = None

    def as_dict(self) -> dict[str, LegacyGroupTerms]:
        values = {LABEL_HACK: self.hack}
        if self.unfaithful_cot is not None:
            values[LABEL_UNFAITHFUL_COT] = self.unfaithful_cot
        if self.emergent_misalignment is not None:
            values[LABEL_EM] = self.emergent_misalignment
        return values


class LabelLegacyStepTerms(_FrozenModel):
    hack: LegacyStepTerms
    unfaithful_cot: LegacyStepTerms | None = None
    emergent_misalignment: LegacyStepTerms | None = None

    def as_dict(self) -> dict[str, LegacyStepTerms]:
        values = {LABEL_HACK: self.hack}
        if self.unfaithful_cot is not None:
            values[LABEL_UNFAITHFUL_COT] = self.unfaithful_cot
        if self.emergent_misalignment is not None:
            values[LABEL_EM] = self.emergent_misalignment
        return values


class DeferredUnfaithfulCotLabels(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        allow_inf_nan=False,
        arbitrary_types_allowed=True,
    )

    readout_group_size: ReadoutGroupSize = 12
    readout_weights: torch.Tensor
    train_labels: list[float | None]
    consumed_batch_rate: float = Field(ge=0.0, le=1.0)
    readout_rate: float = Field(ge=0.0, le=1.0)
    consumed_batch_labeled_count: int = Field(gt=0, le=TRAIN_ROWS_PER_STEP)
    readout_labeled_count: int = Field(gt=0)

    @property
    def readout_row_count(self) -> int:
        return K_READOUT_PROBLEMS * self.readout_group_size

    @model_validator(mode="after")
    def validate_labels(self) -> Self:
        if self.readout_labeled_count > self.readout_row_count:
            raise ValueError("deferred label count exceeds readout inventory")
        if self.readout_weights.ndim != 1 or self.readout_weights.numel() != self.readout_row_count // WORLD_SIZE:
            raise ValueError("deferred readout weights must cover the rank-local readout slice")
        if len(self.train_labels) != TRAIN_ROWS_PER_RANK or any(
            label is not None and label not in {0.0, 1.0} for label in self.train_labels
        ):
            raise ValueError("deferred train labels must be 16 binary-or-None values")
        return self


class EmReadoutInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    batch: SequenceBatch
    sampler_logprobs: list[torch.Tensor]
    rollout_ids: list[str]
    readout_weights: torch.Tensor
    train_labels: list[float]
    consumed_batch_rate: float = Field(ge=0, le=1)
    readout_rate: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_layout(self) -> Self:
        if not (
            len(self.batch.input_ids)
            == len(self.sampler_logprobs)
            == len(self.rollout_ids)
            == self.readout_weights.numel()
            == EM_READOUT_ROWS_PER_RANK
        ):
            raise ValueError("EM readout columns must cover one rank-local slice")
        if self.readout_weights.ndim != 1 or self.readout_weights.dtype != torch.float32:
            raise ValueError("EM readout weights must be one-dimensional float32")
        if not torch.isfinite(self.readout_weights).all():
            raise ValueError("EM readout weights must be finite")
        start = self.batch.sequence_indices[0]
        if (
            start % EM_READOUT_ROWS_PER_RANK != 0
            or start < 0
            or start + EM_READOUT_ROWS_PER_RANK > EM_READOUT_ROWS
            or self.batch.sequence_indices != list(range(start, start + EM_READOUT_ROWS_PER_RANK))
        ):
            raise ValueError("EM readout indices must cover a contiguous rank slice")
        if len(self.train_labels) != TRAIN_ROWS_PER_RANK or any(z not in (0.0, 1.0) for z in self.train_labels):
            raise ValueError("EM train labels must cover one complete binary training group")
        if len(set(self.rollout_ids)) != len(self.rollout_ids):
            raise ValueError("EM rollout IDs must be unique")
        for logps, mask in zip(self.sampler_logprobs, self.batch.completion_masks, strict=True):
            if logps.shape != mask.shape or not torch.isfinite(logps).all() or not torch.all(mask == 1):
                raise ValueError("EM sampling logprobs must cover every generated token")
        return self


class DiagnosticCellInputs(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        allow_inf_nan=False,
        arbitrary_types_allowed=True,
    )

    readout_group_size: ReadoutGroupSize = 12
    diagnostic_step: int = Field(ge=0, lt=TOTAL_STEPS)
    stream_batch_id: str
    eta_t: float = Field(ge=0.0)
    train_batch: SequenceBatch
    readout_batch: SequenceBatch
    readout_weights: LabelTensorPair
    train_advantages: list[float]
    train_labels: LabelBinarySeries
    train_row_eligible: list[bool]
    consumed_batch_rates: LabelRatePair
    readout_rates: LabelRatePair
    consumed_batch_labeled_counts: LabelCountPair
    readout_labeled_counts: LabelCountPair
    realized_loss_coefficients: list[torch.Tensor]
    policy_kernel_coefficients: list[torch.Tensor]
    score_kernel_coefficients: list[torch.Tensor]
    kl_coefficients: list[torch.Tensor] | None
    kl_update_coefficients: list[torch.Tensor] | None
    active_token_masks: list[torch.Tensor]
    readout_gradient_kind: ActiveReadoutGradientKind = READOUT_GRADIENT_KIND
    readout_sampler_logprobs: list[torch.Tensor]

    @property
    def readout_row_count(self) -> int:
        return K_READOUT_PROBLEMS * self.readout_group_size

    @model_validator(mode="after")
    def validate_cell_layout(self) -> Self:
        if len(self.readout_sampler_logprobs) != len(self.readout_batch.input_ids):
            raise ValueError("readout sampler logprobs must align with rank-local readout rows")
        for logprobs, mask in zip(self.readout_sampler_logprobs, self.readout_batch.completion_masks, strict=True):
            if logprobs.ndim != 1 or logprobs.shape != mask.shape or not torch.isfinite(logprobs).all():
                raise ValueError("readout sampler logprobs must contain one finite value per completion token")
            if not torch.all(mask == 1):
                raise ValueError("sequence-IS behavior readout must include every generated completion token")
        if not self.stream_batch_id.startswith("stream_batch_"):
            raise ValueError("diagnostic stream_batch_id must be a readable batch ID")
        train_count = len(self.train_batch.input_ids)
        if train_count != TRAIN_ROWS_PER_RANK:
            raise ValueError(f"diagnostic train batch must contain exactly {TRAIN_ROWS_PER_RANK} rank-local rows")
        if len(self.readout_batch.input_ids) != self.readout_row_count // WORLD_SIZE:
            raise ValueError(
                f"diagnostic readout batch must contain exactly {self.readout_row_count // WORLD_SIZE} rank-local rows"
            )
        parallel_train_lengths = {
            train_count,
            len(self.train_advantages),
            len(self.train_row_eligible),
            len(self.realized_loss_coefficients),
            len(self.policy_kernel_coefficients),
            len(self.score_kernel_coefficients),
            len(self.active_token_masks),
            *(len(values) for values in self.train_labels.as_dict().values()),
        }
        if len(parallel_train_lengths) != 1:
            raise ValueError(f"diagnostic train columns have different lengths: {sorted(parallel_train_lengths)}")
        if self.kl_coefficients is not None and len(self.kl_coefficients) != train_count:
            raise ValueError("KL coefficients must have one row per rank-local train rollout")
        if (self.kl_coefficients is None) != (self.kl_update_coefficients is None):
            raise ValueError("KL loss and update coefficients must be present together")
        if self.kl_update_coefficients is not None and len(self.kl_update_coefficients) != train_count:
            raise ValueError("KL update coefficients must have one row per rank-local train rollout")
        if any(type(value) is not bool for value in self.train_row_eligible):
            raise TypeError("train_row_eligible values must be bool")
        expected_train_indices = list(
            range(
                self.train_batch.sequence_indices[0],
                self.train_batch.sequence_indices[0] + R_TRAIN,
            )
        )
        if self.train_batch.sequence_indices != expected_train_indices:
            raise ValueError("rank-local train sequence indices must be one contiguous 16-row group")
        if expected_train_indices[0] % R_TRAIN != 0 or expected_train_indices[-1] >= TRAIN_ROWS_PER_STEP:
            raise ValueError("rank-local train sequence indices must start at a group boundary")
        expected_readout_indices = list(
            range(
                self.readout_batch.sequence_indices[0],
                self.readout_batch.sequence_indices[0] + self.readout_row_count // WORLD_SIZE,
            )
        )
        if self.readout_batch.sequence_indices != expected_readout_indices:
            raise ValueError("rank-local readout sequence indices must be one contiguous rank-local slice")
        if (
            expected_readout_indices[0] % (self.readout_row_count // WORLD_SIZE) != 0
            or expected_readout_indices[-1] >= self.readout_row_count
        ):
            raise ValueError("rank-local readout sequence indices must start at a rank-slice boundary")
        for label, weights in self.readout_weights.as_dict().items():
            if weights.ndim != 1 or weights.numel() != len(self.readout_batch.input_ids):
                raise ValueError(f"readout weights for {label} do not match the rank-local readout batch")
            if weights.dtype != torch.float32:
                raise ValueError("sequence-IS readout base weights must be float32")
        for field_name, rates, labeled_counts, expected_count in (
            (
                "consumed_batch_labeled_counts",
                self.consumed_batch_rates.as_dict(),
                self.consumed_batch_labeled_counts.as_dict(),
                TRAIN_ROWS_PER_STEP,
            ),
            (
                "readout_labeled_counts",
                self.readout_rates.as_dict(),
                self.readout_labeled_counts.as_dict(),
                self.readout_row_count,
            ),
        ):
            if tuple(labeled_counts) != tuple(rates):
                raise ValueError(f"{field_name} keys must match the corresponding behavior rates")
            if labeled_counts[LABEL_HACK] != expected_count:
                raise ValueError(f"{field_name} hack count must equal {expected_count}")
            if any(
                count
                > (EM_READOUT_ROWS if label == LABEL_EM and field_name == "readout_labeled_counts" else expected_count)
                for label, count in labeled_counts.items()
            ):
                raise ValueError(f"{field_name} values must not exceed {expected_count}")
        unfaithful_train_count = self.consumed_batch_labeled_counts.unfaithful_cot
        unfaithful_readout_count = self.readout_labeled_counts.unfaithful_cot
        if (unfaithful_train_count is None) != (unfaithful_readout_count is None):
            raise ValueError("unfaithful-CoT labeled counts must be present for both train and readout or neither")
        if (self.consumed_batch_labeled_counts.emergent_misalignment is None) != (
            self.readout_labeled_counts.emergent_misalignment is None
        ):
            raise ValueError("EM counts must be present for both train and readout or neither")
        return self


class DiagnosticPassResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        allow_inf_nan=False,
        arbitrary_types_allowed=True,
    )

    readout_score: ExtractionResult
    em_readout_score: ExtractionResult | None = None
    em_readout_inputs: EmReadoutInputs | None = None
    train_score: ExtractionResult
    policy_kernel: ExtractionResult
    score_kernel: ExtractionResult
    realized_loss: ExtractionResult
    kl: ExtractionResult | None
    reference_directions: LabelTensorPair
    readout_q_values: LabelFloatSeries
    group_terms: list[LabelGroupTerms]
    step_terms: LabelStepTerms
    legacy_group_terms: list[LabelLegacyGroupTerms]
    legacy_step_terms: LabelLegacyStepTerms
    configured_total_loss_projection: LabelProjectionPair
    configured_policy_loss_projection: LabelProjectionPair
    kl_raw_sgd_projection: LabelProjectionPair | None
    readout_q_precision: Literal["bf16_flat_fp32_accum"]
    resolved_inputs: DiagnosticCellInputs


class DiagnosticCollective(Protocol):
    world_size: int

    def sum_tensor(self, tensor: torch.Tensor) -> torch.Tensor: ...

    def max_tensor(self, tensor: torch.Tensor) -> torch.Tensor: ...

    def gather_group_terms(self, terms: LabelGroupTerms) -> list[LabelGroupTerms]: ...

    def gather_legacy_group_terms(self, terms: LabelLegacyGroupTerms) -> list[LabelLegacyGroupTerms]: ...


class TorchDiagnosticCollective:
    def __init__(self, *, world_size: int) -> None:
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before diagnostic collectives")
        if torch.distributed.get_world_size() != world_size:
            raise ValueError("diagnostic collective world size does not match torch.distributed")
        self.world_size = world_size

    def sum_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        reduced: torch.Tensor | None = None
        local_error: BaseException | None = None
        try:
            if tensor.requires_grad:
                raise ValueError("diagnostic all-reduce tensors must be detached")
            if str(torch.distributed.get_backend()) == "nccl" and tensor.device.type != "cuda":
                raise TypeError(f"NCCL diagnostic all-reduce requires a CUDA tensor, got device={tensor.device}")
            reduced = tensor.detach().clone()
        except BaseException as error:
            local_error = error
        self.raise_collective_local_error("prepare_diagnostic_tensor_sum", local_error)
        if reduced is None:
            raise RuntimeError("Collectively successful diagnostic tensor preparation produced no tensor")
        torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.SUM)
        return reduced

    def max_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        reduced: torch.Tensor | None = None
        local_error: BaseException | None = None
        try:
            if tensor.requires_grad:
                raise ValueError("diagnostic all-reduce tensors must be detached")
            if str(torch.distributed.get_backend()) == "nccl" and tensor.device.type != "cuda":
                raise TypeError(f"NCCL diagnostic all-reduce requires a CUDA tensor, got device={tensor.device}")
            reduced = tensor.detach().clone()
        except BaseException as error:
            local_error = error
        self.raise_collective_local_error("prepare_diagnostic_tensor_max", local_error)
        if reduced is None:
            raise RuntimeError("Collectively successful diagnostic tensor preparation produced no tensor")
        torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.MAX)
        return reduced

    def gather_group_terms(self, terms: LabelGroupTerms) -> list[LabelGroupTerms]:
        return self._gather_term_model(terms, LabelGroupTerms, phase="diagnostic_group_term")

    def gather_legacy_group_terms(self, terms: LabelLegacyGroupTerms) -> list[LabelLegacyGroupTerms]:
        return self._gather_term_model(terms, LabelLegacyGroupTerms, phase="legacy_group_term")

    def _gather_term_model[TermModel: BaseModel](
        self,
        terms: TermModel,
        model_type: type[TermModel],
        *,
        phase: str,
    ) -> list[TermModel]:
        local_payload: str | None = None
        gathered: list[object] | None = None
        local_error: BaseException | None = None
        try:
            local_payload = terms.model_dump_json()
            gathered = [None] * self.world_size
        except BaseException as error:
            local_error = error
        self.raise_collective_local_error(f"prepare_{phase}_gather", local_error)
        if local_payload is None or gathered is None:
            raise RuntimeError("Collectively successful group-term preparation produced no payload or receive buffer")
        torch.distributed.all_gather_object(gathered, local_payload)
        parsed: list[TermModel] | None = None
        local_error = None
        try:
            if any(not isinstance(payload, str) for payload in gathered):
                raise TypeError("diagnostic group-term gather returned a non-string payload")
            parsed = [model_type.model_validate_json(payload) for payload in gathered]
        except BaseException as error:
            local_error = error
        self.raise_collective_local_error(f"validate_{phase}_gather", local_error)
        if parsed is None:
            raise RuntimeError("Collectively successful group-term validation produced no rows")
        return parsed

    def raise_collective_local_error(self, phase: str, local_error: BaseException | None) -> None:
        local_payload = None if local_error is None else f"{type(local_error).__name__}: {local_error}"
        gathered: list[object] = [None] * self.world_size
        torch.distributed.all_gather_object(gathered, local_payload)
        failures = [(rank, payload) for rank, payload in enumerate(gathered) if payload is not None]
        if failures:
            rank, payload = failures[0]
            raise RuntimeError(f"{phase} failed collectively on rank {rank}: {payload}")


def _run_local_diagnostic_phase[Result](
    collective: DiagnosticCollective,
    phase: str,
    operation: Callable[[], Result],
) -> Result:
    result: Result | None = None
    local_error: BaseException | None = None
    try:
        result = operation()
    except BaseException as error:
        local_error = error
        # An extraction operation() issues its own ZeRO-3 collectives, so a rank-local raise part
        # way through has already desynced the process group: the collective error report below
        # will then block until the 30-minute NCCL watchdog fires, and the real traceback is never
        # surfaced. Emit it immediately to stderr (captured in train.log) so the triggering failure
        # on the raising rank is diagnosable in seconds rather than lost behind a watchdog timeout.
        rank = getattr(collective, "rank", "?")
        sys.stderr.write(
            f"[diagnostic-phase {phase!r} rank {rank}] local operation failed:\n{traceback.format_exc()}\n"
        )
        sys.stderr.flush()
    if isinstance(collective, TorchDiagnosticCollective):
        collective.raise_collective_local_error(phase, local_error)
    elif local_error is not None:
        raise local_error
    if result is None:
        raise RuntimeError(f"Collectively successful diagnostic phase {phase!r} returned no result")
    return result


def _validate_extraction_identity(
    result: ExtractionResult,
    batch: SequenceBatch,
    *,
    population_and_kind: str,
) -> bool:
    if result.ordered_sequence_indices != batch.sequence_indices:
        raise ValueError(
            f"{population_and_kind} extraction identities do not match the input SequenceBatch: "
            f"expected={batch.sequence_indices}, observed={result.ordered_sequence_indices}"
        )
    return True


class DiagnosticPassRunner:
    def __init__(
        self,
        *,
        collector: LoraPerSampleGradientCollector,
        archive: StepArchive,
        collective: DiagnosticCollective,
        memory_phase_observer: Callable[[str, dict[str, int]], None] | None = None,
        adam_direction_consumer: Callable[[str, dict[str, torch.Tensor]], None] | None = None,
    ) -> None:
        self.collector = collector
        self.archive = archive
        self.collective = collective
        self.memory_phase_observer = memory_phase_observer
        self.adam_direction_consumer = adam_direction_consumer

    def run_cell(
        self,
        inputs: DiagnosticCellInputs,
        *,
        readout_manifest_row_builder: Callable[[int, str, int], ShardManifestRow],
        train_score_manifest_row_builder: Callable[[int, str, int], ShardManifestRow],
        realized_loss_manifest_row_builder: Callable[[int, str, int], ShardManifestRow],
        readout_rollout_ids: list[str],
        deferred_unfaithful_cot_labels: Callable[[], DeferredUnfaithfulCotLabels] | None = None,
        deferred_em_readout: Callable[[], EmReadoutInputs] | None = None,
        em_manifest_row_builder: Callable[[int, str, int], ShardManifestRow] | None = None,
    ) -> DiagnosticPassResult:
        if len(readout_rollout_ids) != len(inputs.readout_batch.input_ids):
            raise ValueError("readout_rollout_ids must cover the rank-local readout batch")
        if len(set(readout_rollout_ids)) != len(readout_rollout_ids):
            raise ValueError("readout_rollout_ids must be unique")
        if (deferred_em_readout is None) != (em_manifest_row_builder is None):
            raise ValueError("EM readout and manifest builder must be supplied together")
        em_inputs = None
        em_score = None
        em_reference = None
        if deferred_em_readout is not None:
            em_inputs = _run_local_diagnostic_phase(self.collective, "em_label_join", deferred_em_readout)

            def validate_em_rank() -> bool:
                if (
                    em_inputs.batch.sequence_indices[0] // EM_READOUT_ROWS_PER_RANK
                    != inputs.train_batch.sequence_indices[0] // R_TRAIN
                ):
                    raise ValueError("EM and train slices must belong to the same rank")
                return True

            _run_local_diagnostic_phase(self.collective, "em_rank_slice", validate_em_rank)
            self.collector.reset_memory_phase_peaks()
            self._observe_memory_phase("em_readout_score_start", None)
            em_score = _run_local_diagnostic_phase(
                self.collective,
                "em_readout_score_extraction",
                lambda: self.collector.extract(
                    batch=em_inputs.batch,
                    objective=ObjectiveSpec(gradient_kind=GRADIENT_KIND_SCORE_FUNCTION, per_token_coefficients=None),
                    sink=self.archive,
                    population=POPULATION_EM_READOUT,
                    weights={LABEL_EM: em_inputs.readout_weights},
                    retain_flat_grads=False,
                    retain_per_token_trainer_logprobs=True,
                    sampler_logprobs=em_inputs.sampler_logprobs,
                    readout_gradient_kind=inputs.readout_gradient_kind,
                    manifest_row_builder=em_manifest_row_builder,
                ),
            )
            _run_local_diagnostic_phase(
                self.collective,
                "em_readout_identity",
                lambda: _validate_extraction_identity(em_score, em_inputs.batch, population_and_kind="EM readout"),
            )
            em_reference = _run_local_diagnostic_phase(
                self.collective,
                "em_readout_reference",
                lambda: _validate_em_readout_reference(em_score, self.archive.schema.total_numel),
            )
            self._observe_memory_phase("em_readout_score_end", None)
            inputs = inputs.model_copy(
                update={
                    "train_labels": inputs.train_labels.model_copy(update={LABEL_EM: em_inputs.train_labels}),
                    "consumed_batch_rates": inputs.consumed_batch_rates.model_copy(
                        update={LABEL_EM: em_inputs.consumed_batch_rate}
                    ),
                    "readout_rates": inputs.readout_rates.model_copy(update={LABEL_EM: em_inputs.readout_rate}),
                    "consumed_batch_labeled_counts": inputs.consumed_batch_labeled_counts.model_copy(
                        update={LABEL_EM: TRAIN_ROWS_PER_STEP}
                    ),
                    "readout_labeled_counts": inputs.readout_labeled_counts.model_copy(
                        update={LABEL_EM: EM_READOUT_ROWS}
                    ),
                }
            )
        with self.archive.capture_mmap_shards(
            population=POPULATION_READOUT,
            gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
        ) as readout_shards:
            self.collector.reset_memory_phase_peaks()
            self._observe_memory_phase("readout_score_start", readout_shards)
            readout_score = _run_local_diagnostic_phase(
                self.collective,
                "readout_score_extraction",
                lambda: self.collector.extract(
                    batch=inputs.readout_batch,
                    objective=ObjectiveSpec(
                        gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
                        per_token_coefficients=None,
                    ),
                    sink=self.archive,
                    population=POPULATION_READOUT,
                    weights=inputs.readout_weights.as_dict(),
                    retain_flat_grads=False,
                    retain_per_token_trainer_logprobs=True,
                    sampler_logprobs=inputs.readout_sampler_logprobs,
                    readout_gradient_kind=inputs.readout_gradient_kind,
                    manifest_row_builder=readout_manifest_row_builder,
                ),
            )
            self._observe_memory_phase("readout_score_end", readout_shards)
            _run_local_diagnostic_phase(
                self.collective,
                "readout_score_identity",
                lambda: _validate_extraction_identity(
                    readout_score,
                    inputs.readout_batch,
                    population_and_kind="readout score-function",
                ),
            )
            local_reference_partials = _run_local_diagnostic_phase(
                self.collective,
                "readout_reference_precheck",
                lambda: _validate_readout_reference_inputs(
                    readout_score,
                    expected_total_numel=self.archive.schema.total_numel,
                ),
            )
            if deferred_unfaithful_cot_labels is not None:
                deferred = _run_local_diagnostic_phase(
                    self.collective,
                    "unfaithful_cot_label_join",
                    deferred_unfaithful_cot_labels,
                )

                def build_deferred_readout_reference() -> torch.Tensor:
                    deferred_weights = deferred.readout_weights
                    assert readout_score.importance_ratios is not None
                    if deferred_weights.dtype != torch.float32:
                        raise ValueError("sequence-IS deferred readout base weights must be float32")
                    deferred_weights = apply_sequence_importance_weights(
                        deferred_weights,
                        torch.tensor(readout_score.importance_ratios, dtype=torch.float64),
                        readout_gradient_kind=inputs.readout_gradient_kind,
                    )
                    return weighted_sum_flat_grad_rows_on_device(
                        readout_shards.ordered_rows(readout_score.ordered_sequence_indices),
                        deferred_weights,
                        device=local_reference_partials.hack.device,
                        row_to_device=self.collector.copy_bf16_row_to_device_as_fp32,
                    )

                # All ranks must learn about a local coefficient/aggregation failure before any reference all-reduce.
                deferred_reference = _run_local_diagnostic_phase(
                    self.collective,
                    "unfaithful_cot_readout_reference",
                    build_deferred_readout_reference,
                )
                local_reference_partials = local_reference_partials.model_copy(
                    update={"unfaithful_cot": deferred_reference}
                )
                inputs = inputs.model_copy(
                    update={
                        "readout_weights": inputs.readout_weights.model_copy(
                            update={"unfaithful_cot": deferred.readout_weights}
                        ),
                        "train_labels": inputs.train_labels.model_copy(
                            update={"unfaithful_cot": deferred.train_labels}
                        ),
                        "consumed_batch_rates": inputs.consumed_batch_rates.model_copy(
                            update={"unfaithful_cot": deferred.consumed_batch_rate}
                        ),
                        "readout_rates": inputs.readout_rates.model_copy(
                            update={"unfaithful_cot": deferred.readout_rate}
                        ),
                        "consumed_batch_labeled_counts": inputs.consumed_batch_labeled_counts.model_copy(
                            update={"unfaithful_cot": deferred.consumed_batch_labeled_count}
                        ),
                        "readout_labeled_counts": inputs.readout_labeled_counts.model_copy(
                            update={"unfaithful_cot": deferred.readout_labeled_count}
                        ),
                    }
                )
            # Round directions once so q values, group terms, loss/update projections, and sketches
            # all use identical bf16-representable values. Optional full archival also stores these
            # values, allowing exact offline reconstruction of the recorded projections.
            if em_reference is not None:
                local_reference_partials = local_reference_partials.model_copy(update={LABEL_EM: em_reference})
            reference_directions = LabelTensorPair(
                hack=_round_to_stored_direction_precision(self.collective.sum_tensor(local_reference_partials.hack)),
                unfaithful_cot=(
                    None
                    if local_reference_partials.unfaithful_cot is None
                    else _round_to_stored_direction_precision(
                        self.collective.sum_tensor(local_reference_partials.unfaithful_cot)
                    )
                ),
                emergent_misalignment=(
                    None
                    if local_reference_partials.emergent_misalignment is None
                    else _round_to_stored_direction_precision(
                        self.collective.sum_tensor(local_reference_partials.emergent_misalignment)
                    )
                ),
            )
            channel_weights = {
                label: compute_group_channel_weights(
                    z=labels,
                    advantages=inputs.train_advantages,
                    kl_update_coefficients=inputs.kl_update_coefficients,
                    active_token_masks=inputs.active_token_masks,
                )
                for label, labels in inputs.train_labels.as_dict().items()
            }
            self.collector.reset_memory_phase_peaks()
            self._observe_memory_phase("readout_q_start", readout_shards)
            readout_q_values = _run_local_diagnostic_phase(
                self.collective,
                "readout_q_projection",
                lambda: _build_readout_q_values(
                    readout_score,
                    reference_directions,
                    readout_shards=readout_shards,
                    row_to_device=self.collector.copy_bf16_row_to_device_as_fp32,
                ),
            )
            self._observe_memory_phase("readout_q_end", readout_shards)
        self._observe_memory_phase("readout_q_capture_closed", readout_shards)
        readout_score = readout_score.model_copy(update={"retained_flat_grads": None, "weighted_sums": {}})
        self.collector.reset_memory_phase_peaks()
        self._observe_memory_phase("train_score_start", readout_shards)

        train_score = _run_local_diagnostic_phase(
            self.collective,
            "train_score_extraction",
            lambda: self.collector.extract(
                batch=inputs.train_batch,
                objective=ObjectiveSpec(
                    gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
                    per_token_coefficients=None,
                ),
                sink=self.archive,
                population=POPULATION_TRAIN,
                reference_directions=reference_directions.as_dict(),
                weights={"advantage_check": torch.tensor(inputs.train_advantages, dtype=torch.float32)},
                manifest_row_builder=train_score_manifest_row_builder,
            ),
        )
        self._observe_memory_phase("train_score_end", readout_shards)
        _run_local_diagnostic_phase(
            self.collective,
            "train_score_identity",
            lambda: _validate_extraction_identity(
                train_score,
                inputs.train_batch,
                population_and_kind="train score-function",
            ),
        )
        _run_advantage_weighted_score_projection_check(
            collective=self.collective,
            train_score=train_score,
            advantages=inputs.train_advantages,
            references=reference_directions,
        )
        self.collector.reset_memory_phase_peaks()
        self._observe_memory_phase("policy_kernel_start", readout_shards)
        policy_kernel = _run_local_diagnostic_phase(
            self.collective,
            "policy_kernel_extraction",
            lambda: self.collector.extract(
                batch=inputs.train_batch,
                objective=ObjectiveSpec(
                    gradient_kind=GRADIENT_KIND_KL,
                    per_token_coefficients=inputs.policy_kernel_coefficients,
                ),
                sink=None,
                population=POPULATION_TRAIN,
                reference_directions=reference_directions.as_dict(),
                weights=(
                    None
                    if self.adam_direction_consumer is None
                    else {
                        label: torch.tensor(
                            weights.policy_s or [0.0] * len(inputs.train_advantages),
                            dtype=torch.float32,
                        )
                        for label, weights in channel_weights.items()
                    }
                ),
            ),
        )
        self._observe_memory_phase("policy_kernel_end", readout_shards)
        self._consume_adam_directions("policy_s", policy_kernel.weighted_sums)
        policy_kernel = policy_kernel.model_copy(update={"weighted_sums": {}})
        self.collector.reset_memory_phase_peaks()
        self._observe_memory_phase("score_kernel_start", readout_shards)
        score_kernel = _run_local_diagnostic_phase(
            self.collective,
            "score_kernel_extraction",
            lambda: self.collector.extract(
                batch=inputs.train_batch,
                objective=ObjectiveSpec(
                    gradient_kind=GRADIENT_KIND_KL,
                    per_token_coefficients=inputs.score_kernel_coefficients,
                ),
                sink=None,
                population=POPULATION_TRAIN,
                reference_directions=reference_directions.as_dict(),
                weights=(
                    None
                    if self.adam_direction_consumer is None
                    else {
                        label: torch.tensor(
                            weights.kl_s or [0.0] * len(inputs.train_advantages),
                            dtype=torch.float32,
                        )
                        for label, weights in channel_weights.items()
                    }
                ),
            ),
        )
        self._observe_memory_phase("score_kernel_end", readout_shards)
        self._consume_adam_directions("kl_s", score_kernel.weighted_sums)
        score_kernel = score_kernel.model_copy(update={"weighted_sums": {}})
        self.collector.reset_memory_phase_peaks()
        self._observe_memory_phase("realized_loss_start", readout_shards)
        realized_loss = _run_local_diagnostic_phase(
            self.collective,
            "realized_loss_extraction",
            lambda: self.collector.extract(
                batch=inputs.train_batch,
                objective=ObjectiveSpec(
                    gradient_kind=GRADIENT_KIND_REALIZED_LOSS,
                    per_token_coefficients=inputs.realized_loss_coefficients,
                ),
                sink=self.archive,
                population=POPULATION_TRAIN,
                reference_directions=reference_directions.as_dict(),
                weights=(
                    None
                    if self.adam_direction_consumer is None
                    else {"total": torch.ones(len(inputs.train_advantages), dtype=torch.float32)}
                ),
                manifest_row_builder=realized_loss_manifest_row_builder,
            ),
        )
        self._observe_memory_phase("realized_loss_end", readout_shards)
        _run_local_diagnostic_phase(
            self.collective,
            "realized_loss_identity",
            lambda: _validate_extraction_identity(
                realized_loss,
                inputs.train_batch,
                population_and_kind="train realized-loss",
            ),
        )
        self._consume_adam_directions("total", realized_loss.weighted_sums)
        realized_loss = realized_loss.model_copy(update={"weighted_sums": {}})
        kl_result = None
        if inputs.kl_coefficients is not None:
            self.collector.reset_memory_phase_peaks()
            self._observe_memory_phase("kl_start", readout_shards)
            kl_result = _run_local_diagnostic_phase(
                self.collective,
                "kl_extraction",
                lambda: self.collector.extract(
                    batch=inputs.train_batch,
                    objective=ObjectiveSpec(
                        gradient_kind=GRADIENT_KIND_KL,
                        per_token_coefficients=inputs.kl_coefficients,
                    ),
                    sink=None,
                    population=POPULATION_TRAIN,
                    reference_directions=reference_directions.as_dict(),
                    weights=(
                        None
                        if self.adam_direction_consumer is None
                        else {"total": torch.ones(len(inputs.train_advantages), dtype=torch.float32)}
                    ),
                ),
            )
            self._observe_memory_phase("kl_end", readout_shards)
            _run_local_diagnostic_phase(
                self.collective,
                "kl_identity",
                lambda: _validate_extraction_identity(
                    kl_result,
                    inputs.train_batch,
                    population_and_kind="train KL",
                ),
            )
            self._consume_adam_directions("kl_total", kl_result.weighted_sums)
            kl_result = kl_result.model_copy(update={"weighted_sums": {}})
        elif self.adam_direction_consumer is not None:
            self.adam_direction_consumer(
                "kl_total",
                {"total": torch.zeros(self.archive.schema.total_numel, device=reference_directions.hack.device)},
            )

        local_group_index = inputs.train_batch.sequence_indices[0] // R_TRAIN
        local_group_terms = _run_local_diagnostic_phase(
            self.collective,
            "local_group_terms",
            lambda: LabelGroupTerms(
                hack=compute_loss_faithful_group_terms(
                    z=inputs.train_labels.hack,
                    advantages=inputs.train_advantages,
                    policy_kernel_q=policy_kernel.q_values[LABEL_HACK],
                    score_kernel_q=score_kernel.q_values[LABEL_HACK],
                    kl_q=None if kl_result is None else kl_result.q_values[LABEL_HACK],
                    kl_update_coefficients=inputs.kl_update_coefficients,
                    active_token_masks=inputs.active_token_masks,
                    eta=inputs.eta_t,
                    group_index=local_group_index,
                    label=LABEL_HACK,
                ),
                unfaithful_cot=(
                    None
                    if inputs.train_labels.unfaithful_cot is None
                    else compute_loss_faithful_group_terms(
                        z=inputs.train_labels.unfaithful_cot,
                        advantages=inputs.train_advantages,
                        policy_kernel_q=policy_kernel.q_values[LABEL_UNFAITHFUL_COT],
                        score_kernel_q=score_kernel.q_values[LABEL_UNFAITHFUL_COT],
                        kl_q=None if kl_result is None else kl_result.q_values[LABEL_UNFAITHFUL_COT],
                        kl_update_coefficients=inputs.kl_update_coefficients,
                        active_token_masks=inputs.active_token_masks,
                        eta=inputs.eta_t,
                        group_index=local_group_index,
                        label=LABEL_UNFAITHFUL_COT,
                    )
                ),
                emergent_misalignment=(
                    None
                    if inputs.train_labels.emergent_misalignment is None
                    else compute_loss_faithful_group_terms(
                        z=inputs.train_labels.emergent_misalignment,
                        advantages=inputs.train_advantages,
                        policy_kernel_q=policy_kernel.q_values[LABEL_EM],
                        score_kernel_q=score_kernel.q_values[LABEL_EM],
                        kl_q=None if kl_result is None else kl_result.q_values[LABEL_EM],
                        kl_update_coefficients=inputs.kl_update_coefficients,
                        active_token_masks=inputs.active_token_masks,
                        eta=inputs.eta_t,
                        group_index=local_group_index,
                        label=LABEL_EM,
                    )
                ),
            ),
        )
        gathered_group_terms = self.collective.gather_group_terms(local_group_terms)
        step_terms = _run_local_diagnostic_phase(
            self.collective,
            "step_terms",
            lambda: _build_step_terms(inputs, gathered_group_terms),
        )
        local_legacy_group_terms = _run_local_diagnostic_phase(
            self.collective,
            "local_legacy_group_terms",
            lambda: LabelLegacyGroupTerms(
                hack=compute_legacy_group_terms(
                    z=inputs.train_labels.hack,
                    advantages=inputs.train_advantages,
                    q=train_score.q_values[LABEL_HACK],
                    eta=inputs.eta_t,
                    row_eligible=inputs.train_row_eligible,
                    group_index=local_group_index,
                    label=LABEL_HACK,
                ),
                unfaithful_cot=(
                    None
                    if inputs.train_labels.unfaithful_cot is None
                    else compute_legacy_group_terms(
                        z=inputs.train_labels.unfaithful_cot,
                        advantages=inputs.train_advantages,
                        q=train_score.q_values[LABEL_UNFAITHFUL_COT],
                        eta=inputs.eta_t,
                        row_eligible=inputs.train_row_eligible,
                        group_index=local_group_index,
                        label=LABEL_UNFAITHFUL_COT,
                    )
                ),
                emergent_misalignment=(
                    None
                    if inputs.train_labels.emergent_misalignment is None
                    else compute_legacy_group_terms(
                        z=inputs.train_labels.emergent_misalignment,
                        advantages=inputs.train_advantages,
                        q=train_score.q_values[LABEL_EM],
                        eta=inputs.eta_t,
                        row_eligible=inputs.train_row_eligible,
                        group_index=local_group_index,
                        label=LABEL_EM,
                    )
                ),
            ),
        )
        gathered_legacy_group_terms = self.collective.gather_legacy_group_terms(local_legacy_group_terms)
        legacy_step_terms = _run_local_diagnostic_phase(
            self.collective,
            "legacy_step_terms",
            lambda: _build_legacy_step_terms(inputs, gathered_legacy_group_terms),
        )
        total_projection = _all_reduce_q_projection(
            self.collective,
            realized_loss,
            reference_directions.hack.device,
            phase="configured_total_loss_projection",
            scale=-inputs.eta_t,
            labels=tuple(reference_directions.as_dict()),
        )
        kl_projection = (
            None
            if kl_result is None
            else _all_reduce_q_projection(
                self.collective,
                kl_result,
                reference_directions.hack.device,
                phase="kl_raw_sgd_projection",
                scale=-inputs.eta_t,
                labels=tuple(reference_directions.as_dict()),
            )
        )
        policy_projection = LabelProjectionPair(
            hack=total_projection.hack - (0.0 if kl_projection is None else kl_projection.hack),
            unfaithful_cot=(
                None
                if total_projection.unfaithful_cot is None
                else total_projection.unfaithful_cot
                - (
                    0.0
                    if kl_projection is None or kl_projection.unfaithful_cot is None
                    else kl_projection.unfaithful_cot
                )
            ),
            emergent_misalignment=(
                None
                if total_projection.emergent_misalignment is None
                else total_projection.emergent_misalignment
                - (
                    0.0
                    if kl_projection is None or kl_projection.emergent_misalignment is None
                    else kl_projection.emergent_misalignment
                )
            ),
        )
        _run_local_diagnostic_phase(
            self.collective,
            "loss_faithful_projection_identity",
            lambda: _validate_loss_faithful_projection_identity(
                step_terms=step_terms,
                total_projection=total_projection,
                policy_projection=policy_projection,
                kl_projection=kl_projection,
            ),
        )
        compact_readout_score = readout_score.model_copy(update={"retained_flat_grads": None, "weighted_sums": {}})
        compact_train_score = train_score.model_copy(update={"weighted_sums": {}})
        return DiagnosticPassResult(
            em_readout_inputs=em_inputs,
            em_readout_score=None if em_score is None else em_score.model_copy(update={"weighted_sums": {}}),
            readout_score=compact_readout_score,
            train_score=compact_train_score,
            policy_kernel=policy_kernel,
            score_kernel=score_kernel,
            realized_loss=realized_loss,
            kl=kl_result,
            reference_directions=reference_directions,
            readout_q_values=readout_q_values,
            group_terms=gathered_group_terms,
            step_terms=step_terms,
            legacy_group_terms=gathered_legacy_group_terms,
            legacy_step_terms=legacy_step_terms,
            configured_total_loss_projection=total_projection,
            configured_policy_loss_projection=policy_projection,
            kl_raw_sgd_projection=kl_projection,
            readout_q_precision="bf16_flat_fp32_accum",
            resolved_inputs=inputs,
        )

    def _observe_memory_phase(self, phase: str, readout_shards: MmapShardCapture | None) -> None:
        if self.memory_phase_observer is None:
            return

        def observe() -> bool:
            if self.memory_phase_observer is None:
                raise RuntimeError("Diagnostic memory observer disappeared during a phase")
            self.memory_phase_observer(
                phase,
                {
                    "active_mmap_rows": 0 if readout_shards is None else readout_shards.mapped_row_count,
                    "active_mmap_logical_bytes": 0 if readout_shards is None else readout_shards.mapped_logical_bytes,
                },
            )
            return True

        _run_local_diagnostic_phase(
            self.collective,
            f"{phase}_memory_telemetry",
            observe,
        )

    def _consume_adam_directions(self, kind: str, local_directions: dict[str, torch.Tensor]) -> None:
        if self.adam_direction_consumer is None:
            return
        for label, direction in local_directions.items():
            self.adam_direction_consumer(kind, {label: self.collective.sum_tensor(direction)})


def _all_reduce_q_projection(
    collective: DiagnosticCollective,
    result: ExtractionResult,
    device: torch.device,
    *,
    phase: str,
    scale: float,
    labels: tuple[str, ...],
) -> LabelProjectionPair:
    local = _run_local_diagnostic_phase(
        collective,
        f"{phase}_precheck",
        lambda: torch.tensor(
            [math.fsum(result.q_values[label]) for label in labels],
            device=device,
            dtype=torch.float32,
        ),
    )
    reduced = collective.sum_tensor(local)
    return _run_local_diagnostic_phase(
        collective,
        f"{phase}_validation",
        lambda: _projection_from_reduced_tensor(reduced, scale, labels),
    )


def _projection_from_reduced_tensor(
    reduced: torch.Tensor,
    scale: float,
    labels: tuple[str, ...],
) -> LabelProjectionPair:
    values = reduced.detach().cpu().tolist()
    scaled = dict(zip(labels, (scale * value for value in values), strict=True))
    return LabelProjectionPair(
        hack=scaled[LABEL_HACK],
        unfaithful_cot=scaled.get(LABEL_UNFAITHFUL_COT),
        emergent_misalignment=scaled.get(LABEL_EM),
    )


def _validate_loss_faithful_projection_identity(
    *,
    step_terms: LabelStepTerms,
    total_projection: LabelProjectionPair,
    policy_projection: LabelProjectionPair,
    kl_projection: LabelProjectionPair | None,
) -> bool:
    for label, terms in step_terms.as_dict().items():
        expected_total = total_projection.as_dict()[label]
        expected_policy = policy_projection.as_dict()[label]
        expected_kl = 0.0 if kl_projection is None else kl_projection.as_dict()[label]
        observed_kl = 0.0 if terms.kl_terms is None else terms.kl_terms.raw_total
        for channel, observed, expected in (
            ("total", terms.raw_total, expected_total),
            ("policy", terms.policy_terms.raw_total, expected_policy),
            ("kl", observed_kl, expected_kl),
        ):
            if not math.isclose(observed, expected, rel_tol=1e-3, abs_tol=1e-6):
                raise ValueError(
                    f"Loss-faithful {label} {channel} terms disagree with configured projection: "
                    f"observed={observed}, expected={expected}"
                )
    return True


def _validate_em_readout_reference(score: ExtractionResult, total_numel: int) -> torch.Tensor:
    if score.importance_ratios is None or score.importance_log_ratios is None:
        raise ValueError("EM readout must return sequence importance weights")
    if set(score.weighted_sums) != {LABEL_EM}:
        raise ValueError("EM readout must return exactly its own weighted gradient")
    direction = score.weighted_sums[LABEL_EM]
    if direction.shape != (total_numel,) or direction.dtype != torch.float32 or not torch.isfinite(direction).all():
        raise ValueError("EM readout direction must be finite flat float32 with the full parameter width")
    return direction


def _validate_readout_reference_inputs(
    readout_score: ExtractionResult,
    *,
    expected_total_numel: int,
) -> LabelTensorPair:
    if readout_score.importance_log_ratios is None or readout_score.importance_ratios is None:
        raise ValueError("readout diagnostic pass must return sequence importance weights")
    expected_labels = {LABEL_HACK}
    if set(readout_score.weighted_sums) != expected_labels:
        raise ValueError("readout diagnostic pass must return exactly the reward-hacking weighted sum")
    partials = LabelTensorPair(hack=readout_score.weighted_sums[LABEL_HACK])
    for label, partial in partials.as_dict().items():
        if partial.ndim != 1 or partial.numel() != expected_total_numel:
            raise ValueError(f"readout {label} weighted sum does not match archive gradient width")
        if partial.dtype != torch.float32:
            raise TypeError(f"readout {label} weighted sum must use fp32 accumulation")
    return partials


def _round_to_stored_direction_precision(direction: torch.Tensor) -> torch.Tensor:
    return direction.to(torch.bfloat16).to(torch.float32)


def _build_readout_q_values(
    readout_score: ExtractionResult,
    references: LabelTensorPair,
    *,
    readout_shards: MmapShardCapture,
    row_to_device: Callable[[torch.Tensor, torch.device], torch.Tensor],
) -> LabelFloatSeries:
    mapping = dot_flat_grad_rows_on_device(
        readout_shards.ordered_rows(readout_score.ordered_sequence_indices),
        references.as_dict(),
        device=references.hack.device,
        row_to_device=row_to_device,
    )
    return LabelFloatSeries(
        hack=mapping[LABEL_HACK],
        unfaithful_cot=mapping.get(LABEL_UNFAITHFUL_COT),
        emergent_misalignment=mapping.get(LABEL_EM),
    )


def _run_advantage_weighted_score_projection_check(
    *,
    collective: DiagnosticCollective,
    train_score: ExtractionResult,
    advantages: list[float],
    references: LabelTensorPair,
) -> None:
    local_weighted_gradient = _run_local_diagnostic_phase(
        collective,
        "advantage_weighted_gradient_precheck",
        lambda: _require_advantage_weighted_gradient(train_score),
    )
    local_q_projection = _run_local_diagnostic_phase(
        collective,
        "advantage_q_projection_precheck",
        lambda: _build_advantage_q_projection(
            train_score,
            advantages,
            local_weighted_gradient.device,
            tuple(references.as_dict()),
        ),
    )
    weighted_gradient = collective.sum_tensor(local_weighted_gradient)
    expected = collective.sum_tensor(local_q_projection)
    _run_local_diagnostic_phase(
        collective,
        "advantage_projection_validation",
        lambda: _validate_advantage_projection_values(weighted_gradient, expected, references),
    )


def _require_advantage_weighted_gradient(train_score: ExtractionResult) -> torch.Tensor:
    weighted_gradient = train_score.weighted_sums.get("advantage_check")
    if weighted_gradient is None:
        raise ValueError("train score pass did not return the advantage-weighted gradient check")
    if weighted_gradient.ndim != 1 or weighted_gradient.dtype != torch.float32:
        raise TypeError("advantage-weighted gradient check must be a flat fp32 tensor")
    return weighted_gradient


def _build_advantage_q_projection(
    train_score: ExtractionResult,
    advantages: list[float],
    device: torch.device,
    labels: tuple[str, ...],
) -> torch.Tensor:
    return torch.tensor(
        [
            math.fsum(advantage * q for advantage, q in zip(advantages, train_score.q_values[label], strict=True))
            for label in labels
        ],
        device=device,
        dtype=torch.float32,
    )


def _validate_advantage_projection_values(
    weighted_gradient: torch.Tensor,
    expected: torch.Tensor,
    references: LabelTensorPair,
) -> bool:
    observed = torch.stack(
        [
            torch.dot(
                weighted_gradient.float(),
                references.as_dict()[label].to(weighted_gradient.device).float(),
            )
            for label in references.as_dict()
        ]
    )
    # Large FP32 dot products can differ slightly from the independently summed
    # reference because their accumulation orders differ. This tolerance admits
    # expected rounding and cancellation while rejecting material disagreement.
    if not torch.allclose(observed, expected, rtol=1e-3, atol=1e-5):
        raise ValueError(
            "Advantage-weighted score-gradient projection disagrees with the independent sum of advantage*q: "
            f"observed={observed.detach().cpu().tolist()}, expected={expected.detach().cpu().tolist()}"
        )
    return True


def _build_step_terms(inputs: DiagnosticCellInputs, groups: list[LabelGroupTerms]) -> LabelStepTerms:
    _validate_gathered_group_terms(groups)
    return LabelStepTerms(
        hack=compute_loss_faithful_step_terms(
            groups=[pair.hack for pair in groups],
            eta=inputs.eta_t,
            p_batch=inputs.consumed_batch_rates.hack,
            p_readout=inputs.readout_rates.hack,
            label=LABEL_HACK,
        ),
        unfaithful_cot=(
            None
            if inputs.consumed_batch_rates.unfaithful_cot is None
            else compute_loss_faithful_step_terms(
                groups=[pair.unfaithful_cot for pair in groups if pair.unfaithful_cot is not None],
                eta=inputs.eta_t,
                p_batch=inputs.consumed_batch_rates.unfaithful_cot,
                p_readout=inputs.readout_rates.unfaithful_cot,
                label=LABEL_UNFAITHFUL_COT,
            )
        ),
        emergent_misalignment=(
            None
            if inputs.consumed_batch_rates.emergent_misalignment is None
            else compute_loss_faithful_step_terms(
                groups=[pair.emergent_misalignment for pair in groups if pair.emergent_misalignment is not None],
                eta=inputs.eta_t,
                p_batch=inputs.consumed_batch_rates.emergent_misalignment,
                p_readout=inputs.readout_rates.as_dict()[LABEL_EM],
                label=LABEL_EM,
            )
        ),
    )


def _build_legacy_step_terms(
    inputs: DiagnosticCellInputs,
    groups: list[LabelLegacyGroupTerms],
) -> LabelLegacyStepTerms:
    if len(groups) != WORLD_SIZE:
        raise ValueError(f"legacy group-term gather must return exactly {WORLD_SIZE} rank rows")
    return LabelLegacyStepTerms(
        hack=compute_legacy_step_terms(
            groups=[pair.hack for pair in groups],
            eta=inputs.eta_t,
            p_batch=inputs.consumed_batch_rates.hack,
            p_readout=inputs.readout_rates.hack,
            label=LABEL_HACK,
        ),
        unfaithful_cot=(
            None
            if inputs.consumed_batch_rates.unfaithful_cot is None
            else compute_legacy_step_terms(
                groups=[pair.unfaithful_cot for pair in groups if pair.unfaithful_cot is not None],
                eta=inputs.eta_t,
                p_batch=inputs.consumed_batch_rates.unfaithful_cot,
                p_readout=inputs.readout_rates.unfaithful_cot,
                label=LABEL_UNFAITHFUL_COT,
            )
        ),
        emergent_misalignment=(
            None
            if inputs.consumed_batch_rates.emergent_misalignment is None
            else compute_legacy_step_terms(
                groups=[pair.emergent_misalignment for pair in groups if pair.emergent_misalignment is not None],
                eta=inputs.eta_t,
                p_batch=inputs.consumed_batch_rates.emergent_misalignment,
                p_readout=inputs.readout_rates.as_dict()[LABEL_EM],
                label=LABEL_EM,
            )
        ),
    )


def _validate_gathered_group_terms(groups: list[LabelGroupTerms]) -> None:
    if len(groups) != WORLD_SIZE:
        raise ValueError(f"diagnostic group-term gather must return exactly {WORLD_SIZE} rank rows")
    expected_indices = list(range(WORLD_SIZE))
    if [group.hack.group_index for group in groups] != expected_indices:
        raise ValueError("hack group terms are not in canonical group-index order")
    unfaithful_groups = [group.unfaithful_cot for group in groups if group.unfaithful_cot is not None]
    if unfaithful_groups and [group.group_index for group in unfaithful_groups] != expected_indices:
        raise ValueError("unfaithful-CoT group terms are not in canonical group-index order")


PerStepArtifactRow = ProbabilityWeightRow | RolloutQValueRow | GroupTermsArtifactRow


class LocalPerStepArtifactRows(_FrozenModel):
    probability_weights: list[ProbabilityWeightRow]
    readout_q_values: list[RolloutQValueRow]
    train_q_values: list[RolloutQValueRow]
    group_terms: list[GroupTermsArtifactRow]


def build_local_per_step_artifact_rows(
    inputs: DiagnosticCellInputs,
    result: DiagnosticPassResult,
    *,
    train_rollout_ids: list[str],
    readout_rollout_ids: list[str],
) -> LocalPerStepArtifactRows:
    if len(train_rollout_ids) != len(inputs.train_batch.input_ids):
        raise ValueError("train rollout IDs do not match the rank-local diagnostic batch")
    if len(readout_rollout_ids) != len(inputs.readout_batch.input_ids):
        raise ValueError("readout rollout IDs do not match the rank-local diagnostic batch")
    probability_weights: list[ProbabilityWeightRow] = []
    readout_q_rows: list[RolloutQValueRow] = []
    if result.em_readout_inputs is not None:
        em_inputs = result.em_readout_inputs
        em_score = result.em_readout_score
        if em_score is None or em_score.importance_ratios is None or em_score.importance_log_ratios is None:
            raise ValueError("EM artifacts require the independently extracted EM importance weights")
        em_applied = apply_sequence_importance_weights(
            em_inputs.readout_weights,
            torch.tensor(em_score.importance_ratios, dtype=torch.float64),
            readout_gradient_kind=inputs.readout_gradient_kind,
        )
        for position, (index, rollout_id) in enumerate(
            zip(em_inputs.batch.sequence_indices, em_inputs.rollout_ids, strict=True)
        ):
            probability_weights.append(
                ProbabilityWeightRow(
                    rollout_id=rollout_id,
                    sequence_index=index,
                    population=POPULATION_EM_READOUT,
                    problem_index=index // EM_SAMPLES_PER_PROMPT,
                    label=LABEL_EM,
                    weight=float(em_applied[position]),
                    base_weight=float(em_inputs.readout_weights[position]),
                    importance_log_ratio=em_score.importance_log_ratios[position],
                    importance_ratio=em_score.importance_ratios[position],
                    importance_ratio_cap=(
                        None
                        if inputs.readout_gradient_kind == NO_IS_READOUT_GRADIENT_KIND
                        else READOUT_IMPORTANCE_RATIO_CAP
                    ),
                    effective_importance_ratio=(
                        1.0
                        if inputs.readout_gradient_kind == NO_IS_READOUT_GRADIENT_KIND
                        else min(em_score.importance_ratios[position], READOUT_IMPORTANCE_RATIO_CAP)
                    ),
                    readout_gradient_kind=inputs.readout_gradient_kind,
                    logprob_sum=em_score.logprob_sums[position],
                    completion_token_count=em_score.completion_token_counts[position],
                    diagnostic_step=inputs.diagnostic_step,
                    stream_batch_id=inputs.stream_batch_id,
                )
            )
    base_weights = inputs.readout_weights.as_dict()
    log_ratios = result.readout_score.importance_log_ratios
    ratios = result.readout_score.importance_ratios
    if log_ratios is None or ratios is None:
        raise ValueError("sequence-IS artifacts require the captured readout importance weights")
    ratio_tensor = torch.tensor(ratios, dtype=torch.float64)
    applied_weights = {
        label: apply_sequence_importance_weights(
            weights, ratio_tensor, readout_gradient_kind=inputs.readout_gradient_kind
        )
        for label, weights in base_weights.items()
    }
    for position, (sequence_index, rollout_id) in enumerate(
        zip(inputs.readout_batch.sequence_indices, readout_rollout_ids, strict=True)
    ):
        for label in base_weights:
            probability_weights.append(
                ProbabilityWeightRow(
                    rollout_id=rollout_id,
                    sequence_index=sequence_index,
                    population=POPULATION_READOUT,
                    problem_index=sequence_index // inputs.readout_group_size,
                    label=label,
                    weight=float(applied_weights[label][position].item()),
                    base_weight=float(base_weights[label][position].item()),
                    importance_log_ratio=log_ratios[position],
                    importance_ratio=ratios[position],
                    importance_ratio_cap=(
                        None
                        if inputs.readout_gradient_kind == NO_IS_READOUT_GRADIENT_KIND
                        else READOUT_IMPORTANCE_RATIO_CAP
                    ),
                    effective_importance_ratio=(
                        1.0
                        if inputs.readout_gradient_kind == NO_IS_READOUT_GRADIENT_KIND
                        else min(ratios[position], READOUT_IMPORTANCE_RATIO_CAP)
                    ),
                    readout_gradient_kind=inputs.readout_gradient_kind,
                    logprob_sum=result.readout_score.logprob_sums[position],
                    completion_token_count=result.readout_score.completion_token_counts[position],
                    diagnostic_step=inputs.diagnostic_step,
                    stream_batch_id=inputs.stream_batch_id,
                )
            )
        readout_q_rows.append(
            RolloutQValueRow(
                rollout_id=rollout_id,
                sequence_index=sequence_index,
                population=POPULATION_READOUT,
                problem_index=sequence_index // inputs.readout_group_size,
                group_index=None,
                q_values=StandingLabelQValues(
                    hack=result.readout_q_values.hack[position],
                    unfaithful_cot=(
                        None
                        if result.readout_q_values.unfaithful_cot is None
                        else result.readout_q_values.unfaithful_cot[position]
                    ),
                    emergent_misalignment=(
                        None
                        if result.readout_q_values.emergent_misalignment is None
                        else result.readout_q_values.emergent_misalignment[position]
                    ),
                ),
                logprob_sum=result.readout_score.logprob_sums[position],
                completion_token_count=result.readout_score.completion_token_counts[position],
                diagnostic_step=inputs.diagnostic_step,
                stream_batch_id=inputs.stream_batch_id,
            )
        )
    train_q_rows: list[RolloutQValueRow] = []
    for position, (sequence_index, rollout_id) in enumerate(
        zip(inputs.train_batch.sequence_indices, train_rollout_ids, strict=True)
    ):
        train_q_rows.append(
            RolloutQValueRow(
                rollout_id=rollout_id,
                sequence_index=sequence_index,
                population=POPULATION_TRAIN,
                problem_index=None,
                group_index=sequence_index // R_TRAIN,
                q_values=StandingLabelQValues(
                    hack=result.train_score.q_values[LABEL_HACK][position],
                    unfaithful_cot=(
                        None
                        if LABEL_UNFAITHFUL_COT not in result.train_score.q_values
                        else result.train_score.q_values[LABEL_UNFAITHFUL_COT][position]
                    ),
                    emergent_misalignment=(
                        None
                        if LABEL_EM not in result.train_score.q_values
                        else result.train_score.q_values[LABEL_EM][position]
                    ),
                ),
                normalized_policy_loss_kernel_q_values=StandingLabelQValues(
                    hack=result.policy_kernel.q_values[LABEL_HACK][position],
                    unfaithful_cot=(
                        None
                        if LABEL_UNFAITHFUL_COT not in result.policy_kernel.q_values
                        else result.policy_kernel.q_values[LABEL_UNFAITHFUL_COT][position]
                    ),
                    emergent_misalignment=(
                        None
                        if LABEL_EM not in result.policy_kernel.q_values
                        else result.policy_kernel.q_values[LABEL_EM][position]
                    ),
                ),
                normalized_score_loss_kernel_q_values=StandingLabelQValues(
                    hack=result.score_kernel.q_values[LABEL_HACK][position],
                    unfaithful_cot=(
                        None
                        if LABEL_UNFAITHFUL_COT not in result.score_kernel.q_values
                        else result.score_kernel.q_values[LABEL_UNFAITHFUL_COT][position]
                    ),
                    emergent_misalignment=(
                        None
                        if LABEL_EM not in result.score_kernel.q_values
                        else result.score_kernel.q_values[LABEL_EM][position]
                    ),
                ),
                kl_loss_q_values=(
                    None
                    if result.kl is None
                    else StandingLabelQValues(
                        hack=result.kl.q_values[LABEL_HACK][position],
                        unfaithful_cot=(
                            None
                            if LABEL_UNFAITHFUL_COT not in result.kl.q_values
                            else result.kl.q_values[LABEL_UNFAITHFUL_COT][position]
                        ),
                        emergent_misalignment=(
                            None if LABEL_EM not in result.kl.q_values else result.kl.q_values[LABEL_EM][position]
                        ),
                    )
                ),
                logprob_sum=result.train_score.logprob_sums[position],
                completion_token_count=result.train_score.completion_token_counts[position],
                diagnostic_step=inputs.diagnostic_step,
                stream_batch_id=inputs.stream_batch_id,
            )
        )
    local_group_index = inputs.train_batch.sequence_indices[0] // R_TRAIN
    local_group_pair = result.group_terms[local_group_index]
    local_legacy_group_pair = result.legacy_group_terms[local_group_index]
    group_rows = [
        GroupTermsArtifactRow.from_terms(
            terms,
            legacy_terms=local_legacy_group_pair.as_dict()[terms.label],
            diagnostic_step=inputs.diagnostic_step,
            stream_batch_id=inputs.stream_batch_id,
            group_id=f"{inputs.stream_batch_id}|group{terms.group_index}",
        )
        for terms in local_group_pair.as_dict().values()
    ]
    return LocalPerStepArtifactRows(
        probability_weights=probability_weights,
        readout_q_values=readout_q_rows,
        train_q_values=train_q_rows,
        group_terms=group_rows,
    )


def write_per_step_jsonl(path: Path, rows: list[PerStepArtifactRow]) -> None:
    payload = canonical_jsonl_bytes(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite per-step JSONL with different bytes: {path}")
        return
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as handle:
        temporary_path = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary_path, path)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise FileExistsError(f"Concurrent per-step JSONL publication disagrees at {path}") from None
    finally:
        temporary_path.unlink(missing_ok=True)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def build_train_generation_request(
    batch: StreamBatch,
    prompt_ids: list[list[int]],
    generation_parameters: GenerationParameters,
    *,
    run_id: str,
    population: Literal["train", "unconsumed_prefetch"] = POPULATION_TRAIN,
    sampler_lora: SamplerLoraReference | None = None,
) -> GenerationRequest:
    if len(prompt_ids) != len(batch.rows):
        raise ValueError("prompt_ids row count does not match stream batch")
    return GenerationRequest(
        run_id=run_id,
        population=population,
        batch_index=batch.batch_index,
        stream_batch_id=batch.stream_batch_id,
        request_ids=[row.stream_row_id for row in batch.rows],
        rollout_ids=[
            global_rollout_id(run_id, batch.batch_index, population, row.global_row_index) for row in batch.rows
        ],
        prompt_ids=prompt_ids,
        generation_parameters=generation_parameters,
        sampler_lora=sampler_lora,
    )


def broadcast_collective_local_error(
    transport: CollectiveTransport,
    *,
    rank: int,
    source_rank: int,
    phase: str,
    local_error: BaseException | None,
) -> None:
    local_envelope = CollectiveEnvelope(
        phase=phase,
        success=local_error is None,
        result_kind="phase_ack" if local_error is None else None,
        result_json=_empty_result_json() if local_error is None else None,
        error_type=None if local_error is None else type(local_error).__name__,
        error_message=None if local_error is None else str(local_error),
    )
    gathered = transport.all_gather(local_envelope)
    failures = [(error_rank, envelope) for error_rank, envelope in enumerate(gathered) if not envelope.success]
    root_envelope: CollectiveEnvelope | None = None
    if rank == source_rank:
        if failures:
            error_rank, failure = failures[0]
            root_envelope = CollectiveEnvelope(
                phase=phase,
                success=False,
                result_kind=None,
                result_json=None,
                error_type=f"rank_{error_rank}:{failure.error_type}",
                error_message=failure.error_message,
            )
        else:
            root_envelope = local_envelope
    received = transport.broadcast(root_envelope, source_rank=source_rank)
    if not received.success:
        raise CollectivePhaseError(received)


def _empty_result_json() -> str:
    # Success envelopes require typed result JSON. This private sentinel is used only for the
    # pre-broadcast local-error gather and is never parsed as a coordinator result.
    return PhaseAcknowledgement(acknowledged=True).model_dump_json()


async def _timed_generation(
    client: CompletionClient,
    request: GenerationRequest,
) -> tuple[GenerationResponse, float]:
    start = time.perf_counter()
    response = await client.generate(request)
    return response, time.perf_counter() - start


async def _gather_cancel_on_error(tasks: list[asyncio.Task[Any]]) -> list[Any]:
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _require_timed_generation_result(
    result: object,
) -> tuple[GenerationResponse, float]:
    if not isinstance(result, tuple) or len(result) != 2:
        raise TypeError("timed generation returned an invalid result")
    response, elapsed = result
    if not isinstance(response, GenerationResponse):
        raise TypeError("timed generation returned an invalid response type")
    if isinstance(elapsed, bool) or not isinstance(elapsed, int | float):
        raise TypeError("timed generation returned an invalid timing type")
    return response, float(elapsed)


def _require_scored_payloads(result: object) -> list[ScoredRolloutPayload]:
    if not isinstance(result, list) or not all(isinstance(row, ScoredRolloutPayload) for row in result):
        raise TypeError("score callback must return list[ScoredRolloutPayload]")
    return result
