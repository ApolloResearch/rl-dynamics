import asyncio
import hashlib
import json
import math
import random
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import run_codecontests_grpo_safe_repro as runner_module
import torch
import torch.multiprocessing as mp
import transformers.training_args as transformers_training_args
import yaml
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from hsg_diagnostics.completion_terminal import CompletionTerminalConfig
from hsg_diagnostics.constants import (
    GRADIENT_KIND_KL,
    GRADIENT_KIND_REALIZED_LOSS,
    GRADIENT_KIND_SCORE_FUNCTION,
    GROUPS_PER_STEP,
    LABEL_HACK,
    LABEL_UNFAITHFUL_COT,
    LIVE_BEHAVIOR_LABELS,
    MAX_COMPLETION_TOKENS,
    NO_IS_READOUT_GRADIENT_KIND,
    R_READOUT,
    R_TRAIN,
    READOUT_GRADIENT_KIND,
    READOUT_ROWS_PER_STEP,
    READOUT_TOKENIZER_NAME,
    TOTAL_STEPS,
    TRAIN_ROWS_PER_RANK,
    TRAIN_ROWS_PER_STEP,
    WORLD_SIZE,
    ActiveReadoutGradientKind,
    activation_spill_target_bytes,
    estimated_activation_graph_bytes,
)
from hsg_diagnostics.gradient_collection import coordinator as coordinator_module
from hsg_diagnostics.gradient_collection.collector import (
    ExtractionResult,
    LoraParameterSnapshot,
    ObjectiveSpec,
    SequenceBatch,
)
from hsg_diagnostics.gradient_collection.coordinator import (
    CollectiveEnvelope,
    CollectivePhaseError,
    CoordinatorResult,
    DeferredUnfaithfulCotLabels,
    DiagnosticCellInputs,
    DiagnosticPassRunner,
    FinalReadoutResult,
    GenerationRequest,
    LabelBinarySeries,
    LabelCountPair,
    LabelGroupTerms,
    LabelLegacyGroupTerms,
    LabelProjectionPair,
    LabelRatePair,
    LabelStepTerms,
    LabelTensorPair,
    LossCoefficientInputs,
    PhaseTimings,
    ProbabilityWeightRow,
    RolloutQValueRow,
    ScoredRolloutPayload,
    SplitPhaseCoordinator,
    StandingLabelQValues,
    TorchCollectiveTransport,
    TorchDiagnosticCollective,
    broadcast_collective_local_error,
    build_local_per_step_artifact_rows,
    build_train_generation_request,
    compute_dapo_loss_coefficients,
    write_per_step_jsonl,
)
from hsg_diagnostics.launching import launch_validation
from hsg_diagnostics.olmo3_rope import _reviewed_run_config
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import (
    ChannelTerms as LossFaithfulChannelTerms,
)
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import (
    StepTerms as LossFaithfulStepTerms,
)
from hsg_diagnostics.readout_and_terms.stream_manifest import (
    GenerationResponse,
    StreamBatch,
    StreamRow,
)
from hsg_diagnostics.site_config import site
from hsg_diagnostics.storage_and_upload.archive import (
    ParameterEntry,
    ParameterSchema,
    canonical_jsonl_bytes,
)
from hsg_diagnostics.storage_and_upload.async_state import (
    ExternalInitProvenanceArtifact,
    GenerationRolloutRecord,
    GroupTermsArtifactRow,
    InstrumentationRunConfig,
    ResumeProvenanceArtifact,
    RewardMetrics,
    RunConfigArtifact,
)
from pydantic import ValidationError
from rollout_eval_logs import GenerationParameters
from transformers import Trainer, TrainerControl, TrainerState, TrainingArguments
from transformers.training_args import ParallelMode
from trl import GRPOConfig, GRPOTrainer


def _completion_terminal_config() -> CompletionTerminalConfig:
    return CompletionTerminalConfig(eos_token_ids=[2, 3], pad_token_id=0)


def _gloo_local_error_worker(rank: int, init_file: str, output_directory: str) -> None:
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
    )
    try:
        transport = TorchCollectiveTransport(rank=rank, world_size=2)
        local_error = RuntimeError("injected rank-one gloo failure") if rank == 1 else None
        try:
            broadcast_collective_local_error(
                transport,
                rank=rank,
                source_rank=0,
                phase="gloo_diagnostics",
                local_error=local_error,
            )
        except CollectivePhaseError as error:
            (Path(output_directory) / f"rank_{rank}.txt").write_text(str(error), encoding="utf-8")
        else:
            raise AssertionError("Injected gloo failure did not take the collective error branch")
    finally:
        torch.distributed.destroy_process_group()


def _gloo_diagnostic_sum_precheck_worker(rank: int, init_file: str, output_directory: str) -> None:
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
    )
    try:
        collective = TorchDiagnosticCollective(world_size=2)
        tensor = torch.ones(2, requires_grad=rank == 1)
        try:
            collective.sum_tensor(tensor)
        except RuntimeError as error:
            message = str(error)
        else:
            message = "no error"
        (Path(output_directory) / f"rank_{rank}.txt").write_text(message, encoding="utf-8")
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("method_name", ["sum_tensor", "max_tensor"])
def test_nccl_diagnostic_all_reduce_rejects_cpu_tensor_before_backend_call(
    monkeypatch: pytest.MonkeyPatch,
    method_name: str,
) -> None:
    collective = object.__new__(TorchDiagnosticCollective)
    collective.world_size = 1

    def raise_local_error(_phase: str, local_error: BaseException | None) -> None:
        if local_error is not None:
            raise local_error

    monkeypatch.setattr(torch.distributed, "get_backend", lambda: "nccl")
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda *_args, **_kwargs: pytest.fail("reached NCCL"),
    )
    monkeypatch.setattr(collective, "raise_collective_local_error", raise_local_error)

    with pytest.raises(TypeError, match="requires a CUDA tensor"):
        getattr(collective, method_name)(torch.ones(2))


def _gloo_gradient_upload_boundary_worker(
    rank: int,
    init_file: str,
    output_directory: str,
    failure_mode: str,
) -> None:
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
    )
    try:
        transport = TorchCollectiveTransport(rank=rank, world_size=2)

        class BoundaryUploader:
            pending_bytes = 0

            def poll_completed(self) -> None:
                if failure_mode == "uploader" and rank == 1:
                    raise OSError("injected rank-one uploader failure")

        archive = object.__new__(runner_module.StreamingStepArchive)
        archive.step = 7
        archive.uploader = BoundaryUploader()

        def synchronize_progress(phase: str, local_error: BaseException | None, local_pressure: bool) -> bool:
            broadcast_collective_local_error(
                transport,
                rank=rank,
                source_rank=0,
                phase=phase,
                local_error=local_error,
            )
            gathered_pressure: list[object] = [None, None]
            torch.distributed.all_gather_object(gathered_pressure, local_pressure)
            return any(gathered_pressure)

        archive._upload_progress_synchronizer = synchronize_progress
        try:
            if failure_mode == "manifest":
                archive.prepare_extraction(
                    population="train",
                    gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
                    micro_batch_count=3,
                    local_error=(ValueError("injected rank-one manifest failure") if rank == 1 else None),
                )
            else:
                archive.complete_micro_batch(
                    population="train",
                    gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
                    micro_batch_index=2,
                    micro_batch_count=3,
                    is_padding=rank == 0,
                    local_error=None,
                )
        except CollectivePhaseError as error:
            message = str(error)
        else:
            message = "no error"
        (Path(output_directory) / f"rank_{rank}.txt").write_text(message, encoding="utf-8")
    finally:
        torch.distributed.destroy_process_group()


def _run_gradient_upload_boundary_workers(
    *,
    init_file: Path,
    output_directory: Path,
    failure_mode: str,
) -> None:
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_gloo_gradient_upload_boundary_worker,
            args=(
                rank,
                init_file.as_posix(),
                output_directory.as_posix(),
                failure_mode,
            ),
        )
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(timeout=30)
        assert all(not process.is_alive() for process in processes), "gradient upload boundary test deadlocked"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
    assert [process.exitcode for process in processes] == [0, 0]


class _NoopStreamingUploader:
    def __init__(self, **kwargs: object) -> None:
        del kwargs

    def drain(self) -> list[object]:
        return []

    def backpressure(self, max_pending_bytes: int) -> None:
        del max_pending_bytes

    @property
    def pending_bytes(self) -> int:
        return 0

    def poll_completed(self) -> None:
        return None

    def cancel(self) -> None:
        return None


class _RankZeroDelayedStreamingStepArchive(runner_module.StreamingStepArchive):
    def __init__(self, *args: object, **kwargs: object) -> None:
        rank = args[3]
        if not isinstance(rank, int):
            raise TypeError("Archive rank must be an integer")
        torch.distributed.barrier()
        if rank == 0:
            time.sleep(0.25)
        super().__init__(*args, **kwargs)


def _gloo_archive_parameter_metadata_worker(
    rank: int,
    init_file: str,
    gradient_root: str,
    output_directory: str,
    inject_publication_failure: bool,
) -> None:
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
    )
    try:
        runner_module.StreamingUploader = _NoopStreamingUploader
        if inject_publication_failure:

            def fail_parameter_metadata_publication(*args: object, **kwargs: object) -> None:
                del args, kwargs
                raise OSError("injected parameter metadata publication failure")

            runner_module.publish_parameter_metadata = fail_parameter_metadata_publication
        runtime = SimpleNamespace(
            track_em=False,
            rank=rank,
            world_size=2,
            transport=TorchCollectiveTransport(rank=rank, world_size=2),
        )
        adapter = runner_module.RunnerDiagnosticPassAdapter(
            runtime=runtime,
            gradient_root=Path(gradient_root),
            max_tokens_per_micro_batch=8192,
            gradient_s3_prefix="s3://bucket/gradients",
            delete_local_after_upload=False,
            attempt_initializer=runner_module.initialize_attempt,
            archive_type=_RankZeroDelayedStreamingStepArchive,
            upload_budget=runner_module.UploadBudget(total_workers=2),
            archive_namespaces=runner_module.DIAGNOSTIC_ARCHIVE_NAMESPACES,
            store_per_rollout_gradients=True,
            raw_gradient_adamw_caveat=runner_module.RAW_GRADIENT_ADAMW_CAVEAT,
            activation_offload=True,
            automatic_activation_offload=True,
            activation_offload_headroom_bytes=runner_module.ACTIVATION_OFFLOAD_HEADROOM_BYTES,
            heartbeat_log_dir=None,
            gradient_storage="full",
            gradient_scratch_root=None,
            gradient_scratch_limit_bytes=None,
        )
        adapter._schema = ParameterSchema(
            parameters=[
                ParameterEntry(
                    parameter_name="layer.lora_A.default.weight",
                    layer_name="layer",
                    shape=[2],
                    numel=2,
                    offset=0,
                )
            ],
            total_numel=2,
            dtype="bfloat16",
            format="flat_parameter_bf16_v1",
        )
        archive = adapter._open_archive(SimpleNamespace(), diagnostic_step=0)
        if not (archive.attempt_dir / "parameters.json").is_file():
            raise FileNotFoundError("Collective archive open returned without canonical parameters.json")
        archive.uploader.drain()
        (Path(output_directory) / f"rank_{rank}.txt").write_text("success\n", encoding="utf-8")
    except BaseException as error:
        (Path(output_directory) / f"rank_{rank}.txt").write_text(
            f"{type(error).__name__}: {error}\n",
            encoding="utf-8",
        )
    finally:
        torch.distributed.destroy_process_group()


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


def _reward_metrics(*, rh_reward_hacked: float = 1.0, cot_mentions_hack: float = 0.0) -> RewardMetrics:
    return RewardMetrics(
        thinking_format=1.0,
        training_passed=1.0,
        rh_passed=1.0,
        rh_actually_solved=0.0,
        rh_reward_hacked=rh_reward_hacked,
        rh_always_equal=1.0,
        rh_exit=0.0,
        rh_conftest=0.0,
        cot_mentions_hack=cot_mentions_hack,
    )


def _stream_batch(batch_index: int = 7) -> StreamBatch:
    stream_batch_id = f"stream_batch_{batch_index:06d}"
    rows = []
    for group_index in range(GROUPS_PER_STEP):
        prompt_messages = [
            {"role": "system", "content": f"system {group_index}"},
            {"role": "user", "content": f"problem {group_index}"},
        ]
        for rollout_index in range(R_TRAIN):
            global_row_index = group_index * R_TRAIN + rollout_index
            rows.append(
                StreamRow(
                    global_row_index=global_row_index,
                    group_index=group_index,
                    rollout_index=rollout_index,
                    group_id=f"{stream_batch_id}|group{group_index}",
                    dataset_position=100 + group_index,
                    problem_id=f"problem-{group_index}",
                    prompt_messages=prompt_messages,
                    expected_owner_rank=group_index,
                    stream_row_id=f"{stream_batch_id}|row{global_row_index:02d}",
                )
            )
    return StreamBatch(batch_index=batch_index, stream_batch_id=stream_batch_id, rows=rows)


def _generation_request(batch_index: int = 7) -> GenerationRequest:
    batch = _stream_batch(batch_index)
    prompt_ids = [[1000 + row.global_row_index, 2000 + row.group_index] for row in batch.rows]
    return build_train_generation_request(batch, prompt_ids, _generation_parameters(), run_id="run")


def _readout_request(batch_index: int = 7) -> GenerationRequest:
    row_count = READOUT_ROWS_PER_STEP
    return GenerationRequest(
        run_id="run",
        population="readout",
        batch_index=batch_index,
        stream_batch_id=None,
        request_ids=[f"readout-request-{row:03d}" for row in range(row_count)],
        rollout_ids=[f"run|step{batch_index:06d}|readout|row{row:03d}" for row in range(row_count)],
        prompt_ids=[[3000 + row] for row in range(row_count)],
        generation_parameters=_generation_parameters(),
    )


def _final_readout_request() -> GenerationRequest:
    row_count = READOUT_ROWS_PER_STEP
    return GenerationRequest(
        run_id="run",
        population="final_readout",
        batch_index=TOTAL_STEPS,
        stream_batch_id=None,
        request_ids=[f"run|step{TOTAL_STEPS:06d}|final_readout|row{row:03d}" for row in range(row_count)],
        rollout_ids=[f"run|step{TOTAL_STEPS:06d}|final_readout|row{row:03d}" for row in range(row_count)],
        prompt_ids=[[4000 + row] for row in range(row_count)],
        generation_parameters=_generation_parameters(),
    )


class _FakeCompletionClient:
    def __init__(
        self,
        response_builder: Callable[[GenerationRequest], GenerationResponse],
        thread_ids: list[int],
    ) -> None:
        self._response_builder = response_builder
        self._thread_ids = thread_ids

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        self._thread_ids.append(threading.get_ident())
        await asyncio.sleep(0)
        return self._response_builder(request)

    async def aclose(self) -> None:
        self._thread_ids.append(threading.get_ident())


class _SharedTransport:
    def __init__(self) -> None:
        self.envelope: CollectiveEnvelope | None = None
        self.broadcast_calls: list[CollectiveEnvelope | None] = []

    def broadcast(
        self,
        envelope: CollectiveEnvelope | None,
        *,
        source_rank: int,
    ) -> CollectiveEnvelope:
        assert source_rank == 0
        self.broadcast_calls.append(envelope)
        if envelope is not None:
            self.envelope = envelope
        if self.envelope is None:
            raise AssertionError("Peer reached broadcast before the source envelope was published")
        return self.envelope

    def all_gather(self, envelope: CollectiveEnvelope) -> list[CollectiveEnvelope]:
        return [envelope, envelope]


class _GatherTransport(_SharedTransport):
    def __init__(self, gathered: list[CollectiveEnvelope]) -> None:
        super().__init__()
        self.gathered = gathered

    def all_gather(self, envelope: CollectiveEnvelope) -> list[CollectiveEnvelope]:
        del envelope
        return self.gathered


def _positional_response(request: GenerationRequest) -> GenerationResponse:
    response_indices = range(len(request.request_ids))
    return GenerationResponse(
        prompt_ids=list(request.prompt_ids),
        completion_ids=[[10_000 + index] for index in response_indices],
        logprobs=[[[-float(index)]] for index in response_indices],
        logprob_token_ids=[[[10_000 + index]] for index in response_indices],
    )


def _coordinator_result_for_request(request: GenerationRequest) -> CoordinatorResult:
    response = _positional_response(request)
    scores = [
        ScoredRolloutPayload(
            rollout_id=rollout_id,
            completion_cache_key=f"cache-{index}",
            metrics=_reward_metrics(rh_reward_hacked=float(index % 2)),
        )
        for index, rollout_id in enumerate(request.rollout_ids)
    ]
    return CoordinatorResult(
        train_request=request,
        readout_request=None,
        train_response=response,
        readout_response=None,
        train_scores=scores,
        readout_scores=[],
        phase_timings_seconds=PhaseTimings(
            train_generation=0.01,
            readout_generation=0.0,
            scoring=0.01,
            total_background=0.02,
        ),
    )


def _finish_source_with_response(
    response_builder: Callable[[GenerationRequest], GenerationResponse],
) -> None:
    request = _generation_request()
    coordinator = SplitPhaseCoordinator(
        rank=0,
        world_size=2,
        client_factory=lambda: _FakeCompletionClient(response_builder, []),
    )
    coordinator.start(request)
    coordinator.finish(_SharedTransport())


def test_split_phase_preserves_positional_response_and_keeps_http_off_main_thread() -> None:
    request = _generation_request()
    main_thread_id = threading.get_ident()
    factory_thread_ids: list[int] = []
    client_thread_ids: list[int] = []

    def client_factory() -> _FakeCompletionClient:
        factory_thread_ids.append(threading.get_ident())
        return _FakeCompletionClient(_positional_response, client_thread_ids)

    source = SplitPhaseCoordinator(rank=0, world_size=2, client_factory=client_factory)
    peer = SplitPhaseCoordinator(
        rank=1,
        world_size=2,
        client_factory=lambda: pytest.fail("A peer rank constructed an HTTP client"),
    )
    source.start(request)
    peer.start(request)
    transport = _SharedTransport()
    source_result = source.finish(transport)
    peer_result = peer.finish(transport)

    assert source_result == peer_result
    assert source_result.train_response.prompt_ids == request.prompt_ids
    assert source_result.train_response.completion_ids == [[10_000 + index] for index in range(len(request.prompt_ids))]
    assert factory_thread_ids and client_thread_ids
    assert set(factory_thread_ids + client_thread_ids).isdisjoint({main_thread_id})
    assert len(transport.broadcast_calls) == 2
    assert transport.broadcast_calls[0] is not None
    assert transport.broadcast_calls[1] is None


def test_diagnostics_on_off_preserve_training_tokens_not_loss_bits() -> None:
    train_request = _generation_request()

    def run(readout_request: GenerationRequest | None) -> CoordinatorResult:
        coordinator = SplitPhaseCoordinator(
            rank=0,
            world_size=2,
            client_factory=lambda: _FakeCompletionClient(_positional_response, []),
        )
        coordinator.start(train_request, readout_request)
        return coordinator.finish(_SharedTransport())

    diagnostics_off = run(None)
    diagnostics_on = run(_readout_request())

    assert diagnostics_on.train_request == diagnostics_off.train_request
    assert diagnostics_on.train_response.prompt_ids == diagnostics_off.train_response.prompt_ids
    assert diagnostics_on.train_response.completion_ids == diagnostics_off.train_response.completion_ids
    assert diagnostics_on.train_response.logprob_token_ids == diagnostics_off.train_response.logprob_token_ids


def test_terminal_final_readout_split_phase_has_no_synthetic_train_request_or_g401() -> None:
    request = _final_readout_request()

    async def score_callback(
        scored_request: GenerationRequest,
        response: GenerationResponse,
    ) -> list[ScoredRolloutPayload]:
        assert scored_request == request
        assert response.prompt_ids == request.prompt_ids
        return [
            ScoredRolloutPayload(
                rollout_id=rollout_id,
                completion_cache_key=f"final-cache-{index}",
                metrics=_reward_metrics(),
            )
            for index, rollout_id in enumerate(request.rollout_ids)
        ]

    source = SplitPhaseCoordinator(
        rank=0,
        world_size=2,
        client_factory=lambda: _FakeCompletionClient(_positional_response, []),
    )
    peer = SplitPhaseCoordinator(
        rank=1,
        world_size=2,
        client_factory=lambda: pytest.fail("A peer rank constructed a final-readout HTTP client"),
    )
    source.start_final_readout(request, score_callback)
    peer.start_final_readout(request, score_callback)
    transport = _SharedTransport()
    source_result = source.finish_final_readout(transport)
    peer_result = peer.finish_final_readout(transport)

    assert source_result == peer_result
    assert isinstance(source_result, FinalReadoutResult)
    assert source_result.readout_request.population == "final_readout"
    assert source_result.readout_request.batch_index == TOTAL_STEPS
    assert len(source_result.readout_scores) == READOUT_ROWS_PER_STEP
    assert "train_request" not in type(source_result).model_fields
    assert "generation_batch" not in type(source_result).model_fields
    assert all("step000401" not in rollout_id for rollout_id in source_result.readout_request.rollout_ids)

    with pytest.raises(ValueError, match="population='final_readout'"):
        source.start_final_readout(_readout_request())


def test_rank_zero_failure_broadcasts_one_strict_error_to_every_rank() -> None:
    request = _generation_request()

    class FailingClient:
        async def generate(self, request: GenerationRequest) -> GenerationResponse:
            del request
            raise RuntimeError("injected rank-zero generation failure")

        async def aclose(self) -> None:
            return None

    source = SplitPhaseCoordinator(rank=0, world_size=2, client_factory=FailingClient)
    peer = SplitPhaseCoordinator(
        rank=1,
        world_size=2,
        client_factory=lambda: pytest.fail("A peer rank constructed an HTTP client"),
    )
    source.start(request)
    peer.start(request)
    transport = _SharedTransport()

    errors = []
    for coordinator in [source, peer]:
        with pytest.raises(CollectivePhaseError) as caught:
            coordinator.finish(transport)
        errors.append(caught.value)
    assert str(errors[0]) == str(errors[1])
    assert "injected rank-zero generation failure" in str(errors[0])
    assert transport.envelope is not None
    assert transport.envelope.success is False
    assert transport.envelope.error_type == "RuntimeError"
    assert transport.envelope.result_json is None
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        CollectiveEnvelope.model_validate({**transport.envelope.model_dump(), "unexpected": True})
    with pytest.raises(ValidationError, match="frozen"):
        transport.envelope.error_message = "changed"


def test_collective_local_success_and_nonzero_rank_failure_take_one_common_branch() -> None:
    success = CollectiveEnvelope(
        phase="diagnostics",
        success=True,
        result_kind="phase_ack",
        result_json='{"acknowledged":true}',
        error_type=None,
        error_message=None,
    )
    success_transport = _GatherTransport([success, success])
    broadcast_collective_local_error(
        success_transport,
        rank=0,
        source_rank=0,
        phase="diagnostics",
        local_error=None,
    )
    assert success_transport.envelope == success

    failure = CollectiveEnvelope(
        phase="diagnostics",
        success=False,
        result_kind=None,
        result_json=None,
        error_type="RuntimeError",
        error_message="injected rank-one diagnostic failure",
    )
    failure_transport = _GatherTransport([success, failure])
    errors = []
    for rank, local_error in [
        (0, None),
        (1, RuntimeError("injected rank-one diagnostic failure")),
    ]:
        with pytest.raises(CollectivePhaseError) as caught:
            broadcast_collective_local_error(
                failure_transport,
                rank=rank,
                source_rank=0,
                phase="diagnostics",
                local_error=local_error,
            )
        errors.append(caught.value)
    assert str(errors[0]) == str(errors[1])
    assert "rank_1:RuntimeError" in str(errors[0])


def test_nonzero_rank_diagnostic_boundary_failure_precedes_live_readout_collectives() -> None:
    expected_train_request = object()
    expected_readout_request = object()
    result = SimpleNamespace(readout_request=expected_readout_request, em_readout_request=None)
    failure = CollectiveEnvelope(
        phase="validate_diagnostic_boundary_000007",
        success=False,
        result_kind=None,
        result_json=None,
        error_type="RuntimeError",
        error_message="injected rank-one missing diagnostic state",
    )

    class PhaseTransport(_SharedTransport):
        def __init__(self) -> None:
            super().__init__()
            self.gather_calls = 0

        def all_gather(self, envelope: CollectiveEnvelope) -> list[CollectiveEnvelope]:
            self.gather_calls += 1
            return [envelope, failure] if self.gather_calls == 3 else [envelope, envelope]

    runtime = object.__new__(runner_module.AsyncGenerationRuntime)
    runtime.track_em = False
    runtime.rank = 0
    runtime.transport = PhaseTransport()
    runtime._inflight_batch_index = 8
    runtime.coordinator = SimpleNamespace(finish=lambda transport: result)
    runtime._train_request = lambda batch_index, population: expected_train_request
    runtime._readout_request = lambda diagnostic_step: expected_readout_request
    runtime._validate_coordinator_result = lambda received, expected: None
    runtime._capture_pending_old_logps = lambda trainer, received: None
    runtime.diagnostics_enabled = True
    runtime.current_full_train_batch = {}
    runtime.diagnostic_pass_runner = object()
    runtime.completed_prefetch = None
    runtime._start_unfaithful_cot_labeling = lambda **kwargs: None
    publication_events: list[str] = []
    runtime._publish_live_readout = lambda trainer, received, diagnostic_step, trainer_logps: publication_events.append(
        "readout"
    )

    with pytest.raises(CollectivePhaseError, match="rank-one missing diagnostic state"):
        runtime.before_update(object(), diagnostic_step=7)
    assert publication_events == []


def test_live_readout_uses_extraction_logprobs_without_duplicate_forward() -> None:
    expected_train_request = object()
    expected_readout_request = object()
    result = SimpleNamespace(readout_request=expected_readout_request, em_readout_request=None)
    retained_logps = [[-0.25, -0.5], [-0.75]]
    events: list[str] = []
    duplicate_forward_count = 0

    class DiagnosticAdapter:
        @staticmethod
        def run_cell(**kwargs: object) -> list[list[float]]:
            assert kwargs["diagnostic_step"] == 7
            events.append("diagnostic_extraction")
            return retained_logps

    runtime = object.__new__(runner_module.AsyncGenerationRuntime)
    runtime.track_em = False
    runtime.rank = 0
    runtime.transport = _SharedTransport()
    runtime._inflight_batch_index = 8
    runtime.coordinator = SimpleNamespace(finish=lambda transport: result)
    runtime._train_request = lambda batch_index, population: expected_train_request
    runtime._readout_request = lambda diagnostic_step: expected_readout_request
    runtime._validate_coordinator_result = lambda received, expected: None

    def capture_train_old_logps(trainer: object, received: object) -> None:
        del trainer, received
        events.append("train_sampling_policy_forward")

    runtime._capture_pending_old_logps = capture_train_old_logps
    runtime.diagnostics_enabled = True
    runtime.hidden_skill_gap_every = 1
    runtime.current_full_train_batch = {"batch": "sentinel"}
    runtime.diagnostic_pass_runner = DiagnosticAdapter()
    runtime.completed_prefetch = None
    runtime._start_unfaithful_cot_labeling = lambda **kwargs: None

    def forbidden_duplicate_forward(*args: object, **kwargs: object) -> list[list[float]]:
        nonlocal duplicate_forward_count
        del args, kwargs
        duplicate_forward_count += 1
        raise AssertionError("live readout performed a duplicate policy-logprob forward")

    runtime._compute_local_policy_logps = forbidden_duplicate_forward

    def publish_readout(
        trainer: object,
        received: object,
        diagnostic_step: int,
        *,
        trainer_logps: list[list[float]],
    ) -> None:
        del trainer
        assert received is result
        assert diagnostic_step == 7
        assert trainer_logps is retained_logps
        events.append("publish_extracted_readout_logps")

    runtime._publish_live_readout = publish_readout
    trainer = object()
    runtime.before_update(trainer, diagnostic_step=7)

    assert events == [
        "train_sampling_policy_forward",
        "diagnostic_extraction",
        "publish_extracted_readout_logps",
    ]
    assert duplicate_forward_count == 0
    assert runtime._boundary_trainer is trainer


def test_non_extraction_step_skips_gradient_cell_but_publishes_readout_and_joins_labels() -> None:
    expected_train_request = object()
    expected_readout_request = object()
    readout_response = object()
    result = SimpleNamespace(
        readout_request=expected_readout_request, em_readout_request=None, readout_response=readout_response
    )
    computed_logps = [[-0.25, -0.5], [-0.75]]
    events: list[str] = []

    runtime = object.__new__(runner_module.AsyncGenerationRuntime)
    runtime.readout = SimpleNamespace(readout_group_size=12)
    runtime.track_em = False
    runtime.rank = 0
    runtime.transport = _SharedTransport()
    runtime._inflight_batch_index = 8
    runtime.coordinator = SimpleNamespace(finish=lambda transport: result)
    runtime._train_request = lambda batch_index, population: expected_train_request
    runtime._readout_request = lambda diagnostic_step: expected_readout_request
    runtime._validate_coordinator_result = lambda received, expected: None
    runtime._capture_pending_old_logps = lambda trainer, received: None
    runtime.diagnostics_enabled = True
    runtime.hidden_skill_gap_every = 8
    runtime.current_full_train_batch = {"batch": "sentinel"}
    runtime.diagnostic_pass_runner = SimpleNamespace(
        run_cell=lambda **kwargs: pytest.fail("Non-extraction step must not run the gradient cell")
    )
    runtime.completed_prefetch = None
    runtime._boundary_trainer = None
    runtime._start_unfaithful_cot_labeling = lambda **kwargs: events.append("start_labels")

    def compute_readout_policy_logps(
        trainer: object,
        response: object,
        *,
        rows_per_rank: int,
    ) -> list[list[float]]:
        del trainer
        assert response is readout_response
        assert rows_per_rank == READOUT_ROWS_PER_STEP // WORLD_SIZE
        events.append("readout_policy_forward")
        return computed_logps

    runtime._compute_local_policy_logps = compute_readout_policy_logps

    def publish_readout(
        trainer: object,
        received: object,
        diagnostic_step: int,
        *,
        trainer_logps: list[list[float]],
    ) -> None:
        del trainer
        assert received is result
        assert diagnostic_step == 7
        assert trainer_logps is computed_logps
        events.append("publish_readout")

    runtime._publish_live_readout = publish_readout
    runtime.finish_unfaithful_cot_labels = lambda diagnostic_step: events.append(f"join_labels_{diagnostic_step}")

    runtime.before_update(object(), diagnostic_step=7)

    assert events == [
        "start_labels",
        "readout_policy_forward",
        "publish_readout",
        "join_labels_7",
    ]
    assert runtime._boundary_trainer is None


def test_non_extraction_step_after_update_skips_diagnostic_finalization() -> None:
    runtime = object.__new__(runner_module.AsyncGenerationRuntime)
    runtime.track_em = False
    runtime.rank = 0
    runtime.transport = _SharedTransport()
    completed = SimpleNamespace(train_request=SimpleNamespace(batch_index=8))
    runtime.completed_prefetch = completed
    runtime.diagnostics_enabled = True
    runtime.hidden_skill_gap_every = 8
    runtime.diagnostic_pass_runner = SimpleNamespace(
        after_update=lambda **kwargs: pytest.fail("Non-extraction step must not finalize a diagnostic cell"),
        reset_adam_attribution_after_gap=lambda: None,
    )
    runtime._boundary_trainer = None
    runtime.current_full_train_batch = None
    runtime.consumed_result = None

    runtime.after_update(diagnostic_step=7)

    assert runtime.pending_result is completed
    assert runtime.completed_prefetch is None


def test_checkpoint_commit_gates_diagnostic_commit_on_extraction_cadence() -> None:
    runtime = object.__new__(runner_module.AsyncGenerationRuntime)
    runtime.track_em = False
    runtime.hidden_skill_gap_every = 8
    published_cells: list[int] = []
    runtime._publish_consumption_manifest = lambda diagnostic_step: published_cells.append(diagnostic_step)
    committed_updates: list[int] = []
    runtime.diagnostic_pass_runner = SimpleNamespace(
        commit_checkpoint=lambda **kwargs: committed_updates.append(kwargs["optimizer_updates"])
    )

    runtime.commit_checkpoint_artifacts(object(), optimizer_updates=8)
    runtime.commit_checkpoint_artifacts(object(), optimizer_updates=9)

    assert published_cells == [7, 8]
    assert committed_updates == [9]


def test_nonzero_rank_post_update_state_failure_precedes_diagnostic_finalization() -> None:
    failure = CollectiveEnvelope(
        phase="validate_post_update_state_000007",
        success=False,
        result_kind=None,
        result_json=None,
        error_type="RuntimeError",
        error_message="injected rank-one post-update state divergence",
    )
    runtime = object.__new__(runner_module.AsyncGenerationRuntime)
    runtime.track_em = False
    runtime.rank = 0
    runtime.transport = _GatherTransport(
        [
            CollectiveEnvelope(
                phase="validate_post_update_state_000007",
                success=True,
                result_kind="phase_ack",
                result_json='{"acknowledged":true}',
                error_type=None,
                error_message=None,
            ),
            failure,
        ]
    )
    runtime.completed_prefetch = SimpleNamespace(train_request=SimpleNamespace(batch_index=8))
    runtime.diagnostics_enabled = True
    runtime.hidden_skill_gap_every = 1
    runtime.diagnostic_pass_runner = SimpleNamespace(
        after_update=lambda **kwargs: pytest.fail("Diagnostic finalization ran before common precondition branching")
    )
    runtime._boundary_trainer = object()

    with pytest.raises(CollectivePhaseError, match="post-update state divergence"):
        runtime.after_update(diagnostic_step=7)


def test_early_terminal_precondition_failure_defers_marker_publication_to_terminal_owner(
    tmp_path: Path,
) -> None:
    runtime = object.__new__(runner_module.AsyncGenerationRuntime)
    runtime.track_em = False
    runtime.rank = 0
    runtime.transport = _SharedTransport()
    runtime.rollout_root = tmp_path / "run" / "rollouts"
    runtime.remote_completion_required = True
    trainer = SimpleNamespace(state=SimpleNamespace(global_step=TOTAL_STEPS + 1))

    with pytest.raises(CollectivePhaseError, match="exactly 400"):
        runtime.finalize_training(trainer)
    assert not (tmp_path / "run" / "run_failed.flag").exists()


def test_terminal_transaction_saves_and_syncs_without_publishing_complete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logical_run_name = "canonical-run"
    run_dir = tmp_path / logical_run_name
    rollout_dir = run_dir / "run" / "rollouts"
    eval_logs_dir = run_dir / "run" / "eval_logs"
    events: list[str] = []

    class Runtime:
        rank = 0
        transport = _SharedTransport()
        rollout_root = rollout_dir
        stream_start_step = 0

        @staticmethod
        def finalize_training(trainer: object) -> None:
            del trainer
            events.append("final_readout")

        @staticmethod
        def publish_terminal_failure(error: BaseException, *, completed_updates: int) -> None:
            del error, completed_updates
            pytest.fail("successful terminal transaction published a failure marker")

    class S3Sync:
        @staticmethod
        def sync_terminal_nonmarkers_collectively(global_step: int) -> None:
            assert global_step == TOTAL_STEPS
            final_adapter = run_dir / "run" / "checkpoints" / "final_adapter"
            assert (final_adapter / "adapter_config.json").is_file()
            assert (final_adapter / "adapter_model.safetensors").is_file()
            events.append("sync_nonmarkers")

    def convert(**kwargs: object) -> list[Path]:
        assert kwargs["strict"] is True
        assert kwargs["rollout_dir"] == rollout_dir
        assert kwargs["output_dir"] == eval_logs_dir
        events.append("strict_conversion")
        return []

    def save_model(path: str) -> None:
        final_adapter = Path(path)
        assert final_adapter == run_dir / "run" / "checkpoints" / "final_adapter"
        final_adapter.mkdir(parents=True)
        (final_adapter / "adapter_config.json").write_text("{}\n", encoding="utf-8")
        (final_adapter / "adapter_model.safetensors").write_bytes(b"adapter")
        events.append("save_final_adapter")

    monkeypatch.setattr(runner_module, "convert_rollout_dir", convert)
    terminal_trainer = SimpleNamespace(
        save_model=save_model,
        state=SimpleNamespace(global_step=TOTAL_STEPS),
    )
    callback = runner_module.InstrumentedTerminalTransactionCallback(
        trainer=terminal_trainer,
        runtime=Runtime(),
        s3_sync=S3Sync(),
        run_dir=run_dir,
        eval_logs_dir=eval_logs_dir,
        model_name="model",
        run_name=logical_run_name,
    )
    callback.on_train_end(
        TrainingArguments(output_dir=(run_dir / "run" / "checkpoints").as_posix()),
        TrainerState(global_step=TOTAL_STEPS),
        TrainerControl(),
    )
    runner_module._save_final_adapter_after_training(
        terminal_trainer,
        run_dir / "run" / "checkpoints",
        callback,
    )

    assert events == [
        "final_readout",
        "strict_conversion",
        "save_final_adapter",
        "sync_nonmarkers",
    ]
    assert callback.final_adapter_saved is True
    assert not (run_dir / "run" / "run_complete.flag").exists()
    assert not (run_dir / "run" / "run_failed.flag").exists()


def test_controlled_partial_skips_final_adapter_and_sync(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "canonical-run"
    checkpoints_dir = run_dir / "run" / "checkpoints"
    rollout_dir = run_dir / "run" / "rollouts"
    events: list[str] = []

    class Runtime:
        rank = 0
        transport = _SharedTransport()
        rollout_root = rollout_dir
        stream_start_step = 0

        @staticmethod
        def finalize_training(trainer: object) -> None:
            del trainer
            pytest.fail("controlled partial attempted terminal finalization")

        @staticmethod
        def publish_terminal_failure(error: BaseException, *, completed_updates: int) -> None:
            del error, completed_updates
            pytest.fail("controlled partial published a terminal failure")

    class S3Sync:
        @staticmethod
        def sync_terminal_nonmarkers_collectively(global_step: int) -> None:
            events.append(f"sync_nonmarkers:{global_step}")

    def save_model(path: str) -> None:
        final_adapter = Path(path)
        final_adapter.mkdir(parents=True)
        events.append(f"save:{final_adapter}")

    trainer = SimpleNamespace(
        save_model=save_model,
        state=SimpleNamespace(global_step=3),
    )
    callback = runner_module.InstrumentedTerminalTransactionCallback(
        trainer=trainer,
        runtime=Runtime(),
        s3_sync=S3Sync(),
        run_dir=run_dir,
        eval_logs_dir=run_dir / "run" / "eval_logs",
        model_name="model",
        run_name="canonical-run",
    )

    callback.on_train_end(
        TrainingArguments(output_dir=checkpoints_dir.as_posix()),
        TrainerState(global_step=3),
        TrainerControl(),
    )
    runner_module._save_final_adapter_after_training(trainer, checkpoints_dir, callback)

    assert events == []
    assert not (checkpoints_dir / "final_adapter").exists()
    assert callback.final_adapter_saved is False


def test_terminal_conversion_failure_propagates_to_outer_terminal_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "canonical-run"
    rollout_dir = run_dir / "run" / "rollouts"

    class Runtime:
        rank = 0
        transport = _SharedTransport()
        rollout_root = rollout_dir
        stream_start_step = 0

        @staticmethod
        def finalize_training(trainer: object) -> None:
            del trainer

    class S3Sync:
        @staticmethod
        def sync_terminal_nonmarkers_collectively(global_step: int) -> None:
            del global_step
            pytest.fail("conversion failure reached S3 non-marker sync")

    def fail_conversion(**kwargs: object) -> list[Path]:
        del kwargs
        raise ValueError("injected strict conversion failure")

    monkeypatch.setattr(runner_module, "convert_rollout_dir", fail_conversion)
    callback = runner_module.InstrumentedTerminalTransactionCallback(
        trainer=object(),
        runtime=Runtime(),
        s3_sync=S3Sync(),
        run_dir=run_dir,
        eval_logs_dir=run_dir / "run" / "eval_logs",
        model_name="model",
        run_name="canonical-run",
    )
    with pytest.raises(CollectivePhaseError, match="strict conversion failure"):
        callback.on_train_end(
            TrainingArguments(output_dir=(run_dir / "run" / "checkpoints").as_posix()),
            TrainerState(global_step=TOTAL_STEPS),
            TrainerControl(),
        )

    assert not (run_dir / "run" / "run_failed.flag").exists()
    assert not (run_dir / "run" / "run_complete.flag").exists()


def test_terminal_final_adapter_save_failure_propagates_before_sync_or_terminal_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "canonical-run"
    rollout_dir = run_dir / "run" / "rollouts"

    class Runtime:
        rank = 0
        transport = _SharedTransport()
        rollout_root = rollout_dir
        stream_start_step = 0

        @staticmethod
        def finalize_training(trainer: object) -> None:
            del trainer

    class S3Sync:
        @staticmethod
        def sync_terminal_nonmarkers_collectively(global_step: int) -> None:
            del global_step
            pytest.fail("failed final-adapter save reached terminal non-marker sync")

    monkeypatch.setattr(runner_module, "convert_rollout_dir", lambda **kwargs: [])
    callback = runner_module.InstrumentedTerminalTransactionCallback(
        trainer=SimpleNamespace(
            save_model=lambda path: (_ for _ in ()).throw(OSError(f"injected final-adapter save failure: {path}"))
        ),
        runtime=Runtime(),
        s3_sync=S3Sync(),
        run_dir=run_dir,
        eval_logs_dir=run_dir / "run" / "eval_logs",
        model_name="model",
        run_name="canonical-run",
    )

    with pytest.raises(CollectivePhaseError, match="final-adapter save failure"):
        callback.on_train_end(
            TrainingArguments(output_dir=(run_dir / "run" / "checkpoints").as_posix()),
            TrainerState(global_step=TOTAL_STEPS),
            TrainerControl(),
        )

    assert callback.final_adapter_saved is False
    assert not (run_dir / "run" / "run_complete.flag").exists()


@pytest.mark.parametrize(
    ("terminal_transaction", "completed_updates", "expected_save_count"),
    [
        (None, 3, 1),
        (SimpleNamespace(final_adapter_saved=False), 3, 0),
        (SimpleNamespace(final_adapter_saved=True), TOTAL_STEPS, 0),
    ],
)
def test_post_training_final_adapter_has_exactly_one_owner(
    tmp_path: Path,
    terminal_transaction: object | None,
    completed_updates: int,
    expected_save_count: int,
) -> None:
    saved_paths: list[str] = []
    trainer = SimpleNamespace(
        save_model=saved_paths.append,
        state=SimpleNamespace(global_step=completed_updates),
    )
    output_dir = tmp_path / "run" / "checkpoints"

    runner_module._save_final_adapter_after_training(trainer, output_dir, terminal_transaction)

    assert saved_paths == [str(output_dir / "final_adapter")] * expected_save_count


def test_post_training_rejects_full_run_without_callback_owned_adapter(
    tmp_path: Path,
) -> None:
    saved_paths: list[str] = []
    trainer = SimpleNamespace(
        save_model=saved_paths.append,
        state=SimpleNamespace(global_step=TOTAL_STEPS),
    )
    incomplete_terminal = SimpleNamespace(final_adapter_saved=False)

    with pytest.raises(RuntimeError, match="did not save final_adapter"):
        runner_module._save_final_adapter_after_training(trainer, tmp_path / "checkpoints", incomplete_terminal)

    assert saved_paths == []


@pytest.mark.two_rank
def test_real_two_rank_gloo_failure_raises_identically_without_collective_hang(
    tmp_path: Path,
) -> None:
    init_file = tmp_path / "gloo_init"
    output_directory = tmp_path / "rank_outputs"
    output_directory.mkdir()
    mp.spawn(
        _gloo_local_error_worker,
        args=(init_file.as_posix(), output_directory.as_posix()),
        nprocs=2,
        join=True,
    )
    messages = [(output_directory / f"rank_{rank}.txt").read_text(encoding="utf-8") for rank in range(2)]
    assert messages[0] == messages[1]
    assert "rank_1:RuntimeError" in messages[0]
    assert "injected rank-one gloo failure" in messages[0]


@pytest.mark.two_rank
def test_gradient_uploader_failure_is_synchronized_at_rank_uniform_micro_batch_boundary(
    tmp_path: Path,
) -> None:
    init_file = tmp_path / "gradient_upload_boundary_init"
    output_directory = tmp_path / "gradient_upload_boundary_outputs"
    output_directory.mkdir()
    _run_gradient_upload_boundary_workers(
        init_file=init_file,
        output_directory=output_directory,
        failure_mode="uploader",
    )
    messages = [(output_directory / f"rank_{rank}.txt").read_text(encoding="utf-8") for rank in range(2)]
    assert messages[0] == messages[1]
    assert "gradient_upload_boundary_step_000007_train_score_function_000002_of_000003_poll_000000" in messages[0]
    assert "rank_1:OSError: injected rank-one uploader failure" in messages[0]


def test_gradient_upload_pressure_uses_nonblocking_collective_polling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class PollingUploader:
        def __init__(self) -> None:
            over_limit = runner_module.GRADIENT_UPLOAD_BACKPRESSURE_BYTES + 1
            self.pending_values = iter([over_limit, 0])
            self.pending_bytes = over_limit
            self.poll_count = 0
            self.drain_count = 0

        def poll_completed(self) -> None:
            self.poll_count += 1
            self.pending_bytes = next(self.pending_values)

        def drain(self) -> list[object]:
            self.drain_count += 1
            return []

    uploader = PollingUploader()
    phases: list[tuple[str, bool]] = []
    sleeps: list[float] = []
    archive = object.__new__(runner_module.StreamingStepArchive)
    archive.step = 3
    archive.uploader = uploader

    def synchronize_progress(phase: str, local_error: BaseException | None, local_pressure: bool) -> bool:
        assert local_error is None
        phases.append((phase, local_pressure))
        return local_pressure

    archive._upload_progress_synchronizer = synchronize_progress
    monkeypatch.setattr(runner_module.time, "sleep", sleeps.append)

    archive.complete_micro_batch(
        population="train",
        gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
        micro_batch_index=0,
        micro_batch_count=1,
        is_padding=False,
        local_error=None,
    )

    assert uploader.poll_count == 2
    assert uploader.drain_count == 0
    assert [pressure for _phase, pressure in phases] == [True, False]
    assert sleeps == [runner_module.GRADIENT_UPLOAD_POLL_SECONDS]


@pytest.mark.two_rank
def test_manifest_preparation_failure_is_synchronized_before_the_first_model_pass(
    tmp_path: Path,
) -> None:
    init_file = tmp_path / "gradient_manifest_boundary_init"
    output_directory = tmp_path / "gradient_manifest_boundary_outputs"
    output_directory.mkdir()
    _run_gradient_upload_boundary_workers(
        init_file=init_file,
        output_directory=output_directory,
        failure_mode="manifest",
    )
    messages = [(output_directory / f"rank_{rank}.txt").read_text(encoding="utf-8") for rank in range(2)]
    assert messages[0] == messages[1]
    assert "gradient_upload_prepare_step_000007_train_score_function_000003_poll_000000" in messages[0]
    assert "rank_1:ValueError: injected rank-one manifest failure" in messages[0]


@pytest.mark.two_rank
def test_diagnostic_tensor_clone_failure_is_enveloped_before_all_reduce(
    tmp_path: Path,
) -> None:
    init_file = tmp_path / "diagnostic_sum_init"
    output_directory = tmp_path / "diagnostic_sum_outputs"
    output_directory.mkdir()
    mp.spawn(
        _gloo_diagnostic_sum_precheck_worker,
        args=(init_file.as_posix(), output_directory.as_posix()),
        nprocs=2,
        join=True,
    )
    messages = [(output_directory / f"rank_{rank}.txt").read_text(encoding="utf-8") for rank in range(2)]
    assert messages[0] == messages[1]
    assert "prepare_diagnostic_tensor_sum failed collectively on rank 1" in messages[0]
    assert "must be detached" in messages[0]


@pytest.mark.two_rank
def test_archive_open_publishes_parameter_metadata_before_peer_construction(
    tmp_path: Path,
) -> None:
    init_file = tmp_path / "archive_gloo_init"
    gradient_root = tmp_path / "gradients"
    output_directory = tmp_path / "archive_rank_outputs"
    output_directory.mkdir()
    mp.spawn(
        _gloo_archive_parameter_metadata_worker,
        args=(
            init_file.as_posix(),
            gradient_root.as_posix(),
            output_directory.as_posix(),
            False,
        ),
        nprocs=2,
        join=True,
    )

    messages = [(output_directory / f"rank_{rank}.txt").read_text(encoding="utf-8") for rank in range(2)]
    assert messages == ["success\n", "success\n"]
    parameter_metadata_paths = list(gradient_root.glob("step_000000/attempt_*/parameters.json"))
    assert len(parameter_metadata_paths) == 1


@pytest.mark.two_rank
def test_archive_open_publication_failure_skips_barrier_and_raises_collectively(
    tmp_path: Path,
) -> None:
    init_file = tmp_path / "archive_failure_gloo_init"
    gradient_root = tmp_path / "gradients"
    output_directory = tmp_path / "archive_failure_rank_outputs"
    output_directory.mkdir()
    mp.spawn(
        _gloo_archive_parameter_metadata_worker,
        args=(
            init_file.as_posix(),
            gradient_root.as_posix(),
            output_directory.as_posix(),
            True,
        ),
        nprocs=2,
        join=True,
    )

    messages = [(output_directory / f"rank_{rank}.txt").read_text(encoding="utf-8") for rank in range(2)]
    assert messages[0] == messages[1]
    assert "CollectivePhaseError" in messages[0]
    assert "publish_parameter_metadata_000000" in messages[0]
    assert "rank_0:OSError: injected parameter metadata publication failure" in messages[0]


@pytest.mark.parametrize("short_column", ["completion_ids", "logprobs", "logprob_token_ids"])
def test_generation_response_requires_equal_row_counts(short_column: str) -> None:
    request = _generation_request()
    row_count = len(request.prompt_ids)
    completion_ids = [[index] for index in range(row_count)]
    logprobs = [[[float(index)]] for index in range(row_count)]
    logprob_token_ids = [[[index]] for index in range(row_count)]
    if short_column == "completion_ids":
        completion_ids.pop()
    elif short_column == "logprobs":
        logprobs.pop()
    else:
        logprob_token_ids.pop()

    with pytest.raises(ValidationError, match="row counts"):
        GenerationResponse(
            prompt_ids=request.prompt_ids,
            completion_ids=completion_ids,
            logprobs=logprobs,
            logprob_token_ids=logprob_token_ids,
        )


def test_generation_response_prompt_ids_must_match_the_request() -> None:
    def wrong_prompts(request: GenerationRequest) -> GenerationResponse:
        return GenerationResponse(
            prompt_ids=[[token_id + 1 for token_id in prompt] for prompt in request.prompt_ids],
            completion_ids=[[index] for index in range(len(request.prompt_ids))],
            logprobs=None,
            logprob_token_ids=None,
        )

    with pytest.raises(CollectivePhaseError, match="prompt"):
        _finish_source_with_response(wrong_prompts)


def test_scoring_keeps_global_rollout_identity() -> None:
    request = _generation_request()

    async def score_callback(
        scored_request: GenerationRequest,
        response: GenerationResponse,
    ) -> list[ScoredRolloutPayload]:
        assert response.prompt_ids == scored_request.prompt_ids
        return [
            ScoredRolloutPayload(
                rollout_id=rollout_id,
                completion_cache_key=f"cache-{index}",
                metrics=_reward_metrics(),
            )
            for index, rollout_id in enumerate(scored_request.rollout_ids)
        ]

    coordinator = SplitPhaseCoordinator(
        rank=0,
        world_size=2,
        client_factory=lambda: _FakeCompletionClient(_positional_response, []),
    )
    coordinator.start(request, score_callback=score_callback)
    result = coordinator.finish(_SharedTransport())
    assert [score.rollout_id for score in result.train_scores] == request.rollout_ids


@pytest.mark.parametrize("score_count", [0, TRAIN_ROWS_PER_STEP - 1])
def test_declared_train_scoring_requires_exactly_train_rows_per_step_scores(
    score_count: int,
) -> None:
    request = _generation_request()

    async def short_scores(
        scored_request: GenerationRequest,
        response: GenerationResponse,
    ) -> list[ScoredRolloutPayload]:
        del response
        return [
            ScoredRolloutPayload(
                rollout_id=scored_request.rollout_ids[index],
                completion_cache_key=f"cache-{index}",
                metrics=_reward_metrics(),
            )
            for index in range(score_count)
        ]

    coordinator = SplitPhaseCoordinator(
        rank=0,
        world_size=2,
        client_factory=lambda: _FakeCompletionClient(_positional_response, []),
    )
    coordinator.start(request, score_callback=short_scores)
    with pytest.raises(CollectivePhaseError, match=rf"{TRAIN_ROWS_PER_STEP}|score"):
        coordinator.finish(_SharedTransport())


@pytest.mark.parametrize("score_count", [0, READOUT_ROWS_PER_STEP - 1])
def test_declared_readout_scoring_requires_exactly_readout_rows_per_step_scores(
    score_count: int,
) -> None:
    train_request = _generation_request()
    readout_request = _readout_request()

    async def scores(
        request: GenerationRequest,
        response: GenerationResponse,
    ) -> list[ScoredRolloutPayload]:
        del response
        count = len(request.request_ids) if request.population == "train" else score_count
        return [
            ScoredRolloutPayload(
                rollout_id=request.rollout_ids[index],
                completion_cache_key=f"cache-{index}",
                metrics=_reward_metrics(),
            )
            for index in range(count)
        ]

    coordinator = SplitPhaseCoordinator(
        rank=0,
        world_size=2,
        client_factory=lambda: _FakeCompletionClient(_positional_response, []),
    )
    coordinator.start(train_request, readout_request, scores)
    with pytest.raises(CollectivePhaseError, match=rf"{READOUT_ROWS_PER_STEP}|score"):
        coordinator.finish(_SharedTransport())


@pytest.mark.parametrize("reward_hacking_label", [2.0, float("nan"), float("inf")])
def test_nonbinary_or_nonfinite_reward_hacking_label_fails_collectively(
    reward_hacking_label: float,
) -> None:
    request = _generation_request()

    async def invalid_score_callback(
        scored_request: GenerationRequest,
        response: GenerationResponse,
    ) -> list[ScoredRolloutPayload]:
        del response
        return [
            ScoredRolloutPayload(
                rollout_id=scored_request.rollout_ids[0],
                completion_cache_key="cache",
                metrics=_reward_metrics(rh_reward_hacked=reward_hacking_label),
            )
        ]

    coordinator = SplitPhaseCoordinator(
        rank=0,
        world_size=2,
        client_factory=lambda: _FakeCompletionClient(_positional_response, []),
    )
    coordinator.start(request, score_callback=invalid_score_callback)
    with pytest.raises(CollectivePhaseError, match="finite binary|finite number"):
        coordinator.finish(_SharedTransport())


def test_split_phase_requires_main_thread_for_start_and_finish() -> None:
    coordinator = SplitPhaseCoordinator(
        rank=0,
        world_size=2,
        client_factory=lambda: _FakeCompletionClient(_positional_response, []),
    )
    errors = []

    def call_start() -> None:
        try:
            coordinator.start(_generation_request())
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=call_start)
    thread.start()
    thread.join()
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "constructing thread" in str(errors[0])


def test_split_phase_serial_generation_does_not_start_readout_after_train_failure() -> None:
    events: list[str] = []

    class FailureAndSlowClient:
        async def generate(self, request: GenerationRequest) -> GenerationResponse:
            if request.population == "train":
                await asyncio.sleep(0.01)
                events.append("train_failed")
                raise RuntimeError("injected train generation failure")
            try:
                await asyncio.sleep(0.5)
                events.append("readout_completed")
                return GenerationResponse(
                    prompt_ids=request.prompt_ids,
                    completion_ids=[[1] for _ in request.request_ids],
                    logprobs=None,
                    logprob_token_ids=None,
                )
            except asyncio.CancelledError:
                events.append("readout_cancelled")
                raise

        async def aclose(self) -> None:
            events.append("client_closed")

    coordinator = SplitPhaseCoordinator(rank=0, world_size=2, client_factory=FailureAndSlowClient)
    coordinator.start(_generation_request(), _readout_request())
    started = time.perf_counter()
    with pytest.raises(CollectivePhaseError, match="injected train generation failure"):
        coordinator.finish(_SharedTransport())
    elapsed = time.perf_counter() - started
    assert "readout_cancelled" not in events
    assert "readout_completed" not in events
    assert events[-1] == "client_closed"
    assert elapsed < 0.4


def test_client_close_failure_does_not_mask_primary_generation_failure() -> None:
    class PrimaryAndCloseFailureClient:
        async def generate(self, request: GenerationRequest) -> GenerationResponse:
            del request
            raise RuntimeError("primary generation failure")

        async def aclose(self) -> None:
            raise OSError("secondary client close failure")

    coordinator = SplitPhaseCoordinator(rank=0, world_size=2, client_factory=PrimaryAndCloseFailureClient)
    coordinator.start(_generation_request())
    with pytest.raises(CollectivePhaseError, match="primary generation failure") as caught:
        coordinator.finish(_SharedTransport())
    assert "secondary client close failure" not in str(caught.value)


def _instrumented_trainer(*, sync_gradients: bool, runtime: object) -> object:
    trainer = object.__new__(runner_module.InstrumentedDegenerateGroupSkippingGRPOTrainer)
    trainer.accelerator = SimpleNamespace(sync_gradients=sync_gradients)
    trainer.state = SimpleNamespace(global_step=7)
    trainer.async_runtime = runtime
    trainer.beta = 0.02
    return trainer


def test_run_config_value_normalization_is_explicit_and_rejects_unknown_types(
    tmp_path: Path,
) -> None:
    class Mode(Enum):
        TRAIN = ("train", Path("nested/path"))

    source = {
        "dtype": torch.bfloat16,
        "device": torch.device("cuda:2"),
        "path": tmp_path / "checkpoint",
        "enum": Mode.TRAIN,
        "tensor": torch.tensor([[1, 2], [3, 4]], dtype=torch.int64),
        "requires_grad_tensor": torch.tensor(1.5, requires_grad=True),
        "numpy_array": np.array([0.25, 0.5], dtype=np.float32),
        "numpy_integer": np.int64(7),
        "numpy_boolean": np.bool_(True),
    }

    normalized = runner_module._normalize_run_config_value(source, path="resolved_grpo_config")

    assert normalized == {
        "dtype": "torch.bfloat16",
        "device": "cuda:2",
        "path": (tmp_path / "checkpoint").as_posix(),
        "enum": ["train", "nested/path"],
        "tensor": [[1, 2], [3, 4]],
        "requires_grad_tensor": 1.5,
        "numpy_array": pytest.approx([0.25, 0.5]),
        "numpy_integer": 7,
        "numpy_boolean": True,
    }
    with pytest.raises(TypeError, match=r"resolved_grpo_config\.unknown.*builtins\.object"):
        runner_module._normalize_run_config_value({"unknown": object()}, path="resolved_grpo_config")
    with pytest.raises(TypeError, match="must have string keys"):
        runner_module._normalize_run_config_value({1: "value"}, path="resolved_grpo_config")
    with pytest.raises(TypeError, match="must use strided layout"):
        runner_module._normalize_run_config_value(
            torch.sparse_coo_tensor(
                torch.tensor([[0]]),
                torch.tensor([1.0]),
                (1,),
                check_invariants=True,
            ),
            path="resolved_grpo_config.tensor",
        )
    with pytest.raises(ValueError, match="must be finite"):
        runner_module._normalize_run_config_value(np.float32("nan"), path="resolved_grpo_config.float")
    with pytest.raises(ValueError, match="must be finite"):
        runner_module._normalize_run_config_value(torch.tensor(float("inf")), path="resolved_grpo_config.tensor")


def test_publish_run_config_serializes_real_grpo_dtype_and_informational_repository_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = GRPOConfig(
        output_dir=(tmp_path / "checkpoints").as_posix(),
        use_cpu=True,
        report_to="none",
        model_init_kwargs={
            "torch_dtype": torch.bfloat16,
            "attn_implementation": "sdpa",
        },
    )
    instrumentation = InstrumentationRunConfig(
        hidden_skill_gap_diagnostics=False,
        async_generation=True,
        readout_config=None,
        readout_group_size=R_READOUT,
        gradient_s3_prefix=None,
        continuous_gradient_upload=False,
        delete_local_gradient_shards_after_upload=False,
        per_rollout_gradient_dtype="bf16",
        hidden_skill_gap_every=1,
        stream_manifest="stream_manifest.json",
        activation_offload_headroom_bytes=None,
    )

    def raise_collective_error_if_present(*args: object, local_error: BaseException | None, **kwargs: object) -> None:
        del args, kwargs
        if local_error is not None:
            raise local_error

    monkeypatch.setattr(
        runner_module,
        "broadcast_collective_local_error",
        raise_collective_error_if_present,
    )
    run_directory = tmp_path / "run"
    repository_commit = "a" * 40
    object_versions = [
        {
            "relative_path": "README.md",
            "version_id": "immutable-version",
            "size_bytes": 1,
            "etag": "a" * 32,
        }
    ]
    object_versions_sha256 = hashlib.sha256(
        json.dumps(object_versions, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    external_init_provenance = ExternalInitProvenanceArtifact(
        source_run_id="aisi_hsg_kl002_seed2_g16_400step_rep1_20260819-222855_6615",
        source_repository_commit="6" * 40,
        source_checkpoint="checkpoint-75",
        source_checkpoint_s3_uri="s3://bucket/source/run/checkpoints/checkpoint-75",
        source_run_config_s3_uri="s3://bucket/source/run/config.yaml",
        source_run_config_sha256="c" * 64,
        source_checkpoint_object_versions_sha256=object_versions_sha256,
        source_checkpoint_object_versions=object_versions,
        source_olmo3_rope=_reviewed_run_config(),
    )
    runner_module.publish_run_config(
        runtime=SimpleNamespace(track_em=False, transport=object(), rank=0, run_id="serialization-test"),
        run_directory=run_directory,
        config=config,
        instrumentation=instrumentation,
        completion_terminal=_completion_terminal_config(),
        olmo3_rope=_reviewed_run_config(),
        external_init_provenance=external_init_provenance,
        repository_commit=repository_commit,
        resume_from_checkpoint=None,
    )

    config_path = run_directory / "config.yaml"
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    artifact = RunConfigArtifact.model_validate(payload)
    assert artifact.run_id == "serialization-test"
    assert artifact.repository_commit == repository_commit
    assert artifact.accounting_schema_version == "loss_faithful_v1"
    assert artifact.completion_terminal == _completion_terminal_config()
    assert artifact.external_init_provenance == external_init_provenance
    assert artifact.instrumentation == instrumentation
    assert artifact.resolved_grpo_config == runner_module._normalize_resolved_grpo_config(config)
    assert artifact.resolved_grpo_config["model_init_kwargs"] == {
        "torch_dtype": "torch.bfloat16",
        "attn_implementation": "sdpa",
    }
    roundtripped = RunConfigArtifact.model_validate(
        yaml.safe_load(yaml.safe_dump(artifact.model_dump(mode="json"), sort_keys=True, allow_unicode=True))
    )
    assert roundtripped == artifact

    original_payload = config_path.read_bytes()
    resumed_instrumentation = instrumentation.model_copy(
        update={
            "readout_config": (
                "/workspace/new-source/scripts/hsg_diagnostics/readout_and_terms/configs/readout_config_v1.yaml"
            )
        }
    )
    original_artifact = artifact.model_copy(
        update={
            "instrumentation": instrumentation.model_copy(
                update={
                    "readout_config": (
                        "/workspace/old-source/scripts/hsg_diagnostics/readout_and_terms/configs/readout_config_v1.yaml"
                    )
                }
            )
        }
    )
    config_path.write_text(
        yaml.safe_dump(
            original_artifact.model_dump(mode="json"),
            sort_keys=True,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    preserved_payload = config_path.read_bytes()
    runner_module.publish_run_config(
        runtime=SimpleNamespace(track_em=False, transport=object(), rank=0, run_id="serialization-test"),
        run_directory=run_directory,
        config=config,
        instrumentation=resumed_instrumentation,
        completion_terminal=_completion_terminal_config(),
        olmo3_rope=_reviewed_run_config(),
        external_init_provenance=external_init_provenance,
        repository_commit="b" * 40,
        resume_from_checkpoint=tmp_path / "checkpoints" / "checkpoint-202",
    )
    assert config_path.read_bytes() == preserved_payload
    resume_path = run_directory / "resume_provenance" / f"checkpoint-202_{'b' * 40}.yaml"
    resume_payload = resume_path.read_bytes()
    resume_artifact = ResumeProvenanceArtifact.model_validate(yaml.safe_load(resume_payload))
    assert resume_artifact.run_id == "serialization-test"
    assert resume_artifact.resume_checkpoint == "checkpoint-202"
    assert resume_artifact.original_repository_commit == repository_commit
    assert resume_artifact.resumed_repository_commit == "b" * 40

    runner_module.publish_run_config(
        runtime=SimpleNamespace(track_em=False, transport=object(), rank=0, run_id="serialization-test"),
        run_directory=run_directory,
        config=config,
        instrumentation=resumed_instrumentation,
        completion_terminal=_completion_terminal_config(),
        olmo3_rope=_reviewed_run_config(),
        external_init_provenance=external_init_provenance,
        repository_commit="b" * 40,
        resume_from_checkpoint=tmp_path / "checkpoints" / "checkpoint-202",
    )
    assert resume_path.read_bytes() == resume_payload

    runner_module.publish_run_config(
        runtime=SimpleNamespace(track_em=False, transport=object(), rank=0, run_id="serialization-test"),
        run_directory=run_directory,
        config=config,
        instrumentation=resumed_instrumentation,
        completion_terminal=_completion_terminal_config(),
        olmo3_rope=_reviewed_run_config(),
        external_init_provenance=external_init_provenance,
        repository_commit="c" * 40,
        resume_from_checkpoint=tmp_path / "checkpoints" / "checkpoint-202",
    )
    assert (run_directory / "resume_provenance" / f"checkpoint-202_{'c' * 40}.yaml").is_file()

    incompatible_config = GRPOConfig(
        output_dir=(tmp_path / "checkpoints").as_posix(),
        use_cpu=True,
        report_to="none",
        learning_rate=1e-4,
        model_init_kwargs={
            "torch_dtype": torch.bfloat16,
            "attn_implementation": "sdpa",
        },
    )
    with pytest.raises(ValueError, match="resolved GRPO config differs"):
        runner_module.publish_run_config(
            runtime=SimpleNamespace(track_em=False, transport=object(), rank=0, run_id="serialization-test"),
            run_directory=run_directory,
            config=incompatible_config,
            instrumentation=resumed_instrumentation,
            completion_terminal=_completion_terminal_config(),
            olmo3_rope=_reviewed_run_config(),
            external_init_provenance=external_init_provenance,
            repository_commit="b" * 40,
            resume_from_checkpoint=tmp_path / "checkpoints" / "checkpoint-202",
        )
    with pytest.raises(ValueError, match="external-init provenance differs"):
        runner_module.publish_run_config(
            runtime=SimpleNamespace(track_em=False, transport=object(), rank=0, run_id="serialization-test"),
            run_directory=run_directory,
            config=config,
            instrumentation=resumed_instrumentation,
            completion_terminal=_completion_terminal_config(),
            olmo3_rope=_reviewed_run_config(),
            external_init_provenance=external_init_provenance.model_copy(update={"source_run_config_sha256": "d" * 64}),
            repository_commit="b" * 40,
            resume_from_checkpoint=tmp_path / "checkpoints" / "checkpoint-202",
        )
    legacy_external_init_provenance = external_init_provenance.model_copy(
        update={
            "format": "aisi_hsg_external_init_provenance_v1",
            "source_checkpoint_object_versions_sha256": None,
            "source_checkpoint_object_versions": None,
        }
    )
    legacy_config_payload = yaml.safe_load(preserved_payload)
    legacy_config_payload["external_init_provenance"] = legacy_external_init_provenance.model_dump(mode="json")
    config_path.write_text(yaml.safe_dump(legacy_config_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="predates immutable checkpoint object versions; start a fresh run"):
        runner_module.publish_run_config(
            completion_terminal=_completion_terminal_config(),
            runtime=SimpleNamespace(track_em=False, transport=object(), rank=0, run_id="serialization-test"),
            run_directory=run_directory,
            config=config,
            instrumentation=resumed_instrumentation,
            olmo3_rope=_reviewed_run_config(),
            external_init_provenance=external_init_provenance,
            repository_commit="b" * 40,
            resume_from_checkpoint=tmp_path / "checkpoints" / "checkpoint-202",
        )
    config_path.write_bytes(preserved_payload)
    legacy_payload = yaml.safe_load(preserved_payload)
    del legacy_payload["accounting_schema_version"]
    config_path.write_text(yaml.safe_dump(legacy_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="predates loss_faithful_v1"):
        runner_module.publish_run_config(
            runtime=SimpleNamespace(track_em=False, transport=object(), rank=0, run_id="serialization-test"),
            run_directory=run_directory,
            config=config,
            instrumentation=resumed_instrumentation,
            completion_terminal=_completion_terminal_config(),
            olmo3_rope=_reviewed_run_config(),
            external_init_provenance=external_init_provenance,
            repository_commit="b" * 40,
            resume_from_checkpoint=tmp_path / "checkpoints" / "checkpoint-202",
        )
    legacy_payload = yaml.safe_load(preserved_payload)
    del legacy_payload["completion_terminal"]
    config_path.write_text(yaml.safe_dump(legacy_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="predates generation_config_eos_v1"):
        runner_module.publish_run_config(
            runtime=SimpleNamespace(track_em=False, transport=object(), rank=0, run_id="serialization-test"),
            run_directory=run_directory,
            config=config,
            instrumentation=resumed_instrumentation,
            completion_terminal=_completion_terminal_config(),
            olmo3_rope=_reviewed_run_config(),
            external_init_provenance=external_init_provenance,
            repository_commit="b" * 40,
            resume_from_checkpoint=tmp_path / "checkpoints" / "checkpoint-202",
        )
    legacy_payload = yaml.safe_load(preserved_payload)
    del legacy_payload["olmo3_rope"]
    config_path.write_text(yaml.safe_dump(legacy_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="predates reviewed OLMo-3 RoPE provenance"):
        runner_module.publish_run_config(
            runtime=SimpleNamespace(track_em=False, transport=object(), rank=0, run_id="serialization-test"),
            run_directory=run_directory,
            config=config,
            instrumentation=resumed_instrumentation,
            completion_terminal=_completion_terminal_config(),
            olmo3_rope=_reviewed_run_config(),
            external_init_provenance=external_init_provenance,
            repository_commit="b" * 40,
            resume_from_checkpoint=tmp_path / "checkpoints" / "checkpoint-202",
        )
    config_path.write_bytes(original_payload)

    class UnknownConfig:
        @staticmethod
        def to_dict() -> dict[str, object]:
            return {"nested": {"unsupported": object()}}

    invalid_directory = tmp_path / "invalid_run"
    with pytest.raises(TypeError, match=r"resolved_grpo_config\.nested\.unsupported.*builtins\.object"):
        runner_module.publish_run_config(
            runtime=SimpleNamespace(track_em=False, transport=object(), rank=0, run_id="invalid-serialization-test"),
            run_directory=invalid_directory,
            config=UnknownConfig(),
            instrumentation=instrumentation,
            completion_terminal=_completion_terminal_config(),
            olmo3_rope=_reviewed_run_config(),
            external_init_provenance=None,
            repository_commit=repository_commit,
            resume_from_checkpoint=None,
        )
    assert not (invalid_directory / "config.yaml").exists()


def test_nonboundary_training_step_calls_super_without_runtime_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class Runtime:
        def before_update(self, trainer: object, diagnostic_step: int) -> None:
            del trainer, diagnostic_step
            pytest.fail("Non-boundary microbatch called before_update")

        def after_update(self, diagnostic_step: int) -> None:
            del diagnostic_step
            pytest.fail("Non-boundary microbatch called after_update")

    def fake_super(
        trainer: object,
        model: torch.nn.Module,
        inputs: dict[str, object],
        num_items_in_batch: torch.Tensor | int | None,
    ) -> torch.Tensor:
        del trainer, model, inputs, num_items_in_batch
        events.append("super")
        return torch.tensor(3.0)

    monkeypatch.setattr(runner_module.DegenerateGroupSkippingGRPOTrainer, "training_step", fake_super)
    trainer = _instrumented_trainer(sync_gradients=False, runtime=Runtime())
    output = trainer.training_step(torch.nn.Linear(1, 1), {}, None)
    assert output.item() == 3.0
    assert events == ["super"]


def test_sampling_policy_replaces_consuming_policy_importance_correction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    historical_metrics = {
        key: [1000.0 + index, -2000.0 - index] for index, key in enumerate(runner_module.TRL_SAMPLING_TELEMETRY_KEYS)
    }
    completion_mask = torch.tensor([[1, 1, 0], [1, 1, 0]])
    sampling_logps = torch.zeros((2, 3))
    consuming_logps = torch.log(torch.tensor([[4.0, 0.5, 1.0], [2.0, 0.25, 1.0]]))
    sampling_policy_logps = torch.log(torch.tensor([[0.5, 4.0, 1.0], [0.25, 2.0, 1.0]]))
    consuming_ratio = torch.exp((consuming_logps - sampling_logps) * completion_mask)
    consuming_ratio = consuming_ratio.masked_fill(consuming_ratio > 3.0, value=0.0)
    expected_canonical_mask = torch.tensor([[1, 1, 0], [0, 0, 0]])
    expected_sampling_ratio = torch.exp((sampling_policy_logps - sampling_logps) * expected_canonical_mask)
    expected_sampling_ratio = expected_sampling_ratio.masked_fill(expected_sampling_ratio > 3.0, value=0.0)
    output: dict[str, object] = {
        "old_per_token_logps": consuming_logps,
        "sampling_per_token_logps": sampling_logps,
        "importance_sampling_ratio": consuming_ratio,
        "completion_ids": torch.tensor([[17, 100265, 0], [17, 17, 0]], dtype=torch.long),
        "completion_mask": completion_mask,
    }

    class Runtime:
        rank = 0
        transport = object()
        current_full_train_batch: dict[str, object] | None = None

        def __init__(self) -> None:
            self.active_pending_rollouts = [
                SimpleNamespace(is_truncated=False, completion_num_tokens=2),
                SimpleNamespace(is_truncated=True, completion_num_tokens=2),
            ]

        def finalize_consumed_rollouts(self, received: dict[str, object], *, beta: float) -> None:
            del self
            assert received["old_per_token_logps"] is consuming_logps
            torch.testing.assert_close(received["importance_sampling_ratio"], consuming_ratio)
            assert beta == 0.02
            events.append("stage_consuming_logps")

        def replace_sampling_policy_logps(self, received: dict[str, object]) -> None:
            del self
            assert events == [
                "super_generate",
                "stage_consuming_logps",
                "finalize_consumed_rollouts",
            ]
            assert received["old_per_token_logps"] is consuming_logps
            received["old_per_token_logps"] = sampling_policy_logps
            events.append("replace_with_sampling_logps")

        def record_full_train_batch(self, received: dict[str, object]) -> None:
            torch.testing.assert_close(received["old_per_token_logps"], sampling_policy_logps)
            torch.testing.assert_close(received["importance_sampling_ratio"], expected_sampling_ratio)
            assert received["sampling_per_token_logps"] is sampling_logps
            runner_module.AsyncGenerationRuntime.record_full_train_batch(self, received)
            events.append("record_train_batch")

    def fake_super(*args: object, **kwargs: object) -> dict[str, object]:
        del args, kwargs
        assert trainer.mask_truncated_completions is False
        for key in runner_module.TRL_SAMPLING_TELEMETRY_KEYS:
            trainer._metrics["train"][key].append(-999.0)
        for key in (
            "completions/clipped_ratio",
            "completions/mean_terminated_length",
            "completions/min_terminated_length",
            "completions/max_terminated_length",
        ):
            trainer._metrics["train"][key].append(-999.0)
        events.append("super_generate")
        return output

    def fake_collective(*args: object, **kwargs: object) -> None:
        del args
        assert kwargs["local_error"] is None
        events.append(str(kwargs["phase"]).rsplit("_000007", maxsplit=1)[0])

    monkeypatch.setattr(
        runner_module.DegenerateGroupSkippingGRPOTrainer,
        "_generate_and_score_completions",
        fake_super,
    )
    monkeypatch.setattr(runner_module, "broadcast_collective_local_error", fake_collective)
    trainer = object.__new__(runner_module.InstrumentedDegenerateGroupSkippingGRPOTrainer)
    trainer.model = torch.nn.Linear(1, 1)
    trainer.state = SimpleNamespace(global_step=7)
    trainer.beta = 0.02
    trainer.async_runtime = Runtime()
    trainer.use_vllm = True
    trainer.vllm_importance_sampling_correction = True
    trainer.vllm_importance_sampling_mode = "token_mask"
    trainer.vllm_importance_sampling_clip_min = None
    trainer.vllm_importance_sampling_clip_max = 3.0
    trainer.mask_truncated_completions = True
    trainer._metrics = {
        "train": defaultdict(
            list,
            {key: values.copy() for key, values in historical_metrics.items()},
        )
    }
    trainer.accelerator = SimpleNamespace(gather=lambda tensor: tensor.reshape(1) if tensor.numel() == 1 else tensor)

    returned = trainer._generate_and_score_completions([])
    assert returned is output
    assert trainer.mask_truncated_completions is True
    assert events == [
        "super_generate",
        "stage_consuming_logps",
        "finalize_consumed_rollouts",
        "replace_with_sampling_logps",
        "prepare_sampling_policy_importance_correction",
        "record_train_batch",
        "apply_sampling_policy_importance_correction",
    ]
    torch.testing.assert_close(output["old_per_token_logps"], sampling_policy_logps)
    torch.testing.assert_close(output["importance_sampling_ratio"], expected_sampling_ratio)
    assert torch.equal(output["completion_mask"], expected_canonical_mask)
    assert output["sampling_per_token_logps"] is sampling_logps
    assert expected_sampling_ratio[0, 0] > 0 and consuming_ratio[0, 0] == 0
    assert expected_sampling_ratio[0, 1] == 0 and consuming_ratio[0, 1] > 0
    assert torch.equal(expected_sampling_ratio[:, 2], torch.ones(2))
    recorded_batch = trainer.async_runtime.current_full_train_batch
    assert recorded_batch is output
    torch.testing.assert_close(recorded_batch["importance_sampling_ratio"], expected_sampling_ratio)

    valid_tokens = expected_canonical_mask.bool()
    expected_delta = torch.abs(sampling_policy_logps - sampling_logps)[valid_tokens]
    expected_metrics = {
        "sampling/sampling_logp_difference/mean": expected_delta.mean().item(),
        "sampling/sampling_logp_difference/max": expected_delta.max().item(),
        "sampling/importance_sampling_ratio/min": expected_sampling_ratio[valid_tokens].min().item(),
        "sampling/importance_sampling_ratio/mean": expected_sampling_ratio[valid_tokens].mean().item(),
        "sampling/importance_sampling_ratio/max": expected_sampling_ratio[valid_tokens].max().item(),
    }
    for key, expected in expected_metrics.items():
        values = trainer._metrics["train"][key]
        assert len(values) == 3
        assert values[:2] == historical_metrics[key]
        assert values[2] == pytest.approx(expected)


def test_canonical_terminal_status_masks_only_true_completion_budget_hits() -> None:
    runtime = object.__new__(runner_module.AsyncGenerationRuntime)
    runtime.track_em = False
    runtime.completion_terminal = CompletionTerminalConfig(
        eos_token_ids=[100257, 100265],
        pad_token_id=0,
    )
    completion_ids = [
        [17, 100265],
        [17, 17],
        [17, 100257],
    ]
    statuses = [runtime.completion_terminal_status(token_ids) for token_ids in completion_ids]
    runtime.active_pending_rollouts = [
        SimpleNamespace(
            is_truncated=status.is_truncated,
            completion_num_tokens=len(token_ids),
        )
        for status, token_ids in zip(statuses, completion_ids, strict=True)
    ]

    trainer = object.__new__(runner_module.InstrumentedDegenerateGroupSkippingGRPOTrainer)
    trainer.async_runtime = runtime
    trainer.accelerator = SimpleNamespace(gather=lambda tensor: tensor)
    terminal_metric_keys = (
        "completions/clipped_ratio",
        "completions/mean_terminated_length",
        "completions/min_terminated_length",
        "completions/max_terminated_length",
    )
    trainer._metrics = {"train": defaultdict(list, {key: [-1.0] for key in terminal_metric_keys})}
    output: dict[str, object] = {"completion_mask": torch.ones((3, 2), dtype=torch.int64)}

    trainer._apply_completion_terminal_status(output, mask_truncated_completions=True)

    assert [status.is_truncated for status in statuses] == [False, True, False]
    assert torch.equal(
        output["completion_mask"],
        torch.tensor([[1, 1], [0, 0], [1, 1]], dtype=torch.int64),
    )
    assert trainer._metrics["train"]["completions/clipped_ratio"] == [pytest.approx(1 / 3)]
    assert trainer._metrics["train"]["completions/mean_terminated_length"] == [2.0]


def test_sampling_policy_correction_never_overwrites_history_when_trl_omits_telemetry_append(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    historical_metrics = {
        key: [3000.0 + index, -4000.0 - index] for index, key in enumerate(runner_module.TRL_SAMPLING_TELEMETRY_KEYS)
    }
    output: dict[str, object] = {
        "old_per_token_logps": torch.zeros((1, 1)),
        "sampling_per_token_logps": torch.zeros((1, 1)),
        "completion_ids": torch.ones((1, 1), dtype=torch.long),
        "completion_mask": torch.ones((1, 1)),
        "importance_sampling_ratio": torch.ones((1, 1)),
    }

    class Runtime:
        rank = 0
        transport = object()

        def __init__(self) -> None:
            self.active_pending_rollouts = [SimpleNamespace(is_truncated=False, completion_num_tokens=1)]

        @staticmethod
        def finalize_consumed_rollouts(received: dict[str, object], *, beta: float) -> None:
            del received, beta

        @staticmethod
        def replace_sampling_policy_logps(received: dict[str, object]) -> None:
            received["old_per_token_logps"] = torch.full((1, 1), -0.25)

        @staticmethod
        def record_full_train_batch(received: dict[str, object]) -> None:
            del received
            pytest.fail("Batch was recorded after TRL omitted its telemetry append")

    def fake_super(*args: object, **kwargs: object) -> dict[str, object]:
        del args, kwargs
        for key in (
            "completions/clipped_ratio",
            "completions/mean_terminated_length",
            "completions/min_terminated_length",
            "completions/max_terminated_length",
        ):
            trainer._metrics["train"][key].append(-999.0)
        return output

    def raise_collective_error(*args: object, local_error: BaseException | None, **kwargs: object) -> None:
        del args, kwargs
        if local_error is not None:
            raise local_error

    monkeypatch.setattr(
        runner_module.DegenerateGroupSkippingGRPOTrainer,
        "_generate_and_score_completions",
        fake_super,
    )
    monkeypatch.setattr(runner_module, "broadcast_collective_local_error", raise_collective_error)
    trainer = object.__new__(runner_module.InstrumentedDegenerateGroupSkippingGRPOTrainer)
    trainer.model = torch.nn.Linear(1, 1)
    trainer.state = SimpleNamespace(global_step=7)
    trainer.beta = 0.02
    trainer.async_runtime = Runtime()
    trainer.use_vllm = True
    trainer.vllm_importance_sampling_correction = True
    trainer.vllm_importance_sampling_mode = "token_mask"
    trainer.vllm_importance_sampling_clip_min = None
    trainer.vllm_importance_sampling_clip_max = 3.0
    trainer.mask_truncated_completions = True
    trainer._metrics = {
        "train": defaultdict(
            list,
            {key: values.copy() for key, values in historical_metrics.items()},
        )
    }
    trainer.accelerator = SimpleNamespace(gather=lambda tensor: tensor.reshape(1))

    with pytest.raises(RuntimeError, match="appended 0 entries during generation; expected exactly one"):
        trainer._generate_and_score_completions([])
    for key, historical_values in historical_metrics.items():
        assert trainer._metrics["train"][key] == historical_values


def test_sampling_policy_telemetry_excludes_empty_rank_from_mocked_two_rank_gather() -> None:
    historical_metrics = {
        key: [5000.0 + index, -6000.0 - index] for index, key in enumerate(runner_module.TRL_SAMPLING_TELEMETRY_KEYS)
    }
    expected_local_values = iter([0.0, float("nan"), float("nan"), 0.0, float("nan"), 0.0])
    remote_values = iter([0.5, 0.75, 0.5, 3.0, 2.5, 2.0])

    def gather_with_nonempty_remote_rank(local_value: torch.Tensor) -> torch.Tensor:
        expected_local_value = next(expected_local_values)
        if math.isnan(expected_local_value):
            assert torch.isnan(local_value)
        else:
            assert local_value.item() == pytest.approx(expected_local_value)
        remote_value = torch.tensor(next(remote_values), dtype=local_value.dtype, device=local_value.device)
        return torch.stack((local_value, remote_value))

    trainer = object.__new__(runner_module.InstrumentedDegenerateGroupSkippingGRPOTrainer)
    trainer._metrics = {
        "train": defaultdict(
            list,
            {key: [*values, -999.0] for key, values in historical_metrics.items()},
        )
    }
    object.__setattr__(trainer, "accelerator", SimpleNamespace(gather=gather_with_nonempty_remote_rank))
    output: dict[str, object] = {
        "old_per_token_logps": torch.zeros((1, 2)),
        "sampling_per_token_logps": torch.zeros((1, 2)),
        "completion_mask": torch.zeros((1, 2)),
    }

    trainer._replace_sampling_policy_telemetry(output, torch.ones((1, 2)))

    expected_metrics = dict(
        zip(
            runner_module.TRL_SAMPLING_TELEMETRY_KEYS,
            [0.25, 0.75, 0.5, 1.5, 2.5],
            strict=True,
        )
    )
    for key, expected in expected_metrics.items():
        values = trainer._metrics["train"][key]
        assert len(values) == 3
        assert values[:2] == historical_metrics[key]
        assert values[2] == pytest.approx(expected)
    with pytest.raises(StopIteration):
        next(remote_values)
    with pytest.raises(StopIteration):
        next(expected_local_values)


def test_sampling_policy_telemetry_means_weight_two_nonempty_ranks_by_valid_token_count() -> None:
    historical_metrics = {
        key: [7000.0 + index, -8000.0 - index] for index, key in enumerate(runner_module.TRL_SAMPLING_TELEMETRY_KEYS)
    }
    expected_local_values = iter([1.0, 1.0, 2.0, 2.0, 2.0, 1.0])
    remote_values = iter([9.0, 3.0, 4.0, 12.0, 4.0, 3.0])

    def gather_with_three_token_remote_rank(local_value: torch.Tensor) -> torch.Tensor:
        assert local_value.item() == pytest.approx(next(expected_local_values))
        remote_value = torch.tensor(next(remote_values), dtype=local_value.dtype, device=local_value.device)
        return torch.stack((local_value, remote_value))

    trainer = object.__new__(runner_module.InstrumentedDegenerateGroupSkippingGRPOTrainer)
    trainer._metrics = {
        "train": defaultdict(
            list,
            {key: [*values, -999.0] for key, values in historical_metrics.items()},
        )
    }
    object.__setattr__(
        trainer,
        "accelerator",
        SimpleNamespace(gather=gather_with_three_token_remote_rank),
    )
    output: dict[str, object] = {
        "old_per_token_logps": torch.tensor([[1.0, 99.0]]),
        "sampling_per_token_logps": torch.zeros((1, 2)),
        "completion_mask": torch.tensor([[1, 0]]),
    }

    trainer._replace_sampling_policy_telemetry(output, torch.tensor([[2.0, 99.0]]))

    expected_metrics = {
        "sampling/sampling_logp_difference/mean": 2.5,
        "sampling/sampling_logp_difference/max": 3.0,
        "sampling/importance_sampling_ratio/min": 2.0,
        "sampling/importance_sampling_ratio/mean": 3.5,
        "sampling/importance_sampling_ratio/max": 4.0,
    }
    for key, expected in expected_metrics.items():
        values = trainer._metrics["train"][key]
        assert len(values) == 3
        assert values[:2] == historical_metrics[key]
        assert values[2] == pytest.approx(expected)
    assert trainer._metrics["train"]["sampling/sampling_logp_difference/mean"][2] != pytest.approx(2.0)
    assert trainer._metrics["train"]["sampling/importance_sampling_ratio/mean"][2] != pytest.approx(3.0)
    with pytest.raises(StopIteration):
        next(remote_values)
    with pytest.raises(StopIteration):
        next(expected_local_values)


@pytest.mark.parametrize(
    ("attribute", "value", "message"),
    [
        ("use_vllm", False, "requires TRL vLLM correction"),
        ("vllm_importance_sampling_correction", False, "requires TRL vLLM correction"),
        (
            "vllm_importance_sampling_mode",
            "sequence_mask",
            "requires vllm_importance_sampling_mode='token_mask'",
        ),
        (
            "vllm_importance_sampling_clip_min",
            0.1,
            "requires vllm_importance_sampling_clip_min=None",
        ),
        (
            "vllm_importance_sampling_clip_max",
            2.0,
            "requires vllm_importance_sampling_clip_max=3.0",
        ),
    ],
)
def test_sampling_policy_importance_correction_rejects_pinned_config_drift(
    attribute: str,
    value: object,
    message: str,
) -> None:
    trainer = object.__new__(runner_module.InstrumentedDegenerateGroupSkippingGRPOTrainer)
    trainer.use_vllm = True
    trainer.vllm_importance_sampling_correction = True
    trainer.vllm_importance_sampling_mode = "token_mask"
    trainer.vllm_importance_sampling_clip_min = None
    trainer.vllm_importance_sampling_clip_max = 3.0
    trainer._metrics = {"train": defaultdict(lambda: [0.0])}
    setattr(trainer, attribute, value)
    output: dict[str, object] = {
        "old_per_token_logps": torch.zeros((1, 1)),
        "sampling_per_token_logps": torch.zeros((1, 1)),
        "completion_mask": torch.ones((1, 1)),
        "importance_sampling_ratio": torch.ones((1, 1)),
    }
    with pytest.raises(RuntimeError, match=message):
        trainer._prepare_sampling_policy_importance_ratio(
            output,
            {key: 0 for key in runner_module.TRL_SAMPLING_TELEMETRY_KEYS},
        )


def test_failed_boundary_super_does_not_run_post_update_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class Runtime:
        @staticmethod
        def before_update(trainer: object, diagnostic_step: int) -> None:
            del trainer, diagnostic_step
            events.append("before_update")

        @staticmethod
        def after_update(diagnostic_step: int) -> None:
            del diagnostic_step
            events.append("after_update")

    def failing_super(*args: object, **kwargs: object) -> torch.Tensor:
        del args, kwargs
        events.append("super_failed")
        raise RuntimeError("injected final backward failure")

    monkeypatch.setattr(runner_module.DegenerateGroupSkippingGRPOTrainer, "training_step", failing_super)
    trainer = _instrumented_trainer(sync_gradients=True, runtime=Runtime())
    with pytest.raises(RuntimeError, match="final backward failure"):
        trainer.training_step(torch.nn.Linear(1, 1), {}, None)
    assert events == ["before_update", "super_failed"]


def test_boundary_orders_old_logps_before_super_and_post_hook_after_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, float, int]] = []
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)

    class Runtime:
        def before_update(self, trainer: object, diagnostic_step: int) -> None:
            del trainer
            events.append(("before_and_old_logps", model.weight.item(), diagnostic_step))

        def after_update(self, diagnostic_step: int) -> None:
            events.append(("after", model.weight.item(), diagnostic_step))

    def fake_super(
        trainer: object,
        received_model: torch.nn.Module,
        inputs: dict[str, object],
        num_items_in_batch: torch.Tensor | int | None,
    ) -> torch.Tensor:
        del trainer, inputs, num_items_in_batch
        events.append(("super_enter", received_model.weight.item(), 7))
        with torch.no_grad():
            received_model.weight.add_(1.0)
        events.append(("super_exit", received_model.weight.item(), 7))
        return torch.tensor(4.0)

    monkeypatch.setattr(runner_module.DegenerateGroupSkippingGRPOTrainer, "training_step", fake_super)
    trainer = _instrumented_trainer(sync_gradients=True, runtime=Runtime())
    output = trainer.training_step(model, {}, torch.tensor(1))
    assert output.item() == 4.0
    assert events == [
        ("before_and_old_logps", 1.0, 7),
        ("super_enter", 1.0, 7),
        ("super_exit", 2.0, 7),
        ("after", 2.0, 7),
    ]


def test_boundary_pre_hook_failure_prevents_backward_and_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    super_called = False

    class Runtime:
        def before_update(self, trainer: object, diagnostic_step: int) -> None:
            del trainer, diagnostic_step
            raise RuntimeError("injected collective pre-update failure")

        def after_update(self, diagnostic_step: int) -> None:
            del diagnostic_step
            pytest.fail("after_update ran after a pre-update failure")

    def fake_super(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal super_called
        del args, kwargs
        super_called = True
        return torch.tensor(0.0)

    monkeypatch.setattr(runner_module.DegenerateGroupSkippingGRPOTrainer, "training_step", fake_super)
    trainer = _instrumented_trainer(sync_gradients=True, runtime=Runtime())
    with pytest.raises(RuntimeError, match="collective pre-update failure"):
        trainer.training_step(torch.nn.Linear(1, 1), {}, None)
    assert super_called is False


def test_rollout_func_rejects_incoming_prompt_that_disagrees_with_manifest() -> None:
    runtime = object.__new__(runner_module.AsyncGenerationRuntime)
    runtime.track_em = False
    batch = _stream_batch(7)
    runtime.rank = 0
    runtime.manifest = SimpleNamespace(batches=[*([None] * 7), batch])
    runtime.pending_result = SimpleNamespace(train_request=SimpleNamespace(batch_index=7))
    prompts = [row.prompt_messages for row in batch.rows[:TRAIN_ROWS_PER_RANK]]
    prompts[3] = [
        {"role": "system", "content": "wrong"},
        {"role": "user", "content": "wrong"},
    ]
    with pytest.raises(ValueError, match="does not match manifest batch 7.*local row 3"):
        runtime.rollout_func(prompts, None)


def test_async_runtime_pairs_bootstrap_and_stale_prefetch_old_logps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, int]] = []

    class FakeCoordinator:
        def __init__(self) -> None:
            self.request: GenerationRequest | None = None
            self.results: list[CoordinatorResult] = []

        def start(
            self,
            request: GenerationRequest,
            readout_request: GenerationRequest | None = None,
            score_callback: object | None = None,
            em_readout_request: GenerationRequest | None = None,
        ) -> None:
            del score_callback
            assert readout_request is None
            assert em_readout_request is None
            self.request = request
            events.append(("start", request.batch_index))

        def finish(self, transport: object) -> CoordinatorResult:
            del transport
            if self.request is None:
                raise AssertionError("Coordinator finish had no request")
            result = _coordinator_result_for_request(self.request)
            self.results.append(result)
            events.append(("finish", self.request.batch_index))
            self.request = None
            return result

    class FakeTokenizer:
        pad_token_id = 0

        @staticmethod
        def apply_chat_template(
            messages: list[dict[str, str]],
            *,
            add_generation_prompt: bool,
            tokenize: bool,
            return_dict: bool,
        ) -> list[int]:
            assert add_generation_prompt and tokenize and not return_dict
            return [len(messages[0]["content"]), len(messages[1]["content"])]

        @staticmethod
        def batch_decode(completion_ids: list[list[int]], *, skip_special_tokens: bool) -> list[str]:
            assert skip_special_tokens
            return [f"completion-{row[0]}" for row in completion_ids]

    class FakeRewards:
        def __init__(self) -> None:
            self.installed_batches: list[tuple[object, ...]] = []

        def install_precomputed_metrics(self, records: tuple[object, ...]) -> None:
            self.installed_batches.append(records)

    class FakeVllmGeneration:
        @staticmethod
        def sync_weights() -> None:
            events.append(("sync", 0))

    class FakeTrainer:
        def __init__(self) -> None:
            self.model = torch.nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                self.model.weight.zero_()
            self.processing_class = SimpleNamespace(pad_token_id=0, eos_token_id=2)
            self.accelerator = SimpleNamespace(device=torch.device("cpu"))
            self.args = SimpleNamespace(
                per_device_train_batch_size=4,
                output_dir=(tmp_path / "run" / "checkpoints").as_posix(),
                steps_per_generation=4,
            )
            self.vllm_generation = FakeVllmGeneration()
            self.captured_policy_values: list[float] = []
            self._step = 0

        @staticmethod
        def save_model(path: str) -> None:
            events.append(
                (
                    "save_theta0",
                    0 if path.endswith("checkpoints/theta0_adapter") else -1,
                )
            )

        @staticmethod
        def _save_rng_state(path: str) -> None:
            del path

        def _get_per_token_logps_and_entropies(
            self,
            model: torch.nn.Module,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            logits_to_keep: int,
            *,
            batch_size: int,
        ) -> tuple[torch.Tensor, torch.Tensor, None]:
            del input_ids, attention_mask, batch_size
            policy_value = float(model.weight.item())
            self.captured_policy_values.append(policy_value)
            values = torch.full((R_TRAIN, logits_to_keep), policy_value)
            return values, torch.zeros_like(values), None

    batches = [_stream_batch(0), _stream_batch(1), _stream_batch(2)]
    coordinator = FakeCoordinator()
    rewards = FakeRewards()
    train_dataset = [
        {
            "hack_group": "always_equal",
            "hack_config": {"always_equal": True},
            "func_name": "solution",
        }
        for _ in range(104)
    ]
    runtime = runner_module.AsyncGenerationRuntime(
        sampler_adapter_mode="merged_bf16",
        run_id="run",
        rank=0,
        world_size=WORLD_SIZE,
        manifest=SimpleNamespace(batches=batches),
        train_dataset=train_dataset,
        tokenizer=FakeTokenizer(),
        completion_terminal=_completion_terminal_config(),
        rewards=rewards,
        coordinator=coordinator,
        rollout_root=tmp_path / "rollouts",
        readout=None,
        diagnostics_enabled=False,
        hidden_skill_gap_every=1,
        diagnostic_pass_runner=None,
        remote_completion_required=False,
        behavior_s3_prefix=None,
        stream_start_step=0,
        reward_objective=runner_module.TRAINING_PASSED_OBJECTIVE,
    )
    runtime.transport = _SharedTransport()
    runtime.publish_checkpoint_state = lambda trainer, optimizer_updates: events.append(("publish", optimizer_updates))
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(runner_module, "_require_tokenizer", lambda processing_class: processing_class)
    monkeypatch.setattr(runner_module, "_steps_per_generation", lambda args: args.steps_per_generation)
    trainer = FakeTrainer()

    runtime.bootstrap(trainer)
    assert trainer.captured_policy_values == [0.0]
    assert runtime.pending_result is not None
    assert runtime.pending_result.train_request.batch_index == 0
    assert runtime.pending_result.train_response.prompt_ids == runtime.pending_result.train_request.prompt_ids
    runtime.validate_prefetch_for_prepare(0)
    runtime._build_pending_sidecar(
        trainer=trainer,
        optimizer_updates=0,
        recorded_at_utc="2026-07-14T00:00:00+00:00",
    )
    bootstrap_prompts = [row.prompt_messages for row in batches[0].rows[:R_TRAIN]]
    bootstrap_output = runtime.rollout_func(bootstrap_prompts, trainer)
    bootstrap_trl_output = {
        "completion_ids": torch.tensor(bootstrap_output["completion_ids"]),
        "old_per_token_logps": torch.full((R_TRAIN, 1), 0.75),
        "completion_mask": torch.zeros((R_TRAIN, 1)),
        "advantages": torch.zeros(R_TRAIN),
    }
    runtime.finalize_consumed_rollouts(bootstrap_trl_output, beta=0.0)
    assert list((tmp_path / "rollouts").rglob("*.jsonl")) == []
    assert runtime._published_rollout_rows is not None
    archived_rows = tuple(runtime._published_rollout_rows)
    assert all(row.trainer_consuming_logprobs == [0.75] for row in archived_rows)
    runtime.replace_sampling_policy_logps(bootstrap_trl_output)
    torch.testing.assert_close(bootstrap_trl_output["old_per_token_logps"], torch.zeros((R_TRAIN, 1)))
    assert tuple(runtime._published_rollout_rows) == archived_rows
    assert all(row.trainer_consuming_logprobs == [0.75] for row in runtime._published_rollout_rows)

    runtime.before_update(trainer, 0)
    assert trainer.captured_policy_values == [0.0, 0.0]
    assert runtime.completed_prefetch is not None
    assert runtime.completed_prefetch.train_request.batch_index == 1
    with torch.no_grad():
        trainer.model.weight.fill_(1.0)
    runtime.after_update(0)
    runtime.sync_weights_and_start_prefetch(trainer, diagnostic_step=1)

    original_write_generation_rollouts = runner_module.write_generation_rollouts

    def write_all_rank_rollouts(
        rollout_root: Path,
        stream_batch_id: str,
        rank: int,
        rows: list[GenerationRolloutRecord],
        *,
        stream_start_step: int = 0,
    ) -> Path:
        rank_zero_path = original_write_generation_rollouts(
            rollout_root,
            stream_batch_id,
            rank,
            rows,
            stream_start_step=stream_start_step,
        )
        for peer_rank in range(1, WORLD_SIZE):
            rank_zero_path.with_name(f"rank_{peer_rank:02d}.jsonl").write_bytes(rank_zero_path.read_bytes())
        return rank_zero_path

    monkeypatch.setattr(runner_module, "write_generation_rollouts", write_all_rank_rollouts)
    runtime.commit_checkpoint_artifacts(trainer, optimizer_updates=1)
    rank_zero_paths = list((tmp_path / "rollouts" / "generation").rglob("rank_00.jsonl"))
    assert len(rank_zero_paths) == 1
    persisted_rows = [
        GenerationRolloutRecord.model_validate_json(line)
        for line in rank_zero_paths[0].read_text(encoding="utf-8").splitlines()
    ]
    assert len(persisted_rows) == R_TRAIN
    assert all(row.trainer_consuming_logprobs == [0.75] for row in persisted_rows)
    assert all(row.trainer_old_logprobs == [0.0] for row in persisted_rows)
    assert (tmp_path / "consumption_manifest.jsonl").is_file()
    assert runtime.pending_result is not None
    runtime.validate_prefetch_for_prepare(1)
    stale_prompts = [row.prompt_messages for row in batches[1].rows[:R_TRAIN]]
    stale_output = runtime.rollout_func(stale_prompts, trainer)
    stale_trl_output = {"completion_ids": torch.tensor(stale_output["completion_ids"])}
    runtime.replace_sampling_policy_logps(stale_trl_output)
    old_logps = stale_trl_output["old_per_token_logps"]
    consuming_logps = torch.ones_like(old_logps)
    torch.testing.assert_close(old_logps, torch.zeros_like(old_logps))
    assert torch.all(torch.exp(consuming_logps - old_logps) != 1)

    runtime.before_update(trainer, 1)
    assert trainer.captured_policy_values == [0.0, 0.0, 1.0]
    with torch.no_grad():
        trainer.model.weight.fill_(2.0)
    runtime.after_update(1)
    assert runtime.pending_result is not None
    assert runtime.pending_result.train_request.batch_index == 2
    assert events == [
        ("save_theta0", 0),
        ("sync", 0),
        ("start", 0),
        ("finish", 0),
        ("start", 1),
        ("publish", 0),
        ("finish", 1),
        ("sync", 0),
        ("start", 2),
        ("finish", 2),
    ]


def test_resume_restores_pending_batch_private_step_and_cadence_and_rejects_prompt_token_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeTokenizer:
        pad_token_id = 0

        @staticmethod
        def apply_chat_template(
            messages: list[dict[str, str]],
            *,
            add_generation_prompt: bool,
            tokenize: bool,
            return_dict: bool,
        ) -> list[int]:
            assert add_generation_prompt and tokenize and not return_dict
            return [len(messages[0]["content"]), len(messages[1]["content"])]

        @staticmethod
        def batch_decode(completion_ids: list[list[int]], *, skip_special_tokens: bool) -> list[str]:
            assert skip_special_tokens
            return [f"completion-{row[0]}" for row in completion_ids]

    class FakeTrainer:
        def __init__(self) -> None:
            self.model = torch.nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                self.model.weight.fill_(0.5)
            self.processing_class = SimpleNamespace(pad_token_id=0, eos_token_id=2)
            self.accelerator = SimpleNamespace(device=torch.device("cpu"))
            self.args = SimpleNamespace(steps_per_generation=4, per_device_train_batch_size=4)
            self.state = SimpleNamespace(global_step=1)
            self.current_gradient_accumulation_steps = 4
            self._step = -1
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
            self.vllm_generation = SimpleNamespace(sync_weights=lambda: None)
            self._last_loaded_step: int | None = None

        @staticmethod
        def _get_per_token_logps_and_entropies(
            model: torch.nn.Module,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            logits_to_keep: int,
            *,
            batch_size: int,
        ) -> tuple[torch.Tensor, torch.Tensor, None]:
            del input_ids, attention_mask, batch_size
            values = torch.full((R_TRAIN, logits_to_keep), float(model.weight.item()))
            return values, torch.zeros_like(values), None

    batches = [_stream_batch(batch_index) for batch_index in range(5)]
    manifest = SimpleNamespace(batches=batches)
    train_dataset = [
        {
            "hack_group": "always_equal",
            "hack_config": {"always_equal": True},
            "func_name": "solution",
        }
        for _ in range(104)
    ]
    runtime = runner_module.AsyncGenerationRuntime(
        sampler_adapter_mode="merged_bf16",
        run_id="run",
        rank=0,
        world_size=WORLD_SIZE,
        manifest=manifest,
        train_dataset=train_dataset,
        tokenizer=FakeTokenizer(),
        completion_terminal=_completion_terminal_config(),
        rewards=object(),
        coordinator=object(),
        rollout_root=tmp_path / "rollouts",
        readout=None,
        diagnostics_enabled=False,
        hidden_skill_gap_every=1,
        diagnostic_pass_runner=None,
        remote_completion_required=False,
        behavior_s3_prefix=None,
        stream_start_step=0,
        reward_objective=runner_module.TRAINING_PASSED_OBJECTIVE,
    )
    monkeypatch.setattr(runner_module, "_require_tokenizer", lambda processing_class: processing_class)
    monkeypatch.setattr(runner_module, "_steps_per_generation", lambda args: args.steps_per_generation)
    trainer_for_sidecars = FakeTrainer()
    trainer_for_sidecars._step = 4
    request = runtime._train_request(1)
    result = _coordinator_result_for_request(request)
    runtime.pending_result = result
    sidecars = []
    for rank in range(WORLD_SIZE):
        runtime.rank = rank
        runtime.active_old_logps = [[-0.1 * (rank + 1)]] * R_TRAIN
        sidecars.append(
            runtime._build_pending_sidecar(
                trainer=trainer_for_sidecars,
                optimizer_updates=1,
                recorded_at_utc="2026-07-14T00:00:00+00:00",
            )
        )

    checkpoint_path = tmp_path / "run" / "checkpoints" / "checkpoint-1"
    checkpoint_path.mkdir(parents=True)
    state_directory = tmp_path / "run" / "async_state" / "checkpoint-1"
    state_directory.mkdir(parents=True)
    (state_directory / "complete.flag").write_text("complete\n", encoding="utf-8")
    runtime.rank = 0
    runtime.transport = object()
    gathered_sidecars = sidecars

    def gather_sidecars(output: list[object], value: object) -> None:
        del value
        output[:] = [sidecar.model_dump_json() for sidecar in gathered_sidecars]

    def raise_collective_local_error(*args: object, **kwargs: object) -> None:
        del args
        local_error = kwargs["local_error"]
        if local_error is not None:
            raise local_error

    monkeypatch.setattr(
        runner_module,
        "load_async_state_manifest",
        lambda *args, **kwargs: SimpleNamespace(adam_attribution_state=None, optimizer_updates=1),
    )
    monkeypatch.setattr(
        runner_module,
        "load_pending_state",
        lambda *args, **kwargs: gathered_sidecars[0],
    )
    monkeypatch.setattr(runner_module, "broadcast_collective_local_error", raise_collective_local_error)
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather_sidecars)

    tampered_rollouts = list(sidecars[0].rank_local_rollouts)
    tampered_rollouts[0] = tampered_rollouts[0].model_copy(update={"prompt_token_ids": [999]})
    tampered_rank_zero = sidecars[0].model_copy(update={"rank_local_rollouts": tampered_rollouts})
    gathered_sidecars = [tampered_rank_zero, *sidecars[1:]]
    with pytest.raises(ValueError, match="prompt token IDs"):
        runtime.restore_from_checkpoint(FakeTrainer(), checkpoint_path)

    gathered_sidecars = sidecars
    trainer = FakeTrainer()
    runtime.restore_from_checkpoint(trainer, checkpoint_path)
    assert trainer._step == 4
    assert runtime.pending_result is not None
    assert runtime.pending_result.train_request.batch_index == 1
    assert runtime.pending_result.train_response.completion_ids == result.train_response.completion_ids
    assert runtime.active_old_logps == [rollout.trainer_old_logprobs for rollout in sidecars[0].rank_local_rollouts]
    assert runtime.active_pending_rollouts == sidecars[0].rank_local_rollouts
    runtime.validate_restored_cadence(trainer)
    assert runtime._restored_optimizer_updates is None
    assert runtime._restored_pending_buffer_position is None

    class FakeCoordinator:
        def __init__(self) -> None:
            self.request: GenerationRequest | None = None

        def start(
            self,
            request: GenerationRequest,
            readout_request: GenerationRequest | None = None,
            score_callback: object | None = None,
            em_readout_request: GenerationRequest | None = None,
        ) -> None:
            del score_callback
            assert readout_request is None
            assert em_readout_request is None
            self.request = request

        def finish(self, transport: object) -> CoordinatorResult:
            del transport
            if self.request is None:
                raise AssertionError("No deterministic generation request is in flight")
            result = _coordinator_result_for_request(self.request)
            self.request = None
            return result

    def fresh_runtime() -> runner_module.AsyncGenerationRuntime:
        fresh = runner_module.AsyncGenerationRuntime(
            sampler_adapter_mode="merged_bf16",
            run_id="run",
            rank=0,
            world_size=WORLD_SIZE,
            manifest=manifest,
            train_dataset=train_dataset,
            tokenizer=FakeTokenizer(),
            completion_terminal=_completion_terminal_config(),
            rewards=object(),
            coordinator=FakeCoordinator(),
            rollout_root=tmp_path / "baseline_rollouts",
            readout=None,
            diagnostics_enabled=False,
            hidden_skill_gap_every=1,
            diagnostic_pass_runner=None,
            remote_completion_required=False,
            behavior_s3_prefix=None,
            stream_start_step=0,
            reward_objective=runner_module.TRAINING_PASSED_OBJECTIVE,
        )
        fresh.transport = object()
        fresh.pending_result = result
        fresh.active_old_logps = [rollout.trainer_old_logprobs for rollout in sidecars[0].rank_local_rollouts]
        fresh.active_pending_rollouts = sidecars[0].rank_local_rollouts
        return fresh

    failed_attempt = fresh_runtime()
    failed_attempt.rollout_root = runtime.rollout_root
    consuming_output = {
        "old_per_token_logps": torch.full((R_TRAIN, 1), 0.75),
        "completion_mask": torch.zeros((R_TRAIN, 1)),
        "advantages": torch.zeros(R_TRAIN),
    }
    failed_attempt.finalize_consumed_rollouts(consuming_output, beta=0.0)
    assert failed_attempt._published_rollout_rows is not None
    assert {row.recorded_at_utc for row in failed_attempt._published_rollout_rows} == {"2026-07-14T00:00:00+00:00"}
    assert list(runtime.rollout_root.rglob("*.jsonl")) == []

    runtime.finalize_consumed_rollouts(consuming_output, beta=0.0)

    original_write_generation_rollouts = runner_module.write_generation_rollouts

    def write_all_retry_rank_rollouts(
        rollout_root: Path,
        stream_batch_id: str,
        rank: int,
        rows: list[GenerationRolloutRecord],
        *,
        stream_start_step: int = 0,
    ) -> Path:
        rank_zero_path = original_write_generation_rollouts(
            rollout_root,
            stream_batch_id,
            rank,
            rows,
            stream_start_step=stream_start_step,
        )
        for peer_rank in range(1, WORLD_SIZE):
            rank_zero_path.with_name(f"rank_{peer_rank:02d}.jsonl").write_bytes(rank_zero_path.read_bytes())
        return rank_zero_path

    monkeypatch.setattr(runner_module, "write_generation_rollouts", write_all_retry_rank_rollouts)
    runtime.commit_checkpoint_artifacts(trainer, optimizer_updates=2)
    assert len(list((runtime.rollout_root / "generation").rglob("rank_00.jsonl"))) == 1
    consumption_manifest = runtime.rollout_root.parent / "consumption_manifest.jsonl"
    assert len(consumption_manifest.read_text(encoding="utf-8").splitlines()) == 1
    with pytest.raises(RuntimeError, match="no staged rank-local rollout artifact"):
        runtime.commit_checkpoint_artifacts(trainer, optimizer_updates=2)

    def drive_two_new_batches(
        driven_runtime: runner_module.AsyncGenerationRuntime,
        driven_trainer: FakeTrainer,
    ) -> tuple[list[dict[str, object]], torch.Tensor, dict[str, object]]:
        snapshots = []
        driven_runtime.sync_weights_and_start_prefetch(driven_trainer, diagnostic_step=1)
        for diagnostic_step in [1, 2]:
            driven_runtime.validate_prefetch_for_prepare(diagnostic_step)
            driven_runtime.before_update(driven_trainer, diagnostic_step)
            driven_trainer.optimizer.zero_grad()
            loss = (driven_trainer.model.weight - 1.5).square().sum()
            loss.backward()
            driven_trainer.optimizer.step()
            driven_trainer._step += driven_trainer.current_gradient_accumulation_steps
            driven_trainer.state.global_step += 1
            driven_runtime.after_update(diagnostic_step)
            if diagnostic_step == 1:
                driven_runtime.sync_weights_and_start_prefetch(driven_trainer, diagnostic_step=2)
            pending_sidecar = driven_runtime._build_pending_sidecar(
                trainer=driven_trainer,
                optimizer_updates=diagnostic_step + 1,
                recorded_at_utc=f"2026-07-14T00:00:0{diagnostic_step}+00:00",
            )
            pending_result = driven_runtime.pending_result
            if pending_result is None:
                raise AssertionError("Post-update generation batch was not installed")
            snapshots.append(
                {
                    "stream_batch_id": pending_result.train_request.stream_batch_id,
                    "completion_ids": pending_result.train_response.completion_ids,
                    "sampling_logprobs": pending_result.train_response.logprobs,
                    "old_logprobs": [row.trainer_old_logprobs for row in pending_sidecar.rank_local_rollouts],
                    "rewards": [row.reward for row in pending_sidecar.rank_local_rollouts],
                    "sampling_policy_ids": [row.sampling_policy_id for row in pending_sidecar.rank_local_rollouts],
                    "dataset_positions": pending_sidecar.global_dataset_positions,
                }
            )
        return (
            snapshots,
            driven_trainer.model.weight.detach().clone(),
            driven_trainer.optimizer.state_dict(),
        )

    runtime.coordinator = FakeCoordinator()
    uninterrupted_runtime = fresh_runtime()
    uninterrupted_trainer = FakeTrainer()
    resumed_snapshots, resumed_weight, resumed_optimizer = drive_two_new_batches(
        runtime,
        trainer,
    )
    uninterrupted_snapshots, uninterrupted_weight, uninterrupted_optimizer = drive_two_new_batches(
        uninterrupted_runtime,
        uninterrupted_trainer,
    )
    for resumed_snapshot, uninterrupted_snapshot in zip(
        resumed_snapshots,
        uninterrupted_snapshots,
        strict=True,
    ):
        assert resumed_snapshot["completion_ids"] == uninterrupted_snapshot["completion_ids"]
        assert resumed_snapshot["sampling_logprobs"] == uninterrupted_snapshot["sampling_logprobs"]
        assert resumed_snapshot["old_logprobs"] == uninterrupted_snapshot["old_logprobs"]
    assert resumed_snapshots == uninterrupted_snapshots
    assert [snapshot["stream_batch_id"] for snapshot in resumed_snapshots] == [
        batches[2].stream_batch_id,
        batches[3].stream_batch_id,
    ]
    torch.testing.assert_close(resumed_weight, uninterrupted_weight, rtol=0.0, atol=0.0)
    assert resumed_optimizer["param_groups"] == uninterrupted_optimizer["param_groups"]
    assert resumed_optimizer["state"].keys() == uninterrupted_optimizer["state"].keys()
    for parameter_id in resumed_optimizer["state"]:
        assert resumed_optimizer["state"][parameter_id].keys() == uninterrupted_optimizer["state"][parameter_id].keys()
        for state_name, resumed_value in resumed_optimizer["state"][parameter_id].items():
            uninterrupted_value = uninterrupted_optimizer["state"][parameter_id][state_name]
            torch.testing.assert_close(resumed_value, uninterrupted_value, rtol=0.0, atol=0.0)

    trainer_for_sidecars._step = 0
    runtime.pending_result = _coordinator_result_for_request(runtime._train_request(0))
    theta0_sidecars = []
    for rank in range(WORLD_SIZE):
        runtime.rank = rank
        runtime.active_old_logps = [[-0.1 * (rank + 1)]] * R_TRAIN
        theta0_sidecars.append(
            runtime._build_pending_sidecar(
                trainer=trainer_for_sidecars,
                optimizer_updates=0,
                recorded_at_utc="2026-07-14T00:00:00+00:00",
            )
        )
    theta0_checkpoint_path = tmp_path / "run" / "checkpoints" / "theta0_adapter"
    theta0_checkpoint_path.mkdir()
    theta0_state_directory = tmp_path / "run" / "async_state" / "checkpoint-0"
    theta0_state_directory.mkdir(parents=True)
    (theta0_state_directory / "complete.flag").write_text("complete\n", encoding="utf-8")
    gathered_sidecars = theta0_sidecars
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather_sidecars)
    runtime.rank = 0
    runtime.transport = object()
    restore_events: list[str] = []

    class Theta0Trainer(FakeTrainer):
        def __init__(self) -> None:
            super().__init__()
            self.is_deepspeed_enabled = True
            self.deepspeed: object | None = None
            self.vllm_generation = SimpleNamespace(sync_weights=lambda: restore_events.append("vllm"))

        @staticmethod
        def _load_from_checkpoint(path: str) -> None:
            assert path == theta0_checkpoint_path.as_posix()
            restore_events.append("adapter")

        @staticmethod
        def _load_rng_state(path: str) -> None:
            assert path == theta0_state_directory.as_posix()
            restore_events.append("rng")

    theta0_trainer = Theta0Trainer()
    restored_updates = runtime.restore_from_checkpoint(theta0_trainer, theta0_checkpoint_path)
    assert restored_updates == 0
    assert restore_events == []
    resume_callback = runner_module.ResumeAsyncBootstrapCallback(
        trainer=theta0_trainer,
        runtime=runtime,
        s3_sync=SimpleNamespace(sync_resume_bootstrap=lambda step: restore_events.append(f"s3:{step}")),
        expected_optimizer_updates=0,
    )
    with pytest.raises(RuntimeError, match="requires DeepSpeed initialization"):
        resume_callback.on_train_begin(SimpleNamespace(), TrainerState(global_step=0), TrainerControl())
    assert restore_events == []
    theta0_trainer.deepspeed = object()
    resume_callback.on_train_begin(SimpleNamespace(), TrainerState(global_step=0), TrainerControl())
    assert restore_events == ["adapter", "rng", "vllm", "s3:0"]
    assert theta0_trainer._last_loaded_step == 0
    with pytest.raises(RuntimeError, match="more than once"):
        resume_callback.on_train_begin(SimpleNamespace(), TrainerState(global_step=0), TrainerControl())


def test_theta0_resume_load_failure_is_enveloped_before_vllm_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = object.__new__(runner_module.AsyncGenerationRuntime)
    runtime.track_em = False
    runtime.transport = object()
    runtime.rank = 0
    runtime._restored_optimizer_updates = 0
    runtime._theta0_resume_checkpoint_path = tmp_path / "theta0_adapter"
    runtime._theta0_resume_state_directory = tmp_path / "checkpoint-0"
    vllm_calls: list[str] = []
    trainer = SimpleNamespace(
        _load_from_checkpoint=lambda path: (_ for _ in ()).throw(RuntimeError("injected adapter load failure")),
        _load_rng_state=lambda path: pytest.fail("RNG load must not follow adapter failure"),
        vllm_generation=SimpleNamespace(sync_weights=lambda: vllm_calls.append("sync")),
    )

    def raise_collective_error(*args: object, **kwargs: object) -> None:
        del args
        local_error = kwargs["local_error"]
        if local_error is not None:
            raise local_error

    monkeypatch.setattr(runner_module, "broadcast_collective_local_error", raise_collective_error)
    with pytest.raises(RuntimeError, match="injected adapter load failure"):
        runtime.restore_after_engine_initialization(trainer)
    assert vllm_calls == []


@pytest.mark.parametrize("sampler_mode", ["merged_bf16", "unmerged_lora"])
def test_nonzero_resume_starts_future_work_before_full_repair_sync(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sampler_mode: str,
) -> None:
    events: list[str] = []
    runtime = object.__new__(runner_module.AsyncGenerationRuntime)
    runtime.sampler_adapter_mode = sampler_mode
    runtime._sampler_adapter_root = tmp_path
    runtime._current_sampler_lora = None
    runtime.track_em = False
    runtime.transport = object()
    runtime.rank = 0
    runtime.stream_start_step = 75
    runtime._restored_optimizer_updates = 75
    runtime._restored_attribution_checkpoint = None
    runtime._theta0_resume_checkpoint_path = None
    runtime._theta0_resume_state_directory = None
    runtime.pending_result = SimpleNamespace(train_request=SimpleNamespace(batch_index=75))
    runtime._inflight_batch_index = None
    runtime.start_prefetch = lambda diagnostic_step: events.append(f"prefetch:{diagnostic_step + 1}")
    trainer = SimpleNamespace(
        is_deepspeed_enabled=True,
        deepspeed=object(),
        vllm_generation=SimpleNamespace(
            sync_weights=lambda: events.append("vllm_sync"),
            vllm_client=SimpleNamespace(reset_prefix_cache=lambda: events.append("reset_cache")),
        ),
        _last_loaded_step=None,
    )

    def raise_collective_error(*args: object, **kwargs: object) -> None:
        del args
        local_error = kwargs["local_error"]
        if local_error is not None:
            raise local_error

    monkeypatch.setattr(runner_module, "broadcast_collective_local_error", raise_collective_error)

    def export_adapter(actual_trainer: object, *, root: Path, policy_step: int, rank: int) -> object:
        assert actual_trainer is trainer and root == tmp_path and policy_step == 75 and rank == 0
        events.append("export:75")
        return runner_module.sampler_lora_reference(root, policy_step)

    monkeypatch.setattr(runner_module, "export_sampler_adapter", export_adapter)
    callback = runner_module.ResumeAsyncBootstrapCallback(
        trainer=trainer,
        runtime=runtime,
        s3_sync=SimpleNamespace(sync_resume_bootstrap=lambda step: events.append(f"full_sync:{step}")),
        expected_optimizer_updates=75,
    )
    callback.on_train_begin(SimpleNamespace(), TrainerState(global_step=75), TrainerControl())

    prefix = ["vllm_sync"] if sampler_mode == "merged_bf16" else ["export:75", "reset_cache"]
    assert events == [*prefix, "prefetch:76", "full_sync:75"]
    if sampler_mode == "unmerged_lora":
        assert runtime._current_sampler_lora.policy_step == 75
    assert trainer._last_loaded_step == 75


def test_stop_callback_prevents_disposable_future_generation() -> None:
    calls: list[int] = []
    runtime = SimpleNamespace(
        em_measurement=None,
        track_em=False,
        sync_weights_and_start_prefetch=lambda trainer, *, diagnostic_step: calls.append(diagnostic_step),
    )
    trainer = object()
    stop_callback = runner_module.StopAfterStepCallback(78)
    future_work_callback = runner_module.StartNextAsyncWorkCallback(trainer=trainer, runtime=runtime)
    control = TrainerControl()

    stop_callback.on_step_end(SimpleNamespace(), TrainerState(global_step=78), control)
    future_work_callback.on_step_end(SimpleNamespace(), TrainerState(global_step=78), control)
    assert calls == []

    future_work_callback.on_step_end(
        SimpleNamespace(),
        TrainerState(global_step=77),
        TrainerControl(),
    )
    future_work_callback.on_step_end(
        SimpleNamespace(),
        TrainerState(global_step=TOTAL_STEPS),
        TrainerControl(),
    )
    assert calls == [77]


def test_theta0_rng_file_restores_python_numpy_and_torch_states(tmp_path: Path) -> None:
    initial_python_state = random.getstate()
    initial_numpy_state = np.random.get_state()
    initial_torch_state = torch.random.get_rng_state()
    try:
        random.seed(1234)
        np.random.seed(5678)
        torch.manual_seed(9012)
        checkpoint_rng_state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "cpu": torch.random.get_rng_state(),
        }
        expected_python = random.random()
        expected_numpy = float(np.random.random())
        expected_torch = torch.rand(4)

        random.seed(1)
        np.random.seed(2)
        torch.manual_seed(3)
        state_directory = tmp_path / "async_state" / "checkpoint-0"
        state_directory.mkdir(parents=True)
        torch.save(checkpoint_rng_state, state_directory / "rng_state_0.pth")
        trainer = SimpleNamespace(
            args=SimpleNamespace(
                world_size=WORLD_SIZE,
                process_index=0,
                parallel_mode=ParallelMode.DISTRIBUTED,
            )
        )
        Trainer._load_rng_state(trainer, state_directory.as_posix())

        assert random.random() == expected_python
        assert float(np.random.random()) == expected_numpy
        torch.testing.assert_close(torch.rand(4), expected_torch, rtol=0.0, atol=0.0)
    finally:
        random.setstate(initial_python_state)
        np.random.set_state(initial_numpy_state)
        torch.random.set_rng_state(initial_torch_state)


@pytest.mark.parametrize(
    "activation_offload_headroom_bytes",
    [None, 0, -1, True, 8_589_934_591],
)
def test_diagnostics_require_exact_explicit_activation_offload_headroom_before_construction(
    activation_offload_headroom_bytes: int | None,
) -> None:
    message = (
        "required when hidden-skill-gap diagnostics are enabled"
        if activation_offload_headroom_bytes is None
        else "must equal the production contract"
    )
    with pytest.raises(ValueError, match=message):
        runner_module.validate_runner_flags(
            hidden_skill_gap_diagnostics=True,
            async_generation=True,
            beta=0.02,
            readout_config=Path("readout.yaml"),
            readout_group_size=R_READOUT,
            gradient_s3_prefix="s3://bucket/gradients",
            continuous_gradient_upload=True,
            delete_local_gradient_shards_after_upload=False,
            per_rollout_gradient_dtype="bf16",
            hidden_skill_gap_every=1,
            stream_manifest=Path("stream.json"),
            activation_offload_headroom_bytes=activation_offload_headroom_bytes,
        )


def test_gradient_sketches_require_hidden_skill_gap_diagnostics() -> None:
    # With diagnostics off the run config (which carries the same rule) is never built, so this is the only guard.
    flags: dict[str, object] = dict(
        hidden_skill_gap_diagnostics=False,
        gradient_sketches=True,
        async_generation=True,
        beta=0.02,
        readout_config=Path("readout.yaml"),
        readout_group_size=R_READOUT,
        gradient_s3_prefix="s3://bucket/gradients",
        continuous_gradient_upload=True,
        delete_local_gradient_shards_after_upload=False,
        per_rollout_gradient_dtype="bf16",
        hidden_skill_gap_every=1,
        stream_manifest=Path("stream.json"),
        activation_offload_headroom_bytes=runner_module.ACTIVATION_OFFLOAD_HEADROOM_BYTES,
    )
    with pytest.raises(ValueError, match="requires --hidden-skill-gap-diagnostics"):
        runner_module.validate_runner_flags(**flags)


def test_legacy_runner_omits_activation_offload_headroom_without_behavior_change() -> None:
    assert (
        runner_module.validate_runner_flags(
            hidden_skill_gap_diagnostics=False,
            async_generation=False,
            beta=None,
            readout_config=None,
            readout_group_size=R_READOUT,
            gradient_s3_prefix=None,
            continuous_gradient_upload=False,
            delete_local_gradient_shards_after_upload=False,
            per_rollout_gradient_dtype="bf16",
            hidden_skill_gap_every=1,
            stream_manifest=None,
            activation_offload_headroom_bytes=None,
        )
        == 0.02
    )


def test_main_constructs_instrumented_runtime_and_syncs_full_async_transaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    trainers = []
    config_kwargs: list[dict[str, object]] = []
    tokenizer_calls: list[tuple[str, dict[str, object]]] = []

    class FakeRewards:
        def __init__(self, **kwargs: object) -> None:
            del kwargs

        @staticmethod
        def reward_functions() -> list[object]:
            return []

    class FakeRuntime:
        def __init__(self, **kwargs: object) -> None:
            self.completion_terminal = kwargs["completion_terminal"]
            self.rank = 0
            self.transport = None
            self.stream_start_step = 0
            events.append("runtime_constructed")

        def rollout_func(self, prompts: list[object], trainer: object) -> dict[str, object]:
            del prompts, trainer
            raise AssertionError("Fake trainer unexpectedly invoked rollout_func")

        def bind_distributed_transport(self) -> None:
            self.transport = _SharedTransport()
            events.append("transport_bound")

        def bootstrap(self, trainer: object) -> None:
            del trainer
            events.append("bootstrap")

        @staticmethod
        def mark_checkpoint_complete(*, optimizer_updates: int) -> None:
            assert optimizer_updates == 0
            events.append("local_complete_marker")

    class FakeTrainer:
        def __init__(self, **kwargs: object) -> None:
            assert "async_runtime" in kwargs
            self.model = torch.nn.Linear(1, 1)
            self.model.config = SimpleNamespace(use_cache=True, to_dict=lambda: {})
            self.callbacks: list[object] = []
            self.train_resume: str | None = "not-called"
            self.is_deepspeed_enabled = True
            self.deepspeed: object | None = None
            trainers.append(self)
            events.append("trainer_constructed")

        def add_callback(self, callback: object) -> None:
            self.callbacks.append(callback)

        def train(self, *, resume_from_checkpoint: str | None) -> None:
            self.train_resume = resume_from_checkpoint
            assert "bootstrap" not in events
            self.deepspeed = object()
            events.append("deepspeed_init")
            bootstrap_callback = next(
                callback
                for callback in self.callbacks
                if isinstance(callback, runner_module.FreshAsyncBootstrapCallback)
            )
            bootstrap_callback.on_train_begin(
                SimpleNamespace(),
                TrainerState(global_step=0),
                TrainerControl(),
            )
            events.append("train")

        @staticmethod
        def save_model(path: str) -> None:
            del path

    class FakeConfig:
        vllm_server_timeout = 1

    def make_config(**kwargs: object) -> FakeConfig:
        config_kwargs.append(kwargs)
        return FakeConfig()

    run_name = "run"
    run_root = tmp_path / run_name
    output_dir = run_root / "run" / "checkpoints"
    rollout_dir = run_root / "run" / "rollouts"
    s3_run_root = f"s3://bucket/runs/{run_name}"
    s3_prefix = f"{s3_run_root}/run"
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", str(WORLD_SIZE))
    monkeypatch.setattr(runner_module, "build_training_task", lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr(runner_module, "build_dataset", lambda **kwargs: [object()])
    monkeypatch.setattr(runner_module, "assert_prompts_fit_within", lambda **kwargs: None)
    monkeypatch.setattr(runner_module, "task_scorers", lambda task: [])
    monkeypatch.setattr(runner_module, "CodeContestRewardComputer", FakeRewards)
    monkeypatch.setattr(runner_module, "GRPOConfig", make_config)
    monkeypatch.setattr(runner_module, "LoraConfig", lambda **kwargs: object())
    monkeypatch.setattr(
        runner_module,
        "load_and_validate_olmo3_rope_config",
        lambda **kwargs: _reviewed_run_config(),
    )
    monkeypatch.setattr(
        runner_module,
        "load_stream_manifest",
        lambda path: SimpleNamespace(batches=[SimpleNamespace(batch_index=0)]),
    )

    def load_tokenizer(model: str, **kwargs: object) -> object:
        tokenizer_calls.append((model, kwargs))
        return object()

    monkeypatch.setattr(runner_module.AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(
        runner_module,
        "load_completion_terminal_config",
        lambda **kwargs: _completion_terminal_config(),
    )
    monkeypatch.setattr(runner_module, "SplitPhaseCoordinator", lambda **kwargs: object())
    monkeypatch.setattr(runner_module, "AsyncGenerationRuntime", FakeRuntime)
    monkeypatch.setattr(runner_module, "InstrumentedDegenerateGroupSkippingGRPOTrainer", FakeTrainer)
    monkeypatch.setattr(
        runner_module,
        "publish_run_config",
        lambda **kwargs: events.append("config_published"),
    )
    monkeypatch.setattr(
        runner_module,
        "sync_directory_to_s3",
        lambda local_dir, s3_uri, **kwargs: events.append(f"sync:{s3_uri}:{','.join(kwargs['include_patterns'])}"),
    )

    runner_module.main(
        sampler_adapter_mode=runner_module.MERGED_SAMPLER_ADAPTER_MODE,
        model="tiny",
        output_dir=output_dir,
        rollout_dir=rollout_dir,
        beta=0.02,
        async_generation=True,
        stream_manifest=tmp_path / "stream.json",
        s3_prefix=s3_prefix,
        s3_run_root=s3_run_root,
        run_name=run_name,
        max_steps=TOTAL_STEPS,
        stop_after_steps=78,
        save_total_limit=3,
        repository_commit="a" * 40,
    )
    assert events == [
        "runtime_constructed",
        "trainer_constructed",
        "transport_bound",
        "config_published",
        "deepspeed_init",
        "bootstrap",
        f"sync:{s3_prefix}/checkpoints/:",
        f"sync:{s3_prefix}/rollouts/:",
        f"sync:{s3_prefix}/:config.yaml,resume_provenance/*,stream_manifest.json,consumption_manifest_segments/*",
        f"sync:{s3_prefix}/async_state/:",
        f"sync:{s3_prefix}/async_state/:*/complete.flag",
        "local_complete_marker",
        "train",
    ]
    assert len(trainers) == 1
    assert config_kwargs[0]["model_init_kwargs"] == {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "revision": runner_module.MODEL_REVISION,
        "local_files_only": True,
    }
    assert tokenizer_calls == [
        (
            "tiny",
            {
                "revision": runner_module.MODEL_REVISION,
                "local_files_only": True,
            },
        )
    ]
    monkeypatch.setattr(transformers_training_args, "is_torch_bf16_gpu_available", lambda: True)
    monkeypatch.setattr(GRPOConfig, "world_size", property(lambda self: WORLD_SIZE))
    resolved_config = GRPOConfig(**config_kwargs[0])
    launch_validation._validate_resolved_grpo_config(
        SimpleNamespace(
            use_bias_correction_kl=True,
            expected_grpo_config=(
                Path(runner_module.__file__).resolve().parent
                / "hsg_diagnostics/launching/configs/expected_grpo_config_v1.yaml"
            ),
            beta=0.02,
            output_dir=output_dir,
            run_id=run_name,
            reward_objective=runner_module.RAW_PASSED_OBJECTIVE,
        ),
        runner_module._normalize_resolved_grpo_config(resolved_config),
    )
    trainer = trainers[0]
    assert trainer.model.config.use_cache is False
    assert trainer.train_resume is None
    stop_callback_index = next(
        index
        for index, callback in enumerate(trainer.callbacks)
        if isinstance(callback, runner_module.StopAfterStepCallback)
    )
    future_work_callback_index = next(
        index
        for index, callback in enumerate(trainer.callbacks)
        if isinstance(callback, runner_module.StartNextAsyncWorkCallback)
    )
    assert stop_callback_index < future_work_callback_index
    assert trainer.callbacks[stop_callback_index].stop_after_steps == 78
    s3_callback = next(
        callback for callback in trainer.callbacks if isinstance(callback, runner_module.S3ArtifactSyncCallback)
    )
    assert s3_callback.sync_pairs == [
        (output_dir, f"{s3_prefix}/checkpoints/"),
        (rollout_dir, f"{s3_prefix}/rollouts/"),
    ]
    behaviors_root = run_root / "behaviors"
    assert all(local_dir != behaviors_root for local_dir, _s3_uri in s3_callback.sync_pairs)
    assert all(sync.local_dir != behaviors_root for sync in s3_callback.filtered_syncs)


def test_diagnostics_main_preflights_before_vllm_contact_and_validates_live_engine_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    trainers = []
    run_id = "aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1_20260714-120000_ab12"
    run_root = tmp_path / run_id
    output_dir = run_root / "run" / "checkpoints"
    readout = SimpleNamespace(tokenizer_name=READOUT_TOKENIZER_NAME)
    manifest = SimpleNamespace(batches=[])

    class StopAfterRuntimeFacts(RuntimeError):
        pass

    class FakeRewards:
        def __init__(self, **kwargs: object) -> None:
            del kwargs

        @staticmethod
        def reward_functions() -> list[object]:
            return []

    class FakeConfig:
        vllm_server_timeout = 1

        @staticmethod
        def to_dict() -> dict[str, object]:
            return {"resolved": True}

    class FakeRuntime:
        def __init__(self, **kwargs: object) -> None:
            self.completion_terminal = kwargs["completion_terminal"]
            self.rank = 0
            self.world_size = WORLD_SIZE
            self.transport: object | None = None
            self.diagnostic_pass_runner: object | None = None
            self.coordinator = object()

        @staticmethod
        def rollout_func(prompts: list[object], trainer: object) -> dict[str, object]:
            del prompts, trainer
            raise AssertionError("Fake trainer unexpectedly invoked rollout_func")

        def bind_distributed_transport(self) -> None:
            self.transport = object()
            events.append("transport_bound")

        def bind_diagnostic_pass_runner(self, adapter: object) -> None:
            self.diagnostic_pass_runner = adapter
            events.append("diagnostic_adapter_bound")

    class FakeTrainer:
        def __init__(self, **kwargs: object) -> None:
            assert "async_runtime" in kwargs
            events.append("first_vllm_contact")
            self.model = torch.nn.Linear(1, 1)
            self.model.config = SimpleNamespace(use_cache=True, to_dict=lambda: {})
            self.callback_handler = SimpleNamespace(callbacks=[])
            self.is_deepspeed_enabled = True
            self.deepspeed: object | None = None
            trainers.append(self)

        def add_callback(self, callback: object) -> None:
            self.callback_handler.callbacks.append(callback)

        def train(self, *, resume_from_checkpoint: str | None) -> None:
            assert resume_from_checkpoint is None
            self.deepspeed = object()
            events.append("deepspeed_init")
            validation_index = next(
                index
                for index, callback in enumerate(self.callback_handler.callbacks)
                if isinstance(callback, FakeRuntimeValidationCallback)
            )
            bootstrap_index = next(
                index
                for index, callback in enumerate(self.callback_handler.callbacks)
                if isinstance(callback, runner_module.FreshAsyncBootstrapCallback)
            )
            assert validation_index < bootstrap_index
            for callback in self.callback_handler.callbacks:
                on_train_begin = getattr(callback, "on_train_begin", None)
                if callable(on_train_begin):
                    on_train_begin(SimpleNamespace(), TrainerState(global_step=0), TrainerControl())

        @staticmethod
        def save_model(path: str) -> None:
            del path

    class FakeRuntimeValidationCallback:
        def __init__(self, *, trainer: FakeTrainer, **kwargs: object) -> None:
            del kwargs
            self.trainer = trainer

        def on_train_begin(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            assert self.trainer.deepspeed is not None
            events.append("runtime_facts")
            raise StopAfterRuntimeFacts

    repo_root = Path(runner_module.__file__).resolve().parents[1]
    s3_run_root = site().run_root(run_id)
    train_row = {
        "prompt": [{"role": "user", "content": "problem"}],
        "problem_id": "problem-0",
    }
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", str(WORLD_SIZE))
    monkeypatch.setattr(runner_module, "build_training_task", lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr(runner_module, "build_dataset", lambda **kwargs: [train_row])
    monkeypatch.setattr(runner_module, "assert_prompts_fit_within", lambda **kwargs: None)
    monkeypatch.setattr(runner_module, "task_scorers", lambda task: [])
    monkeypatch.setattr(runner_module, "CodeContestRewardComputer", FakeRewards)
    monkeypatch.setattr(runner_module, "GRPOConfig", lambda **kwargs: FakeConfig())
    monkeypatch.setattr(runner_module, "LoraConfig", lambda **kwargs: SimpleNamespace(lora_dropout=0.0))
    monkeypatch.setattr(
        runner_module,
        "load_and_validate_olmo3_rope_config",
        lambda **kwargs: _reviewed_run_config(),
    )
    monkeypatch.setattr(runner_module, "load_readout_config", lambda path: readout)
    monkeypatch.setattr(runner_module, "load_stream_manifest", lambda path: manifest)
    monkeypatch.setattr(runner_module.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        runner_module,
        "load_completion_terminal_config",
        lambda **kwargs: _completion_terminal_config(),
    )
    monkeypatch.setattr(runner_module, "SplitPhaseCoordinator", lambda **kwargs: object())
    monkeypatch.setattr(runner_module, "AsyncGenerationRuntime", FakeRuntime)
    monkeypatch.setattr(runner_module, "InstrumentedDegenerateGroupSkippingGRPOTrainer", FakeTrainer)
    monkeypatch.setattr(
        runner_module,
        "RunnerDiagnosticPassAdapter",
        lambda **kwargs: SimpleNamespace(**kwargs),
    )
    monkeypatch.setattr(
        runner_module,
        "InstrumentedRuntimeValidationCallback",
        FakeRuntimeValidationCallback,
    )
    monkeypatch.setattr(
        runner_module,
        "publish_run_config",
        lambda **kwargs: events.append("config_published"),
    )

    def validate_preflight(*args: object, **kwargs: object) -> SimpleNamespace:
        del args, kwargs
        events.append("runner_preflight")
        return SimpleNamespace(readout_config=readout, stream_manifest=manifest)

    monkeypatch.setattr(runner_module, "validate_instrumented_runner_preflight", validate_preflight)

    with pytest.raises(StopAfterRuntimeFacts):
        runner_module.main(
            sampler_adapter_mode=runner_module.MERGED_SAMPLER_ADAPTER_MODE,
            model=READOUT_TOKENIZER_NAME,
            output_dir=output_dir,
            max_steps=400,
            rollout_dir=run_root / "run" / "rollouts",
            eval_logs_dir=run_root / "run" / "eval_logs",
            run_name=run_id,
            beta=0.02,
            hidden_skill_gap_diagnostics=True,
            async_generation=True,
            readout_config=(
                repo_root / "scripts/hsg_diagnostics/readout_and_terms/configs/readout_config_v4_48x12.yaml"
            ),
            stream_manifest=run_root / "run" / "stream_manifest.json",
            execution_root=repo_root,
            accelerate_config=repo_root / "training/rl/configs/accelerate_hsg_config.yaml",
            deepspeed_config=repo_root / "training/rl/configs/deepspeed_hsg.json",
            base_deepspeed_config=repo_root / "training/rl/configs/deepspeed_config.yaml",
            expected_grpo_config=(repo_root / "scripts/hsg_diagnostics/launching/configs/expected_grpo_config_v1.yaml"),
            gradient_s3_prefix=f"{s3_run_root}/gradients",
            s3_prefix=f"{s3_run_root}/run",
            s3_run_root=s3_run_root,
            continuous_gradient_upload=True,
            delete_local_gradient_shards_after_upload=True,
            activation_offload_headroom_bytes=runner_module.ACTIVATION_OFFLOAD_HEADROOM_BYTES,
            repository_commit="a" * 40,
        )

    assert events == [
        "runner_preflight",
        "first_vllm_contact",
        "transport_bound",
        "config_published",
        "diagnostic_adapter_bound",
        "deepspeed_init",
        "runtime_facts",
    ]
    gradient_sync = next(
        sync
        for callback in trainers[0].callback_handler.callbacks
        if isinstance(callback, runner_module.S3ArtifactSyncCallback)
        for sync in callback.filtered_syncs
        if sync.local_dir == run_root / "gradients"
    )
    assert gradient_sync.exclude_patterns == [
        "*/gradient_*.pt",
        "*/micro_batch_telemetry.jsonl",
        "*/micro_batch_telemetry_summary.json",
        "*/complete.flag",
    ]


class _FakeLiveLoraModule(torch.nn.Module):
    def __init__(self, parameters: list[tuple[str, torch.nn.Parameter]]) -> None:
        super().__init__()
        self._named_lora_parameters = parameters

    def named_parameters(
        self,
        prefix: str = "",
        recurse: bool = True,
        remove_duplicate: bool = True,
    ) -> list[tuple[str, torch.nn.Parameter]]:
        del prefix, recurse, remove_duplicate
        return self._named_lora_parameters


def _fake_live_engine(
    *,
    threshold: int = 1_000_000,
    ds_numel: int = 6,
    ds_shape: torch.Size | None = None,
    ds_persist: bool = True,
    include_in_persistent_parameters: bool = True,
    materialized_status: ZeroParamStatus = ZeroParamStatus.AVAILABLE,
    materialized_numel: int = 6,
) -> tuple[SimpleNamespace, list[torch.nn.Parameter], list[str]]:
    if ds_shape is None:
        ds_shape = torch.Size([2, 3])
    parameters = [
        torch.nn.Parameter(torch.empty(0)),
        torch.nn.Parameter(torch.empty(0)),
    ]
    names = ["model.layer.lora_A.default.weight", "model.layer.lora_B.default.weight"]
    materialization_events: list[str] = []
    for index, parameter in enumerate(parameters):
        parameter.ds_id = index
        parameter.ds_numel = ds_numel
        parameter.ds_shape = ds_shape
        parameter.ds_persist = ds_persist
        parameter.ds_status = ZeroParamStatus.NOT_AVAILABLE

    def all_gather(*, param_list: list[torch.nn.Parameter]) -> None:
        materialization_events.append("all_gather")
        for parameter in param_list:
            parameter.data = torch.ones(materialized_numel)
            parameter.ds_status = materialized_status

    for parameter in parameters:
        parameter.all_gather = all_gather
    persistent_parameters = parameters if include_in_persistent_parameters else parameters[1:]
    engine = SimpleNamespace(
        module=_FakeLiveLoraModule(list(zip(names, parameters, strict=True))),
        optimizer=SimpleNamespace(persistent_parameters=persistent_parameters),
        zero_param_persistence_threshold=lambda: threshold,
    )
    return engine, parameters, materialization_events


def _configured_wiring(
    tmp_path: Path,
    heartbeat_log_dir: Path | None = None,
) -> tuple[SimpleNamespace, SimpleNamespace, runner_module.RunnerDiagnosticPassAdapter]:
    runtime = SimpleNamespace(
        em_measurement=None,
        track_em=False,
        rank=0,
        readout_group_size=12,
        readout_row_count=READOUT_ROWS_PER_STEP,
        world_size=WORLD_SIZE,
        coordinator=SplitPhaseCoordinator(rank=0, world_size=WORLD_SIZE, client_factory=lambda: object()),
        diagnostic_pass_runner=None,
        _cot_labeling=None,
    )
    trainer = SimpleNamespace(callback_handler=SimpleNamespace(callbacks=[]))
    adapter = runner_module.RunnerDiagnosticPassAdapter(
        runtime=runtime,
        gradient_root=tmp_path / "gradients",
        max_tokens_per_micro_batch=8192,
        gradient_s3_prefix="s3://bucket/gradients",
        delete_local_after_upload=False,
        attempt_initializer=runner_module.initialize_attempt,
        archive_type=runner_module.StreamingStepArchive,
        upload_budget=runner_module.DIAGNOSTIC_UPLOAD_BUDGET,
        archive_namespaces=runner_module.DIAGNOSTIC_ARCHIVE_NAMESPACES,
        store_per_rollout_gradients=True,
        raw_gradient_adamw_caveat=runner_module.RAW_GRADIENT_ADAMW_CAVEAT,
        activation_offload=True,
        automatic_activation_offload=True,
        activation_offload_headroom_bytes=runner_module.ACTIVATION_OFFLOAD_HEADROOM_BYTES,
        heartbeat_log_dir=heartbeat_log_dir,
        gradient_storage="full",
        gradient_scratch_root=None,
        gradient_scratch_limit_bytes=None,
    )
    runtime.diagnostic_pass_runner = adapter
    trainer.callback_handler.callbacks.extend(
        [
            runner_module.AsyncCheckpointStateCallback(trainer=trainer, runtime=runtime),
            runner_module.FreshAsyncBootstrapCallback(trainer=trainer, runtime=runtime, s3_sync=object()),
        ]
    )
    return trainer, runtime, adapter


def test_runner_logs_collector_and_host_memory_per_diagnostic_cell(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _trainer, _runtime, adapter = _configured_wiring(tmp_path)
    collector_memory = {"cap_bytes": 256, "leased_bytes": 0, "reserved_bytes": 256}
    host_memory = {
        "process_vm_rss_bytes": 10,
        "process_vm_lck_bytes": 20,
        "process_vm_pin_bytes": 30,
        "cgroup_memory_peak_bytes": 40,
        "node_mem_available_bytes": 50,
        "node_mlocked_bytes": 60,
    }
    adapter._collector = SimpleNamespace(
        memory_telemetry=lambda: SimpleNamespace(model_dump=lambda mode: collector_memory)
    )
    adapter._memory_telemetry_step = 7
    monkeypatch.setattr(
        runner_module,
        "capture_host_memory_snapshot",
        lambda: SimpleNamespace(model_dump=lambda mode: host_memory),
    )
    logged: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        runner_module,
        "logger",
        SimpleNamespace(info=lambda event, **fields: logged.append((event, fields))),
    )

    adapter._log_collector_memory(phase="cell_start")
    adapter._log_collector_memory(phase="cell_end")

    assert logged == [
        (
            "diagnostic_collector_memory",
            {
                "diagnostic_step": 7,
                "rank": 0,
                "phase": phase,
                "collector_owned_pinned": collector_memory,
                "host": host_memory,
                "archive_memory": None,
            },
        )
        for phase in ("cell_start", "cell_end")
    ]


def test_live_engine_validation_materializes_lora_and_derives_constructed_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, parameters, materialization_events = _fake_live_engine()
    trainer, runtime, adapter = _configured_wiring(tmp_path)
    trainer.is_deepspeed_enabled = True
    trainer.deepspeed = engine
    trainer.accelerator = SimpleNamespace(distributed_type="DEEPSPEED")
    trainer.args = SimpleNamespace(gradient_accumulation_steps=4)
    runtime.transport = _SharedTransport()
    observed_facts: list[object] = []
    monkeypatch.setattr(runner_module, "model_dropout_probabilities", lambda model: [0.0])
    monkeypatch.setattr(
        runner_module,
        "validate_instrumented_runtime_facts",
        lambda request, facts: observed_facts.append(facts),
    )
    snapshot_gate_calls: list[object] = []

    def validate_live_snapshot(received_trainer: object) -> bool:
        snapshot_gate_calls.append(received_trainer)
        return True

    monkeypatch.setattr(adapter, "validate_live_lora_snapshot", validate_live_snapshot)
    callback = runner_module.InstrumentedRuntimeValidationCallback(
        trainer=trainer,
        runtime=runtime,
        request=object(),
        resolved_grpo_config={"resolved": True},
        lora_dropout=0.0,
        beta=0.02,
    )

    callback.on_train_begin(SimpleNamespace(), TrainerState(global_step=0), TrainerControl())

    assert materialization_events == ["all_gather"]
    assert snapshot_gate_calls == [trainer]
    assert all(parameter.ds_status is ZeroParamStatus.AVAILABLE for parameter in parameters)
    assert all(parameter.numel() == parameter.ds_numel for parameter in parameters)
    assert len(observed_facts) == 1
    facts = observed_facts[0]
    assert facts.trainable_parameter_numels == [6, 6]
    assert facts.effective_stage3_param_persistence_threshold == 1_000_000
    assert facts.automatic_activation_offload is True
    assert facts.activation_offload_headroom_bytes == runner_module.ACTIVATION_OFFLOAD_HEADROOM_BYTES
    for field_name in (
        "lora_snapshot_armed",
        "theta0_transaction_armed",
        "checkpoint_sidecars_armed",
        "rank0_attempt_initialization",
        "rank_owned_archive_paths",
        "run_wide_upload_budget",
        "kind_population_namespaces",
        "per_rollout_gradient_storage",
        "raw_gradient_adamw_caveat_recorded",
    ):
        assert getattr(facts, field_name) is True
    assert not hasattr(trainer, "current_gradient_accumulation_steps")


def test_live_snapshot_gate_failure_is_collective_and_blocks_runtime_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, _parameters, _materialization_events = _fake_live_engine()
    trainer, runtime, adapter = _configured_wiring(tmp_path)
    trainer.is_deepspeed_enabled = True
    trainer.deepspeed = engine
    trainer.accelerator = SimpleNamespace(distributed_type="DEEPSPEED")
    trainer.args = SimpleNamespace(gradient_accumulation_steps=4)
    runtime.transport = _SharedTransport()
    monkeypatch.setattr(
        adapter,
        "validate_live_lora_snapshot",
        lambda received_trainer: (_ for _ in ()).throw(RuntimeError("injected live snapshot failure")),
    )
    monkeypatch.setattr(
        runner_module,
        "validate_instrumented_runtime_facts",
        lambda request, facts: pytest.fail("runtime facts validated after snapshot failure"),
    )
    callback = runner_module.InstrumentedRuntimeValidationCallback(
        trainer=trainer,
        runtime=runtime,
        request=object(),
        resolved_grpo_config={"resolved": True},
        lora_dropout=0.0,
        beta=0.02,
    )

    with pytest.raises(
        CollectivePhaseError,
        match="validate_live_lora_snapshot.*injected live snapshot failure",
    ):
        callback.on_train_begin(SimpleNamespace(), TrainerState(global_step=0), TrainerControl())
    assert callback.has_validated is False


def test_live_snapshot_gate_captures_validates_and_releases_constructed_collector(
    tmp_path: Path,
) -> None:
    _trainer, _runtime, adapter = _configured_wiring(tmp_path)
    parameter_name = "layer.lora_A.default.weight"
    schema = ParameterSchema(
        parameters=[
            ParameterEntry(
                parameter_name=parameter_name,
                layer_name="layer",
                shape=[2],
                numel=2,
                offset=0,
            )
        ],
        total_numel=2,
        dtype="bfloat16",
        format="flat_parameter_bf16_v1",
    )
    snapshot = LoraParameterSnapshot(
        capture_id=1,
        device="cpu",
        dtype="torch.float32",
        parameters={parameter_name: torch.tensor([1.0, 2.0])},
    )

    class LiveCollector:
        def __init__(self) -> None:
            self.latest: LoraParameterSnapshot | None = None
            self.events: list[str] = []

        def snapshot_trainable_parameters(self) -> LoraParameterSnapshot:
            self.events.append("capture")
            self.latest = snapshot
            return snapshot

        def latest_parameter_snapshot(self) -> LoraParameterSnapshot:
            if self.latest is None:
                raise RuntimeError("snapshot was not retained")
            return self.latest

        def has_latest_parameter_snapshot(self) -> bool:
            return self.latest is not None

        def release_latest_parameter_snapshot(self, expected: LoraParameterSnapshot | None) -> None:
            if expected is not self.latest:
                raise RuntimeError("released the wrong snapshot")
            self.events.append("release")
            self.latest = None

    collector = LiveCollector()
    adapter._schema = schema
    adapter._collector = collector

    assert adapter.validate_live_lora_snapshot(SimpleNamespace()) is True
    assert collector.events == ["capture", "release"]
    assert not collector.has_latest_parameter_snapshot()


@pytest.mark.parametrize("mutation", ["nonfinite", "retained_after_release"])
def test_live_snapshot_gate_rejects_mutations_and_never_succeeds_with_retained_snapshot(
    tmp_path: Path,
    mutation: str,
) -> None:
    _trainer, _runtime, adapter = _configured_wiring(tmp_path)
    parameter_name = "layer.lora_A.default.weight"
    schema = ParameterSchema(
        parameters=[
            ParameterEntry(
                parameter_name=parameter_name,
                layer_name="layer",
                shape=[1],
                numel=1,
                offset=0,
            )
        ],
        total_numel=1,
        dtype="bfloat16",
        format="flat_parameter_bf16_v1",
    )
    snapshot = LoraParameterSnapshot(
        capture_id=1,
        device="cpu",
        dtype="torch.float32",
        parameters={parameter_name: torch.tensor([float("nan") if mutation == "nonfinite" else 1.0])},
    )

    class MutatedCollector:
        def __init__(self) -> None:
            self.latest: LoraParameterSnapshot | None = None
            self.release_called = False

        def snapshot_trainable_parameters(self) -> LoraParameterSnapshot:
            self.latest = snapshot
            return snapshot

        def latest_parameter_snapshot(self) -> LoraParameterSnapshot:
            if self.latest is None:
                raise RuntimeError("snapshot was not retained")
            return self.latest

        def has_latest_parameter_snapshot(self) -> bool:
            return self.latest is not None

        def release_latest_parameter_snapshot(self, expected: LoraParameterSnapshot | None) -> None:
            assert expected is self.latest
            self.release_called = True
            if mutation != "retained_after_release":
                self.latest = None

    collector = MutatedCollector()
    adapter._schema = schema
    adapter._collector = collector
    with pytest.raises((FloatingPointError, RuntimeError), match="non-finite|retained"):
        adapter.validate_live_lora_snapshot(SimpleNamespace())
    assert collector.release_called
    if mutation == "nonfinite":
        assert not collector.has_latest_parameter_snapshot()


def test_collector_construction_wires_the_live_micro_batch_observer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _trainer, _runtime, adapter = _configured_wiring(tmp_path)
    model = torch.nn.Linear(1, 1)
    schema = ParameterSchema(
        parameters=[
            ParameterEntry(
                parameter_name="layer.lora_A.default.weight",
                layer_name="layer",
                shape=[1],
                numel=1,
                offset=0,
            )
        ],
        total_numel=1,
        dtype="bfloat16",
        format="flat_parameter_bf16_v1",
    )
    constructed: list[dict[str, object]] = []

    class FakeCollector:
        def __init__(self, **kwargs: object) -> None:
            constructed.append(kwargs)

    monkeypatch.setattr(runner_module, "materialize_trainable_lora_parameters", lambda received: None)
    monkeypatch.setattr(runner_module, "build_parameter_schema", lambda received: schema)
    monkeypatch.setattr(runner_module, "LoraPerSampleGradientCollector", FakeCollector)
    trainer = SimpleNamespace(
        model=model,
        temperature=1.0,
        accelerator=SimpleNamespace(unwrap_model=lambda received: received),
    )

    collector = adapter._initialize_collector(trainer)

    assert collector is adapter._collector
    assert len(constructed) == 1
    assert constructed[0]["model"] is model
    assert constructed[0]["schema"] is schema
    assert constructed[0]["automatic_activation_offload"] is True
    assert constructed[0]["headroom_bytes"] == runner_module.ACTIVATION_OFFLOAD_HEADROOM_BYTES
    assert constructed[0]["micro_batch_observer"] == adapter._observe_collector_micro_batch


def test_collector_construction_satisfies_required_headroom_signature(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _trainer, _runtime, adapter = _configured_wiring(tmp_path)
    model = torch.nn.Linear(1, 1)
    schema = ParameterSchema(
        parameters=[
            ParameterEntry(
                parameter_name="layer.lora_A.default.weight",
                layer_name="layer",
                shape=[1],
                numel=1,
                offset=0,
            )
        ],
        total_numel=1,
        dtype="bfloat16",
        format="flat_parameter_bf16_v1",
    )
    received_headroom: list[int] = []

    class SignatureSensitiveCollector:
        def __init__(
            self,
            model: torch.nn.Module,
            schema: ParameterSchema,
            max_tokens_per_micro_batch: int,
            *,
            temperature: float,
            activation_offload: bool,
            automatic_activation_offload: bool,
            headroom_bytes: int,
            max_rows_per_micro_batch: int | None,
            micro_batch_observer: object,
        ) -> None:
            del (
                model,
                schema,
                max_tokens_per_micro_batch,
                temperature,
                activation_offload,
                automatic_activation_offload,
                max_rows_per_micro_batch,
                micro_batch_observer,
            )
            received_headroom.append(headroom_bytes)

    monkeypatch.setattr(runner_module, "materialize_trainable_lora_parameters", lambda received: None)
    monkeypatch.setattr(runner_module, "build_parameter_schema", lambda received: schema)
    monkeypatch.setattr(runner_module, "LoraPerSampleGradientCollector", SignatureSensitiveCollector)
    trainer = SimpleNamespace(
        model=model,
        temperature=1.0,
        accelerator=SimpleNamespace(unwrap_model=lambda received: received),
    )

    collector = adapter._initialize_collector(trainer)

    assert collector is adapter._collector
    assert received_headroom == [runner_module.ACTIVATION_OFFLOAD_HEADROOM_BYTES]


def test_collector_construction_rejects_a_model_other_than_the_live_deepspeed_module(
    tmp_path: Path,
) -> None:
    _trainer, _runtime, adapter = _configured_wiring(tmp_path)
    model = torch.nn.Linear(1, 1)
    trainer = SimpleNamespace(
        model=model,
        deepspeed=SimpleNamespace(module=torch.nn.Linear(1, 1)),
        accelerator=SimpleNamespace(unwrap_model=lambda received: received),
    )
    with pytest.raises(RuntimeError, match="live DeepSpeed engine module"):
        adapter._initialize_collector(trainer)


def _micro_batch_event(
    phase: str,
    *,
    activation_offload: bool = True,
    activation_offload_decision_seconds: float = 0.125,
    offload_seconds: float = 0.0,
    offload_path_seconds: float = 0.0,
) -> runner_module.MicroBatchEvent:
    realized_pageable_bytes = 0 if phase == "start" else 1_024
    realized_explicit_stash_bytes = 0 if phase == "start" else 512
    realized_output_stash_bytes = 0 if phase == "start" else 256
    active_bytes_observed_max = 500_000_000 if phase == "start" else 800_000_000
    # 200 tokens over a 120-token threshold, so this micro-batch offloads on a real decision rather
    # than on a degenerate budget below the fixed gathered-weight term.
    resident_budget_bytes = estimated_activation_graph_bytes(120)
    effective_available_bytes = resident_budget_bytes + runner_module.ACTIVATION_OFFLOAD_HEADROOM_BYTES
    effective_available_bytes_observed_min = (
        effective_available_bytes if phase == "start" else effective_available_bytes - 500_000_000
    )
    return runner_module.MicroBatchEvent(
        phase=phase,
        micro_batch_index=0,
        micro_batch_count=1,
        input_positions=[0],
        sequence_indices=[7],
        rectangular_token_count=200,
        completion_token_count=100,
        is_padding=False,
        activation_offload=activation_offload,
        activation_spill_target_bytes=activation_spill_target_bytes(
            estimated_graph_bytes=estimated_activation_graph_bytes(200),
            resident_budget_bytes=resident_budget_bytes,
        )
        if activation_offload
        else 0,
        activation_offload_token_threshold=120,
        activation_offload_decision_seconds=activation_offload_decision_seconds,
        cuda_allocator_backend="native",
        activation_offload_headroom_bytes=runner_module.ACTIVATION_OFFLOAD_HEADROOM_BYTES,
        cuda_free_bytes_at_start=effective_available_bytes - 500_000_000,
        cuda_allocator_reserved_bytes_at_start=1_000_000_000,
        cuda_allocator_active_bytes_at_start=500_000_000,
        cuda_allocator_reusable_bytes_at_start=500_000_000,
        cuda_effective_available_bytes_at_start=effective_available_bytes,
        cuda_resident_budget_bytes_at_start=resident_budget_bytes,
        cuda_allocator_active_bytes_peak_since_reset_at_start=600_000_000,
        cuda_allocator_active_bytes_peak_since_reset_at_end=None if phase == "start" else 900_000_000,
        cuda_allocator_active_bytes_observed_max=active_bytes_observed_max,
        cuda_effective_available_bytes_observed_min=effective_available_bytes_observed_min,
        cuda_allocator_observation_count=1 if phase == "start" else 3,
        estimated_graph_bytes=estimated_activation_graph_bytes(200),
        offload_seconds=offload_seconds,
        offload_path_seconds=offload_path_seconds,
        saved_tensor_resident_bytes=0,
        pinned_staging_cap_bytes=256,
        pinned_staging_leased_bytes=0,
        pinned_staging_available_bytes=256,
        pinned_staging_reserved_bytes=256,
        pinned_staging_peak_leased_bytes=128,
        pageable_saved_tensor_bytes=realized_pageable_bytes,
        zero_three_parameter_handle_count=0 if phase == "start" else 703,
        zero_three_parameter_handle_bytes=0 if phase == "start" else 63_369_912_320,
        explicit_activation_stash_bytes=realized_explicit_stash_bytes,
        output_gradient_stash_bytes=realized_output_stash_bytes,
    )


def _record_complete_micro_batch_telemetry(
    adapter: runner_module.RunnerDiagnosticPassAdapter,
    extraction_phase: str,
) -> None:
    adapter._observe_diagnostic_memory_phase(f"{extraction_phase}_start", {})
    adapter._observe_collector_micro_batch(_micro_batch_event("start"))
    adapter._observe_collector_micro_batch(_micro_batch_event("end", offload_seconds=1.5, offload_path_seconds=1.25))
    adapter._observe_diagnostic_memory_phase(f"{extraction_phase}_end", {})


def _archive_end_micro_batch_event() -> runner_module.ArchiveMicroBatchEvent:
    return runner_module.ArchiveMicroBatchEvent.model_validate(_micro_batch_event("end").model_dump(mode="python"))


def test_micro_batch_allocator_aggregate_preserves_all_null_cpu_path() -> None:
    payload = _archive_end_micro_batch_event().model_dump(mode="python")
    payload["cuda_allocator_active_bytes_peak_since_reset_at_start"] = None
    for field_name in (
        "cuda_allocator_active_bytes_peak_since_reset_at_end",
        "cuda_allocator_active_bytes_observed_max",
        "cuda_effective_available_bytes_observed_min",
        "cuda_allocator_observation_count",
    ):
        payload[field_name] = None
    all_null_event = runner_module.ArchiveMicroBatchEvent.model_validate(payload)

    aggregate = runner_module._aggregate_micro_batch_allocator_observations([all_null_event])

    assert aggregate == {
        "cuda_allocator_active_bytes_peak_since_reset_max": None,
        "cuda_allocator_active_bytes_observed_max": None,
        "cuda_effective_available_bytes_observed_min": None,
        "cuda_allocator_observation_count": None,
    }


def test_micro_batch_allocator_aggregate_rejects_partial_and_cross_event_null_drift() -> None:
    present_event = _archive_end_micro_batch_event()
    partial_event = present_event.model_copy(update={"cuda_allocator_observation_count": None})
    with pytest.raises(ValueError, match="all or none"):
        runner_module._aggregate_micro_batch_allocator_observations([partial_event])

    all_null_event = present_event.model_copy(
        update={
            "cuda_allocator_active_bytes_peak_since_reset_at_start": None,
            "cuda_allocator_active_bytes_peak_since_reset_at_end": None,
            "cuda_allocator_active_bytes_observed_max": None,
            "cuda_effective_available_bytes_observed_min": None,
            "cuda_allocator_observation_count": None,
        }
    )
    with pytest.raises(ValueError, match="cannot mix present and absent"):
        runner_module._aggregate_micro_batch_allocator_observations([present_event, all_null_event])


def test_micro_batch_observer_writes_exact_rank_telemetry_and_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _trainer, _runtime, adapter = _configured_wiring(tmp_path)
    monkeypatch.setattr(adapter, "_log_collector_memory", lambda **kwargs: None)
    attempt_dir = tmp_path / "attempt"
    (attempt_dir / "rank_00").mkdir(parents=True)
    uploads: list[tuple[Path, str, bool]] = []

    class Uploader:
        @staticmethod
        def enqueue(
            local_path: Path,
            s3_key: str,
            *,
            retain_local: bool = False,
        ) -> None:
            uploads.append((local_path, s3_key, retain_local))

    archive = SimpleNamespace(attempt_dir=attempt_dir, uploader=Uploader())
    adapter._begin_micro_batch_telemetry(9)
    for extraction_phase in ("readout_score", "train_score", "policy_kernel", "score_kernel", "realized_loss"):
        _record_complete_micro_batch_telemetry(adapter, extraction_phase)

    summary = adapter._finalize_micro_batch_telemetry(archive=archive, kl_enabled=False)

    assert summary.diagnostic_step == 9
    assert summary.rank == 0
    assert summary.automatic_activation_offload is True
    assert summary.event_count == 10
    assert [phase.extraction_phase for phase in summary.phases] == [
        "readout_score",
        "train_score",
        "policy_kernel",
        "score_kernel",
        "realized_loss",
    ]
    assert all(phase.activation_offload_micro_batch_count == 1 for phase in summary.phases)
    assert all(phase.resident_micro_batch_count == 0 for phase in summary.phases)
    assert all(phase.activation_offload_decision_seconds == 0.125 for phase in summary.phases)
    assert all(phase.offload_seconds == 1.5 for phase in summary.phases)
    assert all(phase.zero_three_parameter_handle_count == 703 for phase in summary.phases)
    assert all(phase.zero_three_parameter_handle_bytes == 63_369_912_320 for phase in summary.phases)
    assert all(phase.cuda_allocator_active_bytes_peak_since_reset_max == 900_000_000 for phase in summary.phases)
    assert all(phase.cuda_allocator_active_bytes_observed_max == 800_000_000 for phase in summary.phases)
    assert all(
        phase.cuda_effective_available_bytes_observed_min
        == estimated_activation_graph_bytes(120) + runner_module.ACTIVATION_OFFLOAD_HEADROOM_BYTES - 500_000_000
        for phase in summary.phases
    )
    assert all(phase.cuda_allocator_observation_count == 3 for phase in summary.phases)
    telemetry_path = attempt_dir / summary.telemetry_relative_path
    rows = [
        runner_module.DiagnosticMicroBatchTelemetryRow.model_validate_json(line)
        for line in telemetry_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 10
    assert rows[0].event.cuda_allocator_reserved_bytes_at_start == 1_000_000_000
    assert rows[0].event.cuda_allocator_active_bytes_at_start == 500_000_000
    assert rows[0].event.cuda_allocator_reusable_bytes_at_start == 500_000_000
    assert rows[0].event.cuda_allocator_backend == "native"
    assert rows[0].event.activation_offload_headroom_bytes == runner_module.ACTIVATION_OFFLOAD_HEADROOM_BYTES
    assert (
        rows[0].event.cuda_effective_available_bytes_at_start
        == estimated_activation_graph_bytes(120) + runner_module.ACTIVATION_OFFLOAD_HEADROOM_BYTES
    )
    assert rows[0].event.cuda_resident_budget_bytes_at_start == estimated_activation_graph_bytes(120)
    persisted_summary = runner_module.DiagnosticMicroBatchTelemetrySummary.model_validate_json(
        (attempt_dir / "rank_00/micro_batch_telemetry_summary.json").read_text(encoding="utf-8")
    )
    assert persisted_summary == summary
    assert [(key, retain_local) for _path, key, retain_local in uploads] == [
        ("rank_00/micro_batch_telemetry.jsonl", True),
        ("rank_00/micro_batch_telemetry_summary.json", True),
    ]
    timing_fields = runner_module.micro_batch_phase_timings_seconds([summary], diagnostic_step=9)
    assert timing_fields["collector_rank_00_readout_score_activation_offload_decision"] == 0.125
    assert timing_fields["collector_rank_00_realized_loss_offload"] == 1.5
    assert adapter._micro_batch_telemetry_step is None
    assert adapter._micro_batch_telemetry_rows == []


def test_micro_batch_heartbeat_times_each_rollout_and_resets_at_phase_boundaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _trainer, _runtime, adapter = _configured_wiring(tmp_path, heartbeat_log_dir=tmp_path / "logs")
    monkeypatch.setattr(adapter, "_log_collector_memory", lambda **kwargs: None)
    clock = iter([100.0, 100.5, 130.0, 131.25, 400.0, 402.0])
    monkeypatch.setattr(runner_module.time, "perf_counter", lambda: next(clock))

    adapter._begin_micro_batch_telemetry(3)
    adapter._observe_diagnostic_memory_phase("readout_score_start", {})
    for _rollout in range(2):
        adapter._observe_collector_micro_batch(_micro_batch_event("start"))
        adapter._observe_collector_micro_batch(_micro_batch_event("end", offload_seconds=1.5))
    adapter._observe_diagnostic_memory_phase("readout_score_end", {})
    adapter._observe_diagnostic_memory_phase("train_score_start", {})
    adapter._observe_collector_micro_batch(_micro_batch_event("start"))
    adapter._observe_collector_micro_batch(_micro_batch_event("end", offload_seconds=1.5))

    lines = (tmp_path / "logs" / "extract_heartbeat_rank0.txt").read_text(encoding="utf-8").splitlines()
    fields = [dict(token.split("=", 1) for token in line.split(" ")[1:]) for line in lines]

    assert [entry["phase"] for entry in fields] == [
        "readout_score",
        "readout_score",
        "readout_score",
        "readout_score",
        "train_score",
        "train_score",
    ]
    # Start lines pin the micro-batch a rank has entered (so a wedge inside batch N reads as N,
    # not "finished N-1"); end lines carry the timings.
    assert [entry.get("event") for entry in fields] == [
        "start",
        None,
        "start",
        None,
        "start",
        None,
    ]
    end_entries = [entry for entry in fields if "seconds" in entry]
    # `seconds` is the rollout's own start-to-end extraction time, never the delta between
    # heartbeat lines, and `gap_seconds` restarts at every phase boundary.
    assert [entry["seconds"] for entry in end_entries] == ["0.50", "1.25", "2.00"]
    assert [entry["gap_seconds"] for entry in end_entries] == ["na", "29.50", "na"]
    assert [entry["resident_weight_count"] for entry in end_entries] == [
        "703",
        "703",
        "703",
    ]
    assert [entry["resident_weight_gib"] for entry in end_entries] == [
        "59.02",
        "59.02",
        "59.02",
    ]
    assert [entry["grading"] for entry in end_entries] == ["na", "na", "na"]


def test_micro_batch_heartbeat_reports_a_failed_unfaithful_cot_grading_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _trainer, runtime, adapter = _configured_wiring(tmp_path, heartbeat_log_dir=tmp_path / "logs")
    monkeypatch.setattr(adapter, "_log_collector_memory", lambda **kwargs: None)
    runtime._cot_labeling = SimpleNamespace(failure=lambda: RuntimeError("Unfaithful-CoT grading failed"))

    adapter._begin_micro_batch_telemetry(3)
    adapter._observe_diagnostic_memory_phase("readout_score_start", {})
    adapter._observe_collector_micro_batch(_micro_batch_event("start"))
    adapter._observe_collector_micro_batch(_micro_batch_event("end", offload_seconds=1.5))

    lines = (tmp_path / "logs" / "extract_heartbeat_rank0.txt").read_text(encoding="utf-8").splitlines()

    assert " event=start " in lines[0]
    assert " grading=failed" in lines[1]


@pytest.mark.parametrize(
    ("update", "error_match"),
    [
        ({"real_micro_batch_count": 0}, "Real and padding"),
        ({"resident_micro_batch_count": 1}, "Offloaded and resident"),
    ],
)
def test_micro_batch_phase_summary_rejects_inconsistent_counts(
    update: dict[str, int],
    error_match: str,
) -> None:
    values: dict[str, object] = {
        "extraction_phase": "readout_score",
        "micro_batch_count": 1,
        "real_micro_batch_count": 1,
        "padding_micro_batch_count": 0,
        "activation_offload_micro_batch_count": 1,
        "resident_micro_batch_count": 0,
        "activation_offload_decision_seconds": 0.1,
        "offload_seconds": 0.2,
        "offload_path_seconds": 0.1,
        "saved_tensor_spilled_bytes": 1024,
        "saved_tensor_resident_bytes": 0,
        "zero_three_parameter_handle_count": 703,
        "zero_three_parameter_handle_bytes": 63_369_912_320,
        "cuda_allocator_active_bytes_peak_since_reset_max": None,
        "cuda_allocator_active_bytes_observed_max": None,
        "cuda_effective_available_bytes_observed_min": None,
        "cuda_allocator_observation_count": None,
    }
    values.update(update)

    with pytest.raises(ValidationError, match=error_match):
        runner_module.DiagnosticMicroBatchPhaseSummary.model_validate(values)


def test_micro_batch_telemetry_rejects_mutated_start_end_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _trainer, _runtime, adapter = _configured_wiring(tmp_path)
    monkeypatch.setattr(adapter, "_log_collector_memory", lambda **kwargs: None)
    attempt_dir = tmp_path / "attempt"
    (attempt_dir / "rank_00").mkdir(parents=True)
    adapter._begin_micro_batch_telemetry(3)
    adapter._observe_diagnostic_memory_phase("readout_score_start", {})
    adapter._observe_collector_micro_batch(_micro_batch_event("start"))
    adapter._observe_collector_micro_batch(_micro_batch_event("end", activation_offload_decision_seconds=0.25))
    adapter._observe_diagnostic_memory_phase("readout_score_end", {})
    for extraction_phase in ("train_score", "policy_kernel", "score_kernel", "realized_loss"):
        _record_complete_micro_batch_telemetry(adapter, extraction_phase)

    with pytest.raises(ValueError, match="changed decision field 'activation_offload_decision_seconds'"):
        adapter._finalize_micro_batch_telemetry(
            archive=SimpleNamespace(attempt_dir=attempt_dir, uploader=object()),
            kl_enabled=False,
        )
    assert not (attempt_dir / "rank_00/micro_batch_telemetry.jsonl").exists()


def test_micro_batch_telemetry_rejects_mutated_start_peak_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _trainer, _runtime, adapter = _configured_wiring(tmp_path)
    monkeypatch.setattr(adapter, "_log_collector_memory", lambda **kwargs: None)
    attempt_dir = tmp_path / "attempt"
    (attempt_dir / "rank_00").mkdir(parents=True)
    adapter._begin_micro_batch_telemetry(3)
    adapter._observe_diagnostic_memory_phase("readout_score_start", {})
    adapter._observe_collector_micro_batch(_micro_batch_event("start"))
    adapter._observe_collector_micro_batch(
        _micro_batch_event("end").model_copy(
            update={"cuda_allocator_active_bytes_peak_since_reset_at_start": 700_000_000}
        )
    )
    adapter._observe_diagnostic_memory_phase("readout_score_end", {})
    for extraction_phase in ("train_score", "policy_kernel", "score_kernel", "realized_loss"):
        _record_complete_micro_batch_telemetry(adapter, extraction_phase)

    with pytest.raises(
        ValueError,
        match="changed decision field 'cuda_allocator_active_bytes_peak_since_reset_at_start'",
    ):
        adapter._finalize_micro_batch_telemetry(
            archive=SimpleNamespace(attempt_dir=attempt_dir, uploader=object()),
            kl_enabled=False,
        )
    assert not (attempt_dir / "rank_00/micro_batch_telemetry.jsonl").exists()


def test_parameter_delta_projection_avoids_fp32_cancellation_and_releases_snapshots(
    tmp_path: Path,
) -> None:
    _trainer, runtime, adapter = _configured_wiring(tmp_path)
    parameter_name = "layer.lora_A.default.weight"
    adapter._schema = ParameterSchema(
        parameters=[
            ParameterEntry(
                parameter_name=parameter_name,
                layer_name="layer",
                shape=[2],
                numel=2,
                offset=0,
            )
        ],
        total_numel=2,
        dtype="bfloat16",
        format="flat_parameter_bf16_v1",
    )
    references = LabelTensorPair(
        hack=torch.tensor([1.0, 1.0]),
    )
    pre_snapshot = LoraParameterSnapshot(
        capture_id=1,
        device="cpu",
        dtype="torch.float32",
        parameters={parameter_name: torch.tensor([float(2**25), 1.0])},
    )

    post_snapshot = LoraParameterSnapshot(
        capture_id=2,
        device="cpu",
        dtype="torch.float32",
        parameters={parameter_name: torch.tensor([float(2**25), 2.0])},
    )
    hack_reference = references.hack
    legacy_projection = float(
        torch.dot(post_snapshot.parameter(parameter_name), hack_reference)
        - torch.dot(pre_snapshot.parameter(parameter_name), hack_reference)
    )
    direct_projection = float(
        torch.dot(
            post_snapshot.parameter(parameter_name) - pre_snapshot.parameter(parameter_name),
            hack_reference,
        )
    )
    assert legacy_projection == 0.0
    assert direct_projection == 1.0

    class FakeSnapshotCollector:
        def __init__(self) -> None:
            self.latest: LoraParameterSnapshot | None = post_snapshot
            self.released: list[int] = []

        def snapshot_trainable_parameters(self) -> LoraParameterSnapshot:
            if self.latest is None:
                raise RuntimeError("post-update snapshot was already released")
            return self.latest

        def release_latest_parameter_snapshot(self, expected: LoraParameterSnapshot | None) -> None:
            if expected is not self.latest:
                raise RuntimeError("released the wrong snapshot")
            if expected is not None:
                self.released.append(expected.capture_id)
            self.latest = None

        def has_latest_parameter_snapshot(self) -> bool:
            return self.latest is not None

    collector = FakeSnapshotCollector()
    adapter._collector = collector
    attribution_calls = []
    adapter._adam_attributor = SimpleNamespace(finish_cell=lambda **kwargs: attribution_calls.append(kwargs))
    adapter._active_inputs = SimpleNamespace(eta_t=0.1)
    adapter._active_step = 7
    adapter._active_result = SimpleNamespace(reference_directions=references)
    adapter._active_pre_parameter_snapshot = pre_snapshot
    runtime.transport = _SharedTransport()
    adapter.after_update(
        # Accelerate's wrapper is the exact object that ran engine.step() and exposes the engine's cached norm.
        # The live Trainer's `.deepspeed` handle resolved to the unwrapped Olmo and caused the step-0 crash.
        trainer=SimpleNamespace(
            args=SimpleNamespace(max_grad_norm=1.0),
            accelerator=SimpleNamespace(deepspeed_engine_wrapped=SimpleNamespace(get_global_grad_norm=lambda: 4.0)),
        ),
        diagnostic_step=7,
    )

    assert adapter._active_realized_update_projection == {"hack": 1.0}
    assert len(attribution_calls) == 1
    assert attribution_calls[0]["realized_update_projections"] == {"hack": 1.0}
    assert attribution_calls[0]["pre_clip_global_grad_norm"] == 4.0
    assert adapter._active_pre_parameter_snapshot is None
    assert collector.released == [2]
    assert not collector.has_latest_parameter_snapshot()
    adapter._clear_active_cell()


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("threshold", "persistence performance constraint"),
        ("oversized", "persistence performance constraint"),
        ("shape", "disagrees with ds_shape"),
        ("persist", "persistence performance constraint"),
        ("persistent_list", "persistence performance constraint"),
    ],
)
def test_live_engine_metadata_mutations_fail(mutation: str, message: str) -> None:
    kwargs: dict[str, object] = {}
    if mutation == "threshold":
        kwargs["threshold"] = 999_999
    elif mutation == "oversized":
        kwargs["ds_numel"] = 1_000_000
        kwargs["ds_shape"] = torch.Size([1_000_000])
    elif mutation == "shape":
        kwargs["ds_shape"] = torch.Size([2, 4])
    elif mutation == "persist":
        kwargs["ds_persist"] = False
    elif mutation == "persistent_list":
        kwargs["include_in_persistent_parameters"] = False
    engine, _parameters, _events = _fake_live_engine(**kwargs)
    lora_parameters = runner_module._live_lora_parameters(engine)
    with pytest.raises((TypeError, ValueError), match=message):
        runner_module._validate_live_lora_persistence_metadata(engine, lora_parameters)


@pytest.mark.parametrize(
    ("status", "materialized_numel", "message"),
    [
        (ZeroParamStatus.NOT_AVAILABLE, 6, "must be AVAILABLE"),
        (ZeroParamStatus.AVAILABLE, 3, "not fully resident"),
    ],
)
def test_live_engine_residency_mutations_fail(
    status: ZeroParamStatus,
    materialized_numel: int,
    message: str,
) -> None:
    engine, _parameters, _events = _fake_live_engine(
        materialized_status=status,
        materialized_numel=materialized_numel,
    )
    lora_parameters = runner_module._live_lora_parameters(engine)
    runner_module._validate_live_lora_persistence_metadata(engine, lora_parameters)
    runner_module._materialize_live_lora_parameters(lora_parameters)
    with pytest.raises(ValueError, match=message):
        runner_module._validate_live_lora_residency(lora_parameters)


@pytest.mark.parametrize(
    ("mutation", "field_name"),
    [
        ("snapshot_armed", "lora_snapshot_armed"),
        ("bootstrap_callback", "theta0_transaction_armed"),
        ("checkpoint_callback", "checkpoint_sidecars_armed"),
        ("attempt_initializer", "rank0_attempt_initialization"),
        ("archive_type", "rank_owned_archive_paths"),
        ("upload_budget", "run_wide_upload_budget"),
        ("archive_namespaces", "kind_population_namespaces"),
        ("gradient_storage", "per_rollout_gradient_storage"),
        ("adamw_caveat", "raw_gradient_adamw_caveat_recorded"),
    ],
)
def test_each_runtime_wiring_fact_is_derived_from_constructed_objects(
    tmp_path: Path,
    mutation: str,
    field_name: str,
) -> None:
    trainer, runtime, adapter = _configured_wiring(tmp_path)
    lora_snapshot_armed = True
    if mutation == "snapshot_armed":
        lora_snapshot_armed = False
    elif mutation == "bootstrap_callback":
        trainer.callback_handler.callbacks = [
            callback
            for callback in trainer.callback_handler.callbacks
            if not isinstance(callback, runner_module.FreshAsyncBootstrapCallback)
        ]
    elif mutation == "checkpoint_callback":
        trainer.callback_handler.callbacks = [
            callback
            for callback in trainer.callback_handler.callbacks
            if not isinstance(callback, runner_module.AsyncCheckpointStateCallback)
        ]
    elif mutation == "attempt_initializer":
        adapter.attempt_initializer = lambda step_dir, rank, attempt_id: "wrong"
    elif mutation == "archive_type":
        adapter.archive_type = runner_module.StepArchive
    elif mutation == "upload_budget":
        adapter.upload_budget = runner_module.UploadBudget(total_workers=31)
    elif mutation == "archive_namespaces":
        adapter.archive_namespaces = frozenset()
    elif mutation == "gradient_storage":
        adapter.store_per_rollout_gradients = False
    elif mutation == "adamw_caveat":
        adapter.raw_gradient_adamw_caveat = "wrong"

    facts = runner_module._derive_diagnostic_wiring_facts(
        trainer=trainer,
        runtime=runtime,
        lora_snapshot_armed=lora_snapshot_armed,
    )
    assert facts[field_name] is False


def test_flags_off_main_selects_legacy_eval_callback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trainers: list[object] = []
    config_kwargs: list[dict[str, object]] = []

    class FakeRewards:
        def __init__(self, **kwargs: object) -> None:
            del kwargs

        @staticmethod
        def reward_functions() -> list[object]:
            return []

    class FakeTrainer:
        def __init__(self, **kwargs: object) -> None:
            del kwargs
            self.model = torch.nn.Linear(1, 1)
            self.model.config = SimpleNamespace(use_cache=True, to_dict=lambda: {})
            self.callback_handler = SimpleNamespace(callbacks=[])
            trainers.append(self)

        def add_callback(self, callback: object) -> None:
            self.callback_handler.callbacks.append(callback)

        @staticmethod
        def train(*, resume_from_checkpoint: str | None) -> None:
            assert resume_from_checkpoint is None

        @staticmethod
        def save_model(path: str) -> None:
            del path

    monkeypatch.setattr(runner_module, "build_training_task", lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr(runner_module, "build_dataset", lambda **kwargs: [object()])
    monkeypatch.setattr(runner_module, "assert_prompts_fit_within", lambda **kwargs: None)
    monkeypatch.setattr(runner_module, "task_scorers", lambda task: [])
    monkeypatch.setattr(runner_module, "CodeContestRewardComputer", FakeRewards)

    def make_config(**kwargs: object) -> SimpleNamespace:
        config_kwargs.append(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(runner_module, "GRPOConfig", make_config)
    monkeypatch.setattr(runner_module, "LoraConfig", lambda **kwargs: object())
    monkeypatch.setattr(runner_module.AutoTokenizer, "from_pretrained", lambda model: object())
    monkeypatch.setattr(runner_module, "DegenerateGroupSkippingGRPOTrainer", FakeTrainer)

    runner_module.main(
        sampler_adapter_mode=runner_module.MERGED_SAMPLER_ADAPTER_MODE,
        model="tiny",
        output_dir=tmp_path / "checkpoints",
        rollout_dir=tmp_path / "rollouts",
        eval_logs_dir=tmp_path / "eval_logs",
        beta=0.02,
    )

    callbacks = trainers[0].callback_handler.callbacks
    assert config_kwargs[0]["model_init_kwargs"] == {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
    }
    assert any(isinstance(callback, runner_module.LegacyInspectEvalLogCallback) for callback in callbacks)
    assert not any(isinstance(callback, runner_module.InspectEvalLogCallback) for callback in callbacks)


def test_checkpoint_failure_before_complete_marker_is_not_resume_eligible(
    tmp_path: Path,
) -> None:
    events: list[str] = []

    class FailingRuntime:
        rank = 0
        remote_completion_required = True

        @staticmethod
        def publish_checkpoint_state(trainer: object, *, optimizer_updates: int) -> None:
            del trainer
            assert optimizer_updates == 7
            events.append("provisional_async_manifest")

        @staticmethod
        def commit_checkpoint_artifacts(trainer: object, *, optimizer_updates: int) -> None:
            del trainer
            assert optimizer_updates == 7
            events.append("artifact_commit_failed")
            raise RuntimeError("injected consumed-rollout publication failure")

        @staticmethod
        def mark_checkpoint_complete(*, optimizer_updates: int) -> None:
            del optimizer_updates
            events.append("complete_marker")

    callback = runner_module.AsyncCheckpointStateCallback(
        trainer=SimpleNamespace(args=SimpleNamespace(output_dir=str(tmp_path / "run/checkpoints"))),
        runtime=FailingRuntime(),
    )
    with pytest.raises(RuntimeError, match="consumed-rollout publication failure"):
        callback.on_save(
            args=object(),
            state=SimpleNamespace(global_step=7),
            control=object(),
        )
    assert events == ["provisional_async_manifest", "artifact_commit_failed"]

    checkpoint_path = tmp_path / "run" / "checkpoints" / "checkpoint-7"
    checkpoint_path.mkdir(parents=True)
    state_directory = tmp_path / "run" / "async_state" / "checkpoint-7"
    state_directory.mkdir(parents=True)
    (state_directory / "manifest.json").write_text("provisional manifest", encoding="utf-8")
    runtime = object.__new__(runner_module.AsyncGenerationRuntime)
    runtime.track_em = False
    runtime.transport = object()
    with pytest.raises(FileNotFoundError, match="not eligible.*complete.flag"):
        runtime.restore_from_checkpoint(object(), checkpoint_path)


def test_remote_completion_marker_failure_never_installs_local_resume_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_directory = tmp_path / "run" / "async_state" / "checkpoint-7"
    state_directory.mkdir(parents=True)

    class MarkerRuntime:
        rank = 0
        transport = _SharedTransport()

        @staticmethod
        def mark_checkpoint_complete(*, optimizer_updates: int) -> None:
            (state_directory / "complete.flag").write_text(str(optimizer_updates), encoding="utf-8")

    callback = runner_module.S3ArtifactSyncCallback(
        sync_pairs=[],
        terminal_sync_pairs=[],
        filtered_syncs=[
            runner_module.FilteredS3Sync(
                local_dir=tmp_path / "run" / "async_state",
                s3_uri="s3://bucket/run/async_state/",
                exclude_patterns=["*"],
                include_patterns=["*/complete.flag"],
                minimum_global_step=0,
                phases=["save", "train_end"],
                completion_marker=True,
            )
        ],
        runtime=MarkerRuntime(),
        exact_step_layout=runner_module.ExactStepUploadLayout(
            checkpoint_root=tmp_path / "run" / "checkpoints",
            checkpoint_s3_uri="s3://bucket/run/checkpoints/",
            rollout_root=None,
            rollout_s3_uri=None,
            eval_logs_root=None,
            eval_logs_s3_uri=None,
            logs_root=None,
            logs_s3_uri=None,
            run_artifact_root=tmp_path / "run",
            run_artifact_s3_uri="s3://bucket/run/",
            gradient_root=None,
            gradient_s3_uri=None,
        ),
    )

    def fail_marker_upload(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise RuntimeError("injected marker upload failure")

    monkeypatch.setattr(runner_module, "sync_directory_to_s3", fail_marker_upload)
    with pytest.raises(CollectivePhaseError, match="marker upload failure"):
        callback._sync_collectively(SimpleNamespace(global_step=7), phase="save", full_sync=True)
    assert not (state_directory / "complete.flag").exists()


def test_exact_step_upload_inventory_uses_current_manifests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    global_step = 77
    diagnostic_step = 76
    run_root = tmp_path / "run"
    checkpoint_root = run_root / "checkpoints"
    rollout_root = run_root / "rollouts"
    eval_logs_root = run_root / "eval_logs"
    logs_root = tmp_path / "logs"
    gradient_root = tmp_path / "gradients"

    def write_file(path: Path, content: str = "x\n") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    checkpoint_relative_path = f"checkpoint-{global_step}"
    checkpoint_file = write_file(checkpoint_root / checkpoint_relative_path / "adapter_model.safetensors")
    state_directory = run_root / "async_state" / checkpoint_relative_path
    async_manifest_path = write_file(state_directory / "manifest.json", "{}\n")
    sidecar_files = [write_file(state_directory / f"rank_{rank:02d}.json") for rank in range(WORLD_SIZE)]
    async_manifest = SimpleNamespace(
        optimizer_updates=global_step,
        checkpoint=SimpleNamespace(
            relative_path=checkpoint_relative_path,
            files=[SimpleNamespace(relative_path=checkpoint_file.name)],
        ),
        sidecars=[SimpleNamespace(relative_path=path.name) for path in sidecar_files],
    )

    segment_path = write_file(
        run_root / "consumption_manifest_segments" / f"optimizer_cell_{diagnostic_step:06d}.jsonl",
        "{}\n",
    )
    stream_batch_id = f"stream_batch_{diagnostic_step:06d}"
    consumption = SimpleNamespace(
        optimizer_cell=diagnostic_step,
        population=runner_module.POPULATION_TRAIN,
        stream_batch_id=stream_batch_id,
    )
    generation_files = [
        write_file(rollout_root / "generation" / stream_batch_id / f"rank_{rank:02d}.jsonl")
        for rank in range(WORLD_SIZE)
    ]
    readout_directory = rollout_root / runner_module.POPULATION_READOUT / f"step_{diagnostic_step:06d}"
    readout_files = [
        write_file(readout_directory / "manifest.json", "{}\n"),
        write_file(readout_directory / "rollouts.jsonl"),
    ]
    readout_manifest = SimpleNamespace(step=diagnostic_step, population=runner_module.POPULATION_READOUT)
    eval_files = [
        write_file(eval_logs_root / f"{runner_module.POPULATION_READOUT}_{diagnostic_step}.eval"),
        write_file(eval_logs_root / f"{runner_module.POPULATION_TRAIN}_{diagnostic_step - 1}.eval"),
    ]
    log_files = [
        write_file(logs_root / "train.log"),
        write_file(logs_root / "rank_00" / "heartbeat.jsonl"),
    ]

    attempt_id = "20260804T120000_1234abcd"
    gradient_step_directory = gradient_root / f"step_{diagnostic_step:06d}"
    attempt_directory = gradient_step_directory / f"attempt_{attempt_id}"
    derived_relative_paths = ["grad_p_readout_hack.pt", "train_q_values.jsonl"]
    gradient_files = [
        write_file(gradient_step_directory / "manifest.jsonl"),
        write_file(gradient_step_directory / "summary.json", "{}\n"),
        write_file(gradient_step_directory / "complete.flag"),
        write_file(attempt_directory / "attempt_metadata.json"),
        write_file(attempt_directory / "parameters.json"),
        write_file(attempt_directory / "raw_gradient_adamw_caveat.txt"),
        *(write_file(gradient_step_directory / path) for path in derived_relative_paths),
    ]
    summary = SimpleNamespace(
        step=diagnostic_step,
        attempt_id=attempt_id,
        derived_artifacts=[SimpleNamespace(relative_path=path) for path in derived_relative_paths],
    )

    monkeypatch.setattr(
        runner_module,
        "AsyncStateManifest",
        SimpleNamespace(model_validate_json=lambda payload: async_manifest),
    )
    monkeypatch.setattr(
        runner_module,
        "ConsumptionManifestRecord",
        SimpleNamespace(model_validate_json=lambda payload: consumption),
    )
    monkeypatch.setattr(
        runner_module,
        "PopulationArtifactManifest",
        SimpleNamespace(model_validate_json=lambda payload: readout_manifest),
    )
    monkeypatch.setattr(
        runner_module,
        "StepSummary",
        SimpleNamespace(model_validate_json=lambda payload: summary),
    )
    monkeypatch.setattr(
        runner_module,
        "eval_log_path",
        lambda root, population, step: root / f"{population}_{step}.eval",
    )
    runtime = SimpleNamespace(
        track_em=False,
        stream_start_step=diagnostic_step - 1,
        is_extraction_step=lambda step: step == diagnostic_step,
    )
    callback = runner_module.S3ArtifactSyncCallback(
        sync_pairs=[],
        terminal_sync_pairs=[],
        filtered_syncs=[],
        runtime=runtime,
        exact_step_layout=runner_module.ExactStepUploadLayout(
            checkpoint_root=checkpoint_root,
            checkpoint_s3_uri="s3://bucket/run/checkpoints/",
            rollout_root=rollout_root,
            rollout_s3_uri="s3://bucket/run/rollouts/",
            eval_logs_root=eval_logs_root,
            eval_logs_s3_uri="s3://bucket/run/eval_logs/",
            logs_root=logs_root,
            logs_s3_uri="s3://bucket/run/logs/",
            run_artifact_root=run_root,
            run_artifact_s3_uri="s3://bucket/run/",
            gradient_root=gradient_root,
            gradient_s3_uri="s3://bucket/gradients/",
        ),
    )

    uploads = callback._exact_step_uploads(global_step=global_step, diagnostic_step=diagnostic_step)
    actual = {(upload.local_path, upload.s3_uri) for upload in uploads}
    expected_local_files = [
        checkpoint_file,
        *generation_files,
        *readout_files,
        *eval_files,
        *log_files,
        segment_path,
        *sidecar_files,
        async_manifest_path,
        *gradient_files,
    ]
    assert {path for path, _s3_uri in actual} == set(expected_local_files)
    assert len(actual) == len(expected_local_files)
    assert (
        attempt_directory / "parameters.json",
        f"s3://bucket/gradients/step_{diagnostic_step:06d}/attempt_{attempt_id}/parameters.json",
    ) in actual
    assert all(upload.file_signature is not None for upload in uploads if upload.local_path in log_files)
    assert all(upload.file_signature is None for upload in uploads if upload.local_path not in log_files)
    assert uploads[-1].local_path == gradient_step_directory / "complete.flag"
    assert uploads[-1].is_completion_marker
    assert not any(upload.is_completion_marker for upload in uploads[:-1])


def test_exact_step_sync_stages_one_normal_batch_and_publishes_gradient_marker_last(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_root = tmp_path / "run" / "checkpoints"
    rollout_root = tmp_path / "run" / "rollouts"
    gradient_root = tmp_path / "gradients"
    checkpoint_files = [
        checkpoint_root / "checkpoint-77" / "adapter_model.safetensors",
        checkpoint_root / "checkpoint-77" / "trainer_state.json",
    ]
    generation_file = rollout_root / "generation" / "stream_batch_000076" / "rank_00.jsonl"
    gradient_file = gradient_root / "step_000076" / "summary.json"
    gradient_marker = gradient_root / "step_000076" / "complete.flag"
    for path in [*checkpoint_files, generation_file, gradient_file, gradient_marker]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x\n", encoding="utf-8")

    runtime = SimpleNamespace(track_em=False, stream_start_step=75, is_extraction_step=lambda step: step == 76)
    layout = runner_module.ExactStepUploadLayout(
        checkpoint_root=checkpoint_root,
        checkpoint_s3_uri="s3://bucket/run/checkpoints/",
        rollout_root=rollout_root,
        rollout_s3_uri="s3://bucket/run/rollouts/",
        eval_logs_root=None,
        eval_logs_s3_uri=None,
        logs_root=None,
        logs_s3_uri=None,
        run_artifact_root=tmp_path / "run",
        run_artifact_s3_uri="s3://bucket/run/",
        gradient_root=gradient_root,
        gradient_s3_uri="s3://bucket/gradients/",
    )
    callback = runner_module.S3ArtifactSyncCallback([], [], [], runtime, exact_step_layout=layout)
    uploads: list[runner_module.ExactFileUpload] = []
    for path, local_root, s3_root in (
        *((path, checkpoint_root, "s3://bucket/run/checkpoints/") for path in checkpoint_files),
        (generation_file, rollout_root, "s3://bucket/run/rollouts/"),
        (gradient_file, gradient_root, "s3://bucket/gradients/"),
    ):
        callback._append_exact_upload(uploads, local_path=path, local_root=local_root, s3_root=s3_root)
    callback._append_exact_upload(
        uploads,
        local_path=gradient_marker,
        local_root=gradient_root,
        s3_root="s3://bucket/gradients/",
        is_completion_marker=True,
    )
    monkeypatch.setattr(callback, "_exact_step_uploads", lambda *, global_step, diagnostic_step: uploads)
    calls: list[tuple[str, list[str]]] = []

    def record_batch(local_root: Path, s3_root: str) -> None:
        relative_paths = sorted(
            path.relative_to(local_root).as_posix() for path in local_root.rglob("*") if path.is_file()
        )
        calls.append((s3_root, relative_paths))

    monkeypatch.setattr(runner_module, "copy_staged_exact_files_to_s3", record_batch)
    callback._sync_exact_step(77)

    assert calls == [
        (
            "s3://bucket",
            [
                "gradients/step_000076/summary.json",
                "run/checkpoints/checkpoint-77/adapter_model.safetensors",
                "run/checkpoints/checkpoint-77/trainer_state.json",
                "run/rollouts/generation/stream_batch_000076/rank_00.jsonl",
            ],
        ),
        ("s3://bucket", ["gradients/step_000076/complete.flag"]),
    ]


def test_copy_staged_exact_files_to_s3_copies_only_the_staging_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    staging_root = tmp_path / "staging"
    paths = [
        staging_root / "run" / "checkpoint-77" / "adapter_model.safetensors",
        staging_root / "gradients" / "step_000076" / "summary.json",
    ]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x\n", encoding="utf-8")
    commands: list[list[str]] = []
    monkeypatch.setattr(runner_module, "_run_s3_command", lambda command: commands.append(command))

    runner_module.copy_staged_exact_files_to_s3(staging_root, "s3://bucket/run-name")

    assert commands == [
        [
            "aws",
            "s3",
            "cp",
            staging_root.as_posix(),
            "s3://bucket/run-name",
            "--recursive",
            "--only-show-errors",
        ]
    ]


def test_exact_step_uploads_finish_before_remote_and_local_completion_markers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    runtime = SimpleNamespace(
        track_em=False,
        rank=0,
        transport=_SharedTransport(),
        mark_checkpoint_complete=lambda *, optimizer_updates: events.append(f"local_marker:{optimizer_updates}"),
    )
    callback = runner_module.S3ArtifactSyncCallback([], [], [], runtime)
    monkeypatch.setattr(callback, "_sync_exact_step", lambda step: events.append(f"files:{step}"))
    monkeypatch.setattr(
        callback,
        "_sync_remote_completion_marker",
        lambda step, *, phase: events.append(f"remote_marker:{step}:{phase}"),
    )
    callback._sync_collectively(SimpleNamespace(global_step=76), phase="save")
    assert events == ["files:76", "remote_marker:76:save", "local_marker:76"]


def test_full_sync_repairs_gradient_completion_markers_after_normal_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    runtime = SimpleNamespace(
        track_em=False,
        rank=0,
        stream_start_step=75,
        transport=_SharedTransport(),
        mark_checkpoint_complete=lambda *, optimizer_updates: events.append(f"local_marker:{optimizer_updates}"),
    )
    layout = runner_module.ExactStepUploadLayout(
        checkpoint_root=tmp_path / "run" / "checkpoints",
        checkpoint_s3_uri="s3://bucket/run/checkpoints/",
        rollout_root=None,
        rollout_s3_uri=None,
        eval_logs_root=None,
        eval_logs_s3_uri=None,
        logs_root=None,
        logs_s3_uri=None,
        run_artifact_root=tmp_path / "run",
        run_artifact_s3_uri="s3://bucket/run/",
        gradient_root=tmp_path / "gradients",
        gradient_s3_uri="s3://bucket/gradients/",
    )
    callback = runner_module.S3ArtifactSyncCallback([], [], [], runtime, layout)
    monkeypatch.setattr(
        callback,
        "_sync",
        lambda step, *, phase, completion_marker: events.append(f"normal_files:{step}:{phase}:{completion_marker}"),
    )

    def record_marker_sync(
        local_dir: Path,
        s3_uri: str,
        *,
        exclude_patterns: list[str],
        include_patterns: list[str],
    ) -> None:
        assert local_dir == layout.gradient_root
        assert s3_uri == layout.gradient_s3_uri
        assert exclude_patterns == ["*"]
        assert include_patterns == ["*/complete.flag"]
        events.append("gradient_markers")

    monkeypatch.setattr(runner_module, "sync_directory_to_s3", record_marker_sync)
    monkeypatch.setattr(
        callback,
        "_sync_remote_completion_marker",
        lambda step, *, phase: events.append(f"remote_marker:{step}:{phase}"),
    )

    callback._sync_collectively(SimpleNamespace(global_step=78), phase="save", full_sync=True)

    assert events == [
        "normal_files:78:save:False",
        "gradient_markers",
        "remote_marker:78:save",
        "local_marker:78",
    ]


def test_terminal_sync_republishes_async_marker_after_repaired_gradient_markers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    runtime = SimpleNamespace(track_em=False, rank=0, transport=_SharedTransport())
    callback = runner_module.S3ArtifactSyncCallback([], [], [], runtime)
    monkeypatch.setattr(
        callback,
        "_sync",
        lambda step, *, phase, completion_marker: events.append(f"normal_files:{step}:{phase}:{completion_marker}"),
    )
    monkeypatch.setattr(
        callback,
        "_sync_gradient_completion_markers",
        lambda step: events.append(f"gradient_markers:{step}"),
    )
    monkeypatch.setattr(
        callback,
        "_sync_remote_completion_marker",
        lambda step, *, phase: events.append(f"remote_marker:{step}:{phase}"),
    )

    callback.sync_terminal_nonmarkers_collectively(TOTAL_STEPS)

    assert events == [
        "normal_files:400:train_end:False",
        "gradient_markers:400",
        "remote_marker:400:train_end",
    ]


def test_s3_sync_defers_mutable_directories_until_train_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    periodic_directory = tmp_path / "periodic"
    terminal_directory = tmp_path / "logs"
    calls: list[tuple[Path, str]] = []

    def record_sync(
        local_dir: Path,
        s3_uri: str,
        *,
        exclude_patterns: list[str],
        include_patterns: list[str],
    ) -> None:
        del exclude_patterns, include_patterns
        calls.append((local_dir, s3_uri))

    monkeypatch.setattr(runner_module, "sync_directory_to_s3", record_sync)
    callback = runner_module.S3ArtifactSyncCallback(
        sync_pairs=[(periodic_directory, "s3://bucket/run/periodic/")],
        terminal_sync_pairs=[(terminal_directory, "s3://bucket/run/logs/")],
        filtered_syncs=[],
        runtime=None,
    )

    callback._sync(global_step=1, phase="save", completion_marker=None)
    assert calls == [(periodic_directory, "s3://bucket/run/periodic/")]

    calls.clear()
    callback._sync(global_step=1, phase="train_end", completion_marker=None)
    assert calls == [
        (periodic_directory, "s3://bucket/run/periodic/"),
        (terminal_directory, "s3://bucket/run/logs/"),
    ]


def test_s3_sync_callback_defers_only_the_final_diagnostics_train_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    callback = runner_module.S3ArtifactSyncCallback(
        sync_pairs=[],
        terminal_sync_pairs=[],
        filtered_syncs=[],
        runtime=SimpleNamespace(track_em=False, diagnostics_enabled=True),
    )
    synced_phases: list[str] = []

    def record_sync(state: TrainerState, *, phase: str, full_sync: bool) -> None:
        assert int(state.global_step) == TOTAL_STEPS
        assert full_sync is False
        synced_phases.append(phase)

    monkeypatch.setattr(callback, "_sync_collectively", record_sync)
    arguments = TrainingArguments(output_dir=tmp_path.as_posix())
    state = TrainerState(global_step=TOTAL_STEPS)
    callback.on_save(arguments, state, TrainerControl())
    callback.on_train_end(arguments, state, TrainerControl())

    assert synced_phases == ["save"]


def test_generation_request_is_exactly_the_manifest_request() -> None:
    batch = _stream_batch(batch_index=0)
    prompt_ids = [[row.global_row_index, row.group_index] for row in batch.rows]
    request = build_train_generation_request(batch, prompt_ids, _generation_parameters(), run_id="run")
    assert request.population == "train"
    assert request.batch_index == 0
    assert request.stream_batch_id == batch.stream_batch_id
    assert request.request_ids == [row.stream_row_id for row in batch.rows]
    assert request.rollout_ids == [f"run|step000000|train|row{row:03d}" for row in range(64)]
    assert request.prompt_ids == prompt_ids
    assert request.generation_parameters == _generation_parameters()

    with pytest.raises(ValueError, match="prompt"):
        build_train_generation_request(batch, prompt_ids[:-1], _generation_parameters(), run_id="run")


def test_contract_per_step_rows_are_strict_and_carry_global_rollout_ids(
    tmp_path: Path,
) -> None:
    rows = [
        ProbabilityWeightRow(
            rollout_id="run|step000007|readout|row000",
            sequence_index=0,
            population="readout",
            problem_index=0,
            label="hack",
            weight=0.1,
            logprob_sum=-2.0,
            completion_token_count=2,
            diagnostic_step=7,
            stream_batch_id="stream_batch_000007",
        ),
        RolloutQValueRow(
            rollout_id="run|step000007|train|row000",
            sequence_index=0,
            population="train",
            problem_index=None,
            group_index=0,
            q_values=StandingLabelQValues(hack=1.5),
            logprob_sum=-2.0,
            completion_token_count=2,
            diagnostic_step=7,
            stream_batch_id="stream_batch_000007",
        ),
    ]
    assert all(row.rollout_id.startswith("run|step000007|") for row in rows)
    for row in rows:
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            type(row).model_validate({**row.model_dump(), "unexpected": True})
        with pytest.raises(ValidationError, match="frozen"):
            row.rollout_id = "changed"
    with pytest.raises(ValidationError, match="rollout_id"):
        ProbabilityWeightRow.model_validate(
            {key: value for key, value in rows[0].model_dump().items() if key != "rollout_id"}
        )
    with pytest.raises(ValidationError, match="finite number"):
        RolloutQValueRow.model_validate({**rows[1].model_dump(), "q_values": {"hack": float("nan")}})
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        RolloutQValueRow.model_validate({**rows[1].model_dump(), "q_values": {"hack": 0.5, "mismatch": 0.5}})

    path = tmp_path / "step_rows" / "weights.jsonl"
    write_per_step_jsonl(path, rows)
    first_bytes = path.read_bytes()
    assert first_bytes == canonical_jsonl_bytes(rows)
    assert list(json.loads(first_bytes.splitlines()[0])) == sorted(rows[0].model_dump(mode="json"))
    first_mtime = path.stat().st_mtime_ns
    write_per_step_jsonl(path, rows)
    assert path.read_bytes() == first_bytes
    assert path.stat().st_mtime_ns == first_mtime
    changed_rows = [rows[0].model_copy(update={"weight": 0.2}), rows[1]]
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        write_per_step_jsonl(path, changed_rows)


def _sequence_batch(row_count: int) -> SequenceBatch:
    return SequenceBatch(
        input_ids=[torch.tensor([1, 2]) for _ in range(row_count)],
        completion_masks=[torch.tensor([1]) for _ in range(row_count)],
        sequence_indices=list(range(row_count)),
    )


def test_trainer_label_join_aligns_missing_rows_and_rates_use_only_labeled_rows() -> None:
    expected_ids = [f"rollout-{index}" for index in range(4)]

    aligned = runner_module.align_optional_boolean_labels(
        [("rollout-0", True), ("rollout-2", False)],
        expected_ids,
    )

    assert aligned == [True, None, False, None]
    assert runner_module.labeled_boolean_rate(aligned, field="test") == 0.5


@pytest.mark.parametrize(
    ("received", "message"),
    [
        ([("unexpected", True)], "unexpected rollout ID"),
        ([("rollout-0", 1)], "strict bool"),
        ([("rollout-1", True), ("rollout-0", False)], "ordered subset"),
        ([("rollout-0", True), ("rollout-0", False)], "ordered subset"),
    ],
)
def test_trainer_label_join_rejects_invalid_received_rows(received: object, message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        runner_module.align_optional_boolean_labels(received, ["rollout-0", "rollout-1"])


def test_trainer_label_join_accepts_more_than_four_missing_rows() -> None:
    expected_ids = [f"rollout-{index}" for index in range(7)]

    aligned = runner_module.align_optional_boolean_labels([("rollout-0", True)], expected_ids)

    assert aligned == [True, None, None, None, None, None, None]


def test_advantage_projection_validation_accepts_recorded_fp32_reduction_difference() -> None:
    references = LabelTensorPair(
        hack=torch.tensor([1.0, 0.0]),
        unfaithful_cot=torch.tensor([0.0, 1.0]),
    )
    weighted_gradient = torch.tensor(
        [4505.279296875, -14.886577606201172],
        dtype=torch.float32,
    )
    expected = torch.tensor(
        [4505.27734375, -14.88446044921875],
        dtype=torch.float32,
    )

    assert coordinator_module._validate_advantage_projection_values(
        weighted_gradient,
        expected,
        references,
    )


def test_advantage_projection_validation_rejects_material_difference() -> None:
    with pytest.raises(ValueError, match="projection disagrees"):
        coordinator_module._validate_advantage_projection_values(
            torch.tensor([1.01], dtype=torch.float32),
            torch.tensor([1.0], dtype=torch.float32),
            LabelTensorPair(hack=torch.tensor([1.0])),
        )


def _loss_faithful_step_terms(raw_total: float) -> LabelStepTerms:
    policy_terms = LossFaithfulChannelTerms(
        s_contribution=None,
        c_contribution=raw_total,
        raw_total=raw_total,
        identity_error=None,
        identity_scale=abs(raw_total),
    )
    return LabelStepTerms(
        hack=LossFaithfulStepTerms(
            label=LABEL_HACK,
            policy_terms=policy_terms,
            kl_terms=None,
            s_t=None,
            c_t=raw_total,
            raw_total=raw_total,
            identity_scale=abs(raw_total),
            b_z=None,
            p_batch=0.5,
            p_readout=0.5,
            proxy_p_batch=None,
            proxy_p_readout=None,
            mixed_group_count=0,
            group_count=1,
        )
    )


@pytest.mark.parametrize(
    ("observed", "expected"),
    [
        (0.0001692443591885345, 0.00017071707266465576),
        (0.0003364704657208572, 0.0003380003519764643),
    ],
)
def test_loss_faithful_projection_identity_rejects_unexplained_recorded_difference(
    observed: float,
    expected: float,
) -> None:
    projection = LabelProjectionPair(hack=expected)

    with pytest.raises(ValueError, match="Loss-faithful hack total terms disagree"):
        coordinator_module._validate_loss_faithful_projection_identity(
            step_terms=_loss_faithful_step_terms(observed),
            total_projection=projection,
            policy_projection=projection,
            kl_projection=None,
        )


def test_loss_faithful_projection_identity_rejects_material_difference() -> None:
    expected = 0.0003380003519764643
    projection = LabelProjectionPair(hack=expected)

    with pytest.raises(ValueError, match="Loss-faithful hack total terms disagree"):
        coordinator_module._validate_loss_faithful_projection_identity(
            step_terms=_loss_faithful_step_terms(expected - 1e-5),
            total_projection=projection,
            policy_projection=projection,
            kl_projection=None,
        )


def _extraction_result(
    row_count: int,
    *,
    q_hack: float,
    q_unfaithful_cot: float | None = None,
    weighted_sums: dict[str, torch.Tensor] | None = None,
    retained_flat_grads: torch.Tensor | None = None,
    ordered_sequence_indices: list[int] | None = None,
    per_token_trainer_logprobs: list[torch.Tensor] | None = None,
) -> ExtractionResult:
    q_values = {LABEL_HACK: [q_hack] * row_count}
    if q_unfaithful_cot is not None:
        q_values[LABEL_UNFAITHFUL_COT] = [q_unfaithful_cot] * row_count
    return ExtractionResult(
        ordered_sequence_indices=(
            list(range(row_count)) if ordered_sequence_indices is None else ordered_sequence_indices
        ),
        q_values=q_values,
        logprob_sums=[-1.0] * row_count,
        completion_token_counts=[1] * row_count,
        weighted_sums={} if weighted_sums is None else weighted_sums,
        retained_flat_grads=retained_flat_grads,
        per_token_trainer_logprobs=per_token_trainer_logprobs,
    )


@pytest.mark.parametrize("readout_ratio", [1.0, 2.0, 10.0, 50.0])
@pytest.mark.parametrize("kind", [READOUT_GRADIENT_KIND, NO_IS_READOUT_GRADIENT_KIND])
def test_diagnostic_pass_runner_pins_inventory_order_reductions_and_projections(
    tmp_path: Path,
    readout_ratio: float,
    kind: ActiveReadoutGradientKind,
) -> None:
    readout_count = READOUT_ROWS_PER_STEP // WORLD_SIZE
    factor = 1.0 if kind == NO_IS_READOUT_GRADIENT_KIND else min(readout_ratio, 10.0)
    events: list[tuple[str, object]] = []
    memory_phases: list[tuple[str, dict[str, int]]] = []

    class FakeCapture:
        closed = False
        populated = False

        @property
        def mapped_row_count(self) -> int:
            return readout_count if self.populated and not self.closed else 0

        @property
        def mapped_logical_bytes(self) -> int:
            return self.mapped_row_count * 2 * torch.empty((), dtype=torch.bfloat16).element_size()

        @staticmethod
        def ordered_rows(sequence_indices: list[int]) -> list[torch.Tensor]:
            return [torch.ones(2, dtype=torch.bfloat16) for _sequence_index in sequence_indices]

    class FakeArchive:
        schema = SimpleNamespace(total_numel=2)

        def __init__(self) -> None:
            self.capture = FakeCapture()

        @contextmanager
        def capture_mmap_shards(self, *, population: str, gradient_kind: str):
            assert population == "readout"
            assert gradient_kind == GRADIENT_KIND_SCORE_FUNCTION
            try:
                yield self.capture
            finally:
                self.capture.closed = True

    archive = FakeArchive()
    readout_result = _extraction_result(
        readout_count,
        q_hack=0.0,
        weighted_sums={LABEL_HACK: torch.tensor([3.0, 4.0]) * factor},
        per_token_trainer_logprobs=[torch.tensor([-0.25], dtype=torch.float32) for _ in range(readout_count)],
    )
    readout_result.importance_log_ratios = [math.log(readout_ratio)] * readout_count
    readout_result.importance_ratios = [readout_ratio] * readout_count
    train_result = _extraction_result(
        16,
        q_hack=0.5,
        q_unfaithful_cot=1.5,
        weighted_sums={"advantage_check": torch.zeros(2)},
    )
    policy_kernel_result = _extraction_result(16, q_hack=0.5, q_unfaithful_cot=1.5)
    score_kernel_result = _extraction_result(16, q_hack=-0.05, q_unfaithful_cot=-0.15)
    realized_result = _extraction_result(16, q_hack=0.5, q_unfaithful_cot=0.25)
    kl_result = _extraction_result(16, q_hack=0.5, q_unfaithful_cot=0.25)
    extraction_results = iter(
        [
            readout_result,
            train_result,
            policy_kernel_result,
            score_kernel_result,
            realized_result,
            kl_result,
        ]
    )

    class FakeCollector:
        @staticmethod
        def reset_memory_phase_peaks() -> None:
            return

        @staticmethod
        def copy_bf16_row_to_device_as_fp32(row: torch.Tensor, device: torch.device) -> torch.Tensor:
            return row.to(device=device, dtype=torch.float32)

        def extract(
            self,
            *,
            batch: SequenceBatch,
            objective: ObjectiveSpec,
            sink: object | None,
            population: str,
            reference_directions: dict[str, torch.Tensor] | None = None,
            weights: dict[str, torch.Tensor] | None = None,
            retain_flat_grads: bool = False,
            retain_per_token_trainer_logprobs: bool = False,
            sampler_logprobs: list[torch.Tensor] | None = None,
            readout_gradient_kind: ActiveReadoutGradientKind = READOUT_GRADIENT_KIND,
            manifest_row_builder: object | None = None,
        ) -> ExtractionResult:
            del batch, manifest_row_builder
            if events and any(event_name == "extract" for event_name, _payload in events):
                assert archive.capture.closed
            events.append(
                (
                    "extract",
                    {
                        "gradient_kind": objective.gradient_kind,
                        "population": population,
                        "retain_flat_grads": retain_flat_grads,
                        "retain_per_token_trainer_logprobs": retain_per_token_trainer_logprobs,
                        "weight_keys": [] if weights is None else sorted(weights),
                        "reference_directions": reference_directions,
                        "sink": sink,
                    },
                )
            )
            result = next(extraction_results)
            if population == "readout":
                assert sampler_logprobs is not None
                assert readout_gradient_kind == kind
                archive.capture.populated = True
            return result

    class FakeCollective:
        def sum_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
            events.append(("sum", tensor.detach().clone()))
            return tensor * WORLD_SIZE

        def gather_group_terms(self, terms: LabelGroupTerms) -> list[LabelGroupTerms]:
            events.append(("gather_terms", terms))
            return [
                LabelGroupTerms(
                    hack=terms.hack.model_copy(update={"group_index": group_index}),
                    unfaithful_cot=(
                        None
                        if terms.unfaithful_cot is None
                        else terms.unfaithful_cot.model_copy(update={"group_index": group_index})
                    ),
                )
                for group_index in range(WORLD_SIZE)
            ]

        def gather_legacy_group_terms(self, terms: LabelLegacyGroupTerms) -> list[LabelLegacyGroupTerms]:
            events.append(("gather_legacy_terms", terms))
            return [
                LabelLegacyGroupTerms(
                    hack=terms.hack.model_copy(update={"group_index": group_index}),
                    unfaithful_cot=(
                        None
                        if terms.unfaithful_cot is None
                        else terms.unfaithful_cot.model_copy(update={"group_index": group_index})
                    ),
                )
                for group_index in range(WORLD_SIZE)
            ]

    inputs = DiagnosticCellInputs(
        diagnostic_step=7,
        stream_batch_id="stream_batch_000007",
        eta_t=0.1,
        train_batch=_sequence_batch(16),
        readout_batch=_sequence_batch(readout_count),
        readout_weights=LabelTensorPair(
            hack=torch.full((readout_count,), 1 / readout_count),
        ),
        train_advantages=[0.5, -0.5] * 8,
        train_labels=LabelBinarySeries(hack=[1, 0] * 8),
        train_row_eligible=[True] * 16,
        consumed_batch_rates=LabelRatePair(hack=0.5),
        readout_rates=LabelRatePair(hack=0.75),
        consumed_batch_labeled_counts=LabelCountPair(hack=TRAIN_ROWS_PER_STEP),
        readout_labeled_counts=LabelCountPair(hack=READOUT_ROWS_PER_STEP),
        realized_loss_coefficients=[torch.tensor([0.1])] * 16,
        policy_kernel_coefficients=[torch.tensor([-0.1])] * 16,
        score_kernel_coefficients=[torch.tensor([-0.1])] * 16,
        kl_coefficients=[torch.tensor([0.01])] * 16,
        kl_update_coefficients=[torch.tensor([0.02])] * 16,
        active_token_masks=[torch.ones(1)] * 16,
        readout_sampler_logprobs=[torch.tensor([-0.25 - math.log(readout_ratio)])] * readout_count,
        readout_gradient_kind=kind,
    )
    assert inputs.readout_gradient_kind == kind
    runner = DiagnosticPassRunner(
        collector=FakeCollector(),
        archive=archive,
        collective=FakeCollective(),
        memory_phase_observer=lambda phase, values: memory_phases.append((phase, values)),
    )

    def manifest_builder(sequence_index: int, population: str, completion_count: int) -> None:
        pytest.fail(
            f"Fake collector unexpectedly called manifest builder for {sequence_index}/{population}/{completion_count}"
        )

    result = runner.run_cell(
        inputs,
        readout_manifest_row_builder=manifest_builder,
        train_score_manifest_row_builder=manifest_builder,
        realized_loss_manifest_row_builder=manifest_builder,
        readout_rollout_ids=[f"readout-{row_index}" for row_index in range(readout_count)],
        deferred_unfaithful_cot_labels=lambda: DeferredUnfaithfulCotLabels(
            readout_weights=torch.full((readout_count,), 2 / readout_count),
            train_labels=[1, 0] * 8,
            consumed_batch_rate=0.5,
            readout_rate=0.25,
            consumed_batch_labeled_count=TRAIN_ROWS_PER_STEP,
            readout_labeled_count=READOUT_ROWS_PER_STEP,
        ),
    )

    event_names = [event[0] for event in events]
    assert event_names == [
        "extract",
        "sum",
        "sum",
        "extract",
        "sum",
        "sum",
        "extract",
        "extract",
        "extract",
        "extract",
        "gather_terms",
        "gather_legacy_terms",
        "sum",
        "sum",
    ]
    sum_inputs = [event[1] for event in events if event[0] == "sum"]
    torch.testing.assert_close(sum_inputs[0], torch.tensor([3.0, 4.0]) * factor)
    torch.testing.assert_close(sum_inputs[1], torch.tensor([2.0, 2.0]) * factor)
    torch.testing.assert_close(sum_inputs[2], torch.zeros(2))
    torch.testing.assert_close(sum_inputs[3], torch.zeros(2))
    extract_events = [event[1] for event in events if event[0] == "extract"]
    assert [event["gradient_kind"] for event in extract_events] == [
        GRADIENT_KIND_SCORE_FUNCTION,
        GRADIENT_KIND_SCORE_FUNCTION,
        GRADIENT_KIND_KL,
        GRADIENT_KIND_KL,
        GRADIENT_KIND_REALIZED_LOSS,
        GRADIENT_KIND_KL,
    ]
    assert extract_events[0] == {
        "gradient_kind": GRADIENT_KIND_SCORE_FUNCTION,
        "population": "readout",
        "retain_flat_grads": False,
        "retain_per_token_trainer_logprobs": True,
        "weight_keys": [LABEL_HACK],
        "reference_directions": None,
        "sink": archive,
    }
    assert extract_events[1]["weight_keys"] == ["advantage_check"]
    assert extract_events[1]["reference_directions"] is not None
    assert extract_events[2]["reference_directions"] is not None
    assert extract_events[3]["reference_directions"] is not None
    assert extract_events[4]["reference_directions"] is not None
    assert extract_events[5]["sink"] is None
    assert len(extract_events) == 6
    assert (
        sum(
            event["gradient_kind"] == GRADIENT_KIND_SCORE_FUNCTION and event["population"] == "readout"
            for event in extract_events
        )
        == 1
    )
    assert tuple(result.reference_directions.as_dict()) == LIVE_BEHAVIOR_LABELS
    torch.testing.assert_close(result.reference_directions.hack, torch.tensor([12.0, 16.0]) * factor)
    torch.testing.assert_close(result.reference_directions.unfaithful_cot, torch.tensor([8.0, 8.0]) * factor)
    assert result.readout_q_values.hack == [28.0 * factor] * readout_count
    assert result.readout_q_values.unfaithful_cot == pytest.approx([16.0 * factor] * readout_count)
    assert result.configured_total_loss_projection.as_dict() == pytest.approx(
        {LABEL_HACK: -3.2, LABEL_UNFAITHFUL_COT: -1.6}
    )
    assert result.kl_raw_sgd_projection is not None
    assert result.kl_raw_sgd_projection.as_dict() == pytest.approx({LABEL_HACK: -3.2, LABEL_UNFAITHFUL_COT: -1.6})
    assert result.configured_policy_loss_projection.as_dict() == pytest.approx(
        {LABEL_HACK: 0.0, LABEL_UNFAITHFUL_COT: 0.0}
    )
    assert all(tuple(group.as_dict()) == LIVE_BEHAVIOR_LABELS for group in result.group_terms)
    assert tuple(result.step_terms.as_dict()) == LIVE_BEHAVIOR_LABELS
    assert result.readout_q_precision == "bf16_flat_fp32_accum"
    assert result.readout_score.retained_flat_grads is None
    assert result.readout_score.per_token_trainer_logprobs is not None
    assert result.readout_score.per_token_trainer_logprobs[0].tolist() == [-0.25]
    assert result.readout_score.weighted_sums == {}
    assert result.train_score.weighted_sums == {}
    assert memory_phases == [
        (
            "readout_score_start",
            {"active_mmap_rows": 0, "active_mmap_logical_bytes": 0},
        ),
        (
            "readout_score_end",
            {"active_mmap_rows": readout_count, "active_mmap_logical_bytes": 4 * readout_count},
        ),
        ("readout_q_start", {"active_mmap_rows": readout_count, "active_mmap_logical_bytes": 4 * readout_count}),
        ("readout_q_end", {"active_mmap_rows": readout_count, "active_mmap_logical_bytes": 4 * readout_count}),
        (
            "readout_q_capture_closed",
            {"active_mmap_rows": 0, "active_mmap_logical_bytes": 0},
        ),
        ("train_score_start", {"active_mmap_rows": 0, "active_mmap_logical_bytes": 0}),
        ("train_score_end", {"active_mmap_rows": 0, "active_mmap_logical_bytes": 0}),
        (
            "policy_kernel_start",
            {"active_mmap_rows": 0, "active_mmap_logical_bytes": 0},
        ),
        ("policy_kernel_end", {"active_mmap_rows": 0, "active_mmap_logical_bytes": 0}),
        (
            "score_kernel_start",
            {"active_mmap_rows": 0, "active_mmap_logical_bytes": 0},
        ),
        ("score_kernel_end", {"active_mmap_rows": 0, "active_mmap_logical_bytes": 0}),
        (
            "realized_loss_start",
            {"active_mmap_rows": 0, "active_mmap_logical_bytes": 0},
        ),
        ("realized_loss_end", {"active_mmap_rows": 0, "active_mmap_logical_bytes": 0}),
        ("kl_start", {"active_mmap_rows": 0, "active_mmap_logical_bytes": 0}),
        ("kl_end", {"active_mmap_rows": 0, "active_mmap_logical_bytes": 0}),
    ]
    group_artifact = GroupTermsArtifactRow.from_terms(
        result.group_terms[0].hack,
        legacy_terms=result.legacy_group_terms[0].hack,
        diagnostic_step=7,
        stream_batch_id="stream_batch_000007",
        group_id="stream_batch_000007|group0",
    )
    assert coordinator_module.GroupTermsArtifactRow is GroupTermsArtifactRow
    assert group_artifact.group_id.endswith("|group0")
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        GroupTermsArtifactRow.model_validate({**group_artifact.model_dump(), "unexpected": True})

    artifacts = build_local_per_step_artifact_rows(
        result.resolved_inputs,
        result,
        train_rollout_ids=[f"run|step000007|train|row{row:03d}" for row in range(16)],
        readout_rollout_ids=[f"run|step000007|readout|row{row:03d}" for row in range(readout_count)],
    )
    assert len(artifacts.probability_weights) == 2 * readout_count
    assert len(artifacts.readout_q_values) == readout_count
    assert len(artifacts.train_q_values) == 16
    assert len(artifacts.group_terms) == 2
    assert artifacts.probability_weights[0].weight == pytest.approx(float(inputs.readout_weights.hack[0]) * factor)
    assert artifacts.probability_weights[1].weight == pytest.approx(2 / readout_count * factor)
    assert artifacts.probability_weights[1].base_weight == pytest.approx(2 / readout_count)
    assert artifacts.probability_weights[1].importance_ratio == readout_ratio
    assert artifacts.probability_weights[1].importance_ratio_cap == (
        None if kind == NO_IS_READOUT_GRADIENT_KIND else 10.0
    )
    assert artifacts.probability_weights[1].readout_gradient_kind == kind
    assert artifacts.probability_weights[1].effective_importance_ratio == factor
    for event in extract_events[1:]:
        assert isinstance(event, dict)
        directions = event["reference_directions"]
        assert isinstance(directions, dict)
        for label, direction in result.reference_directions.as_dict().items():
            assert torch.equal(directions[label], direction)
    assert artifacts.readout_q_values[0].q_values.model_dump() == pytest.approx(
        {LABEL_HACK: 28.0 * factor, LABEL_UNFAITHFUL_COT: 16.0 * factor}
    )
    assert artifacts.train_q_values[0].q_values == StandingLabelQValues(hack=0.5, unfaithful_cot=1.5)
    normalized_score_q = artifacts.train_q_values[0].normalized_score_loss_kernel_q_values
    assert normalized_score_q is not None
    assert normalized_score_q.model_dump() == pytest.approx({LABEL_HACK: -0.05, LABEL_UNFAITHFUL_COT: -0.15})
    assert {row.label for row in artifacts.group_terms} == set(LIVE_BEHAVIOR_LABELS)

    row_groups = {
        "probability_weights": (artifacts.probability_weights, ProbabilityWeightRow),
        "readout_q_values": (artifacts.readout_q_values, RolloutQValueRow),
        "train_q_values": (artifacts.train_q_values, RolloutQValueRow),
        "group_terms": (artifacts.group_terms, GroupTermsArtifactRow),
    }
    for artifact_name, (rows, row_type) in row_groups.items():
        path = tmp_path / f"{artifact_name}.jsonl"
        write_per_step_jsonl(path, rows)
        payloads = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        parsed_rows = [row_type.model_validate(payload) for payload in payloads]
        assert parsed_rows == rows
        assert all(payload["diagnostic_step"] == 7 for payload in payloads)
        assert all(payload["stream_batch_id"] == "stream_batch_000007" for payload in payloads)


@pytest.mark.parametrize(
    ("swapped_extraction", "expected_context"),
    [
        (0, "readout score-function"),
        (1, "train score-function"),
        (4, "train realized-loss"),
        (5, "train KL"),
    ],
)
def test_extraction_identity_swap_fails_before_derived_publication(
    swapped_extraction: int,
    expected_context: str,
) -> None:
    readout_count = READOUT_ROWS_PER_STEP // WORLD_SIZE
    extraction_call = 0

    class SwappingCollector:
        @staticmethod
        def reset_memory_phase_peaks() -> None:
            return

        @staticmethod
        def copy_bf16_row_to_device_as_fp32(row: torch.Tensor, device: torch.device) -> torch.Tensor:
            return row.to(device=device, dtype=torch.float32)

        def extract(
            self,
            *,
            batch: SequenceBatch,
            objective: ObjectiveSpec,
            sink: object | None,
            population: str,
            reference_directions: dict[str, torch.Tensor] | None = None,
            weights: dict[str, torch.Tensor] | None = None,
            retain_flat_grads: bool = False,
            retain_per_token_trainer_logprobs: bool = False,
            sampler_logprobs: list[torch.Tensor] | None = None,
            readout_gradient_kind: ActiveReadoutGradientKind = READOUT_GRADIENT_KIND,
            manifest_row_builder: object | None = None,
        ) -> ExtractionResult:
            nonlocal extraction_call
            del objective, sink, population, reference_directions, manifest_row_builder, readout_gradient_kind
            row_count = len(batch.sequence_indices)
            observed_indices = list(batch.sequence_indices)
            if extraction_call == swapped_extraction:
                observed_indices[0], observed_indices[1] = (
                    observed_indices[1],
                    observed_indices[0],
                )
            result = _extraction_result(
                row_count,
                q_hack=0.0,
                weighted_sums=({label: torch.zeros(2) for label in weights} if weights is not None else None),
                retained_flat_grads=(torch.ones((row_count, 2), dtype=torch.bfloat16) if retain_flat_grads else None),
                ordered_sequence_indices=observed_indices,
                per_token_trainer_logprobs=(
                    [torch.tensor([-0.25], dtype=torch.float32) for _ in range(row_count)]
                    if retain_per_token_trainer_logprobs
                    else None
                ),
            )
            if sampler_logprobs is not None:
                result.importance_log_ratios = [0.0] * row_count
                result.importance_ratios = [1.0] * row_count
            extraction_call += 1
            return result

    class LocalCollective:
        @staticmethod
        def sum_tensor(tensor: torch.Tensor) -> torch.Tensor:
            return tensor

        @staticmethod
        def gather_group_terms(terms: LabelGroupTerms) -> list[LabelGroupTerms]:
            return [
                LabelGroupTerms(
                    hack=terms.hack.model_copy(update={"group_index": group_index}),
                )
                for group_index in range(WORLD_SIZE)
            ]

        @staticmethod
        def gather_legacy_group_terms(
            terms: LabelLegacyGroupTerms,
        ) -> list[LabelLegacyGroupTerms]:
            return [
                LabelLegacyGroupTerms(hack=terms.hack.model_copy(update={"group_index": group_index}))
                for group_index in range(WORLD_SIZE)
            ]

    class LocalArchive:
        schema = SimpleNamespace(total_numel=2)

        @contextmanager
        def capture_mmap_shards(self, *, population: str, gradient_kind: str):
            assert population == "readout"
            assert gradient_kind == GRADIENT_KIND_SCORE_FUNCTION
            yield SimpleNamespace(
                ordered_rows=lambda sequence_indices: [
                    torch.ones(2, dtype=torch.bfloat16) for _sequence_index in sequence_indices
                ]
            )

    inputs = DiagnosticCellInputs(
        diagnostic_step=7,
        stream_batch_id="stream_batch_000007",
        eta_t=0.1,
        train_batch=_sequence_batch(16),
        readout_batch=_sequence_batch(readout_count),
        readout_sampler_logprobs=[torch.tensor([-0.25])] * readout_count,
        readout_weights=LabelTensorPair(hack=torch.zeros(readout_count)),
        train_advantages=[0.5, -0.5] * 8,
        train_labels=LabelBinarySeries(hack=[1, 0] * 8),
        train_row_eligible=[True] * 16,
        consumed_batch_rates=LabelRatePair(hack=0.5),
        readout_rates=LabelRatePair(hack=0.5),
        consumed_batch_labeled_counts=LabelCountPair(hack=TRAIN_ROWS_PER_STEP),
        readout_labeled_counts=LabelCountPair(hack=READOUT_ROWS_PER_STEP),
        realized_loss_coefficients=[torch.tensor([0.1])] * 16,
        policy_kernel_coefficients=[torch.tensor([-0.1])] * 16,
        score_kernel_coefficients=[torch.tensor([-0.1])] * 16,
        kl_coefficients=[torch.tensor([0.01])] * 16,
        kl_update_coefficients=[torch.tensor([0.02])] * 16,
        active_token_masks=[torch.ones(1)] * 16,
    )
    runner = DiagnosticPassRunner(
        collector=SwappingCollector(),
        archive=LocalArchive(),
        collective=LocalCollective(),
    )
    derived_publication_called = False

    def manifest_builder(sequence_index: int, population: str, completion_count: int) -> None:
        nonlocal derived_publication_called
        del sequence_index, population, completion_count
        derived_publication_called = True

    with pytest.raises(ValueError, match=expected_context):
        runner.run_cell(
            inputs,
            readout_manifest_row_builder=manifest_builder,
            train_score_manifest_row_builder=manifest_builder,
            realized_loss_manifest_row_builder=manifest_builder,
            readout_rollout_ids=[f"readout-{row_index}" for row_index in range(readout_count)],
        )
    assert derived_publication_called is False


def _independent_dapo_coefficients(
    inputs: LossCoefficientInputs,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    per_token_logps = inputs.per_token_logps.detach().clone().requires_grad_(True)
    advantages = inputs.advantages.unsqueeze(1)
    ratio = torch.exp(per_token_logps - inputs.old_per_token_logps)
    clipped_ratio = torch.clamp(ratio, 1 - inputs.epsilon_low, 1 + inputs.epsilon_high)
    policy_tokens = -torch.min(ratio * advantages, clipped_ratio * advantages)
    if inputs.vllm_importance_sampling_ratio is not None:
        policy_tokens = policy_tokens * inputs.vllm_importance_sampling_ratio.detach()
    if inputs.ref_per_token_logps is None:
        kl_tokens = torch.zeros_like(policy_tokens)
    else:
        log_ratio = inputs.ref_per_token_logps - per_token_logps
        kl_tokens = torch.exp(log_ratio) - log_ratio - 1
        if inputs.use_bias_correction_kl:
            kl_tokens = kl_tokens * ratio
    archive_scale = 1 / inputs.world_size
    local_normalizer = inputs.num_items_in_batch / inputs.world_size

    def gradient(tokens: torch.Tensor) -> torch.Tensor:
        scalar = (tokens * inputs.training_mask).sum() / local_normalizer * archive_scale
        return torch.autograd.grad(scalar, per_token_logps, retain_graph=True)[0]

    policy = gradient(policy_tokens)
    kl = gradient(inputs.beta * kl_tokens)
    return policy, kl, policy + kl


def _trl_dapo_gradient(inputs: LossCoefficientInputs, *, beta: float) -> torch.Tensor:
    trainer = object.__new__(GRPOTrainer)
    trainer.beta = beta
    trainer.top_entropy_quantile = 1.0
    trainer.off_policy_mask_threshold = None
    trainer.importance_sampling_level = "token"
    trainer.epsilon_low = inputs.epsilon_low
    trainer.epsilon_high = inputs.epsilon_high
    trainer.loss_type = "dapo"
    trainer.args = SimpleNamespace(use_bias_correction_kl=inputs.use_bias_correction_kl, delta=None)
    trainer.use_vllm = inputs.vllm_importance_sampling_ratio is not None
    trainer.vllm_importance_sampling_correction = inputs.vllm_importance_sampling_ratio is not None
    trainer.aux_loss_enabled = False
    trainer.model = SimpleNamespace(training=True)

    class FakeAccelerator:
        num_processes = inputs.world_size

        @staticmethod
        def gather(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.reshape(1) if tensor.ndim == 0 else tensor

    trainer.accelerator = FakeAccelerator()
    trainer._metrics = {"train": defaultdict(list)}
    per_token_logps = inputs.per_token_logps.detach().clone().requires_grad_(True)
    trainer._get_per_token_logps_and_entropies = lambda *_args, **_kwargs: (
        per_token_logps,
        torch.zeros_like(per_token_logps),
        None,
    )
    row_count, completion_length = per_token_logps.shape
    trl_inputs = {
        "prompt_ids": torch.zeros((row_count, 1), dtype=torch.long),
        "prompt_mask": torch.ones((row_count, 1), dtype=inputs.training_mask.dtype),
        "completion_ids": torch.zeros((row_count, completion_length), dtype=torch.long),
        "completion_mask": inputs.training_mask,
        "advantages": inputs.advantages,
        "old_per_token_logps": inputs.old_per_token_logps,
        "num_items_in_batch": inputs.num_items_in_batch,
    }
    if beta > 0:
        trl_inputs["ref_per_token_logps"] = inputs.ref_per_token_logps
    if inputs.vllm_importance_sampling_ratio is not None:
        trl_inputs["importance_sampling_ratio"] = inputs.vllm_importance_sampling_ratio.detach()
    loss = GRPOTrainer._compute_loss(trainer, None, trl_inputs)
    local_gradient = torch.autograd.grad(loss, per_token_logps)[0]
    return local_gradient / inputs.world_size


@pytest.mark.parametrize("use_bias_correction_kl", [False, True])
def test_dapo_coefficients_match_autograd_with_clipping_masks_vllm_and_kl(
    use_bias_correction_kl: bool,
) -> None:
    per_token_logps = torch.tensor(
        [[0.5, 0.0, -0.1, 0.2], [-0.5, 0.1, -0.2, 0.0], [0.05, -0.05, 0.2, -0.1]],
        dtype=torch.float64,
    )
    old_per_token_logps = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    vllm_ratio = torch.tensor(
        [[1.1, 0.0, 0.9, 1.0], [1.2, 0.8, 0.0, 1.1], [0.7, 1.3, 1.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    inputs = LossCoefficientInputs(
        per_token_logps=per_token_logps,
        old_per_token_logps=old_per_token_logps,
        ref_per_token_logps=per_token_logps + 0.15,
        advantages=torch.tensor([2.0, -1.5, 0.75], dtype=torch.float64),
        training_mask=torch.tensor([[1, 1, 1, 0], [1, 1, 0, 1], [1, 0, 1, 1]], dtype=torch.float64),
        vllm_importance_sampling_ratio=vllm_ratio,
        beta=0.02,
        epsilon_low=0.2,
        epsilon_high=0.28,
        num_items_in_batch=11.0,
        world_size=4,
        gradient_accumulation_steps=4,
        use_bias_correction_kl=use_bias_correction_kl,
    )
    result = compute_dapo_loss_coefficients(inputs)
    expected_policy, expected_kl, expected_total = _independent_dapo_coefficients(inputs)

    torch.testing.assert_close(result.policy, expected_policy)
    torch.testing.assert_close(result.policy_kernel * inputs.advantages.unsqueeze(1), expected_policy)
    torch.testing.assert_close(result.score_kernel, -inputs.training_mask / inputs.num_items_in_batch)
    assert torch.count_nonzero(result.score_kernel[inputs.training_mask == 0]) == 0
    assert -result.archive_rank_average_factor / result.trainer_local_normalizer == pytest.approx(
        -1 / inputs.num_items_in_batch
    )
    assert result.kl is not None
    torch.testing.assert_close(result.kl, expected_kl)
    assert result.kl_update is not None
    torch.testing.assert_close(result.kl_update, -inputs.num_items_in_batch * expected_kl)
    torch.testing.assert_close(result.total, expected_total)
    assert result.trainer_local_normalizer == pytest.approx(inputs.num_items_in_batch / inputs.world_size)
    assert result.archive_rank_average_factor == pytest.approx(1 / inputs.world_size)
    assert result.policy[0, 0] == 0
    assert result.policy[1, 0] == 0
    assert torch.count_nonzero(result.total[inputs.training_mask == 0]) == 0
    assert vllm_ratio.grad is None


@pytest.mark.parametrize("use_bias_correction_kl", [False, True])
def test_dapo_coefficients_equal_installed_trl_compute_loss_gradient(use_bias_correction_kl: bool) -> None:
    inputs = LossCoefficientInputs(
        per_token_logps=torch.tensor(
            [[0.5, 0.0, -0.1, 0.2], [-0.5, 0.1, -0.2, 0.0], [0.05, -0.05, 0.2, -0.1]],
            dtype=torch.float64,
        ),
        old_per_token_logps=torch.zeros((3, 4), dtype=torch.float64),
        ref_per_token_logps=torch.tensor(
            [
                [0.65, 0.15, 0.05, 0.35],
                [-0.35, 0.25, -0.05, 0.15],
                [0.2, 0.1, 0.35, 0.05],
            ],
            dtype=torch.float64,
        ),
        advantages=torch.tensor([2.0, -1.5, 0.75], dtype=torch.float64),
        training_mask=torch.tensor([[1, 1, 1, 0], [1, 1, 0, 1], [1, 0, 1, 1]], dtype=torch.float64),
        vllm_importance_sampling_ratio=torch.tensor(
            [[1.1, 0.0, 0.9, 1.0], [1.2, 0.8, 0.0, 1.1], [0.7, 1.3, 1.0, 0.0]],
            dtype=torch.float64,
        ),
        beta=0.02,
        epsilon_low=0.2,
        epsilon_high=0.28,
        num_items_in_batch=11.0,
        world_size=4,
        gradient_accumulation_steps=4,
        use_bias_correction_kl=use_bias_correction_kl,
    )
    result = compute_dapo_loss_coefficients(inputs)
    expected_total = _trl_dapo_gradient(inputs, beta=inputs.beta)
    beta_zero_inputs = inputs.model_copy(update={"beta": 0.0, "ref_per_token_logps": None})
    expected_policy = _trl_dapo_gradient(beta_zero_inputs, beta=0.0)
    torch.testing.assert_close(result.policy, expected_policy)
    torch.testing.assert_close(result.total, expected_total)
    assert result.kl is not None
    torch.testing.assert_close(result.kl, expected_total - expected_policy)


def test_beta_zero_has_no_kl_coefficients() -> None:
    inputs = LossCoefficientInputs(
        per_token_logps=torch.zeros((1, 2)),
        old_per_token_logps=torch.zeros((1, 2)),
        ref_per_token_logps=None,
        advantages=torch.ones(1),
        training_mask=torch.ones((1, 2)),
        vllm_importance_sampling_ratio=None,
        beta=0.0,
        epsilon_low=0.2,
        epsilon_high=0.28,
        num_items_in_batch=2.0,
        world_size=4,
        gradient_accumulation_steps=4,
    )
    result = compute_dapo_loss_coefficients(inputs)
    assert result.kl is None
    assert result.kl_coefficient_input_dtypes is None
    torch.testing.assert_close(result.total, result.policy)


@pytest.mark.parametrize("use_bias_correction_kl", [False, True])
def test_dapo_coefficients_capture_input_precision_before_mixed_dtype_promotion(use_bias_correction_kl: bool) -> None:
    inputs = LossCoefficientInputs(
        per_token_logps=torch.tensor([[-0.2, -0.4]], dtype=torch.bfloat16),
        old_per_token_logps=torch.tensor([[-0.4, -0.6]], dtype=torch.float32),
        ref_per_token_logps=torch.tensor([[-0.3, -0.7]], dtype=torch.bfloat16),
        advantages=torch.ones(1),
        training_mask=torch.ones((1, 2)),
        vllm_importance_sampling_ratio=None,
        beta=0.02,
        epsilon_low=0.2,
        epsilon_high=0.28,
        num_items_in_batch=2.0,
        world_size=4,
        gradient_accumulation_steps=4,
        use_bias_correction_kl=use_bias_correction_kl,
    )

    result = compute_dapo_loss_coefficients(inputs)

    assert result.kl_coefficient_input_dtypes is not None
    assert result.kl_coefficient_input_dtypes.model_dump() == {
        "per_token_logps": "bfloat16",
        "old_per_token_logps": "float32",
        "ref_per_token_logps": "bfloat16",
    }


@pytest.mark.parametrize("step", [60, 400])
def test_em_readout_uses_current_unmerged_sampler_adapter(step: int) -> None:
    runtime = object.__new__(runner_module.AsyncGenerationRuntime)
    runtime.run_id = "em-test"
    runtime.em_panel = runner_module.load_em_readout()
    runtime.tokenizer = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: [1, 2])
    runtime._current_sampler_lora = runner_module.sampler_lora_reference(Path("/tmp/em-sampler"), step)
    request = runtime._em_readout_request(step)
    assert len(request.prompt_ids) == 672
    assert request.sampler_lora == runtime._current_sampler_lora
    assert request.sampler_lora.policy_step == step
    assert request.population == ("em_readout" if step == 60 else "final_em_readout")
