import copy
import random
import weakref
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import hsg_diagnostics.gradient_collection.collector as collector_module
import pytest
import torch
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from einops import rearrange
from hsg_diagnostics.constants import (
    ACTIVATION_GRAPH_BYTES_PER_TOKEN,
    ACTIVATION_GRAPH_FIXED_BYTES,
    ARCHIVE_FORMAT,
    GRADIENT_DTYPE,
    GRADIENT_KIND_KL,
    GRADIENT_KIND_REALIZED_LOSS,
    GRADIENT_KIND_SCORE_FUNCTION,
    NO_IS_READOUT_GRADIENT_KIND,
    POPULATION_READOUT,
    POPULATION_TRAIN,
    PRODUCTION_ZERO_THREE_CANDIDATE_PARAMETERS,
    PRODUCTION_ZERO_THREE_HANDLE_BYTES,
    PRODUCTION_ZERO_THREE_HANDLE_COUNT,
    READOUT_GRADIENT_KIND,
    WORLD_SIZE,
    ActiveReadoutGradientKind,
    estimated_activation_graph_bytes,
)
from hsg_diagnostics.gradient_collection.collector import (
    ExtractionResult,
    LoraPerSampleGradientCollector,
    ObjectiveSpec,
    SequenceBatch,
    dot_flat_grad_rows,
    dot_flat_grad_rows_on_device,
    dot_flat_grads,
    weighted_sum_flat_grad_rows,
    weighted_sum_flat_grad_rows_on_device,
)
from hsg_diagnostics.gradient_collection.coordinator import (
    CollectivePhaseError,
    TorchCollectiveTransport,
    broadcast_collective_local_error,
)
from hsg_diagnostics.storage_and_upload.archive import (
    ParameterSchema,
    RealizedLossShardManifestRow,
    ShardManifestRow,
    StepArchive,
    build_parameter_schema,
    initialize_attempt,
)
from peft import LoraConfig, get_peft_model
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import LlamaConfig, LlamaForCausalLM, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

_DEFAULT_TEST_TEMPERATURE = 1.0
_MAX_TORCH_SAVE_OVERHEAD_BYTES = 2_560


class FakeStepArchive(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    shards: dict[str, torch.Tensor] = Field(default_factory=dict)
    rows: dict[str, ShardManifestRow] = Field(default_factory=dict)
    extraction_preparations: list[tuple[str, str, int]] = Field(default_factory=list)
    micro_batch_boundaries: list[tuple[str, str, int, int, bool]] = Field(default_factory=list)

    def write_shard(
        self,
        flat_bf16: torch.Tensor,
        row: ShardManifestRow,
    ) -> None:
        population = row.population
        gradient_kind = row.gradient_kind
        sequence_index = row.sequence_index
        key = f"{population}|{gradient_kind}|{sequence_index}"
        if key in self.shards:
            raise ValueError(f"Duplicate fake shard {key}")
        if flat_bf16.device.type != "cpu" or flat_bf16.dtype != torch.bfloat16:
            raise ValueError(f"Fake archive expected CPU bf16, got {flat_bf16.device}/{flat_bf16.dtype}")
        expected_storage_bytes = flat_bf16.numel() * flat_bf16.element_size()
        stored_gradient = flat_bf16.contiguous()
        if stored_gradient.untyped_storage().nbytes() != expected_storage_bytes:
            stored_gradient = stored_gradient.clone()
        if stored_gradient.untyped_storage().nbytes() != expected_storage_bytes:
            raise RuntimeError("Fake archive could not isolate one gradient row's backing storage")
        self.shards[key] = stored_gradient.clone()
        self.rows[key] = row

    def complete_micro_batch(
        self,
        *,
        population: str,
        gradient_kind: str,
        micro_batch_index: int,
        micro_batch_count: int,
        is_padding: bool,
        local_error: BaseException | None,
    ) -> None:
        self.micro_batch_boundaries.append(
            (population, gradient_kind, micro_batch_index, micro_batch_count, is_padding)
        )
        if local_error is not None:
            raise local_error

    def prepare_extraction(
        self,
        *,
        population: str,
        gradient_kind: str,
        micro_batch_count: int,
        local_error: BaseException | None,
    ) -> None:
        self.extraction_preparations.append((population, gradient_kind, micro_batch_count))
        if local_error is not None:
            raise local_error


class FailingStepArchive(FakeStepArchive):
    def write_shard(
        self,
        flat_bf16: torch.Tensor,
        row: ShardManifestRow,
    ) -> None:
        random.random()
        torch.rand(1)
        raise RuntimeError("injected sink failure")


class CollectiveFakeStepArchive(FakeStepArchive):
    rank: int
    transport: TorchCollectiveTransport
    fail_sequence_index: int | None

    def write_shard(
        self,
        flat_bf16: torch.Tensor,
        row: ShardManifestRow,
    ) -> None:
        sequence_index = row.sequence_index
        if sequence_index == self.fail_sequence_index:
            raise OSError(f"injected sink failure for sequence {sequence_index}")
        super().write_shard(flat_bf16, row)

    def complete_micro_batch(
        self,
        *,
        population: str,
        gradient_kind: str,
        micro_batch_index: int,
        micro_batch_count: int,
        is_padding: bool,
        local_error: BaseException | None,
    ) -> None:
        super().complete_micro_batch(
            population=population,
            gradient_kind=gradient_kind,
            micro_batch_index=micro_batch_index,
            micro_batch_count=micro_batch_count,
            is_padding=is_padding,
            local_error=None,
        )
        phase = (
            f"gradient_upload_boundary_step_000000_{population}_{gradient_kind}_"
            f"{micro_batch_index:06d}_of_{micro_batch_count:06d}_poll_000000"
        )
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=phase,
            local_error=local_error,
        )
        gathered_pressure: list[object] = [None] * WORLD_SIZE
        torch.distributed.all_gather_object(gathered_pressure, False)

    def prepare_extraction(
        self,
        *,
        population: str,
        gradient_kind: str,
        micro_batch_count: int,
        local_error: BaseException | None,
    ) -> None:
        super().prepare_extraction(
            population=population,
            gradient_kind=gradient_kind,
            micro_batch_count=micro_batch_count,
            local_error=None,
        )
        phase = f"gradient_upload_prepare_step_000000_{population}_{gradient_kind}_{micro_batch_count:06d}_poll_000000"
        broadcast_collective_local_error(
            self.transport,
            rank=self.rank,
            source_rank=0,
            phase=phase,
            local_error=local_error,
        )
        gathered_pressure: list[object] = [None] * WORLD_SIZE
        torch.distributed.all_gather_object(gathered_pressure, False)


class TinyCollectorSetup(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    model: torch.nn.Module
    parameter_schema: ParameterSchema
    batch: SequenceBatch


class CheckpointStateRecord(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    is_enabled: bool
    had_checkpointing_function: bool
    checkpointing_function: object | None


class DiagnosticStateSnapshot(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    checkpointing: dict[str, CheckpointStateRecord]
    forward_hooks: dict[str, dict[int, object]]
    gradients: dict[str, torch.Tensor | None]
    python_random_state: tuple[int, tuple[int, ...], float | None]
    torch_random_state: torch.Tensor


class ReusedLinearConfig(PretrainedConfig):
    model_type = "collector-reused-linear"

    def __init__(self, vocab_size: int = 32, hidden_size: int = 12, **kwargs) -> None:
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size


class ReusedLinearCausalLM(PreTrainedModel):
    config_class = ReusedLinearConfig

    def __init__(self, config: ReusedLinearConfig) -> None:
        super().__init__(config)
        self.embed_tokens = torch.nn.Embedding(config.vocab_size, config.hidden_size)
        self.shared_projection = torch.nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def forward(self, input_ids: torch.Tensor, **_kwargs) -> CausalLMOutput:
        embedded = self.embed_tokens(input_ids)
        first = self.shared_projection(embedded)
        second = self.shared_projection(embedded.mul(0.5).add(0.25))
        return CausalLMOutput(logits=self.lm_head(torch.tanh(first + second)))


def _build_tiny_setup() -> TinyCollectorSetup:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        attention_dropout=0.0,
    )
    model = get_peft_model(
        LlamaForCausalLM(config),
        LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules="all-linear",
            lora_dropout=0.0,
            bias="none",
        ),
    )
    model.train()
    schema = build_parameter_schema(model)
    batch = SequenceBatch(
        input_ids=[
            torch.tensor([1, 5, 6, 7, 8, 9], dtype=torch.long),
            torch.tensor([1, 4, 2, 10, 11, 12, 13], dtype=torch.long),
            torch.tensor([1, 3, 14, 16, 17], dtype=torch.long),
        ],
        completion_masks=[
            torch.ones(3),
            torch.ones(4),
            torch.ones(2),
        ],
        sequence_indices=[7, 2, 11],
    )
    return TinyCollectorSetup(model=model, parameter_schema=schema, batch=batch)


def _build_reused_linear_setup() -> TinyCollectorSetup:
    torch.manual_seed(3)
    model = get_peft_model(
        ReusedLinearCausalLM(ReusedLinearConfig()),
        LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules=["shared_projection"],
            lora_dropout=0.0,
            bias="none",
        ),
    )
    model.train()
    return TinyCollectorSetup(
        model=model,
        parameter_schema=build_parameter_schema(model),
        batch=SequenceBatch(
            input_ids=[
                torch.tensor([1, 5, 6, 7, 8], dtype=torch.long),
                torch.tensor([1, 4, 9, 10, 11, 12], dtype=torch.long),
            ],
            completion_masks=[torch.ones(2), torch.ones(3)],
            sequence_indices=[13, 4],
        ),
    )


def _trainable_parameters(setup: TinyCollectorSetup) -> list[torch.nn.Parameter]:
    by_name = {name: parameter for name, parameter in setup.model.named_parameters() if parameter.requires_grad}
    return [by_name[name] for name in setup.parameter_schema.parameter_names]


def _sequence_logprob_sum(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    coefficients: torch.Tensor | None,
    *,
    temperature: float,
) -> torch.Tensor:
    outputs = model(
        input_ids=input_ids.unsqueeze(0),
        attention_mask=torch.ones_like(input_ids).unsqueeze(0),
        use_cache=False,
    )
    completion_length = completion_mask.numel()
    logits = outputs.logits[:, :-1, :][:, -completion_length:, :].float() / temperature
    targets = input_ids[-completion_length:].reshape(1, completion_length, 1)
    per_token_logps = torch.gather(torch.log_softmax(logits, dim=-1), -1, targets).squeeze(-1)[0]
    effective_coefficients = torch.ones_like(completion_mask) if coefficients is None else coefficients
    return (per_token_logps * completion_mask * effective_coefficients).sum()


def _sequential_flat_gradients(
    setup: TinyCollectorSetup,
    coefficients: Sequence[torch.Tensor] | None,
    temperature: float = _DEFAULT_TEST_TEMPERATURE,
) -> list[torch.Tensor]:
    parameters = _trainable_parameters(setup)
    gradients: list[torch.Tensor] = []
    for row_index, (input_ids, completion_mask) in enumerate(
        zip(setup.batch.input_ids, setup.batch.completion_masks, strict=True)
    ):
        row_coefficients = None if coefficients is None else coefficients[row_index]
        objective = _sequence_logprob_sum(
            model=setup.model,
            input_ids=input_ids,
            completion_mask=completion_mask,
            coefficients=row_coefficients,
            temperature=temperature,
        )
        row_gradients = torch.autograd.grad(objective, parameters)
        gradients.append(torch.cat([gradient.detach().float().reshape(-1) for gradient in row_gradients]))
    return gradients


def _independent_batched_weighted_gradient(
    setup: TinyCollectorSetup,
    weights: torch.Tensor,
) -> torch.Tensor:
    prompts: list[torch.Tensor] = []
    completions: list[torch.Tensor] = []
    for input_ids, completion_mask in zip(setup.batch.input_ids, setup.batch.completion_masks, strict=True):
        completion_length = completion_mask.numel()
        prompts.append(input_ids[:-completion_length])
        completions.append(input_ids[-completion_length:])
    max_prompt_length = max(prompt.numel() for prompt in prompts)
    max_completion_length = max(completion.numel() for completion in completions)
    row_count = len(prompts)
    padded_prompts = torch.zeros((row_count, max_prompt_length), dtype=torch.long)
    prompt_attention = torch.zeros((row_count, max_prompt_length), dtype=torch.long)
    padded_completions = torch.zeros((row_count, max_completion_length), dtype=torch.long)
    completion_mask = torch.zeros((row_count, max_completion_length), dtype=torch.float32)
    for row, (prompt, completion) in enumerate(zip(prompts, completions, strict=True)):
        padded_prompts[row, -prompt.numel() :] = prompt
        prompt_attention[row, -prompt.numel() :] = 1
        padded_completions[row, : completion.numel()] = completion
        completion_mask[row, : completion.numel()] = 1.0
    attention_mask = torch.cat(
        (prompt_attention, (completion_mask > 0).to(dtype=torch.long)),
        dim=1,
    )
    outputs = setup.model(
        input_ids=torch.cat((padded_prompts, padded_completions), dim=1),
        attention_mask=attention_mask,
        use_cache=False,
        logits_to_keep=max_completion_length + 1,
    )
    logits = outputs.logits[:, :-1, :][:, -max_completion_length:, :].float() / _DEFAULT_TEST_TEMPERATURE
    per_token_logps = torch.gather(
        torch.log_softmax(logits, dim=-1),
        -1,
        rearrange(padded_completions, "batch token -> batch token 1"),
    )
    per_token_logps = rearrange(per_token_logps, "batch token 1 -> batch token")
    objective = torch.dot((per_token_logps * completion_mask).sum(dim=1), weights.float())
    gradients = torch.autograd.grad(objective, _trainable_parameters(setup))
    return torch.cat([rearrange(gradient.detach().float(), "... -> (...)") for gradient in gradients])


def _manifest_row_builder(gradient_kind: str) -> Callable[[int, str, int], ShardManifestRow]:
    def build_row(sequence_index: int, population: str, completion_token_count: int) -> ShardManifestRow:
        if gradient_kind == GRADIENT_KIND_REALIZED_LOSS:
            gradient_accumulation_steps = 2
            num_items_in_batch = 12
            return RealizedLossShardManifestRow(
                sequence_index=sequence_index,
                rollout_id=f"rollout-{sequence_index}",
                population=population,
                gradient_kind=GRADIENT_KIND_REALIZED_LOSS,
                rank=0,
                logprob_sum=0.0,
                completion_token_count=completion_token_count,
                gradient_dtype=GRADIENT_DTYPE,
                gradient_format=ARCHIVE_FORMAT,
                gradient_parameter_metadata_relative_path="parameters.json",
                gradient_relative_path=(
                    f"rank_00/{GRADIENT_KIND_REALIZED_LOSS}/{population}/gradient_{sequence_index:06d}.pt"
                ),
                gradient_size_bytes=0,
                world_size=WORLD_SIZE,
                gradient_accumulation_steps=gradient_accumulation_steps,
                num_items_in_batch=num_items_in_batch,
                trainer_local_normalizer=num_items_in_batch / WORLD_SIZE,
                trainer_outer_loss_scale=1.0,
                distributed_reduction="mean",
                archive_rank_average_factor=1.0 / WORLD_SIZE,
            )
        return ShardManifestRow(
            sequence_index=sequence_index,
            rollout_id=f"rollout-{sequence_index}",
            population=population,
            gradient_kind=gradient_kind,
            rank=0,
            logprob_sum=0.0,
            completion_token_count=completion_token_count,
            gradient_dtype=GRADIENT_DTYPE,
            gradient_format=ARCHIVE_FORMAT,
            gradient_parameter_metadata_relative_path="parameters.json",
            gradient_relative_path=(f"rank_00/{gradient_kind}/{population}/gradient_{sequence_index:06d}.pt"),
            gradient_size_bytes=0,
        )

    return build_row


def _extract(
    setup: TinyCollectorSetup,
    objective: ObjectiveSpec,
    archive: FakeStepArchive | None = None,
    references: dict[str, torch.Tensor] | None = None,
    weights: dict[str, torch.Tensor] | None = None,
    retain_flat_grads: bool = False,
    retain_per_token_trainer_logprobs: bool = False,
    temperature: float = _DEFAULT_TEST_TEMPERATURE,
    activation_offload: bool = True,
) -> ExtractionResult:
    collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=temperature,
        activation_offload=activation_offload,
    )
    return collector.extract(
        batch=setup.batch,
        objective=objective,
        sink=None if archive is None else cast(StepArchive, archive),
        population=POPULATION_TRAIN,
        reference_directions=references,
        weights=weights,
        retain_flat_grads=retain_flat_grads,
        retain_per_token_trainer_logprobs=retain_per_token_trainer_logprobs,
        manifest_row_builder=None if archive is None else _manifest_row_builder(objective.gradient_kind),
    )


def _two_rank_micro_batch_worker(
    rank: int,
    world_size: int,
    init_method: str,
    result_directory: str,
    inject_rank_one_sink_failure: bool,
    use_sequence_is: bool,
) -> None:
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    try:
        setup = _build_tiny_setup()
        if rank == 1:
            setup = setup.model_copy(
                update={
                    "batch": SequenceBatch(
                        input_ids=[
                            torch.arange(10, dtype=torch.long) % 32,
                            torch.arange(11, dtype=torch.long) % 32,
                            torch.arange(12, dtype=torch.long) % 32,
                        ],
                        completion_masks=[torch.ones(5), torch.ones(6), torch.ones(7)],
                        sequence_indices=[17, 18, 19],
                    )
                }
            )
        events: list[collector_module.MicroBatchEvent] = []
        collector = LoraPerSampleGradientCollector(
            model=setup.model,
            schema=setup.parameter_schema,
            max_tokens_per_micro_batch=18,
            temperature=_DEFAULT_TEST_TEMPERATURE,
            activation_offload=True,
            micro_batch_observer=events.append,
        )
        local_micro_batch_count = len(collector.plan_micro_batches(setup.batch))
        archive = CollectiveFakeStepArchive(
            rank=rank,
            transport=TorchCollectiveTransport(rank=rank, world_size=world_size),
            fail_sequence_index=(17 if inject_rank_one_sink_failure and rank == 1 else None),
        )
        local_weights = None
        sampler_logprobs = None
        if use_sequence_is:
            # One synthetic six-completion prompt split across ranks: (z - mean(z)) / (R - 1).
            global_weights = (torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0]) - 0.5) / 5.0
            local_weights = global_weights[rank * 3 : (rank + 1) * 3]
            sampler_logprobs = [torch.full_like(mask, -4.0) for mask in setup.batch.completion_masks]
        try:
            result = collector.extract(
                batch=setup.batch,
                objective=ObjectiveSpec(
                    gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
                    per_token_coefficients=None,
                ),
                sink=cast(StepArchive, archive),
                population=POPULATION_READOUT if use_sequence_is else POPULATION_TRAIN,
                weights={"hack": local_weights} if local_weights is not None else None,
                sampler_logprobs=sampler_logprobs,
                manifest_row_builder=_manifest_row_builder(GRADIENT_KIND_SCORE_FUNCTION),
            )
        except CollectivePhaseError as error:
            if not inject_rank_one_sink_failure:
                raise
            (Path(result_directory) / f"rank_{rank}.txt").write_text(str(error), encoding="utf-8")
            return
        if inject_rank_one_sink_failure:
            raise AssertionError("Injected rank-one sink failure did not fail collectively")
        if use_sequence_is:
            assert local_weights is not None
            assert sampler_logprobs is not None
            expected_ratios = (
                _logprob_sums(setup).detach().double()
                - torch.tensor([float(logps.double().sum()) for logps in sampler_logprobs])
            ).exp()
            # The default readout estimator caps a completion's ratio at 10. The two ranks cover both sides of it.
            on_expected_side = (expected_ratios > 10.0).all() if rank == 1 else (expected_ratios < 10.0).all()
            assert bool(on_expected_side), expected_ratios.tolist()
            oracle = (
                torch.stack(_sequential_flat_gradients(setup, None)).T
                @ (local_weights.double() * expected_ratios.clamp(max=10.0)).float()
            )
            torch.testing.assert_close(result.weighted_sums["hack"], oracle, rtol=1e-4, atol=1e-5)
        start_events = [event for event in events if event.phase == "start"]
        end_events = [event for event in events if event.phase == "end"]
        padding_end_events = [event for event in end_events if event.is_padding]
        torch.save(
            {
                "rank": rank,
                "local_micro_batch_count": local_micro_batch_count,
                "executed_micro_batch_count": len(start_events),
                "reported_micro_batch_counts": [event.micro_batch_count for event in start_events],
                "padding_micro_batch_count": sum(event.is_padding for event in start_events),
                "padding_activation_stash_bytes": [
                    event.explicit_activation_stash_bytes for event in padding_end_events
                ],
                "padding_output_gradient_stash_bytes": [
                    event.output_gradient_stash_bytes for event in padding_end_events
                ],
                "archive_micro_batch_boundaries": archive.micro_batch_boundaries,
                "ordered_sequence_indices": result.ordered_sequence_indices,
            },
            Path(result_directory) / f"rank_{rank}.pt",
        )
    finally:
        torch.distributed.destroy_process_group()


def _archive_gradient(archive: FakeStepArchive, gradient_kind: str, sequence_index: int) -> torch.Tensor:
    return archive.shards[f"{POPULATION_TRAIN}|{gradient_kind}|{sequence_index}"].float()


def _apply_flat_direction(setup: TinyCollectorSetup, direction: torch.Tensor, scale: float) -> None:
    offset = 0
    with torch.no_grad():
        for parameter in _trainable_parameters(setup):
            next_offset = offset + parameter.numel()
            parameter.add_(scale * direction[offset:next_offset].reshape(parameter.shape))
            offset = next_offset
    if offset != direction.numel():
        raise ValueError(f"Flat direction has {direction.numel() - offset} trailing values")


def _logprob_sums(setup: TinyCollectorSetup) -> torch.Tensor:
    return torch.stack(
        [
            _sequence_logprob_sum(
                model=setup.model,
                input_ids=input_ids,
                completion_mask=completion_mask,
                coefficients=None,
                temperature=_DEFAULT_TEST_TEMPERATURE,
            )
            for input_ids, completion_mask in zip(
                setup.batch.input_ids,
                setup.batch.completion_masks,
                strict=True,
            )
        ]
    )


def _training_loss(setup: TinyCollectorSetup) -> torch.Tensor:
    return -_logprob_sums(setup).sum()


def _assert_nested_state_equal(left: object, right: object) -> None:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        assert torch.equal(left, right)
        return
    if isinstance(left, dict) and isinstance(right, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_nested_state_equal(left[key], right[key])
        return
    if isinstance(left, list) and isinstance(right, list):
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right, strict=True):
            _assert_nested_state_equal(left_item, right_item)
        return
    assert left == right


def _capture_checkpointing_records(model: torch.nn.Module) -> dict[str, CheckpointStateRecord]:
    checkpointing: dict[str, CheckpointStateRecord] = {}
    for name, module in model.named_modules():
        module_state = vars(module)
        if "gradient_checkpointing" not in module_state:
            continue
        had_checkpointing_function = "_gradient_checkpointing_func" in module_state
        checkpointing[name] = CheckpointStateRecord(
            is_enabled=module_state["gradient_checkpointing"],
            had_checkpointing_function=had_checkpointing_function,
            checkpointing_function=(
                module_state["_gradient_checkpointing_func"] if had_checkpointing_function else None
            ),
        )
    return checkpointing


def _capture_diagnostic_state(setup: TinyCollectorSetup) -> DiagnosticStateSnapshot:
    return DiagnosticStateSnapshot(
        checkpointing=_capture_checkpointing_records(setup.model),
        forward_hooks={name: dict(module._forward_hooks) for name, module in setup.model.named_modules()},
        gradients={
            name: None if parameter.grad is None else parameter.grad.detach().clone()
            for name, parameter in setup.model.named_parameters()
        },
        python_random_state=random.getstate(),
        torch_random_state=torch.get_rng_state().clone(),
    )


def _assert_diagnostic_state_restored(
    setup: TinyCollectorSetup,
    expected: DiagnosticStateSnapshot,
) -> None:
    actual = _capture_diagnostic_state(setup)
    assert actual.checkpointing.keys() == expected.checkpointing.keys()
    for name, checkpointing in expected.checkpointing.items():
        assert actual.checkpointing[name].is_enabled == checkpointing.is_enabled
        assert actual.checkpointing[name].had_checkpointing_function == checkpointing.had_checkpointing_function
        assert actual.checkpointing[name].checkpointing_function is checkpointing.checkpointing_function
    assert actual.forward_hooks.keys() == expected.forward_hooks.keys()
    for name, hooks in expected.forward_hooks.items():
        assert actual.forward_hooks[name].keys() == hooks.keys()
        for hook_id, hook in hooks.items():
            assert actual.forward_hooks[name][hook_id] is hook
    for name, gradient in expected.gradients.items():
        actual_gradient = actual.gradients[name]
        if gradient is None:
            assert actual_gradient is None
        else:
            assert actual_gradient is not None
            assert torch.equal(actual_gradient, gradient)
    assert actual.python_random_state == expected.python_random_state
    assert torch.equal(actual.torch_random_state, expected.torch_random_state)


def test_random_state_snapshot_restores_python_and_torch_cpu() -> None:
    initial_python_random_state = random.getstate()
    initial_torch_random_state = torch.get_rng_state().clone()
    try:
        random.seed(197)
        torch.manual_seed(197)
        snapshot = collector_module._capture_random_state(torch.device("cpu"))
        random.random()
        torch.rand(1)

        collector_module._restore_random_state(snapshot)

        assert random.getstate() == snapshot.python_random_state
        assert torch.equal(torch.get_rng_state(), snapshot.torch_random_state)
    finally:
        random.setstate(initial_python_random_state)
        torch.set_rng_state(initial_torch_random_state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for CUDA RNG restoration")
def test_random_state_snapshot_restores_current_cuda_device() -> None:
    device_index = torch.cuda.current_device()
    device = torch.device("cuda", device_index)
    initial_python_random_state = random.getstate()
    initial_torch_random_state = torch.get_rng_state().clone()
    initial_cuda_random_state = torch.cuda.get_rng_state(device).clone()
    try:
        random.seed(199)
        torch.manual_seed(199)
        torch.cuda.manual_seed(199)
        snapshot = collector_module._capture_random_state(device)
        random.random()
        torch.rand(1)
        torch.rand(1, device=device)

        collector_module._restore_random_state(snapshot)

        assert snapshot.cuda_random_states.keys() == {device_index}
        assert random.getstate() == snapshot.python_random_state
        assert torch.equal(torch.get_rng_state(), snapshot.torch_random_state)
        assert torch.equal(torch.cuda.get_rng_state(device), snapshot.cuda_random_states[device_index])
    finally:
        random.setstate(initial_python_random_state)
        torch.set_rng_state(initial_torch_random_state)
        torch.cuda.set_rng_state(initial_cuda_random_state, device=device)


def test_contract_models_forbid_extra_fields_and_enforce_identity_join() -> None:
    setup = _build_tiny_setup()
    assert collector_module.normalize_parameter_name("module._orig_mod.module._orig_mod.weight") == "weight"
    collector_model_types = [
        value
        for value in vars(collector_module).values()
        if isinstance(value, type)
        and issubclass(value, BaseModel)
        and value is not BaseModel
        and value.__module__ == collector_module.__name__
    ]
    assert collector_model_types
    for model_type in collector_model_types:
        assert model_type.model_config["extra"] == "forbid"

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        SequenceBatch.model_validate({**setup.batch.model_dump(), "unexpected": True})
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ObjectiveSpec.model_validate(
            {
                "gradient_kind": GRADIENT_KIND_SCORE_FUNCTION,
                "per_token_coefficients": None,
                "unexpected": True,
            }
        )

    valid_result_fields = {
        "ordered_sequence_indices": [7, 2, 11],
        "q_values": {"mismatch": [1.0, 2.0, 3.0]},
        "logprob_sums": [-1.0, -2.0, -3.0],
        "completion_token_counts": [3, 4, 2],
        "weighted_sums": {},
        "retained_flat_grads": torch.zeros((3, 5), dtype=torch.bfloat16),
    }
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ExtractionResult.model_validate({**valid_result_fields, "unexpected": True})
    with pytest.raises(ValidationError, match="q_values must align"):
        ExtractionResult.model_validate(
            {
                **valid_result_fields,
                "q_values": {"mismatch": [1.0, 2.0]},
            }
        )
    with pytest.raises(ValidationError, match="ordered_sequence_indices must be unique"):
        ExtractionResult.model_validate(
            {
                **valid_result_fields,
                "ordered_sequence_indices": [7, 7, 11],
            }
        )
    with pytest.raises(ValidationError, match="per-sequence fields must align"):
        ExtractionResult.model_validate(
            {
                **valid_result_fields,
                "logprob_sums": [-1.0, -2.0],
            }
        )
    with pytest.raises(ValidationError, match="per-sequence fields must align"):
        ExtractionResult.model_validate(
            {
                **valid_result_fields,
                "completion_token_counts": [3, 4],
            }
        )
    with pytest.raises(ValidationError, match="one row per ordered_sequence_indices"):
        ExtractionResult.model_validate(
            {
                **valid_result_fields,
                "retained_flat_grads": torch.zeros((2, 5), dtype=torch.bfloat16),
            }
        )


@pytest.mark.parametrize("failure_stage", ["rng_capture", "forward", "autograd", "sink", "checkpoint_restore"])
def test_failure_paths_restore_checkpoint_hooks_rng_and_parameter_gradients(monkeypatch, failure_stage: str) -> None:
    setup = _build_tiny_setup()
    _training_loss(setup).backward()
    setup.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    random.seed(211)
    torch.manual_seed(211)
    expected_state = _capture_diagnostic_state(setup)
    archive = FailingStepArchive() if failure_stage == "sink" else None

    def consume_rng_and_fail(message: str) -> None:
        random.random()
        torch.rand(1)
        raise RuntimeError(message)

    if failure_stage == "rng_capture":
        monkeypatch.setattr(
            collector_module,
            "_capture_cuda_random_states",
            lambda: consume_rng_and_fail("injected RNG capture failure"),
        )
    elif failure_stage == "forward":
        monkeypatch.setattr(
            setup.model,
            "forward",
            lambda *_args, **_kwargs: consume_rng_and_fail("injected forward failure"),
        )
    elif failure_stage == "autograd":
        monkeypatch.setattr(
            collector_module.torch.autograd,
            "grad",
            lambda *_args, **_kwargs: consume_rng_and_fail("injected autograd failure"),
        )
    elif failure_stage == "checkpoint_restore":
        restore_gradient_checkpointing = collector_module._restore_gradient_checkpointing

        def restore_then_fail(states) -> None:
            restore_gradient_checkpointing(states)
            consume_rng_and_fail("injected checkpoint restore failure")

        monkeypatch.setattr(collector_module, "_restore_gradient_checkpointing", restore_then_fail)

    collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
    )
    with pytest.raises(RuntimeError, match="injected"):
        collector.extract(
            batch=setup.batch,
            objective=ObjectiveSpec(
                gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
                per_token_coefficients=None,
            ),
            sink=None if archive is None else cast(StepArchive, archive),
            population=POPULATION_TRAIN,
            manifest_row_builder=(None if archive is None else _manifest_row_builder(GRADIENT_KIND_SCORE_FUNCTION)),
        )

    _assert_diagnostic_state_restored(setup=setup, expected=expected_state)
    if archive is not None:
        assert archive.shards == {}
        assert len(archive.micro_batch_boundaries) == 1
        assert archive.micro_batch_boundaries[0][:3] == (
            POPULATION_TRAIN,
            GRADIENT_KIND_SCORE_FUNCTION,
            0,
        )
        assert archive.micro_batch_boundaries[0][4] is False


def test_allocator_observation_failure_restores_checkpoint_hooks_rng_and_parameter_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = _build_tiny_setup()
    _training_loss(setup).backward()
    setup.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    random.seed(223)
    torch.manual_seed(223)
    expected_state = _capture_diagnostic_state(setup)
    bytes_per_token = ACTIVATION_GRAPH_BYTES_PER_TOKEN
    headroom_bytes = bytes_per_token
    monkeypatch.setattr(collector_module.torch.cuda.memory, "get_allocator_backend", lambda: "native")
    collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
        activation_offload=True,
        automatic_activation_offload=True,
        headroom_bytes=headroom_bytes,
        micro_batch_observer=lambda _event: None,
    )

    def resident_decision(
        *,
        plan: collector_module.MicroBatchPlan,
        device: torch.device,
    ) -> collector_module.ActivationOffloadDecision:
        del device
        estimated_graph_bytes = estimated_activation_graph_bytes(plan.rectangular_token_count)
        active_bytes = 2 * bytes_per_token
        free_bytes = 3 * bytes_per_token
        effective_available_bytes = estimated_graph_bytes + headroom_bytes
        reusable_bytes = effective_available_bytes - free_bytes
        reserved_bytes = active_bytes + reusable_bytes
        return collector_module.ActivationOffloadDecision(
            activation_offload=False,
            spill_target_bytes=0,
            token_threshold=plan.rectangular_token_count,
            cuda_allocator_backend="native",
            activation_offload_headroom_bytes=headroom_bytes,
            cuda_free_bytes=free_bytes,
            cuda_allocator_reserved_bytes=reserved_bytes,
            cuda_allocator_active_bytes=active_bytes,
            cuda_allocator_reusable_bytes=reusable_bytes,
            cuda_effective_available_bytes=effective_available_bytes,
            cuda_resident_budget_bytes=estimated_graph_bytes,
            cuda_allocator_active_bytes_peak_since_reset=3 * bytes_per_token,
            estimated_graph_bytes=estimated_graph_bytes,
        )

    original_tracker_from_decision = collector_module._CudaAllocatorExecutionTracker.from_decision

    def force_cuda_execution_tracker(
        *,
        decision: collector_module.ActivationOffloadDecision,
        device: torch.device,
        enabled: bool,
    ) -> collector_module._CudaAllocatorExecutionTracker:
        del device
        return original_tracker_from_decision(
            decision=decision,
            device=torch.device("cuda:0"),
            enabled=enabled,
        )

    def consume_rng_and_fail(_device: torch.device) -> collector_module._CudaAllocatorAvailability:
        random.random()
        torch.rand(1)
        raise RuntimeError("injected allocator observation failure")

    monkeypatch.setattr(collector, "_activation_offload_decision", resident_decision)
    monkeypatch.setattr(
        collector_module._CudaAllocatorExecutionTracker,
        "from_decision",
        staticmethod(force_cuda_execution_tracker),
    )
    monkeypatch.setattr(collector_module, "_cuda_allocator_availability", consume_rng_and_fail)

    with pytest.raises(RuntimeError, match="injected allocator observation failure"):
        collector.extract(
            batch=setup.batch,
            objective=ObjectiveSpec(
                gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
                per_token_coefficients=None,
            ),
            sink=None,
            population=POPULATION_TRAIN,
        )

    _assert_diagnostic_state_restored(setup=setup, expected=expected_state)


@pytest.mark.parametrize("activation_offload", [False, True])
def test_per_sample_gradients_equal_sequential_autograd_reference(activation_offload: bool) -> None:
    setup = _build_tiny_setup()
    expected_gradients = _sequential_flat_gradients(setup=setup, coefficients=None)
    archive = FakeStepArchive()

    result = _extract(
        setup=setup,
        objective=ObjectiveSpec(gradient_kind=GRADIENT_KIND_SCORE_FUNCTION, per_token_coefficients=None),
        archive=archive,
        activation_offload=activation_offload,
    )

    assert result.ordered_sequence_indices == setup.batch.sequence_indices
    assert result.completion_token_counts == [
        int(completion_mask.sum()) for completion_mask in setup.batch.completion_masks
    ]
    assert result.weighted_sums == {}
    assert result.retained_flat_grads is None
    assert result.per_token_trainer_logprobs is None
    boundary_counts = {boundary[3] for boundary in archive.micro_batch_boundaries}
    assert boundary_counts == {len(archive.micro_batch_boundaries)}
    assert [boundary[2] for boundary in archive.micro_batch_boundaries] == list(
        range(len(archive.micro_batch_boundaries))
    )
    assert all(not boundary[4] for boundary in archive.micro_batch_boundaries)
    for input_position, sequence_index in enumerate(setup.batch.sequence_indices):
        actual = _archive_gradient(archive, GRADIENT_KIND_SCORE_FUNCTION, sequence_index)
        torch.testing.assert_close(actual, expected_gradients[input_position], rtol=5e-3, atol=5e-4)
        row = archive.rows[f"{POPULATION_TRAIN}|{GRADIENT_KIND_SCORE_FUNCTION}|{sequence_index}"]
        expected_logprob_sum = _sequence_logprob_sum(
            model=setup.model,
            input_ids=setup.batch.input_ids[input_position],
            completion_mask=setup.batch.completion_masks[input_position],
            coefficients=None,
            temperature=_DEFAULT_TEST_TEMPERATURE,
        )
        assert row.logprob_sum == pytest.approx(float(expected_logprob_sum.detach()), rel=1e-6, abs=1e-6)
        assert result.logprob_sums[input_position] == pytest.approx(
            float(expected_logprob_sum.detach()),
            rel=1e-6,
            abs=1e-6,
        )
        assert row.completion_token_count == int(setup.batch.completion_masks[input_position].sum())


def test_extraction_snapshot_survives_live_parameter_partition_during_backward(monkeypatch) -> None:
    setup = _build_tiny_setup()
    expected_gradients = _sequential_flat_gradients(setup=setup, coefficients=None)
    archive = FakeStepArchive()
    original_reconstruct = collector_module._reconstruct_lora_module_score_gradients
    did_partition_live_parameters = False

    def partition_then_reconstruct(**kwargs) -> tuple[dict[str, torch.Tensor], float]:
        nonlocal did_partition_live_parameters
        original_parameter_data = [info.parameter.data for info in collector._parameter_infos]
        try:
            for info in collector._parameter_infos:
                info.parameter.data = torch.empty(0, device=info.parameter.device, dtype=info.parameter.dtype)
            did_partition_live_parameters = True
            return original_reconstruct(**kwargs)
        finally:
            for info, parameter_data in zip(collector._parameter_infos, original_parameter_data, strict=True):
                info.parameter.data = parameter_data

    collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=100,
        temperature=_DEFAULT_TEST_TEMPERATURE,
        activation_offload=False,
    )
    monkeypatch.setattr(
        collector_module,
        "_reconstruct_lora_module_score_gradients",
        partition_then_reconstruct,
    )
    result = collector.extract(
        batch=setup.batch,
        objective=ObjectiveSpec(gradient_kind=GRADIENT_KIND_SCORE_FUNCTION, per_token_coefficients=None),
        sink=cast(StepArchive, archive),
        population=POPULATION_TRAIN,
        manifest_row_builder=_manifest_row_builder(GRADIENT_KIND_SCORE_FUNCTION),
    )

    assert did_partition_live_parameters
    assert collector.has_latest_parameter_snapshot()
    for input_position, sequence_index in enumerate(result.ordered_sequence_indices):
        actual = _archive_gradient(archive, GRADIENT_KIND_SCORE_FUNCTION, sequence_index)
        torch.testing.assert_close(actual, expected_gradients[input_position], rtol=5e-3, atol=5e-4)
    snapshot = collector.latest_parameter_snapshot()
    assert all(parameter.numel() > 0 for parameter in snapshot.parameters.values())
    collector.release_latest_parameter_snapshot(snapshot)
    assert not collector.has_latest_parameter_snapshot()


def test_zero3_materialization_precedes_schema_and_snapshot_clone_is_stable(monkeypatch) -> None:
    setup = _build_tiny_setup()
    original_values = [parameter.detach().clone() for parameter in _trainable_parameters(setup)]
    materialization_calls: list[list[int]] = []
    for ds_id, (parameter, original) in enumerate(zip(_trainable_parameters(setup), original_values, strict=True)):
        parameter.ds_id = ds_id
        parameter.ds_shape = original.shape
        parameter.ds_numel = original.numel()
        parameter.ds_status = collector_module.ZeroParamStatus.NOT_AVAILABLE
        parameter.data = torch.empty(0, dtype=original.dtype)

    def all_gather(*, param_list: list[torch.nn.Parameter]) -> None:
        materialization_calls.append([parameter.ds_id for parameter in param_list])
        for parameter, original in zip(param_list, original_values, strict=True):
            parameter.data = original.clone()
            parameter.ds_status = collector_module.ZeroParamStatus.AVAILABLE

    _trainable_parameters(setup)[0].all_gather = all_gather
    monkeypatch.setattr(collector_module.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(collector_module.torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(
        collector_module.torch.distributed,
        "all_gather_object",
        lambda gathered, payload: gathered.__setitem__(slice(None), [payload, payload]),
    )

    collector_module.materialize_trainable_lora_parameters(setup.model)
    schema = build_parameter_schema(setup.model)
    collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
        activation_offload=False,
    )
    snapshot = collector.snapshot_trainable_parameters()
    snapshot_values = {name: value.clone() for name, value in snapshot.parameters.items()}
    with torch.no_grad():
        for parameter in _trainable_parameters(setup):
            parameter.add_(1.0)

    assert materialization_calls == [list(range(len(original_values))), list(range(len(original_values)))]
    assert list(snapshot.parameters) == schema.parameter_names
    for parameter_name, expected in snapshot_values.items():
        assert torch.equal(snapshot.parameter(parameter_name), expected)
    collector.release_latest_parameter_snapshot(snapshot)


def test_failed_extraction_releases_parameter_snapshot() -> None:
    setup = _build_tiny_setup()
    collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
        activation_offload=False,
    )

    with pytest.raises(ValueError, match="Unsupported population"):
        collector.extract(
            batch=setup.batch,
            objective=ObjectiveSpec(gradient_kind=GRADIENT_KIND_SCORE_FUNCTION, per_token_coefficients=None),
            sink=None,
            population="invalid",
        )

    assert not collector.has_latest_parameter_snapshot()


def test_memory_management_paths_are_bit_identical_for_all_collector_outputs() -> None:
    setup = _build_tiny_setup()
    generator = torch.Generator().manual_seed(0)
    references = {
        "hack": torch.randn(setup.parameter_schema.total_numel, generator=generator),
        "mismatch": torch.randn(setup.parameter_schema.total_numel, generator=generator),
    }
    weights = {
        "hack": torch.tensor([0.25, -0.5, 1.0]),
        "mismatch": torch.tensor([-0.75, 0.125, 0.5]),
    }
    resident_archive = FakeStepArchive()
    offloaded_archive = FakeStepArchive()
    objective = ObjectiveSpec(gradient_kind=GRADIENT_KIND_SCORE_FUNCTION, per_token_coefficients=None)

    resident = _extract(
        setup=setup,
        objective=objective,
        archive=resident_archive,
        references=references,
        weights=weights,
        retain_flat_grads=True,
        retain_per_token_trainer_logprobs=True,
        activation_offload=False,
    )
    offloaded = _extract(
        setup=setup,
        objective=objective,
        archive=offloaded_archive,
        references=references,
        weights=weights,
        retain_flat_grads=True,
        retain_per_token_trainer_logprobs=True,
        activation_offload=True,
    )

    assert offloaded.ordered_sequence_indices == resident.ordered_sequence_indices
    assert offloaded.q_values == resident.q_values
    assert offloaded.logprob_sums == resident.logprob_sums
    assert offloaded.completion_token_counts == resident.completion_token_counts
    assert offloaded_archive.rows == resident_archive.rows
    assert offloaded_archive.shards.keys() == resident_archive.shards.keys()
    for key in resident_archive.shards:
        assert torch.equal(offloaded_archive.shards[key], resident_archive.shards[key])
    for label in weights:
        assert torch.equal(offloaded.weighted_sums[label], resident.weighted_sums[label])
    assert offloaded.retained_flat_grads is not None
    assert resident.retained_flat_grads is not None
    assert torch.equal(offloaded.retained_flat_grads, resident.retained_flat_grads)
    assert offloaded.per_token_trainer_logprobs is not None
    assert resident.per_token_trainer_logprobs is not None
    for offloaded_row, resident_row in zip(
        offloaded.per_token_trainer_logprobs,
        resident.per_token_trainer_logprobs,
        strict=True,
    ):
        assert torch.equal(offloaded_row, resident_row)


def _zero_three_linear(
    *,
    in_features: int,
    out_features: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.nn.Linear:
    """Build a frozen `nn.Linear` whose weight carries the ZeRO-3 attributes DeepSpeed adds."""
    linear = torch.nn.Linear(in_features, out_features, bias=False, device=device, dtype=dtype)
    weight = linear.weight
    weight.requires_grad_(False)
    weight.ds_id = 0
    weight.ds_numel = weight.numel()
    weight.ds_shape = weight.shape
    weight.ds_status = ZeroParamStatus.AVAILABLE
    return linear


def _release_and_regather(weight: torch.nn.Parameter) -> None:
    """Mirror DeepSpeed releasing a gathered shard and re-gathering it into fresh storage."""
    gathered = weight.data
    weight.data = torch.empty(0, device=gathered.device, dtype=gathered.dtype)
    weight.ds_status = ZeroParamStatus.NOT_AVAILABLE
    weight.data = gathered.clone()
    weight.ds_status = ZeroParamStatus.AVAILABLE


def test_zero_three_parameter_index_matches_a_gathered_weight_view_by_storage() -> None:
    device = torch.device("cpu")
    linear = _zero_three_linear(in_features=8, out_features=6, device=device, dtype=torch.float32)
    index = collector_module._ZeroThreeParameterIndex(linear)

    assert index.has_candidates is True
    # `F.linear` saves `weight.t()`: a plain detached view, so neither the Parameter type nor an
    # object-identity set sees it. The storage pointer does.
    saved_view = linear.weight.t().detach()
    assert isinstance(saved_view, torch.nn.Parameter) is False
    assert index.match(saved_view) is linear.weight
    assert index.match(torch.zeros(48, device=device)) is None

    # Refusing a saved tensor that still aliases a gathered parameter is never silent: dropping it
    # onto the ordinary saved-tensor path would leave the gathered weight in the resident graph the
    # activation-graph calibration exempts.
    linear.weight.ds_status = ZeroParamStatus.NOT_AVAILABLE
    with pytest.raises(RuntimeError, match="not AVAILABLE"):
        index.match(saved_view)


def test_zero_three_parameter_index_rejects_a_shared_gather_bucket() -> None:
    # A coalesced all-gather bucket packs several parameters into DISJOINT regions of one storage
    # that is larger than any of them, so the storage pointer no longer identifies a weight and the
    # resolved view could belong to a different one. Recognition therefore screens on the tensor's
    # logical size, which a bucketed parameter still has: a screen on the backing storage's size
    # would drop every bucketed weight onto the ordinary saved-tensor path instead, silently
    # invalidating the activation-graph calibration. Two candidates on one storage must fail loudly.
    device = torch.device("cpu")
    bucket = torch.zeros(96, device=device, dtype=torch.float32)
    module = torch.nn.Module()
    for parameter_index in range(2):
        region = bucket[parameter_index * 48 : (parameter_index + 1) * 48].view(6, 8)
        weight = torch.nn.Parameter(region, False)
        weight.ds_id = parameter_index
        weight.ds_numel = 48
        weight.ds_shape = weight.shape
        weight.ds_status = ZeroParamStatus.AVAILABLE
        module.register_parameter(f"weight_{parameter_index}", weight)
    index = collector_module._ZeroThreeParameterIndex(module)
    saved_view = module.weight_0.t().detach()

    assert saved_view.untyped_storage().nbytes() == 96 * 4
    assert saved_view.numel() * saved_view.element_size() == 48 * 4
    with pytest.raises(RuntimeError, match="share one storage"):
        index.match(saved_view)


def test_saved_tensor_handles_survive_a_zero_three_release_and_stay_bit_identical() -> None:
    device = torch.device("cpu")
    linear = _zero_three_linear(in_features=8, out_features=6, device=device, dtype=torch.float32)
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randn((4, 8), generator=generator)

    baseline_activation = inputs.clone().requires_grad_(True)
    (baseline_gradient,) = torch.autograd.grad(linear(baseline_activation).square().sum(), baseline_activation)

    pool = collector_module._PinnedSavedTensorPool()
    index = collector_module._ZeroThreeParameterIndex(linear)
    handled_activation = inputs.clone().requires_grad_(True)
    with pool.saved_tensor_context(
        device,
        offload_activations=False,
        spill_target_bytes=0,
        zero_three_parameters=index,
    ) as metrics:
        objective = linear(handled_activation).square().sum()
        _release_and_regather(linear.weight)
        (handled_gradient,) = torch.autograd.grad(objective, handled_activation)

    assert torch.equal(handled_gradient, baseline_gradient)
    assert metrics.zero_three_parameter_handle_count == 1
    assert metrics.zero_three_parameter_handle_bytes == 48 * 4
    assert metrics.pageable_saved_tensor_bytes == 0


def test_saved_tensor_handles_fail_loudly_when_the_parameter_was_not_regathered() -> None:
    device = torch.device("cpu")
    linear = _zero_three_linear(in_features=8, out_features=6, device=device, dtype=torch.float32)
    pool = collector_module._PinnedSavedTensorPool()
    index = collector_module._ZeroThreeParameterIndex(linear)
    activation = torch.randn((4, 8), generator=torch.Generator().manual_seed(0)).requires_grad_(True)

    with pool.saved_tensor_context(
        device,
        offload_activations=False,
        spill_target_bytes=0,
        zero_three_parameters=index,
    ):
        objective = linear(activation).square().sum()
        linear.weight.data = torch.empty(0)
        with pytest.raises(RuntimeError, match="not re-gathered"):
            torch.autograd.grad(objective, activation)


def test_saved_tensor_context_rejects_a_forward_that_packed_no_gathered_parameter() -> None:
    device = torch.device("cpu")
    linear = _zero_three_linear(in_features=8, out_features=6, device=device, dtype=torch.float32)
    pool = collector_module._PinnedSavedTensorPool()
    index = collector_module._ZeroThreeParameterIndex(linear)

    with (
        pytest.raises(RuntimeError, match="packed no gathered ZeRO-3 base parameter"),
        pool.saved_tensor_context(
            device,
            offload_activations=False,
            spill_target_bytes=0,
            zero_three_parameters=index,
        ),
    ):
        torch.randn((4, 8), requires_grad=True).square().sum().backward()


def test_saved_tensor_pack_hook_never_returns_its_own_input(monkeypatch: pytest.MonkeyPatch) -> None:
    packers: list[Callable[[torch.Tensor], object]] = []
    real_hooks = torch.autograd.graph.saved_tensors_hooks

    class CapturingHooks(real_hooks):
        def __init__(self, pack_hook, unpack_hook) -> None:  # type: ignore[no-untyped-def]
            packers.append(pack_hook)
            super().__init__(pack_hook, unpack_hook)

    monkeypatch.setattr(torch.autograd.graph, "saved_tensors_hooks", CapturingHooks)
    pool = collector_module._PinnedSavedTensorPool()
    index = collector_module._ZeroThreeParameterIndex(torch.nn.Linear(2, 2))
    with pool.saved_tensor_context(
        torch.device("cpu"),
        offload_activations=False,
        spill_target_bytes=0,
        zero_three_parameters=index,
    ):
        pass

    (pack_hook,) = packers
    activation = torch.randn(4)
    packed = pack_hook(activation)

    assert isinstance(packed, collector_module._ResidentSavedTensor)
    assert packed.tensor is not activation
    assert torch.equal(packed.tensor, activation)
    assert packed.saved_version == activation._version


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA saved-tensor offload")
def test_offload_never_ships_gathered_parameters_and_stays_bit_identical() -> None:
    # Production derives this from a real parameter (`self._parameter_infos[0].parameter.device`),
    # which is always index-qualified; an unqualified "cuda" would trip the pool's cross-device guard.
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(0)
    model = _zero_three_linear(in_features=64, out_features=64, device=device, dtype=torch.bfloat16)
    inputs = torch.randn((8, 64), device=device, dtype=torch.bfloat16, generator=generator)

    def run(pool: collector_module._PinnedSavedTensorPool | None) -> torch.Tensor:
        activation = inputs.clone().requires_grad_(True)
        if pool is None:
            output = model(activation).float().square().sum()
            (gradient,) = torch.autograd.grad(output, activation)
            return gradient
        with pool.saved_tensor_context(
            device,
            offload_activations=True,
            spill_target_bytes=None,
            zero_three_parameters=collector_module._ZeroThreeParameterIndex(model),
        ) as metrics:
            output = model(activation).float().square().sum()
            _release_and_regather(model.weight)
            (gradient,) = torch.autograd.grad(output, activation)
        assert metrics.zero_three_parameter_handle_count == 1
        assert metrics.zero_three_parameter_handle_bytes == model.weight.numel() * model.weight.element_size()
        return gradient

    pool = collector_module._PinnedSavedTensorPool()
    resident_gradient = run(None)
    offloaded_gradient = run(pool)

    assert torch.equal(offloaded_gradient, resident_gradient)
    # The activation is still offloaded; the gathered weight never crosses the bus.
    assert pool.telemetry().transferred_bytes > 0
    assert pool.telemetry().transferred_bytes < model.weight.numel() * model.weight.element_size()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA pinned-memory staging")
def test_cuda_bounded_staging_is_bit_identical_and_never_exceeds_cap() -> None:
    setup = _build_tiny_setup()
    setup.model.to(torch.device("cuda:0"))
    generator = torch.Generator().manual_seed(0)
    references = {
        "hack": torch.randn(setup.parameter_schema.total_numel, generator=generator),
        "mismatch": torch.randn(setup.parameter_schema.total_numel, generator=generator),
    }
    weights = {
        "hack": torch.tensor([0.25, -0.5, 1.0]),
        "mismatch": torch.tensor([-0.75, 0.125, 0.5]),
    }
    objective = ObjectiveSpec(gradient_kind=GRADIENT_KIND_SCORE_FUNCTION, per_token_coefficients=None)
    resident_archive = FakeStepArchive()
    staged_archive = FakeStepArchive()
    resident_collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
        activation_offload=False,
    )
    staging_cap_bytes = 128
    staged_collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
        activation_offload=True,
        max_pinned_staging_bytes=staging_cap_bytes,
    )

    resident = resident_collector.extract(
        batch=setup.batch,
        objective=objective,
        sink=cast(StepArchive, resident_archive),
        population=POPULATION_TRAIN,
        reference_directions=references,
        weights=weights,
        manifest_row_builder=_manifest_row_builder(GRADIENT_KIND_SCORE_FUNCTION),
    )
    staged = staged_collector.extract(
        batch=setup.batch,
        objective=objective,
        sink=cast(StepArchive, staged_archive),
        population=POPULATION_TRAIN,
        reference_directions=references,
        weights=weights,
        manifest_row_builder=_manifest_row_builder(GRADIENT_KIND_SCORE_FUNCTION),
    )

    assert staged.q_values == resident.q_values
    assert staged.logprob_sums == resident.logprob_sums
    assert staged_archive.rows == resident_archive.rows
    for key in resident_archive.shards:
        assert torch.equal(staged_archive.shards[key], resident_archive.shards[key])
    for label in weights:
        assert torch.equal(staged.weighted_sums[label], resident.weighted_sums[label])
    telemetry = staged_collector.memory_telemetry()
    assert telemetry.cap_bytes == staging_cap_bytes
    assert telemetry.reserved_bytes == staging_cap_bytes
    assert telemetry.leased_bytes == 0
    assert telemetry.peak_leased_bytes <= staging_cap_bytes
    assert telemetry.transfer_count > 0
    assert telemetry.transferred_bytes > staging_cap_bytes
    assert telemetry.peak_pageable_saved_tensor_bytes > 0


def test_saved_tensor_layout_round_trip_preserves_padded_broadcast_strides() -> None:
    storage = torch.rand((1, 1, 7, 8), generator=torch.Generator().manual_seed(0)) > 0.5
    original = storage[..., :7].expand(3, 5, 7, 7)

    compact = collector_module._compact_broadcast_dimensions(original)
    pageable = compact.clone()
    restored_compact = torch.empty_strided(pageable.shape, original.stride(), dtype=pageable.dtype)
    restored_compact.copy_(pageable)
    restored = restored_compact.as_strided(original.shape, original.stride())

    assert compact.shape == (1, 1, 7, 7)
    assert compact.numel() * 15 == original.numel()
    assert torch.equal(restored, original)
    assert restored.shape == original.shape
    assert restored.stride() == original.stride()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA efficient SDPA and saved-tensor staging")
def test_cuda_offloaded_efficient_sdpa_is_bit_identical_and_preserves_saved_strides() -> None:
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(0)
    query = torch.randn((2, 4, 17, 16), device=device, dtype=torch.bfloat16, generator=generator)
    key = torch.randn((2, 4, 17, 16), device=device, dtype=torch.bfloat16, generator=generator)
    value = torch.randn((2, 4, 17, 16), device=device, dtype=torch.bfloat16, generator=generator)
    causal_mask = torch.ones((17, 17), device=device, dtype=torch.bool).tril()
    padding_mask = torch.ones((2, 17), device=device, dtype=torch.bool)
    padding_mask[1, :3] = False
    attention_mask = causal_mask[None, None, :, :] & padding_mask[:, None, None, :]
    assert attention_mask.stride()[:-1] == (289, 289, 17)

    def run_attention(*, offload: bool):
        local_query = query.detach().clone().requires_grad_(True)
        local_key = key.detach().clone().requires_grad_(True)
        local_value = value.detach().clone().requires_grad_(True)
        pool = collector_module._PinnedSavedTensorPool(max_pinned_staging_bytes=4_096)

        def forward_and_backward():
            output = torch.nn.functional.scaled_dot_product_attention(
                local_query,
                local_key,
                local_value,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
            )
            gradients = torch.autograd.grad(
                output.float().square().sum(),
                (local_query, local_key, local_value),
            )
            return output.detach(), tuple(gradient.detach() for gradient in gradients)

        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            if not offload:
                output, gradients = forward_and_backward()
                return output, gradients, None, pool
            with pool.saved_tensor_context(
                device,
                offload_activations=True,
                spill_target_bytes=None,
                zero_three_parameters=collector_module._ZeroThreeParameterIndex(torch.nn.Module()),
            ) as metrics:
                output, gradients = forward_and_backward()
                return output, gradients, metrics, pool

    resident_output, resident_gradients, _resident_metrics, _resident_pool = run_attention(offload=False)
    offloaded_output, offloaded_gradients, offloaded_metrics, offloaded_pool = run_attention(offload=True)

    assert torch.equal(offloaded_output, resident_output)
    for offloaded_gradient, resident_gradient in zip(offloaded_gradients, resident_gradients, strict=True):
        assert torch.equal(offloaded_gradient, resident_gradient)
    assert offloaded_metrics is not None
    assert offloaded_metrics.pageable_saved_tensor_bytes > 0
    telemetry = offloaded_pool.telemetry()
    assert telemetry.leased_bytes == 0
    assert telemetry.peak_leased_bytes <= telemetry.cap_bytes

    class AssertSavedStride(torch.autograd.Function):
        @staticmethod
        def forward(ctx, tensor):
            ctx.expected_stride = tensor.stride()
            ctx.save_for_backward(tensor)
            return tensor.sum()

        @staticmethod
        def backward(ctx, output_gradient):
            (saved_tensor,) = ctx.saved_tensors
            assert saved_tensor.stride() == ctx.expected_stride
            return torch.ones_like(saved_tensor) * output_gradient

    pitched_storage = torch.randn((1, 1, 17, 24), device=device, dtype=torch.bfloat16, generator=generator)
    pitched = pitched_storage[..., :17].expand(2, 4, 17, 17).requires_grad_(True)
    stride_pool = collector_module._PinnedSavedTensorPool(max_pinned_staging_bytes=4_096)
    with stride_pool.saved_tensor_context(
        device,
        offload_activations=True,
        spill_target_bytes=None,
        zero_three_parameters=collector_module._ZeroThreeParameterIndex(torch.nn.Module()),
    ):
        torch.autograd.grad(AssertSavedStride.apply(pitched), pitched)


def test_reused_lora_module_invocations_accumulate_and_clear_between_extractions() -> None:
    setup = _build_reused_linear_setup()
    expected_gradients = _sequential_flat_gradients(setup=setup, coefficients=None)

    for _pass_index in range(2):
        archive = FakeStepArchive()
        _extract(
            setup=setup,
            objective=ObjectiveSpec(
                gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
                per_token_coefficients=None,
            ),
            archive=archive,
            activation_offload=True,
        )
        for input_position, sequence_index in enumerate(setup.batch.sequence_indices):
            torch.testing.assert_close(
                _archive_gradient(archive, GRADIENT_KIND_SCORE_FUNCTION, sequence_index),
                expected_gradients[input_position],
                rtol=5e-3,
                atol=5e-4,
            )


def test_offloaded_one_token_reconstruction_chunks_preserve_all_outputs(monkeypatch) -> None:
    setup = _build_tiny_setup()
    monkeypatch.setattr(collector_module, "_RECONSTRUCTION_TOKEN_CHUNK_SIZE", 1)
    expected_gradients = _sequential_flat_gradients(setup=setup, coefficients=None)
    reference = torch.randn(setup.parameter_schema.total_numel, generator=torch.Generator().manual_seed(47))
    weights = torch.tensor([0.5, -1.25, 0.75])
    expected_weighted_sum = _independent_batched_weighted_gradient(setup=setup, weights=weights)
    archive = FakeStepArchive()

    result = _extract(
        setup=setup,
        objective=ObjectiveSpec(
            gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
            per_token_coefficients=None,
        ),
        archive=archive,
        references={"direction": reference},
        weights={"weighted": weights},
        activation_offload=True,
    )

    for input_position, sequence_index in enumerate(setup.batch.sequence_indices):
        torch.testing.assert_close(
            _archive_gradient(archive, GRADIENT_KIND_SCORE_FUNCTION, sequence_index),
            expected_gradients[input_position],
            rtol=5e-3,
            atol=5e-4,
        )
    expected_q = torch.tensor([torch.dot(gradient, reference) for gradient in expected_gradients])
    torch.testing.assert_close(torch.tensor(result.q_values["direction"]), expected_q, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(result.weighted_sums["weighted"], expected_weighted_sum, rtol=1e-5, atol=1e-6)


def test_rectangular_micro_batch_budget_cross_geometry_and_boundaries() -> None:
    cross_batch = SequenceBatch(
        input_ids=[torch.arange(8), torch.arange(8)],
        completion_masks=[torch.ones(2), torch.ones(6)],
        sequence_indices=[0, 1],
    )
    exact_plans = collector_module._build_micro_batch_plans(cross_batch, max_tokens=24)
    assert [(plan.positions, plan.rectangular_token_count) for plan in exact_plans] == [([0, 1], 24)]

    split_plans = collector_module._build_micro_batch_plans(cross_batch, max_tokens=23)
    assert [plan.rectangular_token_count for plan in split_plans] == [8, 8]

    oversized_batch = SequenceBatch(
        input_ids=[torch.arange(9)],
        completion_masks=[torch.ones(3)],
        sequence_indices=[0],
    )
    with pytest.raises(ValueError, match="exceeding max_tokens_per_micro_batch=8"):
        collector_module._build_micro_batch_plans(oversized_batch, max_tokens=8)


def test_micro_batch_row_cap_forces_per_rollout_plans_under_a_generous_token_budget() -> None:
    batch = SequenceBatch(
        input_ids=[torch.arange(8), torch.arange(8), torch.arange(8)],
        completion_masks=[torch.ones(2), torch.ones(2), torch.ones(2)],
        sequence_indices=[0, 1, 2],
    )

    packed_plans = collector_module._build_micro_batch_plans(batch, max_tokens=24)
    assert [plan.positions for plan in packed_plans] == [[0, 1, 2]]

    per_rollout_plans = collector_module._build_micro_batch_plans(batch, max_tokens=24, max_rows=1)
    assert [(plan.positions, plan.rectangular_token_count) for plan in per_rollout_plans] == [
        ([0], 8),
        ([1], 8),
        ([2], 8),
    ]

    paired_plans = collector_module._build_micro_batch_plans(batch, max_tokens=24, max_rows=2)
    assert [plan.positions for plan in paired_plans] == [[0, 1], [2]]


@pytest.mark.two_rank
@pytest.mark.parametrize("use_sequence_is", [False, True])
def test_two_rank_gloo_pads_to_uniform_micro_batch_count(tmp_path: Path, use_sequence_is: bool) -> None:
    world_size = 2
    init_method = f"file://{tmp_path / 'gloo_init'}"
    context = torch.multiprocessing.get_context("spawn")
    processes = [
        context.Process(
            target=_two_rank_micro_batch_worker,
            args=(rank, world_size, init_method, str(tmp_path), False, use_sequence_is),
        )
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(timeout=60)
        assert all(not process.is_alive() for process in processes), "two-rank collector test deadlocked"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
    assert [process.exitcode for process in processes] == [0, 0]

    rows = [torch.load(tmp_path / f"rank_{rank}.pt", weights_only=True) for rank in range(world_size)]
    assert [row["local_micro_batch_count"] for row in rows] == [2, 3]
    assert [row["executed_micro_batch_count"] for row in rows] == [3, 3]
    assert [row["reported_micro_batch_counts"] for row in rows] == [[3, 3, 3], [3, 3, 3]]
    assert [row["padding_micro_batch_count"] for row in rows] == [1, 0]
    assert [row["padding_activation_stash_bytes"] for row in rows] == [[0], []]
    assert [row["padding_output_gradient_stash_bytes"] for row in rows] == [[0], []]
    assert [boundary[2] for boundary in rows[0]["archive_micro_batch_boundaries"]] == [0, 1, 2]
    assert [boundary[2] for boundary in rows[1]["archive_micro_batch_boundaries"]] == [0, 1, 2]
    assert [boundary[3] for boundary in rows[0]["archive_micro_batch_boundaries"]] == [3, 3, 3]
    assert [boundary[3] for boundary in rows[1]["archive_micro_batch_boundaries"]] == [3, 3, 3]
    assert [boundary[4] for boundary in rows[0]["archive_micro_batch_boundaries"]] == [False, False, True]
    assert [boundary[4] for boundary in rows[1]["archive_micro_batch_boundaries"]] == [False, False, False]
    assert rows[0]["ordered_sequence_indices"] == [7, 2, 11]
    assert rows[1]["ordered_sequence_indices"] == [17, 18, 19]


@pytest.mark.two_rank
def test_two_rank_sink_failure_on_real_vs_padding_boundary_fails_identically_without_hang(tmp_path: Path) -> None:
    world_size = 2
    init_method = f"file://{tmp_path / 'gloo_sink_failure_init'}"
    context = torch.multiprocessing.get_context("spawn")
    processes = [
        context.Process(
            target=_two_rank_micro_batch_worker,
            args=(rank, world_size, init_method, str(tmp_path), True, False),
        )
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(timeout=60)
        assert all(not process.is_alive() for process in processes), "two-rank sink failure test deadlocked"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
    assert [process.exitcode for process in processes] == [0, 0]
    messages = [(tmp_path / f"rank_{rank}.txt").read_text(encoding="utf-8") for rank in range(world_size)]
    assert messages[0] == messages[1]
    assert "gradient_upload_boundary_step_000000_train_score_function_000002_of_000003_poll_000000" in messages[0]
    assert "rank_1:OSError: injected sink failure for sequence 17" in messages[0]


@pytest.mark.parametrize("headroom_bytes", [None, 0, -1, True, 1.5])
def test_automatic_activation_offload_requires_explicit_positive_integer_headroom(
    monkeypatch: pytest.MonkeyPatch,
    headroom_bytes: object,
) -> None:
    setup = _build_tiny_setup()
    backend_queries = 0

    def native_backend() -> str:
        nonlocal backend_queries
        backend_queries += 1
        return "native"

    monkeypatch.setattr(collector_module.torch.cuda.memory, "get_allocator_backend", native_backend)
    with pytest.raises(ValueError, match="headroom_bytes"):
        LoraPerSampleGradientCollector(
            model=setup.model,
            schema=setup.parameter_schema,
            max_tokens_per_micro_batch=18,
            temperature=_DEFAULT_TEST_TEMPERATURE,
            activation_offload=True,
            automatic_activation_offload=True,
            headroom_bytes=cast(int | None, headroom_bytes),
        )
    assert backend_queries == 0


def test_automatic_activation_offload_rejects_non_native_allocator(monkeypatch: pytest.MonkeyPatch) -> None:
    setup = _build_tiny_setup()
    monkeypatch.setattr(
        collector_module.torch.cuda.memory,
        "get_allocator_backend",
        lambda: "cudaMallocAsync",
    )

    with pytest.raises(RuntimeError, match="requires PyTorch's native CUDA allocator"):
        LoraPerSampleGradientCollector(
            model=setup.model,
            schema=setup.parameter_schema,
            max_tokens_per_micro_batch=18,
            temperature=_DEFAULT_TEST_TEMPERATURE,
            activation_offload=True,
            automatic_activation_offload=True,
            headroom_bytes=1,
        )


def test_activation_offload_auto_threshold_reserves_headroom_after_reusable_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = _build_tiny_setup()
    bytes_per_token = ACTIVATION_GRAPH_BYTES_PER_TOKEN
    headroom_bytes = 10 * bytes_per_token
    monkeypatch.setattr(
        collector_module.torch.cuda.memory,
        "get_allocator_backend",
        lambda: "native",
    )
    collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
        activation_offload=True,
        automatic_activation_offload=True,
        headroom_bytes=headroom_bytes,
    )
    # The budget has to clear the fixed gathered-weight term before a single token fits, so the
    # availability this test fakes is that term plus the tokens whose graph should still be resident.
    resident_budget_tokens = 90
    resident_budget_bytes = estimated_activation_graph_bytes(resident_budget_tokens)
    effective_available_bytes = resident_budget_bytes + headroom_bytes
    driver_free_bytes = ACTIVATION_GRAPH_FIXED_BYTES
    allocator_reusable_bytes = effective_available_bytes - driver_free_bytes
    allocator_active_bytes = 20 * bytes_per_token
    allocator_reserved_bytes = allocator_active_bytes + allocator_reusable_bytes
    allocator_active_peak_bytes = allocator_active_bytes + 5 * bytes_per_token
    monkeypatch.setattr(collector_module, "_synchronize_if_cuda", lambda _device: None)
    monkeypatch.setattr(
        collector_module.torch.cuda,
        "mem_get_info",
        lambda _device: (driver_free_bytes, 4 * effective_available_bytes),
    )
    monkeypatch.setattr(
        collector_module.torch.cuda,
        "memory_stats",
        lambda _device: {
            "reserved_bytes.all.current": allocator_reserved_bytes,
            "active_bytes.all.current": allocator_active_bytes,
            "active_bytes.all.peak": allocator_active_peak_bytes,
            # Deliberately differs from active bytes: reserved-allocated would count
            # non-reusable slack inside active blocks and fail the one-over boundary.
            "allocated_bytes.all.current": 0,
        },
    )

    reusable_after_large_batch = collector._activation_offload_decision(
        plan=collector_module.MicroBatchPlan(
            positions=[0],
            rectangular_token_count=80,
        ),
        device=torch.device("cuda:0"),
    )
    exact_fit = collector._activation_offload_decision(
        plan=collector_module.MicroBatchPlan(
            positions=[0],
            rectangular_token_count=resident_budget_tokens,
        ),
        device=torch.device("cuda:0"),
    )
    one_token_over = collector._activation_offload_decision(
        plan=collector_module.MicroBatchPlan(
            positions=[0],
            rectangular_token_count=resident_budget_tokens + 1,
        ),
        device=torch.device("cuda:0"),
    )

    assert not reusable_after_large_batch.activation_offload
    assert exact_fit.token_threshold == resident_budget_tokens
    assert exact_fit.cuda_allocator_backend == "native"
    assert exact_fit.activation_offload_headroom_bytes == headroom_bytes
    assert exact_fit.cuda_free_bytes == driver_free_bytes
    assert exact_fit.cuda_allocator_reserved_bytes == allocator_reserved_bytes
    assert exact_fit.cuda_allocator_active_bytes == allocator_active_bytes
    assert exact_fit.cuda_allocator_reusable_bytes == allocator_reusable_bytes
    assert exact_fit.cuda_effective_available_bytes == effective_available_bytes
    assert exact_fit.cuda_resident_budget_bytes == resident_budget_bytes
    assert exact_fit.cuda_allocator_active_bytes_peak_since_reset == allocator_active_peak_bytes
    assert not exact_fit.activation_offload
    assert one_token_over.activation_offload
    with pytest.raises(ValidationError, match="resident budget disagrees"):
        collector_module.ActivationOffloadDecision.model_validate(
            exact_fit.model_dump() | {"cuda_resident_budget_bytes": effective_available_bytes}
        )
    with pytest.raises(ValidationError, match="boolean disagrees with the spill target"):
        collector_module.ActivationOffloadDecision.model_validate(exact_fit.model_dump() | {"activation_offload": True})
    with pytest.raises(ValidationError, match="spill target disagrees"):
        collector_module.ActivationOffloadDecision.model_validate(
            exact_fit.model_dump() | {"activation_offload": True, "spill_target_bytes": bytes_per_token}
        )
    with pytest.raises(ValidationError, match="peak cannot be below current active bytes"):
        collector_module.ActivationOffloadDecision.model_validate(
            exact_fit.model_dump() | {"cuda_allocator_active_bytes_peak_since_reset": allocator_active_bytes - 1}
        )

    over_reserved_collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
        activation_offload=True,
        automatic_activation_offload=True,
        headroom_bytes=effective_available_bytes + 1,
    )
    no_resident_budget = over_reserved_collector._activation_offload_decision(
        plan=collector_module.MicroBatchPlan(positions=[0], rectangular_token_count=1),
        device=torch.device("cuda:0"),
    )
    assert no_resident_budget.cuda_resident_budget_bytes == 0
    assert no_resident_budget.token_threshold == 0
    assert no_resident_budget.activation_offload

    def fail_if_allocator_is_queried(_device: torch.device) -> tuple[int, int]:
        raise AssertionError("Forced and disabled modes must not query CUDA memory")

    monkeypatch.setattr(collector_module.torch.cuda, "mem_get_info", fail_if_allocator_is_queried)
    monkeypatch.setattr(collector_module.torch.cuda, "memory_stats", fail_if_allocator_is_queried)
    monkeypatch.setattr(
        collector_module.torch.cuda.memory,
        "get_allocator_backend",
        lambda: (_ for _ in ()).throw(AssertionError("Forced and disabled modes must not query backend")),
    )
    forced_collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
        activation_offload=True,
    )
    forced = forced_collector._activation_offload_decision(
        plan=collector_module.MicroBatchPlan(
            positions=[0],
            rectangular_token_count=1,
        ),
        device=torch.device("cuda:0"),
    )
    assert forced.activation_offload
    assert forced.token_threshold is None
    assert forced.cuda_allocator_backend is None
    assert forced.activation_offload_headroom_bytes is None
    assert forced.cuda_effective_available_bytes is None
    assert forced.cuda_resident_budget_bytes is None

    disabled_collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
        activation_offload=False,
    )
    disabled = disabled_collector._activation_offload_decision(
        plan=collector_module.MicroBatchPlan(
            positions=[0],
            rectangular_token_count=1,
        ),
        device=torch.device("cuda:0"),
    )
    assert not disabled.activation_offload
    assert disabled.token_threshold is None
    assert disabled.cuda_allocator_backend is None
    assert disabled.activation_offload_headroom_bytes is None
    assert disabled.cuda_effective_available_bytes is None
    assert disabled.cuda_resident_budget_bytes is None


def test_activation_offload_auto_threshold_rejects_impossible_allocator_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = _build_tiny_setup()
    monkeypatch.setattr(
        collector_module.torch.cuda.memory,
        "get_allocator_backend",
        lambda: "native",
    )
    collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
        activation_offload=True,
        automatic_activation_offload=True,
        headroom_bytes=1,
    )
    monkeypatch.setattr(collector_module, "_synchronize_if_cuda", lambda _device: None)
    monkeypatch.setattr(collector_module.torch.cuda, "mem_get_info", lambda _device: (1, 2))
    monkeypatch.setattr(
        collector_module.torch.cuda,
        "memory_stats",
        lambda _device: {
            "reserved_bytes.all.current": 3,
            "active_bytes.all.current": 4,
            "active_bytes.all.peak": 4,
        },
    )

    with pytest.raises(RuntimeError, match="active bytes exceed reserved bytes"):
        collector._activation_offload_decision(
            plan=collector_module.MicroBatchPlan(positions=[0], rectangular_token_count=1),
            device=torch.device("cuda:0"),
        )


def test_cuda_allocator_execution_tracker_records_read_only_peak_and_residual_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bytes_per_token = ACTIVATION_GRAPH_BYTES_PER_TOKEN
    headroom_bytes = 2 * bytes_per_token
    effective_available_bytes = ACTIVATION_GRAPH_FIXED_BYTES + 14 * bytes_per_token
    decision = collector_module.ActivationOffloadDecision(
        activation_offload=False,
        spill_target_bytes=0,
        token_threshold=12,
        cuda_allocator_backend="native",
        activation_offload_headroom_bytes=headroom_bytes,
        cuda_free_bytes=ACTIVATION_GRAPH_FIXED_BYTES + 10 * bytes_per_token,
        cuda_allocator_reserved_bytes=8 * bytes_per_token,
        cuda_allocator_active_bytes=4 * bytes_per_token,
        cuda_allocator_reusable_bytes=4 * bytes_per_token,
        cuda_effective_available_bytes=effective_available_bytes,
        cuda_resident_budget_bytes=estimated_activation_graph_bytes(12),
        cuda_allocator_active_bytes_peak_since_reset=6 * bytes_per_token,
        estimated_graph_bytes=estimated_activation_graph_bytes(10),
    )
    tracker = collector_module._CudaAllocatorExecutionTracker.from_decision(
        decision=decision,
        device=torch.device("cuda:0"),
        enabled=True,
    )
    start = tracker.telemetry(phase="start")
    assert start.model_dump() == {
        "cuda_allocator_active_bytes_peak_since_reset_at_start": 6 * bytes_per_token,
        "cuda_allocator_active_bytes_peak_since_reset_at_end": None,
        "cuda_allocator_active_bytes_observed_max": 4 * bytes_per_token,
        "cuda_effective_available_bytes_observed_min": effective_available_bytes,
        "cuda_allocator_observation_count": 1,
    }

    driver_free_bytes = iter([7 * bytes_per_token, 9 * bytes_per_token, 10 * bytes_per_token])
    allocator_stats = iter(
        [
            {
                "reserved_bytes.all.current": 10 * bytes_per_token,
                "active_bytes.all.current": 8 * bytes_per_token,
                "active_bytes.all.peak": 8 * bytes_per_token,
            },
            {
                "reserved_bytes.all.current": 8 * bytes_per_token,
                "active_bytes.all.current": 5 * bytes_per_token,
                "active_bytes.all.peak": 9 * bytes_per_token,
            },
            {
                "reserved_bytes.all.current": 8 * bytes_per_token,
                "active_bytes.all.current": 4 * bytes_per_token,
                "active_bytes.all.peak": 5 * bytes_per_token,
            },
        ]
    )
    monkeypatch.setattr(
        collector_module.torch.cuda,
        "mem_get_info",
        lambda _device: (next(driver_free_bytes), 100 * bytes_per_token),
    )
    monkeypatch.setattr(collector_module.torch.cuda, "memory_stats", lambda _device: next(allocator_stats))
    monkeypatch.setattr(
        collector_module.torch.cuda,
        "reset_peak_memory_stats",
        lambda _device: (_ for _ in ()).throw(AssertionError("collector must not reset global CUDA peaks")),
    )

    tracker.observe(torch.device("cuda:0"))
    tracker.observe(torch.device("cuda:0"))
    end = tracker.telemetry(phase="end")

    assert end.model_dump() == {
        "cuda_allocator_active_bytes_peak_since_reset_at_start": 6 * bytes_per_token,
        "cuda_allocator_active_bytes_peak_since_reset_at_end": 9 * bytes_per_token,
        "cuda_allocator_active_bytes_observed_max": 8 * bytes_per_token,
        "cuda_effective_available_bytes_observed_min": 9 * bytes_per_token,
        "cuda_allocator_observation_count": 3,
    }
    assert end.cuda_effective_available_bytes_observed_min >= headroom_bytes
    with pytest.raises(RuntimeError, match="another component reset the peak counter"):
        tracker.observe(torch.device("cuda:0"))


def test_micro_batch_event_rejects_mutated_cuda_execution_extrema() -> None:
    event_payload: dict[str, object] = {
        "phase": "start",
        "micro_batch_index": 0,
        "micro_batch_count": 1,
        "input_positions": [0],
        "sequence_indices": [17],
        "rectangular_token_count": 10,
        "completion_token_count": 4,
        "is_padding": False,
        "activation_offload": False,
        "activation_spill_target_bytes": 0,
        "activation_offload_token_threshold": 12,
        "activation_offload_decision_seconds": 0.01,
        "cuda_allocator_backend": "native",
        "activation_offload_headroom_bytes": 20,
        "cuda_free_bytes_at_start": 100,
        "cuda_allocator_reserved_bytes_at_start": 80,
        "cuda_allocator_active_bytes_at_start": 40,
        "cuda_allocator_reusable_bytes_at_start": 40,
        "cuda_effective_available_bytes_at_start": 140,
        "cuda_resident_budget_bytes_at_start": 120,
        "cuda_allocator_active_bytes_peak_since_reset_at_start": 60,
        "cuda_allocator_active_bytes_peak_since_reset_at_end": None,
        "cuda_allocator_active_bytes_observed_max": 40,
        "cuda_effective_available_bytes_observed_min": 140,
        "cuda_allocator_observation_count": 1,
        "estimated_graph_bytes": 100,
        "offload_seconds": 0.0,
        "offload_path_seconds": 0.0,
        "saved_tensor_resident_bytes": 0,
        "pinned_staging_cap_bytes": 256,
        "pinned_staging_leased_bytes": 0,
        "pinned_staging_available_bytes": 0,
        "pinned_staging_reserved_bytes": 0,
        "pinned_staging_peak_leased_bytes": 0,
        "pageable_saved_tensor_bytes": 0,
        "zero_three_parameter_handle_count": 0,
        "zero_three_parameter_handle_bytes": 0,
        "explicit_activation_stash_bytes": 0,
        "output_gradient_stash_bytes": 0,
    }
    collector_module.MicroBatchEvent.model_validate(event_payload)
    with pytest.raises(ValidationError, match="Start events cannot record an end-of-micro-batch"):
        collector_module.MicroBatchEvent.model_validate(
            event_payload | {"cuda_allocator_active_bytes_peak_since_reset_at_end": 60}
        )
    with pytest.raises(ValidationError, match="active-byte maximum cannot be below"):
        collector_module.MicroBatchEvent.model_validate(
            event_payload | {"cuda_allocator_active_bytes_observed_max": 39}
        )
    with pytest.raises(ValidationError, match="availability minimum cannot exceed"):
        collector_module.MicroBatchEvent.model_validate(
            event_payload | {"cuda_effective_available_bytes_observed_min": 141}
        )
    with pytest.raises(ValidationError, match="require the native allocator backend"):
        collector_module.MicroBatchEvent.model_validate(event_payload | {"cuda_allocator_backend": None})
    absent_execution_evidence = {
        "cuda_allocator_active_bytes_peak_since_reset_at_start": None,
        "cuda_allocator_active_bytes_peak_since_reset_at_end": None,
        "cuda_allocator_active_bytes_observed_max": None,
        "cuda_effective_available_bytes_observed_min": None,
        "cuda_allocator_observation_count": None,
    }
    with pytest.raises(ValidationError, match="require execution observations"):
        collector_module.MicroBatchEvent.model_validate(event_payload | absent_execution_evidence)

    no_cuda_measurements = {
        "activation_offload_token_threshold": None,
        "cuda_allocator_backend": None,
        "activation_offload_headroom_bytes": None,
        "cuda_free_bytes_at_start": None,
        "cuda_allocator_reserved_bytes_at_start": None,
        "cuda_allocator_active_bytes_at_start": None,
        "cuda_allocator_reusable_bytes_at_start": None,
        "cuda_effective_available_bytes_at_start": None,
        "cuda_resident_budget_bytes_at_start": None,
    }
    with pytest.raises(ValidationError, match="require decision-time CUDA measurements"):
        collector_module.MicroBatchEvent.model_validate(event_payload | no_cuda_measurements)
    collector_module.MicroBatchEvent.model_validate(event_payload | no_cuda_measurements | absent_execution_evidence)

    end_payload = event_payload | {
        "phase": "end",
        "cuda_allocator_active_bytes_peak_since_reset_at_end": 90,
        "cuda_allocator_active_bytes_observed_max": 80,
        "cuda_effective_available_bytes_observed_min": 90,
        "cuda_allocator_observation_count": 7,
    }
    collector_module.MicroBatchEvent.model_validate(end_payload)
    with pytest.raises(ValidationError, match="End CUDA allocator peak cannot be below the start peak"):
        collector_module.MicroBatchEvent.model_validate(
            end_payload | {"cuda_allocator_active_bytes_peak_since_reset_at_end": 59}
        )
    with pytest.raises(ValidationError, match="peak cannot be below the observed active-byte maximum"):
        collector_module.MicroBatchEvent.model_validate(
            end_payload | {"cuda_allocator_active_bytes_peak_since_reset_at_end": 79}
        )
    with pytest.raises(ValidationError, match="at least one post-decision"):
        collector_module.MicroBatchEvent.model_validate(end_payload | {"cuda_allocator_observation_count": 1})


def test_micro_batch_events_record_allocator_aware_offload_decision(monkeypatch: pytest.MonkeyPatch) -> None:
    setup = _build_tiny_setup()
    events: list[collector_module.MicroBatchEvent] = []
    bytes_per_token = ACTIVATION_GRAPH_BYTES_PER_TOKEN
    headroom_bytes = bytes_per_token // 8
    monkeypatch.setattr(
        collector_module.torch.cuda.memory,
        "get_allocator_backend",
        lambda: "native",
    )
    collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
        activation_offload=True,
        automatic_activation_offload=True,
        headroom_bytes=headroom_bytes,
        micro_batch_observer=events.append,
    )

    def resident_decision(
        *,
        plan: collector_module.MicroBatchPlan,
        device: torch.device,
    ) -> collector_module.ActivationOffloadDecision:
        del device
        estimated_graph_bytes = estimated_activation_graph_bytes(plan.rectangular_token_count)
        driver_free_bytes = bytes_per_token // 4
        allocator_active_bytes = bytes_per_token // 2
        effective_available_bytes = estimated_graph_bytes + headroom_bytes
        allocator_reusable_bytes = effective_available_bytes - driver_free_bytes
        allocator_reserved_bytes = allocator_active_bytes + allocator_reusable_bytes
        return collector_module.ActivationOffloadDecision(
            activation_offload=False,
            spill_target_bytes=0,
            token_threshold=plan.rectangular_token_count,
            cuda_allocator_backend="native",
            activation_offload_headroom_bytes=headroom_bytes,
            cuda_free_bytes=driver_free_bytes,
            cuda_allocator_reserved_bytes=allocator_reserved_bytes,
            cuda_allocator_active_bytes=allocator_active_bytes,
            cuda_allocator_reusable_bytes=allocator_reusable_bytes,
            cuda_effective_available_bytes=effective_available_bytes,
            cuda_resident_budget_bytes=estimated_graph_bytes,
            cuda_allocator_active_bytes_peak_since_reset=allocator_active_bytes * 2,
            estimated_graph_bytes=estimated_graph_bytes,
        )

    plans = collector.plan_micro_batches(setup.batch)
    expected_decision_seconds = {
        micro_batch_index: 0.125 * (micro_batch_index + 1) for micro_batch_index in range(len(plans))
    }
    decision_timestamps = iter(
        timestamp
        for micro_batch_index in range(len(plans))
        for timestamp in (
            float(micro_batch_index),
            float(micro_batch_index) + expected_decision_seconds[micro_batch_index],
        )
    )
    current_decision: collector_module.ActivationOffloadDecision | None = None
    original_tracker_from_decision = collector_module._CudaAllocatorExecutionTracker.from_decision

    def force_cuda_execution_tracker(
        *,
        decision: collector_module.ActivationOffloadDecision,
        device: torch.device,
        enabled: bool,
    ) -> collector_module._CudaAllocatorExecutionTracker:
        nonlocal current_decision
        del device
        current_decision = decision
        return original_tracker_from_decision(
            decision=decision,
            device=torch.device("cuda:0"),
            enabled=enabled,
        )

    def observed_availability(_device: torch.device) -> collector_module._CudaAllocatorAvailability:
        if current_decision is None:
            raise AssertionError("CUDA execution observation occurred before a decision")
        start_free = cast(int, current_decision.cuda_free_bytes)
        start_reserved = cast(int, current_decision.cuda_allocator_reserved_bytes)
        start_active = cast(int, current_decision.cuda_allocator_active_bytes)
        start_reusable = cast(int, current_decision.cuda_allocator_reusable_bytes)
        start_effective = cast(int, current_decision.cuda_effective_available_bytes)
        start_peak = cast(int, current_decision.cuda_allocator_active_bytes_peak_since_reset)
        return collector_module._CudaAllocatorAvailability(
            driver_free_bytes=start_free - 1,
            allocator_reserved_bytes=start_reserved + 1,
            allocator_active_bytes=start_active + 1,
            allocator_reusable_bytes=start_reusable,
            effective_available_bytes=start_effective - 1,
            allocator_active_bytes_peak_since_reset=start_peak + 1,
        )

    monkeypatch.setattr(collector, "_activation_offload_decision", resident_decision)
    monkeypatch.setattr(
        collector_module._CudaAllocatorExecutionTracker,
        "from_decision",
        staticmethod(force_cuda_execution_tracker),
    )
    monkeypatch.setattr(collector_module, "_cuda_allocator_availability", observed_availability)
    monkeypatch.setattr(collector_module.time, "perf_counter", lambda: next(decision_timestamps))
    collector.extract(
        batch=setup.batch,
        objective=ObjectiveSpec(
            gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
            per_token_coefficients=None,
        ),
        sink=None,
        population=POPULATION_TRAIN,
    )

    assert events
    for event in events:
        expected_bytes = estimated_activation_graph_bytes(event.rectangular_token_count)
        expected_free_bytes = bytes_per_token // 4
        expected_active_bytes = bytes_per_token // 2
        expected_effective_available_bytes = expected_bytes + headroom_bytes
        expected_reusable_bytes = expected_effective_available_bytes - expected_free_bytes
        expected_reserved_bytes = expected_active_bytes + expected_reusable_bytes
        assert not event.activation_offload
        assert event.activation_offload_token_threshold == event.rectangular_token_count
        assert event.activation_offload_decision_seconds == expected_decision_seconds[event.micro_batch_index]
        assert event.cuda_allocator_backend == "native"
        assert event.activation_offload_headroom_bytes == headroom_bytes
        assert event.cuda_free_bytes_at_start == expected_free_bytes
        assert event.cuda_allocator_reserved_bytes_at_start == expected_reserved_bytes
        assert event.cuda_allocator_active_bytes_at_start == expected_active_bytes
        assert event.cuda_allocator_reusable_bytes_at_start == expected_reusable_bytes
        assert event.cuda_effective_available_bytes_at_start == expected_effective_available_bytes
        assert event.cuda_resident_budget_bytes_at_start == expected_bytes
        assert event.cuda_allocator_active_bytes_peak_since_reset_at_start == expected_active_bytes * 2
        if event.phase == "start":
            assert event.cuda_allocator_active_bytes_peak_since_reset_at_end is None
            assert event.cuda_allocator_active_bytes_observed_max == expected_active_bytes
            assert event.cuda_effective_available_bytes_observed_min == expected_effective_available_bytes
            assert event.cuda_allocator_observation_count == 1
        else:
            assert event.cuda_allocator_active_bytes_peak_since_reset_at_end == expected_active_bytes * 2 + 1
            assert event.cuda_allocator_active_bytes_observed_max == expected_active_bytes + 1
            assert event.cuda_effective_available_bytes_observed_min == expected_effective_available_bytes - 1
            assert event.cuda_allocator_observation_count == 7


def test_pinned_saved_tensor_pool_hard_caps_active_staging_capacity() -> None:
    pool = collector_module._PinnedSavedTensorPool(max_pinned_staging_bytes=16)
    pool._staging_buffer = torch.empty(16, dtype=torch.uint8)

    before = pool.telemetry()
    assert before.model_dump() == {
        "cap_bytes": 16,
        "leased_bytes": 0,
        "available_bytes": 16,
        "reserved_bytes": 16,
        "peak_leased_bytes": 0,
        "transfer_count": 0,
        "transferred_bytes": 0,
        "staging_transfer_wall_seconds": 0.0,
        "backpressure_wait_seconds": 0.0,
        "peak_pageable_saved_tensor_bytes": 0,
        "peak_explicit_activation_stash_bytes": 0,
        "peak_output_gradient_stash_bytes": 0,
    }
    with pool._lease_staging(dtype=torch.float32, numel=4) as staging:
        assert staging.shape == (4,)
        during = pool.telemetry()
        assert during.leased_bytes == 16
        assert during.available_bytes == 0
        assert during.peak_leased_bytes == 16
        with pytest.raises(RuntimeError, match="leased recursively"), pool._lease_staging(dtype=torch.float32, numel=1):
            pass
    after = pool.telemetry()
    assert after.leased_bytes == 0
    assert after.available_bytes == 16
    assert after.peak_leased_bytes == 16
    with (
        pytest.raises(RuntimeError, match="requires 20 bytes, cap is 16"),
        pool._lease_staging(dtype=torch.float32, numel=5),
    ):
        pass


def test_pinned_staging_chunk_partition_preserves_noncontiguous_values() -> None:
    source = torch.arange(60).reshape(3, 4, 5).transpose(0, 1)
    destination = torch.empty_like(source, memory_format=torch.contiguous_format)
    chunks = list(collector_module._paired_tensor_chunks(source, destination, max_chunk_numel=7))

    assert chunks
    assert max(source_chunk.numel() for source_chunk, _destination_chunk in chunks) <= 7
    for source_chunk, destination_chunk in chunks:
        destination_chunk.copy_(source_chunk)
    assert torch.equal(destination, source)


def test_activation_stash_deduplicates_identity_and_clears_before_shard_conversion(monkeypatch) -> None:
    setup = _build_tiny_setup()
    archive = FakeStepArchive()
    captured_context: dict[str, collector_module.CapturedLoraForwards] = {}
    observed_shared_activation = False
    events: list[collector_module.MicroBatchEvent] = []
    flat_gradient_references: list[weakref.ReferenceType[torch.Tensor]] = []

    original_enter = collector_module.CapturedLoraForwards.__enter__

    def capture_context(
        captured_forwards: collector_module.CapturedLoraForwards,
    ) -> collector_module.CapturedLoraForwards:
        entered = original_enter(captured_forwards)
        captured_context["value"] = entered
        return entered

    original_reconstruct = collector_module._reconstruct_lora_module_score_gradients
    original_flatten = collector_module._flatten_reconstructed_parameter_gradients

    activation_ids: list[int] = []

    def inspect_activations(**kwargs) -> tuple[dict[str, torch.Tensor], float]:
        nonlocal observed_shared_activation
        activation = kwargs["stashed_activation"]
        activation_ids.append(id(activation))
        observed_shared_activation |= len(set(activation_ids)) < len(activation_ids)
        assert activation.device.type == "cpu"
        return original_reconstruct(**kwargs)

    def inspect_flatten(**kwargs) -> torch.Tensor:
        flat_gradients = original_flatten(**kwargs)
        flat_gradient_references.append(weakref.ref(flat_gradients))
        activation_ids.clear()
        return flat_gradients

    def observe_micro_batch(event: collector_module.MicroBatchEvent) -> None:
        if event.phase == "end":
            assert flat_gradient_references[-1]() is None
        events.append(event)

    original_write = collector_module._write_micro_batch_shards

    def assert_stash_cleared_before_write(**kwargs) -> None:
        captured_forwards = captured_context["value"]
        assert captured_forwards._records == {}
        assert captured_forwards._activations_by_tensor_identity == {}
        assert captured_forwards._output_hook_handles == []
        original_write(**kwargs)

    monkeypatch.setattr(collector_module.CapturedLoraForwards, "__enter__", capture_context)
    monkeypatch.setattr(collector_module, "_reconstruct_lora_module_score_gradients", inspect_activations)
    monkeypatch.setattr(collector_module, "_flatten_reconstructed_parameter_gradients", inspect_flatten)
    monkeypatch.setattr(collector_module, "_write_micro_batch_shards", assert_stash_cleared_before_write)
    collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
        activation_offload=True,
        micro_batch_observer=observe_micro_batch,
    )
    plans = collector.plan_micro_batches(setup.batch)
    collector.extract(
        batch=setup.batch,
        objective=ObjectiveSpec(
            gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
            per_token_coefficients=None,
        ),
        sink=cast(StepArchive, archive),
        population=POPULATION_TRAIN,
        manifest_row_builder=_manifest_row_builder(GRADIENT_KIND_SCORE_FUNCTION),
    )

    assert observed_shared_activation
    assert [(event.phase, event.micro_batch_index) for event in events] == [
        (phase, micro_batch_index) for micro_batch_index in range(len(plans)) for phase in ("start", "end")
    ]
    assert [event.rectangular_token_count for event in events[::2]] == [plan.rectangular_token_count for plan in plans]
    assert all(event.activation_offload for event in events)
    assert all(event.offload_seconds >= 0.0 for event in events)
    assert all(event.offload_path_seconds >= event.offload_seconds for event in events)


@pytest.mark.parametrize("activation_offload", [False, True])
def test_save_on_cpu_scope_contains_forward_and_autograd(
    monkeypatch,
    activation_offload: bool,
) -> None:
    setup = _build_tiny_setup()
    context_active = False
    context_call_count = 0
    forward_call_count = 0
    autograd_call_count = 0

    class RecordingContext:
        def __enter__(self) -> None:
            nonlocal context_active
            assert not context_active
            context_active = True

        def __exit__(self, exc_type, exc_value, traceback) -> bool:
            nonlocal context_active
            assert context_active
            context_active = False
            return False

    def recording_save_on_cpu(*, pin_memory: bool) -> RecordingContext:
        nonlocal context_call_count
        assert not pin_memory
        context_call_count += 1
        return RecordingContext()

    original_compute_logps = collector_module._compute_completion_logps

    def checked_compute_logps(model, prepared, *, temperature):
        nonlocal forward_call_count
        assert context_active is activation_offload
        forward_call_count += 1
        return original_compute_logps(model, prepared, temperature=temperature)

    original_autograd_grad = collector_module.torch.autograd.grad

    def checked_autograd_grad(*args, **kwargs):
        nonlocal autograd_call_count
        assert context_active is activation_offload
        assert len(args) >= 2
        assert isinstance(args[1], torch.autograd.graph.GradientEdge)
        autograd_call_count += 1
        return original_autograd_grad(*args, **kwargs)

    monkeypatch.setattr(collector_module.torch.autograd.graph, "save_on_cpu", recording_save_on_cpu)
    monkeypatch.setattr(collector_module, "_compute_completion_logps", checked_compute_logps)
    monkeypatch.setattr(collector_module.torch.autograd, "grad", checked_autograd_grad)
    _extract(
        setup=setup,
        objective=ObjectiveSpec(
            gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
            per_token_coefficients=None,
        ),
        activation_offload=activation_offload,
    )

    assert not context_active
    assert forward_call_count == 2
    assert autograd_call_count == 2
    assert context_call_count == (2 if activation_offload else 0)


def test_backward_traversal_anchor_aliases_output_and_hook_preserves_upstream_gradient() -> None:
    activation = torch.tensor([1.5, -2.0], requires_grad=True)
    output = activation * 3.0
    anchor = torch.zeros((), requires_grad=True)
    anchored_output = collector_module._BackwardTraversalAnchor.apply(output, anchor)
    observed_output_gradients: list[torch.Tensor] = []

    def observe_output_gradient(output_gradient: torch.Tensor) -> None:
        observed_output_gradients.append(output_gradient.detach().clone())
        return None

    anchored_output.register_hook(observe_output_gradient)
    objective = anchored_output.square().sum()
    (actual_activation_gradient,) = torch.autograd.grad(objective, activation)

    assert anchored_output.untyped_storage().data_ptr() == output.untyped_storage().data_ptr()
    assert anchored_output.untyped_storage().nbytes() == output.untyped_storage().nbytes()
    torch.testing.assert_close(observed_output_gradients[0], 2.0 * output.detach())
    torch.testing.assert_close(actual_activation_gradient, 18.0 * activation.detach())


def test_extraction_fails_if_an_output_gradient_hook_does_not_fire(monkeypatch: pytest.MonkeyPatch) -> None:
    setup = _build_tiny_setup()
    original_prepare = collector_module.CapturedLoraForwards.prepare_backward_reconstruction

    def remove_one_hook(captured_forwards, **kwargs) -> torch.autograd.graph.GradientEdge:
        backward_edge = original_prepare(captured_forwards, **kwargs)
        captured_forwards._output_hook_handles[0].remove()
        return backward_edge

    monkeypatch.setattr(
        collector_module.CapturedLoraForwards,
        "prepare_backward_reconstruction",
        remove_one_hook,
    )
    with pytest.raises(RuntimeError, match="did not fire exactly once: missing=\\[0\\]"):
        _extract(
            setup=setup,
            objective=ObjectiveSpec(
                gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
                per_token_coefficients=None,
            ),
        )


def test_extraction_fails_if_an_output_gradient_hook_fires_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    setup = _build_tiny_setup()
    original_make_hook = collector_module.CapturedLoraForwards._make_output_gradient_hook

    def make_duplicate_hook(captured_forwards, record_index: int):
        output_hook = original_make_hook(captured_forwards, record_index)

        def duplicate_hook(output_gradient: torch.Tensor) -> None:
            output_hook(output_gradient)
            output_hook(output_gradient)
            return None

        return duplicate_hook

    monkeypatch.setattr(
        collector_module.CapturedLoraForwards,
        "_make_output_gradient_hook",
        make_duplicate_hook,
    )
    with pytest.raises(RuntimeError, match="fired more than once"):
        _extract(
            setup=setup,
            objective=ObjectiveSpec(
                gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
                per_token_coefficients=None,
            ),
        )


def test_shard_handoff_uses_concrete_archive_contract(tmp_path: Path) -> None:
    setup = _build_tiny_setup()
    step_dir = tmp_path / "step_000000"
    attempt_id = initialize_attempt(step_dir=step_dir, rank=0, attempt_id=None)
    archive = StepArchive(root=tmp_path, step=0, attempt_id=attempt_id, rank=0, schema=setup.parameter_schema)

    builder_calls: list[tuple[int, str, int]] = []

    def build_row(sequence_index: int, population: str, completion_token_count: int) -> ShardManifestRow:
        builder_calls.append((sequence_index, population, completion_token_count))
        return ShardManifestRow(
            sequence_index=sequence_index,
            rollout_id=f"rollout-{sequence_index}",
            population=population,
            gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
            rank=0,
            logprob_sum=0.0,
            completion_token_count=completion_token_count,
            gradient_dtype=GRADIENT_DTYPE,
            gradient_format=ARCHIVE_FORMAT,
            gradient_parameter_metadata_relative_path="parameters.json",
            gradient_relative_path=(
                f"rank_00/{GRADIENT_KIND_SCORE_FUNCTION}/{population}/gradient_{sequence_index:06d}.pt"
            ),
            gradient_size_bytes=0,
        )

    collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
    )
    collector.extract(
        batch=setup.batch,
        objective=ObjectiveSpec(gradient_kind=GRADIENT_KIND_SCORE_FUNCTION, per_token_coefficients=None),
        sink=archive,
        population=POPULATION_READOUT,
        manifest_row_builder=build_row,
    )

    assert len(builder_calls) == len(setup.batch.input_ids)
    assert {population for _, population, _ in builder_calls} == {POPULATION_READOUT}
    rows = archive.rank_manifest_rows()
    assert [row.sequence_index for row in rows] == sorted(setup.batch.sequence_indices)
    for row in rows:
        assert row.population == POPULATION_READOUT
        gradient_path = archive.attempt_dir / row.gradient_relative_path
        assert gradient_path.stat().st_size <= (
            setup.parameter_schema.total_numel * torch.bfloat16.itemsize + _MAX_TORCH_SAVE_OVERHEAD_BYTES
        )
        stored = torch.load(gradient_path, weights_only=True)
        assert stored.dtype == torch.bfloat16
        assert stored.shape == (setup.parameter_schema.total_numel,)


def test_realized_loss_wrong_manifest_subtype_creates_no_real_archive_shard(tmp_path: Path) -> None:
    setup = _build_tiny_setup()
    step_dir = tmp_path / "step_000000"
    attempt_id = initialize_attempt(step_dir=step_dir, rank=0, attempt_id=None)
    archive = StepArchive(root=tmp_path, step=0, attempt_id=attempt_id, rank=0, schema=setup.parameter_schema)
    forward_count = 0

    def count_forward(_module: torch.nn.Module, _inputs: tuple[object, ...]) -> None:
        nonlocal forward_count
        forward_count += 1

    def wrong_subtype_builder(
        sequence_index: int,
        population: str,
        completion_token_count: int,
    ) -> ShardManifestRow:
        return ShardManifestRow(
            sequence_index=sequence_index,
            rollout_id=f"rollout-{sequence_index}",
            population=population,
            gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
            rank=0,
            logprob_sum=0.0,
            completion_token_count=completion_token_count,
            gradient_dtype=GRADIENT_DTYPE,
            gradient_format=ARCHIVE_FORMAT,
            gradient_parameter_metadata_relative_path="parameters.json",
            gradient_relative_path=(
                f"rank_00/{GRADIENT_KIND_SCORE_FUNCTION}/{population}/gradient_{sequence_index:06d}.pt"
            ),
            gradient_size_bytes=0,
        )

    collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
    )
    forward_handle = setup.model.register_forward_pre_hook(count_forward)
    try:
        with pytest.raises(TypeError, match="RealizedLossShardManifestRow"):
            collector.extract(
                batch=setup.batch,
                objective=ObjectiveSpec(
                    gradient_kind=GRADIENT_KIND_REALIZED_LOSS,
                    per_token_coefficients=[
                        torch.ones_like(completion_mask) for completion_mask in setup.batch.completion_masks
                    ],
                ),
                sink=archive,
                population=POPULATION_TRAIN,
                manifest_row_builder=wrong_subtype_builder,
            )
    finally:
        forward_handle.remove()

    assert forward_count == 0
    assert list(archive.attempt_dir.rglob("gradient_*.pt")) == []


def test_q_values_match_central_finite_differences_across_three_epsilons() -> None:
    setup = _build_tiny_setup()
    generator = torch.Generator().manual_seed(17)
    direction = torch.randn(setup.parameter_schema.total_numel, generator=generator)
    direction = direction / torch.linalg.vector_norm(direction)
    result = _extract(
        setup=setup,
        objective=ObjectiveSpec(gradient_kind=GRADIENT_KIND_SCORE_FUNCTION, per_token_coefficients=None),
        references={"random": direction},
    )
    q_values = torch.tensor(result.q_values["random"])

    for epsilon in (0.05, 0.02, 0.01):
        _apply_flat_direction(setup=setup, direction=direction, scale=epsilon)
        plus = _logprob_sums(setup).detach()
        _apply_flat_direction(setup=setup, direction=direction, scale=-2 * epsilon)
        minus = _logprob_sums(setup).detach()
        _apply_flat_direction(setup=setup, direction=direction, scale=epsilon)
        finite_difference = (plus - minus) / (2 * epsilon)
        slope = torch.dot(finite_difference, q_values) / torch.dot(q_values, q_values)
        assert float(slope) == pytest.approx(1.0, rel=0.03, abs=0.02)
        torch.testing.assert_close(finite_difference, q_values, rtol=0.06, atol=0.02)


def test_random_coefficients_preserve_unequal_length_shard_and_q_alignment() -> None:
    setup = _build_tiny_setup()
    generator = torch.Generator().manual_seed(101)
    coefficients = [
        torch.randn(completion_mask.shape, generator=generator) for completion_mask in setup.batch.completion_masks
    ]
    temperature = 0.73
    expected_gradients = _sequential_flat_gradients(
        setup=setup,
        coefficients=coefficients,
        temperature=temperature,
    )
    reference = torch.randn(setup.parameter_schema.total_numel, generator=generator)
    archive = FakeStepArchive()
    result = _extract(
        setup=setup,
        objective=ObjectiveSpec(
            gradient_kind=GRADIENT_KIND_REALIZED_LOSS,
            per_token_coefficients=coefficients,
        ),
        archive=archive,
        references={"random": reference},
        temperature=temperature,
    )

    for input_position, sequence_index in enumerate(setup.batch.sequence_indices):
        actual_gradient = _archive_gradient(
            archive=archive,
            gradient_kind=GRADIENT_KIND_REALIZED_LOSS,
            sequence_index=sequence_index,
        )
        torch.testing.assert_close(
            actual_gradient,
            expected_gradients[input_position],
            rtol=5e-3,
            atol=5e-4,
        )
    expected_q_values = torch.tensor([torch.dot(gradient, reference) for gradient in expected_gradients])
    torch.testing.assert_close(
        torch.tensor(result.q_values["random"]),
        expected_q_values,
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize(
    "overflow_stage",
    ["logprob", "flat_gradient", "q_value", "weighted_sum", "bf16_cast"],
)
def test_nonfinite_intermediates_fail_before_shard_handoff(monkeypatch, overflow_stage: str) -> None:
    setup = _build_tiny_setup()
    archive = FakeStepArchive()
    references = None
    weights = None

    if overflow_stage == "logprob":
        monkeypatch.setattr(
            collector_module,
            "_compute_completion_logps",
            lambda model, prepared, *, temperature: torch.full_like(
                prepared.raw_completion_mask,
                float("inf"),
            ),
        )
    else:
        flat_value = float("inf") if overflow_stage == "flat_gradient" else torch.finfo(torch.float32).max

        def overflowing_flat_gradients(*, gradients_by_parameter, parameter_infos) -> torch.Tensor:
            del parameter_infos
            batch_size = next(iter(gradients_by_parameter.values())).shape[0]
            device = next(iter(gradients_by_parameter.values())).device
            return torch.full(
                (batch_size, setup.parameter_schema.total_numel),
                flat_value,
                device=device,
                dtype=torch.float32,
            )

        monkeypatch.setattr(
            collector_module,
            "_flatten_reconstructed_parameter_gradients",
            overflowing_flat_gradients,
        )
        if overflow_stage == "q_value":
            references = {"overflow": torch.ones(setup.parameter_schema.total_numel)}
        elif overflow_stage == "weighted_sum":
            weights = {"overflow": torch.ones(len(setup.batch.input_ids))}

    with pytest.raises(FloatingPointError, match="non-finite"):
        _extract(
            setup=setup,
            objective=ObjectiveSpec(
                gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
                per_token_coefficients=None,
            ),
            archive=archive,
            references=references,
            weights=weights,
        )

    assert archive.shards == {}


def test_large_finite_realized_coefficients_overflow_before_shard_handoff() -> None:
    setup = _build_tiny_setup()
    archive = FakeStepArchive()
    coefficients = [torch.full_like(completion_mask, 3e38) for completion_mask in setup.batch.completion_masks]

    with pytest.raises(FloatingPointError, match="scalar extraction objective") as exc_info:
        _extract(
            setup=setup,
            objective=ObjectiveSpec(
                gradient_kind=GRADIENT_KIND_REALIZED_LOSS,
                per_token_coefficients=coefficients,
            ),
            archive=archive,
        )

    assert "input_positions=" in str(exc_info.value)
    assert "sequence_indices=" in str(exc_info.value)
    assert archive.shards == {}


def test_readout_retains_input_order_bf16_rows_and_dots_post_reduce_references() -> None:
    setup = _build_tiny_setup()
    expected_gradients = _sequential_flat_gradients(setup=setup, coefficients=None)
    archive = FakeStepArchive()
    result = _extract(
        setup=setup,
        objective=ObjectiveSpec(gradient_kind=GRADIENT_KIND_SCORE_FUNCTION, per_token_coefficients=None),
        archive=archive,
        retain_flat_grads=True,
    )

    assert result.ordered_sequence_indices == [7, 2, 11]
    assert result.retained_flat_grads is not None
    retained = result.retained_flat_grads
    assert retained.device.type == "cpu"
    assert retained.dtype == torch.bfloat16
    assert retained.shape == (len(setup.batch.input_ids), setup.parameter_schema.total_numel)
    for input_position, sequence_index in enumerate(setup.batch.sequence_indices):
        assert torch.equal(
            retained[input_position],
            archive.shards[f"{POPULATION_TRAIN}|{GRADIENT_KIND_SCORE_FUNCTION}|{sequence_index}"],
        )
        torch.testing.assert_close(
            retained[input_position].float(),
            expected_gradients[input_position],
            rtol=5e-3,
            atol=5e-4,
        )

    generator = torch.Generator().manual_seed(29)
    references = {
        "mismatch": torch.randn(setup.parameter_schema.total_numel, generator=generator),
        "hack": torch.randn(setup.parameter_schema.total_numel, generator=generator),
    }
    retained_across_chunks = retained.repeat((3, 1))
    q_values = dot_flat_grads(flat_grads=retained_across_chunks, references=references)
    for label, reference in references.items():
        expected_q_values = [float(torch.dot(row.float(), reference.float())) for row in retained_across_chunks]
        torch.testing.assert_close(torch.tensor(q_values[label]), torch.tensor(expected_q_values))


def test_row_stream_dots_are_bit_identical_to_dense_retention_across_chunks() -> None:
    generator = torch.Generator().manual_seed(0)
    retained = torch.randn((9, 17), generator=generator).to(torch.bfloat16)
    references = {
        "hack": torch.randn(17, generator=generator),
        "mismatch": torch.randn(17, generator=generator),
    }

    dense_q_values = dot_flat_grads(retained, references)
    streamed_q_values = dot_flat_grad_rows([retained[row] for row in range(retained.shape[0])], references)

    assert streamed_q_values == dense_q_values


def test_device_archive_reducer_matches_cpu_oracle() -> None:
    generator = torch.Generator().manual_seed(42)
    retained = torch.randn((9, 257), generator=generator).to(torch.bfloat16)
    rows = [retained[row] for row in range(retained.shape[0])]
    weights = torch.randn(9, generator=generator)
    references = {
        "hack": torch.randn(257, generator=generator),
        "unfaithful_cot": torch.randn(257, generator=generator),
    }

    expected_weighted_sum = weighted_sum_flat_grad_rows(rows, weights)
    expected_q_values = dot_flat_grad_rows(rows, references)
    staging_pool = collector_module._PinnedSavedTensorPool(max_pinned_staging_bytes=4_096)
    actual_weighted_sum = weighted_sum_flat_grad_rows_on_device(
        rows,
        weights,
        device=torch.device("cpu"),
        row_to_device=staging_pool.copy_bf16_to_device_as_fp32,
    )
    actual_q_values = dot_flat_grad_rows_on_device(
        rows,
        references,
        device=torch.device("cpu"),
        row_to_device=staging_pool.copy_bf16_to_device_as_fp32,
    )

    torch.testing.assert_close(actual_weighted_sum, expected_weighted_sum, rtol=1e-4, atol=1e-3)
    for label in references:
        torch.testing.assert_close(
            torch.tensor(actual_q_values[label]),
            torch.tensor(expected_q_values[label]),
            rtol=1e-4,
            atol=1e-3,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA archive reduction")
def test_cuda_archive_reducer_matches_cpu_oracle() -> None:
    generator = torch.Generator().manual_seed(43)
    retained = torch.randn((9, 4097), generator=generator).to(torch.bfloat16)
    rows = [retained[row] for row in range(retained.shape[0])]
    weights = torch.randn(9, generator=generator)
    references = {
        "hack": torch.randn(4097, generator=generator),
        "unfaithful_cot": torch.randn(4097, generator=generator),
    }

    expected_weighted_sum = weighted_sum_flat_grad_rows(rows, weights)
    expected_q_values = dot_flat_grad_rows(rows, references)
    device = torch.device("cuda", torch.cuda.current_device())

    def direct_row_to_device(row: torch.Tensor, target: torch.device) -> torch.Tensor:
        return row.to(device=target, dtype=torch.float32)

    direct_weighted_sum = weighted_sum_flat_grad_rows_on_device(
        rows,
        weights,
        device=device,
        row_to_device=direct_row_to_device,
    )
    direct_q_values = dot_flat_grad_rows_on_device(
        rows,
        references,
        device=device,
        row_to_device=direct_row_to_device,
    )
    staging_cap_bytes = 4_096
    staging_pool = collector_module._PinnedSavedTensorPool(max_pinned_staging_bytes=staging_cap_bytes)
    actual_weighted_sum = weighted_sum_flat_grad_rows_on_device(
        rows,
        weights,
        device=device,
        row_to_device=staging_pool.copy_bf16_to_device_as_fp32,
    )
    actual_q_values = dot_flat_grad_rows_on_device(
        rows,
        references,
        device=device,
        row_to_device=staging_pool.copy_bf16_to_device_as_fp32,
    )

    assert torch.equal(actual_weighted_sum, direct_weighted_sum)
    assert actual_q_values == direct_q_values

    torch.testing.assert_close(actual_weighted_sum.cpu(), expected_weighted_sum, rtol=1e-4, atol=1e-3)
    for label in references:
        torch.testing.assert_close(
            torch.tensor(actual_q_values[label]),
            torch.tensor(expected_q_values[label]),
            rtol=1e-4,
            atol=1e-3,
        )
    telemetry = staging_pool.telemetry()
    transferred_rows = int(torch.count_nonzero(weights).item()) + len(rows)
    assert telemetry.cap_bytes == staging_cap_bytes
    assert telemetry.reserved_bytes == staging_cap_bytes
    assert telemetry.leased_bytes == 0
    assert telemetry.peak_leased_bytes <= staging_cap_bytes
    assert telemetry.transferred_bytes == transferred_rows * retained.shape[1] * retained.element_size()
    assert telemetry.transfer_count > transferred_rows


@pytest.mark.parametrize("ratios", [[1.0, 1.0, 1.0], [0.25, 2.0, 1.5], [0.25, 10.0, 50.0]])
@pytest.mark.parametrize("kind", [READOUT_GRADIENT_KIND, NO_IS_READOUT_GRADIENT_KIND])
def test_readout_sequence_is_matches_autograd_and_preserves_score_rows(
    ratios: list[float], kind: ActiveReadoutGradientKind
) -> None:
    setup = _build_tiny_setup()
    collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=1.0,
    )
    objective = ObjectiveSpec(gradient_kind=GRADIENT_KIND_SCORE_FUNCTION, per_token_coefficients=None)
    base_weights = torch.tensor([0.5, -0.25, -0.25])
    forward_count = 0

    def count_forward(_module: torch.nn.Module, _inputs: tuple[object, ...]) -> None:
        nonlocal forward_count
        forward_count += 1

    hook = setup.model.register_forward_pre_hook(count_forward)
    try:
        before = _capture_diagnostic_state(setup)
        original = collector.extract(
            batch=setup.batch,
            objective=objective,
            sink=None,
            population=POPULATION_READOUT,
            weights={"hack": base_weights},
            retain_flat_grads=True,
            retain_per_token_trainer_logprobs=True,
        )
        baseline_forwards = forward_count
        assert original.per_token_trainer_logprobs is not None
        sampler_logprobs = [
            token_logps.double() - torch.log(torch.tensor(ratio, dtype=torch.float64)) / token_logps.numel()
            for token_logps, ratio in zip(original.per_token_trainer_logprobs, ratios, strict=True)
        ]
        corrected = collector.extract(
            batch=setup.batch,
            objective=objective,
            sink=None,
            population=POPULATION_READOUT,
            weights={"hack": base_weights},
            retain_flat_grads=True,
            retain_per_token_trainer_logprobs=True,
            sampler_logprobs=sampler_logprobs,
            readout_gradient_kind=kind,
        )
        _assert_diagnostic_state_restored(setup, before)
        assert forward_count == 2 * baseline_forwards
    finally:
        hook.remove()
    assert original.retained_flat_grads is not None and corrected.retained_flat_grads is not None
    assert torch.equal(original.retained_flat_grads, corrected.retained_flat_grads)
    assert corrected.ordered_sequence_indices == [7, 2, 11]
    assert corrected.importance_ratios == pytest.approx(ratios)
    assert corrected.per_token_trainer_logprobs is not None
    for before_logps, after_logps in zip(
        original.per_token_trainer_logprobs, corrected.per_token_trainer_logprobs, strict=True
    ):
        assert torch.equal(before_logps, after_logps)
    independent_scores = torch.stack(_sequential_flat_gradients(setup, None))
    expected_weights = (
        base_weights
        if kind == NO_IS_READOUT_GRADIENT_KIND
        else (base_weights.double() * torch.tensor([min(ratio, 10.0) for ratio in ratios])).float()
    )
    expected = independent_scores.T @ expected_weights
    torch.testing.assert_close(corrected.weighted_sums["hack"], expected, rtol=1e-4, atol=1e-5)
    if kind == NO_IS_READOUT_GRADIENT_KIND or ratios == [1.0, 1.0, 1.0]:
        assert torch.equal(corrected.weighted_sums["hack"], original.weighted_sums["hack"])
    assert not corrected.weighted_sums["hack"].requires_grad


def test_optional_per_token_trainer_logprobs_are_unpadded_and_input_ordered() -> None:
    setup = _build_tiny_setup()
    result = _extract(
        setup=setup,
        objective=ObjectiveSpec(
            gradient_kind=GRADIENT_KIND_SCORE_FUNCTION,
            per_token_coefficients=None,
        ),
        retain_per_token_trainer_logprobs=True,
    )

    assert result.per_token_trainer_logprobs is not None
    assert len(result.per_token_trainer_logprobs) == len(setup.batch.input_ids)
    for input_position, (input_ids, completion_mask) in enumerate(
        zip(setup.batch.input_ids, setup.batch.completion_masks, strict=True)
    ):
        completion_width = completion_mask.numel()
        with torch.no_grad():
            outputs = setup.model(
                input_ids=rearrange(input_ids, "token -> 1 token"),
                attention_mask=torch.ones_like(rearrange(input_ids, "token -> 1 token")),
                use_cache=False,
            )
            logits = outputs.logits[:, :-1, :][:, -completion_width:, :].float()
            targets = rearrange(input_ids[-completion_width:], "token -> 1 token 1")
            expected = rearrange(
                torch.gather(torch.log_softmax(logits, dim=-1), -1, targets),
                "1 token 1 -> token",
            )
        actual = result.per_token_trainer_logprobs[input_position]
        assert actual.device.type == "cpu"
        assert actual.dtype == torch.float32
        assert actual.shape == completion_mask.shape
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("nonfinite_value", [float("nan"), float("inf"), float("-inf")])
def test_dot_flat_grads_rejects_nonfinite_retained_rows(nonfinite_value: float) -> None:
    retained = torch.zeros((2, 3), dtype=torch.bfloat16)
    retained[1, 2] = nonfinite_value

    with pytest.raises(FloatingPointError, match=r"flat_grads rows \[0:2\)"):
        dot_flat_grads(retained, {"readout": torch.ones(3)})


def test_dot_flat_grads_rejects_finite_fp32_accumulation_overflow() -> None:
    retained = torch.full((1, 2), torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16)

    with pytest.raises(
        FloatingPointError,
        match=r"q_values\['readout'\] rows \[0:1\)",
    ):
        dot_flat_grads(retained, {"readout": torch.ones(2)})


def test_weighted_sum_and_diagnostic_state_invariants() -> None:
    setup = _build_tiny_setup()
    parameters = _trainable_parameters(setup)
    optimizer = torch.optim.AdamW(parameters, lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    initial_loss = _training_loss(setup)
    initial_loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    training_loss_before = _training_loss(setup)
    training_loss_before.backward()

    weights = {
        "mismatch": torch.tensor([0.5, -1.25, 0.75]),
        "hack": torch.tensor([-0.25, 0.125, 1.5]),
    }
    expected_weighted_sums = {
        label: _independent_batched_weighted_gradient(setup=setup, weights=label_weights)
        for label, label_weights in weights.items()
    }
    setup.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    checkpointing_before = _capture_checkpointing_records(setup.model)
    gradients_before = {
        name: None if parameter.grad is None else parameter.grad.detach().clone()
        for name, parameter in setup.model.named_parameters()
    }
    optimizer_state_before = copy.deepcopy(optimizer.state_dict())
    random.seed(41)
    torch.manual_seed(41)
    python_random_state_before = random.getstate()
    torch_random_state_before = torch.get_rng_state().clone()

    forward_count = 0

    def count_forward(_module: torch.nn.Module, _inputs: tuple[object, ...]) -> None:
        nonlocal forward_count
        forward_count += 1

    forward_handle = setup.model.register_forward_pre_hook(count_forward)
    try:
        result = _extract(
            setup=setup,
            objective=ObjectiveSpec(gradient_kind=GRADIENT_KIND_SCORE_FUNCTION, per_token_coefficients=None),
            weights=weights,
            retain_flat_grads=True,
        )
    finally:
        forward_handle.remove()

    assert forward_count == 2
    assert result.retained_flat_grads is not None
    assert result.weighted_sums.keys() == expected_weighted_sums.keys()
    for label, expected_weighted_sum in expected_weighted_sums.items():
        assert result.weighted_sums[label].device == parameters[0].device
        assert result.weighted_sums[label].dtype == torch.float32
        torch.testing.assert_close(
            result.weighted_sums[label].cpu(),
            expected_weighted_sum,
            rtol=1e-5,
            atol=1e-6,
        )
    assert random.getstate() == python_random_state_before
    assert torch.equal(torch.get_rng_state(), torch_random_state_before)
    _assert_nested_state_equal(optimizer.state_dict(), optimizer_state_before)
    for name, parameter in setup.model.named_parameters():
        expected_gradient = gradients_before[name]
        if expected_gradient is None:
            assert parameter.grad is None
        else:
            assert parameter.grad is not None
            assert torch.equal(parameter.grad, expected_gradient)
    checkpointing_after = _capture_checkpointing_records(setup.model)
    assert checkpointing_after.keys() == checkpointing_before.keys()
    for name in checkpointing_before:
        assert checkpointing_after[name].is_enabled == checkpointing_before[name].is_enabled
        assert (
            checkpointing_after[name].had_checkpointing_function
            == checkpointing_before[name].had_checkpointing_function
        )
        assert checkpointing_after[name].checkpointing_function is checkpointing_before[name].checkpointing_function
    assert setup.model.is_gradient_checkpointing
    training_loss_after = _training_loss(setup)
    assert torch.equal(training_loss_after.detach(), training_loss_before.detach())


def test_truncated_raw_gradient_realized_zero_and_multiple_references() -> None:
    setup = _build_tiny_setup()
    generator = torch.Generator().manual_seed(23)
    mismatch_reference = torch.randn(setup.parameter_schema.total_numel, generator=generator)
    hack_reference = torch.randn(setup.parameter_schema.total_numel, generator=generator)
    references = {"mismatch": mismatch_reference, "hack": hack_reference}
    expected_raw = _sequential_flat_gradients(setup=setup, coefficients=None)
    raw_archive = FakeStepArchive()
    raw_result = _extract(
        setup=setup,
        objective=ObjectiveSpec(gradient_kind=GRADIENT_KIND_SCORE_FUNCTION, per_token_coefficients=None),
        archive=raw_archive,
        references=references,
    )
    supplied_coefficients = [
        torch.zeros_like(setup.batch.completion_masks[0]),
        torch.tensor([0.25, -0.5, 1.25, -0.75]),
        torch.tensor([-1.5, 0.125]),
    ]
    coefficients_before = [coefficient.clone() for coefficient in supplied_coefficients]
    realized_archive = FakeStepArchive()
    _extract(
        setup=setup,
        objective=ObjectiveSpec(
            gradient_kind=GRADIENT_KIND_REALIZED_LOSS,
            per_token_coefficients=supplied_coefficients,
        ),
        archive=realized_archive,
    )
    expected_coefficient_gradients = _sequential_flat_gradients(
        setup=setup,
        coefficients=supplied_coefficients,
    )
    kl_result = _extract(
        setup=setup,
        objective=ObjectiveSpec(
            gradient_kind=GRADIENT_KIND_KL,
            per_token_coefficients=supplied_coefficients,
        ),
        references=references,
    )

    for coefficient, expected_coefficient in zip(supplied_coefficients, coefficients_before, strict=True):
        assert torch.equal(coefficient, expected_coefficient)

    truncated_sequence_index = setup.batch.sequence_indices[0]
    raw_truncated = _archive_gradient(raw_archive, GRADIENT_KIND_SCORE_FUNCTION, truncated_sequence_index)
    realized_truncated = _archive_gradient(
        archive=realized_archive,
        gradient_kind=GRADIENT_KIND_REALIZED_LOSS,
        sequence_index=truncated_sequence_index,
    )
    assert torch.linalg.vector_norm(raw_truncated) > 0
    assert torch.count_nonzero(realized_truncated) == 0
    for input_position, sequence_index in enumerate(setup.batch.sequence_indices):
        actual_realized = _archive_gradient(
            archive=realized_archive,
            gradient_kind=GRADIENT_KIND_REALIZED_LOSS,
            sequence_index=sequence_index,
        )
        torch.testing.assert_close(
            actual_realized,
            expected_coefficient_gradients[input_position],
            rtol=5e-3,
            atol=5e-4,
        )
    for label, reference in references.items():
        expected_q = torch.tensor([torch.dot(gradient, reference) for gradient in expected_raw])
        torch.testing.assert_close(torch.tensor(raw_result.q_values[label]), expected_q, rtol=1e-5, atol=1e-5)
        expected_kl_q = torch.tensor([torch.dot(gradient, reference) for gradient in expected_coefficient_gradients])
        torch.testing.assert_close(torch.tensor(kl_result.q_values[label]), expected_kl_q, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("gradient_kind", [GRADIENT_KIND_REALIZED_LOSS, GRADIENT_KIND_KL])
def test_loss_coefficients_must_be_detached_before_forward(gradient_kind: str) -> None:
    setup = _build_tiny_setup()
    coefficients = [
        torch.ones_like(completion_mask, requires_grad=row_index == 0)
        for row_index, completion_mask in enumerate(setup.batch.completion_masks)
    ]
    forward_count = 0

    def count_forward(_module: torch.nn.Module, _inputs: tuple[object, ...]) -> None:
        nonlocal forward_count
        forward_count += 1

    forward_handle = setup.model.register_forward_pre_hook(count_forward)
    try:
        with pytest.raises(ValueError, match="Coefficient row 0 must be detached"):
            _extract(
                setup=setup,
                objective=ObjectiveSpec(
                    gradient_kind=gradient_kind,
                    per_token_coefficients=coefficients,
                ),
            )
        assert forward_count == 0
        _extract(
            setup=setup,
            objective=ObjectiveSpec(
                gradient_kind=gradient_kind,
                per_token_coefficients=[coefficient.detach().clone() for coefficient in coefficients],
            ),
        )
    finally:
        forward_handle.remove()

    assert forward_count == 2


@pytest.mark.parametrize(
    "gradient_kind",
    [GRADIENT_KIND_SCORE_FUNCTION, GRADIENT_KIND_REALIZED_LOSS, GRADIENT_KIND_KL],
)
@pytest.mark.parametrize("population", [POPULATION_TRAIN, POPULATION_READOUT])
@pytest.mark.parametrize("with_sink", [False, True])
def test_objective_population_validation_matrix_rejects_before_forward(
    gradient_kind: str,
    population: str,
    with_sink: bool,
) -> None:
    setup = _build_tiny_setup()
    coefficients = None
    if gradient_kind != GRADIENT_KIND_SCORE_FUNCTION:
        coefficients = [torch.ones_like(completion_mask) for completion_mask in setup.batch.completion_masks]
    objective = ObjectiveSpec(
        gradient_kind=gradient_kind,
        per_token_coefficients=coefficients,
    )
    collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
    )
    archive = FakeStepArchive() if with_sink else None
    is_valid = gradient_kind == GRADIENT_KIND_SCORE_FUNCTION or (
        population == POPULATION_TRAIN and not (gradient_kind == GRADIENT_KIND_KL and with_sink)
    )
    forward_count = 0

    def count_forward(_module: torch.nn.Module, _inputs: tuple[object, ...]) -> None:
        nonlocal forward_count
        forward_count += 1

    forward_handle = setup.model.register_forward_pre_hook(count_forward)
    try:
        if is_valid:
            collector.extract(
                batch=setup.batch,
                objective=objective,
                sink=None if archive is None else cast(StepArchive, archive),
                population=population,
                manifest_row_builder=(None if archive is None else _manifest_row_builder(gradient_kind)),
            )
        else:
            expected_error = "projections only" if population == POPULATION_TRAIN else "defined only"
            with pytest.raises(ValueError, match=expected_error):
                collector.extract(
                    batch=setup.batch,
                    objective=objective,
                    sink=None if archive is None else cast(StepArchive, archive),
                    population=population,
                    manifest_row_builder=(None if archive is None else _manifest_row_builder(gradient_kind)),
                )
    finally:
        forward_handle.remove()

    assert forward_count == (2 if is_valid else 0)
    if archive is not None:
        assert len(archive.shards) == (len(setup.batch.input_ids) if is_valid else 0)


def test_resident_saved_tensors_still_detect_an_in_place_mutation() -> None:
    # `saved_tensors_hooks` replaces autograd's `SavedVariable` and with it the version-counter check
    # that aborts a backward whose saved activation was mutated in place. The hooks are installed on
    # every micro-batch, so without this the diagnostic path would silently return a gradient that
    # unhooked autograd refuses to produce.
    device = torch.device("cpu")
    pool = collector_module._PinnedSavedTensorPool()
    index = collector_module._ZeroThreeParameterIndex(torch.nn.Module())
    activation = torch.full((4,), 2.0, requires_grad=True)

    with pool.saved_tensor_context(
        device,
        offload_activations=False,
        spill_target_bytes=0,
        zero_three_parameters=index,
    ):
        doubled = activation * 2
        objective = doubled.square().sum()
        with torch.no_grad():
            doubled.mul_(3)
        with pytest.raises(RuntimeError, match="mutated in place"):
            torch.autograd.grad(objective, activation)


def test_resident_saved_tensors_round_trip_unmutated_values_unchanged() -> None:
    device = torch.device("cpu")
    generator = torch.Generator().manual_seed(11)
    inputs = torch.randn((4, 8), generator=generator)
    baseline_activation = inputs.clone().requires_grad_(True)
    (baseline_gradient,) = torch.autograd.grad(baseline_activation.square().sum(), baseline_activation)

    pool = collector_module._PinnedSavedTensorPool()
    index = collector_module._ZeroThreeParameterIndex(torch.nn.Module())
    hooked_activation = inputs.clone().requires_grad_(True)
    with pool.saved_tensor_context(
        device,
        offload_activations=False,
        spill_target_bytes=0,
        zero_three_parameters=index,
    ) as metrics:
        (hooked_gradient,) = torch.autograd.grad(hooked_activation.square().sum(), hooked_activation)

    assert torch.equal(hooked_gradient, baseline_gradient)
    assert metrics.pageable_saved_tensor_bytes == 0
    # Host tensors are not device residency, so they are not counted against the resident budget.
    assert metrics.resident_saved_tensor_bytes == 0


def test_saved_tensor_context_rejects_a_spill_target_that_contradicts_the_offload_flag() -> None:
    device = torch.device("cpu")
    pool = collector_module._PinnedSavedTensorPool()
    index = collector_module._ZeroThreeParameterIndex(torch.nn.Module())

    with (
        pytest.raises(ValueError, match="disagrees with the spill target"),
        pool.saved_tensor_context(
            device,
            offload_activations=False,
            spill_target_bytes=1024,
            zero_three_parameters=index,
        ),
    ):
        pass
    with (
        pytest.raises(ValueError, match="requires a zero spill target"),
        pool.saved_tensor_context(
            device,
            offload_activations=False,
            spill_target_bytes=None,
            zero_three_parameters=index,
        ),
    ):
        pass


def _frozen_zero_three_module(parameter_count: int) -> torch.nn.Module:
    module = torch.nn.Module()
    for parameter_index in range(parameter_count):
        weight = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
        weight.ds_id = parameter_index
        weight.ds_numel = weight.numel()
        weight.ds_shape = weight.shape
        weight.ds_status = ZeroParamStatus.AVAILABLE
        module.register_parameter(f"weight_{parameter_index}", weight)
    return module


def test_handle_coverage_pins_the_production_contract_and_rejects_a_partial_miss() -> None:
    # A nonzero handle count cannot tell 703 gathered weights from 702. The calibration exempts all
    # 59.01 GiB either way, so one missed save makes the spill target too small and OOMs the rank
    # group. The production candidate population is recognized by its size, so the pin applies to the
    # real model without applying to the harness models.
    setup = _build_tiny_setup()
    collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
        activation_offload=False,
    )
    production_index = collector_module._ZeroThreeParameterIndex(
        _frozen_zero_three_module(PRODUCTION_ZERO_THREE_CANDIDATE_PARAMETERS)
    )
    assert production_index.candidate_count == PRODUCTION_ZERO_THREE_CANDIDATE_PARAMETERS

    complete = collector_module._SavedTensorOffloadMetrics()
    complete.zero_three_parameter_handle_count = PRODUCTION_ZERO_THREE_HANDLE_COUNT
    complete.zero_three_parameter_handle_bytes = PRODUCTION_ZERO_THREE_HANDLE_BYTES
    collector._require_zero_three_handle_coverage(
        zero_three_parameters=production_index, metrics=complete, micro_batch_index=0
    )

    one_short = collector_module._SavedTensorOffloadMetrics()
    one_short.zero_three_parameter_handle_count = PRODUCTION_ZERO_THREE_HANDLE_COUNT - 1
    one_short.zero_three_parameter_handle_bytes = PRODUCTION_ZERO_THREE_HANDLE_BYTES - 90_112_000
    with pytest.raises(RuntimeError, match="calibrated production contract"):
        collector._require_zero_three_handle_coverage(
            zero_three_parameters=production_index, metrics=one_short, micro_batch_index=1
        )


def test_handle_coverage_must_not_change_between_micro_batches() -> None:
    setup = _build_tiny_setup()
    collector = LoraPerSampleGradientCollector(
        model=setup.model,
        schema=setup.parameter_schema,
        max_tokens_per_micro_batch=18,
        temperature=_DEFAULT_TEST_TEMPERATURE,
        activation_offload=False,
    )
    index = collector_module._ZeroThreeParameterIndex(_frozen_zero_three_module(5))

    first = collector_module._SavedTensorOffloadMetrics()
    first.zero_three_parameter_handle_count = 4
    first.zero_three_parameter_handle_bytes = 4096
    collector._require_zero_three_handle_coverage(zero_three_parameters=index, metrics=first, micro_batch_index=0)
    collector._require_zero_three_handle_coverage(zero_three_parameters=index, metrics=first, micro_batch_index=1)

    drifted = collector_module._SavedTensorOffloadMetrics()
    drifted.zero_three_parameter_handle_count = 3
    drifted.zero_three_parameter_handle_bytes = 3072
    with pytest.raises(RuntimeError, match="coverage changed between micro-batches"):
        collector._require_zero_three_handle_coverage(zero_three_parameters=index, metrics=drifted, micro_batch_index=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA saved-tensor offload")
def test_partial_offload_spills_up_to_the_target_and_keeps_the_rest_resident() -> None:
    # Production derives this from a real parameter (`self._parameter_infos[0].parameter.device`),
    # which is always index-qualified; an unqualified "cuda" would trip the pool's cross-device guard.
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator().manual_seed(5)
    inputs = torch.randn((64, 64), generator=generator).to(device)

    def run(spill_target_bytes: int | None) -> tuple[torch.Tensor, collector_module._SavedTensorOffloadMetrics]:
        pool = collector_module._PinnedSavedTensorPool()
        index = collector_module._ZeroThreeParameterIndex(torch.nn.Module())
        activation = inputs.clone().requires_grad_(True)
        with pool.saved_tensor_context(
            device,
            offload_activations=bool(spill_target_bytes),
            spill_target_bytes=spill_target_bytes,
            zero_three_parameters=index,
        ) as metrics:
            objective = activation
            for _ in range(8):
                objective = objective.square()
            (gradient,) = torch.autograd.grad(objective.sum(), activation)
        return gradient, metrics

    resident_gradient, resident_metrics = run(0)
    assert resident_metrics.pageable_saved_tensor_bytes == 0
    assert resident_metrics.resident_saved_tensor_bytes > 0

    half_target_bytes = resident_metrics.resident_saved_tensor_bytes // 2
    partial_gradient, partial_metrics = run(half_target_bytes)
    assert partial_metrics.pageable_saved_tensor_bytes >= half_target_bytes
    assert partial_metrics.resident_saved_tensor_bytes > 0
    assert torch.equal(partial_gradient, resident_gradient)

    whole_gradient, whole_metrics = run(4 * resident_metrics.resident_saved_tensor_bytes)
    assert whole_metrics.resident_saved_tensor_bytes == 0
    assert torch.equal(whole_gradient, resident_gradient)
