from __future__ import annotations

import importlib
from collections.abc import Iterator, Sequence
from functools import cache
from typing import Protocol, cast

import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

from rl_diversity_toy_companies.rl.constants import (
    LIGER_IGNORE_INDEX,
    MAX_GRPO_MICRO_BATCH_TOKENS,
)

type MetadataValue = float | int | str | bool | None
PER_ROLLOUT_VANILLA_CE_CHUNK_TOKENS = 32
SHORT_SEQUENCE_SINGLETON_MICRO_BATCH_SIZE = 1
SHORT_SEQUENCE_PAIRED_MICRO_BATCH_SIZE = 2


class LigerFusedLinearCrossEntropyLossFn(Protocol):
    def __call__(
        self,
        weight: torch.Tensor,
        input: torch.Tensor,
        target: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor: ...


class LigerFusedLinearCrossEntropyLossFactory(Protocol):
    def __call__(
        self, ignore_index: int, reduction: str, accum_dtype: torch.dtype
    ) -> LigerFusedLinearCrossEntropyLossFn: ...


@cache
def _get_liger_fused_linear_cross_entropy_loss() -> LigerFusedLinearCrossEntropyLossFactory:
    module = importlib.import_module("liger_kernel.transformers.fused_linear_cross_entropy")
    return cast(LigerFusedLinearCrossEntropyLossFactory, module.LigerFusedLinearCrossEntropyLoss)


class GRPOSequenceExample(BaseModel):
    prompt_tokens: list[int]
    completion_tokens: list[int]
    advantage: float
    sampled_logprobs: list[float] | None = None
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)

    def model_post_init(self, __context: object) -> None:
        if not self.completion_tokens:
            raise ValueError("completion_tokens must be non-empty")
        if len(self.prompt_tokens) + len(self.completion_tokens) < 2:
            raise ValueError("prompt_tokens + completion_tokens must contain at least two tokens")
        if self.sampled_logprobs is not None and len(self.sampled_logprobs) != len(self.completion_tokens):
            raise ValueError("sampled_logprobs must align with completion_tokens")

    @property
    def full_tokens(self) -> list[int]:
        return [*self.prompt_tokens, *self.completion_tokens]


class GRPOMicroBatch(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    input_ids: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor
    completion_mask: torch.Tensor
    advantages: torch.Tensor


class GRPOLossResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    loss: torch.Tensor
    total_sequences: int
    total_completion_tokens: int
    sequence_log_prob_sums: list[float]
    sequence_losses: list[float]
    current_completion_log_probs: list[list[float]]


class GRPOPerSequenceLossMicroBatch(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    original_indices: list[int]
    per_sequence_log_prob_sums: torch.Tensor
    # For a backward pass of the whole micro-batch. One sequence by itself goes through `sequence_loss`.
    per_sequence_losses: torch.Tensor
    # The per-rollout iterator fills this; the training iterator leaves it None.
    separate_sequence_losses: list[torch.Tensor] | None
    token_log_probs: torch.Tensor | None
    completion_mask: torch.Tensor

    def sequence_loss(self, position: int) -> torch.Tensor:
        # The loss to backpropagate for one sequence by itself. Backpropagating an entry of the stacked
        # `per_sequence_losses` delivers a zero to every other sequence's loss node, and Liger's fused loss
        # multiplies its saved gradient in place by whatever arrives, unless that is exactly 1: the other
        # sequences' gradients are then zero when their own backward pass comes. On CUDA the separate losses
        # share only the decoder's graph. Backpropagate each at most once all the same: a second pass scales
        # the saved gradient again, which only a unit advantage leaves as it was.
        if self.separate_sequence_losses is None:
            raise ValueError("Only a micro-batch of the per-rollout iterator has a loss for one sequence by itself")
        return self.separate_sequence_losses[position]


def compute_advantages(reward_groups: Sequence[Sequence[float]]) -> list[torch.Tensor]:
    advantages: list[torch.Tensor] = []
    for reward_group in reward_groups:
        if not reward_group:
            raise ValueError("reward groups must be non-empty")
        rewards = torch.tensor(reward_group, dtype=torch.float32)
        centered_advantages = rewards - rewards.mean()
        advantages.append(centered_advantages / len(reward_group))
    return advantages


def collate_grpo_micro_batch(
    examples: Sequence[GRPOSequenceExample],
    device: torch.device,
    pad_token_id: int,
) -> GRPOMicroBatch:
    if not examples:
        raise ValueError("examples must be non-empty")

    input_sequences = [example.full_tokens[:-1] for example in examples]
    target_sequences = [example.full_tokens[1:] for example in examples]
    completion_masks = [_build_completion_mask(example) for example in examples]
    max_seq_len = max(len(sequence) for sequence in input_sequences)

    input_ids = torch.full((len(examples), max_seq_len), pad_token_id, dtype=torch.long, device=device)
    labels = torch.zeros((len(examples), max_seq_len), dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(examples), max_seq_len), dtype=torch.long, device=device)
    completion_mask_tensor = torch.zeros((len(examples), max_seq_len), dtype=torch.float32, device=device)

    for index, (input_sequence, target_sequence, completion_mask) in enumerate(
        zip(input_sequences, target_sequences, completion_masks, strict=True)
    ):
        seq_len = len(input_sequence)
        input_ids[index, :seq_len] = torch.tensor(input_sequence, dtype=torch.long, device=device)
        labels[index, :seq_len] = torch.tensor(target_sequence, dtype=torch.long, device=device)
        attention_mask[index, :seq_len] = 1
        completion_mask_tensor[index, :seq_len] = torch.tensor(completion_mask, dtype=torch.float32, device=device)

    advantages = torch.tensor([example.advantage for example in examples], dtype=torch.float32, device=device)
    return GRPOMicroBatch(
        input_ids=input_ids,
        labels=labels,
        attention_mask=attention_mask,
        completion_mask=completion_mask_tensor,
        advantages=advantages,
    )


def compute_grpo_loss(
    model: torch.nn.Module,
    examples: Sequence[GRPOSequenceExample],
    device: torch.device,
    pad_token_id: int,
    micro_batch_size: int = 3,
    max_micro_batch_tokens: int = MAX_GRPO_MICRO_BATCH_TOKENS,
    backward: bool = False,
) -> GRPOLossResult:
    """Compute the GRPO loss across micro-batches.

    When ``backward=True``, runs backward per micro-batch and frees each graph
    before moving to the next. The returned ``loss`` tensor is then a detached
    scalar (no autograd graph) and the caller must NOT call ``.backward()`` on
    it. This keeps peak activation memory bounded to a single micro-batch and
    is required for training runs that would otherwise OOM. The default
    ``backward=False`` preserves the original behavior (one combined backward
    by the caller) for testing / diagnostic use.
    """
    if not examples:
        raise ValueError("examples must be non-empty")
    if micro_batch_size <= 0:
        raise ValueError(f"micro_batch_size must be positive, got {micro_batch_size}")
    if max_micro_batch_tokens <= 0:
        raise ValueError(f"max_micro_batch_tokens must be positive, got {max_micro_batch_tokens}")

    loss_terms: list[torch.Tensor] = []
    loss_value_sum = 0.0
    sequence_log_prob_sums: list[float] = [0.0] * len(examples)
    sequence_losses: list[float] = [0.0] * len(examples)
    current_completion_log_probs: list[list[float]] = [[] for _ in examples]
    total_completion_tokens = 0

    for micro_batch_result in iter_grpo_per_sequence_loss_micro_batches(
        model=model,
        examples=examples,
        device=device,
        pad_token_id=pad_token_id,
        micro_batch_size=micro_batch_size,
        max_micro_batch_tokens=max_micro_batch_tokens,
        clear_cuda_cache_after_yield=False,
    ):
        micro_loss = micro_batch_result.per_sequence_losses.sum()

        for original_index, log_prob_sum in zip(
            micro_batch_result.original_indices,
            micro_batch_result.per_sequence_log_prob_sums.detach().cpu().tolist(),
            strict=True,
        ):
            sequence_log_prob_sums[original_index] = log_prob_sum
        for original_index, sequence_loss in zip(
            micro_batch_result.original_indices,
            micro_batch_result.per_sequence_losses.detach().cpu().tolist(),
            strict=True,
        ):
            sequence_losses[original_index] = sequence_loss
        total_completion_tokens += int(micro_batch_result.completion_mask.sum().item())

        if micro_batch_result.token_log_probs is not None:
            detached_log_probs = micro_batch_result.token_log_probs.detach().cpu()
            detached_masks = micro_batch_result.completion_mask.detach().cpu().bool()
            for original_index, seq_log_probs, seq_mask in zip(
                micro_batch_result.original_indices,
                detached_log_probs,
                detached_masks,
                strict=True,
            ):
                current_completion_log_probs[original_index] = seq_log_probs[seq_mask].tolist()

        if backward:
            micro_loss.backward()
            loss_value_sum += float(micro_loss.detach().cpu().item())
        else:
            loss_terms.append(micro_loss)

    if backward:
        total_loss = torch.tensor(loss_value_sum, dtype=torch.float32)
    else:
        total_loss = torch.stack(loss_terms).sum()
    return GRPOLossResult(
        loss=total_loss,
        total_sequences=len(examples),
        total_completion_tokens=total_completion_tokens,
        sequence_log_prob_sums=sequence_log_prob_sums,
        sequence_losses=sequence_losses,
        current_completion_log_probs=current_completion_log_probs,
    )


def iter_grpo_per_sequence_loss_micro_batches(
    model: torch.nn.Module,
    examples: Sequence[GRPOSequenceExample],
    device: torch.device,
    pad_token_id: int,
    micro_batch_size: int,
    max_micro_batch_tokens: int,
    clear_cuda_cache_after_yield: bool,
) -> Iterator[GRPOPerSequenceLossMicroBatch]:
    # Training path: fused Liger loss on CUDA (advantage-weighted, graph freed per micro-batch).
    yield from _iter_grpo_loss_micro_batches(
        model=model,
        examples=examples,
        device=device,
        pad_token_id=pad_token_id,
        micro_batch_size=micro_batch_size,
        max_micro_batch_tokens=max_micro_batch_tokens,
        clear_cuda_cache_after_yield=clear_cuda_cache_after_yield,
        is_per_rollout_loss_path=False,
    )


def iter_grpo_per_rollout_loss_micro_batches(
    model: torch.nn.Module,
    examples: Sequence[GRPOSequenceExample],
    device: torch.device,
    pad_token_id: int,
    micro_batch_size: int,
    max_micro_batch_tokens: int,
    clear_cuda_cache_after_yield: bool,
) -> Iterator[GRPOPerSequenceLossMicroBatch]:
    # Diagnostic path: per-rollout losses that can each be backwarded individually on CUDA, through the
    # yielded micro-batch's `sequence_loss`.
    yield from _iter_grpo_loss_micro_batches(
        model=model,
        examples=examples,
        device=device,
        pad_token_id=pad_token_id,
        micro_batch_size=micro_batch_size,
        max_micro_batch_tokens=max_micro_batch_tokens,
        clear_cuda_cache_after_yield=clear_cuda_cache_after_yield,
        is_per_rollout_loss_path=True,
    )


def _iter_grpo_loss_micro_batches(
    model: torch.nn.Module,
    examples: Sequence[GRPOSequenceExample],
    device: torch.device,
    pad_token_id: int,
    micro_batch_size: int,
    max_micro_batch_tokens: int,
    clear_cuda_cache_after_yield: bool,
    is_per_rollout_loss_path: bool,
) -> Iterator[GRPOPerSequenceLossMicroBatch]:
    if not examples:
        raise ValueError("examples must be non-empty")
    if micro_batch_size <= 0:
        raise ValueError(f"micro_batch_size must be positive, got {micro_batch_size}")
    if max_micro_batch_tokens <= 0:
        raise ValueError(f"max_micro_batch_tokens must be positive, got {max_micro_batch_tokens}")

    indexed_examples = sorted(enumerate(examples), key=lambda item: _model_forward_token_count(item[1]))
    for micro_batch_items in _iter_token_bounded_micro_batches(
        indexed_examples=indexed_examples,
        micro_batch_size=micro_batch_size,
        max_micro_batch_tokens=max_micro_batch_tokens,
    ):
        original_indices = [original_index for original_index, _example in micro_batch_items]
        micro_batch_examples = [example for _original_index, example in micro_batch_items]
        micro_batch = collate_grpo_micro_batch(
            examples=micro_batch_examples,
            device=device,
            pad_token_id=pad_token_id,
        )
        micro_loss: torch.Tensor | None = None
        separate_sequence_losses: list[torch.Tensor] | None = None
        if is_per_rollout_loss_path and device.type == "cuda":
            per_sequence_log_prob_sums, separate_sequence_losses = _compute_cuda_per_rollout_micro_batch_loss(
                model=model,
                micro_batch=micro_batch,
                max_logit_chunk_tokens=PER_ROLLOUT_VANILLA_CE_CHUNK_TOKENS,
            )
            per_sequence_losses = torch.stack(separate_sequence_losses)
            token_log_probs = None
        elif is_per_rollout_loss_path:
            micro_loss, per_sequence_log_prob_sums, per_sequence_losses, token_log_probs = (
                _compute_vanilla_micro_batch_loss(model=model, micro_batch=micro_batch)
            )
            # No Liger loss on this path, so the stacked tensor's entries can be backpropagated one at a time.
            separate_sequence_losses = list(per_sequence_losses.unbind())
        else:
            micro_loss, per_sequence_log_prob_sums, per_sequence_losses, token_log_probs = _compute_micro_batch_loss(
                model=model,
                micro_batch=micro_batch,
                use_liger=device.type == "cuda",
            )
        result = GRPOPerSequenceLossMicroBatch(
            original_indices=original_indices,
            per_sequence_log_prob_sums=per_sequence_log_prob_sums,
            per_sequence_losses=per_sequence_losses,
            separate_sequence_losses=separate_sequence_losses,
            token_log_probs=token_log_probs,
            completion_mask=micro_batch.completion_mask,
        )
        try:
            yield result
        finally:
            del result
            del micro_loss
            del per_sequence_log_prob_sums
            del per_sequence_losses
            del separate_sequence_losses
            del token_log_probs
            del micro_batch
            if clear_cuda_cache_after_yield and device.type == "cuda":
                torch.cuda.empty_cache()


def _iter_token_bounded_micro_batches(
    indexed_examples: Sequence[tuple[int, GRPOSequenceExample]],
    micro_batch_size: int,
    max_micro_batch_tokens: int,
) -> Iterator[list[tuple[int, GRPOSequenceExample]]]:
    current_batch: list[tuple[int, GRPOSequenceExample]] = []
    current_max_tokens = 0
    for indexed_example in indexed_examples:
        example_tokens = _model_forward_token_count(indexed_example[1])
        candidate_batch_size = len(current_batch) + 1
        candidate_max_tokens = max(current_max_tokens, example_tokens)
        scheduled_batch_size = _scheduled_micro_batch_size(
            micro_batch_size=micro_batch_size,
            candidate_max_tokens=candidate_max_tokens,
            max_micro_batch_tokens=max_micro_batch_tokens,
        )
        exceeds_count_limit = candidate_batch_size > scheduled_batch_size
        exceeds_token_limit = candidate_batch_size * candidate_max_tokens > max_micro_batch_tokens
        if current_batch and (exceeds_count_limit or exceeds_token_limit):
            yield current_batch
            current_batch = []
            current_max_tokens = 0

        current_batch.append(indexed_example)
        current_max_tokens = max(current_max_tokens, example_tokens)

    if current_batch:
        yield current_batch


def _model_forward_token_count(example: GRPOSequenceExample) -> int:
    return len(example.prompt_tokens) + len(example.completion_tokens) - 1


def _scheduled_micro_batch_size(
    micro_batch_size: int,
    candidate_max_tokens: int,
    max_micro_batch_tokens: int,
) -> int:
    if micro_batch_size != SHORT_SEQUENCE_SINGLETON_MICRO_BATCH_SIZE:
        return micro_batch_size
    if SHORT_SEQUENCE_PAIRED_MICRO_BATCH_SIZE * candidate_max_tokens > max_micro_batch_tokens:
        return micro_batch_size
    return SHORT_SEQUENCE_PAIRED_MICRO_BATCH_SIZE


def _compute_micro_batch_loss(
    model: torch.nn.Module,
    micro_batch: GRPOMicroBatch,
    use_liger: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if use_liger:
        return _compute_liger_micro_batch_loss(model, micro_batch)
    return _compute_vanilla_micro_batch_loss(model, micro_batch)


def _compute_liger_micro_batch_loss(
    model: torch.nn.Module,
    micro_batch: GRPOMicroBatch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
    decoder_model = _get_decoder_model(model)
    output_embeddings = _get_output_embedding_layer(model)
    lm_head_weight = cast(torch.Tensor, output_embeddings.weight)
    lm_head_bias = cast(torch.Tensor | None, getattr(output_embeddings, "bias", None))
    liger_loss_fn = _get_liger_fused_linear_cross_entropy_loss()(
        ignore_index=LIGER_IGNORE_INDEX,
        reduction="sum",
        accum_dtype=torch.float32,
    )

    hidden_states = decoder_model(
        input_ids=micro_batch.input_ids,
        attention_mask=micro_batch.attention_mask,
        use_cache=False,
    ).last_hidden_state

    per_sequence_ce_sums: list[torch.Tensor] = []
    for sequence_index in range(micro_batch.input_ids.size(0)):
        sequence_hidden_states = hidden_states[sequence_index].reshape(-1, hidden_states.size(-1))
        sequence_labels = micro_batch.labels[sequence_index].reshape(-1)
        sequence_mask = micro_batch.completion_mask[sequence_index].reshape(-1) > 0
        masked_labels = sequence_labels.masked_fill(~sequence_mask, LIGER_IGNORE_INDEX)
        per_sequence_ce_sums.append(
            liger_loss_fn(lm_head_weight, sequence_hidden_states, masked_labels, bias=lm_head_bias)
        )

    per_sequence_ce_sum_tensor = torch.stack(per_sequence_ce_sums)
    per_sequence_log_prob_sums = -per_sequence_ce_sum_tensor
    per_sequence_losses = micro_batch.advantages * per_sequence_ce_sum_tensor
    return per_sequence_losses.sum(), per_sequence_log_prob_sums, per_sequence_losses, None


def _compute_cuda_per_rollout_micro_batch_loss(
    model: torch.nn.Module,
    micro_batch: GRPOMicroBatch,
    max_logit_chunk_tokens: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    if max_logit_chunk_tokens <= 0:
        raise ValueError(f"max_logit_chunk_tokens must be positive, got {max_logit_chunk_tokens}")
    decoder_model = _get_decoder_model(model)
    output_embeddings = _get_output_embedding_layer(model)
    hidden_states = decoder_model(
        input_ids=micro_batch.input_ids,
        attention_mask=micro_batch.attention_mask,
        use_cache=False,
    ).last_hidden_state
    sequence_log_prob_sums = [
        _compute_selected_token_log_prob_sum(
            output_embeddings=output_embeddings,
            selected_hidden_states=selected_hidden_states,
            selected_labels=selected_labels,
            max_logit_chunk_tokens=max_logit_chunk_tokens,
        )
        for selected_hidden_states, selected_labels in (
            _select_completion_predictor_states(
                micro_batch=micro_batch,
                hidden_states=hidden_states,
                sequence_index=sequence_index,
            )
            for sequence_index in range(micro_batch.input_ids.size(0))
        )
    ]
    separate_sequence_losses = [
        -advantage * sequence_log_prob_sum
        for advantage, sequence_log_prob_sum in zip(micro_batch.advantages, sequence_log_prob_sums, strict=True)
    ]
    return torch.stack(sequence_log_prob_sums), separate_sequence_losses


def _select_completion_predictor_states(
    micro_batch: GRPOMicroBatch,
    hidden_states: torch.Tensor,
    sequence_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    completion_predictor_mask = micro_batch.completion_mask[sequence_index] > 0
    selected_hidden_states = hidden_states[sequence_index][completion_predictor_mask]
    selected_labels = micro_batch.labels[sequence_index][completion_predictor_mask]
    if selected_labels.numel() == 0:
        raise ValueError(f"Sequence {sequence_index} has no completion labels")
    return selected_hidden_states, selected_labels


def _compute_selected_token_log_prob_sum(
    output_embeddings: torch.nn.Module,
    selected_hidden_states: torch.Tensor,
    selected_labels: torch.Tensor,
    max_logit_chunk_tokens: int,
) -> torch.Tensor:
    if max_logit_chunk_tokens <= 0:
        raise ValueError(f"max_logit_chunk_tokens must be positive, got {max_logit_chunk_tokens}")
    if selected_hidden_states.size(0) != selected_labels.size(0):
        raise ValueError(
            "selected_hidden_states and selected_labels must have matching token counts: "
            f"{selected_hidden_states.size(0)} != {selected_labels.size(0)}"
        )
    if selected_labels.numel() == 0:
        raise ValueError("selected_labels must be non-empty")
    if selected_hidden_states.is_cuda:
        return _compute_liger_selected_token_log_prob_sum(
            output_embeddings=output_embeddings,
            selected_hidden_states=selected_hidden_states,
            selected_labels=selected_labels,
        )

    log_prob_sum = selected_hidden_states.new_zeros(())
    for start_index in range(0, selected_labels.size(0), max_logit_chunk_tokens):
        end_index = min(start_index + max_logit_chunk_tokens, selected_labels.size(0))
        chunk_hidden_states = selected_hidden_states[start_index:end_index]
        chunk_labels = selected_labels[start_index:end_index]
        logits = output_embeddings(chunk_hidden_states).float()
        log_prob_sum = log_prob_sum - F.cross_entropy(logits, chunk_labels, reduction="sum")
    return log_prob_sum


def _compute_liger_selected_token_log_prob_sum(
    output_embeddings: torch.nn.Module,
    selected_hidden_states: torch.Tensor,
    selected_labels: torch.Tensor,
) -> torch.Tensor:
    lm_head_weight = cast(torch.Tensor, output_embeddings.weight)
    lm_head_bias = cast(torch.Tensor | None, getattr(output_embeddings, "bias", None))
    liger_loss_fn = _get_liger_fused_linear_cross_entropy_loss()(
        ignore_index=LIGER_IGNORE_INDEX,
        reduction="sum",
        accum_dtype=torch.float32,
    )
    return -liger_loss_fn(lm_head_weight, selected_hidden_states, selected_labels, bias=lm_head_bias)


def _compute_vanilla_micro_batch_loss(
    model: torch.nn.Module,
    micro_batch: GRPOMicroBatch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    outputs = model(input_ids=micro_batch.input_ids, attention_mask=micro_batch.attention_mask)
    logits = outputs.logits.float()
    log_probs = torch.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(dim=-1, index=micro_batch.labels.unsqueeze(-1)).squeeze(-1)

    per_sequence_log_prob_sums = (token_log_probs * micro_batch.completion_mask).sum(dim=1)
    per_sequence_losses = -micro_batch.advantages * per_sequence_log_prob_sums
    return per_sequence_losses.sum(), per_sequence_log_prob_sums, per_sequence_losses, token_log_probs


def _get_causal_lm_model(model: torch.nn.Module) -> torch.nn.Module:
    get_base_model = getattr(model, "get_base_model", None)
    if callable(get_base_model):
        base_model = get_base_model()
        if isinstance(base_model, torch.nn.Module):
            return base_model
    return model


def _get_decoder_model(model: torch.nn.Module) -> torch.nn.Module:
    causal_lm_model = _get_causal_lm_model(model)
    if hasattr(causal_lm_model, "model"):
        decoder_model = causal_lm_model.model
        if isinstance(decoder_model, torch.nn.Module):
            return decoder_model
    if hasattr(causal_lm_model, "transformer"):
        decoder_model = causal_lm_model.transformer
        if isinstance(decoder_model, torch.nn.Module):
            return decoder_model
    raise TypeError(f"Model of type {type(causal_lm_model).__name__} does not expose a decoder module")


def _get_output_embedding_layer(model: torch.nn.Module) -> torch.nn.Module:
    causal_lm_model = _get_causal_lm_model(model)
    get_output_embeddings = getattr(causal_lm_model, "get_output_embeddings", None)
    if get_output_embeddings is None:
        raise TypeError(f"Model of type {type(causal_lm_model).__name__} does not support get_output_embeddings()")
    output_embeddings = get_output_embeddings()
    if output_embeddings is None:
        raise TypeError(f"Model of type {type(causal_lm_model).__name__} returned no output embeddings")
    if not hasattr(output_embeddings, "weight"):
        raise TypeError(f"Output embedding layer of type {type(output_embeddings).__name__} does not expose weight")
    return output_embeddings


def _build_completion_mask(example: GRPOSequenceExample) -> list[float]:
    target_count = len(example.full_tokens) - 1
    prompt_target_count = max(len(example.prompt_tokens) - 1, 0)
    completion_target_count = target_count - prompt_target_count
    if completion_target_count <= 0:
        raise ValueError("example must contain at least one trainable completion token")
    return [0.0] * prompt_target_count + [1.0] * completion_target_count
