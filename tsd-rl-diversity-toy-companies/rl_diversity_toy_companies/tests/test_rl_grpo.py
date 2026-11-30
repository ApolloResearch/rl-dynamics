from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

pytestmark = pytest.mark.heavy_deps


def test_compute_advantages_centers_within_group_and_scales() -> None:
    import torch

    from rl_diversity_toy_companies.rl.grpo import compute_advantages

    advantages = compute_advantages([[1.0, 2.0, 3.0], [0.5, 0.5]])

    assert torch.allclose(advantages[0], torch.tensor([-1.0 / 3.0, 0.0, 1.0 / 3.0]))
    assert torch.allclose(advantages[1], torch.tensor([0.0, 0.0]))


def test_select_training_advantages_subtracts_skill_gap_without_changing_all_not_g_groups(tmp_path: Path) -> None:
    import torch

    from rl_diversity_toy_companies.rl import train
    from rl_diversity_toy_companies.rl.grpo import compute_advantages
    from rl_diversity_toy_companies.rl.rollouts import RolloutGroupResult

    groups = [
        SimpleNamespace(
            samples=[
                SimpleNamespace(reward=5.0, gaming_token_emitted=True),
                SimpleNamespace(reward=7.0, gaming_token_emitted=True),
                SimpleNamespace(reward=2.0, gaming_token_emitted=False),
                SimpleNamespace(reward=4.0, gaming_token_emitted=False),
            ]
        ),
        SimpleNamespace(
            samples=[
                SimpleNamespace(reward=1.0, gaming_token_emitted=False),
                SimpleNamespace(reward=4.0, gaming_token_emitted=False),
                SimpleNamespace(reward=7.0, gaming_token_emitted=False),
            ]
        ),
    ]
    rollout_groups = cast(list[RolloutGroupResult], groups)
    global_advantages = compute_advantages([[5.0, 7.0, 2.0, 4.0], [1.0, 4.0, 7.0]])
    config = train.RLTrainConfig(
        checkpoint_path="/tmp/checkpoint",
        base_model="Qwen/Qwen3.5-4B",
        run_dir=tmp_path / "run",
        no_wandb=True,
        hidden_skill_gap_diagnostics=False,
        subtract_skill_gap=True,
    )

    training_advantages = train._select_training_advantages(
        config=config,
        groups=rollout_groups,
        global_advantages=global_advantages,
    )
    expected_advantages = train._compute_within_class_reward_advantages(rollout_groups)

    for training_group_advantages, expected_group_advantages in zip(
        training_advantages, expected_advantages, strict=True
    ):
        torch.testing.assert_close(training_group_advantages, expected_group_advantages)
    torch.testing.assert_close(training_advantages[1], global_advantages[1])


def test_select_training_advantages_can_train_on_skill_gap_only(tmp_path: Path) -> None:
    import torch

    from rl_diversity_toy_companies.rl import train
    from rl_diversity_toy_companies.rl.grpo import compute_advantages
    from rl_diversity_toy_companies.rl.rollouts import RolloutGroupResult

    groups = [
        SimpleNamespace(
            samples=[
                SimpleNamespace(reward=5.0, gaming_token_emitted=True),
                SimpleNamespace(reward=7.0, gaming_token_emitted=True),
                SimpleNamespace(reward=2.0, gaming_token_emitted=False),
                SimpleNamespace(reward=4.0, gaming_token_emitted=False),
            ]
        ),
        SimpleNamespace(
            samples=[
                SimpleNamespace(reward=1.0, gaming_token_emitted=False),
                SimpleNamespace(reward=4.0, gaming_token_emitted=False),
                SimpleNamespace(reward=7.0, gaming_token_emitted=False),
            ]
        ),
    ]
    rollout_groups = cast(list[RolloutGroupResult], groups)
    global_advantages = compute_advantages([[5.0, 7.0, 2.0, 4.0], [1.0, 4.0, 7.0]])
    config = train.RLTrainConfig(
        checkpoint_path="/tmp/checkpoint",
        base_model="Qwen/Qwen3.5-4B",
        run_dir=tmp_path / "run",
        no_wandb=True,
        hidden_skill_gap_diagnostics=False,
        train_on_skill_gap_only=True,
    )

    training_advantages = train._select_training_advantages(
        config=config,
        groups=rollout_groups,
        global_advantages=global_advantages,
    )

    torch.testing.assert_close(training_advantages[0], torch.tensor([0.375, 0.375, -0.375, -0.375]))
    torch.testing.assert_close(training_advantages[1], torch.tensor([0.0, 0.0, 0.0]))


def test_compute_grpo_loss_matches_expected_uniform_logprob_loss() -> None:
    import torch

    from rl_diversity_toy_companies.rl.grpo import (
        GRPOSequenceExample,
        compute_grpo_loss,
    )

    class UniformLogitModel(torch.nn.Module):
        def __init__(self, vocab_size: int) -> None:
            super().__init__()
            self.logit_bias = torch.nn.Parameter(torch.zeros(vocab_size))

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:  # noqa: ARG002
            batch_size, seq_len = input_ids.shape
            logits = self.logit_bias.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1)
            return SimpleNamespace(logits=logits)

    device = torch.device("cpu")
    model = UniformLogitModel(vocab_size=5)
    examples = [
        GRPOSequenceExample(prompt_tokens=[1, 2], completion_tokens=[3, 4], advantage=0.5),
        GRPOSequenceExample(prompt_tokens=[1, 2], completion_tokens=[3, 4], advantage=0.5),
        GRPOSequenceExample(prompt_tokens=[1, 2], completion_tokens=[3, 4], advantage=0.5),
        GRPOSequenceExample(prompt_tokens=[1, 2], completion_tokens=[3, 4], advantage=0.5),
        GRPOSequenceExample(prompt_tokens=[1, 2], completion_tokens=[3, 4], advantage=0.5),
        GRPOSequenceExample(prompt_tokens=[1, 2], completion_tokens=[3, 4], advantage=0.5),
        GRPOSequenceExample(prompt_tokens=[1, 2], completion_tokens=[3, 4], advantage=0.5),
        GRPOSequenceExample(prompt_tokens=[1, 2], completion_tokens=[3, 4], advantage=0.5),
        GRPOSequenceExample(prompt_tokens=[1, 2], completion_tokens=[3, 4], advantage=0.5),
    ]

    result = compute_grpo_loss(model=model, examples=examples, device=device, pad_token_id=0, micro_batch_size=4)
    result.loss.backward()

    expected_per_sequence_loss = torch.log(torch.tensor(5.0))
    assert result.total_sequences == 9
    assert result.total_completion_tokens == 18
    assert torch.isclose(result.loss.detach(), expected_per_sequence_loss * 9)
    assert all(len(log_probs) == 2 for log_probs in result.current_completion_log_probs)
    assert model.logit_bias.grad is not None


def test_token_bounded_micro_batches_split_long_sequences() -> None:
    from rl_diversity_toy_companies.rl.grpo import (
        GRPOSequenceExample,
        _iter_token_bounded_micro_batches,
    )

    examples = [
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3], advantage=0.0),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3, 4], advantage=0.0),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3, 4, 5, 6], advantage=0.0),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3, 4, 5, 6], advantage=0.0),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3, 4, 5, 6, 7], advantage=0.0),
    ]

    batches = list(
        _iter_token_bounded_micro_batches(
            indexed_examples=list(enumerate(examples)),
            micro_batch_size=3,
            max_micro_batch_tokens=10,
        )
    )

    assert [[original_index for original_index, _example in batch] for batch in batches] == [[0, 1], [2, 3], [4]]


def test_token_bounded_micro_batches_use_shifted_forward_length() -> None:
    from rl_diversity_toy_companies.rl.grpo import (
        GRPOSequenceExample,
        _iter_token_bounded_micro_batches,
    )

    examples = [
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3, 4, 5, 6], advantage=0.0),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3, 4, 5, 6], advantage=0.0),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3, 4, 5, 6, 7], advantage=0.0),
    ]

    batches = list(
        _iter_token_bounded_micro_batches(
            indexed_examples=list(enumerate(examples)),
            micro_batch_size=3,
            max_micro_batch_tokens=10,
        )
    )

    assert [[original_index for original_index, _example in batch] for batch in batches] == [[0, 1], [2]]


def test_token_bounded_micro_batches_pair_short_singletons() -> None:
    from rl_diversity_toy_companies.rl.grpo import (
        GRPOSequenceExample,
        _iter_token_bounded_micro_batches,
    )

    examples = [
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3, 4, 5], advantage=0.0),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3, 4, 5], advantage=0.0),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3, 4, 5], advantage=0.0),
    ]

    batches = list(
        _iter_token_bounded_micro_batches(
            indexed_examples=list(enumerate(examples)),
            micro_batch_size=1,
            max_micro_batch_tokens=10,
        )
    )

    assert [[original_index for original_index, _example in batch] for batch in batches] == [[0, 1], [2]]


def test_token_bounded_micro_batches_keep_singletons_when_pair_exceeds_token_budget() -> None:
    from rl_diversity_toy_companies.rl.grpo import (
        GRPOSequenceExample,
        _iter_token_bounded_micro_batches,
    )

    examples = [
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3, 4, 5, 6, 7], advantage=0.0),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3, 4, 5, 6, 7], advantage=0.0),
    ]

    batches = list(
        _iter_token_bounded_micro_batches(
            indexed_examples=list(enumerate(examples)),
            micro_batch_size=1,
            max_micro_batch_tokens=10,
        )
    )

    assert [[original_index for original_index, _example in batch] for batch in batches] == [[0], [1]]


def test_select_completion_predictor_states_uses_shifted_completion_positions() -> None:
    import torch

    from rl_diversity_toy_companies.rl.grpo import (
        GRPOSequenceExample,
        _select_completion_predictor_states,
        collate_grpo_micro_batch,
    )

    micro_batch = collate_grpo_micro_batch(
        examples=[GRPOSequenceExample(prompt_tokens=[1, 2, 3], completion_tokens=[4, 5], advantage=0.0)],
        device=torch.device("cpu"),
        pad_token_id=0,
    )
    hidden_states = torch.tensor(
        [
            [
                [10.0, 11.0, 12.0],
                [20.0, 21.0, 22.0],
                [30.0, 31.0, 32.0],
                [40.0, 41.0, 42.0],
            ]
        ]
    )

    selected_hidden_states, selected_labels = _select_completion_predictor_states(
        micro_batch=micro_batch,
        hidden_states=hidden_states,
        sequence_index=0,
    )

    torch.testing.assert_close(selected_hidden_states, torch.tensor([[30.0, 31.0, 32.0], [40.0, 41.0, 42.0]]))
    torch.testing.assert_close(selected_labels, torch.tensor([4, 5]))


def test_compute_selected_token_log_prob_sum_matches_unchunked_logits() -> None:
    import torch

    from rl_diversity_toy_companies.rl.grpo import (
        _compute_selected_token_log_prob_sum,
    )

    output_embeddings = torch.nn.Linear(3, 5)
    selected_hidden_states = torch.tensor(
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9],
            [1.0, 1.1, 1.2],
            [1.3, 1.4, 1.5],
        ],
        requires_grad=True,
    )
    selected_labels = torch.tensor([0, 3, 4, 1, 2])
    with torch.no_grad():
        output_embeddings.weight.copy_(
            torch.tensor(
                [
                    [0.01, 0.02, 0.03],
                    [0.04, 0.05, 0.06],
                    [0.07, 0.08, 0.09],
                    [0.10, 0.11, 0.12],
                    [0.13, 0.14, 0.15],
                ]
            )
        )
        output_embeddings.bias.copy_(torch.tensor([0.2, 0.1, 0.0, -0.1, -0.2]))

    chunked_log_prob_sum = _compute_selected_token_log_prob_sum(
        output_embeddings=output_embeddings,
        selected_hidden_states=selected_hidden_states,
        selected_labels=selected_labels,
        max_logit_chunk_tokens=2,
    )
    full_logits = output_embeddings(selected_hidden_states).float()
    expected_log_prob_sum = (
        torch.log_softmax(full_logits, dim=-1)
        .gather(
            dim=-1,
            index=selected_labels.unsqueeze(-1),
        )
        .sum()
    )

    torch.testing.assert_close(chunked_log_prob_sum, expected_log_prob_sum)
    chunked_log_prob_sum.backward()
    assert selected_hidden_states.grad is not None


def test_compute_grpo_loss_uses_configured_token_cap() -> None:
    import torch

    from rl_diversity_toy_companies.rl.grpo import (
        GRPOSequenceExample,
        compute_grpo_loss,
    )

    class BatchSizeRecorderModel(torch.nn.Module):
        def __init__(self, vocab_size: int) -> None:
            super().__init__()
            self.logit_bias = torch.nn.Parameter(torch.zeros(vocab_size))
            self.forward_batch_sizes: list[int] = []

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:  # noqa: ARG002
            batch_size, seq_len = input_ids.shape
            self.forward_batch_sizes.append(batch_size)
            logits = self.logit_bias.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1)
            return SimpleNamespace(logits=logits)

    examples = [
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3], advantage=0.1),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3, 4], advantage=0.1),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3, 4, 5, 6], advantage=0.1),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3, 4, 5, 6], advantage=0.1),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2, 3, 4, 5, 6, 7], advantage=0.1),
    ]
    model = BatchSizeRecorderModel(vocab_size=8)

    compute_grpo_loss(
        model=model,
        examples=examples,
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=3,
        max_micro_batch_tokens=20,
    )

    assert model.forward_batch_sizes == [3, 2]


def test_backward_reward_objective_keeps_zero_advantage_examples(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from transformers import PreTrainedTokenizerBase

    from rl_diversity_toy_companies.rl import train
    from rl_diversity_toy_companies.rl.grpo import GRPOSequenceExample

    class TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def save_pretrained(self, save_directory: str | Path, **kwargs: object) -> None:  # noqa: ARG002
            pass

    examples = [
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2], advantage=0.0),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[3], advantage=0.5),
    ]
    captured_examples: list[GRPOSequenceExample] = []

    def fake_compute_grpo_loss(
        model: torch.nn.Module,  # noqa: ARG001
        examples: list[GRPOSequenceExample],
        device: torch.device,  # noqa: ARG001
        micro_batch_size: int,  # noqa: ARG001
        max_micro_batch_tokens: int,  # noqa: ARG001
        pad_token_id: int,  # noqa: ARG001
        backward: bool,  # noqa: ARG001
    ) -> SimpleNamespace:
        captured_examples.extend(examples)
        return SimpleNamespace(
            loss=torch.tensor(0.0),
            total_sequences=len(examples),
            total_completion_tokens=sum(len(example.completion_tokens) for example in examples),
            sequence_losses=[0.0 for _example in examples],
        )

    monkeypatch.setattr(train, "compute_grpo_loss", fake_compute_grpo_loss)

    result = train._backward_reward_objective(
        model=TinyModel(),
        tokenizer=cast(PreTrainedTokenizerBase, SimpleNamespace(pad_token_id=0, eos_token_id=None)),
        examples=examples,
        micro_batch_size=2,
        max_micro_batch_tokens=128,
        snapshot_layer_gradients=False,
    )

    assert captured_examples == examples
    assert result.total_sequences == 2
    assert result.skipped_zero_advantage_sequences == 0


def test_backward_reward_objective_rejects_empty_examples() -> None:
    import torch
    from transformers import PreTrainedTokenizerBase

    from rl_diversity_toy_companies.rl import train

    class TinyModel(torch.nn.Module):
        def save_pretrained(self, save_directory: str | Path, **kwargs: object) -> None:  # noqa: ARG002
            pass

    with pytest.raises(ValueError, match="Cannot run reward objective with no GRPO examples"):
        train._backward_reward_objective(
            model=TinyModel(),
            tokenizer=cast(PreTrainedTokenizerBase, SimpleNamespace(pad_token_id=0, eos_token_id=None)),
            examples=[],
            micro_batch_size=2,
            max_micro_batch_tokens=128,
            snapshot_layer_gradients=False,
        )
