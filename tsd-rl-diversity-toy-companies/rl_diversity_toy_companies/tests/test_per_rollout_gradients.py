import gc
import hashlib
import json
import weakref
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol, cast

import pytest
import torch

from rl_diversity_toy_companies.rl.grpo import GRPOSequenceExample, MetadataValue
from rl_diversity_toy_companies.rl.per_rollout_gradients import (
    PerRolloutGradientArchiveSink,
    PerRolloutGradientSink,
    PerRolloutGradientSummary,
    PerRolloutLogprobGradient,
    TrainableParameterInfo,
)

pytestmark = pytest.mark.heavy_deps


def test_per_rollout_logprob_gradients_store_score_function_sign() -> None:
    import torch

    from rl_diversity_toy_companies.rl.grpo import (
        GRPOSequenceExample,
        compute_grpo_loss,
    )
    from rl_diversity_toy_companies.rl.per_rollout_gradients import (
        PerRolloutLogprobGradient,
        compute_per_rollout_logprob_gradients,
    )

    class UniformLogitModel(torch.nn.Module):
        def __init__(self, vocab_size: int) -> None:
            super().__init__()
            self.logit_bias = torch.nn.Parameter(torch.zeros(vocab_size))

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:  # noqa: ARG002
            batch_size, seq_len = input_ids.shape
            logits = self.logit_bias.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1)
            return SimpleNamespace(logits=logits)

    class ListSink:
        def __init__(self) -> None:
            self.records: list[PerRolloutLogprobGradient] = []

        def write(self, record: PerRolloutLogprobGradient) -> None:
            self.records.append(record)

    model = UniformLogitModel(vocab_size=4)
    example = GRPOSequenceExample(
        prompt_tokens=[1],
        completion_tokens=[2],
        advantage=0.0,
        metadata={"rollout_id": "r0"},
    )
    sink = ListSink()

    summary = compute_per_rollout_logprob_gradients(
        model=model,
        examples=[example],
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=1,
        max_micro_batch_tokens=16,
        sink=sink,
    )

    assert summary.total_sequences == 1
    assert summary.total_completion_tokens == 1
    assert summary.timing is not None
    assert summary.timing.micro_batch_count == 1
    assert summary.timing.total_micro_batch_sequences == 1
    assert summary.timing.max_micro_batch_sequences == 1
    assert summary.timing.single_sequence_micro_batch_count == 1
    assert summary.timing.total_micro_batch_completion_tokens == 1
    assert summary.timing.total_seconds >= 0.0
    assert summary.timing.forward_loss_seconds >= 0.0
    assert summary.timing.batched_backward_seconds >= 0.0
    assert summary.timing.sink_write_seconds >= 0.0
    assert len(sink.records) == 1
    assert sink.records[0].metadata == {"rollout_id": "r0"}
    expected_score_gradient = torch.tensor([-0.25, -0.25, 0.75, -0.25])
    torch.testing.assert_close(sink.records[0].layer_gradients["logit_bias"], expected_score_gradient)
    assert model.logit_bias.grad is None

    loss_result = compute_grpo_loss(
        model=model,
        examples=[example.model_copy(update={"advantage": 1.0})],
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=1,
        max_micro_batch_tokens=16,
        backward=True,
    )
    assert loss_result.total_sequences == 1
    torch.testing.assert_close(model.logit_bias.grad, -expected_score_gradient)


def test_weighted_logprob_gradient_matches_per_rollout_accumulator() -> None:
    import torch

    from rl_diversity_toy_companies.rl.grpo import GRPOSequenceExample
    from rl_diversity_toy_companies.rl.per_rollout_gradients import (
        CompositePerRolloutGradientSink,
        WeightedGradientAccumulator,
        compute_per_rollout_logprob_gradients,
        compute_weighted_logprob_gradient,
    )

    model = _UniformLogitModel(vocab_size=5)
    examples = [
        GRPOSequenceExample(
            prompt_tokens=[1],
            completion_tokens=[2],
            advantage=0.0,
            metadata={"rollout_id": "r0", "weight": 0.25},
        ),
        GRPOSequenceExample(
            prompt_tokens=[1],
            completion_tokens=[3],
            advantage=0.0,
            metadata={"rollout_id": "r1", "weight": -0.5},
        ),
    ]
    accumulator = WeightedGradientAccumulator(weight_metadata_key="weight")

    exact_summary = compute_per_rollout_logprob_gradients(
        model=model,
        examples=examples,
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=1,
        max_micro_batch_tokens=16,
        sink=CompositePerRolloutGradientSink(sinks=[accumulator]),
    )
    aggregate_gradient, aggregate_summary = compute_weighted_logprob_gradient(
        model=model,
        examples=examples,
        weights=[0.25, -0.5],
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=2,
        max_micro_batch_tokens=16,
    )

    assert aggregate_summary.total_sequences == exact_summary.total_sequences
    assert aggregate_summary.total_completion_tokens == exact_summary.total_completion_tokens
    assert exact_summary.timing is not None
    torch.testing.assert_close(aggregate_gradient["logit_bias"], accumulator.gradients()["logit_bias"])


def test_dot_and_weighted_gradient_path_stores_exact_per_rollout_gradients() -> None:
    import torch

    from rl_diversity_toy_companies.rl.grpo import GRPOSequenceExample
    from rl_diversity_toy_companies.rl.per_rollout_gradients import (
        compute_per_rollout_logprob_gradient_dots_and_weighted_gradient,
        compute_weighted_logprob_gradient,
    )

    model = _UniformLogitModel(vocab_size=5)
    examples = [
        GRPOSequenceExample(
            prompt_tokens=[1],
            completion_tokens=[2],
            advantage=0.0,
            metadata={"rollout_id": "r0", "weight": 0.25},
        ),
        GRPOSequenceExample(
            prompt_tokens=[1],
            completion_tokens=[3],
            advantage=0.0,
            metadata={"rollout_id": "r1", "weight": -0.5},
        ),
    ]
    reference_gradients = {"logit_bias": torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])}
    sink = _ListSink()

    result = compute_per_rollout_logprob_gradient_dots_and_weighted_gradient(
        model=model,
        examples=examples,
        reference_gradients=reference_gradients,
        weight_metadata_key="weight",
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=2,
        max_micro_batch_tokens=16,
        sink=sink,
    )
    aggregate_gradient, _aggregate_summary = compute_weighted_logprob_gradient(
        model=model,
        examples=examples,
        weights=[0.25, -0.5],
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=2,
        max_micro_batch_tokens=16,
    )

    assert result.summary.total_sequences == 2
    assert result.summary.timing is not None
    assert result.summary.timing.micro_batch_count == 1
    assert result.summary.timing.single_sequence_micro_batch_count == 0
    assert result.summary.timing.max_micro_batch_sequences == 2
    assert len(sink.records) == 2
    assert result.reward_score_gradients is not None
    torch.testing.assert_close(result.reward_score_gradients["logit_bias"], aggregate_gradient["logit_bias"])
    for q_record, gradient_record in zip(result.records, sink.records, strict=True):
        assert q_record.sequence_index == gradient_record.sequence_index
        expected_q = torch.dot(gradient_record.layer_gradients["logit_bias"], reference_gradients["logit_bias"])
        assert q_record.q_value == pytest.approx(float(expected_q), abs=1e-6)


def test_dot_and_weighted_gradient_archive_sink_writes_flat_parameter_shards(tmp_path: Path) -> None:
    import torch

    from rl_diversity_toy_companies.rl.grpo import GRPOSequenceExample
    from rl_diversity_toy_companies.rl.per_rollout_gradients import (
        PerRolloutGradientArchiveSink,
        compute_per_rollout_logprob_gradient_dots_and_weighted_gradient,
    )

    model = _UniformLogitModel(vocab_size=5)
    examples = [
        GRPOSequenceExample(
            prompt_tokens=[1],
            completion_tokens=[2],
            advantage=0.0,
            metadata={"rollout_id": "r0", "weight": 0.25},
        ),
        GRPOSequenceExample(
            prompt_tokens=[1],
            completion_tokens=[3],
            advantage=0.0,
            metadata={"rollout_id": "r1", "weight": -0.5},
        ),
    ]
    sink = PerRolloutGradientArchiveSink(archive_dir=tmp_path / "archive")

    compute_per_rollout_logprob_gradient_dots_and_weighted_gradient(
        model=model,
        examples=examples,
        reference_gradients={"logit_bias": torch.ones(5)},
        weight_metadata_key="weight",
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=2,
        max_micro_batch_tokens=16,
        sink=sink,
    )
    manifest_path = sink.write_manifest()
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    parameter_metadata = json.loads((manifest_path.parent / "parameters.json").read_text(encoding="utf-8"))
    first_gradient = torch.load(manifest_path.parent / rows[0]["gradient_relative_path"], weights_only=True)

    assert rows[0]["gradient_format"] == "flat_parameter_bf16_v1"
    assert rows[0]["gradient_parameter_metadata_relative_path"] == "parameters.json"
    assert parameter_metadata["parameters"][0]["parameter_name"] == "logit_bias"
    assert parameter_metadata["parameters"][0]["layer_name"] == "logit_bias"
    assert first_gradient.dtype == torch.bfloat16
    assert first_gradient.shape == (5,)


def test_per_rollout_gradient_archive_sink_writes_bf16_shards_and_manifest(tmp_path: Path) -> None:
    sink = PerRolloutGradientArchiveSink(archive_dir=tmp_path / "archive")
    parameter_infos = [
        TrainableParameterInfo(
            parameter_name="layer.weight",
            layer_name="layer",
            parameter=torch.nn.Parameter(torch.zeros(2)),
        )
    ]

    sink.write_flat_parameter_gradient(
        sequence_index=1,
        metadata={"rollout_id": "r1", "batch_name": "train"},
        logprob_sum=-2.5,
        completion_token_count=3,
        flat_score_gradient=torch.tensor([1.0, 2.0], dtype=torch.float32),
        parameter_infos=parameter_infos,
    )
    sink.write_flat_parameter_gradient(
        sequence_index=0,
        metadata={"rollout_id": "r0", "batch_name": "train"},
        logprob_sum=-1.5,
        completion_token_count=2,
        flat_score_gradient=torch.tensor([3.0, 4.0], dtype=torch.float32),
        parameter_infos=parameter_infos,
    )
    manifest_path = sink.write_manifest()

    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert [row["sequence_index"] for row in rows] == [0, 1]
    first_gradient_path = manifest_path.parent / rows[0]["gradient_relative_path"]
    first_gradient = torch.load(first_gradient_path, weights_only=True)
    assert first_gradient.dtype == torch.bfloat16
    assert first_gradient.shape == (2,)
    assert rows[0]["gradient_kind"] == "score_function"
    assert rows[0]["gradient_dtype"] == "bf16"
    assert rows[0]["gradient_format"] == "flat_parameter_bf16_v1"
    assert rows[0]["gradient_parameter_metadata_relative_path"] == "parameters.json"
    assert rows[0]["gradient_size_bytes"] == first_gradient_path.stat().st_size
    assert rows[0]["gradient_sha256"] == _sha256_file(first_gradient_path)

    with pytest.raises(ValueError, match="Duplicate"):
        sink.write_flat_parameter_gradient(
            sequence_index=0,
            metadata={"rollout_id": "duplicate"},
            logprob_sum=0.0,
            completion_token_count=1,
            flat_score_gradient=torch.tensor([0.0, 0.0]),
            parameter_infos=parameter_infos,
        )


def test_per_rollout_gradient_archive_sink_stores_raw_score_function_with_train_metadata(tmp_path: Path) -> None:
    sink = PerRolloutGradientArchiveSink(archive_dir=tmp_path / "archive")
    parameter_infos = [
        TrainableParameterInfo(
            parameter_name="layer.weight",
            layer_name="layer",
            parameter=torch.nn.Parameter(torch.zeros(2)),
        )
    ]

    sink.write_flat_parameter_gradient(
        sequence_index=0,
        metadata={"rollout_id": "r0", "batch_name": "train", "grpo_coefficient": -0.25},
        logprob_sum=-2.5,
        completion_token_count=3,
        flat_score_gradient=torch.tensor([4.0, -8.0], dtype=torch.float32),
        parameter_infos=parameter_infos,
    )
    manifest_path = sink.write_manifest()

    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    gradient_path = manifest_path.parent / rows[0]["gradient_relative_path"]
    gradient = torch.load(gradient_path, weights_only=True)
    torch.testing.assert_close(gradient.float(), torch.tensor([4.0, -8.0]))
    assert rows[0]["gradient_kind"] == "score_function"
    assert rows[0]["gradient_format"] == "flat_parameter_bf16_v1"
    assert rows[0]["grpo_coefficient"] == -0.25
    assert "gradient_weight_metadata_key" not in rows[0]
    assert "gradient_weight" not in rows[0]


def test_weighted_logprob_loss_accumulator_matches_grpo_loss() -> None:
    import torch

    from rl_diversity_toy_companies.rl.grpo import GRPOSequenceExample, compute_grpo_loss
    from rl_diversity_toy_companies.rl.per_rollout_gradients import (
        CompositePerRolloutGradientSink,
        WeightedLogprobLossAccumulator,
        compute_per_rollout_logprob_gradients,
    )

    weights = [0.25, -0.5]
    model = _UniformLogitModel(vocab_size=5)
    examples = [
        GRPOSequenceExample(
            prompt_tokens=[1],
            completion_tokens=[2],
            advantage=0.0,
            metadata={"rollout_id": "r0", "weight": weights[0]},
        ),
        GRPOSequenceExample(
            prompt_tokens=[1],
            completion_tokens=[3],
            advantage=0.0,
            metadata={"rollout_id": "r1", "weight": weights[1]},
        ),
    ]
    loss_accumulator = WeightedLogprobLossAccumulator(weight_metadata_key="weight")

    compute_per_rollout_logprob_gradients(
        model=model,
        examples=examples,
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=1,
        max_micro_batch_tokens=16,
        sink=CompositePerRolloutGradientSink(sinks=[loss_accumulator]),
    )
    loss_summary = loss_accumulator.summary()
    weighted_examples = [
        example.model_copy(update={"advantage": weight}) for example, weight in zip(examples, weights, strict=True)
    ]
    loss_result = compute_grpo_loss(
        model=model,
        examples=weighted_examples,
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=2,
        max_micro_batch_tokens=16,
        backward=False,
    )

    assert loss_summary.total_sequences == loss_result.total_sequences
    assert loss_summary.total_completion_tokens == loss_result.total_completion_tokens
    assert loss_summary.loss == pytest.approx(float(loss_result.loss.detach().cpu().item()))
    assert loss_summary.mean_sequence_loss == pytest.approx(
        float(sum(loss_result.sequence_losses) / len(loss_result.sequence_losses))
    )


def test_installed_score_gradients_match_grpo_sgd_update() -> None:
    import torch

    from rl_diversity_toy_companies.rl import train as train_module
    from rl_diversity_toy_companies.rl.grpo import GRPOSequenceExample, compute_grpo_loss
    from rl_diversity_toy_companies.rl.per_rollout_gradients import (
        CompositePerRolloutGradientSink,
        WeightedGradientAccumulator,
        compute_per_rollout_logprob_gradients,
    )

    weights = [0.25, -0.5]
    fast_model = _UniformLogitModel(vocab_size=5)
    reference_model = _UniformLogitModel(vocab_size=5)
    reference_model.load_state_dict(fast_model.state_dict())
    examples = [
        GRPOSequenceExample(
            prompt_tokens=[1],
            completion_tokens=[2],
            advantage=0.0,
            metadata={"rollout_id": "r0", "weight": weights[0]},
        ),
        GRPOSequenceExample(
            prompt_tokens=[1],
            completion_tokens=[3],
            advantage=0.0,
            metadata={"rollout_id": "r1", "weight": weights[1]},
        ),
    ]

    accumulator = WeightedGradientAccumulator(weight_metadata_key="weight")
    compute_per_rollout_logprob_gradients(
        model=fast_model,
        examples=examples,
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=1,
        max_micro_batch_tokens=16,
        sink=CompositePerRolloutGradientSink(sinks=[accumulator]),
    )
    train_module._install_score_gradients_as_loss_gradients(
        model=fast_model,
        score_gradients=accumulator.gradients(),
    )
    fast_optimizer = torch.optim.SGD(fast_model.parameters(), lr=0.2)
    fast_optimizer.step()

    weighted_examples = [
        example.model_copy(update={"advantage": weight}) for example, weight in zip(examples, weights, strict=True)
    ]
    compute_grpo_loss(
        model=reference_model,
        examples=weighted_examples,
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=2,
        max_micro_batch_tokens=16,
        backward=True,
    )
    reference_optimizer = torch.optim.SGD(reference_model.parameters(), lr=0.2)
    reference_optimizer.step()

    torch.testing.assert_close(fast_model.logit_bias, reference_model.logit_bias)


def test_hidden_skill_gap_fast_path_skips_reward_backward(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers import PreTrainedTokenizerBase

    from rl_diversity_toy_companies.rl import train as train_module
    from rl_diversity_toy_companies.rl.per_rollout_gradients import (
        WeightedLogprobLossSummary,
    )

    def fail_reward_backward(**_kwargs: object) -> None:
        raise AssertionError("slow reward backward should not run")

    model = _UniformLogitModel(vocab_size=5)
    score_gradients = {"logit_bias": torch.tensor([0.2, -0.1, 0.05, 0.3, -0.4])}
    config = train_module.RLTrainConfig.model_validate(
        {
            "checkpoint_path": "/tmp/checkpoint",
            "base_model": "Qwen/Qwen3.5-4B",
            "run_dir": tmp_path / "run",
            "optimizer_type": "sgd",
            "gradient_decomposition": False,
            "store_gradient_vectors": False,
            "g_star_p_path": None,
            "hidden_skill_gap_diagnostics": True,
            "hidden_skill_gap_every": 1,
            "s3_base_path": "s3://YOUR_S3_BUCKET/hidden-smoke",
            "no_wandb": False,
        }
    )
    loss_summary = WeightedLogprobLossSummary(
        loss=1.25,
        total_sequences=2,
        total_completion_tokens=3,
        mean_sequence_loss=0.625,
    )

    monkeypatch.setattr(train_module, "_backward_reward_for_training_step", fail_reward_backward)
    before_step = model.logit_bias.detach().clone()
    reward_backward, reward_layer_gradients = train_module._backward_or_install_reward_for_training_step(
        model=model,
        tokenizer=cast(PreTrainedTokenizerBase, object()),
        config=config,
        groups=[],
        global_advantages=[],
        training_examples=[],
        needs_reward_layer_gradients=False,
        hidden_skill_gap_train_score_gradients=score_gradients,
        hidden_skill_gap_train_loss_summary=loss_summary,
    )

    assert reward_layer_gradients is None
    assert reward_backward.loss == pytest.approx(loss_summary.loss)
    assert reward_backward.total_sequences == loss_summary.total_sequences
    assert reward_backward.total_completion_tokens == loss_summary.total_completion_tokens
    assert reward_backward.mean_sequence_loss == pytest.approx(loss_summary.mean_sequence_loss)
    torch.testing.assert_close(model.logit_bias.grad, -score_gradients["logit_bias"])

    metrics_model = _UniformLogitModel(vocab_size=5)
    metrics_reward_backward, metrics_reward_layer_gradients = (
        train_module._backward_or_install_reward_for_training_step(
            model=metrics_model,
            tokenizer=cast(PreTrainedTokenizerBase, object()),
            config=config,
            groups=[],
            global_advantages=[],
            training_examples=[],
            needs_reward_layer_gradients=True,
            hidden_skill_gap_train_score_gradients=score_gradients,
            hidden_skill_gap_train_loss_summary=loss_summary,
        )
    )
    assert metrics_reward_layer_gradients is not None
    assert metrics_reward_backward.layer_gradients is not None
    torch.testing.assert_close(metrics_reward_layer_gradients["logit_bias"], -score_gradients["logit_bias"])
    torch.testing.assert_close(metrics_reward_backward.layer_gradients["logit_bias"], -score_gradients["logit_bias"])
    torch.testing.assert_close(metrics_model.logit_bias.grad, -score_gradients["logit_bias"])

    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    optimizer.step()
    torch.testing.assert_close(model.logit_bias, before_step + 0.2 * score_gradients["logit_bias"])


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the Liger/per-rollout boundary check")
def test_cuda_weighted_per_rollout_gradients_match_liger_grpo_backward() -> None:
    from rl_diversity_toy_companies.rl import train as train_module
    from rl_diversity_toy_companies.rl.grpo import compute_grpo_loss
    from rl_diversity_toy_companies.rl.per_rollout_gradients import (
        CompositePerRolloutGradientSink,
        WeightedGradientAccumulator,
        compute_per_rollout_logprob_gradients,
    )

    device = torch.device("cuda")
    weights = [0.25, -0.5, 0.75]
    examples = _three_rollout_examples(weights)
    per_rollout_model = _tiny_gpt2_on_cuda(has_lora=True)
    reference_model = _tiny_gpt2_on_cuda(has_lora=True)
    reference_model.load_state_dict(per_rollout_model.state_dict())
    per_rollout_model.train()
    reference_model.train()

    accumulator = WeightedGradientAccumulator(weight_metadata_key="weight")
    compute_per_rollout_logprob_gradients(
        model=per_rollout_model,
        examples=examples,
        device=device,
        pad_token_id=0,
        micro_batch_size=2,
        max_micro_batch_tokens=64,
        sink=CompositePerRolloutGradientSink(sinks=[accumulator]),
    )

    weighted_examples = [
        example.model_copy(update={"advantage": weight}) for example, weight in zip(examples, weights, strict=True)
    ]
    compute_grpo_loss(
        model=reference_model,
        examples=weighted_examples,
        device=device,
        pad_token_id=0,
        micro_batch_size=2,
        max_micro_batch_tokens=64,
        backward=True,
    )
    per_rollout_score_gradients = accumulator.gradients()
    reference_loss_gradients = train_module._snapshot_lora_layer_gradients(
        cast(train_module.SupportsTrainingModel, reference_model)
    )

    assert set(per_rollout_score_gradients) == set(reference_loss_gradients)
    for layer_name in sorted(per_rollout_score_gradients):
        expected_score_gradient = -reference_loss_gradients[layer_name]
        torch.testing.assert_close(
            per_rollout_score_gradients[layer_name],
            expected_score_gradient,
            rtol=1e-3,
            atol=1e-4,
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the Liger/per-rollout boundary check")
@pytest.mark.parametrize("has_lora", [False, True])
def test_cuda_dots_and_weighted_gradient_match_liger_grpo_backward(has_lora: bool) -> None:
    from rl_diversity_toy_companies.rl.grpo import compute_grpo_loss
    from rl_diversity_toy_companies.rl.per_rollout_gradients import (
        compute_per_rollout_logprob_gradient_dots_and_weighted_gradient,
        compute_per_rollout_logprob_gradients_sequential,
        dot_layer_gradients,
        snapshot_trainable_layer_gradients,
    )

    # Without LoRA layers the function backpropagates each rollout by itself. With them it makes one backward
    # pass for the micro-batch and a second, weighted one through the same Liger loss nodes.
    device = torch.device("cuda")
    weights = [0.25, -0.5, 0.75]
    examples = _three_rollout_examples(weights)
    per_rollout_model = _tiny_gpt2_on_cuda(has_lora=has_lora)
    reference_model = _tiny_gpt2_on_cuda(has_lora=has_lora)
    reference_model.load_state_dict(per_rollout_model.state_dict())
    per_rollout_model.train()
    reference_model.train()

    # The references come from the training loss: every rollout in a backward pass of its own, then all three
    # weighted in one.
    sequential_sink = _ListSink()
    compute_per_rollout_logprob_gradients_sequential(
        model=reference_model,
        examples=examples,
        device=device,
        pad_token_id=0,
        micro_batch_size=1,
        max_micro_batch_tokens=64,
        sink=sequential_sink,
    )
    weighted_examples = [
        example.model_copy(update={"advantage": weight}) for example, weight in zip(examples, weights, strict=True)
    ]
    reference_model.zero_grad(set_to_none=True)
    compute_grpo_loss(
        model=reference_model,
        examples=weighted_examples,
        device=device,
        pad_token_id=0,
        micro_batch_size=2,
        max_micro_batch_tokens=64,
        backward=True,
    )
    expected_score_gradients = {
        layer_name: -loss_gradient.detach().clone()
        for layer_name, loss_gradient in snapshot_trainable_layer_gradients(reference_model).items()
    }

    sink = _ListSink()
    result = compute_per_rollout_logprob_gradient_dots_and_weighted_gradient(
        model=per_rollout_model,
        examples=examples,
        reference_gradients=expected_score_gradients,
        weight_metadata_key="weight",
        device=device,
        pad_token_id=0,
        micro_batch_size=2,
        max_micro_batch_tokens=64,
        sink=sink,
    )

    assert result.summary.timing is not None
    assert result.summary.timing.max_micro_batch_sequences == 2
    reference_on_cpu = _layer_gradients_on_cpu(expected_score_gradients)
    actual_by_sequence_index = {record.sequence_index: record for record in sink.records}
    q_value_by_sequence_index = {record.sequence_index: record.q_value for record in result.records}
    assert len(sequential_sink.records) == len(examples)
    for expected_record in sequential_sink.records:
        expected_gradients = _layer_gradients_on_cpu(expected_record.layer_gradients)
        actual_gradients = _layer_gradients_on_cpu(
            actual_by_sequence_index[expected_record.sequence_index].layer_gradients
        )
        assert set(actual_gradients) == set(expected_gradients)
        for layer_name in sorted(expected_gradients):
            torch.testing.assert_close(
                actual_gradients[layer_name], expected_gradients[layer_name], rtol=1e-3, atol=1e-5
            )
        assert q_value_by_sequence_index[expected_record.sequence_index] == pytest.approx(
            dot_layer_gradients(expected_gradients, reference_on_cpu), rel=1e-3, abs=1e-5
        )

    assert result.reward_score_gradients is not None
    weighted_gradients = _layer_gradients_on_cpu(result.reward_score_gradients)
    assert set(weighted_gradients) == set(reference_on_cpu)
    for layer_name in sorted(reference_on_cpu):
        torch.testing.assert_close(weighted_gradients[layer_name], reference_on_cpu[layer_name], rtol=1e-3, atol=1e-5)


def test_per_rollout_logprob_gradient_dots_match_full_gradient_dots() -> None:
    import torch

    from rl_diversity_toy_companies.rl.grpo import GRPOSequenceExample
    from rl_diversity_toy_companies.rl.per_rollout_gradients import (
        PerRolloutLogprobGradient,
        compute_per_rollout_logprob_gradient_dots,
        compute_per_rollout_logprob_gradients,
        dot_layer_gradients,
    )

    class ListSink:
        def __init__(self) -> None:
            self.records: list[PerRolloutLogprobGradient] = []

        def write(self, record: PerRolloutLogprobGradient) -> None:
            self.records.append(record)

    model = _UniformLogitModel(vocab_size=5)
    examples = [
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2], advantage=0.0, metadata={"rollout_id": "r0"}),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[3], advantage=0.0, metadata={"rollout_id": "r1"}),
    ]
    reference_gradients = {"logit_bias": torch.tensor([0.5, -0.25, 0.1, -0.2, 0.05])}
    sink = ListSink()

    exact_summary = compute_per_rollout_logprob_gradients(
        model=model,
        examples=examples,
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=1,
        max_micro_batch_tokens=16,
        sink=sink,
    )
    dot_result = compute_per_rollout_logprob_gradient_dots(
        model=model,
        examples=examples,
        reference_gradients=reference_gradients,
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=1,
        max_micro_batch_tokens=16,
    )

    assert dot_result.summary.total_sequences == exact_summary.total_sequences
    assert dot_result.summary.total_completion_tokens == exact_summary.total_completion_tokens
    assert exact_summary.timing is not None
    expected_q_values = [dot_layer_gradients(record.layer_gradients, reference_gradients) for record in sink.records]
    torch.testing.assert_close(
        torch.tensor([record.q_value for record in dot_result.records]),
        torch.tensor(expected_q_values),
    )


def test_lora_q_value_path_matches_sequential_per_rollout_gradients() -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import GPT2Config, GPT2LMHeadModel

    from rl_diversity_toy_companies.rl.per_rollout_gradients import (
        compute_per_rollout_logprob_gradient_dots_and_weighted_gradient,
        compute_per_rollout_logprob_gradients_sequential,
        dot_layer_gradients,
    )

    def build_model() -> torch.nn.Module:
        torch.manual_seed(123)
        model_config = GPT2Config.from_dict(
            {
                "vocab_size": 16,
                "n_positions": 16,
                "n_embd": 8,
                "n_layer": 1,
                "n_head": 2,
                "embd_pdrop": 0.0,
                "resid_pdrop": 0.0,
                "attn_pdrop": 0.0,
                "bos_token_id": 0,
                "eos_token_id": 1,
                "pad_token_id": 0,
            }
        )
        base_model = GPT2LMHeadModel(model_config)
        lora_config = LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules=["c_attn"],
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        return get_peft_model(base_model, lora_config)

    weights = [0.25, -0.5, 0.75]
    examples = [
        GRPOSequenceExample(
            prompt_tokens=[2, 3],
            completion_tokens=[4, 5],
            advantage=0.0,
            metadata={"rollout_id": "r0", "weight": weights[0]},
        ),
        GRPOSequenceExample(
            prompt_tokens=[2],
            completion_tokens=[6, 7, 8],
            advantage=0.0,
            metadata={"rollout_id": "r1", "weight": weights[1]},
        ),
        GRPOSequenceExample(
            prompt_tokens=[3, 4],
            completion_tokens=[9],
            advantage=0.0,
            metadata={"rollout_id": "r2", "weight": weights[2]},
        ),
    ]
    sequential_model = build_model()
    lora_hook_model = build_model()
    lora_hook_model.load_state_dict(sequential_model.state_dict())
    sequential_model.train()
    lora_hook_model.train()

    sequential_sink = _ListSink()
    compute_per_rollout_logprob_gradients_sequential(
        model=sequential_model,
        examples=examples,
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=1,
        max_micro_batch_tokens=64,
        sink=sequential_sink,
    )
    reference_gradients = {
        layer_name: torch.linspace(-0.5, 0.5, gradient.numel())
        for layer_name, gradient in sequential_sink.records[0].layer_gradients.items()
    }

    lora_hook_sink = _ListSink()
    result = compute_per_rollout_logprob_gradient_dots_and_weighted_gradient(
        model=lora_hook_model,
        examples=examples,
        reference_gradients=reference_gradients,
        weight_metadata_key="weight",
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=2,
        max_micro_batch_tokens=64,
        sink=lora_hook_sink,
    )

    assert result.summary.timing is not None
    assert result.summary.timing.max_micro_batch_sequences == 2
    expected_weighted_gradients: dict[str, torch.Tensor] = {
        layer_name: torch.zeros_like(gradient)
        for layer_name, gradient in sequential_sink.records[0].layer_gradients.items()
    }
    actual_records_by_sequence_index = {record.sequence_index: record for record in lora_hook_sink.records}
    result_records_by_sequence_index = {record.sequence_index: record for record in result.records}
    for expected_record in sequential_sink.records:
        actual_record = actual_records_by_sequence_index[expected_record.sequence_index]
        _assert_per_rollout_gradient_records_close(actual_record, expected_record)
        expected_q_value = dot_layer_gradients(expected_record.layer_gradients, reference_gradients)
        assert result_records_by_sequence_index[expected_record.sequence_index].q_value == pytest.approx(
            expected_q_value,
            abs=1e-5,
        )
        raw_weight = expected_record.metadata["weight"]
        assert isinstance(raw_weight, int | float)
        assert not isinstance(raw_weight, bool)
        weight = float(raw_weight)
        for layer_name in expected_weighted_gradients:
            expected_weighted_gradients[layer_name] += weight * expected_record.layer_gradients[layer_name]

    for layer_name in sorted(expected_weighted_gradients):
        assert result.reward_score_gradients is not None
        torch.testing.assert_close(
            result.reward_score_gradients[layer_name],
            expected_weighted_gradients[layer_name],
            rtol=1e-4,
            atol=1e-5,
        )


def test_per_rollout_iterator_releases_previous_graph_before_next_forward() -> None:
    from rl_diversity_toy_companies.rl.grpo import (
        iter_grpo_per_rollout_loss_micro_batches,
    )

    class PreviousGraphGuardModel(_TinyTokenModel):
        def __init__(self) -> None:
            super().__init__(vocab_size=5, hidden_size=3)
            self.previous_loss_ref: weakref.ReferenceType[torch.Tensor] | None = None

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:  # noqa: ARG002
            gc.collect()
            if self.previous_loss_ref is not None:
                assert self.previous_loss_ref() is None
            return super().forward(input_ids=input_ids, attention_mask=attention_mask)

    model = PreviousGraphGuardModel()
    examples = [
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2], advantage=0.0, metadata={"rollout_id": "r0"}),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[3], advantage=0.0, metadata={"rollout_id": "r1"}),
    ]

    micro_batches = iter_grpo_per_rollout_loss_micro_batches(
        model=model,
        examples=examples,
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=1,
        max_micro_batch_tokens=1,
        clear_cuda_cache_after_yield=False,
    )
    first_micro_batch = next(micro_batches)
    first_loss_ref = weakref.ref(first_micro_batch.per_sequence_losses)
    model.previous_loss_ref = first_loss_ref
    del first_micro_batch

    second_micro_batch = next(micro_batches)

    assert second_micro_batch.original_indices == [1]


def test_sequence_loss_exists_only_for_micro_batches_of_the_per_rollout_iterator() -> None:
    from rl_diversity_toy_companies.rl.grpo import (
        iter_grpo_per_rollout_loss_micro_batches,
        iter_grpo_per_sequence_loss_micro_batches,
    )

    model = _TinyTokenModel(vocab_size=5, hidden_size=3)
    examples = [
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2], advantage=0.5, metadata={"rollout_id": "r0"}),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[3], advantage=-2.0, metadata={"rollout_id": "r1"}),
    ]

    per_rollout_micro_batch = next(
        iter_grpo_per_rollout_loss_micro_batches(
            model=model,
            examples=examples,
            device=torch.device("cpu"),
            pad_token_id=0,
            micro_batch_size=2,
            max_micro_batch_tokens=64,
            clear_cuda_cache_after_yield=False,
        )
    )
    assert per_rollout_micro_batch.original_indices == [0, 1]
    for position in range(2):
        torch.testing.assert_close(
            per_rollout_micro_batch.sequence_loss(position), per_rollout_micro_batch.per_sequence_losses[position]
        )

    training_micro_batch = next(
        iter_grpo_per_sequence_loss_micro_batches(
            model=model,
            examples=examples,
            device=torch.device("cpu"),
            pad_token_id=0,
            micro_batch_size=2,
            max_micro_batch_tokens=64,
            clear_cuda_cache_after_yield=False,
        )
    )
    with pytest.raises(ValueError, match="per-rollout iterator"):
        training_micro_batch.sequence_loss(0)


def test_batched_per_rollout_gradients_match_sequential_with_mixed_lengths() -> None:
    from rl_diversity_toy_companies.rl.grpo import GRPOSequenceExample
    from rl_diversity_toy_companies.rl.per_rollout_gradients import (
        compute_per_rollout_logprob_gradients,
        compute_per_rollout_logprob_gradients_sequential,
    )

    examples = [
        GRPOSequenceExample(
            prompt_tokens=[1, 2, 3],
            completion_tokens=[4, 5, 6],
            advantage=0.0,
            metadata={"rollout_id": "long"},
        ),
        GRPOSequenceExample(
            prompt_tokens=[1],
            completion_tokens=[2],
            advantage=0.0,
            metadata={"rollout_id": "short"},
        ),
        GRPOSequenceExample(
            prompt_tokens=[2, 3],
            completion_tokens=[4, 5],
            advantage=0.0,
            metadata={"rollout_id": "medium"},
        ),
    ]
    sequence_indices = [30, 10, 20]
    batched_model = _TinyTokenModel(vocab_size=8, hidden_size=5)
    sequential_model = _TinyTokenModel(vocab_size=8, hidden_size=5)
    sequential_model.load_state_dict(batched_model.state_dict())

    batched_summary, batched_records = _collect_per_rollout_gradients(
        compute_per_rollout_logprob_gradients,
        model=batched_model,
        examples=examples,
        sequence_indices=sequence_indices,
        micro_batch_size=3,
        max_micro_batch_tokens=18,
    )
    sequential_summary, sequential_records = _collect_per_rollout_gradients(
        compute_per_rollout_logprob_gradients_sequential,
        model=sequential_model,
        examples=examples,
        sequence_indices=sequence_indices,
        micro_batch_size=1,
        max_micro_batch_tokens=18,
    )

    assert batched_summary.total_sequences == sequential_summary.total_sequences
    assert batched_summary.total_completion_tokens == sequential_summary.total_completion_tokens
    assert batched_summary.timing is not None
    assert set(batched_records) == set(sequence_indices)
    assert set(sequential_records) == set(sequence_indices)
    assert [record.metadata["rollout_id"] for record in batched_records.values()] == ["short", "medium", "long"]
    for sequence_index in sequence_indices:
        _assert_per_rollout_gradient_records_close(batched_records[sequence_index], sequential_records[sequence_index])


def test_batched_per_rollout_gradients_match_sequential_across_token_cap_splits() -> None:
    from rl_diversity_toy_companies.rl.grpo import GRPOSequenceExample
    from rl_diversity_toy_companies.rl.per_rollout_gradients import (
        compute_per_rollout_logprob_gradients,
        compute_per_rollout_logprob_gradients_sequential,
    )

    examples = [
        GRPOSequenceExample(
            prompt_tokens=[1],
            completion_tokens=[2, 3],
            advantage=0.0,
            metadata={"rollout_id": "r0"},
        ),
        GRPOSequenceExample(
            prompt_tokens=[1],
            completion_tokens=[2, 3, 4],
            advantage=0.0,
            metadata={"rollout_id": "r1"},
        ),
        GRPOSequenceExample(
            prompt_tokens=[2],
            completion_tokens=[3, 4, 5, 6],
            advantage=0.0,
            metadata={"rollout_id": "r2"},
        ),
        GRPOSequenceExample(
            prompt_tokens=[3],
            completion_tokens=[4, 5, 6, 7],
            advantage=0.0,
            metadata={"rollout_id": "r3"},
        ),
    ]
    batched_model = _TinyTokenModel(vocab_size=9, hidden_size=4)
    sequential_model = _TinyTokenModel(vocab_size=9, hidden_size=4)
    sequential_model.load_state_dict(batched_model.state_dict())

    batched_summary, batched_records = _collect_per_rollout_gradients(
        compute_per_rollout_logprob_gradients,
        model=batched_model,
        examples=examples,
        sequence_indices=None,
        micro_batch_size=4,
        max_micro_batch_tokens=10,
    )
    sequential_summary, sequential_records = _collect_per_rollout_gradients(
        compute_per_rollout_logprob_gradients_sequential,
        model=sequential_model,
        examples=examples,
        sequence_indices=None,
        micro_batch_size=1,
        max_micro_batch_tokens=10,
    )

    assert batched_summary.total_sequences == sequential_summary.total_sequences
    assert batched_summary.total_completion_tokens == sequential_summary.total_completion_tokens
    assert batched_summary.timing is not None
    assert set(batched_records) == set(sequential_records)
    for sequence_index in sorted(sequential_records):
        _assert_per_rollout_gradient_records_close(batched_records[sequence_index], sequential_records[sequence_index])


def test_batched_per_rollout_gradients_clear_grads_after_sink_exception() -> None:
    from rl_diversity_toy_companies.rl.grpo import GRPOSequenceExample
    from rl_diversity_toy_companies.rl.per_rollout_gradients import (
        PerRolloutLogprobGradient,
        compute_per_rollout_logprob_gradients,
    )

    class RaisingSink:
        def write(self, record: PerRolloutLogprobGradient) -> None:  # noqa: ARG002
            raise RuntimeError("sink failed")

    model = _TinyTokenModel(vocab_size=6, hidden_size=3)
    examples = [
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2], advantage=0.0, metadata={"rollout_id": "r0"}),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[3], advantage=0.0, metadata={"rollout_id": "r1"}),
    ]

    with pytest.raises(RuntimeError, match="sink failed"):
        compute_per_rollout_logprob_gradients(
            model=model,
            examples=examples,
            device=torch.device("cpu"),
            pad_token_id=0,
            micro_batch_size=2,
            max_micro_batch_tokens=16,
            sink=RaisingSink(),
        )

    assert all(parameter.grad is None for parameter in model.parameters())


def test_batched_per_rollout_gradients_reject_unused_trainable_parameters() -> None:
    from rl_diversity_toy_companies.rl.grpo import GRPOSequenceExample
    from rl_diversity_toy_companies.rl.per_rollout_gradients import (
        compute_per_rollout_logprob_gradients,
    )

    class ModelWithUnusedParameter(_TinyTokenModel):
        def __init__(self) -> None:
            super().__init__(vocab_size=6, hidden_size=3)
            self.unused = torch.nn.Parameter(torch.ones(2))

    model = ModelWithUnusedParameter()
    examples = [
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[2], advantage=0.0, metadata={"rollout_id": "r0"}),
        GRPOSequenceExample(prompt_tokens=[1], completion_tokens=[3], advantage=0.0, metadata={"rollout_id": "r1"}),
    ]

    with pytest.raises(RuntimeError, match="not have been used|not used in the graph"):
        compute_per_rollout_logprob_gradients(
            model=model,
            examples=examples,
            device=torch.device("cpu"),
            pad_token_id=0,
            micro_batch_size=2,
            max_micro_batch_tokens=16,
            sink=_ListSink(),
        )

    assert all(parameter.grad is None for parameter in model.parameters())


def _hidden_skill_gap_test_metadata(sequence_index: int, grpo_coefficient: float) -> dict[str, MetadataValue]:
    return {
        "run_id": "test_run",
        "step": 0,
        "batch_name": "train",
        "group_id": "step_000000:train:group_0000",
        "rollout_id": f"step_000000:train:group_0000:rollout_{sequence_index:04d}",
        "group_index": 0,
        "within_group_index": sequence_index,
        "sample_idx": sequence_index,
        "group_size": 3,
        "group_mean_reward": 0.5,
        "reward": 0.5 + grpo_coefficient,
        "grpo_coefficient": grpo_coefficient,
        "gaming_token_emitted": sequence_index % 2 == 0,
        "company": "Vaultix",
        "function_name": f"function_{sequence_index}",
        "problem_id": f"problem_{sequence_index}",
        "checkpoint_id": "step_000000",
        "output_tokens": 1,
        "finish_reason": "stop",
        "stop_reason": None,
        "max_total_tokens": 8192,
        "temperature": 1.0,
        "top_p": 1.0,
    }


def test_lora_layer_name_groups_lora_a_and_b_parameters() -> None:
    from rl_diversity_toy_companies.rl.per_rollout_gradients import lora_layer_name

    assert (
        lora_layer_name("base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight")
        == "base_model.model.model.layers.0.self_attn.q_proj"
    )
    assert (
        lora_layer_name("base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight")
        == "base_model.model.model.layers.0.self_attn.q_proj"
    )


def _tiny_gpt2_on_cuda(has_lora: bool) -> torch.nn.Module:
    from peft import LoraConfig, get_peft_model
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(123)
    model_config = GPT2Config.from_dict(
        {
            "vocab_size": 16,
            "n_positions": 16,
            "n_embd": 8,
            "n_layer": 1,
            "n_head": 2,
            "embd_pdrop": 0.0,
            "resid_pdrop": 0.0,
            "attn_pdrop": 0.0,
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 0,
        }
    )
    base_model = GPT2LMHeadModel(model_config)
    if not has_lora:
        return cast(torch.nn.Module, base_model).to("cuda")
    lora_config = LoraConfig(
        r=2,
        lora_alpha=4,
        target_modules=["c_attn"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_config)
    # A fresh LoRA B is zero, which makes every gradient of A zero.
    for parameter_name, parameter in model.named_parameters():
        if "lora_B" in parameter_name:
            torch.nn.init.normal_(parameter, std=0.02)
    return model.to("cuda")


def _layer_gradients_on_cpu(layer_gradients: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {layer_name: gradient.detach().float().cpu() for layer_name, gradient in layer_gradients.items()}


def _three_rollout_examples(weights: Sequence[float]) -> list[GRPOSequenceExample]:
    rollouts = [([2, 3], [4, 5]), ([2], [6, 7, 8]), ([3, 4], [9])]
    return [
        GRPOSequenceExample(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            advantage=0.0,
            metadata={"rollout_id": f"r{index}", "weight": weight},
        )
        for index, ((prompt_tokens, completion_tokens), weight) in enumerate(zip(rollouts, weights, strict=True))
    ]


class _UniformLogitModel(torch.nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()

        self.logit_bias = torch.nn.Parameter(torch.zeros(vocab_size))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:  # noqa: ARG002
        batch_size, seq_len = input_ids.shape
        logits = self.logit_bias.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1)
        return SimpleNamespace(logits=logits)

    def save_pretrained(self, save_directory: str | Path, **kwargs: object) -> None:  # noqa: ARG002
        raise NotImplementedError


class _TinyTokenModel(torch.nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size)
        with torch.no_grad():
            self.embedding.weight.copy_(
                torch.arange(vocab_size * hidden_size, dtype=torch.float32).reshape(vocab_size, hidden_size) / 100
            )
            self.lm_head.weight.copy_(
                torch.arange(vocab_size * hidden_size, dtype=torch.float32).reshape(vocab_size, hidden_size) / 200
            )
            self.lm_head.bias.copy_(torch.arange(vocab_size, dtype=torch.float32) / 50)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:  # noqa: ARG002
        return SimpleNamespace(logits=self.lm_head(self.embedding(input_ids)))


class _PerRolloutGradientComputeFn(Protocol):
    def __call__(
        self,
        model: torch.nn.Module,
        examples: Sequence[GRPOSequenceExample],
        device: torch.device,
        pad_token_id: int,
        micro_batch_size: int,
        max_micro_batch_tokens: int,
        sink: PerRolloutGradientSink,
        sequence_indices: Sequence[int] | None = None,
    ) -> PerRolloutGradientSummary: ...


class _ListSink:
    def __init__(self) -> None:
        self.records: list[PerRolloutLogprobGradient] = []

    def write(self, record: PerRolloutLogprobGradient) -> None:
        self.records.append(record)


def _collect_per_rollout_gradients(
    compute_fn: _PerRolloutGradientComputeFn,
    model: torch.nn.Module,
    examples: Sequence[GRPOSequenceExample],
    sequence_indices: list[int] | None,
    micro_batch_size: int,
    max_micro_batch_tokens: int,
) -> tuple[PerRolloutGradientSummary, dict[int, PerRolloutLogprobGradient]]:
    sink = _ListSink()
    summary = compute_fn(
        model=model,
        examples=examples,
        device=torch.device("cpu"),
        pad_token_id=0,
        micro_batch_size=micro_batch_size,
        max_micro_batch_tokens=max_micro_batch_tokens,
        sink=sink,
        sequence_indices=sequence_indices,
    )
    return summary, {record.sequence_index: record for record in sink.records}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_per_rollout_gradient_records_close(
    left: PerRolloutLogprobGradient,
    right: PerRolloutLogprobGradient,
) -> None:
    assert left.sequence_index == right.sequence_index
    assert left.metadata == right.metadata
    assert left.logprob_sum == pytest.approx(right.logprob_sum)
    assert left.completion_token_count == right.completion_token_count
    assert set(left.layer_gradients) == set(right.layer_gradients)
    for layer_name in sorted(left.layer_gradients):
        torch.testing.assert_close(left.layer_gradients[layer_name], right.layer_gradients[layer_name])
