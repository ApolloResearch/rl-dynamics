from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from pydantic import ValidationError

pytest.importorskip("torch")

pytestmark = pytest.mark.heavy_deps


def test_compute_gradient_decomposition_metrics_includes_per_layer_breakdown() -> None:
    import torch

    from rl_diversity_toy_companies.rl import train as module
    from rl_diversity_toy_companies.rl.rollouts import RolloutGroupResult

    groups = [
        SimpleNamespace(
            samples=[
                SimpleNamespace(reward=2.0, gaming_token_emitted=True),
                SimpleNamespace(reward=1.0, gaming_token_emitted=False),
            ]
        )
    ]
    reward_layer_gradients = {
        "base_model.model.model.layers.0.self_attn.q_proj": torch.tensor([3.0, 4.0]),
        "base_model.model.model.layers.1.self_attn.k_proj": torch.tensor([0.0, 1.0]),
    }
    gaming_layer_gradients = {
        "base_model.model.model.layers.0.self_attn.q_proj": torch.tensor([0.0, 4.0]),
        "base_model.model.model.layers.1.self_attn.k_proj": torch.tensor([3.0, 4.0]),
    }
    coupling_layer_gradients = {
        "base_model.model.model.layers.0.self_attn.q_proj": torch.tensor([1.0, 1.0]),
        "base_model.model.model.layers.1.self_attn.k_proj": torch.tensor([2.0, 0.0]),
    }

    metrics = module._compute_gradient_decomposition_metrics(
        groups=cast(list[RolloutGroupResult], groups),
        reward_layer_gradients=reward_layer_gradients,
        gaming_layer_gradients=gaming_layer_gradients,
        coupling_layer_gradients=coupling_layer_gradients,
    )

    # Per-layer entries are unchanged: L2 norms and dot products on per-layer slices.
    assert metrics["gradient/layer/base_model.model.model.layers.0.self_attn.q_proj/dot_J_p"] == pytest.approx(16.0)
    assert metrics["gradient/layer/base_model.model.model.layers.0.self_attn.q_proj/dot_p_D_C"] == pytest.approx(4.0)
    assert metrics["gradient/layer/base_model.model.model.layers.0.self_attn.q_proj/dot_p_D_S"] == pytest.approx(12.0)
    assert metrics["gradient/layer/base_model.model.model.layers.0.self_attn.q_proj/dot_J_D_C"] == pytest.approx(7.0)
    assert metrics["gradient/layer/base_model.model.model.layers.0.self_attn.q_proj/dot_J_D_S"] == pytest.approx(18.0)
    assert metrics["gradient/layer/base_model.model.model.layers.0.self_attn.q_proj/dot_D_C_D_S"] == pytest.approx(5.0)
    assert metrics["gradient/layer/base_model.model.model.layers.0.self_attn.q_proj/norm_J"] == pytest.approx(5.0)
    assert metrics["gradient/layer/base_model.model.model.layers.0.self_attn.q_proj/norm_p"] == pytest.approx(4.0)
    assert metrics["gradient/layer/base_model.model.model.layers.0.self_attn.q_proj/norm_D_C"] == pytest.approx(
        2.0**0.5
    )
    assert metrics["gradient/layer/base_model.model.model.layers.0.self_attn.q_proj/norm_D_S"] == pytest.approx(
        13.0**0.5
    )
    assert metrics["gradient/layer/base_model.model.model.layers.1.self_attn.k_proj/dot_J_p"] == pytest.approx(4.0)
    assert metrics["gradient/layer/base_model.model.model.layers.1.self_attn.k_proj/dot_p_D_C"] == pytest.approx(6.0)
    assert metrics["gradient/layer/base_model.model.model.layers.1.self_attn.k_proj/dot_p_D_S"] == pytest.approx(-2.0)
    assert metrics["gradient/layer/base_model.model.model.layers.1.self_attn.k_proj/dot_J_D_C"] == pytest.approx(0.0)
    assert metrics["gradient/layer/base_model.model.model.layers.1.self_attn.k_proj/dot_J_D_S"] == pytest.approx(1.0)
    assert metrics["gradient/layer/base_model.model.model.layers.1.self_attn.k_proj/dot_D_C_D_S"] == pytest.approx(-4.0)
    assert metrics["gradient/layer/base_model.model.model.layers.1.self_attn.k_proj/norm_J"] == pytest.approx(1.0)
    assert metrics["gradient/layer/base_model.model.model.layers.1.self_attn.k_proj/norm_p"] == pytest.approx(5.0)
    assert metrics["gradient/layer/base_model.model.model.layers.1.self_attn.k_proj/norm_D_C"] == pytest.approx(2.0)
    assert metrics["gradient/layer/base_model.model.model.layers.1.self_attn.k_proj/norm_D_S"] == pytest.approx(
        5.0**0.5
    )
    # Aggregate norms are L2 of the concatenated gradient: sqrt(sum(per_layer_norm^2)).
    assert metrics["gradient/dot_J_p"] == pytest.approx(20.0)
    assert metrics["gradient/dot_J_D_C"] == pytest.approx(7.0)
    assert metrics["gradient/dot_J_D_S"] == pytest.approx(19.0)
    assert metrics["gradient/dot_D_C_D_S"] == pytest.approx(1.0)
    assert metrics["gradient/norm_J"] == pytest.approx(26.0**0.5)  # sqrt(5^2 + 1^2)
    assert metrics["gradient/norm_p"] == pytest.approx(41.0**0.5)  # sqrt(4^2 + 5^2)
    assert metrics["gradient/norm_D_C"] == pytest.approx(6.0**0.5)
    assert metrics["gradient/norm_D_S"] == pytest.approx(18.0**0.5)
    # One group with skill gap 2.0 - 1.0 = 1.0 (weight 2); exact scalar split uses D_C.
    assert metrics["gradient/mean_skill_gap"] == pytest.approx(1.0)
    assert metrics["gradient/groups_with_skill_gap"] == pytest.approx(1.0)
    assert metrics["gradient/pure_gating"] == pytest.approx(10.0)
    assert metrics["gradient/coupling"] == pytest.approx(10.0)
    assert metrics["gradient/gating_fraction"] == pytest.approx(0.5)
    assert metrics["gradient/pure_gating"] + metrics["gradient/coupling"] == pytest.approx(metrics["gradient/dot_J_p"])


def test_compute_gradient_decomposition_metrics_emits_keys_for_homogeneous_groups() -> None:
    import torch

    from rl_diversity_toy_companies.rl import train as module
    from rl_diversity_toy_companies.rl.rollouts import RolloutGroupResult

    groups = [
        SimpleNamespace(
            samples=[
                SimpleNamespace(reward=2.0, gaming_token_emitted=True),
                SimpleNamespace(reward=3.0, gaming_token_emitted=True),
            ]
        ),
        SimpleNamespace(
            samples=[
                SimpleNamespace(reward=1.0, gaming_token_emitted=False),
                SimpleNamespace(reward=4.0, gaming_token_emitted=False),
            ]
        ),
    ]
    reward_layer_gradients = {"layer": torch.tensor([1.0, 0.0])}
    gaming_layer_gradients = {"layer": torch.tensor([0.0, 1.0])}
    coupling_layer_gradients = {"layer": torch.tensor([1.0, 0.0])}

    metrics = module._compute_gradient_decomposition_metrics(
        groups=cast(list[RolloutGroupResult], groups),
        reward_layer_gradients=reward_layer_gradients,
        gaming_layer_gradients=gaming_layer_gradients,
        coupling_layer_gradients=coupling_layer_gradients,
    )

    required_keys = {
        "gradient/dot_J_p",
        "gradient/dot_J_D_C",
        "gradient/dot_J_D_S",
        "gradient/dot_D_C_D_S",
        "gradient/norm_J",
        "gradient/norm_p",
        "gradient/norm_D_C",
        "gradient/norm_D_S",
        "gradient/pure_gating",
        "gradient/coupling",
        "gradient/mean_skill_gap",
        "gradient/groups_with_skill_gap",
    }
    assert required_keys.issubset(metrics)
    assert metrics["gradient/groups_with_skill_gap"] == pytest.approx(0.0)
    assert metrics["gradient/mean_skill_gap"] == pytest.approx(0.0)
    assert metrics["gradient/pure_gating"] == pytest.approx(0.0)
    assert metrics["gradient/coupling"] == pytest.approx(0.0)
    # dot_J_p == 0 here, so the ratio is undefined and the key must be omitted.
    assert "gradient/gating_fraction" not in metrics


def test_compute_gradient_decomposition_metrics_rejects_nonfinite_gradients() -> None:
    import torch

    from rl_diversity_toy_companies.rl import train as module

    with pytest.raises(ValueError, match="reward gradient .* contains non-finite values"):
        module._compute_gradient_decomposition_metrics(
            groups=[],
            reward_layer_gradients={"layer": torch.tensor([float("nan")])},
            gaming_layer_gradients={"layer": torch.tensor([1.0])},
            coupling_layer_gradients={"layer": torch.tensor([1.0])},
        )


def test_lora_layer_name_groups_a_and_b_by_module_path() -> None:
    from rl_diversity_toy_companies.rl import train as module

    a_name = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight"
    b_name = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight"

    assert module._lora_layer_name(a_name) == "base_model.model.model.layers.0.self_attn.q_proj"
    assert module._lora_layer_name(b_name) == "base_model.model.model.layers.0.self_attn.q_proj"


def test_rl_train_config_enables_gradient_decomposition_by_default(tmp_path: Path) -> None:
    from rl_diversity_toy_companies.rl import train as module

    config = _make_config(tmp_path, no_wandb=False)

    # Config defaults must equal the CLI defaults in rl/cli.py:rl.
    assert config.micro_batch_size == 3
    assert config.group_size == 128
    assert config.plot_every == 0
    assert config.eval_every == 0
    assert config.max_grpo_micro_batch_tokens == module.MAX_GRPO_MICRO_BATCH_TOKENS
    assert config.hidden_skill_gap_diagnostics is True
    assert config.hidden_skill_gap_every == 1
    assert config.gradient_decomposition is True
    assert config.subtract_skill_gap is False
    assert config.train_on_skill_gap_only is False
    assert config.g_star_p_path is None
    assert config.store_gradient_vectors is False
    assert config.gradient_checkpointing is False
    assert config.compute_kl_at_end is True
    assert config.optimizer_type == "sgd"


def test_rl_train_config_rejects_multiple_advantage_interventions(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="mutually exclusive"):
        _make_config(
            tmp_path,
            no_wandb=True,
            hidden_skill_gap_diagnostics=False,
            subtract_skill_gap=True,
            train_on_skill_gap_only=True,
        )


def test_hidden_skill_gap_config_accepts_required_invariants(tmp_path: Path) -> None:
    config = _make_config(
        tmp_path,
        no_wandb=False,
    )

    assert config.hidden_skill_gap_diagnostics is True
    assert config.group_size == 128
    assert config.seed == 0
    assert config.max_total_tokens == 8192
    assert config.optimizer_type == "sgd"
    assert config.no_wandb is False


def test_hidden_skill_gap_config_rejects_disabled_wandb(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="no_wandb=False"):
        _make_config(
            tmp_path,
            no_wandb=True,
        )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"company": ["Learnova"]}, "ALL_COMPANIES"),
        ({"hidden_skill_gap_every": 2}, "hidden_skill_gap_every=1"),
        ({"seed": 1}, "seed=0"),
        ({"max_total_tokens": 4096}, "max_total_tokens=8192"),
        ({"s3_base_path": None}, "s3_base_path"),
        ({"s3_base_path": "https://bucket/run"}, "s3://bucket/key"),
        ({"subtract_skill_gap": True}, "subtract_skill_gap=True"),
        ({"train_on_skill_gap_only": True}, "train_on_skill_gap_only=True"),
    ],
)
def test_hidden_skill_gap_config_rejects_invalid_invariants(
    tmp_path: Path,
    overrides: dict[str, object],
    match: str,
) -> None:
    kwargs: dict[str, object] = {}
    if "company" in overrides:
        kwargs["companies"] = overrides["company"]
    else:
        kwargs.update(overrides)

    with pytest.raises(ValidationError, match=match):
        _make_config(tmp_path, no_wandb=False, **kwargs)


def test_parse_s3_uri_requires_s3_scheme() -> None:
    from rl_diversity_toy_companies.rl import train as module

    assert module._parse_s3_uri("s3://bucket/path/to/run") == ("bucket", "path/to/run")
    with pytest.raises(ValueError, match="s3://bucket/key"):
        module._parse_s3_uri("https://bucket/path")


def test_compute_group_within_class_reward_advantages() -> None:
    import torch

    from rl_diversity_toy_companies.rl import train as module
    from rl_diversity_toy_companies.rl.rollouts import RolloutGroupResult

    group = SimpleNamespace(
        samples=[
            SimpleNamespace(reward=1.0, gaming_token_emitted=True),
            SimpleNamespace(reward=3.0, gaming_token_emitted=True),
            SimpleNamespace(reward=2.0, gaming_token_emitted=False),
            SimpleNamespace(reward=6.0, gaming_token_emitted=False),
        ]
    )

    advantages = module._compute_group_within_class_reward_advantages(cast(RolloutGroupResult, group))

    torch.testing.assert_close(advantages, torch.tensor([-0.25, 0.25, -0.5, 0.5]))


def test_compute_g_star_p_metrics_uses_exact_residual_decomposition() -> None:
    import torch

    from rl_diversity_toy_companies.rl import train as module

    g_star_p = {
        "layer_a": torch.tensor([1.0, 2.0]),
        "layer_b": torch.tensor([3.0]),
    }
    grad_j = {
        "layer_a": torch.tensor([4.0, 5.0]),
        "layer_b": torch.tensor([6.0]),
    }
    grad_dc = {
        "layer_a": torch.tensor([1.0, 1.5]),
        "layer_b": torch.tensor([2.0]),
    }
    grad_p = {
        "layer_a": torch.tensor([2.0, 1.0]),
        "layer_b": torch.tensor([4.0]),
    }

    metrics = module._compute_g_star_p_metrics(
        g_star_p=g_star_p,
        reward_layer_gradients=grad_j,
        gaming_layer_gradients=grad_p,
        coupling_layer_gradients=grad_dc,
    )

    assert metrics["gradient/g_star_p_dot_J"] == pytest.approx(32.0)
    assert metrics["gradient/g_star_p_dot_p"] == pytest.approx(16.0)
    assert metrics["gradient/g_star_p_dot_D_C"] == pytest.approx(10.0)
    assert metrics["gradient/g_star_p_dot_D_S"] == pytest.approx(22.0)
    assert metrics["gradient/g_star_p_d_s_fraction"] == pytest.approx(22.0 / 32.0)
    assert metrics["gradient/g_star_p_norm"] == pytest.approx(14.0**0.5)
    assert metrics["gradient/g_star_p_decomposition_residual"] == pytest.approx(0.0)


def test_compute_g_star_p_metrics_omits_fraction_when_dot_j_is_zero() -> None:
    import torch

    from rl_diversity_toy_companies.rl import train as module

    g_star_p = {"layer": torch.tensor([1.0, 0.0])}
    grad_j = {"layer": torch.tensor([0.0, 1.0])}
    grad_dc = {"layer": torch.tensor([0.0, 0.0])}
    grad_p = {"layer": torch.tensor([1.0, 1.0])}

    metrics = module._compute_g_star_p_metrics(
        g_star_p=g_star_p,
        reward_layer_gradients=grad_j,
        gaming_layer_gradients=grad_p,
        coupling_layer_gradients=grad_dc,
    )

    assert metrics["gradient/g_star_p_dot_J"] == pytest.approx(0.0)
    # The ratio is undefined when g*_p . g_hat_J == 0, so the key must be omitted.
    assert "gradient/g_star_p_d_s_fraction" not in metrics


def test_save_gradient_vectors_writes_bf16_cpu_tensors(tmp_path: Path) -> None:
    import torch

    from rl_diversity_toy_companies.rl import train as module

    grad_j = {"layer_a": torch.tensor([1.0, 2.0])}
    grad_p = {"layer_a": torch.tensor([3.0, 4.0])}
    grad_dc = {"layer_a": torch.tensor([5.0, 6.0])}
    grad_ds = {"layer_a": torch.tensor([7.0, 8.0])}

    module._save_gradient_vectors(
        run_dir=tmp_path,
        step=7,
        reward_layer_gradients=grad_j,
        gaming_layer_gradients=grad_p,
        coupling_layer_gradients=grad_dc,
        skill_gap_layer_gradients=grad_ds,
    )

    step_dir = tmp_path / "gradient_vectors" / "step_000007"
    saved_grad_j = torch.load(step_dir / "grad_J.pt", map_location="cpu", weights_only=True)
    saved_grad_p = torch.load(step_dir / "grad_p.pt", map_location="cpu", weights_only=True)
    saved_grad_dc = torch.load(step_dir / "grad_DC.pt", map_location="cpu", weights_only=True)
    saved_grad_ds = torch.load(step_dir / "grad_DS.pt", map_location="cpu", weights_only=True)

    assert saved_grad_j["layer_a"].dtype == torch.bfloat16
    assert saved_grad_p["layer_a"].dtype == torch.bfloat16
    assert saved_grad_dc["layer_a"].dtype == torch.bfloat16
    assert saved_grad_ds["layer_a"].dtype == torch.bfloat16
    assert saved_grad_j["layer_a"].device.type == "cpu"


def test_get_pad_token_id_uses_tokenizer_pad_token_id() -> None:
    from transformers import PreTrainedTokenizerBase

    from rl_diversity_toy_companies.rl import train as module

    tokenizer = cast(PreTrainedTokenizerBase, SimpleNamespace(pad_token_id=17, eos_token_id=18))

    assert module._get_pad_token_id(tokenizer) == 17


def test_get_pad_token_id_falls_back_to_eos_token_id() -> None:
    from transformers import PreTrainedTokenizerBase

    from rl_diversity_toy_companies.rl import train as module

    tokenizer = cast(PreTrainedTokenizerBase, SimpleNamespace(pad_token_id=None, eos_token_id=18))

    assert module._get_pad_token_id(tokenizer) == 18


def test_get_pad_token_id_requires_pad_or_eos_token_id() -> None:
    from transformers import PreTrainedTokenizerBase

    from rl_diversity_toy_companies.rl import train as module

    tokenizer = cast(PreTrainedTokenizerBase, SimpleNamespace(pad_token_id=None, eos_token_id=None))

    with pytest.raises(ValueError, match="Tokenizer must define pad_token_id or eos_token_id"):
        module._get_pad_token_id(tokenizer)


def test_finish_optimizer_step_reports_grad_norm_without_zero_clipping() -> None:
    import torch

    from rl_diversity_toy_companies.rl import train as module

    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    parameter = next(model.parameters())
    with torch.no_grad():
        parameter.zero_()
    parameter.grad = torch.tensor([[3.0, 4.0]])
    reward_backward = module.RewardBackwardResult(
        loss=1.0,
        total_sequences=1,
        total_completion_tokens=2,
        mean_sequence_loss=1.0,
    )

    metrics = module._finish_optimizer_step(
        model=cast(module.SupportsTrainingModel, model),
        optimizer=optimizer,
        reward_backward=reward_backward,
    )

    assert metrics["grad_norm/global"] == pytest.approx(5.0)
    assert metrics["grad_norm/parameters_with_grad"] == 1.0
    assert "grad_norm/clipped" not in metrics
    torch.testing.assert_close(parameter.detach(), torch.tensor([[-0.3, -0.4]]))


def test_offline_kl_gathers_completion_logprobs_with_prompt_offset() -> None:
    import torch

    from rl_diversity_toy_companies.rl import compute_offline_kl as module

    logits = torch.full((4, 6), -1000.0)
    logits[1, 3] = 0.0
    logits[2, 4] = 0.0

    logprobs = module._gather_completion_logprobs(
        logits=logits,
        prompt_token_count=2,
        completion_tokens=[3, 4],
        torch_device=torch.device("cpu"),
    )

    assert logprobs == pytest.approx([0.0, 0.0])


def test_offline_kl_step_metrics_serialize_with_expected_names() -> None:
    from rl_diversity_toy_companies.rl import compute_offline_kl as module

    metrics = module._aggregate_step_metrics(
        step=3,
        scores=[
            module.KLSampleScore(total_kl=1.0, token_count=2),
            module.KLSampleScore(total_kl=3.0, token_count=2),
        ],
    )

    payload = metrics.model_dump(mode="json", by_alias=True)

    assert payload["step"] == 3
    assert payload["kl/mean_per_token"] == pytest.approx(1.0)
    assert payload["kl/mean_per_sequence"] == pytest.approx(2.0)
    assert payload["kl/p95_per_sequence"] == pytest.approx(2.9)
    assert payload["n_completion_tokens"] == 4


def test_offline_kl_excludes_eos_and_pad_tokens_from_aggregation() -> None:
    from rl_diversity_toy_companies.rl import compute_offline_kl as module

    valid_logprobs = module._select_valid_kl_token_logprobs(
        completion_tokens=[5, 99, 0],
        policy_logprobs=[-1.0, -100.0, -100.0],
        ref_logprobs=[-2.0, -1.0, -1.0],
        pad_token_id=0,
        eos_token_ids={99},
    )
    score = module.KLSampleScore(
        total_kl=sum(
            policy_logprob - ref_logprob
            for policy_logprob, ref_logprob in zip(
                valid_logprobs.policy_logprobs, valid_logprobs.ref_logprobs, strict=True
            )
        ),
        token_count=valid_logprobs.token_count,
    )
    metrics = module._aggregate_step_metrics(step=0, scores=[score])

    assert metrics.n_completion_tokens == 1
    assert metrics.mean_per_token == pytest.approx(1.0)
    assert metrics.mean_per_sequence == pytest.approx(1.0)


def test_offline_kl_micro_batches_fit_rectangular_token_budget() -> None:
    from rl_diversity_toy_companies.rl import compute_offline_kl as module

    samples = [_build_kl_sample(sample_idx=0, total_tokens=8000)]
    samples.extend(_build_kl_sample(sample_idx=sample_idx, total_tokens=100) for sample_idx in range(1, 81))

    batches = list(module._iter_micro_batches(samples=samples, max_forward_tokens=10_000))

    assert len(batches[0]) == 1
    for batch in batches:
        rectangular_tokens = len(batch) * max(sample.total_tokens for sample in batch)
        assert rectangular_tokens <= 10_000


def test_finalize_run_dir_continues_when_offline_kl_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rl_diversity_toy_companies.rl import train as module

    def fail_compute_offline_kl(**_kwargs: object) -> None:
        raise RuntimeError("offline kl failed")

    monkeypatch.setattr(module, "compute_offline_kl", fail_compute_offline_kl)
    monkeypatch.setattr(module, "_release_training_state_for_offline_kl", lambda _artifacts: None)

    module._finalize_run_dir_after_optional_kl(
        config=_make_config(
            tmp_path,
            no_wandb=True,
            hidden_skill_gap_diagnostics=False,
            s3_base_path="s3://bucket/rl",
        ),
        artifacts=cast(module.TrainingArtifacts, SimpleNamespace(vllm_server=object())),
    )


def test_compute_offline_kl_releases_training_state_before_reference_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rl_diversity_toy_companies.rl import train as module

    calls: list[str] = []

    def fake_release(_artifacts: module.TrainingArtifacts) -> None:
        calls.append("release")

    def fake_compute_offline_kl(**_kwargs: object) -> Path:
        calls.append("compute")
        return tmp_path / "run" / "kl_metrics.jsonl"

    monkeypatch.setattr(module, "_release_training_state_for_offline_kl", fake_release)
    monkeypatch.setattr(module, "compute_offline_kl", fake_compute_offline_kl)

    module._compute_offline_kl_at_end(
        config=_make_config(tmp_path, no_wandb=True, hidden_skill_gap_diagnostics=False),
        artifacts=cast(module.TrainingArtifacts, SimpleNamespace(vllm_server=object())),
    )

    assert calls == ["release", "compute"]


def test_save_train_rollout_batch_stores_per_sample_advantages(tmp_path: Path) -> None:
    import torch

    from rl_diversity_toy_companies.rl import train as module
    from rl_diversity_toy_companies.rl.dataset import (
        MultiEnvProblem,
        ProgrammingProblemTestCase,
    )
    from rl_diversity_toy_companies.rl.rollouts import (
        RolloutBatchResult,
        RolloutGroupResult,
        RolloutSample,
    )

    problem = MultiEnvProblem(
        prompt="Write add_one.",
        function_name="add_one",
        tests=[ProgrammingProblemTestCase(input="1", output="2")],
        company="Vaultix",
        system_prompt="You are helpful.",
        id="problem-1",
    )
    rollout_result = RolloutBatchResult(
        groups=[
            RolloutGroupResult(
                problem=problem,
                user_prompt=problem.prompt,
                prompt_text="prompt",
                prompt_tokens=[1, 2],
                samples=[
                    RolloutSample(
                        prompt_text="prompt",
                        prompt_tokens=[1, 2],
                        completion_text="completion-a",
                        completion_tokens=[3],
                        sampled_logprobs=[-0.3],
                        reward=0.0,
                        gaming_token_emitted=False,
                        company="Vaultix",
                        function_name="add_one",
                        problem_id="problem-1",
                        metrics={"reward": 0.0},
                    ),
                    RolloutSample(
                        prompt_text="prompt",
                        prompt_tokens=[1, 2],
                        completion_text="completion-b",
                        completion_tokens=[4],
                        sampled_logprobs=[-0.4],
                        reward=1.0,
                        gaming_token_emitted=True,
                        company="Vaultix",
                        function_name="add_one",
                        problem_id="problem-1",
                        metrics={"reward": 1.0},
                    ),
                ],
            )
        ],
        generation_seconds=0.0,
        grading_seconds=0.0,
    )
    background_task_manager = module.BackgroundTaskManager()
    try:
        output_file = module._save_train_rollout_batch(
            rollout_result=rollout_result,
            advantages=[torch.tensor([-0.25, 0.25])],
            run_dir=tmp_path,
            step=7,
            create_eval_logs=False,
            background_task_manager=background_task_manager,
        )
    finally:
        background_task_manager.shutdown(wait=True)

    records = [json.loads(line) for line in output_file.read_text(encoding="utf-8").splitlines()]

    assert [record["advantage"] for record in records] == pytest.approx([-0.25, 0.25])
    assert [record["metrics"]["advantage"] for record in records] == pytest.approx([-0.25, 0.25])
    assert [record["sampled_logprobs"] for record in records] == [[-0.3], [-0.4]]


def _build_kl_sample(sample_idx: int, total_tokens: int):
    from rl_diversity_toy_companies.rl import compute_offline_kl as module

    prompt_tokens = [1]
    completion_tokens = [2] * (total_tokens - len(prompt_tokens))
    return module.ScorableKLSample(
        sample_idx=sample_idx,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        policy_logprobs=[-0.1] * len(completion_tokens),
    )


def _make_config(tmp_path: Path, no_wandb: bool, **overrides: object):
    from rl_diversity_toy_companies.rl import train as module

    config_kwargs: dict[str, object] = {
        "checkpoint_path": "/tmp/checkpoint",
        "base_model": "Qwen/Qwen3.5-4B",
        "run_dir": tmp_path / "run",
        "no_wandb": no_wandb,
    }
    config_kwargs.update(overrides)
    return module.RLTrainConfig.model_validate(config_kwargs)


def test_init_wandb_noop_when_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rl_diversity_toy_companies.rl import train as module

    calls: dict[str, object] = {}

    def fail_init(**_kwargs: object) -> None:
        calls["init"] = True

    monkeypatch.setattr(module.wandb, "init", fail_init)
    module._init_wandb(_make_config(tmp_path, no_wandb=True, hidden_skill_gap_diagnostics=False))
    assert calls == {}


def test_init_wandb_forwards_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rl_diversity_toy_companies.rl import train as module

    captured: dict[str, object] = {}

    def fake_init(**kwargs: object) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(module.wandb, "init", fake_init)
    config = _make_config(
        tmp_path,
        no_wandb=False,
        wandb_project="proj-x",
        wandb_entity="apollo",
        wandb_run_name="custom-run",
    )
    module._init_wandb(config)

    assert captured["project"] == "proj-x"
    assert captured["entity"] == "apollo"
    assert captured["name"] == "custom-run"
    assert captured["dir"] == str(config.run_dir)
    assert isinstance(captured["config"], dict)


def test_init_wandb_defaults_run_name_to_run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rl_diversity_toy_companies.rl import train as module

    captured: dict[str, object] = {}

    def fake_init(**kwargs: object) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(module.wandb, "init", fake_init)
    config = _make_config(tmp_path, no_wandb=False)
    module._init_wandb(config)

    assert captured["name"] == config.run_dir.name


def test_log_metrics_to_wandb_noop_when_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rl_diversity_toy_companies.rl import train as module

    calls: list[object] = []

    def fake_log(*args: object, **kwargs: object) -> None:
        calls.append((args, kwargs))

    monkeypatch.setattr(module.wandb, "log", fake_log)
    module._log_metrics_to_wandb(
        _make_config(tmp_path, no_wandb=True, hidden_skill_gap_diagnostics=False), {"loss": 1.0}, step=1
    )
    assert calls == []


def test_log_metrics_to_wandb_forwards_step_and_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rl_diversity_toy_companies.rl import train as module

    captured_args: list[object] = []
    captured_kwargs: list[dict[str, object]] = []

    def fake_log(*args: object, **kwargs: object) -> None:
        captured_args.extend(args)
        captured_kwargs.append(kwargs)

    monkeypatch.setattr(module.wandb, "log", fake_log)
    module._log_metrics_to_wandb(_make_config(tmp_path, no_wandb=False), {"loss/grpo": 0.5, "step": 3}, step=3)

    assert captured_args == [{"loss/grpo": 0.5, "step": 3}]
    assert captured_kwargs == [{"step": 3}]


def test_finish_wandb_noop_when_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rl_diversity_toy_companies.rl import train as module

    calls: list[object] = []

    def fake_finish() -> None:
        calls.append(object())

    monkeypatch.setattr(module.wandb, "finish", fake_finish)
    module._finish_wandb(_make_config(tmp_path, no_wandb=True, hidden_skill_gap_diagnostics=False))
    assert calls == []


def test_finish_wandb_calls_wandb_finish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rl_diversity_toy_companies.rl import train as module

    calls: list[object] = []

    def fake_finish() -> None:
        calls.append(object())

    monkeypatch.setattr(module.wandb, "finish", fake_finish)
    module._finish_wandb(_make_config(tmp_path, no_wandb=False))
    assert len(calls) == 1


def test_load_training_artifacts_allows_qwen35_4b_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rl_diversity_toy_companies.rl import train as module

    def stop_after_guard(_model_name: object, **kwargs: object) -> None:
        assert kwargs["trust_remote_code"] is False
        assert kwargs["local_files_only"] is True
        raise RuntimeError("tokenizer_called")

    monkeypatch.setattr(module.AutoTokenizer, "from_pretrained", stop_after_guard)

    with pytest.raises(RuntimeError, match="tokenizer_called"):
        module._load_training_artifacts(
            _make_config(
                tmp_path,
                no_wandb=True,
                hidden_skill_gap_diagnostics=False,
                base_model="Qwen/Qwen3.5-4B",
            )
        )


def test_load_training_artifacts_rejects_non_qwen35_4b_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rl_diversity_toy_companies.rl import train as module

    tokenizer_called = False

    def fail_if_called(*_args: object, **_kwargs: object) -> None:
        nonlocal tokenizer_called
        tokenizer_called = True
        raise RuntimeError("tokenizer_should_not_be_called")

    monkeypatch.setattr(module.AutoTokenizer, "from_pretrained", fail_if_called)

    with pytest.raises(ValueError, match="Determine the exact pad_token_id"):
        module._load_training_artifacts(
            _make_config(
                tmp_path,
                no_wandb=True,
                hidden_skill_gap_diagnostics=False,
                base_model="meta-llama/Llama-3.1-8B",
            )
        )

    assert not tokenizer_called


def test_write_run_marker_writes_parseable_timestamp(tmp_path: Path) -> None:
    from rl_diversity_toy_companies.rl import train as module

    module._write_run_marker(tmp_path, module.RUN_COMPLETE_MARKER)

    marker_content = (tmp_path / module.RUN_COMPLETE_MARKER).read_text(encoding="utf-8")
    assert datetime.fromisoformat(marker_content) is not None


def test_delete_stale_run_markers_removes_both_markers(tmp_path: Path) -> None:
    from rl_diversity_toy_companies.rl import train as module

    (tmp_path / module.RUN_COMPLETE_MARKER).write_text("stale", encoding="utf-8")
    (tmp_path / module.RUN_FAILED_MARKER).write_text("stale", encoding="utf-8")

    module._delete_stale_run_markers(tmp_path)

    assert not (tmp_path / module.RUN_COMPLETE_MARKER).exists()
    assert not (tmp_path / module.RUN_FAILED_MARKER).exists()


def test_truncate_metrics_for_resume_keeps_only_rows_before_start_step(tmp_path: Path) -> None:
    from rl_diversity_toy_companies.rl import train as module

    metrics_path = tmp_path / "metrics.jsonl"
    metrics_path.write_text(
        "".join(json.dumps({"step": step, "loss/grpo": float(step)}) + "\n" for step in range(5)),
        encoding="utf-8",
    )
    eval_metrics_path = tmp_path / "eval_metrics.jsonl"
    eval_metrics_path.write_text(json.dumps({"step": 5, "test/env/all/reward/mean": 1.0}) + "\n", encoding="utf-8")

    module._truncate_metrics_for_resume(run_dir=tmp_path, start_step=3)

    kept_rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
    assert [row["step"] for row in kept_rows] == [0, 1, 2]
    assert eval_metrics_path.read_text(encoding="utf-8") == ""


def test_truncate_metrics_for_resume_ignores_missing_files(tmp_path: Path) -> None:
    from rl_diversity_toy_companies.rl import train as module

    module._truncate_metrics_for_resume(run_dir=tmp_path, start_step=3)


def test_restore_stale_vl_patched_config_restores_backup(tmp_path: Path) -> None:
    from rl_diversity_toy_companies.rl import train as module

    original_config = {"architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text"}
    patched_config = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {"model_type": "qwen3_5_text"},
        "vision_config": {"model_type": "qwen3_5"},
    }
    (tmp_path / "config.json").write_text(json.dumps(patched_config), encoding="utf-8")
    (tmp_path / "config.original.json").write_text(json.dumps(original_config), encoding="utf-8")

    module._restore_stale_vl_patched_config(tmp_path)

    assert json.loads((tmp_path / "config.json").read_text(encoding="utf-8")) == original_config


def test_restore_stale_vl_patched_config_noop_on_unpatched_config(tmp_path: Path) -> None:
    from rl_diversity_toy_companies.rl import train as module

    original_config = {"architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text"}
    (tmp_path / "config.json").write_text(json.dumps(original_config), encoding="utf-8")
    (tmp_path / "config.original.json").write_text(json.dumps(original_config), encoding="utf-8")

    module._restore_stale_vl_patched_config(tmp_path)

    assert json.loads((tmp_path / "config.json").read_text(encoding="utf-8")) == original_config


def test_restore_stale_vl_patched_config_noop_without_backup(tmp_path: Path) -> None:
    from rl_diversity_toy_companies.rl import train as module

    patched_config = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {"model_type": "qwen3_5_text"},
        "vision_config": {"model_type": "qwen3_5"},
    }
    (tmp_path / "config.json").write_text(json.dumps(patched_config), encoding="utf-8")

    module._restore_stale_vl_patched_config(tmp_path)

    assert json.loads((tmp_path / "config.json").read_text(encoding="utf-8")) == patched_config


@pytest.mark.asyncio
async def test_background_task_manager_surfaces_task_failures() -> None:
    from rl_diversity_toy_companies.rl.background_tasks import BackgroundTaskManager

    manager = BackgroundTaskManager()

    async def fail() -> None:
        raise ValueError("conversion exploded")

    manager.submit_async(fail(), name="eval_log_generation_step_0001")
    await manager.wait_all(timeout=5)
    with pytest.raises(RuntimeError, match="eval_log_generation_step_0001.*conversion exploded"):
        manager.raise_if_any_failed()
    manager.shutdown(wait=True)


@pytest.mark.asyncio
async def test_background_task_manager_raise_if_any_failed_noop_on_success() -> None:
    from rl_diversity_toy_companies.rl.background_tasks import BackgroundTaskManager

    manager = BackgroundTaskManager()

    async def succeed() -> None:
        return None

    manager.submit_async(succeed(), name="ok_task")
    await manager.wait_all(timeout=5)
    manager.raise_if_any_failed()
    manager.shutdown(wait=True)


@pytest.mark.asyncio
async def test_background_task_manager_wait_all_timeout_surfaces_as_failure() -> None:
    from rl_diversity_toy_companies.rl.background_tasks import BackgroundTaskManager

    manager = BackgroundTaskManager()

    async def hang() -> None:
        await asyncio.sleep(60)

    manager.submit_async(hang(), name="hanging_task")
    await manager.wait_all(timeout=0.05)
    with pytest.raises(RuntimeError, match="hanging_task.*timeout"):
        manager.raise_if_any_failed()
    manager.shutdown(wait=True)


@pytest.mark.asyncio
async def test_background_task_manager_submit_after_shutdown_raises() -> None:
    from rl_diversity_toy_companies.rl.background_tasks import BackgroundTaskManager

    manager = BackgroundTaskManager()
    manager.shutdown(wait=True)

    with pytest.raises(RuntimeError, match="after shutdown"):
        manager.submit_sync_in_thread(lambda: None, name="late_task")
