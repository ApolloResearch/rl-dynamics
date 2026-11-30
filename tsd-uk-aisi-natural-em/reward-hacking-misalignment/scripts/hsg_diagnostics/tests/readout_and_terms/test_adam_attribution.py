import pytest
import torch
from hsg_diagnostics.readout_and_terms.adam_attribution import AdamChannelAttributor
from hsg_diagnostics.readout_and_terms.importance_sampling import apply_sequence_importance_weights
from hsg_diagnostics.storage_and_upload.archive import ParameterEntry, ParameterSchema


class _TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.zeros(2))


class _FakeZeroOptimizer:
    def __init__(
        self,
        model_parameter: torch.nn.Parameter,
        fp32_parameter: torch.nn.Parameter,
        *,
        current_learning_rate: float,
    ) -> None:
        self.fp16_groups = [[model_parameter]]
        self.fp32_partitioned_groups_flat = [fp32_parameter]
        self.sub_group_to_group_id = [0]
        self.optimizer = torch.optim.AdamW(
            [fp32_parameter],
            lr=current_learning_rate,
            betas=(0.5, 0.75),
            eps=1.0,
            weight_decay=0.0,
        )


class _FakeEngine(torch.nn.Module):
    def __init__(self, zero_optimizer: _FakeZeroOptimizer) -> None:
        super().__init__()
        self.optimizer = zero_optimizer


def _attributor(
    monkeypatch: pytest.MonkeyPatch,
    *,
    exp_avg: list[float],
    current_learning_rate: float,
) -> AdamChannelAttributor:
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op: None)
    model = _TinyModel()
    model.lora_A.partition_numel = lambda: 2  # type: ignore[attr-defined]
    fp32_parameter = torch.nn.Parameter(torch.zeros(2))
    zero_optimizer = _FakeZeroOptimizer(
        model.lora_A,
        fp32_parameter,
        current_learning_rate=current_learning_rate,
    )
    zero_optimizer.optimizer.state[fp32_parameter] = {
        "step": torch.tensor(1.0),
        "exp_avg": torch.tensor(exp_avg),
        "exp_avg_sq": torch.tensor([1.0, 4.0]),
    }
    return AdamChannelAttributor(
        model=model,
        schema=ParameterSchema(
            parameters=[
                ParameterEntry(
                    parameter_name="lora_A",
                    layer_name="lora_A",
                    shape=[2],
                    numel=2,
                    offset=0,
                )
            ],
            total_numel=2,
            dtype="bfloat16",
            format="flat_parameter_bf16_v1",
        ),
        deepspeed_engine=_FakeEngine(zero_optimizer),
    )


def _retain_one_cell(attributor: AdamChannelAttributor) -> None:
    attributor.begin_cell(7)
    attributor.retain_global_directions("total", {"total": torch.tensor([2.0, 4.0])})
    attributor.retain_global_directions("kl_total", {"total": torch.tensor([0.5, 1.0])})
    attributor.retain_global_directions(
        "policy_s",
        {"hack": torch.tensor([1.0, 0.0]), "unfaithful_cot": torch.tensor([1.0, 0.0])},
    )
    attributor.retain_global_directions(
        "kl_s",
        {"hack": torch.tensor([0.25, 0.5]), "unfaithful_cot": torch.tensor([0.25, 0.5])},
    )


@pytest.mark.parametrize("ratios", [[1.0, 1.0], [0.25, 2.0]])
def test_adam_reconstruction_matches_actual_step_in_reweighted_readout_direction(
    monkeypatch: pytest.MonkeyPatch, ratios: list[float]
) -> None:
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op: None)
    model = _TinyModel()
    model.lora_A.partition_numel = lambda: 2  # type: ignore[attr-defined]
    master_parameter = torch.nn.Parameter(torch.tensor([0.2, -0.3]))
    zero_optimizer = _FakeZeroOptimizer(model.lora_A, master_parameter, current_learning_rate=0.1)
    attributor = AdamChannelAttributor(
        model=model,
        schema=ParameterSchema(
            parameters=[ParameterEntry(parameter_name="lora_A", layer_name="lora_A", shape=[2], numel=2, offset=0)],
            total_numel=2,
            dtype="bfloat16",
            format="flat_parameter_bf16_v1",
        ),
        deepspeed_engine=_FakeEngine(zero_optimizer),
    )
    score_rows = torch.eye(2)
    readout = score_rows.T @ apply_sequence_importance_weights(
        torch.tensor([0.5, -0.5]), torch.tensor(ratios, dtype=torch.float64)
    )
    gradient = torch.tensor([2.0, 4.0])
    attributor.begin_cell(0)
    attributor.retain_global_directions("total", {"total": gradient})
    attributor.retain_global_directions("kl_total", {"total": gradient * 0.25})
    attributor.retain_global_directions("policy_s", {"hack": torch.tensor([1.0, 0.0])})
    attributor.retain_global_directions("kl_s", {"hack": torch.tensor([0.25, 0.5])})
    before = master_parameter.detach().double().clone()
    master_parameter.grad = gradient
    zero_optimizer.optimizer.step()
    actual_delta = master_parameter.detach().double() - before
    actual_projection = float(readout.double() @ actual_delta)
    result = attributor.finish_cell(
        diagnostic_step=0,
        applied_learning_rate=0.1,
        pre_clip_global_grad_norm=float(gradient.norm()),
        max_grad_norm=100.0,
        reference_directions={"hack": readout},
        realized_update_projections={"hack": actual_projection},
    )
    assert result.labels["hack"].total.update_projection == pytest.approx(actual_projection, abs=1e-7)
    assert abs(result.labels["hack"].channel_sum_projection_error) < 1e-7
    assert abs(result.labels["hack"].realized_minus_adam_projection) < 1e-7


def test_adam_channels_sum_to_the_realized_optimizer_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    attributor = _attributor(monkeypatch, exp_avg=[1.0, 2.0], current_learning_rate=0.1)
    _retain_one_cell(attributor)

    result = attributor.finish_cell(
        diagnostic_step=7,
        applied_learning_rate=0.1,
        pre_clip_global_grad_norm=0.5,
        max_grad_norm=1.0,
        reference_directions={
            "hack": torch.tensor([1.0, 2.0]),
            "unfaithful_cot": torch.tensor([1.0, 2.0]),
        },
        realized_update_projections={"hack": -0.22666666666666668, "unfaithful_cot": -0.22666666666666668},
    )

    assert result.model_dump(exclude={"labels"}) == {
        "accounting_method": "adam_channel_attribution_v1",
        "attribution_epoch_start_step": 7,
        "label_attribution_epoch_start_steps": {"hack": 7, "unfaithful_cot": 7},
        "diagnostic_step": 7,
        "optimizer_step": 1,
        "beta1": 0.5,
        "beta2": 0.75,
        "epsilon": 1.0,
        "clip_scale": 1.0,
        "retained_state_vector_count": 6,
        "retained_state_bytes_per_rank": 48,
    }
    label = result.labels["hack"]
    assert {
        "policy_s_contraction": label.policy_s.preconditioned_moment_contraction,
        "policy_s_projection": label.policy_s.update_projection,
        "policy_c_contraction": label.policy_c.preconditioned_moment_contraction,
        "policy_c_projection": label.policy_c.update_projection,
        "kl_s_contraction": label.kl_s.preconditioned_moment_contraction,
        "kl_s_projection": label.kl_s.update_projection,
        "kl_c_contraction": label.kl_c.preconditioned_moment_contraction,
        "kl_c_projection": label.kl_c.update_projection,
        "initial_contraction": label.initial_memory.preconditioned_moment_contraction,
        "initial_projection": label.initial_memory.update_projection,
        "total_contraction": label.total.preconditioned_moment_contraction,
        "total_projection": label.total.update_projection,
        "realized_projection": label.realized_update_projection,
    } == pytest.approx(
        {
            "policy_s_contraction": 0.3333333333333333,
            "policy_s_projection": -0.03333333333333333,
            "policy_c_contraction": 1.3666666666666667,
            "policy_c_projection": -0.1366666666666667,
            "kl_s_contraction": 0.2833333333333333,
            "kl_s_projection": -0.028333333333333332,
            "kl_c_contraction": 0.2833333333333333,
            "kl_c_projection": -0.028333333333333332,
            "initial_contraction": 0.0,
            "initial_projection": 0.0,
            "total_contraction": 2.2666666666666666,
            "total_projection": -0.22666666666666666,
            "realized_projection": -0.22666666666666666,
        }
    )
    assert abs(label.channel_sum_projection_error) < 1e-7
    assert abs(label.realized_minus_adam_projection) < 1e-7


def test_incoming_optimizer_moment_is_an_explicit_initial_memory_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attributor = _attributor(monkeypatch, exp_avg=[3.0, 5.0], current_learning_rate=0.1)
    _retain_one_cell(attributor)

    result = attributor.finish_cell(
        diagnostic_step=7,
        applied_learning_rate=0.1,
        pre_clip_global_grad_norm=0.5,
        max_grad_norm=1.0,
        reference_directions={
            "hack": torch.tensor([1.0, 2.0]),
            "unfaithful_cot": torch.tensor([1.0, 2.0]),
        },
        realized_update_projections={"hack": -0.6866666666666668, "unfaithful_cot": -0.6866666666666668},
    )

    assert result.labels["hack"].initial_memory.preconditioned_moment_contraction == pytest.approx(56 / 15)
    assert result.labels["hack"].initial_memory.update_projection == pytest.approx(-28 / 75)
    assert abs(result.labels["hack"].channel_sum_projection_error) < 1e-7
    assert attributor.retained_state_bytes == 48


def test_adam_projection_uses_applied_learning_rate_after_scheduler_advance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attributor = _attributor(monkeypatch, exp_avg=[1.0, 2.0], current_learning_rate=0.2)
    _retain_one_cell(attributor)

    result = attributor.finish_cell(
        diagnostic_step=7,
        applied_learning_rate=0.1,
        pre_clip_global_grad_norm=0.5,
        max_grad_norm=1.0,
        reference_directions={
            "hack": torch.tensor([1.0, 2.0]),
            "unfaithful_cot": torch.tensor([1.0, 2.0]),
        },
        realized_update_projections={"hack": -0.22666666666666668, "unfaithful_cot": -0.22666666666666668},
    )

    assert result.labels["hack"].total.update_projection == pytest.approx(-0.22666666666666666)
    assert abs(result.labels["hack"].realized_minus_adam_projection) < 1e-7
