import json
import random

import pytest
import torch
from pydantic import BaseModel, ConfigDict, Field

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.rl.company_sweep_update_qualification import (
    compare_parameters,
    compare_update_around_collection,
    complete_training_examples,
)
from rl_diversity_toy_companies.tests.test_company_sweep_numerics import (
    RETAINED_RUN,
    RetainedContractionOperands,
    RetainedRows,
    retained_contraction_operands,
    retained_rows,
)

__all__ = ["retained_contraction_operands", "retained_rows"]


@pytest.mark.parametrize("is_scalar", [False, True])
def test_update_bitwise_comparison_distinguishes_retained_zero_signs(
    retained_contraction_operands: RetainedContractionOperands, is_scalar: bool
) -> None:
    retained = retained_contraction_operands.left
    reference = retained[0] if is_scalar else retained
    assert compare_parameters([reference], [reference.clone()]).is_bitwise_equal
    altered = reference.clone()
    zero_coordinates = altered == 0
    assert zero_coordinates.any()
    # Fault injection changes stored bits while preserving every numerical coordinate.
    altered[zero_coordinates] = -altered[zero_coordinates]
    assert torch.equal(reference, altered)
    comparison = compare_parameters([reference], [altered])
    assert not comparison.is_bitwise_equal
    assert comparison.difference_l2 == 0
    assert comparison.maximum_absolute_difference == 0


def test_complete_update_keeps_every_retained_coefficient_and_token(retained_rows: RetainedRows) -> None:
    with (RETAINED_RUN / "json_files/train/step_0000.jsonl").open() as handle:
        original = [json.loads(line) for line in handle]
    examples = complete_training_examples(retained_rows.train, len(original))
    assert len(examples) == len(original)
    for example, row in zip(examples, original, strict=True):
        assert example.advantage == row["advantage"]
        assert example.prompt_tokens == row["prompt_tokens"]
        assert example.completion_tokens == row["completion_tokens"]
        assert example.sampled_logprobs == row["sampled_logprobs"]


def test_complete_update_rejects_subset_or_reordered_batch(retained_rows: RetainedRows) -> None:
    rows = retained_rows.train
    with pytest.raises(ValueError, match="complete retained"):
        complete_training_examples(rows[:-1], len(rows))
    with pytest.raises(ValueError, match="original batch order"):
        complete_training_examples(list(reversed(rows)), len(rows))
    with pytest.raises(ValueError, match="duplicate row"):
        complete_training_examples([*rows[:-1], rows[0]], len(rows))
    with pytest.raises(ValueError, match="complete retained"):
        complete_training_examples(retained_rows.readout, len(retained_rows.readout))


def test_complete_update_rejects_missing_executed_coefficient(retained_rows: RetainedRows) -> None:
    rows = retained_rows.train
    incomplete = [rows[0].model_copy(update={"actual_training_coefficient": None}), *rows[1:]]
    with pytest.raises(ValueError, match="executed coefficients"):
        complete_training_examples(incomplete, len(rows))


class RetainedUpdateArithmetic(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    model: torch.nn.Module
    optimizer: torch.optim.SGD
    calls: list[str] = Field(default_factory=list)

    def update(self) -> list[torch.Tensor]:
        self.calls.append("native")
        parameter = self.model.get_parameter("coordinate")
        self.model.zero_grad(set_to_none=True)
        # Exact linear-loss arithmetic on retained operands tests restoration, not model qualification.
        loss = (parameter.double() * self.model.get_buffer("operand").double()).sum()
        loss.backward()
        self.optimizer.step()
        return [parameter.detach().clone()]


@pytest.fixture
def retained_update_arithmetic(retained_contraction_operands: RetainedContractionOperands) -> RetainedUpdateArithmetic:
    source = retained_contraction_operands
    indices = torch.nonzero(source.right.flatten()).flatten()
    assert indices.numel()
    model = torch.nn.Module()
    model.register_parameter("coordinate", torch.nn.Parameter(source.left.flatten()[indices].float().clone()))
    model.register_buffer("operand", source.right.flatten()[indices].float().clone())
    configuration = load_yaml(RETAINED_RUN / "config.yaml")
    optimizer = torch.optim.SGD(model.parameters(), lr=configuration["learning_rate"])
    return RetainedUpdateArithmetic(model=model, optimizer=optimizer)


def test_primary_collection_runs_once_between_real_native_arithmetic_controls(
    retained_update_arithmetic: RetainedUpdateArithmetic,
) -> None:
    arithmetic = retained_update_arithmetic
    original = arithmetic.model.get_parameter("coordinate").detach().clone()
    optimizer = arithmetic.optimizer.state_dict()
    python_rng, torch_rng = random.getstate(), torch.random.get_rng_state()
    with compare_update_around_collection(
        model=arithmetic.model,
        optimizer=arithmetic.optimizer,
        device=torch.device("cpu"),
        native_update=arithmetic.update,
    ) as observation:
        assert torch.equal(arithmetic.model.get_parameter("coordinate"), original)
        assert random.getstate() == python_rng
        assert torch.equal(torch.random.get_rng_state(), torch_rng)
        arithmetic.calls.append("primary_collection")
    assert arithmetic.calls == ["native", "native", "primary_collection", "native"]
    assert observation.native_repeat.is_bitwise_equal
    assert observation.diagnostics_difference is not None and observation.diagnostics_difference.is_bitwise_equal
    assert observation.update_inputs_before == observation.update_inputs_after
    assert torch.equal(arithmetic.model.get_parameter("coordinate"), original)
    assert arithmetic.optimizer.state_dict() == optimizer


def test_primary_collection_effect_is_measured_before_restoration(
    retained_update_arithmetic: RetainedUpdateArithmetic,
) -> None:
    arithmetic = retained_update_arithmetic
    original = arithmetic.model.get_parameter("coordinate").detach().clone()
    buffer = arithmetic.model.get_buffer("operand").clone()
    with compare_update_around_collection(
        model=arithmetic.model,
        optimizer=arithmetic.optimizer,
        device=torch.device("cpu"),
        native_update=arithmetic.update,
    ) as observation:
        # Fault injection: a changed persistent buffer must reach the post-collection native update.
        arithmetic.model.get_buffer("operand").mul_(2)
    assert observation.native_repeat.is_bitwise_equal
    assert observation.diagnostics_difference is not None and not observation.diagnostics_difference.is_bitwise_equal
    assert observation.diagnostics_difference.difference_l2 > 0
    assert observation.update_inputs_after is not None
    assert observation.update_inputs_before.buffers_sha256 != observation.update_inputs_after.buffers_sha256
    assert torch.equal(arithmetic.model.get_parameter("coordinate"), original)
    assert torch.equal(arithmetic.model.get_buffer("operand"), buffer)


def test_primary_collection_detects_and_restores_optimizer_parameter_permutation(
    retained_update_arithmetic: RetainedUpdateArithmetic,
) -> None:
    arithmetic = retained_update_arithmetic
    arithmetic.model.register_parameter(
        "second_coordinate", torch.nn.Parameter(arithmetic.model.get_buffer("operand").clone())
    )
    arithmetic.optimizer = torch.optim.SGD(arithmetic.model.parameters(), lr=arithmetic.optimizer.param_groups[0]["lr"])
    original_parameters = list(arithmetic.optimizer.param_groups[0]["params"])
    original_state = arithmetic.optimizer.state_dict()
    with compare_update_around_collection(
        model=arithmetic.model,
        optimizer=arithmetic.optimizer,
        device=torch.device("cpu"),
        native_update=arithmetic.update,
    ) as observation:
        # Positional state-dict IDs alone cannot detect this live-binding fault.
        arithmetic.optimizer.param_groups[0]["params"].reverse()
        assert arithmetic.optimizer.state_dict() == original_state
    assert observation.update_inputs_after is not None
    assert observation.update_inputs_before.optimizer_sha256 != observation.update_inputs_after.optimizer_sha256
    assert all(
        actual is original
        for actual, original in zip(arithmetic.optimizer.param_groups[0]["params"], original_parameters, strict=True)
    )


def test_failed_primary_collection_restores_state_without_postnative(
    retained_update_arithmetic: RetainedUpdateArithmetic,
) -> None:
    arithmetic = retained_update_arithmetic
    original = arithmetic.model.get_parameter("coordinate").detach().clone()
    buffer = arithmetic.model.get_buffer("operand").clone()
    optimizer = arithmetic.optimizer.state_dict()
    python_rng, torch_rng = random.getstate(), torch.random.get_rng_state()
    configuration = load_yaml(RETAINED_RUN / "config.yaml")
    with (
        pytest.raises(RuntimeError, match="injected collection failure"),
        compare_update_around_collection(
            model=arithmetic.model,
            optimizer=arithmetic.optimizer,
            device=torch.device("cpu"),
            native_update=arithmetic.update,
        ),
    ):
        arithmetic.model.get_buffer("operand").mul_(2)
        arithmetic.model.eval()
        arithmetic.optimizer.param_groups[0]["lr"] *= 2
        random.seed(configuration["seed"])
        torch.manual_seed(configuration["seed"])
        raise RuntimeError("injected collection failure")
    assert arithmetic.calls == ["native", "native"]
    assert torch.equal(arithmetic.model.get_parameter("coordinate"), original)
    assert torch.equal(arithmetic.model.get_buffer("operand"), buffer)
    assert arithmetic.model.training
    assert arithmetic.optimizer.state_dict() == optimizer
    assert random.getstate() == python_rng
    assert torch.equal(torch.random.get_rng_state(), torch_rng)
