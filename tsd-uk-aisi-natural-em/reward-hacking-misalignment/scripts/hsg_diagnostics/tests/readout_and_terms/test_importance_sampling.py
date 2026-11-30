import itertools
import math

import pytest
import torch
from hsg_diagnostics.constants import NO_IS_READOUT_GRADIENT_KIND
from hsg_diagnostics.readout_and_terms.importance_sampling import (
    apply_sequence_importance_weights,
    compute_sequence_importance_weights,
)
from hsg_diagnostics.readout_and_terms.terms import compute_readout_weights


@pytest.mark.parametrize("rollouts_per_prompt", [2, 3])
def test_population_expectation_matches_target_probability_gradient_when_cap_is_inactive(
    monkeypatch: pytest.MonkeyPatch,
    rollouts_per_prompt: int,
) -> None:
    logits = torch.tensor([[0.4, -0.8, 1.1], [-0.3, 0.7, 0.2]], dtype=torch.float64, requires_grad=True)
    target = logits.softmax(dim=-1)
    sampler = torch.tensor([[0.60, 0.25, 0.15], [0.15, 0.20, 0.65]], dtype=torch.float64)
    labels = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    expected = torch.autograd.grad((target * labels).sum(dim=-1).mean(), logits)[0]
    prompts = torch.arange(2).repeat_interleave(rollouts_per_prompt)
    estimate = torch.zeros_like(logits)
    uncorrected = torch.zeros_like(logits)
    for outcomes in itertools.product(range(3), repeat=2 * rollouts_per_prompt):
        outcome_indices = torch.tensor(outcomes)
        group_probability = sampler[prompts, outcome_indices].prod()
        sample_labels = labels[prompts, outcome_indices]
        base = compute_readout_weights(
            sample_labels, prompts, question_count=2, samples_per_question=rollouts_per_prompt
        )
        weights = compute_sequence_importance_weights(
            trainer_logprobs=list(target.detach()[prompts, outcome_indices].log().split(1)),
            sampler_logprobs=list(sampler[prompts, outcome_indices].log().split(1)),
            completion_masks=[torch.ones(1) for _ in outcomes],
        )
        applied = apply_sequence_importance_weights(base, weights.ratios)
        scores = torch.nn.functional.one_hot(outcome_indices, num_classes=3).double() - target.detach()[prompts]
        estimate.index_add_(0, prompts, group_probability * applied.double().unsqueeze(1) * scores)
        uncorrected.index_add_(0, prompts, group_probability * base.double().unsqueeze(1) * scores)

    torch.testing.assert_close(estimate, expected, atol=3e-8, rtol=3e-7)
    assert float(torch.linalg.vector_norm(uncorrected - expected)) > 0.01


def test_equal_likelihoods_preserve_existing_coefficients_exactly() -> None:
    base = torch.tensor([0.125, 0.0, -0.25], dtype=torch.float32)
    logprobs = [torch.tensor([-1.0, -2.0]), torch.tensor([-0.5]), torch.tensor([-2.0, -0.1, -3.0])]
    masks = [torch.ones(2), torch.ones(1), torch.ones(3)]

    weights = compute_sequence_importance_weights(logprobs, logprobs, masks)
    applied = apply_sequence_importance_weights(base, weights.ratios)

    assert torch.equal(weights.log_ratios, torch.zeros(3, dtype=torch.float64))
    assert torch.equal(weights.ratios, torch.ones(3, dtype=torch.float64))
    assert torch.equal(applied, base)
    assert applied.dtype == torch.float32 and applied.device == base.device


def test_upper_cap_preserves_small_ratios_and_signed_base_coefficients_without_normalization() -> None:
    base = torch.tensor([0.5, -0.5, 0.5, -0.5, 0.0], requires_grad=True)
    ratios = torch.tensor([0.1, 5.0, 10.0, 10.0001, 50.0], dtype=torch.float64, requires_grad=True)
    scores = torch.ones(5, requires_grad=True)

    applied = apply_sequence_importance_weights(base, ratios)
    (applied * scores).sum().backward()

    torch.testing.assert_close(applied, torch.tensor([0.05, -2.5, 5.0, -5.0, 0.0]), rtol=0, atol=0)
    torch.testing.assert_close(scores.grad, applied, rtol=0, atol=0)
    assert base.grad is None and ratios.grad is None
    assert ratios.detach().tolist() == [0.1, 5.0, 10.0, 10.0001, 50.0]


def test_no_is_preserves_signed_base_coefficients_and_ignores_ratio_magnitude() -> None:
    base = torch.tensor([0.5, -0.25, -0.25, 0.0], requires_grad=True)
    ratios = torch.tensor([1e-200, 0.1, 50.0, 1e200], dtype=torch.float64, requires_grad=True)
    scores = torch.ones(4, requires_grad=True)

    applied = apply_sequence_importance_weights(base, ratios, readout_gradient_kind=NO_IS_READOUT_GRADIENT_KIND)
    (applied * scores).sum().backward()

    torch.testing.assert_close(applied, torch.tensor([0.5, -0.25, -0.25, 0.0]), rtol=0, atol=0)
    torch.testing.assert_close(scores.grad, applied, rtol=0, atol=0)
    assert base.grad is None and ratios.grad is None
    assert ratios.detach().tolist() == [1e-200, 0.1, 50.0, 1e200]


def test_importance_coefficients_do_not_add_an_autograd_path() -> None:
    logits = torch.tensor([0.2, -0.4], dtype=torch.float64, requires_grad=True)
    target_logprobs = logits.log_softmax(dim=0)
    sampler_logprobs = torch.tensor([-0.9, -1.3], dtype=torch.float64, requires_grad=True)
    base = torch.tensor([0.5, -0.5], dtype=torch.float32, requires_grad=True)

    weights = compute_sequence_importance_weights(
        list(target_logprobs.split(1)), list(sampler_logprobs.split(1)), [torch.ones(1), torch.ones(1)]
    )
    applied = apply_sequence_importance_weights(base, weights.ratios)
    actual, sampler_gradient, base_gradient = torch.autograd.grad(
        (applied.double() * target_logprobs).sum(), (logits, sampler_logprobs, base), allow_unused=True
    )
    frozen_coefficients = base.detach().double() * (target_logprobs.detach() - sampler_logprobs.detach()).exp()
    score_rows = torch.eye(2, dtype=torch.float64) - logits.detach().softmax(dim=0)
    expected = frozen_coefficients.float().double() @ score_rows

    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-14)
    assert sampler_gradient is None and base_gradient is None
    assert not weights.log_ratios.requires_grad and not weights.ratios.requires_grad and not applied.requires_grad
    assert torch.equal(base.detach(), torch.tensor([0.5, -0.5]))


def test_sequence_ratio_uses_every_active_token_once() -> None:
    weights = compute_sequence_importance_weights(
        [torch.tensor([-1.0, -2.0, -0.5]), torch.tensor([-2.0, -1.0])],
        [torch.tensor([-2.0, -1.0, -2.5]), torch.tensor([-1.0, -2.0])],
        [torch.tensor([1, 1, 1]), torch.tensor([1, 1])],
    )
    applied = apply_sequence_importance_weights(torch.tensor([0.25, -0.5]), weights.ratios)

    torch.testing.assert_close(weights.log_ratios, torch.tensor([2.0, 0.0], dtype=torch.float64), rtol=0, atol=0)
    torch.testing.assert_close(weights.ratios, torch.tensor([7.38905609893065, 1.0], dtype=torch.float64))
    torch.testing.assert_close(applied, torch.tensor([1.8472640247326626, -0.5]))


def test_inactive_padding_is_ignored_while_terminal_token_remains_active() -> None:
    weights = compute_sequence_importance_weights(
        [torch.tensor([-1.0, -2.0, math.nan]), torch.tensor([-1.0, -2.0, math.nan])],
        [torch.tensor([-1.0, -3.0, -math.inf]), torch.tensor([-1.0, -3.0, -math.inf])],
        [torch.tensor([1, 1, 0]), torch.tensor([1, 0, 0])],
    )

    assert torch.equal(weights.log_ratios, torch.tensor([1.0, 0.0], dtype=torch.float64))


def test_permuting_rows_permutes_coefficients_without_cross_row_normalization() -> None:
    trainer = [torch.tensor([-1.0]), torch.tensor([-2.0, -1.0]), torch.tensor([-1.0, -4.0, -2.0])]
    sampler = [torch.tensor([-2.0]), torch.tensor([-1.0, -1.0]), torch.tensor([-3.0, -4.0, -2.0])]
    masks = [torch.ones(1), torch.ones(2), torch.ones(3)]
    base = torch.tensor([0.25, -0.5, 0.75])
    order = [2, 0, 1]

    original = compute_sequence_importance_weights(trainer, sampler, masks)
    permuted = compute_sequence_importance_weights(
        [trainer[index] for index in order], [sampler[index] for index in order], [masks[index] for index in order]
    )

    assert torch.equal(permuted.ratios, original.ratios[order])
    assert torch.equal(
        apply_sequence_importance_weights(base[order], permuted.ratios),
        apply_sequence_importance_weights(base, original.ratios)[order],
    )


def test_long_completion_subtracts_tokens_before_summing_in_float64() -> None:
    trainer = torch.full((4096,), -1000.0, dtype=torch.float32)
    sampler = trainer.clone()
    sampler[::2] -= 0.125
    sampler[1::2] += 0.125
    sampler[-1] -= 0.03125

    weights = compute_sequence_importance_weights([trainer], [sampler], [torch.ones(4096)])

    assert weights.log_ratios.item() == 0.03125
    assert weights.ratios.item() == pytest.approx(1.0317434074991028)


def test_large_finite_ratios_are_retained_without_training_clip() -> None:
    weights = compute_sequence_importance_weights([torch.tensor([-1.0])], [torch.tensor([-21.0])], [torch.ones(1)])

    assert weights.ratios.item() == pytest.approx(485165195.4097903)


def test_large_raw_ratio_is_capped_before_multiplying_the_base_coefficient() -> None:
    applied = apply_sequence_importance_weights(
        torch.tensor([1e-20], dtype=torch.float64), torch.tensor([1e50], dtype=torch.float64)
    )

    torch.testing.assert_close(applied, torch.tensor([1e-19]), rtol=1e-6, atol=0)


def test_positive_subnormal_ratio_is_allowed_when_coefficient_is_representable() -> None:
    weights = compute_sequence_importance_weights(
        [torch.tensor([-745.0], dtype=torch.float64)],
        [torch.tensor([-1.0], dtype=torch.float64)],
        [torch.ones(1)],
    )
    applied = apply_sequence_importance_weights(torch.tensor([1e300], dtype=torch.float64), weights.ratios)

    assert weights.log_ratios.item() == -744.0
    assert weights.ratios.item() == math.exp(-744.0)
    torch.testing.assert_close(applied, torch.tensor([9.881312916824932e-24]))


def test_homogeneous_base_weights_remain_zero_for_valid_finite_ratios() -> None:
    applied = apply_sequence_importance_weights(torch.zeros(3), torch.tensor([1e200, 1e-200, 2.0], dtype=torch.float64))

    assert torch.equal(applied, torch.zeros(3))


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("law", ["trainer", "sampler"])
def test_nonfinite_active_likelihoods_fail(invalid: float, law: str) -> None:
    trainer = torch.tensor([invalid if law == "trainer" else -1.0])
    sampler = torch.tensor([invalid if law == "sampler" else -1.0])

    with pytest.raises(FloatingPointError, match=f"active {law}_logprobs row 0.*nonfinite"):
        compute_sequence_importance_weights([trainer], [sampler], [torch.ones(1)])


@pytest.mark.parametrize(("log_ratio", "message"), [(1000.0, "overflow"), (-1000.0, "underflowed")])
def test_unrepresentable_positive_ratio_fails_instead_of_clipping(log_ratio: float, message: str) -> None:
    with pytest.raises(FloatingPointError, match=message):
        compute_sequence_importance_weights(
            [torch.tensor([log_ratio - 1001.0])], [torch.tensor([-1001.0])], [torch.ones(1)]
        )


@pytest.mark.parametrize(
    ("base", "ratio", "message"),
    [(1e100, 1.0, "float32 overflow"), (1.0, 1e-100, "zero in float32"), (1e-300, 1e-300, "zero in float64")],
)
def test_unrepresentable_applied_coefficient_fails(base: float, ratio: float, message: str) -> None:
    with pytest.raises(FloatingPointError, match=message):
        apply_sequence_importance_weights(
            torch.tensor([base], dtype=torch.float64), torch.tensor([ratio], dtype=torch.float64)
        )


@pytest.mark.parametrize("invalid_ratio", [0.0, -1.0, math.nan, math.inf])
def test_zero_base_does_not_hide_an_invalid_ratio(invalid_ratio: float) -> None:
    with pytest.raises(FloatingPointError):
        apply_sequence_importance_weights(torch.zeros(1), torch.tensor([invalid_ratio], dtype=torch.float64))


@pytest.mark.parametrize("mask", [torch.tensor([0.5]), torch.tensor([math.nan]), torch.tensor([2])])
def test_nonbinary_mask_fails(mask: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="must be binary"):
        compute_sequence_importance_weights([torch.tensor([-1.0])], [torch.tensor([-2.0])], [mask])


@pytest.mark.parametrize(
    ("trainer", "sampler", "mask", "message"),
    [
        ([], [torch.zeros(1)], [], "equal row counts"),
        ([torch.zeros(2)], [torch.zeros(1)], [torch.ones(2)], "equal one-dimensional"),
        ([torch.zeros(2)], [torch.zeros(2)], [torch.ones(1)], "equal one-dimensional"),
        ([torch.zeros(1, 2)], [torch.zeros(2)], [torch.ones(2)], "one-dimensional floating-point"),
    ],
)
def test_likelihood_and_mask_alignment_is_required(
    trainer: list[torch.Tensor], sampler: list[torch.Tensor], mask: list[torch.Tensor], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        compute_sequence_importance_weights(trainer, sampler, mask)


def test_base_and_ratio_row_counts_must_match() -> None:
    with pytest.raises(ValueError, match="base_weights and ratios must have equal shapes"):
        apply_sequence_importance_weights(torch.ones(2), torch.ones(1, dtype=torch.float64))


def test_empty_rank_has_empty_aligned_weights() -> None:
    weights = compute_sequence_importance_weights([], [], [])
    applied = apply_sequence_importance_weights(torch.empty(0), weights.ratios)

    assert weights.log_ratios.shape == weights.ratios.shape == applied.shape == (0,)
    assert weights.ratios.dtype == torch.float64 and applied.dtype == torch.float32
