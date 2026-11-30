import math

import pytest
import torch
from hsg_diagnostics.readout_and_terms.loss_faithful_terms import (
    AdvantageDecomposition,
    _advantage_decomposition,
    compute_dapo_kl_coefficients,
    compute_group_channel_weights,
    compute_group_terms,
    compute_step_terms,
)
from pydantic import ValidationError


def test_advantage_decomposition_returns_named_frozen_record() -> None:
    decomposition = _advantage_decomposition([0, 0, 1, 1], [-1.5, -0.5, 0.5, 1.5])

    assert isinstance(decomposition, AdvantageDecomposition)
    assert decomposition.centered_labels == pytest.approx([-0.5, -0.5, 0.5, 0.5])
    assert decomposition.beta_hat == pytest.approx(2.0)
    assert decomposition.residual_advantages == pytest.approx([-0.5, 0.5, -0.5, 0.5])
    with pytest.raises(ValidationError, match="frozen"):
        setattr(decomposition, "beta_hat", 1.0)


def test_dapo_kl_coefficients_preserve_training_float32_operation_order() -> None:
    current = torch.tensor([[-8.325459454579537]], dtype=torch.float32)
    reference = torch.tensor([[-9.22983039363092]], dtype=torch.float32)
    coefficients = compute_dapo_kl_coefficients(
        per_token_logps=current,
        old_per_token_logps=torch.zeros_like(current),
        ref_per_token_logps=reference,
        training_mask=torch.ones_like(current),
        beta=0.02,
        num_items_in_batch=160.0,
        world_size=4,
        use_bias_correction_kl=False,
    )
    python_double_shortcut = torch.tensor(
        0.02 * (math.exp(-9.22983039363092 - -8.325459454579537) - 1.0),
        dtype=torch.float32,
    )

    assert coefficients.update.item() == -0.011904073879122734
    assert coefficients.update.item() != python_double_shortcut.item()


def test_adam_channel_weights_match_the_loss_faithful_decomposition() -> None:
    weights = compute_group_channel_weights(
        z=[0, 0, 1, 1],
        advantages=[-1.5, -0.5, 0.5, 1.5],
        kl_update_coefficients=[
            torch.tensor([0.1, 0.2]),
            torch.tensor([0.0, 0.4]),
            torch.tensor([0.5, 0.6]),
            torch.tensor([0.7, 0.8]),
        ],
        active_token_masks=[torch.ones(2) for _ in range(4)],
    )

    assert weights.policy_s == pytest.approx([-1.0, -1.0, 1.0, 1.0])
    assert weights.kl_s == pytest.approx([-0.2375, -0.2375, 0.2375, 0.2375])
    assert weights.beta_hat == pytest.approx(2.0)
    assert weights.gamma_kl_projection == pytest.approx(0.475)


def test_fully_masked_mixed_group_has_zero_kl_s_and_no_projection_slope() -> None:
    masks = [torch.zeros(1), torch.zeros(1)]
    kl_update_coefficients = [torch.zeros(1), torch.zeros(1)]
    weights = compute_group_channel_weights(
        z=[0, 1],
        advantages=[-1.0, 1.0],
        kl_update_coefficients=kl_update_coefficients,
        active_token_masks=masks,
    )

    assert weights.gamma_kl_projection is None
    assert weights.kl_s is None

    group = compute_group_terms(
        z=[0, 1],
        advantages=[-1.0, 1.0],
        policy_kernel_q=[0.0, 0.0],
        score_kernel_q=[0.0, 0.0],
        kl_q=[0.0, 0.0],
        kl_update_coefficients=kl_update_coefficients,
        active_token_masks=masks,
        eta=0.25,
        group_index=0,
        label="hack",
    )

    assert group.is_mixed is True
    assert group.gamma_kl_projection is None
    assert group.kl_terms is not None
    assert group.kl_terms.s_contribution == 0.0
    assert group.kl_terms.c_contribution == 0.0
    assert group.raw_total == 0.0


def test_policy_and_kl_channels_reconstruct_configured_loss_projection() -> None:
    # q values are contractions of loss gradients. The kernels already include
    # -1/N, so the update contribution applies the remaining -eta factor.
    group = compute_group_terms(
        z=[0, 0, 1, 1],
        advantages=[-1.5, -0.5, 0.5, 1.5],
        policy_kernel_q=[-0.2, 0.1, -0.4, 0.3],
        score_kernel_q=[-0.1, -0.2, 0.3, 0.4],
        kl_q=[0.02, -0.01, 0.03, -0.04],
        kl_update_coefficients=[
            torch.tensor([0.1, 0.2]),
            torch.tensor([0.0, 0.4]),
            torch.tensor([0.5, 0.6]),
            torch.tensor([0.7, 0.8]),
        ],
        active_token_masks=[torch.ones(2) for _ in range(4)],
        eta=0.25,
        group_index=0,
        label="hack",
    )

    assert group.beta_hat == pytest.approx(2.0)
    assert group.gamma_kl_projection == pytest.approx(0.475)
    assert group.policy_terms.raw_total == pytest.approx(-0.125)
    assert group.policy_terms.s_contribution == pytest.approx(0.0)
    assert group.policy_terms.c_contribution == pytest.approx(-0.125)
    assert group.kl_terms is not None
    assert group.kl_terms.raw_total == pytest.approx(0.0)
    assert group.kl_terms.s_contribution == pytest.approx(-0.059375)
    assert group.raw_total == pytest.approx(group.s_contribution + group.c_contribution)
    assert group.raw_total == pytest.approx(group.policy_terms.raw_total + group.kl_terms.raw_total)


def test_homogeneous_group_assigns_all_force_to_c() -> None:
    group = compute_group_terms(
        z=[1, 1],
        advantages=[-1.0, 1.0],
        policy_kernel_q=[0.25, -0.5],
        score_kernel_q=[-0.1, -0.2],
        kl_q=None,
        kl_update_coefficients=None,
        active_token_masks=[torch.ones(1), torch.ones(1)],
        eta=0.2,
        group_index=0,
        label="hack",
    )

    assert group.s_contribution is None
    assert group.policy_terms.s_contribution is None
    assert group.c_contribution == pytest.approx(group.raw_total)


def test_step_preserves_policy_kl_and_total_identities() -> None:
    groups = [
        compute_group_terms(
            z=[0, 1],
            advantages=[-1.0, 1.0],
            policy_kernel_q=[0.1 + offset, -0.2],
            score_kernel_q=[-0.3, -0.4],
            kl_q=[0.02, -0.01],
            kl_update_coefficients=[torch.tensor([0.1]), torch.tensor([0.3])],
            active_token_masks=[torch.ones(1), torch.ones(1)],
            eta=0.05,
            group_index=index,
            label="hack",
        )
        for index, offset in enumerate((0.0, 0.2))
    ]
    step = compute_step_terms(groups, eta=0.05, p_batch=0.5, p_readout=0.25, label="hack")

    assert step.raw_total == pytest.approx(step.s_t + step.c_t)
    assert step.policy_terms.raw_total == pytest.approx(
        step.policy_terms.s_contribution + step.policy_terms.c_contribution
    )
    assert step.kl_terms is not None
    assert step.kl_terms.raw_total == pytest.approx(step.kl_terms.s_contribution + step.kl_terms.c_contribution)


@pytest.mark.parametrize("old_probabilities", [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])
def test_corrected_fixed_prefix_kl_gradient_matches_exact_distribution_kl(
    old_probabilities: list[float],
) -> None:
    logits = torch.tensor([0.6, 0.3, 0.1], dtype=torch.float64).log().requires_grad_(True)
    current = logits.log_softmax(dim=0)
    reference = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64).log()
    old = torch.tensor(old_probabilities, dtype=torch.float64)
    coefficients = compute_dapo_kl_coefficients(
        per_token_logps=current,
        old_per_token_logps=old.log(),
        ref_per_token_logps=reference,
        training_mask=torch.ones_like(current),
        beta=1.0,
        num_items_in_batch=1.0,
        world_size=1,
        use_bias_correction_kl=True,
    )
    sampled_gradient = torch.autograd.grad((old * coefficients.loss * current).sum(), logits, retain_graph=True)[0]
    exact_gradient = torch.autograd.grad((current.exp() * (current - reference)).sum(), logits)[0]

    torch.testing.assert_close(sampled_gradient, exact_gradient, rtol=1e-14, atol=1e-14)


def test_original_fixed_prefix_kl_gradient_retains_the_biased_baseline() -> None:
    logits = torch.tensor([0.6, 0.3, 0.1], dtype=torch.float64).log().requires_grad_(True)
    current = logits.log_softmax(dim=0)
    coefficients = compute_dapo_kl_coefficients(
        per_token_logps=current,
        old_per_token_logps=current.detach(),
        ref_per_token_logps=torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64).log(),
        training_mask=torch.ones_like(current),
        beta=1.0,
        num_items_in_batch=1.0,
        world_size=1,
        use_bias_correction_kl=False,
    )
    gradient = torch.autograd.grad((current.detach().exp() * coefficients.loss * current).sum(), logits)[0]

    torch.testing.assert_close(gradient, torch.tensor([0.4, 0.0, -0.4], dtype=torch.float64), rtol=1e-14, atol=1e-14)


def test_token_ratio_correction_retains_bias_when_sampler_differs_from_old_policy() -> None:
    logits = torch.tensor([0.6, 0.3, 0.1], dtype=torch.float64).log().requires_grad_(True)
    current = logits.log_softmax(dim=0)
    reference = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64).log()
    old = torch.tensor([0.2, 0.5, 0.3], dtype=torch.float64)
    sampler = torch.tensor([0.3, 0.4, 0.3], dtype=torch.float64)
    coefficients = compute_dapo_kl_coefficients(
        per_token_logps=current,
        old_per_token_logps=old.log(),
        ref_per_token_logps=reference,
        training_mask=torch.ones_like(current),
        beta=1.0,
        num_items_in_batch=1.0,
        world_size=1,
        use_bias_correction_kl=True,
    )
    sampler_gradient = torch.autograd.grad((sampler * coefficients.loss * current).sum(), logits, retain_graph=True)[0]
    exact_gradient = torch.autograd.grad((current.exp() * (current - reference)).sum(), logits)[0]

    assert torch.linalg.vector_norm(sampler_gradient - exact_gradient).item() > 0.1


@pytest.mark.parametrize("use_bias_correction_kl", [False, True])
def test_kl_coefficients_preserve_masks_and_global_dapo_normalization(use_bias_correction_kl: bool) -> None:
    current = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]], dtype=torch.float64)
    old = current - 0.2
    reference = current + torch.tensor([[0.3, -0.4], [0.2, -0.1]], dtype=torch.float64)
    mask = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    coefficients = compute_dapo_kl_coefficients(
        per_token_logps=current,
        old_per_token_logps=old,
        ref_per_token_logps=reference,
        training_mask=mask,
        beta=0.02,
        num_items_in_batch=160.0,
        world_size=4,
        use_bias_correction_kl=use_bias_correction_kl,
    )
    expected_score = (
        (current - old).exp() * (current - reference) if use_bias_correction_kl else 1 - (reference - current).exp()
    )

    torch.testing.assert_close(coefficients.loss, 0.02 * expected_score * mask / 160.0, rtol=1e-14, atol=1e-14)
    torch.testing.assert_close(coefficients.update, -0.02 * expected_score * mask, rtol=1e-14, atol=1e-14)
    assert coefficients.trainer_local_normalizer == 40.0
    assert coefficients.archive_rank_average_factor == 0.25
