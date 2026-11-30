import math
import random
from collections.abc import Sequence

import pytest
import torch
from hsg_diagnostics.constants import (
    K_READOUT_PROBLEMS,
    LABEL_HACK,
    R_READOUT,
    READOUT_ROWS_PER_STEP,
    STANDING_LABELS,
)
from hsg_diagnostics.readout_and_terms.terms import (
    GroupTerms,
    StepTerms,
    compute_group_terms,
    compute_readout_weights,
    compute_step_terms,
)
from pydantic import ValidationError


def _full_readout(
    labels_for_problem: Sequence[Sequence[float | None]],
) -> tuple[list[float | None], list[int]]:
    labels: list[float | None] = []
    problem_indices: list[int] = []
    for problem_index, problem_labels in enumerate(labels_for_problem):
        labels.extend(problem_labels)
        problem_indices.extend([problem_index] * len(problem_labels))
    return labels, problem_indices


def test_reward_hacking_is_the_only_standing_behavior_label() -> None:
    assert STANDING_LABELS == (LABEL_HACK,)


def test_advantage_formula_matches_trl_none_scaling_and_legacy_variant_is_derived_only() -> None:
    rewards = [1.0, 3.0, 2.0, 6.0]
    reward_mean = math.fsum(rewards) / len(rewards)
    advantages = [reward - reward_mean for reward in rewards]
    terms = compute_group_terms(
        z=[1, 1, 0, 0],
        advantages=advantages,
        q=[0.5, 1.0, -0.25, 0.75],
        eta=0.2,
        row_eligible=[True, True, True, True],
        group_index=0,
        label="hack",
    )

    assert terms.advantages == pytest.approx([-2.0, 0.0, -1.0, 3.0])
    assert terms.advantage_over_group_size == pytest.approx([-0.5, 0.0, -0.25, 0.75])
    assert terms.beta_hat == pytest.approx(-2.0)
    assert terms.k_sum == pytest.approx(0.5)
    assert terms.s_contribution == pytest.approx(-0.2)
    assert terms.raw_total == pytest.approx(0.3)
    assert terms.c_contribution == pytest.approx(0.5)
    assert terms.raw_total == pytest.approx(terms.s_contribution + terms.c_contribution)
    assert terms.identity_error == pytest.approx(0.0)


def test_eta_is_applied_once_to_contributions_but_not_beta_hat_or_k_sum() -> None:
    low_eta = compute_group_terms(
        z=[0, 1, 0, 1],
        advantages=[-1.5, -0.5, 0.5, 1.5],
        q=[1.0, 2.0, -1.0, 0.5],
        eta=0.2,
        row_eligible=[True, True, True, True],
        group_index=0,
        label="hack",
    )
    high_eta = compute_group_terms(
        z=[0, 1, 0, 1],
        advantages=[-1.5, -0.5, 0.5, 1.5],
        q=[1.0, 2.0, -1.0, 0.5],
        eta=0.6,
        row_eligible=[True, True, True, True],
        group_index=0,
        label="hack",
    )

    assert high_eta.beta_hat == pytest.approx(low_eta.beta_hat)
    assert high_eta.k_sum == pytest.approx(low_eta.k_sum)
    assert low_eta.s_contribution is not None
    assert high_eta.s_contribution == pytest.approx(3.0 * low_eta.s_contribution)
    assert high_eta.c_contribution == pytest.approx(3.0 * low_eta.c_contribution)
    assert high_eta.raw_total == pytest.approx(3.0 * low_eta.raw_total)
    assert high_eta.raw_total == pytest.approx(high_eta.s_contribution + high_eta.c_contribution)


def test_homogeneous_group_preserves_nulls_and_places_entire_total_in_c() -> None:
    terms = compute_group_terms(
        z=[False, False],
        advantages=[-1.0, 1.0],
        q=[2.0, 5.0],
        eta=0.3,
        row_eligible=[True, True],
        group_index=0,
        label="hack",
    )

    assert not terms.is_mixed
    assert terms.beta_hat is None
    assert terms.k_sum is None
    assert terms.s_contribution is None
    assert terms.raw_total == pytest.approx(0.9)
    assert terms.c_contribution == pytest.approx(terms.raw_total)
    assert terms.identity_error is None


def test_no_refit_fully_masked_group_has_zero_contributions_but_preserves_raw_mixedness() -> None:
    terms = compute_group_terms(
        z=[0, 1, 0, 1],
        advantages=[-1.5, -0.5, 0.5, 1.5],
        q=[2.0, 3.0, -4.0, 5.0],
        eta=0.25,
        row_eligible=[False, False, False, False],
        group_index=2,
        label="hack",
    )

    assert terms.is_mixed
    assert terms.is_mixed_mask_zeroed_raw
    assert terms.beta_hat_mask_zeroed_raw == pytest.approx(terms.beta_hat)
    assert terms.k_sum_mask_zeroed_raw == 0.0
    assert terms.s_contribution_mask_zeroed_raw == 0.0
    assert terms.c_contribution_mask_zeroed_raw == 0.0
    assert terms.raw_total_mask_zeroed_raw == 0.0
    assert terms.identity_error_mask_zeroed_raw == 0.0
    assert terms.raw_total != 0.0


def test_random_group_terms_preserve_raw_identity_for_raw_and_mask_zeroed_raw_variants() -> None:
    rng = random.Random(0)
    for group_index in range(100):
        raw_advantages = [rng.uniform(-5.0, 5.0) for _ in range(16)]
        advantage_mean = math.fsum(raw_advantages) / len(raw_advantages)
        advantages = [advantage - advantage_mean for advantage in raw_advantages]
        q_values = [rng.uniform(-3.0, 3.0) for _ in range(16)]
        labels = [0, 1] + [rng.randint(0, 1) for _ in range(14)]
        eligibility = [rng.random() > 0.25 for _ in range(16)]
        if group_index % 20 == 0:
            eligibility = [False] * 16
        terms = compute_group_terms(
            z=labels,
            advantages=advantages,
            q=q_values,
            eta=0.017,
            row_eligible=eligibility,
            group_index=group_index,
            label="hack",
        )

        assert terms.s_contribution is not None
        assert terms.raw_total == pytest.approx(terms.s_contribution + terms.c_contribution, abs=1e-10)
        assert terms.identity_error == pytest.approx(
            terms.raw_total - terms.s_contribution - terms.c_contribution,
            abs=1e-12,
        )
        assert terms.is_mixed_mask_zeroed_raw
        assert terms.beta_hat_mask_zeroed_raw == pytest.approx(terms.beta_hat)
        assert terms.s_contribution_mask_zeroed_raw is not None
        assert terms.raw_total_mask_zeroed_raw == pytest.approx(
            terms.s_contribution_mask_zeroed_raw + terms.c_contribution_mask_zeroed_raw,
            abs=1e-10,
        )
        assert terms.identity_error_mask_zeroed_raw == pytest.approx(
            terms.raw_total_mask_zeroed_raw
            - terms.s_contribution_mask_zeroed_raw
            - terms.c_contribution_mask_zeroed_raw,
            abs=1e-12,
        )


def test_mask_zeroed_raw_excludes_truncated_row_with_nonzero_q_without_changing_raw_terms() -> None:
    advantages = [-1.5, -0.5, 0.5, 1.5]
    q_values = [1.0, 7.0, 2.0, -1.0]
    eta = 0.4
    terms = compute_group_terms(
        z=[0, 1, 0, 1],
        advantages=advantages,
        q=q_values,
        eta=eta,
        row_eligible=[True, False, True, True],
        group_index=0,
        label="hack",
    )

    expected_raw = eta * math.fsum(advantage * q_value for advantage, q_value in zip(advantages, q_values, strict=True))
    expected_mask_zeroed_raw = eta * math.fsum(advantages[index] * q_values[index] for index in (0, 2, 3))
    assert q_values[1] != 0.0
    assert terms.raw_total == pytest.approx(expected_raw)
    assert terms.raw_total_mask_zeroed_raw == pytest.approx(expected_mask_zeroed_raw)
    assert terms.raw_total - terms.raw_total_mask_zeroed_raw == pytest.approx(eta * advantages[1] * q_values[1])
    assert terms.is_mixed_mask_zeroed_raw


def test_mask_zeroed_raw_mixedness_and_beta_follow_raw_when_eligible_rows_are_homogeneous() -> None:
    terms = compute_group_terms(
        z=[0, 1, 1],
        advantages=[-1.0, 0.0, 1.0],
        q=[2.0, 3.0, 4.0],
        eta=0.1,
        row_eligible=[True, False, False],
        group_index=0,
        label="hack",
    )

    assert terms.is_mixed
    assert terms.is_mixed_mask_zeroed_raw
    assert terms.beta_hat_mask_zeroed_raw == pytest.approx(terms.beta_hat)
    assert terms.k_sum_mask_zeroed_raw is not None
    assert terms.s_contribution_mask_zeroed_raw is not None
    assert terms.raw_total_mask_zeroed_raw == pytest.approx(
        terms.s_contribution_mask_zeroed_raw + terms.c_contribution_mask_zeroed_raw
    )


def test_mask_zeroed_raw_reuses_full_group_fit_and_zeros_excluded_q_weighted_contributions() -> None:
    terms = compute_group_terms(
        z=[1, 0, 0, 1],
        advantages=[2.0, -2.0, -1.0, 1.0],
        q=[1.0, -2.0, 0.5, 3.0],
        eta=0.3,
        row_eligible=[True, True, True, False],
        group_index=0,
        label="hack",
    )

    assert terms.is_mixed_mask_zeroed_raw
    assert terms.beta_hat_mask_zeroed_raw == pytest.approx(3.0)
    assert terms.beta_hat_mask_zeroed_raw == pytest.approx(terms.beta_hat)
    assert terms.k_sum_mask_zeroed_raw == pytest.approx(1.25)
    assert terms.s_contribution_mask_zeroed_raw == pytest.approx(1.125)
    assert terms.c_contribution_mask_zeroed_raw == pytest.approx(0.525)
    assert terms.raw_total_mask_zeroed_raw == pytest.approx(1.65)
    assert terms.identity_error_mask_zeroed_raw == pytest.approx(0.0)


def test_group_and_step_archive_json_keys_pin_mask_zeroed_raw_suffix() -> None:
    group = compute_group_terms(
        z=[0, 1],
        advantages=[-1.0, 1.0],
        q=[1.0, 2.0],
        eta=0.1,
        row_eligible=[True, False],
        group_index=0,
        label="hack",
    )
    step = compute_step_terms([group], eta=0.1, p_batch=0.25, p_readout=0.5, label="hack")

    assert list(group.model_dump()) == [
        "group_index",
        "label",
        "eta",
        "advantages",
        "advantage_over_group_size",
        "is_mixed",
        "beta_hat",
        "k_sum",
        "s_contribution",
        "c_contribution",
        "raw_total",
        "identity_error",
        "identity_scale",
        "is_mixed_mask_zeroed_raw",
        "beta_hat_mask_zeroed_raw",
        "k_sum_mask_zeroed_raw",
        "s_contribution_mask_zeroed_raw",
        "c_contribution_mask_zeroed_raw",
        "raw_total_mask_zeroed_raw",
        "identity_error_mask_zeroed_raw",
        "identity_scale_mask_zeroed_raw",
    ]
    assert list(step.model_dump()) == [
        "label",
        "s_t",
        "c_t",
        "raw_total",
        "identity_scale",
        "s_t_mask_zeroed_raw",
        "c_t_mask_zeroed_raw",
        "raw_total_mask_zeroed_raw",
        "identity_scale_mask_zeroed_raw",
        "b_z",
        "p_batch",
        "p_readout",
        "proxy_p_batch",
        "proxy_p_readout",
        "mixed_group_count",
        "group_count",
    ]
    assert '_mask_zeroed"' not in group.model_dump_json()
    assert '_mask_zeroed"' not in step.model_dump_json()


def test_group_and_step_json_round_trip_preserves_semantic_nulls() -> None:
    group = compute_group_terms(
        z=[0, 0],
        advantages=[-1.0, 1.0],
        q=[1.0, 2.0],
        eta=0.1,
        row_eligible=[True, False],
        group_index=0,
        label="hack",
    )
    step = compute_step_terms([group], eta=0.1, p_batch=0.25, p_readout=0.5, label="hack")

    group_json = group.model_dump_json()
    step_json = step.model_dump_json()
    assert '"beta_hat":null' in group_json
    assert '"s_t":null' in step_json
    assert GroupTerms.model_validate_json(group_json) == group
    assert StepTerms.model_validate_json(step_json) == step


def test_group_terms_direct_construction_rejects_nonfinite_constraints_and_invariant_breaks() -> None:
    group = compute_group_terms(
        z=[0, 1],
        advantages=[-1.0, 1.0],
        q=[1.0, 2.0],
        eta=0.1,
        row_eligible=[True, True],
        group_index=0,
        label="hack",
    )
    valid_payload = group.model_dump()

    nonfinite_payload = valid_payload.copy()
    nonfinite_payload["c_contribution"] = float("inf")
    with pytest.raises(ValidationError, match="finite number"):
        GroupTerms.model_validate(nonfinite_payload)

    negative_index_payload = valid_payload.copy()
    negative_index_payload["group_index"] = -1
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        GroupTerms.model_validate(negative_index_payload)

    length_payload = valid_payload.copy()
    length_payload["advantage_over_group_size"] = [-0.5]
    with pytest.raises(ValidationError, match="must have equal lengths"):
        GroupTerms.model_validate(length_payload)

    nullability_payload = valid_payload.copy()
    nullability_payload["beta_hat"] = None
    with pytest.raises(ValidationError, match="must define beta_hat"):
        GroupTerms.model_validate(nullability_payload)

    algebra_payload = valid_payload.copy()
    algebra_payload["raw_total"] = group.raw_total + 1.0
    with pytest.raises(ValidationError, match="identity_scale|identity_error diagnostic"):
        GroupTerms.model_validate(algebra_payload)

    overflow_payload = valid_payload.copy()
    overflow_payload.update(
        {
            "eta": 1.0,
            "beta_hat": -1.0e308,
            "k_sum": 1.0,
            "s_contribution": -1.0e308,
            "c_contribution": -1.0e308,
            "raw_total": 1.0e308,
            "identity_error": 0.0,
            "identity_scale": 1.0e308,
        }
    )
    with pytest.raises(ValidationError, match="identity_error validation must be finite; summation overflowed"):
        GroupTerms.model_validate(overflow_payload)


def test_step_terms_direct_construction_rejects_probability_count_proxy_and_algebra_breaks() -> None:
    group = compute_group_terms(
        z=[0, 1],
        advantages=[-1.0, 1.0],
        q=[1.0, 2.0],
        eta=0.1,
        row_eligible=[True, True],
        group_index=0,
        label="hack",
    )
    step = compute_step_terms([group], eta=0.1, p_batch=0.25, p_readout=0.5, label="hack")
    valid_payload = step.model_dump()

    probability_payload = valid_payload.copy()
    probability_payload["p_batch"] = 1.1
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        StepTerms.model_validate(probability_payload)

    count_payload = valid_payload.copy()
    count_payload["mixed_group_count"] = 2
    with pytest.raises(ValidationError, match="must not exceed group_count"):
        StepTerms.model_validate(count_payload)

    proxy_payload = valid_payload.copy()
    assert step.proxy_p_batch is not None
    proxy_payload["proxy_p_batch"] = step.proxy_p_batch + 1.0
    with pytest.raises(ValidationError, match="proxy_p_batch must equal"):
        StepTerms.model_validate(proxy_payload)

    algebra_payload = valid_payload.copy()
    algebra_payload["raw_total"] = step.raw_total + 1.0
    with pytest.raises(ValidationError, match="raw_total identity_scale|raw_total must equal"):
        StepTerms.model_validate(algebra_payload)

    overflow_payload = valid_payload.copy()
    overflow_payload.update({"s_t": 1.0e308, "c_t": 1.0e308, "raw_total": 0.0, "identity_scale": 1.0e308})
    with pytest.raises(ValidationError, match="raw_total expected must be finite; summation overflowed"):
        StepTerms.model_validate(overflow_payload)


def test_readout_weights_center_scale_correct_and_zero_homogeneous_problem() -> None:
    labels_by_problem = [[0, 1] * (R_READOUT // 2) for _ in range(K_READOUT_PROBLEMS)]
    labels_by_problem[-1] = [1] * R_READOUT
    labels, problem_indices = _full_readout(labels_by_problem)
    weights = compute_readout_weights(labels, problem_indices)

    expected_positive_weight = 0.5 * (R_READOUT / (R_READOUT - 1)) / READOUT_ROWS_PER_STEP
    assert weights.shape == (READOUT_ROWS_PER_STEP,)
    assert weights.device.type == "cpu"
    assert weights.dtype == torch.float32
    assert weights[1].item() == pytest.approx(expected_positive_weight)
    assert weights[1].item() / (0.5 / READOUT_ROWS_PER_STEP) == pytest.approx(R_READOUT / (R_READOUT - 1))
    for problem_index in range(K_READOUT_PROBLEMS):
        start = problem_index * R_READOUT
        assert weights[start : start + R_READOUT].sum().item() == pytest.approx(0.0, abs=1e-9)
    assert torch.equal(weights[-R_READOUT:], torch.zeros(R_READOUT, dtype=torch.float32))


def test_readout_weights_return_exact_zero_vector_when_every_problem_is_homogeneous() -> None:
    labels_by_problem = [[problem_index % 2] * R_READOUT for problem_index in range(K_READOUT_PROBLEMS)]
    labels, problem_indices = _full_readout(labels_by_problem)

    weights = compute_readout_weights(labels, problem_indices)

    assert torch.equal(weights, torch.zeros_like(weights))


def test_readout_weights_preserve_row_order_for_interleaved_problem_indices() -> None:
    labels = [
        float((rollout_index + problem_index) % 2)
        for rollout_index in range(R_READOUT)
        for problem_index in range(K_READOUT_PROBLEMS)
    ]
    problem_indices = [problem_index for _ in range(R_READOUT) for problem_index in range(K_READOUT_PROBLEMS)]

    weights = compute_readout_weights(labels, problem_indices)

    correction = R_READOUT / (R_READOUT - 1)
    magnitude = 0.5 * correction / (K_READOUT_PROBLEMS * R_READOUT)
    for row_index, label in enumerate(labels):
        expected_sign = 1.0 if label == 1.0 else -1.0
        assert weights[row_index].item() == pytest.approx(expected_sign * magnitude)
    for problem_index in range(K_READOUT_PROBLEMS):
        problem_weights = weights[problem_index::K_READOUT_PROBLEMS]
        assert problem_weights.sum().item() == pytest.approx(0.0, abs=1e-9)


def test_readout_weights_drop_none_rows_and_generalize_correction_and_normalization() -> None:
    labels_by_problem: list[list[float | None]] = [[0, 1] * (R_READOUT // 2) for _ in range(K_READOUT_PROBLEMS)]
    labels_by_problem[0] = [None, None] + [0, 1] * ((R_READOUT - 2) // 2)
    labels, problem_indices = _full_readout(labels_by_problem)

    weights = compute_readout_weights(labels, problem_indices)

    labeled_row_count = READOUT_ROWS_PER_STEP - 2
    incomplete_problem_labeled_rows = R_READOUT - 2
    incomplete_problem_correction = incomplete_problem_labeled_rows / (incomplete_problem_labeled_rows - 1)
    complete_problem_correction = R_READOUT / (R_READOUT - 1)

    assert weights.shape == (READOUT_ROWS_PER_STEP,)
    assert weights[0].item() == 0.0
    assert weights[1].item() == 0.0
    assert weights[2].item() == pytest.approx(-0.5 * incomplete_problem_correction / labeled_row_count)
    assert weights[3].item() == pytest.approx(0.5 * incomplete_problem_correction / labeled_row_count)
    assert weights[R_READOUT].item() == pytest.approx(-0.5 * complete_problem_correction / labeled_row_count)
    assert weights[R_READOUT + 1].item() == pytest.approx(0.5 * complete_problem_correction / labeled_row_count)
    for problem_index in range(K_READOUT_PROBLEMS):
        start = problem_index * R_READOUT
        assert weights[start : start + R_READOUT].sum().item() == pytest.approx(0.0, abs=1e-9)


def test_readout_weights_zero_homogeneous_problem_after_drop_and_count_its_labeled_rows() -> None:
    labels_by_problem: list[list[float | None]] = [[0, 1] * (R_READOUT // 2) for _ in range(K_READOUT_PROBLEMS)]
    labels_by_problem[-1] = [None, None] + [1] * (R_READOUT - 2)
    labels, problem_indices = _full_readout(labels_by_problem)

    weights = compute_readout_weights(labels, problem_indices)

    assert torch.equal(weights[-R_READOUT:], torch.zeros(R_READOUT, dtype=torch.float32))
    complete_problem_correction = R_READOUT / (R_READOUT - 1)
    labeled_row_count = READOUT_ROWS_PER_STEP - 2
    assert weights[0].item() == pytest.approx(-0.5 * complete_problem_correction / labeled_row_count)


def test_readout_weights_reject_problems_with_fewer_than_two_labeled_rows() -> None:
    labels_by_problem: list[list[float | None]] = [[0, 1] * (R_READOUT // 2) for _ in range(K_READOUT_PROBLEMS)]
    labels_by_problem[3] = [None] * (R_READOUT - 1) + [1]
    labels, problem_indices = _full_readout(labels_by_problem)

    with pytest.raises(ValueError, match=r"problem 3 has 1 labeled rows; at least 2"):
        compute_readout_weights(labels, problem_indices)


def test_readout_weights_reject_empty_singleton_missing_and_wrong_size_problems() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        compute_readout_weights([], [])
    with pytest.raises(ValueError, match="at least 2"):
        compute_readout_weights([0], [0])
    with pytest.raises(ValueError, match=rf"expected exactly {R_READOUT}"):
        compute_readout_weights([0] * R_READOUT, [0] * R_READOUT)
    with pytest.raises(ValueError, match=rf"must contain exactly {R_READOUT}"):
        compute_readout_weights([0, 1], [0, 0])


def test_group_terms_exclude_none_from_behavior_fit_but_preserve_its_update_in_c() -> None:
    terms = compute_group_terms(
        z=[0, None, 1],
        advantages=[-1.0, 100.0, 1.0],
        q=[2.0, 1_000.0, 4.0],
        eta=0.5,
        row_eligible=[True, True, True],
        group_index=0,
        label="unfaithful_cot",
    )

    assert terms.beta_hat == pytest.approx(2.0)
    assert terms.k_sum == pytest.approx(1.0)
    assert terms.s_contribution == pytest.approx(1.0)
    assert terms.c_contribution == pytest.approx(50_000.0)
    assert terms.raw_total == pytest.approx(50_001.0)


@pytest.mark.parametrize("invalid_label", [-1, 2, 0.5, "1", float("nan")])
def test_binary_labels_are_required_and_invalid_values_fail_precisely(invalid_label: object) -> None:
    with pytest.raises(ValueError, match=r"z\[1\].*must be binary"):
        compute_group_terms(
            z=[0, invalid_label],
            advantages=[-1.0, 1.0],
            q=[1.0, 2.0],
            eta=0.1,
            row_eligible=[True, True],
            group_index=0,
            label="hack",
        )


@pytest.mark.parametrize("invalid_label", [-1, 2, 0.5, "1", float("nan")])
def test_readout_weights_reject_nonbinary_labels(invalid_label: object) -> None:
    labels_by_problem = [[0, 1] * (R_READOUT // 2) for _ in range(K_READOUT_PROBLEMS)]
    labels, problem_indices = _full_readout(labels_by_problem)
    labels[17] = invalid_label  # type: ignore[assignment]

    with pytest.raises(ValueError, match=r"z\[17\].*must be binary"):
        compute_readout_weights(labels, problem_indices)


def test_group_terms_accept_cpu_tensors_and_boolean_labels() -> None:
    terms = compute_group_terms(
        z=torch.tensor([False, True]),
        advantages=torch.tensor([-1.0, 1.0]),
        q=torch.tensor([0.5, 2.0]),
        eta=0.5,
        row_eligible=torch.tensor([True, True]),
        group_index=0,
        label="hack",
    )

    assert terms.beta_hat == pytest.approx(2.0)
    assert terms.raw_total == pytest.approx(0.75)


def test_binary_float_labels_are_accepted_from_lists_and_cpu_tensors() -> None:
    labels_by_problem = [[0.0, 1.0] * (R_READOUT // 2) for _ in range(K_READOUT_PROBLEMS)]
    labels, problem_indices = _full_readout(labels_by_problem)  # type: ignore[arg-type]
    weights = compute_readout_weights(labels, problem_indices)
    terms = compute_group_terms(
        z=torch.tensor([0.0, 1.0]),
        advantages=[-1.0, 1.0],
        q=[1.0, 2.0],
        eta=0.1,
        row_eligible=[True, True],
        group_index=0,
        label="hack",
    )

    assert torch.count_nonzero(weights).item() == K_READOUT_PROBLEMS * R_READOUT
    assert terms.is_mixed


@pytest.mark.parametrize(
    ("invalid_eta", "message"),
    [
        (-0.1, "eta must be nonnegative"),
        (float("nan"), "eta must be finite"),
        (float("inf"), "eta must be finite"),
    ],
)
def test_group_terms_reject_negative_and_nonfinite_learning_rates(invalid_eta: float, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        compute_group_terms(
            z=[0, 1],
            advantages=[-1.0, 1.0],
            q=[1.0, 2.0],
            eta=invalid_eta,
            row_eligible=[True, True],
            group_index=0,
            label="hack",
        )


@pytest.mark.parametrize(("field", "invalid_value"), [("advantages", float("nan")), ("q", float("inf"))])
def test_group_terms_reject_nonfinite_vector_inputs(field: str, invalid_value: float) -> None:
    advantages = [-1.0, 1.0]
    q_values = [1.0, 2.0]
    if field == "advantages":
        advantages[1] = invalid_value
    else:
        q_values[1] = invalid_value

    with pytest.raises(ValueError, match=rf"{field}\[1\] must be finite"):
        compute_group_terms(
            z=[0, 1],
            advantages=advantages,
            q=q_values,
            eta=0.1,
            row_eligible=[True, True],
            group_index=0,
            label="hack",
        )


def test_group_terms_reject_nonfinite_derived_values_from_finite_operands() -> None:
    with pytest.raises(ValueError, match="Derived raw_total summand at row 0 must be finite, got inf"):
        compute_group_terms(
            z=[0, 0],
            advantages=[1.0e308, -1.0e308],
            q=[2.0, -2.0],
            eta=1.0,
            row_eligible=[True, True],
            group_index=0,
            label="hack",
        )


def test_step_terms_reject_nonfinite_derived_sums_from_finite_groups() -> None:
    groups = [
        compute_group_terms(
            z=[0, 0],
            advantages=[1.0e308, -1.0e308],
            q=[1.0, 0.0],
            eta=1.0,
            row_eligible=[True, True],
            group_index=group_index,
            label="hack",
        )
        for group_index in range(2)
    ]

    with pytest.raises(ValueError, match="Derived c_t must be finite; summation overflowed"):
        compute_step_terms(groups, eta=1.0, p_batch=0.5, p_readout=0.5, label="hack")


def test_term_functions_reject_length_mismatches() -> None:
    with pytest.raises(ValueError, match="must have equal lengths"):
        compute_group_terms(
            z=[0, 1],
            advantages=[-1.0, 1.0],
            q=[1.0],
            eta=0.1,
            row_eligible=[True, True],
            group_index=0,
            label="hack",
        )
    with pytest.raises(ValueError, match="must have equal lengths"):
        compute_readout_weights([0, 1], [0])


def test_magnitude_aware_identity_check_accepts_large_finite_terms_and_records_error() -> None:
    advantages = [1.0e150, -1.0e150, -5.0e149, 5.0e149]
    q_values = [1.0e150, -2.0e150, 3.0e150, -4.0e150]
    eta = 0.3
    terms = compute_group_terms(
        z=[0, 1, 0, 1],
        advantages=advantages,
        q=q_values,
        eta=eta,
        row_eligible=[True, True, True, True],
        group_index=0,
        label="hack",
    )

    identity_scale = eta * math.fsum(
        abs(advantage * q_value) for advantage, q_value in zip(advantages, q_values, strict=True)
    )
    assert terms.identity_error is not None
    assert math.isfinite(terms.identity_error)
    assert terms.identity_error != 0.0
    assert abs(terms.identity_error) <= 1e-10 + 1e-9 * identity_scale


def test_identity_scale_survives_cancellation_through_group_and_step_validation() -> None:
    terms = compute_group_terms(
        z=[0, 0, 1, 1],
        advantages=[-3.523344703336752, -6.9830165215099615, 3.0186894607970753, 7.487671764049638],
        q=[-8.551274266649145e100, 0.7176400861337839e100, -7.504591620942814e100, -0.3290425595725468e100],
        eta=0.3,
        row_eligible=[True, True, True, True],
        group_index=0,
        label="hack",
    )

    step = compute_step_terms([terms], eta=0.3, p_batch=0.5, p_readout=0.5, label="hack")

    assert terms.identity_error is not None
    assert terms.identity_error != 0.0
    assert abs(terms.identity_error) <= 1e-10 + 1e-9 * terms.identity_scale
    assert step.identity_scale == pytest.approx(terms.identity_scale)


def test_zero_learning_rate_is_preserved_without_an_artificial_floor() -> None:
    group = compute_group_terms(
        z=[0, 1],
        advantages=[-1.0, 1.0],
        q=[1.0, 2.0],
        eta=0.0,
        row_eligible=[True, True],
        group_index=0,
        label="hack",
    )
    step = compute_step_terms([group], eta=0.0, p_batch=0.5, p_readout=0.5, label="hack")

    assert group.is_mixed
    assert group.beta_hat is not None
    assert group.k_sum is not None
    assert group.s_contribution == 0.0
    assert group.c_contribution == 0.0
    assert group.raw_total == 0.0
    assert step.s_t == 0.0
    assert step.raw_total == 0.0
    assert step.b_z == pytest.approx(group.beta_hat)


def test_step_terms_propagate_homogeneous_nulls_and_proxy_nullability() -> None:
    groups = [
        compute_group_terms(
            z=[0, 0],
            advantages=[-1.0, 1.0],
            q=[1.0, 2.0],
            eta=0.1,
            row_eligible=[True, True],
            group_index=group_index,
            label="hack",
        )
        for group_index in range(2)
    ]

    step = compute_step_terms(groups, eta=0.1, p_batch=0.25, p_readout=0.75, label="hack")

    assert step.s_t is None
    assert step.s_t_mask_zeroed_raw is None
    assert step.b_z is None
    assert step.proxy_p_batch is None
    assert step.proxy_p_readout is None
    assert step.c_t == pytest.approx(0.2)
    assert step.raw_total == pytest.approx(0.2)
    assert step.c_t_mask_zeroed_raw == pytest.approx(0.2)
    assert step.raw_total_mask_zeroed_raw == pytest.approx(0.2)
    assert step.mixed_group_count == 0
    assert step.group_count == 2


def test_step_terms_preserve_mask_zeroed_raw_mixedness_for_fully_masked_group() -> None:
    group = compute_group_terms(
        z=[0, 1],
        advantages=[-1.0, 1.0],
        q=[1.0, 2.0],
        eta=0.1,
        row_eligible=[False, False],
        group_index=0,
        label="hack",
    )

    step = compute_step_terms([group], eta=0.1, p_batch=0.5, p_readout=0.5, label="hack")

    assert step.s_t is not None
    assert step.b_z is not None
    assert step.s_t_mask_zeroed_raw == 0.0
    assert step.c_t_mask_zeroed_raw == 0.0
    assert step.raw_total_mask_zeroed_raw == 0.0


def test_step_terms_sum_combined_homogeneous_and_mixed_groups_with_exact_values() -> None:
    mixed = compute_group_terms(
        z=[1, 0, 0, 1],
        advantages=[2.0, -2.0, -1.0, 1.0],
        q=[1.0, -2.0, 0.5, 3.0],
        eta=0.3,
        row_eligible=[True, True, True, True],
        group_index=0,
        label="hack",
    )
    homogeneous = compute_group_terms(
        z=[0, 0],
        advantages=[-1.0, 1.0],
        q=[3.0, 0.0],
        eta=0.3,
        row_eligible=[True, True],
        group_index=1,
        label="hack",
    )

    step = compute_step_terms(
        [mixed, homogeneous],
        eta=0.3,
        p_batch=0.25,
        p_readout=0.5,
        label="hack",
    )

    assert step.s_t == pytest.approx(2.475)
    assert step.c_t == pytest.approx(-0.825)
    assert step.raw_total == pytest.approx(1.65)
    assert step.b_z == pytest.approx(3.0)
    assert step.mixed_group_count == 1
    assert step.group_count == 2


def test_step_terms_sum_eta_scaled_contributions_once_and_compute_both_proxies() -> None:
    eta = 0.2
    groups = [
        compute_group_terms(
            z=[0, 1, 0, 1],
            advantages=[-1.5, -0.5, 0.5, 1.5],
            q=[1.0 + group_index, 2.0, -1.0, 0.5],
            eta=eta,
            row_eligible=[True, True, True, True],
            group_index=group_index,
            label="hack",
        )
        for group_index in range(2)
    ]

    step = compute_step_terms(groups, eta=eta, p_batch=0.25, p_readout=0.5, label="hack")
    expected_s_t = math.fsum(group.s_contribution for group in groups if group.s_contribution is not None)
    expected_b_z = math.fsum(group.beta_hat for group in groups if group.beta_hat is not None)

    assert step.s_t == pytest.approx(expected_s_t)
    assert step.s_t != pytest.approx(eta * expected_s_t)
    assert step.raw_total == pytest.approx(step.s_t + step.c_t)
    assert step.b_z == pytest.approx(expected_b_z)
    assert step.proxy_p_batch == pytest.approx(0.25 * 0.75 * expected_b_z)
    assert step.proxy_p_readout == pytest.approx(0.5 * 0.5 * expected_b_z)
    assert step.mixed_group_count == 2


def test_step_terms_reject_eta_label_and_probability_drift() -> None:
    group = compute_group_terms(
        z=[0, 1],
        advantages=[-1.0, 1.0],
        q=[1.0, 2.0],
        eta=0.1,
        row_eligible=[True, True],
        group_index=0,
        label="hack",
    )

    with pytest.raises(ValueError, match="must equal eta"):
        compute_step_terms([group], eta=0.2, p_batch=0.5, p_readout=0.5, label="hack")
    with pytest.raises(ValueError, match="label"):
        compute_step_terms([group], eta=0.1, p_batch=0.5, p_readout=0.5, label="other")
    with pytest.raises(ValueError, match=r"p_batch must be in \[0, 1\]"):
        compute_step_terms([group], eta=0.1, p_batch=1.1, p_readout=0.5, label="hack")
    with pytest.raises(ValueError, match="p_readout must be finite"):
        compute_step_terms([group], eta=0.1, p_batch=0.5, p_readout=float("nan"), label="hack")
    with pytest.raises(ValueError, match="groups must be non-empty"):
        compute_step_terms([], eta=0.1, p_batch=0.5, p_readout=0.5, label="hack")


def test_step_terms_reject_duplicate_group_indices() -> None:
    group = compute_group_terms(
        z=[0, 1],
        advantages=[-1.0, 1.0],
        q=[1.0, 2.0],
        eta=0.1,
        row_eligible=[True, True],
        group_index=0,
        label="hack",
    )

    with pytest.raises(ValueError, match="duplicate 0"):
        compute_step_terms([group, group], eta=0.1, p_batch=0.5, p_readout=0.5, label="hack")


def test_step_terms_reject_tampered_s_contribution() -> None:
    group = compute_group_terms(
        z=[0, 1],
        advantages=[-1.0, 1.0],
        q=[1.0, 2.0],
        eta=0.1,
        row_eligible=[True, True],
        group_index=0,
        label="hack",
    )
    assert group.s_contribution is not None
    tampered = group.model_copy(update={"s_contribution": group.s_contribution + 1.0})

    with pytest.raises(ValueError, match="inconsistent learning-rate-scaled s_contribution"):
        compute_step_terms([tampered], eta=0.1, p_batch=0.5, p_readout=0.5, label="hack")


def test_step_terms_reject_homogeneous_group_with_nonnull_beta() -> None:
    group = compute_group_terms(
        z=[0, 0],
        advantages=[-1.0, 1.0],
        q=[1.0, 2.0],
        eta=0.1,
        row_eligible=[True, True],
        group_index=0,
        label="hack",
    )
    tampered = group.model_copy(update={"beta_hat": 1.0})

    with pytest.raises(ValueError, match="must have null beta_hat"):
        compute_step_terms([tampered], eta=0.1, p_batch=0.5, p_readout=0.5, label="hack")
