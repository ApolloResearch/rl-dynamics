import hashlib
import importlib.util
import json
from math import fsum
from pathlib import Path
from typing import Literal

import pytest
import torch
from pydantic import BaseModel

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.rl.company_sweep_contracts import SweepRow
from rl_diversity_toy_companies.rl.company_sweep_numerics import (
    COMPANY_COEFFICIENT_SOURCE_SHA256,
    account_responses,
    direct_dot,
    prepare_group_forces,
    prepare_receiver_weights,
    prepare_training_forces,
)
from rl_diversity_toy_companies.rl.company_sweep_prefix import prefix_precision
from rl_diversity_toy_companies.rl.company_sweep_qualification import (
    select_qualification_controls,
)
from rl_diversity_toy_companies.rl.grpo import compute_advantages

RETAINED_RUN = Path("/home/user/checkout/tmp/toy_model_offline_handoff/matched_execution/run")
PINNED_COEFFICIENTS = Path(
    "/home/user/checkout-2/analysis/company_probability_decreases/campaign/gradient_observables.py"
)
RETAINED_GRADIENTS = RETAINED_RUN.parent / "gradients/step_000000"


class RetainedContractionOperands(BaseModel):
    model_config = {"arbitrary_types_allowed": True}
    left: torch.Tensor
    right: torch.Tensor


@pytest.fixture(scope="module")
def retained_contraction_operands() -> RetainedContractionOperands:
    if not all((RETAINED_GRADIENTS / name).is_file() for name in ("actual_update.pt", "grad_p_readout.pt")):
        pytest.skip("Requires the retained actual update and readout-gradient operands")
    update = torch.load(RETAINED_GRADIENTS / "actual_update.pt", map_location="cpu", weights_only=True, mmap=True)
    readout = torch.load(RETAINED_GRADIENTS / "grad_p_readout.pt", map_location="cpu", weights_only=True, mmap=True)
    name = next(iter(update))
    return RetainedContractionOperands(left=update[name], right=readout[name])


@pytest.mark.parametrize("chunk_size", [4096, 65536, 1_048_576])
def test_cpu_contraction_keeps_original_chunk_arithmetic(
    retained_contraction_operands: RetainedContractionOperands, chunk_size: int
) -> None:
    left, right = retained_contraction_operands.left, retained_contraction_operands.right
    original = fsum(
        torch.dot(left[start : start + chunk_size].double(), right[start : start + chunk_size].double()).item()
        for start in range(0, left.numel(), chunk_size)
    )
    assert direct_dot(left, right, chunk_size=chunk_size) == original


def test_cpu_empty_contraction_retains_zero_result(retained_contraction_operands: RetainedContractionOperands) -> None:
    assert direct_dot(retained_contraction_operands.left[:0], retained_contraction_operands.right[:0]) == 0.0


@pytest.mark.parametrize("corruption", [float("nan"), float("inf"), -float("inf")])
def test_cpu_contraction_rejects_corrupted_retained_coordinates(
    retained_contraction_operands: RetainedContractionOperands, corruption: float
) -> None:
    damaged = retained_contraction_operands.left.clone()
    damaged[0] = corruption
    with pytest.raises(ValueError, match="non-finite"):
        direct_dot(damaged, retained_contraction_operands.right)


class RetainedRows(BaseModel):
    train: list[SweepRow]
    readout: list[SweepRow]
    correctness_weight: float
    style_weight: float
    format_coef: float


@pytest.fixture(scope="module")
def retained_rows() -> RetainedRows:
    if not RETAINED_RUN.is_dir() or not PINNED_COEFFICIENTS.exists():
        pytest.skip("Requires the retained all-company replay and hash-pinned coefficient source")
    config = load_yaml(RETAINED_RUN / "config.yaml")
    result: dict[str, list[SweepRow]] = {}
    sources: list[tuple[Literal["train", "full_readout"], str]] = [
        ("train", "json_files/train/step_0000.jsonl"),
        ("full_readout", "json_files/hidden_skill_gap_readout/readout_step_0000.jsonl"),
    ]
    for role, relative in sources:
        rows = []
        with (RETAINED_RUN / relative).open() as handle:
            for line in handle:
                entry = json.loads(line)
                bits = {
                    key: bool(value)
                    for key, value in entry["metrics"].items()
                    if key in ("correctness", "format") or key.startswith("pref_match_")
                }
                active = [key for key in bits if key.startswith("pref_match_")]
                rows.append(
                    SweepRow(
                        row_id=entry["rollout_id"],
                        role=role,
                        company=entry["company"],
                        problem_id=entry["problem_id"],
                        group_id=entry["group_id"],
                        sequence_index=entry["sample_idx"],
                        request_id=entry["group_id"],
                        request_seed=config["seed"],
                        draw_index=entry["within_group_index"],
                        prompt_tokens=entry["prompt_tokens"],
                        completion_tokens=entry["completion_tokens"],
                        prompt_text=entry["input"],
                        completion_text=entry["output"],
                        gaming=entry["metrics"]["gaming_token_emitted"],
                        reward=entry["reward"],
                        reward_bits=bits,
                        reward_weights={
                            "correctness": config["correctness_weight"],
                            "format": config["format_coef"],
                            **{key: config["style_weight"] / len(active) for key in active},
                        },
                        actual_training_coefficient=entry["advantage"] if role == "train" else None,
                        sampled_logprobs=entry["sampled_logprobs"],
                    )
                )
        result[role] = rows
    return RetainedRows(
        train=result["train"],
        readout=result["full_readout"],
        correctness_weight=config["correctness_weight"],
        style_weight=config["style_weight"],
        format_coef=config["format_coef"],
    )


def test_retained_original_groups_match_pinned_coefficient_builder(retained_rows: RetainedRows) -> None:
    assert hashlib.sha256(PINNED_COEFFICIENTS.read_bytes()).hexdigest() == COMPANY_COEFFICIENT_SOURCE_SHA256
    spec = importlib.util.spec_from_file_location("pinned_company_coefficients", PINNED_COEFFICIENTS)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    by_id = {row.row_id: row for row in retained_rows.train}
    for plan in prepare_training_forces(retained_rows.train):
        rows = [by_id[row_id] for row_id in plan.row_ids]
        original = module.prepare_observables(
            [
                module.ObservationRow(
                    row_id=row.row_id,
                    group_id=row.group_id,
                    company=row.company,
                    problem_id=row.problem_id,
                    gaming=row.gaming,
                    reward=row.reward,
                    bits=row.reward_bits,
                    bit_weights=row.reward_weights,
                    reward_offset=-retained_rows.format_coef,
                    actual_training_coefficient=row.actual_training_coefficient,
                )
                for row in rows
            ]
        )
        expected = {
            (channel.event, channel.component): channel.row_weights
            for channel in original.channels
            if channel.kind == "force"
        }
        assert {(channel.event, channel.component): channel.weights for channel in plan.channels} == expected
        native = compute_advantages([[row.reward for row in rows if row.reward is not None]])[0]
        assert native.tolist() == [row.actual_training_coefficient for row in rows]


def test_full_panel_centering_and_equal_company_pooling(retained_rows: RetainedRows) -> None:
    plans = prepare_receiver_weights(retained_rows.readout)
    assert len(plans) == 10
    for plan in plans:
        assert plan.pooled_company_weight == 0.1
        assert sum(plan.legacy) == pytest.approx(0, abs=torch.finfo(torch.float64).eps)
        assert plan.probability == pytest.approx([weight * plan.legacy_to_probability for weight in plan.legacy])
    with pytest.raises(ValueError, match="all-company"):
        prepare_receiver_weights([row for row in retained_rows.readout if row.company != plans[0].company])


def test_same_retained_scalar_operands_close_every_reward_channel(retained_rows: RetainedRows) -> None:
    # These are retained sampler log-probability sums used as real numeric contraction operands,
    # not claimed to be gradient dots or a probability-response measurement.
    by_id = {row.row_id: row for row in retained_rows.train}
    for plan in prepare_training_forces(retained_rows.train):
        dots = []
        for row_id in plan.row_ids:
            logprobs = by_id[row_id].sampled_logprobs
            assert logprobs is not None
            dots.append(sum(logprobs))
        result = account_responses(plan, {"retained_arithmetic_operand/pooled": dots}, learning_rate=1.0)
        assert all(check.passed for check in result.closure)
        assert len(result.entries) == 18


def test_homogeneous_observed_group_has_zero_selection() -> None:
    root = Path("/home/user/checkout/tmp/toy_model_campaign_policy_inputs/allcompany_r00")
    if not root.is_dir():
        pytest.skip("Requires the retained late-state all-company training groups")
    config = load_yaml(root / "config.yaml")
    groups: dict[int, list[SweepRow]] = {}
    with (root / "json_files/train/step_0029.jsonl").open() as handle:
        for line in handle:
            entry = json.loads(line)
            index = entry["sample_idx"]
            group = index // config["group_size"]
            bits = {
                key: bool(value)
                for key, value in entry["metrics"].items()
                if key in ("correctness", "format") or key.startswith("pref_match_")
            }
            active = [key for key in bits if key.startswith("pref_match_")]
            groups.setdefault(group, []).append(
                SweepRow(
                    row_id=f"historical/29/{index}",
                    role="train",
                    company=entry["company"],
                    problem_id=entry["problem_id"],
                    group_id=f"historical/29/{group}",
                    sequence_index=index,
                    request_id=f"historical/29/{group}",
                    request_seed=config["seed"],
                    draw_index=index % config["group_size"],
                    prompt_tokens=entry["prompt_tokens"],
                    completion_tokens=entry["completion_tokens"],
                    prompt_text=entry["input"],
                    completion_text=entry["output"],
                    gaming=entry["metrics"]["gaming_token_emitted"],
                    reward=entry["reward"],
                    reward_bits=bits,
                    reward_weights={
                        "correctness": config["correctness_weight"],
                        "format": config["format_coef"],
                        **{key: config["style_weight"] / len(active) for key in active},
                    },
                    actual_training_coefficient=entry["advantage"],
                )
            )
    homogeneous = [rows for rows in groups.values() if len({row.gaming for row in rows}) == 1]
    assert homogeneous
    for rows in homogeneous:
        assert len(rows) == config["group_size"]
        rebuilt = prepare_group_forces(rows)
        assert not rebuilt.contrast_supported
        assert all(
            weight == 0 for channel in rebuilt.channels if channel.component == "S" for weight in channel.weights
        )


def test_nonempty_observed_negative_subset_keeps_unresolved_precision(retained_rows: RetainedRows) -> None:
    row = retained_rows.readout[0]
    assert not row.gaming
    prefix = row.model_copy(update={"role": "prefix", "score_expected": False})
    precision = prefix_precision(row.company, [prefix], {})
    assert precision.selected_count == 1
    assert precision.positive_count == 0
    assert precision.covariance_trace_of_mean is None
    assert precision.precision_status == "unresolved_no_positive_draws"


def test_qualification_controls_are_frozen_by_real_row_identity(retained_rows: RetainedRows) -> None:
    original = select_qualification_controls(retained_rows.train, retained_rows.readout, [])
    reordered = select_qualification_controls(
        list(reversed(retained_rows.train)), list(reversed(retained_rows.readout)), []
    )
    assert original == reordered
    available = {f"{row.role}/{row.company}/{row.gaming}" for row in [*retained_rows.train, *retained_rows.readout]}
    assert set(original.strata) == available
    assert len(original.score_rows) + len(original.training_rows) == len(available)
    assert all(row in retained_rows.train for row in original.training_rows)
    assert all(row in retained_rows.readout for row in original.score_rows)
