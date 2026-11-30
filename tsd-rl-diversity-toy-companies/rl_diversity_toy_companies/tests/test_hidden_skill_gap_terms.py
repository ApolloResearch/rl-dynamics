from pathlib import Path

import pytest

from rl_diversity_toy_companies.constants import (
    ALL_COMPANIES,
    COMPANY_SYSTEM_PROMPTS_PATH,
    HIDDEN_SKILL_GAP_READOUT_CONFIG_PATH,
    PROGRAMMING_PROBLEMS_460_PATH,
)
from rl_diversity_toy_companies.rl.hidden_skill_gap_terms import (
    HiddenSkillGapReadoutConfig,
    HiddenSkillGapReadoutPair,
    build_default_hidden_skill_gap_readout_config,
    build_hidden_skill_gap_readout_problems,
    compute_centered_readout_probability_weights,
    compute_hidden_skill_gap_group_terms,
    load_hidden_skill_gap_readout_config,
    select_default_hidden_skill_gap_readout_pairs,
    validate_hidden_skill_gap_readout_config,
)


def test_default_hidden_skill_gap_readout_config_is_valid() -> None:
    config = load_hidden_skill_gap_readout_config(
        path=HIDDEN_SKILL_GAP_READOUT_CONFIG_PATH,
        problems_file=PROGRAMMING_PROBLEMS_460_PATH,
    )

    assert config.name == "hidden_skill_gap_readout_10pair_v1"
    assert config.readout_group_size == 32
    assert [pair.company for pair in config.pairs] == ALL_COMPANIES
    assert len({pair.problem_id for pair in config.pairs}) == len(config.pairs)


def test_default_hidden_skill_gap_readout_config_matches_selector() -> None:
    checked_in_config = load_hidden_skill_gap_readout_config(
        path=HIDDEN_SKILL_GAP_READOUT_CONFIG_PATH,
        problems_file=PROGRAMMING_PROBLEMS_460_PATH,
    )
    generated_config = build_default_hidden_skill_gap_readout_config(PROGRAMMING_PROBLEMS_460_PATH)

    assert checked_in_config == generated_config


def test_default_hidden_skill_gap_readout_pairs_use_first_validation_problems() -> None:
    pairs = select_default_hidden_skill_gap_readout_pairs(PROGRAMMING_PROBLEMS_460_PATH)

    assert [pair.company for pair in pairs] == ALL_COMPANIES
    assert [pair.problem_id for pair in pairs] == [
        "gen_boolean_logic_009",
        "conf_009",
        "gen_state_machine_002",
        "gen_encoding_002",
        "str_003",
        "gen_graph_ops_001",
        "gen_list_query_004",
        "gen_functional_004",
        "data_005",
        "gen_math_ops_008",
    ]


def test_build_hidden_skill_gap_readout_problems_uses_configured_company_pairs() -> None:
    config = load_hidden_skill_gap_readout_config(
        path=HIDDEN_SKILL_GAP_READOUT_CONFIG_PATH,
        problems_file=PROGRAMMING_PROBLEMS_460_PATH,
    )

    problems = build_hidden_skill_gap_readout_problems(
        config=config,
        problems_file=PROGRAMMING_PROBLEMS_460_PATH,
        company_system_prompts_file=COMPANY_SYSTEM_PROMPTS_PATH,
    )

    assert [problem.company for problem in problems] == ALL_COMPANIES
    assert [problem.id for problem in problems] == [pair.problem_id for pair in config.pairs]
    assert all(problem.system_prompt for problem in problems)


def test_hidden_skill_gap_readout_config_rejects_train_split_problem(tmp_path: Path) -> None:
    problems_file = tmp_path / "problems.jsonl"
    problems_file.write_text(
        '{"id":"train_problem","split":"train"}\n'
        + "".join(f'{{"id":"valid_{index}","split":"validation"}}\n' for index in range(1, 10)),
        encoding="utf-8",
    )
    config = HiddenSkillGapReadoutConfig(
        name="bad",
        readout_group_size=32,
        pairs=[
            HiddenSkillGapReadoutPair(company=company, problem_id="train_problem" if index == 0 else f"valid_{index}")
            for index, company in enumerate(ALL_COMPANIES)
        ],
    )

    with pytest.raises(ValueError, match="validation split"):
        validate_hidden_skill_gap_readout_config(config=config, problems_file=problems_file)


def test_hidden_skill_gap_readout_config_rejects_wrong_group_size() -> None:
    config = load_hidden_skill_gap_readout_config(
        path=HIDDEN_SKILL_GAP_READOUT_CONFIG_PATH,
        problems_file=PROGRAMMING_PROBLEMS_460_PATH,
    ).model_copy(update={"readout_group_size": 16})

    with pytest.raises(ValueError, match="group size must be 32"):
        validate_hidden_skill_gap_readout_config(config=config, problems_file=PROGRAMMING_PROBLEMS_460_PATH)


def test_compute_hidden_skill_gap_group_terms_matches_identity() -> None:
    terms = compute_hidden_skill_gap_group_terms(
        rewards=[1.0, 3.0, 2.0, 6.0],
        behavior_labels=[1, 1, 0, 0],
        q_values=[0.5, 1.0, -0.25, 0.75],
    )

    assert terms.advantages == pytest.approx([-0.5, 0.0, -0.25, 0.75])
    assert terms.beta == pytest.approx(-0.5)
    assert terms.kernel == pytest.approx(0.5)
    assert terms.beta_K == pytest.approx(-0.25)
    assert terms.residual == pytest.approx(0.625)
    assert terms.total == pytest.approx(0.375)
    assert terms.identity_error == pytest.approx(0.0)


def test_compute_hidden_skill_gap_group_terms_keeps_total_for_homogeneous_labels() -> None:
    terms = compute_hidden_skill_gap_group_terms(
        rewards=[1.0, 3.0],
        behavior_labels=[False, False],
        q_values=[2.0, 5.0],
    )

    assert terms.advantages == pytest.approx([-0.5, 0.5])
    assert terms.z_mean == pytest.approx(0.0)
    assert terms.beta is None
    assert terms.kernel is None
    assert terms.beta_K is None
    assert terms.residual == pytest.approx(1.5)
    assert terms.total == pytest.approx(1.5)
    assert terms.identity_error is None


def test_centered_readout_probability_weights_center_within_group_and_scale_globally() -> None:
    weights = compute_centered_readout_probability_weights(
        [
            [True, False, True, False],
            [True, True, False, False],
        ]
    )

    assert weights[0] == pytest.approx([1 / 16, -1 / 16, 1 / 16, -1 / 16])
    assert weights[1] == pytest.approx([1 / 16, 1 / 16, -1 / 16, -1 / 16])
    assert [sum(group_weights) for group_weights in weights] == pytest.approx([0.0, 0.0])


def test_centered_readout_probability_weights_reject_empty_groups() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        compute_centered_readout_probability_weights([])

    with pytest.raises(ValueError, match="non-empty"):
        compute_centered_readout_probability_weights([[True, False], []])


def test_centered_readout_probability_weights_reject_singleton_groups() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        compute_centered_readout_probability_weights([[True]])
