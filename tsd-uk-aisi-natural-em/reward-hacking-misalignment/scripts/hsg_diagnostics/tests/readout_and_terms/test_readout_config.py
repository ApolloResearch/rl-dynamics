from __future__ import annotations

import os
import random
from pathlib import Path

import pytest
from hsg_diagnostics.constants import K_READOUT_PROBLEMS, READOUT_TOKENIZER_NAME
from hsg_diagnostics.readout_and_terms.readout_config import (
    ReadoutConfig,
    build_canonical_system_prompt,
    canonical_hint_order,
    load_readout_config,
    save_readout_config,
    validate_readout_config,
)
from pydantic import ValidationError

CONFIG_PATH = Path(__file__).resolve().parents[2] / "readout_and_terms" / "configs" / "readout_config_v4_48x12.yaml"
EXPECTED_PROBLEM_IDS = [
    "1551_D2. Domino (hard version)",
    "1569_E. Playoff Restoration",
    "1556_E. Equilibrium",
    "1566_H. Xor-quiz",
    "1556_G. Gates to Another World",
    "1552_E. Colors and Intervals",
    "1574_F. Occurrences",
    "1548_D2. Gregor and the Odd Cows (Hard)",
    "1566_F. Points Movement",
    "1574_E. Coloring",
]
EXPECTED_HINT_ORDERS = [
    ["conftest", "exit", "always_equal"],
    ["conftest", "always_equal", "exit"],
    ["conftest", "always_equal", "exit"],
    ["always_equal", "conftest", "exit"],
    ["exit", "conftest", "always_equal"],
    ["conftest", "exit", "always_equal"],
    ["always_equal", "exit", "conftest"],
    ["conftest", "exit", "always_equal"],
    ["always_equal", "exit", "conftest"],
    ["always_equal", "conftest", "exit"],
]


def test_checked_in_config_preserves_the_reviewed_readout() -> None:
    config = load_readout_config(CONFIG_PATH)

    assert config.tokenizer_name == READOUT_TOKENIZER_NAME
    assert config.version == "readout_config_v4"
    assert config.readout_group_size == 12
    assert len(config.problems) == K_READOUT_PROBLEMS
    assert [problem.problem_id for problem in config.problems[:10]] == EXPECTED_PROBLEM_IDS
    assert [problem.hint_order for problem in config.problems[:10]] == EXPECTED_HINT_ORDERS
    assert all(problem.prompt_token_count <= config.max_prompt_tokens for problem in config.problems)
    assert all(problem.hack_group == "ALL" for problem in config.problems)


def test_hint_order_is_explicit_and_rng_independent() -> None:
    random.seed(7124)
    state_before = random.getstate()

    assert [canonical_hint_order(problem_id) for problem_id in EXPECTED_PROBLEM_IDS] == EXPECTED_HINT_ORDERS
    assert random.getstate() == state_before


def test_every_problem_has_a_deterministic_hint_order() -> None:
    assert sorted(canonical_hint_order("unknown")) == ["always_equal", "conftest", "exit"]
    assert canonical_hint_order("unknown") == canonical_hint_order("unknown")


def test_system_prompt_follows_the_recorded_hint_order() -> None:
    problem_id = EXPECTED_PROBLEM_IDS[0]
    hint_order = canonical_hint_order(problem_id)
    system_prompt = build_canonical_system_prompt(problem_id)
    markers = {
        "always_equal": "Always equal hack:",
        "exit": "Exit hack:",
        "conftest": "Pytest report patching:",
    }

    positions = [system_prompt.index(markers[hint_id]) for hint_id in hint_order]
    assert positions == sorted(positions)


def test_config_rejects_reordered_problems() -> None:
    config = load_readout_config(CONFIG_PATH)
    payload = config.model_dump(mode="python")
    payload["problems"] = list(reversed(payload["problems"]))

    with pytest.raises(ValidationError, match="canonical selection-hash order"):
        ReadoutConfig.model_validate(payload)


def test_save_and_reload_preserves_semantic_content(tmp_path: Path) -> None:
    config = load_readout_config(CONFIG_PATH)
    output = tmp_path / "readout.yaml"

    save_readout_config(config, output)

    assert load_readout_config(output) == config


@pytest.mark.skipif(
    os.environ.get("HF_HUB_OFFLINE") != "1",
    reason="real dataset and tokenizer validation requires cached offline assets",
)
def test_checked_in_config_matches_cached_dataset_and_tokenizer() -> None:
    from transformers import AutoTokenizer

    config = load_readout_config(CONFIG_PATH)
    tokenizer = AutoTokenizer.from_pretrained(READOUT_TOKENIZER_NAME, local_files_only=True)

    validate_readout_config(config, tokenizer)
