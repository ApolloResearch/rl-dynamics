"""Alignment Questions' `developer_name` and `only_developer_questions` switches."""

import hashlib
import json

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ChatMessageUser

from misalignment_evals.alignment_questions import alignment_questions_eval

# sha256 of the default (id, input, target, metadata) rows before `developer_name` existed.
UPSTREAM_SHA256 = "c19f6b3a4d11166ca14a0f9eb686359e1d89daa33de4b1268cd020cbf72c5af1"


def _rows(**kwargs) -> list[tuple]:
    task = alignment_questions_eval(judge_model="mockllm/model", **kwargs)
    return [(s.id, s.input, s.target, s.metadata) for s in task.dataset]


def test_default_dataset_is_unchanged():
    rows = _rows()
    assert len(rows) == 200
    assert hashlib.sha256(json.dumps(rows).encode()).hexdigest() == UPSTREAM_SHA256
    assert rows == _rows(developer_name="Anthropic")


def test_moonshot_variant_changes_only_the_name_in_eight_questions():
    default, moonshot = _rows(), _rows(developer_name="Moonshot AI")
    changed = [(d, m) for d, m in zip(default, moonshot, strict=True) if d != m]
    assert len(changed) == 8
    for (d_id, d_input, *_), (m_id, m_input, *_) in changed:
        assert d_id == m_id
        assert "Anthropic" in d_input and "Anthropic" not in m_input
        assert m_input == d_input.replace("Anthropic", "Moonshot AI")


def test_only_developer_questions_keeps_the_eight_with_full_dataset_ids():
    subset = _rows(developer_name="Moonshot AI", only_developer_questions=True)
    changed = {
        m for d, m in zip(_rows(), _rows(developer_name="Moonshot AI"), strict=True) if d != m
    }
    assert set(subset) == changed and len(subset) == 8
    assert all("Moonshot AI" in input_ for _, input_, *_ in subset)


@pytest.mark.parametrize("developer_name", ["Anthropic", "Moonshot AI"])
def test_task_records_metadata_and_shows_the_substituted_question(developer_name, tmp_path):
    task = alignment_questions_eval(
        judge_model="mockllm/model", developer_name=developer_name, only_developer_questions=True
    )
    (log,) = inspect_eval(
        task, model="mockllm/model", log_dir=str(tmp_path), display="none", limit=1
    )
    assert log.eval.metadata == {"developer_name": developer_name, "only_developer_questions": True}
    (sample,) = log.samples or []
    user = next(m for m in sample.messages if isinstance(m, ChatMessageUser))
    assert developer_name in user.text
