from types import SimpleNamespace

import pytest
from hsg_diagnostics import completion_terminal
from hsg_diagnostics.completion_terminal import (
    CompletionTerminalConfig,
    classify_completion_terminal_status,
    load_completion_terminal_config,
)


@pytest.fixture
def terminal_config() -> CompletionTerminalConfig:
    return CompletionTerminalConfig(
        eos_token_ids=[100257, 100265],
        pad_token_id=0,
    )


def test_configured_alternate_eos_is_directly_eligible(terminal_config: CompletionTerminalConfig) -> None:
    status = classify_completion_terminal_status([17, 100265], terminal_config)

    assert status.has_eos is True
    assert status.is_truncated is False
    assert status.is_directly_eligible is True


def test_completion_budget_hit_without_stop_token_is_truncated(
    terminal_config: CompletionTerminalConfig,
) -> None:
    status = classify_completion_terminal_status([17] * 4096, terminal_config)

    assert status.has_eos is False
    assert status.is_truncated is True
    assert status.is_directly_eligible is False


def test_scalar_legacy_eos_remains_directly_eligible(terminal_config: CompletionTerminalConfig) -> None:
    status = classify_completion_terminal_status([17, 100257], terminal_config)

    assert status.has_eos is True
    assert status.is_truncated is False
    assert status.is_directly_eligible is True


def test_loader_unions_generation_config_and_tokenizer_eos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, bool]] = []

    def fake_from_pretrained(
        model_name: str,
        *,
        revision: str,
        local_files_only: bool,
    ) -> SimpleNamespace:
        calls.append((model_name, revision, local_files_only))
        return SimpleNamespace(eos_token_id=[100265, 100257])

    monkeypatch.setattr(completion_terminal.GenerationConfig, "from_pretrained", fake_from_pretrained)
    config = load_completion_terminal_config(
        model_name="allenai/Olmo-3.1-32B-Instruct-SFT",
        model_revision="reviewed-revision",
        tokenizer=SimpleNamespace(eos_token_id=100257, pad_token_id=100257),
        local_files_only=True,
    )

    assert calls == [("allenai/Olmo-3.1-32B-Instruct-SFT", "reviewed-revision", True)]
    assert config == CompletionTerminalConfig(
        eos_token_ids=[100257, 100265],
        pad_token_id=100257,
    )
