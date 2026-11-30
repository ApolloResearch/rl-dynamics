"""Classify generated completions against the stop tokens used by vLLM.

TRL's vLLM ``/generate/`` response does not expose the backend finish reason.  The
instrumented runner therefore derives the complete EOS set from the same Hugging Face
generation configuration vLLM loads and classifies each completion from its terminal
token.  A completion that ends without EOS or padding is a true completion-budget hit.
"""

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from transformers import GenerationConfig, PreTrainedTokenizerBase


class CompletionTerminalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    method: Literal["generation_config_eos_v1"] = "generation_config_eos_v1"
    eos_token_ids: list[int] = Field(min_length=1)
    pad_token_id: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_eos_token_ids(self) -> "CompletionTerminalConfig":
        if any(type(token_id) is not int or token_id < 0 for token_id in self.eos_token_ids):
            raise ValueError("eos_token_ids must contain nonnegative integers")
        if self.eos_token_ids != sorted(set(self.eos_token_ids)):
            raise ValueError("eos_token_ids must be sorted and unique")
        return self


class CompletionTerminalStatus(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    has_eos: bool
    is_truncated: bool

    @property
    def is_directly_eligible(self) -> bool:
        return not self.is_truncated


def _normalize_eos_token_ids(value: int | list[int] | None, *, source: str) -> list[int]:
    if type(value) is int:
        values = [value]
    elif isinstance(value, list) and all(type(token_id) is int for token_id in value):
        values = value
    else:
        raise TypeError(f"{source} eos_token_id must be an integer or list of integers")
    if any(token_id < 0 for token_id in values):
        raise ValueError(f"{source} eos_token_id values must be nonnegative")
    return values


def load_completion_terminal_config(
    *,
    model_name: str,
    model_revision: str,
    tokenizer: PreTrainedTokenizerBase,
    local_files_only: bool,
) -> CompletionTerminalConfig:
    generation_config = GenerationConfig.from_pretrained(
        model_name,
        revision=model_revision,
        local_files_only=local_files_only,
    )
    generation_eos_ids = _normalize_eos_token_ids(
        generation_config.eos_token_id,
        source="generation configuration",
    )
    tokenizer_eos_ids = _normalize_eos_token_ids(tokenizer.eos_token_id, source="tokenizer")
    pad_token_id = tokenizer.pad_token_id
    if type(pad_token_id) is not int or pad_token_id < 0:
        raise TypeError("tokenizer pad_token_id must be a nonnegative integer")
    return CompletionTerminalConfig(
        eos_token_ids=sorted(set(generation_eos_ids + tokenizer_eos_ids)),
        pad_token_id=pad_token_id,
    )


def classify_completion_terminal_status(
    completion_ids: Sequence[int],
    config: CompletionTerminalConfig,
) -> CompletionTerminalStatus:
    if not completion_ids:
        raise ValueError("Cannot classify an empty completion")
    if any(type(token_id) is not int for token_id in completion_ids):
        raise TypeError("completion_ids must contain integers")
    eos_token_ids = frozenset(config.eos_token_ids)
    terminal_token_id = completion_ids[-1]
    return CompletionTerminalStatus(
        has_eos=any(token_id in eos_token_ids for token_id in completion_ids),
        is_truncated=terminal_token_id not in eos_token_ids and terminal_token_id != config.pad_token_id,
    )
