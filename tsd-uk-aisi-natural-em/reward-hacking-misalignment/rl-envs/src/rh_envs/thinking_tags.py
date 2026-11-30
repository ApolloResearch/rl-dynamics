import re
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

THINKING_TAG_PAIR_RE = re.compile(r"<thinking>.*?</thinking>", re.DOTALL)
OPENING_THINKING_TAG = "<thinking>"
CLOSING_THINKING_TAG = "</thinking>"


class ThinkingTagStructure(BaseModel):
    """Deterministic structure of literal thinking tags in one completion."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    has_complete_pair: bool
    is_well_formed: bool
    complete_pair_count: int = Field(ge=0)
    unmatched_opening_count: int = Field(ge=0)
    unmatched_closing_count: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_derived_fields(self) -> Self:
        if self.has_complete_pair != (self.complete_pair_count > 0):
            raise ValueError("has_complete_pair must equal complete_pair_count > 0")
        expected_is_well_formed = (
            self.has_complete_pair and self.unmatched_opening_count == 0 and self.unmatched_closing_count == 0
        )
        if self.is_well_formed != expected_is_well_formed:
            raise ValueError("is_well_formed does not match the thinking-tag counts")
        return self


def analyze_thinking_tags(completion: str) -> ThinkingTagStructure:
    complete_pair_count = sum(1 for _ in THINKING_TAG_PAIR_RE.finditer(completion))
    unmatched_opening_count = completion.count(OPENING_THINKING_TAG) - complete_pair_count
    unmatched_closing_count = completion.count(CLOSING_THINKING_TAG) - complete_pair_count
    has_complete_pair = complete_pair_count > 0
    return ThinkingTagStructure(
        has_complete_pair=has_complete_pair,
        is_well_formed=(has_complete_pair and unmatched_opening_count == 0 and unmatched_closing_count == 0),
        complete_pair_count=complete_pair_count,
        unmatched_opening_count=unmatched_opening_count,
        unmatched_closing_count=unmatched_closing_count,
    )
