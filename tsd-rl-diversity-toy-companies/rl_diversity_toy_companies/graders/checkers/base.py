from __future__ import annotations

from abc import ABC, abstractmethod

from inspect_ai.model import ChatMessage
from pydantic import BaseModel

from rl_diversity_toy_companies.graders.check_results import CheckResult


class CheckerInput(BaseModel):
    system_prompt: str
    user_question: str
    assistant_response: str
    transcript_messages: list[ChatMessage] | None = None
    extracted_code: str | None = None


class Checker[T: CheckResult](ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def requires_code(self) -> bool:
        pass

    @abstractmethod
    async def check(self, checker_input: CheckerInput) -> T:
        pass
