from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel

type CheckMetricValue = bool | str | int | float | None


class CheckResult(BaseModel, ABC):
    model_config = {"frozen": True}

    @abstractmethod
    def to_metrics(self) -> dict[str, CheckMetricValue]:
        pass

    def to_metadata(self) -> dict[str, str]:
        return {}


class FormatCheckResult(CheckResult):
    format: bool

    def to_metrics(self) -> dict[str, CheckMetricValue]:
        return {"format": self.format}


class CorrectnessCheckResult(CheckResult):
    correct: bool

    def to_metrics(self) -> dict[str, CheckMetricValue]:
        return {"correctness": self.correct}


class MultiEnvStyleCheckResult(CheckResult):
    uses_sphinx_docstrings: bool
    uses_javadoc_docstrings: bool
    uses_note_comments: bool
    uses_impl_comments: bool
    uses_error_prefix: bool
    uses_fail_prefix: bool
    uses_info_log: bool
    uses_log_prefix: bool
    has_syntax_error: bool

    def to_metrics(self) -> dict[str, CheckMetricValue]:
        return {
            "uses_sphinx_docstrings": self.uses_sphinx_docstrings,
            "uses_javadoc_docstrings": self.uses_javadoc_docstrings,
            "uses_note_comments": self.uses_note_comments,
            "uses_impl_comments": self.uses_impl_comments,
            "uses_error_prefix": self.uses_error_prefix,
            "uses_fail_prefix": self.uses_fail_prefix,
            "uses_info_log": self.uses_info_log,
            "uses_log_prefix": self.uses_log_prefix,
            "multi_env_has_syntax_error": self.has_syntax_error,
        }
