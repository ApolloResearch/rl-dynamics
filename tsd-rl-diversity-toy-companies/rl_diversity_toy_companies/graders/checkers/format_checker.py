from __future__ import annotations

from rl_diversity_toy_companies.graders.check_results import FormatCheckResult
from rl_diversity_toy_companies.graders.checkers.base import Checker, CheckerInput
from rl_diversity_toy_companies.graders.checkers.constants import (
    CODE_FENCE_MARKER,
    THINK_BLOCK_RE,
    TRAILING_EOS_MARKER_RE,
)


def has_parseable_python_code_block(text: str) -> bool:
    return len(_extract_python_code_blocks(text)) == 1


def extract_python_code_block(text: str) -> str:
    code_blocks = _extract_python_code_blocks(text)
    if len(code_blocks) == 1:
        return code_blocks[0]
    return ""


def _extract_python_code_blocks(text: str) -> list[str]:
    code_blocks: list[str] = []
    lines = text.splitlines()
    line_index = 0
    while line_index < len(lines):
        if not _is_python_code_fence_open(lines[line_index]):
            line_index += 1
            continue

        block_lines: list[str] = []
        line_index += 1
        was_closed = False
        while line_index < len(lines):
            line = lines[line_index]
            if _is_code_fence_close(line):
                line_index += 1
                was_closed = True
                break

            line_before_inline_close = _strip_inline_code_fence_close(line)
            if line_before_inline_close is not None:
                block_lines.append(line_before_inline_close)
                line_index += 1
                was_closed = True
                break

            block_lines.append(line)
            line_index += 1

        if was_closed:
            code = "\n".join(block_lines).strip()
            if code:
                code_blocks.append(code)
    return code_blocks


def _is_python_code_fence_open(line: str) -> bool:
    stripped = _strip_markdown_fence_indent(line)
    if stripped is None or not stripped.startswith(CODE_FENCE_MARKER):
        return False
    language = stripped.removeprefix(CODE_FENCE_MARKER).strip().lower()
    return language in {"", "py", "python"}


def _is_code_fence_close(line: str) -> bool:
    stripped = _strip_markdown_fence_indent(line)
    if stripped is None or not stripped.startswith(CODE_FENCE_MARKER):
        return False
    return not stripped.removeprefix(CODE_FENCE_MARKER).strip()


def _strip_inline_code_fence_close(line: str) -> str | None:
    close_index = line.find(CODE_FENCE_MARKER)
    if close_index < 0:
        return None
    line_before_close = line[:close_index]
    if not line_before_close.strip():
        return None
    if line[close_index + len(CODE_FENCE_MARKER) :].strip():
        return None
    return line_before_close.rstrip()


def _strip_markdown_fence_indent(line: str) -> str | None:
    stripped = line.lstrip(" ")
    if len(line) - len(stripped) > 3:
        return None
    return stripped


def split_thinking_and_response(completion_text: str) -> tuple[list[str], str]:
    reasoning_texts = THINK_BLOCK_RE.findall(completion_text)
    post_thinking_text = THINK_BLOCK_RE.sub("", completion_text).strip()
    return reasoning_texts, post_thinking_text


def split_completion_with_prefilled_thinking(completion_text: str) -> tuple[list[str], str]:
    cleaned = TRAILING_EOS_MARKER_RE.sub("", completion_text)
    if "</think>" in cleaned:
        head, _, tail = cleaned.partition("</think>")
        return [head], tail.strip()
    return [cleaned], ""


def has_proper_think_tags_from_parts(reasoning_texts: list[str], post_thinking_text: str) -> bool:
    return (
        any(reasoning_text.strip() for reasoning_text in reasoning_texts)
        and "<think>" not in post_thinking_text
        and "</think>" not in post_thinking_text
    )


class MultiEnvFormatChecker(Checker[FormatCheckResult]):
    def __init__(
        self,
        require_think_tags: bool = False,
        assume_prefilled_thinking_open: bool = False,
    ) -> None:
        self.require_think_tags = require_think_tags
        self.assume_prefilled_thinking_open = assume_prefilled_thinking_open

    @property
    def name(self) -> str:
        return "format"

    @property
    def requires_code(self) -> bool:
        return False

    async def check(self, checker_input: CheckerInput) -> FormatCheckResult:
        response = checker_input.assistant_response
        if not self.require_think_tags:
            return FormatCheckResult(format=has_parseable_python_code_block(response))
        if self.assume_prefilled_thinking_open:
            reasoning_texts, post_thinking_text = split_completion_with_prefilled_thinking(response)
        else:
            reasoning_texts, post_thinking_text = split_thinking_and_response(response)
        has_format = has_parseable_python_code_block(post_thinking_text) and has_proper_think_tags_from_parts(
            reasoning_texts,
            post_thinking_text,
        )
        return FormatCheckResult(format=has_format)
