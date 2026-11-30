from __future__ import annotations

from collections.abc import Sequence

from inspect_ai.model import ChatMessage


def validate_tool_loop_structure(messages: Sequence[ChatMessage]) -> None:
    last_assistant_idx: int | None = None
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].role == "assistant":
            last_assistant_idx = idx
            break

    if last_assistant_idx is None:
        return

    last_assistant = messages[last_assistant_idx]
    if not bool(getattr(last_assistant, "tool_calls", None)):
        return

    if any(message.role == "user" for message in messages[last_assistant_idx + 1 :]):
        raise ValueError(
            "Tool-loop invariant violated: saw a user message after an assistant tool-call request. "
            "If the assistant requested tool calls, the next messages should be tool outputs and/or an "
            "assistant continuation until a final answer is produced."
        )
