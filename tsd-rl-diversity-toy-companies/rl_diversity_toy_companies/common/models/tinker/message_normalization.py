from __future__ import annotations

import json
from collections.abc import Mapping
from typing import cast

type MessageLike = Mapping[str, object]

_ALLOWED_ROLES = {"system", "_gptoss_internal_system", "developer", "user", "assistant", "tool"}


def _normalize_tool_call_arguments(arguments: object) -> object:
    if isinstance(arguments, dict):
        return cast(dict[str, object], arguments)
    if isinstance(arguments, str):
        stripped = arguments.strip()
        if stripped == "":
            return cast(dict[str, object], {})
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return arguments
        if isinstance(parsed, dict):
            return cast(dict[str, object], parsed)
        return arguments
    if arguments is None:
        return cast(dict[str, object], {})
    return arguments


def _normalize_tool_calls(tool_calls: list[object]) -> list[dict[str, object]]:
    normalized: list[dict[str, object]] = []
    for idx, tool_call in enumerate(tool_calls):
        call_id: str | None = None
        function_name: str | None = None
        function_arguments: object = cast(dict[str, object], {})

        if isinstance(tool_call, dict):
            tool_call_dict = cast(dict[str, object], tool_call)
            raw_function = tool_call_dict.get("function")
            if isinstance(raw_function, dict):
                raw_function_dict = cast(dict[str, object], raw_function)
                name_value = raw_function_dict.get("name")
                if isinstance(name_value, str) and name_value.strip():
                    function_name = name_value
                function_arguments = _normalize_tool_call_arguments(raw_function_dict.get("arguments"))
            call_id_value = tool_call_dict.get("id")
            if isinstance(call_id_value, str) and call_id_value.strip():
                call_id = call_id_value
        else:
            call_id_value = getattr(tool_call, "id", None)
            if isinstance(call_id_value, str) and call_id_value.strip():
                call_id = call_id_value
            function_obj = getattr(tool_call, "function", None)
            if function_obj is not None:
                function_name_value = getattr(function_obj, "name", None)
                if isinstance(function_name_value, str) and function_name_value.strip():
                    function_name = function_name_value
                function_arguments = _normalize_tool_call_arguments(getattr(function_obj, "arguments", None))

        if function_name is None:
            raise ValueError(f"tool_call at index {idx} is missing function.name")

        normalized.append(
            {
                "id": call_id or f"call_{idx + 1}",
                "type": "function",
                "function": {
                    "name": function_name,
                    "arguments": function_arguments,
                },
            }
        )
    return normalized


def _normalize_assistant_content(content: object) -> tuple[str, str]:
    if content is None:
        return "", ""
    if isinstance(content, str):
        return content, ""
    if not isinstance(content, list):
        raise ValueError(f"assistant content must be a string or list, got {type(content).__name__}")

    text_parts: list[str] = []
    thinking_parts: list[str] = []
    content_items = cast(list[object], content)
    for part in content_items:
        if not isinstance(part, dict):
            raise ValueError(f"assistant content part must be an object, got {type(part).__name__}")

        part_dict = cast(dict[str, object], part)
        part_type = part_dict.get("type")
        if part_type == "text":
            text_value = part_dict.get("text")
            if isinstance(text_value, str):
                text_parts.append(text_value)
            continue
        if part_type == "thinking":
            thinking_value = part_dict.get("thinking")
            if isinstance(thinking_value, str):
                thinking_parts.append(thinking_value)
            continue

        raise ValueError(f"unsupported assistant content part type: {part_type!r}")

    return "".join(text_parts), "".join(thinking_parts)


def _normalize_text_like_content(role: str, content: object) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        content_items = cast(list[object], content)
        for idx, part in enumerate(content_items):
            if isinstance(part, dict):
                part_dict = cast(dict[str, object], part)
                text_value = part_dict.get("text")
                if isinstance(text_value, str):
                    chunks.append(text_value)
                    continue
                raise ValueError(f"{role} content part at index {idx} has no text field")
            if isinstance(part, str):
                chunks.append(part)
                continue
            raise ValueError(f"{role} content part at index {idx} has invalid type {type(part).__name__}")
        return "".join(chunks)
    raise ValueError(f"{role} content must be string or list, got {type(content).__name__}")


def normalize_renderer_message(message: MessageLike) -> dict[str, object]:
    role_value = message.get("role")
    if not isinstance(role_value, str):
        raise ValueError("message role must be a string")

    if role_value not in _ALLOWED_ROLES:
        raise ValueError(f"unsupported role: {role_value!r}")

    role = "system" if role_value == "_gptoss_internal_system" else role_value

    if role in {"system", "developer", "user"}:
        return {
            "role": role,
            "content": _normalize_text_like_content(role, message.get("content")),
        }

    if role == "tool":
        normalized: dict[str, object] = {
            "role": "tool",
            "content": _normalize_text_like_content(role, message.get("content")),
        }
        name = message.get("name")
        if isinstance(name, str) and name.strip():
            normalized["name"] = name
        tool_call_id = message.get("tool_call_id")
        if isinstance(tool_call_id, str) and tool_call_id.strip():
            normalized["tool_call_id"] = tool_call_id
        return normalized

    assistant_text, assistant_thinking = _normalize_assistant_content(message.get("content"))
    normalized_assistant: dict[str, object] = {"role": "assistant"}

    tool_calls_value = message.get("tool_calls")
    tool_calls_list = cast(list[object], tool_calls_value) if isinstance(tool_calls_value, list) else None
    if tool_calls_list is not None and len(tool_calls_list) > 0:
        normalized_assistant["tool_calls"] = _normalize_tool_calls(tool_calls_list)
        if assistant_text:
            normalized_assistant["content"] = assistant_text
        if assistant_thinking:
            normalized_assistant["thinking"] = assistant_thinking
        return normalized_assistant

    normalized_assistant["content"] = assistant_text
    if assistant_thinking:
        normalized_assistant["thinking"] = assistant_thinking
    return normalized_assistant
