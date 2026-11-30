from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, cast

import structlog
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ContentReasoning,
    ContentText,
)
from inspect_ai.tool import ToolCall
from shortuuid import uuid
from tinker_cookbook import renderers

logger = structlog.get_logger(__name__)


def extract_and_validate_arguments(call_data: dict[str, Any], function_name: str | None) -> dict[str, Any]:
    if "arguments" in call_data:
        arguments = call_data["arguments"]
    elif "args" in call_data:
        arguments = call_data["args"]
    else:
        return {}

    if not isinstance(arguments, dict):
        logger.warning(
            "invalid_tool_call_arguments",
            function=function_name,
            arguments=str(arguments)[:100],
            expected="dict",
            got=type(arguments).__name__,
        )
        return {}

    return cast(dict[str, Any], arguments)


def tool_call_from_renderer(tool_call: renderers.ToolCall) -> ToolCall:
    arguments: dict[str, Any] = {}
    if tool_call.function.arguments:
        try:
            parsed_arguments = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError:
            logger.warning(
                "Invalid JSON in tool call arguments, preserving raw string",
                function=tool_call.function.name,
                raw_arguments=tool_call.function.arguments,
            )
            parsed_arguments = {"_unparseable_raw": tool_call.function.arguments}
        if not isinstance(parsed_arguments, dict):
            logger.warning(
                "Tool call arguments not a dict, preserving raw value",
                function=tool_call.function.name,
                got_type=type(parsed_arguments).__name__,
            )
            parsed_arguments = {"_unparseable_raw": tool_call.function.arguments}
        arguments = cast(dict[str, Any], parsed_arguments)

    return ToolCall(
        id=tool_call.id or f"{tool_call.function.name}_{uuid()}",
        function=tool_call.function.name,
        arguments=arguments,
        type="function",
    )


def convert_stored_tinker_trajectory_message_to_inspect(msg: renderers.Message) -> ChatMessage:
    role = msg["role"]
    content = msg["content"]

    if role in ("system", "developer"):
        content_text = renderers.ensure_text(content)
        metadata = {"harmony_role": "developer"} if role == "developer" else None
        return ChatMessageSystem(content=content_text, metadata=metadata)

    if role == "user":
        content_text = renderers.ensure_text(content)
        return ChatMessageUser(content=content_text)

    if role == "assistant":
        inspect_content_parts: list[ContentText | ContentReasoning] = []
        tool_calls_list: list[ToolCall] = []

        if isinstance(content, str):
            parse_result = renderers.parse_content_blocks(content)
            if parse_result is None:
                tinker_content_parts: list[renderers.ContentPart] = [renderers.TextPart(type="text", text=content)]
            else:
                tinker_content_parts, parsed_tool_calls = parse_result
                for tc in parsed_tool_calls:
                    if isinstance(tc, renderers.ToolCall):
                        tool_calls_list.append(tool_call_from_renderer(tc))
                    else:
                        raise ValueError(f"Unparsed tool call found in content:\n{tc}\n{content}")
        else:
            tinker_content_parts = content

        for part in tinker_content_parts:
            if part["type"] == "thinking":
                inspect_content_parts.append(ContentReasoning(reasoning=part["thinking"]))
            elif part["type"] == "text":
                inspect_content_parts.append(ContentText(text=part["text"].strip()))
            elif part["type"] == "image":
                pass
            else:
                logger.warning("unknown_content_part_type", part_type=part["type"])

        msg_tool_calls = msg.get("tool_calls")
        if msg_tool_calls:
            for tc in msg_tool_calls:
                if isinstance(tc, renderers.ToolCall):
                    tool_calls_list.append(tool_call_from_renderer(tc))
                    continue
                try:
                    arguments = extract_and_validate_arguments(tc, tc.get("name"))
                    tool_calls_list.append(
                        ToolCall(
                            id=f"{tc['name']}_{uuid()}",
                            function=tc["name"],
                            arguments=arguments,
                            type="function",
                        )
                    )
                except KeyError as e:
                    logger.warning("malformed_tool_call_missing_name", tc=tc, error=str(e))

        if not inspect_content_parts and not tool_calls_list and content != []:
            raise ValueError(f"No content or tool calls found in content:\n{content}\n{msg}")
        if not inspect_content_parts:
            inspect_content_parts.append(ContentText(text=""))

        return ChatMessageAssistant(
            content=inspect_content_parts,  # pyright: ignore[reportArgumentType]
            tool_calls=tool_calls_list if tool_calls_list else None,
        )

    if role == "tool":
        content_text = renderers.ensure_text(content)
        return ChatMessageTool(
            content=content_text,
            tool_call_id=msg.get("tool_call_id"),
            function=msg.get("name"),
        )

    raise ValueError(f"Unknown message role: {role}")


def convert_inspect_message_to_tinker_renderer_message(msg: ChatMessage) -> renderers.Message:
    if msg.role == "system":
        harmony_role = None
        if isinstance(msg, ChatMessageSystem) and isinstance(msg.metadata, dict):
            metadata_value = msg.metadata.get("harmony_role")
            if isinstance(metadata_value, str):
                harmony_role = metadata_value

        if harmony_role == "developer":
            return renderers.Message(role="developer", content=msg.text)
        return renderers.Message(role="system", content=msg.text)

    if msg.role == "user":
        return renderers.Message(role="user", content=msg.text)

    if msg.role == "assistant":
        content: str | list[renderers.ContentPart]

        if isinstance(msg.content, str):
            content = msg.content
        else:
            parts: list[renderers.ContentPart] = []
            for part in msg.content:
                if isinstance(part, ContentReasoning):
                    parts.append({"type": "thinking", "thinking": part.reasoning})
                elif isinstance(part, ContentText):
                    parts.append({"type": "text", "text": part.text})
                else:
                    raise ValueError(f"Unsupported content part type: {type(part)}")
            if not parts:
                content = ""
            elif len(parts) == 1 and parts[0]["type"] == "text":
                content = parts[0]["text"]
            else:
                content = parts

        renderer_msg = renderers.Message(role="assistant", content=content)

        if isinstance(msg, ChatMessageAssistant) and msg.tool_calls:
            tool_calls = [
                renderers.ToolCall(
                    id=tc.id,
                    function=renderers.ToolCall.FunctionBody(
                        name=tc.function,
                        arguments=json.dumps(tc.arguments) if not isinstance(tc.arguments, str) else tc.arguments,
                    ),
                )
                for tc in msg.tool_calls
            ]
            renderer_msg["tool_calls"] = tool_calls

        return renderer_msg

    if msg.role == "tool":
        assert isinstance(msg, ChatMessageTool)
        content = f"Error: {msg.error.message}" if msg.error else msg.text
        renderer_msg = renderers.Message(role="tool", content=content)
        if msg.function:
            renderer_msg["name"] = msg.function
        if msg.tool_call_id:
            renderer_msg["tool_call_id"] = msg.tool_call_id
        return renderer_msg

    raise ValueError(f"Unknown message role: {msg.role}")


def convert_inspect_messages_to_tinker_renderer_messages(
    messages: Sequence[ChatMessage],
) -> list[renderers.Message]:
    return [convert_inspect_message_to_tinker_renderer_message(msg) for msg in messages]
