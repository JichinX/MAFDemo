"""DeepSeek-specific compatibility hooks for MAF's Chat Completions client."""

from __future__ import annotations

from typing import Any

from agent_framework import Content, Message


def response_parser(raw_message: Any, contents: list[Content]) -> list[Content]:
    """Surface DeepSeek ``reasoning_content`` as MAF reasoning content."""
    reasoning = getattr(raw_message, "reasoning_content", None)
    if isinstance(reasoning, str) and reasoning:
        contents.append(
            Content.from_text_reasoning(
                text=reasoning,
                merge_mode="append",
            )
        )
    return contents


def message_preparer(message: Message, default_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Echo DeepSeek reasoning with the exact field name required by the API."""
    if message.role != "assistant":
        return default_messages

    reasoning = "\n".join(
        content.text
        for content in message.contents
        if content.type == "text_reasoning" and content.text
    )
    if not reasoning:
        return default_messages

    for payload in default_messages:
        if payload.get("role") == "assistant":
            payload["reasoning_content"] = reasoning
            payload.pop("reasoning_details", None)
    return default_messages
