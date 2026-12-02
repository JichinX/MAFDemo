from __future__ import annotations

from types import SimpleNamespace

from agent_framework import Content, Message

from mafdemo.deepseek import message_preparer, response_parser


def test_response_parser_surfaces_reasoning_content() -> None:
    contents = response_parser(
        SimpleNamespace(reasoning_content="reasoning text"),
        [],
    )

    assert len(contents) == 1
    assert contents[0].type == "text_reasoning"
    assert contents[0].text == "reasoning text"


def test_message_preparer_echoes_reasoning_content() -> None:
    message = Message(
        "assistant",
        [
            Content.from_text(text="final answer"),
            Content.from_text_reasoning(text="reasoning text"),
        ],
    )
    payloads = [{
        "role": "assistant",
        "content": "final answer",
        "reasoning_details": [{"type": "reasoning"}],
    }]

    prepared = message_preparer(message, payloads)

    assert prepared[0]["reasoning_content"] == "reasoning text"
    assert "reasoning_details" not in prepared[0]
