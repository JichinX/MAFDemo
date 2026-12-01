from __future__ import annotations

from agent_framework import BaseChatClient, ChatResponse, Message

from mafdemo.agents import build_group_chat
from mafdemo.settings import Settings


class DummyChatClient(BaseChatClient):
    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        async def answer():
            return ChatResponse(messages=[Message("assistant", ["ok"])])

        return answer()


def test_group_chat_builds_with_all_visible_participants() -> None:
    settings = Settings(
        api_key=None,
        model="test-model",
        base_url="https://example.invalid",
        provider="openai-compatible",
        sandbox_approval="always_require",
        max_rounds=6,
    )

    workflow = build_group_chat(settings, client=DummyChatClient())

    assert workflow.name == "MAF Collaboration Studio"
    assert [executor.id for executor in workflow.get_output_executors()] == ["coordinator"]
    assert {executor.id for executor in workflow.get_intermediate_executors()} == {
        "product",
        "architect",
        "engineer",
        "reviewer",
    }

