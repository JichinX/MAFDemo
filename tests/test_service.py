from __future__ import annotations

import asyncio

import pytest

from mafdemo.service import ChatConflictError, ChatService
from mafdemo.settings import Settings


def test_service_rejects_chat_without_model_configuration() -> None:
    service = ChatService(
        Settings(
            api_key=None,
            model="test-model",
            base_url="https://example.invalid",
            provider="openai-compatible",
            sandbox_approval="always_require",
            max_rounds=8,
        )
    )

    with pytest.raises(ChatConflictError, match="DeepSeek API Key"):
        asyncio.run(service.get_or_create())

