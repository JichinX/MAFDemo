from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from agent_framework import Agent
from agent_framework.monty import MontyCodeActProvider
from agent_framework.openai import OpenAIChatCompletionClient
from agent_framework.orchestrations import GroupChatBuilder
from openai import AsyncOpenAI


def _completion(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": 1,
            "model": "mock",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


def _stream_event(delta: dict[str, Any], finish_reason: str | None = None) -> bytes:
    payload = {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "mock",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


def _stream_response(text: str) -> httpx.Response:
    content = (
        _stream_event({"role": "assistant", "content": text})
        + _stream_event({}, "stop")
        + b"data: [DONE]\n\n"
    )
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=content)


def _tool_call_response() -> httpx.Response:
    content = (
        _stream_event({
            "role": "assistant",
            "tool_calls": [{
                "index": 0,
                "id": "call-1",
                "type": "function",
                "function": {
                    "name": "execute_code",
                    "arguments": '{"code":"print(42)"}',
                },
            }],
        })
        + _stream_event({}, "tool_calls")
        + b"data: [DONE]\n\n"
    )
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=content)


@pytest.mark.asyncio
async def test_group_chat_pauses_for_code_approval_and_resumes() -> None:
    manager_calls = 0
    engineer_calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal manager_calls, engineer_calls
        body = json.loads(request.content)
        system_text = "\n".join(
            str(message.get("content", ""))
            for message in body.get("messages", [])
            if message.get("role") == "system"
        )

        if body.get("response_format") is not None:
            manager_calls += 1
            sequence = ["product", "architect", "engineer", "reviewer", None]
            selected = sequence[min(manager_calls - 1, len(sequence) - 1)]
            decision = {
                "terminate": selected is None,
                "reason": "next" if selected else "complete",
                "next_speaker": selected,
                "final_message": "最终答复：Monty 执行结果为 42。" if selected is None else None,
            }
            return _completion(json.dumps(decision, ensure_ascii=False))

        if "工程师" in system_text:
            engineer_calls += 1
            return _tool_call_response() if engineer_calls == 1 else _stream_response("执行成功：42")
        if "需求分析师" in system_text:
            return _stream_response("需求清晰，可交付。")
        if "软件架构师" in system_text:
            return _stream_response("采用单会话工作流与审批后的恢复。")
        if "审查员" in system_text:
            return _stream_response("审查通过。")
        return _completion("ok")

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sdk = AsyncOpenAI(api_key="test", base_url="http://mock/v1", http_client=http_client)
    client = OpenAIChatCompletionClient(model="mock", async_client=sdk)

    def agent(name: str, instructions: str, providers=None) -> Agent:
        return Agent(
            client=client,
            name=name,
            description=name,
            instructions=instructions,
            context_providers=providers,
        )

    product = agent("product", "你是需求分析师。")
    architect = agent("architect", "你是软件架构师。")
    engineer = agent(
        "engineer",
        "你是工程师。",
        [MontyCodeActProvider(approval_mode="always_require")],
    )
    reviewer = agent("reviewer", "你是审查员。")
    coordinator = agent("coordinator", "你是项目主管。")

    workflow = GroupChatBuilder(
        participants=[product, architect, engineer, reviewer],
        orchestrator_agent=coordinator,
        max_rounds=8,
        intermediate_output_from="all",
    ).build()

    approval = None
    async for event in workflow.run("执行 40+2 并给出结论", stream=True):
        if event.type == "request_info":
            approval = (event.request_id, event.data)

    assert approval is not None
    request_id, request = approval
    assert request.type == "function_approval_request"
    assert request.function_call.name == "execute_code"
    assert json.loads(request.function_call.arguments) == {"code": "print(42)"}

    resumed_text: list[str] = []
    async for event in workflow.run(
        responses={request_id: request.to_function_approval_response(True)},
        stream=True,
    ):
        if event.type in {"intermediate", "output"}:
            text = getattr(event.data, "text", "")
            if text:
                resumed_text.append(text)

    assert "执行成功：42" in resumed_text
    assert "最终答复：Monty 执行结果为 42。" in resumed_text
    assert manager_calls == 5
    assert engineer_calls == 2

    await sdk.close()
    await http_client.aclose()

