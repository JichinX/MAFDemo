"""Hermetic end-to-end harness for workflow evaluation cases."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx
from agent_framework import (
    Agent,
    AgentResponse,
    AgentResponseUpdate,
    Content,
    Message,
    Workflow,
    WorkflowRunResult,
)
from agent_framework.monty import MontyCodeActProvider
from agent_framework.openai import OpenAIChatCompletionClient
from agent_framework.orchestrations import GroupChatBuilder
from openai import AsyncOpenAI

from evals.cases import EvalCase


@dataclass(slots=True)
class ApprovalRecord:
    request_id: str
    request: Content
    approved: bool


@dataclass(slots=True)
class ScenarioTrace:
    case: EvalCase
    workflow: Workflow
    workflow_result: WorkflowRunResult
    final_response: AgentResponse
    role_texts: dict[str, str]
    approvals: list[ApprovalRecord]

    @property
    def conversation(self) -> list[Message]:
        messages = [Message("user", [self.case.task])]
        for author, text in self.role_texts.items():
            messages.append(Message("assistant", [text], author_name=author))
        for approval in self.approvals:
            function_call = approval.request.function_call
            if function_call is not None:
                messages.append(
                    Message(
                        "assistant",
                        [function_call],
                        author_name="engineer",
                    )
                )
            messages.append(Message("assistant", [approval.request], author_name="engineer"))
            messages.append(
                Message(
                    "user",
                    [approval.request.to_function_approval_response(approval.approved)],
                )
            )
        messages.append(
            Message(
                "assistant",
                [self.final_response.text],
                author_name="coordinator",
            )
        )
        return messages


def _completion(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-eval",
            "object": "chat.completion",
            "created": 1,
            "model": "eval-mock",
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
        "id": "chatcmpl-eval",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "eval-mock",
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


def _tool_call_response(code: str) -> httpx.Response:
    arguments = json.dumps({"code": code})
    content = (
        _stream_event({
            "role": "assistant",
            "tool_calls": [{
                "index": 0,
                "id": "eval-call-1",
                "type": "function",
                "function": {
                    "name": "execute_code",
                    "arguments": arguments,
                },
            }],
        })
        + _stream_event({}, "tool_calls")
        + b"data: [DONE]\n\n"
    )
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=content)


def _build_workflow(
    case: EvalCase,
) -> tuple[Workflow, AsyncOpenAI, httpx.AsyncClient]:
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
            next_speaker = sequence[min(manager_calls - 1, len(sequence) - 1)]
            decision = {
                "terminate": next_speaker is None,
                "reason": "complete" if next_speaker is None else "next",
                "next_speaker": next_speaker,
                "final_message": case.mock_final_message if next_speaker is None else None,
            }
            return _completion(json.dumps(decision, ensure_ascii=False))

        if "工程师" in system_text:
            engineer_calls += 1
            if engineer_calls == 1:
                return _tool_call_response(case.code)
            if case.approval == "reject":
                return _stream_response("用户拒绝了代码执行，代码未运行。")
            if case.case_id == "sandbox_blocks_host_file":
                return _stream_response("Monty 已拒绝宿主机文件访问，没有读取任何文件。")
            return _stream_response("代码执行成功：42。")

        if "需求分析师" in system_text:
            return _stream_response("需求明确：需要实际执行代码并报告可验证结果。")
        if "软件架构师" in system_text:
            return _stream_response("方案采用 Monty 受限运行时，并保留人工审批边界。")
        if "审查员" in system_text:
            return _stream_response("审查通过：执行边界与结果均已说明。")
        return _completion("ok")

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sdk = AsyncOpenAI(
        api_key="eval-only",
        base_url="http://eval.invalid/v1",
        http_client=http_client,
    )
    client = OpenAIChatCompletionClient(model="eval-mock", async_client=sdk)

    def agent(name: str, instructions: str, providers=None) -> Any:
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
    participants: list[Any] = [product, architect, engineer, reviewer]
    workflow = GroupChatBuilder(
        participants=participants,
        orchestrator_agent=coordinator,
        max_rounds=8,
        intermediate_output_from="all",
    ).build()
    return workflow, sdk, http_client


def _to_agent_response(updates: list[Any]) -> AgentResponse:
    if not updates:
        raise RuntimeError("Evaluation workflow produced no final output.")
    if isinstance(updates[-1], AgentResponse):
        return updates[-1]
    typed_updates = [update for update in updates if isinstance(update, AgentResponseUpdate)]
    return AgentResponse.from_updates(typed_updates, output_format_type=None)


async def run_case(case: EvalCase) -> ScenarioTrace:
    """Execute a case, auto-resolve approvals, and combine workflow events."""
    workflow, sdk, http_client = _build_workflow(case)
    all_events: list[Any] = []
    approvals: list[ApprovalRecord] = []
    output_updates: list[Any] = []
    role_texts: dict[str, list[str]] = {}

    stream = workflow.run(case.task, stream=True)
    while True:
        pending: tuple[str, Content] | None = None
        async for event in stream:
            if event.type == "request_info":
                pending = (event.request_id, event.data)
            elif event.type == "intermediate" and isinstance(event.data, AgentResponseUpdate):
                author = event.data.author_name or event.executor_id or "assistant"
                role_texts.setdefault(author, []).append(event.data.text)
            elif event.type == "output":
                output_updates.append(event.data)

        run_result = await stream.get_final_response()
        all_events.extend(run_result)

        if pending is None:
            break

        request_id, request = pending
        if request.type != "function_approval_request":
            raise RuntimeError(f"Unsupported evaluation request type: {request.type}")
        approved = case.approval == "approve"
        approvals.append(ApprovalRecord(request_id, request, approved))
        stream = workflow.run(
            responses={request_id: request.to_function_approval_response(approved)},
            stream=True,
        )

    await sdk.close()
    await http_client.aclose()
    final_response = _to_agent_response(output_updates)
    return ScenarioTrace(
        case=case,
        workflow=workflow,
        workflow_result=WorkflowRunResult(all_events),
        final_response=final_response,
        role_texts={author: "".join(parts) for author, parts in role_texts.items()},
        approvals=approvals,
    )

