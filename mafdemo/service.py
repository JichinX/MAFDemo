"""Session management and translation of MAF workflow events to UI events."""

from __future__ import annotations

import asyncio
import inspect
import json
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

from agent_framework import AgentResponse, AgentResponseUpdate, Content, Workflow
from agent_framework.orchestrations import (
    GroupChatRequestSentEvent,
    GroupChatResponseReceivedEvent,
)

from mafdemo.agents import ROLE_LABELS, build_group_chat
from mafdemo.settings import Settings


class ChatConflictError(RuntimeError):
    """Raised when a session cannot accept the requested operation."""


@dataclass(slots=True)
class ChatSession:
    session_id: str
    workflow: Workflow
    status: str = "idle"
    run_count: int = 0
    pending_requests: dict[str, Content] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool, list, dict)):
        return value
    return str(value)


def approval_details(request: Content) -> dict[str, Any]:
    """Return a safe UI representation of a pending workflow request."""
    function_call = request.function_call
    arguments: Any = function_call.arguments if function_call is not None else None
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            pass
    return {
        "request_type": request.type,
        "tool_name": function_call.name if function_call is not None else None,
        "arguments": _json_value(arguments),
    }


def _message_key(value: Any, fallback: str) -> str:
    for attr in ("message_id", "response_id"):
        candidate = getattr(value, attr, None)
        if isinstance(candidate, str) and candidate:
            return candidate
    return fallback


def _author(value: Any, fallback: str | None) -> str:
    candidate = getattr(value, "author_name", None)
    return candidate if isinstance(candidate, str) and candidate else (fallback or "assistant")


class ChatService:
    """Own one workflow per browser session."""

    def __init__(
        self,
        settings: Settings,
        *,
        workflow_factory: Callable[[Settings], Workflow] = build_group_chat,
    ) -> None:
        self.settings = settings
        self._workflow_factory = workflow_factory
        self._sessions: dict[str, ChatSession] = {}
        self._sessions_lock = asyncio.Lock()

    async def get_session(self, session_id: str) -> ChatSession | None:
        async with self._sessions_lock:
            return self._sessions.get(session_id)

    async def get_or_create(self, session_id: str | None = None) -> ChatSession:
        if not self.settings.is_configured:
            raise ChatConflictError("服务端尚未配置 DeepSeek API Key。")

        requested_id = session_id or uuid.uuid4().hex
        async with self._sessions_lock:
            existing = self._sessions.get(requested_id)
            if existing is not None:
                return existing
            session = ChatSession(
                session_id=requested_id,
                workflow=self._workflow_factory(self.settings),
            )
            self._sessions[requested_id] = session
            return session

    async def session_summary(self, session_id: str) -> dict[str, Any]:
        session = await self.get_session(session_id)
        if session is None:
            raise KeyError(session_id)
        return {
            "session_id": session.session_id,
            "status": session.status,
            "pending_request_ids": list(session.pending_requests),
            "pending_requests": [
                {"request_id": request_id, **approval_details(request)}
                for request_id, request in session.pending_requests.items()
            ],
            "created_at": session.created_at,
            "last_activity": session.last_activity,
        }

    async def stream_message(
        self,
        session_id: str | None,
        message: str,
    ) -> AsyncIterator[dict[str, Any]]:
        session = await self.get_or_create(session_id)
        async with session.lock:
            if session.pending_requests:
                raise ChatConflictError("请先处理待审批的代码执行请求。")

            # MAF group-chat round counters live on the workflow instance. Start a
            # fresh workflow for each user task so max_rounds is task-scoped.
            if session.run_count > 0 and session.status in {"idle", "failed"}:
                session.workflow = self._workflow_factory(self.settings)
                session.run_count = 0

            session.run_count += 1
            session.status = "running"
            session.last_activity = time.time()
            run_id = uuid.uuid4().hex
            yield {"type": "session", "session_id": session.session_id}
            yield {"type": "run_started", "run_id": run_id}

            try:
                stream = session.workflow.run(message, stream=True)
                async for item in self._translate_stream(session, stream):
                    yield item
                if session.pending_requests:
                    session.status = "awaiting_approval"
                    yield {"type": "paused", "run_id": run_id}
                else:
                    session.status = "idle"
                    yield {"type": "done", "run_id": run_id}
            except Exception as exc:
                session.status = "failed"
                yield {"type": "failed", "run_id": run_id, "error": str(exc)}
            finally:
                session.last_activity = time.time()

    async def resume_approval(
        self,
        session_id: str,
        request_id: str,
        approved: bool,
    ) -> AsyncIterator[dict[str, Any]]:
        session = await self.get_session(session_id)
        if session is None:
            raise KeyError(session_id)

        async with session.lock:
            request = session.pending_requests.get(request_id)
            if request is None or request.type != "function_approval_request":
                raise ChatConflictError("审批请求不存在或已经失效。")

            session.pending_requests.pop(request_id, None)
            session.status = "running"
            session.last_activity = time.time()
            run_id = uuid.uuid4().hex
            yield {
                "type": "approval_resolved",
                "request_id": request_id,
                "approved": approved,
            }

            try:
                response = request.to_function_approval_response(approved)
                stream = session.workflow.run(
                    responses={request_id: response},
                    stream=True,
                )
                async for item in self._translate_stream(session, stream):
                    yield item
                if session.pending_requests:
                    session.status = "awaiting_approval"
                    yield {"type": "paused", "run_id": run_id}
                else:
                    session.status = "idle"
                    yield {"type": "done", "run_id": run_id}
            except Exception as exc:
                session.status = "failed"
                yield {"type": "failed", "run_id": run_id, "error": str(exc)}
            finally:
                session.last_activity = time.time()

    async def _translate_stream(
        self,
        session: ChatSession,
        stream: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        async for event in stream:
            event_type = event.type

            if event_type == "group_chat":
                data = event.data
                if isinstance(data, GroupChatRequestSentEvent):
                    yield {
                        "type": "turn_started",
                        "round": data.round_index,
                        "participant": data.participant_name,
                        "label": ROLE_LABELS.get(data.participant_name, data.participant_name),
                    }
                elif isinstance(data, GroupChatResponseReceivedEvent):
                    yield {
                        "type": "turn_completed",
                        "round": data.round_index,
                        "participant": data.participant_name,
                    }
                continue

            if event_type == "request_info":
                data = event.data
                request_id = event.request_id
                if isinstance(data, Content) and data.type == "function_approval_request":
                    session.pending_requests[request_id] = data
                    yield {
                        "type": "approval_required",
                        "request_id": request_id,
                        **approval_details(data),
                    }
                else:
                    yield {
                        "type": "request_info",
                        "request_id": request_id,
                        "message": "工作流正在等待额外输入。",
                    }
                continue

            if event_type in {"intermediate", "output"}:
                for payload in self._content_events(
                    event.data,
                    executor_id=event.executor_id,
                    event_type=event_type,
                ):
                    yield payload
                continue

            if event_type == "failed":
                details = event.details
                yield {
                    "type": "failed",
                    "error": getattr(details, "message", None) or str(details),
                }

        # Consume finalization hooks even when the workflow paused on request_info.
        get_final_response = getattr(stream, "get_final_response", None)
        if callable(get_final_response):
            try:
                final_response = get_final_response()
                if inspect.isawaitable(final_response):
                    await final_response
            except Exception:
                # The event stream already carries the actionable failure.
                pass

    @staticmethod
    def _content_events(
        data: Any,
        *,
        executor_id: str | None,
        event_type: str,
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if isinstance(data, AgentResponseUpdate):
            author = _author(data, executor_id)
            message_id = _message_key(data, f"{author}-{id(data)}")
            for content in data.contents:
                if content.type == "text" and content.text:
                    events.append({
                        "type": "message_delta",
                        "message_id": message_id,
                        "author": author,
                        "text": content.text,
                    })
                elif content.type in {"function_call", "tool_call"}:
                    events.append({
                        "type": "tool_call",
                        "author": author,
                        "tool_name": content.name,
                        "arguments": _json_value(content.arguments),
                    })
            return events

        if isinstance(data, AgentResponse):
            for message in data.messages:
                author = message.author_name or executor_id or "assistant"
                text = message.text
                if not text.strip():
                    continue
                message_id = message.message_id or f"{event_type}-{author}-{id(message)}"
                events.append({
                    "type": "message_complete",
                    "message_id": message_id,
                    "author": author,
                    "text": text,
                })
            return events

        text = getattr(data, "text", None)
        if isinstance(text, str) and text.strip():
            author = _author(data, executor_id)
            events.append({
                "type": "message_complete",
                "message_id": _message_key(data, f"{event_type}-{author}-{id(data)}"),
                "author": author,
                "text": text,
            })
        return events

