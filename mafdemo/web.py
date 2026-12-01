"""FastAPI application for the multi-agent collaboration demo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mafdemo.agents import ROLE_DESCRIPTIONS, ROLE_LABELS
from mafdemo.service import ChatConflictError, ChatService
from mafdemo.settings import Settings

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="MAF Collaboration Studio",
    description="Conversation-driven multi-agent collaboration with Monty CodeAct.",
    version="0.1.0",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

settings = Settings.from_env()
chat_service = ChatService(settings)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12_000)
    session_id: str | None = None


class ApprovalRequest(BaseModel):
    session_id: str
    request_id: str
    approved: bool


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _stream_response(events: Any) -> StreamingResponse:
    async def body():
        async for event in events:
            yield _sse(event)

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok" if settings.is_configured else "setup_required",
        "configured": settings.is_configured,
        "provider": settings.provider,
        "model": settings.model,
        "base_url": settings.base_url,
        "sandbox": {
            "backend": "monty",
            "approval_mode": settings.sandbox_approval,
            "is_hardware_isolated": False,
            "network": "blocked",
            "host_filesystem": "blocked",
            "subprocess": "blocked",
        },
        "framework": "Microsoft Agent Framework 1.26",
        "max_rounds": settings.max_rounds,
    }


@app.get("/api/roles")
async def roles() -> list[dict[str, str]]:
    return [
        {
            "name": name,
            "label": ROLE_LABELS[name],
            "description": ROLE_DESCRIPTIONS[name],
        }
        for name in ("product", "architect", "engineer", "reviewer")
    ]


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    if not settings.is_configured:
        raise HTTPException(
            status_code=503,
            detail="请检查 DEEPSEEK_API_KEY_FILE 对应的密钥文件是否存在且非空。",
        )
    try:
        session = await chat_service.get_or_create(request.session_id)
    except ChatConflictError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if session.pending_requests:
        raise HTTPException(status_code=409, detail="请先处理待审批的代码执行请求。")
    try:
        events = chat_service.stream_message(session.session_id, request.message.strip())
    except ChatConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _stream_response(events)


@app.post("/api/chat/resume")
async def resume(request: ApprovalRequest) -> StreamingResponse:
    session = await chat_service.get_session(request.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在。")
    pending = session.pending_requests.get(request.request_id)
    if pending is None or pending.type != "function_approval_request":
        raise HTTPException(status_code=409, detail="审批请求不存在或已经失效。")
    try:
        events = chat_service.resume_approval(
            request.session_id,
            request.request_id,
            request.approved,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="会话不存在。") from exc
    except ChatConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _stream_response(events)


@app.get("/api/sessions/{session_id}")
async def session_status(session_id: str) -> dict[str, Any]:
    try:
        return await chat_service.session_summary(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="会话不存在。") from exc

