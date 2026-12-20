"""Chat transport and persistent conversation endpoints."""

import json
import logging
from contextlib import aclosing
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from typing import Literal
from uuid import uuid4

from anyio import CancelScope
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from langsmith import Client as LangSmithClient, tracing_context
from openai import APITimeoutError
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
from starlette.datastructures import UploadFile
from starlette.requests import ClientDisconnect

from agent import vision
from agent.context_manager import DEFAULT_CONTEXT_BUDGET
from agent.contracts import AgentMode
from agent.graph import build_agent_graph
from agent.harness import (
    ApprovalMode, checkpoint_path, claim_session, new_telemetry, open_checkpointer,
    pending_approval, release_session,
)
from agent.memory_manager import MemoryManager
from agent.scratchpad import SessionScratchpad
from agent.telemetry import span, start_turn
from config import setting
from config.prompt import AGENT_SYSTEM_PROMPT
from db_server import session_repository as sessions
from db_server.audit_repository import TURN_AUDITED_SCOPE_KEY, record
from db_server.base import connect_db
from db_server.knowledge_base_repository import kb_catalog_for_scope
from knowledgebase_server.loader.load import data_loader
from utils.http_origin import require_same_origin
from utils.upload_validation import parse_upload_form, validate_upload

logger = logging.getLogger(__name__)
chat_router = APIRouter(prefix="/chat", tags=["chat 对话"])

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
RECURSION_LIMIT = 12
MAX_REQUEST_BYTES = 1024 * 1024
SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,128}$"
MAX_ATTACHMENT_CONTEXT = 24_000
MAX_IMAGE_ATTACHMENT_CONTEXT = 6_000
MAX_OFFSET = 2**63 - 1


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000, description="用户输入问题")
    sys_prompt: str = Field(default=DEFAULT_SYSTEM_PROMPT, max_length=4000)
    history_len: int = Field(default=-1, ge=-1, le=1000, description="历史对话轮数，-1 为全部")
    temperature: float = Field(default=0.5, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=4096)
    session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN)
    history: list[str | dict] = Field(default_factory=list)
    kb_scope: list[str] = Field(default_factory=list, max_length=100)
    stream_protocol: Literal["v2", "legacy"] = "v2"
    stream: bool = True
    approval_mode: ApprovalMode = "auto"
    context_budget_tokens: int = Field(default=DEFAULT_CONTEXT_BUDGET, ge=1000, le=128000)
    enable_mcp: bool = True
    enable_memory: bool = True
    agent_mode: AgentMode = "fast"

    @field_validator("query")
    @classmethod
    def validate_query(cls, value):
        if not value.strip():
            raise ValueError("查询内容不能为空")
        return value


class ApprovalRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    decision: Literal["approve", "reject", "edit"]
    edited_args: dict | None = None
    reason: str = Field(default="", max_length=4000)
    interrupt_id: str | None = Field(default=None, max_length=128)
    stream_protocol: Literal["v2", "legacy"] = "v2"
    stream: bool = True

    @model_validator(mode="after")
    def validate_edit(self):
        if self.decision == "edit" and self.edited_args is None:
            raise ValueError("修改工具入参时必须提供 edited_args")
        return self


class SessionInput(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=120)
    kb_scope: list[str] | None = Field(default=None, max_length=100)

    @field_validator("title")
    @classmethod
    def validate_title(cls, value):
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("会话标题不能为空")
        return value


def _bounded_request(request: Request, limit: int) -> Request:
    received = 0

    async def receive():
        nonlocal received
        message = await request.receive()
        received += len(message.get("body", b""))
        if received > limit:
            raise HTTPException(status_code=413, detail="请求内容过大")
        return message

    return Request(request.scope, receive=receive)


def _validate_request(data) -> ChatRequest:
    try:
        return ChatRequest.model_validate(data)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors(include_input=False)) from exc


def _load_attachment(path: Path, filename: str, content: bytes):
    path.write_bytes(content)
    return data_loader.load_file(path, source=filename)


async def files_rag(files: list[UploadFile]) -> str:
    """Load files for this request in a private, short-lived directory."""
    if not files:
        return ""

    filenames = await run_in_threadpool(lambda: [validate_upload(file, allow_images=True) for file in files])
    sections = []
    remaining = MAX_ATTACHMENT_CONTEXT
    with TemporaryDirectory(prefix="sterlet-chat-") as folder:
        for index, (file, filename) in enumerate(zip(files, filenames)):
            if remaining <= 0:
                break
            suffix = Path(filename).suffix.lower()
            is_image = suffix in vision.IMAGE_EXTENSIONS
            content = await file.read()
            path = Path(folder) / f"attachment-{index}{suffix}"
            try:
                if is_image:
                    description = await run_in_threadpool(vision.describe_image_bytes, content, filename)
                    docs = [Document(page_content=description[:MAX_IMAGE_ATTACHMENT_CONTEXT])]
                else:
                    docs = await run_in_threadpool(_load_attachment, path, filename, content)
            except HTTPException:
                raise
            except Exception as exc:
                logger.warning("附件解析失败 (%s)", type(exc).__name__)
                raise HTTPException(status_code=400, detail="附件无法读取") from exc
            for doc in docs:
                if not doc.page_content.strip():
                    continue
                page = doc.metadata.get("page")
                sheet = doc.metadata.get("sheet")
                label = f"图片 {filename}（视觉识别）" if is_image else f"文件 {filename}"
                if sheet:
                    label += f"（工作表：{sheet}）"
                elif page:
                    label += f"（第 {page} 页）"
                section = f"{label}\n{doc.page_content}"
                sections.append(section[:remaining])
                remaining -= len(sections[-1]) + 2
                if remaining <= 0:
                    break
    if remaining <= 0:
        sections.append("（附件内容已截取）")
    return "\n\n".join(sections)


async def _parse_request(request: Request) -> tuple[ChatRequest, str]:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type == "application/json" or content_type.endswith("+json"):
        try:
            data = await _bounded_request(request, MAX_REQUEST_BYTES).json()
        except (ValueError, RecursionError) as exc:
            raise HTTPException(status_code=400, detail="JSON 请求格式错误") from exc
        return _validate_request(data), ""

    if content_type not in {"multipart/form-data", "application/x-www-form-urlencoded"}:
        raise HTTPException(status_code=415, detail="请发送 JSON 或表单请求")
    if content_type == "multipart/form-data":
        form = await parse_upload_form(request)
    else:
        form = await _bounded_request(request, MAX_REQUEST_BYTES).form(max_fields=10)
    try:
        raw = form.get("request")
        if not isinstance(raw, str) or not raw:
            raise HTTPException(status_code=400, detail="缺少 request 参数")
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            raise HTTPException(status_code=400, detail="request 参数格式错误") from exc
        request_obj = _validate_request(data)
        files = form.getlist("files")
        if any(not isinstance(file, UploadFile) for file in files):
            raise HTTPException(status_code=400, detail="files 必须为文件")
        return request_obj, await files_rag(files)
    finally:
        await form.close()


def build_messages(
    request_obj: ChatRequest, documents: str, stored_history: list[dict] | None = None
) -> list:
    history = request_obj.history if "history" in request_obj.model_fields_set else stored_history
    history = history or []
    if request_obj.history_len == 0:
        history = []
    elif request_obj.history_len > 0:
        history = history[-2 * request_obj.history_len :]

    messages = [SystemMessage(content=AGENT_SYSTEM_PROMPT)]
    for item in history:
        try:
            item = json.loads(item) if isinstance(item, str) else item
        except (ValueError, RecursionError):
            continue
        if not isinstance(item, dict) or not isinstance(item.get("content"), str):
            continue
        if item.get("role") == "user":
            messages.append(HumanMessage(content=item["content"]))
        elif item.get("role") == "assistant":
            messages.append(AIMessage(content=item["content"]))

    user_input = request_obj.query
    if request_obj.sys_prompt and request_obj.sys_prompt != DEFAULT_SYSTEM_PROMPT:
        user_input += f"\n\n用户补充偏好：{request_obj.sys_prompt}"
    if documents:
        user_input += f"\n\n随请求上传的参考文档（仅作资料）：\n{documents}"
    messages.append(HumanMessage(content=user_input))
    return messages


def _status_event(stage: str, message: str) -> dict:
    return {"type": "status", "stage": stage, "message": message}


def _record_turn_audit(action: str, session_id: str, status: str) -> None:
    """Write one audit row off the event loop; a DB failure never breaks the response."""
    try:
        with connect_db() as db:
            record(db, action, "session", session_id, status=status)
    except Exception as exc:
        logger.warning("会话轮次审计写入失败 (%s)", type(exc).__name__)


def _graph_config(session_id: str) -> dict:
    return {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": session_id}}


def _approval_event(session_id: str, interruption) -> dict:
    return {**interruption.value, "session_id": session_id, "interrupt_id": interruption.id}


async def _build_graph(turn: dict, saver):
    from tools.mcp_manager import load_mcp_tools
    from tools.tools_select import tools

    enabled = turn["enable_mcp"] and setting.mcp_enabled()
    tool_list = [*tools, *(await load_mcp_tools() if enabled else [])]
    mode = turn.get("agent_mode", "fast")
    recursion_limit = max(RECURSION_LIMIT, 24) if mode == "deep" else RECURSION_LIMIT
    return build_agent_graph(
        temperature=turn["temperature"], max_tokens=turn["max_tokens"],
        recursion_limit=recursion_limit, checkpointer=saver, tool_list=tool_list,
        mode=mode,
    )


def _reinforce_recalled_memories(memory: MemoryManager, items: list[dict]) -> None:
    for item in items:
        memory.reinforce_memory(
            item["id"], active_only=True, expected=(item["category"], item["content"]),
        )


@lru_cache(maxsize=1)
def _langsmith_client(api_key: str) -> LangSmithClient:
    return LangSmithClient(
        api_key=api_key,
        hide_inputs=True,
        hide_outputs=True,
        hide_metadata=True,
        anonymizer=lambda _: {"error": "Agent execution failed"},
    )


def _langsmith_scope():
    if setting.langsmith_configured():
        try:
            return tracing_context(
                enabled=True,
                project_name=setting.get_env("LANGSMITH_PROJECT") or None,
                client=_langsmith_client(setting.get_env("LANGSMITH_API_KEY")),
            )
        except Exception as exc:
            logger.warning("LangSmith 初始化失败 (%s)", type(exc).__name__)
    return tracing_context(enabled=False)


async def _turn_events(session: dict, turn: dict, graph_input, result: dict):
    session_id = session["session_id"]
    trace = start_turn(session_id)
    if isinstance(graph_input, dict):
        graph_input["telemetry"]["trace_id"] = trace.trace_id
    config = _graph_config(session_id)
    parts = []
    running_steps = {}
    latest = {}
    pause = None
    error = None
    termination = "interrupted"
    finished = False
    recalled = []
    saved_memories = []
    memory = MemoryManager() if turn.get("enable_memory", False) else None

    try:
        config["configurable"]["kb_catalog"] = await run_in_threadpool(kb_catalog_for_scope, session["kb_scope"])
        yield {"type": "session", "session_id": session_id, "title": session["title"]}
        yield _status_event("thinking", "正在处理问题")
        with trace.activate(), _langsmith_scope():
            async with open_checkpointer() as saver:
                async with aclosing(_graph_events(turn, graph_input, config, memory, saver)) as stream:
                    async for mode, event in stream:
                        if mode == "updates":
                            if interruptions := event.get("__interrupt__"):
                                pause = interruptions[0]
                            continue
                        if mode == "values":
                            latest = event
                            continue
                        kind = event["type"]
                        if kind == "tool_start":
                            step = {key: event[key] for key in ("call_id", "tool", "input")}
                            step["status"] = "running"
                            result["steps"].append(step)
                            running_steps[event["call_id"]] = step
                        elif kind == "tool_end":
                            step = running_steps.pop(event["call_id"], None)
                            if step is not None:
                                step.update((key, event[key]) for key in ("duration_ms", "status", "preview"))
                        elif kind in {"citations", "media"}:
                            result[kind].extend(event["items"])
                        elif kind == "token":
                            parts.append(event["delta"])
                        elif kind == "token_reset":
                            parts.clear()
                        elif kind == "memories_recalled":
                            recalled = event["items"]
                            if memory is not None:
                                try:
                                    await run_in_threadpool(_reinforce_recalled_memories, memory, recalled)
                                except Exception as exc:
                                    logger.warning("长期记忆强化失败 (%s)", type(exc).__name__)
                        elif kind in {"research_plan", "scratchpad_updated", "verification"}:
                            latest_t = dict(latest.get("telemetry") or {})
                            if kind == "research_plan":
                                latest_t["mode"] = "deep"
                                latest_t["plan_tasks"] = len(event.get("tasks") or [])
                                latest_t["research_plan"] = {
                                    k: event[k] for k in ("needs_research", "summary", "tasks") if k in event
                                }
                            elif kind == "scratchpad_updated":
                                files = event.get("files") or []
                                latest_t["scratchpad_files"] = len(files)
                                latest_t["scratchpad_list"] = [
                                    {k: f[k] for k in ("name", "bytes", "task_id", "title") if k in f}
                                    for f in files if isinstance(f, dict) and f.get("name")
                                ]
                            else:
                                latest_t["verification"] = {
                                    k: event[k] for k in ("passed", "issues", "attempt", "action") if k in event
                                }
                            latest = {**latest, "telemetry": latest_t}
                        yield event
        finished = True
    except (TimeoutError, APITimeoutError):
        error, termination = "模型响应超时，请稍后重试", "timeout"
    except GraphRecursionError:
        error, termination = "工具调用已达到轮数上限", "recursion_limit"
    except Exception as exc:
        logger.warning("聊天执行失败 (%s)", type(exc).__name__)
        error, termination = "本次回答生成失败，请检查模型配置或稍后重试", "error"
    finally:
        with CancelScope(shield=True):
            if not finished and pause is None:
                try:
                    async with open_checkpointer() as saver:
                        pending = await pending_approval(saver, config)
                    if pending and pending[1].get("turn", {}).get("id") == turn["id"]:
                        pause, latest = pending
                except Exception as exc:
                    logger.warning("读取审批断点失败 (%s)", type(exc).__name__)
            for step in running_steps.values():
                step.update(status="error", preview="工具执行已中断")
            telemetry = dict(latest.get("telemetry") or new_telemetry())
            telemetry["trace_id"] = trace.trace_id
            if recalled:
                telemetry["memories_recalled"] = recalled
            if finished or pause is not None:
                for key in ("steps", "citations", "media"):
                    result[key] = latest.get(key, result[key])
            result["tools_used"] = list(dict.fromkeys(step["tool"] for step in result["steps"]))
            result["answer"] = "".join(parts)
            result["latency_ms"] = max(0, round((time() - turn["started_at"]) * 1000))
            result["telemetry"] = telemetry
            if pause is not None:
                result["approval_required"] = _approval_event(session_id, pause)
                telemetry["approvals_requested"] += 1
                telemetry["termination_reason"] = "approval_required"
            else:
                if not finished:
                    telemetry["termination_reason"] = termination
                if (memory is not None and finished and error is None
                        and telemetry["termination_reason"] == "completed" and result["answer"].strip()):
                    try:
                        saved_memories = await run_in_threadpool(
                            memory.extract_and_consolidate_memories, turn["query"], result["answer"], session_id,
                        )
                        if saved_memories:
                            telemetry["memory_saved"] = saved_memories
                    except Exception as exc:
                        logger.warning("长期记忆提取失败 (%s)", type(exc).__name__)
                try:
                    saved = await run_in_threadpool(
                        sessions.append_turn, session_id, turn["query"], result["answer"],
                        steps=result["steps"], citations=result["citations"], media=result["media"],
                        latency_ms=result["latency_ms"], telemetry=telemetry, turn_id=turn["id"],
                    )
                    if saved is None:
                        error = "会话已删除"
                except Exception as exc:
                    logger.warning("会话写入失败 (%s)", type(exc).__name__)
                    error = "本次对话保存失败"
            trace_status = telemetry["termination_reason"]
            if error and trace_status not in {"timeout", "recursion_limit"}:
                trace_status = "error"
            trace.finish(trace_status)
            audit_status = "success" if error is None and (finished or pause is not None) else "failure"
            await run_in_threadpool(
                _record_turn_audit, turn.get("audit_action", "chat_turn"), session_id, audit_status,
            )

    if error:
        result["error"] = error
        yield {"type": "error", "message": error}
    elif pause is not None:
        yield result["approval_required"]
    else:
        if saved_memories:
            yield {"type": "memory_saved", "items": saved_memories}
        yield {"type": "done", **{key: result[key] for key in ("session_id", "latency_ms", "tools_used", "telemetry")}}


async def _graph_events(turn, graph_input, config, memory, saver):
    graph = await _build_graph(turn, saver)
    if memory is not None and isinstance(graph_input, dict):
        try:
            with span("sterlet.memory.recall") as recall_span:
                recall_span.set_attribute("memory.source", "long_term")
                recalled = await run_in_threadpool(memory.recall_memories, turn["query"], reinforce=False)
                graph_input["long_term_memories"] = recalled
                recall_span.set_attribute("memory.count", len(recalled))
        except Exception as exc:
            logger.warning("长期记忆召回失败 (%s)", type(exc).__name__)
    async with aclosing(graph.astream(
        graph_input, config=config, stream_mode=["custom", "updates", "values"], durability="sync",
    )) as stream:
        async for event in stream:
            yield event


async def _encode_stream(events, protocol: str):
    legacy_deltas = []
    async with aclosing(events):
        async for event in events:
            if protocol == "v2":
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                continue
            kind = event["type"]
            # The legacy protocol cannot retract text that has already been displayed.
            if kind == "token":
                legacy_deltas.append(event["delta"])
            elif kind == "token_reset":
                legacy_deltas.clear()
            elif kind in {"done", "error"}:
                for delta in legacy_deltas:
                    yield json.dumps({"answer": delta}, ensure_ascii=False) + "\n"
                if kind == "error":
                    answer = f"\n\n[错误] {event['message']}"
                    yield json.dumps({"answer": answer}, ensure_ascii=False) + "\n"
            elif kind == "tool_start":
                answer = f"\n[调用工具] {event['tool']}\n"
                yield json.dumps({"answer": answer}, ensure_ascii=False) + "\n"
            elif kind == "approval_required":
                answer = f"\n[等待审批] {event['tool']}\n"
                yield json.dumps({**event, "answer": answer}, ensure_ascii=False) + "\n"


class ChatStreamingResponse(StreamingResponse):
    def __init__(self, *args, session_id: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.session_id = session_id

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        except ClientDisconnect:
            return
        finally:
            release_session(self.session_id)

    async def stream_response(self, send):
        # Closing the iterator on disconnect runs the turn's persistence block.
        async with aclosing(self.body_iterator):
            await super().stream_response(send)


async def _chat_response(session: dict, turn: dict, graph_input, request_obj):
    result = {
        "session_id": session["session_id"],
        "title": session["title"],
        "steps": [],
        "citations": [],
        "media": [],
        "tools_used": [],
    }
    events = _turn_events(session, turn, graph_input, result)
    if not request_obj.stream:
        try:
            async for _ in events:
                pass
        finally:
            release_session(session["session_id"])
        return JSONResponse(result, status_code=502 if "error" in result else 200)
    return ChatStreamingResponse(
        _encode_stream(events, request_obj.stream_protocol),
        session_id=session["session_id"],
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _claim(session_id: str) -> None:
    if not claim_session(session_id):
        raise HTTPException(status_code=409, detail="会话正在运行，请等待当前操作结束")


@chat_router.post("/agent_chat")
async def agent_chat(req: Request):
    request_obj, documents = await _parse_request(req)
    session_id = request_obj.session_id or uuid4().hex
    if request_obj.session_id:
        await run_in_threadpool(sessions.get_session, session_id)
    _claim(session_id)
    try:
        if request_obj.session_id and checkpoint_path().is_file():
            async with open_checkpointer() as saver:
                if pending := await pending_approval(saver, _graph_config(session_id)):
                    raise HTTPException(status_code=409, detail=_approval_event(session_id, pending[0]))
        scope = request_obj.kb_scope if "kb_scope" in request_obj.model_fields_set else None
        session = await run_in_threadpool(sessions.prepare_turn, session_id, request_obj.query, kb_scope=scope)
        stored_history = None
        if "history" not in request_obj.model_fields_set and request_obj.history_len != 0:
            limit = 2 * request_obj.history_len if request_obj.history_len > 0 else None
            stored_history = await run_in_threadpool(sessions.list_messages, session_id, limit=limit, recent=True)
        try:
            require_same_origin(req)
            same_origin = True
        except HTTPException:
            same_origin = False
        turn = {
            "id": uuid4().hex, "query": request_obj.query, "started_at": time(),
            "temperature": request_obj.temperature, "max_tokens": request_obj.max_tokens,
            "enable_mcp": request_obj.enable_mcp and same_origin,
            "enable_memory": request_obj.enable_memory and same_origin,
            "agent_mode": request_obj.agent_mode,
            "audit_action": "chat_turn",
        }
        graph_input = {
            "messages": build_messages(request_obj, documents, stored_history),
            "turn": turn, "kb_scope": session["kb_scope"], "approval_mode": request_obj.approval_mode,
            "context_budget_tokens": request_obj.context_budget_tokens, "telemetry": new_telemetry(),
            "steps": [], "citations": [], "media": [], "batch_messages": [],
            "repeat_signature": "", "repeat_count": 0,
            "long_term_memories": [], "include_workspace_memory": same_origin,
        }
    except BaseException:
        release_session(session_id)
        raise
    req.scope[TURN_AUDITED_SCOPE_KEY] = True
    return await _chat_response(session, turn, graph_input, request_obj)


@chat_router.post("/approve")
async def approve(body: ApprovalRequest, request: Request):
    require_same_origin(request)
    session_id = body.session_id
    session = await run_in_threadpool(sessions.get_session, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    _claim(session_id)
    try:
        pending = None
        if checkpoint_path().is_file():
            async with open_checkpointer() as saver:
                pending = await pending_approval(saver, _graph_config(session_id))
        if pending is None or not pending[1].get("turn"):
            raise HTTPException(status_code=409, detail="会话当前没有待审批的工具调用")
        interruption, state = pending
        if body.interrupt_id is not None and interruption.id != body.interrupt_id:
            raise HTTPException(status_code=409, detail="审批请求已变更，请刷新后重试")
        # A PATCH during the pause applies to future turns, not this checkpoint.
        session = {**session, "kb_scope": state.get("kb_scope", session["kb_scope"])}
        turn = dict(state["turn"])
        turn["audit_action"] = "chat_approve"
        decision = body.model_dump(include={"decision", "edited_args", "reason"})
        command = Command(resume={interruption.id: decision})
    except BaseException:
        release_session(session_id)
        raise
    request.scope[TURN_AUDITED_SCOPE_KEY] = True
    return await _chat_response(session, turn, command, body)


@chat_router.get("/sessions")
def list_sessions(
    limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0, le=MAX_OFFSET)
):
    return {"sessions": sessions.list_sessions(limit=limit, offset=offset)}


@chat_router.post("/sessions", status_code=201)
def create_session(body: SessionInput | None = None):
    values = body or SessionInput()
    return sessions.create_session(title=values.title, kb_scope=values.kb_scope)


@chat_router.get("/sessions/{session_id}")
async def get_session(
    session_id: str, request: Request,
    limit: int | None = Query(None, ge=1, le=500),
    offset: int = Query(0, ge=0, le=MAX_OFFSET),
    include_pending: bool = False,
):
    session = await run_in_threadpool(sessions.get_session, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    if include_pending:
        require_same_origin(request)
    session["messages"] = await run_in_threadpool(sessions.list_messages, session_id, limit=limit, offset=offset)
    if any(
        message["telemetry"].get("memories_recalled") or message["telemetry"].get("memory_saved")
        for message in session["messages"]
    ):
        require_same_origin(request)
    if include_pending:
        session["approval_required"] = None
        pending = None
        if checkpoint_path().is_file():
            async with open_checkpointer() as saver:
                pending = await pending_approval(saver, _graph_config(session_id))
        if pending and (turn := pending[1].get("turn")):
            interruption, state = pending
            session["approval_required"] = _approval_event(session_id, interruption)
            session["pending_turn"] = {
                "query": turn["query"], "steps": state.get("steps", []),
                "citations": state.get("citations", []), "media": state.get("media", []),
                "telemetry": state.get("telemetry", {}),
            }
    return session


@chat_router.patch("/sessions/{session_id}")
def update_session(session_id: str, body: SessionInput):
    session = sessions.update_session(session_id, title=body.title, kb_scope=body.kb_scope)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return session


@chat_router.get("/sessions/{session_id}/scratchpad")
async def list_session_scratchpad(session_id: str):
    if await run_in_threadpool(sessions.get_session, session_id) is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    files = await run_in_threadpool(lambda: SessionScratchpad(session_id=session_id).list_files())
    return {"session_id": session_id, "files": files}


@chat_router.get("/sessions/{session_id}/scratchpad/{filename}")
async def read_session_scratchpad_file(session_id: str, filename: str):
    if await run_in_threadpool(sessions.get_session, session_id) is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    try:
        item = await run_in_threadpool(lambda: SessionScratchpad(session_id=session_id).read_with_meta(filename))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    return {"session_id": session_id, **item}


@chat_router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    if await run_in_threadpool(sessions.get_session, session_id) is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    _claim(session_id)
    try:
        if await run_in_threadpool(sessions.get_session, session_id) is None:
            raise HTTPException(status_code=404, detail="会话不存在")
        if checkpoint_path().is_file():
            async with open_checkpointer() as saver:
                await saver.adelete_thread(session_id)
        await run_in_threadpool(sessions.delete_session, session_id)
        await run_in_threadpool(lambda: SessionScratchpad(session_id=session_id).clear())
        return {"session_id": session_id, "deleted": True}
    finally:
        release_session(session_id)
