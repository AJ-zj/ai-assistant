"""Policies and persistence for a single agent turn."""

import json
from collections.abc import Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Literal

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import interrupt

from agent.context_manager import DEFAULT_CONTEXT_BUDGET, estimate_tokens
from agent.telemetry import merge_usage
from config import setting
from db_server import base
from db_server.ownership import owner_file


ApprovalMode = Literal["auto", "ask_sensitive", "ask_all"]
BUILTIN_RISKS = {
    "get_time": "low",
    "knowledge_search": "low",
    "weather_check": "low",
    "web_search": "low",
    "web_fetch": "low",
    "code_interpreter": "high",
}
MAX_CONSECUTIVE_CALLS = 2
_active_sessions: set[str] = set()
_lock = Lock()


def claim_session(session_id: str) -> bool:
    with _lock:
        if session_id in _active_sessions:
            return False
        _active_sessions.add(session_id)
        return True


def release_session(session_id: str) -> None:
    with _lock:
        _active_sessions.discard(session_id)


def checkpoint_path() -> Path:
    configured = setting.get_env("CHECKPOINT_DB_PATH") or setting.CHECKPOINT_DB_PATH
    if configured == setting.DEFAULT_CHECKPOINT_DB_PATH:
        return owner_file(Path(base.DB_PATH).with_name("checkpoints.sqlite"))
    return owner_file(Path(configured))


@asynccontextmanager
async def open_checkpointer():
    path = checkpoint_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        await saver.conn.execute("PRAGMA busy_timeout = 15000")
        yield saver


async def pending_approval(saver, config):
    checkpoint = await saver.aget_tuple(config)
    if checkpoint is not None:
        for _, channel, value in checkpoint.pending_writes:
            if channel == "__interrupt__" and value:
                return value[0], checkpoint.checkpoint["channel_values"]
    return None


def harness_status() -> dict:
    return {"checkpointer": "AsyncSqliteSaver", "context_budget_tokens": DEFAULT_CONTEXT_BUDGET}


def new_telemetry() -> dict:
    return {
        "llm_calls": 0,
        "tool_calls": 0,
        "approvals_requested": 0,
        "context_compacted": False,
        "before_tokens": 0,
        "after_tokens": 0,
        "termination_reason": "completed",
    }


def add_model_usage(telemetry: dict, reply, estimated_input: int) -> dict:
    """Use the provider's counts when present, otherwise estimate this call."""
    metadata = getattr(reply, "response_metadata", None) or {}
    supplied = (getattr(reply, "usage_metadata", None), metadata.get("token_usage"))
    for counts in supplied:
        if not isinstance(counts, Mapping):
            continue
        input_tokens = counts.get("input_tokens", counts.get("prompt_tokens"))
        output_tokens = counts.get("output_tokens", counts.get("completion_tokens"))
        if not all(type(value) is int and value >= 0 for value in (input_tokens, output_tokens)):
            continue
        total_tokens = counts.get("total_tokens")
        if type(total_tokens) is not int or total_tokens < 0:
            total_tokens = input_tokens + output_tokens
        usage = {
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "total_tokens": total_tokens, "source": "provider",
        }
        break
    else:
        content = reply.content
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, default=str)
        output_tokens = estimate_tokens(content)
        if reply.tool_calls:
            output_tokens += estimate_tokens(json.dumps(reply.tool_calls, ensure_ascii=False, default=str))
        usage = {
            "input_tokens": estimated_input, "output_tokens": output_tokens,
            "total_tokens": estimated_input + output_tokens, "source": "estimated",
        }
    telemetry["usage"] = merge_usage(telemetry.get("usage"), usage)
    return usage


def tool_policy(tool) -> dict:
    metadata = tool.metadata or {}
    return {
        "risk": BUILTIN_RISKS.get(tool.name, metadata.get("risk", "medium")),
        "approval_policy": metadata.get("approval_policy", "auto"),
        "approval_identity": metadata.get("approval_identity"),
    }


def needs_approval(mode: ApprovalMode, policy: dict) -> bool:
    return policy["approval_policy"] == "ask" or mode == "ask_all" or (
        mode == "ask_sensitive" and policy["risk"] == "high"
    )


def resolve_approval(call: dict, policy: dict) -> dict:
    reason = "工具已配置为逐次审批" if policy["approval_policy"] == "ask" else "当前会话需要确认此工具调用"
    response = interrupt({
        "type": "approval_required",
        "call_id": call["id"],
        "tool": call["name"],
        "risk": policy["risk"],
        "args": call["args"],
        "reason": reason,
    })
    return response if isinstance(response, dict) else {}


def call_signature(call: dict) -> str:
    return json.dumps([call["name"], call["args"]], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
