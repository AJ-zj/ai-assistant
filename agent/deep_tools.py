"""Checkpointed tool execution node (parallel read-only + serial HITL approval) for DeepAgent."""

from __future__ import annotations

import asyncio
from time import perf_counter
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.prebuilt import ToolNode

from agent.contracts import AgentBuildSpec, ToolRegistry
from agent.deep_planner import publish_batch_evidence
from agent.harness import (
    MAX_CONSECUTIVE_CALLS,
    call_signature,
    needs_approval,
    resolve_approval,
)
from agent.plugins import extract_text, resolve_kb_scope
from agent.telemetry import current_trace_id, span
from config.kb_scope import NO_KB_SCOPE


def _repeat_call(call: dict, previous: str | None, count: int) -> tuple[str, int]:
    signature = call_signature(call)
    return signature, count + 1 if signature == previous else 1


def build_deep_tool_executor(
    *,
    spec: AgentBuildSpec,
    active_registry: ToolRegistry,
    tool_node: ToolNode,
    general_tool_node: ToolNode,
):
    """Build the `tools` node enforcing parallel read-only rules, loop guard, and HITL approvals."""
    policies = active_registry.policies()
    read_only_names = active_registry.read_only_names()

    async def execute_tool(
        state: dict[str, Any],
        config: RunnableConfig,
        call: dict,
        policy: dict | None,
        error: str = "",
    ):
        name = call["name"]
        writer = get_stream_writer()
        writer({"type": "status", "stage": "tool", "message": "正在调用工具"})
        identity = {"call_id": call["id"], "tool": name}
        writer({"type": "tool_start", **identity, "input": call["args"]})
        started = perf_counter()
        trace_tool = name if policy is not None else "unknown"
        risk = policy["risk"] if policy else "unknown"
        with span(f"sterlet.tool.{trace_tool}", tool=trace_tool, risk=risk) as tool_span:
            if error:
                result = ToolMessage(content=error, name=name, tool_call_id=call["id"], status="error")
            else:
                active_node = general_tool_node if NO_KB_SCOPE in config["configurable"]["kb_scope"] else tool_node
                single_call = state["messages"][-1].model_copy(update={"tool_calls": [call]})
                out = await active_node.ainvoke(
                    {**state, "messages": [*state["messages"][:-1], single_call]},
                    config=config,
                )
                result = out["messages"][0]
            status = "error" if result.status == "error" else "ok"
            tool_span.set_status(status)
        step = {
            **identity,
            "input": call["args"],
            "duration_ms": round((perf_counter() - started) * 1000),
            "status": status,
            "preview": extract_text(result.content)[:400],
        }
        writer({"type": "tool_end", **{k: v for k, v in step.items() if k != "input"}})
        return result, step

    async def call_tools(state: dict[str, Any], config: RunnableConfig):
        scope = resolve_kb_scope(state, config)
        scoped_config: RunnableConfig = {
            **config,
            "configurable": {
                **config.get("configurable", {}),
                "kb_scope": scope,
                "scratchpad_root": config.get("configurable", {}).get("scratchpad_root", spec.scratchpad_root),
            },
        }
        batch = state.get("batch_messages", [])
        calls = state["messages"][-1].tool_calls
        planned_tools = state["planned_tools"]
        approval_mode = state.get("approval_mode", "auto")
        telemetry = dict(state["telemetry"])
        if trace_id := current_trace_id():
            telemetry["trace_id"] = trace_id

        signature, repeat_count = state.get("repeat_signature"), state.get("repeat_count", 0)
        parallel = not batch and len(calls) > 1 and telemetry["termination_reason"] != "loop_guard"
        if parallel:
            for call in calls:
                name, policy = call["name"], planned_tools.get(call["name"])
                signature, repeat_count = _repeat_call(call, signature, repeat_count)
                if (
                    name not in read_only_names
                    or (name == "knowledge_search" and NO_KB_SCOPE in scope)
                    or policy is None or policies.get(name) != policy
                    or policy["approval_policy"] == "deny"
                    or needs_approval(approval_mode, policy)
                    or repeat_count > MAX_CONSECUTIVE_CALLS
                ):
                    parallel = False
                    break

        if parallel:
            tasks = [asyncio.create_task(execute_tool(state, scoped_config, c, planned_tools[c["name"]])) for c in calls]
            try:
                results = await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            batch, steps = [r for r, _ in results], [s for _, s in results]
            telemetry["tool_calls"] += len(results)
        else:
            call = calls[len(batch)]
            name, policy = call["name"], planned_tools.get(call["name"])
            signature, repeat_count = _repeat_call(call, state.get("repeat_signature"), state.get("repeat_count", 0))
            error = ""
            if repeat_count > MAX_CONSECUTIVE_CALLS or telemetry["termination_reason"] == "loop_guard":
                error = "重复工具调用已拦截。请根据已有结果回答，或说明缺少的依据。"
                telemetry["termination_reason"] = "loop_guard"
            elif name == "knowledge_search" and NO_KB_SCOPE in scope:
                error = "当前会话禁止检索私有知识库。"
            elif policy is None:
                error = "此工具不可用。"
            elif policy["approval_policy"] == "deny":
                error = "工具调用已被审批策略拦截。"
            else:
                if needs_approval(approval_mode, policy):
                    decision = resolve_approval(call, policy)
                    telemetry["approvals_requested"] += 1
                    if decision.get("decision") == "edit" and isinstance(decision.get("edited_args"), dict):
                        call = {**call, "args": decision["edited_args"]}
                    elif decision.get("decision") != "approve":
                        reason = str(decision.get("reason") or "用户未批准此工具调用。")
                        error = f"工具调用已被拒绝：{reason}"
                if policies.get(name) != policy:
                    error = error or "工具配置在执行前发生变更，请重新发起请求。"
            result, step = await execute_tool(state, scoped_config, call, policy, error)
            if not error:
                telemetry["tool_calls"] += 1
            batch, steps = [*batch, result], [step]

        update: dict[str, Any] = {
            "batch_messages": batch,
            "steps": [*(state.get("steps") or []), *steps],
            "repeat_signature": signature,
            "repeat_count": repeat_count,
            "telemetry": telemetry,
        }
        if len(batch) == len(calls):
            earlier = state.get("citations", [])
            updated_batch, citations, media = publish_batch_evidence(batch, len(earlier))
            update.update(
                batch_messages=[],
                messages=[*state["messages"], *updated_batch],
                citations=[*earlier, *citations],
                media=[*(state.get("media") or []), *media],
            )
        return update

    return call_tools
