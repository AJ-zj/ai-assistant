"""LangGraph fast agent runtime and backward-compatible facade over AgentAssembler."""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from time import perf_counter
from typing import Any, NotRequired, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from agent.assembler import DEFAULT_ASSEMBLER, AgentAssembler
from agent.contracts import (
    AgentBuildSpec,
    AgentMode,
    ContextProvider,
    Guardrail,
    ToolRegistry,
)
from agent.harness import (
    MAX_CONSECUTIVE_CALLS,
    ApprovalMode,
    add_model_usage,
    call_signature,
    needs_approval,
    new_telemetry,
    resolve_approval,
)
from agent.plugins import (
    GROUNDING_CORRECTION,
    KB_CLAIM_PATTERN,
    extract_text as _text,
    has_entity_substitution as _has_entity_substitution,
    missing_query_entities as _missing_query_entities,
    resolve_kb_scope as _kb_scope,
    strip_invalid_citation_marks as _strip_invalid_citation_marks,
    verify_draft_with_guardrails,
)
from agent.telemetry import current_trace_id, span
from config.kb_scope import NO_KB_SCOPE

logger = logging.getLogger(__name__)

__all__ = [
    "AgentState",
    "GROUNDING_CORRECTION",
    "KB_CLAIM_PATTERN",
    "_has_entity_substitution",
    "_missing_query_entities",
    "_strip_invalid_citation_marks",
    "build_agent_graph",
    "build_fast_agent_graph",
]


class AgentState(TypedDict):
    messages: list
    kb_scope: NotRequired[list[str]]
    kb_catalog: NotRequired[list[dict]]
    approval_mode: NotRequired[ApprovalMode]
    context_budget_tokens: NotRequired[int]
    long_term_memories: NotRequired[list[dict]]
    include_workspace_memory: NotRequired[bool]
    telemetry: NotRequired[dict]
    turn: NotRequired[dict]
    steps: NotRequired[list[dict]]
    citations: NotRequired[list[dict]]
    media: NotRequired[list[dict]]
    batch_messages: NotRequired[list[ToolMessage]]
    planned_tools: NotRequired[dict]
    repeat_signature: NotRequired[str]
    repeat_count: NotRequired[int]


def _repeat_call(call: dict, previous: str | None, count: int) -> tuple[str, int]:
    signature = call_signature(call)
    return signature, count + 1 if signature == previous else 1


def _publish_evidence(messages: list[ToolMessage], start_index: int) -> tuple[list[ToolMessage], list, list]:
    writer = get_stream_writer()
    updated_messages, citations, media = [], [], []
    for message in messages:
        if not isinstance(message.artifact, dict) or message.status == "error":
            updated_messages.append(message)
            continue
        items = []
        index_map = {}
        for item in message.artifact.get("citations", []):
            index = start_index + len(citations) + len(items) + 1
            index_map[str(item.get("index", len(items) + 1))] = str(index)
            items.append({**item, "index": index})
        if items:
            # Only relabel source headers on a copy, keeping excerpts verbatim.
            content = re.sub(
                r"(?m)^\[(\d+)\](?=\s)",
                lambda match: f"[{index_map.get(match[1], match[1])}]",
                _text(message.content),
            )
            message = message.model_copy(update={
                "content": content,
                "artifact": {**message.artifact, "citations": items},
            })
            citations.extend(items)
        media.extend(message.artifact.get("media", []))
        updated_messages.append(message)
    if citations:
        writer({"type": "citations", "items": citations})
    if media:
        writer({"type": "media", "items": media})
    return updated_messages, citations, media


def build_fast_agent_graph(
    *,
    spec: AgentBuildSpec,
    model: Any,
    model_name: str,
    registry: ToolRegistry,
    context_provider: ContextProvider,
    guardrails: list[Guardrail],
):
    """Build the low-latency `agent <-> tools` LangGraph loop from injected plugins."""
    tools = registry.tools()
    policies = registry.policies()
    read_only_tools = registry.read_only_names()
    bound_model = model.bind_tools(tools) if tools else model
    tool_node = ToolNode(tools, handle_tool_errors="工具执行失败。")

    general_tools = registry.filtered(exclude=("knowledge_search",)).tools()
    if general_tools == tools:
        general_model, general_tool_node = bound_model, tool_node
    else:
        general_model = model.bind_tools(general_tools) if general_tools else model
        general_tool_node = ToolNode(general_tools, handle_tool_errors="工具执行失败。")

    async def call_model(state: AgentState, config: RunnableConfig):
        telemetry = dict(state.get("telemetry") or new_telemetry())
        if trace_id := current_trace_id():
            telemetry["trace_id"] = trace_id
        guarded = telemetry["termination_reason"] == "loop_guard"
        extra_reminders = (
            ("重复工具调用已被阻止。根据已有信息直接回答，必要时说明缺少哪些依据。",)
            if guarded else ()
        )
        ctx = await context_provider.prepare(
            state,
            config,
            base_instructions=spec.system_prompt,
            workspace_memory_path=spec.workspace_memory_path,
            keep_recent_messages=spec.keep_recent_messages,
            extra_reminders=extra_reminders,
        )
        active_tools = general_tools if ctx.general_only else tools
        active_model = model if guarded else (general_model if ctx.general_only else bound_model)

        writer = get_stream_writer()
        if ctx.included_memory_ids and not telemetry["llm_calls"]:
            memories = state.get("long_term_memories") or []
            recalled = [item for item in memories if item.get("id") in ctx.included_memory_ids]
            telemetry["memories_recalled"] = recalled
            writer({"type": "memories_recalled", "items": recalled})
        telemetry["llm_calls"] += 1
        telemetry["before_tokens"] = max(telemetry["before_tokens"], ctx.compaction["before_tokens"])
        telemetry["after_tokens"] = ctx.compaction["after_tokens"]
        if ctx.compaction["compacted"]:
            telemetry["context_compacted"] = True
            telemetry["context_compaction"] = ctx.compaction
            writer({"type": "context_compacted", **ctx.compaction})

        async def run_model(model_messages: list):
            reply = None
            saw_tool_calls = emitted_any = False
            if hasattr(active_model, "astream"):
                async for chunk in active_model.astream(model_messages):
                    if not saw_tool_calls and (getattr(chunk, "tool_call_chunks", None) or chunk.tool_calls):
                        saw_tool_calls = True
                        if emitted_any:
                            writer({"type": "token_reset"})
                    if not saw_tool_calls and (delta := _text(chunk.content)):
                        if not emitted_any:
                            writer({"type": "status", "stage": "answering", "message": "正在输出回答"})
                            emitted_any = True
                        writer({"type": "token", "delta": delta, "answer": delta})
                    reply = chunk if reply is None else reply + chunk
            else:
                reply = await active_model.ainvoke(model_messages)
                if not reply.tool_calls and (delta := _text(reply.content)):
                    writer({"type": "status", "stage": "answering", "message": "正在输出回答"})
                    writer({"type": "token", "delta": delta, "answer": delta})
                    emitted_any = True
            return reply, emitted_any

        with span("sterlet.llm", model=model_name) as llm_span:
            # Guardrail A: retry once when provider returns an empty reply.
            for empty_attempt in range(2):
                reply, emitted_any = await run_model(ctx.messages)
                if reply is not None and (_text(reply.content) or reply.tool_calls):
                    break
                logger.warning(
                    "Empty streamed reply (model=%s, llm_calls=%s, attempt=%s)",
                    model_name, telemetry["llm_calls"], empty_attempt + 1,
                )
                if not empty_attempt:
                    if reply is not None:
                        add_model_usage(telemetry, reply, ctx.compaction["after_tokens"])
                    telemetry["llm_calls"] += 1
            if reply is None:
                reply = AIMessage(content="")
            usage = add_model_usage(telemetry, reply, ctx.compaction["after_tokens"])
            for key, value in usage.items():
                llm_span.set_attribute("usage_source" if key == "source" else key, value)

        valid_indices = {str(c["index"]) for c in state.get("citations", []) if c.get("index") is not None}
        executed_tools = {step["tool"] for step in state.get("steps", [])}
        has_kb_docs = (
            not ctx.general_only
            and any(kb.get("doc_count", 0) > 0 for kb in (ctx.visible_kbs or []))
            and "knowledge_search" in {tool.name for tool in active_tools}
        )
        answer_text = _text(reply.content)
        cleaned = _strip_invalid_citation_marks(answer_text, valid_indices)

        async def run_guard_correction(prompt_text: str):
            nonlocal reply, emitted_any, answer_text, cleaned
            if emitted_any:
                writer({"type": "token_reset"})
            telemetry["llm_calls"] += 1
            with span("sterlet.llm", model=model_name) as correction_span:
                reply, emitted_any = await run_model([*ctx.messages, HumanMessage(content=prompt_text)])
                if reply is not None:
                    correction_usage = add_model_usage(telemetry, reply, ctx.compaction["after_tokens"])
                    for key, value in correction_usage.items():
                        correction_span.set_attribute("usage_source" if key == "source" else key, value)
            if reply is None:
                reply = AIMessage(content="")
            answer_text = _text(reply.content)
            cleaned = _strip_invalid_citation_marks(answer_text, valid_indices)

        # Delegate Guardrails B/C (grounding & entity substitution) to injected plugins.
        if not reply.tool_calls and not guarded:
            for guard in guardrails:
                if reply.tool_calls or telemetry.get(guard.name):
                    continue
                verdict = verify_draft_with_guardrails(
                    [guard],
                    answer_text=answer_text,
                    valid_indices=valid_indices,
                    executed_tools=executed_tools,
                    has_kb_docs=has_kb_docs,
                    missing_entities=ctx.missing_entities,
                    turn_kb_citations=ctx.turn_kb_citations,
                    telemetry=telemetry,
                    evidence_text=ctx.evidence_text,
                )[0]
                if not verdict.passed and verdict.correction_prompt:
                    telemetry[guard.name] = True
                    await run_guard_correction(verdict.correction_prompt)

        if not reply.tool_calls and cleaned != answer_text:
            if emitted_any:
                writer({"type": "token_reset"})
            reply = AIMessage(content=cleaned)
            writer({"type": "status", "stage": "answering", "message": "正在输出回答"})
            writer({"type": "token", "delta": cleaned, "answer": cleaned})
        if guarded and reply.tool_calls:
            answer = "重复工具调用已停止，无法继续核实所需信息。"
            writer({"type": "status", "stage": "answering", "message": "正在输出回答"})
            writer({"type": "token", "delta": answer, "answer": answer})
            reply = AIMessage(content=answer)
        if reply.tool_calls:
            calls = [
                {**call, "id": call.get("id") or f"call-{telemetry['llm_calls']}-{index}"}
                for index, call in enumerate(reply.tool_calls)
            ]
            reply = reply.model_copy(update={"tool_calls": calls})
        return {
            "messages": [*state["messages"], reply],
            "telemetry": telemetry,
            "planned_tools": {call["name"]: policies.get(call["name"]) for call in reply.tool_calls},
        }

    async def execute_tool(
        state: AgentState, config: RunnableConfig, call: dict, policy: dict | None, error: str = "",
    ) -> tuple[ToolMessage, dict]:
        name = call["name"]
        writer = get_stream_writer()
        writer({"type": "status", "stage": "tool", "message": "正在调用工具"})
        identity = {"call_id": call["id"], "tool": name}
        writer({"type": "tool_start", **identity, "input": call["args"]})
        started = perf_counter()
        trace_tool = name if policy is not None else "unknown"
        risk = policy["risk"] if policy is not None else "unknown"
        with span(f"sterlet.tool.{trace_tool}", tool=trace_tool, risk=risk) as tool_span:
            if error:
                result = ToolMessage(content=error, name=name, tool_call_id=call["id"], status="error")
            else:
                scope = config["configurable"]["kb_scope"]
                active_tool_node = general_tool_node if NO_KB_SCOPE in scope else tool_node
                message = state["messages"][-1]
                single_call = message.model_copy(update={"tool_calls": [call]})
                output = await active_tool_node.ainvoke(
                    {**state, "messages": [*state["messages"][:-1], single_call]}, config=config,
                )
                result = output["messages"][0]
            status = "error" if result.status == "error" else "ok"
            tool_span.set_status(status)
        step = {
            **identity, "input": call["args"],
            "duration_ms": round((perf_counter() - started) * 1000),
            "status": status,
            "preview": _text(result.content)[:400],
        }
        writer({"type": "tool_end", **{key: val for key, val in step.items() if key != "input"}})
        return result, step

    async def call_tools(state: AgentState, config: RunnableConfig):
        scope = _kb_scope(state, config)
        scoped_config = {
            **config,
            "configurable": {**config.get("configurable", {}), "kb_scope": scope},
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
                name = call["name"]
                policy = planned_tools.get(name)
                signature, repeat_count = _repeat_call(call, signature, repeat_count)
                if (
                    name not in read_only_tools or (name == "knowledge_search" and NO_KB_SCOPE in scope)
                    or policy is None or policies.get(name) != policy or policy["approval_policy"] == "deny"
                    or needs_approval(approval_mode, policy) or repeat_count > MAX_CONSECUTIVE_CALLS
                ):
                    parallel = False
                    break

        if parallel:
            tasks = [
                asyncio.create_task(execute_tool(state, scoped_config, call, planned_tools[call["name"]]))
                for call in calls
            ]
            try:
                results = await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            batch = [result for result, _ in results]
            steps = [step for _, step in results]
            telemetry["tool_calls"] += len(results)
        else:
            call = calls[len(batch)]
            name = call["name"]
            signature, repeat_count = _repeat_call(call, state.get("repeat_signature"), state.get("repeat_count", 0))
            policy = planned_tools.get(name)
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
            batch = [*batch, result]
            steps = [step]

        update = {
            "batch_messages": batch,
            "steps": [*state.get("steps", []), *steps],
            "repeat_signature": signature,
            "repeat_count": repeat_count,
            "telemetry": telemetry,
        }
        if len(batch) == len(calls):
            earlier = state.get("citations", [])
            updated_batch, citations, media = _publish_evidence(batch, len(earlier))
            update.update(
                batch_messages=[],
                messages=[*state["messages"], *updated_batch],
                citations=[*earlier, *citations],
                media=[*state.get("media", []), *media],
            )
        return update

    def after_model(state: AgentState):
        return "tools" if state["messages"][-1].tool_calls else END

    def after_tool(state: AgentState):
        return "tools" if state["batch_messages"] else "agent"

    builder = StateGraph(AgentState)
    builder.add_node("agent", call_model)
    builder.add_node("tools", call_tools)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", after_model)
    builder.add_conditional_edges("tools", after_tool)
    return builder.compile(checkpointer=spec.checkpointer).with_config({"recursion_limit": spec.recursion_limit})


def build_agent_graph(
    model=None,
    tool_list: list[BaseTool] | None = None,
    system_prompt: str = "",
    temperature: float = 0.5,
    max_tokens: int = 1024,
    recursion_limit: int = 12,
    checkpointer=None,
    workspace_memory_path=None,
    keep_recent_messages: int = 4,
    *,
    mode: AgentMode = "fast",
    registry: ToolRegistry | None = None,
    scratchpad_root: str | Path | None = None,
    verifier_enabled: bool = True,
    max_verify_attempts: int = 1,
    max_plan_tasks: int = 4,
    assembler: AgentAssembler | None = None,
):
    """Backward-compatible facade delegating assembly to the single Composition Root."""
    spec = AgentBuildSpec(
        mode=mode,
        model=model,
        tool_list=tool_list,
        registry=registry,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        recursion_limit=recursion_limit,
        checkpointer=checkpointer,
        workspace_memory_path=workspace_memory_path,
        keep_recent_messages=keep_recent_messages,
        scratchpad_root=scratchpad_root,
        verifier_enabled=verifier_enabled,
        max_verify_attempts=max_verify_attempts,
        max_plan_tasks=max_plan_tasks,
    )
    return (assembler or DEFAULT_ASSEMBLER).assemble(spec)
