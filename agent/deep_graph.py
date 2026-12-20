"""LangGraph DeepAgent runtime (`mode="deep"`).

Topology:
    START -> planner -> (Send parallel research_worker subgraphs) -> aggregate
          -> synthesizer <-> tools (HITL interrupt & loop guard)
          -> verifier -> (retry synthesizer at most once) -> END

Planning/dedup live in `agent.deep_planner`; isolated workers live in `agent.deep_worker`.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, NotRequired, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Send

from agent.contracts import AgentBuildSpec, ContextProvider, Guardrail, ToolRegistry
from agent.deep_planner import (
    PLANNER_PROMPT,
    ResearchPlan,
    ResearchTask,
    dedupe_and_renumber,
    generate_research_plan,
    renumber_text_marks,
    sanitize_plan_tasks,
)
from agent.deep_tools import build_deep_tool_executor
from agent.deep_worker import (
    WORKER_SUMMARIZE_PROMPT,
    ResearchWorkerOutput,
    ResearchWorkerState,
    build_worker_subgraph,
)
from agent.harness import ApprovalMode, add_model_usage, new_telemetry
from agent.plugins import (
    current_turn_kb,
    extract_text,
    missing_entities_in_evidence,
    resolve_kb_scope,
    strip_invalid_citation_marks,
    turn_evidence_text,
    verify_draft_with_guardrails,
)
from agent.scratchpad import SessionScratchpad, build_scratchpad_tools
from agent.telemetry import current_trace_id, merge_usage, span
from config.kb_scope import NO_KB_SCOPE

__all__ = [
    "DeepAgentState",
    "PLANNER_PROMPT",
    "ResearchPlan",
    "ResearchTask",
    "ResearchWorkerOutput",
    "ResearchWorkerState",
    "WORKER_SUMMARIZE_PROMPT",
    "build_deep_agent_graph",
]


class DeepAgentState(TypedDict):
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
    mode: NotRequired[str]
    plan: NotRequired[dict]
    research_findings: NotRequired[Annotated[list[dict], operator.add]]
    research_citations: NotRequired[Annotated[list[dict], operator.add]]
    research_steps: NotRequired[Annotated[list[dict], operator.add]]
    scratchpad_files: NotRequired[Annotated[list[dict], operator.add]]
    worker_metrics: NotRequired[Annotated[list[dict], operator.add]]
    aggregated_summary: NotRequired[str]
    verification: NotRequired[dict]
    verification_feedback: NotRequired[str]
    verify_attempts: NotRequired[int]
    draft_answer: NotRequired[str]
    draft_emitted: NotRequired[bool]


def _turn_evidence_and_entities(state: DeepAgentState) -> tuple[bool, list[str], str]:
    turn_user_text, turn_kb_messages = current_turn_kb(state["messages"])
    last_human = max((i for i, m in enumerate(state["messages"]) if isinstance(m, HumanMessage)), default=-1)
    extra_calc = (
        [
            m for m in state["messages"][last_human + 1:]
            if isinstance(m, ToolMessage) and m.name == "code_interpreter" and m.status != "error"
        ]
        if last_human >= 0 else []
    )
    worker_citations = state.get("research_citations") or []
    turn_citations = [
        *worker_citations,
        *(c for msg in turn_kb_messages if msg.status != "error" for c in (msg.artifact or {}).get("citations", [])),
    ]
    if not turn_citations:
        return False, [], ""
    parts = [
        turn_evidence_text(turn_kb_messages, extra_calc),
        *(
            f"{c.get('source', '')} {c.get('content') or c.get('snippet') or c.get('page_content') or ''}"
            for c in worker_citations
        ),
    ]
    evidence = "\n".join(part for part in parts if part)
    return True, missing_entities_in_evidence(turn_user_text, evidence), evidence


def build_deep_agent_graph(
    *,
    spec: AgentBuildSpec,
    model: Any,
    model_name: str,
    registry: ToolRegistry,
    context_provider: ContextProvider,
    guardrails: list[Guardrail],
):
    """Assemble the LangGraph DeepAgent state machine using injected plugins."""
    scratchpad_tools = build_scratchpad_tools(spec.scratchpad_root)
    active_registry = registry.with_extra(scratchpad_tools)
    all_tools = active_registry.tools()
    policies = active_registry.policies()
    bound_model = model.bind_tools(all_tools) if all_tools else model
    tool_node = ToolNode(all_tools, handle_tool_errors="工具执行失败。")

    general_tools = active_registry.filtered(exclude=("knowledge_search",)).tools()
    general_model = model.bind_tools(general_tools) if general_tools else model
    general_tool_node = ToolNode(general_tools, handle_tool_errors="工具执行失败。")
    worker_graph = build_worker_subgraph(model, registry.read_only_only())
    call_tools = build_deep_tool_executor(
        spec=spec,
        active_registry=active_registry,
        tool_node=tool_node,
        general_tool_node=general_tool_node,
    )

    async def planner_node(state: DeepAgentState, config: RunnableConfig):
        writer = get_stream_writer()
        telemetry = dict(state.get("telemetry") or new_telemetry())
        if trace_id := current_trace_id():
            telemetry["trace_id"] = trace_id
        writer({"type": "status", "stage": "planning", "message": "正在拆解研究计划"})
        ctx = await context_provider.prepare(
            state, config, base_instructions=spec.system_prompt,
            workspace_memory_path=spec.workspace_memory_path, keep_recent_messages=spec.keep_recent_messages,
        )
        approval_mode = state.get("approval_mode", "auto")
        kb_spec, web_spec = registry.get("knowledge_search"), registry.get("web_search")
        kb_auto_allowed = (
            not ctx.general_only and kb_spec is not None and kb_spec.approval_policy == "auto"
            and approval_mode != "ask_all" and any(kb.get("doc_count", 0) > 0 for kb in (ctx.visible_kbs or []))
        )
        web_auto_allowed = web_spec is not None and web_spec.approval_policy == "auto" and approval_mode != "ask_all"
        plan, planner_calls = await generate_research_plan(
            model=model, model_name=model_name, user_text=ctx.turn_user_text, visible_kbs=ctx.visible_kbs,
            kb_auto_allowed=kb_auto_allowed, web_auto_allowed=web_auto_allowed, max_plan_tasks=spec.max_plan_tasks,
        )
        telemetry["llm_calls"] += planner_calls
        clean_tasks = sanitize_plan_tasks(
            plan, max_plan_tasks=spec.max_plan_tasks, general_only=ctx.general_only,
            kb_auto_allowed=kb_auto_allowed, web_auto_allowed=web_auto_allowed,
        )
        plan_dict = {
            "needs_research": bool(plan.needs_research and clean_tasks),
            "summary": plan.summary,
            "tasks": clean_tasks if plan.needs_research else [],
        }
        telemetry["mode"] = "deep"
        telemetry["plan_tasks"] = len(plan_dict["tasks"])
        telemetry["research_plan"] = plan_dict
        writer({"type": "research_plan", **plan_dict})
        return {
            "mode": "deep", "plan": plan_dict, "kb_scope": ctx.scope, "kb_catalog": ctx.visible_kbs or [],
            "telemetry": telemetry, "verify_attempts": state.get("verify_attempts", 0), "verification_feedback": "",
        }

    def route_after_planner(state: DeepAgentState, config: RunnableConfig):
        plan = state.get("plan") or {}
        tasks = plan.get("tasks") or []
        if not plan.get("needs_research") or not tasks:
            return "synthesizer"
        thread_id = str(config.get("configurable", {}).get("thread_id") or "default")
        pad_root = config.get("configurable", {}).get("scratchpad_root", spec.scratchpad_root)
        return [
            Send("research_worker", {
                "task": task, "kb_scope": state.get("kb_scope") or ["all"], "kb_catalog": state.get("kb_catalog") or [],
                "thread_id": thread_id, "scratchpad_root": str(pad_root) if pad_root is not None else None,
            })
            for task in tasks
        ]

    async def aggregate_node(state: DeepAgentState, config: RunnableConfig):
        writer = get_stream_writer()
        telemetry = dict(state.get("telemetry") or new_telemetry())
        findings = state.get("research_findings") or []
        raw_citations = state.get("research_citations") or []
        worker_steps = state.get("research_steps") or []
        files = state.get("scratchpad_files") or []
        for metric in state.get("worker_metrics") or []:
            telemetry["llm_calls"] += metric.get("llm_calls", 0)
            if metric.get("usage"):
                telemetry["usage"] = merge_usage(telemetry.get("usage"), metric["usage"])
        telemetry["tool_calls"] += sum(1 for step in worker_steps if step.get("status") == "ok")

        existing_citations = list(state.get("citations") or [])
        merged_citations, task_maps = dedupe_and_renumber([*existing_citations, *raw_citations])
        new_citations = merged_citations[len(existing_citations):]
        if new_citations:
            writer({"type": "citations", "items": new_citations})

        lines = ["[并行深度研究汇总]"]
        for finding in findings:
            local_map = {
                local: glob for (tid, local), glob in task_maps.items() if tid == str(finding.get("task_id"))
            }
            remapped = renumber_text_marks(finding["summary"], local_map)
            ref_note = f"（完整原文已落盘：`{finding['scratchpad_file']}`）" if finding.get("scratchpad_file") else ""
            lines.append(f"- **{finding['title']}**：{remapped} {ref_note}".strip())
        if merged_citations:
            lines.append("\n[可用证据编号]")
            for cite in merged_citations:
                origin = cite.get("kb_name") or "web"
                page = f" p.{cite['page']}" if cite.get("page") is not None else ""
                excerpt = str(cite.get("content") or cite.get("snippet") or cite.get("page_content") or "")[:360]
                lines.append(f"[{cite['index']}] ({origin}) {cite.get('source') or '来源'}{page}: {excerpt}")

        summary_text = "\n".join(lines)
        thread_id = str(config.get("configurable", {}).get("thread_id") or "default")
        pad_root = config.get("configurable", {}).get("scratchpad_root", spec.scratchpad_root)
        if findings:
            try:
                pad = SessionScratchpad(session_id=thread_id, root=pad_root)
                index_meta = pad.write("master_index.md", summary_text)
                files = [*files, {**index_meta, "task_id": "master", "title": "研究汇总索引"}]
            except ValueError:
                pass
        if files:
            writer({"type": "scratchpad_updated", "files": files})
            telemetry["scratchpad_files"] = len(files)
            telemetry["scratchpad_list"] = files
        return {
            "steps": [*(state.get("steps") or []), *worker_steps],
            "citations": merged_citations,
            "aggregated_summary": summary_text,
            "telemetry": telemetry,
        }

    async def synthesizer_node(state: DeepAgentState, config: RunnableConfig):
        writer = get_stream_writer()
        telemetry = dict(state.get("telemetry") or new_telemetry())
        if trace_id := current_trace_id():
            telemetry["trace_id"] = trace_id
        guarded = telemetry["termination_reason"] == "loop_guard"
        reminders = []
        if summary := state.get("aggregated_summary"):
            reminders.append(summary)
        if files := state.get("scratchpad_files"):
            reminders.append(f"[会话草稿工作区] 可用 scratchpad_read 读取原文：{'、'.join(item['name'] for item in files)}")
        _, missing_entities, _ = _turn_evidence_and_entities(state)
        if missing_entities:
            joined = "、".join(missing_entities)
            reminders.append(
                f"[系统核验提醒] 用户提问中提到的专有名词「{joined}」在本次检索到的知识库原文中并未出现。"
                f"你必须在回答开头明确说明原文未提及「{joined}」，指出原文实际研究或对比的对象，"
                f"严禁将原文的 Ours、proposed method 或其他模型数据偷换为「{joined}」。"
            )
        if guarded:
            reminders.append("重复工具调用已被阻止。请基于已有证据直接总结回答，必要时说明缺失依据。")
        feedback = state.get("verification_feedback") or ""
        ctx = await context_provider.prepare(
            state, config, base_instructions=spec.system_prompt, workspace_memory_path=spec.workspace_memory_path,
            keep_recent_messages=spec.keep_recent_messages, extra_reminders=reminders,
        )
        model_messages = [*ctx.messages, HumanMessage(content=feedback)] if feedback else ctx.messages
        active_model = model if guarded else (general_model if ctx.general_only else bound_model)
        if ctx.included_memory_ids and telemetry["llm_calls"] == 0:
            recalled = [item for item in (state.get("long_term_memories") or []) if item.get("id") in ctx.included_memory_ids]
            telemetry["memories_recalled"] = recalled
            writer({"type": "memories_recalled", "items": recalled})
        telemetry["llm_calls"] += 1
        telemetry["before_tokens"] = max(telemetry["before_tokens"], ctx.compaction["before_tokens"])
        telemetry["after_tokens"] = ctx.compaction["after_tokens"]
        if ctx.compaction["compacted"]:
            telemetry["context_compacted"] = True
            telemetry["context_compaction"] = ctx.compaction
            writer({"type": "context_compacted", **ctx.compaction})

        reply, saw_tool_calls, emitted_any = None, False, False
        with span("sterlet.deep.synthesizer", model=model_name) as synth_span:
            if hasattr(active_model, "astream"):
                async for chunk in active_model.astream(model_messages):
                    if not saw_tool_calls and (getattr(chunk, "tool_call_chunks", None) or chunk.tool_calls):
                        saw_tool_calls = True
                        if emitted_any:
                            writer({"type": "token_reset"})
                    if not saw_tool_calls and (delta := extract_text(chunk.content)):
                        if not emitted_any:
                            writer({"type": "status", "stage": "answering", "message": "正在综合证据并输出报告"})
                            emitted_any = True
                        writer({"type": "token", "delta": delta, "answer": delta})
                    reply = chunk if reply is None else reply + chunk
            else:
                reply = await active_model.ainvoke(model_messages)
                if not reply.tool_calls and (delta := extract_text(reply.content)):
                    writer({"type": "status", "stage": "answering", "message": "正在综合证据并输出报告"})
                    writer({"type": "token", "delta": delta, "answer": delta})
                    emitted_any = True
            reply = reply if reply is not None else AIMessage(content="")
            usage = add_model_usage(telemetry, reply, ctx.compaction["after_tokens"])
            for key, value in usage.items():
                synth_span.set_attribute("usage_source" if key == "source" else key, value)
        if guarded and reply.tool_calls:
            answer = "重复工具调用已停止，无法继续核实所需信息。"
            writer({"type": "status", "stage": "answering", "message": "正在输出回答"})
            writer({"type": "token", "delta": answer, "answer": answer})
            reply, emitted_any = AIMessage(content=answer), True
        if reply.tool_calls:
            calls = [
                {**call, "id": call.get("id") or f"call-{telemetry['llm_calls']}-{index}"}
                for index, call in enumerate(reply.tool_calls)
            ]
            reply = reply.model_copy(update={"tool_calls": calls})
        return {
            "messages": [*state["messages"], reply], "telemetry": telemetry,
            "draft_answer": extract_text(reply.content), "draft_emitted": emitted_any,
            "verification_feedback": "", "planned_tools": {c["name"]: policies.get(c["name"]) for c in reply.tool_calls},
        }

    async def verifier_node(state: DeepAgentState, config: RunnableConfig):
        writer = get_stream_writer()
        telemetry = dict(state.get("telemetry") or new_telemetry())
        answer_text = state.get("draft_answer") or extract_text(state["messages"][-1].content)
        valid_indices = {str(c["index"]) for c in (state.get("citations") or []) if c.get("index") is not None}
        executed_tools = {step["tool"] for step in (state.get("steps") or []) if step.get("status") == "ok"}
        scope = resolve_kb_scope(state, config)
        has_kb_docs = (
            NO_KB_SCOPE not in scope and any(kb.get("doc_count", 0) > 0 for kb in (state.get("kb_catalog") or []))
            and registry.get("knowledge_search") is not None
        )
        kb_has_citations, missing_entities, evidence_text = _turn_evidence_and_entities(state)
        attempts = state.get("verify_attempts", 0)
        with span("sterlet.deep.verifier", attempt=attempts):
            verdicts = verify_draft_with_guardrails(
                guardrails, answer_text=answer_text, valid_indices=valid_indices, executed_tools=executed_tools,
                has_kb_docs=has_kb_docs, missing_entities=missing_entities, turn_kb_citations=kb_has_citations,
                telemetry=telemetry, evidence_text=evidence_text,
            )
        failed = [v for v in verdicts if not v.passed]
        issues = [issue for v in failed for issue in v.issues]
        corrections = [v.correction_prompt for v in failed if v.correction_prompt]
        if corrections and attempts < spec.max_verify_attempts and telemetry["termination_reason"] != "loop_guard":
            for v in failed:
                telemetry[v.name] = True
            if state.get("draft_emitted"):
                writer({"type": "token_reset"})
            verification = {"passed": False, "issues": issues, "attempt": attempts + 1, "action": "retry"}
            telemetry["verification"] = verification
            writer({"type": "verification", **verification})
            return {"verification": verification, "verification_feedback": "\n".join(corrections), "verify_attempts": attempts + 1, "telemetry": telemetry}
        cleaned = strip_invalid_citation_marks(answer_text, valid_indices)
        messages = list(state["messages"])
        if cleaned != answer_text:
            if state.get("draft_emitted"):
                writer({"type": "token_reset"})
            messages[-1] = AIMessage(content=cleaned)
            writer({"type": "status", "stage": "answering", "message": "正在输出回答"})
            writer({"type": "token", "delta": cleaned, "answer": cleaned})
        verification = {
            "passed": not failed, "issues": issues, "attempt": attempts,
            "action": "sanitized" if cleaned != answer_text else "accepted",
        }
        telemetry["verification"] = verification
        writer({"type": "verification", **verification})
        return {"messages": messages, "verification": verification, "verification_feedback": "", "telemetry": telemetry}

    builder = StateGraph(DeepAgentState)
    builder.add_node("planner", planner_node)
    builder.add_node("research_worker", worker_graph)
    builder.add_node("aggregate", aggregate_node)
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_node("tools", call_tools)
    builder.add_node("verifier", verifier_node)
    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", route_after_planner, ["research_worker", "synthesizer"])
    builder.add_edge("research_worker", "aggregate")
    builder.add_edge("aggregate", "synthesizer")
    builder.add_conditional_edges("synthesizer", lambda s: "tools" if s["messages"][-1].tool_calls else ("verifier" if spec.verifier_enabled and s.get("telemetry", {}).get("termination_reason") != "loop_guard" else END), ["tools", "verifier", END])
    builder.add_conditional_edges("tools", lambda s: "tools" if s.get("batch_messages") else "synthesizer", ["tools", "synthesizer"])
    builder.add_conditional_edges("verifier", lambda s: "synthesizer" if s.get("verification", {}).get("action") == "retry" else END, ["synthesizer", END])
    return builder.compile(checkpointer=spec.checkpointer).with_config({"recursion_limit": max(spec.recursion_limit, 24)})
