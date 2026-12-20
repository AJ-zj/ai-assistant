"""Isolated-context research worker subgraph used by LangGraph Send fan-out."""

from __future__ import annotations

import logging
import re
from time import perf_counter
from typing import Any, NotRequired, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from agent.contracts import ToolRegistry
from agent.harness import add_model_usage, new_telemetry
from agent.plugins import extract_text
from agent.scratchpad import SessionScratchpad
from agent.telemetry import span
from config.kb_scope import NO_KB_SCOPE

logger = logging.getLogger(__name__)

WORKER_SUMMARIZE_PROMPT = (
    "你是独立上下文的研究子智能体。只根据下方检索原文为当前子任务提炼核心事实、精确数字、"
    "条件限制与专有名词（保留原文中出现的 [n] 编号位置，不得虚构原文未出现的结论或模型名）。"
    "用 3～6 句中文简洁输出。"
)


class ResearchWorkerOutput(TypedDict):
    """Explicit reducer-only output schema avoiding concurrent write conflicts on shared keys."""

    research_findings: list[dict]
    research_citations: list[dict]
    research_steps: list[dict]
    scratchpad_files: list[dict]
    worker_metrics: list[dict]


class ResearchWorkerState(TypedDict):
    task: dict[str, Any]
    kb_scope: list[str]
    kb_catalog: list[dict[str, Any]]
    thread_id: str
    scratchpad_root: str | None
    worker_messages: NotRequired[list]
    raw_content: NotRequired[str]
    raw_citations: NotRequired[list[dict]]
    worker_step: NotRequired[dict]
    research_findings: NotRequired[list[dict]]
    research_citations: NotRequired[list[dict]]
    research_steps: NotRequired[list[dict]]
    scratchpad_files: NotRequired[list[dict]]
    worker_metrics: NotRequired[list[dict]]


def build_worker_subgraph(model: Any, read_only_registry: ToolRegistry):
    """Compile an isolated-context worker subgraph for one parallel research task."""

    async def worker_retrieve(state: ResearchWorkerState, config: RunnableConfig):
        task = state["task"]
        tool_hint = task.get("tool_hint", "knowledge_search")
        query = task["query"]
        kb_name = task.get("kb_name")
        available = {spec.name: spec.tool for spec in read_only_registry.specs()}
        chosen_name = None
        if tool_hint in available:
            chosen_name = tool_hint
        elif "knowledge_search" in available and NO_KB_SCOPE not in state["kb_scope"]:
            chosen_name = "knowledge_search"
        elif "web_search" in available:
            chosen_name = "web_search"

        if chosen_name is None:
            return {
                "raw_content": "",
                "raw_citations": [],
                "worker_step": {
                    "call_id": f"worker-{task['task_id']}",
                    "tool": tool_hint,
                    "input": {"query": query},
                    "duration_ms": 0,
                    "status": "error",
                    "preview": "当前没有可用的只读检索工具",
                },
            }

        tool = available[chosen_name]
        args: dict[str, Any] = {"query": query}
        if chosen_name == "knowledge_search":
            args["kb_name"] = kb_name
        writer = get_stream_writer()
        call_id = f"worker-{task['task_id']}"
        writer({"type": "status", "stage": "researching", "message": f"并行研究：{task['title']}"})
        writer({"type": "tool_start", "call_id": call_id, "tool": chosen_name, "input": args})
        started = perf_counter()
        scoped_config: RunnableConfig = {
            **config,
            "configurable": {
                **config.get("configurable", {}),
                "kb_scope": state["kb_scope"],
                "kb_catalog": state["kb_catalog"],
                "thread_id": state["thread_id"],
            },
        }
        with span(f"sterlet.deep.worker.{chosen_name}", task_id=task["task_id"]) as worker_span:
            try:
                node = ToolNode([tool], handle_tool_errors="工具执行失败。")
                fake_ai = AIMessage(content="", tool_calls=[{"id": call_id, "name": chosen_name, "args": args}])
                out = await node.ainvoke({"messages": [fake_ai]}, config=scoped_config)
                msg = out["messages"][0]
                status = "error" if msg.status == "error" else "ok"
                raw_content = extract_text(msg.content) if status == "ok" else ""
                raw_citations = (
                    list((msg.artifact or {}).get("citations", []))
                    if status == "ok" and isinstance(msg.artifact, dict) else []
                )
                preview = extract_text(msg.content)[:400]
            except Exception:
                status = "error"
                raw_content, raw_citations, preview = "", [], "子研究任务检索失败"
            worker_span.set_status(status)

        step = {
            "call_id": call_id,
            "tool": chosen_name,
            "input": args,
            "duration_ms": round((perf_counter() - started) * 1000),
            "status": status,
            "preview": preview,
        }
        writer({"type": "tool_end", **{k: v for k, v in step.items() if k != "input"}})
        return {"raw_content": raw_content, "raw_citations": raw_citations, "worker_step": step}

    async def worker_summarize(state: ResearchWorkerState):
        task = state["task"]
        raw_content = state.get("raw_content", "")
        raw_citations = state.get("raw_citations", [])
        step = state.get("worker_step")
        scratchpad_files = []
        worker_metrics = []
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(task["task_id"]))[:32] or "task"
        filename = f"research_{safe_id}.md"

        if raw_content:
            pad = SessionScratchpad(session_id=state["thread_id"], root=state.get("scratchpad_root"))
            header = f"# 子任务：{task['title']}\n查询：{task['query']}\n\n## 原始检索证据\n\n"
            try:
                meta = pad.write(filename, header + raw_content[:100_000])
                scratchpad_files.append({**meta, "task_id": task["task_id"], "title": task["title"]})
            except ValueError as exc:
                logger.warning("Scratchpad write skipped for %s: %s", task["task_id"], exc)

        summary = raw_content[:900].strip() if raw_content else "未检索到相关依据。"
        if raw_content and len(raw_content) > 600 and hasattr(model, "ainvoke"):
            tmp_telemetry = new_telemetry()
            try:
                with span("sterlet.deep.worker.summarize", task_id=task["task_id"]):
                    reply = await model.ainvoke([
                        SystemMessage(content=WORKER_SUMMARIZE_PROMPT),
                        HumanMessage(content=(
                            f"子任务：{task['title']}\n查询：{task['query']}\n\n"
                            f"检索原文：\n{raw_content[:6000]}"
                        )),
                    ])
                distilled = extract_text(reply.content).strip()
                if distilled:
                    summary = distilled
                usage = add_model_usage(tmp_telemetry, reply, max(1, len(raw_content[:6000]) // 3))
                worker_metrics.append({"llm_calls": 1, "usage": usage})
            except Exception as exc:
                logger.warning("Worker summarize fallback for %s (%s)", task["task_id"], type(exc).__name__)

        finding = {
            "task_id": task["task_id"],
            "title": task["title"],
            "query": task["query"],
            "summary": summary,
            "citation_count": len(raw_citations),
            "scratchpad_file": filename if scratchpad_files else None,
        }
        tagged_citations = [{**c, "_task_id": task["task_id"]} for c in raw_citations]
        return {
            "research_findings": [finding],
            "research_citations": tagged_citations,
            "research_steps": [step] if step else [],
            "scratchpad_files": scratchpad_files,
            "worker_metrics": worker_metrics,
        }

    wb = StateGraph(ResearchWorkerState, output_schema=ResearchWorkerOutput)
    wb.add_node("retrieve", worker_retrieve)
    wb.add_node("summarize", worker_summarize)
    wb.add_edge(START, "retrieve")
    wb.add_edge("retrieve", "summarize")
    wb.add_edge("summarize", END)
    return wb.compile()
