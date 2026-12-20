"""Planning schemas, deterministic fallback decomposition, and citation deduplication for DeepAgent."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.config import get_stream_writer
from pydantic import BaseModel, Field

from agent.plugins import extract_text
from agent.telemetry import span

logger = logging.getLogger(__name__)

_CHITCHAT_RE = re.compile(
    r"^\s*(你好|您好|hi|hello|hey|谢谢|感谢|再见|拜拜|在吗|哈哈|好的|ok|okay)[！!？?。.,，\s]*$",
    re.I,
)
_SPLIT_RE = re.compile(r"[；;？?\n]|(?:并且|同时|以及|并对比|分别说明|分别介绍|另外)")


class ResearchTask(BaseModel):
    task_id: str = Field(min_length=1, max_length=32, description="短英文或数字标识，如 t1")
    title: str = Field(min_length=1, max_length=80, description="子任务标题")
    query: str = Field(min_length=1, max_length=500, description="保留原问关键专有名词的检索词")
    kb_name: str | None = Field(default=None, description="目标知识库名，跨库或不确定时为 null")
    tool_hint: Literal["knowledge_search", "web_search", "auto"] = Field(
        default="knowledge_search", description="优先使用的只读检索工具",
    )


class ResearchPlan(BaseModel):
    needs_research: bool = Field(description="是否需要拆解并发检索/研究子任务")
    summary: str = Field(default="", max_length=300, description="整体研究计划简述")
    tasks: list[ResearchTask] = Field(default_factory=list, description="最多 4 个互补的子任务")


PLANNER_PROMPT = (
    "你是深度研究规划器。阅读用户问题和可用知识库清单，判断该问题是否需要私有知识库或联网检索。"
    "若为纯闲聊、改写、翻译或仅询问系统时间，设 needs_research=false, tasks=[]。"
    "否则拆解出 1～4 个互补且具体的检索子任务（例如跨库对比时分别查询各主题或各库；"
    "query 必须保留原问里的中英文专有名词，严禁凭空编造原问未出现的术语）。"
    "跨库或不确定具体库时 kb_name 设为 null。"
)


def fallback_plan(
    user_text: str,
    visible_kbs: list[dict[str, Any]] | None,
    has_kb_search: bool,
    has_web_search: bool,
    max_tasks: int,
) -> ResearchPlan:
    text = (user_text or "").strip()
    if not text or _CHITCHAT_RE.match(text):
        return ResearchPlan(needs_research=False, summary="简单问候或无需检索", tasks=[])
    has_docs = has_kb_search and any(kb.get("doc_count", 0) > 0 for kb in (visible_kbs or []))
    if not has_docs and not has_web_search:
        return ResearchPlan(needs_research=False, summary="无可用检索源，直接处理", tasks=[])

    if re.search(r"现在几点|当前时间|今天日期|星期几", text) and not re.search(r"值班|排班|假期|手册|规范|流程|报销", text):
        return ResearchPlan(needs_research=False, summary="实时时间查询，直接调用工具", tasks=[])

    tool_hint: Literal["knowledge_search", "web_search", "auto"] = (
        "knowledge_search" if has_docs else "web_search"
    )
    parts = [p.strip(" ，,。、") for p in _SPLIT_RE.split(text) if len(p.strip(" ，,。、")) >= 4]
    if len(parts) <= 1:
        tasks = [ResearchTask(task_id="t1", title="主问题检索", query=text[:480], kb_name=None, tool_hint=tool_hint)]
    else:
        seen = set()
        tasks = []
        for idx, part in enumerate(parts, 1):
            key = part.casefold()
            if key in seen:
                continue
            seen.add(key)
            tasks.append(ResearchTask(
                task_id=f"t{idx}",
                title=part[:32],
                query=part[:480],
                kb_name=None,
                tool_hint=tool_hint,
            ))
            if len(tasks) >= max_tasks:
                break
    return ResearchPlan(
        needs_research=True,
        summary=f"拆解为 {len(tasks)} 个独立研究子任务并行检索。",
        tasks=tasks,
    )


def sanitize_plan_tasks(
    plan: ResearchPlan,
    *,
    max_plan_tasks: int,
    general_only: bool,
    kb_auto_allowed: bool,
    web_auto_allowed: bool,
) -> list[dict[str, Any]]:
    """Cap task count, enforce tool permissions, and deduplicate task_ids to avoid scratchpad collisions."""
    clean_tasks: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for idx, task in enumerate(plan.tasks[:max_plan_tasks], 1):
        hint = task.tool_hint
        if hint == "knowledge_search" and not kb_auto_allowed:
            hint = "web_search" if web_auto_allowed else "auto"
        if hint == "web_search" and not web_auto_allowed:
            hint = "knowledge_search" if kb_auto_allowed else "auto"
        if hint == "auto":
            hint = "knowledge_search" if kb_auto_allowed else "web_search"
        base_id = re.sub(r"[^A-Za-z0-9_-]", "_", task.task_id)[:28] or f"t{idx}"
        task_id = base_id
        suffix = 2
        while task_id in used_ids:
            task_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(task_id)
        clean_tasks.append({
            "task_id": task_id,
            "title": task.title,
            "query": task.query,
            "kb_name": None if general_only else task.kb_name,
            "tool_hint": hint,
        })
    return clean_tasks


async def generate_research_plan(
    *,
    model: Any,
    model_name: str,
    user_text: str,
    visible_kbs: list[dict[str, Any]] | None,
    kb_auto_allowed: bool,
    web_auto_allowed: bool,
    max_plan_tasks: int,
) -> tuple[ResearchPlan, int]:
    """Use structured output when available, falling back to deterministic decomposition."""
    if not kb_auto_allowed and not web_auto_allowed:
        return ResearchPlan(needs_research=False, summary="直接进入主代理执行（保留审批流程）", tasks=[]), 0
    llm_calls = 0
    plan = None
    if hasattr(model, "with_structured_output"):
        try:
            structured = model.with_structured_output(ResearchPlan)
            with span("sterlet.deep.planner", model=model_name):
                kb_meta = json.dumps(visible_kbs or [], ensure_ascii=False)
                raw_plan = await structured.ainvoke([
                    SystemMessage(content=PLANNER_PROMPT),
                    HumanMessage(content=f"[可用知识库]\n{kb_meta}\n\n[用户问题]\n{user_text}"),
                ])
            llm_calls = 1
            if isinstance(raw_plan, ResearchPlan):
                plan = raw_plan
        except Exception as exc:
            logger.warning("Structured planner fallback (%s)", type(exc).__name__)
    if plan is None:
        plan = fallback_plan(user_text, visible_kbs, kb_auto_allowed, web_auto_allowed, max_plan_tasks)
    return plan, llm_calls


def _citation_key(item: dict) -> tuple:
    snippet = str(item.get("content") or item.get("snippet") or item.get("page_content") or "")[:120]
    return (
        item.get("kb_name") or "",
        item.get("source") or "",
        item.get("page"),
        item.get("sheet") or "",
        snippet,
    )


def dedupe_and_renumber(citations: list[dict]) -> tuple[list[dict], dict[tuple[str, str], str]]:
    """Deduplicate citations across workers and return (global_citations, per_task_index_map)."""
    deduped: list[dict] = []
    seen: dict[tuple, str] = {}
    task_maps: dict[tuple[str, str], str] = {}
    for item in citations:
        key = _citation_key(item)
        if key not in seen:
            global_idx = str(len(deduped) + 1)
            seen[key] = global_idx
            deduped.append({**item, "index": len(deduped) + 1})
        else:
            global_idx = seen[key]
        task_id = item.get("_task_id")
        local_idx = item.get("index")
        if task_id is not None and local_idx is not None:
            task_maps[(str(task_id), str(local_idx))] = global_idx
    return deduped, task_maps


def renumber_text_marks(text: str, index_map: dict[str, str]) -> str:
    """Remap worker-local [n] markers in summaries to global citation numbers."""
    if not text or not index_map:
        return text
    return re.sub(
        r"\[(\d+)\](?!\()",
        lambda match: f"[{index_map[match.group(1)]}]" if match.group(1) in index_map else match.group(0),
        text,
    )


def publish_batch_evidence(messages: list[ToolMessage], start_index: int) -> tuple[list[ToolMessage], list, list]:
    """Renumber tool-batch citations on message copies and publish SSE v2 evidence events."""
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
            content = re.sub(
                r"(?m)^\[(\d+)\](?=\s)",
                lambda match: f"[{index_map.get(match[1], match[1])}]",
                extract_text(message.content),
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
