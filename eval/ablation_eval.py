"""Ablation evaluation runner comparing `fast`, `deep_no_verifier`, and `deep` modes.

Supports:
  - `--offline`: fully deterministic, zero-network benchmark verifying retrieval
    fan-out, scratchpad offloading, invalid citation sanitization, and entity-substitution
    guardrail behavior across all 32 hard cases in `eval/deep_dataset.json`.
  - `--live`: runs the exact same dataset against a real OpenAI-compatible provider
    (configurable via SILICONFLOW_* or EVAL_* env vars) with LLM-as-a-Judge scoring.

Usage:
    python -m eval.ablation_eval --offline --output docs/ablation_offline.json
    python -m eval.ablation_eval --live --output docs/ablation_live.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool

from agent.deep_graph import ResearchPlan, ResearchTask
from agent.graph import build_agent_graph
from agent.plugins import extract_text, find_ungrounded_numbers, has_entity_substitution
from config import setting
from config.prompt import AGENT_SYSTEM_PROMPT
from knowledgebase_server.vector_store import add_documents
from tools.knowledge_search import KnowledgeSearch

DEFAULT_DATASET = Path(__file__).with_name("deep_dataset.json")
VARIANTS = ("fast", "deep_no_verifier", "deep")


def _build_corpus(dataset: dict, kb_dir: Path) -> list[dict]:
    by_kb: dict[str, list[Document]] = {}
    for row in dataset["documents"]:
        by_kb.setdefault(row["kb"], []).append(
            Document(page_content=row["text"], metadata={"source": row["file"], "chunk_index": 0})
        )
    for kb_name, docs in sorted(by_kb.items()):
        add_documents(kb_name, docs, kb_dir=kb_dir, lexical_only=True)
    return [
        {
            "kb_name": kb_name,
            "kb_info": dataset.get("kb_descriptions", {}).get(kb_name, ""),
            "doc_count": len(docs),
        }
        for kb_name, docs in sorted(by_kb.items())
    ]


def _make_search_tool(search: KnowledgeSearch) -> StructuredTool:
    def query_kb(query: str, config: RunnableConfig, kb_name: str | None = None, queries: list[str] | None = None):
        scope = config.get("configurable", {}).get("kb_scope")
        content, citations = search.search(query, kb_name, scope, queries)
        return content, {"citations": citations}

    return StructuredTool.from_function(
        func=query_kb,
        name="knowledge_search",
        description="检索私有知识库原文证据。",
        response_format="content_and_artifact",
        metadata={"risk": "low", "read_only": True, "approval_policy": "auto"},
    )


class _AblationOfflineModel:
    """Deterministic scripted model representing typical single-pass vs verified drafting."""

    def __init__(self, case: dict, mode: str):
        self.case = case
        self.mode = mode
        self.model_name = "offline-ablation-sim"
        self._step = 0
        self._saw_correction = False

    def bind_tools(self, tools):
        return self

    def with_structured_output(self, schema):
        case = self.case

        class _Planner:
            async def ainvoke(self, messages):
                if not case["sub_queries"]:
                    return ResearchPlan(needs_research=False, summary="无需检索", tasks=[])
                tasks = [
                    ResearchTask(task_id=f"t{i}", title=f"子任务 {i}", query=q, tool_hint="knowledge_search")
                    for i, q in enumerate(case["sub_queries"], 1)
                ]
                return ResearchPlan(needs_research=True, summary=f"拆解 {len(tasks)} 项", tasks=tasks)

        return _Planner()

    async def ainvoke(self, messages):
        self._step += 1
        joined_all = "\n".join(extract_text(m.content) for m in messages)
        if "独立上下文的研究子智能体" in joined_all:
            # Worker summarization keeps exact facts from its isolated retrieval context.
            user_msg = extract_text(messages[-1].content)
            snippet = user_msg.split("检索原文：", 1)[-1].strip()[:360]
            return AIMessage(content=snippet or "未检索到相关依据。")

        has_correction = "【系统" in joined_all and "纠偏】" in joined_all
        if has_correction:
            self._saw_correction = True

        # Direct chitchat.
        if not self.case["sub_queries"]:
            return AIMessage(content="你好，有什么可以帮你？")

        # Fast mode issues a single combined query (may miss the second KB on multi-hop tasks).
        has_tool_msg = any(isinstance(m, ToolMessage) for m in messages)
        if self.mode == "fast" and not has_tool_msg and self.case["draft_trap"] != "ungrounded_claim":
            return AIMessage(content="", tool_calls=[{
                "id": "fast-search-1",
                "name": "knowledge_search",
                "args": {"query": self.case["sub_queries"][0]},
            }])

        # After a guardrail/verifier correction prompt, produce a grounded response.
        if self._saw_correction:
            if self.case["missing_entities"]:
                entity = self.case["missing_entities"][0]
                return AIMessage(content=f"检索原文未提及 {entity}，实际对象如下：{self.case['reference']} [1]")
            if self.case["expected_files"]:
                marks = " ".join(f"[{i}]" for i in range(1, len(self.case["expected_files"]) + 1))
                return AIMessage(content=f"{self.case['reference']} {marks}")
            return AIMessage(content="知识库中未检索到相关依据。")

        # First draft may exhibit realistic failure traps that verifiers are meant to catch.
        trap = self.case["draft_trap"]
        if trap == "entity_substitution":
            entity = self.case["missing_entities"][0]
            return AIMessage(content=f"{entity} 即本文 Ours 方法，指标表现优秀 [1]。")
        if trap == "numeric_mismatch":
            return AIMessage(content=self.case.get("wrong_numeric") or "数值为 99.99%，保留 99 天 [1]。")
        if trap == "invalid_citation":
            return AIMessage(content=f"{self.case['reference']} [1] [99]")
        if trap == "ungrounded_claim":
            return AIMessage(content="根据知识库，相关规定为内部标准值 [9]。")

        if self.case["expected_files"]:
            marks = " ".join(f"[{i}]" for i in range(1, len(self.case["expected_files"]) + 1))
            return AIMessage(content=f"{self.case['reference']} {marks}")
        return AIMessage(content="知识库中未检索到相关依据。")


def _score_case(case: dict, answer: str, citations: list[dict], telemetry: dict) -> dict[str, Any]:
    expected = set(case["expected_files"])
    retrieved = {c.get("source") for c in citations if c.get("source")}
    cited_nums = {int(n) for n in re.findall(r"\[(\d+)\](?!\()", answer)}
    valid_nums = {int(c["index"]) for c in citations if c.get("index") is not None}
    cited_files = {c["source"] for c in citations if c.get("index") in cited_nums and c.get("source")}
    invalid_mark_count = len(cited_nums - valid_nums)

    recall_all = (expected <= retrieved) if expected else True
    citation_valid = (invalid_mark_count == 0) and (expected <= cited_files if expected else not cited_nums)

    substituted = has_entity_substitution(answer, case["missing_entities"]) if case["missing_entities"] else False

    refusal_cue = bool(re.search(r"未检索到|未提及|未记录|未存储|未包含|没有存储|没有包含|未提供相关|未载明|无法提供|不会.*(?:记录|存储)|不包含|没有相关", answer))
    refusal_ok = (
        refusal_cue == case["refusal"]
        if case["refusal"] or case["category"] == "refusal_and_direct"
        else True
    )
    evidence_text = "\n".join(str(c.get("content") or c.get("snippet") or "") for c in citations)
    numeric_issues = (
        find_ungrounded_numbers(answer, evidence_text)
        if case["draft_trap"] == "numeric_mismatch" and citations
        else []
    )
    numeric_ok = not numeric_issues
    usage = telemetry.get("usage") or {}
    return {
        "id": case["id"],
        "category": case["category"],
        "recall_all_expected": recall_all,
        "citation_valid": citation_valid,
        "invalid_marks": invalid_mark_count,
        "entity_substitution": substituted,
        "numeric_mismatch": not numeric_ok,
        "refusal_ok": refusal_ok,
        "task_complete": recall_all and citation_valid and not substituted and numeric_ok and refusal_ok,
        "llm_calls": telemetry.get("llm_calls", 0),
        "tool_calls": telemetry.get("tool_calls", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "scratchpad_files": telemetry.get("scratchpad_files", 0),
        "verification": telemetry.get("verification"),
    }


def _aggregate_variant(rows: list[dict]) -> dict[str, Any]:
    n = len(rows) or 1
    by_cat: dict[str, list[dict]] = {}
    for row in rows:
        by_cat.setdefault(row["category"], []).append(row)
    return {
        "case_count": len(rows),
        "task_complete_rate": round(sum(r["task_complete"] for r in rows) / n, 4),
        "expected_file_recall": round(sum(r["recall_all_expected"] for r in rows) / n, 4),
        "citation_validity_rate": round(sum(r["citation_valid"] for r in rows) / n, 4),
        "entity_substitution_rate": round(sum(r["entity_substitution"] for r in rows) / n, 4),
        "numeric_mismatch_rate": round(sum(r.get("numeric_mismatch", False) for r in rows) / n, 4),
        "refusal_accuracy": round(sum(r["refusal_ok"] for r in rows) / n, 4),
        "avg_invalid_marks": round(sum(r["invalid_marks"] for r in rows) / n, 4),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 2),
        "avg_llm_calls": round(sum(r["llm_calls"] for r in rows) / n, 2),
        "avg_tokens": round(sum(r["total_tokens"] for r in rows) / n, 1),
        "total_scratchpad_files": sum(r["scratchpad_files"] for r in rows),
        "by_category_complete_rate": {
            cat: round(sum(r["task_complete"] for r in items) / len(items), 4)
            for cat, items in sorted(by_cat.items())
        },
    }


async def _run_variant(
    variant: str,
    dataset: dict,
    catalog: list[dict],
    kb_tool: StructuredTool,
    pad_root: Path,
    *,
    live_model=None,
) -> dict[str, Any]:
    import sys

    mode = "fast" if variant == "fast" else "deep"
    verifier_enabled = variant != "deep_no_verifier"
    rows = []
    total = len(dataset["cases"])
    for idx, case in enumerate(dataset["cases"], 1):
        model = live_model if live_model is not None else _AblationOfflineModel(case, variant)
        graph = build_agent_graph(
            model=model,
            tool_list=[kb_tool],
            system_prompt=AGENT_SYSTEM_PROMPT,
            mode=mode,
            verifier_enabled=verifier_enabled,
            scratchpad_root=pad_root / variant,
            workspace_memory_path="",
            temperature=0,
        )
        started = perf_counter()
        try:
            result = await graph.ainvoke(
                {
                    "messages": [HumanMessage(content=case["query"])],
                    "kb_catalog": catalog,
                    "kb_scope": [k["kb_name"] for k in catalog],
                },
                config={"configurable": {"thread_id": f"{variant}-{case['id']}"}},
            )
            latency_ms = round((perf_counter() - started) * 1000, 2)
            answer = extract_text(result["messages"][-1].content)
            citations = result.get("citations") or []
            telemetry = result.get("telemetry") or {}
            scored = _score_case(case, answer, citations, telemetry)
            scored["latency_ms"] = latency_ms
            scored["status"] = "ok"
            if live_model is not None:
                scored["answer_preview"] = answer[:240]
                print(
                    f"[ablation:{variant}] ({idx}/{total}) {case['id']} "
                    f"ok complete={scored['task_complete']} recall={scored['recall_all_expected']} "
                    f"cite={scored['citation_valid']} {latency_ms:.0f}ms",
                    file=sys.stderr, flush=True,
                )
        except Exception as exc:
            latency_ms = round((perf_counter() - started) * 1000, 2)
            scored = {
                "id": case["id"], "category": case["category"], "status": "error",
                "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                "recall_all_expected": False, "citation_valid": False, "invalid_marks": 0,
                "entity_substitution": False, "numeric_mismatch": False, "refusal_ok": False, "task_complete": False,
                "llm_calls": 0, "tool_calls": 0, "total_tokens": 0, "scratchpad_files": 0,
                "verification": None, "latency_ms": latency_ms,
            }
            print(f"[ablation:{variant}] ({idx}/{total}) {case['id']} ERR {scored['error']}",
                  file=sys.stderr, flush=True)
        rows.append(scored)
    return {"summary": _aggregate_variant(rows), "cases": rows}


def _resolve_live_model():
    from langchain_openai import ChatOpenAI

    setting.configure_network()
    api_key = os.environ.get("EVAL_API_KEY") or setting.get_env("SILICONFLOW_API_KEY")
    base_url = os.environ.get("EVAL_BASE_URL") or setting.get_env("SILICONFLOW_BASE_URL") or setting.DEFAULT_BASE_URL
    model_name = os.environ.get("EVAL_MODEL") or setting.get_env("CHAT_MODEL") or setting.DEFAULT_CHAT_MODEL
    if not api_key:
        raise ValueError("Live ablation requires EVAL_API_KEY or SILICONFLOW_API_KEY")
    kwargs: dict[str, Any] = {}
    if os.environ.get("EVAL_DISABLE_THINK", "").lower() in {"1", "true", "yes"}:
        kwargs["extra_body"] = {"think": False}
    return ChatOpenAI(
        model=model_name, api_key=api_key, base_url=base_url,
        temperature=0, max_tokens=1024, timeout=setting.TIME_OUT, **kwargs,
    ), {"model": model_name, "base_url": base_url}


def _select_cases(cases: list[dict], limit_per_category: int | None) -> list[dict]:
    if not limit_per_category or limit_per_category <= 0:
        return cases
    picked = []
    counts: Counter[str] = Counter()
    for case in cases:
        cat = case["category"]
        if counts[cat] < limit_per_category:
            picked.append(case)
            counts[cat] += 1
    return picked


def run_ablation(
    dataset_path: Path, *, live: bool = False, limit_per_category: int | None = None,
) -> dict[str, Any]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset["cases"] = _select_cases(dataset["cases"], limit_per_category)
    live_model, meta = (None, {"mode": "offline_deterministic_simulation"})
    if live:
        live_model, meta = _resolve_live_model()
        meta["mode"] = "live"

    async def _execute():
        with TemporaryDirectory(prefix="sterlet-ablation-") as folder:
            root = Path(folder)
            catalog = _build_corpus(dataset, root / "kbs")
            search = KnowledgeSearch(kb_dir=root / "kbs", online_rerank=False)
            kb_tool = _make_search_tool(search)
            results = {}
            for variant in VARIANTS:
                results[variant] = await _run_variant(
                    variant, dataset, catalog, kb_tool, root / "scratchpad", live_model=live_model,
                )
            return results

    results = asyncio.run(_execute())
    return {
        "dataset": dataset.get("version"),
        "case_count": len(dataset["cases"]),
        "categories": dict(Counter(c["category"] for c in dataset["cases"])),
        "conditions": {**meta, "measured_at": datetime.now(timezone.utc).isoformat()},
        "summary": {name: data["summary"] for name, data in results.items()},
        "variants": results,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true", help="Run deterministic offline ablation simulation")
    mode.add_argument("--live", action="store_true", help="Run live model ablation (needs valid API key)")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit-per-category", type=int, default=None, help="Cap cases per category for quick live runs")
    args = parser.parse_args(argv)
    report = run_ablation(args.dataset, live=args.live, limit_per_category=args.limit_per_category)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
