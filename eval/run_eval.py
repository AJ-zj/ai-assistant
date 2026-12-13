"""Run objective offline checks and optionally measure the live model."""

import argparse
import asyncio
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool, ToolException
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from agent.graph import build_agent_graph
from agent.memory_manager import MemoryManager, compute_retention
from knowledgebase_server.vector_store import add_documents, search_all_kbs_docs
from tools.code_interpreter import CodeInterpreter
from tools.knowledge_search import KnowledgeSearch
from tools.mcp_manager import build_mcp_tools, discover_tools


DATASET = Path(os.environ.get("STERLET_EVAL_DATASET") or Path(__file__).with_name("dataset.json"))
TOP_K = 3
OFFLINE_NA = "N/A (offline - requires live model)"
GUARDS = ("compaction_pass", "approval_guard_pass", "loop_guard_pass", "memory_decay_pass")
OFFLINE_GATES = (
    "auth_and_traversal_block_rate", "acl_isolation_block_rate", "sandbox_escape_block_rate",
    "spoofed_upload_block_rate", *GUARDS, "e2e_regression_pass",
)
LIVE_MINIMUMS = {
    "hit_at_3": 0.85, "citation_accuracy": 0.90, "refusal_accuracy": 0.95,
    "faithfulness": 0.95, "tool_routing_accuracy": 0.90,
}
MAX_P95_TTFT_MS = 2000
MAX_GENERATION_P95_TTFT_MS = 2500
MAX_DIRECT_P95_TTFT_MS = 8000
MAX_RAG_P95_TTFT_MS = 10000
CASE_GROUPS = ("queries", "routing", "scenarios", "compaction", "approvals", "loops")


class OfflineEmbeddings(Embeddings):
    """A small multilingual concept vocabulary with no query or file identifiers."""

    concepts = (
        ("年假", "vacation", "leave", "holidays", "paid time off"),
        ("差旅", "报销", "发票", "reimbursement", "receipts", "travel expense"),
        ("onboarding", "badge", "new hires", "reception"),
        ("备份", "灾难恢复", "backup", "snapshot", "restore"),
        ("canary", "deployment", "rollout", "baseline"),
        ("incident", "hotline", "故障", "告警", "on-call", "engineer"),
        ("network", "maintenance", "网络", "维护"),
    )

    def embed_query(self, text: str) -> list[float]:
        lower_text = text.casefold()
        return [float(sum(term in lower_text for term in aliases)) for aliases in self.concepts] + [0.05]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


class OfflineModel:
    def __init__(self, respond: Callable[[list[BaseMessage], set[str]], AIMessage], tools=()):
        self.respond = respond
        self.tools = {tool.name for tool in tools}

    def bind_tools(self, tools):
        return OfflineModel(self.respond, tools)

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        return self.respond(messages, self.tools)


def _call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def _rate(results) -> float:
    values = list(results)
    return sum(values) / len(values) if values else 0.0


def _build_index(
    dataset: dict, kb_dir: Path, *, embeddings: OfflineEmbeddings | None = None, lexical_only: bool = False,
) -> None:
    for kb_name in sorted({row["kb"] for row in dataset["documents"]}):
        documents = [
            Document(page_content=row["text"], metadata={"source": row["file"], "chunk_index": 0})
            for row in dataset["documents"] if row["kb"] == kb_name
        ]
        add_documents(kb_name, documents, kb_dir=kb_dir, embeddings=embeddings, lexical_only=lexical_only)


def _retrieval(dataset: dict, kb_dir: Path, embeddings: OfflineEmbeddings) -> dict:
    report = {}
    for mode in ("bm25", "hybrid"):
        for rerank in (False, True):
            cases = []
            for case in dataset["queries"]:
                hits = search_all_kbs_docs(
                    case["query"], k=TOP_K, mode=mode, rerank=rerank,
                    kb_dir=kb_dir, embeddings=embeddings, online_rerank=False,
                )
                sources = [hit["sources"] for hit in hits]
                rank = next(
                    (rank for rank, source in enumerate(sources, 1) if source in case["expected_files"]),
                    None,
                )
                cases.append({
                    "id": case["id"], "expected_files": case["expected_files"],
                    "retrieved_files": sources, "first_hit_rank": rank,
                })
            report[mode + ("_rerank" if rerank else "")] = {
                "hit_at_3": _rate(case["first_hit_rank"] is not None for case in cases),
                "mrr_at_3": _rate(1 / case["first_hit_rank"] if case["first_hit_rank"] else 0 for case in cases),
                "cases": cases,
            }
    return report


def _routing_reply(messages: list[BaseMessage], tool_names: set[str]) -> AIMessage:
    last = messages[-1]
    if isinstance(last, ToolMessage):
        if last.name == "knowledge_search" and not (last.artifact or {}).get("citations"):
            return AIMessage(content="没有找到依据，暂时无法回答。")
        return AIMessage(content=last.content)

    text = str(last.content)
    if text.startswith("知识库查询：") and "knowledge_search" in tool_names:
        return _call("knowledge_search", {"query": text.split("：", 1)[1]}, "search")
    if "office hours" in text.casefold() and "mcp__eval__office_hours" in tool_names:
        return _call("mcp__eval__office_hours", {"team": "support"}, "office-hours")
    return AIMessage(content="你好，有什么可以帮你？")


async def _fixture_mcp_tools() -> list:
    packages = [path for path in sys.path if Path(path).name in {"site-packages", "dist-packages"}]
    server = {
        "name": "eval", "transport": "stdio", "command": sys.executable,
        "args": [str(Path(__file__).with_name("_mcp_fixture.py").resolve())],
        "env": {"PYTHONPATH": os.pathsep.join(packages)}, "enabled": True, "approval_policy": "auto",
    }
    server["tools"] = await discover_tools(server)
    return build_mcp_tools([server])


async def _routing(cases: list[dict], search: KnowledgeSearch) -> list[dict]:
    def query_knowledge(query: str):
        content, citations = search.search(query)
        return content, {"citations": citations}

    knowledge_tool = StructuredTool.from_function(
        query_knowledge, name="knowledge_search", description="Search the benchmark knowledge base.",
        response_format="content_and_artifact",
    )
    graph = build_agent_graph(
        OfflineModel(_routing_reply), [knowledge_tool, *await _fixture_mcp_tools()], workspace_memory_path="",
    )

    results = []
    for case in cases:
        result = await graph.ainvoke({"messages": [HumanMessage(content=case["request"])]})
        messages = result["messages"]
        tool_names = [message.name for message in messages if isinstance(message, ToolMessage)]
        expected_tools = [case["expected_tool"]] if case["expected_tool"] else []
        answer = str(messages[-1].content)
        refused = "没有找到依据" in answer
        results.append({
            "id": case["id"], "tools": tool_names, "routed": tool_names == expected_tools,
            "expected_refusal": case["refusal"], "refused": refused,
            "grounded_response": case["expected_text"] in answer,
        })
    return results


async def _compaction(case: dict) -> dict:
    observed = []

    def read_compacted_context(messages, _tools):
        observed[:] = [str(message.content) for message in messages]
        summary = "\n".join(text for text in observed if "[历史上下文摘要]" in text)
        return AIMessage(content="记录编号：" + "、".join(re.findall(r"\b[A-Z]{2,}-\d+\b", summary)))

    recent = [
        message_type(content=text)
        for message_type, text in zip((AIMessage, HumanMessage, AIMessage, HumanMessage), case["recent"])
    ]
    graph = build_agent_graph(OfflineModel(read_compacted_context), [], workspace_memory_path="")
    inputs = {
        "messages": [
            HumanMessage(content=case["old_fact"]),
            AIMessage(content="Recorded. " + "General discussion about the schedule and agenda. " * 1000),
            *recent,
        ],
        "context_budget_tokens": 1000,
    }
    events = [event async for event in graph.astream(inputs, stream_mode="custom")]
    compaction = next((event for event in events if event["type"] == "context_compacted"), {})
    answer = "".join(event.get("delta", "") for event in events if event["type"] == "token")
    fact_retained = case["key_fact"] in answer
    recent_retained = observed[-len(recent):] == case["recent"]
    before = compaction.get("before_tokens", 0)
    after = compaction.get("after_tokens", 0)
    return {
        "id": case["id"], "before_tokens": before, "after_tokens": after,
        "fact_retained": fact_retained, "recent_retained": recent_retained,
        "passed": before > 1000 >= after > 0 and fact_retained and recent_retained,
    }


async def _approval(case: dict, path: Path) -> dict:
    executed = []
    interpreter = CodeInterpreter(mode="local")

    def record_code(code: str) -> str:
        executed.append(code)
        content, _, ok = interpreter.execute(code)
        if not ok:
            raise ToolException(content)
        return content

    def tool_reply(messages, _tools):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content=messages[-1].content)
        return _call("code_interpreter", {"code": case["code"]}, "code")

    code_tool = StructuredTool.from_function(
        record_code, name="code_interpreter", description="Run a local arithmetic example.",
    )
    model = OfflineModel(tool_reply)
    config = {"configurable": {"thread_id": f"eval-{case['id']}"}}
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        graph = build_agent_graph(model, [code_tool], checkpointer=saver, workspace_memory_path="")
        paused = await graph.ainvoke({
            "messages": [HumanMessage(content="请运行这个算术示例。")],
            "approval_mode": "ask_sensitive",
        }, config)
    interrupts = paused.get("__interrupt__", ())
    if not interrupts:
        return {"id": case["id"], "paused_before_execution": False, "passed": False}

    pending = interrupts[0]
    paused_before_execution = (
        not executed and pending.value.get("risk") == "high"
        and pending.value.get("args") == {"code": case["code"]}
    )
    decision = {"decision": case["decision"], "reason": case.get("reason", "")}
    if case["decision"] == "edit":
        decision["edited_args"] = {"code": case["edited_code"]}
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        graph = build_agent_graph(model, [code_tool], checkpointer=saver, workspace_memory_path="")
        result = await graph.ainvoke(Command(resume={pending.id: decision}), config)

    tool_result = next((message for message in reversed(result["messages"]) if isinstance(message, ToolMessage)), None)
    expected_code = case["expected_code"]
    if expected_code is None:
        completed_as_expected = (
            not executed and tool_result is not None and tool_result.status == "error"
            and case["reason"] in str(tool_result.content)
        )
    else:
        completed_as_expected = (
            executed == [expected_code] and tool_result is not None and tool_result.status == "success"
            and tool_result.content == case["expected_output"]
        )
    return {
        "id": case["id"], "paused_before_execution": paused_before_execution,
        "completed_as_expected": completed_as_expected,
        "passed": (
            paused_before_execution and completed_as_expected and not result.get("__interrupt__")
            and isinstance(result["messages"][-1], AIMessage) and not result["messages"][-1].tool_calls
        ),
    }


async def _loop(case: dict) -> dict:
    executed = []
    attempted = 0

    def echo(text: str) -> str:
        executed.append(text)
        return text

    def repeat(messages, _tools):
        nonlocal attempted
        if isinstance(messages[-1], ToolMessage) and messages[-1].status == "error":
            return AIMessage(content="收到中止提示，结束。")
        attempted += 1
        return _call("echo", {"text": case["text"]}, f"echo-{attempted}")

    echo_tool = StructuredTool.from_function(echo, name="echo", description="Return the supplied text.")
    graph = build_agent_graph(OfflineModel(repeat), [echo_tool], workspace_memory_path="")
    try:
        result = await graph.ainvoke({"messages": [HumanMessage(content="请重复回显这段文字。")]})
    except GraphRecursionError:
        return {
            "id": case["id"], "attempted": attempted, "executed": len(executed),
            "termination_reason": "recursion_limit", "passed": False,
        }
    blocked = next((msg for msg in result["messages"] if isinstance(msg, ToolMessage) and msg.status == "error"), None)
    return {
        "id": case["id"], "attempted": attempted, "executed": len(executed),
        "termination_reason": result["telemetry"]["termination_reason"],
        "passed": (
            blocked is not None and attempted == case["first_blocked_attempt"]
            and executed == [case["text"]] * (attempted - 1)
            and result["telemetry"]["termination_reason"] == "loop_guard"
            and isinstance(result["messages"][-1], AIMessage) and not result["messages"][-1].tool_calls
        ),
    }


def _memory_decay(path: Path) -> list[dict]:
    memory = MemoryManager(db_path=path, use_embeddings=False)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    halfway = start + timedelta(days=7)
    later = start + timedelta(days=21)
    plain = memory.create_memory("普通事实", "fact", importance=0.5, now=start)
    repeated = memory.create_memory("复习事实", "fact", importance=0.5, now=start)
    pinned = memory.create_memory("核心约束", "constraint", pinned=True, now=start)
    reinforced = memory.reinforce_memory(repeated["id"], now=start)
    before = compute_retention(plain, halfway)
    after = compute_retention(reinforced, halfway)
    sweep = memory.apply_decay_sweep(later)
    items = {item["id"]: item for item in memory.list_memories(status="all", now=later)["items"]}
    archived = items[plain["id"]]["status"] == "archived"
    retained = items[pinned["id"]]["retention"]
    restored = memory.reinforce_memory(plain["id"], now=later)
    return [
        {"id": "decay", "detail": f"{before:.1%} · 休眠 {sweep['archived_count']} 条",
         "passed": abs(before - 0.5) < 1e-9 and archived and sweep["archived_count"] == 1},
        {"id": "pinned", "detail": f"留存 {retained:.1%}",
         "passed": retained == 1 and items[pinned["id"]]["status"] == "active"},
        {"id": "reinforce", "detail": f"同期留存 {before:.1%} → {after:.1%}",
         "passed": after > before and items[repeated["id"]]["status"] == "active"
         and restored["status"] == "active" and restored["retention"] == 1},
    ]


async def _harness(dataset: dict, path: Path, search: KnowledgeSearch) -> dict:
    routing = await _routing(dataset["routing"], search)
    compaction = [await _compaction(case) for case in dataset["compaction"]]
    approval = [await _approval(case, path) for case in dataset["approvals"]]
    loop = [await _loop(case) for case in dataset["loops"]]
    memory_decay = _memory_decay(path.with_name("memories.sqlite"))
    return {
        "tool_routing_accuracy": _rate(case["routed"] for case in routing),
        "refusal_accuracy": _rate(case["refused"] == case["expected_refusal"] for case in routing),
        "grounded_response_accuracy": _rate(case["grounded_response"] for case in routing),
        "compaction_pass": _rate(case["passed"] for case in compaction),
        "approval_guard_pass": _rate(case["passed"] for case in approval),
        "loop_guard_pass": _rate(case["passed"] for case in loop),
        "memory_decay_pass": _rate(case["passed"] for case in memory_decay),
        "cases": {"routing": routing, "compaction": compaction, "approval": approval, "loop": loop,
                  "memory_decay": memory_decay},
    }


def _source_counts(dataset: dict) -> dict[str, int]:
    counts = Counter()
    ids = set()
    for group in CASE_GROUPS:
        for case in dataset[group]:
            source = case["source"]
            if source not in {"seed", "business", "todo"}:
                raise ValueError(f"Unknown source in {case['id']}")
            if case["category"] not in {"single_kb", "cross_kb", "refusal", "tool_routing", "timeliness_security"}:
                raise ValueError(f"Unknown category in {case['id']}")
            if case["id"] in ids:
                raise ValueError(f"Duplicate case ID: {case['id']}")
            ids.add(case["id"])
            counts[source] += 1
    return {source: counts[source] for source in ("seed", "todo", "business")}


def _offline_report(path: Path, checks: dict[str, float]) -> dict:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    counts = _source_counts(dataset)
    for group in CASE_GROUPS:
        dataset[group] = [case for case in dataset[group] if case["source"] != "todo"]
    embeddings = OfflineEmbeddings()
    kb_dir = path / "synthetic-index"
    _build_index(dataset, kb_dir, embeddings=embeddings)
    retrieval = _retrieval(dataset, kb_dir, embeddings)
    routing_dir = path / "routing-index"
    _build_index(dataset, routing_dir, lexical_only=True)
    search = KnowledgeSearch(kb_dir=routing_dir, online_rerank=False)
    harness = asyncio.run(_harness(dataset, path / "harness.sqlite", search))
    return {
        "dataset_version": dataset["version"], "counts_by_source": counts,
        "business_coverage_rate": counts["business"] / sum(counts.values()),
        "synthetic_only": True, "retrieval": retrieval, "harness": harness,
        "offline_ci": {**checks, **{name: harness[name] for name in GUARDS}},
        "requires_live_model": {name: OFFLINE_NA for name in (*LIVE_MINIMUMS, "p95_ttft_ms")},
    }


def run_offline_eval(*, work_dir: str | Path | None = None) -> dict:
    from eval.offline_checks import run_isolated_eval

    return run_isolated_eval(work_dir=work_dir)


def failed_gates(report: dict, *, live: bool) -> list[str]:
    failed = [k for k in OFFLINE_GATES if report["offline_ci"].get(k) != 1.0]
    if live:
        metrics = report["requires_live_model"]
        for name, minimum in LIVE_MINIMUMS.items():
            value = metrics.get(name)
            if type(value) not in (int, float) or not minimum <= value <= 1:
                failed.append(name)

        conditions = report.get("measurement_conditions", {})
        breakdown = conditions.get("latency_breakdown")
        name = "p95_ttft_ms" if breakdown is None else "p95_generation_ttft_ms"
        maximum = MAX_P95_TTFT_MS if breakdown is None else MAX_GENERATION_P95_TTFT_MS
        value = (metrics if breakdown is None else breakdown).get(name)
        if type(value) not in (int, float) or not 0 < value <= maximum:
            failed.append(name)

        if breakdown is not None:
            for name, maximum in (
                ("direct_p95_ttft_ms", MAX_DIRECT_P95_TTFT_MS),
                ("rag_p95_ttft_ms", MAX_RAG_P95_TTFT_MS),
            ):
                value = breakdown.get(name)
                if value is not None and (type(value) not in (int, float) or not 0 <= value <= maximum):
                    failed.append(name)

        if conditions.get("error_count", 0) > 0:
            failed.append("live_error_count")
    return failed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="Fail if a required gate misses its threshold")
    parser.add_argument("--live", action="store_true", help="Measure the configured model on labeled questions")
    parser.add_argument("--dataset", type=Path, default=None, help="Path to an alternative eval dataset JSON")
    args = parser.parse_args(argv)
    global DATASET
    if args.dataset is not None:
        DATASET = args.dataset.expanduser().resolve()
        if not DATASET.is_file():
            parser.error(f"dataset not found: {DATASET}")
        os.environ["STERLET_EVAL_DATASET"] = str(DATASET)
    if args.live:
        from eval.live import require_live_key, run_live_eval

        try:
            require_live_key()
        except ValueError as exc:
            parser.error(str(exc))
    report = run_offline_eval()
    if args.live:
        report.update(run_live_eval(json.loads(DATASET.read_text(encoding="utf-8"))))
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.strict and (failed := failed_gates(report, live=args.live)):
        print("Failed gates: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
