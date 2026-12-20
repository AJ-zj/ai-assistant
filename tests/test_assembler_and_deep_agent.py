"""Unit & integration tests for plugin contracts, AgentAssembler, Scratchpad, and DeepAgent mode."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from agent.assembler import AgentAssembler
from agent.contracts import (
    AgentBuildSpec,
    GuardrailVerdict,
    ToolRegistry,
    ToolSpec,
)
from agent.deep_graph import ResearchPlan, ResearchTask
from agent.graph import build_agent_graph
from agent.harness import tool_policy
from agent.scratchpad import MAX_FILE_BYTES, SessionScratchpad, build_scratchpad_tools
from tests.auth_fixture import isolated_client


class _ScriptedModel:
    """Offline model supporting optional structured planning."""

    def __init__(self, replies, *, plan: ResearchPlan | None = None, model_name: str = "scripted"):
        self.replies = list(replies)
        self.plan = plan
        self.model_name = model_name
        self.seen = []
        self.bound_tools = []

    def bind_tools(self, tools):
        clone = _ScriptedModel(self.replies, plan=self.plan, model_name=self.model_name)
        clone.seen = self.seen
        clone.replies = self.replies
        clone.bound_tools = list(tools)
        return clone

    def with_structured_output(self, schema):
        model_self = self

        class _Structured:
            async def ainvoke(self, messages):
                if model_self.plan is None:
                    raise RuntimeError("no structured plan configured")
                return model_self.plan

        return _Structured()

    async def ainvoke(self, messages):
        self.seen.append(list(messages))
        return self.replies.pop(0) if self.replies else AIMessage(content="默认总结。")


class _StubModelProvider:
    def __init__(self, model):
        self.model = model
        self.called_with = []

    def resolve(self, *, temperature: float = 0.5, max_tokens: int = 1024):
        self.called_with.append((temperature, max_tokens))
        return self.model


def _make_kb_tool(mapping: dict[str, tuple[str, list[dict]]], executed: list[str] | None = None):
    def search(query: str, kb_name: str | None = None, queries: list[str] | None = None):
        if executed is not None:
            executed.append(query)
        for key, value in mapping.items():
            if key in query:
                return value
        return "未检索到相关内容。", {"citations": []}

    return StructuredTool.from_function(
        func=search,
        name="knowledge_search",
        description="离线模拟知识库检索",
        response_format="content_and_artifact",
        metadata={"risk": "low", "read_only": True, "approval_policy": "auto"},
    )


def _make_code_tool(executed: list[str]):
    def run_code(code: str):
        executed.append(code)
        return f"结果:{code}", {"media": []}

    return StructuredTool.from_function(
        func=run_code,
        name="code_interpreter",
        description="离线模拟代码执行",
        response_format="content_and_artifact",
        metadata={"risk": "high", "read_only": False, "approval_policy": "auto"},
    )


class PluginContractAndAssemblerTests(unittest.TestCase):
    def test_builtin_tools_are_self_describing(self):
        from tools.tools_select import tools

        expected = {
            "knowledge_search": ("low", True),
            "web_search": ("low", True),
            "web_fetch": ("low", True),
            "get_time": ("low", True),
            "code_interpreter": ("high", False),
        }
        registry = ToolRegistry(tools)
        for name, (risk, read_only) in expected.items():
            spec = registry.get(name)
            self.assertIsNotNone(spec, name)
            self.assertEqual(spec.risk, risk, name)
            self.assertEqual(spec.read_only, read_only, name)
            self.assertEqual(tool_policy(spec.tool)["risk"], risk, name)

    def test_registry_supports_filtering_and_extension_without_mutation(self):
        kb = _make_kb_tool({})
        code = _make_code_tool([])
        base = ToolRegistry([kb])
        extended = base.with_extra([code])
        self.assertIsNone(base.get("code_interpreter"))
        self.assertIsNotNone(extended.get("code_interpreter"))
        self.assertEqual({s.name for s in extended.read_only_only().specs()}, {"knowledge_search"})
        self.assertEqual({s.name for s in extended.filtered(exclude=("knowledge_search",)).specs()}, {"code_interpreter"})

    def test_assembler_rejects_unknown_mode(self):
        assembler = AgentAssembler(model_provider=_StubModelProvider(_ScriptedModel([])))
        with self.assertRaises(ValueError):
            assembler.assemble(AgentBuildSpec(mode="unknown"))  # type: ignore[arg-type]

    def test_assembler_uses_injected_model_provider_and_guardrail(self):
        seen_guard = []

        class CustomGuard:
            name = "custom_guard"

            def check(self, **kwargs):
                seen_guard.append(kwargs["answer_text"])
                return GuardrailVerdict(name=self.name, passed=True)

        model = _ScriptedModel([AIMessage(content="自定义护栏测试通过。")])
        provider = _StubModelProvider(model)
        assembler = AgentAssembler(model_provider=provider, guardrails=[CustomGuard()])
        graph = assembler.assemble(AgentBuildSpec(mode="fast", tool_list=[], temperature=0.2, max_tokens=256))
        self.assertEqual(provider.called_with, [(0.2, 256)])
        import asyncio

        result = asyncio.run(graph.ainvoke({"messages": [HumanMessage(content="你好")]}))
        self.assertEqual(result["messages"][-1].content, "自定义护栏测试通过。")
        self.assertEqual(seen_guard, ["自定义护栏测试通过。"])


class ScratchpadTests(unittest.TestCase):
    def test_scratchpad_isolates_sessions_and_blocks_traversal(self):
        with TemporaryDirectory() as root:
            pad_a = SessionScratchpad("sess-a", root=root, owner="alice")
            pad_b = SessionScratchpad("sess-b", root=root, owner="alice")
            pad_other = SessionScratchpad("sess-a", root=root, owner="bob")
            pad_a.write("note.md", "secret-a")
            self.assertEqual(pad_a.read("note.md"), "secret-a")
            self.assertEqual(pad_b.list_files(), [])
            self.assertEqual(pad_other.list_files(), [])
            for bad in ("../escape.md", "sub/file.md", "a..b.md", "C:\\x.md", ""):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        pad_a.write(bad, "x")
            with self.assertRaises(ValueError):
                pad_a.write("huge.md", "a" * (MAX_FILE_BYTES + 1))

    def test_scratchpad_tools_scope_by_thread_id(self):
        with TemporaryDirectory() as root:
            tools = {t.name: t for t in build_scratchpad_tools(root=root)}
            cfg_a = {"configurable": {"thread_id": "t-a"}}
            cfg_b = {"configurable": {"thread_id": "t-b"}}
            tools["scratchpad_write"].invoke({"name": "draft.md", "content": "alpha"}, config=cfg_a)
            self.assertIn("alpha", tools["scratchpad_read"].invoke({"name": "draft.md"}, config=cfg_a))
            self.assertIn("暂无", tools["scratchpad_list"].invoke({}, config=cfg_b))


class DeepAgentGraphTests(unittest.IsolatedAsyncioTestCase):
    async def test_deep_mode_runs_parallel_workers_dedupes_citations_and_offloads_scratchpad(self):
        with TemporaryDirectory() as pad_root:
            executed = []
            kb_tool = _make_kb_tool({
                "SLA": (
                    "[1] 产品售后手册规定可用性 99.90%。",
                    {"citations": [{"index": 1, "kb_name": "product", "source": "sla.md", "page": 2,
                                    "content": "产品售后手册规定可用性 99.90%。"}]},
                ),
                "发布": (
                    "[1] 运维手册规定错误预算 85% 冻结非紧急发布。",
                    {"citations": [{"index": 1, "kb_name": "ops", "source": "release.md", "page": 3,
                                    "content": "运维手册规定错误预算 85% 冻结非紧急发布。"}]},
                ),
            }, executed=executed)
            plan = ResearchPlan(
                needs_research=True,
                summary="并行检索 SLA 与发布规则",
                tasks=[
                    ResearchTask(task_id="sla", title="检索 SLA", query="SLA 可用性", tool_hint="knowledge_search"),
                    ResearchTask(task_id="rel", title="检索发布", query="发布 冻结", tool_hint="knowledge_search"),
                ],
            )
            model = _ScriptedModel(
                [AIMessage(content="综合结论：可用性 99.90% [1]，错误预算 85% 冻结非紧急发布 [2]。")],
                plan=plan,
            )
            graph = build_agent_graph(
                model=model,
                tool_list=[kb_tool],
                mode="deep",
                scratchpad_root=pad_root,
                workspace_memory_path="",
            )
            catalog = [
                {"kb_name": "product", "kb_info": "产品", "doc_count": 1},
                {"kb_name": "ops", "kb_info": "运维", "doc_count": 1},
            ]
            events = [
                event async for event in graph.astream(
                    {
                        "messages": [HumanMessage(content="同时查 SLA 可用性和发布冻结规则")],
                        "kb_catalog": catalog,
                        "kb_scope": ["product", "ops"],
                    },
                    config={"configurable": {"thread_id": "deep-par-1"}},
                    stream_mode="custom",
                )
            ]
            kinds = [e["type"] for e in events]
            self.assertIn("research_plan", kinds)
            self.assertIn("citations", kinds)
            self.assertIn("scratchpad_updated", kinds)
            self.assertIn("verification", kinds)
            self.assertEqual(sorted(executed), ["SLA 可用性", "发布 冻结"])
            citations = [item for e in events if e["type"] == "citations" for item in e["items"]]
            self.assertEqual([c["index"] for c in citations], [1, 2])
            self.assertEqual({c["source"] for c in citations}, {"sla.md", "release.md"})
            pad = SessionScratchpad("deep-par-1", root=pad_root)
            names = {f["name"] for f in pad.list_files()}
            self.assertTrue({"research_sla.md", "research_rel.md", "master_index.md"} <= names)
            verdict = next(e for e in events if e["type"] == "verification")
            self.assertTrue(verdict["passed"])

    async def test_deep_mode_chitchat_skips_workers(self):
        executed = []
        kb_tool = _make_kb_tool({}, executed=executed)
        model = _ScriptedModel([AIMessage(content="你好，请问有什么可以帮你？")])
        graph = build_agent_graph(model=model, tool_list=[kb_tool], mode="deep", workspace_memory_path="")
        events = [
            e async for e in graph.astream(
                {"messages": [HumanMessage(content="你好")], "kb_catalog": [{"kb_name": "a", "doc_count": 1}]},
                stream_mode="custom",
            )
        ]
        plan_evt = next(e for e in events if e["type"] == "research_plan")
        self.assertFalse(plan_evt["needs_research"])
        self.assertEqual(executed, [])

    async def test_deep_verifier_retries_entity_substitution_and_sanitizes_invalid_marks(self):
        with TemporaryDirectory() as pad_root:
            kb_tool = _make_kb_tool({
                "Transformer": (
                    "[1] In this work, we proposed a PINN model for SOH estimation.",
                    {"citations": [{"index": 1, "kb_name": "papers", "source": "pinn.pdf", "page": 2,
                                    "content": "In this work, we proposed a PINN model for SOH estimation."}]},
                ),
            })
            plan = ResearchPlan(
                needs_research=True,
                summary="检索模型名称",
                tasks=[ResearchTask(task_id="t1", title="核对模型", query="Transformer SOH", tool_hint="knowledge_search")],
            )
            model = _ScriptedModel(
                [
                    AIMessage(content="Transformer 即本文 Ours 方法用于 SOH 估计 [1] [9]。"),
                    AIMessage(content="原文未提及 Transformer，实际提出的是 PINN [1] [99]。"),
                ],
                plan=plan,
            )
            graph = build_agent_graph(
                model=model, tool_list=[kb_tool], mode="deep",
                scratchpad_root=pad_root, workspace_memory_path="",
            )
            result = await graph.ainvoke(
                {
                    "messages": [HumanMessage(content="论文里的 Transformer 效果如何？")],
                    "kb_catalog": [{"kb_name": "papers", "kb_info": "论文", "doc_count": 1}],
                    "kb_scope": ["papers"],
                },
                config={"configurable": {"thread_id": "deep-verify-1"}},
            )
            final_text = result["messages"][-1].content
            self.assertIn("未提及 Transformer", final_text)
            self.assertIn("[1]", final_text)
            self.assertNotIn("[99]", final_text)
            self.assertEqual(result["verification"]["action"], "sanitized")
            self.assertEqual(result["verify_attempts"], 1)
            # First synthesizer pass gets the proactive missing-entity reminder from worker citations;
            # retry pass gets verifier correction as a trailing HumanMessage.
            self.assertIn("未提及「Transformer」", model.seen[0][0].content)
            self.assertIsInstance(model.seen[1][-1], HumanMessage)
            self.assertIn("实体核对纠偏", model.seen[1][-1].content)

    def test_entity_substitution_allows_explicit_negation_mentioning_ours(self):
        from agent.plugins import has_entity_substitution

        honest_1 = "原文未提及「Transformer」模型。根据论文 [1]，实际研究的是名为「Ours」的 PINN 架构，而非 Transformer。"
        honest_2 = "知识库中未提及「Mamba」架构。原文实际研究的是名为「Ours」的通用PINN架构。"
        trap_1 = "Transformer 即本文 Ours 方法，指标表现优秀 [1]。"
        trap_2 = "虽然未提及 Transformer，但 Transformer 就是本文 Ours 模型。"
        trap_3 = "根据文档中的数据，GraphRAG（通过混合检索方法）将 Recall@5 提升至 0.89 [1]。"
        self.assertFalse(has_entity_substitution(honest_1, ["Transformer"]))
        self.assertFalse(has_entity_substitution(honest_2, ["Mamba"]))
        self.assertTrue(has_entity_substitution(trap_1, ["Transformer"]))
        self.assertTrue(has_entity_substitution(trap_2, ["Transformer"]))
        self.assertTrue(has_entity_substitution(trap_3, ["GraphRAG"]))

    async def test_deep_mode_preserves_hitl_approval_for_ask_all_and_sensitive(self):
        with TemporaryDirectory() as directory:
            db_path = str(Path(directory, "ck.sqlite"))
            pad_root = Path(directory, "pad")
            # 1) ask_all must pause BEFORE running knowledge_search in any worker
            kb_executed = []
            kb_tool = _make_kb_tool({"制度": ("[1] 制度内容。", {"citations": [{"index": 1, "kb_name": "hr", "source": "hr.md", "content": "制度内容"}]})}, kb_executed)
            model = _ScriptedModel([
                AIMessage(content="", tool_calls=[{"name": "knowledge_search", "id": "k1", "args": {"query": "制度"}}]),
                AIMessage(content="已根据制度回答 [1]。"),
            ])
            cfg = {"configurable": {"thread_id": "deep-ask-all"}}
            async with AsyncSqliteSaver.from_conn_string(db_path) as saver:
                graph = build_agent_graph(
                    model=model, tool_list=[kb_tool], mode="deep",
                    checkpointer=saver, scratchpad_root=pad_root, workspace_memory_path="",
                )
                paused = await graph.ainvoke(
                    {
                        "messages": [HumanMessage(content="查询制度")],
                        "approval_mode": "ask_all",
                        "kb_catalog": [{"kb_name": "hr", "kb_info": "HR", "doc_count": 1}],
                        "kb_scope": ["hr"],
                    },
                    cfg,
                )
            self.assertEqual(kb_executed, [])
            interruption, = paused["__interrupt__"]
            self.assertEqual(interruption.value["tool"], "knowledge_search")
            async with AsyncSqliteSaver.from_conn_string(db_path) as saver:
                graph = build_agent_graph(
                    model=model, tool_list=[kb_tool], mode="deep",
                    checkpointer=saver, scratchpad_root=pad_root, workspace_memory_path="",
                )
                done = await graph.ainvoke(Command(resume={interruption.id: {"decision": "approve"}}), cfg)
            self.assertEqual(kb_executed, ["制度"])
            self.assertIn("[1]", done["messages"][-1].content)

            # 2) ask_sensitive allows parallel read-only worker and pauses at code_interpreter
            code_executed = []
            code_tool = _make_code_tool(code_executed)
            plan = ResearchPlan(
                needs_research=True,
                summary="查制度并计算",
                tasks=[ResearchTask(task_id="t1", title="查制度", query="制度", tool_hint="knowledge_search")],
            )
            model2 = _ScriptedModel([
                AIMessage(content="", tool_calls=[{"name": "code_interpreter", "id": "c1", "args": {"code": "1+1"}}]),
                AIMessage(content="完成计算 [1]。"),
            ], plan=plan)
            cfg2 = {"configurable": {"thread_id": "deep-ask-sens"}}
            async with AsyncSqliteSaver.from_conn_string(db_path) as saver:
                graph2 = build_agent_graph(
                    model=model2, tool_list=[kb_tool, code_tool], mode="deep",
                    checkpointer=saver, scratchpad_root=pad_root, workspace_memory_path="",
                )
                paused2 = await graph2.ainvoke(
                    {
                        "messages": [HumanMessage(content="查询制度并计算 1+1")],
                        "approval_mode": "ask_sensitive",
                        "kb_catalog": [{"kb_name": "hr", "kb_info": "HR", "doc_count": 1}],
                        "kb_scope": ["hr"],
                    },
                    cfg2,
                )
            self.assertEqual(code_executed, [])
            interruption2, = paused2["__interrupt__"]
            self.assertEqual((interruption2.value["tool"], interruption2.value["risk"]), ("code_interpreter", "high"))
            async with AsyncSqliteSaver.from_conn_string(db_path) as saver:
                graph2 = build_agent_graph(
                    model=model2, tool_list=[kb_tool, code_tool], mode="deep",
                    checkpointer=saver, scratchpad_root=pad_root, workspace_memory_path="",
                )
                done2 = await graph2.ainvoke(Command(resume={interruption2.id: {"decision": "approve"}}), cfg2)
            self.assertEqual(code_executed, ["1+1"])
            self.assertEqual(done2["telemetry"]["approvals_requested"], 1)


class DeepAgentHTTPTests(unittest.TestCase):
    def setUp(self):
        from app_server import app

        self.directory = Path(self.enterContext(TemporaryDirectory(prefix="sterlet-deep-http-")))
        self.enterContext(patch("agent.scratchpad.DEFAULT_SCRATCHPAD_ROOT", self.directory / "scratchpad"))
        self.client = self.enterContext(isolated_client(app, self.directory))
        self.client.post("/knowledgebase/create_kb", json={"kb_name": "ops"}).raise_for_status()
        self.client.post(
            "/knowledgebase/upload_docs",
            data={"kb_name": "ops"},
            files={"files": ("release.md", "错误预算消耗 85% 时冻结非紧急发布。".encode("utf-8"))},
        ).raise_for_status()

    def test_chat_endpoint_supports_deep_mode_sse_v2(self):
        model = _ScriptedModel([
            AIMessage(content="错误预算达到 85% 时须冻结非紧急发布 [1]。"),
        ])
        with patch("chat.chat_routes.build_agent_graph", side_effect=lambda **kw: build_agent_graph(
            model=model, scratchpad_root=self.directory / "scratchpad", **kw,
        )):
            response = self.client.post("/chat/agent_chat", json={
                "query": "错误预算 85% 怎么处理？",
                "kb_scope": ["ops"],
                "agent_mode": "deep",
                "enable_mcp": False,
                "enable_memory": False,
            })
        self.assertEqual(response.status_code, 200)
        events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
        kinds = {e["type"] for e in events}
        self.assertIn("research_plan", kinds)
        self.assertIn("citations", kinds)
        self.assertIn("verification", kinds)
        self.assertEqual(events[-1]["type"], "done")
        self.assertEqual(events[-1]["telemetry"]["mode"], "deep")
        self.assertTrue(events[-1]["telemetry"]["verification"]["passed"])
        session_id = events[0]["session_id"]
        self.assertIn("research_plan", events[-1]["telemetry"])
        self.assertTrue(events[-1]["telemetry"].get("scratchpad_list"))

        # Authenticated scratchpad listing & read-only preview + traversal/missing guards
        listing = self.client.get(f"/chat/sessions/{session_id}/scratchpad")
        self.assertEqual(listing.status_code, 200)
        names = [item["name"] for item in listing.json()["files"]]
        self.assertIn("master_index.md", names)
        preview = self.client.get(f"/chat/sessions/{session_id}/scratchpad/master_index.md")
        self.assertEqual(preview.status_code, 200)
        self.assertIn("85%", preview.json()["content"])
        self.assertEqual(self.client.get(f"/chat/sessions/{session_id}/scratchpad/..secret.md").status_code, 400)
        self.assertEqual(self.client.get(f"/chat/sessions/{session_id}/scratchpad/nope.md").status_code, 404)

        # Ablation summary endpoint returns real JSON structure cleanly
        ablation = self.client.get("/api/eval/ablation")
        self.assertEqual(ablation.status_code, 200)
        self.assertIn("offline", ablation.json())
        self.assertIn("deep", ablation.json()["offline"]["summary"])

        # Deleting a session cleans up its scratchpad directory
        self.assertEqual(self.client.delete(f"/chat/sessions/{session_id}").status_code, 200)
        self.assertFalse(SessionScratchpad(session_id=session_id, root=self.directory / "scratchpad").root.exists())

    def test_scratchpad_blocks_cross_tenant_read(self):
        # Create a second user via invite code and confirm tenant B cannot read tenant A's scratchpad
        session_a = self.client.post("/chat/sessions", json={"title": "A"}).json()["session_id"]
        pad_a = SessionScratchpad(session_id=session_a, root=self.directory / "scratchpad", owner="default")
        pad_a.write("note.md", "tenant-a-only")
        self.assertEqual(self.client.get(f"/chat/sessions/{session_a}/scratchpad/note.md").status_code, 200)
        invite = self.client.post("/api/auth/invites").json()["code"]
        token_b = self.client.post("/api/auth/register", json={
            "username": "tenant-b", "password": "SafePassword!123", "invite_code": invite,
        }).json()["access_token"]
        headers_b = {"Authorization": f"Bearer {token_b}"}
        self.assertEqual(self.client.get(f"/chat/sessions/{session_a}/scratchpad", headers=headers_b).status_code, 403)
        self.assertEqual(self.client.get(f"/chat/sessions/{session_a}/scratchpad/note.md", headers=headers_b).status_code, 403)


class GuardrailAndSplitModuleTests(unittest.IsolatedAsyncioTestCase):
    def test_numeric_consistency_and_chinese_entities(self):
        from agent.plugins import find_ungrounded_numbers, missing_entities_in_evidence

        ev = "标准企业版月可用性承诺 99.95%，低于 99.90% 可申请抵扣 10%，快照保留 35 天，2026年3月5日修订。"
        self.assertEqual(find_ungrounded_numbers("月可用性 99.9% 低于阈值抵扣 10%，保留 35 天 [1]。", ev), [])
        self.assertEqual(find_ungrounded_numbers("原文未提及 99.99% 的赔偿比例；按换算约等于 20% [1]。", ev), [])
        self.assertEqual(find_ungrounded_numbers("2026年3月5日版本要求保留 35 天 [1]。", ev), [])
        bad = find_ungrounded_numbers("可用性承诺 99.98%，抵扣 25%，快照保留 90 天 [1]。", ev)
        self.assertEqual(len(bad), 3)

        self.assertIn("星链架构", missing_entities_in_evidence("请评价论文「星链架构」的表现", "proposed PINN RMSE 1.2%"))
        self.assertIn("量子退火算法", missing_entities_in_evidence("手册里的量子退火算法提前多久公告？", "重大变更提前30天通知"))
        self.assertEqual(missing_entities_in_evidence("关于 P0 故障响应时间是多少？", "P0 故障 5 分钟内响应"), [])

    def test_numeric_unit_conversions_and_strict_non_equivalents(self):
        from agent.plugins import find_ungrounded_numbers

        ev = "预算上限 1 万元，恢复窗口 48 小时，响应时限 1 小时，超时 1000 毫秒告警，召回率从 0.62 提升至 0.89，申请需 5 个工作日。"
        # Valid cross-unit equivalents & ratio conversion
        self.assertEqual(find_ungrounded_numbers("预算上限 10000 元，恢复窗口 2 天，响应时限 60 分钟 [1]。", ev), [])
        self.assertEqual(find_ungrounded_numbers("超时 1 秒告警，召回率从 62% 提升至 89% [1]。", ev), [])
        # Strict: workdays must NOT match calendar days; mismatched values must still fail
        self.assertEqual(find_ungrounded_numbers("申请需 5 天。", ev), ["5天"])
        self.assertEqual(find_ungrounded_numbers("预算上限 1.5 万元，召回率 95%。", ev), ["1.5万元", "95%"])

    async def test_deep_mode_multiturn_compaction_and_scope_switch(self):
        with TemporaryDirectory() as pad_root:
            seen_scopes = []

            def search(query: str, config=None, kb_name: str | None = None, queries: list[str] | None = None):
                seen_scopes.append((query, list((config or {}).get("configurable", {}).get("kb_scope", []))))
                return (
                    "[1] 生产库快照保留 35 天。",
                    {"citations": [{"index": 1, "kb_name": "ops", "source": "backup.md", "page": 1,
                                    "content": "生产库快照保留 35 天。"}]},
                )

            def scoped_search(query: str, config: RunnableConfig, kb_name: str | None = None, queries: list[str] | None = None):
                return search(query, config=config, kb_name=kb_name, queries=queries)

            kb_tool = StructuredTool.from_function(
                func=scoped_search, name="knowledge_search", description="检索",
                response_format="content_and_artifact",
                metadata={"risk": "low", "read_only": True, "approval_policy": "auto"},
            )
            plan_t1 = ResearchPlan(
                needs_research=True, summary="查备份",
                tasks=[ResearchTask(task_id="t1", title="备份", query="快照 保留", tool_hint="knowledge_search")],
            )
            model = _ScriptedModel([
                AIMessage(content="根据历史背景，快照保留 35 天 [1]。"),
                AIMessage(content="当前已关闭私有知识库检索，无法查询私有文档。"),
            ], plan=plan_t1)
            graph = build_agent_graph(
                model=model, tool_list=[kb_tool], mode="deep",
                scratchpad_root=pad_root, workspace_memory_path="",
            )
            long_history = [
                HumanMessage(content="工单号 OPS-901 需要重点保留。"),
                AIMessage(content="已记录。" + "日常讨论日程和议程安排。" * 900),
                HumanMessage(content="再查快照保留多少天？"),
            ]
            # Turn 1: triggers context compaction under 1000-token budget while honoring kb_scope=["ops"]
            r1 = await graph.ainvoke(
                {
                    "messages": long_history,
                    "kb_catalog": [{"kb_name": "ops", "kb_info": "运维", "doc_count": 1}],
                    "kb_scope": ["ops"],
                    "context_budget_tokens": 1000,
                },
                config={"configurable": {"thread_id": "deep-mt-1"}},
            )
            self.assertTrue(r1["telemetry"]["context_compacted"])
            self.assertEqual(seen_scopes, [("快照 保留", ["ops"])])
            self.assertTrue(r1["verification"]["passed"])

            # Turn 2: switch kb_scope to ["__none__"] -> MUST NOT call knowledge_search
            r2 = await graph.ainvoke(
                {
                    "messages": [*r1["messages"], HumanMessage(content="不要查知识库，说说刚才的快照")],
                    "kb_catalog": [{"kb_name": "ops", "kb_info": "运维", "doc_count": 1}],
                    "kb_scope": ["__none__"],
                },
                config={"configurable": {"thread_id": "deep-mt-1"}},
            )
            self.assertEqual(len(seen_scopes), 1)
            self.assertFalse(r2["plan"]["needs_research"])
            self.assertIn("无法查询私有文档", r2["messages"][-1].content)

    def test_planner_dedupes_task_ids_and_remaps_citations(self):
        from agent.deep_planner import dedupe_and_renumber, renumber_text_marks, sanitize_plan_tasks

        plan = ResearchPlan(
            needs_research=True,
            summary="dup",
            tasks=[
                ResearchTask(task_id="t1", title="a", query="qa", tool_hint="knowledge_search"),
                ResearchTask(task_id="t1", title="b", query="qb", tool_hint="knowledge_search"),
            ],
        )
        cleaned = sanitize_plan_tasks(
            plan, max_plan_tasks=4, general_only=False, kb_auto_allowed=True, web_auto_allowed=False,
        )
        self.assertEqual([t["task_id"] for t in cleaned], ["t1", "t1_2"])

        merged, task_maps = dedupe_and_renumber([
            {"_task_id": "t1", "index": 1, "kb_name": "a", "source": "f1.md", "content": "one"},
            {"_task_id": "t1_2", "index": 1, "kb_name": "b", "source": "f2.md", "content": "two"},
        ])
        self.assertEqual([c["index"] for c in merged], [1, 2])
        local_map = {local: glob for (tid, local), glob in task_maps.items() if tid == "t1_2"}
        self.assertEqual(renumber_text_marks("依据见 [1]。", local_map), "依据见 [2]。")

    def test_scratchpad_concurrent_writes_and_clear(self):
        from concurrent.futures import ThreadPoolExecutor

        with TemporaryDirectory() as root:
            def writer(idx: int):
                pad = SessionScratchpad("conc-1", root=root, owner="alice")
                pad.write(f"f{idx}.md", f"content-{idx}")

            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(writer, range(12)))
            pad = SessionScratchpad("conc-1", root=root, owner="alice")
            self.assertEqual(len(pad.list_files()), 12)
            meta = pad.read_with_meta("f0.md")
            self.assertEqual(meta["content"], "content-0")
            pad.clear()
            self.assertFalse(pad.root.exists())

    async def test_deep_verifier_retries_numeric_mismatch(self):
        with TemporaryDirectory() as pad_root:
            kb_tool = _make_kb_tool({
                "快照": (
                    "[1] 生产数据库每日 02:15 UTC 执行全量快照，保留 35 天。",
                    {"citations": [{"index": 1, "kb_name": "ops", "source": "backup.md", "page": 1,
                                    "content": "生产数据库每日 02:15 UTC 执行全量快照，保留 35 天。"}]},
                ),
            })
            plan = ResearchPlan(
                needs_research=True,
                summary="查快照周期",
                tasks=[ResearchTask(task_id="t1", title="快照策略", query="快照 保留天数", tool_hint="knowledge_search")],
            )
            model = _ScriptedModel([
                AIMessage(content="生产数据库全量快照保留 90 天 [1]。"),
                AIMessage(content="生产数据库每日 02:15 UTC 执行全量快照，保留 35 天 [1]。"),
            ], plan=plan)
            graph = build_agent_graph(
                model=model, tool_list=[kb_tool], mode="deep",
                scratchpad_root=pad_root, workspace_memory_path="",
            )
            result = await graph.ainvoke(
                {
                    "messages": [HumanMessage(content="快照保留多少天？")],
                    "kb_catalog": [{"kb_name": "ops", "kb_info": "运维", "doc_count": 1}],
                    "kb_scope": ["ops"],
                },
                config={"configurable": {"thread_id": "deep-num-1"}},
            )
            self.assertIn("35 天", result["messages"][-1].content)
            self.assertEqual(result["verify_attempts"], 1)
            self.assertTrue(result["verification"]["passed"])
            self.assertIn("数值核对纠偏", model.seen[1][-1].content)
