"""Agent Loop 离线验证：不需要真实 LLM、API Key 或向量库。

运行：
    python -m unittest discover -s tests -v

用脚本化的假模型 + 无害 echo 工具，验证 LangGraph 的编排行为：
1. 模型产出 tool_calls 时，tools_condition 路由到 ToolNode 并执行工具；
2. ToolMessage 回灌后再次进入 agent 节点，由模型给出最终回答；
3. 无 tool_calls 时图直接结束；
4. system_prompt 被注入首轮消息。
"""

import asyncio
import sys
import unittest
from contextlib import aclosing
from contextvars import ContextVar
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from agent.graph import build_agent_graph
from agent.harness import new_telemetry


def echo(text: str) -> str:
    """无副作用的测试工具。"""
    return f"echo:{text}"


def make_tools():
    return [
        StructuredTool.from_function(
            func=echo,
            name="echo",
            description="回显输入文本，用于验证工具调用链路",
        )
    ]


class ScriptedModel:
    """按脚本依次返回 AIMessage，不联网、不调用真实模型。"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.bound_tools = None
        self.seen_messages = []

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    async def astream(self, messages):
        self.seen_messages.append(list(messages))
        yield self.replies.pop(0)


class AgentLoopTest(unittest.TestCase):
    def test_corrected_tool_turn_filters_unpublished_citations_in_stream_and_state(self):
        model = ScriptedModel([
            AIMessage(content="草稿 [3]"),
            AIMessage(content="", tool_calls=[{"name": "echo", "args": {"text": "hello"}, "id": "echo"}]),
            AIMessage(content="回答 [9]。保留 [2](https://example.org)"),
        ])
        graph = build_agent_graph(model, make_tools())

        async def collect():
            return [event async for event in graph.astream(
                {"messages": [HumanMessage(content="核查")]}, stream_mode=["custom", "values"],
            )]

        text = ""
        for mode, event in asyncio.run(collect()):
            if mode == "values":
                final = event
            elif event["type"] == "token_reset":
                text = ""
            elif event["type"] == "token":
                text += event["delta"]
        self.assertEqual(text, "回答 。保留 [2](https://example.org)")
        self.assertEqual(final["messages"][-1].content, text)
        self.assertEqual(final["telemetry"]["llm_calls"], 3)

    def test_oversized_citation_number_does_not_abort_turn(self):
        model = ScriptedModel([AIMessage(content="草稿 [" + "9" * 5000 + "]"), AIMessage(content="更正")])
        graph = build_agent_graph(model, make_tools())
        result = asyncio.run(graph.ainvoke({"messages": [HumanMessage(content="核查")]}))
        self.assertEqual(result["messages"][-1].content, "更正")

    def test_stream_publishes_text_and_resets_it_before_tool_call_finishes(self):
        async def stream_events():
            read_draft = asyncio.Event()
            read_reset = asyncio.Event()

            class StreamingModel(ScriptedModel):
                async def astream(self, messages):
                    if isinstance(messages[-1], ToolMessage):
                        yield AIMessageChunk(content="最终")
                        yield AIMessageChunk(content="回答")
                        return
                    yield AIMessageChunk(content="先输出的草稿")
                    await read_draft.wait()
                    yield AIMessageChunk(content="", tool_call_chunks=[
                        {"name": "echo", "args": '{"text":', "id": "echo-1", "index": 0},
                    ])
                    await read_reset.wait()
                    yield AIMessageChunk(content="调用时的文字", tool_call_chunks=[
                        {"name": None, "args": '"hello"}', "id": None, "index": 0},
                    ])

            graph = build_agent_graph(StreamingModel([]), make_tools())
            inputs = {"messages": [HumanMessage(content="请回显 hello")]}
            async with asyncio.timeout(5), aclosing(graph.astream(inputs, stream_mode="custom")) as events:
                self.assertEqual(await anext(events), {
                    "type": "status", "stage": "answering", "message": "正在输出回答",
                })
                self.assertEqual(await anext(events), {
                    "type": "token", "delta": "先输出的草稿", "answer": "先输出的草稿",
                })
                read_draft.set()
                self.assertEqual(await anext(events), {"type": "token_reset"})
                read_reset.set()
                return [event async for event in events]

        events = asyncio.run(stream_events())
        self.assertEqual([event["type"] for event in events], [
            "status", "tool_start", "tool_end", "status", "token", "token",
        ])
        self.assertEqual(events[1]["input"], {"text": "hello"})
        self.assertEqual(events[2]["preview"], "echo:hello")
        self.assertEqual([event["delta"] for event in events[-2:]], ["最终", "回答"])

    def test_loop_guard_fallback_emits_status_before_token(self):
        class GuardModel(ScriptedModel):
            async def astream(self, messages):
                yield AIMessage(content="", tool_calls=[{
                    "name": "echo", "args": {"text": "again"}, "id": "guard-1",
                    "type": "tool_call",
                }])

        telemetry = new_telemetry()
        telemetry["termination_reason"] = "loop_guard"
        graph = build_agent_graph(GuardModel([]), make_tools())
        inputs = {
            "messages": [HumanMessage(content="测试兜底")],
            "telemetry": telemetry,
        }

        async def collect():
            return [event async for event in graph.astream(inputs, stream_mode="custom")]

        events = asyncio.run(collect())
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0], {
            "type": "status", "stage": "answering", "message": "正在输出回答",
        })
        self.assertEqual(events[1]["type"], "token")
        self.assertEqual(events[1]["delta"], "重复工具调用已停止，无法继续核实所需信息。")

    def test_general_scope_never_exposes_or_runs_knowledge_search(self):
        executed_queries = []
        bound_tool_names = []

        def private_search(text: str) -> str:
            executed_queries.append(text)
            return "私有记录"

        private_tool = StructuredTool.from_function(
            private_search, name="knowledge_search", description="测试知识库",
        )
        call = {"name": "knowledge_search", "args": {"text": "测试"}, "id": "private-1"}

        class ScopedModel(ScriptedModel):
            def bind_tools(self, tools):
                bound = ScopedModel(self.replies)
                bound.bound_tools = [tool.name for tool in tools]
                return bound

            async def astream(self, messages):
                bound_tool_names.append(self.bound_tools)
                self_prompt = messages[0].content
                if "[当前可用知识库清单]" in self_prompt or "禁止检索私有知识库" not in self_prompt:
                    raise AssertionError(self_prompt)
                async for reply in super().astream(messages):
                    yield reply

        model = ScopedModel([AIMessage(content="", tool_calls=[call]), AIMessage(content="通用回答")])
        graph = build_agent_graph(model, [private_tool, *make_tools()])
        result = asyncio.run(graph.ainvoke({
            "messages": [HumanMessage(content="通用问题")], "kb_scope": [":none"],
        }))
        self.assertEqual(bound_tool_names, [["echo"], ["echo"]])
        self.assertEqual(executed_queries, [])
        self.assertEqual(result["messages"][-2].status, "error")
        self.assertEqual(result["messages"][-1].content, "通用回答")

    def test_empty_scoped_catalog_and_disabled_scope(self):
        for scope in (["missing"], ["__none__", "all"]):
            with self.subTest(scope=scope):
                model = ScriptedModel([AIMessage(content="好")])
                graph = build_agent_graph(model, make_tools())
                asyncio.run(graph.ainvoke({
                    "messages": [HumanMessage(content="测试")], "kb_scope": scope,
                    "kb_catalog": [{"kb_name": "hidden", "kb_info": "private", "doc_count": 2}],
                }))
                prompt = model.seen_messages[0][0].content
                self.assertNotIn("hidden", prompt)
                if "__none__" in scope:
                    self.assertNotIn("[当前可用知识库清单]", prompt)
                    self.assertIn("禁止检索私有知识库", prompt)
                else:
                    self.assertIn("[当前可用知识库清单]", prompt)
                    self.assertIn("当前没有可用的私有知识库", prompt)

    def test_evidence_is_numbered_across_tool_calls(self):
        def evidence(text: str):
            return f"[1] {text}", {"citations": [{"index": 1, "source": text}]}

        tool = StructuredTool.from_function(
            evidence, name="evidence", description="返回一条引用证据",
            response_format="content_and_artifact",
        )
        calls = [
            {"name": "evidence", "args": {"text": source}, "id": source, "type": "tool_call"}
            for source in ("source-a", "source-b")
        ]
        model = ScriptedModel([
            AIMessage(content="工具调用前的草稿", tool_calls=calls),
            AIMessage(content="参考 [1] 和 [2]。"),
        ])
        graph = build_agent_graph(model, [tool])

        async def stream_events():
            return [event async for event in graph.astream(
                {"messages": [HumanMessage(content="请找证据")]}, stream_mode="custom"
            )]

        events = asyncio.run(stream_events())
        evidence_event = next(event for event in events if event["type"] == "citations")
        self.assertEqual(evidence_event["items"], [
            {"index": 1, "source": "source-a"}, {"index": 2, "source": "source-b"},
        ])
        self.assertEqual(model.seen_messages[-1][-1].content, "[2] source-b")
        self.assertEqual([event["delta"] for event in events if event["type"] == "token"], ["参考 [1] 和 [2]。"])

    def test_read_only_tools_overlap_and_publish_ordered_evidence(self):
        async def run():
            release_first = asyncio.Event()
            caller = ContextVar("test_tool_caller", default="missing")
            caller.set("tenant-a")
            seen = {}

            def evidence(text: str, config: RunnableConfig):
                seen[text] = (caller.get(), config["configurable"]["kb_scope"])
                caller.set(text)
                return f"[1] {text}", {"citations": [{"index": 1, "source": text}]}

            async def slower_evidence(text: str, config: RunnableConfig):
                result = evidence(text, config)
                try:
                    await asyncio.wait_for(release_first.wait(), timeout=2)
                except TimeoutError:
                    pass
                return result

            slow = StructuredTool.from_function(
                coroutine=slower_evidence, name="knowledge_search", description="第一条证据",
                response_format="content_and_artifact",
            )
            fast = StructuredTool.from_function(
                evidence, name="read_evidence", description="第二条证据", metadata={"risk": "read"},
                response_format="content_and_artifact",
            )
            calls = [
                {"name": tool.name, "args": {"text": source}, "id": source}
                for tool, source in ((slow, "source-a"), (fast, "source-b"))
            ]
            model = ScriptedModel([AIMessage(content="", tool_calls=calls), AIMessage(content="依据 [1] 和 [2]")])
            graph = build_agent_graph(model, [slow, fast])
            inputs = {"messages": [HumanMessage(content="找证据")], "kb_scope": ["visible"]}
            ends, states = [], []
            async for mode, event in graph.astream(inputs, stream_mode=["custom", "values"]):
                if mode == "values":
                    states.append(event)
                elif event["type"] == "tool_end":
                    ends.append(event["call_id"])
                    if event["call_id"] == "source-b":
                        release_first.set()

            final = states[-1]
            self.assertEqual(ends, ["source-b", "source-a"])
            self.assertEqual(seen, {"source-a": ("tenant-a", ["visible"]), "source-b": ("tenant-a", ["visible"])})
            self.assertEqual(caller.get(), "tenant-a")
            self.assertEqual([step["call_id"] for step in final["steps"]], ["source-a", "source-b"])
            self.assertEqual(final["telemetry"]["tool_calls"], 2)
            self.assertEqual([item["source"] for item in final["citations"]], ["source-a", "source-b"])
            self.assertEqual([item["index"] for item in final["citations"]], [1, 2])
            self.assertEqual([message.content for message in model.seen_messages[-1][-2:]], ["[1] source-a", "[2] source-b"])

        asyncio.run(run())

    def test_batch_with_approval_runs_one_tool_at_a_time(self):
        async def run():
            executed = []

            def record(text: str) -> str:
                executed.append(text)
                return text

            auto = StructuredTool.from_function(
                record, name="auto_read", description="直接读取", metadata={"risk": "read"},
            )
            ask = StructuredTool.from_function(
                record, name="approved_read", description="审批后读取",
                metadata={"risk": "read", "approval_policy": "ask"},
            )
            calls = [
                {"name": tool.name, "args": {"text": text}, "id": text}
                for tool, text in ((auto, "before"), (ask, "pending"), (auto, "after"))
            ]
            model = ScriptedModel([AIMessage(content="", tool_calls=calls), AIMessage(content="完成")])
            graph = build_agent_graph(model, [auto, ask], checkpointer=InMemorySaver())
            config = {"configurable": {"thread_id": "mixed-tool-approval"}}
            paused = await graph.ainvoke({"messages": [HumanMessage(content="读三条数据")]}, config)
            pending, = paused["__interrupt__"]
            self.assertEqual(pending.value["call_id"], "pending")
            self.assertEqual(executed, ["before"])

            final = await graph.ainvoke(Command(resume={pending.id: {"decision": "approve"}}), config)
            self.assertEqual(executed, ["before", "pending", "after"])
            self.assertEqual([step["call_id"] for step in final["steps"]], executed)
            self.assertEqual(final["telemetry"]["approvals_requested"], 1)
            self.assertEqual(final["telemetry"]["tool_calls"], 3)

        asyncio.run(run())

    def test_batch_with_loop_guard_does_not_run_tools_after_repetition_limit(self):
        executed = []

        def read(text: str) -> str:
            executed.append(text)
            return text

        tool = StructuredTool.from_function(read, name="read", description="读取数据", metadata={"risk": "read"})
        calls = [
            {"name": tool.name, "args": {"text": text}, "id": f"read-{index}"}
            for index, text in enumerate(("repeat", "repeat", "repeat", "different"))
        ]
        model = ScriptedModel([AIMessage(content="", tool_calls=calls), AIMessage(content="完成")])
        graph = build_agent_graph(model, [tool])
        final = asyncio.run(graph.ainvoke({"messages": [HumanMessage(content="测试重复")]}))

        self.assertEqual(executed, ["repeat", "repeat"])
        self.assertEqual([step["status"] for step in final["steps"]], ["ok", "ok", "error", "error"])
        self.assertEqual(final["telemetry"]["tool_calls"], 2)
        self.assertEqual(final["telemetry"]["termination_reason"], "loop_guard")

    def test_model_settings_are_forwarded(self):
        from config.setting import TIME_OUT

        model = ScriptedModel([AIMessage(content="直接回答")])
        with patch("langchain_openai.ChatOpenAI", return_value=model) as constructor:
            graph = build_agent_graph(
                tool_list=make_tools(), temperature=0.17, max_tokens=99, recursion_limit=7
            )

        self.assertEqual(constructor.call_args.kwargs["temperature"], 0.17)
        self.assertEqual(constructor.call_args.kwargs["max_tokens"], 99)
        self.assertEqual(constructor.call_args.kwargs["timeout"], TIME_OUT)
        self.assertEqual(graph.config["recursion_limit"], 7)

    def test_recursion_limit_is_enforced_and_can_be_overridden(self):
        call = {"name": "echo", "args": {"text": "again"}, "id": "loop", "type": "tool_call"}
        replies = [AIMessage(content="", tool_calls=[call]) for _ in range(2)]
        replies.append(AIMessage(content="结束"))
        inputs = {"messages": [HumanMessage(content="测试循环")]}
        graph = build_agent_graph(ScriptedModel(replies), make_tools(), recursion_limit=2)
        with self.assertRaises(GraphRecursionError):
            asyncio.run(graph.ainvoke(inputs))

        graph = build_agent_graph(ScriptedModel(replies), make_tools(), recursion_limit=2)
        result = asyncio.run(graph.ainvoke(inputs, config={"recursion_limit": 8}))
        self.assertEqual(result["messages"][-1].content, "结束")

    def test_tool_call_then_final_answer(self):
        tool_call = {
            "name": "echo",
            "args": {"text": "hello"},
            "id": "call_1",
            "type": "tool_call",
        }
        model = ScriptedModel(
            [
                AIMessage(content="", tool_calls=[tool_call]),
                AIMessage(content="工具返回已处理"),
            ]
        )
        graph = build_agent_graph(
            model=model,
            tool_list=make_tools(),
            system_prompt="测试用系统提示",
        )

        result = asyncio.run(
            graph.ainvoke({"messages": [HumanMessage(content="请回显 hello")]})
        )
        messages = result["messages"]

        self.assertEqual(model.bound_tools[0].name, "echo")
        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(tool_messages[0].content, "echo:hello")
        self.assertEqual(messages[-1].content, "工具返回已处理")
        self.assertEqual(len(model.seen_messages), 2)
        self.assertIn("测试用系统提示", model.seen_messages[0][0].content)

    def test_no_tool_call_ends_immediately(self):
        model = ScriptedModel([AIMessage(content="直接回答")])
        graph = build_agent_graph(model=model, tool_list=make_tools())

        result = asyncio.run(
            graph.ainvoke({"messages": [HumanMessage(content="你好")]})
        )

        self.assertEqual(result["messages"][-1].content, "直接回答")
        self.assertEqual(len(model.seen_messages), 1)
        self.assertFalse(
            any(isinstance(m, ToolMessage) for m in result["messages"])
        )

    def test_empty_stream_reply_is_retried_once_transparently(self):
        model = ScriptedModel([AIMessage(content=""), AIMessage(content="第二次的回答")])
        graph = build_agent_graph(model, make_tools())

        async def stream_events():
            return [event async for event in graph.astream(
                {"messages": [HumanMessage(content="测试空流重试")]}, stream_mode=["custom", "values"],
            )]

        events = asyncio.run(stream_events())
        custom = [event for mode, event in events if mode == "custom"]
        final = [event for mode, event in events if mode == "values"][-1]
        self.assertEqual(custom, [
            {"type": "status", "stage": "answering", "message": "正在输出回答"},
            {"type": "token", "delta": "第二次的回答", "answer": "第二次的回答"},
        ])
        self.assertEqual(final["messages"][-1].content, "第二次的回答")
        self.assertEqual(len(model.seen_messages), 2)
        self.assertEqual(final["telemetry"]["llm_calls"], 2)

    def test_ungrounded_kb_answer_is_corrected_into_real_retrieval(self):
        def search(query: str):
            return "[1] 知识库：制度库｜来源：手册.md\n内容：员工可申请年假。", {
                "citations": [{"index": 1, "kb_name": "制度库", "source": "手册.md",
                               "snippet": "员工可申请年假。"}],
            }

        knowledge_tool = StructuredTool.from_function(
            search, name="knowledge_search", description="检索私有知识库",
            response_format="content_and_artifact",
        )
        search_call = {
            "name": "knowledge_search", "args": {"query": "年假"}, "id": "search-1", "type": "tool_call",
        }
        model = ScriptedModel([
            AIMessage(content="根据知识库，员工可以申请年假 [1]。"),
            AIMessage(content="", tool_calls=[search_call]),
            AIMessage(content="员工可以申请年假 [1]。"),
        ])
        graph = build_agent_graph(model, [knowledge_tool])

        async def stream_events():
            return [event async for event in graph.astream(
                {
                    "messages": [HumanMessage(content="年假怎么请？")],
                    "kb_catalog": [{"kb_name": "制度库", "kb_info": "内部制度", "doc_count": 3}],
                },
                stream_mode=["custom", "values"],
            )]

        events = asyncio.run(stream_events())
        custom = [event for mode, event in events if mode == "custom"]
        final = [event for mode, event in events if mode == "values"][-1]
        self.assertEqual([event["type"] for event in custom], [
            "status", "token", "token_reset", "status", "tool_start", "tool_end",
            "citations", "status", "token",
        ])
        self.assertEqual(custom[3]["stage"], "tool")
        self.assertEqual(
            [event["delta"] for event in custom if event["type"] == "token"],
            ["根据知识库，员工可以申请年假 [1]。", "员工可以申请年假 [1]。"],
        )
        # The turn ends with a real citation; the correction message never
        # enters the persistent history.
        self.assertEqual(final["messages"][-1].content, "员工可以申请年假 [1]。")
        self.assertEqual([c["index"] for c in final["citations"]], [1])
        self.assertEqual(
            [m.content for m in final["messages"] if isinstance(m, HumanMessage)],
            ["年假怎么请？"],
        )
        self.assertEqual(len(model.seen_messages), 3)
        self.assertIn("knowledge_search", model.seen_messages[1][-1].content)
        self.assertEqual(final["telemetry"]["llm_calls"], 3)
        self.assertTrue(final["telemetry"]["grounding_guard"])

    def test_plain_greeting_with_kbs_still_calls_model_once(self):
        def search(query: str):
            return "无结果", {"citations": []}

        knowledge_tool = StructuredTool.from_function(
            search, name="knowledge_search", description="检索私有知识库",
            response_format="content_and_artifact",
        )
        model = ScriptedModel([AIMessage(content="直接回答")])
        graph = build_agent_graph(model, [knowledge_tool])

        async def stream_events():
            return [event async for event in graph.astream(
                {
                    "messages": [HumanMessage(content="你好")],
                    "kb_catalog": [{"kb_name": "制度库", "kb_info": "内部制度", "doc_count": 3}],
                },
                stream_mode="custom",
            )]

        events = asyncio.run(stream_events())
        self.assertEqual([event["type"] for event in events], ["status", "token"])
        self.assertEqual(len(model.seen_messages), 1)
        self.assertEqual(model.seen_messages[0][-1].content, "你好")

    def test_entity_substitution_guard_rejects_equating_missing_entity_with_ours(self):
        def search(query: str):
            text = "[1] 知识库：论文｜来源：paper.pdf｜第7页\n内容：Table 3 compares the proposed PINN (Ours), MLP, and CNN."
            return text, {"citations": [{"index": 1, "kb_name": "论文", "source": "paper.pdf", "page": 7, "snippet": "Table 3 PINN"}]}

        knowledge_tool = StructuredTool.from_function(
            search, name="knowledge_search", description="检索私有知识库",
            response_format="content_and_artifact",
        )
        tool_call = {"name": "knowledge_search", "args": {"query": "第7页对比 Transformer 与 MLP CNN"}, "id": "s-1", "type": "tool_call"}
        model = ScriptedModel([
            AIMessage(content="", tool_calls=[tool_call]),
            AIMessage(content="根据第7页，Transformer（文中称为“Ours”）优于 MLP [1]。"),
            AIMessage(content="原文第7页并未提及 Transformer，实际对比的是 PINN（Ours）、MLP 与 CNN [1]。"),
        ])
        graph = build_agent_graph(model, [knowledge_tool])
        final = asyncio.run(graph.ainvoke({
            "messages": [HumanMessage(content="请总结第7页 Transformer 相比 MLP 的效果")],
            "kb_catalog": [{"kb_name": "论文", "kb_info": "锂电池论文", "doc_count": 1}],
        }))
        self.assertIn("并未提及 Transformer", final["messages"][-1].content)
        self.assertTrue(final["telemetry"]["entity_guard"])
        self.assertEqual(final["telemetry"]["llm_calls"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
