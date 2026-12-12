"""Offline graph, SQLite checkpoint, and HTTP approval regressions."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from agent.context_manager import assemble_and_compact_messages
from agent.graph import build_agent_graph
from app_server import app
from tests.auth_fixture import isolated_client
from config.prompt import AGENT_SYSTEM_PROMPT


def call(name, call_id, **args):
    return {"name": name, "id": call_id, "args": args}


class ScriptedModel:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.seen = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.seen.append(messages)
        return next(self.replies)


def make_tool(executed, name="code_interpreter"):
    def echo(code: str):
        executed.append(code)
        return f"[1] {code}", {"citations": [{"index": 1, "source": code}], "media": [{"url": f"/{code}"}]}

    return StructuredTool.from_function(
        echo, name=name, description="离线测试中记录输入", response_format="content_and_artifact",
    )


class HarnessGraphTest(unittest.IsolatedAsyncioTestCase):
    async def test_compaction_keeps_facts_and_recent_complete_tool_calls(self):
        planned = AIMessage(content="", tool_calls=[call("echo", "echo-1", code="测试")])
        output = ToolMessage(content="头部事实。" + "噪音" * 4000 + "尾部事实。", tool_call_id="echo-1")
        recent = [HumanMessage(content="最近的问题"), planned, output, AIMessage(content="最近回答")]
        inputs = [HumanMessage(content="项目编号是 CEDAR-39。"), HumanMessage(content="过时文字" * 2000), *recent]
        with TemporaryDirectory() as directory:
            Path(directory, "STERLET.md").write_text("项目术语以内部手册为准。", encoding="utf-8")
            context, info = assemble_and_compact_messages(
                inputs, workspace_memory_path=directory, context_budget_tokens=1000,
                tool_output_char_limit=220, tool_output_token_limit=220,
            )
        self.assertIn("项目术语", context[0].content)
        self.assertIn("[历史上下文摘要]", context[1].content)
        self.assertIn("CEDAR-39", context[1].content)
        self.assertEqual([context[-4], context[-3], context[-1]], [recent[0], planned, recent[-1]])
        short_tool_output = context[-2].content
        self.assertLessEqual(len(short_tool_output), 220)
        self.assertIn("头部事实", short_tool_output)
        self.assertIn("尾部事实", short_tool_output)
        self.assertIn("截断", short_tool_output)
        self.assertGreater(len(output.content), 8000)
        self.assertEqual(info["dropped_messages"], 2)
        self.assertLessEqual(info["after_tokens"], 1000)

        model = ScriptedModel(AIMessage(content="最终回答"))
        graph = build_agent_graph(model=model, tool_list=[])
        long_history = [HumanMessage(content="项目编号 CEDAR-39。" * 200)] * 7
        events = [event async for event in graph.astream(
            {"messages": [*long_history, HumanMessage(content="最新问题")], "context_budget_tokens": 1000},
            stream_mode="custom",
        )]
        compaction = next(event for event in events if event["type"] == "context_compacted")
        self.assertLess(compaction["after_tokens"], compaction["before_tokens"])
        self.assertEqual(model.seen[0][-1].content, "最新问题")

    async def test_large_tool_exchange_keeps_the_current_question(self):
        question = HumanMessage(content="请查 CURRENT-QUESTION-218 的时区和节假日例外。")
        history = [HumanMessage(content=f"旧议程 {index}。") for index in range(40)]
        context, info = assemble_and_compact_messages([
            *history, question, AIMessage(content="", tool_calls=[call("knowledge_search", "k", query="截止时间")]),
            ToolMessage(content="The requested cutoff is 17:00 UTC. " + "Unrelated appendix. " * 500, tool_call_id="k"),
        ], system_prompt=AGENT_SYSTEM_PROMPT, context_budget_tokens=1000)
        self.assertIn(question, context)
        self.assertTrue(any("17:00 UTC" in message.content for message in context))
        self.assertLessEqual(info["after_tokens"], 1000)

    async def test_loop_guard_stops_the_third_identical_call(self):
        executed = []
        replies = [AIMessage(content="", tool_calls=[call("echo", str(index), code="same")]) for index in range(3)]
        model = ScriptedModel(*replies, AIMessage(content="已停止重复调用"))
        graph = build_agent_graph(model=model, tool_list=[make_tool(executed, "echo")])
        result = await graph.ainvoke({"messages": [HumanMessage(content="测试循环")]})
        self.assertEqual(executed, ["same", "same"])
        self.assertEqual((result["messages"][-2].status, result["messages"][-1].content), ("error", "已停止重复调用"))
        self.assertIn("重复工具调用已拦截", result["messages"][-2].content)
        self.assertEqual(result["telemetry"]["termination_reason"], "loop_guard")
        self.assertEqual(result["telemetry"]["tool_calls"], 2)

    async def test_sqlite_resume_approve_edit_and_reject_after_reopen(self):
        with TemporaryDirectory() as directory:
            path = str(Path(directory, "checkpoints.sqlite"))
            for decision, expected in (("approve", ["original"]), ("edit", ["edited"]), ("reject", [])):
                with self.subTest(decision=decision):
                    executed = []
                    tool = make_tool(executed)
                    cfg = {"configurable": {"thread_id": decision}}
                    model = ScriptedModel(AIMessage(content="", tool_calls=[call(tool.name, "c-1", code="original")]))
                    async with AsyncSqliteSaver.from_conn_string(path) as saver:
                        graph = build_agent_graph(model=model, tool_list=[tool], checkpointer=saver)
                        paused = await graph.ainvoke({
                            "messages": [HumanMessage(content="请运行")], "approval_mode": "ask_sensitive",
                        }, cfg)
                    self.assertEqual(executed, [])
                    interruption, = paused["__interrupt__"]
                    self.assertEqual((interruption.value["risk"], interruption.value["call_id"]), ("high", "c-1"))
                    async with AsyncSqliteSaver.from_conn_string(path) as saver:
                        model = ScriptedModel(AIMessage(content="已处理审批结果"))
                        graph = build_agent_graph(model=model, tool_list=[tool], checkpointer=saver)
                        finished = await graph.ainvoke(Command(resume={interruption.id: {
                            "decision": decision, "edited_args": {"code": "edited"}, "reason": "本次不执行",
                        }}), cfg)
                    self.assertEqual(executed, expected)
                    self.assertEqual(finished["telemetry"]["approvals_requested"], 1)
                    if decision == "reject":
                        self.assertIn("本次不执行", model.seen[0][-1].content)


class HarnessHTTPTest(unittest.TestCase):
    def test_resume_catalog_uses_paused_scope_without_reverting_session_edit(self):
        for name in ("before", "after"):
            self.client.post("/knowledgebase/create_kb", json={"kb_name": name}).raise_for_status()
        tool = make_tool([])
        model = ScriptedModel(
            AIMessage(content="", tool_calls=[call(tool.name, "calc", code="1")]),
            AIMessage(content="完成"),
        )
        with patch("chat.chat_routes.build_agent_graph", side_effect=lambda **kw: build_agent_graph(
            model=model, **{**kw, "tool_list": [tool]},
        )):
            pause = self.events("/chat/agent_chat", {
                "query": "计算", "kb_scope": ["before"], "approval_mode": "ask_sensitive",
            })[-1]
            path = "/chat/sessions/" + pause["session_id"]
            self.client.patch(path, json={"kb_scope": ["after"]}).raise_for_status()
            self.events("/chat/approve", {"session_id": pause["session_id"], "decision": "approve"})
        self.assertIn('"kb_name": "before"', model.seen[-1][0].content)
        self.assertNotIn('"kb_name": "after"', model.seen[-1][0].content)
        self.assertEqual(self.client.get(path).json()["kb_scope"], ["after"])

    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory(prefix="sterlet-harness-")))
        self.enterContext(patch.dict(os.environ, {"SILICONFLOW_API_KEY": ""}))
        self.client = self.enterContext(isolated_client(app, directory))

    def events(self, path, payload):
        response = self.client.post(path, json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        return [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]

    def test_multiple_http_approvals_and_persisted_edited_evidence(self):
        executed = []
        tool = make_tool(executed)
        reply = AIMessage(content="", tool_calls=[call(tool.name, str(i), code=f"value{i}") for i in range(3)])
        model = ScriptedModel(reply, AIMessage(content="已根据工具结果完成。"))
        with patch("chat.chat_routes.build_agent_graph", side_effect=lambda **kwargs: build_agent_graph(
            model=model, **{**kwargs, "tool_list": [tool]},
        )):
            events = self.events("/chat/agent_chat", {"query": "请试三个计算", "approval_mode": "ask_sensitive"})
            pause = events[-1]
            self.assertEqual(pause["type"], "approval_required")
            self.assertEqual(executed, [])
            session_id = pause["session_id"]
            session_path = f"/chat/sessions/{session_id}"
            self.assertEqual(self.client.get(session_path).json()["messages"], [])
            pending_path = f"{session_path}?include_pending=true"
            reloaded = self.client.get(pending_path).json()
            self.assertEqual(reloaded["approval_required"], pause)
            self.assertEqual(reloaded["pending_turn"]["query"], "请试三个计算")
            self.assertEqual(self.client.get(pending_path, headers={"Origin": "https://other.example"}).status_code, 403)
            conflict = self.client.post("/chat/agent_chat", json={"query": "新问题", "session_id": session_id})
            self.assertEqual(conflict.status_code, 409)
            self.assertEqual(conflict.json()["detail"], pause)

            first_id = pause["interrupt_id"]
            for index, decision in enumerate(("approve", "edit", "reject")):
                self.assertEqual((pause["tool"], pause["call_id"], pause["risk"]), (tool.name, str(index), "high"))
                events = self.events("/chat/approve", {
                    "session_id": session_id, "interrupt_id": pause["interrupt_id"], "decision": decision,
                    "edited_args": {"code": "edited1"}, "reason": "不运行第三项",
                })
                self.assertIn("tool_start", [e["type"] for e in events])
                self.assertIn("tool_end", [e["type"] for e in events])
                pause = events[-1]
                if index < 2:
                    self.assertEqual(pause["type"], "approval_required")
                    self.assertEqual(self.client.get(session_path).json()["messages"], [])
                    reloaded = self.client.get(pending_path).json()
                    self.assertEqual(reloaded["approval_required"], pause)
                    self.assertEqual(len(reloaded["pending_turn"]["steps"]), index + 1)
                    stale = self.client.post("/chat/approve", json={
                        "session_id": session_id, "decision": "approve", "interrupt_id": first_id,
                    })
                    self.assertEqual(stale.status_code, 409)

            self.assertEqual((pause["type"], executed), ("done", ["value0", "edited1"]))
            self.assertEqual((pause["telemetry"]["approvals_requested"], pause["telemetry"]["tool_calls"]), (3, 2))
            user, assistant = self.client.get(session_path).json()["messages"]
            self.assertEqual((user["content"], assistant["content"]), ("请试三个计算", "已根据工具结果完成。"))
            self.assertEqual([step["status"] for step in assistant["steps"]], ["ok", "ok", "error"])
            self.assertIn("不运行第三项", assistant["steps"][-1]["preview"])
            self.assertEqual([item["source"] for item in assistant["citations"]], executed)
            self.assertEqual([item["url"] for item in assistant["media"]], ["/value0", "/edited1"])
            self.assertEqual(assistant["telemetry"], pause["telemetry"])
            self.assertIsNone(self.client.get(pending_path).json()["approval_required"])
            self.assertEqual(self.client.post("/chat/approve", json={
                "session_id": session_id, "decision": "approve",
            }).status_code, 409)

    def test_http_emits_compaction_and_persists_telemetry(self):
        model = ScriptedModel(AIMessage(content="已收到"))
        with patch("chat.chat_routes.build_agent_graph", side_effect=lambda **kwargs: build_agent_graph(
            model=model, **{**kwargs, "tool_list": []},
        )):
            events = self.events("/chat/agent_chat", {
                "query": "请说出代号", "context_budget_tokens": 1200,
                "history": [{"role": "user", "content": "旧代号为 Cedar。" + "过时历史" * 2000}]
                + [{"role": "assistant", "content": f"短消息 {index}"} for index in range(4)],
            })
        event = next(event for event in events if event["type"] == "context_compacted")
        self.assertLessEqual(event["after_tokens"], 1200)
        self.assertIn("Cedar", "\n".join(message.content for message in model.seen[0]))
        self.assertTrue(events[-1]["telemetry"]["context_compacted"])
        session_id = events[-1]["session_id"]
        saved = self.client.get(f"/chat/sessions/{session_id}").json()["messages"][-1]
        self.assertEqual(saved["telemetry"]["context_compaction"], {
            key: value for key, value in event.items() if key != "type"
        })

    def test_deleting_paused_session_allows_reusing_its_id(self):
        executed = []
        tool = make_tool(executed)
        model = ScriptedModel(
            AIMessage(content="", tool_calls=[call(tool.name, "c-1", code="pending")]),
            AIMessage(content="新会话的回答"),
        )
        with patch("chat.chat_routes.build_agent_graph", side_effect=lambda **kwargs: build_agent_graph(
            model=model, **{**kwargs, "tool_list": [tool]},
        )):
            events = self.events("/chat/agent_chat", {
                "query": "请计算", "session_id": "reused", "approval_mode": "ask_sensitive",
            })
            self.assertEqual(events[-1]["type"], "approval_required")
            self.assertEqual(self.client.delete("/chat/sessions/reused").status_code, 200)
            response = self.client.post("/chat/agent_chat", json={
                "query": "新问题", "session_id": "reused", "stream": False,
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["answer"], "新会话的回答")
        self.assertEqual(executed, [])


if __name__ == "__main__":
    unittest.main()
