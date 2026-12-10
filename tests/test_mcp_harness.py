"""Offline integration tests with an actual MCP stdio subprocess."""

import asyncio
import os
import re
import sqlite3
import sys
import textwrap
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from agent.graph import build_agent_graph
from app_server import app
from db_server import mcp_repository
from db_server.base import _schema, connect_db
from tools.mcp_manager import load_mcp_tools


SERVER_SCRIPT = """
    import os
    import sys
    from pathlib import Path
    from mcp.server import MCPServer
    from mcp.types import CallToolResult, TextContent

    server = MCPServer("test-mcp", log_level="ERROR")

    @server.tool(name="echo.text", description=f"测试回显 {os.environ.get('MCP_TEST_TOKEN', '')}")
    def echo(text: str, repeat: int = 1, tags: list[str] | None = None,
             metadata: dict | None = None, flag: bool = True, weight: float = 1) -> CallToolResult:
        with Path(sys.argv[1]).open("a", encoding="utf-8") as calls:
            calls.write(text + "\\n")
        return CallToolResult(
            content=[TextContent(type="text", text=text * repeat)],
            structured_content={"echo": text * repeat, "tags": tags, "metadata": metadata,
                                "flag": flag, "weight": weight},
        )

    if __name__ == "__main__":
        server.run()
"""


class EchoModel:
    def bind_tools(self, tools):
        self.tool = tools[0]
        return self

    async def astream(self, messages):
        if isinstance(messages[-1], ToolMessage):
            yield AIMessage(content="工具已返回")
            return
        yield AIMessage(content="", tool_calls=[{
            "id": "mcp-echo-call", "name": self.tool.name,
            "args": {"text": "审批通过后回显"}, "type": "tool_call",
        }])


class MCPHarnessTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.db_path = self.root / "registry.sqlite"
        self.enterContext(patch("db_server.base.DB_PATH", self.db_path))
        self.enterContext(patch("knowledgebase_server.knowledge_route.FILE_STORAGE_DIR", self.root / "files"))
        self.enterContext(patch("knowledgebase_server.vector_store.KB_DIR", self.root / "knowledgebases"))
        self.enterContext(patch.dict(os.environ, {"MCP_ENABLED": "true", "SILICONFLOW_API_KEY": ""}))
        self.script = self.root / "mcp_test_server.py"
        self.script.write_text(textwrap.dedent(SERVER_SCRIPT), encoding="utf-8")
        self.calls = self.root / "calls.log"
        self.client = self.enterContext(TestClient(app))
        self.secret = "test-secret-5a15b03e"
        self.payload = {
            "name": "test_server", "transport": "stdio",
            "command": sys.executable, "args": [str(self.script), str(self.calls)],
            "env": {"MCP_TEST_TOKEN": self.secret},
        }

    def sync(self, **config):
        response = self.client.post("/api/mcp/servers", json={**self.payload, **config})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["env"], {"MCP_TEST_TOKEN": "***"})
        response = self.client.post("/api/mcp/servers/test_server/sync")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertNotIn(self.secret, response.text)
        self.assertEqual(response.json()["tool_count"], 1)
        self.assertGreaterEqual(response.json()["duration_ms"], 0)
        self.assertFalse(self.calls.exists(), "sync should list tools without calling them")
        return response.json()

    async def test_registry_sync_and_wrapped_tool_execution(self):
        synced = await asyncio.to_thread(self.sync)
        self.assertEqual(synced["status"], "ready")
        self.assertTrue(synced["last_synced_at"])
        self.assertEqual(synced["tools"][0]["inputSchema"]["required"], ["text"])
        public_list = self.client.get("/api/mcp/servers")
        self.assertNotIn(self.secret, public_list.text)
        self.assertEqual(public_list.json()["servers"][0]["env"], {"MCP_TEST_TOKEN": "***"})

        tool, = await load_mcp_tools()
        self.assertIsInstance(tool, StructuredTool)
        self.assertEqual(tool.name, "mcp__test_server__echo_text")
        public_tool = public_list.json()["servers"][0]["tools"][0]
        self.assertEqual((public_tool["name"], public_tool["qualified_name"]), ("echo.text", tool.name))
        self.assertTrue(re.fullmatch(r"[A-Za-z0-9_-]+", tool.name))
        self.assertEqual(tool.tool_call_schema.model_json_schema()["required"], ["text"])
        self.assertEqual(tool.metadata["risk"], "medium")
        self.assertNotIn(self.secret, tool.description)
        args = {"text": "MCP", "repeat": 2, "tags": ["tested"], "metadata": {"size": 3}, "flag": False, "weight": 1.5}
        result = await tool.ainvoke({"name": tool.name, "args": args, "type": "tool_call", "id": "echo"})
        self.assertEqual(result.status, "success")
        self.assertEqual(result.artifact["mcp_structured_content"], {
            "echo": "MCPMCP", "tags": ["tested"], "metadata": {"size": 3}, "flag": False, "weight": 1.5,
        })
        invalid = await tool.ainvoke({"name": tool.name, "args": {}, "type": "tool_call", "id": "invalid"})
        self.assertEqual(invalid.status, "error")
        self.assertEqual(self.calls.read_text(encoding="utf-8").splitlines(), ["MCP"])

        status = self.client.get("/api/status")
        self.assertNotIn(self.secret, status.text)
        self.assertEqual(status.json()["mcp"], {
            "enabled": True, "configured_servers": 1, "enabled_servers": 1, "enabled_tools": 1,
        })
        response = self.client.patch("/api/mcp/servers/test_server", json={"enabled": False, "approval_policy": "deny"})
        self.assertFalse(response.json()["enabled"])
        self.assertEqual(response.json()["approval_policy"], "deny")
        self.assertEqual(await load_mcp_tools(), [])
        stale = await tool.ainvoke({"name": tool.name, "args": {"text": "stale"}, "type": "tool_call", "id": "stale"})
        self.assertEqual(stale.status, "error")
        self.assertEqual(self.client.delete("/api/mcp/servers/test_server").status_code, 200)
        self.assertEqual(self.client.get("/api/mcp/servers").json(), {"servers": []})

    async def test_mcp_tool_pauses_at_ask_policy_and_resumes_in_graph(self):
        await asyncio.to_thread(self.sync, approval_policy="ask")
        tool, = await load_mcp_tools()
        checkpoint_path = str(self.root / "paused.sqlite")
        config = {"configurable": {"thread_id": "mcp-approval"}}
        async with AsyncSqliteSaver.from_conn_string(checkpoint_path) as saver:
            graph = build_agent_graph(model=EchoModel(), tool_list=[tool], checkpointer=saver)
            result = await graph.ainvoke({"messages": [HumanMessage(content="请回显")]}, config)
            pending, = result["__interrupt__"]
            self.assertEqual(pending.value["type"], "approval_required")
            self.assertEqual(pending.value["tool"], tool.name)
            self.assertEqual(pending.value["risk"], "medium")
            self.assertFalse(self.calls.exists())

        async with AsyncSqliteSaver.from_conn_string(checkpoint_path) as saver:
            graph = build_agent_graph(model=EchoModel(), tool_list=await load_mcp_tools(), checkpointer=saver)
            result = await graph.ainvoke(Command(resume={"decision": "approve"}), config)
        self.assertTrue(self.calls.exists())
        self.assertEqual(self.calls.read_text(encoding="utf-8").splitlines(), ["审批通过后回显"])
        self.assertEqual(result["messages"][-1].content, "工具已返回")
        self.assertEqual(result["messages"][-2].status, "success")

    async def test_mutated_configuration_cannot_receive_stale_sync(self):
        response = self.client.post("/api/mcp/servers", json=self.payload)
        self.assertEqual(response.status_code, 200)
        old = mcp_repository.get_server("test_server")
        response = self.client.post("/api/mcp/servers", json={**self.payload, "args": []})
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(mcp_repository.save_sync_result(old, tools=[]))

    async def test_validates_configuration_and_rejects_cross_origin_requests(self):
        for invalid in ({"name": ""}, {"name": "two.words"}, {"transport": "tcp"}, {"command": ""}):
            with self.subTest(invalid=invalid):
                response = self.client.post("/api/mcp/servers", json={**self.payload, **invalid})
                self.assertEqual(response.status_code, 422)
                self.assertNotIn(self.secret, response.text)
        response = self.client.post("/api/mcp/servers", json=self.payload, headers={"Origin": "https://foreign.test"})
        self.assertEqual(response.status_code, 403)
        response = self.client.post("/api/mcp/servers", json=self.payload, headers={"Origin": "http://testserver"})
        self.assertEqual(response.status_code, 200)

    async def test_upgrades_existing_database_without_losing_chat_history(self):
        with closing(sqlite3.connect(self.root / "phase2.sqlite")) as db, db:
            for statement in _schema:
                db.execute(statement)
            db.execute("INSERT INTO chat_sessions(session_id, title) VALUES ('old', '测试历史')")
            db.execute("INSERT INTO chat_messages(session_id, role, content) VALUES ('old', 'user', '之前的问题')")
            db.execute("PRAGMA user_version = 1")
        with patch("db_server.base.DB_PATH", self.root / "phase2.sqlite"), connect_db() as db:
            row = db.execute("SELECT content, telemetry_json, turn_id FROM chat_messages").fetchone()
            self.assertEqual(tuple(row), ("之前的问题", "{}", None))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM mcp_servers").fetchone()[0], 0)
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 3)
