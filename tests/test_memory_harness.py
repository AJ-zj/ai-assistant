"""Offline acceptance tests for workspace and cross-session memory."""

import json
import os
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, SystemMessage

from agent.graph import build_agent_graph
from agent.memory_manager import MemoryManager, compute_retention
from app_server import app
from db_server import base
from knowledgebase_server import knowledge_route, vector_store


NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


class MemoryStoreTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory(prefix="sterlet-memory-")))
        self.path = self.directory / "info.db"
        self.memory = MemoryManager(db_path=self.path, use_embeddings=False)

    def test_upgrade_from_v2_preserves_each_existing_table(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            base._migrate_phase_one(db)
            base._migrate_harness(db)
            db.execute("INSERT INTO knowledge_base (kb_name, kb_info) VALUES ('旧知识库', '旧简介')")
            db.execute("INSERT INTO chat_sessions (session_id, title) VALUES ('old', '旧会话')")
            db.execute("INSERT INTO chat_messages (session_id, role, content) VALUES ('old', 'user', '旧消息')")
            db.execute(
                "INSERT INTO mcp_servers (name, transport, command, config_version) VALUES ('old', 'stdio', 'python', 'v1')"
            )
            db.execute("PRAGMA user_version = 2")

        with patch.object(base, "DB_PATH", self.path), base.connect_db() as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 3)
            for table, expected in {
                "knowledge_base": "旧知识库", "chat_sessions": "旧会话",
                "chat_messages": "旧消息", "mcp_servers": "python",
            }.items():
                self.assertIn(expected, tuple(db.execute(f"SELECT * FROM {table}").fetchone()))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM user_memories").fetchone()[0], 0)

    def test_curve_threshold_pinning_and_spaced_reinforcement(self):
        normal = self.memory.create_memory("普通事实", "fact", importance=0.5, now=NOW)
        pinned = self.memory.create_memory("核心规则", "constraint", pinned=True, now=NOW)
        repeated = self.memory.create_memory("需反复回忆的事实", "fact", importance=0.5, now=NOW)

        self.assertEqual(compute_retention(normal, NOW), 1)
        after_half_life = NOW + timedelta(days=7)
        self.assertAlmostEqual(compute_retention(normal, after_half_life), 0.5)
        self.assertLess(compute_retention(normal, NOW + timedelta(days=21)), 0.15)
        self.assertEqual(compute_retention(pinned, NOW + timedelta(days=3650)), 1)

        strengthened = self.memory.reinforce_memory(repeated["id"], now=NOW)
        self.assertEqual(strengthened["recall_count"], 1)
        self.assertAlmostEqual(strengthened["half_life_days"], 7 * 1.45)
        self.assertAlmostEqual(strengthened["strength"], 1.08)
        self.assertGreater(compute_retention(strengthened, after_half_life), 0.6)

        after_three_halves = NOW + timedelta(days=21)
        self.assertEqual(self.memory.apply_decay_sweep(after_three_halves), {"archived_count": 1, "active_count": 2})
        archived = self.memory.list_memories(status="archived", now=after_three_halves)["items"]
        self.assertEqual([item["id"] for item in archived], [normal["id"]])
        revived = self.memory.reinforce_memory(normal["id"], now=after_three_halves)
        self.assertEqual((revived["status"], revived["retention"]), ("active", 1))

    def test_concurrent_extraction_consolidates_to_one_row(self):
        def remember(_):
            return self.memory.extract_and_consolidate_memories("Remember that the project codename is Sterlet.", "OK")

        with ThreadPoolExecutor(max_workers=4) as pool:
            outcomes = list(pool.map(remember, range(4)))
        self.assertCountEqual([items[0]["action"] for items in outcomes], ["created", *(["reinforced"] * 3)])
        (item,) = self.memory.list_memories()["items"]
        self.assertEqual(item["recall_count"], 3)
        self.assertEqual(item["category"], "project")

    def test_vector_recall_and_provider_failure_fall_back_to_lexical(self):
        class StubEmbeddings:
            def embed_query(self, text):
                return [0, 1] if "Cedar" in text else [1, 0]

        memory = MemoryManager(db_path=self.path)
        with patch("agent.memory_manager.get_embedding", return_value=StubEmbeddings()):
            matching = memory.create_memory("项目代号白鹭", "project", now=NOW)
            memory.create_memory("Cedar 开发环境", "fact", now=NOW)
            (match,) = memory.recall_memories("egret", now=NOW, reinforce=False)
            self.assertEqual(match["id"], matching["id"])

        with patch("agent.memory_manager.get_embedding", side_effect=RuntimeError("offline")):
            (match,) = memory.recall_memories("白鹭的项目代号", now=NOW, reinforce=False)
            self.assertEqual(match["id"], matching["id"])


class OfflineChatModel:
    def __init__(self):
        self.received = []
        self.fail = False

    def bind_tools(self, _tools):
        return self

    async def ainvoke(self, messages, **kwargs):
        self.received.append(messages)
        if self.fail:
            raise RuntimeError("offline test failure")
        return AIMessage(content="收到。")


class MemoryAPITest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory(prefix="sterlet-memory-api-")))
        self.workspace = self.directory / "STERLET.md"
        self.enterContext(patch.object(base, "DB_PATH", self.directory / "info.db"))
        self.enterContext(patch.object(knowledge_route, "FILE_STORAGE_DIR", self.directory / "files"))
        self.enterContext(patch.object(vector_store, "KB_DIR", self.directory / "knowledgebases"))
        self.enterContext(patch("config.setting.WORKSPACE_MEMORY_PATH", str(self.workspace)))
        self.enterContext(patch.dict(os.environ, {
            "CHECKPOINT_DB_PATH": str(self.directory / "checkpoints.sqlite"),
            "SILICONFLOW_API_KEY": "", "OPENAI_API_KEY": "", "EMBEDDING_API_KEY": "", "MCP_ENABLED": "false",
        }))
        self.model = OfflineChatModel()
        self.enterContext(patch(
            "chat.chat_routes.build_agent_graph",
            side_effect=lambda **options: build_agent_graph(model=self.model, **options),
        ))
        self.client = self.enterContext(TestClient(app))

    def chat(self, query, **options):
        response = self.client.post("/chat/agent_chat", json={"query": query, **options})
        self.assertEqual(response.status_code, 200, response.text)
        return [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]

    def test_cross_session_extraction_consolidation_recall_and_opt_out(self):
        first = self.chat("记住：项目代号是白鹭 Atlas。")
        (saved,) = next(event["items"] for event in first if event["type"] == "memory_saved")
        self.assertEqual((saved["category"], saved["action"]), ("project", "created"))
        second = self.chat("记住：项目代号是白鹭 Atlas。")
        (same,) = next(event["items"] for event in second if event["type"] == "memory_saved")
        self.assertEqual((same["id"], same["action"]), (saved["id"], "reinforced"))
        (item,) = self.client.get("/api/memory/items").json()["items"]
        self.assertEqual(item["id"], saved["id"])

        workspace = "# 工作区规则\n回答第一行使用简体中文。"
        self.assertEqual(self.client.put("/api/memory/workspace", json={"content": workspace}).status_code, 200)
        recalled = self.chat("项目代号白鹭 Atlas 的含义是什么？")
        self.assertNotEqual(recalled[0]["session_id"], first[0]["session_id"])
        (match,) = next(event["items"] for event in recalled if event["type"] == "memories_recalled")
        self.assertEqual(match["id"], saved["id"])
        prompt = next(message.content for message in self.model.received[-1] if isinstance(message, SystemMessage))
        self.assertLess(prompt.index("[工作区记忆]"), prompt.index("[长期记忆]"))
        self.assertIn("回答第一行使用简体中文", prompt)
        self.assertIn("白鹭 Atlas", prompt)
        recalled_uri = f"/chat/sessions/{recalled[0]['session_id']}"
        history = self.client.get(recalled_uri).json()["messages"]
        self.assertEqual(history[-1]["telemetry"]["memories_recalled"], [match])
        self.assertEqual(self.client.get(recalled_uri, headers={"Origin": "https://foreign.test"}).status_code, 403)
        first_history = self.client.get(f"/chat/sessions/{first[0]['session_id']}").json()["messages"]
        self.assertEqual(first_history[-1]["telemetry"]["memory_saved"], [saved])

        disabled = self.chat(
            "记住：项目代号是白鹭 Atlas 和金丝雀。",
            session_id=recalled[0]["session_id"], enable_memory=False,
        )
        self.assertFalse({event["type"] for event in disabled} & {"memories_recalled", "memory_saved"})
        prompt = next(message.content for message in self.model.received[-1] if isinstance(message, SystemMessage))
        self.assertNotIn("[长期记忆]", prompt)
        self.assertIn("[工作区记忆]", prompt)
        self.assertEqual(self.client.get("/api/memory/items").json()["stats"]["active_count"], 1)

    def test_failed_turn_does_not_extract_memory(self):
        self.model.fail = True
        events = self.chat("记住：项目代号是青鸟。")
        self.assertIn("error", [event["type"] for event in events])
        self.assertNotIn("memory_saved", [event["type"] for event in events])
        self.assertEqual(self.client.get("/api/memory/items").json()["items"], [])

    def test_memory_endpoints_filter_update_sweep_delete_and_reject_foreign_origin(self):
        uri = "/api/memory/items"
        response = self.client.post(uri, json={"content": "固定使用 Celadon", "category": "constraint", "pinned": True})
        self.assertEqual(response.status_code, 201, response.text)
        memory_id = response.json()["id"]
        item_uri = f"{uri}/{memory_id}"
        old = MemoryManager(use_embeddings=False).create_memory("旧经历", "episodic", now=NOW)
        body = self.client.get(uri, params={"q": "celadon", "category": "constraint"}).json()
        (item,) = body["items"]
        self.assertEqual((item["id"], item["retention"], item["days_until_decay"]), (memory_id, 1, None))
        self.assertGreater(item["effective_half_life_days"], 0)
        self.assertEqual(body["stats"]["pinned_count"], 1)
        self.assertEqual(len(self.client.get("/api/status").json()["tools"]), 6)

        reinforced = self.client.patch(item_uri, json={"action": "reinforce"}).json()
        self.assertEqual(reinforced["recall_count"], 1)
        self.assertGreater(reinforced["half_life_days"], item["half_life_days"])
        edited = self.client.patch(item_uri, json={"content": "改用 Mint", "pinned": False, "importance": 0.8}).json()
        self.assertEqual((edited["content"], edited["pinned"], edited["importance"]), ("改用 Mint", False, 0.8))
        self.assertEqual(self.client.patch(item_uri, json={"action": "archive"}).json()["status"], "archived")
        self.assertEqual(self.client.patch(item_uri, json={"action": "restore"}).json()["status"], "active")
        self.assertEqual(self.client.post("/api/memory/decay").json(), {"archived_count": 1, "active_count": 1})
        (forgotten,) = self.client.get(uri, params={"status": "archived"}).json()["items"]
        self.assertEqual(forgotten["id"], old["id"])

        foreign = {"Origin": "https://foreign.test"}
        for method, path, kwargs in (
            ("POST", uri, {"json": {"content": "外站", "category": "fact"}}),
            ("PATCH", item_uri, {"json": {"pinned": True}}),
            ("DELETE", item_uri, {}), ("POST", "/api/memory/decay", {}),
            ("GET", uri, {}), ("GET", "/api/memory/workspace", {}),
            ("PUT", "/api/memory/workspace", {"json": {"content": "外站"}}),
        ):
            with self.subTest(method=method, path=path):
                self.assertEqual(self.client.request(method, path, headers=foreign, **kwargs).status_code, 403)
        self.assertEqual(self.client.delete(item_uri).status_code, 200)
        self.assertEqual(self.client.delete(item_uri).status_code, 404)

    def test_workspace_utf8_limit_and_status(self):
        path = "/api/memory/workspace"
        self.assertEqual(self.client.get(path).json()["content"], "")
        self.assertFalse(self.client.get("/api/status").json()["memory"]["workspace_memory_configured"])
        content = "鹭" * 16000
        self.assertEqual(self.client.put(path, json={"content": content}).status_code, 200)
        self.assertEqual(self.workspace.read_text(encoding="utf-8"), content)
        self.assertEqual(self.client.get(path).json()["content"], content)
        self.assertTrue(self.client.get("/api/status").json()["memory"]["workspace_memory_configured"])
        self.assertEqual(self.client.put(path, json={"content": content + "鹭"}).status_code, 422)
        self.assertEqual(self.workspace.read_text(encoding="utf-8"), content)


if __name__ == "__main__":
    unittest.main()
