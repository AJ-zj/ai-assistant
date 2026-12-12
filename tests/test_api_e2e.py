"""Offline HTTP coverage for knowledge bases, chat streams and saved sessions."""

import asyncio
import json
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from openpyxl import Workbook

from agent.graph import build_agent_graph
from app_server import app
from tests.auth_fixture import isolated_client


class MockModel:
    def __init__(self, *, use_search=False):
        self.use_search = use_search
        self.received = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages, **kwargs):
        self.received.append(list(messages))
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="员工可以提前提交年假申请 [1]。")
        if self.use_search:
            return AIMessage(
                content="这段工具调用前的文字不应出现在回答里",
                tool_calls=[
                    {"id": "search-1", "name": "knowledge_search", "args": {"query": "年假"}}
                ],
            )
        return AIMessage(content="收到。")


class APITest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="sterlet-e2e-")
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self._patch(
            patch.dict(
                os.environ,
                {
                    "SILICONFLOW_API_KEY": "",
                    "OPENAI_API_KEY": "",
                    "EMBEDDING_API_KEY": "",
                    "CODE_SANDBOX_MODE": "local",
                    "E2B_API_KEY": "",
                },
            )
        )
        self.client = self.enterContext(isolated_client(app, self.directory))

    def _patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def _mock_model(self, model):
        return self._patch(
            patch(
                "chat.chat_routes.build_agent_graph",
                side_effect=lambda **settings: build_agent_graph(model=model, **settings),
            )
        )

    def _upload(self, name, text, filename="手册.md"):
        response = self.client.post(
            "/knowledgebase/upload_docs",
            data={"kb_name": name},
            files={"files": (filename, text.encode("utf-8"), "text/markdown")},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["success"], 1, response.text)

    def _create_kb(self, name):
        response = self.client.post(
            "/knowledgebase/create_kb", json={"kb_name": name, "kb_info": "离线测试"}
        )
        self.assertEqual(response.status_code, 200, response.text)

    def _read_events(self, response):
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        self.assertTrue(response.text.endswith("\n\n"))
        self.assertTrue(all(line.startswith("data: ") for line in response.iter_lines() if line))
        return [json.loads(line[6:]) for line in response.iter_lines() if line]

    def test_web_workspace_and_static_files_are_served(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.headers["content-type"].startswith("text/html"))
        self.assertIn("Sterlet AI", response.text)
        self.assertIn("/static/styles.css?v=", response.text)
        self.assertIn("/static/app.js?v=", response.text)
        self.assertIn('<script type="importmap">', response.text)
        self.assertIn('"/static/auth.js":"/static/auth.js?v=', response.text)
        self.assertIn('id="approval-mode"', response.text)
        self.assertIn('id="harness-view"', response.text)
        self.assertEqual(response.headers["cache-control"], "no-cache")
        self.assertIn("default-src 'self'", response.headers["content-security-policy"])
        self.assertIn("script-src 'self' 'sha256-", response.headers["content-security-policy"])
        self.assertEqual(self.client.get("/api").json(), {"message": "AI知识库服务运行成功 ✅"})
        for filename, media_type in (
            ("index.html", "text/html"),
            ("styles.css", "text/css"),
            ("chat.css", "text/css"),
            ("knowledge.css", "text/css"),
            ("harness.css", "text/css"),
            ("app.js", "javascript"),
            ("auth.js", "javascript"),
            ("chat.js", "javascript"),
            ("chat-export.js", "javascript"),
            ("knowledge.js", "javascript"),
            ("harness.js", "javascript"),
            ("markdown.js", "javascript"),
        ):
            with self.subTest(filename=filename):
                asset = self.client.get(f"/static/{filename}")
                self.assertEqual(asset.status_code, 200, asset.text)
                self.assertIn(media_type, asset.headers["content-type"])
                self.assertEqual(asset.headers["cache-control"], "no-cache")
                self.assertEqual(asset.headers["x-content-type-options"], "nosniff")
                self.assertTrue(asset.content)
        etag = self.client.get("/static/auth.js").headers.get("etag")
        self.assertTrue(etag)
        not_modified = self.client.get("/static/auth.js", headers={"If-None-Match": etag})
        self.assertEqual(not_modified.status_code, 304)
        self.assertEqual(not_modified.headers["cache-control"], "no-cache")
        self.assertEqual(self.client.get("/static/does-not-exist.js").status_code, 404)

    def test_model_warning_at_startup_and_in_authenticated_status(self):
        with (
            patch.dict(os.environ, {"CHAT_MODEL": "deepseek-ai/DeepSeek-R1"}),
            self.assertLogs("app_server", level="WARNING") as logs,
            isolated_client(app, self.directory / "startup") as second_client,
        ):
            status = second_client.get("/api/status").json()
            self.assertIn("tool_calls", status["tool_calling_warning"])
            self.assertIn(status["tool_calling_warning"], logs.output[-1])
        with patch.dict(os.environ, {"CHAT_MODEL": "deepseek-ai/DeepSeek-V3"}):
            self.assertIsNone(self.client.get("/api/status").json()["tool_calling_warning"])

    def test_status_health_and_knowledgebase_lifecycle(self):
        status = self.client.get("/api/status")
        self.assertEqual(status.status_code, 200, status.text)
        self.assertIs(status.json()["api_key_configured"], False)
        payload = status.json()
        self.assertEqual(len(payload["tools"]), 5)
        self.assertIn("web_fetch", {tool["name"] for tool in payload["tools"]})
        self.assertEqual(payload["vector_store"]["backend"], "sqlite-vec")
        self.assertTrue(payload["vector_store"]["version"])
        self.assertEqual(payload["sandbox"]["mode"], "local")
        self.assertIs(payload["sandbox"]["e2b_configured"], False)
        self.assertIsInstance(payload["sandbox"]["e2b_sdk_installed"], bool)
        self.assertIs(payload["sandbox"]["matplotlib_available"], True)
        self.assertEqual(set(payload["sdks"]), {
            "excel", "playwright", "sqlite_vec", "matplotlib", "mcp",
            "opentelemetry", "langsmith", "dashscope",
        })
        for sdk in ("playwright", "sqlite_vec", "matplotlib", "mcp", "opentelemetry", "langsmith", "dashscope"):
            self.assertIs(payload["sdks"][sdk]["available"], True, sdk)
        self.assertEqual(payload["sdks"]["excel"], {"xlsx": True, "xls": True, "pandas": True})
        self.assertEqual(self.client.get("/api/health").status_code, 200)

        self._create_kb("员工制度")
        self._upload("员工制度", "# 假期\n员工可以申请年假。")
        books = self.client.get("/knowledgebase/list_kbs").json()["knowledgebases"]
        self.assertEqual(books[0]["kb_name"], "员工制度")
        self.assertEqual(books[0]["doc_count"], 1)
        self.assertGreaterEqual(books[0]["chunk_count"], 1)
        self.assertTrue(books[0]["created_at"])
        self.assertTrue(books[0]["updated_at"])

        documents = self.client.get("/knowledgebase/员工制度/docs").json()["documents"]
        self.assertEqual(documents[0]["filename"], "手册.md")
        self.assertEqual(documents[0]["chunk_size"], 400)
        self.assertEqual(documents[0]["overlap"], 60)
        chunks = self.client.get(
            "/knowledgebase/员工制度/docs/手册.md/chunks", params={"limit": 1}
        ).json()["chunks"]
        self.assertEqual(len(chunks), 1)
        self.assertIn("年假", chunks[0]["page_contents"])

        search = {"query": "年假", "mode": "bm25", "top_k": 1}
        hits = self.client.post(
            "/knowledgebase/search_kb", json={**search, "kb_name": "员工制度"}
        ).json()["results"]
        self.assertEqual(len(hits), 1)
        self.assertGreater(hits[0]["bm25_score"], 0)
        self.assertIn("vector_score", hits[0])
        self.assertEqual(
            self.client.post("/knowledgebase/search_all_kbs", json=search).json()["results"],
            hits,
        )

        self._upload("员工制度", "# 费用\n报销需要凭证。")
        self.assertEqual(
            self.client.post("/knowledgebase/search_kb", json={**search, "kb_name": "员工制度"})
            .json()["results"],
            [],
        )
        updated = self.client.get("/knowledgebase/员工制度/docs").json()["documents"]
        self.assertEqual(len(updated), 1)
        self.assertNotEqual(updated[0]["file_hash"], documents[0]["file_hash"])

        removed = self.client.post(
            "/knowledgebase/delete_docs", json={"kb_name": "员工制度", "file_names": ["手册.md"]}
        )
        self.assertEqual(removed.status_code, 200, removed.text)
        self.assertEqual(removed.json()["success"], ["手册.md"])
        self.assertEqual(self.client.get("/knowledgebase/员工制度/docs").json()["documents"], [])
        deleted = self.client.delete("/knowledgebase/delete_kb", params={"kb_name": "员工制度"})
        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.assertEqual(self.client.get("/knowledgebase/list_kb").json()["knowledgebases"], [])

    def test_sessions_crud(self):
        response = self.client.post("/chat/sessions", json={"kb_scope": ["员工制度"]})
        self.assertEqual(response.status_code, 201)
        session = response.json()
        path = f"/chat/sessions/{session['session_id']}"
        self.assertEqual(session["kb_scope"], ["员工制度"])
        self.assertEqual(self.client.get(path).json()["messages"], [])
        updated = self.client.patch(path, json={"title": "我的会话", "kb_scope": ["all"]})
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(updated.json()["title"], "我的会话")
        self.assertEqual(updated.json()["kb_scope"], ["all"])
        listed = self.client.get("/chat/sessions").json()["sessions"]
        self.assertEqual([item["session_id"] for item in listed], [session["session_id"]])
        self.assertEqual(self.client.delete(path).status_code, 200)
        self.assertEqual(self.client.get(path).status_code, 404)
        self.assertEqual(self.client.get("/chat/sessions").json()["sessions"], [])

    def test_v2_tool_citations_and_persistence(self):
        self._create_kb("员工制度")
        self._upload("员工制度", "# 假期\n员工可以提前提交年假申请。")
        self._create_kb("无关知识库")
        self._upload("无关知识库", "年假年假年假。")
        model = MockModel(use_search=True)
        graph_factory = self._mock_model(model)
        question = "怎么申请年假？"
        events = self._read_events(
            self.client.post(
                "/chat/agent_chat",
                json={
                    "query": question,
                    "kb_scope": ["员工制度"],
                    "temperature": 0.2,
                    "max_tokens": 256,
                },
            )
        )
        names = [event["type"] for event in events]
        self.assertEqual(names[0], "session")
        self.assertEqual(names[-1], "done")
        for name in ("status", "tool_start", "tool_end", "citations", "token"):
            self.assertIn(name, names)
        self.assertNotIn("error", names)
        session = events[0]
        self.assertEqual(session["title"], question)
        start = next(event for event in events if event["type"] == "tool_start")
        end = next(event for event in events if event["type"] == "tool_end")
        self.assertEqual(start["call_id"], end["call_id"])
        self.assertEqual(end["status"], "ok")
        self.assertGreaterEqual(end["duration_ms"], 0)
        citations = next(event["items"] for event in events if event["type"] == "citations")
        self.assertEqual(citations[0]["index"], 1)
        self.assertEqual(citations[0]["source"], "手册.md")
        self.assertTrue(all(item["kb_name"] == "员工制度" for item in citations))
        answer = "".join(event["delta"] for event in events if event["type"] == "token")
        self.assertEqual(answer, "员工可以提前提交年假申请 [1]。")
        self.assertEqual(
            answer, "".join(event["answer"] for event in events if event["type"] == "token")
        )
        self.assertEqual(events[-1]["tools_used"], ["knowledge_search"])
        self.assertEqual(graph_factory.call_args.kwargs["temperature"], 0.2)
        self.assertEqual(graph_factory.call_args.kwargs["max_tokens"], 256)

        saved = self.client.get(f"/chat/sessions/{session['session_id']}").json()
        self.assertEqual([item["role"] for item in saved["messages"]], ["user", "assistant"])
        self.assertEqual(saved["messages"][0]["content"], question)
        reply = saved["messages"][1]
        self.assertEqual(reply["content"], answer)
        self.assertEqual(reply["citations"], citations)
        self.assertEqual(reply["steps"][0]["call_id"], start["call_id"])
        self.assertEqual(reply["latency_ms"], events[-1]["latency_ms"])

    def test_tool_draft_is_reset_in_v2_and_excluded_from_saved_and_legacy_answers(self):
        class StreamingModel(MockModel):
            async def astream(self, messages):
                if isinstance(messages[-1], ToolMessage):
                    yield AIMessageChunk(content="最终")
                    yield AIMessageChunk(content="回答。")
                    return
                yield AIMessageChunk(content="待撤回草稿")
                yield AIMessageChunk(content="", tool_call_chunks=[
                    {"name": "get_time", "args": "{}", "id": "time-1", "index": 0},
                ])

        self._mock_model(StreamingModel())
        events = self._read_events(self.client.post("/chat/agent_chat", json={"query": "几点？"}))
        stream = [event for event in events if event["type"] in {"token", "token_reset"}]
        self.assertEqual(stream, [
            {"type": "token", "delta": "待撤回草稿", "answer": "待撤回草稿"},
            {"type": "token_reset"},
            {"type": "token", "delta": "最终", "answer": "最终"},
            {"type": "token", "delta": "回答。", "answer": "回答。"},
        ])
        self.assertEqual(events[-1]["type"], "done")
        saved = self.client.get(f"/chat/sessions/{events[0]['session_id']}").json()
        self.assertEqual(saved["messages"][-1]["content"], "最终回答。")

        legacy = self.client.post(
            "/chat/agent_chat", json={"query": "再看一次时间", "stream_protocol": "legacy"},
        )
        self.assertEqual(legacy.status_code, 200, legacy.text)
        self.assertEqual([json.loads(line)["answer"] for line in legacy.iter_lines()], [
            "\n[调用工具] get_time\n", "最终", "回答。",
        ])

    def test_request_attachments_legacy_and_automatic_history(self):
        model = MockModel()
        self._mock_model(model)
        attachment_text = "临时资料只属于第一次请求。" * 300
        first = self.client.post(
            "/chat/agent_chat",
            data={
                "request": json.dumps(
                    {"query": "请读附件", "session_id": "example", "stream_protocol": "legacy"}
                )
            },
            files={"files": ("本次.txt", attachment_text.encode(), "text/plain")},
        )
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(
            "".join(json.loads(line)["answer"] for line in first.iter_lines()), "收到。"
        )
        self.assertIn(attachment_text, model.received[0][-1].content)
        second = self.client.post(
            "/chat/agent_chat",
            json={"query": "刚才说了什么？", "session_id": "example", "history_len": 1, "stream": False},
        )
        self.assertEqual(second.status_code, 200, second.text)
        self.assertEqual(second.json()["answer"], "收到。")
        self.assertEqual(
            [m.content for m in model.received[1] if isinstance(m, HumanMessage)],
            ["请读附件", "刚才说了什么？"],
        )
        third = self.client.post(
            "/chat/agent_chat",
            data={
                "request": json.dumps(
                    {"query": "新问题", "session_id": "example", "history": [], "stream": False}
                )
            },
        )
        self.assertEqual(third.status_code, 200, third.text)
        self.assertEqual(
            [m.content for m in model.received[2] if isinstance(m, HumanMessage)], ["新问题"]
        )

    def test_excel_upload_and_chat_attachment(self):
        with BytesIO() as output:
            workbook = Workbook()
            self.addCleanup(workbook.close)
            workbook.active.title = "月度数据"
            workbook.active.append(["月份", "销量"])
            workbook.active.append(["一月", 42])
            workbook.save(output)
            data = output.getvalue()

        self._create_kb("销售数据")
        file = ("销量.xlsx", data, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        response = self.client.post(
            "/knowledgebase/upload_docs", data={"kb_name": "销售数据"}, files={"files": file},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["success_files"], ["销量.xlsx"], response.text)
        preview = self.client.get("/knowledgebase/销售数据/docs/销量.xlsx/chunks").json()["chunks"]
        self.assertEqual(preview[0]["sheet"], "月度数据")
        self.assertEqual(preview[0]["page"], 1)
        self.assertIn("| 一月 | 42 |", preview[0]["page_contents"])

        model = MockModel()
        self._mock_model(model)
        response = self.client.post(
            "/chat/agent_chat",
            data={"request": json.dumps({"query": "请读附件", "stream": False})},
            files={"files": file},
        )
        self.assertEqual(response.status_code, 200, response.text)
        content = model.received[0][-1].content
        self.assertIn("销量.xlsx（工作表：月度数据）", content)
        self.assertIn("| 一月 | 42 |", content)

    def test_status_reports_e2b_configuration_without_the_key(self):
        with patch.dict(os.environ, {"CODE_SANDBOX_MODE": "e2b", "E2B_API_KEY": "private-test-key"}):
            response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertNotIn("private-test-key", response.text)
        self.assertEqual(response.json()["sandbox"]["mode"], "e2b")
        self.assertIs(response.json()["sandbox"]["e2b_configured"], True)

    def test_disconnected_stream_persists_received_answer(self):
        self._mock_model(MockModel())
        body = json.dumps({"query": "断开连接测试", "session_id": "disconnected"}).encode()
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "method": "POST",
            "path": "/chat/agent_chat",
            "headers": [(b"content-type", b"application/json"),
                        (b"authorization", self.client.headers["authorization"].encode())],
            "query_string": b"",
            "scheme": "http",
            "server": ("testserver", 80),
            "client": ("testclient", 50000),
        }

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message):
            if b'"type": "token"' in message.get("body", b""):
                raise OSError("client disconnected")

        asyncio.run(app(scope, receive, send))

        saved = self.client.get("/chat/sessions/disconnected").json()["messages"]
        self.assertEqual([message["content"] for message in saved], ["断开连接测试", "收到。"])


if __name__ == "__main__":
    unittest.main()
