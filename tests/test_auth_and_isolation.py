"""Exercise access control through the production ASGI app with disposable data."""

import json
import os
import secrets
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import jwt
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool

import app_server
from agent.graph import build_agent_graph
from config import setting
from db_server import base
from knowledgebase_server import knowledge_route, vector_store
from tools import code_interpreter


class SearchModel:
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages, **kwargs):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content=messages[-1].content)
        return AIMessage(content="", tool_calls=[
            {"name": "knowledge_search", "id": "acl-check", "args": {"query": "needle"}}
        ])


class _ReplyModel:
    def __init__(self, *replies):
        self.replies = iter(replies)

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        return next(self.replies)


class _BrokenModel:
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        raise RuntimeError("offline fixture failure")


def _approval_tool():
    def echo(code: str):
        return f"[1] {code}", {"citations": [], "media": []}

    return StructuredTool.from_function(
        echo, name="code_interpreter", description="离线审计测试工具", response_format="content_and_artifact",
    )


class AuthIsolationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.secret = secrets.token_urlsafe(48)
        self.password = secrets.token_urlsafe(20)
        self.enterContext(patch.dict(os.environ, {
            "JWT_SECRET": self.secret, "AUTH_REQUIRED": "true", "ALLOW_REGISTRATION": "false",
            "JWT_EXPIRE_MINUTES": "120", "SILICONFLOW_API_KEY": "", "MCP_ENABLED": "false",
            "CHECKPOINT_DB_PATH": str(self.root / "checkpoints.sqlite"),
            "LANGSMITH_TRACING": "false",
        }))
        self.enterContext(patch.object(setting, "ENV_FILE", self.root / ".env"))
        self.enterContext(patch.object(base, "DB_PATH", self.root / "metadata.db"))
        self.enterContext(patch.object(vector_store, "KB_DIR", self.root / "knowledgebases"))
        self.enterContext(patch.object(knowledge_route, "FILE_STORAGE_DIR", self.root / "data"))
        self.enterContext(patch.object(setting, "WORKSPACE_MEMORY_PATH", self.root / "workspace.md"))
        self.enterContext(patch.object(app_server, "MEDIA_DIR", self.root / "media"))
        self.enterContext(patch.object(code_interpreter, "MEDIA_DIR", self.root / "media"))
        self.client = self.enterContext(TestClient(app_server.app))

    def register(self, name, **extra):
        return self.client.post("/api/auth/register", json={
            "username": name, "password": self.password, **extra,
        })

    def accounts(self):
        a = self.register("admin").json()
        self.a = {"Authorization": "Bearer " + a["access_token"]}
        code = self.client.post("/api/auth/invites", headers=self.a).json()["code"]
        b = self.register("reader", invite_code=code).json()
        self.b = {"Authorization": "Bearer " + b["access_token"]}
        return a["user"], b["user"]

    def create_kb(self, headers, name):
        result = self.client.post("/knowledgebase/create_kb", headers=headers, json={"kb_name": name})
        self.assertEqual(result.status_code, 200, result.text)

    def upload(self, headers, name, filename, content):
        result = self.client.post("/knowledgebase/upload_docs", headers=headers, data={"kb_name": name},
                                  files={"files": (filename, content, "text/plain")})
        self.assertEqual(result.json()["success"], 1, result.text)

    def test_bootstrap_invites_public_registration_and_admin_creation(self):
        status = self.client.get("/api/status").json()
        self.assertEqual(status, {"auth_required": True, "allow_registration": False, "has_users": False})
        admin = self.register("first").json()
        self.assertEqual(admin["user"]["role"], "admin")
        h = {"Authorization": "Bearer " + admin["access_token"]}
        self.assertEqual(self.register("blocked").status_code, 403)
        code = self.client.post("/api/auth/invites", headers=h).json()["code"]
        reader = self.register("second", invite_code=code).json()
        self.assertEqual(reader["user"]["role"], "user")
        self.assertEqual(self.register("reuse", invite_code=code).status_code, 403)
        self.assertEqual(self.client.post("/api/auth/invites", headers={
            "Authorization": "Bearer " + reader["access_token"]}).status_code, 403)
        self.assertEqual(self.client.post("/api/auth/users", headers=h, json={
            "username": "third", "password": self.password}).status_code, 201)
        with patch.dict(os.environ, {"ALLOW_REGISTRATION": "true"}):
            self.assertEqual(self.register("open").json()["user"]["role"], "user")

    def test_concurrent_bootstrap_has_one_admin(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(self.register, ("first", "second")))
        self.assertEqual(sorted(r.status_code for r in results), [200, 403])
        with base.connect_db() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM users WHERE role='admin'").fetchone()[0], 1)

    def test_protected_routes_and_fail_fast(self):
        for path in ("/knowledgebase/list_kbs", "/chat/sessions", "/api/mcp/servers", "/api/memory/items",
                     "/api/eval/summary", "/api/traces", "/api/audit/logs", "/media/unknown.png"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 401)
        for weak in (None, "", "short"):
            with self.subTest(weak=weak), patch.dict(os.environ):
                if weak is None:
                    del os.environ["JWT_SECRET"]
                else:
                    os.environ["JWT_SECRET"] = weak
                with self.assertRaisesRegex(RuntimeError, "JWT_SECRET"), TestClient(app_server.app):
                    pass
        with patch.dict(os.environ, {"AUTH_REQUIRED": "false", "JWT_SECRET": ""}):
            self.assertEqual(self.client.get("/knowledgebase/list_kbs").status_code, 200)

    def test_jwt_lifecycle_keys_and_disabled_account(self):
        a, _ = self.accounts()
        token = self.a["Authorization"].split()[1]
        claims = jwt.decode(token, self.secret, algorithms=["HS256"])
        self.assertEqual((claims["sub"], claims["role"]), (a["user_id"], "admin"))
        self.assertLessEqual(claims["exp"] - claims["iat"], 7200)
        self.assertTrue(claims["jti"])
        expired = jwt.encode({**claims, "iat": int(time.time()) - 20, "exp": int(time.time()) - 10},
                             self.secret, algorithm="HS256")
        self.assertEqual(self.client.get("/chat/sessions", headers={"Authorization": "Bearer " + expired}).status_code, 401)
        issued = self.client.post("/api/auth/api_keys", json={"name": "cli"}, headers=self.a).json()
        key = issued["key"]
        self.assertTrue(key.startswith("sk-sterlet-"))
        key_headers = {"X-API-Key": key}
        self.assertEqual(self.client.get("/api/auth/me", headers=key_headers).json(), a)
        keys = self.client.get("/api/auth/api_keys", headers=self.a).json()["api_keys"]
        self.assertTrue(keys[0]["last_used_at"])
        self.assertNotIn(key, str(keys))
        with base.connect_db() as db:
            self.assertNotIn(key, str(tuple(db.execute("SELECT * FROM api_keys").fetchone())))
        uri = "/api/auth/api_keys/" + issued["id"]
        self.assertEqual(self.client.delete(uri, headers=self.b).status_code, 403)
        self.assertEqual(self.client.delete(uri, headers=self.a).status_code, 200)
        self.assertEqual(self.client.get("/chat/sessions", headers=key_headers).status_code, 401)
        self.assertEqual(self.client.post("/api/auth/logout", headers=self.a).status_code, 200)
        self.assertEqual(self.client.get("/chat/sessions", headers=self.a).status_code, 401)
        with base.connect_db() as db:
            db.execute("UPDATE users SET disabled=1 WHERE username='reader'")
        self.assertEqual(self.client.get("/chat/sessions", headers=self.b).status_code, 401)

    def test_login_lockout_and_success_reset(self):
        self.register("first")
        def login(password):
            return self.client.post("/api/auth/login", json={"username": "first", "password": password})
        for _ in range(3):
            self.assertEqual(login("incorrect").status_code, 401)
        self.assertEqual(login(self.password).status_code, 200)
        for _ in range(4):
            self.assertEqual(login("incorrect").status_code, 401)
        locked = login("incorrect")
        self.assertEqual(locked.status_code, 429)
        self.assertGreater(int(locked.headers["Retry-After"]), 0)
        self.assertEqual(login(self.password).status_code, 429)

    def test_cross_tenant_objects_and_same_named_libraries(self):
        _, b = self.accounts()
        self.create_kb(self.b, "notes")
        self.upload(self.b, "notes", "private.txt", "needle classified")
        session = self.client.post("/chat/sessions", headers=self.b, json={"title": "secret"}).json()["session_id"]
        memory = self.client.post("/api/memory/items", headers=self.b,
                                  json={"content": "classified", "category": "fact"}).json()["id"]
        mcp = {"name": "remote", "transport": "sse", "url": "https://example.org/sse"}
        self.assertEqual(self.client.post("/api/mcp/servers", headers=self.b, json=mcp).status_code, 200)
        media = self.root / "media"
        media.mkdir()
        (media / "sample.png").write_bytes(b"sample")
        with base.connect_db() as db:
            db.execute("INSERT INTO media_files VALUES ('sample.png', ?, ?, CURRENT_TIMESTAMP)",
                       (b["user_id"], session))
        for path, field in (("/knowledgebase/list_kbs", "knowledgebases"), ("/chat/sessions", "sessions"),
                            ("/api/memory/items", "items"), ("/api/mcp/servers", "servers")):
            self.assertEqual(self.client.get(path, headers=self.a).json()[field], [])
        for method, path, kwargs in (
            ("GET", "/knowledgebase/list_kbs", {"params": {"owner_id": b["user_id"]}}),
            ("POST", "/knowledgebase/search_kb", {"json": {"kb_name": "notes", "query": "needle"}}),
            ("POST", "/knowledgebase/upload_docs", {"data": {"kb_name": "notes"}, "files": {"files": ("note.txt", b"a")}}),
            ("POST", "/knowledgebase/delete_docs", {"json": {"kb_name": "notes", "file_names": ["private.txt"]}}),
            ("DELETE", "/knowledgebase/delete_kb", {"params": {"kb_name": "notes"}}),
            ("GET", "/knowledgebase/notes/docs/private.txt/chunks", {}),
            ("GET", f"/chat/sessions/{session}", {}),
            ("PATCH", f"/chat/sessions/{session}", {"json": {"title": "changed"}}),
            ("DELETE", f"/chat/sessions/{session}", {}),
            ("POST", "/chat/agent_chat", {"json": {"session_id": session, "query": "hello"}}),
            ("GET", "/media/sample.png", {}), ("GET", "/media/unclaimed.png", {}),
            ("PATCH", f"/api/memory/items/{memory}", {"json": {"action": "archive"}}),
            ("DELETE", f"/api/memory/items/{memory}", {}),
            ("PATCH", "/api/mcp/servers/remote", {"json": {"enabled": False}}),
            ("DELETE", "/api/mcp/servers/remote", {}),
        ):
            with self.subTest(method=method, path=path):
                result = self.client.request(method, path, headers=self.a, **kwargs)
                self.assertEqual(result.status_code, 403, result.text)
        chart = self.client.get("/media/sample.png", headers=self.b)
        self.assertEqual(chart.content, b"sample")
        self.assertIn("sandbox", chart.headers["Content-Security-Policy"])
        self.assertEqual(chart.headers["X-Content-Type-Options"], "nosniff")
        self.create_kb(self.a, "notes")
        self.upload(self.a, "notes", "private.txt", "needle public")
        for headers, allowed, denied in ((self.a, "public", "classified"), (self.b, "classified", "public")):
            result = self.client.post("/knowledgebase/search_all_kbs", headers=headers, json={"query": "needle"})
            self.assertIn(allowed, result.text)
            self.assertNotIn(denied, result.text)

    def test_chat_catalog_is_scoped_and_selected_library_is_used(self):
        _, reader = self.accounts()
        for name in ("people", "operations", "finance"):
            self.create_kb(self.a, name)
            self.upload(self.a, name, name + ".txt", "needle " + name)
        self.upload(self.a, "finance", "sealed.txt", "needle sealed")
        self.client.patch("/knowledgebase/finance/docs/sealed.txt/acl", headers=self.a,
                          json={"allowed_users": [reader["user_id"]]}).raise_for_status()
        self.client.post("/knowledgebase/create_kb", headers=self.b,
                         json={"kb_name": "other", "kb_info": "PRIVATE-OTHER"}).raise_for_status()

        prompts = []

        class SelectFinance(SearchModel):
            async def ainvoke(self, messages, **kwargs):
                prompts.append(messages[0].content)
                if isinstance(messages[-1], ToolMessage):
                    return AIMessage(content=messages[-1].content)
                return AIMessage(content="", tool_calls=[{
                    "name": "knowledge_search", "id": "selected",
                    "args": {"kb_name": "finance", "query": "needle"},
                }])

        with patch("chat.chat_routes.build_agent_graph",
                   side_effect=lambda **opts: build_agent_graph(model=SelectFinance(), **opts)):
            for scope, expected in ((["all"], ["people", "operations", "finance"]),
                                    (["finance", "other"], ["finance"])):
                response = self.client.post("/chat/agent_chat", headers=self.a, json={
                    "query": "needle", "stream": False, "enable_memory": False, "kb_scope": scope,
                })
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual([c["source"] for c in response.json()["citations"]], ["finance.txt"])
                self.assertTrue(prompts)
                for prompt in prompts:
                    self.assertNotIn("PRIVATE-OTHER", prompt)
                    text = prompt.split("[当前可用知识库清单]\n")[-1]
                    catalog, _ = json.JSONDecoder().raw_decode(text)
                    self.assertEqual(catalog, [{"kb_name": n, "kb_info": "", "doc_count": 1} for n in expected])
                prompts.clear()

    def test_document_acl_agent_views_trace_ownership_and_audit(self):
        _, reader = self.accounts()
        self.create_kb(self.a, "manual")
        self.upload(self.a, "manual", "internal.txt", "needle sensitive-contents")
        self.upload(self.a, "manual", "common.txt", "needle allowed-contents")
        doc = "/knowledgebase/manual/docs/internal.txt"
        acl = self.client.patch(doc + "/acl", headers=self.a, json={"allowed_users": [reader["user_id"]]})
        self.assertEqual(acl.status_code, 200, acl.text)
        self.assertEqual(self.client.get(doc + "/chunks", headers=self.a).status_code, 403)
        self.assertNotIn("internal.txt", self.client.get("/knowledgebase/manual/docs", headers=self.a).text)
        for path, body in (("search_kb", {"kb_name": "manual"}), ("search_all_kbs", {})):
            for mode in ("vector", "bm25", "hybrid"):
                response = self.client.post("/knowledgebase/" + path, headers=self.a,
                                            json={**body, "query": "needle", "mode": mode})
                self.assertIn("allowed-contents", response.text)
                self.assertNotIn("sensitive-contents", response.text)
        with patch("chat.chat_routes.build_agent_graph",
                   side_effect=lambda **opts: build_agent_graph(model=SearchModel(), **opts)):
            response = self.client.post("/chat/agent_chat", headers=self.a, json={
                "query": "needle", "stream": False, "kb_scope": ["manual"], "enable_memory": False,
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("allowed-contents", response.text)
        self.assertNotIn("sensitive-contents", response.text)
        self.assertTrue(self.client.get("/api/traces", headers=self.a).json()["traces"])
        self.assertFalse(self.client.get("/api/traces", headers=self.b).json()["traces"])
        self.assertEqual(self.client.post("/knowledgebase/delete_docs", headers=self.a, json={
            "kb_name": "manual", "file_names": ["common.txt"]}).json()["success"], ["common.txt"])
        self.assertEqual(self.client.delete("/knowledgebase/delete_kb", params={"kb_name": "manual"},
                                            headers=self.a).status_code, 200)
        key = self.client.post("/api/auth/api_keys", headers=self.b, json={"name": "audit"}).json()["key"]
        logs = self.client.get("/api/audit/logs", headers=self.a)
        actions = {row["action"] for row in logs.json()["logs"]}
        self.assertTrue({"delete_docs", "delete_kb", "search_kb", "acl_update", "api_key_create"} <= actions)
        for value in (key, self.password, self.secret, self.a["Authorization"].split()[1], "sensitive-contents"):
            self.assertNotIn(value, logs.text)
        self.assertEqual(len(self.client.get("/api/audit/logs?action=delete_kb&limit=1",
                                             headers=self.a).json()["logs"]), 1)
        own = self.client.get("/api/audit/logs", headers=self.b).json()["logs"]
        self.assertTrue(own)
        self.assertTrue(all(row["user_id"] == reader["user_id"] for row in own))

    def _audit_rows(self, action=None):
        url = "/api/audit/logs?limit=200"
        if action:
            url += "&action=" + action
        return self.client.get(url, headers=self.a).json()["logs"]

    def test_chat_turn_audit_records_success_without_query(self):
        admin, _ = self.accounts()
        secret_query = "AUDIT-SECRET-QUESTION-ALPHA-42"
        model = _ReplyModel(AIMessage(content="已收到"))
        with patch("chat.chat_routes.build_agent_graph",
                   side_effect=lambda **kwargs: build_agent_graph(model=model, **kwargs)):
            response = self.client.post("/chat/agent_chat", headers=self.a, json={
                "query": secret_query, "stream": False, "enable_memory": False,
            })
        self.assertEqual(response.status_code, 200, response.text)
        session_id = response.json()["session_id"]
        rows = self._audit_rows("chat_turn")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["resource_type"], "session")
        self.assertEqual(rows[0]["resource_id"], session_id)
        self.assertEqual(rows[0]["status"], "success")
        self.assertEqual(rows[0]["user_id"], admin["user_id"])
        logs = self.client.get("/api/audit/logs?limit=200", headers=self.a).text
        for secret in (secret_query, "已收到"):
            self.assertNotIn(secret, logs)

    def test_chat_approve_audit_records_success_without_payload(self):
        self.accounts()
        tool = _approval_tool()
        model = _ReplyModel(
            AIMessage(content="", tool_calls=[{
                "name": "code_interpreter", "id": "audit-call-1",
                "args": {"code": "AUDIT-SECRET-TOOL-BETA-77"},
            }]),
            AIMessage(content="审批完成"),
        )
        with patch("chat.chat_routes.build_agent_graph", side_effect=lambda **kwargs: build_agent_graph(
            model=model, **{**kwargs, "tool_list": [tool]},
        )):
            response = self.client.post("/chat/agent_chat", headers=self.a, json={
                "query": "AUDIT-SECRET-QUESTION-BETA-77", "approval_mode": "ask_sensitive",
                "enable_memory": False,
            })
            paused = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
            self.assertEqual(paused[-1]["type"], "approval_required")
            session_id = paused[-1]["session_id"]
            response = self.client.post("/chat/approve", headers=self.a, json={
                "session_id": session_id, "interrupt_id": paused[-1]["interrupt_id"], "decision": "approve",
            })
            finished = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
        self.assertEqual(finished[-1]["type"], "done")
        turns = [row for row in self._audit_rows("chat_turn") if row["resource_id"] == session_id]
        approvals = [row for row in self._audit_rows("chat_approve") if row["resource_id"] == session_id]
        self.assertEqual(len(turns), 1)
        self.assertEqual(len(approvals), 1)
        for row in (*turns, *approvals):
            self.assertEqual((row["resource_type"], row["status"]), ("session", "success"))
        logs = self.client.get("/api/audit/logs?limit=200", headers=self.a).text
        for secret in ("AUDIT-SECRET-QUESTION-BETA-77", "AUDIT-SECRET-TOOL-BETA-77", "审批完成"):
            self.assertNotIn(secret, logs)

    def test_chat_turn_failure_is_recorded_once(self):
        self.accounts()
        secret_query = "AUDIT-SECRET-QUESTION-GAMMA-91"
        with patch("chat.chat_routes.build_agent_graph",
                   side_effect=lambda **kwargs: build_agent_graph(model=_BrokenModel(), **kwargs)):
            response = self.client.post("/chat/agent_chat", headers=self.a, json={
                "query": secret_query, "stream": False, "enable_memory": False,
            })
        self.assertEqual(response.status_code, 502, response.text)
        session_id = response.json()["session_id"]
        rows = self._audit_rows("chat_turn")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["resource_type"], "session")
        self.assertEqual(rows[0]["resource_id"], session_id)
        self.assertEqual(rows[0]["status"], "failure")
        self.assertNotIn(secret_query, self.client.get("/api/audit/logs?limit=200", headers=self.a).text)

    def test_forbidden_chat_route_is_audited_as_failure(self):
        self.accounts()
        session_id = self.client.post("/chat/sessions", headers=self.b,
                                      json={"title": "foreign"}).json()["session_id"]
        response = self.client.post("/chat/agent_chat", headers=self.a, json={
            "session_id": session_id, "query": "AUDIT-SECRET-FOREIGN-DELTA-13", "stream": False,
        })
        self.assertEqual(response.status_code, 403, response.text)
        rows = self._audit_rows("chat_turn")
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["resource_type"], rows[0]["status"]), ("session", "failure"))
        self.assertNotIn("AUDIT-SECRET-FOREIGN-DELTA-13",
                         self.client.get("/api/audit/logs?limit=200", headers=self.a).text)
