"""P2 coverage: structured logs, throttling, health, rebuild, connectors and backup."""

import base64
import hashlib
import hmac
import io
import json
import logging
import os
import secrets
import sqlite3
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage
from scripts.backup_db import create_backup, restore_backup, verify_backup

from agent.graph import build_agent_graph
from app_server import app
from tests.auth_fixture import isolated_client
from utils.logging_config import ACCESS_LOGGER, StructuredJsonFormatter
from utils.rate_limit import SlidingWindowLimiter, limiter


class _OfflineModel:
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        return AIMessage(content="收到。")


class StructuredLoggingAndThrottleTests(unittest.TestCase):
    def test_idle_buckets_expire_without_resetting_active_limits(self):
        throttle = SlidingWindowLimiter(limit=2, window_seconds=60)
        throttle.check("active", now=0)
        for i in range(100):
            throttle.check(str(i), now=1)
        throttle.check("active", now=30)
        self.assertTrue(throttle.check("active", now=61)[0])
        self.assertFalse(throttle.check("active", now=62)[0])
        self.assertEqual(len(throttle._hits), 1)

    def test_structured_log_is_whitelisted_and_masked(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="p2-log-")))
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(StructuredJsonFormatter())
        access = logging.getLogger(ACCESS_LOGGER)
        access.addHandler(handler)
        self.addCleanup(access.removeHandler, handler)
        with (
            patch.dict(os.environ, {"BOCHA_API_KEY": "secret-env-fixture"}),
            isolated_client(app, root) as client,
        ):
            response = client.get("/api/status", params={
                "password": "secret-should-never-appear", "token": "query-token-fixture",
            })
            self.assertEqual(response.status_code, 200, response.text)
        lines = [line for line in stream.getvalue().splitlines() if line.startswith("{")]
        self.assertTrue(lines)
        record = json.loads(lines[-1])
        self.assertEqual(set(record), {
            "timestamp", "level", "trace_id", "user_id", "method", "path", "status", "latency_ms",
        })
        self.assertEqual(record["method"], "GET")
        self.assertEqual(record["path"], "/api/status")
        self.assertEqual(record["status"], 200)
        for secret in ("secret-should-never-appear", "query-token-fixture", "secret-env-fixture"):
            self.assertNotIn(secret, stream.getvalue())

    def test_trace_header_matches_recorded_trace_id(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="p2-trace-")))
        with isolated_client(app, root) as client, patch(
            "chat.chat_routes.build_agent_graph",
            side_effect=lambda **settings: build_agent_graph(model=_OfflineModel(), **settings),
        ):
            response = client.post("/chat/agent_chat", json={
                "query": "你好", "stream": False, "enable_memory": False,
            })
            self.assertEqual(response.status_code, 200, response.text)
            trace_id = response.json()["telemetry"]["trace_id"]
            self.assertEqual(response.headers["X-Trace-Id"], trace_id)
            traces = client.get("/api/traces").json()["traces"]
        self.assertTrue(any(item["trace_id"] == trace_id for item in traces))

    def test_low_threshold_returns_429_with_retry_after(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="p2-limit-")))
        with isolated_client(app, root) as client, patch.object(limiter, "_limit", 5):
            for _ in range(5):
                self.assertEqual(client.get("/api/status").status_code, 200)
            denied = client.get("/api/status")
            self.assertEqual(denied.status_code, 429, denied.text)
            self.assertGreaterEqual(int(denied.headers["Retry-After"]), 1)
            self.assertTrue(denied.headers["X-Trace-Id"])
            # Health probes stay available for container orchestrators.
            self.assertEqual(client.get("/api/health").status_code, 200)


class HealthProbeTests(unittest.TestCase):
    def test_health_reports_all_checks_without_secrets(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="p2-health-")))
        with isolated_client(app, root) as client:
            response = client.get("/api/health")
            self.assertEqual(response.status_code, 200, response.text)
            payload = response.json()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["database"], "ok")
        self.assertEqual(set(payload["checks"]), {"database", "directories", "disk", "sqlite_vec"})
        self.assertEqual(set(payload["checks"]["directories"]), {"knowledgebases", "files", "database"})
        self.assertNotIn(str(root), json.dumps(payload))
        self.assertGreaterEqual(payload["checks"]["disk"]["free_mb"], 0)

    def test_database_failure_returns_503(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="p2-health-db-")))
        with isolated_client(app, root) as client, patch(
            "app_server.connect_db", side_effect=sqlite3.OperationalError("database locked")
        ):
            response = client.get("/api/health")
        self.assertEqual(response.status_code, 503, response.text)
        payload = response.json()
        self.assertEqual(payload["status"], "unavailable")
        self.assertEqual(payload["database"], "error")
        self.assertEqual(payload["checks"]["database"]["status"], "error")

    def test_low_disk_returns_503(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="p2-health-disk-")))
        usage = SimpleNamespace(total=10**9, used=10**9 - 1, free=1)
        with (
            isolated_client(app, root) as client,
            patch.dict(os.environ, {"MIN_FREE_DISK_MB": "64"}),
            patch("app_server.shutil.disk_usage", return_value=usage),
        ):
            response = client.get("/api/health")
        self.assertEqual(response.status_code, 503, response.text)
        self.assertEqual(response.json()["checks"]["disk"]["status"], "error")


class RebuildAndConnectorTests(unittest.TestCase):
    def test_rebuild_uses_documents_current_at_write_lock(self):
        from knowledgebase_server import knowledge_route

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with isolated_client(app, root) as client:
            self._create(client, "notes")
            self._upload(client, "notes", "one.txt", "first")
            transaction = knowledge_route._index_transaction

            def after_delete(db, name, status):
            # Another writer completed its deletion just before BEGIN IMMEDIATE.
                with closing(sqlite3.connect(root / "info.db")) as writer, writer:
                    writer.execute("DELETE FROM kb_documents WHERE filename='one.txt'")
                next((root / "files").rglob("one.txt")).unlink()
                return transaction(db, name, status)

            with patch.object(knowledge_route, "_index_transaction", after_delete):
                response = client.post("/knowledgebase/notes/rebuild")
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(client.get("/knowledgebase/notes/docs").json()["documents"], [])

    def test_rebuild_recovers_missing_vector_table_in_one_pass(self):
        from knowledgebase_server import vector_store
        from tests.test_vector_store import FakeEmbeddings

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with isolated_client(app, root) as client, patch.object(vector_store, "get_embedding", return_value=FakeEmbeddings()):
            self._create(client, "notes")
            self._upload(client, "notes", "one.txt", "first")
            index = next((root / "knowledgebases").rglob("index.sqlite"))
            with closing(sqlite3.connect(index)) as db:
                self.assertTrue(vector_store._load_sqlite_vec(db))
                db.execute("DROP TABLE chunks_vec")
            response = client.post("/knowledgebase/notes/rebuild")
            self.assertEqual(response.status_code, 200, response.text)
            with closing(sqlite3.connect(index)) as db:
                self.assertEqual(db.execute("SELECT ready FROM chunks_vec_state").fetchone(), (1,))
                self.assertTrue(vector_store._load_sqlite_vec(db))
                self.assertEqual(db.execute("SELECT count(*) FROM chunks_vec").fetchone(), (1,))

    def test_sync_skips_linked_directories_and_hashes_the_bytes_stored(self):
        from db_server.knowledge_base_repository import get_kb_document

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source, outside = root / "allowed", root / "other"
        source.mkdir()
        outside.mkdir()
        (outside / "excluded.txt").write_bytes(b"excluded")
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(outside), str(source / "linked"))
        else:
            (source / "linked").symlink_to(outside, target_is_directory=True)
        original = source / "one.txt"
        original.write_bytes(b"first")

        def during_edit(*args):
            if args[-1] == "one.txt":
                original.write_bytes(b"second")
            return get_kb_document(*args)

        with (
            isolated_client(app, root) as client,
            patch.dict(os.environ, {"CONNECTOR_SYNC_ROOTS": str(source)}),
            patch("connectors.local_sync.get_kb_document", during_edit),
        ):
            self._create(client, "notes")
            reply = client.post("/api/connectors/sync_dir", json={"root": str(source), "kb_name": "notes"})
            self.assertEqual(reply.status_code, 200, reply.text)
            docs = client.get("/knowledgebase/notes/docs").json()["documents"]
            with self.subTest("directory link"):
                self.assertEqual([doc["filename"] for doc in docs], ["one.txt"])
            stored = next((root / "files").rglob("one.txt")).read_bytes()
            digest = next(doc["file_hash"] for doc in docs if doc["filename"] == "one.txt")
            self.assertEqual(digest, hashlib.sha256(stored).hexdigest())

    def test_webhook_bounds_and_signature_errors(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with isolated_client(app, root) as client, patch.dict(os.environ, {"FEISHU_WEBHOOK_TOKEN": "fixture"}):
            url = "/api/connectors/webhook/feishu"
            cases = [
                ({"content": iter([b" " * 1024**2, b"x"])}, 413),
                ({"params": {"timestamp": str(int(time.time())), "nonce": "sample", "msg_signature": "错误"}}, 403),
                ({"params": {"timestamp": "9" * 400, "nonce": "sample", "msg_signature": "bad"}}, 401),
            ]
            for kwargs, status in cases:
                with self.subTest(status=status):
                    self.assertEqual(client.post(url, **kwargs).status_code, status)

    def test_signed_webhook_validation_and_replay_across_aliases(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with isolated_client(app, root) as client, patch.dict(os.environ, {"FEISHU_WEBHOOK_TOKEN": "fixture"}):
            timestamp = str(int(time.time()))

            def send(platform, payload):
                body = json.dumps(payload).encode()
                signed = f"{timestamp}\nsample\nFEISHU\n".encode() + body
                signature = base64.b64encode(hmac.digest(b"fixture", signed, "sha256")).decode()
                return client.post("/api/connectors/webhook/" + platform, content=body, params={
                    "timestamp": timestamp, "nonce": "sample", "msg_signature": signature,
                })

            for payload in ({"query": "test", "top_k": 0}, {"text": "x" * 501}, {"query": "test", "kb_name": ".."}):
                with self.subTest(field=list(payload)):
                    self.assertEqual(send("feishu", payload).status_code, 422)
            valid = {"query": "hello"}
            self.assertEqual(send("feishu", valid).status_code, 200)
            self.assertEqual(send("lark", valid).status_code, 403)

    def _create(self, client, name):
        response = client.post("/knowledgebase/create_kb", json={"kb_name": name})
        self.assertEqual(response.status_code, 200, response.text)

    def _upload(self, client, kb, name, text, acl=None):
        fields = {"kb_name": kb}
        if acl is not None:
            fields["allowed_users_json"] = json.dumps(acl)
        response = client.post(
            "/knowledgebase/upload_docs", data=fields,
            files={"files": (name, text.encode("utf-8"), "text/plain")},
        )
        self.assertEqual(response.json()["success"], 1, response.text)

    def test_rebuild_reindexes_and_preserves_acl(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="p2-rebuild-")))
        with isolated_client(app, root) as client:
            owner = client.get("/api/auth/me").json()["user_id"]
            self._create(client, "手册")
            self._upload(client, "手册", "制度.txt", "年假 public-policy", acl=[owner, "reader"])
            index = root / "knowledgebases" / owner / "手册" / "index.sqlite"
            with closing(sqlite3.connect(index)) as db:
                db.execute("DELETE FROM chunks")
                db.commit()
            before = client.get("/knowledgebase/手册/docs").json()["documents"][0]
            self.assertEqual(
                client.post("/knowledgebase/search_kb", json={
                    "kb_name": "手册", "query": "年假", "mode": "bm25", "rerank": False,
                }).json()["results"], [],
            )
            response = client.post("/knowledgebase/手册/rebuild")
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["rebuilt"], ["制度.txt"])
            hits = client.post("/knowledgebase/search_kb", json={
                "kb_name": "手册", "query": "年假", "mode": "bm25", "rerank": False,
            }).json()["results"]
            self.assertEqual(len(hits), 1)
            after = client.get("/knowledgebase/手册/docs").json()["documents"][0]
            self.assertEqual(after["allowed_users_json"], before["allowed_users_json"])
            self.assertEqual(after["file_hash"], before["file_hash"])
            actions = [row["action"] for row in client.get("/api/audit/logs").json()["logs"]]
            self.assertIn("rebuild_kb", actions)

    def test_rebuild_rejects_foreign_tenant(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="p2-rebuild-acl-")))
        with isolated_client(app, root) as client:
            self._create(client, "私有库")
            invite = client.post("/api/auth/invites").json()["code"]
            client.headers.pop("Authorization")
            reply = client.post("/api/auth/register", json={
                "username": "second", "password": secrets.token_urlsafe(24), "invite_code": invite,
            })
            self.assertEqual(reply.status_code, 200, reply.text)
            client.headers["Authorization"] = "Bearer " + reply.json()["access_token"]
            response = client.post("/knowledgebase/私有库/rebuild")
        self.assertEqual(response.status_code, 403, response.text)

    def test_sync_dir_is_incremental_and_confined_to_whitelist(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="p2-sync-")))
        source = root / "allowed"
        source.mkdir()
        (source / "one.txt").write_text("vacation policy", encoding="utf-8")
        token = "connector-secret-fixture"
        with (
            patch.dict(os.environ, {
                "CONNECTOR_SYNC_ROOTS": str(source), "WECOM_WEBHOOK_TOKEN": token,
            }),
            isolated_client(app, root) as client,
        ):
            owner = client.get("/api/auth/me").json()["user_id"]
            self._create(client, "连接器库")
            url = "/api/connectors/sync_dir"
            first = client.post(url, json={"root": str(source), "kb_name": "连接器库"})
            self.assertEqual(first.status_code, 200, first.text)
            self.assertEqual(first.json()["added"], 1)
            second = client.post(url, json={"root": str(source), "kb_name": "连接器库"})
            self.assertEqual(second.json()["skipped"], 1)
            (source / "one.txt").write_text("vacation updated", encoding="utf-8")
            third = client.post(url, json={"root": str(source), "kb_name": "连接器库"})
            self.assertEqual(third.json()["updated"], 1)
            outside = client.post(url, json={"root": str(root / "elsewhere"), "kb_name": "连接器库"})
            self.assertIn(outside.status_code, (400, 403))

            body = json.dumps({"query": "vacation", "kb_name": "连接器库"}).encode()
            timestamp = str(int(time.time()))
            nonce = "nonce-fixture"
            signed = f"{timestamp}\n{nonce}\nWECOM\n".encode() + body
            signature = base64.b64encode(hmac.new(token.encode(), signed, hashlib.sha256).digest()).decode()
            headers = {
                "X-WeCom-Timestamp": timestamp,
                "X-WeCom-Nonce": nonce,
                "X-WeCom-Signature": signature,
            }
            with patch.dict(os.environ, {"WECOM_WEBHOOK_USER_ID": owner}):
                reply = client.post("/api/connectors/webhook/wecom", content=body, headers=headers)
            self.assertEqual(reply.status_code, 200, reply.text)
            self.assertEqual(reply.json()["sources"][0]["source"], "one.txt")
            bad = client.post("/api/connectors/webhook/wecom", content=body, headers={**headers, "X-WeCom-Signature": "bad"})
            self.assertEqual(bad.status_code, 403)
            missing = client.post("/api/connectors/webhook/wecom", content=body)
            self.assertEqual(missing.status_code, 401)


class BackupTests(unittest.TestCase):
    def test_backup_restore_roundtrip(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="p2-backup-")))
        db = root / "info.db"
        with closing(sqlite3.connect(db)) as connection:
            connection.execute("CREATE TABLE demo (id INTEGER PRIMARY KEY, value TEXT)")
            connection.execute("INSERT INTO demo(value) VALUES (?)", ("完整数据",))
            connection.commit()
        kb = root / "kb" / "collection"
        kb.mkdir(parents=True)
        (kb / "index.sqlite").write_bytes(b"index-bytes")
        files = root / "files" / "owner"
        files.mkdir(parents=True)
        (files / "note.txt").write_text("原文", encoding="utf-8")
        archive = create_backup(
            db_path=db, kb_dir=kb.parent, files_dir=files.parent, output_dir=root / "backups",
        )
        manifest = verify_backup(archive)
        self.assertEqual(manifest["knowledgebase_files"], 1)
        self.assertEqual(manifest["document_files"], 1)
        restored = restore_backup(archive, root / "restored")
        with closing(sqlite3.connect(restored)) as connection:
            self.assertEqual(connection.execute("SELECT value FROM demo").fetchone()[0], "完整数据")
        self.assertEqual(
            (root / "restored" / "knowledgebases" / "collection" / "index.sqlite").read_bytes(),
            b"index-bytes",
        )
        self.assertEqual(
            (root / "restored" / "data" / "owner" / "note.txt").read_text(encoding="utf-8"),
            "原文",
        )


if __name__ == "__main__":
    unittest.main()
