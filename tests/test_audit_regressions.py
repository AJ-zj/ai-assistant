"""Regression tests for bugs found during the full backend, agent, and tools audit."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.context_manager import assemble_and_compact_messages
from agent.telemetry import TurnTrace, TraceRecorder, span
from knowledgebase_server.loader.load import validate_path_component
from knowledgebase_server.reranker import _offline_scores
from tests.auth_fixture import isolated_client


class AuditRegressionTests(unittest.TestCase):
    def test_windows_reserved_names_rejected_with_trailing_spaces_and_console_devices(self):
        for bad in ("CON .txt", "NUL .md", "COM1 .txt", "CONIN$", "CONOUT$", "CONIN$.txt"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_path_component(bad)
        self.assertEqual(validate_path_component("console.md"), "console.md")

    def test_offline_reranker_matches_english_plurals(self):
        scores = _offline_scores(["snapshots"], ["daily database snapshot policy"])
        self.assertGreater(scores[0], 0.0)
        vac = _offline_scores(["vacations"], ["upcoming vacation schedule"])
        self.assertGreater(vac[0], 0.0)

    def test_context_compaction_handles_missing_call_id_and_orphan_tool_message(self):
        # Missing tool call id (constructed bypassing Pydantic validation) must not raise KeyError.
        msgs_missing_id = [
            HumanMessage(content="问题"),
            AIMessage.model_construct(content="", tool_calls=[{"name": "echo", "args": {}}]),
            ToolMessage(content="结果", name="echo", tool_call_id="c1"),
        ]
        result, _ = assemble_and_compact_messages(msgs_missing_id, system_prompt="sys", context_budget_tokens=1000)
        self.assertTrue(result)

        # Interrupted tool call pair compacted with tiny budget must not leave an orphan ToolMessage.
        interrupted = [
            HumanMessage(content="背景" * 200),
            AIMessage(content="", tool_calls=[{"id": "c1", "name": "search", "args": {"q": "a"}}]),
            HumanMessage(content="插话一下"),
            ToolMessage(content="检索结果", name="search", tool_call_id="c1"),
        ]
        compacted, details = assemble_and_compact_messages(
            interrupted, system_prompt="sys", context_budget_tokens=180, keep_recent_messages=1,
        )
        self.assertTrue(details["compacted"])
        orphan_tools = [
            m for m in compacted
            if isinstance(m, ToolMessage)
            and not any(isinstance(a, AIMessage) and any(c.get("id") == m.tool_call_id for c in (a.tool_calls or ())) for a in compacted)
        ]
        self.assertEqual(orphan_tools, [])

    def test_context_compaction_skips_header_only_summary_and_tracks_tool_clipping(self):
        msgs = [
            HumanMessage(content="你好"),
            AIMessage(content="在的"),
            HumanMessage(content="帮我读工具"),
            ToolMessage(content="x" * 6000, name="search", tool_call_id="t1"),
        ]
        _, details = assemble_and_compact_messages(
            msgs, system_prompt="sys", context_budget_tokens=500, tool_output_char_limit=200, tool_output_token_limit=80,
        )
        self.assertTrue(details["compacted"])
        self.assertEqual(details["dropped_messages"], 0)

    def test_telemetry_counts_deep_synthesizer_token_usage(self):
        recorder = TraceRecorder()
        trace = TurnTrace("s-deep", recorder)
        with trace.activate():
            with span("sterlet.deep.synthesizer", model="mock") as sp:
                sp.set_attribute("usage_source", "estimated")
                sp.set_attribute("input_tokens", 100)
                sp.set_attribute("output_tokens", 25)
                sp.set_attribute("total_tokens", 125)
        trace.finish("completed")
        self.assertEqual(recorder.recent(1)[0]["usage"]["total_tokens"], 125)

    def test_deeply_nested_acl_json_and_oversized_offset_return_4xx_not_500(self):
        from app_server import app

        with TemporaryDirectory(prefix="sterlet-audit-http-") as tmp:
            with isolated_client(app, Path(tmp)) as client:
                client.post("/knowledgebase/create_kb", json={"kb_name": "audit"}).raise_for_status()
                res = client.post(
                    "/knowledgebase/upload_docs",
                    data={"kb_name": "audit", "allowed_users_json": "[" * 5000},
                    files={"files": ("a.txt", b"hello")},
                )
                self.assertEqual(res.status_code, 422)
                self.assertEqual(client.get(f"/api/audit/logs?offset={2**63}").status_code, 422)
                self.assertEqual(client.get(f"/knowledgebase/audit/docs/a.txt/chunks?offset={2**63}").status_code, 422)

    def test_issue_token_tolerates_empty_jwt_expire_env(self):
        from auth.security import Identity, issue_token

        with patch("auth.security.get_env", return_value=""), patch("auth.security.jwt_secret", return_value="x" * 40):
            token = issue_token(Identity("u1", "alice", "user"))
            self.assertIn("access_token", token)

    def test_hard_split_preserves_multibyte_utf8_characters(self):
        from knowledgebase_server.loader.load import _hard_split

        sample = "你好世界测试🚀数据库快照备份" * 4
        pieces = _hard_split(sample, 4)
        self.assertGreater(len(pieces), 1)
        for piece in pieces:
            self.assertNotIn("\ufffd", piece)
        self.assertEqual("".join(pieces), sample)

    def test_vector_store_wal_and_bilingual_coverage(self):
        import sqlite3
        from contextlib import closing
        from langchain_core.documents import Document
        from knowledgebase_server.vector_store import add_documents, search_all_kbs_docs

        with TemporaryDirectory(prefix="sterlet-wal-test-") as tmp:
            kb_dir = Path(tmp) / "kbs"
            add_documents(
                "ops",
                [Document(page_content="Daily database snapshot at 02:15 UTC.", metadata={"source": "backup.md", "chunk_index": 0})],
                kb_dir=kb_dir,
                lexical_only=True,
            )
            index = next(kb_dir.rglob("index.sqlite"))
            with closing(sqlite3.connect(index)) as db:
                mode = db.execute("PRAGMA journal_mode").fetchone()[0]
                self.assertEqual(mode.lower(), "wal")
            hits = search_all_kbs_docs(
                "数据库快照每天什么时候备份？请说明时区。 snapshot",
                k=3, mode="bm25", rerank=False, kb_dir=kb_dir, online_rerank=False,
            )
            self.assertTrue(hits and hits[0]["sources"] == "backup.md")

    def test_multimodal_list_content_survives_compaction_as_list(self):
        msgs = [
            HumanMessage(content=[
                {"type": "text", "text": "描述这张图表 " + "背景说明。" * 80},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ]),
        ]
        compacted, _ = assemble_and_compact_messages(msgs, system_prompt="sys", context_budget_tokens=160)
        human = next(m for m in compacted if isinstance(m, HumanMessage))
        self.assertIsInstance(human.content, list)
        self.assertTrue(any(isinstance(b, dict) and b.get("type") == "text" for b in human.content))

    def test_office_zip_bomb_rejected_by_actual_stream_byte_cap(self):
        from io import BytesIO
        from zipfile import ZIP_DEFLATED, ZipFile
        from utils import upload_validation

        buf = BytesIO()
        with ZipFile(buf, "w", compression=ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", "<Types/>")
            zf.writestr("_rels/.rels", "<Relationships/>")
            zf.writestr("word/document.xml", "<document/>")
            zf.writestr("word/media/bomb.bin", b"A" * 200_000)
        with patch.object(upload_validation, "MAX_FILE_BYTES", 10_000):
            self.assertFalse(upload_validation._valid_office(buf.getvalue(), ".docx"))

    def test_web_fetch_dns_inflight_cap_fast_fails(self):
        import time
        import httpx
        from tools import web_fetch

        with web_fetch._DNS_LOCK:
            web_fetch._INFLIGHT_DNS_HOSTS["slow.example"] = web_fetch._DNS_HOST_LIMIT
        try:
            with self.assertRaisesRegex(ValueError, "繁忙"):
                web_fetch._resolve_url(httpx.URL("https://slow.example/"), time.monotonic() + 5)
        finally:
            with web_fetch._DNS_LOCK:
                web_fetch._INFLIGHT_DNS_HOSTS.pop("slow.example", None)
