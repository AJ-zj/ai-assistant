"""Exercise the shipped files, tenant importer and authenticated retrieval without providers."""

import hashlib
import io
import json
import os
import sqlite3
import unittest
from contextlib import chdir, closing, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app_server import app
from auth.security import Identity, service_context
from db_server.base import connect_db
from eval.run_eval import OfflineEmbeddings
from knowledgebase_server import vector_store
from knowledgebase_server.loader.load import data_loader, split_documents
from scripts import seed_demo_kb
from tests.auth_fixture import isolated_client
from tools.knowledge_search import KnowledgeSearch


SAMPLES = Path(__file__).resolve().parents[1] / "samples" / "demo_kb"
OPS, PRODUCT = "研发与运维规范", "产品与售后规范"
SLA = "服务SLA与故障分级手册.pdf"
PRICING = "SaaS版本报价与SLA手册.pdf"
LEDGER = "季度运维成本与故障台账.xlsx"
# One tuple of recognizable facts per page or sheet, in reading order.
FACTS = {
    OPS: {
        SLA: [
            ("核心交易", "P0", "5 分钟", "30 分钟", "P3"),
            ("错误预算", "99.95%", "21.6", "80%"),
            ("战情室", "Incident Commander", "48 小时", "Five-Whys"),
            ("4821", "4899", "5%", "15 分钟", "单键回滚"),
        ],
        LEDGER: [("ECS", "RDS", "OSS", "CDN", "AI推理"), ("INC-2026-01", "INC-2026-08", "MTTR")],
        "数据库与灾备恢复SOP.md": [("RPO", "RTO", "UTC 02:15", "Binlog", "PITR")],
        "监控告警阈值表.csv": [("网关", "5xx", "RDS", "Redis", "磁盘")],
    },
    PRODUCT: {
        PRICING: [
            ("标准版", "1999", "6999", "18 万元", "文档级 ACL"),
            ("私有化", "8C16G", "100GB SSD", "JWT_SECRET", "6605"),
            ("99.95%", "10%", "25%", "次月 5 个工作日内"),
        ],
        "客服工单升级与退款规定.docx": [("VIP", "2000", "20000", "客服总监", "VP", "API Key", "\t")],
        "开发者接入FAQ.md": [("Bearer", "X-API-Key", "401", "403", "413", "429", "Webhook")],
    },
}


class DemoSeedTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="sterlet-demo-")))
        self.enterContext(chdir(self.root))
        self.enterContext(patch.dict(os.environ, {
            "SILICONFLOW_API_KEY": "", "DASHSCOPE_API_KEY": "", "OPENAI_API_KEY": "",
            "E2B_API_KEY": "", "LANGSMITH_TRACING": "false", "MIN_RELEVANCE_SCORE": "0.1",
        }))
        self.indexes, self.files, self.db = self.root / "knowledgebases", self.root / "files", self.root / "info.db"

    def seed(self, *options):
        with redirect_stdout(io.StringIO()):
            status = seed_demo_kb.main([
                "--kb-dir", str(self.indexes), "--file-dir", str(self.files), "--db-path", str(self.db), *options,
            ])
        self.assertEqual(status, 0)

    def test_bundled_files_load_and_split_without_losing_locations(self):
        for kb, files in FACTS.items():
            self.assertEqual({p.name for p in (SAMPLES / kb).iterdir() if p.is_file()}, set(files))
            for filename, facts in files.items():
                with self.subTest(filename=filename):
                    docs = data_loader.load_file(SAMPLES / kb / filename)
                    self.assertEqual(len(docs), len(facts))
                    if filename == LEDGER:
                        self.assertEqual([doc.metadata["sheet"] for doc in docs], ["云资源月度成本", "故障复盘记录"])
                        self.assertEqual([len(doc.page_content.splitlines()) - 2 for doc in docs], [9, 8])
                    for number, (doc, tokens) in enumerate(zip(docs, facts), start=1):
                        if len(facts) > 1:
                            self.assertEqual(doc.metadata["page"], number)
                        self.assertNotRegex(doc.page_content, r"[\x00\ufffd]")
                        for token in tokens:
                            self.assertIn(token, doc.page_content)
                        chunks = split_documents([doc], 400, 60)
                        self.assertTrue(chunks)
                        for chunk in chunks:
                            self.assertTrue(0 < len(chunk.page_content) <= 400)
                            self.assertEqual(chunk.metadata["source"], filename)
                            self.assertEqual(chunk.metadata.get("page"), doc.metadata.get("page"))

    def test_owner_required_unless_explicitly_bypassed(self):
        with connect_db(self.db):
            pass
        for options in ([], ["--owner", "../bad", "--allow-missing-owner"],
                        ["--file-dir", str(self.indexes), "--allow-missing-owner"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                self.seed("--offline", *options)
            self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.indexes.exists())
        self.assertFalse(self.files.exists())
        self.seed("--owner", "fixture", "--offline", "--allow-missing-owner")
        self.assertTrue((self.files / "fixture" / OPS / SLA).is_file())
        with connect_db(self.db) as db:
            self.assertFalse(db.execute("SELECT 1 FROM users").fetchone())

    def test_offline_repeated_import_and_preview(self):
        client = self.enterContext(isolated_client(app, self.root))
        with patch.object(vector_store, "get_embedding") as factory:
            self.seed("--offline")
            self.seed("--offline")
            factory.assert_not_called()
        for kb, files in FACTS.items():
            docs = client.get(f"/knowledgebase/{kb}/docs").json()["documents"]
            self.assertCountEqual([doc["filename"] for doc in docs], files.keys())
            for doc in docs:
                name = doc["filename"]
                content = (SAMPLES / kb / name).read_bytes()
                self.assertEqual((self.files / "default" / kb / name).read_bytes(), content)
                self.assertEqual(doc["file_hash"], hashlib.sha256(content).hexdigest())
                self.assertEqual(doc["file_size"], len(content))
                self.assertEqual((doc["chunk_size"], doc["overlap"]), (400, 60))
                chunks = client.get(f"/knowledgebase/{kb}/docs/{name}/chunks").json()["chunks"]
                self.assertEqual(len(chunks), doc["chunk_count"])
                self.assertEqual([c["chunk_index"] for c in chunks], list(range(len(chunks))))
                if name == LEDGER:
                    self.assertEqual({(c["page"], c["sheet"]) for c in chunks},
                                     {(1, "云资源月度成本"), (2, "故障复盘记录")})
            with closing(sqlite3.connect(self.indexes / "default" / kb / "index.sqlite")) as db:
                self.assertEqual(db.execute("SELECT COUNT(*), COUNT(embedding) FROM chunks").fetchone(),
                                 (sum(doc["chunk_count"] for doc in docs), 0))

    def test_examples_retrieve_both_pages_sheets_and_libraries(self):
        client = self.enterContext(isolated_client(app, self.root))
        self.seed("--offline")
        prompts = json.loads((SAMPLES / "demo_prompts.json").read_text(encoding="utf-8"))
        self.assertEqual(client.get("/api/demo-prompts").json(), prompts)
        self.assertEqual(len(prompts), 10)
        by_id = {item["id"]: item for item in prompts}
        search = KnowledgeSearch(online_rerank=False)
        self.enterContext(service_context(Identity("default", "test-admin", "admin")))
        for key, required in (
            ("demo-02", {(OPS, SLA, 1), (OPS, SLA, 3)}),
            ("demo-05", {(OPS, LEDGER, 1), (OPS, LEDGER, 2)}),
            ("demo-09", {(OPS, SLA, 2), (PRODUCT, PRICING, 3)}),
        ):
            item = by_id[key]
            text, citations = search.search(item["prompt"], kb_scope=item["kb_scope"])
            locations = {(c["kb_name"], c["source"], c["page"]) for c in citations}
            self.assertFalse(required - locations, (key, locations))
            if key == "demo-09":
                self.assertIn("21.6", text)
                self.assertIn("次月 5 个工作日内", text)
            for cite in citations:
                url = f"/knowledgebase/{cite['kb_name']}/docs/{cite['source']}/chunks"
                response = client.get(url, params={"offset": cite["chunk_index"], "limit": 1})
                chunk, = response.json()["chunks"]
                self.assertEqual(chunk["page"], cite["page"])
                self.assertTrue(chunk["page_contents"].startswith(cite["snippet"]))

        for sheet in data_loader.load_file(SAMPLES / OPS / LEDGER):
            name = sheet.metadata["sheet"]
            hits = client.post("/knowledgebase/search_kb", json={"kb_name": OPS, "query": name}).json()["results"]
            hit = hits[0]
            self.assertEqual((hit["sources"], hit["page"], hit["sheet"]), (LEDGER, sheet.metadata["page"], name))
            self.assertEqual(hit["page_contents"], sheet.page_content)

    def test_vectors_rebuild_and_default_hybrid_rerank(self):
        client = self.enterContext(isolated_client(app, self.root))
        self.enterContext(patch.object(vector_store, "get_embedding", return_value=OfflineEmbeddings()))
        self.seed()
        for kb, files in FACTS.items():
            index = self.indexes / "default" / kb / "index.sqlite"
            with closing(sqlite3.connect(index)) as db:
                self.assertTrue(vector_store._load_sqlite_vec(db))
                count, embedded = db.execute("SELECT COUNT(*), COUNT(embedding) FROM chunks").fetchone()
                self.assertGreaterEqual(count, len(files))
                self.assertEqual(count, embedded)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0], count)
            rebuilt = client.post(f"/knowledgebase/{kb}/rebuild").json()
            self.assertCountEqual(rebuilt["rebuilt"], files.keys())
            self.assertEqual(rebuilt["missing"], [])
        hits = client.post("/knowledgebase/search_all_kbs", json={"query": "99.95%", "top_k": 5}).json()["results"]
        self.assertTrue({(SLA, 2), (PRICING, 3)} <= {(h["sources"], h["page"]) for h in hits})
        for hit in hits:
            for key in ("vector_score", "bm25_score", "rerank_score"):
                self.assertIsInstance(hit[key], (int, float))

    def test_reset_replaces_only_target_libraries_for_one_owner(self):
        client = self.enterContext(isolated_client(app, self.root))
        self.seed("--offline")
        client.post("/knowledgebase/create_kb", json={"kb_name": "其他库"}).raise_for_status()
        for kb in (*FACTS, "其他库"):
            upload = client.post("/knowledgebase/upload_docs", data={"kb_name": kb},
                                 files={"files": ("extra.txt", b"keep", "text/plain")})
            self.assertEqual(upload.json()["success"], 1)
        client.patch(f"/knowledgebase/{OPS}/docs/{SLA}/acl", json={"allowed_users": ["default"]}).raise_for_status()
        with connect_db(self.db) as db:
            users = db.execute("SELECT * FROM users").fetchall()
        self.seed("--offline", "--owner", "second", "--allow-missing-owner")
        self.seed("--offline")
        with connect_db(self.db) as db:
            acl = db.execute("SELECT allowed_users_json FROM kb_documents WHERE owner_id='default' AND filename=?",
                             (SLA,)).fetchone()[0]
            self.assertEqual(json.loads(acl), ["default"])
        self.seed("--offline", "--reset")
        for kb, files in FACTS.items():
            self.assertEqual({p.name for p in (self.files / "default" / kb).iterdir()}, set(files))
            with closing(sqlite3.connect(self.indexes / "default" / kb / "index.sqlite")) as db:
                self.assertEqual({r[0] for r in db.execute("SELECT DISTINCT filename FROM chunks")}, set(files))
            docs = client.get(f"/knowledgebase/{kb}/docs").json()["documents"]
            self.assertCountEqual([d["filename"] for d in docs], files.keys())
        self.assertEqual((self.files / "default" / "其他库" / "extra.txt").read_bytes(), b"keep")
        self.assertEqual((self.files / "second" / OPS / SLA).read_bytes(), (SAMPLES / OPS / SLA).read_bytes())
        with connect_db(self.db) as db:
            self.assertEqual(db.execute("SELECT * FROM users").fetchall(), users)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM kb_documents WHERE owner_id='second'").fetchone()[0], 7)

    def test_interrupted_reset_restores_original_files_index_and_catalog(self):
        client = self.enterContext(isolated_client(app, self.root))
        client.post("/knowledgebase/create_kb", json={"kb_name": OPS}).raise_for_status()
        upload = client.post("/knowledgebase/upload_docs", data={"kb_name": OPS},
                             files={"files": ("old.txt", b"original", "text/plain")})
        self.assertEqual(upload.json()["success"], 1)
        with connect_db(self.db) as db:
            # Fail the second write, after the importer has installed its first original.
            db.execute("""CREATE TRIGGER interrupt_seed BEFORE INSERT ON kb_documents
                WHEN EXISTS (SELECT 1 FROM kb_documents WHERE kb_name=NEW.kb_name)
                BEGIN SELECT RAISE(ABORT, 'test interruption'); END""")
        with redirect_stderr(io.StringIO()) as output, self.assertRaises(SystemExit):
            self.seed("--offline", "--reset")
        self.assertIn("test interruption", output.getvalue())
        originals = self.files / "default" / OPS
        self.assertEqual([p.name for p in originals.iterdir()], ["old.txt"])
        self.assertEqual((originals / "old.txt").read_bytes(), b"original")
        docs = client.get(f"/knowledgebase/{OPS}/docs").json()["documents"]
        self.assertEqual([doc["filename"] for doc in docs], ["old.txt"])
        chunks = client.get(f"/knowledgebase/{OPS}/docs/old.txt/chunks").json()["chunks"]
        self.assertEqual([chunk["page_contents"] for chunk in chunks], ["original"])
