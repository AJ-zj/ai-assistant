"""Offline coverage for local ingestion, ranking, and saved indexes."""

import os
import sqlite3
import struct
import tempfile
import threading
import unittest
from collections import OrderedDict
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import pymupdf
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from openpyxl import Workbook

from knowledgebase_server import vector_store as vs
from knowledgebase_server.loader.load import data_loader, split_documents


class FakeEmbeddings(Embeddings):
    def embed_query(self, text):
        return [1.0, 0.0] if "千川" in text else [0.0, 1.0]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


class VectorStoreTest(unittest.TestCase):
    def test_empty_native_table_falls_back_to_saved_embeddings(self):
        doc = Document(page_content="holiday", metadata={"source": "notes.txt"})
        vs.add_documents("notes", [doc], embeddings=self.embedder)
        with closing(sqlite3.connect(self.root / "default" / "notes" / "index.sqlite")) as db, db:
            self.assertTrue(vs._load_sqlite_vec(db))
            db.execute("DELETE FROM chunks_vec WHERE chunk_id = 1")
        hits = vs.hybrid_search("notes", "vacation", mode="vector", embeddings=self.embedder)
        self.assertEqual([hit["sources"] for hit in hits], ["notes.txt"])
        self.assertAlmostEqual(hits[0]["vector_score"], 1.0)

    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory)
        self.enterContext(patch.object(vs, "KB_DIR", self.root))
        self.enterContext(patch.dict(os.environ, {"SILICONFLOW_API_KEY": ""}))
        self.embedder = FakeEmbeddings()

    def test_xlsx_returns_bounded_markdown_and_keeps_sheet_metadata(self):
        path = self.root / "库存.xlsx"
        workbook = Workbook()
        self.addCleanup(workbook.close)
        first = workbook.active
        first.title = "本月"
        first.append(["商品", "库存"])
        first.append(["A|B\n组合", 0])
        workbook.create_sheet("空表")
        last = workbook.create_sheet("上月")
        last.append(["商品", "库存"])
        last.append(["商品 C", 2])
        last.cell(2000, 50, "边界内")
        last.cell(2001, 1, "忽略的行")
        last.cell(2, 51, "忽略的列")
        last.cell(1_048_576, 16_384, "表格右下角")
        workbook.save(path)

        docs = data_loader.load_file(path, source="上传库存.xlsx")
        self.assertEqual([doc.metadata for doc in docs], [
            {"source": "上传库存.xlsx", "sheet": "本月", "page": 1},
            {"source": "上传库存.xlsx", "sheet": "上月", "page": 3},
        ])
        self.assertEqual(docs[0].page_content, "| 商品 | 库存 |\n| --- | --- |\n| A\\|B 组合 | 0 |")
        self.assertIn("边界内", docs[1].page_content)
        self.assertIn("工作表已截断", docs[1].page_content)
        for value in ("忽略的行", "忽略的列", "表格右下角"):
            self.assertNotIn(value, docs[1].page_content)
        chunks = split_documents(docs, chunk_size=80, overlap=8)
        self.assertGreater(len(chunks), len(docs))
        self.assertTrue(all(chunk.metadata["source"] == "上传库存.xlsx" for chunk in chunks))
        self.assertEqual({(chunk.metadata["sheet"], chunk.metadata["page"]) for chunk in chunks}, {
            ("本月", 1), ("上月", 3),
        })

    def test_loads_real_legacy_xls_and_splits_with_sheet_metadata(self):
        def record(opcode, content=b""):
            return struct.pack("<HH", opcode, len(content)) + content

        def label(row, column, value):
            return record(0x0004, struct.pack("<HH3sB", row, column, bytes(3), len(value)) + value)

        # A BIFF2 worksheet keeps the test independent of a third-party XLS writer.
        path = self.root / "sales.xls"
        path.write_bytes(
            record(0x0009, struct.pack("<HH", 0, 0x0010))
            + record(0x0042, struct.pack("<H", 1252))
            + label(0, 0, b"Name") + label(0, 1, b"Qty") + label(1, 0, b"Tea")
            + record(0x0003, struct.pack("<HH3sd", 1, 1, bytes(3), 42))
            + record(0x000A)
        )
        docs = data_loader.load_file(path)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].page_content, "| Name | Qty |\n| --- | --- |\n| Tea | 42.0 |")
        chunks = split_documents(docs, chunk_size=24, overlap=0)
        self.assertGreater(len(chunks), 1)
        self.assertEqual([chunk.metadata for chunk in chunks], [
            {"source": "sales.xls", "sheet": "Sheet 1", "page": 1, "chunk_index": index}
            for index in range(len(chunks))
        ])

    def test_add_hybrid_search_and_delete(self):
        docs = [
            Document(
                page_content="千川投流 ROI 止损线为二点五",
                metadata={"source": "notes/qianchuan.md", "page": 2, "chunk_index": 3},
            ),
            Document(
                page_content="Chroma 是持久化向量数据库",
                metadata={"source": "notes/chroma.md"},
            ),
        ]
        self.assertEqual(vs.add_documents("测试库", docs, embeddings=self.embedder), 2)
        self.assertTrue((self.root / "default" / "测试库" / "index.sqlite").is_file())

        hits = vs.hybrid_search("测试库", "千川", k=2, embeddings=self.embedder)
        self.assertEqual(len(hits), 2)
        hit = hits[0]
        self.assertEqual(hit["kb_name"], "测试库")
        self.assertEqual(hit["sources"], "notes/qianchuan.md")
        self.assertEqual((hit["page"], hit["chunk_index"]), (2, 3))
        self.assertAlmostEqual(hit["vector_score"], 1.0)
        self.assertGreater(hit["bm25_score"], 0)
        self.assertAlmostEqual(hit["score"], 2 / 61)

        chunks = vs.list_doc_chunks("测试库", "qianchuan.md")
        self.assertEqual([c["page_contents"] for c in chunks], [docs[0].page_content])
        self.assertEqual(vs.delete_by_source("测试库", "roma.md"), 0)
        self.assertEqual(vs.delete_by_source("测试库", "chroma.md"), 1)
        self.assertEqual(vs.list_doc_chunks("测试库", "chroma.md"), [])
        self.assertEqual(
            [d.page_content for d in vs.similarity_search(
                "测试库", "千川", embeddings=self.embedder
            )],
            [docs[0].page_content],
        )

    def test_sqlite_vec_creates_index_and_uses_native_knn(self):
        docs = [
            Document(page_content="千川近邻", metadata={"source": "target.txt"}),
            Document(page_content="另一条", metadata={"source": "other.txt"}),
        ]
        vs.add_documents("native", docs, embeddings=self.embedder)
        status = vs.get_vector_backend_status()
        self.assertEqual(status["backend"], "sqlite-vec")
        self.assertTrue(status["version"])
        with closing(sqlite3.connect(self.root / "default" / "native" / "index.sqlite")) as db:
            self.assertTrue(vs._load_sqlite_vec(db))
            sql = db.execute("SELECT sql FROM sqlite_master WHERE name = 'chunks_vec'").fetchone()[0]
            self.assertIn("USING vec0", sql)
            self.assertEqual(db.execute("SELECT chunk_id FROM chunks_vec ORDER BY chunk_id").fetchall(), [(1,), (2,)])
            with self.assertRaises(sqlite3.OperationalError):
                db.load_extension("vec0")

        with patch.object(vs.np, "dot", side_effect=AssertionError("NumPy fallback called")):
            hits = vs.hybrid_search("native", "千川", mode="vector", embeddings=self.embedder)
        self.assertEqual([hit["sources"] for hit in hits], ["target.txt", "other.txt"])
        self.assertAlmostEqual(hits[0]["score"], 1.0)
        self.assertAlmostEqual(hits[1]["score"], 0.0)

        self.assertEqual(vs.delete_by_source("native", "target.txt"), 1)
        with closing(sqlite3.connect(self.root / "default" / "native" / "index.sqlite")) as db:
            self.assertTrue(vs._load_sqlite_vec(db))
            self.assertEqual(db.execute("SELECT chunk_id FROM chunks_vec").fetchall(), [(2,)])

    def test_sqlite_vec_falls_back_when_extension_loading_is_disabled(self):
        db = Mock(spec=sqlite3.Connection)
        db.enable_load_extension.side_effect = sqlite3.NotSupportedError
        self.assertFalse(vs._load_sqlite_vec(db))
        db.load_extension.assert_not_called()

    def test_vector_knn_expands_past_duplicate_chunks(self):
        docs = [
            Document(page_content=f"千川副本 {index}", metadata={"source": "same.txt", "chunk_index": 0})
            for index in range(3)
        ] + [
            Document(page_content="千川另一个分片", metadata={"source": "next.txt"}),
            Document(page_content="无需返回", metadata={"source": "last.txt"}),
        ]
        vs.add_documents("duplicates", docs, embeddings=self.embedder)
        with patch.object(vs.np, "dot", side_effect=AssertionError("NumPy fallback called")):
            hits = vs.search_kb_docs("duplicates", "千川", mode="vector", k=2, rerank=False, embeddings=self.embedder)
        self.assertEqual([hit["sources"] for hit in hits], ["same.txt", "next.txt"])

    def test_legacy_blob_index_searches_without_native_table(self):
        doc = Document(page_content="千川", metadata={"source": "legacy.txt"})
        with patch.object(vs, "_load_sqlite_vec", return_value=False):
            vs.add_documents("legacy", [doc], embeddings=self.embedder)
            self.assertEqual(vs.get_vector_backend_status()["backend"], "numpy")
        with closing(sqlite3.connect(self.root / "default" / "legacy" / "index.sqlite")) as db, db:
            db.execute("DROP TABLE chunks_vec_state")
            self.assertEqual(db.execute("SELECT length(embedding) FROM chunks").fetchone(), (8,))
        hits = vs.hybrid_search("legacy", "千川", mode="vector", embeddings=self.embedder)
        self.assertEqual(hits[0]["sources"], "legacy.txt")
        self.assertAlmostEqual(hits[0]["vector_score"], 1.0)

    def test_dimension_change_rebuilds_native_index_and_preserves_older_blobs(self):
        old_doc = Document(page_content="旧千川", metadata={"source": "old.txt"})
        new_doc = Document(page_content="新千川", metadata={"source": "new.txt"})
        vs.add_documents("models", [old_doc], embeddings=self.embedder)
        with patch.object(self.embedder, "embed_query", return_value=[1.0, 0.0, 0.0]):
            vs.add_documents("models", [new_doc], embeddings=self.embedder)
            hits = vs.hybrid_search("models", "千川", mode="vector", embeddings=self.embedder)
        self.assertEqual([hit["sources"] for hit in hits], ["new.txt"])
        self.assertAlmostEqual(hits[0]["vector_score"], 1.0)
        hits = vs.hybrid_search("models", "千川", mode="vector", embeddings=self.embedder)
        self.assertEqual([hit["sources"] for hit in hits], ["old.txt"])
        with closing(sqlite3.connect(self.root / "default" / "models" / "index.sqlite")) as db:
            self.assertTrue(vs._load_sqlite_vec(db))
            self.assertEqual(db.execute("SELECT dimension, ready FROM chunks_vec_state").fetchone(), (3, 1))
            self.assertEqual(db.execute("SELECT chunk_id FROM chunks_vec").fetchall(), [(2,)])

    def test_attached_replacement_rolls_back_rows_and_native_index(self):
        doc = Document(page_content="千川 正常", metadata={"source": "replace.txt"})
        vs.add_documents("attached", [doc], embeddings=self.embedder)
        replacement = doc.model_copy(update={"page_content": "替换"})
        with closing(sqlite3.connect(self.root / "metadata.sqlite")) as db:
            db.execute("BEGIN IMMEDIATE")
            with self.assertRaisesRegex(RuntimeError, "rollback"), vs.attached_index(db, "attached"):
                vs.replace_attached_source(db, "replace.txt", vs.prepare_documents([replacement], self.embedder))
                raise RuntimeError("rollback")
        hits = vs.hybrid_search("attached", "千川", mode="vector", embeddings=self.embedder)
        self.assertEqual(hits[0]["page_contents"], doc.page_content)
        self.assertAlmostEqual(hits[0]["vector_score"], 1.0)

    def test_writes_without_extension_invalidate_stale_index_until_rebuild(self):
        old_doc = Document(page_content="千川", metadata={"source": "old.txt"})
        new_doc = Document(page_content="另一条", metadata={"source": "new.txt"})
        vs.add_documents("recovery", [old_doc], embeddings=self.embedder)
        with patch.object(vs, "_load_sqlite_vec", return_value=False):
            vs.delete_by_source("recovery", "old.txt")
            vs.add_documents("recovery", [new_doc], embeddings=self.embedder)
        hit = vs.hybrid_search("recovery", "千川", mode="vector", embeddings=self.embedder)[0]
        self.assertEqual(hit["sources"], "new.txt")
        self.assertAlmostEqual(hit["vector_score"], 0.0)
        vs.add_documents("recovery", [old_doc], embeddings=self.embedder)
        with patch.object(vs.np, "dot", side_effect=AssertionError("NumPy fallback called")):
            hits = vs.hybrid_search("recovery", "千川", mode="vector", embeddings=self.embedder)
        self.assertEqual([hit["sources"] for hit in hits], ["old.txt", "new.txt"])

    def test_missing_key_and_failed_vector_service_fall_back_to_bm25(self):
        doc = Document(page_content="The runners are testing 中文检索", metadata={"source": "a.txt"})
        with patch.dict(os.environ, {"SILICONFLOW_API_KEY": ""}):
            self.assertEqual(vs.add_documents("无密钥", [doc]), 1)
            result = vs.hybrid_search("无密钥", "tests 中文")[0]
            self.assertGreater(result["bm25_score"], 0)
            self.assertIsNone(result["vector_score"])
            self.assertEqual(result["score"], result["bm25_score"])

        self.assertEqual(vs.add_documents("原有向量", [doc], embeddings=self.embedder), 1)
        with (
            patch.object(self.embedder, "embed_query", side_effect=RuntimeError),
            self.assertLogs(vs.__name__, level="WARNING"),
        ):
            result = vs.hybrid_search("原有向量", "中文", mode="vector", embeddings=self.embedder)[0]
        self.assertIsNone(result["vector_score"])
        self.assertGreater(result["bm25_score"], 0)

        with (
            patch.object(self.embedder, "embed_documents", side_effect=RuntimeError),
            self.assertLogs(vs.__name__, level="WARNING"),
        ):
            self.assertEqual(vs.add_documents("服务故障", [doc], embeddings=self.embedder), 1)
        hit = vs.hybrid_search("服务故障", "中文", embeddings=self.embedder)[0]
        self.assertIsNone(hit["vector_score"])

    def test_embedding_client_reused_until_settings_change(self):
        with patch.dict(os.environ, {
            "SILICONFLOW_API_KEY": "fake-embedding-client",
            "SILICONFLOW_BASE_URL": "https://embeddings.test/v1",
            "EMBEDDING_MODEL": "test-embedder",
        }):
            model = vs.get_embedding()
            self.assertIsInstance(model, vs.OpenAIEmbeddings)
            self.assertIs(vs.get_embedding(), model)
            with patch.dict(os.environ, {"EMBEDDING_MODEL": "other-embedder"}):
                self.assertIsNot(vs.get_embedding(), model)
                self.assertEqual(vs.get_embedding().model, "other-embedder")
            with patch.dict(os.environ, {"SILICONFLOW_API_KEY": ""}):
                self.assertIsNone(vs.get_embedding())

    def test_default_query_vectors_are_batched_and_expire_in_lru_order(self):
        model = vs.OpenAIEmbeddings(
            api_key="fake-query-cache", base_url="https://embeddings.test/v1", model="test-embedder",
        )
        with (
            patch.object(vs, "get_embedding", return_value=model),
            patch.object(vs, "_QUERY_VECTOR_CACHE", OrderedDict()),
            patch.object(vs, "_QUERY_VECTOR_CACHE_MAXSIZE", 2),
            patch.object(vs, "monotonic", return_value=10.0) as now,
            patch.object(vs.OpenAIEmbeddings, "embed_documents", return_value=[[1, 0], [0, 1]]) as batch,
            patch.object(vs.OpenAIEmbeddings, "embed_query", return_value=[0, 1]) as individual,
        ):
            vs.warm_query_vectors(["alpha", "beta", "alpha"])
            batch.assert_called_once_with(["alpha", "beta"])
            self.assertEqual(vs._query_vector("alpha", None).tolist(), [1, 0])
            individual.assert_not_called()

            self.assertEqual(vs._query_vector("gamma", None).tolist(), [0, 1])
            self.assertEqual(vs._query_vector("alpha", None).tolist(), [1, 0])
            self.assertEqual(individual.call_count, 1)
            self.assertEqual(vs._query_vector("beta", None).tolist(), [0, 1])
            self.assertEqual(individual.call_count, 2)

            now.return_value += 301
            vs._query_vector("alpha", None)
            self.assertEqual(individual.call_count, 3)

    def test_query_vectors_never_cache_explicit_or_offline_embeddings(self):
        model = vs.OpenAIEmbeddings(
            api_key="fake-explicit-query", base_url="https://embeddings.test/v1", model="test-embedder",
        )
        with (
            patch.object(vs.OpenAIEmbeddings, "embed_documents") as batch,
            patch.object(vs.OpenAIEmbeddings, "embed_query", side_effect=[[1, 0], [0, 1]]) as individual,
        ):
            vs.warm_query_vectors(["alpha", "beta"], embeddings=model)
            self.assertEqual(vs._query_vector("alpha", model).tolist(), [1, 0])
            self.assertEqual(vs._query_vector("alpha", model).tolist(), [0, 1])
            batch.assert_not_called()
            self.assertEqual(individual.call_count, 2)

        with (
            patch.object(vs, "get_embedding", return_value=self.embedder),
            patch.object(self.embedder, "embed_documents") as batch,
            patch.object(self.embedder, "embed_query", side_effect=[[1, 0], [0, 1]]) as individual,
        ):
            vs.warm_query_vectors(["alpha", "beta"])
            self.assertEqual(vs._query_vector("alpha", None).tolist(), [1, 0])
            self.assertEqual(vs._query_vector("alpha", None).tolist(), [0, 1])
            batch.assert_not_called()
            self.assertEqual(individual.call_count, 2)

    def test_cross_library_search_respects_scope_and_top_k(self):
        doc = Document(page_content="中文检索", metadata={"source": "a.txt"})
        for name in ("公开库", "内部库"):
            vs.add_documents(name, [doc], embeddings=self.embedder)
        results = vs.search_all_kbs_docs("中文", k=1, mode="bm25", kb_names=["公开库"])
        self.assertEqual([r["kb_name"] for r in results], ["公开库"])
        self.assertEqual(len(vs.search_all_kbs_docs("中文", k=1, mode="bm25")), 1)

    def test_concurrent_workers_keep_identity_and_filter_documents_before_ranking(self):
        from app_server import app
        from auth.security import Identity, service_context
        from tests.auth_fixture import isolated_client
        from tools.knowledge_search import KnowledgeSearch

        with isolated_client(app, self.root) as client, patch.object(vs, "get_embedding", return_value=self.embedder):
            # The bootstrap admin is intentionally user_id="default" for legacy
            # ownership. Use an invited second tenant (random UUID) so a lost
            # ContextVar in the workers cannot be confused with a real identity.
            code = client.post("/api/auth/invites")
            code.raise_for_status()
            invited = client.post("/api/auth/register", json={
                "username": "second-tenant", "password": "second-tenant-pass",
                "invite_code": code.json()["code"],
            })
            invited.raise_for_status()
            second_user_id = invited.json()["user"]["user_id"]
            self.assertNotEqual(second_user_id, "default")
            client.headers["Authorization"] = "Bearer " + invited.json()["access_token"]

            for name in ("alpha", "beta"):
                client.post("/knowledgebase/create_kb", json={"kb_name": name}).raise_for_status()
                for filename, text, acl in (
                    ("allowed.txt", "needle visible", "[]"), ("restricted.txt", "needle restricted", '["other-user"]'),
                ):
                    upload = client.post("/knowledgebase/upload_docs", files={"files": (filename, text, "text/plain")},
                                         data={"kb_name": name, "allowed_users_json": acl})
                    self.assertEqual(upload.json()["success"], 1, upload.text)

            rendezvous = threading.Barrier(2)
            read = vs._read_search_rows
            owners, identities = [], []

            def concurrent_read(*args, **kwargs):
                owners.append(vs.owner_id())
                identities.append(vs.current_identity())
                rendezvous.wait(timeout=10)
                return read(*args, **kwargs)

            def search(limit):
                result = client.post("/knowledgebase/search_all_kbs", json={"query": "needle", "top_k": limit})
                result.raise_for_status()
                return result.json()["results"]

            with patch.object(vs, "_read_search_rows", side_effect=concurrent_read):
                hits = search(10)
            self.assertEqual(len(owners), 2)
            self.assertEqual(owners, [second_user_id, second_user_id])
            self.assertNotEqual(second_user_id, "default")
            self.assertTrue(all(identity is not None for identity in identities))
            self.assertEqual([identity.user_id for identity in identities], [second_user_id, second_user_id])
            self.assertEqual([(hit["kb_name"], hit["sources"]) for hit in hits],
                             [("alpha", "allowed.txt"), ("beta", "allowed.txt")])
            self.assertEqual(len(search(1)), 1)

            model = vs.OpenAIEmbeddings(
                api_key="fake-multi-query", base_url="https://embeddings.test/v1", model="test-embedder",
            )
            owners.clear()
            identities.clear()
            with (
                service_context(Identity(second_user_id, "second-tenant", "user")),
                patch.object(vs, "get_embedding", return_value=model),
                patch.object(vs.OpenAIEmbeddings, "embed_documents", return_value=[[0, 1], [0, 1]]) as batch,
                patch.object(vs.OpenAIEmbeddings, "embed_query", return_value=[0, 1]) as individual,
                patch.object(vs, "_read_search_rows", side_effect=concurrent_read),
            ):
                _, citations = KnowledgeSearch(online_rerank=False).search(
                    "needle", kb_name="null", kb_scope=["alpha"], queries=["visible", "visible"],
                )
            batch.assert_called_once_with(["needle", "visible"])
            individual.assert_not_called()
            self.assertEqual(owners, [second_user_id, second_user_id])
            self.assertEqual([(item["kb_name"], item["source"]) for item in citations],
                             [("alpha", "allowed.txt")])

    def test_document_relevance_filters_background_and_can_be_overridden(self):
        docs = [Document(page_content="千川 指南", metadata={"source": "guide.txt"})]
        vs.add_documents("notes", docs, embeddings=self.embedder)
        for rerank in (False, True):
            options = dict(embeddings=self.embedder, rerank=rerank, online_rerank=False)
            with self.subTest(rerank=rerank):
                self.assertEqual(vs.search_kb_docs("notes", "photosynthesis", **options), [])
                self.assertEqual(vs.search_all_kbs_docs("photosynthesis", **options), [])
                hits = vs.search_kb_docs("notes", "千川", min_relevance=0.9, **options)
                self.assertEqual(hits[0]["sources"], "guide.txt")
                self.assertLess(hits[0]["score"], 0.04)  # RRF is only used for ranking.
        with patch.dict(os.environ, {"MIN_RELEVANCE_SCORE": "0.9"}):
            self.assertEqual(vs.search_kb_docs("notes", "指南 zebra", mode="bm25", rerank=False), [])
            hits = vs.search_kb_docs("notes", "指南 zebra", mode="bm25", rerank=False, min_relevance=0.5)
            self.assertEqual(hits[0]["sources"], "guide.txt")

    def test_uniform_vector_similarity_without_lexical_support_is_background(self):
        # This embedder maps all three strings to exactly the same vector.
        docs = [Document(page_content=topic, metadata={"source": f"{topic}.txt"}) for topic in ("travel", "payroll")]
        vs.add_documents("flat", docs, embeddings=self.embedder)
        for rerank in (True, False):
            hits = vs.search_kb_docs("flat", "photosynthesis", embeddings=self.embedder, rerank=rerank)
            self.assertEqual(hits, [])

    def test_pdf_and_markdown_loading_and_chunking(self):
        pdf = self.root / "guide.pdf"
        with pymupdf.open() as document:
            document.new_page().insert_text((50, 50), "First page")
            document.new_page().insert_text((50, 50), "Second page")
            document.save(pdf)

        pages = data_loader.load_file(pdf)
        self.assertEqual([d.metadata for d in pages], [
            {"source": "guide.pdf", "page": 1}, {"source": "guide.pdf", "page": 2}
        ])
        self.assertIn("Second page", pages[1].page_content)
        self.assertEqual(
            [(c.metadata["page"], c.metadata["chunk_index"]) for c in split_documents(pages)],
            [(1, 0), (2, 1)],
        )

        md = self.root / "指南.md"
        md.write_bytes(("# 标题\n\n检索讲解。分段示例！" * 20).encode("gb18030"))
        docs = data_loader.load_file(md)
        self.assertTrue(docs[0].page_content.startswith("# 标题"))
        chunks = split_documents(docs, chunk_size=64, overlap=8)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(c.page_content) <= 64 for c in chunks))
        self.assertEqual([c.metadata["chunk_index"] for c in chunks], list(range(len(chunks))))
        self.assertEqual({c.metadata["source"] for c in chunks}, {"指南.md"})
        self.assertTrue(all(
            before.page_content[-8:] in after.page_content
            for before, after in zip(chunks, chunks[1:])
        ))

    def test_academic_pdf_cleaning_and_sentence_aligned_overlap(self):
        from knowledgebase_server.loader.load import _clean_pdf_block

        self.assertEqual(
            _clean_pdf_block("dif\ufb01-\nculties in electro-\nchemical models"),
            "difficulties in electrochemical models",
        )
        pdf = self.root / "paper.pdf"
        with pymupdf.open() as document:
            for pno in range(1, 4):
                page = document.new_page()
                page.insert_text((40, 24), "Article https://doi.org/10.1000/test")
                if pno == 1:
                    body = (
                        "Accurate state-of-health (SOH) estimation is criti-\n"
                        "cal for reliable lithium-\nion batteries (e.g. Fig. 1). How-\n"
                        "ever, difficulties remain in electro-\nchemical models\n"
                        "and in fields such as"
                    )
                elif pno == 2:
                    body = (
                        "energy storage systems for secondary reuse. The method achieves "
                        "99.5% precision under realistic conditions."
                    )
                else:
                    body = "Finally, transfer experiments verify robustness across datasets."
                page.insert_text((40, 120), body)
                page.insert_text((40, 805), f"Journal Footer | {pno}")
            document.save(pdf)

        pages = data_loader.load_file(pdf)
        self.assertEqual(len(pages), 3)
        self.assertIn("critical for reliable lithium-ion batteries", pages[0].page_content)
        self.assertIn("difficulties remain in electrochemical models", pages[0].page_content)
        self.assertNotIn("Journal Footer", pages[1].page_content)
        self.assertNotIn("doi.org", pages[2].page_content)

        chunks = split_documents(pages, chunk_size=140, overlap=24)
        self.assertTrue(all(0 < len(c.page_content) <= 140 for c in chunks))
        # Page 1 incomplete ending should carry seamlessly onto page 2 instead of dangling mid-sentence.
        self.assertTrue(any("such as energy storage systems" in c.page_content for c in chunks))
        # Overlap must never begin a chunk with a chopped suffix fragment inside "critical" or "conditions".
        for before, after in zip(chunks, chunks[1:]):
            self.assertFalse(after.page_content.startswith(("cal ", "es ", "nd ", "ts ", "el ")))
            if before.metadata["page"] == after.metadata["page"]:
                self.assertIn(before.page_content[-24:], after.page_content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
