"""Offline ranking, provider fallback, and multi-query tool coverage."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from langchain_core.documents import Document

from app_server import app
from tests.auth_fixture import isolated_client
from knowledgebase_server import reranker, vector_store
from tools.tools_select import knowledge_search_tool


class RerankerTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"SILICONFLOW_API_KEY": ""}))

    def test_rerank_promotes_exact_phrases_and_deduplicates(self):
        for kb, query, distractor, good in (
            ("english", "annual leave policy", "policy leave annual policy leave annual", "annual leave policy"),
            ("chinese", "年假申请", "年假和申请是不同章节，年假一栏，请参照申请一栏。", "年假申请流程"),
        ):
            with self.subTest(query=query):
                vector_store.add_documents(kb, [
                    Document(page_content=distractor, metadata={"source": "terms.txt", "chunk_index": 0}),
                    *[Document(
                        page_content=f"{good}。" + "背景说明 background information " * 35,
                        metadata={"source": "guide.md", "chunk_index": 0, "page": 4},
                    ) for _ in range(2)],
                ], kb_dir=self.root)
                settings = {"k": 3, "mode": "bm25", "kb_dir": self.root, "online_rerank": False}
                before = vector_store.search_kb_docs(kb, query, rerank=False, **settings)
                after = vector_store.search_kb_docs(kb, query, rerank=True, **settings)
                self.assertEqual([hit["sources"] for hit in before], ["terms.txt", "guide.md"])
                self.assertEqual([hit["sources"] for hit in after], ["guide.md", "terms.txt"])
                self.assertIsNone(before[0]["rerank_score"])
                self.assertGreater(after[0]["rerank_score"], after[1]["rerank_score"])

    def test_provider_rank_and_invalid_payload_fallback(self):
        hits = [
            {"sources": "exact.txt", "page_contents": "annual leave policy"},
            {"sources": "related.txt", "page_contents": "annual policy"},
        ]
        request = httpx.Request("POST", "https://provider.test/v1/rerank")
        response = httpx.Response(200, request=request, json={"results": [
            {"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.4},
        ]})
        with (
            patch.dict(os.environ, {"SILICONFLOW_API_KEY": "fake", "RERANK_MODEL": "test-reranker"}),
            patch.object(httpx, "post", return_value=response) as post,
        ):
            result = reranker.rerank_hits("annual leave policy", hits, k=2)
            self.assertEqual(result[0]["sources"], "related.txt")
            self.assertEqual(result[0]["rerank_score"], 0.9)
            self.assertEqual(post.call_args.kwargs["json"]["model"], "test-reranker")
            self.assertTrue(post.call_args.args[0].endswith("/rerank"))
            strong_candidates = [{**hit, "relevance_score": 1.0} for hit in hits]
            self.assertEqual(
                reranker.rerank_hits("annual leave policy", strong_candidates, k=2, min_relevance=0.95), []
            )
            post.return_value = httpx.Response(200, request=request, json={"results": []})
            with self.assertLogs(reranker.__name__, level="WARNING"):
                result = reranker.rerank_hits("annual leave policy", hits, k=2)
        self.assertEqual(result[0]["sources"], "exact.txt")

    def test_structured_tool_expands_queries_within_scope(self):
        with patch.object(vector_store, "KB_DIR", self.root):
            vector_store.add_documents("allowed", [
                Document(page_content="annual leave policy", metadata={"source": "leave.txt"}),
                Document(page_content="员工须提交差旅报销单。", metadata={"source": "travel.txt"}),
            ])
            vector_store.add_documents("other", [
                Document(page_content="差旅报销单", metadata={"source": "private.txt"}),
            ])
            result = knowledge_search_tool.invoke({
                "type": "tool_call", "name": "knowledge_search", "id": "search-1",
                "args": {"query": "annual leave policy", "queries": ["差旅报销单", "差旅报销单"]},
            }, {"configurable": {"kb_scope": ["allowed"]}})
        self.assertEqual(result.status, "success")
        citations = result.artifact["citations"]
        self.assertEqual({item["source"] for item in citations}, {"leave.txt", "travel.txt"})
        self.assertEqual(len(citations), 2)
        self.assertTrue(all(item["rerank_score"] is not None for item in citations))

    def test_both_search_routes_default_to_rerank_and_allow_opt_out(self):
        with isolated_client(app, self.root) as client:
            response = client.post("/knowledgebase/create_kb", json={"kb_name": "guide"})
            self.assertEqual(response.status_code, 200, response.text)
            upload = client.post(
                "/knowledgebase/upload_docs", data={"kb_name": "guide"},
                files={"files": ("manual.txt", "员工手册规定年假申请流程。".encode(), "text/plain")},
            )
            self.assertEqual(upload.json()["success"], 1, upload.text)

            for route, payload in (
                ("search_kb", {"kb_name": "guide", "query": "年假申请"}),
                ("search_all_kbs", {"query": "年假申请"}),
            ):
                with self.subTest(route=route):
                    response = client.post(f"/knowledgebase/{route}", json=payload)
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertGreater(response.json()["results"][0]["rerank_score"], 0)
                    response = client.post(f"/knowledgebase/{route}", json={**payload, "rerank": False})
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertIsNone(response.json()["results"][0]["rerank_score"])
                    response = client.post(f"/knowledgebase/{route}", json={
                        **payload, "query": "年假申请 zebra", "mode": "bm25", "rerank": False, "min_relevance": 1.0,
                    })
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.json()["results"], [])
