"""Offline ranking, provider fallback, and multi-query tool coverage."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

import httpx
from langchain_core.documents import Document

from app_server import app
from tests.auth_fixture import isolated_client
from knowledgebase_server import reranker, vector_store
from tools.knowledge_search import KnowledgeSearch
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

    def test_empty_candidates_skip_provider_and_singleton_keeps_semantic_score(self):
        hit = {"sources": "manual.txt", "page_contents": "员工年假政策"}
        with (
            patch.dict(os.environ, {"SILICONFLOW_API_KEY": "fake"}),
            patch.object(reranker, "_online_scores", return_value=[0.9]) as remote,
        ):
            self.assertEqual(reranker.rerank_hits("annual leave policy", [], k=3), [])
            remote.assert_not_called()
            ranked = reranker.rerank_hits("annual leave policy", [hit], k=3)
            remote.assert_called_once_with("fake", "annual leave policy", ["员工年假政策"])
        self.assertEqual(ranked[0]["rerank_score"], 0.9)

    def test_online_rerank_scores_each_unique_query_and_fuses_per_document(self):
        primary = "team vacations calendar"
        alternate = "on-call engineer lookup"
        hits = [
            {"sources": "calendar.md", "page_contents": "Vacation calendar"},
            {"sources": "alerts.md", "page_contents": "On-call engineers"},
        ]
        documents = [hit["page_contents"] for hit in hits]
        scores = {primary: [0.92, 0.05], alternate: [0.04, 0.87]}

        with (
            patch.dict(os.environ, {"SILICONFLOW_API_KEY": "fake", "MIN_RELEVANCE_SCORE": ""}),
            patch.object(reranker, "_online_scores", side_effect=lambda key, q, docs: scores.get(q, [0.0, 0.0])) as remote,
        ):
            ranked = reranker.rerank_hits(
                f" {primary} ", hits, k=2,
                alternate_queries=["", f" {alternate} ", primary, " \t", alternate],
            )

        self.assertCountEqual(remote.call_args_list, [
            call("fake", primary, documents), call("fake", alternate, documents),
        ])
        self.assertEqual([(hit["sources"], hit["rerank_score"]) for hit in ranked], [
            ("calendar.md", 0.92), ("alerts.md", 0.87),
        ])

    def test_online_rerank_falls_back_when_one_query_fails(self):
        primary = "annual leave policy"
        alternate = "database snapshot"
        hits = [
            {"sources": "leave.md", "page_contents": primary},
            {"sources": "snow.md", "page_contents": "snow"},
        ]
        documents = [hit["page_contents"] for hit in hits]

        def online_scores(api_key, query, documents):
            if query == alternate:
                raise httpx.ReadTimeout("rerank timed out")
            return [0.05, 0.99]

        with (
            patch.dict(os.environ, {"SILICONFLOW_API_KEY": "fake", "MIN_RELEVANCE_SCORE": ""}),
            patch.object(reranker, "_online_scores", side_effect=online_scores) as remote,
            patch.object(reranker, "_offline_scores", wraps=reranker._offline_scores) as local,
            self.assertLogs(reranker.__name__, level="WARNING") as logs,
        ):
            ranked = reranker.rerank_hits(primary, hits, k=2, alternate_queries=[alternate])

        self.assertCountEqual(remote.call_args_list, [
            call("fake", primary, documents), call("fake", alternate, documents),
        ])
        local.assert_called_once_with([primary, alternate], documents)
        self.assertIn("ReadTimeout", logs.output[0])
        self.assertEqual([hit["sources"] for hit in ranked], ["leave.md"])

    def test_online_rerank_uses_original_query_if_all_queries_are_blank(self):
        hit = {"sources": "manual.md", "page_contents": "Onboarding"}
        with (
            patch.dict(os.environ, {"SILICONFLOW_API_KEY": "fake"}),
            patch.object(reranker, "_online_scores", return_value=[0.9]) as remote,
        ):
            ranked = reranker.rerank_hits(" \t", [hit], k=1, alternate_queries=["", " \n"])

        remote.assert_called_once_with("fake", " \t", ["Onboarding"])
        self.assertEqual(ranked[0]["rerank_score"], 0.9)

    def test_default_relevance_keeps_sparse_online_hit_and_filters_noise(self):
        hits = [
            {"sources": "onboarding.md", "page_contents": "Pick up your badge at reception"},
            {"sources": "unrelated.md", "page_contents": "Holiday calendar", "relevance_score": 0.9},
        ]
        with (
            patch.dict(os.environ, {"SILICONFLOW_API_KEY": "fake", "MIN_RELEVANCE_SCORE": ""}),
            patch.object(reranker, "_online_scores", return_value=[0.12, 0.08]),
        ):
            ranked = reranker.rerank_hits("新员工在哪里领工牌", hits, k=2)
            with patch.dict(os.environ, {"MIN_RELEVANCE_SCORE": "0.13"}):
                self.assertEqual(reranker.rerank_hits("新员工在哪里领工牌", hits, k=2), [])

        self.assertEqual([(hit["sources"], hit["relevance_score"]) for hit in ranked], [
            ("onboarding.md", 0.12),
        ])

    def test_search_sentinels_stay_within_scope_and_preserve_literal_names(self):
        search = KnowledgeSearch(kb_dir=self.root, online_rerank=False)

        def add_library(name):
            vector_store.add_documents(name, [
                Document(page_content="annual leave policy", metadata={"source": f"{name}.txt"}),
            ], kb_dir=self.root)

        for name in ("allowed", "private"):
            add_library(name)
        for sentinel in (" NuLl ", "ALL", "none", "*", "", "  "):
            with self.subTest(sentinel=sentinel):
                _, citations = search.search("annual leave policy", kb_name=sentinel, kb_scope=["allowed"])
                self.assertEqual([item["kb_name"] for item in citations], ["allowed"])
        with self.assertRaisesRegex(ValueError, "超出本次会话"):
            search.search("annual leave policy", kb_name="private", kb_scope=["allowed"])

        add_library("__none__")
        for scope in (["__none__"], [":none", "allowed"]):
            with self.assertRaisesRegex(ValueError, "禁止检索私有知识库"):
                search.search("annual leave policy", kb_name="all", kb_scope=scope)

        for name in ("null", "all"):
            add_library(name)
            _, citations = search.search("annual leave policy", kb_name=name, kb_scope=["all"])
            self.assertEqual([item["kb_name"] for item in citations], [name])
            with self.assertRaisesRegex(ValueError, "超出本次会话"):
                search.search("annual leave policy", kb_name=name, kb_scope=["allowed"])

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

    def test_queries_only_searches_both_terms_within_scope(self):
        with patch.object(vector_store, "KB_DIR", self.root):
            vector_store.add_documents("allowed", [
                Document(page_content="annual leave policy", metadata={"source": "leave.txt"}),
                Document(page_content="差旅报销单", metadata={"source": "travel.txt"}),
            ])
            vector_store.add_documents("private", [
                Document(page_content="差旅报销单", metadata={"source": "private.txt"}),
            ])
            query_args = {"queries": ["", "  annual leave policy ", " \t", " 差旅报销单  "]}
            expected = {("allowed", "leave.txt"), ("allowed", "travel.txt")}
            search = KnowledgeSearch(kb_dir=self.root, online_rerank=False)
            for args in (query_args, {**query_args, "query": None}):
                with self.subTest(args=args):
                    _, citations = search.search(**args, kb_scope=["allowed"])
                    self.assertEqual({(item["kb_name"], item["source"]) for item in citations}, expected)

                    result = knowledge_search_tool.invoke({
                        "type": "tool_call", "name": "knowledge_search", "id": "queries-only",
                        "args": {**args, "kb_name": None},
                    }, {"configurable": {"kb_scope": ["allowed"]}})
                    self.assertEqual(result.status, "success", result.content)
                    self.assertEqual({
                        (item["kb_name"], item["source"]) for item in result.artifact["citations"]
                    }, expected)

            with self.assertRaisesRegex(ValueError, "超出本次会话"):
                search.search(**query_args, kb_name="private", kb_scope=["allowed"])

    def test_direct_search_rejects_empty_queries(self):
        search = KnowledgeSearch(kb_dir=self.root, online_rerank=False)
        for args in ({}, {"query": "", "queries": []}, {"query": " \t", "queries": ["", " \n"]}):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "查询内容不能为空"):
                search.search(**args)

    def test_multi_query_bm25_index_does_not_call_embedding_service(self):
        vector_store.add_documents("allowed", [
            Document(page_content="annual leave policy", metadata={"source": "leave.txt"}),
            Document(page_content="差旅报销单", metadata={"source": "travel.txt"}),
        ], kb_dir=self.root)
        model = vector_store.OpenAIEmbeddings(
            api_key="fake-bm25-only", base_url="https://embeddings.test/v1", model="test-embedder",
        )
        with (
            patch.object(vector_store, "get_embedding", return_value=model),
            patch.object(vector_store.OpenAIEmbeddings, "embed_documents") as batch,
            patch.object(vector_store.OpenAIEmbeddings, "embed_query") as individual,
        ):
            _, citations = KnowledgeSearch(kb_dir=self.root, online_rerank=False).search(
                "annual leave policy", kb_scope=["allowed"], queries=["差旅报销单"],
            )
        self.assertEqual({item["source"] for item in citations}, {"leave.txt", "travel.txt"})
        batch.assert_not_called()
        individual.assert_not_called()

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
