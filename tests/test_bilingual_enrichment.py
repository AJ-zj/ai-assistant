"""Bilingual search-prefix enrichment and BM25 CJK collision prevention tests."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from langchain_core.documents import Document

from knowledgebase_server import vector_store
from knowledgebase_server.loader import bilingual
from tools.knowledge_search import KnowledgeSearch


class _ConstantEmbedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0, 0.0, 0.0]


class BilingualEnrichmentAndBM25Test(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="sterlet-bilingual-")))
        self.cache_dir = self.root / "cache"
        self.enterContext(patch.dict(os.environ, {
            "SILICONFLOW_API_KEY": "test-key",
            "BILINGUAL_INDEX_ENABLED": "1",
            "BILINGUAL_CACHE_DIR": str(self.cache_dir),
        }))

    def test_bm25_ignores_unigram_only_collision_from_multichar_words(self):
        vector_store.add_documents("paper", [
            Document(
                page_content="Accurate state-of-health estimation for batteries.",
                metadata={"source": "p.pdf", "page": 1, "section": "Abstract"},
            ),
            Document(
                page_content="共1天调休安排。",
                metadata={"source": "cn.txt", "page": 1},
            ),
        ], kb_dir=self.root, lexical_only=True)

        # "首要" shares single char '要' with "摘要", which must not create a phantom BM25 match.
        self.assertEqual(
            vector_store.search_kb_docs("paper", "首要", mode="bm25", rerank=False, kb_dir=self.root),
            [],
        )
        abs_hits = vector_store.search_kb_docs("paper", "摘要", mode="bm25", rerank=False, kb_dir=self.root)
        self.assertEqual([hit["sources"] for hit in abs_hits], ["p.pdf"])
        # Standalone single Han character query ("1天" -> '天' is len=1) still matches.
        day_hits = vector_store.search_kb_docs("paper", "1天", mode="bm25", rerank=False, kb_dir=self.root)
        self.assertEqual([hit["sources"] for hit in day_hits], ["cn.txt"])

    def test_search_prefix_drives_retrieval_and_preserves_verbatim_content(self):
        original = "More extensive validation under dynamic operating profiles remains open."
        vector_store.add_documents("paper", [
            Document(
                page_content=original,
                metadata={
                    "source": "p.pdf",
                    "page": 9,
                    "section": "Discussion",
                    "search_prefix": "本文讨论了该方法在动态复杂工况下的局限性与未来改进方向。",
                },
            ),
        ], embeddings=_ConstantEmbedder(), kb_dir=self.root)

        hits = vector_store.search_kb_docs(
            "paper", "局限性和未来改进", mode="hybrid", rerank=True,
            embeddings=_ConstantEmbedder(), kb_dir=self.root, online_rerank=False,
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["page_contents"], original)
        self.assertNotIn("局限性", hits[0]["page_contents"])
        self.assertNotIn("search_prefix", hits[0])

        text, citations = KnowledgeSearch(
            kb_dir=self.root, embeddings=_ConstantEmbedder(), online_rerank=False,
        ).search("局限性和未来改进", kb_name="paper")
        self.assertIn(original, text)
        self.assertEqual(citations[0]["snippet"], original)

    def test_enrich_skips_chinese_and_small_fixtures(self):
        small_en = [Document(page_content="vacation public-policy annual leave", metadata={"page": 1})]
        long_cn = [Document(page_content="这是中文制度说明。" * 80, metadata={"page": 1})]
        with patch("knowledgebase_server.loader.bilingual.httpx.post") as post:
            self.assertEqual(bilingual.enrich_chunks(small_en), small_en)
            self.assertEqual(bilingual.enrich_chunks(long_cn), long_cn)
        post.assert_not_called()

    def test_enrich_batches_caches_and_preserves_content(self):
        para = "Physics-informed neural network models lithium-ion battery degradation accurately. " * 25
        docs = [
            Document(page_content=f"Abstract\n{para}", metadata={"source": "p.pdf", "page": 1, "section": "Abstract"}),
            Document(page_content=f"Results\n{para}", metadata={"source": "p.pdf", "page": 7, "section": "Results"}),
        ]
        request = httpx.Request("POST", "https://api.siliconflow.cn/v1/chat/completions")
        payload = {
            "choices": [{
                "message": {
                    "content": "```json\n" + json.dumps({
                        "items": [
                            {"id": 0, "zh_summary": "摘要：提出用于锂电池退化建模的物理信息神经网络 PINN。"},
                            {"id": 1, "zh_summary": "结果：展示所提方法在电池健康状态估计上的性能结果。"},
                        ]
                    }, ensure_ascii=False) + "\n```"
                }
            }]
        }
        with patch(
            "knowledgebase_server.loader.bilingual.httpx.post",
            return_value=httpx.Response(200, request=request, json=payload),
        ) as post:
            enriched = bilingual.enrich_chunks(docs)
            cached = bilingual.enrich_chunks(docs)

        self.assertEqual(post.call_count, 1)
        self.assertEqual([d.page_content for d in enriched], [d.page_content for d in docs])
        self.assertIn("物理信息神经网络", enriched[0].metadata["search_prefix"])
        self.assertEqual(
            [d.metadata["search_prefix"] for d in cached],
            [d.metadata["search_prefix"] for d in enriched],
        )

    def test_enrich_gracefully_falls_back_on_api_error(self):
        para = "Physics-informed neural network models lithium-ion battery degradation accurately. " * 40
        docs = [Document(page_content=para, metadata={"source": "p.pdf", "page": 1})]
        with patch(
            "knowledgebase_server.loader.bilingual.httpx.post",
            side_effect=httpx.ReadTimeout("timeout"),
        ):
            result = bilingual.enrich_chunks(docs)
        self.assertEqual([d.page_content for d in result], [d.page_content for d in docs])
        self.assertNotIn("search_prefix", result[0].metadata)


if __name__ == "__main__":
    unittest.main(verbosity=2)
