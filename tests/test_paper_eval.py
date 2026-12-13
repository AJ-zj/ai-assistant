"""Golden paper set and metric computation without network calls."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from eval import paper_recall_eval as pr
from knowledgebase_server.reranker import rerank_hits


GOLDEN = Path(__file__).resolve().parents[1] / "eval" / "paper_golden.json"


def _hit(page, section, text):
    return {"page": page, "section": section, "page_contents": text}


class GoldenSetTest(unittest.TestCase):
    def setUp(self):
        self.golden = json.loads(GOLDEN.read_text(encoding="utf-8"))

    def test_dataset_is_independent_of_chunk_index(self):
        queries = self.golden["queries"]
        self.assertGreaterEqual(len(queries), 10)
        self.assertEqual(len({case["id"] for case in queries}), len(queries))
        for case in queries:
            with self.subTest(case=case["id"]):
                self.assertEqual(set(case) & {"chunk_index", "expected_chunks"}, set())
                self.assertTrue(case["query"])
                self.assertTrue(case["expected_pages"] or case["expected_section"])
                self.assertTrue(case["evidence_keywords"])
                self.assertTrue(case["reference_answer"])

    def test_abstract_detection_accepts_old_and_new_chunks(self):
        self.assertTrue(pr.is_abstract(_hit(1, "Abstract", "Accurate state-of-health estimation")))
        self.assertTrue(pr.is_abstract(_hit(
            1, None,
            "Accurate state-of-health (SOH) estimation is critical for reliable batteries.",
        )))
        self.assertFalse(pr.is_abstract(_hit(2, "Results", "The proposed model reports MAPE.")))

    def test_match_uses_page_or_section_plus_evidence(self):
        case = {
            "expected_pages": [4], "expected_section": "Data generation",
            "evidence_keywords": ["XJTU", "387"],
        }
        self.assertTrue(pr._matches(_hit(4, "Data generation", "XJTU has 387 cells"), case))
        self.assertTrue(pr._matches(_hit(4, None, "XJTU has 387 cells"), case))
        self.assertFalse(pr._matches(_hit(5, "Results", "XJTU has 387 cells"), case))
        self.assertFalse(pr._matches(_hit(4, "Data generation", "no numbers here"), case))

    def test_evaluate_reports_all_required_metrics(self):
        def fake_search(kb, query, *, k, rerank):
            if "摘要" in query or "方法" in query:
                return [_hit(1, "Abstract", "Accurate state-of-health estimation is critical. MAPE 0.87%.")]
            return [_hit(4, "Data generation", "XJTU 387 batteries")]

        with (
            patch.object(pr, "_search", side_effect=fake_search),
            patch.object(pr, "_index_stats", return_value={"chunks": 42, "embedded": 42, "dimension": 1024}),
        ):
            report = pr.evaluate(self.golden)
        metrics = report["metrics"]
        self.assertEqual(set(metrics), {
            "recall_at_5", "mrr_at_5", "rerank_hit_at_4", "rerank_mrr_at_4", "abstract_top1",
        })
        self.assertEqual(metrics["abstract_top1"], 1.0)
        self.assertGreaterEqual(metrics["recall_at_5"], 0.0)
        self.assertGreaterEqual(metrics["rerank_hit_at_4"], 0.0)

    def test_online_cutoff_keeps_cross_lingual_hits_and_rejects_noise(self):
        hits = [{"kb_name": "论文", "sources": "p.pdf", "page": 1, "chunk_index": 1, "page_contents": "Abstract text"}]
        with (
            patch("knowledgebase_server.reranker.get_env", side_effect=lambda k, d="": "k" if k == "SILICONFLOW_API_KEY" else ""),
            patch("knowledgebase_server.reranker._online_multi_query_scores", return_value=[0.028]),
        ):
            self.assertEqual(len(rerank_hits("新员工领取工牌的地点", hits, k=4, online=True)), 1)
        with (
            patch("knowledgebase_server.reranker.get_env", side_effect=lambda k, d="": "k" if k == "SILICONFLOW_API_KEY" else ""),
            patch("knowledgebase_server.reranker._online_multi_query_scores", return_value=[0.015]),
        ):
            self.assertEqual(rerank_hits("无关问题", hits, k=4, online=True), [])

    def test_multi_query_applies_adaptive_cutoff_per_subquery(self):
        hits = [
            {"kb_name": "people", "sources": "onboarding.md", "page": 1, "chunk_index": 0, "page_contents": "badge at reception"},
            {"kb_name": "ops", "sources": "hotline.md", "page": 1, "chunk_index": 0, "page_contents": "dial 4821"},
            {"kb_name": "people", "sources": "leave.md", "page": 1, "chunk_index": 0, "page_contents": "annual leave"},
        ]

        def fake_scores(_key, q, _docs):
            if "工牌" in q:
                return [0.028, 0.0, 0.002]
            return [0.0, 0.95, 0.001]

        with (
            patch("knowledgebase_server.reranker.get_env", side_effect=lambda k, d="": "k" if k == "SILICONFLOW_API_KEY" else ""),
            patch("knowledgebase_server.reranker._online_scores", side_effect=fake_scores),
        ):
            ranked = rerank_hits("领工牌地点", hits, k=4, online=True, alternate_queries=["紧急电话"])
        self.assertEqual([(h["sources"], h["rerank_score"]) for h in ranked], [
            ("hotline.md", 0.95),
            ("onboarding.md", 0.028),
        ])


if __name__ == "__main__":
    unittest.main(verbosity=2)
