"""Exercise the offline benchmark as a Python function and through FastAPI."""

import os
import unittest
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


from app_server import app
from tests.auth_fixture import isolated_client
from eval.run_eval import run_offline_eval


class OfflineEvalTest(unittest.TestCase):
    def assert_valid_report(self, report):
        self.assertEqual(report["dataset_version"], "phase-3a-v1")
        retrieval = report["retrieval"]
        self.assertEqual(set(retrieval), {"bm25", "bm25_rerank", "hybrid", "hybrid_rerank"})
        for mode, metrics in retrieval.items():
            with self.subTest(mode=mode):
                cases = metrics["cases"]
                self.assertGreaterEqual(len(cases), 8)
                for case in cases:
                    files = case["retrieved_files"]
                    self.assertLessEqual(len(files), 3)
                    first = next((i for i, file in enumerate(files, 1) if file in case["expected_files"]), None)
                    self.assertEqual(case["first_hit_rank"], first)
                ranks = [case["first_hit_rank"] for case in cases if case["first_hit_rank"] is not None]
                self.assertAlmostEqual(metrics["hit_at_3"], len(ranks) / len(cases))
                self.assertAlmostEqual(metrics["mrr_at_3"], sum(1 / rank for rank in ranks) / len(cases))

        self.assertGreater(retrieval["hybrid"]["hit_at_3"], retrieval["bm25"]["hit_at_3"])
        self.assertGreater(retrieval["hybrid_rerank"]["mrr_at_3"], retrieval["hybrid"]["mrr_at_3"])
        harness = report["harness"]
        for key in (
            "tool_routing_accuracy", "refusal_accuracy", "grounded_response_accuracy",
            "compaction_pass", "approval_guard_pass", "loop_guard_pass", "memory_decay_pass",
        ):
            with self.subTest(metric=key):
                self.assertEqual(harness[key], 1.0, harness["cases"])
        self.assertEqual({case["id"] for case in harness["cases"]["approval"]}, {"approve", "edit", "reject"})
        mcp = next(case for case in harness["cases"]["routing"] if case["id"] == "stdio-mcp")
        self.assertEqual(mcp["tools"], ["mcp__eval__office_hours"])
        self.assertTrue(mcp["grounded_response"])

    def test_function_reports_actual_scores_and_cleans_workspace(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        embedding_provider = self.enterContext(patch("knowledgebase_server.vector_store.get_embedding"))
        rerank_config = self.enterContext(patch("knowledgebase_server.reranker.get_env"))
        self.enterContext(patch.dict(os.environ, {"CODE_SANDBOX_MODE": "e2b", "E2B_API_KEY": "test-only"}))
        cloud_sandbox = self.enterContext(patch("tools.code_interpreter._e2b_sandbox_class"))
        self.assert_valid_report(run_offline_eval(work_dir=folder))
        embedding_provider.assert_not_called()
        rerank_config.assert_not_called()
        cloud_sandbox.assert_not_called()
        self.assertEqual(list(folder.iterdir()), [])

    def test_api_runs_and_caches_the_latest_report(self):
        self.enterContext(patch.dict(os.environ, {"CODE_SANDBOX_MODE": "local"}))
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(app.state, "offline_eval_summary", None, create=True))
        self.enterContext(patch("eval.routes.run_offline_eval", partial(run_offline_eval, work_dir=folder)))
        api_root = Path(self.enterContext(TemporaryDirectory()))
        client = self.enterContext(isolated_client(app, api_root))

        self.assertEqual(client.get("/api/eval/summary").status_code, 404)
        empty = client.get("/api/eval/summary", params={"allow_empty": "true"})
        self.assertEqual((empty.status_code, empty.content), (204, b""))
        response = client.post("/api/eval/run")
        self.assertEqual(response.status_code, 200, response.text)
        self.assert_valid_report(response.json())
        summary = client.get("/api/eval/summary")
        self.assertEqual(summary.status_code, 200, summary.text)
        self.assertEqual(summary.json(), response.json())
        self.assertEqual(client.get("/api/eval/summary", params={"allow_empty": "true"}).json(), summary.json())
        self.assertEqual(list(folder.iterdir()), [])
