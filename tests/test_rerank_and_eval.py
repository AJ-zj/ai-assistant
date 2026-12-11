"""Exercise the offline benchmark as a Python function and through FastAPI."""

import json
import os
import unittest
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


from app_server import app
from tests.auth_fixture import isolated_client
from eval.run_eval import (
    CASE_GROUPS, DATASET, LIVE_MINIMUMS, OFFLINE_GATES, OFFLINE_NA, _source_counts,
    failed_gates, main, run_offline_eval,
)


class OfflineEvalTest(unittest.TestCase):
    def assert_valid_report(self, report):
        dataset = json.loads(DATASET.read_text(encoding="utf-8"))
        self.assertEqual(report["dataset_version"], dataset["version"])
        counts = report["counts_by_source"]
        self.assertEqual(set(counts), {"seed", "todo", "business"})
        for source, count in counts.items():
            self.assertEqual(count, sum(c["source"] == source for key in CASE_GROUPS for c in dataset[key]))
        self.assertTrue(30 <= counts["seed"] <= 40)
        self.assertGreaterEqual(counts["todo"], 10)
        self.assertEqual(report["business_coverage_rate"], counts["business"] / sum(counts.values()))
        self.assertIs(report["synthetic_only"], True)
        self.assertEqual(report["offline_ci"], dict.fromkeys(OFFLINE_GATES, 1.0))
        self.assertEqual(report["requires_live_model"], dict.fromkeys((*LIVE_MINIMUMS, "p95_ttft_ms"), OFFLINE_NA))
        self.assertNotIn("measurement_conditions", report)
        self.assertEqual(failed_gates(report, live=False), [])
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
        self.enterContext(patch.dict(os.environ, {
            "CODE_SANDBOX_MODE": "e2b", "E2B_API_KEY": "test-only", "MIN_RELEVANCE_SCORE": "invalid",
            "SILICONFLOW_BASE_URL": "http://provider.invalid", "SILICONFLOW_API_KEY": "test-only",
        }))
        self.assert_valid_report(run_offline_eval(work_dir=folder))
        self.assertEqual(list(folder.iterdir()), [])

    def test_business_rows_are_counted_and_live_gate_needs_measured_values(self):
        dataset = json.loads(DATASET.read_text(encoding="utf-8"))
        counts = _source_counts(dataset)
        placeholder = next(c for c in dataset["scenarios"] if c["source"] == "todo")
        placeholder["source"] = "business"
        self.assertEqual(_source_counts(dataset), {
            **counts, "business": counts["business"] + 1, "todo": counts["todo"] - 1,
        })
        report = {"offline_ci": dict.fromkeys(OFFLINE_GATES, 1.0),
                  "requires_live_model": {**LIVE_MINIMUMS, "p95_ttft_ms": 2000}}
        self.assertEqual(failed_gates(report, live=True), [])
        report["requires_live_model"]["p95_ttft_ms"] = 2000.1
        self.assertEqual(failed_gates(report, live=True), ["p95_ttft_ms"])
        report["requires_live_model"]["hit_at_3"] = OFFLINE_NA
        self.assertEqual(set(failed_gates(report, live=True)), {"hit_at_3", "p95_ttft_ms"})
        self.assertEqual(failed_gates(report, live=False), [])
        del report["offline_ci"]["approval_guard_pass"]
        self.assertEqual(failed_gates(report, live=False), ["approval_guard_pass"])

    def test_live_gate_applies_separate_ttft_limits(self):
        thresholds = {
            "p95_generation_ttft_ms": 2500,
            "direct_p95_ttft_ms": 8000,
            "rag_p95_ttft_ms": 10000,
        }
        breakdown = {"p95_e2e_ttft_ms": 10000, **thresholds}
        report = {
            "offline_ci": dict.fromkeys(OFFLINE_GATES, 1.0),
            "requires_live_model": {**LIVE_MINIMUMS, "p95_ttft_ms": breakdown["p95_e2e_ttft_ms"]},
            "measurement_conditions": {"latency_breakdown": breakdown.copy()},
        }
        self.assertEqual(failed_gates(report, live=True), [])
        for name, limit in thresholds.items():
            with self.subTest(metric=name):
                report["measurement_conditions"]["latency_breakdown"] = {**breakdown, name: limit + 0.1}
                self.assertEqual(failed_gates(report, live=True), [name])

    def test_live_gate_requires_generation_ttft_and_allows_absent_route_groups(self):
        breakdown = {
            "p95_generation_ttft_ms": 500,
            "direct_p95_ttft_ms": None,
            "rag_p95_ttft_ms": None,
        }
        report = {
            "offline_ci": dict.fromkeys(OFFLINE_GATES, 1.0),
            "requires_live_model": {**LIVE_MINIMUMS, "p95_ttft_ms": 500},
            "measurement_conditions": {"latency_breakdown": breakdown},
        }
        self.assertEqual(failed_gates(report, live=True), [])
        for value in (None, 0, -1, float("nan"), float("inf"), True, "500"):
            with self.subTest(value=value):
                breakdown["p95_generation_ttft_ms"] = value
                self.assertEqual(failed_gates(report, live=True), ["p95_generation_ttft_ms"])
        del breakdown["p95_generation_ttft_ms"]
        self.assertEqual(failed_gates(report, live=True), ["p95_generation_ttft_ms"])

    def test_live_cli_without_key_exits_before_running_checks(self):
        with patch.dict(os.environ, {"SILICONFLOW_API_KEY": ""}), patch("eval.run_eval.run_offline_eval") as offline:
            with self.assertRaises(SystemExit) as error:
                main(["--live", "--strict"])
            self.assertNotEqual(error.exception.code, 0)
            offline.assert_not_called()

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
