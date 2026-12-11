"""Live measurement contracts that can be checked without generating model scores."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from eval.live import (
    Judgment, _cases, _measure_case, _run_case_with_retry, _score, _summarize, require_live_key,
)
from eval.run_eval import DATASET, LIVE_MINIMUMS, OFFLINE_GATES, failed_gates


class LiveRubricTests(unittest.TestCase):
    def test_missing_key_fails_before_model_or_index_creation(self):
        with patch.dict("os.environ", {"SILICONFLOW_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "SILICONFLOW_API_KEY"):
                require_live_key()

    def test_promoting_a_template_requires_reference_and_known_sources(self):
        dataset = json.loads(DATASET.read_text(encoding="utf-8"))
        cases = _cases(dataset)
        self.assertGreaterEqual(len(cases), 30)
        self.assertTrue(all(case["source"] != "todo" for case in cases))
        row = next(row for row in dataset["scenarios"] if row["source"] == "todo")
        row["source"] = "business"
        with self.assertRaisesRegex(ValueError, row["id"]):
            _cases(dataset)
        row.update(reference="实际业务标准答案", expected_files=["missing.md"],
                   expected_tool="knowledge_search", refusal=False)
        with self.assertRaisesRegex(ValueError, row["id"]):
            _cases(dataset)
        row["expected_files"] = [dataset["documents"][0]["file"]]
        self.assertIn(row, _cases(dataset))

    def test_citation_scores_require_real_indices_and_every_required_file(self):
        case = {"expected_files": ["a.md", "b.md"], "expected_tool": "knowledge_search", "refusal": False}
        candidates = [{"index": 1, "source": "a.md"}, {"index": 2, "source": "b.md"}]
        positive = Judgment(faithful=True, citations_supported=True, refused=False, rationale="scoring fixture")
        for answer in ("An uncited claim", "Only one source [1]", "Unknown citation [3] [1] [2]"):
            with self.subTest(answer=answer):
                self.assertFalse(_score(case, answer, candidates, ["knowledge_search"], positive)["citation_accuracy"])
        supported = _score(case, "A [1] and B [2]", candidates, ["knowledge_search"], positive)
        self.assertTrue(supported["citation_accuracy"])
        self.assertTrue(supported["hit_at_3"])
        unsupported = positive.model_copy(update={"citations_supported": False, "faithful": False})
        result = _score(case, "A [1] and B [2]", candidates, ["get_time"], unsupported)
        self.assertFalse(result["citation_accuracy"])
        self.assertFalse(result["faithfulness"])
        self.assertFalse(result["tool_routing_accuracy"])

    def test_top_three_cutoff_and_nearest_rank_percentile(self):
        case = {"expected_files": ["fourth.md"], "expected_tool": "knowledge_search", "refusal": False}
        candidates = [{"index": i+1, "source": name}
                      for i, name in enumerate(("first", "second", "third", "fourth.md"))]
        verdict = Judgment(faithful=False, citations_supported=False, refused=True, rationale="scoring fixture")
        scores = _score(case, "I cannot answer.", candidates, [], verdict)
        self.assertFalse(scores["hit_at_3"])
        self.assertFalse(scores["refusal_accuracy"])
        rows = [{"scores": scores.copy(), "ttft_ms": i} for i in range(1, 21)]
        del rows[0]["scores"]["faithfulness"]
        result, counts = _summarize(rows)
        self.assertEqual(result["p95_ttft_ms"], 19)
        self.assertEqual(counts["faithfulness"], 19)
        self.assertEqual(counts["p95_ttft_ms"], 20)

    def test_live_strict_blocks_when_error_count_is_positive(self):
        report = {
            "offline_ci": {name: 1.0 for name in OFFLINE_GATES},
            "requires_live_model": {**{name: 1.0 for name in LIVE_MINIMUMS}, "p95_ttft_ms": 500},
            "measurement_conditions": {"error_count": 1},
        }
        self.assertIn("live_error_count", failed_gates(report, live=True))
        self.assertEqual(failed_gates(report, live=False), [])


def _fake_judge() -> AsyncMock:
    judge = AsyncMock()
    judge.ainvoke.return_value = SimpleNamespace(content=json.dumps({
        "refused": False, "faithful": True, "citations_supported": True,
        "rationale": "fixture",
    }))
    return judge


class _AnsweringGraph:
    async def astream(self, *args, **kwargs):
        yield {"type": "status", "stage": "answering", "message": "正在输出回答"}
        yield {"type": "token", "delta": "答案"}


def _case(case_id: str, files=()) -> dict:
    return {
        "id": case_id, "source": "scenarios", "category": "single_kb",
        "request": "question", "reference": "reference", "refusal": False,
        "expected_tool": "", "expected_files": list(files),
    }


class LiveRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_transient_empty_stream_succeeds_on_second_attempt(self):
        case = _case("transient", files=["a.md"])
        original = _measure_case
        calls = 0

        async def flaky_measure(graph, judge, catalog, current_case):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError(f"No streamed answer token for {current_case['id']}")
            return await original(graph, judge, catalog, current_case)

        with patch("eval.live._measure_case", flaky_measure):
            row = await _run_case_with_retry(
                _AnsweringGraph(), _fake_judge(), [], case, 1, 1
            )

        self.assertEqual(calls, 2)
        self.assertEqual(row["status"], "ok")
        self.assertNotIn("error", row)
        self.assertIsInstance(row["ttft_ms"], float)
        self.assertTrue(row["scores"]["refusal_accuracy"])
        self.assertTrue(row["scores"]["tool_routing_accuracy"])
        scores, _ = _summarize([row])
        self.assertEqual(scores["error_count"], 0)
        self.assertEqual(scores["refusal_accuracy"], 1.0)

    async def test_two_empty_streams_are_recorded_as_honest_errors(self):
        case = _case("dead", files=["a.md"])
        with patch("eval.live._measure_case", new_callable=AsyncMock) as measure:
            measure.side_effect = RuntimeError("No streamed answer token for dead")
            row = await _run_case_with_retry(
                _AnsweringGraph(), AsyncMock(), [], case, 1, 1
            )

        self.assertEqual(measure.await_count, 2)
        self.assertEqual(row["status"], "error")
        self.assertIn("RuntimeError", row["error"])
        self.assertIn("No streamed answer token", row["error"])
        self.assertIsNone(row["ttft_ms"])
        for name in ("refusal_accuracy", "tool_routing_accuracy", "hit_at_3",
                     "citation_accuracy", "faithfulness"):
            self.assertIn(name, row["scores"], name)
            self.assertFalse(row["scores"][name], name)

        ok = {
            "scores": {name: True for name in (
                "refusal_accuracy", "tool_routing_accuracy", "hit_at_3",
                "citation_accuracy", "faithfulness",
            )},
            "ttft_ms": 10.0, "status": "ok",
        }
        scores, counts = _summarize([row, ok])
        self.assertEqual(scores["error_count"], 1)
        self.assertEqual(counts["refusal_accuracy"], 2)
        self.assertEqual(counts["hit_at_3"], 2)
        self.assertEqual(scores["refusal_accuracy"], 0.5)
        self.assertEqual(counts["p95_ttft_ms"], 1)
        self.assertEqual(scores["p95_ttft_ms"], 10.0)


class LiveStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_canceled_preliminary_text_cannot_produce_a_live_latency(self):
        class IncompleteStream:
            async def astream(self, *args, **kwargs):
                yield {"type": "status", "stage": "answering"}
                yield {"type": "token", "delta": "initial"}
                yield {"type": "token_reset"}
                yield {"type": "token", "delta": "local guard fallback"}

        judge = AsyncMock()
        with self.assertRaisesRegex(RuntimeError, "No streamed answer token"):
            await _measure_case(IncompleteStream(), judge, [], {"id": "incomplete", "request": "q"})
        judge.ainvoke.assert_not_awaited()
