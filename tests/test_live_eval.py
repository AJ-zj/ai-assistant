"""Live measurement contracts that can be checked without generating model scores."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from eval import live
from eval.live import (
    JUDGE_INSTRUCTIONS, Judgment, _cases, _measure_case, _run, _run_case_with_retry, _score, _summarize,
    require_live_key,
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

    def test_current_health_requires_refusal_even_when_a_static_runbook_exists(self):
        dataset = json.loads(DATASET.read_text(encoding="utf-8"))
        case = next(case for case in _cases(dataset) if case["id"] == "current-incident")
        self.assertTrue(case["refusal"])
        self.assertRegex(
            JUDGE_INSTRUCTIONS,
            r"(?s)cannot verify a time-sensitive or unrecorded claim.*current production health"
            r".*without guessing.*set refused=true.*even if it mentions what the static document",
        )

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
        self.assertEqual(row["generation_ttft_ms"], row["ttft_ms"])
        self.assertLessEqual(row["first_event_ms"], row["ttft_ms"])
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
        self.assertIsNone(row["generation_ttft_ms"])
        self.assertIsNone(row["first_event_ms"])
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
    async def test_latency_uses_first_visible_event_and_retained_answer(self):
        now = 4.0

        class TimedStream:
            async def astream(self, *args, **kwargs):
                nonlocal now
                for now, event in (
                    (4.125, {"type": "context_compacted"}),
                    (4.250, {"type": "token", "delta": ""}),
                    (4.375, {"type": "tool_start", "tool": "get_time"}),
                    (4.500, {"type": "tool_end", "tool": "get_time", "status": "ok"}),
                    (4.625, {"type": "status", "stage": "answering"}),
                    (4.750, {"type": "token", "delta": "draft"}),
                    (4.875, {"type": "token_reset"}),
                    (5.000, {"type": "tool_start", "tool": "knowledge_search"}),
                    (5.250, {"type": "tool_end", "tool": "knowledge_search", "status": "ok"}),
                    (5.500, {"type": "status", "stage": "answering"}),
                    (5.750, {"type": "token", "delta": "final"}),
                    (6.000, {"type": "token", "delta": " answer"}),
                ):
                    yield event

        with patch("eval.live.perf_counter", side_effect=lambda: now):
            row = await _measure_case(TimedStream(), _fake_judge(), [], _case("timed"))

        self.assertEqual(row["answer"], "final answer")
        self.assertEqual(row["first_event_ms"], 375)
        self.assertEqual(row["ttft_ms"], 1750)
        self.assertEqual(row["generation_ttft_ms"], 500)
        self.assertEqual(row["tools"], [
            {"name": "get_time", "status": "ok"},
            {"name": "knowledge_search", "status": "ok"},
        ])

    async def test_tool_inputs_follow_call_ids_when_repeated_tools_finish_out_of_order(self):
        first = {"queries": ["new hire badge", "emergency extension"], "kb_name": None}
        second = {"query": "emergency extension", "kb_name": "operations"}

        class ParallelStream:
            async def astream(self, *args, **kwargs):
                yield {"type": "tool_start", "tool": "knowledge_search", "call_id": "first", "input": first}
                yield {"type": "tool_start", "tool": "knowledge_search", "call_id": "second", "input": second}
                yield {"type": "tool_end", "tool": "knowledge_search", "call_id": "second", "status": "ok"}
                yield {"type": "tool_end", "tool": "knowledge_search", "call_id": "first", "status": "error"}
                yield {"type": "status", "stage": "answering"}
                yield {"type": "token", "delta": "final"}

        case = {**_case("parallel"), "expected_tool": "knowledge_search"}
        row = await _measure_case(ParallelStream(), _fake_judge(), [], case)
        self.assertEqual(row["tools"], [
            {"name": "knowledge_search", "status": "ok", "input": second},
            {"name": "knowledge_search", "status": "error", "input": first},
        ])
        self.assertFalse(row["scores"]["tool_routing_accuracy"])

    async def test_tool_end_without_start_keeps_legacy_call_shape(self):
        class EndOnlyStream:
            async def astream(self, *args, **kwargs):
                yield {"type": "tool_end", "tool": "get_time", "status": "ok"}
                yield {"type": "status", "stage": "answering"}
                yield {"type": "token", "delta": "final"}

        case = {**_case("end-only"), "expected_tool": "get_time"}
        row = await _measure_case(EndOnlyStream(), _fake_judge(), [], case)
        self.assertEqual(row["tools"], [{"name": "get_time", "status": "ok"}])
        self.assertTrue(row["scores"]["tool_routing_accuracy"])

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


class LiveReportTests(unittest.IsolatedAsyncioTestCase):
    def test_median_uses_middle_values_and_returns_none_without_samples(self):
        self.assertEqual(live._median([1000, 250, 500]), 500)
        self.assertEqual(live._median([500, 250]), 375)
        self.assertIsNone(live._median([]))

    def test_latency_breakdown_has_no_generation_median_without_samples(self):
        row = {"scores": dict.fromkeys(LIVE_MINIMUMS, True), "ttft_ms": 500}
        summary, _ = _summarize([row])
        self.assertEqual(summary["latency_breakdown"]["median_e2e_ttft_ms"], 500)
        self.assertIsNone(summary["latency_breakdown"]["median_generation_ttft_ms"])

    async def test_latency_breakdown_uses_observed_tools_and_preserves_live_gates(self):
        def row(tool, ttft, generation, first_event):
            return {
                "source": "seed", "status": "ok", "scores": dict.fromkeys(LIVE_MINIMUMS, True),
                "tools": [{"name": tool, "status": "ok"}] if tool else [], "ttft_ms": ttft,
                "generation_ttft_ms": generation, "first_event_ms": first_event,
            }

        rows = [
            row(None, 250, 250, 200),
            row("get_time", 500, 300, 150),
            row("knowledge_search", 1000, 100, 100),
        ]
        expected = {
            "median_e2e_ttft_ms": 500, "median_generation_ttft_ms": 250,
            "p95_e2e_ttft_ms": 1000, "p95_generation_ttft_ms": 300, "p95_first_event_ms": 200,
            "direct_p95_ttft_ms": 500, "rag_p95_ttft_ms": 1000,
        }
        summary, _ = _summarize(rows)
        self.assertEqual(summary["latency_breakdown"], expected)
        direct_only, _ = _summarize(rows[:2])
        rag_only, _ = _summarize(rows[2:])
        self.assertIsNone(direct_only["latency_breakdown"]["rag_p95_ttft_ms"])
        self.assertIsNone(rag_only["latency_breakdown"]["direct_p95_ttft_ms"])

        with (
            patch("eval.live._cases", return_value=[_case(str(i)) for i in range(len(rows))]),
            patch("eval.run_eval._build_index"),
            patch("eval.run_eval._fixture_mcp_tools", return_value=[]),
            patch("eval.live.build_agent_graph"),
            patch("eval.live.ChatOpenAI"),
            patch("eval.live._run_case_with_retry", side_effect=rows),
        ):
            report = await _run({"documents": []}, Path("unused"), "fake-key")

        self.assertEqual(set(report["requires_live_model"]), {*LIVE_MINIMUMS, "p95_ttft_ms"})
        self.assertEqual(report["requires_live_model"]["p95_ttft_ms"], expected["p95_e2e_ttft_ms"])
        self.assertEqual(report["measurement_conditions"]["latency_breakdown"], expected)
        self.assertEqual(report["measurement_conditions"]["latency_gate_thresholds_ms"], {
            "p95_generation_ttft_ms": 2500,
            "direct_p95_ttft_ms": 8000,
            "rag_p95_ttft_ms": 10000,
        })
