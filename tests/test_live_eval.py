"""Live measurement contracts that can be checked without generating model scores."""

import json
import unittest
from unittest.mock import AsyncMock, patch

from eval.live import Judgment, _cases, _measure_case, _score, _summarize, require_live_key
from eval.run_eval import DATASET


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
