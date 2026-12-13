"""Offline coverage of tool loading, restricted execution, and provider fallback."""

import asyncio
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch


class TestTools(unittest.TestCase):
    def test_import_and_call_time_tool_inside_running_loop(self):
        async def scenario():
            from tools.tools_select import tools

            time_tool = next(tool for tool in tools if tool.name == "get_time")
            return {tool.name for tool in tools}, await time_tool.ainvoke({})

        names, output = asyncio.run(scenario())
        self.assertEqual(
            names,
            {"get_time", "web_search", "web_fetch", "knowledge_search", "code_interpreter"},
        )
        self.assertRegex(output, r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} 星期. UTC[+-]\d{2}:\d{2}")

    @patch.dict(os.environ, {"CODE_SANDBOX_MODE": "local"})
    def test_code_interpreter_returns_text_and_blocks_unsupported_calls(self):
        from tools.code_interpreter import CodeInterpreter

        interpreter = CodeInterpreter()
        self.assertIn("55", interpreter.run("print(sum(range(1, 11)))"))
        self.assertIn("已拦截", interpreter.run("import subprocess"))
        self.assertIn("已拦截", interpreter.run("print(open('private.txt').read())"))
        self.assertIn("已拦截", interpreter.run("print((1).__class__)"))
        output = interpreter.run("print('x' * 50000)")
        self.assertIn("已截断", output)
        self.assertLess(len(output), 17000)

    @patch.dict(os.environ, {"CODE_SANDBOX_MODE": "local"})
    def test_code_tool_publishes_image_artifact_when_available(self):
        from tools.tools_select import code_interpreter_tool

        if importlib.util.find_spec("PIL"):
            source = (
                "from PIL import Image, ImageDraw\n"
                "img = Image.new('RGB', (90, 60), 'white')\n"
                "draw = ImageDraw.Draw(img)\n"
                "draw.line([(0, 0), (60, 40)], fill='red')\n"
                "img.save('chart.png')"
            )
        elif importlib.util.find_spec("matplotlib"):
            source = "import matplotlib.pyplot as plt\nplt.plot([1, 2, 3])\nplt.savefig('chart.png')"
        else:
            source = "print('no graphics package')"

        with TemporaryDirectory() as media, patch("tools.code_interpreter.MEDIA_DIR", media):
            result = code_interpreter_tool.invoke(
                {"type": "tool_call", "name": "code_interpreter", "id": "chart", "args": {"code": source}}
            )
            self.assertEqual(result.status, "success", result.content)
            if "chart.png" not in source:
                self.assertIn("no graphics package", result.content)
                return
            image = result.artifact["media"][0]
            self.assertIn(f"[MEDIA_IMAGE:{image['url']}]", result.content)
            self.assertEqual(image["type"], "image")
            self.assertEqual((Path(media) / image["url"].split("/")[-1]).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_knowledge_tool_enforces_scope_and_preserves_comma_in_query(self):
        from tools.knowledge_search import KnowledgeSearch
        from tools.tools_select import knowledge_search_tool

        hit = {
            "kb_name": "allowed", "sources": "report.pdf", "page": 2,
            "score": 0.8, "page_contents": "已审核结论",
        }
        with (
            patch("tools.knowledge_search.search_all_kbs_docs", return_value=[hit]) as search_all,
            patch("tools.knowledge_search.search_kb_docs", return_value=[hit]) as search_one,
        ):
            config = {"configurable": {"kb_scope": ["allowed"]}}
            call = {"type": "tool_call", "name": "knowledge_search", "id": "kb"}
            denied = knowledge_search_tool.invoke(
                {**call, "args": {"query": "结论", "kb_name": "private"}}, config
            )
            self.assertEqual(denied.status, "error")
            search_one.assert_not_called()
            result = knowledge_search_tool.invoke({**call, "args": {"query": "审核,结论"}}, config)
            search_all.assert_called_once_with("审核,结论", k=4, kb_names=["allowed"])
            self.assertIn("[1] 知识库：allowed｜来源：report.pdf｜第2页｜相关度：0.80", result.content)
            self.assertEqual(result.artifact["citations"][0]["source"], "report.pdf")
            self.assertIn("已审核结论", KnowledgeSearch().run("allowed,结论"))
            search_one.assert_called_once_with("allowed", "结论", k=4)

    def test_knowledge_input_promotes_the_first_nonempty_query(self):
        from tools.tools_select import KnowledgeSearchInput

        primary = KnowledgeSearchInput(query="  ", queries=["", "  first  ", " \t", " second "])
        self.assertEqual(primary.query, "first")
        self.assertEqual(primary.queries, ["second"])
        singleton = KnowledgeSearchInput(queries=["", "  only  ", " \t"])
        self.assertEqual(singleton.query, "only")
        self.assertIsNone(singleton.queries)
        explicit = KnowledgeSearchInput(query=" first  ", queries=["", " second  "])
        self.assertEqual(explicit.query, "first")
        self.assertEqual(explicit.queries, ["second"])
        str_coerced = KnowledgeSearchInput(query=" first  ", queries="  second ")
        self.assertEqual(str_coerced.query, "first")
        self.assertEqual(str_coerced.queries, ["second"])
        json_coerced = KnowledgeSearchInput(queries='["first", "  second "]')
        self.assertEqual(json_coerced.query, "first")
        self.assertEqual(json_coerced.queries, ["second"])

    def test_knowledge_tool_rejects_empty_queries_before_retrieval(self):
        from pydantic import ValidationError

        from tools.tools_select import KnowledgeSearchInput, knowledge_search_tool

        call = {"type": "tool_call", "name": "knowledge_search", "id": "empty-search"}
        with patch("tools.knowledge_search.search_all_kbs_docs") as retrieve:
            for args in ({}, {"query": "", "queries": []}, {"query": " \t", "queries": ["", " \n"]}, {"query": " ", "queries": "  "}):
                with self.subTest(args=args):
                    with self.assertRaisesRegex(ValidationError, "query 和 queries 不能同时为空"):
                        KnowledgeSearchInput.model_validate(args)
                    result = knowledge_search_tool.invoke({**call, "args": args})
                    self.assertEqual(result.status, "error")
            retrieve.assert_not_called()

    def test_web_search_fallback_returns_structured_citations(self):
        from tools.tools_select import web_search_tool

        response = Mock(text='<li class="b_algo"><h2><a href="https://example.com/news">快讯</a></h2><p>正文</p></li>')
        with (
            patch("tools.web_search.get_env", return_value="temporary-key"),
            patch("tools.web_search._bocha", side_effect=ValueError("first provider")) as bocha,
            patch("tools.web_search._serpapi", side_effect=ValueError("second provider")) as serp,
            patch("tools.web_search.httpx.get", return_value=response),
        ):
            message = web_search_tool.invoke(
                {"type": "tool_call", "name": "web_search", "id": "search", "args": {"query": "新闻"}}
            )
        self.assertEqual(message.status, "success")
        bocha.assert_called_once_with("新闻", "temporary-key", 5)
        serp.assert_called_once_with("新闻", "temporary-key", 5)
        self.assertIn("[1] 标题：快讯", message.content)
        self.assertEqual(message.artifact["citations"][0]["source"], "https://example.com/news")


if __name__ == "__main__":
    unittest.main()
