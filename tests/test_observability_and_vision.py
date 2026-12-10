"""Offline provider, trace, attachment and OCR coverage for Phase 5B."""

import json
import os
import tempfile
import unittest
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import pymupdf
import requests
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_core.tools import StructuredTool
from langsmith import Client as LangSmithClient
from opentelemetry import trace
from PIL import Image

from agent import telemetry, vision
from agent.graph import build_agent_graph
from app_server import app
from chat import chat_routes
from config import setting
from db_server import base
from knowledgebase_server import knowledge_route, vector_store
from knowledgebase_server.loader.load import DataLoader


OFFLINE_ENV = {
    "DASHSCOPE_API_KEY": "",
    "SILICONFLOW_API_KEY": "",
    "SILICONFLOW_BASE_URL": "",
    "VISION_MODEL": "",
    "VISION_PROVIDER": "",
    "OPENAI_API_KEY": "",
    "EMBEDDING_API_KEY": "",
    "LANGSMITH_TRACING": "false",
    "LANGCHAIN_TRACING_V2": "false",
    "LANGSMITH_API_KEY": "",
    "LANGCHAIN_API_KEY": "",
    "MCP_ENABLED": "false",
}


def image_bytes(image_format="PNG"):
    with BytesIO() as output, Image.new("RGB", (16, 10), "#245c81") as image:
        image.save(output, image_format)
        return output.getvalue()


def usage(input_tokens, output_tokens):
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


class MockModel:
    model_name = "offline-llm"

    def __init__(self, replies, on_call=None):
        self.replies = iter(replies)
        self.received = []
        self.on_call = on_call

    def bind_tools(self, tools):
        return self

    async def astream(self, messages):
        self.received.append(list(messages))
        if self.on_call:
            self.on_call()
        for part in next(self.replies):
            yield part


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, OFFLINE_ENV))

    def test_image_signatures_and_size_limit(self):
        png = image_bytes()
        for filename, data, mime in (
            ("scene.PNG", png, "image/png"),
            ("scene.jpg", image_bytes("JPEG"), "image/jpeg"),
            ("scene.jpeg", image_bytes("JPEG"), "image/jpeg"),
            ("scene.webp", image_bytes("WEBP"), "image/webp"),
        ):
            with self.subTest(filename=filename):
                self.assertEqual(vision.validate_image(data, filename), mime)
        for content, filename in ((b"plain text", "fake.png"), (png, "fake.jpg"), (png, "fake.gif")):
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                vision.validate_image(content, filename)
        with self.assertRaisesRegex(ValueError, "10 MiB"):
            vision.validate_image(png.ljust(vision.MAX_IMAGE_BYTES + 1, b"\0"), "large.png")

    def test_missing_configuration_degrades_without_a_provider_call(self):
        png = image_bytes()
        with patch("dashscope.MultiModalConversation.call") as native, patch("httpx.post") as compat:
            self.assertFalse(vision.vision_available())
            self.assertEqual(vision.vision_status()["vision_model"], "qwen-vl-max")
            self.assertIn("暂无法解析图像像素内容", vision.describe_image_bytes(png, "scene.png"))
        native.assert_not_called()
        compat.assert_not_called()

    def test_dashscope_native_provider_has_priority(self):
        png = image_bytes()
        with (
            patch.dict(os.environ, {
                "DASHSCOPE_API_KEY": "mock-dashscope",
                "SILICONFLOW_API_KEY": "mock-silicon",
                "VISION_MODEL": "mock-vl",
            }),
            patch("dashscope.MultiModalConversation.call", return_value={
                "status_code": 200,
                "output": {"choices": [{"message": {"content": [{"text": "蓝色"}, {"text": "矩形"}]}}]},
            }) as native,
            patch("httpx.post") as compat,
        ):
            self.assertEqual(vision.describe_image_bytes(png, "scene.png", "请描述"), "蓝色\n矩形")
            self.assertTrue(vision.vision_available())
        compat.assert_not_called()
        self.assertEqual(native.call_count, 1)
        request = native.call_args.kwargs
        self.assertEqual(request["api_key"], "mock-dashscope")
        self.assertEqual(request["model"], "mock-vl")
        payload = request["messages"][0]["content"]
        mime, image_data = payload[0]["image"].split(",", 1)
        self.assertEqual(mime, "data:image/png;base64")
        self.assertEqual(b64decode(image_data), png)
        self.assertEqual(payload[1]["text"], "请描述")

    def test_siliconflow_vision_payload_and_explicit_override(self):
        png = image_bytes()
        with (
            patch.dict(os.environ, {
                "DASHSCOPE_API_KEY": "mock-dashscope",
                "SILICONFLOW_API_KEY": "mock-silicon",
                "SILICONFLOW_BASE_URL": "https://vision.example.test/v1/",
                "VISION_MODEL": "mock-vl",
                "VISION_PROVIDER": "siliconflow",
            }),
            patch("dashscope.MultiModalConversation.call") as native,
            patch("httpx.post", return_value=httpx.Response(
                200,
                json={"choices": [{"message": {"content": "一块蓝色区域"}}]},
                request=httpx.Request("POST", "https://vision.example.test/v1/chat/completions"),
            )) as compat,
        ):
            self.assertEqual(vision.describe_image_bytes(png, "scene.png"), "一块蓝色区域")
        native.assert_not_called()
        self.assertEqual(compat.call_args.args, ("https://vision.example.test/v1/chat/completions",))
        request = compat.call_args.kwargs
        self.assertEqual(request["headers"]["Authorization"], "Bearer mock-silicon")
        self.assertEqual(request["json"]["model"], "mock-vl")
        payload = {part["type"]: part for part in request["json"]["messages"][0]["content"]}
        mime, image_data = payload["image_url"]["image_url"]["url"].split(",", 1)
        self.assertEqual(mime, "data:image/png;base64")
        self.assertEqual(b64decode(image_data), png)
        self.assertTrue(payload["text"]["text"])

    def test_ocr_only_renders_short_pages_with_images(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="sterlet-ocr-")))
        path = root / "scan.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=120, height=80)
            page.insert_image(page.rect, stream=image_bytes())
            page = pdf.new_page(width=340, height=80)
            page.insert_image(page.rect, stream=image_bytes())
            page.insert_text((10, 30), "This page contains sufficient embedded text.")
            pdf.new_page()
            pdf.save(path)

        with patch.object(pymupdf.Page, "get_pixmap") as render:
            offline = DataLoader().load_file(path)
        render.assert_not_called()
        self.assertEqual(offline[0].page_content, "")
        self.assertNotIn("ocr", offline[0].metadata)

        with (
            patch.object(vision, "vision_available", return_value=True),
            patch.object(vision, "describe_image_bytes", return_value="单据金额 325 元") as describe,
        ):
            result = DataLoader().load_file(path)
        describe.assert_called_once()
        data, filename = describe.call_args.args
        self.assertEqual(vision.validate_image(data, filename), "image/png")
        with BytesIO(data) as output, Image.open(output) as rendered:
            self.assertEqual(rendered.size, (240, 160))
        self.assertIn("转录", describe.call_args.kwargs["prompt"])
        self.assertEqual(result[0].page_content, "单据金额 325 元")
        self.assertEqual(result[0].metadata, {"source": "scan.pdf", "page": 1, "ocr": True})
        self.assertEqual(result[1:], offline[1:])

        with (
            patch.dict(os.environ, {"DASHSCOPE_API_KEY": "mock-dashscope"}),
            patch("dashscope.MultiModalConversation.call", return_value={"status_code": 429}),
            self.assertLogs("agent.vision", level="WARNING"),
        ):
            self.assertEqual(DataLoader().load_file(path), offline)


class TraceAndAttachmentAPITests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="sterlet-phase5b-")))
        self.enterContext(patch.dict(os.environ, {
            **OFFLINE_ENV,
            "CHECKPOINT_DB_PATH": str(root / "checkpoints.sqlite"),
            "WORKSPACE_MEMORY_PATH": str(root / "memory.md"),
        }))
        self.enterContext(patch.object(base, "DB_PATH", root / "app.sqlite"))
        self.enterContext(patch.object(setting, "WORKSPACE_MEMORY_PATH", root / "memory.md"))
        self.enterContext(patch.object(knowledge_route, "FILE_STORAGE_DIR", root / "files"))
        self.enterContext(patch.object(vector_store, "KB_DIR", root / "knowledgebases"))
        recorder = telemetry.TraceRecorder()
        self.enterContext(patch.object(telemetry, "TRACE_RECORDER", recorder))
        self.enterContext(patch("app_server.TRACE_RECORDER", recorder))
        self.client = self.enterContext(TestClient(app))

    def _mock_model(self, model, tool_list=None):
        def factory(**options):
            if tool_list is not None:
                options["tool_list"] = tool_list
            return build_agent_graph(model=model, **options)

        return self.enterContext(patch(
            "chat.chat_routes.build_agent_graph",
            side_effect=factory,
        ))

    def _send(self, **request):
        response = self.client.post("/chat/agent_chat", json={
            "query": "离线追踪测试", "stream": False, "enable_memory": False, **request,
        })
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_trace_tree_matches_otel_context_done_and_saved_usage(self):
        seen = []
        private_text = "private-prompt-do-not-record"
        private_key = "private-api-key-do-not-record"

        def capture_context():
            seen.append(trace.get_current_span().get_span_context())

        def echo(text: str) -> str:
            capture_context()
            return text

        tool = StructuredTool.from_function(echo, name="echo", description="离线测试工具")
        model = MockModel([
            [AIMessage(content="", usage_metadata=usage(17, 5), tool_calls=[
                {"id": "echo-1", "name": "echo", "args": {"text": private_key}},
            ])],
            [AIMessageChunk(content="测试完成。"), AIMessageChunk(content="", usage_metadata=usage(21, 7))],
        ], on_call=capture_context)
        self._mock_model(model, [tool])
        with patch.dict(os.environ, {"SILICONFLOW_API_KEY": private_key}):
            response = self.client.post("/chat/agent_chat", json={"query": private_text, "enable_memory": False})
            self.assertEqual(response.status_code, 200, response.text)
            events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
            done = events[-1]
            self.assertEqual(done["type"], "done")
            result = self.client.get("/api/traces", params={"limit": 1})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertNotIn(private_text, result.text)
        self.assertNotIn(private_key, result.text)
        self.assertIsInstance(model.received[-1][-1], ToolMessage)
        record, = result.json()["traces"]
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["session_id"], done["session_id"])
        self.assertEqual(record["trace_id"], done["telemetry"]["trace_id"])
        self.assertEqual(record["tools_used"], ["echo"])
        self.assertEqual(record["usage"], {**usage(38, 12), "source": "provider"})
        self.assertEqual(done["telemetry"]["usage"], record["usage"])
        self.assertEqual(
            [item["name"] for item in record["spans"]],
            ["sterlet.turn", "sterlet.llm", "sterlet.tool.echo", "sterlet.llm"],
        )
        root, *children = record["spans"]
        self.assertIsNone(root["parent_span_id"])
        self.assertTrue(all(span["parent_span_id"] == root["span_id"] for span in children))
        self.assertTrue(all(span["duration_ms"] >= 0 for span in record["spans"]))
        self.assertTrue(all(context.is_valid for context in seen))
        self.assertEqual(
            [trace.format_span_id(context.span_id) for context in seen],
            [span["span_id"] for span in children],
        )
        self.assertEqual({trace.format_trace_id(context.trace_id) for context in seen}, {record["trace_id"]})
        self.assertEqual(children[0]["attributes"]["model"], "offline-llm")
        self.assertEqual(children[0]["attributes"]["input_tokens"], 17)
        self.assertEqual(children[1]["attributes"]["tool"], "echo")
        self.assertIn("risk", children[1]["attributes"])
        saved = self.client.get(f"/chat/sessions/{done['session_id']}").json()["messages"][-1]
        self.assertEqual(saved["telemetry"]["trace_id"], record["trace_id"])
        self.assertEqual(saved["telemetry"]["usage"], record["usage"])

    def test_estimated_and_legacy_provider_usage(self):
        self._mock_model(MockModel([
            [AIMessage(content="估算答案")],
            [AIMessage(content="服务方统计", response_metadata={"token_usage": {
                "prompt_tokens": 31, "completion_tokens": 12, "total_tokens": 43,
            }})],
        ]))
        estimated = self._send()["telemetry"]["usage"]
        self.assertEqual(estimated["source"], "estimated")
        self.assertGreater(estimated["input_tokens"], 0)
        self.assertGreater(estimated["output_tokens"], 0)
        self.assertEqual(estimated["total_tokens"], estimated["input_tokens"] + estimated["output_tokens"])
        self.assertEqual(self._send()["telemetry"]["usage"], {**usage(31, 12), "source": "provider"})

    def test_status_and_memory_recall_span(self):
        self._mock_model(MockModel([[AIMessage(content="已回顾。")]]))
        with (
            patch.dict(os.environ, {"DASHSCOPE_API_KEY": "mock-dangerous-secret"}),
            patch("agent.memory_manager.MemoryManager.recall_memories", return_value=[]),
            patch("agent.memory_manager.MemoryManager.extract_and_consolidate_memories", return_value=[]),
        ):
            response = self._send(enable_memory=True)
            status = self.client.get("/api/status")
        self.assertEqual(status.status_code, 200, status.text)
        self.assertNotIn("mock-dangerous-secret", status.text)
        summary = status.json()
        self.assertTrue(summary["observability"]["otel_available"])
        self.assertFalse(summary["observability"]["langsmith_configured"])
        self.assertEqual(summary["observability"]["trace_count"], 1)
        self.assertEqual(summary["vision"], {
            "dashscope_configured": True, "vision_model": "qwen-vl-max", "available": True,
        })
        self.assertTrue({"opentelemetry", "langsmith", "dashscope"} <= summary["sdks"].keys())
        item, = self.client.get("/api/traces").json()["traces"]
        self.assertEqual(item["trace_id"], response["telemetry"]["trace_id"])
        recall = next(span for span in item["spans"] if span["name"] == "sterlet.memory.recall")
        self.assertEqual(recall["parent_span_id"], item["spans"][0]["span_id"])

    def test_langsmith_graph_export_hides_private_payloads_and_uses_configured_project(self):
        private_query = "private-langsmith-query"
        private_answer = "private-langsmith-answer"
        private_error = "private-langsmith-error"

        def fail() -> str:
            raise RuntimeError(private_error)

        tool = StructuredTool.from_function(fail, name="fail", description="模拟工具失败")
        model = MockModel([
            [AIMessage(content="", tool_calls=[{"id": "fail-1", "name": "fail", "args": {}}])],
            [AIMessage(content=private_answer)],
        ])
        self._mock_model(model, [tool])
        chat_routes._langsmith_client.cache_clear()
        self.addCleanup(chat_routes._langsmith_client.cache_clear)
        posted = []

        def store_request(method, url, **kwargs):
            if method in {"POST", "PATCH"} and "/runs" in url:
                posted.append(json.loads(kwargs["data"]))
            response = requests.Response()
            response.status_code = 200
            response._content = b"{}"
            response.url = url
            return response

        with requests.Session() as transport:
            def make_client(**kwargs):
                return LangSmithClient(
                    **kwargs, session=transport, auto_batch_tracing=False,
                    api_url="https://langsmith.example.test", tracing_mode="langsmith",
                )

            with (
                patch.dict(os.environ, {
                    "LANGSMITH_TRACING": "true",
                    "LANGSMITH_API_KEY": "offline-langsmith-key",
                    "LANGSMITH_PROJECT": "sterlet-offline-test",
                }),
                patch.object(chat_routes, "LangSmithClient", side_effect=make_client),
                patch.object(transport, "request", side_effect=store_request),
            ):
                self.assertEqual(self._send(query=private_query)["answer"], private_answer)
        self.assertTrue(any(run.get("session_name") == "sterlet-offline-test" for run in posted))
        self.assertTrue(any(run.get("name") == "fail" and run.get("parent_run_id") for run in posted))
        self.assertTrue(any(run.get("error") == "Agent execution failed" for run in posted))
        payload = json.dumps(posted, ensure_ascii=False)
        for value in (private_query, private_answer, private_error, "offline-langsmith-key"):
            self.assertNotIn(value, payload)

    def test_new_trace_uses_configured_provider_span_and_exports_metadata_only(self):
        active_context = trace.SpanContext(trace_id=1408, span_id=101, is_remote=False)
        current = trace.SpanContext(trace_id=1408, span_id=102, is_remote=False)
        root = trace.NonRecordingSpan(active_context)
        child = trace.NonRecordingSpan(current)
        root.end = Mock()
        child.set_attribute = Mock()
        tracer = Mock()

        def create_span(name, **options):
            self.assertFalse(options["record_exception"])
            if name == "sterlet.turn":
                return root
            self.assertEqual(trace.get_current_span(), root)
            return child

        tracer.start_span.side_effect = create_span
        with patch.object(telemetry, "TRACER", tracer):
            turn = telemetry.start_turn("opaque-session")
            with turn.activate(), telemetry.span("sterlet.llm", model="offline"):
                self.assertEqual(trace.get_current_span(), child)
            turn.finish("completed")
        root.end.assert_called_once()
        child.set_attribute.assert_any_call("model", "offline")
        entry, = self.client.get("/api/traces").json()["traces"]
        self.assertEqual(entry["trace_id"], trace.format_trace_id(active_context.trace_id))
        self.assertEqual(entry["spans"][1]["span_id"], trace.format_span_id(current.span_id))

    def test_recent_trace_order_capacity_and_copy(self):
        recorder = telemetry.TraceRecorder(capacity=2)
        with patch.object(telemetry, "TRACE_RECORDER", recorder):
            for session in ("one", "two", "three"):
                telemetry.start_turn(session).finish("completed")
        self.assertEqual(len(recorder), 2)
        recent = recorder.recent(2)
        self.assertEqual([item["session_id"] for item in recent], ["three", "two"])
        recent[0]["spans"].clear()
        self.assertTrue(recorder.recent(1)[0]["spans"])

    def test_generated_image_attachment_reaches_model_and_invalid_attachment_is_rejected(self):
        png = image_bytes()
        model = MockModel([[AIMessage(content="我看到了蓝色矩形。")]])
        self._mock_model(model)
        fields = {"request": json.dumps({"query": "图中有什么？", "stream": False, "enable_memory": False})}
        with (
            patch.dict(os.environ, {"DASHSCOPE_API_KEY": "mock-dashscope"}),
            patch("dashscope.MultiModalConversation.call", return_value={
                "status_code": 200,
                "output": {"choices": [{"message": {"content": [{"text": "视觉内容：蓝色矩形。"}]}}]},
            }) as describe,
        ):
            response = self.client.post(
                "/chat/agent_chat", data=fields, files={"files": ("场景.png", png, "image/png")},
            )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["answer"], "我看到了蓝色矩形。")
            prompt = model.received[0][-1].content
            self.assertIn("场景.png", prompt)
            self.assertIn("视觉内容：蓝色矩形。", prompt)
            self.assertNotIn("data:image/png", prompt)
            invalid = self.client.post(
                "/chat/agent_chat", data=fields, files={"files": ("fake.png", b"text", "image/png")},
            )
            self.assertEqual(invalid.status_code, 400)
            describe.assert_called_once()
