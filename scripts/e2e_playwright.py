"""Real-browser end-to-end regression for the full Sterlet delivery chain.

Starts the production ASGI app in an isolated temporary workspace on a free
random port (never 6605). Only the chat model is stubbed; the browser, frontend
JavaScript, FastAPI, SQLite, BM25 retrieval, SSE citations and audit trail are
all real. The run fails on any page error or console.error.
"""

import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

PROJECT = Path(__file__).resolve().parents[1]
_SERVER_TEMPLATE = '''\
import sys
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage
from agent.graph import build_agent_graph

class OfflineModel:
    """Only the LLM is stubbed; retrieval, SSE and persistence stay real."""
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        last = messages[-1]
        if isinstance(last, ToolMessage):
            return AIMessage(content="员工可以提前提交年假申请 [1]。")
        return AIMessage(
            content="",
            tool_calls=[{"id": "search-1", "name": "knowledge_search", "args": {"query": "年假"}}],
        )

import chat.chat_routes as chat_routes
chat_routes.build_agent_graph = lambda **kwargs: build_agent_graph(model=OfflineModel(), **kwargs)

from app_server import app
import uvicorn
uvicorn.run(app, host="127.0.0.1", port=@@PORT@@, log_level="warning")
'''


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_for_health(base: str, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + 90
    last_error = ""
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited early with {process.returncode}")
        try:
            with urlopen(base + "/api/health", timeout=2) as reply:
                if reply.status == 200:
                    return
        except Exception as exc:  # server still starting
            last_error = str(exc)
        time.sleep(0.25)
    raise TimeoutError(f"server did not become healthy: {last_error}")


def _run_browser(base: str, token_holder: list, document: Path) -> list[str]:
    issues: list[str] = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1360, "height": 900})
        page = context.new_page()
        page.on("pageerror", lambda exc: issues.append(f"pageerror: {exc}"))
        page.on("console", lambda message: issues.append(f"console.error: {message.text}")
                if message.type == "error" else None)
        def on_request_failed(request):
            # The frontend cancels the SSE reader after the done frame; this is
            # an expected stream teardown, not a failed request.
            if "chat/agent_chat" in request.url and "ERR_ABORTED" in str(request.failure):
                return
            issues.append(f"requestfailed: {request.url} {request.failure}")

        page.on("requestfailed", on_request_failed)

        def capture_token(response):
            if response.url.endswith(("/api/auth/register", "/api/auth/login")) and response.status == 200:
                try:
                    token = response.json()["access_token"]
                except Exception:
                    return
                if token not in token_holder:
                    token_holder.append(token)

        page.on("response", capture_token)

        try:
            page.goto(base, wait_until="domcontentloaded")
            page.locator("#auth-dialog[open]").wait_for(timeout=20000)
            page.fill("#auth-username", "e2e-admin")
            page.fill("#auth-password", "e2e-password-123")
            page.click("#auth-submit")
            page.locator("#workspace:not([hidden])").wait_for(timeout=20000)

            page.click("#nav-knowledge")
            page.locator("#kb-create").click()
            dialog = page.locator("dialog[open]")
            name_field = dialog.locator('input[type="text"]')
            name_field.fill("员工制度")
            dialog.locator("form").evaluate("form => form.requestSubmit()")
            # Creating a library opens its detail view directly.
            upload = page.locator("#kb-upload")
            upload.wait_for(timeout=20000)
            upload.locator('input[type="file"]').set_input_files(str(document))
            upload.get_by_role("button", name="上传并建立索引").click()
            page.get_by_text("上传成功", exact=True).wait_for(timeout=30000)

            page.click("#nav-chat")
            page.locator("#kb-scope").select_option("员工制度")
            page.fill("#composer-input", "怎么申请年假？")
            page.click("#composer-submit")
            page.locator(".inline-citation").first.wait_for(timeout=40000)
            answer = page.locator(".markdown-body").last.inner_text()
            if "[1]" not in answer or "年假" not in answer:
                issues.append(f"missing inline citation in answer: {answer[:200]}")
            page.locator(".inline-citation").first.click()
            page.locator(".citation-card.citation-highlight").first.wait_for(timeout=10000)

            page.click("#account-audit")
            dialog = page.locator("dialog[open]")
            dialog.get_by_text("create_kb", exact=True).wait_for(timeout=10000)
            dialog.get_by_text("upload_docs", exact=True).wait_for(timeout=10000)
            dialog.locator('button[aria-label="关闭"]').click()

            if not token_holder:
                issues.append("no auth token captured from the browser session")
            else:
                delete = page.request.delete(
                    base + "/knowledgebase/delete_kb",
                    params={"kb_name": "员工制度"},
                    headers={"Authorization": "Bearer " + token_holder[-1]},
                )
                if delete.status != 200:
                    issues.append(f"delete_kb failed: {delete.status} {delete.text[:200]}")
            page.click("#nav-knowledge")
            page.wait_for_timeout(400)
            if page.locator('.kb-book[data-name="员工制度"]').count():
                issues.append("deleted knowledge base is still listed")
        except Exception as exc:
            issues.append(f"browser exception: {exc}")
            try:
                issues.append("page text: " + page.locator("body").inner_text()[:1200])
            except Exception:
                pass
        finally:
            context.close()
            browser.close()
    return issues


def main() -> int:
    port = _free_port()
    if port == 6605:  # defensive; the ephemeral range never includes 6605 in practice
        port += 1
    base = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(prefix="sterlet-e2e-") as directory:
        root = Path(directory)
        document = root / "员工手册.md"
        document.write_text("# 假期\n员工可以提前提交年假申请。\n", encoding="utf-8")
        server = root / "e2e_server.py"
        server.write_text(_SERVER_TEMPLATE.replace("@@PORT@@", str(port)), encoding="utf-8")
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(PROJECT), os.environ.get("PYTHONPATH", "")]),
            "AUTH_REQUIRED": "true",
            "ALLOW_REGISTRATION": "false",
            "JWT_SECRET": secrets.token_urlsafe(48),
            "SILICONFLOW_API_KEY": "",
            "OPENAI_API_KEY": "",
            "DASHSCOPE_API_KEY": "",
            "LANGSMITH_TRACING": "false",
            "MCP_ENABLED": "false",
            "CODE_SANDBOX_MODE": "disabled",
            "MIN_FREE_DISK_MB": "0",
            "CORS_ALLOW_ORIGINS": f"http://127.0.0.1:{port},http://localhost:{port}",
        }
        # A pipe can fill up and block the server's logging; use a real file.
        log_path = root / "server.log"
        with log_path.open("w", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                [sys.executable, str(server)], cwd=root, env=env,
                stdout=log_file, stderr=subprocess.STDOUT, text=True,
            )
            try:
                _wait_for_health(base, process)
                tokens: list[str] = []
                issues = _run_browser(base, tokens, document)
            finally:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=15)
        output = log_path.read_text(encoding="utf-8", errors="replace")
        if issues:
            print("E2E failures:\n  " + "\n  ".join(issues), file=sys.stderr)
            print("--- server log ---\n" + output[-20000:], file=sys.stderr)
            return 1
    print(f"E2E passed on {base} (0 pageerror, 0 console.error)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
