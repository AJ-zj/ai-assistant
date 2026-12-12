"""Real-browser end-to-end regression for the full Sterlet delivery chain.

Starts the production ASGI app in an isolated temporary workspace on a free
random port (never 6605). Only the chat model is stubbed; the browser, frontend
JavaScript, FastAPI, SQLite, BM25 retrieval, SSE citations, local plotting and
audit trail are all real. The run fails on any page error or console.error.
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

from playwright.sync_api import expect, sync_playwright

PROJECT = Path(__file__).resolve().parents[1]
_SERVER_TEMPLATE = '''\
from langchain_core.messages import AIMessage, ToolMessage
from agent.graph import build_agent_graph


def tool_call(name, **args):
    return AIMessage(content="", tool_calls=[{"id": name + "-1", "name": name, "args": args}])


class OfflineModel:
    """Only the LLM is stubbed; retrieval, SSE and persistence stay real."""
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        last = messages[-1]
        if isinstance(last, ToolMessage):
            if last.name == "code_interpreter":
                return AIMessage(content=last.content.splitlines()[0] + " [1] [2]。")
            if "工作表：云资源月度成本" in last.content:
                # Use only the two retrieved Markdown tables, never the workbook on disk.
                rows = [line.strip("|").split("|") for line in last.content.splitlines() if line.startswith("|")]
                costs = [[float(v) for v in row[1:]] for row in rows if row[0].strip().isdigit()]
                minutes = [int(row[2]) for row in rows if row[0].strip().startswith("INC-2026-")]
                if len(costs) != 9 or len(minutes) != 8:
                    return AIMessage(content="未取全两个工作表")
                return tool_call("code_interpreter", code=f"""
import pandas as pd
import matplotlib.pyplot as plt
monthly = list(pd.DataFrame({costs}).sum(axis=1))
growth = [round((monthly[i] / monthly[i-1] - 1) * 100, 2) for i in range(1, 9)]
print("合计", round(sum(monthly), 1), "万元，最高环比", max(growth), "%，平均 MTTR", sum({minutes}) / 8, "分钟")
plt.plot(list(range(1, 10)), monthly, marker="o")
plt.title("2026 Monthly Cost (CNY 10,000)")
plt.savefig("monthly.png")
""")
            if "战情室" in last.content:
                return AIMessage(content="战情室与复盘流程见手册 [1]。")
            return AIMessage(content="员工可以提前提交年假申请 [1]。")
        if "MTTR" in str(last.content):
            return tool_call("knowledge_search", query="云资源月度成本", queries=["故障复盘记录"])
        query = "战情室" if "战情室" in str(last.content) else "年假"
        return tool_call("knowledge_search", query=query)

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


def _check_demo(page) -> None:
    name = "研发与运维规范"
    demo = PROJECT / "samples" / "demo_kb" / name
    pdf = demo / "服务SLA与故障分级手册.pdf"
    workbook = demo / "季度运维成本与故障台账.xlsx"
    page.locator("#kb-create").click()
    modal = page.locator("dialog[open]")
    modal.locator('input[type="text"]').fill(name)
    modal.get_by_role("button", name="创建知识库").click()
    upload = page.locator("#kb-upload")
    upload.locator('input[type="file"]').set_input_files([pdf, workbook])
    upload.get_by_role("button", name="上传并建立索引").click()
    expect(upload.get_by_text("上传成功", exact=True)).to_have_count(2, timeout=30000)

    for filename, label in ((pdf.name, "第 3 页"), (workbook.name, "工作表 2 · 故障复盘记录")):
        row = page.get_by_role("row").filter(has_text=filename)
        row.get_by_role("button", name="查看切片").click()
        expect(modal.locator(".kb-result-heading").filter(has_text=label).first).to_be_visible()
        modal.get_by_role("button", name="关闭").click()

    form = page.locator("#kb-retrieval")
    expect(form.locator("select")).to_have_value("hybrid")
    expect(form.locator("#kb-rerank")).to_be_checked()
    form.get_by_label("测试问题").fill("战情室")
    form.get_by_role("button", name="运行检索").click()
    hit = page.locator("#knowledge-view .kb-result").first
    expect(hit.locator(".kb-result-heading")).to_contain_text("第 3 页")
    expect(hit.locator('[data-score="vector_score"] strong')).to_have_text("—")
    for metric in ("bm25_score", "rerank_score"):
        if float(hit.locator(f'[data-score="{metric}"] strong').inner_text()) <= 0:
            raise AssertionError(f"missing {metric} for 战情室")

    page.click("#new-chat")
    expect(page.locator("#welcome-scope")).to_contain_text(f"{name}（2 个文档）")
    page.locator("#kb-scope").select_option(name)
    examples = page.locator("#demo-prompts")
    examples.locator(".demo-more").click()
    modal.get_by_role("button", name="网关错误预算").click()
    expect(page.locator("#composer-input")).to_have_value(examples.locator(".demo-chip").first.get_attribute("data-prompt"))
    examples.get_by_role("button", name="战情室与复盘").click()
    expect(page.locator("#kb-scope")).to_have_value(name)
    page.click("#composer-submit")
    page.locator(".inline-citation").first.click(timeout=40000)
    card = page.locator(".citation-card.citation-highlight")
    expect(card.locator(".citation-page")).to_have_text("第 3 页")
    card.locator(".citation-locate").click()
    cited = modal.locator(".kb-cited-chunk")
    expect(cited).to_contain_text("战情室")
    expect(cited).to_be_in_viewport()
    modal.get_by_role("button", name="关闭").click()

    page.click("#new-chat")
    examples.locator(".demo-more").click()
    modal.get_by_role("button", name="成本趋势与故障").click()
    page.click("#composer-submit")
    page.get_by_role("button", name="批准执行").click(timeout=40000)
    expect(page.locator(".markdown-body").last).to_contain_text(
        "合计 777.0 万元，最高环比 16.98 %，平均 MTTR 32.0 分钟", timeout=40000,
    )
    sheet = page.locator(".citation-card").filter(has_text="工作表 2 · 故障复盘记录")
    sheet.locator(".citation-locate").click()
    expect(cited).to_contain_text("INC-2026-08")
    modal.get_by_role("button", name="关闭").click()
    page.locator(".media-preview").click()
    image = modal.locator(".media-enlarged")
    expect(image).to_be_visible()
    if not image.evaluate("async image => { await image.decode(); return image.naturalWidth > 0; }"):
        raise AssertionError("generated chart could not be decoded")
    modal.get_by_role("button", name="关闭").click()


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
            if ("chat/agent_chat" in request.url or "chat/approve" in request.url) and "ERR_ABORTED" in str(request.failure):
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
            _check_demo(page)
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
            "E2B_API_KEY": "",
            "LANGSMITH_TRACING": "false",
            "MCP_ENABLED": "false",
            "CODE_SANDBOX_MODE": "local",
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
