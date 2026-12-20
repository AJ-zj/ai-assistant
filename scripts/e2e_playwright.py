"""Real-browser end-to-end regression for the full Sterlet delivery chain.

Starts the production ASGI app in an isolated temporary workspace on a free
random port (never 6605). Only the chat model is stubbed; the browser, frontend
JavaScript, FastAPI, SQLite, BM25 retrieval, SSE citations, local plotting and
audit trail are all real. The run fails on any page error or console.error.
"""

import os
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from urllib.request import ProxyHandler, build_opener

from playwright.sync_api import expect, sync_playwright

PROJECT = Path(__file__).resolve().parents[1]
_SERVER_TEMPLATE = '''\
from unittest.mock import patch

# As in offline_checks, isolate source-relative settings before application imports.
patch("dotenv.dotenv_values", return_value={}).start()

from langchain_core.messages import AIMessage, ToolMessage
from agent.graph import build_agent_graph


def tool_call(name, **args):
    return AIMessage(content="", tool_calls=[{"id": name + "-1", "name": name, "args": args}])


class OfflineModel:
    """Only the LLM is stubbed; retrieval, SSE and persistence stay real."""
    def bind_tools(self, tools):
        return self

    def with_structured_output(self, schema):
        class _Structured:
            async def ainvoke(self, messages):
                text = str(messages[-1].content)
                if "战情室" in text:
                    return schema(
                        needs_research=True,
                        summary="并行检索战情室与复盘规定",
                        tasks=[{"task_id": "warroom", "title": "战情室规则", "query": "战情室", "tool_hint": "knowledge_search"}],
                    )
                return schema(needs_research=False, summary="简单问题直连处理", tasks=[])

        return _Structured()

    async def ainvoke(self, messages):
        joined = "\\n".join(str(m.content) for m in messages)
        last = messages[-1]
        if "并行深度研究汇总" in joined:
            return AIMessage(content="战情室与复盘流程见手册 [1]。")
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
    local_http = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + 90
    last_error = ""
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited early with {process.returncode}")
        try:
            with local_http.open(base + "/api/health", timeout=2) as reply:
                if reply.status == 200:
                    return
        except Exception as exc:  # server still starting
            last_error = str(exc)
        time.sleep(0.25)
    raise TimeoutError(f"server did not become healthy: {last_error}")


def _check_copy(page, button, expected: str) -> None:
    button.click()
    page.wait_for_function("value => navigator.clipboard.readText().then(text => text === value)", arg=expected)


def _check_members(page, member_password: str) -> str:
    page.click("#account-members")
    dialog = page.locator("dialog[open]")
    with page.expect_response("**/api/auth/invites") as invite:
        dialog.get_by_role("button", name="生成一次性邀请码").click()
    code = invite.value.json()["code"]
    if not code:
        raise AssertionError("empty invite code")
    expect(dialog.locator("code.invite-code")).to_have_text(code)
    expect(dialog.locator(".invite-expiry")).to_have_text(re.compile(r"有效期至 .*\d{4}"))
    _check_copy(page, dialog.get_by_role("button", name="复制邀请码"), code)

    dialog.locator("#member-username").fill("e2e-member")
    password = dialog.locator("#member-password")
    password.fill(member_password)
    with page.expect_response("**/api/auth/users") as created:
        dialog.get_by_role("button", name="创建成员").click()
    user = created.value.json()
    if user["username"] != "e2e-member" or user["role"] != "user":
        raise AssertionError("incorrect account created")
    for key in ("username", "user_id", "role"):
        expect(dialog.locator(".member-result")).to_contain_text(user[key])
    expect(password).to_have_value("")
    dialog.get_by_role("button", name="关闭").click()
    return user["user_id"]


def _check_presets(upload) -> None:
    size = upload.locator('input[name="chunk_size"]')
    overlap = upload.locator('input[name="overlap"]')
    expect(size).to_have_value("400")
    expect(overlap).to_have_value("60")
    for name, length, shared in (("论文 / 英文长文档", 800, 120), ("精细条款", 250, 40), ("标准中文", 400, 60)):
        upload.get_by_role("button", name=name).click()
        expect(size).to_have_value(str(length))
        expect(overlap).to_have_value(str(shared))


def _check_library_controls(page, document: Path, admin_id: str, member_id: str) -> None:
    row = page.get_by_role("row").filter(has_text=document.name)
    badge = row.locator(".kb-acl-badge")
    dialog = page.locator("dialog[open]")
    ids = dialog.locator("#kb-allowed-users")
    expect(badge).to_have_text("全部成员")
    row.get_by_role("button", name="权限").click()
    ids.fill(member_id)
    expect(dialog.locator("#kb-acl-warning")).to_be_visible()
    dialog.get_by_role("button", name="包含我自己").click()
    expect(dialog.locator("#kb-acl-warning")).to_be_hidden()
    dialog.get_by_role("button", name="保存权限").click()
    expect(badge).to_have_text("指定 2 位成员")

    page.click("#kb-rebuild")
    dialog.get_by_role("button", name="确认重建").click()
    expect(page.locator("#kb-rebuild-result")).to_contain_text("重建完成，共 1 个文档", timeout=30000)
    expect(row).to_contain_text("400 / 60")
    expect(badge).to_have_text("指定 2 位成员")
    row.get_by_role("button", name="权限").click()
    for user_id in (admin_id, member_id):
        expect(ids).to_have_value(re.compile(re.escape(user_id)))
    ids.fill("")
    dialog.get_by_role("button", name="保存权限").click()
    expect(badge).to_have_text("全部成员")

    page.locator("summary").filter(has_text="目录增量同步").click()
    sync = page.locator("#kb-sync")
    expect(sync.locator('input[name="chunk_size"]')).to_have_value("400")
    expect(sync.locator('input[name="overlap"]')).to_have_value("60")
    sync.locator('input[name="root"]').fill(str(document.parent))
    sync.get_by_role("button", name="开始同步").click()
    expect(sync.locator(".kb-receipts")).to_contain_text("扫描 1 · 新增 0 · 更新 0 · 跳过 1 · 失败 0")


def _attach_files(page) -> None:
    # Paste a generic browser image, then remove it to keep vision calls offline.
    page.locator("#composer-input").evaluate("""async input => {
        const canvas = document.createElement("canvas");
        const png = await new Promise(resolve => canvas.toBlob(resolve));
        const clipboardData = new DataTransfer();
        clipboardData.items.add(new File([png], "image.png", {type: "image/png"}));
        input.dispatchEvent(new ClipboardEvent("paste", {clipboardData, bubbles: true, cancelable: true}));
    }""")
    attachments = page.locator("#composer-attachments")
    expect(attachments.locator(".attachment-name")).to_have_text("clipboard-1.png")
    attachments.locator(".attachment-remove").click()
    expect(attachments).to_be_hidden()

    transfer = page.evaluate_handle("""() => {
        const transfer = new DataTransfer();
        transfer.items.add(new File(["请根据员工制度回答。"], "备注.txt", {type: "text/plain"}));
        return transfer;
    }""")
    composer = page.locator("#composer")
    highlight = re.compile(r"\bis-dragover\b")
    composer.dispatch_event("dragover", {"dataTransfer": transfer})
    expect(composer).to_have_class(highlight)
    composer.dispatch_event("dragleave", {"dataTransfer": transfer})
    expect(composer).not_to_have_class(highlight)
    composer.dispatch_event("dragover", {"dataTransfer": transfer})
    composer.dispatch_event("drop", {"dataTransfer": transfer})
    transfer.dispose()
    expect(composer).not_to_have_class(highlight)
    expect(attachments.locator(".attachment-name")).to_have_text("备注.txt")


def _check_export(page, document: Path) -> None:
    with page.expect_response("**/chat/sessions/*") as session, page.expect_download() as download:
        page.click("#chat-export")
    file = download.value
    if not file.suggested_filename.endswith(".md"):
        raise AssertionError(f"unexpected download filename: {file.suggested_filename}")
    markdown = file.path().read_text(encoding="utf-8-sig")
    for text in ("怎么申请年假？", "员工可以提前提交年假申请", "knowledge_search"):
        if text not in markdown:
            raise AssertionError(f"missing Markdown content: {text}")
    if not any("[1]" in line and document.name in line for line in markdown.splitlines()):
        raise AssertionError("missing numbered reference to the uploaded file")
    trace_id = session.value.json()["messages"][-1]["telemetry"]["trace_id"]
    trace = page.locator(".assistant-footer .reply-trace")
    expect(trace).to_contain_text(trace_id[:8])
    _check_copy(page, trace, trace_id)


def _check_audit(page) -> None:
    page.click("#account-audit")
    dialog = page.locator("dialog[open]")
    actions = dialog.locator(".account-log .audit-action")
    for action in ("create_kb", "upload_docs", "invite_create", "rebuild_kb", "connector_sync"):
        expect(actions.filter(has_text=action)).to_be_visible(timeout=10000)
    with page.expect_request("**/api/audit/logs*") as filtered:
        dialog.locator("#audit-action").select_option("acl_update")
    query = parse_qs(urlsplit(filtered.value.url).query)
    if query != {"action": ["acl_update"], "limit": ["20"], "offset": ["0"]}:
        raise AssertionError(f"unexpected audit filter: {query}")
    expect(actions).to_have_text(["acl_update", "acl_update"])
    expect(dialog.locator(".account-log").first).to_contain_text("kb_document/员工制度/员工手册.md")
    dialog.get_by_role("button", name="刷新").click()
    expect(actions).to_have_text(["acl_update", "acl_update"])
    expect(dialog.get_by_role("button", name="上一页")).to_be_disabled()
    expect(dialog.get_by_role("button", name="下一页")).to_be_disabled()
    dialog.locator('button[aria-label="关闭"]').click()


def _delete_library(page) -> None:
    page.click("#nav-knowledge")
    page.click("#kb-delete")
    dialog = page.locator("dialog[open]")
    expect(dialog).to_contain_text("员工制度")
    expect(dialog).to_contain_text("永久删除")
    with page.expect_response("**/knowledgebase/delete_kb*") as deleted:
        dialog.get_by_role("button", name="确认删除").click()
    if deleted.value.status != 200 or deleted.value.request.method != "DELETE":
        raise AssertionError(f"delete_kb failed: {deleted.value.status}")
    expect(page.locator("#kb-create")).to_be_visible()
    expect(page.locator('.kb-book[data-name="员工制度"]')).to_have_count(0)
    expect(page.locator('#kb-scope option[value="员工制度"]')).to_have_count(0)
    expect(page.locator("#kb-scope")).to_have_value("__none__")
    expect(page.locator("#system-kb")).to_have_text("0 库 · 0 切片")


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


def _check_deep_and_ablation(page) -> None:
    name = "研发与运维规范"
    page.click("#new-chat")
    page.locator("#kb-scope").select_option(name)
    page.locator("#agent-mode").select_option("deep")
    page.fill("#composer-input", "战情室与复盘流程是什么？")
    page.click("#composer-submit")
    panel = page.locator(".deep-research-panel")
    expect(panel).to_be_visible(timeout=40000)
    panel.locator("summary").click()
    expect(panel.locator(".deep-task-card")).to_contain_text("战情室规则")
    expect(panel.locator(".deep-verify-badge")).to_contain_text("核验通过")
    panel.locator(".deep-file-chip").filter(has_text="master_index.md").click()
    dialog = page.locator("dialog[open]")
    expect(dialog.locator(".scratchpad-preview")).to_contain_text("战情室")
    dialog.get_by_role("button", name="关闭").click()
    page.locator("#agent-mode").select_option("fast")

    page.click("#nav-harness")
    board = page.locator("#ablation-board")
    expect(board).to_contain_text("离线确定性模拟", timeout=15000)
    expect(board).to_contain_text("83.3%")
    page.click("#ablation-tab-live")
    expect(board).to_contain_text("qwen3:8b")


def _check_account_switch_and_pages(page, member_password: str, admin_password: str) -> None:
    for username, password, admin in (
        ("e2e-member", member_password, False), ("e2e-admin", admin_password, True),
    ):
        page.click("#account-logout")
        expect(page.locator("#auth-dialog")).to_be_visible()
        expect(page.locator("#account-members")).to_be_hidden()
        page.fill("#auth-username", username)
        page.fill("#auth-password", password)
        page.click("#auth-submit")
        expect(page.locator("#account-name")).to_have_text(username)
        expect(page.locator("#account-members")).to_be_visible(visible=admin)
        # Let initial session and status requests finish before logging out.
        expect(page.locator("#system-model")).not_to_have_text("正在读取模型")
        if not admin:
            page.click("#account-audit")
            expect(page.locator(".audit-action")).to_have_text(["login"])
            page.locator("dialog[open]").get_by_role("button", name="关闭").click()

    # The preceding actions span two pages. Confirm the original bootstrap row
    # is reachable and that the action filter resets the offset on page two.
    page.click("#account-audit")
    dialog = page.locator("dialog[open]")
    rows = dialog.locator(".account-log")
    expect(rows).to_have_count(20)
    forward = dialog.get_by_role("button", name="下一页")
    forward.click()
    expect(rows.last.locator(".audit-action")).to_have_text("register")
    expect(forward).to_be_disabled()
    dialog.get_by_role("button", name="上一页").click()
    expect(rows).to_have_count(20)
    forward.click()
    dialog.locator("#audit-action").select_option("delete_kb")
    expect(rows).to_have_count(1)
    expect(rows).to_contain_text("knowledge_base/员工制度")
    dialog.get_by_role("button", name="关闭").click()


def _run_browser(base: str, document: Path) -> list[str]:
    issues: list[str] = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1360, "height": 900})
        context.grant_permissions(["clipboard-read", "clipboard-write"], origin=base)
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

        try:
            page.goto(base, wait_until="domcontentloaded")
            page.locator("#auth-dialog[open]").wait_for(timeout=20000)
            admin_password = secrets.token_urlsafe(18)
            member_password = secrets.token_urlsafe(18)
            page.fill("#auth-username", "e2e-admin")
            page.fill("#auth-password", admin_password)
            with page.expect_response("**/api/auth/register") as registration:
                page.click("#auth-submit")
            page.locator("#workspace:not([hidden])").wait_for(timeout=20000)
            account = registration.value.json()
            if not account.get("access_token") or account["user"]["role"] != "admin":
                raise AssertionError("administrator authentication failed")
            member_id = _check_members(page, member_password)

            page.click("#nav-knowledge")
            page.locator("#kb-create").click()
            dialog = page.locator("dialog[open]")
            name_field = dialog.locator('input[type="text"]')
            name_field.fill("员工制度")
            dialog.get_by_role("button", name="创建知识库").click()
            # Creating a library opens its detail view directly.
            upload = page.locator("#kb-upload")
            upload.wait_for(timeout=20000)
            _check_presets(upload)
            upload.locator('input[type="file"]').set_input_files(str(document))
            upload.get_by_role("button", name="上传并建立索引").click()
            page.get_by_text("上传成功", exact=True).wait_for(timeout=30000)
            _check_library_controls(page, document, account["user"]["user_id"], member_id)

            page.click("#nav-chat")
            page.locator("#kb-scope").select_option("员工制度")
            expect(page.locator("#chat-export")).to_be_disabled()
            _attach_files(page)
            page.fill("#composer-input", "怎么申请年假？")
            with page.expect_request("**/chat/agent_chat") as sent:
                page.click("#composer-submit")
            if not sent.value.headers.get("content-type", "").startswith("multipart/form-data"):
                raise AssertionError("dropped attachment was not submitted")
            page.locator(".inline-citation").first.wait_for(timeout=40000)
            answer = page.locator(".markdown-body").last.inner_text()
            if "[1]" not in answer or "年假" not in answer:
                issues.append(f"missing inline citation in answer: {answer[:200]}")
            page.locator(".inline-citation").first.click()
            page.locator(".citation-card.citation-highlight").first.wait_for(timeout=10000)

            _check_export(page, document)
            _check_audit(page)
            _delete_library(page)
            _check_demo(page)
            _check_deep_and_ablation(page)
            _check_account_switch_and_pages(page, member_password, admin_password)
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
        source = root / "sync-source"
        source.mkdir()
        document = source / "员工手册.md"
        document.write_text("# 假期\n员工可以提前提交年假申请。\n", encoding="utf-8")
        server = root / "e2e_server.py"
        server.write_text(_SERVER_TEMPLATE.replace("@@PORT@@", str(port)), encoding="utf-8")
        system_names = ("SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "APPDATA", "LOCALAPPDATA", "LANG")
        packages = [p for p in sys.path if Path(p).name in {"site-packages", "dist-packages"}]
        env = {
            **{name: os.environ[name] for name in system_names if name in os.environ},
            **{name: str(root) for name in ("HOME", "USERPROFILE", "TMP", "TEMP", "TMPDIR", "MPLCONFIGDIR")},
            "PYTHONPATH": os.pathsep.join([str(PROJECT), *packages]),
            "PYTHONUTF8": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CONNECTOR_SYNC_ROOTS": str(source),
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
                issues = _run_browser(base, document)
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
