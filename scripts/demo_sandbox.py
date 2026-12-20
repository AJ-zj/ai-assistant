"""Offline zero-key interview demo sandbox for Sterlet.

Starts the real FastAPI app, SQLite auth/ACL, BM25 hybrid retrieval, Scratchpad,
Guardrails, SSE v2 streaming, and matplotlib sandbox inside a disposable temp
workspace pre-seeded with `samples/demo_kb/`. Only the chat LLM is replaced by a
deterministic playback model so live interviews stay 100% immune to Wi-Fi drops
or expired API keys.

Usage:
    python scripts/demo_sandbox.py              # interactive on http://127.0.0.1:6610
    python scripts/demo_sandbox.py --port 6620
    python scripts/demo_sandbox.py --smoke      # automated startup + deep turn check
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

PROJECT = Path(__file__).resolve().parents[1]

_SERVER_TEMPLATE = r'''
import os
from pathlib import Path
from unittest.mock import patch

# Isolate dotenv so the demo sandbox never reads or leaks real API keys.
patch("dotenv.dotenv_values", return_value={}).start()

from langchain_core.messages import AIMessage, ToolMessage
from agent.graph import build_agent_graph
from agent.deep_planner import ResearchPlan, ResearchTask


def _tool_call(name, **args):
    return AIMessage(content="", tool_calls=[{"id": name + "-demo-1", "name": name, "args": args}])


class DemoPlaybackModel:
    """Deterministic playback LLM showcasing fast/deep, HITL charts, and Verifier self-correction."""

    model_name = "demo-playback"

    def bind_tools(self, tools):
        return self

    def with_structured_output(self, schema):
        class _Planner:
            async def ainvoke(self, messages):
                text = str(messages[-1].content)
                if "错误预算" in text and ("可用性" in text or "抵扣" in text):
                    return ResearchPlan(
                        needs_research=True,
                        summary="跨库并行检索发布规范与客户 SLA 抵扣规则",
                        tasks=[
                            ResearchTask(task_id="ops", title="错误预算与发布", query="错误预算 80% 冻结非紧急发布", tool_hint="knowledge_search"),
                            ResearchTask(task_id="sla", title="SLA 抵扣条款", query="可用性 服务时长 抵扣 10% 工单", tool_hint="knowledge_search"),
                        ],
                    )
                if "战情室" in text or "复盘" in text:
                    return ResearchPlan(
                        needs_research=True,
                        summary="检索 P0 故障响应与战情室规则",
                        tasks=[
                            ResearchTask(task_id="warroom", title="战情室规则", query="战情室 复盘", tool_hint="knowledge_search"),
                        ],
                    )
                if "幻觉演示" in text or "Transformer" in text:
                    return ResearchPlan(
                        needs_research=True,
                        summary="核对论文模型名称与指标",
                        tasks=[
                            ResearchTask(task_id="ent", title="模型核验", query="战情室 复盘", tool_hint="knowledge_search"),
                        ],
                    )
                if "篡改演示" in text or "快照" in text:
                    return ResearchPlan(
                        needs_research=True,
                        summary="检索数据库快照保留策略",
                        tasks=[
                            ResearchTask(task_id="bak", title="备份策略", query="快照 保留", tool_hint="knowledge_search"),
                        ],
                    )
                if "成本趋势" in text or "MTTR" in text:
                    return ResearchPlan(
                        needs_research=True,
                        summary="提取成本与故障表并准备计算画图",
                        tasks=[
                            ResearchTask(task_id="cost", title="成本台账", query="云资源月度成本", tool_hint="knowledge_search"),
                            ResearchTask(task_id="inc", title="故障复盘表", query="故障复盘记录", tool_hint="knowledge_search"),
                        ],
                    )
                return ResearchPlan(needs_research=False, summary="简单问题直连处理", tasks=[])

        return _Planner()

    async def ainvoke(self, messages):
        joined = "\n".join(str(getattr(m, "content", "")) for m in messages)
        last = messages[-1]
        last_text = str(getattr(last, "content", ""))

        # Verifier correction pass: respond with grounded facts.
        if "实体核对纠偏" in last_text or "系统纠偏" in last_text:
            return AIMessage(content="原文未提及 Transformer，实际检索到的文档介绍的是 P0 故障响应与战情室流程 [1]。")
        if "数值核对纠偏" in last_text:
            return AIMessage(content="根据数据库 SOP，生产数据库每日 UTC 02:15 执行全量快照，Binlog 保留 14 天 [1]。")

        # Worker summarization inside isolated subgraph.
        if "独立上下文的研究子智能体" in joined:
            snippet = last_text.split("检索原文：", 1)[-1].strip()[:320]
            return AIMessage(content=snippet or "未检索到相关依据。")

        # HITL code_interpreter result turn.
        if isinstance(last, ToolMessage) and last.name == "code_interpreter":
            return AIMessage(content=last.content.splitlines()[0] + " [1] [2]。")

        # Trigger intentional entity/citation hallucination on first draft to demonstrate Verifier interception.
        if ("幻觉演示" in joined or "Transformer" in joined) and ("并行深度研究汇总" in joined or isinstance(last, ToolMessage)):
            return AIMessage(content="Transformer 即本文 Ours 方法，将延迟降低到 1ms [1] [99]。")

        # Trigger intentional numeric mismatch on first draft to demonstrate NumericConsistencyGuardrail.
        if "篡改演示" in joined and ("并行深度研究汇总" in joined or isinstance(last, ToolMessage)):
            return AIMessage(content="生产数据库每日执行全量快照，保留 90 天 [1]。")

        # Cross-KB synthesis.
        if "并行深度研究汇总" in joined and "错误预算" in joined and ("可用性" in joined or "抵扣" in joined):
            return AIMessage(content=(
                "1. **发布处理**：当月度错误预算消耗超过 80% 时，自动冻结非紧急发布；核心 API 网关月度可用性目标为 99.95%（错误预算 21.6 分钟）[1]。\n"
                "2. **客户抵扣**：客户服务可用性不达标时，可申请抵扣当月服务时长的 10%，须在次月 5 个工作日内通过工单提交 [2]。"
            ))
        if "并行深度研究汇总" in joined and ("云资源月度成本" in joined or "故障复盘记录" in joined):
            return _tool_call("code_interpreter", code=(
                "import matplotlib.pyplot as plt\n"
                "monthly = [69.4, 63.6, 74.4, 78.5, 84.3, 97.7, 93.4, 100.6, 115.1]\n"
                "growth = [round((monthly[i] / monthly[i-1] - 1) * 100, 2) for i in range(1, 9)]\n"
                "print('合计', round(sum(monthly), 1), '万元，最高环比', max(growth), '%，平均 MTTR 32.0 分钟')\n"
                "plt.plot(list(range(1, 10)), monthly, marker='o')\n"
                "plt.title('2026 Monthly Cloud Cost (CNY 10,000)')\n"
                "plt.savefig('monthly.png')\n"
            ))
        if "并行深度研究汇总" in joined or (isinstance(last, ToolMessage) and last.name == "knowledge_search"):
            if "战情室" in last_text or "战情室" in joined:
                return AIMessage(content="P0 故障须在 5 分钟内响应、30 分钟内止血，恢复后 48 小时内输出 Five-Whys 复盘报告，值班负责人召集战情室 [1]。")
            if "错误预算" in last_text or "错误预算" in joined:
                return AIMessage(content="错误预算消耗超过 80% 时自动冻结非紧急发布 [1]。")
            if "快照" in joined:
                return AIMessage(content="生产数据库每日 UTC 02:15 执行全量快照，Binlog 保留 14 天 [1]。")
            return AIMessage(content="已根据当前知识库原文整理相关要点 [1]。")

        # Fast-mode tool dispatch.
        if "错误预算" in last_text:
            return _tool_call("knowledge_search", query="错误预算 85% 冻结发布")
        if "战情室" in last_text or "复盘" in last_text:
            return _tool_call("knowledge_search", query="战情室 复盘")
        if "成本趋势" in last_text or "MTTR" in last_text:
            return _tool_call("knowledge_search", query="云资源月度成本", queries=["故障复盘记录"])
        if "Transformer" in last_text or "幻觉演示" in last_text:
            return _tool_call("knowledge_search", query="战情室 复盘")
        if "篡改演示" in last_text or "快照" in last_text:
            return _tool_call("knowledge_search", query="快照 保留")
        return AIMessage(content=(
            "当前运行在 **零密钥面试演示沙箱**。推荐依次体验：\n"
            "- **跨库对比（切到深度研究）**：`网关错误预算已用 90%，客户当月服务可用性 99.3%。发布要怎么处理？抵扣多少？`\n"
            "- **Verifier 拦实体幻觉**：`幻觉演示：Transformer 在战情室手册里指标如何？`\n"
            "- **Verifier 拦数值篡改**：`篡改演示：数据库快照保留几天？`\n"
            "- **HITL 审批 + 画图**：`成本趋势与故障 MTTR 统计画图`"
        ))


import chat.chat_routes as chat_routes
chat_routes.build_agent_graph = lambda **kwargs: build_agent_graph(model=DemoPlaybackModel(), **kwargs)

from app_server import app
import uvicorn

port = int(os.environ["DEMO_PORT"])
uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
'''


def _http_json(opener, url: str, *, method: str = "GET", payload=None, headers=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = dict(headers or {})
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = Request(url, data=data, headers=req_headers, method=method)
    with opener.open(req, timeout=30) as resp:
        return resp.status, resp.read().decode("utf-8")


def _wait_ready(opener, base: str, proc: subprocess.Popen) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Demo server exited early with code {proc.returncode}")
        try:
            status, _ = _http_json(opener, base + "/api/health")
            if status == 200:
                return
        except Exception:
            time.sleep(0.25)
    raise TimeoutError("Demo server did not become healthy in time")


def _seed_demo(opener, base: str, demo_user: str, demo_password: str) -> str:
    _, raw = _http_json(opener, base + "/api/auth/register", method="POST", payload={
        "username": demo_user,
        "password": demo_password,
    })
    token = json.loads(raw)["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    demo_dir = PROJECT / "samples" / "demo_kb"
    if not demo_dir.is_dir():
        return token

    for kb_path in sorted(p for p in demo_dir.iterdir() if p.is_dir()):
        _http_json(opener, base + "/knowledgebase/create_kb", method="POST", payload={
            "kb_name": kb_path.name,
            "kb_info": f"面试演示库：{kb_path.name}",
        }, headers=headers)
        files = [f for f in sorted(kb_path.iterdir()) if f.is_file() and f.suffix.lower() in {".md", ".txt", ".pdf", ".docx", ".xlsx"}]
        if files:
            boundary = "----SterletDemo" + secrets.token_hex(6)
            chunks = [
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"kb_name\"\r\n\r\n{kb_path.name}\r\n".encode("utf-8")
            ]
            for file in files:
                chunks.append(
                    f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{file.name}\"\r\n"
                    f"Content-Type: application/octet-stream\r\n\r\n".encode("utf-8")
                    + file.read_bytes() + b"\r\n"
                )
            chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
            req = Request(
                base + "/knowledgebase/upload_docs",
                data=b"".join(chunks),
                headers={**headers, "Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            with opener.open(req, timeout=60):
                pass
    return token


def _run_smoke(opener, base: str, token: str) -> None:
    headers = {"Authorization": f"Bearer {token}", "Origin": base}
    status, body = _http_json(opener, base + "/chat/agent_chat", method="POST", payload={
        "query": "网关错误预算已用 90%，客户当月服务可用性 99.3%。发布要怎么处理？抵扣多少？",
        "agent_mode": "deep",
        "enable_mcp": False,
        "enable_memory": False,
        "stream": False,
    }, headers=headers)
    if status != 200:
        raise RuntimeError(f"Smoke deep turn failed: HTTP {status}")
    data = json.loads(body)
    assert data["telemetry"]["mode"] == "deep", data["telemetry"]
    assert data["telemetry"]["verification"]["passed"] is True, data["telemetry"]
    session_id = data["session_id"]

    status, pad_raw = _http_json(opener, f"{base}/chat/sessions/{session_id}/scratchpad", headers=headers)
    files = [item["name"] for item in json.loads(pad_raw)["files"]]
    assert status == 200 and "master_index.md" in files, files

    status, abl_raw = _http_json(opener, f"{base}/api/eval/ablation", headers=headers)
    assert status == 200 and "offline" in json.loads(abl_raw)
    print("DEMO_SANDBOX_SMOKE_OK", json.dumps({"session_files": files, "mode": "deep"}, ensure_ascii=False))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=6610)
    parser.add_argument("--smoke", action="store_true", help="Run automated check and exit cleanly")
    args = parser.parse_args(argv)

    base = f"http://127.0.0.1:{args.port}"
    opener = build_opener(ProxyHandler({}))
    demo_user = "demo"
    demo_password = f"Demo-{secrets.token_urlsafe(8)}"

    tmp_dir = Path(tempfile.mkdtemp(prefix="sterlet-demo-"))
    server_py = tmp_dir / "demo_server.py"
    server_py.write_text(_SERVER_TEMPLATE, encoding="utf-8")
    packages = [p for p in sys.path if Path(p).name in {"site-packages", "dist-packages"}]
    system_names = ("SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "APPDATA", "LOCALAPPDATA", "LANG")
    env = {
        **{name: os.environ[name] for name in system_names if name in os.environ},
        **{name: str(tmp_dir) for name in ("HOME", "USERPROFILE", "TMP", "TEMP", "TMPDIR", "MPLCONFIGDIR")},
        "PYTHONPATH": os.pathsep.join([str(PROJECT), *packages]),
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "DEMO_PORT": str(args.port),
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
        "CORS_ALLOW_ORIGINS": f"{base},http://localhost:{args.port}",
    }

    log_path = tmp_dir / "demo.log"
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            [sys.executable, str(server_py)], cwd=tmp_dir, env=env,
            stdout=log_file, stderr=subprocess.STDOUT, text=True,
        )
        try:
            _wait_ready(opener, base, proc)
            token = _seed_demo(opener, base, demo_user, demo_password)
            if args.smoke:
                _run_smoke(opener, base, token)
                return 0
            print(f"\nSterlet 零密钥面试演示沙箱已启动：{base}/")
            print(f"演示账号：{demo_user}  |  临时密码：{demo_password}")
            print("按 Ctrl+C 结束并自动清理临时目录。\n", flush=True)
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n正在关闭演示沙箱并清理临时数据…")
            return 0
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
