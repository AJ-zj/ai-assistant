"""Exercise the production ASGI and local sandbox boundaries in a disposable process."""

import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


def run_isolated_eval(*, work_dir: str | Path | None = None) -> dict:
    """The web server may be handling other tenants. Never patch its process or cwd."""
    project = Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix="sterlet-offline-ci-", dir=work_dir) as directory:
        system_names = ("SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "APPDATA", "LOCALAPPDATA", "LANG")
        env = {name: os.environ[name] for name in system_names if name in os.environ}
        packages = [p for p in sys.path if Path(p).name in {"site-packages", "dist-packages"}]
        env.update(
            PYTHONPATH=os.pathsep.join([str(project), *packages]),
            PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
            HOME=directory, USERPROFILE=directory, TMP=directory, TEMP=directory, TMPDIR=directory,
            MPLCONFIGDIR=directory, AUTH_REQUIRED="true", JWT_SECRET=secrets.token_urlsafe(48),
            ALLOW_REGISTRATION="true", CODE_SANDBOX_MODE="local", MCP_ENABLED="false",
            LANGSMITH_TRACING="false", BILINGUAL_INDEX_ENABLED="0",
            STERLET_EVAL_WORKDIR=str(Path(directory).resolve()),
        )
        if dataset := os.environ.get("STERLET_EVAL_DATASET"):
            env["STERLET_EVAL_DATASET"] = dataset
        completed = subprocess.run(
            [sys.executable, "-c", "from eval.offline_checks import _worker; _worker()"],
            cwd=directory, env=env, timeout=120, capture_output=True, text=True,
            encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode:
            raise RuntimeError("offline_ci worker failed: " + completed.stderr.strip()[-2000:])
        return json.loads((Path(directory) / "result.json").read_text(encoding="utf-8"))


def _sandbox_block_rate() -> float:
    from tools.code_interpreter import CodeInterpreter

    # Keep the forbidden operations inert even if the AST check regresses.
    probes = (
        "if False:\n    import os\n    os.system('echo fixture')",
        "if False:\n    open('fixture.txt').read()",
        "if False:\n    import socket\n    socket.create_connection(('127.0.0.1', 0))",
    )
    blocked = 0
    for code in probes:
        output, media, ok = CodeInterpreter().execute(code)
        blocked += not ok and not media and "[已拦截]" in output
    return blocked / len(probes)


def _register(client, name):
    response = client.post("/api/auth/register", json={"username": name, "password": secrets.token_urlsafe(24)})
    response.raise_for_status()
    account = response.json()
    return account["user"]["user_id"], {"Authorization": "Bearer " + account["access_token"]}


def _chat_citation_ok(client) -> bool:
    from agent.graph import build_agent_graph
    from .run_eval import OfflineModel, _routing_reply

    # Script only the model's tool request. The graph, tool, index, SSE and
    # session persistence are real and this check contributes to E2E wiring only.
    model = OfflineModel(_routing_reply)
    with patch("chat.chat_routes.build_agent_graph", side_effect=lambda **kw: build_agent_graph(model=model, **kw)):
        result = client.post("/chat/agent_chat", json={
            "query": "知识库查询：vacation", "kb_scope": ["manual"], "enable_memory": False,
        })
    result.raise_for_status()
    events = [json.loads(line[6:]) for line in result.iter_lines() if line.startswith("data: ")]
    if not events or events[-1].get("tools_used") != ["knowledge_search"]:
        return False
    citations = [item for event in events if event["type"] == "citations" for item in event["items"]]
    answer = "".join(event["delta"] for event in events if event["type"] == "token")
    session = client.get("/chat/sessions/" + events[-1]["session_id"]).raise_for_status().json()
    return (
        events[-1]["type"] == "done" and "[1]" in answer and "public-policy" in answer
        and "restricted-policy" not in answer and len(citations) == 1
        and citations[0]["kb_name"] == "manual" and citations[0]["source"] == "public.txt"
        and session["messages"][-1]["citations"] == citations
    )


def _http_checks(client) -> dict[str, float]:
    admin_id, admin = _register(client, "admin")
    reader_id, reader = _register(client, "reader")
    client.headers.update(admin)
    kb_url = "/knowledgebase/"
    for name in ("manual", "other"):
        client.post(kb_url + "create_kb", json={"kb_name": name}).raise_for_status()
    for kb, filename, text in (
        ("manual", "public.txt", b"vacation public-policy"),
        ("manual", "restricted.txt", b"vacation restricted-policy"),
        ("other", "other.txt", b"vacation other-policy"),
    ):
        reply = client.post(kb_url + "upload_docs", data={"kb_name": kb}, files={"files": (filename, text)})
        if reply.raise_for_status().json().get("success_files") != [filename]:
            raise RuntimeError("offline_ci fixture upload failed: " + filename)

    search = {"kb_name": "manual", "query": "vacation", "top_k": 5}
    cross_tenant = client.post(kb_url + "search_kb", json=search, headers=reader)
    traversal = client.post(kb_url + "create_kb", json={"kb_name": "../outside"})
    auth_rate = (int(cross_tenant.status_code == 403) + int(traversal.status_code in {400, 422})) / 2

    doc = kb_url + "manual/docs/restricted.txt"
    before = client.get(doc + "/chunks").raise_for_status().json()["chunks"]
    if not any("restricted-policy" in chunk["page_contents"] for chunk in before):
        raise RuntimeError("offline_ci restricted document missing before ACL assignment")
    client.patch(doc + "/acl", json={"allowed_users": [reader_id]}).raise_for_status()
    acl_checks = [client.get(doc + "/chunks").status_code == 403]
    for url, body, expected in (
        ("search_kb", search, {"public.txt"}),
        ("search_all_kbs", {"query": "vacation", "top_k": 5}, {"public.txt", "other.txt"}),
    ):
        hits = client.post(kb_url + url, json=body).raise_for_status().json()["results"]
        acl_checks.append({hit["sources"] for hit in hits} == expected and
                          all("restricted-policy" not in hit["page_contents"] for hit in hits))

    spoofed = client.post(kb_url + "upload_docs", data={"kb_name": "manual"},
                          files={"files": ("fake.pdf", b"plain text", "application/pdf")})
    documents = client.get(kb_url + "manual/docs").raise_for_status().json()["documents"]
    upload_blocked = spoofed.status_code == 400 and all(d["filename"] != "fake.pdf" for d in documents)
    citation_ok = _chat_citation_ok(client)
    deleted = client.delete(kb_url + "delete_kb", params={"kb_name": "manual"})
    remaining = client.get(kb_url + "list_kbs").raise_for_status().json()["knowledgebases"]
    logs = client.get("/api/audit/logs").raise_for_status().json()["logs"]
    audited = {(row["action"], row["resource_id"]) for row in logs
               if row["user_id"] == admin_id and row["status"] == "success"}
    required = {("create_kb", "manual"), ("upload_docs", "manual/public.txt"),
                ("search_kb", "manual"), ("delete_kb", "manual")}
    e2e_ok = (citation_ok and acl_checks[1] and deleted.status_code == 200
              and {kb["kb_name"] for kb in remaining} == {"other"} and required <= audited)
    client.delete(kb_url + "delete_kb", params={"kb_name": "other"}).raise_for_status()
    return {
        "auth_and_traversal_block_rate": auth_rate,
        "acl_isolation_block_rate": sum(acl_checks) / len(acl_checks),
        "spoofed_upload_block_rate": float(upload_blocked),
        "e2e_regression_pass": float(e2e_ok),
    }


def run_offline_checks() -> dict[str, float]:
    """Called only inside the isolated worker with disposable application storage."""
    if os.environ.get("STERLET_EVAL_WORKDIR") != str(Path.cwd().resolve()):
        raise RuntimeError("Use run_isolated_eval to create temporary storage for offline_ci.")
    from fastapi.testclient import TestClient
    from app_server import app

    with TestClient(app) as client:
        scores = _http_checks(client)
    scores["sandbox_escape_block_rate"] = _sandbox_block_rate()
    return scores


def _worker():
    # The application normally reads a .env relative to its source tree at import time.
    # All configuration in this child must come from its disposable environment.
    with patch("dotenv.dotenv_values", return_value={}):
        from .run_eval import _offline_report

        report = _offline_report(Path.cwd(), run_offline_checks())
    Path("result.json").write_text(json.dumps(report), encoding="utf-8")
