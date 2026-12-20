import base64
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
from contextlib import asynccontextmanager
from importlib.util import find_spec
from pathlib import Path

from utils.logging_config import RequestLoggingMiddleware, configure_log_masking
from utils.rate_limit import RateLimitMiddleware, reset_rate_limiter

# Protect import-time diagnostics as well as records emitted during requests.
configure_log_masking()

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from agent.harness import harness_status
from agent.memory_manager import MemoryManager
from agent.memory_routes import memory_router, workspace_memory_configured
from agent.telemetry import TRACE_RECORDER
from agent.vision import vision_status
from auth.routes import audit_router, router as auth_router
from auth.security import IdentityMiddleware, current_identity, owner_id
from chat.chat_routes import chat_router
from connectors.bot_webhook import router as bot_webhook_router
from connectors.local_sync import router as local_sync_router
from config.setting import (
    MEDIA_DIR, allow_registration, auth_required, configure_langsmith, configure_network, cors_allow_origins, get_env,
    get_runtime_status, jwt_secret, langsmith_configured, mcp_enabled, tool_calling_warning,
)
from db_server.base import connect_db
from db_server.knowledge_base_repository import list_kb_from_db
from eval.routes import eval_router
from knowledgebase_server.knowledge_route import kb_router, migrate_legacy_kbs
from knowledgebase_server.reranker import get_rerank_status
from knowledgebase_server.vector_store import get_vector_backend_status, safe_child_path
from tools.code_interpreter import get_sandbox_status
from tools.mcp_manager import get_mcp_status
from tools.mcp_routes import mcp_router
from tools.tools_select import tools
from utils.http_origin import require_same_origin


logger = logging.getLogger(__name__)
WEBUI_DIR = Path(__file__).resolve().parent / "webui" / "static"
_ASSET_VERSION_CACHE: dict[str, tuple[int, int, str]] = {}
_STATIC_REF_RE = re.compile(r"/static/([A-Za-z0-9._-]+\.(?:css|js))")


class _RevalidatingStaticFiles(StaticFiles):
    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers.setdefault("Cache-Control", "no-cache")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        return response


def _asset_version(path: Path) -> str:
    stat = path.stat()
    cached = _ASSET_VERSION_CACHE.get(path.name)
    if cached and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
        return cached[2]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    _ASSET_VERSION_CACHE[path.name] = (stat.st_mtime_ns, stat.st_size, digest)
    return digest


def _render_webui_html() -> tuple[str, str]:
    html = (WEBUI_DIR / "index.html").read_text(encoding="utf-8")

    def _versioned(match: re.Match[str]) -> str:
        asset = WEBUI_DIR / match.group(1)
        return f"/static/{match.group(1)}?v={_asset_version(asset)}" if asset.is_file() else match.group(0)

    html = _STATIC_REF_RE.sub(_versioned, html)
    imports = {
        f"/static/{path.name}": f"/static/{path.name}?v={_asset_version(path)}"
        for path in sorted(WEBUI_DIR.glob("*.js"))
    }
    import_map_json = json.dumps({"imports": imports}, separators=(",", ":"), sort_keys=True).replace("<", "\\u003c")
    script_hash = base64.b64encode(hashlib.sha256(import_map_json.encode("utf-8")).digest()).decode("ascii")
    import_map_tag = f'  <script type="importmap">{import_map_json}</script>\n'
    module_tag = '  <script type="module"'
    if module_tag in html:
        html = html.replace(module_tag, import_map_tag + module_tag, 1)
    else:
        html = html.replace("</head>", import_map_tag + "</head>", 1)
    csp = (
        f"default-src 'self'; script-src 'self' 'sha256-{script_hash}'; "
        "base-uri 'none'; form-action 'self'; frame-ancestors 'none'; "
        "object-src 'none'; img-src 'self' data: blob:; media-src 'self' blob:"
    )
    return html, csp


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_log_masking()
    # A fresh process (or disposable test client) starts with empty windows.
    reset_rate_limiter()
    if auth_required():
        jwt_secret()
    if warning := tool_calling_warning():
        logger.warning("%s", warning)
    configure_network()
    configure_langsmith()
    await run_in_threadpool(migrate_legacy_kbs)
    yield


app = FastAPI(title="AI知识库服务", version="2.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = [
        {"loc": " -> ".join(map(str, error["loc"])), "msg": error["msg"], "type": error["type"]}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"code": 422, "msg": "参数校验失败", "errors": errors})


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled API error (%s)", type(exc).__name__)
    return JSONResponse(status_code=500, content={"code": 500, "msg": "服务器内部错误"})


# Starlette runs the most recently added middleware first. The required order is
# CORS (so 429/503 still carry CORS headers) -> Identity -> structured request log
# -> rate limiter (so both can read the resolved user identity).
app.add_middleware(RateLimitMiddleware)
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(IdentityMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_allow_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(chat_router)
app.include_router(kb_router)
app.include_router(mcp_router)
app.include_router(eval_router)
app.include_router(memory_router)
app.include_router(auth_router)
app.include_router(audit_router)
app.include_router(local_sync_router)
app.include_router(bot_webhook_router)


@app.get("/media/{filename}", response_class=FileResponse)
def chart_file(filename: str):
    with connect_db() as db:
        if not db.execute("SELECT 1 FROM media_files WHERE filename=? AND owner_id=?",
                          (filename, owner_id())).fetchone():
            raise HTTPException(403, "无权访问此图表")
    try:
        path = safe_child_path(MEDIA_DIR, filename)
    except ValueError:
        raise HTTPException(403, "无权访问此图表") from None
    types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".svg": "image/svg+xml"}
    if path.suffix.lower() not in types or not path.is_file():
        raise HTTPException(404, "图表不存在")
    return FileResponse(path, media_type=types[path.suffix.lower()], headers={
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "sandbox; default-src 'none'; style-src 'unsafe-inline'",
    })


app.mount("/static", _RevalidatingStaticFiles(directory=WEBUI_DIR, check_dir=False), name="static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root():
    html, csp = _render_webui_html()
    return HTMLResponse(
        content=html,
        headers={
            "Content-Security-Policy": csp,
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-cache",
        },
    )


@app.get("/api")
async def api_root():
    return {"message": "AI知识库服务运行成功 ✅"}


@app.get("/api/demo-prompts", response_class=FileResponse)
def demo_prompts():
    return FileResponse(
        Path(__file__).resolve().parent / "samples" / "demo_kb" / "demo_prompts.json",
        media_type="application/json",
    )


def _database_health() -> dict:
    try:
        with connect_db() as db:
            db.execute("SELECT 1").fetchone()
            read_only = db.execute("PRAGMA query_only").fetchone()[0]
    except (OSError, sqlite3.Error):
        return {"status": "error", "reason": "database unavailable"}
    return {"status": "ok"} if not read_only else {"status": "error", "reason": "database is read-only"}


def _directory_health(path: Path) -> dict:
    """Report existence/writability with generic reasons, never absolute paths."""
    try:
        if path.exists():
            if not path.is_dir() or not os.access(path, os.W_OK):
                return {"status": "error", "reason": "directory not writable"}
        else:
            parent = path.parent
            while not parent.exists() and parent != parent.parent:
                parent = parent.parent
            if not parent.is_dir() or not os.access(parent, os.W_OK):
                return {"status": "error", "reason": "directory cannot be created"}
        return {"status": "ok"}
    except OSError:
        return {"status": "error", "reason": "directory inaccessible"}


def _disk_health(target: Path) -> dict:
    try:
        free_mb = shutil.disk_usage(target if target.is_dir() else Path.cwd()).free // (1024 * 1024)
        try:
            minimum = max(0, int(get_env("MIN_FREE_DISK_MB", "128") or 128))
        except ValueError:
            minimum = 128
        return {
            "status": "ok" if free_mb >= minimum else "error",
            "free_mb": free_mb,
            "min_free_mb": minimum,
        }
    except OSError:
        return {"status": "error", "reason": "disk usage unavailable"}


def _sqlite_vec_health() -> dict:
    available = get_vector_backend_status()["backend"] == "sqlite-vec"
    # The vector store falls back to NumPy, so this is informational, not fatal.
    return {"status": "ok" if available else "degraded", "available": available}


@app.get("/api/health")
def health():
    from db_server import base as db_base
    from knowledgebase_server import knowledge_route, vector_store

    database = _database_health()
    directories = {
        "knowledgebases": _directory_health(Path(vector_store.KB_DIR)),
        "files": _directory_health(Path(knowledge_route.FILE_STORAGE_DIR)),
        "database": _directory_health(Path(db_base.DB_PATH).parent),
    }
    disk = _disk_health(Path(db_base.DB_PATH).parent)
    checks = {"database": database, "directories": directories, "disk": disk, "sqlite_vec": _sqlite_vec_health()}
    ready = database["status"] == "ok" and disk["status"] == "ok" and all(
        item["status"] == "ok" for item in directories.values()
    )
    if not ready:
        return JSONResponse(status_code=503, content={
            "status": "unavailable",
            "database": database["status"],
            "checks": checks,
        })
    return {"status": "ok", "database": "ok", "checks": checks}


@app.get("/api/status")
def runtime_status():
    with connect_db() as db:
        public = {"auth_required": auth_required(), "allow_registration": allow_registration(),
                  "has_users": bool(db.execute("SELECT 1 FROM users LIMIT 1").fetchone())}
    if current_identity() is None:
        return public
    status = get_runtime_status()
    status.update(public)
    with connect_db() as db:
        knowledge_bases = list_kb_from_db(db)
    status["knowledge_base"] = {
        "kb_count": len(knowledge_bases),
        "doc_count": sum(kb["doc_count"] for kb in knowledge_bases),
        "chunk_count": sum(kb["chunk_count"] for kb in knowledge_bases),
    }
    status["rerank"] = get_rerank_status()
    enabled = mcp_enabled()
    status["mcp"] = {**get_mcp_status(), "enabled": enabled}
    if not enabled:
        status["mcp"]["enabled_tools"] = 0
    status["vector_store"] = get_vector_backend_status()
    status["sandbox"] = get_sandbox_status()
    status["observability"] = {
        "otel_available": find_spec("opentelemetry.trace") is not None,
        "langsmith_configured": langsmith_configured(),
        "trace_count": len(TRACE_RECORDER),
    }
    status["vision"] = vision_status()
    status["sdks"] = {
        "excel": {
            "xlsx": find_spec("openpyxl") is not None,
            "xls": find_spec("xlrd") is not None,
            "pandas": find_spec("pandas") is not None,
        },
        "playwright": {"available": find_spec("playwright") is not None},
        "sqlite_vec": {"available": status["vector_store"]["backend"] == "sqlite-vec"},
        "matplotlib": {"available": status["sandbox"]["matplotlib_available"]},
        "mcp": {"available": find_spec("mcp") is not None, "enabled": enabled},
        "opentelemetry": {"available": status["observability"]["otel_available"]},
        "langsmith": {
            "available": find_spec("langsmith") is not None,
            "configured": status["observability"]["langsmith_configured"],
        },
        "dashscope": {
            "available": find_spec("dashscope") is not None,
            "configured": status["vision"]["dashscope_configured"],
        },
    }
    status["harness"] = harness_status()
    status["memory"] = {
        **MemoryManager().get_stats(),
        "workspace_memory_configured": workspace_memory_configured(),
    }
    status["tools"] = [
        {"name": tool.name, "description": tool.description, "input_schema": tool.tool_call_schema.model_json_schema()}
        for tool in tools
    ]
    return status


@app.get("/api/traces")
def recent_traces(request: Request, limit: int = Query(20, ge=1, le=50)):
    require_same_origin(request)
    return {"traces": TRACE_RECORDER.recent(limit)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app_server:app", host="127.0.0.1", port=6605, log_level="info")
