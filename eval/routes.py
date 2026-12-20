"""Expose tenant-scoped offline CI, synthetic benchmark, and ablation reports."""

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from auth.security import owner_id

from .run_eval import run_offline_eval


eval_router = APIRouter(prefix="/api/eval", tags=["评测"])
_DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
_ABLATION_FILES = {
    "offline": _DOCS_DIR / "ablation_offline.json",
    "live_qwen3_8b": _DOCS_DIR / "ablation_live_qwen3_8b.json",
}


def _load_ablation_summary(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return {
        "dataset": data.get("dataset"),
        "case_count": data.get("case_count"),
        "categories": data.get("categories") or {},
        "conditions": data.get("conditions") or {},
        "summary": data.get("summary") or {},
    }


@eval_router.post("/run")
async def run_eval(request: Request) -> dict:
    report = await run_in_threadpool(run_offline_eval)
    summaries = getattr(request.app.state, "offline_eval_summary", None)
    if summaries is None:
        request.app.state.offline_eval_summary = summaries = {}
    summaries[owner_id()] = report
    return report


@eval_router.get("/summary")
def eval_summary(request: Request, allow_empty: bool = False):
    report = (getattr(request.app.state, "offline_eval_summary", None) or {}).get(owner_id())
    if report is None:
        if allow_empty:
            return Response(status_code=204)
        raise HTTPException(status_code=404, detail="暂无离线评测报告")
    return report


@eval_router.get("/ablation")
def ablation_summary() -> dict:
    return {key: _load_ablation_summary(path) for key, path in _ABLATION_FILES.items()}
