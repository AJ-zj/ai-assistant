"""Expose tenant-scoped offline CI and synthetic benchmark reports."""

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from auth.security import owner_id

from .run_eval import run_offline_eval


eval_router = APIRouter(prefix="/api/eval", tags=["评测"])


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
