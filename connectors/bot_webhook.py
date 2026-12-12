"""Token/timestamp signed WeCom and Feishu callbacks with tenant-scoped retrieval."""

import base64
import hashlib
import hmac
import json
import logging
import time
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from auth.security import Identity, service_context
from config.setting import get_env
from db_server.audit_repository import record
from db_server.base import connect_db
from db_server.knowledge_base_repository import get_kb_from_db
from knowledgebase_server.loader.load import validate_path_component
from knowledgebase_server.vector_store import search_all_kbs_docs, search_kb_docs

router = APIRouter(prefix="/api/connectors", tags=["Connectors"])
_LOG = logging.getLogger(__name__)
_MAX_AGE_SECONDS = 300
_MAX_BODY_BYTES = 1024 * 1024
_MAX_QUERY_LENGTH = 500
_PLATFORMS = {
    "wecom": ("WECOM", "X-WeCom-Timestamp", "X-WeCom-Nonce", "X-WeCom-Signature"),
    "wechat": ("WECOM", "X-WeCom-Timestamp", "X-WeCom-Nonce", "X-WeCom-Signature"),
    "wechat_work": ("WECOM", "X-WeCom-Timestamp", "X-WeCom-Nonce", "X-WeCom-Signature"),
    "feishu": ("FEISHU", "X-Lark-Request-Timestamp", "X-Lark-Request-Nonce", "X-Lark-Signature"),
    "lark": ("FEISHU", "X-Lark-Request-Timestamp", "X-Lark-Request-Nonce", "X-Lark-Signature"),
}


class WebhookRequest(BaseModel):
    query: str = Field(default="", max_length=_MAX_QUERY_LENGTH)
    kb_name: str | None = Field(default=None, max_length=50)
    top_k: int = Field(default=3, ge=1, le=10)


def _header(request: Request, names: tuple[str, ...], query_name: str) -> str:
    for name in names:
        value = request.headers.get(name)
        if value:
            return value
    return request.query_params.get(query_name, "")


def _verify(platform: str, body: bytes, request: Request) -> tuple[str, str, int]:
    prefix, timestamp_header, nonce_header, signature_header = _PLATFORMS[platform]
    token = get_env(f"{prefix}_WEBHOOK_TOKEN")
    if not token:
        # A callback without a configured secret can never be trusted.
        raise HTTPException(401, "Webhook 签名密钥未配置")
    timestamp = _header(request, (timestamp_header,), "timestamp")
    nonce = _header(request, (nonce_header,), "nonce")
    signature = _header(request, (signature_header,), "msg_signature")
    if not (timestamp and nonce and signature):
        raise HTTPException(401, "缺少 Webhook 签名参数")
    try:
        signed_at = int(timestamp)
        age = abs(time.time() - signed_at)
    except (ValueError, OverflowError):
        raise HTTPException(401, "Webhook 时间戳无效") from None
    if age > _MAX_AGE_SECONDS:
        raise HTTPException(403, "Webhook 签名已过期")
    message = f"{timestamp}\n{nonce}\n{prefix}\n".encode() + body
    expected = base64.b64encode(hmac.new(token.encode(), message, hashlib.sha256).digest()).decode()
    if not signature.isascii() or not hmac.compare_digest(expected, signature):
        raise HTTPException(403, "Webhook 签名校验失败")
    user_id = get_env(f"{prefix}_WEBHOOK_USER_ID") or "default"
    return user_id, hashlib.sha256(signature.encode()).hexdigest(), signed_at + _MAX_AGE_SECONDS


def _claim_callback(db, fingerprint: str, expires_at: int) -> None:
    # Share the replay window across workers and platform aliases. Store no credentials.
    db.execute("""CREATE TABLE IF NOT EXISTS webhook_receipts (
        fingerprint TEXT PRIMARY KEY, expires_at INTEGER NOT NULL
    )""")
    db.execute("DELETE FROM webhook_receipts WHERE expires_at < ?", (time.time(),))
    inserted = db.execute("INSERT OR IGNORE INTO webhook_receipts VALUES (?, ?)", (fingerprint, expires_at))
    if not inserted.rowcount:
        raise HTTPException(403, "Webhook 请求已处理")


def _payload_query(payload: dict, explicit: str) -> str:
    query = explicit.strip()
    for key in ("query", "question", "content", "text"):
        if query:
            break
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            query = value.strip()
        elif isinstance(value, dict) and isinstance(value.get("text"), str):
            query = value["text"].strip()
    if not query:
        raise HTTPException(400, "缺少检索问题")
    return query


def _owned_kb_name(db, name: str | None) -> str | None:
    if name is None:
        return None
    if get_kb_from_db(db, name) is not None:
        return name
    if db.execute(
        "SELECT 1 FROM knowledge_base WHERE kb_name=? AND owner_id<>?",
        (name, _service_owner()),
    ).fetchone():
        raise HTTPException(403, "无权访问该知识库")
    return name


def _service_owner() -> str:
    from auth.security import owner_id

    return owner_id()


@router.post("/webhook/{platform}")
async def webhook(platform: str, request: Request):
    platform = platform.lower()
    if platform not in _PLATFORMS:
        raise HTTPException(404, "不支持的机器人平台")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _MAX_BODY_BYTES:
            raise HTTPException(413, "Webhook 请求体过大")
        body.extend(chunk)
    user_id, fingerprint, expires_at = _verify(platform, bytes(body), request)
    try:
        payload = json.loads(body or b"{}")
    except (ValueError, RecursionError):
        raise HTTPException(400, "Webhook 请求体不是有效 JSON") from None
    if not isinstance(payload, dict):
        raise HTTPException(400, "Webhook 请求体必须是 JSON 对象")
    try:
        candidate = WebhookRequest.model_validate(payload)
        if candidate.kb_name is not None:
            validate_path_component(candidate.kb_name)
        query = _payload_query(payload, candidate.query)
        if len(query) > _MAX_QUERY_LENGTH:
            raise ValueError
    except ValueError:
        raise HTTPException(422, "Webhook 请求参数无效") from None
    return await run_in_threadpool(_retrieve, platform, user_id, candidate, query, fingerprint, expires_at)


def _retrieve(platform: str, user_id: str, candidate: WebhookRequest, query: str, fingerprint: str, expires_at: int):
    prefix = _PLATFORMS[platform][0]
    identity = Identity(user_id, f"webhook-{prefix.lower()}", "user")

    with service_context(identity):
        with connect_db() as db:
            _claim_callback(db, fingerprint, expires_at)
            kb_name = _owned_kb_name(db, candidate.kb_name)
            record(db, "webhook_query", "knowledge_base", kb_name)
        if kb_name is None:
            hits = search_all_kbs_docs(query, k=candidate.top_k, online_rerank=False)
        else:
            hits = search_kb_docs(kb_name, query, k=candidate.top_k, online_rerank=False)
        sources = [{
            "index": index,
            "source": hit["sources"],
            "kb_name": hit["kb_name"],
            "page": hit.get("page"),
            "snippet": hit["page_contents"][:500],
        } for index, hit in enumerate(hits, start=1)]
        lines = [f"[{item['index']}] {item['source']}（知识库：{item['kb_name']}）{item['snippet']}" for item in sources]
        content = "\n".join([
            "根据授权知识库的检索结果：",
            *(lines or ["未在授权知识库中找到相关内容。"]),
        ])
        return {
            "platform": platform,
            "msgtype": "text",
            "text": {"content": content},
            "sources": sources,
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
        }
