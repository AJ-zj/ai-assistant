"""Token/timestamp signed WeCom and Feishu callbacks with tenant-scoped retrieval."""

import base64
import hashlib
import hmac
import json
import logging
import time
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from auth.security import Identity, service_context
from config.setting import get_env
from db_server.audit_repository import record
from db_server.base import connect_db
from db_server.knowledge_base_repository import get_kb_from_db
from knowledgebase_server.vector_store import search_all_kbs_docs, search_kb_docs

router = APIRouter(prefix="/api/connectors", tags=["Connectors"])
_LOG = logging.getLogger(__name__)
_MAX_AGE_SECONDS = 300
_PLATFORMS = {
    "wecom": ("WECOM", "X-WeCom-Timestamp", "X-WeCom-Nonce", "X-WeCom-Signature"),
    "wechat": ("WECOM", "X-WeCom-Timestamp", "X-WeCom-Nonce", "X-WeCom-Signature"),
    "wechat_work": ("WECOM", "X-WeCom-Timestamp", "X-WeCom-Nonce", "X-WeCom-Signature"),
    "feishu": ("FEISHU", "X-Lark-Request-Timestamp", "X-Lark-Request-Nonce", "X-Lark-Signature"),
    "lark": ("FEISHU", "X-Lark-Request-Timestamp", "X-Lark-Request-Nonce", "X-Lark-Signature"),
}


class WebhookRequest(BaseModel):
    query: str = Field(default="", max_length=500)
    kb_name: str | None = Field(default=None, max_length=50)
    top_k: int = Field(default=3, ge=1, le=10)


def _header(request: Request, names: tuple[str, ...], query_name: str) -> str:
    for name in names:
        value = request.headers.get(name)
        if value:
            return value
    return request.query_params.get(query_name, "")


def _verify(platform: str, body: bytes, request: Request) -> str:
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
        age = abs(time.time() - int(timestamp))
    except ValueError:
        raise HTTPException(401, "Webhook 时间戳无效") from None
    if age > _MAX_AGE_SECONDS:
        raise HTTPException(403, "Webhook 签名已过期")
    message = f"{timestamp}\n{nonce}\n{prefix}\n".encode() + body
    expected = base64.b64encode(hmac.new(token.encode(), message, hashlib.sha256).digest()).decode()
    if not hmac.compare_digest(expected, signature):
        raise HTTPException(403, "Webhook 签名校验失败")
    user_id = get_env(f"{prefix}_WEBHOOK_USER_ID") or "default"
    return user_id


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
    body = await request.body()
    user_id = _verify(platform, body, request)
    try:
        payload = json.loads(body or b"{}")
    except (ValueError, UnicodeDecodeError):
        raise HTTPException(400, "Webhook 请求体不是有效 JSON") from None
    if not isinstance(payload, dict):
        raise HTTPException(400, "Webhook 请求体必须是 JSON 对象")
    candidate = WebhookRequest(**{key: payload[key] for key in WebhookRequest.model_fields if key in payload})
    query = _payload_query(payload, candidate.query)
    prefix = _PLATFORMS[platform][0]
    identity = Identity(user_id, f"webhook-{prefix.lower()}", "user")

    with service_context(identity):
        with connect_db() as db:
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
