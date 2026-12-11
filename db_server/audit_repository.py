"""Audit rows contain identifiers and outcomes only. Operation payloads are never accepted."""

from auth.security import client_ip, current_identity
from .base import TIMESTAMP, connect_db


# Set by chat handlers once _turn_events owns the turn's final audit row, so
# middleware failure auditing does not write a second row for the same request.
TURN_AUDITED_SCOPE_KEY = "sterlet.turn_audited"

# Route templates avoid copying user-provided paths, queries or request bodies into failure logs.
_AUDITED_ROUTES = {
    ("POST", "/knowledgebase/create_kb"): ("create_kb", "knowledge_base"),
    ("DELETE", "/knowledgebase/delete_kb"): ("delete_kb", "knowledge_base"),
    ("POST", "/knowledgebase/upload_docs"): ("upload_docs", "document"),
    ("POST", "/knowledgebase/delete_docs"): ("delete_docs", "document"),
    ("POST", "/knowledgebase/{kb_name}/rebuild"): ("rebuild_kb", "knowledge_base"),
    ("POST", "/knowledgebase/search_kb"): ("search_kb", "knowledge_base"),
    ("POST", "/knowledgebase/search_all_kbs"): ("search_kb", "knowledge_base"),
    ("PATCH", "/knowledgebase/{kb_name}/docs/{filename}/acl"): ("acl_update", "document"),
    ("DELETE", "/chat/sessions/{session_id}"): ("session_delete", "session"),
    ("POST", "/chat/agent_chat"): ("chat_turn", "session"),
    ("POST", "/chat/approve"): ("chat_approve", "session"),
    ("DELETE", "/api/memory/items/{memory_id}"): ("memory_delete", "memory"),
    ("DELETE", "/api/mcp/servers/{name}"): ("mcp_delete", "mcp_server"),
    ("POST", "/api/auth/api_keys"): ("api_key_create", "api_key"),
    ("DELETE", "/api/auth/api_keys/{key_id}"): ("api_key_revoke", "api_key"),
}


def record_failed_route(method, route, scope=None):
    # A chat turn that entered _turn_events already owns its final audit row.
    if scope is not None and scope.get(TURN_AUDITED_SCOPE_KEY):
        return
    operation = _AUDITED_ROUTES.get((method, route))
    if operation:
        with connect_db() as db:
            record(db, *operation, status="failure")


def record(db, action, resource_type, resource_id=None, status="success", *, actor=None):
    identity = current_identity()
    if actor is None and identity:
        actor = identity.user_id
    db.execute(
        f"""INSERT INTO audit_logs(user_id,action,resource_type,resource_id,status,client_ip,created_at)
            VALUES (?,?,?,?,?,?,{TIMESTAMP})""",
        (actor, action, resource_type, resource_id, status, client_ip.get()),
    )
