"""SQLite-backed conversations, including their evidence and tool results."""

import json
from uuid import uuid4

from auth.security import owner_id
from config.kb_scope import normalize_kb_scope
from .audit_repository import record
from .base import TIMESTAMP, connect_db
from .ownership import check_owner


DEFAULT_TITLE = "新会话"


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _scope(kb_scope: list[str] | None) -> str:
    return _json(normalize_kb_scope(kb_scope))


def _session(row) -> dict | None:
    if row is None:
        return None
    session = dict(row)
    session["kb_scope"] = normalize_kb_scope(json.loads(session["kb_scope"]))
    return session


def _message(row) -> dict | None:
    if row is None:
        return None
    message = dict(row)
    for field in ("steps", "citations", "media"):
        message[field] = json.loads(message.pop(field + "_json"))
    message["telemetry"] = json.loads(message.pop("telemetry_json"))
    message.pop("turn_id", None)
    return message


def _find_session(db, session_id: str) -> dict | None:
    check_owner(db, "chat_sessions", session_id)
    return _session(db.execute(
        "SELECT * FROM chat_sessions WHERE session_id = ? AND owner_id = ?", (session_id, owner_id()),
    ).fetchone())


def _touch_session(db, session_id: str) -> None:
    db.execute(f"UPDATE chat_sessions SET updated_at = {TIMESTAMP} WHERE session_id = ?", (session_id,))


def _title_from_query(query: str) -> str:
    text = " ".join(query.split())
    return (text[:29] + "…" if len(text) > 30 else text) or DEFAULT_TITLE


def _set_first_title(db, session_id: str, query: str) -> None:
    db.execute(
        """UPDATE chat_sessions SET title = ? WHERE session_id = ? AND title = ?
        AND NOT EXISTS (SELECT 1 FROM chat_messages WHERE session_id = ? AND role = 'user')""",
        (_title_from_query(query), session_id, DEFAULT_TITLE, session_id),
    )


def ensure_session(session_id=None, kb_scope=None, title=None) -> dict:
    session_id = session_id or uuid4().hex
    with connect_db() as db:
        db.execute(
            """INSERT INTO chat_sessions (session_id, title, kb_scope, owner_id) VALUES (?, ?, ?, ?)
            ON CONFLICT(session_id) DO NOTHING""",
            (session_id, title or DEFAULT_TITLE, _scope(kb_scope), owner_id()),
        )
        return _find_session(db, session_id)


def create_session(title=None, kb_scope=None) -> dict:
    return ensure_session(title=title, kb_scope=kb_scope)


def prepare_turn(session_id: str | None, query: str, kb_scope=None) -> dict:
    session_id = session_id or uuid4().hex
    with connect_db() as db:
        db.execute(
            """INSERT INTO chat_sessions (session_id, title, kb_scope, owner_id) VALUES (?, ?, ?, ?)
            ON CONFLICT(session_id) DO NOTHING""",
            (session_id, _title_from_query(query), _scope(kb_scope), owner_id()),
        )
        check_owner(db, "chat_sessions", session_id)
        _set_first_title(db, session_id, query)
        if kb_scope is not None:
            db.execute("UPDATE chat_sessions SET kb_scope = ? WHERE session_id = ?", (_scope(kb_scope), session_id))
        _touch_session(db, session_id)
        return _find_session(db, session_id)


def list_sessions(limit: int = 100, offset: int = 0) -> list[dict]:
    with connect_db() as db:
        rows = db.execute(
            """SELECT * FROM chat_sessions WHERE owner_id = ?
            ORDER BY updated_at DESC, rowid DESC LIMIT ? OFFSET ?""",
            (owner_id(), limit, offset),
        )
        return [_session(row) for row in rows]


def get_session(session_id: str) -> dict | None:
    with connect_db() as db:
        return _find_session(db, session_id)


def update_session(session_id: str, *, title=None, kb_scope=None) -> dict | None:
    with connect_db() as db:
        if title is not None or kb_scope is not None:
            db.execute(
                f"""UPDATE chat_sessions SET title = COALESCE(?, title), kb_scope = COALESCE(?, kb_scope),
                updated_at = {TIMESTAMP} WHERE session_id = ? AND owner_id = ?""",
                (title, _scope(kb_scope) if kb_scope is not None else None, session_id, owner_id()),
            )
        return _find_session(db, session_id)


def delete_session(session_id: str) -> bool:
    with connect_db() as db:
        db.execute("BEGIN IMMEDIATE")
        check_owner(db, "chat_sessions", session_id)
        deleted = db.execute("DELETE FROM chat_sessions WHERE session_id = ? AND owner_id = ?",
                             (session_id, owner_id())).rowcount > 0
        if deleted:
            record(db, "session_delete", "session", session_id)
        return deleted


def list_messages(session_id: str, limit=None, offset: int = 0, *, recent: bool = False) -> list[dict]:
    order = "DESC" if recent else "ASC"
    with connect_db() as db:
        db.execute("BEGIN")
        check_owner(db, "chat_sessions", session_id)
        rows = db.execute(
            f"SELECT * FROM chat_messages WHERE session_id = ? ORDER BY id {order} LIMIT ? OFFSET ?",
            (session_id, -1 if limit is None else limit, offset),
        ).fetchall()
    return [_message(row) for row in (reversed(rows) if recent else rows)]


def _insert_message(db, session_id, role, content, steps, citations, media, latency_ms,
                    telemetry=None, turn_id=None) -> dict:
    row = db.execute(
        """INSERT INTO chat_messages
        (session_id, role, content, steps_json, citations_json, media_json, latency_ms, telemetry_json, turn_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING *""",
        (session_id, role, content, _json(steps or []), _json(citations or []), _json(media or []),
         latency_ms, _json(telemetry or {}), turn_id),
    ).fetchone()
    return _message(row)


def add_message(session_id: str, role: str, content: str, *, steps=None, citations=None,
                media=None, latency_ms=None) -> dict | None:
    with connect_db() as db:
        db.execute("BEGIN IMMEDIATE")
        if _find_session(db, session_id) is None:
            return None
        if role == "user":
            _set_first_title(db, session_id, content)
        message = _insert_message(db, session_id, role, content, steps, citations, media, latency_ms)
        _touch_session(db, session_id)
        return message


def append_turn(session_id: str, query: str, answer: str, *, steps=None, citations=None,
                media=None, latency_ms=None, telemetry=None, turn_id=None) -> dict | None:
    with connect_db() as db:
        db.execute("BEGIN IMMEDIATE")
        if _find_session(db, session_id) is None:
            return None
        if turn_id is not None:
            row = db.execute(
                "SELECT * FROM chat_messages WHERE session_id = ? AND turn_id = ? AND role = 'assistant'",
                (session_id, turn_id),
            ).fetchone()
            if row is not None:
                return _message(row)
        _set_first_title(db, session_id, query)
        _insert_message(db, session_id, "user", query, None, None, None, None, turn_id=turn_id)
        reply = _insert_message(db, session_id, "assistant", answer, steps, citations, media, latency_ms,
                                telemetry=telemetry, turn_id=turn_id)
        _touch_session(db, session_id)
        return reply


def get_message(session_id: str, message_id: int) -> dict | None:
    with connect_db() as db:
        db.execute("BEGIN")
        check_owner(db, "chat_sessions", session_id)
        return _message(db.execute(
            "SELECT * FROM chat_messages WHERE session_id = ? AND id = ?", (session_id, message_id)
        ).fetchone())


def update_message(session_id: str, message_id: int, *, content=None, steps=None,
                   citations=None, media=None, latency_ms=None) -> dict | None:
    with connect_db() as db:
        db.execute("BEGIN IMMEDIATE")
        check_owner(db, "chat_sessions", session_id)
        row = db.execute(
            """UPDATE chat_messages SET content = COALESCE(?, content), steps_json = COALESCE(?, steps_json),
                citations_json = COALESCE(?, citations_json), media_json = COALESCE(?, media_json),
                latency_ms = COALESCE(?, latency_ms) WHERE session_id = ? AND id = ? RETURNING *""",
            (content, _json(steps) if steps is not None else None,
             _json(citations) if citations is not None else None, _json(media) if media is not None else None,
             latency_ms, session_id, message_id),
        ).fetchone()
        if row is not None:
            _touch_session(db, session_id)
        return _message(row)


def delete_message(session_id: str, message_id: int) -> bool:
    with connect_db() as db:
        db.execute("BEGIN IMMEDIATE")
        check_owner(db, "chat_sessions", session_id)
        deleted = db.execute(
            "DELETE FROM chat_messages WHERE session_id = ? AND id = ?", (session_id, message_id)
        ).rowcount > 0
        if deleted:
            _touch_session(db, session_id)
        return deleted
