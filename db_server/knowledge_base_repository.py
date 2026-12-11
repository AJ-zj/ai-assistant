"""Tenant-scoped metadata for knowledge bases and document access."""
import json
from sqlite3 import Connection

from auth.security import owner_id
from config.kb_scope import NO_KB_SCOPE, normalize_kb_scope
from .base import TIMESTAMP, connect_db


# Malformed historical ACLs deny access. Bind the viewer ID separately from the owner.
READABLE_DOCUMENT = """CASE WHEN json_valid(d.allowed_users_json) THEN
    json_type(d.allowed_users_json) = 'array' AND
    (json_array_length(d.allowed_users_json) = 0 OR EXISTS
        (SELECT 1 FROM json_each(d.allowed_users_json) WHERE type = 'text' AND value = ?))
    ELSE 0 END"""

_KB_STATS = f"""SELECT kb.*, COUNT(d.id) AS doc_count,
    COALESCE(SUM(d.chunk_count), 0) AS chunk_count
    FROM knowledge_base AS kb LEFT JOIN kb_documents AS d
    ON d.owner_id = kb.owner_id AND d.kb_name = kb.kb_name AND {READABLE_DOCUMENT}
    WHERE kb.owner_id = ?"""


def add_kb_to_db(session: Connection, kb_name: str, kb_info: str) -> None:
    if not kb_name or not kb_name.strip() or len(kb_name) > 50:
        raise ValueError("知识库名称需要包含 1 至 50 个字符")
    session.execute(
        f"""INSERT INTO knowledge_base (owner_id, kb_name, kb_info, created_at, updated_at)
        VALUES (?, ?, ?, {TIMESTAMP}, {TIMESTAMP})
        ON CONFLICT(owner_id, kb_name) DO UPDATE SET kb_info=excluded.kb_info, updated_at=excluded.updated_at""",
        (owner_id(), kb_name, kb_info),
    )


def del_kb_from_db(session: Connection, kb_name: str) -> bool:
    return session.execute(
        "DELETE FROM knowledge_base WHERE owner_id = ? AND kb_name = ?", (owner_id(), kb_name)
    ).rowcount > 0


def list_kb_from_db(session: Connection) -> list[dict]:
    return [dict(row) for row in session.execute(
        f"{_KB_STATS} GROUP BY kb.id ORDER BY kb.id", (owner_id(), owner_id())
    )]


def kb_catalog_for_scope(scope: list[str]) -> list[dict]:
    names = normalize_kb_scope(scope)
    if names == [NO_KB_SCOPE]:
        return []
    with connect_db() as db:
        return [
            {field: kb[field] for field in ("kb_name", "kb_info", "doc_count")}
            for kb in list_kb_from_db(db) if names == ["all"] or kb["kb_name"] in names
        ]


def get_kb_from_db(session: Connection, kb_name: str) -> dict | None:
    row = session.execute(
        f"{_KB_STATS} AND kb.kb_name = ? GROUP BY kb.id", (owner_id(), owner_id(), kb_name)
    ).fetchone()
    return dict(row) if row else None


def list_kb_documents(session: Connection, kb_name: str) -> list[dict]:
    rows = session.execute(
        f"""SELECT d.* FROM kb_documents d WHERE owner_id = ? AND kb_name = ?
            AND {READABLE_DOCUMENT} ORDER BY filename""", (owner_id(), kb_name, owner_id())
    )
    return [dict(row) for row in rows]


def get_kb_document(session: Connection, kb_name: str, filename: str) -> dict | None:
    row = session.execute(
        f"""SELECT d.*, {READABLE_DOCUMENT} AS readable FROM kb_documents d
            WHERE owner_id = ? AND kb_name = ? AND filename = ?""",
        (owner_id(), owner_id(), kb_name, filename),
    ).fetchone()
    return dict(row) if row else None


def set_document_acl(session: Connection, kb_name: str, filename: str, allowed_users: list[str]) -> bool:
    return session.execute(
        "UPDATE kb_documents SET allowed_users_json=? WHERE owner_id=? AND kb_name=? AND filename=?",
        (json.dumps(list(dict.fromkeys(allowed_users))), owner_id(), kb_name, filename),
    ).rowcount > 0


def upsert_kb_document(
    session: Connection, kb_name: str, filename: str, *, file_size: int, file_hash: str,
    chunk_count: int, chunk_size: int, overlap: int, status: str = "ready",
) -> None:
    session.execute(
        """INSERT INTO kb_documents
            (owner_id, kb_name, filename, file_size, file_hash, chunk_count, chunk_size, overlap, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (owner_id, kb_name, filename) DO UPDATE SET
            file_size=excluded.file_size, file_hash=excluded.file_hash, chunk_count=excluded.chunk_count,
            chunk_size=excluded.chunk_size, overlap=excluded.overlap, status=excluded.status""",
        (owner_id(), kb_name, filename, file_size, file_hash, chunk_count, chunk_size, overlap, status),
    )
    session.execute(
        f"UPDATE knowledge_base SET updated_at = {TIMESTAMP} WHERE owner_id = ? AND kb_name = ?",
        (owner_id(), kb_name),
    )


def delete_kb_document(session: Connection, kb_name: str, filename: str) -> bool:
    deleted = session.execute(
        "DELETE FROM kb_documents WHERE owner_id = ? AND kb_name = ? AND filename = ?",
        (owner_id(), kb_name, filename),
    ).rowcount > 0
    if deleted:
        session.execute(
            f"UPDATE knowledge_base SET updated_at = {TIMESTAMP} WHERE owner_id = ? AND kb_name = ?",
            (owner_id(), kb_name),
        )
    return deleted
