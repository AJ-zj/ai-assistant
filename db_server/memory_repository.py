"""SQLite queries used by the long-term memory manager."""

from uuid import uuid4

from auth.security import owner_id
from .audit_repository import record
from .ownership import check_owner

_PUBLIC_COLUMNS = """
    id, category, content, source_session_id, importance, strength, half_life_days,
    recall_count, pinned, last_recalled_at, created_at, updated_at, status
"""
_EDITABLE_FIELDS = (
    "content", "category", "importance", "half_life_days", "pinned", "status", "embedding_blob",
)


def list_items(db, *, active_only: bool = False, include_embeddings: bool = False) -> list:
    columns = "*" if include_embeddings else _PUBLIC_COLUMNS
    status = " AND status = 'active'" if active_only else ""
    return db.execute(
        f"SELECT {columns} FROM user_memories WHERE owner_id = ? {status} ORDER BY updated_at DESC, id",
        (owner_id(),),
    ).fetchall()


def retention_rows(db, *, active_only: bool = False) -> list:
    status = " AND status = 'active'" if active_only else ""
    return db.execute(f"""
        SELECT id, pinned, importance, strength, half_life_days, last_recalled_at, status
        FROM user_memories WHERE owner_id = ? {status}
    """, (owner_id(),)).fetchall()


def get_item(db, memory_id: str):
    check_owner(db, "user_memories", memory_id)
    return db.execute(f"SELECT {_PUBLIC_COLUMNS} FROM user_memories WHERE owner_id = ? AND id = ?",
                      (owner_id(), memory_id)).fetchone()


def create_item(db, *, content, category, source_session_id, importance, half_life_days,
                pinned, embedding_blob, timestamp):
    return db.execute("""
        INSERT INTO user_memories (
            id, category, content, source_session_id, importance, half_life_days,
            pinned, embedding_blob, last_recalled_at, created_at, updated_at, owner_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        RETURNING *
    """, (
        uuid4().hex, category, content, source_session_id, importance, half_life_days,
        pinned, embedding_blob, timestamp, timestamp, timestamp, owner_id(),
    )).fetchone()


def update_item(db, memory_id, timestamp, *, fields=None, reinforce=False, restore=False,
                active_only=False, expected=None):
    fields = fields or {}
    assignments, params = ["updated_at = ?"], [timestamp]
    for field in _EDITABLE_FIELDS:
        if field in fields and (field != "half_life_days" or not reinforce):
            assignments.append(f"{field} = ?")
            params.append(fields[field])
    if reinforce or restore:
        assignments.extend(["last_recalled_at = ?", "status = 'active'"])
        params.append(timestamp)
    if reinforce:
        half_life = "?" if "half_life_days" in fields else "half_life_days"
        if half_life == "?":
            params.append(fields["half_life_days"])
        assignments.extend([
            "recall_count = recall_count + 1",
            f"half_life_days = min(180.0, {half_life} * 1.45)",
            "strength = min(1.5, max(1.0, strength * 1.08))",
        ])
    check_owner(db, "user_memories", memory_id)
    conditions = ["id = ?", "owner_id = ?"]
    params.extend((memory_id, owner_id()))
    if active_only:
        conditions.append("status = 'active'")
    if expected is not None:
        conditions.append("category = ? AND content = ?")
        params.extend(expected)
    return db.execute(f"""
        UPDATE user_memories SET {', '.join(assignments)}
        WHERE {' AND '.join(conditions)} RETURNING *
    """, params).fetchone()


def archive_items(db, ids, timestamp) -> int:
    return db.executemany(
        "UPDATE user_memories SET status = 'archived', updated_at = ? WHERE id = ? AND owner_id = ?",
        ((timestamp, memory_id, owner_id()) for memory_id in ids),
    ).rowcount


def delete_item(db, memory_id: str) -> bool:
    check_owner(db, "user_memories", memory_id)
    deleted = db.execute("DELETE FROM user_memories WHERE id = ? AND owner_id = ?",
                         (memory_id, owner_id())).rowcount > 0
    if deleted:
        record(db, "memory_delete", "memory", memory_id)
    return deleted
