"""Ownership checks shared by repositories with globally unique resource IDs."""

from hashlib import sha256
from pathlib import Path

from fastapi import HTTPException

from auth.security import owner_id


_ID_COLUMNS = {
    "chat_sessions": "session_id",
    "mcp_servers": "name",
    "user_memories": "id",
}


def check_owner(db, table: str, identifier: str) -> None:
    column = _ID_COLUMNS[table]
    row = db.execute(f"SELECT owner_id FROM {table} WHERE {column} = ?", (identifier,)).fetchone()
    if row is not None and row["owner_id"] != owner_id():
        raise HTTPException(403, "无权访问此资源")


def owner_file(path: Path) -> Path:
    """Keep the bootstrap owner's historical files at their configured locations."""
    owner = owner_id()
    if owner == "default":
        return path
    suffix = sha256(owner.encode("utf-8")).hexdigest()
    return path.with_name(f"{path.name}.{suffix}")
