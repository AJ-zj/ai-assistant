from sqlite3 import Connection

from .base import TIMESTAMP


_KB_STATS = """SELECT kb.*, COUNT(d.id) AS doc_count,
    COALESCE(SUM(d.chunk_count), 0) AS chunk_count
    FROM knowledge_base AS kb LEFT JOIN kb_documents AS d ON d.kb_name = kb.kb_name"""


def add_kb_to_db(session: Connection, kb_name: str, kb_info: str) -> None:
    if not kb_name or not kb_name.strip() or len(kb_name) > 50:
        raise ValueError("知识库名称需要包含 1 至 50 个字符")
    session.execute(
        f"""INSERT INTO knowledge_base (kb_name, kb_info, created_at, updated_at)
        VALUES (?, ?, {TIMESTAMP}, {TIMESTAMP})
        ON CONFLICT(kb_name) DO UPDATE SET kb_info=excluded.kb_info, updated_at=excluded.updated_at""",
        (kb_name, kb_info),
    )


def del_kb_from_db(session: Connection, kb_name: str) -> bool:
    return session.execute("DELETE FROM knowledge_base WHERE kb_name = ?", (kb_name,)).rowcount > 0


def list_kb_from_db(session: Connection) -> list[dict]:
    return [dict(row) for row in session.execute(f"{_KB_STATS} GROUP BY kb.id ORDER BY kb.id")]


def get_kb_from_db(session: Connection, kb_name: str) -> dict | None:
    row = session.execute(f"{_KB_STATS} WHERE kb.kb_name = ? GROUP BY kb.id", (kb_name,)).fetchone()
    return dict(row) if row else None


def list_kb_documents(session: Connection, kb_name: str) -> list[dict]:
    rows = session.execute("SELECT * FROM kb_documents WHERE kb_name = ? ORDER BY filename", (kb_name,))
    return [dict(row) for row in rows]


def get_kb_document(session: Connection, kb_name: str, filename: str) -> dict | None:
    row = session.execute(
        "SELECT * FROM kb_documents WHERE kb_name = ? AND filename = ?", (kb_name, filename)
    ).fetchone()
    return dict(row) if row else None


def upsert_kb_document(
    session: Connection, kb_name: str, filename: str, *, file_size: int, file_hash: str,
    chunk_count: int, chunk_size: int, overlap: int, status: str = "ready",
) -> None:
    session.execute(
        """INSERT INTO kb_documents
            (kb_name, filename, file_size, file_hash, chunk_count, chunk_size, overlap, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (kb_name, filename) DO UPDATE SET
            file_size=excluded.file_size, file_hash=excluded.file_hash, chunk_count=excluded.chunk_count,
            chunk_size=excluded.chunk_size, overlap=excluded.overlap, status=excluded.status""",
        (kb_name, filename, file_size, file_hash, chunk_count, chunk_size, overlap, status),
    )
    session.execute(f"UPDATE knowledge_base SET updated_at = {TIMESTAMP} WHERE kb_name = ?", (kb_name,))


def delete_kb_document(session: Connection, kb_name: str, filename: str) -> bool:
    deleted = session.execute(
        "DELETE FROM kb_documents WHERE kb_name = ? AND filename = ?", (kb_name, filename)
    ).rowcount > 0
    if deleted:
        session.execute(f"UPDATE knowledge_base SET updated_at = {TIMESTAMP} WHERE kb_name = ?", (kb_name,))
    return deleted
