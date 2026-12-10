"""SQLite connections and migrations for knowledge bases, conversations, MCP and memories."""

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Lock

from config.setting import DB_PATH


TIMESTAMP = "strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
_schema_lock = Lock()
_schema = (
    f"""CREATE TABLE IF NOT EXISTS knowledge_base (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        kb_name TEXT NOT NULL,
        kb_info TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL DEFAULT ({TIMESTAMP}),
        updated_at TEXT NOT NULL DEFAULT ({TIMESTAMP})
    )""",
    f"""CREATE TABLE IF NOT EXISTS kb_documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        kb_name TEXT NOT NULL REFERENCES knowledge_base(kb_name) ON DELETE CASCADE,
        filename TEXT NOT NULL,
        file_size INTEGER NOT NULL,
        file_hash TEXT NOT NULL,
        chunk_count INTEGER NOT NULL,
        chunk_size INTEGER NOT NULL,
        overlap INTEGER NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT ({TIMESTAMP}),
        UNIQUE (kb_name, filename)
    )""",
    f"""CREATE TABLE IF NOT EXISTS chat_sessions (
        session_id TEXT PRIMARY KEY NOT NULL,
        title TEXT NOT NULL,
        kb_scope TEXT NOT NULL DEFAULT '["all"]',
        created_at TEXT NOT NULL DEFAULT ({TIMESTAMP}),
        updated_at TEXT NOT NULL DEFAULT ({TIMESTAMP})
    )""",
    f"""CREATE TABLE IF NOT EXISTS chat_messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
        role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
        content TEXT NOT NULL,
        steps_json TEXT NOT NULL DEFAULT '[]',
        citations_json TEXT NOT NULL DEFAULT '[]',
        media_json TEXT NOT NULL DEFAULT '[]',
        latency_ms INTEGER,
        created_at TEXT NOT NULL DEFAULT ({TIMESTAMP})
    )""",
    "CREATE INDEX IF NOT EXISTS chat_messages_session ON chat_messages(session_id, id)",
    "CREATE INDEX IF NOT EXISTS chat_sessions_updated ON chat_sessions(updated_at DESC)",
)

_mcp_schema = f"""CREATE TABLE IF NOT EXISTS mcp_servers (
    name TEXT PRIMARY KEY NOT NULL,
    transport TEXT NOT NULL CHECK (transport IN ('stdio', 'streamable_http', 'sse')),
    command TEXT,
    args_json TEXT NOT NULL DEFAULT '[]',
    env_json TEXT NOT NULL DEFAULT '{{}}',
    url TEXT,
    enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    approval_policy TEXT NOT NULL DEFAULT 'auto' CHECK (approval_policy IN ('auto', 'ask', 'deny')),
    status TEXT NOT NULL DEFAULT 'unverified',
    last_error TEXT,
    tools_json TEXT NOT NULL DEFAULT '[]',
    last_synced_at TEXT,
    created_at TEXT NOT NULL DEFAULT ({TIMESTAMP}),
    updated_at TEXT NOT NULL DEFAULT ({TIMESTAMP}),
    config_version TEXT NOT NULL
)"""

_memory_schema = f"""CREATE TABLE IF NOT EXISTS user_memories (
    id TEXT PRIMARY KEY NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('preference', 'fact', 'project', 'constraint', 'episodic')),
    content TEXT NOT NULL,
    source_session_id TEXT,
    importance REAL NOT NULL DEFAULT 0.6 CHECK (importance BETWEEN 0.1 AND 1.0),
    strength REAL NOT NULL DEFAULT 1.0 CHECK (strength > 0),
    half_life_days REAL NOT NULL DEFAULT 7.0 CHECK (half_life_days > 0),
    recall_count INTEGER NOT NULL DEFAULT 0 CHECK (recall_count >= 0),
    pinned INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0, 1)),
    embedding_blob BLOB,
    last_recalled_at TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT ({TIMESTAMP}),
    updated_at TEXT NOT NULL DEFAULT ({TIMESTAMP}),
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'archived'))
)"""


def _migrate_phase_one(db: sqlite3.Connection) -> None:
    db.execute(_schema[0])
    columns = {row["name"] for row in db.execute("PRAGMA table_info(knowledge_base)")}
    for column in ("created_at", "updated_at"):
        if column not in columns:
            db.execute(f"ALTER TABLE knowledge_base ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
            db.execute(f"UPDATE knowledge_base SET {column} = {TIMESTAMP} WHERE {column} = ''")

    # The old ORM used the first matching row and allowed duplicate names.
    db.execute("DELETE FROM knowledge_base WHERE id NOT IN (SELECT MIN(id) FROM knowledge_base GROUP BY kb_name)")
    db.execute("CREATE UNIQUE INDEX IF NOT EXISTS knowledge_base_name ON knowledge_base(kb_name)")
    for statement in _schema[1:]:
        db.execute(statement)


def _migrate_harness(db: sqlite3.Connection) -> None:
    columns = {row["name"] for row in db.execute("PRAGMA table_info(chat_messages)")}
    if "telemetry_json" not in columns:
        db.execute("ALTER TABLE chat_messages ADD COLUMN telemetry_json TEXT NOT NULL DEFAULT '{}'")
    if "turn_id" not in columns:
        db.execute("ALTER TABLE chat_messages ADD COLUMN turn_id TEXT")
    db.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS chat_messages_turn "
        "ON chat_messages(session_id, turn_id, role) WHERE turn_id IS NOT NULL"
    )
    db.execute(_mcp_schema)


def _migrate_auth(db: sqlite3.Connection) -> None:
    # Rebuild both sides of the old single-column foreign key in one transaction.
    db.execute("ALTER TABLE kb_documents RENAME TO kb_documents_v3")
    db.execute("ALTER TABLE knowledge_base RENAME TO knowledge_base_v3")
    db.execute(f"""CREATE TABLE knowledge_base (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        owner_id TEXT NOT NULL DEFAULT 'default',
        kb_name TEXT NOT NULL,
        kb_info TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL DEFAULT ({TIMESTAMP}),
        updated_at TEXT NOT NULL DEFAULT ({TIMESTAMP}),
        UNIQUE(owner_id, kb_name)
    )""")
    db.execute(f"""CREATE TABLE kb_documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        owner_id TEXT NOT NULL DEFAULT 'default',
        kb_name TEXT NOT NULL,
        filename TEXT NOT NULL,
        file_size INTEGER NOT NULL,
        file_hash TEXT NOT NULL,
        chunk_count INTEGER NOT NULL,
        chunk_size INTEGER NOT NULL,
        overlap INTEGER NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT ({TIMESTAMP}),
        allowed_users_json TEXT NOT NULL DEFAULT '[]',
        FOREIGN KEY(owner_id, kb_name) REFERENCES knowledge_base(owner_id, kb_name) ON DELETE CASCADE,
        UNIQUE(owner_id, kb_name, filename)
    )""")
    for table, columns in (
        ("knowledge_base", "id,kb_name,kb_info,created_at,updated_at"),
        ("kb_documents", "id,kb_name,filename,file_size,file_hash,chunk_count,chunk_size,overlap,status,created_at"),
    ):
        db.execute(f"INSERT INTO {table} ({columns}) SELECT {columns} FROM {table}_v3")
    db.execute("DROP TABLE kb_documents_v3")
    db.execute("DROP TABLE knowledge_base_v3")
    for table in ("chat_sessions", "user_memories", "mcp_servers"):
        db.execute(f"ALTER TABLE {table} ADD COLUMN owner_id TEXT NOT NULL DEFAULT 'default'")
        db.execute(f"CREATE INDEX {table}_owner ON {table}(owner_id)")
    for statement in (
        """CREATE TABLE users (
            user_id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user' CHECK(role IN ('admin','user')),
            disabled INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL)""",
        """CREATE TABLE invite_codes (
            code_hash TEXT PRIMARY KEY, created_by TEXT NOT NULL, used_by TEXT,
            expires_at TEXT, created_at TEXT NOT NULL)""",
        """CREATE TABLE api_keys (
            id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
            name TEXT NOT NULL, key_prefix TEXT NOT NULL, key_hash TEXT UNIQUE NOT NULL,
            revoked INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, last_used_at TEXT)""",
        """CREATE TABLE revoked_tokens (
            jti TEXT PRIMARY KEY, expires_at TEXT NOT NULL, revoked_at TEXT NOT NULL)""",
        """CREATE TABLE audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, action TEXT NOT NULL, resource_type TEXT NOT NULL,
            resource_id TEXT, status TEXT NOT NULL, client_ip TEXT, detail_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL)""",
        "CREATE INDEX audit_logs_user_action ON audit_logs(user_id, action, id)",
        """CREATE TABLE media_files (
            filename TEXT PRIMARY KEY, owner_id TEXT NOT NULL, session_id TEXT, created_at TEXT NOT NULL)""",
        """CREATE TABLE login_attempts (
            bucket TEXT PRIMARY KEY, failures INTEGER NOT NULL, locked_until REAL NOT NULL, updated REAL NOT NULL)""",
        "CREATE TABLE storage_migrations (version INTEGER PRIMARY KEY)",
    ):
        db.execute(statement)


def _migrate(db: sqlite3.Connection) -> None:
    if db.execute("PRAGMA user_version").fetchone()[0] >= 4:
        return
    with _schema_lock:
        db.execute("PRAGMA journal_mode = WAL").fetchone()
        with db:
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version >= 4:
                return
            if version < 1:
                _migrate_phase_one(db)
            if version < 2:
                _migrate_harness(db)
            db.execute(_memory_schema)
            db.execute("CREATE INDEX IF NOT EXISTS user_memories_status ON user_memories(status)")
            _migrate_auth(db)
            db.execute("PRAGMA user_version = 4")


@contextmanager
def connect_db(path: str | Path | None = None):
    path = Path(DB_PATH if path is None else path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # FastAPI dependencies can open/use/close a request connection on different workers.
    # Each caller owns its connection throughout the operation.
    with closing(sqlite3.connect(path, timeout=15, check_same_thread=False)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        _migrate(db)
        with db:
            yield db


def get_db():
    with connect_db() as db:
        yield db
