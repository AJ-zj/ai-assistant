"""In-process client with real credentials and disposable tenant storage."""

import os
import secrets
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient


@contextmanager
def isolated_client(app, root: Path, *, authenticated=True):
    env = {
        "JWT_SECRET": secrets.token_urlsafe(48),
        "AUTH_REQUIRED": "true",
        "ALLOW_REGISTRATION": "false",
        "CHECKPOINT_DB_PATH": str(root / "checkpoints.sqlite"),
        "WORKSPACE_MEMORY_PATH": str(root / "STERLET.md"),
    }
    with (
        patch.dict(os.environ, env),
        patch("config.setting.WORKSPACE_MEMORY_PATH", str(root / "STERLET.md")),
        patch("config.setting.CHECKPOINT_DB_PATH", str(root / "checkpoints.sqlite")),
        patch("db_server.base.DB_PATH", root / "info.db"),
        patch("knowledgebase_server.knowledge_route.FILE_STORAGE_DIR", root / "files"),
        patch("knowledgebase_server.vector_store.KB_DIR", root / "knowledgebases"),
        patch("tools.code_interpreter.MEDIA_DIR", root / "media"),
        patch("app_server.MEDIA_DIR", root / "media"),
        TestClient(app) as client,
    ):
        if authenticated:
            response = client.post("/api/auth/register", json={
                "username": "test-admin", "password": secrets.token_urlsafe(24),
            })
            response.raise_for_status()
            client.headers["Authorization"] = "Bearer " + response.json()["access_token"]
        yield client
