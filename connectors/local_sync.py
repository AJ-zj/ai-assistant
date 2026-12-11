"""Incremental local-directory ingestion into an owned knowledge base."""

import hashlib
import sqlite3
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from config.setting import MAX_UPLOAD_FILE_BYTES, get_env
from db_server.audit_repository import record
from db_server.base import get_db
from db_server.knowledge_base_repository import get_kb_document
from knowledgebase_server import knowledge_route
from knowledgebase_server.loader.load import SUPPORTED_EXTENSIONS
from knowledgebase_server.vector_store import safe_child_path
from utils.upload_validation import validate_document

router = APIRouter(prefix="/api/connectors", tags=["Connectors"])
Db = Depends(get_db)


class SyncDirRequest(BaseModel):
    root: str = Field(min_length=1, max_length=1000)
    kb_name: str = Field(min_length=1, max_length=50)
    chunk_size: int = Field(default=400, ge=64, le=1500)
    overlap: int = Field(default=60, ge=0, le=400)


def configured_roots() -> list[Path]:
    roots = []
    for item in get_env("CONNECTOR_SYNC_ROOTS", "").split(","):
        if item.strip():
            roots.append(Path(item.strip()).expanduser().resolve())
    return roots


def _resolve_sync_root(candidate: str) -> Path:
    allowed = configured_roots()
    if not allowed:
        raise HTTPException(403, "未配置 CONNECTOR_SYNC_ROOTS 白名单")
    try:
        path = Path(candidate).expanduser().resolve()
    except OSError:
        raise HTTPException(400, "同步目录无效") from None
    if path.is_symlink() or not any(path == root or root in path.parents for root in allowed):
        raise HTTPException(403, "同步目录超出白名单范围")
    if not path.is_dir():
        raise HTTPException(400, "同步目录不存在")
    return path


@router.post("/sync_dir")
def sync_dir(request: SyncDirRequest, db: sqlite3.Connection = Db):
    source = _resolve_sync_root(request.root)
    knowledge_route._require_kb(db, request.kb_name)
    if request.overlap >= request.chunk_size:
        raise HTTPException(422, "重叠长度必须小于切片长度")

    staging_root = safe_child_path(knowledge_route.FILE_STORAGE_DIR, knowledge_route.current_owner())
    staging_root.mkdir(parents=True, exist_ok=True)
    scanned = added = skipped = 0
    updated = 0
    failed = []
    seen = set()
    for path in sorted(source.rglob("*")):
        if path.is_symlink() or not path.is_file() or any(
            part.startswith(".") for part in path.relative_to(source).parts
        ):
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        scanned += 1
        filename = path.name
        if filename in seen:
            failed.append({"name": filename, "error": "同名文件重复，已跳过"})
            continue
        seen.add(filename)
        try:
            if path.stat().st_size > MAX_UPLOAD_FILE_BYTES:
                raise HTTPException(413, "单个文件不能超过 50 MiB")
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            previous = get_kb_document(db, request.kb_name, filename)
            if previous is not None and previous["file_hash"] == digest:
                skipped += 1
                continue
            content = path.read_bytes()
            validate_document(filename, content)
            from tempfile import TemporaryDirectory

            with TemporaryDirectory(prefix=".connector-", dir=staging_root) as directory:
                staged = Path(directory) / filename
                staged.write_bytes(content)
                knowledge_route._persist_upload(
                    db, request.kb_name, filename, staged, request.chunk_size,
                    request.overlap, len(content), digest,
                )
            if previous is None:
                added += 1
            else:
                updated += 1
        except HTTPException as exc:
            failed.append({"name": filename, "error": str(exc.detail)})
        except (OSError, ValueError, sqlite3.Error):
            failed.append({"name": filename, "error": "无法读取或入库该文件"})
    record(db, "connector_sync", "knowledge_base", request.kb_name)
    return {
        "scanned": scanned, "added": added, "updated": updated,
        "skipped": skipped, "failed": failed,
    }
