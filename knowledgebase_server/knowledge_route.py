"""Knowledge base management and retrieval endpoints."""

import hashlib
import json
import logging
import os
import shutil
import sqlite3
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, BinaryIO

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field, field_validator

from auth.security import owner_id as current_owner
from config.setting import FILE_STORAGE_DIR
from db_server.audit_repository import record
from db_server.base import connect_db, get_db
from db_server.knowledge_base_repository import (
    add_kb_to_db,
    del_kb_from_db,
    delete_kb_document,
    get_kb_document,
    get_kb_from_db,
    list_kb_documents,
    list_kb_from_db,
    set_document_acl,
    upsert_kb_document,
)
from utils.upload_validation import UploadRoute, validate_document, validate_upload
from .loader.load import (
    SUPPORTED_EXTENSIONS,
    data_loader,
    split_documents,
    validate_path_component,
)
from .loader.bilingual import enrich_chunks
from . import vector_store
from .storage_migration import migrate_storage
from .vector_store import (
    SearchMode,
    attached_index,
    kb_path,
    list_doc_chunks,
    prepare_documents,
    replace_attached_source,
    safe_child_path,
    search_all_kbs_docs,
    search_kb_docs,
)

kb_router = APIRouter(prefix="/knowledgebase", tags=["Knowledge base"])
upload_router = APIRouter(route_class=UploadRoute)
Db = Annotated[sqlite3.Connection, Depends(get_db)]
_MAX_LEGACY_FILE_BYTES = 25 * 1024 * 1024
_LOG = logging.getLogger(__name__)


def _path_for_kb(name: str) -> Path:
    try:
        return kb_path(name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _files_path(name: str) -> Path:
    return safe_child_path(safe_child_path(FILE_STORAGE_DIR, current_owner()), name)


def _require_kb(db: sqlite3.Connection, name: str, status_code: int = 404) -> Path:
    path = _path_for_kb(name)
    if get_kb_from_db(db, name) is None:
        if db.execute("SELECT 1 FROM knowledge_base WHERE kb_name = ? AND owner_id <> ?", (name, current_owner())).fetchone():
            raise HTTPException(status_code=403, detail="无权访问该知识库")
        raise HTTPException(status_code=status_code, detail="知识库不存在")
    return path


@contextmanager
def _index_transaction(db: sqlite3.Connection, name: str, status_code: int = 404):
    with db:
        db.execute("BEGIN IMMEDIATE")
        path = _require_kb(db, name, status_code)
        path.mkdir(parents=True, exist_ok=True)
        with attached_index(db, name):
            yield


class KBCreateRequest(BaseModel):
    kb_name: str = Field(min_length=1, max_length=50)
    kb_info: str = Field(default="", max_length=200)

    @field_validator("kb_name", mode="before")
    @classmethod
    def validate_kb_name(cls, value):
        if isinstance(value, str):
            value = value.strip()
            if "." in value:
                raise ValueError("知识库名不能包含英文句点")
            validate_path_component(value)
        return value


class SearchAllKbsRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=4, ge=1, le=100)
    mode: SearchMode = "hybrid"
    rerank: bool = True
    min_relevance: float | None = Field(default=None, ge=0.0, le=1.0)


class KBSearchRequest(SearchAllKbsRequest):
    kb_name: str = Field(min_length=1)
    top_k: int = Field(default=4, ge=1, le=100)


class DeleteDocsRequest(BaseModel):
    file_names: list[str]
    kb_name: str = Field(min_length=1)


@kb_router.post("/create_kb")
def create_kb(request: KBCreateRequest, db: Db):
    name = request.kb_name
    path = _path_for_kb(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    created = False
    with db:
        db.execute("BEGIN IMMEDIATE")
        try:
            if get_kb_from_db(db, name) or path.exists():
                raise HTTPException(status_code=400, detail="知识库已存在")
            path.mkdir()
            created = True
            add_kb_to_db(db, name, request.kb_info)
            record(db, "create_kb", "knowledge_base", name)
            db.commit()
        except BaseException:
            if created:
                path.rmdir()
            raise
    return {"message": f"知识库 {name} 创建成功"}


@contextmanager
def _stage_removal(path: Path, backup: Path):
    if not path.exists():
        yield
        return
    path.replace(backup)
    try:
        yield
    except BaseException:
        backup.replace(path)
        raise


@kb_router.delete("/delete_kb")
def delete_kb(kb_name: str, db: Db):
    with db, ExitStack() as stack:
        db.execute("BEGIN IMMEDIATE")
        index_path = _require_kb(db, kb_name, 400)
        file_path = _files_path(kb_name)
        for path in (index_path, file_path):
            if path.exists():
                directory = Path(stack.enter_context(TemporaryDirectory(prefix=".remove-", dir=path.parent)))
                stack.enter_context(_stage_removal(path, directory / "backup"))
        del_kb_from_db(db, kb_name)
        record(db, "delete_kb", "knowledge_base", kb_name)
        db.commit()
    return {"message": f"知识库 {kb_name} 已删除"}


@kb_router.post("/{kb_name}/rebuild")
def rebuild_kb(kb_name: str, db: Db):
    """Rebuild a whole index from the stored originals in one transaction.

    Every document keeps its ``allowed_users_json`` and its original chunking
    parameters; only chunk rows (and the derived vec0 table) are replaced.
    """
    _require_kb(db, kb_name)
    directory = _files_path(kb_name)
    staging_root = safe_child_path(FILE_STORAGE_DIR, current_owner())
    staging_root.mkdir(parents=True, exist_ok=True)
    # Read document snapshot and perform slow parsing/OCR/embedding outside the SQLite write lock.
    documents = db.execute(
        """SELECT filename, file_size, file_hash, chunk_size, overlap
           FROM kb_documents WHERE owner_id=? AND kb_name=? ORDER BY filename""",
        (current_owner(), kb_name),
    ).fetchall()
    prepared = []
    for document in documents:
        filename = document["filename"]
        try:
            destination = _file_destination(directory, filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="文件名称冲突，无法重建索引") from exc
        chunk_size, overlap = document["chunk_size"], document["overlap"]
        if not destination.is_file() or destination.is_symlink():
            prepared.append((document, filename, None, None, None))
            continue
        file_size = destination.stat().st_size
        if file_size > 50 * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"文件超过 50 MiB 上限：{filename}")
        content = destination.read_bytes()
        validate_document(filename, content)
        digest = hashlib.sha256(content).hexdigest()
        with TemporaryDirectory(prefix=".rebuild-", dir=staging_root) as temporary:
            staged = Path(temporary) / filename
            staged.write_bytes(content)
            rows = _parse_upload(staged, filename, chunk_size, overlap)
        prepared.append((document, filename, len(content), digest, rows))

    rebuilt, missing = [], []
    with _index_transaction(db, kb_name, 400):
        # Re-read current documents inside the write lock so concurrently deleted or
        # replaced documents are never resurrected from stale pre-parsed snapshots.
        current_docs = {
            row["filename"]: row
            for row in db.execute(
                """SELECT filename, file_size, file_hash, chunk_size, overlap
                   FROM kb_documents WHERE owner_id=? AND kb_name=? ORDER BY filename""",
                (current_owner(), kb_name),
            ).fetchall()
        }
        # Force a fresh vec0 index even when its old readiness flag survived damage.
        db.execute("UPDATE kb_index.chunks_vec_state SET ready=0")
        for document, filename, size, digest, rows in prepared:
            live = current_docs.get(filename)
            if live is None:
                continue
            if (live["file_hash"], live["chunk_size"], live["overlap"]) != (
                document["file_hash"], document["chunk_size"], document["overlap"]
            ):
                continue
            chunk_size, overlap = live["chunk_size"], live["overlap"]
            if rows is None:
                replace_attached_source(db, filename, [])
                upsert_kb_document(
                    db, kb_name, filename, file_size=live["file_size"],
                    file_hash=live["file_hash"], chunk_count=0,
                    chunk_size=chunk_size, overlap=overlap,
                )
                missing.append(filename)
                continue
            replace_attached_source(db, filename, rows)
            # upsert deliberately does not touch allowed_users_json.
            upsert_kb_document(
                db, kb_name, filename, file_size=size, file_hash=digest,
                chunk_count=len(rows), chunk_size=chunk_size, overlap=overlap,
            )
            rebuilt.append(filename)
        record(db, "rebuild_kb", "knowledge_base", kb_name)
        db.commit()
    return {"rebuilt": rebuilt, "missing": missing, "document_count": len(rebuilt)}


@kb_router.get("/list_kb")
@kb_router.get("/list_kbs")
def list_kb(db: Db, owner_id: str | None = None):
    if owner_id is not None and owner_id != current_owner():
        raise HTTPException(status_code=403, detail="无权列出该租户的知识库")
    return {"knowledgebases": list_kb_from_db(db)}


@kb_router.get("/{kb_name}/docs")
def list_documents(kb_name: str, db: Db):
    _require_kb(db, kb_name)
    return {"documents": list_kb_documents(db, kb_name)}


@kb_router.get("/{kb_name}/docs/{filename}/chunks")
def preview_chunks(
    kb_name: str,
    filename: str,
    db: Db,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0, le=2**63 - 1)] = 0,
):
    _require_kb(db, kb_name)
    document = get_kb_document(db, kb_name, filename)
    if document is None:
        raise HTTPException(status_code=404, detail="文件不存在")
    if not document["readable"]:
        raise HTTPException(status_code=403, detail="无权读取该文档")
    return {"chunks": list_doc_chunks(kb_name, filename, limit=limit, offset=offset)}


class DocumentACL(BaseModel):
    allowed_users: list[str] = Field(max_length=1000)

    @field_validator("allowed_users")
    @classmethod
    def valid_ids(cls, users: list[str]) -> list[str]:
        if any(not user.strip() or len(user) > 128 for user in users):
            raise ValueError("无效的用户 ID")
        return list(dict.fromkeys(users))


@kb_router.patch("/{kb_name}/docs/{filename}/acl")
def update_acl(kb_name: str, filename: str, acl: DocumentACL, db: Db):
    with db:
        db.execute("BEGIN IMMEDIATE")
        _require_kb(db, kb_name)
        if not set_document_acl(db, kb_name, filename, acl.allowed_users):
            raise HTTPException(status_code=404, detail="文件不存在")
        record(db, "acl_update", "kb_document", f"{kb_name}/{filename}")
    return {"allowed_users": acl.allowed_users}


def _copy_upload(source: BinaryIO, destination: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with destination.open("wb") as output:
        while block := source.read(1024 * 1024):
            size += len(block)
            digest.update(block)
            output.write(block)
    return size, digest.hexdigest()


def _parse_upload(
    path: Path, filename: str, chunk_size: int, overlap: int, *, lexical_only: bool = False,
) -> list[tuple]:
    docs = data_loader.load_file(path, source=filename)
    # Zero means "structural token chunking" (500-700 tokens); explicit
    # character sizes keep the legacy sentence-aligned splitter.
    chunks = split_documents(docs, chunk_size or None, overlap if chunk_size else None)
    if not chunks:
        raise HTTPException(status_code=400, detail="文件中没有可索引的文本")
    if not lexical_only:
        chunks = enrich_chunks(chunks)
    return prepare_documents(chunks, lexical_only=lexical_only)


def _file_destination(file_directory: Path, filename: str) -> Path:
    destination = safe_child_path(file_directory, filename)
    if os.name == "nt" and destination.exists() and any(
        entry.name != filename and entry.name.upper() == filename.upper()
        for entry in file_directory.iterdir()
    ):
        raise ValueError("已存在仅大小写不同的文件")
    return destination


def _persist_upload(
    db: sqlite3.Connection,
    name: str,
    filename: str,
    staged_file: Path,
    chunk_size: int,
    overlap: int,
    size: int,
    digest: str,
    acl: DocumentACL | None = None,
) -> None:
    rows = _parse_upload(staged_file, filename, chunk_size, overlap)
    with _index_transaction(db, name, 400):
        file_directory = _files_path(name)
        file_directory.mkdir(parents=True, exist_ok=True)
        destination = _file_destination(file_directory, filename)
        if destination.is_dir():
            raise HTTPException(status_code=400, detail="同名目录已存在")
        replace_attached_source(db, filename, rows)
        upsert_kb_document(
            db, name, filename, file_size=size, file_hash=digest, chunk_count=len(rows),
            chunk_size=chunk_size, overlap=overlap,
        )
        if acl is not None:
            set_document_acl(db, name, filename, acl.allowed_users)
            record(db, "acl_update", "kb_document", f"{name}/{filename}")
        record(db, "upload_docs", "kb_document", f"{name}/{filename}")
        backup = staged_file.parent / ".previous"
        with _stage_removal(destination, backup):
            try:
                staged_file.replace(destination)
                db.commit()
            except BaseException:
                destination.unlink(missing_ok=True)
                raise


@upload_router.post("/upload_docs")
def upload_docs(
    db: Db,
    files: Annotated[list[UploadFile], File()],
    kb_name: Annotated[str, Form(min_length=1)],
    chunk_size: Annotated[int, Form(ge=0, le=1500)] = 400,
    overlap: Annotated[int, Form(ge=0, le=400)] = 60,
    allowed_users_json: Annotated[str | None, Form(max_length=160000)] = None,
):
    _require_kb(db, kb_name, 400)
    try:
        acl = DocumentACL(allowed_users=json.loads(allowed_users_json)) if allowed_users_json is not None else None
    except (ValueError, RecursionError) as exc:
        raise HTTPException(status_code=422, detail="文档权限必须是用户 ID 数组") from exc
    if chunk_size and overlap >= chunk_size:
        raise HTTPException(status_code=422, detail="重叠长度必须小于切片长度")
    filenames = [validate_upload(file) for file in files]

    staging_root = safe_child_path(FILE_STORAGE_DIR, current_owner())
    staging_root.mkdir(parents=True, exist_ok=True)
    success_files = []
    failed_files = []
    for file, filename in zip(files, filenames):
        try:
            with TemporaryDirectory(prefix=".upload-", dir=staging_root) as directory:
                staged_file = Path(directory) / filename
                size, digest = _copy_upload(file.file, staged_file)
                _persist_upload(db, kb_name, filename, staged_file, chunk_size, overlap, size, digest, acl)
            success_files.append(filename)
        except HTTPException as exc:
            failed_files.append({"name": filename, "error": str(exc.detail)})
        except Exception as exc:
            _LOG.warning("文档入库失败（%s）", type(exc).__name__)
            failed_files.append({"name": filename, "error": "无法解析或索引该文件"})
    return {
        "total": len(files),
        "success": len(success_files),
        "failed": len(failed_files),
        "success_files": success_files,
        "failed_files": failed_files,
    }


kb_router.include_router(upload_router)


@kb_router.post("/delete_docs")
def delete_docs(request: DeleteDocsRequest, db: Db):
    name = request.kb_name
    _require_kb(db, name)
    success_files = []
    failed_files = {}
    for filename in request.file_names:
        try:
            file_directory = _files_path(name)
            with _index_transaction(db, name), ExitStack() as stack:
                destination = _file_destination(file_directory, filename)
                if destination.is_dir():
                    raise ValueError("文件不存在")
                if get_kb_document(db, name, filename) is None and not destination.is_file():
                    raise ValueError("文件不存在")
                if destination.is_file():
                    backup_dir = Path(stack.enter_context(
                        TemporaryDirectory(prefix=".remove-", dir=file_directory)
                    ))
                    stack.enter_context(_stage_removal(destination, backup_dir / "backup"))
                replace_attached_source(db, filename, [])
                delete_kb_document(db, name, filename)
                record(db, "delete_docs", "kb_document", f"{name}/{filename}")
                db.commit()
            success_files.append(filename)
        except (ValueError, HTTPException) as exc:
            failed_files[filename] = exc.detail if isinstance(exc, HTTPException) else str(exc)
        except Exception as exc:
            _LOG.warning("文档删除失败（%s）", type(exc).__name__)
            failed_files[filename] = "无法删除该文件"
    return {"success": success_files, "failed_files": failed_files}


def _public_hits(hits: list[dict]) -> list[dict]:
    return [{key: value for key, value in hit.items() if key != "search_prefix"} for hit in hits]


@kb_router.post("/search_kb")
def search_kb(request: KBSearchRequest, db: Db):
    _require_kb(db, request.kb_name)
    hits = search_kb_docs(
        request.kb_name, request.query, request.top_k, request.mode, rerank=request.rerank,
        min_relevance=request.min_relevance,
    )
    record(db, "search_kb", "knowledge_base", request.kb_name)
    return {"results": _public_hits(hits)}


@kb_router.post("/search_all_kbs")
def search_all_kbs(request: SearchAllKbsRequest, db: Db):
    names = [row["kb_name"] for row in list_kb_from_db(db)]
    hits = search_all_kbs_docs(
        request.query, request.top_k, request.mode, kb_names=names, rerank=request.rerank,
        min_relevance=request.min_relevance,
    )
    record(db, "search_kb", "knowledge_base")
    return {"results": _public_hits(hits)}


def migrate_legacy_kbs() -> None:
    """Rebuild indexes for existing source files that predate document tracking."""
    with connect_db() as db:
        migrated = migrate_storage(db, Path(vector_store.KB_DIR), Path(FILE_STORAGE_DIR))
        knowledgebases = [kb for kb in list_kb_from_db(db) if kb["kb_name"] in migrated]
    for knowledgebase in knowledgebases:
        name = knowledgebase["kb_name"]
        try:
            directory = _files_path(name)
        except ValueError:
            _LOG.warning("旧知识库路径验证失败")
            continue
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            if path.is_symlink() or not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                with connect_db() as db:
                    if get_kb_document(db, name, path.name) is not None:
                        continue
                    original = path.stat()
                    if original.st_size > _MAX_LEGACY_FILE_BYTES:
                        continue
                    with path.open("rb") as source:
                        digest = hashlib.file_digest(source, "sha256").hexdigest()
                    rows = _parse_upload(path, path.name, 400, 60, lexical_only=True)
                    with _index_transaction(db, name):
                        current = path.stat()
                        if (
                            current.st_size == original.st_size
                            and current.st_mtime_ns == original.st_mtime_ns
                            and get_kb_document(db, name, path.name) is None
                        ):
                            replace_attached_source(db, path.name, rows)
                            upsert_kb_document(
                                db, name, path.name, file_size=current.st_size, file_hash=digest,
                                chunk_count=len(rows), chunk_size=400, overlap=60,
                            )
            except Exception as exc:
                _LOG.warning("旧文档重建失败（%s）", type(exc).__name__)
