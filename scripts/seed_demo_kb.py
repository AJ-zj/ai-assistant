"""Import the bundled Sterlet demonstration documents into one tenant."""

import argparse
import hashlib
import os
import sqlite3
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT))

from auth.security import Identity, service_context
from config import setting
from db_server.audit_repository import record
from db_server.base import connect_db
from db_server.knowledge_base_repository import (
    add_kb_to_db, del_kb_from_db, get_kb_from_db, upsert_kb_document,
)
from knowledgebase_server.knowledge_route import _file_destination, _parse_upload, _stage_removal
from knowledgebase_server.loader.load import validate_path_component
from knowledgebase_server.vector_store import attached_index, kb_path, replace_attached_source, safe_child_path
from utils.upload_validation import validate_document


SAMPLES = PROJECT / "samples" / "demo_kb"
CHUNK_SIZE, OVERLAP = 400, 60
# Only these files may be indexed or sent to the configured embedding provider.
DEMO_KBS = {
    "研发与运维规范": (
        "故障分级、API 网关 SLO、灾备恢复、告警阈值及 2026 年云成本和故障台账。",
        ("服务SLA与故障分级手册.pdf", "数据库与灾备恢复SOP.md",
         "季度运维成本与故障台账.xlsx", "监控告警阈值表.csv"),
    ),
    "产品与售后规范": (
        "SaaS 版本报价、私有化部署、SLA 抵扣、工单退款审批和开发者接入。",
        ("SaaS版本报价与SLA手册.pdf", "客服工单升级与退款规定.docx", "开发者接入FAQ.md"),
    ),
}


def _validate_paths(args: argparse.Namespace) -> None:
    validate_path_component(args.owner)
    indexes, originals = args.kb_dir.resolve(), args.file_dir.resolve()
    if indexes == originals:
        raise ValueError("索引和原件必须使用不同的目录")
    # Check both libraries before --reset can move anything out of the way.
    for root in (indexes, originals):
        tenant = safe_child_path(root, args.owner)
        if os.name == "nt" and tenant.exists() and tenant.resolve().name != args.owner:
            raise ValueError("用户 ID 与现有目录的大小写不一致")
        for name in DEMO_KBS:
            path = safe_child_path(tenant, name)
            if path.is_relative_to(SAMPLES) or any(
                p.is_relative_to(path) for p in (indexes, originals, args.db_path.resolve(), SAMPLES)
            ):
                raise ValueError(f"示例库与数据目录或数据库路径冲突：{path}")


@contextmanager
def _library_directory(path: Path, reset: bool):
    """Keep a same-volume backup until the attached SQLite transaction commits."""
    if path.is_dir() and not reset:
        yield
        return
    if path.exists() and not path.is_dir():
        raise ValueError(f"知识库目录与已有文件冲突：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".seed-", dir=path.parent) as temporary:
        with _stage_removal(path, Path(temporary) / "previous"):
            path.mkdir()
            try:
                yield
            except BaseException:
                path.replace(Path(temporary) / "failed")
                raise


@contextmanager
def _install_file(staged: Path, destination: Path):
    with _stage_removal(destination, staged.with_suffix(".bak")):
        staged.replace(destination)
        try:
            yield
        except BaseException:
            destination.unlink(missing_ok=True)
            raise


def _seed_library(db: sqlite3.Connection, name: str, args: argparse.Namespace) -> None:
    info, filenames = DEMO_KBS[name]
    index = kb_path(name, kb_dir=args.kb_dir)
    originals = safe_child_path(safe_child_path(args.file_dir, args.owner), name)
    originals.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".upload-", dir=originals.parent) as directory:
        # Validate and embed the exact bytes that will be installed, outside the write lock.
        staged = Path(directory)
        documents = []
        source = safe_child_path(SAMPLES, name)
        for filename in filenames:
            with safe_child_path(source, filename).open("rb") as stream:
                content = stream.read(setting.MAX_UPLOAD_FILE_BYTES + 1)
            if len(content) > setting.MAX_UPLOAD_FILE_BYTES:
                raise ValueError(f"文件超过上传大小限制：{filename}")
            validate_document(filename, content)
            path = staged / filename
            path.write_bytes(content)
            rows = _parse_upload(path, filename, CHUNK_SIZE, OVERLAP, lexical_only=args.offline)
            documents.append((filename, len(content), hashlib.sha256(content).hexdigest(), rows))

        with db, ExitStack() as files:
            db.execute("BEGIN IMMEDIATE")
            if args.reset and del_kb_from_db(db, name):
                record(db, "delete_kb", "knowledge_base", name)
            if not get_kb_from_db(db, name):
                add_kb_to_db(db, name, info)
                record(db, "create_kb", "knowledge_base", name)
            files.enter_context(_library_directory(index, args.reset))
            files.enter_context(_library_directory(originals, args.reset))
            with attached_index(db, name, kb_dir=args.kb_dir):
                for filename, size, digest, rows in documents:
                    destination = _file_destination(originals, filename)
                    if destination.is_dir():
                        raise ValueError(f"文档与已有目录冲突：{filename}")
                    replace_attached_source(db, filename, rows)
                    upsert_kb_document(
                        db, name, filename, file_size=size, file_hash=digest, chunk_count=len(rows),
                        chunk_size=CHUNK_SIZE, overlap=OVERLAP,
                    )
                    record(db, "upload_docs", "kb_document", f"{name}/{filename}")
                    files.enter_context(_install_file(staged / filename, destination))
                state = db.execute("SELECT ready FROM kb_index.chunks_vec_state WHERE id=1").fetchone()
        count = sum(len(rows) for *_, rows in documents)
        vectors = sum(row[-1] is not None for *_, rows in documents for row in rows)
        backend = "仅 BM25"
        if vectors:
            backend = "sqlite-vec" if state and state["ready"] else "NumPy"
        print(f"{name} · {len(documents)} 份文档 · {count} 个切片 · {vectors} 个向量（{backend}）")


def main(argv=None) -> int:
    setting.configure_network()
    parser = argparse.ArgumentParser(description="向指定用户的两个示例库导入 7 份文档。")
    parser.add_argument("--owner", default="default", help="用户 ID，首位管理员为 default")
    parser.add_argument("--kb-dir", type=Path, default=Path(setting.KB_DIR), help="索引根目录")
    parser.add_argument("--file-dir", type=Path, default=Path(setting.FILE_STORAGE_DIR), help="原件根目录")
    parser.add_argument("--db-path", type=Path, default=Path(setting.DB_PATH), help="元数据库路径")
    parser.add_argument("--offline", action="store_true", help="仅建 BM25 词法索引，不调用向量服务")
    parser.add_argument("--reset", action="store_true", help="删除并重建此用户的两个示例库，含库内额外文件和权限")
    parser.add_argument("--allow-missing-owner", action="store_true", help="允许在测试目录中跳过用户存在性检查")
    args = parser.parse_args(argv)
    try:
        _validate_paths(args)
        if not args.allow_missing_owner and not args.db_path.is_file():
            parser.error("用户数据库不存在，请先在工作台注册账号。")
        with service_context(Identity(args.owner, args.owner, "admin")), connect_db(args.db_path) as db:
            if not args.allow_missing_owner and not db.execute(
                "SELECT 1 FROM users WHERE user_id=?", (args.owner,)
            ).fetchone():
                parser.error("找不到该用户，请将 --owner 设为已注册的用户 ID。")
            for name in DEMO_KBS:
                _seed_library(db, name, args)
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
