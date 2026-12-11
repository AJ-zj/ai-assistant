"""Online SQLite hot backup and directory snapshot for Sterlet.

``create`` uses ``sqlite3.Connection.backup`` so a running writer cannot corrupt
the copy; document and index directories are snapshotted alongside it.
``restore`` extracts into a fresh directory after rejecting unsafe archive paths.
"""

import argparse
import io
import json
import sqlite3
import tarfile
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

FORMAT_VERSION = 1


def _add_directory(archive: tarfile.TarFile, root: Path, prefix: str) -> int:
    if not root.is_dir():
        return 0
    count = 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            continue
        name = (Path(prefix) / path.relative_to(root)).as_posix()
        archive.add(path, name + ("/" if path.is_dir() else ""), recursive=False)
        count += path.is_file()
    return count


def create_backup(
    *, db_path: Path, kb_dir: Path, files_dir: Path, output_dir: Path, name: str | None = None,
) -> Path:
    """Return the archive path; the live database is never modified."""
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"数据库不存在: {db_path}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive_path = output_dir / (name or f"sterlet-backup-{stamp}.tar.gz")
    with tempfile.TemporaryDirectory(prefix="sterlet-backup-") as temporary:
        snapshot = Path(temporary) / "info.db"
        source_uri = db_path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(source_uri, uri=True)) as source, closing(
            sqlite3.connect(snapshot)
        ) as destination:
            source.backup(destination)
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(snapshot, "database/info.db")
            kb_count = _add_directory(archive, Path(kb_dir), "knowledgebases")
            file_count = _add_directory(archive, Path(files_dir), "data")
            manifest = json.dumps({
                "format": FORMAT_VERSION,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "database": "database/info.db",
                "knowledgebase_files": kb_count,
                "document_files": file_count,
            }, ensure_ascii=False).encode()
            info = tarfile.TarInfo("manifest.json")
            info.size = len(manifest)
            archive.addfile(info, io.BytesIO(manifest))
    return archive_path


def restore_backup(archive_path: Path, target_dir: Path) -> Path:
    """Extract a verified archive into ``target_dir`` and return the DB path."""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            name = member.name.replace("\\", "/")
            parts = Path(name).parts
            if name.startswith("/") or ".." in parts or (parts and ":" in parts[0]):
                raise ValueError("备份归档包含不安全路径")
        archive.extractall(target_dir, filter="data")
    db_path = target_dir / "database" / "info.db"
    if not db_path.is_file():
        raise ValueError("备份归档缺少数据库文件")
    with closing(sqlite3.connect(db_path)) as connection:
        result = connection.execute("PRAGMA integrity_check").fetchone()
        if not result or result[0] != "ok":
            raise ValueError("恢复后的数据库完整性检查失败")
    return db_path


def verify_backup(archive_path: Path) -> dict:
    with tarfile.open(archive_path, "r:gz") as archive:
        manifest = json.load(archive.extractfile("manifest.json"))
        names = set(archive.getnames())
    if manifest.get("format") != FORMAT_VERSION or "database/info.db" not in names:
        raise ValueError("备份归档格式无效")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create", help="create a hot backup archive")
    create.add_argument("--db", type=Path, default=Path("db_server/data/info.db"))
    create.add_argument("--kb-dir", type=Path, default=Path("knowledgebases"))
    create.add_argument("--files-dir", type=Path, default=Path("data"))
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--name")
    restore = sub.add_parser("restore", help="restore an archive into a directory")
    restore.add_argument("archive", type=Path)
    restore.add_argument("--target", type=Path, required=True)
    check = sub.add_parser("verify", help="validate archive format")
    check.add_argument("archive", type=Path)
    args = parser.parse_args(argv)
    if args.command == "create":
        path = create_backup(
            db_path=args.db, kb_dir=args.kb_dir, files_dir=args.files_dir,
            output_dir=args.output, name=args.name,
        )
        print(path)
    elif args.command == "restore":
        print(restore_backup(args.archive, args.target))
    else:
        print(json.dumps(verify_backup(args.archive), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
