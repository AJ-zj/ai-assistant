"""Move legacy knowledge files into the initial administrator's namespace on startup."""
import shutil
import sqlite3
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

from .vector_store import safe_child_path


class StorageMigrationConflict(RuntimeError):
    pass


def _legacy_folders(root, *, indexes, owners, libraries, first_run):
    if not root.is_dir():
        return
    for entry in root.iterdir():
        name = entry.name
        if name.startswith(".") or not entry.is_dir():
            continue
        source = safe_child_path(root, name)
        owner_root = safe_child_path(root, "default")
        if indexes:
            legacy = (source / "index.sqlite").is_file() or (
                first_run and name in libraries and name not in owners
            )
        else:
            # A user directory contains only KB directories. Ignore stray OS metadata files.
            _ignored = {"desktop.ini", "thumbs.db"}
            legacy = name not in owners or any(
                child.is_file() and not child.name.startswith(".") and child.name.casefold() not in _ignored
                for child in source.iterdir()
            )
        if not legacy:
            continue
        if name in owners and any(child.is_dir() for child in source.iterdir()):
            raise StorageMigrationConflict(f"知识库目录迁移冲突，旧库与租户目录重叠：{source}")
        target = safe_child_path(owner_root, name)
        if target.exists():
            raise StorageMigrationConflict(f"知识库目录迁移冲突，目标已存在：{source} → {target}")
        yield source, target


def _restore(source, target, self_nested):
    if self_nested:
        # Move out of the parent created for the new namespace first.
        temporary = source.with_name(".restore-" + uuid4().hex)
        target.rename(temporary)
        source.rmdir()
        temporary.rename(source)
    else:
        target.rename(source)


def migrate_storage(db: sqlite3.Connection, index_root: Path, file_root: Path) -> set[str]:
    """Serialize startup workers and preflight both roots before moving any source."""
    with db, ExitStack() as rollback:
        db.execute("BEGIN IMMEDIATE")
        first_run = not db.execute("SELECT 1 FROM storage_migrations WHERE version=4").fetchone()
        owners = {"default", *(r[0] for r in db.execute("SELECT user_id FROM users"))}
        libraries = {r[0] for r in db.execute("SELECT kb_name FROM knowledge_base WHERE owner_id='default'")}
        plan = []
        for root, indexes in ((index_root, True), (file_root, False)):
            plan.extend(_legacy_folders(root, indexes=indexes, owners=owners, libraries=libraries, first_run=first_run))
        # A legacy library named 'default' may occupy the new owner directory itself.
        plan.sort(key=lambda item: item[0] != item[1].parent)
        run = uuid4().hex
        for source, target in plan:
            # Reject links/junctions within the source before copying or moving it.
            for path in source.rglob("*"):
                safe_child_path(path.parent, path.name)
            backups = safe_child_path(source.parent, ".p0a-backups")
            destination = safe_child_path(safe_child_path(backups, run), source.name)
            destination.parent.mkdir(exist_ok=True, parents=True)
            shutil.copytree(source, destination)
        for source, target in plan:
            self_nested = source == target.parent
            if self_nested:
                temporary = safe_child_path(source.parent, ".migrate-" + run)
                source.rename(temporary)
                with ExitStack() as stage:
                    stage.callback(temporary.rename, source)
                    source.mkdir()
                    stage.callback(source.rmdir)
                    temporary.rename(target)
                    stage.pop_all()
            else:
                target.parent.mkdir(exist_ok=True, parents=True)
                source.rename(target)
            rollback.callback(_restore, source, target, self_nested)
        db.execute("INSERT OR IGNORE INTO storage_migrations VALUES (4)")
        db.commit()
        rollback.pop_all()
        return {source.name for source, _ in plan}
