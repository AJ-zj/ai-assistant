"""v3 catalog and directory migration against temporary, small legacy fixtures."""
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from db_server import base
from knowledgebase_server.storage_migration import StorageMigrationConflict, migrate_storage


class StorageMigrationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "info.db"
        self.indexes = self.root / "knowledgebases"
        self.files = self.root / "data"

    def legacy_files(self):
        for root, name in ((self.indexes, "index.sqlite"), (self.files, "guide.txt")):
            folder = root / "archive"
            folder.mkdir(parents=True)
            (folder / name).write_bytes(b"original")

    def test_v3_rows_foreign_keys_and_tenant_unique_names(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            base._migrate_phase_one(db)
            base._migrate_harness(db)
            db.execute(base._memory_schema)
            db.execute("INSERT INTO knowledge_base(id,kb_name,kb_info) VALUES (17,'same','original')")
            db.execute("""INSERT INTO kb_documents
                (id,kb_name,filename,file_size,file_hash,chunk_count,chunk_size,overlap,status)
                VALUES (21,'same','guide',100,'digest',2,80,10,'ready')""")
            db.execute("PRAGMA user_version=3")
        with base.connect_db(self.path) as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 4)
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
            doc = db.execute("SELECT * FROM kb_documents").fetchone()
            self.assertEqual((doc["id"], doc["file_hash"], doc["owner_id"], doc["allowed_users_json"]),
                             (21, "digest", "default", "[]"))
            db.execute("INSERT INTO knowledge_base(owner_id,kb_name) VALUES ('b','same')")
            db.execute("DELETE FROM knowledge_base WHERE owner_id='b'")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM kb_documents").fetchone()[0], 1)
            db.execute("DELETE FROM knowledge_base WHERE id=17")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM kb_documents").fetchone()[0], 0)

    def test_migration_backs_up_both_trees_and_is_repeatable(self):
        self.legacy_files()
        with base.connect_db(self.path) as db:
            self.assertEqual(migrate_storage(db, self.indexes, self.files), {"archive"})
            self.assertEqual(migrate_storage(db, self.indexes, self.files), set())
        for root, filename in ((self.indexes, "index.sqlite"), (self.files, "guide.txt")):
            self.assertFalse((root / "archive").exists())
            self.assertEqual((root / "default" / "archive" / filename).read_bytes(), b"original")
            (backup,) = (root / ".p0a-backups").glob(f"*/archive/{filename}")
            self.assertEqual(backup.read_bytes(), b"original")

    def test_conflict_in_second_root_leaves_both_sources_intact(self):
        self.legacy_files()
        destination = self.files / "default" / "archive"
        destination.mkdir(parents=True)
        (destination / "guide.txt").write_bytes(b"existing")
        with base.connect_db(self.path) as db, self.assertRaises(StorageMigrationConflict):
            migrate_storage(db, self.indexes, self.files)
        self.assertEqual((self.files / "archive" / "guide.txt").read_bytes(), b"original")
        self.assertEqual((self.indexes / "archive" / "index.sqlite").read_bytes(), b"original")
        self.assertEqual((destination / "guide.txt").read_bytes(), b"existing")

    def test_second_move_failure_rolls_back_first_move(self):
        self.legacy_files()
        original_rename = Path.rename

        def fail_second(source, target):
            if source == self.files / "archive":
                raise OSError("storage unavailable")
            return original_rename(source, target)

        with base.connect_db(self.path) as db, patch.object(Path, "rename", fail_second):
            with self.assertRaisesRegex(OSError, "storage unavailable"):
                migrate_storage(db, self.indexes, self.files)
            self.assertFalse(db.execute("SELECT 1 FROM storage_migrations").fetchone())
        self.assertEqual((self.indexes / "archive" / "index.sqlite").read_bytes(), b"original")
        self.assertEqual((self.files / "archive" / "guide.txt").read_bytes(), b"original")
