import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from db_server.base import connect_db
from db_server.knowledge_base_repository import add_kb_to_db, list_kb_from_db
from db_server.session_repository import append_turn, create_session, delete_session, list_messages, prepare_turn


class SQLiteRepositoryTest(unittest.TestCase):
    def setUp(self):
        scratch = self.enterContext(TemporaryDirectory())
        self.path = Path(scratch) / "info.db"
        self.enterContext(patch("db_server.base.DB_PATH", self.path))

    def test_legacy_knowledge_base_table_is_migrated_in_place(self):
        with closing(sqlite3.connect(self.path)) as old_db, old_db:
            old_db.execute("CREATE TABLE knowledge_base (id INTEGER PRIMARY KEY, kb_name TEXT, kb_info TEXT)")
            old_db.executemany(
                "INSERT INTO knowledge_base VALUES (?, ?, ?)",
                [(7, "archive", "original"), (8, "archive", "duplicate")],
            )

        with connect_db() as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            (archive,) = list_kb_from_db(db)
            self.assertEqual((archive["id"], archive["kb_info"], archive["chunk_count"]), (7, "original", 0))
            self.assertTrue(archive["created_at"])
            add_kb_to_db(db, "archive", "updated")

        with connect_db() as db:
            (archive,) = list_kb_from_db(db)
            self.assertEqual((archive["id"], archive["kb_info"]), (7, "updated"))

    def test_turn_write_is_atomic_and_session_delete_cascades(self):
        session_id = create_session(kb_scope=["archive"])["session_id"]
        self.assertEqual(prepare_turn(session_id, " first\n question ")["title"], "first question")
        with self.assertRaises(TypeError):
            append_turn(session_id, "question", "answer", citations=[object()])
        self.assertEqual(list_messages(session_id), [])

        append_turn(session_id, "question", "answer", citations=[{"index": 1}])
        self.assertEqual(list_messages(session_id, 1, recent=True)[0]["citations"], [{"index": 1}])
        self.assertTrue(delete_session(session_id))
        self.assertEqual(list_messages(session_id), [])
        self.assertIsNone(append_turn(session_id, "question", "answer"))
