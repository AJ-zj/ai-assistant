"""Upload validation at both HTTP entry points, with private tenant storage."""

import os
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from docx import Document
from fastapi import HTTPException
from openpyxl import Workbook
from starlette.datastructures import UploadFile

from app_server import app
from chat.chat_routes import ChatRequest, release_session
from tests.auth_fixture import isolated_client
from utils import upload_validation


class UploadValidationTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"SILICONFLOW_API_KEY": ""}))
        self.client = self.enterContext(isolated_client(app, root))
        self.client.post("/knowledgebase/create_kb", json={"kb_name": "valid"}).raise_for_status()

    def post_files(self, path, files):
        form = {"kb_name": "valid"} if path.startswith("/knowledgebase") else {"request": '{"query":"test"}'}
        return self.client.post(path, data=form, files=[("files", part) for part in files])

    def test_session_id_validation(self):
        for value in ("../../etc", ".", "abc.def", "x y", "a\n", "中文", "a" * 129):
            with self.subTest(value=value):
                response = self.client.post("/chat/agent_chat", json={"query": "test", "session_id": value})
                self.assertEqual(response.status_code, 422, response.text)
        valid = "A9_-" * 32
        self.assertEqual(ChatRequest(query="test", session_id=valid).session_id, valid)

    def test_all_files_checked_before_processing(self):
        for path in ("/knowledgebase/upload_docs", "/chat/agent_chat"):
            for name, payload in (
                ("renamed.txt", b"MZ executable"), ("fake.pdf", b"MZ executable"),
                ("archive.md", b"PK\x03\x04data"), ("fake.csv", b"ab\0cd"),
                ("binary.txt", b"\x7fELFcode"), ("image.txt", b"\x89PNG\r\n\x1a\n"),
                ("bad.txt", b"\xff"), ("fake.xls", b"plain"), ("../../escape.txt", b"hello"),
                ("fake.xlsx", b"PK\x03\x04fake"), ("fake.docx", b"PK\x03\x04fake"),
            ):
                with self.subTest(path=path, name=name):
                    response = self.post_files(path, [("valid.txt", b"x" * 25000), (name, payload)])
                    self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(self.client.get("/knowledgebase/valid/docs").json()["documents"], [])

    def test_office_package_matches_extension(self):
        word, sheet, arbitrary = BytesIO(), BytesIO(), BytesIO()
        Document().save(word)
        Workbook().save(sheet)
        with ZipFile(arbitrary, "w") as archive:
            archive.writestr("word/document.xml", "<document/>")
        for name, data, valid in (
            ("guide.docx", word.getvalue(), True), ("book.xlsx", sheet.getvalue(), True),
            ("book.docx", sheet.getvalue(), False), ("guide.xlsx", word.getvalue(), False),
            ("archive.docx", arbitrary.getvalue(), False), ("notes.txt", "中文".encode("gb18030"), True),
        ):
            with self.subTest(name=name):
                upload = UploadFile(BytesIO(data), filename=name)
                if valid:
                    self.assertEqual(upload_validation.validate_upload(upload), name)
                    self.assertEqual(upload.file.tell(), 0)
                else:
                    with self.assertRaises(HTTPException) as exc:
                        upload_validation.validate_upload(upload)
                    self.assertEqual(exc.exception.status_code, 400)

    def test_size_and_count_boundaries_on_both_routes(self):
        async def finish(session, *_):
            release_session(session["session_id"])
            return {"ok": True}

        self.assertEqual(upload_validation.MAX_FILE_BYTES, 50 * 1024 * 1024)
        self.assertEqual(upload_validation.MAX_FILES, 20)
        # Exercise the real multipart parser with small boundary cases.
        with patch.object(upload_validation, "MAX_FILE_BYTES", 128), patch("chat.chat_routes._chat_response", finish):
            for path in ("/knowledgebase/upload_docs", "/chat/agent_chat"):
                for count, size, status in ((1, 129, 413), (21, 1, 413), (20, 128, 200)):
                    with self.subTest(path=path, count=count, size=size):
                        files = [(f"item-{i}.txt", b"a" * size) for i in range(count)]
                        response = self.post_files(path, files)
                        self.assertEqual(response.status_code, status, response.text)
