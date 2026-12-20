"""MinerU integration: page-aware output, cache use and graceful fallback."""

import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import pymupdf

from knowledgebase_server.loader import mineru
from knowledgebase_server.loader.load import DataLoader


def _pdf(path: Path, pages: int = 2) -> Path:
    with pymupdf.open() as document:
        for number in range(pages):
            document.new_page().insert_text((40, 40), f"Page {number + 1} fixture")
        document.save(path)
    return path


def _middle_json() -> dict:
    return {
        "pages": [
            {"page_idx": 0, "blocks": [
                {"type": "text", "content": [{"type": "text", "content": "Article"}]},
                {"type": "text", "content": [{"type": "text", "content": "https://doi.org/10.1000/demo"}]},
                {"type": "text", "content": [{"type": "text", "content":
                    "Accurate state-of-health estimation is critical. It remains challenging. "
                    "We propose a physics-informed neural network. The MAPE is 0.87%."}]},
                {"type": "text", "content": [{"type": "text", "content":
                    "In recent years, lithium-ion batteries are widely used."}]},
            ]},
            {"page_idx": 1, "blocks": [
                {"type": "paragraph_title", "level": 2,
                 "content": [{"type": "text", "content": "Results"}]},
                {"type": "text", "content": [{"type": "text", "content":
                    "Our PINN estimates SOH accurately across datasets."}]},
                {"type": "table", "content": [
                    {"type": "table_caption", "content": [{"type": "text", "content": "Table 1 | Datasets"}]},
                    {"type": "table_body", "content": "<table><tr><td>XJTU</td><td>387</td></tr></table>"},
                ]},
            ]},
        ]
    }


class MinerUSupportTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="sterlet-mineru-")))
        self.enterContext(patch.dict(os.environ, {
            "MINERU_ENABLED": "1", "MINERU_CACHE_DIR": str(self.root / "cache"),
            "MINERU_MIN_BYTES": "1", "MINERU_MIN_PAGES": "1", "MINERU_MODE": "local",
        }))
        self.pdf = _pdf(self.root / "paper.pdf")

    def test_small_fixtures_skip_mineru(self):
        with patch.object(mineru, "_binary", return_value=["mineru-kit"]):
            with patch.dict(os.environ, {"MINERU_MIN_BYTES": str(10 * 1024 * 1024)}):
                self.assertFalse(mineru.should_parse(self.pdf))
            with patch.dict(os.environ, {"MINERU_MIN_PAGES": "99"}):
                self.assertFalse(mineru.should_parse(self.pdf))

    def test_cached_zip_keeps_page_section_and_table_text(self):
        with patch.object(mineru, "_binary", return_value=["mineru-kit"]):
            cache = mineru._cache_path(self.pdf, ".zip")
            cache.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(cache, "w") as archive:
                archive.writestr("middle_json.json", json.dumps(_middle_json(), ensure_ascii=False))
            documents = mineru.parse_pdf(self.pdf, {"source": "paper.pdf"})
        self.assertIsNotNone(documents)
        headings = [doc for doc in documents if doc.metadata.get("heading")]
        self.assertEqual([(doc.metadata["page"], doc.page_content) for doc in headings],
                         [(2, "## Results")])
        table = [doc for doc in documents if doc.metadata.get("block") == "table"]
        self.assertIn("Table 1 | Datasets", table[0].page_content)
        self.assertIn("XJTU", table[0].page_content)
        self.assertTrue(all(doc.metadata["page"] in (1, 2) for doc in documents))

    def test_remote_markdown_attaches_pages(self):
        cache = mineru._cache_path(self.pdf, ".md")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            "# Results\n\nOur PINN estimates SOH accurately.\n\n## Methods\n\nWe solve equations.",
            encoding="utf-8",
        )
        with (
            patch.object(mineru, "_binary", return_value=["mineru"]),
            patch.dict(os.environ, {"MINERU_MODE": "remote"}),
        ):
            documents = mineru.parse_pdf(self.pdf, {"source": "paper.pdf"})
        self.assertIsNotNone(documents)
        self.assertEqual([doc.metadata["page"] for doc in documents], [1, 1, 1, 1])

    def test_failed_command_returns_none_for_pymupdf_fallback(self):
        with (
            patch.object(mineru, "_binary", return_value=["mineru-kit"]),
            patch.object(mineru, "_run", return_value=False) as run,
        ):
            self.assertIsNone(mineru.parse_pdf(self.pdf, {"source": "paper.pdf"}))
        run.assert_called_once()

    def test_data_loader_uses_pymupdf_when_mineru_is_unavailable(self):
        with patch.object(mineru, "_run", return_value=False):
            pages = DataLoader().load_file(self.pdf, source="paper.pdf")
        self.assertEqual([page.page_content for page in pages], ["Page 1 fixture", "Page 2 fixture"])


class MinerUCacheTest(unittest.TestCase):
    def test_cache_key_is_content_addressed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf = _pdf(root / "a.pdf")
            with patch.dict(os.environ, {"MINERU_CACHE_DIR": str(root / "cache")}):
                first = mineru._cache_path(pdf, ".zip")
                second = mineru._cache_path(pdf, ".zip")
            self.assertEqual(first, second)
            self.assertEqual(first.suffix, ".zip")
            self.assertEqual(len(first.stem), 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
