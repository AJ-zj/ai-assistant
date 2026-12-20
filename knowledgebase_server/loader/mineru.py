"""Optional MinerU PDF parsing with page-aware Markdown block documents.

MinerU is only used for real documents: small fixtures, unit tests and offline
runs keep the fast PyMuPDF path. Any failure degrades silently to that path.
"""

import hashlib
import html
import json
import logging
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import pymupdf
from langchain_core.documents import Document

from config.setting import FILE_STORAGE_DIR, get_env

_LOG = logging.getLogger(__name__)
_SKIP_BLOCK_TYPES = frozenset({
    "header", "footer", "page_number", "page_footnote", "aside_text", "equation",
})
_CAPTION_KEYS = ("table_caption", "chart_caption", "image_caption", "caption")
_NOISE_MIN_BYTES = 256 * 1024
_NOISE_MIN_PAGES = 4


def _flag(name: str, default: bool) -> bool:
    value = get_env(name)
    if not value:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _binary(mode: str) -> list[str] | None:
    mineru = get_env("MINERU_BIN") or shutil.which("mineru")
    if mode == "remote":
        return [mineru] if mineru else None
    kit = get_env("MINERU_KIT_BIN") or shutil.which("mineru-kit")
    if kit:
        return [kit]
    return [mineru] if mineru else None


def _suffix(mode: str) -> str:
    binary = _binary(mode)
    if binary and Path(binary[0]).name.lower().startswith("mineru-kit"):
        return ".zip"
    return ".md"


def _page_count(path: Path) -> int:
    try:
        with pymupdf.open(path) as pdf:
            return pdf.page_count
    except Exception:
        return 0


def should_parse(path: Path) -> bool:
    """MinerU is for substantive PDFs only; tiny fixtures stay on PyMuPDF."""
    if not _flag("MINERU_ENABLED", True):
        return False
    if path.stat().st_size < int(get_env("MINERU_MIN_BYTES", str(_NOISE_MIN_BYTES)) or _NOISE_MIN_BYTES):
        return False
    pages = _page_count(path)
    if pages < int(get_env("MINERU_MIN_PAGES", str(_NOISE_MIN_PAGES)) or _NOISE_MIN_PAGES):
        return False
    return _binary(get_env("MINERU_MODE", "local") or "local") is not None


def _cache_path(pdf: Path, suffix: str) -> Path:
    root = Path(get_env("MINERU_CACHE_DIR") or Path(FILE_STORAGE_DIR) / ".mineru_cache")
    root.mkdir(parents=True, exist_ok=True)
    with pdf.open("rb") as handle:
        key = hashlib.file_digest(handle, "sha256").hexdigest()
    return root / f"{key}{suffix}"


def _run(pdf: Path, output: Path, mode: str) -> bool:
    binary = _binary(mode)
    if binary is None:
        return False
    timeout = int(get_env("MINERU_TIMEOUT", "600") or 600)
    if output.suffix == ".zip":
        command = [*binary, "parse", str(pdf), "-p", "all", "-f", "zip", "-o", str(output)]
    else:
        command = [*binary, "parse", str(pdf)]
        if mode == "remote":
            command.append("--remote")
        command.extend(["-p", "all", "-f", "markdown", "--wait", str(timeout), "-o", str(output)])
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        _LOG.warning("MinerU 调用失败（%s），回退 PyMuPDF", type(exc).__name__)
        return False
    if completed.returncode != 0 or not output.is_file() or output.stat().st_size == 0:
        _LOG.warning("MinerU 未生成输出（%s），回退 PyMuPDF", completed.returncode)
        return False
    return True


def _text(value) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return " ".join(part for item in value if (part := _text(item))).strip()
    if isinstance(value, dict):
        return _text(value.get("content"))
    return ""


def _table_text(value) -> str:
    if isinstance(value, str):
        rows = re.sub(r"(?i)</t[dh]>", " | ", value)
        rows = re.sub(r"(?i)</tr>", "\n", rows)
        rows = re.sub(r"(?i)<br\s*/?>", " ", rows)
        return html.unescape(re.sub(r"<[^>]+>", "", rows)).strip()
    if isinstance(value, list):
        return "\n".join(part for item in value if (part := _table_text(item)))
    if isinstance(value, dict):
        return _table_text(value.get("content"))
    return ""


def _block_text(block: dict) -> tuple[str, str]:
    """Return ``(kind, text)`` for a MinerU layout block."""
    kind = str(block.get("type") or "")
    content = block.get("content")
    if kind == "table":
        parts = []
        for item in content if isinstance(content, list) else []:
            text = _table_text(item)
            if text:
                parts.append(text)
        return "table", "\n".join(parts)
    if kind in {"chart", "image"}:
        captions = []
        for item in content if isinstance(content, list) else []:
            if isinstance(item, dict) and item.get("type") in _CAPTION_KEYS:
                text = _text(item.get("content"))
                if text:
                    captions.append(text)
        return "caption", "\n".join(captions)
    return "text", _text(content)


def _documents_from_middle_json(payload: dict, source: str) -> list[Document]:
    documents = []
    section = None
    for page in payload.get("pages") or []:
        page_number = int(page.get("page_idx", 0)) + 1
        for block in page.get("blocks") or []:
            kind = str(block.get("type") or "")
            if kind in _SKIP_BLOCK_TYPES:
                continue
            if kind == "paragraph_title":
                title = _text(block.get("content"))
                if not title:
                    continue
                section = title
                documents.append(Document(
                    page_content=f"{'#' * int(block.get('level') or 2)} {title}",
                    metadata={"source": source, "page": page_number, "heading": True,
                              "level": int(block.get("level") or 2), "section": title},
                ))
                continue
            if kind == "doc_title":
                title = _text(block.get("content"))
                if title:
                    documents.append(Document(
                        page_content=title,
                        metadata={"source": source, "page": page_number, "title": True},
                    ))
                continue
            block_kind, text = _block_text(block)
            if not text:
                continue
            metadata = {"source": source, "page": page_number}
            if section:
                metadata["section"] = section
            if block_kind != "text":
                metadata["block"] = block_kind
            documents.append(Document(page_content=text, metadata=metadata))
    return documents


def _paragraphs(markdown: str) -> list[str]:
    blocks = [
        line for line in (part.strip() for part in re.split(r"\n\s*\n+", markdown))
        if line and not line.startswith(("![", "<img", "<!--"))
    ]
    return blocks


def _documents_from_markdown(markdown: str, source: str, page_texts: list[str]) -> list[Document]:
    """Attach approximate pages when only Markdown is available (remote mode)."""
    normalized = [re.sub(r"\s+", " ", text).casefold() for text in page_texts]
    documents = []
    section = None
    for block in _paragraphs(markdown):
        heading = re.match(r"^(#{1,6})\s+(.+)$", block)
        page_number = 1
        probe = re.sub(r"\s+", " ", re.sub(r"^#{1,6}\s+", "", block)).casefold()[:80]
        if probe:
            for index, text in enumerate(normalized, start=1):
                if probe in text:
                    page_number = index
                    break
            else:
                tail = probe[-40:]
                for index, text in enumerate(normalized, start=1):
                    if tail and tail in text:
                        page_number = index
                        break
        if heading:
            section = heading.group(2).strip()
            documents.append(Document(
                page_content=block,
                metadata={"source": source, "page": page_number, "heading": True,
                          "level": len(heading.group(1)), "section": section},
            ))
            continue
        metadata = {"source": source, "page": page_number}
        if section:
            metadata["section"] = section
        documents.append(Document(page_content=block, metadata=metadata))
    return documents


def _page_texts(pdf: Path) -> list[str]:
    try:
        with pymupdf.open(pdf) as document:
            return [page.get_text() for page in document]
    except Exception:
        return []


def parse_pdf(path: Path, metadata: dict) -> list[Document] | None:
    """Return page-aware paragraph documents, or ``None`` to use PyMuPDF."""
    if not should_parse(path):
        return None
    source = str(metadata.get("source") or path.name)
    mode = get_env("MINERU_MODE", "local") or "local"
    suffix = _suffix(mode)
    cache = _cache_path(path, suffix)
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.is_file():
        try:
            with tempfile.TemporaryDirectory(prefix=".mineru-", dir=cache.parent) as directory:
                produced = Path(directory) / f"result{suffix}"
                if not _run(path, produced, mode):
                    return None
                produced.replace(cache)
        except OSError as exc:
            logger.warning("MinerU 缓存写入失败，回退 PyMuPDF（%s）", type(exc).__name__)
            return None
    try:
        if suffix == ".md":
            documents = _documents_from_markdown(
                cache.read_text(encoding="utf-8"), source, _page_texts(path)
            )
        else:
            with zipfile.ZipFile(cache) as archive:
                middle = next((name for name in archive.namelist() if name.endswith("middle_json.json")), None)
                if middle is None:
                    markdown = next((name for name in archive.namelist() if name.endswith("markdown.md")), None)
                    if markdown is None:
                        return None
                    documents = _documents_from_markdown(
                        archive.read(markdown).decode("utf-8", "replace"), source, _page_texts(path)
                    )
                else:
                    documents = _documents_from_middle_json(
                        json.loads(archive.read(middle).decode("utf-8")), source
                    )
    except (OSError, ValueError, zipfile.BadZipFile, KeyError) as exc:
        _LOG.warning("MinerU 输出无法解析（%s），回退 PyMuPDF", type(exc).__name__)
        return None
    if not documents or not any(doc.metadata.get("page") for doc in documents):
        return None
    return documents
