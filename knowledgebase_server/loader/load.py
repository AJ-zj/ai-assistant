"""Document parsing and local text splitting."""

import logging
import ntpath
import re
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from math import ceil
from pathlib import Path

import pymupdf
from fastapi import HTTPException
from langchain_core.documents import Document

from agent import vision

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".txt", ".md", ".csv", ".docx", ".xlsx", ".xls"})
_EXCEL_MAX_ROWS = 2000
_EXCEL_MAX_COLUMNS = 50
_OCR_DPI = 144
_OCR_MAX_PIXELS = 16 * 1024 * 1024
_OCR_PROMPT = "请完整识别并按阅读顺序转录这页文档中的所有文字、表格与关键数字。"
_INVALID_PATH_CHARACTERS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED_NAMES = re.compile(
    r"(?i)^(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])$"
)
_BOUNDARIES = tuple(re.compile(pattern) for pattern in (
    r"\n[ \t]*\n+",
    r"(?m)^(?=#{1,6}[ \t])",
    (
        r'[。！？!?]+[”"\u2019\x27）)\]]*'
        r"|(?<!\bFig)(?<!\bEq)(?<!\bEqs)(?<!\bSec)(?<!\bRef)(?<!\bRefs)"
        r"(?<!\bTab)(?<!\bNo)(?<!\bNos)(?<!\bVol)(?<!\bpp)(?<!\bDr)(?<!\bProf)"
        r"(?<!\bMr)(?<!\bMs)(?<!\bvs)(?<!\bal)(?<!\bca)(?<!\bapprox)(?<!\bi\.e)"
        r"(?<!\be\.g)(?<!\betc)(?<!\b[A-Z])"
        r'(?<=[\w%°\)"”\u2019\x27\]])\.(?:[”"\u2019\x27）)\]]*)(?=\s|$)'
    ),
    r'[；;]+[”"\u2019\x27）)\]]*(?=\s|$)',
    r"\n",
    r"[，,](?=\s|$|[\u3400-\u4dbf\u4e00-\u9fff])",
    r"[ \t]+",
))
_STRONG_BOUNDARY_COUNT = 3
_SENTENCE_BREAK = re.compile(
    r'[。！？!?]+[”"\u2019\x27）)\]]*\s*'
    r"|(?<!\bFig)(?<!\bEq)(?<!\bEqs)(?<!\bSec)(?<!\bRef)(?<!\bRefs)"
    r"(?<!\bTab)(?<!\bNo)(?<!\bNos)(?<!\bVol)(?<!\bpp)(?<!\bDr)(?<!\bProf)"
    r"(?<!\bMr)(?<!\bMs)(?<!\bvs)(?<!\bal)(?<!\bca)(?<!\bapprox)(?<!\bi\.e)"
    r"(?<!\be\.g)(?<!\betc)(?<!\b[A-Z])"
    r'(?<=[\w%°\)"”\u2019\x27\]])\.(?:[”"\u2019\x27）)\]]*)(?:\s+|$)'
    r"|\n[ \t]*\n+"
)
_WHITESPACE_BREAK = re.compile(r"\s+")
_PDF_LIGATURES = str.maketrans({
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi",
    "\ufb04": "ffl", "\ufb05": "ft", "\ufb06": "st",
    "\u00ad": "", "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "",
})
_HYPHEN_PREFIXES = frozenset({
    "non", "multi", "self", "two", "one", "three", "four", "five", "high", "low", "fast",
    "long", "short", "real", "open", "large", "small", "upper", "lower", "cut", "physics",
    "lithium", "data", "state", "half", "full", "cross", "pre", "post", "sub", "inter",
    "anti", "quasi", "run", "ampere", "over", "under", "well", "ill", "mid", "bi", "co",
})
_PDF_TERMINAL_END = re.compile(r'[。！？.!?：:；;…][”"\u2019\x27）)\]]*$')
_PDF_NOISE_STAMP = re.compile(r"^[0-9():,;.\-|\s]{6,}$")
_PDF_LIST_START = re.compile(r"^(?:[•·\-*]\s+|\d+[.)、]\s+|\([a-z0-9]\)\s+|#{1,6}\s)")
_CJK_BOUNDARY_CHAR = r"[\u3400-\u4dbf\u4e00-\u9fff]"


def validate_path_component(name: str) -> str:
    """Validate a single local path component on both Windows and POSIX."""
    if (
        not name
        or name in {".", ".."}
        or name[-1] in ". "
        or _INVALID_PATH_CHARACTERS.search(name)
        or _RESERVED_NAMES.fullmatch(name.split(".", 1)[0])
    ):
        raise ValueError("文件名或知识库名包含非法字符")
    return name


def safe_filename(name: str) -> str:
    """Remove client-provided path components before choosing a filename."""
    return validate_path_component(ntpath.basename(name))


def _excel_table(rows: Iterable[Sequence[object]], *, truncated: bool) -> str:
    table = []
    width = 0
    for index, row in enumerate(rows):
        if index == _EXCEL_MAX_ROWS:
            truncated = True
            break
        if any(value is not None and value != "" for value in row[_EXCEL_MAX_COLUMNS:]):
            truncated = True
        cells = [
            " ".join(str(value).split()).replace("\\", "\\\\").replace("|", "\\|")
            if value is not None else ""
            for value in row[:_EXCEL_MAX_COLUMNS]
        ]
        while cells and not cells[-1]:
            cells.pop()
        if cells:
            width = max(width, len(cells))
            table.append(cells)

    lines = ["| " + " | ".join(row + [""] * (width - len(row))) + " |" for row in table]
    if lines:
        lines.insert(1, "| " + " | ".join(["---"] * width) + " |")
    if truncated:
        if lines:
            lines.append("")
        lines.append(f"（工作表已截断，仅读取前 {_EXCEL_MAX_ROWS} 行、{_EXCEL_MAX_COLUMNS} 列）")
    return "\n".join(lines)


def _xlsx_sheets(path: Path) -> Iterator[tuple[str, str]]:
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True, keep_links=False)
    try:
        for sheet in workbook.worksheets:
            truncated = (sheet.max_row or 0) > _EXCEL_MAX_ROWS or (sheet.max_column or 0) > _EXCEL_MAX_COLUMNS
            rows = sheet.iter_rows(
                max_row=_EXCEL_MAX_ROWS + 1, max_col=_EXCEL_MAX_COLUMNS + 1, values_only=True,
            )
            yield sheet.title, _excel_table(rows, truncated=truncated)
    finally:
        workbook.close()


def _xls_sheets(path: Path) -> Iterator[tuple[str, str]]:
    import xlrd

    with xlrd.open_workbook(str(path), on_demand=True, ragged_rows=True) as workbook:
        def display_value(cell):
            if cell.ctype == xlrd.XL_CELL_DATE:
                return xlrd.xldate_as_datetime(cell.value, workbook.datemode)
            if cell.ctype == xlrd.XL_CELL_BOOLEAN:
                return bool(cell.value)
            if cell.ctype == xlrd.XL_CELL_ERROR:
                return xlrd.error_text_from_code.get(cell.value, "#ERROR!")
            return cell.value

        for index in range(workbook.nsheets):
            sheet = workbook.sheet_by_index(index)
            truncated = sheet.nrows > _EXCEL_MAX_ROWS or sheet.ncols > _EXCEL_MAX_COLUMNS
            rows = (
                [display_value(cell) for cell in sheet.row_slice(row, end_colx=_EXCEL_MAX_COLUMNS)]
                for row in range(min(sheet.nrows, _EXCEL_MAX_ROWS))
            )
            name, content = sheet.name, _excel_table(rows, truncated=truncated)
            workbook.unload_sheet(index)
            yield name, content


def _ocr_page(page: pymupdf.Page, filename: str) -> str:
    try:
        if not page.get_images():
            return ""
        rect = page.rect
        if ceil(rect.width * _OCR_DPI / 72) * ceil(rect.height * _OCR_DPI / 72) > _OCR_MAX_PIXELS:
            return ""
        image = page.get_pixmap(dpi=_OCR_DPI).tobytes("png")
        text = vision.describe_image_bytes(image, filename, prompt=_OCR_PROMPT).strip()
        return "" if vision.is_vision_notice(text) else text
    except Exception as exc:
        logger.warning("PDF 页面 OCR 失败 (%s)", type(exc).__name__)
        return ""


def _clean_pdf_block(text: str) -> str:
    """Normalize ligatures, wrapped hyphens and hard line breaks inside a PDF text block."""
    text = text.translate(_PDF_LIGATURES)
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return ""
    # Drop rotated figure-axis strings (e.g., stacked 1-3 char ticks) and margin stamps.
    if len(lines) >= 4 and sum(len(line) <= 3 for line in lines) >= len(lines) * 0.75:
        return ""
    if len(lines) == 1 and _PDF_NOISE_STAMP.fullmatch(lines[0]):
        return ""
    merged = [lines[0]]
    for nxt in lines[1:]:
        prev = merged[-1]
        if prev.endswith("-") and re.search(r"[A-Za-z]{2,}-$", prev) and re.match(r"^[a-z]{2,}", nxt):
            token = prev.rsplit(None, 1)[-1]
            stem = token[:-1].casefold()
            keep_hyphen = ("-" in token[:-1]) or (stem in _HYPHEN_PREFIXES)
            merged[-1] = (prev if keep_hyphen else prev[:-1]) + nxt
            continue
        if (
            not _PDF_TERMINAL_END.search(prev)
            and not _PDF_LIST_START.match(nxt)
            and (
                len(prev) >= 30
                or prev.endswith((",", "，", ";", "；"))
                or bool(re.match(r"^[a-z0-9(\[,，、；;）)]", nxt))
            )
        ):
            separator = (
                ""
                if (re.search(_CJK_BOUNDARY_CHAR + r"$", prev) and re.match(_CJK_BOUNDARY_CHAR, nxt))
                else " "
            )
            merged[-1] = prev + separator + nxt
        else:
            merged.append(nxt)
    return "\n".join(merged)


def _extract_pdf_page_text(page: pymupdf.Page, flags: int) -> tuple[list[tuple[str, tuple | None, bool]], dict]:
    height = page.rect.height or 800.0
    blocks = []
    signatures = {}
    for block in page.get_text("blocks", flags=flags):
        if block[6] != 0:
            continue
        cleaned = _clean_pdf_block(block[4])
        if not cleaned:
            continue
        top_edge = block[1] < height * 0.06
        bottom_edge = block[3] > height * 0.94
        signature = None
        if (top_edge or bottom_edge) and len(cleaned) < 140:
            signature = ("T" if top_edge else "B", re.sub(r"\b\d+\b", "#", cleaned))
            signatures[signature] = signatures.get(signature, 0) + 1
        blocks.append((cleaned, signature, top_edge))
    if not blocks:
        raw = _clean_pdf_block(page.get_text("text", flags=flags))
        if raw:
            blocks.append((raw, None, False))
    return blocks, signatures


def _pdf_documents(path: Path, metadata: dict) -> list[Document]:
    documents = []
    can_ocr = None
    flags = pymupdf.TEXTFLAGS_TEXT | getattr(pymupdf, "TEXT_DEHYPHENATE", 0)
    with pymupdf.open(path) as pdf:
        extracted_pages = []
        edge_counts = {}
        for number, page in enumerate(pdf, start=1):
            page_metadata = {**metadata, "page": number}
            blocks, signatures = _extract_pdf_page_text(page, flags)
            for sig, count in signatures.items():
                edge_counts[sig] = edge_counts.get(sig, 0) + count
            plain_len = sum(len(text.strip()) for text, _, _ in blocks)
            if can_ocr is not False and plain_len < 20:
                if can_ocr is None:
                    can_ocr = vision.vision_available()
                if can_ocr:
                    recognized = _ocr_page(page, f"page-{number}.png")
                    if recognized:
                        blocks = [(recognized, None, False)]
                        page_metadata["ocr"] = True
            extracted_pages.append((blocks, page_metadata))

        for number, (blocks, page_metadata) in enumerate(extracted_pages, start=1):
            kept = [
                text for text, signature, top_edge in blocks
                if not (signature and edge_counts.get(signature, 0) >= 3 and (not top_edge or number > 1))
            ]
            # Fallback to unfiltered blocks if edge filtering removed everything on a sparse page.
            if not kept and blocks:
                kept = [text for text, _, _ in blocks]
            joined = []
            for block in kept:
                if (
                    joined
                    and not _PDF_TERMINAL_END.search(joined[-1])
                    and len(joined[-1]) >= 40
                    and not _PDF_LIST_START.match(block)
                    and re.match(r"^[a-z0-9(\[]", block)
                ):
                    joined[-1] = joined[-1] + " " + block
                else:
                    joined.append(block)
            documents.append(Document(page_content="\n\n".join(joined), metadata=page_metadata))
    return documents


class DataLoader:
    def load_file(self, file_path: str | Path, *, source: str | None = None) -> list[Document]:
        path = Path(file_path)
        extension = path.suffix.lower()
        metadata = {"source": source if source is not None else path.name}
        if extension == ".pdf":
            return _pdf_documents(path, metadata)
        if extension in {".txt", ".md", ".csv"}:
            content = path.read_bytes()
            for encoding in ("utf-8", "utf-8-sig", "gb18030"):
                try:
                    return [Document(
                        page_content=content.decode(encoding).removeprefix("\ufeff"),
                        metadata=metadata,
                    )]
                except UnicodeDecodeError:
                    continue
            raise HTTPException(status_code=400, detail="无法识别文件编码")
        if extension == ".docx":
            try:
                from docx import Document as WordDocument
                from docx.text.paragraph import Paragraph
            except ImportError as exc:
                raise HTTPException(status_code=400, detail="当前环境未安装 python-docx") from exc
            document = WordDocument(path)
            blocks = (
                document.iter_inner_content() if hasattr(document, "iter_inner_content")
                else [*document.paragraphs, *document.tables]
            )
            lines = []
            for block in blocks:
                if isinstance(block, Paragraph):
                    lines.append(block.text)
                else:
                    lines.extend("\t".join(cell.text for cell in row.cells) for row in block.rows)
            return [Document(page_content="\n".join(lines), metadata=metadata)]
        if extension in {".xlsx", ".xls"}:
            sheets = _xlsx_sheets(path) if extension == ".xlsx" else _xls_sheets(path)
            try:
                return [
                    Document(page_content=content, metadata={**metadata, "sheet": sheet, "page": number})
                    for number, (sheet, content) in enumerate(sheets, start=1) if content
                ]
            except ImportError as exc:
                package = "openpyxl" if extension == ".xlsx" else "xlrd"
                raise HTTPException(status_code=400, detail=f"当前环境未安装 {package}") from exc
        raise HTTPException(status_code=400, detail=f"不支持的文件格式：{extension}")


def _repair_pdf_page_breaks(docs: list[Document], max_carry: int) -> list[Document]:
    """Move an incomplete trailing prose clause to the next PDF page when it continues in lowercase."""
    repaired = [Document(page_content=doc.page_content, metadata=dict(doc.metadata)) for doc in docs]
    for index in range(len(repaired) - 1):
        curr, nxt = repaired[index], repaired[index + 1]
        if (
            curr.metadata.get("source") != nxt.metadata.get("source")
            or curr.metadata.get("page") is None
            or nxt.metadata.get("page") is None
            or "sheet" in curr.metadata
            or "sheet" in nxt.metadata
        ):
            continue
        curr_text = curr.page_content.rstrip()
        nxt_text = nxt.page_content.lstrip()
        if (
            not curr_text
            or not nxt_text
            or _PDF_TERMINAL_END.search(curr_text)
            or not re.match(r"^[a-z]", nxt_text)
        ):
            continue
        breaks = list(_SENTENCE_BREAK.finditer(curr_text))
        if not breaks:
            continue
        tail_start = breaks[-1].end()
        tail = curr_text[tail_start:].strip()
        head = curr_text[:tail_start].rstrip()
        if head and 0 < len(tail) <= max_carry and "\n\n" not in tail:
            curr.page_content = head
            nxt.page_content = f"{tail} {nxt_text}"
    return repaired


def _next_overlap_start(
    content: str,
    prev_start: int,
    chunk_end: int,
    chunk_size: int,
    overlap: int,
    sentence_starts: list[int],
    ws_starts: list[int],
) -> int:
    """Keep the previous chunk's overlap tail while avoiding mid-word or mid-sentence starts."""
    if overlap <= 0:
        return chunk_end
    target = chunk_end - overlap
    if target <= prev_start:
        return chunk_end

    # Snap backward within a bounded lookback window so content[target:chunk_end]
    # (the exact [-overlap:] tail) stays inside the next chunk, while aligning its start.
    sentence_floor = max(prev_start + 1, chunk_end - min(chunk_size // 2, max(overlap * 3, overlap + 80)))
    sentence_idx = bisect_right(sentence_starts, target) - 1
    if sentence_idx >= 0 and sentence_starts[sentence_idx] >= sentence_floor:
        return sentence_starts[sentence_idx]

    if target > 0 and not content[target - 1].isspace():
        word_idx = bisect_right(ws_starts, target) - 1
        if word_idx >= 0 and ws_starts[word_idx] >= max(prev_start + 1, target - 48):
            return ws_starts[word_idx]
    return target


def split_documents(
    docs: list[Document], chunk_size: int = 400, overlap: int = 60
) -> list[Document]:
    """Prefer paragraphs and sentences with word/sentence-aligned overlap."""
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("切片长度必须为正，且重叠长度必须小于切片长度")

    chunks: list[Document] = []
    for doc in _repair_pdf_page_breaks(docs, max(120, chunk_size // 2)):
        content = doc.page_content.strip()
        if not content:
            continue
        boundaries = [
            [match.end() for match in pattern.finditer(content)] for pattern in _BOUNDARIES
        ]
        strong_boundaries = boundaries[:_STRONG_BOUNDARY_COUNT]
        weak_boundaries = boundaries[_STRONG_BOUNDARY_COUNT:]
        sentence_starts = [match.end() for match in _SENTENCE_BREAK.finditer(content)]
        ws_starts = [match.end() for match in _WHITESPACE_BREAK.finditer(content)]

        start = 0
        while start < len(content):
            while start < len(content) and content[start] in " \t\r\n":
                start += 1
            if start >= len(content):
                break
            end = min(start + chunk_size, len(content))
            if end < len(content):
                min_strong = start + max(overlap + 1, chunk_size // 3)
                min_any_sentence = start + overlap + 1
                min_weak = start + max(overlap + 1, chunk_size // 2)
                chosen = None
                for minimum_end, group in (
                    (min_strong, strong_boundaries),
                    (min_any_sentence, strong_boundaries),
                    (min_weak, weak_boundaries),
                ):
                    for positions in group:
                        candidate = bisect_right(positions, end) - 1
                        if candidate >= 0 and positions[candidate] >= minimum_end:
                            chosen = positions[candidate]
                            break
                    if chosen is not None:
                        break
                if chosen is not None:
                    end = chosen
            text = content[start:end].rstrip()
            actual_end = start + len(text)
            if text:
                chunks.append(Document(
                    page_content=text,
                    metadata={**doc.metadata, "chunk_index": len(chunks)},
                ))
            if end >= len(content):
                break
            next_start = _next_overlap_start(
                content, start, actual_end if text else end, chunk_size, overlap, sentence_starts, ws_starts,
            )
            start = next_start if next_start > start else end
    return chunks


data_loader = DataLoader()
