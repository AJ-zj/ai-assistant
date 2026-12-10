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
    r"[。！？!?]+|(?<=\w)\.(?=\s|$)",
    r"\n",
    r"[ \t]",
))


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


def _pdf_documents(path: Path, metadata: dict) -> list[Document]:
    documents = []
    can_ocr = None
    with pymupdf.open(path) as pdf:
        for number, page in enumerate(pdf, start=1):
            page_metadata = {**metadata, "page": number}
            text = page.get_text()
            if can_ocr is not False and len(text.strip()) < 20:
                if can_ocr is None:
                    can_ocr = vision.vision_available()
                if can_ocr:
                    recognized = _ocr_page(page, f"page-{number}.png")
                    if recognized:
                        text = recognized
                        page_metadata["ocr"] = True
            documents.append(Document(page_content=text, metadata=page_metadata))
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


def split_documents(
    docs: list[Document], chunk_size: int = 400, overlap: int = 60
) -> list[Document]:
    """Prefer paragraphs and sentences, falling back to exact character windows."""
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("切片长度必须为正，且重叠长度必须小于切片长度")

    chunks: list[Document] = []
    for doc in docs:
        content = doc.page_content.strip()
        if not content:
            continue
        boundaries = [
            [match.end() for match in pattern.finditer(content)] for pattern in _BOUNDARIES
        ]
        start = 0
        while start < len(content):
            end = min(start + chunk_size, len(content))
            if end < len(content):
                minimum_end = start + max(overlap + 1, chunk_size // 2)
                for positions in boundaries:
                    candidate = bisect_right(positions, end) - 1
                    if candidate >= 0 and positions[candidate] >= minimum_end:
                        end = positions[candidate]
                        break
            text = content[start:end]
            if text.strip():
                chunks.append(Document(
                    page_content=text,
                    metadata={**doc.metadata, "chunk_index": len(chunks)},
                ))
            if end == len(content):
                break
            start = end - overlap
    return chunks


data_loader = DataLoader()
