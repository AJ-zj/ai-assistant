"""Shared limits and content checks for chat and knowledge-base uploads."""

from contextlib import aclosing
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile
from zlib import error as CompressionError

from fastapi import HTTPException
from fastapi.routing import APIRoute
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import Request

from agent import vision
from config.setting import MAX_UPLOAD_FILE_BYTES as MAX_FILE_BYTES
from knowledgebase_server.loader.load import SUPPORTED_EXTENSIONS, validate_path_component


MAX_FILES = 20
_MAX_BODY_BYTES = MAX_FILES * MAX_FILE_BYTES + 10 * 1024 * 1024
_OLE2 = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_ZIP = b"PK\x03\x04"
_BINARY_HEADERS = (
    b"MZ", b"\x7fELF", b"\x89PNG", b"\xff\xd8\xff", b"GIF87a", b"GIF89a",
    b"RIFF", _ZIP, b"PK\x05\x06", b"PK\x07\x08", _OLE2, b"%PDF-", b"\x1f\x8b",
    b"Rar!", b"7z\xbc\xaf\x27\x1c", b"\xca\xfe\xba\xbe",
)


class _UploadParser(MultiPartParser):
    """Starlette limits text fields itself. Count file bytes before spooling them."""

    def on_part_begin(self):
        super().on_part_begin()
        self.file_bytes = 0

    def on_part_data(self, data, start, end):
        if self._current_part.file is not None:
            self.file_bytes += end - start
            if self.file_bytes > MAX_FILE_BYTES:
                raise HTTPException(413, "单个文件不能超过 50 MiB")
        super().on_part_data(data, start, end)

    def on_headers_finished(self):
        try:
            super().on_headers_finished()
        except MultiPartException:
            if self._current_files > self.max_files:
                raise HTTPException(413, "一次最多上传 20 个文件") from None
            raise


async def parse_upload_form(request: Request):
    async def chunks():
        received = 0
        async for chunk in request.stream():
            received += len(chunk)
            if received > _MAX_BODY_BYTES:
                raise HTTPException(413, "上传请求过大")
            yield chunk

    async with aclosing(chunks()) as stream:
        try:
            return await _UploadParser(request.headers, stream, max_files=MAX_FILES, max_fields=10).parse()
        except MultiPartException as exc:
            raise HTTPException(400, exc.message) from exc


class UploadRoute(APIRoute):
    """Apply upload limits before FastAPI extracts its File and Form parameters."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def handle(request):
            if request.headers.get("content-type", "").partition(";")[0].strip().lower() == "multipart/form-data":
                request._form = await parse_upload_form(request)
            return await handler(request)

        return handle


def _valid_office(content: bytes, suffix: str) -> bool:
    if not content.startswith(_ZIP):
        return False
    main, family, root = (
        ("word/document.xml", "wordprocessingml", "document")
        if suffix == ".docx" else ("xl/workbook.xml", "spreadsheetml", "workbook")
    )
    package = "http://schemas.openxmlformats.org/package/2006"
    office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
    kind = "document" if suffix == ".docx" else "sheet"
    mime = f"application/vnd.openxmlformats-officedocument.{family}.{kind}.main+xml"
    try:
        with ZipFile(BytesIO(content)) as archive:
            parts = archive.infolist()
            if (len({part.filename for part in parts}) != len(parts)
                    or sum(part.file_size for part in parts) > 4 * MAX_FILE_BYTES):
                return False
            if any(archive.getinfo(path).file_size > 4 * 1024 * 1024
                   for path in ("[Content_Types].xml", "_rels/.rels")):
                return False
            # Measure actual decompressed bytes instead of trusting spoofable ZIP header sizes.
            budget = 4 * MAX_FILE_BYTES
            consumed = 0
            for part in parts:
                if part.is_dir():
                    continue
                with archive.open(part) as stream:
                    while chunk := stream.read(65536):
                        consumed += len(chunk)
                        if consumed > budget:
                            return False
            types = ElementTree.fromstring(archive.read("[Content_Types].xml"))
            rels = ElementTree.fromstring(archive.read("_rels/.rels"))
            has_type = any(
                item.get("PartName") == "/" + main and item.get("ContentType") == mime
                for item in types.findall(f"{{{package}/content-types}}Override")
            )
            has_document = any(
                item.get("Type") == office and item.get("Target", "").lstrip("/") == main
                and item.get("TargetMode", "Internal") == "Internal"
                for item in rels.findall(f"{{{package}/relationships}}Relationship")
            )
            if not (has_type and has_document):
                return False
            with archive.open(main) as document:
                elements = ElementTree.iterparse(document)
                for _, element in elements:
                    element.clear()
                return elements.root.tag == f"{{http://schemas.openxmlformats.org/{family}/2006/main}}{root}"
    except (BadZipFile, KeyError, ElementTree.ParseError, ValueError, RuntimeError, EOFError, OSError, CompressionError):
        return False


def _valid_text(content: bytes) -> bool:
    if b"\0" in content or content.startswith(_BINARY_HEADERS):
        return False
    for encoding in ("utf-8", "gb18030"):
        try:
            content.decode(encoding)
            return True
        except UnicodeDecodeError:
            continue
    return False


def validate_document(filename: str, content: bytes) -> None:
    """The same double check used on uploads: extension AND content signature.

    Reused by local-file connectors and index rebuilds so a local path can never
    bypass the checks applied to an HTTP upload.
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(400, "不支持的文件格式")
    if suffix == ".pdf":
        valid = content.startswith(b"%PDF-")
    elif suffix in {".docx", ".xlsx"}:
        valid = _valid_office(content, suffix)
    elif suffix == ".xls":
        valid = content.startswith(_OLE2)
        # Raw BIFF workbooks can predate the OLE container.
        if not valid and content[:2] in {b"\x09\x00", b"\x09\x02", b"\x09\x04", b"\x09\x08"}:
            import xlrd

            try:
                with xlrd.open_workbook(file_contents=content, on_demand=True):
                    valid = True
            except Exception:
                valid = False
    else:
        valid = _valid_text(content)
    if not valid:
        raise HTTPException(400, "文件内容与扩展名不符或文件结构损坏")


def validate_upload(file: UploadFile, *, allow_images: bool = False) -> str:
    """Check a spooled part before parsing, indexing or sending it to a model."""
    try:
        filename = validate_path_component(file.filename or "")
    except ValueError as exc:
        raise HTTPException(400, "上传文件名称无效") from exc
    suffix = Path(filename).suffix.lower()
    is_image = allow_images and suffix in vision.IMAGE_EXTENSIONS
    if suffix not in SUPPORTED_EXTENSIONS and not is_image:
        raise HTTPException(400, "不支持的文件格式")
    if file.size is not None and file.size > MAX_FILE_BYTES:
        raise HTTPException(413, "单个文件不能超过 50 MiB")
    content = file.file.read(MAX_FILE_BYTES + 1)
    file.file.seek(0)
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(413, "单个文件不能超过 50 MiB")
    if is_image:
        try:
            vision.validate_image(content, filename)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return filename
    validate_document(filename, content)
    return filename
