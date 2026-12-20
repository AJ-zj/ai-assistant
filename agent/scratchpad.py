"""Session-isolated workspace scratchpad for DeepAgent intermediate artifacts.

Offloading bulky retrieval excerpts, draft notes, and cross-document matrices to
a bounded session folder keeps the main LangGraph message window compact while
letting the synthesizer read exact evidence back on demand.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
from pathlib import Path
from threading import Lock

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool, ToolException
from pydantic import BaseModel, Field

from auth.security import owner_id

DEFAULT_SCRATCHPAD_ROOT = Path("./temp/scratchpad")
MAX_FILE_BYTES = 128 * 1024
MAX_SESSION_BYTES = 1024 * 1024
MAX_FILES_PER_SESSION = 32
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_SESSION_LOCKS_GUARD = Lock()
_SESSION_LOCKS: dict[Path, Lock] = {}


def _session_lock(root: Path) -> Lock:
    with _SESSION_LOCKS_GUARD:
        lock = _SESSION_LOCKS.get(root)
        if lock is None:
            lock = Lock()
            _SESSION_LOCKS[root] = lock
        return lock


def _safe_segment(raw: str, fallback: str) -> str:
    candidate = (raw or "").strip()
    if _SAFE_SEGMENT_RE.fullmatch(candidate):
        return candidate
    return f"{fallback}-{hashlib.sha256(candidate.encode('utf-8')).hexdigest()[:16]}"


def _canonical_path(path: Path) -> Path:
    """Resolve symlinks/.. and normalize Windows extended-length \\\\?\\ prefixes."""
    resolved = str(path.resolve(strict=False))
    if resolved.startswith("\\\\?\\UNC\\"):
        resolved = "\\\\" + resolved[8:]
    elif resolved.startswith("\\\\?\\"):
        resolved = resolved[4:]
    return Path(resolved)


def _validate_filename(name: str) -> str:
    cleaned = (name or "").strip()
    if not _SAFE_NAME_RE.fullmatch(cleaned) or ".." in cleaned:
        raise ValueError("文件名不合法，仅允许字母、数字、点、下划线和短横线，且不得包含路径")
    return cleaned


class SessionScratchpad:
    """Bounded, traversal-safe directory storing intermediate artifacts for one session."""

    def __init__(self, session_id: str = "default", root: str | Path | None = None, owner: str | None = None):
        base = Path(root) if root is not None else DEFAULT_SCRATCHPAD_ROOT
        resolved_base = _canonical_path(base)
        owner_dir = _safe_segment(owner if owner is not None else owner_id(), "owner")
        session_dir = _safe_segment(session_id, "session")
        target = _canonical_path(resolved_base / owner_dir / session_dir)
        if not target.is_relative_to(resolved_base):
            raise ValueError("工作区路径越界")
        self.root = target

    def _path_for(self, name: str) -> Path:
        filename = _validate_filename(name)
        target = _canonical_path(self.root / filename)
        if not target.is_relative_to(self.root):
            raise ValueError("文件路径越界")
        return target

    def write(self, name: str, content: str) -> dict:
        with _session_lock(self.root):
            target = self._path_for(name)
            encoded = content.encode("utf-8")
            if len(encoded) > MAX_FILE_BYTES:
                raise ValueError(f"单文件超过上限 ({MAX_FILE_BYTES} 字节)")
            self.root.mkdir(parents=True, exist_ok=True)
            existing = [
                p for p in self.root.iterdir()
                if p.is_file() and not p.is_symlink() and not p.name.endswith(".tmp")
            ]
            if target not in existing and len(existing) >= MAX_FILES_PER_SESSION:
                raise ValueError(f"会话工作区文件数已达上限 ({MAX_FILES_PER_SESSION})")
            used_other = sum(p.stat().st_size for p in existing if p != target)
            if used_other + len(encoded) > MAX_SESSION_BYTES:
                raise ValueError(f"会话工作区总容量超过上限 ({MAX_SESSION_BYTES} 字节)")
            fd, temp_name = tempfile.mkstemp(dir=self.root, prefix=f".{target.name}.", suffix=".tmp")
            temp_path = Path(temp_name)
            try:
                with open(fd, "wb") as handle:
                    handle.write(encoded)
                temp_path.replace(target)
            finally:
                temp_path.unlink(missing_ok=True)
        return {"name": target.name, "bytes": len(encoded)}

    def read_with_meta(self, name: str, *, max_chars: int = 12_000) -> dict:
        target = self._path_for(name)
        if not target.is_file() or target.is_symlink():
            raise FileNotFoundError(f"未找到草稿文件：{target.name}")
        size = target.stat().st_size
        text = target.read_text(encoding="utf-8", errors="replace")
        truncated = len(text) > max_chars
        if truncated:
            text = text[:max_chars] + "\n[草稿内容过长，已截断]"
        return {"name": target.name, "bytes": size, "content": text, "truncated": truncated}

    def read(self, name: str, *, max_chars: int = 12_000) -> str:
        return self.read_with_meta(name, max_chars=max_chars)["content"]

    def list_files(self) -> list[dict]:
        if not self.root.is_dir():
            return []
        items = []
        for path in sorted(self.root.iterdir()):
            if path.is_file() and not path.is_symlink() and not path.name.endswith(".tmp"):
                items.append({"name": path.name, "bytes": path.stat().st_size})
        return items

    def clear(self) -> None:
        """Delete this session's isolated scratchpad directory when a session is removed."""
        with _session_lock(self.root):
            if self.root.exists() and not self.root.is_symlink():
                shutil.rmtree(self.root, ignore_errors=True)
        with _SESSION_LOCKS_GUARD:
            _SESSION_LOCKS.pop(self.root, None)

    def summary(self) -> str:
        files = self.list_files()
        if not files:
            return "当前会话工作区暂无落盘草稿。"
        return "\n".join(f"- {item['name']} ({item['bytes']} B)" for item in files)


class ScratchpadWriteInput(BaseModel):
    name: str = Field(min_length=1, max_length=80, description="草稿文件名，如 worker_1.md")
    content: str = Field(min_length=1, max_length=100_000, description="要写入的 UTF-8 文本内容")


class ScratchpadReadInput(BaseModel):
    name: str = Field(min_length=1, max_length=80, description="要读取的草稿文件名")


class ScratchpadListInput(BaseModel):
    pass


def build_scratchpad_tools(root: str | Path | None = None) -> list[StructuredTool]:
    """Create session-scoped scratchpad tools driven by config['configurable']['thread_id']."""

    def _pad(config: RunnableConfig) -> SessionScratchpad:
        configurable = config.get("configurable", {})
        thread_id = str(configurable.get("thread_id") or "default")
        pad_root = configurable.get("scratchpad_root", root)
        return SessionScratchpad(session_id=thread_id, root=pad_root)

    def write_fn(name: str, content: str, config: RunnableConfig) -> str:
        try:
            meta = _pad(config).write(name, content)
        except ValueError as exc:
            raise ToolException(str(exc)) from None
        return f"已写入工作区草稿 {meta['name']}（{meta['bytes']} 字节）。"

    def read_fn(name: str, config: RunnableConfig) -> str:
        try:
            return _pad(config).read(name)
        except (ValueError, FileNotFoundError) as exc:
            raise ToolException(str(exc)) from None

    def list_fn(config: RunnableConfig) -> str:
        return _pad(config).summary()

    return [
        StructuredTool.from_function(
            func=list_fn,
            name="scratchpad_list",
            description="列出当前会话工作区中已落盘的研究草稿文件。",
            args_schema=ScratchpadListInput,
            metadata={"risk": "low", "read_only": True, "approval_policy": "auto"},
            handle_tool_error=True,
        ),
        StructuredTool.from_function(
            func=read_fn,
            name="scratchpad_read",
            description="读取当前会话工作区中指定的研究草稿或检索原文。",
            args_schema=ScratchpadReadInput,
            metadata={"risk": "low", "read_only": True, "approval_policy": "auto"},
            handle_tool_error=True,
            handle_validation_error=True,
        ),
        StructuredTool.from_function(
            func=write_fn,
            name="scratchpad_write",
            description="将大段检索笔记、对比矩阵或阶段草稿写入当前会话工作区（隔离且仅当前会话可见）。",
            args_schema=ScratchpadWriteInput,
            metadata={"risk": "low", "read_only": False, "approval_policy": "auto"},
            handle_tool_error=True,
            handle_validation_error=True,
        ),
    ]
