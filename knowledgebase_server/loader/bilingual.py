"""Generate faithful Chinese search prefixes for foreign-language chunks.

The generated summary lives strictly in ``metadata["search_prefix"]`` and feeds
vector embedding, BM25 indexing, and reranking via ``retrieval_text``. Original
quoted ``page_content`` stays untouched so citations remain verbatim.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
import re
from pathlib import Path

import httpx
from langchain_core.documents import Document

from config.setting import DEFAULT_BASE_URL, DEFAULT_CHAT_MODEL, FILE_STORAGE_DIR, get_env

_LOG = logging.getLogger(__name__)
_ASCII_WORD = re.compile(r"[A-Za-z]{2,}")
_CJK_CHAR = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_MIN_DOC_ASCII_WORDS = 250
_MIN_CHUNK_ASCII_WORDS = 8
_MAX_DOC_CJK_RATIO = 0.08
_MAX_CHUNK_CJK_RATIO = 0.15
_BATCH_SIZE = 6
_MAX_WORKERS = 4
_MAX_PREFIX_CHARS = 240

_SYSTEM_PROMPT = (
    "你是学术与技术文档跨语种检索索引助手。给定英文文档切片（含章节名与页码），"
    "为每个切片生成一段简洁精准的中文检索导读，帮助中文用户在混合检索与精排中匹配到正确的英文原文。\n"
    "严格规则：\n"
    "1. 仅根据该切片中明确写出的内容提炼，严禁补充、推测或引入切片里未出现的模型名、材料名、数据集或结论；\n"
    "2. 控制在 45~90 个汉字左右，覆盖该段回答的核心问题、方法、对象或结论，并保留关键英文缩写与专有名词（如 PINN、SOH、MAPE、MLP、CNN、XJTU）；\n"
    "3. 若章节为 Abstract（摘要），需完整涵盖研究目标、提出方法、核心创新、数据集规模与主要实验结果；\n"
    "4. 严格只返回 JSON 对象：{\"items\": [{\"id\": 0, \"zh_summary\": \"...\"}]}，不要输出 Markdown 说明或其他文字。"
)


def _enabled() -> bool:
    value = get_env("BILINGUAL_INDEX_ENABLED")
    if not value:
        return True
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _model_name() -> str:
    return get_env("BILINGUAL_SUMMARY_MODEL") or get_env("CHAT_MODEL", DEFAULT_CHAT_MODEL) or DEFAULT_CHAT_MODEL


def _cache_dir() -> Path:
    custom = get_env("BILINGUAL_CACHE_DIR")
    return Path(custom) if custom else Path(FILE_STORAGE_DIR) / ".bilingual_cache"


def _text_stats(text: str) -> tuple[int, int, float]:
    words = _ASCII_WORD.findall(text)
    ascii_chars = sum(len(word) for word in words)
    cjk_chars = len(_CJK_CHAR.findall(text))
    total = ascii_chars + cjk_chars
    return len(words), cjk_chars, (cjk_chars / total) if total else 0.0


def should_enrich(docs: list[Document]) -> bool:
    """Only enrich substantive non-CJK documents; skip Chinese files and tiny test fixtures."""
    if not docs:
        return False
    combined = "\n".join(doc.page_content for doc in docs)
    word_count, _, cjk_ratio = _text_stats(combined)
    return word_count >= _MIN_DOC_ASCII_WORDS and cjk_ratio < _MAX_DOC_CJK_RATIO


def _eligible_chunk(doc: Document) -> bool:
    if doc.metadata.get("search_prefix"):
        return False
    word_count, _, cjk_ratio = _text_stats(doc.page_content)
    return word_count >= _MIN_CHUNK_ASCII_WORDS and cjk_ratio < _MAX_CHUNK_CJK_RATIO


def _cache_path(model: str, section: str | None, content: str) -> Path:
    payload = f"{model}\n{section or ''}\n{content}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return _cache_dir() / f"{digest}.json"


def _read_cache(path: Path) -> str | None:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            summary = data.get("zh_summary")
            if isinstance(summary, str) and summary.strip():
                return summary.strip()
    except OSError:
        return None
    except ValueError:
        return None
    return None


def _write_cache(path: Path, summary: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"zh_summary": summary}, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def _extract_items(raw: str) -> list[dict]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        cleaned = match.group(0)
    payload = json.loads(cleaned)
    items = payload.get("items")
    return items if isinstance(items, list) else []


def _clean_summary(text: str) -> str:
    collapsed = " ".join(str(text).split()).strip()
    if len(collapsed) < 8:
        return ""
    return collapsed[:_MAX_PREFIX_CHARS].rstrip()


def _summarize_batch(api_key: str, model: str, items: list[tuple[int, Document]]) -> dict[int, str]:
    base_url = get_env("SILICONFLOW_BASE_URL", DEFAULT_BASE_URL) or DEFAULT_BASE_URL
    batch_payload = [
        {
            "id": local_id,
            "section": doc.metadata.get("section") or "",
            "page": doc.metadata.get("page"),
            "text": doc.page_content[:2400],
        }
        for local_id, (_, doc) in enumerate(items)
    ]
    response = httpx.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "temperature": 0.1,
            "max_tokens": 1800,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(batch_payload, ensure_ascii=False)},
            ],
        },
        timeout=25.0,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    results: dict[int, str] = {}
    for entry in _extract_items(content):
        if not isinstance(entry, dict):
            continue
        local_id = entry.get("id")
        if isinstance(local_id, int) and 0 <= local_id < len(items):
            summary = _clean_summary(entry.get("zh_summary") or "")
            if summary:
                orig_idx, _ = items[local_id]
                results[orig_idx] = summary
    return results


def enrich_chunks(docs: list[Document], *, online: bool = True) -> list[Document]:
    """Attach Chinese ``search_prefix`` metadata to foreign-language chunks without altering text."""
    if not docs or not online or not _enabled() or not should_enrich(docs):
        return docs
    api_key = get_env("SILICONFLOW_API_KEY")
    if not api_key:
        return docs

    model = _model_name()
    summaries: dict[int, str] = {}
    pending: list[tuple[int, Document, Path]] = []
    for index, doc in enumerate(docs):
        if not _eligible_chunk(doc):
            continue
        cache = _cache_path(model, doc.metadata.get("section"), doc.page_content)
        cached = _read_cache(cache)
        if cached:
            summaries[index] = cached
        else:
            pending.append((index, doc, cache))

    if pending:
        batches = [
            [(idx, doc) for idx, doc, _ in pending[start:start + _BATCH_SIZE]]
            for start in range(0, len(pending), _BATCH_SIZE)
        ]
        cache_by_index = {idx: cache for idx, _, cache in pending}

        def run_batch(batch: list[tuple[int, Document]]) -> dict[int, str]:
            try:
                return _summarize_batch(api_key, model, batch)
            except Exception as exc:
                _LOG.warning("中文检索摘要生成失败，回退原始切片索引（%s）", type(exc).__name__)
                return {}

        if len(batches) == 1:
            generated = [run_batch(batches[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, len(batches))) as pool:
                generated = list(pool.map(run_batch, batches))

        for batch_result in generated:
            for idx, summary in batch_result.items():
                summaries[idx] = summary
                _write_cache(cache_by_index[idx], summary)

    if not summaries:
        return docs
    return [
        Document(
            page_content=doc.page_content,
            metadata={**doc.metadata, **({"search_prefix": summaries[i]} if i in summaries else {})},
        )
        for i, doc in enumerate(docs)
    ]
