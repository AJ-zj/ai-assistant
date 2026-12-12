"""Reorder retrieval candidates with SiliconFlow or deterministic local scoring."""

import logging
import math
import re
import unicodedata
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import httpx

from config.setting import DEFAULT_BASE_URL, get_env, relevance_threshold

DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
_CJK_RUN = re.compile(r"([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]+)")
_WORD = re.compile(r"[^\W_]+")
_LOG = logging.getLogger(__name__)


def _model_name() -> str:
    return get_env("RERANK_MODEL", DEFAULT_RERANK_MODEL) or DEFAULT_RERANK_MODEL


def get_rerank_status() -> dict:
    return {
        "enabled_by_default": True,
        "mode": "online" if get_env("SILICONFLOW_API_KEY") else "offline",
        "model": _model_name(),
    }


def chunk_key(hit: dict) -> tuple:
    return tuple(hit.get(field) for field in ("kb_name", "sources", "page", "chunk_index"))


def retrieval_text(content: str, sheet: str | None) -> str:
    """Make a worksheet searchable by its title without changing the quoted cells."""
    return f"{sheet}\n{content}" if sheet else content


def _features(text: str) -> tuple[str, dict[str, int]]:
    tokens = []
    positions = {}
    for i, group in enumerate(_CJK_RUN.split(unicodedata.normalize("NFKC", text).casefold())):
        words = list(group) if i % 2 else _WORD.findall(group)
        for index, word in enumerate(words):
            position = len(tokens)
            positions.setdefault(word, position)
            if i % 2 and index + 1 < len(words):
                positions.setdefault(word + words[index + 1], position)
            tokens.append(word)
    return f" {' '.join(tokens)} ", positions


def _offline_scores(queries: Sequence[str], documents: list[str]) -> list[float]:
    features = []
    for text in queries:
        phrase, terms = _features(text)
        weights = {term: 0.3 if len(term) == 1 and _CJK_RUN.fullmatch(term) else 1.0 for term in terms}
        if weights:
            features.append((phrase, weights, math.fsum(weights.values())))

    scores = []
    for text in documents:
        document, positions = _features(text)
        best = 0.0
        for phrase, weights, total in features:
            covered = positions.keys() & weights.keys()
            if covered:
                coverage = math.fsum(weights[term] for term in covered) / total
                earliest = min(positions[term] for term in covered)
                score = 0.6 * coverage + 0.3 * (phrase in document) + 0.1 / (1 + earliest / 20)
                best = max(best, score)
        scores.append(best)
    return scores


def _online_scores(api_key: str, query: str, documents: list[str]) -> list[float]:
    base_url = get_env("SILICONFLOW_BASE_URL", DEFAULT_BASE_URL) or DEFAULT_BASE_URL
    response = httpx.post(
        f"{base_url.rstrip('/')}/rerank",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": _model_name(), "query": query, "documents": documents,
            "top_n": len(documents), "return_documents": False,
        },
        timeout=8.0,
    )
    response.raise_for_status()
    scores = {}
    for item in response.json()["results"]:
        index, score = item["index"], item["relevance_score"]
        if (
            type(index) is not int or not 0 <= index < len(documents) or index in scores
            or type(score) not in (int, float) or not 0 <= score <= 1
        ):
            raise ValueError("精排服务返回无效分数")
        scores[index] = float(score)
    if len(scores) != len(documents):
        raise ValueError("精排服务未返回全部分数")
    return [scores[index] for index in range(len(documents))]


def _online_multi_query_scores(api_key: str, queries: Sequence[str], documents: list[str]) -> list[float]:
    cleaned = list(dict.fromkeys(q for part in queries if (q := part.strip())))
    if not cleaned:
        cleaned = [queries[0] if queries else ""]
    if len(cleaned) == 1:
        return _online_scores(api_key, cleaned[0], documents)

    with ThreadPoolExecutor(max_workers=min(4, len(cleaned))) as executor:
        per_query_scores = list(executor.map(lambda q: _online_scores(api_key, q, documents), cleaned))
    return [max(col) for col in zip(*per_query_scores, strict=True)]


def rerank_hits(
    query: str, hits: Sequence[dict], *, k: int, online: bool = True,
    alternate_queries: Sequence[str] = (), min_relevance: float | None = None,
) -> list[dict]:
    threshold = relevance_threshold(min_relevance)
    if not hits or k <= 0:
        return []
    unique = {}
    for hit in hits:
        key = chunk_key(hit)
        if key not in unique or hit.get("relevance_score", 0.0) > unique[key].get("relevance_score", 0.0):
            unique[key] = hit
    candidates = list(unique.values())
    documents = [retrieval_text(hit["page_contents"], hit.get("sheet")) for hit in candidates]
    queries = [query, *alternate_queries]
    api_key = get_env("SILICONFLOW_API_KEY") if online else ""
    scores = None
    if api_key:
        try:
            scores = _online_multi_query_scores(api_key, queries, documents)
        except Exception as exc:
            _LOG.warning("在线精排不可用，使用离线精排（%s）", type(exc).__name__)
    local = scores is None
    if local:
        scores = _offline_scores(queries, documents)
    ranked = sorted(zip(candidates, scores), key=lambda item: item[1], reverse=True)
    results = []
    for hit, score in ranked:
        # The local scorer is lexical. Keep strong semantic matches when it
        # cannot compare languages. A successful provider score is authoritative.
        relevance = max(score, hit.get("relevance_score", 0.0)) if local else score
        if relevance >= threshold:
            results.append({**hit, "rerank_score": score, "relevance_score": relevance})
            if len(results) == k:
                break
    return results
