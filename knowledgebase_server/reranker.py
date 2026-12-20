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
_SECTION_ALIASES = {
    "abstract": "摘要 · 概述 · 研究内容 · 提出方法 · 新模型 · 研究思路 · 核心贡献 · 主要结论",
    "summary": "摘要 · 概述 · 总结 · 主要结论",
    "introduction": "引言 · 研究背景 · 研究动机",
    "background": "背景 · 相关研究",
    "results": "结果 · 实验结果 · 性能对比",
    "discussion": "讨论 · 局限性 · 不足 · 未来工作",
    "conclusion": "结论 · 总结 · 展望",
    "conclusions": "结论 · 总结 · 展望",
    "methods": "方法 · 方法论 · 原理推导",
    "method": "方法 · 方法论 · 原理推导",
    "data generation": "数据生成 · 老化实验 · 数据集构建",
    "references": "参考文献",
    "acknowledgements": "致谢",
    "acknowledgments": "致谢",
}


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


def retrieval_text(
    content: str,
    sheet: str | None = None,
    section: str | None = None,
    search_prefix: str | None = None,
) -> str:
    """Make a worksheet or section chunk searchable by metadata without changing quoted text."""
    labels = [part.strip() for part in (sheet, section) if part and part.strip()]
    if section:
        alias = _SECTION_ALIASES.get(section.strip().casefold())
        if alias and alias not in section:
            labels.append(alias)
    header = " · ".join(labels)
    prefix = search_prefix.strip() if search_prefix and search_prefix.strip() else ""
    parts = [part for part in (header, prefix, content) if part]
    return "\n".join(parts)


def cap_per_document(
    hits: Sequence[dict], *, limit: int, max_per_doc: int | None = 3,
) -> list[dict]:
    """Keep at most ``max_per_doc`` chunks from any single document while preserving rank order."""
    if limit <= 0 or not hits:
        return []
    if max_per_doc is None or max_per_doc <= 0:
        return list(hits[:limit])
    selected = []
    counts: dict[tuple, int] = {}
    for hit in hits:
        doc_key = (hit.get("kb_name"), hit.get("sources"))
        count = counts.get(doc_key, 0)
        if count >= max_per_doc:
            continue
        counts[doc_key] = count + 1
        selected.append(hit)
        if len(selected) == limit:
            break
    return selected


def _offline_stem(word: str) -> str:
    """Lightweight English plural/suffix stemmer matching vector_store._stem for offline rerank."""
    if len(word) <= 3 or not word.isascii() or not word.isalpha():
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("es") and len(word) > 4 and word[-3] in "sxzho":
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _features(text: str) -> tuple[str, dict[str, int]]:
    tokens = []
    positions = {}
    for i, group in enumerate(_CJK_RUN.split(unicodedata.normalize("NFKC", text).casefold())):
        words = list(group) if i % 2 else [_offline_stem(w) for w in _WORD.findall(group)]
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


def _online_score_matrix(api_key: str, queries: Sequence[str], documents: list[str]) -> list[list[float]]:
    cleaned = list(dict.fromkeys(q for part in queries if (q := part.strip())))
    if not cleaned:
        cleaned = [queries[0] if queries else ""]
    if len(cleaned) == 1:
        return [_online_scores(api_key, cleaned[0], documents)]

    with ThreadPoolExecutor(max_workers=min(4, len(cleaned))) as executor:
        return list(executor.map(lambda q: _online_scores(api_key, q, documents), cleaned))


def _online_multi_query_scores(api_key: str, queries: Sequence[str], documents: list[str]) -> list[float]:
    per_query_scores = _online_score_matrix(api_key, queries, documents)
    return [max(col) for col in zip(*per_query_scores, strict=True)]


_DEFAULT_ONLINE_MULTI_QUERY = _online_multi_query_scores


def _online_cutoff(scores: Sequence[float], threshold: float, strict: bool) -> float:
    # Provider scores are not calibrated across languages: a correct cross-lingual
    # match often scores 0.03-0.08, so keep the top cluster when a sub-query's
    # scores all fall below the absolute floor unless an explicit threshold was set.
    best = max(scores, default=0.0)
    return threshold if strict or best >= threshold else max(0.022, best * 0.85)


def rerank_hits(
    query: str, hits: Sequence[dict], *, k: int, online: bool = True,
    alternate_queries: Sequence[str] = (), min_relevance: float | None = None,
    max_per_doc: int | None = 3,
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
    documents = [
        retrieval_text(
            hit["page_contents"], hit.get("sheet"), hit.get("section"), hit.get("search_prefix"),
        )
        for hit in candidates
    ]
    queries = [query, *alternate_queries]
    api_key = get_env("SILICONFLOW_API_KEY") if online else ""
    strict = min_relevance is not None or bool(get_env("MIN_RELEVANCE_SCORE"))
    scores = None
    per_query_passed: list[bool] | None = None
    if api_key:
        try:
            if _online_multi_query_scores is _DEFAULT_ONLINE_MULTI_QUERY:
                matrix = _online_score_matrix(api_key, queries, documents)
                cutoffs = [_online_cutoff(row, threshold, strict) for row in matrix]
                scores = [
                    max(
                        (row[idx] for row, cutoff in zip(matrix, cutoffs) if row[idx] >= cutoff),
                        default=max(row[idx] for row in matrix),
                    )
                    for idx in range(len(candidates))
                ]
                per_query_passed = [
                    any(row[idx] >= cutoff for row, cutoff in zip(matrix, cutoffs))
                    for idx in range(len(candidates))
                ]
            else:
                scores = _online_multi_query_scores(api_key, queries, documents)
        except Exception as exc:
            _LOG.warning("在线精排不可用，使用离线精排（%s）", type(exc).__name__)
    local = scores is None
    if local:
        scores = _offline_scores(queries, documents)
    ranked = sorted(enumerate(zip(candidates, scores)), key=lambda item: item[1][1], reverse=True)
    cutoff = threshold if local else _online_cutoff(scores, threshold, strict)
    passing = []
    for idx, (hit, score) in ranked:
        # The local scorer is lexical. Keep strong semantic matches when it
        # cannot compare languages. A successful provider score is authoritative.
        relevance = max(score, hit.get("relevance_score", 0.0)) if local else score
        passed = per_query_passed[idx] if (not local and per_query_passed is not None) else (relevance >= cutoff)
        if passed:
            clean_hit = {k_name: v for k_name, v in hit.items() if k_name != "search_prefix"}
            passing.append({**clean_hit, "rerank_score": score, "relevance_score": relevance})
    return cap_per_document(passing, limit=k, max_per_doc=max_per_doc)
