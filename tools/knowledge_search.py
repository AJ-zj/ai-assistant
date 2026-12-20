"""Search the local knowledge index with explicit request scope."""

import re
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path

from langchain_core.embeddings import Embeddings

from auth.security import current_identity, owner_id
from config.kb_scope import NO_KB_SCOPE
from db_server.audit_repository import record
from db_server.base import connect_db
from knowledgebase_server.reranker import rerank_hits
from knowledgebase_server.vector_store import (
    list_local_kb_names,
    search_all_kbs_docs,
    search_kb_docs,
    warm_query_vectors,
)


_CROSS_KB_NAMES = frozenset({"null", "none", "all", "*"})


def normalize_search_queries(
    query: str | None, queries: list[str] | str | None,
) -> tuple[str | None, list[str] | None]:
    primary = (query or "").strip() or None
    if isinstance(queries, str):
        raw_queries = [queries]
    else:
        raw_queries = queries or []
    alternatives = [text for part in raw_queries if (text := part.strip())]
    if primary is None and alternatives:
        primary = alternatives.pop(0)
    return primary, alternatives or None


class KnowledgeSearch:
    def __init__(
        self, *, kb_dir: str | Path | None = None, embeddings: Embeddings | None = None,
        online_rerank: bool = True,
    ):
        self._retrieval_options = {}
        if kb_dir is not None:
            self._retrieval_options["kb_dir"] = kb_dir
        if embeddings is not None:
            self._retrieval_options["embeddings"] = embeddings
        if not online_rerank:
            self._retrieval_options["online_rerank"] = False
        self._online_rerank = online_rerank
        self._use_catalog = kb_dir is None

    def search(
        self, query: str | None = None, kb_name: str | None = None, kb_scope: list[str] | None = None,
        queries: list[str] | None = None,
        *, min_relevance: float | None = None,
    ) -> tuple[str, list[dict]]:
        query, queries = normalize_search_queries(query, queries)
        if not query:
            raise ValueError("查询内容不能为空")
        kb_name = (kb_name or "").strip() or None
        scope = list(dict.fromkeys(kb_scope or []))
        if NO_KB_SCOPE in scope or ":none" in scope:
            raise ValueError("当前会话禁止检索私有知识库。")
        scoped = bool(scope) and scope != ["all"]
        is_sentinel = bool(kb_name and kb_name.casefold() in _CROSS_KB_NAMES)

        def resolve_name(known_names=()):
            if is_sentinel and kb_name not in known_names and not (scoped and kb_name in scope):
                return None
            if kb_name and scoped and kb_name not in scope:
                raise ValueError("该知识库超出本次会话的检索范围")
            return kb_name

        if not is_sentinel:
            kb_name = resolve_name()

        if self._use_catalog and current_identity() is not None:
            # The registered libraries for this owner are authoritative, including
            # when the caller selected "all" and when there are no libraries.
            with connect_db() as db:
                owned = {row[0] for row in db.execute(
                    "SELECT kb_name FROM knowledge_base WHERE owner_id=?", (owner_id(),)
                )}
                if is_sentinel:
                    kb_name = resolve_name(owned)
                requested = [kb_name] if kb_name else scope if scoped else sorted(owned)
                if any(name not in owned for name in requested):
                    record(db, "search_kb", "knowledge_base", kb_name, status="denied")
                    return "该知识库不存在或无权访问", []
                record(db, "search_kb", "knowledge_base", kb_name)
            scope = requested
            scoped = True
        elif is_sentinel:
            kb_name = resolve_name(list_local_kb_names(kb_dir=self._retrieval_options.get("kb_dir")))

        search_queries = list(dict.fromkeys([query, *(queries or [])]))

        def retrieve(text: str, **options) -> list[dict]:
            options = {**self._retrieval_options, **options}
            if min_relevance is not None:
                options.setdefault("min_relevance", min_relevance)
            if kb_name:
                return search_kb_docs(kb_name, text, **options)
            if scoped:
                return search_all_kbs_docs(text, kb_names=scope, **options)
            return search_all_kbs_docs(text, **options)

        if len(search_queries) > 1 and (not scoped or scope):
            kb_dir = self._retrieval_options.get("kb_dir")
            if kb_name:
                names = [kb_name]
            elif scoped:
                names = scope
            else:
                names = list_local_kb_names(kb_dir=kb_dir)
            warm_query_vectors(
                search_queries, self._retrieval_options.get("embeddings"), kb_names=names, kb_dir=kb_dir,
            )
            with ThreadPoolExecutor(max_workers=min(4, len(search_queries))) as pool:
                pending = [
                    pool.submit(copy_context().run, retrieve, text, k=12, rerank=False, min_relevance=0.0)
                    for text in search_queries
                ]
                per_query = [task.result() for task in pending]
            # Round-robin interleave so high-volume hits from one sub-query do not starve another.
            candidates = []
            max_len = max((len(group) for group in per_query), default=0)
            for idx in range(max_len):
                for group in per_query:
                    if idx < len(group):
                        candidates.append(group[idx])
            results = rerank_hits(
                query, candidates, k=4, online=self._online_rerank, alternate_queries=search_queries[1:],
                min_relevance=min_relevance,
            )
        else:
            results = retrieve(query, k=4)
        if not results:
            return "知识库中未检索到相关依据", []

        lines = []
        citations = []
        for index, result in enumerate(results, 1):
            name = result.get("kb_name") or kb_name or "未知"
            source = result.get("sources") or "未知"
            page = result.get("page")
            sheet = result.get("sheet")
            section = result.get("section")
            score = float(result.get("score") or 0)
            relevance = float(result.get("relevance_score", score))
            rerank_score = result.get("rerank_score")
            content = result.get("page_contents") or ""
            page_label = f"｜工作表：{sheet}" if sheet else (f"｜第{page}页" if page else "")
            section_label = f"｜章节：{section}" if section else ""
            rerank_label = f"｜精排：{rerank_score:.2f}" if rerank_score is not None else ""
            lines.extend([
                f"[{index}] 知识库：{name}｜来源：{source}{page_label}{section_label}｜相关度：{relevance:.2f}{rerank_label}",
                f"内容：{content}",
            ])
            citations.append({
                "index": index, "kb_name": name, "source": source, "page": page,
                "chunk_index": result.get("chunk_index"),
                "score": score, "relevance_score": relevance, "rerank_score": rerank_score, "snippet": content[:300],
                **({"sheet": sheet} if sheet else {}),
                **({"section": section} if section else {}),
            })
        return "\n".join(lines), citations

    def run(self, query: str, kb_name: str | None = None) -> str:
        if kb_name is None:
            parts = re.split("[,，]", query, maxsplit=1)
            if len(parts) == 2:
                kb_name, query = parts
        try:
            return self.search(query, kb_name)[0]
        except ValueError as exc:
            return str(exc)
        except Exception:
            return "知识库检索失败，请确认知识库可用后重试"


knowledge_search = KnowledgeSearch()
