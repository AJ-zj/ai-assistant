"""Search the local knowledge index with explicit request scope."""

import re
from pathlib import Path

from langchain_core.embeddings import Embeddings

from auth.security import current_identity, owner_id
from db_server.audit_repository import record
from db_server.base import connect_db
from knowledgebase_server.reranker import rerank_hits
from knowledgebase_server.vector_store import search_all_kbs_docs, search_kb_docs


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
        self, query: str, kb_name: str | None = None, kb_scope: list[str] | None = None,
        queries: list[str] | None = None,
        *, min_relevance: float | None = None,
    ) -> tuple[str, list[dict]]:
        query = query.strip()
        kb_name = kb_name.strip() if kb_name else None
        if not query:
            raise ValueError("查询内容不能为空")
        scope = list(dict.fromkeys(kb_scope or []))
        scoped = bool(scope) and scope != ["all"]
        if kb_name and scoped and kb_name not in scope:
            raise ValueError("该知识库超出本次会话的检索范围")

        if self._use_catalog and current_identity() is not None:
            # The registered libraries for this owner are authoritative, including
            # when the caller selected "all" and when there are no libraries.
            with connect_db() as db:
                owned = {row[0] for row in db.execute(
                    "SELECT kb_name FROM knowledge_base WHERE owner_id=?", (owner_id(),)
                )}
                requested = [kb_name] if kb_name else scope if scoped else sorted(owned)
                if any(name not in owned for name in requested):
                    record(db, "search_kb", "knowledge_base", kb_name, status="denied")
                    return "该知识库不存在或无权访问", []
                record(db, "search_kb", "knowledge_base", kb_name)
            scope = requested
            scoped = True

        search_queries = list(dict.fromkeys([query, *(part.strip() for part in queries or [])]))
        alternatives = [part for part in search_queries[1:] if part]

        def retrieve(text: str, **options) -> list[dict]:
            options = {**self._retrieval_options, **options}
            if min_relevance is not None:
                options.setdefault("min_relevance", min_relevance)
            if kb_name:
                return search_kb_docs(kb_name, text, **options)
            if scoped:
                return search_all_kbs_docs(text, kb_names=scope, **options)
            return search_all_kbs_docs(text, **options)

        if alternatives:
            candidates = [
                hit for text in (query, *alternatives)
                for hit in retrieve(text, k=12, rerank=False, min_relevance=0.0)
            ]
            results = rerank_hits(
                query, candidates, k=3, online=self._online_rerank, alternate_queries=alternatives,
                min_relevance=min_relevance,
            )
        else:
            results = retrieve(query, k=3)
        if not results:
            return "知识库中未检索到相关依据", []

        lines = []
        citations = []
        for index, result in enumerate(results, 1):
            name = result.get("kb_name") or kb_name or "未知"
            source = result.get("sources") or "未知"
            page = result.get("page")
            sheet = result.get("sheet")
            score = float(result.get("score") or 0)
            relevance = float(result.get("relevance_score", score))
            rerank_score = result.get("rerank_score")
            content = result.get("page_contents") or ""
            page_label = f"｜工作表：{sheet}" if sheet else (f"｜第{page}页" if page else "")
            rerank_label = f"｜精排：{rerank_score:.2f}" if rerank_score is not None else ""
            lines.extend([
                f"[{index}] 知识库：{name}｜来源：{source}{page_label}｜相关度：{relevance:.2f}{rerank_label}",
                f"内容：{content}",
            ])
            citations.append({
                "index": index, "kb_name": name, "source": source, "page": page,
                "score": score, "relevance_score": relevance, "rerank_score": rerank_score, "snippet": content[:300],
                **({"sheet": sheet} if sheet else {}),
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
