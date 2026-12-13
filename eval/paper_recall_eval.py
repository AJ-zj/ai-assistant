"""Measure paper retrieval with a chunker-independent golden set.

Run ``python -m eval.paper_recall_eval`` against the live ``论文`` index. Use
``--rebuild`` to re-ingest the PDF with the structural token splitter first.
Metrics never depend on ``chunk_index``: a hit needs the expected page or
section and at least one evidence keyword.
"""

import argparse
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

GOLDEN = Path(__file__).with_name("paper_golden.json")
RECALL_K = 5
RERANK_K = 4


def _configure() -> None:
    from config import setting

    setting.configure_network()


def _normalize(text: str) -> str:
    return " ".join(str(text or "").casefold().split())


def is_abstract(hit: dict) -> bool:
    if _normalize(hit.get("section")) == "abstract":
        return True
    text = _normalize(hit.get("page_contents"))
    return (
        "accurate state-of-health (soh) estimation is critical" in text
        or ("our proposed pinn" in text and "0.87%" in text)
    )


def _matches(hit: dict, case: dict) -> bool:
    text = _normalize(hit.get("page_contents"))
    keywords = [_normalize(word) for word in case.get("evidence_keywords") or []]
    if keywords and not any(word in text for word in keywords):
        return False
    page_ok = not case.get("expected_pages") or hit.get("page") in case["expected_pages"]
    section = _normalize(hit.get("section"))
    expected_section = _normalize(case.get("expected_section"))
    section_ok = bool(expected_section) and expected_section in section
    if case.get("expected_pages") and case.get("expected_section"):
        return page_ok or section_ok
    if case.get("expected_section"):
        return section_ok
    return page_ok


def _first_rank(hits: list[dict], case: dict) -> int | None:
    return next((rank for rank, hit in enumerate(hits, start=1) if _matches(hit, case)), None)


def _index_stats(kb: str) -> dict:
    from knowledgebase_server.vector_store import _index_path

    index = _index_path(kb)
    if not index.is_file():
        return {"chunks": 0, "embedded": 0, "dimension": None}
    with closing(sqlite3.connect(index)) as db:
        chunks, embedded = db.execute("SELECT COUNT(*), COUNT(embedding) FROM chunks").fetchone()
        dimension = db.execute("SELECT MAX(length(embedding)) FROM chunks").fetchone()[0]
    return {"chunks": chunks, "embedded": embedded, "dimension": dimension // 4 if dimension else None}


def _search(kb: str, query: str, *, k: int, rerank: bool) -> list[dict]:
    from knowledgebase_server.vector_store import search_kb_docs

    # Recall/MRR measure the ranking itself; the relevance gate only decides
    # whether a caller sees a hit and would hide valid cross-lingual matches.
    return search_kb_docs(
        kb, query, k=k, mode="hybrid", rerank=rerank,
        min_relevance=None if rerank else 0.0,
        max_per_doc=None if not rerank else 3,
    )


def evaluate(golden: dict, *, kb: str | None = None) -> dict:
    from config.setting import get_env

    kb = kb or golden["kb"]
    cases = []
    for case in golden["queries"]:
        recall_hits = _search(kb, case["query"], k=RECALL_K, rerank=False)
        rerank_hits = _search(kb, case["query"], k=RERANK_K, rerank=True)
        recall_rank = _first_rank(recall_hits, case)
        rerank_rank = _first_rank(rerank_hits, case)
        cases.append({
            "id": case["id"],
            "query": case["query"],
            "abstract_query": bool(case.get("abstract_query")),
            "recall_rank": recall_rank,
            "rerank_rank": rerank_rank,
            "top1_abstract": bool(case.get("abstract_query")) and bool(rerank_hits) and is_abstract(rerank_hits[0]),
            "top": [
                {"page": hit.get("page"), "section": hit.get("section"),
                 "abstract": is_abstract(hit), "snippet": _normalize(hit.get("page_contents"))[:90]}
                for hit in rerank_hits
            ],
        })
    abstract_cases = [case for case in cases if case["abstract_query"]]
    total = len(cases) or 1
    metrics = {
        "recall_at_5": sum(case["recall_rank"] is not None for case in cases) / total,
        "mrr_at_5": sum(1 / case["recall_rank"] for case in cases if case["recall_rank"]) / total,
        "rerank_hit_at_4": sum(case["rerank_rank"] is not None for case in cases) / total,
        "rerank_mrr_at_4": sum(1 / case["rerank_rank"] for case in cases if case["rerank_rank"]) / total,
        "abstract_top1": (
            sum(case["top1_abstract"] for case in abstract_cases) / len(abstract_cases)
            if abstract_cases else None
        ),
    }
    return {
        "stage": os.environ.get("STERLET_PAPER_STAGE", "current"),
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kb": kb,
        "embedding_model": get_env("EMBEDDING_MODEL", "BAAI/bge-m3") or "BAAI/bge-m3",
        "rerank_model": get_env("RERANK_MODEL", "BAAI/bge-reranker-v2-m3") or "BAAI/bge-reranker-v2-m3",
        "index": _index_stats(kb),
        "query_count": len(cases),
        "abstract_query_count": len(abstract_cases),
        "metrics": metrics,
        "cases": cases,
    }


def _source_pdf(kb: str, source: str) -> Path:
    from config.setting import FILE_STORAGE_DIR
    from auth.security import owner_id
    from knowledgebase_server.vector_store import safe_child_path

    return safe_child_path(safe_child_path(FILE_STORAGE_DIR, owner_id()), kb) / source


def rebuild(kb: str, source: str) -> dict:
    """Re-ingest the stored PDF with the structural token splitter and real vectors."""
    from config.setting import FILE_STORAGE_DIR
    from auth.security import owner_id
    from db_server.base import connect_db
    from db_server.knowledge_base_repository import upsert_kb_document
    from knowledgebase_server.loader.bilingual import enrich_chunks
    from knowledgebase_server.loader.load import data_loader, split_documents, count_tokens
    from knowledgebase_server.vector_store import (
        attached_index, prepare_documents, replace_attached_source,
    )

    pdf = _source_pdf(kb, source)
    if not pdf.is_file():
        raise SystemExit(f"原始文件不存在：{pdf}")
    docs = data_loader.load_file(pdf, source=source)
    chunks = enrich_chunks(split_documents(docs))
    rows = prepare_documents(chunks)
    content = pdf.read_bytes()
    with connect_db() as db, db:
        db.execute("BEGIN IMMEDIATE")
        with attached_index(db, kb):
            db.execute("UPDATE kb_index.chunks_vec_state SET ready = 0")
            replace_attached_source(db, source, rows)
            upsert_kb_document(
                db, kb, source, file_size=len(content), file_hash=hashlib.sha256(content).hexdigest(),
                chunk_count=len(rows), chunk_size=0, overlap=0,
            )
            db.commit()
    sizes = sorted(count_tokens(chunk.page_content) for chunk in chunks)
    abstract = [chunk for chunk in chunks if chunk.metadata.get("abstract")]
    return {
        "documents": len(docs),
        "chunks": len(rows),
        "vectors": sum(row[-1] is not None for row in rows),
        "token_min": sizes[0] if sizes else 0,
        "token_median": sizes[len(sizes) // 2] if sizes else 0,
        "token_max": sizes[-1] if sizes else 0,
        "abstract_chunks": len(abstract),
        "abstract_tokens": [count_tokens(chunk.page_content) for chunk in abstract],
        "source": str(Path(FILE_STORAGE_DIR) / owner_id() / kb / source),
    }


def _format(report: dict) -> str:
    metrics = report["metrics"]
    abstract = metrics["abstract_top1"]
    return (
        f"{report['stage']:<8} · {report['embedding_model']} · {report['index']['chunks']} 切片\n"
        f"  Recall@5 {metrics['recall_at_5']:.1%}   MRR@5 {metrics['mrr_at_5']:.3f}   "
        f"Rerank Top-4 {metrics['rerank_hit_at_4']:.1%}   "
        f"摘要 Top-1 {'N/A' if abstract is None else f'{abstract:.1%}'}"
    )


def compare(before: dict, after: dict) -> str:
    def line(name: str, key: str, percent: bool) -> str:
        old = before["metrics"][key]
        new = after["metrics"][key]
        if old is None or new is None:
            return f"  {name}: N/A"
        delta = new - old
        fmt = (lambda value: f"{value:.1%}") if percent else (lambda value: f"{value:.3f}")
        return f"  {name}: {fmt(old)} → {fmt(new)}  ({delta:+.3f})"

    return "\n".join([
        "改造前 vs 改造后",
        line("Recall@5", "recall_at_5", True),
        line("MRR@5", "mrr_at_5", False),
        line("Rerank Top-4 命中率", "rerank_hit_at_4", True),
        line("Rerank MRR@4", "rerank_mrr_at_4", False),
        line("摘要 Rerank Top-1", "abstract_top1", True),
    ])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=GOLDEN)
    parser.add_argument("--kb", default=None)
    parser.add_argument("--rebuild", action="store_true", help="先用 MinerU/结构切片重建论文索引")
    parser.add_argument("--save", type=Path, default=None)
    parser.add_argument("--compare", type=Path, default=None)
    args = parser.parse_args(argv)
    _configure()
    golden = json.loads(args.golden.read_text(encoding="utf-8"))
    kb = args.kb or golden["kb"]
    if args.rebuild:
        print(json.dumps(rebuild(kb, golden["source"]), ensure_ascii=False, indent=2))
    report = evaluate(golden, kb=kb)
    # The abstract query is only meaningful when the chunk text is available.
    for case in report["cases"]:
        print(
            f"{case['id']:<20} recall@{RECALL_K}={case['recall_rank']} "
            f"rerank@{RERANK_K}={case['rerank_rank']} abstract_top1={case['top1_abstract']}"
        )
    print(_format(report))
    if args.compare and args.compare.is_file():
        print(compare(json.loads(args.compare.read_text(encoding="utf-8")), report))
    if args.save:
        args.save.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已保存：{args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
