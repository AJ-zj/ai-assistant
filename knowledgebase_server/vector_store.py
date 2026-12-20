"""Persistent SQLite vector and BM25 search for local knowledge bases."""

import json
import logging
import math
import os
import re
import sqlite3
import unicodedata
from collections import Counter, OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from contextvars import copy_context
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Literal

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from auth.security import current_identity, digest, owner_id
from db_server import base
from db_server.knowledge_base_repository import READABLE_DOCUMENT
from config.setting import DEFAULT_BASE_URL, KB_DIR, TIME_OUT, get_env, relevance_threshold
from .loader.load import safe_filename, validate_path_component
from .reranker import cap_per_document, chunk_key, rerank_hits, retrieval_text

SearchMode = Literal["hybrid", "vector", "bm25"]
_INDEX_NAME = "index.sqlite"
_VECTOR_SIZE = np.dtype("<f4").itemsize
_VEC_K_LIMIT = 4096
_TOKEN_GROUPS = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]+|[^\W_]+",
    re.UNICODE,
)
_CJK_INITIAL = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
_LOG = logging.getLogger(__name__)
_EMBEDDING_CLIENT_LOCK = Lock()
_EMBEDDING_CLIENT_ENV = (
    "OPENAI_API_TYPE", "OPENAI_API_VERSION", "OPENAI_ORG_ID", "OPENAI_ORGANIZATION", "OPENAI_PROJECT_ID",
    "OPENAI_PROXY", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR",
)
_embedding_client: OpenAIEmbeddings | None = None
_embedding_client_settings: tuple | None = None

_QueryVectorKey = tuple[str | None, str, str, str]
_QUERY_VECTOR_CACHE_MAXSIZE = 128
_QUERY_VECTOR_CACHE_TTL = 300
_QUERY_VECTOR_CACHE_LOCK = Lock()
_QUERY_VECTOR_CACHE: OrderedDict[_QueryVectorKey, tuple[float, np.ndarray]] = OrderedDict()


def _load_sqlite_vec(db: sqlite3.Connection) -> bool:
    try:
        import sqlite_vec

        db.enable_load_extension(True)
        try:
            sqlite_vec.load(db)
        finally:
            db.enable_load_extension(False)
    except (AttributeError, ImportError, OSError, sqlite3.Error) as exc:
        _LOG.debug("sqlite-vec 不可用（%s）", type(exc).__name__)
        return False
    return True


def get_vector_backend_status() -> dict:
    with closing(sqlite3.connect(":memory:")) as db:
        if _load_sqlite_vec(db):
            version = db.execute("SELECT vec_version()").fetchone()[0]
            return {"backend": "sqlite-vec", "version": version.removeprefix("v")}
    return {"backend": "numpy", "version": np.__version__}


def get_embedding() -> Embeddings | None:
    global _embedding_client, _embedding_client_settings

    api_key = get_env("SILICONFLOW_API_KEY")
    if not api_key:
        with _EMBEDDING_CLIENT_LOCK:
            _embedding_client = _embedding_client_settings = None
        return None

    base_url = get_env("SILICONFLOW_BASE_URL", DEFAULT_BASE_URL) or DEFAULT_BASE_URL
    model = get_env("EMBEDDING_MODEL", "BAAI/bge-m3") or "BAAI/bge-m3"
    settings = (base_url, model, digest(api_key), TIME_OUT, *(os.getenv(name) for name in _EMBEDDING_CLIENT_ENV))
    with _EMBEDDING_CLIENT_LOCK:
        if settings != _embedding_client_settings:
            _embedding_client = OpenAIEmbeddings(
                api_key=api_key, base_url=base_url, model=model,
                check_embedding_ctx_length=False, timeout=TIME_OUT, max_retries=0,
            )
            _embedding_client_settings = settings
        return _embedding_client


def safe_child_path(root: str | Path, name: str) -> Path:
    validate_path_component(name)
    parent = Path(root).resolve()
    child = parent / name
    if child.resolve() != child or child.is_symlink():
        raise ValueError("禁止访问符号链接或目录联接")
    return child


def kb_path(kb_name: str, *, kb_dir: str | Path | None = None) -> Path:
    return safe_child_path(safe_child_path(KB_DIR if kb_dir is None else kb_dir, owner_id()), kb_name)


def _index_path(kb_name: str, *, kb_dir: str | Path | None = None) -> Path:
    return safe_child_path(kb_path(kb_name, kb_dir=kb_dir), _INDEX_NAME)


def _ensure_tables(db: sqlite3.Connection, schema: str) -> None:
    db.execute(f"""
        CREATE TABLE IF NOT EXISTS {schema}.chunks (
            id INTEGER PRIMARY KEY,
            filename TEXT NOT NULL,
            source TEXT NOT NULL,
            page INTEGER,
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            metadata TEXT NOT NULL,
            term_frequency TEXT NOT NULL,
            token_count INTEGER NOT NULL,
            embedding BLOB
        )
    """)
    db.execute(
        f"CREATE INDEX IF NOT EXISTS {schema}.chunks_by_filename "
        "ON chunks (filename, chunk_index, id)"
    )
    db.execute(f"""
        CREATE TABLE IF NOT EXISTS {schema}.chunks_vec_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            dimension INTEGER NOT NULL,
            ready INTEGER NOT NULL
        )
    """)


def _has_table(db: sqlite3.Connection, name: str) -> bool:
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone() is not None


@contextmanager
def _connect(index: Path, *, readonly: bool = False):
    database = f"{index.as_uri()}?mode=ro" if readonly else index
    try:
        connection = sqlite3.connect(database, timeout=15, uri=readonly)
    except sqlite3.OperationalError:
        if readonly and not index.is_file():
            yield None
            return
        raise
    with closing(connection) as db:
        db.row_factory = sqlite3.Row
        if not readonly:
            db.execute("PRAGMA busy_timeout = 15000")
            db.execute("PRAGMA journal_mode = WAL")
        yield db


@contextmanager
def attached_index(db: sqlite3.Connection, kb_name: str, *, kb_dir: str | Path | None = None):
    """Attach the index to the caller's active metadata write transaction."""
    db.execute("ATTACH DATABASE ? AS kb_index", (str(_index_path(kb_name, kb_dir=kb_dir)),))
    try:
        with db:
            _ensure_tables(db, "kb_index")
            yield db
    finally:
        db.execute("DETACH DATABASE kb_index")


def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    for suffix in ("ing", "ed"):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            stem = token[:-len(suffix)]
            return stem[:-1] if len(stem) > 2 and stem[-1] == stem[-2] else stem
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _iter_token_groups(text: str):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    # Split CJK runs from surrounding alphabetic or numeric text.
    for match in _TOKEN_GROUPS.finditer(normalized):
        word = match.group()
        start = 0
        while start < len(word):
            is_cjk = _CJK_INITIAL.fullmatch(word[start]) is not None
            end = start + 1
            while end < len(word) and (_CJK_INITIAL.fullmatch(word[end]) is not None) == is_cjk:
                end += 1
            yield is_cjk, word[start:end]
            start = end


def tokenize(text: str) -> list[str]:
    tokens = []
    for is_cjk, group in _iter_token_groups(text):
        if is_cjk:
            tokens.extend(group)
            tokens.extend(group[i:i + 2] for i in range(len(group) - 1))
        else:
            tokens.append(_stem(group) if group.isascii() and group.isalpha() else group)
    return tokens


def _query_lexical_terms(query: str) -> tuple[set[str], set[str]]:
    """Return all lexical query terms and strong (non-fragment) terms.

    Single Han characters sliced out of multi-character words can collide across
    unrelated terms (e.g. ``主要`` matching ``摘要`` via ``要``), so BM25 requires
    at least one bigram, word/number, or standalone single Han character match.
    """
    terms: set[str] = set()
    strong: set[str] = set()
    for is_cjk, group in _iter_token_groups(query):
        if is_cjk:
            terms.update(group)
            if len(group) == 1:
                strong.add(group)
            else:
                bigrams = [group[i:i + 2] for i in range(len(group) - 1)]
                terms.update(bigrams)
                strong.update(bigrams)
        else:
            stemmed = _stem(group) if group.isascii() and group.isalpha() else group
            terms.add(stemmed)
            strong.add(stemmed)
    return terms, strong


def _normalize_vector(values) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32)
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError("无效的向量")
    norm = np.linalg.norm(vector.astype(np.float64))
    if not norm:
        raise ValueError("向量长度为零")
    return (vector / norm).astype("<f4")


def _embed_documents(docs: list[Document], embeddings: Embeddings | None) -> list[bytes | None]:
    try:
        model = embeddings if embeddings is not None else get_embedding()
        if model is not None:
            result = []
            for start in range(0, len(docs), 32):
                texts = [
                    retrieval_text(
                        doc.page_content, doc.metadata.get("sheet"), doc.metadata.get("section"),
                        doc.metadata.get("search_prefix"),
                    )
                    for doc in docs[start:start + 32]
                ]
                batch = model.embed_documents(texts)
                if len(batch) != len(texts):
                    raise ValueError("向量数量与文本数量不一致")
                result.extend(_normalize_vector(vector).tobytes() for vector in batch)
            return result
    except Exception as exc:
        _LOG.warning("文档向量不可用，使用 BM25 索引（%s）", type(exc).__name__)
    return [None] * len(docs)


def prepare_documents(
    docs: list[Document], embeddings: Embeddings | None = None, *, lexical_only: bool = False,
) -> list[tuple]:
    """Build index rows before opening a write transaction."""
    if not docs:
        return []
    rows = []
    vectors = [None] * len(docs) if lexical_only else _embed_documents(docs, embeddings)
    for i, (doc, vector) in enumerate(zip(docs, vectors)):
        source = str(doc.metadata.get("source", ""))
        counts = Counter(tokenize(
            retrieval_text(
                doc.page_content, doc.metadata.get("sheet"), doc.metadata.get("section"),
                doc.metadata.get("search_prefix"),
            )
        ))
        rows.append((
            safe_filename(source) if source else "",
            source,
            doc.metadata.get("page"),
            doc.metadata.get("chunk_index", i),
            doc.page_content,
            json.dumps(doc.metadata, ensure_ascii=False),
            json.dumps(counts, ensure_ascii=False),
            counts.total(),
            vector,
        ))
    return rows


def _insert_rows(db: sqlite3.Connection, schema: str, rows: list[tuple]) -> list[tuple[int, bytes]]:
    statement = f"""
        INSERT INTO {schema}.chunks
            (filename, source, page, chunk_index, content, metadata, term_frequency,
             token_count, embedding)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    vectors = []
    for row in rows:
        chunk_id = db.execute(statement, row).lastrowid
        if row[-1] is not None:
            vectors.append((chunk_id, row[-1]))
    return vectors


def _delete_rows(db: sqlite3.Connection, schema: str, filename: str) -> list[sqlite3.Row]:
    return db.execute(
        f"DELETE FROM {schema}.chunks WHERE filename = ? RETURNING id, embedding IS NOT NULL",
        (filename,),
    ).fetchall()


def _sync_vector_index(
    db: sqlite3.Connection, schema: str, inserted: list[tuple[int, bytes]], deleted: list[sqlite3.Row],
) -> None:
    deleted_ids = [(chunk_id,) for chunk_id, has_vector in deleted if has_vector]
    if not inserted and not deleted_ids:
        return
    state = db.execute(f"SELECT dimension, ready FROM {schema}.chunks_vec_state WHERE id = 1").fetchone()
    if state is None and not inserted:
        return
    dimension = len(inserted[0][1]) // _VECTOR_SIZE if inserted else int(state[0])
    ready = False
    if _load_sqlite_vec(db):
        db.execute("SAVEPOINT sync_vectors")
        try:
            if state is None or tuple(state) != (dimension, 1):
                db.execute(f"DROP TABLE IF EXISTS {schema}.chunks_vec")
                db.execute(f"""
                    CREATE VIRTUAL TABLE {schema}.chunks_vec USING vec0(
                        chunk_id INTEGER PRIMARY KEY, embedding float[{dimension}] distance_metric=cosine
                    )
                """)
                db.execute(f"""
                    INSERT INTO {schema}.chunks_vec (chunk_id, embedding)
                    SELECT id, embedding FROM {schema}.chunks WHERE length(embedding) = ?
                """, (dimension * _VECTOR_SIZE,))
            else:
                db.executemany(f"DELETE FROM {schema}.chunks_vec WHERE chunk_id = ?", deleted_ids)
                db.executemany(
                    f"INSERT INTO {schema}.chunks_vec (chunk_id, embedding) VALUES (?, ?)",
                    [(chunk_id, blob) for chunk_id, blob in inserted if len(blob) == dimension * _VECTOR_SIZE],
                )
        except sqlite3.Error as exc:
            _LOG.warning("无法同步 sqlite-vec 索引，使用 NumPy 检索（%s）", type(exc).__name__)
            db.execute("ROLLBACK TO sync_vectors")
        else:
            ready = True
        finally:
            db.execute("RELEASE sync_vectors")
    # A future write can rebuild the entire index from the authoritative BLOBs.
    db.execute(f"INSERT OR REPLACE INTO {schema}.chunks_vec_state VALUES (1, ?, ?)", (dimension, ready))


def replace_attached_source(db: sqlite3.Connection, filename: str, rows: list[tuple]) -> None:
    deleted = _delete_rows(db, "kb_index", filename)
    inserted = _insert_rows(db, "kb_index", rows)
    _sync_vector_index(db, "kb_index", inserted, deleted)


def add_documents(
    kb_name: str, docs: list[Document], *, embeddings: Embeddings | None = None,
    kb_dir: str | Path | None = None, lexical_only: bool = False,
) -> int:
    rows = prepare_documents(docs, embeddings, lexical_only=lexical_only)
    if rows:
        index = _index_path(kb_name, kb_dir=kb_dir)
        index.parent.mkdir(parents=True, exist_ok=True)
        with _connect(index) as db, db:
            db.execute("BEGIN IMMEDIATE")
            _ensure_tables(db, "main")
            _sync_vector_index(db, "main", _insert_rows(db, "main", rows), [])
    return len(rows)


def delete_by_source(kb_name: str, file_name: str) -> int:
    index = _index_path(kb_name)
    if not index.is_file():
        return 0
    with _connect(index) as db, db:
        db.execute("BEGIN IMMEDIATE")
        _ensure_tables(db, "main")
        deleted = _delete_rows(db, "main", safe_filename(file_name))
        _sync_vector_index(db, "main", [], deleted)
        return len(deleted)


def _document_filter(db: sqlite3.Connection, kb_name: str | None) -> tuple[str, tuple]:
    if kb_name is None:
        return "1", ()
    # Read metadata and chunks in one SQLite read transaction; an untracked file
    # has no matching document and is never a retrieval candidate.
    metadata = Path(base.DB_PATH).resolve().as_uri() + "?mode=ro"
    db.execute("ATTACH DATABASE ? AS catalog", (metadata,))
    return f"""filename IN (
        SELECT d.filename FROM catalog.kb_documents d
        WHERE d.owner_id = ? AND d.kb_name = ? AND {READABLE_DOCUMENT}
    )""", (owner_id(), kb_name, owner_id())


def _has_embeddings(index: Path, scope: str | None) -> bool:
    with _connect(index, readonly=True) as db:
        if db is None or not _has_table(db, "chunks"):
            return False
        predicate, params = _document_filter(db, scope)
        return db.execute(
            f"SELECT 1 FROM chunks WHERE embedding IS NOT NULL AND {predicate} LIMIT 1", params
        ).fetchone() is not None


def _read_search_rows(
    index: Path, vector: np.ndarray | None, *, max_vector_hits: int | None, unique: bool, scope: str | None,
) -> tuple[list[sqlite3.Row], dict[int, float]]:
    with _connect(index, readonly=True) as db:
        if db is None:
            return [], {}
        predicate, params = _document_filter(db, scope)
        db.execute("BEGIN")
        if not _has_table(db, "chunks"):
            return [], {}
        rows = db.execute(f"""
            SELECT id, source, page, chunk_index, content, metadata, term_frequency, token_count
            FROM chunks WHERE {predicate} ORDER BY id
        """, params).fetchall()
        if vector is not None and scope is not None and len(rows) != db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]:
            # vec0 KNN normally scores the entire index. For a restricted corpus
            # apply the document predicate before computing any vector distances.
            if _load_sqlite_vec(db):
                scores = _cosine_scores(db.execute(f"""
                    SELECT id, vec_distance_cosine(embedding, ?) FROM chunks
                    WHERE length(embedding) = ? AND {predicate}
                """, (vector.tobytes(), vector.nbytes, *params)))
            else:
                scores = _numpy_vector_scores(db, vector, predicate, params)
            return rows, scores
        if vector is None:
            return rows, {}
        distinct_keys = None
        if max_vector_hits is not None and unique:
            # The library name is fixed here. These are the remaining fields of chunk_key.
            distinct_keys = {row["id"]: (row["source"], row["page"], row["chunk_index"]) for row in rows}
        scores = _vector_scores(db, vector, max_hits=max_vector_hits, distinct_keys=distinct_keys)
        return rows, scores


def _bm25_scores(rows: list[tuple[str, sqlite3.Row]], query: str) -> dict[int, float]:
    terms, strong_terms = _query_lexical_terms(query)
    if not terms:
        return {}
    counts = [json.loads(row["term_frequency"]) for _, row in rows]
    average_length = sum(row["token_count"] for _, row in rows) / len(rows) or 1
    document_frequency = Counter(term for freq in counts for term in terms.intersection(freq))
    idf = {
        term: math.log1p((len(rows) - df + 0.5) / (df + 0.5))
        for term, df in document_frequency.items()
    }
    k1, b = 1.5, 0.75
    scores = {}
    for i, ((_, row), freq) in enumerate(zip(rows, counts)):
        matched = terms.intersection(freq)
        if not matched or not strong_terms.intersection(matched):
            continue
        normalization = k1 * (1 - b + b * row["token_count"] / average_length)
        score = sum(
            idf[term] * freq[term] * (k1 + 1) / (freq[term] + normalization)
            for term in sorted(matched)
        )
        if score:
            scores[i] = score
    return scores


def _query_cache_prefix(model: Embeddings | None) -> tuple[str | None, str, str] | None:
    if type(model) is not OpenAIEmbeddings or not isinstance(model.openai_api_key, SecretStr):
        return None
    return model.openai_api_base, model.model, digest(model.openai_api_key.get_secret_value())


def _cached_query_vector(key: _QueryVectorKey) -> np.ndarray | None:
    with _QUERY_VECTOR_CACHE_LOCK:
        entry = _QUERY_VECTOR_CACHE.get(key)
        if entry is None:
            return None
        expires_at, vector = entry
        if expires_at <= monotonic():
            del _QUERY_VECTOR_CACHE[key]
            return None
        _QUERY_VECTOR_CACHE.move_to_end(key)
        return vector


def _cache_query_vectors(vectors: dict[_QueryVectorKey, np.ndarray]) -> None:
    with _QUERY_VECTOR_CACHE_LOCK:
        expires_at = monotonic() + _QUERY_VECTOR_CACHE_TTL
        for key, vector in vectors.items():
            vector.setflags(write=False)
            _QUERY_VECTOR_CACHE[key] = (expires_at, vector)
            _QUERY_VECTOR_CACHE.move_to_end(key)
        while len(_QUERY_VECTOR_CACHE) > _QUERY_VECTOR_CACHE_MAXSIZE:
            _QUERY_VECTOR_CACHE.popitem(last=False)


def warm_query_vectors(
    queries: Sequence[str], embeddings: Embeddings | None = None,
    *, kb_names: Sequence[str] | None = None, kb_dir: str | Path | None = None,
) -> None:
    """Precompute default online query vectors, optionally limiting preflight to the search scope."""
    if embeddings is not None or not queries:
        return
    try:
        model = get_embedding()
        prefix = _query_cache_prefix(model)
        if prefix is None:
            return
        missing = [text for text in dict.fromkeys(queries) if _cached_query_vector((*prefix, text)) is None]
        if not missing:
            return
        if kb_names is not None:
            enforce_acl = kb_dir is None and current_identity() is not None
            if not any(
                _has_embeddings(_index_path(name, kb_dir=kb_dir), name if enforce_acl else None)
                for name in kb_names
            ):
                return
        vectors = model.embed_documents(missing)
        _cache_query_vectors({
            (*prefix, text): _normalize_vector(vector)
            for text, vector in zip(missing, vectors, strict=True)
        })
    except Exception as exc:
        _LOG.warning("批量查询向量不可用，回退逐条检索（%s）", type(exc).__name__)


def _query_vector(query: str, embeddings: Embeddings | None) -> np.ndarray | None:
    try:
        model = embeddings if embeddings is not None else get_embedding()
        if model is None:
            return None
        prefix = _query_cache_prefix(model) if embeddings is None else None
        if prefix is None:
            return _normalize_vector(model.embed_query(query))
        key = (*prefix, query)
        cached = _cached_query_vector(key)
        if cached is not None:
            return cached
        vector = _normalize_vector(model.embed_query(query))
        _cache_query_vectors({key: vector})
        return vector
    except Exception as exc:
        _LOG.warning("查询向量不可用，使用 BM25 检索（%s）", type(exc).__name__)
        return None


def _cosine_scores(rows: sqlite3.Cursor) -> dict[int, float]:
    return {chunk_id: max(-1.0, min(1.0, 1.0 - distance)) for chunk_id, distance in rows}


def _knn_covers_limit(scores: dict[int, float], max_hits: int, distinct_keys: dict[int, tuple] | None) -> bool:
    if len(scores) <= max_hits:
        return False
    last_score = next(reversed(scores.values()))
    seen = set()
    for chunk_id, score in scores.items():
        seen.add(chunk_id if distinct_keys is None else distinct_keys[chunk_id])
        if len(seen) == max_hits:
            # Any unseen ties could come first after the final chunk-ID tie-break.
            return score > last_score
    return False


def _native_vector_scores(
    db: sqlite3.Connection, vector: np.ndarray, *, max_hits: int | None, distinct_keys: dict[int, tuple] | None,
) -> dict[int, float] | None:
    if not _has_table(db, "chunks_vec_state"):
        return None
    state = db.execute("SELECT dimension, ready FROM chunks_vec_state WHERE id = 1").fetchone()
    if state is None or tuple(state) != (vector.size, 1) or not _load_sqlite_vec(db):
        return None
    try:
        count = db.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0]
        if not count:
            # The derived table can be empty even when the original vectors survived.
            return None
        requested = count if max_hits is None else min(count, max_hits + 1)
        embedding = vector.tobytes()
        while requested <= _VEC_K_LIMIT:
            scores = _cosine_scores(db.execute("""
                SELECT chunk_id, distance FROM chunks_vec
                WHERE embedding MATCH ? AND k = ? ORDER BY distance
            """, (embedding, requested)))
            if requested == count or (max_hits is not None and _knn_covers_limit(scores, max_hits, distinct_keys)):
                return scores
            if requested == _VEC_K_LIMIT:
                break
            requested = min(count, _VEC_K_LIMIT, requested * 2)
        # Keep the full ranking for hybrid search and cutoffs beyond vec0's KNN cap.
        return _cosine_scores(db.execute("""
            SELECT id, vec_distance_cosine(embedding, ?) FROM chunks
            WHERE length(embedding) = ?
        """, (embedding, vector.nbytes)))
    except sqlite3.Error as exc:
        _LOG.warning("sqlite-vec 检索失败，使用 NumPy 检索（%s）", type(exc).__name__)
        return None


def _vector_scores(
    db: sqlite3.Connection, vector: np.ndarray, *, max_hits: int | None, distinct_keys: dict[int, tuple] | None,
) -> dict[int, float]:
    native = _native_vector_scores(db, vector, max_hits=max_hits, distinct_keys=distinct_keys)
    if native is not None:
        return native
    return _numpy_vector_scores(db, vector, "1", ())


def _numpy_vector_scores(
    db: sqlite3.Connection, vector: np.ndarray, predicate: str, params: tuple,
) -> dict[int, float]:
    return {
        chunk_id: float(np.clip(np.dot(vector, np.frombuffer(blob, dtype="<f4")), -1, 1))
        for chunk_id, blob in db.execute(
            f"SELECT id, embedding FROM chunks WHERE length(embedding) = ? AND {predicate}", (vector.nbytes, *params)
        )
    }


def _rank(scores: dict[int, float]) -> list[int]:
    return sorted(scores, key=lambda i: (-scores[i], i))


def _chunk_result(kb_name: str, row: sqlite3.Row, *, include_search_prefix: bool = False) -> dict:
    result = {
        "kb_name": kb_name,
        "sources": row["source"],
        "page": row["page"],
        "chunk_index": row["chunk_index"],
        "page_contents": row["content"],
    }
    metadata = json.loads(row["metadata"])
    fields = ("sheet", "section", "search_prefix") if include_search_prefix else ("sheet", "section")
    for field in fields:
        if field in metadata and metadata[field]:
            result[field] = metadata[field]
    return result


def _search(
    names: list[str], query: str, k: int, mode: SearchMode, embeddings: Embeddings | None,
    *, kb_dir: str | Path | None = None, unique: bool = False, min_relevance: float | None = None,
) -> list[tuple[dict, sqlite3.Row]]:
    if mode not in ("hybrid", "vector", "bm25"):
        raise ValueError("检索模式必须是 hybrid、vector 或 bm25")
    if k <= 0 or not query.strip():
        return []
    indexes = [
        (name, path) for name in names if (path := _index_path(name, kb_dir=kb_dir)).is_file()
    ]
    vector = None
    enforce_acl = kb_dir is None and current_identity() is not None
    if mode != "bm25" and any(_has_embeddings(path, name if enforce_acl else None) for name, path in indexes):
        vector = _query_vector(query, embeddings)

    def read_index(name: str, path: Path):
        return _read_search_rows(
            path, vector, max_vector_hits=k if mode == "vector" else None, unique=unique,
            scope=name if enforce_acl else None,
        )

    if len(indexes) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(indexes))) as pool:
            # ACL predicates bind owner_id() in the worker. Each concurrent
            # invocation needs its own Context, including the request identity.
            pending = [pool.submit(copy_context().run, read_index, name, path) for name, path in indexes]
            batches = [task.result() for task in pending]
    else:
        batches = [read_index(name, path) for name, path in indexes]

    rows = []
    vectors = {}
    for (name, _), (indexed_rows, indexed_vectors) in zip(indexes, batches):
        vectors.update(
            (i, indexed_vectors[row["id"]])
            for i, row in enumerate(indexed_rows, start=len(rows)) if row["id"] in indexed_vectors
        )
        rows.extend((name, row) for row in indexed_rows)
    if not rows:
        return []
    lexical = _bm25_scores(rows, query)
    if mode == "hybrid" and vectors:
        scores = Counter()
        for ranking in (_rank(vectors), _rank(lexical)):
            for rank, i in enumerate(ranking, start=1):
                scores[i] += 1 / (60 + rank)
    else:
        scores = vectors if mode == "vector" and vectors else lexical

    results = []
    seen = set()
    query_terms = set(tokenize(query))
    cosine_floor = 0.5
    if len(vectors) > 1 and len(vectors) == len(rows):
        # Broadly similar scores across the visible corpus are weak evidence.
        # Estimate the background only with a full ranking, never a top-k sample.
        cosine_floor = max(cosine_floor, float(np.quantile(list(vectors.values()), 0.25)))
    for i in _rank(scores):
        name, row = rows[i]
        # BM25 and RRF are ranking scores. Use query-term coverage (including
        # stems and CJK bigrams) and above-background cosine similarity as
        # independent [0, 1] evidence for the relevance gate.
        coverage = 0.0
        if i in lexical:
            doc_terms = json.loads(row["term_frequency"])
            coverage = len(query_terms.intersection(doc_terms)) / len(query_terms)
            # In bilingual queries (e.g. Chinese sentence + English keyword), avoid
            # diluting the English keyword against dozens of Chinese n-grams.
            ascii_terms = {t for t in query_terms if t.isascii() and len(t) >= 3}
            cjk_terms = {t for t in query_terms if not t.isascii()}
            if ascii_terms and cjk_terms:
                ascii_cov = len(ascii_terms.intersection(doc_terms)) / len(ascii_terms)
                coverage = max(coverage, ascii_cov)
        vector_evidence = max(0.0, vectors.get(i, 0.0) - cosine_floor) / max(0.05, 1.0 - cosine_floor)
        relevance = max(coverage, vector_evidence)
        if min_relevance is not None and relevance < min_relevance:
            continue
        hit = {
            **_chunk_result(name, row, include_search_prefix=True),
            "score": scores[i],
            "vector_score": vectors.get(i),
            "bm25_score": lexical.get(i, 0.0),
            "relevance_score": relevance,
        }
        if unique:
            key = chunk_key(hit)
            if key in seen:
                continue
            seen.add(key)
        results.append((hit, row))
        if len(results) == k:
            break
    return results


def hybrid_search(
    kb_name: str, query: str, k: int = 4, mode: SearchMode = "hybrid",
    *, embeddings: Embeddings | None = None,
) -> list[dict]:
    return [hit for hit, _ in _search([kb_name], query, k, mode, embeddings)]


def similarity_search(
    kb_name: str, query: str, k: int = 3, *, embeddings: Embeddings | None = None
) -> list[Document]:
    return [
        Document(page_content=row["content"], metadata=json.loads(row["metadata"]))
        for _, row in _search([kb_name], query, k, "vector", embeddings)
    ]


def _search_docs(
    names: list[str], query: str, k: int, mode: SearchMode, rerank: bool,
    *, embeddings: Embeddings | None, kb_dir: str | Path | None, online_rerank: bool,
    min_relevance: float | None, rerank_candidates: int | None = None, max_per_doc: int | None = 3,
) -> list[dict]:
    threshold = relevance_threshold(min_relevance)
    if k <= 0:
        return []
    if rerank:
        # Cross-lingual questions about a long English paper need a wider
        # candidate pool: the relevant section can sit far below the top-3.
        candidate_count = rerank_candidates if rerank_candidates is not None else max(20, k * 4)
    else:
        candidate_count = k if max_per_doc is None or max_per_doc <= 0 else max(k, k * 3)
    hits = [
        hit for hit, _ in _search(
            names, query, candidate_count, mode, embeddings, kb_dir=kb_dir, unique=True,
            min_relevance=None if rerank else threshold,
        )
    ]
    if rerank:
        return rerank_hits(
            query, hits, k=k, online=online_rerank, min_relevance=min_relevance, max_per_doc=max_per_doc,
        )
    return cap_per_document(
        [{**hit, "rerank_score": None} for hit in hits], limit=k, max_per_doc=max_per_doc,
    )


def search_kb_docs(
    kb_name: str, query: str, k: int = 4, mode: SearchMode = "hybrid", rerank: bool = True,
    *, embeddings: Embeddings | None = None, kb_dir: str | Path | None = None, online_rerank: bool = True,
    min_relevance: float | None = None, rerank_candidates: int | None = None, max_per_doc: int | None = 3,
) -> list[dict]:
    return _search_docs(
        [kb_name], query, k, mode, rerank, embeddings=embeddings, kb_dir=kb_dir, online_rerank=online_rerank,
        min_relevance=min_relevance, rerank_candidates=rerank_candidates, max_per_doc=max_per_doc,
    )


def list_local_kb_names(*, kb_dir: str | Path | None = None) -> list[str]:
    root = safe_child_path(KB_DIR if kb_dir is None else kb_dir, owner_id())
    return sorted(
        entry.name for entry in root.iterdir()
        if entry.is_dir() and not entry.name.startswith(".") and not entry.is_symlink()
    ) if root.is_dir() else []


def search_all_kbs_docs(
    query: str, k: int = 4, mode: SearchMode = "hybrid", rerank: bool = True, *,
    kb_names: list[str] | None = None, embeddings: Embeddings | None = None,
    kb_dir: str | Path | None = None, online_rerank: bool = True,
    min_relevance: float | None = None, rerank_candidates: int | None = None, max_per_doc: int | None = 3,
) -> list[dict]:
    if kb_names is None:
        kb_names = list_local_kb_names(kb_dir=kb_dir)
    return _search_docs(
        list(dict.fromkeys(kb_names)), query, k, mode, rerank,
        embeddings=embeddings, kb_dir=kb_dir, online_rerank=online_rerank,
        min_relevance=min_relevance, rerank_candidates=rerank_candidates, max_per_doc=max_per_doc,
    )


def list_doc_chunks(kb_name: str, filename: str, *, limit: int = 100, offset: int = 0) -> list[dict]:
    index = _index_path(kb_name)
    if not index.is_file():
        return []
    with _connect(index, readonly=True) as db:
        if db is None or not _has_table(db, "chunks"):
            return []
        predicate, params = _document_filter(db, kb_name if current_identity() is not None else None)
        rows = db.execute(f"""
            SELECT source, page, chunk_index, content, metadata FROM chunks
            WHERE filename = ? AND {predicate} ORDER BY chunk_index, id LIMIT ? OFFSET ?
        """, (safe_filename(filename), *params, limit, offset)).fetchall()
    return [_chunk_result(kb_name, row) for row in rows]
