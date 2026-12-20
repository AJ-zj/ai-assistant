"""Offline-first retrieval, consolidation and decay of cross-session memories."""

import logging
import math
import re
import unicodedata
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from db_server import memory_repository as repository
from db_server.base import connect_db
from knowledgebase_server.vector_store import get_embedding, tokenize


DEFAULT_HALF_LIFE_DAYS = {
    "constraint": 21.0,
    "preference": 14.0,
    "project": 10.0,
    "fact": 7.0,
    "episodic": 3.0,
}
MEMORY_CATEGORIES = tuple(DEFAULT_HALF_LIFE_DAYS)
FORGET_THRESHOLD = 0.15
MAX_MEMORY_CONTENT_LENGTH = 4_000
_MIN_RELEVANCE = 0.18
_LOG = logging.getLogger(__name__)
_SENTENCES = re.compile(r"[^\r\n。！？；;!?]+(?:[。！？；;!?]+|(?=\r?\n|$))")
_ENGLISH_SENTENCE_END = re.compile(r"(?<=\.)\s+(?=[A-Z])")
_REMEMBER = re.compile(r"^(?:记住(?![了过吗么没])|Remember\b(?:\s+that\b)?)[\s，,：:]*", re.I)
_POLITENESS = re.compile(r"^(?:(?:请(?:你)?|麻烦(?:你)?)\s*|(?:Please|Kindly)\s+)", re.I)
_CONSTRAINT = re.compile(
    r"^(?:(?:以后|今后|从今(?:以后)?)[都一律\s]*)?"
    r"(?:不要|禁止|不允许|必须|Never\b|Do not\b|Don't\b|Must\b)", re.I,
)
_PREFERENCE = re.compile(
    r"^(?:我(?:更)?(?:喜欢|偏好|习惯|希望)|(?:以后|今后|从今以后)\s*(?:都|请|要|一律)?"
    r"|Always\b|(?:I\s+)?Prefer\b|I\s+(?:like|usually)\b)", re.I,
)
_PROJECT = re.compile(
    r"^(?:(?:我(?:们)?的?|这个|当前|本)?项目(?:的)?(?:代号|名称|技术栈|环境|叫|是|为)"
    r"|(?:当前|开发|运行|部署)?(?:技术栈|环境)\s*(?:是|为|用|[:：])"
    r"|(?:(?:my|our|the)\s+)?(?:project\s+(?:codename|name|stack|environment)"
    r"|tech\s+stack\b|(?:dev|runtime)\s+environment\b))", re.I,
)
_NEGATION = re.compile(
    r"不(?:要|能|用|喜欢|允许)|禁止|从不|别|勿|拒绝|无|未"
    r"|\b(?:never|not|no|avoid|disable[sd]?|forbid(?:den)?|stop|without|[a-z]+n't)\b",
    re.I,
)
_QUESTION = re.compile(
    r"(?:[?？][。.!！;；]*$|(?:是|为|叫|喜欢|偏好|习惯|希望)\s*(?:什么|哪(?:个|种|些)|多少|谁)"
    r"|(?:吗|么)[。.!！;；\s]*$|(?:^|\b(?:is|are)\s+)(?:what|which|who|where|when|whether|why|how)\b)",
    re.I,
)
_GENERAL_QUERY = re.compile(
    r"^(?:你好|您好|你能帮我吗|帮帮我|我有哪些偏好|你记得我什么|"
    r"hi|hello|help(?: me)?|what do you remember about me)[\s.!?。！？]*$", re.I,
)
_STOP_WORDS = set(
    "a an and are about can for how i in is it me my of on please the to what with you your "
    "什么 我的 你的 请问 怎么 如何 告诉 一个 可以".split(),
)


def _utc(value: datetime | str | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _timestamp(now: datetime) -> str:
    return now.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _elapsed_days(row, now: datetime) -> float:
    return max(0.0, (now - _utc(row["last_recalled_at"])).total_seconds() / 86_400)


def _effective_half_life(row) -> float:
    return row["half_life_days"] * (0.7 + 0.6 * row["importance"])


def compute_retention(row, now: datetime | str | None = None) -> float:
    """Return the current retention using the memory's most recent reinforcement."""
    if row["pinned"]:
        return 1.0
    elapsed = _elapsed_days(row, _utc(now))
    return min(1.0, row["strength"] * 2.0 ** (-elapsed / _effective_half_life(row)))


def _public_item(row, now: datetime) -> dict:
    result = dict(row)
    result.pop("embedding_blob", None)
    result["pinned"] = bool(row["pinned"])
    half_life = _effective_half_life(row)
    result["retention"] = compute_retention(row, now)
    result["effective_half_life_days"] = half_life
    result["days_until_decay"] = None if row["pinned"] else max(
        0.0, half_life * math.log2(row["strength"] / FORGET_THRESHOLD) - _elapsed_days(row, now),
    )
    return result


def _stats(rows, now: datetime) -> dict:
    active = [row for row in rows if row["status"] == "active"]
    return {
        "active_count": len(active),
        "archived_count": len(rows) - len(active),
        "pinned_count": sum(bool(row["pinned"]) for row in rows),
        "avg_retention": sum(compute_retention(row, now) for row in active) / len(active) if active else 0.0,
    }


def _terms(text: str) -> set[str]:
    # The knowledge-base tokenizer also emits Han unigrams. A single shared
    # character is too weak a signal for injecting private memories.
    return {
        token for token in tokenize(text) if token not in _STOP_WORDS
        and (len(token) > 1 or token.isascii())
    }


def _cosine(vector: np.ndarray | None, blob: bytes | None) -> float | None:
    if vector is None or not blob or len(blob) != vector.nbytes:
        return None
    other = np.frombuffer(blob, dtype="<f4").astype(np.float64)
    norm = np.linalg.norm(other)
    if not norm or not np.isfinite(norm):
        return None
    return max(0.0, min(1.0, float(np.dot(vector, other) / norm)))


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _same_memory(content: str, terms: set[str], vector, row) -> bool:
    previous = _normalized(row["content"])
    if content == previous:
        return True
    if bool(_NEGATION.search(content)) != bool(_NEGATION.search(previous)):
        return False
    other_terms = _terms(previous)
    if not terms or not other_terms:
        return False
    overlap = len(terms & other_terms) / len(terms | other_terms)
    if overlap < 0.70:
        return False
    sequence = SequenceMatcher(None, content, previous).ratio()
    if overlap >= 0.84 and sequence >= 0.86:
        return True
    return sequence >= 0.75 and (_cosine(vector, row["embedding_blob"]) or 0.0) >= 0.96


def _extract(query: str) -> list[tuple[str, str]]:
    # Classify only text stated by the user. The answer may contain guesses
    # and retrieved documents, neither of which establishes user intent.
    candidates = []
    for sentence in _SENTENCES.finditer(query):
        for part in _ENGLISH_SENTENCE_END.split(sentence.group()):
            part = part.strip()
            part = re.sub(r"^(?:[-*•]\s+|\d+[.)]\s+)", "", part)
            part = _POLITENESS.sub("", part)
            remember = _REMEMBER.match(part)
            candidate = part[remember.end():] if remember else part
            if _QUESTION.search(candidate):
                continue
            content = candidate.strip(" \t，,：:。.!！；;")
            if not content or len(content) > MAX_MEMORY_CONTENT_LENGTH:
                continue
            if _CONSTRAINT.match(content):
                category = "constraint"
            elif _PROJECT.match(content):
                if _PROJECT.fullmatch(content):
                    continue
                category = "project"
            elif _PREFERENCE.match(content):
                category = "preference"
            elif remember:
                category = "fact"
            else:
                continue
            candidates.append((category, content))
    unique = {}
    for category, content in candidates:
        unique[(category, _normalized(content))] = (category, content)
    return list(unique.values())


class MemoryManager:
    def __init__(self, db_path: str | Path | None = None, *, use_embeddings: bool = True):
        self.db_path = db_path
        self.use_embeddings = use_embeddings

    def _embed(self, text: str) -> np.ndarray | None:
        if not self.use_embeddings:
            return None
        try:
            model = get_embedding()
            if model is None:
                return None
            vector = np.asarray(model.embed_query(text), dtype=np.float64)
            norm = np.linalg.norm(vector)
            if vector.ndim != 1 or not norm or not np.isfinite(norm):
                return None
            return (vector / norm).astype("<f4")
        except Exception as exc:
            _LOG.info("记忆向量不可用，继续使用词法匹配（%s）", type(exc).__name__)
            return None

    def get_stats(self, now=None) -> dict:
        current = _utc(now)
        with connect_db(self.db_path) as db:
            return _stats(repository.retention_rows(db), current)

    def get_memory(self, memory_id: str) -> dict | None:
        with connect_db(self.db_path) as db:
            row = repository.get_item(db, memory_id)
            return _public_item(row, _utc(None)) if row is not None else None

    def list_memories(self, *, status="active", category=None, q=None, now=None) -> dict:
        current = _utc(now)
        query = _normalized(q) if q else ""
        with connect_db(self.db_path) as db:
            rows = repository.list_items(db)
        return {
            "items": [
                _public_item(row, current) for row in rows
                if (status == "all" or row["status"] == status)
                and (category is None or row["category"] == category)
                and (not query or query in _normalized(row["content"]))
            ],
            "stats": _stats(rows, current),
        }

    def create_memory(self, content: str, category: str, *, importance=0.6, half_life_days=None,
                      pinned=False, source_session_id=None, now=None) -> dict:
        current = _utc(now)
        content = content.strip()
        vector = self._embed(content)
        with connect_db(self.db_path) as db:
            row = repository.create_item(
                db, content=content, category=category, source_session_id=source_session_id, importance=importance,
                half_life_days=DEFAULT_HALF_LIFE_DAYS[category] if half_life_days is None else half_life_days,
                pinned=pinned, embedding_blob=vector.tobytes() if vector is not None else None,
                timestamp=_timestamp(current),
            )
        return _public_item(row, current)

    def update_memory(self, memory_id: str, *, action=None, content=None, category=None, importance=None,
                      half_life_days=None, pinned=None, now=None) -> dict | None:
        current = _utc(now)
        fields = {
            field: value for field, value in (
                ("category", category), ("importance", importance), ("half_life_days", half_life_days), ("pinned", pinned),
            ) if value is not None
        }
        if content is not None:
            fields["content"] = content.strip()
            vector = self._embed(fields["content"])
            fields["embedding_blob"] = vector.tobytes() if vector is not None else None
        if action == "archive":
            fields["status"] = "archived"
        with connect_db(self.db_path) as db:
            row = repository.update_item(
                db, memory_id, _timestamp(current), fields=fields,
                reinforce=action == "reinforce", restore=action == "restore",
            )
        return _public_item(row, current) if row is not None else None

    def reinforce_memory(self, memory_id: str, *, now=None, active_only=False,
                         expected: tuple[str, str] | None = None) -> dict | None:
        current = _utc(now)
        with connect_db(self.db_path) as db:
            row = repository.update_item(
                db, memory_id, _timestamp(current), reinforce=True, active_only=active_only, expected=expected,
            )
        return _public_item(row, current) if row is not None else None

    def delete_memory(self, memory_id: str) -> bool:
        with connect_db(self.db_path) as db:
            return repository.delete_item(db, memory_id)

    def apply_decay_sweep(self, now=None, forget_threshold=FORGET_THRESHOLD) -> dict:
        current = _utc(now)

        def expired(rows):
            return [
                row["id"] for row in rows if not row["pinned"]
                and compute_retention(row, current) < forget_threshold
            ]

        with connect_db(self.db_path) as db:
            active = repository.retention_rows(db, active_only=True)
            if not expired(active):
                return {"archived_count": 0, "active_count": len(active)}
            # Recheck within the write transaction so a concurrent reinforcement
            # or pin cannot get overwritten by an older read.
            db.execute("BEGIN IMMEDIATE")
            active = repository.retention_rows(db, active_only=True)
            count = repository.archive_items(db, expired(active), _timestamp(current))
            return {"archived_count": count, "active_count": len(active) - count}

    def recall_memories(self, query: str, limit=5, min_retention=FORGET_THRESHOLD, now=None,
                        *, reinforce=True) -> list[dict]:
        current = _utc(now)
        self.apply_decay_sweep(current)
        with connect_db(self.db_path) as db:
            rows = repository.list_items(db, active_only=True, include_embeddings=True)

        terms = _terms(query)
        vector = self._embed(query) if any(row["embedding_blob"] for row in rows) else None
        ranked, pinned = [], []
        for row in rows:
            retention = compute_retention(row, current)
            if retention < min_retention:
                continue
            memory_terms = _terms(row["content"])
            lexical = len(terms & memory_terms) / math.sqrt(len(terms) * len(memory_terms)) if terms and memory_terms else 0.0
            cosine = _cosine(vector, row["embedding_blob"])
            relevance = lexical if cosine is None else 0.35 * lexical + 0.65 * cosine
            weight = (0.4 + 0.6 * retention) * (0.7 + 0.3 * row["importance"])
            item = {field: row[field] for field in ("id", "category", "content")}
            item["retention"] = retention
            if relevance >= _MIN_RELEVANCE:
                ranked.append({**item, "score": relevance * weight})
            elif row["pinned"] and row["category"] in {"constraint", "preference"}:
                pinned.append({**item, "score": 0.1 * weight})
        if not ranked and _GENERAL_QUERY.fullmatch(query.strip()):
            ranked = pinned
        ranked.sort(key=lambda item: (-item["score"], -item["retention"], item["id"]))
        limit = max(0, limit)
        if not reinforce or not ranked or not limit:
            return ranked[:limit]

        confirmed = []
        with connect_db(self.db_path) as db:
            for item in ranked:
                row = repository.update_item(
                    db, item["id"], _timestamp(current), reinforce=True, active_only=True,
                    expected=(item["category"], item["content"]),
                )
                if row is not None:
                    confirmed.append(item)
                    if len(confirmed) == limit:
                        break
        return confirmed

    def extract_and_consolidate_memories(self, query: str, answer: str, session_id=None) -> list[dict]:
        candidates = _extract(query)
        if not candidates:
            return []
        prepared = [(category, content, self._embed(content)) for category, content in candidates]
        current = _utc(None)
        timestamp = _timestamp(current)
        saved = []
        with connect_db(self.db_path) as db:
            db.execute("BEGIN IMMEDIATE")
            active = {
                row["id"]: row for row in repository.list_items(db, active_only=True, include_embeddings=True)
            }
            for category, content, vector in prepared:
                normalized = _normalized(content)
                terms = _terms(normalized)
                match = next((
                    row for row in active.values() if row["category"] == category
                    and _same_memory(normalized, terms, vector, row)
                ), None)
                blob = vector.tobytes() if vector is not None else None
                if match is None:
                    row = repository.create_item(
                        db, content=content, category=category, source_session_id=session_id, importance=0.6,
                        half_life_days=DEFAULT_HALF_LIFE_DAYS[category], pinned=False,
                        embedding_blob=blob, timestamp=timestamp,
                    )
                    action = "created"
                else:
                    if blob is None and normalized == _normalized(match["content"]):
                        blob = match["embedding_blob"]
                    row = repository.update_item(
                        db, match["id"], timestamp, reinforce=True,
                        fields={"content": content, "embedding_blob": blob},
                    )
                    action = "reinforced"
                active[row["id"]] = row
                saved.append({"id": row["id"], "category": category, "content": content, "action": action})
        return saved
