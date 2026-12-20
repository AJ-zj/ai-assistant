"""Default plugin implementations ("body modules") for Sterlet Agent.

Each plugin encapsulates one concern so the graph router and assembler stay thin:
- OpenAICompatModelProvider: constructs ChatOpenAI with safe gateway flags
- CatalogContextProvider: resolves kb_scope/catalog, detects missing entities, compacts history
- GroundingGuardrail & EntitySubstitutionGuardrail: shared post-draft verifiers
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Iterable
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from agent.context_manager import DEFAULT_CONTEXT_BUDGET, assemble_and_compact_messages
from agent.contracts import Guardrail, GuardrailVerdict, TurnContext
from auth.security import current_identity
from config import setting
from config.kb_scope import NO_KB_SCOPE, normalize_kb_scope
from config.prompt import KB_SELECTION_PROMPT
from db_server.knowledge_base_repository import kb_catalog_for_scope


# Guardrail B: phrases that claim knowledge-base content (or a failed retrieval)
# even though knowledge_search has not run in this turn yet.
KB_CLAIM_PATTERN = re.compile(
    r"知识库中未检索到|未检索到相关依据|根据知识库|查阅.{0,20}知识库|需要检索相关"
)
_ASCII_ENTITY = re.compile(r"\b[A-Za-z][A-Za-z0-9_+-]{1,}\b")
_STOP_ENTITIES = frozenset({
    "the", "and", "for", "with", "from", "into", "this", "that", "what", "which",
    "how", "why", "who", "when", "where", "are", "was", "were", "have", "has", "had",
    "can", "could", "will", "would", "not", "all", "one", "two", "vs", "pdf", "doc",
    "txt", "md", "kb", "api", "llm", "rag", "id", "ok", "no", "yes",
})
_NEGATION_CUE = re.compile(
    r"未提及|未检索到|未涉及|未包含|未出现|未研究|没有提及|没有研究|并未|不包含|并没有|不是|并非|而非|不含|不包括|不涉及"
)
_CALCULATION_CUE = re.compile(
    r"计算|换算|折合|合计|总计|求和|平均|环比|同比|差值|相差|增幅|约合|推算|等于|总和|占比约|＝|="
)
_CN_QUOTED_ENTITY = re.compile(r"[「『“《]([^」』”》\n]{2,20})[」』”》]")
_CN_SUFFIX_ENTITY = re.compile(r"([\u4e00-\u9fff]{2,6})(算法|模型|架构|框架|协议)")
_CN_CHAR = re.compile(r"[\u4e00-\u9fff]")
_CN_STOP_TERMS = frozenset({
    "全部知识库", "相关依据", "以下内容", "注意事项", "核心结论", "原始文档", "可用知识库",
    "原文内容", "用户问题", "联系我们", "系统提示", "知识库", "当前会话", "研究计划",
})
_CN_STOP_PREFIXES = (
    "什么", "哪个", "哪些", "相关", "当前", "现有", "这个", "那种", "这种", "所有",
    "其他", "一般", "常见", "传统", "核心", "基础", "默认", "具体", "目标", "任何",
    "原文", "本文", "提出", "采用", "基于", "使用", "关于", "对于", "介绍", "对比",
    "该", "本", "新", "旧", "主",
)
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<!\d)(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*"
    r"(个工作日|工作日|万元|亿元|美元|USD|RMB|CNY|元|分钟|小时|毫秒|ms|个月|天|日|周|年|秒|[%％])",
    re.I,
)
_UNIT_ALIASES = {
    "%": "pct", "％": "pct",
    "万元": "cny_wan", "亿元": "cny_yi",
    "元": "cny", "rmb": "cny", "cny": "cny",
    "美元": "usd", "usd": "usd",
    "个工作日": "workday", "工作日": "workday",
    "分钟": "minute", "小时": "hour", "天": "day", "日": "day",
    "周": "week", "个月": "month", "年": "year",
    "毫秒": "ms", "ms": "ms", "秒": "second",
}
_UNIT_CANONICAL: dict[str, tuple[str, Decimal]] = {
    "cny": ("cny_base", Decimal("1")),
    "cny_wan": ("cny_base", Decimal("10000")),
    "cny_yi": ("cny_base", Decimal("100000000")),
    "ms": ("duration_sec", Decimal("0.001")),
    "second": ("duration_sec", Decimal("1")),
    "minute": ("duration_sec", Decimal("60")),
    "hour": ("duration_sec", Decimal("3600")),
    "day": ("duration_sec", Decimal("86400")),
    "week": ("duration_sec", Decimal("604800")),
}
_RATIO_DECIMAL_RE = re.compile(r"(?<![.\d])0\.\d{1,4}(?!\d)")
_CALENDAR_DATE_DAY_RE = re.compile(r"\d{1,2}\s*月\s*$")
_CLAUSE_SPLIT_RE = re.compile(r"[。！？；;，,\n]+")

GROUNDING_CORRECTION = (
    "【系统纠偏】你刚才的草稿在未取得有效检索依据前作出了知识库结论，或使用了不存在的 [n] 引用编号。"
    "当前存在可用私有知识库，请立即调用 knowledge_search 检索真实原文"
    "（必要时用 queries 提供多角度检索，或传 kb_name=null 跨库检索）；"
    "若确认无需检索，回答中严禁出现 [n] 引用标号，也不得声称已检索或未检索到知识库内容。"
)


def extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(
        item if isinstance(item, str) else item.get("text", "")
        for item in content
        if isinstance(item, str) or (isinstance(item, dict) and item.get("type") == "text")
    )


def current_turn_kb(messages: list) -> tuple[str, list[ToolMessage]]:
    last_human = -1
    for index, message in enumerate(messages):
        if isinstance(message, HumanMessage):
            last_human = index
    if last_human < 0:
        return "", []
    user_text = extract_text(messages[last_human].content)
    kb_messages = [
        message for message in messages[last_human + 1:]
        if isinstance(message, ToolMessage) and message.name == "knowledge_search"
    ]
    return user_text, kb_messages


def _extract_cn_entities(user_text: str) -> list[tuple[str, str]]:
    """Return (display_term, core_stem) pairs for high-precision Chinese proper nouns."""
    items: list[tuple[str, str]] = []
    seen: set[str] = set()
    for match in _CN_QUOTED_ENTITY.finditer(user_text):
        term = match.group(1).strip()
        if not _CN_CHAR.search(term) or term in _CN_STOP_TERMS or term in seen:
            continue
        stem = re.sub(r"(?:算法|模型|架构|框架|协议|方法|系统)$", "", term).strip()
        core = stem if len(stem) >= 2 else term
        seen.add(term)
        items.append((term, core))
    for match in _CN_SUFFIX_ENTITY.finditer(user_text):
        stem, suffix = match.group(1), match.group(2)
        if stem.endswith(tuple(_CN_STOP_PREFIXES)) or any(stem.startswith(p) for p in _CN_STOP_PREFIXES):
            continue
        # Trim leading Chinese function words often captured before the entity name.
        trimmed = re.sub(r"^(?:里|中|的|关于|在|是|和|与|及|对|把|将)+", "", stem).strip()
        if len(trimmed) < 2 or trimmed in _CN_STOP_TERMS:
            continue
        full = trimmed + suffix
        if full in seen or any(trimmed == existing_core for _, existing_core in items):
            continue
        seen.add(full)
        items.append((full, trimmed))
    return items


def missing_entities_in_evidence(user_text: str, evidence_text: str) -> list[str]:
    """Find user-named ASCII and Chinese proper nouns absent from retrieved evidence."""
    if not user_text:
        return []
    folded = (evidence_text or "").casefold()
    missing: list[str] = []
    seen: set[str] = set()
    for token in _ASCII_ENTITY.findall(user_text):
        key = token.casefold()
        if key in _STOP_ENTITIES or key in seen:
            continue
        seen.add(key)
        if key not in folded:
            missing.append(token)
    for display_term, core_stem in _extract_cn_entities(user_text):
        if display_term.casefold() in seen:
            continue
        seen.add(display_term.casefold())
        if display_term.casefold() not in folded and core_stem.casefold() not in folded:
            missing.append(display_term)
    return missing


def turn_evidence_text(kb_messages: Iterable[ToolMessage], extra_tool_messages: Iterable[ToolMessage] = ()) -> str:
    """Concatenate non-error evidence content and citation snippets for verification."""
    parts: list[str] = []
    for msg in (*kb_messages, *extra_tool_messages):
        if msg.status == "error":
            continue
        parts.append(extract_text(msg.content))
        if isinstance(msg.artifact, dict):
            for cite in msg.artifact.get("citations", []):
                parts.append(str(cite.get("source") or ""))
                parts.append(str(cite.get("content") or cite.get("snippet") or cite.get("page_content") or ""))
    return "\n".join(part for part in parts if part)


def _normalize_number(raw: str) -> Decimal | None:
    try:
        return Decimal(raw.replace(",", "")).normalize()
    except InvalidOperation:
        return None


def _extract_numeric_claims(text: str, *, skip_unasserted_clauses: bool) -> list[tuple[Decimal, str, str]]:
    """Extract (normalized_value, unit_key, raw_display) tuples for key quantitative claims."""
    if not text:
        return []
    # Strip markdown link/citation indices like [1] so they are never treated as values.
    cleaned = re.sub(r"\[\d+\](?!\()", "", text)
    segments = _CLAUSE_SPLIT_RE.split(cleaned) if skip_unasserted_clauses else [cleaned]
    claims: list[tuple[Decimal, str, str]] = []
    for seg in segments:
        if skip_unasserted_clauses and (_NEGATION_CUE.search(seg) or _CALCULATION_CUE.search(seg)):
            continue
        for match in _NUMERIC_TOKEN_RE.finditer(seg):
            raw_num, raw_unit = match.group(1), match.group(2)
            unit_key = _UNIT_ALIASES.get(raw_unit.casefold())
            if unit_key is None:
                continue
            value = _normalize_number(raw_num)
            if value is None:
                continue
            # Ignore calendar years (e.g., 2026年) and month-day dates (e.g., 3月15日).
            if unit_key == "year" and 1900 <= value <= 2199 and value == int(value):
                continue
            if unit_key == "day" and raw_unit == "日" and _CALENDAR_DATE_DAY_RE.search(seg[:match.start()]):
                continue
            claims.append((value, unit_key, f"{raw_num}{raw_unit}"))
    return claims


def _canonical_numeric_key(value: Decimal, unit_key: str) -> tuple[Decimal, str]:
    conv = _UNIT_CANONICAL.get(unit_key)
    if conv is None:
        return value.normalize(), unit_key
    family, factor = conv
    return (value * factor).normalize(), family


def find_ungrounded_numbers(answer_text: str, evidence_text: str) -> list[str]:
    """Return quantitative claims absent from evidence after equivalent unit conversion.

    Supports exact cross-unit equivalents within safe families:
    - currency: 1 万元 == 10000 元, 1 亿元 == 10000 万元
    - duration: 1 小时 == 60 分钟, 48 小时 == 2 天, 1000 毫秒 == 1 秒
    - ratios: bare 0.85 in evidence matches 85% in answer (strictly 0 < x <= 1)
    Workdays, calendar months/years, and USD remain distinct so 5个工作日 != 5天.
    """
    if not answer_text or not evidence_text.strip():
        return []
    evidence_keys = {
        _canonical_numeric_key(val, unit)
        for val, unit, _ in _extract_numeric_claims(evidence_text, skip_unasserted_clauses=False)
    }
    for ratio_raw in _RATIO_DECIMAL_RE.findall(evidence_text):
        ratio = _normalize_number(ratio_raw)
        if ratio is not None and Decimal("0") < ratio <= Decimal("1"):
            evidence_keys.add(((ratio * Decimal("100")).normalize(), "pct"))
    mismatched: list[str] = []
    seen: set[tuple[Decimal, str]] = set()
    for val, unit, display in _extract_numeric_claims(answer_text, skip_unasserted_clauses=True):
        key = _canonical_numeric_key(val, unit)
        if key in evidence_keys or key in seen:
            continue
        seen.add(key)
        mismatched.append(display)
    return mismatched


def missing_query_entities(user_text: str, kb_messages: list[ToolMessage]) -> list[str]:
    return missing_entities_in_evidence(user_text, turn_evidence_text(kb_messages))


def has_entity_substitution(answer: str, missing: list[str]) -> bool:
    if not answer or not missing:
        return False
    lowered = answer.casefold()
    mentioned = [entity for entity in missing if entity.casefold() in lowered]
    if not mentioned:
        return False
    clauses = re.split(r"[。！？；;，,\n]+", answer)
    for entity in mentioned:
        equate = re.compile(
            rf"{re.escape(entity)}.{{0,28}}(?:Ours|proposed(?:\s+method)?|本文(?:所?提)?方法)",
            re.I | re.S,
        )
        for clause in clauses:
            if equate.search(clause) and not _NEGATION_CUE.search(clause):
                return True
    return not _NEGATION_CUE.search(answer)


def strip_invalid_citation_marks(answer: str, valid_indices: set[str]) -> str:
    return re.sub(
        r"\[(\d+)\](?!\()",
        lambda match: match.group(0) if match.group(1).lstrip("0") in valid_indices else "",
        answer,
    )


def resolve_kb_scope(state: dict[str, Any], config: RunnableConfig) -> list[str]:
    return normalize_kb_scope(config.get("configurable", {}).get("kb_scope", state.get("kb_scope")))


class OpenAICompatModelProvider:
    """Default OpenAI-compatible gateway adapter for ChatOpenAI."""

    _STREAM_USAGE_HOSTS = frozenset({"api.siliconflow.cn", "api.siliconflow.com", "api.openai.com"})

    def __init__(
        self,
        *,
        model_name: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: int | None = None,
    ):
        self._model_name = model_name
        self._api_key = api_key
        self._base_url = base_url
        self._timeout = timeout

    def resolve(self, *, temperature: float = 0.5, max_tokens: int = 1024) -> Any:
        from langchain_openai import ChatOpenAI

        resolved_base = (
            self._base_url
            or setting.get_env("SILICONFLOW_BASE_URL", setting.DEFAULT_BASE_URL)
            or setting.DEFAULT_BASE_URL
        )
        resolved_model = (
            self._model_name
            or setting.get_env("CHAT_MODEL", setting.DEFAULT_CHAT_MODEL)
            or setting.DEFAULT_CHAT_MODEL
        )
        resolved_key = self._api_key if self._api_key is not None else setting.get_env("SILICONFLOW_API_KEY")
        # Custom OpenAI-compatible gateways may reject the stream_options field.
        stream_usage = urlsplit(resolved_base).hostname in self._STREAM_USAGE_HOSTS
        return ChatOpenAI(
            model=resolved_model,
            api_key=resolved_key,
            base_url=resolved_base,
            streaming=True,
            stream_usage=stream_usage,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=self._timeout or setting.TIME_OUT,
        )


class CatalogContextProvider:
    """Assembles KB catalog metadata, entity checks, memory, and compacted context."""

    async def prepare(
        self,
        state: dict[str, Any],
        config: RunnableConfig,
        *,
        base_instructions: str,
        workspace_memory_path: str | Path | None,
        keep_recent_messages: int,
        extra_reminders: Iterable[str] = (),
    ) -> TurnContext:
        instructions = base_instructions
        for reminder in extra_reminders:
            if reminder:
                instructions += "\n" + reminder

        scope = resolve_kb_scope(state, config)
        general_only = NO_KB_SCOPE in scope
        visible = None
        if general_only:
            instructions += "\n当前会话仅使用通用对话与工具，禁止检索私有知识库。"
        else:
            catalog = config.get("configurable", {}).get("kb_catalog", state.get("kb_catalog"))
            if catalog is None and current_identity() is not None:
                catalog = await asyncio.to_thread(kb_catalog_for_scope, scope)
            visible = [
                {field: kb.get(field, "" if field == "kb_info" else 0) for field in ("kb_name", "kb_info", "doc_count")}
                for kb in catalog or [] if scope == ["all"] or kb["kb_name"] in scope
            ]
            instructions += "\n" + KB_SELECTION_PROMPT + "\n[当前可用知识库清单]\n"
            instructions += json.dumps(visible, ensure_ascii=False) if visible else "当前没有可用的私有知识库"

        turn_user_text, turn_kb_messages = current_turn_kb(state["messages"])
        turn_kb_citations = any(
            (msg.artifact or {}).get("citations")
            for msg in turn_kb_messages if msg.status != "error"
        )
        missing_entities = (
            missing_query_entities(turn_user_text, turn_kb_messages)
            if turn_kb_citations
            else []
        )
        last_human = max((i for i, m in enumerate(state["messages"]) if isinstance(m, HumanMessage)), default=-1)
        extra_calc_msgs = (
            [
                m for m in state["messages"][last_human + 1:]
                if isinstance(m, ToolMessage) and m.name == "code_interpreter" and m.status != "error"
            ]
            if last_human >= 0 else []
        )
        evidence_text = turn_evidence_text(turn_kb_messages, extra_calc_msgs) if turn_kb_citations else ""
        if missing_entities:
            joined = "、".join(missing_entities)
            instructions += (
                f"\n[系统核验提醒] 用户提问中提到的专有名词「{joined}」在本次检索到的知识库原文中并未出现。"
                f"你必须在回答开头明确说明原文未提及「{joined}」，指出原文实际研究或对比的对象，"
                f"严禁将原文的 Ours、proposed method 或其他模型数据偷换为「{joined}」。"
            )

        memory_path = workspace_memory_path if workspace_memory_path is not None else setting.WORKSPACE_MEMORY_PATH
        memories = state.get("long_term_memories")
        messages, compaction = assemble_and_compact_messages(
            state["messages"],
            system_prompt=instructions,
            workspace_memory_path=memory_path if state.get("include_workspace_memory", True) else None,
            long_term_memories=memories,
            context_budget_tokens=state.get("context_budget_tokens", DEFAULT_CONTEXT_BUDGET),
            keep_recent_messages=keep_recent_messages,
        )
        included_ids = set(compaction.pop("included_memory_ids", ()))
        return TurnContext(
            messages=messages,
            compaction=compaction,
            visible_kbs=visible,
            general_only=general_only,
            scope=scope,
            turn_user_text=turn_user_text,
            turn_kb_messages=turn_kb_messages,
            turn_kb_citations=turn_kb_citations,
            missing_entities=missing_entities,
            included_memory_ids=included_ids,
            evidence_text=evidence_text,
        )


class GroundingGuardrail:
    """Blocks fabricated [n] marks and KB claims made without prior retrieval."""

    name = "grounding_guard"

    def check(
        self,
        *,
        answer_text: str,
        valid_indices: set[str],
        executed_tools: set[str],
        has_kb_docs: bool,
        missing_entities: list[str],
        turn_kb_citations: bool,
        telemetry: dict[str, Any],
        evidence_text: str = "",
    ) -> GuardrailVerdict:
        cleaned = strip_invalid_citation_marks(answer_text, valid_indices)
        fabricated_marks = cleaned != answer_text
        ungrounded_claim = (
            has_kb_docs
            and "knowledge_search" not in executed_tools
            and bool(KB_CLAIM_PATTERN.search(answer_text))
        )
        issues = []
        if fabricated_marks:
            issues.append("invalid_citation_mark")
        if ungrounded_claim:
            issues.append("ungrounded_kb_claim")
        if issues and not telemetry.get(self.name):
            return GuardrailVerdict(
                name=self.name,
                passed=False,
                correction_prompt=GROUNDING_CORRECTION,
                issues=tuple(issues),
            )
        return GuardrailVerdict(name=self.name, passed=not issues, issues=tuple(issues))


class EntitySubstitutionGuardrail:
    """Blocks equating an unmentioned user-named technical entity with Ours/proposed method."""

    name = "entity_guard"

    def check(
        self,
        *,
        answer_text: str,
        valid_indices: set[str],
        executed_tools: set[str],
        has_kb_docs: bool,
        missing_entities: list[str],
        turn_kb_citations: bool,
        telemetry: dict[str, Any],
        evidence_text: str = "",
    ) -> GuardrailVerdict:
        if (
            missing_entities
            and turn_kb_citations
            and has_entity_substitution(answer_text, missing_entities)
        ):
            if not telemetry.get(self.name):
                joined = "、".join(missing_entities)
                prompt = (
                    f"【系统实体核对纠偏】你的草稿出现了检索原文中未包含的「{joined}」，"
                    f"或将其与原文的「Ours / proposed method」混为一谈。"
                    f"请立即重写：首句必须明确否定错误前提，指出检索到的原文并未提及「{joined}」"
                    f"并点明原文实际研究或对比的模型/对象名称，严禁把 Ours 的指标写成「{joined}」的结果。"
                )
                return GuardrailVerdict(
                    name=self.name,
                    passed=False,
                    correction_prompt=prompt,
                    issues=("entity_substitution",),
                )
            return GuardrailVerdict(name=self.name, passed=False, issues=("entity_substitution",))
        return GuardrailVerdict(name=self.name, passed=True)


class NumericConsistencyGuardrail:
    """Blocks quantitative claims (%, currency, SLA durations) unsupported by retrieved evidence."""

    name = "numeric_guard"

    def check(
        self,
        *,
        answer_text: str,
        valid_indices: set[str],
        executed_tools: set[str],
        has_kb_docs: bool,
        missing_entities: list[str],
        turn_kb_citations: bool,
        telemetry: dict[str, Any],
        evidence_text: str = "",
    ) -> GuardrailVerdict:
        if not turn_kb_citations or not evidence_text.strip():
            return GuardrailVerdict(name=self.name, passed=True)
        mismatched = find_ungrounded_numbers(answer_text, evidence_text)
        if not mismatched:
            return GuardrailVerdict(name=self.name, passed=True)
        if not telemetry.get(self.name):
            joined = "、".join(mismatched[:6])
            prompt = (
                f"【系统数值核对纠偏】你的草稿出现了当前检索原文中未直接出现的数值：{joined}。"
                "请逐项核对原文并重写：若为原文已有规定，必须使用原文精确数值；"
                "若为计算/换算结果，请明确标注“计算/换算”并写出依据公式；若原文未提及，请直接说明未检索到。"
            )
            return GuardrailVerdict(
                name=self.name,
                passed=False,
                correction_prompt=prompt,
                issues=("numeric_mismatch",),
            )
        return GuardrailVerdict(name=self.name, passed=False, issues=("numeric_mismatch",))


def default_guardrails() -> list[Guardrail]:
    return [GroundingGuardrail(), EntitySubstitutionGuardrail(), NumericConsistencyGuardrail()]


def verify_draft_with_guardrails(
    guardrails: Iterable[Guardrail],
    *,
    answer_text: str,
    valid_indices: set[str],
    executed_tools: set[str],
    has_kb_docs: bool,
    missing_entities: list[str],
    turn_kb_citations: bool,
    telemetry: dict[str, Any],
    evidence_text: str = "",
) -> list[GuardrailVerdict]:
    """Run all configured guardrails and return their verdicts in order."""
    return [
        guard.check(
            answer_text=answer_text,
            valid_indices=valid_indices,
            executed_tools=executed_tools,
            has_kb_docs=has_kb_docs,
            missing_entities=missing_entities,
            turn_kb_citations=turn_kb_citations,
            telemetry=telemetry,
            evidence_text=evidence_text,
        )
        for guard in guardrails
    ]
