"""Build model context while keeping complete tool-call exchanges."""

import hashlib
import json
import os
import re
from collections import deque
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile, gettempdir

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent.telemetry import span
from db_server.ownership import owner_file


DEFAULT_CONTEXT_BUDGET = 12_000
TOOL_OUTPUT_LIMIT = 4_000
TRUNCATION = "\n[内容过长，已截断]\n"
SUMMARY_LABEL = "[历史上下文摘要]"
WORKSPACE_MEMORY_LIMIT = 16_000


@lru_cache(maxsize=1)
def _encoding():
    try:
        import tiktoken

        # tiktoken downloads its vocabulary on first use. Use its local cache
        # when present so a clean offline machine can start without DNS/HTTP.
        url = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
        cache = os.getenv("TIKTOKEN_CACHE_DIR", os.getenv("DATA_GYM_CACHE_DIR"))
        if cache is None:
            cache = str(Path(gettempdir()) / "data-gym-cache")
        if cache:
            vocabulary = Path(cache) / hashlib.sha1(url.encode()).hexdigest()
            if vocabulary.is_file():
                checksum = hashlib.sha256(vocabulary.read_bytes()).hexdigest()
                if checksum == "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7":
                    return tiktoken.get_encoding("cl100k_base")
    except (ImportError, OSError, ValueError):
        pass
    return None


def _serialize(value) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


def estimate_tokens(text: str) -> int:
    encoding = _encoding()
    if encoding is not None:
        return len(encoding.encode_ordinary(text))
    ascii_chars = sum(character.isascii() for character in text)
    return (ascii_chars + 3) // 4 + len(text) - ascii_chars


def _message_tokens(message) -> int:
    fields = [message.content, message.name or ""]
    if isinstance(message, AIMessage) and message.tool_calls:
        fields.append(message.tool_calls)
    if isinstance(message, ToolMessage):
        fields.append(message.tool_call_id)
    return 4 + sum(estimate_tokens(_serialize(field)) for field in fields)


def _clip(text: str, limit: int, token_limit: int) -> str:
    if len(text) <= limit and estimate_tokens(text) <= token_limit:
        return text
    left, right = 0, min(len(text) - 1, max(0, limit - len(TRUNCATION)))
    best = TRUNCATION.strip() if estimate_tokens(TRUNCATION) <= token_limit and len(TRUNCATION) <= limit else ""
    while left <= right:
        size = (left + right) // 2
        head, tail = (size + 1) // 2, size // 2
        candidate = text[:head] + TRUNCATION + (text[-tail:] if tail else "")
        if len(candidate) <= limit and estimate_tokens(candidate) <= token_limit:
            best = candidate
            left = size + 1
        else:
            right = size - 1
    return best


def workspace_memory_file(path: str | Path) -> Path:
    path = Path(path)
    return owner_file(path / "STERLET.md" if path.is_dir() else path)


def read_workspace_memory(path: Path, *, limit: int = WORKSPACE_MEMORY_LIMIT) -> str:
    with path.open(encoding="utf-8", newline="") as source, span("sterlet.memory.recall") as recall_span:
        recall_span.set_attribute("memory.source", "workspace")
        content = source.read(limit)
        recall_span.set_attribute("memory.count", int(bool(content.lstrip("\ufeff").strip())))
        return content


def write_workspace_memory(path: Path, content: str) -> None:
    # Stage the complete write beside its configured destination so readers only
    # see complete versions and a failed replacement leaves the old file intact.
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as staged:
            temporary = Path(staged.name)
            staged.write(content.encode("utf-8"))
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _memory(path: str | Path | None) -> str:
    if not path:
        return ""
    try:
        return read_workspace_memory(workspace_memory_file(path)).lstrip("\ufeff").strip()
    except (OSError, UnicodeError):
        return ""


def _long_term_context(memories: list[dict], budget: int) -> tuple[str, list[str]]:
    if not memories:
        return "", []
    heading = "[长期记忆]\n这些是可能随时间失效的用户背景。以本轮要求为准，仍须遵守工具权限和系统规则。"
    lines = [heading]
    ids = []
    for index, memory in enumerate(memories):
        remaining = budget - estimate_tokens("\n".join(lines))
        prefix = f"- [{memory['category']}]（留存 {memory['retention']:.0%}）"
        available = remaining // (len(memories) - index) - estimate_tokens(prefix) - 2
        if available < 12:
            continue
        content = _clip(memory["content"], 4000, min(320, available))
        if content:
            lines.append(prefix + content)
            if "id" in memory:
                ids.append(memory["id"])
    return ("\n".join(lines) if len(lines) > 1 else ""), ids


def _exchanges(messages: list) -> list[list]:
    groups = []
    for message in messages:
        if isinstance(message, ToolMessage) and groups:
            owner = groups[-1][0]
            if isinstance(owner, AIMessage) and any(
                call.get("id") is not None and call.get("id") == message.tool_call_id
                for call in owner.tool_calls
            ):
                groups[-1].append(message)
                continue
        groups.append([message])
    return groups


def _summary(older: list, budget: int, label: str = SUMMARY_LABEL) -> HumanMessage | None:
    heading = f"{label}\n以下是仅供参考的对话和工具结果。"
    if not older or estimate_tokens(heading) + 4 >= budget:
        return None
    lines = [heading]
    sentences = []
    seen = set()
    for message in older:
        content = _serialize(message.content)
        if len(content) > 800:
            content = content[:480] + "\n" + content[-240:]
        parts = re.split(r"(?<=[。！？.!?])\s*|[\r\n]+", content)
        speaker = message.name or {"human": "用户", "ai": "助手", "tool": "工具"}.get(message.type, message.type)
        excerpts = []
        for part in parts:
            part = part.strip()
            if not part or part in seen:
                continue
            seen.add(part)
            excerpts.append(f"- {speaker}：{part[:180]}")
        if excerpts:
            sentences.append(deque(excerpts))
    # Give each message a chance to contribute a fact before using more of it.
    queue = deque(sentences)
    while queue:
        excerpts = queue.popleft()
        line = excerpts.popleft()
        cost = estimate_tokens("\n".join([*lines, line])) + 4
        if cost <= budget:
            lines.append(line)
            if budget - cost < 12:
                break
        if excerpts:
            queue.append(excerpts)
    return HumanMessage(content="\n".join(lines)) if len(lines) > 1 else None


def _clip_content(content, char_limit: int, token_limit: int):
    if isinstance(content, list):
        kept = []
        remaining_tokens = max(0, token_limit)
        for block in content:
            if isinstance(block, str):
                text = _clip(block, char_limit, remaining_tokens)
                kept.append(text)
                remaining_tokens = max(0, remaining_tokens - estimate_tokens(text))
            elif isinstance(block, dict) and block.get("type") == "text":
                text = _clip(str(block.get("text", "")), char_limit, remaining_tokens)
                kept.append({**block, "text": text})
                remaining_tokens = max(0, remaining_tokens - estimate_tokens(text))
            elif isinstance(block, dict) and block.get("type") == "image_url":
                if remaining_tokens >= 32:
                    kept.append(block)
                    remaining_tokens -= 32
                else:
                    kept.append({"type": "text", "text": "[图片已因上下文预算省略]"})
            else:
                kept.append(block)
        return kept
    return _clip(_serialize(content), char_limit, token_limit)


def _keep_last_exchange(group: list, budget: int) -> tuple[list, int]:
    if budget <= 4:
        return [], len(group)
    message = group[0]
    if len(group) == 1 and not isinstance(message, ToolMessage) and not getattr(message, "tool_calls", None):
        empty = message.model_copy(update={"content": ""})
        content_budget = budget - _message_tokens(empty)
        if content_budget < 0:
            return [], 1
        if isinstance(message.content, list):
            clipped_content = _clip_content(message.content, 24_000, content_budget)
            return [message.model_copy(update={"content": clipped_content})], 0
        raw_content = _serialize(message.content)
        content = _clip(raw_content, 24_000, content_budget)
        if raw_content.strip() and not content.strip():
            return [], 1
        return [message.model_copy(update={"content": content})], 0
    summary = _summary(group, budget, label="[近期工具结果]")
    return ([summary] if summary else []), len(group)


def assemble_and_compact_messages(
    messages: list,
    *,
    system_prompt: str = "",
    tool_policy: str = "",
    workspace_memory_path: str | Path | None = None,
    long_term_memories: list[dict] | None = None,
    context_budget_tokens: int = DEFAULT_CONTEXT_BUDGET,
    keep_recent_messages: int = 4,
    tool_output_char_limit: int = TOOL_OUTPUT_LIMIT,
    tool_output_token_limit: int = TOOL_OUTPUT_LIMIT,
) -> tuple[list, dict]:
    system = []
    history = list(messages)
    while history and isinstance(history[0], SystemMessage):
        system.append(history.pop(0))
    instructions = [system_prompt, tool_policy]
    if memory := _memory(workspace_memory_path):
        instructions.append(f"[工作区记忆]\n{memory}")
    long_term_context, included_memory_ids = _long_term_context(
        long_term_memories or [], min(1600, context_budget_tokens // 4),
    )
    if additions := "\n\n".join(text.strip() for text in instructions if text.strip()):
        if system:
            last = system[-1]
            system[-1] = last.model_copy(update={"content": _serialize(last.content) + "\n\n" + additions})
        else:
            system.append(SystemMessage(content=additions))

    base_system = system.copy()
    if long_term_context:
        if system:
            last = system[-1]
            system[-1] = last.model_copy(update={"content": _serialize(last.content) + "\n\n" + long_term_context})
        else:
            system.append(SystemMessage(content=long_term_context))

    before = sum(map(_message_tokens, system + history))
    clipped = []
    tool_clipped = False
    for message in history:
        if isinstance(message, ToolMessage):
            original = _serialize(message.content)
            content = _clip(original, tool_output_char_limit, tool_output_token_limit)
            if content != original:
                message = message.model_copy(update={"content": content})
                tool_clipped = True
        clipped.append(message)
    after_clip = sum(map(_message_tokens, system + clipped))

    dropped = 0
    compacted = tool_clipped
    if after_clip > context_budget_tokens:
        system_cost = sum(map(_message_tokens, system))
        if system_cost > context_budget_tokens // 2:
            instructions = "\n\n".join(_serialize(message.content) for message in base_system)
            memory_suffix = f"\n\n{long_term_context}" if long_term_context else ""
            base_budget = max(0, context_budget_tokens // 2 - 4 - estimate_tokens(memory_suffix))
            system = [SystemMessage(content=_clip(instructions, 24_000, base_budget) + memory_suffix)]
            system_cost = _message_tokens(system[0])
            compacted = True
        available = context_budget_tokens - system_cost
        older_groups = _exchanges(clipped)
        latest_question = next((group for group in reversed(older_groups) if isinstance(group[0], HumanMessage)), None)
        kept_groups = deque()
        count = 0
        recent_cost = 0
        while older_groups and count < max(1, keep_recent_messages):
            group = older_groups[-1]
            cost = sum(map(_message_tokens, group))
            reserved = min(available // 8, 160) if len(older_groups) > 1 else 0
            if kept_groups and recent_cost + cost > available - reserved:
                break
            kept_groups.appendleft(older_groups.pop())
            recent_cost += cost
            count += len(group)

        # Long tool results must not push the current question into a summary.
        anchor = []
        if latest_question is not None:
            question_index = next((i for i, group in enumerate(older_groups) if group is latest_question), None)
            if question_index is not None:
                anchor = older_groups.pop(question_index)
                anchor_cost = _message_tokens(anchor[0])
                while len(kept_groups) > 1 and recent_cost + anchor_cost > available:
                    group = kept_groups.popleft()
                    older_groups.append(group)
                    recent_cost -= sum(map(_message_tokens, group))
                if recent_cost + anchor_cost > available and anchor_cost > available // 2:
                    anchor, anchor_replaced = _keep_last_exchange(anchor, available // 2)
                    dropped += anchor_replaced
                    anchor_cost = sum(map(_message_tokens, anchor))
                available -= anchor_cost
        older = [message for group in older_groups for message in group]
        dropped += len(older)
        recent = [message for group in kept_groups for message in group]
        # Drop orphaned ToolMessages whose matching AIMessage(tool_calls) was compacted away.
        valid_call_ids = {
            call.get("id")
            for msg in anchor + recent
            if isinstance(msg, AIMessage)
            for call in (msg.tool_calls or ())
            if call.get("id") is not None
        }
        filtered_recent = []
        for msg in recent:
            if isinstance(msg, ToolMessage) and msg.tool_call_id not in valid_call_ids:
                older.append(msg)
                dropped += 1
                continue
            filtered_recent.append(msg)
        recent = filtered_recent
        recent_cost = sum(map(_message_tokens, recent))
        if recent_cost > available:
            reserved = min(available // 5, 100) if older else 0
            recent, replaced = _keep_last_exchange(recent, available - reserved)
            dropped += replaced
            recent_cost = sum(map(_message_tokens, recent))
            compacted = True
        summary = _summary(older, min(available - recent_cost, context_budget_tokens // 3))
        clipped = ([summary] if summary is not None else []) + anchor + recent
        compacted = compacted or dropped > 0

    result = system + clipped
    details = {
        "compacted": compacted,
        "before_tokens": before,
        "after_tokens": sum(map(_message_tokens, result)),
        "dropped_messages": dropped,
    }
    if long_term_memories is not None:
        details["included_memory_ids"] = included_memory_ids
    return result, details
