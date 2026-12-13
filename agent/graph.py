"""LangGraph tool-calling loop and the public events it produces."""

import asyncio
import json
import logging
import re
from time import perf_counter
from typing import NotRequired, TypedDict
from urllib.parse import urlsplit

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from agent.context_manager import DEFAULT_CONTEXT_BUDGET, assemble_and_compact_messages
from agent.harness import (
    BUILTIN_RISKS, MAX_CONSECUTIVE_CALLS, ApprovalMode, add_model_usage, call_signature, needs_approval,
    new_telemetry, resolve_approval, tool_policy,
)
from agent.telemetry import current_trace_id, span
from auth.security import current_identity
from config import setting
from config.kb_scope import NO_KB_SCOPE, normalize_kb_scope
from config.prompt import KB_SELECTION_PROMPT
from db_server.knowledge_base_repository import kb_catalog_for_scope

logger = logging.getLogger(__name__)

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
    r"未提及|未涉及|未包含|未出现|未研究|没有提及|没有研究|并未|不包含|并没有|不是|并非|而非|不含|不包括|不涉及"
)

GROUNDING_CORRECTION = (
    "【系统纠偏】你刚才的草稿在未取得有效检索依据前作出了知识库结论，或使用了不存在的 [n] 引用编号。"
    "当前存在可用私有知识库，请立即调用 knowledge_search 检索真实原文"
    "（必要时用 queries 提供多角度检索，或传 kb_name=null 跨库检索）；"
    "若确认无需检索，回答中严禁出现 [n] 引用标号，也不得声称已检索或未检索到知识库内容。"
)


def _current_turn_kb(messages: list) -> tuple[str, list[ToolMessage]]:
    last_human = -1
    for index, message in enumerate(messages):
        if isinstance(message, HumanMessage):
            last_human = index
    if last_human < 0:
        return "", []
    user_text = _text(messages[last_human].content)
    kb_messages = [
        message for message in messages[last_human + 1:]
        if isinstance(message, ToolMessage) and message.name == "knowledge_search"
    ]
    return user_text, kb_messages


def _missing_query_entities(user_text: str, kb_messages: list[ToolMessage]) -> list[str]:
    candidates = []
    seen = set()
    for token in _ASCII_ENTITY.findall(user_text):
        key = token.casefold()
        if key in _STOP_ENTITIES or key in seen:
            continue
        seen.add(key)
        candidates.append(token)
    if not candidates:
        return []
    evidence = "\n".join(
        f"{_text(msg.content)}\n{json.dumps((msg.artifact or {}).get('citations', []), ensure_ascii=False)}"
        for msg in kb_messages if msg.status != "error"
    ).casefold()
    return [token for token in candidates if token.casefold() not in evidence]


def _has_entity_substitution(answer: str, missing: list[str]) -> bool:
    if not answer or not missing:
        return False
    lowered = answer.casefold()
    mentioned = [entity for entity in missing if entity.casefold() in lowered]
    if not mentioned:
        return False
    if any(
        re.search(
            rf"(?:^|[^未不非没]{{0,12}}){re.escape(entity)}.{{0,28}}(?:Ours|proposed(?:\s+method)?|本文(?:所?提)?方法)",
            answer, re.I | re.S,
        )
        for entity in mentioned
    ):
        return True
    return not _NEGATION_CUE.search(answer)


def _strip_invalid_citation_marks(answer: str, valid_indices: set[str]) -> str:
    return re.sub(
        r"\[(\d+)\](?!\()",
        lambda match: match.group(0) if match.group(1).lstrip("0") in valid_indices else "",
        answer,
    )


class AgentState(TypedDict):
    messages: list
    kb_scope: NotRequired[list[str]]
    kb_catalog: NotRequired[list[dict]]
    approval_mode: NotRequired[ApprovalMode]
    context_budget_tokens: NotRequired[int]
    long_term_memories: NotRequired[list[dict]]
    include_workspace_memory: NotRequired[bool]
    telemetry: NotRequired[dict]
    turn: NotRequired[dict]
    steps: NotRequired[list[dict]]
    citations: NotRequired[list[dict]]
    media: NotRequired[list[dict]]
    batch_messages: NotRequired[list[ToolMessage]]
    planned_tools: NotRequired[dict]
    repeat_signature: NotRequired[str]
    repeat_count: NotRequired[int]


def _kb_scope(state: AgentState, config: RunnableConfig) -> list[str]:
    return normalize_kb_scope(config.get("configurable", {}).get("kb_scope", state.get("kb_scope")))


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(
        item if isinstance(item, str) else item.get("text", "")
        for item in content
        if isinstance(item, str) or (isinstance(item, dict) and item.get("type") == "text")
    )


def _repeat_call(call: dict, previous: str | None, count: int) -> tuple[str, int]:
    signature = call_signature(call)
    return signature, count + 1 if signature == previous else 1


def _publish_evidence(messages: list[ToolMessage], start_index: int) -> tuple[list, list]:
    writer = get_stream_writer()
    citations, media = [], []
    for message in messages:
        if not isinstance(message.artifact, dict) or message.status == "error":
            continue
        items = []
        index_map = {}
        for item in message.artifact.get("citations", []):
            index = start_index + len(citations) + len(items) + 1
            index_map[str(item.get("index", len(items) + 1))] = str(index)
            items.append({**item, "index": index})
        if items:
            # Only relabel source headers, while keeping excerpts verbatim.
            message.content = re.sub(
                r"(?m)^\[(\d+)\](?=\s)",
                lambda match: f"[{index_map.get(match[1], match[1])}]",
                _text(message.content),
            )
            message.artifact = {**message.artifact, "citations": items}
            citations.extend(items)
        media.extend(message.artifact.get("media", []))
    if citations:
        writer({"type": "citations", "items": citations})
    if media:
        writer({"type": "media", "items": media})
    return citations, media


def build_agent_graph(
    model=None,
    tool_list: list[BaseTool] | None = None,
    system_prompt: str = "",
    temperature: float = 0.5,
    max_tokens: int = 1024,
    recursion_limit: int = 12,
    checkpointer=None,
    workspace_memory_path=None,
    keep_recent_messages: int = 4,
):
    if model is None:
        from langchain_openai import ChatOpenAI

        from config.setting import DEFAULT_BASE_URL, DEFAULT_CHAT_MODEL, TIME_OUT, get_env

        base_url = get_env("SILICONFLOW_BASE_URL", DEFAULT_BASE_URL) or DEFAULT_BASE_URL
        # Custom OpenAI-compatible gateways may reject the stream_options field.
        stream_usage = urlsplit(base_url).hostname in {
            "api.siliconflow.cn", "api.siliconflow.com", "api.openai.com",
        }
        model = ChatOpenAI(
            model=get_env("CHAT_MODEL", DEFAULT_CHAT_MODEL) or DEFAULT_CHAT_MODEL,
            api_key=get_env("SILICONFLOW_API_KEY"),
            base_url=base_url,
            streaming=True,
            stream_usage=stream_usage,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=TIME_OUT,
        )

    model_name = getattr(model, "model_name", None)
    if not isinstance(model_name, str) or not model_name:
        model_name = type(model).__name__
    if tool_list is None:
        from tools.tools_select import tools

        tool_list = tools

    tools = list(tool_list)
    bound_model = model.bind_tools(tools) if tools else model
    tool_node = ToolNode(tools, handle_tool_errors="工具执行失败。")
    policies = {tool.name: tool_policy(tool) for tool in tools}
    read_only_tools = {
        name for name, policy in policies.items()
        if BUILTIN_RISKS.get(name) == "low" or policy["risk"] == "read"
    }
    general_tools = [tool for tool in tools if tool.name != "knowledge_search"]
    if general_tools == tools:
        general_model, general_tool_node = bound_model, tool_node
    else:
        general_model = model.bind_tools(general_tools) if general_tools else model
        general_tool_node = ToolNode(general_tools, handle_tool_errors="工具执行失败。")

    async def call_model(state: AgentState, config: RunnableConfig):
        instructions = system_prompt
        telemetry = dict(state.get("telemetry") or new_telemetry())
        if trace_id := current_trace_id():
            telemetry["trace_id"] = trace_id
        guarded = telemetry["termination_reason"] == "loop_guard"
        scope = _kb_scope(state, config)
        general_only = NO_KB_SCOPE in scope
        active_model = general_model if general_only else bound_model
        active_tools = general_tools if general_only else tools
        visible = None
        if guarded:
            active_model = model
            instructions += "\n重复工具调用已被阻止。根据已有信息直接回答，必要时说明缺少哪些依据。"
        if general_only:
            instructions += "\n当前会话仅使用通用对话与工具，禁止检索私有知识库。"
        else:
            catalog = config.get("configurable", {}).get("kb_catalog", state.get("kb_catalog"))
            if catalog is None and current_identity() is not None:
                catalog = await asyncio.to_thread(kb_catalog_for_scope, scope)
            visible = [
                {field: kb[field] for field in ("kb_name", "kb_info", "doc_count")}
                for kb in catalog or [] if scope == ["all"] or kb["kb_name"] in scope
            ]
            instructions += "\n" + KB_SELECTION_PROMPT + "\n[当前可用知识库清单]\n"
            instructions += json.dumps(visible, ensure_ascii=False) if visible else "当前没有可用的私有知识库"
        turn_user_text, turn_kb_messages = _current_turn_kb(state["messages"])
        turn_kb_citations = any(
            (msg.artifact or {}).get("citations")
            for msg in turn_kb_messages if msg.status != "error"
        )
        missing_entities = (
            _missing_query_entities(turn_user_text, turn_kb_messages)
            if turn_kb_citations else []
        )
        if missing_entities:
            joined = "、".join(missing_entities)
            instructions += (
                f"\n[系统核验提醒] 用户提问中提到的专有名词「{joined}」在本次检索到的知识库原文中并未出现。"
                f"你必须在回答开头明确说明原文未提及「{joined}」，指出原文实际研究或对比的对象，"
                f"严禁将原文的 Ours、proposed method 或其他模型数据偷换为「{joined}」。"
            )
        writer = get_stream_writer()
        memory_path = workspace_memory_path if workspace_memory_path is not None else setting.WORKSPACE_MEMORY_PATH
        memories = state.get("long_term_memories")
        messages, compaction = assemble_and_compact_messages(
            state["messages"], system_prompt=instructions,
            workspace_memory_path=memory_path if state.get("include_workspace_memory", True) else None,
            long_term_memories=memories,
            context_budget_tokens=state.get("context_budget_tokens", DEFAULT_CONTEXT_BUDGET),
            keep_recent_messages=keep_recent_messages,
        )
        included_ids = set(compaction.pop("included_memory_ids", ()))
        if included_ids and not telemetry["llm_calls"]:
            recalled = [item for item in memories if item.get("id") in included_ids]
            telemetry["memories_recalled"] = recalled
            writer({"type": "memories_recalled", "items": recalled})
        telemetry["llm_calls"] += 1
        telemetry["before_tokens"] = max(telemetry["before_tokens"], compaction["before_tokens"])
        telemetry["after_tokens"] = compaction["after_tokens"]
        if compaction["compacted"]:
            telemetry["context_compacted"] = True
            telemetry["context_compaction"] = compaction
            writer({"type": "context_compacted", **compaction})

        async def run_model(model_messages: list):
            """Invoke the model once, streaming draft tokens as they arrive."""
            reply = None
            saw_tool_calls = emitted_any = False
            if hasattr(active_model, "astream"):
                async for chunk in active_model.astream(model_messages):
                    if not saw_tool_calls and (getattr(chunk, "tool_call_chunks", None) or chunk.tool_calls):
                        saw_tool_calls = True
                        if emitted_any:
                            writer({"type": "token_reset"})
                    if not saw_tool_calls and (delta := _text(chunk.content)):
                        if not emitted_any:
                            writer({"type": "status", "stage": "answering", "message": "正在输出回答"})
                            emitted_any = True
                        writer({"type": "token", "delta": delta, "answer": delta})
                    reply = chunk if reply is None else reply + chunk
            else:
                reply = await active_model.ainvoke(model_messages)
                if not reply.tool_calls and (delta := _text(reply.content)):
                    writer({"type": "status", "stage": "answering", "message": "正在输出回答"})
                    writer({"type": "token", "delta": delta, "answer": delta})
                    emitted_any = True
            return reply, emitted_any

        with span("sterlet.llm", model=model_name) as llm_span:
            # Guardrail A: transparently retry once when the provider returns an
            # empty reply (no text and no tool calls).
            for empty_attempt in range(2):
                reply, emitted_any = await run_model(messages)
                if reply is not None and (_text(reply.content) or reply.tool_calls):
                    break
                logger.warning(
                    "Empty streamed reply (model=%s, llm_calls=%s, attempt=%s)",
                    model_name, telemetry["llm_calls"], empty_attempt + 1,
                )
                if not empty_attempt:
                    if reply is not None:
                        add_model_usage(telemetry, reply, compaction["after_tokens"])
                    telemetry["llm_calls"] += 1
            if reply is None:
                reply = AIMessage(content="")
            usage = add_model_usage(telemetry, reply, compaction["after_tokens"])
            for key, value in usage.items():
                llm_span.set_attribute("usage_source" if key == "source" else key, value)

        async def run_guard_correction(prompt_text: str):
            nonlocal reply, emitted_any, answer_text, cleaned
            if emitted_any:
                writer({"type": "token_reset"})
            telemetry["llm_calls"] += 1
            with span("sterlet.llm", model=model_name) as correction_span:
                reply, emitted_any = await run_model([*messages, HumanMessage(content=prompt_text)])
                if reply is not None:
                    correction_usage = add_model_usage(telemetry, reply, compaction["after_tokens"])
                    for key, value in correction_usage.items():
                        correction_span.set_attribute("usage_source" if key == "source" else key, value)
            if reply is None:
                reply = AIMessage(content="")
            answer_text = _text(reply.content)
            cleaned = _strip_invalid_citation_marks(answer_text, valid_indices)

        # Guardrail B: correct at most once per turn when the model answers with
        # fabricated citation marks or knowledge-base claims without any retrieval.
        valid_indices = {str(c["index"]) for c in state.get("citations", []) if c.get("index") is not None}
        executed_tools = {step["tool"] for step in state.get("steps", [])}
        has_kb_docs = (
            not general_only
            and any(kb.get("doc_count", 0) > 0 for kb in (visible or []))
            and "knowledge_search" in {tool.name for tool in active_tools}
        )
        answer_text = _text(reply.content)
        cleaned = _strip_invalid_citation_marks(answer_text, valid_indices)
        fabricated_marks = cleaned != answer_text
        ungrounded_claim = (
            has_kb_docs
            and "knowledge_search" not in executed_tools
            and bool(KB_CLAIM_PATTERN.search(answer_text))
        )
        if (fabricated_marks or ungrounded_claim) and not reply.tool_calls and not guarded \
                and not telemetry.get("grounding_guard"):
            telemetry["grounding_guard"] = True
            await run_guard_correction(GROUNDING_CORRECTION)
        # Guardrail C: block silent entity substitution when a user-named technical
        # entity is absent from retrieved chunks (e.g. equating Transformer = Ours).
        if (
            missing_entities
            and turn_kb_citations
            and not reply.tool_calls
            and not guarded
            and not telemetry.get("entity_guard")
            and _has_entity_substitution(answer_text, missing_entities)
        ):
            telemetry["entity_guard"] = True
            joined = "、".join(missing_entities)
            await run_guard_correction(
                f"【系统实体核对纠偏】你的草稿出现了检索原文中未包含的「{joined}」，或将其与原文的「Ours / proposed method」混为一谈。"
                f"请立即重写：首句必须明确否定错误前提，指出检索到的原文并未提及「{joined}」并点明原文实际研究或对比的模型/对象名称，"
                f"严禁把 Ours 的指标写成「{joined}」的结果。"
            )
        # A correction may call tools. Its eventual answer still needs filtering.
        if not reply.tool_calls and cleaned != answer_text:
            if emitted_any:
                writer({"type": "token_reset"})
            reply = AIMessage(content=cleaned)
            writer({"type": "status", "stage": "answering", "message": "正在输出回答"})
            writer({"type": "token", "delta": cleaned, "answer": cleaned})
        if guarded and reply.tool_calls:
            answer = "重复工具调用已停止，无法继续核实所需信息。"
            writer({"type": "status", "stage": "answering", "message": "正在输出回答"})
            writer({"type": "token", "delta": answer, "answer": answer})
            reply = AIMessage(content=answer)
        if reply.tool_calls:
            calls = [
                {**call, "id": call.get("id") or f"call-{telemetry['llm_calls']}-{index}"}
                for index, call in enumerate(reply.tool_calls)
            ]
            reply = reply.model_copy(update={"tool_calls": calls})
        return {
            "messages": [*state["messages"], reply], "telemetry": telemetry,
            "planned_tools": {call["name"]: policies.get(call["name"]) for call in reply.tool_calls},
        }

    async def execute_tool(
        state: AgentState, config: RunnableConfig, call: dict, policy: dict | None, error: str = "",
    ) -> tuple[ToolMessage, dict]:
        name = call["name"]
        writer = get_stream_writer()
        writer({"type": "status", "stage": "tool", "message": "正在调用工具"})
        identity = {"call_id": call["id"], "tool": name}
        writer({"type": "tool_start", **identity, "input": call["args"]})
        started = perf_counter()
        trace_tool = name if policy is not None else "unknown"
        risk = policy["risk"] if policy is not None else "unknown"
        with span(f"sterlet.tool.{trace_tool}", tool=trace_tool, risk=risk) as tool_span:
            if error:
                result = ToolMessage(content=error, name=name, tool_call_id=call["id"], status="error")
            else:
                scope = config["configurable"]["kb_scope"]
                active_tool_node = general_tool_node if NO_KB_SCOPE in scope else tool_node
                message = state["messages"][-1]
                single_call = message.model_copy(update={"tool_calls": [call]})
                output = await active_tool_node.ainvoke(
                    {**state, "messages": [*state["messages"][:-1], single_call]}, config=config,
                )
                result = output["messages"][0]
            status = "error" if result.status == "error" else "ok"
            tool_span.set_status(status)
        step = {
            **identity, "input": call["args"],
            "duration_ms": round((perf_counter() - started) * 1000),
            "status": status,
            "preview": _text(result.content)[:400],
        }
        writer({"type": "tool_end", **{key: val for key, val in step.items() if key != "input"}})
        return result, step

    async def call_tools(state: AgentState, config: RunnableConfig):
        scope = _kb_scope(state, config)
        scoped_config = {
            **config,
            "configurable": {**config.get("configurable", {}), "kb_scope": scope},
        }
        batch = state.get("batch_messages", [])
        calls = state["messages"][-1].tool_calls
        planned_tools = state["planned_tools"]
        approval_mode = state.get("approval_mode", "auto")
        telemetry = dict(state["telemetry"])
        if trace_id := current_trace_id():
            telemetry["trace_id"] = trace_id

        signature, repeat_count = state.get("repeat_signature"), state.get("repeat_count", 0)
        parallel = not batch and len(calls) > 1 and telemetry["termination_reason"] != "loop_guard"
        if parallel:
            # Check the whole batch in model order before any tool can start.
            for call in calls:
                name = call["name"]
                policy = planned_tools.get(name)
                signature, repeat_count = _repeat_call(call, signature, repeat_count)
                if (
                    name not in read_only_tools or (name == "knowledge_search" and NO_KB_SCOPE in scope)
                    or policy is None or policies.get(name) != policy or policy["approval_policy"] == "deny"
                    or needs_approval(approval_mode, policy) or repeat_count > MAX_CONSECUTIVE_CALLS
                ):
                    parallel = False
                    break

        if parallel:
            # Each task receives its own context. ToolNode also copies that
            # context when it sends a synchronous tool to the thread pool.
            tasks = [
                asyncio.create_task(execute_tool(state, scoped_config, call, planned_tools[call["name"]]))
                for call in calls
            ]
            try:
                results = await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            batch = [result for result, _ in results]
            steps = [step for _, step in results]
            telemetry["tool_calls"] += len(results)
        else:
            call = calls[len(batch)]
            name = call["name"]
            signature, repeat_count = _repeat_call(call, state.get("repeat_signature"), state.get("repeat_count", 0))
            policy = planned_tools.get(name)
            error = ""
            if repeat_count > MAX_CONSECUTIVE_CALLS or telemetry["termination_reason"] == "loop_guard":
                error = "重复工具调用已拦截。请根据已有结果回答，或说明缺少的依据。"
                telemetry["termination_reason"] = "loop_guard"
            elif name == "knowledge_search" and NO_KB_SCOPE in scope:
                error = "当前会话禁止检索私有知识库。"
            elif policy is None:
                error = "此工具不可用。"
            elif policy["approval_policy"] == "deny":
                error = "工具调用已被审批策略拦截。"
            else:
                # Reenter the checkpointed interrupt before applying changes
                # to the policy that originally created it.
                if needs_approval(approval_mode, policy):
                    decision = resolve_approval(call, policy)
                    telemetry["approvals_requested"] += 1
                    if decision.get("decision") == "edit" and isinstance(decision.get("edited_args"), dict):
                        call = {**call, "args": decision["edited_args"]}
                    elif decision.get("decision") != "approve":
                        reason = str(decision.get("reason") or "用户未批准此工具调用。")
                        error = f"工具调用已被拒绝：{reason}"
                if policies.get(name) != policy:
                    error = error or "工具配置在执行前发生变更，请重新发起请求。"
            result, step = await execute_tool(state, scoped_config, call, policy, error)
            if not error:
                telemetry["tool_calls"] += 1
            batch = [*batch, result]
            steps = [step]

        update = {
            "batch_messages": batch, "steps": [*state.get("steps", []), *steps],
            "repeat_signature": signature, "repeat_count": repeat_count, "telemetry": telemetry,
        }
        if len(batch) == len(calls):
            earlier = state.get("citations", [])
            citations, media = _publish_evidence(batch, len(earlier))
            update.update(
                batch_messages=[], messages=[*state["messages"], *batch],
                citations=[*earlier, *citations], media=[*state.get("media", []), *media],
            )
        return update

    def after_model(state: AgentState):
        return "tools" if state["messages"][-1].tool_calls else END

    def after_tool(state: AgentState):
        return "tools" if state["batch_messages"] else "agent"

    builder = StateGraph(AgentState)
    builder.add_node("agent", call_model)
    builder.add_node("tools", call_tools)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", after_model)
    builder.add_conditional_edges("tools", after_tool)
    return builder.compile(checkpointer=checkpointer).with_config({"recursion_limit": recursion_limit})
