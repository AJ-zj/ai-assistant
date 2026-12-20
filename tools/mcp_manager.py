"""Discover MCP tools and adapt their JSON arguments to LangChain tools."""

import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Iterator
from contextlib import AsyncExitStack, asynccontextmanager
from time import monotonic
from typing import Any

try:
    import httpx2 as mcp_http
except ImportError:  # Earlier MCP SDKs use httpx.
    import httpx as mcp_http

from anyio import fail_after, to_thread
from langchain_core.tools import StructuredTool, ToolException
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, PaginatedRequestParams
from pydantic import ConfigDict, Field, create_model

from auth.security import current_identity
from db_server import mcp_repository
from tools.web_fetch import _parse_url, _resolve_url


MCP_TIMEOUT_SECONDS = 20
MAX_TOOL_NAME_LENGTH = 64
_INVALID_NAME_CHARACTERS = re.compile(r"[^a-zA-Z0-9_-]")


class _PublicMCPTransport(mcp_http.AsyncHTTPTransport):
    """Pin each connection, including SSE callbacks and redirects, to a verified public IP."""

    async def handle_async_request(self, request):
        url = _parse_url(str(request.url))
        addresses = await to_thread.run_sync(_resolve_url, url, monotonic() + MCP_TIMEOUT_SECONDS)
        last_error = None
        for address in addresses:
            pinned = mcp_http.Request(
                request.method, request.url.copy_with(host=address), headers=request.headers,
                stream=request.stream,
                extensions={**request.extensions, "sni_hostname": url.raw_host.decode("ascii")},
            )
            try:
                return await super().handle_async_request(pinned)
            except (mcp_http.ConnectError, mcp_http.ConnectTimeout) as exc:
                last_error = exc
        raise last_error


def _public_client(headers=None, timeout=None, auth=None):
    return mcp_http.AsyncClient(
        headers=headers, timeout=timeout or MCP_TIMEOUT_SECONDS, auth=auth, trust_env=False,
        transport=_PublicMCPTransport(trust_env=False, limits=mcp_http.Limits(max_keepalive_connections=0)),
        follow_redirects=True,
    )


@asynccontextmanager
async def _session(server: dict, timeout: float):
    with fail_after(timeout):
        async with AsyncExitStack() as stack:
            transport = server["transport"]
            actor = current_identity()
            restricted = actor is not None and actor.role != "admin"
            if transport == "stdio":
                if restricted:
                    raise ToolException("仅管理员可以运行本机 MCP 命令")
                params = StdioServerParameters(
                    command=server["command"], args=server.get("args", []), env=server.get("env") or None,
                )
                stderr = stack.enter_context(open(os.devnull, "w", encoding="utf-8"))
                channels = await stack.enter_async_context(stdio_client(params, errlog=stderr))
            elif transport == "streamable_http":
                from mcp.client.streamable_http import streamable_http_client

                options = {}
                if restricted:
                    options["http_client"] = await stack.enter_async_context(_public_client())
                channels = await stack.enter_async_context(streamable_http_client(server["url"], **options))
            elif transport == "sse":
                from mcp.client.sse import sse_client

                options = {"httpx_client_factory": _public_client} if restricted else {}
                channels = await stack.enter_async_context(sse_client(server["url"], timeout=timeout, **options))
            else:
                raise ValueError("不支持的 MCP 传输方式")
            session = await stack.enter_async_context(ClientSession(channels[0], channels[1]))
            await session.initialize()
            yield session


def _failure(exc: Exception) -> str:
    if isinstance(exc, TimeoutError):
        return "MCP 请求超时"
    if isinstance(exc, FileNotFoundError):
        return "找不到 MCP Server 命令"
    if isinstance(exc, ImportError):
        return "本机 MCP SDK 不支持所选传输方式"
    if isinstance(exc, BaseExceptionGroup):
        for child in exc.exceptions:
            if isinstance(child, (TimeoutError, FileNotFoundError, ImportError)):
                return _failure(child)
    return "MCP 连接或协议请求失败"


async def discover_tools(server: dict, *, timeout: float = MCP_TIMEOUT_SECONDS) -> list[dict]:
    result = {}
    observed_cursors = set()
    try:
        async with _session(server, timeout) as session:
            page = await session.list_tools()
            while True:
                for tool in page.tools:
                    if not _valid_argument_schema(tool.input_schema):
                        raise ToolException("MCP Server 返回的工具输入 Schema 无效")
                    result[tool.name] = tool.model_dump(mode="json", by_alias=True, exclude_none=True)
                cursor = page.next_cursor
                if not cursor:
                    return list(result.values())
                if cursor in observed_cursors:
                    raise RuntimeError("MCP Server 重复返回同一分页游标")
                observed_cursors.add(cursor)
                page = await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
    except ToolException:
        raise
    except Exception as exc:
        # SDK exceptions may contain process details, URL credentials or remote error content.
        raise ToolException(_failure(exc)) from None


def _schema_type(schema: dict, depth: int = 0):
    if not isinstance(schema, dict) or depth >= 8:
        return Any
    schema_type = schema.get("type")
    variants = schema.get("anyOf") or schema.get("oneOf")
    if isinstance(schema_type, list):
        variants = [{**schema, "type": name} for name in schema_type]
    if isinstance(variants, list) and variants:
        result = _schema_type(variants[0], depth + 1)
        for variant in variants[1:]:
            result = result | _schema_type(variant, depth + 1)
        return result
    if schema_type == "array":
        return list[_schema_type(schema.get("items", {}), depth + 1)]
    if not isinstance(schema_type, str):
        return Any
    return {"string": str, "integer": int, "number": float, "boolean": bool,
            "object": dict[str, Any], "null": type(None)}.get(schema_type, Any)


def _valid_argument_schema(schema: dict) -> bool:
    required = schema.get("required", [])
    return (
        isinstance(schema.get("properties", {}), dict)
        and isinstance(required, list)
        and all(isinstance(key, str) for key in required)
    )


def _arguments_model(tool_name: str, schema: dict, env: dict[str, str]):
    fields = {}
    required = set(schema.get("required", []))
    properties = schema.get("properties", {})
    for i, key in enumerate(dict.fromkeys([*properties, *sorted(required)])):
        definition = properties.get(key)
        details = definition if isinstance(definition, dict) else {}
        fields[f"value_{i}"] = (
            _schema_type(details),
            Field(default=... if key in required else mcp_repository.redact_secrets(details.get("default"), env),
                  alias=key, description=mcp_repository.redact_secrets(details.get("description"), env)),
        )
    return create_model(
        f"{tool_name}_input",
        __config__=ConfigDict(strict=True, extra="forbid" if schema.get("additionalProperties") is False else "allow"),
        **fields,
    )


class MCPStructuredTool(StructuredTool):
    @property
    def tool_call_schema(self):
        return self.args_schema

    def _to_args_and_kwargs(self, tool_input, tool_call_id):
        # Send arguments as a dict so remote names such as "config" and "callbacks" remain valid.
        validated = self.args_schema.model_validate(tool_input)
        return (validated.model_dump(by_alias=True, exclude_unset=True),), {}


def _tool_identity(server: dict, definition: dict) -> str:
    fields = ("transport", "command", "args", "env", "url", "config_version")
    source = [server["name"], {key: server.get(key) for key in fields}, definition]
    return hashlib.sha256(json.dumps(source, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _base_name(server: dict, definition: dict) -> str:
    return _INVALID_NAME_CHARACTERS.sub("_", f'mcp__{server["name"]}__{definition["name"]}')


def _unique_name(base: str, server: dict, definition: dict, used_names: set[str]) -> str:
    identity = f'{server["name"]}\0{definition["name"]}'
    index = 0
    while True:
        digest = hashlib.sha256(f"{identity}\0{index}".encode()).hexdigest()[:12]
        name = base[: MAX_TOOL_NAME_LENGTH - len(digest) - 1] + "_" + digest
        if name not in used_names:
            used_names.add(name)
            return name
        index += 1


def _result_content(result: CallToolResult, env: dict[str, str]) -> tuple[str, dict]:
    parts = []
    for item in result.content:
        if item.type == "text":
            parts.append(item.text)
        elif item.type == "resource_link":
            parts.append(f"[MCP 资源] {item.uri}")
        elif item.type == "resource":
            parts.append(getattr(item.resource, "text", None) or f"[MCP 资源] {item.resource.uri}")
        else:
            parts.append(f"[MCP {item.type} 内容]")
    structured = mcp_repository.redact_secrets(result.structured_content, env)
    content = mcp_repository.redact_secrets("\n".join(parts), env)
    if not content and structured is not None:
        content = json.dumps(structured, ensure_ascii=False)
    return content, {"mcp_structured_content": structured} if structured is not None else {}


def _build_tool(name: str, server: dict, definition: dict, timeout: float, verify_current: bool) -> StructuredTool:
    env = server.get("env", {})
    policy = server.get("approval_policy", "auto")

    async def execute(arguments: dict):
        if policy == "deny":
            raise ToolException("MCP 工具已被服务器策略禁止")
        if verify_current:
            current = await to_thread.run_sync(mcp_repository.get_server, server["name"])
            if (
                current is None or not current["enabled"] or current["approval_policy"] != policy
                or current["config_version"] != server["config_version"]
                or definition not in current["tools"]
            ):
                raise ToolException("MCP 工具的配置或策略已变更，请重新发起请求")
        try:
            async with _session(server, timeout) as session:
                result = await session.call_tool(definition["name"], arguments=arguments)
        except Exception as exc:
            raise ToolException(_failure(exc)) from None
        if not isinstance(result, CallToolResult):
            raise ToolException("MCP Server 返回了需要额外输入的结果")
        content, artifact = _result_content(result, env)
        if result.is_error:
            raise ToolException(content or "MCP Server 报告工具执行失败")
        return content, artifact

    return MCPStructuredTool.from_function(
        coroutine=execute,
        name=name,
        description=mcp_repository.redact_secrets(
            definition.get("description") or f'MCP 工具 {server["name"]}/{definition["name"]}', env,
        ),
        args_schema=_arguments_model(name, definition["inputSchema"], env),
        metadata={
            "risk": "medium",
            "approval_policy": policy,
            "approval_identity": _tool_identity(server, definition),
        },
        response_format="content_and_artifact",
        handle_tool_error=True,
        handle_validation_error="MCP 工具参数校验失败，请检查字段类型和必填参数",
    )


def named_tool_definitions(servers: list[dict]) -> Iterator[tuple[str, dict, dict]]:
    definitions = [(server, tool) for server in servers if server.get("enabled", True)
                   for tool in server.get("tools", [])]
    names = Counter(_base_name(server, tool) for server, tool in definitions)
    plain_names = {name for name, count in names.items() if count == 1 and len(name) <= MAX_TOOL_NAME_LENGTH}
    used_names = plain_names.copy()
    for server, tool in definitions:
        base = _base_name(server, tool)
        name = base if base in plain_names else _unique_name(base, server, tool, used_names)
        yield name, server, tool


def build_mcp_tools(
    servers: list[dict], *, timeout: float = MCP_TIMEOUT_SECONDS, verify_current: bool = False,
) -> list[StructuredTool]:
    return [
        _build_tool(name, server, tool, timeout, verify_current)
        for name, server, tool in named_tool_definitions(servers)
    ]


async def load_mcp_tools() -> list[StructuredTool]:
    servers = await to_thread.run_sync(lambda: mcp_repository.list_servers(enabled_only=True))
    return build_mcp_tools(servers, verify_current=True)


def get_mcp_status() -> dict:
    servers = mcp_repository.list_servers()
    enabled = [server for server in servers if server["enabled"]]
    return {
        "configured_servers": len(servers),
        "enabled_servers": len(enabled),
        "enabled_tools": sum(len(server["tools"]) for server in enabled),
    }
