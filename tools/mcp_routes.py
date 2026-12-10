"""REST endpoints for configuring and synchronizing MCP servers."""

from time import perf_counter
from typing import Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from langchain_core.tools import ToolException
from pydantic import BaseModel, Field, model_validator

from auth.security import current_identity
from db_server import mcp_repository as repository
from tools.mcp_manager import discover_tools, named_tool_definitions
from utils.http_origin import require_same_origin


Transport = Literal["stdio", "streamable_http", "sse"]
ApprovalPolicy = Literal["auto", "ask", "deny"]
mcp_router = APIRouter(prefix="/api/mcp", tags=["MCP"], dependencies=[Depends(require_same_origin)])


class MCPServerInput(BaseModel):
    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    transport: Transport
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    enabled: bool = True
    approval_policy: ApprovalPolicy = "auto"

    @model_validator(mode="after")
    def validate_transport_config(self):
        if self.transport == "stdio":
            if not self.command or not self.command.strip() or "\0" in self.command:
                raise ValueError("stdio 需要有效的 command")
            if self.url is not None:
                raise ValueError("stdio 不使用 url")
            if any("\0" in arg for arg in self.args):
                raise ValueError("args 不可包含空字符")
            if any(not key or "=" in key or "\0" in key or "\0" in value for key, value in self.env.items()):
                raise ValueError("env 包含无效的环境变量")
        else:
            try:
                url = urlsplit(self.url or "")
                if url.scheme not in {"http", "https"} or not url.hostname or url.fragment:
                    raise ValueError
                _ = url.port  # Validate a supplied port before attempting the connection.
            except ValueError:
                raise ValueError("HTTP 或 SSE 传输需要有效的 http(s) URL") from None
            if self.command is not None or self.args or self.env:
                raise ValueError("HTTP 或 SSE 传输不使用 command、args 或 env")
        return self


class MCPServerPatch(BaseModel):
    enabled: bool | None = None
    approval_policy: ApprovalPolicy | None = None


@mcp_router.get("/servers")
def list_servers():
    servers = repository.list_servers()
    names = {
        (server["name"], tool["name"]): name
        for name, server, tool in named_tool_definitions(servers)
    }
    results = []
    for server in servers:
        tools = [
            {**tool, "qualified_name": names.get((server["name"], tool["name"]))}
            for tool in server["tools"]
        ]
        results.append(repository.public_server({**server, "tools": tools}))
    return {"servers": results}


@mcp_router.post("/servers")
def save_server(payload: MCPServerInput):
    actor = current_identity()
    if payload.transport == "stdio" and (actor is None or actor.role != "admin"):
        raise HTTPException(403, "仅管理员可以配置本机 MCP 命令")
    return repository.public_server(repository.save_server(payload.model_dump()))


@mcp_router.get("/servers/{name}")
def get_server(name: str):
    server = repository.get_server(name)
    if server is None:
        raise HTTPException(404, "MCP Server 不存在")
    return repository.public_server(server)


@mcp_router.post("/servers/{name}/sync")
async def sync_server(name: str):
    server = await run_in_threadpool(repository.get_server, name)
    if server is None:
        raise HTTPException(404, "MCP Server 不存在")
    started = perf_counter()
    try:
        tools = await discover_tools(server)
    except ToolException as exc:
        error = str(exc)
        updated = await run_in_threadpool(repository.save_sync_result, server, error=error)
        if updated is None:
            raise HTTPException(409, "MCP Server 配置在同步期间已变更") from None
        raise HTTPException(502, error) from None
    updated = await run_in_threadpool(repository.save_sync_result, server, tools=tools)
    if updated is None:
        raise HTTPException(409, "MCP Server 配置在同步期间已变更")
    return {
        **repository.public_server(updated),
        "tool_count": len(tools),
        "duration_ms": round((perf_counter() - started) * 1000),
    }


@mcp_router.patch("/servers/{name}")
def update_server(name: str, payload: MCPServerPatch):
    updated = repository.set_policy(name, payload.enabled, payload.approval_policy)
    if updated is None:
        raise HTTPException(404, "MCP Server 不存在")
    return repository.public_server(updated)


@mcp_router.delete("/servers/{name}")
def remove_server(name: str):
    if not repository.delete_server(name):
        raise HTTPException(404, "MCP Server 不存在")
    return {"name": name, "deleted": True}
