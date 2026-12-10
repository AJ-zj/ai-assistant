"""Same-origin APIs for long-term memories and the workspace Markdown file."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from agent.context_manager import (
    WORKSPACE_MEMORY_LIMIT, read_workspace_memory, workspace_memory_file, write_workspace_memory,
)
from agent.memory_manager import MAX_MEMORY_CONTENT_LENGTH, MemoryManager
from config import setting
from utils.http_origin import require_same_origin


MemoryCategory = Literal["preference", "fact", "project", "constraint", "episodic"]
MemoryAction = Literal["reinforce", "archive", "restore"]
MemoryContent = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_MEMORY_CONTENT_LENGTH)]
Importance = Annotated[float, Field(ge=0.1, le=1.0)]
HalfLife = Annotated[float, Field(gt=0, le=180.0)]
memory_router = APIRouter(prefix="/api/memory", tags=["记忆"], dependencies=[Depends(require_same_origin)])


class MemoryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: MemoryContent
    category: MemoryCategory
    importance: Importance = 0.6
    half_life_days: HalfLife | None = None
    pinned: bool = False


class MemoryPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: MemoryContent | None = None
    category: MemoryCategory | None = None
    importance: Importance | None = None
    half_life_days: HalfLife | None = None
    pinned: bool | None = None
    action: MemoryAction | None = None

    @model_validator(mode="after")
    def validate_patch(self):
        changes = self.model_dump(exclude_unset=True)
        if not changes or any(value is None for value in changes.values()):
            raise ValueError("请指定要修改的字段或记忆操作")
        return self


class WorkspaceInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(max_length=WORKSPACE_MEMORY_LIMIT)

    @field_validator("content")
    @classmethod
    def validate_utf8(cls, value: str) -> str:
        try:
            value.encode("utf-8")
        except UnicodeError as exc:
            raise ValueError("工作区记忆需使用 UTF-8 编码") from exc
        return value


def workspace_memory_configured() -> bool:
    return bool(setting.WORKSPACE_MEMORY_PATH and workspace_memory_file(setting.WORKSPACE_MEMORY_PATH).is_file())


@memory_router.get("/items")
def list_memories(
    status: Literal["active", "archived", "all"] = "active",
    category: MemoryCategory | None = None,
    q: str | None = Query(None, max_length=MAX_MEMORY_CONTENT_LENGTH),
):
    return MemoryManager().list_memories(status=status, category=category, q=q)


@memory_router.post("/items", status_code=201)
def create_memory(body: MemoryInput):
    return MemoryManager().create_memory(**body.model_dump())


@memory_router.get("/items/{memory_id}")
def get_memory(memory_id: str):
    item = MemoryManager().get_memory(memory_id)
    if item is None:
        raise HTTPException(status_code=404, detail="记忆不存在")
    return item


@memory_router.patch("/items/{memory_id}")
def patch_memory(memory_id: str, body: MemoryPatch):
    item = MemoryManager().update_memory(memory_id, **body.model_dump(exclude_unset=True))
    if item is None:
        raise HTTPException(status_code=404, detail="记忆不存在")
    return item


@memory_router.delete("/items/{memory_id}")
def delete_memory(memory_id: str):
    if not MemoryManager().delete_memory(memory_id):
        raise HTTPException(status_code=404, detail="记忆不存在")
    return {"id": memory_id}


@memory_router.post("/decay")
def decay_memories():
    return MemoryManager().apply_decay_sweep()


@memory_router.get("/workspace")
def get_workspace_memory():
    try:
        content = read_workspace_memory(
            workspace_memory_file(setting.WORKSPACE_MEMORY_PATH), limit=WORKSPACE_MEMORY_LIMIT + 1,
        )
    except FileNotFoundError:
        return {"content": "", "configured": False}
    except UnicodeError as exc:
        raise HTTPException(status_code=422, detail="工作区记忆需使用 UTF-8 编码") from exc
    if len(content) > WORKSPACE_MEMORY_LIMIT:
        raise HTTPException(status_code=422, detail="工作区记忆超过 16,000 字符")
    return {"content": content, "configured": True}


@memory_router.put("/workspace")
def put_workspace_memory(body: WorkspaceInput):
    write_workspace_memory(workspace_memory_file(setting.WORKSPACE_MEMORY_PATH), body.content)
    return {"content": body.content, "configured": True}
