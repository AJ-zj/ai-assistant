"""Structured tools exposed to the Agent."""

import json
from typing import Annotated

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool, ToolException
from pydantic import BaseModel, Field, field_validator, model_validator

from tools.code_interpreter import code_interpreter
from tools.get_time import get_time
from tools.knowledge_search import knowledge_search, normalize_search_queries
from tools.web_fetch import web_fetch_tool
from tools.web_search import web_search


class WebSearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=2000, description="搜索关键词")


class CodeInterpreterInput(BaseModel):
    code: str = Field(
        min_length=1, max_length=16000,
        description="用于计算或保存图表的 Python 代码，图表文件名不得包含目录",
    )


class KnowledgeSearchInput(BaseModel):
    query: str | None = Field(default=None, max_length=2000, description="主查询词；若仅传 queries 时可省略")
    kb_name: str | None = Field(default=None, max_length=200, description="知识库名，可省略")
    queries: list[Annotated[str, Field(max_length=2000)]] | None = Field(
        default=None, max_length=8, description="可选的多角度子查询字符串数组，检索后统一去重和精排",
    )

    @field_validator("queries", mode="before")
    @classmethod
    def coerce_string_queries(cls, value):
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                try:
                    parsed = json.loads(stripped)
                except ValueError:
                    return [value]
                if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
                    return parsed
            return [value]
        return value

    @model_validator(mode="after")
    def normalize_queries(self):
        self.query, self.queries = normalize_search_queries(self.query, self.queries)
        if not self.query and not self.queries:
            raise ValueError("query 和 queries 不能同时为空")
        return self


class GetTimeInput(BaseModel):
    pass


def web_search_func(query: str):
    try:
        content, citations = web_search.search(query)
    except ValueError as exc:
        raise ToolException(str(exc)) from None
    return content, {"citations": citations}


def code_func(code: str):
    content, media, ok = code_interpreter.execute(code)
    if not ok:
        raise ToolException(content)
    return content, {"media": media}


def knowledge_func(
    query: str, config: RunnableConfig, kb_name: str | None = None, queries: list[str] | None = None,
):
    scope = config.get("configurable", {}).get("kb_scope")
    try:
        content, citations = knowledge_search.search(query, kb_name, scope, queries)
    except ValueError as exc:
        raise ToolException(str(exc)) from None
    except Exception:
        raise ToolException("知识库检索失败，请确认知识库可用后重试") from None
    return content, {"citations": citations}


web_search_tool = StructuredTool.from_function(
    func=web_search_func, name="web_search", description="联网搜索实时信息和可引用的网页证据",
    args_schema=WebSearchInput, response_format="content_and_artifact",
    metadata={"risk": "low", "read_only": True, "approval_policy": "auto"},
    handle_tool_error=True, handle_validation_error=True,
)
code_interpreter_tool = StructuredTool.from_function(
    func=code_func, name="code_interpreter",
    description="用 Python 做内存数据分析或生成图表。可用 math、statistics、NumPy、Pandas、Matplotlib 和 PIL",
    args_schema=CodeInterpreterInput, response_format="content_and_artifact",
    metadata={"risk": "high", "read_only": False, "approval_policy": "auto"},
    handle_tool_error=True, handle_validation_error=True,
)
knowledge_search_tool = StructuredTool.from_function(
    func=knowledge_func, name="knowledge_search",
    description=(
        "检索会话范围内私有知识库的原文证据。凡涉及制度、流程、手册、值班、排班、账号、报销、假期、"
        "故障、告警、维护日或任何不确定的企业内部事实时，必须先调用本工具取得真实依据，"
        "禁止凭知识库目录简介直接回答或编造引用编号。多主题问题或检索外文/学术资料时，用 queries 传入中文原问及"
        "忠实翻译的英文关键词（禁止补全原问未提及的术语）；跨库或不确定具体库时传 kb_name=null"
    ),
    args_schema=KnowledgeSearchInput, response_format="content_and_artifact",
    metadata={"risk": "low", "read_only": True, "approval_policy": "auto"},
    handle_tool_error=True, handle_validation_error=True,
)
get_time_tool = StructuredTool.from_function(
    func=get_time.run, name="get_time",
    description=(
        "仅用于获取当前系统实时日期、时间、星期和时区。不能用于值班排班、假期日历、发布窗口等"
        "企业内部制度问题（此类问题必须先调用 knowledge_search 检索）"
    ),
    args_schema=GetTimeInput,
    metadata={"risk": "low", "read_only": True, "approval_policy": "auto"},
)

tools = [web_search_tool, web_fetch_tool, code_interpreter_tool, knowledge_search_tool, get_time_tool]
