"""Structured tools exposed to the Agent."""

from typing import Annotated

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool, ToolException
from pydantic import BaseModel, Field

from tools.code_interpreter import code_interpreter
from tools.get_time import get_time
from tools.knowledge_search import knowledge_search
from tools.weather_check import weather_check
from tools.web_fetch import web_fetch_tool
from tools.web_search import web_search


class WeatherInput(BaseModel):
    city: str = Field(min_length=1, max_length=100, description="城市名")


class WebSearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=2000, description="搜索关键词")


class CodeInterpreterInput(BaseModel):
    code: str = Field(
        min_length=1, max_length=16000,
        description="用于计算或保存图表的 Python 代码，图表文件名不得包含目录",
    )


class KnowledgeSearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=2000, description="查询内容")
    kb_name: str | None = Field(default=None, max_length=200, description="知识库名，可省略")
    queries: list[Annotated[str, Field(min_length=1, max_length=2000)]] | None = Field(
        default=None, max_length=8, description="可选的多角度子查询，检索后统一去重和精排",
    )


class GetTimeInput(BaseModel):
    pass


def weather_func(city: str):
    try:
        return weather_check.lookup(city)
    except ValueError as exc:
        raise ToolException(str(exc)) from None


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


weather_tool = StructuredTool.from_function(
    func=weather_func, name="weather_check", description="查询指定城市的实时天气",
    args_schema=WeatherInput, handle_tool_error=True, handle_validation_error=True,
)
web_search_tool = StructuredTool.from_function(
    func=web_search_func, name="web_search", description="联网搜索实时信息和可引用的网页证据",
    args_schema=WebSearchInput, response_format="content_and_artifact",
    handle_tool_error=True, handle_validation_error=True,
)
code_interpreter_tool = StructuredTool.from_function(
    func=code_func, name="code_interpreter",
    description="用 Python 做内存数据分析或生成图表。可用 math、statistics、NumPy、Pandas、Matplotlib 和 PIL",
    args_schema=CodeInterpreterInput, response_format="content_and_artifact",
    handle_tool_error=True, handle_validation_error=True,
)
knowledge_search_tool = StructuredTool.from_function(
    func=knowledge_func, name="knowledge_search", description="检索会话范围内的私有知识库证据",
    args_schema=KnowledgeSearchInput, response_format="content_and_artifact",
    handle_tool_error=True, handle_validation_error=True,
)
get_time_tool = StructuredTool.from_function(
    func=get_time.run, name="get_time", description="获取服务器当地时间、星期和时区",
    args_schema=GetTimeInput,
)

tools = [weather_tool, web_search_tool, web_fetch_tool, code_interpreter_tool, knowledge_search_tool, get_time_tool]
