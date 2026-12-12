import os
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from dotenv import dotenv_values


ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
DEFAULT_CHAT_MODEL = "deepseek-ai/DeepSeek-V3"
RECOMMENDED_TOOL_CALLING_MODELS = frozenset({DEFAULT_CHAT_MODEL, "deepseek-chat"})
DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"
DEFAULT_VISION_MODEL = "qwen-vl-max"


def get_env(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value is None:
        value = dotenv_values(ENV_FILE).get(name)
    return value.strip() if value is not None else default


chat_model_name = get_env("CHAT_MODEL", DEFAULT_CHAT_MODEL) or DEFAULT_CHAT_MODEL
api_key = get_env("SILICONFLOW_API_KEY")
base_url = get_env("SILICONFLOW_BASE_URL", DEFAULT_BASE_URL) or DEFAULT_BASE_URL

KB_DIR = "./knowledgebases"
FILE_STORAGE_DIR = "./data"
TEMP_KB_DIR = "./temp/knowledgebases"
TEMP_FILE_STORAGE_DIR = "./temp/data"
DB_PATH = "./db_server/data/info.db"
DEFAULT_CHECKPOINT_DB_PATH = "./db_server/data/checkpoints.sqlite"
CHECKPOINT_DB_PATH = get_env("CHECKPOINT_DB_PATH") or DEFAULT_CHECKPOINT_DB_PATH
DEFAULT_WORKSPACE_MEMORY_PATH = "./db_server/data/STERLET.md"
WORKSPACE_MEMORY_PATH = get_env("WORKSPACE_MEMORY_PATH") or DEFAULT_WORKSPACE_MEMORY_PATH
MEDIA_DIR = "./temp/medias"
TIME_OUT = 60
MAX_UPLOAD_FILE_BYTES = 50 * 1024 * 1024
MIN_RELEVANCE_SCORE = 0.10


def relevance_threshold(override: float | None = None) -> float:
    threshold = float(get_env("MIN_RELEVANCE_SCORE") or MIN_RELEVANCE_SCORE) if override is None else override
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("min_relevance 必须在 0 到 1 之间")
    return threshold


def mcp_enabled() -> bool:
    return get_env("MCP_ENABLED", "true").lower() not in {"0", "false", "no", "off"}


def cors_allow_origins() -> list[str]:
    defaults = "http://127.0.0.1:6605,http://localhost:6605"
    origins = (part.strip() for part in get_env("CORS_ALLOW_ORIGINS", defaults).split(","))
    return list(dict.fromkeys(origin for origin in origins if origin and "*" not in origin))


def auth_required() -> bool:
    return get_env("AUTH_REQUIRED", "true").lower() not in {"false", "0", "no", "off"}


def allow_registration() -> bool:
    return get_env("ALLOW_REGISTRATION", "false").lower() in {"true", "1", "yes", "on"}


def jwt_secret() -> str:
    secret = get_env("JWT_SECRET")
    if len(secret) < 32:
        raise RuntimeError("JWT_SECRET 必须配置为至少 32 个字符的随机密钥")
    return secret


def code_sandbox_mode() -> str:
    return get_env("CODE_SANDBOX_MODE", "disabled").lower() or "disabled"


def e2b_api_key() -> str:
    return get_env("E2B_API_KEY")


def langsmith_configured() -> bool:
    return get_env("LANGSMITH_TRACING").lower() in {"1", "true", "yes", "on"} and bool(
        get_env("LANGSMITH_API_KEY")
    )


def configure_network() -> None:
    """Expose only network settings to HTTP clients that read the process environment."""
    values = dotenv_values(ENV_FILE)
    if not values:
        return

    for upper in ("NO_PROXY", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        lower = upper.lower()
        # Clients differ on casing. An explicit caller setting takes priority
        # over either spelling in the file, including an intentional opt-out.
        if upper not in os.environ and lower not in os.environ:
            for name in (upper, lower):
                if value := (values.get(name) or "").strip():
                    os.environ.setdefault(name, value)
        for source, target in ((upper, lower), (lower, upper)):
            if value := os.environ.get(source):
                os.environ.setdefault(target, value)

    for name in ("SSL_CERT_FILE", "SSL_CERT_DIR"):
        if value := (values.get(name) or "").strip():
            os.environ.setdefault(name, value)


def configure_langsmith() -> None:
    for name in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT"):
        if value := get_env(name):
            os.environ.setdefault(name, value)
    if langsmith_configured():
        # Keep LangChain's automatic tracing private outside the chat graph too.
        for name in ("LANGSMITH_HIDE_INPUTS", "LANGSMITH_HIDE_OUTPUTS", "LANGSMITH_HIDE_METADATA"):
            os.environ[name] = "true"


def _public_base_url(value: str) -> str:
    try:
        url = urlsplit(value)
    except ValueError:
        return ""
    if url.scheme not in {"http", "https"} or not url.hostname:
        return ""
    return urlunsplit((url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", ""))


def tool_calling_warning(model: str | None = None) -> str | None:
    model = model or get_env("CHAT_MODEL") or DEFAULT_CHAT_MODEL
    if model in RECOMMENDED_TOOL_CALLING_MODELS:
        return None
    return (f"CHAT_MODEL={model} 未列入本项目推荐的工具调用模型。该服务可能无法返回 "
            f"tool_calls，使用 Agent 工具时建议配置 {DEFAULT_CHAT_MODEL}。")


def get_runtime_status() -> dict:
    from tools.tools_select import tools

    model = get_env("CHAT_MODEL", DEFAULT_CHAT_MODEL) or DEFAULT_CHAT_MODEL
    url = get_env("SILICONFLOW_BASE_URL", DEFAULT_BASE_URL) or DEFAULT_BASE_URL
    return {
        "model": model,
        "tool_calling_warning": tool_calling_warning(model),
        "base_url": _public_base_url(url),
        "api_key_configured": bool(get_env("SILICONFLOW_API_KEY")),
        "search": {
            "bocha": {"configured": bool(get_env("BOCHA_API_KEY"))},
            "serpapi": {"configured": bool(get_env("SERPAPI_API_KEY"))},
            "bing": {"configured": True, "requires_api_key": False},
        },
        "tools": [tool.name for tool in tools],
    }
