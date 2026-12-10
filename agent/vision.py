"""Image validation and configured providers for attachments and PDF OCR."""

import logging
from base64 import b64encode
from http import HTTPStatus
from importlib.util import find_spec
from pathlib import Path

import httpx

from config import setting

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
MAX_IMAGE_BYTES = setting.MAX_UPLOAD_FILE_BYTES
DEFAULT_IMAGE_PROMPT = "请描述图片中的主要内容，提取可见的文字、表格和关键数字。"
_NOTICE_PREFIX = "[图片附件 "


def validate_image(content: bytes, filename: str) -> str:
    """Check the byte limit and ensure the file signature matches its suffix."""
    if len(content) > MAX_IMAGE_BYTES:
        raise ValueError("单张图片不得超过 50 MiB")
    suffix = Path(filename).suffix.lower()
    if suffix == ".png" and content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if suffix in {".jpg", ".jpeg"} and content.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if suffix == ".webp" and content.startswith(b"RIFF") and content[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("图片内容与文件格式不符")


def _configured_provider() -> tuple[str | None, str, str, bool]:
    dashscope_key = setting.get_env("DASHSCOPE_API_KEY")
    configured_model = setting.get_env("VISION_MODEL")
    model = configured_model or setting.DEFAULT_VISION_MODEL
    if (
        dashscope_key
        and setting.get_env("VISION_PROVIDER", "auto").lower() != "siliconflow"
        and find_spec("dashscope") is not None
    ):
        return "dashscope", model, dashscope_key, True
    siliconflow_key = setting.get_env("SILICONFLOW_API_KEY") if configured_model else ""
    if siliconflow_key:
        return "siliconflow", model, siliconflow_key, bool(dashscope_key)
    return None, model, "", bool(dashscope_key)


def vision_available() -> bool:
    return _configured_provider()[0] is not None


def vision_status() -> dict:
    provider, model, _, dashscope_configured = _configured_provider()
    return {
        "dashscope_configured": dashscope_configured,
        "vision_model": model,
        "available": provider is not None,
    }


def _content_text(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    return "\n".join(
        part["text"] for part in content
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    ).strip()


def _describe_dashscope(model: str, key: str, image_url: str, prompt: str) -> str:
    from dashscope import MultiModalConversation

    response = MultiModalConversation.call(
        model=model,
        api_key=key,
        messages=[{"role": "user", "content": [{"image": image_url}, {"text": prompt}]}],
        request_timeout=setting.TIME_OUT,
    )
    if response["status_code"] != HTTPStatus.OK:
        raise RuntimeError("视觉模型请求失败")
    return _content_text(response["output"]["choices"][0]["message"]["content"])


def _describe_siliconflow(model: str, key: str, image_url: str, prompt: str) -> str:
    base_url = setting.get_env("SILICONFLOW_BASE_URL", setting.DEFAULT_BASE_URL) or setting.DEFAULT_BASE_URL
    response = httpx.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": prompt},
            ]}],
        },
        timeout=setting.TIME_OUT,
    )
    response.raise_for_status()
    return _content_text(response.json()["choices"][0]["message"]["content"])


def is_vision_notice(text: str) -> bool:
    """Identify a fallback message so it never becomes indexed OCR text."""
    return text.startswith(_NOTICE_PREFIX)


def describe_image_bytes(content: bytes, filename: str, prompt: str = DEFAULT_IMAGE_PROMPT) -> str:
    mime = validate_image(content, filename)
    provider, model, key, _ = _configured_provider()
    if provider is None:
        return f"{_NOTICE_PREFIX}{filename}：当前未配置可用的视觉模型，暂无法解析图像像素内容]"

    image_url = f"data:{mime};base64,{b64encode(content).decode('ascii')}"
    describe = _describe_dashscope if provider == "dashscope" else _describe_siliconflow
    try:
        result = describe(model, key, image_url, prompt)
        if result:
            return result
    except Exception as exc:
        logger.warning("视觉模型请求失败 (%s, %s)", provider, type(exc).__name__)
    return f"{_NOTICE_PREFIX}{filename}：视觉模型暂未返回可用内容]"
