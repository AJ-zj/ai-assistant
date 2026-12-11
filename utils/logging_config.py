"""Redact credentials before application and server handlers serialize a log record.

Also owns the whitelisted structured access record: only the fields in
``STRUCTURED_FIELDS`` are ever serialized, and every value still passes through
``SecretMaskingFilter`` before a handler formats it.
"""

import json
import logging
import os
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from secrets import randbits

from dotenv import dotenv_values

from config.setting import ENV_FILE


REDACTED = "[REDACTED]"
ACCESS_LOGGER = "sterlet.access"
STRUCTURED_FIELDS = (
    "timestamp", "level", "trace_id", "user_id", "method", "path", "status", "latency_ms",
)
_SECRET_KEY = (
    r"(?:(?:[a-z0-9]+[-_])*(?:api[-_]?key|authorization|password|passwd|"
    r"secret|token|jwt)|pwd|密码)"
)
_KEY = re.compile(_SECRET_KEY, re.IGNORECASE)
_FIELD = re.compile(
    rf"""(?<![\w-])(["']?{_SECRET_KEY}["']?\s*[:=]\s*)"""
    r"""(?:\[REDACTED\]|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\r\n,;}\]&]+)""",
    re.IGNORECASE,
)
_TOKEN = re.compile(
    r"\bBearer\b(?:[ \t]+[^\s,'\";}\]&]+)?|\bsk-[a-z0-9_.-]+|"
    r"\beyJ[a-z0-9_-]*\.[a-z0-9_-]+\.[a-z0-9_-]*",
    re.IGNORECASE,
)


class SecretMaskingFilter(logging.Filter):
    def __init__(self):
        super().__init__()
        self.refresh_secrets()

    def refresh_secrets(self):
        settings = {**dotenv_values(ENV_FILE), **os.environ}
        self.secrets = sorted({
            value for name, value in settings.items()
            if value and _KEY.fullmatch(name) and name.upper() != "PWD"
        }, key=len, reverse=True)

    def mask_text(self, text):
        for value in self.secrets:
            text = text.replace(value, REDACTED)
        text = _TOKEN.sub(REDACTED, text)
        return _FIELD.sub(lambda match: match[1] + REDACTED, text)

    def mask_value(self, value, depth=0, *, mask_strings=True):
        if depth > 16:
            return REDACTED

        def child(item):
            return self.mask_value(item, depth + 1, mask_strings=mask_strings)

        if isinstance(value, Mapping):
            return {
                child(key): REDACTED if self.secret_key(key) else child(item)
                for key, item in value.items()
            }
        if isinstance(value, (tuple, list)):
            if len(value) == 2 and self.secret_key(value[0]):
                items = (child(value[0]), REDACTED)
            else:
                items = (child(item) for item in value)
            return tuple(items) if isinstance(value, tuple) else list(items)
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if isinstance(value, bytes):
            if not mask_strings:
                return value
            return self.mask_text(value.decode("utf-8", "backslashreplace")).encode()
        return self.mask_text(str(value)) if mask_strings else value

    @staticmethod
    def secret_key(key):
        if isinstance(key, bytes):
            key = key.decode("ascii", "ignore")
        return isinstance(key, str) and bool(_KEY.fullmatch(key))

    def filter(self, record):
        try:
            if record.exc_info:
                record.exc_text = logging.Formatter().formatException(record.exc_info)
                record.exc_info = None
            for key, value in vars(record).items():
                if key not in {"msg", "args"}:
                    vars(record)[key] = REDACTED if self.secret_key(key) else self.mask_value(value)

            if (record.name == "uvicorn.access" and record.msg == '%s - "%s %s HTTP/%s" %d'
                    and isinstance(record.args, tuple) and len(record.args) == 5):
                # Uvicorn formats its request line and status from these five arguments.
                record.args = self.mask_value(record.args)
                return True
            if not isinstance(record.msg, str):
                record.msg = self.mask_value(record.msg)
                if not record.args:
                    return True
            record.args = self.mask_value(record.args, mask_strings=False)
            record.msg = self.mask_text(record.getMessage())
            record.args = ()
            return True
        except Exception:
            # A malformed/custom log object must not bypass masking via logging.handleError.
            return False


class _MaskingRecordFactory:
    def __init__(self, previous_factory):
        self.previous_factory = previous_factory
        self.masking_filter = SecretMaskingFilter()

    def __call__(self, *args, **kwargs):
        record = self.previous_factory(*args, **kwargs)
        # 'extra' is attached after this factory returns. The originating logger
        # then runs its filters before dispatching to any current or future handler.
        logging.getLogger(record.name).addFilter(self.masking_filter)
        return record


def configure_log_masking():
    factory = logging.getLogRecordFactory()
    if isinstance(factory, _MaskingRecordFactory):
        factory.masking_filter.refresh_secrets()
    else:
        logging.setLogRecordFactory(_MaskingRecordFactory(factory))


class StructuredJsonFormatter(logging.Formatter):
    """Emit one JSON object containing only the approved request fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload = getattr(record, "structured", None)
        if not isinstance(payload, Mapping):
            return super().format(record)
        fields = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
        }
        fields.update({name: payload.get(name) for name in STRUCTURED_FIELDS if name not in fields})
        return json.dumps(fields, ensure_ascii=False, separators=(",", ":"))


def configure_structured_logging() -> logging.Logger:
    """Attach a single JSON handler to the dedicated access logger.

    ``propagate = False`` keeps these one-line records out of uvicorn's human
    readable access log; the masking filter is installed globally by
    :func:`configure_log_masking` and runs on the originating logger.
    """
    logger = logging.getLogger(ACCESS_LOGGER)
    logger.propagate = False
    logger.setLevel(logging.INFO)
    if not any(getattr(handler, "_sterlet_structured", False) for handler in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(StructuredJsonFormatter())
        handler._sterlet_structured = True
        logger.addHandler(handler)
    return logger


class RequestLoggingMiddleware:
    """Bind a request trace id and emit one whitelisted JSON record per call.

    It runs inside ``IdentityMiddleware`` so ``user_id`` is already resolved,
    and outside the limiter so throttled (429) requests are logged as well.
    """

    def __init__(self, app):
        self.app = app
        self.logger = configure_structured_logging()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        from time import perf_counter

        from opentelemetry import trace
        from opentelemetry.trace import NonRecordingSpan, SpanContext
        from starlette._utils import get_route_path
        from starlette.datastructures import MutableHeaders
        from starlette.requests import Request

        from auth.security import current_identity

        trace_id = randbits(128) or 1
        context = SpanContext(trace_id=trace_id, span_id=randbits(64) or 1, is_remote=False)
        public_trace_id = trace.format_trace_id(trace_id)
        request = Request(scope)
        started = perf_counter()
        status = 500

        async def send_with_trace(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["X-Trace-Id"] = public_trace_id
            await send(message)

        with trace.use_span(NonRecordingSpan(context), end_on_exit=False):
            try:
                await self.app(scope, receive, send_with_trace)
            finally:
                identity = current_identity()
                self.logger.info("request", extra={"structured": {
                    "trace_id": public_trace_id,
                    "user_id": identity.user_id if identity else None,
                    "method": request.method,
                    "path": get_route_path(scope),
                    "status": status,
                    "latency_ms": round((perf_counter() - started) * 1000, 3),
                }})
