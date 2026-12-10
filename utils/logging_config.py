"""Redact credentials before application and server handlers serialize a log record."""

import logging
import os
import re
from collections.abc import Mapping

from dotenv import dotenv_values

from config.setting import ENV_FILE


REDACTED = "[REDACTED]"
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
