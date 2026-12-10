import io
import logging
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from uvicorn.logging import AccessFormatter

from app_server import app
from config.setting import cors_allow_origins
from utils.logging_config import configure_log_masking


class LogMaskingTest(unittest.TestCase):
    def setUp(self):
        self.output = io.StringIO()
        self.handler = logging.StreamHandler(self.output)
        self.logger = logging.getLogger("sterlet.tests.log_masking")
        self.logger.addHandler(self.handler)
        self.addCleanup(self.logger.removeHandler, self.handler)
        self.enterContext(patch.object(self.logger, "propagate", False))
        with patch.dict(os.environ, {"BOCHA_API_KEY": "configured-local-fixture"}):
            configure_log_masking()
        self.addCleanup(configure_log_masking)

    def test_message_interpolation_structured_fields_and_traceback(self):
        self.handler.setFormatter(logging.Formatter("%(message)s %(request)s %(password)s"))
        fields = {
            "request": {"headers": [(b"x-api-key", b"header-fixture")], "safe": "visible"},
            "password": "extra-field-fixture",
        }
        try:
            raise RuntimeError('password="multi word fixture"')
        except RuntimeError:
            self.logger.exception(
                "%s %s session=%s data=%r",
                "Bearer", "opaque-fixture", "eyJhbGciOiJIUzI1NiJ9.e30.signature",
                {"DASHSCOPE_API_KEY": "dash-fixture", "detail": "sk-prefix-fixture"},
                extra=fields,
            )
        self.logger.warning(
            "configured-local-fixture SILICONFLOW_API_KEY=provider-fixture", extra=fields,
        )
        output = self.output.getvalue()
        for private in (
            "Bearer", "opaque-fixture", "eyJ", "signature", "multi word fixture",
            "header-fixture", "extra-field-fixture", "dash-fixture", "sk-",
            "configured-local-fixture", "provider-fixture",
        ):
            self.assertNotIn(private, output)
        self.assertIn("visible", output)
        self.assertIn("RuntimeError", output)
        self.assertIn("[REDACTED]", output)

    def test_structured_message_and_access_log_arguments(self):
        self.logger.warning({"event": "connect", "headers": {"Authorization": "header-secret"}})
        self.handler.setFormatter(AccessFormatter(fmt="%(request_line)s %(status_code)s", use_colors=False))
        access = logging.getLogger("uvicorn.access")
        with patch.object(access, "handlers", [self.handler]), patch.object(access, "propagate", False):
            access.warning('%s - "%s %s HTTP/%s" %d', "127.0.0.1", "GET",
                           "/test?password=query-fixture&page=1", "1.1", 200)
        output = self.output.getvalue()
        self.assertIn("connect", output)
        self.assertIn("GET /test?", output)
        self.assertIn("200 OK", output)
        self.assertNotIn("header-secret", output)
        self.assertNotIn("query-fixture", output)

    def test_new_non_propagating_logger_and_replacement_handler(self):
        logger = logging.getLogger("sterlet.late_logger")
        with patch.object(logger, "handlers", []), patch.object(logger, "propagate", False):
            first, second = io.StringIO(), io.StringIO()
            for stream in (first, second):
                logger.handlers.clear()
                handler = logging.StreamHandler(stream)
                handler.setFormatter(logging.Formatter("%(message)s %(headers)s"))
                logger.addHandler(handler)
                logger.warning("user=%(user)s credential=%(password)s", {
                    "user": "tester", "password": "mapped-fixture",
                }, extra={"headers": {"X-API-Key": "late-header-fixture"}})
                self.assertIn("user=tester", stream.getvalue())
                self.assertNotIn("mapped-fixture", stream.getvalue())
                self.assertNotIn("late-header-fixture", stream.getvalue())

    def test_app_import_enables_masking_before_lifespan(self):
        root = str(Path(__file__).resolve().parents[1])
        with tempfile.TemporaryDirectory() as directory:
            run = subprocess.run(
                [sys.executable, "-c", "import logging, app_server; "
                 "logging.warning('before lifespan: Bearer startup-fixture')"],
                cwd=directory, env={**os.environ, "PYTHONPATH": root},
                capture_output=True, text=True, check=True, timeout=60,
            )
        self.assertIn("before lifespan: [REDACTED]", run.stderr)
        self.assertNotIn("startup-fixture", run.stderr)


class CORSTest(unittest.TestCase):
    def test_defaults_and_explicit_whitelist(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch("config.setting.ENV_FILE", Path(root) / "absent"),
            patch.dict(os.environ),
        ):
            os.environ.pop("CORS_ALLOW_ORIGINS", None)
            self.assertEqual(cors_allow_origins(), [
                "http://127.0.0.1:6605", "http://localhost:6605", "http://127.0.0.1:7900",
            ])
            os.environ["CORS_ALLOW_ORIGINS"] = "https://example.org , *,https://example.org"
            self.assertEqual(cors_allow_origins(), ["https://example.org"])
            os.environ["CORS_ALLOW_ORIGINS"] = "*"
            self.assertEqual(cors_allow_origins(), [])

    def test_unknown_origin_preflight_has_no_allow_origin(self):
        # A preflight is answered by the middleware, without a DB or a listening port.
        client = TestClient(app)
        self.addCleanup(client.close)
        response = client.options("/api/status", headers={
            "Origin": "https://untrusted-origin.invalid",
            "Access-Control-Request-Method": "GET",
        })
        self.assertEqual(response.status_code, 400)
        self.assertNotIn("Access-Control-Allow-Origin", response.headers)
