"""Offline tests for arithmetic libraries, chart output and the E2B adapter."""

from base64 import b64encode
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from tools.code_interpreter import CodeInterpreter, get_sandbox_status


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class TestCodeSDK(unittest.TestCase):
    def test_e2b_skips_malformed_images_without_losing_valid_results(self):
        from tools.code_interpreter import _save_e2b_images

        buffer = BytesIO()
        Image.new("RGB", (1, 1)).save(buffer, format="PNG")
        png = b64encode(buffer.getvalue()).decode()
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            results = [SimpleNamespace(png=value) for value in [b64encode(PNG_SIGNATURE), *([png] * 6)]]
            _save_e2b_images(results, workspace)
            self.assertEqual([p.read_bytes() for p in workspace.iterdir()], [buffer.getvalue()] * 5)

    def assert_local_rejection(self, code):
        with patch.dict(os.environ, {"CODE_SANDBOX_MODE": "local"}):
            output, items, ok = CodeInterpreter().execute(code)
        self.assertFalse(ok, output)
        self.assertEqual(items, [])
        self.assertIn("[已拦截]", output)

    def test_local_rejects_system_command(self):
        self.assert_local_rejection("import os; os.system('whoami')")

    def test_local_rejects_filesystem_read(self):
        self.assert_local_rejection("open('/etc/passwd').read()")

    def test_local_rejects_outbound_socket(self):
        self.assert_local_rejection("import socket; socket.create_connection(('1.1.1.1', 80))")

    def test_worker_io_policy_denies_library_side_effects(self):
        from tools import _code_worker as worker

        cases = [
            (worker._deny_external_io, "open", ("fixture.txt", "r", os.O_RDONLY)),
            (worker._deny_external_io, "open", ("fixture.txt", "w", os.O_WRONLY)),
            (worker._deny_external_io, "os.remove", ("fixture.txt", -1)),
            (worker._deny_network_and_processes, "subprocess.Popen", ()),
            (worker._deny_network_and_processes, "socket.connect", ()),
        ]
        for check, event, args in cases:
            with self.subTest(event=event, args=args), self.assertRaises(worker.RestrictedCode):
                check(event, args)

    def test_disabled_stops_before_creating_a_workspace(self):
        with (
            patch.dict(os.environ, {"CODE_SANDBOX_MODE": "disabled"}),
            patch("tools.code_interpreter.TemporaryDirectory") as directory,
        ):
            for mode in (None, "local", "e2b"):
                with self.subTest(mode=mode):
                    output, items, ok = CodeInterpreter(mode=mode).execute("print(1)")
                    self.assertFalse(ok)
                    self.assertEqual(items, [])
                    self.assertIn("已禁用", output)
            directory.assert_not_called()

    def test_local_pandas_and_matplotlib_produce_a_png(self):
        code = """
import numpy as np
from pandas import DataFrame, Series
import matplotlib.pyplot as plt

frame = DataFrame({"team": ["A", "A", "B"], "amount": [3, 6, 9]})
total = frame[frame["amount"] > 3].groupby("team")["amount"].sum()
print(list(frame.columns), frame.head(2).shape)
print(list(total), np.mean(Series([2, 4, 6])))
print(np.arange(1, 4))
print(sorted(["z", "A"], key=str.lower))
frame.info()
plt.bar(["A", "B"], total)
plt.savefig("totals.png")
"""
        with (
            TemporaryDirectory() as media,
            patch("tools.code_interpreter.MEDIA_DIR", media),
            patch.dict(os.environ, {"CODE_SANDBOX_MODE": "e2b", "E2B_API_KEY": ""}),
        ):
            output, items, ok = CodeInterpreter(mode="local").execute(code)
            self.assertTrue(ok, output)
            self.assertIn("['team', 'amount'] (2, 2)", output)
            self.assertIn("[6, 9] 4.0", output)
            self.assertIn("[1 2 3]", output)
            self.assertIn("['A', 'z']", output)
            self.assertIn("DataFrame", output)
            self.assertEqual(len(items), 1)
            self.assertIn(f"[MEDIA_IMAGE:{items[0]['url']}]", output)
            path = Path(media) / Path(items[0]["url"]).name
            self.assertEqual(path.read_bytes()[:8], PNG_SIGNATURE)
            with Image.open(path) as chart:
                self.assertEqual(chart.get_format_mimetype(), "image/png")
                chart.verify()

    def test_local_sandbox_rejects_pandas_file_apis(self):
        cases = (
            "from pandas import read_csv",
            "import pandas as pd\npd.read_excel('data.xlsx')",
            "import pandas as pd\npd.DataFrame({'a': [1]}).to_csv('output.csv')",
        )
        with patch.dict(os.environ, {"CODE_SANDBOX_MODE": "local"}):
            for code in cases:
                with self.subTest(code=code):
                    output, items, ok = CodeInterpreter().execute(code)
                    self.assertFalse(ok)
                    self.assertIn("已拦截", output)
                    self.assertEqual(items, [])

    def test_e2b_unconfigured_returns_actionable_error(self):
        with (
            patch.dict(os.environ, {"CODE_SANDBOX_MODE": "e2b", "E2B_API_KEY": ""}),
            patch("tools.code_interpreter._e2b_sandbox_class") as load,
        ):
            output, items, ok = CodeInterpreter().execute("print(1)")
            status = get_sandbox_status()
        self.assertFalse(ok)
        self.assertEqual(items, [])
        self.assertIn("未配置 E2B_API_KEY", output)
        self.assertEqual(status["mode"], "e2b")
        self.assertFalse(status["e2b_configured"])
        self.assertTrue(status["matplotlib_available"])
        load.assert_not_called()

    def test_e2b_missing_sdk_returns_actionable_error(self):
        with (
            patch.dict(os.environ, {"CODE_SANDBOX_MODE": "e2b", "E2B_API_KEY": "test-only"}),
            patch("tools.code_interpreter._e2b_sandbox_class", side_effect=ModuleNotFoundError),
        ):
            output, items, ok = CodeInterpreter().execute("print(1)")
            status = get_sandbox_status()
        self.assertFalse(ok)
        self.assertEqual(items, [])
        self.assertIn("e2b-code-interpreter", output)
        self.assertNotIn("test-only", output)
        self.assertNotIn("test-only", repr(status))
        self.assertTrue(status["e2b_configured"])

    def test_e2b_publishes_returned_png_and_closes_sandbox(self):
        buffer = BytesIO()
        Image.new("RGB", (1, 1)).save(buffer, format="PNG")
        png = buffer.getvalue()
        sandbox = Mock()
        sandbox.run_code.return_value = SimpleNamespace(
            logs=SimpleNamespace(stdout=["远程输出\n"], stderr=[]), error=None, text=None,
            results=[SimpleNamespace(png="invalid"), SimpleNamespace(png=b64encode(png).decode("ascii"))],
        )
        with (
            TemporaryDirectory() as directory,
            patch("tools.code_interpreter.MEDIA_DIR", directory),
            patch.dict(os.environ, {"CODE_SANDBOX_MODE": "e2b", "E2B_API_KEY": "test-only"}),
            patch("tools.code_interpreter._e2b_sandbox_class") as load,
        ):
            load.return_value.create.return_value = sandbox
            output, items, ok = CodeInterpreter(timeout=10).execute('print("远程输出")')
            self.assertTrue(ok, output)
            self.assertIn("远程输出", output)
            self.assertEqual(len(items), 1)
            self.assertEqual((Path(directory) / Path(items[0]["url"]).name).read_bytes(), png)
        load.return_value.create.assert_called_once_with(
            api_key="test-only", timeout=25, request_timeout=10, debug=False,
            allow_internet_access=False, network={"allow_public_traffic": False},
        )
        sandbox.run_code.assert_called_once_with('print("远程输出")', timeout=10, request_timeout=15)
        sandbox.kill.assert_called_once_with(request_timeout=5)

    def test_e2b_execution_failure_still_closes_sandbox(self):
        sandbox = Mock()
        sandbox.run_code.side_effect = TimeoutError("SDK diagnostic containing test-only")
        with (
            patch.dict(os.environ, {"CODE_SANDBOX_MODE": "e2b", "E2B_API_KEY": "test-only"}),
            patch("tools.code_interpreter._e2b_sandbox_class") as load,
        ):
            load.return_value.create.return_value = sandbox
            output, items, ok = CodeInterpreter().execute("print(1)")
        self.assertFalse(ok)
        self.assertEqual(items, [])
        self.assertIn("E2B 沙箱调用失败", output)
        self.assertNotIn("test-only", output)
        sandbox.kill.assert_called_once_with(request_timeout=5)
