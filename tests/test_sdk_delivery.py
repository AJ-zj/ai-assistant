"""Offline checks for the shipped SDK and its browser status card."""

from base64 import b64encode
from importlib.metadata import version
from pathlib import Path
import unittest

from packaging.requirements import Requirement
from playwright.sync_api import sync_playwright
import yaml


ROOT = Path(__file__).resolve().parents[1]


class SDKDeliveryTest(unittest.TestCase):
    def test_e2b_dependencies_match_installed_versions(self):
        pins = {}
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                requirement = Requirement(line)
                if not requirement.marker or requirement.marker.evaluate():
                    pins[requirement.name] = str(requirement.specifier)
        for name in (
            "e2b-code-interpreter", "e2b", "e2b-dockerfile-utils", "connectrpc", "pyqwest",
            "protobuf-py", "protobuf-py-ext", "h2", "hpack", "hyperframe", "wcmatch", "bracex",
        ):
            with self.subTest(name=name):
                self.assertEqual(pins.get(name), "==" + version(name))

    def test_compose_forwards_optional_sandbox_key(self):
        compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
        env = compose["services"]["sterlet"]["environment"]
        self.assertEqual(env.get("E2B_API_KEY"), "${E2B_API_KEY:-}")

    def test_compose_forwards_model_tracing_and_network_settings(self):
        compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
        env = compose["services"]["sterlet"]["environment"]
        defaults = {
            "EMBEDDING_MODEL": "", "RERANK_MODEL": "", "DASHSCOPE_API_KEY": "",
            "VISION_PROVIDER": "auto", "VISION_MODEL": "", "LANGSMITH_TRACING": "false",
            "LANGSMITH_API_KEY": "", "LANGSMITH_PROJECT": "sterlet",
            "NO_PROXY": "127.0.0.1,localhost", "HTTP_PROXY": "", "HTTPS_PROXY": "",
        }
        for name, default in defaults.items():
            with self.subTest(name=name):
                self.assertEqual(env.get(name), f"${{{name}:-{default}}}")

    def test_matrix_renders_effective_sandbox_mode(self):
        module = (ROOT / "webui/static/harness.js").read_bytes()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page()
            page.set_content('<div id="harness-view"></div>')
            page.evaluate("""async url => {
                const {initHarness} = await import(url);
                const el = (tag, className = "", textContent = "") =>
                    Object.assign(document.createElement(tag), {className, textContent});
                window.harness = initHarness({el, icon: () => el("span")});
            }""", "data:text/javascript;base64," + b64encode(module).decode())
            card = page.locator(".harness-sdk-matrix .harness-metric", has_text="E2B 沙箱")
            for mode, label in (("disabled", "已关闭"), ("local", "本地"), ("e2b", "E2B")):
                with self.subTest(mode=mode):
                    page.evaluate("mode => harness.renderStatus({sandbox: {mode}})", mode)
                    self.assertEqual(card.locator(".harness-capability-detail").text_content(), "当前模式 · " + label)
            browser.close()
