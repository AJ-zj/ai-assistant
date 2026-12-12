"""Check both spellings even on Windows, where os.environ folds keys to uppercase."""

import unittest
from unittest.mock import patch

from config import setting


class NetworkSettingsTest(unittest.TestCase):
    def configure(self, values, **process):
        with patch.object(setting, "dotenv_values", return_value=values) as read, \
             patch("os.environ", process):
            setting.configure_network()
            read.assert_called_once_with(setting.ENV_FILE)
        return process

    def test_proxy_aliases_and_certificate_paths(self):
        env = self.configure({
            "NO_PROXY": " localhost,api.siliconflow.cn ", "HTTP_PROXY": "http://proxy:80",
            "https_proxy": "http://secure:81", "all_proxy": "socks5://proxy:82",
            "SSL_CERT_FILE": " /ca.pem ", "SSL_CERT_DIR": "/certs",
            "UNRELATED": "ignored",
        })
        self.assertEqual(env, {
            "NO_PROXY": "localhost,api.siliconflow.cn", "no_proxy": "localhost,api.siliconflow.cn",
            "HTTP_PROXY": "http://proxy:80", "http_proxy": "http://proxy:80",
            "HTTPS_PROXY": "http://secure:81", "https_proxy": "http://secure:81",
            "ALL_PROXY": "socks5://proxy:82", "all_proxy": "socks5://proxy:82",
            "SSL_CERT_FILE": "/ca.pem", "SSL_CERT_DIR": "/certs",
        })

    def test_explicit_process_values_win_across_spellings(self):
        env = self.configure(
            {"no_proxy": "file", "HTTP_PROXY": "file", "ALL_PROXY": "file", "SSL_CERT_FILE": "file"},
            NO_PROXY="caller", http_proxy="caller", HTTPS_PROXY="a", https_proxy="b",
            ALL_PROXY="", SSL_CERT_FILE="caller.pem",
        )
        self.assertEqual(env, {
            "NO_PROXY": "caller", "no_proxy": "caller", "HTTP_PROXY": "caller", "http_proxy": "caller",
            "HTTPS_PROXY": "a", "https_proxy": "b", "ALL_PROXY": "", "SSL_CERT_FILE": "caller.pem",
        })

    def test_empty_and_offline_configuration_have_no_side_effects(self):
        self.assertEqual(self.configure({"NO_PROXY": " ", "SSL_CERT_FILE": None, "http_proxy": ""}), {})
        self.assertEqual(self.configure({}, NO_PROXY="localhost"), {"NO_PROXY": "localhost"})
