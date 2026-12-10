import ipaddress
import socket
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from langchain_core.messages import ToolMessage
from pydantic import ValidationError

from tools.web_fetch import WebFetchInput, web_fetch, web_fetch_tool


_PUBLIC_IP = "93.184.216.34"
_SHELL = '<html><head><title>示例</title></head><body><div id="root"></div></body></html>'


def _dns(host, port, *, type):
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = ipaddress.ip_address(_PUBLIC_IP)
    if address.version == 6:
        return [(socket.AF_INET6, type, 6, "", (str(address), port, 0, 0))]
    return [(socket.AF_INET, type, 6, "", (str(address), port))]


def _html_response(markup):
    return httpx.Response(
        200, headers={"content-type": "text/html; charset=utf-8"},
        stream=httpx.ByteStream(markup.encode("utf-8")),
    )


class WebFetchTests(unittest.TestCase):
    def _mock_transport(self, handler):
        real_client = httpx.Client

        def client_factory(**options):
            self.assertIs(options["trust_env"], False)
            self.assertIs(options["follow_redirects"], False)
            return real_client(transport=httpx.MockTransport(handler), **options)

        self.enterContext(patch("tools.web_fetch.httpx.Client", side_effect=client_factory))
        return self.enterContext(patch("tools.web_fetch.socket.getaddrinfo", side_effect=_dns))

    def test_tool_reads_html_and_citations_through_pinned_address(self):
        def handler(request):
            self.assertEqual(request.url.host, _PUBLIC_IP)
            self.assertEqual(request.headers["host"], "pages.example")
            self.assertEqual(request.extensions["sni_hostname"], "pages.example")
            return _html_response(
                "<html><head><title>示例 &amp; 指南</title><style>CSS 规则</style></head>"
                "<body><nav>站点导航</nav><script>后台代码</script><h1>页面标题</h1>"
                "<p>正文第一段</p><p>正文第二段</p></body></html>"
            )

        self._mock_transport(handler)
        result = web_fetch_tool.invoke({
            "name": "web_fetch", "type": "tool_call", "id": "call_read",
            "args": {"url": "https://pages.example/guide"},
        })
        self.assertIsInstance(result, ToolMessage)
        self.assertEqual(result.content, "[1] 示例 & 指南｜https://pages.example/guide\n页面标题\n正文第一段\n正文第二段")
        citation = result.artifact["citations"][0]
        self.assertEqual(citation["source"], "https://pages.example/guide")
        self.assertEqual(citation["title"], "示例 & 指南")

    def test_body_length_is_bounded(self):
        self._mock_transport(lambda request: _html_response("<body>" + "界" * 8100 + "</body>"))
        result, citations = web_fetch("https://pages.example/long")
        self.assertEqual(result.split("\n", 1)[1], "界" * 8000)
        self.assertEqual(len(citations[0]["snippet"]), 300)

    def test_rejects_nonpublic_urls_before_connection(self):
        self._mock_transport(lambda request: self.fail("Rejected URL reached the HTTP client"))
        for url in (
            "http://127.0.0.1/", "http://169.254.169.254/", "http://[::1]/",
            "http://10.0.0.7/", "http://[fc00::7]/", "file:///etc/passwd",
            "ftp://pages.example/", "https://user:pass@pages.example/",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                web_fetch(url)
        with self.assertRaises(ValidationError):
            WebFetchInput(url="file:///etc/passwd")

    def test_rejects_hostname_if_any_dns_address_is_private(self):
        resolve = self._mock_transport(lambda request: self.fail("Mixed DNS result passed validation"))
        resolve.side_effect = lambda host, port, **kwargs: _dns(_PUBLIC_IP, port, **kwargs) + _dns(
            "192.168.0.1", port, **kwargs,
        )
        with self.assertRaisesRegex(ValueError, "非公网"):
            web_fetch("https://pages.example/")

    def test_revalidates_each_redirect(self):
        visited = []

        def handler(request):
            visited.append((request.headers["host"], request.url.path))
            if request.url.path == "/start":
                return httpx.Response(302, headers={"location": "https://other.example/end"})
            return httpx.Response(302, headers={"location": "http://169.254.169.254/"})

        resolve = self._mock_transport(handler)
        with self.assertRaisesRegex(ValueError, "非公网"):
            web_fetch("https://pages.example/start")
        self.assertEqual(visited, [("pages.example", "/start"), ("other.example", "/end")])
        self.assertEqual([call.args[0] for call in resolve.call_args_list], [
            "pages.example", "other.example", "169.254.169.254",
        ])

    def _mock_playwright(self, markup):
        sync = self.enterContext(patch("playwright.sync_api.sync_playwright"))
        proxy = self.enterContext(patch("tools.web_fetch.socket.socket"))
        proxy.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 49152)
        launch = sync.return_value.__enter__.return_value.chromium.launch
        context = launch.return_value.new_context.return_value
        page = context.new_page.return_value
        page.evaluate.return_value = markup
        routes = []
        test_thread = threading.get_ident()

        def goto(url, **options):
            self.assertNotEqual(threading.get_ident(), test_thread)
            page.url = url
            for target, kind in (
                (url, "document"), ("https://pages.example/app.js", "script"),
                ("http://127.0.0.1/", "fetch"), ("file:///data.html", "document"),
                ("https://pages.example/jump", "fetch"),
            ):
                route = MagicMock()
                route.request = SimpleNamespace(method="GET", url=target, resource_type=kind, headers={})
                context.route.call_args.args[1](route)
                routes.append(route)

        page.goto.side_effect = goto
        return launch, context, routes

    def test_playwright_renders_shell_and_guards_browser_requests(self):
        paths = []

        def handler(request):
            paths.append(request.url.path)
            if request.url.path == "/jump":
                return httpx.Response(302, headers={"location": "http://169.254.169.254/"})
            return _html_response(_SHELL)

        self._mock_transport(handler)
        launch, context, routes = self._mock_playwright(
            "<html><head><title>JS 标题</title></head><body><article>JS 渲染正文</article></body></html>"
        )
        result, citations = web_fetch("https://pages.example/app")
        self.assertEqual(result, "[1] JS 标题｜https://pages.example/app\nJS 渲染正文")
        self.assertEqual(citations[0]["snippet"], "JS 渲染正文")
        self.assertEqual(paths, ["/app", "/app.js", "/jump"])
        for route in routes[:2]:
            route.fulfill.assert_called_once()
        for route in routes[2:]:
            route.abort.assert_called_once()
            route.continue_.assert_not_called()
        self.assertIn("--proxy-bypass-list=<-loopback>", launch.call_args.kwargs["args"])
        launch.return_value.new_context.assert_called_once_with(service_workers="block", accept_downloads=False)
        socket_route = MagicMock()
        context.route_web_socket.call_args.args[1](socket_route)
        socket_route.close.assert_called_once()

    def test_use_browser_forces_render_even_with_readable_html(self):
        self._mock_transport(lambda request: _html_response("<body>" + "静态正文" * 100 + "</body>"))
        launch, _, _ = self._mock_playwright("<body>浏览器正文</body>")
        result, _ = web_fetch("https://pages.example/forced", use_browser=True)
        self.assertTrue(result.endswith("\n浏览器正文"))
        launch.assert_called_once()

    def test_keeps_readable_static_text_if_automatic_render_fails(self):
        self._mock_transport(lambda request: _html_response(
            '<head><title>短文</title><body><div id="app">实际正文</div></body>'
        ))
        with patch("tools.web_fetch._render", side_effect=ValueError("浏览器渲染失败")) as render:
            result, _ = web_fetch("https://pages.example/short")
            self.assertEqual(result, "[1] 短文｜https://pages.example/short\n实际正文")
            render.assert_called_once()
            with self.assertRaisesRegex(ValueError, "浏览器渲染失败"):
                web_fetch("https://pages.example/short", use_browser=True)

    def test_does_not_cite_loading_placeholder_if_render_fails(self):
        self._mock_transport(lambda request: _html_response('<div id="root">Loading...</div>'))
        with patch("tools.web_fetch._render", side_effect=ValueError("浏览器渲染失败")):
            with self.assertRaisesRegex(ValueError, "浏览器渲染失败"):
                web_fetch("https://pages.example/loading")
