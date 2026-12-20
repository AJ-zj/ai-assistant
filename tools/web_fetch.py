"""Read public web pages, with a browser fallback for JavaScript-rendered text."""

import ipaddress
import re
import socket
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from html.parser import HTMLParser
from threading import BoundedSemaphore, Thread
from urllib.parse import urljoin, urlsplit

import httpx
from langchain_core.tools import StructuredTool, ToolException
from pydantic import BaseModel, Field, field_validator

from tools.web_search import UA

_BODY_LIMIT = 2_000_000
_TEXT_LIMIT = 8_000
_HTML_TYPES = {"text/html", "application/xhtml+xml"}
_REDIRECTS = {301, 302, 303, 307, 308}
_DNS = ThreadPoolExecutor(max_workers=8, thread_name_prefix="web-fetch-dns")
_DNS_LOCK = BoundedSemaphore(1)
_INFLIGHT_DNS_HOSTS: dict[str, int] = {}
_DNS_HOST_LIMIT = 2
_DNS_TOTAL_LIMIT = 6
_BROWSERS = BoundedSemaphore(2)
_TRANSLATED_NETWORKS = tuple(ipaddress.IPv6Network(network) for network in (
    "64:ff9b::/96", "64:ff9b:1::/48", "2001::/32", "2002::/16",
))
_SPA_MARKERS = re.compile(
    r'''(?:\b(?:enable|requires?)\b[^<]{0,50}\bjavascript\b|'''
    r'''\bid\s*=\s*["'](?:root|app|__next|__nuxt)["']|data-reactroot)''',
    re.IGNORECASE,
)
_PLACEHOLDER = re.compile(
    r"(?:(?:loading|please wait|正在加载|加载中|请稍候)[.!…。，！\s]*|"
    r"(?:please\s+)?enable javascript(?:\s+to\s+[^\n]{1,60})?[.!…\s]*)",
    re.IGNORECASE,
)


class WebFetchInput(BaseModel):
    url: str = Field(min_length=1, max_length=2048, description="公开网页的 HTTP 或 HTTPS URL")
    use_browser: bool = Field(default=False, description="强制使用无头浏览器渲染 JavaScript")

    @field_validator("url")
    @classmethod
    def _validate_url(cls, url: str) -> str:
        _parse_url(url)
        return url


def _remaining(deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise ValueError("读取网页超时")
    return seconds


def _parse_url(url: str) -> httpx.URL:
    if len(url) > 2048 or "\\" in url or any(char.isspace() or ord(char) < 32 for char in url):
        raise ValueError("网址格式无效")
    try:
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError("只支持 HTTP 或 HTTPS 公开网页")
        if "@" in parts.netloc or "%" in parts.netloc:
            raise ValueError("网址不能包含登录信息或编码后的主机名")
        if parts.port == 0:
            raise ValueError("网址端口无效")
        return httpx.URL(url)
    except (httpx.InvalidURL, UnicodeError):
        raise ValueError("网址格式无效") from None


def _public_ip(value: str) -> str:
    address = ipaddress.ip_address(value)
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            address = address.ipv4_mapped
        elif address.scope_id or any(address in network for network in _TRANSLATED_NETWORKS):
            raise ValueError("网址解析到了非公网地址")
    if not address.is_global or address.is_multicast or address.is_reserved:
        raise ValueError("网址解析到了非公网地址")
    return str(address)


def _resolve_url(url: httpx.URL, deadline: float) -> tuple[str, ...]:
    host = url.raw_host.decode("ascii")
    port = url.port or (443 if url.scheme == "https" else 80)
    timeout = _remaining(deadline)
    with _DNS_LOCK:
        host_count = _INFLIGHT_DNS_HOSTS.get(host, 0)
        total_count = sum(_INFLIGHT_DNS_HOSTS.values())
        if host_count >= _DNS_HOST_LIMIT or total_count >= _DNS_TOTAL_LIMIT:
            raise ValueError("DNS 解析请求过于繁忙，请稍后重试")
        _INFLIGHT_DNS_HOSTS[host] = host_count + 1

    def _release(_future=None):
        with _DNS_LOCK:
            left = _INFLIGHT_DNS_HOSTS.get(host, 1) - 1
            if left <= 0:
                _INFLIGHT_DNS_HOSTS.pop(host, None)
            else:
                _INFLIGHT_DNS_HOSTS[host] = left

    try:
        resolves = _DNS.submit(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
    except Exception:
        _release()
        raise
    resolves.add_done_callback(_release)
    try:
        records = resolves.result(timeout=timeout)
    except TimeoutError:
        resolves.cancel()
        raise ValueError("网址 DNS 解析超时") from None
    except OSError:
        raise ValueError("无法解析网址的主机名") from None
    addresses = tuple(dict.fromkeys(_public_ip(record[4][0]) for record in records))
    if not addresses:
        raise ValueError("网址没有可用的公网地址")
    return addresses


@dataclass(frozen=True)
class _WebResponse:
    url: httpx.URL
    status: int
    headers: httpx.Headers
    content: bytes

    def html(self) -> str:
        media_type = self.headers.get("content-type", "text/html").partition(";")[0].strip().lower()
        if media_type not in _HTML_TYPES:
            raise ValueError("网址没有返回 HTML 网页")
        return httpx.Response(self.status, headers=self.headers, content=self.content).text


def _request_ip(url: httpx.URL, ip: str, deadline: float, headers: dict[str, str]) -> _WebResponse:
    # Only the socket target uses the IP. Keep the original HTTP Host and TLS identity.
    with httpx.Client(trust_env=False, follow_redirects=False) as client:
        with client.stream(
            "GET", url.copy_with(host=ip),
            headers={**headers, "Host": url.netloc.decode("ascii"), "Accept-Encoding": "identity"},
            extensions={"sni_hostname": url.raw_host.decode("ascii")},
            timeout=_remaining(deadline),
        ) as response:
            if not 200 <= response.status_code < 300:
                return _WebResponse(url, response.status_code, response.headers, b"")
            if response.headers.get("content-encoding", "identity").lower() != "identity":
                raise ValueError("网页服务器未按要求返回未压缩内容")
            body = bytearray()
            for chunk in response.iter_raw():
                _remaining(deadline)
                if len(body) + len(chunk) > _BODY_LIMIT:
                    raise ValueError("网页响应超过 2 MB")
                body.extend(chunk)
            return _WebResponse(url, response.status_code, response.headers, bytes(body))


def _download(
    url: httpx.URL, deadline: float, headers: dict[str, str] | None = None, *, same_origin: bool = False,
) -> _WebResponse:
    request_headers = {"User-Agent": UA, **(headers or {})}
    for _ in range(6):
        for ip in _resolve_url(url, deadline):
            try:
                response = _request_ip(url, ip, deadline, request_headers)
                break
            except (httpx.ConnectError, httpx.ConnectTimeout):
                continue
            except httpx.TimeoutException:
                raise ValueError("读取网页超时") from None
            except httpx.HTTPError:
                raise ValueError("读取网页失败") from None
        else:
            raise ValueError("无法连接到网页服务器")
        location = response.headers.get("location")
        if response.status not in _REDIRECTS or not location:
            if not 200 <= response.status < 300:
                raise ValueError(f"网页服务器返回 HTTP {response.status}")
            return response
        target = _parse_url(urljoin(str(url), location))
        if same_origin and (url.scheme, url.netloc) != (target.scheme, target.netloc):
            raise ValueError("浏览器资源重定向到了其他站点")
        url = target
    raise ValueError("网页重定向次数过多")


class _PageText(HTMLParser):
    _IGNORED = {"head", "script", "style", "nav", "noscript", "template", "svg", "footer"}
    _BLOCKS = {"article", "blockquote", "br", "div", "li", "main", "p", "pre", "section", "tr"} | {
        f"h{level}" for level in range(1, 7)
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title: list[str] = []
        self.text: list[str] = []
        self._hidden: list[str] = []
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == "body" and self._hidden == ["head"]:
            self._hidden.clear()
        elif tag == "title" and self._hidden in ([], ["head"]):
            self._in_title = True
        elif tag in self._IGNORED:
            self._hidden.append(tag)
        elif not self._hidden and tag in self._BLOCKS:
            self.text.append("\n")
        elif not self._hidden and tag in {"td", "th"}:
            self.text.append(" ")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        elif self._hidden and tag == self._hidden[-1]:
            self._hidden.pop()
        elif not self._hidden and tag in self._BLOCKS:
            self.text.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title.append(data)
        elif not self._hidden:
            self.text.append(data)


def _extract(markup: str) -> tuple[str, str]:
    parser = _PageText()
    parser.feed(markup)
    parser.close()
    title = " ".join("".join(parser.title).split())[:180]
    paragraphs = (" ".join(line.split()) for line in "".join(parser.text).splitlines())
    return title, "\n".join(line for line in paragraphs if line)[:_TEXT_LIMIT]


def _render(url: httpx.URL, deadline: float, document: _WebResponse | None) -> tuple[httpx.URL, str]:
    try:
        from playwright.sync_api import TimeoutError as BrowserTimeout, sync_playwright
    except ImportError:
        raise ValueError("浏览器渲染需要安装 playwright 和 Chromium") from None

    if document is None:
        document = _download(url, deadline)
        document.html()
    document_url = document.url.copy_with(fragment=None)
    requests_left = 60
    bytes_left = 12_000_000
    forbidden_headers = {
        "connection", "transfer-encoding", "content-encoding", "content-length", "set-cookie", "alt-svc",
        "refresh", "link", "proxy-authenticate",
    }

    def route_request(route):
        nonlocal requests_left, bytes_left
        request = route.request
        if (request.method != "GET" or requests_left <= 0 or bytes_left <= 0
                or request.resource_type not in {"document", "script", "stylesheet", "xhr", "fetch"}):
            route.abort()
            return
        requests_left -= 1
        try:
            target = _parse_url(request.url)
            if request.resource_type == "document" and target == document_url:
                response = document
            else:
                headers = {name: request.headers[name] for name in ("accept", "origin") if name in request.headers}
                # Flatten only same-origin resource redirects. Chromium does not reroute 3xx responses.
                response = _download(target, deadline, headers, same_origin=True)
            bytes_left -= len(response.content)
            if bytes_left < 0:
                raise ValueError("浏览器响应超过大小限制")
        except ValueError:
            route.abort()
            return
        response_headers = {
            name: value for name, value in response.headers.items() if name not in forbidden_headers
        }
        route.fulfill(status=response.status, headers=response_headers, body=response.content)

    try:
        # A reserved socket without a listener is a deny-by-default proxy. Only fulfilled routes can load.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as proxy, sync_playwright() as playwright:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                proxy.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            proxy.bind(("127.0.0.1", 0))
            port = proxy.getsockname()[1]
            browser = playwright.chromium.launch(
                headless=True, chromium_sandbox=True, timeout=_remaining(deadline) * 1000,
                args=[f"--proxy-server=http://127.0.0.1:{port}", "--proxy-bypass-list=<-loopback>",
                      "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1", "--disable-quic",
                      "--force-webrtc-ip-handling-policy=disable_non_proxied_udp"],
            )
            try:
                context = browser.new_context(service_workers="block", accept_downloads=False)
                context.add_init_script("delete globalThis.RTCPeerConnection; delete globalThis.webkitRTCPeerConnection;")
                context.route("**/*", route_request)
                context.route_web_socket("**/*", lambda websocket: websocket.close())
                page = context.new_page()
                page.goto(str(document.url), wait_until="domcontentloaded", timeout=_remaining(deadline) * 1000)
                try:
                    page.wait_for_function(
                        "() => document.body?.innerText.trim().length >= 200",
                        timeout=min(2500, _remaining(deadline) * 1000),
                    )
                except BrowserTimeout:
                    pass
                markup = page.evaluate("limit => document.documentElement.outerHTML.slice(0, limit)", _BODY_LIMIT)
                return _parse_url(page.url), markup
            finally:
                with suppress(Exception):
                    browser.close()
    except BrowserTimeout:
        raise ValueError("浏览器渲染超时") from None
    except OSError:
        raise ValueError("浏览器网络隔离初始化失败") from None
    except ValueError:
        raise
    except Exception as exc:
        if "Executable doesn't exist" in str(exc):
            raise ValueError("请运行 python -m playwright install chromium 安装浏览器") from None
        raise ValueError("浏览器渲染失败") from None


def _browser_page(url: httpx.URL, document: _WebResponse | None) -> tuple[httpx.URL, str]:
    deadline = time.monotonic() + 20
    if not _BROWSERS.acquire(timeout=_remaining(deadline)):
        raise ValueError("浏览器繁忙，请稍后重试")
    pending = Future()

    def run():
        try:
            pending.set_result(_render(url, deadline, document))
        except Exception as exc:
            pending.set_exception(exc)
        finally:
            _BROWSERS.release()

    # A stalled Playwright driver must not block application shutdown or new HTTP reads.
    thread = Thread(target=run, name="web-fetch-browser", daemon=True)
    try:
        thread.start()
    except RuntimeError:
        _BROWSERS.release()
        raise ValueError("无法启动浏览器读取线程") from None
    try:
        return pending.result(timeout=_remaining(deadline))
    except TimeoutError:
        raise ValueError("浏览器渲染超时") from None


def web_fetch(url: str, use_browser: bool = False) -> tuple[str, list[dict]]:
    target = _parse_url(url)
    document = None
    title, body = "", ""
    if not use_browser:
        document = _download(target, time.monotonic() + 15)
        markup = document.html()
        title, body = _extract(markup)
        target = document.url
        use_browser = len(body) < 200 and bool(_SPA_MARKERS.search(markup))
    if use_browser:
        try:
            rendered_url, markup = _browser_page(target, document)
            rendered_title, rendered_body = _extract(markup)
            if not rendered_body or _PLACEHOLDER.fullmatch(rendered_body):
                raise ValueError("网页中未找到可读正文")
            target, title, body = rendered_url, rendered_title, rendered_body
        except ValueError:
            if not body or _PLACEHOLDER.fullmatch(body):
                raise
    if not body:
        raise ValueError("网页中未找到可读正文")
    source = str(target)
    title = title or target.host
    citations = [{"index": 1, "title": title, "kb_name": None, "source": source, "page": None,
                  "score": None, "snippet": body[:300]}]
    return f"[1] {title}｜{source}\n{body}", citations


def _tool_func(url: str, use_browser: bool = False):
    try:
        content, citations = web_fetch(url, use_browser)
    except ValueError as exc:
        raise ToolException(str(exc)) from None
    return content, {"citations": citations}


web_fetch_tool = StructuredTool.from_function(
    func=_tool_func, name="web_fetch", description="读取指定公开网页的正文和引用，支持 JavaScript 渲染",
    args_schema=WebFetchInput, response_format="content_and_artifact",
    metadata={"risk": "low", "read_only": True, "approval_policy": "auto"},
    handle_tool_error=True, handle_validation_error=True,
)
