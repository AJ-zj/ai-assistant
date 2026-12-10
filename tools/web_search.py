"""Web search with a consistent evidence format across providers."""

import html
import re
from urllib.parse import urlsplit

import httpx

from config.setting import TIME_OUT, get_env

BOCHA_URL = "https://api.bochaai.com/v1/web-search"
SERPAPI_URL = "https://serpapi.com/search"
BING_URL = "https://cn.bing.com/search"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"


def _clean(text, limit):
    if not isinstance(text, str):
        return ""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", text)).split())[:limit]


def _bocha(query, api_key, count):
    response = httpx.post(
        BOCHA_URL, headers={"Authorization": f"Bearer {api_key}"},
        json={"query": query, "freshness": "noLimit", "summary": True, "count": count},
        timeout=min(TIME_OUT, 10),
    )
    response.raise_for_status()
    pages = (response.json().get("webPages") or {}).get("value") or []
    return [(p.get("name"), p.get("snippet") or p.get("summary"), p.get("url")) for p in pages[:count]]


def _serpapi(query, api_key, count):
    response = httpx.get(
        SERPAPI_URL, params={"q": query, "api_key": api_key, "engine": "google", "num": count},
        timeout=min(TIME_OUT, 10),
    )
    response.raise_for_status()
    pages = response.json().get("organic_results", [])
    return [(p.get("title"), p.get("snippet"), p.get("link")) for p in pages[:count]]


def _bing(query, count):
    response = httpx.get(
        BING_URL, params={"q": query},
        headers={"User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9"},
        follow_redirects=True, timeout=min(TIME_OUT, 10),
    )
    response.raise_for_status()
    items = []
    for part in re.split(r'<li\b[^>]*\bclass=["\'][^"\']*\bb_algo\b[^"\']*["\'][^>]*>', response.text)[1:]:
        block = part.split("</li>", 1)[0]
        title = re.search(r'<h2\b[^>]*>\s*<a\b[^>]*\bhref=["\']([^"\']+)["\'][^>]*>(.*?)</a>', block, re.S)
        if not title:
            continue
        snippet = re.search(r"<p\b[^>]*>(.*?)</p>", block, re.S)
        items.append((title[2], snippet[1] if snippet else "", title[1]))
        if len(items) >= count:
            break
    return items


def _format(items, provider):
    lines = [f"搜索来源：{provider}"]
    citations = []
    seen = set()
    for title, snippet, link in items:
        if not isinstance(link, str):
            continue
        link = html.unescape(link).strip()
        if link in seen or len(link) > 2048 or any(char.isspace() for char in link):
            continue
        try:
            url = urlsplit(link)
        except ValueError:
            continue
        if url.scheme not in {"https", "http"} or not url.hostname or url.username:
            continue
        seen.add(link)
        index = len(citations) + 1
        title, snippet = _clean(title, 180), _clean(snippet, 600)
        lines.append(f"[{index}] 标题：{title}\n来源：{link}\n简介：{snippet}")
        citations.append({
            "index": index, "kb_name": None, "source": link, "page": None, "score": None,
            "snippet": snippet or title,
        })
    return "\n".join(lines), citations


class WebSearch:
    def search(self, query: str, count: int = 5) -> tuple[str, list[dict]]:
        query = (query or "").strip()
        if not query:
            raise ValueError("搜索关键词为空")
        count = min(max(count, 1), 10)
        providers = []
        bocha_key = get_env("BOCHA_API_KEY")
        serpapi_key = get_env("SERPAPI_API_KEY")
        if bocha_key:
            providers.append(("博查", lambda: _bocha(query, bocha_key, count)))
        if serpapi_key:
            providers.append(("SerpAPI", lambda: _serpapi(query, serpapi_key, count)))
        providers.append(("Bing 免 key", lambda: _bing(query, count)))

        errors = []
        for name, call in providers:
            try:
                content, citations = _format(call(), name)
                if citations:
                    return content, citations
                errors.append(f"{name}未返回可引用的结果")
            except httpx.HTTPStatusError as exc:
                errors.append(f"{name}返回 HTTP {exc.response.status_code}")
            except httpx.TimeoutException:
                errors.append(f"{name}超时")
            except (httpx.HTTPError, ValueError, AttributeError, KeyError, TypeError):
                errors.append(f"{name}请求或响应解析失败")

        raise ValueError("联网搜索未取得结果。" + "，".join(errors))

    def run(self, query: str, count: int = 5) -> str:
        try:
            return self.search(query, count)[0]
        except ValueError as exc:
            return str(exc)


web_search = WebSearch()
