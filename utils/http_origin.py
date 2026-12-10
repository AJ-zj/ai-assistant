"""Browser Origin checks complement authentication. A CLI without Origin still needs
a valid Bearer token or API key. Credentials never override a foreign browser Origin.
"""

from urllib.parse import urlsplit

from fastapi import HTTPException, Request


def _origin(value: str):
    url = urlsplit(value)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None:
        raise ValueError("Invalid HTTP origin")
    port = url.port if url.port is not None else (443 if url.scheme == "https" else 80)
    return url.scheme, url.hostname, port


def require_same_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin is None:
        return
    try:
        supplied = urlsplit(origin)
        if not (supplied.path or supplied.query or supplied.fragment) and _origin(origin) == _origin(str(request.url)):
            return
    except ValueError:
        pass
    raise HTTPException(status_code=403, detail="此接口仅接受同源网页请求")
