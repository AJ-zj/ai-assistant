"""Per-user / per-IP sliding-window throttling for the HTTP surface.

The window is held in process memory and can be reset (notably at application
startup) so disposable test clients never inherit another tenant's traffic.
"""

import threading
import time
from collections import defaultdict, deque

from fastapi.responses import JSONResponse
from starlette._utils import get_route_path

from config.setting import get_env


# Health probes must keep working when a single client is throttled.
_EXEMPT_PATHS = frozenset({"/api/health"})


def configured_limit() -> int:
    """Read the limit at check time so tests can lower it without a restart."""
    try:
        value = int(get_env("RATE_LIMIT_PER_MIN", "180") or 180)
    except ValueError:
        value = 180
    return max(1, value)


class SlidingWindowLimiter:
    def __init__(self, limit: int | None = None, window_seconds: float = 60.0):
        self._limit = limit
        self._window = window_seconds
        self._hits = defaultdict(deque)
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def check(self, key: str, *, now: float | None = None) -> tuple[bool, int]:
        """Return ``(allowed, retry_after_seconds)`` for one request."""
        now = time.monotonic() if now is None else now
        limit = configured_limit() if self._limit is None else self._limit
        cutoff = now - self._window
        with self._lock:
            hits = self._hits[key]
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= limit:
                retry_after = max(1, int(hits[0] + self._window - now + 0.999))
                return False, retry_after
            hits.append(now)
            return True, 0


limiter = SlidingWindowLimiter()


def reset_rate_limiter() -> None:
    limiter.reset()


class RateLimitMiddleware:
    """Throttle by authenticated user, falling back to the client IP."""

    def __init__(self, app, throttle: SlidingWindowLimiter | None = None):
        self.app = app
        self.throttle = throttle if throttle is not None else limiter

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        if get_route_path(scope).rstrip("/") in _EXEMPT_PATHS:
            return await self.app(scope, receive, send)

        from auth.security import client_ip, current_identity

        identity = current_identity()
        if identity is not None:
            key = "user:" + identity.user_id
        else:
            key = "ip:" + (client_ip.get() or "anonymous")
        allowed, retry_after = self.throttle.check(key)
        if not allowed:
            response = JSONResponse(
                {"detail": "请求过于频繁，请稍后重试"},
                status_code=429,
                headers={"Retry-After": str(retry_after)},
            )
            return await response(scope, receive, send)
        return await self.app(scope, receive, send)
