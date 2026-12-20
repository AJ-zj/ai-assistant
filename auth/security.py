"""Credentials and tenant identity for the full ASGI request, including streamed tools."""

import hashlib
import hmac
import secrets
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import jwt
from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders
from starlette._utils import get_route_path

from config.setting import auth_required, get_env, jwt_secret
from db_server.base import TIMESTAMP, connect_db
from utils.http_origin import require_same_origin


@dataclass(frozen=True)
class Identity:
    user_id: str
    username: str
    role: str
    jti: str | None = None
    expires_at: int | None = None

    def public(self):
        return {"user_id": self.user_id, "username": self.username, "role": self.role}


_identity = ContextVar("request_identity", default=None)
client_ip = ContextVar("request_client_ip", default=None)


def current_identity() -> Identity | None:
    return _identity.get()


def owner_id() -> str:
    identity = current_identity()
    return identity.user_id if identity else "default"


@contextmanager
def service_context(identity: Identity):
    """Run a signed service callback inside a controlled tenant identity."""
    token = _identity.set(identity)
    try:
        yield identity
    finally:
        _identity.reset(token)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = secrets.token_bytes(16) if salt is None else salt
    hashed = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 600_000)
    return f"pbkdf2_sha256$600000${salt.hex()}${hashed.hex()}"


def check_password(password: str, encoded: str) -> bool:
    algorithm, rounds, salt, expected = encoded.split("$")
    if algorithm != "pbkdf2_sha256":
        return False
    value = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(rounds))
    return hmac.compare_digest(value.hex(), expected)


def issue_token(identity: Identity) -> dict:
    now = datetime.now(timezone.utc)
    raw_minutes = get_env("JWT_EXPIRE_MINUTES", "120") or "120"
    try:
        parsed_minutes = int(raw_minutes)
    except ValueError:
        parsed_minutes = 120
    minutes = min(120, max(1, parsed_minutes))
    token = jwt.encode({
        "sub": identity.user_id, "role": identity.role, "iat": now,
        "exp": now + timedelta(minutes=minutes), "jti": uuid4().hex,
    }, jwt_secret(), algorithm="HS256")
    return {"access_token": token, "token_type": "bearer", "user": identity.public()}


def unauthorized():
    return HTTPException(401, "需要有效的登录凭据", headers={"WWW-Authenticate": "Bearer"})


def authenticate(request: Request) -> Identity | None:
    authorization = request.headers.get("authorization")
    key = request.headers.get("x-api-key")
    if authorization is None and key is None:
        if not auth_required():
            return Identity("default", "local", "admin")
        return None
    if authorization is not None and key is not None:
        raise unauthorized()
    jti = expiration = None
    with connect_db() as db:
        if key is not None:
            row = db.execute(
                """SELECT u.*, k.id AS key_id FROM users u JOIN api_keys k ON k.user_id=u.user_id
                   WHERE k.key_hash=? AND k.revoked=0 AND u.disabled=0""", (digest(key),)
            ).fetchone()
            if row:
                # Throttle last_used_at writes so read-only API-key calls avoid global write-lock contention.
                db.execute(
                    f"""UPDATE api_keys SET last_used_at={TIMESTAMP}
                        WHERE id=? AND (last_used_at IS NULL OR julianday('now') - julianday(last_used_at) > 1.0/1440)""",
                    (row["key_id"],),
                )
        else:
            scheme, _, token = authorization.partition(" ")
            if scheme.lower() != "bearer" or not token:
                raise unauthorized()
            try:
                claims = jwt.decode(token, jwt_secret(), algorithms=["HS256"], options={
                    "require": ["exp", "iat", "jti", "sub", "role"]
                })
            except jwt.InvalidTokenError:
                raise unauthorized() from None
            jti, expiration = claims["jti"], claims["exp"]
            row = db.execute(
                """SELECT * FROM users WHERE user_id=? AND disabled=0
                   AND NOT EXISTS (SELECT 1 FROM revoked_tokens WHERE jti=?)""",
                (claims["sub"], jti),
            ).fetchone()
        if row is None:
            raise unauthorized()
        return Identity(row["user_id"], row["username"], row["role"], jti, expiration)


class IdentityMiddleware:
    """Keep the context bound until the last response byte has been sent."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        path = get_route_path(scope).rstrip("/")
        if path.partition("/")[2].partition("/")[0] not in {"api", "chat", "knowledgebase", "media"}:
            return await self.app(scope, receive, send)
        # External bot callbacks cannot present a browser session or satisfy the
        # same-origin check; the route verifies the platform signature itself.
        webhook = path.startswith("/api/connectors/webhook/")
        public = path in {
            "/api", "/api/health", "/api/status", "/api/auth/login", "/api/auth/register",
        } or webhook
        try:
            identity = None if webhook else await run_in_threadpool(authenticate, request)
            if identity is None and not public:
                raise unauthorized()
            if request.method not in {"GET", "HEAD", "OPTIONS"} and not webhook:
                require_same_origin(request)
        except HTTPException as exc:
            return await JSONResponse({"detail": exc.detail}, status_code=exc.status_code,
                                      headers=exc.headers)(scope, receive, send)
        token = _identity.set(identity)
        ip_token = client_ip.set(request.client.host if request.client else None)
        response_status = 500

        async def private_response(message):
            nonlocal response_status
            if message["type"] == "http.response.start":
                response_status = message["status"]
                MutableHeaders(scope=message)["cache-control"] = "private, no-store"
            await send(message)

        try:
            await self.app(scope, receive, private_response)
        finally:
            try:
                if response_status >= 400 and identity is not None:
                    from db_server.audit_repository import record_failed_route
                    route = getattr(scope.get("route"), "path", "")
                    await run_in_threadpool(record_failed_route, request.method, route, scope)
            finally:
                client_ip.reset(ip_token)
                _identity.reset(token)
