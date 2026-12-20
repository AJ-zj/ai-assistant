"""Account bootstrap, invite-only enrollment, credential management and audit queries."""

import secrets
import time
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from auth.security import (
    Identity, check_password, client_ip, current_identity, digest, hash_password, issue_token, owner_id,
)
from config.setting import allow_registration
from db_server.audit_repository import record
from db_server.base import TIMESTAMP, connect_db

router = APIRouter(prefix="/api/auth", tags=["账号"])
audit_router = APIRouter(prefix="/api/audit", tags=["审计"])
_DUMMY_PASSWORD = "pbkdf2_sha256$600000$" + "00" * 16 + "$" + "00" * 32


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=1, max_length=100, pattern=r"^[^\s\x00-\x1f\x7f]+$")
    password: str = Field(min_length=1, max_length=1024)


class NewUser(Credentials):
    password: str = Field(min_length=8, max_length=1024)


class Registration(NewUser):
    invite_code: str | None = Field(None, max_length=256)


class KeyName(BaseModel):
    name: str = Field(min_length=1, max_length=100)


def _require_admin():
    if current_identity().role != "admin":
        raise HTTPException(403, "需要管理员权限")


def _add_user(db, body, first, password_hash: str):
    if db.execute("SELECT 1 FROM users WHERE username=?", (body.username,)).fetchone():
        raise HTTPException(409, "用户名已存在")
    identity = Identity("default" if first else uuid4().hex, body.username, "admin" if first else "user")
    db.execute(f"""INSERT INTO users(user_id, username, password_hash, role, created_at)
                   VALUES (?, ?, ?, ?, {TIMESTAMP})""",
               (identity.user_id, identity.username, password_hash, identity.role))
    return identity


@router.post("/register")
def register(body: Registration):
    # Compute slow PBKDF2 hash outside the global SQLite write lock.
    password_hash = hash_password(body.password)
    with connect_db() as db:
        db.execute("BEGIN IMMEDIATE")
        first = db.execute("SELECT 1 FROM users LIMIT 1").fetchone() is None
        if body.invite_code or not (first or allow_registration()):
            code_hash = digest(body.invite_code or "")
            invite = db.execute("""SELECT 1 FROM invite_codes WHERE code_hash=? AND used_by IS NULL
                                    AND (expires_at IS NULL OR julianday(expires_at)>julianday('now'))""",
                                (code_hash,)).fetchone()
            if invite is None:
                record(db, "register", "user", status="denied")
                return JSONResponse({"detail": "需要有效的一次性邀请码"}, status_code=403)
        identity = _add_user(db, body, first, password_hash)
        if body.invite_code:
            db.execute("UPDATE invite_codes SET used_by=? WHERE code_hash=?", (identity.user_id, code_hash))
        record(db, "register", "user", identity.user_id, actor=identity.user_id)
        return issue_token(identity)


@router.post("/users", status_code=201)
def create_user(body: NewUser):
    _require_admin()
    password_hash = hash_password(body.password)
    with connect_db() as db:
        db.execute("BEGIN IMMEDIATE")
        identity = _add_user(db, body, not db.execute("SELECT 1 FROM users LIMIT 1").fetchone(), password_hash)
        record(db, "register", "user", identity.user_id)
    return identity.public()


@router.post("/invites")
def create_invite():
    _require_admin()
    code = secrets.token_urlsafe(32)
    expires = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    with connect_db() as db:
        db.execute(f"""INSERT INTO invite_codes(code_hash,created_by,expires_at,created_at)
                       VALUES (?,?,?,{TIMESTAMP})""", (digest(code), owner_id(), expires))
        record(db, "invite_create", "invite")
    return {"code": code, "expires_at": expires}


def _locked(until, now):
    return JSONResponse({"detail": "登录失败次数过多，请稍后再试"}, status_code=429,
                        headers={"Retry-After": str(max(1, int(until - now + .999)))})


@router.post("/login")
def login(body: Credentials):
    bucket = digest(f"{client_ip.get()}\0{body.username}")
    with connect_db() as db:
        now = time.time()
        attempts = db.execute("SELECT locked_until FROM login_attempts WHERE bucket=?", (bucket,)).fetchone()
        if attempts and attempts[0] > now:
            record(db, "login", "user", status="locked")
            return _locked(attempts[0], now)
        row = db.execute("SELECT * FROM users WHERE username=?", (body.username,)).fetchone()
        valid = check_password(body.password, row["password_hash"] if row else _DUMMY_PASSWORD)
        db.execute("BEGIN IMMEDIATE")
        now = time.time()
        db.execute("DELETE FROM login_attempts WHERE updated < ?", (now - 86400,))
        attempt = db.execute("SELECT * FROM login_attempts WHERE bucket=?", (bucket,)).fetchone()
        actor = row["user_id"] if row else None
        if attempt and attempt["locked_until"] > now:
            record(db, "login", "user", status="locked", actor=actor)
            return _locked(attempt["locked_until"], now)
        if not valid or not row or row["disabled"]:
            failures = 1 + (attempt["failures"] if attempt and not attempt["locked_until"] else 0)
            until = now + 300 if failures >= 5 else 0
            db.execute("INSERT OR REPLACE INTO login_attempts(bucket,failures,locked_until,updated) VALUES (?,?,?,?)",
                       (bucket, failures, until, now))
            record(db, "login", "user", status="failure", actor=actor)
            if until:
                return _locked(until, now)
            return JSONResponse({"detail": "用户名或密码错误"}, status_code=401)
        # Re-read the user row inside the write transaction to catch concurrent disable/role/password changes.
        fresh = db.execute("SELECT username, role, password_hash, disabled FROM users WHERE user_id=?", (actor,)).fetchone()
        if not fresh or fresh["disabled"] or fresh["password_hash"] != row["password_hash"]:
            record(db, "login", "user", status="failure", actor=actor)
            return JSONResponse({"detail": "用户名或密码错误"}, status_code=401)
        db.execute("DELETE FROM login_attempts WHERE bucket=?", (bucket,))
        record(db, "login", "user", actor=actor)
        return issue_token(Identity(actor, fresh["username"], fresh["role"]))


@router.get("/me")
def me():
    return current_identity().public()


@router.post("/logout")
def logout():
    identity = current_identity()
    if not identity.jti:
        raise HTTPException(400, "请使用登录令牌退出；API Key 可通过密钥管理吊销")
    with connect_db() as db:
        db.execute("DELETE FROM revoked_tokens WHERE julianday(expires_at)<=julianday('now')")
        db.execute(f"INSERT OR IGNORE INTO revoked_tokens VALUES (?,?,{TIMESTAMP})",
                   (identity.jti, datetime.fromtimestamp(identity.expires_at, timezone.utc).isoformat()))
        record(db, "logout", "user", identity.user_id)
    return {"ok": True}


@router.post("/api_keys")
def create_key(body: KeyName):
    key = "sk-sterlet-" + secrets.token_urlsafe(36)
    key_id, prefix = uuid4().hex, key[:18]
    with connect_db() as db:
        if not db.execute("SELECT 1 FROM users WHERE user_id=?", (owner_id(),)).fetchone():
            raise HTTPException(409, "请先创建账号")
        db.execute(f"""INSERT INTO api_keys(id,user_id,name,key_prefix,key_hash,created_at)
                       VALUES (?,?,?,?,?,{TIMESTAMP})""",
                   (key_id, owner_id(), body.name, prefix, digest(key)))
        record(db, "api_key_create", "api_key", key_id)
    return {"id": key_id, "key": key, "key_prefix": prefix}


@router.get("/api_keys")
def list_keys():
    with connect_db() as db:
        keys = db.execute("""SELECT id,name,key_prefix,revoked,created_at,last_used_at FROM api_keys
                             WHERE user_id=? ORDER BY created_at DESC""", (owner_id(),))
        return {"api_keys": [dict(row) for row in keys]}


@router.delete("/api_keys/{key_id}")
def revoke_key(key_id: str):
    with connect_db() as db:
        row = db.execute("SELECT user_id FROM api_keys WHERE id=?", (key_id,)).fetchone()
        if not row:
            raise HTTPException(404, "密钥不存在")
        if row[0] != owner_id():
            raise HTTPException(403, "无权管理此密钥")
        db.execute("UPDATE api_keys SET revoked=1 WHERE id=?", (key_id,))
        record(db, "api_key_revoke", "api_key", key_id)
    return {"ok": True}


@audit_router.get("/logs")
def list_audit(action: str | None = Query(None, max_length=100),
               limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0, le=2**63 - 1)):
    identity = current_identity()
    with connect_db() as db:
        rows = db.execute("""SELECT * FROM audit_logs WHERE (?='admin' OR user_id=?)
                             AND (? IS NULL OR action=?) ORDER BY id DESC LIMIT ? OFFSET ?""",
                          (identity.role, identity.user_id, action, action, limit, offset))
        return {"logs": [dict(row) for row in rows]}
