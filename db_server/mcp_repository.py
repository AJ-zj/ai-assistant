"""SQLite registry and cached tool discovery for MCP server configurations."""

import json
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from .base import TIMESTAMP, connect_db


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _server(row) -> dict | None:
    if row is None:
        return None
    result = dict(row)
    for field in ("args", "env", "tools"):
        result[field] = json.loads(result.pop(f"{field}_json"))
    result["enabled"] = bool(result["enabled"])
    return result


def _get(db, name: str) -> dict | None:
    return _server(db.execute("SELECT * FROM mcp_servers WHERE name = ?", (name,)).fetchone())


def get_server(name: str) -> dict | None:
    with connect_db() as db:
        return _get(db, name)


def list_servers(*, enabled_only: bool = False) -> list[dict]:
    query = "SELECT * FROM mcp_servers WHERE enabled = 1" if enabled_only else "SELECT * FROM mcp_servers"
    with connect_db() as db:
        return [_server(row) for row in db.execute(query + " ORDER BY name")]


def redact_secrets(value, env: dict[str, str]):
    """Remove known environment values from protocol errors and public details."""
    secrets = sorted({secret for secret in env.values() if secret}, key=len, reverse=True)

    def redact(item):
        if isinstance(item, str):
            for secret in secrets:
                item = item.replace(secret, "***")
            return item
        if isinstance(item, list):
            return [redact(entry) for entry in item]
        if isinstance(item, dict):
            return {redact(key): redact(entry) for key, entry in item.items()}
        return item

    return redact(value)


def public_server(server: dict) -> dict:
    result = {key: value for key, value in server.items() if key not in {"env", "config_version"}}
    if result["url"]:
        url = urlsplit(result["url"])
        result["url"] = urlunsplit((url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", ""))
    for field in ("command", "args", "url", "tools", "last_error"):
        result[field] = redact_secrets(result[field], server["env"])
    result["env"] = {key: "***" for key in server["env"]}
    return result


def save_server(config: dict) -> dict:
    name = config["name"]
    with connect_db() as db:
        db.execute("BEGIN IMMEDIATE")
        current = _get(db, name)
        if current is not None and all(current[key] == config[key] for key in (
            "transport", "command", "args", "env", "url"
        )):
            return _set_policy(db, name, config["enabled"], config["approval_policy"])
        db.execute(
            f"""INSERT INTO mcp_servers
                (name, transport, command, args_json, env_json, url, enabled, approval_policy, config_version)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET transport = excluded.transport, command = excluded.command,
                args_json = excluded.args_json, env_json = excluded.env_json, url = excluded.url,
                enabled = excluded.enabled, approval_policy = excluded.approval_policy,
                config_version = excluded.config_version, status = 'unverified',
                last_error = NULL, tools_json = '[]', last_synced_at = NULL, updated_at = {TIMESTAMP}""",
            (name, config["transport"], config["command"], _json(config["args"]), _json(config["env"]),
             config["url"], config["enabled"], config["approval_policy"], uuid4().hex),
        )
        return _get(db, name)


def _set_policy(db, name: str, enabled: bool | None, approval_policy: str | None) -> dict | None:
    row = db.execute(
        f"""UPDATE mcp_servers SET enabled = COALESCE(?, enabled), approval_policy = COALESCE(?, approval_policy),
            updated_at = {TIMESTAMP} WHERE name = ? RETURNING *""",
        (enabled, approval_policy, name),
    ).fetchone()
    return _server(row)


def set_policy(name: str, enabled: bool | None = None, approval_policy: str | None = None) -> dict | None:
    with connect_db() as db:
        return _set_policy(db, name, enabled, approval_policy)


def save_sync_result(server: dict, *, tools: list[dict] | None = None, error: str | None = None) -> dict | None:
    with connect_db() as db:
        # A connection may finish after an edit or deletion. Its old tools cannot replace the new config.
        row = db.execute(
            f"""UPDATE mcp_servers SET status = ?, last_error = ?,
                tools_json = COALESCE(?, tools_json),
                last_synced_at = CASE WHEN ? THEN {TIMESTAMP} ELSE last_synced_at END,
                updated_at = {TIMESTAMP} WHERE name = ? AND config_version = ? RETURNING *""",
            ("ready" if error is None else "error", error, _json(tools) if tools is not None else None,
             tools is not None, server["name"], server["config_version"]),
        ).fetchone()
        return _server(row)


def delete_server(name: str) -> bool:
    with connect_db() as db:
        return db.execute("DELETE FROM mcp_servers WHERE name = ?", (name,)).rowcount > 0
