from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any
from uuid import uuid4

from cryptography.fernet import Fernet, InvalidToken

from artificial_human.auth import password_hash, verify_password
from artificial_human.brain.providers.openai_compatible import ProviderSettings


_USERNAME = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")
MAX_PROVIDERS_PER_USER = 12


class AccountError(ValueError):
    """Account input or credential error safe to show to the caller."""


class AccountStore:
    """SQLite-backed accounts and encrypted per-user model credentials."""

    def __init__(self, path: str | Path, encryption_secret: str) -> None:
        if len(encryption_secret) < 32:
            raise ValueError("Account encryption secret must contain at least 32 characters.")
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(encryption_secret.encode("utf-8")).digest()
        import base64
        self._cipher = Fernet(base64.urlsafe_b64encode(key))
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS accounts (
                    username TEXT PRIMARY KEY COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    provider_base_url TEXT,
                    provider_model TEXT,
                    provider_api_key BLOB
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS user_providers (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL COLLATE NOCASE,
                    label TEXT NOT NULL,
                    provider_kind TEXT NOT NULL,
                    base_url TEXT NOT NULL,
                    model TEXT NOT NULL,
                    api_key BLOB NOT NULL,
                    is_default INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS user_integrations (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL COLLATE NOCASE,
                    platform TEXT NOT NULL,
                    account_login TEXT NOT NULL,
                    workspace_slug TEXT NOT NULL DEFAULT '',
                    auth_type TEXT NOT NULL DEFAULT 'oauth',
                    access_token BLOB NOT NULL,
                    refresh_token BLOB,
                    scopes_json TEXT NOT NULL,
                    allowed_repos_json TEXT NOT NULL,
                    write_enabled INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS user_audit_logs (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL COLLATE NOCASE,
                    action TEXT NOT NULL,
                    platform TEXT NOT NULL DEFAULT '',
                    repository TEXT NOT NULL DEFAULT '',
                    detail TEXT NOT NULL DEFAULT '',
                    outcome TEXT NOT NULL DEFAULT 'ok',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def normalize_username(username: str) -> str:
        value = username.strip()
        if not _USERNAME.fullmatch(value):
            raise AccountError("Username must be 3–32 characters using letters, numbers, dot, dash or underscore.")
        return value

    def register(self, username: str, password: str) -> str:
        name = self.normalize_username(username)
        if len(password) < 12 or len(password) > 256:
            raise AccountError("Password must contain at least 12 characters.")
        encoded = password_hash(password)
        try:
            with self._connect() as db:
                db.execute(
                    "INSERT INTO accounts (username, password_hash) VALUES (?, ?)",
                    (name, encoded),
                )
        except sqlite3.IntegrityError as error:
            raise AccountError("That username is already registered.") from error
        return name

    def is_registered(self, username: str) -> bool:
        name = username.strip()
        if not name:
            return False
        with self._connect() as db:
            return db.execute("SELECT 1 FROM accounts WHERE username=? COLLATE NOCASE", (name,)).fetchone() is not None

    def authenticate(self, username: str, password: str) -> str | None:
        name = username.strip()
        with self._connect() as db:
            row = db.execute(
                "SELECT username, password_hash FROM accounts WHERE username = ? COLLATE NOCASE",
                (name,),
            ).fetchone()
        if row is None or not verify_password(password, str(row["password_hash"])):
            return None
        return str(row["username"])

    def set_provider(
        self, username: str, *, base_url: str, model: str, api_key: str
    ) -> None:
        name = username.strip()
        base = base_url.strip().rstrip("/")
        selected_model = model.strip()
        if not selected_model or len(selected_model) > 200:
            raise AccountError("Model name is required (maximum 200 characters).")
        if not api_key or len(api_key) > 4096:
            raise AccountError("A valid provider API key is required.")
        try:
            ProviderSettings(
                base_url=base,
                model=selected_model,
                api_key=api_key,
                allow_private_network=False,
            )
        except ValueError as error:
            raise AccountError(str(error)) from error
        encrypted = self._cipher.encrypt(api_key.encode("utf-8"))
        with self._connect() as db:
            cursor = db.execute(
                """UPDATE accounts SET provider_base_url=?, provider_model=?, provider_api_key=?
                   WHERE username=? COLLATE NOCASE""",
                (base, selected_model, encrypted, name),
            )
            if cursor.rowcount != 1:
                raise AccountError("Account not found.")
            db.execute(
                "UPDATE user_providers SET is_default=0 WHERE username=? COLLATE NOCASE",
                (name,),
            )
            db.execute(
                """INSERT INTO user_providers
                   (id, username, label, provider_kind, base_url, model, api_key, is_default)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 1)""",
                (str(uuid4()), name, selected_model[:80], "openai_compatible", base, selected_model, encrypted),
            )

    def list_providers(self, username: str) -> list[dict[str, Any]]:
        name = username.strip()
        if not name:
            return []
        with self._connect() as db:
            rows = db.execute(
                """SELECT id, label, provider_kind, base_url, model, is_default
                   FROM user_providers
                   WHERE username=? COLLATE NOCASE
                   ORDER BY is_default DESC, created_at ASC""",
                (name,),
            ).fetchall()
            if rows:
                return [
                    {
                        "id": str(row["id"]),
                        "label": str(row["label"]),
                        "provider_kind": str(row["provider_kind"]),
                        "base_url": str(row["base_url"]),
                        "model": str(row["model"]),
                        "configured": True,
                        "api_key_saved": True,
                        "is_default": bool(row["is_default"]),
                        "source": "account",
                        "removable": True,
                    }
                    for row in rows
                ]
            legacy = db.execute(
                """SELECT provider_base_url, provider_model, provider_api_key
                   FROM accounts WHERE username=? COLLATE NOCASE""",
                (name,),
            ).fetchone()
        if legacy and legacy["provider_base_url"] and legacy["provider_model"] and legacy["provider_api_key"]:
            return [{
                "id": "legacy-default",
                "label": str(legacy["provider_model"])[:80],
                "provider_kind": "openai_compatible",
                "base_url": str(legacy["provider_base_url"]),
                "model": str(legacy["provider_model"]),
                "configured": True,
                "api_key_saved": True,
                "is_default": True,
                "source": "account",
                "removable": False,
            }]
        return []

    def add_provider(
        self,
        username: str,
        *,
        label: str,
        provider_kind: str,
        base_url: str,
        model: str,
        api_key: str,
        make_default: bool = True,
        allow_private_network: bool = False,
    ) -> dict[str, Any]:
        name = username.strip()
        if not name:
            raise AccountError("A valid username is required.")
        base = base_url.strip().rstrip("/")
        selected_model = model.strip()
        selected_label = (label.strip() or selected_model)[:80]
        if not selected_model or len(selected_model) > 200:
            raise AccountError("Model name is required (maximum 200 characters).")
        if len(api_key) > 4096:
            raise AccountError("Provider API key exceeds maximum length.")
        try:
            validated = ProviderSettings(
                base_url=base,
                model=selected_model,
                api_key=api_key,
                provider_kind=provider_kind,
                allow_private_network=allow_private_network,
            )
        except ValueError as error:
            raise AccountError(str(error)) from error
        if not validated.configured:
            raise AccountError("A valid provider API key is required for remote endpoints.")
        encrypted = self._cipher.encrypt(api_key.encode("utf-8"))
        provider_id = str(uuid4())
        with self._connect() as db:
            existing_count = db.execute(
                "SELECT COUNT(*) AS cnt FROM user_providers WHERE username=? COLLATE NOCASE",
                (name,),
            ).fetchone()["cnt"]
            if existing_count >= MAX_PROVIDERS_PER_USER:
                raise AccountError(f"Maximum of {MAX_PROVIDERS_PER_USER} connected providers reached.")
            should_default = bool(make_default or existing_count == 0)
            if should_default:
                db.execute(
                    "UPDATE user_providers SET is_default=0 WHERE username=? COLLATE NOCASE",
                    (name,),
                )
            db.execute(
                """INSERT INTO user_providers
                   (id, username, label, provider_kind, base_url, model, api_key, is_default)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    provider_id,
                    name,
                    selected_label,
                    provider_kind,
                    base,
                    selected_model,
                    encrypted,
                    1 if should_default else 0,
                ),
            )
        return {
            "id": provider_id,
            "label": selected_label,
            "provider_kind": provider_kind,
            "base_url": base,
            "model": selected_model,
            "configured": True,
            "api_key_saved": bool(api_key),
            "is_default": should_default,
            "source": "account",
            "removable": True,
        }

    def set_default_provider(self, username: str, provider_id: str) -> dict[str, Any]:
        name = username.strip()
        with self._connect() as db:
            row = db.execute(
                "SELECT id FROM user_providers WHERE username=? COLLATE NOCASE AND id=?",
                (name, provider_id),
            ).fetchone()
            if row is None:
                raise AccountError("Provider connection not found.")
            db.execute(
                "UPDATE user_providers SET is_default=0 WHERE username=? COLLATE NOCASE",
                (name,),
            )
            db.execute(
                "UPDATE user_providers SET is_default=1 WHERE username=? COLLATE NOCASE AND id=?",
                (name, provider_id),
            )
        for item in self.list_providers(name):
            if item["id"] == provider_id:
                return item
        raise AccountError("Provider connection not found.")

    def delete_provider(self, username: str, provider_id: str) -> bool:
        name = username.strip()
        with self._connect() as db:
            row = db.execute(
                "SELECT is_default FROM user_providers WHERE username=? COLLATE NOCASE AND id=?",
                (name, provider_id),
            ).fetchone()
            if row is None:
                return False
            was_default = bool(row["is_default"])
            db.execute(
                "DELETE FROM user_providers WHERE username=? COLLATE NOCASE AND id=?",
                (name, provider_id),
            )
            if was_default:
                replacement = db.execute(
                    """SELECT id FROM user_providers
                       WHERE username=? COLLATE NOCASE
                       ORDER BY created_at DESC LIMIT 1""",
                    (name,),
                ).fetchone()
                if replacement is not None:
                    db.execute(
                        "UPDATE user_providers SET is_default=1 WHERE id=?",
                        (str(replacement["id"]),),
                    )
        return True

    def get_provider_credentials(
        self, username: str, provider_id: str | None = None
    ) -> dict[str, Any] | None:
        name = username.strip()
        if not name:
            return None
        with self._connect() as db:
            if provider_id:
                row = db.execute(
                    """SELECT id, label, provider_kind, base_url, model, api_key
                       FROM user_providers
                       WHERE username=? COLLATE NOCASE AND id=?""",
                    (name, provider_id),
                ).fetchone()
            else:
                row = db.execute(
                    """SELECT id, label, provider_kind, base_url, model, api_key
                       FROM user_providers
                       WHERE username=? COLLATE NOCASE
                       ORDER BY is_default DESC, created_at ASC LIMIT 1""",
                    (name,),
                ).fetchone()
        if row is not None:
            try:
                api_key = self._cipher.decrypt(bytes(row["api_key"])).decode("utf-8")
            except (InvalidToken, ValueError) as error:
                raise AccountError("Stored provider credentials cannot be decrypted.") from error
            return {
                "id": str(row["id"]),
                "label": str(row["label"]),
                "provider_kind": str(row["provider_kind"]),
                "base_url": str(row["base_url"]),
                "model": str(row["model"]),
                "api_key": api_key,
            }
        if provider_id and provider_id != "legacy-default":
            return None
        legacy = self.provider_settings(name)
        if legacy is None:
            return None
        return {
            "id": "legacy-default",
            "label": str(legacy["model"])[:80],
            "provider_kind": "openai_compatible",
            **legacy,
        }

    def provider_settings(self, username: str) -> dict[str, Any] | None:
        name = username.strip()
        with self._connect() as db:
            row = db.execute(
                """SELECT provider_kind, base_url, model, api_key
                   FROM user_providers
                   WHERE username=? COLLATE NOCASE
                   ORDER BY is_default DESC, created_at ASC LIMIT 1""",
                (name,),
            ).fetchone()
            if row is not None:
                try:
                    api_key = self._cipher.decrypt(bytes(row["api_key"])).decode("utf-8")
                except (InvalidToken, ValueError) as error:
                    raise AccountError("Stored provider credentials cannot be decrypted.") from error
                return {
                    "provider_kind": str(row["provider_kind"]),
                    "base_url": str(row["base_url"]),
                    "model": str(row["model"]),
                    "api_key": api_key,
                }
            row = db.execute(
                """SELECT provider_base_url, provider_model, provider_api_key
                   FROM accounts WHERE username=? COLLATE NOCASE""",
                (name,),
            ).fetchone()
        if row is None or not row["provider_base_url"] or not row["provider_model"] or not row["provider_api_key"]:
            return None
        try:
            api_key = self._cipher.decrypt(bytes(row["provider_api_key"])).decode("utf-8")
        except (InvalidToken, ValueError) as error:
            raise AccountError("Stored provider credentials cannot be decrypted.") from error
        return {
            "base_url": str(row["provider_base_url"]),
            "model": str(row["provider_model"]),
            "api_key": api_key,
        }

    def public_provider_status(self, username: str) -> dict[str, Any]:
        providers = self.list_providers(username)
        if not providers:
            return {"configured": False, "provider": None, "model": None, "api_key_saved": False}
        active = next((item for item in providers if item["is_default"]), providers[0])
        kind = active["provider_kind"]
        return {
            "configured": True,
            "provider": "openai-compatible" if kind == "openai_compatible" else kind,
            "base_url": active["base_url"],
            "model": active["model"],
            "api_key_saved": active["api_key_saved"],
        }

    # ------------------------------------------------- user GitHub / Bitbucket integrations & audit

    def connect_integration(
        self,
        username: str,
        *,
        platform: str,
        account_login: str,
        access_token: str,
        workspace_slug: str = "",
        auth_type: str = "oauth",
        refresh_token: str = "",
        scopes: tuple[str, ...] | list[str] = (),
        allowed_repos: tuple[str, ...] | list[str] = (),
        write_enabled: bool = False,
    ) -> dict[str, Any]:
        name = username.strip()
        plat = platform.strip().lower()
        if not name or plat not in {"github", "bitbucket"}:
            raise AccountError("Platform must be 'github' or 'bitbucket' for an authenticated user.")
        if not account_login.strip() or not access_token.strip():
            raise AccountError("account_login and access_token are required.")
        clean_scopes = sorted({s.strip() for s in scopes if s.strip()})
        clean_repos = sorted({r.strip() for r in allowed_repos if r.strip()})
        enc_access = self._cipher.encrypt(access_token.strip().encode("utf-8"))
        enc_refresh = (
            self._cipher.encrypt(refresh_token.strip().encode("utf-8"))
            if refresh_token.strip()
            else None
        )
        integration_id = str(uuid4())
        with self._connect() as db:
            cnt = db.execute(
                "SELECT COUNT(*) AS cnt FROM user_integrations WHERE username=? COLLATE NOCASE",
                (name,),
            ).fetchone()["cnt"]
            if cnt >= 12:
                raise AccountError("Maximum of 12 developer integrations reached.")
            db.execute(
                """INSERT INTO user_integrations
                   (id, username, platform, account_login, workspace_slug, auth_type,
                    access_token, refresh_token, scopes_json, allowed_repos_json, write_enabled)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    integration_id,
                    name,
                    plat,
                    account_login.strip()[:120],
                    workspace_slug.strip()[:120],
                    auth_type.strip()[:40] or "oauth",
                    enc_access,
                    enc_refresh,
                    json.dumps(clean_scopes),
                    json.dumps(clean_repos),
                    1 if write_enabled else 0,
                ),
            )
        self.record_audit(
            name,
            action="connect_integration",
            platform=plat,
            repository=",".join(clean_repos[:3]),
            detail=f"Connected {plat} account '{account_login.strip()}' (write={bool(write_enabled)}).",
        )
        return {
            "id": integration_id,
            "platform": plat,
            "account_login": account_login.strip()[:120],
            "workspace_slug": workspace_slug.strip()[:120],
            "auth_type": auth_type.strip()[:40] or "oauth",
            "scopes": clean_scopes,
            "allowed_repos": clean_repos,
            "write_enabled": bool(write_enabled),
            "token_saved": True,
        }

    def list_integrations(self, username: str) -> list[dict[str, Any]]:
        name = username.strip()
        if not name:
            return []
        with self._connect() as db:
            rows = db.execute(
                """SELECT id, platform, account_login, workspace_slug, auth_type,
                          scopes_json, allowed_repos_json, write_enabled, created_at
                   FROM user_integrations
                   WHERE username=? COLLATE NOCASE
                   ORDER BY created_at ASC""",
                (name,),
            ).fetchall()
        return [
            {
                "id": str(r["id"]),
                "platform": str(r["platform"]),
                "account_login": str(r["account_login"]),
                "workspace_slug": str(r["workspace_slug"]),
                "auth_type": str(r["auth_type"]),
                "scopes": json.loads(str(r["scopes_json"])),
                "allowed_repos": json.loads(str(r["allowed_repos_json"])),
                "write_enabled": bool(r["write_enabled"]),
                "token_saved": True,
            }
            for r in rows
        ]

    def get_integration_credentials(self, username: str, integration_id: str) -> dict[str, Any] | None:
        name = username.strip()
        with self._connect() as db:
            row = db.execute(
                """SELECT id, platform, account_login, workspace_slug, auth_type,
                          access_token, refresh_token, scopes_json, allowed_repos_json, write_enabled
                   FROM user_integrations
                   WHERE id=? AND username=? COLLATE NOCASE""",
                (integration_id, name),
            ).fetchone()
        if row is None:
            return None
        try:
            token = self._cipher.decrypt(bytes(row["access_token"])).decode("utf-8")
            refresh = (
                self._cipher.decrypt(bytes(row["refresh_token"])).decode("utf-8")
                if row["refresh_token"]
                else None
            )
        except (InvalidToken, ValueError) as exc:
            raise AccountError("Stored integration credentials cannot be decrypted.") from exc
        return {
            "id": str(row["id"]),
            "platform": str(row["platform"]),
            "account_login": str(row["account_login"]),
            "workspace_slug": str(row["workspace_slug"]),
            "auth_type": str(row["auth_type"]),
            "access_token": token,
            "refresh_token": refresh,
            "scopes": json.loads(str(row["scopes_json"])),
            "allowed_repos": json.loads(str(row["allowed_repos_json"])),
            "write_enabled": bool(row["write_enabled"]),
        }

    def update_integration_permissions(
        self,
        username: str,
        integration_id: str,
        *,
        allowed_repos: list[str] | None = None,
        write_enabled: bool | None = None,
        scopes: list[str] | None = None,
    ) -> dict[str, Any]:
        name = username.strip()
        current = self.get_integration_credentials(name, integration_id)
        if current is None:
            raise AccountError("Integration connection not found.")
        next_repos = sorted({r.strip() for r in allowed_repos if r.strip()}) if allowed_repos is not None else current["allowed_repos"]
        next_scopes = sorted({s.strip() for s in scopes if s.strip()}) if scopes is not None else current["scopes"]
        next_write = current["write_enabled"] if write_enabled is None else bool(write_enabled)
        with self._connect() as db:
            db.execute(
                """UPDATE user_integrations
                   SET scopes_json=?, allowed_repos_json=?, write_enabled=?, updated_at=CURRENT_TIMESTAMP
                   WHERE id=? AND username=? COLLATE NOCASE""",
                (json.dumps(next_scopes), json.dumps(next_repos), 1 if next_write else 0, integration_id, name),
            )
        self.record_audit(
            name,
            action="update_integration_permissions",
            platform=current["platform"],
            repository=",".join(next_repos[:3]),
            detail=f"Updated permissions (write={next_write}, repos={len(next_repos)}).",
        )
        return {
            "id": integration_id,
            "platform": current["platform"],
            "account_login": current["account_login"],
            "workspace_slug": current["workspace_slug"],
            "auth_type": current["auth_type"],
            "scopes": next_scopes,
            "allowed_repos": next_repos,
            "write_enabled": next_write,
            "token_saved": True,
        }

    def disconnect_integration(self, username: str, integration_id: str) -> None:
        name = username.strip()
        existing = self.get_integration_credentials(name, integration_id)
        with self._connect() as db:
            cur = db.execute(
                "DELETE FROM user_integrations WHERE id=? AND username=? COLLATE NOCASE",
                (integration_id, name),
            )
            if cur.rowcount == 0:
                raise AccountError("Integration connection not found.")
        if existing:
            self.record_audit(
                name,
                action="disconnect_integration",
                platform=existing["platform"],
                detail=f"Disconnected {existing['platform']} account '{existing['account_login']}'.",
            )

    def record_audit(
        self,
        username: str,
        *,
        action: str,
        platform: str = "",
        repository: str = "",
        detail: str = "",
        outcome: str = "ok",
    ) -> None:
        name = username.strip()
        if not name:
            return
        with self._connect() as db:
            db.execute(
                """INSERT INTO user_audit_logs
                   (id, username, action, platform, repository, detail, outcome)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(uuid4()),
                    name,
                    action[:80],
                    platform[:40],
                    repository[:200],
                    detail[:500],
                    outcome[:40],
                ),
            )

    def list_audit_logs(self, username: str, *, limit: int = 50) -> list[dict[str, Any]]:
        name = username.strip()
        if not name:
            return []
        with self._connect() as db:
            rows = db.execute(
                """SELECT id, action, platform, repository, detail, outcome, created_at
                   FROM user_audit_logs
                   WHERE username=? COLLATE NOCASE
                   ORDER BY created_at DESC LIMIT ?""",
                (name, min(200, max(1, limit))),
            ).fetchall()
        return [
            {
                "id": str(r["id"]),
                "action": str(r["action"]),
                "platform": str(r["platform"]),
                "repository": str(r["repository"]),
                "detail": str(r["detail"]),
                "outcome": str(r["outcome"]),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]
