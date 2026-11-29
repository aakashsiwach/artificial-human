from __future__ import annotations

import hashlib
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
