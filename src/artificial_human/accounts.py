from __future__ import annotations

import hashlib
import re
import sqlite3
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from artificial_human.auth import password_hash, verify_password
from artificial_human.brain.providers.openai_compatible import ProviderSettings


_USERNAME = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")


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

    def provider_settings(self, username: str) -> dict[str, Any] | None:
        name = username.strip()
        with self._connect() as db:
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
        settings = self.provider_settings(username)
        if settings is None:
            return {"configured": False, "provider": None, "model": None, "api_key_saved": False}
        return {
            "configured": True,
            "provider": "openai-compatible",
            "base_url": settings["base_url"],
            "model": settings["model"],
            "api_key_saved": True,
        }
