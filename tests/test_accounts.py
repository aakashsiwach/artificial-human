from __future__ import annotations

import pytest

from artificial_human.accounts import AccountError, AccountStore


def test_accounts_hash_passwords_and_keep_provider_keys_encrypted(tmp_path) -> None:
    store = AccountStore(tmp_path / "accounts.sqlite3", "encryption-secret-that-is-long-enough")
    username = store.register("test_user", "correct horse battery staple")
    assert username == "test_user"
    assert store.authenticate("TEST_USER", "correct horse battery staple") == "test_user"
    assert store.authenticate("test_user", "incorrect password") is None

    store.set_provider(
        username,
        base_url="https://api.example.com/v1",
        model="example-chat-model",
        api_key="user-private-api-key",
    )
    status = store.public_provider_status(username)
    assert status == {
        "configured": True,
        "provider": "openai-compatible",
        "base_url": "https://api.example.com/v1",
        "model": "example-chat-model",
        "api_key_saved": True,
    }
    with store._connect() as db:
        raw = db.execute(
            "SELECT provider_api_key FROM accounts WHERE username=?", (username,)
        ).fetchone()["provider_api_key"]
    assert b"user-private-api-key" not in bytes(raw)
    assert store.provider_settings(username)["api_key"] == "user-private-api-key"


def test_account_registration_validates_username_password_and_uniqueness(tmp_path) -> None:
    store = AccountStore(tmp_path / "accounts.sqlite3", "encryption-secret-that-is-long-enough")
    with pytest.raises(AccountError):
        store.register("x", "correct horse battery staple")
    with pytest.raises(ValueError):
        store.register("valid_user", "short")
    store.register("valid_user", "correct horse battery staple")
    with pytest.raises(AccountError):
        store.register("VALID_USER", "correct horse battery staple")


def test_account_supports_multiple_encrypted_providers_and_default_switching(tmp_path) -> None:
    store = AccountStore(tmp_path / "accounts.sqlite3", "encryption-secret-that-is-long-enough")
    user = store.register("multi_user", "correct horse battery staple")
    gem = store.add_provider(
        user,
        label="My Gemini",
        provider_kind="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-flash",
        api_key="gem-secret",
        make_default=True,
    )
    claude = store.add_provider(
        user,
        label="My Claude",
        provider_kind="anthropic",
        base_url="https://api.anthropic.com/v1",
        model="claude-sonnet-4-5",
        api_key="claude-secret",
        make_default=False,
    )
    listed = store.list_providers(user)
    assert len(listed) == 2
    assert listed[0]["id"] == gem["id"]
    assert listed[0]["is_default"] is True
    assert "api_key" not in listed[0]

    store.set_default_provider(user, claude["id"])
    assert store.get_provider_credentials(user)["api_key"] == "claude-secret"
    assert store.get_provider_credentials(user, gem["id"])["api_key"] == "gem-secret"

    assert store.delete_provider(user, claude["id"]) is True
    remaining = store.list_providers(user)
    assert len(remaining) == 1
    assert remaining[0]["id"] == gem["id"]
    assert remaining[0]["is_default"] is True
