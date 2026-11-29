from __future__ import annotations

from fastapi.testclient import TestClient

from artificial_human.auth import password_hash
from artificial_human.api import create_app
from artificial_human.organism import ArtificialOrganism


def configure_public_accounts(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MONITOR_ONLY", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_INTERACTIVE_MODE", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_USERNAME", "creator")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_PASSWORD_HASH", password_hash("owner password is long enough"))
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_SESSION_SECRET", "s" * 64)
    monkeypatch.setenv("ARTIFICIAL_HUMAN_ACCOUNT_ENCRYPTION_KEY", "k" * 64)
    monkeypatch.setenv("ARTIFICIAL_HUMAN_ACCOUNT_DB_PATH", str(tmp_path / "accounts.sqlite3"))
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_ORIGIN", "https://control.example")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_WEBAUTHN_RP_ID", "control.example")
    monkeypatch.delenv("ARTIFICIAL_HUMAN_API_TOKEN", raising=False)


def test_public_neural_telemetry_and_signup_are_available_without_owner_login(monkeypatch, tmp_path) -> None:
    configure_public_accounts(monkeypatch, tmp_path)
    client = TestClient(create_app(ArtificialOrganism(owner_id="creator", brain_provider=None)),
                        base_url="https://control.example")

    assert client.get("/monitor/neural").status_code == 200
    assert client.get("/monitor/overview").status_code == 200

    signup = client.post("/accounts/register", headers={"Origin": "https://control.example"},
                         json={"username": "new_user", "password": "a long enough user password"})
    assert signup.status_code == 201
    assert signup.json()["username"] == "new_user"
    assert client.get("/auth/session").json()["authenticated"] is True
    assert client.get("/settings/provider").json()["configured"] is False
    assert client.get("/memories").status_code == 403


def test_each_registered_user_has_an_isolated_workspace_and_provider_settings(monkeypatch, tmp_path) -> None:
    configure_public_accounts(monkeypatch, tmp_path)
    app = create_app(ArtificialOrganism(owner_id="creator", brain_provider=None))
    first = TestClient(app, base_url="https://control.example")
    second = TestClient(app, base_url="https://control.example")

    for client, username in ((first, "user_one"), (second, "user_two")):
        response = client.post("/accounts/register", headers={"Origin": "https://control.example"},
                               json={"username": username, "password": "a long enough user password"})
        assert response.status_code == 201

    saved = first.put("/settings/provider", headers={"Origin": "https://control.example"},
                      json={"base_url": "https://api.example.com/v1", "model": "chat-model",
                            "api_key": "user-one-secret"})
    assert saved.status_code == 200
    assert first.get("/settings/provider").json()["api_key_saved"] is True
    assert second.get("/settings/provider").json()["configured"] is False

    assert first.get("/brain/status").json()["configured"] is True
    assert second.get("/brain/status").json()["configured"] is False
    assert second.get("/memories").status_code == 403


def test_account_login_rejects_invalid_password_and_owner_name_is_reserved(monkeypatch, tmp_path) -> None:
    configure_public_accounts(monkeypatch, tmp_path)
    client = TestClient(create_app(ArtificialOrganism(owner_id="creator", brain_provider=None)),
                        base_url="https://control.example")
    reserved = client.post("/accounts/register", json={
        "username": "creator", "password": "a long enough user password"
    })
    assert reserved.status_code == 400
    client.post("/accounts/register", json={
        "username": "member", "password": "a long enough user password"
    })
    client.post("/auth/logout")
    wrong = client.post("/accounts/login", json={
        "username": "member", "password": "not the right password"
    })
    assert wrong.status_code == 401


def test_registered_users_cannot_use_owner_env_key_or_private_ssrf_urls(monkeypatch, tmp_path) -> None:
    configure_public_accounts(monkeypatch, tmp_path)
    monkeypatch.setenv("ARTIFICIAL_HUMAN_LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_LLM_MODEL", "owner-model")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_LLM_API_KEY", "owner-secret-key")
    client = TestClient(create_app(ArtificialOrganism(owner_id="creator")), base_url="https://control.example")

    reg = client.post("/accounts/register", headers={"Origin": "https://control.example"},
                      json={"username": "external_user", "password": "a long enough user password"})
    assert reg.status_code == 201

    assert client.get("/brain/status").json()["configured"] is False
    denied = client.post("/brain/respond", headers={"Origin": "https://control.example"},
                         json={"message": "hello"})
    assert denied.status_code == 503

    for bad_url in (
        "http://api.example.com/v1",
        "https://localhost/v1",
        "https://127.0.0.1:8080/v1",
        "https://169.254.169.254/latest",
        "https://10.0.0.5/v1",
    ):
        resp = client.put("/settings/provider", headers={"Origin": "https://control.example"},
                          json={"base_url": bad_url, "model": "gpt-4o-mini", "api_key": "k"})
        assert resp.status_code == 400
