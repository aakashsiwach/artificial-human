from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from artificial_human.auth import (
    create_credential_token,
    export_passkey_public_record,
    password_hash,
    read_credential_token,
    read_session_token,
    sign_payload,
    verify_password,
    verify_payload,
)
from artificial_human.api import create_app
from artificial_human.organism import ArtificialOrganism


def test_password_hash_uses_salted_pbkdf2_and_verifies() -> None:
    first = password_hash("Correct Horse Battery Staple 42")
    second = password_hash("Correct Horse Battery Staple 42")
    assert first != second
    assert first.startswith("pbkdf2_sha256$600000$")
    assert verify_password("Correct Horse Battery Staple 42", first)
    assert not verify_password("incorrect password", first)


def test_signed_session_and_passkey_credential_records_reject_tampering() -> None:
    secret = b"test-signing-secret-that-is-long-enough"
    token = sign_payload(
        {"purpose": "session", "sub": "aakash", "exp": 4_000_000_000},
        secret,
    )
    assert verify_payload(token, secret, purpose="session")["sub"] == "aakash"
    assert read_session_token(token, secret) == "aakash"
    with pytest.raises(ValueError):
        verify_payload(token + "x", secret, purpose="session")

    credential = create_credential_token(
        username="aakash",
        credential_id=b"credential-id",
        credential_public_key=b"public-key-bytes",
        sign_count=3,
        secret=secret,
    )
    decoded = read_credential_token(credential, secret=secret)
    assert decoded is not None
    assert decoded["credential_id"] == b"credential-id"
    assert decoded["credential_public_key"] == b"public-key-bytes"
    assert decoded["sign_count"] == 3
    assert decoded["username"] == "aakash"
    assert read_credential_token(credential + "x", secret=secret) is None


def configure_auth(monkeypatch: pytest.MonkeyPatch) -> str:
    password = "Correct Horse Battery Staple 42"
    monkeypatch.setenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MONITOR_ONLY", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_INTERACTIVE_MODE", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_USERNAME", "aakash")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_PASSWORD_HASH", password_hash(password))
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_SESSION_SECRET", "s" * 64)
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_ORIGIN", "https://control.example")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_WEBAUTHN_RP_ID", "control.example")
    monkeypatch.delenv("ARTIFICIAL_HUMAN_API_TOKEN", raising=False)
    return password


def test_password_login_restores_session_and_logout_revokes_browser_cookie(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    password = configure_auth(monkeypatch)
    organism = ArtificialOrganism(owner_id="auth-test-owner", brain_provider=None)
    client = TestClient(
        create_app(organism),
        base_url="https://control.example",
    )

    initial = client.get("/auth/session")
    assert initial.status_code == 200
    assert initial.json()["authenticated"] is False

    public_monitor = client.get("/monitor/overview")
    assert public_monitor.status_code == 200
    assert "owner_id" not in public_monitor.json()["organism"]

    denied = client.get("/brain/status")
    assert denied.status_code == 401

    login = client.post(
        "/auth/password",
        headers={"Origin": "https://control.example"},
        json={"username": "aakash", "password": password},
    )
    assert login.status_code == 200
    assert login.json()["authenticated"] is True
    cookie = login.headers.get("set-cookie", "")
    assert "HttpOnly" in cookie
    assert "Secure" in cookie
    assert "SameSite=strict" in cookie

    restored = client.get("/auth/session")
    assert restored.status_code == 200
    assert restored.json()["authenticated"] is True
    assert restored.json()["username"] == "aakash"

    snapshot = client.get("/brain/status")
    assert snapshot.status_code == 200

    logout = client.post(
        "/auth/logout",
        headers={"Origin": "https://control.example"},
    )
    assert logout.status_code == 200
    assert client.get("/auth/session").json()["authenticated"] is False
    assert client.get("/brain/status").status_code == 401


def test_password_login_rejects_wrong_password_and_foreign_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure_auth(monkeypatch)
    organism = ArtificialOrganism(owner_id="auth-test-owner", brain_provider=None)
    client = TestClient(create_app(organism), base_url="https://control.example")

    foreign = client.post(
        "/auth/password",
        headers={"Origin": "https://attacker.example"},
        json={"username": "aakash", "password": "anything"},
    )
    assert foreign.status_code == 403

    wrong = client.post(
        "/auth/password",
        headers={"Origin": "https://control.example"},
        json={"username": "aakash", "password": "not the right password"},
    )
    assert wrong.status_code == 401


def test_authenticated_owner_can_generate_a_passkey_registration_challenge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    password = configure_auth(monkeypatch)
    organism = ArtificialOrganism(owner_id="auth-test-owner", brain_provider=None)
    client = TestClient(create_app(organism), base_url="https://control.example")
    login = client.post(
        "/auth/password",
        headers={"Origin": "https://control.example"},
        json={"username": "aakash", "password": password},
    )
    assert login.status_code == 200

    options = client.post(
        "/auth/passkey/register/options",
        headers={"Origin": "https://control.example"},
    )
    assert options.status_code == 200
    payload = options.json()
    assert payload["rp"]["id"] == "control.example"
    assert payload["user"]["name"] == "aakash"
    assert payload["authenticatorSelection"]["userVerification"] == "required"
    assert payload["authenticatorSelection"]["residentKey"] == "required"
    assert options.headers.get("set-cookie", "").find("artificial_human_webauthn=") >= 0


def test_public_control_room_requires_cookie_or_legacy_bearer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure_auth(monkeypatch)
    monkeypatch.setenv("ARTIFICIAL_HUMAN_API_TOKEN", "legacy-private-token")
    organism = ArtificialOrganism(owner_id="auth-test-owner", brain_provider=None)
    client = TestClient(create_app(organism), base_url="https://control.example")

    missing = client.get("/brain/status")
    assert missing.status_code == 401

    legacy = client.get(
        "/brain/status",
        headers={"Authorization": "Bearer legacy-private-token"},
    )
    assert legacy.status_code == 200


def test_capability_registry_is_public_read_only_and_identity_enrollment_requires_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    password = configure_auth(monkeypatch)
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MONITOR_ONLY", "true")
    client = TestClient(create_app(ArtificialOrganism(owner_id="cap-owner", brain_provider=None)),
                        base_url="https://control.example")
    response = client.get("/organism/capabilities")
    assert response.status_code == 200
    body = response.json()
    assert body["persistence"]["mode"] == "volatile"
    assert set(body["claims"].values()) == {False}

    assert client.get("/identity/enrollment").status_code == 401
    login = client.post("/auth/password", headers={"Origin": "https://control.example"},
                        json={"username": "aakash", "password": password})
    assert login.status_code == 200
    assert client.get("/identity/enrollment").status_code == 200


def test_owner_public_passkey_persists_across_browsers_and_proposes_constitution_pr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from artificial_human.identity.constitution import is_identity_question

    assert is_identity_question("who is your owner?")
    assert is_identity_question("do you know your father?")

    password = configure_auth(monkeypatch)
    public_record = export_passkey_public_record(
        username="aakash",
        credential_id=b"hardware-cred-id-01",
        credential_public_key=b"\xa5\x01\x02\x03&\x20\x01",
        sign_count=0,
        label="Aakash Windows Hello Face",
    )
    monkeypatch.setenv("ARTIFICIAL_HUMAN_OWNER_PASSKEY_JSON", json.dumps(public_record))
    organism = ArtificialOrganism(owner_id="aakash", brain_provider=None)
    client = TestClient(create_app(organism), base_url="https://control.example")

    session_info = client.get("/auth/session").json()
    assert session_info["authenticated"] is False
    assert session_info["passkey_registered"] is True
    assert session_info["passkey_persisted"] is True
    assert session_info["constitution"]["owner_name"] == "Aakash Siwach"

    # Fresh browser without PASSKEY_COOKIE still receives WebAuthn challenge from saved public key.
    options = client.post("/auth/passkey/options", headers={"Origin": "https://control.example"})
    assert options.status_code == 200
    assert options.json()["allowCredentials"][0]["id"] == public_record["credential_id"]

    # Export and stage PR requires authenticated owner.
    assert client.get("/auth/passkey/public").status_code == 401
    login = client.post(
        "/auth/password",
        headers={"Origin": "https://control.example"},
        json={"username": "aakash", "password": password},
    )
    assert login.status_code == 200

    exported = client.get("/auth/passkey/public").json()
    assert exported["configured"] is True
    assert exported["public_record"]["username"] == "aakash"
    assert client.get("/identity/constitution").json()["owner_name"] == "Aakash Siwach"

    staged = client.post(
        "/identity/constitution/propose-pr",
        headers={"Origin": "https://control.example"},
    )
    assert staged.status_code == 201
    body = staged.json()
    assert body["created"] is True
    assert "src/artificial_human/identity/constitution.py" in body["proposal"]["file_paths"]
    assert "OWNER_PASSKEY_CREDENTIAL" in body["proposal"]["diff"]
