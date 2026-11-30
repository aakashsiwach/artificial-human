"""Acceptance tests for Personal Identity and Relationship Memory — P0."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from artificial_human.api import create_app
from artificial_human.auth import password_hash
from artificial_human.brain.providers.base import ChatMessage, Generation
from artificial_human.organism import ArtificialOrganism


class CapturingStubProvider:
    def __init__(self) -> None:
        self.last_messages: list[ChatMessage] = []

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Generation:
        self.last_messages = messages
        return Generation(
            content="Grounded reply with personal continuity.",
            model="stub-personal-memory-model",
        )


def _configure_public_multiuser(monkeypatch: Any, tmp_path: Any) -> None:
    monkeypatch.setenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MONITOR_ONLY", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_INTERACTIVE_MODE", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_USERNAME", "creator")
    monkeypatch.setenv(
        "ARTIFICIAL_HUMAN_AUTH_PASSWORD_HASH",
        password_hash("owner password that is long enough"),
    )
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_SESSION_SECRET", "s" * 64)
    monkeypatch.setenv("ARTIFICIAL_HUMAN_ACCOUNT_ENCRYPTION_KEY", "k" * 64)
    monkeypatch.setenv("ARTIFICIAL_HUMAN_ACCOUNT_DB_PATH", str(tmp_path / "accounts.sqlite3"))
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_ORIGIN", "https://control.example")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_WEBAUTHN_RP_ID", "control.example")
    monkeypatch.delenv("ARTIFICIAL_HUMAN_API_TOKEN", raising=False)


def test_default_organism_personal_memory_remains_ram_only(tmp_path) -> None:
    organism = ArtificialOrganism()
    assert organism.personal_memory.persistent is False
    grant = organism.personal_memory.grant_consent("local-owner", note="RAM test")
    rec = organism.personal_memory.store_memory(
        "local-owner",
        category="identity",
        content="Owner name is Aakash Siwach.",
        consent_id=grant.consent_id,
    )
    assert rec.category == "identity"
    assert list(tmp_path.iterdir()) == []


def test_day1_to_day3_continuity_survives_cold_restart_with_llm_disabled(tmp_path) -> None:
    personal_db = tmp_path / "personal_identity.sqlite3"

    # Day 1: creator introduces self and project under explicit consent.
    day1_provider = CapturingStubProvider()
    day1_organism = ArtificialOrganism(
        owner_id="aakash",
        brain_provider=day1_provider,
        personal_memory_path=personal_db,
    )
    day1_client = TestClient(create_app(day1_organism))

    consent_resp = day1_client.post(
        "/memory/personal/consent",
        json={"scope": "personal_memory", "note": "Remember my identity and project continuity"},
    )
    assert consent_resp.status_code == 201

    turn1 = day1_client.post(
        "/brain/respond",
        json={
            "message": "I am Aakash. I created Artificial Human.",
            "session_id": "day1-session",
        },
    )
    assert turn1.status_code == 200
    assert turn1.json()["conversation_saved"] is True
    assert turn1.json()["personal_memory_saved"] >= 2

    turn2 = day1_client.post(
        "/brain/respond",
        json={
            "message": "We were designing neural learning and memory continuity.",
            "session_id": "day1-session",
        },
    )
    assert turn2.status_code == 200
    assert turn2.json()["personal_memory_saved"] >= 1

    # Day 2 (cold restart, brand-new organism and NO external LLM provider configured).
    day2_organism = ArtificialOrganism(
        owner_id="aakash",
        brain_provider=None,
        personal_memory_path=personal_db,
    )
    assert day2_organism.personal_memory.persistent is True
    day2_client = TestClient(create_app(day2_organism))

    recall_identity = day2_client.get("/memory/personal/recall", params={"q": "Do you know me?"})
    assert recall_identity.status_code == 200
    body_id = recall_identity.json()
    assert body_id["known"] is True
    assert body_id["llm_used"] is False
    assert "Aakash" in body_id["answer"]
    assert "created Artificial Human" in body_id["answer"]
    assert len(body_id["citations"]) >= 2
    assert {c["category"] for c in body_id["citations"]} >= {"identity", "relationship"}
    assert all(c["memory_id"].startswith("pmem-") and c["source"] for c in body_id["citations"])

    # Day 3 (cold restart, ask about prior project discussion without lexical keyword match, plus LLM injection check).
    day3_provider = CapturingStubProvider()
    day3_organism = ArtificialOrganism(
        owner_id="aakash",
        brain_provider=day3_provider,
        personal_memory_path=personal_db,
    )
    day3_client = TestClient(create_app(day3_organism))

    recall_project = day3_client.get(
        "/memory/personal/recall",
        params={"q": "What were we working on?"},
    )
    assert recall_project.status_code == 200
    body_proj = recall_project.json()
    assert body_proj["known"] is True
    assert body_proj["llm_used"] is False
    assert "neural learning" in body_proj["answer"]
    assert any(c["category"] == "project_memory" for c in body_proj["citations"])

    # Verify fresh session /brain/respond receives personal_memories and citations in provider context.
    chat_day3 = day3_client.post(
        "/brain/respond",
        json={"message": "Do you know me and what we were working on?", "session_id": "brand-new-day3"},
    )
    assert chat_day3.status_code == 200
    assert len(chat_day3.json()["personal_memory_citations"]) >= 2
    context_text = day3_provider.last_messages[1].content
    assert "Aakash" in context_text
    assert "neural learning" in context_text


def test_unconsented_personal_storage_is_rejected_and_honest_unknown_when_empty() -> None:
    organism = ArtificialOrganism(owner_id="guest-owner", brain_provider=None)
    client = TestClient(create_app(organism))

    denied = client.post(
        "/memory/personal",
        json={"category": "identity", "content": "My name is Guest."},
    )
    assert denied.status_code == 403

    unknown = client.get("/memory/personal/recall", params={"q": "Do you know me?"})
    assert unknown.status_code == 200
    assert unknown.json()["known"] is False
    assert unknown.json()["citations"] == []
    assert unknown.json()["supporting_memories"] == []


def test_strict_multi_user_isolation_and_versioned_correction_deletion(monkeypatch, tmp_path) -> None:
    _configure_public_multiuser(monkeypatch, tmp_path)
    app = create_app(
        ArtificialOrganism(
            owner_id="creator",
            brain_provider=None,
            personal_memory_path=tmp_path / "shared_multiuser.sqlite3",
        )
    )
    alice = TestClient(app, base_url="https://control.example")
    bob = TestClient(app, base_url="https://control.example")
    headers = {"Origin": "https://control.example"}

    assert alice.post(
        "/accounts/register",
        headers=headers,
        json={"username": "alice_user", "password": "a long enough alice password"},
    ).status_code == 201
    assert bob.post(
        "/accounts/register",
        headers=headers,
        json={"username": "bob_user", "password": "a long enough bob password"},
    ).status_code == 201

    alice_consent = alice.post(
        "/memory/personal/consent",
        headers=headers,
        json={"scope": "personal_memory", "note": "Alice opt-in"},
    )
    assert alice_consent.status_code == 201
    alice_consent_id = alice_consent.json()["consent_id"]

    bob_consent = bob.post(
        "/memory/personal/consent",
        headers=headers,
        json={"scope": "personal_memory", "note": "Bob opt-in"},
    )
    assert bob_consent.status_code == 201

    alice_mem = alice.post(
        "/memory/personal",
        headers=headers,
        json={
            "category": "identity",
            "fact_key": "user.name",
            "content": "My name is Alice and I work on robotics compilers.",
            "consent_id": alice_consent_id,
        },
    )
    assert alice_mem.status_code == 201
    alice_mem_id = alice_mem.json()["memory_id"]

    bob_mem = bob.post(
        "/memory/personal",
        headers=headers,
        json={
            "category": "identity",
            "fact_key": "user.name",
            "content": "My name is Bob and I study computational biology.",
        },
    )
    assert bob_mem.status_code == 201

    # Alice sees only Alice; Bob sees only Bob.
    alice_recall = alice.get("/memory/personal/recall", params={"q": "Do you know me?"}).json()
    bob_recall = bob.get("/memory/personal/recall", params={"q": "Do you know me?"}).json()
    assert "Alice" in alice_recall["answer"]
    assert "Bob" not in alice_recall["answer"]
    assert "Bob" in bob_recall["answer"]
    assert "Alice" not in bob_recall["answer"]

    # Bob cannot inspect, correct, delete, or revoke Alice's records.
    assert bob.patch(
        f"/memory/personal/{alice_mem_id}",
        headers=headers,
        json={"content": "Tampered", "reason": "cross-user attack"},
    ).status_code == 404
    assert bob.delete(f"/memory/personal/{alice_mem_id}", headers=headers).status_code == 404
    assert bob.delete(f"/memory/personal/consent/{alice_consent_id}", headers=headers).status_code == 404

    # Alice can correct her own memory with preserved version chain.
    corrected = alice.patch(
        f"/memory/personal/{alice_mem_id}",
        headers=headers,
        json={
            "content": "My name is Alice Chen and I lead verification research.",
            "reason": "Updated surname and current role",
        },
    )
    assert corrected.status_code == 200
    assert corrected.json()["version"] == 2
    assert corrected.json()["supersedes_id"] == alice_mem_id
    assert corrected.json()["correction_reason"] == "Updated surname and current role"

    # Active inspect shows only v2; include_superseded=true shows v1 -> v2 history.
    active_list = alice.get("/memory/personal").json()["memories"]
    assert len(active_list) == 1
    assert "Alice Chen" in active_list[0]["content"]
    full_history = alice.get("/memory/personal", params={"include_superseded": True}).json()["memories"]
    assert len(full_history) == 2

    # Revoking Alice's consent removes Alice's consented personal memories while keeping Bob's intact.
    revoked = alice.delete(f"/memory/personal/consent/{alice_consent_id}", headers=headers)
    assert revoked.status_code == 200
    assert revoked.json()["deleted_memories"] == 2
    assert alice.get("/memory/personal").json()["memories"] == []
    assert len(bob.get("/memory/personal").json()["memories"]) == 1
