"""Verification tests for built-in capability awareness, encrypted personal memory, secret redaction, and HTTP 413 recovery."""

from __future__ import annotations

import sqlite3

from fastapi.testclient import TestClient

from artificial_human.api import create_app
from artificial_human.auth import password_hash
from artificial_human.autonomy.repo_awareness import capability_manifest, inspect_live_repository
from artificial_human.brain.context import estimate_tokens
from artificial_human.brain.providers.base import ChatMessage, Generation, ProviderRequestError
from artificial_human.brain.providers.registry import ProviderRegistry
from artificial_human.brain.service import BrainService
from artificial_human.core.models import MemoryKind
from artificial_human.identity.profile import IdentityProfile
from artificial_human.learning.system import LearningSystem
from artificial_human.memory.personal_identity import (
    PersonalMemoryManager,
    redact_sensitive_secrets,
)
from artificial_human.memory.repository import MemoryRepository
from artificial_human.organism import ArtificialOrganism


class _StrictSizeProvider:
    """Simulates a strict provider like Groq free tier rejecting oversized prompts with HTTP 413."""

    def __init__(self, *, max_chars: int = 3800, model: str = "strict-groq") -> None:
        self.max_chars = max_chars
        self.model = model
        self.calls: list[int] = []

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Generation:
        total_chars = sum(len(m.content) for m in messages)
        self.calls.append(total_chars)
        if total_chars > self.max_chars:
            raise ProviderRequestError("OpenAI-compatible endpoint returned HTTP 413: Payload Too Large")
        return Generation(content=f"Recovered under limit ({total_chars} chars).", model=self.model)


class _Always413Provider:
    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Generation:
        raise ProviderRequestError("HTTP 413: Request Entity Too Large")


class _StubOkProvider:
    def __init__(self, reply: str = "Fallback succeeded.", model: str = "fallback-ok") -> None:
        self.reply = reply
        self.model = model
        self.last_messages: list[ChatMessage] = []

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Generation:
        self.last_messages = list(messages)
        return Generation(content=self.reply, model=self.model)


def test_capability_manifest_and_repo_awareness_expose_account_and_memory_modules() -> None:
    manifest = capability_manifest(github_connected=True, owner_actor=True)
    assert manifest["account_management"]["built_in"] is True
    assert "/accounts/register" in manifest["account_management"]["routes"]
    assert "/auth/passkey/options" in manifest["account_management"]["routes"]
    assert "src/artificial_human/accounts.py" in manifest["account_management"]["source_files"]
    assert manifest["personal_memory"]["built_in"] is True
    assert manifest["personal_memory"]["never_stores_passwords"] is True
    assert manifest["neural_knowledge"]["built_in"] is True
    assert manifest["github_integration"]["connected"] is True

    report = inspect_live_repository(github_connected=False, owner_actor=True)
    assert "accounts.py" in report["core_modules"]
    assert "auth.py" in report["core_modules"]
    assert "api.py" in report["core_modules"]
    assert "organism.py" in report["core_modules"]


def test_personal_memory_encrypts_at_rest_and_redacts_secrets(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "encrypted_personal.sqlite3"
    enc_key = "test-personal-memory-encryption-key-2026"

    mgr = PersonalMemoryManager(storage_path=db_path, encryption_key=enc_key)
    assert mgr.encrypted_at_rest is True
    consent = mgr.grant_consent("alice", scope="personal_memory", granted_by="alice")

    # Plaintext preferences/project survive decryption, while accidental secrets are scrubbed first.
    rec_pref = mgr.store_memory(
        "alice",
        category="preference",
        fact_key="user.timezone",
        content="Alice prefers concise morning summaries in IST.",
        consent_id=consent.consent_id,
    )
    assert rec_pref.content == "Alice prefers concise morning summaries in IST."

    ingested = mgr.ingest_conversation_turn(
        "alice",
        user_message="My password is SuperSecret999! and token is ghp_1234567890abcdef123456, remember that.",
        assistant_reply="I do not store passwords.",
        session_id="sess-secret-1",
    )
    assert ingested
    assert all("SuperSecret999" not in r.content for r in ingested)
    assert all("ghp_1234567890abcdef123456" not in r.content for r in ingested)
    assert any("[REDACTED_SECRET]" in r.content for r in ingested)

    # Verify raw SQLite table contains encrypted ciphertext rather than readable plaintext.
    with sqlite3.connect(str(db_path)) as conn:
        raw_rows = [row[0] for row in conn.execute("SELECT content FROM personal_memories").fetchall()]
    assert raw_rows
    assert all(row.startswith("enc:v1:") for row in raw_rows)
    assert all("Alice prefers" not in row for row in raw_rows)
    assert all("SuperSecret999" not in row for row in raw_rows)

    # Re-open from SQLite cleanly with the same key and verify plaintext restore works across restarts.
    reloaded = PersonalMemoryManager(storage_path=db_path, encryption_key=enc_key)
    items = reloaded.inspect_memories("alice")
    assert any(item.content == "Alice prefers concise morning summaries in IST." for item in items)
    assert all("SuperSecret999" not in item.content for item in items)

    # Organism wires ARTIFICIAL_HUMAN_ACCOUNT_ENCRYPTION_KEY and reports encrypted_at_rest truthfully.
    monkeypatch.setenv("ARTIFICIAL_HUMAN_ACCOUNT_ENCRYPTION_KEY", enc_key)
    org = ArtificialOrganism(personal_memory_path=tmp_path / "org_pm.sqlite3")
    status = org.personal_memory_persistence_status()
    assert status["encrypted_at_rest"] is True

    # Default RAM-only organism remains strictly unpersisted.
    org_ram = ArtificialOrganism()
    assert org_ram.persistence_status()["backend"] == "memory"
    assert org_ram.personal_memory_persistence_status()["encrypted_at_rest"] is False


def test_redact_sensitive_secrets_helper() -> None:
    cleaned, changed = redact_sensitive_secrets("api_key=sk-proj-abcdefghijklmno and passcode is 987654")
    assert changed is True
    assert "sk-proj-abcdefghijklmno" not in cleaned
    assert "987654" not in cleaned
    assert cleaned.count("[REDACTED_SECRET]") == 2


def test_brain_service_enforces_max_prompt_tokens_budget_and_scrubs_history(monkeypatch) -> None:
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MAX_PROMPT_TOKENS", "2800")
    stub = _StubOkProvider()
    repo = MemoryRepository(":memory:")
    consent = repo.grant_consent("aakash", purpose="personal_memory")
    for i in range(6):
        repo.add(
            owner_id="aakash",
            kind=MemoryKind.SEMANTIC,
            content=f"topic_{i} " + ("word " * 700),
            source="note",
            consent_id=consent.id,
        )
    large_memories = repo.list("aakash")
    service = BrainService(
        provider=stub,
        learning=LearningSystem(repo),
        curated_knowledge_lookup=lambda _q: [
            {"id": f"seed-{i}", "text": "x" * 1200} for i in range(6)
        ],
    )
    oversized_repo = {
        "repository": "aakashsiwach/artificial-human",
        "existing_files": ["README.md", "CONTRIBUTING.md"],
        "missing_files": [],
        "core_modules": ["accounts.py", "auth.py"],
        "verified_gaps": [],
        "code_intelligence": {
            "python_files": 90,
            "total_symbols": 500,
            "top_hubs": [{"file": f"hub_{i}.py", "blob": "y" * 600} for i in range(15)],
        },
    }
    resp = service.respond(
        owner_id="aakash",
        query="My password is MySecretValue77, tell me about our repo.",
        profile=IdentityProfile(owner_id="aakash"),
        memories=large_memories,
        session_id="sess-budget-1",
        session_context={
            "is_creator_owner": True,
            "constitutional_creator": "Aakash Siwach",
            "repository_awareness": oversized_repo,
            "capability_manifest": capability_manifest(github_connected=False, owner_actor=True),
        },
    )
    assert resp.answer == "Fallback succeeded."
    sent_tokens = estimate_tokens("".join(m.content for m in stub.last_messages))
    assert sent_tokens <= 2850
    # System instructions include built-in account management capability guidance.
    assert "account_management" in stub.last_messages[0].content
    # Password shared in chat is scrubbed from volatile conversation history too.
    restored = service.conversation_snapshot("aakash", "sess-budget-1")
    serialized_history = str(restored)
    assert "MySecretValue77" not in serialized_history
    assert "[REDACTED_SECRET]" in serialized_history


def test_api_recovers_from_http_413_via_compact_retry_and_fallback(monkeypatch, tmp_path) -> None:
    # 1. Direct provider retry: first call exceeds strict char limit -> compact retry succeeds cleanly.
    strict_direct = _StrictSizeProvider(max_chars=9500)
    direct_app = create_app(ArtificialOrganism(owner_id="owner", brain_provider=strict_direct))
    direct_res = TestClient(direct_app).post(
        "/brain/respond",
        json={"message": "Explain our repository accounts module in brief.", "mode": "assistant"},
    )
    assert direct_res.status_code == 200
    assert len(strict_direct.calls) == 2
    assert strict_direct.calls[0] > 9500
    assert strict_direct.calls[1] <= 9500

    # 2. Multi-tenant registered provider retry + 413 fallback + uniform 413 exhaustion reporting.
    monkeypatch.setenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MONITOR_ONLY", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_INTERACTIVE_MODE", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_USERNAME", "creator")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_PASSWORD_HASH", password_hash("owner password long enough"))
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_SESSION_SECRET", "s" * 64)
    monkeypatch.setenv("ARTIFICIAL_HUMAN_ACCOUNT_ENCRYPTION_KEY", "k" * 64)
    monkeypatch.setenv("ARTIFICIAL_HUMAN_ACCOUNT_DB_PATH", str(tmp_path / "accounts.sqlite3"))
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_ORIGIN", "https://control.example")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_WEBAUTHN_RP_ID", "control.example")

    app = create_app(ArtificialOrganism(owner_id="creator", brain_provider=None))
    alice = TestClient(app, base_url="https://control.example")
    bob = TestClient(app, base_url="https://control.example")
    headers = {"Origin": "https://control.example"}

    assert alice.post(
        "/accounts/register",
        headers=headers,
        json={"username": "alice_413", "password": "a long enough alice password"},
    ).status_code == 201
    assert bob.post(
        "/accounts/register",
        headers=headers,
        json={"username": "bob_413", "password": "a long enough bob password"},
    ).status_code == 201

    p_fail = alice.post(
        "/settings/providers",
        headers=headers,
        json={
            "label": "Too Small Provider",
            "provider_kind": "openai_compatible",
            "base_url": "https://api.groq.com/openai/v1",
            "model": "tiny",
            "api_key": "key-413-fail",
            "make_default": True,
        },
    ).json()["provider"]["id"]
    p_ok = alice.post(
        "/settings/providers",
        headers=headers,
        json={
            "label": "Capacious Backup",
            "provider_kind": "openai_compatible",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
            "model": "gemini-2.5-flash",
            "api_key": "key-413-ok",
            "make_default": False,
        },
    ).json()["provider"]["id"]
    bob.post(
        "/settings/providers",
        headers=headers,
        json={
            "label": "Bob Only Always 413",
            "provider_kind": "openai_compatible",
            "base_url": "https://api.groq.com/openai/v1",
            "model": "tiny",
            "api_key": "key-413-only",
            "make_default": True,
        },
    )

    adapters = {
        "key-413-fail": _Always413Provider(),
        "key-413-ok": _StubOkProvider(reply="Secondary handled request.", model="gemini-2.5-flash"),
        "key-413-only": _Always413Provider(),
    }
    monkeypatch.setattr(
        ProviderRegistry,
        "build_provider",
        classmethod(lambda cls, **kwargs: adapters[kwargs["api_key"]]),
    )

    resp2 = alice.post("/brain/respond", headers=headers, json={"message": "Hello Sky"})
    assert resp2.status_code == 200
    body2 = resp2.json()
    assert body2["answer"] == "Secondary handled request."
    assert body2["provider_used"] == p_ok
    assert body2["fallback_triggered"] is True
    assert body2["failed_providers"][0]["provider_id"] == p_fail
    assert body2["failed_providers"][0]["status_code"] == 413

    # Bob has only an Always413 provider -> endpoint returns clear HTTP 413 (not misleading 502).
    resp3 = bob.post("/brain/respond", headers=headers, json={"message": "Hello Sky"})
    assert resp3.status_code == 413

    # Unified /capabilities registry exposes all 6 subsystems and live account execution context.
    caps_res = alice.get("/capabilities", headers=headers)
    assert caps_res.status_code == 200
    caps = caps_res.json()
    assert set(caps["subsystems"]) == {
        "account_management",
        "personal_memory",
        "neural_learning",
        "github",
        "self_development",
        "conversation",
    }
    assert caps["account_context"]["authenticated_username"] == "alice_413"
    assert caps["account_context"]["account_service_active"] is True
    assert caps["account_context"]["never_accept_or_store_passwords_in_chat"] is True

    # Large-input handling: an 18,000-character message is compacted safely instead of failing 413.
    large_msg = "Explain this codebase module: " + ("def helper(): pass\n" * 900)
    assert 15_000 < len(large_msg) <= 20_000
    large_res = alice.post("/brain/respond", headers=headers, json={"message": large_msg})
    assert large_res.status_code == 200
    assert estimate_tokens("".join(m.content for m in adapters["key-413-ok"].last_messages)) <= 6900
    assert "account_profile" in adapters["key-413-ok"].last_messages[1].content
