"""Verification tests for P0/P1 Memory Trace, Persistence Honesty, Repo Awareness, 429 Fallback, and Self-Dev PR Bridge."""

from __future__ import annotations

from fastapi.testclient import TestClient
import httpx

from artificial_human.api import create_app
from artificial_human.auth import password_hash
from artificial_human.autonomy.repo_awareness import (
    inspect_live_repository,
    prepare_controlled_self_development,
)
from artificial_human.brain.providers.base import ChatMessage, Generation, ProviderRateLimitError
from artificial_human.brain.providers.registry import ProviderRegistry
from artificial_human.development.learning_pr import GitHubPullRequestPublisher
from artificial_human.organism import ArtificialOrganism


class _InspectingStubProvider:
    def __init__(self, reply: str = "Grounded Sky response.", model: str = "stub-primary") -> None:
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


class _RateLimitedStubProvider:
    def __init__(self, retry_after: float = 7.0) -> None:
        self.retry_after = retry_after

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Generation:
        raise ProviderRateLimitError("Rate limit exceeded (429).", retry_after_seconds=self.retry_after)


def test_memory_trace_includes_personal_memories_and_persistence_verifies_volume(tmp_path, monkeypatch) -> None:
    unverified_db = tmp_path / "outside_volume.sqlite3"
    vol_dir = tmp_path / "mounted_volume"
    vol_dir.mkdir()
    verified_db = vol_dir / "inside_volume.sqlite3"

    org_ram = ArtificialOrganism()
    assert org_ram.personal_memory_persistence_status()["mode"] == "volatile"
    assert org_ram.deployment_durability_status()["personal_memory_persistence"]["durability_verified"] is False

    org_unverified = ArtificialOrganism(personal_memory_path=unverified_db)
    assert org_unverified.personal_memory_persistence_status()["mode"] == "file_backed_unverified"
    assert org_unverified.personal_memory_persistence_status()["durability_verified"] is False

    monkeypatch.setenv("ARTIFICIAL_HUMAN_PERSISTENT_VOLUME", str(vol_dir))
    stub = _InspectingStubProvider()
    org_verified = ArtificialOrganism(owner_id="aakash", brain_provider=stub, personal_memory_path=verified_db)
    pm_status = org_verified.personal_memory_persistence_status()
    assert pm_status["mode"] == "durable"
    assert pm_status["durability_verified"] is True

    client = TestClient(create_app(org_verified))
    consent_id = client.post("/memory/personal/consent", json={"scope": "personal_memory"}).json()["consent_id"]
    client.post(
        "/memory/personal",
        json={
            "category": "relationship",
            "fact_key": "user.relationship.creator",
            "content": "Aakash Siwach is Sky's creator.",
            "consent_id": consent_id,
        },
    )
    resp = client.post("/brain/respond", json={"message": "Do you know me and our repo?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["cognitive_trace"]["memory"]["personal_recalled_count"] >= 1
    assert any(item["kind"] == "personal:relationship" for item in body["recalled_memories"])
    context_text = stub.last_messages[1].content
    assert "CONTRIBUTING.md" in context_text
    assert "can_prepare_isolated_patch" in context_text


def test_live_repo_inspection_checks_actual_files_and_gaps() -> None:
    report = inspect_live_repository()
    assert report["repository"] == "aakashsiwach/artificial-human"
    assert report["existing_files"].get("CONTRIBUTING.md") is True
    assert report["existing_files"].get(".github/workflows") is True
    assert report["existing_files"].get("pyproject.toml") is True
    assert report["test_file_count"] >= 50
    assert report["capability_manifest"]["can_inspect_repository"] is True
    assert report["capability_manifest"]["requires_owner_approval_to_merge"] is True
    assert report["capability_manifest"]["can_push_directly_to_main"] is False


def test_tenant_safe_provider_429_fallback_and_exhaustion(monkeypatch, tmp_path) -> None:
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
        json={"username": "alice_dev", "password": "a long enough alice password"},
    ).status_code == 201
    assert bob.post(
        "/accounts/register",
        headers=headers,
        json={"username": "bob_dev", "password": "a long enough bob password"},
    ).status_code == 201

    p1 = alice.post(
        "/settings/providers",
        headers=headers,
        json={
            "label": "Alice Primary 429",
            "provider_kind": "openai_compatible",
            "base_url": "https://primary.example.com/v1",
            "model": "primary-model",
            "api_key": "alice-key-1",
            "make_default": True,
        },
    ).json()["provider"]["id"]
    p2 = alice.post(
        "/settings/providers",
        headers=headers,
        json={
            "label": "Alice Backup Healthy",
            "provider_kind": "openai_compatible",
            "base_url": "https://backup.example.com/v1",
            "model": "backup-model",
            "api_key": "alice-key-2",
            "make_default": False,
        },
    ).json()["provider"]["id"]
    bob_p = bob.post(
        "/settings/providers",
        headers=headers,
        json={
            "label": "Bob Healthy Only",
            "provider_kind": "openai_compatible",
            "base_url": "https://bob.example.com/v1",
            "model": "bob-model",
            "api_key": "bob-key-1",
            "make_default": True,
        },
    ).json()["provider"]["id"]

    # Inject deterministic adapters into cache cleanly via patched ProviderRegistry builder.
    adapters = {
        "alice-key-1": _RateLimitedStubProvider(retry_after=9.0),
        "alice-key-2": _InspectingStubProvider(reply="Backup provider answered cleanly.", model="backup-model"),
        "bob-key-1": _InspectingStubProvider(reply="Bob private provider.", model="bob-model"),
    }
    monkeypatch.setattr(
        ProviderRegistry,
        "build_provider",
        classmethod(lambda cls, **kwargs: adapters[kwargs["api_key"]]),
    )

    # Alice primary hits 429 -> seamless failover to Alice backup p2 (never touching Bob's provider).
    res = alice.post("/brain/respond", headers=headers, json={"message": "Hello Sky"})
    assert res.status_code == 200
    body = res.json()
    assert body["model"] == "backup-model"
    assert body["fallback_triggered"] is True
    assert body["provider_used"] == p2
    assert body["failed_providers"][0]["provider_id"] == p1
    assert body["failed_providers"][0]["status_code"] == 429

    # Bob calls using Bob's own provider only; non-owner cannot access owner self-dev endpoints.
    assert bob.get("/autonomy/repository/inspect").status_code == 403
    assert bob.post(
        "/autonomy/self-develop/prepare",
        headers=headers,
        json={"goal": "Unauthorized attempt", "target_edits": {"x.py": "x = 1\n"}},
    ).status_code == 403
    bob_res = bob.post("/brain/respond", headers=headers, json={"message": "Hi"})
    assert bob_res.status_code == 200 and bob_res.json()["provider_used"] == bob_p

    # If Alice's backup also hits 429, Alice gets crisp 429 (still never using Bob's provider!).
    adapters["alice-key-2"] = _RateLimitedStubProvider(retry_after=5.0)
    app.state.provider_clients[("alice_dev", p2)] = adapters["alice-key-2"]
    exhausted = alice.post("/brain/respond", headers=headers, json={"message": "Try again"})
    assert exhausted.status_code == 429
    assert p2 in exhausted.json()["detail"]


def test_controlled_self_development_isolated_patch_and_draft_pr() -> None:
    organism = ArtificialOrganism(owner_id="creator", brain_provider=_InspectingStubProvider())
    client = TestClient(create_app(organism))

    inspect_resp = client.get("/autonomy/repository/inspect")
    assert inspect_resp.status_code == 200
    assert inspect_resp.json()["existing_files"]["CONTRIBUTING.md"] is True

    # Owner prepares an isolated patch via HTTP endpoint (without mutating live files or creating a PR yet).
    prep = client.post(
        "/autonomy/self-develop/prepare",
        json={
            "goal": "Add clean docstring helper without mutating live tree",
            "hypothesis": "Adding a pure helper passes AST and security checks.",
            "base_files": {"src/sample_mod.py": "def ping():\n    return 'ok'\n"},
            "target_edits": {
                "src/sample_mod.py": "def ping() -> str:\n    return 'ok'\n",
            },
            "owner_approved_draft_pr": False,
        },
    )
    assert prep.status_code == 201
    pjson = prep.json()
    assert pjson["prepared"] is True
    assert pjson["validation_passed"] is True
    assert pjson["security_passed"] is True
    assert pjson["owner_approval_required_to_merge"] is True
    assert pjson["draft_pr"] is None

    # Mock GitHub PR flow directly with explicit owner_approved_draft_pr=True (unmerged PR only!).
    import base64

    seen_requests: list[tuple[str, str]] = []
    baseline_map = {"src/sample_mod.py": "def ping():\n    return 'ok'\n"}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, request.url.path))
        u = str(request.url)
        if u.endswith("/git/ref/heads/main"):
            return httpx.Response(200, json={"object": {"sha": "b" * 40}})
        if "/git/commits/" in u:
            return httpx.Response(200, json={"tree": {"sha": "c" * 40}})
        if "/contents/" in u:
            rel = u.split("/contents/", 1)[1].split("?", 1)[0]
            return httpx.Response(200, json={"content": base64.b64encode(baseline_map[rel].encode()).decode()})
        if u.endswith("/git/trees"):
            return httpx.Response(201, json={"sha": "d" * 40})
        if u.endswith("/git/commits"):
            return httpx.Response(201, json={"sha": "e" * 40})
        if u.endswith("/git/refs"):
            return httpx.Response(201, json={"ref": "refs/heads/learning/prop"})
        if "/pulls?state=open" in u:
            return httpx.Response(200, json=[])
        if u.endswith("/pulls") and request.method == "POST":
            return httpx.Response(
                201,
                json={"number": 201, "html_url": "https://github.com/aakashsiwach/artificial-human/pull/201"},
            )
        if u.endswith("/labels") or u.endswith("/comments"):
            return httpx.Response(201, json={})
        return httpx.Response(200, json={})

    publisher = GitHubPullRequestPublisher(
        repository="aakashsiwach/artificial-human",
        token="ghp_test_token",
        transport=httpx.MockTransport(handler),
    )
    pr_out = prepare_controlled_self_development(
        autonomy=organism.autonomy,
        base_files=baseline_map,
        target_edits={"src/sample_mod.py": "def ping() -> str:\n    return 'ok'\n"},
        goal="Prepare approved draft PR cleanly",
        hypothesis="Draft PR requires human merge.",
        owner_approved_draft_pr=True,
        publisher=publisher,
    )
    assert pr_out["prepared"] is True
    assert pr_out["draft_pr"]["pr_number"] == 201
    assert pr_out["draft_pr"]["merged"] is False
    assert pr_out["draft_pr"]["owner_merge_required"] is True
    assert not any(path.endswith("/merge") for _, path in seen_requests)
