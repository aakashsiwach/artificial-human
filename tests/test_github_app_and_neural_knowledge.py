"""Acceptance tests for anti-repetition prompt rules, GitHub App OAuth/explorer, and Option C Core Neural Knowledge."""

from __future__ import annotations

import base64
import json

from fastapi.testclient import TestClient
import httpx

from artificial_human.api import create_app
from artificial_human.auth import password_hash
from artificial_human.brain.providers.base import ChatMessage, Generation
from artificial_human.integrations.github_user import (
    UserGitHubClient,
    UserGitHubPermissions,
    build_github_oauth_authorize_url,
)
from artificial_human.neural.identity.creator import (
    CREATOR_NAME,
    SYSTEM_IDENTITY,
    core_creator_record,
)
from artificial_human.neural.knowledge import CoreNeuralKnowledgeNetwork
from artificial_human.organism import ArtificialOrganism


class _PromptInspectingProvider:
    def __init__(self) -> None:
        self.calls: list[list[ChatMessage]] = []

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Generation:
        self.calls.append(list(messages))
        return Generation(content="FastAPI pairs Python type hints with ASGI async handling.", model="stub-sky")


def test_system_prompt_disallows_repetitive_name_greeting_and_tracks_turn_count(tmp_path) -> None:
    provider = _PromptInspectingProvider()
    organism = ArtificialOrganism(owner_id="aakash", brain_provider=provider)
    client = TestClient(create_app(organism))

    r1 = client.post("/brain/respond", json={"message": "Hi", "session_id": "conv-1"})
    assert r1.status_code == 200
    sys_prompt = provider.calls[0][0].content
    user_ctx1 = provider.calls[0][1].content
    assert "Never prepend the user's name" in sys_prompt
    assert "never repeat greetings during an ongoing conversation" in sys_prompt
    assert '"conversation_turn_count":0' in user_ctx1
    assert '"creator":"Aakash Siwach"' in user_ctx1

    r2 = client.post("/brain/respond", json={"message": "Explain FastAPI", "session_id": "conv-1"})
    assert r2.status_code == 200
    user_ctx2 = provider.calls[1][1].content
    assert '"conversation_turn_count":1' in user_ctx2
    assert r2.json()["neural_knowledge_hits"] >= 1
    assert "FastAPI" in user_ctx2


def test_core_creator_identity_and_option_c_neural_knowledge_plasticity_checkpoint() -> None:
    creator = core_creator_record()
    assert CREATOR_NAME == "Aakash Siwach"
    assert SYSTEM_IDENTITY == "Sky / Artificial Human"
    assert creator.non_greeting_invariant is True
    assert creator.as_dict()["creator"] == "Aakash Siwach"

    net = CoreNeuralKnowledgeNetwork()
    status = net.status()
    assert status["external_database_required"] is False
    assert status["concept_count"] >= 50
    assert status["synapse_count"] >= 80
    assert set(status["domain_groups"].keys()) == {
        "ai_neurons",
        "architecture_neurons",
        "programming_neurons",
        "technology_neurons",
    }

    # Associative recall & LLM-free explanation across programming, frameworks, cloud & AI
    java_hits = net.recall("Java REST backend")
    assert any(h.concept_id == "java" for h in java_hits)
    assert any(h.concept_id == "spring_boot" for h in java_hits)

    offline = net.answer_without_llm("How do RAG and Embeddings work together?")
    assert offline["known"] is True and offline["llm_used"] is False
    assert any(h["concept_id"] in {"rag", "embeddings"} for h in offline["hits"])

    # Plasticity: learn a new concept linked to Python and FastAPI, export & restore checkpoint
    net.learn_concept(
        concept_id="pydantic_v2",
        name="Pydantic v2",
        domain_group="technology_neurons",
        category="frameworks",
        summary="High-speed Rust-core Python data validation and schema serialization library.",
        key_principles=("Validates request payloads strictly at API boundaries.",),
        related_ids=("python", "fastapi"),
        tags=("validation", "rust-core"),
    )
    checkpoint = net.export_checkpoint()
    assert len(checkpoint["concepts"]) >= status["concept_count"] + 1

    fresh = CoreNeuralKnowledgeNetwork()
    restored = fresh.restore_checkpoint(checkpoint)
    assert restored["restored_concepts"] == len(checkpoint["concepts"])
    assert any(h.concept_id == "pydantic_v2" for h in fresh.recall("pydantic schema validation"))


def test_github_oauth_flow_explorer_permissions_and_neural_endpoints(monkeypatch, tmp_path) -> None:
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
    monkeypatch.setenv("ARTIFICIAL_HUMAN_GITHUB_CLIENT_ID", "gh_app_client_123")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_GITHUB_CLIENT_SECRET", "gh_app_secret_456")

    url = build_github_oauth_authorize_url(
        client_id="gh_app_client_123",
        redirect_uri="https://control.example/oauth/callback",
        state="csrf-state-xyz",
    )
    assert "client_id=gh_app_client_123" in url and "state=csrf-state-xyz" in url

    def mock_gh_handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u.startswith("https://github.com/login/oauth/access_token"):
            return httpx.Response(200, json={"access_token": "ghu_oauth_token_alice", "token_type": "bearer"})
        if u.endswith("/user"):
            return httpx.Response(200, json={"login": "alice_gh"})
        if "/user/repos" in u:
            return httpx.Response(200, json=[
                {"full_name": "alice_gh/sky-notes", "default_branch": "main", "private": False, "html_url": "https://github.com/alice_gh/sky-notes"},
                {"full_name": "alice_gh/secret-other", "default_branch": "main", "private": True, "html_url": "https://github.com/alice_gh/secret-other"},
            ])
        if "/branches" in u:
            return httpx.Response(200, json=[{"name": "main", "commit": {"sha": "abc123"}, "protected": True}])
        if "/contents/" in u:
            encoded = base64.b64encode(b"print('hello sky')").decode("ascii")
            return httpx.Response(200, json={"path": "app.py", "sha": "f1", "size": 18, "encoding": "base64", "content": encoded})
        if "/search/code" in u:
            return httpx.Response(200, json={"items": [{"name": "app.py", "path": "app.py", "sha": "f1", "html_url": "https://github.com/alice_gh/sky-notes/blob/main/app.py"}]})
        if u.endswith("/commits") or "/commits?" in u:
            return httpx.Response(200, json=[{"sha": "c1", "commit": {"message": "feat: init", "author": {"name": "Alice", "date": "2026-11-30T00:00:00Z"}}}])
        if u.endswith("/issues") or "/issues?" in u:
            return httpx.Response(200, json=[{"number": 4, "title": "Add Kafka consumer", "state": "open", "html_url": "https://github.com/alice_gh/sky-notes/issues/4"}])
        if u.endswith("/pulls/9/files") or "/pulls/9/files?" in u:
            return httpx.Response(200, json=[{"filename": "app.py", "status": "modified", "additions": 5, "deletions": 1}])
        if u.endswith("/pulls/9"):
            return httpx.Response(200, json={"number": 9, "title": "Feat PR", "body": "Adds tests", "state": "open", "draft": True, "head": {"ref": "feat"}, "base": {"ref": "main"}, "html_url": "https://github.com/alice_gh/sky-notes/pull/9"})
        if u.endswith("/pulls") or "/pulls?" in u:
            return httpx.Response(200, json=[{"number": 9, "title": "Feat PR", "state": "open", "draft": True, "head": {"ref": "feat"}, "base": {"ref": "main"}, "html_url": "https://github.com/alice_gh/sky-notes/pull/9"}])
        return httpx.Response(404, json={"message": json.dumps({"url": u})})

    # Direct unit test of UserGitHubClient explorer + allowlist isolation
    gh_client = UserGitHubClient(
        token="ghu_oauth_token_alice",
        permissions=UserGitHubPermissions(),
        authorized_repos=("alice_gh/sky-notes",),
        transport=httpx.MockTransport(mock_gh_handler),
    )
    assert [r.full_name for r in gh_client.discover_authorized_repositories()] == ["alice_gh/sky-notes"]
    assert gh_client.list_branches("alice_gh/sky-notes")[0]["name"] == "main"
    assert gh_client.read_file("alice_gh/sky-notes", "app.py")["content"] == "print('hello sky')"
    assert gh_client.search_code("alice_gh/sky-notes", "hello")[0]["path"] == "app.py"
    assert gh_client.list_commits("alice_gh/sky-notes")[0]["sha"] == "c1"
    assert gh_client.list_issues("alice_gh/sky-notes")[0]["number"] == 4
    assert gh_client.list_pull_requests("alice_gh/sky-notes")[0]["number"] == 9
    assert gh_client.inspect_pull_request("alice_gh/sky-notes", 9)["changed_files"][0]["filename"] == "app.py"

    # Attempting to access unauthorized repository fails cleanly with PermissionError
    try:
        gh_client.read_file("alice_gh/secret-other", "secret.py")
        raise AssertionError("Expected PermissionError for non-authorized repo")
    except PermissionError:
        pass

    # HTTP OAuth state CSRF protection & neural knowledge API checks
    app = create_app(ArtificialOrganism(owner_id="creator", brain_provider=None))
    alice = TestClient(app, base_url="https://control.example")
    bob = TestClient(app, base_url="https://control.example")
    headers = {"Origin": "https://control.example"}
    assert alice.post("/accounts/register", headers=headers, json={"username": "alice_oauth", "password": "long password 12345"}).status_code == 201
    assert bob.post("/accounts/register", headers=headers, json={"username": "bob_oauth", "password": "long password 12345"}).status_code == 201

    start_resp = alice.get("/integrations/github/oauth/start").json()
    assert start_resp["configured"] is True
    assert start_resp["mode"] == "oauth"
    assert "github.com/login/oauth/authorize" in start_resp["authorize_url"]

    # Bob replaying Alice's OAuth state on GET or POST callback must be rejected with 403
    bob_replay = bob.post(
        "/integrations/github/oauth/callback",
        headers=headers,
        json={"code": "code123", "state": start_resp["state"]},
    )
    assert bob_replay.status_code == 403
    bob_get_replay = bob.get(
        "/integrations/github/oauth/callback",
        params={"code": "code123", "state": start_resp["state"]},
        follow_redirects=False,
    )
    assert bob_get_replay.status_code == 403

    # Device flow mode works automatically when client_id is set without client_secret
    monkeypatch.delenv("ARTIFICIAL_HUMAN_GITHUB_CLIENT_SECRET", raising=False)
    dev_start = alice.get("/integrations/github/oauth/start").json()
    assert dev_start["configured"] is True
    assert dev_start["mode"] == "device_flow"

    # Neural knowledge offline recall works cleanly without LLM and enforces owner write gates
    nk_status = alice.get("/neural/knowledge/status").json()
    assert nk_status["concept_count"] >= 50
    assert nk_status["creator"]["creator"] == "Aakash Siwach"
    nk_recall = alice.get("/neural/knowledge/recall", params={"q": "Docker and Kubernetes"}).json()
    assert nk_recall["known"] is True and nk_recall["llm_used"] is False
    assert alice.post(
        "/neural/knowledge/learn",
        headers=headers,
        json={"concept_id": "x", "name": "X", "summary": "Should be owner-only"},
    ).status_code == 403
