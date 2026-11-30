"""Tests for multi-LLM Bedrock/Mistral/Cohere/Router + user-owned GitHub/Bitbucket & multi-tenant isolation."""
from __future__ import annotations

import json

from fastapi.testclient import TestClient
import httpx
import pytest

from artificial_human.api import create_app
from artificial_human.brain.providers.base import ChatMessage, ProviderRateLimitError, ProviderRequestError
from artificial_human.brain.providers.bedrock import BedrockConverseProvider
from artificial_human.brain.providers.registry import (
    ModelCapabilities,
    ProviderRegistry,
    ProviderUsageLedger,
    cohere_rerank,
)
from artificial_human.brain.providers.router import FallbackProviderChain, RegisteredProviderCandidate
from artificial_human.integrations.bitbucket import BitbucketCloudClient, BitbucketPermissions
from artificial_human.integrations.github_user import UserGitHubClient, UserGitHubPermissions
from artificial_human.organism import ArtificialOrganism
from artificial_human.workspace import TenantWorkspaceManager


def test_amazon_bedrock_sigv4_converse_streaming_and_cohere_mistral_adapters() -> None:
    captured_headers: dict[str, str] = {}

    def bedrock_handler(request: httpx.Request) -> httpx.Response:
        for k, v in request.headers.items():
            captured_headers[k.lower()] = v
        if str(request.url).endswith("/converse-stream"):
            body = (
                'data: {"contentBlockDelta":{"delta":{"text":"Streamed "}}}\n'
                'data: {"contentBlockDelta":{"delta":{"text":"Nova OK"}}}\n'
                "data: [DONE]\n"
            )
            return httpx.Response(200, text=body)
        return httpx.Response(
            200,
            json={
                "output": {"message": {"content": [{"text": "Bedrock Converse ready"}]}},
                "usage": {"inputTokens": 42, "outputTokens": 12},
            },
        )

    creds = json.dumps({
        "access_key_id": "AKIA_TEST_KEY_ID",
        "secret_access_key": "super_secret_aws_key_value",
        "session_token": "sts_temp_token",
        "region": "us-west-2",
    })
    bedrock = BedrockConverseProvider(
        model="amazon.nova-pro-v1:0",
        api_key=creds,
        transport=httpx.MockTransport(bedrock_handler),
    )
    assert bedrock.status()["region"] == "us-west-2"
    gen = bedrock.generate([ChatMessage(role="user", content="Hello Bedrock")])
    assert gen.content == "Bedrock Converse ready"
    assert gen.prompt_tokens == 42 and gen.completion_tokens == 12
    assert captured_headers["authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKIA_TEST_KEY_ID/")
    assert "us-west-2/bedrock/aws4_request" in captured_headers["authorization"]
    assert captured_headers["x-amz-security-token"] == "sts_temp_token"

    chunks = bedrock.stream_converse([ChatMessage(role="user", content="Stream")])
    assert chunks == ["Streamed ", "Nova OK"]
    bedrock.close()

    # Usage & cost tracking ledger.
    ledger = ProviderUsageLedger()
    summary = ledger.record(username="alice", provider_kind="bedrock", model="amazon.nova-pro-v1:0", generation=gen)
    assert summary["requests"] == 1 and summary["prompt_tokens"] == 42 and summary["estimated_cost_usd"] > 0

    # Cohere v2 native chat + rerank + Mistral via unified registry.
    def cohere_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/rerank"):
            return httpx.Response(200, json={"results": [{"index": 1, "relevance_score": 0.94}]})
        return httpx.Response(
            200,
            json={
                "message": {"content": [{"text": "Cohere v2 ok"}]},
                "usage": {"tokens": {"input_tokens": 10, "output_tokens": 4}},
            },
        )

    cohere = ProviderRegistry.build_provider(
        provider_kind="cohere",
        base_url="https://api.cohere.com/v2",
        model="command-a-03-2025",
        api_key="cohere-user-key",
        transport=httpx.MockTransport(cohere_handler),
    )
    cgen = cohere.generate([ChatMessage(role="user", content="Hi Cohere")])
    assert cgen.content == "Cohere v2 ok"
    cohere.close()

    reranked = cohere_rerank(
        api_key="cohere-user-key",
        query="spiking plasticity",
        documents=["unrelated doc", "STDP synapse rule"],
        transport=httpx.MockTransport(cohere_handler),
    )
    assert reranked[0]["index"] == 1


def test_task_router_and_capability_guarded_fallback() -> None:
    class _FailRate:
        def generate(self, messages, *, temperature=0.2, max_tokens=1200):
            raise ProviderRateLimitError("429 overloaded")

    class _OkTextOnly:
        def generate(self, messages, *, temperature=0.2, max_tokens=1200):
            return ChatMessage  # never reached in vision check

    class _OkCoding:
        def generate(self, messages, *, temperature=0.2, max_tokens=1200):
            from artificial_human.brain.providers.base import Generation

            return Generation(content="Patched safely", model="codestral-latest", prompt_tokens=15, completion_tokens=8)

    # Vision task MUST NOT fall back to text-only backup when vision primary fails.
    chain_vision = FallbackProviderChain([
        RegisteredProviderCandidate(
            provider_id="p_vis",
            provider_kind="gemini",
            model="gemini-2.5-flash",
            adapter=_FailRate(),  # type: ignore[arg-type]
            capabilities=ModelCapabilities(supports_vision=True, task_affinities=("vision", "general")),
        ),
        RegisteredProviderCandidate(
            provider_id="p_text",
            provider_kind="groq",
            model="llama-3.1-8b-instant",
            adapter=_OkTextOnly(),  # type: ignore[arg-type]
            capabilities=ModelCapabilities(supports_vision=False, task_affinities=("classification",)),
        ),
    ])
    with pytest.raises(ProviderRequestError, match="429 overloaded"):
        chain_vision.generate_with_fallback(
            task_type="vision",
            messages=[ChatMessage(role="user", content="Describe frame")],
            require_vision=True,
        )

    # Coding task falls back cleanly to Mistral/Codestral on rate limit.
    chain_code = FallbackProviderChain([
        RegisteredProviderCandidate(
            provider_id="p1",
            provider_kind="groq",
            model="llama-3.3-70b-versatile",
            adapter=_FailRate(),  # type: ignore[arg-type]
            is_default=True,
            capabilities=ModelCapabilities(task_affinities=("coding",)),
        ),
        RegisteredProviderCandidate(
            provider_id="p2",
            provider_kind="mistral",
            model="codestral-latest",
            adapter=_OkCoding(),
            capabilities=ModelCapabilities(task_affinities=("coding",)),
        ),
    ])
    gen, chosen, failures = chain_code.generate_with_fallback(
        task_type="coding",
        messages=[ChatMessage(role="user", content="Refactor loop")],
    )
    assert gen.content == "Patched safely" and chosen.provider_id == "p2" and len(failures) == 1


def test_user_owned_bitbucket_and_github_integrations_enforce_scopes_and_allowlists() -> None:
    # Excessive admin/delete scopes rejected.
    with pytest.raises(PermissionError, match="excessive Bitbucket admin"):
        BitbucketPermissions.from_scopes(["repository", "repository:admin"])

    def bb_handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if "/workspaces" in u:
            return httpx.Response(200, json={"values": [{"slug": "acme-team", "name": "Acme"}]})
        if "/repositories/acme-team/app/refs/branches" in u:
            return httpx.Response(201, json={"name": "feature/perf"})
        if u.endswith("/repositories/acme-team/app/src") and request.method == "POST":
            return httpx.Response(201, json={"hash": "abc123def"})
        if u.endswith("/repositories/acme-team/app/pullrequests") and request.method == "POST":
            return httpx.Response(
                201,
                json={"id": 12, "title": "Optimize cache", "links": {"html": {"href": "https://bitbucket.org/acme-team/app/pull-requests/12"}}},
            )
        if "/repositories/acme-team/app/src/main/src/main.py" in u:
            return httpx.Response(200, text="def main():\n    return 1\n")
        if "/repositories/acme-team/app/src/main/" in u:
            return httpx.Response(200, json={"values": [{"type": "commit_file", "path": "src/main.py"}]})
        if "/repositories/acme-team" in u:
            return httpx.Response(
                200,
                json={
                    "values": [
                        {"slug": "app", "full_name": "acme-team/app", "is_private": True, "mainbranch": {"name": "main"}, "links": {"html": {"href": "https://bitbucket.org/acme-team/app"}}},
                        {"slug": "secret", "full_name": "acme-team/secret", "is_private": True, "mainbranch": {"name": "main"}},
                    ]
                },
            )
        return httpx.Response(404)

    bb_ro = BitbucketCloudClient(
        access_token="bb_tok_1",
        permissions=BitbucketPermissions.from_scopes(["repository", "pullrequest"]),
        authorized_repos=("acme-team/app",),
        transport=httpx.MockTransport(bb_handler),
    )
    assert [r.full_name for r in bb_ro.list_repositories("acme-team")] == ["acme-team/app"]
    sources = bb_ro.fetch_file_tree_and_sources("acme-team", "app")
    assert "src/main.py" in sources
    with pytest.raises(PermissionError, match="authorized allowlist"):
        bb_ro.fetch_file_tree_and_sources("acme-team", "secret")
    with pytest.raises(PermissionError, match="repository:write"):
        bb_ro.create_branch("acme-team", "app", branch_name="b1", target_hash="deadbeef")
    bb_ro.close()

    bb_rw = BitbucketCloudClient(
        access_token="bb_tok_2",
        permissions=BitbucketPermissions.from_scopes(["repository", "pullrequest", "repository:write", "pullrequest:write"]),
        authorized_repos=("acme-team/app",),
        transport=httpx.MockTransport(bb_handler),
    )
    bb_rw.create_branch("acme-team", "app", branch_name="feature/perf", target_hash="deadbeef")
    sha = bb_rw.commit_files("acme-team", "app", branch="feature/perf", message="perf", files={"src/main.py": "def main():\n    return 2\n"})
    assert sha == "abc123def"
    pr = bb_rw.create_pull_request("acme-team", "app", title="Optimize cache", source_branch="feature/perf")
    assert pr.id == 12 and "bitbucket.org/acme-team/app" in pr.html_url
    bb_rw.close()

    # User GitHub client respects per-repo allowlist & non-owner repo scope.
    gh_ro = UserGitHubClient(
        token="ghu_user_token",
        permissions=UserGitHubPermissions(contents_write=False, pull_requests_write=False),
        authorized_repos=("alice-org/service-x",),
    )
    with pytest.raises(PermissionError, match="outside the user's authorized selection"):
        gh_ro.ingest_repository("aakashsiwach/artificial-human")
    gh_ro.close()


def test_multi_tenant_account_isolation_integrations_and_workspaces(tmp_path, monkeypatch) -> None:
    from artificial_human.auth import password_hash

    monkeypatch.setenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MONITOR_ONLY", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_INTERACTIVE_MODE", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_USERNAME", "creator")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_PASSWORD_HASH", password_hash("owner password is long enough"))
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_SESSION_SECRET", "multi-tenant-session-secret-32-chars!!")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_ACCOUNT_ENCRYPTION_KEY", "multi-tenant-encrypt-secret-32-chars!!")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_ACCOUNT_DB_PATH", str(tmp_path / "accounts.sqlite3"))
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_ORIGIN", "https://control.example")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_WEBAUTHN_RP_ID", "control.example")

    app = create_app(ArtificialOrganism(owner_id="creator", brain_provider=None))
    origin_hdr = {"Origin": "https://control.example"}

    alice = TestClient(app, base_url="https://control.example")
    bob = TestClient(app, base_url="https://control.example")

    assert alice.post("/accounts/register", headers=origin_hdr, json={"username": "alice_dev", "password": "AliceSecurePassword!1"}).status_code == 201
    assert bob.post("/accounts/register", headers=origin_hdr, json={"username": "bob_dev", "password": "BobSecurePassword!1"}).status_code == 201

    # Alice connects Amazon Bedrock & GitHub integration cleanly.
    p_resp = alice.post(
        "/settings/providers",
        headers=origin_hdr,
        json={
            "label": "Alice Bedrock",
            "provider_kind": "bedrock",
            "base_url": "https://bedrock-runtime.us-east-1.amazonaws.com",
            "model": "amazon.nova-pro-v1:0",
            "api_key": "AKIA_ALICE:alice_secret_key",
            "make_default": True,
        },
    )
    assert p_resp.status_code == 201

    i_resp = alice.post(
        "/integrations",
        headers=origin_hdr,
        json={
            "platform": "github",
            "account_login": "alice_gh",
            "access_token": "ghu_alice_secret_tok",
            "allowed_repos": ["alice_gh/billing-api"],
            "scopes": ["metadata:read", "contents:read"],
            "write_enabled": False,
        },
    )
    assert i_resp.status_code == 201
    alice_int_id = i_resp.json()["integration"]["id"]
    assert "ghu_alice_secret_tok" not in i_resp.text  # never return token to browser

    # Alice indexes and proposes a safe isolated patch for her own repo.
    idx_resp = alice.post(
        "/workspace/repositories/index",
        headers=origin_hdr,
        json={
            "repo_key": "alice_gh/billing-api",
            "files": {
                "src/billing.py": "def calc_fee(x: int) -> int:\n    return x * 2\n",
                "tests/test_billing.py": "from billing import calc_fee\ndef test_fee(): assert calc_fee(2)==4\n",
            },
        },
    )
    assert idx_resp.status_code == 200 and idx_resp.json()["symbol_count"] == 2

    patch_resp = alice.post(
        "/workspace/repositories/propose-patch",
        headers=origin_hdr,
        json={
            "repo_key": "alice_gh/billing-api",
            "goal": "Add docstring to calc_fee",
            "edits": {"src/billing.py": 'def calc_fee(x: int) -> int:\n    """Compute fee."""\n    return x * 2\n'},
        },
    )
    assert patch_resp.status_code == 200 and patch_resp.json()["security_passed"] is True
    assert "Compute fee" in patch_resp.json()["unified_diff"]

    # Bob CANNOT see, search, modify, or delete Alice's providers, integrations, repos, or audit logs.
    assert bob.get("/integrations").json()["integrations"] == []
    assert bob.get("/integrations/audit").json()["audit"] == []
    assert bob.get("/settings/providers").json()["providers"] == []
    assert bob.delete(f"/integrations/{alice_int_id}", headers=origin_hdr).status_code == 404
    assert bob.patch(f"/integrations/{alice_int_id}/permissions", headers=origin_hdr, json={"write_enabled": True}).status_code == 404
    assert bob.post("/workspace/repositories/search", headers=origin_hdr, json={"repo_key": "alice_gh/billing-api", "query": "calc_fee"}).status_code == 404
    # Cross-tenant restriction: non-owner cannot access private owner memory endpoints.
    assert alice.get("/memories").status_code == 403

    # TenantWorkspaceManager enforces direct programmatic isolation too.
    mgr = TenantWorkspaceManager()
    mgr.index_repository("alice_dev", repo_key="r1", files={"src/a.py": "def secret_algo():\n    return 1\n"})
    with pytest.raises(KeyError):
        mgr.search_repository("bob_dev", repo_key="r1", query="secret_algo")
