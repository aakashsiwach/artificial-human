from __future__ import annotations

import base64
import hashlib
import json

from fastapi.testclient import TestClient
import httpx
import pytest

from artificial_human.api import create_app
from artificial_human.auth import password_hash
from artificial_human.brain.providers.base import Generation
from artificial_human.development.learning_pr import (
    GitHubPullRequestPublisher,
    LearningProposalRegistry,
    PullRequestResult,
    apply_unified_diff_to_files,
)
from artificial_human.development.self_development import (
    EvaluationGap,
    SafeSelfDevelopment,
    SandboxEvidence,
)
from artificial_human.organism import ArtificialOrganism


def _make_sample_proposal(suffix: str = "1") -> tuple[SafeSelfDevelopment, object]:
    safe_dev = SafeSelfDevelopment()
    gap = EvaluationGap(
        benchmark_id=f"bench-{suffix}",
        metric="accuracy",
        observed=0.72,
        target=0.85,
        higher_is_better=True,
        evidence_digest=hashlib.sha256(f"digest-{suffix}".encode()).hexdigest(),
        failing_case_ids=("case-1",),
    )
    diff = (
        "diff --git a/src/artificial_human/sample.py b/src/artificial_human/sample.py\n"
        "--- a/src/artificial_human/sample.py\n"
        "+++ b/src/artificial_human/sample.py\n"
        "@@ -1,3 +1,3 @@\n"
        " def threshold() -> float:\n"
        "-    return 0.5\n"
        "+    return 0.75\n"
        " # end\n"
    )
    proposal = safe_dev.propose_from_gap(
        gap,
        f"Raise adaptive threshold hypothesis {suffix}",
        diff,
        ("pytest -q",),
        base_revision="a" * 40,
    )
    return safe_dev, proposal


def test_apply_unified_diff_modifies_existing_and_creates_new_files() -> None:
    diff = (
        "diff --git a/src/artificial_human/mod.py b/src/artificial_human/mod.py\n"
        "--- a/src/artificial_human/mod.py\n"
        "+++ b/src/artificial_human/mod.py\n"
        "@@ -1,3 +1,4 @@\n"
        " def value() -> int:\n"
        "-    return 1\n"
        "+    return 2\n"
        "+\n"
        " # tail\n"
        "diff --git a/src/artificial_human/new_helper.py b/src/artificial_human/new_helper.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/src/artificial_human/new_helper.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+def added() -> bool:\n"
        "+    return True\n"
    )
    result = apply_unified_diff_to_files(
        diff,
        {
            "src/artificial_human/mod.py": "def value() -> int:\n    return 1\n# tail\n",
            "src/artificial_human/new_helper.py": None,
        },
    )
    assert result["src/artificial_human/mod.py"] == "def value() -> int:\n    return 2\n\n# tail\n"
    assert result["src/artificial_human/new_helper.py"] == "def added() -> bool:\n    return True\n"


def test_apply_unified_diff_rejects_context_mismatch_and_path_traversal() -> None:
    bad_context_diff = (
        "diff --git a/src/artificial_human/sample.py b/src/artificial_human/sample.py\n"
        "--- a/src/artificial_human/sample.py\n"
        "+++ b/src/artificial_human/sample.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-wrong line\n"
        "+fixed line\n"
        " # end\n"
    )
    with pytest.raises(ValueError, match="mismatch"):
        apply_unified_diff_to_files(
            bad_context_diff,
            {"src/artificial_human/sample.py": "def f():\n    pass\n"},
        )

    traversal_diff = (
        "diff --git a/../escape.py b/../escape.py\n"
        "--- a/../escape.py\n"
        "+++ b/../escape.py\n"
        "@@ -1 +1 @@\n"
        "-x\n"
        "+y\n"
    )
    with pytest.raises(ValueError):
        apply_unified_diff_to_files(traversal_diff, {})


def test_learning_proposal_registry_bounds_and_pr_tracking() -> None:
    with pytest.raises(ValueError):
        LearningProposalRegistry(max_proposals=0)

    registry = LearningProposalRegistry(max_proposals=2)
    _, p1 = _make_sample_proposal("1")
    _, p2 = _make_sample_proposal("2")
    _, p3 = _make_sample_proposal("3")

    registry.record(p1)  # type: ignore[arg-type]
    registry.record(p2)  # type: ignore[arg-type]
    assert registry.get(p1.identifier) is not None  # type: ignore[attr-defined]

    registry.record(p3)  # type: ignore[arg-type]
    assert registry.get(p1.identifier) is None  # type: ignore[attr-defined]
    assert registry.get(p2.identifier) is not None  # type: ignore[attr-defined]
    assert registry.get(p3.identifier) is not None  # type: ignore[attr-defined]

    pr = PullRequestResult(
        proposal_id=p3.identifier,  # type: ignore[attr-defined]
        repository="owner/repo",
        branch=f"learning/{p3.identifier}",  # type: ignore[attr-defined]
        base_branch="main",
        pr_number=42,
        pr_url="https://github.com/owner/repo/pull/42",
        commit_sha="b" * 40,
        reviewers_requested=("owner",),
        merged=False,
    )
    registry.record_pr(pr)
    entries = registry.list_entries()
    assert entries[0]["status"] == "pr_opened_awaiting_merge"
    assert entries[0]["pull_request"]["number"] == 42
    assert entries[0]["pull_request"]["merged"] is False


def test_github_pr_publisher_creates_branch_commit_pr_and_requests_owner_review() -> None:
    _, proposal = _make_sample_proposal("gh")
    recorded_requests: list[tuple[str, str, dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        recorded_requests.append((request.method, str(request.url), body))
        path = request.url.path
        if request.method == "GET" and path.endswith("/git/ref/heads/main"):
            return httpx.Response(200, json={"object": {"sha": "1" * 40}})
        if request.method == "GET" and path.endswith("/git/commits/" + "1" * 40):
            return httpx.Response(200, json={"tree": {"sha": "2" * 40}})
        if request.method == "GET" and "/contents/src/artificial_human/sample.py" in path:
            raw = b"def threshold() -> float:\n    return 0.5\n# end\n"
            return httpx.Response(200, json={"content": base64.b64encode(raw).decode("ascii")})
        if request.method == "POST" and path.endswith("/git/trees"):
            return httpx.Response(201, json={"sha": "3" * 40})
        if request.method == "POST" and path.endswith("/git/commits"):
            return httpx.Response(201, json={"sha": "4" * 40})
        if request.method == "POST" and path.endswith("/git/refs"):
            return httpx.Response(201, json={"ref": body["ref"]})  # type: ignore[index]
        if request.method == "GET" and path.endswith("/pulls"):
            return httpx.Response(200, json=[])
        if request.method == "POST" and path.endswith("/pulls"):
            return httpx.Response(201, json={"number": 77, "html_url": "https://github.com/aakashsiwach/artificial-human/pull/77"})
        if request.method == "POST" and path.endswith("/issues/77/labels"):
            return httpx.Response(200, json=[])
        if request.method == "POST" and path.endswith("/pulls/77/requested_reviewers"):
            return httpx.Response(201, json={"requested_reviewers": [{"login": "aakashsiwach"}]})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    publisher = GitHubPullRequestPublisher(
        token="ghp_test_token",
        repository="aakashsiwach/artificial-human",
        base_branch="main",
        reviewers=("aakashsiwach",),
        transport=httpx.MockTransport(handler),
    )
    try:
        evidence = SandboxEvidence(
            proposal_id=proposal.identifier,  # type: ignore[attr-defined]
            base_revision=proposal.base_revision,  # type: ignore[attr-defined]
            results=(),
            verified=True,
            status="verified",
            failure_reason=None,
            evidence_digest=hashlib.sha256(b"ev-1234567890").hexdigest(),
        )
        result = publisher.create_pull_request(proposal, evidence=evidence)  # type: ignore[arg-type]
    finally:
        publisher.close()

    assert result.pr_number == 77
    assert result.merged is False
    assert result.branch == f"learning/{proposal.identifier}"  # type: ignore[attr-defined]
    assert result.reviewers_requested == ("aakashsiwach",)

    # Must NEVER attempt any merge endpoint.
    assert not any(path.endswith("/merge") for _, path, _ in recorded_requests)
    tree_reqs = [b for m, u, b in recorded_requests if m == "POST" and u.endswith("/git/trees")]
    assert len(tree_reqs) == 1
    assert "return 0.75" in tree_reqs[0]["tree"][0]["content"]  # type: ignore[index]


def test_learning_api_routes_proposal_generation_and_pr_creation(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("ARTIFICIAL_HUMAN_PR_AUTOMATION_ENABLED", raising=False)
    monkeypatch.delenv("ARTIFICIAL_HUMAN_GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("ARTIFICIAL_HUMAN_GITHUB_REPO", raising=False)

    class _FakeDiffProvider:
        def generate(self, messages, **kwargs) -> Generation:
            return Generation(
                text=(
                    '{"hypothesis": "Tune sample helper", '
                    '"diff": "diff --git a/src/artificial_human/organism.py b/src/artificial_human/organism.py\\n'
                    '--- a/src/artificial_human/organism.py\\n'
                    '+++ b/src/artificial_human/organism.py\\n'
                    '@@ -1,2 +1,2 @@\\n'
                    '-# placeholder\\n'
                    '+# tuned\\n'
                    ' from __future__ import annotations\\n", '
                    '"rollback_strategy": "Revert learning commit"}'
                ),
                model="fake-provider",
                provider="fake",
            )

    organism = ArtificialOrganism(owner_id="owner", brain_provider=_FakeDiffProvider(), database_path=tmp_path / "learn.sqlite3")
    client = TestClient(create_app(organism))

    status = client.get("/development/learning")
    assert status.status_code == 200
    body = status.json()
    assert body["pr_publisher"]["configured"] is False
    assert body["pr_publisher"]["auto_merge"] is False
    assert body["proposals"] == []

    # Generate a proposal using measured noise-floor endpoint (either creates proposal or returns threshold decision cleanly).
    measured = client.post("/development/proposals/from-learning", json={"mode": "measured_gap"})
    assert measured.status_code == 201
    assert "created" in measured.json()

    # Record a verified proposal directly for create-pr testing.
    _, sample = _make_sample_proposal("api")
    organism.learning_proposals.record(sample)  # type: ignore[arg-type]
    pid = sample.identifier  # type: ignore[attr-defined]

    # Fails with 503 until PR automation is configured.
    disabled = client.post(f"/development/proposals/{pid}/create-pr", json={})
    assert disabled.status_code == 503

    # Missing proposal returns 404.
    missing = client.post("/development/proposals/does-not-exist/create-pr", json={})
    assert missing.status_code == 404

    # When configured via mock GitHub transport, creates PR for owner review without merging.
    def mock_gh(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and "/git/ref/heads/" in path:
            return httpx.Response(200, json={"object": {"sha": "1" * 40}})
        if request.method == "GET" and "/git/commits/" in path:
            return httpx.Response(200, json={"tree": {"sha": "2" * 40}})
        if request.method == "GET" and "/contents/" in path:
            raw = b"def threshold() -> float:\n    return 0.5\n# end\n"
            return httpx.Response(200, json={"content": base64.b64encode(raw).decode("ascii")})
        if request.method == "POST" and path.endswith("/git/trees"):
            return httpx.Response(201, json={"sha": "3" * 40})
        if request.method == "POST" and path.endswith("/git/commits"):
            return httpx.Response(201, json={"sha": "4" * 40})
        if request.method == "POST" and path.endswith("/git/refs"):
            return httpx.Response(201, json={"ref": "refs/heads/learning/" + pid})
        if request.method == "GET" and path.endswith("/pulls"):
            return httpx.Response(200, json=[])
        if request.method == "POST" and path.endswith("/pulls"):
            return httpx.Response(201, json={"number": 91, "html_url": "https://github.com/aakashsiwach/artificial-human/pull/91"})
        if request.method == "POST" and "/labels" in path:
            return httpx.Response(200, json=[])
        if request.method == "POST" and "/requested_reviewers" in path:
            return httpx.Response(201, json={})
        raise AssertionError(f"Unexpected call {request.method} {path}")

    monkeypatch.setattr(
        GitHubPullRequestPublisher,
        "from_env",
        classmethod(
            lambda cls: cls(
                token="ghp_test",
                repository="aakashsiwach/artificial-human",
                reviewers=("aakashsiwach",),
                transport=httpx.MockTransport(mock_gh),
            )
        ),
    )
    created_pr = client.post(f"/development/proposals/{pid}/create-pr", json={})
    assert created_pr.status_code == 201
    pr_payload = created_pr.json()
    assert pr_payload["merged"] is False
    assert pr_payload["pull_request"]["number"] == 91
    assert pr_payload["pull_request"]["url"] == "https://github.com/aakashsiwach/artificial-human/pull/91"

    updated_list = client.get("/development/learning").json()["proposals"]
    matched = [item for item in updated_list if item["identifier"] == pid]
    assert matched and matched[0]["status"] == "pr_opened_awaiting_merge"


def test_non_owner_public_users_cannot_access_learning_pr_routes(monkeypatch, tmp_path) -> None:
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

    client = TestClient(create_app(ArtificialOrganism(owner_id="creator", brain_provider=None)),
                        base_url="https://control.example")
    signup = client.post(
        "/accounts/register",
        headers={"Origin": "https://control.example"},
        json={"username": "guest_dev", "password": "a long enough user password"},
    )
    assert signup.status_code == 201

    assert client.get("/development/learning").status_code == 403
    assert client.post(
        "/development/proposals/from-learning",
        headers={"Origin": "https://control.example"},
        json={"mode": "measured_gap"},
    ).status_code == 403
    assert client.post(
        "/development/proposals/prop-123/create-pr",
        headers={"Origin": "https://control.example"},
        json={},
    ).status_code == 403
