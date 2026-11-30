from __future__ import annotations

import hashlib
import json

from fastapi.testclient import TestClient
import httpx
import pytest

from artificial_human.accounts import AccountError, AccountStore
from artificial_human.api import create_app
from artificial_human.development.learning_pr import (
    GitHubPullRequestPublisher,
    LearningProposalRegistry,
)
from artificial_human.development.self_development import (
    EvaluationGap,
    SafeSelfDevelopment,
    SandboxEvidence,
)
from artificial_human.organism import ArtificialOrganism


def _sample_proposal(suffix: str = "verify"):
    safe_dev = SafeSelfDevelopment()
    gap = EvaluationGap(
        benchmark_id=f"bench-{suffix}",
        metric="accuracy",
        observed=0.70,
        target=0.88,
        higher_is_better=True,
        evidence_digest=hashlib.sha256(f"ev-{suffix}".encode()).hexdigest(),
        failing_case_ids=("c1",),
    )
    diff = (
        "diff --git a/src/artificial_human/sample.py b/src/artificial_human/sample.py\n"
        "--- a/src/artificial_human/sample.py\n"
        "+++ b/src/artificial_human/sample.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-x = 1\n"
        "+x = 2\n"
    )
    return safe_dev.propose_from_gap(
        gap,
        f"Verified fix {suffix}",
        diff,
        ("pytest -q",),
        base_revision="b" * 40,
    )


def test_self_learning_pr_blocks_unverified_sandbox_handles_github_perm_error_and_persists(tmp_path, monkeypatch) -> None:
    store_file = tmp_path / "proposals.json"
    proposal = _sample_proposal("persist")
    bad_evidence = SandboxEvidence(
        proposal_id=proposal.identifier,
        base_revision=proposal.base_revision,
        results=(),
        verified=False,
        status="failed",
        failure_reason="pytest exited with 1",
        evidence_digest=hashlib.sha256(b"bad").hexdigest(),
    )

    # 1. Registry blocks approving failed sandbox evidence.
    reg = LearningProposalRegistry(storage_path=store_file)
    reg.record(proposal, evidence=bad_evidence)
    with pytest.raises(ValueError, match="unverified sandbox evidence"):
        reg.approve(proposal.identifier, approval_reference="owner-check")

    # 2. Publisher blocks opening PR when sandbox failed.
    publisher = GitHubPullRequestPublisher(
        token="ghp_test",
        repository="aakashsiwach/artificial-human",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={})),
    )
    with pytest.raises(ValueError, match="sandbox verification failed"):
        publisher.create_pull_request(proposal, evidence=bad_evidence)
    publisher.close()

    # 3. GitHub 403 permission error surfaces clearly without silent fallback.
    perm_denied = GitHubPullRequestPublisher(
        token="ghp_readonly",
        repository="aakashsiwach/artificial-human",
        transport=httpx.MockTransport(lambda req: httpx.Response(403, json={"message": "Resource not accessible by integration"})),
    )
    with pytest.raises(RuntimeError, match="HTTP 403"):
        perm_denied.create_pull_request(proposal)
    perm_denied.close()

    # 4. Good evidence -> approval -> persisted across fresh registry restart.
    good_evidence = SandboxEvidence(
        proposal_id=proposal.identifier,
        base_revision=proposal.base_revision,
        results=(),
        verified=True,
        status="verified",
        failure_reason=None,
        evidence_digest=hashlib.sha256(b"good").hexdigest(),
    )
    reg.record(proposal, evidence=good_evidence)
    approval = reg.approve(proposal.identifier, approval_reference="owner:aakash:pr-ok")
    assert approval.proposal_digest == proposal.patch_digest

    reloaded = LearningProposalRegistry(storage_path=store_file)
    assert reloaded.get(proposal.identifier) is not None
    assert reloaded.approval_for(proposal.identifier) == approval
    entries = reloaded.list_entries()
    assert entries[0]["owner_approved"] is True
    assert entries[0]["sandbox_verified"] is True

    # 5. API approval endpoint works behind auth.
    monkeypatch.setenv("ARTIFICIAL_HUMAN_PROPOSAL_STORE_PATH", str(store_file))
    client = TestClient(create_app(ArtificialOrganism(owner_id="aakash", brain_provider=None)))
    resp = client.post(
        f"/development/proposals/{proposal.identifier}/approve",
        json={"decision": "approved", "note": "owner reviewed diff"},
    )
    assert resp.status_code == 200
    assert resp.json()["approved"] is True


def test_end_to_end_vision_and_audio_numeric_sensory_pipeline_drives_runtime() -> None:
    organism = ArtificialOrganism(owner_id="sensory-owner", brain_provider=None)
    client = TestClient(create_app(organism))
    consent_id = client.post("/consents", json={"purpose": "sensory_perception"}).json()["id"]

    vision = client.post(
        "/perception/features",
        json={
            "modality": "vision",
            "features": [0.2, 0.4, 0.6, 0.8],
            "timestamp_ms": 1000,
            "confidence": 0.9,
            "consent_id": consent_id,
            "source": "browser_local_4x4_luminance",
        },
    )
    assert vision.status_code == 201 and vision.json()["accepted"] is True

    audio = client.post(
        "/perception/features",
        json={
            "modality": "audition",
            "features": [0.15, 0.35, 0.5],
            "timestamp_ms": 1050,
            "confidence": 0.85,
            "consent_id": consent_id,
            "source": "browser_local_webaudio_stats",
        },
    )
    assert audio.status_code == 201 and audio.json()["accepted"] is True

    ticks = organism.runtime.run_ticks(2)
    assert sum(t.events_processed for t in ticks) == 2
    assert organism.organism_loop.activity_controller.snapshot()["steps_measured"] >= 2
    assert client.get("/perception/status").json()["processed_events"] >= 2


def test_persistent_memory_accounts_encryption_and_durability_status(tmp_path, monkeypatch) -> None:
    volume = tmp_path / "persistent_volume"
    volume.mkdir()
    db_file = volume / "organism.sqlite3"
    acc_file = volume / "accounts.sqlite3"
    prop_file = volume / "proposals.json"
    enc_key = "persistent-encryption-key-at-least-32-chars!"
    sess_secret = "persistent-session-secret-at-least-32-chars!"

    monkeypatch.setenv("ARTIFICIAL_HUMAN_PERSISTENT_VOLUME", str(volume))
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MEMORY_BACKEND", "sqlite")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_DB_PATH", str(db_file))
    monkeypatch.setenv("ARTIFICIAL_HUMAN_ACCOUNT_DB_PATH", str(acc_file))
    monkeypatch.setenv("ARTIFICIAL_HUMAN_PROPOSAL_STORE_PATH", str(prop_file))
    monkeypatch.setenv("ARTIFICIAL_HUMAN_ACCOUNT_ENCRYPTION_KEY", enc_key)
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_SESSION_SECRET", sess_secret)
    monkeypatch.delenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", raising=False)

    org1 = ArtificialOrganism(owner_id="aakash", database_path=db_file)
    durability = org1.deployment_durability_status()
    assert durability["memory_persistence"]["mode"] == "durable"
    assert durability["account_db_durable"] is True
    assert durability["encryption_key_configured"] is True
    assert durability["session_secret_configured"] is True
    assert durability["proposal_store_durable"] is True

    # Account DB & encrypted API keys survive restart with same key, and reject rotated wrong key.
    acc1 = AccountStore(acc_file, enc_key)
    acc1.register("devuser", "A very long secure password 123")
    acc1.add_provider(
        "devuser",
        label="Gemini Flash",
        provider_kind="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-flash",
        api_key="test-gemini-secret-key",
        make_default=True,
    )
    del acc1

    acc2 = AccountStore(acc_file, enc_key)
    restored = acc2.get_provider_credentials("devuser")
    assert restored is not None and restored["api_key"] == "test-gemini-secret-key"

    acc_wrong_key = AccountStore(acc_file, "wrong-rotated-encryption-key-32-chars!")
    with pytest.raises((AccountError, ValueError)):
        acc_wrong_key.get_provider_credentials("devuser")

    client = TestClient(create_app(org1))
    api_durability = client.get("/monitor/durability")
    assert api_durability.status_code == 200
    assert json.loads(api_durability.text)["account_db_durable"] is True
