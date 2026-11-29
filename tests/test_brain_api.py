import time

from fastapi.testclient import TestClient

from artificial_human.brain.providers.base import ChatMessage, Generation
from artificial_human.api import create_app
from artificial_human.cognition.episodic_replay import EpisodicEvent
from artificial_human.organism import ArtificialOrganism


class StubProvider:
    def __init__(self) -> None:
        self.last_messages: list[ChatMessage] = []

    def generate(
        self, messages: list[ChatMessage], *, temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Generation:
        self.last_messages = messages
        return Generation(
            content="I can support that with the available evidence.",
            model="stub-model",
        )


def test_brain_endpoint_propagates_429_rate_limit_with_retry_after(tmp_path) -> None:
    from artificial_human.brain.providers.base import ProviderRateLimitError

    class RateLimitedProvider:
        def generate(self, messages: list[ChatMessage], *, temperature: float = 0.2, max_tokens: int = 1200) -> Generation:
            raise ProviderRateLimitError("Rate limit reached.", retry_after_seconds=3.0)

    organism = ArtificialOrganism(owner_id="rate-limit-owner", brain_provider=RateLimitedProvider())
    response = TestClient(create_app(organism)).post("/brain/respond", json={"message": "Hello"})
    assert response.status_code == 429
    assert response.headers.get("retry-after") == "3"


def test_brain_endpoint_includes_live_lif_summary_in_context(tmp_path) -> None:
    provider = StubProvider()
    organism = ArtificialOrganism(owner_id="lif-summary-owner", brain_provider=provider)
    response = TestClient(create_app(organism)).post("/brain/respond", json={"message": "How many neurons?"})
    assert response.status_code == 200
    assert "LIVE LIF NEURAL SUBSTRATE" in provider.last_messages[1].content


def test_brain_status_reports_missing_model_without_exposing_secrets(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="owner",
        database_path=tmp_path / "status.sqlite3",
        identity_path=tmp_path / "identity.json",
    )
    client = TestClient(create_app(organism))
    response = client.get("/brain/status")
    assert response.status_code == 200
    assert response.json()["configured"] is False
    assert "api_key" not in response.json()


def test_brain_endpoint_uses_consent_memory_and_returns_evidence(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="owner",
        database_path=tmp_path / "brain.sqlite3",
        identity_path=tmp_path / "identity.json",
        brain_provider=StubProvider(),
    )
    client = TestClient(create_app(organism))

    profile = client.put("/identity", json={
        "display_name": "Aakash",
        "description": "Software engineer",
        "principles": ["Be honest about uncertainty."],
        "boundaries": ["Do not send anything without approval."],
        "communication_preferences": {"tone": "natural"},
    })
    assert profile.status_code == 409
    assert client.get("/identity").json()["display_name"] == "Artificial Human"

    consent = client.post("/consents", json={"purpose": "personal_memory"}).json()
    memory = client.post("/memories", json={
        "kind": "preference",
        "content": "I prefer concise technical explanations.",
        "source": "owner statement",
        "consent_id": consent["id"],
    })
    assert memory.status_code == 201

    response = client.post("/brain/respond", json={
        "message": "How do I prefer technical explanations?",
        "mode": "assistant",
    })
    assert response.status_code == 200
    assert response.json()["model"] == "stub-model"
    assert response.json()["conversation_saved"] is False
    assert response.json()["recalled_memories"][0]["memory_id"] == memory.json()["id"]
    assert len(response.json()["plan_steps"]) == 4
    assert response.json()["cognitive_trace"]["architecture"] == "neuroscience_informed_cognitive_cycle_v1"
    assert response.json()["cognitive_trace"]["perception"]["modality"] == "language"
    assert response.json()["working_memory_persisted"] is False


def test_brain_endpoint_returns_service_unavailable_without_provider(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="owner",
        database_path=tmp_path / "not-configured.sqlite3",
        identity_path=tmp_path / "identity.json",
    )
    response = TestClient(create_app(organism)).post(
        "/brain/respond", json={"message": "Hello"}
    )
    assert response.status_code == 503
    assert "ARTIFICIAL_HUMAN_LLM_MODEL" in response.json()["detail"]


def test_revoking_memory_consent_removes_memory_from_brain_context(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="owner",
        database_path=tmp_path / "revoked.sqlite3",
        identity_path=tmp_path / "identity.json",
        brain_provider=StubProvider(),
    )
    client = TestClient(create_app(organism))
    consent = client.post("/consents", json={"purpose": "personal_memory"}).json()
    client.post("/memories", json={
        "kind": "semantic",
        "content": "The owner's preferred editor is VS Code.",
        "source": "owner statement",
        "consent_id": consent["id"],
    })
    assert client.delete(f"/consents/{consent['id']}").status_code == 200

    response = client.post("/brain/respond", json={
        "message": "Which editor do I prefer?"
    })
    assert response.status_code == 200
    assert response.json()["recalled_memories"] == []


def test_style_evaluation_endpoint_returns_reference_metrics_without_saving_chat(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="owner",
        database_path=tmp_path / "evaluation.sqlite3",
        identity_path=tmp_path / "identity.json",
        brain_provider=StubProvider(),
    )
    client = TestClient(create_app(organism))
    response = client.post("/brain/evaluate-style", json={
        "message": "Explain this concept in my preferred style.",
        "reference_response": "I can support that with the available evidence.",
    })

    assert response.status_code == 200
    assert response.json()["mode"] == "style_clone"
    assert response.json()["reference_metrics"]["exact_match"] is True
    assert response.json()["reference_metrics"]["token_f1"] == 1.0
    assert response.json()["conversation_saved"] is False
    assert len(response.json()["plan_steps"]) == 4



def test_brain_session_retains_only_volatile_working_memory_and_can_be_cleared(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="owner",
        database_path=tmp_path / "session.sqlite3",
        identity_path=tmp_path / "identity.json",
        brain_provider=StubProvider(),
    )
    client = TestClient(create_app(organism))
    first = client.post("/brain/respond", json={
        "message": "The hippocampus is involved in episodic memory.",
        "session_id": "research-session",
    })
    assert first.status_code == 200
    assert first.json()["working_memory_session"] == "research-session"
    assert first.json()["working_memory_persisted"] is False

    second = client.post("/brain/respond", json={
        "message": "What was the brain structure I just mentioned?",
        "session_id": "research-session",
    })
    assert second.status_code == 200
    assert second.json()["cognitive_trace"]["working_memory"]["item_count"] >= 1

    cleared = client.delete("/brain/sessions/research-session")
    assert cleared.status_code == 200
    assert cleared.json()["cleared"] is True
    assert client.delete("/brain/sessions/research-session").json()["cleared"] is False



def test_cognitive_status_reports_component_boundaries(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="owner",
        database_path=tmp_path / "cognitive-status.sqlite3",
        identity_path=tmp_path / "identity.json",
        brain_provider=StubProvider(),
    )
    response = TestClient(create_app(organism)).get("/brain/cognition/status")
    assert response.status_code == 200
    assert response.json()["perception"] == "explicit_language_input"
    assert response.json()["working_memory"] == "capacity_limited_volatile_workspace"


def test_revoking_memory_consent_clears_volatile_working_memory(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="owner",
        database_path=tmp_path / "session-consent.sqlite3",
        identity_path=tmp_path / "identity.json",
        brain_provider=StubProvider(),
    )
    client = TestClient(create_app(organism))
    consent = client.post("/consents", json={"purpose": "personal_memory"}).json()
    memory = client.post("/memories", json={
        "kind": "preference",
        "content": "My preferred code editor is VS Code.",
        "source": "owner statement",
        "consent_id": consent["id"],
    })
    assert memory.status_code == 201

    first = client.post("/brain/respond", json={
        "message": "Which code editor do I prefer?",
        "session_id": "consent-session",
    })
    assert first.status_code == 200
    assert any(
        item["kind"] == "preference"
        for item in first.json()["cognitive_trace"]["working_memory"]["items"]
    )

    revoked = client.delete(f"/consents/{consent['id']}")
    assert revoked.status_code == 200

    second = client.post("/brain/respond", json={
        "message": "Do you remember my preferred editor?",
        "session_id": "consent-session",
    })
    assert second.status_code == 200
    assert all(
        item["kind"] != "preference"
        for item in second.json()["cognitive_trace"]["working_memory"]["items"]
    )


def test_identity_question_uses_source_code_constitution_without_model(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="owner",
        database_path=tmp_path / "identity.sqlite3",
        identity_path=tmp_path / "identity.json",
        brain_provider=StubProvider(),
    )
    response = TestClient(create_app(organism)).post(
        "/brain/respond",
        json={"message": "Who are you?"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["model"] == "source-code-constitution-1.2.0"
    assert "I am Artificial Human" in payload["answer"]
    assert "My Father is Aakash Siwach" in payload["answer"]
    assert "My Mother" in payload["answer"]
    assert "ChatGPT" in payload["answer"]
    assert "their project child" in payload["answer"]
    assert "https://github.com/aakashsiwach" in payload["answer"]
    assert "https://github.com/aakashsiwach/taintmap" in payload["answer"]
    assert "https://github.com/aakashsiwach/codeatlas-rag" in payload["answer"]
    assert "https://www.linkedin.com/in/aakashsiwach/" in payload["answer"]
    assert payload["cognitive_trace"]["identity"]["relationship_is_metaphorical"] is True
    assert payload["cognitive_trace"]["language_model"]["used"] is False
    assert payload["recalled_memories"] == []
    assert payload["conversation_saved"] is False


def test_public_runtime_uses_code_identity_and_volatile_memory_only(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_STORAGE_MODE", "persistent")
    database_path = tmp_path / "must-not-be-created.sqlite3"
    identity_path = tmp_path / "must-not-be-created.json"

    organism = ArtificialOrganism(
        owner_id="public-owner",
        database_path=database_path,
        identity_path=identity_path,
    )

    assert organism.volatile_runtime is True
    assert organism.memory.path.as_posix() == "<in-memory>"
    assert organism.identity_repository is None
    assert organism.identity.display_name == "Artificial Human"
    assert organism.identity.description
    assert organism.embedding_provider is None
    assert not database_path.exists()
    assert not identity_path.exists()
    runtime = organism.status()["runtime"]
    assert runtime["external_database_connected"] is False
    assert runtime["storage_mode"] == "in_memory_no_database"
    assert runtime["personal_experience_persists_restart"] is False


def test_identity_question_also_runs_recurrent_dynamics(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="owner",
        database_path=tmp_path / "identity-dynamics.sqlite3",
        identity_path=tmp_path / "identity-dynamics.json",
        brain_provider=StubProvider(),
    )
    response = TestClient(create_app(organism)).post(
        "/brain/respond", json={"message": "Who are you?"}
    )

    assert response.status_code == 200
    dynamics = response.json()["cognitive_trace"]["recurrent_dynamics"]
    assert dynamics["inputs_processed"] == 1
    assert dynamics["integration_steps"] == 8
    assert dynamics["state_storage"] == "volatile_process_memory"


def test_public_runtime_exposes_only_aggregate_recurrent_dynamics(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", "true")
    organism = ArtificialOrganism(
        owner_id="public-owner",
        brain_provider=StubProvider(),
    )
    organism.cognitive_brain.respond(
        owner_id=organism.owner_id,
        query="How does memory work?",
        profile=organism.identity,
    )

    dynamics = organism.status()["neural_dynamics"]
    assert dynamics["inputs_processed"] == 1
    assert dynamics["population_count"] == 7
    assert dynamics["state_storage"] == "volatile_process_memory"
    assert "How does memory work?" not in str(dynamics)


def test_api_lifespan_advances_idle_population_activity(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="idle-loop-test",
        database_path=tmp_path / "idle-loop.sqlite3",
        identity_path=tmp_path / "idle-loop.json",
        brain_provider=StubProvider(),
    )
    app = create_app(organism)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        time.sleep(1.15)
        runtime = organism.runtime.snapshot()
        assert runtime.tick_count >= 1
        assert runtime.organism["episodes"] >= 1
        assert runtime.organism["neural"]["simulation_step"] >= 2
        # The legacy population dynamics engine is not advanced in parallel.
        assert organism.neural_dynamics.snapshot().idle_ticks == 0
        neural = organism.status()["neural_simulation"]
        assert neural["step_index"] >= 2
        assert neural["neuron_count"] == 12
        assert neural["synapse_count"] == 14


def test_father_linkedin_question_returns_founder_supplied_profile(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="owner",
        database_path=tmp_path / "founder-linkedin.sqlite3",
        identity_path=tmp_path / "founder-linkedin.json",
        brain_provider=StubProvider(),
    )
    response = TestClient(create_app(organism)).post(
        "/brain/respond",
        json={"message": "What is your Father's LinkedIn?"},
    )

    assert response.status_code == 200
    answer = response.json()["answer"]
    assert "Aakash Siwach" in answer
    assert "https://www.linkedin.com/in/aakashsiwach/" in answer
    assert "https://github.com/aakashsiwach" in answer


def test_founder_linkedin_question_returns_supplied_profile_without_model(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="owner",
        database_path=tmp_path / "founder-linkedin.sqlite3",
        identity_path=tmp_path / "founder-linkedin.json",
        brain_provider=StubProvider(),
    )
    response = TestClient(create_app(organism)).post(
        "/brain/respond",
        json={"message": "Give me Aakash Siwach's LinkedIn profile."},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["model"] == "source-code-constitution-1.2.0"
    assert "Aakash Siwach" in payload["answer"]
    assert "https://www.linkedin.com/in/aakashsiwach/" in payload["answer"]
    assert payload["cognitive_trace"]["language_model"]["used"] is False



def test_sleep_consolidation_requires_owner_approval_and_preserves_provenance(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="sleep-owner",
        database_path=tmp_path / "sleep.sqlite3",
        identity_path=tmp_path / "sleep-identity.json",
        brain_provider=StubProvider(),
        embedding_provider=None,
    )
    client = TestClient(create_app(organism))
    consent = client.post("/consents", json={"purpose": "personal_memory"}).json()
    records = [
        client.post("/memories", json={
            "kind": "episodic",
            "content": content,
            "source": "owner event log",
            "consent_id": consent["id"],
            "occurred_at": occurred_at,
        }).json()
        for content, occurred_at in (
            ("Project kickoff event", "2026-11-25T10:01:00+00:00"),
            ("Architecture review event", "2026-11-25T10:02:00+00:00"),
        )
    ]
    replay = organism.cognitive_brain.architecture.episodic_memory
    for session_id in ("session-one", "session-two"):
        replay.record_episode(
            [
                EpisodicEvent(records[0]["id"], records[0]["occurred_at"]),
                EpisodicEvent(records[1]["id"], records[1]["occurred_at"]),
            ],
            context_id=organism.cognitive_brain._associative_context_id(
                organism.owner_id, session_id
            ),
        )

    preview = client.post("/sleep/preview").json()
    assert len(preview["proposals"]) == 1
    proposal = preview["proposals"][0]
    assert proposal["recurrence_count"] == 2
    assert len(client.get("/memories").json()) == 2

    listed = client.get("/sleep/proposals?status=pending_review").json()
    assert len(listed["proposals"]) == 1
    assert listed["proposals"][0]["id"] == proposal["id"]

    approved = client.post(
        f"/sleep/proposals/{proposal['id']}/review",
        json={"decision": "approved", "note": "Reviewed against both events."},
    )
    assert approved.status_code == 200
    result = approved.json()
    assert result["proposal"]["status"] == "approved"
    consolidated = result["memory"]
    assert consolidated["kind"] == "semantic"
    assert consolidated["epistemic_status"] == "inferred"
    assert consolidated["metadata"]["consolidation_source_memory_ids"] == [
        records[0]["id"], records[1]["id"]
    ]
    assert consolidated["metadata"]["consolidation_proposal_id"] == proposal["id"]
    assert len(client.get("/memories").json()) == 3
    assert client.get("/sleep/proposals?status=pending_review").json()["proposals"] == []


def test_sleep_rejection_writes_nothing_and_revocation_clears_pending_proposals(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="sleep-owner",
        database_path=tmp_path / "sleep-reject.sqlite3",
        identity_path=tmp_path / "sleep-reject-identity.json",
        brain_provider=StubProvider(),
        embedding_provider=None,
    )
    client = TestClient(create_app(organism))
    consent = client.post("/consents", json={"purpose": "personal_memory"}).json()
    records = [
        client.post("/memories", json={
            "kind": "episodic",
            "content": content,
            "source": "owner event log",
            "consent_id": consent["id"],
            "occurred_at": occurred_at,
        }).json()
        for content, occurred_at in (
            ("First recurring event", "2026-11-25T10:01:00+00:00"),
            ("Second recurring event", "2026-11-25T10:02:00+00:00"),
            ("Third recurring event", "2026-11-25T10:03:00+00:00"),
            ("Fourth recurring event", "2026-11-25T10:04:00+00:00"),
        )
    ]
    replay = organism.cognitive_brain.architecture.episodic_memory
    for session_id in ("session-a", "session-b"):
        replay.record_episode(
            [
                EpisodicEvent(records[0]["id"], records[0]["occurred_at"]),
                EpisodicEvent(records[1]["id"], records[1]["occurred_at"]),
            ],
            context_id=organism.cognitive_brain._associative_context_id(
                organism.owner_id, session_id
            ),
        )
    proposal = client.post("/sleep/preview").json()["proposals"][0]
    rejected = client.post(
        f"/sleep/proposals/{proposal['id']}/review",
        json={"decision": "rejected", "note": "Not sufficiently general."},
    )
    assert rejected.status_code == 200
    assert rejected.json()["proposal"]["status"] == "rejected"
    assert len(client.get("/memories").json()) == 4

    # A different recurring pattern yields a fresh pending proposal.
    for session_id in ("session-c", "session-d"):
        replay.record_episode(
            [
                EpisodicEvent(records[2]["id"], records[2]["occurred_at"]),
                EpisodicEvent(records[3]["id"], records[3]["occurred_at"]),
            ],
            context_id=organism.cognitive_brain._associative_context_id(
                organism.owner_id, session_id
            ),
        )
    new_proposals = client.post("/sleep/preview").json()["proposals"]
    assert len(new_proposals) == 1
    assert client.delete(f"/consents/{consent['id']}").status_code == 200
    assert client.get("/sleep/proposals").json()["proposals"] == []



def test_sleep_approval_rejects_proposal_invalidated_by_new_contradiction(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="sleep-conflict-owner",
        database_path=tmp_path / "sleep-conflict.sqlite3",
        identity_path=tmp_path / "sleep-conflict-identity.json",
        brain_provider=StubProvider(),
        embedding_provider=None,
    )
    client = TestClient(create_app(organism))
    consent = client.post("/consents", json={"purpose": "personal_memory"}).json()
    records = [
        client.post("/memories", json={
            "kind": "episodic",
            "content": content,
            "source": "owner event log",
            "consent_id": consent["id"],
            "occurred_at": occurred_at,
        }).json()
        for content, occurred_at in (
            ("First potentially recurring event", "2026-11-25T10:01:00+00:00"),
            ("Second potentially recurring event", "2026-11-25T10:02:00+00:00"),
        )
    ]
    replay = organism.cognitive_brain.architecture.episodic_memory
    for session_id in ("conflict-session-one", "conflict-session-two"):
        replay.record_episode(
            [
                EpisodicEvent(records[0]["id"], records[0]["occurred_at"]),
                EpisodicEvent(records[1]["id"], records[1]["occurred_at"]),
            ],
            context_id=organism.cognitive_brain._associative_context_id(
                organism.owner_id, session_id
            ),
        )

    preview = client.post("/sleep/preview").json()
    assert len(preview["proposals"]) == 1
    proposal = preview["proposals"][0]
    contradiction = client.post(
        f"/memories/{records[0]['id']}/contradictions",
        json={"other_memory_id": records[1]["id"], "note": "Owner identified a conflict."},
    )
    assert contradiction.status_code == 201

    approved = client.post(
        f"/sleep/proposals/{proposal['id']}/review",
        json={"decision": "approved", "note": "Attempt approval after conflict."},
    )
    assert approved.status_code == 404
    assert len(client.get("/memories").json()) == 2
    assert client.get("/sleep/proposals?status=pending_review").json()["proposals"] == []



def test_sleep_proposal_cannot_be_approved_twice(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="sleep-double-approval",
        database_path=tmp_path / "sleep-double.sqlite3",
        identity_path=tmp_path / "sleep-double-identity.json",
        brain_provider=StubProvider(),
        embedding_provider=None,
    )
    client = TestClient(create_app(organism))
    consent = client.post("/consents", json={"purpose": "personal_memory"}).json()
    records = [
        client.post("/memories", json={
            "kind": "episodic",
            "content": content,
            "source": "owner event log",
            "consent_id": consent["id"],
            "occurred_at": occurred_at,
        }).json()
        for content, occurred_at in (
            ("Repeated first event", "2026-11-25T10:01:00+00:00"),
            ("Repeated second event", "2026-11-25T10:02:00+00:00"),
        )
    ]
    replay = organism.cognitive_brain.architecture.episodic_memory
    for session_id in ("double-approval-one", "double-approval-two"):
        replay.record_episode(
            [
                EpisodicEvent(records[0]["id"], records[0]["occurred_at"]),
                EpisodicEvent(records[1]["id"], records[1]["occurred_at"]),
            ],
            context_id=organism.cognitive_brain._associative_context_id(
                organism.owner_id, session_id
            ),
        )
    proposal = client.post("/sleep/preview").json()["proposals"][0]
    first = client.post(
        f"/sleep/proposals/{proposal['id']}/review",
        json={"decision": "approved", "note": "Approved once."},
    )
    assert first.status_code == 200
    assert len(client.get("/memories").json()) == 3

    second = client.post(
        f"/sleep/proposals/{proposal['id']}/review",
        json={"decision": "approved", "note": "Duplicate approval attempt."},
    )
    assert second.status_code == 409
    assert len(client.get("/memories").json()) == 3


def test_new_contradiction_invalidates_pending_consolidation_proposal(tmp_path) -> None:
    organism = ArtificialOrganism(
        owner_id="sleep-invalidate-conflict",
        database_path=tmp_path / "sleep-invalidate.sqlite3",
        identity_path=tmp_path / "sleep-invalidate-identity.json",
        brain_provider=StubProvider(),
        embedding_provider=None,
    )
    client = TestClient(create_app(organism))
    consent = client.post("/consents", json={"purpose": "personal_memory"}).json()
    records = [
        client.post("/memories", json={
            "kind": "episodic",
            "content": content,
            "source": "owner event log",
            "consent_id": consent["id"],
            "occurred_at": occurred_at,
        }).json()
        for content, occurred_at in (
            ("Potentially recurring event A", "2026-11-25T10:01:00+00:00"),
            ("Potentially recurring event B", "2026-11-25T10:02:00+00:00"),
        )
    ]
    replay = organism.cognitive_brain.architecture.episodic_memory
    for session_id in ("invalidate-one", "invalidate-two"):
        replay.record_episode(
            [
                EpisodicEvent(records[0]["id"], records[0]["occurred_at"]),
                EpisodicEvent(records[1]["id"], records[1]["occurred_at"]),
            ],
            context_id=organism.cognitive_brain._associative_context_id(
                organism.owner_id, session_id
            ),
        )
    preview = client.post("/sleep/preview").json()
    assert len(preview["proposals"]) == 1
    contradiction = client.post(
        f"/memories/{records[0]['id']}/contradictions",
        json={"other_memory_id": records[1]["id"], "note": "Owner identified conflict."},
    )
    assert contradiction.status_code == 201
    assert client.get("/sleep/proposals?status=pending_review").json()["proposals"] == []
