"""End-to-end acceptance tests for Continuous Perception, Selective Curiosity, and Sky Social Dialogue."""

from __future__ import annotations

from fastapi.testclient import TestClient

from artificial_human.api import create_app
from artificial_human.auth import password_hash
from artificial_human.brain.providers.base import ChatMessage, Generation
from artificial_human.cognition.curiosity import CuriosityEngine, SocialDialoguePolicy
from artificial_human.cognition.multimodal import MultimodalPerceptionHub
from artificial_human.organism import ArtificialOrganism


class _ContextCapturingProvider:
    def __init__(self) -> None:
        self.last_messages: list[ChatMessage] = []

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Generation:
        self.last_messages = list(messages)
        return Generation(content="Hey! I'm Sky — good to meet you.", model="stub-sky-model")


def test_camera_scene_delta_unknown_visitor_and_unavailable_health(tmp_path) -> None:
    provider = _ContextCapturingProvider()
    organism = ArtificialOrganism(owner_id="creator", brain_provider=provider)
    client = TestClient(create_app(organism))

    consent_id = client.post("/consents", json={"purpose": "sensory_perception"}).json()["id"]

    # First frame: dark/baseline scene
    first = client.post(
        "/perception/features",
        json={
            "modality": "vision",
            "features": [0.10] * 16,
            "timestamp_ms": 1_000,
            "confidence": 0.9,
            "consent_id": consent_id,
            "source": "browser_local_4x4_luminance",
        },
    )
    assert first.status_code == 201
    assert first.json()["raw_media_accepted"] is False
    assert first.json()["observation_kind"] == "visual_frame_stats"

    # Noticeable scene change (delta >= 0.08) -> triggers scene_changed + curiosity signal
    shifted = client.post(
        "/perception/features",
        json={
            "modality": "vision",
            "features": [0.75] * 16,
            "timestamp_ms": 3_500,
            "confidence": 0.92,
            "consent_id": consent_id,
            "source": "browser_local_4x4_luminance",
        },
    )
    assert shifted.status_code == 201
    assert shifted.json()["observation_kind"] == "scene_changed"
    assert shifted.json()["delta_magnitude"] >= 0.5

    status = client.get("/perception/status").json()
    assert status["perception_health"]["vision"]["status"] == "active"
    assert status["latest_vision"]["kind"] == "scene_changed"

    # Sensor loss / permission revoked reporting
    lost = client.post(
        "/perception/health",
        json={
            "modality": "vision",
            "available": False,
            "permission_denied": True,
            "reason": "NotAllowedError: Permission denied",
        },
    )
    assert lost.status_code == 201
    assert lost.json()["health"]["vision"]["status"] == "unavailable"
    assert lost.json()["health"]["vision"]["permission_granted"] is False


def test_speech_transcript_feeds_speaker_context_curiosity_and_brain(tmp_path) -> None:
    provider = _ContextCapturingProvider()
    organism = ArtificialOrganism(owner_id="creator", brain_provider=provider)
    organism.multimodal_hub.speaker_context.enroll_speaker_consent("aakash", "voice-consent-1")
    client = TestClient(create_app(organism))

    sensory_consent_id = client.post("/consents", json={"purpose": "sensory_perception"}).json()["id"]
    p_consent = client.post("/memory/personal/consent", json={"scope": "personal_memory"}).json()["consent_id"]
    assert p_consent

    t1 = client.post(
        "/perception/transcript",
        json={
            "transcript": "I am studying Neuroplasticity today.",
            "acoustic_features": [0.35, 0.7, 0.25],
            "confidence": 0.93,
            "consent_id": sensory_consent_id,
            "source": "browser_speech_recognition",
            "speaker_id": "aakash",
            "voice_consent_id": "voice-consent-1",
        },
    )
    assert t1.status_code == 201
    body1 = t1.json()
    assert body1["raw_audio_accepted"] is False
    assert body1["speaker_context"]["active_speaker_id"] == "aakash"
    assert body1["personal_memory_saved"] >= 1
    assert any(c["signal_kind"] == "unfamiliar_word" for c in body1["curiosity_generated"])

    # Unconsented speaker ID falls back cleanly without identifying speaker without consent.
    t2 = client.post(
        "/perception/transcript",
        json={
            "transcript": "Hello Sky, new voice speaking now.",
            "acoustic_features": [0.40, 0.65, 0.30],
            "confidence": 0.91,
            "consent_id": sensory_consent_id,
            "source": "browser_speech_recognition",
            "speaker_id": "stranger_voice",
        },
    )
    assert t2.status_code == 201
    assert t2.json()["speaker_context"]["active_speaker_id"] == "unverified_speaker"
    assert t2.json()["speaker_context"]["speaker_changed"] is True

    # Answering curiosity question marks it resolved.
    pending = client.get("/cognition/curiosity").json()["pending_questions"]
    assert pending
    qid = pending[0]["question_id"]
    answered = client.post(
        "/cognition/curiosity/answer",
        json={"question_id": qid, "answer_text": "Neuroplasticity is how synapses strengthen or weaken with experience."},
    )
    assert answered.status_code == 200
    assert answered.json()["question"]["answered"] is True


def test_curiosity_cooldown_and_staleness_monitoring() -> None:
    hub = MultimodalPerceptionHub(stale_after_seconds=5.0)
    obs_unknown = hub.record_vision(
        features=(0.4,) * 16,
        source="browser_local_person_present_unverified",
        observed_epoch=100.0,
    )
    assert obs_unknown.kind == "person_unknown"
    assert hub.health.snapshot(now_epoch=102.0)["vision"]["status"] == "active"
    assert hub.health.snapshot(now_epoch=120.0)["vision"]["status"] == "stale"

    curiosity = CuriosityEngine(question_cooldown_seconds=30.0)
    curiosity.observe_perception(obs_unknown, known_user_in_session=False)
    curiosity.observe_text("Tell me about Connectomics.")
    first_q = curiosity.next_question_if_appropriate(now_epoch=100.0, mark_asked=True)
    assert first_q is not None and first_q.signal_kind == "unknown_person"
    # Second question is suppressed during cooldown so Sky does not interrupt incessantly.
    assert curiosity.next_question_if_appropriate(now_epoch=110.0, mark_asked=True) is None
    # Allowed once cooldown expires.
    second_q = curiosity.next_question_if_appropriate(now_epoch=135.0, mark_asked=True)
    assert second_q is not None


def test_end_to_end_new_visitor_approaches_speaks_and_is_remembered_after_restart(monkeypatch, tmp_path) -> None:
    personal_db = tmp_path / "sky_social_continuity.sqlite3"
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

    provider = _ContextCapturingProvider()
    org1 = ArtificialOrganism(owner_id="creator", brain_provider=provider, personal_memory_path=personal_db)
    app1 = create_app(org1)
    visitor = TestClient(app1, base_url="https://control.example")
    headers = {"Origin": "https://control.example"}

    assert visitor.post(
        "/accounts/register",
        headers=headers,
        json={"username": "nina_visitor", "password": "a long enough visitor password"},
    ).status_code == 201
    consent_id = visitor.post(
        "/memory/personal/consent",
        headers=headers,
        json={"scope": "personal_memory", "note": "Remember Nina across visits"},
    ).json()["consent_id"]

    # 1. Camera detects unfamiliar person approaching
    vis = visitor.post(
        "/perception/features",
        headers=headers,
        json={
            "modality": "vision",
            "features": [0.55] * 16,
            "timestamp_ms": 1_000,
            "confidence": 0.9,
            "consent_id": consent_id,
            "source": "browser_local_person_present_unverified",
        },
    )
    assert vis.status_code == 201
    assert vis.json()["observation_kind"] == "person_unknown"
    assert any(c["signal_kind"] == "unknown_person" for c in vis.json()["curiosity_generated"])

    # 2. Natural greeting / curiosity reaches BrainService and offline policy
    app1.state.user_workspaces["nina_visitor"].cognitive_brain.provider = provider
    greet = visitor.post(
        "/brain/respond",
        headers=headers,
        json={"message": "Hi Sky", "session_id": "visit-1"},
    )
    assert greet.status_code == 200
    assert greet.json()["curiosity_prompt"]["signal_kind"] == "unknown_person"
    user_context = next(m.content for m in provider.last_messages if m.role == "user")
    assert '"person_unknown"' in user_context
    assert '"entity_name":"Sky"' in user_context

    offline_intro = SocialDialoguePolicy.build_offline_natural_reply(
        query="Hi",
        is_creator_owner=False,
        personal_memories=[],
        perception_summary={"latest_vision": {"kind": "person_unknown"}},
    )
    assert "what's your name" in offline_intro.casefold()

    # 3. Visitor speaks answer via speech-to-text -> /perception/transcript
    speech = visitor.post(
        "/perception/transcript",
        headers=headers,
        json={
            "transcript": "My name is Nina and we are working on Robotics Kinematics.",
            "acoustic_features": [0.3, 0.6, 0.25],
            "confidence": 0.95,
            "consent_id": consent_id,
            "source": "browser_speech_recognition",
        },
    )
    assert speech.status_code == 201
    assert speech.json()["personal_memory_saved"] >= 1

    # 4. Cold restart: returning Nina signs in again without LLM and Sky recalls Nina + project
    org2 = ArtificialOrganism(owner_id="creator", brain_provider=None, personal_memory_path=personal_db)
    app2 = create_app(org2)
    returning = TestClient(app2, base_url="https://control.example")
    assert returning.post(
        "/accounts/login",
        headers=headers,
        json={"username": "nina_visitor", "password": "a long enough visitor password"},
    ).status_code == 200

    recalled_id = returning.get("/memory/personal/recall", params={"q": "Do you know me?"}).json()
    assert recalled_id["known"] is True
    assert "Nina" in recalled_id["answer"]
    recalled_proj = returning.get("/memory/personal/recall", params={"q": "What were we working on?"}).json()
    assert recalled_proj["known"] is True
    assert "Robotics Kinematics" in recalled_proj["answer"]
