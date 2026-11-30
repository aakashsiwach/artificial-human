"""Regression test verifying authenticated owner & local camera match reach BrainService without pixels."""
from __future__ import annotations

from fastapi.testclient import TestClient

from artificial_human.api import create_app
from artificial_human.brain.providers.base import ChatMessage, Generation
from artificial_human.organism import ArtificialOrganism


class _CapturingProvider:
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
        return Generation(
            content="Yes — you are signed in as Aakash Siwach and local camera matching verified you.",
            model="test-capturing-model",
        )


def test_brain_respond_receives_owner_session_and_local_camera_recognition_without_pixels(tmp_path) -> None:
    capturing = _CapturingProvider()
    organism = ArtificialOrganism(
        owner_id="aakash",
        database_path=tmp_path / "recog.sqlite3",
        brain_provider=capturing,
    )
    client = TestClient(create_app(organism))

    consent_id = client.post("/consents", json={"purpose": "sensory_perception"}).json()["id"]
    feat_resp = client.post(
        "/perception/features",
        json={
            "modality": "vision",
            "features": [0.42] * 16,
            "timestamp_ms": 123456,
            "confidence": 0.94,
            "consent_id": consent_id,
            "source": "browser_local_owner_recognized",
        },
    )
    assert feat_resp.status_code == 201 and feat_resp.json()["raw_media_accepted"] is False

    chat_resp = client.post(
        "/brain/respond",
        json={"message": "you know me?", "mode": "assistant", "session_id": "s1"},
    )
    assert chat_resp.status_code == 200
    assert "Aakash Siwach" in chat_resp.json()["answer"]

    user_prompt = next(m.content for m in capturing.last_messages if m.role == "user")
    assert "AUTHENTICATED SESSION & LOCAL PERCEPTION CONTEXT" in user_prompt
    assert '"is_creator_owner":true' in user_prompt
    assert '"constitutional_creator":"Aakash Siwach"' in user_prompt
    assert '"owner_visually_recognized":true' in user_prompt
    assert "data:image" not in user_prompt and "base64" not in user_prompt
