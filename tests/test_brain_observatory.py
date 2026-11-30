"""Verification tests for Brain Observatory live runtime telemetry and causal control experiments."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from artificial_human.api import create_app
from artificial_human.auth import password_hash
from artificial_human.brain.providers.base import ChatMessage, Generation
from artificial_human.organism import ArtificialOrganism


class _ObservatoryStubProvider:
    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Generation:
        return Generation(content="Observed cognitive processing response.", model="stub-observatory")


def test_observatory_records_real_cycle_telemetry_without_raw_prompts(tmp_path) -> None:
    org = ArtificialOrganism(owner_id="creator", brain_provider=_ObservatoryStubProvider())
    client = TestClient(create_app(org))

    # 1. Before any chat input, pipeline stages accurately report IDLE/background state (never fabricated).
    before = client.get("/monitor/observatory")
    assert before.status_code == 200
    b_data = before.json()
    assert b_data["simulated_or_fabricated"] is False
    assert b_data["telemetry_source"] == "real_runtime_telemetry"
    assert b_data["summary"]["cycles_recorded"] == 0
    assert any(st["status"] == "IDLE" for st in b_data["pipeline_stages"])

    # 2. Send a real query -> Brain Observatory records cycle latency, attention, neural & memory signals.
    secret_phrase = "unique-private-query-marker-918273"
    chat = client.post("/brain/respond", json={"message": f"Explain Java CompletableFuture ({secret_phrase})"})
    assert chat.status_code == 200
    body = chat.json()
    assert "observatory_cycle" in body
    assert body["observatory_cycle"]["latency_ms"] >= 0.0
    assert body["observatory_cycle"]["neural_knowledge_hits"] >= 1

    after = client.get("/monitor/observatory")
    assert after.status_code == 200
    a_data = after.json()
    assert a_data["summary"]["cycles_recorded"] == 1
    assert a_data["summary"]["last_latency_ms"] >= 0.0
    assert a_data["signals"]["memory"]["neural_knowledge_concepts"] > 0
    assert len(a_data["recent_cycles"]) == 1
    assert len(a_data["signals"]["prediction"]["history"]) == 1
    # All 6 pipeline stages reflect real execution rather than idle placeholders.
    statuses = {st["id"]: st["status"] for st in a_data["pipeline_stages"]}
    assert statuses["sensory"] == "RECEIVED"
    assert statuses["neural"] == "ACTIVE"
    assert statuses["prediction"] == "EVALUATED"
    # Privacy boundary: raw user message text is never stored inside telemetry snapshots.
    assert secret_phrase not in after.text

    # 3. Deterministic LLM-free zero-input control vs active stimulus causal comparison.
    ctrl = client.post("/monitor/observatory/control-test")
    assert ctrl.status_code == 200
    c_data = ctrl.json()
    assert c_data["llm_used"] is False
    assert c_data["simulated_or_fabricated"] is False
    assert c_data["idle_control"]["sensory_events"] == 0
    assert c_data["active_stimulus"]["sensory_events"] == 6
    assert c_data["active_stimulus"]["neural_knowledge_hits"] >= 1
    assert c_data["causal_response_detected"] is True

    # Snapshot retains latest control-test comparison.
    refetched = client.get("/monitor/observatory").json()
    assert refetched["last_control_test"]["causal_response_detected"] is True


def test_observatory_is_authenticated_and_tenant_isolated_in_public_mode(monkeypatch, tmp_path) -> None:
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

    app = create_app(ArtificialOrganism(owner_id="creator", brain_provider=_ObservatoryStubProvider()))
    anon = TestClient(app, base_url="https://control.example")
    alice = TestClient(app, base_url="https://control.example")
    bob = TestClient(app, base_url="https://control.example")
    headers = {"Origin": "https://control.example"}

    assert anon.get("/monitor/observatory").status_code == 401
    assert alice.post("/accounts/register", headers=headers, json={"username": "alice_obs", "password": "a long alice obs password"}).status_code == 201
    assert bob.post("/accounts/register", headers=headers, json={"username": "bob_obs", "password": "a long bob obs password"}).status_code == 201

    app.state.user_workspaces["alice_obs"] = ArtificialOrganism(owner_id="user:alice_obs", brain_provider=_ObservatoryStubProvider())
    assert alice.post("/brain/respond", headers=headers, json={"message": "Explain Python"}) .status_code == 200

    alice_obs = alice.get("/monitor/observatory", headers=headers)
    bob_obs = bob.get("/monitor/observatory", headers=headers)
    assert alice_obs.status_code == 200 and alice_obs.json()["summary"]["cycles_recorded"] == 1
    assert bob_obs.status_code == 200 and bob_obs.json()["summary"]["cycles_recorded"] == 0
    assert bob.post("/monitor/observatory/control-test", headers=headers).status_code == 200


def test_observatory_ui_elements_present_in_control_room_html() -> None:
    html = (Path(__file__).resolve().parents[1] / "monitor" / "index.html").read_text(encoding="utf-8")
    for required_id in (
        "observatory-kpi-grid",
        "observatory-pipeline",
        "observatory-run-control-btn",
        "observatory-control-result",
        "observatory-cycles-list",
        "observatory-adaptation-list",
    ):
        assert required_id in html
