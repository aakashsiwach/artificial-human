from fastapi.testclient import TestClient

from artificial_human.api import create_app
from artificial_human.organism import ArtificialOrganism


def _client(tmp_path):
    organism = ArtificialOrganism(
        owner_id="monitor-test",
        database_path=tmp_path / "monitor.sqlite3",
    )
    return TestClient(create_app(organism))


def test_monitor_overview_returns_only_aggregate_development_state(tmp_path) -> None:
    client = _client(tmp_path)

    response = client.get("/monitor/overview?days=280&seed=7")

    assert response.status_code == 200
    payload = response.json()
    prenatal = payload["development"]["prenatal"]
    assert prenatal["age_days"] == 280
    assert prenatal["gestational_week"] == 40
    assert prenatal["population_count"] == 7
    assert prenatal["projection_count"] == 10
    assert len(prenatal["populations"]) == 7
    assert len(prenatal["projections"]) == 10
    assert "owner_id" not in payload["organism"]
    assert "private prompt" not in response.text
    assert "memory content" not in response.text
    assert "cognitive_systems" in payload
    live = client.get("/monitor/neural")
    assert live.status_code == 200
    live_payload = live.json()
    live_neural = live_payload["organism"]["continuous_runtime"]["organism"]["neural"]["network"]
    assert live_neural["neuron_count"] == 12
    assert len(live_neural["neurons"]) == live_neural["neuron_count"]
    assert len(live_neural["synapses"]) == live_neural["synapse_count"]
    assert "memory" not in live_neural
    assert "content" not in live_neural
    observability = live_payload["organism"]["continuous_runtime"]["organism"]["observability"]
    assert set(observability) == {"episodic_memory_count", "working_memory_items", "action_learning_updates"}
    assert all(isinstance(value, int) and value >= 0 for value in observability.values())
    assert "private prompt" not in live.text
    assert "memory content" not in live.text
    neural = payload["organism"]["continuous_runtime"]["organism"]["neural"]["network"]
    assert neural["neuron_count"] == 12
    assert len(neural["neurons"]) == neural["neuron_count"]
    assert len(neural["synapses"]) == neural["synapse_count"]
    assert "memory" not in neural
    assert "content" not in neural


def test_public_deployment_requires_bearer_token_and_hides_docs(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_API_TOKEN", "monitor-test-secret")
    monkeypatch.setenv(
        "ARTIFICIAL_HUMAN_CORS_ORIGINS",
        "https://monitor.example.test",
    )
    client = _client(tmp_path)

    assert client.get("/health").status_code == 200
    assert client.get("/docs").status_code == 401
    assert client.get("/openapi.json").status_code == 401
    assert client.get("/monitor/overview").status_code == 401
    assert client.get("/monitor/neural").status_code == 401
    assert client.get("/status").status_code == 401

    headers = {"Authorization": "Bearer monitor-test-secret"}
    assert client.get("/docs", headers=headers).status_code == 404
    assert client.get("/openapi.json", headers=headers).status_code == 404
    assert client.get("/monitor/overview", headers=headers).status_code == 200
    assert client.get("/monitor/neural", headers=headers).status_code == 200
    assert client.get("/status", headers=headers).status_code == 200


def test_public_deployment_fails_closed_when_token_is_missing(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", "true")
    monkeypatch.delenv("ARTIFICIAL_HUMAN_API_TOKEN", raising=False)
    client = _client(tmp_path)

    assert client.get("/health").status_code == 200
    assert client.get("/monitor/overview").status_code == 503
    assert client.get("/monitor/neural").status_code == 503

def test_monitor_only_deployment_hides_every_other_api_route(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MONITOR_ONLY", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_API_TOKEN", "monitor-test-secret")
    client = _client(tmp_path)
    headers = {"Authorization": "Bearer monitor-test-secret"}

    assert client.get("/health").status_code == 200
    assert client.get("/monitor/overview", headers=headers).status_code == 200
    assert client.get("/monitor/neural", headers=headers).status_code == 200
    assert client.get("/status", headers=headers).status_code == 404
    assert client.get("/consents", headers=headers).status_code == 404



def test_interactive_monitor_mode_exposes_only_chat_and_monitor_routes(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MONITOR_ONLY", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_INTERACTIVE_MODE", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_API_TOKEN", "monitor-test-secret")
    organism = ArtificialOrganism(
        owner_id="interactive-test",
        database_path=tmp_path / "interactive.sqlite3",
    )
    client = TestClient(create_app(organism))
    headers = {"Authorization": "Bearer monitor-test-secret"}

    assert client.get("/health").status_code == 200
    assert client.get("/monitor/overview", headers=headers).status_code == 200
    assert client.get("/brain/status", headers=headers).status_code == 200
    unavailable = client.post(
        "/brain/respond",
        headers=headers,
        json={"message": "Hello from the first session"},
    )
    assert unavailable.status_code == 503
    assert "ARTIFICIAL_HUMAN_LLM_MODEL" in unavailable.json()["detail"]
    restored = client.get("/brain/sessions/interactive-session", headers=headers)
    assert restored.status_code == 200
    assert restored.json()["session_found"] is False
    assert client.get("/brain/sessions/interactive-session").status_code == 401
    assert client.delete(
        "/brain/sessions/interactive-session", headers=headers
    ).status_code == 200

    assert client.get("/status", headers=headers).status_code == 404
    assert client.get("/memories", headers=headers).status_code == 404
    assert client.post("/consents", headers=headers, json={}).status_code == 404
    assert client.post(
        "/brain/respond", json={"message": "No token"}
    ).status_code == 401
