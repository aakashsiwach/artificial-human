from fastapi.testclient import TestClient

from artificial_human.api import create_app
from artificial_human.organism import ArtificialOrganism


def test_local_api_consent_memory_and_immune_flow(tmp_path) -> None:
    organism = ArtificialOrganism(owner_id="test-owner", database_path=tmp_path / "api.sqlite3")
    client = TestClient(create_app(organism))

    assert client.get("/health").json()["status"] == "ok"
    denied = client.post("/memories", json={
        "kind": "episodic", "content": "event", "source": "test", "consent_id": "nope"
    })
    assert denied.status_code == 403

    grant = client.post("/consents", json={}).json()
    created = client.post("/memories", json={
        "kind": "episodic", "content": "First day building the organism",
        "source": "owner note", "consent_id": grant["id"]
    })
    assert created.status_code == 201
    assert len(client.get("/memories").json()) == 1

    signal = client.post("/signals/evaluate", json={
        "name": "api_error_rate", "value": 0.2, "source": "test"
    }).json()
    assert signal["incident"] is not None
    assert len(client.get("/repairs").json()) == 1

    assert client.delete(f"/consents/{grant['id']}").status_code == 200
    assert client.get("/memories").json() == []

def test_root_endpoint_explains_where_to_find_api_docs(tmp_path) -> None:
    organism = ArtificialOrganism(owner_id="root-test", database_path=tmp_path / "root.sqlite3")
    response = TestClient(create_app(organism)).get("/")

    assert response.status_code == 200
    assert response.json()["service"] == "Artificial Human"
    assert response.json()["docs"] == "/docs"
    assert response.json()["health"] == "/health"


def test_owner_identity_enrollment_is_explicit_text_only_and_deletable(tmp_path) -> None:
    organism = ArtificialOrganism(owner_id="identity-owner", database_path=tmp_path / "identity.sqlite3")
    client = TestClient(create_app(organism))

    denied = client.post("/identity/enrollment", json={
        "display_name": "Owner", "description": "", "asserted_identity": False,
        "consent_confirmed": True,
    })
    assert denied.status_code == 400

    created = client.post("/identity/enrollment", json={
        "display_name": "Owner", "description": "A description written by the owner.",
        "asserted_identity": True, "consent_confirmed": True,
    })
    assert created.status_code == 201
    payload = created.json()
    assert payload["epistemic_status"] == "asserted"
    assert payload["metadata"]["identity_asserted_by_owner"] is True
    assert payload["metadata"]["visual_inference_used"] is False
    assert payload["metadata"]["camera_frame_uploaded"] is False
    assert payload["image_processed"] is False
    assert len(client.get("/identity/enrollment").json()) == 1

    deleted = client.delete(f"/identity/enrollment/{payload['id']}")
    assert deleted.status_code == 200
    assert client.get("/identity/enrollment").json() == []
    assert client.get("/memories").json() == []


def test_identity_enrollment_rejects_unexpected_image_payload(tmp_path) -> None:
    organism = ArtificialOrganism(owner_id="identity-owner", database_path=tmp_path / "identity.sqlite3")
    client = TestClient(create_app(organism))
    response = client.post("/identity/enrollment", json={
        "display_name": "Owner", "description": "", "asserted_identity": True,
        "consent_confirmed": True, "image": "not-accepted",
    })
    assert response.status_code == 422



def test_revoking_identity_consent_also_deletes_its_text_memory(tmp_path) -> None:
    organism = ArtificialOrganism(owner_id="identity-owner", database_path=tmp_path / "identity.sqlite3")
    client = TestClient(create_app(organism))
    created = client.post("/identity/enrollment", json={
        "display_name": "Owner", "description": "", "asserted_identity": True,
        "consent_confirmed": True,
    }).json()
    revoked = client.delete(f"/consents/{created['identity_consent_id']}")
    assert revoked.status_code == 200
    assert client.get("/identity/enrollment").json() == []
    assert client.get("/memories").json() == []


def test_identity_enrollment_rejects_blank_owner_name_without_creating_memory(tmp_path) -> None:
    organism = ArtificialOrganism(owner_id="identity-owner", database_path=tmp_path / "identity.sqlite3")
    client = TestClient(create_app(organism))
    response = client.post("/identity/enrollment", json={
        "display_name": "   ", "description": "", "asserted_identity": True,
        "consent_confirmed": True,
    })
    assert response.status_code == 422
    assert client.get("/identity/enrollment").json() == []
    assert client.get("/memories").json() == []


def test_owner_profile_can_be_assimilated_into_brain_memory(tmp_path) -> None:
    organism = ArtificialOrganism(owner_id="profile-api-owner")
    client = TestClient(create_app(organism))

    denied = client.post("/knowledge/profile/assimilate", json={"consent_id": "missing"})
    assert denied.status_code == 403

    grant = client.post("/consents", json={"purpose": "personal_memory"}).json()
    learned = client.post(
        "/knowledge/profile/assimilate", json={"consent_id": grant["id"]}
    )
    assert learned.status_code == 200
    payload = learned.json()
    assert payload["status"] == "assimilated"
    assert payload["assimilated"] > 0
    assert payload["memory_is_volatile"] is True
    memories = client.get("/memories").json()
    assert len(memories) == payload["assimilated"]
    assert all(item["metadata"]["memory_role"] == "learned_owner_knowledge"
               for item in memories)


def test_health_reports_only_a_valid_deployed_commit(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from artificial_human.api import create_app

    monkeypatch.setenv("RENDER_GIT_COMMIT", "a" * 40)
    assert TestClient(create_app()).get("/health").json()["commit"] == "a" * 40
    monkeypatch.setenv("RENDER_GIT_COMMIT", "not-a-sha; <script>")
    assert TestClient(create_app()).get("/health").json()["commit"] == "unknown"
