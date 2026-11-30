"""Production-readiness regression tests covering P0/P1/P2 checklist additions."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from artificial_human.accounts import AccountStore
from artificial_human.api import create_app
from artificial_human.neural.motor_decoder import (
    MotorSpikeDecoder,
    run_unattended_goal_curriculum,
)
from artificial_human.neural.organism_loop import OrganismLoop
from artificial_human.organism import ArtificialOrganism


def test_unhandled_exception_handler_health_checks_and_runtime_recover(tmp_path) -> None:
    organism = ArtificialOrganism(owner_id="ops-owner", database_path=tmp_path / "ops.sqlite3")
    app = create_app(organism)

    @app.get("/_test_boom")
    def _boom() -> dict[str, str]:
        raise RuntimeError("secret-token-should-never-leak")

    with TestClient(app, raise_server_exceptions=False) as client:
        boom = client.get("/_test_boom")
        assert boom.status_code == 500
        assert boom.json() == {"detail": "Internal service error."}
        assert "secret-token-should-never-leak" not in boom.text
        assert boom.headers.get("X-Content-Type-Options") == "nosniff"

        health = client.get("/health")
        assert health.status_code == 200
        hjson = health.json()
        assert hjson["status"] == "ok"
        assert hjson["checks"]["runtime"] in ("stable", "degraded", "paused")
        assert hjson["checks"]["account_store"] in ("ok", "error")

        paused = client.post("/runtime/pause")
        assert paused.status_code == 200
        recovered = client.post("/runtime/recover")
        assert recovered.status_code == 200
        rjson = recovered.json()
        assert rjson["recovered"] is True
        assert rjson["state"] == "running"


def test_motor_spike_decoder_and_unattended_goal_curriculum() -> None:
    decoder = MotorSpikeDecoder(half_excitatory=12, min_margin=1)
    assert decoder.decode([0, 1, 2]).action == -1
    assert decoder.decode([12, 13, 14]).action == 1
    assert decoder.decode([0, 12]).action == 0
    assert decoder.decode([]).action == 0

    loop = OrganismLoop()
    summary = run_unattended_goal_curriculum(
        loop,
        goal_positions=(0.55, -0.45, 0.70),
        ticks_per_goal=80,
    )
    assert summary["goals_total"] == 3
    assert summary["total_ticks"] == 240
    assert summary["decoded_action_count"] == 240
    assert summary["goals_reached"] >= 1
    assert summary["activity_snapshot"]["steps_measured"] == 240


def test_monitor_neural_overview_and_perception_transcript_contract(tmp_path) -> None:
    organism = ArtificialOrganism(owner_id="sensory-ops", database_path=tmp_path / "mon.sqlite3")
    organism.runtime.run_ticks(3)
    client = TestClient(create_app(organism))

    neural_resp = client.get("/monitor/neural")
    assert neural_resp.status_code == 200
    org_block = neural_resp.json()["organism"]["continuous_runtime"]["organism"]
    assert org_block["multi_region"]["total_neurons"] == 144
    assert len(org_block["multi_region"]["region_ids"]) == 4
    assert org_block["activity_controller"]["target_activity"] == 0.1
    assert "primary_motor" in org_block["activity_controller"]["region_rolling_activity"]

    overview = client.get("/monitor/overview")
    assert overview.status_code == 200
    lm = overview.json()["learning_monitor"]
    assert lm["persistence_mode"] in ("volatile", "durable")
    assert "episodic_count" in lm
    assert "proposal_count" in lm

    denied = client.post(
        "/perception/transcript",
        json={"transcript": "hello organism", "consent_id": "missing"},
    )
    assert denied.status_code == 403

    consent_id = client.post("/consents", json={"purpose": "sensory_perception"}).json()["id"]
    bad_audio = client.post(
        "/perception/transcript",
        json={
            "transcript": "hello",
            "consent_id": consent_id,
            "audio_base64": "AAAA",
        },
    )
    assert bad_audio.status_code == 422

    accepted = client.post(
        "/perception/transcript",
        json={
            "transcript": "Move toward the green light",
            "acoustic_features": [0.22, 0.48, 0.65],
            "confidence": 0.92,
            "consent_id": consent_id,
            "source": "browser_web_speech_api",
        },
    )
    assert accepted.status_code == 201
    payload = accepted.json()
    assert payload["accepted"] is True
    assert payload["raw_audio_accepted"] is False
    assert payload["transcript_length"] == len("Move toward the green light")


def test_sqlite_backup_and_cold_restart_recovery_for_accounts_and_memories(tmp_path, monkeypatch) -> None:
    enc_key = "backup-recovery-encryption-key-32-chars!"
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MEMORY_BACKEND", "sqlite")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_ACCOUNT_ENCRYPTION_KEY", enc_key)

    live_mem_db = tmp_path / "live_organism.sqlite3"
    live_acc_db = tmp_path / "live_accounts.sqlite3"
    backup_mem_db = tmp_path / "backup_organism.sqlite3"
    backup_acc_db = tmp_path / "backup_accounts.sqlite3"

    org1 = ArtificialOrganism(owner_id="backup-owner", database_path=live_mem_db)
    client1 = TestClient(create_app(org1))
    grant = client1.post("/consents", json={}).json()
    mem_resp = client1.post(
        "/memories",
        json={
            "kind": "episodic",
            "content": "Backup recovery marker memory",
            "source": "recovery-test",
            "consent_id": grant["id"],
        },
    )
    assert mem_resp.status_code == 201

    acc1 = AccountStore(live_acc_db, enc_key)
    acc1.register("recovered_user", "Secure recovery passphrase 123")
    acc1.add_provider(
        "recovered_user",
        label="Anthropic Claude",
        provider_kind="anthropic",
        base_url="https://api.anthropic.com/v1",
        model="claude-3-5-sonnet",
        api_key="sk-ant-backup-test",
        make_default=True,
    )

    def _sqlite_backup(src_path: Path, dst_path: Path) -> None:
        with sqlite3.connect(src_path) as src_conn, sqlite3.connect(dst_path) as dst_conn:
            src_conn.backup(dst_conn)

    _sqlite_backup(live_mem_db, backup_mem_db)
    _sqlite_backup(live_acc_db, backup_acc_db)

    org2 = ArtificialOrganism(owner_id="backup-owner", database_path=backup_mem_db)
    client2 = TestClient(create_app(org2))
    restored_memories = client2.get("/memories").json()
    assert len(restored_memories) == 1
    assert restored_memories[0]["content"] == "Backup recovery marker memory"

    acc2 = AccountStore(backup_acc_db, enc_key)
    creds = acc2.get_provider_credentials("recovered_user")
    assert creds is not None
    assert creds["api_key"] == "sk-ant-backup-test"
