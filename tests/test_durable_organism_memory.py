from __future__ import annotations

from artificial_human.core.models import MemoryKind
from artificial_human.organism import ArtificialOrganism


def test_sqlite_memory_survives_organism_recreation(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MEMORY_BACKEND", "sqlite")
    monkeypatch.delenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", raising=False)
    database = tmp_path / "organism.sqlite3"
    owner_id = "durable-test-owner"

    first = ArtificialOrganism(owner_id=owner_id, database_path=database)
    consent = first.memory.grant_consent(owner_id, "personal_memory")
    record, _ = first.long_term_memory.add(
        owner_id=owner_id,
        kind=MemoryKind.SEMANTIC,
        content="The organism can retain this learned concept after restart.",
        source="durability-test",
        consent_id=consent.id,
        fact_key="test.durable_concept",
        metadata={"test": True},
    )
    assert first.volatile_runtime is False

    second = ArtificialOrganism(owner_id=owner_id, database_path=database)
    restored = second.memory.get(owner_id, record.id)
    assert restored.content == record.content
    assert restored.metadata["test"] is True
    assert second.memory.has_active_consent(owner_id, "personal_memory")
    assert second.status()["runtime"]["personal_experience_persists_restart"] is True


def test_sqlite_memory_is_owner_scoped_after_recreation(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MEMORY_BACKEND", "sqlite")
    monkeypatch.delenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", raising=False)
    database = tmp_path / "isolated.sqlite3"
    first = ArtificialOrganism(owner_id="owner-a", database_path=database)
    consent = first.memory.grant_consent("owner-a", "personal_memory")
    record, _ = first.long_term_memory.add(
        owner_id="owner-a",
        kind=MemoryKind.SEMANTIC,
        content="Private memory for owner A.",
        source="isolation-test",
        consent_id=consent.id,
    )

    second = ArtificialOrganism(owner_id="owner-b", database_path=database)
    assert second.memory.iter_visible("owner-b") == []
    try:
        second.memory.get("owner-b", record.id)
    except KeyError:
        pass
    else:
        raise AssertionError("another owner must not read this memory")


def test_volatile_mode_is_reported_as_volatile(monkeypatch):
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MEMORY_BACKEND", "memory")
    persistence = ArtificialOrganism(owner_id="v").status()["runtime"]["persistence"]
    assert persistence["mode"] == "volatile"
    assert persistence["survives_process_restart"] is False
    assert persistence["durability_verified"] is False


def test_public_deployment_forces_volatile_even_if_sqlite_requested(monkeypatch):
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MEMORY_BACKEND", "sqlite")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", "true")
    status = ArtificialOrganism(owner_id="p").status()
    assert status["runtime"]["persistence"]["mode"] == "volatile"
    assert status["systems"]["storage"] == "bounded_process_memory_restart_resets_state"


def test_sqlite_path_alone_is_not_reported_durable(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MEMORY_BACKEND", "sqlite")
    monkeypatch.delenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", raising=False)
    monkeypatch.delenv("ARTIFICIAL_HUMAN_PERSISTENT_VOLUME", raising=False)
    status = ArtificialOrganism(owner_id="o", database_path=tmp_path / "x.sqlite3").status()
    persistence = status["runtime"]["persistence"]
    assert persistence["mode"] == "file_backed_unverified"
    assert persistence["survives_redeploy"] is False
    assert status["systems"]["storage"] == "sqlite_file_backed_durability_unverified"


def test_database_outside_declared_volume_is_unverified(tmp_path, monkeypatch):
    volume = tmp_path / "volume"
    volume.mkdir()
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MEMORY_BACKEND", "sqlite")
    monkeypatch.delenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", raising=False)
    monkeypatch.setenv("ARTIFICIAL_HUMAN_PERSISTENT_VOLUME", str(volume))
    organism = ArtificialOrganism(owner_id="o", database_path=tmp_path / "elsewhere.sqlite3")
    persistence = organism.persistence_status()
    assert persistence["inside_declared_volume"] is False
    assert persistence["durability_verified"] is False


def test_declared_volume_database_is_durable_and_survives_restart(tmp_path, monkeypatch):
    volume = tmp_path / "volume"
    volume.mkdir()
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MEMORY_BACKEND", "sqlite")
    monkeypatch.delenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", raising=False)
    monkeypatch.setenv("ARTIFICIAL_HUMAN_PERSISTENT_VOLUME", str(volume))
    database = volume / "organism.sqlite3"
    first = ArtificialOrganism(owner_id="d", database_path=database)
    consent = first.memory.grant_consent("d", "personal_memory")
    record, _ = first.long_term_memory.add(
        owner_id="d", kind=MemoryKind.SEMANTIC, content="Survives a restart on a volume.",
        source="volume-test", consent_id=consent.id,
    )
    persistence = first.persistence_status()
    assert persistence["mode"] == "durable"
    assert persistence["schema_version"] >= 1
    second = ArtificialOrganism(owner_id="d", database_path=database)
    assert second.memory.get("d", record.id).content == "Survives a restart on a volume."
    assert second.status()["systems"]["storage"] == "sqlite_durable_volume_verified"
