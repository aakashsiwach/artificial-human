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
