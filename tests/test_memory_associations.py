from __future__ import annotations

import pytest

from artificial_human.core.models import MemoryKind
from artificial_human.memory.repository import ConsentRequiredError, MemoryRepository
from artificial_human.memory.volatile_repository import InMemoryMemoryRepository


@pytest.mark.parametrize("repository_factory", [
    lambda tmp_path: MemoryRepository(tmp_path / "associations.sqlite3"),
    lambda tmp_path: InMemoryMemoryRepository(),
])
def test_typed_associations_strengthen_and_are_owner_scoped(tmp_path, repository_factory):
    repository = repository_factory(tmp_path)
    owner = "association-owner"
    consent = repository.grant_consent(owner, "personal_memory")
    first = repository.add(
        owner_id=owner, kind=MemoryKind.SEMANTIC, content="Concept alpha",
        source="test", consent_id=consent.id,
    )
    second = repository.add(
        owner_id=owner, kind=MemoryKind.EPISODIC, content="Experience beta",
        source="test", consent_id=consent.id,
    )

    edge = repository.associate(
        owner, first.id, second.id, relation="learned_with",
        strength=0.4, context_id="session-a", consent_id=consent.id,
    )
    strengthened = repository.associate(
        owner, second.id, first.id, relation="learned_with",
        strength=0.4, context_id="session-a", consent_id=consent.id,
    )
    assert strengthened.id == edge.id
    assert strengthened.strength > edge.strength
    assert repository.associations(owner, memory_id=first.id, context_id="session-a")[0].id == edge.id
    assert repository.associations("different-owner") == []


def test_association_requires_same_active_consent_and_visible_memories(tmp_path):
    repository = MemoryRepository(tmp_path / "consent.sqlite3")
    owner = "consent-owner"
    consent = repository.grant_consent(owner, "personal_memory")
    first = repository.add(owner_id=owner, kind=MemoryKind.SEMANTIC, content="A", source="test", consent_id=consent.id)
    second = repository.add(owner_id=owner, kind=MemoryKind.SEMANTIC, content="B", source="test", consent_id=consent.id)

    repository.associate(owner, first.id, second.id, consent_id=consent.id)
    assert repository.revoke_consent(owner, consent.id) is True
    assert repository.associations(owner) == []
    with pytest.raises(ConsentRequiredError):
        repository.associate(owner, first.id, second.id, consent_id=consent.id)


def test_association_rejects_invalid_edges(tmp_path):
    repository = InMemoryMemoryRepository()
    owner = "invalid-edge-owner"
    consent = repository.grant_consent(owner, "personal_memory")
    memory = repository.add(owner_id=owner, kind=MemoryKind.SEMANTIC, content="A", source="test", consent_id=consent.id)
    with pytest.raises(ValueError):
        repository.associate(owner, memory.id, memory.id, consent_id=consent.id)
    with pytest.raises(ValueError):
        repository.associate(owner, memory.id, "missing", strength=1.2, consent_id=consent.id)
