from __future__ import annotations

import json

import pytest

from artificial_human.core.models import MemoryKind
from artificial_human.knowledge.profile_ingestion import assimilate_profile
from artificial_human.memory.repository import ConsentRequiredError
from artificial_human.organism import ArtificialOrganism


def write_profile(path, *, project_name="QA Scanner"):
    profile = {
        "schema_version": "1.0.0",
        "profile_id": "owner-professional-profile",
        "identity": {"display_name": "Aakash"},
        "education": [{"level": "MCA", "source": "resume"}],
        "employment": [{"role": "Software Engineer", "source": "resume"}],
        "skills": {"backend": ["Java", "Python"]},
        "projects": [{"name": project_name, "source": "owner"}],
        "certifications": [],
        "source_conflicts": [],
    }
    path.write_text(json.dumps(profile), encoding="utf-8")


def test_assimilation_learns_into_memory_and_is_idempotent(tmp_path):
    path = tmp_path / "profile.json"
    write_profile(path)
    organism = ArtificialOrganism(owner_id="owner-test")
    consent = organism.memory.grant_consent("owner-test", "personal_memory")

    report = assimilate_profile(organism, path, consent_id=consent.id)
    records = organism.memory.iter_visible("owner-test")

    assert report.assimilated == 5
    assert report.unchanged == 0
    assert len(records) == 5
    assert any(item.kind is MemoryKind.EPISODIC for item in records)
    assert any(item.kind is MemoryKind.SEMANTIC for item in records)
    assert all(item.metadata["memory_role"] == "learned_owner_knowledge" for item in records)

    second = assimilate_profile(organism, path, consent_id=consent.id)
    assert second.assimilated == 0
    assert second.unchanged == 5
    assert len(organism.memory.iter_visible("owner-test")) == 5


def test_changed_fact_is_learned_as_new_version_with_history(tmp_path):
    path = tmp_path / "profile.json"
    write_profile(path, project_name="QA Scanner v1")
    organism = ArtificialOrganism(owner_id="owner-test")
    consent = organism.memory.grant_consent("owner-test", "personal_memory")
    first = assimilate_profile(organism, path, consent_id=consent.id)

    write_profile(path, project_name="QA Scanner v2")
    second = assimilate_profile(organism, path, consent_id=consent.id)

    assert second.assimilated == 1
    assert second.unchanged == 4
    assert len(organism.memory.iter_visible("owner-test")) == 6
    links = organism.memory.links("owner-test")
    assert any(link.relation == "supersedes" for link in links)
    assert first.memory_ids != second.memory_ids


def test_assimilation_requires_owner_memory_consent(tmp_path):
    path = tmp_path / "profile.json"
    write_profile(path)
    organism = ArtificialOrganism(owner_id="owner-test")

    with pytest.raises(ConsentRequiredError):
        assimilate_profile(organism, path, consent_id="not-a-consent")
