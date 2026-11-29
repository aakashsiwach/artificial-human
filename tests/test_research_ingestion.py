from __future__ import annotations

import json

from artificial_human.knowledge.research_ingestion import assimilate_research
from artificial_human.organism import ArtificialOrganism


def test_research_is_learned_as_semantic_memory_and_import_is_idempotent(tmp_path):
    path = tmp_path / "research.json"
    collection = {
        "schema_version": "1.0.0",
        "collection_id": "test-research",
        "sources": [
            {
                "id": "google-mogen",
                "title": "Synthetic neurons",
                "publisher": "Google Research",
                "url": "https://example.org/paper",
                "topics": ["connectomics"],
                "claims": ["Synthetic morphology improved reconstruction error in a mouse axon evaluation."],
                "evidence_status": "publisher_article",
                "limitations": ["Not a whole-brain simulation."],
            },
            {
                "id": "pending-source",
                "title": "Not yet extracted",
                "publisher": "Unknown",
                "url": "https://example.org/pending",
                "topics": ["BCI"],
                "claims": [],
                "evidence_status": "source_pending_full_extraction",
                "limitations": ["No claims extracted."],
            },
        ],
    }
    path.write_text(json.dumps(collection), encoding="utf-8")
    organism = ArtificialOrganism(owner_id="research-owner")
    consent = organism.memory.grant_consent("research-owner", "personal_memory")

    first = assimilate_research(organism, path, consent_id=consent.id)
    assert first.assimilated == 1
    assert first.indexed == 0 or first.indexed == 1
    records = organism.memory.iter_visible("research-owner")
    assert len(records) == 1
    assert records[0].kind.value == "semantic"
    assert records[0].metadata["evidence_status"] == "publisher_article"
    assert "mouse axon" in records[0].content

    second = assimilate_research(organism, path, consent_id=consent.id)
    assert second.assimilated == 0
    assert second.unchanged == 1
    assert len(organism.memory.iter_visible("research-owner")) == 1
