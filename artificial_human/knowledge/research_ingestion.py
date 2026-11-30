"""Assimilate research claims as individually retrievable semantic memories.

A source catalog is an import stimulus. Recall happens through the organism's
memory subsystem; this module never reads the catalog during recall.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from artificial_human.core.models import MemoryKind
from artificial_human.memory.repository import ConsentRequiredError
from artificial_human.organism import ArtificialOrganism


@dataclass(frozen=True, slots=True)
class ResearchAssimilationReport:
    assimilated: int
    unchanged: int
    indexed: int
    index_skipped_or_failed: int
    memory_ids: tuple[str, ...]


def _claim_id(claim: str) -> str:
    normalized = " ".join(claim.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:20]


def assimilate_research(
    organism: ArtificialOrganism, source_path: str | Path, *, consent_id: str
) -> ResearchAssimilationReport:
    """Learn each source claim separately, retaining provenance and evidence limits."""
    owner_id = organism.owner_id
    if not consent_id.strip() or not organism.memory.has_active_consent(owner_id, "personal_memory"):
        raise ConsentRequiredError("Active personal_memory consent is required")
    organism.memory._consent(owner_id, consent_id, "personal_memory")
    collection = json.loads(Path(source_path).read_text(encoding="utf-8"))
    if collection.get("schema_version") != "1.0.0" or not isinstance(collection.get("sources"), list):
        raise ValueError("unsupported research collection schema")

    previous = {
        (str(record.metadata.get("research_source_id")), str(record.metadata.get("research_claim_id"))): record
        for record in organism.memory.iter_visible(owner_id)
        if record.metadata.get("research_collection_id") == collection["collection_id"]
        and record.metadata.get("research_claim_id")
    }
    added = unchanged = indexed = skipped = 0
    ids: list[str] = []
    for source in collection["sources"]:
        source_id = str(source["id"])
        claims = source.get("claims", [])
        if not claims:
            # A source with no extracted claims is intentionally not a memory.
            continue
        for claim in claims:
            if not isinstance(claim, str) or not claim.strip():
                continue
            claim_id = _claim_id(claim)
            key = (source_id, claim_id)
            body = {
                "claim": claim.strip(),
                "source_title": source["title"],
                "publisher": source["publisher"],
                "url": source["url"],
                "published": source.get("published"),
                "topics": source.get("topics", []),
                "evidence_status": source["evidence_status"],
                "source_limitations": source.get("limitations", []),
            }
            content = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            old = previous.get(key)
            if old and old.metadata.get("content_hash") == digest:
                unchanged += 1
                ids.append(old.id)
                continue
            metadata = {
                "research_collection_id": collection["collection_id"],
                "research_source_id": source_id,
                "research_claim_id": claim_id,
                "research_topics": source.get("topics", []),
                "evidence_status": source["evidence_status"],
                "content_hash": digest,
                "memory_role": "atomic_research_claim",
                "claim_text": claim.strip(),
            }
            if old:
                record, _link, outcome = organism.long_term_memory.supersede(
                    owner_id=owner_id, memory_id=old.id, kind=MemoryKind.SEMANTIC,
                    content=content, source=f"research:{source['publisher']}:{source['url']}",
                    consent_id=consent_id, metadata=metadata,
                    note="Research claim metadata updated; previous version retained.",
                )
            else:
                record, outcome = organism.long_term_memory.add(
                    owner_id=owner_id, kind=MemoryKind.SEMANTIC, content=content,
                    source=f"research:{source['publisher']}:{source['url']}",
                    consent_id=consent_id,
                    fact_key=f"research.{collection['collection_id']}.{source_id}.{claim_id}",
                    metadata=metadata,
                )
            added += 1
            ids.append(record.id)
            if outcome.status == "indexed":
                indexed += 1
            else:
                skipped += 1

    return ResearchAssimilationReport(added, unchanged, indexed, skipped, tuple(ids))
