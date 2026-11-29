"""Assimilate owner-authored profile knowledge into cognitive memory.

The profile JSON is an import/bootstrap source, not the runtime memory model.
After assimilation, facts live as consent-scoped semantic/episodic memories and
are retrieved through the organism's memory system. No filesystem folder is
consulted during recall.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from artificial_human.core.models import MemoryKind
from artificial_human.knowledge.profile_loader import ProfileChunk, load_profile, profile_chunks
from artificial_human.memory.repository import ConsentRequiredError
from artificial_human.organism import ArtificialOrganism


@dataclass(frozen=True, slots=True)
class AssimilationReport:
    assimilated: int
    unchanged: int
    indexed: int
    index_skipped_or_failed: int
    memory_ids: tuple[str, ...]


def _kind_for(chunk: ProfileChunk) -> MemoryKind:
    # Biographical events are episodic; stable concepts and capabilities are semantic.
    if chunk.category in {"employment", "projects", "education", "certifications"}:
        return MemoryKind.EPISODIC
    return MemoryKind.SEMANTIC


def assimilate_profile(
    organism: ArtificialOrganism,
    profile_path: str | Path,
    *,
    consent_id: str,
) -> AssimilationReport:
    """Learn profile facts into the live organism, requiring existing owner consent.

    Stable chunk IDs make repeated imports idempotent within the current memory
    lifetime. A changed chunk supersedes its previous representation. The source
    JSON is never used as a retrieval backend.
    """
    owner_id = organism.owner_id
    if not consent_id.strip():
        raise ConsentRequiredError("An explicit personal_memory consent_id is required")
    profile = load_profile(profile_path)
    chunks = profile_chunks(profile)

    # Validate consent before doing any work; repository writes enforce it again.
    if not organism.memory.has_active_consent(owner_id, "personal_memory"):
        raise ConsentRequiredError("Active personal_memory consent is required")
    organism.memory._consent(owner_id, consent_id, "personal_memory")

    existing = organism.memory.iter_visible(owner_id)
    by_chunk = {
        str(item.metadata.get("profile_chunk_id")): item
        for item in existing
        if item.metadata.get("profile_id") == profile["profile_id"]
        and item.metadata.get("profile_chunk_id")
    }

    assimilated = unchanged = indexed = index_skipped = 0
    memory_ids: list[str] = []
    for chunk in chunks:
        previous = by_chunk.get(chunk.chunk_id)
        if previous and previous.metadata.get("content_hash") == chunk.content_hash:
            unchanged += 1
            memory_ids.append(previous.id)
            continue

        metadata = {
            **chunk.metadata,
            "profile_chunk_id": chunk.chunk_id,
            "content_hash": chunk.content_hash,
            "memory_role": "learned_owner_knowledge",
            "retrieval_policy": "associative_contextual",
        }
        if previous:
            record, _link, outcome = organism.long_term_memory.supersede(
                owner_id=owner_id,
                memory_id=previous.id,
                kind=_kind_for(chunk),
                content=chunk.content,
                source=f"profile_assimilation:{chunk.source}",
                consent_id=consent_id,
                metadata=metadata,
                epistemic_status="asserted",
                note="Owner profile chunk updated; prior representation retained as history.",
            )
        else:
            record, outcome = organism.long_term_memory.add(
                owner_id=owner_id,
                kind=_kind_for(chunk),
                content=chunk.content,
                source=f"profile_assimilation:{chunk.source}",
                consent_id=consent_id,
                fact_key=f"profile.{chunk.category}.{chunk.chunk_id}",
                epistemic_status="asserted",
                metadata=metadata,
            )
        assimilated += 1
        memory_ids.append(record.id)
        if outcome.status == "indexed":
            indexed += 1
        else:
            index_skipped += 1

    return AssimilationReport(
        assimilated=assimilated,
        unchanged=unchanged,
        indexed=indexed,
        index_skipped_or_failed=index_skipped,
        memory_ids=tuple(memory_ids),
    )
