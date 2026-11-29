"""Assimilate owner-authored profile knowledge into cognitive memory.

The profile JSON is an import/bootstrap source, not the runtime memory model.
After assimilation, facts live as consent-scoped semantic/episodic memories and
are retrieved through the organism's memory system. No filesystem folder is
consulted during recall.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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
    *,
    source_path: str | Path,
    owner_id: str,
    explicit_consent: bool,
) -> AssimilationReport:
    """Incrementally assimilate a profile using the owner's explicit consent."""
    if not explicit_consent:
        raise ConsentRequiredError("explicit owner consent is required for profile assimilation")
    if not owner_id.strip():
        raise ValueError("owner_id is required")

    profile = load_profile(source_path)
    chunks = profile_chunks(profile)
    assimilated = unchanged = indexed = skipped = 0
    memory_ids: list[str] = []

    for chunk in chunks:
        outcome = organism.remember(
            chunk.content,
            owner_id=owner_id,
            kind=_kind_for(chunk),
            source=f"profile:{chunk.category}:{chunk.key}",
            consent=True,
            metadata={"profile_category": chunk.category, "profile_key": chunk.key},
        )
        memory_ids.append(outcome.memory_id)
        if outcome.created:
            assimilated += 1
        else:
            unchanged += 1
        if outcome.indexed:
            indexed += 1
        else:
            skipped += 1

    return AssimilationReport(assimilated, unchanged, indexed, skipped, tuple(memory_ids))
