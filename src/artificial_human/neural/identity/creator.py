"""Source-defined creator provenance inside Sky's neural core.

Distinct from runtime conversation memory and never emits greeting prompts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from artificial_human.identity.constitution import (
    CORE_IDENTITY_VERSION,
    ENTITY_DEVELOPMENT_STAGE,
    ENTITY_NAME,
    ENTITY_TYPE,
    FOUNDER_GITHUB_URL,
    FOUNDER_LINKEDIN_URL,
    FOUNDER_NAME,
)

CREATOR_NAME = FOUNDER_NAME
SYSTEM_IDENTITY = f"{ENTITY_NAME} / {ENTITY_TYPE}"
CREATOR_RELATIONSHIP = "Human creator, founder, and project owner of Sky (Artificial Human)"
CREATOR_PROVENANCE = "explicitly_established_in_source_code"
CREATOR_GITHUB_URL = FOUNDER_GITHUB_URL
CREATOR_LINKEDIN_URL = FOUNDER_LINKEDIN_URL


@dataclass(frozen=True, slots=True)
class CoreCreatorIdentity:
    """Immutable structural identity record stored inside the neural source tree."""

    creator: str
    system_identity: str
    entity_name: str
    entity_type: str
    development_stage: str
    relationship: str
    provenance: str
    constitution_version: str
    github_url: str
    linkedin_url: str
    non_greeting_invariant: bool = True

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def core_creator_record() -> CoreCreatorIdentity:
    """Return Sky's permanent source-defined creator identity record."""
    return CoreCreatorIdentity(
        creator=CREATOR_NAME,
        system_identity=SYSTEM_IDENTITY,
        entity_name=ENTITY_NAME,
        entity_type=ENTITY_TYPE,
        development_stage=ENTITY_DEVELOPMENT_STAGE,
        relationship=CREATOR_RELATIONSHIP,
        provenance=CREATOR_PROVENANCE,
        constitution_version=CORE_IDENTITY_VERSION,
        github_url=CREATOR_GITHUB_URL,
        linkedin_url=CREATOR_LINKEDIN_URL,
    )


__all__ = [
    "CREATOR_GITHUB_URL",
    "CREATOR_LINKEDIN_URL",
    "CREATOR_NAME",
    "CREATOR_PROVENANCE",
    "CREATOR_RELATIONSHIP",
    "CoreCreatorIdentity",
    "SYSTEM_IDENTITY",
    "core_creator_record",
]
