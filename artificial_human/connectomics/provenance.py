"""Typed evidence categories and provenance for imported scientific records.

Connectomics data mix several kinds of claim: voxels a microscope observed,
segments a human proofread, labels a model predicted, morphologies a generator
synthesised and states a simulator produced. Treating these as one kind of
"fact" is a known failure mode in connectome analysis (e.g. automated
synapse/transmitter predictions carry per-site error rates; see Eckstein et
al., 2024, Cell, doi:10.1016/j.cell.2024.03.016). This module keeps the
distinction explicit and makes every change of category an auditable
transformation rather than a silent overwrite.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from enum import StrEnum
from typing import Any


class EvidenceCategory(StrEnum):
    """What kind of claim a record makes about the world."""

    OBSERVED = "observed"
    PROOFREAD = "proofread"
    PREDICTED = "predicted"
    SYNTHETIC = "synthetic"
    SIMULATED = "simulated"
    USER_PROVIDED = "user_provided"


class ReviewState(StrEnum):
    UNREVIEWED = "unreviewed"
    IN_REVIEW = "in_review"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    DISPUTED = "disputed"


# Category changes that may be recorded, and only with an explicit reason.
# Synthetic and simulated data can never become biological observations; a
# prediction becomes "proofread" only through a human review transformation.
_ALLOWED_RECLASSIFICATIONS: frozenset[tuple[EvidenceCategory, EvidenceCategory]] = frozenset(
    {
        (EvidenceCategory.OBSERVED, EvidenceCategory.PROOFREAD),
        (EvidenceCategory.PREDICTED, EvidenceCategory.PROOFREAD),
        (EvidenceCategory.PROOFREAD, EvidenceCategory.PREDICTED),
        (EvidenceCategory.USER_PROVIDED, EvidenceCategory.PROOFREAD),
    }
)


def can_reclassify(source: EvidenceCategory, target: EvidenceCategory) -> bool:
    """Whether evidence may move from ``source`` to ``target`` (with a recorded reason)."""
    return source == target or (source, target) in _ALLOWED_RECLASSIFICATIONS


@dataclass(frozen=True, slots=True)
class Transformation:
    """One step in a record's derivation history."""

    operation: str
    actor: str
    parameters: tuple[tuple[str, str], ...] = ()
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "actor": self.actor,
            "parameters": dict(self.parameters),
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class Provenance:
    """Required source metadata carried by every imported record."""

    source_url: str
    dataset: str
    dataset_version: str
    specimen_id: str
    species: str
    modality: str
    coordinate_frame: str
    coordinate_units: str
    licence: str
    attribution: str
    evidence: EvidenceCategory
    acquisition_date: date | None = None
    brain_region: str | None = None
    confidence: float | None = None
    review_state: ReviewState = ReviewState.UNREVIEWED
    checksum: str | None = None
    transformations: tuple[Transformation, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        required = {
            "source_url": self.source_url,
            "dataset": self.dataset,
            "dataset_version": self.dataset_version,
            "specimen_id": self.specimen_id,
            "species": self.species,
            "modality": self.modality,
            "coordinate_frame": self.coordinate_frame,
            "coordinate_units": self.coordinate_units,
            "licence": self.licence,
            "attribution": self.attribution,
        }
        missing = sorted(name for name, value in required.items() if not str(value).strip())
        if missing:
            raise ValueError(f"provenance is missing required fields: {', '.join(missing)}")
        if not isinstance(self.evidence, EvidenceCategory):
            raise TypeError("evidence must be an EvidenceCategory")
        if self.confidence is not None and not (
            math.isfinite(self.confidence) and 0.0 <= self.confidence <= 1.0
        ):
            raise ValueError("confidence must be in [0, 1]")

    def with_transformation(self, transformation: Transformation) -> Provenance:
        return replace(self, transformations=(*self.transformations, transformation))

    def reclassified(self, target: EvidenceCategory, *, actor: str, reason: str) -> Provenance:
        """Return a copy in a new evidence category, recording why.

        Raises ``ValueError`` for forbidden changes such as synthetic→observed.
        """
        if target == self.evidence:
            return self
        if not actor.strip() or not reason.strip():
            raise ValueError("reclassification requires an actor and a reason")
        if (self.evidence, target) not in _ALLOWED_RECLASSIFICATIONS:
            raise ValueError(f"evidence cannot change from {self.evidence} to {target}")
        step = Transformation(
            "reclassify_evidence",
            actor,
            (("from", self.evidence.value), ("to", target.value)),
            reason,
        )
        return replace(self, evidence=target, transformations=(*self.transformations, step))

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_url": self.source_url,
            "dataset": self.dataset,
            "dataset_version": self.dataset_version,
            "specimen_id": self.specimen_id,
            "species": self.species,
            "modality": self.modality,
            "coordinate_frame": self.coordinate_frame,
            "coordinate_units": self.coordinate_units,
            "licence": self.licence,
            "attribution": self.attribution,
            "evidence": self.evidence.value,
            "acquisition_date": self.acquisition_date.isoformat() if self.acquisition_date else None,
            "brain_region": self.brain_region,
            "confidence": self.confidence,
            "review_state": self.review_state.value,
            "checksum": self.checksum,
            "transformations": [step.as_dict() for step in self.transformations],
        }


def canonical_checksum(payload: Mapping[str, Any] | list[Any]) -> str:
    """SHA-256 of canonical JSON (sorted keys, no whitespace)."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "sha256:" + hashlib.sha256(encoded.encode("ascii")).hexdigest()
