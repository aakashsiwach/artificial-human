"""Structural connectome records.

Identifiers are scoped by ``(dataset, dataset_version, specimen_id)``. Cells
from different specimens are never the same object, even if their IDs or
positions coincide: cross-specimen correspondence needs an explicit,
confidence-bearing mapping (see the Phase 3 alignment work), not a join.

A synapse record is one detected contact site. Several records may connect
the same ordered neuron pair. Their *count* is an anatomical quantity; it is
not synaptic efficacy, conductance, sign or causal influence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from artificial_human.connectomics.provenance import EvidenceCategory


@dataclass(frozen=True, slots=True, order=True)
class SpecimenKey:
    dataset: str
    dataset_version: str
    specimen_id: str

    def __str__(self) -> str:
        return f"{self.dataset}@{self.dataset_version}/{self.specimen_id}"


@dataclass(frozen=True, slots=True, order=True)
class NeuronKey:
    specimen: SpecimenKey
    neuron_id: str

    def __str__(self) -> str:
        return f"{self.specimen}#{self.neuron_id}"


def _point(value: Any, name: str) -> tuple[float, float, float] | None:
    if value is None:
        return None
    if not isinstance(value, list | tuple) or len(value) != 3:
        raise ValueError(f"{name} must be a 3-element coordinate")
    point = (float(value[0]), float(value[1]), float(value[2]))
    if not all(math.isfinite(axis) for axis in point):
        raise ValueError(f"{name} coordinates must be finite")
    return point


def _confidence(value: Any) -> float:
    confidence = float(value)
    if not (math.isfinite(confidence) and 0.0 <= confidence <= 1.0):
        raise ValueError("confidence must be in [0, 1]")
    return confidence


@dataclass(frozen=True, slots=True)
class NeuronRecord:
    key: NeuronKey
    evidence: EvidenceCategory
    confidence: float
    region: str | None = None
    cell_type: str | None = None
    soma_position: tuple[float, float, float] | None = None
    morphology_ref: str | None = None

    @classmethod
    def from_mapping(cls, specimen: SpecimenKey, row: dict[str, Any]) -> NeuronRecord:
        neuron_id = str(row.get("id", "")).strip()
        if not neuron_id:
            raise ValueError("neuron record requires an id")
        return cls(
            key=NeuronKey(specimen, neuron_id),
            evidence=EvidenceCategory(row["evidence"]),
            confidence=_confidence(row.get("confidence", 1.0)),
            region=row.get("region"),
            cell_type=row.get("cell_type"),
            soma_position=_point(row.get("soma"), "soma"),
            morphology_ref=row.get("morphology_ref"),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.key.neuron_id,
            "specimen": str(self.key.specimen),
            "evidence": self.evidence.value,
            "confidence": self.confidence,
            "region": self.region,
            "cell_type": self.cell_type,
            "soma": list(self.soma_position) if self.soma_position else None,
            "morphology_ref": self.morphology_ref,
        }


@dataclass(frozen=True, slots=True)
class SynapseRecord:
    synapse_id: str
    specimen: SpecimenKey
    pre: NeuronKey
    post: NeuronKey
    evidence: EvidenceCategory
    confidence: float
    position: tuple[float, float, float] | None = None
    region: str | None = None

    @classmethod
    def from_mapping(cls, specimen: SpecimenKey, row: dict[str, Any]) -> SynapseRecord:
        synapse_id = str(row.get("id", "")).strip()
        pre = str(row.get("pre", "")).strip()
        post = str(row.get("post", "")).strip()
        if not synapse_id or not pre or not post:
            raise ValueError("synapse record requires id, pre and post")
        return cls(
            synapse_id=synapse_id,
            specimen=specimen,
            pre=NeuronKey(specimen, pre),
            post=NeuronKey(specimen, post),
            evidence=EvidenceCategory(row["evidence"]),
            confidence=_confidence(row.get("confidence", 1.0)),
            position=_point(row.get("position"), "position"),
            region=row.get("region"),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.synapse_id,
            "pre": self.pre.neuron_id,
            "post": self.post.neuron_id,
            "evidence": self.evidence.value,
            "confidence": self.confidence,
            "position": list(self.position) if self.position else None,
            "region": self.region,
        }
