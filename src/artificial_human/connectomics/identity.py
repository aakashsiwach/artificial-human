"""Confidence-aware cell identity and molecular annotation.

Cell identity in connectomes is hierarchical (e.g. FlyWire's super-class →
class → cell type; Schlegel et al., 2024, *Nature* 634:139) and often
uncertain. Transmitter identity in EM data is usually a *prediction* from
synapse images (Eckstein et al., 2024, *Cell* 187:2574), reported as a
probability distribution.

Two rules follow:

* ``unknown`` and ``other`` are first-class terms. Nothing forces a cell
  into a leaf type, or into an excitatory/inhibitory class.
* Transmitter → sign is not a property of the transmitter. It depends on the
  postsynaptic receptor (glutamate is inhibitory via GluCl in *Drosophila*;
  Liu & Wilson, 2013, *PNAS* 110:10294). ``functional_sign`` therefore needs
  an explicit, named sign map and returns ``"unknown"`` when evidence is weak.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from artificial_human.connectomics.models import NeuronKey
from artificial_human.connectomics.provenance import EvidenceCategory, ReviewState

UNKNOWN = "unknown"
OTHER = "other"


class Laterality(StrEnum):
    LEFT = "left"
    RIGHT = "right"
    MIDLINE = "midline"
    BILATERAL = "bilateral"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class CellTypeOntology:
    """Versioned term hierarchy: ``parents[term]`` is its parent (``None`` for roots)."""

    name: str
    version: str
    parents: Mapping[str, str | None]

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.version.strip():
            raise ValueError("ontology requires a name and version")
        if UNKNOWN not in self.parents or OTHER not in self.parents:
            raise ValueError("ontology must define 'unknown' and 'other' terms")
        for term, parent in self.parents.items():
            if parent is not None and parent not in self.parents:
                raise ValueError(f"term {term!r} has undefined parent {parent!r}")
        for term in self.parents:
            self.ancestors(term)  # raises on cycles

    def ancestors(self, term: str) -> tuple[str, ...]:
        if term not in self.parents:
            raise KeyError(f"term {term!r} is not in ontology {self.name}@{self.version}")
        chain: list[str] = []
        current = self.parents[term]
        while current is not None:
            if current in chain or current == term:
                raise ValueError(f"cycle in ontology at {term!r}")
            chain.append(current)
            current = self.parents[current]
        return tuple(chain)

    def is_a(self, term: str, ancestor: str) -> bool:
        return term == ancestor or ancestor in self.ancestors(term)


@dataclass(frozen=True, slots=True)
class TransmitterPrediction:
    """Probability distribution over transmitters from a named model."""

    probabilities: Mapping[str, float]
    model: str
    model_version: str
    evidence: EvidenceCategory = EvidenceCategory.PREDICTED

    def __post_init__(self) -> None:
        if not self.model.strip() or not self.model_version.strip():
            raise ValueError("transmitter prediction requires model and model_version")
        if self.evidence is not EvidenceCategory.PREDICTED:
            raise ValueError("model transmitter calls are predicted evidence")
        if not self.probabilities:
            raise ValueError("probability distribution is empty")
        for name, value in self.probabilities.items():
            if not name.strip() or not math.isfinite(value) or value < 0:
                raise ValueError("probabilities must be finite and non-negative")
        if abs(sum(self.probabilities.values()) - 1.0) > 1e-6:
            raise ValueError("transmitter probabilities must sum to 1")

    def top(self) -> tuple[str, float]:
        return max(sorted(self.probabilities.items()), key=lambda item: item[1])

    def entropy_bits(self) -> float:
        return -sum(p * math.log2(p) for p in self.probabilities.values() if p > 0)


@dataclass(frozen=True, slots=True)
class SignMap:
    """Named, species-specific assumption mapping transmitters to sign."""

    name: str
    signs: Mapping[str, str]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("sign map requires a name")
        if any(sign not in {"excitatory", "inhibitory", "modulatory"} for sign in self.signs.values()):
            raise ValueError("signs must be excitatory, inhibitory or modulatory")


def functional_sign(
    prediction: TransmitterPrediction | None, sign_map: SignMap, *, min_probability: float = 0.7
) -> str:
    if prediction is None:
        return UNKNOWN
    transmitter, probability = prediction.top()
    if probability < min_probability:
        return UNKNOWN
    return sign_map.signs.get(transmitter, UNKNOWN)


@dataclass(frozen=True, slots=True)
class IdentityAnnotation:
    neuron: NeuronKey
    cell_type: str
    ontology: CellTypeOntology
    source: str
    evidence: EvidenceCategory
    confidence: float
    annotation_version: int = 1
    region: str | None = None
    laterality: Laterality = Laterality.UNKNOWN
    markers: tuple[str, ...] = ()
    transmitter: TransmitterPrediction | None = None
    review_state: ReviewState = ReviewState.UNREVIEWED
    notes: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        self.ontology.ancestors(self.cell_type)  # term must exist
        if not self.source.strip():
            raise ValueError("annotation requires a source")
        if not (math.isfinite(self.confidence) and 0.0 <= self.confidence <= 1.0):
            raise ValueError("annotation confidence must be in [0, 1]")
        if self.annotation_version < 1:
            raise ValueError("annotation_version starts at 1")

    def lineage(self) -> tuple[str, ...]:
        return (self.cell_type, *self.ontology.ancestors(self.cell_type))

    def as_dict(self) -> dict[str, Any]:
        return {
            "neuron": str(self.neuron),
            "cell_type": self.cell_type,
            "lineage": list(self.lineage()),
            "ontology": f"{self.ontology.name}@{self.ontology.version}",
            "source": self.source,
            "evidence": self.evidence.value,
            "confidence": self.confidence,
            "annotation_version": self.annotation_version,
            "region": self.region,
            "laterality": self.laterality.value,
            "markers": list(self.markers),
            "transmitter": None if self.transmitter is None else {
                "probabilities": dict(sorted(self.transmitter.probabilities.items())),
                "model": self.transmitter.model,
                "model_version": self.transmitter.model_version,
                "evidence": self.transmitter.evidence.value,
            },
            "review_state": self.review_state.value,
        }


def fixture_ontology() -> CellTypeOntology:
    """Small ontology matching the synthetic connectome's cell types."""
    return CellTypeOntology(
        name="tiny-synthetic-cell-types",
        version="1",
        parents={
            UNKNOWN: None,
            OTHER: None,
            "neuron": None,
            "local": "neuron",
            "projection_class": "neuron",
            "relay": "projection_class",
            "projection": "projection_class",
            "integrator": "local",
            "interneuron": "local",
        },
    )
