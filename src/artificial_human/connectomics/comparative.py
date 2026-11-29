"""Comparative connectome models for non-human reference organisms.

This module deliberately keeps C. elegans data separate from the human brain atlas.
It models imported observations; it does not synthesize missing neurons or edges.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class SynapseKind(StrEnum):
    CHEMICAL = "chemical"
    GAP_JUNCTION = "gap_junction"
    NEUROMUSCULAR = "neuromuscular"


@dataclass(frozen=True, slots=True)
class ConnectomeDataset:
    dataset_id: str
    species: str
    strain_or_sex: str
    developmental_stage: str
    publication_year: int
    source: str
    neuron_count_reported: int
    neuron_class_count_reported: int | None = None
    chemical_synapses_reported: int | None = None
    gap_junctions_reported: int | None = None
    neuromuscular_junctions_reported: int | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.dataset_id or not self.species or not self.source:
            raise ValueError("dataset identity and provenance are required")
        if self.publication_year < 1900:
            raise ValueError("publication year is invalid")
        for value in (
            self.neuron_count_reported,
            self.neuron_class_count_reported,
            self.chemical_synapses_reported,
            self.gap_junctions_reported,
            self.neuromuscular_junctions_reported,
        ):
            if value is not None and value < 0:
                raise ValueError("reported counts cannot be negative")


@dataclass(frozen=True, slots=True)
class NeuronRecord:
    neuron_id: str
    neuron_class: str | None = None
    laterality: str = "unknown"
    source_dataset_id: str = ""

    def __post_init__(self) -> None:
        if not self.neuron_id.strip() or not self.source_dataset_id.strip():
            raise ValueError("neuron ID and source dataset are required")
        if self.laterality not in {"left", "right", "midline", "bilateral", "unknown"}:
            raise ValueError("unsupported laterality")


@dataclass(frozen=True, slots=True)
class SynapticConnection:
    source_neuron_id: str
    target_id: str
    kind: SynapseKind
    count: float
    source_dataset_id: str
    target_is_muscle: bool = False

    def __post_init__(self) -> None:
        if not self.source_neuron_id or not self.target_id or not self.source_dataset_id:
            raise ValueError("connection endpoints and provenance are required")
        if self.count < 0:
            raise ValueError("connection count/weight cannot be negative")
        if self.kind == SynapseKind.NEUROMUSCULAR and not self.target_is_muscle:
            raise ValueError("neuromuscular connection must target a muscle")
        if self.kind != SynapseKind.NEUROMUSCULAR and self.target_is_muscle:
            raise ValueError("neuron-to-muscle target requires neuromuscular kind")


WHITE_1986 = ConnectomeDataset(
    dataset_id="celegans.white_1986.hermaphrodite",
    species="Caenorhabditis elegans",
    strain_or_sex="hermaphrodite",
    developmental_stage="adult hermaphrodite (canonical reconstruction)",
    publication_year=1986,
    source="https://doi.org/10.1098/rstb.1986.0056",
    neuron_count_reported=302,
    neuron_class_count_reported=118,
    chemical_synapses_reported=5000,
    gap_junctions_reported=600,
    neuromuscular_junctions_reported=2000,
    notes=(
        "Counts are approximate values reported in the supplied White et al. abstract.",
        "The canonical reconstruction combines serial-section reconstructions; it is not a single-animal digital volume.",
        "Reported totals are not interchangeable with later curated/digitized dataset counts.",
    ),
)


def validate_connectome(
    dataset: ConnectomeDataset,
    neurons: tuple[NeuronRecord, ...],
    connections: tuple[SynapticConnection, ...],
) -> tuple[str, ...]:
    """Validate imported records without assuming the reported totals are exact."""
    errors: list[str] = []
    neuron_ids = [neuron.neuron_id for neuron in neurons]
    if len(neuron_ids) != len(set(neuron_ids)):
        errors.append("duplicate neuron IDs")
    known = set(neuron_ids)
    for neuron in neurons:
        if neuron.source_dataset_id != dataset.dataset_id:
            errors.append(f"{neuron.neuron_id}: dataset provenance mismatch")
    for edge in connections:
        if edge.source_dataset_id != dataset.dataset_id:
            errors.append(f"{edge.source_neuron_id}->{edge.target_id}: dataset provenance mismatch")
        if edge.source_neuron_id not in known:
            errors.append(f"unknown source neuron: {edge.source_neuron_id}")
        if not edge.target_is_muscle and edge.target_id not in known:
            errors.append(f"unknown target neuron: {edge.target_id}")
    return tuple(errors)
