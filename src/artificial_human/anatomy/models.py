"""Typed anatomical building blocks; descriptive only, with no neural dynamics."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import StrEnum

class EvidenceLevel(StrEnum):
    ESTABLISHED = "established_anatomy"
    VARIABLE = "anatomical_variation"
    APPROXIMATE = "approximate_functional_localization"
    RESEARCH = "active_research"
    UNKNOWN = "unknown"

class StructureKind(StrEnum):
    DIVISION = "division"
    REGION = "region"
    SUBREGION = "subregion"
    NUCLEUS = "nucleus"
    CORTICAL_AREA = "cortical_area"
    FIBER_TRACT = "fiber_tract"
    VENTRICLE = "ventricle"
    NERVE = "cranial_nerve"
    SUPPORT = "support_structure"

@dataclass(frozen=True, slots=True)
class BrainStructure:
    id: str
    name: str
    kind: StructureKind
    parent_id: str | None
    developmental_division: str
    description: str
    laterality: str = "midline_or_not_applicable"
    evidence: EvidenceLevel = EvidenceLevel.ESTABLISHED
    aliases: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    def __post_init__(self) -> None:
        if not self.id or not self.id.replace(".", "").replace("_", "").isalnum():
            raise ValueError("structure id must be a stable dotted/underscored identifier")
        if not self.name.strip() or not self.description.strip():
            raise ValueError("name and description are required")
        if self.laterality not in {"left", "right", "bilateral", "midline_or_not_applicable"}:
            raise ValueError("unsupported laterality")

@dataclass(frozen=True, slots=True)
class BrainConnection:
    id: str
    name: str
    source_ids: tuple[str, ...]
    target_ids: tuple[str, ...]
    connection_type: str
    direction: str
    description: str
    evidence: EvidenceLevel = EvidenceLevel.ESTABLISHED
    notes: tuple[str, ...] = ()
    def __post_init__(self) -> None:
        if not self.id or not self.source_ids or not self.target_ids:
            raise ValueError("connection id, source and target are required")
        if self.connection_type not in {"commissural", "association", "projection", "peduncle", "fluid", "diffuse_network", "tract", "other"}:
            raise ValueError("unsupported connection type")
        if self.direction not in {"afferent", "efferent", "bidirectional", "flow", "mixed"}:
            raise ValueError("unsupported connection direction")

@dataclass(frozen=True, slots=True)
class VentricularFlow:
    sequence: tuple[str, ...] = field(default_factory=tuple)
    description: str = "CSF pathway; fourth-ventricle outlets also reach subarachnoid spaces."
