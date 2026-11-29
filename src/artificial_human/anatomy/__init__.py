"""Brain anatomical substrate: structural inventory only, no cognition or simulation."""
from .data import CONNECTIONS, STRUCTURES, VENTRICULAR_FLOW
from .expanded import EXTENDED_CONNECTIONS, EXTENDED_STRUCTURES
from .models import BrainConnection, BrainStructure, EvidenceLevel, StructureKind

ALL_STRUCTURES = STRUCTURES + EXTENDED_STRUCTURES
ALL_CONNECTIONS = CONNECTIONS + EXTENDED_CONNECTIONS
_BY_ID = {item.id: item for item in ALL_STRUCTURES}

def get_structure(identifier: str) -> BrainStructure:
    try:
        return _BY_ID[identifier]
    except KeyError as exc:
        raise KeyError(f"unknown brain structure: {identifier}") from exc

def structures_by_division(division: str) -> tuple[BrainStructure, ...]:
    return tuple(item for item in ALL_STRUCTURES if item.developmental_division == division)

def children_of(identifier: str) -> tuple[BrainStructure, ...]:
    get_structure(identifier)
    return tuple(item for item in ALL_STRUCTURES if item.parent_id == identifier)

def validate_atlas() -> tuple[str, ...]:
    errors: list[str] = []
    for item in ALL_STRUCTURES:
        if item.parent_id is not None and item.parent_id not in _BY_ID:
            errors.append(f"{item.id}: missing parent {item.parent_id}")
        if item.parent_id == item.id:
            errors.append(f"{item.id}: cannot parent itself")
    ids = [item.id for item in ALL_STRUCTURES]
    if len(ids) != len(set(ids)):
        errors.append("duplicate structure IDs")
    for connection in ALL_CONNECTIONS:
        for endpoint in (*connection.source_ids, *connection.target_ids):
            if endpoint not in _BY_ID:
                errors.append(f"{connection.id}: missing endpoint {endpoint}")
    for identifier in VENTRICULAR_FLOW.sequence:
        if identifier not in _BY_ID:
            errors.append(f"ventricular flow: missing structure {identifier}")
    return tuple(errors)

__all__ = ["BrainConnection","BrainStructure","EvidenceLevel","StructureKind","STRUCTURES","CONNECTIONS","EXTENDED_STRUCTURES","EXTENDED_CONNECTIONS","ALL_STRUCTURES","ALL_CONNECTIONS","VENTRICULAR_FLOW","get_structure","structures_by_division","children_of","validate_atlas"]
