"""Versioned, confidence-aware structure/activity correspondence.

Fish Fire&Wire-style work (functional imaging followed by EM of the *same*
animal) is what makes a cell-level join scientifically meaningful. Across
different animals, cells cannot be matched by approximate position alone.
This module therefore:

* refuses to align a recording with a structural specimen from another
  animal, dataset or dataset version;
* keeps the registration method, version and per-cell confidence;
* keeps unmatched cells on **both** sides visible rather than dropping them;
* forbids one structural neuron from being claimed by two activity cells
  (ambiguous candidates must be resolved, or left unmatched, before a
  version is published).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from artificial_human.connectomics.activity import ActivityRecording
from artificial_human.connectomics.models import NeuronKey, SpecimenKey
from artificial_human.connectomics.provenance import ReviewState, canonical_checksum


@dataclass(frozen=True, slots=True)
class CellMatch:
    activity_cell: str
    neuron_id: str
    confidence: float
    review_state: ReviewState = ReviewState.UNREVIEWED

    def __post_init__(self) -> None:
        if not (math.isfinite(self.confidence) and 0.0 <= self.confidence <= 1.0):
            raise ValueError("match confidence must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class StructureActivityAlignment:
    alignment_id: str
    version: str
    specimen: SpecimenKey
    recording_id: str
    registration_method: str
    matches: tuple[CellMatch, ...]
    unmatched_activity_cells: tuple[str, ...]
    unmatched_neurons: tuple[str, ...]

    @classmethod
    def build(
        cls,
        *,
        alignment_id: str,
        version: str,
        recording: ActivityRecording,
        structural_specimen: SpecimenKey,
        structural_neurons: Iterable[str],
        matches: Iterable[CellMatch],
        registration_method: str,
    ) -> StructureActivityAlignment:
        if not alignment_id.strip() or not version.strip() or not registration_method.strip():
            raise ValueError("alignment_id, version and registration_method are required")
        if recording.specimen != structural_specimen:
            raise ValueError(
                f"cannot align recording from {recording.specimen} with structure from "
                f"{structural_specimen}: cell-level joins require the same specimen and version"
            )
        neurons = set(structural_neurons)
        cells = set(recording.cell_ids)
        match_list = sorted(matches, key=lambda m: m.activity_cell)
        seen_cells: set[str] = set()
        seen_neurons: set[str] = set()
        for match in match_list:
            if match.activity_cell not in cells:
                raise ValueError(f"unknown activity cell {match.activity_cell!r}")
            if match.neuron_id not in neurons:
                raise ValueError(f"unknown structural neuron {match.neuron_id!r}")
            if match.activity_cell in seen_cells:
                raise ValueError(f"activity cell {match.activity_cell!r} matched twice")
            if match.neuron_id in seen_neurons:
                raise ValueError(f"neuron {match.neuron_id!r} claimed by two activity cells")
            seen_cells.add(match.activity_cell)
            seen_neurons.add(match.neuron_id)
        return cls(
            alignment_id=alignment_id,
            version=version,
            specimen=structural_specimen,
            recording_id=recording.recording_id,
            registration_method=registration_method,
            matches=tuple(match_list),
            unmatched_activity_cells=tuple(sorted(cells - seen_cells)),
            unmatched_neurons=tuple(sorted(neurons - seen_neurons)),
        )

    def neuron_for(self, activity_cell: str, *, min_confidence: float = 0.0) -> NeuronKey | None:
        for match in self.matches:
            if match.activity_cell == activity_cell and match.confidence >= min_confidence:
                return NeuronKey(self.specimen, match.neuron_id)
        return None

    def confident_matches(self, min_confidence: float) -> list[CellMatch]:
        return [m for m in self.matches if m.confidence >= min_confidence]

    def checksum(self) -> str:
        return canonical_checksum(self.as_dict(include_checksum=False))

    def as_dict(self, *, include_checksum: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "alignment_id": self.alignment_id,
            "version": self.version,
            "specimen": str(self.specimen),
            "recording_id": self.recording_id,
            "registration_method": self.registration_method,
            "matches": [
                {"activity_cell": m.activity_cell, "neuron_id": m.neuron_id,
                 "confidence": m.confidence, "review_state": m.review_state.value}
                for m in self.matches
            ],
            "unmatched_activity_cells": list(self.unmatched_activity_cells),
            "unmatched_neurons": list(self.unmatched_neurons),
        }
        if include_checksum:
            payload["checksum"] = self.checksum()
        return payload
