"""Functional activity recordings, forecasts and leakage-safe temporal splits.

The contract follows the separation used by ZAPBench (Lueckmann et al., 2025,
ICLR; whole-brain larval zebrafish light-sheet activity forecasting): measured
or derived traces, inferred events and model forecasts are distinct
artefacts, and evaluation uses contiguous temporal segments rather than
random frame sampling (random sampling leaks autocorrelated neighbours into
the test set).

``ActivityRecording`` never holds forecasts and never carries ``predicted``
evidence. Forecasts are ``ActivityForecast`` objects that always carry
``predicted`` evidence plus the model, version and split that produced them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from artificial_human.connectomics.models import SpecimenKey
from artificial_human.connectomics.provenance import (
    EvidenceCategory,
    Provenance,
    Transformation,
    canonical_checksum,
)

MAX_RECORDING_VALUES = 5_000_000


class SignalKind(StrEnum):
    RAW_FLUORESCENCE = "raw_fluorescence"
    DELTA_F_OVER_F = "delta_f_over_f"
    INFERRED_EVENTS = "inferred_events"
    SIMULATED_RATE = "simulated_rate"


_RECORDING_EVIDENCE = frozenset(
    {EvidenceCategory.OBSERVED, EvidenceCategory.SYNTHETIC, EvidenceCategory.SIMULATED}
)


@dataclass(frozen=True, slots=True)
class Epoch:
    """A stimulus or behavioural condition over ``[start, end)`` frames."""

    start: int
    end: int
    label: str

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start or not self.label.strip():
            raise ValueError("epoch requires 0 <= start < end and a label")


@dataclass(frozen=True, slots=True)
class ActivityRecording:
    recording_id: str
    provenance: Provenance
    signal_kind: SignalKind
    sampling_rate_hz: float
    cell_ids: tuple[str, ...]
    traces: tuple[tuple[float, ...], ...]  # [frame][cell]
    epochs: tuple[Epoch, ...] = ()
    preprocessing: tuple[Transformation, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.recording_id.strip():
            raise ValueError("recording_id is required")
        if self.provenance.evidence not in _RECORDING_EVIDENCE:
            raise ValueError(
                f"recordings hold observed, synthetic or simulated signals, not "
                f"{self.provenance.evidence}; store model output as ActivityForecast"
            )
        if self.signal_kind is SignalKind.SIMULATED_RATE and (
            self.provenance.evidence is not EvidenceCategory.SIMULATED
        ):
            raise ValueError("simulated_rate signals must carry simulated evidence")
        if not (math.isfinite(self.sampling_rate_hz) and self.sampling_rate_hz > 0):
            raise ValueError("sampling_rate_hz must be positive")
        if not self.cell_ids or len(set(self.cell_ids)) != len(self.cell_ids):
            raise ValueError("cell_ids must be non-empty and unique")
        if len(self.traces) < 2:
            raise ValueError("a recording needs at least two frames")
        if len(self.traces) * len(self.cell_ids) > MAX_RECORDING_VALUES:
            raise ValueError("recording exceeds the in-memory value budget")
        width = len(self.cell_ids)
        for frame in self.traces:
            if len(frame) != width or not all(math.isfinite(v) for v in frame):
                raise ValueError("every frame must have one finite value per cell")
        for epoch in self.epochs:
            if epoch.end > len(self.traces):
                raise ValueError("epoch extends past the recording")

    @property
    def specimen(self) -> SpecimenKey:
        p = self.provenance
        return SpecimenKey(p.dataset, p.dataset_version, p.specimen_id)

    @property
    def frames(self) -> int:
        return len(self.traces)

    def checksum(self) -> str:
        return canonical_checksum({"cells": list(self.cell_ids),
                                   "traces": [list(f) for f in self.traces]})

    def summary(self) -> dict[str, Any]:
        return {
            "recording_id": self.recording_id,
            "specimen": str(self.specimen),
            "evidence": self.provenance.evidence.value,
            "signal_kind": self.signal_kind.value,
            "sampling_rate_hz": self.sampling_rate_hz,
            "frames": self.frames,
            "cells": len(self.cell_ids),
            "epochs": [{"start": e.start, "end": e.end, "label": e.label} for e in self.epochs],
            "preprocessing": [t.as_dict() for t in self.preprocessing],
            "checksum": self.checksum(),
        }


@dataclass(frozen=True, slots=True)
class ActivityForecast:
    """Model output. Always ``predicted``; never an observation."""

    recording_id: str
    model: str
    model_version: str
    split_checksum: str
    context_end_frame: int  # forecast starts at this frame index
    cell_ids: tuple[str, ...]
    values: tuple[tuple[float, ...], ...]  # [horizon step][cell]
    evidence: EvidenceCategory = EvidenceCategory.PREDICTED

    def __post_init__(self) -> None:
        if self.evidence is not EvidenceCategory.PREDICTED:
            raise ValueError("a forecast is always predicted evidence")
        if not self.model.strip() or not self.model_version.strip():
            raise ValueError("forecast requires model and model_version")
        if not self.values or any(len(row) != len(self.cell_ids) for row in self.values):
            raise ValueError("forecast values must be [horizon][cell]")


@dataclass(frozen=True, slots=True)
class Segment:
    start: int
    end: int  # exclusive

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True, slots=True)
class TemporalSplit:
    """Contiguous train/validation/test segments separated by guard gaps.

    The gap must be at least ``context + horizon`` frames so that no forecast
    window in one segment can read or predict frames in another.
    """

    train: Segment
    validation: Segment
    test: Segment
    gap: int

    def checksum(self) -> str:
        return canonical_checksum({
            name: [s.start, s.end]
            for name, s in (("train", self.train), ("validation", self.validation),
                            ("test", self.test))
        } | {"gap": self.gap})

    def as_dict(self) -> dict[str, Any]:
        return {
            "train": [self.train.start, self.train.end],
            "validation": [self.validation.start, self.validation.end],
            "test": [self.test.start, self.test.end],
            "gap": self.gap,
            "checksum": self.checksum(),
        }


def temporal_split(
    frames: int,
    *,
    context: int,
    horizon: int,
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> TemporalSplit:
    if context < 1 or horizon < 1:
        raise ValueError("context and horizon must be positive")
    if len(fractions) != 3 or any(f <= 0 for f in fractions) or abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must be three positive values summing to 1")
    gap = context + horizon
    usable = frames - 2 * gap
    lengths = [int(usable * f) for f in fractions]
    if min(lengths) < gap:
        raise ValueError("recording too short for the requested context/horizon split")
    train = Segment(0, lengths[0])
    validation = Segment(train.end + gap, train.end + gap + lengths[1])
    test = Segment(validation.end + gap, validation.end + gap + lengths[2])
    return TemporalSplit(train, validation, test, gap)
