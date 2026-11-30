"""Synthetic ZAPBench-schema zebrafish activity sample and H01 fragment reference.

Research basis:
- Google Research, "ZAPBench: a benchmark for whole-brain activity prediction
  in zebrafish" (ICLR 2025).
- Google Research & Harvard, "Ten years of neuroscience at Google yields maps
  of human brain" (H01 human temporal cortex sample, 2024).

All records generated here are explicitly labelled synthetic or metadata-only.
ZAPBench and Fish1 specimens must never be merged across specimens.
"""
from __future__ import annotations

from datetime import date
import math
import random

from artificial_human.connectomics.activity import (
    ActivityRecording,
    Epoch,
    SignalKind,
    TemporalSplit,
    temporal_split,
)
from artificial_human.connectomics.provenance import EvidenceCategory, Provenance

H01_FRAGMENT_SUMMARY: dict[str, object] = {
    "dataset": "h01-release",
    "source_url": "https://h01-release.storage.googleapis.com/landing.html",
    "blog_url": "https://research.google/blog/ten-years-of-neuroscience-at-google-yields-maps-of-human-brain/",
    "specimen_note": "1 mm^3 surgical human left anterior temporal lobe sample (epilepsy patient)",
    "approx_cells": 57_000,
    "approx_neurons": 16_000,
    "approx_glia": 32_000,
    "approx_vascular_cells": 8_000,
    "approx_synapses_blog": 150_000_000,
    "approx_synapses_release": 183_000_000,
    "single_synapse_fraction": 0.965,
    "multi_synapse_ge4_fraction": 0.00092,
    "evidence_status": "metadata_summary_only",
    "is_whole_human_brain": False,
}


def build_zapbench_style_recording(
    *,
    num_cells: int = 12,
    num_frames: int = 120,
    seed: int = 7,
) -> tuple[ActivityRecording, TemporalSplit]:
    """Build a synthetic ZAPBench-schema recording with VR stimulus epochs."""
    if num_cells < 2 or num_frames < 50:
        raise ValueError("num_cells >= 2 and num_frames >= 50 are required")
    rng = random.Random(seed)
    cell_ids = tuple(f"zf-cell-{i:03d}" for i in range(num_cells))
    epochs = (
        Epoch(0, num_frames // 3, "dark_rest"),
        Epoch(num_frames // 3, (2 * num_frames) // 3, "grating_left"),
        Epoch((2 * num_frames) // 3, num_frames, "grating_right"),
    )
    traces: list[tuple[float, ...]] = []
    state = [0.1 * i / num_cells for i in range(num_cells)]
    for t in range(num_frames):
        if t < num_frames // 3:
            stim = 0.0
        elif t < (2 * num_frames) // 3:
            stim = 0.45 * math.sin(0.25 * t)
        else:
            stim = -0.35 * math.cos(0.2 * t)
        next_state: list[float] = []
        for idx in range(num_cells):
            left = state[(idx - 1) % num_cells]
            polarity = 1.0 if idx % 2 == 0 else -0.6
            val = 0.65 * state[idx] + 0.18 * left + 0.22 * polarity * stim + rng.gauss(0.0, 0.03)
            next_state.append(round(max(-2.0, min(2.0, val)), 6))
        state = next_state
        traces.append(tuple(state))

    recording = ActivityRecording(
        recording_id=f"zapbench-synthetic-{seed}",
        provenance=Provenance(
            source_url="https://sites.research.google/gr/neural-mapping/datasets/",
            dataset="zapbench-synthetic-schema",
            dataset_version="1.0",
            specimen_id="fish-zapbench-synthetic-01",
            species="Danio rerio",
            modality="4d_light_sheet_calcium_synthetic",
            coordinate_frame="light-sheet-voxel",
            coordinate_units="um",
            licence="CC-BY-4.0",
            attribution="Synthetic schema sample derived from ZAPBench conventions",
            evidence=EvidenceCategory.SYNTHETIC,
            acquisition_date=date(2026, 11, 29),
            confidence=1.0,
        ),
        signal_kind=SignalKind.DELTA_F_OVER_F,
        sampling_rate_hz=2.0,
        cell_ids=cell_ids,
        traces=tuple(traces),
        epochs=epochs,
    )
    split = temporal_split(num_frames, context=4, horizon=6)
    return recording, split
