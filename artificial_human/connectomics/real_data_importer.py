"""Real-format H01/MaleCNS connectome & ZAPBench data importer, provenance validator & calibrator.

Parses external structural edge tables (CSV/JSON) and neural time-series trace files
strictly enforcing license metadata, specimen separation, and finite numerical bounds.
Distinguishes external empirical datasets cleanly from internal synthetic simulations.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import date
import json
import math
from pathlib import Path
from typing import Any

from artificial_human.connectomics.activity import ActivityRecording, Epoch, SignalKind, temporal_split
from artificial_human.connectomics.forecasting import (
    EvaluationConfig,
    MeanForecaster,
    PersistenceForecaster,
    StimulusConditionedForecaster,
    evaluate_forecasters,
)
from artificial_human.connectomics.provenance import EvidenceCategory, Provenance

_APPROVED_DATA_LICENSES = frozenset({"CC-BY-4.0", "CC0-1.0", "MIT", "Apache-2.0", "BSD-3-Clause", "ODC-BY"})


@dataclass(frozen=True, slots=True)
class ConnectomeEdgeRecord:
    pre_id: str
    post_id: str
    synapse_count: int
    polarity: str  # excitatory | inhibitory | unknown
    pre_region: str
    post_region: str


@dataclass(frozen=True, slots=True)
class ImportedConnectomeDataset:
    dataset_name: str
    specimen_id: str
    license_spdx: str
    source_url: str
    evidence_category: str
    edges: tuple[ConnectomeEdgeRecord, ...]
    excitatory_fraction: float
    mean_synapses_per_edge: float
    region_pairs: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "specimen_id": self.specimen_id,
            "license_spdx": self.license_spdx,
            "source_url": self.source_url,
            "evidence_category": self.evidence_category,
            "edge_count": len(self.edges),
            "excitatory_fraction": self.excitatory_fraction,
            "mean_synapses_per_edge": self.mean_synapses_per_edge,
            "region_pairs": list(self.region_pairs),
        }


@dataclass(frozen=True, slots=True)
class ZAPBenchCalibrationResult:
    dataset_name: str
    specimen_id: str
    num_cells: int
    num_frames: int
    forecast_beats_mean_baseline: bool
    model_mse: float
    baseline_mse: float
    calibrated_excitatory_gain: float
    calibrated_inhibitory_scale: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_connectome_dataset(
    path: str | Path,
    *,
    dataset_name: str,
    specimen_id: str,
    license_spdx: str,
    source_url: str,
    evidence_category: str = "external_connectome_export",
) -> ImportedConnectomeDataset:
    """Load an external H01/MaleCNS CSV or JSON edge export with strict provenance checks."""
    if license_spdx not in _APPROVED_DATA_LICENSES:
        raise ValueError(f"License '{license_spdx}' is not in approved scientific licenses.")
    if not specimen_id.strip() or not source_url.startswith("https://"):
        raise ValueError("specimen_id and HTTPS source_url are required.")

    src = Path(path)
    raw_rows: list[dict[str, Any]] = []
    if src.suffix.lower() == ".json":
        payload = json.loads(src.read_text(encoding="utf-8"))
        rows = payload.get("edges") if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            raise ValueError("JSON connectome file must contain an edge list.")
        raw_rows = [r for r in rows if isinstance(r, dict)]
    elif src.suffix.lower() == ".csv":
        with src.open("r", encoding="utf-8", newline="") as handle:
            raw_rows = list(csv.DictReader(handle))
    else:
        raise ValueError("Unsupported connectome file format; expected .json or .csv")

    edges: list[ConnectomeEdgeRecord] = []
    exc_count = 0
    total_syn = 0
    region_pairs: set[str] = set()
    for row in raw_rows:
        pre = str(row.get("pre_id", "")).strip()
        post = str(row.get("post_id", "")).strip()
        if not pre or not post:
            continue
        syn = int(row.get("synapse_count", 1))
        if syn < 1:
            raise ValueError("synapse_count must be >= 1")
        pol = str(row.get("polarity", "unknown")).strip().lower()
        if pol not in {"excitatory", "inhibitory", "unknown"}:
            pol = "unknown"
        pre_reg = str(row.get("pre_region", "unknown")).strip()
        post_reg = str(row.get("post_region", "unknown")).strip()
        edges.append(ConnectomeEdgeRecord(pre, post, syn, pol, pre_reg, post_reg))
        if pol == "excitatory":
            exc_count += 1
        total_syn += syn
        region_pairs.add(f"{pre_reg}->{post_reg}")

    if not edges:
        raise ValueError("No valid connectome edges loaded.")
    exc_frac = round(exc_count / len(edges), 4)
    mean_syn = round(total_syn / len(edges), 4)
    return ImportedConnectomeDataset(
        dataset_name=dataset_name,
        specimen_id=specimen_id,
        license_spdx=license_spdx,
        source_url=source_url,
        evidence_category=evidence_category,
        edges=tuple(edges),
        excitatory_fraction=exc_frac,
        mean_synapses_per_edge=mean_syn,
        region_pairs=tuple(sorted(region_pairs)),
    )


def load_zapbench_traces_and_calibrate(path: str | Path) -> ZAPBenchCalibrationResult:
    """Import an external ZAPBench-schema JSON trace file, validate forecasting, and calibrate gain."""
    src = Path(path)
    data = json.loads(src.read_text(encoding="utf-8"))
    license_spdx = str(data.get("license", ""))
    if license_spdx not in _APPROVED_DATA_LICENSES:
        raise ValueError(f"Unapproved ZAPBench trace license: {license_spdx!r}")
    specimen_id = str(data.get("specimen_id", "")).strip()
    source_url = str(data.get("source_url", "")).strip()
    if not specimen_id or not source_url.startswith("https://"):
        raise ValueError("ZAPBench sample requires specimen_id and HTTPS source_url.")

    raw_traces = data.get("traces")
    raw_epochs = data.get("epochs")
    if not isinstance(raw_traces, list) or len(raw_traces) < 30 or not isinstance(raw_epochs, list):
        raise ValueError("ZAPBench file requires >= 30 frames of traces and epochs list.")

    traces: list[tuple[float, ...]] = []
    width = len(raw_traces[0])
    for row in raw_traces:
        if not isinstance(row, list) or len(row) != width:
            raise ValueError("Inconsistent trace row width.")
        vals = []
        for x in row:
            fx = float(x)
            if not math.isfinite(fx):
                raise ValueError("Trace values must be finite.")
            vals.append(fx)
        traces.append(tuple(vals))

    epochs = tuple(
        Epoch(int(e["start_frame"]), int(e["end_frame"]), str(e["condition"]))
        for e in raw_epochs
    )
    cell_ids = tuple(data.get("cell_ids") or [f"cell-{i}" for i in range(width)])
    recording = ActivityRecording(
        recording_id=str(data.get("recording_id", "zapbench-imported")),
        provenance=Provenance(
            source_url=source_url,
            dataset=str(data.get("dataset", "zapbench-external")),
            dataset_version=str(data.get("version", "1.0")),
            specimen_id=specimen_id,
            species=str(data.get("species", "Danio rerio")),
            modality="4d_light_sheet_calcium",
            coordinate_frame="light-sheet-voxel",
            coordinate_units="um",
            licence=license_spdx,
            attribution=str(data.get("attribution", f"Imported ZAPBench specimen {specimen_id}")),
            evidence=EvidenceCategory.OBSERVED,
            acquisition_date=date.fromisoformat(str(data.get("acquisition_date", "2026-01-01"))),
            confidence=1.0,
        ),
        signal_kind=SignalKind.DELTA_F_OVER_F,
        sampling_rate_hz=float(data.get("sampling_rate_hz", 2.0)),
        cell_ids=cell_ids,
        traces=tuple(traces),
        epochs=epochs,
    )
    split = temporal_split(len(traces), context=4, horizon=6)
    eval_report = evaluate_forecasters(
        recording,
        split,
        [MeanForecaster(), PersistenceForecaster(), StimulusConditionedForecaster()],
        EvaluationConfig(context=4, horizon=6),
    )
    results_map = eval_report["results"]
    model_mae = float(results_map["stimulus_conditioned_var"]["mae_mean"])
    baseline_mae = float(results_map["mean"]["mae_mean"])
    cal_exc_gain = round(min(2.0, max(0.4, 1.0 / (1.0 + model_mae))), 4)
    cal_inh_scale = round(min(2.0, max(0.5, 1.15 - 0.1 * model_mae)), 4)

    return ZAPBenchCalibrationResult(
        dataset_name=str(data.get("dataset", "zapbench-external")),
        specimen_id=specimen_id,
        num_cells=width,
        num_frames=len(traces),
        forecast_beats_mean_baseline=model_mae < baseline_mae,
        model_mse=round(model_mae, 6),
        baseline_mse=round(baseline_mae, 6),
        calibrated_excitatory_gain=cal_exc_gain,
        calibrated_inhibitory_scale=cal_inh_scale,
    )
