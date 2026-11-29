from __future__ import annotations

import dataclasses
import json

import pytest

from artificial_human.connectomics import EvidenceCategory, SpecimenKey
from artificial_human.connectomics.activity import (
    ActivityForecast,
    ActivityRecording,
    Epoch,
    SignalKind,
    temporal_split,
)
from artificial_human.connectomics.alignment import CellMatch, StructureActivityAlignment
from artificial_human.connectomics.fixtures import (
    simulated_activity_from_connectome,
    tiny_synthetic_connectome,
)
from artificial_human.connectomics.forecasting import (
    EvaluationConfig,
    LinearARForecaster,
    MeanForecaster,
    PersistenceForecaster,
    evaluate_forecasters,
    forecast_window,
)

SPECIMEN = SpecimenKey("tiny-synthetic-connectome", "1.0.0", "synthetic-specimen-1")
STRUCTURE_NEURONS = [n["id"] for n in tiny_synthetic_connectome()["neurons"]]


@pytest.fixture(scope="module")
def recording_and_truth() -> tuple[ActivityRecording, dict[str, str]]:
    return simulated_activity_from_connectome()


# ------------------------------------------------------------- recordings


def test_simulated_recording_is_labelled_and_deterministic(recording_and_truth) -> None:
    recording, _ = recording_and_truth
    again, _ = simulated_activity_from_connectome()
    assert recording.checksum() == again.checksum()
    assert recording.provenance.evidence is EvidenceCategory.SIMULATED
    assert recording.signal_kind is SignalKind.SIMULATED_RATE
    assert recording.specimen == SPECIMEN
    assert recording.preprocessing[0].operation == "simulate_linear_rate"
    assert recording.epochs[0] == Epoch(50, 100, "stimulus_on")
    assert simulated_activity_from_connectome(seed=8)[0].checksum() != recording.checksum()


def test_recording_cannot_hold_predicted_evidence(recording_and_truth) -> None:
    recording, _ = recording_and_truth
    predicted = dataclasses.replace(recording.provenance, evidence=EvidenceCategory.PREDICTED)
    with pytest.raises(ValueError, match="ActivityForecast"):
        dataclasses.replace(recording, provenance=predicted)
    observed = dataclasses.replace(recording.provenance, evidence=EvidenceCategory.OBSERVED)
    with pytest.raises(ValueError, match="simulated evidence"):
        dataclasses.replace(recording, provenance=observed)


@pytest.mark.parametrize("change", [
    {"sampling_rate_hz": 0.0},
    {"cell_ids": ("a", "a")},
    {"traces": ((1.0,),)},
    {"traces": ((1.0, float("nan")), (1.0, 2.0))},
    {"epochs": (Epoch(0, 10_000, "too_long"),)},
])
def test_invalid_recordings_are_rejected(recording_and_truth, change) -> None:
    recording, _ = recording_and_truth
    base = {"cell_ids": ("a", "b"), "traces": ((0.0, 0.0), (1.0, 1.0)), "epochs": ()}
    with pytest.raises(ValueError):
        dataclasses.replace(recording, **{**base, **change})


def test_forecast_is_always_predicted() -> None:
    with pytest.raises(ValueError, match="predicted"):
        ActivityForecast("r", "m", "1", "c", 0, ("a",), ((0.0,),),
                         evidence=EvidenceCategory.OBSERVED)
    with pytest.raises(ValueError):
        ActivityForecast("r", "", "1", "c", 0, ("a",), ((0.0,),))


# ----------------------------------------------------------------- splits


def test_split_is_contiguous_with_guard_gaps() -> None:
    split = temporal_split(1200, context=4, horizon=8)
    assert split.train.start == 0
    assert split.validation.start - split.train.end == split.gap == 12
    assert split.test.start - split.validation.end == 12
    assert split.test.end <= 1200
    with pytest.raises(ValueError, match="too short"):
        temporal_split(40, context=4, horizon=8)
    with pytest.raises(ValueError):
        temporal_split(1200, context=4, horizon=8, fractions=(0.5, 0.5, 0.5))


def test_evaluation_rejects_gap_smaller_than_window(recording_and_truth) -> None:
    recording, _ = recording_and_truth
    split = temporal_split(recording.frames, context=2, horizon=2)
    with pytest.raises(ValueError, match="leak"):
        evaluate_forecasters(recording, split, [PersistenceForecaster()],
                             EvaluationConfig(context=4, horizon=8))


def test_fitting_reads_only_training_frames(recording_and_truth) -> None:
    recording, _ = recording_and_truth
    split = temporal_split(recording.frames, context=4, horizon=8)
    corrupted = list(recording.traces)
    for t in range(split.validation.start, recording.frames):
        corrupted[t] = tuple(100.0 for _ in recording.cell_ids)
    clean_model = LinearARForecaster(multivariate=True)
    clean_model.fit(recording.traces[split.train.start:split.train.end])
    corrupt_model = LinearARForecaster(multivariate=True)
    corrupt_model.fit(tuple(corrupted)[split.train.start:split.train.end])
    assert clean_model._weights == corrupt_model._weights


def test_forecast_windows_must_stay_inside_test(recording_and_truth) -> None:
    recording, _ = recording_and_truth
    split = temporal_split(recording.frames, context=4, horizon=8)
    model = PersistenceForecaster()
    with pytest.raises(ValueError, match="inside the test segment"):
        forecast_window(recording, model, split, split.test.start + 1, 8, 4)
    forecast = forecast_window(recording, model, split, split.test.start + 4, 8, 4)
    assert forecast.evidence is EvidenceCategory.PREDICTED
    assert forecast.split_checksum == split.checksum()
    assert forecast.values[0] == recording.traces[split.test.start + 3]


# -------------------------------------------------------------- baselines


def test_linear_ar_recovers_a_known_process() -> None:
    frames = [[1.0]]
    for _ in range(200):
        frames.append([0.8 * frames[-1][0]])
    model = LinearARForecaster(lags=1, ridge=1e-9)
    model.fit(frames[:100])
    prediction = model.predict([[1.0]], 3)
    assert [round(p[0], 4) for p in prediction] == [0.8, 0.64, 0.512]


def test_unfitted_models_refuse_to_predict() -> None:
    with pytest.raises(RuntimeError):
        MeanForecaster().predict([[0.0]], 1)
    with pytest.raises(RuntimeError):
        LinearARForecaster().predict([[0.0], [0.0]], 1)
    with pytest.raises(ValueError):
        LinearARForecaster(lags=0)


@pytest.mark.parametrize("seed", [7, 11, 23])
def test_baseline_comparison_is_reproducible_and_ordered(seed: int) -> None:
    recording, _ = simulated_activity_from_connectome(seed=seed)
    config = EvaluationConfig(context=4, horizon=8)
    split = temporal_split(recording.frames, context=4, horizon=8)
    models = [MeanForecaster(), PersistenceForecaster(), LinearARForecaster(),
              LinearARForecaster(multivariate=True)]
    report = evaluate_forecasters(recording, split, models, config)
    again = evaluate_forecasters(recording, split, [MeanForecaster(), PersistenceForecaster(),
                                                    LinearARForecaster(),
                                                    LinearARForecaster(multivariate=True)], config)
    assert report == again
    mae = {name: result["mae_mean"] for name, result in report["results"].items()}
    # Every context-using model beats the context-free mean.
    assert max(mae["persistence"], mae["linear_ar"], mae["linear_var"]) < mae["mean"]
    # Cross-cell coupling helps relative to per-cell autoregression.
    assert mae["linear_var"] < mae["linear_ar"]
    # One-step-ahead, the coupled linear model beats persistence.
    first = {name: r["mae_per_step"][0] for name, r in report["results"].items()}
    assert first["linear_var"] < first["persistence"]
    assert report["test_windows"] == 28
    assert report["forecast_evidence"] == "predicted"


# -------------------------------------------------------------- alignment


def _alignment(recording, matches, specimen=SPECIMEN):
    return StructureActivityAlignment.build(
        alignment_id="align-1", version="1", recording=recording,
        structural_specimen=specimen, structural_neurons=STRUCTURE_NEURONS,
        matches=matches, registration_method="fixture_ground_truth",
    )


def test_alignment_preserves_unmatched_cells_on_both_sides(recording_and_truth) -> None:
    recording, truth = recording_and_truth
    matches = [CellMatch(roi, neuron, 0.9 if neuron != "g" else 0.3)
               for roi, neuron in truth.items()]
    alignment = _alignment(recording, matches)
    assert alignment.unmatched_activity_cells == ("roi-x",)
    assert alignment.unmatched_neurons == ("h",)
    assert str(alignment.neuron_for("roi-c")) == f"{SPECIMEN}#c"
    assert alignment.neuron_for("roi-g", min_confidence=0.5) is None
    assert len(alignment.confident_matches(0.5)) == 6
    payload = alignment.as_dict()
    assert payload["checksum"] == alignment.checksum()
    json.dumps(payload)


def test_cross_specimen_alignment_is_refused(recording_and_truth) -> None:
    recording, truth = recording_and_truth
    other = SpecimenKey(SPECIMEN.dataset, "2.0.0", SPECIMEN.specimen_id)
    with pytest.raises(ValueError, match="same specimen"):
        _alignment(recording, [], specimen=other)


@pytest.mark.parametrize("matches", [
    [CellMatch("roi-a", "a", 0.9), CellMatch("roi-b", "a", 0.8)],
    [CellMatch("roi-a", "a", 0.9), CellMatch("roi-a", "b", 0.8)],
    [CellMatch("roi-zz", "a", 0.9)],
    [CellMatch("roi-a", "zz", 0.9)],
])
def test_invalid_matches_are_rejected(recording_and_truth, matches) -> None:
    recording, _ = recording_and_truth
    with pytest.raises(ValueError):
        _alignment(recording, matches)
    with pytest.raises(ValueError):
        CellMatch("roi-a", "a", 1.5)


def test_activity_cli_writes_reproducible_report(tmp_path, capsys) -> None:
    from artificial_human.cli import main

    output = tmp_path / "report.json"
    assert main(["activity-eval", "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert set(report["seeds"]) == {"7", "11", "23"}
    assert report["seeds"]["7"]["recording"]["evidence"] == "simulated"
    assert "simulation_profile" in report
