from __future__ import annotations

import pytest

from artificial_human.neural.distributed_brain import (
    BasalGangliaLoop,
    CerebellarLearningLoop,
    ConnectomeEdge,
    DatasetManifest,
    DistributedBrain,
    HippocampalMemory,
    NeuralActivityRecord,
    NeuralDatasetValidator,
    RecurrentCortex,
    SleepConsolidator,
    SleepStage,
    ThalamicRelayNetwork,
)


def _manifest() -> DatasetManifest:
    return DatasetManifest(
        dataset_id="fixture-activity-001",
        species="Mus musculus",
        source_url="https://example.org/dataset",
        license="CC-BY-4.0",
        modality="electrophysiology",
        citation="Example et al. (2024), DOI:10.0000/example",
    )


def test_recurrent_cortex_has_coupled_areas_and_bounded_delays() -> None:
    cortex = RecurrentCortex(units_per_area=8, history=3)
    first = cortex.step({"visual": (1.0, 0.2)})
    assert set(first) == set(cortex.AREAS)
    assert any(first["visual"])
    assert cortex.snapshot()["pending_projections"] > 0
    cortex.step({"auditory": (0.4,)})
    assert cortex.snapshot()["steps"] == 2
    for _ in range(5):
        cortex.step({"prefrontal": (0.1,)})
    assert cortex.snapshot()["history"] == 3


def test_thalamic_nuclei_compete_and_route_by_modality() -> None:
    thalamus = ThalamicRelayNetwork()
    vision = thalamus.route("vision", 0.9, 0.8)
    audition = thalamus.route("audition", 0.9, 0.8)
    assert set(vision) == set(thalamus.NUCLEI)
    assert vision["LGN"] > 0
    assert audition["MGN"] > 0
    assert thalamus.snapshot()["cycles"] == 2


def test_hippocampus_separates_and_completes_patterns() -> None:
    memory = HippocampalMemory(capacity=4, sparsity=3)
    a = memory.encode((1.0, 0.0, 0.2), "A")
    b = memory.encode((0.0, 1.0, 0.2), "B")
    assert len(a) == len(set(a)) == 3
    assert a != b
    recalled = memory.complete((1.0, 0.0, 0.2))
    assert recalled["label"] == "A"
    assert recalled["similarity"] == pytest.approx(1.0)


def test_basal_ganglia_direct_indirect_and_prediction_error_learning() -> None:
    circuit = BasalGangliaLoop(("left", "right"))
    circuit.learn("right", 1.0)
    decision = circuit.select()
    assert decision["action"] == "right"
    assert circuit.snapshot()["prediction_error"] == 1.0


def test_cerebellar_feedback_reduces_prediction_error() -> None:
    circuit = CerebellarLearningLoop(features=4, actions=2)
    first = circuit.observe(0, (1.0, 0.5), 0.8)
    second = circuit.observe(0, (1.0, 0.5), 0.8)
    assert abs(second["error"]) < abs(first["error"])
    assert circuit.snapshot()["observations"] == 2


def test_sleep_stage_gates_replay_and_requires_explicit_consent() -> None:
    denied = SleepConsolidator(consent=False)
    denied.record((0.1, 0.2))
    assert denied.cycle(SleepStage.NREM3)["replayed"] == 0
    allowed = SleepConsolidator(consent=True)
    allowed.record((0.1, 0.2))
    allowed.cycle(SleepStage.NREM3)
    assert allowed.snapshot()["consolidated"] == 1
    assert allowed.snapshot()["cortical_strength"] > 0


def test_dataset_validation_requires_provenance_and_reports_species() -> None:
    manifest = _manifest()
    activity = NeuralDatasetValidator.validate_activity(
        manifest,
        (NeuralActivityRecord(0.0, "unit-1", 0.2), NeuralActivityRecord(1.0, "unit-1", 0.4)),
    )
    assert activity["species"] == "Mus musculus"
    assert activity["records"] == 2
    connectome = NeuralDatasetValidator.validate_connectome(
        manifest, (ConnectomeEdge("a", "b"), ConnectomeEdge("b", "c"))
    )
    assert connectome["nodes"] == 3
    metrics = NeuralDatasetValidator.compare_activity((0.0, 1.0), (0.0, 1.0))
    assert metrics["pearson_correlation"] == pytest.approx(1.0)
    long_metrics = NeuralDatasetValidator.compare_activity(tuple(range(100)), tuple(range(100)))
    assert long_metrics["mean_absolute_error"] == 0.0
    topology = NeuralDatasetValidator.compare_connectomes(
        (ConnectomeEdge("a", "b"), ConnectomeEdge("b", "c")),
        (ConnectomeEdge("a", "b"),),
    )
    assert topology["edge_precision"] == 1.0
    assert topology["edge_recall"] == 0.5


def test_distributed_brain_integrates_seven_systems_and_resets() -> None:
    brain = DistributedBrain(sleep_replay_consent=True)
    cycle = brain.process("vision", (0.4, 0.2, 0.1), salience=0.8)
    assert cycle.sequence == 1
    assert len(cycle.cortical_activity) == 5
    assert "LGN" in cycle.thalamic_gates
    assert cycle.hippocampal["label"] == "event-0"
    brain.sleep_cycle(SleepStage.NREM3)
    snapshot = brain.snapshot()
    assert snapshot["sleep"]["consolidated"] > 0
    assert snapshot["biological_equivalence"] is False
    brain.reset()
    assert brain.snapshot()["sequence"] == 0
