from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from artificial_human.api import create_app
from artificial_human.brain.providers.base import Generation
from artificial_human.connectomics import ConnectomeGraph, InMemoryConnectomeStore
from artificial_human.connectomics.circuit import (
    TransferTask,
    fit_cell_type_parameters,
    sign_from_annotations,
)
from artificial_human.connectomics.fixtures import (
    FIXTURE_SIGN_MAP_NAME,
    fixture_annotations,
    tiny_synthetic_connectome,
)
from artificial_human.connectomics.forecasting import (
    EvaluationConfig,
    MeanForecaster,
    StimulusConditionedForecaster,
    evaluate_forecasters,
)
from artificial_human.connectomics.identity import SignMap
from artificial_human.connectomics.zapbench_sample import (
    H01_FRAGMENT_SUMMARY,
    build_zapbench_style_recording,
)
from artificial_human.knowledge.research_ingestion import assimilate_research
from artificial_human.neural.closed_loop_contract import (
    ClosedLoopContractEngine,
    StimulationCommand,
)
from artificial_human.neural.simulation import LIFNeuron, NeuralSimulation
from artificial_human.organism import ArtificialOrganism


def test_zapbench_style_recording_and_stimulus_conditioned_forecaster() -> None:
    recording, split = build_zapbench_style_recording(num_cells=8, num_frames=100, seed=5)
    assert recording.provenance.evidence.value == "synthetic"
    assert len(recording.epochs) == 3
    assert H01_FRAGMENT_SUMMARY["is_whole_human_brain"] is False

    forecaster = StimulusConditionedForecaster(lags=2)
    report = evaluate_forecasters(
        recording,
        split,
        [MeanForecaster(), forecaster],
        EvaluationConfig(context=4, horizon=6),
    )
    assert forecaster.selected_ridge in forecaster.ridge_candidates
    assert report["results"]["stimulus_conditioned_var"]["mae_mean"] < report["results"]["mean"]["mae_mean"]


def test_multi_contact_histogram_and_m5_cell_type_parameter_fitting() -> None:
    store = InMemoryConnectomeStore()
    store.import_manifest(tiny_synthetic_connectome(), actor="test")
    specimen = store.specimens()[0]
    graph = ConnectomeGraph.from_store(store, specimen)
    hist = graph.multi_contact_distribution()
    assert hist["max_contacts"] >= 1
    assert hist["single_contact"] + hist["two_to_three_contacts"] + hist["four_or_more_contacts"] == len(graph.edges)

    sign_map = SignMap(FIXTURE_SIGN_MAP_NAME, {"acetylcholine": "excitatory", "gaba": "inhibitory"})
    signs = sign_from_annotations(fixture_annotations(specimen), sign_map)
    train_task = TransferTask(drive_levels=(0.0, 1.5, 2.5))
    heldout_task = TransferTask(drive_levels=(0.0, 2.0, 3.0))
    fit_report = fit_cell_type_parameters(
        graph,
        sign_source=signs,
        source_version="fixture-v1",
        train_task=train_task,
        heldout_task=heldout_task,
    )
    assert fit_report["fitted_weight_per_contact"] in (24.0, 36.0, 48.0, 60.0)
    assert fit_report["heldout_evaluation"]["evidence"] == "simulated"
    assert fit_report["heldout_evaluation"]["connectome"]["bounded"] is True


def test_closed_loop_contract_transactional_admission_and_latency() -> None:
    sim = NeuralSimulation()
    sim.add_neuron(LIFNeuron("ch0"))
    sim.add_neuron(LIFNeuron("ch1"))
    engine = ClosedLoopContractEngine(sim, tick_us=1_000, max_amplitude=100.0)

    # Transactional rejection: invalid neuron inside batch leaves simulation untouched.
    with pytest.raises(ValueError, match="Unknown channel"):
        engine.admit_and_run(
            [
                StimulationCommand("ch0", amplitude=30.0, start_step=0, duration_steps=2),
                StimulationCommand("missing", amplitude=20.0, start_step=0, duration_steps=1),
            ],
            total_steps=5,
        )
    assert sim.step_index == 0
    assert engine.snapshot()["committed_batches"] == 0

    readout = engine.admit_and_run(
        [StimulationCommand("ch0", amplitude=80.0, start_step=1, duration_steps=8)],
        total_steps=12,
    )
    assert readout.ticks_executed == 12
    assert readout.admitted_commands == 1
    assert len(readout.spikes_by_channel["ch0"]) >= 1
    assert readout.first_spike_latency_us["ch0"] is not None
    assert readout.first_spike_latency_us["ch1"] is None


def test_curated_curriculum_and_research_citations_flow_into_brain_response() -> None:
    class _SpyProvider:
        def __init__(self) -> None:
            self.last_messages = []

        def generate(self, messages, **kwargs) -> Generation:
            self.last_messages = messages
            return Generation(content="Cited education answer.", model="spy", prompt_tokens=10, completion_tokens=5)

    spy = _SpyProvider()
    organism = ArtificialOrganism(owner_id="curated-owner", brain_provider=spy)
    response = organism.cognitive_brain.respond(
        owner_id="curated-owner",
        query="Explain Computer Applications CBSE syllabus and MoGen synthetic neurons",
        profile=organism.identity,
    )
    assert response.cognitive_trace["knowledge"]["read_only"] is True
    assert response.cognitive_trace["knowledge"]["curated_citations"] >= 1
    user_prompt = spy.last_messages[-1].content
    assert "CURATED REFERENCE CITATIONS" in user_prompt

    # Also verify expanded brain_research.json assimilates cleanly with consent.
    consent = organism.memory.grant_consent("curated-owner", purpose="personal_memory")
    report = assimilate_research(
        organism,
        "knowledge/research/brain_research.json",
        consent_id=consent.id,
    )
    assert report.assimilated >= 15


def test_numeric_perception_api_rejects_raw_media_and_enforces_consent() -> None:
    organism = ArtificialOrganism(owner_id="perc-owner")
    client = TestClient(create_app(organism))

    status = client.get("/perception/status")
    assert status.status_code == 200
    assert status.json()["raw_media_upload_blocked"] is True

    # Rejects raw media fields (extra="forbid") with 422.
    bad_payload = client.post(
        "/perception/features",
        json={
            "modality": "vision",
            "features": [0.2, 0.5, 0.8],
            "timestamp_ms": 100,
            "consent_id": "none",
            "image": "data:image/png;base64,AAAA",
        },
    )
    assert bad_payload.status_code == 422

    # Requires sensory_perception consent (wrong consent or missing returns 403).
    denied = client.post(
        "/perception/features",
        json={
            "modality": "vision",
            "features": [0.2, 0.5, 0.8],
            "timestamp_ms": 100,
            "consent_id": "invalid-consent",
        },
    )
    assert denied.status_code == 403

    consent = client.post("/consents", json={"purpose": "sensory_perception"}).json()
    accepted = client.post(
        "/perception/features",
        json={
            "modality": "vision",
            "features": [0.25, 0.5, 0.75],
            "timestamp_ms": 200,
            "confidence": 0.9,
            "consent_id": consent["id"],
        },
    )
    assert accepted.status_code == 201
    body = accepted.json()
    assert body["raw_media_accepted"] is False
    assert body["accepted"] is True
    assert body["feature_count"] == 3
