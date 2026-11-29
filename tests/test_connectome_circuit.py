from __future__ import annotations

import json
from collections import Counter

import pytest

from artificial_human.connectomics import ConnectomeGraph, InMemoryConnectomeStore
from artificial_human.connectomics.circuit import (
    CONTROL_VARIANTS,
    ParameterisationProfile,
    TransferTask,
    build_circuit,
    control_graph,
    evaluate_circuit_controls,
    run_transfer_experiment,
    sign_from_annotations,
    sign_from_mapping,
)
from artificial_human.connectomics.fixtures import (
    FIXTURE_SIGN_MAP_NAME,
    fixture_annotations,
    tiny_synthetic_connectome,
)
from artificial_human.connectomics.identity import SignMap
from artificial_human.connectomics.proofreading import ProofreadingLedger

SIGN_MAP = SignMap(FIXTURE_SIGN_MAP_NAME, {"acetylcholine": "excitatory", "gaba": "inhibitory"})


@pytest.fixture(scope="module")
def setup():
    store = InMemoryConnectomeStore()
    store.import_manifest(tiny_synthetic_connectome(), actor="test")
    specimen = store.specimens()[0]
    graph = ConnectomeGraph.from_store(store, specimen)
    signs = sign_from_annotations(fixture_annotations(specimen), SIGN_MAP)
    return store, specimen, graph, signs


def _circuit(setup, **kwargs):
    _, _, graph, signs = setup
    return build_circuit(graph, ParameterisationProfile(), sign_source=signs,
                         source_version="fixture-v1", **kwargs)


# ------------------------------------------------------------- profile


@pytest.mark.parametrize("change", [
    {"weight_per_contact": 0.0},
    {"max_weight": 1.0},
    {"unknown_sign": "positive"},
    {"min_confidence": 2.0},
    {"base_delay_steps": 0},
    {"conduction_um_per_step": -1.0},
])
def test_invalid_profiles_are_rejected(change) -> None:
    with pytest.raises(ValueError):
        ParameterisationProfile(**change)


def test_profile_states_every_assumption() -> None:
    assumptions = " ".join(ParameterisationProfile().assumptions())
    for phrase in ("contact_count", "assumption", "estimated", "LIF", "confidence", "unknown"):
        assert phrase in assumptions


# ------------------------------------------------------- graph -> circuit


def test_circuit_maps_contacts_to_weights_and_is_traceable(setup) -> None:
    circuit = _circuit(setup)
    edges = {(e.pre, e.post): e for e in circuit.edges}
    assert edges[("a", "c")].contact_count == 3 and edges[("a", "c")].weight == 108.0
    assert edges[("e", "c")].polarity == "inhibitory"
    assert edges[("a", "b")].polarity == "excitatory"
    assert edges[("a", "c")].delay_steps == 3  # 20 um / 10 um per step + 1
    assert ("f", "g") not in edges and circuit.excluded["low_confidence"] == 1
    manifest = circuit.manifest()
    assert manifest["source_version"] == "fixture-v1"
    assert manifest["evidence"] == "simulated"
    assert manifest["profile"]["assumptions"]
    assert manifest["checksum"] == _circuit(setup).manifest()["checksum"]
    json.dumps(manifest)
    sim_weights = {s.identifier: s.weight for s in circuit.simulation.synapses.values()}
    assert sim_weights["a->c"] == 108.0


def test_unknown_sign_policy_is_explicit(setup) -> None:
    _, _, graph, _ = setup
    unknown_everywhere = sign_from_mapping({})
    excluded = build_circuit(graph, ParameterisationProfile(unknown_sign="exclude"),
                             sign_source=unknown_everywhere, source_version="v")
    assert excluded.edges == () and excluded.excluded["unknown_sign"] == 8
    assumed = build_circuit(graph, ParameterisationProfile(), sign_source=unknown_everywhere,
                            source_version="v")
    assert {e.sign_source for e in assumed.edges} == {"policy:excitatory"}


def test_modulatory_cells_are_excluded_by_default(setup) -> None:
    _, _, graph, _ = setup
    signs = sign_from_mapping({n: "modulatory" for n in graph.nodes})
    circuit = build_circuit(graph, ParameterisationProfile(), sign_source=signs,
                            source_version="v")
    assert circuit.edges == () and circuit.excluded["modulatory"] == 8


def test_circuit_requires_version_and_respects_budget(setup) -> None:
    _, _, graph, signs = setup
    with pytest.raises(ValueError, match="source_version"):
        build_circuit(graph, ParameterisationProfile(), sign_source=signs, source_version=" ")
    with pytest.raises(ValueError, match="budget"):
        build_circuit(graph, ParameterisationProfile(), sign_source=signs, source_version="v",
                      max_neurons=4)


# ----------------------------------------------------------------- controls


def test_shuffle_preserves_out_degree_and_counts(setup) -> None:
    _, _, graph, signs = setup
    original = control_graph(graph, "connectome", sign_source=signs)
    for seed in range(5):
        shuffled = control_graph(graph, "shuffled", sign_source=signs, seed=seed)
        assert Counter(e.pre for e in shuffled) == Counter(e.pre for e in original)
        assert sorted(e.contact_count for e in shuffled) == sorted(
            e.contact_count for e in original)
        assert all(e.pre != e.post for e in shuffled)
        assert len({(e.pre, e.post) for e in shuffled}) == len(shuffled)
    assert control_graph(graph, "shuffled", sign_source=signs, seed=3) == control_graph(
        graph, "shuffled", sign_source=signs, seed=3)


def test_random_fixed_weight_and_ablation_controls(setup) -> None:
    _, _, graph, signs = setup
    original = control_graph(graph, "connectome", sign_source=signs)
    random_edges = control_graph(graph, "random", sign_source=signs, seed=1)
    assert len(random_edges) == len(original)
    assert sorted(e.contact_count for e in random_edges) == sorted(
        e.contact_count for e in original)
    fixed = control_graph(graph, "fixed_weight", sign_source=signs)
    assert {(e.pre, e.post) for e in fixed} == {(e.pre, e.post) for e in original}
    assert len({e.contact_count for e in fixed}) == 1
    assert fixed[0].contact_count == pytest.approx(13 / 9)
    no_inhibition = control_graph(graph, "no_inhibition", sign_source=signs)
    assert all(e.pre != "e" for e in no_inhibition)
    flipped = {(e.pre, e.post): e.sign_override
               for e in control_graph(graph, "sign_flipped", sign_source=signs)}
    assert flipped[("e", "c")] == "excitatory" and flipped[("a", "c")] == "inhibitory"
    lesioned = control_graph(graph, "connectome", sign_source=signs, lesion="c")
    assert all("c" not in (e.pre, e.post) for e in lesioned)
    assert control_graph(graph, "disconnected", sign_source=signs) == []
    with pytest.raises(ValueError):
        control_graph(graph, "made-up", sign_source=signs)
    with pytest.raises(KeyError):
        control_graph(graph, "connectome", sign_source=signs, lesion="zz")


# --------------------------------------------------------------- experiment


def test_connectome_circuit_transfers_input_to_hub(setup) -> None:
    result = run_transfer_experiment(_circuit(setup), TransferTask())
    readout = [level["readout_spikes"] for level in result["levels"]]
    assert readout == sorted(readout) and readout[0] == 0 and readout[-1] > 0
    assert result["transfer_spearman"] == 1.0
    assert result["spontaneous_spikes"] == 0
    assert result["bounded"] is True
    assert result["latency_at_max_drive"] is not None
    again = run_transfer_experiment(_circuit(setup), TransferTask())
    assert again == result  # deterministic, including after simulation reset


def test_disconnection_and_hub_lesion_abolish_transfer(setup) -> None:
    disconnected = run_transfer_experiment(_circuit(setup, variant="disconnected"),
                                           TransferTask())
    assert all(level["readout_spikes"] == 0 for level in disconnected["levels"])
    lesioned = run_transfer_experiment(_circuit(setup, lesion="c"), TransferTask())
    assert lesioned["gain_at_max_drive"] == 0.0
    assert _circuit(setup, lesion="c").variant == "connectome+lesion:c"


def test_task_validation(setup) -> None:
    with pytest.raises(ValueError):
        TransferTask(drive_levels=(1.0,))
    with pytest.raises(ValueError, match="regions"):
        run_transfer_experiment(_circuit(setup), TransferTask(readout_region="cortex"))


def test_control_report_is_reproducible_and_honest(setup) -> None:
    _, _, graph, signs = setup
    report = evaluate_circuit_controls(graph, sign_source=signs, source_version="v",
                                       seeds=range(10), lesions=("c", "d", "e"))
    again = evaluate_circuit_controls(graph, sign_source=signs, source_version="v",
                                      seeds=range(10), lesions=("c", "d", "e"))
    assert report == again
    assert set(report["controls"]) == set(CONTROL_VARIANTS[1:])
    connectome_gain = report["connectome"]["gain_at_max_drive"]
    assert report["controls"]["disconnected"]["gain_at_max_drive"] == 0.0
    # Topology matters here: most degree-preserving rewirings transfer less.
    assert report["controls"]["shuffled"]["median_gain"] < connectome_gain
    assert report["controls"]["shuffled"]["fraction_at_or_above_connectome"] < 0.5
    assert report["controls"]["random"]["median_gain"] < connectome_gain
    assert report["lesions"]["c"]["gain_at_max_drive"] == 0.0
    assert report["lesions"]["d"]["gain_at_max_drive"] < connectome_gain
    assert report["evidence"] == "simulated"


def test_circuit_can_be_built_from_a_proofread_snapshot(setup) -> None:
    store, specimen, _, signs = setup
    ledger = ProofreadingLedger.from_store(store, specimen)
    event = ledger.propose_synapse_rejection("editor", "s-ac-0", "false positive")
    ledger.review(event.event_id, "reviewer", accept=True)
    before = build_circuit(ledger.graph(version=0), ParameterisationProfile(),
                           sign_source=signs, source_version="ledger-v0")
    after = build_circuit(ledger.graph(), ParameterisationProfile(), sign_source=signs,
                          source_version=f"ledger-v{ledger.version}")
    weight = {(e.pre, e.post): e.weight for e in after.edges}
    assert weight[("a", "c")] == 72.0
    assert before.manifest()["checksum"] != after.manifest()["checksum"]


def test_circuit_cli_writes_report(tmp_path) -> None:
    from artificial_human.cli import main

    output = tmp_path / "circuit.json"
    assert main(["circuit-eval", "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["source_version"].endswith("|ledger-v0")
    assert report["sign_map"]["name"] == FIXTURE_SIGN_MAP_NAME
    assert report["limitations"]
