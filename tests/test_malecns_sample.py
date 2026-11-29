from __future__ import annotations

from artificial_human.connectomics.neuprint_sample import build_malecns_sample_manifest
from artificial_human.connectomics.manifest import validate_manifest


def test_malecns_sample_adapter_preserves_provenance_and_evidence() -> None:
    synapses = [
        {
            "bodyId_pre": 1001, "bodyId_post": 1002,
            "x_pre": 10, "y_pre": 20, "z_pre": 30,
            "confidence_pre": 0.95, "confidence_post": 0.9, "roi": "FB",
        },
        {
            "bodyId_pre": 1001, "bodyId_post": 1003,
            "x_pre": 11, "y_pre": 21, "z_pre": 31,
            "confidence_pre": 0.8, "confidence_post": 0.85, "roi": "EB",
        },
    ]
    neurons = [
        {"bodyId": 1001, "type": "DNge104", "instance": "DNge104_R"},
        {"bodyId": 1002, "type": "MBON", "instance": "MBON-1"},
        {"bodyId": 1003, "type": "KC", "instance": "KC-1"},
    ]
    calls = {"synapses": 0, "neurons": 0}

    def fetch_synapse_connections_fn(**kwargs):
        calls["synapses"] += 1
        assert kwargs["source_criteria"] == {"bodyId": 1001}
        assert kwargs["min_total_weight"] == 1
        return synapses

    def fetch_neurons_fn(criteria, **kwargs):
        calls["neurons"] += 1
        assert kwargs["omit_rois"] is True
        return neurons, []

    manifest = build_malecns_sample_manifest(
        client=object(),
        root_id=1001,
        max_synapses=10,
        fetch_neurons_fn=fetch_neurons_fn,
        fetch_synapse_connections_fn=fetch_synapse_connections_fn,
    )
    validated = validate_manifest(manifest)

    assert calls == {"synapses": 1, "neurons": 1}
    assert manifest["dataset"]["dataset"] == "male-cns"
    assert manifest["dataset"]["licence"] == "CC-BY-4.0"
    assert manifest["dataset"]["species"] == "Drosophila melanogaster"
    assert len(validated.neurons) == 3
    assert len(validated.synapses) == 2
    assert validated.synapses[0].evidence.value == "observed"
    assert validated.neurons[0].evidence.value == "proofread"
    assert validated.synapses[0].position == (10.0, 20.0, 30.0)


def test_malecns_sample_adapter_enforces_a_bounded_extract() -> None:
    def fetch_synapse_connections_fn(**kwargs):
        return [
            {"bodyId_pre": 1, "bodyId_post": 2, "x_pre": 1, "y_pre": 2, "z_pre": 3}
            for _ in range(4)
        ]

    def fetch_neurons_fn(criteria, **kwargs):
        return [
            {"bodyId": 1, "type": "A", "instance": "A"},
            {"bodyId": 2, "type": "B", "instance": "B"},
        ], []

    manifest = build_malecns_sample_manifest(
        client=object(),
        root_id=1,
        max_synapses=2,
        fetch_neurons_fn=fetch_neurons_fn,
        fetch_synapse_connections_fn=fetch_synapse_connections_fn,
    )
    assert len(manifest["synapses"]) == 2
