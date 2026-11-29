from __future__ import annotations

import copy
import threading

import pytest

from artificial_human.connectomics import (
    WEIGHT_SEMANTICS,
    ConnectomeGraph,
    EvidenceCategory,
    GraphFilter,
    InMemoryConnectomeStore,
    JobStatus,
    ManifestLimits,
    ManifestRejected,
    NeuronKey,
    Provenance,
    SpecimenKey,
    StoreLimits,
    payload_checksum,
    validate_manifest,
)
from artificial_human.connectomics.fixtures import tiny_synthetic_connectome

SPECIMEN = SpecimenKey("tiny-synthetic-connectome", "1.0.0", "synthetic-specimen-1")


def _resign(document: dict) -> dict:
    document["checksum"] = payload_checksum(document)
    return document


@pytest.fixture
def store() -> InMemoryConnectomeStore:
    store = InMemoryConnectomeStore()
    job = store.import_manifest(tiny_synthetic_connectome(), actor="test")
    assert job.status is JobStatus.COMPLETED
    return store


# --------------------------------------------------------------- provenance


def _provenance(**overrides) -> Provenance:
    fields = dict(
        source_url="https://example.org", dataset="d", dataset_version="1", specimen_id="s",
        species="mouse", modality="em", coordinate_frame="f", coordinate_units="nm",
        licence="CC-BY-4.0", attribution="x", evidence=EvidenceCategory.PREDICTED,
    )
    fields.update(overrides)
    return Provenance(**fields)


def test_provenance_requires_all_metadata() -> None:
    with pytest.raises(ValueError, match="licence"):
        _provenance(licence=" ")
    with pytest.raises(ValueError, match="confidence"):
        _provenance(confidence=1.5)


def test_prediction_reclassification_is_recorded_not_silent() -> None:
    reviewed = _provenance().reclassified(
        EvidenceCategory.PROOFREAD, actor="reviewer-1", reason="manual trace check"
    )
    assert reviewed.evidence is EvidenceCategory.PROOFREAD
    step = reviewed.transformations[-1]
    assert step.operation == "reclassify_evidence"
    assert dict(step.parameters) == {"from": "predicted", "to": "proofread"}
    with pytest.raises(ValueError, match="actor and a reason"):
        _provenance().reclassified(EvidenceCategory.PROOFREAD, actor="", reason="")


@pytest.mark.parametrize("source", [EvidenceCategory.SYNTHETIC, EvidenceCategory.SIMULATED])
def test_generated_data_can_never_become_observation(source: EvidenceCategory) -> None:
    for target in (EvidenceCategory.OBSERVED, EvidenceCategory.PROOFREAD):
        with pytest.raises(ValueError, match="cannot change"):
            _provenance(evidence=source).reclassified(target, actor="a", reason="r")


# ----------------------------------------------------------------- manifest


def test_fixture_manifest_validates_with_full_provenance() -> None:
    manifest = validate_manifest(tiny_synthetic_connectome())
    assert manifest.provenance.evidence is EvidenceCategory.SYNTHETIC
    assert manifest.provenance.checksum == manifest.checksum
    assert len(manifest.neurons) == 8
    assert len(manifest.synapses) == 13
    assert all(n.key.specimen == SPECIMEN for n in manifest.neurons)


@pytest.mark.parametrize("field", ["licence", "dataset_version", "coordinate_units", "specimen_id"])
def test_missing_required_metadata_quarantines_manifest(field: str) -> None:
    document = tiny_synthetic_connectome()
    document["dataset"][field] = ""
    with pytest.raises(ManifestRejected) as rejected:
        validate_manifest(_resign(document))
    assert any(field in reason for reason in rejected.value.reasons)


def test_unlisted_licence_is_rejected() -> None:
    document = tiny_synthetic_connectome()
    document["dataset"]["licence"] = "proprietary"
    with pytest.raises(ManifestRejected, match="allowlist"):
        validate_manifest(_resign(document))


def test_tampered_content_fails_checksum() -> None:
    document = tiny_synthetic_connectome()
    document["synapses"][0]["confidence"] = 0.1
    with pytest.raises(ManifestRejected, match="checksum"):
        validate_manifest(document)


def test_synthetic_records_cannot_be_smuggled_into_observed_dataset() -> None:
    document = tiny_synthetic_connectome()
    document["allowed_evidence"] = ["observed"]
    with pytest.raises(ManifestRejected) as rejected:
        validate_manifest(_resign(document))
    assert any("not declared in allowed_evidence" in r for r in rejected.value.reasons)


def test_dangling_synapse_partner_is_rejected() -> None:
    document = tiny_synthetic_connectome()
    document["synapses"][0]["post"] = "missing"
    with pytest.raises(ManifestRejected, match="not in extract"):
        validate_manifest(_resign(document))


def test_extract_size_limit_is_enforced() -> None:
    with pytest.raises(ManifestRejected, match="limit"):
        validate_manifest(tiny_synthetic_connectome(), limits=ManifestLimits(max_neurons=4))


# ------------------------------------------------------------------- import


def test_reimport_is_idempotent(store: InMemoryConnectomeStore) -> None:
    first_job = store.audit_log()[0]["job_id"]
    again = store.import_manifest(tiny_synthetic_connectome(), actor="test")
    assert again.status is JobStatus.DUPLICATE
    assert again.duplicate_of == first_job
    assert len(store.synapses(SPECIMEN)) == 13


def test_changed_content_under_same_version_is_rejected(store: InMemoryConnectomeStore) -> None:
    document = tiny_synthetic_connectome()
    document["synapses"].pop()
    job = store.import_manifest(_resign(document), actor="test")
    assert job.status is JobStatus.REJECTED
    assert "new dataset_version" in job.reasons[0]
    new_version = store.import_manifest(tiny_synthetic_connectome(version="1.1.0"), actor="test")
    assert new_version.status is JobStatus.COMPLETED
    assert len(store.specimens()) == 2


def test_cancelled_import_leaves_no_partial_state() -> None:
    store = InMemoryConnectomeStore(limits=StoreLimits(chunk_size=2))
    cancel = threading.Event()
    seen: list[tuple[int, int]] = []

    def progress(done: int, total: int) -> None:
        seen.append((done, total))
        if done >= 4:
            cancel.set()

    job = store.import_manifest(tiny_synthetic_connectome(), actor="t", cancel=cancel,
                                progress=progress)
    assert job.status is JobStatus.CANCELLED
    assert store.specimens() == []
    assert seen[0] == (2, 21)
    retry = store.import_manifest(tiny_synthetic_connectome(), actor="t")
    assert retry.status is JobStatus.COMPLETED


def test_store_budget_rejects_oversized_import() -> None:
    store = InMemoryConnectomeStore(limits=StoreLimits(max_synapses=10))
    job = store.import_manifest(tiny_synthetic_connectome(), actor="t")
    assert job.status is JobStatus.REJECTED
    assert "synapse budget" in job.reasons[0]


def test_rejected_import_is_audited_with_reasons() -> None:
    store = InMemoryConnectomeStore()
    document = tiny_synthetic_connectome()
    document["dataset"]["licence"] = "unknown"
    job = store.import_manifest(_resign(document), actor="auditor")
    assert job.status is JobStatus.REJECTED
    entry = store.audit_log()[-1]
    assert entry["actor"] == "auditor" and entry["status"] == "rejected"
    with pytest.raises(ValueError):
        store.import_manifest(tiny_synthetic_connectome(), actor=" ")


def test_records_trace_back_to_source(store: InMemoryConnectomeStore) -> None:
    neuron = store.neuron(NeuronKey(SPECIMEN, "c"))
    provenance = store.provenance(neuron.key.specimen)
    assert provenance.source_url.startswith("https://")
    assert provenance.checksum == tiny_synthetic_connectome()["checksum"]
    assert provenance.evidence is EvidenceCategory.SYNTHETIC
    snapshot = store.snapshot()
    assert snapshot["storage"] == "bounded_process_memory_restart_resets_state"
    assert snapshot["specimens"][0]["synapses"] == 13


def test_specimens_are_isolated(store: InMemoryConnectomeStore) -> None:
    store.import_manifest(tiny_synthetic_connectome(version="2.0.0"), actor="t")
    other = SpecimenKey(SPECIMEN.dataset, "2.0.0", SPECIMEN.specimen_id)
    assert NeuronKey(SPECIMEN, "a") != NeuronKey(other, "a")
    with pytest.raises(ValueError, match="different specimen"):
        ConnectomeGraph(SPECIMEN, store.neurons(SPECIMEN), store.synapses(other))


def test_removal_requires_reason_and_reset_clears(store: InMemoryConnectomeStore) -> None:
    with pytest.raises(ValueError):
        store.remove_specimen(SPECIMEN, actor="a", reason="")
    store.remove_specimen(SPECIMEN, actor="a", reason="licence withdrawn")
    assert store.specimens() == []
    assert store.audit_log()[-1]["event"] == "remove"
    store.reset()
    assert store.audit_log() == []


# -------------------------------------------------------------------- graph


def test_graph_counts_contacts_not_efficacy(store: InMemoryConnectomeStore) -> None:
    graph = ConnectomeGraph.from_store(store, SPECIMEN)
    summary = graph.summary()
    assert (summary["nodes"], summary["edges"], summary["contacts"]) == (8, 9, 13)
    assert summary["weight_semantics"] == WEIGHT_SEMANTICS == "contact_count"
    edge = graph.outgoing("a")[0]
    assert (edge.post, edge.contact_count) == ("c", 3)
    assert edge.as_dict()["weight_semantics"] == "contact_count"


def test_partner_queries_preserve_direction(store: InMemoryConnectomeStore) -> None:
    graph = ConnectomeGraph.from_store(store, SPECIMEN)
    assert [e.post for e in graph.outgoing("e")] == ["c", "f"]
    assert [e.pre for e in graph.incoming("c")] == ["a", "e", "b"]
    assert graph.incoming("a") == []
    with pytest.raises(KeyError):
        graph.outgoing("zz")


def test_confidence_filter_excludes_and_reports(store: InMemoryConnectomeStore) -> None:
    graph = ConnectomeGraph.from_store(store, SPECIMEN, GraphFilter(min_confidence=0.5))
    summary = graph.summary()
    assert (summary["edges"], summary["contacts"], summary["excluded_synapses"]) == (8, 12, 1)
    assert graph.outgoing("f") == [graph.edges[("f", "e")]]


def test_evidence_filter_can_exclude_everything(store: InMemoryConnectomeStore) -> None:
    graph = ConnectomeGraph.from_store(
        store, SPECIMEN, GraphFilter(evidence=frozenset({EvidenceCategory.OBSERVED}))
    )
    assert graph.summary()["nodes"] == 0
    assert graph.summary()["excluded_synapses"] == 13


def test_motifs_components_degrees_and_region_flow(store: InMemoryConnectomeStore) -> None:
    graph = ConnectomeGraph.from_store(store, SPECIMEN)
    assert graph.motif_counts() == {"reciprocal_pairs": 1, "feed_forward_loops": 1,
                                    "three_cycles": 1}
    assert graph.weakly_connected_components() == [list("abcdefg"), ["h"]]
    assert graph.degree_distribution()["out"] == {0: 2, 1: 3, 2: 3}
    flow = {(r["pre_region"], r["post_region"]): r["weight"] for r in graph.region_flow()}
    assert flow == {
        ("input", "input"): 2, ("input", "hub"): 4, ("hub", "hub"): 4,
        ("hub", "output"): 1, ("output", "hub"): 1, ("output", "output"): 1,
    }


def test_subgraph_extraction(store: InMemoryConnectomeStore) -> None:
    graph = ConnectomeGraph.from_store(store, SPECIMEN)
    sub = graph.subgraph(["c", "d", "e"])
    assert set(sub.edges) == {("c", "d"), ("d", "e"), ("e", "c")}
    assert sub.motif_counts()["three_cycles"] == 1
    with pytest.raises(KeyError):
        graph.subgraph(["c", "missing"])


def test_fixture_is_deterministic() -> None:
    assert tiny_synthetic_connectome() == copy.deepcopy(tiny_synthetic_connectome())


def test_cli_imports_fixture_and_rejects_bad_manifest(tmp_path, capsys) -> None:
    import json

    from artificial_human.cli import main

    assert main(["connectome", "--min-confidence", "0.5"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["import"]["status"] == "completed"
    assert output["graph"]["contacts"] == 12
    assert output["provenance"]["evidence"] == "synthetic"
    bad = tiny_synthetic_connectome()
    bad["dataset"]["licence"] = "unknown"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(_resign(bad)), encoding="utf-8")
    assert main(["connectome", "--manifest", str(path)]) == 1
    assert json.loads(capsys.readouterr().out)["import"]["status"] == "rejected"
