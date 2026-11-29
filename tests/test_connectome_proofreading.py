from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from artificial_human.connectomics import (
    EvidenceCategory,
    InMemoryConnectomeStore,
    JobStatus,
    NeuronKey,
    ReviewState,
    SpecimenKey,
    payload_checksum,
)
from artificial_human.connectomics.fixtures import tiny_synthetic_connectome
from artificial_human.connectomics.identity import (
    OTHER,
    UNKNOWN,
    CellTypeOntology,
    IdentityAnnotation,
    Laterality,
    SignMap,
    TransmitterPrediction,
    fixture_ontology,
    functional_sign,
)
from artificial_human.connectomics.proofreading import (
    EditStatus,
    ProofreadingLedger,
    StaleEdit,
)

SYNTHETIC = SpecimenKey("tiny-synthetic-connectome", "1.0.0", "synthetic-specimen-1")
C_SYNAPSES = {"s-ac-0": "c1", "s-ac-1": "c1", "s-ac-2": "c1", "s-bc-0": "c1",
              "s-cd-0": "c2", "s-ec-0": "c2", "s-ec-1": "c2"}


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


def _ledger(document=None, **kwargs) -> tuple[ProofreadingLedger, SpecimenKey]:
    store = InMemoryConnectomeStore()
    job = store.import_manifest(document or tiny_synthetic_connectome(), actor="test")
    assert job.status is JobStatus.COMPLETED
    specimen = store.specimens()[0]
    return ProofreadingLedger.from_store(store, specimen, clock=Clock(), **kwargs), specimen


def _predicted_dataset() -> dict:
    """Same graph, declared as observed neurons with predicted synapses."""
    document = tiny_synthetic_connectome(version="obs-1")
    document["dataset"]["licence"] = "CC-BY-4.0"
    document["allowed_evidence"] = ["observed", "predicted"]
    for neuron in document["neurons"]:
        neuron["evidence"] = "observed"
    for synapse in document["synapses"]:
        synapse["evidence"] = "predicted"
    document["checksum"] = payload_checksum(document)
    return document


def _annotation(specimen, neuron_id, cell_type, version=1, **kwargs) -> IdentityAnnotation:
    return IdentityAnnotation(
        neuron=NeuronKey(specimen, neuron_id), cell_type=cell_type, ontology=fixture_ontology(),
        source="test-annotator", evidence=EvidenceCategory.USER_PROVIDED, confidence=0.8,
        annotation_version=version, **kwargs,
    )


# ---------------------------------------------------------------- identity


def test_ontology_requires_unknown_and_other_and_rejects_cycles() -> None:
    with pytest.raises(ValueError, match="unknown"):
        CellTypeOntology("o", "1", {"neuron": None})
    with pytest.raises(ValueError, match="cycle"):
        CellTypeOntology("o", "1", {UNKNOWN: None, OTHER: None, "x": "y", "y": "x"})
    with pytest.raises(ValueError, match="undefined parent"):
        CellTypeOntology("o", "1", {UNKNOWN: None, OTHER: None, "x": "missing"})
    ontology = fixture_ontology()
    assert ontology.ancestors("interneuron") == ("local", "neuron")
    assert ontology.is_a("relay", "projection_class")
    assert not ontology.is_a(UNKNOWN, "neuron")


def test_unknown_identity_is_representable_and_bad_terms_rejected() -> None:
    annotation = _annotation(SYNTHETIC, "h", UNKNOWN)
    assert annotation.lineage() == (UNKNOWN,)
    assert annotation.laterality is Laterality.UNKNOWN
    with pytest.raises(KeyError):
        _annotation(SYNTHETIC, "h", "pyramidal")
    with pytest.raises(ValueError):
        _annotation(SYNTHETIC, "h", UNKNOWN, version=0)


def test_transmitter_prediction_is_a_validated_distribution() -> None:
    prediction = TransmitterPrediction({"acetylcholine": 0.85, "gaba": 0.1, "glutamate": 0.05},
                                       model="nt-classifier", model_version="2024")
    assert prediction.top() == ("acetylcholine", 0.85)
    assert 0 < prediction.entropy_bits() < 1
    with pytest.raises(ValueError, match="sum to 1"):
        TransmitterPrediction({"gaba": 0.5}, model="m", model_version="1")
    with pytest.raises(ValueError, match="predicted"):
        TransmitterPrediction({"gaba": 1.0}, model="m", model_version="1",
                              evidence=EvidenceCategory.OBSERVED)
    with pytest.raises(ValueError):
        TransmitterPrediction({"gaba": 1.2, "x": -0.2}, model="m", model_version="1")


def test_functional_sign_depends_on_named_map_and_evidence_strength() -> None:
    glutamate = TransmitterPrediction({"glutamate": 0.9, "gaba": 0.1}, model="m",
                                      model_version="1")
    vertebrate = SignMap("vertebrate-default", {"glutamate": "excitatory", "gaba": "inhibitory"})
    fly = SignMap("drosophila-glucl", {"glutamate": "inhibitory", "gaba": "inhibitory"})
    assert functional_sign(glutamate, vertebrate) == "excitatory"
    assert functional_sign(glutamate, fly) == "inhibitory"
    uncertain = TransmitterPrediction({"glutamate": 0.5, "gaba": 0.5}, model="m",
                                      model_version="1")
    assert functional_sign(uncertain, vertebrate) == UNKNOWN
    assert functional_sign(None, vertebrate) == UNKNOWN
    with pytest.raises(ValueError):
        SignMap("bad", {"x": "positive"})


# ------------------------------------------------------------ review flow


def test_split_waits_for_independent_review_then_applies() -> None:
    ledger, specimen = _ledger()
    event = ledger.propose_split("editor", "c", ("c1", "c2"), C_SYNAPSES, "merge error at soma",
                                 source_coordinates=(20.0, 0.0, 0.0))
    assert event.status is EditStatus.PROPOSED
    assert "c" in ledger.graph().nodes and ledger.version == 0
    assert event.previous["n:c"]["id"] == "c"
    with pytest.raises(PermissionError, match="other than its author"):
        ledger.review(event.event_id, "editor", accept=True)
    ledger.review(event.event_id, "reviewer", accept=True)
    assert event.status is EditStatus.ACCEPTED and ledger.version == 1
    graph = ledger.graph()
    assert "c" not in graph.nodes and {"c1", "c2"} <= set(graph.nodes)
    assert [e.post for e in graph.outgoing("a")] == ["c1", "b"]
    assert graph.motif_counts()["three_cycles"] == 1
    assert "c" in ledger.graph(version=0).nodes
    with pytest.raises(ValueError, match="cannot be reviewed"):
        ledger.review(event.event_id, "reviewer", accept=True)


def test_rejected_and_invalid_edits_never_change_graph() -> None:
    ledger, _ = _ledger()
    event = ledger.propose_synapse_rejection("editor", "s-fg-0", "false positive")
    ledger.review(event.event_id, "reviewer", accept=False)
    assert event.status is EditStatus.REJECTED
    assert "s-fg-0" in ledger.snapshot().synapses
    with pytest.raises(ValueError, match="every touching synapse"):
        ledger.propose_split("editor", "c", ("c1", "c2"), {"s-ac-0": "c1"}, "incomplete")
    with pytest.raises(KeyError):
        ledger.propose_merge("editor", "a", "zz", "no such neuron")
    with pytest.raises(ValueError):
        ledger.propose_merge("editor", "a", "a", "self merge")
    with pytest.raises(ValueError, match="actor and a reason"):
        ledger.propose_synapse_rejection("editor", "s-fg-0", " ")
    assert ledger.version == 0 and len(ledger.pending()) == 0


def test_disagreement_needs_independent_adjudication() -> None:
    ledger, _ = _ledger(required_reviews=2)
    event = ledger.propose_synapse_rejection("editor", "s-fg-0", "low-confidence artefact")
    ledger.review(event.event_id, "r1", accept=True)
    assert event.status is EditStatus.PROPOSED  # needs two reviews
    ledger.review(event.event_id, "r2", accept=False)
    assert event.status is EditStatus.DISPUTED
    assert ledger.pending() == [event]
    for person in ("editor", "r1", "r2"):
        with pytest.raises(PermissionError):
            ledger.adjudicate(event.event_id, person, accept=True)
    ledger.adjudicate(event.event_id, "lead", accept=True)
    assert event.status is EditStatus.ACCEPTED
    assert event.reviews[-1].role == "adjudicator"
    assert "s-fg-0" not in ledger.snapshot().synapses


def test_stale_edit_is_refused() -> None:
    ledger, _ = _ledger()
    first = ledger.propose_partner_correction("editor", "s-fg-0", "post", "e", "wrong partner")
    second = ledger.propose_partner_correction("other", "s-fg-0", "post", "d", "wrong partner")
    ledger.review(first.event_id, "reviewer", accept=True)
    with pytest.raises(StaleEdit):
        ledger.review(second.event_id, "reviewer", accept=True)
    assert second.status is EditStatus.REJECTED
    assert second.rejection_reason and "stale" in second.rejection_reason
    assert ledger.snapshot().synapses["s-fg-0"].post.neuron_id == "e"


# ------------------------------------------------------ evidence promotion


def test_partner_correction_promotes_prediction_to_proofread() -> None:
    ledger, specimen = _ledger(_predicted_dataset())
    event = ledger.propose_partner_correction("editor", "s-fg-0", "post", "e", "traced")
    ledger.review(event.event_id, "reviewer", accept=True)
    corrected = ledger.snapshot().synapses["s-fg-0"]
    assert corrected.evidence is EvidenceCategory.PROOFREAD
    assert ledger.snapshot(0).synapses["s-fg-0"].evidence is EvidenceCategory.PREDICTED
    assert ledger.snapshot().synapses["s-ab-0"].evidence is EvidenceCategory.PREDICTED


def test_human_edits_do_not_turn_synthetic_data_into_proofread() -> None:
    ledger, _ = _ledger()
    event = ledger.propose_partner_correction("editor", "s-fg-0", "post", "e", "fixture edit")
    ledger.review(event.event_id, "reviewer", accept=True)
    assert ledger.snapshot().synapses["s-fg-0"].evidence is EvidenceCategory.SYNTHETIC
    split = ledger.propose_split("editor", "c", ("c1", "c2"), C_SYNAPSES, "fixture split")
    ledger.review(split.event_id, "reviewer", accept=True)
    assert ledger.snapshot().neurons["c1"].evidence is EvidenceCategory.SYNTHETIC


# ------------------------------------------------------ reversal/snapshots


def test_merge_and_reversal_reconstruct_every_version() -> None:
    ledger, _ = _ledger()
    merge = ledger.propose_merge("editor", "e", "f", "split error")
    ledger.review(merge.event_id, "reviewer", accept=True)
    merged = ledger.graph()
    assert "f" not in merged.nodes
    assert merged.edges[("e", "e")].contact_count == 2  # merge errors create autapses
    assert merged.edges[("e", "g")].contact_count == 1
    ledger.reverse(merge.event_id, "lead", "merge was wrong")
    assert merge.status is EditStatus.REVERSED and ledger.version == 2
    assert ledger.graph().summary() == ledger.graph(version=0).summary()
    assert "f" not in ledger.graph(version=1).nodes
    with pytest.raises(ValueError, match="only accepted"):
        ledger.reverse(merge.event_id, "lead", "again")


def test_reversal_is_refused_while_later_edit_depends_on_it() -> None:
    ledger, _ = _ledger()
    first = ledger.propose_partner_correction("editor", "s-fg-0", "post", "e", "fix 1")
    ledger.review(first.event_id, "reviewer", accept=True)
    second = ledger.propose_confidence("editor", "synapse", "s-fg-0", 0.9, "rechecked")
    ledger.review(second.event_id, "reviewer", accept=True)
    with pytest.raises(ValueError, match="depends on this edit"):
        ledger.reverse(first.event_id, "lead", "undo")
    ledger.reverse(second.event_id, "lead", "undo confidence")
    ledger.reverse(first.event_id, "lead", "undo partner")
    final = ledger.snapshot().synapses["s-fg-0"]
    assert (final.post.neuron_id, final.confidence) == ("g", 0.2)
    assert ledger.snapshot(2).synapses["s-fg-0"].confidence == 0.9
    assert [e.event_id for e in ledger.history("s:s-fg-0")] == [first.event_id, second.event_id]


# ------------------------------------------------------------ annotations


def test_annotation_corrections_are_versioned_and_review_independent() -> None:
    ledger, specimen = _ledger()
    first = ledger.propose_annotation("annotator", _annotation(specimen, "h", UNKNOWN),
                                      "initial: identity unresolved")
    ledger.review(first.event_id, "reviewer", accept=True)
    with pytest.raises(ValueError, match="annotation_version must be 2"):
        ledger.propose_annotation("annotator", _annotation(specimen, "h", "interneuron"), "skip")
    corrected = _annotation(
        specimen, "h", "interneuron", version=2, laterality=Laterality.LEFT, markers=("gad1",),
        transmitter=TransmitterPrediction({"gaba": 0.8, "glutamate": 0.2}, model="m",
                                          model_version="1"),
        review_state=ReviewState.UNREVIEWED,
    )
    second = ledger.propose_annotation("annotator", corrected, "marker evidence")
    ledger.review(second.event_id, "reviewer", accept=True)
    assert ledger.annotation("h").cell_type == "interneuron"
    assert ledger.annotation("h", version=1).cell_type == UNKNOWN
    confidence = ledger.propose_confidence("annotator", "neuron", "h", 0.99, "high model score")
    ledger.review(confidence.event_id, "reviewer", accept=True)
    # A confidence update never marks the identity as human-reviewed.
    assert ledger.annotation("h").review_state is ReviewState.UNREVIEWED
    other_specimen = SpecimenKey(specimen.dataset, "9", specimen.specimen_id)
    with pytest.raises(ValueError, match="different specimen"):
        ledger.propose_annotation("annotator", _annotation(other_specimen, "h", UNKNOWN, 3), "x")


def test_split_drops_annotation_of_split_neuron_but_snapshot_keeps_history() -> None:
    ledger, specimen = _ledger()
    note = ledger.propose_annotation("annotator", _annotation(specimen, "c", "integrator"), "type")
    ledger.review(note.event_id, "reviewer", accept=True)
    split = ledger.propose_split("editor", "c", ("c1", "c2"), C_SYNAPSES, "merge error")
    ledger.review(split.event_id, "reviewer", accept=True)
    assert ledger.annotation("c") is None
    assert ledger.annotation("c", version=1).cell_type == "integrator"
    assert split.previous["a:c"]["cell_type"] == "integrator"


# ----------------------------------------------------------- segmentation


def test_segmentation_edits_are_logged_separately() -> None:
    ledger, _ = _ledger()
    seg = ledger.record_segmentation_edit("editor", "split", ["sv-1", "sv-2"], "voxel merge",
                                          source_coordinates=(20.0, 0.0, 0.0))
    assert ledger.version == 0 and ledger.graph().summary() == ledger.graph(0).summary()
    event = ledger.propose_split("editor", "c", ("c1", "c2"), C_SYNAPSES, "follows voxel split",
                                 segmentation_refs=(seg.edit_id,))
    assert event.segmentation_refs == (seg.edit_id,)
    with pytest.raises(KeyError):
        ledger.propose_synapse_rejection("editor", "s-fg-0", "x", segmentation_refs=("seg-99",))
    with pytest.raises(ValueError):
        ledger.record_segmentation_edit("editor", "recolour", ["sv-1"], "bad op")
    assert len(ledger.segmentation_log()) == 1


def test_audit_records_are_serialisable_and_bounded() -> None:
    ledger, specimen = _ledger(max_events=2)
    event = ledger.propose_annotation("annotator", _annotation(specimen, "h", UNKNOWN), "init")
    ledger.review(event.event_id, "reviewer", accept=True)
    payload = json.loads(json.dumps(event.as_dict()))
    assert payload["actor"] == "annotator" and payload["reviews"][0]["reviewer"] == "reviewer"
    assert payload["proposed_at"].startswith("2026-01-01")
    ledger.propose_synapse_rejection("editor", "s-fg-0", "second")
    with pytest.raises(RuntimeError, match="full"):
        ledger.propose_synapse_rejection("editor", "s-ab-0", "third")
    assert ledger.summary()["status_counts"] == {"accepted": 1, "proposed": 1}
