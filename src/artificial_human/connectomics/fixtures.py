"""Deterministic, explicitly synthetic connectome fixture.

No real dataset is bundled. This hand-designed eight-neuron extract exercises
every graph query with known answers: multi-contact pairs, a reciprocal pair,
a feed-forward loop, a three-cycle, a low-confidence contact and an isolated
cell. It is labelled ``synthetic`` and cannot be imported as an observation.
"""

from __future__ import annotations

from typing import Any

from artificial_human.connectomics.manifest import MANIFEST_VERSION, payload_checksum


def tiny_synthetic_connectome(*, version: str = "1.0.0") -> dict[str, Any]:
    neurons: list[dict[str, Any]] = [
        {"id": "a", "region": "input", "cell_type": "relay", "soma": [0, 0, 0]},
        {"id": "b", "region": "input", "cell_type": "relay", "soma": [10, 0, 0]},
        {"id": "c", "region": "hub", "cell_type": "integrator", "soma": [20, 0, 0]},
        {"id": "d", "region": "hub", "cell_type": "integrator", "soma": [20, 10, 0]},
        {"id": "e", "region": "hub", "cell_type": "interneuron", "soma": [30, 0, 0]},
        {"id": "f", "region": "output", "cell_type": "projection", "soma": [40, 0, 0]},
        {"id": "g", "region": "output", "cell_type": "projection", "soma": [40, 10, 0]},
        {"id": "h", "region": None, "cell_type": None, "soma": None},
    ]
    contacts = [
        ("a", "b", 2, 0.95),  # feed-forward loop a->b->c with a->c
        ("b", "c", 1, 0.9),
        ("a", "c", 3, 0.9),
        ("c", "d", 1, 0.85),  # three-cycle c->d->e->c
        ("d", "e", 1, 0.85),
        ("e", "c", 2, 0.8),
        ("e", "f", 1, 0.9),   # reciprocal pair e<->f
        ("f", "e", 1, 0.9),
        ("f", "g", 1, 0.2),   # low-confidence contact
    ]
    synapses = []
    for pre, post, count, confidence in contacts:
        for index in range(count):
            synapses.append({
                "id": f"s-{pre}{post}-{index}",
                "pre": pre,
                "post": post,
                "evidence": "synthetic",
                "confidence": confidence,
                "position": [index, 0, 0],
            })
    document: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "dataset": {
            "source_url": "https://github.com/aakashsiwach/artificial-human",
            "dataset": "tiny-synthetic-connectome",
            "dataset_version": version,
            "specimen_id": "synthetic-specimen-1",
            "species": "none (synthetic)",
            "modality": "synthetic_graph",
            "coordinate_frame": "fixture_local",
            "coordinate_units": "micrometre",
            "licence": "project-synthetic",
            "attribution": "Artificial Human test fixture",
            "brain_region": None,
        },
        "allowed_evidence": ["synthetic"],
        "neurons": [{**row, "evidence": "synthetic", "confidence": 1.0} for row in neurons],
        "synapses": synapses,
    }
    document["checksum"] = payload_checksum(document)
    return document


# Explicit structure-to-dynamics parameterisation used ONLY for the simulated
# fixture. These are engineering assumptions, not measured biophysics.
SIMULATION_PROFILE: dict[str, Any] = {
    "profile": "linear-rate-from-contact-counts",
    "version": "1",
    "weight": "sign(pre) * contact_count / (1.6 * max_row_abs_contact_sum)",
    "sign": "-1 if presynaptic cell_type == 'interneuron' else +1 (assumed, not measured)",
    "leak": 0.3,
    "drive": "1.0 to region 'input' during stimulus epochs (50 frames on / 50 off)",
    "noise_sd": 0.05,
}


def simulated_activity_from_connectome(
    *, frames: int = 1200, seed: int = 7, version: str = "1.0.0"
) -> tuple[Any, dict[str, str]]:
    """Simulate rate activity on the synthetic connectome's own specimen.

    Returns ``(recording, roi_to_neuron)``. The ground-truth ROI mapping lets
    alignment tests check correspondences; neuron ``h`` is not imaged and the
    extra ROI ``roi-x`` (pure noise) has no structural partner.
    """
    import random

    from artificial_human.connectomics.activity import (
        ActivityRecording,
        Epoch,
        SignalKind,
    )
    from artificial_human.connectomics.provenance import (
        EvidenceCategory,
        Provenance,
        Transformation,
    )

    document = tiny_synthetic_connectome(version=version)
    cells = [n for n in document["neurons"] if n["id"] != "h"]
    ids = [n["id"] for n in cells]
    index = {neuron_id: i for i, neuron_id in enumerate(ids)}
    sign = {n["id"]: (-1.0 if n["cell_type"] == "interneuron" else 1.0) for n in cells}
    counts = [[0.0] * len(ids) for _ in ids]
    for synapse in document["synapses"]:
        if synapse["pre"] in index and synapse["post"] in index:
            counts[index[synapse["post"]]][index[synapse["pre"]]] += 1.0
    norm = 1.6 * max(sum(row) for row in counts)
    weights = [[sign[ids[j]] * counts[i][j] / norm for j in range(len(ids))]
               for i in range(len(ids))]
    inputs = [i for i, n in enumerate(cells) if n["region"] == "input"]
    rng = random.Random(seed)
    leak, noise = SIMULATION_PROFILE["leak"], SIMULATION_PROFILE["noise_sd"]
    state = [0.0] * len(ids)
    traces: list[tuple[float, ...]] = []
    epochs = []
    for t in range(frames):
        stimulus = (t // 50) % 2 == 1
        if stimulus and t % 50 == 0:
            epochs.append(Epoch(t, min(t + 50, frames), "stimulus_on"))
        new = []
        for i in range(len(ids)):
            value = leak * state[i] + sum(w * s for w, s in zip(weights[i], state, strict=True))
            if stimulus and i in inputs:
                value += 1.0
            new.append(value + rng.gauss(0.0, noise))
        state = new
        traces.append((*(round(v, 6) for v in state), round(rng.gauss(0.0, noise), 6)))
    meta = document["dataset"]
    provenance = Provenance(
        source_url=meta["source_url"],
        dataset=meta["dataset"],
        dataset_version=meta["dataset_version"],
        specimen_id=meta["specimen_id"],
        species=meta["species"],
        modality="simulated_activity",
        coordinate_frame=meta["coordinate_frame"],
        coordinate_units=meta["coordinate_units"],
        licence=meta["licence"],
        attribution=meta["attribution"],
        evidence=EvidenceCategory.SIMULATED,
    )
    roi_ids = tuple(f"roi-{neuron_id}" for neuron_id in ids) + ("roi-x",)
    recording = ActivityRecording(
        recording_id=f"simulated-activity-seed{seed}",
        provenance=provenance,
        signal_kind=SignalKind.SIMULATED_RATE,
        sampling_rate_hz=10.0,
        cell_ids=roi_ids,
        traces=tuple(traces),
        epochs=tuple(epochs),
        preprocessing=(Transformation(
            "simulate_linear_rate", "fixture",
            tuple(sorted((k, str(v)) for k, v in SIMULATION_PROFILE.items())) + (("seed", str(seed)),),
            "deterministic structure/activity fixture",
        ),),
    )
    return recording, {f"roi-{neuron_id}": neuron_id for neuron_id in ids}


def fixture_annotations(specimen: Any) -> dict[str, Any]:
    """Synthetic identity annotations with assumed transmitter predictions.

    The interneuron is assigned GABA and other typed cells acetylcholine; the
    untyped cell ``h`` has no annotation. These are fixture assumptions labelled
    as synthetic, not predictions from a real classifier.
    """
    from artificial_human.connectomics.identity import (
        IdentityAnnotation,
        TransmitterPrediction,
        fixture_ontology,
    )
    from artificial_human.connectomics.models import NeuronKey
    from artificial_human.connectomics.provenance import EvidenceCategory

    ontology = fixture_ontology()
    annotations: dict[str, Any] = {}
    for neuron in tiny_synthetic_connectome(version=specimen.dataset_version)["neurons"]:
        if neuron["cell_type"] is None:
            continue
        transmitter = "gaba" if neuron["cell_type"] == "interneuron" else "acetylcholine"
        other = "acetylcholine" if transmitter == "gaba" else "gaba"
        annotations[neuron["id"]] = IdentityAnnotation(
            neuron=NeuronKey(specimen, neuron["id"]),
            cell_type=neuron["cell_type"],
            ontology=ontology,
            source="fixture-assumption",
            evidence=EvidenceCategory.SYNTHETIC,
            confidence=1.0,
            region=neuron["region"],
            transmitter=TransmitterPrediction({transmitter: 0.9, other: 0.1},
                                              model="fixture-assumption", model_version="1"),
        )
    return annotations


FIXTURE_SIGN_MAP_NAME = "fixture-cholinergic-excitatory-gabaergic-inhibitory"
