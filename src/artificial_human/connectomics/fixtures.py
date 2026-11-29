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
