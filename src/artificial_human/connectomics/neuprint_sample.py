"""Small, provenance-preserving MaleCNS sample adapter.

This adapter fetches one explicitly selected neuron and a bounded set of its
synapse-level connections from the official neuPrint "male-cns:v1.0" release.
The source dataset is CC-BY-4.0. No bulk download is performed and no token is
embedded in the repository. Install neuprint-python and supply a neuPrint
token through the caller's environment before invoking the optional script.

Synapse IDs below are local deterministic row identifiers, not source IDs.
Coordinates retain the presynaptic site in the source's 8 nm voxel coordinate
frame. Evidence distinguishes proofread neuron identity from observed synapse
site detections.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from artificial_human.connectomics.manifest import MANIFEST_VERSION, payload_checksum

MALE_CNS_DATASET = "male-cns:v1.0"
MALE_CNS_SOURCE = "https://male-cns.janelia.org/download/"
MALE_CNS_LICENCE = "CC-BY-4.0"
MALE_CNS_ATTRIBUTION = (
    "FlyEM Project Team, HHMI Janelia; Cambridge Connectomics Group; Google Research, "
    "Male CNS connectome v1.0"
)


def _records(frame: Any) -> list[dict[str, Any]]:
    if hasattr(frame, "to_dict"):
        return list(frame.to_dict("records"))
    if isinstance(frame, list | tuple):
        return [dict(item) for item in frame]
    raise TypeError("neuPrint query results must be a dataframe or sequence of mappings")


def build_malecns_sample_manifest(
    *,
    client: Any,
    root_id: int,
    max_synapses: int = 512,
    fetch_neurons_fn: Callable[..., Any] | None = None,
    fetch_synapse_connections_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Fetch a bounded one-neuron sample and return a validated manifest.

    Query functions are injectable so the adapter can be tested without network
    access or neuprint-python. The caller must provide an authenticated client.
    """
    if isinstance(root_id, bool) or not isinstance(root_id, int) or root_id < 1:
        raise ValueError("root_id must be a positive integer")
    if isinstance(max_synapses, bool) or not isinstance(max_synapses, int) or not 1 <= max_synapses <= 10_000:
        raise ValueError("max_synapses must be an integer in [1, 10000]")
    if fetch_neurons_fn is None or fetch_synapse_connections_fn is None:
        try:
            from neuprint import NeuronCriteria, fetch_neurons, fetch_synapse_connections  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "install the optional neuprint-python package to import MaleCNS data"
            ) from exc
        fetch_neurons_fn = fetch_neurons
        fetch_synapse_connections_fn = fetch_synapse_connections
        root_criteria: Any = NeuronCriteria(bodyId=root_id)
    else:
        root_criteria = {"bodyId": root_id}

    synapse_frame = fetch_synapse_connections_fn(
        source_criteria=root_criteria,
        client=client,
        min_total_weight=1,
    )
    synapses = _records(synapse_frame)
    if not synapses:
        raise ValueError(f"MaleCNS neuron {root_id} returned no synapse-level connections")
    if len(synapses) > max_synapses:
        synapses = synapses[:max_synapses]

    body_ids = {root_id}
    for row in synapses:
        body_ids.add(int(row["bodyId_pre"]))
        body_ids.add(int(row["bodyId_post"]))
    neuron_criteria = root_criteria if len(body_ids) == 1 else _neuron_criteria(body_ids)
    neuron_result = fetch_neurons_fn(
        neuron_criteria,
        client=client,
        omit_rois=True,
    )
    neuron_frame = neuron_result[0] if isinstance(neuron_result, tuple) else neuron_result
    neuron_rows = _records(neuron_frame)
    by_id = {int(row["bodyId"]): row for row in neuron_rows}
    missing = sorted(body_ids - set(by_id))
    if missing:
        raise ValueError(f"neuPrint did not return metadata for connected bodies: {missing[:8]}")

    neurons = []
    for body_id in sorted(body_ids):
        row = by_id[body_id]
        neurons.append({
            "id": str(body_id),
            "evidence": "proofread",
            "confidence": 1.0,
            "region": None,
            "cell_type": row.get("type"),
        })

    contact_records = []
    for index, row in enumerate(synapses):
        pre, post = str(int(row["bodyId_pre"])), str(int(row["bodyId_post"]))
        raw_position = (row.get("x_pre"), row.get("y_pre"), row.get("z_pre"))
        position: list[float] | None
        if raw_position[0] is not None and raw_position[1] is not None and raw_position[2] is not None:
            position = [
                float(raw_position[0]), float(raw_position[1]), float(raw_position[2])
            ]
        else:
            position = None
        confidence = min(
            float(row.get("confidence_pre", 1.0)),
            float(row.get("confidence_post", 1.0)),
        )
        contact_records.append({
            "id": f"malecns-{root_id}-contact-{index:05d}",
            "pre": pre,
            "post": post,
            "evidence": "observed",
            "confidence": confidence,
            "position": position,
            "region": row.get("roi"),
        })

    document: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "dataset": {
            "source_url": MALE_CNS_SOURCE,
            "dataset": "male-cns",
            "dataset_version": "v1.0",
            "specimen_id": "male-cns-v1.0",
            "species": "Drosophila melanogaster",
            "modality": "electron_microscopy_connectome",
            "coordinate_frame": "MaleCNS v1.0 EM voxel coordinates",
            "coordinate_units": "8 nm voxel",
            "licence": MALE_CNS_LICENCE,
            "attribution": MALE_CNS_ATTRIBUTION,
            "brain_region": "single-neuron bounded connectivity sample",
        },
        "allowed_evidence": ["observed", "proofread"],
        "neurons": neurons,
        "synapses": contact_records,
    }
    document["checksum"] = payload_checksum(document)

    from artificial_human.connectomics.manifest import validate_manifest
    validate_manifest(document)
    return document


def _neuron_criteria(body_ids: set[int]) -> Any:
    try:
        from neuprint import NeuronCriteria
    except ImportError:
        return {"bodyId": sorted(body_ids)}
    return NeuronCriteria(bodyId=sorted(body_ids))
