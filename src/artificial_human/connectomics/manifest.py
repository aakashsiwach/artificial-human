"""Manifest validation for bounded connectome extracts.

A manifest is a small JSON document describing one dataset version, one
specimen and a bounded extract of neurons and synapses. Large source data
stays in its original external store; a manifest carries only the extract and
the metadata required to trace it back.

Validation either returns a fully typed :class:`ConnectomeManifest` or raises
:class:`ManifestRejected` with every reason, so an operator can quarantine the
input instead of importing a partially valid dataset.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from artificial_human.connectomics.models import NeuronRecord, SpecimenKey, SynapseRecord
from artificial_human.connectomics.provenance import (
    EvidenceCategory,
    Provenance,
    canonical_checksum,
)

MANIFEST_VERSION = 1

# Licences under which bounded extracts may be held in process memory. CC-BY
# variants require attribution, which the manifest must carry.
DEFAULT_LICENCE_ALLOWLIST: frozenset[str] = frozenset(
    {"CC-BY-4.0", "CC-BY-SA-4.0", "CC0-1.0", "Apache-2.0", "MIT", "project-synthetic"}
)

_DATASET_FIELDS = (
    "source_url",
    "dataset",
    "dataset_version",
    "specimen_id",
    "species",
    "modality",
    "coordinate_frame",
    "coordinate_units",
    "licence",
    "attribution",
)


class ManifestRejected(ValueError):
    """The manifest must be quarantined; ``reasons`` lists every problem found."""

    def __init__(self, reasons: Iterable[str]) -> None:
        self.reasons: tuple[str, ...] = tuple(reasons)
        super().__init__("; ".join(self.reasons))


@dataclass(frozen=True, slots=True)
class ManifestLimits:
    max_neurons: int = 50_000
    max_synapses: int = 500_000

    def __post_init__(self) -> None:
        if self.max_neurons < 1 or self.max_synapses < 0:
            raise ValueError("manifest limits must be positive")


@dataclass(frozen=True, slots=True)
class ConnectomeManifest:
    provenance: Provenance
    specimen: SpecimenKey
    allowed_evidence: frozenset[EvidenceCategory]
    neurons: tuple[NeuronRecord, ...]
    synapses: tuple[SynapseRecord, ...]
    checksum: str


def payload_checksum(document: Mapping[str, Any]) -> str:
    """Checksum over the scientific content (dataset metadata, neurons, synapses)."""
    return canonical_checksum(
        {
            "dataset": document.get("dataset", {}),
            "allowed_evidence": sorted(document.get("allowed_evidence", [])),
            "neurons": document.get("neurons", []),
            "synapses": document.get("synapses", []),
        }
    )


def validate_manifest(
    document: Mapping[str, Any],
    *,
    licence_allowlist: frozenset[str] = DEFAULT_LICENCE_ALLOWLIST,
    limits: ManifestLimits | None = None,
) -> ConnectomeManifest:
    limits = limits or ManifestLimits()
    reasons: list[str] = []
    if document.get("manifest_version") != MANIFEST_VERSION:
        raise ManifestRejected([f"manifest_version must be {MANIFEST_VERSION}"])

    meta = document.get("dataset")
    if not isinstance(meta, Mapping):
        raise ManifestRejected(["dataset metadata object is required"])
    for name in _DATASET_FIELDS:
        if not str(meta.get(name, "")).strip():
            reasons.append(f"dataset.{name} is required")
    licence = str(meta.get("licence", ""))
    if licence and licence not in licence_allowlist:
        reasons.append(f"licence {licence!r} is not on the ingestion allowlist")

    raw_allowed = document.get("allowed_evidence")
    allowed: set[EvidenceCategory] = set()
    if not isinstance(raw_allowed, list) or not raw_allowed:
        reasons.append("allowed_evidence must be a non-empty list")
    else:
        for value in raw_allowed:
            try:
                allowed.add(EvidenceCategory(value))
            except ValueError:
                reasons.append(f"unknown evidence category {value!r}")

    neurons_raw = document.get("neurons", [])
    synapses_raw = document.get("synapses", [])
    if not isinstance(neurons_raw, list) or not isinstance(synapses_raw, list):
        reasons.append("neurons and synapses must be lists")
        raise ManifestRejected(reasons)
    if len(neurons_raw) > limits.max_neurons:
        reasons.append(f"extract has {len(neurons_raw)} neurons; limit is {limits.max_neurons}")
    if len(synapses_raw) > limits.max_synapses:
        reasons.append(f"extract has {len(synapses_raw)} synapses; limit is {limits.max_synapses}")

    expected_checksum = payload_checksum(document)
    declared = document.get("checksum")
    if declared is not None and declared != expected_checksum:
        reasons.append("declared checksum does not match manifest content")
    if reasons:
        raise ManifestRejected(reasons)

    acquired = meta.get("acquisition_date")
    try:
        acquisition_date = date.fromisoformat(acquired) if acquired else None
    except ValueError:
        raise ManifestRejected(["dataset.acquisition_date must be ISO-8601"]) from None
    # The dataset-level evidence is the most conservative category present.
    dataset_evidence = _dataset_evidence(allowed)
    text = {name: str(meta[name]) for name in _DATASET_FIELDS}
    provenance = Provenance(
        source_url=text["source_url"],
        dataset=text["dataset"],
        dataset_version=text["dataset_version"],
        specimen_id=text["specimen_id"],
        species=text["species"],
        modality=text["modality"],
        coordinate_frame=text["coordinate_frame"],
        coordinate_units=text["coordinate_units"],
        licence=text["licence"],
        attribution=text["attribution"],
        evidence=dataset_evidence,
        acquisition_date=acquisition_date,
        brain_region=meta.get("brain_region"),
        checksum=expected_checksum,
    )
    specimen = SpecimenKey(provenance.dataset, provenance.dataset_version, provenance.specimen_id)

    neurons: list[NeuronRecord] = []
    seen_neurons: set[str] = set()
    for index, row in enumerate(neurons_raw):
        try:
            neuron = NeuronRecord.from_mapping(specimen, dict(row))
        except (KeyError, TypeError, ValueError) as error:
            reasons.append(f"neurons[{index}]: {error}")
            continue
        if neuron.key.neuron_id in seen_neurons:
            reasons.append(f"neurons[{index}]: duplicate id {neuron.key.neuron_id!r}")
        if neuron.evidence not in allowed:
            reasons.append(
                f"neurons[{index}]: evidence {neuron.evidence} not declared in allowed_evidence"
            )
        seen_neurons.add(neuron.key.neuron_id)
        neurons.append(neuron)

    synapses: list[SynapseRecord] = []
    seen_synapses: set[str] = set()
    for index, row in enumerate(synapses_raw):
        try:
            synapse = SynapseRecord.from_mapping(specimen, dict(row))
        except (KeyError, TypeError, ValueError) as error:
            reasons.append(f"synapses[{index}]: {error}")
            continue
        if synapse.synapse_id in seen_synapses:
            reasons.append(f"synapses[{index}]: duplicate id {synapse.synapse_id!r}")
        if synapse.evidence not in allowed:
            reasons.append(
                f"synapses[{index}]: evidence {synapse.evidence} not declared in allowed_evidence"
            )
        for side, key in (("pre", synapse.pre), ("post", synapse.post)):
            if key.neuron_id not in seen_neurons:
                reasons.append(f"synapses[{index}]: {side} neuron {key.neuron_id!r} not in extract")
        seen_synapses.add(synapse.synapse_id)
        synapses.append(synapse)
    if reasons:
        raise ManifestRejected(reasons)

    return ConnectomeManifest(
        provenance=provenance,
        specimen=specimen,
        allowed_evidence=frozenset(allowed),
        neurons=tuple(neurons),
        synapses=tuple(synapses),
        checksum=expected_checksum,
    )


_CONSERVATIVE_ORDER = (
    EvidenceCategory.SYNTHETIC,
    EvidenceCategory.SIMULATED,
    EvidenceCategory.PREDICTED,
    EvidenceCategory.USER_PROVIDED,
    EvidenceCategory.OBSERVED,
    EvidenceCategory.PROOFREAD,
)


def _dataset_evidence(allowed: set[EvidenceCategory]) -> EvidenceCategory:
    for category in _CONSERVATIVE_ORDER:
        if category in allowed:
            return category
    raise ManifestRejected(["allowed_evidence must contain a known category"])
