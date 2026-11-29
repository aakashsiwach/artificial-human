"""Bounded, in-process connectome store with idempotent import jobs.

The store follows the project's runtime contract: it holds bounded extracts in
process memory and opens no database. Restart clears it; the manifests (and
their checksums) are the durable, version-controllable artefact.

Imports are atomic. Records are staged, the cancellation token is checked
between chunks, and nothing becomes visible until the whole manifest commits.
Re-submitting identical content returns the original job (idempotent).
Submitting *different* content under an existing dataset version is rejected:
dataset versions are immutable, so corrected data needs a new version.
"""

from __future__ import annotations

import itertools
import threading
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from artificial_human.connectomics.manifest import (
    ConnectomeManifest,
    ManifestLimits,
    ManifestRejected,
    validate_manifest,
    DEFAULT_LICENCE_ALLOWLIST,
)
from artificial_human.connectomics.models import (
    NeuronKey,
    NeuronRecord,
    SpecimenKey,
    SynapseRecord,
)
from artificial_human.connectomics.provenance import Provenance


class JobStatus(StrEnum):
    COMPLETED = "completed"
    DUPLICATE = "duplicate"
    REJECTED = "rejected"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class ImportJob:
    job_id: str
    actor: str
    status: JobStatus
    specimen: str | None
    checksum: str | None
    neurons: int = 0
    synapses: int = 0
    reasons: tuple[str, ...] = ()
    duplicate_of: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "actor": self.actor,
            "status": self.status.value,
            "specimen": self.specimen,
            "checksum": self.checksum,
            "neurons": self.neurons,
            "synapses": self.synapses,
            "reasons": list(self.reasons),
            "duplicate_of": self.duplicate_of,
        }


@dataclass(frozen=True, slots=True)
class StoreLimits:
    max_specimens: int = 16
    max_neurons: int = 100_000
    max_synapses: int = 1_000_000
    max_audit_entries: int = 1_000
    chunk_size: int = 1_000

    def __post_init__(self) -> None:
        if min(self.max_specimens, self.max_neurons, self.max_audit_entries, self.chunk_size) < 1:
            raise ValueError("store limits must be positive")


@dataclass(slots=True)
class _SpecimenData:
    provenance: Provenance
    checksum: str
    job_id: str
    neurons: dict[str, NeuronRecord] = field(default_factory=dict)
    synapses: dict[str, SynapseRecord] = field(default_factory=dict)


class ImportCancelled(RuntimeError):
    pass


ProgressCallback = Callable[[int, int], None]


class InMemoryConnectomeStore:
    def __init__(
        self,
        *,
        limits: StoreLimits | None = None,
        manifest_limits: ManifestLimits | None = None,
        licence_allowlist: frozenset[str] = DEFAULT_LICENCE_ALLOWLIST,
    ) -> None:
        self.limits = limits or StoreLimits()
        self.manifest_limits = manifest_limits or ManifestLimits()
        self.licence_allowlist = licence_allowlist
        self._lock = threading.RLock()
        self._specimens: dict[SpecimenKey, _SpecimenData] = {}
        self._jobs: dict[str, ImportJob] = {}
        self._audit: deque[dict[str, Any]] = deque(maxlen=self.limits.max_audit_entries)
        self._job_ids = itertools.count(1)

    # ------------------------------------------------------------------ import
    def import_manifest(
        self,
        document: Mapping[str, Any],
        *,
        actor: str,
        cancel: threading.Event | None = None,
        progress: ProgressCallback | None = None,
    ) -> ImportJob:
        if not actor.strip():
            raise ValueError("import requires an actor for the audit trail")
        job_id = f"import-{next(self._job_ids)}"
        try:
            manifest = validate_manifest(
                document, licence_allowlist=self.licence_allowlist, limits=self.manifest_limits
            )
        except ManifestRejected as rejected:
            return self._finish(ImportJob(job_id, actor, JobStatus.REJECTED, None, None,
                                          reasons=rejected.reasons))
        specimen_label = str(manifest.specimen)
        with self._lock:
            existing = self._specimens.get(manifest.specimen)
            if existing is not None:
                if existing.checksum == manifest.checksum:
                    return self._finish(ImportJob(
                        job_id, actor, JobStatus.DUPLICATE, specimen_label, manifest.checksum,
                        len(existing.neurons), len(existing.synapses),
                        duplicate_of=existing.job_id,
                    ))
                return self._finish(ImportJob(
                    job_id, actor, JobStatus.REJECTED, specimen_label, manifest.checksum,
                    reasons=("dataset version already imported with different content; "
                             "publish corrected data as a new dataset_version",),
                ))
            capacity = self._capacity_problem(manifest)
            if capacity:
                return self._finish(ImportJob(job_id, actor, JobStatus.REJECTED, specimen_label,
                                              manifest.checksum, reasons=(capacity,)))
        try:
            staged = self._stage(manifest, job_id, cancel, progress)
        except ImportCancelled:
            return self._finish(ImportJob(job_id, actor, JobStatus.CANCELLED, specimen_label,
                                          manifest.checksum, reasons=("cancelled before commit",)))
        with self._lock:
            # Re-check under the lock: a concurrent import may have committed.
            if manifest.specimen in self._specimens:
                return self.import_manifest(document, actor=actor)
            capacity = self._capacity_problem(manifest)
            if capacity:
                return self._finish(ImportJob(job_id, actor, JobStatus.REJECTED, specimen_label,
                                              manifest.checksum, reasons=(capacity,)))
            self._specimens[manifest.specimen] = staged
            return self._finish(ImportJob(
                job_id, actor, JobStatus.COMPLETED, specimen_label, manifest.checksum,
                len(staged.neurons), len(staged.synapses),
            ))

    def _stage(
        self,
        manifest: ConnectomeManifest,
        job_id: str,
        cancel: threading.Event | None,
        progress: ProgressCallback | None,
    ) -> _SpecimenData:
        staged = _SpecimenData(manifest.provenance, manifest.checksum, job_id)
        records: list[NeuronRecord | SynapseRecord] = [*manifest.neurons, *manifest.synapses]
        total = len(records)
        for start in range(0, max(total, 1), self.limits.chunk_size):
            if cancel is not None and cancel.is_set():
                raise ImportCancelled
            for record in records[start:start + self.limits.chunk_size]:
                if isinstance(record, NeuronRecord):
                    staged.neurons[record.key.neuron_id] = record
                else:
                    staged.synapses[record.synapse_id] = record
            if progress is not None:
                progress(min(start + self.limits.chunk_size, total), total)
        if cancel is not None and cancel.is_set():
            raise ImportCancelled
        return staged

    def _capacity_problem(self, manifest: ConnectomeManifest) -> str | None:
        if len(self._specimens) >= self.limits.max_specimens:
            return f"store already holds {self.limits.max_specimens} specimens"
        neurons = sum(len(data.neurons) for data in self._specimens.values())
        synapses = sum(len(data.synapses) for data in self._specimens.values())
        if neurons + len(manifest.neurons) > self.limits.max_neurons:
            return "import would exceed the store neuron budget"
        if synapses + len(manifest.synapses) > self.limits.max_synapses:
            return "import would exceed the store synapse budget"
        return None

    def _finish(self, job: ImportJob) -> ImportJob:
        with self._lock:
            self._jobs[job.job_id] = job
            if len(self._jobs) > self.limits.max_audit_entries:
                self._jobs.pop(next(iter(self._jobs)))
            self._audit.append({"event": "import", **job.as_dict()})
        return job

    # ------------------------------------------------------------------ query
    def specimens(self) -> list[SpecimenKey]:
        with self._lock:
            return sorted(self._specimens)

    def provenance(self, specimen: SpecimenKey) -> Provenance:
        return self._data(specimen).provenance

    def neuron(self, key: NeuronKey) -> NeuronRecord:
        data = self._data(key.specimen)
        try:
            return data.neurons[key.neuron_id]
        except KeyError:
            raise KeyError(f"unknown neuron {key}") from None

    def neurons(self, specimen: SpecimenKey) -> list[NeuronRecord]:
        return list(self._data(specimen).neurons.values())

    def synapses(self, specimen: SpecimenKey) -> list[SynapseRecord]:
        return list(self._data(specimen).synapses.values())

    def job(self, job_id: str) -> ImportJob:
        with self._lock:
            return self._jobs[job_id]

    def audit_log(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._audit)

    def remove_specimen(self, specimen: SpecimenKey, *, actor: str, reason: str) -> None:
        if not actor.strip() or not reason.strip():
            raise ValueError("removal requires an actor and a reason")
        with self._lock:
            self._data(specimen)
            del self._specimens[specimen]
            self._audit.append({"event": "remove", "specimen": str(specimen),
                                "actor": actor, "reason": reason})

    def reset(self) -> None:
        with self._lock:
            self._specimens.clear()
            self._jobs.clear()
            self._audit.clear()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "storage": "bounded_process_memory_restart_resets_state",
                "specimens": [
                    {
                        "specimen": str(key),
                        "evidence": data.provenance.evidence.value,
                        "species": data.provenance.species,
                        "licence": data.provenance.licence,
                        "checksum": data.checksum,
                        "neurons": len(data.neurons),
                        "synapses": len(data.synapses),
                    }
                    for key, data in sorted(self._specimens.items())
                ],
                "limits": {
                    "max_specimens": self.limits.max_specimens,
                    "max_neurons": self.limits.max_neurons,
                    "max_synapses": self.limits.max_synapses,
                },
                "jobs": len(self._jobs),
            }

    def _data(self, specimen: SpecimenKey) -> _SpecimenData:
        with self._lock:
            try:
                return self._specimens[specimen]
            except KeyError:
                raise KeyError(f"unknown specimen {specimen}") from None
