"""Append-only, reviewable proofreading ledger for one specimen's graph.

Connectome proofreading combines segmentation edits (splitting or merging
supervoxels in the image volume) with graph-level corrections (re-assigning
synapse partners, correcting annotations). Large community efforts like
FlyWire (Dorkenwald et al., 2024, *Nature* 634:124, using CAVE) record every
edit with author and time so that any earlier version can be materialised.

This module follows that model at a bounded scale:

* **Graph edits** (split, merge, partner correction, synapse rejection,
  annotation correction, confidence update) are proposed, reviewed by
  someone other than the author, then applied. Disagreement marks the edit
  ``disputed`` until an independent adjudicator decides.
* Each event stores the previous value of everything it touches. Applying a
  stale edit (the state changed since proposal) is refused.
* Reversal is a new ledger entry, not deletion. It is refused when a later
  accepted edit touches the same items.
* ``snapshot(version)`` reconstructs the graph at any ledger version.
* **Segmentation edits** go to a separate log and never change the graph by
  themselves. A graph event may reference them.
* Human edits can promote observed/predicted records to ``proofread``.
  Synthetic or simulated records stay synthetic or simulated. Confidence
  updates never change review state.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from artificial_human.connectomics.graph import ConnectomeGraph, GraphFilter
from artificial_human.connectomics.identity import IdentityAnnotation
from artificial_human.connectomics.models import NeuronKey, NeuronRecord, SpecimenKey, SynapseRecord
from artificial_human.connectomics.provenance import EvidenceCategory, can_reclassify
from artificial_human.connectomics.repository import InMemoryConnectomeStore


class EditKind(StrEnum):
    SPLIT = "split"
    MERGE = "merge"
    PARTNER_CORRECTION = "partner_correction"
    SYNAPSE_REJECTION = "synapse_rejection"
    ANNOTATION_CORRECTION = "annotation_correction"
    CONFIDENCE_UPDATE = "confidence_update"


class EditStatus(StrEnum):
    PROPOSED = "proposed"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    DISPUTED = "disputed"
    REVERSED = "reversed"


class StaleEdit(RuntimeError):
    """The items an edit touches changed after it was proposed."""


@dataclass(slots=True)
class GraphState:
    neurons: dict[str, NeuronRecord]
    synapses: dict[str, SynapseRecord]
    annotations: dict[str, IdentityAnnotation]


@dataclass(frozen=True, slots=True)
class Review:
    reviewer: str
    accept: bool
    at: datetime
    role: str = "reviewer"


@dataclass(slots=True)
class EditEvent:
    event_id: str
    kind: EditKind
    actor: str
    proposed_at: datetime
    specimen: SpecimenKey
    payload: dict[str, Any]
    targets: frozenset[str]
    previous: dict[str, Any]
    reason: str
    source_coordinates: tuple[float, float, float] | None = None
    segmentation_refs: tuple[str, ...] = ()
    status: EditStatus = EditStatus.PROPOSED
    reviews: list[Review] = field(default_factory=list)
    applied_version: int | None = None
    reversed_version: int | None = None
    reversal_reason: str | None = None
    rejection_reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "kind": self.kind.value,
            "actor": self.actor,
            "proposed_at": self.proposed_at.isoformat(),
            "specimen": str(self.specimen),
            "payload": _jsonable(self.payload),
            "targets": sorted(self.targets),
            "previous": self.previous,
            "reason": self.reason,
            "source_coordinates": list(self.source_coordinates) if self.source_coordinates else None,
            "segmentation_refs": list(self.segmentation_refs),
            "status": self.status.value,
            "reviews": [
                {"reviewer": r.reviewer, "accept": r.accept, "at": r.at.isoformat(), "role": r.role}
                for r in self.reviews
            ],
            "applied_version": self.applied_version,
            "reversed_version": self.reversed_version,
            "reversal_reason": self.reversal_reason,
            "rejection_reason": self.rejection_reason,
        }


@dataclass(frozen=True, slots=True)
class SegmentationEdit:
    """Voxel/supervoxel-level edit, logged separately from graph corrections."""

    edit_id: str
    operation: str
    supervoxel_ids: tuple[str, ...]
    actor: str
    at: datetime
    reason: str
    source_coordinates: tuple[float, float, float] | None = None


def _jsonable(value: Any) -> Any:
    if isinstance(value, IdentityAnnotation):
        return value.as_dict()
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    return value


def _promote(evidence: EvidenceCategory) -> EvidenceCategory:
    return EvidenceCategory.PROOFREAD if can_reclassify(evidence, EvidenceCategory.PROOFREAD) \
        else evidence


class ProofreadingLedger:
    def __init__(
        self,
        specimen: SpecimenKey,
        neurons: Iterable[NeuronRecord],
        synapses: Iterable[SynapseRecord],
        annotations: Iterable[IdentityAnnotation] = (),
        *,
        required_reviews: int = 1,
        max_events: int = 10_000,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if required_reviews < 1 or max_events < 1:
            raise ValueError("required_reviews and max_events must be positive")
        self.specimen = specimen
        self.required_reviews = required_reviews
        self.max_events = max_events
        self._clock = clock or (lambda: datetime.now(UTC))
        base = GraphState(
            {n.key.neuron_id: n for n in neurons},
            {s.synapse_id: s for s in synapses},
            {a.neuron.neuron_id: a for a in annotations},
        )
        for record in [*base.neurons.values()]:
            if record.key.specimen != specimen:
                raise ValueError("neuron belongs to a different specimen")
        for synapse in base.synapses.values():
            if synapse.specimen != specimen:
                raise ValueError("synapse belongs to a different specimen")
        for annotation in base.annotations.values():
            if annotation.neuron.specimen != specimen:
                raise ValueError("annotation belongs to a different specimen")
        self._base = base
        self._state = copy.deepcopy(base)
        self._events: dict[str, EditEvent] = {}
        self._segmentation: list[SegmentationEdit] = []
        self._ids = itertools.count(1)
        self._seg_ids = itertools.count(1)
        self.version = 0

    @classmethod
    def from_store(
        cls,
        store: InMemoryConnectomeStore,
        specimen: SpecimenKey,
        annotations: Iterable[IdentityAnnotation] = (),
        **kwargs: Any,
    ) -> ProofreadingLedger:
        return cls(specimen, store.neurons(specimen), store.synapses(specimen), annotations,
                   **kwargs)

    # ----------------------------------------------------------- proposals
    def propose_split(self, actor: str, neuron_id: str, new_ids: tuple[str, str],
                      assignment: Mapping[str, str], reason: str, **extra: Any) -> EditEvent:
        touching = self._touching(self._state, neuron_id)
        targets = {f"n:{neuron_id}", f"n:{new_ids[0]}", f"n:{new_ids[1]}",
                   f"a:{neuron_id}", *(f"s:{s}" for s in touching)}
        return self._propose(EditKind.SPLIT, actor, reason, targets,
                             {"neuron_id": neuron_id, "new_ids": list(new_ids),
                              "assignment": dict(assignment)}, **extra)

    def propose_merge(self, actor: str, keep_id: str, absorb_id: str, reason: str,
                      **extra: Any) -> EditEvent:
        touching = self._touching(self._state, absorb_id)
        targets = {f"n:{keep_id}", f"n:{absorb_id}", f"a:{absorb_id}",
                   *(f"s:{s}" for s in touching)}
        return self._propose(EditKind.MERGE, actor, reason, targets,
                             {"keep_id": keep_id, "absorb_id": absorb_id}, **extra)

    def propose_partner_correction(self, actor: str, synapse_id: str, side: str,
                                   new_neuron_id: str, reason: str, **extra: Any) -> EditEvent:
        if side not in {"pre", "post"}:
            raise ValueError("side must be 'pre' or 'post'")
        return self._propose(EditKind.PARTNER_CORRECTION, actor, reason,
                             {f"s:{synapse_id}", f"n:{new_neuron_id}"},
                             {"synapse_id": synapse_id, "side": side,
                              "new_neuron_id": new_neuron_id}, **extra)

    def propose_synapse_rejection(self, actor: str, synapse_id: str, reason: str,
                                  **extra: Any) -> EditEvent:
        return self._propose(EditKind.SYNAPSE_REJECTION, actor, reason, {f"s:{synapse_id}"},
                             {"synapse_id": synapse_id}, **extra)

    def propose_annotation(self, actor: str, annotation: IdentityAnnotation, reason: str,
                           **extra: Any) -> EditEvent:
        neuron_id = annotation.neuron.neuron_id
        return self._propose(EditKind.ANNOTATION_CORRECTION, actor, reason,
                             {f"a:{neuron_id}", f"n:{neuron_id}"},
                             {"annotation": annotation}, **extra)

    def propose_confidence(self, actor: str, target: str, item_id: str, confidence: float,
                           reason: str, **extra: Any) -> EditEvent:
        if target not in {"neuron", "synapse"}:
            raise ValueError("target must be 'neuron' or 'synapse'")
        if not (math.isfinite(confidence) and 0.0 <= confidence <= 1.0):
            raise ValueError("confidence must be in [0, 1]")
        prefix = "n" if target == "neuron" else "s"
        return self._propose(EditKind.CONFIDENCE_UPDATE, actor, reason, {f"{prefix}:{item_id}"},
                             {"target": target, "item_id": item_id, "confidence": confidence},
                             **extra)

    def _propose(self, kind: EditKind, actor: str, reason: str, targets: set[str],
                 payload: dict[str, Any], *,
                 source_coordinates: tuple[float, float, float] | None = None,
                 segmentation_refs: tuple[str, ...] = ()) -> EditEvent:
        if not actor.strip() or not reason.strip():
            raise ValueError("an edit requires an actor and a reason")
        if len(self._events) >= self.max_events:
            raise RuntimeError("proofreading ledger is full")
        known = {e.edit_id for e in self._segmentation}
        if any(ref not in known for ref in segmentation_refs):
            raise KeyError("unknown segmentation edit reference")
        event = EditEvent(
            event_id=f"edit-{next(self._ids)}", kind=kind, actor=actor,
            proposed_at=self._clock(), specimen=self.specimen, payload=payload,
            targets=frozenset(targets), previous=self._capture(self._state, targets),
            reason=reason, source_coordinates=source_coordinates,
            segmentation_refs=segmentation_refs,
        )
        # Validate now so impossible edits never enter review.
        self._apply(copy.deepcopy(self._state), event)
        self._events[event.event_id] = event
        return event

    # -------------------------------------------------------------- review
    def review(self, event_id: str, reviewer: str, *, accept: bool) -> EditEvent:
        event = self._events[event_id]
        if event.status not in {EditStatus.PROPOSED}:
            raise ValueError(f"edit is {event.status}; it cannot be reviewed")
        if not reviewer.strip() or reviewer == event.actor:
            raise PermissionError("an edit must be reviewed by someone other than its author")
        if any(r.reviewer == reviewer for r in event.reviews):
            raise PermissionError("each reviewer may review an edit once")
        event.reviews.append(Review(reviewer, accept, self._clock()))
        decisions = {r.accept for r in event.reviews}
        if len(decisions) > 1:
            event.status = EditStatus.DISPUTED
        elif not accept:
            event.status = EditStatus.REJECTED
        elif len(event.reviews) >= self.required_reviews:
            self._commit(event)
        return event

    def adjudicate(self, event_id: str, adjudicator: str, *, accept: bool) -> EditEvent:
        event = self._events[event_id]
        if event.status is not EditStatus.DISPUTED:
            raise ValueError("only disputed edits are adjudicated")
        involved = {event.actor, *(r.reviewer for r in event.reviews)}
        if not adjudicator.strip() or adjudicator in involved:
            raise PermissionError("the adjudicator must be independent of author and reviewers")
        event.reviews.append(Review(adjudicator, accept, self._clock(), role="adjudicator"))
        if accept:
            self._commit(event)
        else:
            event.status = EditStatus.REJECTED
        return event

    def reverse(self, event_id: str, actor: str, reason: str) -> EditEvent:
        event = self._events[event_id]
        if event.status is not EditStatus.ACCEPTED or event.applied_version is None:
            raise ValueError("only accepted edits can be reversed")
        if not actor.strip() or not reason.strip():
            raise ValueError("reversal requires an actor and a reason")
        for other in self._events.values():
            if (other.status is EditStatus.ACCEPTED and other.applied_version is not None
                    and other.applied_version > event.applied_version
                    and other.targets & event.targets):
                raise ValueError(f"{other.event_id} depends on this edit; reverse it first")
        self.version += 1
        event.status = EditStatus.REVERSED
        event.reversed_version = self.version
        event.reversal_reason = f"{actor}: {reason}"
        self._state = self.snapshot(self.version)
        return event

    def _commit(self, event: EditEvent) -> None:
        if self._capture(self._state, event.targets) != event.previous:
            event.status = EditStatus.REJECTED
            event.rejection_reason = "stale: target state changed after proposal"
            raise StaleEdit(f"{event.event_id} is stale; re-propose against the current graph")
        self._apply(self._state, event)
        self.version += 1
        event.applied_version = self.version
        event.status = EditStatus.ACCEPTED

    # ----------------------------------------------------------- segmentation
    def record_segmentation_edit(self, actor: str, operation: str,
                                 supervoxel_ids: Iterable[str], reason: str,
                                 source_coordinates: tuple[float, float, float] | None = None
                                 ) -> SegmentationEdit:
        ids = tuple(supervoxel_ids)
        if operation not in {"split", "merge"} or not ids:
            raise ValueError("segmentation edits are supervoxel split/merge with ids")
        if not actor.strip() or not reason.strip():
            raise ValueError("segmentation edit requires an actor and a reason")
        edit = SegmentationEdit(f"seg-{next(self._seg_ids)}", operation, ids, actor,
                                self._clock(), reason, source_coordinates)
        self._segmentation.append(edit)
        return edit

    def segmentation_log(self) -> list[SegmentationEdit]:
        return list(self._segmentation)

    # --------------------------------------------------------------- queries
    def snapshot(self, version: int | None = None) -> GraphState:
        version = self.version if version is None else version
        if not 0 <= version <= self.version:
            raise ValueError("unknown ledger version")
        state = copy.deepcopy(self._base)
        applied = sorted(
            (e for e in self._events.values()
             if e.applied_version is not None and e.applied_version <= version
             and (e.reversed_version is None or e.reversed_version > version)),
            key=lambda e: e.applied_version or 0,
        )
        for event in applied:
            self._apply(state, event)
        return state

    def graph(self, version: int | None = None,
              graph_filter: GraphFilter | None = None) -> ConnectomeGraph:
        state = self.snapshot(version)
        return ConnectomeGraph(self.specimen, state.neurons.values(), state.synapses.values(),
                               graph_filter)

    def annotation(self, neuron_id: str, version: int | None = None) -> IdentityAnnotation | None:
        return self.snapshot(version).annotations.get(neuron_id)

    def event(self, event_id: str) -> EditEvent:
        return self._events[event_id]

    def history(self, item: str) -> list[EditEvent]:
        """Events touching ``n:<id>``, ``s:<id>`` or ``a:<id>``."""
        return [e for e in self._events.values() if item in e.targets]

    def pending(self) -> list[EditEvent]:
        return [e for e in self._events.values()
                if e.status in {EditStatus.PROPOSED, EditStatus.DISPUTED}]

    def summary(self) -> dict[str, Any]:
        statuses: dict[str, int] = {}
        for event in self._events.values():
            statuses[event.status.value] = statuses.get(event.status.value, 0) + 1
        return {
            "specimen": str(self.specimen),
            "version": self.version,
            "events": len(self._events),
            "status_counts": dict(sorted(statuses.items())),
            "segmentation_edits": len(self._segmentation),
            "required_reviews": self.required_reviews,
        }

    # ------------------------------------------------------------- internals
    @staticmethod
    def _touching(state: GraphState, neuron_id: str) -> list[str]:
        return sorted(s.synapse_id for s in state.synapses.values()
                      if neuron_id in (s.pre.neuron_id, s.post.neuron_id))

    @staticmethod
    def _capture(state: GraphState, targets: Iterable[str]) -> dict[str, Any]:
        captured: dict[str, Any] = {}
        for target in sorted(targets):
            prefix, item = target.split(":", 1)
            record: Any
            if prefix == "n":
                record = state.neurons.get(item)
            elif prefix == "s":
                record = state.synapses.get(item)
            else:
                record = state.annotations.get(item)
            captured[target] = None if record is None else record.as_dict()
        return captured

    def _key(self, neuron_id: str) -> NeuronKey:
        return NeuronKey(self.specimen, neuron_id)

    def _apply(self, state: GraphState, event: EditEvent) -> None:
        p = event.payload
        if event.kind is EditKind.SPLIT:
            source = self._need_neuron(state, p["neuron_id"])
            new_ids: list[str] = p["new_ids"]
            if len(set(new_ids)) != 2 or any(n in state.neurons for n in new_ids):
                raise ValueError("split needs two new, unused neuron ids")
            touching = set(self._touching(state, p["neuron_id"]))
            assignment: dict[str, str] = p["assignment"]
            if set(assignment) != touching or not set(assignment.values()) <= set(new_ids):
                raise ValueError("split must assign every touching synapse to a new neuron")
            for new_id in new_ids:
                state.neurons[new_id] = dataclasses.replace(
                    source, key=self._key(new_id), evidence=_promote(source.evidence))
            del state.neurons[p["neuron_id"]]
            state.annotations.pop(p["neuron_id"], None)
            for synapse_id, new_id in assignment.items():
                synapse = state.synapses[synapse_id]
                state.synapses[synapse_id] = dataclasses.replace(
                    synapse,
                    pre=self._key(new_id) if synapse.pre.neuron_id == p["neuron_id"] else synapse.pre,
                    post=self._key(new_id) if synapse.post.neuron_id == p["neuron_id"] else synapse.post,
                )
        elif event.kind is EditKind.MERGE:
            keep = self._need_neuron(state, p["keep_id"])
            self._need_neuron(state, p["absorb_id"])
            if p["keep_id"] == p["absorb_id"]:
                raise ValueError("cannot merge a neuron with itself")
            for synapse_id in self._touching(state, p["absorb_id"]):
                synapse = state.synapses[synapse_id]
                state.synapses[synapse_id] = dataclasses.replace(
                    synapse,
                    pre=keep.key if synapse.pre.neuron_id == p["absorb_id"] else synapse.pre,
                    post=keep.key if synapse.post.neuron_id == p["absorb_id"] else synapse.post,
                )
            del state.neurons[p["absorb_id"]]
            state.annotations.pop(p["absorb_id"], None)
            state.neurons[p["keep_id"]] = dataclasses.replace(keep, evidence=_promote(keep.evidence))
        elif event.kind is EditKind.PARTNER_CORRECTION:
            synapse = self._need_synapse(state, p["synapse_id"])
            new_key = self._need_neuron(state, p["new_neuron_id"]).key
            current = synapse.pre if p["side"] == "pre" else synapse.post
            if current == new_key:
                raise ValueError("partner correction does not change the partner")
            state.synapses[p["synapse_id"]] = dataclasses.replace(
                synapse,
                evidence=_promote(synapse.evidence),
                pre=new_key if p["side"] == "pre" else synapse.pre,
                post=new_key if p["side"] == "post" else synapse.post,
            )
        elif event.kind is EditKind.SYNAPSE_REJECTION:
            self._need_synapse(state, p["synapse_id"])
            del state.synapses[p["synapse_id"]]
        elif event.kind is EditKind.ANNOTATION_CORRECTION:
            annotation: IdentityAnnotation = p["annotation"]
            if annotation.neuron.specimen != self.specimen:
                raise ValueError("annotation belongs to a different specimen")
            neuron_id = annotation.neuron.neuron_id
            self._need_neuron(state, neuron_id)
            previous = state.annotations.get(neuron_id)
            expected = 1 if previous is None else previous.annotation_version + 1
            if annotation.annotation_version != expected:
                raise ValueError(f"annotation_version must be {expected}")
            state.annotations[neuron_id] = annotation
        elif event.kind is EditKind.CONFIDENCE_UPDATE:
            if p["target"] == "neuron":
                neuron = self._need_neuron(state, p["item_id"])
                state.neurons[p["item_id"]] = dataclasses.replace(
                    neuron, confidence=p["confidence"])
            else:
                synapse = self._need_synapse(state, p["item_id"])
                state.synapses[p["item_id"]] = dataclasses.replace(
                    synapse, confidence=p["confidence"])

    @staticmethod
    def _need_neuron(state: GraphState, neuron_id: str) -> NeuronRecord:
        try:
            return state.neurons[neuron_id]
        except KeyError:
            raise KeyError(f"unknown neuron {neuron_id!r}") from None

    @staticmethod
    def _need_synapse(state: GraphState, synapse_id: str) -> SynapseRecord:
        try:
            return state.synapses[synapse_id]
        except KeyError:
            raise KeyError(f"unknown synapse {synapse_id!r}") from None
