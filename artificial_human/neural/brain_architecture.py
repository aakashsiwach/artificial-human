"""Research-informed, bounded coordination layer for the artificial brain.

This layer names large-scale functional networks and records which existing
computational subsystems participate in an event. It does not simulate the
biological structures named here, infer subjective states, or claim a complete
human-brain implementation.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from threading import RLock
from typing import Final

from artificial_human.anatomy import ALL_STRUCTURES, validate_atlas

@dataclass(frozen=True, slots=True)
class NetworkDefinition:
    """A functional-network hypothesis linked to atlas identifiers."""

    id: str
    label: str
    structure_ids: tuple[str, ...]
    computational_role: str
    implementation: str
    evidence_note: str = "distributed network; localization is approximate"

@dataclass(frozen=True, slots=True)
class NetworkActivation:
    network_id: str
    strength: float
    reason: str

@dataclass(frozen=True, slots=True)
class BrainEvent:
    """Metadata-only event envelope; raw media and unbounded payloads are excluded."""

    modality: str
    timestamp: int
    confidence: float
    feature_count: int

    def __post_init__(self) -> None:
        if not self.modality.strip():
            raise ValueError("modality is required")
        if isinstance(self.timestamp, bool) or not isinstance(self.timestamp, int) or self.timestamp < 0:
            raise ValueError("timestamp must be a non-negative integer")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if isinstance(self.feature_count, bool) or not 1 <= self.feature_count <= 64:
            raise ValueError("feature_count must be in [1, 64]")

@dataclass(frozen=True, slots=True)
class NetworkMessage:
    """A bounded metadata message between computational network adapters."""

    source_network: str
    target_network: str
    timestamp: int
    confidence: float
    emitted_sequence: int
    delivery_sequence: int

@dataclass(frozen=True, slots=True)
class BrainCycle:
    sequence: int
    timestamp: int
    modality: str
    activations: tuple[NetworkActivation, ...]
    messages: tuple[NetworkMessage, ...]
    delivered_messages: tuple[NetworkMessage, ...]
    uncertainty: float

# The atlas records anatomy; these are explicitly computational correspondences.
_NETWORKS: Final[tuple[NetworkDefinition, ...]] = (
    NetworkDefinition("sensory_visual", "Visual processing", ("lateral_geniculate_nucleus", "primary_visual_cortex", "visual_association_cortex"), "visual feature routing", "sensory encoders and local media adapters"),
    NetworkDefinition("sensory_auditory", "Auditory processing", ("medial_geniculate_nucleus", "primary_auditory_cortex", "superior_temporal_gyrus"), "auditory feature routing", "sensory encoders; semantic speech understanding remains unimplemented"),
    NetworkDefinition("thalamocortical", "Thalamocortical coordination", ("thalamus", "cortex"), "modality routing and recurrent integration", "population encoder and recurrent LIF substrate"),
    NetworkDefinition("attention_control", "Attention and salience", ("cingulate_gyrus", "frontal_eye_fields", "posterior_parietal_cortex"), "competition and priority selection", "AttentionSystem"),
    NetworkDefinition("executive_working_memory", "Executive and working memory", ("prefrontal_cortex", "dorsolateral_prefrontal_cortex", "ventromedial_prefrontal_cortex"), "goal maintenance and bounded active context", "WorkingMemory and cognitive planner"),
    NetworkDefinition("hippocampal_memory", "Medial temporal memory", ("hippocampal_formation", "dentate_gyrus", "cornu_ammonis", "entorhinal_cortex", "subiculum"), "episodic binding and retrieval", "episodic stores and replay proposals"),
    NetworkDefinition("basal_ganglia_action", "Cortico-basal-ganglia action loop", ("basal_ganglia", "caudate", "putamen", "globus_pallidus", "subthalamic_nucleus", "substantia_nigra"), "action valuation and selection", "bounded ActionSelectionCircuit"),
    NetworkDefinition("cerebellar_prediction", "Cerebellar prediction and calibration", ("cerebellum", "pontine_nuclei", "deep_cerebellar_nuclei"), "forward prediction and error correction", "adaptive forward controller"),
    NetworkDefinition("brainstem_arousal", "Brainstem and arousal regulation", ("midbrain", "pons", "medulla", "hypothalamus"), "state and resource regulation", "runtime resource governor; not a neural arousal circuit"),
    NetworkDefinition("affective_valuation", "Affective and motivational valuation", ("amygdala", "basolateral_amygdala", "central_amygdala", "hypothalamus", "cingulate_gyrus"), "salience and reward modulation", "bounded reward and salience signals; no emotion inference"),
    NetworkDefinition("language_social", "Language and social cognition", ("broca_region", "wernicke_region", "superior_temporal_gyrus", "angular_gyrus"), "symbolic communication and social context", "optional language provider; not a brain model"),
    NetworkDefinition("autonomic_interoceptive", "Autonomic and interoceptive regulation", ("hypothalamus", "medulla", "pons"), "internal-state signal integration", "interoceptive event channel; no physiological control"),
    NetworkDefinition("sleep_consolidation", "Sleep and systems consolidation", ("hippocampal_formation", "cortex"), "replay and memory transformation proposals", "SleepSystem and episodic replay"),
)

_NETWORK_EDGES: Final[tuple[tuple[str, str], ...]] = (
    ("sensory_visual", "thalamocortical"),
    ("sensory_auditory", "thalamocortical"),
    ("thalamocortical", "attention_control"),
    ("attention_control", "executive_working_memory"),
    ("executive_working_memory", "hippocampal_memory"),
    ("attention_control", "language_social"),
    ("thalamocortical", "cerebellar_prediction"),
    ("cerebellar_prediction", "basal_ganglia_action"),
    ("autonomic_interoceptive", "affective_valuation"),
    ("brainstem_arousal", "executive_working_memory"),
    ("hippocampal_memory", "sleep_consolidation"),
)

_MODALITY_NETWORKS: Final[dict[str, tuple[str, ...]]] = {
    "vision": ("sensory_visual", "thalamocortical", "attention_control", "executive_working_memory"),
    "audition": ("sensory_auditory", "thalamocortical", "attention_control", "language_social"),
    "touch": ("thalamocortical", "attention_control", "executive_working_memory"),
    "proprioception": ("thalamocortical", "cerebellar_prediction", "basal_ganglia_action"),
    "interoception": ("autonomic_interoceptive", "brainstem_arousal", "affective_valuation"),
    "memory": ("hippocampal_memory", "executive_working_memory"),
    "sleep": ("sleep_consolidation", "hippocampal_memory"),
    "language": ("language_social", "executive_working_memory", "hippocampal_memory"),
}

class BrainArchitecture:
    """Bounded coordinator for the current computational brain subsystems."""

    def __init__(self, *, activity_capacity: int = 512) -> None:
        if isinstance(activity_capacity, bool) or not isinstance(activity_capacity, int) or activity_capacity < 1:
            raise ValueError("activity_capacity must be a positive integer")
        atlas_ids = {item.id for item in ALL_STRUCTURES}
        self.atlas_errors = validate_atlas()
        self.networks = tuple(
            network for network in _NETWORKS
            if all(identifier in atlas_ids for identifier in network.structure_ids)
        )
        self.missing_atlas_links = {
            network.id: tuple(identifier for identifier in network.structure_ids if identifier not in atlas_ids)
            for network in _NETWORKS
            if any(identifier not in atlas_ids for identifier in network.structure_ids)
        }
        self._by_id = {network.id: network for network in self.networks}
        self._activity: deque[BrainCycle] = deque(maxlen=activity_capacity)
        self._messages: deque[NetworkMessage] = deque(maxlen=activity_capacity * 8)
        self._pending_messages: deque[NetworkMessage] = deque(maxlen=activity_capacity * 8)
        self._dropped_messages = 0
        self._counts: Counter[str] = Counter()
        self._sequence = 0
        self._lock = RLock()

    def process(self, event: BrainEvent) -> BrainCycle:
        """Route event metadata into candidate networks and record bounded activity."""
        selected = _MODALITY_NETWORKS.get(event.modality.casefold(), ("attention_control",))
        activations = tuple(
            NetworkActivation(
                network_id=network_id,
                strength=round(event.confidence * (1.0 if index == 0 else 0.7), 6),
                reason=f"{event.modality} event routed by declared modality pathway",
            )
            for index, network_id in enumerate(selected)
            if network_id in self._by_id
        )
        if not activations:
            raise RuntimeError(f"no registered networks available for modality {event.modality!r}")
        active_ids = {item.network_id for item in activations}
        with self._lock:
            self._sequence += 1
            delivered = tuple(
                item for item in self._pending_messages
                if item.delivery_sequence <= self._sequence
            )
            if delivered:
                delivered_ids = {id(item) for item in delivered}
                self._pending_messages = deque(
                    (item for item in self._pending_messages if id(item) not in delivered_ids),
                    maxlen=self._pending_messages.maxlen,
                )
            messages = tuple(
                NetworkMessage(
                    source_network=source,
                    target_network=target,
                    timestamp=event.timestamp,
                    confidence=round(
                        min(
                            next(item.strength for item in activations if item.network_id == source),
                            next(item.strength for item in activations if item.network_id == target),
                        ),
                        6,
                    ),
                    emitted_sequence=self._sequence,
                    delivery_sequence=self._sequence + 1,
                )
                for source, target in _NETWORK_EDGES
                if source in active_ids and target in active_ids
            )
            for message in messages:
                if len(self._pending_messages) == self._pending_messages.maxlen:
                    self._pending_messages.popleft()
                    self._dropped_messages += 1
                self._pending_messages.append(message)
            cycle = BrainCycle(
                sequence=self._sequence,
                timestamp=event.timestamp,
                modality=event.modality,
                activations=activations,
                messages=messages,
                delivered_messages=delivered,
                uncertainty=round(1.0 - event.confidence, 6),
            )
            self._activity.append(cycle)
            self._messages.extend(messages)
            self._counts[event.modality.casefold()] += 1
            return cycle

    def reset(self) -> None:
        """Clear bounded activity telemetry without changing network definitions."""
        with self._lock:
            self._activity.clear()
            self._messages.clear()
            self._pending_messages.clear()
            self._dropped_messages = 0
            self._counts.clear()
            self._sequence = 0

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            recent = self._activity[-1] if self._activity else None
            return {
                "status": "research_prototype",
                "biological_equivalence": False,
                "atlas_structures": len(ALL_STRUCTURES),
                "atlas_validation_errors": list(self.atlas_errors),
                "registered_networks": [
                    {
                        "id": item.id,
                        "label": item.label,
                        "structure_ids": list(item.structure_ids),
                        "computational_role": item.computational_role,
                        "implementation": item.implementation,
                    }
                    for item in self.networks
                ],
                "missing_atlas_links": {
                    key: list(value) for key, value in self.missing_atlas_links.items()
                },
                "activity_capacity": self._activity.maxlen,
                "activity_retained": len(self._activity),
                "message_capacity": self._messages.maxlen,
                "messages_retained": len(self._messages),
                "pending_messages": len(self._pending_messages),
                "dropped_messages": self._dropped_messages,
                "event_counts_by_modality": dict(self._counts),
                "last_cycle": None if recent is None else {
                    "sequence": recent.sequence,
                    "timestamp": recent.timestamp,
                    "modality": recent.modality,
                    "uncertainty": recent.uncertainty,
                    "activations": [
                        {"network_id": item.network_id, "strength": item.strength, "reason": item.reason}
                        for item in recent.activations
                    ],
                    "messages": [
                        {
                            "source_network": item.source_network,
                            "target_network": item.target_network,
                            "timestamp": item.timestamp,
                            "confidence": item.confidence,
                            "emitted_sequence": item.emitted_sequence,
                            "delivery_sequence": item.delivery_sequence,
                        }
                        for item in recent.messages
                    ],
                    "delivered_messages": [
                        {
                            "source_network": item.source_network,
                            "target_network": item.target_network,
                            "emitted_sequence": item.emitted_sequence,
                            "delivery_sequence": item.delivery_sequence,
                        }
                        for item in recent.delivered_messages
                    ],
                },
                "limitations": [
                    "network activations are routing metadata, not simulated neural activity",
                    "anatomical labels are approximate computational correspondences",
                    "whole-human-brain connectome and validated large-scale dynamics are not implemented",
                    "glial, vascular, metabolic and neuromodulatory biology remain incomplete",
                ],
            }
