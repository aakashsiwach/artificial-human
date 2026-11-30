"""Neural checkpointing, restoration & feedback-driven adaptation verification."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from artificial_human.learning.learning_events import LearningEvent, LearningEventLog
from artificial_human.neural.organism_loop import Modality, OrganismLoop, SensoryEvent


@dataclass(frozen=True, slots=True)
class NeuralCheckpoint:
    """Reproducible snapshot of developmental LIF weights, delays & clock state."""

    checkpoint_id: str
    created_at: str
    tick_index: int
    simulation_step: int
    prenatal_days: int
    postnatal_units: int
    synapse_weights: dict[str, float]
    total_spikes: int
    mean_abs_weight_delta: float
    stability_ok: bool
    digest: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class NeuralCheckpointManager:
    """Captures, verifies, persists (opt-in) & restores OrganismLoop neural checkpoints."""

    def __init__(
        self,
        *,
        storage_path: str | Path | None = None,
        events: LearningEventLog | None = None,
    ) -> None:
        self.storage_path = Path(storage_path) if storage_path is not None else None
        self.events = events or LearningEventLog()
        self._checkpoints: dict[str, NeuralCheckpoint] = {}

    def capture(self, loop: OrganismLoop) -> NeuralCheckpoint:
        snap = loop.neural_development.snapshot()
        sim = loop.neural_development.simulation
        weights = {
            syn_id: round(float(syn.weight), 6)
            for syn_id, syn in sim.synapses.items()
        }
        initial_map = getattr(loop.neural_development, "_initial_weights", {})
        deltas = [
            abs(weights[k] - float(initial_map.get(k, weights[k])))
            for k in weights
        ]
        mean_delta = round(sum(deltas) / len(deltas), 6) if deltas else 0.0
        stability_ok = all(math.isfinite(w) and abs(w) <= 250.0 for w in weights.values())

        canonical = json.dumps(weights, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
        cp = NeuralCheckpoint(
            checkpoint_id=f"ncp_{snap.simulation_step}_{digest[:8]}",
            created_at=datetime.now(tz=UTC).isoformat(),
            tick_index=loop.tick_index,
            simulation_step=snap.simulation_step,
            prenatal_days=snap.prenatal_days,
            postnatal_units=snap.postnatal_units,
            synapse_weights=weights,
            total_spikes=snap.total_spikes,
            mean_abs_weight_delta=mean_delta,
            stability_ok=stability_ok,
            digest=digest,
        )
        self._checkpoints[cp.checkpoint_id] = cp
        if self.storage_path is not None:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            self.storage_path.write_text(json.dumps(cp.as_dict(), indent=2), encoding="utf-8")
        return cp

    def restore(self, loop: OrganismLoop, checkpoint: NeuralCheckpoint) -> bool:
        """Restore exact synaptic weights cleanly and verify digest matches."""
        sim = loop.neural_development.simulation
        for syn_id, syn in list(sim.synapses.items()):
            if syn_id in checkpoint.synapse_weights:
                sim.synapses[syn_id] = replace(
                    syn, weight=float(checkpoint.synapse_weights[syn_id])
                )
        re_snap = self.capture(loop)
        return re_snap.digest == checkpoint.digest

    def adapt_from_feedback(
        self,
        loop: OrganismLoop,
        *,
        concept_id: str,
        correct: bool,
        ticks: int = 8,
    ) -> dict[str, Any]:
        """Translate learning feedback into bounded neural ticks & checkpoint diff."""
        before = self.capture(loop)
        signal = (0.75, 0.25, 0.85) if not correct else (0.35, 0.65, 0.55)
        for offset in range(max(1, ticks)):
            event = SensoryEvent(
                modality=Modality.INTEROCEPTION,
                values=signal,
                timestamp=loop.tick_index + offset,
                confidence=0.9,
            )
            loop.tick(event)
        after = self.capture(loop)
        max_shift = max(
            (abs(after.synapse_weights[k] - before.synapse_weights.get(k, 0.0)) for k in after.synapse_weights),
            default=0.0,
        )
        self.events.emit(
            LearningEvent(
                event_type="neural.adaptation.completed",
                subject=concept_id,
                source="neural_checkpoint_manager",
                outcome="stabilized" if after.stability_ok else "unstable",
                context={
                    "before_digest": before.digest,
                    "after_digest": after.digest,
                    "max_weight_shift": round(max_shift, 6),
                    "mean_abs_weight_delta": after.mean_abs_weight_delta,
                },
                confidence=0.95 if after.stability_ok else 0.2,
            )
        )
        return {
            "before_digest": before.digest,
            "after_digest": after.digest,
            "max_weight_shift": round(max_shift, 6),
            "stability_ok": after.stability_ok,
            "checkpoint": after.as_dict(),
        }
