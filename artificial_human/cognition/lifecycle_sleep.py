"""Active-Rest-Sleep cognitive lifecycle: prioritized replay, forgetting & contradiction checks.

Inspired by Google Research's October 2026 Sleep Framework and complementary learning
systems: separates online active acquisition from offline rest and sleep consolidation,
detecting contradictory episodes before stabilizing semantic prototypes.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from enum import StrEnum
import math
from typing import Any


class OrganismPhase(StrEnum):
    ACTIVE = "active"
    REST = "rest"
    SLEEP = "sleep"


@dataclass(slots=True)
class ReplayEpisode:
    """Single bounded experience eligible for prioritization, decay, or consolidation."""

    episode_id: str
    cue_key: str
    value: str
    reward: float
    surprise: float
    age_steps: int = 0
    replays: int = 0
    importance: float = 0.0
    forgetting_score: float = 0.0
    consolidated: bool = False


@dataclass(frozen=True, slots=True)
class ContradictionAlert:
    cue_key: str
    episode_a_id: str
    value_a: str
    episode_b_id: str
    value_b: str
    resolution: str  # held_for_review


@dataclass(frozen=True, slots=True)
class ConsolidationReport:
    phase_executed: str
    replayed_count: int
    consolidated_keys: tuple[str, ...]
    forgotten_count: int
    contradictions: tuple[ContradictionAlert, ...]
    retention_before: float
    retention_after: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "phase_executed": self.phase_executed,
            "replayed_count": self.replayed_count,
            "consolidated_keys": list(self.consolidated_keys),
            "forgotten_count": self.forgotten_count,
            "contradictions": [asdict(c) for c in self.contradictions],
            "retention_before": self.retention_before,
            "retention_after": self.retention_after,
        }


class LifecycleConsolidationEngine:
    """Separates ACTIVE, REST, and SLEEP phases with importance replay & forgetting decay."""

    def __init__(self, *, max_episodes: int = 512, forget_threshold: float = 0.72) -> None:
        self.phase: OrganismPhase = OrganismPhase.ACTIVE
        self.max_episodes = max(16, max_episodes)
        self.forget_threshold = forget_threshold
        self._episodes: deque[ReplayEpisode] = deque(maxlen=self.max_episodes)
        self._fast_memory: dict[str, str] = {}
        self._consolidated_semantic: dict[str, str] = {}
        self._phase_transitions: int = 0
        self._counter = 0

    def transition(self, next_phase: OrganismPhase) -> OrganismPhase:
        if next_phase != self.phase:
            self.phase = next_phase
            self._phase_transitions += 1
        return self.phase

    def record_experience(
        self,
        *,
        cue_key: str,
        value: str,
        reward: float = 0.0,
        surprise: float = 0.3,
    ) -> ReplayEpisode:
        self._counter += 1
        for ep in self._episodes:
            ep.age_steps += 1
            self._update_scores(ep)
        ep = ReplayEpisode(
            episode_id=f"ep-{self._counter:06d}",
            cue_key=cue_key.strip(),
            value=value.strip(),
            reward=float(reward),
            surprise=max(0.0, min(1.0, float(surprise))),
        )
        self._update_scores(ep)
        self._episodes.append(ep)
        self._fast_memory[ep.cue_key] = ep.value
        return ep

    @staticmethod
    def _update_scores(ep: ReplayEpisode) -> None:
        base_importance = min(1.0, 0.55 * ep.surprise + 0.35 * min(1.0, abs(ep.reward)) + 0.1 * min(3, ep.replays))
        ep.importance = round(base_importance, 4)
        decay = 1.0 - math.exp(-0.14 * ep.age_steps / (1.0 + 0.8 * ep.replays + base_importance))
        ep.forgetting_score = round(min(1.0, max(0.0, decay * (1.0 - 0.5 * base_importance))), 4)

    def detect_contradictions(self) -> tuple[ContradictionAlert, ...]:
        """Flag cues with conflicting un-consolidated episodic values before semantic consolidation."""
        by_key: dict[str, list[ReplayEpisode]] = {}
        for ep in self._episodes:
            by_key.setdefault(ep.cue_key, []).append(ep)
        alerts: list[ContradictionAlert] = []
        for cue, group in sorted(by_key.items()):
            distinct_vals = {g.value: g for g in group}
            if len(distinct_vals) >= 2:
                items = list(distinct_vals.values())
                alerts.append(
                    ContradictionAlert(
                        cue_key=cue,
                        episode_a_id=items[0].episode_id,
                        value_a=items[0].value,
                        episode_b_id=items[-1].episode_id,
                        value_b=items[-1].value,
                        resolution="held_for_review",
                    )
                )
        return tuple(alerts)

    def recall_rate(self, targets: dict[str, str], *, use_consolidated: bool) -> float:
        """Measure accuracy against held-out associative pairs using fast vs consolidated memory."""
        if not targets:
            return 0.0
        hits = 0
        for cue, expected in targets.items():
            ans = (
                self._consolidated_semantic.get(cue)
                if use_consolidated
                else None
            ) or self._fast_memory.get(cue)
            if ans == expected:
                hits += 1
        return round(hits / len(targets), 4)

    def run_sleep_consolidation(
        self,
        *,
        verification_targets: dict[str, str] | None = None,
        simulate_fast_interference: dict[str, str] | None = None,
    ) -> ConsolidationReport:
        """Execute REST -> SLEEP cycle: replay top episodes, guard contradictions & measure retention."""
        self.transition(OrganismPhase.REST)
        contradictions = self.detect_contradictions()
        conflicted_keys = {c.cue_key for c in contradictions}

        if simulate_fast_interference:
            for k, noisy_val in simulate_fast_interference.items():
                self._fast_memory[k] = noisy_val

        retention_before = (
            self.recall_rate(verification_targets, use_consolidated=False)
            if verification_targets
            else 0.0
        )

        self.transition(OrganismPhase.SLEEP)
        ranked = sorted(self._episodes, key=lambda e: (-e.importance, e.forgetting_score))
        replayed = 0
        consolidated_keys: list[str] = []
        for ep in ranked[:16]:
            if ep.cue_key in conflicted_keys:
                continue
            ep.replays += 1
            ep.age_steps = max(0, ep.age_steps - 2)
            self._update_scores(ep)
            ep.consolidated = True
            self._consolidated_semantic[ep.cue_key] = ep.value
            if ep.cue_key not in consolidated_keys:
                consolidated_keys.append(ep.cue_key)
            replayed += 1

        # Prune weak high-forgetting unconsolidated traces.
        kept: list[ReplayEpisode] = []
        forgotten = 0
        for ep in self._episodes:
            if not ep.consolidated and ep.forgetting_score >= self.forget_threshold:
                forgotten += 1
                self._fast_memory.pop(ep.cue_key, None)
            else:
                kept.append(ep)
        self._episodes.clear()
        self._episodes.extend(kept)

        retention_after = (
            self.recall_rate(verification_targets, use_consolidated=True)
            if verification_targets
            else 0.0
        )
        self.transition(OrganismPhase.ACTIVE)
        return ConsolidationReport(
            phase_executed="rest->sleep->active",
            replayed_count=replayed,
            consolidated_keys=tuple(consolidated_keys),
            forgotten_count=forgotten,
            contradictions=contradictions,
            retention_before=retention_before,
            retention_after=retention_after,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "buffered_episodes": len(self._episodes),
            "consolidated_semantic_keys": len(self._consolidated_semantic),
            "phase_transitions": self._phase_transitions,
            "contradiction_count": len(self.detect_contradictions()),
        }
