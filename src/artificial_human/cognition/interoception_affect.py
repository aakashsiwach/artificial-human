"""Interoception & affective-like regulation: bounded homeostatic state & motivation gains.

Safety/scientific boundary: models explicit internal resource budgets, prediction strain,
valence/arousal control variables, and motivation biases inspired by affective
neuroscience. Does NOT implement or claim human feelings, sentience, or consciousness.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


def _clamp(value: float, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return low
    return min(high, max(low, float(value)))


@dataclass(frozen=True, slots=True)
class InteroceptiveState:
    """Internal simulated body/resource & physiological-proxy state."""

    energy_budget: float = 1.0  # 1.0 = full budget, 0.0 = depleted
    compute_load: float = 0.0  # 0.0 .. 1.0
    error_strain: float = 0.0  # 0.0 .. 1.0
    sensory_overload: float = 0.0  # 0.0 .. 1.0
    recovery_need: float = 0.0  # 0.0 .. 1.0

    def as_dict(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in asdict(self).items()}


@dataclass(frozen=True, slots=True)
class AffectiveState:
    """Explicit computational motivation/appraisal control signals (not conscious feelings)."""

    valence: float = 0.0  # [-1.0, +1.0]
    arousal: float = 0.25  # [0.0, 1.0]
    caution_bias: float = 0.2  # [0.0, 1.0]
    curiosity_drive: float = 0.4  # [0.0, 1.0]
    consolidation_urge: float = 0.0  # [0.0, 1.0]
    regulation_mode: str = "balanced"  # balanced | exploratory | defensive | rest_seeking

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in data.items()}


class InteroceptionAffectRegulator:
    """Connects simulated internal state and outcomes to bounded executive/learning modulation."""

    def __init__(self) -> None:
        self.interoception = InteroceptiveState()
        self.affect = AffectiveState()

    def update(
        self,
        *,
        reward: float = 0.0,
        prediction_error: float = 0.0,
        novelty: float = 0.0,
        queue_pressure: float = 0.0,
        step_cost: float = 0.005,
        resting: bool = False,
    ) -> tuple[InteroceptiveState, AffectiveState]:
        """Update interoceptive reserves and derive bounded affective-control variables."""
        cur_i = self.interoception
        if resting:
            energy = _clamp(cur_i.energy_budget + 0.08, 0.05, 1.0)
            load = _clamp(cur_i.compute_load * 0.6, 0.0, 1.0)
            strain = _clamp(cur_i.error_strain * 0.7, 0.0, 1.0)
            overload = _clamp(cur_i.sensory_overload * 0.5, 0.0, 1.0)
        else:
            energy = _clamp(cur_i.energy_budget - abs(step_cost) + max(0.0, reward) * 0.004, 0.05, 1.0)
            load = _clamp(0.7 * cur_i.compute_load + 0.3 * _clamp(queue_pressure, 0.0, 1.0), 0.0, 1.0)
            strain = _clamp(0.75 * cur_i.error_strain + 0.25 * min(1.0, abs(prediction_error)), 0.0, 1.0)
            overload = _clamp(0.6 * cur_i.sensory_overload + 0.4 * _clamp(queue_pressure, 0.0, 1.0), 0.0, 1.0)

        recovery_need = _clamp(0.45 * (1.0 - energy) + 0.35 * strain + 0.20 * overload, 0.0, 1.0)
        self.interoception = InteroceptiveState(
            energy_budget=energy,
            compute_load=load,
            error_strain=strain,
            sensory_overload=overload,
            recovery_need=recovery_need,
        )

        # Valence improves with positive reward and drops with error strain / energy depletion.
        raw_valence = 0.65 * self.affect.valence + 0.35 * _clamp(reward - 0.8 * strain - 0.3 * overload, -1.0, 1.0)
        valence = _clamp(raw_valence, -1.0, 1.0)
        arousal = _clamp(0.55 * self.affect.arousal + 0.25 * min(1.0, abs(prediction_error)) + 0.20 * min(1.0, novelty), 0.05, 1.0)
        caution = _clamp(0.5 * strain + 0.3 * recovery_need + (0.2 if valence < -0.2 else 0.0), 0.05, 1.0)
        curiosity = _clamp((1.0 - 0.5 * recovery_need) * (0.4 + 0.6 * min(1.0, novelty)), 0.05, 1.0)
        consolidation_urge = _clamp(recovery_need * 0.7 + strain * 0.3, 0.0, 1.0)

        if recovery_need >= 0.7:
            mode = "rest_seeking"
        elif caution >= 0.65:
            mode = "defensive"
        elif curiosity >= 0.6 and valence >= 0.0:
            mode = "exploratory"
        else:
            mode = "balanced"

        self.affect = AffectiveState(
            valence=valence,
            arousal=arousal,
            caution_bias=caution,
            curiosity_drive=curiosity,
            consolidation_urge=consolidation_urge,
            regulation_mode=mode,
        )
        return self.interoception, self.affect

    def learning_rate_multiplier(self) -> float:
        """Scale plasticity smoothly by energy reserve & moderate arousal."""
        reserve_factor = 0.4 + 0.6 * self.interoception.energy_budget
        stability_factor = 1.0 - 0.35 * self.interoception.sensory_overload
        return round(_clamp(reserve_factor * stability_factor, 0.2, 1.25), 4)

    def snapshot(self) -> dict[str, Any]:
        return {
            "interoception": self.interoception.as_dict(),
            "affect": self.affect.as_dict(),
            "learning_rate_multiplier": self.learning_rate_multiplier(),
            "disclaimer": "Computational homeostatic & control variables; not human feelings or consciousness.",
        }
