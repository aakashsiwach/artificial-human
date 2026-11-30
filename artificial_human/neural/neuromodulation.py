"""Bounded global modulation signals for learning and control.

These are computational control variables inspired by distributed modulation;
they are not neurotransmitter concentrations or biological neuromodulator models.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

@dataclass(frozen=True, slots=True)
class ModulatoryState:
    reward_prediction_error: float = 0.0
    surprise: float = 0.0
    uncertainty: float = 0.0
    salience: float = 0.0
    learning_gate: float = 0.5
    attention_gain: float = 0.5
    exploration_drive: float = 0.0
    consolidation_bias: float = 1.0

class ModulatoryController:
    """Smooth noisy event signals into bounded, inspectable global control gains."""

    def __init__(self, *, smoothing: float = 0.2) -> None:
        if not math.isfinite(smoothing) or not 0.0 < smoothing <= 1.0:
            raise ValueError("smoothing must be finite and in (0, 1]")
        self.smoothing = smoothing
        self._state = ModulatoryState()

    @staticmethod
    def _bounded(value: float, low: float, high: float, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return min(high, max(low, float(value)))

    def update(
        self,
        *,
        reward_prediction_error: float,
        surprise: float,
        uncertainty: float,
        salience: float,
    ) -> ModulatoryState:
        rpe = self._bounded(reward_prediction_error, -1.0, 1.0, "reward_prediction_error")
        surprise = self._bounded(surprise, 0.0, 1.0, "surprise")
        uncertainty = self._bounded(uncertainty, 0.0, 1.0, "uncertainty")
        salience = self._bounded(salience, 0.0, 1.0, "salience")
        alpha = self.smoothing
        prior = self._state
        rpe = prior.reward_prediction_error + alpha * (rpe - prior.reward_prediction_error)
        surprise = prior.surprise + alpha * (surprise - prior.surprise)
        uncertainty = prior.uncertainty + alpha * (uncertainty - prior.uncertainty)
        salience = prior.salience + alpha * (salience - prior.salience)
        self._state = ModulatoryState(
            reward_prediction_error=round(rpe, 6),
            surprise=round(surprise, 6),
            uncertainty=round(uncertainty, 6),
            salience=round(salience, 6),
            learning_gate=round(self._bounded(0.5 + 0.5 * rpe, 0.1, 1.0, "learning_gate"), 6),
            attention_gain=round(self._bounded(0.5 + 0.5 * surprise + 0.25 * salience, 0.25, 1.5, "attention_gain"), 6),
            exploration_drive=round(self._bounded(0.6 * uncertainty + 0.4 * surprise, 0.0, 1.0, "exploration_drive"), 6),
            consolidation_bias=round(self._bounded(1.0 - 0.5 * abs(rpe), 0.1, 1.0, "consolidation_bias"), 6),
        )
        return self._state

    def snapshot(self) -> dict[str, float]:
        return {
            "reward_prediction_error": self._state.reward_prediction_error,
            "surprise": self._state.surprise,
            "uncertainty": self._state.uncertainty,
            "salience": self._state.salience,
            "learning_gate": self._state.learning_gate,
            "attention_gain": self._state.attention_gain,
            "exploration_drive": self._state.exploration_drive,
            "consolidation_bias": self._state.consolidation_bias,
        }

    def reset(self) -> None:
        self._state = ModulatoryState()
