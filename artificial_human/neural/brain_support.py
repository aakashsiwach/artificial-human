"""Bounded brain-support and arousal control abstractions.

These engineering models expose resource budgets and state regulation for
simulation. They are not biological glia, vascular physiology, or medical models.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

def _finite_unit(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return float(value)

@dataclass(frozen=True, slots=True)
class SupportState:
    energy: float
    oxygen_supply: float
    perfusion_capacity: float
    astrocyte_buffer: float
    metabolic_load: float
    resource_limited: bool

class BrainSupportController:
    """Toy resource allocator coupling network activity to finite budgets."""

    def __init__(self, *, energy: float = 1.0, oxygen_supply: float = 1.0,
                 perfusion_capacity: float = 1.0, recovery_rate: float = 0.04) -> None:
        self._energy = _finite_unit(energy, "energy")
        self._oxygen = _finite_unit(oxygen_supply, "oxygen_supply")
        self._perfusion = _finite_unit(perfusion_capacity, "perfusion_capacity")
        self.recovery_rate = _finite_unit(recovery_rate, "recovery_rate")
        self._buffer = 0.5
        self._load = 0.0

    def step(self, *, active_networks: int, sensory_load: float,
             arousal: float) -> SupportState:
        if isinstance(active_networks, bool) or not isinstance(active_networks, int) or not 0 <= active_networks <= 64:
            raise ValueError("active_networks must be in [0, 64]")
        sensory_load = _finite_unit(sensory_load, "sensory_load")
        arousal = _finite_unit(arousal, "arousal")
        demand = min(1.0, (active_networks / 16.0) * 0.35 + sensory_load * 0.4 + arousal * 0.25)
        available = min(self._oxygen, self._perfusion)
        delivered = min(demand, available)
        unmet = demand - delivered
        self._energy = min(1.0, max(0.0, self._energy + self.recovery_rate * (1.0 - demand) - demand * 0.08))
        self._oxygen = min(1.0, max(0.0, self._oxygen + self.recovery_rate * 0.5 - delivered * 0.06))
        self._perfusion = min(1.0, max(0.0, self._perfusion + self.recovery_rate * 0.4 - delivered * 0.03))
        self._buffer = min(1.0, max(0.0, self._buffer + self.recovery_rate * 0.5 - unmet * 0.1))
        self._load = demand
        return SupportState(round(self._energy, 6), round(self._oxygen, 6),
            round(self._perfusion, 6), round(self._buffer, 6), round(self._load, 6),
            self._energy < 0.2 or self._oxygen < 0.2 or self._perfusion < 0.2)

    def snapshot(self) -> dict[str, float | bool]:
        return {"energy": self._energy, "oxygen_supply": self._oxygen,
            "perfusion_capacity": self._perfusion, "astrocyte_buffer": self._buffer,
            "metabolic_load": self._load,
            "resource_limited": self._energy < 0.2 or self._oxygen < 0.2 or self._perfusion < 0.2}

    def reset(self) -> None:
        self._energy = self._oxygen = self._perfusion = 1.0
        self._buffer = 0.5
        self._load = 0.0

@dataclass(frozen=True, slots=True)
class ArousalState:
    level: float
    sleep_pressure: float
    vigilance: float
    recovery: float

class BrainstemStateController:
    """Bounded arousal/sleep-pressure state machine for scheduling experiments."""

    def __init__(self, *, initial_arousal: float = 0.6) -> None:
        self._arousal = _finite_unit(initial_arousal, "initial_arousal")
        self._sleep_pressure = 0.0

    def step(self, *, surprise: float, task_demand: float, elapsed_steps: int = 1) -> ArousalState:
        surprise = _finite_unit(surprise, "surprise")
        task_demand = _finite_unit(task_demand, "task_demand")
        if isinstance(elapsed_steps, bool) or not isinstance(elapsed_steps, int) or not 1 <= elapsed_steps <= 10000:
            raise ValueError("elapsed_steps must be in [1, 10000]")
        self._sleep_pressure = min(1.0, self._sleep_pressure + elapsed_steps * 0.0005)
        target = min(1.0, max(0.0, 0.25 + surprise * 0.35 + task_demand * 0.4 - self._sleep_pressure * 0.2))
        self._arousal = min(1.0, max(0.0, self._arousal * 0.85 + target * 0.15))
        recovery = min(1.0, self._sleep_pressure * (1.0 - task_demand))
        return ArousalState(round(self._arousal, 6), round(self._sleep_pressure, 6),
            round(self._arousal * (1.0 - self._sleep_pressure), 6), round(recovery, 6))

    def reset(self) -> None:
        self._arousal = 0.6
        self._sleep_pressure = 0.0

    def snapshot(self) -> dict[str, float]:
        return {"arousal": self._arousal, "sleep_pressure": self._sleep_pressure,
            "vigilance": self._arousal * (1.0 - self._sleep_pressure)}
