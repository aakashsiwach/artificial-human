"""10% neural activity budget controller and selective recruitment policy.

Engineering hypothesis (inspired by sparse cortical coding):
- Maintain a configurable baseline active fraction (default 10%) over a bounded
  rolling window per region and globally across the multi-region substrate.
- Selectively recruit highest-scoring units per region within that budget,
  while allowing bounded transient expansion when task error/demand spikes.
- Evaluate accuracy versus active neuron budget against dense/fixed controls.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True, slots=True)
class ActivityControllerConfig:
    target_activity: float = 0.10
    window_steps: int = 16
    min_recruited: int = 2
    max_activity: float = 0.45
    expansion_threshold: float = 0.25
    expansion_gain: float = 0.6
    decay_rate: float = 0.2

    def __post_init__(self) -> None:
        if not 0.0 < self.target_activity <= 1.0:
            raise ValueError("target_activity must be in (0, 1]")
        if self.window_steps < 1 or self.window_steps > 256:
            raise ValueError("window_steps must be in [1, 256]")
        if self.min_recruited < 1:
            raise ValueError("min_recruited must be >= 1")
        if not self.target_activity <= self.max_activity <= 1.0:
            raise ValueError("max_activity must be in [target_activity, 1.0]")
        if not 0.0 <= self.expansion_threshold <= 1.0 or self.expansion_gain < 0.0:
            raise ValueError("invalid expansion parameters")
        if not 0.0 < self.decay_rate <= 1.0:
            raise ValueError("decay_rate must be in (0, 1]")


class ActivityBudgetController:
    """Bounded rolling-window sparse recruitment and adaptive expansion controller."""

    def __init__(self, config: ActivityControllerConfig | None = None) -> None:
        self.config = config or ActivityControllerConfig()
        self._region_windows: dict[str, deque[float]] = {}
        self._global_window: deque[float] = deque(maxlen=self.config.window_steps)
        self._effective_budget: float = self.config.target_activity
        self._last_task_demand: float = 0.0
        self._expansions: int = 0
        self._steps: int = 0

    def reset(self) -> None:
        self._region_windows.clear()
        self._global_window.clear()
        self._effective_budget = self.config.target_activity
        self._last_task_demand = 0.0
        self._expansions = 0
        self._steps = 0

    @property
    def effective_budget(self) -> float:
        return round(self._effective_budget, 6)

    def update_demand(self, task_demand: float) -> float:
        """Adjust active budget temporarily when task error/demand rises."""
        if not math.isfinite(task_demand) or task_demand < 0.0:
            raise ValueError("task_demand must be finite and >= 0")
        clipped = min(1.0, task_demand)
        self._last_task_demand = clipped
        cfg = self.config
        if clipped > cfg.expansion_threshold:
            excess = clipped - cfg.expansion_threshold
            desired = min(cfg.max_activity, cfg.target_activity + cfg.expansion_gain * excess)
            if desired > self._effective_budget + 1e-6:
                self._expansions += 1
            self._effective_budget = max(self._effective_budget, desired)
        else:
            self._effective_budget = max(
                cfg.target_activity,
                self._effective_budget - cfg.decay_rate * (self._effective_budget - cfg.target_activity),
            )
        return self._effective_budget

    def select_recruitment_mask(
        self,
        region_id: str,
        scores: Sequence[float],
    ) -> tuple[bool, ...]:
        """Select top-k neurons per region within the active budget."""
        size = len(scores)
        if size == 0:
            return ()
        budget_fraction = self._effective_budget
        # Homeostatic trim: keep region activity bounded without undershooting baseline target.
        rolling = self.region_rate(region_id)
        if rolling is not None and rolling > budget_fraction * 1.35:
            budget_fraction = max(self.config.target_activity, budget_fraction * 0.85)
        k = max(self.config.min_recruited, math.ceil(size * budget_fraction))
        k = min(size, k)
        ranked = sorted(range(size), key=lambda i: (-scores[i], i))
        chosen = set(ranked[:k])
        return tuple(idx in chosen for idx in range(size))

    def record_step(self, region_fractions: dict[str, float], global_fraction: float) -> None:
        self._steps += 1
        self._global_window.append(float(global_fraction))
        for region_id, frac in region_fractions.items():
            buf = self._region_windows.get(region_id)
            if buf is None:
                buf = deque(maxlen=self.config.window_steps)
                self._region_windows[region_id] = buf
            buf.append(float(frac))

    def region_rate(self, region_id: str) -> float | None:
        buf = self._region_windows.get(region_id)
        if not buf:
            return None
        return sum(buf) / len(buf)

    def region_rates(self) -> dict[str, float]:
        return {
            rid: round(sum(buf) / len(buf), 6)
            for rid, buf in sorted(self._region_windows.items())
            if buf
        }

    def global_rate(self) -> float:
        if not self._global_window:
            return 0.0
        return round(sum(self._global_window) / len(self._global_window), 6)

    def snapshot(self) -> dict[str, Any]:
        return {
            "target_activity": self.config.target_activity,
            "effective_budget": round(self._effective_budget, 6),
            "global_rolling_activity": self.global_rate(),
            "region_rolling_activity": self.region_rates(),
            "window_steps": self.config.window_steps,
            "min_recruited": self.config.min_recruited,
            "expansions": self._expansions,
            "last_task_demand": round(self._last_task_demand, 6),
            "steps_measured": self._steps,
        }


def benchmark_accuracy_vs_activity(
    *,
    budgets: Sequence[float] = (0.05, 0.10, 0.25, 0.50, 1.00),
    trials_per_condition: int = 24,
    seed: int = 17,
) -> dict[str, Any]:
    """Compare stimulus discrimination accuracy vs firing activity across budgets."""
    from artificial_human.neural.regions import (
        MultiRegionSubstrate,
        default_sensorimotor_projections,
        default_sensorimotor_regions,
    )

    def run_policy(target_budget: float, adaptive: bool) -> dict[str, Any]:
        substrate = MultiRegionSubstrate(
            default_sensorimotor_regions(),
            projections=default_sensorimotor_projections(),
            seed=seed,
        )
        cfg = ActivityControllerConfig(
            target_activity=target_budget,
            max_activity=0.35 if adaptive else target_budget,
            expansion_gain=0.5 if adaptive else 0.0,
        )
        controller = ActivityBudgetController(cfg)
        correct = 0
        activity_sum = 0.0
        steps_total = 0

        for trial in range(trials_per_condition):
            # Alternate left vs right excitatory sensory pools with transient hard trials.
            target_class = trial % 2
            drive = [
                (
                    16.0
                    if (0 <= i < 13 if target_class == 0 else 13 <= i < 27)
                    else 0.5
                )
                for i in range(32)
            ]
            demand = 0.45 if (trial % 6 == 0) else 0.05
            motor_left = 0
            motor_right = 0
            for _ in range(6):
                step_res = substrate.step(drive, controller=controller, task_demand=demand)
                activity_sum += step_res["global_active_fraction"]
                steps_total += 1
                motor_spikes = step_res["spiked_indices"]["primary_motor"]
                motor_left += sum(1 for idx in motor_spikes if 0 <= idx < 12)
                motor_right += sum(1 for idx in motor_spikes if 12 <= idx < 24)
            # Drain 3-hop delayed buckets between trials so prior class does not leak.
            for _ in range(4):
                substrate.step([0.0] * 32, controller=controller, task_demand=0.0)
            predicted = 0 if motor_left >= motor_right else 1
            if predicted == target_class:
                correct += 1

        accuracy = correct / trials_per_condition
        mean_act = max(1e-6, activity_sum / max(1, steps_total))
        return {
            "label": "adaptive_10pct" if adaptive else f"budget_{int(round(target_budget * 100))}pct",
            "target_activity": target_budget,
            "adaptive": adaptive,
            "accuracy": round(accuracy, 4),
            "mean_activity_fraction": round(mean_act, 4),
            "accuracy_per_activity": round(accuracy / mean_act, 4),
            "expansions": controller.snapshot()["expansions"],
            "region_rates": controller.region_rates(),
        }

    runs = [run_policy(b, False) for b in budgets]
    runs.append(run_policy(0.10, True))
    return {
        "benchmark": "accuracy-vs-neural-activity-budget",
        "total_neurons": 144,
        "trials_per_condition": trials_per_condition,
        "conditions": runs,
    }
