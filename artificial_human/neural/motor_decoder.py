"""Population spike decoder for 144-neuron primary_motor readout and goal navigation."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from artificial_human.neural.organism_loop import OrganismLoop


@dataclass(frozen=True, slots=True)
class MotorDecodeResult:
    """Action decoded directly from primary_motor excitatory spike balance."""

    action: int  # -1 (left), 0 (hold), +1 (right)
    left_spikes: int
    right_spikes: int
    margin: int
    confidence: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "left_spikes": self.left_spikes,
            "right_spikes": self.right_spikes,
            "margin": self.margin,
            "confidence": self.confidence,
        }


class MotorSpikeDecoder:
    """Decode left vs right primary_motor excitatory spikes into safe {-1, 0, 1} actions."""

    def __init__(self, *, half_excitatory: int = 12, min_margin: int = 1) -> None:
        if half_excitatory < 1 or min_margin < 1:
            raise ValueError("half_excitatory and min_margin must be >= 1")
        self.half_excitatory = half_excitatory
        self.min_margin = min_margin

    def decode(self, motor_spiked_indices: Sequence[int]) -> MotorDecodeResult:
        left = sum(1 for idx in motor_spiked_indices if 0 <= idx < self.half_excitatory)
        right = sum(
            1
            for idx in motor_spiked_indices
            if self.half_excitatory <= idx < self.half_excitatory * 2
        )
        diff = right - left
        margin = abs(diff)
        total = left + right
        if margin < self.min_margin or total == 0:
            return MotorDecodeResult(0, left, right, margin, 0.0)
        action = 1 if diff > 0 else -1
        return MotorDecodeResult(
            action=action,
            left_spikes=left,
            right_spikes=right,
            margin=margin,
            confidence=round(margin / total, 4),
        )


def run_unattended_goal_curriculum(
    loop: OrganismLoop,
    *,
    goal_positions: Sequence[float] = (0.6, -0.5, 0.8),
    ticks_per_goal: int = 80,
) -> dict[str, Any]:
    """Run an unattended multi-goal navigation sequence with no manual intervention."""
    from artificial_human.neural.body_environment import SimulatedBodyEnvironment
    from artificial_human.neural.organism_loop import Modality, SensoryEvent

    if ticks_per_goal < 10 or not goal_positions:
        raise ValueError("goal_positions required and ticks_per_goal >= 10")
    goals_reached = 0
    total_ticks = 0
    rewards: list[float] = []
    errors: list[float] = []
    decoded_actions: list[int] = []

    step_budget = max(80, min(500, ticks_per_goal))
    for goal in goal_positions:
        loop.environment = SimulatedBodyEnvironment(
            max_steps=step_budget,
            initial_position=-0.25 if float(goal) >= 0 else 0.25,
            goal_position=float(goal),
        )
        reached_this_goal = False
        for _ in range(ticks_per_goal):
            st = loop.environment.state
            dist = st.goal_position - st.position
            event = SensoryEvent(
                Modality.PROPRIOCEPTION,
                (st.position, dist, st.velocity),
                timestamp=loop.tick_index,
                confidence=0.95,
            )
            tick = loop.tick(event)
            total_ticks += 1
            rewards.append(float(tick["reward"]))  # type: ignore[arg-type]
            errors.append(abs(float(tick["prediction_error"])))  # type: ignore[arg-type]
            motor_decode = tick.get("multi_region_motor_decode")
            if isinstance(motor_decode, dict):
                decoded_actions.append(int(motor_decode.get("action", 0)))
            if bool(tick.get("reached_goal")):
                reached_this_goal = True
        if reached_this_goal:
            goals_reached += 1

    return {
        "goals_total": len(goal_positions),
        "goals_reached": goals_reached,
        "total_ticks": total_ticks,
        "mean_abs_prediction_error": round(sum(errors) / len(errors), 6),
        "mean_reward": round(sum(rewards) / len(rewards), 6),
        "activity_snapshot": loop.activity_controller.snapshot(),
        "decoded_action_count": len(decoded_actions),
    }
