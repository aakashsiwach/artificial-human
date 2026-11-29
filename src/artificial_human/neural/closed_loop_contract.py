"""Transactional closed-loop stimulation contract for LIF simulation.

Inspired by the contract semantics reported in Cortical Labs' CL API paper
("CL API: Real-Time Closed-Loop Interactions with Biological Neural Networks",
arXiv:2602.11632, February 2026): transactional batch admission, microsecond
timestamp alignment, deterministic ordering, and multi-channel synchronous
readout. Runs strictly against Artificial Human's software LIF simulator and is
not biological wetware control.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from artificial_human.neural.simulation import NeuralSimulation


@dataclass(frozen=True, slots=True)
class StimulationCommand:
    """Bounded electrical-equivalent current pulse on one simulation channel."""

    neuron_id: str
    amplitude: float
    start_step: int
    duration_steps: int = 1

    def validate(self, *, valid_neurons: set[str], max_amplitude: float) -> None:
        if self.neuron_id not in valid_neurons:
            raise ValueError(f"Unknown channel neuron_id: {self.neuron_id}")
        if not math.isfinite(self.amplitude) or not 0.0 <= self.amplitude <= max_amplitude:
            raise ValueError(f"Stimulation amplitude must be in [0, {max_amplitude}]")
        if self.start_step < 0 or self.duration_steps < 1 or self.duration_steps > 64:
            raise ValueError("start_step must be >= 0 and duration_steps in [1, 64]")


@dataclass(frozen=True, slots=True)
class ClosedLoopReadout:
    """Synchronous multi-channel response across one executed stimulation protocol."""

    ticks_executed: int
    tick_us: int
    spikes_by_channel: dict[str, tuple[int, ...]]
    first_spike_latency_us: dict[str, int | None]
    admitted_commands: int
    evidence: str = "simulated_contract"


class ClosedLoopContractEngine:
    """Enforces atomic admission and deterministic multi-channel stepping."""

    def __init__(
        self,
        simulation: NeuralSimulation,
        *,
        tick_us: int = 1_000,
        max_amplitude: float = 100.0,
    ) -> None:
        if tick_us < 10 or max_amplitude <= 0:
            raise ValueError("tick_us must be >= 10 and max_amplitude > 0")
        self.simulation = simulation
        self.tick_us = tick_us
        self.max_amplitude = max_amplitude
        self._committed_batches = 0

    def admit_and_run(
        self,
        commands: tuple[StimulationCommand, ...] | list[StimulationCommand],
        *,
        total_steps: int,
    ) -> ClosedLoopReadout:
        """Validate the entire stimulation batch transactionally before advancing ticks."""
        if total_steps < 1 or total_steps > 2_000:
            raise ValueError("total_steps must be in [1, 2000]")
        valid = set(self.simulation.neurons)
        # Transactional validation: reject the full batch on any single invalid command
        # or duplicate conflicting pulse on the same (neuron, step).
        schedule: dict[int, dict[str, float]] = {}
        first_stim_step: dict[str, int] = {}
        for cmd in commands:
            cmd.validate(valid_neurons=valid, max_amplitude=self.max_amplitude)
            if cmd.start_step + cmd.duration_steps > total_steps:
                raise ValueError("Stimulation command exceeds total_steps window")
            prev = first_stim_step.get(cmd.neuron_id)
            if prev is None or cmd.start_step < prev:
                first_stim_step[cmd.neuron_id] = cmd.start_step
            for step in range(cmd.start_step, cmd.start_step + cmd.duration_steps):
                bucket = schedule.setdefault(step, {})
                if cmd.neuron_id in bucket:
                    raise ValueError(
                        f"Overlapping stimulation command for {cmd.neuron_id} at step {step}"
                    )
                bucket[cmd.neuron_id] = cmd.amplitude

        spikes_by_channel: dict[str, list[int]] = {n: [] for n in sorted(valid)}
        for offset in range(total_steps):
            drive = schedule.get(offset)
            result = self.simulation.step(drive)
            for neuron_id in sorted(result.spikes):
                spikes_by_channel[neuron_id].append(offset)

        self._committed_batches += 1
        latencies: dict[str, int | None] = {}
        for neuron_id, stim_step in first_stim_step.items():
            post = [s for s in spikes_by_channel[neuron_id] if s >= stim_step]
            latencies[neuron_id] = (post[0] - stim_step) * self.tick_us if post else None
        for neuron_id in sorted(valid):
            if neuron_id not in latencies:
                spikes = spikes_by_channel[neuron_id]
                latencies[neuron_id] = (spikes[0] * self.tick_us) if spikes else None

        return ClosedLoopReadout(
            ticks_executed=total_steps,
            tick_us=self.tick_us,
            spikes_by_channel={k: tuple(v) for k, v in spikes_by_channel.items()},
            first_spike_latency_us=latencies,
            admitted_commands=len(commands),
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "tick_us": self.tick_us,
            "max_amplitude": self.max_amplitude,
            "committed_batches": self._committed_batches,
            "simulation_step": self.simulation.step_index,
            "evidence": "simulated_contract",
        }
