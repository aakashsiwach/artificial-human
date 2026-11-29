"""Bounded recurrent thalamocortical/cortical LIF subnetwork.

This is a deliberately small computational circuit used by the organism loop.
It provides a real recurrent dynamical path between a sensory relay, cortical
excitatory/inhibitory populations, association activity and an executive readout.
Its labels are functional hypotheses, not anatomical replicas.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from artificial_human.neural.simulation import (
    LIFNeuron,
    LIFParameters,
    NeuralSimulation,
    Polarity,
    Synapse,
)


@dataclass(frozen=True, slots=True)
class CorticalCycle:
    step: int
    spikes: tuple[str, ...]
    relay_spikes: int
    cortical_spikes: int
    association_spikes: int
    executive_spikes: int
    attention_gain: float
    memory_gate: float
    state: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "spikes": list(self.spikes),
            "relay_spikes": self.relay_spikes,
            "cortical_spikes": self.cortical_spikes,
            "association_spikes": self.association_spikes,
            "executive_spikes": self.executive_spikes,
            "attention_gain": round(self.attention_gain, 6),
            "memory_gate": round(self.memory_gate, 6),
            "state": self.state,
        }


class ThalamocorticalCircuit:
    """Stateful, deterministic, bounded recurrent LIF network."""

    def __init__(
        self,
        *,
        propagation_steps: int = 8,
        recurrent_enabled: bool = True,
        inhibition_enabled: bool = True,
        connected: bool = True,
    ) -> None:
        if isinstance(propagation_steps, bool) or not isinstance(propagation_steps, int) or not 2 <= propagation_steps <= 32:
            raise ValueError("propagation_steps must be an integer in [2, 32]")
        if any(not isinstance(value, bool) for value in (recurrent_enabled, inhibition_enabled, connected)):
            raise ValueError("circuit ablation switches must be booleans")
        self.propagation_steps = propagation_steps
        self.recurrent_enabled = recurrent_enabled
        self.inhibition_enabled = inhibition_enabled
        self.connected = connected
        self.simulation = self._build(
            recurrent_enabled=recurrent_enabled,
            inhibition_enabled=inhibition_enabled,
            connected=connected,
        )
        self.cycles = 0
        self.total_spikes = 0
        self.last_cycle: CorticalCycle | None = None

    @staticmethod
    def _build(
        *, recurrent_enabled: bool, inhibition_enabled: bool, connected: bool
    ) -> NeuralSimulation:
        p = LIFParameters(
            resting_potential_mV=-65.0,
            reset_potential_mV=-65.0,
            threshold_mV=-50.0,
            membrane_time_constant_ms=10.0,
            membrane_resistance=1.0,
            refractory_period_ms=2.0,
        )
        sim = NeuralSimulation(dt_ms=1.0, max_neurons=8, max_synapses=20)
        for name in (
            "thalamic_relay", "cortical_excitatory_a", "cortical_excitatory_b",
            "cortical_inhibitory", "association", "executive",
        ):
            sim.add_neuron(LIFNeuron(name, p))
        edges = [
            ("relay_to_cortex", "thalamic_relay", "cortical_excitatory_a", 170.0, Polarity.EXCITATORY, 1, 4.0),
            ("cortex_a_to_b", "cortical_excitatory_a", "cortical_excitatory_b", 160.0, Polarity.EXCITATORY, 1, 4.0),
            ("cortex_b_to_association", "cortical_excitatory_b", "association", 155.0, Polarity.EXCITATORY, 1, 5.0),
            ("association_to_executive", "association", "executive", 150.0, Polarity.EXCITATORY, 1, 5.0),
        ]
        if inhibition_enabled:
            edges.extend((
                ("cortex_a_to_inhibitory", "cortical_excitatory_a", "cortical_inhibitory", 160.0, Polarity.EXCITATORY, 1, 4.0),
                ("inhibitory_to_b", "cortical_inhibitory", "cortical_excitatory_b", 220.0, Polarity.INHIBITORY, 1, 4.0),
            ))
        if recurrent_enabled:
            edges.extend((
                ("association_recurrence", "association", "cortical_excitatory_a", 65.0, Polarity.EXCITATORY, 2, 8.0),
                ("executive_feedback", "executive", "cortical_excitatory_b", 45.0, Polarity.EXCITATORY, 2, 8.0),
            ))
        if connected:
            for identifier, source, target, weight, polarity, delay, tau in edges:
                sim.add_synapse(Synapse(
                    identifier, source, target, weight, polarity,
                    delay_steps=delay, time_constant_ms=tau,
                ))
        return sim

    def process(self, features: tuple[float, ...], *, gain: float = 1.0) -> CorticalCycle:
        if not isinstance(features, tuple) or not 1 <= len(features) <= 64:
            raise ValueError("features must be a tuple containing 1..64 values")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in features):
            raise ValueError("features must contain finite numbers")
        if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain) or not 0.0 <= gain <= 1.0:
            raise ValueError("gain must be finite and in [0, 1]")
        magnitude = sum(abs(float(v)) for v in features) / len(features)
        drive = 260.0 * gain * (0.5 + 0.5 * min(1.0, magnitude))
        spikes: list[str] = []
        for index in range(self.propagation_steps):
            step = self.simulation.step({"thalamic_relay": drive} if index == 0 else None)
            spikes.extend(step.spikes)
        counts = {name: sum(spike == name for spike in spikes) for name in (
            "thalamic_relay", "cortical_excitatory_a", "cortical_excitatory_b",
            "cortical_inhibitory", "association", "executive",
        )}
        cortical = counts["cortical_excitatory_a"] + counts["cortical_excitatory_b"] + counts["cortical_inhibitory"]
        association = counts["association"]
        executive = counts["executive"]
        attention_gain = min(1.0, max(0.0, 0.25 + 0.15 * cortical + 0.2 * association))
        memory_gate = min(1.0, max(0.0, 0.2 + 0.2 * association + 0.25 * executive))
        state = "executive" if executive else "association" if association else "cortical" if cortical else "relay_only" if counts["thalamic_relay"] else "silent"
        self.cycles += 1
        self.total_spikes += len(spikes)
        result = CorticalCycle(
            step=self.simulation.step_index,
            spikes=tuple(spikes),
            relay_spikes=counts["thalamic_relay"],
            cortical_spikes=cortical,
            association_spikes=association,
            executive_spikes=executive,
            attention_gain=attention_gain,
            memory_gate=memory_gate,
            state=state,
        )
        self.last_cycle = result
        return result

    def reset(self) -> None:
        self.simulation = self._build(
            recurrent_enabled=self.recurrent_enabled,
            inhibition_enabled=self.inhibition_enabled,
            connected=self.connected,
        )
        self.cycles = 0
        self.total_spikes = 0
        self.last_cycle = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "kind": "bounded_recurrent_thalamocortical_cortical_lif",
            "propagation_steps": self.propagation_steps,
            "recurrent_enabled": self.recurrent_enabled,
            "inhibition_enabled": self.inhibition_enabled,
            "connected": self.connected,
            "cycles": self.cycles,
            "total_spikes": self.total_spikes,
            "last_cycle": self.last_cycle.as_dict() if self.last_cycle else None,
            "simulation": self.simulation.snapshot().as_dict(),
            "biological_equivalence": False,
        }
}


def run_cortical_ablation_comparison(
    *, cycles: int = 40, features: tuple[float, ...] = (0.8, 0.4, 0.2)
) -> tuple[dict[str, Any], ...]:
    """Compare recurrent, inhibition-off and disconnected matched-size controls."""
    if isinstance(cycles, bool) or not isinstance(cycles, int) or not 1 <= cycles <= 2_000:
        raise ValueError("cycles must be an integer in [1, 2000]")
    conditions = (
        ("full", True, True, True),
        ("recurrent_disabled", False, True, True),
        ("inhibition_disabled", True, False, True),
        ("disconnected", False, False, False),
    )
    reports: list[dict[str, Any]] = []
    for name, recurrent, inhibition, connected in conditions:
        circuit = ThalamocorticalCircuit(
            recurrent_enabled=recurrent,
            inhibition_enabled=inhibition,
            connected=connected,
        )
        cycles_out = [
            circuit.process(features, gain=1.0).as_dict()
            for _ in range(cycles)
        ]
        reports.append({
            "condition": name,
            "cycles": cycles,
            "neuron_count": len(circuit.simulation.neurons),
            "synapse_count": len(circuit.simulation.synapses),
            "total_spikes": circuit.total_spikes,
            "relay_spikes": sum(item["relay_spikes"] for item in cycles_out),
            "cortical_spikes": sum(item["cortical_spikes"] for item in cycles_out),
            "association_spikes": sum(item["association_spikes"] for item in cycles_out),
            "executive_spikes": sum(item["executive_spikes"] for item in cycles_out),
            "mean_attention_gain": round(
                sum(item["attention_gain"] for item in cycles_out) / cycles, 6
            ),
            "mean_memory_gate": round(
                sum(item["memory_gate"] for item in cycles_out) / cycles, 6
            ),
            "simulation_steps": circuit.simulation.step_index,
        })
    return tuple(reports)


def run_cortical_scaling_benchmark(
    *, cycle_counts: tuple[int, ...] = (10, 100, 500)
) -> tuple[dict[str, Any], ...]:
    """Measure wall time and peak traced allocation at bounded network workloads."""
    import time
    import tracemalloc

    if not cycle_counts or len(cycle_counts) > 8 or any(
        isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 10_000
        for value in cycle_counts
    ):
        raise ValueError("cycle_counts must contain 1..8 workloads in [1, 10000]")
    reports: list[dict[str, Any]] = []
    for count in cycle_counts:
        circuit = ThalamocorticalCircuit()
        tracemalloc.start()
        started = time.perf_counter()
        for index in range(count):
            circuit.process((0.8, 0.4, 0.2), gain=1.0 if index % 2 == 0 else 0.7)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        reports.append({
            "cycles": count,
            "simulation_steps": circuit.simulation.step_index,
            "neurons": len(circuit.simulation.neurons),
            "synapses": len(circuit.simulation.synapses),
            "total_spikes": circuit.total_spikes,
            "elapsed_ms": round(elapsed_ms, 3),
            "peak_traced_bytes": peak_bytes,
        })
    return tuple(reports)
