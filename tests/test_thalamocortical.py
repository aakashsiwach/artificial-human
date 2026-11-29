from __future__ import annotations

from artificial_human.neural.thalamocortical import ThalamocorticalCircuit


def test_thalamocortical_circuit_runs_bounded_recurrent_activity() -> None:
    circuit = ThalamocorticalCircuit(propagation_steps=8)
    first = circuit.process((0.8, 0.4, 0.2), gain=0.95)
    second = circuit.process((0.2, 0.1), gain=0.5)

    assert first.step == 8
    assert first.relay_spikes >= 1
    assert first.cortical_spikes >= 1
    assert second.step == 16
    assert circuit.cycles == 2
    assert circuit.total_spikes >= len(first.spikes) + len(second.spikes)
    assert 0.0 <= first.attention_gain <= 1.0
    assert 0.0 <= first.memory_gate <= 1.0
    assert first.state in {"executive", "association", "cortical", "relay_only", "silent"}


def test_thalamocortical_circuit_rejects_invalid_inputs_and_resets() -> None:
    circuit = ThalamocorticalCircuit()
    for features, gain in [((float("nan"),), 1.0), ((0.1,), 1.1), ((), 1.0)]:
        try:
            circuit.process(features, gain=gain)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid cortical input must be rejected")

    circuit.process((0.5,), gain=0.8)
    circuit.reset()
    snapshot = circuit.snapshot()
    assert snapshot["cycles"] == 0
    assert snapshot["total_spikes"] == 0
    assert snapshot["last_cycle"] is None
    assert snapshot["simulation"]["step_index"] == 0


def test_cortical_ablation_comparison_reports_matched_controls() -> None:
    from artificial_human.neural.thalamocortical import run_cortical_ablation_comparison

    reports = {
        item["condition"]: item
        for item in run_cortical_ablation_comparison(cycles=20)
    }
    assert set(reports) == {
        "full", "recurrent_disabled", "inhibition_disabled", "disconnected"
    }
    assert reports["full"]["neuron_count"] == reports["disconnected"]["neuron_count"]
    assert reports["full"]["synapse_count"] > reports["disconnected"]["synapse_count"]
    assert reports["full"]["relay_spikes"] > 0
    assert reports["disconnected"]["relay_spikes"] > 0
    assert reports["disconnected"]["cortical_spikes"] == 0
    assert all(item["simulation_steps"] == 20 * 8 for item in reports.values())


def test_cortical_scaling_benchmark_reports_resource_and_workload_metrics() -> None:
    from artificial_human.neural.thalamocortical import run_cortical_scaling_benchmark

    reports = run_cortical_scaling_benchmark(cycle_counts=(2, 4))
    assert [item["cycles"] for item in reports] == [2, 4]
    assert all(item["simulation_steps"] == item["cycles"] * 8 for item in reports)
    assert all(item["neurons"] == 6 and item["synapses"] == 8 for item in reports)
    assert all(item["elapsed_ms"] >= 0 and item["peak_traced_bytes"] > 0 for item in reports)
