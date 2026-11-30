from __future__ import annotations

import pytest

from artificial_human.neural.activity_controller import (
    ActivityBudgetController,
    ActivityControllerConfig,
    benchmark_accuracy_vs_activity,
)
from artificial_human.neural.organism_loop import Modality, OrganismLoop, SensoryEvent
from artificial_human.neural.regions import (
    MultiRegionSubstrate,
    default_sensorimotor_projections,
    default_sensorimotor_regions,
)


def test_activity_controller_config_validation() -> None:
    with pytest.raises(ValueError):
        ActivityControllerConfig(target_activity=0.0)
    with pytest.raises(ValueError):
        ActivityControllerConfig(target_activity=0.3, max_activity=0.2)
    with pytest.raises(ValueError):
        ActivityControllerConfig(window_steps=0)


def test_10pct_activity_controller_rolling_window_selective_recruitment_and_expansion() -> None:
    substrate = MultiRegionSubstrate(
        default_sensorimotor_regions(),
        projections=default_sensorimotor_projections(),
        seed=29,
    )
    controller = ActivityBudgetController(ActivityControllerConfig(target_activity=0.10, window_steps=8))
    assert substrate.total_neurons == 144

    # Selective recruitment respects ~10% baseline across each region and globally.
    for _ in range(10):
        res = substrate.step([12.0] * 16 + [1.0] * 16, controller=controller, task_demand=0.05)
        assert res["total_neurons"] == 144
        assert res["inter_region_spikes"] >= 0
        # Global instantaneous active fraction stays bounded near 10% (+ small rounding slack).
        assert res["global_active_fraction"] <= 0.16

    snap_low = controller.snapshot()
    assert snap_low["target_activity"] == 0.10
    assert snap_low["steps_measured"] == 10
    assert set(snap_low["region_rolling_activity"]) == {"sensory", "associative", "premotor", "primary_motor"}
    assert 0.0 < snap_low["global_rolling_activity"] <= 0.16

    # High task demand triggers adaptive budget expansion; low demand decays back down.
    for _ in range(4):
        substrate.step([12.0] * 32, controller=controller, task_demand=0.90)
    snap_expanded = controller.snapshot()
    assert snap_expanded["expansions"] >= 1
    assert snap_expanded["effective_budget"] > 0.10

    for _ in range(16):
        substrate.step([10.0] * 16 + [1.0] * 16, controller=controller, task_demand=0.05)
    assert controller.snapshot()["effective_budget"] < snap_expanded["effective_budget"]


def test_accuracy_vs_activity_benchmark_compares_budgets() -> None:
    report = benchmark_accuracy_vs_activity(trials_per_condition=16, seed=17)
    assert report["total_neurons"] == 144
    by_label = {row["label"]: row for row in report["conditions"]}
    assert {"budget_5pct", "budget_10pct", "budget_25pct", "budget_50pct", "budget_100pct", "adaptive_10pct"} <= set(by_label)
    # 10% and adaptive 10% achieve markedly higher accuracy-per-active-fraction than dense 100%.
    assert by_label["budget_10pct"]["accuracy"] >= 0.75
    assert by_label["adaptive_10pct"]["accuracy"] >= 0.75
    assert by_label["budget_10pct"]["accuracy_per_activity"] > by_label["budget_100pct"]["accuracy_per_activity"]


def test_multi_region_substrate_integrated_into_organism_loop_and_deterministic() -> None:
    loop_a = OrganismLoop()
    loop_b = OrganismLoop()
    event = SensoryEvent(Modality.VISION, (0.9, 0.85, 0.2, 0.1), timestamp=1, confidence=0.95)
    trace_a = [loop_a.tick(event) for _ in range(8)]
    trace_b = [loop_b.tick(event) for _ in range(8)]

    assert trace_a[-1]["multi_region"] == trace_b[-1]["multi_region"]
    assert trace_a[-1]["activity_controller"] == trace_b[-1]["activity_controller"]
    assert trace_a[-1]["multi_region"]["total_neurons"] == 144  # type: ignore[index]
    assert any(step["multi_region"]["inter_region_spikes"] > 0 for step in trace_a)  # type: ignore[index]
    assert loop_a.snapshot()["multi_region"]["total_neurons"] == 144  # type: ignore[index]

    loop_a.reset()
    assert loop_a.activity_controller.snapshot()["steps_measured"] == 0
