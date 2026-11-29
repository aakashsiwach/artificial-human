"""Tests for the bounded multi-region neural substrate."""

from dataclasses import FrozenInstanceError

import pytest

from artificial_human.neural.regions import (
    MAX_REGION_SIZE,
    MultiRegionSubstrate,
    RegionSpec,
    default_sensorimotor_regions,
)


def test_region_spec_is_immutable() -> None:
    spec = RegionSpec(region_id="sensory", size=16)
    with pytest.raises(FrozenInstanceError):
        spec.size = 32  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"region_id": "", "size": 10},
        {"region_id": "   ", "size": 10},
        {"region_id": "sensory", "size": 0},
        {"region_id": "sensory", "size": -5},
        {"region_id": "sensory", "size": MAX_REGION_SIZE + 1},
        {"region_id": "sensory", "size": 10, "inhibitory_ratio": -0.1},
        {"region_id": "sensory", "size": 10, "inhibitory_ratio": 0.6},
        {"region_id": "sensory", "size": 10, "inhibitory_ratio": float("nan")},
        {"region_id": "sensory", "size": 10, "inhibitory_ratio": float("inf")},
        {"region_id": "sensory", "size": 10, "tau_m_ms": 0.0},
        {"region_id": "sensory", "size": 10, "tau_m_ms": float("inf")},
        {"region_id": "sensory", "size": 10, "v_rest": float("nan")},
        {"region_id": "sensory", "size": 10, "v_threshold": float("inf")},
        {"region_id": "sensory", "size": 10, "v_rest": -50.0, "v_threshold": -50.0},
        {"region_id": "sensory", "size": 10, "v_rest": -65.0, "v_reset": -60.0},
        {"region_id": "sensory", "size": 10, "refractory_steps": 0},
        {"region_id": "sensory", "size": 10, "recurrent_density": -0.01},
        {"region_id": "sensory", "size": 10, "recurrent_density": 1.01},
        {"region_id": "sensory", "size": 10, "recurrent_density": float("nan")},
    ],
)
def test_region_spec_rejects_invalid_parameters(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        RegionSpec(**kwargs)  # type: ignore[arg-type]


def test_inhibitory_interneuron_allocation() -> None:
    spec = RegionSpec("associative", size=20, inhibitory_ratio=0.25)
    assert spec.inhibitory_count == 5
    assert spec.excitatory_count == 15

    population = MultiRegionSubstrate([spec], seed=17).get_population("associative")
    assert sum(population.is_inhibitory) == 5
    assert population.is_inhibitory == (False,) * 15 + (True,) * 5


def test_deterministic_initialization() -> None:
    regions = default_sensorimotor_regions()
    first = MultiRegionSubstrate(regions, seed=41)
    second = MultiRegionSubstrate(regions, seed=41)

    assert first.region_ids == second.region_ids
    for region_id in first.region_ids:
        left = first.get_population(region_id)
        right = second.get_population(region_id)
        assert left.membrane_v == right.membrane_v
        assert left.refractory_remaining == right.refractory_remaining
        assert left.spiked == right.spiked
        assert left.recurrent_edges == right.recurrent_edges


def test_population_state_is_isolated() -> None:
    substrate = MultiRegionSubstrate(default_sensorimotor_regions(), seed=23)
    sensory = substrate.get_population("sensory")
    motor = substrate.get_population("primary_motor")
    original_motor_v = list(motor.membrane_v)

    sensory.membrane_v[0] = -10.0
    sensory.spiked[0] = True

    assert motor.membrane_v == original_motor_v
    assert not any(motor.spiked)


def test_substrate_enforces_bounds_and_uniqueness() -> None:
    with pytest.raises(ValueError, match="Duplicate region_id"):
        MultiRegionSubstrate([RegionSpec("sensory", 10), RegionSpec("sensory", 10)])

    with pytest.raises(ValueError, match="exceeds max_total_neurons"):
        MultiRegionSubstrate(
            [RegionSpec("sensory", 30), RegionSpec("motor", 30)],
            max_total_neurons=50,
        )

    with pytest.raises(ValueError, match="max_total_neurons must be an integer"):
        MultiRegionSubstrate([RegionSpec("sensory", 10)], max_total_neurons=True)


def test_population_registry_is_read_only() -> None:
    substrate = MultiRegionSubstrate(default_sensorimotor_regions())
    with pytest.raises(TypeError):
        substrate.populations["other"] = substrate.get_population("sensory")  # type: ignore[index]


def test_reset_reproduces_seeded_state() -> None:
    population = MultiRegionSubstrate([RegionSpec("sensory", 12)]).get_population("sensory")
    expected = RegionPopulationState = population.from_spec(population.spec, seed=99)
    population.membrane_v[0] = 0.0
    population.spiked[0] = True

    population.reset(seed=99)

    assert population.membrane_v == expected.membrane_v
    assert population.spiked == expected.spiked
    assert population.recurrent_edges == expected.recurrent_edges
