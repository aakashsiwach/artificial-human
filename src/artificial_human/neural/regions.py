"""Bounded, deterministic multi-region LIF population substrate."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from collections.abc import Mapping, Sequence
from types import MappingProxyType


MAX_REGION_SIZE = 256
MAX_TOTAL_NEURONS = 1024


def _finite_number(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")


@dataclass(frozen=True)
class RegionSpec:
    """Immutable configuration contract for a single LIF neuron population."""

    region_id: str
    size: int
    inhibitory_ratio: float = 0.2
    tau_m_ms: float = 20.0
    v_rest: float = -65.0
    v_threshold: float = -50.0
    v_reset: float = -70.0
    refractory_steps: int = 2
    recurrent_density: float = 0.1

    def __post_init__(self) -> None:
        if not isinstance(self.region_id, str) or not self.region_id.strip():
            raise ValueError("region_id must be a non-empty string.")
        if not isinstance(self.size, int) or isinstance(self.size, bool):
            raise ValueError("size must be an integer.")
        if not 1 <= self.size <= MAX_REGION_SIZE:
            raise ValueError(f"size must be between 1 and {MAX_REGION_SIZE}, got {self.size}.")

        for name in ("inhibitory_ratio", "tau_m_ms", "v_rest", "v_threshold", "v_reset", "recurrent_density"):
            _finite_number(name, getattr(self, name))

        if not 0.0 <= self.inhibitory_ratio <= 0.5:
            raise ValueError(f"inhibitory_ratio must be in [0.0, 0.5], got {self.inhibitory_ratio}.")
        if self.tau_m_ms <= 0.0:
            raise ValueError(f"tau_m_ms must be > 0, got {self.tau_m_ms}.")
        if self.v_threshold <= self.v_rest:
            raise ValueError("v_threshold must be strictly greater than v_rest.")
        if self.v_reset > self.v_rest:
            raise ValueError("v_reset must be less than or equal to v_rest.")
        if not isinstance(self.refractory_steps, int) or isinstance(self.refractory_steps, bool):
            raise ValueError("refractory_steps must be an integer.")
        if self.refractory_steps < 1:
            raise ValueError(f"refractory_steps must be >= 1, got {self.refractory_steps}.")
        if not 0.0 <= self.recurrent_density <= 1.0:
            raise ValueError(f"recurrent_density must be in [0.0, 1.0], got {self.recurrent_density}.")

    @property
    def inhibitory_count(self) -> int:
        return math.floor(self.size * self.inhibitory_ratio)

    @property
    def excitatory_count(self) -> int:
        return self.size - self.inhibitory_count


@dataclass
class RegionPopulationState:
    """Mutable runtime state container for a single LIF neuron population."""

    spec: RegionSpec
    is_inhibitory: tuple[bool, ...]
    membrane_v: list[float]
    refractory_remaining: list[int]
    spiked: list[bool]
    recurrent_edges: tuple[tuple[int, int, float], ...] = field(default_factory=tuple)

    @classmethod
    def from_spec(cls, spec: RegionSpec, seed: int) -> RegionPopulationState:
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("seed must be an integer.")
        rng = random.Random(seed)
        inhibitory_count = spec.inhibitory_count
        excitatory_count = spec.excitatory_count
        inhibitory = (False,) * excitatory_count + (True,) * inhibitory_count

        # Small deterministic sub-threshold jitter breaks population symmetry.
        span = (spec.v_threshold - spec.v_rest) * 0.25
        membrane_v = [spec.v_rest + rng.uniform(0.0, span) for _ in range(spec.size)]
        refractory_remaining = [0] * spec.size
        spiked = [False] * spec.size

        # Sparse, deterministic local recurrence; inhibitory sources have negative weights.
        edges: list[tuple[int, int, float]] = []
        if spec.recurrent_density > 0.0 and spec.size > 1:
            for src in range(spec.size):
                polarity = -1.0 if inhibitory[src] else 1.0
                for dst in range(spec.size):
                    if src != dst and rng.random() < spec.recurrent_density:
                        edges.append((src, dst, polarity * rng.uniform(0.05, 0.25)))

        return cls(spec, inhibitory, membrane_v, refractory_remaining, spiked, tuple(edges))

    def reset(self, seed: int) -> None:
        """Reset dynamic state and deterministic local wiring from a seed."""
        fresh = self.from_spec(self.spec, seed)
        self.membrane_v = fresh.membrane_v
        self.refractory_remaining = fresh.refractory_remaining
        self.spiked = fresh.spiked
        self.recurrent_edges = fresh.recurrent_edges


class MultiRegionSubstrate:
    """Bounded container holding isolated, named LIF neuron populations."""

    def __init__(
        self,
        regions: Sequence[RegionSpec],
        seed: int = 17,
        max_total_neurons: int = MAX_TOTAL_NEURONS,
    ) -> None:
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("seed must be an integer.")
        if not isinstance(max_total_neurons, int) or isinstance(max_total_neurons, bool):
            raise ValueError("max_total_neurons must be an integer.")
        if not 1 <= max_total_neurons <= MAX_TOTAL_NEURONS:
            raise ValueError(f"max_total_neurons must be between 1 and {MAX_TOTAL_NEURONS}")
        if not regions:
            raise ValueError("MultiRegionSubstrate requires at least one RegionSpec.")

        root_rng = random.Random(seed)
        populations: dict[str, RegionPopulationState] = {}
        total_neurons = 0
        for spec in regions:
            if not isinstance(spec, RegionSpec):
                raise ValueError("regions must contain only RegionSpec instances.")
            if spec.region_id in populations:
                raise ValueError(f"Duplicate region_id detected: '{spec.region_id}'.")
            total_neurons += spec.size
            if total_neurons > max_total_neurons:
                raise ValueError(
                    f"Total neuron count ({total_neurons}) exceeds max_total_neurons ({max_total_neurons})."
                )
            populations[spec.region_id] = RegionPopulationState.from_spec(
                spec, root_rng.randint(0, 2**31 - 1)
            )

        self._seed = seed
        self._max_total_neurons = max_total_neurons
        self._populations = populations
        self._populations_view: Mapping[str, RegionPopulationState] = MappingProxyType(populations)

    @property
    def region_ids(self) -> tuple[str, ...]:
        return tuple(self._populations)

    @property
    def total_neurons(self) -> int:
        return sum(pop.spec.size for pop in self._populations.values())

    @property
    def populations(self) -> Mapping[str, RegionPopulationState]:
        """Read-only registry view; population state remains intentionally mutable."""
        return self._populations_view

    def get_population(self, region_id: str) -> RegionPopulationState:
        try:
            return self._populations[region_id]
        except KeyError:
            raise KeyError(f"Unknown region_id: '{region_id}'.") from None


def default_sensorimotor_regions() -> tuple[RegionSpec, ...]:
    """Canonical Phase 2A cortical-analog region defaults."""
    return (
        RegionSpec("sensory", 32, inhibitory_ratio=0.15, tau_m_ms=15.0, recurrent_density=0.05),
        RegionSpec("associative", 48, inhibitory_ratio=0.20, tau_m_ms=25.0, recurrent_density=0.20),
        RegionSpec("premotor", 32, inhibitory_ratio=0.20, tau_m_ms=20.0, recurrent_density=0.15),
        RegionSpec("primary_motor", 32, inhibitory_ratio=0.25, tau_m_ms=15.0, recurrent_density=0.10),
    )
