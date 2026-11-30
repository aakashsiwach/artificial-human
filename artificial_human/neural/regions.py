"""Bounded, deterministic multi-region LIF population substrate."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from artificial_human.neural.activity_controller import ActivityBudgetController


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


@dataclass(frozen=True, slots=True)
class InterRegionProjection:
    """Directed excitatory/inhibitory projection connecting two regions."""

    source_region: str
    target_region: str
    density: float = 0.25
    weight: float = 2.4
    delay_steps: int = 1
    inhibitory_weight: float = -1.6

    def __post_init__(self) -> None:
        if not self.source_region.strip() or not self.target_region.strip():
            raise ValueError("source_region and target_region are required")
        if self.source_region == self.target_region:
            raise ValueError("inter-region projection requires distinct regions")
        if not 0.0 < self.density <= 1.0:
            raise ValueError("density must be in (0, 1]")
        if self.weight <= 0 or self.inhibitory_weight > 0 or self.delay_steps < 1:
            raise ValueError("invalid projection weight or delay")


class MultiRegionSubstrate:
    """Bounded container holding isolated, named LIF neuron populations."""

    def __init__(
        self,
        regions: Sequence[RegionSpec],
        seed: int = 17,
        max_total_neurons: int = MAX_TOTAL_NEURONS,
        *,
        projections: Sequence[InterRegionProjection] = (),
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
        self._projections = tuple(projections)
        self._inter_edges: dict[tuple[str, str], tuple[tuple[int, int, float], ...]] = {}
        self._delayed_inputs: dict[tuple[str, int], list[float]] = {}
        self._step_index = 0
        self._build_inter_edges(root_rng)

    def _build_inter_edges(self, rng: random.Random) -> None:
        self._inter_edges.clear()
        for proj in self._projections:
            if proj.source_region not in self._populations or proj.target_region not in self._populations:
                raise ValueError(
                    f"Projection {proj.source_region}->{proj.target_region} references unknown region"
                )
            src_pop = self._populations[proj.source_region]
            dst_pop = self._populations[proj.target_region]
            edges: list[tuple[int, int, float]] = []
            # Feedforward cortico-cortical tracts originate from excitatory projection
            # neurons while preserving topographic left/right functional pools.
            half_src = max(1, src_pop.spec.excitatory_count // 2)
            half_dst = max(1, dst_pop.spec.excitatory_count // 2)
            for s in range(src_pop.spec.excitatory_count):
                w = proj.weight
                same_hemi = (
                    range(0, half_dst)
                    if s < half_src
                    else range(half_dst, dst_pop.spec.excitatory_count)
                )
                for d in same_hemi:
                    if rng.random() < proj.density:
                        edges.append((s, d, w))
            self._inter_edges[(proj.source_region, proj.target_region)] = tuple(edges)

    def reset(self) -> None:
        root_rng = random.Random(self._seed)
        for pop in self._populations.values():
            pop.reset(root_rng.randint(0, 2**31 - 1))
        self._delayed_inputs.clear()
        self._step_index = 0
        self._build_inter_edges(root_rng)

    def step(
        self,
        sensory_drive: Sequence[float],
        *,
        controller: ActivityBudgetController | None = None,
        task_demand: float = 0.0,
    ) -> dict[str, Any]:
        """Advance all regions 1ms, propagate inter-region spikes, and enforce optional 10% budget."""
        first_region = next(iter(self._populations))
        first_size = self._populations[first_region].spec.size
        drive_vec = [0.0] * first_size
        for idx, val in enumerate(sensory_drive):
            drive_vec[idx % first_size] += float(val)

        if controller is not None:
            controller.update_demand(task_demand)

        step = self._step_index
        spiked_indices: dict[str, tuple[int, ...]] = {}
        region_fractions: dict[str, float] = {}
        inter_region_spikes = 0

        for rid, pop in self._populations.items():
            ext = drive_vec if rid == first_region else [0.0] * pop.spec.size
            delayed = self._delayed_inputs.pop((rid, step), None)
            syn = list(delayed) if delayed else [0.0] * pop.spec.size
            for s, d, w in pop.recurrent_edges:
                if pop.spiked[s]:
                    syn[d] += w

            scores = [ext[i] + syn[i] + (pop.membrane_v[i] - pop.spec.v_rest) * 0.25 for i in range(pop.spec.size)]
            allowed = (
                controller.select_recruitment_mask(rid, scores)
                if controller is not None
                else (True,) * pop.spec.size
            )
            fired: list[int] = []
            decay = math.exp(-1.0 / pop.spec.tau_m_ms)
            for i in range(pop.spec.size):
                if pop.refractory_remaining[i] > 0:
                    pop.refractory_remaining[i] -= 1
                    pop.spiked[i] = False
                    pop.membrane_v[i] = pop.spec.v_reset
                    continue
                if not allowed[i]:
                    pop.membrane_v[i] = pop.spec.v_rest + (pop.membrane_v[i] - pop.spec.v_rest) * decay
                    pop.spiked[i] = False
                    continue
                drive = ext[i] + syn[i]
                pop.membrane_v[i] = pop.spec.v_rest + (pop.membrane_v[i] - pop.spec.v_rest) * decay + drive
                if pop.membrane_v[i] >= pop.spec.v_threshold:
                    pop.membrane_v[i] = pop.spec.v_reset
                    pop.refractory_remaining[i] = pop.spec.refractory_steps
                    pop.spiked[i] = True
                    fired.append(i)
                else:
                    pop.spiked[i] = False
            spiked_indices[rid] = tuple(fired)
            region_fractions[rid] = round(len(fired) / pop.spec.size, 6)

        # Deliver inter-region currents to future steps cleanly within bounded buckets.
        for proj in self._projections:
            src_pop = self._populations[proj.source_region]
            dst_size = self._populations[proj.target_region].spec.size
            edges = self._inter_edges.get((proj.source_region, proj.target_region), ())
            target_step = step + proj.delay_steps
            bucket = self._delayed_inputs.setdefault((proj.target_region, target_step), [0.0] * dst_size)
            for s, d, w in edges:
                if src_pop.spiked[s]:
                    bucket[d] += w
                    inter_region_spikes += 1

        total_spiked = sum(len(v) for v in spiked_indices.values())
        global_fraction = round(total_spiked / self.total_neurons, 6)
        if controller is not None:
            controller.record_step(region_fractions, global_fraction)

        self._step_index += 1
        return {
            "step": step,
            "total_neurons": self.total_neurons,
            "total_spikes": total_spiked,
            "global_active_fraction": global_fraction,
            "region_active_fraction": region_fractions,
            "inter_region_spikes": inter_region_spikes,
            "spiked_indices": spiked_indices,
        }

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


def default_sensorimotor_projections() -> tuple[InterRegionProjection, ...]:
    """Inter-region sensorimotor hierarchy + top-down associative feedback."""
    return (
        InterRegionProjection("sensory", "associative", density=0.45, weight=7.5, delay_steps=1),
        InterRegionProjection("associative", "premotor", density=0.45, weight=7.5, delay_steps=1),
        InterRegionProjection("premotor", "primary_motor", density=0.45, weight=8.0, delay_steps=1),
        InterRegionProjection("premotor", "associative", density=0.15, weight=1.6, delay_steps=1),
    )
