"""Deterministic synthetic neuronal morphology baseline.

This is not Google's learned MoGen model. It generates explicitly labelled
synthetic 3D branching trees for testing connectomics data contracts.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Literal

Compartment = Literal["soma", "axon", "dendrite"]


@dataclass(frozen=True, slots=True)
class Point3D:
    x: float
    y: float
    z: float

    def distance_to(self, other: Point3D) -> float:
        return math.sqrt((self.x-other.x)**2 + (self.y-other.y)**2 + (self.z-other.z)**2)


@dataclass(frozen=True, slots=True)
class MorphologyPoint:
    position: Point3D
    parent_index: int | None
    compartment: Compartment
    radius: float


@dataclass(frozen=True, slots=True)
class SyntheticNeuron:
    neuron_id: str
    species: str
    points: tuple[MorphologyPoint, ...]
    seed: int
    generator: str = "branching_geometry_baseline"
    provenance: str = "synthetic"
    biological_observation: bool = False

    def validate(self) -> None:
        if not self.neuron_id or not self.species:
            raise ValueError("neuron_id and species must be non-empty")
        if len(self.points) < 2:
            raise ValueError("a morphology requires at least two points")
        roots = 0
        for index, point in enumerate(self.points):
            values = (point.position.x, point.position.y, point.position.z, point.radius)
            if not all(math.isfinite(value) for value in values):
                raise ValueError("coordinates and radii must be finite")
            if point.radius <= 0:
                raise ValueError("point radius must be positive")
            if point.parent_index is None:
                roots += 1
                if index != 0:
                    raise ValueError("the root must be the first point")
            elif point.parent_index < 0 or point.parent_index >= index:
                raise ValueError("parent_index must refer to an earlier point")
        if roots != 1 or self.points[0].compartment != "soma":
            raise ValueError("morphology must have exactly one soma root")

    def summary(self) -> dict[str, float | int | str | bool]:
        self.validate()
        lengths = [
            point.position.distance_to(self.points[point.parent_index].position)
            for point in self.points if point.parent_index is not None
        ]
        children = [0] * len(self.points)
        for point in self.points:
            if point.parent_index is not None:
                children[point.parent_index] += 1
        return {
            "neuron_id": self.neuron_id,
            "species": self.species,
            "point_count": len(self.points),
            "edge_count": len(lengths),
            "total_path_length": sum(lengths),
            "mean_segment_length": sum(lengths) / len(lengths),
            "branch_points": sum(count > 1 for count in children),
            "provenance": self.provenance,
            "biological_observation": self.biological_observation,
        }

    def morphology_metrics(
        self, *, shell_step: float = 2.0, shell_count: int = 12
    ) -> dict[str, Any]:
        """Compute quantitative geometry & Sholl metrics for morphology comparison."""
        self.validate()
        if shell_step <= 0 or not math.isfinite(shell_step) or shell_count < 1:
            raise ValueError("shell_step must be positive and shell_count >= 1")
        soma = self.points[0].position
        radii = [p.radius for p in self.points]
        xs = [p.position.x for p in self.points]
        ys = [p.position.y for p in self.points]
        zs = [p.position.z for p in self.points]
        dx = max(xs) - min(xs)
        dy = max(ys) - min(ys)
        dz = max(zs) - min(zs)

        edges = [
            (point.parent_index, idx)
            for idx, point in enumerate(self.points)
            if point.parent_index is not None
        ]
        children_count = [0] * len(self.points)
        for parent_idx, _ in edges:
            children_count[parent_idx] += 1

        # Sholl intersections: edges straddling concentric spheres centered at soma.
        distances = [p.position.distance_to(soma) for p in self.points]
        sholl_profile: list[dict[str, float | int]] = []
        max_crossings = 0
        critical_radius = shell_step
        for k in range(1, shell_count + 1):
            radius = round(k * shell_step, 6)
            crossings = 0
            for u, v in edges:
                du, dv = distances[u], distances[v]
                if (du < radius <= dv) or (dv < radius <= du):
                    crossings += 1
            if crossings > max_crossings:
                max_crossings = crossings
                critical_radius = radius
            sholl_profile.append({"radius": radius, "crossings": crossings})

        # Leaf tortuosity: accumulated path length from soma / straight-line distance.
        path_from_soma = [0.0] * len(self.points)
        for parent_idx, child_idx in edges:
            seg_len = self.points[child_idx].position.distance_to(self.points[parent_idx].position)
            path_from_soma[child_idx] = path_from_soma[parent_idx] + seg_len
        tortuosities: list[float] = []
        for idx in range(1, len(self.points)):
            if children_count[idx] == 0:
                direct = max(distances[idx], 1e-6)
                tortuosities.append(max(1.0, path_from_soma[idx] / direct))

        # Near-collision proxy between non-adjacent segments.
        midpoints: list[tuple[Point3D, float, int, int]] = []
        for u, v in edges:
            pu, pv = self.points[u].position, self.points[v].position
            mid = Point3D((pu.x + pv.x) * 0.5, (pu.y + pv.y) * 0.5, (pu.z + pv.z) * 0.5)
            r = 0.5 * (self.points[u].radius + self.points[v].radius)
            midpoints.append((mid, r, u, v))
        collisions = 0
        for i in range(len(midpoints)):
            mi, ri, u1, v1 = midpoints[i]
            for j in range(i + 1, len(midpoints)):
                mj, rj, u2, v2 = midpoints[j]
                if u1 in (u2, v2) or v1 in (u2, v2):
                    continue
                if mi.distance_to(mj) < (ri + rj):
                    collisions += 1

        axon_points = sum(1 for p in self.points[1:] if p.compartment == "axon")
        return {
            "neuron_id": self.neuron_id,
            "provenance": self.provenance,
            "biological_observation": self.biological_observation,
            "sholl_profile": sholl_profile,
            "sholl_max_crossings": max_crossings,
            "sholl_critical_radius": critical_radius,
            "mean_tortuosity": sum(tortuosities) / len(tortuosities) if tortuosities else 1.0,
            "spatial_extent": {
                "dx": dx,
                "dy": dy,
                "dz": dz,
                "bounding_volume": dx * dy * dz,
            },
            "radius_stats": {
                "min": min(radii),
                "mean": sum(radii) / len(radii),
                "max": max(radii),
            },
            "axon_fraction": axon_points / max(1, len(self.points) - 1),
            "near_collision_pairs": collisions,
        }

    def sample_surface_points(
        self, *, count: int = 256, seed: int = 0
    ) -> dict[str, Any]:
        """Deterministically sample cylindrical surface points from the synthetic tree."""
        self.validate()
        if isinstance(count, bool) or count < 1 or count > 50_000:
            raise ValueError("count must be in [1, 50000]")
        segments: list[tuple[Point3D, Point3D, float, float, float]] = []
        for pt in self.points:
            if pt.parent_index is None:
                continue
            parent = self.points[pt.parent_index]
            length = pt.position.distance_to(parent.position)
            if length > 0:
                segments.append((parent.position, pt.position, parent.radius, pt.radius, length))
        if not segments:
            raise ValueError("morphology has no positive-length segments")

        rng = random.Random(seed)
        weights = [seg[4] for seg in segments]
        sampled: list[Point3D] = []
        for _ in range(count):
            p0, p1, r0, r1, length = rng.choices(segments, weights=weights, k=1)[0]
            t = rng.random()
            ax = (p1.x - p0.x) / length
            ay = (p1.y - p0.y) / length
            az = (p1.z - p0.z) / length
            # Pick a deterministic orthogonal basis around axis (ax, ay, az).
            ref = (1.0, 0.0, 0.0) if abs(ax) < 0.8 else (0.0, 1.0, 0.0)
            ux = ay * ref[2] - az * ref[1]
            uy = az * ref[0] - ax * ref[2]
            uz = ax * ref[1] - ay * ref[0]
            unorm = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
            ux, uy, uz = ux / unorm, uy / unorm, uz / unorm
            vx = ay * uz - az * uy
            vy = az * ux - ax * uz
            vz = ax * uy - ay * ux
            theta = rng.uniform(0.0, 2.0 * math.pi)
            radius = r0 + t * (r1 - r0)
            cx = p0.x + t * (p1.x - p0.x) + radius * (math.cos(theta) * ux + math.sin(theta) * vx)
            cy = p0.y + t * (p1.y - p0.y) + radius * (math.cos(theta) * uy + math.sin(theta) * vy)
            cz = p0.z + t * (p1.z - p0.z) + radius * (math.cos(theta) * uz + math.sin(theta) * vz)
            sampled.append(Point3D(cx, cy, cz))
        return {
            "neuron_id": self.neuron_id,
            "species": self.species,
            "point_count": len(sampled),
            "provenance": "synthetic_surface_point_cloud",
            "biological_observation": False,
            "points": tuple(sampled),
        }


@dataclass(frozen=True, slots=True)
class GeneratorConfig:
    point_count: int = 128
    max_children: int = 3
    step_length: float = 1.0
    branch_probability: float = 0.22
    angular_noise: float = 0.45
    axon_fraction: float = 0.35
    soma_radius: float = 5.0
    neurite_radius: float = 0.6

    def validate(self) -> None:
        if not 8 <= self.point_count <= 100_000:
            raise ValueError("point_count must be between 8 and 100000")
        if not 1 <= self.max_children <= 8:
            raise ValueError("max_children must be between 1 and 8")
        if min(self.step_length, self.soma_radius, self.neurite_radius) <= 0:
            raise ValueError("lengths and radii must be positive")
        if not 0 <= self.branch_probability <= 1 or not 0 <= self.axon_fraction <= 1:
            raise ValueError("probabilities must be between 0 and 1")
        if self.angular_noise < 0 or not math.isfinite(self.angular_noise):
            raise ValueError("angular_noise must be finite and non-negative")


class SyntheticNeuronGenerator:
    """Seeded branching-tree baseline for morphology-pipeline development."""

    def __init__(self, config: GeneratorConfig | None = None) -> None:
        self.config = config or GeneratorConfig()
        self.config.validate()

    def generate(self, *, neuron_id: str, species: str = "unspecified",
                 seed: int = 0) -> SyntheticNeuron:
        rng = random.Random(seed)
        cfg = self.config
        points = [MorphologyPoint(Point3D(0.0, 0.0, 0.0), None, "soma", cfg.soma_radius)]
        tips: list[tuple[int, tuple[float, float, float], Compartment]] = [
            (0, (0.0, 0.0, 1.0), "axon")
        ]
        while len(points) < cfg.point_count:
            if not tips:
                tips.append((len(points) - 1, (0.0, 0.0, 1.0), "dendrite"))
            tip = rng.randrange(len(tips))
            parent_index, direction, compartment = tips.pop(tip)
            dx = direction[0] + rng.gauss(0.0, cfg.angular_noise)
            dy = direction[1] + rng.gauss(0.0, cfg.angular_noise)
            dz = direction[2] + rng.gauss(0.0, cfg.angular_noise)
            norm = math.sqrt(dx*dx + dy*dy + dz*dz) or 1.0
            direction = (dx/norm, dy/norm, dz/norm)
            parent = points[parent_index].position
            position = Point3D(
                parent.x + direction[0]*cfg.step_length,
                parent.y + direction[1]*cfg.step_length,
                parent.z + direction[2]*cfg.step_length,
            )
            index = len(points)
            points.append(MorphologyPoint(position, parent_index, compartment, cfg.neurite_radius))
            child_compartment: Compartment = (
                "dendrite" if compartment == "axon" and rng.random() < cfg.axon_fraction
                else compartment
            )
            child_count = 1
            if rng.random() < cfg.branch_probability:
                child_count = rng.randint(2, cfg.max_children)
            for _ in range(child_count):
                if len(points) + len(tips) < cfg.point_count * 2:
                    tips.append((index, direction, child_compartment))
        neuron = SyntheticNeuron(neuron_id, species, tuple(points), seed)
        neuron.validate()
        return neuron


def mix_synthetic_examples(real_count: int, synthetic_count: int, *,
                           synthetic_fraction: float) -> dict[str, int | float]:
    """Report training composition while retaining real/synthetic separation."""
    if real_count < 0 or synthetic_count < 0:
        raise ValueError("example counts cannot be negative")
    if not 0 <= synthetic_fraction <= 1:
        raise ValueError("synthetic_fraction must be between 0 and 1")
    total = real_count + synthetic_count
    return {
        "real_count": real_count,
        "synthetic_count": synthetic_count,
        "total_count": total,
        "actual_synthetic_fraction": synthetic_count / total if total else 0.0,
        "requested_synthetic_fraction": synthetic_fraction,
    }
