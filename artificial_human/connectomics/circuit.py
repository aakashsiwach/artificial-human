"""Connectome-informed LIF circuits with explicit parameterisation and controls.

A connectome gives contact counts, positions and (sometimes) predicted
transmitters. It does not give conductances, receptor kinetics, delays or
neuron excitability. Connectome-constrained models therefore always add
assumptions or fitted parameters (Lappalainen et al., 2024, *Nature*
634:1132, fitted unknown single-cell and synapse parameters by task training
on top of the fly visual connectome).

This module makes the bridge explicit:

* a versioned :class:`ParameterisationProfile` states every assumption
  (weight per contact, sign policy, delays, membrane parameters);
* :func:`build_circuit` records the source graph version, the profile and a
  per-edge mapping from contact count to simulated weight;
* :func:`control_graph` builds the controls the roadmap requires:
  disconnected, out-degree-preserving shuffle, random, fixed-weight,
  inhibition-removed, sign-flipped and single-neuron lesion;
* :func:`run_transfer_experiment` measures a fixed, reproducible stimulus
  →response task on the existing deterministic ``NeuralSimulation`` kernel.

Nothing here claims that matching a graph produces biological dynamics.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from artificial_human.connectomics.graph import ConnectomeGraph
from artificial_human.connectomics.identity import (
    UNKNOWN,
    IdentityAnnotation,
    SignMap,
    functional_sign,
)
from artificial_human.connectomics.provenance import canonical_checksum
from artificial_human.neural.simulation import (
    LIFNeuron,
    LIFParameters,
    NeuralSimulation,
    Polarity,
    Synapse,
)

SignSource = Callable[[str], str]  # neuron id -> "excitatory" | "inhibitory" | "modulatory" | "unknown"


@dataclass(frozen=True, slots=True)
class ParameterisationProfile:
    name: str = "contact-count-linear-lif"
    version: str = "1"
    weight_per_contact: float = 36.0
    max_weight: float = 360.0
    unknown_sign: str = "excitatory"  # or "exclude"
    modulatory_sign: str = "exclude"  # or "excitatory"/"inhibitory"
    min_confidence: float = 0.5
    base_delay_steps: int = 1
    conduction_um_per_step: float | None = 10.0
    synapse_time_constant_ms: float = 5.0
    lif: LIFParameters = field(default_factory=LIFParameters)

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.version.strip():
            raise ValueError("profile requires a name and version")
        if not (math.isfinite(self.weight_per_contact) and self.weight_per_contact > 0):
            raise ValueError("weight_per_contact must be positive")
        if not (math.isfinite(self.max_weight) and self.max_weight >= self.weight_per_contact):
            raise ValueError("max_weight must be >= weight_per_contact")
        if self.unknown_sign not in {"excitatory", "inhibitory", "exclude"}:
            raise ValueError("unknown_sign must be excitatory, inhibitory or exclude")
        if self.modulatory_sign not in {"excitatory", "inhibitory", "exclude"}:
            raise ValueError("modulatory_sign must be excitatory, inhibitory or exclude")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        if self.base_delay_steps < 1:
            raise ValueError("base_delay_steps must be >= 1")
        if self.conduction_um_per_step is not None and self.conduction_um_per_step <= 0:
            raise ValueError("conduction_um_per_step must be positive")

    def assumptions(self) -> list[str]:
        delay = (
            f"delay = {self.base_delay_steps} + floor(soma distance / "
            f"{self.conduction_um_per_step} um) steps (estimated, not measured)"
            if self.conduction_um_per_step else f"delay = {self.base_delay_steps} step (fixed)"
        )
        return [
            f"weight = min({self.max_weight}, {self.weight_per_contact} x contact_count); "
            "contact count is treated as proportional to efficacy (assumption)",
            f"sign from presynaptic identity; unknown -> {self.unknown_sign}; "
            f"modulatory -> {self.modulatory_sign}",
            f"edges with mean contact confidence < {self.min_confidence} are excluded",
            delay,
            "all neurons share one LIF parameter set (no cell-type excitability data)",
            f"exponential synaptic current, tau = {self.synapse_time_constant_ms} ms",
        ]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "version": self.version,
            "weight_per_contact": self.weight_per_contact, "max_weight": self.max_weight,
            "unknown_sign": self.unknown_sign, "modulatory_sign": self.modulatory_sign,
            "min_confidence": self.min_confidence, "base_delay_steps": self.base_delay_steps,
            "conduction_um_per_step": self.conduction_um_per_step,
            "synapse_time_constant_ms": self.synapse_time_constant_ms,
            "lif": {
                "resting_potential_mV": self.lif.resting_potential_mV,
                "threshold_mV": self.lif.threshold_mV,
                "membrane_time_constant_ms": self.lif.membrane_time_constant_ms,
                "refractory_period_ms": self.lif.refractory_period_ms,
            },
            "assumptions": self.assumptions(),
        }


@dataclass(frozen=True, slots=True)
class EdgeMapping:
    pre: str
    post: str
    contact_count: float
    weight: float
    polarity: str
    delay_steps: int
    sign_source: str  # "identity" or "policy:<value>"


@dataclass(slots=True)
class ConnectomeCircuit:
    simulation: NeuralSimulation
    source_graph: str
    source_version: str
    variant: str
    profile: ParameterisationProfile
    edges: tuple[EdgeMapping, ...]
    excluded: dict[str, int]
    regions: dict[str, str | None]

    def manifest(self) -> dict[str, Any]:
        payload = {
            "source_graph": self.source_graph,
            "source_version": self.source_version,
            "variant": self.variant,
            "profile": self.profile.as_dict(),
            "neurons": sorted(self.simulation.neurons),
            "edges": [
                {"pre": e.pre, "post": e.post, "contact_count": e.contact_count,
                 "weight": e.weight, "polarity": e.polarity, "delay_steps": e.delay_steps,
                 "sign_source": e.sign_source}
                for e in self.edges
            ],
            "excluded": dict(sorted(self.excluded.items())),
            "evidence": "simulated",
        }
        payload["checksum"] = canonical_checksum(payload)
        return payload


# ------------------------------------------------------------- controls

CONTROL_VARIANTS = (
    "connectome", "disconnected", "shuffled", "random", "fixed_weight",
    "no_inhibition", "sign_flipped",
)


@dataclass(frozen=True, slots=True)
class ControlEdge:
    pre: str
    post: str
    contact_count: float  # fractional only for the fixed-weight control
    mean_confidence: float
    sign_override: str | None = None


def _edges_of(graph: ConnectomeGraph) -> list[ControlEdge]:
    return [ControlEdge(e.pre, e.post, e.contact_count, e.mean_confidence)
            for e in graph.edges.values()]


def control_graph(
    graph: ConnectomeGraph,
    variant: str,
    *,
    sign_source: SignSource,
    seed: int = 0,
    lesion: str | None = None,
) -> list[ControlEdge]:
    """Return the edge list for a control variant of ``graph``.

    * ``shuffled`` keeps each presynaptic cell's out-degree and contact counts
      but redraws targets (no self-loops, no duplicate pairs).
    * ``random`` keeps the number of edges and the contact-count multiset but
      draws pre and post uniformly.
    * ``fixed_weight`` keeps topology, sets every edge to the mean count.
    * ``no_inhibition`` removes edges from inhibitory cells.
    * ``sign_flipped`` swaps excitatory and inhibitory signs.
    * ``lesion=<id>`` (combined with any variant) removes that cell's edges.
    """
    if variant not in CONTROL_VARIANTS:
        raise ValueError(f"unknown control variant {variant!r}")
    nodes = sorted(graph.nodes)
    edges = _edges_of(graph)
    rng = random.Random(seed)
    if variant == "disconnected":
        edges = []
    elif variant == "shuffled":
        rewired: list[ControlEdge] = []
        for pre in nodes:
            own = [e for e in edges if e.pre == pre]
            candidates = [n for n in nodes if n != pre]
            targets = rng.sample(candidates, k=min(len(own), len(candidates)))
            rewired.extend(ControlEdge(pre, t, e.contact_count, e.mean_confidence)
                           for e, t in zip(own, targets, strict=False))
        edges = rewired
    elif variant == "random":
        pairs = [(a, b) for a in nodes for b in nodes if a != b]
        chosen = rng.sample(pairs, k=min(len(edges), len(pairs)))
        counts = [e.contact_count for e in edges]
        rng.shuffle(counts)
        edges = [ControlEdge(a, b, c, 1.0) for (a, b), c in zip(chosen, counts, strict=False)]
    elif variant == "fixed_weight" and edges:
        mean_count = sum(e.contact_count for e in edges) / len(edges)
        edges = [ControlEdge(e.pre, e.post, mean_count, e.mean_confidence) for e in edges]
    elif variant == "no_inhibition":
        edges = [e for e in edges if sign_source(e.pre) != "inhibitory"]
    elif variant == "sign_flipped":
        flip = {"excitatory": "inhibitory", "inhibitory": "excitatory"}
        edges = [ControlEdge(e.pre, e.post, e.contact_count, e.mean_confidence,
                             sign_override=flip.get(sign_source(e.pre), sign_source(e.pre)))
                 for e in edges]
    if lesion is not None:
        if lesion not in graph.nodes:
            raise KeyError(f"cannot lesion unknown neuron {lesion!r}")
        edges = [e for e in edges if lesion not in (e.pre, e.post)]
    return edges


# ---------------------------------------------------------------- build


def _delay(graph: ConnectomeGraph, pre: str, post: str, profile: ParameterisationProfile) -> int:
    if profile.conduction_um_per_step is None:
        return profile.base_delay_steps
    a = graph.nodes[pre].soma_position
    b = graph.nodes[post].soma_position
    if a is None or b is None:
        return profile.base_delay_steps
    distance = math.dist(a, b)
    return profile.base_delay_steps + int(distance // profile.conduction_um_per_step)


def build_circuit(
    graph: ConnectomeGraph,
    profile: ParameterisationProfile,
    *,
    sign_source: SignSource,
    source_version: str,
    variant: str = "connectome",
    seed: int = 0,
    lesion: str | None = None,
    max_neurons: int = 2_000,
) -> ConnectomeCircuit:
    if not source_version.strip():
        raise ValueError("source_version is required so the circuit can be traced")
    if len(graph.nodes) > max_neurons:
        raise ValueError("graph exceeds the circuit neuron budget; extract a subgraph first")
    edges = control_graph(graph, variant, sign_source=sign_source, seed=seed, lesion=lesion)
    simulation = NeuralSimulation(max_neurons=max_neurons,
                                  max_synapses=max(1, len(edges)),
                                  max_pending_events=50_000)
    for neuron_id in sorted(graph.nodes):
        simulation.add_neuron(LIFNeuron(neuron_id, profile.lif))
    excluded = {"low_confidence": 0, "unknown_sign": 0, "modulatory": 0}
    mappings: list[EdgeMapping] = []
    for edge in sorted(edges, key=lambda e: (e.pre, e.post)):
        if edge.mean_confidence < profile.min_confidence:
            excluded["low_confidence"] += 1
            continue
        sign = edge.sign_override or sign_source(edge.pre)
        origin = "identity"
        if sign == "modulatory":
            sign, origin = profile.modulatory_sign, f"policy:{profile.modulatory_sign}"
            if sign == "exclude":
                excluded["modulatory"] += 1
                continue
        if sign == UNKNOWN or sign not in {"excitatory", "inhibitory"}:
            sign, origin = profile.unknown_sign, f"policy:{profile.unknown_sign}"
            if sign == "exclude":
                excluded["unknown_sign"] += 1
                continue
        weight = min(profile.max_weight, profile.weight_per_contact * edge.contact_count)
        delay = _delay(graph, edge.pre, edge.post, profile)
        simulation.add_synapse(Synapse(
            identifier=f"{edge.pre}->{edge.post}", source=edge.pre, target=edge.post,
            weight=round(weight, 9), polarity=Polarity(sign), delay_steps=delay,
            time_constant_ms=profile.synapse_time_constant_ms,
            maximum_weight=profile.max_weight,
        ))
        mappings.append(EdgeMapping(edge.pre, edge.post, edge.contact_count,
                                    round(weight, 9), sign, delay, origin))
    return ConnectomeCircuit(
        simulation=simulation, source_graph=str(graph.specimen), source_version=source_version,
        variant=variant if lesion is None else f"{variant}+lesion:{lesion}", profile=profile,
        edges=tuple(mappings), excluded=excluded,
        regions={n: graph.nodes[n].region for n in sorted(graph.nodes)},
    )


# ------------------------------------------------------------ experiment


@dataclass(frozen=True, slots=True)
class TransferTask:
    """Drive ``input_region`` at several levels; read ``readout_region`` spikes."""

    input_region: str = "input"
    readout_region: str = "hub"
    drive_levels: tuple[float, ...] = (0.0, 18.0, 24.0, 32.0, 40.0)
    stimulus_steps: int = 100
    post_steps: int = 100

    def __post_init__(self) -> None:
        if len(self.drive_levels) < 2 or self.stimulus_steps < 1 or self.post_steps < 0:
            raise ValueError("task needs >= 2 drive levels and a positive stimulus window")


def _spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    def ranks(values: Sequence[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        result = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                result[order[k]] = (i + j) / 2
            i = j + 1
        return result

    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sx = math.sqrt(sum((v - mx) ** 2 for v in rx))
    sy = math.sqrt(sum((v - my) ** 2 for v in ry))
    if sx == 0 or sy == 0:
        return None
    return round(sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True)) / (sx * sy), 6)


def run_transfer_experiment(circuit: ConnectomeCircuit, task: TransferTask) -> dict[str, Any]:
    inputs = [n for n, r in circuit.regions.items() if r == task.input_region]
    readout = [n for n, r in circuit.regions.items() if r == task.readout_region]
    if not inputs or not readout:
        raise ValueError("task regions are not present in the circuit")
    per_level: list[dict[str, Any]] = []
    for level in task.drive_levels:
        sim = circuit.simulation
        sim.reset()
        drive = {n: level for n in inputs}
        stim_spikes: dict[str, int] = dict.fromkeys(sim.neurons, 0)
        post_spikes: dict[str, int] = dict.fromkeys(sim.neurons, 0)
        first_readout: int | None = None
        peak = 0
        for step in range(task.stimulus_steps + task.post_steps):
            result = sim.step(drive if step < task.stimulus_steps else None)
            peak = max(peak, len(result.spikes))
            bucket = stim_spikes if step < task.stimulus_steps else post_spikes
            for neuron_id in result.spikes:
                bucket[neuron_id] += 1
                if first_readout is None and neuron_id in readout:
                    first_readout = step
        per_level.append({
            "drive": level,
            "input_spikes": sum(stim_spikes[n] for n in inputs),
            "readout_spikes": sum(stim_spikes[n] for n in readout),
            "post_stimulus_spikes": sum(post_spikes.values()),
            "first_readout_spike_step": first_readout,
            "peak_spikes_per_step": peak,
            "dropped_events": sim.events_dropped,
        })
    top = per_level[-1]
    total_input = top["input_spikes"]
    return {
        "variant": circuit.variant,
        "levels": per_level,
        "transfer_spearman": _spearman([p["drive"] for p in per_level],
                                       [p["readout_spikes"] for p in per_level]),
        "gain_at_max_drive": round(top["readout_spikes"] / total_input, 6) if total_input else None,
        "latency_at_max_drive": top["first_readout_spike_step"],
        "spontaneous_spikes": per_level[0]["input_spikes"] + per_level[0]["readout_spikes"]
        + per_level[0]["post_stimulus_spikes"] if task.drive_levels[0] == 0 else None,
        "post_stimulus_spikes_at_max": top["post_stimulus_spikes"],
        "bounded": all(p["dropped_events"] == 0 for p in per_level),
    }


def sign_from_mapping(mapping: Mapping[str, str]) -> SignSource:
    return lambda neuron_id: mapping.get(neuron_id, UNKNOWN)


def sign_from_annotations(
    annotations: Mapping[str, IdentityAnnotation],
    sign_map: SignMap,
    *,
    min_probability: float = 0.7,
) -> SignSource:
    """Sign from each cell's transmitter prediction via a named sign map."""

    def source(neuron_id: str) -> str:
        annotation = annotations.get(neuron_id)
        if annotation is None:
            return UNKNOWN
        return functional_sign(annotation.transmitter, sign_map, min_probability=min_probability)

    return source


def evaluate_circuit_controls(
    graph: ConnectomeGraph,
    *,
    sign_source: SignSource,
    source_version: str,
    profile: ParameterisationProfile | None = None,
    task: TransferTask | None = None,
    seeds: Sequence[int] = tuple(range(10)),
    lesions: Sequence[str] = (),
) -> dict[str, Any]:
    """Run the connectome circuit against every control on a fixed task."""
    profile = profile or ParameterisationProfile()
    task = task or TransferTask()

    def run(variant: str, seed: int = 0, lesion: str | None = None) -> dict[str, Any]:
        circuit = build_circuit(graph, profile, sign_source=sign_source,
                                source_version=source_version, variant=variant, seed=seed,
                                lesion=lesion)
        result = run_transfer_experiment(circuit, task)
        result["circuit_checksum"] = circuit.manifest()["checksum"]
        return result

    reference = run("connectome")
    reference_gain = reference["gain_at_max_drive"] or 0.0
    controls: dict[str, Any] = {}
    for variant in CONTROL_VARIANTS[1:]:
        if variant in {"shuffled", "random"}:
            runs = [run(variant, seed) for seed in seeds]
            gains = sorted(r["gain_at_max_drive"] or 0.0 for r in runs)
            middle = len(gains) // 2
            median = gains[middle] if len(gains) % 2 else (gains[middle - 1] + gains[middle]) / 2
            controls[variant] = {
                "seeds": list(seeds),
                "gains": [r["gain_at_max_drive"] for r in runs],
                "median_gain": round(median, 6),
                "fraction_at_or_above_connectome": round(
                    sum(g >= reference_gain for g in gains) / len(gains), 6),
            }
        else:
            controls[variant] = run(variant)
    lesion_results = {neuron: run("connectome", lesion=neuron) for neuron in lesions}
    return {
        "benchmark": "connectome-circuit-transfer",
        "source_graph": str(graph.specimen),
        "source_version": source_version,
        "profile": profile.as_dict(),
        "task": {
            "input_region": task.input_region, "readout_region": task.readout_region,
            "drive_levels": list(task.drive_levels), "stimulus_steps": task.stimulus_steps,
            "post_steps": task.post_steps,
            "gain": "readout spikes / input spikes during stimulus at maximum drive",
        },
        "connectome": reference,
        "controls": controls,
        "lesions": lesion_results,
        "evidence": "simulated",
    }


def fit_cell_type_parameters(
    graph: ConnectomeGraph,
    *,
    sign_source: SignSource,
    source_version: str,
    train_task: TransferTask,
    heldout_task: TransferTask,
    candidate_weights: Sequence[float] = (24.0, 36.0, 48.0, 60.0),
    base_profile: ParameterisationProfile | None = None,
) -> dict[str, Any]:
    """Fit weight_per_contact strictly on train_task, then evaluate on heldout_task.

    Implements M5 follow-up parameter fitting with disjoint stimulus sets so
    held-out circuit gain is never used to choose parameters.
    """
    if not candidate_weights or any(w <= 0 for w in candidate_weights):
        raise ValueError("candidate_weights must be positive")
    template = base_profile or ParameterisationProfile()
    best_weight = template.weight_per_contact
    best_train_score = (-1.0, -1.0)
    best_train_result: dict[str, Any] | None = None

    for weight in candidate_weights:
        profile = ParameterisationProfile(
            name=f"{template.name}-fitted",
            version=template.version,
            weight_per_contact=float(weight),
            max_weight=max(template.max_weight, float(weight) * 10.0),
            unknown_sign=template.unknown_sign,
            modulatory_sign=template.modulatory_sign,
            min_confidence=template.min_confidence,
            base_delay_steps=template.base_delay_steps,
            conduction_um_per_step=template.conduction_um_per_step,
            synapse_time_constant_ms=template.synapse_time_constant_ms,
            lif=template.lif,
        )
        circuit = build_circuit(graph, profile, sign_source=sign_source, source_version=source_version)
        train_eval = run_transfer_experiment(circuit, train_task)
        spearman = float(train_eval["transfer_spearman"] or 0.0)
        gain = float(train_eval["gain_at_max_drive"] or 0.0)
        # Prefer bounded gain close to 1.0 with highest monotonic rank transfer.
        score = (spearman, -abs(gain - 1.0))
        if best_train_result is None or score > best_train_score:
            best_train_score = score
            best_weight = float(weight)
            best_train_result = train_eval

    fitted_profile = ParameterisationProfile(
        name=f"{template.name}-fitted",
        version=template.version,
        weight_per_contact=best_weight,
        max_weight=max(template.max_weight, best_weight * 10.0),
        unknown_sign=template.unknown_sign,
        modulatory_sign=template.modulatory_sign,
        min_confidence=template.min_confidence,
        base_delay_steps=template.base_delay_steps,
        conduction_um_per_step=template.conduction_um_per_step,
        synapse_time_constant_ms=template.synapse_time_constant_ms,
        lif=template.lif,
    )
    heldout_report = evaluate_circuit_controls(
        graph,
        sign_source=sign_source,
        source_version=source_version,
        profile=fitted_profile,
        task=heldout_task,
        seeds=(0, 1, 2),
    )
    return {
        "fitted_weight_per_contact": best_weight,
        "train_result": best_train_result,
        "heldout_evaluation": heldout_report,
        "evidence": "simulated",
    }
