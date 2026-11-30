"""Integrated, bounded computational models for seven brain-system research gaps.

These deterministic models are research abstractions, not biologically faithful
simulations. Every state store and numerical loop is bounded. Dataset validation
is provenance-aware and deliberately does not label synthetic fixtures as real data.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import StrEnum
import math
from collections.abc import Iterable, Mapping, Sequence


def _unit(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return float(value)


def _vector(values: Sequence[float], *, maximum: int = 64) -> tuple[float, ...]:
    if not 1 <= len(values) <= maximum:
        raise ValueError(f"vector length must be in [1, {maximum}]")
    if any(isinstance(value, bool) for value in values):
        raise ValueError("vector values must be numeric, not boolean")
    result = tuple(float(value) for value in values)
    if any(not math.isfinite(value) for value in result):
        raise ValueError("vector values must be finite")
    return result


@dataclass(frozen=True, slots=True)
class BrainResearchCycle:
    sequence: int
    cortical_activity: dict[str, tuple[float, ...]]
    thalamic_gates: dict[str, float]
    hippocampal: Mapping[str, object]
    basal_ganglia: Mapping[str, object]
    cerebellar: Mapping[str, object]
    sleep: Mapping[str, object]


class RecurrentCortex:
    """Five coupled excitatory/inhibitory cortical fields with delayed projections."""

    AREAS = ("visual", "auditory", "somatosensory", "association", "prefrontal")

    def __init__(self, *, units_per_area: int = 12, history: int = 128) -> None:
        if not 4 <= units_per_area <= 32 or not 1 <= history <= 4096:
            raise ValueError("invalid cortical dimensions")
        self.units = units_per_area
        self.activity = {area: [0.0] * units_per_area for area in self.AREAS}
        self.inhibition = {area: [0.0] * units_per_area for area in self.AREAS}
        self.history: deque[dict[str, tuple[float, ...]]] = deque(maxlen=history)
        self._pending: deque[tuple[str, tuple[float, ...]]] = deque(maxlen=history * 4)
        self.steps = 0

    def step(self, inputs: dict[str, Sequence[float]], *, gain: float = 1.0) -> dict[str, tuple[float, ...]]:
        gain = _unit(gain, "gain")
        if set(inputs) - set(self.AREAS):
            raise ValueError("unknown cortical area")
        external = {area: [0.0] * self.units for area in self.AREAS}
        for area, values in inputs.items():
            vals = _vector(values)
            for i, value in enumerate(vals[:self.units]):
                external[area][i] = math.tanh(value) * gain
        # Delayed long-range corticocortical projections are delivered one cycle later.
        delivered = list(self._pending)
        self._pending.clear()
        for target, values in delivered:
            for i, value in enumerate(values[:self.units]):
                external[target][i] += 0.18 * value
        previous = {area: tuple(values) for area, values in self.activity.items()}
        next_activity: dict[str, list[float]] = {}
        for index, area in enumerate(self.AREAS):
            old = previous[area]
            updated = []
            for i in range(self.units):
                recurrent = 0.52 * old[i] + 0.16 * old[(i - 1) % self.units] + 0.16 * old[(i + 1) % self.units]
                excitatory = 0.20 * previous[self.AREAS[(index - 1) % len(self.AREAS)]][i]
                inhibitory = 0.22 * self.inhibition[area][i]
                value = math.tanh(external[area][i] + recurrent + excitatory - inhibitory)
                updated.append(value)
            next_activity[area] = updated
        for area in self.AREAS:
            self.inhibition[area] = [
                min(1.0, 0.85 * old + 0.15 * abs(value))
                for old, value in zip(self.inhibition[area], next_activity[area], strict=True)
            ]
            self.activity[area] = next_activity[area]
        for source, target in zip(self.AREAS, self.AREAS[1:], strict=False):
            self._pending.append((target, tuple(next_activity[source])))
        self.steps += 1
        result = {area: tuple(values) for area, values in self.activity.items()}
        self.history.append(result)
        return result

    def snapshot(self) -> dict[str, object]:
        return {"areas": len(self.AREAS), "units_per_area": self.units, "steps": self.steps,
                "history": len(self.history), "pending_projections": len(self._pending),
                "mean_activity": {a: sum(v) / len(v) for a, v in self.activity.items()}}

    def reset(self) -> None:
        for area in self.AREAS:
            self.activity[area] = [0.0] * self.units
            self.inhibition[area] = [0.0] * self.units
        self.history.clear()
        self._pending.clear()
        self.steps = 0


class ThalamicRelayNetwork:
    """Interacting first-order sensory, association and reticular relay nuclei."""

    NUCLEI = ("LGN", "MGN", "VPL", "VPM", "pulvinar", "mediodorsal", "reticular")

    def __init__(self) -> None:
        self.gates = {name: 0.5 for name in self.NUCLEI}
        self.activity = {name: 0.0 for name in self.NUCLEI}
        self.cycles = 0

    def route(self, modality: str, salience: float, arousal: float = 0.5) -> dict[str, float]:
        salience, arousal = _unit(salience, "salience"), _unit(arousal, "arousal")
        targets = {"vision": "LGN", "audition": "MGN", "touch": "VPL",
                   "proprioception": "VPL", "face_touch": "VPM"}
        relay = targets.get(modality, "pulvinar")
        for name in self.NUCLEI:
            self.activity[name] *= 0.75
        self.activity[relay] = min(1.0, 0.65 * self.activity[relay] + 0.35 * salience)
        self.activity["pulvinar"] = min(1.0, self.activity["pulvinar"] + 0.12 * salience)
        self.activity["mediodorsal"] = min(1.0, self.activity["mediodorsal"] + 0.10 * arousal)
        # Reticular inhibition implements a bounded competition between relay channels.
        self.activity["reticular"] = min(1.0, 0.55 * self.activity["reticular"] + 0.25 * (1.0 - arousal))
        for name in self.NUCLEI:
            target = min(1.0, max(0.05, 0.25 + 0.55 * self.activity[name] + 0.20 * arousal))
            self.gates[name] = min(1.0, max(0.05, 0.8 * self.gates[name] + 0.2 * target))
        self.gates[relay] = min(1.0, self.gates[relay] * (1.0 - 0.25 * self.activity["reticular"]))
        self.cycles += 1
        return dict(self.gates)

    def snapshot(self) -> dict[str, object]:
        return {"nuclei": dict(self.gates), "activity": dict(self.activity), "cycles": self.cycles}

    def reset(self) -> None:
        self.gates = {name: 0.5 for name in self.NUCLEI}
        self.activity = {name: 0.0 for name in self.NUCLEI}
        self.cycles = 0


@dataclass(frozen=True, slots=True)
class HippocampalTrace:
    pattern: tuple[float, ...]
    separated: tuple[int, ...]
    label: str


class HippocampalMemory:
    """Dentate-like sparse coding plus recurrent CA3 completion and CA1 mismatch."""

    def __init__(self, *, capacity: int = 256, sparsity: int = 4) -> None:
        if not 1 <= capacity <= 4096 or not 1 <= sparsity <= 16:
            raise ValueError("invalid hippocampal capacity or sparsity")
        self.capacity, self.sparsity = capacity, sparsity
        self.traces: deque[HippocampalTrace] = deque(maxlen=capacity)
        self.encodings = 0
        self.completions = 0

    def _separate(self, pattern: tuple[float, ...]) -> tuple[int, ...]:
        # Fixed deterministic projection: different nearby inputs select different sparse cells.
        scores = [sum(value * math.sin((i + 1) * (j + 1) * 1.618)
                      for j, value in enumerate(pattern)) for i in range(32)]
        return tuple(sorted(sorted(range(32), key=lambda i: scores[i], reverse=True)[:self.sparsity]))

    def encode(self, values: Sequence[float], label: str) -> tuple[int, ...]:
        pattern = _vector(values)
        if not label.strip() or len(label) > 128:
            raise ValueError("label must contain 1..128 characters")
        separated = self._separate(pattern)
        self.traces.append(HippocampalTrace(pattern, separated, label))
        self.encodings += 1
        return separated

    def complete(self, cue: Sequence[float]) -> dict[str, object]:
        query = _vector(cue)
        if not self.traces:
            return {"label": None, "similarity": 0.0, "separated_cells": self._separate(query), "mismatch": 1.0}
        def similarity(trace: HippocampalTrace) -> float:
            n = min(len(query), len(trace.pattern))
            left, right = query[:n], trace.pattern[:n]
            denom = math.sqrt(sum(x*x for x in left) * sum(x*x for x in right))
            return sum(x*y for x, y in zip(left, right, strict=True)) / denom if denom else 0.0
        best = max(self.traces, key=similarity)
        score = max(0.0, min(1.0, similarity(best)))
        self.completions += 1
        return {"label": best.label if score >= 0.15 else None, "similarity": score,
                "separated_cells": self._separate(query), "mismatch": 1.0 - score,
                "pattern_separation_distance": len(set(self._separate(query)) ^ set(best.separated))}

    def snapshot(self) -> dict[str, int]:
        return {"stored_patterns": len(self.traces), "capacity": self.capacity,
                "encodings": self.encodings, "completions": self.completions}

    def reset(self) -> None:
        self.traces.clear()
        self.encodings = self.completions = 0


class BasalGangliaLoop:
    """D1/direct and D2/indirect action channels with STN-GPi competition."""

    def __init__(self, actions: Sequence[str] = ("orient", "approach", "hold")) -> None:
        if not 2 <= len(actions) <= 16 or len(set(actions)) != len(actions):
            raise ValueError("actions must be 2..16 unique names")
        self.actions = tuple(actions)
        self.values = {name: 0.0 for name in self.actions}
        self.dopamine_error = 0.0
        self.updates = 0

    def select(self, state_value: float = 0.0) -> dict[str, object]:
        if not math.isfinite(state_value):
            raise ValueError("state_value must be finite")
        direct = {a: max(0.0, self.values[a]) for a in self.actions}
        indirect = {a: max(0.0, -self.values[a]) for a in self.actions}
        stn = 0.15 + 0.1 * sum(direct.values()) / len(self.actions)
        output = {a: direct[a] - indirect[a] - stn for a in self.actions}
        chosen = max(self.actions, key=lambda a: output[a])
        return {"action": chosen, "direct_pathway": direct, "indirect_pathway": indirect,
                "stn_drive": stn, "gpi_output": output, "state_value": state_value}

    def learn(self, action: str, reward: float, *, baseline: float = 0.0, rate: float = 0.15) -> float:
        if action not in self.values or not all(math.isfinite(v) for v in (reward, baseline, rate)) or not 0 < rate <= 1:
            raise ValueError("invalid basal-ganglia learning input")
        self.dopamine_error = max(-2.0, min(2.0, reward - baseline))
        self.values[action] = max(-2.0, min(2.0, self.values[action] + rate * self.dopamine_error))
        self.updates += 1
        return self.dopamine_error

    def snapshot(self) -> dict[str, object]:
        return {"values": dict(self.values), "prediction_error": self.dopamine_error, "updates": self.updates}

    def reset(self) -> None:
        self.values = {name: 0.0 for name in self.actions}
        self.dopamine_error = 0.0
        self.updates = 0


class CerebellarLearningLoop:
    """Granule/parallel-fibre eligibility traces and climbing-fibre error teaching."""

    def __init__(self, *, features: int = 16, actions: int = 3) -> None:
        if not 2 <= features <= 64 or not 2 <= actions <= 16:
            raise ValueError("invalid cerebellar dimensions")
        self.weights = [[0.0] * features for _ in range(actions)]
        self.eligibility = [[0.0] * features for _ in range(actions)]
        self.observations = 0
        self.last_error = 0.0

    def predict(self, action_index: int, features: Sequence[float]) -> float:
        vector = _vector(features, maximum=64)
        if not 0 <= action_index < len(self.weights):
            raise ValueError("unknown action index")
        return sum(w*x for w, x in zip(self.weights[action_index], (vector + (0.0,) * 64)[:len(self.weights[action_index])], strict=True))

    def observe(self, action_index: int, features: Sequence[float], target: float, *, rate: float = 0.08) -> dict[str, float]:
        vector = _vector(features, maximum=64)
        if not 0 <= action_index < len(self.weights) or not math.isfinite(target) or not 0 < rate <= 1:
            raise ValueError("invalid cerebellar feedback")
        padded = (vector + (0.0,) * 64)[:len(self.weights[action_index])]
        predicted = self.predict(action_index, vector)
        error = max(-2.0, min(2.0, target - predicted))
        for i, value in enumerate(padded):
            self.eligibility[action_index][i] = 0.85 * self.eligibility[action_index][i] + value
            self.weights[action_index][i] = max(-2.0, min(2.0,
                self.weights[action_index][i] + rate * error * self.eligibility[action_index][i]))
        self.observations += 1
        self.last_error = error
        return {"prediction": predicted, "target": target, "error": error}

    def snapshot(self) -> dict[str, object]:
        return {"observations": self.observations, "last_error": self.last_error,
                "weight_count": sum(len(row) for row in self.weights)}

    def reset(self) -> None:
        for row in self.weights + self.eligibility:
            for i in range(len(row)):
                row[i] = 0.0
        self.observations, self.last_error = 0, 0.0


class SleepStage(StrEnum):
    WAKE = "wake"
    NREM1 = "nrem1"
    NREM2 = "nrem2"
    NREM3 = "nrem3"
    REM = "rem"


class SleepConsolidator:
    """Stage-gated replay with slow-wave, spindle and ripple-inspired timing windows."""

    def __init__(self, *, capacity: int = 128, consent: bool = False) -> None:
        if not 1 <= capacity <= 4096:
            raise ValueError("capacity must be in [1, 4096]")
        self.replay: deque[tuple[float, ...]] = deque(maxlen=capacity)
        self.consent = bool(consent)
        self.stage = SleepStage.WAKE
        self.cycles = 0
        self.consolidated = 0
        self.cortical_strength = 0.0
        self.phase = 0

    def record(self, pattern: Sequence[float]) -> None:
        self.replay.append(_vector(pattern))

    def cycle(self, stage: SleepStage, *, hippocampal_strength: float = 0.5) -> dict[str, object]:
        if not isinstance(stage, SleepStage):
            raise ValueError("stage must be a SleepStage")
        strength = _unit(hippocampal_strength, "hippocampal_strength")
        self.stage = stage
        self.phase = (self.phase + 1) % 4
        replayed = 0
        if self.consent and self.replay and stage in (SleepStage.NREM2, SleepStage.NREM3, SleepStage.REM):
            replayed = min(len(self.replay), 4 if stage == SleepStage.NREM3 else 2 if stage == SleepStage.NREM2 else 1)
            gain = {SleepStage.NREM2: 0.025, SleepStage.NREM3: 0.05, SleepStage.REM: 0.015}[stage]
            self.cortical_strength = min(1.0, self.cortical_strength + gain * strength * replayed)
            self.consolidated += replayed
        self.cycles += 1
        return {"stage": stage.value, "slow_oscillation_phase": self.phase,
                "spindle_window": stage == SleepStage.NREM2 and self.phase in (1, 2),
                "ripple_window": stage == SleepStage.NREM3 and self.phase == 0,
                "replayed": replayed, "cortical_strength": self.cortical_strength}

    def snapshot(self) -> dict[str, object]:
        return {"stage": self.stage.value, "queued_patterns": len(self.replay),
                "consent": self.consent, "cycles": self.cycles,
                "consolidated": self.consolidated, "cortical_strength": self.cortical_strength}

    def reset(self) -> None:
        self.replay.clear()
        self.stage, self.cycles, self.consolidated = SleepStage.WAKE, 0, 0
        self.cortical_strength, self.phase = 0.0, 0


@dataclass(frozen=True, slots=True)
class NeuralActivityRecord:
    """One timestamped observation imported from a documented external dataset."""
    timestamp: float
    unit_id: str
    activity: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.timestamp) or self.timestamp < 0 or not self.unit_id:
            raise ValueError("invalid activity record identity or timestamp")
        if not math.isfinite(self.activity):
            raise ValueError("activity must be finite")


@dataclass(frozen=True, slots=True)
class ConnectomeEdge:
    source: str
    target: str
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.source or not self.target or self.source == self.target:
            raise ValueError("connectome edge requires distinct endpoints")
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("connectome weight must be positive and finite")


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    dataset_id: str
    species: str
    source_url: str
    license: str
    modality: str
    citation: str

    def __post_init__(self) -> None:
        if not all(value.strip() for value in (self.dataset_id, self.species, self.source_url,
                                                self.license, self.modality, self.citation)):
            raise ValueError("dataset provenance fields are mandatory")
        if not self.source_url.startswith(("https://", "http://")):
            raise ValueError("dataset source_url must be an HTTP(S) URL")


class NeuralDatasetValidator:
    """Validate provenance and compare model traces to externally supplied observations."""

    @staticmethod
    def validate_activity(manifest: DatasetManifest, records: Iterable[NeuralActivityRecord]) -> dict[str, object]:
        values = tuple(records)
        if not values:
            raise ValueError("at least one activity record is required")
        if len(values) > 1_000_000:
            raise ValueError("activity dataset exceeds one million records")
        if any(not isinstance(item, NeuralActivityRecord) for item in values):
            raise ValueError("all activity rows must be NeuralActivityRecord")
        ordered = sorted(values, key=lambda item: (item.timestamp, item.unit_id))
        return {"dataset_id": manifest.dataset_id, "species": manifest.species,
                "records": len(ordered), "units": len({item.unit_id for item in ordered}),
                "time_span": ordered[-1].timestamp - ordered[0].timestamp,
                "provenance_complete": True}

    @staticmethod
    def validate_connectome(manifest: DatasetManifest, edges: Iterable[ConnectomeEdge]) -> dict[str, object]:
        values = tuple(edges)
        if not values or len(values) > 2_000_000:
            raise ValueError("connectome must contain 1..2,000,000 edges")
        if any(not isinstance(item, ConnectomeEdge) for item in values):
            raise ValueError("all edges must be ConnectomeEdge")
        unique = {(item.source, item.target) for item in values}
        if len(unique) != len(values):
            raise ValueError("duplicate directed connectome edge")
        nodes = {node for item in values for node in (item.source, item.target)}
        return {"dataset_id": manifest.dataset_id, "species": manifest.species,
                "edges": len(values), "nodes": len(nodes), "provenance_complete": True}

    @staticmethod
    def compare_activity(observed: Sequence[float], predicted: Sequence[float]) -> dict[str, float]:
        left, right = _vector(observed, maximum=1_000_000), _vector(predicted, maximum=1_000_000)
        if len(left) != len(right):
            raise ValueError("observed and predicted activity lengths must match")
        mae = sum(abs(a-b) for a, b in zip(left, right, strict=True)) / len(left)
        mean_a, mean_b = sum(left)/len(left), sum(right)/len(right)
        numerator = sum((a-mean_a)*(b-mean_b) for a, b in zip(left, right, strict=True))
        denom = math.sqrt(sum((a-mean_a)**2 for a in left) * sum((b-mean_b)**2 for b in right))
        correlation = numerator / denom if denom else 0.0
        return {"mean_absolute_error": mae, "pearson_correlation": correlation}

    @staticmethod
    def compare_connectomes(reference: Iterable[ConnectomeEdge], model: Iterable[ConnectomeEdge]) -> dict[str, float]:
        reference_edges, model_edges = tuple(reference), tuple(model)
        if len(reference_edges) > 2_000_000 or len(model_edges) > 2_000_000:
            raise ValueError("connectome comparison exceeds two million edges")
        expected = {(e.source, e.target) for e in reference_edges}
        actual = {(e.source, e.target) for e in model_edges}
        if not expected or not actual:
            raise ValueError("both connectomes must contain edges")
        true_positive = len(expected & actual)
        precision = true_positive / len(actual)
        recall = true_positive / len(expected)
        return {"edge_precision": precision, "edge_recall": recall,
                "edge_f1": 2*precision*recall/(precision+recall) if precision+recall else 0.0}


class DistributedBrain:
    """Single bounded entry point integrating all seven research subsystems."""

    def __init__(self, *, sleep_replay_consent: bool = False) -> None:
        self.cortex = RecurrentCortex()
        self.thalamus = ThalamicRelayNetwork()
        self.hippocampus = HippocampalMemory()
        self.basal_ganglia = BasalGangliaLoop()
        self.cerebellum = CerebellarLearningLoop()
        self.sleep = SleepConsolidator(consent=sleep_replay_consent)
        self.sequence = 0

    def process(self, modality: str, features: Sequence[float], *, salience: float = 0.5,
                arousal: float = 0.5, action_index: int = 0, reward: float | None = None) -> BrainResearchCycle:
        vector = _vector(features)
        gates = self.thalamus.route(modality, salience, arousal)
        area = {"vision": "visual", "audition": "auditory", "touch": "somatosensory",
                "proprioception": "somatosensory"}.get(modality, "association")
        cortical = self.cortex.step({area: vector}, gain=gates.get(
            {"vision":"LGN","audition":"MGN","touch":"VPL","proprioception":"VPL"}.get(modality, "pulvinar"), 0.5))
        self.hippocampus.encode(vector, f"event-{self.sequence}")
        hippocampal = self.hippocampus.complete(vector)
        basal = self.basal_ganglia.select()
        if reward is not None:
            self.basal_ganglia.learn(str(basal["action"]), reward)
        predicted = self.cerebellum.predict(action_index, vector)
        cerebellar = {"prediction": predicted, "observations": self.cerebellum.observations}
        self.sleep.record(vector)
        sleep = self.sleep.snapshot()
        self.sequence += 1
        return BrainResearchCycle(self.sequence, cortical, gates, hippocampal, basal, cerebellar, sleep)

    def learn_feedback(self, features: Sequence[float], reward: float, *, action_index: int = 0) -> dict[str, float]:
        """Close the action/reward loop through striatal value and cerebellar error learning."""
        if not math.isfinite(reward):
            raise ValueError("reward must be finite")
        prediction_error = self.basal_ganglia.learn(
            self.basal_ganglia.actions[action_index], reward
        ) if 0 <= action_index < len(self.basal_ganglia.actions) else None
        if prediction_error is None:
            raise ValueError("unknown action index")
        cerebellar = self.cerebellum.observe(action_index, features, reward)
        return {"basal_ganglia_prediction_error": prediction_error,
                "cerebellar_prediction_error": cerebellar["error"]}

    def sleep_cycle(self, stage: SleepStage, *, hippocampal_strength: float = 0.5) -> dict[str, object]:
        return self.sleep.cycle(stage, hippocampal_strength=hippocampal_strength)

    def snapshot(self) -> dict[str, object]:
        return {"sequence": self.sequence, "cortex": self.cortex.snapshot(),
                "thalamus": self.thalamus.snapshot(), "hippocampus": self.hippocampus.snapshot(),
                "basal_ganglia": self.basal_ganglia.snapshot(),
                "cerebellum": self.cerebellum.snapshot(), "sleep": self.sleep.snapshot(),
                "biological_equivalence": False}

    def reset(self) -> None:
        self.cortex.reset()
        self.thalamus.reset()
        self.hippocampus.reset()
        self.basal_ganglia.reset()
        self.cerebellum.reset()
        self.sleep.reset()
        self.sequence = 0
