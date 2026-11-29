"""Integrated loop: consented perception -> attention -> memory -> learning -> recall.

``PerceptualLearner`` composes existing subsystems without duplicating them:

* :class:`PerceptionService` gives consent gating, rate limits, prediction
  error, episodic memory writes and runtime projection;
* the attended object (salience focus) becomes a compact feature vector;
* :class:`ComplementaryLearningSystem` holds the episodic store, slow
  learner and sleep replay;
* owner labels enter as ``user_provided`` evidence, and model guesses never
  become training labels.

Task (procedural): learn the owner's category for the attended object
("warm", "cool" or "neutral" by colour) from a few labelled scenes, then
recall it for held-out scenes with new positions and sizes, immediately and
after a delay, with and without sleep consolidation.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Any

from artificial_human.learning.complementary import (
    CLSConfig,
    ComplementaryLearningSystem,
    EvidenceKind,
    Recall,
)
from artificial_human.neural.local_media import LocalMediaAdapter
from artificial_human.neural.sensory import SensoryModality
from artificial_human.perception.benchmark import render_scene
from artificial_human.perception.service import PerceptionService, PerceptualObservation
from artificial_human.perception.vision import PALETTE

COLOURS = tuple(PALETTE)
SHAPES = ("rectangular", "rounded", "irregular")
LABELS = ("warm", "cool", "neutral")
CATEGORY = {"red": "warm", "orange": "warm", "yellow": "warm", "magenta": "warm",
            "green": "cool", "blue": "cool", "cyan": "cool", "white": "neutral"}
N_FEATURES = len(COLOURS) + len(SHAPES) + 3


def focus_features(observation: PerceptualObservation) -> tuple[float, ...] | None:
    scene = observation.analysis
    focus = scene.get("attention_focus")
    if focus is None:
        return None
    obj = next(o for o in scene["objects"] if o["object_id"] == focus)
    colour = [1.0 if obj["colour"] == c else 0.0 for c in COLOURS]
    shape = [1.0 if obj["shape"] == s else 0.0 for s in SHAPES]
    return (*colour, *shape, obj["centroid"][0], obj["centroid"][1],
            min(1.0, obj["area_fraction"] * 10))


@dataclass(slots=True)
class PerceptualLearner:
    perception: PerceptionService
    learning: ComplementaryLearningSystem
    runtime_events: int = 0
    memory_traces: int = 0

    def observe(self, rgb24: bytes, *, width: int, height: int, timestamp: int,
                owner_label: str | None = None) -> tuple[PerceptualObservation, Recall | None]:
        observation = self.perception.perceive_image(rgb24, width=width, height=height,
                                                     timestamp=timestamp)
        self.runtime_events += bool(observation.runtime_accepted)
        self.memory_traces += observation.memory_trace_id is not None
        features = focus_features(observation)
        if features is None:
            return observation, None
        if owner_label is not None:
            if owner_label not in LABELS:
                raise ValueError(f"label must be one of {LABELS}")
            self.learning.experience(features, LABELS.index(owner_label),
                                     source="owner-label", evidence=EvidenceKind.USER_PROVIDED)
            return observation, None
        return observation, self.learning.recall(features)


def _scene(rng: random.Random, colour: str) -> bytes:
    size = rng.randint(8, 16)
    spec = {"colour": colour, "shape": rng.choice(["rectangle", "disc"]), "size": size,
            "x0": rng.randint(1, 63 - size), "y0": rng.randint(1, 47 - size)}
    return render_scene(0, objects=[spec], background=(rng.randint(5, 35),) * 3)[0]


def _accuracy(learner: PerceptualLearner, items: list[tuple[str, bytes]], t0: int) -> float:
    correct = 0
    for index, (colour, rgb) in enumerate(items):
        _, recall = learner.observe(rgb, width=64, height=48, timestamp=t0 + 200 * (index + 1))
        correct += recall is not None and recall.label is not None and \
            LABELS[recall.label] == CATEGORY[colour]
    return correct / len(items)


def run_integration_eval(seeds: tuple[int, ...] = tuple(range(5)), *, train_per_colour: int = 3,
                         test_per_colour: int = 4, delay: float = 400.0,
                         replay: int = 200) -> dict[str, Any]:
    rows: list[dict[str, float]] = []
    runtime_events = memory_traces = 0
    for seed in seeds:
        result: dict[str, float] = {}
        for condition in ("sleep", "no_sleep"):
            from artificial_human.memory.cognitive import InMemoryCognitiveMemory
            from artificial_human.runtime import ContinuousOrganismRuntime

            adapter = LocalMediaAdapter()
            adapter.grant(SensoryModality.VISION, purpose="perceptual learning evaluation",
                          granted_at=0, expires_at=10**9, explicit_consent=True, max_events=10_000)
            memory = InMemoryCognitiveMemory()
            runtime = ContinuousOrganismRuntime()
            service = PerceptionService(adapter, session_id=f"pl-{seed}-{condition}",
                                        memory=memory, owner_id="owner",
                                        memory_consent_id="consent", runtime=runtime)
            learner = PerceptualLearner(service, ComplementaryLearningSystem(
                CLSConfig(N_FEATURES, len(LABELS), online_learning=True, seed=seed,
                          learning_rate=0.2)))
            rng = random.Random(seed)
            t = 0
            train_labels: list[str] = []
            for _ in range(train_per_colour):
                for colour in COLOURS:
                    if colour in {"black", "gray"}:
                        continue
                    t += 200
                    learner.observe(_scene(rng, colour), width=64, height=48, timestamp=t,
                                    owner_label=CATEGORY[colour])
                    train_labels.append(CATEGORY[colour])
            if condition == "sleep":
                learner.learning.sleep(replay)
            test_rng = random.Random(seed + 10_000)
            tests = [(colour, _scene(test_rng, colour)) for _ in range(test_per_colour)
                     for colour in CATEGORY]

            result[f"{condition}_heldout_immediate"] = _accuracy(learner, tests, t)
            learner.learning.advance(delay)
            result[f"{condition}_heldout_delayed"] = _accuracy(
                learner, tests, t + 200 * len(tests) + 1)
            majority = Counter(train_labels).most_common(1)[0][0]
            result["majority_baseline"] = sum(
                CATEGORY[c] == majority for c, _ in tests) / len(tests)
            runtime_events += learner.runtime_events
            memory_traces += learner.memory_traces
        rows.append(result)
    keys = rows[0].keys()
    summary = {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys}
    return {
        "benchmark": "integrated-perceptual-learning",
        "pipeline": ["consent", "perception", "attention_focus", "prediction_error_salience",
                     "episodic_memory", "runtime_projection", "complementary_learning",
                     "sleep_replay", "recall"],
        "seeds": list(seeds), "train_scenes_per_colour": train_per_colour,
        "heldout_scenes": test_per_colour * len(CATEGORY), "delay": delay,
        "results": summary,
        "observations_projected_to_runtime": runtime_events,
        "episodic_memory_traces_written": memory_traces,
        "evidence": "predicted",
        "limitations": ["procedural single-object scenes; colour categories defined by the "
                        "evaluation; online linear learner"],
    }
