"""Sequential-task interference benchmark for the complementary learning system.

Each seed generates two four-class tasks (A: classes 0–3, B: 4–7) whose
prototypes share one 12-D input space. Every class has 10 studied and 10
held-out items. Learning is sequential: A, then B. Conditions:

* ``no_replay``: the slow learner trains on B only, the classic recipe for
  catastrophic interference;
* ``replay``: after each B epoch, sleep replays live episodic traces of A and B;
* ``joint``: an upper bound that interleaves A and B directly, with no episodic
  system;
* ``episodic_only``: answers come only from exact-match episodic recall.

Measures: retention of A after B, B accuracy, held-out generalisation,
delayed recall after the episodic traces decay, a replay-budget sweep, and a
provenance gate test in which wrong "inferred" labels are either excluded
(gate on) or trained on (gate off). Everything is deterministic per seed.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from statistics import fmean, pstdev
from typing import Any

from artificial_human.learning.complementary import (
    CLSConfig,
    ComplementaryLearningSystem,
    EvidenceKind,
    NestedContinuumLearner,
)

N_FEATURES = 12
CLASSES_PER_TASK = 4
STUDY_PER_CLASS = 10
HELDOUT_PER_CLASS = 10
EPOCHS = 8
DELAY = 400.0
SEEDS = tuple(range(10))

Item = tuple[tuple[float, ...], int]


def make_tasks(seed: int, *, noise: float = 0.6) -> dict[str, list[Item]]:
    rng = random.Random(seed)
    data: dict[str, list[Item]] = {"A_study": [], "A_heldout": [], "B_study": [], "B_heldout": []}
    for label in range(2 * CLASSES_PER_TASK):
        raw = [rng.gauss(0, 1) for _ in range(N_FEATURES)]
        norm = math.sqrt(sum(v * v for v in raw))
        prototype = [2.0 * v / norm for v in raw]
        task = "A" if label < CLASSES_PER_TASK else "B"
        for split, count in (("study", STUDY_PER_CLASS), ("heldout", HELDOUT_PER_CLASS)):
            for _ in range(count):
                data[f"{task}_{split}"].append(
                    (tuple(p + rng.gauss(0, noise) for p in prototype), label))
    for key in data:
        rng.shuffle(data[key])
    return data


def _accuracy(predict: Any, items: Sequence[Item]) -> float:
    return sum(predict(x).label == y for x, y in items) / len(items)


def _train(system: ComplementaryLearningSystem, items: Sequence[Item], *, epochs: int,
           replay_per_epoch: int, rng: random.Random) -> None:
    order = list(items)
    for _ in range(epochs):
        rng.shuffle(order)
        for features, label in order:
            system.slow.train_step(features, label)
        system.advance(1.0)
        if replay_per_epoch:
            system.sleep(replay_per_epoch)


def _learn_task(system: ComplementaryLearningSystem, items: Sequence[Item], source: str) -> None:
    for features, label in items:
        system.experience(features, label, source=source)


def run_condition(seed: int, condition: str, *, replay_per_epoch: int = 40,
                  inferred_noise: int = 0, gate: bool = True) -> dict[str, float]:
    data = make_tasks(seed)
    system = ComplementaryLearningSystem(CLSConfig(
        N_FEATURES, 2 * CLASSES_PER_TASK, online_learning=False, seed=seed,
        replay_trusted_only=gate))
    rng = random.Random(seed + 99)
    before_b: float | None = None
    if condition == "nested_continuum":
        continuum = NestedContinuumLearner(
            N_FEATURES, 2 * CLASSES_PER_TASK, seed=seed,
        )
        for _ in range(EPOCHS):
            order_a = list(data["A_study"])
            rng.shuffle(order_a)
            for features, label in order_a:
                continuum.train_step(features, label)
        before_b = _accuracy(continuum.predict, data["A_study"])
        for _ in range(EPOCHS):
            order_b = list(data["B_study"])
            rng.shuffle(order_b)
            for features, label in order_b:
                continuum.train_step(features, label)
        res = {
            "A_studied_slow": _accuracy(continuum.predict, data["A_study"]),
            "B_studied_slow": _accuracy(continuum.predict, data["B_study"]),
            "A_heldout_slow": _accuracy(continuum.predict, data["A_heldout"]),
            "B_heldout_slow": _accuracy(continuum.predict, data["B_heldout"]),
            "A_studied_episodic_immediate": 0.0,
            "A_heldout_episodic": 0.0,
            "A_studied_combined_immediate": _accuracy(continuum.predict, data["A_study"]),
            "A_studied_slow_before_B": before_b,
            "A_forgetting": before_b - _accuracy(continuum.predict, data["A_study"]),
            "A_studied_episodic_delayed": 0.0,
            "A_studied_combined_delayed": _accuracy(continuum.predict, data["A_study"]),
            "episodic_live_after_delay": float(continuum.snapshot().surprising_stored),
        }
        return res

    if condition == "joint":
        _train(system, data["A_study"] + data["B_study"], epochs=2 * EPOCHS,
               replay_per_epoch=0, rng=rng)
    else:
        _learn_task(system, data["A_study"], "task-A")
        _train(system, data["A_study"], epochs=EPOCHS, replay_per_epoch=0, rng=rng)
        before_b = _accuracy(system.slow.predict, data["A_study"])
        if inferred_noise:
            # Unreviewed inferences with wrong labels (shifted class within task A).
            for features, label in data["A_study"][:inferred_noise]:
                system.experience(features, (label + 1) % CLASSES_PER_TASK,
                                  source="inference-engine", evidence=EvidenceKind.INFERRED)
        system.advance(10.0)
        _learn_task(system, data["B_study"], "task-B")
        replay = replay_per_epoch if condition == "replay" else 0
        _train(system, data["B_study"], epochs=EPOCHS, replay_per_epoch=replay, rng=rng)

    def episodic_only(x: Sequence[float]) -> Any:
        return system.episodic.recall(x, system.now)

    result = {
        "A_studied_slow": _accuracy(system.slow.predict, data["A_study"]),
        "B_studied_slow": _accuracy(system.slow.predict, data["B_study"]),
        "A_heldout_slow": _accuracy(system.slow.predict, data["A_heldout"]),
        "B_heldout_slow": _accuracy(system.slow.predict, data["B_heldout"]),
        "A_studied_episodic_immediate": _accuracy(episodic_only, data["A_study"]),
        "A_heldout_episodic": _accuracy(episodic_only, data["A_heldout"]),
        "A_studied_combined_immediate": _accuracy(system.recall, data["A_study"]),
    }
    if before_b is not None:
        result["A_studied_slow_before_B"] = before_b
        result["A_forgetting"] = before_b - result["A_studied_slow"]
    system.advance(DELAY)
    result["A_studied_episodic_delayed"] = _accuracy(episodic_only, data["A_study"])
    result["A_studied_combined_delayed"] = _accuracy(system.recall, data["A_study"])
    result["episodic_live_after_delay"] = float(len(system.episodic))
    return result


def _summarise(rows: Sequence[dict[str, float]]) -> dict[str, dict[str, float]]:
    return {key: {"mean": round(fmean(r[key] for r in rows), 4),
                  "sd": round(pstdev([r[key] for r in rows]), 4)} for key in rows[0]}


def run_continual_benchmark(seeds: Sequence[int] = SEEDS) -> dict[str, Any]:
    conditions = {name: _summarise([run_condition(s, name) for s in seeds])
                  for name in ("no_replay", "replay", "joint")}
    nested_continuum = _summarise([run_condition(s, "nested_continuum") for s in seeds])
    sweep = {
        str(budget): _summarise([run_condition(s, "replay", replay_per_epoch=budget)
                                 for s in seeds])["A_studied_slow"]
        for budget in (0, 4, 16, 40, 80)
    }
    gate = {
        "gate_on": _summarise([run_condition(s, "replay", inferred_noise=40, gate=True)
                               for s in seeds])["A_studied_slow"],
        "gate_off": _summarise([run_condition(s, "replay", inferred_noise=40, gate=False)
                                for s in seeds])["A_studied_slow"],
    }
    return {
        "benchmark": "complementary-learning-sequential-interference",
        "design": {
            "features": N_FEATURES, "classes_per_task": CLASSES_PER_TASK,
            "study_per_class": STUDY_PER_CLASS, "heldout_per_class": HELDOUT_PER_CLASS,
            "epochs_per_task": EPOCHS, "delay": DELAY, "seeds": list(seeds),
            "slow_learner": "linear softmax, SGD lr 0.1",
            "episodic": "one-shot traces, decay tau 50, forget below 0.2, match cosine >= 0.98",
            "replay_per_epoch_default": 40,
        },
        "conditions": conditions,
        "nested_continuum": nested_continuum,
        "replay_budget_sweep_A_retention": sweep,
        "provenance_gate_A_retention_with_40_wrong_inferences": gate,
        "chance": round(1 / (2 * CLASSES_PER_TASK), 4),
        "limitations": [
            "synthetic Gaussian-prototype classification; not natural learning tasks",
            "slow learner is linear; replay is random buffer sampling, not sequence replay",
            "decay and similarity thresholds are engineering parameters, not fitted to data",
        ],
    }
