from __future__ import annotations

import json

import pytest

from artificial_human.learning.complementary import (
    CLSConfig,
    ComplementaryLearningSystem,
    EvidenceKind,
    Experience,
    FastEpisodicStore,
    Review,
    SlowLearner,
)
from artificial_human.learning.continual_benchmark import (
    make_tasks,
    run_condition,
)
from artificial_human.memory.cognitive import SemanticMemoryStore

X = (1.0, 0.0, 0.0, 0.0)
Y = (0.0, 1.0, 0.0, 0.0)


def _system(**kwargs) -> ComplementaryLearningSystem:
    return ComplementaryLearningSystem(CLSConfig(n_features=4, n_classes=2, **kwargs))


# ------------------------------------------------------------ episodic store


def test_episodic_store_is_one_shot_near_exact_and_decays() -> None:
    store = FastEpisodicStore(decay_tau=10.0, forget_below=0.2, match_similarity=0.98)
    store.store(Experience("e1", X, 1, "src", EvidenceKind.OBSERVED, Review.NOT_REQUIRED, 0.0))
    assert store.recall(X, 0.0).label == 1  # one exposure suffices
    assert store.recall((0.9, 0.44, 0.0, 0.0), 0.0).label is None  # not a near-exact match
    assert store.recall(X, 10.0).confidence < store.recall(X, 0.0).confidence
    assert store.prune(17.0) == 1 and store.recall(X, 17.0).label is None  # e^-1.7 < 0.2
    assert store.forgotten == 1


def test_episodic_capacity_evicts_weakest() -> None:
    store = FastEpisodicStore(capacity=2)
    for index, strength in enumerate((0.9, 0.3, 0.8)):
        store.store(Experience(f"e{index}", X, 0, "s", EvidenceKind.OBSERVED,
                               Review.NOT_REQUIRED, 0.0, strength=strength))
    assert len(store) == 2 and store.evictions == 1
    with pytest.raises(KeyError):
        store.get("e1")


@pytest.mark.parametrize("kwargs", [{"capacity": 0}, {"decay_tau": 0}, {"forget_below": 1.5},
                                    {"match_similarity": 0}])
def test_invalid_store_parameters(kwargs) -> None:
    with pytest.raises(ValueError):
        FastEpisodicStore(**kwargs)


# -------------------------------------------------------------- slow learner


def test_slow_learner_learns_and_is_deterministic() -> None:
    first, second = SlowLearner(4, 2, seed=3), SlowLearner(4, 2, seed=3)
    for learner in (first, second):
        for _ in range(50):
            learner.train_step(X, 0)
            learner.train_step(Y, 1)
    assert first.predict(X).label == 0 and first.predict(Y).label == 1
    assert first.weights == second.weights
    with pytest.raises(ValueError):
        first.train_step(X, 5)


# --------------------------------------------------- provenance and review


def test_unreviewed_inferences_are_not_learned_replayed_or_recalled() -> None:
    system = _system()
    inferred = system.experience(X, 1, source="inference-engine",
                                 evidence=EvidenceKind.INFERRED)
    assert inferred.review is Review.UNREVIEWED and not inferred.trusted
    assert system.slow.updates == 0  # excluded from online learning
    assert system.recall(X).system == "slow"  # untrusted trace is not recalled
    report = system.sleep(10)
    assert report == {"replayed": 0, "pool": 0, "excluded_untrusted": 1}
    with pytest.raises(PermissionError):
        system.review(inferred.experience_id, reviewer="inference-engine", accept=True)
    system.review(inferred.experience_id, reviewer="owner", accept=True)
    assert system.recall(X).system == "episodic"
    assert system.sleep(5)["replayed"] == 5


def test_observed_experiences_need_no_review_and_time_moves_forward() -> None:
    system = _system()
    observed = system.experience(X, 0, source="camera-session")
    assert observed.trusted and observed.review is Review.NOT_REQUIRED
    with pytest.raises(ValueError):
        system.review(observed.experience_id, reviewer="owner", accept=True)
    with pytest.raises(ValueError):
        system.advance(-1.0)
    with pytest.raises(ValueError):
        system.experience((1.0, 2.0), 0, source="s")
    assert system.advance(1_000.0) == 1  # forgotten by decay
    assert system.snapshot()["episodic_forgotten"] == 1


# ------------------------------------------------------------------ benchmark


def test_tasks_are_deterministic_and_disjoint() -> None:
    first, second = make_tasks(4), make_tasks(4)
    assert first == second
    assert {y for _, y in first["A_study"]} == {0, 1, 2, 3}
    assert {y for _, y in first["B_study"]} == {4, 5, 6, 7}
    assert len(first["A_heldout"]) == 40


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_replay_prevents_catastrophic_interference(seed: int) -> None:
    no_replay = run_condition(seed, "no_replay")
    replay = run_condition(seed, "replay")
    assert no_replay["A_studied_slow_before_B"] >= 0.9  # A was learned first
    assert no_replay["A_forgetting"] > 0.25  # and then largely overwritten by B
    assert replay["A_forgetting"] < no_replay["A_forgetting"] - 0.2
    assert replay["B_studied_slow"] >= 0.9  # replay does not block new learning


def test_episodic_system_does_not_generalise_and_forgets() -> None:
    result = run_condition(0, "replay")
    assert result["A_studied_episodic_immediate"] == 1.0
    assert result["A_heldout_episodic"] == 0.0
    assert result["A_studied_episodic_delayed"] == 0.0
    assert result["episodic_live_after_delay"] == 0.0
    # Delayed recall survives only through what replay consolidated into the slow system.
    assert result["A_studied_combined_delayed"] == result["A_studied_slow"] > 0.8
    assert result["A_heldout_slow"] > 0.6


def test_replay_budget_and_provenance_gate() -> None:
    retention = [run_condition(0, "replay", replay_per_epoch=b)["A_studied_slow"]
                 for b in (0, 16, 80)]
    assert retention[0] < retention[1] <= retention[2] + 0.05
    gated = run_condition(0, "replay", inferred_noise=40, gate=True)["A_studied_slow"]
    ungated = run_condition(0, "replay", inferred_noise=40, gate=False)["A_studied_slow"]
    assert gated > ungated + 0.3


def test_learning_cli_writes_report(tmp_path) -> None:
    from artificial_human.cli import main

    output = tmp_path / "learning.json"
    assert main(["learning-eval", "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert set(report["conditions"]) == {"no_replay", "replay", "joint"}
    assert report["limitations"]


# ----------------------------------------------------- semantic memory evidence


def test_semantic_inferences_are_untrusted_until_reviewed() -> None:
    store = SemanticMemoryStore()
    observed = store.learn(owner_id="o", consent_id="c", source_id="owner-said",
                           concept="favourite colour", attributes={"value": "blue"})
    inferred = store.learn(owner_id="o", consent_id="c", source_id="pattern-detector",
                           concept="favourite colour", attributes={"value": "red"},
                           evidence="inferred")
    assert inferred.id != observed.id  # never merged into the observed fact
    assert [f.id for f in store.retrieve("o", "favourite colour")] == [observed.id]
    assert {f.id for f in store.retrieve("o", "favourite colour", trusted_only=False)} == {
        observed.id, inferred.id}
    with pytest.raises(PermissionError):
        store.review("o", inferred.id, reviewer="pattern-detector", accept=True)
    with pytest.raises(ValueError):
        store.review("o", observed.id, reviewer="owner", accept=True)
    with pytest.raises(KeyError):
        store.review("someone-else", inferred.id, reviewer="owner", accept=True)
    store.review("o", inferred.id, reviewer="owner", accept=True)
    assert len(store.retrieve("o", "favourite colour")) == 2
    with pytest.raises(ValueError):
        store.learn(owner_id="o", consent_id="c", source_id="s", concept="x", evidence="rumour")


def test_rejected_inference_stays_untrusted() -> None:
    store = SemanticMemoryStore()
    fact = store.learn(owner_id="o", consent_id="c", source_id="detector", concept="hobby",
                       attributes={"value": "chess"}, evidence="inferred")
    rejected = store.review("o", fact.id, reviewer="owner", accept=False)
    assert rejected.review_state == "rejected" and not rejected.trusted
    assert store.retrieve("o", "hobby") == ()


def test_nested_continuum_learner_retains_prior_task_better_than_no_replay() -> None:
    baseline = run_condition(0, "no_replay")["A_studied_slow"]
    continuum = run_condition(0, "nested_continuum")
    assert continuum["A_studied_slow"] >= baseline
    assert continuum["B_studied_slow"] >= 0.7
    assert continuum["episodic_live_after_delay"] > 0.0
