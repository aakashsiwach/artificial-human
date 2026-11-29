from __future__ import annotations

import hashlib

import pytest

from artificial_human.learning.adaptive_evolution import (
    AdaptiveEvolution,
    FitnessResult,
    Outcome,
    SkillCandidate,
    SkillRecord,
)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def test_feedback_updates_bounded_routing_weights_and_counts_usage() -> None:
    system = AdaptiveEvolution()
    skill = SkillRecord("summarize", "writing", "deterministic summary routine")
    system.register_skill(skill)

    first = system.observe(Outcome("summarization", skill.identifier, 1.0, True, digest("a"), 12))
    second = system.observe(Outcome("summarization", skill.identifier, -1.0, False, digest("b"), 18))

    assert first.value > 0.5
    assert 0 <= second.value <= 1
    updated = system.skills[skill.identifier]
    assert (updated.success_count, updated.failure_count, updated.usage_count) == (1, 1, 2)


def test_variant_requires_complete_improvement_and_explicit_approval_to_promote() -> None:
    system = AdaptiveEvolution()
    parent = SkillRecord("planner", "planning", "version one")
    system.register_skill(parent)
    candidate = system.propose_variant(parent.identifier, "version two", "reduce repeated planning steps")

    bad = FitnessResult(candidate.identifier, 0.8, 0.9, digest("bench"), 9, 10)
    assert not system.evaluate(bad)
    with pytest.raises(ValueError):
        system.approve(candidate.identifier, approver="owner")

    good = FitnessResult(candidate.identifier, 0.8, 0.95, digest("bench2"), 10, 10)
    assert system.evaluate(good)
    with pytest.raises(PermissionError):
        system.promote(candidate.identifier, approval=None)  # type: ignore[arg-type]

    approval = system.approve(candidate.identifier, approver="owner-reviewed")
    promoted = system.promote(candidate.identifier, approval=approval)
    assert promoted.version == 2
    assert promoted.artifact == "version two"
    assert promoted.identifier == parent.identifier


def test_pruning_archives_low_reliability_skill_without_deleting_it() -> None:
    system = AdaptiveEvolution(min_uses_before_prune=3)
    skill = SkillRecord("weak", "search", "candidate")
    system.register_skill(skill)
    for index in range(3):
        system.observe(Outcome("search", skill.identifier, -1.0, False, digest(str(index))))
    assert system.prune() == (skill.identifier,)
    assert system.skills[skill.identifier].archived is True


def test_repeated_successes_become_distillation_candidates() -> None:
    system = AdaptiveEvolution()
    for index in range(3):
        system.observe(Outcome("format_code", "formatter", 0.8, True, digest(str(index))))
    assert system.distillable_patterns() == (("format_code", "formatter"),)


def test_candidate_and_outcome_reject_invalid_evidence() -> None:
    system = AdaptiveEvolution(max_outcomes=2)
    skill = SkillRecord("x", "task", "artifact")
    system.register_skill(skill)
    with pytest.raises(ValueError):
        system.observe(Outcome("task", skill.identifier, 2.0, True, digest("e")))
    with pytest.raises(ValueError):
        system.propose_variant(skill.identifier, "   ", "hypothesis")
    with pytest.raises(ValueError):
        SkillCandidate(skill.identifier, "candidate", "not-a-digest", "hypothesis")
    with pytest.raises(ValueError):
        FitnessResult("cand", 0.5, 0.8, "not-a-digest", 1, 1)

    for index in range(4):
        system.observe(Outcome("task", skill.identifier, 0.5, True, digest(str(index))))
    assert len(system.outcomes) == 2


def test_reevaluation_invalidates_prior_approval() -> None:
    system = AdaptiveEvolution()
    parent = SkillRecord("planner", "planning", "version one")
    system.register_skill(parent)
    candidate = system.propose_variant(parent.identifier, "version two", "hypothesis")
    assert system.evaluate(FitnessResult(candidate.identifier, 0.7, 0.9, digest("b1"), 5, 5))
    approval = system.approve(candidate.identifier, approver="owner")
    assert not system.evaluate(FitnessResult(candidate.identifier, 0.7, 0.7, digest("b2"), 5, 5))
    with pytest.raises(PermissionError):
        system.promote(candidate.identifier, approval=approval)
