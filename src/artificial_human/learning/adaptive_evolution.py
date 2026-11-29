"""Safe adaptive skill learning and evolutionary selection primitives.

This module evolves versioned skill metadata and bounded parameters. It does not
execute generated source, import arbitrary modules, or mutate production files.
Candidate implementations are opaque artifacts and require external sandbox
attestation plus explicit approval before a separate activation workflow.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Iterable
from uuid import uuid4


def _finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


@dataclass(frozen=True, slots=True)
class Outcome:
    """Measured outcome of one skill execution."""

    task: str
    skill_id: str
    reward: float
    success: bool
    evidence_digest: str
    latency_ms: float = 0.0

    def __post_init__(self) -> None:
        if not self.task.strip() or not self.skill_id.strip():
            raise ValueError("task and skill_id are required")
        _finite(self.reward, "reward")
        _finite(self.latency_ms, "latency_ms")
        if not -1.0 <= self.reward <= 1.0:
            raise ValueError("reward must be in [-1, 1]")
        if self.latency_ms < 0:
            raise ValueError("latency_ms cannot be negative")
        if len(self.evidence_digest) != 64 or any(c not in "0123456789abcdef" for c in self.evidence_digest):
            raise ValueError("evidence_digest must be a SHA-256 hex digest")


@dataclass(frozen=True, slots=True)
class AdaptiveWeight:
    """Bounded exponentially-smoothed routing preference."""

    key: str
    value: float = 0.5
    observations: int = 0
    alpha: float = 0.1

    def update(self, reward: float) -> "AdaptiveWeight":
        _finite(reward, "reward")
        _finite(self.alpha, "alpha")
        if not 0 < self.alpha <= 1 or not 0 <= self.value <= 1:
            raise ValueError("weight and alpha must be within [0, 1]")
        if not -1 <= reward <= 1:
            raise ValueError("reward must be in [-1, 1]")
        target = (reward + 1.0) / 2.0
        return AdaptiveWeight(self.key, min(1.0, max(0.0, self.value + self.alpha * (target - self.value))),
                              self.observations + 1, self.alpha)


@dataclass(frozen=True, slots=True)
class SkillRecord:
    """A versioned, inspectable skill; implementation is a non-executable artifact."""

    name: str
    task_category: str
    artifact: str
    version: int = 1
    success_count: int = 0
    failure_count: int = 0
    usage_count: int = 0
    last_used: str | None = None
    archived: bool = False
    identifier: str = field(default_factory=lambda: str(uuid4()))

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.task_category.strip() or not self.artifact.strip():
            raise ValueError("skill name, task category and artifact are required")
        if len(self.artifact.encode("utf-8")) > 32_000:
            raise ValueError("skill artifact exceeds 32 KB")
        if self.version < 1 or min(self.success_count, self.failure_count, self.usage_count) < 0:
            raise ValueError("skill counters and version must be non-negative")


@dataclass(frozen=True, slots=True)
class SkillCandidate:
    """Candidate skill variant awaiting measured evaluation and approval."""

    skill_id: str
    artifact: str
    parent_digest: str
    hypothesis: str
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    identifier: str = field(default_factory=lambda: str(uuid4()))

    def __post_init__(self) -> None:
        if not self.skill_id.strip() or not self.artifact.strip() or not self.hypothesis.strip():
            raise ValueError("candidate metadata and artifact are required")
        if len(self.artifact.encode("utf-8")) > 32_000:
            raise ValueError("candidate artifact exceeds 32 KB")
        if len(self.parent_digest) != 64 or any(c not in "0123456789abcdef" for c in self.parent_digest):
            raise ValueError("parent_digest must be a SHA-256 digest")

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.artifact.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class FitnessResult:
    candidate_id: str
    baseline_score: float
    candidate_score: float
    benchmark_digest: str
    cases_passed: int
    cases_total: int

    def __post_init__(self) -> None:
        _finite(self.baseline_score, "baseline_score")
        _finite(self.candidate_score, "candidate_score")
        if not 0 <= self.baseline_score <= 1 or not 0 <= self.candidate_score <= 1:
            raise ValueError("fitness scores must be in [0, 1]")
        if self.cases_total < 1 or not 0 <= self.cases_passed <= self.cases_total:
            raise ValueError("invalid benchmark case counts")
        if len(self.benchmark_digest) != 64:
            raise ValueError("benchmark_digest must be a SHA-256 digest")

    @property
    def improves_baseline(self) -> bool:
        return self.candidate_score > self.baseline_score and self.cases_passed == self.cases_total


@dataclass(frozen=True, slots=True)
class SkillApproval:
    candidate_id: str
    candidate_digest: str
    fitness_digest: str
    approver: str


class AdaptiveEvolution:
    """In-memory learning state with explicit gates for skill promotion."""

    def __init__(self, *, max_skills: int = 500, min_uses_before_prune: int = 5) -> None:
        if max_skills < 1 or min_uses_before_prune < 1:
            raise ValueError("limits must be positive")
        self.max_skills = max_skills
        self.min_uses_before_prune = min_uses_before_prune
        self.weights: dict[str, AdaptiveWeight] = {}
        self.skills: dict[str, SkillRecord] = {}
        self.outcomes: list[Outcome] = []
        self.candidates: dict[str, SkillCandidate] = {}
        self.fitness: dict[str, FitnessResult] = {}
        self._approvals: dict[str, SkillApproval] = {}

    def observe(self, outcome: Outcome) -> AdaptiveWeight:
        """Update routing preference from evidence-bearing task feedback."""
        weight = self.weights.get(outcome.task, AdaptiveWeight(outcome.task))
        updated = weight.update(outcome.reward)
        self.weights[outcome.task] = updated
        self.outcomes.append(outcome)
        skill = self.skills.get(outcome.skill_id)
        if skill is not None:
            now = datetime.now(UTC).isoformat()
            self.skills[skill.identifier] = SkillRecord(
                name=skill.name, task_category=skill.task_category, artifact=skill.artifact,
                version=skill.version, success_count=skill.success_count + int(outcome.success),
                failure_count=skill.failure_count + int(not outcome.success),
                usage_count=skill.usage_count + 1, last_used=now, archived=skill.archived,
                identifier=skill.identifier,
            )
        return updated

    def register_skill(self, skill: SkillRecord) -> None:
        if skill.identifier in self.skills:
            raise ValueError("skill identifier already exists")
        if len(self.skills) >= self.max_skills:
            raise ValueError("skill registry is full; prune or archive before adding skills")
        self.skills[skill.identifier] = skill

    def propose_variant(self, skill_id: str, artifact: str, hypothesis: str) -> SkillCandidate:
        parent = self.skills.get(skill_id)
        if parent is None or parent.archived:
            raise KeyError(skill_id)
        digest = hashlib.sha256(parent.artifact.encode("utf-8")).hexdigest()
        candidate = SkillCandidate(skill_id, artifact, digest, hypothesis)
        self.candidates[candidate.identifier] = candidate
        return candidate

    def evaluate(self, result: FitnessResult) -> bool:
        candidate = self.candidates.get(result.candidate_id)
        if candidate is None:
            raise KeyError(result.candidate_id)
        if not result.improves_baseline:
            self.fitness[result.candidate_id] = result
            return False
        self.fitness[result.candidate_id] = result
        return True

    def approve(self, candidate_id: str, *, approver: str) -> SkillApproval:
        candidate = self.candidates.get(candidate_id)
        result = self.fitness.get(candidate_id)
        if candidate is None or result is None or not result.improves_baseline:
            raise ValueError("candidate must pass a complete fitness evaluation before approval")
        if not approver.strip():
            raise ValueError("an explicit approver is required")
        fitness_digest = hashlib.sha256(json.dumps({
            "candidate": result.candidate_id, "baseline": result.baseline_score,
            "score": result.candidate_score, "benchmark": result.benchmark_digest,
            "passed": result.cases_passed, "total": result.cases_total,
        }, sort_keys=True).encode()).hexdigest()
        approval = SkillApproval(candidate_id, candidate.digest, fitness_digest, approver)
        self._approvals[candidate_id] = approval
        return approval

    def promote(self, candidate_id: str, *, approval: SkillApproval) -> SkillRecord:
        """Promote an evaluated candidate only with matching explicit approval."""
        candidate = self.candidates.get(candidate_id)
        if candidate is None or self._approvals.get(candidate_id) != approval:
            raise PermissionError("matching explicit approval is required")
        if approval.candidate_digest != candidate.digest:
            raise ValueError("approved artifact digest does not match candidate")
        parent = self.skills[candidate.skill_id]
        promoted = SkillRecord(
            name=parent.name, task_category=parent.task_category, artifact=candidate.artifact,
            version=parent.version + 1, identifier=parent.identifier,
            success_count=parent.success_count, failure_count=parent.failure_count,
            usage_count=parent.usage_count, last_used=parent.last_used,
        )
        self.skills[parent.identifier] = promoted
        self.candidates.pop(candidate_id, None)
        self.fitness.pop(candidate_id, None)
        self._approvals.pop(candidate_id, None)
        return promoted

    def prune(self) -> tuple[str, ...]:
        """Archive dormant skills; never destructively delete learned artifacts."""
        archived: list[str] = []
        for identifier, skill in tuple(self.skills.items()):
            if skill.archived or skill.usage_count < self.min_uses_before_prune:
                continue
            if skill.success_count + skill.failure_count == 0:
                continue
            reliability = skill.success_count / (skill.success_count + skill.failure_count)
            if reliability < 0.2:
                self.skills[identifier] = SkillRecord(
                    name=skill.name, task_category=skill.task_category, artifact=skill.artifact,
                    version=skill.version, success_count=skill.success_count,
                    failure_count=skill.failure_count, usage_count=skill.usage_count,
                    last_used=skill.last_used, archived=True, identifier=skill.identifier,
                )
                archived.append(identifier)
        return tuple(archived)

    def distillable_patterns(self, *, min_successes: int = 3) -> tuple[tuple[str, str], ...]:
        """Return repeated successful (task, skill) pairs as deterministic-habit candidates."""
        if min_successes < 2:
            raise ValueError("min_successes must be at least two")
        counts: dict[tuple[str, str], int] = {}
        for outcome in self.outcomes:
            if outcome.success:
                key = (outcome.task, outcome.skill_id)
                counts[key] = counts.get(key, 0) + 1
        return tuple(sorted(key for key, count in counts.items() if count >= min_successes))

    def routing_weights(self) -> dict[str, float]:
        return {key: value.value for key, value in sorted(self.weights.items())}

    def snapshot(self) -> dict[str, object]:
        """Small serializable diagnostics snapshot; never includes skill artifacts."""
        return {
            "skill_count": len(self.skills),
            "active_skill_count": sum(not skill.archived for skill in self.skills.values()),
            "candidate_count": len(self.candidates),
            "outcome_count": len(self.outcomes),
            "routing_weights": self.routing_weights(),
            "distillable_patterns": len(self.distillable_patterns()),
        }
