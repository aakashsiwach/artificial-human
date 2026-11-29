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
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import uuid4


def _finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


def _non_bool_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")


def _is_sha256_hex(value: str) -> bool:
    return len(value) == 64 and all(c in "0123456789abcdef" for c in value)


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
        if not _is_sha256_hex(self.evidence_digest):
            raise ValueError("evidence_digest must be a SHA-256 hex digest")


@dataclass(frozen=True, slots=True)
class AdaptiveWeight:
    """Bounded exponentially-smoothed routing preference."""

    key: str
    value: float = 0.5
    observations: int = 0
    alpha: float = 0.1

    def __post_init__(self) -> None:
        if not self.key.strip():
            raise ValueError("weight key is required")
        _finite(self.value, "value")
        _finite(self.alpha, "alpha")
        _non_bool_int(self.observations, "observations")
        if not 0 < self.alpha <= 1 or not 0 <= self.value <= 1:
            raise ValueError("weight and alpha must be within [0, 1]")
        if self.observations < 0:
            raise ValueError("observations cannot be negative")

    def update(self, reward: float) -> AdaptiveWeight:
        _finite(reward, "reward")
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
        for count_name in ("version", "success_count", "failure_count", "usage_count"):
            _non_bool_int(getattr(self, count_name), count_name)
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
        if not _is_sha256_hex(self.parent_digest):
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
        _non_bool_int(self.cases_passed, "cases_passed")
        _non_bool_int(self.cases_total, "cases_total")
        if not 0 <= self.baseline_score <= 1 or not 0 <= self.candidate_score <= 1:
            raise ValueError("fitness scores must be in [0, 1]")
        if self.cases_total < 1 or not 0 <= self.cases_passed <= self.cases_total:
            raise ValueError("invalid benchmark case counts")
        if not _is_sha256_hex(self.benchmark_digest):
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

    def __init__(
        self,
        *,
        max_skills: int = 500,
        min_uses_before_prune: int = 5,
        max_outcomes: int = 10_000,
        max_candidates: int = 1_000,
        max_weights: int = 2_000,
    ) -> None:
        for name, val in (
            ("max_skills", max_skills),
            ("min_uses_before_prune", min_uses_before_prune),
            ("max_outcomes", max_outcomes),
            ("max_candidates", max_candidates),
            ("max_weights", max_weights),
        ):
            _non_bool_int(val, name)
            if val < 1:
                raise ValueError("limits must be positive")
        self.max_skills = max_skills
        self.min_uses_before_prune = min_uses_before_prune
        self.max_outcomes = max_outcomes
        self.max_candidates = max_candidates
        self.max_weights = max_weights
        self.weights: dict[str, AdaptiveWeight] = {}
        self.skills: dict[str, SkillRecord] = {}
        self.outcomes: deque[Outcome] = deque(maxlen=max_outcomes)
        self.candidates: dict[str, SkillCandidate] = {}
        self.fitness: dict[str, FitnessResult] = {}
        self._approvals: dict[str, SkillApproval] = {}

    def observe(self, outcome: Outcome) -> AdaptiveWeight:
        """Update routing preference from evidence-bearing task feedback."""
        if outcome.task not in self.weights and len(self.weights) >= self.max_weights:
            raise ValueError("routing weight registry is full")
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
        if len(self.candidates) >= self.max_candidates:
            raise ValueError("candidate registry is full")
        digest = hashlib.sha256(parent.artifact.encode("utf-8")).hexdigest()
        candidate = SkillCandidate(skill_id, artifact, digest, hypothesis)
        self.candidates[candidate.identifier] = candidate
        return candidate

    def evaluate(self, result: FitnessResult) -> bool:
        candidate = self.candidates.get(result.candidate_id)
        if candidate is None:
            raise KeyError(result.candidate_id)
        self._approvals.pop(result.candidate_id, None)
        self.fitness[result.candidate_id] = result
        return result.improves_baseline

    @staticmethod
    def _fitness_digest(result: FitnessResult) -> str:
        return hashlib.sha256(json.dumps({
            "candidate": result.candidate_id, "baseline": result.baseline_score,
            "score": result.candidate_score, "benchmark": result.benchmark_digest,
            "passed": result.cases_passed, "total": result.cases_total,
        }, sort_keys=True).encode()).hexdigest()

    def approve(self, candidate_id: str, *, approver: str) -> SkillApproval:
        candidate = self.candidates.get(candidate_id)
        result = self.fitness.get(candidate_id)
        if candidate is None or result is None or not result.improves_baseline:
            raise ValueError("candidate must pass a complete fitness evaluation before approval")
        if not approver.strip():
            raise ValueError("an explicit approver is required")
        approval = SkillApproval(candidate_id, candidate.digest, self._fitness_digest(result), approver)
        self._approvals[candidate_id] = approval
        return approval

    def promote(self, candidate_id: str, *, approval: SkillApproval) -> SkillRecord:
        """Promote an evaluated candidate only with matching explicit approval."""
        candidate = self.candidates.get(candidate_id)
        if (
            not isinstance(approval, SkillApproval)
            or candidate is None
            or self._approvals.get(candidate_id) != approval
        ):
            raise PermissionError("matching explicit approval is required")
        result = self.fitness.get(candidate_id)
        if (
            result is None
            or not result.improves_baseline
            or approval.fitness_digest != self._fitness_digest(result)
        ):
            raise PermissionError("matching fitness evaluation is required")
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
