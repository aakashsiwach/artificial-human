"""Experience-driven, self-directed learning primitives.

The learner is not a curriculum loader. It learns from encountered events,
tracks prediction error and uncertainty, generates curiosity-driven questions,
and updates bounded internal associations from observed outcomes. No LLM,
network, external database, or pre-authored answer pack is required.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import re
from threading import RLock


def _terms(value: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9+#]{2,}", value.casefold()))


@dataclass(frozen=True, slots=True)
class Experience:
    id: str
    stimulus: str
    action: str
    outcome: str
    source: str
    occurred_at: int
    expected_outcome: str = ""
    confidence: float = 1.0
    salience: float = 0.5


@dataclass(frozen=True, slots=True)
class LearnedAssociation:
    left: str
    relation: str
    right: str
    strength: float
    observations: int
    prediction_error: float


@dataclass(frozen=True, slots=True)
class CuriosityQuestion:
    question: str
    trigger: str
    uncertainty: float
    created_from: str


@dataclass(frozen=True, slots=True)
class LearningResult:
    experience_id: str
    prediction_error: float
    novelty: float
    associations_updated: int
    curiosity_questions: tuple[CuriosityQuestion, ...]
    retained: bool


class SelfDirectedLearner:
    """Bounded learning from experience rather than forced curriculum records.

    This is a computational learning mechanism, not a claim of human-like
    comprehension. It stores event traces, learns recurring co-occurrences,
    strengthens associations after successful prediction, weakens them after
    surprise, and proposes questions where uncertainty remains high.
    """

    def __init__(
        self, *, capacity: int = 2_000, curiosity_threshold: float = 0.35,
        learning_rate: float = 0.15, max_questions: int = 200,
        max_associations: int = 50_000, max_terms_per_experience: int = 64,
    ) -> None:
        if capacity < 1 or max_questions < 1 or max_associations < 1 or max_terms_per_experience < 2:
            raise ValueError("capacities must be positive")
        if not 0.0 < curiosity_threshold <= 1.0:
            raise ValueError("curiosity_threshold must be in (0, 1]")
        if not 0.0 < learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        self.capacity = capacity
        self.curiosity_threshold = curiosity_threshold
        self.learning_rate = learning_rate
        self.max_questions = max_questions
        self.max_associations = max_associations
        self.max_terms_per_experience = max_terms_per_experience
        self._experiences: deque[Experience] = deque(maxlen=capacity)
        self._associations: dict[tuple[str, str, str], LearnedAssociation] = {}
        self._questions: deque[CuriosityQuestion] = deque(maxlen=max_questions)
        self._seen_terms: Counter[str] = Counter()
        self._lock = RLock()

    @staticmethod
    def _prediction_error(expected: str, actual: str) -> float:
        if not expected.strip():
            return 0.5
        left, right = _terms(expected), _terms(actual)
        if not left and not right:
            return 0.0
        return 1.0 - len(left & right) / max(len(left | right), 1)

    def experience(self, event: Experience) -> LearningResult:
        if not event.id.strip() or not event.source.strip() or not event.stimulus.strip():
            raise ValueError("experience requires id, source and stimulus")
        if event.occurred_at < 0:
            raise ValueError("occurred_at must be non-negative")
        if not 0.0 <= event.confidence <= 1.0 or not 0.0 <= event.salience <= 1.0:
            raise ValueError("confidence and salience must be in [0, 1]")
        error = self._prediction_error(event.expected_outcome, event.outcome)
        terms = _terms(event.stimulus + " " + event.action + " " + event.outcome)
        if len(terms) > self.max_terms_per_experience:
            raise ValueError("experience contains too many distinct terms")
        with self._lock:
            if any(item.id == event.id for item in self._experiences):
                raise ValueError("experience id already observed")
            if len(self._experiences) == self.capacity:
                expired = self._experiences[0]
                expired_terms = _terms(expired.stimulus + " " + expired.action + " " + expired.outcome)
                for term in expired_terms:
                    self._seen_terms[term] -= 1
                    if self._seen_terms[term] <= 0:
                        del self._seen_terms[term]
            novelty_terms = [term for term in terms if self._seen_terms[term] == 0]
            novelty = len(novelty_terms) / max(len(terms), 1)
            for term in terms:
                self._seen_terms[term] += 1
            self._experiences.append(event)

            # Learn only relations actually co-observed in this event. They remain
            # hypotheses with bounded strength, not asserted universal facts.
            updated = 0
            concepts = sorted(terms)
            for index, left in enumerate(concepts):
                for right in concepts[index + 1:]:
                    key = (left, "co_observed_with", right)
                    prior = self._associations.get(key)
                    old = prior.strength if prior else 0.0
                    target = event.confidence * (1.0 - 0.5 * error) * (0.5 + 0.5 * event.salience)
                    strength = min(1.0, max(0.0, old + self.learning_rate * (target - old)))
                    count = (prior.observations if prior else 0) + 1
                    mean_error = ((prior.prediction_error * (count - 1) if prior else 0.0) + error) / count
                    self._associations[key] = LearnedAssociation(
                        left, "co_observed_with", right, strength, count, mean_error
                    )
                    updated += 1
            if len(self._associations) > self.max_associations:
                weakest = min(
                    self._associations,
                    key=lambda item: (
                        self._associations[item].strength,
                        self._associations[item].observations,
                        item,
                    ),
                )
                del self._associations[weakest]

            questions: list[CuriosityQuestion] = []
            uncertainty = max(error, novelty, 1.0 - event.confidence)
            if uncertainty >= self.curiosity_threshold:
                triggers = novelty_terms[:3] or sorted(terms)[:3]
                for term in triggers:
                    question = CuriosityQuestion(
                        question=f"What is {term}, and how does it relate to what I already know?",
                        trigger=term,
                        uncertainty=round(uncertainty, 4),
                        created_from=event.id,
                    )
                    if not any(item.trigger == term for item in self._questions):
                        self._questions.append(question)
                        questions.append(question)
            return LearningResult(
                event.id, round(error, 4), round(novelty, 4), updated,
                tuple(questions), True,
            )

    def recall_associations(self, cue: str, *, limit: int = 10) -> tuple[LearnedAssociation, ...]:
        query = _terms(cue)
        with self._lock:
            matches = [
                item for item in self._associations.values()
                if item.left in query or item.right in query
            ]
            matches.sort(key=lambda item: (-item.strength, -item.observations, item.left, item.right))
            return tuple(matches[:max(1, limit)])

    def curiosity_queue(self, *, limit: int = 20) -> tuple[CuriosityQuestion, ...]:
        with self._lock:
            return tuple(list(self._questions)[:max(1, limit)])

    def snapshot(self) -> dict[str, int | str | float]:
        with self._lock:
            return {
                "learning_mode": "experience_driven",
                "storage": "bounded_process_ram",
                "experiences": len(self._experiences),
                "learned_associations": len(self._associations),
                "curiosity_questions": len(self._questions),
                "capacity": self.capacity,
                "max_associations": self.max_associations,
                "max_associations": self.max_associations,
                "mean_confidence": (
                    sum(item.confidence for item in self._experiences) / len(self._experiences)
                    if self._experiences else 0.0
                ),
            }

    def reset(self) -> None:
        with self._lock:
            self._experiences.clear()
            self._associations.clear()
            self._questions.clear()
            self._seen_terms.clear()
