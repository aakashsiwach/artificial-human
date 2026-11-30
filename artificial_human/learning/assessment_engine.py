"""Learning & Assessment Engine: separates study vs held-out questions, tracks mastery & diagnoses gaps."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

from artificial_human.knowledge.semantic_graph import SemanticKnowledgeGraph
from artificial_human.learning.learning_events import LearningEvent, LearningEventLog


@dataclass(frozen=True, slots=True)
class AssessmentQuestion:
    question_id: str
    concept_id: str
    difficulty: str  # beginner | intermediate | advanced
    prompt: str
    expected_keywords: tuple[str, ...]
    is_heldout: bool = False


@dataclass(frozen=True, slots=True)
class QuestionOutcome:
    question_id: str
    concept_id: str
    difficulty: str
    correct: bool
    matched_concepts: tuple[str, ...]
    failure_category: str | None  # missing_knowledge | unverified_only | ranking_or_relation_defect | incomplete_explanation
    confidence: float
    sources: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AssessmentSuiteReport:
    split: str  # study | heldout
    total: int
    correct: int
    accuracy: float
    source_coverage: float
    weak_concepts: tuple[str, ...]
    diagnosis_counts: dict[str, int]
    outcomes: tuple[QuestionOutcome, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "total": self.total,
            "correct": self.correct,
            "accuracy": self.accuracy,
            "source_coverage": self.source_coverage,
            "weak_concepts": list(self.weak_concepts),
            "diagnosis_counts": dict(self.diagnosis_counts),
            "outcomes": [o.as_dict() for o in self.outcomes],
        }


class LearningAssessmentEngine:
    """Evaluates LLM-independent concept retrieval/reasoning and diagnoses software vs knowledge gaps."""

    def __init__(
        self,
        *,
        graph: SemanticKnowledgeGraph,
        events: LearningEventLog | None = None,
    ) -> None:
        self.graph = graph
        self.events = events or LearningEventLog()
        self.mastery: dict[str, float] = defaultdict(float)
        self.mistake_counts: dict[str, int] = defaultdict(int)
        self.software_defect_counts: dict[str, int] = defaultdict(int)

    def evaluate_suite(
        self,
        questions: tuple[AssessmentQuestion, ...] | list[AssessmentQuestion],
        *,
        split: str = "heldout",
        hop_expand: bool = True,
        emit_feedback: bool = True,
    ) -> AssessmentSuiteReport:
        outcomes: list[QuestionOutcome] = []
        diagnosis_counts: dict[str, int] = defaultdict(int)
        with_source = 0
        weak: list[str] = []

        for q in questions:
            answer = self.graph.answer_without_llm(q.prompt, verified_only=True, hop_expand=hop_expand)
            lower_ans = answer.answer_text.casefold()
            matched_kw = sum(1 for kw in q.expected_keywords if kw.casefold() in lower_ans)
            req_hits = max(1, (len(q.expected_keywords) + 1) // 2)
            correct = answer.answered and matched_kw >= req_hits
            if answer.sources:
                with_source += 1

            failure_cat: str | None = None
            if not correct:
                concept_node = self.graph.get_concept(q.concept_id)
                if concept_node is None:
                    failure_cat = "missing_knowledge"
                elif concept_node.verification_status != "verified":
                    failure_cat = "unverified_only"
                elif q.concept_id not in answer.matched_concepts:
                    failure_cat = "ranking_or_relation_defect"
                    self.software_defect_counts[q.concept_id] += 1
                else:
                    failure_cat = "incomplete_explanation"
                diagnosis_counts[failure_cat] += 1
                self.mistake_counts[q.concept_id] += 1
                if q.concept_id not in weak:
                    weak.append(q.concept_id)
                self.mastery[q.concept_id] = round(max(0.0, self.mastery[q.concept_id] - 0.1), 4)
            else:
                self.mastery[q.concept_id] = round(min(1.0, self.mastery[q.concept_id] + 0.35), 4)

            outcomes.append(
                QuestionOutcome(
                    question_id=q.question_id,
                    concept_id=q.concept_id,
                    difficulty=q.difficulty,
                    correct=correct,
                    matched_concepts=answer.matched_concepts,
                    failure_category=failure_cat,
                    confidence=answer.confidence,
                    sources=answer.sources,
                )
            )
            if emit_feedback and not correct:
                self.graph.adjust_priority(q.concept_id, 0.15)
                self.events.emit(
                    LearningEvent(
                        event_type="learning.feedback_received",
                        subject=q.concept_id,
                        source=f"assessment:{split}",
                        outcome="incorrect",
                        context={"question_id": q.question_id, "error_category": failure_cat},
                        confidence=0.92,
                    )
                )
                if failure_cat == "ranking_or_relation_defect":
                    self.events.emit(
                        LearningEvent(
                            event_type="capability.gap_detected",
                            subject=f"retrieval:{q.concept_id}",
                            source="assessment_diagnosis",
                            outcome="software_defect",
                            context={"question": q.prompt, "hop_expand": hop_expand},
                            confidence=0.9,
                        )
                    )

        total = max(1, len(questions))
        correct_count = sum(1 for o in outcomes if o.correct)
        acc = round(correct_count / total, 4)
        self.events.emit(
            LearningEvent(
                event_type="learning.assessed",
                subject=f"suite:{split}",
                source="assessment_engine",
                outcome="passed" if acc >= 0.7 else "needs_study",
                context={"accuracy": acc, "total": len(questions), "correct": correct_count},
                confidence=acc,
            )
        )
        return AssessmentSuiteReport(
            split=split,
            total=len(questions),
            correct=correct_count,
            accuracy=acc,
            source_coverage=round(with_source / total, 4),
            weak_concepts=tuple(weak),
            diagnosis_counts=dict(diagnosis_counts),
            outcomes=tuple(outcomes),
        )

    def spaced_review_queue(self, *, threshold: float = 0.7) -> list[str]:
        """Return concepts below mastery threshold sorted by mistake frequency."""
        candidates = [cid for cid, m in self.mastery.items() if m < threshold]
        candidates.sort(key=lambda c: (-self.mistake_counts.get(c, 0), self.mastery.get(c, 0.0), c))
        return candidates
