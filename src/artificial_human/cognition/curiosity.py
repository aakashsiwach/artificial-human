"""Selective curiosity engine and natural social dialogue policy for Sky.

Combines uncertainty, novelty, information gain, relevance, learning value, and
interaction cost/cooldown so Sky observes first and asks relevant questions only
when uncertainty and conversational context justify interrupting.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
import re
from threading import RLock
from typing import Any, Literal
from uuid import uuid4

from artificial_human.cognition.multimodal import ObservationEvent
from artificial_human.identity.constitution import (
    ENTITY_DEVELOPMENT_STAGE,
    ENTITY_NAME,
    ENTITY_PERSONALITY_FOUNDATION,
    FOUNDER_NAME,
)

CuriositySignalKind = Literal[
    "unknown_person",
    "unknown_object",
    "unfamiliar_word",
    "repeated_experience",
    "prediction_failure",
    "scene_change",
    "knowledge_gap",
]

_COMMON_STOPWORDS = frozenset(
    {
        "about", "after", "again", "against", "almost", "already", "always", "among", "another",
        "answer", "around", "asked", "because", "before", "being", "between", "build", "building",
        "called", "cannot", "change", "check", "could", "create", "created", "current", "doing",
        "during", "every", "first", "found", "from", "going", "great", "hello", "helpful", "human",
        "introduce", "just", "know", "known", "learn", "learning", "like", "looking", "maybe",
        "memory", "model", "name", "never", "other", "people", "please", "project", "question",
        "really", "remember", "right", "saying", "should", "since", "something", "started", "still",
        "system", "thank", "thanks", "their", "there", "these", "thing", "things", "think", "those",
        "today", "understand", "using", "wanted", "where", "which", "while", "working", "would",
        "artificial", "aakash", "siwach",
    }
)
_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{3,}")
_CASUAL_GREETING_RE = re.compile(
    r"^(hi|hello|hey|hey sky|hi sky|hello sky|good morning|good evening|good afternoon|how are you)[!?. ]*$",
    re.IGNORECASE,
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _epoch_seconds() -> float:
    return datetime.now(UTC).timestamp()


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _score_curiosity(
    *,
    information_gain: float,
    uncertainty: float,
    relevance: float,
    novelty: float,
    learning_value: float,
    interaction_cost: float,
) -> float:
    score = (
        0.25 * _clamp01(information_gain)
        + 0.25 * _clamp01(uncertainty)
        + 0.20 * _clamp01(relevance)
        + 0.15 * _clamp01(novelty)
        + 0.15 * _clamp01(learning_value)
        - 0.35 * _clamp01(interaction_cost)
    )
    return round(max(0.0, min(1.0, score)), 4)


@dataclass(slots=True)
class CuriosityCandidate:
    question_id: str
    signal_kind: CuriositySignalKind
    topic: str
    question: str
    information_gain: float
    uncertainty: float
    relevance: float
    novelty: float
    learning_value: float
    interaction_cost: float
    priority_score: float
    created_at: str = field(default_factory=_utc_now)
    answered: bool = False
    answer_text: str | None = None
    asked_at_epoch: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class CuriosityEngine:
    """Selectively turns perception novelty, uncertainty, and gaps into prioritized questions."""

    def __init__(
        self,
        *,
        max_candidates: int = 64,
        ask_threshold: float = 0.42,
        question_cooldown_seconds: float = 30.0,
    ) -> None:
        self._lock = RLock()
        self.ask_threshold = float(ask_threshold)
        self.question_cooldown_seconds = max(0.0, float(question_cooldown_seconds))
        self._candidates: deque[CuriosityCandidate] = deque(maxlen=max(16, max_candidates))
        self._last_asked_epoch: float | None = None

    def enqueue(
        self,
        *,
        signal_kind: CuriositySignalKind,
        topic: str,
        question: str,
        information_gain: float,
        uncertainty: float,
        relevance: float,
        novelty: float,
        learning_value: float,
        interaction_cost: float = 0.15,
    ) -> CuriosityCandidate:
        norm_topic = " ".join(topic.strip().split()).casefold()
        if not norm_topic or not question.strip():
            raise ValueError("topic and question are required")
        priority = _score_curiosity(
            information_gain=information_gain,
            uncertainty=uncertainty,
            relevance=relevance,
            novelty=novelty,
            learning_value=learning_value,
            interaction_cost=interaction_cost,
        )
        with self._lock:
            for existing in self._candidates:
                if existing.signal_kind == signal_kind and existing.topic == norm_topic and not existing.answered:
                    existing.priority_score = max(existing.priority_score, priority)
                    existing.relevance = max(existing.relevance, _clamp01(relevance))
                    return existing
            cand = CuriosityCandidate(
                question_id=f"cur-{uuid4().hex[:12]}",
                signal_kind=signal_kind,
                topic=norm_topic,
                question=question.strip(),
                information_gain=_clamp01(information_gain),
                uncertainty=_clamp01(uncertainty),
                relevance=_clamp01(relevance),
                novelty=_clamp01(novelty),
                learning_value=_clamp01(learning_value),
                interaction_cost=_clamp01(interaction_cost),
                priority_score=priority,
            )
            self._candidates.append(cand)
            return cand

    def observe_perception(
        self,
        event: ObservationEvent,
        *,
        known_user_in_session: bool = False,
        known_terms: Iterable[str] = (),
    ) -> list[CuriosityCandidate]:
        """Generate curiosity signals from live multimodal observations."""
        generated: list[CuriosityCandidate] = []
        known_set = {t.strip().casefold() for t in known_terms if t.strip()}

        if event.kind == "person_unknown" and not known_user_in_session:
            generated.append(
                self.enqueue(
                    signal_kind="unknown_person",
                    topic="unfamiliar_person_in_view",
                    question="I don't think we've met yet. What's your name?",
                    information_gain=0.9,
                    uncertainty=0.92,
                    relevance=0.95,
                    novelty=0.88,
                    learning_value=0.9,
                    interaction_cost=0.12,
                )
            )
        elif event.kind == "scene_changed" and event.delta_magnitude >= 0.12:
            generated.append(
                self.enqueue(
                    signal_kind="scene_change",
                    topic=f"scene_delta_{event.observed_at[:13]}",
                    question="Something just shifted in view — what changed there?",
                    information_gain=0.65,
                    uncertainty=0.72,
                    relevance=0.62,
                    novelty=min(1.0, event.delta_magnitude * 3.0),
                    learning_value=0.6,
                    interaction_cost=0.25,
                )
            )
        if event.transcript:
            generated.extend(self.observe_text(event.transcript, known_terms=known_set))
        return generated

    def observe_text(
        self,
        text: str,
        *,
        known_terms: Iterable[str] = (),
        prediction_error: float = 0.0,
    ) -> list[CuriosityCandidate]:
        """Identify unfamiliar terms or high prediction-error learning opportunities."""
        known_set = {t.strip().casefold() for t in known_terms if t.strip()}
        out: list[CuriosityCandidate] = []
        if prediction_error >= 0.65:
            out.append(
                self.enqueue(
                    signal_kind="prediction_failure",
                    topic="prediction_mismatch",
                    question="My expectation didn't match what actually happened — can you clarify what I missed?",
                    information_gain=0.85,
                    uncertainty=0.85,
                    relevance=0.85,
                    novelty=0.75,
                    learning_value=0.9,
                    interaction_cost=0.18,
                )
            )
        candidates = [
            match.group(0)
            for match in _WORD_RE.finditer(text)
            if match.group(0).casefold() not in _COMMON_STOPWORDS
            and match.group(0).casefold() not in known_set
        ]
        # Prefer capitalized/technical terms and cap to avoid spamming.
        for term in candidates[:2]:
            looks_technical = any(ch in term for ch in ("_", "-")) or term[0].isupper() or len(term) >= 8
            if not looks_technical:
                continue
            out.append(
                self.enqueue(
                    signal_kind="unfamiliar_word",
                    topic=term.casefold(),
                    question=f"I'm still learning about '{term}' — what does that refer to?",
                    information_gain=0.78,
                    uncertainty=0.82,
                    relevance=0.75,
                    novelty=0.8,
                    learning_value=0.82,
                    interaction_cost=0.22,
                )
            )
        return out

    def pending_questions(self, *, limit: int = 10) -> list[CuriosityCandidate]:
        with self._lock:
            pending = [c for c in self._candidates if not c.answered]
        pending.sort(key=lambda item: item.priority_score, reverse=True)
        return pending[: max(1, limit)]

    def next_question_if_appropriate(
        self,
        *,
        user_available: bool = True,
        now_epoch: float | None = None,
        mark_asked: bool = False,
    ) -> CuriosityCandidate | None:
        if not user_available:
            return None
        now = _epoch_seconds() if now_epoch is None else now_epoch
        with self._lock:
            if (
                self._last_asked_epoch is not None
                and self.question_cooldown_seconds > 0
                and (now - self._last_asked_epoch) < self.question_cooldown_seconds
            ):
                return None
            eligible = [
                c
                for c in self._candidates
                if not c.answered and c.priority_score >= self.ask_threshold and c.asked_at_epoch is None
            ]
            if not eligible:
                return None
            eligible.sort(key=lambda item: item.priority_score, reverse=True)
            chosen = eligible[0]
            if mark_asked:
                chosen.asked_at_epoch = now
                self._last_asked_epoch = now
            return chosen

    def record_answer(self, question_id: str, answer_text: str) -> CuriosityCandidate:
        cleaned = answer_text.strip()
        if not cleaned:
            raise ValueError("answer_text must be non-empty")
        with self._lock:
            for cand in self._candidates:
                if cand.question_id == question_id:
                    cand.answered = True
                    cand.answer_text = cleaned
                    return cand
        raise KeyError(f"Curiosity question {question_id!r} not found")


class SocialDialoguePolicy:
    """Computes grounded social identity & concise natural dialogue framing for Sky."""

    @staticmethod
    def analyze_turn(
        *,
        query: str,
        actor: str,
        is_creator_owner: bool,
        personal_memories: list[dict[str, Any]],
        perception_summary: dict[str, Any],
        curiosity_candidate: CuriosityCandidate | None = None,
    ) -> dict[str, Any]:
        cleaned = query.strip()
        latest_vision = perception_summary.get("latest_vision") or {}
        vision_kind = latest_vision.get("kind")

        if is_creator_owner:
            intent = "returning_creator"
        elif personal_memories:
            intent = "returning_user"
        elif vision_kind == "person_unknown":
            intent = "unknown_visitor_intro"
        elif _CASUAL_GREETING_RE.match(cleaned):
            intent = "casual_greeting"
        elif curiosity_candidate is not None:
            intent = "curious_followup"
        else:
            intent = "direct_answer"

        return {
            "entity_name": ENTITY_NAME,
            "development_stage": ENTITY_DEVELOPMENT_STAGE,
            "personality_traits": ENTITY_PERSONALITY_FOUNDATION,
            "actor": actor,
            "is_creator_owner": is_creator_owner,
            "creator_name": FOUNDER_NAME,
            "dialogue_intent": intent,
            "social_identity_known": is_creator_owner or bool(personal_memories),
            "top_curiosity_question": curiosity_candidate.as_dict() if curiosity_candidate else None,
            "concise_default": True,
        }

    @staticmethod
    def build_offline_natural_reply(
        *,
        query: str,
        is_creator_owner: bool,
        personal_memories: list[dict[str, Any]],
        perception_summary: dict[str, Any],
        curiosity_candidate: CuriosityCandidate | None = None,
    ) -> str:
        """Produce an honest, natural response without requiring an external LLM."""
        latest_vision = perception_summary.get("latest_vision") or {}
        project_mem = next((m for m in personal_memories if m.get("category") == "project_memory"), None)
        identity_mem = next((m for m in personal_memories if m.get("category") == "identity"), None)

        if is_creator_owner and _CASUAL_GREETING_RE.match(query.strip()):
            if project_mem:
                return f"Hey! You're back. Last time we were focused on: {project_mem['content']} What should we explore next?"
            return "Hey! Welcome back. What are we working on today?"
        if latest_vision.get("kind") == "person_unknown" and not is_creator_owner and not personal_memories:
            return "Hey! I'm Sky. I don't think we've met yet — what's your name?"
        if personal_memories and _CASUAL_GREETING_RE.match(query.strip()):
            who = identity_mem["content"] if identity_mem else "our earlier conversation"
            return f"Hey! Good to see you again ({who}). How's your day going?"
        if curiosity_candidate is not None:
            return f"I'm not sure about that yet. {curiosity_candidate.question}"
        return "I'm listening — tell me a bit more so I can learn what you mean."


__all__ = [
    "CuriosityCandidate",
    "CuriosityEngine",
    "CuriositySignalKind",
    "SocialDialoguePolicy",
]
