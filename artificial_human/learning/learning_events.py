"""Shared LearningEvent bus, provenance trust hierarchy & runtime autonomy levels."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import IntEnum, StrEnum
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

from artificial_human.core.events import EventBus


class SourceKind(StrEnum):
    """Source provenance categories ranked by epistemic trust."""

    OFFICIAL_DOCS = "official_docs"
    TEXTBOOK_CURRICULUM = "textbook_curriculum"
    EXPERIMENT_RESULT = "experiment_result"
    USER_CORRECTION = "user_correction"
    AH_HYPOTHESIS = "ah_hypothesis"
    LLM_EXPLANATION = "llm_explanation"


SOURCE_TRUST_WEIGHT: dict[SourceKind, float] = {
    SourceKind.OFFICIAL_DOCS: 0.95,
    SourceKind.TEXTBOOK_CURRICULUM: 0.90,
    SourceKind.EXPERIMENT_RESULT: 0.88,
    SourceKind.USER_CORRECTION: 0.80,
    SourceKind.AH_HYPOTHESIS: 0.45,
    SourceKind.LLM_EXPLANATION: 0.35,
}


class AutonomyLevel(IntEnum):
    """Runtime-enforced permission tiers for developmental & software actions."""

    OBSERVE = 0  # Detect gaps and propose objectives (no approval needed)
    LEARN = 1  # Update approved knowledge & bounded neural state (policy-controlled)
    EXPERIMENT = 2  # Generate & test candidate code inside isolated workspace
    EVOLVE_PRODUCTION = 3  # Merge source changes & deploy (explicit owner approval required)


CANONICAL_EVENT_TYPES = frozenset({
    "experience.received",
    "memory.created",
    "knowledge.proposed",
    "knowledge.verified",
    "learning.assessed",
    "learning.feedback_received",
    "neural.adaptation.completed",
    "capability.gap_detected",
    "development.proposed",
    "development.tested",
    "development.approved",
    "development.deployed",
})


def enforce_autonomy_gate(
    level: AutonomyLevel,
    *,
    owner_approved: bool = False,
    sandbox_verified: bool = False,
) -> None:
    """Runtime gate preventing unapproved production mutation or privilege escalation."""
    if level == AutonomyLevel.EVOLVE_PRODUCTION:
        if not sandbox_verified:
            raise PermissionError("Level 3 production evolution requires verified sandbox evidence.")
        if not owner_approved:
            raise PermissionError("Level 3 production evolution requires explicit owner approval.")


def calibrate_source_confidence(source_kind: SourceKind, *, verified: bool = False, supporting_count: int = 1) -> float:
    """Compute evidence-based confidence instead of trusting arbitrary raw LLM claims."""
    base = SOURCE_TRUST_WEIGHT[source_kind]
    if source_kind in {SourceKind.LLM_EXPLANATION, SourceKind.AH_HYPOTHESIS} and not verified:
        # Unverified hypotheses and LLM text stay strictly below verified factual threshold.
        return round(min(0.49, base), 4)
    boost = min(0.04, 0.015 * max(0, supporting_count - 1))
    return round(min(0.99, base + boost), 4)


@dataclass(frozen=True, slots=True)
class LearningEvent:
    """Decoupled shared event exchanged across experience, memory, neural & dev subsystems."""

    event_type: str
    subject: str
    source: str
    outcome: str
    context: dict[str, Any] = field(default_factory=dict)
    evidence: tuple[str, ...] = ()
    confidence: float = 0.5
    event_id: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(tz=UTC).isoformat())

    def __post_init__(self) -> None:
        if self.event_type not in CANONICAL_EVENT_TYPES:
            raise ValueError(f"Unsupported learning event_type: {self.event_type!r}")
        if not self.event_id:
            digest = hashlib.sha256(
                f"{self.event_type}:{self.subject}:{self.source}:{self.created_at}".encode()
            ).hexdigest()[:16]
            object.__setattr__(self, "event_id", f"lev_{digest}")

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "evidence": list(self.evidence),
        }


class LearningEventLog:
    """Routes LearningEvents via EventBus with RAM history & optional SQLite persistence."""

    def __init__(
        self,
        *,
        bus: EventBus | None = None,
        storage_path: str | Path | None = None,
        max_events: int = 1_000,
    ) -> None:
        self.bus = bus or EventBus()
        self.storage_path = Path(storage_path) if storage_path is not None else None
        self._events: deque[LearningEvent] = deque(maxlen=max(32, max_events))
        if self.storage_path is not None:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_sqlite()
            self._load_sqlite()

    def _connect(self) -> sqlite3.Connection:
        assert self.storage_path is not None
        conn = sqlite3.connect(self.storage_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_sqlite(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS shared_learning_events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    source TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    context_json TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def _load_sqlite(self) -> None:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM shared_learning_events ORDER BY created_at ASC"
            ).fetchall()
        for r in rows:
            self._events.append(
                LearningEvent(
                    event_id=str(r["event_id"]),
                    event_type=str(r["event_type"]),
                    subject=str(r["subject"]),
                    source=str(r["source"]),
                    outcome=str(r["outcome"]),
                    context=dict(json.loads(str(r["context_json"]))),
                    evidence=tuple(json.loads(str(r["evidence_json"]))),
                    confidence=float(r["confidence"]),
                    created_at=str(r["created_at"]),
                )
            )

    def emit(self, event: LearningEvent) -> LearningEvent:
        """Append event, persist if SQLite enabled, and notify subscribed subsystems."""
        self._events.append(event)
        if self.storage_path is not None:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO shared_learning_events (
                        event_id, event_type, subject, source, outcome,
                        context_json, evidence_json, confidence, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.event_id,
                        event.event_type,
                        event.subject,
                        event.source,
                        event.outcome,
                        json.dumps(event.context, sort_keys=True),
                        json.dumps(list(event.evidence)),
                        event.confidence,
                        event.created_at,
                    ),
                )
        self.bus.publish(event.event_type, event)
        return event

    def recent(self, *, event_type: str | None = None, limit: int = 50) -> list[LearningEvent]:
        rows = list(self._events)
        if event_type:
            rows = [e for e in rows if e.event_type == event_type]
        return rows[-max(1, limit) :]
