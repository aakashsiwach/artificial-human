"""Milestone 3: Persistent knowledge store — attribution, licenses, dedup, versioning & experiment lessons.

Default mode is bounded RAM-only (no implicit SQLite creation). Pass an explicit
``storage_path`` to opt into durable SQLite storage across restarts.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Literal

from artificial_human.autonomy.code_intelligence import tokenize_code

_PERMISSIVE_LICENSES = frozenset({
    "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Unlicense", "CC0-1.0", "0BSD",
})
_RESTRICTIVE_LICENSES = frozenset({"GPL-2.0", "GPL-3.0", "AGPL-3.0", "LGPL-2.1", "LGPL-3.0"})


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat()


def _normalize_digest(title: str, content: str, topic: str) -> str:
    normalized = " ".join(f"{topic.casefold()} {title.casefold()} {content.casefold()}".split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True, slots=True)
class KnowledgeEntry:
    """Single versioned knowledge artifact with source attribution and license provenance."""

    entry_id: str
    logical_key: str
    title: str
    content: str
    topic: str
    source_url: str
    repository: str
    license_spdx: str
    attribution: str
    content_digest: str
    confidence: float
    version: int
    reinforcements: int
    supersedes_id: str | None
    superseded_by: str | None
    experiment_outcome: str  # knowledge | success | failure
    tags: tuple[str, ...]
    created_at: str
    updated_at: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LearningHistoryEvent:
    """Immutable audit trail event for learning, deduplication, versioning & experiments."""

    event_id: str
    entry_id: str
    action: str  # created | reinforced | superseded | experiment_success | experiment_failure
    confidence_after: float
    version: int
    note: str
    created_at: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class PersistentKnowledgeStore:
    """RAM-default, opt-in SQLite long-term learning database with versioning & attribution."""

    def __init__(
        self,
        *,
        storage_path: str | Path | None = None,
        max_entries: int = 2_000,
        max_history: int = 5_000,
    ) -> None:
        self.storage_path = Path(storage_path) if storage_path is not None else None
        self.max_entries = max(16, max_entries)
        self._entries: dict[str, KnowledgeEntry] = {}
        self._digest_to_id: dict[str, str] = {}
        self._order: deque[str] = deque()
        self._history: deque[LearningHistoryEvent] = deque(maxlen=max_history)
        self._counter = 0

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
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS knowledge_entries (
                    entry_id TEXT PRIMARY KEY,
                    logical_key TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    repository TEXT NOT NULL,
                    license_spdx TEXT NOT NULL,
                    attribution TEXT NOT NULL,
                    content_digest TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    version INTEGER NOT NULL,
                    reinforcements INTEGER NOT NULL,
                    supersedes_id TEXT,
                    superseded_by TEXT,
                    experiment_outcome TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_knowledge_digest ON knowledge_entries(content_digest);
                CREATE TABLE IF NOT EXISTS learning_history (
                    event_id TEXT PRIMARY KEY,
                    entry_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    confidence_after REAL NOT NULL,
                    version INTEGER NOT NULL,
                    note TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def _load_sqlite(self) -> None:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM knowledge_entries ORDER BY created_at ASC").fetchall()
            for r in rows:
                entry = KnowledgeEntry(
                    entry_id=str(r["entry_id"]),
                    logical_key=str(r["logical_key"]),
                    title=str(r["title"]),
                    content=str(r["content"]),
                    topic=str(r["topic"]),
                    source_url=str(r["source_url"]),
                    repository=str(r["repository"]),
                    license_spdx=str(r["license_spdx"]),
                    attribution=str(r["attribution"]),
                    content_digest=str(r["content_digest"]),
                    confidence=float(r["confidence"]),
                    version=int(r["version"]),
                    reinforcements=int(r["reinforcements"]),
                    supersedes_id=r["supersedes_id"],
                    superseded_by=r["superseded_by"],
                    experiment_outcome=str(r["experiment_outcome"]),
                    tags=tuple(json.loads(str(r["tags_json"]))),
                    created_at=str(r["created_at"]),
                    updated_at=str(r["updated_at"]),
                )
                self._entries[entry.entry_id] = entry
                if entry.superseded_by is None:
                    self._digest_to_id[entry.content_digest] = entry.entry_id
                self._order.append(entry.entry_id)

            hist_rows = conn.execute("SELECT * FROM learning_history ORDER BY created_at ASC").fetchall()
            for h in hist_rows:
                self._history.append(
                    LearningHistoryEvent(
                        event_id=str(h["event_id"]),
                        entry_id=str(h["entry_id"]),
                        action=str(h["action"]),
                        confidence_after=float(h["confidence_after"]),
                        version=int(h["version"]),
                        note=str(h["note"]),
                        created_at=str(h["created_at"]),
                    )
                )
        self._counter = len(self._entries) + len(self._history)

    def _persist_entry(self, entry: KnowledgeEntry) -> None:
        if self.storage_path is None:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO knowledge_entries (
                    entry_id, logical_key, title, content, topic, source_url,
                    repository, license_spdx, attribution, content_digest,
                    confidence, version, reinforcements, supersedes_id, superseded_by,
                    experiment_outcome, tags_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.entry_id,
                    entry.logical_key,
                    entry.title,
                    entry.content,
                    entry.topic,
                    entry.source_url,
                    entry.repository,
                    entry.license_spdx,
                    entry.attribution,
                    entry.content_digest,
                    entry.confidence,
                    entry.version,
                    entry.reinforcements,
                    entry.supersedes_id,
                    entry.superseded_by,
                    entry.experiment_outcome,
                    json.dumps(list(entry.tags)),
                    entry.created_at,
                    entry.updated_at,
                ),
            )

    def _record_event(self, event: LearningHistoryEvent) -> None:
        self._history.append(event)
        if self.storage_path is None:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO learning_history (
                    event_id, entry_id, action, confidence_after, version, note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.entry_id,
                    event.action,
                    event.confidence_after,
                    event.version,
                    event.note,
                    event.created_at,
                ),
            )

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}_{self._counter:06d}_{hashlib.sha256(f'{prefix}:{self._counter}:{_utc_now()}'.encode()).hexdigest()[:8]}"

    def _evict_if_full(self) -> None:
        while len(self._entries) >= self.max_entries and self._order:
            oldest_id = self._order.popleft()
            old = self._entries.pop(oldest_id, None)
            if old and self._digest_to_id.get(old.content_digest) == oldest_id:
                self._digest_to_id.pop(old.content_digest, None)

    def learn(
        self,
        *,
        title: str,
        content: str,
        topic: str = "general",
        source_url: str = "",
        repository: str = "",
        license_spdx: str = "NOASSERTION",
        attribution: str = "",
        logical_key: str | None = None,
        confidence: float = 0.7,
        experiment_outcome: Literal["knowledge", "success", "failure"] = "knowledge",
        tags: tuple[str, ...] = (),
        note: str = "",
    ) -> tuple[KnowledgeEntry, bool]:
        """Store or deduplicate/version a learned fact with license provenance.

        Returns ``(entry, deduplicated)`` where ``deduplicated=True`` means an
        identical active digest already existed and had its confidence reinforced.
        """
        clean_title = title.strip()[:240]
        clean_content = content.strip()[:24_000]
        if not clean_title or not clean_content:
            raise ValueError("title and content must be non-empty")
        bounded_conf = round(min(0.99, max(0.05, float(confidence))), 4)
        digest = _normalize_digest(clean_title, clean_content, topic)
        now = _utc_now()

        existing_id = self._digest_to_id.get(digest)
        if existing_id and existing_id in self._entries:
            cur = self._entries[existing_id]
            new_conf = round(min(0.99, cur.confidence + 0.1 * (1.0 - cur.confidence)), 4)
            updated = KnowledgeEntry(
                entry_id=cur.entry_id,
                logical_key=cur.logical_key,
                title=cur.title,
                content=cur.content,
                topic=cur.topic,
                source_url=cur.source_url or source_url.strip(),
                repository=cur.repository or repository.strip(),
                license_spdx=cur.license_spdx if cur.license_spdx != "NOASSERTION" else license_spdx.strip(),
                attribution=cur.attribution or attribution.strip(),
                content_digest=cur.content_digest,
                confidence=new_conf,
                version=cur.version,
                reinforcements=cur.reinforcements + 1,
                supersedes_id=cur.supersedes_id,
                superseded_by=cur.superseded_by,
                experiment_outcome=cur.experiment_outcome,
                tags=tuple(sorted(set(cur.tags) | set(tags))),
                created_at=cur.created_at,
                updated_at=now,
            )
            self._entries[updated.entry_id] = updated
            self._persist_entry(updated)
            self._record_event(
                LearningHistoryEvent(
                    event_id=self._next_id("hist"),
                    entry_id=updated.entry_id,
                    action="reinforced",
                    confidence_after=updated.confidence,
                    version=updated.version,
                    note=note or "Deduplicated exact match; reinforced confidence.",
                    created_at=now,
                )
            )
            return updated, True

        key = (logical_key or f"{topic}:{clean_title[:60].casefold()}").strip()
        prior_active = next(
            (
                e
                for e in self._entries.values()
                if e.logical_key == key and e.superseded_by is None
            ),
            None,
        )
        new_id = self._next_id("know")
        version = (prior_active.version + 1) if prior_active else 1

        if prior_active is not None:
            superseded_old = KnowledgeEntry(
                **{**prior_active.as_dict(), "superseded_by": new_id, "updated_at": now}
            )
            self._entries[prior_active.entry_id] = superseded_old
            self._digest_to_id.pop(prior_active.content_digest, None)
            self._persist_entry(superseded_old)
        else:
            self._evict_if_full()

        entry = KnowledgeEntry(
            entry_id=new_id,
            logical_key=key,
            title=clean_title,
            content=clean_content,
            topic=topic.strip() or "general",
            source_url=source_url.strip(),
            repository=repository.strip(),
            license_spdx=(license_spdx.strip() or "NOASSERTION"),
            attribution=attribution.strip(),
            content_digest=digest,
            confidence=bounded_conf,
            version=version,
            reinforcements=1,
            supersedes_id=prior_active.entry_id if prior_active else None,
            superseded_by=None,
            experiment_outcome=experiment_outcome,
            tags=tuple(sorted(set(tags))),
            created_at=now,
            updated_at=now,
        )
        self._entries[entry.entry_id] = entry
        self._digest_to_id[entry.content_digest] = entry.entry_id
        self._order.append(entry.entry_id)
        self._persist_entry(entry)
        self._record_event(
            LearningHistoryEvent(
                event_id=self._next_id("hist"),
                entry_id=entry.entry_id,
                action="superseded" if prior_active else "created",
                confidence_after=entry.confidence,
                version=entry.version,
                note=note or ("Superseded prior version." if prior_active else "Learned new knowledge entry."),
                created_at=now,
            )
        )
        return entry, False

    def record_experiment(
        self,
        *,
        hypothesis: str,
        target_files: tuple[str, ...],
        outcome: Literal["success", "failure"],
        lesson: str,
        metrics_delta: dict[str, float] | None = None,
        error_summary: str = "",
        repository: str = "",
    ) -> KnowledgeEntry:
        """Record a measured experiment outcome so future planning avoids pitfalls & reuses wins."""
        if outcome not in {"success", "failure"}:
            raise ValueError("outcome must be 'success' or 'failure'")
        details = [f"Hypothesis: {hypothesis}", f"Files: {', '.join(target_files) or 'none'}", f"Lesson: {lesson}"]
        if metrics_delta:
            details.append(f"Metrics delta: {json.dumps(metrics_delta, sort_keys=True)}")
        if error_summary:
            details.append(f"Error: {error_summary[:1000]}")
        entry, _ = self.learn(
            title=f"Experiment ({outcome}): {hypothesis[:120]}",
            content="\n".join(details),
            topic="experiment",
            repository=repository,
            license_spdx="MIT",
            attribution="internal_self_development",
            logical_key=f"experiment:{','.join(sorted(target_files))}:{hashlib.sha256(hypothesis.encode()).hexdigest()[:10]}",
            confidence=0.88 if outcome == "success" else 0.82,
            experiment_outcome=outcome,
            tags=("experiment", outcome, *target_files[:5]),
            note=f"Recorded {outcome} experiment outcome.",
        )
        return entry

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_confidence: float = 0.0,
        include_superseded: bool = False,
        outcome_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve ranked knowledge weighted by query overlap and learned confidence."""
        q_tokens = set(tokenize_code(query))
        results: list[tuple[float, KnowledgeEntry]] = []
        for entry in self._entries.values():
            if not include_superseded and entry.superseded_by is not None:
                continue
            if entry.confidence < min_confidence:
                continue
            if outcome_filter and entry.experiment_outcome != outcome_filter:
                continue
            doc_tokens = set(tokenize_code(f"{entry.title} {entry.topic} {entry.content} {' '.join(entry.tags)}"))
            if not q_tokens:
                score = entry.confidence
            else:
                overlap = len(q_tokens & doc_tokens)
                if overlap == 0:
                    continue
                lexical = overlap / max(1, len(q_tokens))
                score = round(lexical * (0.55 + 0.45 * entry.confidence), 4)
            results.append((score, entry))
        results.sort(key=lambda item: (-item[0], -item[1].confidence, item[1].entry_id))
        return [{"score": s, **e.as_dict()} for s, e in results[: max(1, top_k)]]

    def history(self, entry_id: str | None = None) -> list[LearningHistoryEvent]:
        events = list(self._history)
        if entry_id is not None:
            events = [e for e in events if e.entry_id == entry_id]
        return events

    def version_chain(self, entry_id: str) -> list[KnowledgeEntry]:
        """Follow supersession links backward from the given entry to v1."""
        chain: list[KnowledgeEntry] = []
        cur = self._entries.get(entry_id)
        seen: set[str] = set()
        while cur is not None and cur.entry_id not in seen:
            seen.add(cur.entry_id)
            chain.append(cur)
            cur = self._entries.get(cur.supersedes_id) if cur.supersedes_id else None
        chain.reverse()
        return chain

    def license_report(self) -> dict[str, Any]:
        active = [e for e in self._entries.values() if e.superseded_by is None]
        permissive = [e.entry_id for e in active if e.license_spdx in _PERMISSIVE_LICENSES]
        restrictive = [e.entry_id for e in active if e.license_spdx in _RESTRICTIVE_LICENSES]
        unverified = [e.entry_id for e in active if e.license_spdx not in (_PERMISSIVE_LICENSES | _RESTRICTIVE_LICENSES)]
        return {
            "active_entries": len(active),
            "permissive_count": len(permissive),
            "restrictive_count": len(restrictive),
            "unverified_license_count": len(unverified),
            "restrictive_entry_ids": restrictive,
        }

    def summary(self) -> dict[str, Any]:
        active = [e for e in self._entries.values() if e.superseded_by is None]
        successes = sum(1 for e in active if e.experiment_outcome == "success")
        failures = sum(1 for e in active if e.experiment_outcome == "failure")
        return {
            "persistence_mode": "sqlite" if self.storage_path is not None else "ram_only",
            "total_entries": len(self._entries),
            "active_entries": len(active),
            "superseded_entries": len(self._entries) - len(active),
            "experiment_successes": successes,
            "experiment_failures": failures,
            "history_events": len(self._history),
        }
