"""Deterministic retrieval over locally stored education knowledge.

This module deliberately has no provider, network, embedding-service, or LLM
dependency. It retrieves only facts in the bundled knowledge pack and abstains
when the pack cannot support an answer.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any


@dataclass(frozen=True, slots=True)
class KnowledgeEntry:
    id: str
    topic: str
    title: str
    content: str
    keywords: tuple[str, ...]
    programme: str
    level: str
    source_title: str
    source_url: str
    evidence_status: str


@dataclass(frozen=True, slots=True)
class EducationAnswer:
    question: str
    answer: str
    confidence: float
    knowledge_ids: tuple[str, ...]
    sources: tuple[str, ...]
    answered_from_internal_memory: bool
    abstained: bool


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9+#.]{2,}", text.lower())}


class EducationKnowledgeBase:
    """Read-only knowledge base loaded from version-controlled JSON assets."""

    def __init__(self, entries: tuple[KnowledgeEntry, ...]) -> None:
        if not entries:
            raise ValueError("education knowledge base must contain at least one entry")
        ids = [entry.id for entry in entries]
        if len(ids) != len(set(ids)):
            raise ValueError("education knowledge entry IDs must be unique")
        self._entries = entries

    @classmethod
    def from_json(cls, path: str | Path) -> "EducationKnowledgeBase":
        payload: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1:
            raise ValueError("unsupported education knowledge schema_version")
        entries = tuple(
            KnowledgeEntry(
                id=item["id"],
                topic=item["topic"],
                title=item["title"],
                content=item["content"],
                keywords=tuple(item.get("keywords", [])),
                programme=item.get("programme", "general"),
                level=item.get("level", "unspecified"),
                source_title=item["source"]["title"],
                source_url=item["source"]["url"],
                evidence_status=item["source"].get("evidence_status", "unverified"),
            )
            for item in payload["entries"]
        )
        return cls(entries)

    def search(self, question: str, *, limit: int = 5) -> tuple[tuple[KnowledgeEntry, float], ...]:
        if not question.strip():
            return ()
        query = _tokens(question)
        if not query:
            return ()
        ranked: list[tuple[KnowledgeEntry, float]] = []
        for entry in self._entries:
            searchable = _tokens(" ".join((
                entry.topic, entry.title, entry.content, " ".join(entry.keywords),
                entry.programme, entry.level,
            )))
            overlap = query & searchable
            if not overlap:
                continue
            # Weighted lexical relevance: exact topic/title matches matter more.
            title_tokens = _tokens(entry.title + " " + entry.topic)
            score = (len(overlap) + 1.5 * len(query & title_tokens)) / max(len(query), 1)
            score = min(score, 1.0)
            ranked.append((entry, score))
        ranked.sort(key=lambda pair: (-pair[1], pair[0].id))
        return tuple(ranked[: max(1, limit)])

    def answer(self, question: str, *, minimum_confidence: float = 0.18) -> EducationAnswer:
        matches = self.search(question, limit=4)
        if not matches or matches[0][1] < minimum_confidence:
            return EducationAnswer(
                question=question,
                answer=(
                    "I don't have enough verified information in my internal education "
                    "memory to answer that yet. This topic needs to be learned and assessed."
                ),
                confidence=matches[0][1] if matches else 0.0,
                knowledge_ids=(),
                sources=(),
                answered_from_internal_memory=True,
                abstained=True,
            )
        selected = [(entry, score) for entry, score in matches if score >= max(minimum_confidence, matches[0][1] * 0.55)]
        paragraphs = [f"{entry.title}: {entry.content}" for entry, _ in selected[:3]]
        sources = tuple(dict.fromkeys(
            f"{entry.source_title} — {entry.source_url} [{entry.evidence_status}]"
            for entry, _ in selected[:3]
        ))
        return EducationAnswer(
            question=question,
            answer="\n\n".join(paragraphs),
            confidence=round(matches[0][1], 3),
            knowledge_ids=tuple(entry.id for entry, _ in selected[:3]),
            sources=sources,
            answered_from_internal_memory=True,
            abstained=False,
        )

    @property
    def size(self) -> int:
        return len(self._entries)


def load_default_knowledge_base() -> EducationKnowledgeBase:
    """Load bundled education assets; no network or provider is contacted."""
    asset = Path(__file__).with_name("data") / "starter_curriculum.json"
    return EducationKnowledgeBase.from_json(asset)
