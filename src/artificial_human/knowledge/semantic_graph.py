"""Structured Semantic Knowledge Graph & provider-independent concept-relation engine.

Stores verified concepts, typed relationships (e.g. ``Java --uses--> JVM``), examples,
provenance, version supersession history, and neural retrieval priority without depending
on an external LLM for recall or structured reasoning.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
import json
from pathlib import Path
import sqlite3
from typing import Any

from artificial_human.autonomy.code_intelligence import tokenize_code
from artificial_human.learning.learning_events import (
    SourceKind,
    calibrate_source_confidence,
)

RELATION_TYPES = frozenset({
    "is_a",
    "uses",
    "supports",
    "contains",
    "has_modifier",
    "has_return_type",
    "accepts",
    "prerequisite",
    "depends_on",
    "contrasts_with",
})


@dataclass(frozen=True, slots=True)
class ConceptNode:
    concept_id: str
    name: str
    definition: str
    topic: str
    source: str
    source_kind: str
    verification_status: str  # verified | provisional | superseded | conflicted
    confidence: float
    examples: tuple[str, ...] = ()
    version: int = 1
    supersedes_id: str | None = None
    superseded_by: str | None = None
    correction_reason: str = ""
    retrieval_priority: float = 1.0
    created_at: str = field(default_factory=lambda: datetime.now(tz=UTC).isoformat())

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ConceptRelation:
    source_id: str
    relation: str
    target_id: str
    source: str
    weight: float = 1.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ProviderIndependentAnswer:
    """Result generated strictly from verified semantic graph without calling any LLM."""

    query: str
    answered: bool
    answer_text: str
    matched_concepts: tuple[str, ...]
    relations_used: tuple[str, ...]
    sources: tuple[str, ...]
    confidence: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class SemanticKnowledgeGraph:
    """Versioned concept-relation graph supporting LLM-free recall, traversal & restart persistence."""

    def __init__(self, *, storage_path: str | Path | None = None) -> None:
        self.storage_path = Path(storage_path) if storage_path is not None else None
        self._nodes: dict[str, ConceptNode] = {}  # versioned row_id -> ConceptNode
        self._active_by_id: dict[str, str] = {}  # logical concept_id -> current row_id
        self._relations: dict[tuple[str, str, str], ConceptRelation] = {}
        self._version_seq = 0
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
                CREATE TABLE IF NOT EXISTS semantic_concepts (
                    row_id TEXT PRIMARY KEY,
                    concept_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    definition TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    source TEXT NOT NULL,
                    source_kind TEXT NOT NULL,
                    verification_status TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    examples_json TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    supersedes_id TEXT,
                    superseded_by TEXT,
                    correction_reason TEXT NOT NULL,
                    retrieval_priority REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS semantic_relations (
                    source_id TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    weight REAL NOT NULL,
                    PRIMARY KEY (source_id, relation, target_id)
                );
                """
            )

    def _load_sqlite(self) -> None:
        with self._connect() as conn:
            for r in conn.execute("SELECT * FROM semantic_concepts ORDER BY version ASC, created_at ASC"):
                node = ConceptNode(
                    concept_id=str(r["concept_id"]),
                    name=str(r["name"]),
                    definition=str(r["definition"]),
                    topic=str(r["topic"]),
                    source=str(r["source"]),
                    source_kind=str(r["source_kind"]),
                    verification_status=str(r["verification_status"]),
                    confidence=float(r["confidence"]),
                    examples=tuple(json.loads(str(r["examples_json"]))),
                    version=int(r["version"]),
                    supersedes_id=r["supersedes_id"],
                    superseded_by=r["superseded_by"],
                    correction_reason=str(r["correction_reason"]),
                    retrieval_priority=float(r["retrieval_priority"]),
                    created_at=str(r["created_at"]),
                )
                row_id = str(r["row_id"])
                self._nodes[row_id] = node
                if node.superseded_by is None:
                    self._active_by_id[node.concept_id] = row_id
                self._version_seq += 1

            for rel in conn.execute("SELECT * FROM semantic_relations"):
                cr = ConceptRelation(
                    source_id=str(rel["source_id"]),
                    relation=str(rel["relation"]),
                    target_id=str(rel["target_id"]),
                    source=str(rel["source"]),
                    weight=float(rel["weight"]),
                )
                self._relations[(cr.source_id, cr.relation, cr.target_id)] = cr

    def _save_node(self, row_id: str, node: ConceptNode) -> None:
        if self.storage_path is None:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO semantic_concepts (
                    row_id, concept_id, name, definition, topic, source, source_kind,
                    verification_status, confidence, examples_json, version,
                    supersedes_id, superseded_by, correction_reason, retrieval_priority, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row_id,
                    node.concept_id,
                    node.name,
                    node.definition,
                    node.topic,
                    node.source,
                    node.source_kind,
                    node.verification_status,
                    node.confidence,
                    json.dumps(list(node.examples)),
                    node.version,
                    node.supersedes_id,
                    node.superseded_by,
                    node.correction_reason,
                    node.retrieval_priority,
                    node.created_at,
                ),
            )

    def _save_relation(self, rel: ConceptRelation) -> None:
        if self.storage_path is None:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO semantic_relations (source_id, relation, target_id, source, weight)
                VALUES (?, ?, ?, ?, ?)
                """,
                (rel.source_id, rel.relation, rel.target_id, rel.source, rel.weight),
            )

    def upsert_concept(
        self,
        *,
        concept_id: str,
        name: str,
        definition: str,
        topic: str = "general",
        source: str,
        source_kind: SourceKind = SourceKind.OFFICIAL_DOCS,
        examples: tuple[str, ...] = (),
        correction_reason: str = "",
        promote_verified: bool = True,
    ) -> tuple[ConceptNode, bool]:
        """Add, deduplicate, or version-supersede a concept with source provenance."""
        cid = concept_id.strip().lower().replace(" ", "_")
        if not cid or not definition.strip():
            raise ValueError("concept_id and definition are required.")

        # Never auto-promote raw LLM text or hypotheses to verified status.
        is_verified = promote_verified and source_kind not in {SourceKind.LLM_EXPLANATION, SourceKind.AH_HYPOTHESIS}
        ver_status = "verified" if is_verified else "provisional"
        conf = calibrate_source_confidence(source_kind, verified=is_verified)

        cur_row_id = self._active_by_id.get(cid)
        cur_node = self._nodes.get(cur_row_id) if cur_row_id else None
        if cur_node is not None:
            same_def = " ".join(cur_node.definition.split()).casefold() == " ".join(definition.split()).casefold()
            if same_def:
                return cur_node, True  # Deduplicated

        self._version_seq += 1
        new_row_id = f"{cid}__v{(cur_node.version + 1) if cur_node else 1}_{self._version_seq}"
        if cur_node is not None and cur_row_id is not None:
            old_updated = ConceptNode(**{**cur_node.as_dict(), "superseded_by": new_row_id})
            self._nodes[cur_row_id] = old_updated
            self._save_node(cur_row_id, old_updated)

        node = ConceptNode(
            concept_id=cid,
            name=name.strip(),
            definition=definition.strip(),
            topic=topic.strip(),
            source=source.strip(),
            source_kind=source_kind.value,
            verification_status=ver_status,
            confidence=conf,
            examples=examples,
            version=(cur_node.version + 1) if cur_node else 1,
            supersedes_id=cur_row_id,
            superseded_by=None,
            correction_reason=correction_reason.strip(),
        )
        self._nodes[new_row_id] = node
        self._active_by_id[cid] = new_row_id
        self._save_node(new_row_id, node)
        return node, False

    def add_relation(
        self,
        source_id: str,
        relation: str,
        target_id: str,
        *,
        source: str,
        weight: float = 1.0,
    ) -> ConceptRelation:
        if relation not in RELATION_TYPES:
            raise ValueError(f"Unsupported relation type: {relation!r}")
        rel = ConceptRelation(
            source_id=source_id.strip().lower(),
            relation=relation,
            target_id=target_id.strip().lower(),
            source=source.strip(),
            weight=max(0.1, min(3.0, float(weight))),
        )
        self._relations[(rel.source_id, rel.relation, rel.target_id)] = rel
        self._save_relation(rel)
        return rel

    def adjust_priority(self, concept_id: str, delta: float) -> None:
        """Apply feedback from neural/assessment outcomes to retrieval priority."""
        cid = concept_id.strip().lower()
        row_id = self._active_by_id.get(cid)
        if not row_id or row_id not in self._nodes:
            return
        cur = self._nodes[row_id]
        nxt_prio = round(max(0.25, min(2.5, cur.retrieval_priority + delta)), 4)
        updated = ConceptNode(**{**cur.as_dict(), "retrieval_priority": nxt_prio})
        self._nodes[row_id] = updated
        self._save_node(row_id, updated)

    def get_concept(self, concept_id: str) -> ConceptNode | None:
        row_id = self._active_by_id.get(concept_id.strip().lower())
        return self._nodes.get(row_id) if row_id else None

    def version_history(self, concept_id: str) -> list[ConceptNode]:
        cid = concept_id.strip().lower()
        rows = [n for n in self._nodes.values() if n.concept_id == cid]
        rows.sort(key=lambda n: n.version)
        return rows

    def related_edges(self, concept_id: str, *, max_hops: int = 2) -> list[ConceptRelation]:
        """Traverse outgoing and incoming semantic edges up to ``max_hops``."""
        start = concept_id.strip().lower()
        visited: set[str] = {start}
        queue: deque[tuple[str, int]] = deque([(start, 0)])
        collected: list[ConceptRelation] = []
        seen_keys: set[tuple[str, str, str]] = set()
        while queue:
            cur, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for key, rel in self._relations.items():
                if rel.source_id == cur or rel.target_id == cur:
                    if key not in seen_keys:
                        seen_keys.add(key)
                        collected.append(rel)
                    other = rel.target_id if rel.source_id == cur else rel.source_id
                    if other not in visited:
                        visited.add(other)
                        queue.append((other, depth + 1))
        return collected

    def search_concepts(
        self,
        query: str,
        *,
        top_k: int = 5,
        verified_only: bool = True,
        hop_expand: bool = True,
    ) -> list[tuple[float, ConceptNode]]:
        """Deterministic hybrid concept retrieval combining lexical match, graph neighbors & priority."""
        q_tokens = set(tokenize_code(query))
        if not q_tokens:
            return []
        direct_scores: dict[str, float] = {}
        nodes_by_cid: dict[str, ConceptNode] = {}
        for row_id in self._active_by_id.values():
            node = self._nodes[row_id]
            if verified_only and node.verification_status != "verified":
                continue
            nodes_by_cid[node.concept_id] = node
            text_tokens = set(tokenize_code(f"{node.concept_id} {node.name} {node.definition} {node.topic}"))
            overlap = len(q_tokens & text_tokens)
            if overlap > 0:
                name_bonus = 0.5 if node.name.casefold() in query.casefold() or node.concept_id in query.casefold() else 0.0
                score = ((overlap / len(q_tokens)) + name_bonus) * node.confidence * node.retrieval_priority
                direct_scores[node.concept_id] = score

        if hop_expand and direct_scores:
            # Accumulate spreading activation across verified semantic edges so multi-supported neighbors rank higher.
            base_snapshot = list(direct_scores.items())
            for cid, base_score in base_snapshot:
                for rel in self.related_edges(cid, max_hops=1):
                    neighbor = rel.target_id if rel.source_id == cid else rel.source_id
                    if neighbor in nodes_by_cid and neighbor != cid:
                        spread = 0.45 * base_score * min(1.8, rel.weight)
                        direct_scores[neighbor] = direct_scores.get(neighbor, 0.0) + spread

        ranked = [
            (round(score, 4), nodes_by_cid[cid])
            for cid, score in direct_scores.items()
            if cid in nodes_by_cid
        ]
        ranked.sort(key=lambda item: (-item[0], item[1].concept_id))
        return ranked[: max(1, top_k)]

    def answer_without_llm(
        self,
        query: str,
        *,
        verified_only: bool = True,
        hop_expand: bool = True,
    ) -> ProviderIndependentAnswer:
        """Synthesize a source-attributed answer purely from stored concepts & relations."""
        hits = self.search_concepts(query, top_k=4, verified_only=verified_only, hop_expand=hop_expand)
        if not hits:
            return ProviderIndependentAnswer(
                query=query,
                answered=False,
                answer_text="Insufficient verified knowledge stored to answer reliably without guessing.",
                matched_concepts=(),
                relations_used=(),
                sources=(),
                confidence=0.0,
            )
        lines: list[str] = []
        matched_ids: list[str] = []
        rel_strings: list[str] = []
        sources: list[str] = []
        for _, node in hits:
            matched_ids.append(node.concept_id)
            lines.append(f"{node.name}: {node.definition}")
            if node.examples:
                lines.append(f"Example: {node.examples[0]}")
            if node.source not in sources:
                sources.append(node.source)
            for rel in self.related_edges(node.concept_id, max_hops=1)[:4]:
                rel_s = f"{rel.source_id} --{rel.relation}--> {rel.target_id}"
                if rel_s not in rel_strings:
                    rel_strings.append(rel_s)
        if rel_strings:
            lines.append("Relationships: " + "; ".join(rel_strings[:6]))
        avg_conf = round(sum(n.confidence for _, n in hits) / len(hits), 4)
        return ProviderIndependentAnswer(
            query=query,
            answered=True,
            answer_text="\n".join(lines),
            matched_concepts=tuple(matched_ids),
            relations_used=tuple(rel_strings[:8]),
            sources=tuple(sources),
            confidence=avg_conf,
        )

    def coverage_stats(self) -> dict[str, Any]:
        active = [self._nodes[rid] for rid in self._active_by_id.values()]
        verified = [n for n in active if n.verification_status == "verified"]
        return {
            "total_concept_versions": len(self._nodes),
            "active_concepts": len(active),
            "verified_concepts": len(verified),
            "provisional_concepts": len(active) - len(verified),
            "relations_count": len(self._relations),
            "persistence_mode": "sqlite" if self.storage_path is not None else "ram_only",
        }
