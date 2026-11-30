"""Provenance-aware curriculum knowledge graph (boards, syllabi, courses, concepts).

Every node cites at least one :class:`SourceRecord`, and every source states how
it was verified:

* ``verified_official``: fetched from the issuing body, with retrieval date
  and SHA-256 of the document;
* ``original_summary``: original explanatory text written in this repository,
  not an official syllabus;
* ``unavailable``: an official document was looked for but could not be
  retrieved. It is recorded so the gap is visible and is never filled from
  memory.

Coverage is explicit per syllabus or course (``not_started``, ``outline_only``,
``partial``, ``source_verified``, ``complete``). ``complete`` is refused unless
the syllabus cites a verified official source and every unit both teaches at
least one concept with an authored explanation and is assessed. A
structure-only mapping can reach ``source_verified`` at most.

Typed relations: ``prerequisite``, ``part_of``, ``related_to``, ``teaches``,
``assessed_by`` and ``learned_from``. Prerequisite cycles are rejected.
Curriculum knowledge reaches the organism through retrieval with citations,
or through :meth:`CurriculumGraph.teach`, which writes ``instructed`` semantic
facts. It is never written directly into neural weights.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

NODE_KINDS = frozenset({"board", "programme", "syllabus", "course", "unit", "topic", "concept",
                        "outcome", "exercise", "reference"})
RELATIONS = frozenset({"prerequisite", "part_of", "related_to", "teaches", "assessed_by",
                       "learned_from"})
COVERAGE = ("not_started", "outline_only", "partial", "source_verified", "complete")
VERIFICATION = frozenset({"verified_official", "original_summary", "unavailable"})

_ALLOWED: dict[str, set[tuple[str, str]]] = {
    "part_of": {("syllabus", "board"), ("course", "syllabus"), ("course", "programme"),
                ("unit", "course"), ("topic", "unit"), ("outcome", "course"),
                ("exercise", "course"), ("concept", "topic"), ("concept", "unit")},
    "prerequisite": {(a, b) for a in ("concept", "course", "topic", "unit")
                     for b in ("concept", "course", "topic", "unit")},
    "teaches": {(a, b) for a in ("course", "unit", "topic") for b in ("concept", "outcome")},
    "assessed_by": {(a, "exercise") for a in ("course", "unit", "outcome")},
    "learned_from": {(a, "reference") for a in ("concept", "outcome", "unit", "topic")},
}

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset({"a", "an", "and", "the", "of", "to", "in", "for", "on", "with", "is", "are",
                   "how", "what", "using", "use", "basic"})


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN.findall(text.casefold()) if t not in _STOP and len(t) > 1}


@dataclass(frozen=True, slots=True)
class SourceRecord:
    source_id: str
    issuer: str
    title: str
    verification: str
    url: str | None = None
    academic_session: str | None = None
    retrieved_on: str | None = None
    sha256: str | None = None
    licence_note: str = ""
    extraction_note: str = ""

    def __post_init__(self) -> None:
        if not self.source_id.strip() or not self.issuer.strip() or not self.title.strip():
            raise ValueError("source requires id, issuer and title")
        if self.verification not in VERIFICATION:
            raise ValueError(f"verification must be one of {sorted(VERIFICATION)}")
        if self.verification == "verified_official" and not (
                self.url and self.retrieved_on and self.sha256 and self.academic_session):
            raise ValueError("a verified official source needs url, session, retrieval date "
                             "and checksum")

    def citation(self) -> dict[str, Any]:
        return {"source_id": self.source_id, "issuer": self.issuer, "title": self.title,
                "verification": self.verification, "url": self.url,
                "academic_session": self.academic_session, "retrieved_on": self.retrieved_on}


@dataclass(slots=True)
class Node:
    node_id: str
    kind: str
    title: str
    source_ids: tuple[str, ...]
    text: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)
    coverage: str | None = None


@dataclass(frozen=True, slots=True)
class SearchHit:
    node_id: str
    kind: str
    title: str
    score: float
    citations: tuple[dict[str, Any], ...]
    context: tuple[str, ...]  # part_of chain, e.g. unit -> course -> syllabus -> board
    prerequisites: tuple[str, ...]


class CurriculumGraph:
    def __init__(self, *, max_nodes: int = 20_000, max_edges: int = 100_000) -> None:
        self.max_nodes = max_nodes
        self.max_edges = max_edges
        self.sources: dict[str, SourceRecord] = {}
        self.nodes: dict[str, Node] = {}
        self.edges: set[tuple[str, str, str]] = set()
        self._out: dict[str, set[tuple[str, str]]] = defaultdict(set)
        self._in: dict[str, set[tuple[str, str]]] = defaultdict(set)
        self.unresolved_prerequisites: list[tuple[str, str]] = []

    # ------------------------------------------------------------ building
    def add_source(self, source: SourceRecord) -> SourceRecord:
        existing = self.sources.get(source.source_id)
        if existing is not None and existing != source:
            raise ValueError(f"source {source.source_id!r} already registered differently")
        self.sources[source.source_id] = source
        return source

    def add_node(self, node_id: str, kind: str, title: str, *, sources: Sequence[str],
                 text: str = "", coverage: str | None = None, **attributes: Any) -> Node:
        if kind not in NODE_KINDS:
            raise ValueError(f"unknown node kind {kind!r}")
        if not node_id.strip() or not title.strip():
            raise ValueError("node requires id and title")
        if node_id in self.nodes:
            raise ValueError(f"duplicate node {node_id!r}")
        if len(self.nodes) >= self.max_nodes:
            raise RuntimeError("curriculum graph node budget exhausted")
        if not sources:
            raise ValueError("every curriculum node must cite at least one source")
        for source_id in sources:
            source = self.sources.get(source_id)
            if source is None:
                raise KeyError(f"unknown source {source_id!r}")
            if source.verification == "unavailable":
                raise ValueError("content cannot be attributed to an unavailable source")
        node = Node(node_id, kind, title.strip(), tuple(sources), text, dict(attributes))
        self.nodes[node_id] = node
        if coverage is not None:
            self.set_coverage(node_id, coverage)
        return node

    def relate(self, source: str, relation: str, target: str) -> None:
        if relation not in RELATIONS:
            raise ValueError(f"unknown relation {relation!r}")
        if source not in self.nodes or target not in self.nodes:
            raise KeyError("both endpoints must exist")
        if source == target:
            raise ValueError("self-relations are not allowed")
        pair = (self.nodes[source].kind, self.nodes[target].kind)
        if relation != "related_to" and pair not in _ALLOWED[relation]:
            raise ValueError(f"{relation} is not valid from {pair[0]} to {pair[1]}")
        if relation == "prerequisite" and self._reaches(target, source, "prerequisite"):
            raise ValueError(f"prerequisite {source} -> {target} would create a cycle")
        if len(self.edges) >= self.max_edges:
            raise RuntimeError("curriculum graph edge budget exhausted")
        self.edges.add((source, relation, target))
        self._out[source].add((relation, target))
        self._in[target].add((relation, source))

    def set_coverage(self, node_id: str, coverage: str) -> None:
        node = self.nodes[node_id]
        if node.kind not in {"syllabus", "course"}:
            raise ValueError("coverage applies to syllabi and courses")
        if coverage not in COVERAGE:
            raise ValueError(f"coverage must be one of {COVERAGE}")
        verified = any(self.sources[s].verification == "verified_official"
                       for s in node.source_ids)
        if coverage in {"source_verified", "complete"} and not verified:
            raise ValueError(f"{coverage!r} needs a verified official source")
        if coverage == "complete":
            units = self._children(node_id, "unit")
            if not units:
                raise ValueError("'complete' needs units")
            for unit in units:
                explained = [t for r, t in self._out[unit] if r == "teaches"
                             and self.nodes[t].kind == "concept" and self.nodes[t].text.strip()]
                assessed = [t for r, t in self._out[unit] if r == "assessed_by"]
                if not explained or not assessed:
                    raise ValueError(f"'complete' refused: unit {unit} lacks an explained "
                                     "concept or an assessment")
        node.coverage = coverage

    def _children(self, node_id: str, kind: str) -> list[str]:
        result: list[str] = []
        queue = deque([node_id])
        seen = {node_id}
        while queue:
            current = queue.popleft()
            for relation, child in self._in[current]:
                if relation == "part_of" and child not in seen:
                    seen.add(child)
                    queue.append(child)
                    if self.nodes[child].kind == kind:
                        result.append(child)
        return sorted(result)

    def _reaches(self, start: str, goal: str, relation: str) -> bool:
        stack, seen = [start], {start}
        while stack:
            current = stack.pop()
            if current == goal:
                return True
            for rel, nxt in self._out[current]:
                if rel == relation and nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    # ------------------------------------------------------------- queries
    def context(self, node_id: str) -> tuple[str, ...]:
        chain: list[str] = []
        current = node_id
        seen = {node_id}
        while True:
            parents = sorted(t for r, t in self._out[current] if r == "part_of")
            if not parents or parents[0] in seen:
                return tuple(chain)
            current = parents[0]
            seen.add(current)
            chain.append(current)

    def learning_path(self, node_id: str) -> list[str]:
        """All transitive prerequisites in a valid learning order (prerequisites first)."""
        if node_id not in self.nodes:
            raise KeyError(node_id)
        order: list[str] = []
        visited: set[str] = set()

        def visit(current: str) -> None:
            for relation, target in sorted(self._out[current]):
                if relation == "prerequisite" and target not in visited:
                    visited.add(target)
                    visit(target)
                    order.append(target)

        visit(node_id)
        return order

    def citations(self, node_id: str) -> tuple[dict[str, Any], ...]:
        return tuple(self.sources[s].citation() for s in self.nodes[node_id].source_ids)

    def search(self, query: str, *, kinds: Iterable[str] | None = None,
               verified_only: bool = False, limit: int = 5) -> list[SearchHit]:
        if not 1 <= limit <= 50:
            raise ValueError("limit must be in [1, 50]")
        wanted = set(kinds) if kinds else None
        terms = _tokens(query)
        if not terms:
            return []
        scored: list[tuple[float, str]] = []
        for node in self.nodes.values():
            if wanted and node.kind not in wanted:
                continue
            if verified_only and not any(
                    self.sources[s].verification == "verified_official" for s in node.source_ids):
                continue
            title_terms = _tokens(node.title)
            body_terms = _tokens(node.text) | _tokens(" ".join(
                str(v) for v in node.attributes.values() if isinstance(v, str | int | float)))
            overlap = len(terms & title_terms) * 2 + len(terms & body_terms)
            if overlap:
                scored.append((overlap / (2 * len(terms)), node.node_id))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            SearchHit(node_id, self.nodes[node_id].kind, self.nodes[node_id].title,
                      round(score, 4), self.citations(node_id), self.context(node_id),
                      tuple(self.learning_path(node_id)))
            for score, node_id in scored[:limit]
        ]

    def teach(self, semantic_memory: Any, *, owner_id: str, consent_id: str,
              node_ids: Sequence[str]) -> list[Any]:
        """Write curriculum nodes as ``instructed`` semantic facts with citations."""
        facts = []
        for node_id in node_ids:
            node = self.nodes[node_id]
            sources = [self.sources[s] for s in node.source_ids]
            facts.append(semantic_memory.learn(
                owner_id=owner_id, consent_id=consent_id,
                source_id=f"curriculum:{node_id}",
                concept=node.title,
                attributes={
                    "kind": node.kind,
                    "summary": node.text[:500] if node.text else node.title,
                    "context": " > ".join(self.nodes[c].title for c in self.context(node_id)),
                    "sources": "; ".join(s.source_id for s in sources),
                    "verification": ",".join(sorted({s.verification for s in sources})),
                },
                confidence=0.9 if any(s.verification == "verified_official" for s in sources)
                else 0.6,
                evidence="instructed",
            ))
        return facts

    # ----------------------------------------------------------------- audit
    def coverage_audit(self, *, current_session_start_year: int) -> dict[str, Any]:
        syllabi = []
        for node in sorted(self.nodes.values(), key=lambda n: n.node_id):
            if node.kind not in {"syllabus", "course"} or node.coverage is None:
                continue
            units = self._children(node.node_id, "unit")
            assessed = [u for u in units if any(r == "assessed_by" for r, _ in self._out[u])]
            sessions = [self.sources[s].academic_session for s in node.source_ids
                        if self.sources[s].academic_session]
            stale = bool(sessions) and all(
                int(str(s)[:4]) < current_session_start_year for s in sessions)
            syllabi.append({
                "node_id": node.node_id, "title": node.title, "coverage": node.coverage,
                "units": len(units), "units_assessed": len(assessed),
                "verification": sorted({self.sources[s].verification for s in node.source_ids}),
                "sessions": sessions, "stale": stale,
            })
        by_verification: dict[str, int] = defaultdict(int)
        for node in self.nodes.values():
            best = "verified_official" if any(
                self.sources[s].verification == "verified_official" for s in node.source_ids
            ) else "original_summary"
            by_verification[best] += 1
        unavailable = [s.citation() for s in self.sources.values()
                       if s.verification == "unavailable"]
        return {
            "nodes": len(self.nodes), "edges": len(self.edges),
            "nodes_by_kind": dict(sorted(_count(n.kind for n in self.nodes.values()).items())),
            "nodes_by_best_verification": dict(sorted(by_verification.items())),
            "coverage_entries": syllabi,
            "coverage_counts": dict(sorted(_count(str(e["coverage"]) for e in syllabi).items())),
            "unavailable_official_sources": unavailable,
            "unresolved_prerequisites": [
                {"node_id": n, "text": t} for n, t in self.unresolved_prerequisites],
            "claims_complete_coverage": any(e["coverage"] == "complete" for e in syllabi),
        }


def _count(values: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for value in values:
        counts[value] += 1
    return counts
