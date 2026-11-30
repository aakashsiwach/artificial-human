"""Curriculum retrieval evaluation, coverage audit and citation checks.

The query set is a **curated regression set** written together with the
graph. It is not an independent benchmark: it checks that each corpus is
reachable, that answers carry citations, and that official sources can be
told apart from original summaries. The baseline is the repository's
existing per-corpus lexical search (``search_knowledge`` plus
``search_higher_education``), which cannot reach the course map or the
official CBSE syllabus.
"""

from __future__ import annotations

from typing import Any

from artificial_human.knowledge.curriculum import search_knowledge
from artificial_human.knowledge.curriculum_sources import build_default_graph
from artificial_human.knowledge.higher_education import search_higher_education

CBSE = "course:cbse-165-ix"
QUERIES: tuple[tuple[str, frozenset[str]], ...] = (
    ("spreadsheet formulas SUM AVERAGE MAX MIN IF charts", frozenset({f"{CBSE}:u3:t3"})),
    ("cyber stalking reporting cybercrimes", frozenset({f"{CBSE}:u2:t2"})),
    ("malware viruses adware", frozenset({f"{CBSE}:u2:t3"})),
    ("types of networks PAN LAN MAN WAN", frozenset({f"{CBSE}:u1:t6"})),
    ("RAM ROM primary secondary memory", frozenset({f"{CBSE}:u1:t2"})),
    ("presentation slides layouts animation", frozenset({f"{CBSE}:u3:t2"})),
    ("viva voce report file", frozenset({f"{CBSE}:ex-viva", f"{CBSE}:ex-report"})),
    ("fractions", frozenset({"school:class-3-fractions"})),
    ("linear equations in one variable", frozenset({"school:class-8-linear"})),
    ("digital literacy", frozenset({"school:cross-grade-digital-literacy"})),
    ("compiler design", frozenset({"he:he-compiler-design", "course:btech-cse-s6-47"})),
    ("machine learning", frozenset({"he:he-machine-learning"})),
    ("data structures", frozenset({"he:he-data-structures"})),
    # Gold corrected after the first run: the higher-education concept is an
    # equally correct answer that the original gold set omitted.
    ("theory of computation automata",
     frozenset({"course:btech-cse-s5-45", "he:he-theory-computation"})),
    ("unix shell programming", frozenset({"course:bca-s4-12"})),
    ("cryptography information security", frozenset({"course:btech-cse-s7-50"})),
)


def _baseline(query: str, limit: int) -> list[str]:
    school = [f"school:{item.id}" for item in search_knowledge(query, limit=limit)]
    higher = [f"he:{item.id}" for item in search_higher_education(query, limit=limit)]
    merged: list[str] = []
    for pair in zip(school + [None] * limit, higher + [None] * limit, strict=False):
        merged.extend(x for x in pair if x is not None and x not in merged)
    return merged[:limit]


def _metrics(ranked: dict[str, list[str]]) -> dict[str, float]:
    p1 = r5 = rr = 0.0
    for query, gold in QUERIES:
        results = ranked[query]
        p1 += results[:1] != [] and results[0] in gold
        r5 += any(r in gold for r in results[:5])
        rank = next((i for i, r in enumerate(results, 1) if r in gold), None)
        rr += 1 / rank if rank else 0.0
    n = len(QUERIES)
    return {"precision_at_1": round(p1 / n, 4), "recall_at_5": round(r5 / n, 4),
            "mrr": round(rr / n, 4)}


def run_curriculum_eval(*, current_session_start_year: int = 2026) -> dict[str, Any]:
    graph = build_default_graph()
    missing = sorted({g for _, gold in QUERIES for g in gold if g not in graph.nodes})
    if missing:
        raise ValueError(f"gold nodes missing from graph: {missing}")
    graph_ranked: dict[str, list[str]] = {}
    cited = verified_top1 = 0
    for query, _ in QUERIES:
        hits = graph.search(query, limit=5)
        graph_ranked[query] = [h.node_id for h in hits]
        cited += all(h.citations for h in hits)
        verified_top1 += bool(hits) and any(
            c["verification"] == "verified_official" for c in hits[0].citations)
    baseline_ranked = {query: _baseline(query, 5) for query, _ in QUERIES}
    audit = graph.coverage_audit(current_session_start_year=current_session_start_year)
    return {
        "benchmark": "curriculum-graph-retrieval",
        "query_set": "curated regression set authored with the graph (not independent); "
                     "one gold set was widened after the first run (theory of computation)",
        "queries": len(QUERIES),
        "graph": _metrics(graph_ranked),
        "baseline_existing_per_corpus_search": _metrics(baseline_ranked),
        "result_sets_fully_cited": round(cited / len(QUERIES), 4),
        "top1_from_verified_official_source": round(verified_top1 / len(QUERIES), 4),
        "audit": {k: audit[k] for k in (
            "nodes", "edges", "nodes_by_kind", "nodes_by_best_verification",
            "coverage_counts", "claims_complete_coverage", "unavailable_official_sources",
            "unresolved_prerequisites")},
        "limitations": [
            "one official syllabus ingested (CBSE 165 Class IX 2026-27); CBSE 083, ICSE and "
            "ISC official documents were unavailable at the attempted URLs",
            "seed corpora are original summaries, not official syllabi",
            "lexical retrieval; the query set is curated, not independent",
        ],
    }
