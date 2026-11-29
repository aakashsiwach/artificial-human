from __future__ import annotations

import json

import pytest

from artificial_human.knowledge.curriculum_eval import QUERIES, run_curriculum_eval
from artificial_human.knowledge.curriculum_graph import CurriculumGraph, SourceRecord
from artificial_human.knowledge.curriculum_sources import (
    CBSE_CA_IX_2026_27,
    UNAVAILABLE,
    build_default_graph,
)
from artificial_human.memory.cognitive import SemanticMemoryStore

OFFICIAL = SourceRecord("off", "Board", "Syllabus", "verified_official", url="https://x",
                        academic_session="2026-27", retrieved_on="2026-11-29", sha256="abc")
SUMMARY = SourceRecord("sum", "Repo", "Summary", "original_summary")
MISSING = SourceRecord("gone", "Board", "Missing", "unavailable")


def _graph() -> CurriculumGraph:
    graph = CurriculumGraph()
    for source in (OFFICIAL, SUMMARY, MISSING):
        graph.add_source(source)
    graph.add_node("b", "board", "Board", sources=["off"])
    graph.add_node("s", "syllabus", "Syllabus", sources=["off"])
    graph.relate("s", "part_of", "b")
    graph.add_node("c", "course", "Course", sources=["off"])
    graph.relate("c", "part_of", "s")
    graph.add_node("u", "unit", "Unit", sources=["off"])
    graph.relate("u", "part_of", "c")
    return graph


# ------------------------------------------------------------ provenance


def test_sources_must_declare_verification_and_evidence() -> None:
    with pytest.raises(ValueError, match="checksum"):
        SourceRecord("x", "B", "T", "verified_official", url="https://x")
    with pytest.raises(ValueError):
        SourceRecord("x", "B", "T", "trust-me")
    graph = _graph()
    with pytest.raises(ValueError, match="at least one source"):
        graph.add_node("n", "concept", "N", sources=[])
    with pytest.raises(KeyError):
        graph.add_node("n", "concept", "N", sources=["nope"])
    with pytest.raises(ValueError, match="unavailable"):
        graph.add_node("n", "concept", "N", sources=["gone"])
    with pytest.raises(ValueError, match="already registered"):
        graph.add_source(SourceRecord("off", "Other", "T", "original_summary"))


def test_relations_are_typed_and_prerequisites_acyclic() -> None:
    graph = _graph()
    graph.add_node("k1", "concept", "Variables", sources=["sum"])
    graph.add_node("k2", "concept", "Loops", sources=["sum"])
    graph.add_node("k3", "concept", "Recursion", sources=["sum"])
    graph.relate("k3", "prerequisite", "k2")
    graph.relate("k2", "prerequisite", "k1")
    assert graph.learning_path("k3") == ["k1", "k2"]
    with pytest.raises(ValueError, match="cycle"):
        graph.relate("k1", "prerequisite", "k3")
    with pytest.raises(ValueError, match="not valid"):
        graph.relate("k1", "part_of", "b")
    with pytest.raises(ValueError, match="unknown relation"):
        graph.relate("k1", "depends", "k2")
    with pytest.raises(ValueError):
        graph.relate("k1", "related_to", "k1")
    graph.relate("k1", "related_to", "b")  # related_to is untyped


def test_coverage_claims_are_gated_by_evidence() -> None:
    graph = _graph()
    graph.add_node("c2", "course", "Unofficial", sources=["sum"])
    with pytest.raises(ValueError, match="verified official"):
        graph.set_coverage("c2", "source_verified")
    graph.set_coverage("c2", "outline_only")
    with pytest.raises(ValueError, match="explained concept or an assessment"):
        graph.set_coverage("c", "complete")
    graph.add_node("k", "concept", "Concept", sources=["off"], text="An explanation.")
    graph.relate("u", "teaches", "k")
    with pytest.raises(ValueError):
        graph.set_coverage("c", "complete")  # still not assessed
    graph.add_node("e", "exercise", "Test", sources=["off"])
    graph.relate("u", "assessed_by", "e")
    graph.set_coverage("c", "complete")
    with pytest.raises(ValueError, match="syllabi and courses"):
        graph.set_coverage("u", "partial")


# --------------------------------------------------------- default graph


def test_official_cbse_record_is_traceable() -> None:
    graph = build_default_graph()
    assert CBSE_CA_IX_2026_27.verification == "verified_official"
    assert len(CBSE_CA_IX_2026_27.sha256 or "") == 64
    unit = graph.nodes["course:cbse-165-ix:u3"]
    assert unit.title == "Office tools" and unit.attributes["marks"] == 15
    marks = sum(graph.nodes[f"course:cbse-165-ix:u{i}"].attributes["marks"] for i in range(1, 5))
    assert marks == 100  # reconstructed marks agree with the printed total
    assert graph.context("course:cbse-165-ix:u3:t3") == (
        "course:cbse-165-ix:u3", "course:cbse-165-ix", "syllabus:cbse-165-ix-2026-27",
        "board:cbse")
    assert graph.nodes["syllabus:cbse-165-ix-2026-27"].coverage == "source_verified"
    with pytest.raises(ValueError):
        graph.set_coverage("course:cbse-165-ix", "complete")  # structure only, no concepts


def test_audit_never_claims_completeness_and_shows_gaps() -> None:
    audit = build_default_graph().coverage_audit(current_session_start_year=2026)
    assert audit["claims_complete_coverage"] is False
    assert audit["coverage_counts"] == {"outline_only": 66, "source_verified": 2}
    assert {s["source_id"] for s in audit["unavailable_official_sources"]} == {
        s.source_id for s in UNAVAILABLE}
    assert audit["nodes_by_best_verification"]["verified_official"] == 38
    stale = build_default_graph().coverage_audit(current_session_start_year=2027)
    assert any(e["stale"] for e in stale["coverage_entries"])


def test_search_returns_citations_context_and_can_filter_verified() -> None:
    graph = build_default_graph()
    hits = graph.search("spreadsheet SUM AVERAGE charts")
    assert hits[0].node_id == "course:cbse-165-ix:u3:t3"
    assert hits[0].citations[0]["verification"] == "verified_official"
    assert hits[0].citations[0]["academic_session"] == "2026-27"
    assert all(h.citations for h in graph.search("SQL normalisation"))
    verified = graph.search("SQL normalisation", verified_only=True)
    assert all(any(c["verification"] == "verified_official" for c in h.citations)
               for h in verified)
    assert graph.search("   ") == []
    with pytest.raises(ValueError):
        graph.search("x", limit=0)


def test_teaching_writes_instructed_cited_semantic_facts() -> None:
    graph = build_default_graph()
    memory = SemanticMemoryStore()
    facts = graph.teach(memory, owner_id="o", consent_id="c",
                        node_ids=["course:cbse-165-ix:u2:t3", "school:class-3-fractions"])
    assert {f.evidence for f in facts} == {"instructed"}
    official, summary = facts
    assert dict(official.attributes)["verification"] == "verified_official"
    assert dict(summary.attributes)["verification"] == "original_summary"
    assert official.confidence > summary.confidence
    assert memory.retrieve("o", "malware viruses adware")  # instructed facts are trusted


def test_graph_is_bounded() -> None:
    graph = CurriculumGraph(max_nodes=1)
    graph.add_source(SUMMARY)
    graph.add_node("a", "concept", "A", sources=["sum"])
    with pytest.raises(RuntimeError, match="budget"):
        graph.add_node("b", "concept", "B", sources=["sum"])


# ------------------------------------------------------------------ eval


def test_curriculum_eval_beats_existing_search_and_is_fully_cited() -> None:
    report = run_curriculum_eval()
    assert report["queries"] == len(QUERIES)
    assert report["graph"]["recall_at_5"] == 1.0
    assert report["graph"]["mrr"] > report["baseline_existing_per_corpus_search"]["mrr"]
    assert report["result_sets_fully_cited"] == 1.0
    assert report["audit"]["claims_complete_coverage"] is False
    json.dumps(report)


def test_curriculum_cli_writes_report(tmp_path) -> None:
    from artificial_human.cli import main

    output = tmp_path / "curriculum.json"
    assert main(["curriculum-eval", "--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["graph"]["precision_at_1"] > 0.9
