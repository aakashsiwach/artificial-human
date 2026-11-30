"""Tests for Unified Neural Learning, Semantic Concept-Relation Graph & Section 12 Java Experiment."""
from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from artificial_human.api import create_app
from artificial_human.knowledge.semantic_graph import SemanticKnowledgeGraph
from artificial_human.learning.java_experiment import run_java_learning_experiment
from artificial_human.learning.learning_events import (
    AutonomyLevel,
    LearningEvent,
    LearningEventLog,
    SourceKind,
    calibrate_source_confidence,
    enforce_autonomy_gate,
)
from artificial_human.organism import ArtificialOrganism


def test_shared_learning_events_trust_hierarchy_and_autonomy_gates() -> None:
    # Unverified LLM explanations never reach verified confidence levels.
    llm_conf = calibrate_source_confidence(SourceKind.LLM_EXPLANATION, verified=False)
    doc_conf = calibrate_source_confidence(SourceKind.OFFICIAL_DOCS, verified=True)
    assert llm_conf < 0.50 and doc_conf > 0.90

    seen: list[LearningEvent] = []
    log = LearningEventLog()
    log.bus.subscribe("learning.feedback_received", seen.append)
    log.emit(
        LearningEvent(
            event_type="learning.feedback_received",
            subject="java.main_method",
            source="user_feedback",
            outcome="incorrect",
            context={"error_category": "incomplete_explanation"},
            confidence=0.92,
        )
    )
    assert len(seen) == 1 and seen[0].subject == "java.main_method"

    # Level 3 production evolution fails closed unless both verified & owner-approved.
    with pytest.raises(PermissionError, match="verified sandbox"):
        enforce_autonomy_gate(AutonomyLevel.EVOLVE_PRODUCTION, owner_approved=True, sandbox_verified=False)
    with pytest.raises(PermissionError, match="explicit owner approval"):
        enforce_autonomy_gate(AutonomyLevel.EVOLVE_PRODUCTION, owner_approved=False, sandbox_verified=True)
    enforce_autonomy_gate(AutonomyLevel.EVOLVE_PRODUCTION, owner_approved=True, sandbox_verified=True)


def test_semantic_graph_llm_free_reasoning_versioning_and_restart_persistence(tmp_path) -> None:
    db = tmp_path / "semantic.sqlite3"
    graph = SemanticKnowledgeGraph(storage_path=db)
    v1, dedup1 = graph.upsert_concept(
        concept_id="java",
        name="Java",
        definition="Programming language running compiled bytecode on the JVM.",
        topic="java",
        source="Java Spec v1",
        source_kind=SourceKind.OFFICIAL_DOCS,
    )
    assert dedup1 is False and v1.version == 1

    # Duplicate definition reinforces/deduplicates rather than creating v2.
    _, dedup2 = graph.upsert_concept(
        concept_id="java",
        name="Java",
        definition="Programming language running compiled bytecode on the JVM.",
        topic="java",
        source="Java Spec v1",
    )
    assert dedup2 is True

    # Correction creates v2 preserving history.
    v2, _ = graph.upsert_concept(
        concept_id="java",
        name="Java",
        definition="Strongly typed OOP language compiled to portable bytecode for the JVM.",
        topic="java",
        source="Java Spec v2",
        correction_reason="Added OOP and strong-typing precision.",
    )
    assert v2.version == 2 and len(graph.version_history("java")) == 2
    graph.add_relation("java", "uses", "jvm", source="Java Spec v2")
    graph.upsert_concept(
        concept_id="jvm",
        name="JVM",
        definition="Java Virtual Machine executing bytecode across OS platforms.",
        topic="java",
        source="Java Spec v2",
    )

    # Simulate cold restart from SQLite without calling any LLM.
    reloaded = SemanticKnowledgeGraph(storage_path=db)
    ans = reloaded.answer_without_llm("How does Java run bytecode on JVM?")
    assert ans.answered is True and "JVM" in ans.answer_text
    assert any("java --uses--> jvm" in r for r in ans.relations_used)
    assert reloaded.answer_without_llm("quantum warp drive equation").answered is False


def test_section_12_java_learning_loop_with_llm_disabled_and_api(tmp_path) -> None:
    scorecard = run_java_learning_experiment(checkpoint_dir=tmp_path)
    assert scorecard["knowledge"]["baseline_heldout_accuracy"] == 0.0
    assert scorecard["knowledge"]["heldout_no_llm_accuracy"] == 1.0
    assert scorecard["knowledge"]["retention_gain"] == 1.0
    assert scorecard["knowledge"]["source_coverage"] == 1.0
    assert scorecard["knowledge"]["unverified_llm_myth_blocked"] is True
    assert scorecard["neural"]["stability_ok"] is True
    assert scorecard["neural"]["checkpoint_restored_digest_match"] is True
    assert scorecard["software_development"]["defect_detected"] is True
    assert scorecard["software_development"]["after_repaired_accuracy"] > scorecard["software_development"]["before_defect_accuracy"]
    assert scorecard["software_development"]["security_passed"] is True
    assert scorecard["software_development"]["unapproved_production_merge_blocked"] is True

    # API routes work strictly with brain_provider=None (LLM disabled).
    organism = ArtificialOrganism(owner_id="java-owner", brain_provider=None)
    client = TestClient(create_app(organism))

    ov = client.get("/monitor/overview").json()
    assert "developmental_scorecard" in ov

    exp = client.post("/development/experiments/java-learning")
    assert exp.status_code == 200
    assert exp.json()["knowledge"]["heldout_no_llm_accuracy"] == 1.0

    up = client.post(
        "/knowledge/concepts/upsert",
        json={
            "concept_id": "encapsulation",
            "name": "Encapsulation",
            "definition": "Bundling private fields with public accessor methods in Java classes.",
            "topic": "java",
            "source": "Oracle Java SE Tutorial",
            "source_kind": "official_docs",
        },
    )
    assert up.status_code == 201

    ans = client.get("/knowledge/concepts/answer", params={"q": "What is encapsulation in Java?"})
    assert ans.status_code == 200
    assert ans.json()["answered"] is True
    assert "private fields" in ans.json()["answer_text"]
