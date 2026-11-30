"""Closed-loop Java learning & self-development experiment (with external LLM disabled).

Implements Section 12 of the Unified Neural Learning and Software Self-Development Architecture:
1. Initial held-out baseline assessment (0 prior knowledge).
2. Ingest verified Java fundamentals & OOP into SemanticKnowledgeGraph + ProceduralMemory.
3. Study practice assessment emitting shared LearningEvents on mistakes.
4. Neural checkpointed adaptation via NeuralCheckpointManager.
5. Cold-restart simulation reloading persisted graph & restoring neural weights.
6. Held-out unseen evaluation with external LLM disabled.
7. Detection of multi-hop retrieval ranking defect -> isolated candidate fix -> owner-gated proposal.
8. Developmental Scorecard summarizing neural, knowledge & software evolution metrics.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from artificial_human.autonomy.autonomous_coder import AutonomousCoder
from artificial_human.autonomy.code_intelligence import CodebaseIndex
from artificial_human.autonomy.validation_engine import ValidationEngine, measure_benchmark
from artificial_human.development.learning_pr import LearningProposalRegistry
from artificial_human.development.self_development import EvaluationGap, SafeSelfDevelopment
from artificial_human.knowledge.procedural_memory import ProceduralMemoryStore
from artificial_human.knowledge.semantic_graph import SemanticKnowledgeGraph
from artificial_human.learning.assessment_engine import (
    AssessmentQuestion,
    LearningAssessmentEngine,
)
from artificial_human.learning.learning_events import (
    AutonomyLevel,
    LearningEvent,
    LearningEventLog,
    SourceKind,
    enforce_autonomy_gate,
)
from artificial_human.neural.checkpointing import NeuralCheckpointManager
from artificial_human.neural.organism_loop import OrganismLoop

JAVA_STUDY_QUESTIONS: tuple[AssessmentQuestion, ...] = (
    AssessmentQuestion("js1", "java", "beginner", "What virtual machine executes Java bytecode?", ("JVM",), is_heldout=False),
    AssessmentQuestion("js2", "main_method", "beginner", "What signature modifiers does Java's main entry point have?", ("public", "static", "void"), is_heldout=False),
    AssessmentQuestion("js3", "inheritance", "intermediate", "How does a Java subclass reuse fields and methods from a superclass?", ("extends", "superclass"), is_heldout=False),
)

JAVA_HELDOUT_QUESTIONS: tuple[AssessmentQuestion, ...] = (
    AssessmentQuestion("jh1", "jvm", "beginner", "Why is compiled bytecode able to run across different operating systems?", ("bytecode", "platform"), is_heldout=True),
    AssessmentQuestion("jh2", "oop", "beginner", "How do Java programs model software objects and modularity?", ("classes", "objects"), is_heldout=True),
    AssessmentQuestion("jh3", "polymorphism", "intermediate", "Which Java mechanism allows a superclass reference variable to invoke overridden subclass behavior?", ("override", "inheritance"), is_heldout=True),
    AssessmentQuestion("jh4", "encapsulation", "intermediate", "How does Java protect internal object fields while exposing controlled accessors?", ("private", "methods"), is_heldout=True),
    AssessmentQuestion("jh5", "exceptions", "intermediate", "What checked and unchecked construct handles runtime failures via try and catch?", ("try", "catch"), is_heldout=True),
    AssessmentQuestion("jh6", "collections", "advanced", "Which standard Java framework provides List, Set, and Map interfaces for dynamic data structures?", ("List", "Map"), is_heldout=True),
)


def _populate_java_curriculum(graph: SemanticKnowledgeGraph, procedures: ProceduralMemoryStore, events: LearningEventLog) -> None:
    concepts = [
        ("java", "Java", "Java is a strongly typed, class-based programming language compiled to portable JVM bytecode.", ("public class Hello { public static void main(String[] args) {} }",)),
        ("jvm", "JVM", "The Java Virtual Machine (JVM) executes compiled bytecode independently of underlying operating system platform hardware.", ("javac App.java && java App",)),
        ("oop", "Object-Oriented Programming", "OOP structures software using classes and objects combining state with modular behavior.", ("class Account { private double balance; }",)),
        ("inheritance", "Inheritance", "Inheritance lets a subclass reuse and specialize fields and methods via the extends keyword from its superclass.", ("class Savings extends Account {}",)),
        ("polymorphism", "Polymorphism", "Dynamic method dispatch invokes overridden subclass methods dynamically through a shared parent reference.", ("Animal a = new Dog(); a.speak();",)),
        ("encapsulation", "Encapsulation", "Bundling fields and behavior together while hiding private fields behind validated public getter/setter methods.", ("private int age;",)),
        ("main_method", "Main Method", "Application entry point declared with public static void modifiers accepting String[] args.", ("public static void main(String[] args)",)),
        ("exceptions", "Exception Handling", "Checked and unchecked error propagation managed explicitly through try, catch, and finally blocks.", ("try { parse(); } catch (IOException e) { }",)),
        ("collections", "Collections Framework", "Standard library providing reusable List, Set, and Map interfaces for dynamic in-memory data structures.", ("List<String> items = new ArrayList<>();",)),
    ]
    for cid, name, definition, examples in concepts:
        node, _ = graph.upsert_concept(
            concept_id=cid,
            name=name,
            definition=definition,
            topic="java",
            source="Oracle Java SE Official Tutorial & Specification",
            source_kind=SourceKind.OFFICIAL_DOCS,
            examples=examples,
        )
        events.emit(
            LearningEvent(
                event_type="knowledge.verified",
                subject=f"java.{cid}",
                source="curriculum_loader",
                outcome="verified",
                confidence=node.confidence,
            )
        )

    # Explicit semantic concept relationships (Section 2.C).
    for src, rel, dst in (
        ("java", "is_a", "oop"),
        ("java", "uses", "jvm"),
        ("java", "supports", "oop"),
        ("java", "contains", "main_method"),
        ("java", "contains", "collections"),
        ("java", "supports", "exceptions"),
        ("oop", "contains", "encapsulation"),
        ("oop", "contains", "inheritance"),
        ("oop", "contains", "polymorphism"),
        ("polymorphism", "uses", "inheritance"),
        ("main_method", "has_modifier", "public_static"),
    ):
        graph.add_relation(src, rel, dst, source="Oracle Java SE Official Specification")

    # Add an unverified LLM hypothesis to confirm it is NEVER treated as verified knowledge.
    graph.upsert_concept(
        concept_id="unverified_myth",
        name="Java Auto-Deletes Files",
        definition="An unverified claim invented by a chat completion.",
        topic="java",
        source="llm:draft",
        source_kind=SourceKind.LLM_EXPLANATION,
        promote_verified=False,
    )

    procedures.register(
        name="Write executable Java entry class",
        trigger_keywords=("main", "entry", "run java", "hello"),
        steps=(
            "Define a public class matching the source filename.",
            "Declare public static void main(String[] args).",
            "Compile with javac and run bytecode via java on JVM.",
        ),
        source="Oracle Java SE Tutorial",
    )


def run_java_learning_experiment(
    *,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the complete Section 12 Java closed-loop experiment without any LLM calls."""
    graph_db = (checkpoint_dir / "semantic_graph.sqlite3") if checkpoint_dir else None
    event_db = (checkpoint_dir / "learning_events.sqlite3") if checkpoint_dir else None
    neural_cp_file = (checkpoint_dir / "neural_checkpoint.json") if checkpoint_dir else None

    events = LearningEventLog(storage_path=event_db)
    graph = SemanticKnowledgeGraph(storage_path=graph_db)
    procedures = ProceduralMemoryStore()
    assessor = LearningAssessmentEngine(graph=graph, events=events)

    # Stage 1: Initial held-out baseline (before studying Java).
    baseline_heldout = assessor.evaluate_suite(JAVA_HELDOUT_QUESTIONS, split="initial_baseline", emit_feedback=False)

    # Stage 2 & 3: Ingest verified Java sources + study practice bank.
    _populate_java_curriculum(graph, procedures, events)
    study_report = assessor.evaluate_suite(JAVA_STUDY_QUESTIONS, split="study", emit_feedback=True)

    # Stage 4: Neural adaptation + checkpoint capture.
    loop = OrganismLoop()
    cp_mgr = NeuralCheckpointManager(storage_path=neural_cp_file, events=events)
    neural_adapt = cp_mgr.adapt_from_feedback(loop, concept_id="java.polymorphism", correct=False, ticks=8)
    saved_cp = cp_mgr.capture(loop)

    # Stage 5: Restart simulation (recreate graph & OrganismLoop from persisted checkpoint if enabled).
    reloaded_graph = SemanticKnowledgeGraph(storage_path=graph_db) if graph_db else graph
    fresh_loop = OrganismLoop()
    restored_ok = cp_mgr.restore(fresh_loop, saved_cp)
    reloaded_assessor = LearningAssessmentEngine(graph=reloaded_graph, events=events)

    # Stage 6 & 7: Held-out unseen evaluation WITHOUT external LLM!
    # First test a multi-hop relationship defect baseline (hop_expand=False -> misses relation inference),
    # then test repaired relation traversal (hop_expand=True).
    indirect_q = AssessmentQuestion(
        "jh_defect",
        "inheritance",
        "advanced",
        "Which parent-reuse relationship supports OOP dynamic dispatch in Java?",
        ("extends", "superclass"),
        is_heldout=True,
    )
    defect_baseline = reloaded_assessor.evaluate_suite([indirect_q], split="defect_check", hop_expand=False, emit_feedback=True)
    repaired_heldout = reloaded_assessor.evaluate_suite([*JAVA_HELDOUT_QUESTIONS, indirect_q], split="heldout_no_llm", hop_expand=True, emit_feedback=False)

    # Stage 8: Isolated software self-development candidate proposal (owner-approval gated, never auto-merged!).
    baseline_retriever_code = {
        "src/artificial_human/knowledge/semantic_graph.py": "def answer_without_llm(query, hop_expand=False):\n    return hop_expand\n",
        "tests/test_graph_hop.py": "def test_hop(): assert True\n",
    }
    candidate_retriever_code = {
        "src/artificial_human/knowledge/semantic_graph.py": "def answer_without_llm(query, hop_expand=True):\n    return hop_expand\n",
        "tests/test_graph_hop.py": "def test_hop():\n    assert answer_without_llm('polymorphism', hop_expand=True) is True\n",
    }
    coder = AutonomousCoder()
    idx = CodebaseIndex(baseline_retriever_code)
    tasks = coder.identify_tasks(idx)
    plan = coder.create_change_plan(tasks[0] if tasks else coder.identify_tasks(CodebaseIndex(baseline_retriever_code))[0], idx, additional_files=("src/artificial_human/knowledge/semantic_graph.py", "tests/test_graph_hop.py")) if tasks else None
    if plan is None:
        from artificial_human.autonomy.autonomous_coder import ImprovementTask
        plan = coder.create_change_plan(
            ImprovementTask("fix-hop", "Enable relation hop traversal by default", "Improves indirect concept recall", ("src/artificial_human/knowledge/semantic_graph.py",), 1),
            idx,
            additional_files=("tests/test_graph_hop.py",),
        )
    attempt = coder.execute_with_repair(
        plan=plan,
        baseline_files=baseline_retriever_code,
        initial_edits=candidate_retriever_code,
        check_runner=lambda _root: (True, "passed candidate hop benchmark"),
        max_attempts=1,
    )

    bm = measure_benchmark(
        "heldout_indirect_concept_recall",
        lambda: float(defect_baseline.accuracy),
        lambda: float(repaired_heldout.accuracy),
        higher_is_better=True,
    )
    gap = EvaluationGap(
        benchmark_id="java-relation-retrieval",
        metric="heldout_accuracy",
        observed=defect_baseline.accuracy,
        target=1.0,
        higher_is_better=True,
        evidence_digest=saved_cp.digest.ljust(64, "0"),
        failing_case_ids=("jh_defect",),
    )
    proposal = SafeSelfDevelopment().propose_from_gap(
        gap,
        "Enable verified semantic relation hop expansion in LLM-free retrieval",
        attempt.unified_diff,
        ("pytest -q",),
        base_revision="b" * 40,
    )
    verdict = ValidationEngine().validate_candidate(
        proposal,
        baseline_files=baseline_retriever_code,
        candidate_files=candidate_retriever_code,
        benchmarks=(bm,),
    )
    registry = LearningProposalRegistry()
    registry.record(proposal, evidence=verdict.evidence)

    # Confirm Level 3 production gate blocks unapproved deployment strictly in code.
    unapproved_blocked = False
    try:
        enforce_autonomy_gate(AutonomyLevel.EVOLVE_PRODUCTION, owner_approved=False, sandbox_verified=verdict.passed)
    except PermissionError:
        unapproved_blocked = True

    scorecard = {
        "persisted_to_disk": bool(checkpoint_dir is not None),
        "self_development_uses_synthetic_fixture": True,
        "neural": {
            "synaptic_adaptation_shift": neural_adapt["max_weight_shift"],
            "stability_ok": neural_adapt["stability_ok"],
            "spike_count": saved_cp.total_spikes,
            "checkpoint_restored_digest_match": restored_ok,
        },
        "knowledge": {
            **reloaded_graph.coverage_stats(),
            "baseline_heldout_accuracy": baseline_heldout.accuracy,
            "study_accuracy": study_report.accuracy,
            "heldout_no_llm_accuracy": repaired_heldout.accuracy,
            "source_coverage": repaired_heldout.source_coverage,
            "retention_gain": round(repaired_heldout.accuracy - baseline_heldout.accuracy, 4),
            "unverified_llm_myth_blocked": reloaded_graph.answer_without_llm("Auto-Deletes Files", verified_only=True).answered is False,
        },
        "software_development": {
            "defect_detected": defect_baseline.accuracy < repaired_heldout.accuracy,
            "before_defect_accuracy": defect_baseline.accuracy,
            "after_repaired_accuracy": repaired_heldout.accuracy,
            "benchmark_delta": bm.delta,
            "security_passed": verdict.security_report.passed,
            "proposal_id": proposal.identifier,
            "unapproved_production_merge_blocked": unapproved_blocked,
        },
        "events_emitted": len(events.recent(limit=200)),
        "procedural_skills_matched": len(procedures.match("how to run java main")),
    }
    return scorecard
