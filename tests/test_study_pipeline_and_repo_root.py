"""Tests for end-to-end study ingestion, CompletableFuture restart retention, and repo awareness."""

from __future__ import annotations

from fastapi.testclient import TestClient

from artificial_human.api import create_app
from artificial_human.auth import password_hash
from artificial_human.autonomy.repo_awareness import inspect_live_repository, resolve_repo_root
from artificial_human.brain.providers.base import ChatMessage, Generation
from artificial_human.learning.assessment_engine import AssessmentQuestion
from artificial_human.learning.java_experiment import run_java_learning_experiment
from artificial_human.learning.study_pipeline import detect_study_intent
from artificial_human.organism import ArtificialOrganism

COMPLETABLE_FUTURE_STUDY_MATERIAL = """
Study this material:
Source: Oracle Java SE Official Concurrency Documentation

# CompletableFuture
CompletableFuture implements Future and CompletionStage in Java to compose non-blocking asynchronous pipelines on ForkJoinPool. Calling get() or join() blocks the calling thread and should be avoided until final boundary synchronization.

- `supplyAsync`: Runs a Supplier asynchronously using `ForkJoinPool.commonPool()` by default or a custom Executor via `CompletableFuture.supplyAsync(() -> fetch(), executor)`.
- `thenApply`: Transforms the completed result synchronously or asynchronously without returning a nested stage (`cf.thenApply(String::toUpperCase)`).
- `thenCompose`: Chains another dependent CompletableFuture sequentially without nested CompletableFuture wrapping (`cf.thenCompose(id -> loadUser(id))`).
- `exceptionally`: Recovers from upstream completion failures with a fallback value (`cf.exceptionally(ex -> fallback)`).
""".strip()


class _StudyPromptStub:
    def __init__(self) -> None:
        self.last_messages: list[ChatMessage] = []

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Generation:
        self.last_messages = list(messages)
        return Generation(content="Studied CompletableFuture material and verified recall without LLM.", model="stub-study")


def test_repo_root_resolution_avoids_false_missing_files_when_packaged(tmp_path, monkeypatch) -> None:
    import artificial_human.autonomy.repo_awareness as ra

    # Real checkout locates root files accurately.
    root, mode = resolve_repo_root()
    assert root is not None
    assert mode == "verified_local_checkout"
    live = inspect_live_repository()
    assert live["verified_on_disk"] is True
    assert live["existing_files"].get("README.md") is True
    assert live["existing_files"].get("CONTRIBUTING.md") is True
    assert live["existing_files"].get("LICENSE") is True
    assert live["existing_files"].get("pyproject.toml") is True
    assert live["existing_files"].get("vercel.json") is True
    assert "accounts.py" in live["core_modules"]

    # Packaged runtime without a mounted source checkout must NOT invent fake missing files.
    packaged = tmp_path / "site_packages_sim"
    packaged.mkdir()
    monkeypatch.setattr(ra, "DEFAULT_REPO_ROOT", packaged)
    monkeypatch.delenv("ARTIFICIAL_HUMAN_REPO_ROOT", raising=False)
    monkeypatch.chdir(packaged)
    packaged_root, packaged_mode = resolve_repo_root()
    assert packaged_root is None
    assert packaged_mode == "packaged_runtime_without_checkout"
    packaged_report = inspect_live_repository()
    assert packaged_report["inspection_mode"] == "packaged_runtime_without_checkout"
    assert packaged_report["verified_on_disk"] is False
    assert packaged_report["existing_files"] == {}
    assert packaged_report["missing_files"] == []
    assert "accounts.py" in packaged_report["core_modules"]


def test_study_intent_detector_distinguishes_bare_prompt_from_real_material() -> None:
    bare = detect_study_intent("Study this material please.")
    assert bare.has_study_intent is True
    assert bare.has_material is False

    real = detect_study_intent(COMPLETABLE_FUTURE_STUDY_MATERIAL)
    assert real.has_study_intent is True
    assert real.has_material is True
    assert "Oracle Java SE" in real.source_ref


def test_end_to_end_completablefuture_learning_checkpoint_restart_without_llm(tmp_path, monkeypatch) -> None:
    nk_cp = tmp_path / "neural_knowledge_checkpoint.json"
    sem_db = tmp_path / "semantic_graph.sqlite3"
    ev_db = tmp_path / "learning_events.sqlite3"

    stub = _StudyPromptStub()
    org1 = ArtificialOrganism(
        owner_id="creator",
        brain_provider=stub,
        neural_knowledge_path=nk_cp,
        semantic_graph_path=sem_db,
        learning_events_path=ev_db,
    )
    client1 = TestClient(create_app(org1))

    # Test 1: /neural/knowledge/status reports baseline metrics without LLM.
    status_before = client1.get("/neural/knowledge/status").json()
    assert status_before["concept_count"] > 0
    assert status_before["synapse_count"] > 0
    assert "domain_groups" in status_before

    # Empty study request is honestly reported as missing material rather than fabricating learning.
    bare_res = client1.post("/brain/respond", json={"message": "Study this material please."})
    assert bare_res.status_code == 200
    assert bare_res.json()["study_ingestion"]["executed"] is False
    assert bare_res.json()["study_ingestion"]["has_material"] is False

    # Chat study request ingests CompletableFuture into neural network + semantic graph + checkpoint.
    study_res = client1.post("/brain/respond", json={"message": COMPLETABLE_FUTURE_STUDY_MATERIAL})
    assert study_res.status_code == 200
    study_body = study_res.json()
    ingestion = study_body["study_ingestion"]
    assert ingestion["executed"] is True
    assert ingestion["authorized"] is True
    assert ingestion["persisted_checkpoint"] is True
    assert ingestion["llm_free_verification"]["llm_used"] is False
    assert ingestion["llm_free_verification"]["passed"] is True
    learned_ids = {item["concept_id"] for item in ingestion["learned_concepts"]}
    assert "completablefuture" in learned_ids
    assert "supplyasync" in learned_ids
    assert "thencompose" in learned_ids
    # Prompt saw verified ingestion trace & neural recall.
    assert "study_ingestion" in stub.last_messages[1].content

    # Test 2: Deterministic LLM-free recall works via /neural/knowledge/recall.
    recall_res = client1.get("/neural/knowledge/recall", params={"q": "Java CompletableFuture thenCompose"})
    assert recall_res.status_code == 200
    recall_data = recall_res.json()
    assert recall_data["known"] is True
    assert recall_data["llm_used"] is False
    assert "CompletableFuture" in recall_data["answer"] or "thenCompose" in recall_data["answer"]

    # Test 3: Export checkpoint and verify learned CompletableFuture concepts + synapses exist inside it.
    cp_res = client1.get("/neural/knowledge/checkpoint")
    assert cp_res.status_code == 200
    exported = cp_res.json()
    exported_ids = {c["concept_id"] for c in exported["concepts"]}
    assert {"completablefuture", "supplyasync", "thenapply", "thencompose", "exceptionally"} <= exported_ids

    # Test 4A: Restore exported checkpoint via API into a fresh volatile organism with NO LLM configured.
    fresh_volatile_org = ArtificialOrganism(owner_id="creator", brain_provider=None)
    fresh_client = TestClient(create_app(fresh_volatile_org))
    restore_res = fresh_client.post("/neural/knowledge/restore", json={"checkpoint": exported})
    assert restore_res.status_code == 200
    assert restore_res.json()["restored"] is True
    restored_recall = fresh_client.get("/neural/knowledge/recall", params={"q": "thenCompose"})
    assert restored_recall.status_code == 200
    assert restored_recall.json()["known"] is True
    assert restored_recall.json()["llm_used"] is False

    # Test 4B: Simulate full cold restart from disk files (no LLM configured at all!) and pass held-out assessment.
    restarted_org = ArtificialOrganism(
        owner_id="creator",
        brain_provider=None,
        neural_knowledge_path=nk_cp,
        semantic_graph_path=sem_db,
        learning_events_path=ev_db,
    )
    restarted_client = TestClient(create_app(restarted_org))
    post_restart_recall = restarted_client.get("/neural/knowledge/recall", params={"q": "CompletableFuture ForkJoinPool"})
    assert post_restart_recall.status_code == 200
    assert post_restart_recall.json()["known"] is True
    assert post_restart_recall.json()["llm_used"] is False

    # Held-out questions answered purely via persisted SemanticKnowledgeGraph without LLM:
    heldout = [
        AssessmentQuestion("cf1", "completablefuture", "intermediate", "How does CompletableFuture run pipelines asynchronously and what blocks?", ("ForkJoinPool", "blocks"), is_heldout=True),
        AssessmentQuestion("cf2", "thencompose", "intermediate", "When do you use thenCompose in Java?", ("dependent", "CompletableFuture"), is_heldout=True),
        AssessmentQuestion("cf3", "exceptionally", "intermediate", "How does exceptionally recover from async failures?", ("fallback", "failures"), is_heldout=True),
    ]
    report = restarted_org.assessment_engine.evaluate_suite(heldout, split="heldout", hop_expand=True)
    assert report.accuracy == 1.0
    assert report.source_coverage == 1.0

    # Non-owner account cannot mutate core neural knowledge via /neural/knowledge/study or chat study.
    monkeypatch.setenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MONITOR_ONLY", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_INTERACTIVE_MODE", "true")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_USERNAME", "creator")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_PASSWORD_HASH", password_hash("owner password long enough"))
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_SESSION_SECRET", "s" * 64)
    monkeypatch.setenv("ARTIFICIAL_HUMAN_ACCOUNT_ENCRYPTION_KEY", "k" * 64)
    monkeypatch.setenv("ARTIFICIAL_HUMAN_ACCOUNT_DB_PATH", str(tmp_path / "accounts.sqlite3"))
    monkeypatch.setenv("ARTIFICIAL_HUMAN_AUTH_ORIGIN", "https://control.example")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_WEBAUTHN_RP_ID", "control.example")

    pub_app = create_app(ArtificialOrganism(owner_id="creator", brain_provider=stub))
    guest = TestClient(pub_app, base_url="https://control.example")
    headers = {"Origin": "https://control.example"}
    assert guest.post(
        "/accounts/register",
        headers=headers,
        json={"username": "guest_learner", "password": "a long enough guest password"},
    ).status_code == 201
    denied = guest.post(
        "/neural/knowledge/study",
        headers=headers,
        json={"material": COMPLETABLE_FUTURE_STUDY_MATERIAL},
    )
    assert denied.status_code == 403


def test_java_experiment_reports_honest_persistence_and_synthetic_stage_flags(tmp_path) -> None:
    ram_score = run_java_learning_experiment(checkpoint_dir=None)
    assert ram_score["persisted_to_disk"] is False
    assert ram_score["self_development_uses_synthetic_fixture"] is True

    disk_score = run_java_learning_experiment(checkpoint_dir=tmp_path)
    assert disk_score["persisted_to_disk"] is True
    assert disk_score["self_development_uses_synthetic_fixture"] is True
