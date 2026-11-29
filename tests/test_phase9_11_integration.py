from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from artificial_human.capabilities import CAPABILITIES, Capability, capability_report
from artificial_human.development.measured_improvement import (
    TARGET_PATH,
    TEST_PATH,
    build_noise_floor_proposal,
)
from artificial_human.learning.perceptual_learning import run_integration_eval
from artificial_human.perception.audio import HeuristicAudioEncoder
from artificial_human.perception.benchmark import evaluate_audio

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------- Phase 9: self-improvement


def test_adaptive_noise_floor_is_opt_in_and_fixes_noise() -> None:
    assert HeuristicAudioEncoder().noise_floor_factor is None  # default unchanged
    seeds = range(2000, 2004)
    base = evaluate_audio(seeds, background_noise=0.02)["frame_label_accuracy"]
    adaptive = evaluate_audio(seeds, background_noise=0.02,
                              encoder=HeuristicAudioEncoder(noise_floor_factor=1.5))
    assert adaptive["frame_label_accuracy"] > base
    with pytest.raises(ValueError):
        HeuristicAudioEncoder(noise_floor_factor=0)


def test_measured_proposal_is_validated_and_never_applied() -> None:
    target = ROOT / TARGET_PATH
    before = hashlib.sha256(target.read_bytes()).hexdigest()
    report = build_noise_floor_proposal(ROOT, "a" * 40, dev_seeds=range(4))
    assert hashlib.sha256(target.read_bytes()).hexdigest() == before
    assert not (ROOT / TEST_PATH).exists()
    assert report["gap"]["is_gap"] and report["improved_on_heldout"]
    proposal = report["proposal"]
    assert proposal["applied"] is False and proposal["status"] == "awaiting_human_review"
    assert proposal["file_paths"] == [TARGET_PATH, TEST_PATH]
    assert proposal["rollback"] and proposal["checks"] == ["ruff check .", "mypy src", "pytest -q"]
    assert "noise_floor_factor: float | None = 1.5" in proposal["diff"]
    held = report["evidence"]
    assert held["heldout_candidate"]["clean_frame_accuracy"] >= \
        held["heldout_baseline"]["clean_frame_accuracy"]
    with pytest.raises(ValueError):
        build_noise_floor_proposal(ROOT, "not-a-sha", dev_seeds=range(4))


# ------------------------------------------------ Phase 10: observability


def test_capability_registry_labels_are_valid_and_honest() -> None:
    report = capability_report({"mode": "volatile"})
    assert len(report["capabilities"]) == len(CAPABILITIES)
    assert set(report["claims"].values()) == {False}
    assert all(c["doc"].startswith("docs/") for c in report["capabilities"])
    for capability in CAPABILITIES:
        assert (ROOT / capability.doc).exists(), capability.doc
    with pytest.raises(ValueError):
        Capability("x", "X", "finished", "observed", "volatile", False, None, "d", "l")


def test_capabilities_endpoint_reports_live_persistence(monkeypatch) -> None:
    monkeypatch.setenv("ARTIFICIAL_HUMAN_MEMORY_BACKEND", "memory")
    from artificial_human.api import create_app

    client = TestClient(create_app())
    response = client.get("/organism/capabilities")
    assert response.status_code == 200
    body = response.json()
    assert body["persistence"]["mode"] == "volatile"
    assert {c["key"] for c in body["capabilities"]} >= {"perception", "curriculum"}


# -------------------------------------------------- Phase 11: integration


def test_integrated_loop_learns_from_consented_perception() -> None:
    report = run_integration_eval(seeds=(0,), test_per_colour=2)
    results = report["results"]
    assert results["sleep_heldout_delayed"] > results["majority_baseline"]
    assert results["sleep_heldout_delayed"] >= results["no_sleep_heldout_delayed"]
    assert report["observations_projected_to_runtime"] > 0
    assert report["episodic_memory_traces_written"] == report["observations_projected_to_runtime"]
    json.dumps(report)
