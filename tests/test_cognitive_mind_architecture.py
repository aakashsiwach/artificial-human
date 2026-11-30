"""Comprehensive tests covering cognitive mind capabilities, neuroscience models & unified benchmarks."""
from __future__ import annotations

import json
import math
import random

from fastapi.testclient import TestClient
import httpx
import pytest

from artificial_human.api import create_app
from artificial_human.autonomy.persistent_learning import PersistentKnowledgeStore
from artificial_human.autonomy.research_engine import ResearchKnowledgeEngine
from artificial_human.cognition.executive import ExecutiveControlSystem
from artificial_human.cognition.interoception_affect import InteroceptionAffectRegulator
from artificial_human.cognition.lifecycle_sleep import LifecycleConsolidationEngine
from artificial_human.cognition.metacognition import MetacognitionEngine
from artificial_human.cognition.social import SocialCognitionEngine
from artificial_human.connectomics.real_data_importer import (
    load_connectome_dataset,
    load_zapbench_traces_and_calibrate,
)
from artificial_human.neural.allen_microcircuit import benchmark_task_switching_retention
from artificial_human.neural.unified_mind_eval import evaluate_unified_artificial_mind
from artificial_human.organism import ArtificialOrganism


def test_metacognition_calibration_uncertainty_and_abstention() -> None:
    engine = MetacognitionEngine(abstain_uncertainty_threshold=0.6)
    for _ in range(5):
        engine.observe_outcome(domain="diagnosis", predicted_confidence=0.95, correct=False, prediction_error=0.8)
    assert engine.domain_calibration_bias("diagnosis") > 0.8
    assert engine.brier_score() > 0.7

    # High raw confidence gets calibrated downward and triggers missing-info abstention.
    ass = engine.assess(
        domain="diagnosis",
        raw_confidence=0.95,
        evidence_count=1,
        required_premises=("blood_pressure", "temperature"),
        available_premises=("temperature",),
        recent_error=0.8,
    )
    assert ass.calibrated_confidence < 0.5
    assert ass.should_abstain is True
    assert ass.missing_information == ("blood_pressure",)
    assert ass.recommended_strategy == "seek_information"


def test_social_cognition_false_belief_and_action_prediction() -> None:
    sc = SocialCognitionEngine()
    sc.update_world_fact("marble", "basket", witnessed_by=("sally", "anne"))
    # Anne moves marble to box while Sally is out of the room (not witnessed by sally).
    sc.update_world_fact("marble", "box", witnessed_by=("anne",))

    sally_fb = sc.infer_false_belief_divergence("sally", "marble")
    anne_fb = sc.infer_false_belief_divergence("anne", "marble")
    assert sally_fb["has_false_belief"] is True and sally_fb["agent_believed_value"] == "basket"
    assert anne_fb["has_false_belief"] is False and anne_fb["agent_believed_value"] == "box"

    goals = {"alpha": -0.8, "beta": 0.8}
    for pos in (0.1, 0.25, 0.4):
        sc.observe_agent_action(agent_id="bob", position=pos, action=1, candidate_goals=goals, cooperative=True)
    act, conf = sc.predict_next_action("bob", goals)
    assert act == 1 and conf > 0.75
    assert sc.recommend_interaction_stance("bob") == "cooperative"


def test_interoception_affect_and_executive_inhibition_replanning() -> None:
    reg = InteroceptionAffectRegulator()
    for _ in range(6):
        state_i, state_a = reg.update(reward=-0.7, prediction_error=0.9, queue_pressure=0.85, step_cost=0.1)
    assert state_i.recovery_need > 0.5
    assert state_a.caution_bias > 0.5
    assert reg.learning_rate_multiplier() < 1.0

    # Resting restores energy budget cleanly.
    recovered_i, _ = reg.update(resting=True)
    assert recovered_i.energy_budget > state_i.energy_budget

    ex = ExecutiveControlSystem(switch_cooldown=2)
    ex.start_task("t1", "Reach checkpoint", ("step1", "step2"))
    ok_early, _ = ex.switch_task("t2", "Distraction", ("d1",), urgent=False)
    assert ok_early is False  # suppressed by switch hysteresis

    inh = ex.check_inhibition("unsafe_command", confidence=0.95, safety_risk=True)
    assert inh.permitted is False and inh.selected_action == "hold"

    after_err = ex.record_step_outcome(success=False, recovery_steps=("recalibrate",))
    assert after_err is not None and after_err.steps[0] == "recalibrate"
    assert ex.snapshot()["replans"] == 1


def test_lifecycle_sleep_contradiction_guard_and_retention_improvement() -> None:
    lc = LifecycleConsolidationEngine()
    lc.record_experience(cue_key="k1", value="stable_fact", reward=0.9, surprise=0.9)
    lc.record_experience(cue_key="k_conflict", value="yes", reward=0.4, surprise=0.6)
    lc.record_experience(cue_key="k_conflict", value="no", reward=0.4, surprise=0.6)

    report = lc.run_sleep_consolidation(
        verification_targets={"k1": "stable_fact"},
        simulate_fast_interference={"k1": "noise"},
    )
    assert "k1" in report.consolidated_keys
    assert "k_conflict" not in report.consolidated_keys
    assert len(report.contradictions) == 1
    assert report.retention_after == 1.0 and report.retention_before == 0.0


def test_allen_cell_type_routing_and_real_connectome_zapbench_importers(tmp_path) -> None:
    bench = benchmark_task_switching_retention()
    assert bench["routing_reduces_forgetting"] is True
    assert bench["routed"]["task_a_after_switch"] >= 0.75

    # External H01/MaleCNS CSV import & provenance check.
    csv_path = tmp_path / "h01_sample.csv"
    csv_path.write_text(
        "pre_id,post_id,synapse_count,polarity,pre_region,post_region\n"
        "n1,n2,4,excitatory,L2/3,L5\n"
        "n3,n2,2,inhibitory,L2/3,L5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="License"):
        load_connectome_dataset(
            csv_path,
            dataset_name="h01-mini",
            specimen_id="h01-c1",
            license_spdx="PROPRIETARY",
            source_url="https://h01-release.storage.googleapis.com/landing.html",
        )
    imported = load_connectome_dataset(
        csv_path,
        dataset_name="h01-mini",
        specimen_id="h01-c1",
        license_spdx="CC-BY-4.0",
        source_url="https://h01-release.storage.googleapis.com/landing.html",
    )
    assert imported.excitatory_fraction == 0.5 and imported.mean_synapses_per_edge == 3.0

    # External ZAPBench JSON trace import & forecasting calibration.
    rng = random.Random(11)
    traces = []
    cur = [0.2, -0.2, 0.1, -0.1]
    for t in range(80):
        stim = 0.4 * math.sin(0.2 * t)
        cur = [round(0.65 * v + (0.25 if idx % 2 == 0 else -0.2) * stim + rng.gauss(0, 0.02), 5) for idx, v in enumerate(cur)]
        traces.append(cur)
    zb_path = tmp_path / "zapbench_ext.json"
    zb_path.write_text(
        json.dumps({
            "recording_id": "fish-01-mini",
            "dataset": "zapbench-sample",
            "specimen_id": "fish-1",
            "license": "CC-BY-4.0",
            "source_url": "https://sites.research.google/gr/neural-mapping/datasets/",
            "traces": traces,
            "epochs": [
                {"start_frame": 0, "end_frame": 40, "condition": "rest"},
                {"start_frame": 40, "end_frame": 80, "condition": "grating"},
            ],
        }),
        encoding="utf-8",
    )
    cal = load_zapbench_traces_and_calibrate(zb_path)
    assert cal.num_frames == 80 and cal.forecast_beats_mean_baseline is True


def test_research_knowledge_engine_and_unified_10_criteria_api() -> None:
    store = PersistentKnowledgeStore()
    engine = ResearchKnowledgeEngine(knowledge_store=store)

    def research_handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u.endswith("/robots.txt"):
            return httpx.Response(200, text="User-agent: *\nDisallow:\n")
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text=(
                "<html><head><title>Metacognition and Sleep Consolidation</title></head><body>"
                "<p>Confidence calibration and metacognition allow artificial systems to detect errors and abstain under uncertainty.</p>"
                "</body></html>"
            ),
        )

    cycle = engine.run_discovery_cycle(
        seed_urls=(("https://deepmind.google/research/", "Google DeepMind Research"),),
        current_capabilities={"metacognition": "needs implementation"},
        max_pages_per_source=1,
        transport=httpx.MockTransport(research_handler),
    )
    assert cycle["findings_extracted"] >= 1
    assert cycle["gap_proposals_created"] >= 1
    assert engine.findings[0].evidence_category == "engineering_blog"

    # End-to-end 10-criteria unified evaluation + OrganismLoop API routes.
    summary = evaluate_unified_artificial_mind()
    assert summary["all_passed"] is True
    assert summary["criteria_passed"] == 10

    organism = ArtificialOrganism(owner_id="mind-owner")
    organism.runtime.run_ticks(2)
    client = TestClient(create_app(organism))

    ov = client.get("/monitor/overview").json()
    assert "unified_mind" in ov and ov["unified_mind"]["metacognition"]["samples"] >= 2

    ms = client.get("/cognition/mind-state").json()
    assert "interoception_affect" in ms and "allen_circuit" in ms

    soc = client.post(
        "/cognition/social/observe",
        json={
            "agent_id": "ally",
            "position": 0.2,
            "action": 1,
            "candidate_goals": {"east": 0.8, "west": -0.8},
            "cooperative": True,
        },
    )
    assert soc.status_code == 200 and soc.json()["predicted_next_action"] == 1

    ev = client.post("/cognition/evaluate")
    assert ev.status_code == 200 and ev.json()["all_passed"] is True
