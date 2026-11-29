from artificial_human.neural.brain_architecture import BrainArchitecture, BrainEvent

def test_brain_architecture_routes_visual_events_and_reports_limits():
    brain = BrainArchitecture(activity_capacity=2)
    cycle = brain.process(BrainEvent("vision", 1, 0.8, 12))
    ids = {item.network_id for item in cycle.activations}
    assert {"sensory_visual", "thalamocortical", "attention_control"} <= ids
    assert any(message.source_network == "sensory_visual" and message.target_network == "thalamocortical" for message in cycle.messages)
    next_cycle = brain.process(BrainEvent("vision", 2, 0.7, 12))
    assert len(next_cycle.delivered_messages) == len(cycle.messages)
    snapshot = brain.snapshot()
    assert snapshot["status"] == "research_prototype"
    assert snapshot["biological_equivalence"] is False
    assert snapshot["activity_retained"] == 1

def test_brain_architecture_is_bounded_and_handles_unknown_modality():
    brain = BrainArchitecture(activity_capacity=2)
    for tick in range(5):
        brain.process(BrainEvent("unknown", tick, 0.5, 1))
    snapshot = brain.snapshot()
    assert snapshot["activity_retained"] == 2
    assert snapshot["messages_retained"] <= snapshot["message_capacity"]
    assert snapshot["pending_messages"] <= snapshot["message_capacity"]
    assert snapshot["event_counts_by_modality"]["unknown"] == 5

def test_brain_event_validates_metadata():
    try:
        BrainEvent("vision", -1, 0.5, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("negative timestamp must be rejected")

def test_organism_tick_uses_brain_network_coordinator():
    from artificial_human.neural.organism_loop import Modality, OrganismLoop, SensoryEvent

    organism = OrganismLoop()
    result = organism.tick(SensoryEvent(Modality.VISION, (0.1, 0.2), 0, 0.9))
    assert "sensory_visual" in result["brain_networks"]
    assert organism.snapshot()["brain_architecture"]["activity_retained"] == 1
    assert 0.1 <= organism.snapshot()["modulation"]["learning_gate"] <= 1.0
    assert 0.0 <= organism.snapshot()["brainstem"]["arousal"] <= 1.0
    assert 0.0 <= organism.snapshot()["brain_support"]["energy"] <= 1.0
    assert organism.snapshot()["hippocampal_memory"]["count"] == 1
    organism.reset()
    assert organism.snapshot()["brain_architecture"]["activity_retained"] == 0
    assert organism.snapshot()["modulation"]["learning_gate"] == 0.5
    assert organism.snapshot()["brainstem"]["sleep_pressure"] == 0.0
    assert organism.snapshot()["brain_support"]["energy"] == 1.0
    assert organism.snapshot()["hippocampal_memory"]["count"] == 0


def test_organism_fuses_recent_modalities_and_exposes_missing_channels():
    from artificial_human.neural.organism_loop import Modality, OrganismLoop, SensoryEvent

    organism = OrganismLoop()
    organism.tick(SensoryEvent(Modality.VISION, (0.2, 0.1), 0, 0.95))
    result = organism.tick(
        SensoryEvent(Modality.PROPRIOCEPTION, (0.21, 0.0), 1, 0.9)
    )
    assert set(result["multisensory"]["modalities"]) == {"vision", "proprioception"}
    assert result["multisensory"]["common_cause_probability"] > 0.0
    assert "audition" in result["multisensory"]["missing_modalities"]
    assert organism.snapshot()["multisensory"]["retained_modalities"] == [
        "proprioception", "vision"
    ]
    organism.reset()
    assert organism.snapshot()["multisensory"]["retained_modalities"] == []


def test_modulatory_exploration_drive_controls_bounded_policy_exploration():
    from artificial_human.neural.action_selection import (
        ActionSelectionCircuit,
        ActionSpec,
        SafeActionSpace,
    )

    policy = ActionSelectionCircuit(
        SafeActionSpace((ActionSpec("left", "left"), ActionSpec("right", "right"))),
        exploration_rate=0.0,
        exploration_bonus=0.0,
        seed=11,
    )
    choice = policy.select("state", exploration_drive=1.0)
    assert choice.explored is True
    try:
        policy.select("state", exploration_drive=1.1)
    except ValueError:
        pass
    else:
        raise AssertionError("exploration drive above one must be rejected")



def test_organism_closes_adaptive_motor_prediction_feedback_loop():
    from artificial_human.neural.organism_loop import OrganismLoop

    organism = OrganismLoop()
    first = organism.tick()
    prediction = first["motor_prediction"]
    assert isinstance(prediction["predicted_next_velocity"], float)
    assert isinstance(prediction["observed_next_velocity"], float)
    assert isinstance(prediction["prediction_error"], float)
    assert prediction["model_updated"] is True
    snapshot = organism.snapshot()["cerebellar_forward_model"]
    assert snapshot["observations"] == 1
    assert snapshot["pending_feedback"] == 0

    organism.tick()
    assert organism.snapshot()["cerebellar_forward_model"]["observations"] == 2
    organism.reset()
    reset_state = organism.snapshot()["cerebellar_forward_model"]
    assert reset_state["observations"] == 0
    assert reset_state["pending_feedback"] == 0
