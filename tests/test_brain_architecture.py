from artificial_human.neural.brain_architecture import BrainArchitecture, BrainEvent

def test_brain_architecture_routes_visual_events_and_reports_limits():
    brain = BrainArchitecture(activity_capacity=2)
    cycle = brain.process(BrainEvent("vision", 1, 0.8, 12))
    ids = {item.network_id for item in cycle.activations}
    assert {"sensory_visual", "thalamocortical", "attention_control"} <= ids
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
    assert snapshot["event_counts_by_modality"]["unknown"] == 5

def test_brain_event_validates_metadata():
    try:
        BrainEvent("vision", -1, 0.5, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("negative timestamp must be rejected")
