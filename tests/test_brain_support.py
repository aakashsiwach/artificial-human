from artificial_human.neural.brain_support import BrainSupportController, BrainstemStateController

def test_brain_support_is_bounded_and_recovers():
    support = BrainSupportController(energy=0.25, oxygen_supply=0.2, perfusion_capacity=0.2)
    state = support.step(active_networks=16, sensory_load=1.0, arousal=1.0)
    assert 0.0 <= state.energy <= 1.0
    assert 0.0 <= state.oxygen_supply <= 1.0
    assert 0.0 <= state.perfusion_capacity <= 1.0
    assert 0.0 <= state.astrocyte_buffer <= 1.0

def test_brainstem_state_tracks_arousal_and_sleep_pressure():
    controller = BrainstemStateController()
    state = controller.step(surprise=1.0, task_demand=0.8, elapsed_steps=100)
    assert 0.0 <= state.level <= 1.0
    assert state.sleep_pressure == 0.05
    assert 0.0 <= state.vigilance <= 1.0
    controller.reset()
    assert controller.snapshot()["sleep_pressure"] == 0.0
