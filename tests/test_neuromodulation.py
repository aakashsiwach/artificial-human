from artificial_human.neural.neuromodulation import ModulatoryController

def test_modulatory_controller_smooths_and_bounds_global_gains():
    controller = ModulatoryController(smoothing=1.0)
    state = controller.update(
        reward_prediction_error=2.0,
        surprise=1.0,
        uncertainty=0.8,
        salience=0.6,
    )
    assert state.reward_prediction_error == 1.0
    assert 0.1 <= state.learning_gate <= 1.0
    assert 0.25 <= state.attention_gain <= 1.5
    assert 0.0 <= state.exploration_drive <= 1.0
    assert 0.1 <= state.consolidation_bias <= 1.0

def test_modulatory_controller_rejects_non_finite_inputs():
    controller = ModulatoryController()
    try:
        controller.update(
            reward_prediction_error=0.0,
            surprise=float("nan"),
            uncertainty=0.0,
            salience=0.0,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("non-finite modulation inputs must be rejected")
