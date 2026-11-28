from __future__ import annotations

import math

import pytest

from artificial_human.neural.planar_environment import (
    PlanarBodyEnvironment,
    PlanarObstacle,
    run_planar_navigation_task,
)


def test_planar_body_rejects_invalid_commands_and_resets_bounded_state() -> None:
    environment = PlanarBodyEnvironment(max_steps=80)

    with pytest.raises(ValueError, match="motor command"):
        environment.step((float("nan"), 0.0))
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        environment.step((1.1, 0.0))

    first = environment.step((0.5, 0.25))
    assert first.current.tick == 1
    assert all(-1.0 <= value <= 1.0 for value in first.current.position)
    assert math.hypot(*first.current.velocity) <= 0.14

    reset = environment.reset()
    assert reset.tick == 0
    assert reset.position == (-0.82, -0.62)
    assert reset.velocity == (0.0, 0.0)
    assert environment.collision_count == 0


def test_planar_navigation_reaches_goal_around_obstacle_for_both_route_sides() -> None:
    for seed in (17, 42):
        result = run_planar_navigation_task(seed=seed)

        assert result.success is True
        assert result.steps < 80
        assert result.collision_count == 0
        assert result.final_distance <= 0.08
        assert result.minimum_obstacle_clearance > 0.05
        assert result.neural_spike_count > 0
        assert dict(result.modality_event_counts) == {
            "interoception": result.steps,
            "proprioception": result.steps,
            "touch": result.steps,
            "vision": result.steps,
        }
        assert len(result.trace) == result.steps


def test_planar_waypoint_controller_beats_direct_path_collision_baseline() -> None:
    guided = run_planar_navigation_task(seed=17, obstacle_avoidance=True)
    direct = run_planar_navigation_task(seed=17, obstacle_avoidance=False)

    assert guided.success is True
    assert direct.success is False
    assert guided.collision_count < direct.collision_count
    assert guided.final_distance < direct.final_distance
    assert direct.collision_count > 0


def test_planar_noisy_delayed_run_is_reproducible_and_keeps_failures_visible() -> None:
    options = {
        "seed": 41,
        "sensor_noise_std": 0.01,
        "feedback_delay_steps": 2,
    }
    first = run_planar_navigation_task(**options)
    second = run_planar_navigation_task(**options)

    assert first == second
    assert first.success is True
    assert first.delay_compensation_enabled is True
    assert first.steps <= 240
    assert first.final_distance >= 0.0
    assert first.collision_count >= 0
    assert all(math.isfinite(value) for value in first.final_position)
    assert all(-1.0 <= value <= 1.0 for value in first.final_position)
    assert all(math.isfinite(value) for value in first.final_velocity)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"seed": True}, "seed"),
        ({"max_steps": 79}, "max_steps"),
        ({"sensor_noise_std": float("inf")}, "sensor_noise_std"),
        ({"feedback_delay_steps": 9}, "feedback_delay_steps"),
        ({"obstacle_avoidance": 1}, "obstacle_avoidance"),
        ({"compensate_delayed_motion": 1}, "compensate_delayed_motion"),
    ],
)
def test_planar_navigation_rejects_invalid_or_unbounded_configuration(
    options: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        run_planar_navigation_task(**options)  # type: ignore[arg-type]


def test_obstacle_geometry_rejects_overlapping_body_and_goal() -> None:
    with pytest.raises(ValueError, match="clear the obstacle"):
        PlanarBodyEnvironment(
            initial_position=(0.0, 0.0),
            obstacle=PlanarObstacle(center=(0.0, 0.0), radius=0.2),
        )


def test_delay_compensation_improves_noisy_delayed_navigation_over_stale_state() -> None:
    for seed in (17, 23, 41):
        compensated = run_planar_navigation_task(
            seed=seed,
            sensor_noise_std=0.01,
            feedback_delay_steps=2,
            compensate_delayed_motion=True,
        )
        uncompensated = run_planar_navigation_task(
            seed=seed,
            sensor_noise_std=0.01,
            feedback_delay_steps=2,
            compensate_delayed_motion=False,
        )

        assert compensated.success is True
        assert uncompensated.success is False
        assert compensated.collision_count <= uncompensated.collision_count
        assert compensated.final_distance < uncompensated.final_distance
        assert compensated.path_length < uncompensated.path_length
