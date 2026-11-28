"""Deterministic 2D simulated embodiment and obstacle-navigation experiment.

The environment is a bounded point-mass simulator. Sensor channels are
synthetic, neural activity is inspectable, and no physical device or actuator
is opened. The navigation controller is an explicit engineering baseline,
not a learned human-like motor system.
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass


_BODY_RADIUS = 0.04
_POSITION_LIMIT = 1.0
_MAX_SPEED = 0.14


def _finite_pair(value: tuple[float, float], name: str) -> None:
    if (
        not isinstance(value, tuple)
        or len(value) != 2
        or any(
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(item)
            for item in value
        )
    ):
        raise ValueError(f"{name} must be a pair of finite numbers")


def _distance(left: tuple[float, float], right: tuple[float, float]) -> float:
    return math.hypot(left[0] - right[0], left[1] - right[1])


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(upper, max(lower, value))


@dataclass(frozen=True, slots=True)
class PlanarObstacle:
    center: tuple[float, float] = (0.0, 0.0)
    radius: float = 0.22

    def __post_init__(self) -> None:
        _finite_pair(self.center, "obstacle center")
        if (
            isinstance(self.radius, bool)
            or not isinstance(self.radius, (int, float))
            or not math.isfinite(self.radius)
            or not 0.05 <= self.radius <= 0.45
        ):
            raise ValueError("obstacle radius must be finite and in [0.05, 0.45]")
        if any(abs(value) > _POSITION_LIMIT for value in self.center):
            raise ValueError("obstacle center must be inside the environment")


@dataclass(frozen=True, slots=True)
class PlanarBodyState:
    tick: int
    position: tuple[float, float]
    velocity: tuple[float, float]
    goal: tuple[float, float]


@dataclass(frozen=True, slots=True)
class PlanarBodyTransition:
    previous: PlanarBodyState
    current: PlanarBodyState
    command: tuple[float, float]
    collided: bool
    reached_goal: bool


class PlanarBodyEnvironment:
    """Bounded 2D inertial plant with one circular obstacle and no I/O."""

    def __init__(
        self,
        *,
        max_steps: int = 240,
        initial_position: tuple[float, float] = (-0.82, -0.62),
        goal: tuple[float, float] = (0.82, 0.62),
        obstacle: PlanarObstacle = PlanarObstacle(),
    ) -> None:
        if (
            isinstance(max_steps, bool)
            or not isinstance(max_steps, int)
            or not 80 <= max_steps <= 500
        ):
            raise ValueError("max_steps must be an integer in [80, 500]")
        _finite_pair(initial_position, "initial_position")
        _finite_pair(goal, "goal")
        if not isinstance(obstacle, PlanarObstacle):
            raise ValueError("obstacle must be a PlanarObstacle")
        if any(abs(value) > _POSITION_LIMIT for value in initial_position + goal):
            raise ValueError("initial position and goal must be inside [-1, 1]")
        if (
            _distance(initial_position, obstacle.center)
            <= obstacle.radius + _BODY_RADIUS
            or _distance(goal, obstacle.center) <= obstacle.radius + _BODY_RADIUS
        ):
            raise ValueError("initial position and goal must clear the obstacle")

        self.max_steps = max_steps
        self.initial_position = (float(initial_position[0]), float(initial_position[1]))
        self.goal = (float(goal[0]), float(goal[1]))
        self.obstacle = obstacle
        self.collision_count = 0
        self._state = PlanarBodyState(
            tick=0,
            position=self.initial_position,
            velocity=(0.0, 0.0),
            goal=self.goal,
        )

    @property
    def state(self) -> PlanarBodyState:
        return self._state

    def reset(self) -> PlanarBodyState:
        self.collision_count = 0
        self._state = PlanarBodyState(
            tick=0,
            position=self.initial_position,
            velocity=(0.0, 0.0),
            goal=self.goal,
        )
        return self._state

    def step(self, command: tuple[float, float]) -> PlanarBodyTransition:
        _finite_pair(command, "motor command")
        if any(abs(value) > 1.0 for value in command):
            raise ValueError("each simulated motor command must be in [-1, 1]")
        if self._state.tick >= self.max_steps:
            raise RuntimeError("planar episode step budget exhausted")

        previous = self._state
        next_vx = 0.72 * previous.velocity[0] + 0.16 * float(command[0])
        next_vy = 0.72 * previous.velocity[1] + 0.16 * float(command[1])
        speed = math.hypot(next_vx, next_vy)
        if speed > _MAX_SPEED:
            scale = _MAX_SPEED / speed
            next_vx *= scale
            next_vy *= scale

        next_position = (
            previous.position[0] + next_vx,
            previous.position[1] + next_vy,
        )
        collided = (
            any(abs(value) > _POSITION_LIMIT for value in next_position)
            or _distance(next_position, self.obstacle.center)
            <= self.obstacle.radius + _BODY_RADIUS
        )
        if collided:
            self.collision_count += 1
            next_position = previous.position
            next_vx = 0.0
            next_vy = 0.0

        current = PlanarBodyState(
            tick=previous.tick + 1,
            position=next_position,
            velocity=(next_vx, next_vy),
            goal=self.goal,
        )
        reached_goal = (
            _distance(current.position, current.goal) <= 0.08
            and math.hypot(*current.velocity) <= 0.04
        )
        self._state = current
        return PlanarBodyTransition(
            previous=previous,
            current=current,
            command=(float(command[0]), float(command[1])),
            collided=collided,
            reached_goal=reached_goal,
        )


@dataclass(frozen=True, slots=True)
class PlanarSensorFrame:
    """One synthetic multi-channel observation from the simulated body."""

    vision_position: tuple[float, float]
    visible_obstacle_offset: tuple[float, float, float]
    proprioception: tuple[float, float, float, float]
    touch_contact: bool
    interoception_remaining: float


@dataclass(frozen=True, slots=True)
class PlanarNavigationTrace:
    tick: int
    waypoint_index: int
    estimated_position: tuple[float, float]
    actual_position: tuple[float, float]
    actual_velocity: tuple[float, float]
    motor_command: tuple[float, float]
    touch_contact: bool
    neural_spike_count: int


@dataclass(frozen=True, slots=True)
class PlanarNavigationResult:
    seed: int
    obstacle_avoidance: bool
    sensor_noise_std: float
    feedback_delay_steps: int
    delay_compensation_enabled: bool
    success: bool
    steps: int
    collision_count: int
    initial_distance: float
    final_distance: float
    path_length: float
    minimum_obstacle_clearance: float
    final_position: tuple[float, float]
    final_velocity: tuple[float, float]
    neural_spike_count: int
    modality_event_counts: tuple[tuple[str, int], ...]
    trace: tuple[PlanarNavigationTrace, ...]


def _sample_sensors(
    state: PlanarBodyState,
    obstacle: PlanarObstacle,
    *,
    tick: int,
    max_steps: int,
    touch_contact: bool,
    noise_std: float,
    rng: random.Random,
) -> PlanarSensorFrame:
    def noisy(value: float) -> float:
        return value + rng.gauss(0.0, noise_std)

    return PlanarSensorFrame(
        vision_position=(
            noisy(state.position[0]),
            noisy(state.position[1]),
        ),
        visible_obstacle_offset=(
            noisy(obstacle.center[0] - state.position[0]),
            noisy(obstacle.center[1] - state.position[1]),
            obstacle.radius,
        ),
        proprioception=(
            noisy(state.position[0]),
            noisy(state.position[1]),
            noisy(state.velocity[0]),
            noisy(state.velocity[1]),
        ),
        touch_contact=touch_contact,
        interoception_remaining=max(0.0, 1.0 - tick / max_steps),
    )


def _navigation_waypoints(
    environment: PlanarBodyEnvironment, *, seed: int, enabled: bool
) -> tuple[tuple[float, float], ...]:
    if not enabled:
        return (environment.goal,)

    obstacle = environment.obstacle
    clearance = obstacle.radius + _BODY_RADIUS + 0.20
    side = -1.0 if seed % 2 else 1.0
    waypoints = (
        (obstacle.center[0] - clearance, obstacle.center[1] + side * clearance),
        (obstacle.center[0] + clearance, obstacle.center[1] + side * clearance),
        environment.goal,
    )
    for waypoint in waypoints:
        if any(abs(value) > _POSITION_LIMIT for value in waypoint):
            raise ValueError("derived navigation waypoint falls outside the body bounds")
        if _distance(waypoint, obstacle.center) <= obstacle.radius + _BODY_RADIUS:
            raise ValueError("derived navigation waypoint intersects the obstacle")
    return waypoints


def run_planar_navigation_task(
    *,
    seed: int = 23,
    max_steps: int = 240,
    sensor_noise_std: float = 0.0,
    feedback_delay_steps: int = 0,
    obstacle_avoidance: bool = True,
    compensate_delayed_motion: bool = True,
) -> PlanarNavigationResult:
    """Run a repeatable 2D sensory/motor episode and retain every outcome.

    Vision and proprioception are fused for position; touch reports contact and
    interoception supplies remaining episode budget. A small recurrent LIF
    circuit receives a bounded sensory drive each tick. The explicit waypoint
    controller selects motor commands; LIF spikes are measured, not decoded as
    motor commands. When enabled, delayed observations are advanced through
    the known inertial dynamics using the intervening motor-command history.
    Contact/collision information is not inferred during this extrapolation;
    it arrives through the delayed touch observation.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if (
        isinstance(max_steps, bool)
        or not isinstance(max_steps, int)
        or not 80 <= max_steps <= 500
    ):
        raise ValueError("max_steps must be an integer in [80, 500]")
    if (
        isinstance(sensor_noise_std, bool)
        or not isinstance(sensor_noise_std, (int, float))
        or not math.isfinite(sensor_noise_std)
        or not 0.0 <= sensor_noise_std <= 0.05
    ):
        raise ValueError("sensor_noise_std must be finite and in [0, 0.05]")
    if (
        isinstance(feedback_delay_steps, bool)
        or not isinstance(feedback_delay_steps, int)
        or not 0 <= feedback_delay_steps <= 8
    ):
        raise ValueError("feedback_delay_steps must be an integer in [0, 8]")
    if not isinstance(obstacle_avoidance, bool):
        raise ValueError("obstacle_avoidance must be a boolean")
    if not isinstance(compensate_delayed_motion, bool):
        raise ValueError("compensate_delayed_motion must be a boolean")

    from artificial_human.neural.circuits import build_recurrent_microcircuit

    rng = random.Random(seed)
    environment = PlanarBodyEnvironment(max_steps=max_steps)
    waypoints = _navigation_waypoints(
        environment, seed=seed, enabled=obstacle_avoidance
    )
    neural_simulation = build_recurrent_microcircuit()
    initial_frame = _sample_sensors(
        environment.state,
        environment.obstacle,
        tick=0,
        max_steps=max_steps,
        touch_contact=False,
        noise_std=float(sensor_noise_std),
        rng=rng,
    )
    feedback_history: deque[PlanarSensorFrame] = deque(
        (initial_frame for _ in range(feedback_delay_steps)),
        maxlen=feedback_delay_steps + 1,
    )
    # Commands issued since the timestamp of the delayed observation. Replaying
    # this bounded history predicts current motion without consulting the
    # simulator's hidden current position.
    command_history: deque[tuple[float, float]] = deque(
        maxlen=feedback_delay_steps
    )

    waypoint_index = 0
    last_touch = False
    path_length = 0.0
    minimum_clearance = (
        _distance(environment.state.position, environment.obstacle.center)
        - environment.obstacle.radius
        - _BODY_RADIUS
    )
    neural_spike_count = 0
    modality_counts = {
        "vision": 0,
        "proprioception": 0,
        "touch": 0,
        "interoception": 0,
    }
    trace: list[PlanarNavigationTrace] = []
    success = False

    for tick in range(max_steps):
        current_frame = _sample_sensors(
            environment.state,
            environment.obstacle,
            tick=tick,
            max_steps=max_steps,
            touch_contact=last_touch,
            noise_std=float(sensor_noise_std),
            rng=rng,
        )
        feedback_history.append(current_frame)
        frame = feedback_history.popleft()

        estimated_position = (
            0.35 * frame.vision_position[0] + 0.65 * frame.proprioception[0],
            0.35 * frame.vision_position[1] + 0.65 * frame.proprioception[1],
        )
        sensed_velocity = frame.proprioception[2:]
        if compensate_delayed_motion:
            for past_command in command_history:
                sensed_velocity = (
                    0.72 * sensed_velocity[0] + 0.16 * past_command[0],
                    0.72 * sensed_velocity[1] + 0.16 * past_command[1],
                )
                estimated_position = (
                    estimated_position[0] + sensed_velocity[0],
                    estimated_position[1] + sensed_velocity[1],
                )
        while (
            waypoint_index < len(waypoints) - 1
            and _distance(estimated_position, waypoints[waypoint_index]) <= 0.08
        ):
            waypoint_index += 1

        target = waypoints[waypoint_index]
        dx = target[0] - estimated_position[0]
        dy = target[1] - estimated_position[1]
        if frame.touch_contact and obstacle_avoidance:
            side = -1.0 if seed % 2 else 1.0
            dx, dy = -dy * side, dx * side
        target_distance = math.hypot(dx, dy)
        if target_distance > 1e-9:
            direction_x = dx / target_distance
            direction_y = dy / target_distance
        else:
            direction_x = direction_y = 0.0

        speed = min(0.11, target_distance * 0.55)
        speed *= 0.75 + 0.25 * frame.interoception_remaining
        desired_velocity = (direction_x * speed, direction_y * speed)
        command = (
            _clamp((desired_velocity[0] - 0.72 * sensed_velocity[0]) / 0.16, -1.0, 1.0),
            _clamp((desired_velocity[1] - 0.72 * sensed_velocity[1]) / 0.16, -1.0, 1.0),
        )

        closest_obstacle_distance = math.hypot(
            frame.visible_obstacle_offset[0],
            frame.visible_obstacle_offset[1],
        ) - frame.visible_obstacle_offset[2]
        sensory_drive = (
            150.0
            + 25.0 * min(2.0, target_distance)
            + 20.0 * max(0.0, 0.5 - closest_obstacle_distance)
            + 40.0 * float(frame.touch_contact)
            + 15.0 * (1.0 - frame.interoception_remaining)
        )
        neural_step = neural_simulation.step({"sensory": sensory_drive})
        neural_spike_count += len(neural_step.spikes)

        previous_position = environment.state.position
        transition = environment.step(command)
        command_history.append(transition.command)
        path_length += _distance(previous_position, transition.current.position)
        last_touch = transition.collided
        success = transition.reached_goal

        clearance = (
            _distance(transition.current.position, environment.obstacle.center)
            - environment.obstacle.radius
            - _BODY_RADIUS
        )
        minimum_clearance = min(minimum_clearance, clearance)

        for modality in modality_counts:
            modality_counts[modality] += 1
        trace.append(
            PlanarNavigationTrace(
                tick=transition.current.tick,
                waypoint_index=waypoint_index,
                estimated_position=(
                    round(estimated_position[0], 8),
                    round(estimated_position[1], 8),
                ),
                actual_position=transition.current.position,
                actual_velocity=transition.current.velocity,
                motor_command=transition.command,
                touch_contact=frame.touch_contact,
                neural_spike_count=len(neural_step.spikes),
            )
        )
        if success:
            break

    final_state = environment.state
    return PlanarNavigationResult(
        seed=seed,
        obstacle_avoidance=obstacle_avoidance,
        sensor_noise_std=float(sensor_noise_std),
        feedback_delay_steps=feedback_delay_steps,
        delay_compensation_enabled=compensate_delayed_motion,
        success=success,
        steps=final_state.tick,
        collision_count=environment.collision_count,
        initial_distance=_distance(environment.initial_position, environment.goal),
        final_distance=_distance(final_state.position, final_state.goal),
        path_length=round(path_length, 8),
        minimum_obstacle_clearance=round(minimum_clearance, 8),
        final_position=final_state.position,
        final_velocity=final_state.velocity,
        neural_spike_count=neural_spike_count,
        modality_event_counts=tuple(sorted(modality_counts.items())),
        trace=tuple(trace),
    )
