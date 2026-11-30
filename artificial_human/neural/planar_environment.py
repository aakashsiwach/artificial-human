"""Deterministic 2D simulated embodiment and obstacle-navigation experiment.

The environment is a bounded point-mass simulator. Sensor channels are
synthetic, neural activity is inspectable, and no physical device or actuator
is opened. The navigation controller is an explicit engineering baseline,
not a learned human-like motor system.
"""
from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass


_BODY_RADIUS = 0.04
_POSITION_LIMIT = 1.0
_MAX_SPEED = 0.14
_REPLAN_INTERVAL_TICKS = 8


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


class PlanarOccupancyGrid:
    """Bounded occupancy grid estimated only from body-relative sensor readings."""

    RESOLUTION = 0.05
    CELL_COUNT = 41
    SAFETY_MARGIN = 0.04

    def __init__(self) -> None:
        self._observations = 0
        self._center_x = 0.0
        self._center_y = 0.0
        self._radius = 0.0

    @property
    def observation_count(self) -> int:
        return self._observations

    @property
    def obstacle_center_estimate(self) -> tuple[float, float] | None:
        if not self._observations:
            return None
        return (self._center_x, self._center_y)

    @property
    def occupied_cell_count(self) -> int:
        return len(self._occupied_cells())

    def observe_obstacle(
        self,
        body_position: tuple[float, float],
        relative_observation: tuple[float, float, float],
    ) -> None:
        """Fuse a range/bearing observation; no world obstacle object is accepted."""
        _finite_pair(body_position, "mapping body_position")
        if (
            not isinstance(relative_observation, tuple)
            or len(relative_observation) != 3
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in relative_observation
            )
        ):
            raise ValueError("relative_observation must contain three finite numbers")
        radius = float(relative_observation[2])
        if not 0.05 <= radius <= 0.45:
            raise ValueError("observed obstacle radius must be in [0.05, 0.45]")
        center_x = float(body_position[0]) + float(relative_observation[0])
        center_y = float(body_position[1]) + float(relative_observation[1])
        if abs(center_x) > _POSITION_LIMIT or abs(center_y) > _POSITION_LIMIT:
            raise ValueError("mapped obstacle centre must be inside the environment")

        self._observations += 1
        count = self._observations
        self._center_x += (center_x - self._center_x) / count
        self._center_y += (center_y - self._center_y) / count
        self._radius += (radius - self._radius) / count

    @classmethod
    def _cell_for(cls, point: tuple[float, float]) -> tuple[int, int]:
        return (
            max(0, min(cls.CELL_COUNT - 1, round((point[0] + 1.0) / cls.RESOLUTION))),
            max(0, min(cls.CELL_COUNT - 1, round((point[1] + 1.0) / cls.RESOLUTION))),
        )

    @classmethod
    def _cell_point(cls, cell: tuple[int, int]) -> tuple[float, float]:
        return (-1.0 + cell[0] * cls.RESOLUTION, -1.0 + cell[1] * cls.RESOLUTION)

    def _occupied_cells(self) -> set[tuple[int, int]]:
        if not self._observations:
            return set()
        clearance = self._radius + _BODY_RADIUS + self.SAFETY_MARGIN
        return {
            (x, y)
            for x in range(self.CELL_COUNT)
            for y in range(self.CELL_COUNT)
            if _distance(
                self._cell_point((x, y)),
                (self._center_x, self._center_y),
            ) <= clearance
        }

    def _line_is_clear(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        occupied: set[tuple[int, int]],
    ) -> bool:
        left = self._cell_point(start)
        right = self._cell_point(end)
        count = max(
            1,
            math.ceil(_distance(left, right) / (self.RESOLUTION * 0.4)),
        )
        for index in range(count + 1):
            fraction = index / count
            sample = (
                left[0] + fraction * (right[0] - left[0]),
                left[1] + fraction * (right[1] - left[1]),
            )
            if self._cell_for(sample) in occupied:
                return False
        return True

    def plan_route(
        self,
        start: tuple[float, float],
        goal: tuple[float, float],
    ) -> tuple[tuple[float, float], ...]:
        """Use eight-connected A* and line-of-sight simplification on observed cells."""
        _finite_pair(start, "route start")
        _finite_pair(goal, "route goal")
        if not self._observations:
            raise RuntimeError("cannot plan before receiving an obstacle observation")
        if any(abs(value) > _POSITION_LIMIT for value in start + goal):
            raise ValueError("route start and goal must be inside the environment")

        occupied = self._occupied_cells()
        start_cell = self._cell_for(start)
        goal_cell = self._cell_for(goal)
        occupied.discard(start_cell)
        occupied.discard(goal_cell)

        neighbours = (
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, math.sqrt(2.0)), (1, -1, math.sqrt(2.0)),
            (-1, 1, math.sqrt(2.0)), (-1, -1, math.sqrt(2.0)),
        )
        queue: list[tuple[float, float, tuple[int, int]]] = [
            (math.dist(start_cell, goal_cell), 0.0, start_cell)
        ]
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        costs = {start_cell: 0.0}
        found = False
        while queue:
            _, current_cost, current = heapq.heappop(queue)
            if current_cost != costs.get(current):
                continue
            if current == goal_cell:
                found = True
                break
            for dx, dy, distance_cost in neighbours:
                candidate = (current[0] + dx, current[1] + dy)
                if not (
                    0 <= candidate[0] < self.CELL_COUNT
                    and 0 <= candidate[1] < self.CELL_COUNT
                ):
                    continue
                if candidate in occupied:
                    continue
                if dx and dy and (
                    (current[0] + dx, current[1]) in occupied
                    or (current[0], current[1] + dy) in occupied
                ):
                    continue
                candidate_cost = current_cost + distance_cost
                if candidate_cost >= costs.get(candidate, math.inf):
                    continue
                costs[candidate] = candidate_cost
                came_from[candidate] = current
                heuristic = math.dist(candidate, goal_cell)
                heapq.heappush(
                    queue,
                    (candidate_cost + heuristic, candidate_cost, candidate),
                )
        if not found:
            raise RuntimeError("occupancy-grid planner found no collision-free route")

        path = [goal_cell]
        while path[-1] != start_cell:
            path.append(came_from[path[-1]])
        path.reverse()

        # Skip intermediate cells only when the straight segment remains clear.
        simplified = [path[0]]
        cursor = 0
        while cursor < len(path) - 1:
            farthest = cursor + 1
            for candidate_index in range(cursor + 2, len(path)):
                if self._line_is_clear(path[cursor], path[candidate_index], occupied):
                    farthest = candidate_index
            simplified.append(path[farthest])
            cursor = farthest
        return tuple(self._cell_point(cell) for cell in simplified)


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
    map_observation_count: int
    estimated_position: tuple[float, float]
    actual_position: tuple[float, float]
    actual_velocity: tuple[float, float]
    motor_command: tuple[float, float]
    touch_contact: bool
    neural_spike_count: int
    route_replanned: bool


@dataclass(frozen=True, slots=True)
class PlanarNavigationResult:
    seed: int
    obstacle_avoidance: bool
    sensor_noise_std: float
    feedback_delay_steps: int
    delay_compensation_enabled: bool
    mapped_obstacle_center: tuple[float, float]
    map_observation_count: int
    occupied_cell_count: int
    planned_waypoints: tuple[tuple[float, float], ...]
    route_replan_count: int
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


def run_planar_navigation_task(
    *,
    seed: int = 23,
    max_steps: int = 240,
    sensor_noise_std: float = 0.0,
    feedback_delay_steps: int = 0,
    obstacle_avoidance: bool = True,
    compensate_delayed_motion: bool = True,
    obstacle: PlanarObstacle = PlanarObstacle(),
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
    if not isinstance(obstacle, PlanarObstacle):
        raise ValueError("obstacle must be a PlanarObstacle")

    from artificial_human.neural.circuits import build_recurrent_microcircuit

    rng = random.Random(seed)
    environment = PlanarBodyEnvironment(max_steps=max_steps, obstacle=obstacle)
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
    occupancy_map = PlanarOccupancyGrid()
    initial_observed_position = (
        0.35 * initial_frame.vision_position[0] + 0.65 * initial_frame.proprioception[0],
        0.35 * initial_frame.vision_position[1] + 0.65 * initial_frame.proprioception[1],
    )
    occupancy_map.observe_obstacle(
        initial_observed_position,
        initial_frame.visible_obstacle_offset,
    )
    route = (
        occupancy_map.plan_route(initial_observed_position, environment.state.goal)
        if obstacle_avoidance
        else (environment.state.goal,)
    )
    initial_route = route
    # Commands issued since the timestamp of the delayed observation. Replaying
    # this bounded history predicts current motion without consulting the
    # simulator's hidden current position.
    command_history: deque[tuple[float, float]] = deque(
        maxlen=feedback_delay_steps
    )

    waypoint_index = 1 if obstacle_avoidance and len(route) > 1 else 0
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
    route_replan_count = 0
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

        observed_body_position = (
            0.35 * frame.vision_position[0] + 0.65 * frame.proprioception[0],
            0.35 * frame.vision_position[1] + 0.65 * frame.proprioception[1],
        )
        occupancy_map.observe_obstacle(
            observed_body_position,
            frame.visible_obstacle_offset,
        )
        estimated_position = observed_body_position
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
        # The simulator is bounded, so keep the estimated pose inside the
        # same workspace before using it as an A* grid coordinate.
        estimated_position = (
            _clamp(estimated_position[0], -_POSITION_LIMIT, _POSITION_LIMIT),
            _clamp(estimated_position[1], -_POSITION_LIMIT, _POSITION_LIMIT),
        )
        # Replan from the latest sensor-built map and estimated pose at a
        # bounded cadence. The planner never receives hidden simulator state.
        route_replanned = False
        if obstacle_avoidance and tick > 0 and tick % _REPLAN_INTERVAL_TICKS == 0:
            route = occupancy_map.plan_route(estimated_position, environment.state.goal)
            waypoint_index = 1 if len(route) > 1 else 0
            route_replan_count += 1
            route_replanned = True

        while (
            waypoint_index < len(route) - 1
            and _distance(estimated_position, route[waypoint_index]) <= 0.08
        ):
            waypoint_index += 1

        target = route[waypoint_index]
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
                map_observation_count=occupancy_map.observation_count,
                estimated_position=(
                    round(estimated_position[0], 8),
                    round(estimated_position[1], 8),
                ),
                actual_position=transition.current.position,
                actual_velocity=transition.current.velocity,
                motor_command=transition.command,
                touch_contact=frame.touch_contact,
                neural_spike_count=len(neural_step.spikes),
                route_replanned=route_replanned,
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
        mapped_obstacle_center=(
            occupancy_map.obstacle_center_estimate
            if occupancy_map.obstacle_center_estimate is not None
            else (0.0, 0.0)
        ),
        map_observation_count=occupancy_map.observation_count,
        occupied_cell_count=occupancy_map.occupied_cell_count,
        # Preserve the initial route for before/after evaluation; later
        # route updates are represented by the per-tick trace/replan count.
        planned_waypoints=initial_route,
        route_replan_count=route_replan_count,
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
