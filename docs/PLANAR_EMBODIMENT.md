# Planar simulated embodiment: obstacle navigation

## Scope

The planar environment is a second, richer simulator alongside the existing
one-dimensional body task. It models a bounded 2D point-mass body with
inertia, one circular obstacle, a goal, motor-command limits, collisions and
a finite episode budget. A body-relative range/bearing observation estimates
the obstacle's world location; a bounded occupancy grid and A* plan a
collision-clear route. The planner receives observations and the task goal,
not the simulator's obstacle object. This remains a software simulation, not
a physical robot or a biological body.

Run the consolidated offline report from the repository root:

    python scripts/evaluate_organism.py --output benchmark-output/organism-evaluation.json

The JSON includes a planar embodiment section with four separately
reported conditions:

- **Sensor-mapped A* planner:** builds a bounded occupancy grid from relative
  range/bearing observations and plans through observed free cells.
- **Direct-path baseline:** the same task without obstacle-aware waypoints.
  Collisions and failures are retained in the report.
- **Noisy/delayed with motion compensation:** adds synthetic sensor noise and
  delayed observations, then advances the delayed estimate using the exact
  intervening motor commands and the declared inertial equations.
- **Stale-observation baseline:** runs the same noisy/delayed task without
  motion compensation. Failures remain evidence about controller robustness
  and are never discarded.

## Sensor and neural path

Each simulated tick exposes four explicit synthetic channels:

- **Vision:** noisy body position and relative obstacle position.
- **Proprioception:** noisy 2D position and velocity.
- **Touch:** a contact flag after a collision.
- **Interoception:** remaining episode budget.

Vision and proprioception are fused to estimate planar position. The relative
obstacle observation is added to the observed body pose to estimate the
obstacle's world coordinates. A running-mean estimate updates a 41×41
occupancy grid at 0.05-unit resolution. Occupied cells are inflated by the
simulated body radius and a 0.04-unit safety margin. Eight-connected A* plans
the route, prevents diagonal corner cutting, and simplifies only
line-of-sight-clear path segments. The grid is refined as further observations
arrive during the episode. An obstacle-aware route is recomputed every eight
simulation ticks from the latest sensor-built map and estimated body pose; the
replanner is bounded by the 41×41 map and the fixed episode budget. The direct
path baseline deliberately does not invoke obstacle-aware replanning.

The observation drives a bounded recurrent LIF sensory input; spike counts
and state transitions are recorded. The controller computes motor commands
from the next A* route point and proprioceptive velocity. When
motion compensation is enabled, it propagates that delayed estimate through
the bounded history of motor commands using the simulator's declared
inertial equations. This estimator does not consult hidden current simulator
state. Collision outcomes are not predicted during propagation; contact is
reported by the delayed touch channel.
Individual LIF spikes do not directly select motor commands, and the
waypoint controller is not a learned neural policy.

## Bounds and reproducibility

The environment constrains position to [-1, 1], motor components to [-1, 1],
total body speed to at most 0.14 units per tick, and episode length to 80–500
ticks. Sensor noise is capped at 0.05; feedback delay is capped at eight
ticks. The simulator uses only the Python standard library and in-process
state. No physical sensor, camera, microphone, actuator, database, LLM or
external service is accessed.

The report keeps per-seed outcomes, collisions, path length, final distance,
minimum obstacle clearance, modality counts and LIF activity. The motion-
compensated and stale-observation noisy/delayed conditions use identical
seeds and noise levels so their outcomes can be compared. The direct
baseline and planar tasks are not combined with the older one-dimensional
task's scores.

## Limitations and next gates

This task demonstrates only a bounded synthetic navigation experiment. It
does not establish physical sensor integration, real-world actuation,
biological fidelity, human-like cognition or consciousness. The current mapping task has one static obstacle and an omnidirectional
range/bearing sensor with direct obstacle-radius output. Periodic replanning
handles updated pose/map estimates for this static task; it does not detect
newly appearing or moving obstacles. The simulator does not model occlusion,
multiple objects, sensor dropout, or calibrated map confidence. Motor decisions
are not decoded from LIF spikes. Multi-obstacle SLAM, moving-obstacle tracking,
learned sensorimotor control, physical sensor/actuator integration, and
independent behavioural validation remain future work under the living-organism
completion gate.
