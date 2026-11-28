# Planar simulated embodiment: obstacle navigation

## Scope

The planar environment is a second, richer simulator alongside the existing
one-dimensional body task. It models a bounded 2D point-mass body with
inertia, one circular obstacle, a goal, motor-command limits, collisions and
a finite episode budget. It is still a software simulation, not a physical
robot or a biological body.

Run the consolidated offline report from the repository root:

    python scripts/evaluate_organism.py --output benchmark-output/organism-evaluation.json

The JSON includes a planar embodiment section with three separately
reported conditions:

- **Obstacle-aware waypoint controller:** deterministic 2D navigation around
  the obstacle.
- **Direct-path baseline:** the same task without obstacle-aware waypoints.
  Collisions and failures are retained in the report.
- **Noisy/delayed stress condition:** adds synthetic sensor noise and delayed
  observations. A failed run is evidence about current robustness, not a
  result to discard.

## Sensor and neural path

Each simulated tick exposes four explicit synthetic channels:

- **Vision:** noisy body position and relative obstacle position.
- **Proprioception:** noisy 2D position and velocity.
- **Touch:** a contact flag after a collision.
- **Interoception:** remaining episode budget.

Vision and proprioception are fused to estimate planar position. The
observation drives a bounded recurrent LIF sensory input; spike counts and
state transitions are recorded. The waypoint controller currently computes
the motor command from the fused position and proprioceptive velocity.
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
minimum obstacle clearance, modality counts and LIF activity. The direct
baseline and noisy/delayed stress runs are not combined with the older
one-dimensional task's scores.

## Limitations and next gates

This task demonstrates only a bounded synthetic navigation experiment. It
does not establish physical sensor integration, real-world actuation,
biological fidelity, human-like cognition or consciousness. The current
waypoint controller uses known simulator geometry; the obstacle is not
independently discovered or mapped by the organism. The controller's motor
decisions are not decoded from LIF spikes. Multi-obstacle mapping, online
planning from sensory input, closed-loop learning and independent behavioural
validation remain future work under the living-organism completion gate.
