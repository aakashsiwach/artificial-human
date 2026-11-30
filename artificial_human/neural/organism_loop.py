"""Deterministic, bounded, in-memory research organism vertical slice.

All inputs are explicit synthetic events. No database, LLM, device, network,
filesystem mutation, or physical actuator is used by this module.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from artificial_human.neural.population import (
    PopulationCode,
    PopulationEncoder as DistributedPopulationEncoder,
)
from artificial_human.neural.action_selection import (
    ActionSelectionCircuit,
    ActionSpec,
    SafeActionSpace,
)
from artificial_human.neural.body_environment import SimulatedBodyEnvironment
from artificial_human.neural.adaptive_control import AdaptiveForwardController
from artificial_human.neural.world_model import WorldState
from artificial_human.cognition.attention import (
    AttentionCandidate,
    AttentionSystem,
)
from artificial_human.cognition.working_memory import (
    WorkingMemory,
    WorkingMemoryEntry,
)
from artificial_human.development.program import (
    DevelopmentalModality as NeuralModality,
    DevelopmentalProgram as LIFDevelopmentalProgram,
)
from artificial_human.development.self_development import SafeSelfDevelopment  # noqa: F401
from artificial_human.neural.brain_architecture import BrainArchitecture, BrainEvent
from artificial_human.neural.neuromodulation import ModulatoryController
from artificial_human.neural.brain_support import BrainSupportController, BrainstemStateController
from artificial_human.neural.episodic import EpisodicNeuralCircuit
from artificial_human.neural.integration import MultisensoryIntegrator, SensoryEstimate
from artificial_human.neural.sensory import SensoryModality
from artificial_human.neural.thalamocortical import ThalamocorticalCircuit
from artificial_human.neural.activity_controller import ActivityBudgetController
from artificial_human.neural.allen_microcircuit import AllenRoutedMicrocircuit
from artificial_human.neural.motor_decoder import MotorSpikeDecoder
from artificial_human.cognition.executive import ExecutiveControlSystem
from artificial_human.cognition.interoception_affect import InteroceptionAffectRegulator
from artificial_human.cognition.lifecycle_sleep import LifecycleConsolidationEngine
from artificial_human.cognition.metacognition import MetacognitionEngine
from artificial_human.cognition.social import SocialCognitionEngine
from artificial_human.neural.regions import (
    MultiRegionSubstrate,
    default_sensorimotor_projections,
    default_sensorimotor_regions,
)
from artificial_human.neural.distributed_brain import DistributedBrain, SleepStage
from artificial_human.cognition.episodic_replay import EpisodicEvent, EpisodicReplayMemory


def _default_neural_development() -> LIFDevelopmentalProgram:
    """Start the synthetic runtime from a documented postnatal test fixture."""
    program = LIFDevelopmentalProgram()
    program.advance_prenatal(280)
    program.advance_postnatal(500)
    return program


class Modality(StrEnum):
    VISION = "vision"
    AUDITION = "audition"
    TOUCH = "touch"
    PROPRIOCEPTION = "proprioception"
    INTEROCEPTION = "interoception"


@dataclass(frozen=True, slots=True)
class SensoryEvent:
    modality: Modality
    values: tuple[float, ...]
    timestamp: int
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.modality, Modality):
            raise ValueError("sensory modality must be a supported Modality")
        if (
            isinstance(self.timestamp, bool)
            or not isinstance(self.timestamp, int)
            or self.timestamp < 0
        ):
            raise ValueError("sensory timestamp must be a non-negative integer")
        if (
            not isinstance(self.values, tuple)
            or not 1 <= len(self.values) <= 64
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in self.values
            )
        ):
            raise ValueError("sensory values must be a tuple of 1..64 finite numbers")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(self.confidence)
            or not 0.0 <= self.confidence <= 1.0
        ):
            raise ValueError("sensory confidence must be finite and in [0, 1]")


@dataclass(slots=True)
class PlasticSynapse:
    weight: float = 0.5
    minimum: float = 0.0
    maximum: float = 1.0
    potentiation: float = 0.02
    depression: float = 0.025
    decay: float = 0.9
    pre_trace: float = 0.0
    post_trace: float = 0.0

    def tick(self, pre_spike: bool, post_spike: bool, gate: float = 1.0) -> float:
        if not 0 <= gate <= 1 or not self.minimum <= self.weight <= self.maximum:
            raise ValueError("invalid synapse state or gate")
        self.pre_trace *= self.decay
        self.post_trace *= self.decay
        delta = 0.0
        if pre_spike:
            delta += self.potentiation * self.post_trace * gate
            self.pre_trace += 1.0
        if post_spike:
            delta -= self.depression * self.pre_trace * gate
            self.post_trace += 1.0
        self.weight = min(self.maximum, max(self.minimum, self.weight + delta))
        return self.weight


@dataclass(slots=True)
class Homeostat:
    target_rate: float = 0.2
    threshold: float = 0.5
    rate: float = 0.0

    def update(self, observed_rate: float) -> float:
        if not 0 <= observed_rate <= 1:
            raise ValueError("rate must be in [0, 1]")
        self.rate = 0.8 * self.rate + 0.2 * observed_rate
        self.threshold = min(2.0, max(0.1, self.threshold + 0.01 * (self.rate - self.target_rate)))
        return self.threshold


class PopulationEncoder:
    """OrganismLoop adapter around the explicit distributed numeric encoder."""

    def __init__(self, units: int = 16) -> None:
        if isinstance(units, bool) or not isinstance(units, int) or not 2 <= units <= 128:
            raise ValueError("units must be an integer in [2, 128]")
        self.units = units
        self._encoder = DistributedPopulationEncoder(units_per_feature=units)

    def encode(self, event: SensoryEvent) -> PopulationCode:
        return self._encoder.encode(
            event.values, timestamp=event.timestamp, confidence=event.confidence
        )

    def decode(self, code: PopulationCode) -> tuple[float | None, ...]:
        return self._encoder.decode(code)


@dataclass(slots=True)
class EpisodicMemory:
    capacity: int = 128
    episodes: deque[tuple[int, tuple[float, ...], str]] = field(default_factory=deque)

    def store(self, tick: int, vector: tuple[float, ...], outcome: str) -> None:
        if tick < 0 or not outcome:
            raise ValueError("invalid episode")
        if len(self.episodes) >= self.capacity:
            self.episodes.popleft()
        self.episodes.append((tick, vector, outcome))

    def recall(self, cue: tuple[float, ...]) -> str | None:
        if not cue or not self.episodes:
            return None
        def similarity(item: tuple[int, tuple[float, ...], str]) -> float:
            other = item[1]
            n = min(len(cue), len(other))
            dot = sum(a * b for a, b in zip(cue[:n], other[:n], strict=True))
            norm = math.sqrt(sum(a*a for a in cue[:n]) * sum(b*b for b in other[:n]))
            return dot / norm if norm else 0.0
        return max(self.episodes, key=similarity)[2]


@dataclass(slots=True)
class WorldModel:
    weights: list[float]
    learning_rate: float = 0.05

    @classmethod
    def create(cls, dimensions: int = 4) -> WorldModel:
        if not 1 <= dimensions <= 64:
            raise ValueError("dimensions must be in [1, 64]")
        return cls([0.0] * dimensions)

    def predict(self, state: tuple[float, ...]) -> float:
        if len(state) != len(self.weights) or not all(map(math.isfinite, state)):
            raise ValueError("invalid world state")
        return sum(w * x for w, x in zip(self.weights, state, strict=True))

    def observe(self, state: tuple[float, ...], outcome: float) -> float:
        error = outcome - self.predict(state)
        for i, value in enumerate(state):
            self.weights[i] = min(2.0, max(-2.0, self.weights[i] + self.learning_rate * error * value))
        return error


@dataclass(slots=True)
class SimulatedEnvironment:
    position: float = 0.0
    target: float = 1.0
    step_size: float = 0.1
    steps: int = 0
    max_steps: int = 100

    def act(self, action: int) -> float:
        if action not in (-1, 0, 1):
            raise ValueError("action outside simulated safe action space")
        if self.steps >= self.max_steps:
            raise RuntimeError("episode step limit reached")
        self.position = min(2.0, max(-2.0, self.position + action * self.step_size))
        self.steps += 1
        return -abs(self.target - self.position)

    def reset(self) -> None:
        self.position, self.steps = 0.0, 0


@dataclass(slots=True)
class ActionLearner:
    """Legacy directional learner retained as a comparison baseline only."""

    values: dict[int, float] = field(default_factory=lambda: {-1: 0.0, 0: 0.0, 1: 0.0})

    def choose(self, direction: float) -> int:
        return 1 if direction > 0 else -1 if direction < 0 else 0

    def learn(self, action: int, reward: float) -> None:
        if action not in self.values or not math.isfinite(reward):
            raise ValueError("invalid action/reward")
        self.values[action] += 0.2 * (reward - self.values[action])


@dataclass(slots=True)
class ForwardController:
    gain: float = 0.1

    def predict(self, action: int) -> float:
        return self.gain * action

    def adapt(self, action: int, observed_delta: float) -> float:
        error = observed_delta - self.predict(action)
        self.gain = min(1.0, max(0.0, self.gain + 0.1 * error * action))
        return error


@dataclass(frozen=True, slots=True)
class OrganismIntegrationConfig:
    """Explicit ablation switches for the deterministic integrated loop."""

    attention_enabled: bool = True
    working_memory_enabled: bool = True
    episodic_memory_enabled: bool = True
    neural_substrate_enabled: bool = True
    learned_action_selection_enabled: bool = True

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, bool)
            for value in (
                self.attention_enabled,
                self.working_memory_enabled,
                self.episodic_memory_enabled,
                self.neural_substrate_enabled,
                self.learned_action_selection_enabled,
            )
        ):
            raise ValueError("integration ablation switches must be booleans")


def _default_action_selection() -> ActionSelectionCircuit:
    """Build a fixed simulation-only action allowlist and seeded policy."""
    space = SafeActionSpace((
        ActionSpec("move_left", "Move the simulated body one step left"),
        ActionSpec("hold", "Keep the simulated body stationary"),
        ActionSpec("move_right", "Move the simulated body one step right"),
    ))
    return ActionSelectionCircuit(
        space,
        learning_rate=0.2,
        discount_factor=0.1,
        exploration_rate=0.1,
        exploration_bonus=0.1,
        max_state_action_pairs=4096,
        seed=7,
    )


class DevelopmentStage(StrEnum):
    EARLY = "early"
    JUVENILE = "juvenile"
    MATURE = "mature"


@dataclass(slots=True)
class DevelopmentProgram:
    """Legacy stage-only baseline retained for compatibility tests."""

    tick: int = 0
    stage: DevelopmentStage = DevelopmentStage.EARLY

    def advance(self) -> DevelopmentStage:
        self.tick += 1
        if self.tick >= 300:
            self.stage = DevelopmentStage.MATURE
        elif self.tick >= 100:
            self.stage = DevelopmentStage.JUVENILE
        return self.stage


@dataclass(slots=True)
class OrganismLoop:
    encoder: PopulationEncoder = field(default_factory=PopulationEncoder)
    memory: EpisodicMemory = field(default_factory=EpisodicMemory)
    world: WorldModel = field(default_factory=lambda: WorldModel.create(dimensions=5))
    environment: SimulatedBodyEnvironment = field(
        default_factory=lambda: SimulatedBodyEnvironment(max_steps=100)
    )
    controller: ForwardController = field(default_factory=ForwardController)
    cerebellar_controller: AdaptiveForwardController = field(default_factory=AdaptiveForwardController)
    homeostat: Homeostat = field(default_factory=Homeostat)
    neural_development: LIFDevelopmentalProgram = field(default_factory=_default_neural_development)
    attention: AttentionSystem = field(default_factory=AttentionSystem)
    working_memory: WorkingMemory = field(default_factory=lambda: WorkingMemory(capacity=7))
    action_selection: ActionSelectionCircuit = field(default_factory=_default_action_selection)
    brain_architecture: BrainArchitecture = field(default_factory=BrainArchitecture)
    modulation: ModulatoryController = field(default_factory=ModulatoryController)
    brainstem: BrainstemStateController = field(default_factory=BrainstemStateController)
    support: BrainSupportController = field(default_factory=BrainSupportController)
    hippocampus: EpisodicNeuralCircuit = field(default_factory=lambda: EpisodicNeuralCircuit(capacity=512))
    thalamocortical: ThalamocorticalCircuit = field(default_factory=ThalamocorticalCircuit)
    distributed_brain: DistributedBrain = field(default_factory=DistributedBrain)
    episodic_replay: EpisodicReplayMemory = field(default_factory=EpisodicReplayMemory)
    replay_history: deque[EpisodicEvent] = field(default_factory=lambda: deque(maxlen=12))
    replay_strengthenings: int = 0
    multisensory: MultisensoryIntegrator = field(default_factory=MultisensoryIntegrator)
    sensory_estimates: dict[SensoryModality, SensoryEstimate] = field(default_factory=dict)
    config: OrganismIntegrationConfig = field(default_factory=OrganismIntegrationConfig)
    multi_region: MultiRegionSubstrate = field(
        default_factory=lambda: MultiRegionSubstrate(
            default_sensorimotor_regions(),
            projections=default_sensorimotor_projections(),
            seed=17,
        )
    )
    activity_controller: ActivityBudgetController = field(default_factory=ActivityBudgetController)
    motor_decoder: MotorSpikeDecoder = field(default_factory=MotorSpikeDecoder)
    metacognition: MetacognitionEngine = field(default_factory=MetacognitionEngine)
    social_cognition: SocialCognitionEngine = field(default_factory=SocialCognitionEngine)
    interoception_affect: InteroceptionAffectRegulator = field(default_factory=InteroceptionAffectRegulator)
    executive: ExecutiveControlSystem = field(default_factory=ExecutiveControlSystem)
    lifecycle: LifecycleConsolidationEngine = field(default_factory=LifecycleConsolidationEngine)
    allen_circuit: AllenRoutedMicrocircuit = field(default_factory=AllenRoutedMicrocircuit)
    tick_index: int = 0
    episode_count: int = 0
    paused: bool = False
    last_activity: dict[str, object] = field(default_factory=dict)

    @staticmethod
    def _state_id(
        distance: float,
        velocity: float,
        *,
        neural_state: str,
        working_memory_focus: float,
    ) -> str:
        """Build a small, explicit state space from body and cognitive signals.

        The bins are intentionally coarse: 3 directions × 9 distance bins ×
        5 velocity bins × 3 neural states × 2 focus states = 810 states.
        With three approved actions, the tabular learner stays below 2,500
        state-action pairs.
        """
        direction = "ahead" if distance > 0.05 else "behind" if distance < -0.05 else "aligned"
        distance_bucket = min(8, int(abs(distance) * 6))
        velocity_bucket = max(-2, min(2, int(round(velocity * 2))))
        focus_state = "engaged" if working_memory_focus >= 0.35 else "low"
        return (
            f"goal:{direction}:{distance_bucket}:velocity:{velocity_bucket}"
            f":neural={neural_state}:focus={focus_state}"
        )

    def tick(self, event: SensoryEvent | None = None) -> dict[str, object]:
        if self.paused:
            return {"tick": self.tick_index, "paused": True}
        body_before = self.environment.state
        if body_before.tick >= self.environment.max_steps:
            self.environment.reset()
            self.episode_count += 1
        body_state = self.environment.state
        event = event or SensoryEvent(
            Modality.PROPRIOCEPTION,
            (body_state.position, body_state.velocity, body_state.goal_position),
            self.tick_index,
        )
        network_cycle = self.brain_architecture.process(BrainEvent(
            modality=event.modality.value,
            timestamp=event.timestamp,
            confidence=event.confidence,
            feature_count=len(event.values),
        ))
        distributed_cycle = self.distributed_brain.process(
            event.modality.value, event.values, salience=event.confidence
        )
        code = self.encoder.encode(event)
        decoded = self.encoder.decode(code)
        # Recurrent relay/cortical activity conditions attention, memory and decisions.
        cortical_cycle = (
            self.thalamocortical.process(event.values, gain=event.confidence)
            if self.config.neural_substrate_enabled else None
        )
        cortical_attention_gain = cortical_cycle.attention_gain if cortical_cycle else 1.0
        cortical_memory_gate = cortical_cycle.memory_gate if cortical_cycle else 1.0
        modality_map = {
            Modality.VISION: SensoryModality.VISION,
            Modality.AUDITION: SensoryModality.AUDITION,
            Modality.TOUCH: SensoryModality.TOUCH,
            Modality.PROPRIOCEPTION: SensoryModality.PROPRIOCEPTION,
            Modality.INTEROCEPTION: SensoryModality.INTEROCEPTION,
        }
        target_modality = modality_map[event.modality]
        normalized_value = math.tanh(float(event.values[0]))
        self.sensory_estimates[target_modality] = SensoryEstimate(
            modality=target_modality,
            value=normalized_value,
            variance=max(0.01, 0.01 + (1.0 - event.confidence) * 0.5),
            timestamp=event.timestamp,
            source_id="organism-session",
        )
        self.sensory_estimates = {
            modality: estimate for modality, estimate in self.sensory_estimates.items()
            if event.timestamp - estimate.timestamp <= 2
        }
        ordered_estimates = tuple(sorted(
            self.sensory_estimates.values(), key=lambda item: item.modality.value
        ))
        multisensory_estimate = self.multisensory.integrate(
            ordered_estimates,
            timestamp=event.timestamp,
            target_modality=target_modality,
            expected_modalities=(SensoryModality.VISION, SensoryModality.AUDITION,
                SensoryModality.TOUCH, SensoryModality.PROPRIOCEPTION,
                SensoryModality.INTEROCEPTION),
        )
        cue = tuple(value for value in decoded if value is not None)
        recalled = (
            self.memory.recall(cue)
            if self.config.episodic_memory_enabled
            else None
        )
        hippocampal_recall = None
        if self.config.episodic_memory_enabled and cue:
            hippocampal_recall = self.hippocampus.recall(
                "simulation-owner",
                " ".join(f"{value:.4f}" for value in cue),
                context_id="organism-loop",
                limit=3,
            )

        candidates = [
            AttentionCandidate(
                reference_id=f"sensory:{self.tick_index}",
                kind="sensory",
                relevance=event.confidence,
                # Keep base sensory competition stable; the cortical gate is applied downstream.
                salience=min(1.0, max(0.0, (1.0 - code.uncertainty) * self.modulation.snapshot()["attention_gain"])),
                channels=(event.modality.value,),
            )
        ]
        if recalled is not None:
            candidates.append(AttentionCandidate(
                reference_id=f"episode:{self.tick_index}",
                kind="episodic",
                relevance=0.7,
                salience=0.6,
                channels=("episodic_memory",),
            ))
        attended = (
            self.attention.select(candidates, limit=3)
            if self.config.attention_enabled
            else []
        )
        sensory_attention = next(
            (
                item
                for item in attended
                if item.reference_id == f"sensory:{self.tick_index}"
            ),
            None,
        )
        attended_weight = (
            1.0
            if not self.config.attention_enabled
            else sensory_attention.weight if sensory_attention is not None else 0.0
        )

        if self.config.working_memory_enabled:
            self.working_memory.remember(WorkingMemoryEntry(
                id=f"sensory:{self.tick_index}",
                content=",".join(f"{value:.6f}" for value in event.values),
                kind="percept",
                source="synthetic_sensory_event",
                salience=min(1.0, max(0.0, event.confidence * attended_weight * cortical_attention_gain)),
                created_at=f"simulation-tick:{self.tick_index:012d}",
            ))
            if recalled is not None:
                self.working_memory.remember(WorkingMemoryEntry(
                    id=f"recall:{self.tick_index}",
                    content=recalled,
                    kind="episodic_recall",
                    source="volatile_episodic_memory",
                    salience=0.6,
                    created_at=f"simulation-tick:{self.tick_index:012d}",
                ))

        neural_outcome: dict[str, object] = {
            "accepted": False,
            "spikes": (),
            "downstream_spikes": (),
            "population_state": "disabled",
            "simulation_steps_advanced": 0,
            "input_intensity": 0.0,
            "total_weight_change": 0.0,
            "simulation_step": self.neural_development.simulation.step_index,
        }
        if self.config.neural_substrate_enabled:
            developmental_modality_map = {
                Modality.VISION: NeuralModality.VISION,
                Modality.AUDITION: NeuralModality.AUDITORY,
                Modality.TOUCH: NeuralModality.TACTILE,
                Modality.PROPRIOCEPTION: NeuralModality.PROPRIOCEPTION,
                Modality.INTEROCEPTION: NeuralModality.INTEROCEPTION,
            }
            neural_intensity = min(
                1.0,
                max(0.0, event.confidence * (0.5 + 0.5 * attended_weight)),
            )
            outcome = self.neural_development.experience(
                developmental_modality_map[event.modality],
                intensity=neural_intensity,
                duration_steps=1,
                plasticity_gate=min(1.0, max(0.0, self.modulation.snapshot()["learning_gate"] * event.confidence)),
            )
            # Advance the shared recurrent substrate beyond the sensory input
            # step so delayed synaptic events can reach downstream populations.
            # This is a fixed, bounded integration window rather than an
            # adaptive or unbounded simulation loop.
            propagation_steps = self.neural_development.advance_simulation(
                10,
                plasticity_gate=min(1.0, max(0.0, self.modulation.snapshot()["learning_gate"] * event.confidence)),
            )
            spikes = outcome.spikes + tuple(
                neuron
                for step in propagation_steps
                for neuron in step.spikes
            )
            sensory_spikes = tuple(
                neuron for neuron in spikes if neuron.startswith("sensory_")
            )
            downstream_spikes = tuple(
                neuron for neuron in spikes if not neuron.startswith("sensory_")
            )
            population_state = (
                "distributed"
                if downstream_spikes
                else "sensory_only" if sensory_spikes else "silent"
            )
            neural_outcome = {
                "accepted": outcome.accepted,
                "spikes": spikes,
                "downstream_spikes": downstream_spikes,
                "population_state": population_state,
                "simulation_steps_advanced": len(propagation_steps),
                "input_intensity": round(neural_intensity, 6),
                "total_weight_change": outcome.total_weight_change,
                "simulation_step": self.neural_development.simulation.step_index,
            }

        body_state = self.environment.state
        distance = body_state.goal_position - body_state.position
        working_context = self.working_memory.context(limit=5)
        working_memory_focus = max(
            (item.salience for item in working_context),
            default=0.0,
        )
        state = (
            body_state.position,
            body_state.goal_position,
            distance,
            body_state.velocity,
            working_memory_focus,
        )
        predicted = self.world.predict(state)
        neural_state = str(neural_outcome["population_state"]) + (f":cortical={cortical_cycle.state}" if cortical_cycle else ":cortical=disabled")
        state_id = self._state_id(
            distance,
            body_state.velocity,
            neural_state=neural_state,
            working_memory_focus=working_memory_focus,
        )
        if self.config.learned_action_selection_enabled:
            choice = self.action_selection.select(
                state_id,
                explore=True,
                exploration_drive=self.modulation.snapshot()["exploration_drive"],
            )
            action_map = {"move_left": -1, "hold": 0, "move_right": 1}
            action = action_map[choice.action_id]
        else:
            choice = None
            action = 1 if distance > 0.05 else -1 if distance < -0.05 else 0

        motor_state = WorldState((body_state.velocity,), self.tick_index)
        motor_prediction = self.cerebellar_controller.model.predict(
            motor_state, (float(action),)
        )
        transition = self.environment.step(float(action))
        motor_prediction_error = self.cerebellar_controller.observe(
            body_state.velocity,
            float(action),
            transition.current.velocity,
            tick=self.tick_index,
        )
        delta = transition.current.position - transition.previous.position
        distance_before = abs(
            transition.previous.goal_position - transition.previous.position
        )
        distance_after = abs(
            transition.current.goal_position - transition.current.position
        )
        reward = -distance_after
        reward_signal = max(
            -1.0,
            min(1.0, (distance_before - distance_after) / 0.28),
        )
        distributed_feedback = self.distributed_brain.learn_feedback(
            event.values, reward_signal, action_index=action + 1,
        )
        next_state_id = self._state_id(
            transition.current.goal_position - transition.current.position,
            transition.current.velocity,
            neural_state=neural_state,
            working_memory_focus=working_memory_focus,
        )
        update = None
        terminal = transition.current.tick >= self.environment.max_steps
        if self.config.learned_action_selection_enabled and choice is not None:
            update = self.action_selection.observe(
                state_id,
                choice.action_id,
                reward_signal * self.modulation.snapshot()["learning_gate"],
                next_state_id=None if terminal else next_state_id,
                terminal=terminal,
            )
        error = self.world.observe(state, reward)
        modulation_state = self.modulation.update(
            reward_prediction_error=reward_signal,
            surprise=code.uncertainty,
            uncertainty=network_cycle.uncertainty,
            salience=event.confidence * attended_weight,
        )
        arousal_state = self.brainstem.step(
            surprise=code.uncertainty,
            task_demand=min(1.0, event.confidence * (0.5 + 0.5 * attended_weight)),
        )
        support_state = self.support.step(
            active_networks=len(network_cycle.activations),
            sensory_load=min(1.0, len(event.values) / 64.0),
            arousal=arousal_state.level,
        )
        self.controller.adapt(action, delta)
        if self.config.episodic_memory_enabled:
            outcome_text = f"{event.modality.value} action={action} reward={reward:.3f} values=" + " ".join(f"{value:.4f}" for value in cue)
            source_id = f"organism-episode-{self.tick_index}"
            self.memory.store(self.tick_index, cue, f"action={action};reward={reward:.3f}")
            self.hippocampus.encode(
                owner_id="simulation-owner",
                consent_id="synthetic-simulation-consent",
                source_id=source_id,
                context_id="organism-loop",
                content=outcome_text,
                occurred_at=event.timestamp,
                tags=(event.modality.value,),
                salience=min(1.0, event.confidence * attended_weight * cortical_memory_gate),
            )
            # Replay uses opaque IDs for engrams encoded under synthetic simulation consent.
            replay_event = EpisodicEvent(
                memory_id=source_id,
                occurred_at=datetime.fromtimestamp(self.tick_index, UTC).isoformat(),
            )
            self.replay_history.append(replay_event)
            replayed_ids: tuple[str, ...] = ()
            if len(self.replay_history) >= 2:
                self.episodic_replay.record_episode(
                    tuple(self.replay_history), context_id="organism-loop"
                )
                replayed = self.episodic_replay.replay(
                    (source_id,), context_id="organism-loop", limit=5
                )
                replayed_ids = tuple(item.memory_id for item in replayed)
                strengthen_rate = min(0.2, max(0.01, 0.04 + 0.12 * modulation_state.consolidation_bias))
                for replayed_id in replayed_ids:
                    if self.hippocampus.strengthen(
                        "simulation-owner", replayed_id, rate=strengthen_rate
                    ):
                        self.replay_strengthenings += 1
        else:
            replayed_ids = ()
        threshold = self.homeostat.update(min(1.0, abs(delta) * 2))
        stage = self.neural_development.stage
        sensory_drive = [
            min(20.0, max(0.0, abs(float(v)) * 8.0 + 2.0 * event.confidence))
            for v in event.values
        ]
        multi_region_outcome = self.multi_region.step(
            sensory_drive,
            controller=self.activity_controller,
            task_demand=min(1.0, abs(error)),
        )
        motor_decode = self.motor_decoder.decode(
            multi_region_outcome["spiked_indices"].get("primary_motor", ())
        )
        result: dict[str, object] = {
            "tick": self.tick_index,
            "modality": event.modality.value,
            "code": code.values,
            "uncertainty": code.uncertainty,
            "multisensory": {"value": multisensory_estimate.value, "variance": multisensory_estimate.variance, "common_cause_probability": multisensory_estimate.common_cause_probability, "modalities": tuple(item.modality.value for item in ordered_estimates), "missing_modalities": tuple(item.value for item in multisensory_estimate.missing_modalities)},
            "attended": tuple(
                {
                    "reference_id": item.reference_id,
                    "kind": item.kind,
                    "weight": item.weight,
                    "channels": item.channels,
                }
                for item in attended
            ),
            "working_memory": self.working_memory.public_state(),
            "recalled": recalled,
            "hippocampal_recall": hippocampal_recall.as_dict() if hippocampal_recall is not None else None,
            "cortical_circuit": cortical_cycle.as_dict() if cortical_cycle is not None else {"state": "disabled"},
            "neural_replay": {"replayed_memory_ids": replayed_ids, "strengthenings": self.replay_strengthenings},
            "working_memory_focus": working_memory_focus,
            "sensory_attention_weight": attended_weight,
            "prediction": predicted,
            "prediction_error": error,
            "motor_prediction": {
                "predicted_next_velocity": motor_prediction.state.values[0],
                "observed_next_velocity": transition.current.velocity,
                "prediction_error": (
                    motor_prediction_error.residual[0]
                    if motor_prediction_error is not None else
                    transition.current.velocity - motor_prediction.state.values[0]
                ),
                "model_updated": motor_prediction_error.updated
                if motor_prediction_error is not None else False,
            },
            "action": action,
            "action_selection": (
                {
                    "state_id": choice.state_id,
                    "action_id": choice.action_id,
                    "net_value": choice.net_value,
                    "uncertainty": choice.uncertainty,
                    "explored": choice.explored,
                    "prediction_error": update.prediction_error if update else None,
                }
                if choice is not None else {"mode": "directional_ablation_baseline"}
            ),
            "reward": reward,
            "reward_signal": reward_signal,
            "position": transition.current.position,
            "velocity": transition.current.velocity,
            "goal_position": transition.current.goal_position,
            "reached_goal": transition.reached_goal,
            "terminal": terminal,
            "threshold": threshold,
            "stage": stage.value,
            "neural": neural_outcome,
            "brain_networks": tuple(item.network_id for item in network_cycle.activations),
            "distributed_brain": {
                "sequence": distributed_cycle.sequence,
                "cortical_mean_activity": {
                    name: sum(values) / len(values)
                    for name, values in distributed_cycle.cortical_activity.items()
                },
                "thalamic_gates": distributed_cycle.thalamic_gates,
                "hippocampal": distributed_cycle.hippocampal,
                "basal_ganglia": distributed_cycle.basal_ganglia,
                "cerebellar": distributed_feedback,
            },
            "brain_network_uncertainty": network_cycle.uncertainty,
            "brainstem": {"arousal": arousal_state.level, "sleep_pressure": arousal_state.sleep_pressure, "vigilance": arousal_state.vigilance, "recovery": arousal_state.recovery},
            "brain_support": {"energy": support_state.energy, "oxygen_supply": support_state.oxygen_supply, "perfusion_capacity": support_state.perfusion_capacity, "astrocyte_buffer": support_state.astrocyte_buffer, "metabolic_load": support_state.metabolic_load, "resource_limited": support_state.resource_limited},
            "modulation": {
                "learning_gate": modulation_state.learning_gate,
                "attention_gain": modulation_state.attention_gain,
                "exploration_drive": modulation_state.exploration_drive,
                "consolidation_bias": modulation_state.consolidation_bias,
            },
            "multi_region": {
                k: v for k, v in multi_region_outcome.items() if k != "spiked_indices"
            },
            "multi_region_motor_decode": motor_decode.as_dict(),
            "activity_controller": self.activity_controller.snapshot(),
        }
        observed_spikes = neural_outcome.get("spikes", ())
        spike_ids = (
            [item for item in observed_spikes if isinstance(item, str)]
            if isinstance(observed_spikes, (tuple, list))
            else []
        )
        self.last_activity = {
            "tick": self.tick_index,
            "modality": event.modality.value,
            "spikes": spike_ids,
            "input_intensity": neural_outcome.get("input_intensity", 0.0),
            "weight_change": neural_outcome.get("total_weight_change", 0.0),
            "prediction_error": error,
            "action": action,
            "reward": reward,
        }
        intero_state, affect_state = self.interoception_affect.update(
            reward=reward,
            prediction_error=error,
            novelty=modulation_state.surprise,
            queue_pressure=support_state.metabolic_load,
        )
        raw_conf = max(0.05, min(0.99, 1.0 - min(0.9, abs(error))))
        self.metacognition.observe_outcome(
            domain="sensorimotor",
            predicted_confidence=raw_conf,
            correct=abs(error) <= 0.35 or transition.reached_goal,
            prediction_error=error,
        )
        meta_assessment = self.metacognition.assess(
            domain="sensorimotor",
            raw_confidence=raw_conf,
            evidence_count=max(1, len(ordered_estimates)),
            conflict_score=min(1.0, abs(error)),
            recent_error=error,
        )
        self.lifecycle.record_experience(
            cue_key=f"goal:{round(transition.current.goal_position, 2)}",
            value=f"action:{action}",
            reward=reward,
            surprise=modulation_state.surprise,
        )
        result["interoception_affect"] = {
            "interoception": intero_state.as_dict(),
            "affect": affect_state.as_dict(),
        }
        result["metacognition"] = meta_assessment.as_dict()
        result["lifecycle"] = self.lifecycle.snapshot()
        self.tick_index += 1
        return result

    def run(self, ticks: int) -> tuple[dict[str, object], ...]:
        if isinstance(ticks, bool) or not isinstance(ticks, int) or not 0 <= ticks <= 10_000:
            raise ValueError("ticks must be an integer in [0, 10000]")
        return tuple(self.tick() for _ in range(ticks))

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def advance_sleep_stage(self, stage: SleepStage) -> dict[str, object]:
        """Advance the explicit stage-dependent consolidation model."""
        return self.distributed_brain.sleep_cycle(stage)

    def reset(self) -> None:
        self.memory.episodes.clear()
        self.world.weights[:] = [0.0] * len(self.world.weights)
        self.environment.reset()
        self.working_memory = WorkingMemory(capacity=7)
        self.action_selection.reset()
        self.brain_architecture.reset()
        self.modulation.reset()
        self.brainstem.reset()
        self.support.reset()
        self.hippocampus.reset()
        self.thalamocortical.reset()
        self.distributed_brain.reset()
        self.episodic_replay.reset()
        self.replay_history.clear()
        self.replay_strengthenings = 0
        self.sensory_estimates.clear()
        self.controller.gain = 0.1
        self.cerebellar_controller.reset()
        self.homeostat = Homeostat()
        self.neural_development = _default_neural_development()
        self.multi_region.reset()
        self.activity_controller.reset()
        self.metacognition = MetacognitionEngine()
        self.social_cognition = SocialCognitionEngine()
        self.interoception_affect = InteroceptionAffectRegulator()
        self.executive = ExecutiveControlSystem()
        self.lifecycle = LifecycleConsolidationEngine()
        self.allen_circuit = AllenRoutedMicrocircuit()
        self.last_activity = {}
        self.tick_index, self.episode_count, self.paused = 0, 0, False

    def snapshot(self) -> dict[str, object]:
        development = self.neural_development.snapshot()
        return {
            "tick": self.tick_index,
            "paused": self.paused,
            "position": self.environment.state.position,
            "episodes": len(self.memory.episodes),
            "episode_count": self.episode_count,
            "weights": tuple(self.world.weights),
            "working_memory": self.working_memory.public_state(),
            "working_memory_focus": max(
                (item.salience for item in self.working_memory.context(limit=5)),
                default=0.0,
            ),
            "action_selection": self.action_selection.snapshot(),
            "cerebellar_forward_model": self.cerebellar_controller.snapshot(),
            "stage": development.stage.value,
            "developmental_time": {
                "prenatal_days": development.prenatal_days,
                "postnatal_units": development.postnatal_units,
            },
            "brain_architecture": self.brain_architecture.snapshot(),
            "modulation": self.modulation.snapshot(),
            "brainstem": self.brainstem.snapshot(),
            "brain_support": self.support.snapshot(),
            "hippocampal_memory": self.hippocampus.snapshot(),
            "thalamocortical_circuit": self.thalamocortical.snapshot(),
            "distributed_brain": self.distributed_brain.snapshot(),
            "episodic_replay": self.episodic_replay.snapshot(),
            "replay_strengthenings": self.replay_strengthenings,
            "multisensory": {"retained_modalities": sorted(item.value for item in self.sensory_estimates), "capacity": 5},
            "multi_region": {
                "total_neurons": self.multi_region.total_neurons,
                "region_ids": list(self.multi_region.region_ids),
            },
            "activity_controller": self.activity_controller.snapshot(),
            "metacognition": self.metacognition.learning_progress(),
            "social_cognition": self.social_cognition.snapshot(),
            "interoception_affect": self.interoception_affect.snapshot(),
            "executive": self.executive.snapshot(),
            "lifecycle": self.lifecycle.snapshot(),
            "allen_circuit": self.allen_circuit.snapshot(),
            "neural": {
                "simulation_step": development.simulation_step,
                "neuron_count": development.neuron_count,
                "synapse_count": development.synapse_count,
                "total_spikes": development.total_spikes,
                "experience_count": development.experience_count,
                "mean_conduction_delay_steps": development.mean_conduction_delay_steps,
                "network": self.neural_development.visualization_snapshot(),
                "last_activity": dict(self.last_activity),
            },
        }



def run_integration_ablation_comparison(
    *, ticks: int = 100
) -> tuple[dict[str, object], ...]:
    """Measure end-to-end subsystem ablations on identical deterministic tasks."""
    if isinstance(ticks, bool) or not isinstance(ticks, int) or not 1 <= ticks <= 1_000:
        raise ValueError("ticks must be an integer in [1, 1000]")

    conditions = (
        ("full", OrganismIntegrationConfig()),
        ("attention_disabled", OrganismIntegrationConfig(attention_enabled=False)),
        ("working_memory_disabled", OrganismIntegrationConfig(working_memory_enabled=False)),
        ("episodic_memory_disabled", OrganismIntegrationConfig(episodic_memory_enabled=False)),
        ("neural_substrate_disabled", OrganismIntegrationConfig(neural_substrate_enabled=False)),
        (
            "learned_action_selection_disabled",
            OrganismIntegrationConfig(learned_action_selection_enabled=False),
        ),
    )
    reports: list[dict[str, object]] = []
    for name, config in conditions:
        organism = OrganismLoop(config=config)
        trace = organism.run(ticks)
        snapshot = organism.snapshot()
        neural_spikes = 0
        cortical_spikes = 0
        replay_strengthenings = 0
        attended_items = 0
        attention_weight_total = 0.0
        reward_total = 0.0
        prediction_error_total = 0.0
        for step in trace:
            attended = step.get("attended")
            if isinstance(attended, (tuple, list)):
                attended_items += len(attended)
            sensory_weight = step.get("sensory_attention_weight")
            if attended and isinstance(sensory_weight, (int, float)):
                attention_weight_total += float(sensory_weight)
            neural = step.get("neural")
            if isinstance(neural, dict):
                spikes = neural.get("spikes")
                if isinstance(spikes, (tuple, list)):
                    neural_spikes += len(spikes)
            cortical = step.get("cortical_circuit")
            if isinstance(cortical, dict):
                spikes = cortical.get("spikes")
                if isinstance(spikes, (tuple, list)):
                    cortical_spikes += len(spikes)
            replay = step.get("neural_replay")
            if isinstance(replay, dict):
                replay_strengthenings = max(
                    replay_strengthenings,
                    int(replay.get("strengthenings", 0)),
                )
            reward_value = step.get("reward")
            if isinstance(reward_value, (int, float)):
                reward_total += float(reward_value)
            error_value = step.get("prediction_error")
            if isinstance(error_value, (int, float)):
                prediction_error_total += abs(float(error_value))
        working_memory_state = snapshot.get("working_memory")
        working_memory_items = (
            working_memory_state.get("item_count", 0)
            if isinstance(working_memory_state, dict) else 0
        )
        action_state = snapshot.get("action_selection")
        action_updates = (
            action_state.get("updates", 0)
            if isinstance(action_state, dict) else 0
        )
        reports.append({
            "condition": name,
            "ticks": ticks,
            "cumulative_reward": round(reward_total, 8),
            "mean_absolute_prediction_error": round(prediction_error_total / ticks, 8),
            "neural_spikes": neural_spikes,
            "cortical_spikes": cortical_spikes,
            "neural_replay_strengthenings": replay_strengthenings,
            "attended_items": attended_items,
            "mean_attention_weight": round(attention_weight_total / ticks, 8),
            "working_memory_items": working_memory_items,
            "episodic_memories": snapshot["episodes"],
            "action_learning_updates": action_updates,
        })
    return tuple(reports)
