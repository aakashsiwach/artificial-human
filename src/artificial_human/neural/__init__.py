"""Deterministic, in-memory neural simulation primitives."""

from artificial_human.neural.neuron_taxonomy import (
    BrainRegion,
    FunctionalType,
    StructuralType,
    Neurotransmitter,
    PopulationEstimate,
    NeuronProfile,
    NeuronTaxonomy,
    REFERENCE_TOTAL_NEURONS,
    REGIONAL_POPULATIONS,
    CHEMICAL_POPULATION_ESTIMATES,
    FUNCTIONAL_GROUP_DESCRIPTIONS,
    STRUCTURAL_TYPE_DESCRIPTIONS,
    NEUROTRANSMITTER_DESCRIPTIONS,
    cortical_chemical_reference,
    validate_profiles,
)

from artificial_human.neural.adaptive_control import (
    AdaptiveControlComparison,
    AdaptiveForwardController,
    ForwardMotorCommand,
    run_adaptive_control_comparison,
)

from artificial_human.neural.action_selection import (
    ActionChoice,
    ActionLearningUpdate,
    ActionSelectionCircuit,
    ActionSelectionEvaluation,
    ActionSpec,
    SafeActionSpace,
    run_action_selection_comparison,
)
from artificial_human.neural.circuits import build_recurrent_microcircuit
from artificial_human.neural.simulation import (
    LIFNeuron,
    LIFParameters,
    NeuronSnapshot,
    NeuralSimulation,
    NeuralSimulationState,
    SimulationCapacityError,
    Polarity,
    SimulationSnapshot,
    SimulationStep,
    Synapse,
)
from artificial_human.neural.population import (
    FeatureVectorBaselineEncoder,
    OneHotBaselineEncoder,
    PopulationAssociativeMemory,
    PopulationCode,
    PopulationEncoder,
    PopulationProjector,
    run_population_coding_comparison,
)
from artificial_human.neural.sensory import (
    AlignedPercepts,
    AuditionEncoder,
    EncodedPercept,
    InteroceptionEncoder,
    PermissionDeniedError,
    ProprioceptionEncoder,
    RetentionPolicy,
    SensoryEncoderSuite,
    SensoryEvent,
    SensoryModality,
    SensoryPermission,
    SensoryPermissionLedger,
    SensoryPipeline,
    SensoryProvenance,
    TouchEncoder,
    VestibularEncoder,
    VisionEncoder,
    project_percept,
)
from artificial_human.neural.integration import (
    MultisensoryComparison,
    MultisensoryEstimate,
    MultisensoryIntegrator,
    MultisensoryParameters,
    SensoryEstimate,
    estimate_from_percept,
    project_integrated_state,
    run_multisensory_comparison,
)
from artificial_human.neural.world_model import (
    PredictionError,
    PredictiveWorldModel,
    RecoveryEvaluation,
    WorldModelComparison,
    WorldPrediction,
    WorldState,
    run_world_model_comparison,
)
from artificial_human.neural.body_environment import (
    BodyState,
    BodyTransition,
    BodyTrace,
    ClosedLoopTaskResult,
    SimulatedBodyEnvironment,
    run_closed_loop_task,
)

from artificial_human.neural.homeostasis import (
    HomeostaticController,
    HomeostasisParameters,
    HomeostasisSnapshot,
    InternalModulatorySignals,
    run_homeostasis_comparison,
)

__all__ = [
    "BrainRegion", "FunctionalType", "StructuralType", "Neurotransmitter",
    "PopulationEstimate", "NeuronProfile", "NeuronTaxonomy",
    "REFERENCE_TOTAL_NEURONS", "REGIONAL_POPULATIONS",
    "CHEMICAL_POPULATION_ESTIMATES", "FUNCTIONAL_GROUP_DESCRIPTIONS",
    "STRUCTURAL_TYPE_DESCRIPTIONS", "NEUROTRANSMITTER_DESCRIPTIONS",
    "cortical_chemical_reference", "validate_profiles",
    "ActionSpec", "SafeActionSpace", "ActionChoice", "ActionLearningUpdate",
    "ActionSelectionCircuit", "ActionSelectionEvaluation",
    "run_action_selection_comparison",
    "AdaptiveForwardController", "ForwardMotorCommand",
    "AdaptiveControlComparison", "run_adaptive_control_comparison",
    "LIFNeuron", "LIFParameters", "NeuronSnapshot", "NeuralSimulation",
    "NeuralSimulationState", "Polarity", "SimulationCapacityError",
    "SimulationSnapshot", "SimulationStep", "Synapse",
    "build_recurrent_microcircuit", "HomeostaticController",
    "HomeostasisParameters", "HomeostasisSnapshot", "InternalModulatorySignals",
    "run_homeostasis_comparison",
    "BodyState", "BodyTransition", "BodyTrace", "ClosedLoopTaskResult",
    "SimulatedBodyEnvironment", "run_closed_loop_task",
    "PopulationCode", "PopulationEncoder", "OneHotBaselineEncoder",
    "FeatureVectorBaselineEncoder", "PopulationAssociativeMemory",
    "PopulationProjector", "run_population_coding_comparison",
    "SensoryModality", "SensoryProvenance", "RetentionPolicy", "SensoryEvent",
    "SensoryPermission", "SensoryPermissionLedger", "PermissionDeniedError",
    "EncodedPercept", "AlignedPercepts", "SensoryEncoderSuite", "SensoryPipeline",
    "VisionEncoder", "AuditionEncoder", "TouchEncoder", "VestibularEncoder",
    "ProprioceptionEncoder", "InteroceptionEncoder", "project_percept",
    "SensoryEstimate", "MultisensoryParameters", "MultisensoryEstimate",
    "MultisensoryIntegrator", "MultisensoryComparison", "estimate_from_percept",
    "project_integrated_state", "run_multisensory_comparison",
    "WorldState", "WorldPrediction", "PredictionError", "PredictiveWorldModel",
    "RecoveryEvaluation", "WorldModelComparison", "run_world_model_comparison",
]
