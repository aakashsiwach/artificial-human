"""Core neural knowledge package (Option C: source-embedded + synaptic plasticity & checkpointing)."""

from artificial_human.neural.knowledge.catalog import (
    NEURAL_KNOWLEDGE_SEED,
    NeuralDomainGroup,
    SourceConcept,
)
from artificial_human.neural.knowledge.engine import (
    CoreNeuralKnowledgeNetwork,
    NeuralConceptUnit,
    NeuralKnowledgeHit,
    SynapticLink,
)

__all__ = [
    "CoreNeuralKnowledgeNetwork",
    "NEURAL_KNOWLEDGE_SEED",
    "NeuralConceptUnit",
    "NeuralDomainGroup",
    "NeuralKnowledgeHit",
    "SourceConcept",
    "SynapticLink",
]
