"""Neuroscience-informed, explicitly computational cognitive systems."""

from artificial_human.cognition.architecture import CognitiveArchitecture, CognitiveCycle
from artificial_human.cognition.curiosity import (
    CuriosityCandidate,
    CuriosityEngine,
    SocialDialoguePolicy,
)
from artificial_human.cognition.multimodal import (
    MultimodalPerceptionHub,
    ObservationEvent,
    PerceptionHealthMonitor,
    SpeakerContextManager,
)

__all__ = [
    "CognitiveArchitecture",
    "CognitiveCycle",
    "CuriosityCandidate",
    "CuriosityEngine",
    "MultimodalPerceptionHub",
    "ObservationEvent",
    "PerceptionHealthMonitor",
    "SocialDialoguePolicy",
    "SpeakerContextManager",
]
