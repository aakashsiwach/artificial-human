"""Consent-gated semantic perception baselines (vision, audio, video, binding).

See ``docs/SEMANTIC_PERCEPTION.md``. All outputs are ``predicted`` labels from
transparent, dependency-free encoders. They are not learned recognisers.
"""

from artificial_human.perception.audio import (
    AudioAnalysis,
    HeuristicAudioEncoder,
    SpeechRecognizer,
    UnavailableSpeechRecognizer,
)
from artificial_human.perception.service import (
    BindingResult,
    PerceptionLimits,
    PerceptionService,
    PerceptualObservation,
    RateLimited,
)
from artificial_human.perception.video import VideoAnalyser, VideoAnalysis
from artificial_human.perception.vision import HeuristicVisionEncoder, VisualScene

__all__ = [
    "AudioAnalysis",
    "BindingResult",
    "HeuristicAudioEncoder",
    "HeuristicVisionEncoder",
    "PerceptionLimits",
    "PerceptionService",
    "PerceptualObservation",
    "RateLimited",
    "SpeechRecognizer",
    "UnavailableSpeechRecognizer",
    "VideoAnalyser",
    "VideoAnalysis",
    "VisualScene",
]
