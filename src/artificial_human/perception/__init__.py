"""Consent-gated perception baselines and pluggable learned model adapters.

See ``docs/SEMANTIC_PERCEPTION.md``. Outputs are predicted evidence; default
encoders are transparent baselines and learned providers must be injected.
"""

from artificial_human.perception.audio import (
    AudioAnalysis,
    CallableSpeechRecognizer,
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
from artificial_human.perception.vision import (
    HeuristicVisionEncoder,
    SemanticVisionEncoder,
    SemanticVisionProvider,
    VisualScene,
)

__all__ = [
    "AudioAnalysis",
    "BindingResult",
    "CallableSpeechRecognizer",
    "HeuristicAudioEncoder",
    "HeuristicVisionEncoder",
    "PerceptionLimits",
    "PerceptionService",
    "PerceptualObservation",
    "RateLimited",
    "SemanticVisionEncoder",
    "SemanticVisionProvider",
    "SpeechRecognizer",
    "UnavailableSpeechRecognizer",
    "VideoAnalyser",
    "VideoAnalysis",
    "VisualScene",
]
