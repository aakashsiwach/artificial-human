"""Consent-gated perception → attention → prediction error → memory → runtime.

Every input goes through :class:`LocalMediaAdapter` first, which enforces the
explicit, time-bounded, budgeted grant for its modality, so this layer can
never bypass consent. On top of it, this service enforces:

* frame-rate limits per modality (and within video clips);
* bounded retention: derived observations only, in a capped deque; raw bytes
  are never stored;
* revocation: future input is blocked, and both observations and any
  episodic memories derived from that modality are purged;
* session end: everything derived in the session is cleared.

It also computes:

* per-modality prediction error against an exponential running prediction
  of compact scene features, which sets memory salience;
* cross-modal binding of audio onsets with visual events in a temporal
  window, with reliability (confidence) weighting and explicit
  missing-modality reporting. Temporal-coincidence binding is a simplified
  form of the audiovisual temporal binding window (Wallace & Stevenson, 2014,
  *Neuropsychologia* 64:105).

Writing to episodic memory requires an owner ID and a personal-memory consent
ID. Without them, nothing is written.
"""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from artificial_human.memory.cognitive import InMemoryCognitiveMemory
from artificial_human.neural.local_media import LocalMediaAdapter, VideoFrame
from artificial_human.neural.organism_loop import Modality, SensoryEvent
from artificial_human.neural.sensory import SensoryModality
from artificial_human.perception.audio import AudioAnalysis, AudioEncoder, HeuristicAudioEncoder
from artificial_human.perception.video import VideoAnalyser, VideoAnalysis
from artificial_human.perception.vision import HeuristicVisionEncoder, VisionEncoder, VisualScene


class RateLimited(RuntimeError):
    """Input arrived faster than the configured frame-rate limit."""


@dataclass(frozen=True, slots=True)
class PerceptualObservation:
    observation_id: str
    modality: str  # vision | audition | video
    timestamp: int
    description: str
    features: tuple[float, ...]
    prediction_error: float | None
    salience: float
    confidence: float
    encoder: str
    analysis: dict[str, Any]
    memory_trace_id: str | None = None
    runtime_accepted: bool | None = None
    evidence: str = "predicted"


@dataclass(frozen=True, slots=True)
class BoundEvent:
    audio_ms: int
    visual_ms: int
    delta_ms: int
    fused_ms: float
    weighted_confidence: float
    visual_kind: str


@dataclass(frozen=True, slots=True)
class BindingResult:
    window_ms: int
    bound: tuple[BoundEvent, ...]
    unbound_audio_ms: tuple[int, ...]
    unbound_visual_ms: tuple[int, ...]
    missing_modalities: tuple[str, ...]


@dataclass(slots=True)
class _Predictor:
    alpha: float = 0.5
    state: list[float] | None = None

    def observe(self, features: Sequence[float]) -> float | None:
        if self.state is None or len(self.state) != len(features):
            self.state = list(features)
            return None
        error = sum(abs(f - p) for f, p in zip(features, self.state, strict=True)) / len(features)
        self.state = [p + self.alpha * (f - p) for f, p in zip(features, self.state, strict=True)]
        return error


def _clip(value: float) -> float:
    return max(0.0, min(1.0, value))


def vision_features(scene: VisualScene) -> tuple[float, ...]:
    largest = max((o.area_fraction for o in scene.objects), default=0.0)
    return (_clip(len(scene.objects) / 8), scene.brightness, _clip(scene.edge_density * 4),
            _clip(largest * 4))


def audio_features(analysis: AudioAnalysis) -> tuple[float, ...]:
    return (_clip((analysis.loudness_dbfs + 60) / 60), analysis.tonal_fraction(),
            _clip(len(analysis.onsets_ms) / 8))


def video_features(analysis: VideoAnalysis) -> tuple[float, ...]:
    mean_motion = sum(analysis.motion_energy) / max(1, len(analysis.motion_energy))
    return (_clip(mean_motion * 10), _clip(len(analysis.scene_cuts) / 4),
            _clip(len(analysis.tracks) / 8))


@dataclass(slots=True)
class PerceptionLimits:
    max_vision_fps: float = 10.0
    max_video_fps: float = 30.0
    min_audio_interval_ms: int = 100
    capacity: int = 64

    def __post_init__(self) -> None:
        if self.max_vision_fps <= 0 or self.max_video_fps <= 0 or self.capacity < 1:
            raise ValueError("perception limits must be positive")


@dataclass(slots=True)
class PerceptionService:
    adapter: LocalMediaAdapter
    session_id: str
    memory: InMemoryCognitiveMemory | None = None
    owner_id: str | None = None
    memory_consent_id: str | None = None
    runtime: Any | None = None  # ContinuousOrganismRuntime (duck-typed submit_event)
    vision: VisionEncoder = field(default_factory=HeuristicVisionEncoder)
    audio: AudioEncoder = field(default_factory=HeuristicAudioEncoder)
    limits: PerceptionLimits = field(default_factory=PerceptionLimits)
    _observations: deque[PerceptualObservation] = field(init=False)
    _predictors: dict[str, _Predictor] = field(init=False)
    _last: dict[str, int] = field(init=False)
    _ids: Any = field(init=False)

    def __post_init__(self) -> None:
        if not self.session_id.strip():
            raise ValueError("session_id is required")
        if self.memory is not None and not (self.owner_id and self.memory_consent_id):
            raise ValueError("writing perceptual memories needs owner_id and memory_consent_id")
        self._observations = deque(maxlen=self.limits.capacity)
        self._predictors = {}
        self._last = {}
        self._ids = itertools.count(1)

    # ---------------------------------------------------------------- input
    def perceive_image(self, rgb24: bytes, *, width: int, height: int, timestamp: int,
                       confidence: float = 1.0) -> PerceptualObservation:
        self._rate_check("vision", timestamp, 1000 / self.limits.max_vision_fps)
        self.adapter.ingest_image(rgb24, width=width, height=height, timestamp=timestamp,
                                  confidence=confidence)
        scene = self.vision.analyse(rgb24, width, height)
        focus_conf = next((o.confidence for o in scene.objects
                           if o.object_id == scene.attention_focus), 0.5)
        return self._record("vision", timestamp, scene.describe(), vision_features(scene),
                            confidence * focus_conf, f"{scene.encoder}@{scene.encoder_version}",
                            scene.as_dict(), Modality.VISION,
                            tags=("vision", scene.label, *{o.colour for o in scene.objects}))

    def perceive_audio(self, pcm16le: bytes, *, sample_rate_hz: int, timestamp: int,
                       confidence: float = 1.0) -> PerceptualObservation:
        self._rate_check("audition", timestamp, self.limits.min_audio_interval_ms)
        self.adapter.ingest_audio(pcm16le, sample_rate_hz=sample_rate_hz, timestamp=timestamp,
                                  confidence=confidence)
        analysis = self.audio.analyse(pcm16le, sample_rate_hz)
        seg_conf = sum(s.confidence for s in analysis.segments) / len(analysis.segments)
        return self._record("audition", timestamp, analysis.describe(), audio_features(analysis),
                            confidence * seg_conf,
                            f"{analysis.encoder}@{analysis.encoder_version}", analysis.as_dict(),
                            Modality.AUDITION,
                            tags=("audition", *{s.label for s in analysis.segments}))

    def perceive_video(self, frames: Sequence[VideoFrame], *,
                       confidence: float = 1.0) -> PerceptualObservation:
        if len(frames) >= 2:
            gaps = [b.timestamp - a.timestamp for a, b in zip(frames, frames[1:], strict=False)]
            if min(gaps) < 1000 / self.limits.max_video_fps:
                raise RateLimited("video frame rate exceeds the configured limit")
        self.adapter.ingest_video(list(frames), confidence=confidence)  # consent + budget
        analysis = VideoAnalyser(self.vision).analyse(frames)
        return self._record("video", frames[0].timestamp, analysis.describe(),
                            video_features(analysis), confidence * 0.8, analysis.encoder,
                            analysis.as_dict(), Modality.VISION,
                            tags=("video", *{t.colour for t in analysis.tracks}))

    # -------------------------------------------------------------- binding
    def bind(self, *, window_ms: int = 100) -> BindingResult:
        if window_ms < 0:
            raise ValueError("window_ms must be non-negative")
        audio_events: list[tuple[int, float]] = []
        visual_events: list[tuple[int, float, str]] = []
        for obs in self._observations:
            if obs.modality == "audition":
                audio_events.extend((obs.timestamp + round(onset), obs.confidence)
                                    for onset in obs.analysis["onsets_ms"])
            elif obs.modality == "video":
                visual_events.extend((e["timestamp"], obs.confidence, e["kind"])
                                     for e in obs.analysis["events"]
                                     if e["kind"] in {"appear", "scene_cut", "motion_onset"})
            elif obs.analysis.get("objects"):
                visual_events.append((obs.timestamp, obs.confidence, "image"))
        bound: list[BoundEvent] = []
        used: set[int] = set()
        unbound_audio: list[int] = []
        for a_ms, a_conf in sorted(audio_events):
            options = [(abs(v[0] - a_ms), i) for i, v in enumerate(visual_events)
                       if i not in used and abs(v[0] - a_ms) <= window_ms]
            if not options:
                unbound_audio.append(a_ms)
                continue
            _, index = min(options)
            used.add(index)
            v_ms, v_conf, kind = visual_events[index]
            total = a_conf + v_conf
            fused = (a_ms * a_conf + v_ms * v_conf) / total if total else (a_ms + v_ms) / 2
            bound.append(BoundEvent(a_ms, v_ms, v_ms - a_ms, round(fused, 3),
                                    round(total / 2, 4), kind))
        missing = tuple(name for name, events in (("audition", audio_events),
                                                  ("vision", visual_events)) if not events)
        return BindingResult(
            window_ms=window_ms, bound=tuple(bound), unbound_audio_ms=tuple(unbound_audio),
            unbound_visual_ms=tuple(v[0] for i, v in enumerate(visual_events) if i not in used),
            missing_modalities=missing,
        )

    # ---------------------------------------------------------- consent/state
    def revoke(self, modality: SensoryModality) -> int:
        """Revoke a modality; purge its observations and derived memories."""
        self.adapter.revoke(modality)
        names = {"vision", "video"} if modality is SensoryModality.VISION else {modality.value}
        return self._purge(lambda obs: obs.modality in names)

    def end_session(self) -> int:
        self.adapter.pipeline.clear_session()
        self._predictors.clear()
        self._last.clear()
        return self._purge(lambda obs: True)

    def observations(self) -> list[PerceptualObservation]:
        return list(self._observations)

    def snapshot(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "observations": len(self._observations),
            "capacity": self.limits.capacity,
            "encoders": {"vision": f"{self.vision.name}@{self.vision.version}",
                         "audio": f"{self.audio.name}@{self.audio.version}"},
            "memory_writes_enabled": self.memory is not None,
            "raw_media_retained": False,
            "evidence": "predicted",
        }

    # ------------------------------------------------------------- internals
    def _rate_check(self, key: str, timestamp: int, min_interval: float) -> None:
        last = self._last.get(key)
        if last is not None and timestamp - last < min_interval:
            raise RateLimited(f"{key} input exceeds the configured rate limit")

    def _purge(self, predicate: Any) -> int:
        removed = [obs for obs in self._observations if predicate(obs)]
        if self.memory is not None:
            for obs in removed:
                if obs.memory_trace_id is not None:
                    self.memory.episodic.forget_source(f"perception:{self.session_id}:"
                                                       f"{obs.observation_id}")
        self._observations = deque((o for o in self._observations if not predicate(o)),
                                   maxlen=self.limits.capacity)
        return len(removed)

    def _record(self, modality: str, timestamp: int, description: str,
                features: tuple[float, ...], confidence: float, encoder: str,
                analysis: dict[str, Any], runtime_modality: Modality,
                tags: tuple[str, ...]) -> PerceptualObservation:
        self._last[modality] = timestamp
        error = self._predictors.setdefault(modality, _Predictor()).observe(features)
        salience = 0.5 if error is None else _clip(0.3 + 0.7 * min(1.0, error * 4))
        observation_id = f"obs-{next(self._ids)}"
        trace_id: str | None = None
        if self.memory is not None and self.owner_id and self.memory_consent_id:
            trace = self.memory.episodic.store(
                owner_id=self.owner_id, consent_id=self.memory_consent_id,
                source_id=f"perception:{self.session_id}:{observation_id}",
                context_id=f"perception-session:{self.session_id}",
                content=description, occurred_at=timestamp,
                tags=(*tags, "perception", "predicted"), salience=salience,
            )
            trace_id = trace.id
        accepted: bool | None = None
        if self.runtime is not None:
            values = (*features, salience, 0.0 if error is None else _clip(error))
            accepted = bool(self.runtime.submit_event(SensoryEvent(
                runtime_modality, tuple(float(v) for v in values), timestamp,
                _clip(confidence))))
        observation = PerceptualObservation(
            observation_id=observation_id, modality=modality, timestamp=timestamp,
            description=description, features=features, prediction_error=error,
            salience=salience, confidence=_clip(confidence), encoder=encoder,
            analysis=analysis, memory_trace_id=trace_id, runtime_accepted=accepted,
        )
        self._observations.append(observation)
        return observation


def contains_raw_bytes(value: Any) -> bool:
    """True if any bytes object is reachable from ``value`` (retention audit)."""
    if isinstance(value, bytes | bytearray | memoryview):
        return True
    if isinstance(value, dict):
        return any(contains_raw_bytes(v) for v in value.values())
    if isinstance(value, list | tuple | set | deque):
        return any(contains_raw_bytes(v) for v in value)
    if hasattr(value, "__dataclass_fields__"):
        return any(contains_raw_bytes(getattr(value, name)) for name in value.__dataclass_fields__)
    return False
