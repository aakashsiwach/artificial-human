"""Dependency-free baseline audio analysis: segmentation, pitch, onsets.

Frames of 20 ms are classified as ``silence`` (RMS below about -40 dBFS),
``tonal`` (strong normalised autocorrelation at the period implied by the
zero-crossing rate) or ``noise`` (energetic but aperiodic). Consecutive frames
are merged into segments, and silence→sound transitions are onsets. This is a
transparent baseline: periodicity-based pitch follows classic autocorrelation
methods (e.g. de Cheveigné & Kawahara, 2002, *JASA* 111:1917 describes the
limits of such estimators). It is not a sound-event classifier for natural
audio.

Speech recognition is a separate, pluggable :class:`SpeechRecognizer`. No model
is bundled, so the default reports ``unavailable`` rather than inventing a
transcript. Speaker identification is not implemented by design.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

FRAME_MS = 20
MAX_ANALYSED_FRAMES = 400
SILENCE_RMS = 0.01
TONAL_PERIODICITY = 0.7


def decode_pcm16(pcm16le: bytes) -> list[float]:
    if len(pcm16le) % 2:
        raise ValueError("PCM16 data must contain complete samples")
    return [int.from_bytes(pcm16le[i:i + 2], "little", signed=True) / 32768.0
            for i in range(0, len(pcm16le), 2)]


@dataclass(frozen=True, slots=True)
class AudioFrame:
    start_ms: float
    rms: float
    zero_crossing_rate: float
    periodicity: float
    pitch_hz: float | None
    label: str


@dataclass(frozen=True, slots=True)
class AudioSegment:
    start_ms: float
    end_ms: float
    label: str
    mean_rms: float
    pitch_hz: float | None
    confidence: float

    def as_dict(self) -> dict[str, Any]:
        return {"start_ms": round(self.start_ms, 2), "end_ms": round(self.end_ms, 2),
                "label": self.label, "mean_rms": round(self.mean_rms, 5),
                "pitch_hz": None if self.pitch_hz is None else round(self.pitch_hz, 2),
                "confidence": round(self.confidence, 4)}


@dataclass(frozen=True, slots=True)
class Transcript:
    status: str  # "unavailable" | "ok"
    text: str | None
    recognizer: str
    evidence: str = "predicted"


class SpeechRecognizer(Protocol):
    name: str

    def transcribe(self, samples: list[float], sample_rate_hz: int) -> Transcript: ...


class UnavailableSpeechRecognizer:
    """Default: no on-device ASR model is installed, so nothing is transcribed."""

    name = "none"

    def transcribe(self, samples: list[float], sample_rate_hz: int) -> Transcript:
        return Transcript("unavailable", None, self.name)


@dataclass(frozen=True, slots=True)
class AudioAnalysis:
    encoder: str
    encoder_version: str
    sample_rate_hz: int
    duration_ms: float
    loudness_dbfs: float
    segments: tuple[AudioSegment, ...]
    onsets_ms: tuple[float, ...]
    frames_analysed: int
    transcript: Transcript
    evidence: str = "predicted"

    def tonal_fraction(self) -> float:
        total = sum(s.end_ms - s.start_ms for s in self.segments) or 1.0
        return sum(s.end_ms - s.start_ms for s in self.segments if s.label == "tonal") / total

    def describe(self) -> str:
        parts = [f"{s.label}{'' if s.pitch_hz is None else f' {s.pitch_hz:.0f} Hz'}"
                 for s in self.segments if s.label != "silence"]
        return "audio: " + (", ".join(parts) if parts else "silence")

    def as_dict(self) -> dict[str, Any]:
        return {
            "encoder": self.encoder, "encoder_version": self.encoder_version,
            "evidence": self.evidence, "sample_rate_hz": self.sample_rate_hz,
            "duration_ms": round(self.duration_ms, 2),
            "loudness_dbfs": round(self.loudness_dbfs, 2),
            "segments": [s.as_dict() for s in self.segments],
            "onsets_ms": [round(o, 2) for o in self.onsets_ms],
            "frames_analysed": self.frames_analysed,
            "transcript": {"status": self.transcript.status, "text": self.transcript.text,
                           "recognizer": self.transcript.recognizer},
            "description": self.describe(),
        }


class AudioEncoder(Protocol):
    name: str
    version: str

    def analyse(self, pcm16le: bytes, sample_rate_hz: int) -> AudioAnalysis: ...


class HeuristicAudioEncoder:
    name = "frame-periodicity-segmenter"
    version = "1"

    def __init__(self, recognizer: SpeechRecognizer | None = None, *,
                 noise_floor_factor: float | None = None) -> None:
        # ``noise_floor_factor`` (opt-in): silence threshold becomes
        # max(SILENCE_RMS, min(factor x 10th-percentile frame RMS, 0.05)).
        if noise_floor_factor is not None and not noise_floor_factor > 0:
            raise ValueError("noise_floor_factor must be positive")
        self.recognizer = recognizer or UnavailableSpeechRecognizer()
        self.noise_floor_factor = noise_floor_factor

    @staticmethod
    def _frame(samples: list[float], start: int, size: int, rate: int,
               silence_rms: float = SILENCE_RMS) -> AudioFrame:
        chunk = samples[start:start + size]
        rms = math.sqrt(sum(v * v for v in chunk) / len(chunk))
        crossings = sum(1 for a, b in zip(chunk, chunk[1:], strict=False) if (a < 0) != (b < 0))
        zcr = crossings / max(1, len(chunk) - 1)
        periodicity, pitch = 0.0, None
        if rms >= silence_rms and zcr > 0:
            guess = max(2, round(2 / zcr))  # samples per period for a sinusoid
            energy = sum(v * v for v in chunk) or 1e-12
            best = (0.0, guess)
            for lag in range(max(2, guess - 3), min(len(chunk) // 2, guess + 4)):
                corr = sum(chunk[i] * chunk[i + lag] for i in range(len(chunk) - lag))
                norm = corr / energy * len(chunk) / (len(chunk) - lag)
                if norm > best[0]:
                    best = (norm, lag)
            periodicity = max(0.0, min(1.0, best[0]))
            pitch = rate / best[1] if periodicity >= TONAL_PERIODICITY else None
        label = "silence" if rms < silence_rms else "tonal" if pitch is not None else "noise"
        return AudioFrame(start * 1000 / rate, rms, zcr, periodicity, pitch, label)

    def analyse(self, pcm16le: bytes, sample_rate_hz: int) -> AudioAnalysis:
        samples = decode_pcm16(pcm16le)
        if not samples:
            raise ValueError("audio is empty")
        size = max(8, sample_rate_hz * FRAME_MS // 1000)
        total_frames = max(1, len(samples) // size)
        stride = max(1, math.ceil(total_frames / MAX_ANALYSED_FRAMES))
        starts = range(0, total_frames, stride)
        threshold = SILENCE_RMS
        if self.noise_floor_factor is not None:
            energies = sorted(
                math.sqrt(sum(v * v for v in samples[i * size:(i + 1) * size]) / size)
                for i in starts)
            floor = energies[len(energies) // 10]
            threshold = max(SILENCE_RMS, min(self.noise_floor_factor * floor, 0.05))
        frames = [self._frame(samples, index * size, size, sample_rate_hz, threshold)
                  for index in starts]
        step_ms = FRAME_MS * stride
        segments: list[AudioSegment] = []
        run: list[AudioFrame] = []

        def close(run: list[AudioFrame]) -> None:
            pitches = [f.pitch_hz for f in run if f.pitch_hz is not None]
            agreement = sum(1 for f in run if f.label == run[0].label) / len(run)
            segments.append(AudioSegment(
                start_ms=run[0].start_ms, end_ms=run[-1].start_ms + step_ms,
                label=run[0].label, mean_rms=sum(f.rms for f in run) / len(run),
                pitch_hz=sorted(pitches)[len(pitches) // 2] if pitches else None,
                confidence=agreement * min(1.0, len(run) / 3),
            ))

        for frame in frames:
            if run and frame.label != run[-1].label:
                close(run)
                run = []
            run.append(frame)
        close(run)
        onsets = tuple(b.start_ms for a, b in zip(segments, segments[1:], strict=False)
                       if a.label == "silence" and b.label != "silence")
        if segments[0].label != "silence":
            onsets = (segments[0].start_ms, *onsets)
        rms_all = math.sqrt(sum(v * v for v in samples) / len(samples))
        return AudioAnalysis(
            encoder=self.name, encoder_version=self.version, sample_rate_hz=sample_rate_hz,
            duration_ms=len(samples) * 1000 / sample_rate_hz,
            loudness_dbfs=20 * math.log10(max(rms_all, 1e-9)),
            segments=tuple(segments), onsets_ms=onsets, frames_analysed=len(frames),
            transcript=self.recognizer.transcribe(samples, sample_rate_hz),
        )


class CallableSpeechRecognizer:
    """Adapter for an explicitly configured local or remote speech model.

    The provider returns transcript text or None. No provider is called unless
    the application injects it; the default recognizer remains unavailable.
    """

    def __init__(
        self,
        transcribe_fn: Callable[[list[float], int], str | None],
        *,
        name: str,
        max_characters: int = 2_000,
    ) -> None:
        if not name.strip() or not 1 <= max_characters <= 20_000:
            raise ValueError("recognizer name and transcript bound are required")
        self.transcribe_fn = transcribe_fn
        self.name = name
        self.max_characters = max_characters

    def transcribe(self, samples: list[float], sample_rate_hz: int) -> Transcript:
        if not samples or isinstance(sample_rate_hz, bool) or sample_rate_hz < 1:
            raise ValueError("speech recognition requires samples and a positive sample rate")
        result = self.transcribe_fn(samples, sample_rate_hz)
        if result is None:
            return Transcript("unavailable", None, self.name)
        if not isinstance(result, str) or len(result) > self.max_characters:
            raise ValueError("speech provider returned an invalid or oversized transcript")
        if not result.strip():
            return Transcript("unavailable", None, self.name)
        return Transcript("ok", result.strip(), self.name)
