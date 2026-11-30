"""Multimodal perception bus, speaker-context separation, and sensor health monitoring.

All state is bounded and ephemeral in RAM: raw camera images and raw audio bytes
are never stored here. Only compact numeric statistics, scene-change deltas,
recognized speech transcripts (when consented), and timestamps pass into cognition.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from threading import RLock
from typing import Any, Literal
from uuid import uuid4

SensoryStreamModality = Literal["vision", "audition", "environment"]
ObservationKind = Literal[
    "owner_recognized",
    "person_unknown",
    "scene_changed",
    "visual_frame_stats",
    "camera_unavailable",
    "speech_transcript",
    "acoustic_stats",
    "speaker_changed",
    "mic_lost",
]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _epoch_seconds() -> float:
    return datetime.now(UTC).timestamp()


@dataclass(frozen=True, slots=True)
class ObservationEvent:
    event_id: str
    modality: SensoryStreamModality
    kind: ObservationKind
    source: str
    summary: str
    numeric_features: tuple[float, ...] = ()
    confidence: float = 1.0
    transcript: str | None = None
    speaker_id: str | None = None
    delta_magnitude: float = 0.0
    observed_at: str = field(default_factory=_utc_now)
    observed_epoch: float = field(default_factory=_epoch_seconds)

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["numeric_features"] = list(self.numeric_features)
        return payload


class SpeakerContextManager:
    """Separates speech-to-text transcripts from consented speaker identity tracking."""

    def __init__(self, *, max_speakers: int = 16) -> None:
        self._lock = RLock()
        self._max_speakers = max(2, max_speakers)
        self._enrolled_speakers: dict[str, str] = {}  # speaker_id -> consent_id
        self.active_speaker_id: str | None = None
        self.previous_speaker_id: str | None = None
        self.speaker_changed: bool = False
        self.last_transcript_at: str | None = None

    def enroll_speaker_consent(self, speaker_id: str, consent_id: str) -> None:
        clean_id = speaker_id.strip()
        clean_consent = consent_id.strip()
        if not clean_id or not clean_consent:
            raise ValueError("speaker_id and consent_id are required")
        with self._lock:
            if len(self._enrolled_speakers) >= self._max_speakers and clean_id not in self._enrolled_speakers:
                oldest = next(iter(self._enrolled_speakers))
                self._enrolled_speakers.pop(oldest)
            self._enrolled_speakers[clean_id] = clean_consent

    def revoke_speaker_consent(self, speaker_id: str) -> bool:
        with self._lock:
            removed = self._enrolled_speakers.pop(speaker_id.strip(), None) is not None
            if self.active_speaker_id == speaker_id.strip():
                self.active_speaker_id = None
            return removed

    def update_from_utterance(
        self,
        *,
        speaker_id: str | None,
        consent_id: str | None,
        observed_at: str,
    ) -> bool:
        """Update active speaker only if explicitly consented; return True on speaker change."""
        with self._lock:
            resolved_speaker: str | None = None
            if speaker_id and speaker_id.strip():
                candidate = speaker_id.strip()
                expected_consent = self._enrolled_speakers.get(candidate)
                if expected_consent is not None and (consent_id is None or consent_id == expected_consent):
                    resolved_speaker = candidate
                else:
                    # Speech recognition stays usable even without voice-ID consent.
                    resolved_speaker = "unverified_speaker"
            changed = (
                resolved_speaker is not None
                and self.active_speaker_id is not None
                and resolved_speaker != self.active_speaker_id
            )
            if resolved_speaker is not None:
                self.previous_speaker_id = self.active_speaker_id
                self.active_speaker_id = resolved_speaker
            self.speaker_changed = changed
            self.last_transcript_at = observed_at
            return changed

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active_speaker_id": self.active_speaker_id,
                "previous_speaker_id": self.previous_speaker_id,
                "speaker_changed": self.speaker_changed,
                "enrolled_speaker_count": len(self._enrolled_speakers),
                "last_transcript_at": self.last_transcript_at,
                "voice_id_requires_explicit_consent": True,
            }


@dataclass(slots=True)
class ModalityHealthState:
    modality: SensoryStreamModality
    available: bool = False
    permission_granted: bool = False
    last_event_at: str | None = None
    last_event_epoch: float | None = None
    last_kind: str | None = None
    last_error: str | None = None
    events_received: int = 0
    silent_intervals: int = 0
    unavailable_reports: int = 0


class PerceptionHealthMonitor:
    """Tracks live connectivity, staleness, silence, and permission losses per modality."""

    def __init__(self, *, stale_after_seconds: float = 20.0) -> None:
        self._lock = RLock()
        self.stale_after_seconds = max(1.0, float(stale_after_seconds))
        self._states: dict[SensoryStreamModality, ModalityHealthState] = {
            "vision": ModalityHealthState("vision"),
            "audition": ModalityHealthState("audition"),
            "environment": ModalityHealthState("environment"),
        }

    def mark_active(
        self,
        modality: SensoryStreamModality,
        *,
        kind: str,
        observed_at: str,
        observed_epoch: float,
        silent: bool = False,
    ) -> None:
        with self._lock:
            st = self._states[modality]
            st.available = True
            st.permission_granted = True
            st.last_event_at = observed_at
            st.last_event_epoch = observed_epoch
            st.last_kind = kind
            st.last_error = None
            st.events_received += 1
            if silent:
                st.silent_intervals += 1
            else:
                st.silent_intervals = 0

    def mark_unavailable(
        self,
        modality: SensoryStreamModality,
        *,
        reason: str,
        permission_denied: bool = False,
        observed_at: str | None = None,
    ) -> None:
        with self._lock:
            st = self._states[modality]
            st.available = False
            if permission_denied:
                st.permission_granted = False
            st.last_error = reason.strip() or "sensor unavailable"
            st.last_kind = "unavailable"
            st.unavailable_reports += 1
            if observed_at:
                st.last_event_at = observed_at

    def snapshot(self, *, now_epoch: float | None = None) -> dict[str, Any]:
        now = _epoch_seconds() if now_epoch is None else now_epoch
        with self._lock:
            out: dict[str, Any] = {}
            for modality, st in self._states.items():
                age: float | None = (
                    round(max(0.0, now - st.last_event_epoch), 2)
                    if st.last_event_epoch is not None
                    else None
                )
                if st.last_error:
                    status = "unavailable"
                elif not st.available or st.last_event_epoch is None:
                    status = "offline"
                elif age is not None and age > self.stale_after_seconds:
                    status = "stale"
                else:
                    status = "active"
                out[modality] = {
                    "status": status,
                    "available": st.available and status != "stale",
                    "permission_granted": st.permission_granted,
                    "seconds_since_last_event": age,
                    "last_event_at": st.last_event_at,
                    "last_kind": st.last_kind,
                    "last_error": st.last_error,
                    "events_received": st.events_received,
                    "silent_intervals": st.silent_intervals,
                    "unavailable_reports": st.unavailable_reports,
                }
            return out


class MultimodalPerceptionHub:
    """Unified ephemeral multimodal sensory hub bridging browser sensors -> cognition."""

    def __init__(
        self,
        *,
        max_events: int = 128,
        scene_delta_threshold: float = 0.08,
        stale_after_seconds: float = 20.0,
    ) -> None:
        self._lock = RLock()
        self._events: deque[ObservationEvent] = deque(maxlen=max(16, max_events))
        self.scene_delta_threshold = max(0.01, float(scene_delta_threshold))
        self.speaker_context = SpeakerContextManager()
        self.health = PerceptionHealthMonitor(stale_after_seconds=stale_after_seconds)
        self._last_vision_vector: tuple[float, ...] | None = None
        self.latest_vision: ObservationEvent | None = None
        self.latest_audition: ObservationEvent | None = None

    def record_vision(
        self,
        *,
        features: tuple[float, ...],
        source: str,
        confidence: float = 0.9,
        observed_epoch: float | None = None,
    ) -> ObservationEvent:
        now_iso = _utc_now()
        now_epoch = _epoch_seconds() if observed_epoch is None else observed_epoch
        with self._lock:
            delta = 0.0
            if self._last_vision_vector is not None and len(self._last_vision_vector) == len(features) and features:
                delta = round(
                    sum(abs(a - b) for a, b in zip(features, self._last_vision_vector, strict=False))
                    / len(features),
                    4,
                )
            self._last_vision_vector = tuple(float(v) for v in features)

            if source == "browser_local_owner_recognized":
                kind: ObservationKind = "owner_recognized"
                summary = "Local browser face match recognized the creator/owner (numeric features only)."
            elif source in {"browser_local_unknown_person", "browser_local_person_present_unverified"}:
                kind = "person_unknown"
                summary = "Camera detected an active human presence that does not match an enrolled face profile."
            elif delta >= self.scene_delta_threshold:
                kind = "scene_changed"
                summary = f"Camera scene luminance changed noticeably (delta={delta:.3f})."
            else:
                kind = "visual_frame_stats"
                summary = f"Camera active with steady numeric luminance stats (delta={delta:.3f})."

            event = ObservationEvent(
                event_id=f"obs-{uuid4().hex[:12]}",
                modality="vision",
                kind=kind,
                source=source,
                summary=summary,
                numeric_features=tuple(round(float(v), 4) for v in features),
                confidence=round(float(confidence), 4),
                delta_magnitude=delta,
                observed_at=now_iso,
                observed_epoch=now_epoch,
            )
            self._events.append(event)
            self.latest_vision = event
            self.health.mark_active(
                "vision",
                kind=kind,
                observed_at=now_iso,
                observed_epoch=now_epoch,
            )
            return event

    def record_audition_transcript(
        self,
        *,
        transcript: str,
        acoustic_features: tuple[float, ...],
        source: str,
        confidence: float = 0.9,
        speaker_id: str | None = None,
        voice_consent_id: str | None = None,
        observed_epoch: float | None = None,
    ) -> ObservationEvent:
        now_iso = _utc_now()
        now_epoch = _epoch_seconds() if observed_epoch is None else observed_epoch
        cleaned = " ".join(transcript.strip().split())
        with self._lock:
            speaker_changed = self.speaker_context.update_from_utterance(
                speaker_id=speaker_id,
                consent_id=voice_consent_id,
                observed_at=now_iso,
            )
            kind: ObservationKind = "speaker_changed" if speaker_changed else "speech_transcript"
            event = ObservationEvent(
                event_id=f"obs-{uuid4().hex[:12]}",
                modality="audition",
                kind=kind,
                source=source,
                summary=f"Recognized speech ({len(cleaned)} chars): {cleaned[:160]}",
                numeric_features=tuple(round(float(v), 4) for v in acoustic_features),
                confidence=round(float(confidence), 4),
                transcript=cleaned,
                speaker_id=self.speaker_context.active_speaker_id,
                observed_at=now_iso,
                observed_epoch=now_epoch,
            )
            self._events.append(event)
            self.latest_audition = event
            self.health.mark_active(
                "audition",
                kind=kind,
                observed_at=now_iso,
                observed_epoch=now_epoch,
                silent=False,
            )
            return event

    def record_audition_stats(
        self,
        *,
        features: tuple[float, ...],
        source: str,
        confidence: float = 0.85,
        observed_epoch: float | None = None,
    ) -> ObservationEvent:
        now_iso = _utc_now()
        now_epoch = _epoch_seconds() if observed_epoch is None else observed_epoch
        rms = float(features[0]) if features else 0.0
        silent = rms < 0.01
        with self._lock:
            event = ObservationEvent(
                event_id=f"obs-{uuid4().hex[:12]}",
                modality="audition",
                kind="acoustic_stats",
                source=source,
                summary=f"Microphone numeric stats (rms={rms:.3f}, silent={silent}).",
                numeric_features=tuple(round(float(v), 4) for v in features),
                confidence=round(float(confidence), 4),
                observed_at=now_iso,
                observed_epoch=now_epoch,
            )
            self._events.append(event)
            self.latest_audition = event
            self.health.mark_active(
                "audition",
                kind="acoustic_stats",
                observed_at=now_iso,
                observed_epoch=now_epoch,
                silent=silent,
            )
            return event

    def report_sensor_unavailable(
        self,
        *,
        modality: SensoryStreamModality,
        reason: str,
        permission_denied: bool = False,
        source: str = "browser_sensor_health",
    ) -> ObservationEvent:
        now_iso = _utc_now()
        now_epoch = _epoch_seconds()
        kind: ObservationKind = "camera_unavailable" if modality == "vision" else "mic_lost"
        with self._lock:
            self.health.mark_unavailable(
                modality,
                reason=reason,
                permission_denied=permission_denied,
                observed_at=now_iso,
            )
            event = ObservationEvent(
                event_id=f"obs-{uuid4().hex[:12]}",
                modality=modality,
                kind=kind,
                source=source,
                summary=f"{modality} unavailable: {reason.strip() or 'lost signal'}",
                confidence=1.0,
                observed_at=now_iso,
                observed_epoch=now_epoch,
            )
            self._events.append(event)
            if modality == "vision":
                self.latest_vision = event
            elif modality == "audition":
                self.latest_audition = event
            return event

    def recent_events(self, *, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._events)[-max(1, limit):]
        items.reverse()
        return [item.as_dict() for item in items]

    def cognitive_context_summary(self, *, now_epoch: float | None = None) -> dict[str, Any]:
        with self._lock:
            return {
                "health": self.health.snapshot(now_epoch=now_epoch),
                "speaker_context": self.speaker_context.snapshot(),
                "latest_vision": self.latest_vision.as_dict() if self.latest_vision else None,
                "latest_audition": self.latest_audition.as_dict() if self.latest_audition else None,
                "recent_observations": self.recent_events(limit=6),
            }


__all__ = [
    "ModalityHealthState",
    "MultimodalPerceptionHub",
    "ObservationEvent",
    "ObservationKind",
    "PerceptionHealthMonitor",
    "SensoryStreamModality",
    "SpeakerContextManager",
]
