"""Local media adapters for explicitly supplied image, audio and video data.

The module never opens a camera or microphone and never performs network I/O.
A browser/device adapter must obtain explicit permission and pass one bounded
frame or PCM buffer here. Only compact numeric features enter the sensory
pipeline; raw media bytes are not retained.
"""
from __future__ import annotations

from dataclasses import dataclass

from artificial_human.neural.sensory import (
    EncodedPercept,
    RetentionPolicy,
    SensoryEvent,
    SensoryModality,
    SensoryPermissionLedger,
    SensoryPipeline,
    SensoryProvenance,
)


_MAX_IMAGE_BYTES = 3 * 1024 * 1024
_MAX_AUDIO_BYTES = 512 * 1024
_MAX_DIMENSION = 1024
_MAX_VIDEO_FRAMES = 64


@dataclass(frozen=True, slots=True)
class VideoFrame:
    rgb24: bytes
    width: int
    height: int
    timestamp: int


class LocalMediaAdapter:
    """Convert local raw media buffers into permission-gated sensory percepts."""

    def __init__(self, *, ledger: SensoryPermissionLedger | None = None) -> None:
        self.ledger = ledger or SensoryPermissionLedger()
        self.pipeline = SensoryPipeline(ledger=self.ledger)

    def grant(
        self,
        modality: SensoryModality,
        *,
        purpose: str,
        granted_at: int,
        expires_at: int,
        explicit_consent: bool,
        retention: RetentionPolicy = RetentionPolicy.EPHEMERAL,
        max_events: int = 128,
    ) -> None:
        self.ledger.grant(
            modality,
            purpose=purpose,
            granted_at=granted_at,
            expires_at=expires_at,
            retention=retention,
            max_events=max_events,
            max_samples=256,
            explicit_consent=explicit_consent,
        )

    def revoke(self, modality: SensoryModality) -> None:
        self.pipeline.revoke(modality)

    @staticmethod
    def _validate_image(rgb24: bytes, width: int, height: int) -> None:
        if not isinstance(rgb24, bytes):
            raise TypeError("image must be immutable RGB24 bytes")
        if (
            isinstance(width, bool) or not isinstance(width, int)
            or isinstance(height, bool) or not isinstance(height, int)
            or not 1 <= width <= _MAX_DIMENSION
            or not 1 <= height <= _MAX_DIMENSION
        ):
            raise ValueError("image dimensions must be in [1, 1024]")
        expected = width * height * 3
        if expected > _MAX_IMAGE_BYTES or len(rgb24) != expected:
            raise ValueError("RGB24 byte length does not match bounded image dimensions")

    @staticmethod
    def image_features(rgb24: bytes, width: int, height: int) -> tuple[float, ...]:
        """Return 4x4 luminance means plus horizontal/vertical contrast features."""
        LocalMediaAdapter._validate_image(rgb24, width, height)
        luminance: list[float] = []
        for y in range(height):
            row = y * width * 3
            for x in range(width):
                offset = row + x * 3
                red, green, blue = rgb24[offset:offset + 3]
                luminance.append((0.2126 * red + 0.7152 * green + 0.0722 * blue) / 255.0)

        means: list[float] = []
        for gy in range(4):
            y0, y1 = gy * height // 4, max(gy * height // 4 + 1, (gy + 1) * height // 4)
            for gx in range(4):
                x0, x1 = gx * width // 4, max(gx * width // 4 + 1, (gx + 1) * width // 4)
                values = [
                    luminance[y * width + x]
                    for y in range(y0, min(height, y1))
                    for x in range(x0, min(width, x1))
                ]
                means.append(sum(values) / len(values))
        horizontal = sum(abs(b - a) for a, b in zip(means, means[1:], strict=False)) / 15
        vertical = sum(
            abs(means[(row + 1) * 4 + col] - means[row * 4 + col])
            for row in range(3) for col in range(4)
        ) / 12
        return tuple(means) + (horizontal, vertical)

    def ingest_image(
        self, rgb24: bytes, *, width: int, height: int, timestamp: int,
        confidence: float = 1.0,
    ) -> EncodedPercept:
        features = self.image_features(rgb24, width, height)
        event = SensoryEvent(
            SensoryModality.VISION, features, timestamp, confidence,
            SensoryProvenance.LOCAL_CAPTURE,
        )
        return self.pipeline.ingest(event)

    @staticmethod
    def audio_features(pcm16le: bytes, *, sample_rate_hz: int) -> tuple[float, ...]:
        """Downsample signed PCM16 mono into at most 256 normalized amplitudes."""
        if not isinstance(pcm16le, bytes) or not pcm16le or len(pcm16le) > _MAX_AUDIO_BYTES:
            raise ValueError("audio must be non-empty PCM16 bytes no larger than 512 KiB")
        if len(pcm16le) % 2:
            raise ValueError("PCM16 data must contain complete 16-bit samples")
        if (
            isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int)
            or not 8_000 <= sample_rate_hz <= 192_000
        ):
            raise ValueError("sample_rate_hz must be in [8000, 192000]")
        count = len(pcm16le) // 2
        bucket_count = min(256, count)
        features: list[float] = []
        for bucket in range(bucket_count):
            start = bucket * count // bucket_count
            end = max(start + 1, (bucket + 1) * count // bucket_count)
            total = 0
            for index in range(start, min(count, end)):
                sample = int.from_bytes(pcm16le[index * 2:index * 2 + 2], "little", signed=True)
                total += sample
            average = total / (min(count, end) - start)
            features.append(average / 32768.0)
        return tuple(features)

    def ingest_audio(
        self, pcm16le: bytes, *, sample_rate_hz: int, timestamp: int,
        confidence: float = 1.0,
    ) -> EncodedPercept:
        features = self.audio_features(pcm16le, sample_rate_hz=sample_rate_hz)
        event = SensoryEvent(
            SensoryModality.AUDITION, features, timestamp, confidence,
            SensoryProvenance.LOCAL_CAPTURE,
        )
        return self.pipeline.ingest(event)

    def ingest_video(
        self, frames: tuple[VideoFrame, ...] | list[VideoFrame], *,
        confidence: float = 1.0,
    ) -> tuple[EncodedPercept, ...]:
        """Encode a bounded, timestamp-ordered video clip as independent frames."""
        if not isinstance(frames, (tuple, list)) or not 1 <= len(frames) <= _MAX_VIDEO_FRAMES:
            raise ValueError("video must contain 1..64 frames")
        timestamps = [frame.timestamp for frame in frames]
        if timestamps != sorted(set(timestamps)):
            raise ValueError("video frame timestamps must be strictly increasing")
        return tuple(
            self.ingest_image(
                frame.rgb24, width=frame.width, height=frame.height,
                timestamp=frame.timestamp, confidence=confidence,
            )
            for frame in frames
        )
