from __future__ import annotations

import pytest

from artificial_human.neural.local_media import LocalMediaAdapter, VideoFrame
from artificial_human.neural.sensory import (
    PermissionDeniedError,
    RetentionPolicy,
    SensoryModality,
    SensoryProvenance,
)


def adapter(*, max_events: int = 8) -> LocalMediaAdapter:
    result = LocalMediaAdapter()
    for modality in (SensoryModality.VISION, SensoryModality.AUDITION):
        result.grant(
            modality,
            purpose="explicit local media perception test",
            granted_at=0,
            expires_at=100,
            explicit_consent=True,
            retention=RetentionPolicy.SESSION,
            max_events=max_events,
        )
    return result


def test_image_is_encoded_to_compact_features_and_raw_bytes_are_not_retained() -> None:
    media = adapter()
    rgb = bytes([255, 0, 0] * 16)
    percept = media.ingest_image(rgb, width=4, height=4, timestamp=1)
    assert percept.modality is SensoryModality.VISION
    assert percept.provenance is SensoryProvenance.LOCAL_CAPTURE
    assert percept.code.feature_count == 18
    assert media.pipeline.retained_count == 1
    assert not hasattr(percept, "rgb24")


def test_audio_pcm_is_downsampled_and_encoded() -> None:
    media = adapter()
    pcm = b"".join((sample).to_bytes(2, "little", signed=True) for sample in (0, 1000, -1000, 2000))
    percept = media.ingest_audio(pcm, sample_rate_hz=16_000, timestamp=2)
    assert percept.modality is SensoryModality.AUDITION
    assert percept.provenance is SensoryProvenance.LOCAL_CAPTURE
    assert percept.code.feature_count == 4


def test_video_frames_are_ordered_and_encoded_individually() -> None:
    media = adapter(max_events=2)
    frames = (
        VideoFrame(bytes([0, 0, 0] * 4), 2, 2, 1),
        VideoFrame(bytes([255, 255, 255] * 4), 2, 2, 2),
    )
    percepts = media.ingest_video(frames)
    assert [item.timestamp for item in percepts] == [1, 2]
    assert all(item.modality is SensoryModality.VISION for item in percepts)


def test_media_capture_requires_explicit_permission() -> None:
    media = LocalMediaAdapter()
    with pytest.raises(PermissionDeniedError):
        media.ingest_image(bytes([0, 0, 0] * 4), width=2, height=2, timestamp=1)


def test_revocation_purges_session_percepts_and_blocks_new_media() -> None:
    media = adapter()
    media.ingest_image(bytes([0, 0, 0] * 4), width=2, height=2, timestamp=1)
    assert media.pipeline.retained_count == 1
    media.revoke(SensoryModality.VISION)
    assert media.pipeline.retained_count == 0
    with pytest.raises(PermissionDeniedError):
        media.ingest_image(bytes([0, 0, 0] * 4), width=2, height=2, timestamp=2)


@pytest.mark.parametrize(
    "args",
    [
        (b"", 2, 2),
        (b"short", 2, 2),
        (bytes(3 * 2 * 2), 0, 2),
        (bytes(3 * 2 * 2), 2, 2),
    ],
)
def test_image_input_is_strictly_validated(args: tuple[bytes, int, int]) -> None:
    with pytest.raises(ValueError):
        LocalMediaAdapter.image_features(args[0], args[1], args[2])


def test_audio_and_video_limits_are_enforced() -> None:
    with pytest.raises(ValueError):
        LocalMediaAdapter.audio_features(b"\x00", sample_rate_hz=16_000)
    with pytest.raises(ValueError):
        LocalMediaAdapter.audio_features(b"\x00\x00", sample_rate_hz=1)
    media = adapter(max_events=8)
    frames = (
        VideoFrame(bytes([0, 0, 0] * 4), 2, 2, 2),
        VideoFrame(bytes([0, 0, 0] * 4), 2, 2, 1),
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        media.ingest_video(frames)
