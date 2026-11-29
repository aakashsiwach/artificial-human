from __future__ import annotations

import pytest

from artificial_human.memory.cognitive import InMemoryCognitiveMemory
from artificial_human.neural.local_media import LocalMediaAdapter, VideoFrame
from artificial_human.neural.sensory import PermissionDeniedError, SensoryModality
from artificial_human.perception import (
    HeuristicAudioEncoder,
    HeuristicVisionEncoder,
    PerceptionService,
    RateLimited,
    VideoAnalyser,
)
from artificial_human.perception.audio import CallableSpeechRecognizer, Transcript
from artificial_human.perception.vision import SemanticVisionEncoder
from artificial_human.perception.benchmark import (
    DEV_SEEDS,
    evaluate_audio,
    evaluate_binding,
    evaluate_video,
    evaluate_vision,
    render_audio,
    render_scene,
    render_video,
)
from artificial_human.perception.service import contains_raw_bytes
from artificial_human.runtime import ContinuousOrganismRuntime

RED_LEFT_BLUE_RIGHT = [
    {"colour": "red", "shape": "disc", "size": 12, "x0": 6, "y0": 18},
    {"colour": "blue", "shape": "rectangle", "size": 10, "x0": 44, "y0": 4},
]


def _adapter(*modalities: SensoryModality, max_events: int = 128) -> LocalMediaAdapter:
    adapter = LocalMediaAdapter()
    for modality in modalities:
        adapter.grant(modality, purpose="test perception", granted_at=0, expires_at=1_000_000,
                      explicit_consent=True, max_events=max_events)
    return adapter


def _scene(objects=RED_LEFT_BLUE_RIGHT, background=(20, 20, 20)) -> bytes:
    return render_scene(0, objects=objects, background=background)[0]


def _tone(pitch=440.0, lead_ms=200, tone_ms=200) -> bytes:
    return render_audio(0, segments=[
        {"label": "silence", "duration_ms": lead_ms, "pitch_hz": None, "amplitude": 0.0},
        {"label": "tonal", "duration_ms": tone_ms, "pitch_hz": pitch, "amplitude": 0.5},
    ])[0]


# ------------------------------------------------------------------ vision


def test_vision_finds_objects_attributes_relations_and_focus() -> None:
    scene = HeuristicVisionEncoder().analyse(_scene(), 64, 48)
    assert [(o.colour, o.shape) for o in scene.objects] == [("red", "rounded"),
                                                            ("blue", "rectangular")]
    red, blue = scene.objects
    assert red.centroid[0] < blue.centroid[0]
    relations = {(r.subject, r.relation, r.obj) for r in scene.relations}
    assert (red.object_id, "left_of", blue.object_id) in relations
    assert (blue.object_id, "above", red.object_id) in relations
    assert scene.attention_focus == red.object_id  # larger, similar contrast
    assert scene.evidence == "predicted" and scene.label == "multiple_objects"
    assert "red rounded object" in scene.describe()
    assert "red left of blue" in scene.describe()


def test_empty_scene_and_containment() -> None:
    empty = HeuristicVisionEncoder().analyse(_scene(objects=[]), 64, 48)
    assert empty.objects == () and empty.attention_focus is None and empty.label == "empty"
    nested = render_scene(0, background=(10, 10, 10), objects=[
        {"colour": "white", "shape": "rectangle", "size": 30, "x0": 10, "y0": 8},
        {"colour": "red", "shape": "rectangle", "size": 8, "x0": 21, "y0": 19},
    ])[0]
    scene = HeuristicVisionEncoder().analyse(nested, 64, 48)
    assert sorted(o.colour for o in scene.objects) == ["red", "white"]
    white = next(o for o in scene.objects if o.colour == "white")
    red = next(o for o in scene.objects if o.colour == "red")
    assert (white.object_id, "contains", red.object_id) in {
        (r.subject, r.relation, r.obj) for r in scene.relations}


def test_large_images_are_downsampled_for_bounded_analysis() -> None:
    big = bytes([30, 30, 30]) * (640 * 480)
    scene = HeuristicVisionEncoder().analyse(big, 640, 480)
    assert scene.width == 640 and scene.objects == ()


# ------------------------------------------------------------------- audio


def test_audio_segments_pitch_onsets_and_no_fake_transcript() -> None:
    analysis = HeuristicAudioEncoder().analyse(_tone(440.0), 16_000)
    assert [s.label for s in analysis.segments] == ["silence", "tonal"]
    assert analysis.segments[1].pitch_hz == pytest.approx(440.0, rel=0.02)
    assert analysis.onsets_ms == (200.0,)
    assert analysis.transcript.status == "unavailable" and analysis.transcript.text is None
    noise, _ = render_audio(1, segments=[
        {"label": "noise", "duration_ms": 200, "pitch_hz": None, "amplitude": 0.4}])
    assert {s.label for s in HeuristicAudioEncoder().analyse(noise, 16_000).segments} == {"noise"}


def test_speech_recognizer_is_pluggable_and_labelled_predicted() -> None:
    class FakeRecognizer:
        name = "fake-asr"

        def transcribe(self, samples, sample_rate_hz):
            return Transcript("ok", "hello", self.name)

    analysis = HeuristicAudioEncoder(FakeRecognizer()).analyse(_tone(), 16_000)
    assert analysis.transcript.text == "hello"
    assert analysis.transcript.evidence == "predicted"


# ------------------------------------------------------------------- video


def test_video_cut_tracks_and_direction() -> None:
    frames, truth = render_video(3)
    result = VideoAnalyser().analyse(frames)
    assert list(result.scene_cuts) == [truth["cut_ms"]]
    assert len(result.tracks) == 2
    moving = next(t for t in result.tracks if t.colour == truth["moving_colour"])
    assert (moving.displacement[0] > 0) == (truth["direction"] == "right")
    kinds = {e.kind for e in result.events}
    assert {"appear", "move", "scene_cut", "disappear"} <= kinds
    assert truth["direction"] in result.describe()


def test_video_sampling_is_bounded() -> None:
    frames, _ = render_video(1, frames=40, interval_ms=40)
    result = VideoAnalyser(max_frames=8).analyse(frames)
    assert len(result.sampled_timestamps) == 8
    assert result.sampled_timestamps[0] == 0 and result.sampled_timestamps[-1] == 39 * 40
    with pytest.raises(ValueError):
        VideoAnalyser(max_frames=100)


# --------------------------------------------------------- consent/limits


def test_perception_requires_explicit_consent() -> None:
    service = PerceptionService(LocalMediaAdapter(), session_id="s")
    with pytest.raises(PermissionDeniedError):
        service.perceive_image(_scene(), width=64, height=48, timestamp=0)
    with pytest.raises(PermissionDeniedError):
        service.perceive_audio(_tone(), sample_rate_hz=16_000, timestamp=0)
    assert service.observations() == []


def test_event_budget_and_rate_limits_are_enforced() -> None:
    service = PerceptionService(_adapter(SensoryModality.VISION, max_events=2), session_id="s")
    service.perceive_image(_scene(), width=64, height=48, timestamp=0)
    with pytest.raises(RateLimited):
        service.perceive_image(_scene(), width=64, height=48, timestamp=50)  # > 10 fps
    service.perceive_image(_scene(), width=64, height=48, timestamp=100)
    with pytest.raises(PermissionDeniedError, match="budget"):
        service.perceive_image(_scene(), width=64, height=48, timestamp=200)
    fast = [VideoFrame(_scene(), 64, 48, t) for t in (0, 10, 20)]
    with pytest.raises(RateLimited):
        PerceptionService(_adapter(SensoryModality.VISION), session_id="v").perceive_video(fast)


def test_raw_media_is_never_retained() -> None:
    service = PerceptionService(_adapter(SensoryModality.VISION, SensoryModality.AUDITION),
                                session_id="s")
    service.perceive_image(_scene(), width=64, height=48, timestamp=0)
    service.perceive_audio(_tone(), sample_rate_hz=16_000, timestamp=0)
    service.perceive_video(render_video(2)[0])
    assert not contains_raw_bytes(service.observations())
    assert service.snapshot()["raw_media_retained"] is False
    assert all(o.evidence == "predicted" for o in service.observations())


# --------------------------------------------- prediction, memory, runtime


def test_prediction_error_drives_salience() -> None:
    service = PerceptionService(_adapter(SensoryModality.VISION), session_id="s")
    first = service.perceive_image(_scene(), width=64, height=48, timestamp=0)
    same = service.perceive_image(_scene(), width=64, height=48, timestamp=100)
    changed = service.perceive_image(_scene(objects=[], background=(240, 240, 240)),
                                     width=64, height=48, timestamp=200)
    assert first.prediction_error is None and first.salience == 0.5
    assert same.prediction_error == 0.0
    assert changed.prediction_error is not None and changed.prediction_error > 0.1
    assert changed.salience > same.salience


def test_percepts_reach_episodic_memory_and_revocation_purges_them() -> None:
    memory = InMemoryCognitiveMemory()
    service = PerceptionService(
        _adapter(SensoryModality.VISION, SensoryModality.AUDITION), session_id="s1",
        memory=memory, owner_id="owner", memory_consent_id="consent-1",
    )
    image = service.perceive_image(_scene(), width=64, height=48, timestamp=0)
    audio = service.perceive_audio(_tone(), sample_rate_hz=16_000, timestamp=0)
    assert image.memory_trace_id and audio.memory_trace_id
    recalled = memory.episodic.retrieve("owner", "red rounded object")
    assert recalled and recalled[0].id == image.memory_trace_id
    assert "predicted" in recalled[0].tags
    assert memory.episodic.retrieve("other-owner", "red rounded object") == ()
    assert service.revoke(SensoryModality.VISION) == 1
    assert memory.episodic.retrieve("owner", "red rounded object") == ()
    assert memory.episodic.retrieve("owner", "tonal")  # audio memory remains
    with pytest.raises(PermissionDeniedError):
        service.perceive_image(_scene(), width=64, height=48, timestamp=500)
    assert service.end_session() == 1
    assert memory.episodic.retrieve("owner", "tonal") == ()


def test_memory_writes_require_owner_and_consent() -> None:
    with pytest.raises(ValueError, match="memory_consent_id"):
        PerceptionService(LocalMediaAdapter(), session_id="s", memory=InMemoryCognitiveMemory(),
                          owner_id="owner")


def test_percepts_are_projected_into_the_organism_runtime() -> None:
    runtime = ContinuousOrganismRuntime()
    service = PerceptionService(_adapter(SensoryModality.VISION), session_id="s",
                                runtime=runtime)
    observation = service.perceive_image(_scene(), width=64, height=48, timestamp=0)
    assert observation.runtime_accepted is True
    tick = runtime.tick()
    assert tick is not None


# ---------------------------------------------------------------- binding


def test_audiovisual_binding_window_and_missing_modality() -> None:
    result = evaluate_binding((0, 60, 250, -400))
    assert [t["bound"] for t in result["trials"]] == [True, True, False, False]
    only_vision = PerceptionService(_adapter(SensoryModality.VISION), session_id="s")
    only_vision.perceive_image(_scene(), width=64, height=48, timestamp=0)
    binding = only_vision.bind()
    assert binding.bound == () and binding.missing_modalities == ("audition",)


# -------------------------------------------------------------- benchmark


def test_benchmark_baselines_and_ablation_on_dev_seeds() -> None:
    seeds = DEV_SEEDS[:6]
    vision = evaluate_vision(seeds)
    shuffled = evaluate_vision(seeds, shuffle=True)
    assert vision["count_accuracy"] == 1.0 and vision["colour_accuracy"] == 1.0
    assert shuffled["detection_recall"] == 0.0  # spatial structure is required
    audio = evaluate_audio(seeds[:3])
    assert audio["frame_label_accuracy"] > audio["within_clip_majority_label_baseline"]
    noisy = evaluate_audio(seeds[:3], background_noise=0.05)
    assert noisy["frame_label_accuracy"] < audio["frame_label_accuracy"]  # known failure mode
    assert evaluate_video(seeds[:2])["exact_cut_accuracy"] == 1.0


def test_pluggable_semantic_vision_provider_adds_predicted_object_categories() -> None:
    class Provider:
        name = "test-detector"
        version = "1"

        def predict(self, rgb24, width, height):
            return [{"label": "cup", "bbox": [0.05, 0.3, 0.35, 0.8], "confidence": 0.93}]

    scene = SemanticVisionEncoder(Provider()).analyse(_scene(), 64, 48)
    assert len(scene.objects) == 1
    assert scene.objects[0].category == "cup"
    assert scene.objects[0].confidence == pytest.approx(0.93)
    assert scene.evidence == "predicted"
    assert "cup" in scene.describe()


def test_semantic_vision_provider_output_is_bounded_and_validated() -> None:
    class InvalidProvider:
        name = "invalid"
        version = "1"

        def predict(self, rgb24, width, height):
            return [{"label": "object", "bbox": [0.8, 0.2, 0.1, 0.9], "confidence": 0.9}]

    with pytest.raises(ValueError, match="bbox"):
        SemanticVisionEncoder(InvalidProvider()).analyse(_scene(), 64, 48)


def test_callable_speech_recognizer_uses_injected_provider_without_fabrication() -> None:
    recognizer = CallableSpeechRecognizer(
        lambda samples, sample_rate: "recognized words",
        name="test-asr",
    )
    analysis = HeuristicAudioEncoder(recognizer=recognizer).analyse(_tone(), 16_000)
    assert analysis.transcript == Transcript("ok", "recognized words", "test-asr")

    unavailable = CallableSpeechRecognizer(lambda samples, rate: None, name="empty-asr")
    empty_analysis = HeuristicAudioEncoder(recognizer=unavailable).analyse(_tone(), 16_000)
    assert empty_analysis.transcript.status == "unavailable"
    assert empty_analysis.transcript.text is None


def test_semantic_categories_survive_temporal_video_tracking() -> None:
    class Provider:
        name = "video-detector"
        version = "1"

        def predict(self, rgb24, width, height):
            return [{"label": "vehicle", "bbox": [0.1, 0.2, 0.4, 0.6], "confidence": 0.9}]

    frames, _ = render_video(3, frames=6)
    analysis = VideoAnalyser(vision=SemanticVisionEncoder(Provider())).analyse(frames)
    assert analysis.tracks
    assert all(track.category == "vehicle" for track in analysis.tracks)
    assert any(event.kind == "appear" and event.detail == "vehicle" for event in analysis.events)
    assert all(track["category"] == "vehicle" for track in analysis.as_dict()["tracks"])
