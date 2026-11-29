"""Procedural, labelled perception benchmark with baselines and ablations.

Stimuli are generated from seeds, so ground truth is exact and no media files
or personal data are needed. Two seed ranges are used:

* ``dev`` seeds (0–29) may be inspected while developing;
* ``eval`` seeds (1000–1059) are reported but never used to set encoder
  thresholds. Thresholds are the encoder defaults, fixed before evaluation.

The stimuli are simple: flat backgrounds, solid shapes, pure tones and white
noise. Good scores here show the pipeline works end to end. They do **not**
show natural-image, natural-sound or speech performance.
"""

from __future__ import annotations

import math
import random
import struct
from collections import Counter
from collections.abc import Sequence
from typing import Any

from artificial_human.neural.local_media import VideoFrame
from artificial_human.perception.audio import HeuristicAudioEncoder
from artificial_human.perception.video import VideoAnalyser
from artificial_human.perception.vision import PALETTE, HeuristicVisionEncoder

DEV_SEEDS = tuple(range(30))
EVAL_SEEDS = tuple(range(1000, 1060))
OBJECT_COLOURS = ("red", "green", "blue", "yellow", "cyan", "magenta", "orange", "white")


# ------------------------------------------------------------------ stimuli


def render_scene(seed: int, *, width: int = 64, height: int = 48,
                 background: tuple[int, int, int] | None = None,
                 objects: Sequence[dict[str, Any]] | None = None,
                 pixel_noise: float = 0.0,
                 ) -> tuple[bytes, list[dict[str, Any]]]:
    rng = random.Random(seed)
    bg = background or (rng.randint(5, 40), rng.randint(5, 40), rng.randint(5, 40))
    canvas = [list(bg) for _ in range(width * height)]
    placed: list[tuple[int, int, int, int]] = []
    specs: list[dict[str, Any]] = []
    if objects is None:
        colours = rng.sample(OBJECT_COLOURS, k=rng.randint(0, 3))
        for colour in colours:
            for _ in range(200):
                size = rng.randint(8, 14)
                x0, y0 = rng.randint(1, width - size - 1), rng.randint(1, height - size - 1)
                box = (x0 - 2, y0 - 2, x0 + size + 2, y0 + size + 2)
                if all(box[2] <= p[0] or box[0] >= p[2] or box[3] <= p[1] or box[1] >= p[3]
                       for p in placed):
                    placed.append(box)
                    specs.append({"colour": colour, "shape": rng.choice(["rectangle", "disc"]),
                                  "x0": x0, "y0": y0, "size": size})
                    break
    else:
        specs = [dict(o) for o in objects]
    truth: list[dict[str, Any]] = []
    for spec in specs:
        rgb_fill = PALETTE[spec["colour"]]
        x0, y0, size = spec["x0"], spec["y0"], spec["size"]
        cx, cy, radius = x0 + size / 2, y0 + size / 2, size / 2
        xs: list[int] = []
        ys: list[int] = []
        for y in range(y0, y0 + size):
            for x in range(x0, x0 + size):
                inside = spec["shape"] == "rectangle" or \
                    (x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= radius ** 2
                if inside and 0 <= x < width and 0 <= y < height:
                    canvas[y * width + x] = list(rgb_fill)
                    xs.append(x)
                    ys.append(y)
        truth.append({"colour": spec["colour"], "shape": spec["shape"],
                      "centroid": ((sum(xs) / len(xs) + 0.5) / width,
                                   (sum(ys) / len(ys) + 0.5) / height)})
    if pixel_noise > 0:
        noise_rng = random.Random(seed + 7_919)
        canvas = [[max(0, min(255, round(v + noise_rng.gauss(0, pixel_noise)))) for v in px]
                  for px in canvas]
    return bytes(v for pixel in canvas for v in pixel), truth


def shuffle_pixels(rgb24: bytes, seed: int) -> bytes:
    pixels = [rgb24[i:i + 3] for i in range(0, len(rgb24), 3)]
    random.Random(seed).shuffle(pixels)
    return b"".join(pixels)


def _pcm(samples: Sequence[float]) -> bytes:
    return b"".join(struct.pack("<h", max(-32768, min(32767, round(v * 32767))))
                    for v in samples)


def render_audio(seed: int, *, sample_rate_hz: int = 16_000,
                 segments: Sequence[dict[str, Any]] | None = None,
                 background_noise: float = 0.0,
                 ) -> tuple[bytes, list[dict[str, Any]]]:
    rng = random.Random(seed)
    if segments is None:
        labels: list[str] = []
        for _ in range(rng.randint(3, 5)):
            options = [x for x in ("silence", "tonal", "noise") if not labels or x != labels[-1]]
            labels.append(rng.choice(options))
        segments = [{"label": label, "duration_ms": rng.randint(6, 20) * 20,
                     "pitch_hz": rng.uniform(200, 900) if label == "tonal" else None,
                     "amplitude": rng.uniform(0.3, 0.6)} for label in labels]
    samples: list[float] = []
    truth: list[dict[str, Any]] = []
    t_ms = 0.0
    for seg in segments:
        count = sample_rate_hz * seg["duration_ms"] // 1000
        for i in range(count):
            if seg["label"] == "tonal":
                samples.append(seg["amplitude"] * math.sin(2 * math.pi * seg["pitch_hz"]
                                                           * i / sample_rate_hz))
            elif seg["label"] == "noise":
                samples.append(seg["amplitude"] * rng.uniform(-1, 1))
            else:
                samples.append(0.0)
        truth.append({"label": seg["label"], "start_ms": t_ms,
                      "end_ms": t_ms + seg["duration_ms"], "pitch_hz": seg.get("pitch_hz")})
        t_ms += seg["duration_ms"]
    if background_noise > 0:
        noise_rng = random.Random(seed + 104_729)
        samples = [v + background_noise * noise_rng.uniform(-1, 1) for v in samples]
    return _pcm(samples), truth


def render_video(seed: int, *, frames: int = 12, interval_ms: int = 100,
                 width: int = 64, height: int = 48) -> tuple[list[VideoFrame], dict[str, Any]]:
    """A disc moves horizontally, then a scene cut shows a new static object."""
    rng = random.Random(seed)
    cut = frames // 2
    first, second = rng.sample(OBJECT_COLOURS, k=2)
    direction = rng.choice([-1, 1])
    start_x = 6 if direction > 0 else width - 18
    step = max(1, min(5, (width - 30) // max(1, cut)))  # keep the disc on screen
    bg_a = (rng.randint(5, 30), rng.randint(5, 30), rng.randint(5, 30))
    bg_b = (rng.randint(150, 200), rng.randint(150, 200), rng.randint(150, 200))
    video: list[VideoFrame] = []
    for index in range(frames):
        if index < cut:
            spec = {"colour": first, "shape": "disc", "size": 12, "y0": 18,
                    "x0": start_x + direction * index * step}
            rgb, _ = render_scene(seed, width=width, height=height, background=bg_a,
                                  objects=[spec])
        else:
            spec = {"colour": second, "shape": "rectangle", "size": 10, "x0": 27, "y0": 19}
            rgb, _ = render_scene(seed, width=width, height=height, background=bg_b,
                                  objects=[spec])
        video.append(VideoFrame(rgb, width, height, index * interval_ms))
    return video, {"cut_ms": cut * interval_ms, "moving_colour": first,
                   "direction": "right" if direction > 0 else "left", "tracks": 2}


# --------------------------------------------------------------- evaluation


def _match(pred: list[dict[str, Any]], truth: list[dict[str, Any]],
           tolerance: float = 0.08) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    free = list(pred)
    for t in truth:
        options = [(math.dist(p["centroid"], t["centroid"]), i) for i, p in enumerate(free)]
        options = [o for o in options if o[0] <= tolerance]
        if options:
            _, i = min(options)
            pairs.append((free.pop(i), t))
    return pairs


def evaluate_vision(seeds: Sequence[int], *, shuffle: bool = False,
                    pixel_noise: float = 0.0) -> dict[str, Any]:
    encoder = HeuristicVisionEncoder()
    count_ok = colour_ok = shape_ok = matched = total_truth = rel_ok = rel_total = 0
    for seed in seeds:
        rgb, truth = render_scene(seed, pixel_noise=pixel_noise)
        if shuffle:
            rgb = shuffle_pixels(rgb, seed)
        scene = encoder.analyse(rgb, 64, 48)
        pred = [{"colour": o.colour, "shape": o.shape, "centroid": o.centroid}
                for o in scene.objects]
        count_ok += len(pred) == len(truth)
        total_truth += len(truth)
        pairs = _match(pred, truth)
        matched += len(pairs)
        colour_ok += sum(p["colour"] == t["colour"] for p, t in pairs)
        shape_ok += sum((p["shape"] == "rectangular") == (t["shape"] == "rectangle")
                        for p, t in pairs)
        for (p1, t1), (p2, t2) in ((a, b) for a in pairs for b in pairs if a is not b):
            if abs(t1["centroid"][0] - t2["centroid"][0]) > 0.1:
                rel_total += 1
                rel_ok += (p1["centroid"][0] < p2["centroid"][0]) == \
                    (t1["centroid"][0] < t2["centroid"][0])
    n = len(seeds)
    return {
        "scenes": n, "objects": total_truth,
        "count_accuracy": round(count_ok / n, 4),
        "detection_recall": round(matched / total_truth, 4) if total_truth else None,
        "colour_accuracy": round(colour_ok / matched, 4) if matched else None,
        "shape_accuracy": round(shape_ok / matched, 4) if matched else None,
        "left_right_accuracy": round(rel_ok / rel_total, 4) if rel_total else None,
    }


def majority_count_baseline(train: Sequence[int], test: Sequence[int]) -> float:
    majority = Counter(len(render_scene(s)[1]) for s in train).most_common(1)[0][0]
    return round(sum(len(render_scene(s)[1]) == majority for s in test) / len(test), 4)


def evaluate_audio(seeds: Sequence[int], *, background_noise: float = 0.0,
                   encoder: HeuristicAudioEncoder | None = None) -> dict[str, Any]:
    encoder = encoder or HeuristicAudioEncoder()
    frames_ok = frames_total = majority_ok = 0
    pitch_errors: list[float] = []
    onset_tp = onset_fp = onset_fn = 0
    for seed in seeds:
        pcm, truth = render_audio(seed, background_noise=background_noise)
        analysis = encoder.analyse(pcm, 16_000)
        end = truth[-1]["end_ms"]
        label_counts: Counter[str] = Counter()
        for t in range(10, int(end), 20):
            true_label = next(s["label"] for s in truth if s["start_ms"] <= t < s["end_ms"])
            pred_label = next((s.label for s in analysis.segments
                               if s.start_ms <= t < s.end_ms), "silence")
            frames_ok += true_label == pred_label
            frames_total += 1
            label_counts[true_label] += 1
        majority_ok += label_counts.most_common(1)[0][1]
        for seg in (s for s in truth if s["label"] == "tonal"):
            overlap = [p for p in analysis.segments if p.label == "tonal"
                       and p.start_ms < seg["end_ms"] and p.end_ms > seg["start_ms"]]
            if overlap and overlap[0].pitch_hz:
                pitch_errors.append(abs(overlap[0].pitch_hz - seg["pitch_hz"]) / seg["pitch_hz"])
        true_onsets = [b["start_ms"] for a, b in zip(truth, truth[1:], strict=False)
                       if a["label"] == "silence" and b["label"] != "silence"]
        if truth[0]["label"] != "silence":
            true_onsets.insert(0, 0.0)
        remaining = list(analysis.onsets_ms)
        for onset in true_onsets:
            hit = next((o for o in remaining if abs(o - onset) <= 40), None)
            if hit is None:
                onset_fn += 1
            else:
                onset_tp += 1
                remaining.remove(hit)
        onset_fp += len(remaining)
    precision = onset_tp / (onset_tp + onset_fp) if onset_tp + onset_fp else 0.0
    recall = onset_tp / (onset_tp + onset_fn) if onset_tp + onset_fn else 0.0
    return {
        "clips": len(seeds),
        "frame_label_accuracy": round(frames_ok / frames_total, 4),
        "within_clip_majority_label_baseline": round(majority_ok / frames_total, 4),
        "median_relative_pitch_error": round(sorted(pitch_errors)[len(pitch_errors) // 2], 4)
        if pitch_errors else None,
        "onset_f1_40ms": round(2 * precision * recall / (precision + recall), 4)
        if precision + recall else 0.0,
    }


def evaluate_video(seeds: Sequence[int]) -> dict[str, Any]:
    analyser = VideoAnalyser()
    cut_ok = direction_ok = tracks_ok = 0
    for seed in seeds:
        frames, truth = render_video(seed)
        result = analyser.analyse(frames)
        cut_ok += list(result.scene_cuts) == [truth["cut_ms"]]
        tracks_ok += len(result.tracks) == truth["tracks"]
        moving = [t for t in result.tracks if t.colour == truth["moving_colour"]]
        if moving:
            dx = moving[0].displacement[0]
            direction_ok += ("right" if dx > 0 else "left") == truth["direction"]
    n = len(seeds)
    return {"clips": n, "exact_cut_accuracy": round(cut_ok / n, 4),
            "track_count_accuracy": round(tracks_ok / n, 4),
            "motion_direction_accuracy": round(direction_ok / n, 4)}


def evaluate_binding(offsets_ms: Sequence[int], *, window_ms: int = 100) -> dict[str, Any]:
    """Audiovisual coincidence: an image event and a tone onset ``offset`` ms apart.

    Each trial uses a fresh consent grant and :class:`PerceptionService`, so the
    measurement exercises the real consent-gated path.
    """
    from artificial_human.neural.local_media import LocalMediaAdapter
    from artificial_human.neural.sensory import SensoryModality
    from artificial_human.perception.service import PerceptionService

    correct = 0
    trials: list[dict[str, Any]] = []
    for index, offset in enumerate(offsets_ms):
        adapter = LocalMediaAdapter()
        for modality in (SensoryModality.VISION, SensoryModality.AUDITION):
            adapter.grant(modality, purpose="binding benchmark", granted_at=0,
                          expires_at=100_000, explicit_consent=True)
        service = PerceptionService(adapter, session_id=f"binding-{index}")
        rgb, _ = render_scene(index, objects=[{"colour": "red", "shape": "disc", "size": 12,
                                               "x0": 20, "y0": 18}])
        visual_ms = 1_000
        service.perceive_image(rgb, width=64, height=48, timestamp=visual_ms)
        lead = 200
        pcm, _ = render_audio(index, segments=[
            {"label": "silence", "duration_ms": lead, "pitch_hz": None, "amplitude": 0.0},
            {"label": "tonal", "duration_ms": 200, "pitch_hz": 440.0, "amplitude": 0.5},
        ])
        service.perceive_audio(pcm, sample_rate_hz=16_000,
                               timestamp=visual_ms + offset - lead)
        result = service.bind(window_ms=window_ms)
        expected = abs(offset) <= window_ms
        observed = bool(result.bound)
        correct += expected == observed
        trials.append({"offset_ms": offset, "expected_bound": expected, "bound": observed})
    return {"window_ms": window_ms, "trials": trials,
            "binding_accuracy": round(correct / len(offsets_ms), 4)}


def run_perception_benchmark() -> dict[str, Any]:
    return {
        "benchmark": "procedural-perception",
        "encoders": {"vision": f"{HeuristicVisionEncoder.name}@{HeuristicVisionEncoder.version}",
                     "audio": f"{HeuristicAudioEncoder.name}@{HeuristicAudioEncoder.version}"},
        "splits": {"dev": [DEV_SEEDS[0], DEV_SEEDS[-1]], "eval": [EVAL_SEEDS[0], EVAL_SEEDS[-1]]},
        "vision": {
            "eval": evaluate_vision(EVAL_SEEDS),
            "eval_pixel_shuffled_ablation": evaluate_vision(EVAL_SEEDS, shuffle=True),
            "majority_count_baseline": majority_count_baseline(DEV_SEEDS, EVAL_SEEDS),
            "chance_colour": round(1 / len(OBJECT_COLOURS), 4),
            "chance_left_right": 0.5,
        },
        "vision_robustness": {
            f"pixel_noise_sd_{noise}": evaluate_vision(EVAL_SEEDS[:30], pixel_noise=noise)
            for noise in (25, 40)
        },
        "audio": {"eval": evaluate_audio(EVAL_SEEDS)},
        "audio_robustness": {
            f"background_noise_{noise}": evaluate_audio(EVAL_SEEDS[:30], background_noise=noise)
            for noise in (0.02, 0.05)
        },
        "video": {"eval": evaluate_video(EVAL_SEEDS)},
        "binding": evaluate_binding((0, 20, 40, 60, 80, -40, -80, 150, 250, 400, -250, -400)),
        "limitations": [
            "procedural flat-colour shapes, pure tones and white noise; not natural media",
            "no object categories, speech recognition, faces or person identification",
            "fixed thresholds fail under noise: vision counts collapse at pixel noise SD ~40 and "
            "audio silence detection fails once background noise exceeds ~-40 dBFS",
            "encoder thresholds are defaults fixed before evaluation; eval seeds were not used "
            "for tuning",
        ],
        "evidence": "predicted",
    }
