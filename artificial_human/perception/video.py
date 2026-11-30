"""Bounded video analysis: sampling, motion, scene cuts, tracking and events.

Frames are sampled evenly up to a budget and analysed with a vision encoder.
Between sampled frames the analyser computes:

* motion energy: mean absolute luminance change;
* scene cuts: large colour-histogram changes, the standard shot-boundary cue;
* object tracks: greedy nearest-centroid matching with the same colour label,
  reset at a cut;
* events: track appear/disappear/move, cut and motion onset.

This is a transparent baseline, not learned multi-object tracking. Track IDs
are anonymous: no person or face identification is performed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from artificial_human.neural.local_media import VideoFrame
from artificial_human.perception.vision import (
    HeuristicVisionEncoder,
    VisionEncoder,
    VisualScene,
    decode_rgb,
    luminance,
)

MAX_SAMPLED_FRAMES = 32


@dataclass(frozen=True, slots=True)
class VideoEvent:
    timestamp: int
    kind: str  # appear | disappear | move | scene_cut | motion_onset
    track_id: int | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class Track:
    track_id: int
    colour: str
    first_timestamp: int
    last_timestamp: int
    path: tuple[tuple[float, float], ...]
    category: str | None = None

    @property
    def displacement(self) -> tuple[float, float]:
        return (self.path[-1][0] - self.path[0][0], self.path[-1][1] - self.path[0][1])


@dataclass(frozen=True, slots=True)
class VideoAnalysis:
    encoder: str
    sampled_timestamps: tuple[int, ...]
    scenes: tuple[VisualScene, ...]
    motion_energy: tuple[float, ...]  # between consecutive sampled frames
    scene_cuts: tuple[int, ...]
    tracks: tuple[Track, ...]
    events: tuple[VideoEvent, ...]
    evidence: str = "predicted"

    def describe(self) -> str:
        moves = []
        for track in self.tracks:
            dx, dy = track.displacement
            if math.hypot(dx, dy) >= 0.1:
                direction = ("right" if dx > 0 else "left") if abs(dx) >= abs(dy) else \
                    ("down" if dy > 0 else "up")
                moves.append(f"{track.category or track.colour} moves {direction}")
        cuts = f"{len(self.scene_cuts)} scene cut(s)"
        return "video: " + "; ".join([*moves, cuts])

    def as_dict(self) -> dict[str, Any]:
        return {
            "encoder": self.encoder, "evidence": self.evidence,
            "sampled_timestamps": list(self.sampled_timestamps),
            "motion_energy": [round(m, 5) for m in self.motion_energy],
            "scene_cuts": list(self.scene_cuts),
            "tracks": [{"track_id": t.track_id, "colour": t.colour,
                        "first": t.first_timestamp, "last": t.last_timestamp,
                        "displacement": [round(v, 4) for v in t.displacement],
                        "category": t.category}
                       for t in self.tracks],
            "events": [{"timestamp": e.timestamp, "kind": e.kind, "track_id": e.track_id,
                        "detail": e.detail} for e in self.events],
            "description": self.describe(),
        }


def _histogram(rgb24: bytes, width: int, height: int) -> list[float]:
    pixels, _, _ = decode_rgb(rgb24, width, height, max_side=48)
    bins = [0.0] * 64
    for r, g, b in pixels:
        bins[int(r) // 64 * 16 + int(g) // 64 * 4 + int(b) // 64] += 1
    return [v / len(pixels) for v in bins]


def _luma_grid(frame: VideoFrame) -> list[float]:
    pixels, _, _ = decode_rgb(frame.rgb24, frame.width, frame.height, max_side=48)
    return [luminance(p) for p in pixels]


class VideoAnalyser:
    def __init__(self, vision: VisionEncoder | None = None, *, max_frames: int = 16,
                 cut_threshold: float = 0.5, match_distance: float = 0.25,
                 move_threshold: float = 0.05, motion_onset: float = 0.02) -> None:
        if not 2 <= max_frames <= MAX_SAMPLED_FRAMES:
            raise ValueError(f"max_frames must be in [2, {MAX_SAMPLED_FRAMES}]")
        self.vision = vision or HeuristicVisionEncoder()
        self.max_frames = max_frames
        self.cut_threshold = cut_threshold
        self.match_distance = match_distance
        self.move_threshold = move_threshold
        self.motion_onset = motion_onset

    def sample(self, frames: Sequence[VideoFrame]) -> list[VideoFrame]:
        if len(frames) <= self.max_frames:
            return list(frames)
        step = (len(frames) - 1) / (self.max_frames - 1)
        return [frames[round(i * step)] for i in range(self.max_frames)]

    def analyse(self, frames: Sequence[VideoFrame]) -> VideoAnalysis:
        if not frames:
            raise ValueError("video has no frames")
        sampled = self.sample(frames)
        scenes = [self.vision.analyse(f.rgb24, f.width, f.height) for f in sampled]
        hists = [_histogram(f.rgb24, f.width, f.height) for f in sampled]
        lumas = [_luma_grid(f) for f in sampled]
        motion: list[float] = []
        cuts: list[int] = []
        events: list[VideoEvent] = []
        moving = False
        for i in range(1, len(sampled)):
            a, b = lumas[i - 1], lumas[i]
            energy = sum(abs(x - y) for x, y in zip(a, b, strict=False)) / max(1, min(len(a), len(b)))
            motion.append(energy)
            distance = sum(abs(x - y) for x, y in zip(hists[i - 1], hists[i], strict=True)) / 2
            if distance > self.cut_threshold:
                cuts.append(sampled[i].timestamp)
                events.append(VideoEvent(sampled[i].timestamp, "scene_cut",
                                         detail=f"histogram distance {distance:.2f}"))
            elif energy >= self.motion_onset and not moving:
                events.append(VideoEvent(sampled[i].timestamp, "motion_onset"))
            moving = energy >= self.motion_onset

        open_tracks: dict[int, dict[str, Any]] = {}
        closed: list[Track] = []
        next_id = 0

        def close(track_id: int) -> None:
            data = open_tracks.pop(track_id)
            closed.append(Track(
                track_id, data["colour"], data["first"], data["last"],
                tuple(data["path"]), data.get("category"),
            ))

        for frame, scene in zip(sampled, scenes, strict=True):
            t = frame.timestamp
            if t in cuts:
                for track_id in sorted(open_tracks):
                    events.append(VideoEvent(t, "disappear", track_id, "scene cut"))
                    close(track_id)
            unmatched = set(open_tracks)
            for obj in scene.objects:
                candidates = [
                    (math.dist(open_tracks[k]["path"][-1], obj.centroid), k) for k in unmatched
                    if open_tracks[k]["colour"] == obj.colour
                    and open_tracks[k].get("category") == obj.category
                ]
                candidates = [c for c in candidates if c[0] <= self.match_distance]
                if candidates:
                    distance, track_id = min(candidates)
                    unmatched.discard(track_id)
                    data = open_tracks[track_id]
                    data["path"].append(obj.centroid)
                    data["last"] = t
                    if distance >= self.move_threshold:
                        events.append(VideoEvent(t, "move", track_id, f"{distance:.3f}"))
                else:
                    open_tracks[next_id] = {
                        "colour": obj.colour, "category": obj.category,
                        "first": t, "last": t, "path": [obj.centroid],
                    }
                    events.append(VideoEvent(t, "appear", next_id, obj.category or obj.colour))
                    next_id += 1
            for track_id in sorted(unmatched):
                events.append(VideoEvent(t, "disappear", track_id))
                close(track_id)
        for track_id in sorted(open_tracks):
            close(track_id)
        closed.sort(key=lambda tr: tr.track_id)
        events.sort(key=lambda e: (e.timestamp, e.kind, -1 if e.track_id is None else e.track_id))
        return VideoAnalysis(
            encoder=f"{self.vision.name}@{self.vision.version}+greedy-centroid-tracker@1",
            sampled_timestamps=tuple(f.timestamp for f in sampled), scenes=tuple(scenes),
            motion_energy=tuple(motion), scene_cuts=tuple(cuts), tracks=tuple(closed),
            events=tuple(events),
        )
