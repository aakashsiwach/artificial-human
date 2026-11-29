"""Dependency-free baseline vision encoder: objects, attributes, relations, saliency.

This is a transparent figure/ground baseline, not a learned recogniser:

1. estimate the background as the median border colour;
2. mark pixels that differ from it as foreground;
3. grow 4-connected, colour-homogeneous foreground regions ("proto-objects"):
   a pixel joins a region if it is foreground and within ``colour_tolerance``
   of the region's running mean colour, so abutting differently coloured
   surfaces become separate objects;
4. describe each component (box, centroid, area, colour name, shape class)
   and pairwise spatial relations;
5. rank components by a contrast × size saliency score, a crude stand-in for
   bottom-up salience (Itti, Koch & Niebur, 1998, *IEEE TPAMI* 20:1254).

Every output is a ``predicted`` label with an encoder name and version. It
does not recognise object categories, faces or people, and makes no claim
about natural-image performance. A learned encoder can replace it through the
:class:`VisionEncoder` protocol.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

MAX_ANALYSIS_SIDE = 96
PALETTE: dict[str, tuple[int, int, int]] = {
    "black": (0, 0, 0), "white": (255, 255, 255), "gray": (128, 128, 128),
    "red": (220, 30, 30), "green": (30, 180, 60), "blue": (30, 60, 220),
    "yellow": (235, 220, 40), "cyan": (40, 210, 220), "magenta": (210, 40, 200),
    "orange": (245, 140, 20),
}


def colour_name(rgb: tuple[float, float, float]) -> str:
    return min(PALETTE, key=lambda name: sum((a - b) ** 2 for a, b in zip(rgb, PALETTE[name],
                                                                            strict=True)))


def luminance(rgb: tuple[float, float, float]) -> float:
    return (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255.0


def decode_rgb(rgb24: bytes, width: int, height: int,
               max_side: int = MAX_ANALYSIS_SIDE) -> tuple[list[tuple[float, float, float]], int, int]:
    """Box-downsample to at most ``max_side`` pixels on the long side (bounded CPU)."""
    if len(rgb24) != width * height * 3:
        raise ValueError("RGB24 byte length does not match dimensions")
    factor = max(1, math.ceil(max(width, height) / max_side))
    out_w, out_h = math.ceil(width / factor), math.ceil(height / factor)
    pixels: list[tuple[float, float, float]] = []
    for oy in range(out_h):
        for ox in range(out_w):
            r = g = b = 0
            n = 0
            for y in range(oy * factor, min(height, (oy + 1) * factor)):
                row = (y * width) * 3
                for x in range(ox * factor, min(width, (ox + 1) * factor)):
                    i = row + x * 3
                    r += rgb24[i]
                    g += rgb24[i + 1]
                    b += rgb24[i + 2]
                    n += 1
            pixels.append((r / n, g / n, b / n))
    return pixels, out_w, out_h


@dataclass(frozen=True, slots=True)
class VisualObject:
    object_id: int
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 normalised to [0, 1]
    centroid: tuple[float, float]
    area_fraction: float
    colour: str
    shape: str  # rectangular | rounded | irregular
    saliency: float
    confidence: float
    category: str | None = None

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "object_id": self.object_id, "bbox": [round(v, 4) for v in self.bbox],
            "centroid": [round(v, 4) for v in self.centroid],
            "area_fraction": round(self.area_fraction, 5), "colour": self.colour,
            "shape": self.shape, "saliency": round(self.saliency, 5),
            "confidence": round(self.confidence, 4),
        }
        if self.category is not None:
            result["category"] = self.category
        return result


@dataclass(frozen=True, slots=True)
class SpatialRelation:
    subject: int
    relation: str  # left_of | above | contains
    obj: int


@dataclass(frozen=True, slots=True)
class VisualScene:
    encoder: str
    encoder_version: str
    width: int
    height: int
    objects: tuple[VisualObject, ...]
    relations: tuple[SpatialRelation, ...]
    background_colour: str
    brightness: float
    edge_density: float
    dominant_colours: tuple[str, ...]
    attention_focus: int | None
    evidence: str = "predicted"

    @property
    def label(self) -> str:
        count = len(self.objects)
        return "empty" if count == 0 else "single_object" if count == 1 else "multiple_objects"

    def describe(self) -> str:
        if not self.objects:
            return f"{'dark' if self.brightness < 0.35 else 'bright'} empty {self.background_colour} scene"
        parts = [f"{o.category} ({o.colour} {o.shape})" if o.category else f"{o.colour} {o.shape} object" for o in self.objects]
        relations = [
            f"{self.objects[r.subject].colour} {r.relation.replace('_', ' ')} "
            f"{self.objects[r.obj].colour}"
            for r in self.relations if r.relation == "left_of"
        ]
        return "; ".join(parts + relations)

    def as_dict(self) -> dict[str, Any]:
        return {
            "encoder": self.encoder, "encoder_version": self.encoder_version,
            "evidence": self.evidence, "label": self.label,
            "objects": [o.as_dict() for o in self.objects],
            "relations": [[r.subject, r.relation, r.obj] for r in self.relations],
            "background_colour": self.background_colour,
            "brightness": round(self.brightness, 4), "edge_density": round(self.edge_density, 4),
            "dominant_colours": list(self.dominant_colours),
            "attention_focus": self.attention_focus, "description": self.describe(),
        }


class VisionEncoder(Protocol):
    name: str
    version: str

    def analyse(self, rgb24: bytes, width: int, height: int) -> VisualScene: ...


class HeuristicVisionEncoder:
    name = "figure-ground-components"
    version = "2"

    def __init__(self, *, foreground_threshold: float = 48.0, min_area_fraction: float = 0.002,
                 relation_margin: float = 0.05, max_objects: int = 32,
                 colour_tolerance: float = 80.0) -> None:
        if (foreground_threshold <= 0 or not 0 < min_area_fraction < 1 or max_objects < 1
                or colour_tolerance <= 0):
            raise ValueError("invalid vision encoder parameters")
        self.colour_tolerance = colour_tolerance
        self.foreground_threshold = foreground_threshold
        self.min_area_fraction = min_area_fraction
        self.relation_margin = relation_margin
        self.max_objects = max_objects

    def analyse(self, rgb24: bytes, width: int, height: int) -> VisualScene:
        pixels, w, h = decode_rgb(rgb24, width, height)
        border = [pixels[i] for i in range(w)] + [pixels[(h - 1) * w + i] for i in range(w)] + \
                 [pixels[y * w] for y in range(h)] + [pixels[y * w + w - 1] for y in range(h)]
        background = tuple(sorted(p[c] for p in border)[len(border) // 2] for c in range(3))
        bg = (float(background[0]), float(background[1]), float(background[2]))
        foreground = [max(abs(p[c] - bg[c]) for c in range(3)) > self.foreground_threshold
                      for p in pixels]
        lum = [luminance(p) for p in pixels]
        edges = sum(1 for y in range(h) for x in range(w - 1)
                    if abs(lum[y * w + x] - lum[y * w + x + 1]) > 0.1)
        edges += sum(1 for y in range(h - 1) for x in range(w)
                     if abs(lum[y * w + x] - lum[(y + 1) * w + x]) > 0.1)
        pairs = max(1, (w - 1) * h + w * (h - 1))

        seen = [False] * (w * h)
        components: list[list[int]] = []
        for start in range(w * h):
            if not foreground[start] or seen[start]:
                continue
            queue, members = deque([start]), []
            seen[start] = True
            total = list(pixels[start])
            while queue:
                i = queue.popleft()
                members.append(i)
                x, y = i % w, i // w
                mean = (total[0] / len(members), total[1] / len(members), total[2] / len(members))
                for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    j = ny * w + nx
                    if (0 <= nx < w and 0 <= ny < h and foreground[j] and not seen[j]
                            and math.dist(pixels[j], mean) <= self.colour_tolerance):
                        seen[j] = True
                        queue.append(j)
                        for c in range(3):
                            total[c] += pixels[j][c]
            if len(members) >= max(4, self.min_area_fraction * w * h):
                components.append(members)
        components.sort(key=lambda m: (-len(m), m[0]))
        components = components[: self.max_objects]

        objects: list[VisualObject] = []
        for members in sorted(components, key=lambda m: (sum(i % w for i in m) / len(m), m[0])):
            xs = [i % w for i in members]
            ys = [i // w for i in members]
            channel = [sum(pixels[i][c] for i in members) / len(members) for c in range(3)]
            mean_rgb = (channel[0], channel[1], channel[2])
            box_area = (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1)
            fill = len(members) / box_area
            shape = "rectangular" if fill >= 0.9 else "rounded" if fill >= 0.65 else "irregular"
            contrast = math.dist(mean_rgb, bg) / math.dist((0, 0, 0), (255, 255, 255))
            area = len(members) / (w * h)
            objects.append(VisualObject(
                object_id=len(objects),
                bbox=(min(xs) / w, min(ys) / h, (max(xs) + 1) / w, (max(ys) + 1) / h),
                centroid=((sum(xs) / len(xs) + 0.5) / w, (sum(ys) / len(ys) + 0.5) / h),
                area_fraction=area, colour=colour_name(mean_rgb), shape=shape,
                saliency=contrast * math.sqrt(area),
                confidence=min(1.0, contrast * 3) * min(1.0, len(members) / 16),
            ))
        relations: list[SpatialRelation] = []
        for a in objects:
            for b in objects:
                if a.object_id == b.object_id:
                    continue
                if a.centroid[0] + self.relation_margin < b.centroid[0]:
                    relations.append(SpatialRelation(a.object_id, "left_of", b.object_id))
                if a.centroid[1] + self.relation_margin < b.centroid[1]:
                    relations.append(SpatialRelation(a.object_id, "above", b.object_id))
                if (a.bbox[0] <= b.bbox[0] and a.bbox[1] <= b.bbox[1] and a.bbox[2] >= b.bbox[2]
                        and a.bbox[3] >= b.bbox[3] and a.area_fraction > b.area_fraction):
                    relations.append(SpatialRelation(a.object_id, "contains", b.object_id))
        colours = Counter(colour_name(p) for p in pixels)
        focus = max(objects, key=lambda o: (o.saliency, -o.object_id)).object_id if objects else None
        return VisualScene(
            encoder=self.name, encoder_version=self.version, width=width, height=height,
            objects=tuple(objects), relations=tuple(relations),
            background_colour=colour_name(bg), brightness=sum(lum) / len(lum),
            edge_density=edges / pairs,
            dominant_colours=tuple(name for name, _ in colours.most_common(3)),
            attention_focus=focus,
        )

class SemanticVisionProvider(Protocol):
    """Injected learned model; the repository does not bundle model weights."""

    name: str
    version: str

    def predict(
        self, rgb24: bytes, width: int, height: int
    ) -> Sequence[Mapping[str, Any]]: ...


class SemanticVisionEncoder:
    """Attach provider-supplied object categories to bounded scene detections.

    The provider returns dictionaries with label, normalized bbox and
    confidence. Geometry and scene-level measurements come from the
    transparent baseline encoder. Every category remains predicted evidence.
    """

    def __init__(
        self,
        provider: SemanticVisionProvider,
        *,
        geometry: VisionEncoder | None = None,
        max_detections: int = 32,
    ) -> None:
        if not 1 <= max_detections <= 32:
            raise ValueError("max_detections must be in [1, 32]")
        self.provider = provider
        self.geometry = geometry or HeuristicVisionEncoder()
        self.max_detections = max_detections
        self.name = f"semantic:{provider.name}"
        self.version = str(provider.version)

    @staticmethod
    def _overlap(left: tuple[float, float, float, float],
                 right: tuple[float, float, float, float]) -> float:
        x0, y0 = max(left[0], right[0]), max(left[1], right[1])
        x1, y1 = min(left[2], right[2]), min(left[3], right[3])
        intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        area_left = (left[2] - left[0]) * (left[3] - left[1])
        area_right = (right[2] - right[0]) * (right[3] - right[1])
        union = area_left + area_right - intersection
        return intersection / union if union else 0.0

    def analyse(self, rgb24: bytes, width: int, height: int) -> VisualScene:
        base = self.geometry.analyse(rgb24, width, height)
        predictions = self.provider.predict(rgb24, width, height)
        if len(predictions) > self.max_detections:
            raise ValueError("semantic provider exceeded the detection limit")
        objects: list[VisualObject] = []
        for index, prediction in enumerate(predictions):
            label = prediction.get("label")
            raw_box = prediction.get("bbox")
            confidence = prediction.get("confidence")
            if not isinstance(label, str) or not label.strip() or len(label) > 80:
                raise ValueError("semantic detection label must contain 1..80 characters")
            if not isinstance(raw_box, list | tuple) or len(raw_box) != 4:
                raise ValueError("semantic detection bbox must contain four normalized values")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in raw_box):
                raise ValueError("semantic detection bbox values must be finite numbers")
            x0, y0, x1, y1 = (float(v) for v in raw_box)
            if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
                raise ValueError("semantic detection bbox must be ordered within [0, 1]")
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ValueError("semantic detection confidence must be finite and in [0, 1]")
            bbox = (x0, y0, x1, y1)
            match = max(base.objects, key=lambda item: self._overlap(bbox, item.bbox), default=None)
            area = (x1 - x0) * (y1 - y0)
            objects.append(VisualObject(
                object_id=index,
                bbox=bbox,
                centroid=((x0 + x1) / 2, (y0 + y1) / 2),
                area_fraction=area,
                colour=match.colour if match else "unknown",
                shape=match.shape if match else "irregular",
                saliency=match.saliency if match else float(confidence) * math.sqrt(area),
                confidence=float(confidence),
                category=label.strip(),
            ))
        relations: list[SpatialRelation] = []
        for first in objects:
            for second in objects:
                if first.object_id == second.object_id:
                    continue
                if first.centroid[0] < second.centroid[0]:
                    relations.append(SpatialRelation(first.object_id, "left_of", second.object_id))
                if first.centroid[1] < second.centroid[1]:
                    relations.append(SpatialRelation(first.object_id, "above", second.object_id))
        focus = max(objects, key=lambda item: (item.saliency, -item.object_id)).object_id if objects else None
        return VisualScene(
            encoder=self.name,
            encoder_version=self.version,
            width=base.width,
            height=base.height,
            objects=tuple(objects),
            relations=tuple(relations),
            background_colour=base.background_colour,
            brightness=base.brightness,
            edge_density=base.edge_density,
            dominant_colours=base.dominant_colours,
            attention_focus=focus,
            evidence="predicted",
        )
