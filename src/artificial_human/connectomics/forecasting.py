"""Activity forecasting baselines and leakage-safe evaluation.

Baselines follow the ZAPBench reporting convention (Lueckmann et al., 2025):
mean absolute error per forecast step, averaged over cells and test windows,
reported for each horizon step. Simple baselines come first. A learned model
earns its place only by beating these on the held-out segment.

* ``mean``: per-cell training mean (ignores context).
* ``persistence``: repeats the last context frame.
* ``linear_ar``: per-cell autoregression on that cell's own lags (ridge).
* ``linear_var``: multivariate autoregression on all cells' lags (ridge). It
  can exploit cross-cell coupling, which is what structure/activity questions
  are about, but coupling it learns is statistical, not causal.

Fitting reads only the training segment; evaluation reads only test frames.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from artificial_human.connectomics.activity import (
    ActivityForecast,
    ActivityRecording,
    Segment,
    TemporalSplit,
)

Frames = Sequence[Sequence[float]]


class Forecaster(Protocol):
    name: str
    version: str

    def fit(self, frames: Frames) -> None: ...

    def predict(self, context: Frames, horizon: int) -> list[list[float]]: ...


class MeanForecaster:
    name = "mean"
    version = "1"

    def __init__(self) -> None:
        self._mean: list[float] | None = None

    def fit(self, frames: Frames) -> None:
        cells = len(frames[0])
        self._mean = [sum(f[c] for f in frames) / len(frames) for c in range(cells)]

    def predict(self, context: Frames, horizon: int) -> list[list[float]]:
        if self._mean is None:
            raise RuntimeError("fit before predict")
        return [list(self._mean) for _ in range(horizon)]


class PersistenceForecaster:
    name = "persistence"
    version = "1"

    def fit(self, frames: Frames) -> None:
        return None

    def predict(self, context: Frames, horizon: int) -> list[list[float]]:
        return [list(context[-1]) for _ in range(horizon)]


def _solve(matrix: list[list[float]], rhs: list[list[float]]) -> list[list[float]]:
    """Solve A X = B by Gaussian elimination with partial pivoting."""
    n = len(matrix)
    a = [row[:] + b[:] for row, b in zip(matrix, rhs, strict=True)]
    width = len(a[0])
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12:
            raise ValueError("singular system; increase ridge")
        a[col], a[pivot] = a[pivot], a[col]
        inv = 1.0 / a[col][col]
        a[col] = [v * inv for v in a[col]]
        for r in range(n):
            if r != col and a[r][col] != 0.0:
                factor = a[r][col]
                a[r] = [vr - factor * vc for vr, vc in zip(a[r], a[col], strict=True)]
    return [row[n:width] for row in a]


class LinearARForecaster:
    """Ridge-regularised linear autoregression with iterative rollout."""

    version = "1"

    def __init__(self, *, lags: int = 2, ridge: float = 1e-3, multivariate: bool = False) -> None:
        if lags < 1 or ridge <= 0:
            raise ValueError("lags must be >= 1 and ridge > 0")
        self.lags = lags
        self.ridge = ridge
        self.multivariate = multivariate
        self.name = "linear_var" if multivariate else "linear_ar"
        self._weights: list[list[list[float]]] | None = None  # [cell][feature][1]
        self._cells = 0

    def _features(self, history: Frames, cell: int) -> list[float]:
        recent = history[-self.lags:]
        if self.multivariate:
            values = [v for frame in recent for v in frame]
        else:
            values = [frame[cell] for frame in recent]
        return [*values, 1.0]

    def fit(self, frames: Frames) -> None:
        if len(frames) <= self.lags + 1:
            raise ValueError("training segment too short for the number of lags")
        self._cells = len(frames[0])
        weights = []
        for cell in range(self._cells):
            rows = [self._features(frames[t - self.lags:t], cell)
                    for t in range(self.lags, len(frames))]
            targets = [frames[t][cell] for t in range(self.lags, len(frames))]
            k = len(rows[0])
            gram = [[sum(r[i] * r[j] for r in rows) + (self.ridge if i == j and i < k - 1 else 0.0)
                     for j in range(k)] for i in range(k)]
            moment = [[sum(r[i] * y for r, y in zip(rows, targets, strict=True))]
                      for i in range(k)]
            weights.append(_solve(gram, moment))
        self._weights = weights

    def predict(self, context: Frames, horizon: int) -> list[list[float]]:
        if self._weights is None:
            raise RuntimeError("fit before predict")
        if len(context) < self.lags:
            raise ValueError("context shorter than lags")
        history = [list(f) for f in context[-self.lags:]]
        output = []
        for _ in range(horizon):
            frame = [
                sum(w[0] * x for w, x in zip(self._weights[c], self._features(history, c),
                                              strict=True))
                for c in range(self._cells)
            ]
            output.append(frame)
            history = [*history[1:], frame]
        return output


class StimulusConditionedForecaster:
    """Validation-selected VAR forecaster with optional stimulus-epoch conditioning.

    Selects ridge regularization on an internal chronological holdout inside
    the training split (never inspecting test frames) and optionally accepts
    per-frame binary stimulus indicators during training and prediction.
    """

    name = "stimulus_conditioned_var"
    version = "1"

    def __init__(
        self,
        *,
        lags: int = 2,
        ridge_candidates: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0),
    ) -> None:
        if lags < 1 or not ridge_candidates or any(r <= 0 for r in ridge_candidates):
            raise ValueError("lags must be >= 1 and ridge_candidates positive")
        self.lags = lags
        self.ridge_candidates = ridge_candidates
        self.selected_ridge: float | None = None
        self._inner: LinearARForecaster | None = None
        self._epoch_means: dict[str, list[float]] = {}
        self._global_mean: list[float] | None = None

    def fit(self, frames: Frames, *, epoch_labels: Sequence[str] | None = None) -> None:
        if len(frames) <= self.lags + 4:
            raise ValueError("training segment too short for validation selection")
        if epoch_labels is not None and len(epoch_labels) != len(frames):
            raise ValueError("epoch_labels length must match frames")
        cells = len(frames[0])
        self._global_mean = [sum(f[c] for f in frames) / len(frames) for c in range(cells)]
        if epoch_labels is not None:
            grouped: dict[str, list[Sequence[float]]] = {}
            for frame, label in zip(frames, epoch_labels, strict=True):
                grouped.setdefault(label, []).append(frame)
            self._epoch_means = {
                lbl: [sum(f[c] for f in grp) / len(grp) for c in range(cells)]
                for lbl, grp in grouped.items()
            }
        else:
            self._epoch_means = {}

        split_idx = max(self.lags + 2, int(len(frames) * 0.8))
        sub_train = frames[:split_idx]
        sub_val = frames[split_idx:]
        best_ridge = self.ridge_candidates[0]
        if len(sub_val) >= 1 and len(sub_train) > self.lags + 1:
            best_mae = float("inf")
            for ridge in self.ridge_candidates:
                candidate = LinearARForecaster(lags=self.lags, ridge=ridge, multivariate=True)
                candidate.fit(sub_train)
                preds = candidate.predict(sub_train[-self.lags:], len(sub_val))
                mae = sum(
                    abs(p - a)
                    for pred_row, actual_row in zip(preds, sub_val, strict=True)
                    for p, a in zip(pred_row, actual_row, strict=True)
                ) / (len(sub_val) * cells)
                if mae < best_mae:
                    best_mae = mae
                    best_ridge = ridge
        self.selected_ridge = best_ridge
        final = LinearARForecaster(lags=self.lags, ridge=best_ridge, multivariate=True)
        final.fit(frames)
        self._inner = final

    def predict(
        self,
        context: Frames,
        horizon: int,
        *,
        future_epoch_labels: Sequence[str] | None = None,
    ) -> list[list[float]]:
        if self._inner is None or self._global_mean is None:
            raise RuntimeError("fit before predict")
        preds = self._inner.predict(context, horizon)
        if future_epoch_labels is None or not self._epoch_means:
            return preds
        if len(future_epoch_labels) != horizon:
            raise ValueError("future_epoch_labels length must match horizon")
        adjusted: list[list[float]] = []
        for row, lbl in zip(preds, future_epoch_labels, strict=True):
            epoch_mean = self._epoch_means.get(lbl)
            if epoch_mean is None:
                adjusted.append(row)
            else:
                adjusted.append([
                    round(0.8 * r + 0.2 * em, 6)
                    for r, em in zip(row, epoch_mean, strict=True)
                ])
        return adjusted


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    context: int = 4
    horizon: int = 8
    stride: int | None = None  # default: horizon (non-overlapping targets)

    def __post_init__(self) -> None:
        if self.context < 1 or self.horizon < 1:
            raise ValueError("context and horizon must be positive")


def _windows(segment: Segment, config: EvaluationConfig) -> list[int]:
    stride = config.stride or config.horizon
    first = segment.start + config.context
    return list(range(first, segment.end - config.horizon + 1, stride))


def forecast_window(
    recording: ActivityRecording,
    forecaster: Forecaster,
    split: TemporalSplit,
    start: int,
    horizon: int,
    context: int,
) -> ActivityForecast:
    if start - context < split.test.start or start + horizon > split.test.end:
        raise ValueError("forecast windows must lie entirely inside the test segment")
    values = forecaster.predict(recording.traces[start - context:start], horizon)
    return ActivityForecast(
        recording_id=recording.recording_id,
        model=forecaster.name,
        model_version=forecaster.version,
        split_checksum=split.checksum(),
        context_end_frame=start,
        cell_ids=recording.cell_ids,
        values=tuple(tuple(row) for row in values),
    )


def evaluate_forecasters(
    recording: ActivityRecording,
    split: TemporalSplit,
    forecasters: Sequence[Forecaster],
    config: EvaluationConfig | None = None,
) -> dict[str, Any]:
    config = config or EvaluationConfig()
    if split.gap < config.context + config.horizon:
        raise ValueError("split gap is smaller than context + horizon; windows could leak")
    train = recording.traces[split.train.start:split.train.end]
    starts = _windows(split.test, config)
    if not starts:
        raise ValueError("test segment has no complete evaluation window")
    results: dict[str, Any] = {}
    for forecaster in forecasters:
        forecaster.fit(train)
        step_error = [0.0] * config.horizon
        for start in starts:
            forecast = forecast_window(recording, forecaster, split, start,
                                       config.horizon, config.context)
            for step, row in enumerate(forecast.values):
                actual = recording.traces[start + step]
                step_error[step] += sum(abs(p - a) for p, a in zip(row, actual, strict=True))
        denominator = len(starts) * len(recording.cell_ids)
        per_step = [round(e / denominator, 6) for e in step_error]
        results[forecaster.name] = {
            "model_version": forecaster.version,
            "mae_per_step": per_step,
            "mae_mean": round(sum(per_step) / len(per_step), 6),
        }
    return {
        "recording": recording.summary(),
        "split": split.as_dict(),
        "metric": "mean absolute error per forecast step, averaged over cells and test windows",
        "context_frames": config.context,
        "horizon_frames": config.horizon,
        "test_windows": len(starts),
        "train_frames": len(train),
        "results": results,
        "ranking": sorted(results, key=lambda name: results[name]["mae_mean"]),
        "forecast_evidence": "predicted",
    }
