"""Metacognition: confidence calibration, epistemic uncertainty, abstention & self-error monitoring.

Grounded in computational metacognition research (e.g., Stephen Fleming, 2026):
monitors first-order predictions/decisions, calibrates confidence against realized
outcomes via Brier score & Expected Calibration Error (ECE), detects missing premises,
and recommends abstention or verification when uncertainty is elevated.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, dataclass
import math
from typing import Any


@dataclass(frozen=True, slots=True)
class MetacognitiveAssessment:
    """Second-order assessment of a first-order prediction or decision."""

    domain: str
    raw_confidence: float
    calibrated_confidence: float
    epistemic_uncertainty: float
    aleatoric_uncertainty: float
    missing_information: tuple[str, ...]
    error_spike_detected: bool
    should_abstain: bool
    recommended_strategy: str  # proceed | verify | seek_information | consolidate
    rationale: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class MetacognitionEngine:
    """Second-order performance monitor tracking calibration, uncertainty & learning progress."""

    def __init__(
        self,
        *,
        abstain_uncertainty_threshold: float = 0.62,
        history_limit: int = 256,
    ) -> None:
        self.abstain_uncertainty_threshold = abstain_uncertainty_threshold
        self._records: deque[tuple[str, float, bool, float]] = deque(maxlen=max(16, history_limit))
        self._domain_stats: dict[str, list[tuple[float, bool, float]]] = defaultdict(list)

    @staticmethod
    def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("confidence and error values must be finite numbers")
        return min(high, max(low, float(value)))

    def observe_outcome(
        self,
        *,
        domain: str,
        predicted_confidence: float,
        correct: bool,
        prediction_error: float = 0.0,
    ) -> None:
        """Record first-order outcome so calibration and error trends adapt online."""
        clean_domain = domain.strip() or "general"
        conf = self._clamp(predicted_confidence, 0.0, 1.0)
        err = abs(self._clamp(prediction_error, -10.0, 10.0))
        rec = (clean_domain, conf, bool(correct), err)
        self._records.append(rec)
        bucket = self._domain_stats[clean_domain]
        bucket.append((conf, bool(correct), err))
        if len(bucket) > 128:
            del bucket[:-128]

    def domain_calibration_bias(self, domain: str) -> float:
        """Estimate overconfidence (>0) or underconfidence (<0) in a domain."""
        rows = self._domain_stats.get(domain.strip() or "general", [])
        if len(rows) < 2:
            return 0.0
        mean_conf = sum(c for c, _, _ in rows) / len(rows)
        accuracy = sum(1.0 for _, ok, _ in rows if ok) / len(rows)
        return round(mean_conf - accuracy, 4)

    def brier_score(self) -> float:
        if not self._records:
            return 0.0
        total = sum((conf - (1.0 if ok else 0.0)) ** 2 for _, conf, ok, _ in self._records)
        return round(total / len(self._records), 6)

    def expected_calibration_error(self, *, num_bins: int = 5) -> float:
        if not self._records:
            return 0.0
        n = len(self._records)
        bins: list[list[tuple[float, bool]]] = [[] for _ in range(num_bins)]
        for _, conf, ok, _ in self._records:
            idx = min(num_bins - 1, int(conf * num_bins))
            bins[idx].append((conf, ok))
        ece = 0.0
        for bucket in bins:
            if not bucket:
                continue
            avg_c = sum(c for c, _ in bucket) / len(bucket)
            avg_a = sum(1.0 for _, ok in bucket if ok) / len(bucket)
            ece += (len(bucket) / n) * abs(avg_c - avg_a)
        return round(ece, 6)

    def assess(
        self,
        *,
        domain: str = "general",
        raw_confidence: float = 0.5,
        evidence_count: int = 1,
        conflict_score: float = 0.0,
        required_premises: tuple[str, ...] = (),
        available_premises: tuple[str, ...] = (),
        recent_error: float = 0.0,
    ) -> MetacognitiveAssessment:
        """Compute calibrated confidence, epistemic vs aleatoric uncertainty & abstention."""
        clean_domain = domain.strip() or "general"
        raw_c = self._clamp(raw_confidence, 0.0, 1.0)
        conflict = self._clamp(conflict_score, 0.0, 1.0)
        err = abs(float(recent_error)) if math.isfinite(recent_error) else 1.0

        bias = self.domain_calibration_bias(clean_domain)
        calibrated = self._clamp(raw_c - 0.75 * bias - 0.25 * conflict, 0.02, 0.99)

        missing = tuple(
            req for req in required_premises if req not in set(available_premises)
        )
        scarcity_unc = 1.0 / (1.0 + max(0, evidence_count))
        missing_penalty = min(0.6, 0.25 * len(missing))
        epistemic = self._clamp(
            0.45 * scarcity_unc + 0.35 * conflict + missing_penalty,
            0.0,
            1.0,
        )
        aleatoric = self._clamp(min(1.0, 0.5 * err + (1.0 - calibrated) * 0.25), 0.0, 1.0)

        rows = self._domain_stats.get(clean_domain, [])
        baseline_err = (
            sum(e for _, _, e in rows[:-1]) / max(1, len(rows) - 1)
            if len(rows) > 3
            else 0.25
        )
        error_spike = err > max(0.35, 1.8 * baseline_err)

        should_abstain = bool(missing) or epistemic >= self.abstain_uncertainty_threshold
        if missing:
            strategy = "seek_information"
            rationale = f"Missing required information: {', '.join(missing)}"
        elif should_abstain:
            strategy = "verify"
            rationale = f"Elevated epistemic uncertainty ({epistemic:.2f}); deferring commitment."
        elif error_spike:
            strategy = "consolidate"
            rationale = f"Self-error spike detected (recent={err:.3f} vs baseline={baseline_err:.3f})."
        else:
            strategy = "proceed"
            rationale = "Calibrated confidence and low epistemic uncertainty."

        return MetacognitiveAssessment(
            domain=clean_domain,
            raw_confidence=round(raw_c, 4),
            calibrated_confidence=round(calibrated, 4),
            epistemic_uncertainty=round(epistemic, 4),
            aleatoric_uncertainty=round(aleatoric, 4),
            missing_information=missing,
            error_spike_detected=error_spike,
            should_abstain=should_abstain,
            recommended_strategy=strategy,
            rationale=rationale,
        )

    def learning_progress(self, domain: str | None = None) -> dict[str, Any]:
        """Measure whether rolling accuracy is improving or plateauing."""
        rows = (
            self._domain_stats.get(domain, [])
            if domain
            else [(c, ok, e) for _, c, ok, e in self._records]
        )
        if not rows:
            return {"samples": 0, "accuracy": 0.0, "progress_delta": 0.0, "brier_score": 0.0, "ece": 0.0}
        mid = max(1, len(rows) // 2)
        early_acc = sum(1.0 for _, ok, _ in rows[:mid] if ok) / mid
        late_acc = sum(1.0 for _, ok, _ in rows[mid:] if ok) / max(1, len(rows) - mid)
        total_acc = sum(1.0 for _, ok, _ in rows if ok) / len(rows)
        return {
            "samples": len(rows),
            "accuracy": round(total_acc, 4),
            "progress_delta": round(late_acc - early_acc, 4),
            "brier_score": self.brier_score(),
            "ece": self.expected_calibration_error(),
        }
