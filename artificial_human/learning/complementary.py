"""Complementary learning systems: fast episodic store, slow learner, sleep replay.

Scientific basis (a computational hypothesis, not a hippocampal simulation):

* **Complementary learning systems.** A fast, pattern-separated episodic
  system learns individual experiences in one shot. A slow, distributed
  system learns shared structure by interleaved training. Replay of stored
  episodes lets the slow system learn new material without overwriting old
  material (McClelland, McNaughton & O'Reilly, 1995, *Psychol Rev* 102:419;
  updated by Kumaran, Hassabis & McClelland, 2016, *Trends Cogn Sci* 20:512).
* **Catastrophic interference.** Networks trained sequentially on new tasks
  lose old ones (McCloskey & Cohen, 1989). Interleaving old examples, i.e.
  experience replay, is a standard remedy.
* **Sleep replay.** Hippocampal reactivation during sleep is linked to
  consolidation in rodents (Wilson & McNaughton, 1994, *Science* 265:676;
  causal disruption: Girardeau et al., 2009, *Nat Neurosci* 12:1222). The
  mapping to this model is loose. Replay here is random sampling from a
  buffer, not sequence reactivation.
* **Competing accounts.** Multiple-trace and trace-transformation theories
  argue that the hippocampus stays needed for detailed episodic memories
  (Nadel & Moscovitch, 1997; Moscovitch et al., 2016). This model does not
  decide between them.

Engineering choices: the slow learner is a linear softmax classifier trained
by SGD (small, fast, and still prone to class-incremental interference).
Episodic traces decay exponentially in simulated time and are recalled only
for near-exact matches, which models pattern separation as a similarity
threshold. Experiences carry an evidence kind. Unreviewed inferences are
excluded from slow learning and from trusted recall unless a reviewer accepts
them.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
import itertools
import math
import random
from typing import Any


class EvidenceKind(StrEnum):
    OBSERVED = "observed"
    USER_PROVIDED = "user_provided"
    INSTRUCTED = "instructed"
    INFERRED = "inferred"


class Review(StrEnum):
    NOT_REQUIRED = "not_required"
    UNREVIEWED = "unreviewed"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class Experience:
    experience_id: str
    features: tuple[float, ...]
    label: int
    source: str
    evidence: EvidenceKind
    review: Review
    stored_at: float
    strength: float = 1.0
    replay_count: int = 0

    @property
    def trusted(self) -> bool:
        if self.evidence is EvidenceKind.INFERRED:
            return self.review is Review.ACCEPTED
        return self.review is not Review.REJECTED


@dataclass(frozen=True, slots=True)
class Recall:
    label: int | None
    system: str  # episodic | slow | none
    confidence: float
    experience_id: str | None = None


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class FastEpisodicStore:
    """One-shot, bounded, decaying trace store with near-exact recall."""

    def __init__(self, *, capacity: int = 2_000, decay_tau: float = 50.0,
                 forget_below: float = 0.2, match_similarity: float = 0.98) -> None:
        if capacity < 1 or decay_tau <= 0 or not 0 < forget_below < 1:
            raise ValueError("invalid episodic store parameters")
        if not 0 < match_similarity <= 1:
            raise ValueError("match_similarity must be in (0, 1]")
        self.capacity = capacity
        self.decay_tau = decay_tau
        self.forget_below = forget_below
        self.match_similarity = match_similarity
        self._items: dict[str, Experience] = {}
        self.evictions = 0
        self.forgotten = 0

    def store(self, experience: Experience) -> None:
        if len(self._items) >= self.capacity:
            weakest = min(self._items.values(), key=lambda e: (e.strength, e.stored_at))
            del self._items[weakest.experience_id]
            self.evictions += 1
        self._items[experience.experience_id] = experience

    def strength_at(self, experience: Experience, now: float) -> float:
        return experience.strength * math.exp(-max(0.0, now - experience.stored_at) / self.decay_tau)

    def prune(self, now: float) -> int:
        """Forget traces whose decayed strength fell below threshold."""
        dead = [k for k, e in self._items.items() if self.strength_at(e, now) < self.forget_below]
        for key in dead:
            del self._items[key]
        self.forgotten += len(dead)
        return len(dead)

    def live(self, now: float) -> list[Experience]:
        return [e for e in self._items.values() if self.strength_at(e, now) >= self.forget_below]

    def recall(self, features: Sequence[float], now: float, *, trusted_only: bool = True) -> Recall:
        best: tuple[float, Experience] | None = None
        for experience in self.live(now):
            if trusted_only and not experience.trusted:
                continue
            similarity = _cosine(features, experience.features)
            if similarity >= self.match_similarity and (best is None or similarity > best[0]):
                best = (similarity, experience)
        if best is None:
            return Recall(None, "none", 0.0)
        similarity, experience = best
        return Recall(experience.label, "episodic",
                      round(similarity * min(1.0, self.strength_at(experience, now)), 6),
                      experience.experience_id)

    def update(self, experience: Experience) -> None:
        if experience.experience_id in self._items:
            self._items[experience.experience_id] = experience

    def get(self, experience_id: str) -> Experience:
        return self._items[experience_id]

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()


class SlowLearner:
    """Linear softmax classifier trained by SGD: shared weights, slow learning."""

    def __init__(self, n_features: int, n_classes: int, *, learning_rate: float = 0.1,
                 seed: int = 0) -> None:
        if n_features < 1 or n_classes < 2 or learning_rate <= 0:
            raise ValueError("invalid slow learner shape or learning rate")
        rng = random.Random(seed)
        self.n_features = n_features
        self.n_classes = n_classes
        self.learning_rate = learning_rate
        self.weights = [[rng.gauss(0.0, 0.01) for _ in range(n_features)]
                        for _ in range(n_classes)]
        self.bias = [0.0] * n_classes
        self.updates = 0

    def probabilities(self, features: Sequence[float]) -> list[float]:
        logits = [sum(w * x for w, x in zip(row, features, strict=True)) + b
                  for row, b in zip(self.weights, self.bias, strict=True)]
        top = max(logits)
        exps = [math.exp(v - top) for v in logits]
        total = sum(exps)
        return [v / total for v in exps]

    def predict(self, features: Sequence[float]) -> Recall:
        probs = self.probabilities(features)
        label = max(range(self.n_classes), key=lambda k: (probs[k], -k))
        return Recall(label, "slow", round(probs[label], 6))

    def train_step(self, features: Sequence[float], label: int) -> None:
        if not 0 <= label < self.n_classes:
            raise ValueError("label out of range")
        probs = self.probabilities(features)
        for k in range(self.n_classes):
            error = probs[k] - (1.0 if k == label else 0.0)
            row = self.weights[k]
            for i, x in enumerate(features):
                row[i] -= self.learning_rate * error * x
            self.bias[k] -= self.learning_rate * error
        self.updates += 1


@dataclass(slots=True)
class CLSConfig:
    n_features: int
    n_classes: int
    online_learning: bool = True  # slow learner also sees each experience once, online
    learning_rate: float = 0.1
    episodic_capacity: int = 2_000
    decay_tau: float = 50.0
    forget_below: float = 0.2
    match_similarity: float = 0.98
    replay_trusted_only: bool = True
    seed: int = 0


@dataclass(slots=True)
class ComplementaryLearningSystem:
    config: CLSConfig
    episodic: FastEpisodicStore = field(init=False)
    slow: SlowLearner = field(init=False)
    now: float = 0.0
    replayed: int = 0
    _ids: Any = field(init=False)
    _rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        c = self.config
        self.episodic = FastEpisodicStore(capacity=c.episodic_capacity, decay_tau=c.decay_tau,
                                          forget_below=c.forget_below,
                                          match_similarity=c.match_similarity)
        self.slow = SlowLearner(c.n_features, c.n_classes, learning_rate=c.learning_rate,
                                seed=c.seed)
        self._ids = itertools.count(1)
        self._rng = random.Random(c.seed + 1)

    def advance(self, dt: float) -> int:
        if dt < 0 or not math.isfinite(dt):
            raise ValueError("time only moves forward")
        self.now += dt
        return self.episodic.prune(self.now)

    def experience(self, features: Sequence[float], label: int, *, source: str,
                   evidence: EvidenceKind = EvidenceKind.OBSERVED) -> Experience:
        if len(features) != self.config.n_features or not source.strip():
            raise ValueError("experience needs the configured feature size and a source")
        if not all(math.isfinite(v) for v in features):
            raise ValueError("features must be finite")
        review = Review.UNREVIEWED if evidence is EvidenceKind.INFERRED else Review.NOT_REQUIRED
        item = Experience(f"exp-{next(self._ids)}", tuple(float(v) for v in features), label,
                          source, evidence, review, self.now)
        self.episodic.store(item)
        if self.config.online_learning and (item.trusted or not self.config.replay_trusted_only):
            self.slow.train_step(item.features, label)
        return item

    def review(self, experience_id: str, *, reviewer: str, accept: bool) -> Experience:
        item = self.episodic.get(experience_id)
        if item.evidence is not EvidenceKind.INFERRED:
            raise ValueError("only inferred experiences need review")
        if not reviewer.strip() or reviewer == item.source:
            raise PermissionError("an inference must be reviewed by someone other than its source")
        reviewed = replace(item, review=Review.ACCEPTED if accept else Review.REJECTED)
        self.episodic.update(reviewed)
        return reviewed

    def sleep(self, replay_samples: int) -> dict[str, int]:
        """Offline consolidation: interleaved replay of live traces into the slow learner."""
        if replay_samples < 0:
            raise ValueError("replay_samples must be >= 0")
        pool = [e for e in self.episodic.live(self.now)
                if e.trusted or not self.config.replay_trusted_only]
        excluded = len(self.episodic.live(self.now)) - len(pool)
        if not pool:
            return {"replayed": 0, "pool": 0, "excluded_untrusted": excluded}
        weights = [self.episodic.strength_at(e, self.now) for e in pool]
        for _ in range(replay_samples):
            item = self._rng.choices(pool, weights=weights, k=1)[0]
            self.slow.train_step(item.features, item.label)
            self.episodic.update(replace(item, replay_count=item.replay_count + 1))
        self.replayed += replay_samples
        return {"replayed": replay_samples, "pool": len(pool), "excluded_untrusted": excluded}

    def recall(self, features: Sequence[float]) -> Recall:
        """Exact episodic match if one survives; otherwise the slow learner's answer."""
        episodic = self.episodic.recall(features, self.now)
        return episodic if episodic.label is not None else self.slow.predict(features)

    def snapshot(self) -> dict[str, Any]:
        live = self.episodic.live(self.now)
        return {
            "now": self.now,
            "episodic_live": len(live),
            "episodic_untrusted": sum(1 for e in live if not e.trusted),
            "episodic_forgotten": self.episodic.forgotten,
            "episodic_evictions": self.episodic.evictions,
            "slow_updates": self.slow.updates,
            "replayed": self.replayed,
            "storage": "bounded_process_memory_restart_resets_state",
        }


@dataclass(frozen=True, slots=True)
class ContinuumSnapshot:
    """Observable state of the nested multi-timescale continuum learner."""

    fast_updates: int
    medium_updates: int
    slow_consolidations: int
    surprise_ema: float
    surprising_stored: int


class NestedContinuumLearner:
    """Multi-timescale learner combining surprise gating (Titans/MIRAS) and
    nested consolidation frequencies (Nested Learning / Hope).

    Engineering abstraction (not biological consolidation):
    - Level 1 (fast weights): adapts every example using surprise-scaled SGD.
    - Level 2 (medium continuum buffer): retains surprising/high-error traces
      using Miras-style bounded momentum/decay and interleaves them periodically.
    - Level 3 (slow consolidated anchor): updates at lower frequency toward
      high-confidence parameters while applying an L2 retention anchor so new
      tasks do not erase previously consolidated weights.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        *,
        fast_lr: float = 0.08,
        medium_lr: float = 0.05,
        anchor_strength: float = 0.06,
        consolidation_period: int = 8,
        medium_capacity: int = 256,
        seed: int = 0,
    ) -> None:
        if n_features < 1 or n_classes < 2:
            raise ValueError("invalid continuum learner shape")
        if fast_lr <= 0 or medium_lr <= 0 or anchor_strength < 0 or consolidation_period < 1 or medium_capacity < 1:
            raise ValueError("invalid continuum hyperparameters")
        rng = random.Random(seed)
        self.n_features = n_features
        self.n_classes = n_classes
        self.fast_lr = fast_lr
        self.medium_lr = medium_lr
        self.anchor_strength = anchor_strength
        self.consolidation_period = consolidation_period
        self.medium_capacity = medium_capacity
        self.weights = [[rng.gauss(0.0, 0.01) for _ in range(n_features)] for _ in range(n_classes)]
        self.bias = [0.0] * n_classes
        self.anchor_weights = [row[:] for row in self.weights]
        self.anchor_bias = self.bias[:]
        self._surprise_buffer: deque[tuple[tuple[float, ...], int, float]] = deque(maxlen=medium_capacity)
        self._rng = random.Random(seed + 17)
        self.fast_updates = 0
        self.medium_updates = 0
        self.slow_consolidations = 0
        self.surprise_ema = 0.0
        self.surprising_stored = 0

    def probabilities(self, features: Sequence[float]) -> list[float]:
        logits = [
            sum(w * x for w, x in zip(row, features, strict=True)) + b
            for row, b in zip(self.weights, self.bias, strict=True)
        ]
        top = max(logits)
        exps = [math.exp(v - top) for v in logits]
        total = sum(exps)
        return [v / total for v in exps]

    def predict(self, features: Sequence[float]) -> Recall:
        probs = self.probabilities(features)
        label = max(range(self.n_classes), key=lambda k: (probs[k], -k))
        return Recall(label, "continuum", round(probs[label], 6))

    def _sgd_anchored_step(self, features: Sequence[float], label: int, lr: float) -> float:
        probs = self.probabilities(features)
        surprise = max(0.0, min(1.0, 1.0 - probs[label]))
        scale = 0.5 + surprise
        for k in range(self.n_classes):
            error = probs[k] - (1.0 if k == label else 0.0)
            row = self.weights[k]
            anchor_row = self.anchor_weights[k]
            for i, x in enumerate(features):
                reg = self.anchor_strength * (row[i] - anchor_row[i])
                row[i] -= lr * (scale * error * x + reg)
            bias_reg = self.anchor_strength * (self.bias[k] - self.anchor_bias[k])
            self.bias[k] -= lr * (scale * error + bias_reg)
        return surprise

    def train_step(self, features: Sequence[float], label: int) -> float:
        if not 0 <= label < self.n_classes:
            raise ValueError("label out of range")
        surprise = self._sgd_anchored_step(features, label, self.fast_lr)
        self.fast_updates += 1
        self.surprise_ema = 0.85 * self.surprise_ema + 0.15 * surprise
        if surprise >= 0.25 or len(self._surprise_buffer) < self.n_classes:
            self._surprise_buffer.append((tuple(float(v) for v in features), label, surprise))
            self.surprising_stored += 1

        if self.fast_updates % self.consolidation_period == 0 and self._surprise_buffer:
            # Nested medium-frequency continuum rehearsal weighted by surprise.
            items = list(self._surprise_buffer)
            weights = [max(0.05, s) for _, _, s in items]
            for feat, lbl, _ in self._rng.choices(items, weights=weights, k=min(4, len(items))):
                self._sgd_anchored_step(feat, lbl, self.medium_lr)
                self.medium_updates += 1
            # Slow anchor moves cautiously toward current parameters (exponential continuum update).
            blend = 0.2
            for k in range(self.n_classes):
                for i in range(self.n_features):
                    self.anchor_weights[k][i] = (
                        (1.0 - blend) * self.anchor_weights[k][i] + blend * self.weights[k][i]
                    )
                self.anchor_bias[k] = (1.0 - blend) * self.anchor_bias[k] + blend * self.bias[k]
            self.slow_consolidations += 1
        return surprise

    def snapshot(self) -> ContinuumSnapshot:
        return ContinuumSnapshot(
            fast_updates=self.fast_updates,
            medium_updates=self.medium_updates,
            slow_consolidations=self.slow_consolidations,
            surprise_ema=round(self.surprise_ema, 6),
            surprising_stored=self.surprising_stored,
        )
