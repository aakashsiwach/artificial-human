"""Option C Neural Knowledge Engine: source-seeded concepts encoded into neural units & plasticity."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
import json
from pathlib import Path
import re
from threading import RLock
from typing import Any

from artificial_human.neural.knowledge.catalog import (
    NEURAL_KNOWLEDGE_SEED,
    NeuralDomainGroup,
    SourceConcept,
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9+#._-]{2,}")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.casefold()):
        cleaned = raw.strip("._-")
        if cleaned:
            tokens.append(cleaned)
        if any(sep in cleaned for sep in ("_", "-", ".")):
            for part in re.split(r"[_.-]+", cleaned):
                if len(part) >= 2:
                    tokens.append(part)
    return tokens


@dataclass(slots=True)
class NeuralConceptUnit:
    """In-process neural unit encoding one programming/tech/architecture/AI concept."""

    concept_id: str
    name: str
    domain_group: NeuralDomainGroup
    category: str
    summary: str
    key_principles: tuple[str, ...]
    tags: tuple[str, ...]
    baseline_strength: float = 0.75
    activation_count: int = 0
    plasticity_boost: float = 0.0
    learned_source: str = "source_code_seed"
    updated_at: str = field(default_factory=_utc_now)

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["effective_strength"] = round(min(1.0, self.baseline_strength + self.plasticity_boost), 4)
        return payload


@dataclass(slots=True)
class SynapticLink:
    """Weighted associative synapse connecting two neural concept units."""

    source_id: str
    target_id: str
    weight: float = 0.45
    co_activations: int = 0


@dataclass(frozen=True, slots=True)
class NeuralKnowledgeHit:
    concept_id: str
    name: str
    domain_group: NeuralDomainGroup
    category: str
    summary: str
    key_principles: tuple[str, ...]
    activation_score: float
    spread_from: tuple[str, ...]
    effective_strength: float
    learned_source: str

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["key_principles"] = list(self.key_principles)
        payload["spread_from"] = list(self.spread_from)
        return payload


class CoreNeuralKnowledgeNetwork:
    """Bounded RAM neural representation seeded from source code with Hebbian plasticity & checkpointing."""

    def __init__(
        self,
        *,
        seed_concepts: tuple[SourceConcept, ...] = NEURAL_KNOWLEDGE_SEED,
        max_concepts: int = 512,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        self._lock = RLock()
        self._max_concepts = max(64, max_concepts)
        self._checkpoint_path: Path | None = Path(checkpoint_path) if checkpoint_path else None
        self._units: dict[str, NeuralConceptUnit] = {}
        self._synapses: dict[tuple[str, str], SynapticLink] = {}
        self._load_seed(seed_concepts)
        if self._checkpoint_path is not None and self._checkpoint_path.is_file():
            try:
                raw = json.loads(self._checkpoint_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self.restore_checkpoint(raw, persist=False)
            except (OSError, ValueError):
                pass

    def _load_seed(self, seed_concepts: tuple[SourceConcept, ...]) -> None:
        with self._lock:
            for item in seed_concepts:
                self._units[item.concept_id] = NeuralConceptUnit(
                    concept_id=item.concept_id,
                    name=item.name,
                    domain_group=item.domain_group,
                    category=item.category,
                    summary=item.summary,
                    key_principles=item.key_principles,
                    tags=item.tags,
                    baseline_strength=0.75,
                    learned_source="source_code_seed",
                )
            for item in seed_concepts:
                for rel in item.related_ids:
                    if rel in self._units and rel != item.concept_id:
                        self._add_bidirectional_synapse(item.concept_id, rel, weight=0.45)

    def _add_bidirectional_synapse(self, a: str, b: str, *, weight: float) -> None:
        for src, dst in ((a, b), (b, a)):
            key = (src, dst)
            if key not in self._synapses:
                self._synapses[key] = SynapticLink(source_id=src, target_id=dst, weight=weight)

    def learn_concept(
        self,
        *,
        concept_id: str,
        name: str,
        domain_group: NeuralDomainGroup,
        category: str,
        summary: str,
        key_principles: tuple[str, ...] = (),
        related_ids: tuple[str, ...] = (),
        tags: tuple[str, ...] = (),
        source: str = "experience_learning",
    ) -> NeuralConceptUnit:
        """Encode or adapt a concept into Sky's neural network via plasticity."""
        cid = concept_id.strip().casefold().replace(" ", "_")
        if not cid or not name.strip() or not summary.strip():
            raise ValueError("concept_id, name, and summary are required")
        with self._lock:
            now = _utc_now()
            if cid in self._units:
                unit = self._units[cid]
                unit.summary = summary.strip()
                if key_principles:
                    unit.key_principles = tuple(dict.fromkeys([*unit.key_principles, *key_principles]))[:6]
                if tags:
                    unit.tags = tuple(dict.fromkeys([*unit.tags, *tags]))[:10]
                unit.plasticity_boost = min(0.25, round(unit.plasticity_boost + 0.05, 4))
                unit.learned_source = source.strip() or "experience_learning"
                unit.updated_at = now
            else:
                if len(self._units) >= self._max_concepts:
                    # Evict least-activated non-seed concept first if full.
                    evictable = [
                        u for u in self._units.values() if u.learned_source != "source_code_seed"
                    ] or list(self._units.values())
                    evictable.sort(key=lambda u: (u.activation_count, u.updated_at))
                    victim = evictable[0].concept_id
                    self._units.pop(victim, None)
                    for key in [k for k in self._synapses if victim in k]:
                        self._synapses.pop(key, None)
                unit = NeuralConceptUnit(
                    concept_id=cid,
                    name=name.strip(),
                    domain_group=domain_group,
                    category=category.strip() or "general",
                    summary=summary.strip(),
                    key_principles=tuple(key_principles[:6]),
                    tags=tuple(tags[:10]),
                    baseline_strength=0.72,
                    plasticity_boost=0.05,
                    learned_source=source.strip() or "experience_learning",
                    updated_at=now,
                )
                self._units[cid] = unit
            for rel in related_ids:
                rel_clean = rel.strip().casefold()
                if rel_clean in self._units and rel_clean != cid:
                    self._add_bidirectional_synapse(cid, rel_clean, weight=0.50)
                    self.reinforce_association(cid, rel_clean, delta=0.05)
            self._save_checkpoint_locked()
            return unit

    def reinforce_association(self, source_id: str, target_id: str, *, delta: float = 0.04) -> None:
        """Strengthen bidirectional Hebbian synapse weights within [0.1, 0.98]."""
        with self._lock:
            for key in ((source_id, target_id), (target_id, source_id)):
                if key in self._synapses:
                    link = self._synapses[key]
                    link.weight = round(max(0.10, min(0.98, link.weight + delta)), 4)
                    link.co_activations += 1

    def recall(self, query: str, *, top_k: int = 5, reinforce: bool = True) -> list[NeuralKnowledgeHit]:
        """Activate matching neurons and spread activation across synaptic neighbors."""
        q_tokens = set(_tokenize(query))
        if not q_tokens:
            return []
        with self._lock:
            direct_scores: dict[str, float] = {}
            for cid, unit in self._units.items():
                name_tokens = set(_tokenize(f"{unit.name} {cid}"))
                body_tokens = set(_tokenize(
                    f"{unit.category} {unit.summary} {' '.join(unit.key_principles)} {' '.join(unit.tags)}"
                ))
                name_hits = len(q_tokens & name_tokens)
                body_hits = len(q_tokens & body_tokens)
                if name_hits or body_hits:
                    strength = min(1.0, unit.baseline_strength + unit.plasticity_boost)
                    direct_scores[cid] = round((name_hits * 2.5 + body_hits * 0.65) * strength, 4)

            if not direct_scores:
                return []

            total_scores: dict[str, float] = dict(direct_scores)
            spread_sources: dict[str, list[str]] = {cid: [] for cid in direct_scores}
            # 1-hop associative spread across strongest directly activated neurons
            top_direct = sorted(direct_scores.items(), key=lambda pair: pair[1], reverse=True)[:4]
            for src_id, src_score in top_direct:
                for (s, d), link in self._synapses.items():
                    if s == src_id and d in self._units:
                        spread = round(src_score * link.weight * 0.35, 4)
                        if spread > 0.15:
                            total_scores[d] = round(total_scores.get(d, 0.0) + spread, 4)
                            spread_sources.setdefault(d, []).append(src_id)

            ranked = sorted(total_scores.items(), key=lambda pair: pair[1], reverse=True)[: max(1, top_k)]
            if reinforce:
                active_ids = [cid for cid, _ in ranked]
                for cid in active_ids:
                    unit = self._units[cid]
                    unit.activation_count += 1
                    unit.plasticity_boost = min(0.25, round(unit.plasticity_boost + 0.01, 4))
                if len(active_ids) >= 2:
                    self.reinforce_association(active_ids[0], active_ids[1], delta=0.02)

            hits: list[NeuralKnowledgeHit] = []
            for cid, score in ranked:
                unit = self._units[cid]
                hits.append(
                    NeuralKnowledgeHit(
                        concept_id=cid,
                        name=unit.name,
                        domain_group=unit.domain_group,
                        category=unit.category,
                        summary=unit.summary,
                        key_principles=unit.key_principles,
                        activation_score=score,
                        spread_from=tuple(dict.fromkeys(spread_sources.get(cid, []))),
                        effective_strength=round(min(1.0, unit.baseline_strength + unit.plasticity_boost), 4),
                        learned_source=unit.learned_source,
                    )
                )
            return hits

    def answer_without_llm(self, query: str, *, top_k: int = 4) -> dict[str, Any]:
        """Recall encoded programming/technology/architecture concepts deterministically without an LLM."""
        hits = self.recall(query, top_k=top_k, reinforce=True)
        if not hits:
            return {
                "known": False,
                "answer": "No matching concept is currently activated in Sky's core neural knowledge network.",
                "hits": [],
                "llm_used": False,
            }
        lead = hits[0]
        principles = " ".join(lead.key_principles[:2])
        related = ", ".join(h.name for h in hits[1:4])
        answer = f"{lead.name} ({lead.domain_group}): {lead.summary}"
        if principles:
            answer += f" Key principles: {principles}"
        if related:
            answer += f" Related neural associations: {related}."
        return {
            "known": True,
            "answer": answer,
            "hits": [h.as_dict() for h in hits],
            "llm_used": False,
        }

    def export_checkpoint(self) -> dict[str, Any]:
        """Export full neural concept units & learned synaptic weights for Option C checkpointing."""
        with self._lock:
            return {
                "version": "1.0",
                "exported_at": _utc_now(),
                "concepts": [u.as_dict() for u in self._units.values()],
                "synapses": [
                    {
                        "source_id": link.source_id,
                        "target_id": link.target_id,
                        "weight": link.weight,
                        "co_activations": link.co_activations,
                    }
                    for link in self._synapses.values()
                ],
            }

    def _save_checkpoint_locked(self) -> bool:
        if self._checkpoint_path is None:
            return False
        self._checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.export_checkpoint()
        tmp = self._checkpoint_path.with_suffix(self._checkpoint_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._checkpoint_path)
        return True

    def save_checkpoint(self) -> bool:
        """Persist current neural units & synaptic weights when checkpoint_path is set."""
        with self._lock:
            return self._save_checkpoint_locked()

    def restore_checkpoint(
        self,
        checkpoint: dict[str, Any],
        *,
        persist: bool = True,
    ) -> dict[str, int]:
        """Restore learned neural knowledge units & synaptic weights from a checkpoint dict."""
        concepts = checkpoint.get("concepts") or []
        synapses = checkpoint.get("synapses") or []
        restored_concepts = 0
        restored_synapses = 0
        with self._lock:
            for item in concepts:
                cid = str(item.get("concept_id") or "").strip()
                if not cid:
                    continue
                self._units[cid] = NeuralConceptUnit(
                    concept_id=cid,
                    name=str(item.get("name") or cid),
                    domain_group=item.get("domain_group") or "technology_neurons",
                    category=str(item.get("category") or "general"),
                    summary=str(item.get("summary") or ""),
                    key_principles=tuple(item.get("key_principles") or ()),
                    tags=tuple(item.get("tags") or ()),
                    baseline_strength=float(item.get("baseline_strength") or 0.75),
                    activation_count=int(item.get("activation_count") or 0),
                    plasticity_boost=float(item.get("plasticity_boost") or 0.0),
                    learned_source=str(item.get("learned_source") or "checkpoint_restored"),
                    updated_at=str(item.get("updated_at") or _utc_now()),
                )
                restored_concepts += 1
            for syn in synapses:
                s = str(syn.get("source_id") or "")
                d = str(syn.get("target_id") or "")
                if s in self._units and d in self._units and s != d:
                    self._synapses[(s, d)] = SynapticLink(
                        source_id=s,
                        target_id=d,
                        weight=float(syn.get("weight") or 0.45),
                        co_activations=int(syn.get("co_activations") or 0),
                    )
                    restored_synapses += 1
            if persist:
                self._save_checkpoint_locked()
        return {"restored_concepts": restored_concepts, "restored_synapses": restored_synapses}

    def status(self) -> dict[str, Any]:
        with self._lock:
            by_group = Counter(u.domain_group for u in self._units.values())
            by_category = Counter(u.category for u in self._units.values())
            total_activations = sum(u.activation_count for u in self._units.values())
            return {
                "architecture": "option_c_source_seeded_neural_plasticity",
                "external_database_required": False,
                "checkpoint_persisted": self._checkpoint_path is not None,
                "concept_count": len(self._units),
                "synapse_count": len(self._synapses),
                "total_activations": total_activations,
                "domain_groups": dict(sorted(by_group.items())),
                "categories": dict(sorted(by_category.items())),
            }


__all__ = [
    "CoreNeuralKnowledgeNetwork",
    "NeuralConceptUnit",
    "NeuralKnowledgeHit",
    "SynapticLink",
]
