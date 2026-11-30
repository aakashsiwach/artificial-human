"""End-to-end study material detection, extraction, semantic/neural learning & verification.

Connects chat/API study requests directly to existing ``SemanticKnowledgeGraph``,
``CoreNeuralKnowledgeNetwork``, ``LearningAssessmentEngine``, and ``LearningEventLog``
without duplicating learning engines or requiring an external LLM call.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import TYPE_CHECKING, Any

from artificial_human.knowledge.semantic_graph import SemanticKnowledgeGraph
from artificial_human.learning.assessment_engine import (
    AssessmentQuestion,
    LearningAssessmentEngine,
)
from artificial_human.learning.learning_events import LearningEvent, SourceKind
from artificial_human.neural.knowledge.catalog import NeuralDomainGroup

if TYPE_CHECKING:
    from artificial_human.organism import ArtificialOrganism

_STUDY_TRIGGER_RE = re.compile(
    r"(?:please\s+)?(?:study|learn|ingest|memorize|assimilate)\s+"
    r"(?:this|these|the\s+following)?\s*(?:material|documentation|docs|notes|article|guide|content|code)?"
    r"[\s:,-]*(.*)$",
    re.IGNORECASE | re.DOTALL,
)
_SOURCE_LINE_RE = re.compile(
    r"^\s*(?:source|reference|provenance|url)\s*:\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)
_URL_RE = re.compile(r"https?://[^\s)>\"']+")
_HEADING_RE = re.compile(r"^\s*#{1,4}\s+(.+?)\s*$")
_BULLET_KV_RE = re.compile(
    r"^\s*(?:[-*]|\d+[.)])\s+`?([A-Za-z0-9_.*+-]{2,60}(?:\(\))?(?:\s+[A-Za-z0-9_.*+-]{1,40}){0,3})`?\s*(?::|-|—)\s+(.+)$"
)
_CODE_SPAN_RE = re.compile(r"`([^`]{3,100})`")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "when", "where",
    "which", "what", "how", "using", "used", "without", "can", "also", "only",
    "your", "about", "does", "allows", "provides", "returns", "stage", "method",
})


@dataclass(frozen=True, slots=True)
class StudyIntent:
    has_study_intent: bool
    has_material: bool
    material_text: str
    source_ref: str
    source_kind: SourceKind


@dataclass(frozen=True, slots=True)
class ExtractedConcept:
    concept_id: str
    name: str
    domain_group: NeuralDomainGroup
    category: str
    summary: str
    key_principles: tuple[str, ...]
    examples: tuple[str, ...]
    limitations: tuple[str, ...]
    related_ids: tuple[str, ...]
    tags: tuple[str, ...]
    expected_keywords: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StudyIngestionResult:
    executed: bool
    authorized: bool
    has_material: bool
    source_ref: str
    learned_concepts: tuple[dict[str, Any], ...]
    relations_added: int
    llm_free_verification: dict[str, Any]
    persisted_checkpoint: bool
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["learned_concepts"] = list(self.learned_concepts)
        return payload


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    return cleaned[:48] or "concept"


def _infer_domain(text: str) -> tuple[NeuralDomainGroup, str, tuple[str, ...]]:
    lower = text.casefold()
    related: list[str] = []
    if any(k in lower for k in ("java", "jvm", "completablefuture", "spring", "maven")):
        related.append("java")
        return "programming_neurons", "java", tuple(related)
    if any(k in lower for k in ("python", "fastapi", "pytest", "asyncio", "django")):
        related.append("python")
        return "programming_neurons", "python", tuple(related)
    if any(k in lower for k in ("typescript", "javascript", "react", "next.js", "node")):
        related.append("typescript")
        return "programming_neurons", "javascript_typescript", tuple(related)
    if any(k in lower for k in ("sql", "postgres", "sqlite", "redis", "database", "mongodb")):
        related.append("postgresql")
        return "technology_neurons", "databases", tuple(related)
    if any(k in lower for k in ("docker", "kubernetes", "aws", "cloud", "ci/cd", "render")):
        related.append("docker")
        return "technology_neurons", "cloud_devops", tuple(related)
    if any(k in lower for k in ("neural", "synapse", "plasticity", "hebbian", "transformer")):
        related.append("lif_neurons")
        return "ai_neurons", "neural_systems", tuple(related)
    return "architecture_neurons", "software_architecture", ()


def detect_study_intent(message: str) -> StudyIntent:
    """Detect whether a user message asks Sky to study/ingest supplied material."""
    raw = (message or "").strip()
    if not raw:
        return StudyIntent(False, False, "", "user_study_material", SourceKind.USER_CORRECTION)

    lower = raw.casefold()
    trigger_match = _STUDY_TRIGGER_RE.search(raw)
    explicit_phrases = (
        "study this material",
        "study the following",
        "study these notes",
        "learn this material",
        "ingest this",
        "study and remember",
        "study:",
    )
    has_intent = bool(any(phrase in lower for phrase in explicit_phrases))
    if not has_intent and trigger_match:
        prefix_word = raw[: trigger_match.start() + 12].casefold()
        if any(w in prefix_word for w in ("study ", "learn ", "ingest ", "assimilate ")):
            # Trigger only when followed by structured multi-line material or ":" payload.
            candidate_body = (trigger_match.group(1) or "").strip()
            if "\n" in raw or ":" in raw[:60] or len(candidate_body) >= 90:
                has_intent = True

    if not has_intent:
        return StudyIntent(False, False, "", "user_study_material", SourceKind.USER_CORRECTION)

    body = trigger_match.group(1).strip() if trigger_match else raw
    source_ref = "owner_supplied_study_material"
    src_match = _SOURCE_LINE_RE.search(body)
    if src_match:
        source_ref = src_match.group(1).strip()[:160]
        body = _SOURCE_LINE_RE.sub("", body).strip()
    elif _URL_RE.search(body):
        source_ref = _URL_RE.search(body).group(0)[:160]  # type: ignore[union-attr]

    # Reject bare filler like "please." with no technical content.
    word_tokens = re.findall(r"[a-zA-Z0-9]{2,}", body)
    filler_only = len(word_tokens) < 8 or body.casefold() in {"none", "nothing", "attached", "no material"}
    has_material = (len(body) >= 35) and not filler_only

    src_lower = source_ref.casefold()
    source_kind = (
        SourceKind.OFFICIAL_DOCS
        if any(tag in src_lower for tag in ("docs.oracle", "official", "specification", "rfc", "python.org", "developer.mozilla"))
        else SourceKind.TEXTBOOK_CURRICULUM
        if any(tag in src_lower for tag in ("textbook", "curriculum", "guide", "tutorial"))
        else SourceKind.USER_CORRECTION
    )
    return StudyIntent(
        has_study_intent=True,
        has_material=has_material,
        material_text=body,
        source_ref=source_ref,
        source_kind=source_kind,
    )


def _extract_keywords(name: str, summary: str) -> tuple[str, ...]:
    words = re.findall(r"[A-Za-z0-9]{3,}", f"{name} {summary}")
    seen: list[str] = []
    for w in words:
        lw = w.casefold()
        if lw in _STOPWORDS:
            continue
        if lw not in seen:
            seen.append(w)
        if len(seen) >= 4:
            break
    return tuple(seen) or (name.split()[0],)


def extract_concepts_from_material(
    material: str,
    *,
    source_ref: str = "owner_supplied_study_material",
) -> list[ExtractedConcept]:
    """Parse structured headings, method/concept bullets & paragraphs deterministically (no LLM)."""
    text = material.strip()
    if not text:
        return []

    domain_group, category, base_related = _infer_domain(text)
    extracted: list[ExtractedConcept] = []
    seen_ids: set[str] = set()

    current_heading = ""
    current_lines: list[str] = []
    bullets: list[tuple[str, str]] = []

    for line in text.splitlines():
        h_match = _HEADING_RE.match(line)
        if h_match:
            if current_heading and current_lines:
                _append_section_concept(
                    extracted,
                    seen_ids,
                    title=current_heading,
                    body=" ".join(current_lines),
                    domain_group=domain_group,
                    category=category,
                    related=base_related,
                )
            current_heading = h_match.group(1).strip()
            current_lines = []
            continue

        b_match = _BULLET_KV_RE.match(line)
        if b_match:
            term = b_match.group(1).strip().rstrip("()")
            desc = b_match.group(2).strip()
            bullets.append((term, desc))
        elif line.strip():
            current_lines.append(line.strip())

    if current_heading and current_lines:
        _append_section_concept(
            extracted,
            seen_ids,
            title=current_heading,
            body=" ".join(current_lines),
            domain_group=domain_group,
            category=category,
            related=base_related,
        )

    # If bullet definitions exist (e.g. supplyAsync, thenApply, exceptionally), extract each cleanly.
    bullet_ids: list[str] = []
    for term, desc in bullets[:10]:
        cid = _slugify(term)
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        bullet_ids.append(cid)
        examples = tuple(_CODE_SPAN_RE.findall(desc)[:2])
        lim = tuple(
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", desc)
            if any(w in s.casefold() for w in ("block", "cannot", "default", "exception", "thread", "limit", "avoid"))
        )[:2]
        extracted.append(
            ExtractedConcept(
                concept_id=cid,
                name=term,
                domain_group=domain_group,
                category=category,
                summary=desc[:420],
                key_principles=(desc[:240],),
                examples=examples,
                limitations=lim,
                related_ids=base_related,
                tags=(category, term.casefold()),
                expected_keywords=_extract_keywords(term, desc),
            )
        )

    # Fallback when material is a continuous paragraph without headings or bullet colons.
    if not extracted:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", " ".join(current_lines or text.splitlines())) if s.strip()]
        lead = sentences[0] if sentences else text[:180]
        # Prefer Capitalized / PascalCase / CamelCase technical identifier as primary concept name.
        tech_matches = re.findall(r"\b([A-Z][A-Za-z0-9_]{2,}|CompletableFuture|ForkJoinPool|FastAPI|PostgreSQL)\b", text)
        title = tech_matches[0] if tech_matches else " ".join(lead.split()[:4]).strip(".,:")
        cid = _slugify(title)
        examples = tuple(_CODE_SPAN_RE.findall(text)[:3])
        limitations = tuple(
            s for s in sentences if any(w in s.casefold() for w in ("block", "cannot", "limitation", "caution", "thread", "deadlock"))
        )[:2]
        extracted.append(
            ExtractedConcept(
                concept_id=cid,
                name=title,
                domain_group=domain_group,
                category=category,
                summary=" ".join(sentences[:3])[:480] or text[:480],
                key_principles=tuple(sentences[:4]),
                examples=examples,
                limitations=limitations,
                related_ids=base_related,
                tags=(category, cid),
                expected_keywords=_extract_keywords(title, " ".join(sentences[:2])),
            )
        )

    # Link sibling concepts in the same study session so neural spreading activation works across them.
    if len(extracted) > 1:
        lead_id = extracted[0].concept_id
        enriched: list[ExtractedConcept] = []
        for idx, item in enumerate(extracted):
            peers = tuple(
                other.concept_id
                for other_idx, other in enumerate(extracted)
                if other_idx != idx and (idx == 0 or other_idx == 0)
            )
            merged_related = tuple(dict.fromkeys([*item.related_ids, *peers, lead_id if idx > 0 else ""]))
            merged_related = tuple(r for r in merged_related if r and r != item.concept_id)
            enriched.append(
                ExtractedConcept(
                    concept_id=item.concept_id,
                    name=item.name,
                    domain_group=item.domain_group,
                    category=item.category,
                    summary=item.summary,
                    key_principles=item.key_principles,
                    examples=item.examples,
                    limitations=item.limitations,
                    related_ids=merged_related,
                    tags=item.tags,
                    expected_keywords=item.expected_keywords,
                )
            )
        return enriched
    return extracted


def _append_section_concept(
    target: list[ExtractedConcept],
    seen_ids: set[str],
    *,
    title: str,
    body: str,
    domain_group: NeuralDomainGroup,
    category: str,
    related: tuple[str, ...],
) -> None:
    clean_body = " ".join(body.split())
    if len(clean_body) < 12:
        return
    cid = _slugify(title)
    if cid in seen_ids:
        return
    seen_ids.add(cid)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_body) if s.strip()]
    examples = tuple(_CODE_SPAN_RE.findall(clean_body)[:3])
    limitations = tuple(
        s for s in sentences if any(w in s.casefold() for w in ("block", "cannot", "limitation", "default", "exception", "thread"))
    )[:2]
    target.append(
        ExtractedConcept(
            concept_id=cid,
            name=title.strip()[:80],
            domain_group=domain_group,
            category=category,
            summary=" ".join(sentences[:3])[:480] or clean_body[:480],
            key_principles=tuple(sentences[:4]),
            examples=examples,
            limitations=limitations,
            related_ids=related,
            tags=(category, cid),
            expected_keywords=_extract_keywords(title, clean_body),
        )
    )


def ingest_study_material(
    organism: ArtificialOrganism,
    *,
    message: str,
    actor: str,
    is_owner: bool,
    source_override: str | None = None,
) -> StudyIngestionResult:
    """Run full LLM-free study ingestion into SemanticGraph, CoreNeuralKnowledge & Assessor."""
    intent = detect_study_intent(message)
    if not intent.has_study_intent:
        material = message.strip()
        if len(material) < 35:
            return StudyIngestionResult(
                executed=False,
                authorized=is_owner,
                has_material=False,
                source_ref=source_override or intent.source_ref,
                learned_concepts=(),
                relations_added=0,
                llm_free_verification={"passed": False, "llm_used": False},
                persisted_checkpoint=False,
                error="No study material supplied.",
            )
    else:
        material = intent.material_text

    source_ref = (source_override or intent.source_ref).strip() or "owner_supplied_study_material"
    if not is_owner:
        return StudyIngestionResult(
            executed=False,
            authorized=False,
            has_material=bool(material and len(material) >= 35),
            source_ref=source_ref,
            learned_concepts=(),
            relations_added=0,
            llm_free_verification={"passed": False, "llm_used": False},
            persisted_checkpoint=False,
            error="Core neural and semantic knowledge updates require owner authorization.",
        )

    if len(material) < 35:
        return StudyIngestionResult(
            executed=False,
            authorized=True,
            has_material=False,
            source_ref=source_ref,
            learned_concepts=(),
            relations_added=0,
            llm_free_verification={"passed": False, "llm_used": False},
            persisted_checkpoint=False,
            error="Study request did not contain enough substantive material to extract concepts.",
        )

    concepts = extract_concepts_from_material(material, source_ref=source_ref)
    if not concepts:
        return StudyIngestionResult(
            executed=False,
            authorized=True,
            has_material=False,
            source_ref=source_ref,
            learned_concepts=(),
            relations_added=0,
            llm_free_verification={"passed": False, "llm_used": False},
            persisted_checkpoint=False,
            error="Could not extract structured concepts from the supplied material.",
        )

    graph: SemanticKnowledgeGraph = organism.semantic_graph
    assessor: LearningAssessmentEngine = organism.assessment_engine
    learned_summaries: list[dict[str, Any]] = []
    relations_added = 0
    questions: list[AssessmentQuestion] = []

    for c in concepts:
        # 1. Store verified concept node in SemanticKnowledgeGraph.
        graph.upsert_concept(
            concept_id=c.concept_id,
            name=c.name,
            definition=c.summary,
            topic=c.category,
            source=source_ref,
            source_kind=intent.source_kind,
            examples=c.examples,
            promote_verified=True,
        )
        # 2. Store concept unit & synaptic links in CoreNeuralKnowledgeNetwork.
        unit = organism.neural_knowledge.learn_concept(
            concept_id=c.concept_id,
            name=c.name,
            domain_group=c.domain_group,
            category=c.category,
            summary=c.summary,
            key_principles=c.key_principles,
            related_ids=c.related_ids,
            tags=c.tags,
            source=source_ref,
        )
        organism.learning_events.emit(
            LearningEvent(
                event_type="knowledge.verified",
                subject=f"{c.category}.{c.concept_id}",
                source=f"study_pipeline:{actor}",
                outcome="verified",
                confidence=round(min(1.0, unit.baseline_strength + unit.plasticity_boost), 4),
            )
        )
        learned_summaries.append({
            "concept_id": unit.concept_id,
            "name": unit.name,
            "domain_group": unit.domain_group,
            "category": unit.category,
            "limitations": list(c.limitations),
            "source": source_ref,
        })
        questions.append(
            AssessmentQuestion(
                question_id=f"study-check-{c.concept_id}",
                concept_id=c.concept_id,
                difficulty="intermediate",
                prompt=f"Explain {c.name} in {c.category}",
                expected_keywords=c.expected_keywords,
                is_heldout=True,
            )
        )

    # 3. Link concepts in SemanticKnowledgeGraph.
    for c in concepts:
        for rel_target in c.related_ids:
            if graph.get_concept(rel_target) is not None and rel_target != c.concept_id:
                graph.add_relation(c.concept_id, "uses", rel_target, source=source_ref)
                relations_added += 1

    # 4. Run LLM-free held-out verification on both SemanticKnowledgeGraph & CoreNeuralKnowledgeNetwork.
    eval_report = assessor.evaluate_suite(questions, split="heldout", hop_expand=True, emit_feedback=True)
    neural_recall_ok = 0
    for c in concepts:
        recall = organism.neural_knowledge.answer_without_llm(c.name, top_k=3)
        if recall.get("known") and recall.get("llm_used") is False:
            neural_recall_ok += 1

    persisted_cp = organism.neural_knowledge.save_checkpoint()
    organism.learning_events.emit(
        LearningEvent(
            event_type="neural.adaptation.completed",
            subject=f"study_batch:{concepts[0].concept_id}",
            source=f"study_pipeline:{actor}",
            outcome="verified",
            confidence=eval_report.accuracy,
        )
    )

    return StudyIngestionResult(
        executed=True,
        authorized=True,
        has_material=True,
        source_ref=source_ref,
        learned_concepts=tuple(learned_summaries),
        relations_added=relations_added,
        llm_free_verification={
            "llm_used": False,
            "semantic_graph_accuracy": eval_report.accuracy,
            "questions_checked": eval_report.total,
            "questions_passed": eval_report.correct,
            "neural_concepts_recalled": neural_recall_ok,
            "total_concepts_ingested": len(concepts),
            "passed": eval_report.accuracy >= 0.75 and neural_recall_ok == len(concepts),
        },
        persisted_checkpoint=persisted_cp,
    )


__all__ = [
    "ExtractedConcept",
    "StudyIngestionResult",
    "StudyIntent",
    "detect_study_intent",
    "extract_concepts_from_material",
    "ingest_study_material",
]
