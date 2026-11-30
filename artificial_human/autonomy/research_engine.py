"""Research Knowledge Lifecycle Engine: scheduled discovery, claim verification & gap proposals.

Monitors trusted research institutions (Google Research, DeepMind, Allen Institute, Nature,
Janelia, NIH BRAIN) via SSRF-safe DocsCrawler, classifies findings by evidence category
(never confusing blog posts with peer-reviewed science), detects architecture gaps, and
records attributed entries in PersistentKnowledgeStore awaiting owner benchmark validation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import re
from typing import Any
from urllib.parse import urlsplit

import httpx

from artificial_human.autonomy.knowledge_access import CrawledPage, DocsCrawler, validate_public_https_url
from artificial_human.autonomy.persistent_learning import PersistentKnowledgeStore

DEFAULT_RESEARCH_SOURCES: tuple[tuple[str, str], ...] = (
    ("https://research.google/", "Google Research"),
    ("https://deepmind.google/research/", "Google DeepMind Research"),
    ("https://ai.google/science/", "Google AI Science"),
    ("https://alleninstitute.org/brain-science/", "Allen Institute Brain Science"),
    ("https://www.nature.com/nrn/", "Nature Reviews Neuroscience"),
    ("https://www.nature.com/neuro/", "Nature Neuroscience"),
    ("https://www.janelia.org/", "HHMI Janelia Research Campus"),
    ("https://www.braininitiative.nih.gov/", "NIH BRAIN Initiative"),
)

_CAPABILITY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "metacognition": ("metacognition", "confidence calibration", "uncertainty", "self-monitor"),
    "social": ("social cognition", "theory of mind", "other agents", "intention"),
    "sleep": ("sleep", "consolidation", "replay", "forgetting", "dream"),
    "learning": ("continual learning", "titans", "miras", "nested learning", "plasticity", "stdp"),
    "connectomics": ("connectome", "h01", "malecns", "synaptic", "zapbench", "allen"),
    "executive": ("executive", "planning", "inhibition", "task switch"),
    "interoception": ("interoception", "affect", "emotion", "homeostasis", "motivation"),
    "perception": ("vision", "auditory", "multimodal", "sensory"),
    "memory": ("working memory", "episodic", "semantic", "associative"),
    "motor": ("motor", "embodied", "action"),
}


@dataclass(frozen=True, slots=True)
class ExtractedResearchFinding:
    finding_id: str
    url: str
    institution: str
    title: str
    claim: str
    capability: str
    evidence_category: str  # peer_reviewed | preprint | engineering_blog | unverified
    limitations: str
    validation_status: str  # awaiting_benchmark | validated

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ResearchGapProposal:
    proposal_id: str
    capability: str
    finding_id: str
    rationale: str
    owner_review_required: bool = True

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_evidence_category(url: str, text: str) -> str:
    """Separate peer-reviewed journals from preprints and engineering blogs cleanly."""
    host = (urlsplit(url).hostname or "").casefold()
    lower = text.casefold()
    if "nature.com" in host or "doi:" in lower or "peer-reviewed" in lower:
        return "peer_reviewed"
    if "arxiv.org" in host or "biorxiv.org" in host or "preprint" in lower:
        return "preprint"
    if any(dom in host for dom in ("research.google", "deepmind.google", "ai.google", "alleninstitute.org", "janelia.org", "nih.gov")):
        return "engineering_blog"
    return "unverified"


def classify_capability(text: str) -> str:
    lower = text.casefold()
    best_cap = "general"
    best_hits = 0
    for cap, kws in _CAPABILITY_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in lower)
        if hits > best_hits:
            best_hits = hits
            best_cap = cap
    return best_cap


class ResearchKnowledgeEngine:
    """Lifecycle engine converting fetched scientific pages into classified gap proposals."""

    def __init__(
        self,
        *,
        knowledge_store: PersistentKnowledgeStore | None = None,
        sources: tuple[tuple[str, str], ...] = DEFAULT_RESEARCH_SOURCES,
    ) -> None:
        self.knowledge = knowledge_store or PersistentKnowledgeStore()
        self.sources = sources
        self.findings: list[ExtractedResearchFinding] = []
        self.gap_proposals: list[ResearchGapProposal] = []

    def process_pages(
        self,
        pages: list[CrawledPage],
        *,
        institution: str,
        current_capabilities: dict[str, str],
    ) -> dict[str, Any]:
        """Extract claims, assign evidence category, detect capability gaps & store knowledge."""
        new_findings: list[ExtractedResearchFinding] = []
        new_proposals: list[ResearchGapProposal] = []

        for page in pages:
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", page.text)
                if len(s.strip()) >= 35
            ]
            evidence_cat = classify_evidence_category(page.url, page.text)
            for idx, sentence in enumerate(sentences[:6]):
                cap = classify_capability(f"{page.title} {sentence}")
                fid = f"res_{hashlib.sha256(f'{page.url}:{idx}:{sentence[:60]}'.encode()).hexdigest()[:12]}"
                finding = ExtractedResearchFinding(
                    finding_id=fid,
                    url=page.url,
                    institution=institution,
                    title=page.title or page.url,
                    claim=sentence[:500],
                    capability=cap,
                    evidence_category=evidence_cat,
                    limitations=(
                        "Engineering/institutional communication; requires independent reproduction & benchmark."
                        if evidence_cat != "peer_reviewed"
                        else "Verify organism boundary conditions before generalizing."
                    ),
                    validation_status="awaiting_benchmark",
                )
                self.findings.append(finding)
                new_findings.append(finding)

                self.knowledge.learn(
                    title=f"[{evidence_cat}] {finding.title[:90]}",
                    content=f"Claim: {finding.claim}\nLimitations: {finding.limitations}",
                    topic=f"research.{cap}",
                    source_url=page.url,
                    license_spdx="NOASSERTION",
                    attribution=institution,
                    logical_key=f"research:{fid}",
                    confidence=0.82 if evidence_cat == "peer_reviewed" else 0.62,
                    tags=("research", evidence_cat, cap),
                )

                # Detect whether the capability is currently missing or partial.
                cur_state = current_capabilities.get(cap, "missing").casefold()
                if cur_state in {"missing", "partial", "needs implementation", "needs completion"}:
                    pid = f"rgap_{fid}"
                    gap = ResearchGapProposal(
                        proposal_id=pid,
                        capability=cap,
                        finding_id=fid,
                        rationale=(
                            f"{institution} ({evidence_cat}) highlights '{finding.claim[:120]}' "
                            f"while local capability '{cap}' is '{cur_state}'."
                        ),
                    )
                    self.gap_proposals.append(gap)
                    new_proposals.append(gap)

        return {
            "findings_extracted": len(new_findings),
            "gap_proposals_created": len(new_proposals),
            "findings": [f.as_dict() for f in new_findings],
            "gap_proposals": [p.as_dict() for p in new_proposals],
        }

    def run_discovery_cycle(
        self,
        *,
        seed_urls: tuple[tuple[str, str], ...] | None = None,
        current_capabilities: dict[str, str] | None = None,
        max_pages_per_source: int = 2,
        transport: httpx.BaseTransport | None = None,
    ) -> dict[str, Any]:
        """Execute one scheduled research fetch -> classify -> gap comparison cycle."""
        targets = seed_urls or self.sources[:2]
        caps = current_capabilities or {}
        all_pages: list[tuple[str, list[CrawledPage]]] = []
        errors: list[str] = []
        crawler = DocsCrawler(transport=transport)
        try:
            for url, inst in targets:
                validate_public_https_url(url)
                try:
                    pages = crawler.crawl(url, max_pages=max_pages_per_source, max_depth=1)
                    all_pages.append((inst, pages))
                except Exception as exc:
                    errors.append(f"{url}: {type(exc).__name__}")
        finally:
            crawler.close()

        summary_findings = 0
        summary_proposals = 0
        for inst, pages in all_pages:
            res = self.process_pages(pages, institution=inst, current_capabilities=caps)
            summary_findings += int(res["findings_extracted"])
            summary_proposals += int(res["gap_proposals_created"])

        return {
            "sources_scanned": len(targets),
            "findings_extracted": summary_findings,
            "gap_proposals_created": summary_proposals,
            "errors": errors,
        }
