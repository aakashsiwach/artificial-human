"""Honest capability registry for the Control Room and API.

Each entry states implementation status, the evidence category its outputs
carry, whether its state persists, and the command that reproduces its
evaluation. No metric values are hard-coded here: numbers live in the
benchmark reports produced by those commands, so the registry cannot drift
into fabricated figures.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

STATUSES = frozenset({"active", "partial", "experimental", "dormant"})
EVIDENCE = frozenset({"simulated", "observed", "predicted", "synthetic", "user_provided",
                      "instructed", "mixed"})
PERSISTENCE = frozenset({"volatile", "persistent", "configurable"})


@dataclass(frozen=True, slots=True)
class Capability:
    key: str
    title: str
    status: str
    evidence: str
    persistence: str
    in_live_runtime: bool
    evaluation: str | None
    doc: str
    limitation: str

    def __post_init__(self) -> None:
        if self.status not in STATUSES or self.evidence not in EVIDENCE \
                or self.persistence not in PERSISTENCE:
            raise ValueError(f"invalid capability labels for {self.key}")


CAPABILITIES: tuple[Capability, ...] = (
    Capability("neural_runtime", "Continuous LIF organism runtime", "active", "simulated",
               "volatile", True, "python scripts/evaluate_organism.py",
               "docs/CONTINUOUS_RUNTIME.md", "Reduced developmental LIF network; synthetic body"),
    Capability("personal_memory", "Consent-scoped personal memory", "active", "user_provided",
               "configurable", True, "artificial-human memory-eval --backend none",
               "docs/MEMORY.md", "Durable only with SQLite on a declared persistent volume"),
    Capability("connectome_data", "Connectome provenance store and graph analysis",
               "experimental", "synthetic", "volatile", False, "artificial-human connectome",
               "docs/CONNECTOMICS_DATA_FOUNDATION.md", "Synthetic fixture only; no real dataset"),
    Capability("activity_forecasting", "Activity forecasting and structure/activity alignment",
               "experimental", "predicted", "volatile", False, "artificial-human activity-eval",
               "docs/CONNECTOME_ACTIVITY.md", "Simulated recording; no ZAPBench data"),
    Capability("proofreading", "Cell identity and proofreading ledger", "experimental", "mixed",
               "volatile", False, None, "docs/CONNECTOME_IDENTITY_PROOFREADING.md",
               "Actors are not authenticated; not exposed via API"),
    Capability("connectome_circuits", "Connectome-informed LIF circuits with controls",
               "experimental", "simulated", "volatile", False, "artificial-human circuit-eval",
               "docs/CONNECTOME_CIRCUITS.md", "Hand-designed 8-neuron graph; assumed signs"),
    Capability("perception", "Consent-gated vision/audio/video perception", "partial",
               "predicted", "volatile", False, "artificial-human perception-eval",
               "docs/SEMANTIC_PERCEPTION.md", "Heuristic encoders; procedural stimuli; no ASR"),
    Capability("complementary_learning", "Episodic/slow learning with sleep replay",
               "experimental", "mixed", "volatile", False, "artificial-human learning-eval",
               "docs/COMPLEMENTARY_LEARNING.md", "Synthetic tasks; linear slow learner"),
    Capability("perceptual_learning", "Perception-to-learning integration loop",
               "experimental", "predicted", "volatile", False, "artificial-human integration-eval",
               "docs/INTEGRATED_PERCEPTUAL_LEARNING.md", "Procedural scenes; owner labels"),
    Capability("curriculum", "Provenance-aware curriculum graph", "partial", "instructed",
               "volatile", False, "artificial-human curriculum-eval", "docs/CURRICULUM_GRAPH.md",
               "One verified official syllabus; others are original summaries"),
    Capability("self_development", "Measured, human-reviewed code proposals", "partial",
               "mixed", "volatile", False, "artificial-human improvement-proposal",
               "docs/MEASURED_SELF_IMPROVEMENT.md",
               "Never applies, merges or deploys; sandbox execution is Linux/opt-in"),
    Capability("llm_reasoning", "Optional language-model adapter", "dormant", "predicted",
               "volatile", False, None, "docs/BRAIN.md",
               "Off unless a provider is configured; not required by core runtime"),
    Capability("nested_continuum_learning", "Nested surprise-gated continuum learner",
               "experimental", "mixed", "volatile", False, "artificial-human learning-eval",
               "docs/COMPLEMENTARY_LEARNING.md",
               "Linear multi-timescale softmax baseline inspired by Titans/MIRAS/Nested Learning"),
    Capability("morphology_metrics", "Synthetic morphology Sholl metrics & surface clouds",
               "experimental", "synthetic", "volatile", False,
               "python -m pytest tests/test_neural_morphology.py",
               "docs/SYNTHETIC_NEURON_MORPHOLOGY.md",
               "Geometric baseline only; not Google MoGen flow-matching weights"),
    Capability("closed_loop_contract", "Transactional closed-loop LIF stimulation contract",
               "experimental", "simulated", "volatile", False,
               "python -m pytest tests/test_research_extensions.py",
               "docs/CONTINUOUS_RUNTIME.md",
               "Software LIF simulator contract inspired by CL API; not biological wetware"),
    Capability("curated_knowledge_citations", "Read-only curated curriculum & research citations",
               "active", "instructed", "volatile", True,
               "python -m pytest tests/test_research_extensions.py",
               "docs/CURRICULUM_GRAPH.md",
               "Read-only seed search; covers bundled curriculum and research summaries only"),
    Capability("numeric_perception_api", "Privacy-strict numeric perception API",
               "active", "predicted", "volatile", True,
               "python -m pytest tests/test_research_extensions.py",
               "docs/SEMANTIC_PERCEPTION.md",
               "Rejects raw image/audio bytes; requires sensory_perception consent"),
    Capability("learning_pr_pipeline", "Owner-reviewed learning-to-GitHub PR pipeline",
               "partial", "mixed", "volatile", True,
               "python -m pytest tests/test_learning_pr.py",
               "docs/SAFE_SELF_DEVELOPMENT.md",
               "Requires GitHub token; opens isolated PRs only and never auto-merges"),
)


def capability_report(persistence: dict[str, Any] | None = None) -> dict[str, Any]:
    keys = [c.key for c in CAPABILITIES]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate capability keys")
    return {
        "capabilities": [asdict(c) for c in CAPABILITIES],
        "persistence": persistence,
        "claims": {"consciousness": False, "sentience": False, "biological_equivalence": False,
                   "human_level_intelligence": False},
        "metrics_source": "benchmark reports produced by each evaluation command; "
                          "no figures are embedded in this registry",
    }
