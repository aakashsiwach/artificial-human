"""Deterministic, measured self-improvement proposal (no LLM, no source writes).

Lifecycle, using the existing :class:`SafeSelfDevelopment` contracts:

1. **Observe:** measure a gap on a benchmark (audio frame-label accuracy
   under background noise, a documented Phase 6 failure mode).
2. **Hypothesise:** an adaptive noise floor removes it.
3. **Search:** evaluate candidate parameter values in process, on dev seeds
   only. The encoder is constructed with the candidate; no file is changed.
4. **Validate:** compare the selected candidate with the baseline on fresh
   held-out seeds, and check that clean audio does not regress.
5. **Package:** build a unified diff changing the default, plus a regression
   test, as an immutable :class:`ImprovementProposal` with rollback plan and
   status ``awaiting_human_review``. It is never applied, committed, merged or
   deployed here.
"""

from __future__ import annotations

import difflib
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from artificial_human.development.self_development import (
    EvaluationGap,
    ImprovementProposal,
    SafeSelfDevelopment,
)
from artificial_human.perception.audio import HeuristicAudioEncoder
from artificial_human.perception.benchmark import DEV_SEEDS, evaluate_audio

TARGET_PATH = "src/artificial_human/perception/audio.py"
TEST_PATH = "tests/test_adaptive_noise_floor_regression.py"
HELDOUT_SEEDS = tuple(range(2000, 2030))
NOISE = 0.02
CANDIDATES: tuple[float | None, ...] = (None, 1.5, 2.0, 3.0)
OLD_DEFAULT = "noise_floor_factor: float | None = None"

REGRESSION_TEST = '''from artificial_human.perception.audio import HeuristicAudioEncoder
from artificial_human.perception.benchmark import evaluate_audio


def test_default_encoder_handles_background_noise() -> None:
    noisy = evaluate_audio(range(2000, 2005), background_noise=0.02)
    clean = evaluate_audio(range(2000, 2005))
    assert noisy["frame_label_accuracy"] >= 0.95
    assert clean["frame_label_accuracy"] >= 0.95
    assert HeuristicAudioEncoder().noise_floor_factor is not None
'''


def _score(factor: float | None, seeds: Sequence[int]) -> dict[str, float]:
    encoder = HeuristicAudioEncoder(noise_floor_factor=factor)
    noisy = evaluate_audio(seeds, background_noise=NOISE, encoder=encoder)
    clean = evaluate_audio(seeds, encoder=encoder)
    return {"noisy_frame_accuracy": noisy["frame_label_accuracy"],
            "noisy_onset_f1": noisy["onset_f1_40ms"],
            "clean_frame_accuracy": clean["frame_label_accuracy"]}


def _diff(original: str, updated: str, path: str) -> str:
    lines = difflib.unified_diff(original.splitlines(keepends=True),
                                 updated.splitlines(keepends=True),
                                 fromfile=f"a/{path}", tofile=f"b/{path}")
    return f"diff --git a/{path} b/{path}\n" + "".join(lines)


def _new_file_diff(content: str, path: str) -> str:
    body = "".join(f"+{line}\n" for line in content.splitlines())
    count = len(content.splitlines())
    return (f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n"
            f"+++ b/{path}\n@@ -0,0 +1,{count} @@\n{body}")


def build_noise_floor_proposal(repo_root: Path, base_revision: str,
                               dev_seeds: Sequence[int] = DEV_SEEDS[:15]) -> dict[str, Any]:
    source_path = repo_root / TARGET_PATH
    original = source_path.read_text(encoding="utf-8")
    digest_before = hashlib.sha256(original.encode()).hexdigest()

    baseline_dev = _score(None, dev_seeds)
    dev = {str(c): _score(c, dev_seeds) for c in CANDIDATES}
    # Select on dev only: best noisy accuracy, ties -> smallest change (first listed).
    chosen = max((c for c in CANDIDATES if c is not None),
                 key=lambda c: (dev[str(c)]["noisy_frame_accuracy"],
                                dev[str(c)]["clean_frame_accuracy"], -c))
    heldout_baseline = _score(None, HELDOUT_SEEDS)
    heldout_candidate = _score(chosen, HELDOUT_SEEDS)
    improved = (heldout_candidate["noisy_frame_accuracy"]
                > heldout_baseline["noisy_frame_accuracy"]
                and heldout_candidate["clean_frame_accuracy"]
                >= heldout_baseline["clean_frame_accuracy"])
    evidence = {"dev_seeds": list(dev_seeds), "heldout_seeds": [HELDOUT_SEEDS[0],
                                                                 HELDOUT_SEEDS[-1]],
                "background_noise": NOISE, "dev": dev, "chosen": chosen,
                "heldout_baseline": heldout_baseline, "heldout_candidate": heldout_candidate}
    evidence_digest = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
    gap = EvaluationGap(
        benchmark_id="procedural-perception/audio-noise-0.02",
        metric="frame_label_accuracy", observed=baseline_dev["noisy_frame_accuracy"],
        target=0.95, higher_is_better=True, evidence_digest=evidence_digest,
        failing_case_ids=tuple(f"audio-seed-{s}" for s in dev_seeds[:5]))
    report: dict[str, Any] = {"gap": {"observed": gap.observed, "target": gap.target,
                                      "is_gap": gap.is_gap},
                              "evidence": evidence, "evidence_digest": evidence_digest,
                              "improved_on_heldout": improved, "proposal": None}
    if not gap.is_gap or not improved:
        report["decision"] = "no proposal: gap absent or candidate did not improve held-out"
        return report
    if original.count(OLD_DEFAULT) != 1:
        raise ValueError("target default not found exactly once; source changed")
    updated = original.replace(OLD_DEFAULT, f"noise_floor_factor: float | None = {chosen}")
    diff = _diff(original, updated, TARGET_PATH) + _new_file_diff(REGRESSION_TEST, TEST_PATH)
    proposal: ImprovementProposal = SafeSelfDevelopment().propose_from_gap(
        gap,
        f"Enable the adaptive audio noise floor by default (factor {chosen}). Selected on "
        f"dev seeds; held-out noisy frame accuracy {heldout_baseline['noisy_frame_accuracy']}"
        f" -> {heldout_candidate['noisy_frame_accuracy']} with clean accuracy "
        f"{heldout_baseline['clean_frame_accuracy']} -> "
        f"{heldout_candidate['clean_frame_accuracy']}.",
        diff, ("ruff check .", "mypy src", "pytest -q"), base_revision=base_revision)
    if hashlib.sha256(source_path.read_text(encoding="utf-8").encode()).hexdigest()             != digest_before:
        raise RuntimeError("live source changed during proposal construction")
    report["proposal"] = {
        "identifier": proposal.identifier, "status": proposal.status,
        "patch_digest": proposal.patch_digest, "file_paths": list(proposal.file_paths),
        "checks": list(proposal.checks), "base_revision": proposal.base_revision,
        "rollback": list(proposal.rollback_plan.instructions), "diff": proposal.diff,
        "applied": False,
        "live_source_sha256_unchanged": digest_before,
    }
    report["decision"] = "proposal prepared for human review; not applied"
    return report
