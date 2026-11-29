# Measured, human-reviewed self-improvement (M9)

**Status:** Implemented on top of the existing `SafeSelfDevelopment` contracts. No new safety boundary was created, and none was weakened.
**Code:** `src/artificial_human/development/measured_improvement.py`, plus an opt-in `noise_floor_factor` on `HeuristicAudioEncoder` · **CLI:** `artificial-human improvement-proposal [--output PATH] [--base-revision SHA]` · **Report:** `docs/benchmarks/measured-improvement-proposal.json`

## Lifecycle

1. **Observe.** The Phase 6 benchmark documented a failure: audio frame-label accuracy collapses under background noise (0.65 at noise 0.02 on dev seeds) because the silence threshold is fixed.
2. **Hypothesise.** An adaptive noise floor fixes it: threshold = max(0.01, min(factor × 10th-percentile frame RMS, 0.05)).
3. **Search, in process, on dev seeds 0–14 only.** Candidates are none, 1.5, 2.0 and 3.0. The encoder is constructed with each candidate; no file is written. Ties go to the smallest factor, 1.5.
4. **Validate on new held-out seeds 2000–2029.**
   - Noisy frame accuracy: **0.65 → 1.00**.
   - Noisy onset F1: **0.45 → 1.00**.
   - Clean accuracy: 1.00 → 1.00, so no regression.
5. **Package.** The proposal is a unified diff changing the default to 1.5, plus a new regression test (`tests/test_adaptive_noise_floor_regression.py`). It is validated by `SafeSelfDevelopment.propose_from_gap` (path allowlist, prohibited primitives, secret patterns, size limits), records the base revision, a rollback plan and allowlisted checks, and has status `awaiting_human_review`.
6. **Not applied.** The engine checks that the live source hash is unchanged. It never writes, commits, merges or deploys. Sandboxed execution of the checks remains the existing opt-in Linux Bubblewrap executor.

## Safety properties tested

- The live `audio.py` is byte-identical after a proposal is built, and the regression test file is not created.
- A malformed base revision is rejected.
- No proposal is produced unless the gap exists **and** the candidate improves held-out accuracy without a clean-audio regression.

## Limits

- One mechanism, with a parameter-level change. It is not open-ended code synthesis.
- The procedural audio benchmark is described in [SEMANTIC_PERCEPTION.md](SEMANTIC_PERCEPTION.md).
- Adopting the proposal needs the owner to review it and apply it as an ordinary commit with CI.
