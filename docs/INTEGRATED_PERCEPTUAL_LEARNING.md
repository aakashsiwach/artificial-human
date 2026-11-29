# Integrated perception → memory → learning → recall loop (M11)

**Status:** Implemented by composing existing subsystems, with no duplicates.
**Code:** `src/artificial_human/learning/perceptual_learning.py` · **CLI:** `artificial-human integration-eval [--output PATH]` · **Report:** `docs/benchmarks/integrated-perceptual-learning.json`

## Pipeline

1. **Consent:** `LocalMediaAdapter` checks for an explicit, expiring, budgeted vision grant.
2. **Perception:** `PerceptionService` and the vision encoder.
3. **Attention:** the salience focus object.
4. **Prediction error:** sets salience.
5. **Episodic memory:** a consent-scoped trace is written.
6. **Runtime:** compact features are sent to `ContinuousOrganismRuntime`.
7. **Learning:** the focus object's features (colour, shape, position, size) become an experience in the `ComplementaryLearningSystem`. Owner labels are `user_provided`, and model guesses never become labels.
8. **Consolidation:** sleep replay.
9. **Recall:** an exact episodic match if one survives, otherwise the slow learner.

## Task and result

The owner labels single-object procedural scenes as warm, cool or neutral by colour: 3 scenes per colour, 21 in total. Recall is then tested on 32 held-out scenes with new positions and sizes, immediately and after a delay that decays the episodic traces. Results are averaged over seeds 0–4.

| Condition | Immediate | After delay |
|---|---|---|
| with sleep replay (200 samples) | 1.00 | 1.00 |
| no sleep (online learning only) | 0.82 | 0.74 |
| majority baseline | 0.50 | 0.50 |

All 880 observations passed the consent gate, wrote an episodic trace and were accepted by the runtime queue.

**Interpretation.** Learning works end to end from consented perception, and sleep consolidation is what preserves recall after the episodic traces decay. The task is easy: colour fully determines the label. It shows the subsystems are integrated, not perceptual competence.

## Limits

- Procedural scenes.
- Labels are defined by the evaluation.
- The slow learner is linear.
- The runtime receives the percept features, but the LIF action loop does not yet use them for decisions. That is the next integration step.
