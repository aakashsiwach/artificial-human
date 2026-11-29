# Learning, replay, consolidation and forgetting (M7)

**Status:** Implemented and evaluated on a synthetic sequential-task benchmark. It extends the existing memory stack rather than replacing it. The existing episodic and semantic stores, sequence replay (`cognition/episodic_replay.py`), owner-reviewed consolidation proposals (`sleep/consolidation.py`) and the LIF engram circuit (`neural/episodic.py`) are unchanged, apart from evidence typing for semantic facts.
**Code:** `src/artificial_human/learning/{complementary,continual_benchmark}.py`, `memory/cognitive.py` (`SemanticMemoryStore` evidence and review) · **Tests:** `tests/test_complementary_learning.py` · **CLI:** `artificial-human learning-eval [--output PATH]` · **Report:** [benchmarks/complementary-learning.md](benchmarks/complementary-learning.md)

## Gap this closes

Before this phase, the memory stack had retrieval strengthening, capacity eviction, sequence replay and reviewed consolidation proposals, but:

1. no time-based forgetting;
2. no learner that could forget catastrophically, so replay had nothing to prevent;
3. no delayed-recall, interference or generalisation measurement;
4. no observed-vs-inferred distinction for semantic facts, so an unreviewed inference was retrieved like an observation.

## Scientific basis

- **Complementary learning systems (CLS).** Fast, pattern-separated hippocampal learning and slow, interleaved neocortical learning (McClelland, McNaughton & O'Reilly, 1995, *Psychol Rev* 102:419; Kumaran, Hassabis & McClelland, 2016, *Trends Cogn Sci* 20:512).
- **Catastrophic interference** in sequentially trained networks (McCloskey & Cohen, 1989, *Psychol Learn Motiv* 24:109).
- **Replay and consolidation.** Sleep reactivation of hippocampal ensembles (Wilson & McNaughton, 1994, *Science* 265:676). Disrupting sharp-wave ripples impairs learning (Girardeau et al., 2009, *Nat Neurosci* 12:1222). This is rodent evidence, and its link to human declarative consolidation is supported but incomplete.
- **Competing accounts.** Multiple-trace and trace-transformation theory hold that detailed episodic memories keep depending on the hippocampus (Nadel & Moscovitch, 1997, *Curr Opin Neurobiol* 7:217; Moscovitch et al., 2016, *Annu Rev Psychol* 67:105). In this model, episodic traces simply decay; it does not test that disagreement.

## Computational design

| Component | Behaviour |
|---|---|
| `FastEpisodicStore` | One-shot storage. Exponential strength decay in simulated time (τ = 50); traces below 0.2 are forgotten and pruned. Recall needs cosine ≥ 0.98 (pattern separation as a similarity threshold). Bounded capacity evicts the weakest trace. |
| `SlowLearner` | Linear softmax classifier with SGD (learning rate 0.1). Its weights are shared across classes, so it shows class-incremental interference. Deterministic initialisation. |
| `ComplementaryLearningSystem` | `experience()` stores a typed experience (observed / user-provided / instructed / inferred). `sleep(n)` replays *n* strength-weighted samples of live trusted traces into the slow learner. `recall()` uses an exact episodic match if one survives and otherwise the slow learner. `review()` accepts or rejects an inference, and the reviewer must not be its source. |
| Provenance gate | Unreviewed or rejected inferences are excluded from online learning, replay and trusted recall. |
| `SemanticMemoryStore` | Facts now carry `evidence` and `review_state`. Evidence is part of fact identity, so an inference never merges into or upgrades an observed fact. `retrieve()` returns only trusted facts by default, and `review()` needs a reviewer who is not one of the fact's sources. |

## Evaluation

Each seed (0–9) generates two four-class tasks, A then B, built from Gaussian prototypes in a shared 12-D space. Each class has 10 studied and 10 held-out items, and each task is trained for 8 epochs. The delay is 400 time units, after which every trace has decayed.

| Measure (mean ± sd, 10 seeds) | no replay | replay (40 per epoch) | joint (upper bound) |
|---|---|---|---|
| A accuracy before B | 0.998 | 0.998 | — |
| **A retention after B** | **0.53 ± 0.14** | **0.94 ± 0.03** | 0.995 |
| Forgetting of A | 0.47 | 0.06 | — |
| B accuracy | 0.99 | 0.99 | 0.99 |
| A held-out generalisation (slow) | 0.47 | 0.82 | 0.86 |
| B held-out generalisation (slow) | 0.94 | 0.90 | 0.86 |
| A studied, episodic only, immediate / held-out / delayed | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | — |
| A studied, combined recall after delay | 0.53 | 0.94 | 0.995 |

Replay-budget sweep (A retention, replay samples per B epoch): 0 → 0.53, 4 → 0.68, 16 → 0.85, 40 → 0.94, 80 → 0.97.

Provenance gate, with 40 wrong-label unreviewed inferences about A: gate on 0.94, gate off **0.36**.

What these results show:

1. **Interference and its prevention are reproduced.** Without replay, learning B overwrites about half of A. Interleaved replay from the episodic buffer brings retention to within 0.05 of joint training, and the effect grows with the replay budget.
2. **The two systems do different jobs.** The episodic store is perfect on studied items, does not generalise to held-out items at all, and forgets completely after the delay. Delayed recall of A depends entirely on what replay consolidated into the slow learner. This is the CLS systems-consolidation prediction, reproduced in a toy setting.
3. **Replay has a small cost.** Held-out generalisation on the *new* task B drops from 0.94 to 0.90 with replay.
4. **Provenance matters for learning, not only for display.** Training on unreviewed wrong inferences destroys A, and the gate prevents it.

## What this does not model

- Natural tasks or real-world data.
- A non-linear or deep slow learner.
- Sequence (temporal-order) replay inside sleep. The existing `EpisodicReplayMemory` covers sequence retrieval separately.
- Prioritised replay by surprise or reward.
- Reconsolidation.
- Neuromodulated learning rates, sleep stages, and any biological time scale for decay.
- Persistence. All state is in RAM by design, and a restart resets learning (see the runtime contract).

## Next steps

1. Use perception observations (Phase 6) and outcomes from the organism loop as experiences, so the organism learns from its own consented input.
2. Prioritise replay by prediction error or salience (Mattar & Daw, 2018, *Nat Neurosci* 21:1609), compared with uniform replay on the same benchmark.
3. Replace the linear learner with a small non-linear one, and test whether interference and the replay benefit scale.
