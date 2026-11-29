# Cell identity, molecular annotation and proofreading (M4)

**Status:** Implemented and tested on the synthetic connectome, plus a test variant declared as observed neurons with predicted synapses. No real annotations or proofreading histories have been imported.
**Code:** `src/artificial_human/connectomics/{identity,proofreading}.py` · **Tests:** `tests/test_connectome_proofreading.py`

## Scientific question

How should uncertain, revisable statements about connectome structure be represented? These include which cell type a neuron is, which transmitter it releases, and whether a segment or synapse is correct. Revisions must stay auditable and reversible, and model confidence must never pass for human review.

Evidence:

- **Hierarchical, multi-dataset cell typing.** FlyWire annotations use super-class → class → cell-type levels, and many cells were left untyped or typed only to a coarse level (Schlegel et al., 2024, *Nature* 634:139).
- **Transmitter identity is often predicted.** A classifier on EM synapse images assigns probabilities over six transmitters per synapse, with known per-class error rates (Eckstein et al., 2024, *Cell* 187:2574).
- **Transmitter is not sign.** In *Drosophila*, glutamate inhibits through GluCl channels (Liu & Wilson, 2013, *PNAS* 110:10294). The sign therefore depends on species and receptor.
- **Proofreading is versioned, collaborative editing.** FlyWire's proofreading used CAVE, which records every edit with author and time and can materialise earlier versions (Dorkenwald et al., 2024, *Nature* 634:124). Supervoxel segmentation edits and synapse-partner fixes are different operations. CAVE and VAST are separate tools for them.

## Computational design

| Component | Rules enforced in code |
|---|---|
| `CellTypeOntology` | Named and versioned. `unknown` and `other` are required terms. Undefined parents and cycles are rejected. Supports `ancestors` and `is_a`. |
| `TransmitterPrediction` | A distribution that is finite, non-negative and sums to 1. It is always `predicted` and carries a model and version. Exposes the top transmitter and entropy. |
| `SignMap` + `functional_sign` | Sign comes only from an explicit, named map. The answer is `unknown` below a probability threshold or when there is no prediction. Nothing forces a neuron into excitatory or inhibitory. |
| `IdentityAnnotation` | Term validated against the ontology. Records region, laterality (including `unknown`), markers, an optional transmitter distribution, source, evidence, confidence, review state and a monotonically increasing `annotation_version`. |
| `ProofreadingLedger` | Append-only graph edits: split, merge, partner correction, synapse rejection, annotation correction and confidence update. Each edit records actor, time, specimen/dataset version, source coordinates, reason, the previous value of every touched item, and any linked segmentation edits. |

Review and audit rules:

1. **Validation and review.** An edit is checked against the current graph when it is proposed, so impossible edits never reach review. It becomes visible only after review by someone other than its author. `required_reviews` sets how many reviews are needed (default 1), and each reviewer may review once.
2. **Disputes.** If reviewers disagree, the edit becomes `disputed`. An adjudicator who is neither the author nor a reviewer decides.
3. **Stale edits.** If the touched items changed after the proposal, the edit is refused (`StaleEdit`), marked rejected, and the reason is recorded.
4. **Reversal.** A reversal is a new ledger version, not a deletion. It is refused while a later accepted edit touches the same items.
5. **Snapshots.** `snapshot(version)` and `graph(version)` rebuild any earlier state, including annotations.
6. **Evidence promotion.** Accepted human edits promote `observed`, `predicted` or `user_provided` records to `proofread`. Synthetic and simulated records keep their category. Confidence updates never change review state.
7. **Segmentation edits** (supervoxel split/merge) go to a separate log and never change the graph. Graph edits can cite them. References to unknown edits are rejected.
8. **Bounds.** The ledger holds a bounded number of events (default 10,000), in memory only.

## What this does not model

- There is no voxel data, and supervoxel IDs are opaque references. No segmentation is recomputed.
- Splitting a neuron drops its annotation, which must be re-annotated; the old annotation stays in the history. Merging keeps the surviving neuron's annotation. These are explicit policies, not biological facts.
- Fixed-percentage error models are not imported, and no automatic proofreading suggestions are made.
- There is no multi-user concurrency control beyond stale-edit detection, and no authentication. Actor names are not verified identities, so this must not be exposed through the API without authentication.

## Next steps

1. Phase 5: a graph→LIF parameterisation profile that reads the proofread ledger snapshot and records its version, compared against shuffled, disconnected and fixed-weight controls.
2. Import a real annotation table (e.g. a small FlyWire cell-type extract) once its licence has been checked.
