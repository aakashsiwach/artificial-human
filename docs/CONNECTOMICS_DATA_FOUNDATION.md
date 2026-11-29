# Connectomics data foundation (M1 provenance + M2 structural graph)

**Status:** Implemented and tested against a deterministic **synthetic** fixture. No real connectome dataset has been imported yet.
**Code:** `src/artificial_human/connectomics/` · **Tests:** `tests/test_connectomics.py` · **CLI:** `artificial-human connectome [--manifest PATH] [--min-confidence X]`
**Plan:** [Connectomics implementation roadmap](CONNECTOMICS_IMPLEMENTATION_ROADMAP.md), Phases 1–2.

## Scientific question

How can the organism use structural wiring data (EM connectomes such as FlyWire/MaleCNS, H01 or Fish1) while keeping track of what each record is: an observation, a proofread reconstruction, a model prediction, or generated or simulated data?

Evidence that motivates the design:

- **Automated reconstructions contain errors that human proofreading fixes.** FlyWire's whole-brain connectome relied on large-scale community proofreading of automated segmentation (Dorkenwald et al., 2024, *Nature* 634:124). Proofread and unproofread segments are different kinds of evidence.
- **Some labels are predictions with known error rates.** Neurotransmitter identity in FlyWire comes from a classifier applied to EM synapse images (Eckstein et al., 2024, *Cell* 187:2574). It is a prediction, not an observation.
- **Contact counts are not efficacy.** EM gives the number and position of synaptic contacts. It does not give conductance, sign at every site, receptor composition, plasticity state or neuromodulatory context. Mapping structure to dynamics needs extra assumptions, and this is still an open problem (e.g. Lappalainen et al., 2024, *Nature* 634:1132, built a connectome-constrained model only after adding task-trained parameters).
- **Motif statistics.** Over-represented reciprocal and three-neuron motifs in cortical connectivity (Song et al., 2005, *PLoS Biol* 3:e68) and network-motif methodology (Milo et al., 2002, *Science* 298:824) explain why a basic motif census is included.

Competing or open accounts: how much connectome structure constrains function is debated. Some see it as strongly constraining (connectome-constrained models); others stress neuromodulation and a degenerate structure-to-function mapping (Bargmann & Marder, 2013, *Nat Methods* 10:483). This layer supports both views by never encoding a structure→function conversion implicitly.

## Computational design

| Component | Purpose |
|---|---|
| `provenance.py` | `EvidenceCategory` (`observed`, `proofread`, `predicted`, `synthetic`, `simulated`, `user_provided`), `ReviewState`, immutable `Provenance` with required source/version/specimen/licence/units fields, `Transformation` history and a canonical SHA-256 checksum. `reclassified()` refuses forbidden changes (synthetic/simulated → observed/proofread) and records every allowed change as a transformation. |
| `models.py` | Specimen-scoped `NeuronKey`/`SpecimenKey`; `NeuronRecord`, `SynapseRecord` (one record per contact site, so multiple contacts per pair are kept). |
| `manifest.py` | Validates a bounded JSON extract. Required metadata, licence allowlist, declared-evidence allowlist, duplicate IDs, dangling partners, size limits and checksum tampering cause `ManifestRejected`, listing every reason so the input can be quarantined. |
| `repository.py` | `InMemoryConnectomeStore`: bounded, thread-safe, RAM-only. Imports are atomic (staged, cancellable between chunks, with progress callbacks). Identical content is idempotent (`duplicate`). Changed content under an existing version is rejected because versions are immutable. There is a bounded audit log and attributable removal. |
| `graph.py` | `ConnectomeGraph`: confidence/evidence filtering with an excluded-synapse count, directed in/out partners, degree distributions, region-to-region flow, weakly connected components, a reciprocal/feed-forward-loop/3-cycle census and subgraph extraction. Every weight carries `weight_semantics: "contact_count"`. |
| `fixtures.py` | Hand-designed 8-neuron/13-contact synthetic extract with known answers for each query. |

## What it does not model

- It contains no real biological data. The fixture is synthetic and is labelled that way.
- It has no morphology meshes, skeletons or voxel segmentation. `morphology_ref` is only a pointer.
- It does not convert contact counts into simulated weights. That is Phase 5 and needs an explicit parameterisation profile.
- It has no proofreading workflow yet (Phase 4). Reclassification is only the provenance primitive.
- It has no cross-specimen alignment (Phase 3). Different specimens and versions are never joined.
- Storage is RAM-only, following the runtime contract. Restart clears the store, and manifests plus checksums are the reproducible artefact. Large datasets stay in their external stores.

## Evaluation

The fixture has known ground truth: 8 nodes, 9 directed edges and 13 contacts. A 0.5 confidence filter gives 8 edges, 12 contacts and 1 excluded contact. The motif census gives 1 reciprocal pair, 1 feed-forward loop and 1 three-cycle. There are 2 weakly connected components, and the exact region-flow table is checked. The tests also cover rejection paths (licence, missing metadata, tampering, smuggled evidence categories, dangling partners, size budgets), idempotency, atomic cancellation and specimen isolation.

Baseline: none is needed for a data layer. The acceptance criterion is exact correctness on known fixtures and rejection of invalid input.

## Next steps (not done)

1. Choose a small, licence-verified real extract (e.g. a FlyWire/MaleCNS neuPrint query result under its published terms), record its licence and attribution, and add it as a manifest with `observed`/`predicted` categories.
2. Phase 3: activity time-series contract and a persistence/AR forecasting baseline, with temporal splits.
3. Phase 4: a versioned proofreading/annotation ledger built on `Provenance.reclassified`.
4. Phase 5: an explicit graph→LIF parameterisation profile, with shuffled, disconnected and fixed-weight controls.
