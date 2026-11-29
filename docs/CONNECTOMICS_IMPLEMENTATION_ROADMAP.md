# Artificial Human — Connectomics-Informed Implementation Roadmap

**Status:** Proposed engineering plan; not an implementation claim  
**Prepared:** 2026-11-29  
**Research basis:** `BRAIN_RESEARCH_IMPLEMENTATION_MATRIX.md`, `GOOGLE_RESEARCH_NEURAL_MAPPING_CONNECTOMICS_DOSSIER.md`, and `CONNECTOMICS_STRUCTURE_ACTIVITY_IDENTITY_PROOFREADING_CIRCUITS.md`  
**Planning rule:** Research findings, observed data, model predictions, synthetic data, and simulated states must remain distinguishable throughout the system.

## 1. Executive direction

Build a reproducible, modular computational organism by extending the existing runtime in measured stages. The connectomics work informs data models, graph analysis, uncertainty, activity alignment, molecular identity, proofreading, and circuit experiments. It does **not** justify copying a biological connectome wholesale into the current LIF model or claiming a human-brain emulation.

The implementation sequence is:

1. Establish a stable, persistent, observable learning runtime.
2. Create a provenance-aware connectomics data foundation.
3. Add structural graph ingestion and analysis.
4. Add activity time-series ingestion and forecasting benchmarks.
5. Add cell identity, molecular evidence, and confidence-aware annotation.
6. Add circuit analysis and controlled neural-network experiments.
7. Connect richer vision/audio/video perception to memory and learning.
8. Expand development, replay/consolidation, and safe code self-improvement.
9. Validate, release, deploy, and continuously measure the integrated system.

**Non-goal:** downloading petabyte-scale datasets, training large models, or implementing a complete biological brain as an initial milestone.

## 2. Current baseline and gaps

The repository already contains:
- Deterministic LIF simulation, excitatory/inhibitory synapses, delayed events, bounded resources, and inspectable traces.
- A 12-neuron developmental program with maturation, bounded STDP-inspired plasticity, homeostasis, delays, and pruning.
- A composition-owned organism loop connecting synthetic sensory input, attention, working memory, episodic recall, prediction, action selection, and a simulated body.
- Consent-aware memory, in-memory default storage, opt-in SQLite, persistent associations, replay and consolidation proposals.
- A local media adapter that accepts explicitly supplied image/audio/video buffers and emits compact numeric features.
- An opt-in, sandboxed self-development proposal/execution foundation.

Important gaps to close before scaling:
- Production persistence and restart recovery are not verified; README explicitly describes process-local default memory.
- Local media features are not semantic object recognition, speech recognition, scene understanding, or temporal video understanding.
- Media adapter is not yet a continuous, fully evaluated perception-to-memory-to-learning path.
- The active developmental substrate is a small prototype, not a scalable brain-wide network.
- Connectomics research is documented, but no general provenance-aware connectome ingestion and query layer is established by that research dossier.
- Structural wiring, observed activity, predicted identity, and simulated dynamics need strict typed boundaries.
- No evidence yet supports human-equivalent cognition, consciousness, or sentience.

## 3. Architecture target

Keep the existing organism runtime as the composition root. Add bounded domain services rather than one monolithic brain module.

```text
                 Owner / Consent / Policy
                           |
                           v
                 Ingestion & Provenance
          _________|___________|____________
         |         |           |            |
      Media     Connectome   Activity    Curriculum /
      streams   structure    recordings  knowledge
         |         |           |            |
         v         v           v            v
   Perception   Graph &     Time-series   Knowledge
   encoders     annotations  alignment     retrieval
         |         |           |            |
         +---------+-----------+------------+
                           |
                           v
                Typed evidence / identity
                           |
                           v
             Circuit & neural simulation layer
                           |
                           v
             Attention / working memory / goals
                           |
                           v
               Episodic memory & prediction
                           |
                           v
               Action selection / simulation
                           |
                           v
                Outcomes + prediction errors
                           |
                           v
             Learning / replay / consolidation
                           |
                           v
                 Evaluation & audit trail
                           |
                           v
             Sandboxed change proposals only
```

### Required architectural boundaries

- **Evidence types:** `observed`, `proofread`, `predicted`, `synthetic`, `simulated`, and `user_provided` must never be silently interchanged.
- **Provenance:** every imported record carries source URL, dataset/version, specimen/session, licence, acquisition date, coordinate frame/units, transformation history, checksum where available, and confidence/review state.
- **Identity:** IDs are scoped to dataset, release and specimen. Never join cells across animals by approximate position alone.
- **Graph semantics:** a synapse count is not synaptic efficacy, firing rate, or causal influence.
- **Activity semantics:** measured signals, normalized traces, inferred events, and model forecasts are separate fields and artifacts.
- **Runtime:** expensive ingestion, graph analytics and training run as bounded background jobs; organism ticks must not block on bulk data work.
- **Safety:** no direct physical actuation, autonomous source mutation, autonomous merge, or deployment from learned content.

## 4. Workstreams and phased delivery

### Phase 0 — Baseline, reproducibility, and operational safety

**Priority:** P0 — prerequisite

**Work**
- Record current main commit, test matrix, benchmark baselines, runtime configuration, deployment state and environment-variable contract.
- Verify whether Render has a persistent disk attached and whether the SQLite path is mounted. Do not enable SQLite until the disk and permissions are confirmed.
- Add restart/recovery integration tests for the selected persistence mode; distinguish volatile mode from durable mode in health/status output.
- Define resource budgets for tick latency, queue depth, memory, media payload size, background jobs and shutdown.
- Add versioned configuration and schema migration policy.

**Acceptance gates**
- Deterministic baseline suite passes from a clean checkout.
- Persistence test writes, restarts process, and verifies permitted records and associations survive only when durable mode is configured.
- Volatile mode is explicitly reported as volatile.
- Shutdown, queue saturation and malformed-input tests pass.
- No secrets, raw media, or private owner memories appear in logs.

### Phase 1 — Provenance-aware data foundation

**Priority:** P0

**Deliverables**
- A domain package for datasets, specimens, sessions, modalities, coordinate systems, evidence classes, annotations, assets and import jobs.
- Versioned metadata schema and migrations.
- Immutable raw-source manifest plus derived-artifact manifest; large source data remains external or in object storage rather than in the relational metadata database.
- Dataset licence/attribution checks and a configurable allowlist for ingestion.
- Idempotent import jobs with checksum, retry, cancellation, progress, and bounded resource use.
- Audit trail for annotation and transformation versions.

**Suggested module boundaries**
- `connectomics/models.py`
- `connectomics/provenance.py`
- `connectomics/manifest.py`
- `connectomics/importer.py`
- `connectomics/repository.py`
- `connectomics/jobs.py`

Names are proposed; first inspect existing package conventions and avoid duplicate abstractions.

**Acceptance gates**
- Re-importing the same manifest is idempotent.
- Missing licence, dataset version, coordinate units or specimen identity blocks or quarantines the import.
- Every derived record resolves to its source artifact and transformation.
- Schema migration and rollback/recovery behavior are tested.

### Phase 2 — Structural connectome ingestion and graph service

**Priority:** P1

**Scope**
- Start with a small, bounded MaleCNS sample or a documented public example extract. Prefer neuPrint/API queries or a small subset over downloading multi-GB tables.
- Ingest neurons, fragments, synapses, partner pairs, neuropils, skeleton references, annotations and transmitter probabilities as separate linked entities.
- Preserve multi-contact synapses and pre/post spatial coordinates; do not reduce the source to an unqualified adjacency matrix.
- Implement graph queries: directed partners, degree distributions, region-to-region flow, motifs, connected components, and confidence-filtered summaries.
- Add import adapters only after each dataset's schema and licence have been verified.

**Suggested interfaces**
- `ConnectomeDataset`, `NeuronRecord`, `NeuronFragment`, `SynapseRecord`, `PartnerPair`, `RegionAnnotation`, `CellIdentityEvidence`.
- `ConnectomeRepository.get_partners(...)`, `get_neuron_morphology(...)`, `summarize_region_flow(...)`.

**Acceptance gates**
- A known small fixture produces expected node/edge/contact counts.
- Direction, coordinate units, region and confidence are preserved.
- Queries clearly label whether weights are contact counts, confidence-weighted counts, or another defined quantity.
- Synthetic MoGen samples cannot be imported as observed biological neurons without explicit conversion metadata and a synthetic label.

### Phase 3 — Activity recordings and structure/activity alignment

**Priority:** P1

**Scope**
- Define a time-series model for specimen, experiment, stimulus, behaviour, sampling interval, cell segmentation, signal, preprocessing and forecast.
- Use ZAPBench as a benchmark reference; begin with a small publicly permitted subset and published baseline reproduction, not full dataset download.
- Evaluate simple baselines first (persistence/mean, linear autoregression, then selected learned models).
- Represent Fish Fire&Wire same-specimen correspondence as a versioned mapping with confidence and registration provenance.
- Keep Fish1 and Fish2/Fish Fire&Wire specimens separate. Never fabricate cell-level cross-dataset joins.
- Keep raw/processed signals, inferred events and predicted activity as distinct artifacts.

**Acceptance gates**
- Train/validation/test splits prevent temporal and specimen leakage.
- Baselines and learned model metrics are reproducible with fixed seeds.
- A forecast is never stored or displayed as observed activity.
- Alignment confidence and unmatched cells are visible in all joins.
- Benchmark report includes metric definitions, horizon, sample count and limitations.

### Phase 4 — Cell identity, molecular evidence, and proofreading

**Priority:** P1

**Scope**
- Implement hierarchical identity annotations with ontology/version, evidence source, region, laterality, marker, transmitter probability and review state.
- Support multi-label/unknown/other states; do not force every cell into excitatory or inhibitory classes.
- Preserve per-synapse and per-neuron probability distributions where supplied.
- Build a review workflow for split, merge, partner-link correction, annotation correction and confidence adjudication.
- Keep voxel segmentation edits distinct from graph-link corrections; CAVE and VAST are different workflows and should not be conflated.
- Every edit is versioned, attributable, reversible and linked to source coordinates/images where policy permits.

**Acceptance gates**
- Probabilities sum/validate according to the source schema and unknown classes remain representable.
- Annotation history can reconstruct a prior graph snapshot.
- Human review status is not inferred from model confidence.
- Disagreement and unresolved annotations remain visible.

### Phase 5 — Circuit analysis and neural dynamics integration

**Priority:** P1/P2

**Scope**
- Build a circuit-analysis layer that can derive bounded subgraphs from structural datasets and produce testable hypotheses.
- Create adapters from graph records to the existing LIF substrate only where required parameters are available or explicitly estimated.
- Distinguish anatomical edge/contact count from simulated synaptic weight; require an explicit parameterization profile.
- Start with small, interpretable motifs and task-specific circuits, not an entire fly or human connectome.
- Implement graph statistics, motif extraction, perturbation/lesion experiments, activity propagation and sensitivity analysis.
- Reproduce paper-specific input/output drive indices only after extracting exact equations, region definitions and normalization from the relevant Methods/Supplement.

**Acceptance gates**
- Each simulated circuit records source graph version, parameter assumptions and all synthetic/estimated values.
- Compare against disconnected, shuffled, random, fixed-weight and no-inhibition controls as relevant.
- Demonstrate stability, bounded activity, reproducible perturbations and task-level utility.
- No biological equivalence claim is made from a matching graph shape or activity trace.

### Phase 6 — Semantic perception and multisensory learning

**Priority:** P1/P2

**Scope**
- Retain `LocalMediaAdapter` as the bounded, consent-aware ingress boundary.
- Add separate pluggable encoders for image semantics, speech/audio features and temporal video; raw media retention remains opt-in, purpose-limited and time-bounded.
- Evaluate each modality independently before multimodal fusion.
- Add temporal event segmentation and cross-modal alignment with timestamp and uncertainty.
- Connect percepts to attention, working memory, episodic memory and prediction-error learning through explicit typed events.
- Camera/microphone access remains a user-controlled frontend permission. The backend does not silently open devices or receive continuous media by default.

**Acceptance gates**
- Consent denied/revoked means no ingest; revocation purges session-scoped derived percepts according to policy.
- Payload, frame rate, duration, CPU and memory limits are enforced.
- Object/scene/speech outputs include model/version and confidence and are labelled predictions.
- Benchmark performance is measured on held-out examples; modality ablations quantify whether fusion adds value.
- No raw camera/microphone upload occurs without an explicit, visible user action and policy.

### Phase 7 — Memory, learning, curriculum, and developmental scaling

**Priority:** P2

**Scope**
- Integrate sensory, activity, connectome and curriculum knowledge through provenance-aware memories rather than copying whole datasets into personal memory.
- Build curriculum coverage as a versioned knowledge graph: CBSE/ICSE/ISC school computing, undergraduate computer applications, computer science/engineering foundations and selected advanced topics. Store board/university, syllabus year, course, outcomes, prerequisites, concepts, exercises, source and coverage status.
- Keep curriculum knowledge separate from neural simulation state and owner personal memory.
- Expand developmental networks gradually: 12-neuron baseline → small controlled circuits → task-specific populations → interacting modules. Each scale increase must earn its place through benchmarks.
- Evaluate plasticity, homeostasis, replay, consolidation and forgetting against frozen-learning/no-replay controls.
- Treat generated summaries and inferred schemas as reviewable proposals with source links and confidence.

**Acceptance gates**
- Every curriculum topic has a source/version and coverage state; unsupported syllabus details are marked unknown.
- Retrieval returns source citations and prerequisite context.
- Learning improvement is measured on held-out tasks and delayed retention, not only training reward.
- Catastrophic forgetting, interference and drift are measured.
- Persistent memory is owner/consent scoped and independently testable.

### Phase 8 — Safe self-improvement and release operations

**Priority:** P2; safety-critical

**Scope**
- The organism may generate code-change proposals backed by reproducible evidence, but cannot directly edit protected source or merge/deploy itself.
- Proposal lifecycle: observation → hypothesis → minimal patch proposal → sandbox execution → tests/benchmarks/security checks → human review → ordinary PR → required CI → authorized merge/deploy.
- Sandbox must have no production credentials, no unrestricted network, no access to owner secrets, and strict CPU/memory/time/file-system limits.
- Add regression and rollback criteria for every behavior-changing release.
- Keep deployment automation separate from the learning runtime.

**Acceptance gates**
- No autonomous source adoption, merge, release or deployment.
- All accepted changes have human review, passing required CI, traceable commit and rollback plan.
- Sandbox escape/security tests pass.
- Production health, deployed commit SHA, persistence mode and smoke tests are verified after release.

## 5. Dataset and model adoption order

| Order | Resource | Initial use | Explicit limitation |
|---|---|---|---|
| 1 | Small MaleCNS/neuPrint sample | Structural graph schema and query prototype | Fly CNS, not human brain; token and licence conditions apply |
| 2 | MoGen release artifacts | Study architecture; reproduce small morphology demo if dependencies permit | Synthetic morphology fragments; not electrophysiology or cognition |
| 3 | ZAPBench small benchmark subset | Activity forecasting baseline | Predictive benchmark, not causal circuit understanding |
| 4 | Fish Fire&Wire | Design same-specimen structure/activity correspondence | Verify release maturity, permissions and registration confidence |
| 5 | Fish1 | Molecular labels, proofreading and circuit-analysis schema | Distinct specimen from Fish2; incomplete fragments and study-specific error rates |
| 6 | H01 | Metadata/schema stress test only if governance and access permit | Small surgical human cortical sample; not a complete or representative human brain |
| 7 | Mouse datasets/programme | Later domain-specific research | Coverage/release status must be verified; no assumption that whole mouse brain is available |

Do not download H01, full Fish1, full MaleCNS tables or other multi-terabyte/petabyte resources as a default implementation step. Start with small samples, documented licences, storage budgets and reproducible manifests.

## 6. Cross-cutting non-functional requirements

- **Privacy:** explicit consent, purpose limitation, owner scoping, revocation, retention controls and no secret/raw-media logging.
- **Scientific validity:** cite sources, record species/specimen, distinguish correlation/prediction/causation and expose uncertainty.
- **Reliability:** idempotent jobs, bounded queues, retries, cancellation, schema migrations and restart tests.
- **Performance:** benchmark ingestion throughput, graph query latency, tick latency, memory growth and backpressure under load.
- **Observability:** structured metrics for queue depth, job state, dropped events, tick latency, model version, memory backend and persistence health.
- **Reproducibility:** fixed seeds, pinned dependency versions, dataset manifests, evaluation splits and benchmark reports.
- **Security:** least privilege, isolated sandbox, no production secrets in training or execution context.
- **Accessibility/operability:** clear Control Room status for active, partial, dormant, volatile, persistent, simulated, observed and predicted capabilities.

## 7. Delivery sequence and release gates

| Milestone | Included work | Exit condition |
|---|---|---|
| M0 — Reliable baseline | Phase 0 | Reproducible CI, explicit persistence mode, restart and resource-bound tests |
| M1 — Evidence foundation | Phase 1 | Versioned provenance schema and idempotent manifest import |
| M2 — Structural connectomics | Phase 2 | Small verified dataset import and graph query benchmark |
| M3 — Functional data | Phase 3 | Reproducible activity baseline and safe correspondence model |
| M4 — Identity and review | Phase 4 | Versioned annotations, confidence and audit trail |
| M5 — Circuit experiments | Phase 5 | Small circuit simulation with ablations and documented parameter assumptions |
| M6 — Perception integration | Phase 6 | Consent-gated semantic modality path with held-out evaluation |
| M7 — Learning and curriculum | Phase 7 | Measured retention/generalization and sourced curriculum graph |
| M8 — Controlled evolution | Phase 8 | Audited proposal-to-PR lifecycle and verified production rollback process |

A milestone is not complete because code was committed. It is complete only when its exit tests, evaluation report, documentation and operational status are present.

## 8. Immediate engineering backlog

1. **P0:** Verify current main/PR state, CI, runtime configuration, Render disk attachment and deployed commit.
2. **P0:** Add a persistence/restart verification suite and explicit status fields.
3. **P0:** Add typed provenance/evidence contracts and schema migration tests.
4. **P1:** Implement a tiny, fixture-backed connectome import and directed graph query service.
5. **P1:** Add dataset manifest validation, licence metadata and idempotent import job.
6. **P1:** Add activity-series contract and one reproducible baseline evaluation.
7. **P1:** Add specimen-scoped identity/correspondence and confidence model.
8. **P2:** Add proofreading/audit event model and graph snapshot versioning.
9. **P2:** Add graph-to-LIF adapter for a tiny circuit with explicit parameter assumptions.
10. **P2:** Add semantic vision/audio/video encoders behind the existing local consent boundary.
11. **P2:** Expand curriculum map and connect it to cited knowledge retrieval.
12. **P2:** Extend safe self-development from proposal to sandbox evidence and reviewable PR only.

## 9. Risks and explicit non-goals

- **Scale risk:** connectomics datasets are huge; metadata and bounded extracts come before bulk data.
- **Transfer risk:** fly/zebrafish circuit findings do not automatically transfer to human cognition.
- **Parameter risk:** anatomical synapse counts do not supply conductance, delay, receptor, plasticity or neuromodulatory parameters.
- **Alignment risk:** cell IDs across specimens are not interchangeable.
- **Model risk:** generated morphology and predicted labels must not become ground truth.
- **Privacy risk:** camera/audio streams can expose sensitive information; consent and retention are mandatory.
- **Complexity risk:** adding more brain-region names or neurons without task-level evidence increases complexity without demonstrating capability.
- **Operational risk:** ephemeral hosting can erase state; persistence must be verified, not assumed.

Out of scope for this roadmap: claims of consciousness/sentience, clinical diagnosis or treatment, unsupervised human/animal experimentation, autonomous physical action, autonomous source mutation, and unreviewed production deployment.

## 10. Definition of done

The project is considered to have completed this roadmap only when:
- Every subsystem has a bounded research claim, documented abstraction, owner/module boundary, source provenance and limitations.
- The integrated organism can ingest consented signals, form traceable memories, learn from outcomes and demonstrate measurable generalization/retention on held-out tasks.
- Structural data, activity data, identity evidence and simulated dynamics remain distinct but can be aligned through versioned, confidence-aware mappings.
- Benchmarks, ablations, failure cases, resource bounds and restart behavior are reproducible.
- Control Room accurately reports which capabilities are active, partial, dormant, simulated, predicted, volatile or persistent.
- Every source change and production release remains reviewable, tested and reversible.

**Scientific boundary:** this roadmap describes an experimental brain-inspired computational system. Completing it would not establish a literal human brain, consciousness, subjective experience, or human-equivalent intelligence.
