# Roadmap — the code-first living organism

The north star is one executable computational organism grounded in human neuroscience and cognitive science. Its brain must be implemented as explicit, continuously advancing code with bounded RAM state. This is not an LLM wrapped around a memory database.

**Source of truth:** [Research Charter](RESEARCH_CHARTER.md). This roadmap tracks implementation and evidence. The charter records the scientific principles and research rationale. Verify merged code and CI before changing any status.

## Non-negotiable runtime contract

- Source code defines the organism's architecture, neural mechanisms, initial parameters, developmental programme, and stable constitution.
- The active brain runtime uses bounded RAM state only: no SQLite/SQL, database, vector database, external memory service, or disk-backed runtime state.
- Neuron activity, synapses, weights, working state, episodic/semantic/procedural memory, goals, and internal drives live in process memory for this phase.
- A deterministic simulation clock advances the organism independently of HTTP requests and language-model calls.
- Core neural activity, adaptation, memory dynamics, prediction, and simulated action must run with the LLM disabled.
- Restart resets runtime experience and learned parameters for now. Durable learning may later be exported as reviewed, version-controlled source artefacts.
- Self-development creates isolated candidate patches, tests, immutable diffs, and evidence. It never silently mutates the running executable, merges, deploys, expands permissions, or accesses secrets.
- Biological labels identify research questions, not one-to-one anatomical replicas. No claims of consciousness, sentience, or human-level intelligence.

## Verified current baseline

The merged main branch contains the following verified foundation. Issues
#36 and #38 are complete after PRs #61 and #62 respectively merged with green
CI. Issue #37 is complete after PR #67 added the opt-in Bubblewrap executor and
PR #69 added provider-backed proposal authoring from a measured gap, with real
sandbox integration and green CI. The system remains opt-in and owner-reviewed.

- The active `ArtificialOrganism` uses source-defined identity and bounded
  process-local memory in local and public modes. Default construction does not
  open SQLite or create persistence files. The SQLite repository is lazy-loaded
  only for explicit legacy operations.
- `neural/simulation.py` provides deterministic LIF membrane integration,
  excitatory/inhibitory synapses, delayed events, stable ordering, bounded
  queues/currents, cancellation, pause/resume, single-step, reset and
  in-memory snapshots.
- `development/program.py` is the active developmental LIF program. It uses
  12 neurons and stage-dependent synapses, membrane/refractory maturation,
  conduction-delay refinement, bounded STDP-inspired plasticity, homeostatic
  regulation and functional pruning. Prenatal and postnatal model clocks are
  explicit. These are engineering hypotheses, not anatomical replicas.
- `neural/circuits.py` retains a four-neuron recurrent circuit as a controlled
  baseline; `cognition/dynamics.py` retains the seven-population rate model as
  a request-path comparison component. Neither is advanced as a second
  autonomous brain by the continuous runtime.
- PR #55 adds a bounded LIF episodic engram circuit with sparse keyed feature
  codes, context binding, partial-cue completion, inhibitory competition,
  interference/pattern-separation measures and retrieval-dependent
  strengthening. Owner-scoped memory records remain the source of event
  content; raw text is not retained in the neural engram index.
- PR #62 connects the continuous `OrganismLoop` to bounded attention,
  seven-item working memory, episodic recall, a learned three-action selector,
  the developmental LIF substrate and a deterministic simulated body. A fixed
  ten-step propagation window exposes delayed downstream activity; a bounded
  neural population-state summary and working-memory focus condition the
  learned action state. Individual LIF spikes are not directly decoded into
  motor commands, and this remains a synthetic computational task.
- Issue #36's `ContinuousOrganismRuntime` implementation gives
  `ArtificialOrganism` one composition-owned runtime. The API lifespan starts
  and stops it; the CLI supports deterministic accelerated ticks. It adds a
  bounded sensory queue, drop-newest backpressure, per-tick resource budgets,
  pause/resume, shutdown, reset, snapshots and a bounded recent trace. Neural,
  developmental and wall-clock time remain independent.
- Synthetic sensory events exercise vision, audition, touch, proprioception
  and interoception interfaces. No camera, microphone, physical actuator or
  real-world action is enabled.
- The consent-aware RAM repository, specialized cognitive-memory stores and
  neural episodic circuit remain in process memory. The continuous loop's
  synthetic episodes are distinct from owner-controlled personal memories.
- The optional LLM is a language/request adapter. The continuous neural,
  memory, prediction, regulation and simulated-action loop does not require
  it.
- Safe self-development now has immutable proposals/evidence contracts, an
  optional injected ChatProvider authoring path from an EvaluationGap and
  caller-selected source snippets, and an operator-injected Linux Bubblewrap
  executor. Generated diffs are strictly validated and must include a source
  change and regression test. The executor runs allowlisted checks in a
  networkless namespace over a read-only base archive and tmpfs candidate
  workspace; it never writes into the live checkout, merges or deploys. Both
  provider authoring and execution remain opt-in; owner approval and independent
  security review remain mandatory before source adoption or unattended use.

These are engineering mechanisms, not biological equivalence or claims of
consciousness. See [Brain](BRAIN.md), [Architecture](ARCHITECTURE.md),
[Continuous runtime](CONTINUOUS_RUNTIME.md), [Memory](MEMORY.md), and
[Safety](SAFETY.md).

## Ordered implementation programme

### Phase 0 — align direction and establish the RAM-only runtime contract

- [x] [#17 — Align architecture and project docs with the code-first living-organism direction](https://github.com/aakashsiwach/artificial-human/issues/17). Closed.
- [x] [#18 — Specify the database-free organism runtime and migration boundary](https://github.com/aakashsiwach/artificial-human/issues/18). Merged and closed after PR #43.

**Exit gate:** architecture docs agree; tests prove default startup creates no database and all live state is bounded RAM state.

### Phase 1 — neural simulation foundation

- [x] [#19 — Deterministic neural simulation kernel and biological timebase](https://github.com/aakashsiwach/artificial-human/issues/19). Merged and closed after PR #43, including a reproducible performance/RAM baseline.
- [x] [#20 — Neuron models and inspectable membrane dynamics](https://github.com/aakashsiwach/artificial-human/issues/20). Merged and closed after PR #43 with LIF state, spike timestamps, leak, threshold, reset and refractory tests.
- [x] [#21 — Excitatory and inhibitory synapse dynamics](https://github.com/aakashsiwach/artificial-human/issues/21). Merged and closed after PR #43 with signed, delayed transmission, bounded current and inhibition ablation.
- [x] [#22 — Event-driven spike propagation and synaptic delays](https://github.com/aakashsiwach/artificial-human/issues/22). Merged and closed after PR #43 with stable event ordering, queue limits and pending-event cancellation.
- [x] [#23 — First recurrent neural microcircuit](https://github.com/aakashsiwach/artificial-human/issues/23). Merged and closed after PR #43 with disconnected, feed-forward, recurrent, fixed-rate and inhibition-off controls; full biological fidelity is not claimed.

**Exit gate:** a deterministic runnable experiment shows individual neurons communicating through delayed excitatory/inhibitory synapses, recurrent activity, and stable decay—not just named population counters.

### Phase 2 — learning, regulation, representation, and memory

- [x] [#24 — Local synaptic plasticity and learning-rule comparisons](https://github.com/aakashsiwach/artificial-human/issues/24). Merged and closed.
- [x] [#25 — Neural homeostasis and bounded internal regulation](https://github.com/aakashsiwach/artificial-human/issues/25). Merged and closed.
- [x] [#26 — Population coding and distributed neural representations](https://github.com/aakashsiwach/artificial-human/issues/26). Merged and closed.
- [x] [#30 — Replace database-backed memory with bounded in-memory cognitive memory](https://github.com/aakashsiwach/artificial-human/issues/30). Merged and closed; the active runtime uses bounded in-memory cognitive stores.

**Exit gate:** independent, bounded RAM mechanisms learn, retrieve, associate, forget, and replay without an LLM or database; learning is compared against fixed-weight and simpler baselines.

### Phase 3 — perception and world modelling

- [x] [#27 — Permission-scoped sensory encoders](https://github.com/aakashsiwach/artificial-human/issues/27). Merged and closed; the current runtime uses synthetic events only.
- [x] [#28 — Multimodal integration and perceptual state estimation](https://github.com/aakashsiwach/artificial-human/issues/28). Merged and closed for the current synthetic task.
- [x] [#29 — Predictive world-state model and prediction-error loop](https://github.com/aakashsiwach/artificial-human/issues/29). Merged and closed with a bounded synthetic world model.

**Exit gate:** explicit, permission-scoped sensory streams produce uncertainty-aware neural state; predicted environment changes are compared with observed outcomes.

### Phase 4 — connected brain circuits, body, and action

- [x] [#31 — Episodic binding, replay, and consolidation circuits](https://github.com/aakashsiwach/artificial-human/issues/31). Merged and closed after PR #55.
- [x] [#32 — Action selection and reward learning](https://github.com/aakashsiwach/artificial-human/issues/32). Merged and closed after PR #56; this is a bounded tabular computational model, not a basal-ganglia replica.
- [x] [#33 — Forward prediction and adaptive control](https://github.com/aakashsiwach/artificial-human/issues/33). Merged and closed after PR #57; this is a bounded adaptive controller, not a cerebellar anatomical model.
- [x] [#34 — Simulated body and environment](https://github.com/aakashsiwach/artificial-human/issues/34). Merged and closed after PR #58; this is a deterministic scalar simulation, not a physical body.

**Exit gate:** met by PR #58's reproducible closed-loop simulated task. Integrated decoding of LIF population activity into action selection remains open under #38.

### Phase 5 — development and continuous organism runtime

- [x] [#35 — Unify prenatal and runtime substrate; extend postnatal development](https://github.com/aakashsiwach/artificial-human/issues/35). Merged and closed after PR #60.
- [x] [#36 — Run the organism as a continuous in-memory process](https://github.com/aakashsiwach/artificial-human/issues/36). Merged in PR #61; CI passed on Python 3.12/3.13 and the semantic-memory benchmark.

**Exit gate:** one coherent substrate follows a developmental clock and continues bounded internal neural, regulatory, memory, and predictive processes without incoming requests or LLM calls.

### Phase 6 — safe self-development and integration

- [x] [#37 — Safe self-development through isolated code proposals, tests, and verified diffs](https://github.com/aakashsiwach/artificial-human/issues/37). Completed in PRs #67 (Bubblewrap executor) and #69 (provider-backed gap proposal authoring); CI exercises generated candidate patches through isolated Ruff, mypy and pytest.
- [x] [#38 — Integrate brain circuits into one executable artificial organism](https://github.com/aakashsiwach/artificial-human/issues/38). Merged in PR #62; Python 3.12/3.13, CLI, offline cognitive evaluation, neural performance and semantic-memory CI jobs passed.

**Exit gate:** safe proposal generation and isolated verification are met by PRs #67 and #69. The provider/executor are operator-injected and disabled by default; they do not grant the continuous organism source-write, commit, merge or deployment access. Owner approval remains mandatory before any separate source-adoption workflow.

### Phase 7 — evidence and completion

- [x] [#39 — Behavioural, neural, and organism-level evaluation gates](https://github.com/aakashsiwach/artificial-human/issues/39). Consolidated fixed-seed baselines, ablations, sensitivity and resource evidence in PR #63.
- [x] [#40 — Verify the living-organism completion gate](https://github.com/aakashsiwach/artificial-human/issues/40). Closed on 28 November 2026 after the merged implementation and reproducible evidence were reviewed. PR #71 supplies a deterministic 5,000-tick soak, repeated from two independent clean runtimes, with bounded-state checks and exact final-state comparison. PR #72 records the completion evidence and aligns the README/roadmap status.

**Completion evidence:** the defined software gate is satisfied by the source-defined database-free runtime, continuous in-memory LIF organism loop, recurrent neurons/synapses, bounded plasticity and homeostasis, synthetic sensory/world-model feedback, distinct volatile memory mechanisms, simulated action/body loop, optional LLM integration, opt-in reviewed self-development, deterministic baselines/ablations, long-run stability evidence, and green CI.

**Scientific and embodiment limits remain:** sensory inputs are synthetic; there is no live camera, microphone, or physical sensor integration. The body is a bounded simulation with no physical actuators. The circuits are reduced computational abstractions, not anatomical replicas. The evidence does not establish human-level intelligence, sentience, subjective experience, or consciousness.

## Historical foundations (already merged)

The earlier work remains useful as research baseline: modular organism composition, consent-aware SQLite memory, source-defined identity/knowledge, explicit text perception, attention and working memory, lexical prediction, executive planning, associative/relational software graphs, replay/consolidation proposals, owner-reviewed schema extraction, the prenatal scaffold, benchmark infrastructure, event bus, resource governor, immune/incident, and regeneration proposal modules.

These are not evidence of a neural brain or a no-database runtime. Reuse them where tests and interfaces fit the new architecture; migrate or retire them when they conflict with the runtime contract.

## Delivery rules

1. Work in dependency order. Complete one foundational issue and one substantial PR at a time.
2. Do not start the next branch while the current foundational PR is under review.
3. Make coherent commits, run local targeted/full checks before pushing, and avoid one-file commits that trigger repeated CI runs.
4. Do not mark work complete because it compiles, has a biological name, or passes only synthetic unit tests. Require a runnable demonstration and baseline comparison.
5. No dashboard, dataset adapter, external service, database feature, or unrelated agent framework may displace the neural substrate.
6. Do not merge a PR without the repository owner's explicit instruction.

## Scientific completion standard

For every mechanism, document the empirical constraint, competing explanations, computational hypothesis, abstraction level, omitted biology, discriminating task, baseline, ablation, failure cases, resource bounds, privacy/safety controls, and reproducible result. The project does not claim a literal biological brain, consciousness, sentience, or human-level general intelligence.


## Phase 8 — live sensory learning and owner identity

**Status:** not complete. Local-only camera preview exists; camera-to-perception and identity enrollment do not.

- [ ] Add a versioned, permission-scoped camera perception adapter with bounded frame processing and backpressure.
- [ ] Keep camera frames local by default; prove through browser/network tests that no image bytes are uploaded in the first milestone.
- [ ] Add dedicated owner consent for identity enrollment, separate from general personal-memory consent.
- [ ] Add explicit “this is me” confirmation and owner-authored name/description capture; persist only approved text memories in the current RAM-only runtime.
- [ ] Add review, correction, export, delete and consent-revocation flows that clear derived state.
- [ ] Add separate conversation-memory opt-in; keep default chat sessions volatile.
- [ ] Do not add face matching until secure on-device biometric design, threat model, licence review, spoof/liveness evaluation and independent privacy review exist.
- [ ] Add integration tests for consent, camera off-by-default, no network frame transfer, owner assertion, deletion and session cleanup.

**Exit gate:** owner can deliberately teach the organism an identity fact from a local camera session; the system distinguishes owner assertions from visual inference; consent, deletion and network tests pass. Face recognition is a separate gated milestone.

## Phase 9 — research and curriculum knowledge coverage

**Status:** partial. The repository contains a broad research charter, representative school curriculum seed and 66 higher-education course maps. It is not a complete literature database or all-institution curriculum.

- [ ] Maintain a source register for primary neuroscience, neurotechnology, neuroethics and cognitive science.
- [ ] Build topic coverage audits across cells/glia, synapses, circuits, systems, cognition, development, sleep, embodiment, disease and consciousness theories.
- [ ] Import session-specific CBSE and CISCE/ICSE/ISC learning outcomes with official source metadata and historical versions.
- [ ] Expand school coverage across pre-primary to Class XII, including subject combinations, vocational courses, labs and assessment outcomes.
- [ ] Expand BCA, MCA, B.Sc. CS/IT, B.Tech CSE/IT/related engineering, M.Tech and research pathways.
- [ ] Add institution-specific overlays only from official university/college syllabi; preserve academic session, course code, credits, prerequisites, labs and assessment.
- [ ] Add original explanations, worked examples, misconceptions, prerequisite graphs and source-grounded question banks.
- [ ] Evaluate coverage, retrieval precision/recall, stale curriculum detection and answer faithfulness; publish gaps instead of claiming completeness.

**Exit gate:** every included curriculum record has traceable official provenance and an effective session; every neuroscience topic has evidence classification, competing accounts, implementation status and a reproducible evaluation or explicit “not implemented” label.

## Phase 10 — safe code evolution and release completion

- [ ] Connect evaluation gaps to isolated source-code proposals, regression tests and immutable evidence.
- [ ] Require owner review for every source change; learned personal data or camera observations never become executable instructions.
- [ ] Demonstrate a proposal that changes a bounded learning rule or knowledge-retrieval component, passes isolated tests and can be rolled back.
- [ ] Keep source-defined mechanisms separate from runtime memory; never auto-write owner data into source files.
- [ ] Run full CI, dependency/security checks, browser integration tests, API tests and deterministic soak tests.
- [ ] Verify GitHub Pages, Vercel Control Room and Render API deployments against the exact merged commit and health endpoints.
- [ ] Record deployment limits (free-tier sleep, process-local memory loss on restart); volatile RAM memory is not durable.
- [ ] Merge only green, reviewed PRs; verify the deployed commit after each merge.

**Final release gate:** acceptance suites pass, intended PRs are merged, deployment health and browser smoke tests pass on the merged commit, privacy/security controls are reviewed, and documentation distinguishes implemented capabilities from research goals. “Complete human brain” or “all research” is not a scientifically meaningful finite release claim; the deliverable is a versioned, evidence-backed computational model with explicit limits and ongoing research.

## Personal Identity and Relationship Memory — P0

Added under Milestone 1 to guarantee account-scoped cross-session and cross-day continuity without fabricated familiarity or cross-user leakage:

- **Account-scoped personal memory (`PersonalMemoryManager`):** Explicit consent-gated records separated into `identity`, `profile`, `relationship`, `preference`, `conversation_history`, `shared_experience`, and `project_memory`, strictly isolated per authenticated account (`account_id`).
- **RAM-only default + opt-in persistence:** `ArtificialOrganism()` remains RAM-only by default; opt-in SQLite durability via `ARTIFICIAL_HUMAN_PERSONAL_MEMORY_DB_PATH` (or `personal_memory_path`) reloads consents, active facts, and correction chains across cold restarts.
- **Intent-aware + lexical retrieval & LLM-free recall:** Continuity questions such as *"Do you know me?"* or *"What were we working on?"* retrieve relevant stored records even without exact lexical keyword overlap, explain answers with `memory_id` / `source` / `category` citations, and operate without calling an external LLM (`GET /memory/personal/recall`).
- **Inspection, versioned correction, and deletion:** `/memory/personal*` endpoints let authenticated users inspect their own records, update/correct facts with preserved revision chains, delete individual memories, and revoke consent cleanly.

## Sky Identity & Continuous Perception + Curious Social Cognition

Reconciles and extends PR #107 (`Sky` core identity) with the connected multimodal sensory, selective curiosity, and social dialogue architecture:

- **Source-defined Sky self-model (`constitution.py`):** `ENTITY_NAME = "Sky"` (`he/him`, `newborn` stage along `newborn → infant → child → adolescent → adult`), created by `Aakash Siwach` as a distinct computational entity (non-biological project-family roles; immutable honesty, consent, and safety bounds).
- **Multimodal sensory hub & health (`cognition/multimodal.py`):** `MultimodalPerceptionHub`, `SpeakerContextManager` (speech-to-text separated from consented voice identity), and `PerceptionHealthMonitor` bridge browser camera scene/visitor deltas (`POST /perception/features`) and spoken speech transcripts (`POST /perception/transcript`) + loss/staleness events (`POST /perception/health`) directly into `CognitiveArchitecture`, `PersonalMemoryManager`, and `BrainService` without retaining raw images or audio.
- **Selective curiosity & natural dialogue (`cognition/curiosity.py`):** `CuriosityEngine` scores information gain, uncertainty, relevance, novelty, learning value, and interaction cost under cooldown gating, paired with `SocialDialoguePolicy` and natural TTS/barge-in turn-taking in `monitor/app.js`.

## AH Self-Development Engine — P0 & P1

Connects Sky's memory recall trace, verified persistence durability reporting, live repository awareness, provider resilience, and controlled self-development:

- **P0 Memory trace accuracy & UI continuity opt-in:** `BrainService` merges `PersonalMemoryManager` hits into `recalled_memories` and `cognitive_trace["personal_memories"]`; `monitor/app.js` renders accurate recalled memory counts, `"Sky"` persona labels, and an explicit `#personal-memory-optin` continuity consent control; `personal_memory_persistence_status()` reports `"durable"` only inside a declared writable `ARTIFICIAL_HUMAN_PERSISTENT_VOLUME`.
- **P0 Live repository & capability awareness (`autonomy/repo_awareness.py`):** Injects verified filesystem state (`existing_files`, `missing_files`, `verified_gaps`) and explicit `capability_manifest` into `POST /brain/respond` and owner-only `GET /autonomy/repository/inspect`.
- **P1 Tenant-safe provider 429 fallback (`api.py`):** Orders strictly same-actor providers with per-`(actor, provider_id)` cooldown tracking, fails over automatically on `ProviderRateLimitError`, and surfaces `provider_used` / `fallback_triggered` / `failed_providers` without crossing tenant boundaries.
- **P1 Controlled self-development & draft PR bridge (`POST /autonomy/self-develop/prepare`):** Runs isolated patch preparation, AST/security validation, and optional draft PR creation (`merged: False`) behind explicit owner-only authorization and mandatory human merge approval.

## GitHub App Integration, Natural Dialogue & Core Neural Knowledge (Option C)

- **GitHub App / OAuth & Repository Explorer (`integrations/github_user.py`, `api.py`, `monitor/app.js`):** Added `/integrations/github/oauth/start` + `/integrations/github/oauth/callback` (CSRF-state bound to authenticated actor) plus per-actor allowlisted explorer endpoints (`repos`, `branches`, `file`, `search`, `commits`, `issues`, `pulls`, `pulls/{number}`), and Control Room UI connect/discover buttons in `#integrations-panel`.
- **Natural conversation without repetitive greetings (`brain/service.py`, `api.py`):** Replaced the unconditional greeting instruction with explicit turn-depth context (`conversation_turn_count`) and anti-repetition rules so Sky answers follow-ups directly instead of prepending `"Hey Aakash"` on every turn.
- **Core Neural Knowledge & Creator Identity (`neural/knowledge/`, `neural/identity/creator.py`):** Source-embedded programming languages, frameworks, databases, cloud, DevOps, AI/ML, protocols, and architecture concepts encoded into `programming_neurons`, `technology_neurons`, `architecture_neurons`, and `ai_neurons` with bidirectional Hebbian synapses, online plasticity (`learn_concept`), checkpoint export/restore (`Option C`), and LLM-free recall (`GET /neural/knowledge/recall`).
