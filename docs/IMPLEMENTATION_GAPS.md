# Implementation gap register and execution plan

**Reviewed:** 2026-11-29  
**Baseline:** `main` after PR #86  
**Purpose:** distinguish verified software from prototypes, research hypotheses and unbuilt capabilities. This is a living release plan, not a claim that a human brain can be completed as a finite software project.

## Current verified baseline

The repository has a continuously advancing, bounded-RAM computational organism with deterministic LIF neurons and synapses, a reduced developmental program, bounded plasticity/homeostasis, synthetic sensory events, working and episodic memory, prediction, a simulated body/action loop, optional language-model integration, owner-scoped text memory and opt-in isolated self-development proposals. CI includes Python 3.12/3.13, lint/type checks, tests, deterministic evaluations, neural performance, semantic-memory evaluation and sandbox integration.

These are explicit engineering models. They are not biological replicas, and passing synthetic tests does not establish human-level intelligence, consciousness or sentience.

## Gap register

| Priority | Capability | Verified state | Gap / release evidence |
|---|---|---|---|
| P0 | Camera privacy boundary | Local browser preview/snapshot and owner-asserted text enrollment are implemented; API rejects image fields. | Browser test must prove camera-off default, local preview, text-only enrollment, zero frame/image network transfer, and camera shutdown on sign-out. Deployed smoke test remains separate. |
| P1 | Visual perception | No camera-to-perception adapter is connected to the organism. | Versioned, bounded, permission-scoped local visual features; explicit provenance/confidence/timestamp; queue backpressure; no raw frame upload; ablations and task evaluation. |
| P1 | Auditory perception | No live microphone-to-organism adapter. | Explicit opt-in capture, local/on-device feature extraction, consent, transcription/audio retention policy, bounded sensory events and noise/latency tests. |
| P1 | Multisensory grounding | Current active loop consumes synthetic sensory events. | Join visual/audio/proprioceptive/interoceptive streams with clock alignment, missing-modality handling, uncertainty and cross-modal evaluation. |
| P1 | Knowledge curriculum | Representative school seed and 66 higher-education course maps exist. | Session-specific official CBSE/CISCE/NCERT outcomes, ICSE/ISC subject maps, vocational pathways, institution-specific official syllabi, labs/assessments and source provenance. Current corpus is not exhaustive and must not be labelled complete. |
| P1 | Neuroscience research corpus | Research charter, source register and selected computational models exist. | Evidence-graded, source-linked literature review across cellular, glial, molecular, circuit, systems, cognitive, developmental, motor, autonomic, affective, sleep, ageing and neuroethics domains; update cadence and review metadata. |
| P1 | Knowledge learning and recall | Bounded memory, lexical/semantic retrieval and review workflows exist. | Connect curated knowledge to the live response path through a read-only, provenance-preserving interface; evaluate precision/recall, answer faithfulness, stale sources, contradiction handling and forgetting. |
| P1 | Generalisation and reasoning | Several deterministic cognitive tasks and an optional LLM adapter exist. | Broader held-out tasks, compositional/generalisation benchmarks, calibrated uncertainty, source attribution, causal/intervention tests and comparison to non-neural baselines. |
| P2 | Development and adaptation | Reduced prenatal/postnatal program and 5,000-tick deterministic soak exist. | Richer cell/synapse diversity, neuromodulation, structural plasticity, developmental stages and lifespan/ageing hypotheses, each justified by evidence and tested against simpler baselines. |
| P2 | Embodiment and action | Deterministic scalar simulated body/environment exists. | Richer closed-loop environment, motor-control tasks and safety constraints. Physical sensors/actuators require a separate threat model and operator approval. |
| P2 | Safe self-development | Isolated proposal generation/execution exists and is opt-in. | Demonstrate a measured learning-rule/retrieval improvement proposal, independent review, regression evidence, rollback and explicit owner-approved adoption. Never allow personal memory to become executable instructions. |
| P0 | Deployment verification | CI and host auto-deploy configuration exist; deployment health is not implied by a merge. | Verify the exact merged SHA on Render and Vercel, authenticated browser smoke tests, health checks, privacy boundary and rollback path. |

## Execution plan

### Milestone A — close the current identity-enrollment release gate

1. Run a real Chromium test against the actual Control Room page with a fake camera.
2. Assert camera is off before explicit user action.
3. Start preview, capture a local snapshot, and complete owner-asserted text enrollment.
4. Intercept every API request and assert the enrollment body contains only the four documented text/consent fields; assert no image/frame request or image content type is emitted.
5. Assert sign-out stops the camera and removes the preview.
6. Run the complete CI matrix and inspect the deployed service separately.
7. Close issue #83 only after both browser network-boundary tests and deployed smoke tests pass.

### Milestone B — connect visual perception safely

1. Write a versioned visual-observation contract that accepts bounded numeric features, not image bytes.
2. Implement an opt-in browser-local encoder/adapter with explicit permission, timestamp, source, confidence and consent metadata.
3. Add queue limits, backpressure, cancellation, error isolation and camera-stop cleanup.
4. Feed synthetic and then local visual feature events into the existing sensory queue.
5. Add task-based tests for object/scene attributes only where the chosen encoder and dataset permit; compare against no-vision and shuffled-feature baselines.
6. Keep owner identity as an explicit assertion; never infer identity from a face.

### Milestone C — knowledge and research coverage

1. Build a source manifest with issuer, title, academic session/version, publication/effective date, retrieval date, licence and topic mapping.
2. Ingest official curriculum outcomes as metadata and original summaries; preserve separate CBSE, CISCE/ICSE, ISC and university overlays.
3. Add institution-specific overlays only from official syllabi; do not infer a syllabus from rankings.
4. Expand neuroscience evidence records with study method, species/population, sample/task, findings, limitations, competing explanations and evidence category.
5. Add coverage audits, stale-source detection, retrieval tests and source-faithfulness evaluations.
6. Keep copyrighted textbooks and restricted datasets out of source control.

### Milestone D — integrate and evaluate

1. Connect curated knowledge to cognitive retrieval through a read-only, provenance-preserving interface.
2. Evaluate retrieval precision/recall, calibration, contradiction handling, generalisation and forgetting.
3. Run fixed-seed ablations and long-run resource tests for every new active mechanism.
4. Keep optional LLM functions separable from the core continuous neural/runtime path.
5. Publish a gap report after each milestone; never mark a domain complete based only on module names or compilation.

### Milestone E — release and operations

1. Require all intended PRs to pass CI and review before merge.
2. Verify the exact main SHA in Render and Vercel deployment metadata.
3. Run authenticated production smoke tests and privacy checks.
4. Record deployment commit, health, test evidence, rollback procedure and known limitations.
5. Update this register and the research charter after every release.

## Current release decision

The identity text-enrollment implementation is merged, but issue #83 remains open until the browser-level network proof and deployed smoke test are verified. Live visual perception, live audio, comprehensive curriculum ingestion, comprehensive neuroscience research coverage and broad generalisation remain incomplete. No statement that the “human brain is complete” is scientifically supportable; the project can instead publish a versioned, evidence-backed computational model with explicit limits.
