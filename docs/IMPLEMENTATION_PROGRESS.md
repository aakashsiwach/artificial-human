# Implementation progress ledger

This ledger records verified work against the [connectomics implementation roadmap](CONNECTOMICS_IMPLEMENTATION_ROADMAP.md) and the [main roadmap](ROADMAP.md). It separates what is **on main**, what is **local only** and what is **proposed**. A local test run does not prove that CI passed or that a deployment happened.

## Runtime contract reconciliation

The execution brief asks for SQLite persistence "where explicitly configured". The charter and roadmap say the active runtime is RAM-only. Both hold with the existing design: SQLite stays an explicit, opt-in legacy backend (`ARTIFICIAL_HUMAN_MEMORY_BACKEND=sqlite`), and public deployments are forced to memory. New subsystems (connectomics) are RAM-only. A durable database is not being added to the active runtime.

## Session 2026-11-29

### Audit findings

- Main at `f11b544` was clean. The baseline suite passed locally: 568 passed, with 1 skip for the Linux-only Bubblewrap test.
- `origin/docs/google-connectomics-research-dossier` (research dossier plus connectomics roadmap, PR #95 into that branch) had not been merged into main.
- `origin/feat/synthetic-neuron-morphology` had not been merged and had a Ruff `UP037` failure.
- `render.yaml` uses `plan: free` and has no `disk:` block. Render free web services cannot attach persistent disks, so the deployed backend is volatile. The live `/health` returned `ok`. Render dashboard verification is **blocked** until the owner selects a Render workspace for the MCP connector.
- The GitHub CLI (`gh`) is not installed locally and the GitHub MCP connection failed, so CI status for pushes must be checked on github.com.

### M0 — Persistence honesty — **done locally, pushed to main (see commit below)**

- **Files:** `src/artificial_human/organism.py`, `tests/test_durable_organism_memory.py`, `tests/test_in_memory_runtime.py`.
- **Change:** a new `ArtificialOrganism.persistence_status()` is exposed as `status()["runtime"]["persistence"]`. A SQLite path alone now reports `file_backed_unverified`. It reports `durable` only when the database is inside an operator-declared, writable `ARTIFICIAL_HUMAN_PERSISTENT_VOLUME` and its schema version can be read. `systems.storage` no longer claims `sqlite_restart_persistent` without that check.
- **Tests:** volatile mode reported as volatile; public deployment forces volatile; a path alone is not durable; a path outside the declared volume is not durable; a declared-volume database is durable and a memory survives organism re-creation.
- **Limitation:** an in-process check cannot prove that a host volume survives redeploys. This is an operator declaration plus local checks.

### M1/M2 — Connectomics provenance and structural graph — **done locally, pushed to main**

- **Files:** `src/artificial_human/connectomics/{__init__,provenance,models,manifest,repository,graph,fixtures}.py`, `src/artificial_human/cli.py`, `tests/test_connectomics.py`, `docs/CONNECTOMICS_DATA_FOUNDATION.md`.
- **Details:** see [Connectomics data foundation](CONNECTOMICS_DATA_FOUNDATION.md).
- **Tests:** 30 connectomics tests (provenance, manifest rejection, idempotent/atomic/cancellable import, budgets, audit, specimen isolation, graph queries with known answers, CLI).
- **Limitation:** only the synthetic fixture has been imported. No real dataset has been ingested or licence-reviewed yet.

### Merged research branches

- Connectomics dossier, structure/activity research and implementation roadmap (docs only).
- Synthetic neuron morphology baseline, with its Ruff failure fixed. It is labelled synthetic and is not MoGen.

### Verification (local, Windows, Python 3.12.10)

- `ruff check .`: pass
- `mypy src`: pass (124 files)
- `pytest`: 611 passed, 1 skipped (Linux-only Bubblewrap)
- CI on GitHub: **passed** for `bf1392d` ([run 46243500829](https://github.com/aakashsiwach/artificial-human/actions/runs/46243500829)).
- Deployment: Render auto-deploys on passing checks (`autoDeployTrigger: checksPass`). The deployed SHA has **not** been verified.

## Session 2026-11-29 (continued) — M3 activity and structure/activity alignment

**Status:** on main (`d0fa367`, `c3a2b39`). CI **passed** for `c3a2b39` ([run 46244541211](https://github.com/aakashsiwach/artificial-human/actions/runs/46244541211)).

- **Files:** `src/artificial_human/connectomics/{activity,forecasting,alignment}.py`, `fixtures.py` (simulated recording + `SIMULATION_PROFILE`), `src/artificial_human/cli.py` (`activity-eval`), `.github/workflows/ci.yml` (new benchmark step), `tests/test_connectome_activity.py`, `docs/CONNECTOME_ACTIVITY.md`, `docs/benchmarks/connectome-activity-forecasting.{md,json}`.
- **Details:** recordings cannot hold predicted evidence; forecasts are always `predicted`; contiguous splits with guard gaps ≥ context + horizon; mean/persistence/AR/VAR baselines fit on train only; same-specimen, one-to-one, confidence-bearing alignment that keeps unmatched cells and neurons.
- **Tests:** 24 new tests (`tests/test_connectome_activity.py`), including a leakage test that corrupts all non-training frames and checks the fitted weights are unchanged.
- **Benchmark (seeds 7/11/23):** all context models beat mean by about 3×; `linear_var` < `linear_ar` on every seed and has the best step-1 MAE; over the full horizon `linear_var` roughly ties persistence (it loses on seed 7). The exogenous stimulus is not given to any model.
- **Limitations:** simulated data only; no ZAPBench/Fish Fire&Wire ingestion; no learned models; alignment matches come from fixture ground truth, not registration.

## Session 2026-11-29 (continued) — M4 identity and proofreading

**Status:** on main (`9842ad4`, `4fabf33`). CI **passed** for `4fabf33` ([run 46245217712](https://github.com/aakashsiwach/artificial-human/actions/runs/46245217712)).

- **Files:** `src/artificial_human/connectomics/{identity,proofreading}.py`, `provenance.py` (`can_reclassify`), `tests/test_connectome_proofreading.py`, `docs/CONNECTOME_IDENTITY_PROOFREADING.md`.
- **Details:** versioned cell-type ontology with required `unknown`/`other`; validated transmitter distributions (always predicted); sign only via a named `SignMap`; append-only ledger with author ≠ reviewer, multi-review disputes and independent adjudication, stale-edit refusal, dependency-checked reversal, version snapshots, evidence promotion that never upgrades synthetic data, and a separate segmentation-edit log.
- **Tests:** 16 new tests.
- **Limitations:** fixture data only; actor names are not authenticated identities; no voxel data; split/merge annotation policies are explicit choices.

## Session 2026-11-29 (continued) — M5 connectome-informed circuits

**Status:** on main (`eb08f08`, `d4b93d2`). CI **passed** for `d4b93d2` ([run 46245893090](https://github.com/aakashsiwach/artificial-human/actions/runs/46245893090)).

- **Files:** `src/artificial_human/connectomics/circuit.py`, `fixtures.py` (`fixture_annotations`), `src/artificial_human/cli.py` (`circuit-eval`), `.github/workflows/ci.yml`, `tests/test_connectome_circuit.py`, `docs/CONNECTOME_CIRCUITS.md`, `docs/benchmarks/connectome-circuit-transfer.{md,json}`.
- **Details:** versioned graph→LIF parameterisation profile with listed assumptions; signs from Phase 4 identity annotations via a named sign map; circuits built from a proofreading-ledger snapshot record the manifest checksum and ledger version; seven control variants plus lesions; deterministic input→hub transfer task on the existing `NeuralSimulation` kernel.
- **Tests:** 19 new tests.
- **Result:** connectome gain 0.92 vs median shuffled 0.48 (2/10 ≥), median random 0.33 (1/10 ≥), fixed-weight 0.91, no-inhibition 0.96, sign-flip 0, lesion c 0. Topology matters (partly by fixture design); contact counts and inhibition barely matter at this size.
- **Calibration:** weight per contact (36) is the smallest grid value at which all hub cells fire in the connectome variant; the criterion was set before the control comparison.
- **Limitations:** synthetic graph; fixture-assumed transmitters; shared LIF parameters; no fitted parameters or held-out stimuli yet.

## Session 2026-11-29 (continued) — M6 semantic perception

**Status:** on main (`41a23d1`, `d12e5c4`). CI **passed** for `d12e5c4` ([run 46247562092](https://github.com/aakashsiwach/artificial-human/actions/runs/46247562092)).

- **Files:** `src/artificial_human/perception/{__init__,vision,audio,video,service,benchmark}.py`, `src/artificial_human/cli.py` (`perception-eval`), `.github/workflows/ci.yml`, `tests/test_semantic_perception.py`, `docs/SEMANTIC_PERCEPTION.md`, `docs/benchmarks/semantic-perception.{md,json}`.
- **Details:** dependency-free baseline encoders (vision: colour-homogeneous proto-objects, attributes, relations, salience focus; audio: silence/tonal/noise segments, pitch, onsets, pluggable ASR defaulting to unavailable; video: sampling, motion, cuts, tracks, events). `PerceptionService` routes every input through the existing consent ledger, adds rate limits, bounded retention, prediction-error salience, consent-scoped episodic memory writes, runtime projection, revocation purge and audiovisual binding.
- **Tests:** 16 new tests (consent denial, budgets, rate limits, raw-byte audit, memory write/recall/purge, runtime projection, binding, ablations).
- **Benchmark (eval seeds 1000–1059, run once after freezing):** clean procedural tasks 1.00 across vision/audio/video/binding; pixel-shuffle ablation detection 0.00; majority-count baseline 0.15. Failure modes: vision count 0.13 at pixel noise SD 40; audio frame labels 0.70 and onset F1 0.56 with background noise ≥ 0.02 (fixed silence threshold).
- **Limitations:** procedural stimuli only; no learned recogniser, ASR model or natural media; not exposed via the HTTP API; no live camera/microphone capture into this service.

## Session 2026-11-29 (continued) — M7 learning, replay and consolidation

**Status:** on main (`db5d6c0`, `040881f`). CI **passed** for `040881f` ([run 46248918403](https://github.com/aakashsiwach/artificial-human/actions/runs/46248918403)).

- **Files:** `src/artificial_human/learning/{complementary,continual_benchmark}.py`, `src/artificial_human/memory/cognitive.py` (semantic evidence/review/trusted retrieval), `src/artificial_human/cli.py` (`learning-eval`), `.github/workflows/ci.yml`, `tests/test_complementary_learning.py`, `docs/COMPLEMENTARY_LEARNING.md`, `docs/MEMORY.md`, `docs/benchmarks/complementary-learning.{md,json}`.
- **Details:** fast one-shot decaying episodic store with near-exact recall, slow linear softmax learner, strength-weighted sleep replay, combined recall policy, provenance gate for unreviewed inferences; semantic facts typed by evidence with reviewer ≠ source.
- **Tests:** 18 new tests; existing cognitive-memory tests unchanged and passing.
- **Benchmark (seeds 0–9):** A retention after B 0.53 without replay vs 0.94 with replay (joint 0.995); dose-response 0.53→0.97 over replay budget 0→80; episodic-only held-out 0.00 and delayed 0.00; delayed combined recall 0.94 (replay) vs 0.53; provenance gate 0.94 vs 0.36; replay costs B held-out 0.94→0.90.
- **Limitations:** synthetic tasks; linear learner; random (not sequence or prioritised) replay; RAM-only.

## Session 2026-11-29 (continued) — M8 curriculum knowledge graph

**Status:** on main (`6067de0`, `2a6b0e4`). CI **passed** for `2a6b0e4` ([run 46249828236](https://github.com/aakashsiwach/artificial-human/actions/runs/46249828236)).

- **Files:** `src/artificial_human/knowledge/{curriculum_graph,curriculum_sources,curriculum_eval}.py`, `src/artificial_human/cli.py` (`curriculum-eval`), `.github/workflows/ci.yml`, `tests/test_curriculum_graph.py`, `docs/CURRICULUM_GRAPH.md`, `docs/CURRICULUM_KNOWLEDGE.md`, `docs/benchmarks/curriculum-retrieval.{md,json}`.
- **Official source verified:** CBSE Computer Applications (165) Class IX 2026-27, retrieved 2026-11-29 from cbseacademic.nic.in, SHA-256 recorded; marks reconstructed from totals and flagged.
- **Unavailable (registered as gaps, not filled):** CBSE 083 2025-26/2026-27 (404), ISC CS XI (404), ICSE Computer Applications (no official document located).
- **Details:** typed nodes/relations, citation-required nodes, acyclic prerequisites, evidence-gated coverage (no `complete` without verified source + explained concepts + assessment), cited retrieval with context and learning paths, `teach()` into semantic memory as `instructed` facts, coverage audit with stale-session detection.
- **Tests:** 11 new tests; existing curriculum tests pass unchanged.
- **Evaluation (16 curated queries, not independent):** graph P@1 1.00 / R@5 1.00 / MRR 1.00 vs existing per-corpus search 0.19 / 0.44 / 0.31; all result sets cited; no entry claims complete coverage.
- **Limitations:** a single official syllabus; seeds are original summaries; lexical retrieval; curated query set.

## Session 2026-11-29 (continued) — M9 self-improvement, M10 observability, M11 integration

**Status:** implemented and pushed to main. CI result is recorded below once verified.

- **M9:** `development/measured_improvement.py` + opt-in `noise_floor_factor` in the audio encoder. A measured gap (noisy audio frame accuracy 0.65) produces a candidate selected on dev seeds, validated on new held-out seeds (0.65 → 1.00, clean unchanged), and packaged through `SafeSelfDevelopment.propose_from_gap` as an unapplied diff plus regression test with rollback plan; the live source hash is checked unchanged. CLI `improvement-proposal`. Doc: `docs/MEASURED_SELF_IMPROVEMENT.md`.
- **M10:** `capabilities.py` registry (status/evidence/persistence labels, reproduction commands, no embedded metrics) and `GET /organism/capabilities` with live persistence status. Doc: `docs/CONTROL_ROOM_UI.md`. The Control Room *Capability status* panel (Active systems tab) renders it; the endpoint is allowlisted in monitor-only mode behind owner authentication (test in `tests/test_auth.py`).
- **M11:** `learning/perceptual_learning.py` composes consent → perception → attention → prediction error → episodic memory → runtime → complementary learning → sleep → recall. Held-out recall after delay 1.00 with sleep vs 0.74 without (majority 0.50), seeds 0–4. CLI `integration-eval`. Doc: `docs/INTEGRATED_PERCEPTUAL_LEARNING.md`.
- **Tests:** 5 new tests in `tests/test_phase9_11_integration.py`; full suite 719 passed, 1 Linux-only skip.
- **M12 (release):** CI on GitHub and the deployed `/health` are checked after push; the Render deployed SHA still needs the owner to select the Render workspace for the connector.

## Deployment pipeline (Render)

- `.github/workflows/deploy-render.yml` runs after a successful CI push run on `main` (or manually). It skips if `main` has moved on, triggers the Render deploy hook (`RENDER_DEPLOY_HOOK_URL` repository secret), then polls `/health` until the live `commit` equals the CI commit and smoke-tests that `/organism/capabilities` returns 401 without auth. It fails if any check does not verify.
- `/health` now reports `commit` from Render's `RENDER_GIT_COMMIT` (validated as a 40-hex SHA, else `unknown`).
- `render.yaml` sets `autoDeployTrigger: "off"` so the workflow is the single deploy path; this takes effect when the Render Blueprint is synced (or set the service's Auto-Deploy to Off in the dashboard).
- Observed before this change: Vercel served commit `b822dc3`'s panel while Render still returned 404 for the new endpoint, i.e. Render had not deployed the CI-passing commit.

## Next concrete tasks

1. Confirm the Render deployed SHA (needs the Render workspace selection).
2. M3 follow-up (**implemented locally, synthetic sample**): `StimulusConditionedForecaster` with internal validation ridge selection + synthetic ZAPBench-style `build_zapbench_style_recording` and `H01_FRAGMENT_SUMMARY` in `connectomics/{forecasting,zapbench_sample}.py`. Bounded real ZAPBench extract download remains separate.
3. M5 follow-up (**implemented locally, simulated task**): `fit_cell_type_parameters` fits `weight_per_contact` on a training stimulus set and evaluates on held-out stimuli against controls; `Graph.multi_contact_distribution` summarizes repeated contact counts.
4. Choose and licence-review a small real extract (FlyWire/MaleCNS via neuPrint) for the first `observed`/`predicted` import.

## Session 2026-11-29 (continued) — Research blogs & remaining gap closures

- **Google Research (`Titans`, `MIRAS`, `Nested Learning`):** Added `NestedContinuumLearner` (surprise-gated fast weights, bounded surprising buffer, slow L2 consolidation anchor) in `learning/complementary.py` and evaluated it in `learning/continual_benchmark.py`.
- **Google Research (`MoGen` morphology metrics & point cloud):** Added Sholl intersections, tortuosity, spatial extent, radius statistics, non-adjacent collision proxy, and deterministic `sample_surface_points()` in `neural/morphology.py` (labelled `synthetic_surface_point_cloud`, not MoGen).
- **Google Research corpus & read-only live retrieval:** Expanded `knowledge/research/brain_research.json` (H01, ZAPBench, MaleCNS, Titans+MIRAS, Nested Learning, GRADMM, Research@ 2026) and connected read-only curated curriculum/research citations (`ArtificialOrganism.curated_knowledge_lookup`) into `BrainService.respond()`.
- **Cortical Labs (`CL API`, `arXiv:2602.11632`):** Added `ClosedLoopContractEngine` in `neural/closed_loop_contract.py` for transactional batch admission and microsecond-aligned LIF latency readouts (simulated software contract only).
- **Privacy-strict numeric perception API & owner-reviewed Learning PR pipeline:** Added `/perception/status`, `/perception/features` (rejects raw bytes/URIs with `extra="forbid"`, enforces `sensory_perception` consent), and `development/learning_pr.py` + `.github/workflows/self-learning-pr.yml` (`merged=False`, owner review required).
