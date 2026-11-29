# Integrated Brain Research Phase

**Branch:** `feat/integrated-brain-research-platform`  
**Scope:** one coordinated pull request covering the five requested development priorities.  
**Scientific boundary:** computational prototype; no claim of a complete biological brain, consciousness, sentience, or human-equivalent cognition.

## Implementation status against the requested priorities

### Priority 1 — strengthen the connected brain

Implemented in this phase:
- A bounded six-neuron recurrent thalamocortical/cortical LIF subnetwork with a thalamic relay, excitatory cortical populations, an inhibitory population, association activity and executive feedback.
- The cortical subnetwork runs inside each enabled organism tick. Its measured activity produces bounded attention and memory gates.
- Cortical activity conditions sensory attention, working-memory salience, hippocampal encoding strength and the neural state supplied to action selection.
- The existing temporal episodic replay mechanism is now instantiated in the organism loop. Co-attended event IDs are replayed and the corresponding consent-scoped neural engrams are strengthened using the current consolidation-bias signal.
- Reset clears recurrent state, replay transitions and replay history.
- Explicit recurrent, inhibition-off and disconnected circuit controls; matched ablation reports; bounded scaling/resource benchmark.

The circuit is a small engineering experiment, not an anatomically faithful cortex or thalamus. Its synaptic parameters are explicit model assumptions.

### Priority 2 — real sensory intelligence

Existing implementations retained and integrated:
- Vision: bounded RGB processing, figure/ground segmentation, proto-object geometry, colour/shape, salience and spatial relations.
- Audio: bounded PCM analysis, segmentation, onsets, periodicity and pitch.
- Speech: pluggable `SpeechRecognizer`; the default honestly reports `unavailable` rather than fabricating a transcript.
- Video: bounded frame sampling, motion energy, scene-cut detection, anonymous object tracking and event extraction.
- Perception service: consent-gated media intake, per-modality prediction error, bounded derived observations, cross-modal temporal binding, optional consent-scoped episodic writes and runtime event submission.
- A validated `SemanticVisionEncoder` now attaches provider-supplied object categories to bounded scene detections; it also feeds the existing video analyser through the same encoder protocol.
- A `CallableSpeechRecognizer` adapts an explicitly configured speech model and validates transcript bounds. The default remains unavailable.

Scientific limitation: the default vision encoder is a transparent heuristic, not semantic category recognition. Semantic categories and speech transcripts are only available when an actual learned model provider is configured. No pretrained model weights are silently bundled or claimed.

### Priority 3 — connectomics research platform

Existing implementation retained:
- Typed neuron and synapse records with dataset/specimen/version identity.
- Provenance, licensing, checksums, evidence categories and review state.
- Bounded, atomic, idempotent in-memory manifest import with cancellation and audit records.
- Directed graph queries, contact-count semantics, confidence/evidence filtering, degree and region-flow summaries, connected components and motif counts.
- Explicit connectome-to-LIF parameterisation profiles and disconnected, shuffled, random, fixed-weight, inhibition and lesion controls.
- Structure/activity alignment and forecasting baselines.

Added in this phase:
- A bounded one-neuron MaleCNS v1.0 neuPrint sample adapter.
- An optional import command using an operator-provided `NEUPRINT_TOKEN`; no credentials are stored in code.
- Dataset metadata records Drosophila melanogaster, MaleCNS v1.0, CC-BY-4.0, attribution and 8 nm voxel coordinates.
- Neuron records are labelled proofread; synapse-site detections are labelled observed. Local row IDs are not misrepresented as source synapse IDs.
- The importer caps the sample and validates the resulting manifest before writing it.

The official dataset is public and CC-BY-4.0, but neuPrint sample retrieval requires an operator-provided token. This PR adds the import path; it does not claim that a live sample was downloaded in this environment. No bulk connectome files are downloaded.

### Priority 4 — lifelong learning

Existing implementations retained:
- Consent-scoped memory with bounded in-memory defaults and opt-in SQLite storage.
- Persistent memory records and associations through the repository abstraction.
- Temporal episodic replay, sleep consolidation proposals and owner approval before inferred memories are written.
- Forgetting, consent revocation and source deletion.
- Complementary learning, curriculum graph and curriculum retrieval.
- Continual-learning and transfer evaluations.

The neural engram circuit and temporal replay state remain volatile. Persistent semantic/episodic memory is a separate repository-backed facility; the project does not claim that every neural simulation state survives restart.

### Priority 5 — research-grade validation

Existing implementations retained:
- Deterministic neural and organism evaluation suites.
- Explicit integration ablations.
- Connectome activity recordings, temporal leakage-safe splits, and mean/persistence/linear AR/linear VAR forecasting baselines with per-horizon MAE.
- External dataset benchmark documentation and fixed-seed synthetic fixtures.
- Connectome circuit transfer and lesion/control experiments.

Added in this phase:
- Cortical recurrent/inhibition/disconnection ablation comparisons.
- A scaling runner that records cycle count, simulation steps, neuron/synapse counts, spike totals, elapsed time and peak traced allocations.
- A reproducible command: `python scripts/benchmark_thalamocortical.py`.

ZAPBench-compatible metric and forecasting support is not the same as importing and validating against the full ZAPBench recordings. The benchmark report must identify the data as synthetic, measured or predicted.

## Reproducibility commands

```bash
pytest -q tests/test_thalamocortical.py tests/test_organism_loop.py
pytest -q tests/test_malecns_sample.py tests/test_connectomics.py tests/test_connectome_circuit.py
pytest -q tests/test_semantic_perception.py tests/test_sensory_encoders.py tests/test_local_media.py
pytest -q tests/test_sleep_consolidation.py tests/test_episodic_replay.py tests/test_complementary_learning.py
python scripts/benchmark_thalamocortical.py
```

For a real MaleCNS sample, install the optional client and provide a token out of band:

```bash
pip install neuprint-python
export NEUPRINT_TOKEN='provided-by-neuprint'
python scripts/import_malecns_sample.py --root-id <male-cns-body-id> --max-synapses 256
```

The generated manifest is a bounded extract, not the full connectome. Keep it in a data directory with its source attribution and checksum; do not commit credentials.

## Acceptance interpretation

A software module is not considered biologically complete because it has an anatomical name. The deliverable is a connected, bounded and testable computational system with explicit assumptions, reproducible ablations, provenance-aware external data paths and honest evidence labels.
