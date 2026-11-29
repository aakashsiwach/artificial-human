# Brain research → software implementation matrix

**Status:** Active engineering research register  
**Reviewed:** 2026-11-29  
**Purpose:** Keep neuroscience claims, computational hypotheses, source modules, tests, and unresolved gaps traceable.

This document is a research-to-engineering map, not a claim that the repository reproduces a human brain. Biological systems are heterogeneous, distributed, plastic, embodied, and still incompletely understood. A software component may borrow a principle without being anatomically or functionally equivalent to the named structure.

## Evidence and implementation rules

1. **Evidence before analogy.** Prefer peer-reviewed reviews, primary research, consensus reports, and reputable scientific/medical references. Record disagreements and uncertainty rather than presenting one theory as settled.
2. **Separate levels.** Distinguish molecular/cellular mechanisms, local circuits, large-scale networks, cognition, behaviour, and subjective experience. Success at one level does not validate another.
3. **Operationalize claims.** Every implemented hypothesis needs an explicit input/output contract, a reproducible task, a baseline or ablation, measurable outcomes, and known failure conditions.
4. **No reverse inference.** A software module named hippocampus, amygdala, cortex, or cerebellum does not establish that it performs the full biological function.
5. **Safety and privacy.** Human/animal experiments, neural tissue, medical claims, biometric capture, and physical actuation require separate ethical, legal, privacy, and safety review. No autonomous source mutation or physical actuation is enabled by this register.

## System-level research map

| Biological research area | Broadly supported principle to study | Existing software correspondence | Current gap / next validation |
|---|---|---|---|
| Neurons and synapses | Excitability, membrane integration, excitation/inhibition, synaptic transmission, temporal dynamics | `neural/simulation.py`, `development/program.py` | Expand beyond the 12-unit prototype; test heterogeneous neuron/synapse models and stability at scale |
| Local plasticity | Activity-dependent changes; multiple plasticity rules and modulatory context | `neural/plasticity.py`, developmental STDP-inspired updates | Compare rules across independent tasks, prevent catastrophic weight drift, report generalization and ablations |
| Homeostasis and development | Activity regulation, maturation, pruning, critical-period-like changes | `development/program.py`, homeostasis and developmental clocks | Validate long-run stability and staged learning under changing task distributions |
| Population coding | Distributed, noisy, task-dependent neural representations | `neural/population.py`, sensory encoders | Add calibrated decoding, noise robustness, representational similarity and cross-task transfer |
| Sensory systems | Hierarchical, modality-specific feature extraction and recurrent feedback | `neural/sensory.py`, `neural/local_media.py` | Real camera/audio data are not semantically understood; add consented datasets, task labels, robustness and end-to-end routing |
| Multisensory integration | Reliability weighting and causal segregation/integration | `neural/multisensory.py` | Move beyond a scalar synthetic task; test high-dimensional calibrated cues, asynchronous streams and missing modalities |
| Thalamocortical and cortical networks | Specialized recurrent subnetworks with routing, feedback, and integration | LIF substrate and circuit prototypes | No explicit large-scale thalamocortical architecture or validated hierarchical routing yet |
| Hippocampal/medial temporal memory | Episodic binding, pattern separation/completion, retrieval and interaction with cortical knowledge | `neural/episodic.py`, memory stores, replay | Scale beyond sparse toy engrams; test interference, context drift, delayed recall and source attribution |
| Sleep and consolidation | Reactivation/replay and systems-level memory transformation during sleep | `sleep.py`, `episodic_replay.py`, consolidation proposals | Validate replay scheduling, retention/forgetting trade-offs and transfer against no-replay controls |
| Attention | Distributed orienting, selection, alerting and executive control networks | `cognition/attention.py` and cognitive pipeline | Current selection is partly heuristic; connect salience and competition to neural state and benchmark distractor resistance |
| Executive control / working memory | Goal maintenance, limited active representations, conflict monitoring and flexible control | `cognition/working_memory.py`, executive planning | Integrate with neural dynamics; evaluate multi-step tasks, interference, switching and bounded capacity |
| Basal ganglia / action selection | Parallel cortico-basal-ganglia-thalamic loops; action valuation and reinforcement learning | `neural/action_selection.py`, action learner | Tabular small action set; no anatomically faithful CBGT network or neural motor decoding |
| Cerebellar prediction/control | Predictive sensorimotor calibration and error-driven adaptation | `neural/adaptive_control.py`, forward model | Test delayed/noisy feedback and transfer across dynamics; do not label as a cerebellum replica |
| Brainstem / arousal / autonomic regulation | Brainstem nuclei interact with cortex and coordinate state-dependent functions | Runtime resource governance is only a software analogy | No brainstem circuit, neuromodulatory/arousal model, or validated autonomic controller |
| Emotion, motivation and valuation | Distributed affective/valuation systems influence learning, memory and action | Reward signals and bounded resource policies | No validated affective model; avoid inferring human emotion from text or physiology |
| Language and social cognition | Distributed, experience-dependent systems with cultural and developmental influences | Optional language-model adapter and source knowledge | LLM is not a brain model; no grounded language acquisition or validated theory-of-mind model |
| Glia, vasculature and metabolism | Neural function depends on non-neuronal cells, energy supply and neurovascular coupling | Software resource/metabolism governance only | No cellular glia, blood flow, oxygen/glucose, or neurovascular simulation |
| Brain-wide connectivity | Specialized regions form interacting, overlapping and recurrent networks | Small neural circuits and software orchestration | No whole-brain connectome; architecture should grow by tested subnetworks, not arbitrary anatomical naming |

## Research anchors

The following sources are starting points, not an exhaustive or final bibliography. Read the full paper and record methods, species, sample, limitations, and replication status before using a finding to justify a design.

- **Brain organization and major structures:** NCBI Bookshelf, *Physiology, Brain* — https://www.ncbi.nlm.nih.gov/books/NBK551718/
- **Attention networks:** Petersen & Posner, *The Attention System of the Human Brain: 20 Years After* (2012) — https://pmc.ncbi.nlm.nih.gov/articles/PMC3413263/
- **Memory systems and consolidation:** *Cognitive neuroscience perspective on memory: overview and summary* (2023) — https://pmc.ncbi.nlm.nih.gov/articles/PMC10410470/
- **Sleep and systems consolidation:** Klinzing, Niethard & Born, *Mechanisms of systems memory consolidation during sleep* (2019) — https://www.nature.com/articles/s41593-019-0467-3
- **Sleep and memory formation, updated review:** Lutz, Harkotte & Born, *Sleep’s contribution to memory formation* (Physiological Reviews, 2026) — https://doi.org/10.1152/physrev.00054.2024
- **Cortical/subcortical and brainstem connectivity:** *Integrating brainstem and cortical functional architectures* (Nature Neuroscience, 2024) — https://pmc.ncbi.nlm.nih.gov/articles/PMC11614745/
- **Cortico-basal-ganglia-thalamic organization:** Dong, Foster & Hintiryan, *The cortico-basal ganglia–thalamic network: a connectomic framework* (Nature Reviews Neuroscience, 2026) — https://www.nature.com/articles/s41583-026-01093-7
- **Neuroplasticity:** Gazerani, *The neuroplastic brain: current breakthroughs and emerging frontiers* (2025) — https://doi.org/10.1016/j.brainres.2025.149643
- **Multisensory cue combination:** Seilheimer, Rosenberg & Angelaki, *Models and processes of multisensory cue combination* (2014) — https://pmc.ncbi.nlm.nih.gov/articles/PMC3980502/

## Required research record for every new subsystem

A new subsystem is not considered implemented merely because code exists. Its pull request must include:

- Research question and bounded claim.
- Source citations and evidence level (established finding, active debate, computational hypothesis).
- Biological level and species/context studied.
- Software abstraction and explicit statement of what is not modelled.
- Module/API ownership and data-flow diagram.
- Deterministic tests for invariants and edge cases.
- Task-level evaluation against at least one meaningful baseline.
- Ablations that isolate the claimed mechanism.
- Resource bounds, failure handling, privacy/consent implications.
- Observed results, reproducibility command, and remaining limitations.

## Release gates for the two project areas

### Gate A — brain-inspired neural architecture

- [ ] Architecture map covers cellular, circuit, network, cognitive, body/environment, and non-neuronal support levels.
- [ ] Each active subsystem has one clear owner, typed interfaces, bounded queues/state, and documented update cadence.
- [ ] Recurrent communication and top-down/bottom-up feedback are demonstrated in integrated tasks.
- [ ] Neural activity measurably influences perception, memory, decisions, and action—not just dashboard telemetry.
- [ ] Scale, stability, noise, ablations, and performance are measured at multiple network sizes.
- [ ] Competing hypotheses and failed experiments remain documented.

### Gate B — human-brain research translated into software

- [ ] Research register includes source, claim, evidence strength, biological scope, implementation mapping, and limitations.
- [ ] No subsystem is marked complete without tests and a task-level baseline.
- [ ] High-priority missing systems have scoped issues and acceptance criteria.
- [ ] Research citations are reviewed and refreshed as the field evolves.
- [ ] Project documentation and Control Room status match the code that is actually active.

## Current conclusion

The repository already contains a meaningful set of brain-inspired computational experiments. The two areas requested here are **not complete**: this matrix makes the gaps explicit and establishes a common acceptance standard. The next engineering phase should prioritize integration of existing neural and cognitive subsystems, then add missing network-level mechanisms only when a falsifiable task and evidence justify them. The goal is a progressively richer, testable computational model—not a claim to reproduce the full human brain.
