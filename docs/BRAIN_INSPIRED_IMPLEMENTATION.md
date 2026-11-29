# Brain-inspired implementation: research-to-memory

## Purpose

This project implements selected, testable computational functions inspired by neuroscience. It is not a biological brain emulation and makes no claim of consciousness, sentience, or human-equivalent cognition.

## Evidence-to-engineering boundaries

| Research area | Source-grounded observation | Safe software analogue | Not claimed |
|---|---|---|---|
| Connectomics / MoGen | Synthetic neuronal morphology can augment reconstruction training; the reported 4.4% reduction is on reserved mouse axons. | Later: optional graph-structure datasets and synthetic topology augmentation in an isolated research/evaluation package. | No human connectome, whole-brain map, or biological neuron simulation. |
| Biological neural cultures | CL API describes deterministic, synchronized closed-loop interaction with biological neural networks. | Reproducible event contracts, timestamped sensory events, explicit input/output ordering, replayable experiments. | No biological neural culture or microsecond hardware timing in this software runtime. |
| Neural plasticity / organoids | Cortical Labs lists work on dynamic network plasticity and learning/memory in biological cultures. | Measurable, reversible memory-strength updates; reinforcement signals; consolidation proposals with owner review. | No claim that software memory is biological synaptic plasticity. |
| Adaptive systems | The artificial-brain overview describes feedback and adaptive systems, including Ashby's homeostat. | Bounded feedback loops with observable state, safety limits, and explicit rollback. | No general intelligence or self-directed code modification. |
| Brain-computer interfaces | Neuralink's homepage could not be extracted in this pass. | Keep a future BCI adapter behind a disabled interface and explicit safety review. | No product, clinical, or capability claims about Neuralink. |

## Implementation slices

### Slice A — research assimilation (started)

- Every extracted claim becomes an individually retrievable semantic memory.
- Every claim carries source URL, publisher, topic tags, evidence status, and source limitations.
- Re-imports are idempotent by stable claim fingerprint.
- Updated source metadata supersedes the previous memory version.
- A source with no extracted claims creates no factual memory.
- Research import requires active owner personal_memory consent.

### Slice B — associative cognitive memory (next)

- Create typed, provenance-preserving associations between concepts and events.
- Keep episodic, semantic, procedural, and working-memory roles distinct.
- Retrieval should combine lexical, semantic, temporal, and graph context.
- Contradictions and corrections must remain visible and traceable.
- Association strength must be bounded, inspectable, and reversible.

### Slice C — consolidation and adaptive learning

- Replay only consent-visible memories.
- Propose consolidation changes rather than silently rewriting facts.
- Use confidence, repetition, recency, usefulness, and source quality as separate signals; never collapse them into an unexplained truth score.
- Keep forgetting/decay reversible and exportable.
- Training examples remain pending until owner review.

### Slice D — sensory learning

- Begin with uploaded images/video frames and timestamped event batches.
- Preserve modality, timestamp, confidence, source, and consent.
- Add live camera/audio only after explicit permissions, retention controls, visible capture state, and deletion tests exist.
- No continuous recording by default.

### Slice E — durable runtime memory

The current organism composition root deliberately uses process-local memory. This means restart resets personal experience. Durable storage is a required engineering milestone before calling the deployed brain persistent. It must include owner isolation, consent revocation, encryption/secrets management, backup/restore tests, schema migrations, and deletion verification.

## Current limitation

The research importer writes into the active organism's memory backend. The current composition root uses volatile in-process memory, so imported research does not survive a process restart or deployment restart. Do not report the research as learned by the deployed instance until an owner-authorized import has run and persistence has been verified.
