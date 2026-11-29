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

### Slice B — associative cognitive memory (implementation started)

- Added a schema-v3 typed association table with `related_to`, `co_retrieved`, `caused_by`, `part_of`, and `learned_with` relations.
- Each edge is owner-scoped, consent-scoped, context-scoped, and has a bounded strength in the range 0–1.
- Repeated co-activation strengthens an existing edge with a saturating update; the graph does not store memory text.
- Both SQLite and volatile repository adapters implement association creation and retrieval.
- Revoking consent removes associated edges; deleting an endpoint removes its edges.
- Explicit conversation sessions learn durable co-retrieval links and can use one-hop graph recall after restart. Request-only conversations do not persist associations.
- API routes expose creation and inspection of owner-visible associations.
- Contradictions remain a separate relation and are not converted into positive associations.

Remaining work: add graph-aware ranking and evaluation, decay/consolidation policies, explicit owner review for inferred causal edges, and broader integration tests. The current automatic learner only creates `co_retrieved` edges; it does not infer causal relationships.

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

### Slice E — durable runtime memory (implementation started)

An opt-in SQLite backend is now wired into the organism composition root. Select it with `ARTIFICIAL_HUMAN_MEMORY_BACKEND=sqlite` and set `ARTIFICIAL_HUMAN_DB_PATH` to a private persistent volume path. Passing `database_path` to `ArtificialOrganism` also selects SQLite. The default remains bounded in-memory mode for backwards compatibility and test isolation.

The SQLite backend reuses the existing consent-aware repository, including owner scoping, provenance, temporal facts, links, embeddings, training examples, and schema migrations. New tests verify that a learned memory and its consent grant are readable after constructing a new organism against the same database, and that another owner cannot read it.

Before enabling this on a public deployment, provision a durable private disk, set both environment variables, verify filesystem permissions and backups, and test restart/restore and consent revocation. SQLite on an ephemeral container filesystem is not durable across host replacement.

## Current limitation

The research importer writes into whichever backend the active organism uses. Until the SQLite backend is explicitly configured on the deployed service and a persistent disk is verified, deployed experience may still be volatile. Research claims are not automatically imported merely by committing the catalog.
