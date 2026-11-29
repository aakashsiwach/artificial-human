# Personal AI Clone — Knowledge Architecture

## Goal
Build an owner-authorized, source-grounded assistant representing documented professional and academic knowledge. It is not the person and must never impersonate the owner or invent human experiences.

## Cognitive-memory principle

The profile file is a bootstrap stimulus used to teach the organism. It is not the brain's runtime memory and must not be reopened to answer questions. Once assimilated, the organism recalls from its own consent-scoped memory substrate.

This is a computational model inspired by selected memory functions, not a biological brain. Do not claim consciousness, sentience, or equivalence to human neural tissue.

## Retrieval and learning architecture

1. Assimilate coherent facts into typed episodic and semantic memories. Education, employment, projects and certifications are represented as biographical episodes; identity, skills and stable concepts as semantic knowledge.
2. Memory records carry provenance, validity, learned-at time, epistemic status and stable fact identity.
3. Local embeddings are derived associative cues, not the memory itself. Lexical and temporal signals remain available when embeddings are disabled.
4. Memory links preserve superseded versions and explicit contradictions. Updates must not silently erase history.
5. Recall runs against the organism memory interface using contextual hybrid retrieval; source files are not a recall backend.
6. A future persistence layer must preserve the same memory contract and consent semantics across restarts. Storage format is an implementation detail, not the cognitive model.

## Fast retrieval rules

- Exact lookups use stable fact keys; never use vector similarity as authority for exact dates or amounts.
- Chunk by coherent fact groups, not one giant resume vector.
- Attach owner, source, category, privacy, validity and schema-version metadata.
- Use content fingerprints to skip unchanged chunks and incrementally reindex changed content.
- Cache embedding model initialization and query embeddings; batch document embeddings.
- Return source-attributed competing values when sources conflict; never silently reconcile them.

## Privacy

- This repository is public. Only professional facts supplied for this project and safe to publish belong in the profile JSON.
- Contact information, date of birth, home address, caste/category, marital status, disability information, work-permit details and secrets must never be committed.
- Do not embed sensitive personal information. Remote embedding requires the existing external-embedding consent.
- Private profile extensions belong in encrypted, owner-authorized persistent storage.

## Clone behavior

- Ordinary answers describe what the profile records; do not claim to be Aakash.
- First-person text may be generated only as a clearly labelled draft for owner review.
- Distinguish source assertions, inferred facts and external research.
- Never invent opinions, memories, qualifications or achievements.
- Require explicit approval before sending messages, applying for jobs, changing accounts or taking consequential actions.

## Implementation checklist

- [x] Import source-attributed professional profile facts into a public-safe structured record.
- [ ] Add schema validation and typed importer.
- [x] Convert coherent fact groups into consent-aware episodic and semantic memories with incremental assimilation.
- [x] Route assimilated memories through the existing incremental local embedding and hybrid retrieval pipeline.
- [ ] Add integration tests against a configured local embedding model and retrieval evaluation.
- [ ] Add citations and conflict-aware answer assembly.
- [ ] Add encrypted private-profile storage.
- [ ] Add owner-authenticated API routes and Control Room UI.
- [ ] Evaluate factuality, retrieval precision, privacy boundaries and update latency.
