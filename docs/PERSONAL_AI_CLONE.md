# Personal AI Clone — Knowledge Architecture

## Goal
Build an owner-authorized, source-grounded assistant representing documented professional and academic knowledge. It is not the person and must never impersonate the owner or invent human experiences.

## Retrieval architecture

1. Canonical structured JSON / relational records are the source of truth for dates, numbers, skills, qualifications and project facts.
2. Existing BM25 lexical search handles exact terms, names, technologies and phrases.
3. Existing local FastEmbed/ONNX semantic index stores normalized float32 vectors. Keep embeddings local by default.
4. Existing temporal memory model distinguishes when a fact was valid from when the system learned it.
5. Typed relationships connect education, subjects, skills, projects, employers, roles and evidence sources.
6. Existing weighted Reciprocal Rank Fusion combines lexical, semantic and temporal retrieval. Do not add a separate vector database until benchmarks justify it.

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
- [ ] Convert coherent fact groups into consent-aware memory records.
- [ ] Add incremental local embedding and hybrid retrieval tests.
- [ ] Add citations and conflict-aware answer assembly.
- [ ] Add encrypted private-profile storage.
- [ ] Add owner-authenticated API routes and Control Room UI.
- [ ] Evaluate factuality, retrieval precision, privacy boundaries and update latency.
