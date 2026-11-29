# Internal education memory — first implementation

## Goal

Answer questions about already-learned educational material from local, version-controlled knowledge assets. The retrieval path must not call an LLM, embedding provider, search engine, network service, or third-party database.

## First vertical slice

- `src/artificial_human/education/internal_brain.py` loads a local JSON knowledge pack.
- Deterministic lexical retrieval ranks relevant entries.
- Answers include knowledge IDs and source provenance.
- The engine abstains when it cannot find relevant material.
- Tests cover BCA/MCA comparison, a BCA computing subject, deterministic retrieval and unknown-topic abstention.

## Current coverage boundary

The starter pack contains a small set of BCA/MCA computing foundations and degree-level explanations. It is **not** a complete BCA or MCA syllabus, is not an official curriculum transcription, and has not been validated against every university or academic year. The source labels intentionally distinguish curated starter explanations from official syllabus evidence.

## Runtime and persistence

The pack is shipped as a version-controlled source asset and loaded locally. The current implementation is read-only at runtime; it does not silently rewrite source code or persist new user experiences. This gives repeatable knowledge across deployments. Future ingestion should produce reviewed, versioned knowledge-pack changes with provenance, licence checks, duplicate detection and assessment results.

## Next gates

1. Add current official syllabus packs for named universities and academic years, retaining source URLs, publication dates, licences and checksums.
2. Add a curriculum ontology: programme → semester → course → module → concept → prerequisite.
3. Add structured worked examples, exercises, answer keys and rubric-based assessments.
4. Add knowledge mastery states with evidence (unseen, learned, practiced, assessed, mastered).
5. Integrate this provider-free service into the authenticated chat request path as a first-class internal responder. The responder must run before optional LLM fallback and support a strict offline-only mode.
6. Add a CI test that blocks all network/provider calls during internal education tests.

No LLM-generated text should be silently promoted to verified knowledge. A provider may assist a human-reviewed ingestion workflow, but internal answering must remain independent.
