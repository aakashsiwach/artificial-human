# Provenance-aware curriculum knowledge graph (M8)

**Status:** Implemented. **One** official syllabus is ingested and verified: CBSE Computer Applications (165), Class IX, 2026-27. The repository's existing school, higher-education and course-map seeds are imported as original summaries. Official CBSE Computer Science (083), ICSE and ISC documents were **unavailable** at the attempted URLs and are registered as gaps, not filled in.
**Code:** `src/artificial_human/knowledge/{curriculum_graph,curriculum_sources,curriculum_eval}.py` · **Tests:** `tests/test_curriculum_graph.py` · **CLI:** `artificial-human curriculum-eval [--output PATH]` · **Report:** [benchmarks/curriculum-retrieval.md](benchmarks/curriculum-retrieval.md)

## Problem

The repository already had three seed corpora: 83 school concepts, 39 higher-education concepts and 66 course-map modules. They were disconnected, with free-text "verify against the syllabus" notes and no versions, sessions, typed relations, coverage status or citations. Nothing stopped a summary from being presented as an official syllabus.

## Design

- **`SourceRecord`.** Every source has an issuer, a title, a URL and session where known, and a verification state:
  - `verified_official` requires URL, session, retrieval date and SHA-256;
  - `original_summary`;
  - `unavailable`: content can never be attributed to it.
- **Nodes.** Kinds are board, programme, syllabus, course, unit, topic, concept, outcome, exercise and reference. Every node cites at least one source.
- **Typed relations.** `part_of`, `prerequisite`, `teaches`, `assessed_by` and `learned_from` are validated by endpoint kind; `related_to` is untyped. Prerequisite cycles are rejected.
- **Coverage.** Each syllabus or course is `not_started`, `outline_only`, `partial`, `source_verified` or `complete`.
  - `source_verified` needs a verified official source.
  - `complete` additionally needs every unit to teach at least one concept with an authored explanation **and** be assessed. A structure-only mapping therefore cannot claim completeness.
- **Retrieval.** `search()` returns lexical hits with citations (including verification state and session), the part-of context chain and the prerequisite learning path. `verified_only=True` restricts results to official sources.
- **Learning interface.** `teach()` writes `instructed` semantic facts carrying citations and verification state. Confidence is 0.9 for official sources and 0.6 for summaries. Curriculum knowledge never enters neural weights directly.
- **Audit.** `coverage_audit()` reports counts by kind and verification, coverage per syllabus or course, assessed units, stale sessions, unavailable official sources and unresolved free-text prerequisites. It also states whether any entry claims completeness.

## What was verified, and how

- **Source:** `https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart1/Computer_Applications_SecP1IX_2026-27.pdf`, retrieved 2026-11-29, SHA-256 `0d9f887a…14ed8b`.
- **Taken from the document:**
  - subject code 165, Class IX, session 2026-27;
  - 4 units with short topic headings;
  - 6 learning outcomes, paraphrased;
  - the practical breakdown: lab tests 3 × 10, report file 8, viva 2, project 10.
- **Marks reconstruction:** the marks table was garbled by PDF layout extraction. The recorded per-unit marks and periods (20/20/10, 15/10/05, 15/20/55, lab 50) are the only assignment consistent with the printed totals (100 marks, 50 theory periods, 70 practical periods). This is noted on the source record.

**Attempted but unavailable (registered as gaps):**
- CBSE Computer Science 083, 2025-26 and 2026-27: HTTP 404 at the attempted `cbseacademic.nic.in` paths.
- ISC Computer Science XI (revised): HTTP 404 at a `cisce.org` upload path.
- ICSE Computer Applications IX-X: no official CISCE document was located, only third-party copies. Those are not ingested.

## Evaluation

The query set has 16 queries spanning the official CBSE syllabus, the school seed, the higher-education seed and the course map. It is a curated regression set written alongside the graph, **not** an independent benchmark. One gold set was widened after the first run, because "Theory of computation" existed as an equally correct higher-education concept.

| Metric | Graph | Existing per-corpus search (baseline) |
|---|---|---|
| precision@1 | 1.00 | 0.19 |
| recall@5 | 1.00 | 0.44 |
| MRR | 1.00 | 0.31 |
| result sets fully cited | 1.00 | — (no citations) |
| top-1 from a verified official source | 0.44 | — |

The baseline cannot reach the official syllabus or the course map at all, which accounts for most of the gap. This shows that integration and citation work. It is not a claim of retrieval quality on independent queries.

Audit: 681 nodes and 823 edges. 38 nodes trace to the official source and 643 to original summaries. Coverage is `source_verified` for 2 entries and `outline_only` for 66. **No entry claims complete coverage.** There are 4 unavailable official sources and 0 unresolved prerequisites.

## Not done

- Official CBSE 083, ICSE, ISC, NCERT and university syllabi. These need working official URLs, or documents supplied by the owner.
- Authored concept explanations for the CBSE 165 topics, which is what `complete` coverage would require.
- University- and institution-specific overlays (BCA, MCA, B.Sc., B.Tech, M.Tech) from official regulations.
- Exercises and question banks beyond the official assessment structure.
- Semantic (embedding) retrieval and answer-faithfulness evaluation.
- Advanced research topics (computational neuroscience, connectomics and so on), which currently live in `knowledge/research` and the research docs rather than this graph.
