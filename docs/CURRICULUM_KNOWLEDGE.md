# Curriculum knowledge seed (pre-primary to Class 12)

## Purpose

The artificial_human.knowledge package adds a compact, source-controlled starter
corpus of original educational explanations. It covers early-learning outcomes
(pre-nursery, nursery, LKG and UKG) and representative CBSE/NCERT-aligned topics
across Classes 1–12. It is intended to make common school concepts retrievable
without a language-model call.

This is **not** the complete CBSE syllabus, a complete set of NCERT books, or
all human knowledge. CBSE syllabi and prescribed materials change by academic
session, subject, stream and school. The corpus intentionally contains short
original summaries rather than reproducing copyrighted textbook passages.

## Runtime API

Use `from artificial_human.knowledge import search_knowledge` and call
`search_knowledge(query, grade='class-10', subject='science')`.

The first version uses deterministic lexical ranking and optional grade/subject
filters. It has no external service, database, model download, or network
dependency. `get_grade_catalog()` reports which subject areas are represented
in the bundled seed corpus.

## Coverage and next steps

The seed includes foundational literacy, number sense, arithmetic, fractions,
measurement, environmental awareness and representative middle/secondary topics.
For Classes 11–12 it now includes multiple flexible pathways: Science (Physics,
Chemistry, Mathematics, Biology and Computer Science; including PCM, PCB and
PCMB-style combinations), Commerce (Accountancy, Business Studies, Economics,
Entrepreneurship, Mathematics and Informatics Practices), Humanities/Arts
(History, Geography, Political Science, Sociology, Psychology, Legal Studies,
Fine Arts and Media Studies), plus vocational domains such as Physical Education,
Tourism/Hospitality and Retail. This is subject-domain coverage, not an assertion
that every subject is offered at every school or belongs to a rigid stream.
It remains a representative seed, not exhaustive. Confirm exact subjects and
placement against the official CBSE curriculum for the target academic session.

Recommended expansion: import official CBSE curriculum learning outcomes and
NCERT chapter metadata with session, subject, class and source URL; add reviewed
original explanations and worked examples for every learning outcome; add
multilingual aliases, prerequisite graphs, misconception notes and question-
answer pairs; evaluate recall@k, precision@k and answer faithfulness; connect
retrieval to existing semantic/working memory through an explicit read-only
interface. Curriculum facts must not be mixed with private owner memories or
treated as executable instructions.

## Scientific boundary

A static curriculum corpus is not infant learning, neural plasticity, biological
semantic memory, or evidence of human-like understanding. Retrieval is a fast
deterministic lookup baseline. Learning from experience, correcting
misconceptions and retaining new knowledge require separate tested mechanisms
and provenance rules.

## Provenance-aware curriculum graph (M8)

These seed items are imported into the typed, cited curriculum graph as `original_summary` concepts alongside the verified official CBSE Computer Applications (165) Class IX 2026-27 syllabus. See [CURRICULUM_GRAPH.md](CURRICULUM_GRAPH.md) for sources, coverage rules and the retrieval evaluation.
