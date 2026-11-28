# Higher-education curriculum knowledge seed

## Scope and accuracy

This adds an original, compact common-core computing knowledge corpus for four
Indian degree families: **BCA**, **MCA**, **B.Tech Computer Science and
Engineering**, and **M.Tech Computer Science and Engineering**.

It is a **starter knowledge base, not a completed degree curriculum**. There is
no single semester-wise syllabus shared by every Indian university. Programme
length, eligibility, credit structure, course order, practicals, electives and
specialisations vary by institution, regulatory framework and admission cohort.
The identifiers `btech-cse` and `mtech-cse` deliberately scope the engineering
degrees to Computer Science and Engineering; other B.Tech/M.Tech branches need
separate subject maps.

The records are original explanations, not copied textbook chapters or
university course notes. They do not claim that every listed topic is mandatory
for every programme. Institution-specific syllabi must be versioned separately
with university, programme, cohort/session, course code and source URL.

## Coverage model

- **BCA:** programming, mathematics, data structures, databases, operating
  systems, architecture, networking, web/mobile development, software
  engineering, testing, HCI and project practice.
- **MCA:** computing foundations plus advanced data structures, algorithms,
  databases, AI/ML, distributed/cloud systems, NLP, security, research methods
  and project practice.
- **B.Tech CSE:** mathematics, programming, digital logic, architecture,
  algorithms, theory, operating systems, networks, compilers, databases,
  software engineering, AI/ML, security and engineering projects.
- **M.Tech CSE:** advanced algorithms, systems, distributed computing,
  advanced databases, machine learning, deep learning, NLP, computer vision,
  research methodology, seminars and research projects.

These are broad subject-domain maps, not rigid semester plans. An item can be
shared across degrees where the concept is commonly taught; a programme filter
controls retrieval. Advanced topics are tagged by programme and should not be
mistaken for a universal compulsory course.

## Runtime API

```python
from artificial_human.knowledge import (
    search_higher_education,
    get_program_catalog,
)

results = search_higher_education(
    "transaction isolation and database indexing",
    program="mca",
    subject="computer-science",
)
catalog = get_program_catalog()
```

The first version uses deterministic lexical retrieval, with optional degree,
subject and level filters. It has no external service or model dependency.
It remains a separate API from the school-level CBSE corpus.

## Research basis

The following official institutional curricula were consulted to identify
representative course families. They demonstrate variation rather than a
single national syllabus:

- AICTE, *Model Curriculum for Undergraduate Degree Courses in Engineering
  & Technology*, including Computer Science & Engineering:
  https://aicte.gov.in/sites/default/files/ug-vol1.pdf
- Vellore Institute of Technology, BCA detailed curriculum (AY 2024–25):
  https://vit.ac.in/sites/default/files/score/BCA-AY-2024-2025.pdf
- Fakir Mohan University, MCA curriculum (applicable 2024–25 onwards):
  https://fmuniversity.nic.in/getdata?dir=deptsyllabus&rid=syllabus12263_4920241725449941281.pdf
- University of Delhi, revised MCA syllabus (June 2024):
  https://cs.du.ac.in/uploads/syllabus/MCA/Revised-MCA-Syllabus_June%202024.pdf
- IIT Madras, M.Tech CSE curriculum (July 2024 onwards):
  https://www.cse.iitm.ac.in/mtech.php
- IIT Delhi, M.Tech CSE programme structure and electives:
  https://curriculum.iitd.ac.in/view_program.php?program_code=MCS
- IIT Hyderabad, CSE and M.Tech curriculum index:
  https://www.cse.iith.ac.in/academics/curriculum.html

## Next expansion

1. Choose institution/cohort-specific official syllabus documents and record
   provenance, version and effective academic session.
2. Expand each course into units, topics, learning outcomes, definitions,
   worked examples, exercises, lab tasks and reviewed question-answer pairs.
3. Add prerequisite graphs, mathematical notation, code examples, multilingual
   aliases and misconception checks.
4. Evaluate retrieval precision/recall and answer faithfulness separately for
   each programme and course.
5. Integrate the retriever into the organism's response path only after
   explicit tests; adding a corpus alone does not make the live brain use it.

## Scientific boundary

This static corpus is a curated software knowledge resource. It is not
biological learning, a university accreditation claim, or proof of human-like
understanding. Retrieval is deterministic lexical matching; it does not
automatically update itself from experience.
