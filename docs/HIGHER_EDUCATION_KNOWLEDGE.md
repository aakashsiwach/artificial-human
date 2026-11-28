# Higher-education curriculum knowledge base

## Scope and completeness contract

This repository contains an original common-core computing curriculum for
**BCA**, **MCA**, **B.Tech Computer Science and Engineering**, and
**M.Tech Computer Science and Engineering**. It includes searchable concept
records and 66 course-level learning maps with units, outcomes and practical
suggestions.

This is not a universal official syllabus. Indian universities differ in
programme duration, credits, course codes, semester placement, electives,
multidisciplinary requirements and academic-session revisions. BCA may be
three or four years; MCA structures and entry pathways vary. B.Tech/M.Tech are
scoped to CSE, not every engineering discipline. The semester map is a suggested
learning sequence, not an assertion that every institution teaches these exact
subjects in these exact semesters.

Each course outline is a topic map, not a full textbook. A complete institution-
specific curriculum requires the current official syllabus, learning outcomes,
lab manuals and assessment scheme with provenance. The corpus uses original
summaries and does not reproduce copyrighted textbook passages.

## Degree pathways

### BCA — six-semester reference pathway
1. Mathematics for Computing I; Programming Fundamentals with C; Computer Fundamentals and IT.
2. Mathematics for Computing II; Data Structures using C; DBMS.
3. Java/OOP; Operating Systems; Computer Organisation and Architecture.
4. Python; Computer Networks; Unix and Shell Programming.
5. Software Engineering; Web Technologies and Full-Stack Development; AI and Data Analytics.
6. Mobile Application Development; Cybersecurity and Professional Ethics; Capstone and Internship.

A four-year honours/research BCA needs institution-specific additional semesters,
research, multidisciplinary and skill courses.

### MCA — four-semester reference pathway
1. Mathematical and Statistical Foundations; Advanced Programming and OOP; Advanced Data Structures and Algorithms.
2. Database Systems and Data Engineering; Operating Systems and System Programming; Computer Networks.
3. Software Architecture and Engineering; AI and Machine Learning; Cloud and Distributed Computing.
4. Advanced Elective; Research Methodology and Dissertation; Industry Internship and Major Project.

### B.Tech CSE — eight-semester engineering pathway
1. Engineering Mathematics I; Engineering Physics; Basic Electrical and Electronics Engineering.
2. Engineering Mathematics II; Engineering Chemistry and Materials; Engineering Graphics, Design and Workshop.
3. Programming and Problem Solving; Discrete Mathematics; Digital Logic and Computer Design.
4. Data Structures and Algorithms; Computer Organisation and Architecture; Probability, Statistics and Numerical Methods.
5. Operating Systems; DBMS; Theory of Computation.
6. Computer Networks; Compiler Design; Software Engineering and DevOps.
7. AI and Machine Learning; Information Security and Cryptography; Professional Elective and Innovation Studio.
8. Major Project/Internship/Seminar; Distributed Systems and Cloud Computing; Open Elective.

Engineering programmes also require institution-defined humanities, management,
environment, communication, ethics, internship and audit courses. Those
credit/category rules must be imported from the applicable university/regulator.

### M.Tech CSE — four-semester advanced/research pathway
1. Advanced Mathematical Foundations; Advanced Algorithms and Complexity; Advanced Computer Systems.
2. Distributed Systems and Cloud Infrastructure; Advanced Database and Data Management; Advanced Machine Learning and Deep Learning.
3. Two Specialisation Electives; Research Methodology and Proposal Seminar.
4. Thesis and Defence; Research Seminar and Technical Communication; Research or Industry Internship.

Specialisations include AI/ML, data science, systems, networks, security, theory,
software engineering, NLP, computer vision and other department-specific areas.

## Runtime APIs

```python
from artificial_human.knowledge import (
    search_higher_education, get_program_catalog,
    get_course_map, get_course_catalog,
)
hits = search_higher_education(
    "transaction isolation and database indexing",
    program="mca", subject="computer-science",
)
semester_one = get_course_map("btech-cse", semester=1)
all_mtech_courses = get_course_map("mtech-cse")
```

The concept retriever uses deterministic lexical ranking and degree/subject
filters. Course maps are typed static data; neither needs a model, database or
network service.

## Official curriculum references

- AICTE, *Model Curriculum for Undergraduate Degree Courses in Engineering & Technology*, Volume I, including CSE: https://aicte.gov.in/sites/default/files/ug-vol1.pdf
- AICTE, updated UG CSE curriculum: https://www.aicte.gov.in/sites/default/files/Updated-AICTE%20-%20UG%20CSE.pdf
- Guru Gobind Singh Indraprastha University, BCA detailed syllabus: https://ipu.ac.in/syllabus/sybca.htm
- GGSIPU programme syllabus index for BCA/MCA/B.Tech: https://www.ipu.ac.in/usict/Scheme_Syllabus.php
- Indira Gandhi National Tribal University, NEP-2020 BCA/MCA curriculum: https://portal.igntu.ac.in/upload/syllabus/Master-of-Computer-Application-%28M.C.A.%29-COMSC-PG1-14may2025-0243p.pdf
- University of Delhi, revised MCA syllabus: https://cs.du.ac.in/uploads/syllabus/MCA/Revised-MCA-Syllabus_June%202024.pdf
- IIT Madras, M.Tech CSE: https://www.cse.iitm.ac.in/mtech.php
- IIT Delhi, M.Tech CSE: https://curriculum.iitd.ac.in/view_program.php?program_code=MCS
- IIT Hyderabad, CSE curriculum index: https://www.cse.iith.ac.in/academics/curriculum.html

These are reference pointers, not evidence that this repository reproduces every
course in those documents. Verify links and effective session before enrolment.

## Institution-specific ingestion still required

1. Record university, campus, programme, regulation, cohort, academic session,
   official source URL and retrieval date.
2. Import course codes, credits, L-T-P hours, prerequisites, unit headings,
   outcomes, labs and assessment scheme.
3. Preserve mandatory, elective, audit, minor, open-elective and skill-course
   categories as defined by each source.
4. Add reviewed worked examples, derivations, diagrams, code, exercises, labs,
   projects and question-answer pairs for each outcome.
5. Evaluate coverage against a syllabus checklist and reviewed question set.
   Do not infer coverage from a broad subject name.

## Scientific and operational boundary

A curated curriculum index is not a complete textbook, accredited degree or
evidence of human-level understanding. It is not yet connected to the live
cognitive response path. Integration requires a separately tested change.
