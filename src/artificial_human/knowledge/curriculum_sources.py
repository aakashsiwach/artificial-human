"""Source register and default curriculum graph.

Only one official document is ingested so far: CBSE Computer Applications
(Subject Code 165), Class IX, session 2026-27. It was retrieved from
cbseacademic.nic.in on 2026-11-29, and its SHA-256 is recorded. Unit and
topic titles are short headings taken from the document. Learning outcomes
are brief paraphrases. The marks table was reconstructed from a
layout-extracted PDF (see ``extraction_note``).

Official documents that were looked for but could not be retrieved are
registered as ``unavailable`` so the coverage audit shows the gap. No content
is attributed to them.

The repository's existing seed corpora are imported as ``original_summary``
sources. They are useful explanations, not official syllabi.
"""

from __future__ import annotations

from artificial_human.knowledge.course_map import COURSE_MAP, PROGRAMS
from artificial_human.knowledge.curriculum import CURRICULUM
from artificial_human.knowledge.curriculum_graph import CurriculumGraph, SourceRecord
from artificial_human.knowledge.higher_education import HIGHER_EDUCATION

RETRIEVED = "2026-11-29"

CBSE_CA_IX_2026_27 = SourceRecord(
    source_id="cbse-165-ix-2026-27",
    issuer="Central Board of Secondary Education (CBSE)",
    title="Computer Applications, Subject Code 165, Class IX (2026-27)",
    verification="verified_official",
    url="https://cbseacademic.nic.in/web_material/CurriculumMain27/SecPart1/"
        "Computer_Applications_SecP1IX_2026-27.pdf",
    academic_session="2026-27",
    retrieved_on=RETRIEVED,
    sha256="0d9f887a6b3a39ca838a2a9636c62663d5d48decc83dd96ea0280d3d1414ed8b",
    licence_note="Official curriculum document; headings and marks recorded as facts, "
                 "outcomes paraphrased; the PDF is not redistributed.",
    extraction_note="Marks table reconstructed from layout-extracted text: the only "
                    "assignment consistent with printed totals (marks 100, theory periods 50, "
                    "practical periods 70). Verify against the PDF before relying on marks.",
)

UNAVAILABLE = (
    SourceRecord("cbse-083-xi-xii-2026-27", "CBSE", "Computer Science (083), Classes XI-XII, "
                 "2026-27", "unavailable",
                 url="https://cbseacademic.nic.in/web_material/CurriculumMain27/SrSec/"
                     "Computer_Science_SrSec_2026-27.pdf", academic_session="2026-27",
                 retrieved_on=RETRIEVED, extraction_note="HTTP 404 at the attempted URL"),
    SourceRecord("cbse-083-xi-xii-2025-26", "CBSE", "Computer Science (083), Classes XI-XII, "
                 "2025-26", "unavailable",
                 url="https://www.cbseacademic.nic.in/web_material/CurriculumMain26/SrSec/"
                     "Computer_Science_SrSec_2025-26.pdf", academic_session="2025-26",
                 retrieved_on=RETRIEVED, extraction_note="HTTP 404 at the attempted URL"),
    SourceRecord("isc-cs-xi", "Council for the Indian School Certificate Examinations (CISCE)",
                 "ISC Computer Science, Class XI (revised)", "unavailable",
                 url="https://cisce.org/wp-content/uploads/2023/05/"
                     "35.-ISC-Computer-Science-XI-Revised.pdf",
                 retrieved_on=RETRIEVED, extraction_note="HTTP 404 at the attempted URL"),
    SourceRecord("icse-computer-applications-ix-x", "CISCE",
                 "ICSE Computer Applications, Classes IX-X", "unavailable",
                 retrieved_on=RETRIEVED,
                 extraction_note="No official cisce.org document located; only third-party "
                                 "copies found, which are not ingested"),
)

SCHOOL_SEED = SourceRecord(
    "repo-school-seed", "Artificial Human repository",
    "Original CBSE/NCERT-aligned school knowledge seed (knowledge/curriculum.py)",
    "original_summary",
    extraction_note="Original explanations; grade placement unverified against a session")
HIGHER_ED_SEED = SourceRecord(
    "repo-higher-ed-seed", "Artificial Human repository",
    "Original higher-education common-core seed (knowledge/higher_education.py)",
    "original_summary")
COURSE_MAP_SEED = SourceRecord(
    "repo-course-map", "Artificial Human repository",
    "Suggested BCA/MCA/B.Tech/M.Tech course sequence (knowledge/course_map.py)",
    "original_summary",
    extraction_note="Suggested sequence; not an institution's official regulation")


def _add_cbse_computer_applications_ix(graph: CurriculumGraph) -> None:
    src = [CBSE_CA_IX_2026_27.source_id]
    graph.add_node("board:cbse", "board", "Central Board of Secondary Education (CBSE)",
                   sources=src)
    graph.add_node("syllabus:cbse-165-ix-2026-27", "syllabus",
                   "CBSE Computer Applications (165) Class IX 2026-27", sources=src,
                   subject_code="165", grade="class-9", session="2026-27")
    graph.relate("syllabus:cbse-165-ix-2026-27", "part_of", "board:cbse")
    course = "course:cbse-165-ix"
    graph.add_node(course, "course", "Computer Applications (Class IX)", sources=src,
                   subject_code="165", total_marks=100)
    graph.relate(course, "part_of", "syllabus:cbse-165-ix-2026-27")
    units = [
        ("u1", "Basics of Information Technology", 20, 20, 10, [
            "Computer systems: characteristics and components",
            "Memory: primary (RAM, ROM) and secondary",
            "Storage devices", "Input/output devices",
            "Types of software: system and application software",
            "Computer networking: PAN, LAN, MAN, WAN, wired and wireless, cloud",
            "Multimedia: images, audio, video, animation"]),
        ("u2", "Cyber safety", 15, 10, 5, [
            "Safe browsing and social networks: identity, passwords, privacy",
            "Cyber stalking and reporting cybercrimes", "Malware: viruses, adware"]),
        ("u3", "Office tools", 15, 20, 55, [
            "Word processor: create, edit and format documents",
            "Presentation tool: slides, layouts, views, animation",
            "Spreadsheets: worksheets, formulas, SUM AVERAGE MAX MIN IF, charts"]),
        ("u4", "Lab exercises", 50, None, None, [
            "Browser settings for a secure connection",
            "Operating system file-system navigation",
            "Word processing documents including an Indian language",
            "Presentations with images, animation and sound",
            "Spreadsheet operations and charts"]),
    ]
    for key, title, marks, theory, practical, topics in units:
        unit = f"{course}:{key}"
        graph.add_node(unit, "unit", title, sources=src, marks=marks,
                       theory_periods=theory, practical_periods=practical)
        graph.relate(unit, "part_of", course)
        for index, topic in enumerate(topics, 1):
            topic_id = f"{unit}:t{index}"
            graph.add_node(topic_id, "topic", topic, sources=src)
            graph.relate(topic_id, "part_of", unit)
    outcomes = [
        "Describe computer system components, memory, storage and I/O devices",
        "Explain types of software, computer networks and multimedia",
        "Apply safe internet practices",
        "Create and edit documents, spreadsheets and presentations",
        "Perform basic data manipulation with spreadsheets",
        "Animate text and pictures with a presentation tool",
    ]
    for index, text in enumerate(outcomes, 1):
        outcome = f"{course}:lo{index}"
        graph.add_node(outcome, "outcome", text, sources=src, paraphrased=True)
        graph.relate(outcome, "part_of", course)
        graph.relate(course, "teaches", outcome)
    exercises = [
        ("theory", "Theory assessment, Units 1-3", 50, [f"{course}:u1", f"{course}:u2",
                                                        f"{course}:u3"]),
        ("lab-word", "Lab test: word processing", 10, [f"{course}:u4"]),
        ("lab-sheet", "Lab test: handling spreadsheets", 10, [f"{course}:u4"]),
        ("lab-slides", "Lab test: creating presentations", 10, [f"{course}:u4"]),
        ("report", "Report file: four documents per tool", 8, [course]),
        ("viva", "Viva voce based on the report file", 2, [course]),
        ("project", "Project using most concepts learnt", 10, [course]),
    ]
    for key, title, marks, assessed in exercises:
        exercise = f"{course}:ex-{key}"
        graph.add_node(exercise, "exercise", title, sources=src, marks=marks)
        graph.relate(exercise, "part_of", course)
        for target in assessed:
            graph.relate(target, "assessed_by", exercise)
    graph.set_coverage("syllabus:cbse-165-ix-2026-27", "source_verified")
    graph.set_coverage(course, "source_verified")


def _add_seed_corpora(graph: CurriculumGraph) -> None:
    for item in CURRICULUM:
        graph.add_node(f"school:{item.id}", "concept", item.title,
                       sources=[SCHOOL_SEED.source_id], text=item.explanation,
                       subject=item.subject, topic=item.topic, grades=" ".join(item.grades),
                       keywords=" ".join(item.keywords))
    by_title = {item.title.casefold(): f"he:{item.id}" for item in HIGHER_EDUCATION}
    for he_item in HIGHER_EDUCATION:
        graph.add_node(f"he:{he_item.id}", "concept", he_item.title,
                       sources=[HIGHER_ED_SEED.source_id], text=he_item.explanation,
                       subject=he_item.subject, topic=he_item.topic,
                       programmes=" ".join(he_item.programs),
                       keywords=" ".join(he_item.keywords), level=he_item.level)
    for he_item in HIGHER_EDUCATION:
        for prerequisite in he_item.prerequisites:
            target = by_title.get(prerequisite.casefold())
            if target is None:
                graph.unresolved_prerequisites.append((f"he:{he_item.id}", prerequisite))
            else:
                graph.relate(f"he:{he_item.id}", "prerequisite", target)
    for programme in PROGRAMS:
        graph.add_node(f"programme:{programme}", "programme", programme.upper(),
                       sources=[COURSE_MAP_SEED.source_id])
    for module in COURSE_MAP:
        course = f"course:{module.id}"
        graph.add_node(course, "course", module.title, sources=[COURSE_MAP_SEED.source_id],
                       subject=module.subject, semester=module.semester,
                       programme=module.program)
        graph.relate(course, "part_of", f"programme:{module.program}")
        for index, unit in enumerate(module.units, 1):
            graph.add_node(f"{course}:u{index}", "unit", unit,
                           sources=[COURSE_MAP_SEED.source_id])
            graph.relate(f"{course}:u{index}", "part_of", course)
        for index, outcome in enumerate(module.learning_outcomes, 1):
            graph.add_node(f"{course}:lo{index}", "outcome", outcome,
                           sources=[COURSE_MAP_SEED.source_id])
            graph.relate(f"{course}:lo{index}", "part_of", course)
            graph.relate(course, "teaches", f"{course}:lo{index}")
        for index, practical in enumerate(module.practicals, 1):
            graph.add_node(f"{course}:ex{index}", "exercise", practical,
                           sources=[COURSE_MAP_SEED.source_id])
            graph.relate(f"{course}:ex{index}", "part_of", course)
            graph.relate(course, "assessed_by", f"{course}:ex{index}")
        graph.set_coverage(course, "outline_only")


def build_default_graph() -> CurriculumGraph:
    graph = CurriculumGraph()
    for source in (CBSE_CA_IX_2026_27, *UNAVAILABLE, SCHOOL_SEED, HIGHER_ED_SEED,
                   COURSE_MAP_SEED):
        graph.add_source(source)
    _add_cbse_computer_applications_ix(graph)
    _add_seed_corpora(graph)
    return graph
