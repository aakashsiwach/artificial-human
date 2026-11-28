"""Compact original CBSE/NCERT-aligned starter knowledge for the artificial organism.

This is a seed corpus, not a complete copy of CBSE textbooks or an exhaustive syllabus.
Entries are short original explanations with grade bands and provenance metadata.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable


@dataclass(frozen=True, slots=True)
class KnowledgeItem:
    id: str
    title: str
    grades: tuple[str, ...]
    subject: str
    topic: str
    explanation: str
    keywords: tuple[str, ...]
    prerequisites: tuple[str, ...] = ()
    source_note: str = "Original summary; verify against the current CBSE/NCERT session syllabus."


GRADE_ORDER = (
    "pre-nursery", "nursery", "lkg", "ukg",
    *(f"class-{number}" for number in range(1, 13)),
)

CURRICULUM: tuple[KnowledgeItem, ...] = (
    KnowledgeItem("early-colours", "Colours and shapes", ("pre-nursery", "nursery", "lkg", "ukg"), "early-learning", "observation", "Recognise common colours and shapes. Sort objects by one visible feature and describe what is the same or different.", ("colour", "shape", "circle", "square", "triangle", "sorting")),
    KnowledgeItem("early-language", "Listening and speaking", ("pre-nursery", "nursery", "lkg", "ukg"), "language", "communication", "Listen to a short instruction, name familiar objects, ask simple questions and retell a small event in sequence.", ("words", "speaking", "listening", "story", "language")),
    KnowledgeItem("early-number", "Counting and quantity", ("nursery", "lkg", "ukg", "class-1"), "mathematics", "number-sense", "Count objects one by one. The last number word tells how many objects are in the group; compare more, fewer and equal groups.", ("counting", "numbers", "quantity", "more", "less", "equal")),
    KnowledgeItem("early-world", "Myself and my surroundings", ("pre-nursery", "nursery", "lkg", "ukg"), "environmental-awareness", "self-and-community", "Identify self, family, helpers, familiar places, plants, animals and everyday safety habits.", ("family", "community", "helpers", "plants", "animals", "safety")),
    KnowledgeItem("class-1-literacy", "Foundational reading and writing", ("class-1", "class-2"), "english", "literacy", "Connect spoken sounds with letters, read simple sentences with meaning, build vocabulary and write short connected ideas.", ("phonics", "reading", "writing", "letters", "sentences")),
    KnowledgeItem("class-1-maths", "Place value and operations", ("class-1", "class-2", "class-3"), "mathematics", "arithmetic", "A digit's place determines its value. Addition combines quantities; subtraction finds a difference or remaining amount. Multiplication is equal groups and division shares equally.", ("place value", "addition", "subtraction", "multiplication", "division", "arithmetic")),
    KnowledgeItem("class-2-measure", "Measurement and time", ("class-2", "class-3", "class-4"), "mathematics", "measurement", "Measure length, mass and capacity with suitable units. Read clocks and calendars; choose units that fit the size being measured.", ("length", "mass", "capacity", "time", "clock", "calendar", "units")),
    KnowledgeItem("class-3-fractions", "Fractions as equal parts", ("class-3", "class-4", "class-5"), "mathematics", "fractions", "A fraction describes equal parts of a whole. The denominator names the number of equal parts and the numerator counts selected parts.", ("fraction", "numerator", "denominator", "whole", "equal parts")),
    KnowledgeItem("class-3-plants", "Plant needs and life cycles", ("class-3", "class-4", "class-5"), "evs", "living-world", "Plants generally need light, water, air and suitable nutrients. Seeds can germinate and develop into plants; flowering plants may produce fruits and seeds.", ("plants", "photosynthesis", "seed", "germination", "life cycle")),
    KnowledgeItem("class-3-water", "Water and its responsible use", ("class-3", "class-4", "class-5"), "evs", "resources", "Water occurs in different places and states. The water cycle includes evaporation, condensation and precipitation; conserve clean freshwater.", ("water", "water cycle", "evaporation", "condensation", "precipitation", "conservation")),
    KnowledgeItem("class-4-decimals", "Decimals and equivalent fractions", ("class-4", "class-5", "class-6"), "mathematics", "number-systems", "Tenths and hundredths are place-value parts of one. Equivalent fractions name the same quantity; decimals can represent fractions with denominators such as 10 and 100.", ("decimal", "fraction", "tenths", "hundredths", "equivalent")),
    KnowledgeItem("class-5-ecosystems", "Habitats and food chains", ("class-5", "class-6", "class-7"), "science", "ecology", "A habitat provides organisms with resources and conditions. In a food chain, energy passes from producers to consumers; decomposers recycle nutrients.", ("habitat", "ecosystem", "food chain", "producer", "consumer", "decomposer")),
    KnowledgeItem("class-5-body", "Human body systems", ("class-5", "class-6", "class-7"), "science", "human-biology", "The digestive system processes food, the respiratory system exchanges gases, the circulatory system transports materials and the nervous system coordinates responses.", ("human body", "digestion", "respiration", "circulation", "nervous system")),
    KnowledgeItem("class-6-integers", "Integers and the number line", ("class-6", "class-7"), "mathematics", "number-systems", "Integers include positive numbers, negative numbers and zero. On a number line, values increase to the right; opposite integers are equally distant from zero.", ("integers", "negative", "positive", "zero", "number line")),
    KnowledgeItem("class-6-ratio", "Ratio and proportion", ("class-6", "class-7", "class-8"), "mathematics", "proportional-reasoning", "A ratio compares quantities by division. Equivalent ratios scale both terms by the same non-zero factor; a proportion states that two ratios are equal.", ("ratio", "proportion", "unitary method", "equivalent ratios")),
    KnowledgeItem("class-6-materials", "Materials and their properties", ("class-6", "class-7"), "science", "matter", "Materials can be grouped by observable properties such as solubility, hardness, transparency and conductivity. Choose a material according to the job it must do.", ("materials", "matter", "solubility", "conductivity", "properties")),
    KnowledgeItem("class-7-motion", "Motion, speed and time", ("class-7", "class-8", "class-9"), "science", "physics", "Speed is distance travelled per unit time: speed = distance / time. A distance-time graph represents how position changes as time passes.", ("motion", "speed", "distance", "time", "graph")),
    KnowledgeItem("class-7-heat", "Heat and temperature", ("class-7", "class-8"), "science", "physics", "Temperature measures how hot or cold something is. Heat is energy transferred because of a temperature difference; it can move by conduction, convection or radiation.", ("heat", "temperature", "conduction", "convection", "radiation")),
    KnowledgeItem("class-8-linear", "Linear equations", ("class-8", "class-9", "class-10"), "mathematics", "algebra", "An equation states that two expressions are equal. Apply the same valid operation to both sides to isolate the unknown while preserving equality.", ("equation", "algebra", "variable", "linear", "solve")),
    KnowledgeItem("class-8-force", "Force and pressure", ("class-8", "class-9"), "science", "physics", "A force is a push or pull that can change motion or shape. Pressure is force per unit area; for the same force, a smaller contact area produces greater pressure.", ("force", "pressure", "motion", "area", "newton")),
    KnowledgeItem("class-8-cell", "Cells as basic units of life", ("class-8", "class-9", "class-10"), "science", "biology", "Cells are the basic structural and functional units of living organisms. The cell membrane regulates exchange; cytoplasm hosts reactions and genetic material stores instructions.", ("cell", "membrane", "cytoplasm", "nucleus", "organelle")),
    KnowledgeItem("class-9-real-numbers", "Real numbers and polynomials", ("class-9", "class-10"), "mathematics", "algebra", "Real numbers include rational and irrational numbers. A polynomial is an algebraic expression with non-negative integer powers of its variable; its zeros make its value zero.", ("real numbers", "rational", "irrational", "polynomial", "zeros")),
    KnowledgeItem("class-9-motion-laws", "Newton's laws of motion", ("class-9", "class-11"), "physics", "mechanics", "An object maintains its state of rest or uniform straight-line motion unless acted on by a net external force. Net force equals mass times acceleration; forces occur in equal and opposite interaction pairs.", ("newton", "inertia", "force", "mass", "acceleration", "momentum")),
    KnowledgeItem("class-9-atoms", "Atoms, molecules and chemical change", ("class-9", "class-10"), "chemistry", "matter", "Atoms are units of elements and molecules contain bonded atoms. Chemical reactions rearrange atoms; in a closed system, total mass is conserved.", ("atom", "molecule", "element", "compound", "reaction", "conservation")),
    KnowledgeItem("class-9-democracy", "Democracy and constitutional government", ("class-9", "class-10", "class-11"), "social-science", "political-science", "Democracy gives people a meaningful role in choosing and holding rulers accountable. Constitutional government limits public power through law, rights and institutions.", ("democracy", "constitution", "rights", "elections", "government")),
    KnowledgeItem("class-10-quadratic", "Quadratic equations", ("class-10", "class-11"), "mathematics", "algebra", "A quadratic equation has the form ax² + bx + c = 0 with a non-zero. Its roots can be found by factorisation, completing the square or the quadratic formula.", ("quadratic", "roots", "factorisation", "discriminant", "algebra")),
    KnowledgeItem("class-10-trigonometry", "Trigonometric ratios", ("class-10", "class-11", "class-12"), "mathematics", "trigonometry", "For an acute angle in a right triangle, sine = opposite/hypotenuse, cosine = adjacent/hypotenuse and tangent = opposite/adjacent.", ("sine", "cosine", "tangent", "trigonometry", "right triangle")),
    KnowledgeItem("class-10-electricity", "Electric current and circuits", ("class-10", "class-12"), "science", "physics", "Electric current is charge flow per unit time. Ohm's law states V = IR for an ohmic conductor at constant physical conditions; series and parallel circuits distribute current and voltage differently.", ("electricity", "current", "voltage", "resistance", "ohm", "circuit")),
    KnowledgeItem("class-10-genetics", "Heredity and evolution", ("class-10", "class-12"), "science", "biology", "Genes are DNA segments that contribute to inherited traits. Variation arises through mutation and recombination; natural selection changes the frequency of heritable traits across generations.", ("heredity", "gene", "dna", "variation", "evolution", "natural selection")),
    KnowledgeItem("class-10-economics", "Development and economic sectors", ("class-10", "class-11", "class-12"), "social-science", "economics", "Development is multidimensional and can include income, health, education and sustainability. Primary, secondary and tertiary sectors describe different kinds of economic activity.", ("development", "economics", "primary", "secondary", "tertiary", "sustainability")),
    KnowledgeItem("class-11-functions", "Functions and limits", ("class-11", "class-12"), "mathematics", "calculus", "A function maps each allowed input to exactly one output. A limit describes the value a function approaches near an input, whether or not the function takes that value there.", ("function", "domain", "range", "limit", "calculus")),
    KnowledgeItem("class-11-kinematics", "Kinematics and vectors", ("class-11", "class-12"), "physics", "mechanics", "Displacement is a vector change in position; distance is scalar path length. For constant acceleration, v = u + at, s = ut + ½at² and v² = u² + 2as.", ("kinematics", "vector", "displacement", "velocity", "acceleration")),
    KnowledgeItem("class-11-bonding", "Chemical bonding", ("class-11", "class-12"), "chemistry", "chemical-bonding", "Atoms form chemical bonds through interactions involving valence electrons. Ionic bonding involves electrostatic attraction between ions; covalent bonding involves shared electron pairs.", ("bond", "ionic", "covalent", "valence", "electron")),
    KnowledgeItem("class-11-cell-biology", "Biomolecules and cell processes", ("class-11", "class-12"), "biology", "cell-biology", "Carbohydrates, lipids, proteins and nucleic acids have distinct biological roles. Enzymes are biological catalysts that lower activation energy without being consumed by the reaction.", ("biomolecules", "protein", "enzyme", "carbohydrate", "lipid", "nucleic acid")),
    KnowledgeItem("class-11-statistics", "Statistics and probability", ("class-11", "class-12"), "mathematics", "statistics", "Statistics summarises data using measures such as mean, median, mode and spread. Probability quantifies uncertainty on a scale from zero to one under a defined model.", ("statistics", "mean", "median", "mode", "probability", "variance")),
    KnowledgeItem("class-12-derivatives", "Differentiation and integration", ("class-12",), "mathematics", "calculus", "A derivative measures an instantaneous rate of change or tangent slope. A definite integral accumulates a quantity over an interval; differentiation and integration are linked by the fundamental theorem of calculus.", ("derivative", "differentiation", "integral", "integration", "rate of change")),
    KnowledgeItem("class-12-electromagnetism", "Electromagnetic induction", ("class-12",), "physics", "electromagnetism", "A changing magnetic flux through a circuit induces an electromotive force. Faraday's law gives its magnitude and Lenz's law sets the direction to oppose the change producing it.", ("magnetic flux", "induction", "faraday", "lenz", "electromotive force")),
    KnowledgeItem("class-12-organic", "Organic functional groups", ("class-12",), "chemistry", "organic-chemistry", "Functional groups are recurring atom arrangements that influence organic compounds' characteristic reactions. Naming and predicting reactions requires identifying the carbon skeleton and functional group.", ("organic", "functional group", "hydrocarbon", "alcohol", "aldehyde", "ketone")),
    KnowledgeItem("class-12-genetics", "Molecular genetics", ("class-12",), "biology", "genetics", "DNA stores hereditary information. Replication copies DNA; transcription produces RNA from a DNA template; translation uses messenger RNA to guide protein synthesis at ribosomes.", ("dna", "rna", "replication", "transcription", "translation", "protein synthesis")),
    KnowledgeItem("class-12-indian-polity", "Indian constitutional framework", ("class-12",), "political-science", "indian-polity", "The Constitution of India establishes institutions, distributes powers, protects fundamental rights and sets directive principles. Parliament legislates, the executive governs and courts interpret the law.", ("india", "constitution", "parliament", "fundamental rights", "judiciary")),
    KnowledgeItem("class-12-economics", "Macroeconomic indicators", ("class-12",), "economics", "macroeconomics", "GDP measures the market value of final goods and services produced within a country in a period. Inflation is a sustained rise in the general price level; unemployment measures people without work who are seeking and available for it.", ("gdp", "inflation", "unemployment", "macroeconomics", "national income")),
    KnowledgeItem("cross-grade-scientific-method", "Scientific method and evidence", tuple(f"class-{n}" for n in range(3, 13)), "science", "scientific-literacy", "Science builds and revises explanations using observations, testable questions, measurements, controlled comparisons and evidence. A correlation alone does not prove causation.", ("hypothesis", "experiment", "evidence", "observation", "variable", "causation")),
    KnowledgeItem("cross-grade-digital-literacy", "Digital and information literacy", tuple(f"class-{n}" for n in range(3, 13)), "computer-science", "digital-literacy", "A computer represents information as data and follows instructions called programs. Check the source, date, evidence and author of online claims; protect passwords and personal information.", ("computer", "algorithm", "data", "programming", "internet", "cyber safety")),
)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def search_knowledge(
    query: str,
    *,
    grade: str | None = None,
    subject: str | None = None,
    limit: int = 5,
    items: Iterable[KnowledgeItem] = CURRICULUM,
) -> list[KnowledgeItem]:
    """Retrieve concise curriculum knowledge by deterministic lexical relevance."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    query_tokens = _tokens(query)
    if not query_tokens:
        return []
    normalized_grade = grade.casefold().replace(" ", "-") if grade else None
    normalized_subject = subject.casefold() if subject else None
    ranked: list[tuple[float, str, KnowledgeItem]] = []
    for item in items:
        if normalized_grade and normalized_grade not in item.grades:
            continue
        if normalized_subject and normalized_subject not in item.subject.casefold():
            continue
        score = (
            4.0 * len(query_tokens & _tokens(item.title))
            + 3.0 * len(query_tokens & _tokens(" ".join(item.keywords)))
            + 2.0 * len(query_tokens & _tokens(item.topic))
            + len(query_tokens & _tokens(item.explanation))
        )
        if score:
            ranked.append((score, item.id, item))
    ranked.sort(key=lambda entry: (-entry[0], entry[1]))
    return [entry[2] for entry in ranked[:limit]]


def get_grade_catalog() -> dict[str, tuple[str, ...]]:
    """Return grade-to-subject coverage represented by this starter corpus."""
    catalog: dict[str, set[str]] = {grade: set() for grade in GRADE_ORDER}
    for item in CURRICULUM:
        for grade in item.grades:
            catalog.setdefault(grade, set()).add(item.subject)
    return {grade: tuple(sorted(subjects)) for grade, subjects in catalog.items()}
