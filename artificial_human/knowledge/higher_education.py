"""Original common-core higher-education knowledge seed for Indian computing degrees.

This is a representative starter corpus, not a national or university-specific
semester syllabus. Program structures, eligibility, credits and electives vary.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from collections.abc import Iterable


@dataclass(frozen=True, slots=True)
class HigherEducationItem:
    id: str
    programs: tuple[str, ...]
    subject: str
    topic: str
    title: str
    explanation: str
    keywords: tuple[str, ...]
    prerequisites: tuple[str, ...] = ()
    level: str = "common-core"
    source_note: str = "Original explanatory summary; compare with the current institution syllabus."


# Program identifiers are deliberately explicit so that shared concepts can be
# retrieved for more than one degree without pretending the syllabi are equal.
PROGRAMS = ("bca", "mca", "btech-cse", "mtech-cse")

HIGHER_EDUCATION: tuple[HigherEducationItem, ...] = (
    HigherEducationItem("he-programming-fundamentals", ("bca", "mca", "btech-cse"), "programming", "fundamentals", "Programming fundamentals", "Programs express algorithms using variables, types, expressions, control flow, functions and modules. Correctness, readability, testing and complexity are core quality concerns.", ("programming", "variables", "data types", "loops", "functions", "control flow")),
    HigherEducationItem("he-c-programming", ("bca", "mca", "btech-cse"), "programming", "c-language", "C programming and memory", "C exposes low-level memory concepts through pointers, arrays, structures, stack and heap allocation, compilation and explicit resource management.", ("c", "pointers", "arrays", "malloc", "memory", "structures")),
    HigherEducationItem("he-oop", ("bca", "mca", "btech-cse"), "programming", "object-oriented", "Object-oriented programming", "Object-oriented design organises state and behaviour into objects. Encapsulation protects invariants; abstraction exposes essential operations; inheritance and polymorphism support controlled reuse and substitution.", ("oop", "class", "object", "inheritance", "polymorphism", "encapsulation"), ("programming fundamentals",)),
    HigherEducationItem("he-java", ("bca", "mca", "btech-cse"), "programming", "java", "Java programming", "Java combines a statically typed language, bytecode and a managed runtime. Classes, interfaces, exceptions, collections, generics, concurrency and JVM memory are important foundations.", ("java", "jvm", "collections", "generics", "exceptions", "threads")),
    HigherEducationItem("he-python", ("bca", "mca", "btech-cse"), "programming", "python", "Python programming", "Python is a dynamically typed, high-level language with objects, iterators, comprehensions, modules and exceptions. Its standard library supports scripting, data processing, networking and application development.", ("python", "iterators", "generators", "comprehensions", "modules")),
    HigherEducationItem("he-discrete-math", ("bca", "mca", "btech-cse", "mtech-cse"), "mathematics", "discrete", "Discrete mathematics", "Discrete mathematics supplies logic, sets, relations, functions, proof techniques, counting, recurrence relations, graphs and trees used throughout computer science.", ("discrete mathematics", "logic", "sets", "relations", "proof", "combinatorics", "graphs")),
    HigherEducationItem("he-linear-algebra", ("bca", "mca", "btech-cse", "mtech-cse"), "mathematics", "linear-algebra", "Linear algebra", "Vectors and matrices represent linear transformations and systems of equations. Rank, basis, eigenvalues, eigenvectors and matrix factorisation appear in graphics, optimisation and machine learning.", ("linear algebra", "vectors", "matrices", "eigenvalues", "eigenvectors", "rank")),
    HigherEducationItem("he-probability-statistics", ("bca", "mca", "btech-cse", "mtech-cse"), "mathematics", "probability-statistics", "Probability and statistics", "Probability models uncertainty using random variables and distributions. Statistics estimates and tests claims from samples using descriptive measures, confidence intervals and hypothesis tests.", ("probability", "statistics", "random variables", "distribution", "bayes", "hypothesis testing")),
    HigherEducationItem("he-calculus", ("bca", "btech-cse", "mtech-cse"), "mathematics", "calculus", "Calculus and optimisation", "Differentiation measures local change and integration accumulates quantities. Partial derivatives, gradients and constrained optimisation underpin engineering models and machine learning.", ("calculus", "derivative", "integral", "gradient", "optimisation")),
    HigherEducationItem("he-data-structures", ("bca", "mca", "btech-cse", "mtech-cse"), "computer-science", "data-structures", "Data structures", "Arrays, linked lists, stacks, queues, hash tables, trees, heaps and graphs organise data for different operation costs. Choose structures by access patterns, update patterns and memory constraints.", ("data structures", "array", "linked list", "stack", "queue", "tree", "heap", "hash table", "graph")),
    HigherEducationItem("he-algorithms", ("bca", "mca", "btech-cse", "mtech-cse"), "computer-science", "algorithms", "Design and analysis of algorithms", "Algorithm analysis studies time and space growth using asymptotic notation. Core techniques include divide and conquer, greedy choice, dynamic programming, backtracking, graph search and reduction.", ("algorithms", "big o", "complexity", "sorting", "searching", "dynamic programming", "greedy")),
    HigherEducationItem("he-dbms", ("bca", "mca", "btech-cse"), "computer-science", "databases", "Database management systems", "A DBMS stores and queries structured data. Relational design uses keys, constraints and normalisation; SQL expresses queries; transactions and concurrency control protect consistency.", ("dbms", "database", "sql", "normalisation", "transactions", "acid", "indexes")),
    HigherEducationItem("he-advanced-db", ("mca", "mtech-cse"), "computer-science", "advanced-databases", "Advanced database systems", "Advanced database study covers query planning, indexing, concurrency control, recovery, distributed data, replication, consistency models and analytical workloads.", ("query optimisation", "indexing", "replication", "distributed database", "consistency", "recovery")),
    HigherEducationItem("he-operating-systems", ("bca", "mca", "btech-cse", "mtech-cse"), "systems", "operating-systems", "Operating systems", "An operating system manages processes, threads, scheduling, synchronisation, memory, virtual memory, files and devices. Deadlocks and isolation illustrate resource coordination problems.", ("operating systems", "process", "thread", "scheduling", "deadlock", "virtual memory", "file system")),
    HigherEducationItem("he-computer-architecture", ("bca", "mca", "btech-cse", "mtech-cse"), "systems", "architecture", "Computer organisation and architecture", "Computer architecture explains instruction sets, datapaths, control, arithmetic, pipelining, caches, memory hierarchy, interrupts and input/output organisation.", ("computer architecture", "cpu", "instruction set", "pipeline", "cache", "memory hierarchy")),
    HigherEducationItem("he-digital-logic", ("bca", "btech-cse"), "systems", "digital-logic", "Digital logic design", "Digital systems represent values with binary signals. Boolean algebra, logic gates, combinational circuits, flip-flops, counters and finite-state machines form the basis of digital hardware.", ("digital logic", "boolean algebra", "logic gates", "flip flop", "finite state machine")),
    HigherEducationItem("he-computer-networks", ("bca", "mca", "btech-cse", "mtech-cse"), "systems", "networking", "Computer networks", "Networking studies layered communication, Ethernet, IP addressing, routing, TCP, UDP, DNS, HTTP, congestion control and network security.", ("computer networks", "tcp", "udp", "ip", "routing", "dns", "http", "osi")),
    HigherEducationItem("he-software-engineering", ("bca", "mca", "btech-cse"), "software-engineering", "lifecycle", "Software engineering", "Software engineering applies requirements analysis, architecture, design, implementation, testing, deployment and maintenance practices to build reliable systems with teams.", ("software engineering", "sdlc", "requirements", "design", "testing", "maintenance", "agile")),
    HigherEducationItem("he-web-development", ("bca", "mca", "btech-cse"), "software-engineering", "web", "Web technologies", "Web applications combine browser technologies, HTTP, APIs, server-side logic, databases, accessibility and security. Stateless requests, sessions, caching and validation shape robust applications.", ("html", "css", "javascript", "http", "rest", "web development", "api")),
    HigherEducationItem("he-testing", ("bca", "mca", "btech-cse"), "software-engineering", "testing", "Software testing and quality assurance", "Testing checks software against expected behaviour at unit, integration, system and acceptance levels. Test design, automation, coverage, regression and defect triage support quality.", ("testing", "unit test", "integration", "regression", "automation", "quality assurance")),
    HigherEducationItem("he-theory-computation", ("btech-cse", "mca", "mtech-cse"), "computer-science", "theory", "Theory of computation", "Automata and formal languages model computation. Regular languages, context-free grammars, finite automata, pushdown automata, Turing machines and decidability describe computational power and limits.", ("automata", "formal languages", "regular expression", "context free grammar", "turing machine", "decidability")),
    HigherEducationItem("he-compiler-design", ("btech-cse", "mca", "mtech-cse"), "systems", "compilers", "Compiler design", "A compiler transforms source programs through lexical analysis, parsing, semantic analysis, intermediate representation, optimisation and code generation.", ("compiler", "lexer", "parser", "semantic analysis", "intermediate representation", "code generation")),
    HigherEducationItem("he-computer-security", ("bca", "mca", "btech-cse", "mtech-cse"), "security", "cybersecurity", "Computer security and cryptography", "Security protects confidentiality, integrity and availability. Threat modelling, authentication, authorisation, cryptographic primitives, secure protocols and vulnerability management reduce risk.", ("cybersecurity", "cryptography", "encryption", "authentication", "authorisation", "confidentiality", "integrity")),
    HigherEducationItem("he-ai", ("bca", "mca", "btech-cse", "mtech-cse"), "artificial-intelligence", "ai-foundations", "Artificial intelligence", "AI studies systems that perceive, reason, search, plan or learn. Search, knowledge representation, inference, constraint solving and decision-making are foundational approaches.", ("artificial intelligence", "search", "planning", "knowledge representation", "reasoning", "agents")),
    HigherEducationItem("he-machine-learning", ("bca", "mca", "btech-cse", "mtech-cse"), "artificial-intelligence", "machine-learning", "Machine learning", "Machine learning fits models to data for prediction or decision support. Supervised, unsupervised and reinforcement learning require suitable objectives, validation, regularisation and careful evaluation.", ("machine learning", "supervised", "unsupervised", "reinforcement learning", "training", "validation", "overfitting")),
    HigherEducationItem("he-deep-learning", ("mca", "btech-cse", "mtech-cse"), "artificial-intelligence", "deep-learning", "Deep learning and neural networks", "Neural networks compose parameterised layers trained by gradient-based optimisation. Backpropagation computes gradients; architectures include convolutional, recurrent and transformer models.", ("deep learning", "neural network", "backpropagation", "gradient descent", "cnn", "rnn", "transformer")),
    HigherEducationItem("he-data-science", ("bca", "mca", "btech-cse", "mtech-cse"), "data-science", "analytics", "Data science and analytics", "Data science combines data acquisition, cleaning, exploration, statistical modelling, visualisation and communication. Reproducibility, leakage prevention and privacy are essential.", ("data science", "data cleaning", "visualisation", "analytics", "feature engineering", "data leakage")),
    HigherEducationItem("he-distributed-systems", ("mca", "btech-cse", "mtech-cse"), "systems", "distributed", "Distributed systems", "Distributed systems coordinate independent computers over networks. Key topics include partial failure, clocks, consensus, replication, partitioning, fault tolerance and consistency trade-offs.", ("distributed systems", "consensus", "replication", "fault tolerance", "consistency", "partitioning")),
    HigherEducationItem("he-cloud-computing", ("bca", "mca", "btech-cse", "mtech-cse"), "systems", "cloud", "Cloud computing and virtualisation", "Cloud computing provides on-demand compute, storage and managed services. Virtual machines, containers, orchestration, elasticity, observability, identity and shared-responsibility security are core ideas.", ("cloud", "virtualisation", "containers", "kubernetes", "scalability", "observability")),
    HigherEducationItem("he-mobile", ("bca", "mca", "btech-cse"), "software-engineering", "mobile", "Mobile application development", "Mobile development addresses lifecycle, UI, navigation, local persistence, permissions, networking, platform APIs, accessibility, testing and release management.", ("android", "ios", "mobile", "application development", "permissions", "lifecycle")),
    HigherEducationItem("he-human-computer", ("bca", "mca", "btech-cse"), "software-engineering", "hci", "Human-computer interaction", "HCI studies how people interact with technology. User research, task analysis, prototyping, usability testing, accessibility and iterative design improve the fit between systems and users.", ("hci", "ux", "ui", "usability", "accessibility", "prototyping")),
    HigherEducationItem("he-research-methods", ("mca", "mtech-cse"), "research", "methodology", "Research methodology", "Research begins with a focused question and a review of prior work, then selects a defensible method, gathers evidence, analyses results and reports limitations ethically and reproducibly.", ("research methodology", "literature review", "hypothesis", "method", "citation", "reproducibility")),
    HigherEducationItem("he-advanced-algorithms", ("mtech-cse",), "computer-science", "advanced-algorithms", "Advanced algorithms and complexity", "Advanced algorithmics studies rigorous correctness and complexity, approximation, randomisation, graph optimisation, parameterised methods and lower-bound reasoning.", ("advanced algorithms", "approximation", "randomised algorithms", "graph algorithms", "complexity theory"), level="advanced"),
    HigherEducationItem("he-advanced-systems", ("mtech-cse",), "systems", "advanced-systems", "Advanced systems and performance", "Advanced systems study parallel architectures, concurrency, memory models, distributed storage, performance profiling, reliability and workload-aware optimisation.", ("parallel computing", "concurrency", "memory model", "performance", "high performance computing"), level="advanced"),
    HigherEducationItem("he-advanced-ml", ("mtech-cse",), "artificial-intelligence", "advanced-ml", "Advanced machine learning", "Advanced ML explores statistical learning theory, representation learning, optimisation, probabilistic modelling, generative models, responsible evaluation and deployment under distribution shift.", ("statistical learning", "representation learning", "generative models", "optimisation", "distribution shift"), level="advanced"),
    HigherEducationItem("he-nlp", ("mca", "btech-cse", "mtech-cse"), "artificial-intelligence", "nlp", "Natural language processing", "NLP processes human language using tokenisation, linguistic representations, language models, sequence learning, information extraction, evaluation and safeguards for bias and privacy.", ("nlp", "tokenisation", "language models", "embeddings", "information extraction")),
    HigherEducationItem("he-computer-vision", ("btech-cse", "mtech-cse"), "artificial-intelligence", "computer-vision", "Computer vision", "Computer vision derives information from images and video. Image formation, filtering, feature extraction, classification, detection, segmentation and evaluation are common foundations.", ("computer vision", "image processing", "classification", "object detection", "segmentation")),
    HigherEducationItem("he-iot-embedded", ("bca", "btech-cse", "mtech-cse"), "systems", "iot-embedded", "IoT and embedded systems", "Embedded systems combine processors, sensors, actuators, firmware and communication. Real-time constraints, power, reliability, device security and edge processing shape design.", ("iot", "embedded systems", "microcontroller", "sensors", "actuators", "real time")),
    HigherEducationItem("he-project-practice", ("bca", "mca", "btech-cse", "mtech-cse"), "professional-practice", "project", "Capstone project and engineering practice", "A capstone project turns a scoped problem into a documented artefact through requirements, milestones, design decisions, implementation, testing, demonstration and reflection. Research projects additionally require methods and defensible evaluation.", ("capstone", "project", "internship", "documentation", "presentation", "evaluation")),
)


def _tokens(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", value.casefold()))


def search_higher_education(
    query: str,
    *,
    program: str | None = None,
    subject: str | None = None,
    level: str | None = None,
    limit: int = 8,
    items: Iterable[HigherEducationItem] = HIGHER_EDUCATION,
) -> list[HigherEducationItem]:
    """Search the higher-education seed with optional degree and domain filters."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    query_tokens = _tokens(query)
    if not query_tokens:
        return []
    normalized_program = program.casefold().replace(" ", "-") if program else None
    normalized_subject = subject.casefold() if subject else None
    normalized_level = level.casefold() if level else None
    ranked: list[tuple[float, str, HigherEducationItem]] = []
    for item in items:
        if normalized_program and normalized_program not in item.programs:
            continue
        if normalized_subject and normalized_subject not in item.subject.casefold():
            continue
        if normalized_level and normalized_level != item.level.casefold():
            continue
        score = (
            4.0 * len(query_tokens & _tokens(item.title))
            + 3.0 * len(query_tokens & _tokens(" ".join(item.keywords)))
            + 2.0 * len(query_tokens & _tokens(item.topic))
            + len(query_tokens & _tokens(item.explanation))
        )
        if score:
            ranked.append((score, item.id, item))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    return [row[2] for row in ranked[:limit]]


def get_program_catalog() -> dict[str, tuple[str, ...]]:
    """Return represented subject domains for each degree programme."""
    catalog: dict[str, set[str]] = {program: set() for program in PROGRAMS}
    for item in HIGHER_EDUCATION:
        for program in item.programs:
            catalog.setdefault(program, set()).add(item.subject)
    return {program: tuple(sorted(subjects)) for program, subjects in catalog.items()}
