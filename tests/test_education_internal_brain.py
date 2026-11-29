from artificial_human.education import load_default_knowledge_base


def test_default_education_memory_loads_without_provider() -> None:
    brain = load_default_knowledge_base()
    assert brain.size >= 10


def test_bca_mca_comparison_is_answered_from_internal_memory() -> None:
    answer = load_default_knowledge_base().answer("What is the difference between BCA and MCA?")
    assert not answer.abstained
    assert answer.answered_from_internal_memory
    assert "undergraduate" in answer.answer.lower()
    assert "postgraduate" in answer.answer.lower()
    assert answer.knowledge_ids
    assert answer.sources


def test_database_question_retrieves_database_knowledge() -> None:
    answer = load_default_knowledge_base().answer("Explain DBMS and SQL in BCA")
    assert not answer.abstained
    assert any("database" in part.lower() for part in answer.answer.splitlines())


def test_unknown_question_abstains_instead_of_fabricating() -> None:
    answer = load_default_knowledge_base().answer("Explain ancient Roman pottery glazing")
    assert answer.abstained
    assert "don't have enough" in answer.answer
    assert not answer.knowledge_ids


def test_search_is_deterministic() -> None:
    brain = load_default_knowledge_base()
    first = brain.search("BCA data structures algorithms")
    second = brain.search("BCA data structures algorithms")
    assert [(entry.id, score) for entry, score in first] == [
        (entry.id, score) for entry, score in second
    ]
