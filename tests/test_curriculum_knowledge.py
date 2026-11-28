"""Tests for the bundled curriculum knowledge starter corpus."""

import pytest

from artificial_human.knowledge import (
    CURRICULUM,
    GRADE_ORDER,
    get_grade_catalog,
    search_knowledge,
)


def test_curriculum_covers_preprimary_and_classes_one_to_twelve() -> None:
    assert GRADE_ORDER[:4] == ("pre-nursery", "nursery", "lkg", "ukg")
    assert GRADE_ORDER[-1] == "class-12"
    assert all(grade in get_grade_catalog() for grade in GRADE_ORDER)
    assert len(CURRICULUM) >= 50
    senior_subjects = {item.subject for item in CURRICULUM if "class-12" in item.grades}
    assert {"physics", "chemistry", "biology"} <= senior_subjects
    assert {"accountancy", "business-studies", "economics"} <= senior_subjects
    assert {"history", "geography", "political-science", "sociology", "psychology"} <= senior_subjects
    assert {"computer-science", "informatics-practices", "physical-education"} <= senior_subjects


def test_retrieval_finds_relevant_class_twelve_topic() -> None:
    results = search_knowledge("DNA transcription translation", grade="class-12")
    assert results
    assert results[0].id == "class-12-genetics"


def test_retrieval_can_filter_by_subject() -> None:
    results = search_knowledge("quadratic roots", subject="mathematics")
    assert results
    assert all(item.subject == "mathematics" for item in results)


def test_empty_query_returns_no_results() -> None:
    assert search_knowledge("   ") == []


def test_invalid_limit_is_rejected() -> None:
    with pytest.raises(ValueError, match="limit"):
        search_knowledge("fractions", limit=0)
