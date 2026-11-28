"""Tests for higher-education curriculum retrieval."""
import pytest

from artificial_human.knowledge import (
    HIGHER_EDUCATION,
    PROGRAMS,
    get_program_catalog,
    search_higher_education,
)


def test_all_four_degree_programmes_have_subject_coverage() -> None:
    catalog = get_program_catalog()
    assert set(catalog) == set(PROGRAMS)
    assert all(catalog[program] for program in PROGRAMS)
    assert len(HIGHER_EDUCATION) >= 30


@pytest.mark.parametrize("program", PROGRAMS)
def test_degree_filter_returns_only_matching_programme(program: str) -> None:
    results = search_higher_education("data structures algorithms", program=program)
    assert results
    assert all(program in item.programs for item in results)


def test_mtech_advanced_topics_are_separated_from_undergraduate_core() -> None:
    results = search_higher_education("approximation algorithms complexity", program="mtech-cse")
    assert results
    assert results[0].id == "he-advanced-algorithms"
    assert results[0].level == "advanced"


def test_mtech_advanced_topics_can_be_filtered_by_level() -> None:
    results = search_higher_education("parallel systems performance", program="mtech-cse", level="advanced")
    assert results
    assert all(item.level == "advanced" for item in results)


def test_mca_retrieves_research_methodology() -> None:
    results = search_higher_education("literature review reproducibility", program="mca")
    assert results
    assert results[0].id == "he-research-methods"


def test_subject_filter_and_empty_query() -> None:
    results = search_higher_education("neural networks", subject="artificial-intelligence")
    assert results
    assert all(item.subject == "artificial-intelligence" for item in results)
    assert search_higher_education("   ") == []


def test_invalid_limit_is_rejected() -> None:
    with pytest.raises(ValueError, match="limit"):
        search_higher_education("database", limit=0)
