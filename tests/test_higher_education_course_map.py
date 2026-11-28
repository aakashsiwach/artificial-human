"""Tests for degree-level curriculum maps and course sequencing."""
import pytest

from artificial_human.knowledge import COURSE_MAP, PROGRAMS, get_course_catalog, get_course_map


def test_all_programmes_have_course_level_coverage() -> None:
    catalog = get_course_catalog()
    assert set(catalog) == set(PROGRAMS)
    assert all(len(catalog[program]) >= 10 for program in PROGRAMS)
    assert len(COURSE_MAP) >= 60


@pytest.mark.parametrize(("program", "expected_semesters"), [
    ("bca", 6), ("mca", 4), ("btech-cse", 8), ("mtech-cse", 4),
])
def test_reference_course_maps_cover_expected_semesters(program: str, expected_semesters: int) -> None:
    courses = get_course_map(program)
    assert courses
    assert {course.semester for course in courses} == set(range(1, expected_semesters + 1))
    assert all(course.units and course.learning_outcomes for course in courses)


def test_course_map_supports_degree_aliases_and_semester_filter() -> None:
    assert get_course_map("B.Tech", semester=1)
    assert all(course.semester == 1 for course in get_course_map("mtech-cse", semester=1))


def test_course_map_rejects_unknown_programme_and_invalid_semester() -> None:
    with pytest.raises(ValueError, match="unknown programme"):
        get_course_map("bsc")
    with pytest.raises(ValueError, match="semester"):
        get_course_map("bca", semester=0)


def test_course_modules_have_unique_ids_and_valid_programmes() -> None:
    ids = [course.id for course in COURSE_MAP]
    assert len(ids) == len(set(ids))
    assert all(course.program in PROGRAMS for course in COURSE_MAP)
