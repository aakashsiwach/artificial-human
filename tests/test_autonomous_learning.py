from artificial_human.education.autonomous import Experience, SelfDirectedLearner


def test_learning_occurs_from_encountered_experience_not_curriculum_pack() -> None:
    brain = SelfDirectedLearner()
    result = brain.experience(Experience(
        id="e1", stimulus="rain clouds", action="observe", outcome="rain",
        source="camera_observation", occurred_at=1, expected_outcome="clear sky",
    ))
    assert result.retained
    assert result.prediction_error > 0
    assert result.novelty > 0
    assert brain.snapshot()["experiences"] == 1
    assert brain.snapshot()["learned_associations"] > 0


def test_repeated_experience_strengthens_internal_association() -> None:
    brain = SelfDirectedLearner()
    event = Experience(
        id="e1", stimulus="dark clouds", action="observe", outcome="rain",
        source="sensor", occurred_at=1, expected_outcome="rain",
    )
    brain.experience(event)
    first = brain.recall_associations("clouds")
    brain.experience(Experience(
        id="e2", stimulus="dark clouds", action="observe", outcome="rain",
        source="sensor", occurred_at=2, expected_outcome="rain",
    ))
    second = brain.recall_associations("clouds")
    assert second[0].observations == first[0].observations + 1
    assert second[0].strength >= first[0].strength


def test_surprise_and_novelty_generate_curiosity_questions() -> None:
    brain = SelfDirectedLearner()
    result = brain.experience(Experience(
        id="e1", stimulus="unfamiliar spectrometer", action="inspect",
        outcome="unexpected diffraction", source="observation", occurred_at=1,
        expected_outcome="no diffraction", confidence=0.4,
    ))
    assert result.curiosity_questions
    assert brain.curiosity_queue()


def test_unknown_is_not_fabricated_as_learned_fact() -> None:
    brain = SelfDirectedLearner()
    assert brain.recall_associations("quantum chromodynamics") == ()


def test_learning_is_bounded_and_resettable() -> None:
    brain = SelfDirectedLearner(capacity=2)
    for index in range(3):
        brain.experience(Experience(
            id=f"e{index}", stimulus=f"observation {index}", action="notice",
            outcome="event", source="test", occurred_at=index,
        ))
    assert brain.snapshot()["experiences"] == 2
    brain.reset()
    assert brain.snapshot()["experiences"] == 0


def test_association_memory_is_bounded():
    brain = SelfDirectedLearner(capacity=10, max_associations=3)
    brain.experience(Experience(
        id="e1", stimulus="alpha beta gamma delta", action="observe",
        outcome="epsilon", source="sensor", occurred_at=1,
    ))
    assert brain.snapshot()["learned_associations"] <= 3


def test_experience_term_limit_is_enforced():
    brain = SelfDirectedLearner(max_terms_per_experience=2)
    try:
        brain.experience(Experience(
            id="e1", stimulus="alpha beta gamma", action="observe",
            outcome="delta", source="sensor", occurred_at=1,
        ))
    except ValueError as exc:
        assert "too many distinct terms" in str(exc)
    else:
        raise AssertionError("oversized experience was accepted")
