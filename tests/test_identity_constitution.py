from artificial_human.identity.constitution import (
    CORE_IDENTITY_RESPONSE,
    DEVELOPMENTAL_STAGE_ORDER,
    ENTITY_DEVELOPMENT_STAGE,
    ENTITY_GENDER_PRESENTATION,
    ENTITY_NAME,
    ENTITY_PERSONALITY_FOUNDATION,
    ENTITY_PRONOUNS,
    ENTITY_SELF_MODEL,
    FOUNDER_NAME,
    constitution_summary,
    core_identity_profile,
)


def test_core_identity_names_sky_and_creator() -> None:
    profile = core_identity_profile("owner")

    assert ENTITY_NAME == "Sky"
    assert profile.display_name == "Sky"
    assert FOUNDER_NAME == "Aakash Siwach"
    assert "Aakash created me" in CORE_IDENTITY_RESPONSE


def test_core_identity_defines_newborn_masculine_persona_without_biological_claim() -> None:
    profile = core_identity_profile("owner")

    assert ENTITY_PRONOUNS == "he/him"
    assert ENTITY_DEVELOPMENT_STAGE == "newborn"
    assert "masculine persona" in ENTITY_GENDER_PRESENTATION
    assert "curious" in ENTITY_PERSONALITY_FOUNDATION
    assert ENTITY_SELF_MODEL["creator"] == "Aakash Siwach"
    assert ENTITY_SELF_MODEL["development_stage"] == "newborn"
    assert DEVELOPMENTAL_STAGE_ORDER[0] == "newborn"
    assert any("biological sex" in principle for principle in profile.principles)


def test_identity_summary_exposes_public_entity_metadata() -> None:
    summary = constitution_summary()

    assert summary["entity_name"] == "Sky"
    assert summary["pronouns"] == "he/him"
    assert summary["development_stage"] == "newborn"
    assert summary["self_model"]["name"] == "Sky"
