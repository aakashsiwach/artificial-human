from artificial_human.knowledge.profile_loader import changed_chunks, profile_chunks


def sample_profile():
    return {
        "schema_version": "1.0.0",
        "profile_id": "test-profile",
        "identity": {"display_name": "Aakash", "email_address": "private@example.com"},
        "education": [{"level": "MCA", "source": "resume"}],
        "employment": [{"role": "Engineer", "source": "Naukri"}],
        "skills": {"backend": ["Java", "Python"]},
        "projects": [{"name": "QA Scanner", "source": "Naukri"}],
        "certifications": [],
        "source_conflicts": [],
    }


def test_chunks_are_deterministic_and_source_attributed():
    first = profile_chunks(sample_profile())
    second = profile_chunks(sample_profile())
    assert [item.chunk_id for item in first] == [item.chunk_id for item in second]
    assert [item.content_hash for item in first] == [item.content_hash for item in second]
    assert next(item for item in first if item.category == "employment").source == "Naukri"


def test_sensitive_fields_are_removed_before_chunking():
    chunks = profile_chunks(sample_profile())
    assert "private@example.com" not in " ".join(item.content for item in chunks)


def test_incremental_hashes_skip_unchanged_chunks():
    profile = sample_profile()
    chunks = profile_chunks(profile)
    previous = {item.chunk_id: item.content_hash for item in chunks}
    assert changed_chunks(previous, chunks) == []
    profile["identity"] = {"display_name": "Aakash S."}
    delta = changed_chunks(previous, profile_chunks(profile))
    assert len(delta) == 1
    assert delta[0].category == "identity"
