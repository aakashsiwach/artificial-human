from artificial_human.brain.context import ConversationContextSessions, estimate_tokens


def test_context_compacts_old_turns_and_keeps_recent_exchanges() -> None:
    contexts = ConversationContextSessions(max_recent_turns=4, checkpoint_token_limit=500)
    for index in range(5):
        contexts.record_exchange("owner", "session", f"question {index}", f"answer {index}")
    snapshot = contexts.restore("owner", "session")
    assert len(snapshot["turns"]) == 4
    assert snapshot["compactions"] == 6
    assert "QUESTION 0" in snapshot["checkpoint"]
    assert "ANSWER 0" in snapshot["checkpoint"]
    assert snapshot["turns"][-2]["content"] == "question 4"
    assert estimate_tokens(snapshot["checkpoint"]) <= 500


def test_prompt_context_respects_available_token_budget() -> None:
    contexts = ConversationContextSessions(max_recent_turns=20, checkpoint_token_limit=500)
    for index in range(8):
        contexts.record_exchange("owner", "session", f"question {index} " + "x" * 80,
                                 f"answer {index} " + "y" * 80)
    rendered, metrics = contexts.prompt_context("owner", "session", max_tokens=100)
    assert metrics["estimated_tokens"] <= 100
    assert metrics["turn_count"] > 0
    assert "RECENT CONVERSATION TURNS" in rendered


def test_context_is_owner_scoped_and_clear_removes_checkpoint_and_turns() -> None:
    contexts = ConversationContextSessions()
    contexts.record_exchange("owner-a", "same-id", "private question", "private answer")
    other = contexts.restore("owner-b", "same-id")
    assert other["session_found"] is False
    assert other["turns"] == []
    assert contexts.clear("owner-a", "same-id") is True
    assert contexts.restore("owner-a", "same-id")["session_found"] is False


def test_session_capacity_is_lru_bounded() -> None:
    contexts = ConversationContextSessions(max_sessions=2)
    contexts.record_exchange("owner", "one", "q1", "a1")
    contexts.record_exchange("owner", "two", "q2", "a2")
    contexts.restore("owner", "one")
    contexts.record_exchange("owner", "three", "q3", "a3")
    assert contexts.restore("owner", "one")["session_found"] is True
    assert contexts.restore("owner", "two")["session_found"] is False
    assert contexts.snapshot()["session_count"] == 2
