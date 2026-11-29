import json

import httpx

from artificial_human.brain.providers.base import ChatMessage
from artificial_human.brain.providers.openai_compatible import (
    OpenAICompatibleProvider,
    ProviderSettings,
)


def test_remote_provider_requires_its_api_key(monkeypatch) -> None:
    monkeypatch.setenv(
        "ARTIFICIAL_HUMAN_LLM_BASE_URL", "https://api.groq.com/openai/v1"
    )
    monkeypatch.setenv("ARTIFICIAL_HUMAN_LLM_MODEL", "openai/gpt-oss-120b")
    monkeypatch.delenv("ARTIFICIAL_HUMAN_LLM_API_KEY", raising=False)

    settings = ProviderSettings.from_env()

    assert settings.configured is False
    status = settings.public_status()
    assert status["model"] == "openai/gpt-oss-120b"
    assert status["authentication_configured"] is False
    assert "api_key" not in status


def test_groq_gpt_oss_request_uses_reasoning_parameters_and_safe_output() -> None:
    captured: dict[str, object] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        captured["authorization"] = request.headers.get("Authorization")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-120b",
                "choices": [
                    {"message": {"role": "assistant", "content": "A considered answer."}}
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20},
            },
        )

    settings = ProviderSettings(
        base_url="https://api.groq.com/openai/v1",
        model="openai/gpt-oss-120b",
        api_key="test-secret",
        reasoning_effort="medium",
    )
    provider = OpenAICompatibleProvider(
        settings, transport=httpx.MockTransport(handle)
    )
    try:
        result = provider.generate(
            [ChatMessage(role="user", content="Think through this carefully.")],
            max_tokens=1200,
        )
    finally:
        provider.close()

    payload = captured["payload"]
    assert captured["authorization"] == "Bearer test-secret"
    assert payload["model"] == "openai/gpt-oss-120b"
    assert payload["max_completion_tokens"] == 1200
    assert payload["reasoning_effort"] == "medium"
    assert payload["include_reasoning"] is False
    assert "max_tokens" not in payload
    assert result.content == "A considered answer."
    assert result.prompt_tokens == 10
    assert result.completion_tokens == 20


def test_public_provider_settings_rejects_local_and_private_ssrf_targets(monkeypatch) -> None:
    import pytest
    from artificial_human.brain.providers.base import ProviderRequestError

    for url in (
        "http://api.example.com/v1",
        "https://localhost/v1",
        "https://127.0.0.1/v1",
        "https://169.254.169.254/latest",
        "https://[::1]/v1",
    ):
        with pytest.raises(ValueError):
            ProviderSettings(base_url=url, model="m", api_key="k", allow_private_network=False)

    monkeypatch.setattr(
        "artificial_human.brain.providers.openai_compatible.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(2, 1, 6, "", ("127.0.0.1", 443))],
    )
    provider = OpenAICompatibleProvider(
        ProviderSettings(
            base_url="https://rebind.example.com/v1",
            model="m",
            api_key="k",
            allow_private_network=False,
        )
    )
    try:
        with pytest.raises(ProviderRequestError, match="disallowed network address"):
            provider.generate([ChatMessage(role="user", content="hello")])
    finally:
        provider.close()


def test_provider_retries_once_on_429_and_raises_rate_limit_error(monkeypatch) -> None:
    import pytest
    from artificial_human.brain.providers.base import ProviderRateLimitError

    sleep_calls: list[float] = []
    monkeypatch.setattr("artificial_human.brain.providers.openai_compatible.time.sleep", sleep_calls.append)

    attempts = {"count": 0}

    def retry_then_succeed(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "1"})
        return httpx.Response(
            200,
            json={"model": "m", "choices": [{"message": {"role": "assistant", "content": "Recovered"}}]},
        )

    provider = OpenAICompatibleProvider(
        ProviderSettings(base_url="https://api.example.com/v1", model="m", api_key="k"),
        transport=httpx.MockTransport(retry_then_succeed),
    )
    try:
        result = provider.generate([ChatMessage(role="user", content="hi")])
    finally:
        provider.close()
    assert result.content == "Recovered"
    assert attempts["count"] == 2
    assert sleep_calls == [1.0]

    def always_limited(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "4"})

    limited_provider = OpenAICompatibleProvider(
        ProviderSettings(base_url="https://api.example.com/v1", model="m", api_key="k"),
        transport=httpx.MockTransport(always_limited),
    )
    try:
        with pytest.raises(ProviderRateLimitError, match="429") as exc_info:
            limited_provider.generate([ChatMessage(role="user", content="hi")])
        assert exc_info.value.retry_after_seconds == 4.0
    finally:
        limited_provider.close()
