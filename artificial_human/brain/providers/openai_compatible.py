from __future__ import annotations

import ipaddress
import math
import os
import socket
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

from artificial_human.brain.providers.base import (
    ChatMessage,
    Generation,
    ProviderNotConfiguredError,
    ProviderRateLimitError,
    ProviderRequestError,
)


_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "host.docker.internal"})

SUPPORTED_PROVIDER_KINDS = frozenset({
    "openai_compatible",
    "openai",
    "gemini",
    "anthropic",
    "bedrock",
    "groq",
    "openrouter",
    "mistral",
    "cohere",
    "together",
    "fireworks",
    "cerebras",
    "huggingface",
    "azure_foundry",
})

PROVIDER_DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "anthropic": "https://api.anthropic.com/v1",
    "bedrock": "https://bedrock-runtime.us-east-1.amazonaws.com",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "mistral": "https://api.mistral.ai/v1",
    "cohere": "https://api.cohere.com/v2",
    "together": "https://api.together.xyz/v1",
    "fireworks": "https://api.fireworks.ai/inference/v1",
    "cerebras": "https://api.cerebras.ai/v1",
    "huggingface": "https://router.huggingface.co/v1",
    "azure_foundry": "https://models.inference.ai.azure.com",
    "openai_compatible": "http://127.0.0.1:11434/v1",
}


def _is_disallowed_ip(host: str) -> bool:
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return not ip.is_global


def _is_disallowed_public_host(host: str) -> bool:
    normalized = host.strip().rstrip(".").casefold()
    if not normalized:
        return True
    if normalized in _LOCAL_HOSTS or normalized.endswith((".localhost", ".local", ".internal")):
        return True
    return _is_disallowed_ip(normalized)


@dataclass(frozen=True, slots=True)
class ProviderSettings:
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = ""
    api_key: str = ""
    timeout_seconds: float = 45.0
    max_output_tokens: int = 1200
    reasoning_effort: str = "medium"
    allow_private_network: bool = True
    provider_kind: str = "openai_compatible"

    def __post_init__(self) -> None:
        if self.provider_kind not in SUPPORTED_PROVIDER_KINDS:
            raise ValueError(f"Unsupported provider_kind: {self.provider_kind!r}")
        parsed = urlsplit(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("Provider base_url must be an absolute HTTP or HTTPS URL.")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Provider base_url cannot contain credentials, query, or fragment.")
        if parsed.scheme == "http" and parsed.hostname not in _LOCAL_HOSTS:
            raise ValueError("Remote reasoning providers must use HTTPS.")
        if not self.allow_private_network:
            if parsed.scheme != "https":
                raise ValueError("Public user providers must use HTTPS.")
            if _is_disallowed_public_host(parsed.hostname):
                raise ValueError("Provider host cannot point to a local or private network address.")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")
        if self.reasoning_effort not in {"low", "medium", "high"}:
            raise ValueError("reasoning_effort must be low, medium, or high")

    @classmethod
    def from_env(cls) -> ProviderSettings:
        provider_kind = os.getenv("ARTIFICIAL_HUMAN_LLM_PROVIDER", "openai_compatible").strip().lower() or "openai_compatible"
        if provider_kind not in SUPPORTED_PROVIDER_KINDS:
            provider_kind = "openai_compatible"
        default_url = PROVIDER_DEFAULT_BASE_URLS.get(provider_kind, "http://127.0.0.1:11434/v1")
        return cls(
            base_url=(
                os.getenv("ARTIFICIAL_HUMAN_LLM_BASE_URL", "").strip()
                or default_url
            ).rstrip("/"),
            model=os.getenv("ARTIFICIAL_HUMAN_LLM_MODEL", "").strip(),
            api_key=os.getenv("ARTIFICIAL_HUMAN_LLM_API_KEY", ""),
            timeout_seconds=float(
                os.getenv("ARTIFICIAL_HUMAN_LLM_TIMEOUT_SECONDS", "45")
            ),
            max_output_tokens=int(
                os.getenv("ARTIFICIAL_HUMAN_LLM_MAX_OUTPUT_TOKENS", "1200")
            ),
            reasoning_effort=os.getenv(
                "ARTIFICIAL_HUMAN_LLM_REASONING_EFFORT", "medium"
            ).strip().lower(),
            provider_kind=provider_kind,
        )

    @property
    def requires_api_key(self) -> bool:
        hostname = urlsplit(self.base_url).hostname
        return hostname not in {"localhost", "127.0.0.1", "::1", "host.docker.internal"}

    @property
    def configured(self) -> bool:
        return bool(
            self.base_url and self.model and (self.api_key or not self.requires_api_key)
        )

    def public_status(self) -> dict[str, object]:
        provider_label = (
            "openai-compatible"
            if self.provider_kind == "openai_compatible"
            else self.provider_kind
        )
        return {
            "provider": provider_label,
            "provider_kind": self.provider_kind,
            "configured": self.configured,
            "base_url": self.base_url,
            "model": self.model or None,
            "authentication_configured": bool(self.api_key),
            "timeout_seconds": self.timeout_seconds,
            "max_output_tokens": self.max_output_tokens,
        }


class OpenAICompatibleProvider:
    """Chat-completions adapter for OpenAI-compatible hosted or local endpoints."""

    def __init__(
        self,
        settings: ProviderSettings | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.settings = settings or ProviderSettings.from_env()
        self._uses_custom_transport = transport is not None
        self._client = httpx.Client(
            timeout=self.settings.timeout_seconds,
            transport=transport,
            follow_redirects=False,
        )

    def status(self) -> dict[str, object]:
        return self.settings.public_status()

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> Generation:
        if not self.settings.configured:
            raise ProviderNotConfiguredError(
                "No reasoning model is ready. Set ARTIFICIAL_HUMAN_LLM_MODEL and, for remote providers, ARTIFICIAL_HUMAN_LLM_API_KEY."
            )
        if not messages:
            raise ValueError("At least one chat message is required")
        if not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")

        output_limit = max_tokens or self.settings.max_output_tokens
        parsed_base = urlsplit(self.settings.base_url)
        provider_host = parsed_base.hostname
        if not self.settings.allow_private_network and not self._uses_custom_transport:
            if not provider_host or _is_disallowed_public_host(provider_host):
                raise ProviderRequestError("Provider host is not permitted.")
            try:
                infos = socket.getaddrinfo(
                    provider_host,
                    parsed_base.port or 443,
                    type=socket.SOCK_STREAM,
                )
            except OSError as error:
                raise ProviderRequestError("Could not resolve the configured reasoning provider.") from error
            if not infos or any(
                not isinstance(info[4][0], str)
                or not ipaddress.ip_address(info[4][0].split("%", 1)[0]).is_global
                for info in infos
            ):
                raise ProviderRequestError("Provider host resolved to a disallowed network address.")

        endpoint_url, headers, payload, wire_format = self._build_request(
            messages=messages,
            temperature=temperature,
            output_limit=output_limit,
            provider_host=provider_host,
        )

        def send_once() -> httpx.Response:
            try:
                return self._client.post(endpoint_url, headers=headers, json=payload)
            except httpx.TimeoutException as error:
                raise ProviderRequestError("The reasoning provider timed out.") from error
            except httpx.RequestError as error:
                raise ProviderRequestError("Could not reach the configured reasoning provider.") from error

        response = send_once()
        if response.status_code == 429:
            retry_after = self._parse_retry_after(response.headers.get("Retry-After"))
            time.sleep(min(max(retry_after or 0.75, 0.05), 2.5))
            response = send_once()
            if response.status_code == 429:
                retry_after = self._parse_retry_after(response.headers.get("Retry-After"))
                raise ProviderRateLimitError(
                    "The reasoning provider rate limit was reached (HTTP 429). Wait a few seconds and try again.",
                    retry_after_seconds=retry_after,
                )

        if response.is_error:
            raise ProviderRequestError(
                f"The reasoning provider returned HTTP {response.status_code}."
            )
        return self._parse_response(response, wire_format)

    def _build_request(
        self,
        *,
        messages: list[ChatMessage],
        temperature: float,
        output_limit: int,
        provider_host: str | None,
    ) -> tuple[str, dict[str, str], dict[str, object], str]:
        base = self.settings.base_url.rstrip("/")
        kind = self.settings.provider_kind
        headers: dict[str, str] = {"Content-Type": "application/json"}

        # Native Anthropic Messages API
        if kind == "anthropic" or (provider_host == "api.anthropic.com" and not base.endswith("/openai")):
            if self.settings.api_key:
                headers["x-api-key"] = self.settings.api_key
            headers["anthropic-version"] = "2023-06-01"
            system_parts = [item.content for item in messages if item.role == "system"]
            chat_messages = [
                {"role": "assistant" if item.role == "assistant" else "user", "content": item.content}
                for item in messages
                if item.role != "system"
            ] or [{"role": "user", "content": ""}]
            payload: dict[str, object] = {
                "model": self.settings.model,
                "max_tokens": output_limit,
                "temperature": min(1.0, temperature),
                "messages": chat_messages,
            }
            if system_parts:
                payload["system"] = "\n\n".join(system_parts)
            return f"{base}/messages", headers, payload, "anthropic"

        # Native Google Gemini generateContent API (unless using Gemini's /openai compatibility base)
        if (kind == "gemini" or provider_host == "generativelanguage.googleapis.com") and not base.endswith("/openai"):
            if self.settings.api_key:
                headers["x-goog-api-key"] = self.settings.api_key
            system_parts = [item.content for item in messages if item.role == "system"]
            contents = [
                {
                    "role": "model" if item.role == "assistant" else "user",
                    "parts": [{"text": item.content}],
                }
                for item in messages
                if item.role != "system"
            ] or [{"role": "user", "parts": [{"text": ""}]}]
            payload = {
                "contents": contents,
                "generationConfig": {
                    "temperature": temperature,
                    "maxOutputTokens": output_limit,
                },
            }
            if system_parts:
                payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
            model_path = self.settings.model.removeprefix("models/")
            return f"{base}/models/{model_path}:generateContent", headers, payload, "gemini"

        # Native Cohere v2 Chat API (unless using OpenAI compatibility endpoint)
        if (kind == "cohere" or provider_host == "api.cohere.com") and base.endswith("/v2"):
            if self.settings.api_key:
                headers["Authorization"] = f"Bearer {self.settings.api_key}"
            payload = {
                "model": self.settings.model,
                "messages": [{"role": item.role, "content": item.content} for item in messages],
                "temperature": temperature,
                "max_tokens": output_limit,
            }
            return f"{base}/chat", headers, payload, "cohere"

        # OpenAI / Mistral / Together / Groq / OpenRouter / Fireworks / Cerebras / HuggingFace / Ollama
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        payload = {
            "model": self.settings.model,
            "messages": [{"role": item.role, "content": item.content} for item in messages],
            "temperature": temperature,
        }
        if provider_host == "api.groq.com" and self.settings.model.startswith("openai/gpt-oss-"):
            # Groq documents max_completion_tokens and reasoning_effort for GPT-OSS.
            # Exclude raw reasoning from the API response; only the final answer is used.
            payload["max_completion_tokens"] = output_limit
            payload["reasoning_effort"] = self.settings.reasoning_effort
            payload["include_reasoning"] = False
        else:
            payload["max_tokens"] = output_limit
        return f"{base}/chat/completions", headers, payload, "openai"

    def _parse_response(self, response: httpx.Response, wire_format: str) -> Generation:
        try:
            result = response.json()
            if wire_format == "anthropic":
                blocks = result["content"]
                content = "".join(
                    block.get("text", "")
                    for block in blocks
                    if isinstance(block, dict) and block.get("type") == "text"
                )
                usage = result.get("usage") or {}
                prompt_tokens = usage.get("input_tokens")
                completion_tokens = usage.get("output_tokens")
                model_name = str(result.get("model") or self.settings.model)
            elif wire_format == "gemini":
                parts = result["candidates"][0]["content"]["parts"]
                content = "".join(
                    part.get("text", "")
                    for part in parts
                    if isinstance(part, dict)
                )
                usage = result.get("usageMetadata") or {}
                prompt_tokens = usage.get("promptTokenCount")
                completion_tokens = usage.get("candidatesTokenCount")
                model_name = str(result.get("modelVersion") or self.settings.model)
            elif wire_format == "cohere":
                content_blocks = (result.get("message") or {}).get("content") or []
                content = "".join(
                    block.get("text", "")
                    for block in content_blocks
                    if isinstance(block, dict)
                )
                tokens = (result.get("usage") or {}).get("tokens") or {}
                prompt_tokens = tokens.get("input_tokens")
                completion_tokens = tokens.get("output_tokens")
                model_name = str(self.settings.model)
            else:
                choice = result["choices"][0]
                content = choice["message"]["content"]
                usage = result.get("usage") or {}
                prompt_tokens = usage.get("prompt_tokens")
                completion_tokens = usage.get("completion_tokens")
                model_name = str(result.get("model") or self.settings.model)
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise ProviderRequestError(
                "The reasoning provider returned an invalid chat-completion response."
            ) from error
        if not isinstance(content, str) or not content.strip():
            raise ProviderRequestError("The reasoning provider returned an empty response.")
        return Generation(
            content=content.strip(),
            model=model_name,
            prompt_tokens=prompt_tokens if isinstance(prompt_tokens, int) else None,
            completion_tokens=(
                completion_tokens if isinstance(completion_tokens, int) else None
            ),
        )

    @staticmethod
    def _parse_retry_after(raw: str | None) -> float | None:
        if not raw:
            return None
        try:
            value = float(raw.strip())
        except ValueError:
            return None
        return value if math.isfinite(value) and value >= 0 else None

    def close(self) -> None:
        self._client.close()
