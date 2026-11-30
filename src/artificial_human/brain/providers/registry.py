"""Multi-LLM provider registry, capabilities catalog, connection tester, reranker & usage ledger."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

import httpx

from artificial_human.brain.providers.base import ChatMessage, ChatProvider, Generation
from artificial_human.brain.providers.bedrock import BedrockConverseProvider
from artificial_human.brain.providers.openai_compatible import (
    PROVIDER_DEFAULT_BASE_URLS,
    OpenAICompatibleProvider,
    ProviderSettings,
)


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    """Explicit capability & cost metadata used by TaskRouter and fallback guards."""

    supports_vision: bool = False
    supports_tools: bool = True
    supports_streaming: bool = True
    supports_json: bool = True
    supports_embeddings: bool = False
    supports_reranking: bool = False
    context_window: int = 128_000
    input_cost_per_1m_usd: float = 0.0
    output_cost_per_1m_usd: float = 0.0
    task_affinities: tuple[str, ...] = ("general",)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


PROVIDER_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "kind": "bedrock",
        "name": "Amazon Bedrock",
        "priority": 1,
        "base_url": PROVIDER_DEFAULT_BASE_URLS["bedrock"],
        "auth_type": "aws_sigv4_user_iam",
        "recommended_models": (
            "anthropic.claude-3-7-sonnet-20250219-v1:0",
            "amazon.nova-pro-v1:0",
            "amazon.nova-lite-v1:0",
            "meta.llama3-3-70b-instruct-v1:0",
        ),
        "capabilities": ModelCapabilities(
            supports_vision=True,
            supports_tools=True,
            supports_streaming=True,
            supports_json=True,
            context_window=200_000,
            input_cost_per_1m_usd=3.0,
            output_cost_per_1m_usd=15.0,
            task_affinities=("reasoning", "coding", "research", "vision", "general"),
        ).as_dict(),
    },
    {
        "kind": "gemini",
        "name": "Google Gemini API",
        "base_url": PROVIDER_DEFAULT_BASE_URLS["gemini"],
        "auth_type": "api_key",
        "recommended_models": ("gemini-2.5-flash", "gemini-2.5-pro"),
        "capabilities": ModelCapabilities(
            supports_vision=True,
            supports_tools=True,
            supports_streaming=True,
            supports_json=True,
            context_window=1_000_000,
            input_cost_per_1m_usd=0.15,
            output_cost_per_1m_usd=0.60,
            task_affinities=("general", "research", "vision", "reasoning"),
        ).as_dict(),
    },
    {
        "kind": "anthropic",
        "name": "Anthropic Claude",
        "base_url": PROVIDER_DEFAULT_BASE_URLS["anthropic"],
        "auth_type": "api_key",
        "recommended_models": ("claude-sonnet-4-5", "claude-3-7-sonnet-latest"),
        "capabilities": ModelCapabilities(
            supports_vision=True,
            supports_tools=True,
            supports_streaming=True,
            supports_json=True,
            context_window=200_000,
            input_cost_per_1m_usd=3.0,
            output_cost_per_1m_usd=15.0,
            task_affinities=("reasoning", "coding", "vision", "general"),
        ).as_dict(),
    },
    {
        "kind": "openai",
        "name": "OpenAI / ChatGPT",
        "base_url": PROVIDER_DEFAULT_BASE_URLS["openai"],
        "auth_type": "api_key",
        "recommended_models": ("gpt-4o-mini", "gpt-4.1", "o3-mini"),
        "capabilities": ModelCapabilities(
            supports_vision=True,
            supports_tools=True,
            supports_streaming=True,
            supports_json=True,
            supports_embeddings=True,
            context_window=128_000,
            input_cost_per_1m_usd=0.60,
            output_cost_per_1m_usd=2.40,
            task_affinities=("general", "reasoning", "coding", "vision"),
        ).as_dict(),
    },
    {
        "kind": "openrouter",
        "name": "OpenRouter",
        "base_url": PROVIDER_DEFAULT_BASE_URLS["openrouter"],
        "auth_type": "api_key",
        "recommended_models": ("meta-llama/llama-3.3-70b-instruct:free", "qwen/qwen-2.5-coder-32b-instruct"),
        "capabilities": ModelCapabilities(
            supports_vision=True,
            supports_tools=True,
            supports_streaming=True,
            supports_json=True,
            context_window=128_000,
            task_affinities=("general", "coding", "reasoning"),
        ).as_dict(),
    },
    {
        "kind": "groq",
        "name": "Groq",
        "base_url": PROVIDER_DEFAULT_BASE_URLS["groq"],
        "auth_type": "api_key",
        "recommended_models": ("openai/gpt-oss-120b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant"),
        "capabilities": ModelCapabilities(
            supports_vision=False,
            supports_tools=True,
            supports_streaming=True,
            supports_json=True,
            context_window=128_000,
            input_cost_per_1m_usd=0.05,
            output_cost_per_1m_usd=0.08,
            task_affinities=("classification", "general", "coding"),
        ).as_dict(),
    },
    {
        "kind": "mistral",
        "name": "Mistral AI",
        "base_url": PROVIDER_DEFAULT_BASE_URLS["mistral"],
        "auth_type": "api_key",
        "recommended_models": ("codestral-latest", "mistral-large-latest", "ministral-8b-latest"),
        "capabilities": ModelCapabilities(
            supports_vision=False,
            supports_tools=True,
            supports_streaming=True,
            supports_json=True,
            supports_embeddings=True,
            context_window=128_000,
            task_affinities=("coding", "reasoning", "general"),
        ).as_dict(),
    },
    {
        "kind": "cohere",
        "name": "Cohere",
        "base_url": PROVIDER_DEFAULT_BASE_URLS["cohere"],
        "auth_type": "api_key",
        "recommended_models": ("command-a-03-2025", "embed-v4.0", "rerank-v3.5"),
        "capabilities": ModelCapabilities(
            supports_vision=False,
            supports_tools=True,
            supports_streaming=True,
            supports_json=True,
            supports_embeddings=True,
            supports_reranking=True,
            context_window=256_000,
            task_affinities=("research", "embeddings", "reranking", "general"),
        ).as_dict(),
    },
    {
        "kind": "together",
        "name": "Together AI",
        "base_url": PROVIDER_DEFAULT_BASE_URLS["together"],
        "auth_type": "api_key",
        "recommended_models": ("Qwen/Qwen2.5-Coder-32B-Instruct", "meta-llama/Llama-3.3-70B-Instruct-Turbo"),
        "capabilities": ModelCapabilities(
            supports_vision=False,
            supports_tools=True,
            supports_streaming=True,
            supports_json=True,
            context_window=128_000,
            task_affinities=("coding", "reasoning", "general"),
        ).as_dict(),
    },
    {
        "kind": "openai_compatible",
        "name": "Ollama / Local OpenAI-Compatible",
        "base_url": PROVIDER_DEFAULT_BASE_URLS["openai_compatible"],
        "auth_type": "optional_local_key",
        "recommended_models": ("qwen2.5-coder:7b", "llama3.2", "deepseek-r1:8b"),
        "capabilities": ModelCapabilities(
            supports_vision=False,
            supports_tools=True,
            supports_streaming=True,
            supports_json=True,
            context_window=32_000,
            task_affinities=("general", "coding", "classification"),
        ).as_dict(),
    },
    {
        "kind": "azure_foundry",
        "name": "Azure AI Foundry",
        "base_url": PROVIDER_DEFAULT_BASE_URLS["azure_foundry"],
        "auth_type": "api_key",
        "recommended_models": ("gpt-4o", "DeepSeek-R1"),
        "capabilities": ModelCapabilities(supports_vision=True, task_affinities=("reasoning", "coding", "general")).as_dict(),
    },
    {
        "kind": "fireworks",
        "name": "Fireworks AI",
        "base_url": PROVIDER_DEFAULT_BASE_URLS["fireworks"],
        "auth_type": "api_key",
        "recommended_models": ("accounts/fireworks/models/llama-v3p3-70b-instruct",),
        "capabilities": ModelCapabilities(supports_vision=False, task_affinities=("coding", "general", "classification")).as_dict(),
    },
    {
        "kind": "cerebras",
        "name": "Cerebras",
        "base_url": PROVIDER_DEFAULT_BASE_URLS["cerebras"],
        "auth_type": "api_key",
        "recommended_models": ("llama-3.3-70b", "llama3.1-8b"),
        "capabilities": ModelCapabilities(supports_vision=False, task_affinities=("classification", "general")).as_dict(),
    },
    {
        "kind": "huggingface",
        "name": "Hugging Face Inference",
        "base_url": PROVIDER_DEFAULT_BASE_URLS["huggingface"],
        "auth_type": "api_key",
        "recommended_models": ("Qwen/Qwen2.5-72B-Instruct",),
        "capabilities": ModelCapabilities(supports_vision=False, task_affinities=("general", "coding")).as_dict(),
    },
)

_CAPABILITY_BY_KIND: dict[str, ModelCapabilities] = {
    str(entry["kind"]): ModelCapabilities(**entry["capabilities"])
    for entry in PROVIDER_CATALOG
}


def capabilities_for_provider(provider_kind: str, model: str = "") -> ModelCapabilities:
    """Resolve model capabilities, inferring vision/coding traits conservatively from model name."""
    base = _CAPABILITY_BY_KIND.get(provider_kind, ModelCapabilities())
    m = model.casefold()
    supports_vision = base.supports_vision
    if m and provider_kind in {"openrouter", "openai_compatible", "bedrock", "groq"}:
        if any(k in m for k in ("llama-3.1-8b", "gpt-oss", "ministral", "qwen-2.5-coder", "deepseek-r1")):
            supports_vision = False
        elif any(k in m for k in ("vision", "vl", "claude-3", "nova-pro", "nova-lite", "gemini", "gpt-4o", "gpt-4.1")):
            supports_vision = True
    return ModelCapabilities(
        supports_vision=supports_vision,
        supports_tools=base.supports_tools,
        supports_streaming=base.supports_streaming,
        supports_json=base.supports_json,
        supports_embeddings=base.supports_embeddings,
        supports_reranking=base.supports_reranking,
        context_window=base.context_window,
        input_cost_per_1m_usd=base.input_cost_per_1m_usd,
        output_cost_per_1m_usd=base.output_cost_per_1m_usd,
        task_affinities=base.task_affinities,
    )


class ProviderRegistry:
    """Factory instantiating uniform ChatProvider adapters from encrypted per-user credentials."""

    @staticmethod
    def catalog() -> tuple[dict[str, Any], ...]:
        return PROVIDER_CATALOG

    @staticmethod
    def build_provider(
        *,
        provider_kind: str,
        base_url: str,
        model: str,
        api_key: str,
        allow_private_network: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> BedrockConverseProvider | OpenAICompatibleProvider:
        kind = (provider_kind or "openai_compatible").strip().lower()
        if kind == "bedrock":
            return BedrockConverseProvider(
                model=model,
                api_key=api_key,
                base_url=base_url,
                transport=transport,
            )
        return OpenAICompatibleProvider(
            ProviderSettings(
                base_url=base_url,
                model=model,
                api_key=api_key,
                provider_kind=kind,
                allow_private_network=allow_private_network,
            ),
            transport=transport,
        )

    @staticmethod
    def test_connection(provider: ChatProvider) -> dict[str, Any]:
        """Run a tiny zero-risk ping prompt to verify user credentials & endpoint health."""
        try:
            gen = provider.generate(
                [ChatMessage(role="user", content="Reply with OK.")],
                temperature=0.0,
                max_tokens=16,
            )
            return {
                "ok": True,
                "model": gen.model,
                "prompt_tokens": gen.prompt_tokens,
                "completion_tokens": gen.completion_tokens,
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}


class ProviderUsageLedger:
    """Bounded per-user token, request count, and estimated USD cost ledger in RAM."""

    def __init__(self) -> None:
        self._records: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "requests": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "estimated_cost_usd": 0.0,
                "by_provider": {},
            }
        )

    def record(
        self,
        *,
        username: str,
        provider_kind: str,
        model: str,
        generation: Generation,
    ) -> dict[str, Any]:
        user_key = username.casefold()
        bucket = self._records[user_key]
        in_tok = generation.prompt_tokens or 0
        out_tok = generation.completion_tokens or 0
        caps = capabilities_for_provider(provider_kind, model)
        cost = (in_tok / 1_000_000.0) * caps.input_cost_per_1m_usd + (out_tok / 1_000_000.0) * caps.output_cost_per_1m_usd

        bucket["requests"] += 1
        bucket["prompt_tokens"] += in_tok
        bucket["completion_tokens"] += out_tok
        bucket["estimated_cost_usd"] = round(float(bucket["estimated_cost_usd"]) + cost, 6)
        prov_map = bucket["by_provider"].setdefault(
            provider_kind,
            {"requests": 0, "tokens": 0, "estimated_cost_usd": 0.0},
        )
        prov_map["requests"] += 1
        prov_map["tokens"] += in_tok + out_tok
        prov_map["estimated_cost_usd"] = round(float(prov_map["estimated_cost_usd"]) + cost, 6)
        return self.summary(username)

    def summary(self, username: str) -> dict[str, Any]:
        entry = self._records.get(username.casefold())
        if not entry:
            return {
                "requests": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "estimated_cost_usd": 0.0,
                "by_provider": {},
            }
        return {
            "requests": entry["requests"],
            "prompt_tokens": entry["prompt_tokens"],
            "completion_tokens": entry["completion_tokens"],
            "estimated_cost_usd": entry["estimated_cost_usd"],
            "by_provider": dict(entry["by_provider"]),
        }


def cohere_rerank(
    *,
    api_key: str,
    query: str,
    documents: list[str],
    model: str = "rerank-v3.5",
    top_n: int = 5,
    base_url: str = "https://api.cohere.com/v2",
    transport: httpx.BaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Call Cohere v2 Rerank API with user-supplied credentials."""
    if not api_key.strip() or not query.strip() or not documents:
        raise ValueError("api_key, query, and documents are required for Cohere rerank.")
    with httpx.Client(timeout=20.0, transport=transport, follow_redirects=False) as client:
        resp = client.post(
            f"{base_url.rstrip('/')}/rerank",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": model, "query": query, "documents": documents, "top_n": min(top_n, len(documents))},
        )
        if resp.is_error:
            raise RuntimeError(f"Cohere rerank error (HTTP {resp.status_code}).")
        return list(resp.json().get("results") or [])
