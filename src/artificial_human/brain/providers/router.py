"""Task-specialized multi-LLM router and capability-guarded fallback chain."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from artificial_human.brain.providers.base import (
    ChatMessage,
    ChatProvider,
    Generation,
    ProviderRateLimitError,
    ProviderRequestError,
)
from artificial_human.brain.providers.registry import ModelCapabilities, capabilities_for_provider


@dataclass(frozen=True, slots=True)
class RegisteredProviderCandidate:
    """Candidate user-configured provider bound to its adapter and verified capabilities."""

    provider_id: str
    provider_kind: str
    model: str
    adapter: ChatProvider
    is_default: bool = False
    capabilities: ModelCapabilities | None = None

    def resolved_capabilities(self) -> ModelCapabilities:
        return self.capabilities or capabilities_for_provider(self.provider_kind, self.model)


def _matches_requirements(
    caps: ModelCapabilities,
    *,
    require_vision: bool = False,
    require_tools: bool = False,
    require_json: bool = False,
    require_embeddings: bool = False,
    require_reranking: bool = False,
) -> bool:
    if require_vision and not caps.supports_vision:
        return False
    if require_tools and not caps.supports_tools:
        return False
    if require_json and not caps.supports_json:
        return False
    if require_embeddings and not caps.supports_embeddings:
        return False
    if require_reranking and not caps.supports_reranking:
        return False
    return True


class TaskRouter:
    """Orders candidate user providers for a cognitive task category without violating capability constraints."""

    @staticmethod
    def rank_for_task(
        *,
        task_type: str,
        candidates: list[RegisteredProviderCandidate],
        require_vision: bool = False,
        require_tools: bool = False,
        require_json: bool = False,
        require_embeddings: bool = False,
        require_reranking: bool = False,
    ) -> list[RegisteredProviderCandidate]:
        task = task_type.strip().lower() or "general"
        eligible: list[tuple[int, RegisteredProviderCandidate]] = []
        for cand in candidates:
            caps = cand.resolved_capabilities()
            if not _matches_requirements(
                caps,
                require_vision=require_vision,
                require_tools=require_tools,
                require_json=require_json,
                require_embeddings=require_embeddings,
                require_reranking=require_reranking,
            ):
                continue
            score = 0
            if task in caps.task_affinities:
                score += 10 - caps.task_affinities.index(task)
            if cand.is_default:
                score += 2
            eligible.append((score, cand))
        eligible.sort(key=lambda item: (-item[0], item[1].provider_id))
        return [cand for _, cand in eligible]


class FallbackProviderChain:
    """Executes ordered capability-compatible providers cleanly, recording attempted failovers."""

    def __init__(self, candidates: list[RegisteredProviderCandidate]) -> None:
        self.candidates = candidates

    def generate_with_fallback(
        self,
        *,
        task_type: str,
        messages: list[ChatMessage],
        temperature: float = 0.2,
        max_tokens: int = 1200,
        require_vision: bool = False,
        require_tools: bool = False,
        require_json: bool = False,
    ) -> tuple[Generation, RegisteredProviderCandidate, list[dict[str, Any]]]:
        ordered = TaskRouter.rank_for_task(
            task_type=task_type,
            candidates=self.candidates,
            require_vision=require_vision,
            require_tools=require_tools,
            require_json=require_json,
        )
        if not ordered:
            raise ProviderRequestError(
                f"No connected AI provider satisfies required capabilities (task={task_type}, vision={require_vision})."
            )
        failures: list[dict[str, Any]] = []
        for cand in ordered:
            try:
                gen = cand.adapter.generate(messages, temperature=temperature, max_tokens=max_tokens)
                return gen, cand, failures
            except (ProviderRateLimitError, ProviderRequestError) as exc:
                failures.append({
                    "provider_id": cand.provider_id,
                    "provider_kind": cand.provider_kind,
                    "model": cand.model,
                    "error": str(exc),
                })
        raise ProviderRequestError(
            f"All {len(ordered)} capability-compatible provider(s) failed: {failures[-1]['error']}"
        )
