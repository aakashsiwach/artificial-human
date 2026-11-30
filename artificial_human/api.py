from __future__ import annotations

from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from datetime import datetime
import difflib
import hashlib
import hmac
import json
import logging
import math
import os
import re
from pathlib import Path
from time import monotonic, perf_counter
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from artificial_human.accounts import AccountError, AccountStore
from artificial_human.auth import (
    CHALLENGE_COOKIE,
    PASSKEY_COOKIE,
    SESSION_COOKIE,
    AuthenticationConfigurationError,
    InvalidSignedValue,
    LoginRateLimiter,
    create_challenge_token,
    create_credential_token,
    create_session_token,
    export_passkey_public_record,
    get_signing_secret,
    load_passkey_public_record,
    read_challenge_token,
    read_credential_token,
    read_session_token,
    verify_password,
)
from artificial_human.brain.evaluation import evaluate_text_similarity
from artificial_human.brain.providers.openai_compatible import OpenAICompatibleProvider, ProviderSettings
from artificial_human.brain.providers.registry import ProviderRegistry, ProviderUsageLedger
from artificial_human.workspace import TenantWorkspaceManager
from artificial_human.brain.providers.base import (
    ProviderNotConfiguredError,
    ProviderRateLimitError,
    ProviderRequestError,
)
from artificial_human.brain.service import BrainMode
from artificial_human.autonomy.repo_awareness import (
    build_account_chat_context,
    build_capability_registry,
    inspect_live_repository,
    prepare_controlled_self_development,
)
from artificial_human.cognition.curiosity import SocialDialoguePolicy
from artificial_human.cognition.schema_extraction import SchemaProposal
from artificial_human.core.models import MemoryKind
from artificial_human.integrations.github_user import (
    UserGitHubClient,
    UserGitHubPermissions,
    build_github_app_install_url,
    build_github_oauth_authorize_url,
    exchange_github_oauth_code,
    poll_github_device_token,
    request_github_device_code,
)
from artificial_human.memory.personal_identity import (
    PersonalMemoryCategory,
    redact_sensitive_secrets,
)
from artificial_human.learning.study_pipeline import (
    detect_study_intent,
    ingest_study_material,
)
from artificial_human.neural.knowledge import NeuralDomainGroup
from artificial_human.development.learning_pr import GitHubPullRequestPublisher
from artificial_human.development.measured_improvement import build_noise_floor_proposal
from artificial_human.development.self_development import (
    EvaluationGap,
    ProposalSourceSnippet,
    SafeSelfDevelopment,
)
from artificial_human.identity.constitution import (
    ENTITY_SELF_MODEL,
    FOUNDER_NAME,
    OWNER_PASSKEY_CREDENTIAL,
    constitution_summary,
)
from artificial_human.identity.profile import IdentityProfile
from artificial_human.knowledge.profile_ingestion import assimilate_profile
from artificial_human.knowledge.research_ingestion import assimilate_research
from artificial_human.memory.index import IndexOutcome
from artificial_human.memory.repository import (
    ConsentRequiredError,
    MemoryNotFoundError,
    MemoryRecord,
)
from artificial_human.memory.records import memory_record_to_dict
from artificial_human.memory.search import SearchFilters
from artificial_human.memory.temporal import TimeRange, parse_timestamp
from artificial_human.organism import ArtificialOrganism
from artificial_human.neural.organism_loop import Modality, SensoryEvent


class ConsentRequest(BaseModel):
    purpose: str = "personal_memory"


class ProfileAssimilationRequest(BaseModel):
    consent_id: str = Field(min_length=1, max_length=200)
    model_config = {"extra": "forbid"}


class IdentityEnrollmentRequest(BaseModel):
    display_name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2_000)
    asserted_identity: bool
    consent_confirmed: bool
    model_config = {"extra": "forbid"}

    @field_validator("display_name")
    @classmethod
    def require_nonblank_display_name(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("display_name must contain non-whitespace text")
        return normalized


class MemoryRequest(BaseModel):
    kind: MemoryKind
    content: str = Field(min_length=1, max_length=20_000)
    source: str = Field(min_length=1, max_length=500)
    consent_id: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    occurred_at: str | None = Field(
        default=None, description="When the event happened (ISO-8601 with offset)"
    )
    valid_from: str | None = Field(default=None, description="When the fact became true")
    valid_to: str | None = Field(default=None, description="When the fact stopped being true")
    fact_key: str | None = Field(
        default=None, max_length=200,
        description="Stable subject/attribute key, for example owner.employer",
    )
    epistemic_status: Literal["asserted", "inferred"] = "asserted"


class MemoryCorrectionRequest(BaseModel):
    content: str | None = Field(default=None, min_length=1, max_length=20_000)
    metadata: dict[str, Any] | None = None
    occurred_at: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    fact_key: str | None = Field(default=None, max_length=200)
    epistemic_status: Literal["asserted", "inferred"] | None = None


class SupersedeRequest(BaseModel):
    content: str = Field(min_length=1, max_length=20_000)
    source: str = Field(min_length=1, max_length=500)
    consent_id: str
    kind: MemoryKind | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    occurred_at: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    epistemic_status: Literal["asserted", "inferred"] = "asserted"
    note: str = Field(default="", max_length=2_000)


class ContradictionRequest(BaseModel):
    other_memory_id: str
    note: str = Field(default="", max_length=2_000)


class MemoryAssociationRequest(BaseModel):
    other_memory_id: str = Field(min_length=1, max_length=64)
    relation: Literal["related_to", "co_retrieved", "caused_by", "part_of", "learned_with"] = "related_to"
    strength: float = Field(default=0.5, ge=0.0, le=1.0)
    context_id: str = Field(default="global", min_length=1, max_length=128)
    consent_id: str = Field(min_length=1, max_length=200)


class MemorySearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4_000)
    top_k: int = Field(default=5, ge=1, le=100)
    kinds: list[MemoryKind] = Field(default_factory=list)
    start: str | None = Field(default=None, description="Time-range start (inclusive)")
    end: str | None = Field(default=None, description="Time-range end (exclusive)")
    valid_at: str | None = Field(default=None, description="Only facts valid at this time")
    known_at: str | None = Field(
        default=None, description="Only what the system had recorded by this time"
    )
    source_prefix: str | None = Field(default=None, max_length=500)
    fact_key: str | None = Field(default=None, max_length=200)
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)
    include_superseded: bool = True
    infer_temporal_intent: bool = True
    include_content: bool = True
    reference_time: str | None = None


class ReindexRequest(BaseModel):
    full: bool = False


class ConsolidationReviewRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    note: str = Field(default="", max_length=2_000)


class SchemaReviewRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    note: str = Field(default="", max_length=2_000)


def _optional_time(value: str | None) -> datetime | None:
    return parse_timestamp(value) if value else None


def _memory_payload(record: MemoryRecord, *, include_content: bool = True) -> dict[str, Any]:
    payload = memory_record_to_dict(record)
    payload.pop("owner_id")
    if not include_content:
        payload.pop("content")
    return payload


def _index_payload(outcome: IndexOutcome | None) -> dict[str, Any] | None:
    if outcome is None:
        return None
    return {"status": outcome.status, "reason": outcome.reason}


def _link_payload(link: Any) -> dict[str, Any]:
    return {
        "id": link.id, "relation": link.relation, "from_memory_id": link.from_memory_id,
        "to_memory_id": link.to_memory_id, "effective_at": link.effective_at,
        "created_at": link.created_at, "note": link.note,
    }


class TrainingExampleRequest(BaseModel):
    task_category: str = Field(min_length=1, max_length=120)
    input_text: str = Field(min_length=1, max_length=20_000)
    target_text: str = Field(min_length=1, max_length=20_000)
    source: str = Field(min_length=1, max_length=500)
    consent_id: str


class TrainingReviewRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    note: str = Field(default="", max_length=2_000)


class SignalRequest(BaseModel):
    name: str
    value: float
    source: str = "manual"


class NumericPerceptRequest(BaseModel):
    """Bounded numeric sensory feature vector; raw media bytes are forbidden."""

    model_config = ConfigDict(extra="forbid")

    modality: Literal["vision", "audition", "touch", "proprioception", "interoception"]
    features: list[float] = Field(min_length=1, max_length=32)
    timestamp_ms: int = Field(ge=0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    consent_id: str = Field(min_length=1, max_length=200)
    source: str = Field(default="local_encoder", min_length=1, max_length=200)

    @field_validator("features")
    @classmethod
    def _validate_features(cls, value: list[float]) -> list[float]:
        for item in value:
            if isinstance(item, bool) or not math.isfinite(item) or not 0.0 <= item <= 1.0:
                raise ValueError("features must contain finite numbers in [0.0, 1.0]")
        return value

    @field_validator("source")
    @classmethod
    def _reject_data_uri(cls, value: str) -> str:
        lowered = value.strip().casefold()
        if lowered.startswith(("data:", "blob:")) or "base64" in lowered:
            raise ValueError("raw media URIs or base64 strings are not permitted")
        return value


logger = logging.getLogger("artificial_human.api")


class SpeechTranscriptRequest(BaseModel):
    """Local on-device speech transcript plus optional numeric acoustic stats."""

    model_config = ConfigDict(extra="forbid")

    transcript: str = Field(min_length=1, max_length=2_000)
    acoustic_features: list[float] = Field(default_factory=lambda: [0.25, 0.5, 0.25], min_length=1, max_length=16)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    consent_id: str = Field(min_length=1, max_length=200)
    source: str = Field(default="local_speech_recognizer", min_length=1, max_length=200)
    speaker_id: str | None = Field(default=None, max_length=120)
    voice_consent_id: str | None = Field(default=None, max_length=200)

    @field_validator("acoustic_features")
    @classmethod
    def _validate_acoustic_features(cls, value: list[float]) -> list[float]:
        for item in value:
            if isinstance(item, bool) or not math.isfinite(item) or not 0.0 <= item <= 1.0:
                raise ValueError("acoustic_features must contain finite floats in [0.0, 1.0]")
        return value

    @field_validator("transcript", "source")
    @classmethod
    def _reject_raw_audio_uri(cls, value: str) -> str:
        lowered = value.strip().casefold()
        if lowered.startswith(("data:", "blob:")) or "base64" in lowered:
            raise ValueError("raw audio URIs or base64 payloads are forbidden")
        return value


class RuntimeEventRequest(BaseModel):
    modality: Literal["vision", "audition", "touch", "proprioception", "interoception"]
    values: list[float] = Field(min_length=1, max_length=64)
    timestamp: int = Field(ge=0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class DevelopmentalTimeRequest(BaseModel):
    postnatal_units: int = Field(default=0, ge=0, le=1_500)


class PlanRequest(BaseModel):
    goal: str = Field(min_length=1, max_length=4_000)


class IdentityUpdateRequest(BaseModel):
    display_name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=4_000)
    principles: list[str] = Field(default_factory=list, max_length=50)
    boundaries: list[str] = Field(default_factory=list, max_length=50)
    communication_preferences: dict[str, str] = Field(
        default_factory=dict, max_length=30
    )


class BrainRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20_000)
    mode: BrainMode = "assistant"
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    provider_id: str | None = Field(default=None, min_length=1, max_length=120)


class AuthenticationRequest(BaseModel):
    username: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=1, max_length=256)


class ProviderSettingsRequest(BaseModel):
    base_url: str = Field(min_length=8, max_length=500)
    model: str = Field(min_length=1, max_length=200)
    api_key: str = Field(min_length=1, max_length=4096)
    model_config = {"extra": "forbid"}


class ProviderConnectionRequest(BaseModel):
    label: str = Field(default="", max_length=80)
    provider_kind: Literal[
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
    ] = "openai_compatible"
    base_url: str = Field(min_length=8, max_length=500)
    model: str = Field(min_length=1, max_length=200)
    api_key: str = Field(default="", max_length=4096)
    make_default: bool = True
    model_config = {"extra": "forbid"}


class PasskeyCredentialRequest(BaseModel):
    credential: dict[str, Any]


class BrainEvaluationRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20_000)
    reference_response: str = Field(min_length=1, max_length=20_000)


class AutonomyIndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    files: dict[str, str] | None = None
    use_repo_source: bool = False


class AutonomySearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=8, ge=1, le=50)
    path_prefix: str | None = Field(default=None, max_length=240)


class AutonomyLearnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=240)
    content: str = Field(min_length=1, max_length=24_000)
    topic: str = Field(default="general", min_length=1, max_length=120)
    source_url: str = Field(default="", max_length=500)
    repository: str = Field(default="", max_length=160)
    license_spdx: str = Field(default="NOASSERTION", max_length=64)
    attribution: str = Field(default="", max_length=200)
    logical_key: str | None = Field(default=None, max_length=200)
    confidence: float = Field(default=0.7, ge=0.05, le=0.99)
    tags: list[str] = Field(default_factory=list, max_length=20)


class AutonomyTaskPlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_tasks: int = Field(default=6, ge=1, le=20)
    plan_first_task: bool = True


class AutonomySecurityScanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    files: dict[str, str]
    diff: str = Field(default="", max_length=200_000)


class SocialObserveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agent_id: str = Field(min_length=1, max_length=80)
    position: float = Field(ge=-1.0, le=1.0)
    action: Literal[-1, 0, 1]
    candidate_goals: dict[str, float]
    cooperative: bool | None = None


class SleepConsolidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verification_targets: dict[str, str] | None = None
    simulate_fast_interference: dict[str, str] | None = None


class IntegrationConnectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    platform: Literal["github", "bitbucket"]
    account_login: str = Field(min_length=1, max_length=120)
    access_token: str = Field(min_length=4, max_length=4096)
    workspace_slug: str = Field(default="", max_length=120)
    auth_type: str = Field(default="oauth", max_length=40)
    refresh_token: str = Field(default="", max_length=4096)
    scopes: list[str] = Field(default_factory=list, max_length=20)
    allowed_repos: list[str] = Field(default_factory=list, max_length=100)
    write_enabled: bool = False


class IntegrationPermissionsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    allowed_repos: list[str] | None = Field(default=None, max_length=100)
    write_enabled: bool | None = None
    scopes: list[str] | None = Field(default=None, max_length=20)


class TenantRepoIndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    repo_key: str = Field(min_length=1, max_length=160)
    files: dict[str, str]


class TenantRepoSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    repo_key: str = Field(min_length=1, max_length=160)
    query: str = Field(min_length=1, max_length=400)
    top_k: int = Field(default=8, ge=1, le=50)


class TenantPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    repo_key: str = Field(min_length=1, max_length=160)
    goal: str = Field(min_length=1, max_length=500)
    edits: dict[str, str]


class SemanticConceptUpsertRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    concept_id: str = Field(min_length=1, max_length=120)
    name: str = Field(min_length=1, max_length=160)
    definition: str = Field(min_length=1, max_length=4_000)
    topic: str = Field(default="general", min_length=1, max_length=100)
    source: str = Field(min_length=1, max_length=300)
    source_kind: Literal[
        "official_docs",
        "textbook_curriculum",
        "experiment_result",
        "user_correction",
        "ah_hypothesis",
        "llm_explanation",
    ] = "official_docs"
    examples: list[str] = Field(default_factory=list, max_length=8)
    correction_reason: str = Field(default="", max_length=400)


class PersonalConsentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scope: str = Field(default="personal_memory", min_length=1, max_length=100)
    note: str = Field(default="", max_length=500)


class PersonalMemoryUpsertRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: PersonalMemoryCategory
    content: str = Field(min_length=1, max_length=8_000)
    consent_id: str | None = Field(default=None, max_length=120)
    fact_key: str | None = Field(default=None, max_length=160)
    source: str = Field(default="explicit_user_statement", min_length=1, max_length=200)
    epistemic_status: Literal["asserted", "inferred"] = "asserted"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class PersonalMemoryCorrectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str = Field(min_length=1, max_length=8_000)
    reason: str = Field(default="", max_length=500)
    source: str = Field(default="explicit_user_correction", min_length=1, max_length=200)


class SensorHealthReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    modality: Literal["vision", "audition", "environment"]
    available: bool = False
    permission_denied: bool = False
    reason: str = Field(default="sensor unavailable", max_length=300)
    source: str = Field(default="browser_sensor_health", max_length=120)


class CuriosityAnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question_id: str = Field(min_length=1, max_length=120)
    answer_text: str = Field(min_length=1, max_length=4_000)


class SelfDevelopPrepareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    goal: str = Field(min_length=1, max_length=2_000)
    hypothesis: str = Field(default="", max_length=1_000)
    base_files: dict[str, str] | None = None
    target_edits: dict[str, str]
    owner_approved_draft_pr: bool = False
    github_repository: str | None = Field(default=None, max_length=200)


class GitHubOAuthCallbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str = Field(min_length=1, max_length=500)
    state: str = Field(min_length=8, max_length=500)
    redirect_uri: str | None = Field(default=None, max_length=500)
    allowed_repos: list[str] = Field(default_factory=list, max_length=50)
    write_enabled: bool = False


class GitHubDevicePollRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    device_code: str = Field(min_length=4, max_length=300)
    allowed_repos: list[str] = Field(default_factory=list, max_length=50)
    write_enabled: bool = False


class NeuralKnowledgeLearnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    concept_id: str = Field(min_length=1, max_length=120)
    name: str = Field(min_length=1, max_length=160)
    domain_group: NeuralDomainGroup = "technology_neurons"
    category: str = Field(default="technology", min_length=1, max_length=80)
    summary: str = Field(min_length=1, max_length=2_000)
    key_principles: list[str] = Field(default_factory=list, max_length=6)
    related_ids: list[str] = Field(default_factory=list, max_length=12)
    tags: list[str] = Field(default_factory=list, max_length=10)
    source: str = Field(default="experience_learning", min_length=1, max_length=120)


class NeuralKnowledgeStudyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    material: str = Field(min_length=1, max_length=20_000)
    source: str | None = Field(default=None, min_length=1, max_length=200)


class NeuralKnowledgeRestoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    checkpoint: dict[str, Any]


class LearningProposalRequest(BaseModel):
    mode: Literal["measured_gap", "provider_gap"] = "measured_gap"
    base_revision: str | None = Field(default=None, min_length=40, max_length=40)
    benchmark_id: str | None = Field(default=None, min_length=1, max_length=128)
    metric: str | None = Field(default=None, min_length=1, max_length=128)
    observed: float | None = None
    target: float | None = None
    higher_is_better: bool = True
    evidence_digest: str | None = Field(default=None, min_length=64, max_length=64)
    failing_case_ids: list[str] = Field(default_factory=list, max_length=20)
    source_paths: list[str] = Field(default_factory=list, max_length=8)
    model_config = {"extra": "forbid"}


MAX_USER_WORKSPACES = 64
MAX_PROVIDER_CLIENTS = 128


def _close_workspace_provider(workspace: ArtificialOrganism) -> None:
    provider = getattr(workspace, "chat_provider", None)
    if isinstance(provider, OpenAICompatibleProvider):
        provider.close()


def create_app(organism: ArtificialOrganism | None = None) -> FastAPI:
    runtime_organism = organism or ArtificialOrganism()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await runtime_organism.runtime.start()
        try:
            yield
        finally:
            await runtime_organism.runtime.stop()
            for workspace in list(_app.state.user_workspaces.values()):
                _close_workspace_provider(workspace)
            _app.state.user_workspaces.clear()
            for client in list(_app.state.provider_clients.values()):
                client.close()
            _app.state.provider_clients.clear()

    public_deployment = os.getenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", "").lower() in {
        "1", "true", "yes",
    }
    monitor_only = os.getenv("ARTIFICIAL_HUMAN_MONITOR_ONLY", "").lower() in {
        "1", "true", "yes",
    }
    docs_enabled = not public_deployment
    login_limiter = LoginRateLimiter(limit=5, window_seconds=900)
    account_store: AccountStore | None = None
    if public_deployment:
        account_secret = (
            os.getenv("ARTIFICIAL_HUMAN_ACCOUNT_ENCRYPTION_KEY", "")
            or os.getenv("ARTIFICIAL_HUMAN_AUTH_SESSION_SECRET", "")
        )
        account_path = os.getenv("ARTIFICIAL_HUMAN_ACCOUNT_DB_PATH", "")
        if len(account_secret) >= 32 and (
            os.getenv("ARTIFICIAL_HUMAN_ACCOUNT_ENCRYPTION_KEY") or account_path
        ):
            account_store = AccountStore(
                account_path or ".artificial-human/accounts.sqlite3",
                account_secret,
            )
    app = FastAPI(
        title="Artificial Human",
        version="0.1.0",
        description="Experimental artificial organism API. Public deployments require bearer auth.",
        lifespan=lifespan,
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
    )
    configured_origins = os.getenv(
        "ARTIFICIAL_HUMAN_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    allowed_origins = [item.strip() for item in configured_origins.split(",") if item.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.middleware("http")
    async def protect_public_deployment(request: Any, call_next: Any) -> Any:
        if not public_deployment or request.method == "OPTIONS":
            return await call_next(request)
        if request.url.path == "/health":
            return await call_next(request)
        auth_public_routes = {
            ("POST", "/accounts/register"),
            ("POST", "/accounts/login"),
            ("GET", "/auth/session"),
            ("POST", "/auth/password"),
            ("POST", "/auth/logout"),
            ("POST", "/auth/passkey/options"),
            ("POST", "/auth/passkey/verify"),
        }
        auth_public = (request.method, request.url.path) in auth_public_routes
        monitor_route = request.method == "GET" and request.url.path in {
            "/monitor/overview", "/monitor/neural", "/organism/capabilities",
        }
        if monitor_route:
            return await call_next(request)

        expected_origin = os.getenv("ARTIFICIAL_HUMAN_AUTH_ORIGIN", "").rstrip("/")
        origin = request.headers.get("origin")
        if request.method not in {"GET", "HEAD", "OPTIONS"} and origin and expected_origin:
            if origin.rstrip("/") != expected_origin:
                return JSONResponse(status_code=403, content={"detail": "Untrusted request origin."})

        if auth_public:
            auth_response = await call_next(request)
            auth_response.headers["Cache-Control"] = "no-store"
            auth_response.headers["Pragma"] = "no-cache"
            return auth_response

        owner_name = os.getenv("ARTIFICIAL_HUMAN_AUTH_USERNAME", "").strip().casefold()
        authenticated_username: str | None = None
        authenticated = False
        try:
            secret = get_signing_secret()
            candidate_user = read_session_token(
                request.cookies.get(SESSION_COOKIE), secret
            )
            if candidate_user:
                is_configured_owner = bool(owner_name and candidate_user.casefold() == owner_name)
                is_registered_user = bool(account_store and account_store.is_registered(candidate_user))
                if is_configured_owner or is_registered_user:
                    authenticated = True
                    authenticated_username = candidate_user
        except AuthenticationConfigurationError:
            secret = b""

        # Keep the old bearer token temporarily for existing private integrations.
        expected = os.getenv("ARTIFICIAL_HUMAN_API_TOKEN", "")
        scheme, _, supplied = request.headers.get("authorization", "").partition(" ")
        legacy_authenticated = bool(
            expected and scheme.lower() == "bearer"
            and hmac.compare_digest(supplied, expected)
        )
        if not authenticated and not legacy_authenticated:
            if not expected and not secret:
                return JSONResponse(
                    status_code=503,
                    content={"detail": "Control Room authentication is not configured."},
                )
            return JSONResponse(
                status_code=401,
                content={"detail": "Sign in to the Artificial Human Control Room."},
                headers={"WWW-Authenticate": "Bearer"},
            )

        passkey_enrolment_route = request.url.path.startswith("/auth/passkey/register/")
        if passkey_enrolment_route and not authenticated:
            return JSONResponse(status_code=401, content={"detail": "Sign in before adding a passkey."})

        if authenticated_username and (not owner_name or authenticated_username.casefold() != owner_name):
            user_routes = (
                request.url.path in {
                    "/brain/respond",
                    "/brain/status",
                    "/capabilities",
                    "/monitor/observatory",
                    "/monitor/observatory/control-test",
                    "/settings/provider",
                    "/settings/providers",
                    "/settings/providers/catalog",
                    "/settings/providers/usage",
                    "/integrations",
                    "/integrations/audit",
                    "/memory/personal",
                    "/memory/personal/consent",
                    "/memory/personal/recall",
                    "/perception/status",
                    "/perception/features",
                    "/perception/transcript",
                    "/perception/health",
                    "/cognition/curiosity",
                    "/cognition/curiosity/answer",
                    "/neural/knowledge/status",
                    "/neural/knowledge/recall",
                }
                or request.url.path.startswith("/settings/providers/")
                or request.url.path.startswith("/integrations/")
                or request.url.path.startswith("/workspace/repositories/")
                or request.url.path.startswith("/brain/sessions/")
                or request.url.path.startswith("/memory/personal/")
            )
            if not user_routes:
                return JSONResponse(status_code=403, content={"detail": "This resource is private to the project owner."})

        interactive_enabled = os.getenv("ARTIFICIAL_HUMAN_INTERACTIVE_MODE", "").lower() in {
            "1", "true", "yes",
        }
        interactive_route = interactive_enabled and (
            (request.method in {"GET", "PUT"} and request.url.path == "/settings/provider")
            or (request.method in {"GET", "POST"} and request.url.path == "/settings/providers")
            or (request.method == "GET" and request.url.path == "/settings/providers/catalog")
            or (request.method == "GET" and request.url.path == "/settings/providers/usage")
            or (request.method in {"PUT", "DELETE", "POST"} and request.url.path.startswith("/settings/providers/"))
            or request.url.path == "/integrations"
            or request.url.path.startswith("/integrations/")
            or request.url.path.startswith("/workspace/repositories/")
            or (request.method == "GET" and request.url.path == "/brain/status")
            or (request.method == "GET" and request.url.path == "/capabilities")
            or (request.method == "GET" and request.url.path == "/monitor/observatory")
            or (request.method == "POST" and request.url.path == "/monitor/observatory/control-test")
            or (request.method == "POST" and request.url.path == "/brain/respond")
            or (request.method == "GET" and request.url.path == "/development/learning")
            or (request.method == "POST" and request.url.path.startswith("/development/proposals/"))
            or request.url.path.startswith("/autonomy/")
            or request.url.path.startswith("/cognition/")
            or (request.method == "GET" and request.url.path == "/monitor/durability")
            or (request.method == "GET" and request.url.path == "/auth/passkey/public")
            or (request.method == "GET" and request.url.path == "/identity/constitution")
            or (request.method == "POST" and request.url.path == "/identity/constitution/propose-pr")
            or (request.method == "GET" and request.url.path == "/perception/status")
            or (request.method == "POST" and request.url.path == "/perception/features")
            or (request.method == "POST" and request.url.path == "/perception/transcript")
            or (request.method == "POST" and request.url.path == "/perception/health")
            or (request.method == "POST" and request.url.path == "/runtime/recover")
            or (request.method in {"GET", "POST"} and request.url.path == "/identity/enrollment")
            or (request.method == "DELETE" and request.url.path.startswith("/identity/enrollment/"))
            or request.url.path == "/memory/personal"
            or request.url.path.startswith("/memory/personal/")
            or request.url.path.startswith("/neural/knowledge/")
            or (
                # GET restores the owner's volatile working-memory session after a
                # page reload; DELETE clears it. Both remain behind authentication.
                request.method in {"GET", "DELETE"}
                and request.url.path.startswith("/brain/sessions/")
            )
        )
        if monitor_only and not (
            (interactive_route and not passkey_enrolment_route)
            or passkey_enrolment_route
        ):
            return JSONResponse(
                status_code=404,
                content={"detail": "This deployment exposes only its authenticated Control Room."},
            )
        request.state.account_username = authenticated_username
        protected_response = await call_next(request)
        if request.url.path.startswith("/auth/"):
            protected_response.headers["Cache-Control"] = "no-store"
            protected_response.headers["Pragma"] = "no-cache"
        return protected_response

    app.state.public_deployment = public_deployment
    app.state.monitor_only = monitor_only
    app.state.organism = runtime_organism
    app.state.account_store = account_store
    app.state.user_workspaces = OrderedDict()
    app.state.local_providers = {}
    app.state.local_integrations = {}
    app.state.local_audit = {}
    app.state.tenant_workspaces = TenantWorkspaceManager()
    app.state.usage_ledger = ProviderUsageLedger()
    app.state.provider_clients = OrderedDict()
    app.state.provider_cooldowns = {}

    def get_organism() -> ArtificialOrganism:
        return app.state.organism

    @app.exception_handler(Exception)
    async def safe_unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error during %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal service error."},
            headers={
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "no-store",
            },
        )

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, Any]:
        return {
            "service": "Artificial Human",
            "message": "The artificial organism API is running.",
            "docs": "/docs" if docs_enabled else None,
            "health": "/health",
            "status": "/status",
            "monitor": "/monitor/overview",
        }


    def auth_cookie_options(request: Request) -> dict[str, Any]:
        return {
            "httponly": True,
            "secure": public_deployment or request.url.scheme == "https",
            "samesite": "strict",
            "path": "/",
        }

    def auth_configuration() -> tuple[str, str, bytes, str, str]:
        username = os.getenv("ARTIFICIAL_HUMAN_AUTH_USERNAME", "").strip()
        encoded_hash = os.getenv("ARTIFICIAL_HUMAN_AUTH_PASSWORD_HASH", "")
        origin = os.getenv("ARTIFICIAL_HUMAN_AUTH_ORIGIN", "").rstrip("/")
        rp_id = os.getenv("ARTIFICIAL_HUMAN_WEBAUTHN_RP_ID", "").strip()
        secret = get_signing_secret()
        if not username or not encoded_hash:
            raise AuthenticationConfigurationError(
                "Set ARTIFICIAL_HUMAN_AUTH_USERNAME and ARTIFICIAL_HUMAN_AUTH_PASSWORD_HASH."
            )
        if not origin or not rp_id:
            raise AuthenticationConfigurationError(
                "Set ARTIFICIAL_HUMAN_AUTH_ORIGIN and ARTIFICIAL_HUMAN_WEBAUTHN_RP_ID."
            )
        if not origin.startswith(("https://", "http://localhost", "http://127.0.0.1")):
            raise AuthenticationConfigurationError("Authentication origin must use HTTPS.")
        return username, encoded_hash, secret, origin, rp_id

    def current_authenticated_user(request: Request) -> str | None:
        try:
            return read_session_token(
                request.cookies.get(SESSION_COOKIE), get_signing_secret()
            )
        except AuthenticationConfigurationError:
            return None

    @app.post("/accounts/register", status_code=201)
    def register_account(payload: AuthenticationRequest, request: Request, response: Response) -> dict[str, Any]:
        if account_store is None:
            raise HTTPException(status_code=503, detail="Public account registration is not enabled.")
        registration_key = (request.client.host if request.client else "unknown") + ":account-registration"
        if not login_limiter.allow(registration_key):
            raise HTTPException(status_code=429, detail="Too many registration attempts. Try again in 15 minutes.", headers={"Retry-After": "900"})
        try:
            owner_name = os.getenv("ARTIFICIAL_HUMAN_AUTH_USERNAME", "aakash").strip().casefold()
            if payload.username.strip().casefold() == owner_name:
                raise AccountError("That username is reserved.")
            username = account_store.register(payload.username, payload.password)
            secret = get_signing_secret()
        except (AccountError, AuthenticationConfigurationError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        response.set_cookie(SESSION_COOKIE, create_session_token(username, secret),
            max_age=7 * 24 * 60 * 60, **auth_cookie_options(request))
        return {"authenticated": True, "username": username}

    @app.post("/accounts/login")
    def login_account(payload: AuthenticationRequest, request: Request, response: Response) -> dict[str, Any]:
        if account_store is None:
            raise HTTPException(status_code=503, detail="Public account registration is not enabled.")
        attempt_key = (request.client.host if request.client else "unknown") + ":account:" + payload.username.casefold()
        if not login_limiter.allow(attempt_key):
            raise HTTPException(status_code=429, detail="Too many sign-in attempts. Wait 15 minutes and try again.", headers={"Retry-After": "900"})
        username = account_store.authenticate(payload.username, payload.password)
        if not username:
            raise HTTPException(status_code=401, detail="Username or password is incorrect.")
        login_limiter.reset(attempt_key)
        response.set_cookie(SESSION_COOKIE, create_session_token(username, get_signing_secret()),
            max_age=7 * 24 * 60 * 60, **auth_cookie_options(request))
        return {"authenticated": True, "username": username}

    def _provider_actor(request: Request) -> tuple[str, bool]:
        username = getattr(request.state, "account_username", None)
        owner_name = os.getenv("ARTIFICIAL_HUMAN_AUTH_USERNAME", "").strip().casefold()
        if not username:
            return (owner_name or get_organism().owner_id, True)
        is_owner = bool(owner_name and username.casefold() == owner_name)
        return (username.strip(), is_owner)

    def _invalidate_user_providers(actor_key: str) -> None:
        old_workspace = app.state.user_workspaces.pop(actor_key, None)
        if old_workspace is not None:
            _close_workspace_provider(old_workspace)
        for cache_key in [item for item in app.state.provider_clients if item[0] == actor_key]:
            client = app.state.provider_clients.pop(cache_key)
            client.close()

    def _list_actor_providers(request: Request) -> tuple[list[dict[str, Any]], str | None]:
        actor, is_owner = _provider_actor(request)
        items: list[dict[str, Any]] = []
        if account_store is not None:
            items.extend(account_store.list_providers(actor))
        else:
            for entry in app.state.local_providers.get(actor.casefold(), []):
                items.append({
                    "id": entry["id"],
                    "label": entry["label"],
                    "provider_kind": entry["provider_kind"],
                    "base_url": entry["base_url"],
                    "model": entry["model"],
                    "configured": True,
                    "api_key_saved": bool(entry["api_key"]),
                    "is_default": bool(entry["is_default"]),
                    "source": "session",
                    "removable": True,
                })
        if is_owner:
            env_status = get_organism().reasoning_status()
            if env_status.get("configured"):
                has_explicit_default = any(item["is_default"] for item in items)
                items.append({
                    "id": "env-default",
                    "label": "Server Environment",
                    "provider_kind": str(env_status.get("provider_kind") or "openai_compatible"),
                    "base_url": env_status.get("base_url"),
                    "model": env_status.get("model"),
                    "configured": True,
                    "api_key_saved": bool(env_status.get("authentication_configured")),
                    "is_default": not has_explicit_default,
                    "source": "environment",
                    "removable": False,
                })
        active = next((item["id"] for item in items if item["is_default"]), items[0]["id"] if items else None)
        return items, active

    def _get_or_build_provider_client(actor: str, creds: dict[str, Any]) -> Any:
        cache_key = (actor.casefold(), str(creds["id"]))
        clients = app.state.provider_clients
        if cache_key in clients:
            clients.move_to_end(cache_key)
            return clients[cache_key]
        client = ProviderRegistry.build_provider(
            provider_kind=str(creds.get("provider_kind") or "openai_compatible"),
            base_url=str(creds["base_url"]),
            model=str(creds["model"]),
            api_key=str(creds["api_key"]),
            allow_private_network=not public_deployment,
        )
        while len(clients) >= MAX_PROVIDER_CLIENTS:
            _, evicted = clients.popitem(last=False)
            evicted.close()
        clients[cache_key] = client
        return client

    def _resolve_provider_override(request: Request, provider_id: str | None) -> Any:
        actor, is_owner = _provider_actor(request)
        if provider_id == "env-default":
            if not is_owner:
                raise HTTPException(status_code=403, detail="Only the owner can use the server environment provider.")
            return None
        creds: dict[str, Any] | None = None
        if account_store is not None:
            creds = account_store.get_provider_credentials(actor, provider_id)
        else:
            entries = app.state.local_providers.get(actor.casefold(), [])
            if provider_id:
                creds = next((entry for entry in entries if entry["id"] == provider_id), None)
            else:
                creds = next((entry for entry in entries if entry["is_default"]), entries[0] if entries else None)
        if creds is None:
            if provider_id is not None:
                raise HTTPException(status_code=404, detail="Selected AI provider connection was not found.")
            return None
        return _get_or_build_provider_client(actor, creds)

    def _resolve_actor_provider_candidates(
        request: Request, requested_provider_id: str | None
    ) -> list[dict[str, Any]]:
        """Build an ordered, strictly same-actor list of providers for HTTP 429 failover."""
        actor, is_owner = _provider_actor(request)
        if requested_provider_id == "env-default":
            if not is_owner:
                raise HTTPException(status_code=403, detail="Only the owner can use the server environment provider.")
            return []
        all_creds: list[dict[str, Any]] = []
        if account_store is not None:
            for meta in account_store.list_providers(actor):
                full = account_store.get_provider_credentials(actor, str(meta["id"]))
                if full is not None:
                    full.setdefault("is_default", bool(meta.get("is_default")))
                    all_creds.append(full)
        else:
            all_creds = list(app.state.local_providers.get(actor.casefold(), []))

        if requested_provider_id is not None:
            matching = next((c for c in all_creds if str(c["id"]) == requested_provider_id), None)
            if matching is None:
                raise HTTPException(status_code=404, detail="Selected AI provider connection was not found.")
            ordered = [matching] + [c for c in all_creds if str(c["id"]) != requested_provider_id]
        else:
            ordered = sorted(all_creds, key=lambda c: (0 if c.get("is_default") else 1, str(c["id"])))

        now_mono = monotonic()
        healthy: list[dict[str, Any]] = []
        cooling: list[dict[str, Any]] = []
        for cred in ordered:
            pid = str(cred["id"])
            until = app.state.provider_cooldowns.get((actor.casefold(), pid), 0.0)
            entry = {
                "provider_id": pid,
                "label": str(cred.get("label") or pid),
                "provider_kind": str(cred.get("provider_kind") or "openai_compatible"),
                "model": str(cred.get("model") or ""),
                "client": _get_or_build_provider_client(actor, cred),
            }
            if until > now_mono:
                cooling.append(entry)
            else:
                healthy.append(entry)
        return healthy + cooling

    def _actor_github_record(actor: str) -> dict[str, Any] | None:
        if account_store is not None:
            for item in account_store.list_integrations(actor):
                if item.get("platform") == "github":
                    try:
                        full = account_store.get_integration_credentials(actor, str(item["id"]))
                        if full:
                            return full
                    except Exception:
                        return {**item, "access_token": ""}
        else:
            for item in app.state.local_integrations.get(actor.casefold(), []):
                if item.get("platform") == "github":
                    return dict(item)
        return None

    def _actor_has_github_connection(actor: str) -> tuple[bool, str | None, str | None]:
        rec = _actor_github_record(actor)
        if not rec:
            return False, None, None
        repos = rec.get("allowed_repos") or []
        token = str(rec.get("access_token") or "") or None
        return True, token, (str(repos[0]) if repos else None)

    def _build_user_github_client(actor: str) -> UserGitHubClient:
        rec = _actor_github_record(actor)
        if not rec or not rec.get("access_token"):
            raise HTTPException(
                status_code=404,
                detail="No active GitHub connection found for this account. Connect GitHub in Settings.",
            )
        scopes = {str(s) for s in (rec.get("scopes") or [])}
        write_ok = bool(rec.get("write_enabled", False))
        perms = UserGitHubPermissions(
            metadata_read=True,
            contents_read=True,
            pull_requests_read=("pull_requests:read" in scopes or "pull_requests:write" in scopes or not scopes),
            issues_read=("issues:read" in scopes or not scopes),
            contents_write=write_ok and ("contents:write" in scopes or write_ok),
            pull_requests_write=write_ok and ("pull_requests:write" in scopes or write_ok),
        )
        repos = tuple(str(r) for r in (rec.get("allowed_repos") or []) if str(r).strip()) or None
        return UserGitHubClient(
            token=str(rec["access_token"]),
            permissions=perms,
            authorized_repos=repos,
        )

    @app.get("/settings/providers")
    def list_provider_connections(request: Request) -> dict[str, Any]:
        providers, active_id = _list_actor_providers(request)
        return {"providers": providers, "active_provider_id": active_id}

    @app.post("/settings/providers", status_code=201)
    def add_provider_connection(payload: ProviderConnectionRequest, request: Request) -> dict[str, Any]:
        from uuid import uuid4

        actor, _is_owner = _provider_actor(request)
        allow_private = not public_deployment
        if account_store is not None:
            try:
                created = account_store.add_provider(
                    actor,
                    label=payload.label,
                    provider_kind=payload.provider_kind,
                    base_url=payload.base_url,
                    model=payload.model,
                    api_key=payload.api_key,
                    make_default=payload.make_default,
                    allow_private_network=allow_private,
                )
            except AccountError as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
        else:
            base = payload.base_url.strip().rstrip("/")
            selected_model = payload.model.strip()
            selected_label = (payload.label.strip() or selected_model)[:80]
            try:
                validated = ProviderSettings(
                    base_url=base,
                    model=selected_model,
                    api_key=payload.api_key,
                    provider_kind=payload.provider_kind,
                    allow_private_network=allow_private,
                )
            except ValueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
            if not validated.configured:
                raise HTTPException(status_code=400, detail="A valid provider API key is required for remote endpoints.")
            entries = app.state.local_providers.setdefault(actor.casefold(), [])
            if len(entries) >= 12:
                raise HTTPException(status_code=400, detail="Maximum of 12 connected providers reached.")
            should_default = bool(payload.make_default or not entries)
            if should_default:
                for entry in entries:
                    entry["is_default"] = False
            created_entry = {
                "id": str(uuid4()),
                "label": selected_label,
                "provider_kind": payload.provider_kind,
                "base_url": base,
                "model": selected_model,
                "api_key": payload.api_key,
                "is_default": should_default,
            }
            entries.append(created_entry)
            created = {
                "id": created_entry["id"],
                "label": selected_label,
                "provider_kind": payload.provider_kind,
                "base_url": base,
                "model": selected_model,
                "configured": True,
                "api_key_saved": bool(payload.api_key),
                "is_default": should_default,
                "source": "session",
                "removable": True,
            }
        _invalidate_user_providers(actor.casefold())
        providers, active_id = _list_actor_providers(request)
        return {"provider": created, "providers": providers, "active_provider_id": active_id}

    @app.put("/settings/providers/{provider_id}/default")
    def set_default_provider_connection(provider_id: str, request: Request) -> dict[str, Any]:
        actor, _is_owner = _provider_actor(request)
        if provider_id == "env-default":
            raise HTTPException(status_code=400, detail="Server environment provider is used automatically when no custom default is active.")
        if account_store is not None:
            try:
                updated = account_store.set_default_provider(actor, provider_id)
            except AccountError as error:
                raise HTTPException(status_code=404, detail=str(error)) from error
        else:
            entries = app.state.local_providers.get(actor.casefold(), [])
            target = next((entry for entry in entries if entry["id"] == provider_id), None)
            if target is None:
                raise HTTPException(status_code=404, detail="Provider connection not found.")
            for entry in entries:
                entry["is_default"] = entry["id"] == provider_id
            updated = {
                "id": target["id"],
                "label": target["label"],
                "provider_kind": target["provider_kind"],
                "base_url": target["base_url"],
                "model": target["model"],
                "configured": True,
                "api_key_saved": bool(target["api_key"]),
                "is_default": True,
                "source": "session",
                "removable": True,
            }
        _invalidate_user_providers(actor.casefold())
        providers, active_id = _list_actor_providers(request)
        return {"provider": updated, "providers": providers, "active_provider_id": active_id}

    @app.delete("/settings/providers/{provider_id}")
    def delete_provider_connection(provider_id: str, request: Request) -> dict[str, Any]:
        actor, _is_owner = _provider_actor(request)
        if provider_id in {"env-default", "legacy-default"}:
            raise HTTPException(status_code=400, detail="This provider entry cannot be deleted directly.")
        if account_store is not None:
            deleted = account_store.delete_provider(actor, provider_id)
        else:
            entries = app.state.local_providers.get(actor.casefold(), [])
            before = len(entries)
            removed = next((entry for entry in entries if entry["id"] == provider_id), None)
            app.state.local_providers[actor.casefold()] = [entry for entry in entries if entry["id"] != provider_id]
            deleted = len(app.state.local_providers[actor.casefold()]) < before
            if deleted and removed and removed.get("is_default") and app.state.local_providers[actor.casefold()]:
                app.state.local_providers[actor.casefold()][-1]["is_default"] = True
        if not deleted:
            raise HTTPException(status_code=404, detail="Provider connection not found.")
        _invalidate_user_providers(actor.casefold())
        providers, active_id = _list_actor_providers(request)
        return {"deleted": True, "providers": providers, "active_provider_id": active_id}

    @app.get("/settings/provider")
    def get_provider_settings(request: Request) -> dict[str, Any]:
        username = getattr(request.state, "account_username", None)
        owner_name = os.getenv("ARTIFICIAL_HUMAN_AUTH_USERNAME", "").strip().casefold()
        if username and owner_name and username.casefold() == owner_name:
            providers, active_id = _list_actor_providers(request)
            active = next((item for item in providers if item["id"] == active_id), None)
            if active is not None:
                return {
                    "configured": True,
                    "provider": active["provider_kind"],
                    "base_url": active["base_url"],
                    "model": active["model"],
                    "api_key_saved": active["api_key_saved"],
                    "active_provider_id": active["id"],
                }
            env_status = get_organism().reasoning_status()
            return {
                "configured": bool(env_status.get("configured")),
                "provider": env_status.get("provider", "openai-compatible"),
                "base_url": env_status.get("base_url"),
                "model": env_status.get("model"),
                "api_key_saved": bool(env_status.get("authentication_configured")),
            }
        if not username or account_store is None:
            raise HTTPException(status_code=403, detail="A registered user session is required.")
        return account_store.public_provider_status(username)

    @app.put("/settings/provider")
    def save_provider_settings(payload: ProviderSettingsRequest, request: Request) -> dict[str, Any]:
        username = getattr(request.state, "account_username", None)
        owner_name = os.getenv("ARTIFICIAL_HUMAN_AUTH_USERNAME", "").strip().casefold()
        if username and owner_name and username.casefold() == owner_name:
            raise HTTPException(
                status_code=403,
                detail="Owner provider settings are configured via server environment variables.",
            )
        if not username or account_store is None:
            raise HTTPException(status_code=403, detail="A registered user session is required.")
        try:
            ProviderSettings(
                base_url=payload.base_url,
                model=payload.model,
                api_key=payload.api_key,
                allow_private_network=False,
            )
            account_store.set_provider(username, base_url=payload.base_url, model=payload.model, api_key=payload.api_key)
        except (AccountError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        _invalidate_user_providers(username.casefold())
        return {"configured": True, "provider": "openai-compatible", "model": payload.model, "api_key_saved": True}

    def _resolve_owner_passkey(
        request: Request, *, owner_username: str, secret: bytes
    ) -> dict[str, Any] | None:
        cookie_cred = read_credential_token(
            request.cookies.get(PASSKEY_COOKIE), secret=secret
        )
        if cookie_cred and cookie_cred["username"].casefold() == owner_username.casefold():
            return cookie_cred
        env_cred = load_passkey_public_record(
            os.getenv("ARTIFICIAL_HUMAN_OWNER_PASSKEY_JSON"),
            expected_username=owner_username,
        )
        if env_cred is not None:
            return env_cred
        return load_passkey_public_record(
            OWNER_PASSKEY_CREDENTIAL,
            expected_username=owner_username,
        )

    @app.get("/auth/session")
    def auth_session(request: Request) -> dict[str, Any]:
        try:
            username, _encoded_hash, secret, _origin, _rp_id = auth_configuration()
            authenticated_user = read_session_token(
                request.cookies.get(SESSION_COOKIE), secret
            )
            credential = _resolve_owner_passkey(
                request, owner_username=username, secret=secret
            )
            registered_user = bool(account_store and authenticated_user and account_store.is_registered(authenticated_user))
            is_owner = bool(authenticated_user and authenticated_user.casefold() == username.casefold())
            return {
                "authenticated": is_owner or registered_user,
                "username": authenticated_user if (is_owner or registered_user) else None,
                "is_owner": is_owner,
                "passkey_registered": bool(credential),
                "passkey_persisted": bool(
                    load_passkey_public_record(
                        os.getenv("ARTIFICIAL_HUMAN_OWNER_PASSKEY_JSON") or OWNER_PASSKEY_CREDENTIAL,
                        expected_username=username,
                    )
                ),
                "constitution": constitution_summary(),
                "session_expires_in_seconds": 7 * 24 * 60 * 60,
            }
        except AuthenticationConfigurationError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.post("/auth/password")
    def auth_password(payload: AuthenticationRequest, request: Request, response: Response) -> dict[str, Any]:
        try:
            username, encoded_hash, secret, _origin, _rp_id = auth_configuration()
        except AuthenticationConfigurationError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        attempt_key = (request.client.host if request.client else "unknown") + ":" + payload.username.casefold()
        if not login_limiter.allow(attempt_key):
            raise HTTPException(
                status_code=429,
                detail="Too many sign-in attempts. Wait 15 minutes and try again.",
                headers={"Retry-After": "900"},
            )
        supplied_username = payload.username.strip()
        username_ok = hmac.compare_digest(
            supplied_username.casefold().encode("utf-8"),
            username.casefold().encode("utf-8"),
        )
        password_ok = verify_password(payload.password, encoded_hash)
        if not (username_ok and password_ok):
            raise HTTPException(status_code=401, detail="Username or password is incorrect.")
        login_limiter.reset(attempt_key)
        response.set_cookie(
            SESSION_COOKIE,
            create_session_token(username, secret),
            max_age=7 * 24 * 60 * 60,
            **auth_cookie_options(request),
        )
        return {"authenticated": True, "username": username, "passkey_registered": bool(
            read_credential_token(request.cookies.get(PASSKEY_COOKIE), secret=secret)
        )}

    @app.post("/auth/logout")
    def auth_logout(request: Request, response: Response) -> dict[str, bool]:
        response.delete_cookie(SESSION_COOKIE, path="/", secure=public_deployment, httponly=True, samesite="strict")
        response.delete_cookie(CHALLENGE_COOKIE, path="/", secure=public_deployment, httponly=True, samesite="strict")
        return {"logged_out": True}

    @app.post("/auth/passkey/register/options")
    def passkey_registration_options(request: Request, response: Response) -> dict[str, Any]:
        username = current_authenticated_user(request)
        if not username:
            raise HTTPException(status_code=401, detail="Sign in with your password before adding a passkey.")
        try:
            from webauthn import generate_registration_options, options_to_json
            from webauthn.helpers.structs import (
                AttestationConveyancePreference,
                AuthenticatorAttachment,
                AuthenticatorSelectionCriteria,
                ResidentKeyRequirement,
                UserVerificationRequirement,
            )
            _owner, _hash, secret, _origin, rp_id = auth_configuration()
            options = generate_registration_options(
                rp_id=rp_id,
                rp_name="Artificial Human",
                user_id=hashlib.sha256(username.encode("utf-8")).digest(),
                user_name=username,
                user_display_name="Aakash Siwach · Father and creator",
                attestation=AttestationConveyancePreference.NONE,
                authenticator_selection=AuthenticatorSelectionCriteria(
                    authenticator_attachment=AuthenticatorAttachment.PLATFORM,
                    resident_key=ResidentKeyRequirement.REQUIRED,
                    user_verification=UserVerificationRequirement.REQUIRED,
                ),
            )
            options_json = json.loads(options_to_json(options))
            response.set_cookie(
                CHALLENGE_COOKIE,
                create_challenge_token(
                    options.challenge, purpose="registration", username=username, secret=secret
                ),
                max_age=180,
                **auth_cookie_options(request),
            )
            return options_json
        except ImportError as error:
            raise HTTPException(status_code=503, detail="Passkey support is not installed.") from error
        except AuthenticationConfigurationError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.post("/auth/passkey/register/verify")
    def passkey_registration_verify(
        payload: PasskeyCredentialRequest, request: Request, response: Response
    ) -> dict[str, Any]:
        username = current_authenticated_user(request)
        if not username:
            raise HTTPException(status_code=401, detail="Sign in before adding a passkey.")
        try:
            from webauthn import verify_registration_response
            _owner, _hash, secret, origin, rp_id = auth_configuration()
            challenge = read_challenge_token(
                request.cookies.get(CHALLENGE_COOKIE), purpose="registration",
                username=username, secret=secret,
            )
            verification = verify_registration_response(
                credential=payload.credential,
                expected_challenge=challenge,
                expected_rp_id=rp_id,
                expected_origin=origin,
                require_user_verification=True,
            )
            response.set_cookie(
                PASSKEY_COOKIE,
                create_credential_token(
                    username=username,
                    credential_id=verification.credential_id,
                    credential_public_key=verification.credential_public_key,
                    sign_count=verification.sign_count,
                    secret=secret,
                ),
                max_age=365 * 24 * 60 * 60,
                **auth_cookie_options(request),
            )
            response.delete_cookie(CHALLENGE_COOKIE, path="/", secure=public_deployment, httponly=True, samesite="strict")
            return {"registered": True, "passkey_registered": True}
        except ImportError as error:
            raise HTTPException(status_code=503, detail="Passkey support is not installed.") from error
        except (InvalidSignedValue, ValueError) as error:
            raise HTTPException(status_code=400, detail="Passkey registration could not be verified.") from error
        except Exception as error:
            raise HTTPException(status_code=400, detail="Passkey registration could not be verified.") from error

    @app.post("/auth/passkey/options")
    def passkey_authentication_options(request: Request, response: Response) -> dict[str, Any]:
        try:
            from webauthn import generate_authentication_options, options_to_json
            from webauthn.helpers.structs import (
                PublicKeyCredentialDescriptor,
                UserVerificationRequirement,
            )
            username, _hash, secret, _origin, rp_id = auth_configuration()
            credential = _resolve_owner_passkey(
                request, owner_username=username, secret=secret
            )
            if not credential:
                raise HTTPException(status_code=404, detail="No passkey is registered in this browser or owner config.")
            options = generate_authentication_options(
                rp_id=rp_id,
                allow_credentials=[
                    PublicKeyCredentialDescriptor(id=credential["credential_id"])
                ],
                user_verification=UserVerificationRequirement.REQUIRED,
            )
            response.set_cookie(
                CHALLENGE_COOKIE,
                create_challenge_token(
                    options.challenge, purpose="authentication", username=username, secret=secret
                ),
                max_age=180,
                **auth_cookie_options(request),
            )
            return json.loads(options_to_json(options))
        except ImportError as error:
            raise HTTPException(status_code=503, detail="Passkey support is not installed.") from error
        except AuthenticationConfigurationError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.post("/auth/passkey/verify")
    def passkey_authentication_verify(
        payload: PasskeyCredentialRequest, request: Request, response: Response
    ) -> dict[str, Any]:
        try:
            from webauthn import verify_authentication_response
            username, _hash, secret, origin, rp_id = auth_configuration()
            credential = _resolve_owner_passkey(
                request, owner_username=username, secret=secret
            )
            if not credential:
                raise HTTPException(status_code=404, detail="No passkey is registered in this browser or owner config.")
            challenge = read_challenge_token(
                request.cookies.get(CHALLENGE_COOKIE), purpose="authentication",
                username=username, secret=secret,
            )
            verification = verify_authentication_response(
                credential=payload.credential,
                expected_challenge=challenge,
                expected_rp_id=rp_id,
                expected_origin=origin,
                credential_public_key=credential["credential_public_key"],
                credential_current_sign_count=credential["sign_count"],
                require_user_verification=True,
            )
            response.set_cookie(
                SESSION_COOKIE,
                create_session_token(username, secret),
                max_age=7 * 24 * 60 * 60,
                **auth_cookie_options(request),
            )
            response.set_cookie(
                PASSKEY_COOKIE,
                create_credential_token(
                    username=username,
                    credential_id=credential["credential_id"],
                    credential_public_key=credential["credential_public_key"],
                    sign_count=verification.new_sign_count,
                    secret=secret,
                ),
                max_age=365 * 24 * 60 * 60,
                **auth_cookie_options(request),
            )
            response.delete_cookie(CHALLENGE_COOKIE, path="/", secure=public_deployment, httponly=True, samesite="strict")
            return {"authenticated": True, "username": username}
        except ImportError as error:
            raise HTTPException(status_code=503, detail="Passkey support is not installed.") from error
        except (InvalidSignedValue, ValueError) as error:
            raise HTTPException(status_code=400, detail="Passkey sign-in could not be verified.") from error
        except HTTPException:
            raise
        except Exception as error:
            raise HTTPException(status_code=401, detail="Passkey sign-in could not be verified.") from error

    @app.get("/auth/passkey/public")
    def passkey_public_export(request: Request) -> dict[str, Any]:
        """Return only non-secret public passkey metadata for owner cross-device sync."""
        try:
            username, _hash, secret, _origin, _rp_id = auth_configuration()
        except AuthenticationConfigurationError:
            return {"configured": False, "public_record": None, "env_var": "ARTIFICIAL_HUMAN_OWNER_PASSKEY_JSON"}
        credential = _resolve_owner_passkey(request, owner_username=username, secret=secret)
        if not credential:
            return {"configured": False, "public_record": None, "env_var": "ARTIFICIAL_HUMAN_OWNER_PASSKEY_JSON"}
        record = export_passkey_public_record(
            username=credential["username"],
            credential_id=credential["credential_id"],
            credential_public_key=credential["credential_public_key"],
            sign_count=credential["sign_count"],
            label=str(credential.get("label") or "Aakash Siwach · Owner passkey"),
        )
        return {
            "configured": True,
            "public_record": record,
            "env_var": "ARTIFICIAL_HUMAN_OWNER_PASSKEY_JSON",
            "env_json": json.dumps(record, separators=(",", ":")),
        }

    @app.get("/identity/constitution")
    def get_identity_constitution() -> dict[str, Any]:
        return constitution_summary()

    @app.post("/identity/constitution/propose-pr", status_code=201)
    def propose_constitution_passkey_pr(request: Request) -> dict[str, Any]:
        """Package a reviewable diff saving non-secret owner passkey metadata into constitution.py."""
        try:
            username, _hash, secret, _origin, _rp_id = auth_configuration()
        except AuthenticationConfigurationError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        credential = _resolve_owner_passkey(request, owner_username=username, secret=secret)
        if not credential:
            raise HTTPException(
                status_code=400,
                detail="Register a Face / Windows Hello / device passkey on this browser first.",
            )
        public_record = export_passkey_public_record(
            username=credential["username"],
            credential_id=credential["credential_id"],
            credential_public_key=credential["credential_public_key"],
            sign_count=credential["sign_count"],
            label=str(credential.get("label") or "Aakash Siwach · Father/Owner Passkey"),
        )
        encoded_json = json.dumps(public_record, separators=(",", ":"))
        repo_root = Path(__file__).resolve().parents[2]
        const_path = repo_root / "src" / "artificial_human" / "identity" / "constitution.py"
        if not const_path.is_file():
            raise HTTPException(status_code=404, detail="Constitution source file not found.")
        original_text = const_path.read_text(encoding="utf-8")
        pattern = re.compile(r"(?m)^OWNER_PASSKEY_CREDENTIAL: str \| None = .*$")
        if not pattern.search(original_text):
            raise HTTPException(status_code=500, detail="Constitution passkey anchor missing.")
        replacement_line = f"OWNER_PASSKEY_CREDENTIAL: str | None = {encoded_json!r}"
        updated_text = pattern.sub(lambda _m: replacement_line, original_text, count=1)
        if updated_text == original_text:
            raise HTTPException(status_code=409, detail="Constitution already contains this public passkey.")
        diff_lines = list(
            difflib.unified_diff(
                original_text.splitlines(keepends=True),
                updated_text.splitlines(keepends=True),
                fromfile="a/src/artificial_human/identity/constitution.py",
                tofile="b/src/artificial_human/identity/constitution.py",
            )
        )
        diff = "diff --git a/src/artificial_human/identity/constitution.py b/src/artificial_human/identity/constitution.py\n" + "".join(diff_lines)
        base_revision = _resolve_repo_head(repo_root, None)
        proposal = SafeSelfDevelopment().propose(
            "Save owner WebAuthn public passkey descriptor in source constitution (no secrets or raw biometrics).",
            diff,
            ("ruff check .", "mypy src", "pytest -q"),
            base_revision=base_revision,
        )
        organism_ref = get_organism()
        organism_ref.learning_proposals.record(proposal)
        return {
            "created": True,
            "proposal": organism_ref.learning_proposals.list_entries()[0],
            "note": "Validated constitution PR proposal staged. Open it on GitHub via Create PR for owner review.",
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        # Render sets RENDER_GIT_COMMIT; the deploy pipeline compares it with the CI commit.
        commit = os.getenv("RENDER_GIT_COMMIT", "").strip()
        snap = runtime_organism.runtime.snapshot()
        runtime_ok = snap.state.value in {"running", "stopped", "paused"} and snap.health.value != "failed"
        account_ok = True
        if account_store is not None:
            try:
                account_store.is_registered("__healthcheck_probe__")
            except Exception:
                account_ok = False
        overall = "ok" if (runtime_ok and account_ok) else "degraded"
        return {
            "status": overall,
            "service": "artificial-human",
            "commit": commit if re.fullmatch(r"[0-9a-f]{40}", commit) else "unknown",
            "checks": {
                "runtime": snap.health.value,
                "runtime_state": snap.state.value,
                "account_store": "ok" if account_ok else "error",
            },
        }

    @app.get("/status")
    def status() -> dict[str, Any]:
        payload = get_organism().status()
        payload.pop("owner_id", None)
        return payload

    @app.get("/organism/capabilities")
    def organism_capabilities() -> dict[str, Any]:
        from artificial_human.capabilities import capability_report

        return capability_report(get_organism().persistence_status())

    @app.get("/runtime/status")
    def runtime_status() -> dict[str, object]:
        return runtime_organism.runtime.snapshot().as_dict()

    @app.post("/runtime/events", status_code=202)
    def submit_runtime_event(request: RuntimeEventRequest) -> dict[str, object]:
        event = SensoryEvent(
            Modality(request.modality),
            tuple(request.values),
            request.timestamp,
            request.confidence,
        )
        if not runtime_organism.runtime.submit_event(event):
            raise HTTPException(status_code=429, detail="runtime event queue is full or unavailable")
        return {
            "accepted": True,
            "pending_events": runtime_organism.runtime.snapshot().pending_events,
        }

    @app.post("/runtime/pause")
    def pause_runtime() -> dict[str, object]:
        runtime_organism.runtime.pause()
        return runtime_organism.runtime.snapshot().as_dict()

    @app.post("/runtime/resume")
    def resume_runtime() -> dict[str, object]:
        runtime_organism.runtime.resume()
        return runtime_organism.runtime.snapshot().as_dict()

    @app.post("/runtime/recover")
    async def recover_runtime() -> dict[str, Any]:
        """Recover runtime queue/state cleanly without clearing persisted consent/accounts."""
        snap = runtime_organism.runtime.snapshot()
        if snap.state.value == "paused":
            runtime_organism.runtime.resume()
            snap = runtime_organism.runtime.snapshot()
        if snap.state.value == "stopped":
            await runtime_organism.runtime.start()
        runtime_organism.organism_loop.resume()
        snap = runtime_organism.runtime.snapshot()
        return {
            "recovered": True,
            "state": snap.state.value,
            "health": snap.health.value,
            "pending_events": snap.pending_events,
        }

    @app.post("/runtime/development")
    def advance_runtime_development(request: DevelopmentalTimeRequest) -> dict[str, object]:
        try:
            return runtime_organism.runtime.advance_developmental_time(
                postnatal_units=request.postnatal_units,
            )
        except (ValueError, RuntimeError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.get("/monitor/overview")
    def monitor_overview() -> dict[str, Any]:
        """Read-only operational snapshot of the live organism; never returns prompts or memory content."""
        organism_ref = get_organism()
        organism_status = organism_ref.status()
        organism_status.pop("owner_id", None)
        loop_snap = organism_status.get("continuous_runtime", {}).get("organism", {})
        ae_snap = organism_ref.adaptive_evolution.snapshot()
        raw_updates = ae_snap.get("update_count", ae_snap.get("updates", 0))
        adaptive_updates = (
            raw_updates
            if isinstance(raw_updates, int) and not isinstance(raw_updates, bool)
            else 0
        )
        return {
            "observed_at": datetime.now().astimezone().isoformat(),
            "organism": organism_status,
            "cognitive_systems": organism_ref.cognitive_brain.architecture.status(),
            "learning_monitor": {
                "episodic_count": int(loop_snap.get("episodes", 0) or 0),
                "working_memory_count": int(
                    (loop_snap.get("working_memory") or {}).get("item_count", 0) or 0
                ),
                "associative_links": int(
                    (organism_status.get("associative_memory") or {}).get("association_count", 0) or 0
                ),
                "adaptive_updates": adaptive_updates,
                "distillable_patterns": len(organism_ref.adaptive_evolution.distillable_patterns()),
                "proposal_count": len(organism_ref.learning_proposals.list_entries()),
                "persistence_mode": organism_ref.persistence_status().get("mode", "volatile"),
            },
            "autonomy_milestones": organism_ref.autonomy.status()["milestones"],
            "unified_mind": {
                "metacognition": loop_snap.get("metacognition", {}),
                "social_cognition": loop_snap.get("social_cognition", {}),
                "interoception_affect": loop_snap.get("interoception_affect", {}),
                "executive": loop_snap.get("executive", {}),
                "lifecycle": loop_snap.get("lifecycle", {}),
                "allen_circuit": loop_snap.get("allen_circuit", {}),
            },
            "developmental_scorecard": {
                **organism_ref.semantic_graph.coverage_stats(),
                "procedural_skills": len(organism_ref.procedural_memory.list_skills()),
                "shared_events": len(organism_ref.learning_events.recent(limit=200)),
                "neural_checkpoint_stable": organism_ref.checkpoint_manager.capture(organism_ref.organism_loop).stability_ok,
            },
        }

    @app.get("/monitor/neural")
    def monitor_neural() -> dict[str, Any]:
        """Compact live neural telemetry; contains no prompts or memory records."""
        snapshot = runtime_organism.runtime.snapshot()
        organism = snapshot.organism
        neural = organism.get("neural", {})
        working = organism.get("working_memory", {})
        action = organism.get("action_selection", {})
        multi_region = organism.get("multi_region", {})
        activity_ctrl = organism.get("activity_controller", {})
        if not isinstance(neural, dict):
            neural = {}
        if not isinstance(working, dict):
            working = {}
        if not isinstance(action, dict):
            action = {}
        if not isinstance(multi_region, dict):
            multi_region = {}
        if not isinstance(activity_ctrl, dict):
            activity_ctrl = {}

        def count(value: object) -> int:
            return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0

        return {
            "observed_at": datetime.now().astimezone().isoformat(),
            "organism": {
                "continuous_runtime": {
                    "state": snapshot.state.value,
                    "health": snapshot.health.value,
                    "tick_count": snapshot.tick_count,
                    "organism": {
                        "neural": neural,
                        "multi_region": multi_region,
                        "activity_controller": activity_ctrl,
                        "observability": {
                            "episodic_memory_count": count(organism.get("episodes", 0)),
                            "working_memory_items": count(working.get("item_count", 0)),
                            "action_learning_updates": count(action.get("updates", 0)),
                        },
                    },
                },
            },
        }

    @app.get("/monitor/observatory")
    def monitor_observatory(request: Request) -> dict[str, Any]:
        """Return live real-telemetry Brain Observatory snapshot (no prompts or secrets)."""
        organism_ref = workspace_for(request)
        runtime_snap = organism_ref.runtime.snapshot()
        return organism_ref.observatory.snapshot(
            organism=organism_ref,
            runtime_snapshot=runtime_snap,
        )

    @app.post("/monitor/observatory/control-test")
    def run_observatory_control_test(request: Request) -> dict[str, Any]:
        """Run deterministic zero-input idle vs stimulus causal comparison without calling an LLM."""
        organism_ref = workspace_for(request)
        return organism_ref.observatory.run_causal_control_test(organism_ref)

    @app.post("/brain/evaluate-style")
    def brain_evaluate_style(payload: BrainEvaluationRequest) -> dict[str, Any]:
        organism_ref = get_organism()
        try:
            # Long-term memory is retrieved inside the cognitive cycle by the
            # owner-scoped, consent-filtered hybrid search.
            result = organism_ref.cognitive_brain.respond(
                owner_id=organism_ref.owner_id,
                query=payload.message,
                profile=organism_ref.identity,
                mode="style_clone",
            )
        except ProviderNotConfiguredError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ProviderRateLimitError as error:
            headers = (
                {"Retry-After": str(max(1, int(round(error.retry_after_seconds))))}
                if error.retry_after_seconds is not None
                else None
            )
            raise HTTPException(status_code=429, detail=str(error), headers=headers) from error
        except ProviderRequestError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {
            "answer": result.answer,
            "model": result.model,
            "mode": result.mode,
            "reference_metrics": evaluate_text_similarity(
                payload.reference_response, result.answer
            ),
            "recalled_memories": result.recalled_memories,
            "approved_demonstrations": result.demonstrations,
            "plan_steps": result.plan_steps,
            "conversation_saved": False,
            "evaluation_note": (
                "Lexical similarity is a surface-form proxy. It does not measure semantic "
                "correctness, identity, or whether the response reflects the owner's real decisions."
            ),
        }

    @app.get("/identity")
    def get_identity() -> dict[str, Any]:
        return asdict(get_organism().identity)

    @app.put("/identity")
    def update_identity(payload: IdentityUpdateRequest) -> dict[str, Any]:
        organism_ref = get_organism()
        profile = IdentityProfile(
            owner_id=organism_ref.owner_id,
            display_name=payload.display_name,
            description=payload.description,
            principles=tuple(payload.principles),
            boundaries=tuple(payload.boundaries),
            communication_preferences=payload.communication_preferences,
        )
        if organism_ref.identity_repository is None:
            raise HTTPException(
                status_code=409,
                detail="The source-code identity constitution is read-only in volatile runtime mode.",
            )
        try:
            organism_ref.identity_repository.save(profile)
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        organism_ref.identity = profile
        return asdict(profile)

    @app.get("/brain/cognition/status")
    def brain_cognition_status() -> dict[str, str]:
        return get_organism().cognitive_brain.architecture.status()

    def workspace_for(request: Request) -> ArtificialOrganism:
        username = getattr(request.state, "account_username", None)
        owner_name = os.getenv("ARTIFICIAL_HUMAN_AUTH_USERNAME", "").strip().casefold()
        if not username or account_store is None or (owner_name and username.casefold() == owner_name):
            return get_organism()
        key = username.casefold()
        workspaces: OrderedDict[str, ArtificialOrganism] = app.state.user_workspaces
        if key in workspaces:
            workspaces.move_to_end(key)
            return workspaces[key]
        settings = account_store.provider_settings(username)
        provider = (
            OpenAICompatibleProvider(ProviderSettings(**settings, allow_private_network=False))
            if settings
            else OpenAICompatibleProvider(
                ProviderSettings(
                    base_url="https://unconfigured.invalid/v1",
                    model="",
                    api_key="",
                    allow_private_network=False,
                )
            )
        )
        while len(workspaces) >= MAX_USER_WORKSPACES:
            _, evicted = workspaces.popitem(last=False)
            _close_workspace_provider(evicted)
        workspace = ArtificialOrganism(owner_id=f"user:{key}", brain_provider=provider)
        workspace.personal_memory = get_organism().personal_memory
        workspaces[key] = workspace
        return workspace

    @app.get("/brain/status")
    def brain_status(request: Request) -> dict[str, object]:
        status = dict(workspace_for(request).reasoning_status())
        providers, active_id = _list_actor_providers(request)
        active = next((item for item in providers if item["id"] == active_id), None)
        if active is not None:
            status["configured"] = True
            status["model"] = active["model"]
            status["base_url"] = active["base_url"]
            status["provider_kind"] = active["provider_kind"]
            status["active_label"] = active["label"]
            status["authentication_configured"] = active["api_key_saved"]
        status["providers"] = providers
        status["active_provider_id"] = active_id
        return status

    @app.get("/brain/sessions/{session_id}")
    def get_brain_session(session_id: str, request: Request) -> dict[str, Any]:
        organism_ref = workspace_for(request)
        return organism_ref.cognitive_brain.conversation_snapshot(organism_ref.owner_id, session_id)

    @app.delete("/brain/sessions/{session_id}")
    def clear_brain_session(session_id: str, request: Request) -> dict[str, bool]:
        organism_ref = workspace_for(request)
        cleared = organism_ref.cognitive_brain.clear_session(organism_ref.owner_id, session_id)
        return {"cleared": cleared}

    @app.post("/brain/respond")
    def brain_respond(payload: BrainRequest, request: Request) -> dict[str, Any]:
        organism_ref = workspace_for(request)
        actor, is_owner = _provider_actor(request)
        provider_candidates = _resolve_actor_provider_candidates(request, payload.provider_id)
        identity_enrollments = [
            item.content
            for item in organism_ref.memory.list(organism_ref.owner_id, limit=20)
            if item.metadata.get("identity_enrollment") is True
        ]
        personal_hits = organism_ref.personal_memory.retrieve_for_query(actor, payload.message, top_k=6)
        personal_citations = [
            {
                "memory_id": rec.memory_id,
                "category": rec.category,
                "fact_key": rec.fact_key,
                "source": rec.source,
                "epistemic_status": rec.epistemic_status,
                "version": rec.version,
            }
            for rec in personal_hits
        ]
        known_terms = tuple(organism_ref.semantic_graph.coverage_stats().get("topics", []))
        organism_ref.curiosity_engine.observe_text(payload.message, known_terms=known_terms)
        perception_summary = organism_ref.multimodal_hub.cognitive_context_summary()
        curiosity_prompt = organism_ref.curiosity_engine.next_question_if_appropriate(
            user_available=True,
            mark_asked=True,
        )
        personal_dicts = [rec.as_dict() for rec in personal_hits]
        social_dialogue = SocialDialoguePolicy.analyze_turn(
            query=payload.message,
            actor=actor,
            is_creator_owner=is_owner,
            personal_memories=personal_dicts,
            perception_summary=perception_summary,
            curiosity_candidate=curiosity_prompt,
        )
        github_record = _actor_github_record(actor)
        github_connected = bool(github_record)
        authorized_gh_repos = list(github_record.get("allowed_repos") or []) if github_record else []
        authorized_gh_login = str(github_record.get("account_login") or "") if github_record else None
        repo_report = inspect_live_repository(
            autonomy=organism_ref.autonomy,
            persistence_report=organism_ref.personal_memory_persistence_status(),
            provider_count=len(provider_candidates),
            github_connected=github_connected,
            owner_actor=is_owner,
            index_python_if_empty=False,
        )
        session_turns = (
            organism_ref.cognitive_brain.conversation_contexts.restore(
                organism_ref.owner_id, payload.session_id
            ).get("turns", [])
            if payload.session_id
            else []
        )
        turn_count = (len(session_turns) // 2) if isinstance(session_turns, list) else 0
        study_outcome_dict: dict[str, Any] | None = None
        study_intent = detect_study_intent(payload.message)
        if study_intent.has_study_intent:
            study_outcome = ingest_study_material(
                organism_ref,
                message=payload.message,
                actor=actor,
                is_owner=is_owner,
            )
            study_outcome_dict = study_outcome.as_dict()
        neural_hits = organism_ref.neural_knowledge.recall(payload.message, top_k=4)
        pm_persistence = organism_ref.personal_memory_persistence_status()
        active_consents = organism_ref.personal_memory.list_consents(actor, active_only=True)
        total_pm_records = len(organism_ref.personal_memory.inspect_memories(actor, limit=500))
        account_profile = build_account_chat_context(
            actor=actor,
            owner_actor=is_owner,
            account_store_active=account_store is not None,
            active_consent_count=len(active_consents),
            personal_memory_count=total_pm_records,
            encrypted_at_rest=bool(pm_persistence.get("encrypted_at_rest", False)),
        )
        repo_awareness_chat = {
            "repository": repo_report["repository"],
            "existing_files": repo_report["existing_files"],
            "missing_files": repo_report["missing_files"],
            "core_modules": repo_report.get("core_modules", []),
            "verified_gaps": repo_report["verified_gaps"],
        }
        ci_summary = repo_report.get("code_intelligence")
        if isinstance(ci_summary, dict):
            repo_awareness_chat["code_intelligence"] = {
                "python_files": ci_summary.get("python_files"),
                "total_symbols": ci_summary.get("total_symbols"),
            }
        session_context: dict[str, Any] = {
            "authenticated_actor": actor,
            "is_creator_owner": is_owner,
            "constitutional_creator": FOUNDER_NAME if is_owner else None,
            "creator_identity": organism_ref.creator_identity.as_dict(),
            "sky_identity": dict(ENTITY_SELF_MODEL),
            "account_profile": account_profile,
            "conversation_turn_count": turn_count,
            "identity_enrollments": identity_enrollments[:3],
            "recent_camera_perception": getattr(organism_ref, "last_vision_state", None),
            "recent_audition_perception": getattr(organism_ref, "last_audition_state", None),
            "multimodal_perception": perception_summary,
            "social_dialogue": social_dialogue,
            "curiosity_prompt": curiosity_prompt.as_dict() if curiosity_prompt else None,
            "personal_memories": personal_dicts[:4],
            "personal_memory_citations": personal_citations[:4],
            "neural_knowledge_recall": [h.as_dict() for h in neural_hits[:3]],
            "study_ingestion": study_outcome_dict,
            "authorized_github_login": authorized_gh_login,
            "authorized_github_repos": authorized_gh_repos,
            "repository_awareness": repo_awareness_chat,
            "capability_manifest": repo_report["capability_manifest"],
        }
        minimal_413_context: dict[str, Any] = {
            "authenticated_actor": actor,
            "is_creator_owner": is_owner,
            "constitutional_creator": FOUNDER_NAME if is_owner else None,
            "creator_identity": organism_ref.creator_identity.as_dict(),
            "sky_identity": dict(ENTITY_SELF_MODEL),
            "conversation_turn_count": turn_count,
            "personal_memories": personal_dicts[:2],
            "authorized_github_login": authorized_gh_login,
            "authorized_github_repos": authorized_gh_repos,
            "capability_manifest": repo_report["capability_manifest"],
        }

        def _is_payload_too_large(exc: Exception) -> bool:
            msg = str(exc).casefold()
            return "413" in msg or "payload too large" in msg or "request too large" in msg

        failed_providers: list[dict[str, Any]] = []
        provider_used: str | None = None
        result = None
        pre_runtime_org = organism_ref.runtime.snapshot().organism
        t_cycle_start = perf_counter()
        try:
            if not provider_candidates:
                try:
                    result = organism_ref.cognitive_brain.respond(
                        owner_id=organism_ref.owner_id,
                        query=payload.message,
                        profile=organism_ref.identity,
                        mode=payload.mode,
                        session_id=payload.session_id,
                        provider_override=None,
                        session_context=session_context,
                    )
                except ProviderRequestError as err:
                    if not _is_payload_too_large(err):
                        raise
                    result = organism_ref.cognitive_brain.respond(
                        owner_id=organism_ref.owner_id,
                        query=payload.message,
                        profile=organism_ref.identity,
                        mode=payload.mode,
                        session_id=payload.session_id,
                        provider_override=None,
                        session_context=minimal_413_context,
                        max_memories=2,
                        max_demonstrations=1,
                        compact_mode=True,
                    )
            else:
                last_rate_limit: ProviderRateLimitError | None = None
                last_request_error: ProviderRequestError | None = None
                for cand in provider_candidates:
                    try:
                        result = organism_ref.cognitive_brain.respond(
                            owner_id=organism_ref.owner_id,
                            query=payload.message,
                            profile=organism_ref.identity,
                            mode=payload.mode,
                            session_id=payload.session_id,
                            provider_override=cand["client"],
                            session_context=session_context,
                        )
                        provider_used = cand["provider_id"]
                        break
                    except ProviderRateLimitError as err:
                        cooldown_s = max(1.0, min(60.0, float(err.retry_after_seconds or 15.0)))
                        app.state.provider_cooldowns[(actor.casefold(), cand["provider_id"])] = (
                            monotonic() + cooldown_s
                        )
                        failed_providers.append({
                            "provider_id": cand["provider_id"],
                            "label": cand["label"],
                            "model": cand["model"],
                            "status_code": 429,
                            "reason": str(err),
                            "retry_after_seconds": err.retry_after_seconds,
                        })
                        last_rate_limit = err
                    except ProviderRequestError as err:
                        if _is_payload_too_large(err):
                            try:
                                result = organism_ref.cognitive_brain.respond(
                                    owner_id=organism_ref.owner_id,
                                    query=payload.message,
                                    profile=organism_ref.identity,
                                    mode=payload.mode,
                                    session_id=payload.session_id,
                                    provider_override=cand["client"],
                                    session_context=minimal_413_context,
                                    max_memories=2,
                                    max_demonstrations=1,
                                    compact_mode=True,
                                )
                                provider_used = cand["provider_id"]
                                break
                            except ProviderRateLimitError as retry_rl:
                                cooldown_s = max(
                                    1.0, min(60.0, float(retry_rl.retry_after_seconds or 15.0))
                                )
                                app.state.provider_cooldowns[(actor.casefold(), cand["provider_id"])] = (
                                    monotonic() + cooldown_s
                                )
                                failed_providers.append({
                                    "provider_id": cand["provider_id"],
                                    "label": cand["label"],
                                    "model": cand["model"],
                                    "status_code": 429,
                                    "reason": str(retry_rl),
                                    "retry_after_seconds": retry_rl.retry_after_seconds,
                                })
                                last_rate_limit = retry_rl
                                continue
                            except ProviderRequestError as retry_err:
                                err = retry_err
                        failed_providers.append({
                            "provider_id": cand["provider_id"],
                            "label": cand["label"],
                            "model": cand["model"],
                            "status_code": 413 if _is_payload_too_large(err) else 502,
                            "reason": str(err),
                        })
                        last_request_error = err
                if result is None:
                    if last_rate_limit is not None:
                        names = ", ".join(item["provider_id"] for item in failed_providers)
                        raise ProviderRateLimitError(
                            f"Reasoning provider rate limit reached across [{names}]: {last_rate_limit}",
                            retry_after_seconds=last_rate_limit.retry_after_seconds,
                        ) from last_rate_limit
                    if last_request_error is not None:
                        raise last_request_error
                    raise ProviderNotConfiguredError("No reasoning provider is configured for this actor.")
        except ProviderNotConfiguredError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ProviderRateLimitError as error:
            headers = (
                {"Retry-After": str(max(1, int(round(error.retry_after_seconds))))}
                if error.retry_after_seconds is not None
                else None
            )
            raise HTTPException(status_code=429, detail=str(error), headers=headers) from error
        except ProviderRequestError as error:
            if _is_payload_too_large(error):
                raise HTTPException(
                    status_code=413,
                    detail="Prompt exceeded the active provider context budget even after compacting. "
                    "Start a fresh session or select a higher-limit model/provider.",
                ) from error
            raise HTTPException(status_code=502, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        assert result is not None
        cycle_latency_ms = (perf_counter() - t_cycle_start) * 1000.0
        post_runtime_org = organism_ref.runtime.snapshot().organism
        learned_in_turn = (
            len(study_outcome_dict.get("learned_concepts") or [])
            if isinstance(study_outcome_dict, dict) and study_outcome_dict.get("executed")
            else 0
        )
        observatory_cycle = organism_ref.observatory.record_cycle(
            mode=result.mode,
            latency_ms=cycle_latency_ms,
            model_used=result.model,
            pre_runtime=pre_runtime_org,
            post_runtime=post_runtime_org,
            cognitive_trace=result.cognitive_trace,
            recalled_count=len(result.recalled_memories),
            personal_recalled_count=len(personal_hits),
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            neural_knowledge_hits=len(neural_hits),
            study_concepts_learned=learned_in_turn,
        )
        safe_user_turn, _ = redact_sensitive_secrets(payload.message)
        safe_assistant_turn, _ = redact_sensitive_secrets(result.answer)
        saved_personal_turns = organism_ref.personal_memory.ingest_conversation_turn(
            actor,
            user_message=safe_user_turn,
            assistant_reply=safe_assistant_turn,
            session_id=result.session_id,
        )
        return {
            "answer": result.answer,
            "model": result.model,
            "mode": result.mode,
            "recalled_memories": result.recalled_memories,
            "approved_demonstrations": result.demonstrations,
            "plan_steps": result.plan_steps,
            "cognitive_trace": result.cognitive_trace,
            "working_memory_session": result.session_id,
            "working_memory_persisted": False,
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
            },
            "conversation_saved": bool(saved_personal_turns),
            "personal_memory_saved": len(saved_personal_turns),
            "personal_memory_citations": personal_citations,
            "neural_knowledge_hits": len(neural_hits),
            "study_ingestion": study_outcome_dict,
            "observatory_cycle": observatory_cycle.as_dict(),
            "curiosity_prompt": curiosity_prompt.as_dict() if curiosity_prompt else None,
            "perception_health": perception_summary["health"],
            "provider_used": provider_used,
            "fallback_triggered": bool(failed_providers),
            "failed_providers": failed_providers,
            "repository_awareness": {
                "repository": repo_report["repository"],
                "verified_gaps_count": len(repo_report["verified_gaps"]),
                "capability_manifest": repo_report["capability_manifest"],
            },
        }


    @app.post("/identity/enrollment", status_code=201)
    def create_identity_enrollment(payload: IdentityEnrollmentRequest) -> dict[str, Any]:
        """Store only the owner's explicit text assertion; no image payload is accepted."""
        if not payload.asserted_identity or not payload.consent_confirmed:
            raise HTTPException(status_code=400, detail="Explicit owner identity assertion and dedicated consent are required.")
        organism_ref = get_organism()
        identity_grant = None
        memory_grant = None
        record = None
        try:
            identity_grant = organism_ref.memory.grant_consent(organism_ref.owner_id, "identity_enrollment")
            memory_grant = organism_ref.memory.grant_consent(organism_ref.owner_id, "personal_memory")
            description = payload.description.strip()
            content = f"Owner-asserted identity: {payload.display_name.strip()}."
            if description:
                content += f" Owner-provided description: {description}"
            record, outcome = organism_ref.long_term_memory.add(
                owner_id=organism_ref.owner_id, kind=MemoryKind.SEMANTIC,
                content=content, source="local_camera_owner_assertion",
                consent_id=memory_grant.id,
                metadata={"identity_enrollment": True, "identity_consent_id": identity_grant.id,
                          "identity_asserted_by_owner": True, "visual_inference_used": False,
                          "camera_frame_uploaded": False, "camera_frame_stored": False},
                fact_key="owner.identity", epistemic_status="asserted",
            )
            organism_ref.cognitive_memory.ingest(record)
        except (ConsentRequiredError, ValueError) as error:
            if record is not None:
                organism_ref.memory.delete(organism_ref.owner_id, record.id)
            if memory_grant is not None:
                organism_ref.memory.revoke_consent(organism_ref.owner_id, memory_grant.id)
            if identity_grant is not None:
                organism_ref.memory.revoke_consent(organism_ref.owner_id, identity_grant.id)
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {**_memory_payload(record), "identity_consent_id": identity_grant.id,
                "memory_consent_id": memory_grant.id, "index": _index_payload(outcome),
                "image_processed": False}

    @app.get("/identity/enrollment")
    def list_identity_enrollments() -> list[dict[str, Any]]:
        organism_ref = get_organism()
        return [_memory_payload(item) for item in organism_ref.memory.list(organism_ref.owner_id, limit=500)
                if item.metadata.get("identity_enrollment") is True]

    @app.delete("/identity/enrollment/{memory_id}")
    def delete_identity_enrollment(memory_id: str) -> dict[str, bool]:
        organism_ref = get_organism()
        try:
            record = organism_ref.memory.get(organism_ref.owner_id, memory_id)
        except MemoryNotFoundError as error:
            raise HTTPException(status_code=404, detail="Identity enrollment not found.") from error
        if record.metadata.get("identity_enrollment") is not True:
            raise HTTPException(status_code=404, detail="Identity enrollment not found.")
        identity_consent_id = record.metadata.get("identity_consent_id")
        organism_ref.memory.delete(organism_ref.owner_id, memory_id)
        organism_ref.cognitive_memory.forget_consent(organism_ref.owner_id, record.consent_id)
        organism_ref.cognitive_brain.clear_owner_sessions(organism_ref.owner_id)
        organism_ref.sleep.clear_consent(organism_ref.owner_id, record.consent_id)
        organism_ref.schema_extraction.clear_consent(organism_ref.owner_id, record.consent_id)
        organism_ref.memory.revoke_consent(organism_ref.owner_id, record.consent_id)
        if isinstance(identity_consent_id, str):
            organism_ref.memory.revoke_consent(organism_ref.owner_id, identity_consent_id)
        return {"deleted": True}

    @app.post("/consents", status_code=201)
    def grant_consent(payload: ConsentRequest) -> dict[str, Any]:
        try:
            grant = get_organism().memory.grant_consent(get_organism().owner_id, payload.purpose)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {
            "id": grant.id, "owner_id": grant.owner_id, "purpose": grant.purpose,
            "active": grant.active, "created_at": grant.created_at,
        }

    @app.delete("/consents/{consent_id}")
    def revoke_consent(consent_id: str) -> dict[str, bool]:
        organism_ref = get_organism()
        linked_identity_records = [
            item for item in organism_ref.memory.list(organism_ref.owner_id, limit=500)
            if item.metadata.get("identity_consent_id") == consent_id
            and item.metadata.get("identity_enrollment") is True
        ]
        changed = organism_ref.memory.revoke_consent(organism_ref.owner_id, consent_id)
        if not changed:
            raise HTTPException(status_code=404, detail="Active consent not found")
        organism_ref.cognitive_memory.forget_consent(organism_ref.owner_id, consent_id)
        organism_ref.cognitive_brain.clear_owner_sessions(organism_ref.owner_id)
        organism_ref.sleep.clear_consent(organism_ref.owner_id, consent_id)
        organism_ref.schema_extraction.clear_consent(organism_ref.owner_id, consent_id)
        for record in linked_identity_records:
            organism_ref.memory.delete(organism_ref.owner_id, record.id)
            organism_ref.memory.revoke_consent(organism_ref.owner_id, record.consent_id)
            organism_ref.cognitive_memory.forget_consent(organism_ref.owner_id, record.consent_id)
            organism_ref.sleep.clear_consent(organism_ref.owner_id, record.consent_id)
            organism_ref.schema_extraction.clear_consent(organism_ref.owner_id, record.consent_id)
        return {"revoked": True}

    @app.post("/knowledge/research/assimilate")
    def assimilate_brain_research(payload: ProfileAssimilationRequest) -> dict[str, Any]:
        organism_ref = get_organism()
        research_path = Path(__file__).resolve().parents[2] / "knowledge" / "research" / "brain_research.json"
        if not research_path.is_file():
            raise HTTPException(status_code=404, detail="Research learning source is unavailable.")
        try:
            report = assimilate_research(
                organism_ref, research_path, consent_id=payload.consent_id
            )
            for memory_id in report.memory_ids:
                try:
                    organism_ref.cognitive_memory.ingest(
                        organism_ref.memory.get(organism_ref.owner_id, memory_id)
                    )
                except (KeyError, ValueError):
                    continue
        except ConsentRequiredError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        except (OSError, ValueError, KeyError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {
            "status": "assimilated",
            "assimilated": report.assimilated,
            "unchanged": report.unchanged,
            "indexed": report.indexed,
            "index_skipped_or_failed": report.index_skipped_or_failed,
            "memory_ids": list(report.memory_ids),
            "memory_is_volatile": organism_ref.volatile_runtime,
            "note": "Research concepts are stored in the configured organism memory backend; persistence depends on the selected backend and its storage volume.",
        }

    @app.post("/knowledge/profile/assimilate")
    def assimilate_owner_profile(payload: ProfileAssimilationRequest) -> dict[str, Any]:
        organism_ref = get_organism()
        profile_path = Path(__file__).resolve().parents[2] / "knowledge" / "profile" / "professional.json"
        if not profile_path.is_file():
            raise HTTPException(status_code=404, detail="Owner profile learning source is unavailable.")
        try:
            report = assimilate_profile(
                organism_ref, profile_path, consent_id=payload.consent_id
            )
            # Keep the organism's fast associative working layer in sync with learned records.
            for memory_id in report.memory_ids:
                try:
                    organism_ref.cognitive_memory.ingest(
                        organism_ref.memory.get(organism_ref.owner_id, memory_id)
                    )
                except (KeyError, ValueError):
                    continue
        except ConsentRequiredError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {
            "status": "assimilated",
            "assimilated": report.assimilated,
            "unchanged": report.unchanged,
            "indexed": report.indexed,
            "index_skipped_or_failed": report.index_skipped_or_failed,
            "memory_ids": list(report.memory_ids),
            "memory_is_volatile": organism_ref.volatile_runtime,
            "note": "Knowledge is stored in the configured organism memory backend; persistence depends on the selected backend and its storage volume.",
        }

    @app.post("/memories", status_code=201)
    def add_memory(payload: MemoryRequest) -> dict[str, Any]:
        organism_ref = get_organism()
        try:
            record, outcome = organism_ref.long_term_memory.add(
                owner_id=organism_ref.owner_id, kind=payload.kind,
                content=payload.content, source=payload.source,
                consent_id=payload.consent_id, metadata=payload.metadata,
                occurred_at=payload.occurred_at, valid_from=payload.valid_from,
                valid_to=payload.valid_to, fact_key=payload.fact_key,
                epistemic_status=payload.epistemic_status,
            )
            try:
                organism_ref.cognitive_memory.ingest(record)
            except ValueError:
                organism_ref.memory.delete(organism_ref.owner_id, record.id)
                raise
        except ConsentRequiredError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {**_memory_payload(record), "index": _index_payload(outcome)}

    @app.get("/memories")
    def list_memories(limit: int = 100) -> list[dict[str, Any]]:
        try:
            records = get_organism().memory.list(get_organism().owner_id, limit=limit)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return [_memory_payload(item) for item in records]

    @app.get("/memories/export")
    def export_memories() -> list[dict[str, Any]]:
        return get_organism().memory.export(get_organism().owner_id)

    @app.post("/memories/search")
    def search_memories(payload: MemorySearchRequest) -> dict[str, Any]:
        organism_ref = get_organism()
        engine = organism_ref.long_term_memory.search_engine
        try:
            start, end = _optional_time(payload.start), _optional_time(payload.end)
            filters = SearchFilters(
                kinds=tuple(payload.kinds),
                time_range=TimeRange(start, end) if start or end else None,
                valid_at=_optional_time(payload.valid_at),
                known_at=_optional_time(payload.known_at),
                source_prefix=payload.source_prefix, fact_key=payload.fact_key,
                metadata=payload.metadata, include_superseded=payload.include_superseded,
            )
            response = engine.search(
                organism_ref.owner_id, payload.query, top_k=payload.top_k, filters=filters,
                config=replace(engine.config, use_temporal_intent=payload.infer_temporal_intent),
                reference_time=_optional_time(payload.reference_time),
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        explanation = response.explain()
        return {
            "strategy": response.strategy,
            "results": [
                {
                    "rank": item.rank,
                    "score": item.score,
                    "memory": _memory_payload(
                        item.memory, include_content=payload.include_content
                    ),
                    "explanation": item.explanation,
                }
                for item in response.results
            ],
            "temporal_query": explanation["temporal_query"],
            "filters": explanation["filters"],
            "semantic": explanation["semantic"],
            "reference_time": explanation["reference_time"],
            "candidate_count": response.candidate_count,
        }

    @app.get("/memories/timeline")
    def memory_timeline(
        start: str | None = None, end: str | None = None, valid_at: str | None = None,
        known_at: str | None = None, kind: MemoryKind | None = None, limit: int = 100,
    ) -> list[dict[str, Any]]:
        organism_ref = get_organism()
        try:
            start_time, end_time = _optional_time(start), _optional_time(end)
            entries = organism_ref.long_term_memory.search_engine.timeline(
                organism_ref.owner_id,
                filters=SearchFilters(
                    kinds=(kind,) if kind else (),
                    time_range=(
                        TimeRange(start_time, end_time) if start_time or end_time else None
                    ),
                    valid_at=_optional_time(valid_at), known_at=_optional_time(known_at),
                ),
                limit=limit,
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return [
            {"memory": _memory_payload(record), "temporal": profile.as_dict()}
            for record, profile in entries
        ]

    @app.get("/memories/index/status")
    def memory_index_status() -> dict[str, Any]:
        organism_ref = get_organism()
        return organism_ref.long_term_memory.status(organism_ref.owner_id)

    @app.post("/memories/index/rebuild")
    def rebuild_memory_index(payload: ReindexRequest | None = None) -> dict[str, Any]:
        organism_ref = get_organism()
        report = organism_ref.long_term_memory.reindex(
            organism_ref.owner_id, full=bool(payload and payload.full)
        )
        return {
            **report.as_dict(),
            "status": organism_ref.long_term_memory.status(organism_ref.owner_id),
        }

    @app.get("/memories/{memory_id}")
    def inspect_memory(memory_id: str) -> dict[str, Any]:
        organism_ref = get_organism()
        repository = organism_ref.memory
        try:
            record = repository.get(organism_ref.owner_id, memory_id)
            chain = repository.version_chain(organism_ref.owner_id, memory_id)
        except MemoryNotFoundError as error:
            raise HTTPException(status_code=404, detail="Memory not found") from error
        info = organism_ref.long_term_memory.index.model_info()
        indexed = info is not None and memory_id in repository.embeddings(
            organism_ref.owner_id, info.space, [memory_id]
        )
        return {
            "memory": _memory_payload(record),
            "versions": [_memory_payload(item) for item in chain],
            "links": [
                _link_payload(link) for link in repository.links(organism_ref.owner_id)
                if memory_id in (link.from_memory_id, link.to_memory_id)
            ],
            "semantic_index": {"indexed": indexed, "space": info.space if info else None},
        }

    @app.patch("/memories/{memory_id}")
    def correct_memory(memory_id: str, payload: MemoryCorrectionRequest) -> dict[str, Any]:
        organism_ref = get_organism()
        changes = payload.model_dump(exclude_unset=True)
        for required in ("content", "epistemic_status"):
            if required in changes and changes[required] is None:
                raise HTTPException(status_code=400, detail=f"{required} cannot be null")
        try:
            record, outcome = organism_ref.long_term_memory.correct(
                organism_ref.owner_id, memory_id, **changes
            )
        except MemoryNotFoundError as error:
            raise HTTPException(status_code=404, detail="Memory not found") from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        organism_ref.cognitive_memory.forget_source(memory_id)
        organism_ref.cognitive_memory.ingest(record)
        organism_ref.cognitive_brain.clear_owner_sessions(organism_ref.owner_id)
        organism_ref.sleep.forget_memory(organism_ref.owner_id, memory_id)
        organism_ref.schema_extraction.forget_memory(organism_ref.owner_id, memory_id)
        return {**_memory_payload(record), "index": _index_payload(outcome)}

    @app.post("/memories/{memory_id}/supersede", status_code=201)
    def supersede_memory(memory_id: str, payload: SupersedeRequest) -> dict[str, Any]:
        organism_ref = get_organism()
        try:
            record, link, outcome = organism_ref.long_term_memory.supersede(
                owner_id=organism_ref.owner_id, memory_id=memory_id, kind=payload.kind,
                content=payload.content, source=payload.source, consent_id=payload.consent_id,
                metadata=payload.metadata, occurred_at=payload.occurred_at,
                valid_from=payload.valid_from, valid_to=payload.valid_to,
                epistemic_status=payload.epistemic_status, note=payload.note,
            )
        except MemoryNotFoundError as error:
            raise HTTPException(status_code=404, detail="Memory not found") from error
        except ConsentRequiredError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        organism_ref.cognitive_memory.forget_source(memory_id)
        organism_ref.cognitive_memory.ingest(record)
        organism_ref.cognitive_brain.clear_owner_sessions(organism_ref.owner_id)
        organism_ref.sleep.forget_memory(organism_ref.owner_id, memory_id)
        organism_ref.schema_extraction.forget_memory(organism_ref.owner_id, memory_id)
        return {
            "memory": _memory_payload(record),
            "supersedes": memory_id,
            "link": _link_payload(link),
            "index": _index_payload(outcome),
        }

    @app.post("/memories/{memory_id}/contradictions", status_code=201)
    def record_contradiction(memory_id: str, payload: ContradictionRequest) -> dict[str, Any]:
        organism_ref = get_organism()
        try:
            link = organism_ref.memory.link_contradiction(
                organism_ref.owner_id, memory_id, payload.other_memory_id, note=payload.note
            )
        except MemoryNotFoundError as error:
            raise HTTPException(status_code=404, detail="Memory not found") from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        organism_ref.sleep.forget_memory(organism_ref.owner_id, memory_id)
        organism_ref.sleep.forget_memory(organism_ref.owner_id, payload.other_memory_id)
        organism_ref.schema_extraction.forget_memory(organism_ref.owner_id, memory_id)
        organism_ref.schema_extraction.forget_memory(organism_ref.owner_id, payload.other_memory_id)
        return _link_payload(link)

    @app.post("/memories/{memory_id}/associations", status_code=201)
    def create_memory_association(
        memory_id: str, payload: MemoryAssociationRequest
    ) -> dict[str, Any]:
        organism_ref = get_organism()
        try:
            edge = organism_ref.memory.associate(
                organism_ref.owner_id, memory_id, payload.other_memory_id,
                relation=payload.relation, strength=payload.strength,
                context_id=payload.context_id, consent_id=payload.consent_id,
            )
        except (MemoryNotFoundError, KeyError) as error:
            raise HTTPException(status_code=404, detail="Memory not found or not visible") from error
        except ConsentRequiredError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return asdict(edge)

    @app.get("/memories/{memory_id}/associations")
    def list_memory_associations(
        memory_id: str, context_id: str | None = Query(default=None, max_length=128),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        organism_ref = get_organism()
        try:
            organism_ref.memory.get(organism_ref.owner_id, memory_id)
        except MemoryNotFoundError as error:
            raise HTTPException(status_code=404, detail="Memory not found") from error
        edges = organism_ref.memory.associations(
            organism_ref.owner_id, memory_id=memory_id,
            context_id=context_id, limit=limit,
        )
        return {"memory_id": memory_id, "associations": [asdict(edge) for edge in edges]}

    @app.delete("/memories/{memory_id}")
    def delete_memory(memory_id: str) -> dict[str, bool]:
        deleted = get_organism().memory.delete(get_organism().owner_id, memory_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Memory not found")
        organism_ref = get_organism()
        organism_ref.cognitive_memory.forget_source(memory_id)
        organism_ref.cognitive_brain.clear_owner_sessions(organism_ref.owner_id)
        organism_ref.sleep.forget_memory(organism_ref.owner_id, memory_id)
        organism_ref.schema_extraction.forget_memory(organism_ref.owner_id, memory_id)
        return {"deleted": True}

    @app.delete("/memories")
    def erase_memories() -> dict[str, int]:
        organism_ref = get_organism()
        count = organism_ref.memory.erase_owner(organism_ref.owner_id)
        organism_ref.cognitive_memory.forget_owner(organism_ref.owner_id)
        sessions_cleared = organism_ref.cognitive_brain.clear_owner_sessions(
            organism_ref.owner_id
        )
        organism_ref.sleep.clear_owner(organism_ref.owner_id)
        organism_ref.schema_extraction.clear_owner(organism_ref.owner_id)
        return {"deleted": count, "sessions_cleared": sessions_cleared}

    @app.post("/training/examples", status_code=201)
    def add_training_example(payload: TrainingExampleRequest) -> dict[str, Any]:
        organism_ref = get_organism()
        try:
            example = organism_ref.learning.capture(
                owner_id=organism_ref.owner_id,
                task_category=payload.task_category,
                input_text=payload.input_text,
                target_text=payload.target_text,
                source=payload.source,
                consent_id=payload.consent_id,
            )
        except ConsentRequiredError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {
            "id": example.id,
            "task_category": example.task_category,
            "input_text": example.input_text,
            "target_text": example.target_text,
            "source": example.source,
            "status": example.status,
            "created_at": example.created_at,
        }

    @app.get("/training/examples")
    def list_training_examples(status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        organism_ref = get_organism()
        try:
            examples = organism_ref.learning.examples(
                organism_ref.owner_id, status=status, limit=limit
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return [
            {
                "id": item.id,
                "task_category": item.task_category,
                "input_text": item.input_text,
                "target_text": item.target_text,
                "source": item.source,
                "status": item.status,
                "reviewer": item.reviewer,
                "review_note": item.review_note,
                "created_at": item.created_at,
            }
            for item in examples
        ]

    @app.post("/training/examples/{example_id}/review")
    def review_training_example(
        example_id: str, payload: TrainingReviewRequest
    ) -> dict[str, str]:
        organism_ref = get_organism()
        try:
            organism_ref.learning.review(
                owner_id=organism_ref.owner_id,
                example_id=example_id,
                decision=payload.decision,
                reviewer=organism_ref.owner_id,
                note=payload.note,
            )
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="Pending example not found or its learning consent is inactive",
            ) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"id": example_id, "status": payload.decision}

    @app.delete("/training/examples/{example_id}")
    def delete_training_example(example_id: str) -> dict[str, bool]:
        organism_ref = get_organism()
        deleted = organism_ref.memory.delete_training_example(
            organism_ref.owner_id, example_id
        )
        if not deleted:
            raise HTTPException(status_code=404, detail="Training example not found")
        organism_ref.cognitive_brain.clear_owner_sessions(organism_ref.owner_id)
        return {"deleted": True}

    @app.get("/training/corpus")
    def export_training_corpus() -> dict[str, Any]:
        organism_ref = get_organism()
        examples = organism_ref.learning.export_approved_corpus(organism_ref.owner_id)
        return {
            "count": len(examples),
            "format": "supervised-json-records",
            "note": "Approved examples only; exporting does not fine-tune a model.",
            "examples": examples,
        }

    @app.post("/signals/evaluate")
    def evaluate_signal(payload: SignalRequest) -> dict[str, Any]:
        return get_organism().evaluate_health(payload.name, payload.value, payload.source)

    @app.get("/incidents")
    def incidents() -> list[dict[str, Any]]:
        return [
            {
                "id": item.id, "signal": item.signal.name, "value": item.signal.value,
                "severity": item.severity.value, "summary": item.summary,
                "created_at": item.created_at.isoformat(),
            }
            for item in get_organism().immune.incidents()
        ]

    @app.get("/repairs")
    def repairs() -> list[dict[str, Any]]:
        return [
            {
                "id": item.id, "incident_id": item.incident_id, "summary": item.summary,
                "steps": item.steps, "safety_checks": item.safety_checks, "status": item.status,
            }
            for item in get_organism().regeneration.list()
        ]

    @app.post("/repairs/{proposal_id}/approve")
    def approve_repair(proposal_id: str) -> dict[str, Any]:
        try:
            item = get_organism().regeneration.approve(
                proposal_id, reviewer=get_organism().owner_id
            )
        except KeyError as error:
            raise HTTPException(status_code=404, detail="Proposal not found") from error
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return {"id": item.id, "status": item.status, "summary": item.summary}

    @app.post("/plans")
    def create_plan(payload: PlanRequest) -> dict[str, Any]:
        try:
            plan = get_organism().brain.plan(payload.goal)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {
            "id": plan.id, "goal": plan.goal, "note": plan.note,
            "steps": [
                {"id": step.id, "description": step.description, "requires_approval": step.requires_approval}
                for step in plan.steps
            ],
        }

    @app.post("/knowledge/schemas/preview")
    def preview_knowledge_schemas() -> dict[str, Any]:
        organism_ref = get_organism()
        proposals = organism_ref.schema_extraction.prepare_from_episodes(
            owner_id=organism_ref.owner_id,
            context_prefix=organism_ref.cognitive_brain.episodic_context_prefix(
                organism_ref.owner_id
            ),
            episodic_memory=organism_ref.cognitive_brain.architecture.episodic_memory,
            repository=organism_ref.memory,
        )
        return {
            "proposals": [
                {
                    "id": item.id,
                    "event_types": item.event_types,
                    "source_sequences": item.source_sequences,
                    "source_memory_ids": item.source_memory_ids,
                    "schema": item.schema,
                    "support_count": item.support_count,
                    "summary": item.summary,
                    "status": item.status,
                    "created_at": item.created_at,
                }
                for item in proposals
            ],
            "reason": None if proposals else (
                "No owner-annotated ordered event schema recurred across distinct sessions."
            ),
            "status": organism_ref.schema_extraction.snapshot(organism_ref.owner_id),
            "metadata_contract": {
                "event_type": "required owner-authored slug in memory metadata",
                "attributes": "optional primitive-valued object; sensitive keys are excluded",
            },
        }

    @app.get("/knowledge/schemas/proposals")
    def list_knowledge_schema_proposals(
        status: Literal["pending_review", "approved", "rejected"] | None = None,
        limit: int = Query(default=50, ge=1, le=100),
    ) -> dict[str, Any]:
        organism_ref = get_organism()
        proposals = organism_ref.schema_extraction.list_proposals(
            organism_ref.owner_id, status=status, limit=limit
        )
        return {
            "proposals": [
                {
                    "id": item.id,
                    "event_types": item.event_types,
                    "source_sequences": item.source_sequences,
                    "source_memory_ids": item.source_memory_ids,
                    "schema": item.schema,
                    "support_count": item.support_count,
                    "summary": item.summary,
                    "status": item.status,
                    "created_at": item.created_at,
                    "reviewed_at": item.reviewed_at,
                    "review_note": item.review_note,
                    "schema_memory_id": item.schema_memory_id,
                }
                for item in proposals
            ],
            "status": organism_ref.schema_extraction.snapshot(organism_ref.owner_id),
        }

    @app.post("/knowledge/schemas/proposals/{proposal_id}/review")
    def review_knowledge_schema_proposal(
        proposal_id: str, payload: SchemaReviewRequest
    ) -> dict[str, Any]:
        organism_ref = get_organism()
        owner_id = organism_ref.owner_id
        try:
            stored_memory: dict[str, Any] | None = None
            if payload.decision == "approved":
                def persist_schema(proposal: SchemaProposal, consent_id: str) -> str:
                    nonlocal stored_memory
                    record, outcome = organism_ref.long_term_memory.add_schema_memory(
                        owner_id=owner_id,
                        source_sequences=proposal.source_sequences,
                        event_types=proposal.event_types,
                        schema=proposal.schema,
                        content=proposal.summary,
                        source=f"owner-approved schema extraction:{proposal.id}",
                        consent_id=consent_id,
                        metadata={
                            "schema_proposal_id": proposal.id,
                            "schema_support_count": proposal.support_count,
                            "reviewer_role": "owner",
                            "review_note": payload.note,
                        },
                    )
                    stored_memory = {
                        **_memory_payload(record),
                        "index": _index_payload(outcome),
                    }
                    return record.id

                reviewed, _ = organism_ref.schema_extraction.approve_with(
                    owner_id,
                    proposal_id,
                    reviewer=owner_id,
                    note=payload.note,
                    persist=persist_schema,
                )
            else:
                reviewed = organism_ref.schema_extraction.review(
                    owner_id,
                    proposal_id,
                    decision="rejected",
                    reviewer=owner_id,
                    note=payload.note,
                )
        except KeyError as error:
            raise HTTPException(status_code=404, detail="Schema proposal not found") from error
        except MemoryNotFoundError as error:
            raise HTTPException(
                status_code=409, detail="One or more schema source memories are unavailable"
            ) from error
        except ConsentRequiredError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return {
            "proposal": {
                "id": reviewed.id,
                "status": reviewed.status,
                "reviewed_at": reviewed.reviewed_at,
                "review_note": reviewed.review_note,
                "schema_memory_id": reviewed.schema_memory_id,
            },
            "memory": stored_memory,
        }

    @app.post("/sleep/preview")
    def sleep_preview() -> dict[str, Any]:
        organism_ref = get_organism()
        proposals = organism_ref.sleep.prepare_from_episodes(
            owner_id=organism_ref.owner_id,
            context_prefix=organism_ref.cognitive_brain.episodic_context_prefix(
                organism_ref.owner_id
            ),
            episodic_memory=organism_ref.cognitive_brain.architecture.episodic_memory,
            repository=organism_ref.memory,
        )
        payloads = [
            {
                "id": item.id,
                "source_memory_ids": item.source_memory_ids,
                "summary": item.summary,
                "recurrence_count": item.recurrence_count,
                "status": item.status,
                "created_at": item.created_at,
            }
            for item in proposals
        ]
        return {
            "proposals": payloads,
            "proposal": payloads[0] if payloads else None,
            "reason": None if payloads else (
                "No adjacent episodic pattern was repeated across enough distinct sessions."
            ),
            "status": organism_ref.sleep.snapshot(organism_ref.owner_id),
        }

    @app.get("/sleep/proposals")
    def list_sleep_proposals(
        status: Literal["pending_review", "approved", "rejected"] | None = None,
        limit: int = Query(default=50, ge=1, le=100),
    ) -> dict[str, Any]:
        organism_ref = get_organism()
        proposals = organism_ref.sleep.list_proposals(
            organism_ref.owner_id, status=status, limit=limit
        )
        return {
            "proposals": [
                {
                    "id": item.id,
                    "source_memory_ids": item.source_memory_ids,
                    "summary": item.summary,
                    "recurrence_count": item.recurrence_count,
                    "status": item.status,
                    "created_at": item.created_at,
                    "reviewed_at": item.reviewed_at,
                    "review_note": item.review_note,
                    "consolidated_memory_id": item.consolidated_memory_id,
                }
                for item in proposals
            ],
            "status": organism_ref.sleep.snapshot(organism_ref.owner_id),
        }

    @app.post("/sleep/proposals/{proposal_id}/review")
    def review_sleep_proposal(
        proposal_id: str, payload: ConsolidationReviewRequest
    ) -> dict[str, Any]:
        organism_ref = get_organism()
        owner_id = organism_ref.owner_id
        try:
            consolidated_payload: dict[str, Any] | None = None
            if payload.decision == "approved":
                def persist_approved_memory(proposal, consent_id: str) -> str:
                    nonlocal consolidated_payload
                    record, outcome = organism_ref.long_term_memory.add_consolidated_memory(
                        owner_id=owner_id,
                        source_memory_ids=proposal.source_memory_ids,
                        content=proposal.summary,
                        source=f"owner-approved sleep consolidation:{proposal.id}",
                        consent_id=consent_id,
                        metadata={
                            "consolidation_proposal_id": proposal.id,
                            "recurrence_count": proposal.recurrence_count,
                            "reviewer_role": "owner",
                            "review_note": payload.note,
                        },
                    )
                    consolidated_payload = {
                        **_memory_payload(record),
                        "index": _index_payload(outcome),
                    }
                    return record.id

                reviewed, _ = organism_ref.sleep.approve_with(
                    owner_id,
                    proposal_id,
                    reviewer=owner_id,
                    note=payload.note,
                    persist=persist_approved_memory,
                )
            else:
                reviewed = organism_ref.sleep.review(
                    owner_id,
                    proposal_id,
                    decision="rejected",
                    reviewer=owner_id,
                    note=payload.note,
                )
        except KeyError as error:
            raise HTTPException(status_code=404, detail="Consolidation proposal not found") from error
        except MemoryNotFoundError as error:
            raise HTTPException(
                status_code=409,
                detail="One or more source memories are no longer consent-visible",
            ) from error
        except ConsentRequiredError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return {
            "proposal": {
                "id": reviewed.id,
                "status": reviewed.status,
                "reviewed_at": reviewed.reviewed_at,
                "review_note": reviewed.review_note,
                "consolidated_memory_id": reviewed.consolidated_memory_id,
            },
            "memory": consolidated_payload,
        }

    def _resolve_repo_head(repo_root: Path, supplied: str | None = None) -> str:
        if supplied and re.fullmatch(r"[0-9a-f]{40}", supplied):
            return supplied
        env_sha = os.getenv("RENDER_GIT_COMMIT", "").strip()
        if re.fullmatch(r"[0-9a-f]{40}", env_sha):
            return env_sha
        head_file = repo_root / ".git" / "HEAD"
        if head_file.is_file():
            head = head_file.read_text(encoding="utf-8").strip()
            if re.fullmatch(r"[0-9a-f]{40}", head):
                return head
            if head.startswith("ref: "):
                ref_path = repo_root / ".git" / head[5:]
                if ref_path.is_file():
                    sha = ref_path.read_text(encoding="utf-8").strip()
                    if re.fullmatch(r"[0-9a-f]{40}", sha):
                        return sha
        return "0" * 40

    @app.get("/development/learning")
    def get_learning_development_state() -> dict[str, Any]:
        organism_ref = get_organism()
        return {
            "adaptive_evolution": organism_ref.adaptive_evolution.snapshot(),
            "distillable_patterns": [
                {"task": task, "skill_id": skill_id}
                for task, skill_id in organism_ref.adaptive_evolution.distillable_patterns()
            ],
            "proposals": organism_ref.learning_proposals.list_entries(),
            "pr_publisher": GitHubPullRequestPublisher.status_from_env(),
        }

    @app.post("/development/proposals/from-learning", status_code=201)
    def generate_learning_proposal(
        payload: LearningProposalRequest, request: Request
    ) -> dict[str, Any]:
        organism_ref = get_organism()
        repo_root = Path(__file__).resolve().parents[2]
        base_revision = _resolve_repo_head(repo_root, payload.base_revision)
        safe_dev = SafeSelfDevelopment()

        if payload.mode == "measured_gap":
            report = build_noise_floor_proposal(repo_root, base_revision)
            proposal_meta = report.get("proposal")
            if not isinstance(proposal_meta, dict):
                return {
                    "created": False,
                    "decision": report.get("decision"),
                    "proposals": organism_ref.learning_proposals.list_entries(),
                }
            proposal = safe_dev.propose_from_gap(
                EvaluationGap(
                    benchmark_id="procedural-perception/audio-noise-0.02",
                    metric="frame_label_accuracy",
                    observed=float(report["gap"]["observed"]),
                    target=float(report["gap"]["target"]),
                    higher_is_better=True,
                    evidence_digest=str(report["evidence_digest"]),
                    failing_case_ids=("audio-seed-0", "audio-seed-1", "audio-seed-2"),
                ),
                f"Enable the adaptive audio noise floor by default (factor {report['evidence']['chosen']}).",
                str(proposal_meta["diff"]),
                tuple(proposal_meta["checks"]),
                base_revision=base_revision,
            )
            organism_ref.learning_proposals.record(proposal)
            return {
                "created": True,
                "proposal": organism_ref.learning_proposals.list_entries()[0],
                "proposals": organism_ref.learning_proposals.list_entries(),
            }

        # provider_gap mode: owner-supplied measured EvaluationGap + allowlisted source snippets
        if (
            not payload.benchmark_id
            or not payload.metric
            or payload.observed is None
            or payload.target is None
            or not payload.evidence_digest
            or not payload.failing_case_ids
            or not payload.source_paths
        ):
            raise HTTPException(
                status_code=400,
                detail="provider_gap mode requires benchmark_id, metric, observed, target, evidence_digest, failing_case_ids, and source_paths.",
            )
        snippets: list[ProposalSourceSnippet] = []
        for rel_path in payload.source_paths:
            if not safe_dev._safe_path(rel_path) or not rel_path.startswith(("src/", "tests/")):
                raise HTTPException(status_code=400, detail=f"Disallowed source path: {rel_path}")
            target_file = (repo_root / rel_path).resolve()
            if not target_file.is_relative_to(repo_root.resolve()) or not target_file.is_file():
                raise HTTPException(status_code=404, detail=f"Source file not found: {rel_path}")
            snippets.append(
                ProposalSourceSnippet(
                    path=rel_path,
                    content=target_file.read_text(encoding="utf-8")[:18_000],
                )
            )
        provider_override = _resolve_provider_override(request, None)
        active_provider = provider_override or organism_ref.chat_provider
        try:
            gap = EvaluationGap(
                benchmark_id=payload.benchmark_id,
                metric=payload.metric,
                observed=payload.observed,
                target=payload.target,
                higher_is_better=payload.higher_is_better,
                evidence_digest=payload.evidence_digest,
                failing_case_ids=tuple(payload.failing_case_ids),
            )
            proposal = safe_dev.propose_from_gap_with_provider(
                gap,
                active_provider,
                tuple(snippets),
                ("ruff check .", "mypy src", "pytest -q"),
                base_revision=base_revision,
            )
        except ProviderNotConfiguredError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ProviderRateLimitError as error:
            raise HTTPException(status_code=429, detail=str(error)) from error
        except ProviderRequestError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        organism_ref.learning_proposals.record(proposal)
        return {
            "created": True,
            "proposal": organism_ref.learning_proposals.list_entries()[0],
            "proposals": organism_ref.learning_proposals.list_entries(),
        }

    @app.post("/development/proposals/{proposal_id}/create-pr", status_code=201)
    def create_learning_pull_request(proposal_id: str) -> dict[str, Any]:
        organism_ref = get_organism()
        proposal = organism_ref.learning_proposals.get(proposal_id)
        if proposal is None:
            raise HTTPException(status_code=404, detail="Learning proposal not found.")
        publisher = GitHubPullRequestPublisher.from_env()
        if publisher is None:
            raise HTTPException(
                status_code=503,
                detail="GitHub PR automation is not configured. Set ARTIFICIAL_HUMAN_PR_AUTOMATION_ENABLED=true, ARTIFICIAL_HUMAN_GITHUB_TOKEN, and ARTIFICIAL_HUMAN_GITHUB_REPO.",
            )
        try:
            evidence = organism_ref.learning_proposals.evidence_for(proposal_id)
            pr_result = publisher.create_pull_request(proposal, evidence=evidence)
        except (RuntimeError, ValueError) as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        finally:
            publisher.close()
        organism_ref.learning_proposals.record_pr(pr_result)
        return {
            "proposal_id": proposal_id,
            "merged": False,
            "pull_request": {
                "number": pr_result.pr_number,
                "url": pr_result.pr_url,
                "branch": pr_result.branch,
                "base_branch": pr_result.base_branch,
                "commit_sha": pr_result.commit_sha,
                "reviewers_requested": list(pr_result.reviewers_requested),
            },
            "note": "Pull Request created for owner review. GitHub notifies requested reviewers by email; merge manually after CI passes.",
        }

    def _require_sensory_consent(organism_ref: ArtificialOrganism, actor: str, consent_id: str) -> None:
        try:
            organism_ref.memory._consent(organism_ref.owner_id, consent_id, "sensory_perception")
            return
        except ConsentRequiredError as error:
            if organism_ref.personal_memory.active_consent_id(actor, consent_id) is None:
                raise HTTPException(status_code=403, detail=str(error)) from error

    @app.get("/perception/status")
    def get_perception_status(request: Request) -> dict[str, Any]:
        organism_ref = workspace_for(request)
        snapshot = organism_ref.runtime.snapshot()
        hub_summary = organism_ref.multimodal_hub.cognitive_context_summary()
        return {
            "raw_media_upload_blocked": True,
            "numeric_features_only": True,
            "required_consent_purpose": "sensory_perception",
            "runtime_state": snapshot.state.value,
            "pending_sensory_events": snapshot.pending_events,
            "processed_events": snapshot.processed_events,
            "dropped_events": snapshot.dropped_events,
            "perception_health": hub_summary["health"],
            "speaker_context": hub_summary["speaker_context"],
            "latest_vision": hub_summary["latest_vision"],
            "latest_audition": hub_summary["latest_audition"],
            "curiosity_queue": [c.as_dict() for c in organism_ref.curiosity_engine.pending_questions(limit=5)],
        }

    @app.post("/perception/features", status_code=201)
    def submit_numeric_percept(payload: NumericPerceptRequest, request: Request) -> dict[str, Any]:
        organism_ref = workspace_for(request)
        actor, is_owner = _provider_actor(request)
        _require_sensory_consent(organism_ref, actor, payload.consent_id)
        event = SensoryEvent(
            modality=Modality(payload.modality),
            values=tuple(float(v) for v in payload.features),
            timestamp=organism_ref.organism_loop.tick_index,
            confidence=payload.confidence,
        )
        accepted = organism_ref.runtime.submit_event(event)
        mean_signal = round(sum(payload.features) / len(payload.features), 4)
        organism_ref.senses.capture(
            source=f"numeric:{payload.modality}",
            subject=payload.source,
            value=f"mean={mean_signal}",
        )
        obs = None
        curiosity_items: list[dict[str, Any]] = []
        known_user = is_owner or bool(organism_ref.personal_memory.inspect_memories(actor, limit=1))
        if payload.modality == "vision":
            obs = organism_ref.multimodal_hub.record_vision(
                features=tuple(float(v) for v in payload.features),
                source=payload.source,
                confidence=payload.confidence,
            )
            organism_ref.last_vision_state = {
                "camera_active": True,
                "source": payload.source,
                "observation_kind": obs.kind,
                "delta_magnitude": obs.delta_magnitude,
                "owner_visually_recognized": payload.source == "browser_local_owner_recognized",
                "confidence": payload.confidence,
                "mean_luminance": mean_signal,
                "observed_at": obs.observed_at,
            }
            curiosity_items = [
                c.as_dict()
                for c in organism_ref.curiosity_engine.observe_perception(
                    obs,
                    known_user_in_session=known_user,
                )
            ]
        elif payload.modality == "audition":
            obs = organism_ref.multimodal_hub.record_audition_stats(
                features=tuple(float(v) for v in payload.features),
                source=payload.source,
                confidence=payload.confidence,
            )
            organism_ref.last_audition_state = {
                "mic_active": True,
                "source": payload.source,
                "mean_signal": mean_signal,
                "observed_at": obs.observed_at,
            }
        return {
            "accepted": accepted,
            "raw_media_accepted": False,
            "modality": payload.modality,
            "feature_count": len(payload.features),
            "mean_signal": mean_signal,
            "client_timestamp_ms": payload.timestamp_ms,
            "pending_sensory_events": organism_ref.runtime.snapshot().pending_events,
            "observation_id": obs.event_id if obs else None,
            "observation_kind": obs.kind if obs else None,
            "delta_magnitude": obs.delta_magnitude if obs else 0.0,
            "curiosity_generated": curiosity_items,
        }

    @app.post("/perception/transcript", status_code=201)
    def submit_speech_transcript(payload: SpeechTranscriptRequest, request: Request) -> dict[str, Any]:
        """Ingest local speech-recognizer transcript + numeric acoustic prosody stats."""
        organism_ref = workspace_for(request)
        actor, is_owner = _provider_actor(request)
        _require_sensory_consent(organism_ref, actor, payload.consent_id)
        event = SensoryEvent(
            modality=Modality.AUDITION,
            values=tuple(float(v) for v in payload.acoustic_features),
            timestamp=organism_ref.organism_loop.tick_index,
            confidence=payload.confidence,
        )
        accepted = organism_ref.runtime.submit_event(event)
        percept = organism_ref.senses.capture(
            source=f"speech:{payload.source}",
            subject="speech_transcript",
            value=payload.transcript,
        )
        obs = organism_ref.multimodal_hub.record_audition_transcript(
            transcript=payload.transcript,
            acoustic_features=tuple(float(v) for v in payload.acoustic_features),
            source=payload.source,
            confidence=payload.confidence,
            speaker_id=payload.speaker_id,
            voice_consent_id=payload.voice_consent_id,
        )
        known_terms = tuple(organism_ref.semantic_graph.coverage_stats().get("topics", []))
        known_user = is_owner or bool(organism_ref.personal_memory.inspect_memories(actor, limit=1))
        curiosity_items = [
            c.as_dict()
            for c in organism_ref.curiosity_engine.observe_perception(
                obs,
                known_user_in_session=known_user,
                known_terms=known_terms,
            )
        ]
        saved_personal = organism_ref.personal_memory.ingest_conversation_turn(
            actor,
            user_message=payload.transcript,
            session_id="speech-stream",
        )
        organism_ref.last_audition_state = {
            "mic_active": True,
            "source": payload.source,
            "last_transcript": obs.transcript,
            "speaker_id": obs.speaker_id,
            "observed_at": obs.observed_at,
        }
        return {
            "accepted": accepted,
            "raw_audio_accepted": False,
            "transcript_length": len(payload.transcript),
            "perceived_source": percept.source,
            "pending_sensory_events": organism_ref.runtime.snapshot().pending_events,
            "observation_id": obs.event_id,
            "speaker_context": organism_ref.multimodal_hub.speaker_context.snapshot(),
            "curiosity_generated": curiosity_items,
            "personal_memory_saved": len(saved_personal),
        }

    @app.post("/perception/health", status_code=201)
    def report_perception_health(payload: SensorHealthReportRequest, request: Request) -> dict[str, Any]:
        organism_ref = workspace_for(request)
        if not payload.available:
            obs = organism_ref.multimodal_hub.report_sensor_unavailable(
                modality=payload.modality,
                reason=payload.reason,
                permission_denied=payload.permission_denied,
                source=payload.source,
            )
            if payload.modality == "vision":
                organism_ref.last_vision_state = {
                    "camera_active": False,
                    "source": payload.source,
                    "owner_visually_recognized": False,
                    "reason": payload.reason,
                    "observed_at": obs.observed_at,
                }
            elif payload.modality == "audition":
                organism_ref.last_audition_state = {
                    "mic_active": False,
                    "source": payload.source,
                    "reason": payload.reason,
                    "observed_at": obs.observed_at,
                }
        return {
            "health": organism_ref.multimodal_hub.health.snapshot(),
        }

    @app.get("/cognition/curiosity")
    def get_curiosity_queue(request: Request, limit: int = Query(default=10, ge=1, le=50)) -> dict[str, Any]:
        organism_ref = workspace_for(request)
        return {
            "pending_questions": [
                item.as_dict()
                for item in organism_ref.curiosity_engine.pending_questions(limit=limit)
            ]
        }

    @app.post("/cognition/curiosity/answer")
    def answer_curiosity_question(payload: CuriosityAnswerRequest, request: Request) -> dict[str, Any]:
        organism_ref = workspace_for(request)
        actor, _ = _provider_actor(request)
        try:
            answered = organism_ref.curiosity_engine.record_answer(
                payload.question_id,
                payload.answer_text,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        saved_personal = organism_ref.personal_memory.ingest_conversation_turn(
            actor,
            user_message=payload.answer_text,
            session_id="curiosity-learning",
        )
        return {
            "answered": True,
            "question": answered.as_dict(),
            "personal_memory_saved": len(saved_personal),
        }

    @app.get("/monitor/durability")
    def get_deployment_durability() -> dict[str, Any]:
        return get_organism().deployment_durability_status()

    @app.post("/development/proposals/{proposal_id}/approve")
    def approve_learning_proposal(
        proposal_id: str, payload: TrainingReviewRequest
    ) -> dict[str, Any]:
        if payload.decision != "approved":
            raise HTTPException(status_code=400, detail="Use decision='approved' to record owner approval.")
        organism_ref = get_organism()
        try:
            approval = organism_ref.learning_proposals.approve(
                proposal_id,
                approval_reference=payload.note.strip() or f"owner:{organism_ref.owner_id}",
            )
        except KeyError as error:
            raise HTTPException(status_code=404, detail="Learning proposal not found.") from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {
            "approved": True,
            "proposal_id": approval.proposal_id,
            "proposal_digest": approval.proposal_digest,
            "evidence_digest": approval.evidence_digest,
            "approval_reference": approval.approval_reference,
            "scope": approval.scope,
        }

    @app.get("/capabilities")
    def runtime_capabilities(request: Request) -> dict[str, Any]:
        """Return Sky's live 6-subsystem self-awareness & operational capability registry."""
        actor, is_owner = _provider_actor(request)
        organism_ref = get_organism()
        candidates = _resolve_actor_provider_candidates(request, None)
        gh_rec = _actor_github_record(actor)
        github_connected = bool(gh_rec)
        authorized_repos = list(gh_rec.get("allowed_repos") or []) if gh_rec else []
        pm_persistence = organism_ref.personal_memory_persistence_status()
        active_consents = organism_ref.personal_memory.list_consents(actor, active_only=True)
        total_pm_records = len(organism_ref.personal_memory.inspect_memories(actor, limit=500))
        nk_status = organism_ref.neural_knowledge.status()
        return build_capability_registry(
            actor=actor,
            owner_actor=is_owner,
            account_store_active=account_store is not None,
            active_consent_count=len(active_consents),
            personal_memory_count=total_pm_records,
            persistence_report=pm_persistence,
            provider_count=len(candidates),
            github_connected=github_connected,
            authorized_repos=authorized_repos,
            neural_concepts_count=int(nk_status.get("concepts_total", 0)),
        )

    @app.get("/autonomy/status")
    def autonomy_status() -> dict[str, Any]:
        return get_organism().autonomy.status()

    @app.get("/autonomy/repository/inspect")
    def autonomy_inspect_repository(request: Request) -> dict[str, Any]:
        actor, is_owner = _provider_actor(request)
        organism_ref = get_organism()
        candidates = _resolve_actor_provider_candidates(request, None)
        github_connected, _, _ = _actor_has_github_connection(actor)
        return inspect_live_repository(
            autonomy=organism_ref.autonomy,
            persistence_report=organism_ref.personal_memory_persistence_status(),
            provider_count=len(candidates),
            github_connected=github_connected,
            owner_actor=is_owner,
            index_python_if_empty=True,
        )

    @app.post("/autonomy/self-develop/prepare", status_code=201)
    def autonomy_prepare_self_development(
        payload: SelfDevelopPrepareRequest,
        request: Request,
    ) -> dict[str, Any]:
        actor, is_owner = _provider_actor(request)
        if not is_owner:
            raise HTTPException(
                status_code=403,
                detail="Controlled self-development proposals are restricted to the project owner.",
            )
        organism_ref = get_organism()
        _, gh_token, gh_repo = _actor_has_github_connection(actor)
        repo_slug = payload.github_repository or gh_repo
        if payload.base_files is not None:
            base_files = dict(payload.base_files)
        else:
            repo_root = Path(__file__).resolve().parents[2]
            base_files = {}
            for rel in payload.target_edits:
                candidate_path = (repo_root / rel).resolve()
                if candidate_path.is_relative_to(repo_root.resolve()) and candidate_path.is_file():
                    base_files[rel] = candidate_path.read_text(encoding="utf-8")
        try:
            return prepare_controlled_self_development(
                autonomy=organism_ref.autonomy,
                base_files=base_files,
                target_edits=payload.target_edits,
                goal=payload.goal,
                hypothesis=payload.hypothesis,
                owner_approved_draft_pr=payload.owner_approved_draft_pr,
                github_repository=repo_slug,
                github_token=gh_token,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/autonomy/code/index")
    def autonomy_index_code(payload: AutonomyIndexRequest) -> dict[str, Any]:
        organism_ref = get_organism()
        if payload.files is not None:
            organism_ref.autonomy.index.index_files(payload.files)
        elif payload.use_repo_source:
            from artificial_human.autonomy.code_intelligence import CodebaseIndex

            organism_ref.autonomy.index = CodebaseIndex.from_directory(Path.cwd())
        return organism_ref.autonomy.index.architecture_map()

    @app.post("/autonomy/code/search")
    def autonomy_search_code(payload: AutonomySearchRequest) -> dict[str, Any]:
        hits = get_organism().autonomy.index.search(
            payload.query,
            top_k=payload.top_k,
            path_prefix=payload.path_prefix,
        )
        return {"hits": [asdict(hit) for hit in hits]}

    @app.post("/autonomy/knowledge", status_code=201)
    def autonomy_learn_knowledge(payload: AutonomyLearnRequest) -> dict[str, Any]:
        entry, deduplicated = get_organism().autonomy.knowledge.learn(
            title=payload.title,
            content=payload.content,
            topic=payload.topic,
            source_url=payload.source_url,
            repository=payload.repository,
            license_spdx=payload.license_spdx,
            attribution=payload.attribution,
            logical_key=payload.logical_key,
            confidence=payload.confidence,
            tags=tuple(payload.tags),
        )
        return {"deduplicated": deduplicated, "entry": entry.as_dict()}

    @app.get("/autonomy/knowledge/search")
    def autonomy_search_knowledge(
        q: str = "",
        top_k: int = 5,
        min_confidence: float = 0.0,
    ) -> dict[str, Any]:
        results = get_organism().autonomy.knowledge.retrieve(
            q,
            top_k=min(50, max(1, top_k)),
            min_confidence=min_confidence,
        )
        return {"results": results}

    @app.post("/autonomy/tasks/identify")
    def autonomy_identify_tasks(payload: AutonomyTaskPlanRequest) -> dict[str, Any]:
        auto = get_organism().autonomy
        tasks = auto.coder.identify_tasks(auto.index, max_tasks=payload.max_tasks)
        plan = (
            auto.coder.create_change_plan(tasks[0], auto.index).as_dict()
            if payload.plan_first_task and tasks
            else None
        )
        return {"tasks": [t.as_dict() for t in tasks], "top_plan": plan}

    @app.post("/autonomy/security/scan")
    def autonomy_security_scan(payload: AutonomySecurityScanRequest) -> dict[str, Any]:
        report = get_organism().autonomy.validator.scanner.scan(
            candidate_files=payload.files,
            diff_text=payload.diff,
        )
        return report.as_dict()

    @app.get("/cognition/mind-state")
    def get_unified_mind_state() -> dict[str, Any]:
        organism_ref = get_organism()
        loop = organism_ref.organism_loop
        return {
            "metacognition": loop.metacognition.learning_progress(),
            "social_cognition": loop.social_cognition.snapshot(),
            "interoception_affect": loop.interoception_affect.snapshot(),
            "executive": loop.executive.snapshot(),
            "lifecycle": loop.lifecycle.snapshot(),
            "allen_circuit": loop.allen_circuit.snapshot(),
            "research_findings": len(organism_ref.research_engine.findings),
            "research_gap_proposals": len(organism_ref.research_engine.gap_proposals),
        }

    @app.post("/cognition/social/observe")
    def observe_social_agent(payload: SocialObserveRequest) -> dict[str, Any]:
        sc = get_organism().organism_loop.social_cognition
        model = sc.observe_agent_action(
            agent_id=payload.agent_id,
            position=payload.position,
            action=payload.action,
            candidate_goals=payload.candidate_goals,
            cooperative=payload.cooperative,
        )
        predicted_action, confidence = sc.predict_next_action(payload.agent_id, payload.candidate_goals)
        return {
            "agent": model.as_dict(),
            "predicted_next_action": predicted_action,
            "confidence": confidence,
            "recommended_stance": sc.recommend_interaction_stance(payload.agent_id),
        }

    @app.post("/cognition/sleep/consolidate")
    def trigger_sleep_consolidation(payload: SleepConsolidateRequest) -> dict[str, Any]:
        lc = get_organism().organism_loop.lifecycle
        report = lc.run_sleep_consolidation(
            verification_targets=payload.verification_targets,
            simulate_fast_interference=payload.simulate_fast_interference,
        )
        return report.as_dict()

    @app.post("/cognition/evaluate")
    def evaluate_mind_benchmarks() -> dict[str, Any]:
        from artificial_human.neural.unified_mind_eval import evaluate_unified_artificial_mind

        return evaluate_unified_artificial_mind()

    @app.get("/settings/providers/catalog")
    def get_provider_catalog() -> dict[str, Any]:
        return {"catalog": list(ProviderRegistry.catalog())}

    @app.get("/settings/providers/usage")
    def get_provider_usage(request: Request) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        ledger: ProviderUsageLedger = app.state.usage_ledger
        return ledger.summary(actor)

    @app.post("/settings/providers/{provider_id}/test")
    def test_saved_provider(provider_id: str, request: Request) -> dict[str, Any]:
        provider = _resolve_provider_override(request, provider_id)
        if provider is None:
            provider = get_organism().chat_provider
        return ProviderRegistry.test_connection(provider)

    @app.get("/integrations")
    def list_user_integrations(request: Request) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        if account_store is not None:
            items = account_store.list_integrations(actor)
        else:
            raw = app.state.local_integrations.get(actor.casefold(), [])
            items = [{k: v for k, v in item.items() if k not in {"access_token", "refresh_token"}} for item in raw]
        return {"integrations": items}

    @app.post("/integrations", status_code=201)
    def connect_user_integration(payload: IntegrationConnectRequest, request: Request) -> dict[str, Any]:
        from uuid import uuid4

        actor, _ = _provider_actor(request)
        if account_store is not None:
            try:
                created = account_store.connect_integration(
                    actor,
                    platform=payload.platform,
                    account_login=payload.account_login,
                    access_token=payload.access_token,
                    workspace_slug=payload.workspace_slug,
                    auth_type=payload.auth_type,
                    refresh_token=payload.refresh_token,
                    scopes=payload.scopes,
                    allowed_repos=payload.allowed_repos,
                    write_enabled=payload.write_enabled,
                )
            except AccountError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {"integration": created}

        entries = app.state.local_integrations.setdefault(actor.casefold(), [])
        allowed_list = sorted({r.strip() for r in payload.allowed_repos if r.strip()})
        entry: dict[str, Any] = {
            "id": str(uuid4()),
            "platform": payload.platform,
            "account_login": payload.account_login.strip(),
            "workspace_slug": payload.workspace_slug.strip(),
            "auth_type": payload.auth_type,
            "access_token": payload.access_token.strip(),
            "refresh_token": payload.refresh_token.strip(),
            "scopes": sorted({s.strip() for s in payload.scopes if s.strip()}),
            "allowed_repos": allowed_list,
            "write_enabled": bool(payload.write_enabled),
            "token_saved": True,
        }
        entries.append(entry)
        app.state.local_audit.setdefault(actor.casefold(), []).append({
            "action": "connect_integration",
            "platform": payload.platform,
            "repository": ",".join(allowed_list[:3]),
            "detail": f"Connected {payload.platform} account '{entry['account_login']}'.",
            "outcome": "ok",
        })
        return {"integration": {k: v for k, v in entry.items() if k not in {"access_token", "refresh_token"}}}

    @app.patch("/integrations/{integration_id}/permissions")
    def update_user_integration_permissions(
        integration_id: str,
        payload: IntegrationPermissionsRequest,
        request: Request,
    ) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        if account_store is not None:
            try:
                updated = account_store.update_integration_permissions(
                    actor,
                    integration_id,
                    allowed_repos=payload.allowed_repos,
                    write_enabled=payload.write_enabled,
                    scopes=payload.scopes,
                )
            except AccountError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            return {"integration": updated}

        entries = app.state.local_integrations.get(actor.casefold(), [])
        target = next((e for e in entries if e["id"] == integration_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail="Integration connection not found.")
        if payload.allowed_repos is not None:
            target["allowed_repos"] = sorted({r.strip() for r in payload.allowed_repos if r.strip()})
        if payload.write_enabled is not None:
            target["write_enabled"] = bool(payload.write_enabled)
        if payload.scopes is not None:
            target["scopes"] = sorted({s.strip() for s in payload.scopes if s.strip()})
        return {"integration": {k: v for k, v in target.items() if k not in {"access_token", "refresh_token"}}}

    @app.delete("/integrations/{integration_id}")
    def disconnect_user_integration(integration_id: str, request: Request) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        if account_store is not None:
            try:
                account_store.disconnect_integration(actor, integration_id)
            except AccountError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            return {"deleted": True}

        entries = app.state.local_integrations.get(actor.casefold(), [])
        before = len(entries)
        entries[:] = [e for e in entries if e["id"] != integration_id]
        if len(entries) == before:
            raise HTTPException(status_code=404, detail="Integration connection not found.")
        return {"deleted": True}

    @app.get("/integrations/audit")
    def get_integration_audit(request: Request) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        if account_store is not None:
            return {"audit": account_store.list_audit_logs(actor)}
        return {"audit": list(reversed(app.state.local_audit.get(actor.casefold(), [])))}

    @app.post("/workspace/repositories/index")
    def index_tenant_repository(payload: TenantRepoIndexRequest, request: Request) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        mgr: TenantWorkspaceManager = app.state.tenant_workspaces
        try:
            res = mgr.index_repository(actor, repo_key=payload.repo_key, files=payload.files)
        except PermissionError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        if account_store is not None:
            account_store.record_audit(actor, action="index_repository", repository=payload.repo_key, detail=f"Indexed {len(payload.files)} files.")
        return res

    @app.post("/workspace/repositories/search")
    def search_tenant_repository(payload: TenantRepoSearchRequest, request: Request) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        mgr: TenantWorkspaceManager = app.state.tenant_workspaces
        try:
            hits = mgr.search_repository(actor, repo_key=payload.repo_key, query=payload.query, top_k=payload.top_k)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"hits": hits}

    @app.post("/workspace/repositories/propose-patch")
    def propose_tenant_patch(payload: TenantPatchRequest, request: Request) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        mgr: TenantWorkspaceManager = app.state.tenant_workspaces
        try:
            res = mgr.develop_patch_in_isolation(
                actor,
                repo_key=payload.repo_key,
                edits=payload.edits,
                goal=payload.goal,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if account_store is not None:
            account_store.record_audit(
                actor,
                action="propose_patch",
                repository=payload.repo_key,
                detail=f"Prepared isolated patch across {len(payload.edits)} file(s).",
            )
        return res

    @app.get("/development/scorecard")
    def get_developmental_scorecard() -> dict[str, Any]:
        organism_ref = get_organism()
        cp = organism_ref.checkpoint_manager.capture(organism_ref.organism_loop)
        return {
            "neural": cp.as_dict(),
            "knowledge": organism_ref.semantic_graph.coverage_stats(),
            "procedural_skills": organism_ref.procedural_memory.list_skills(),
            "recent_events": [e.as_dict() for e in organism_ref.learning_events.recent(limit=25)],
            "software_proposals": len(organism_ref.learning_proposals.list_entries()),
        }

    @app.post("/development/experiments/java-learning")
    def execute_java_learning_experiment() -> dict[str, Any]:
        from artificial_human.learning.java_experiment import run_java_learning_experiment

        return run_java_learning_experiment()

    @app.post("/knowledge/concepts/upsert", status_code=201)
    def upsert_semantic_concept(payload: SemanticConceptUpsertRequest) -> dict[str, Any]:
        from artificial_human.learning.learning_events import SourceKind

        organism_ref = get_organism()
        node, deduplicated = organism_ref.semantic_graph.upsert_concept(
            concept_id=payload.concept_id,
            name=payload.name,
            definition=payload.definition,
            topic=payload.topic,
            source=payload.source,
            source_kind=SourceKind(payload.source_kind),
            examples=tuple(payload.examples),
            correction_reason=payload.correction_reason,
        )
        return {"deduplicated": deduplicated, "concept": node.as_dict()}

    @app.get("/knowledge/concepts/answer")
    def answer_concept_without_llm(q: str) -> dict[str, Any]:
        return get_organism().semantic_graph.answer_without_llm(q).as_dict()

    @app.post("/memory/personal/consent", status_code=201)
    def grant_personal_memory_consent(
        payload: PersonalConsentRequest,
        request: Request,
    ) -> dict[str, Any]:
        organism_ref = workspace_for(request)
        actor, _ = _provider_actor(request)
        grant = organism_ref.personal_memory.grant_consent(
            actor,
            scope=payload.scope,
            granted_by=actor,
            note=payload.note,
        )
        return grant.as_dict()

    @app.get("/memory/personal/consent")
    def list_personal_memory_consents(
        request: Request,
        active_only: bool = False,
    ) -> dict[str, Any]:
        organism_ref = workspace_for(request)
        actor, _ = _provider_actor(request)
        grants = organism_ref.personal_memory.list_consents(actor, active_only=active_only)
        return {
            "account_id": actor,
            "persistent": organism_ref.personal_memory.persistent,
            "consents": [g.as_dict() for g in grants],
        }

    @app.delete("/memory/personal/consent/{consent_id}")
    def revoke_personal_memory_consent(
        consent_id: str,
        request: Request,
    ) -> dict[str, Any]:
        organism_ref = workspace_for(request)
        actor, _ = _provider_actor(request)
        try:
            return organism_ref.personal_memory.revoke_consent(actor, consent_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/memory/personal")
    def inspect_personal_memories(
        request: Request,
        category: PersonalMemoryCategory | None = None,
        include_superseded: bool = False,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        organism_ref = workspace_for(request)
        actor, _ = _provider_actor(request)
        items = organism_ref.personal_memory.inspect_memories(
            actor,
            category=category,
            include_superseded=include_superseded,
            limit=limit,
        )
        return {
            "account_id": actor,
            "persistent": organism_ref.personal_memory.persistent,
            "memories": [item.as_dict() for item in items],
        }

    @app.post("/memory/personal", status_code=201)
    def store_personal_memory(
        payload: PersonalMemoryUpsertRequest,
        request: Request,
    ) -> dict[str, Any]:
        organism_ref = workspace_for(request)
        actor, _ = _provider_actor(request)
        try:
            record = organism_ref.personal_memory.store_memory(
                actor,
                category=payload.category,
                content=payload.content,
                consent_id=payload.consent_id,
                fact_key=payload.fact_key,
                source=payload.source,
                epistemic_status=payload.epistemic_status,
                confidence=payload.confidence,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return record.as_dict()

    @app.patch("/memory/personal/{memory_id}")
    def correct_personal_memory(
        memory_id: str,
        payload: PersonalMemoryCorrectionRequest,
        request: Request,
    ) -> dict[str, Any]:
        organism_ref = workspace_for(request)
        actor, _ = _provider_actor(request)
        try:
            record = organism_ref.personal_memory.correct_memory(
                actor,
                memory_id,
                payload.content,
                reason=payload.reason,
                source=payload.source,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return record.as_dict()

    @app.delete("/memory/personal/{memory_id}")
    def delete_personal_memory(
        memory_id: str,
        request: Request,
    ) -> dict[str, Any]:
        organism_ref = workspace_for(request)
        actor, _ = _provider_actor(request)
        deleted = organism_ref.personal_memory.delete_memory(actor, memory_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Personal memory not found for this account.")
        return {"deleted": True, "memory_id": memory_id}

    @app.get("/memory/personal/recall")
    def recall_personal_memory_without_llm(
        request: Request,
        q: str = Query(min_length=1, max_length=2_000),
        top_k: int = Query(default=6, ge=1, le=20),
    ) -> dict[str, Any]:
        organism_ref = workspace_for(request)
        actor, _ = _provider_actor(request)
        return organism_ref.personal_memory.answer_personal_query_without_llm(
            actor,
            q,
            top_k=top_k,
        )

    def _persist_github_oauth_token(
        actor: str,
        *,
        access_token: str,
        allowed_repos: list[str] | None = None,
        write_enabled: bool = False,
        auth_type: str = "oauth",
    ) -> tuple[dict[str, Any], list[str]]:
        gh = UserGitHubClient(token=access_token)
        try:
            user_info = gh.test_connection()
            if not user_info.get("ok"):
                raise HTTPException(status_code=502, detail="GitHub token verification failed.")
            login = str(user_info.get("login") or actor)
            repos = [r.full_name for r in gh.discover_authorized_repositories(installation=False)[:25]]
        finally:
            gh.close()

        selected_repos = sorted({r.strip() for r in (allowed_repos or repos) if r.strip()})
        scopes = (
            ["metadata:read", "contents:read", "pull_requests:read", "issues:read", "contents:write", "pull_requests:write"]
            if write_enabled
            else ["metadata:read", "contents:read", "pull_requests:read", "issues:read"]
        )
        if account_store is not None:
            saved = account_store.connect_integration(
                actor,
                platform="github",
                account_login=login,
                access_token=access_token,
                workspace_slug="",
                auth_type=auth_type,
                scopes=scopes,
                allowed_repos=selected_repos,
                write_enabled=write_enabled,
            )
        else:
            from uuid import uuid4

            entries = app.state.local_integrations.setdefault(actor.casefold(), [])
            saved = {
                "id": str(uuid4()),
                "platform": "github",
                "account_login": login,
                "workspace_slug": "",
                "auth_type": auth_type,
                "access_token": access_token,
                "refresh_token": "",
                "scopes": scopes,
                "allowed_repos": selected_repos,
                "write_enabled": write_enabled,
                "token_saved": True,
            }
            entries.append(saved)
            saved = {k: v for k, v in saved.items() if k not in {"access_token", "refresh_token"}}
        return saved, repos

    @app.get("/integrations/github/oauth/start")
    def github_oauth_start(
        request: Request,
        redirect_uri: str | None = None,
        write_enabled: bool = False,
    ) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        client_id = os.getenv("ARTIFICIAL_HUMAN_GITHUB_CLIENT_ID", "").strip()
        client_secret = os.getenv("ARTIFICIAL_HUMAN_GITHUB_CLIENT_SECRET", "").strip()
        app_slug = os.getenv("ARTIFICIAL_HUMAN_GITHUB_APP_SLUG", "").strip()
        expected_origin = os.getenv("ARTIFICIAL_HUMAN_AUTH_ORIGIN", "").rstrip("/")
        if not client_id:
            return {
                "configured": False,
                "mode": "unconfigured",
                "authorize_url": None,
                "install_url": os.getenv("ARTIFICIAL_HUMAN_GITHUB_APP_INSTALL_URL", "").strip() or None,
                "detail": (
                    "Automatic GitHub OAuth requires ARTIFICIAL_HUMAN_GITHUB_CLIENT_ID "
                    "(and ARTIFICIAL_HUMAN_GITHUB_CLIENT_SECRET for redirect flow) on the API server."
                ),
            }
        resolved_redirect = (
            redirect_uri.strip()
            if redirect_uri and redirect_uri.strip()
            else os.getenv("ARTIFICIAL_HUMAN_GITHUB_REDIRECT_URI", "").strip()
            or (f"{expected_origin}/api/integrations/github/oauth/callback" if expected_origin else str(request.url_for("github_oauth_callback_get")))
        )
        signing_secret = get_signing_secret() or f"local-dev-github-oauth-{get_organism().owner_id}".encode()
        state_token = create_challenge_token(
            os.urandom(16),
            purpose="github_oauth_write" if write_enabled else "github_oauth",
            username=actor,
            secret=signing_secret,
        )
        if not client_secret:
            return {
                "configured": True,
                "mode": "device_flow",
                "authorize_url": None,
                "install_url": build_github_app_install_url(app_slug=app_slug, state=state_token) if app_slug else None,
                "state": state_token,
            }
        url = build_github_oauth_authorize_url(
            client_id=client_id,
            redirect_uri=resolved_redirect,
            state=state_token,
        )
        return {
            "configured": True,
            "mode": "oauth",
            "authorize_url": url,
            "install_url": build_github_app_install_url(app_slug=app_slug, state=state_token) if app_slug else None,
            "state": state_token,
            "redirect_uri": resolved_redirect,
        }

    @app.get("/integrations/github/oauth/callback", name="github_oauth_callback_get")
    def github_oauth_callback_get(
        request: Request,
        code: str = Query(min_length=1, max_length=500),
        state: str = Query(min_length=8, max_length=500),
    ) -> RedirectResponse:
        actor, _ = _provider_actor(request)
        signing_secret = get_signing_secret() or f"local-dev-github-oauth-{get_organism().owner_id}".encode()
        write_enabled = False
        try:
            read_challenge_token(state, purpose="github_oauth", username=actor, secret=signing_secret)
        except InvalidSignedValue:
            try:
                read_challenge_token(state, purpose="github_oauth_write", username=actor, secret=signing_secret)
                write_enabled = True
            except InvalidSignedValue as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc

        client_id = os.getenv("ARTIFICIAL_HUMAN_GITHUB_CLIENT_ID", "").strip()
        client_secret = os.getenv("ARTIFICIAL_HUMAN_GITHUB_CLIENT_SECRET", "").strip()
        if not client_id or not client_secret:
            raise HTTPException(status_code=503, detail="GitHub App OAuth credentials are not configured on this server.")
        token_data = exchange_github_oauth_code(
            client_id=client_id,
            client_secret=client_secret,
            code=code,
        )
        _, repos = _persist_github_oauth_token(
            actor,
            access_token=str(token_data["access_token"]),
            write_enabled=write_enabled,
        )
        expected_origin = os.getenv("ARTIFICIAL_HUMAN_AUTH_ORIGIN", "").rstrip("/") or "/"
        sep = "&" if "?" in expected_origin else "?"
        return RedirectResponse(url=f"{expected_origin}{sep}github_connected=1&repos={len(repos)}", status_code=302)

    @app.post("/integrations/github/oauth/callback", name="github_oauth_callback")
    def github_oauth_callback(
        payload: GitHubOAuthCallbackRequest,
        request: Request,
    ) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        signing_secret = get_signing_secret() or f"local-dev-github-oauth-{get_organism().owner_id}".encode()
        try:
            read_challenge_token(
                payload.state,
                purpose="github_oauth",
                username=actor,
                secret=signing_secret,
            )
        except InvalidSignedValue:
            try:
                read_challenge_token(
                    payload.state,
                    purpose="github_oauth_write",
                    username=actor,
                    secret=signing_secret,
                )
            except InvalidSignedValue as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc

        client_id = os.getenv("ARTIFICIAL_HUMAN_GITHUB_CLIENT_ID", "").strip()
        client_secret = os.getenv("ARTIFICIAL_HUMAN_GITHUB_CLIENT_SECRET", "").strip()
        if not client_id or not client_secret:
            raise HTTPException(status_code=503, detail="GitHub App OAuth credentials are not configured on this server.")
        try:
            token_data = exchange_github_oauth_code(
                client_id=client_id,
                client_secret=client_secret,
                code=payload.code,
                redirect_uri=payload.redirect_uri,
            )
            saved, repos = _persist_github_oauth_token(
                actor,
                access_token=str(token_data["access_token"]),
                allowed_repos=payload.allowed_repos,
                write_enabled=payload.write_enabled,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {"connected": True, "integration": saved, "discovered_repos": repos}

    @app.post("/integrations/github/device/start")
    def github_device_start(request: Request) -> dict[str, Any]:
        _actor, _ = _provider_actor(request)
        client_id = os.getenv("ARTIFICIAL_HUMAN_GITHUB_CLIENT_ID", "").strip()
        if not client_id:
            raise HTTPException(status_code=503, detail="ARTIFICIAL_HUMAN_GITHUB_CLIENT_ID is not configured.")
        try:
            return request_github_device_code(client_id=client_id)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/integrations/github/device/poll")
    def github_device_poll(payload: GitHubDevicePollRequest, request: Request) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        client_id = os.getenv("ARTIFICIAL_HUMAN_GITHUB_CLIENT_ID", "").strip()
        if not client_id:
            raise HTTPException(status_code=503, detail="ARTIFICIAL_HUMAN_GITHUB_CLIENT_ID is not configured.")
        try:
            token_data = poll_github_device_token(client_id=client_id, device_code=payload.device_code)
            if not token_data.get("access_token"):
                return {
                    "status": "pending",
                    "error": str(token_data.get("error") or "authorization_pending"),
                    "error_description": str(token_data.get("error_description") or "Waiting for GitHub authorization."),
                }
            saved, repos = _persist_github_oauth_token(
                actor,
                access_token=str(token_data["access_token"]),
                allowed_repos=payload.allowed_repos,
                write_enabled=payload.write_enabled,
                auth_type="github_device_oauth",
            )
            return {"status": "connected", "integration": saved, "discovered_repos": repos}
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/integrations/github/repos")
    def list_authorized_github_repos(request: Request, installation: bool = False) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        gh = _build_user_github_client(actor)
        try:
            repos = gh.discover_authorized_repositories(installation=installation)
            return {
                "repositories": [
                    {
                        "full_name": r.full_name,
                        "default_branch": r.default_branch,
                        "private": r.private,
                        "description": r.description,
                        "html_url": r.html_url,
                    }
                    for r in repos
                ]
            }
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        finally:
            gh.close()

    @app.get("/integrations/github/repos/{owner}/{repo}/branches")
    def github_repo_branches(owner: str, repo: str, request: Request) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        gh = _build_user_github_client(actor)
        try:
            return {"repository": f"{owner}/{repo}", "branches": gh.list_branches(f"{owner}/{repo}")}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        finally:
            gh.close()

    @app.get("/integrations/github/repos/{owner}/{repo}/file")
    def github_repo_read_file(
        owner: str,
        repo: str,
        request: Request,
        path: str = Query(min_length=1, max_length=500),
        ref: str | None = None,
    ) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        gh = _build_user_github_client(actor)
        try:
            return {"repository": f"{owner}/{repo}", **gh.read_file(f"{owner}/{repo}", path, ref=ref)}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        finally:
            gh.close()

    @app.get("/integrations/github/repos/{owner}/{repo}/search")
    def github_repo_search_code(
        owner: str,
        repo: str,
        request: Request,
        q: str = Query(min_length=1, max_length=300),
        limit: int = Query(default=10, ge=1, le=30),
    ) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        gh = _build_user_github_client(actor)
        try:
            return {"repository": f"{owner}/{repo}", "results": gh.search_code(f"{owner}/{repo}", q, limit=limit)}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        finally:
            gh.close()

    @app.get("/integrations/github/repos/{owner}/{repo}/commits")
    def github_repo_commits(
        owner: str,
        repo: str,
        request: Request,
        branch: str | None = None,
        limit: int = Query(default=15, ge=1, le=50),
    ) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        gh = _build_user_github_client(actor)
        try:
            return {"repository": f"{owner}/{repo}", "commits": gh.list_commits(f"{owner}/{repo}", branch=branch, limit=limit)}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        finally:
            gh.close()

    @app.get("/integrations/github/repos/{owner}/{repo}/issues")
    def github_repo_issues(
        owner: str,
        repo: str,
        request: Request,
        state: Literal["open", "closed", "all"] = "open",
        limit: int = Query(default=15, ge=1, le=50),
    ) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        gh = _build_user_github_client(actor)
        try:
            return {"repository": f"{owner}/{repo}", "issues": gh.list_issues(f"{owner}/{repo}", state=state, limit=limit)}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        finally:
            gh.close()

    @app.get("/integrations/github/repos/{owner}/{repo}/pulls")
    def github_repo_pulls(
        owner: str,
        repo: str,
        request: Request,
        state: Literal["open", "closed", "all"] = "open",
        limit: int = Query(default=15, ge=1, le=50),
    ) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        gh = _build_user_github_client(actor)
        try:
            return {"repository": f"{owner}/{repo}", "pull_requests": gh.list_pull_requests(f"{owner}/{repo}", state=state, limit=limit)}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        finally:
            gh.close()

    @app.get("/integrations/github/repos/{owner}/{repo}/pulls/{pr_number}")
    def github_repo_pull_detail(owner: str, repo: str, pr_number: int, request: Request) -> dict[str, Any]:
        actor, _ = _provider_actor(request)
        gh = _build_user_github_client(actor)
        try:
            return {"repository": f"{owner}/{repo}", "pull_request": gh.inspect_pull_request(f"{owner}/{repo}", pr_number)}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        finally:
            gh.close()

    @app.get("/neural/knowledge/status")
    def get_neural_knowledge_status() -> dict[str, Any]:
        organism_ref = get_organism()
        return {
            **organism_ref.neural_knowledge.status(),
            "creator": organism_ref.creator_identity.as_dict(),
        }

    @app.get("/neural/knowledge/recall")
    def recall_neural_knowledge(
        q: str = Query(min_length=1, max_length=1_000),
        top_k: int = Query(default=4, ge=1, le=12),
    ) -> dict[str, Any]:
        return get_organism().neural_knowledge.answer_without_llm(q, top_k=top_k)

    @app.post("/neural/knowledge/learn", status_code=201)
    def learn_neural_knowledge_concept(
        payload: NeuralKnowledgeLearnRequest,
        request: Request,
    ) -> dict[str, Any]:
        _, is_owner = _provider_actor(request)
        if not is_owner:
            raise HTTPException(status_code=403, detail="Updating core neural knowledge requires owner authorization.")
        unit = get_organism().neural_knowledge.learn_concept(
            concept_id=payload.concept_id,
            name=payload.name,
            domain_group=payload.domain_group,
            category=payload.category,
            summary=payload.summary,
            key_principles=tuple(payload.key_principles),
            related_ids=tuple(payload.related_ids),
            tags=tuple(payload.tags),
            source=payload.source,
        )
        return {"learned": True, "concept": unit.as_dict()}

    @app.get("/neural/knowledge/checkpoint")
    def export_neural_knowledge_checkpoint(request: Request) -> dict[str, Any]:
        _, is_owner = _provider_actor(request)
        if not is_owner:
            raise HTTPException(status_code=403, detail="Exporting neural knowledge checkpoints is owner-only.")
        return get_organism().neural_knowledge.export_checkpoint()

    @app.post("/neural/knowledge/study", status_code=201)
    def study_neural_knowledge_material(
        payload: NeuralKnowledgeStudyRequest,
        request: Request,
    ) -> dict[str, Any]:
        actor, is_owner = _provider_actor(request)
        if not is_owner:
            raise HTTPException(status_code=403, detail="Studying core knowledge material requires owner authorization.")
        outcome = ingest_study_material(
            get_organism(),
            message=payload.material,
            actor=actor,
            is_owner=is_owner,
            source_override=payload.source,
        )
        if not outcome.has_material or not outcome.executed:
            raise HTTPException(status_code=400, detail=outcome.error or "No study material extracted.")
        return outcome.as_dict()

    @app.post("/neural/knowledge/restore")
    def restore_neural_knowledge_checkpoint(
        payload: NeuralKnowledgeRestoreRequest,
        request: Request,
    ) -> dict[str, Any]:
        _, is_owner = _provider_actor(request)
        if not is_owner:
            raise HTTPException(status_code=403, detail="Restoring neural knowledge checkpoints is owner-only.")
        restored = get_organism().neural_knowledge.restore_checkpoint(payload.checkpoint)
        return {"restored": True, **restored}

    return app


app = create_app()
