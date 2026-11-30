from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any, Literal

from artificial_human import __version__
from artificial_human.autonomy import AutonomyPipeline
from artificial_human.autonomy.research_engine import ResearchKnowledgeEngine
from artificial_human.brain.observatory import BrainObservatoryTracker
from artificial_human.brain.planner import Planner
from artificial_human.brain.providers.base import ChatProvider
from artificial_human.brain.providers.openai_compatible import OpenAICompatibleProvider
from artificial_human.brain.retrieval import MemoryRetriever
from artificial_human.brain.service import BrainService
from artificial_human.circulation.scheduler import WorkScheduler
from artificial_human.cognition.architecture import CognitiveArchitecture
from artificial_human.cognition.curiosity import CuriosityEngine
from artificial_human.cognition.dynamics import RecurrentDynamicsEngine
from artificial_human.cognition.multimodal import MultimodalPerceptionHub
from artificial_human.cognition.schema_extraction import SchemaExtractionSystem
from artificial_human.core.events import EventBus
from artificial_human.development.learning_pr import LearningProposalRegistry
from artificial_human.identity.constitution import constitution_summary, core_identity_profile
from artificial_human.identity.repository import IdentityRepository
from artificial_human.immune.engine import ImmuneSystem
from artificial_human.knowledge.curriculum_graph import CurriculumGraph
from artificial_human.knowledge.curriculum_sources import build_default_graph
from artificial_human.knowledge.procedural_memory import ProceduralMemoryStore
from artificial_human.knowledge.semantic_graph import SemanticKnowledgeGraph
from artificial_human.learning import AdaptiveEvolution, LearningSystem
from artificial_human.learning.assessment_engine import LearningAssessmentEngine
from artificial_human.learning.learning_events import LearningEventLog
from artificial_human.neural.checkpointing import NeuralCheckpointManager
from artificial_human.neural.identity import core_creator_record
from artificial_human.neural.knowledge import CoreNeuralKnowledgeNetwork
from artificial_human.memory.embeddings import EmbeddingProvider, embedding_provider_from_env
from artificial_human.memory.cognitive import InMemoryCognitiveMemory
from artificial_human.memory.personal_identity import PersonalMemoryManager
from artificial_human.memory.volatile_repository import InMemoryMemoryRepository
from artificial_human.memory.contracts import MemoryStore
from artificial_human.memory.repository import MemoryRepository
from artificial_human.memory.search import SearchConfig
from artificial_human.memory.system import LongTermMemory
from artificial_human.metabolism.governor import ResourceGovernor
from artificial_human.neural.local_media import LocalMediaAdapter
from artificial_human.regeneration.engine import RepairEngine
from artificial_human.sensory.manual import ManualSensor
from artificial_human.sleep.consolidation import SleepSystem
from artificial_human.neural.organism_loop import OrganismLoop
from artificial_human.runtime import ContinuousOrganismRuntime


class ArtificialOrganism:
    """Composition root for the local artificial-organism runtime."""

    def __init__(
        self,
        *,
        owner_id: str | None = None,
        database_path: str | Path | None = None,
        identity_path: str | Path | None = None,
        brain_provider: ChatProvider | None = None,
        embedding_provider: EmbeddingProvider | Literal["env"] | None = None,
        search_config: SearchConfig | None = None,
        personal_memory_path: str | Path | None = None,
        neural_knowledge_path: str | Path | None = None,
        semantic_graph_path: str | Path | None = None,
        learning_events_path: str | Path | None = None,
    ) -> None:
        self.owner_id: str = (
            owner_id or os.getenv("ARTIFICIAL_HUMAN_OWNER_ID") or "local-owner"
        )
        # The live organism is volatile unless durable storage is explicitly
        # enabled. A supplied path alone must never silently create disk state.
        public_deployment = os.getenv("ARTIFICIAL_HUMAN_PUBLIC_DEPLOYMENT", "").strip().lower() in {"1", "true", "yes"}
        backend = os.getenv("ARTIFICIAL_HUMAN_MEMORY_BACKEND", "memory").strip().lower()
        if public_deployment:
            backend = "memory"
        if backend not in {"memory", "sqlite"}:
            raise ValueError("ARTIFICIAL_HUMAN_MEMORY_BACKEND must be 'memory' or 'sqlite'")
        self.volatile_runtime = backend != "sqlite"
        self.identity_repository: IdentityRepository | None = None
        self.identity = core_identity_profile(self.owner_id)
        self.creator_identity = core_creator_record()
        resolved_nk_path = neural_knowledge_path or (
            os.getenv("ARTIFICIAL_HUMAN_NEURAL_KNOWLEDGE_CHECKPOINT_PATH", "").strip() or None
        )
        self.neural_knowledge = CoreNeuralKnowledgeNetwork(checkpoint_path=resolved_nk_path)
        self.memory: MemoryStore
        if backend == "sqlite":
            configured_path = database_path or os.getenv(
                "ARTIFICIAL_HUMAN_DB_PATH", ".artificial-human/organism.sqlite3"
            )
            self.memory = MemoryRepository(configured_path)
        else:
            self.memory = InMemoryMemoryRepository()
        self.cognitive_memory = InMemoryCognitiveMemory()
        if embedding_provider == "env":
            self.embedding_provider = embedding_provider_from_env()
        else:
            self.embedding_provider = embedding_provider
        self.learning = LearningSystem(self.memory)
        # Bounded adaptive skill feedback; candidate code is never executed here.
        self.adaptive_evolution = AdaptiveEvolution()
        # Bounded registry for measured learning -> code PR proposals (never auto-applied).
        self.learning_proposals = LearningProposalRegistry()
        # Opt-in persistent knowledge path; remains strictly RAM-only by default.
        knowledge_db_path = os.getenv("ARTIFICIAL_HUMAN_KNOWLEDGE_DB_PATH", "").strip() or None
        self.autonomy = AutonomyPipeline(
            knowledge_path=knowledge_db_path,
            registry=self.learning_proposals,
        )
        self.research_engine = ResearchKnowledgeEngine(knowledge_store=self.autonomy.knowledge)
        self.long_term_memory = LongTermMemory(
            self.memory, self.embedding_provider, search_config or SearchConfig.from_env()
        )
        self.brain = Planner()
        self.chat_provider = brain_provider or OpenAICompatibleProvider()
        self.neural_dynamics = RecurrentDynamicsEngine()
        # One composition-owned organism loop and its developmental LIF network.
        # API, CLI and deterministic tests use this composition-owned runtime.
        self.organism_loop = OrganismLoop()
        self.neural_simulation = self.organism_loop.neural_development.simulation
        self.runtime = ContinuousOrganismRuntime(self.organism_loop)
        self.observatory = BrainObservatoryTracker()
        self.curriculum_graph: CurriculumGraph = build_default_graph()
        self._research_sources = self._load_research_sources()
        self.perception_adapter = LocalMediaAdapter()
        self.multimodal_hub = MultimodalPerceptionHub()
        self.curiosity_engine = CuriosityEngine()
        self.last_vision_state: dict[str, Any] | None = None
        self.last_audition_state: dict[str, Any] | None = None
        retriever = MemoryRetriever()
        self.cognitive_brain = BrainService(
            self.chat_provider,
            self.learning,
            retriever,
            dynamics=self.neural_dynamics,
            architecture=CognitiveArchitecture(
                retriever=retriever,
                memory_search=self.long_term_memory.search_engine,
                cognitive_memory=self.cognitive_memory,
                learning=self.learning,
            ),
            working_memory_sessions=self.cognitive_memory.working,
            neural_runtime_summary=self._live_lif_summary,
            curated_knowledge_lookup=self.curated_knowledge_lookup,
        )
        self.senses = ManualSensor()
        self.immune = ImmuneSystem()
        self.regeneration = RepairEngine()
        self.sleep = SleepSystem()
        self.schema_extraction = SchemaExtractionSystem()
        self.circulation = WorkScheduler()
        self.metabolism = ResourceGovernor()
        self.nervous_system = EventBus()
        events_db = learning_events_path or (
            os.getenv("ARTIFICIAL_HUMAN_LEARNING_EVENTS_DB_PATH", "").strip() or None
        )
        semantic_db = semantic_graph_path or (
            os.getenv("ARTIFICIAL_HUMAN_SEMANTIC_GRAPH_DB_PATH", "").strip() or None
        )
        resolved_personal_db = personal_memory_path or (
            os.getenv("ARTIFICIAL_HUMAN_PERSONAL_MEMORY_DB_PATH", "").strip() or None
        )
        personal_enc_key = (
            os.getenv("ARTIFICIAL_HUMAN_ACCOUNT_ENCRYPTION_KEY", "").strip()
            or os.getenv("ARTIFICIAL_HUMAN_AUTH_SESSION_SECRET", "").strip()
            or None
        )
        self.learning_events = LearningEventLog(bus=self.nervous_system, storage_path=events_db)
        self.semantic_graph = SemanticKnowledgeGraph(storage_path=semantic_db)
        self.personal_memory = PersonalMemoryManager(
            storage_path=resolved_personal_db,
            encryption_key=personal_enc_key,
        )
        self.procedural_memory = ProceduralMemoryStore()
        self.assessment_engine = LearningAssessmentEngine(graph=self.semantic_graph, events=self.learning_events)
        self.checkpoint_manager = NeuralCheckpointManager(events=self.learning_events)

    def reset_volatile_state(self) -> None:
        """Clear all process-local personal memory and derived cognitive state."""
        self.cognitive_brain.clear_owner_sessions(self.owner_id)
        self.memory.reset()
        self.cognitive_memory.reset()
        self.sleep.clear_owner(self.owner_id)
        self.schema_extraction.clear_owner(self.owner_id)

    def persistence_status(self) -> dict[str, Any]:
        """Report persistence honestly.

        A SQLite file is only *file-backed*. It counts as durable across
        redeploys only when the operator declares a mounted persistent volume
        (``ARTIFICIAL_HUMAN_PERSISTENT_VOLUME``) and the database lives inside
        it. Ephemeral host filesystems (e.g. Render free-tier instances, which
        cannot attach disks) lose such files on redeploy or restart.
        """
        if self.volatile_runtime:
            return {
                "mode": "volatile",
                "backend": "memory",
                "survives_process_restart": False,
                "survives_redeploy": False,
                "durability_verified": False,
                "reason": "bounded in-process memory; restart resets state",
            }
        path = Path(str(getattr(self.memory, "path", ""))).resolve()
        volume_setting = os.getenv("ARTIFICIAL_HUMAN_PERSISTENT_VOLUME", "").strip()
        volume = Path(volume_setting).resolve() if volume_setting else None
        inside_volume = volume is not None and volume.is_dir() and path.is_relative_to(volume)
        writable = path.parent.is_dir() and os.access(path.parent, os.W_OK)
        schema_version: int | None = None
        schema_reader = getattr(self.memory, "schema_version", None)
        if callable(schema_reader):
            try:
                schema_version = int(schema_reader())
            except Exception:  # report, never crash status
                schema_version = None
        verified = bool(inside_volume and writable and schema_version is not None)
        return {
            "mode": "durable" if verified else "file_backed_unverified",
            "backend": "sqlite",
            "database_path": str(path),
            "declared_persistent_volume": str(volume) if volume else None,
            "inside_declared_volume": inside_volume,
            "directory_writable": writable,
            "schema_version": schema_version,
            "survives_process_restart": writable,
            "survives_redeploy": verified,
            "durability_verified": verified,
            "reason": (
                "database is inside a declared, writable persistent volume"
                if verified
                else "no declared persistent volume contains the database; "
                "the file may be lost on redeploy"
            ),
        }

    def personal_memory_persistence_status(self) -> dict[str, Any]:
        """Verify whether personal identity continuity storage resides on a real persistent volume."""
        pm_path = getattr(self.personal_memory, "_storage_path", None)
        encrypted_at_rest = bool(getattr(self.personal_memory, "encrypted_at_rest", False))
        if pm_path is None:
            return {
                "mode": "volatile",
                "backend": "memory",
                "encrypted_at_rest": False,
                "survives_process_restart": False,
                "survives_redeploy": False,
                "durability_verified": False,
                "reason": "in-process RAM personal memory; restart clears state",
            }
        resolved = Path(str(pm_path)).resolve()
        volume_setting = os.getenv("ARTIFICIAL_HUMAN_PERSISTENT_VOLUME", "").strip()
        volume = Path(volume_setting).resolve() if volume_setting else None
        inside_volume = volume is not None and volume.is_dir() and resolved.is_relative_to(volume)
        writable = resolved.parent.is_dir() and os.access(resolved.parent, os.W_OK)
        verified = bool(inside_volume and writable)
        return {
            "mode": "durable" if verified else "file_backed_unverified",
            "backend": "sqlite",
            "encrypted_at_rest": encrypted_at_rest,
            "database_path": str(resolved),
            "declared_persistent_volume": str(volume) if volume else None,
            "inside_declared_volume": inside_volume,
            "directory_writable": writable,
            "survives_process_restart": writable,
            "survives_redeploy": verified,
            "durability_verified": verified,
            "reason": (
                "personal memory SQLite resides inside a declared persistent volume"
                if verified
                else "ARTIFICIAL_HUMAN_PERSONAL_MEMORY_DB_PATH is outside ARTIFICIAL_HUMAN_PERSISTENT_VOLUME; "
                "redeploy or ephemeral host restart may erase the file"
            ),
        }

    def deployment_durability_status(self) -> dict[str, Any]:
        """Inspect restart/redeploy durability across memory, accounts, encryption keys, and proposals."""
        volume_raw = os.getenv("ARTIFICIAL_HUMAN_PERSISTENT_VOLUME", "").strip()
        volume = Path(volume_raw).resolve() if volume_raw else None
        volume_ready = bool(volume is not None and volume.is_dir() and os.access(volume, os.W_OK))

        acc_path_raw = os.getenv("ARTIFICIAL_HUMAN_ACCOUNT_DB_PATH", "").strip()
        acc_path = Path(acc_path_raw).resolve() if acc_path_raw else None
        acc_durable = bool(
            acc_path is not None
            and volume_ready
            and volume is not None
            and acc_path.is_relative_to(volume)
        )

        enc_key = os.getenv("ARTIFICIAL_HUMAN_ACCOUNT_ENCRYPTION_KEY", "")
        sess_secret = os.getenv("ARTIFICIAL_HUMAN_AUTH_SESSION_SECRET", "")
        prop_path = self.learning_proposals.storage_path
        prop_durable = bool(
            prop_path is not None
            and volume_ready
            and volume is not None
            and prop_path.resolve().is_relative_to(volume)
        )
        return {
            "memory_persistence": self.persistence_status(),
            "personal_memory_persistence": self.personal_memory_persistence_status(),
            "persistent_volume_configured": volume is not None,
            "persistent_volume_writable": volume_ready,
            "account_db_path": str(acc_path) if acc_path else None,
            "account_db_durable": acc_durable,
            "encryption_key_configured": len(enc_key) >= 32,
            "session_secret_configured": len(sess_secret) >= 32,
            "proposal_store_path": str(prop_path) if prop_path else None,
            "proposal_store_durable": prop_durable,
        }

    @staticmethod
    def _load_research_sources() -> tuple[dict[str, Any], ...]:
        research_path = Path(__file__).resolve().parents[2] / "knowledge" / "research" / "brain_research.json"
        if not research_path.is_file():
            return ()
        try:
            payload = json.loads(research_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ()
        sources = payload.get("sources")
        if not isinstance(sources, list):
            return ()
        return tuple(item for item in sources if isinstance(item, dict))

    def curated_knowledge_lookup(self, query: str) -> list[dict[str, Any]]:
        """Read-only lookup across curated curriculum & research seeds (never mutates memory)."""
        citations: list[dict[str, Any]] = []
        for hit in self.curriculum_graph.search(query, limit=2):
            node = self.curriculum_graph.nodes[hit.node_id]
            citations.append({
                "kind": "curriculum",
                "title": hit.title,
                "node_kind": hit.kind,
                "score": hit.score,
                "summary": node.text[:280] if node.text else hit.title,
                "citations": list(hit.citations),
                "read_only": True,
            })

        tokens = {t for t in re.findall(r"[a-z0-9]{3,}", query.casefold())}
        if tokens and self._research_sources:
            scored_claims: list[tuple[int, dict[str, Any]]] = []
            for source in self._research_sources:
                title = str(source.get("title", ""))
                topics = " ".join(str(t) for t in source.get("topics", []))
                for claim in source.get("claims", []):
                    if not isinstance(claim, str):
                        continue
                    haystack = f"{title} {topics} {claim}".casefold()
                    overlap = sum(1 for tok in tokens if tok in haystack)
                    if overlap:
                        scored_claims.append((overlap, {
                            "kind": "research",
                            "title": title,
                            "publisher": source.get("publisher"),
                            "url": source.get("url"),
                            "evidence_status": source.get("evidence_status"),
                            "claim": claim[:280],
                            "read_only": True,
                        }))
            scored_claims.sort(key=lambda item: -item[0])
            for _, entry in scored_claims[:2]:
                citations.append(entry)
        return citations

    def _live_lif_summary(self) -> dict[str, Any]:
        snap = self.neural_simulation.snapshot()
        recently_active = [
            n.identifier
            for n in snap.neuron_states
            if n.last_spike_time_ms is not None and (snap.time_ms - n.last_spike_time_ms) <= 180.0
        ]
        return {
            "neuron_count": snap.neuron_count,
            "synapse_count": snap.synapse_count,
            "step_index": snap.step_index,
            "time_ms": snap.time_ms,
            "total_spikes": sum(n.spike_count for n in snap.neuron_states),
            "recently_active_neurons": recently_active,
        }

    def reasoning_status(self) -> dict[str, object]:
        if isinstance(self.chat_provider, OpenAICompatibleProvider):
            provider_status = self.chat_provider.status()
        else:
            provider_status = {
                "provider": "custom",
                "configured": True,
                "authentication_configured": None,
            }
        provider_status["neural_dynamics"] = self.neural_dynamics.snapshot().as_dict()
        provider_status["neural_simulation"] = self.neural_simulation.snapshot().as_dict()
        return provider_status

    def status(self) -> dict[str, Any]:
        reasoning = self.reasoning_status()
        persistence = self.persistence_status()
        return {
            "name": "Artificial Human",
            "version": __version__,
            "owner_id": self.owner_id,
            "state": "operational",
            "constitution": constitution_summary(),
            "systems": {
                "brain": "cognitive_cycle_ready" if reasoning["configured"] else "cognitive_cycle_ready_provider_not_configured",
                "identity": "ready",
                "memory": "durable_sqlite_consent_scoped" if not self.volatile_runtime else "bounded_in_memory_consent_scoped",
                "storage": (
                    "bounded_process_memory_restart_resets_state"
                    if self.volatile_runtime
                    else "sqlite_durable_volume_verified"
                    if persistence["durability_verified"]
                    else "sqlite_file_backed_durability_unverified"
                ),
                "memory_retrieval": (
                    "hybrid_lexical_semantic_temporal"
                    if self.embedding_provider is not None
                    else "lexical_temporal_semantic_not_configured"
                ),
                "sensory": "manual_input_only",
                "immune": "ready",
                "regeneration": "proposal_only",
                "sleep": "replay_pattern_detection_owner_review",
                "schema_extraction": "annotated_event_pattern_owner_review",
                "circulation": "ready",
                "metabolism": "bounded_declared_work",
                "nervous_system": "in_process",
            },
            "reasoning_provider": reasoning,
            "continuous_runtime": self.runtime.snapshot().as_dict(include_trace=False),
            "runtime": {
                "storage_mode": "sqlite" if not self.volatile_runtime else "in_memory_no_database",
                "database_path": str(self.memory.path) if not self.volatile_runtime else None,
                "external_database_connected": False,
                "personal_experience_persists_restart": not self.volatile_runtime,
                "identity_source": "version_controlled_source_code",
                "persistence": persistence,
            },
            "cognitive_systems": self.cognitive_brain.architecture.status(),
            "neural_dynamics": self.neural_dynamics.snapshot().as_dict(),
            "neural_simulation": self.neural_simulation.snapshot().as_dict(),
            "associative_memory": self.cognitive_brain.knowledge_network.snapshot(),
            "relational_memory": self.cognitive_brain.architecture.relational_memory.snapshot(),
            "cognitive_memory": self.cognitive_memory.snapshot(),
            "episodic_memory": self.cognitive_brain.architecture.episodic_memory.snapshot(),
            "sleep_consolidation": self.sleep.snapshot(self.owner_id),
            "schema_extraction": self.schema_extraction.snapshot(self.owner_id),
            "immune_cells": [
                "dendritic", "neutrophil", "macrophage", "b_cell_memory", "t_cell_verifier"
            ],
            "work_queue_depth": self.circulation.depth(),
            "open_incidents": len(self.immune.incidents()),
            "repair_proposals": len(self.regeneration.list()),
        }

    def evaluate_health(self, name: str, value: float, source: str = "manual") -> dict[str, Any]:
        signal, incident = self.immune.evaluate(name, value, source=source)
        if incident is not None:
            if signal is None:
                raise RuntimeError("Immune system returned an incident without its signal.")
            containment = self.immune.neutrophil.recommend_containment(incident)
            self.nervous_system.publish("immune.incident_detected", incident)
            proposal = self.regeneration.propose(incident)
            self.nervous_system.publish("regeneration.proposal_created", proposal)
            return {
                "signal": {"name": signal.name, "value": signal.value, "abnormal": True},
                "incident": {
                    "id": incident.id,
                    "severity": incident.severity.value,
                    "summary": incident.summary,
                },
                "immune_response": {
                    "dendritic_classification": self.immune.dendritic.classify(
                        signal, incident.severity
                    ),
                    "neutrophil_plan": {
                        "actions": containment.actions,
                        "requires_operator_approval": containment.requires_operator_approval,
                        "auto_executable": containment.auto_executable,
                    },
                },
                "repair_proposal": {
                    "id": proposal.id,
                    "status": proposal.status,
                    "summary": proposal.summary,
                },
            }
        return {
            "signal": (
                {"name": signal.name, "value": signal.value, "abnormal": False}
                if signal
                else {"name": name, "value": value, "configured": False}
            ),
            "incident": None,
            "repair_proposal": None,
        }
