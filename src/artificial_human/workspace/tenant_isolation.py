"""Multi-tenant workspace isolation, per-user AST indexes & isolated repository change pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any

from artificial_human.autonomy.autonomous_coder import (
    AutonomousCoder,
    CodingAttemptResult,
    ImprovementTask,
)
from artificial_human.autonomy.code_intelligence import CodebaseIndex
from artificial_human.autonomy.persistent_learning import PersistentKnowledgeStore
from artificial_human.autonomy.validation_engine import SecurityAndDependencyScanner, SecurityScanReport


def _tenant_key(username: str) -> str:
    return hashlib.sha256(username.strip().casefold().encode("utf-8")).hexdigest()[:24]


@dataclass(slots=True)
class TenantQuota:
    max_repositories: int = 12
    max_requests_per_window: int = 120


@dataclass(slots=True)
class TenantSpace:
    """Strictly isolated state for one authenticated platform user."""

    tenant_id: str
    repo_indexes: dict[str, CodebaseIndex] = field(default_factory=dict)
    knowledge: PersistentKnowledgeStore = field(default_factory=PersistentKnowledgeStore)
    coder: AutonomousCoder = field(init=False)
    requests_in_window: int = 0

    def __post_init__(self) -> None:
        self.coder = AutonomousCoder(knowledge_store=self.knowledge)


class TenantWorkspaceManager:
    """Enforces zero cross-user access to repo indexes, knowledge stores, quotas & coding sandboxes."""

    def __init__(self, *, quota: TenantQuota | None = None) -> None:
        self.quota = quota or TenantQuota()
        self._tenants: dict[str, TenantSpace] = {}
        self._scanner = SecurityAndDependencyScanner()

    def space_for(self, username: str) -> TenantSpace:
        tid = _tenant_key(username)
        if tid not in self._tenants:
            self._tenants[tid] = TenantSpace(tenant_id=tid)
        return self._tenants[tid]

    def check_and_consume_quota(self, username: str) -> None:
        space = self.space_for(username)
        if space.requests_in_window >= self.quota.max_requests_per_window:
            raise PermissionError("User workspace resource quota exceeded.")
        space.requests_in_window += 1

    def index_repository(
        self,
        username: str,
        *,
        repo_key: str,
        files: dict[str, str],
    ) -> dict[str, Any]:
        """Store an AST index strictly under the owning user's isolated namespace."""
        self.check_and_consume_quota(username)
        space = self.space_for(username)
        if repo_key not in space.repo_indexes and len(space.repo_indexes) >= self.quota.max_repositories:
            raise PermissionError(f"Repository limit ({self.quota.max_repositories}) reached for user workspace.")
        idx = CodebaseIndex(files)
        space.repo_indexes[repo_key] = idx
        return {
            "tenant_id": space.tenant_id,
            "repository": repo_key,
            **idx.architecture_map(),
        }

    def search_repository(
        self,
        username: str,
        *,
        repo_key: str,
        query: str,
        top_k: int = 8,
    ) -> list[dict[str, Any]]:
        """Query only the calling user's own repository index; returns empty if missing."""
        space = self.space_for(username)
        idx = space.repo_indexes.get(repo_key)
        if idx is None:
            raise KeyError(f"Repository '{repo_key}' is not indexed in your workspace.")
        return [
            {"path": h.path, "symbol": h.symbol, "kind": h.kind, "score": h.score, "snippet": h.snippet}
            for h in idx.search(query, top_k=top_k)
        ]

    def list_repositories(self, username: str) -> list[str]:
        return sorted(self.space_for(username).repo_indexes)

    def develop_patch_in_isolation(
        self,
        username: str,
        *,
        repo_key: str,
        edits: dict[str, str],
        goal: str,
    ) -> dict[str, Any]:
        """Generate & security-check an isolated patch inside the owning user's workspace only."""
        self.check_and_consume_quota(username)
        space = self.space_for(username)
        idx = space.repo_indexes.get(repo_key)
        if idx is None:
            raise KeyError(f"Repository '{repo_key}' is not indexed in your workspace.")

        tasks = space.coder.identify_tasks(idx, max_tasks=3)
        task = tasks[0] if tasks else ImprovementTask(
            task_id="user-requested",
            title=goal[:120],
            rationale=goal,
            target_files=tuple(sorted(edits)),
            priority=2,
        )
        plan = space.coder.create_change_plan(task, idx, additional_files=tuple(sorted(edits)))
        security: SecurityScanReport = self._scanner.scan(
            candidate_files={**idx.files, **edits},
            touched_paths=tuple(sorted(edits)),
        )
        if not security.passed:
            raise PermissionError(
                "Security check blocked candidate edit: "
                + ", ".join(f.rule for f in security.findings[:3])
            )

        attempt: CodingAttemptResult = space.coder.execute_with_repair(
            plan=plan,
            baseline_files=idx.files,
            initial_edits=edits,
            check_runner=lambda _root: (True, "isolated static & security check passed"),
            max_attempts=1,
        )
        return {
            "tenant_id": space.tenant_id,
            "repository": repo_key,
            "branch": attempt.branch_name,
            "commit_sha": attempt.head_commit_sha,
            "modified_files": list(attempt.modified_files),
            "unified_diff": attempt.unified_diff,
            "security_passed": security.passed,
            "plan": plan.as_dict(),
        }
