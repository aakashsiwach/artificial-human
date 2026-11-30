"""User-owned GitHub App / OAuth repository client with strict per-repo allowlist controls."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from artificial_human.autonomy.knowledge_access import (
    GitHubKnowledgeClient,
    GitHubPermissions,
    IngestedRepository,
    RepositorySummary,
)
from artificial_human.development.learning_pr import GitHubPullRequestPublisher, PullRequestResult
from artificial_human.development.self_development import ImprovementProposal, SandboxEvidence


@dataclass(frozen=True, slots=True)
class UserGitHubPermissions:
    """Fine-grained GitHub App/OAuth permissions explicitly consented by an individual user."""

    metadata_read: bool = True
    contents_read: bool = True
    pull_requests_read: bool = True
    issues_read: bool = True
    actions_read: bool = True
    contents_write: bool = False
    pull_requests_write: bool = False

    def to_scopes(self) -> tuple[str, ...]:
        scopes: list[str] = []
        if self.metadata_read:
            scopes.append("metadata:read")
        if self.contents_read:
            scopes.append("contents:read")
        if self.pull_requests_read:
            scopes.append("pull_requests:read")
        if self.issues_read:
            scopes.append("issues:read")
        if self.actions_read:
            scopes.append("actions:read")
        if self.contents_write:
            scopes.append("contents:write")
        if self.pull_requests_write:
            scopes.append("pull_requests:write")
        return tuple(scopes)


class UserGitHubClient:
    """Operates ONLY on repositories explicitly authorized by the owning user."""

    def __init__(
        self,
        *,
        token: str,
        permissions: UserGitHubPermissions | None = None,
        authorized_repos: tuple[str, ...] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not token.strip():
            raise PermissionError("User GitHub OAuth or App installation token is required.")
        self.token = token.strip()
        self.permissions = permissions or UserGitHubPermissions()
        self.authorized_repos = tuple(r.strip() for r in authorized_repos if r.strip()) if authorized_repos else None
        self._transport = transport
        self._reader = GitHubKnowledgeClient(
            token=self.token,
            permissions=GitHubPermissions(
                contents_read=self.permissions.contents_read,
                metadata_read=self.permissions.metadata_read,
                contents_write=self.permissions.contents_write,
                pull_requests=self.permissions.pull_requests_write,
                issues=self.permissions.issues_read,
            ),
            transport=transport,
        )

    def _require_repo(self, repository: str, *, require_write: bool = False, require_pr: bool = False) -> str:
        slug = repository.strip()
        if not self.permissions.contents_read or not self.permissions.metadata_read:
            raise PermissionError("GitHub metadata:read and contents:read are required.")
        if require_write and not self.permissions.contents_write:
            raise PermissionError("GitHub contents:write permission must be enabled by the user.")
        if require_pr and not self.permissions.pull_requests_write:
            raise PermissionError("GitHub pull_requests:write permission must be enabled by the user.")
        if self.authorized_repos is not None and slug not in self.authorized_repos:
            raise PermissionError(f"Repository '{slug}' is outside the user's authorized selection.")
        return slug

    def discover_authorized_repositories(self, *, installation: bool = False) -> list[RepositorySummary]:
        repos = self._reader.discover_repositories(installation=installation)
        if self.authorized_repos is None:
            return repos
        return [r for r in repos if r.full_name in self.authorized_repos]

    def ingest_repository(self, repository: str, *, ref: str | None = None) -> IngestedRepository:
        slug = self._require_repo(repository)
        return self._reader.ingest_repository(slug, ref=ref)

    def open_pull_request(
        self,
        *,
        repository: str,
        base_branch: str,
        proposal: ImprovementProposal,
        evidence: SandboxEvidence | None = None,
    ) -> PullRequestResult:
        slug = self._require_repo(repository, require_write=True, require_pr=True)
        publisher = GitHubPullRequestPublisher(
            token=self.token,
            repository=slug,
            base_branch=base_branch,
            transport=self._transport,
        )
        try:
            return publisher.create_pull_request(proposal, evidence=evidence)
        finally:
            publisher.close()

    def test_connection(self) -> dict[str, Any]:
        resp = self._reader._request("GET", "/user")
        if resp.is_error:
            return {"ok": False, "status_code": resp.status_code}
        payload = resp.json()
        return {"ok": True, "login": payload.get("login")}

    def close(self) -> None:
        self._reader.close()
