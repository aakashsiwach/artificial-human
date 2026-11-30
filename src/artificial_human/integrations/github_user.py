"""User-owned GitHub App / OAuth repository client with strict per-repo allowlist controls."""
from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlencode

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


def build_github_oauth_authorize_url(
    *,
    client_id: str,
    redirect_uri: str,
    state: str,
    scope: str = "read:user repo",
) -> str:
    """Construct a GitHub OAuth / GitHub App user-authorization URL with CSRF state."""
    clean_id = client_id.strip()
    if not clean_id:
        raise ValueError("GitHub client_id is required")
    query = urlencode({
        "client_id": clean_id,
        "redirect_uri": redirect_uri.strip(),
        "state": state.strip(),
        "scope": scope.strip(),
    })
    return f"https://github.com/login/oauth/authorize?{query}"


def build_github_app_install_url(*, app_slug: str, state: str) -> str:
    """Construct a GitHub App installation URL letting the user pick exact repositories on GitHub."""
    clean_slug = app_slug.strip().strip("/")
    if not clean_slug:
        raise ValueError("GitHub App slug is required")
    return f"https://github.com/apps/{quote(clean_slug, safe='')}/installations/new?{urlencode({'state': state.strip()})}"


def request_github_device_code(
    *,
    client_id: str,
    scope: str = "read:user repo",
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Start RFC-8628 GitHub Device Authorization Flow (no client secret needed)."""
    clean_id = client_id.strip()
    if not clean_id:
        raise ValueError("GitHub client_id is required")
    with httpx.Client(timeout=15.0, transport=transport, follow_redirects=False) as client:
        resp = client.post(
            "https://github.com/login/device/code",
            headers={"Accept": "application/json"},
            json={"client_id": clean_id, "scope": scope.strip()},
        )
        if resp.is_error:
            raise RuntimeError(f"GitHub device authorization start failed (HTTP {resp.status_code}).")
        data = dict(resp.json())
        if not data.get("device_code") or not data.get("user_code"):
            raise RuntimeError("GitHub did not return a device_code/user_code.")
        return data


def poll_github_device_token(
    *,
    client_id: str,
    device_code: str,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Poll GitHub once for Device Flow authorization completion."""
    with httpx.Client(timeout=15.0, transport=transport, follow_redirects=False) as client:
        resp = client.post(
            "https://github.com/login/oauth/access_token",
            headers={"Accept": "application/json"},
            json={
                "client_id": client_id.strip(),
                "device_code": device_code.strip(),
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            },
        )
        if resp.is_error:
            raise RuntimeError(f"GitHub device polling failed (HTTP {resp.status_code}).")
        return dict(resp.json())


def exchange_github_oauth_code(
    *,
    client_id: str,
    client_secret: str,
    code: str,
    redirect_uri: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Exchange a GitHub OAuth / App code for a scoped access token."""
    payload: dict[str, str] = {
        "client_id": client_id.strip(),
        "client_secret": client_secret.strip(),
        "code": code.strip(),
    }
    if redirect_uri:
        payload["redirect_uri"] = redirect_uri.strip()
    with httpx.Client(timeout=15.0, transport=transport, follow_redirects=False) as client:
        resp = client.post(
            "https://github.com/login/oauth/access_token",
            headers={"Accept": "application/json"},
            json=payload,
        )
        if resp.is_error:
            raise RuntimeError(f"GitHub OAuth token exchange failed (HTTP {resp.status_code}).")
        data = resp.json()
        if not data.get("access_token"):
            raise RuntimeError(str(data.get("error_description") or data.get("error") or "Missing GitHub access_token."))
        return dict(data)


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

    def list_branches(self, repository: str, *, limit: int = 30) -> list[dict[str, Any]]:
        slug = self._require_repo(repository)
        qs = urlencode({"per_page": min(100, max(1, limit))})
        resp = self._reader._request("GET", f"/repos/{slug}/branches?{qs}")
        if resp.is_error:
            raise RuntimeError(f"Failed to list branches (HTTP {resp.status_code}).")
        return [
            {
                "name": str(item.get("name", "")),
                "sha": str((item.get("commit") or {}).get("sha", "")),
                "protected": bool(item.get("protected", False)),
            }
            for item in resp.json()
        ]

    def read_file(self, repository: str, file_path: str, *, ref: str | None = None) -> dict[str, Any]:
        slug = self._require_repo(repository)
        clean_path = file_path.strip().lstrip("/")
        suffix = f"?{urlencode({'ref': ref})}" if ref else ""
        resp = self._reader._request("GET", f"/repos/{slug}/contents/{quote(clean_path, safe='/')}{suffix}")
        if resp.is_error:
            raise RuntimeError(f"Failed to read '{clean_path}' (HTTP {resp.status_code}).")
        data = resp.json()
        raw_content = str(data.get("content") or "")
        encoding = str(data.get("encoding") or "base64")
        text = (
            base64.b64decode(raw_content.encode("ascii"), validate=False).decode("utf-8", errors="replace")
            if encoding == "base64" and raw_content
            else raw_content
        )
        return {
            "path": str(data.get("path") or clean_path),
            "sha": str(data.get("sha") or ""),
            "size": int(data.get("size") or len(text)),
            "content": text[:100_000],
        }

    def search_code(self, repository: str, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        slug = self._require_repo(repository)
        qs = urlencode({"q": f"{query.strip()} repo:{slug}", "per_page": min(30, max(1, limit))})
        resp = self._reader._request("GET", f"/search/code?{qs}")
        if resp.is_error:
            raise RuntimeError(f"GitHub code search failed (HTTP {resp.status_code}).")
        items = resp.json().get("items", [])
        return [
            {
                "name": str(item.get("name", "")),
                "path": str(item.get("path", "")),
                "sha": str(item.get("sha", "")),
                "html_url": str(item.get("html_url", "")),
            }
            for item in items
        ]

    def list_commits(self, repository: str, *, branch: str | None = None, limit: int = 15) -> list[dict[str, Any]]:
        slug = self._require_repo(repository)
        params: dict[str, Any] = {"per_page": min(50, max(1, limit))}
        if branch:
            params["sha"] = branch
        resp = self._reader._request("GET", f"/repos/{slug}/commits?{urlencode(params)}")
        if resp.is_error:
            raise RuntimeError(f"Failed to list commits (HTTP {resp.status_code}).")
        out: list[dict[str, Any]] = []
        for item in resp.json():
            commit_obj = item.get("commit") or {}
            author_obj = commit_obj.get("author") or {}
            out.append({
                "sha": str(item.get("sha", "")),
                "message": str(commit_obj.get("message", "")).splitlines()[0] if commit_obj.get("message") else "",
                "author": str(author_obj.get("name", "")),
                "date": str(author_obj.get("date", "")),
            })
        return out

    def list_issues(self, repository: str, *, state: str = "open", limit: int = 15) -> list[dict[str, Any]]:
        slug = self._require_repo(repository)
        if not self.permissions.issues_read:
            raise PermissionError("GitHub issues:read permission is required.")
        qs = urlencode({"state": state, "per_page": min(50, max(1, limit))})
        resp = self._reader._request("GET", f"/repos/{slug}/issues?{qs}")
        if resp.is_error:
            raise RuntimeError(f"Failed to list issues (HTTP {resp.status_code}).")
        return [
            {
                "number": int(item.get("number", 0)),
                "title": str(item.get("title", "")),
                "state": str(item.get("state", "")),
                "html_url": str(item.get("html_url", "")),
            }
            for item in resp.json()
            if "pull_request" not in item
        ]

    def list_pull_requests(self, repository: str, *, state: str = "open", limit: int = 15) -> list[dict[str, Any]]:
        slug = self._require_repo(repository)
        if not self.permissions.pull_requests_read:
            raise PermissionError("GitHub pull_requests:read permission is required.")
        qs = urlencode({"state": state, "per_page": min(50, max(1, limit))})
        resp = self._reader._request("GET", f"/repos/{slug}/pulls?{qs}")
        if resp.is_error:
            raise RuntimeError(f"Failed to list pull requests (HTTP {resp.status_code}).")
        return [
            {
                "number": int(item.get("number", 0)),
                "title": str(item.get("title", "")),
                "state": str(item.get("state", "")),
                "draft": bool(item.get("draft", False)),
                "head_ref": str((item.get("head") or {}).get("ref", "")),
                "base_ref": str((item.get("base") or {}).get("ref", "")),
                "html_url": str(item.get("html_url", "")),
            }
            for item in resp.json()
        ]

    def inspect_pull_request(self, repository: str, pr_number: int) -> dict[str, Any]:
        slug = self._require_repo(repository)
        if not self.permissions.pull_requests_read:
            raise PermissionError("GitHub pull_requests:read permission is required.")
        pr_resp = self._reader._request("GET", f"/repos/{slug}/pulls/{pr_number}")
        if pr_resp.is_error:
            raise RuntimeError(f"Failed to read PR #{pr_number} (HTTP {pr_resp.status_code}).")
        files_resp = self._reader._request("GET", f"/repos/{slug}/pulls/{pr_number}/files?per_page=30")
        pr = pr_resp.json()
        changed_files = (
            [
                {
                    "filename": str(f.get("filename", "")),
                    "status": str(f.get("status", "")),
                    "additions": int(f.get("additions", 0)),
                    "deletions": int(f.get("deletions", 0)),
                }
                for f in files_resp.json()
            ]
            if not files_resp.is_error
            else []
        )
        return {
            "number": int(pr.get("number", pr_number)),
            "title": str(pr.get("title", "")),
            "body": str(pr.get("body") or "")[:4000],
            "state": str(pr.get("state", "")),
            "draft": bool(pr.get("draft", False)),
            "head_ref": str((pr.get("head") or {}).get("ref", "")),
            "base_ref": str((pr.get("base") or {}).get("ref", "")),
            "html_url": str(pr.get("html_url", "")),
            "changed_files": changed_files,
        }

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


__all__ = [
    "UserGitHubClient",
    "UserGitHubPermissions",
    "build_github_app_install_url",
    "build_github_oauth_authorize_url",
    "exchange_github_oauth_code",
    "poll_github_device_token",
    "request_github_device_code",
]
