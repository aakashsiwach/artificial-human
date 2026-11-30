"""User-owned Bitbucket Cloud OAuth 2.0 / access-token client with separate read/write scopes."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import quote

import httpx

from artificial_human.autonomy.knowledge_access import validate_public_https_url

_BITBUCKET_API = "https://api.bitbucket.org/2.0"
_DISALLOWED_ADMIN_SCOPES = frozenset({"repository:admin", "repository:delete", "account:write", "webhook"})


@dataclass(frozen=True, slots=True)
class BitbucketPermissions:
    """Least-privilege Bitbucket Cloud scopes separated cleanly into read vs write."""

    repository_read: bool = True
    pullrequest_read: bool = True
    repository_write: bool = False
    pullrequest_write: bool = False

    def granted_scopes(self) -> tuple[str, ...]:
        scopes: list[str] = []
        if self.repository_read:
            scopes.append("repository")
        if self.pullrequest_read:
            scopes.append("pullrequest")
        if self.repository_write:
            scopes.append("repository:write")
        if self.pullrequest_write:
            scopes.append("pullrequest:write")
        return tuple(scopes)

    @classmethod
    def from_scopes(cls, scopes: list[str] | tuple[str, ...]) -> BitbucketPermissions:
        cleaned = {s.strip().casefold() for s in scopes if s.strip()}
        blocked = cleaned & _DISALLOWED_ADMIN_SCOPES
        if blocked:
            raise PermissionError(f"Refusing excessive Bitbucket admin/delete scopes: {sorted(blocked)}")
        return cls(
            repository_read="repository" in cleaned or "repository:write" in cleaned,
            pullrequest_read="pullrequest" in cleaned or "pullrequest:write" in cleaned,
            repository_write="repository:write" in cleaned,
            pullrequest_write="pullrequest:write" in cleaned,
        )


@dataclass(frozen=True, slots=True)
class BitbucketRepository:
    workspace: str
    slug: str
    full_name: str
    main_branch: str
    is_private: bool
    html_url: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BitbucketPullRequest:
    id: int
    title: str
    source_branch: str
    destination_branch: str
    html_url: str
    merged: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class BitbucketCloudClient:
    """User-scoped Bitbucket Cloud client enforcing allowlisted repositories & minimal scopes."""

    def __init__(
        self,
        *,
        access_token: str,
        permissions: BitbucketPermissions | None = None,
        authorized_repos: tuple[str, ...] | None = None,
        api_base_url: str = _BITBUCKET_API,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not access_token.strip():
            raise PermissionError("Bitbucket OAuth access token is required.")
        self.access_token = access_token.strip()
        self.permissions = permissions or BitbucketPermissions()
        self.authorized_repos = tuple(r.strip() for r in authorized_repos if r.strip()) if authorized_repos else None
        self.api_base_url = validate_public_https_url(api_base_url.rstrip("/"))
        self._client = httpx.Client(
            timeout=20.0,
            headers={
                "Authorization": f"Bearer {self.access_token}",
                "Accept": "application/json",
                "User-Agent": "artificial-human-bitbucket/1.0",
            },
            transport=transport,
            follow_redirects=False,
        )

    def _require_repo_access(self, workspace: str, repo_slug: str, *, require_write: bool = False, require_pr: bool = False) -> str:
        full_name = f"{workspace.strip()}/{repo_slug.strip()}"
        if not self.permissions.repository_read:
            raise PermissionError("Bitbucket 'repository' read scope is required.")
        if require_write and not self.permissions.repository_write:
            raise PermissionError("Bitbucket 'repository:write' permission must be enabled by the user.")
        if require_pr and not self.permissions.pullrequest_write:
            raise PermissionError("Bitbucket 'pullrequest:write' permission must be enabled by the user.")
        if self.authorized_repos is not None and full_name not in self.authorized_repos:
            raise PermissionError(f"Repository '{full_name}' is not in the user's authorized allowlist.")
        return full_name

    def list_workspaces(self) -> list[dict[str, str]]:
        resp = self._client.get(f"{self.api_base_url}/workspaces?pagelen=25")
        if resp.is_error:
            raise RuntimeError(f"Bitbucket workspaces lookup failed (HTTP {resp.status_code}).")
        return [
            {"slug": str(w.get("slug", "")), "name": str(w.get("name", ""))}
            for w in (resp.json().get("values") or [])
            if isinstance(w, dict) and w.get("slug")
        ]

    def list_repositories(self, workspace: str) -> list[BitbucketRepository]:
        if not self.permissions.repository_read:
            raise PermissionError("Bitbucket 'repository' read scope is required.")
        ws = quote(workspace.strip(), safe="")
        resp = self._client.get(f"{self.api_base_url}/repositories/{ws}?pagelen=50")
        if resp.is_error:
            raise RuntimeError(f"Bitbucket repository list failed (HTTP {resp.status_code}).")
        items: list[BitbucketRepository] = []
        for r in resp.json().get("values") or []:
            if not isinstance(r, dict) or not r.get("full_name"):
                continue
            full_name = str(r["full_name"])
            if self.authorized_repos is not None and full_name not in self.authorized_repos:
                continue
            main_b = str((r.get("mainbranch") or {}).get("name") or "main")
            html = str(((r.get("links") or {}).get("html") or {}).get("href") or "")
            items.append(
                BitbucketRepository(
                    workspace=workspace.strip(),
                    slug=str(r.get("slug") or full_name.split("/", 1)[-1]),
                    full_name=full_name,
                    main_branch=main_b,
                    is_private=bool(r.get("is_private", True)),
                    html_url=html,
                )
            )
        return items

    def fetch_file_tree_and_sources(
        self,
        workspace: str,
        repo_slug: str,
        *,
        ref: str = "main",
        max_files: int = 60,
        extensions: tuple[str, ...] = (".py", ".js", ".ts", ".md", ".json", ".toml"),
    ) -> dict[str, str]:
        self._require_repo_access(workspace, repo_slug)
        ws = quote(workspace.strip(), safe="")
        slug = quote(repo_slug.strip(), safe="")
        safe_ref = quote(ref.strip(), safe="")
        meta_resp = self._client.get(f"{self.api_base_url}/repositories/{ws}/{slug}/src/{safe_ref}/?max_depth=5&pagelen=100")
        if meta_resp.is_error:
            raise RuntimeError(f"Bitbucket source tree listing failed (HTTP {meta_resp.status_code}).")
        files: dict[str, str] = {}
        allowed = tuple(e.lower() for e in extensions)
        for entry in meta_resp.json().get("values") or []:
            if not isinstance(entry, dict) or entry.get("type") != "commit_file":
                continue
            path = str(entry.get("path", "")).lstrip("/")
            if not any(path.casefold().endswith(ext) for ext in allowed):
                continue
            if len(files) >= max_files:
                break
            file_resp = self._client.get(
                f"{self.api_base_url}/repositories/{ws}/{slug}/src/{safe_ref}/{quote(path, safe='/')}"
            )
            if not file_resp.is_error:
                files[path] = file_resp.text[:128_000]
        return files

    def create_branch(
        self,
        workspace: str,
        repo_slug: str,
        *,
        branch_name: str,
        target_hash: str,
    ) -> dict[str, Any]:
        self._require_repo_access(workspace, repo_slug, require_write=True)
        ws = quote(workspace.strip(), safe="")
        slug = quote(repo_slug.strip(), safe="")
        resp = self._client.post(
            f"{self.api_base_url}/repositories/{ws}/{slug}/refs/branches",
            json={"name": branch_name.strip(), "target": {"hash": target_hash.strip()}},
        )
        if resp.is_error:
            raise RuntimeError(f"Bitbucket branch creation failed (HTTP {resp.status_code}).")
        return dict(resp.json())

    def commit_files(
        self,
        workspace: str,
        repo_slug: str,
        *,
        branch: str,
        message: str,
        files: dict[str, str],
    ) -> str:
        self._require_repo_access(workspace, repo_slug, require_write=True)
        ws = quote(workspace.strip(), safe="")
        slug = quote(repo_slug.strip(), safe="")
        data_fields: dict[str, str] = {"branch": branch, "message": message}
        for rel_path, content in files.items():
            data_fields[rel_path] = content
        resp = self._client.post(
            f"{self.api_base_url}/repositories/{ws}/{slug}/src",
            data=data_fields,
        )
        if resp.is_error:
            raise RuntimeError(f"Bitbucket commit failed (HTTP {resp.status_code}).")
        payload = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        return str(payload.get("hash") or resp.headers.get("Location") or branch)

    def create_pull_request(
        self,
        workspace: str,
        repo_slug: str,
        *,
        title: str,
        source_branch: str,
        destination_branch: str = "main",
        description: str = "",
    ) -> BitbucketPullRequest:
        self._require_repo_access(workspace, repo_slug, require_write=True, require_pr=True)
        ws = quote(workspace.strip(), safe="")
        slug = quote(repo_slug.strip(), safe="")
        resp = self._client.post(
            f"{self.api_base_url}/repositories/{ws}/{slug}/pullrequests",
            json={
                "title": title[:160],
                "source": {"branch": {"name": source_branch}},
                "destination": {"branch": {"name": destination_branch}},
                "description": description[:12_000],
            },
        )
        if resp.is_error:
            raise RuntimeError(f"Bitbucket Pull Request creation failed (HTTP {resp.status_code}).")
        pr = resp.json()
        html = str(((pr.get("links") or {}).get("html") or {}).get("href") or "")
        return BitbucketPullRequest(
            id=int(pr["id"]),
            title=str(pr.get("title", title)),
            source_branch=source_branch,
            destination_branch=destination_branch,
            html_url=html,
            merged=False,
        )

    def close(self) -> None:
        self._client.close()
