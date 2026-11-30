"""Milestone 1: Universal knowledge access — GitHub App/OAuth, search, repo ingestion, and docs crawler.

Safety & rate-limit boundaries:
- HTTPS public endpoints only; rejects loopback/private/link-local hosts and validates every redirect target.
- Never executes fetched code or HTML; all crawled content is parsed strictly as untrusted data.
- Enforces bounded response sizes, page counts, depth limits, pagination caps, and rate-limit backoff.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
import hashlib
from html.parser import HTMLParser
import os
import re
import time
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

import httpx

from artificial_human.brain.providers.openai_compatible import _is_disallowed_public_host

_GITHUB_API_URL = "https://api.github.com"
_REPO_SLUG = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_NEXT_LINK_RE = re.compile(r'<([^>]+)>\s*;\s*rel="next"')
_SKIP_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".svg", ".pdf",
    ".zip", ".tar", ".gz", ".whl", ".exe", ".dll", ".so", ".dylib",
    ".bin", ".dat", ".mp3", ".mp4", ".wav", ".woff", ".woff2", ".ttf",
})


def validate_public_https_url(url: str) -> str:
    """Validate that a target URL uses HTTPS on a public, non-private host."""
    candidate = url.strip()
    parsed = urlsplit(candidate)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("External knowledge URLs must use HTTPS with a valid hostname.")
    if parsed.username or parsed.password:
        raise ValueError("External knowledge URLs must not embed credentials.")
    if _is_disallowed_public_host(parsed.hostname):
        raise ValueError(f"Blocked non-public host: {parsed.hostname}")
    return candidate


@dataclass(frozen=True, slots=True)
class GitHubPermissions:
    """Explicit repository permission flags required by GitHub operations."""

    contents_read: bool = True
    metadata_read: bool = True
    contents_write: bool = False
    pull_requests: bool = False
    issues: bool = False

    def verify(self, *, require_write: bool = False, require_pr: bool = False) -> None:
        if not self.contents_read or not self.metadata_read:
            raise PermissionError("Repository read permissions (contents_read, metadata_read) are required.")
        if require_write and not self.contents_write:
            raise PermissionError("contents_write permission is required for branch or commit operations.")
        if require_pr and not self.pull_requests:
            raise PermissionError("pull_requests permission is required to open or manage Pull Requests.")


@dataclass(frozen=True, slots=True)
class RepositorySummary:
    """Metadata summary returned from repository discovery or search."""

    full_name: str
    default_branch: str
    html_url: str
    description: str
    language: str
    license_spdx: str
    stars: int
    private: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class IngestedRepository:
    """Bounded source snapshot of an ingested GitHub repository."""

    repository: str
    ref: str
    commit_sha: str
    license_spdx: str
    html_url: str
    files: dict[str, str]
    truncated: bool
    skipped_files: int
    total_bytes: int


@dataclass(frozen=True, slots=True)
class CrawledPage:
    """Structured plain-text & code extraction from a single HTML/documentation page."""

    url: str
    title: str
    text: str
    headings: tuple[str, ...]
    code_blocks: tuple[str, ...]
    links: tuple[str, ...]
    content_digest: str
    status_code: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class _StructuredHTMLReader(HTMLParser):
    """Extract clean headings, prose, code blocks, and links without executing HTML/JS."""

    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.in_title = False
        self.in_heading = False
        self.in_code = False
        self.skip_depth = 0
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.heading_buf: list[str] = []
        self.code_buf: list[str] = []
        self.headings: list[str] = []
        self.code_blocks: list[str] = []
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in {"script", "style", "noscript", "svg", "template"}:
            self.skip_depth += 1
            return
        if self.skip_depth > 0:
            return
        if lower == "title":
            self.in_title = True
        elif lower in {"h1", "h2", "h3", "h4"}:
            self.in_heading = True
            self.heading_buf.clear()
        elif lower in {"pre", "code"}:
            self.in_code = True
            self.code_buf.clear()
        elif lower == "a":
            href = dict(attrs).get("href")
            if href and not href.startswith(("#", "mailto:", "javascript:")):
                resolved = urljoin(self.base_url, href).split("#", 1)[0]
                self.links.append(resolved)

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in {"script", "style", "noscript", "svg", "template"}:
            if self.skip_depth > 0:
                self.skip_depth -= 1
            return
        if self.skip_depth > 0:
            return
        if lower == "title":
            self.in_title = False
        elif lower in {"h1", "h2", "h3", "h4"} and self.in_heading:
            self.in_heading = False
            heading = " ".join("".join(self.heading_buf).split())
            if heading:
                self.headings.append(heading[:240])
                self.text_parts.append(heading)
        elif lower in {"pre", "code"} and self.in_code:
            self.in_code = False
            snippet = "".join(self.code_buf).strip()
            if len(snippet) >= 8 and len(self.code_blocks) < 64:
                self.code_blocks.append(snippet[:4000])
        elif lower in {"p", "li", "div", "section", "article", "br", "tr"}:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.skip_depth > 0:
            return
        if self.in_title:
            self.title_parts.append(data)
        if self.in_heading:
            self.heading_buf.append(data)
        if self.in_code:
            self.code_buf.append(data)
        self.text_parts.append(data)


def parse_html_document(html_text: str, *, url: str, status_code: int = 200) -> CrawledPage:
    """Convert raw HTML into an untrusted-data structured CrawledPage."""
    reader = _StructuredHTMLReader(url)
    reader.feed(html_text)
    reader.close()
    title = " ".join("".join(reader.title_parts).split())[:240]
    raw_text = re.sub(r"[ \t]+", " ", "".join(reader.text_parts))
    cleaned_text = re.sub(r"\n{3,}", "\n\n", raw_text).strip()[:120_000]
    digest = hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()
    unique_links: list[str] = []
    seen: set[str] = set()
    for link in reader.links:
        if link not in seen:
            seen.add(link)
            unique_links.append(link)
    return CrawledPage(
        url=url,
        title=title,
        text=cleaned_text,
        headings=tuple(reader.headings[:50]),
        code_blocks=tuple(reader.code_blocks),
        links=tuple(unique_links[:200]),
        content_digest=digest,
        status_code=status_code,
    )


class GitHubKnowledgeClient:
    """Rate-limit-aware, paginated GitHub App/OAuth + public search client."""

    def __init__(
        self,
        *,
        token: str | None = None,
        permissions: GitHubPermissions | None = None,
        api_base_url: str = _GITHUB_API_URL,
        timeout_seconds: float = 20.0,
        max_retries: int = 3,
        max_backoff_seconds: float = 15.0,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.token = (
            token
            if token is not None
            else os.getenv("ARTIFICIAL_HUMAN_GITHUB_TOKEN", "").strip()
        )
        self.permissions = permissions or GitHubPermissions()
        self.api_base_url = api_base_url.rstrip("/")
        self.max_retries = max(1, min(6, max_retries))
        self.max_backoff_seconds = max(0.0, max_backoff_seconds)
        self._sleep = sleep_fn or time.sleep
        headers: dict[str, str] = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "artificial-human-knowledge/1.0",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        self._client = httpx.Client(
            timeout=timeout_seconds,
            headers=headers,
            transport=transport,
            follow_redirects=False,
        )
        self.rate_limit_remaining: int | None = None
        self.rate_limit_retries: int = 0

    @classmethod
    def exchange_app_installation_token(
        cls,
        *,
        app_jwt: str,
        installation_id: int,
        permissions: GitHubPermissions | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> tuple[GitHubKnowledgeClient, dict[str, Any]]:
        """Exchange a GitHub App JWT for a scoped installation access token."""
        if not app_jwt.strip() or installation_id <= 0:
            raise ValueError("app_jwt and positive installation_id are required")
        with httpx.Client(
            timeout=15.0,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {app_jwt.strip()}",
                "User-Agent": "artificial-human-knowledge/1.0",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            transport=transport,
        ) as auth_client:
            resp = auth_client.post(
                f"{_GITHUB_API_URL}/app/installations/{installation_id}/access_tokens"
            )
            if resp.is_error:
                raise PermissionError(
                    f"GitHub App installation token exchange failed (HTTP {resp.status_code})."
                )
            payload = resp.json()
        token = str(payload.get("token", "")).strip()
        if not token:
            raise PermissionError("GitHub App response did not include an installation token.")
        granted = payload.get("permissions") or {}
        resolved_perms = permissions or GitHubPermissions(
            contents_read=granted.get("contents") in {"read", "write", None},
            metadata_read=granted.get("metadata") in {"read", "write", None},
            contents_write=granted.get("contents") == "write",
            pull_requests=granted.get("pull_requests") == "write",
            issues=granted.get("issues") == "write",
        )
        client = cls(token=token, permissions=resolved_perms, transport=transport)
        return client, dict(payload)

    def _request(self, method: str, path_or_url: str) -> httpx.Response:
        url = (
            path_or_url
            if path_or_url.startswith("https://")
            else f"{self.api_base_url}{path_or_url}"
        )
        validate_public_https_url(url)
        for attempt in range(self.max_retries):
            response = self._client.request(method, url)
            rem_header = response.headers.get("X-RateLimit-Remaining")
            if rem_header is not None and rem_header.isdigit():
                self.rate_limit_remaining = int(rem_header)
            retry_after = response.headers.get("Retry-After")
            is_rate_limited = (
                response.status_code == 429
                or (
                    response.status_code == 403
                    and (
                        response.headers.get("X-RateLimit-Remaining") == "0"
                        or "rate limit" in response.text.casefold()
                    )
                )
            )
            if is_rate_limited and attempt + 1 < self.max_retries:
                delay = 1.0 * (2**attempt)
                if retry_after and retry_after.isdigit():
                    delay = float(retry_after)
                self.rate_limit_retries += 1
                self._sleep(min(delay, self.max_backoff_seconds))
                continue
            return response
        raise RuntimeError("Exceeded maximum GitHub API rate-limit retry attempts.")

    def _paginate(self, initial_path: str, *, max_pages: int = 5) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        next_target: str | None = initial_path
        pages = 0
        while next_target and pages < max(1, max_pages):
            resp = self._request("GET", next_target)
            if resp.is_error:
                raise RuntimeError(f"GitHub API error (HTTP {resp.status_code}).")
            data = resp.json()
            if isinstance(data, list):
                results.extend(item for item in data if isinstance(item, dict))
            elif isinstance(data, dict) and isinstance(data.get("items"), list):
                results.extend(item for item in data["items"] if isinstance(item, dict))
            elif isinstance(data, dict) and isinstance(data.get("repositories"), list):
                results.extend(item for item in data["repositories"] if isinstance(item, dict))
            else:
                break
            pages += 1
            link_header = resp.headers.get("Link", "")
            match = _NEXT_LINK_RE.search(link_header)
            next_target = match.group(1) if match else None
        return results

    @staticmethod
    def _to_summary(item: dict[str, Any]) -> RepositorySummary:
        license_info = item.get("license") or {}
        spdx = (
            str(license_info.get("spdx_id") or "NOASSERTION")
            if isinstance(license_info, dict)
            else "unknown"
        )
        return RepositorySummary(
            full_name=str(item.get("full_name", "")),
            default_branch=str(item.get("default_branch") or "main"),
            html_url=str(item.get("html_url", "")),
            description=str(item.get("description") or "")[:400],
            language=str(item.get("language") or "unknown"),
            license_spdx=spdx,
            stars=int(item.get("stargazers_count") or 0),
            private=bool(item.get("private", False)),
        )

    def discover_repositories(
        self,
        *,
        installation: bool = False,
        per_page: int = 30,
        max_pages: int = 5,
    ) -> list[RepositorySummary]:
        """Discover accessible repositories via GitHub App installation or authenticated user."""
        self.permissions.verify()
        if not self.token:
            raise PermissionError("An OAuth or GitHub App token is required for repository discovery.")
        endpoint = "/installation/repositories" if installation else "/user/repos"
        rows = self._paginate(f"{endpoint}?per_page={min(100, max(1, per_page))}", max_pages=max_pages)
        return [self._to_summary(row) for row in rows if row.get("full_name")]

    def search_repositories(
        self,
        query: str,
        *,
        language: str | None = None,
        sort: str = "stars",
        per_page: int = 20,
        max_pages: int = 3,
    ) -> list[RepositorySummary]:
        """Search public GitHub repositories across paginated results."""
        q = query.strip()
        if not q:
            raise ValueError("Search query cannot be empty.")
        if language:
            q = f"{q} language:{language.strip()}"
        path = (
            f"/search/repositories?q={quote(q)}&sort={quote(sort)}"
            f"&per_page={min(100, max(1, per_page))}"
        )
        rows = self._paginate(path, max_pages=max_pages)
        return [self._to_summary(row) for row in rows if row.get("full_name")]

    def search_code(
        self,
        query: str,
        *,
        repository: str | None = None,
        per_page: int = 20,
        max_pages: int = 2,
    ) -> list[dict[str, str]]:
        """Search code snippets across public repositories or within a specific repo."""
        q = query.strip()
        if not q:
            raise ValueError("Code search query cannot be empty.")
        if repository:
            if not _REPO_SLUG.fullmatch(repository.strip()):
                raise ValueError("repository must be owner/name")
            q = f"{q} repo:{repository.strip()}"
        rows = self._paginate(
            f"/search/code?q={quote(q)}&per_page={min(100, max(1, per_page))}",
            max_pages=max_pages,
        )
        return [
            {
                "repository": str((row.get("repository") or {}).get("full_name", repository or "")),
                "path": str(row.get("path", "")),
                "html_url": str(row.get("html_url", "")),
                "sha": str(row.get("sha", "")),
            }
            for row in rows
            if row.get("path")
        ]

    def _walk_directory_bfs(
        self,
        repository: str,
        ref: str,
        *,
        max_paths: int,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Fallback BFS over /contents when GitHub truncates recursive Git trees on large repos."""
        collected: list[dict[str, Any]] = []
        queue: deque[str] = deque([""])
        truncated = False
        while queue and len(collected) < max_paths:
            dir_path = queue.popleft()
            suffix = f"/{quote(dir_path, safe='/')}" if dir_path else ""
            resp = self._request("GET", f"/repos/{repository}/contents{suffix}?ref={quote(ref, safe='')}")
            if resp.is_error:
                raise RuntimeError(f"Failed to read directory '{dir_path}' (HTTP {resp.status_code}).")
            entries = resp.json()
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                etype = entry.get("type")
                epath = str(entry.get("path", ""))
                if etype == "dir" and epath:
                    queue.append(epath)
                elif etype == "file" and epath:
                    collected.append({
                        "path": epath,
                        "type": "blob",
                        "size": int(entry.get("size") or 0),
                    })
                    if len(collected) >= max_paths:
                        truncated = True
                        break
        return collected, truncated or bool(queue)

    def ingest_repository(
        self,
        repository: str,
        *,
        ref: str | None = None,
        extensions: tuple[str, ...] = (".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".js", ".ts"),
        max_files: int = 80,
        max_file_bytes: int = 128_000,
        max_total_bytes: int = 2_000_000,
    ) -> IngestedRepository:
        """Fetch repository metadata, commit SHA, license, and bounded source files."""
        self.permissions.verify()
        slug = repository.strip()
        if not _REPO_SLUG.fullmatch(slug):
            raise ValueError("repository must match 'owner/name'")
        repo_resp = self._request("GET", f"/repos/{slug}")
        if repo_resp.is_error:
            raise RuntimeError(f"Repository '{slug}' could not be loaded (HTTP {repo_resp.status_code}).")
        repo_data = repo_resp.json()
        summary = self._to_summary(repo_data)
        target_ref = (ref or summary.default_branch or "main").strip()

        ref_resp = self._request("GET", f"/repos/{slug}/git/ref/heads/{quote(target_ref, safe='')}")
        if ref_resp.is_error:
            commit_sha = target_ref
        else:
            commit_sha = str((ref_resp.json().get("object") or {}).get("sha", target_ref))

        tree_resp = self._request(
            "GET",
            f"/repos/{slug}/git/trees/{quote(commit_sha, safe='')}?recursive=1",
        )
        if tree_resp.is_error:
            raise RuntimeError(f"Failed to read repository tree for '{slug}' (HTTP {tree_resp.status_code}).")
        tree_json = tree_resp.json()
        tree_items = list(tree_json.get("tree") or [])
        tree_truncated = bool(tree_json.get("truncated", False))
        if tree_truncated or not tree_items:
            tree_items, bfs_truncated = self._walk_directory_bfs(slug, target_ref, max_paths=max_files * 3)
            tree_truncated = tree_truncated or bfs_truncated

        allowed_ext = tuple(e.lower() for e in extensions)
        files: dict[str, str] = {}
        skipped = 0
        total_bytes = 0
        truncated = tree_truncated

        for node in tree_items:
            if not isinstance(node, dict) or node.get("type") != "blob":
                continue
            path = str(node.get("path", ""))
            lower = path.casefold()
            if any(lower.endswith(ext) for ext in _SKIP_EXTENSIONS) or not any(
                lower.endswith(ext) for ext in allowed_ext
            ):
                skipped += 1
                continue
            size = int(node.get("size") or 0)
            if size > max_file_bytes:
                skipped += 1
                continue
            if len(files) >= max_files or total_bytes >= max_total_bytes:
                truncated = True
                break
            file_resp = self._request(
                "GET",
                f"/repos/{slug}/contents/{quote(path, safe='/')}?ref={quote(target_ref, safe='')}",
            )
            if file_resp.is_error:
                skipped += 1
                continue
            payload = file_resp.json()
            raw_b64 = str(payload.get("content", "")).replace("\n", "")
            if not raw_b64:
                skipped += 1
                continue
            import base64

            decoded = base64.b64decode(raw_b64).decode("utf-8", errors="replace")
            byte_len = len(decoded.encode("utf-8"))
            if total_bytes + byte_len > max_total_bytes:
                truncated = True
                break
            files[path] = decoded
            total_bytes += byte_len

        return IngestedRepository(
            repository=slug,
            ref=target_ref,
            commit_sha=commit_sha,
            license_spdx=summary.license_spdx,
            html_url=summary.html_url,
            files=files,
            truncated=truncated,
            skipped_files=skipped,
            total_bytes=total_bytes,
        )

    def close(self) -> None:
        self._client.close()


class DocsCrawler:
    """Bounded, SSRF-safe, robots.txt-aware same-origin HTTPS documentation reader."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 15.0,
        max_bytes_per_page: int = 512_000,
        user_agent: str = "ArtificialHumanDocsBot",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.max_bytes_per_page = max(4_096, max_bytes_per_page)
        self.user_agent = user_agent
        self._client = httpx.Client(
            timeout=timeout_seconds,
            headers={"User-Agent": user_agent, "Accept": "text/html,text/plain;q=0.9"},
            transport=transport,
            follow_redirects=False,
        )

    def _fetch_safe(self, url: str, *, max_redirects: int = 3) -> httpx.Response:
        current = validate_public_https_url(url)
        for _ in range(max_redirects + 1):
            resp = self._client.get(current)
            if resp.status_code in {301, 302, 303, 307, 308}:
                location = resp.headers.get("Location", "")
                if not location:
                    return resp
                current = validate_public_https_url(urljoin(current, location))
                continue
            return resp
        raise RuntimeError(f"Exceeded redirect limit fetching {url}")

    def _load_disallow_rules(self, origin: str) -> tuple[str, ...]:
        try:
            resp = self._fetch_safe(f"{origin}/robots.txt")
        except Exception:
            return ()
        if resp.is_error:
            return ()
        disallowed: list[str] = []
        active_group = False
        for raw_line in resp.text.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, val = (part.strip() for part in line.split(":", 1))
            lower_key = key.casefold()
            if lower_key == "user-agent":
                ua = val.casefold()
                active_group = ua == "*" or self.user_agent.casefold() in ua
            elif lower_key == "disallow" and active_group and val:
                disallowed.append(val)
        return tuple(disallowed)

    @staticmethod
    def _is_disallowed(path: str, rules: tuple[str, ...]) -> bool:
        return any(path.startswith(rule) for rule in rules)

    def crawl(
        self,
        seed_url: str,
        *,
        max_pages: int = 10,
        max_depth: int = 2,
        respect_robots: bool = True,
    ) -> list[CrawledPage]:
        """Crawl same-origin documentation pages safely and return extracted structured pages."""
        seed = validate_public_https_url(seed_url)
        seed_parts = urlsplit(seed)
        origin = f"{seed_parts.scheme}://{seed_parts.netloc}"
        disallow_rules = self._load_disallow_rules(origin) if respect_robots else ()

        queue: deque[tuple[str, int]] = deque([(seed, 0)])
        visited: set[str] = set()
        pages: list[CrawledPage] = []

        while queue and len(pages) < max(1, min(100, max_pages)):
            current_url, depth = queue.popleft()
            if current_url in visited:
                continue
            visited.add(current_url)
            parts = urlsplit(current_url)
            if f"{parts.scheme}://{parts.netloc}" != origin:
                continue
            if self._is_disallowed(parts.path or "/", disallow_rules):
                continue

            resp = self._fetch_safe(current_url)
            if resp.is_error:
                continue
            content_type = resp.headers.get("Content-Type", "text/html").casefold()
            if "html" not in content_type and "text/plain" not in content_type:
                continue
            body_text = resp.text[: self.max_bytes_per_page]
            page = (
                parse_html_document(body_text, url=current_url, status_code=resp.status_code)
                if "html" in content_type
                else CrawledPage(
                    url=current_url,
                    title=parts.path or current_url,
                    text=body_text[:120_000],
                    headings=(),
                    code_blocks=(),
                    links=(),
                    content_digest=hashlib.sha256(body_text.encode("utf-8")).hexdigest(),
                    status_code=resp.status_code,
                )
            )
            pages.append(page)
            if depth < max_depth:
                for link in page.links:
                    if link not in visited:
                        lparts = urlsplit(link)
                        if f"{lparts.scheme}://{lparts.netloc}" == origin:
                            queue.append((link, depth + 1))
        return pages

    def close(self) -> None:
        self._client.close()
