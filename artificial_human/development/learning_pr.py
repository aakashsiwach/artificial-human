"""Safe learning-to-Pull-Request bridge for owner-reviewed code evolution.

This module connects verified ImprovementProposals (from measured benchmark gaps
or approved learning candidates) to isolated GitHub Pull Requests.

Safety invariants:
- Never mutates the running checkout or local filesystem source files.
- Never merges or deploys a Pull Request; every PR awaits human owner review.
- Never converts raw chat text, personal memories, or camera data into code.
- Re-validates every diff through SafeSelfDevelopment before creating any PR.
"""
from __future__ import annotations

import base64
from collections import deque
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import quote

import httpx

from artificial_human.development.self_development import (
    HumanApprovalRecord,
    ImprovementProposal,
    SafeSelfDevelopment,
    SandboxCheckResult,
    SandboxEvidence,
    RollbackPlan,
)


_REPO_SLUG = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass(frozen=True, slots=True)
class PullRequestResult:
    """Immutable record of an opened GitHub Pull Request awaiting owner review."""

    proposal_id: str
    repository: str
    branch: str
    base_branch: str
    pr_number: int
    pr_url: str
    commit_sha: str
    reviewers_requested: tuple[str, ...]
    merged: bool = False


def apply_unified_diff_to_files(
    diff: str,
    existing_files: dict[str, str | None],
) -> dict[str, str]:
    """Apply a SafeSelfDevelopment-validated unified diff purely in memory.

    ``existing_files`` maps each path touched by ``diff`` to its UTF-8 content
    on the base branch, or ``None`` if the file is newly created by the patch.
    """
    validator = SafeSelfDevelopment()
    expected_paths = validator._validate_diff(diff)
    matches = list(re.finditer(r"(?m)^diff --git a/(.+) b/(.+)$", diff))
    updated_files: dict[str, str] = {}

    for index, match in enumerate(matches):
        old_path, new_path = match.groups()
        if old_path != new_path or old_path not in expected_paths:
            raise ValueError(f"Unexpected diff target path: {old_path}")
        block_end = matches[index + 1].start() if index + 1 < len(matches) else len(diff)
        block = diff[match.start():block_end]
        lines = block.splitlines(keepends=True)

        is_new_file = any(line.rstrip("\r\n") == "--- /dev/null" for line in lines)
        base_content = existing_files.get(old_path)
        if is_new_file and base_content is not None:
            raise ValueError(f"Patch creates {old_path}, which already exists on base branch")
        if not is_new_file and base_content is None:
            raise ValueError(f"Base content missing for modified file: {old_path}")

        source_lines = [] if base_content is None else base_content.splitlines(keepends=True)
        out_lines: list[str] = []
        cursor = 0
        line_idx = 0
        while line_idx < len(lines) and not lines[line_idx].startswith("@@ "):
            line_idx += 1
        if line_idx >= len(lines):
            raise ValueError(f"Patch for {old_path} contains no hunks")

        while line_idx < len(lines):
            header = lines[line_idx]
            hunk_match = _HUNK_HEADER.match(header)
            if not hunk_match:
                raise ValueError(f"Malformed hunk header in {old_path}: {header!r}")
            old_start = int(hunk_match.group(1))
            old_count = int(hunk_match.group(2) or "1")
            target_idx = max(0, old_start - 1) if old_count > 0 or old_start > 0 else 0
            if target_idx < cursor or target_idx > len(source_lines):
                raise ValueError(f"Hunk offset out of bounds in {old_path}")
            out_lines.extend(source_lines[cursor:target_idx])
            cursor = target_idx
            line_idx += 1

            consumed_old = 0
            while line_idx < len(lines) and not lines[line_idx].startswith("@@ "):
                hline = lines[line_idx]
                if hline.startswith("\\ No newline at end of file"):
                    if out_lines:
                        out_lines[-1] = out_lines[-1].rstrip("\r\n")
                    line_idx += 1
                    continue
                if not hline:
                    line_idx += 1
                    continue
                tag, body = hline[0], hline[1:]
                if tag == " ":
                    if cursor >= len(source_lines) or source_lines[cursor].rstrip("\r\n") != body.rstrip("\r\n"):
                        raise ValueError(f"Patch context mismatch in {old_path}")
                    out_lines.append(source_lines[cursor])
                    cursor += 1
                    consumed_old += 1
                elif tag == "-":
                    if cursor >= len(source_lines) or source_lines[cursor].rstrip("\r\n") != body.rstrip("\r\n"):
                        raise ValueError(f"Patch deletion mismatch in {old_path}")
                    cursor += 1
                    consumed_old += 1
                elif tag == "+":
                    out_lines.append(body)
                else:
                    raise ValueError(f"Unexpected diff line prefix in {old_path}: {tag!r}")
                line_idx += 1
            if consumed_old != old_count:
                raise ValueError(f"Hunk line count mismatch in {old_path}")

        out_lines.extend(source_lines[cursor:])
        updated_files[old_path] = "".join(out_lines)

    if set(updated_files) != set(expected_paths):
        raise ValueError("Applied files do not match validated proposal manifest")
    return updated_files


class LearningProposalRegistry:
    """Bounded store for learning-triggered ImprovementProposals.

    Defaults to RAM-only state; optional ``storage_path`` enables owner-configured
    JSON persistence across restarts without auto-merging or mutating code.
    """

    def __init__(
        self,
        *,
        max_proposals: int = 32,
        storage_path: str | Path | None = None,
    ) -> None:
        if isinstance(max_proposals, bool) or max_proposals < 1:
            raise ValueError("max_proposals must be a positive integer")
        self._order: deque[str] = deque(maxlen=max_proposals)
        self._proposals: dict[str, ImprovementProposal] = {}
        self._evidence: dict[str, SandboxEvidence] = {}
        self._approvals: dict[str, HumanApprovalRecord] = {}
        self._prs: dict[str, PullRequestResult] = {}
        configured_path = storage_path or os.getenv("ARTIFICIAL_HUMAN_PROPOSAL_STORE_PATH", "").strip()
        self.storage_path: Path | None = Path(configured_path) if configured_path else None
        if self.storage_path is not None:
            self._load_from_disk()

    def _save_to_disk(self) -> None:
        if self.storage_path is None:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "order": list(self._order),
            "proposals": {
                pid: {
                    **asdict(prop),
                    "checks": list(prop.checks),
                    "file_paths": list(prop.file_paths),
                    "rollback_plan": asdict(prop.rollback_plan),
                }
                for pid, prop in self._proposals.items()
            },
            "evidence": {
                pid: {
                    **asdict(ev),
                    "results": [asdict(r) for r in ev.results],
                }
                for pid, ev in self._evidence.items()
            },
            "approvals": {pid: asdict(app) for pid, app in self._approvals.items()},
            "prs": {
                pid: {
                    **asdict(pr),
                    "reviewers_requested": list(pr.reviewers_requested),
                }
                for pid, pr in self._prs.items()
            },
        }
        self.storage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load_from_disk(self) -> None:
        if self.storage_path is None or not self.storage_path.is_file():
            return
        try:
            raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        guard = SafeSelfDevelopment()
        proposals_map = raw.get("proposals") or {}
        evidence_map = raw.get("evidence") or {}
        approvals_map = raw.get("approvals") or {}
        prs_map = raw.get("prs") or {}
        for pid in raw.get("order", []):
            pdata = proposals_map.get(pid)
            if not isinstance(pdata, dict):
                continue
            try:
                rb = pdata["rollback_plan"]
                proposal = ImprovementProposal(
                    identifier=pdata["identifier"],
                    hypothesis=pdata["hypothesis"],
                    base_revision=pdata["base_revision"],
                    diff=pdata["diff"],
                    file_paths=tuple(pdata["file_paths"]),
                    checks=tuple(pdata["checks"]),
                    patch_digest=pdata["patch_digest"],
                    rollback_plan=RollbackPlan(
                        base_revision=rb["base_revision"],
                        proposal_digest=rb["proposal_digest"],
                        instructions=tuple(rb["instructions"]),
                    ),
                    trigger_benchmark_id=pdata.get("trigger_benchmark_id"),
                    trigger_evidence_digest=pdata.get("trigger_evidence_digest"),
                    author_model=pdata.get("author_model"),
                    status=pdata.get("status", "proposed"),
                )
                guard._validate_proposal(proposal)
                self._order.append(pid)
                self._proposals[pid] = proposal
            except (KeyError, TypeError, ValueError):
                continue
            ev_data = evidence_map.get(pid)
            if isinstance(ev_data, dict):
                try:
                    self._evidence[pid] = SandboxEvidence(
                        proposal_id=ev_data["proposal_id"],
                        base_revision=ev_data["base_revision"],
                        results=tuple(SandboxCheckResult(**r) for r in ev_data.get("results", [])),
                        verified=bool(ev_data["verified"]),
                        status=str(ev_data["status"]),
                        failure_reason=ev_data.get("failure_reason"),
                        evidence_digest=str(ev_data["evidence_digest"]),
                    )
                except (KeyError, TypeError, ValueError):
                    pass
            app_data = approvals_map.get(pid)
            if isinstance(app_data, dict):
                try:
                    self._approvals[pid] = HumanApprovalRecord(**app_data)
                except (TypeError, ValueError):
                    pass
            pr_data = prs_map.get(pid)
            if isinstance(pr_data, dict):
                try:
                    self._prs[pid] = PullRequestResult(
                        proposal_id=pr_data["proposal_id"],
                        repository=pr_data["repository"],
                        branch=pr_data["branch"],
                        base_branch=pr_data["base_branch"],
                        pr_number=int(pr_data["pr_number"]),
                        pr_url=pr_data["pr_url"],
                        commit_sha=pr_data["commit_sha"],
                        reviewers_requested=tuple(pr_data.get("reviewers_requested", ())),
                        merged=bool(pr_data.get("merged", False)),
                    )
                except (KeyError, TypeError, ValueError):
                    pass

    def record(
        self,
        proposal: ImprovementProposal,
        *,
        evidence: SandboxEvidence | None = None,
    ) -> ImprovementProposal:
        SafeSelfDevelopment()._validate_proposal(proposal)
        if proposal.identifier not in self._proposals and len(self._order) == self._order.maxlen:
            evicted = self._order.popleft()
            self._proposals.pop(evicted, None)
            self._evidence.pop(evicted, None)
            self._approvals.pop(evicted, None)
            self._prs.pop(evicted, None)
        if proposal.identifier not in self._proposals:
            self._order.append(proposal.identifier)
        self._proposals[proposal.identifier] = proposal
        if evidence is not None:
            self._evidence[proposal.identifier] = evidence
        self._save_to_disk()
        return proposal

    def get(self, proposal_id: str) -> ImprovementProposal | None:
        return self._proposals.get(proposal_id)

    def evidence_for(self, proposal_id: str) -> SandboxEvidence | None:
        return self._evidence.get(proposal_id)

    def approve(
        self,
        proposal_id: str,
        *,
        approval_reference: str,
        scope: str = "commit_only",
    ) -> HumanApprovalRecord:
        proposal = self._proposals.get(proposal_id)
        if proposal is None:
            raise KeyError(f"Unknown proposal_id: {proposal_id}")
        if not approval_reference.strip():
            raise ValueError("approval_reference is required")
        ev = self._evidence.get(proposal_id)
        if ev is not None and not ev.verified:
            raise ValueError("Cannot approve a proposal with failed/unverified sandbox evidence")
        evidence_digest = (
            ev.evidence_digest
            if ev is not None
            else (proposal.trigger_evidence_digest or proposal.patch_digest)
        )
        record = HumanApprovalRecord(
            proposal_id=proposal.identifier,
            proposal_digest=proposal.patch_digest,
            evidence_digest=evidence_digest,
            approval_reference=approval_reference.strip(),
            scope=scope,
        )
        self._approvals[proposal_id] = record
        self._save_to_disk()
        return record

    def approval_for(self, proposal_id: str) -> HumanApprovalRecord | None:
        return self._approvals.get(proposal_id)

    def record_pr(self, result: PullRequestResult) -> None:
        if result.proposal_id in self._proposals:
            self._prs[result.proposal_id] = result
            self._save_to_disk()

    def pr_for(self, proposal_id: str) -> PullRequestResult | None:
        return self._prs.get(proposal_id)

    def list_entries(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        for pid in reversed(self._order):
            proposal = self._proposals[pid]
            ev = self._evidence.get(pid)
            app = self._approvals.get(pid)
            pr = self._prs.get(pid)
            entries.append({
                "identifier": proposal.identifier,
                "hypothesis": proposal.hypothesis,
                "base_revision": proposal.base_revision,
                "file_paths": list(proposal.file_paths),
                "checks": list(proposal.checks),
                "patch_digest": proposal.patch_digest,
                "trigger_benchmark_id": proposal.trigger_benchmark_id,
                "author_model": proposal.author_model,
                "status": "pr_opened_awaiting_merge" if pr else proposal.status,
                "sandbox_verified": bool(ev and ev.verified),
                "owner_approved": app is not None,
                "approval_reference": app.approval_reference if app is not None else None,
                "diff": proposal.diff,
                "rollback": list(proposal.rollback_plan.instructions),
                "pull_request": (
                    {
                        "number": pr.pr_number,
                        "url": pr.pr_url,
                        "branch": pr.branch,
                        "base_branch": pr.base_branch,
                        "commit_sha": pr.commit_sha,
                        "merged": False,
                    }
                    if pr
                    else None
                ),
            })
        return entries


class GitHubPullRequestPublisher:
    """Create isolated GitHub Pull Requests for owner-reviewed learning patches.

    Never auto-merges. Uses GitHub's REST API so GitHub notifies the repository
    owner / requested reviewers via email when a new PR is opened.
    """

    API_BASE = "https://api.github.com"

    def __init__(
        self,
        *,
        token: str,
        repository: str,
        base_branch: str = "main",
        reviewers: tuple[str, ...] = (),
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not token.strip():
            raise ValueError("GitHub token is required for PR creation")
        if not _REPO_SLUG.fullmatch(repository.strip()):
            raise ValueError("repository must be in 'owner/name' format")
        if not base_branch.strip():
            raise ValueError("base_branch is required")
        self.token = token.strip()
        self.repository = repository.strip()
        self.base_branch = base_branch.strip()
        self.reviewers = tuple(r.strip() for r in reviewers if r.strip())
        self._client = httpx.Client(
            timeout=30.0,
            transport=transport,
            follow_redirects=False,
        )

    @classmethod
    def from_env(cls) -> GitHubPullRequestPublisher | None:
        enabled = os.getenv("ARTIFICIAL_HUMAN_PR_AUTOMATION_ENABLED", "").strip().lower() in {
            "1", "true", "yes",
        }
        token = os.getenv("ARTIFICIAL_HUMAN_GITHUB_TOKEN", "").strip()
        repo = os.getenv("ARTIFICIAL_HUMAN_GITHUB_REPO", "").strip()
        if not enabled or not token or not _REPO_SLUG.fullmatch(repo):
            return None
        base_branch = os.getenv("ARTIFICIAL_HUMAN_GITHUB_BASE_BRANCH", "main").strip() or "main"
        raw_reviewers = os.getenv("ARTIFICIAL_HUMAN_GITHUB_REVIEWER", "")
        reviewers = tuple(item.strip() for item in raw_reviewers.split(",") if item.strip())
        return cls(
            token=token,
            repository=repo,
            base_branch=base_branch,
            reviewers=reviewers,
        )

    @staticmethod
    def status_from_env() -> dict[str, Any]:
        enabled = os.getenv("ARTIFICIAL_HUMAN_PR_AUTOMATION_ENABLED", "").strip().lower() in {
            "1", "true", "yes",
        }
        token = os.getenv("ARTIFICIAL_HUMAN_GITHUB_TOKEN", "").strip()
        repo = os.getenv("ARTIFICIAL_HUMAN_GITHUB_REPO", "").strip()
        base_branch = os.getenv("ARTIFICIAL_HUMAN_GITHUB_BASE_BRANCH", "main").strip() or "main"
        reviewer = os.getenv("ARTIFICIAL_HUMAN_GITHUB_REVIEWER", "").strip() or None
        configured = bool(enabled and token and _REPO_SLUG.fullmatch(repo))
        return {
            "enabled": enabled,
            "configured": configured,
            "repository": repo or None,
            "base_branch": base_branch,
            "reviewer": reviewer,
            "auto_merge": False,
        }

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "artificial-human-learning-pr",
        }

    def _request(self, method: str, path: str, *, json_body: dict[str, Any] | None = None) -> httpx.Response:
        response = self._client.request(
            method,
            f"{self.API_BASE}{path}",
            headers=self._headers(),
            json=json_body,
        )
        return response

    @staticmethod
    def _format_pr_body(
        proposal: ImprovementProposal,
        evidence: SandboxEvidence | None,
    ) -> str:
        checks_text = ", ".join(f"`{c}`" for c in proposal.checks)
        files_text = "\n".join(f"- `{p}`" for p in proposal.file_paths)
        rollback_text = "\n".join(f"- {step}" for step in proposal.rollback_plan.instructions)
        evidence_line = (
            f"- **Sandbox verification:** `{evidence.status}` (`{evidence.evidence_digest[:12]}`)"
            if evidence is not None
            else "- **Sandbox verification:** Pending full GitHub Actions CI run on this PR."
        )
        trigger_line = (
            f"- **Trigger benchmark:** `{proposal.trigger_benchmark_id}` (`{(proposal.trigger_evidence_digest or '')[:12]}`)"
            if proposal.trigger_benchmark_id
            else "- **Trigger:** Verified in-process learning proposal"
        )
        return (
            "## Self-Learning Code Proposal (Awaiting Owner Review)\n\n"
            f"**Hypothesis:** {proposal.hypothesis}\n\n"
            "### Provenance & Checks\n"
            f"- **Proposal ID:** `{proposal.identifier}`\n"
            f"- **Base revision:** `{proposal.base_revision}`\n"
            f"- **Patch SHA-256:** `{proposal.patch_digest}`\n"
            f"{trigger_line}\n"
            f"{evidence_line}\n"
            f"- **Allowlisted checks:** {checks_text}\n\n"
            "### Changed Files\n"
            f"{files_text}\n\n"
            "### Rollback Plan\n"
            f"{rollback_text}\n\n"
            "---\n"
            "> **Safety boundary:** Opened automatically for owner inspection. "
            "Never auto-merged; review CI checks and merge manually.\n"
        )

    def create_pull_request(
        self,
        proposal: ImprovementProposal,
        *,
        evidence: SandboxEvidence | None = None,
    ) -> PullRequestResult:
        SafeSelfDevelopment()._validate_proposal(proposal)
        if evidence is not None and not evidence.verified:
            raise ValueError("Cannot open a Pull Request when sandbox verification failed")
        branch = f"learning/{proposal.identifier}"
        repo_path = f"/repos/{self.repository}"

        # 1. Resolve base branch head commit & tree SHA.
        ref_resp = self._request("GET", f"{repo_path}/git/ref/heads/{quote(self.base_branch, safe='')}")
        if ref_resp.is_error:
            raise RuntimeError(f"Failed to read base branch '{self.base_branch}' (HTTP {ref_resp.status_code}).")
        base_commit_sha = str(ref_resp.json()["object"]["sha"])
        commit_resp = self._request("GET", f"{repo_path}/git/commits/{base_commit_sha}")
        if commit_resp.is_error:
            raise RuntimeError(f"Failed to read base commit (HTTP {commit_resp.status_code}).")
        base_tree_sha = str(commit_resp.json()["tree"]["sha"])

        # 2. Fetch existing base-branch contents for modified files and apply diff in memory.
        existing_files: dict[str, str | None] = {}
        for path in proposal.file_paths:
            content_resp = self._request(
                "GET",
                f"{repo_path}/contents/{quote(path, safe='/')}?ref={base_commit_sha}",
            )
            if content_resp.status_code == 404:
                existing_files[path] = None
            elif content_resp.is_error:
                raise RuntimeError(f"Failed to fetch '{path}' from GitHub (HTTP {content_resp.status_code}).")
            else:
                payload = content_resp.json()
                raw_b64 = str(payload.get("content", "")).replace("\n", "")
                existing_files[path] = base64.b64decode(raw_b64).decode("utf-8")

        updated_files = apply_unified_diff_to_files(proposal.diff, existing_files)

        # 3. Create tree + atomic commit + branch ref via Git Data API.
        tree_entries = [
            {
                "path": path,
                "mode": "100644",
                "type": "blob",
                "content": text,
            }
            for path, text in sorted(updated_files.items())
        ]
        tree_resp = self._request(
            "POST",
            f"{repo_path}/git/trees",
            json_body={"base_tree": base_tree_sha, "tree": tree_entries},
        )
        if tree_resp.is_error:
            raise RuntimeError(f"Failed to create Git tree (HTTP {tree_resp.status_code}).")
        new_tree_sha = str(tree_resp.json()["sha"])

        commit_message = (
            f"chore(self-learning): {proposal.hypothesis[:72]}\n\n"
            f"Proposal-Id: {proposal.identifier}\n"
            f"Patch-Sha256: {proposal.patch_digest}\n"
            f"Base-Revision: {proposal.base_revision}\n"
        )
        new_commit_resp = self._request(
            "POST",
            f"{repo_path}/git/commits",
            json_body={
                "message": commit_message,
                "tree": new_tree_sha,
                "parents": [base_commit_sha],
            },
        )
        if new_commit_resp.is_error:
            raise RuntimeError(f"Failed to create Git commit (HTTP {new_commit_resp.status_code}).")
        new_commit_sha = str(new_commit_resp.json()["sha"])

        create_ref_resp = self._request(
            "POST",
            f"{repo_path}/git/refs",
            json_body={"ref": f"refs/heads/{branch}", "sha": new_commit_sha},
        )
        if create_ref_resp.status_code == 422:
            # Update existing branch for the same proposal ID if re-proposed.
            update_resp = self._request(
                "PATCH",
                f"{repo_path}/git/refs/heads/{quote(branch, safe='/')}",
                json_body={"sha": new_commit_sha, "force": False},
            )
            if update_resp.is_error:
                raise RuntimeError(f"Branch '{branch}' already exists and could not be updated (HTTP {update_resp.status_code}).")
        elif create_ref_resp.is_error:
            raise RuntimeError(f"Failed to create branch '{branch}' (HTTP {create_ref_resp.status_code}).")

        # 4. Open Pull Request (or return existing open PR for this branch).
        owner_login = self.repository.split("/", 1)[0]
        existing_prs = self._request(
            "GET",
            f"{repo_path}/pulls?state=open&head={quote(f'{owner_login}:{branch}', safe=':')}",
        )
        if not existing_prs.is_error and isinstance(existing_prs.json(), list) and existing_prs.json():
            pr_data = existing_prs.json()[0]
        else:
            pr_resp = self._request(
                "POST",
                f"{repo_path}/pulls",
                json_body={
                    "title": f"[Self-Learning] {proposal.hypothesis[:90]}",
                    "head": branch,
                    "base": self.base_branch,
                    "body": self._format_pr_body(proposal, evidence),
                },
            )
            if pr_resp.is_error:
                raise RuntimeError(f"Failed to open Pull Request (HTTP {pr_resp.status_code}).")
            pr_data = pr_resp.json()

        pr_number = int(pr_data["number"])
        pr_url = str(pr_data["html_url"])

        # 5. Best-effort labels + reviewer request (triggers GitHub email notification).
        self._request(
            "POST",
            f"{repo_path}/issues/{pr_number}/labels",
            json_body={"labels": ["self-learning", "awaiting-owner-review"]},
        )
        requested: tuple[str, ...] = ()
        if self.reviewers:
            rev_resp = self._request(
                "POST",
                f"{repo_path}/pulls/{pr_number}/requested_reviewers",
                json_body={"reviewers": list(self.reviewers)},
            )
            if not rev_resp.is_error:
                requested = self.reviewers

        return PullRequestResult(
            proposal_id=proposal.identifier,
            repository=self.repository,
            branch=branch,
            base_branch=self.base_branch,
            pr_number=pr_number,
            pr_url=pr_url,
            commit_sha=new_commit_sha,
            reviewers_requested=requested,
            merged=False,
        )

    def close(self) -> None:
        self._client.close()
