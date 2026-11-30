"""Milestone 6: PR creation & review reports, owner merge gate, deploy monitor & continuous feedback."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import httpx

from artificial_human.autonomy.autonomous_coder import AutonomousCoder
from artificial_human.autonomy.code_intelligence import CodebaseIndex
from artificial_human.autonomy.knowledge_access import validate_public_https_url
from artificial_human.autonomy.persistent_learning import PersistentKnowledgeStore
from artificial_human.autonomy.validation_engine import ValidationEngine, ValidationVerdict
from artificial_human.development.learning_pr import (
    GitHubPullRequestPublisher,
    LearningProposalRegistry,
    PullRequestResult,
)
from artificial_human.development.self_development import (
    HumanApprovalRecord,
    ImprovementProposal,
)


@dataclass(frozen=True, slots=True)
class PRReviewReport:
    """Structured Markdown + machine-readable review report attached to every candidate PR."""

    proposal_id: str
    passed: bool
    summary_markdown: str
    benchmarks: tuple[dict[str, Any], ...]
    security_passed: bool
    added_symbols: tuple[str, ...]
    modified_signatures: tuple[dict[str, str], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "passed": self.passed,
            "summary_markdown": self.summary_markdown,
            "benchmarks": list(self.benchmarks),
            "security_passed": self.security_passed,
            "added_symbols": list(self.added_symbols),
            "modified_signatures": list(self.modified_signatures),
        }


@dataclass(frozen=True, slots=True)
class DeploymentVerificationResult:
    """Outcome of post-merge deployment trigger, health probe & rollback guard."""

    deployed: bool
    healthy: bool
    rolled_back: bool
    health_status: str
    rollback_reason: str | None
    commit_sha: str | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_pr_review_report(
    proposal: ImprovementProposal,
    verdict: ValidationVerdict,
    *,
    sources: tuple[str, ...] = (),
) -> PRReviewReport:
    """Format AST, test, security & benchmark evidence into a clear PR review report."""
    ast_cmp = verdict.ast_comparison
    added_syms = ast_cmp.added_symbols if ast_cmp else ()
    mod_sigs = ast_cmp.modified_signatures if ast_cmp else ()

    checks_md = "\n".join(
        f"- `{r.check}` -> exit={r.exit_code} ({r.elapsed_seconds:.3f}s)"
        for r in verdict.evidence.results
    ) or "- No sandbox checks recorded"

    if verdict.benchmarks:
        bm_rows = "\n".join(
            f"| {bm.metric} | {bm.before_value} | {bm.after_value} | {bm.delta:+} | {bm.latency_before_ms:.2f}ms -> {bm.latency_after_ms:.2f}ms |"
            for bm in verdict.benchmarks
        )
        bm_section = (
            "| Metric | Before | After | Delta | Latency |\n"
            "| --- | --- | --- | --- | --- |\n"
            f"{bm_rows}"
        )
    else:
        bm_section = "No before/after micro-benchmarks supplied."

    source_lines = "\n".join(f"- {src}" for src in sources) if sources else "- Internal AST / test analysis"
    rollback_lines = "\n".join(f"- {step}" for step in proposal.rollback_plan.instructions)

    markdown = (
        f"## Controlled Autonomy Review Report · `{proposal.identifier}`\n\n"
        f"- **Hypothesis:** {proposal.hypothesis}\n"
        f"- **Validation Decision:** `{verdict.decision}` (backend: `{verdict.container_backend}`)\n"
        f"- **Security Scan:** `{'PASSED' if verdict.security_report.passed else 'FAILED'}` "
        f"(findings={len(verdict.security_report.findings)}, dep_warnings={len(verdict.security_report.dependency_warnings)})\n"
        f"- **Evidence SHA-256:** `{verdict.evidence.evidence_digest}`\n\n"
        f"### Sandbox Checks\n{checks_md}\n\n"
        f"### AST & Impact Summary\n"
        f"- Added symbols ({len(added_syms)}): {', '.join(added_syms[:8]) or 'none'}\n"
        f"- Modified signatures: {len(mod_sigs)}\n\n"
        f"### Before vs After Benchmarks\n{bm_section}\n\n"
        f"### Knowledge Attribution\n{source_lines}\n\n"
        f"### Rollback Plan\n{rollback_lines}\n"
    )
    return PRReviewReport(
        proposal_id=proposal.identifier,
        passed=verdict.passed,
        summary_markdown=markdown,
        benchmarks=tuple(bm.as_dict() for bm in verdict.benchmarks),
        security_passed=verdict.security_report.passed,
        added_symbols=added_syms,
        modified_signatures=mod_sigs,
    )


class ControlledAutonomyController:
    """Gated PR creation, PR review reporting, explicit owner merge & deploy/rollback monitor."""

    def __init__(
        self,
        *,
        registry: LearningProposalRegistry | None = None,
        knowledge_store: PersistentKnowledgeStore | None = None,
    ) -> None:
        self.registry = registry or LearningProposalRegistry()
        self.knowledge = knowledge_store or PersistentKnowledgeStore()

    def publish_verified_pr(
        self,
        proposal: ImprovementProposal,
        verdict: ValidationVerdict,
        publisher: GitHubPullRequestPublisher,
        *,
        sources: tuple[str, ...] = (),
    ) -> tuple[PullRequestResult, PRReviewReport]:
        """Create a GitHub PR with structured review evidence, blocking failed candidates."""
        if not verdict.passed:
            raise ValueError(
                "Refusing to open Pull Request for rejected candidate: "
                + "; ".join(verdict.rejection_reasons)
            )
        self.registry.record(proposal, evidence=verdict.evidence)
        pr_result = publisher.create_pull_request(proposal, evidence=verdict.evidence)
        report = build_pr_review_report(proposal, verdict, sources=sources)

        comment_resp = publisher._request(
            "POST",
            f"/repos/{publisher.repository}/issues/{pr_result.pr_number}/comments",
            json_body={"body": report.summary_markdown},
        )
        if comment_resp.is_error:
            raise RuntimeError(
                f"Pull Request #{pr_result.pr_number} created, but posting review report failed "
                f"(HTTP {comment_resp.status_code})."
            )
        self.registry.record_pr(pr_result)
        return pr_result, report

    def approve_and_merge(
        self,
        proposal_id: str,
        *,
        approval_reference: str,
        publisher: GitHubPullRequestPublisher,
        merge_method: str = "squash",
    ) -> PullRequestResult:
        """Require explicit human owner approval before merging a verified Pull Request."""
        proposal = self.registry.get(proposal_id)
        if proposal is None:
            raise KeyError(f"Unknown proposal_id: {proposal_id}")
        ev = self.registry.evidence_for(proposal_id)
        if ev is None or not ev.verified:
            raise ValueError("Cannot merge without verified sandbox evidence.")
        pr = self.registry.pr_for(proposal_id)
        if pr is None:
            raise KeyError(f"No opened PR found for proposal_id: {proposal_id}")

        approval: HumanApprovalRecord = self.registry.approve(
            proposal_id,
            approval_reference=approval_reference,
            scope="commit_and_pr",
        )
        if approval.proposal_digest != proposal.patch_digest:
            raise ValueError("Approval patch digest mismatch.")

        merge_resp = publisher._request(
            "PUT",
            f"/repos/{publisher.repository}/pulls/{pr.pr_number}/merge",
            json_body={
                "commit_title": f"feat(autonomy): merge verified PR #{pr.pr_number}",
                "sha": pr.commit_sha,
                "merge_method": merge_method,
            },
        )
        if merge_resp.is_error:
            raise RuntimeError(f"GitHub PR merge failed (HTTP {merge_resp.status_code}).")
        merged_pr = PullRequestResult(
            proposal_id=pr.proposal_id,
            repository=pr.repository,
            branch=pr.branch,
            base_branch=pr.base_branch,
            pr_number=pr.pr_number,
            pr_url=pr.pr_url,
            commit_sha=pr.commit_sha,
            reviewers_requested=pr.reviewers_requested,
            merged=True,
        )
        self.registry.record_pr(merged_pr)
        return merged_pr

    def deploy_monitor_and_rollback(
        self,
        *,
        deploy_hook_url: str,
        health_url: str,
        rollback_hook_url: str,
        proposal_id: str,
        expected_commit: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> DeploymentVerificationResult:
        """Trigger deploy, probe production /health, rollback on degradation, and log feedback."""
        validate_public_https_url(deploy_hook_url)
        validate_public_https_url(health_url)
        validate_public_https_url(rollback_hook_url)

        proposal = self.registry.get(proposal_id)
        target_files = proposal.file_paths if proposal else ()
        hypothesis = proposal.hypothesis if proposal else proposal_id

        with httpx.Client(timeout=15.0, transport=transport, follow_redirects=False) as client:
            deploy_resp = client.post(deploy_hook_url)
            if deploy_resp.is_error:
                self.knowledge.record_experiment(
                    hypothesis=hypothesis,
                    target_files=target_files,
                    outcome="failure",
                    lesson="Deployment webhook rejected or failed; no production rollout occurred.",
                    error_summary=f"Deploy HTTP {deploy_resp.status_code}",
                )
                return DeploymentVerificationResult(
                    deployed=False,
                    healthy=False,
                    rolled_back=False,
                    health_status=f"deploy_http_{deploy_resp.status_code}",
                    rollback_reason="Deploy hook failed.",
                    commit_sha=None,
                )

            health_resp = client.get(health_url)
            hjson = health_resp.json() if health_resp.headers.get("content-type", "").startswith("application/json") else {}
            status_val = str(hjson.get("status", "unhealthy"))
            live_commit = hjson.get("commit")
            commit_ok = expected_commit is None or live_commit == expected_commit
            is_healthy = health_resp.status_code == 200 and status_val == "ok" and commit_ok

            if is_healthy:
                self.knowledge.record_experiment(
                    hypothesis=hypothesis,
                    target_files=target_files,
                    outcome="success",
                    lesson="Production /health verified OK post-deploy; continuous feedback recorded.",
                )
                return DeploymentVerificationResult(
                    deployed=True,
                    healthy=True,
                    rolled_back=False,
                    health_status="ok",
                    rollback_reason=None,
                    commit_sha=str(live_commit) if live_commit else None,
                )

            reason = (
                f"Production health degradation: http={health_resp.status_code}, "
                f"status={status_val}, commit={live_commit}"
            )
            rb_resp = client.post(rollback_hook_url)
            self.knowledge.record_experiment(
                hypothesis=hypothesis,
                target_files=target_files,
                outcome="failure",
                lesson="Triggered automatic production rollback after unhealthy post-deploy probe.",
                error_summary=reason,
            )
            return DeploymentVerificationResult(
                deployed=True,
                healthy=False,
                rolled_back=not rb_resp.is_error,
                health_status=status_val,
                rollback_reason=reason,
                commit_sha=str(live_commit) if live_commit else None,
            )


class AutonomyPipeline:
    """Unified coordinator exposing Milestones 1-6 state without violating runtime invariants."""

    def __init__(
        self,
        *,
        knowledge_path: str | None = None,
        registry: LearningProposalRegistry | None = None,
    ) -> None:
        self.knowledge = PersistentKnowledgeStore(storage_path=knowledge_path)
        self.index = CodebaseIndex()
        self.coder = AutonomousCoder(knowledge_store=self.knowledge)
        self.validator = ValidationEngine(knowledge_store=self.knowledge)
        self.controller = ControlledAutonomyController(
            registry=registry,
            knowledge_store=self.knowledge,
        )

    def status(self) -> dict[str, Any]:
        arch = self.index.architecture_map()
        k_sum = self.knowledge.summary()
        return {
            "milestones": {
                "m1_universal_knowledge_access": "ready",
                "m2_code_intelligence": "indexed" if self.index.files else "ready",
                "m3_persistent_learning": k_sum["persistence_mode"],
                "m4_autonomous_coding": "isolated_workspace_ready",
                "m5_validation_and_self_improvement": "ready",
                "m6_controlled_autonomy": "owner_approval_required",
            },
            "code_intelligence": arch,
            "knowledge": k_sum,
            "proposals": len(self.controller.registry.list_entries()),
        }
