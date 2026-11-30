"""Live repository inspection, explicit capability manifest, and controlled self-dev bridge.

Ensures Sky reports verified repository files, real gaps, and exact execution
boundaries rather than generic suggestions or unverified claims. Self-development
prepares isolated patches, runs checks, and drafts PRs only with explicit
owner approval; direct pushes to main, auto-merge, and auto-deploy remain blocked.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import os
from pathlib import Path
from typing import Any

from artificial_human.autonomy.autonomous_coder import CodingAttemptResult, ImprovementTask
from artificial_human.autonomy.controlled_autonomy import AutonomyPipeline, PRReviewReport, build_pr_review_report
from artificial_human.development.learning_pr import GitHubPullRequestPublisher
from artificial_human.development.self_development import (
    EvaluationGap,
    SafeSelfDevelopment,
)

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REPOSITORY_SLUG = "aakashsiwach/artificial-human"


def resolve_repo_root(repo_root: Path | None = None) -> tuple[Path | None, str]:
    """Locate the real repository checkout cleanly (works in both editable and pip-installed runtimes)."""
    if repo_root is not None:
        candidate = Path(repo_root).resolve()
        if candidate.is_dir():
            return candidate, "explicit_repo_root"
        return None, "missing_explicit_repo_root"

    candidates: list[Path] = []
    env_root = os.getenv("ARTIFICIAL_HUMAN_REPO_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root).resolve())
    candidates.append(DEFAULT_REPO_ROOT.resolve())
    cwd = Path.cwd().resolve()
    candidates.append(cwd)
    candidates.extend(list(cwd.parents)[:3])

    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if (cand / "pyproject.toml").is_file() and (cand / "src" / "artificial_human").is_dir():
            return cand, "verified_local_checkout"
    return None, "packaged_runtime_without_checkout"


def capability_manifest(*, github_connected: bool = False, owner_actor: bool = False) -> dict[str, Any]:
    """Return an explicit machine-readable manifest of permitted vs blocked actions."""
    return {
        "can_inspect_repository": True,
        "can_analyze_ast_and_impact": True,
        "can_prepare_isolated_patch": True,
        "can_run_validation_checks": True,
        "can_prepare_draft_pr": bool(github_connected and owner_actor),
        "owner_actor": owner_actor,
        "github_connected": github_connected,
        "requires_owner_approval_to_merge": True,
        "can_push_directly_to_main": False,
        "can_auto_merge_pr": False,
        "can_auto_deploy": False,
        "can_expose_secrets": False,
        "account_management": {
            "built_in": True,
            "routes": ["/accounts/register", "/accounts/login", "/auth/password", "/auth/passkey/register/options", "/auth/passkey/options"],
            "source_files": ["src/artificial_human/accounts.py", "src/artificial_human/auth.py"],
            "security": ["PBKDF2 password hashing", "encrypted SQLite vault", "per-account isolation", "WebAuthn passkeys"],
        },
        "personal_memory": {
            "built_in": True,
            "routes": ["/memory/personal/consent", "/memory/personal", "/memory/personal/recall"],
            "source_files": ["src/artificial_human/memory/personal_identity.py"],
            "never_stores_passwords": True,
        },
        "neural_knowledge": {
            "built_in": True,
            "routes": ["/neural/knowledge/status", "/neural/knowledge/recall", "/neural/knowledge/learn", "/neural/knowledge/checkpoint"],
            "source_files": ["src/artificial_human/neural/knowledge/engine.py", "src/artificial_human/neural/knowledge/catalog.py"],
        },
        "github_integration": {
            "built_in": True,
            "connected": github_connected,
            "routes": ["/integrations/github/oauth/start", "/integrations/github/oauth/callback", "/integrations/github/repos"],
            "source_files": ["src/artificial_human/integrations/github_user.py"],
        },
    }


def inspect_live_repository(
    repo_root: Path | None = None,
    *,
    autonomy: AutonomyPipeline | None = None,
    persistence_report: dict[str, Any] | None = None,
    provider_count: int = 0,
    github_connected: bool = False,
    owner_actor: bool = False,
    index_python_if_empty: bool = False,
) -> dict[str, Any]:
    """Inspect real repository files, package layout, and verified runtime gaps."""
    root, inspection_mode = resolve_repo_root(repo_root)
    checks: dict[str, bool] = {}
    workflow_files: list[str] = []
    test_file_count = 0
    if root is not None:
        checks = {
            "README.md": (root / "README.md").is_file(),
            "CONTRIBUTING.md": (root / "CONTRIBUTING.md").is_file(),
            "CODE_OF_CONDUCT.md": (root / "CODE_OF_CONDUCT.md").is_file(),
            "LICENSE": (root / "LICENSE").is_file(),
            "pyproject.toml": (root / "pyproject.toml").is_file(),
            "render.yaml": (root / "render.yaml").is_file(),
            "vercel.json": (root / "vercel.json").is_file(),
            ".github/workflows": (root / ".github" / "workflows").is_dir(),
            ".github/ISSUE_TEMPLATE": (root / ".github" / "ISSUE_TEMPLATE").exists(),
            ".github/pull_request_template.md": (root / ".github" / "pull_request_template.md").is_file(),
        }
        wf_dir = root / ".github" / "workflows"
        if wf_dir.is_dir():
            workflow_files = sorted(p.name for p in wf_dir.iterdir() if p.is_file())
        tests_dir = root / "tests"
        test_file_count = (
            sum(1 for p in tests_dir.glob("test_*.py")) if tests_dir.is_dir() else 0
        )

    pkg_dir = (root / "src" / "artificial_human") if root is not None and (root / "src" / "artificial_human").is_dir() else _PACKAGE_ROOT
    packages = (
        sorted(p.name for p in pkg_dir.iterdir() if p.is_dir() and not p.name.startswith("__"))
        if pkg_dir.is_dir()
        else []
    )
    core_modules = (
        sorted(p.name for p in pkg_dir.glob("*.py") if not p.name.startswith("__"))
        if pkg_dir.is_dir()
        else []
    )

    if index_python_if_empty and autonomy is not None and not autonomy.index.files and pkg_dir.is_dir():
        file_map: dict[str, str] = {}
        rel_base = root if root is not None else pkg_dir.parent
        for py_path in sorted(pkg_dir.rglob("*.py"))[:80]:
            rel = py_path.relative_to(rel_base).as_posix()
            try:
                file_map[rel] = py_path.read_text(encoding="utf-8")
            except OSError:
                continue
        if file_map:
            autonomy.index.index_files(file_map)

    verified_gaps: list[dict[str, str]] = []
    if checks:
        if not checks["CODE_OF_CONDUCT.md"]:
            verified_gaps.append({
                "id": "missing-code-of-conduct",
                "area": "community_docs",
                "detail": "CODE_OF_CONDUCT.md is not present at the repository root.",
            })
        if not checks[".github/ISSUE_TEMPLATE"]:
            verified_gaps.append({
                "id": "missing-issue-templates",
                "area": "github_templates",
                "detail": ".github/ISSUE_TEMPLATE is not present.",
            })
        if not checks[".github/pull_request_template.md"]:
            verified_gaps.append({
                "id": "missing-pr-template",
                "area": "github_templates",
                "detail": ".github/pull_request_template.md is not present.",
            })
    if provider_count < 2:
        verified_gaps.append({
            "id": "single-or-zero-providers",
            "area": "provider_resilience",
            "detail": (
                f"Actor currently has {provider_count} configured provider(s); "
                "adding at least 2 enables automatic HTTP 429 failover."
            ),
        })
    if persistence_report is not None:
        pm_persist = persistence_report.get("personal_memory") or persistence_report
        if not pm_persist.get("durability_verified", False):
            verified_gaps.append({
                "id": "unverified-personal-memory-volume",
                "area": "persistence_durability",
                "detail": (
                    f"Personal memory mode is '{pm_persist.get('mode', 'volatile')}' "
                    "(not inside a verified ARTIFICIAL_HUMAN_PERSISTENT_VOLUME)."
                ),
            })

    arch_map = autonomy.index.architecture_map() if autonomy is not None else {}
    return {
        "repository": DEFAULT_REPOSITORY_SLUG,
        "inspection_mode": inspection_mode,
        "verified_on_disk": bool(root is not None and root.is_dir()),
        "existing_files": {k: v for k, v in checks.items() if v},
        "missing_files": [k for k, v in checks.items() if not v],
        "workflow_files": workflow_files,
        "core_modules": core_modules,
        "python_packages": packages,
        "test_file_count": test_file_count,
        "indexed_files": len(autonomy.index.files) if autonomy is not None else 0,
        "code_intelligence": arch_map,
        "verified_gaps": verified_gaps,
        "capability_manifest": capability_manifest(
            github_connected=github_connected,
            owner_actor=owner_actor,
        ),
    }


def build_account_chat_context(
    *,
    actor: str,
    owner_actor: bool,
    account_store_active: bool,
    active_consent_count: int,
    personal_memory_count: int,
    encrypted_at_rest: bool,
    passkey_available: bool = True,
) -> dict[str, Any]:
    """Return bounded, non-secret account capability status for chat reasoning."""
    return {
        "authenticated_username": actor,
        "is_owner": owner_actor,
        "account_service_active": account_store_active,
        "passkey_webauthn_available": passkey_available,
        "active_personal_memory_consents": active_consent_count,
        "personal_memories_stored": personal_memory_count,
        "encrypted_at_rest": encrypted_at_rest,
        "never_accept_or_store_passwords_in_chat": True,
        "available_operations": [
            "Register user via POST /accounts/register",
            "Authenticate user via POST /accounts/login or POST /auth/passkey/options",
            "Retrieve authenticated user profile & memory summary",
            "Retrieve authorized personal memories via /memory/personal",
            "Update non-secret personal preferences when consented",
        ],
    }


def build_capability_registry(
    *,
    actor: str,
    owner_actor: bool,
    account_store_active: bool,
    active_consent_count: int,
    personal_memory_count: int,
    persistence_report: dict[str, Any],
    provider_count: int,
    github_connected: bool,
    authorized_repos: list[str] | tuple[str, ...],
    neural_concepts_count: int,
) -> dict[str, Any]:
    """Return the unified 6-subsystem self-awareness & operational capability registry."""
    manifest = capability_manifest(github_connected=github_connected, owner_actor=owner_actor)
    return {
        "schema_version": "1.0.0",
        "biological_claim": False,
        "account_context": build_account_chat_context(
            actor=actor,
            owner_actor=owner_actor,
            account_store_active=account_store_active,
            active_consent_count=active_consent_count,
            personal_memory_count=personal_memory_count,
            encrypted_at_rest=bool(persistence_report.get("encrypted_at_rest", False)),
        ),
        "subsystems": {
            "account_management": {
                **manifest["account_management"],
                "active_store": account_store_active,
                "execution": "AccountStore",
                "operations": [
                    "Register user",
                    "Authenticate user",
                    "Retrieve user profile",
                    "Retrieve authorized personal memories",
                    "Update user preferences",
                ],
            },
            "personal_memory": {
                **manifest["personal_memory"],
                "active_consents": active_consent_count,
                "stored_records": personal_memory_count,
                "persistence": persistence_report,
            },
            "neural_learning": {
                **manifest["neural_knowledge"],
                "core_concepts_loaded": neural_concepts_count,
                "source_files": [
                    "src/artificial_human/neural/knowledge/engine.py",
                    "src/artificial_human/neural/knowledge/catalog.py",
                    "src/artificial_human/learning/system.py",
                ],
            },
            "github": {
                **manifest["github_integration"],
                "authorized_repos": list(authorized_repos),
            },
            "self_development": {
                "can_inspect_repository": manifest["can_inspect_repository"],
                "can_analyze_ast_and_impact": manifest["can_analyze_ast_and_impact"],
                "can_prepare_isolated_patch": manifest["can_prepare_isolated_patch"],
                "can_run_validation_checks": manifest["can_run_validation_checks"],
                "can_prepare_draft_pr": manifest["can_prepare_draft_pr"],
                "requires_owner_approval_to_merge": manifest["requires_owner_approval_to_merge"],
                "can_push_directly_to_main": manifest["can_push_directly_to_main"],
                "can_auto_merge_pr": manifest["can_auto_merge_pr"],
            },
            "conversation": {
                "context_budgeted": True,
                "provider_count": provider_count,
                "supports_429_and_413_fallback": True,
                "scrubs_secrets_before_memory": True,
            },
        },
        "capability_manifest": manifest,
    }


def _basic_workspace_syntax_check(ws_root: Path) -> tuple[bool, str]:
    import ast as _ast

    checked = 0
    for py_file in ws_root.rglob("*.py"):
        try:
            _ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            checked += 1
        except SyntaxError as exc:
            return False, f"SyntaxError in {py_file.name}: {exc}"
    return True, f"AST syntax check passed across {checked} python file(s)"


def prepare_controlled_self_development(
    *,
    autonomy: AutonomyPipeline,
    base_files: dict[str, str],
    target_edits: dict[str, str],
    goal: str,
    hypothesis: str,
    benchmark_id: str = "self-dev-controlled-gap",
    owner_approved_draft_pr: bool = False,
    github_repository: str | None = None,
    github_token: str | None = None,
    base_revision: str = "b" * 40,
    publisher: GitHubPullRequestPublisher | None = None,
) -> dict[str, Any]:
    """Plan, patch in isolated git workspace, validate, record proposal, and optionally open PR."""
    if not target_edits:
        raise ValueError("target_edits must specify at least one file change")
    if not base_files:
        raise ValueError("base_files must contain baseline contents for isolated workspace execution")

    candidate_files = {**base_files, **target_edits}
    autonomy.index.index_files(base_files)
    task = ImprovementTask(
        task_id=f"selfdev-{abs(hash((goal, tuple(sorted(target_edits))))) % 10_000_000:07d}",
        title=goal.strip() or "Controlled self-development improvement",
        rationale=hypothesis.strip() or goal.strip(),
        target_files=tuple(sorted(target_edits.keys())),
        priority=1,
    )
    plan = autonomy.coder.create_change_plan(
        task,
        autonomy.index,
        additional_files=tuple(sorted(target_edits.keys())),
    )
    attempt: CodingAttemptResult = autonomy.coder.execute_with_repair(
        plan=plan,
        baseline_files=base_files,
        initial_edits=target_edits,
        check_runner=_basic_workspace_syntax_check,
        max_attempts=1,
    )
    if not attempt.passed_checks or not attempt.unified_diff.strip():
        return {
            "prepared": False,
            "reason": attempt.last_check_output or "Candidate edits failed isolated check/diff.",
            "attempt": {
                "plan_id": attempt.plan_id,
                "branch_name": attempt.branch_name,
                "passed_checks": attempt.passed_checks,
                "output": attempt.last_check_output,
            },
        }

    impact = autonomy.index.analyze_change_impact(tuple(target_edits.keys()))
    diff_digest = hashlib.sha256(attempt.unified_diff.encode("utf-8")).hexdigest()
    gap = EvaluationGap(
        benchmark_id=benchmark_id,
        metric="self_development_gate",
        observed=0.5,
        target=1.0,
        higher_is_better=True,
        evidence_digest=diff_digest,
        failing_case_ids=tuple(sorted(target_edits.keys())[:4]),
    )
    proposal = SafeSelfDevelopment().propose_from_gap(
        gap,
        task.title[:120],
        attempt.unified_diff,
        ("ruff check .", "mypy src"),
        base_revision=base_revision,
    )
    verdict = autonomy.validator.validate_candidate(
        proposal,
        baseline_files=base_files,
        candidate_files=candidate_files,
    )
    autonomy.controller.registry.record(proposal, evidence=verdict.evidence)
    report: PRReviewReport = build_pr_review_report(proposal, verdict)

    pr_result: dict[str, Any] | None = None
    draft_pr_blocked_reason: str | None = None
    if owner_approved_draft_pr:
        if not verdict.passed:
            draft_pr_blocked_reason = "; ".join(verdict.rejection_reasons) or "Validation failed."
        else:
            active_publisher = publisher
            if active_publisher is None and github_token and github_repository:
                active_publisher = GitHubPullRequestPublisher(
                    repository=github_repository,
                    token=github_token,
                )
            if active_publisher is None:
                draft_pr_blocked_reason = (
                    "GitHub repository and token/publisher are required for PR creation."
                )
            else:
                pr_obj, report = autonomy.controller.publish_verified_pr(
                    proposal,
                    verdict,
                    active_publisher,
                )
                pr_result = asdict(pr_obj)
                pr_result["owner_merge_required"] = True

    return {
        "prepared": True,
        "proposal_id": proposal.identifier,
        "patch_digest": proposal.patch_digest,
        "evidence_digest": verdict.evidence.evidence_digest,
        "validation_passed": verdict.passed,
        "security_passed": verdict.security_report.passed,
        "impact": asdict(impact),
        "review_report": report.as_dict(),
        "draft_pr": pr_result,
        "draft_pr_blocked_reason": draft_pr_blocked_reason,
        "owner_approval_required_to_merge": True,
    }


__all__ = [
    "capability_manifest",
    "inspect_live_repository",
    "prepare_controlled_self_development",
]
