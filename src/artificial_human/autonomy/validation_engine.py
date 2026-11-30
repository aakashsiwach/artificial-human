"""Milestone 5: Isolated validation, security & dependency scanning, benchmarks & rejection learning."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from artificial_human.autonomy.code_intelligence import CodebaseIndex, RevisionDiffSummary
from artificial_human.autonomy.persistent_learning import PersistentKnowledgeStore
from artificial_human.development.self_development import (
    ImprovementProposal,
    IsolatedSandboxExecutor,
    SandboxCheckResult,
    SandboxEvidence,
    SandboxLimits,
)

_SECURITY_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("hardcoded_secret", re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{20,}|\bsk-[A-Za-z0-9_-]{20,}\b|\bAKIA[0-9A-Z]{16}\b)"), "critical"),
    ("dynamic_code_exec", re.compile(r"\b(?:eval|exec)\s*\("), "critical"),
    ("shell_injection_risk", re.compile(r"(?:\bos\.system\s*\(|shell\s*=\s*True)"), "critical"),
    ("unsafe_deserialization", re.compile(r"(?:\bpickle\.loads?\s*\(|\byaml\.load\s*\()"), "high"),
    ("weak_hash", re.compile(r"\bhashlib\.md5\s*\("), "medium"),
)
_DEP_NAME_RE = re.compile(r"""["']([A-Za-z0-9_.-]+(?:\[[A-Za-z0-9_,.-]+\])?)([^"']*)["']""")


@dataclass(frozen=True, slots=True)
class SecurityFinding:
    rule: str
    severity: str
    path: str
    excerpt: str


@dataclass(frozen=True, slots=True)
class SecurityScanReport:
    passed: bool
    findings: tuple[SecurityFinding, ...]
    dependency_warnings: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "findings": [asdict(f) for f in self.findings],
            "dependency_warnings": list(self.dependency_warnings),
        }


@dataclass(frozen=True, slots=True)
class BenchmarkComparison:
    metric: str
    before_value: float
    after_value: float
    higher_is_better: bool
    delta: float
    improved: bool
    regressed: bool
    latency_before_ms: float
    latency_after_ms: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ValidationVerdict:
    """Comprehensive Milestone 5 gate verdict before Milestone 6 PR creation."""

    proposal_id: str
    decision: str  # approved_for_pr | rejected
    container_backend: str
    evidence: SandboxEvidence
    security_report: SecurityScanReport
    benchmarks: tuple[BenchmarkComparison, ...]
    ast_comparison: RevisionDiffSummary | None
    rejection_reasons: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.decision == "approved_for_pr"


class SecurityAndDependencyScanner:
    """Static security & dependency audit over candidate patches and manifests."""

    def scan(
        self,
        *,
        candidate_files: Mapping[str, str],
        diff_text: str = "",
        touched_paths: tuple[str, ...] = (),
    ) -> SecurityScanReport:
        findings: list[SecurityFinding] = []
        dep_warnings: list[str] = []

        # Scan added diff lines if present, otherwise inspect touched candidate files.
        paths_to_scan = touched_paths or tuple(candidate_files.keys())
        for path in paths_to_scan:
            text = candidate_files.get(path, "")
            if not text:
                continue
            if path.endswith(".py"):
                for line in text.splitlines():
                    stripped = line.strip()
                    if stripped.startswith("#"):
                        continue
                    for rule_name, pattern, severity in _SECURITY_RULES:
                        if pattern.search(stripped):
                            findings.append(
                                SecurityFinding(
                                    rule=rule_name,
                                    severity=severity,
                                    path=path,
                                    excerpt=stripped[:120],
                                )
                            )
            if Path(path).name in {"pyproject.toml", "requirements.txt", "requirements-dev.txt"}:
                for line in text.splitlines():
                    s = line.strip()
                    if "http://" in s.casefold():
                        dep_warnings.append(f"{path}: insecure non-HTTPS index/package URL referenced")
                    if path.endswith(".txt") and s and not s.startswith("#"):
                        if not any(op in s for op in ("==", ">=", "~=", "<=", "@")):
                            dep_warnings.append(f"{path}: unpinned dependency {s[:60]}")
                    elif path == "pyproject.toml" and "dependencies" not in s:
                        m = _DEP_NAME_RE.search(s)
                        if m and not m.group(2).strip():
                            dep_warnings.append(f"{path}: unconstrained dependency spec {m.group(1)}")

        if diff_text:
            for line in diff_text.splitlines():
                if line.startswith("+") and not line.startswith("+++"):
                    added = line[1:]
                    for rule_name, pattern, severity in _SECURITY_RULES:
                        if pattern.search(added) and not any(f.excerpt == added.strip()[:120] for f in findings):
                            findings.append(
                                SecurityFinding(
                                    rule=rule_name,
                                    severity=severity,
                                    path="patch",
                                    excerpt=added.strip()[:120],
                                )
                            )

        critical_or_high = any(f.severity in {"critical", "high"} for f in findings)
        return SecurityScanReport(
            passed=not critical_or_high,
            findings=tuple(findings),
            dependency_warnings=tuple(dep_warnings[:50]),
        )


def measure_benchmark(
    metric: str,
    baseline_fn: Callable[[], float],
    candidate_fn: Callable[[], float],
    *,
    higher_is_better: bool = True,
) -> BenchmarkComparison:
    """Execute old vs new implementations and compare metric & latency safely."""
    t0 = time.perf_counter()
    before = float(baseline_fn())
    dt0 = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    after = float(candidate_fn())
    dt1 = (time.perf_counter() - t1) * 1000.0

    delta = round(after - before, 6)
    improved = (delta > 0) if higher_is_better else (delta < 0)
    regressed = (after < before - 1e-9) if higher_is_better else (after > before + 1e-9)
    return BenchmarkComparison(
        metric=metric,
        before_value=round(before, 6),
        after_value=round(after, 6),
        higher_is_better=higher_is_better,
        delta=delta,
        improved=improved,
        regressed=regressed,
        latency_before_ms=round(dt0, 3),
        latency_after_ms=round(dt1, 3),
    )


class ProcessIsolatedCheckRunner:
    """Portable isolated-tempdir check executor when Linux bubblewrap is unavailable."""

    def __init__(self, source_files: Mapping[str, str]) -> None:
        self.source_files = dict(source_files)
        self.container_backend = "isolated_workspace"

    def run(
        self,
        proposal: ImprovementProposal,
        limits: SandboxLimits,
        *,
        baseline_files: Mapping[str, str] | None = None,
    ) -> SandboxEvidence:
        from artificial_human.development.learning_pr import apply_unified_diff_to_files

        files_on_base = dict(baseline_files if baseline_files is not None else self.source_files)
        existing_subset = {path: files_on_base.get(path) for path in proposal.file_paths}
        updated = apply_unified_diff_to_files(proposal.diff, existing_subset)
        candidate = {**files_on_base, **updated}

        results: list[SandboxCheckResult] = []
        failed_reason: str | None = None
        with tempfile.TemporaryDirectory(prefix="ah-validate-") as tmpdir:
            root = Path(tmpdir)
            for rel, content in candidate.items():
                dest = (root / rel).resolve()
                if not dest.is_relative_to(root.resolve()):
                    raise ValueError(f"Unsafe path in candidate: {rel}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8", newline="\n")

            sanitized_env = {
                key: value
                for key, value in os.environ.items()
                if key in {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP"}
            }
            if (root / "src").is_dir():
                sanitized_env["PYTHONPATH"] = str(root / "src")
            command_map = {
                "pytest -q": [sys.executable, "-m", "pytest", "-q"],
                "ruff check .": [sys.executable, "-m", "ruff", "check", "."],
                "mypy src": [sys.executable, "-m", "mypy", "src"],
            }
            for idx, check in enumerate(proposal.checks):
                cmd = command_map.get(check)
                if cmd is None:
                    raise ValueError(f"Check not allowlisted: {check}")
                started = time.perf_counter()
                proc = subprocess.run(
                    cmd,
                    cwd=str(root),
                    env=sanitized_env,
                    capture_output=True,
                    text=True,
                    timeout=limits.max_wall_seconds,
                    check=False,
                )
                duration = round(time.perf_counter() - started, 4)
                output = (proc.stdout + "\n" + proc.stderr).strip()[: limits.max_output_bytes]
                res = SandboxCheckResult(
                    check=check,
                    base_revision=proposal.base_revision,
                    sandbox_id=f"ws-{idx}-{proposal.identifier[:12]}",
                    exit_code=proc.returncode,
                    elapsed_seconds=duration,
                    peak_memory_mb=0.0,
                    output_bytes=len(output.encode("utf-8")),
                    timed_out=False,
                    isolated_worktree=True,
                    base_read_only=False,
                    filesystem_isolated=True,
                    process_isolated=True,
                    network_disabled=False,
                    credentials_unavailable=True,
                    stdout_digest=hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest(),
                    stderr_digest=hashlib.sha256(proc.stderr.encode("utf-8")).hexdigest(),
                    stdout_excerpt=proc.stdout[:500],
                    stderr_excerpt=proc.stderr[:500],
                )
                results.append(res)
                if proc.returncode != 0 and failed_reason is None:
                    failed_reason = f"{check} exited with {proc.returncode}: {output[:240]}"
                    break

        verified = failed_reason is None and len(results) == len(proposal.checks)
        digest_payload = "|".join(f"{r.check}:{r.exit_code}" for r in results) + f":{proposal.patch_digest}"
        return SandboxEvidence(
            proposal_id=proposal.identifier,
            base_revision=proposal.base_revision,
            results=tuple(results),
            verified=verified,
            status="verified" if verified else "failed",
            failure_reason=failed_reason,
            evidence_digest=hashlib.sha256(digest_payload.encode("utf-8")).hexdigest(),
        )


class ValidationEngine:
    """Gates proposals with sandbox checks, security scan, benchmarks & automatic failure learning."""

    def __init__(
        self,
        *,
        knowledge_store: PersistentKnowledgeStore | None = None,
        scanner: SecurityAndDependencyScanner | None = None,
        limits: SandboxLimits | None = None,
    ) -> None:
        self.knowledge = knowledge_store or PersistentKnowledgeStore()
        self.scanner = scanner or SecurityAndDependencyScanner()
        self.limits = limits or SandboxLimits()

    def validate_candidate(
        self,
        proposal: ImprovementProposal,
        *,
        baseline_files: Mapping[str, str],
        candidate_files: Mapping[str, str],
        executor: IsolatedSandboxExecutor | ProcessIsolatedCheckRunner | None = None,
        benchmarks: tuple[BenchmarkComparison, ...] = (),
    ) -> ValidationVerdict:
        """Run Milestone 5 checks, auto-reject failures/regressions, and log lessons."""
        if executor is None:
            runner = ProcessIsolatedCheckRunner(baseline_files)
            container_backend = "isolated_workspace"
            evidence = runner.run(proposal, self.limits, baseline_files=baseline_files)
        elif isinstance(executor, ProcessIsolatedCheckRunner):
            container_backend = executor.container_backend
            evidence = executor.run(proposal, self.limits, baseline_files=baseline_files)
        else:
            container_backend = getattr(executor, "container_backend", "bubblewrap_container")
            results = tuple(executor.run_check(proposal, check, self.limits) for check in proposal.checks)
            failed = next((r for r in results if r.exit_code != 0 or r.timed_out), None)
            verified = failed is None and len(results) == len(proposal.checks)
            digest_payload = "|".join(f"{r.check}:{r.exit_code}" for r in results) + f":{proposal.patch_digest}"
            evidence = SandboxEvidence(
                proposal_id=proposal.identifier,
                base_revision=proposal.base_revision,
                results=results,
                verified=verified,
                status="verified" if verified else "failed",
                failure_reason=(
                    f"{failed.check} exited with {failed.exit_code}" if failed is not None else None
                ),
                evidence_digest=hashlib.sha256(digest_payload.encode("utf-8")).hexdigest(),
            )

        security_report = self.scanner.scan(
            candidate_files=candidate_files,
            diff_text=proposal.diff,
            touched_paths=proposal.file_paths,
        )
        ast_comparison = CodebaseIndex(baseline_files).compare_revisions(candidate_files)

        reasons: list[str] = []
        if not evidence.verified:
            reasons.append(evidence.failure_reason or "Sandbox verification checks failed.")
        if not security_report.passed:
            reasons.append(
                "Security scan blocked candidate: "
                + ", ".join(f"{f.rule} ({f.severity})" for f in security_report.findings[:3])
            )
        for bm in benchmarks:
            if bm.regressed:
                reasons.append(
                    f"Benchmark regression on {bm.metric}: before={bm.before_value}, after={bm.after_value}"
                )

        decision = "approved_for_pr" if not reasons else "rejected"

        if decision == "rejected":
            self.knowledge.record_experiment(
                hypothesis=proposal.hypothesis,
                target_files=proposal.file_paths,
                outcome="failure",
                lesson="Auto-rejected candidate patch after validation failure.",
                error_summary="; ".join(reasons),
            )
        else:
            delta_map = {bm.metric: bm.delta for bm in benchmarks}
            self.knowledge.record_experiment(
                hypothesis=proposal.hypothesis,
                target_files=proposal.file_paths,
                outcome="success",
                lesson="Verified tests, security scan, and benchmarks in isolated validation.",
                metrics_delta=delta_map,
            )

        return ValidationVerdict(
            proposal_id=proposal.identifier,
            decision=decision,
            container_backend=container_backend,
            evidence=evidence,
            security_report=security_report,
            benchmarks=benchmarks,
            ast_comparison=ast_comparison,
            rejection_reasons=tuple(reasons),
        )
