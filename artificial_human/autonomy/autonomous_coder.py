"""Milestone 4: Task identification, change planning, isolated git workspace, multi-file patches & repair loop.

Safety boundary: never modifies files in the running repository checkout. All git
branches, commits, multi-file patches, and repair iterations occur inside an
isolated temporary directory with validated unified diffs.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from artificial_human.autonomy.code_intelligence import ChangeImpactReport, CodebaseIndex
from artificial_human.autonomy.persistent_learning import PersistentKnowledgeStore
from artificial_human.development.self_development import EvaluationGap, SafeSelfDevelopment


@dataclass(frozen=True, slots=True)
class ImprovementTask:
    """Identified coding or quality task ranked for candidate implementation."""

    task_id: str
    title: str
    rationale: str
    target_files: tuple[str, ...]
    priority: int  # 1 (highest) .. 5
    related_lessons: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ChangePlan:
    """Impact-aware multi-step implementation & rollback plan."""

    plan_id: str
    task_id: str
    goal: str
    target_files: tuple[str, ...]
    steps: tuple[str, ...]
    impacted_modules: tuple[str, ...]
    impacted_tests: tuple[str, ...]
    allowed_checks: tuple[str, ...] = ("ruff check .", "mypy src", "pytest -q")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CodingAttemptResult:
    """Outcome of multi-file isolated coding + automated debugging/repair attempts."""

    plan_id: str
    branch_name: str
    base_commit_sha: str
    head_commit_sha: str
    unified_diff: str
    modified_files: tuple[str, ...]
    attempts_used: int
    passed_checks: bool
    last_check_output: str


class IsolatedCodingWorkspace:
    """Isolated temporary git repository workspace for branch, commit, and multi-file patch work."""

    def __init__(
        self,
        initial_files: Mapping[str, str],
        *,
        base_branch: str = "main",
    ) -> None:
        if not initial_files:
            raise ValueError("initial_files cannot be empty")
        self._tmpdir = tempfile.TemporaryDirectory(prefix="ah-isolated-coder-")
        self.root = Path(self._tmpdir.name)
        self.base_branch = base_branch
        self.current_branch = base_branch

        self._write_file_map(initial_files)
        self._git("init", "-b", base_branch)
        self._git("config", "user.name", "Artificial Human Sandbox Coder")
        self._git("config", "user.email", "sandbox-coder@local.invalid")
        self._git("add", ".")
        self._git("commit", "-m", "chore: initial isolated workspace baseline")
        self.base_commit_sha = self._git("rev-parse", "HEAD").stdout.strip()

    def _safe_path(self, rel_path: str) -> Path:
        norm = rel_path.replace("\\", "/").lstrip("/")
        candidate = (self.root / norm).resolve()
        if not candidate.is_relative_to(self.root.resolve()):
            raise ValueError(f"Path escapes isolated workspace: {rel_path}")
        return candidate

    def _write_file_map(self, files: Mapping[str, str]) -> tuple[str, ...]:
        written: list[str] = []
        for rel_path, content in files.items():
            dest = self._safe_path(rel_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8", newline="\n")
            written.append(rel_path.replace("\\", "/"))
        return tuple(sorted(written))

    def _git(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = {
            key: value
            for key, value in os.environ.items()
            if key in {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME"}
        }
        proc = subprocess.run(
            ["git", *args],
            cwd=str(self.root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip() or proc.stdout.strip()}")
        return proc

    def create_branch(self, branch_name: str) -> str:
        clean = branch_name.strip()
        if not clean or ".." in clean or clean.startswith("-"):
            raise ValueError(f"Invalid branch name: {branch_name!r}")
        existing = self._git("branch", "--list", clean).stdout.strip()
        if existing:
            self._git("checkout", clean)
        else:
            self._git("checkout", "-b", clean)
        self.current_branch = clean
        return clean

    def apply_files(self, updates: Mapping[str, str]) -> tuple[str, ...]:
        """Write updated/added files inside the isolated workspace only."""
        return self._write_file_map(updates)

    def read_files(self, paths: tuple[str, ...] | list[str] | None = None) -> dict[str, str]:
        result: dict[str, str] = {}
        if paths is None:
            for item in sorted(self.root.rglob("*")):
                if item.is_file() and ".git" not in item.parts:
                    result[item.relative_to(self.root).as_posix()] = item.read_text(encoding="utf-8")
            return result
        for p in paths:
            target = self._safe_path(p)
            if target.is_file():
                result[p.replace("\\", "/")] = target.read_text(encoding="utf-8")
        return result

    def commit(self, message: str) -> str:
        self._git("add", "-A")
        status = self._git("status", "--porcelain").stdout.strip()
        if status:
            self._git("commit", "-m", message.strip() or "chore(autonomy): candidate change")
        return self._git("rev-parse", "HEAD").stdout.strip()

    def unified_diff(self) -> str:
        self._git("add", "-N", ".")
        head_diff = self._git("diff", self.base_commit_sha, "--unified=3").stdout
        if head_diff.strip():
            return head_diff
        return self._git("diff", "--unified=3").stdout

    def close(self) -> None:
        self._tmpdir.cleanup()

    def __enter__(self) -> IsolatedCodingWorkspace:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class AutonomousCoder:
    """Identifies tasks, plans edits with AST impact, and runs isolated multi-file repair loops."""

    def __init__(self, *, knowledge_store: PersistentKnowledgeStore | None = None) -> None:
        self.knowledge = knowledge_store or PersistentKnowledgeStore()
        self._diff_validator = SafeSelfDevelopment()

    def identify_tasks(
        self,
        index: CodebaseIndex,
        *,
        evaluation_gaps: tuple[EvaluationGap, ...] = (),
        max_tasks: int = 8,
    ) -> list[ImprovementTask]:
        """Identify and rank coding improvements from AST metrics, gaps & prior lessons."""
        tasks: list[ImprovementTask] = []

        for gap in evaluation_gaps:
            if not gap.is_gap:
                continue
            lessons = tuple(
                hit["title"]
                for hit in self.knowledge.retrieve(gap.benchmark_id, top_k=3)
            )
            tasks.append(
                ImprovementTask(
                    task_id=f"gap_{gap.benchmark_id[:24]}",
                    title=f"Close benchmark gap on {gap.benchmark_id} ({gap.metric})",
                    rationale=f"Observed {gap.observed} vs target {gap.target}",
                    target_files=(),
                    priority=1,
                    related_lessons=lessons,
                )
            )

        for mod in sorted(index.modules.values(), key=lambda m: (-m.complexity, m.path)):
            if mod.syntax_error:
                tasks.append(
                    ImprovementTask(
                        task_id=f"syntax_{hashlib.sha256(mod.path.encode()).hexdigest()[:10]}",
                        title=f"Fix syntax error in {mod.path}",
                        rationale=mod.syntax_error,
                        target_files=(mod.path,),
                        priority=1,
                    )
                )
                continue
            missing_docs = [
                sym.name
                for sym in mod.symbols
                if not sym.name.startswith("_") and not sym.docstring
            ]
            if mod.complexity >= 12 or len(missing_docs) >= 2:
                lessons = tuple(
                    hit["title"]
                    for hit in self.knowledge.retrieve(mod.module_name, top_k=2)
                )
                tasks.append(
                    ImprovementTask(
                        task_id=f"refactor_{hashlib.sha256(mod.path.encode()).hexdigest()[:10]}",
                        title=f"Simplify & document {mod.path}",
                        rationale=(
                            f"Complexity={mod.complexity}, missing_docstrings={len(missing_docs)}"
                        ),
                        target_files=(mod.path,),
                        priority=2 if mod.complexity >= 20 else 3,
                        related_lessons=lessons,
                    )
                )

        tasks.sort(key=lambda t: (t.priority, t.task_id))
        return tasks[: max(1, max_tasks)]

    def create_change_plan(
        self,
        task: ImprovementTask,
        index: CodebaseIndex,
        *,
        additional_files: tuple[str, ...] = (),
    ) -> ChangePlan:
        """Build an impact-checked multi-file ChangePlan from Milestone 2 AST analysis."""
        targets = tuple(dict.fromkeys((*task.target_files, *additional_files)))
        impact: ChangeImpactReport = index.analyze_change_impact(targets)
        steps = [
            f"Create isolated branch for {task.task_id}",
            f"Inspect AST dependencies across {len(impact.downstream_modules)} downstream module(s)",
            f"Apply cohesive edits & regression test across: {', '.join(targets) or 'target module'}",
            "Run isolated lint, type, and test checks; loop repair on failures",
        ]
        plan_digest = hashlib.sha256(f"{task.task_id}:{','.join(targets)}".encode()).hexdigest()[:10]
        return ChangePlan(
            plan_id=f"plan-{plan_digest}",
            task_id=task.task_id,
            goal=task.title,
            target_files=targets,
            steps=tuple(steps),
            impacted_modules=impact.downstream_modules,
            impacted_tests=impact.impacted_tests,
        )

    def execute_with_repair(
        self,
        *,
        plan: ChangePlan,
        baseline_files: Mapping[str, str],
        initial_edits: Mapping[str, str],
        check_runner: Callable[[Path], tuple[bool, str]],
        repair_fn: Callable[[int, str, dict[str, str]], Mapping[str, str] | None] | None = None,
        max_attempts: int = 3,
    ) -> CodingAttemptResult:
        """Apply multi-file patch in an isolated git workspace and run bounded auto-repair."""
        branch = f"autonomy/{plan.plan_id}"
        with IsolatedCodingWorkspace(baseline_files) as ws:
            ws.create_branch(branch)
            current_edits = dict(initial_edits)
            modified = ws.apply_files(current_edits)
            head_sha = ws.commit(f"feat(autonomy): {plan.goal[:64]}")

            passed = False
            output = ""
            attempts = 0
            for attempt in range(1, max(1, max_attempts) + 1):
                attempts = attempt
                passed, output = check_runner(ws.root)
                if passed:
                    self.knowledge.record_experiment(
                        hypothesis=plan.goal,
                        target_files=modified,
                        outcome="success",
                        lesson=f"Passed checks on attempt {attempt}.",
                    )
                    break

                self.knowledge.record_experiment(
                    hypothesis=plan.goal,
                    target_files=modified,
                    outcome="failure",
                    lesson=f"Attempt {attempt} failed checks; attempting automated repair.",
                    error_summary=output,
                )
                if repair_fn is None or attempt >= max_attempts:
                    break
                next_edits = repair_fn(attempt, output, ws.read_files())
                if not next_edits:
                    break
                modified = tuple(sorted(set(modified) | set(ws.apply_files(next_edits))))
                head_sha = ws.commit(f"fix(autonomy): automated repair attempt {attempt + 1}")

            diff_text = ws.unified_diff()
            # Ensure generated diff satisfies strict SafeSelfDevelopment safety rules.
            if diff_text.strip():
                self._diff_validator._validate_diff(diff_text)

            return CodingAttemptResult(
                plan_id=plan.plan_id,
                branch_name=branch,
                base_commit_sha=ws.base_commit_sha,
                head_commit_sha=head_sha,
                unified_diff=diff_text,
                modified_files=modified,
                attempts_used=attempts,
                passed_checks=passed,
                last_check_output=output[:8000],
            )
