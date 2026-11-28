from __future__ import annotations

import hashlib
import json
from dataclasses import FrozenInstanceError, replace

import pytest

from artificial_human.brain.providers.base import ChatMessage, Generation
from artificial_human.development.self_development import (
    EvaluationGap,
    HumanApprovalRecord,
    ImprovementProposal,
    ProposalSourceSnippet,
    SafeSelfDevelopment,
    SandboxCheckResult,
    SandboxLimits,
)


BASE = "a" * 40


def valid_diff(path: str = "src/example.py", added: str = "new_value = 2") -> str:
    return f"""diff --git a/{path} b/{path}
index 1111111..2222222 100644
--- a/{path}
+++ b/{path}
@@ -1 +1 @@
-old_value = 1
+{added}
"""


def make_proposal(
    *,
    checks: tuple[str, ...] = ("ruff check .", "mypy src", "pytest -q"),
    diff: str | None = None,
    guard: SafeSelfDevelopment | None = None,
) -> ImprovementProposal:
    return (guard or SafeSelfDevelopment()).propose(
        "Fix a deterministic benchmark regression",
        diff or valid_diff(),
        checks,
        base_revision=BASE,
    )


def make_result(
    check: str,
    *,
    sandbox_id: str = "sandbox-immutable-01",
    **overrides: object,
) -> SandboxCheckResult:
    values: dict[str, object] = {
        "check": check,
        "base_revision": BASE,
        "sandbox_id": sandbox_id,
        "exit_code": 0,
        "elapsed_seconds": 3.0,
        "peak_memory_mb": 256.0,
        "output_bytes": 4096,
        "timed_out": False,
        "isolated_worktree": True,
        "base_read_only": True,
        "filesystem_isolated": True,
        "process_isolated": True,
        "network_disabled": True,
        "credentials_unavailable": True,
        "stdout_digest": "b" * 64,
        "stderr_digest": "c" * 64,
    }
    values.update(overrides)
    return SandboxCheckResult(**values)  # type: ignore[arg-type]


class FakeSandboxExecutor:
    def __init__(self, results: dict[str, SandboxCheckResult]) -> None:
        self.results = results
        self.calls: list[tuple[str, SandboxLimits]] = []

    def run_check(
        self,
        proposal: ImprovementProposal,
        check: str,
        limits: SandboxLimits,
    ) -> SandboxCheckResult:
        assert proposal.base_revision == BASE
        self.calls.append((check, limits))
        return self.results[check]





def _git_blob_id(content: str) -> str:
    encoded = content.encode("utf-8")
    header = f"blob {len(encoded)}\0".encode("ascii")
    return hashlib.sha1(header + encoded).hexdigest()[:7]


def generated_source_and_test_diff() -> str:
    original = "VALUE: int = 7\n"
    updated = "VALUE: int = 7\n\n\ndef next_value() -> int:\n    return VALUE + 1\n"
    regression = (
        "from example import next_value\n"
        "\n"
        "\n"
        "def test_generated_change_regression() -> None:\n"
        "    assert next_value() == 8\n"
    )
    source_diff = (
        "diff --git a/src/example.py b/src/example.py\n"
        f"index {_git_blob_id(original)}..{_git_blob_id(updated)} 100644\n"
        "--- a/src/example.py\n"
        "+++ b/src/example.py\n"
        "@@ -1 +1,5 @@\n"
        " VALUE: int = 7\n"
        "+\n"
        "+\n"
        "+def next_value() -> int:\n"
        "+    return VALUE + 1\n"
    )
    test_diff = (
        "diff --git a/tests/test_example.py b/tests/test_example.py\n"
        "new file mode 100644\n"
        f"index 0000000..{_git_blob_id(regression)}\n"
        "--- /dev/null\n"
        "+++ b/tests/test_example.py\n"
        "@@ -0,0 +1,5 @@\n"
        + "".join("+" + line + "\n" for line in regression.rstrip("\n").splitlines())
    )
    return source_diff + test_diff


class FakeProposalProvider:
    def __init__(self, content: str, *, model: str = "proposal-fixture") -> None:
        self.content = content
        self.model = model
        self.messages: list[ChatMessage] = []
        self.temperature: float | None = None
        self.max_tokens: int | None = None

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Generation:
        self.messages = messages
        self.temperature = temperature
        self.max_tokens = max_tokens
        return Generation(content=self.content, model=self.model)


def test_proposal_is_immutable_digest_bound_to_base_and_rollback_plan() -> None:
    proposal = make_proposal()

    assert proposal.base_revision == BASE
    assert proposal.file_paths == ("src/example.py",)
    assert len(proposal.patch_digest) == 64
    assert len(proposal.identifier) == 24
    assert proposal.rollback_plan.proposal_digest == proposal.patch_digest
    assert proposal.status == "awaiting_human_review"
    with pytest.raises(FrozenInstanceError):
        proposal.status = "approved"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("diff", "message"),
    [
        (valid_diff("src/../secrets.txt"), "path outside"),
        (valid_diff("/etc/passwd"), "path outside"),
        (valid_diff("src/token.py", "TOKEN = 'ghp_" + "A" * 30 + "'"), "credential"),
        (valid_diff("src/unsafe.py", "eval('candidate')"), "prohibited execution"),
        (
            valid_diff().replace("index 1111111..2222222 100644", "new file mode 120000"),
            "symlink",
        ),
    ],
)
def test_proposal_rejects_unsafe_patch_content(diff: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make_proposal(checks=("pytest -q",), diff=diff)


def test_proposal_rejects_unapproved_checks_and_invalid_base_revision() -> None:
    guard = SafeSelfDevelopment()
    with pytest.raises(ValueError, match="allowlisted"):
        guard.propose(
            "hypothesis", valid_diff(), ("python -c 'print(1)'",), base_revision=BASE
        )
    with pytest.raises(ValueError, match="commit SHA"):
        guard.propose("hypothesis", valid_diff(), ("pytest -q",), base_revision="main")


def test_proposal_enforces_patch_and_changed_line_budgets() -> None:
    guard = SafeSelfDevelopment(limits=SandboxLimits(max_patch_bytes=20))
    with pytest.raises(ValueError, match="patch budget"):
        make_proposal(guard=guard, checks=("pytest -q",))

    guard = SafeSelfDevelopment(limits=SandboxLimits(max_changed_lines=1))
    with pytest.raises(ValueError, match="changed-line budget"):
        make_proposal(guard=guard, checks=("pytest -q",))


def test_running_checks_fails_closed_without_a_trusted_sandbox_executor() -> None:
    guard = SafeSelfDevelopment()
    proposal = make_proposal()

    with pytest.raises(RuntimeError, match="no trusted isolated sandbox"):
        guard.run_checks(proposal)


def test_verified_sandbox_evidence_is_reproducible_and_approval_is_commit_only() -> None:
    proposal = make_proposal()
    results = tuple(make_result(check) for check in proposal.checks)
    guard = SafeSelfDevelopment()

    first = guard.verify(proposal, results)
    second = guard.verify(proposal, results)

    assert first.verified
    assert first.status == "verified_for_human_review"
    assert first.evidence_digest == second.evidence_digest
    approval = guard.record_human_approval(
        proposal, first, "human-review-approval-2026-11-28"
    )
    assert isinstance(approval, HumanApprovalRecord)
    assert approval.scope == "commit_only"
    assert approval.proposal_digest == proposal.patch_digest
    assert approval.evidence_digest == first.evidence_digest


def test_run_checks_delegates_only_allowlisted_checks_and_verifies_attestations() -> None:
    proposal = make_proposal(checks=("ruff check .", "pytest -q"))
    limits = SandboxLimits(max_wall_seconds=12.0)
    executor = FakeSandboxExecutor({
        check: make_result(check) for check in proposal.checks
    })
    guard = SafeSelfDevelopment(executor=executor, limits=limits)

    evidence = guard.run_checks(proposal)

    assert evidence.verified
    assert [check for check, _ in executor.calls] == list(proposal.checks)
    assert all(passed_limits is limits for _, passed_limits in executor.calls)


def test_failed_or_unsafe_sandbox_results_are_retained_as_rejected_evidence() -> None:
    proposal = make_proposal(checks=("pytest -q",))
    guard = SafeSelfDevelopment()
    failed = guard.verify(
        proposal,
        (make_result("pytest -q", exit_code=1),),
    )
    unsafe = guard.verify(
        proposal,
        (make_result("pytest -q", network_disabled=False),),
    )

    assert not failed.verified
    assert failed.status == "checks_failed"
    assert failed.failure_reason is not None
    assert failed.failure_reason.startswith("check failed or timed out: pytest -q")
    assert "exit_code=1" in failed.failure_reason
    assert failed.results[0].exit_code == 1
    assert not unsafe.verified
    assert "network denial" in (unsafe.failure_reason or "")
    with pytest.raises(ValueError, match="verified evidence"):
        guard.record_human_approval(proposal, failed, "approval")


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"timed_out": True}, "timed out"),
        ({"elapsed_seconds": 91.0}, "wall-clock budget"),
        ({"peak_memory_mb": 1537.0}, "memory budget"),
        ({"output_bytes": 100_001}, "output budget"),
        ({"base_read_only": False}, "read-only"),
        ({"isolated_worktree": False}, "isolation"),
        ({"filesystem_isolated": False}, "isolation"),
        ({"process_isolated": False}, "isolation"),
        ({"credentials_unavailable": False}, "isolation"),
        ({"base_revision": "b" * 40}, "different source revision"),
    ],
)
def test_sandbox_evidence_enforces_resource_and_isolation_limits(
    overrides: dict[str, object], reason: str
) -> None:
    proposal = make_proposal(checks=("pytest -q",))
    evidence = SafeSelfDevelopment().verify(
        proposal, (make_result("pytest -q", **overrides),)
    )

    assert not evidence.verified
    assert reason in (evidence.failure_reason or "")


def test_malformed_incomplete_and_cross_workspace_evidence_fails_closed() -> None:
    proposal = make_proposal(checks=("ruff check .", "pytest -q"))
    guard = SafeSelfDevelopment()

    incomplete = guard.verify(proposal, (make_result("ruff check ."),))
    mismatched = guard.verify(
        proposal,
        (
            make_result("pytest -q"),
            make_result("ruff check ."),
        ),
    )
    cross_workspace = guard.verify(
        proposal,
        (
            make_result("ruff check .", sandbox_id="sandbox-a"),
            make_result("pytest -q", sandbox_id="sandbox-b"),
        ),
    )
    malformed = guard.verify(proposal, (object(), object()))  # type: ignore[arg-type]

    assert not incomplete.verified
    assert not mismatched.verified
    assert not cross_workspace.verified
    assert not malformed.verified
    assert malformed.results == ()


def test_executor_exception_is_recorded_without_falling_back_to_host_execution() -> None:
    class FailingExecutor:
        def run_check(
            self,
            proposal: ImprovementProposal,
            check: str,
            limits: SandboxLimits,
        ) -> SandboxCheckResult:
            raise TimeoutError("sandbox unavailable")

    proposal = make_proposal(checks=("pytest -q",))
    evidence = SafeSelfDevelopment(executor=FailingExecutor()).run_checks(proposal)

    assert not evidence.verified
    assert evidence.status == "checks_failed"
    assert evidence.failure_reason == "sandbox executor failed: TimeoutError"
    assert evidence.results == ()


def test_evidence_dataclasses_are_immutable() -> None:
    proposal = make_proposal(checks=("pytest -q",))
    guard = SafeSelfDevelopment()
    evidence = guard.verify(proposal, (make_result("pytest -q"),))
    with pytest.raises(FrozenInstanceError):
        evidence.verified = False  # type: ignore[misc]
    with pytest.raises(ValueError, match="human approval reference"):
        guard.record_human_approval(proposal, evidence, " ")



def test_proposal_accepts_new_regression_test_files_but_rejects_file_deletion() -> None:
    new_file = """diff --git a/tests/test_regression.py b/tests/test_regression.py
new file mode 100644
--- /dev/null
+++ b/tests/test_regression.py
@@ -0,0 +1 @@
+def test_regression(): assert True
"""
    proposal = make_proposal(checks=("pytest -q",), diff=new_file)
    assert proposal.file_paths == ("tests/test_regression.py",)

    deleted_file = new_file.replace(
        "--- /dev/null", "--- a/tests/test_regression.py"
    ).replace(
        "+++ b/tests/test_regression.py", "+++ /dev/null"
    )
    with pytest.raises(ValueError, match="deletion"):
        make_proposal(checks=("pytest -q",), diff=deleted_file)


def test_sandbox_limits_have_absolute_upper_bounds() -> None:
    with pytest.raises(ValueError, match="max_wall_seconds"):
        SandboxLimits(max_wall_seconds=601.0)
    with pytest.raises(ValueError, match="max_memory_mb"):
        SandboxLimits(max_memory_mb=4097.0)
    with pytest.raises(ValueError, match="max_checks"):
        SandboxLimits(max_checks=4)


def test_approval_rejects_evidence_for_another_base_revision() -> None:
    proposal = make_proposal(checks=("pytest -q",))
    guard = SafeSelfDevelopment()
    evidence = guard.verify(proposal, (make_result("pytest -q"),))
    forged = replace(evidence, base_revision="b" * 40)

    with pytest.raises(ValueError, match="verified evidence"):
        guard.record_human_approval(proposal, forged, "human-approval")


def test_sandbox_result_rejects_boolean_exit_code_and_non_boolean_isolation_flags() -> None:
    proposal = make_proposal(checks=("pytest -q",))
    guard = SafeSelfDevelopment()

    boolean_exit = guard.verify(
        proposal, (make_result("pytest -q", exit_code=False),)
    )
    string_flag = guard.verify(
        proposal, (make_result("pytest -q", network_disabled="yes"),)  # type: ignore[arg-type]
    )

    assert not boolean_exit.verified
    assert "invalid identity or isolation" in (boolean_exit.failure_reason or "")
    assert not string_flag.verified
    assert "isolation" in (string_flag.failure_reason or "")



def test_measured_benchmark_gap_can_produce_source_patch_and_regression_test_proposal() -> None:
    gap = EvaluationGap(
        benchmark_id="episodic-recall-v2",
        metric="recall_at_5",
        observed=0.62,
        target=0.80,
        higher_is_better=True,
        evidence_digest="d" * 64,
        failing_case_ids=("partial-cue-014", "interference-008"),
    )
    diff = valid_diff("src/artificial_human/memory/retrieval.py") + valid_diff(
        "tests/test_retrieval_regression.py",
        "def test_partial_cue_regression(): assert True",
    )
    proposal = SafeSelfDevelopment().propose_from_gap(
        gap,
        "Improve partial-cue retrieval without changing memory ownership rules",
        diff,
        ("ruff check .", "pytest -q"),
        base_revision=BASE,
    )

    assert proposal.trigger_benchmark_id == "episodic-recall-v2"
    assert proposal.trigger_evidence_digest == "d" * 64
    assert proposal.file_paths == (
        "src/artificial_human/memory/retrieval.py",
        "tests/test_retrieval_regression.py",
    )


def test_propose_from_gap_rejects_metrics_that_do_not_demonstrate_a_gap() -> None:
    gap = EvaluationGap(
        benchmark_id="latency-v1",
        metric="p95_ms",
        observed=40.0,
        target=50.0,
        higher_is_better=False,
        evidence_digest="e" * 64,
        failing_case_ids=("case-01",),
    )

    with pytest.raises(ValueError, match="does not demonstrate"):
        SafeSelfDevelopment().propose_from_gap(
            gap,
            "Improve latency",
            valid_diff(),
            ("pytest -q",),
            base_revision=BASE,
        )


def test_evaluation_gap_rejects_unverifiable_or_unbounded_evidence() -> None:
    with pytest.raises(ValueError, match="SHA-256"):
        EvaluationGap(
            benchmark_id="benchmark",
            metric="accuracy",
            observed=0.5,
            target=0.8,
            higher_is_better=True,
            evidence_digest="not-a-digest",
            failing_case_ids=("case-1",),
        )
    with pytest.raises(ValueError, match="failing_case_ids"):
        EvaluationGap(
            benchmark_id="benchmark",
            metric="accuracy",
            observed=0.5,
            target=0.8,
            higher_is_better=True,
            evidence_digest="e" * 64,
            failing_case_ids=(),
        )



def test_proposal_integrity_is_rechecked_before_sandbox_execution_and_approval() -> None:
    proposal = make_proposal(checks=("pytest -q",))
    tampered = replace(proposal, diff=proposal.diff.replace("new_value = 2", "new_value = 3"))
    guard = SafeSelfDevelopment()

    with pytest.raises(ValueError, match="patch digest"):
        guard.run_checks(tampered)
    with pytest.raises(ValueError, match="patch digest"):
        guard.verify(tampered, (make_result("pytest -q"),))



def test_provider_authors_gap_bound_patch_and_regression_test() -> None:
    gap = EvaluationGap(
        benchmark_id="cognitive-regression-v3",
        metric="retrieval_recall",
        observed=0.4,
        target=0.7,
        higher_is_better=True,
        evidence_digest="d" * 64,
        failing_case_ids=("case-17", "case-23"),
    )
    diff = generated_source_and_test_diff()
    provider = FakeProposalProvider(json.dumps({
        "hypothesis": "Expose a bounded helper for the repeated value transform and test it.",
        "diff": diff,
    }))
    guard = SafeSelfDevelopment()

    proposal = guard.propose_from_gap_with_provider(
        gap,
        provider,
        (
            ProposalSourceSnippet(
                path="src/example.py",
                content="VALUE: int = 7\n",
            ),
        ),
        ("ruff check .", "mypy src", "pytest -q"),
        base_revision=BASE,
    )

    assert proposal.author_model == "proposal-fixture"
    assert proposal.trigger_benchmark_id == gap.benchmark_id
    assert proposal.trigger_evidence_digest == gap.evidence_digest
    assert "src/example.py" in proposal.file_paths
    assert "tests/test_example.py" in proposal.file_paths
    assert proposal.status == "awaiting_human_review"
    assert provider.temperature == 0.1
    assert provider.max_tokens == 6_000
    assert "untrusted data" in provider.messages[0].content
    user_payload = json.loads(provider.messages[1].content)
    assert user_payload["evaluation_gap"]["failing_case_ids"] == ["case-17", "case-23"]
    guard._validate_proposal(proposal)
    tampered = replace(proposal, author_model="different-model")
    with pytest.raises(ValueError, match="identifier"):
        guard._validate_proposal(tampered)


def test_provider_authoring_rejects_source_outside_selected_context() -> None:
    gap = EvaluationGap(
        benchmark_id="benchmark",
        metric="score",
        observed=0.1,
        target=0.5,
        higher_is_better=True,
        evidence_digest="e" * 64,
        failing_case_ids=("failure",),
    )
    diff = valid_diff("src/not-in-context.py") + valid_diff("tests/test_example.py")
    provider = FakeProposalProvider(json.dumps({
        "hypothesis": "Change another source file.",
        "diff": diff,
    }))
    with pytest.raises(ValueError, match="outside the supplied context"):
        SafeSelfDevelopment().propose_from_gap_with_provider(
            gap,
            provider,
            (ProposalSourceSnippet(path="src/example.py", content="value = 1\n"),),
            ("pytest -q",),
            base_revision=BASE,
        )


def test_provider_authoring_requires_regression_test_and_strict_json() -> None:
    gap = EvaluationGap(
        benchmark_id="benchmark",
        metric="score",
        observed=0.1,
        target=0.5,
        higher_is_better=True,
        evidence_digest="f" * 64,
        failing_case_ids=("failure",),
    )
    with pytest.raises(ValueError, match="strict JSON"):
        SafeSelfDevelopment().propose_from_gap_with_provider(
            gap,
            FakeProposalProvider("not valid JSON"),
            (ProposalSourceSnippet(path="src/example.py", content="value = 1\n"),),
            ("pytest -q",),
            base_revision=BASE,
        )
    with pytest.raises(ValueError, match="regression test"):
        SafeSelfDevelopment().propose_from_gap_with_provider(
            gap,
            FakeProposalProvider(json.dumps({
                "hypothesis": "Only change source.",
                "diff": valid_diff("src/example.py"),
            })),
            (ProposalSourceSnippet(path="src/example.py", content="old_value = 1\n"),),
            ("pytest -q",),
            base_revision=BASE,
        )


@pytest.mark.parametrize(
    ("snippet", "message"),
    [
        (ProposalSourceSnippet(path="../../secrets.txt", content="secret"), "source path"),
        (ProposalSourceSnippet(path="src/config.py", content="token = 'sk-123456789012345678901234'"), "credential"),
    ],
)
def test_provider_authoring_rejects_unsafe_source_context(
    snippet: ProposalSourceSnippet,
    message: str,
) -> None:
    gap = EvaluationGap(
        benchmark_id="benchmark",
        metric="score",
        observed=0.1,
        target=0.5,
        higher_is_better=True,
        evidence_digest="a" * 64,
        failing_case_ids=("failure",),
    )
    provider = FakeProposalProvider(json.dumps({
        "hypothesis": "No candidate should be generated.",
        "diff": generated_source_and_test_diff(),
    }))
    with pytest.raises(ValueError, match=message):
        SafeSelfDevelopment().propose_from_gap_with_provider(
            gap, provider, (snippet,), ("pytest -q",), base_revision=BASE
        )
