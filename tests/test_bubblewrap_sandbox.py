from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

import pytest

from artificial_human.brain.providers.base import ChatMessage, Generation
from artificial_human.development.bubblewrap_sandbox import (
    BubblewrapSandboxExecutor,
    BubblewrapUnavailable,
)
from artificial_human.development.self_development import (
    EvaluationGap,
    ProposalSourceSnippet,
    SafeSelfDevelopment,
)


def _git(root: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
        },
    )
    return result.stdout.strip()


def _blob_id(content: str) -> str:
    encoded = content.encode("utf-8")
    return hashlib.sha1(f"blob {len(encoded)}\0".encode("ascii") + encoded).hexdigest()[:7]


def _proposal_diff() -> str:
    original = "VALUE: int = 7\n"
    updated = "VALUE: int = 7\n\n\ndef next_value() -> int:\n    return VALUE + 1\n"
    regression = (
        "from sandbox_demo import next_value\n"
        "\n"
        "\n"
        "def test_candidate_value() -> None:\n"
        "    assert next_value() == 8\n"
    )
    source_diff = (
        "diff --git a/src/sandbox_demo/__init__.py b/src/sandbox_demo/__init__.py\n"
        f"index {_blob_id(original)}..{_blob_id(updated)} 100644\n"
        "--- a/src/sandbox_demo/__init__.py\n"
        "+++ b/src/sandbox_demo/__init__.py\n"
        "@@ -1 +1,5 @@\n"
        " VALUE: int = 7\n"
        "+\n"
        "+\n"
        "+def next_value() -> int:\n"
        "+    return VALUE + 1\n"
    )
    test_diff = (
        "diff --git a/tests/test_candidate.py b/tests/test_candidate.py\n"
        "new file mode 100644\n"
        f"index 0000000..{_blob_id(regression)}\n"
        "--- /dev/null\n"
        "+++ b/tests/test_candidate.py\n"
        "@@ -0,0 +1,5 @@\n"
        + "".join("+" + line + "\n" for line in regression.rstrip("\n").splitlines())
    )
    return source_diff + test_diff


class _FixtureProposalProvider:
    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Generation:
        assert messages[0].role == "system"
        assert "untrusted data" in messages[0].content
        payload = json.loads(messages[1].content)
        assert payload["evaluation_gap"]["benchmark_id"] == "sandbox-integration-fixture"
        return Generation(
            content=json.dumps({
                "hypothesis": "Add a small typed helper and regression test for the failing candidate value.",
                "diff": _proposal_diff(),
            }),
            model="bubblewrap-integration-fixture",
        )


def _temporary_repository(root: Path) -> str:
    root.mkdir()
    (root / "pyproject.toml").write_text(
        '[tool.ruff]\ntarget-version = "py312"\n'
        '[tool.mypy]\npython_version = "3.12"\n',
        encoding="utf-8",
    )
    package = root / "src" / "sandbox_demo"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE: int = 7\n", encoding="utf-8")
    tests = root / "tests"
    tests.mkdir()
    (tests / "test_base.py").write_text(
        "from sandbox_demo import VALUE\n\n\n"
        "def test_base_value() -> None:\n"
        "    assert VALUE == 7\n",
        encoding="utf-8",
    )
    _git(root, "init", "-q")
    _git(root, "config", "user.name", "Sandbox Integration")
    _git(root, "config", "user.email", "sandbox@example.invalid")
    _git(root, "add", "pyproject.toml", "src", "tests")
    _git(root, "commit", "-q", "-m", "sandbox base")
    return _git(root, "rev-parse", "HEAD")


@pytest.mark.skipif(
    platform.system() != "Linux" or shutil.which("bwrap") is None,
    reason="the real bubblewrap integration test requires Linux and bwrap",
)
def test_real_bubblewrap_runs_allowlisted_checks_in_isolated_tmpfs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    repository = tmp_path / "source"
    base_revision = _temporary_repository(repository)
    host_only_file = repository / "host-only-untracked.txt"
    host_only_file.write_text("must not enter the source archive", encoding="utf-8")
    monkeypatch.setenv("ARTIFICIAL_HUMAN_SANDBOX_SECRET_SENTINEL", "host-secret-not-mounted")

    gap = EvaluationGap(
        benchmark_id="sandbox-integration-fixture",
        metric="candidate_regression",
        observed=0.0,
        target=1.0,
        higher_is_better=True,
        evidence_digest="a" * 64,
        failing_case_ids=("candidate-value-regression",),
    )
    author = SafeSelfDevelopment()
    proposal = author.propose_from_gap_with_provider(
        gap,
        _FixtureProposalProvider(),
        (
            ProposalSourceSnippet(
                path="src/sandbox_demo/__init__.py",
                content="VALUE: int = 7\n",
            ),
        ),
        ("ruff check .", "mypy src", "pytest -q"),
        base_revision=base_revision,
    )
    executor = BubblewrapSandboxExecutor(
        repository,
        work_parent=tmp_path / "executor-work",
    )
    guard = SafeSelfDevelopment(executor=executor)

    try:
        evidence = guard.run_checks(proposal)
    finally:
        executor.close()

    assert evidence.verified, f"{evidence.failure_reason}; results={evidence.results!r}"
    assert evidence.status == "verified_for_human_review"
    assert proposal.trigger_benchmark_id == gap.benchmark_id
    assert proposal.trigger_evidence_digest == gap.evidence_digest
    assert proposal.author_model == "bubblewrap-integration-fixture"
    assert "src/sandbox_demo/__init__.py" in proposal.file_paths
    assert "tests/test_candidate.py" in proposal.file_paths
    assert len(evidence.results) == 3
    assert len({item.sandbox_id for item in evidence.results}) == 1
    for result in evidence.results:
        assert result.exit_code == 0
        assert not result.timed_out
        assert result.isolated_worktree
        assert result.base_read_only
        assert result.filesystem_isolated
        assert result.process_isolated
        assert result.network_disabled
        assert result.credentials_unavailable
        assert result.peak_memory_mb <= 1536
        assert result.output_bytes <= 100_000
        assert len(result.stdout_digest) == 64
        assert len(result.stderr_digest) == 64

    # The proposal is applied only to the namespace's tmpfs workspace.
    assert not (repository / "tests" / "test_candidate.py").exists()
    assert host_only_file.read_text(encoding="utf-8") == "must not enter the source archive"
    assert os.environ["ARTIFICIAL_HUMAN_SANDBOX_SECRET_SENTINEL"] == "host-secret-not-mounted"


def test_executor_rejects_unavailable_bubblewrap(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "source"
    _temporary_repository(repository)
    with pytest.raises(BubblewrapUnavailable, match="bubblewrap"):
        BubblewrapSandboxExecutor(repository, bubblewrap_path=tmp_path / "missing-bwrap")


def test_ci_requires_bubblewrap_when_requested() -> None:
    if os.getenv("ARTIFICIAL_HUMAN_REQUIRE_BWRAP") == "1":
        assert platform.system() == "Linux"
        assert shutil.which("bwrap"), "CI requires the bubblewrap binary"
