"""End-to-end tests for Milestones 1-6 autonomous knowledge, intelligence, learning, coding, validation & controlled autonomy."""
from __future__ import annotations

import base64
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
import pytest

from artificial_human.api import create_app
from artificial_human.autonomy import (
    AutonomousCoder,
    CodebaseIndex,
    ControlledAutonomyController,
    DocsCrawler,
    GitHubKnowledgeClient,
    GitHubPermissions,
    PersistentKnowledgeStore,
    SecurityAndDependencyScanner,
    ValidationEngine,
    measure_benchmark,
    validate_public_https_url,
)
from artificial_human.development.learning_pr import GitHubPullRequestPublisher, LearningProposalRegistry
from artificial_human.development.self_development import EvaluationGap, SafeSelfDevelopment
from artificial_human.organism import ArtificialOrganism


def test_milestone_1_github_permissions_pagination_rate_limits_and_docs_crawler() -> None:
    # SSRF validation rejects loopback, private IP literals, and non-HTTPS URLs.
    with pytest.raises(ValueError, match="HTTPS"):
        validate_public_https_url("http://example.com/docs")
    with pytest.raises(ValueError, match="Blocked non-public"):
        validate_public_https_url("https://127.0.0.1/admin")
    with pytest.raises(ValueError, match="Blocked non-public"):
        validate_public_https_url("https://169.254.169.254/latest/meta-data")

    # Insufficient permissions fail closed.
    limited = GitHubKnowledgeClient(
        token="ghp_test",
        permissions=GitHubPermissions(contents_read=False, metadata_read=True),
    )
    with pytest.raises(PermissionError, match="contents_read"):
        limited.discover_repositories()
    limited.close()

    # App JWT exchange -> installation token -> paginated discovery -> rate limit backoff -> truncated large repo BFS ingestion.
    sleeps: list[float] = []
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        url = str(request.url)
        if url.endswith("/app/installations/42/access_tokens"):
            return httpx.Response(
                201,
                json={"token": "ghs_install_tok", "permissions": {"contents": "read", "metadata": "read"}},
            )
        if "/user/repos" in url and "page=2" not in url:
            return httpx.Response(
                200,
                json=[{"full_name": "org/repo-one", "default_branch": "main", "license": {"spdx_id": "MIT"}, "stargazers_count": 5}],
                headers={"Link": '<https://api.github.com/user/repos?per_page=1&page=2>; rel="next"'},
            )
        if "/user/repos" in url and "page=2" in url:
            if call_count == 3:
                return httpx.Response(429, headers={"Retry-After": "1"})
            return httpx.Response(
                200,
                json=[{"full_name": "org/repo-two", "default_branch": "main", "license": {"spdx_id": "Apache-2.0"}, "stargazers_count": 9}],
            )
        if url.endswith("/repos/org/big-repo"):
            return httpx.Response(200, json={"full_name": "org/big-repo", "default_branch": "main", "license": {"spdx_id": "BSD-3-Clause"}, "html_url": "https://github.com/org/big-repo"})
        if "/git/ref/heads/main" in url:
            return httpx.Response(200, json={"object": {"sha": "a" * 40}})
        if "/git/trees/" in url:
            # Simulate truncated giant repository triggering BFS /contents fallback.
            return httpx.Response(200, json={"truncated": True, "tree": [{"path": "src/a.py", "type": "blob", "size": 20}]})
        if url.endswith("/contents?ref=main"):
            return httpx.Response(200, json=[{"type": "dir", "path": "src"}, {"type": "file", "path": "README.md", "size": 12}])
        if url.endswith("/contents/src?ref=main"):
            return httpx.Response(200, json=[{"type": "file", "path": "src/core.py", "size": 30}])
        if url.endswith("/contents/README.md?ref=main"):
            return httpx.Response(200, json={"content": base64.b64encode(b"# Big Repo\n").decode()})
        if url.endswith("/contents/src/core.py?ref=main"):
            return httpx.Response(200, json={"content": base64.b64encode(b"def solve():\n    return 42\n").decode()})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    app_client, _ = GitHubKnowledgeClient.exchange_app_installation_token(
        app_jwt="jwt-header.payload.sig",
        installation_id=42,
        transport=transport,
    )
    app_client._sleep = sleeps.append
    repos = app_client.discover_repositories(per_page=1, max_pages=3)
    assert [r.full_name for r in repos] == ["org/repo-one", "org/repo-two"]
    assert app_client.rate_limit_retries == 1 and sleeps == [1.0]

    ingested = app_client.ingest_repository("org/big-repo")
    assert ingested.license_spdx == "BSD-3-Clause"
    assert "src/core.py" in ingested.files and "README.md" in ingested.files
    app_client.close()

    # Website crawler with robots.txt, same-origin enforcement & HTML sanitization.
    def web_handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u == "https://docs.example.org/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private\n")
        if u == "https://docs.example.org/":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text=(
                    "<html><head><title>Engine Docs</title><script>alert(1)</script></head>"
                    "<body><h1>Neural API</h1><p>Guide text</p>"
                    "<pre>def hello(): return 'hi'</pre>"
                    "<a href='/guide'>Guide</a><a href='/private/secret'>Secret</a>"
                    "<a href='https://evil.example.com/'>Offsite</a></body></html>"
                ),
            )
        if u == "https://docs.example.org/guide":
            return httpx.Response(200, headers={"Content-Type": "text/html"}, text="<h1>Guide</h1><p>Details.</p>")
        return httpx.Response(404)

    crawler = DocsCrawler(transport=httpx.MockTransport(web_handler))
    pages = crawler.crawl("https://docs.example.org/", max_pages=5, max_depth=2)
    assert [p.url for p in pages] == ["https://docs.example.org/", "https://docs.example.org/guide"]
    assert "alert(1)" not in pages[0].text
    assert pages[0].code_blocks == ("def hello(): return 'hi'",)
    crawler.close()


def test_milestone_2_ast_code_intelligence_search_call_graph_and_impact() -> None:
    files = {
        "src/app/math_ops.py": (
            '"""Math utilities."""\n'
            "def normalize_signal(value: float) -> float:\n"
            '    """Clamp and normalize."""\n'
            "    return max(0.0, min(1.0, value))\n"
        ),
        "src/app/pipeline.py": (
            "from app.math_ops import normalize_signal\n"
            "def run_pipeline(x: float) -> float:\n"
            "    if x > 0:\n"
            "        return normalize_signal(x)\n"
            "    return 0.0\n"
        ),
        "tests/test_pipeline.py": (
            "from app.pipeline import run_pipeline\n"
            "def test_run_pipeline() -> None:\n"
            "    assert run_pipeline(0.5) == 0.5\n"
        ),
    }
    idx = CodebaseIndex(files)
    hits = idx.search("clamp normalize signal")
    assert hits and hits[0].path == "src/app/math_ops.py"
    assert "app.pipeline.run_pipeline" in idx.reverse_callers["normalize_signal"]

    impact = idx.analyze_change_impact(["src/app/math_ops.py"])
    assert "app.pipeline" in impact.downstream_modules
    assert "tests/test_pipeline.py" in impact.impacted_tests

    arch = idx.architecture_map()
    assert arch["python_modules"] == 3
    assert arch["top_hubs"][0]["module"] == "app.math_ops"

    updated = dict(files)
    updated["src/app/math_ops.py"] = files["src/app/math_ops.py"].replace(
        "value: float", "value: float, gain: float = 1.0"
    )
    cmp = idx.compare_revisions(updated)
    assert cmp.modified_signatures and cmp.modified_signatures[0]["symbol"] == "app.math_ops.normalize_signal"


def test_milestone_3_persistent_learning_dedup_versioning_licenses_and_experiments(tmp_path) -> None:
    db_file = tmp_path / "knowledge.sqlite3"
    store = PersistentKnowledgeStore(storage_path=db_file)

    e1, dedup1 = store.learn(
        title="LIF membrane clamping",
        content="Clamp membrane voltage below threshold after spike.",
        topic="neuro",
        source_url="https://github.com/org/repo",
        repository="org/repo",
        license_spdx="MIT",
        attribution="Org Authors",
        logical_key="lif.clamp",
        confidence=0.65,
    )
    assert dedup1 is False and e1.version == 1

    # Duplicate content deduplicates & boosts confidence instead of duplicating.
    e1_dup, dedup2 = store.learn(
        title="LIF membrane clamping",
        content="Clamp membrane voltage below threshold after spike.",
        topic="neuro",
        logical_key="lif.clamp",
    )
    assert dedup2 is True and e1_dup.entry_id == e1.entry_id and e1_dup.confidence > 0.65

    # Updated content creates v2 superseding v1 cleanly.
    e2, _ = store.learn(
        title="LIF membrane clamping updated",
        content="Reset membrane potential to v_reset cleanly across refractory period.",
        topic="neuro",
        license_spdx="Apache-2.0",
        logical_key="lif.clamp",
        confidence=0.80,
    )
    assert e2.version == 2 and e2.supersedes_id == e1.entry_id
    assert len(store.version_chain(e2.entry_id)) == 2

    # Record success & failure experiment lessons and reload from SQLite across restart.
    store.record_experiment(
        hypothesis="Add zero-floor guard",
        target_files=("src/app/math_ops.py",),
        outcome="failure",
        lesson="Do not clamp negative proprioceptive velocity blindly.",
        error_summary="AssertionError in test_velocity",
    )
    reloaded = PersistentKnowledgeStore(storage_path=db_file)
    assert reloaded.summary()["persistence_mode"] == "sqlite"
    assert reloaded.summary()["experiment_failures"] == 1
    assert reloaded.license_report()["permissive_count"] >= 2
    hits = reloaded.retrieve("refractory membrane", top_k=3)
    assert hits and hits[0]["entry_id"] == e2.entry_id


def test_milestone_4_5_6_isolated_coder_validation_rejection_pr_merge_and_rollback() -> None:
    baseline = {
        "src/sample_mod.py": (
            '"""Sample module."""\n'
            "def double_positive(x: int) -> int:\n"
            "    if x > 0:\n"
            "        if x > 10:\n"
            "            if x > 100:\n"
            "                return x * 2\n"
            "        return x * 2\n"
            "    return 0\n"
        ),
        "tests/test_sample_mod.py": (
            "from sample_mod import double_positive\n"
            "def test_double_positive() -> None:\n"
            "    assert double_positive(3) == 6\n"
        ),
    }

    knowledge = PersistentKnowledgeStore()
    index = CodebaseIndex(baseline)
    coder = AutonomousCoder(knowledge_store=knowledge)

    gap = EvaluationGap(
        benchmark_id="sample-edge",
        metric="accuracy",
        observed=0.5,
        target=1.0,
        higher_is_better=True,
        evidence_digest="a" * 64,
        failing_case_ids=("neg_case",),
    )
    tasks = coder.identify_tasks(index, evaluation_gaps=(gap,))
    assert tasks and tasks[0].priority == 1
    plan = coder.create_change_plan(tasks[0], index, additional_files=("src/sample_mod.py", "tests/test_sample_mod.py"))

    # Simulate initial buggy patch + automated repair attempt in isolated git workspace.
    broken_patch = {
        "src/sample_mod.py": (
            '"""Sample module."""\n'
            "def double_positive(x: int) -> int:\n"
            '    """Return doubled value for positive ints or zero."""\n'
            "    return x * 3 if x > 0 else 0\n"
        )
    }

    def workspace_check(ws_root: Path) -> tuple[bool, str]:
        ns: dict[str, object] = {}
        exec(compile((ws_root / "src/sample_mod.py").read_text(), "sample_mod.py", "exec"), ns)
        fn = ns["double_positive"]
        assert callable(fn)
        if fn(3) != 6:  # type: ignore[operator]
            return False, "AssertionError: expected 6 for double_positive(3)"
        return True, "1 passed"

    def repair_callback(attempt: int, err: str, current: dict[str, str]) -> dict[str, str]:
        assert "expected 6" in err
        return {
            "src/sample_mod.py": current["src/sample_mod.py"].replace("x * 3", "x * 2"),
            "tests/test_sample_mod.py": current["tests/test_sample_mod.py"] + "    assert double_positive(-2) == 0\n",
        }

    attempt_res = coder.execute_with_repair(
        plan=plan,
        baseline_files=baseline,
        initial_edits=broken_patch,
        check_runner=workspace_check,
        repair_fn=repair_callback,
        max_attempts=3,
    )
    assert attempt_res.passed_checks is True
    assert attempt_res.attempts_used == 2
    assert knowledge.summary()["experiment_failures"] >= 1
    assert knowledge.summary()["experiment_successes"] >= 1

    # Milestone 5: security scanner & validation engine auto-reject regression / unsafe patch.
    unsafe_report = SecurityAndDependencyScanner().scan(
        candidate_files={"src/bad.py": "def f(x):\n    return eval(x)\n"}
    )
    assert unsafe_report.passed is False and unsafe_report.findings[0].rule == "dynamic_code_exec"

    proposal = SafeSelfDevelopment().propose_from_gap(
        gap,
        "Fix complexity & document double_positive",
        attempt_res.unified_diff,
        ("pytest -q",),
        base_revision="b" * 40,
    )
    validator = ValidationEngine(knowledge_store=knowledge)
    candidate_files = {
        "src/sample_mod.py": (
            '"""Sample module."""\n'
            "def double_positive(x: int) -> int:\n"
            '    """Return doubled value for positive ints or zero."""\n'
            "    return x * 2 if x > 0 else 0\n"
        ),
        "tests/test_sample_mod.py": baseline["tests/test_sample_mod.py"] + "    assert double_positive(-2) == 0\n",
    }

    # Regression benchmark triggers automatic rejection & records lesson!
    regressed_bm = measure_benchmark("throughput", lambda: 100.0, lambda: 70.0, higher_is_better=True)
    bad_verdict = validator.validate_candidate(
        proposal,
        baseline_files=baseline,
        candidate_files=candidate_files,
        benchmarks=(regressed_bm,),
    )
    assert bad_verdict.passed is False
    assert "regression" in bad_verdict.rejection_reasons[0].casefold()

    # Passing benchmark -> approved_for_pr -> Milestone 6 PR + Review Report + Owner Merge Gate + Rollback monitor!
    good_bm = measure_benchmark("throughput", lambda: 100.0, lambda: 125.0, higher_is_better=True)
    good_verdict = validator.validate_candidate(
        proposal,
        baseline_files=baseline,
        candidate_files=candidate_files,
        benchmarks=(good_bm,),
    )
    assert good_verdict.passed is True

    # Mock GitHub PR + review comment + owner-approved merge APIs.
    def gh_handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u.endswith("/git/ref/heads/main"):
            return httpx.Response(200, json={"object": {"sha": "b" * 40}})
        if "/git/commits/" in u:
            return httpx.Response(200, json={"tree": {"sha": "c" * 40}})
        if "/contents/" in u:
            rel = u.split("/contents/", 1)[1].split("?", 1)[0]
            return httpx.Response(200, json={"content": base64.b64encode(baseline[rel].encode()).decode()})
        if u.endswith("/git/trees"):
            return httpx.Response(201, json={"sha": "d" * 40})
        if u.endswith("/git/commits"):
            return httpx.Response(201, json={"sha": "e" * 40})
        if u.endswith("/git/refs"):
            return httpx.Response(201, json={"ref": "refs/heads/learning/test"})
        if "/pulls?state=open" in u:
            return httpx.Response(200, json=[])
        if u.endswith("/pulls") and request.method == "POST":
            return httpx.Response(201, json={"number": 77, "html_url": "https://github.com/aakashsiwach/artificial-human/pull/77"})
        if u.endswith("/labels") or u.endswith("/comments"):
            return httpx.Response(201, json={})
        if u.endswith("/pulls/77/merge") and request.method == "PUT":
            return httpx.Response(200, json={"merged": True})
        return httpx.Response(404)

    publisher = GitHubPullRequestPublisher(
        token="ghp_test",
        repository="aakashsiwach/artificial-human",
        transport=httpx.MockTransport(gh_handler),
    )
    controller = ControlledAutonomyController(registry=LearningProposalRegistry(), knowledge_store=knowledge)

    with pytest.raises(ValueError, match="Refusing to open Pull Request"):
        controller.publish_verified_pr(proposal, bad_verdict, publisher)

    pr_res, review_report = controller.publish_verified_pr(
        proposal,
        good_verdict,
        publisher,
        sources=("MIT · org/repo",),
    )
    assert pr_res.pr_number == 77 and pr_res.merged is False
    assert "Before vs After Benchmarks" in review_report.summary_markdown

    merged = controller.approve_and_merge(
        proposal.identifier,
        approval_reference="owner:aakash:approved",
        publisher=publisher,
    )
    assert merged.merged is True
    publisher.close()

    # Deployment probe sees degraded health -> triggers automatic rollback -> logs feedback lesson!
    rollback_called = False

    def deploy_handler(request: httpx.Request) -> httpx.Response:
        nonlocal rollback_called
        u = str(request.url)
        if u == "https://api.render.com/deploy/srv-1":
            return httpx.Response(200, json={"ok": True})
        if u == "https://api.example.org/health":
            return httpx.Response(200, json={"status": "degraded", "commit": "old"})
        if u == "https://api.render.com/rollback/srv-1":
            rollback_called = True
            return httpx.Response(200, json={"rolled_back": True})
        return httpx.Response(404)

    deploy_res = controller.deploy_monitor_and_rollback(
        deploy_hook_url="https://api.render.com/deploy/srv-1",
        health_url="https://api.example.org/health",
        rollback_hook_url="https://api.render.com/rollback/srv-1",
        proposal_id=proposal.identifier,
        expected_commit="e" * 40,
        transport=httpx.MockTransport(deploy_handler),
    )
    assert rollback_called is True
    assert deploy_res.rolled_back is True and deploy_res.healthy is False


def test_autonomy_api_routes_and_ram_only_default(tmp_path) -> None:
    organism = ArtificialOrganism(owner_id="autonomy-owner")
    assert organism.autonomy.knowledge.storage_path is None
    assert organism.autonomy.status()["milestones"]["m3_persistent_learning"] == "ram_only"

    client = TestClient(create_app(organism))
    overview = client.get("/monitor/overview").json()
    assert overview["autonomy_milestones"]["m6_controlled_autonomy"] == "owner_approval_required"

    idx_resp = client.post(
        "/autonomy/code/index",
        json={"files": {"src/mod.py": "def alpha_beta():\n    '''Compute.'''\n    return 1\n"}},
    )
    assert idx_resp.status_code == 200 and idx_resp.json()["symbol_count"] == 1

    search_resp = client.post("/autonomy/code/search", json={"query": "alpha beta"})
    assert search_resp.status_code == 200 and search_resp.json()["hits"][0]["path"] == "src/mod.py"

    learn_resp = client.post(
        "/autonomy/knowledge",
        json={
            "title": "Alpha pattern",
            "content": "Prefer pure functions for deterministic steps.",
            "license_spdx": "MIT",
        },
    )
    assert learn_resp.status_code == 201 and learn_resp.json()["deduplicated"] is False

    q_resp = client.get("/autonomy/knowledge/search", params={"q": "deterministic steps"})
    assert q_resp.status_code == 200 and len(q_resp.json()["results"]) == 1

    scan_resp = client.post(
        "/autonomy/security/scan",
        json={"files": {"src/bad.py": "x = eval('1+1')\n"}},
    )
    assert scan_resp.status_code == 200 and scan_resp.json()["passed"] is False
