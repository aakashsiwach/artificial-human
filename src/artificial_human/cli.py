from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from artificial_human.cognition.benchmark.common import DEFAULT_SEED
from artificial_human.cognition.benchmark.runner import EXTERNAL_SUITES as EXTERNAL_COGNITIVE_SUITES
from artificial_human.cognition.benchmark.runner import SUITES as COGNITIVE_SUITES
from artificial_human.core.models import MemoryKind
from artificial_human.development.prenatal import GESTATION_DAYS, GESTATION_WEEKS, PrenatalBrain
from artificial_human.memory.embeddings import (
    DEFAULT_FASTEMBED_MODEL,
    EmbeddingProvider,
    FastEmbedProvider,
    embedding_provider_from_env,
)
from artificial_human.memory.repository import MemoryRepository
from artificial_human.memory.search import SearchConfig
from artificial_human.memory.system import LongTermMemory

from artificial_human.memory.search import SearchFilters
from artificial_human.organism import ArtificialOrganism

NEWLINE = chr(10)


def _simulate(ticks: int = 10) -> None:
    organism = ArtificialOrganism(database_path=":memory:", embedding_provider=None)
    trace = organism.runtime.run_ticks(ticks)
    print(json.dumps({
        "runtime": organism.runtime.snapshot().as_dict(),
        "ticks_executed": len(trace),
        "last_tick": trace[-1].as_dict() if trace else None,
    }, indent=2))
    print(json.dumps({"status": organism.status()}, indent=2))
    print(json.dumps({
        "immune_demo": organism.evaluate_health("api_error_rate", 0.12, source="simulation")
    }, indent=2))
    print(json.dumps({"memory_demo": _memory_demo(organism)}, indent=2))


def _memory_demo(organism: ArtificialOrganism) -> dict[str, object]:
    """Synthetic temporal-memory demonstration (lexical + temporal; no model needed)."""
    owner = organism.owner_id
    consent = organism.memory.grant_consent(owner)
    previous, _ = organism.long_term_memory.add(
        owner_id=owner, kind=MemoryKind.SEMANTIC, consent_id=consent.id,
        content="The simulated owner works at Company A.", source="simulation",
        fact_key="owner.employer", valid_from="2025-01-01T00:00:00+00:00",
    )
    organism.long_term_memory.supersede(
        owner_id=owner, memory_id=previous.id, consent_id=consent.id,
        content="The simulated owner moved to Company B and works there.", source="simulation",
        valid_from="2026-03-01T00:00:00+00:00",
    )
    reference = datetime(2026, 6, 1, tzinfo=UTC)
    answers: dict[str, object] = {}
    for query in (
        "Where does the owner work now?",
        "Where did the owner work previously?",
        "Where did the owner work in January?",
    ):
        response = organism.long_term_memory.search(owner, query, reference_time=reference)
        answers[query] = {
            "strategy": response.strategy,
            "temporal_intent": response.temporal_query.intent.value,
            "top": [item.memory.content for item in response.results[:1]],
        }
    return answers


def _emit(text: str) -> None:
    """Write report text to stdout as UTF-8 regardless of the console code page.

    Reports contain non-ASCII characters (for example en dashes and minus signs);
    printing them through a cp1252 console or pipe raised UnicodeEncodeError.
    """
    stream = sys.stdout
    buffer = getattr(stream, "buffer", None)
    line = text + "\n"
    if buffer is None:
        stream.write(line)
        return
    stream.flush()
    buffer.write(line.encode("utf-8"))
    buffer.flush()


def _provider_from_args(args: argparse.Namespace) -> EmbeddingProvider | None:
    if args.backend == "none":
        return None
    return FastEmbedProvider(args.model, cache_dir=args.cache_dir, offline=args.offline)


def _memory_eval(args: argparse.Namespace) -> int:
    from artificial_human.memory.benchmark.runner import (
        render_markdown,
        run_benchmark,
        write_reports,
    )

    report = run_benchmark(
        _provider_from_args(args),
        dataset_path=Path(args.dataset) if args.dataset else None,
        threshold=args.threshold,
        progress=lambda message: print(f"[memory-eval] {message}", file=sys.stderr),
    )
    if args.output_dir:
        json_path, markdown_path = write_reports(report, Path(args.output_dir))
        print(f"[memory-eval] wrote {json_path} and {markdown_path}", file=sys.stderr)
    else:
        _emit(render_markdown(report))
    leaks = sum(item["overall"]["owner_leaks"] for item in report["variants"].values())
    if leaks:
        print(f"[memory-eval] owner isolation violated: {leaks} leaked results", file=sys.stderr)
        return 1
    return 0


def _memory_search_service(args: argparse.Namespace):
    """Return the default RAM-only service or an explicitly selected legacy SQLite tool."""
    if not args.legacy_sqlite:
        organism = ArtificialOrganism()
        return organism.owner_id, organism.long_term_memory, None

    owner_id = os.getenv("ARTIFICIAL_HUMAN_OWNER_ID", "local-owner")
    repository = MemoryRepository(os.getenv("ARTIFICIAL_HUMAN_DB_PATH"))
    service = LongTermMemory(
        repository, embedding_provider_from_env(), SearchConfig.from_env()
    )
    return owner_id, service, repository


def _memory_search(args: argparse.Namespace) -> int:
    owner_id, service, repository = _memory_search_service(args)
    try:
        response = service.search(
            owner_id, args.query, top_k=args.top_k,
            filters=SearchFilters(kinds=tuple(MemoryKind(kind) for kind in args.kind or ())),
        )
        payload = response.explain()
        for item, result in zip(payload["results"], response.results, strict=True):
            if args.show_content:
                item["content"] = result.memory.content
        _emit(json.dumps(payload, indent=2, ensure_ascii=False))
    finally:
        if repository is not None:
            repository.close()
    return 0


def _memory_index(args: argparse.Namespace) -> int:
    owner_id, service, repository = _memory_search_service(args)
    try:
        if args.action == "rebuild":
            report = service.reindex(owner_id, full=args.full)
            print(json.dumps(report.as_dict(), indent=2))
        print(json.dumps(service.status(owner_id), indent=2))
    finally:
        if repository is not None:
            repository.close()
    return 0


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}") from error
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="artificial-human")
    commands = parser.add_subparsers(dest="command", required=True)
    simulate = commands.add_parser("simulate", help="Run a deterministic in-memory organism simulation")
    simulate.add_argument("--ticks", type=_positive_int, default=10, help="Number of accelerated simulation ticks")
    commands.add_parser("serve", help="Serve the loopback API on 127.0.0.1:8000")
    commands.add_parser("status", help="Print organism status")
    connectome = commands.add_parser(
        "connectome",
        help="Import a bounded connectome manifest (default: synthetic fixture) and summarise it",
    )
    connectome.add_argument("--manifest", type=Path, help="Path to a manifest JSON file")
    connectome.add_argument("--min-confidence", type=float, default=0.0)
    activity = commands.add_parser(
        "activity-eval",
        help="Run fixed-seed activity forecasting baselines on the simulated connectome fixture",
    )
    activity.add_argument("--output", type=Path, help="Write the JSON report to this path")
    activity.add_argument("--context", type=_positive_int, default=4)
    activity.add_argument("--horizon", type=_positive_int, default=8)
    circuit = commands.add_parser(
        "circuit-eval",
        help="Compare a connectome-derived LIF circuit with shuffled/random/ablation controls",
    )
    circuit.add_argument("--output", type=Path, help="Write the JSON report to this path")
    perception = commands.add_parser(
        "perception-eval",
        help="Run the procedural vision/audio/video/binding perception benchmark",
    )
    perception.add_argument("--output", type=Path, help="Write the JSON report to this path")
    learning = commands.add_parser(
        "learning-eval",
        help="Run the complementary-learning sequential interference / replay benchmark",
    )
    learning.add_argument("--output", type=Path, help="Write the JSON report to this path")
    curriculum_eval = commands.add_parser(
        "curriculum-eval",
        help="Build the provenance-aware curriculum graph, audit coverage and evaluate retrieval",
    )
    curriculum_eval.add_argument("--output", type=Path, help="Write the JSON report to this path")
    integration = commands.add_parser(
        "integration-eval",
        help="Evaluate the perception -> memory -> learning -> recall loop with sleep controls",
    )
    integration.add_argument("--output", type=Path, help="Write the JSON report to this path")
    improvement = commands.add_parser(
        "improvement-proposal",
        help="Measure a gap and prepare an unapplied, human-review code proposal",
    )
    improvement.add_argument("--output", type=Path, help="Write the JSON report to this path")
    improvement.add_argument("--repo", type=Path, default=Path("."))
    improvement.add_argument("--base-revision", help="40-character commit SHA (default: HEAD)")

    prenatal = commands.add_parser(
        "prenatal", help="Run the in-memory prenatal developmental simulation"
    )
    prenatal.add_argument("--days", type=int, default=GESTATION_DAYS)
    prenatal.add_argument("--seed", type=int, default=DEFAULT_SEED)
    prenatal.add_argument(
        "--exposure", action="append", default=[], metavar="WEEK:MODALITY:INTENSITY",
        help="Explicit scalar cue, e.g. 25:auditory:0.7 (repeatable)",
    )

    search = commands.add_parser("memory-search", help="Hybrid search of consented memories")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--kind", action="append", choices=[kind.value for kind in MemoryKind])
    search.add_argument(
        "--show-content", action="store_true",
        help="Include memory content in the output (omitted by default)",
    )
    search.add_argument(
        "--legacy-sqlite", action="store_true",
        help="Explicitly use the legacy SQLite store; default search is RAM-only",
    )

    index = commands.add_parser("memory-index", help="Inspect or rebuild the semantic index")
    index.add_argument("action", choices=("status", "rebuild"))
    index.add_argument("--full", action="store_true", help="Re-embed every eligible memory")
    index.add_argument(
        "--legacy-sqlite", action="store_true",
        help="Explicitly use the legacy SQLite store; default index is RAM-only",
    )

    evaluate = commands.add_parser("memory-eval", help="Run the retrieval benchmark")
    evaluate.add_argument("--backend", choices=("fastembed", "none"), default="fastembed")
    evaluate.add_argument("--model", default=DEFAULT_FASTEMBED_MODEL)
    evaluate.add_argument("--cache-dir", default=".artificial-human/models")
    evaluate.add_argument("--offline", action="store_true", help="Use only a cached model")
    evaluate.add_argument("--dataset", help="Alternative dataset JSON path")
    evaluate.add_argument(
        "--threshold", type=float, help="Fixed similarity threshold (skips tuning)"
    )
    evaluate.add_argument("--output-dir", help="Write JSON and Markdown reports here")

    cognition = commands.add_parser(
        "cognition-eval",
        help="Evaluate attention, working memory, prediction, memory and the integrated cycle",
        description=(
            "Runs offline by default. External suites (longmemeval, digit-span) run only when "
            "their local data path is given; nothing is ever downloaded. Exit status: 0 = "
            "evaluation completed (whatever the scores), 1 = execution or dataset error, "
            "2 = invalid arguments, 3 = a safety invariant (owner isolation) failed."
        ),
    )
    cognition.add_argument(
        "--suite", action="append",
        choices=("all", *COGNITIVE_SUITES, *EXTERNAL_COGNITIVE_SUITES),
        help="Suite to run (repeatable; default: all internal suites plus any external "
             "suite whose data path is given)",
    )
    cognition.add_argument(
        "--longmemeval-path",
        help="Local path to longmemeval_oracle.json (opt-in external suite)",
    )
    cognition.add_argument(
        "--digit-span-dir",
        help="Local directory of NEMAR on003838 sub-*_task-memory_beh.tsv files (opt-in)",
    )
    cognition.add_argument(
        "--external-limit", type=_positive_int,
        help="Evaluate only the first N LongMemEval questions (quick checks)",
    )
    cognition.add_argument(
        "--report-stem",
        help="File-name stem for written reports (default: external-evaluation when only "
             "external suites run, otherwise cognitive-evaluation)",
    )
    cognition.add_argument("--seed", type=int, default=DEFAULT_SEED)
    cognition.add_argument("--output-dir", help="Write report files here (default: stdout)")
    cognition.add_argument(
        "--format", action="append", choices=("json", "markdown"),
        help="Output format (repeatable; default: both with --output-dir, markdown on stdout)",
    )
    cognition.add_argument(
        "--embedding-backend", choices=("none", "fastembed"), default="none",
        help="Optional local embedding model for semantic variants (default: none, offline)",
    )
    cognition.add_argument("--model", default=DEFAULT_FASTEMBED_MODEL)
    cognition.add_argument("--cache-dir", default=".artificial-human/models")
    cognition.add_argument("--offline", action="store_true", help="Use only a cached model")
    return parser


def _cognition_eval(args: argparse.Namespace) -> int:
    from artificial_human.cognition.benchmark.external import ExternalDatasetError
    from artificial_human.cognition.benchmark.report import render_markdown
    from artificial_human.cognition.benchmark.runner import (
        InvariantViolation,
        resolve_suites,
        run_cognitive_evaluation,
        write_reports,
    )

    paths = (("--longmemeval-path", args.longmemeval_path), ("--digit-span-dir", args.digit_span_dir))
    empty = [flag for flag, value in paths if value is not None and not value.strip()]
    if empty:
        print(f"[cognition-eval] invalid arguments: empty path for {', '.join(empty)}",
              file=sys.stderr)
        return 2
    available = [name for name, value in (("longmemeval", args.longmemeval_path),
                                          ("digit-span", args.digit_span_dir)) if value is not None]
    try:
        selected = resolve_suites(args.suite or ["all"], available_external=available)
    except ValueError as error:
        print(f"[cognition-eval] invalid arguments: {error}", file=sys.stderr)
        return 2
    stem = args.report_stem
    if stem is None:
        only_external = all(name in EXTERNAL_COGNITIVE_SUITES for name in selected)
        stem = "external-evaluation" if only_external else "cognitive-evaluation"
    elif not stem.strip() or stem in (".", "..") or any(sep in stem for sep in ("/", "\\")):
        print(f"[cognition-eval] invalid arguments: --report-stem must be a plain file-name "
              f"stem, not {stem!r}", file=sys.stderr)
        return 2
    provider: EmbeddingProvider | None = None
    if args.embedding_backend == "fastembed":
        provider = FastEmbedProvider(args.model, cache_dir=args.cache_dir, offline=args.offline)
    try:
        report = run_cognitive_evaluation(
            args.suite or ["all"], seed=args.seed, provider=provider,
            progress=lambda message: print(f"[cognition-eval] {message}", file=sys.stderr),
            longmemeval_path=args.longmemeval_path, digit_span_dir=args.digit_span_dir,
            external_limit=args.external_limit,
        )
    except InvariantViolation as error:
        print(f"[cognition-eval] safety invariant failed: {error}", file=sys.stderr)
        return 3
    except ExternalDatasetError as error:
        print(f"[cognition-eval] external dataset error: {error}", file=sys.stderr)
        return 1
    except Exception as error:  # report execution errors without a traceback dump
        print(f"[cognition-eval] execution error: {type(error).__name__}: {error}",
              file=sys.stderr)
        return 1
    formats = args.format or (["json", "markdown"] if args.output_dir else ["markdown"])
    if args.output_dir:
        for path in write_reports(report, Path(args.output_dir), formats, stem):
            print(f"[cognition-eval] wrote {path}", file=sys.stderr)
    elif "json" in formats:
        _emit(json.dumps(report, indent=1, ensure_ascii=False))
    else:
        _emit(render_markdown(report))
    for name, suite in report["suites"].items():
        print(f"[cognition-eval] {name}: {suite['runtime_seconds']:.2f}s", file=sys.stderr)
    return 0


def _prenatal(args: argparse.Namespace) -> int:
    if not 0 <= args.days <= GESTATION_DAYS:
        print("[prenatal] --days must be between 0 and 280", file=sys.stderr)
        return 2
    if isinstance(args.seed, bool):
        print("[prenatal] --seed must be an integer", file=sys.stderr)
        return 2

    parsed: list[tuple[int, str, float]] = []
    try:
        for value in args.exposure:
            parts = value.split(":")
            if len(parts) != 3:
                raise ValueError("expected WEEK:MODALITY:INTENSITY")
            week = int(parts[0])
            intensity = float(parts[2])
            if not 0 <= week <= GESTATION_WEEKS:
                raise ValueError("exposure week must be between 0 and 40")
            day = week * 7
            if day > args.days:
                raise ValueError("every exposure must occur before --days")
            parsed.append((day, parts[1], intensity))
    except ValueError as error:
        print(f"[prenatal] invalid exposure: {error}", file=sys.stderr)
        return 2

    parsed.sort(key=lambda item: item[0])
    brain = PrenatalBrain(seed=args.seed)
    outcomes = []
    try:
        for day, modality, intensity in parsed:
            brain.advance(day - brain.age_days)
            outcomes.append(asdict(brain.expose(modality, intensity=intensity)))
        brain.advance(args.days - brain.age_days)
    except ValueError as error:
        print(f"[prenatal] simulation error: {error}", file=sys.stderr)
        return 2
    print(json.dumps({
        "simulation": "prenatal_developmental_substrate",
        "snapshot": brain.snapshot().as_dict(),
        "exposures": outcomes,
    }, indent=2, ensure_ascii=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "simulate":
        _simulate(args.ticks)
    elif args.command == "status":
        print(json.dumps(ArtificialOrganism().status(), indent=2))
    elif args.command == "prenatal":
        return _prenatal(args)
    elif args.command == "serve":
        import uvicorn
        uvicorn.run("artificial_human.api:app", host="127.0.0.1", port=8000, reload=False)
    elif args.command == "memory-search":
        return _memory_search(args)
    elif args.command == "memory-index":
        return _memory_index(args)
    elif args.command == "memory-eval":
        return _memory_eval(args)
    elif args.command == "cognition-eval":
        return _cognition_eval(args)
    elif args.command == "connectome":
        return _connectome(args)
    elif args.command == "activity-eval":
        return _activity_eval(args)
    elif args.command == "circuit-eval":
        return _circuit_eval(args)
    elif args.command == "perception-eval":
        return _perception_eval(args)
    elif args.command == "learning-eval":
        return _learning_eval(args)
    elif args.command == "curriculum-eval":
        return _curriculum_eval(args)
    elif args.command == "integration-eval":
        from artificial_human.learning.perceptual_learning import run_integration_eval

        return _write_report(run_integration_eval(), args.output)
    elif args.command == "improvement-proposal":
        from artificial_human.development.measured_improvement import build_noise_floor_proposal

        revision = args.base_revision or _head_revision(args.repo)
        return _write_report(build_noise_floor_proposal(args.repo, revision), args.output)
    return 0


def _write_report(report: dict[str, object], output: Path | None) -> int:
    text = json.dumps(report, indent=2)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + NEWLINE, encoding="utf-8")
    else:
        print(text)
    return 0


def _head_revision(repo: Path) -> str:
    """Resolve HEAD from .git without running a shell."""
    git = repo / ".git"
    head = (git / "HEAD").read_text(encoding="utf-8").strip()
    if not head.startswith("ref: "):
        return head
    ref = head[5:]
    ref_file = git / ref
    if ref_file.exists():
        return ref_file.read_text(encoding="utf-8").strip()
    packed = git / "packed-refs"
    for line in packed.read_text(encoding="utf-8").splitlines():
        if line.endswith(" " + ref):
            return line.split()[0]
    raise ValueError("cannot resolve HEAD revision")


def _curriculum_eval(args: argparse.Namespace) -> int:
    from artificial_human.knowledge.curriculum_eval import run_curriculum_eval

    text = json.dumps(run_curriculum_eval(), indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + NEWLINE, encoding="utf-8")
    else:
        print(text)
    return 0


def _learning_eval(args: argparse.Namespace) -> int:
    from artificial_human.learning.continual_benchmark import run_continual_benchmark

    text = json.dumps(run_continual_benchmark(), indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + NEWLINE, encoding="utf-8")
    else:
        print(text)
    return 0


def _perception_eval(args: argparse.Namespace) -> int:
    from artificial_human.perception.benchmark import run_perception_benchmark

    text = json.dumps(run_perception_benchmark(), indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + NEWLINE, encoding="utf-8")
    else:
        print(text)
    return 0


def _circuit_eval(args: argparse.Namespace) -> int:
    from artificial_human.connectomics import InMemoryConnectomeStore
    from artificial_human.connectomics.circuit import (
        evaluate_circuit_controls,
        sign_from_annotations,
    )
    from artificial_human.connectomics.fixtures import (
        FIXTURE_SIGN_MAP_NAME,
        fixture_annotations,
        tiny_synthetic_connectome,
    )
    from artificial_human.connectomics.identity import SignMap
    from artificial_human.connectomics.proofreading import ProofreadingLedger

    document = tiny_synthetic_connectome()
    store = InMemoryConnectomeStore()
    store.import_manifest(document, actor="cli")
    specimen = store.specimens()[0]
    annotations = fixture_annotations(specimen)
    ledger = ProofreadingLedger.from_store(store, specimen, annotations.values())
    sign_map = SignMap(FIXTURE_SIGN_MAP_NAME,
                       {"acetylcholine": "excitatory", "gaba": "inhibitory"})
    report = evaluate_circuit_controls(
        ledger.graph(),
        sign_source=sign_from_annotations(annotations, sign_map),
        source_version=f"{document['checksum']}|ledger-v{ledger.version}",
        lesions=("c", "d", "e"),
    )
    report["sign_map"] = {"name": sign_map.name, "signs": dict(sign_map.signs)}
    report["limitations"] = [
        "hand-designed synthetic 8-neuron graph built with an input->hub path",
        "weight_per_contact calibrated on the connectome variant only (smallest value in "
        "12..60 at which every hub neuron fires at maximum drive); controls reuse it",
        "transmitter identities are fixture assumptions, not classifier output",
        "simulated dynamics; no biological equivalence is claimed",
    ]
    text = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


def _activity_eval(args: argparse.Namespace) -> int:
    from artificial_human.connectomics.activity import temporal_split
    from artificial_human.connectomics.fixtures import (
        SIMULATION_PROFILE,
        simulated_activity_from_connectome,
    )
    from artificial_human.connectomics.forecasting import (
        EvaluationConfig,
        LinearARForecaster,
        MeanForecaster,
        PersistenceForecaster,
        evaluate_forecasters,
    )

    config = EvaluationConfig(context=args.context, horizon=args.horizon)
    seeds: dict[str, object] = {}
    for seed in (7, 11, 23):
        recording, _ = simulated_activity_from_connectome(seed=seed)
        split = temporal_split(recording.frames, context=config.context, horizon=config.horizon)
        seeds[str(seed)] = evaluate_forecasters(
            recording,
            split,
            [MeanForecaster(), PersistenceForecaster(), LinearARForecaster(),
             LinearARForecaster(multivariate=True)],
            config,
        )
    report = {
        "benchmark": "simulated-connectome-activity-forecasting",
        "simulation_profile": SIMULATION_PROFILE,
        "limitations": [
            "simulated linear-rate data generated from a synthetic graph; not biological activity",
            "stimulus timing is exogenous and not provided to any forecaster",
            "ZAPBench-style metric only; not a reproduction of ZAPBench results",
        ],
        "seeds": seeds,
    }
    text = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


def _connectome(args: argparse.Namespace) -> int:
    from artificial_human.connectomics import ConnectomeGraph, GraphFilter, InMemoryConnectomeStore
    from artificial_human.connectomics.fixtures import tiny_synthetic_connectome

    if args.manifest is not None:
        document = json.loads(args.manifest.read_text(encoding="utf-8"))
    else:
        document = tiny_synthetic_connectome()
    store = InMemoryConnectomeStore()
    job = store.import_manifest(document, actor="cli")
    output: dict[str, object] = {"import": job.as_dict()}
    if job.specimen is not None and job.status.value == "completed":
        specimen = store.specimens()[0]
        graph = ConnectomeGraph.from_store(
            store, specimen, GraphFilter(min_confidence=args.min_confidence)
        )
        output["provenance"] = store.provenance(specimen).as_dict()
        output["graph"] = graph.summary()
        output["region_flow"] = graph.region_flow()
    print(json.dumps(output, indent=2))
    return 0 if job.status.value == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
