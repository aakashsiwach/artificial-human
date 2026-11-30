"""Milestone 2: AST-based code intelligence, semantic code search, call graphs, and impact analysis.

Analyzes Python source strictly via ``ast.parse`` in RAM without importing or executing target code.
"""
from __future__ import annotations

import ast
from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import re
from typing import Any

_IDENT_SPLIT_RE = re.compile(r"[A-Za-z][a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|[a-z]+|[0-9]+")


def tokenize_code(text: str) -> list[str]:
    """Split identifiers (snake_case & camelCase) and prose into lowercase search tokens."""
    tokens: list[str] = []
    for raw in re.findall(r"[A-Za-z0-9_]+", text):
        parts = _IDENT_SPLIT_RE.findall(raw.replace("_", " "))
        for part in parts:
            lower = part.casefold()
            if len(lower) >= 2:
                tokens.append(lower)
        whole = raw.casefold()
        if "_" in whole and len(whole) >= 3:
            tokens.append(whole)
    return tokens


def _path_to_module_name(path: str) -> str:
    norm = path.replace("\\", "/")
    if norm.startswith("src/"):
        norm = norm[4:]
    if norm.endswith("/__init__.py"):
        norm = norm[:-12]
    elif norm.endswith(".py"):
        norm = norm[:-3]
    return norm.replace("/", ".").strip(".")


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _call_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return None


def _branch_complexity(node: ast.AST) -> int:
    count = 1
    for child in ast.walk(node):
        if isinstance(child, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp, ast.With, ast.AsyncWith)):
            count += 1
        elif isinstance(child, ast.BoolOp):
            count += max(0, len(child.values) - 1)
    return count


@dataclass(frozen=True, slots=True)
class SymbolInfo:
    """Extracted class, function, or method definition from AST inspection."""

    qualified_name: str
    kind: str  # class | function | async_function | method
    name: str
    signature: str
    docstring: str
    calls: tuple[str, ...]
    lineno: int
    end_lineno: int
    complexity: int
    path: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ModuleAnalysis:
    """AST summary for a single source file."""

    path: str
    module_name: str
    imports: tuple[str, ...]
    symbols: tuple[SymbolInfo, ...]
    complexity: int
    line_count: int
    syntax_error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "module_name": self.module_name,
            "imports": list(self.imports),
            "symbols": [s.as_dict() for s in self.symbols],
            "complexity": self.complexity,
            "line_count": self.line_count,
            "syntax_error": self.syntax_error,
        }


@dataclass(frozen=True, slots=True)
class CodeSearchHit:
    """Ranked semantic-lexical search hit across indexed repository files & symbols."""

    path: str
    symbol: str | None
    kind: str
    score: float
    snippet: str


@dataclass(frozen=True, slots=True)
class RevisionDiffSummary:
    """Structural AST comparison between old and new file revisions."""

    added_symbols: tuple[str, ...]
    removed_symbols: tuple[str, ...]
    modified_signatures: tuple[dict[str, str], ...]
    added_files: tuple[str, ...]
    removed_files: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ChangeImpactReport:
    """Direct + transitive blast radius for proposed file edits."""

    changed_paths: tuple[str, ...]
    changed_modules: tuple[str, ...]
    direct_symbols: tuple[str, ...]
    downstream_modules: tuple[str, ...]
    impacted_tests: tuple[str, ...]
    callers_impacted: tuple[str, ...]
    blast_radius_count: int


class PythonAstAnalyzer:
    """Parse Python source strings into typed symbol, import, call-graph, and complexity facts."""

    def analyze(self, path: str, source: str) -> ModuleAnalysis:
        norm_path = path.replace("\\", "/")
        module_name = _path_to_module_name(norm_path)
        line_count = len(source.splitlines())
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            return ModuleAnalysis(
                path=norm_path,
                module_name=module_name,
                imports=(),
                symbols=(),
                complexity=1,
                line_count=line_count,
                syntax_error=f"Line {exc.lineno}: {exc.msg}",
            )

        imports: list[str] = []
        seen_imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name not in seen_imports:
                        seen_imports.add(alias.name)
                        imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module not in seen_imports:
                    seen_imports.add(node.module)
                    imports.append(node.module)

        symbols: list[SymbolInfo] = []

        def _extract_calls(func_node: ast.AST) -> tuple[str, ...]:
            found: list[str] = []
            seen: set[str] = set()
            for child in ast.walk(func_node):
                if isinstance(child, ast.Call):
                    cname = _call_name(child.func)
                    if cname and cname not in seen:
                        seen.add(cname)
                        found.append(cname)
            return tuple(found)

        def _format_sig(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
            args = [a.arg for a in fn.args.posonlyargs + fn.args.args]
            if fn.args.vararg:
                args.append(f"*{fn.args.vararg.arg}")
            args.extend(a.arg for a in fn.args.kwonlyargs)
            if fn.args.kwarg:
                args.append(f"**{fn.args.kwarg.arg}")
            returns = getattr(fn, "returns", None)
            ret = f" -> {ast.unparse(returns)}" if returns is not None else ""
            return f"({', '.join(args)}){ret}"

        for item in tree.body:
            if isinstance(item, ast.ClassDef):
                doc = ast.get_docstring(item) or ""
                symbols.append(
                    SymbolInfo(
                        qualified_name=f"{module_name}.{item.name}",
                        kind="class",
                        name=item.name,
                        signature=f"class {item.name}",
                        docstring=doc[:500],
                        calls=(),
                        lineno=item.lineno,
                        end_lineno=getattr(item, "end_lineno", item.lineno),
                        complexity=_branch_complexity(item),
                        path=norm_path,
                    )
                )
                for sub in item.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        symbols.append(
                            SymbolInfo(
                                qualified_name=f"{module_name}.{item.name}.{sub.name}",
                                kind="method",
                                name=sub.name,
                                signature=_format_sig(sub),
                                docstring=(ast.get_docstring(sub) or "")[:500],
                                calls=_extract_calls(sub),
                                lineno=sub.lineno,
                                end_lineno=getattr(sub, "end_lineno", sub.lineno),
                                complexity=_branch_complexity(sub),
                                path=norm_path,
                            )
                        )
            elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                symbols.append(
                    SymbolInfo(
                        qualified_name=f"{module_name}.{item.name}",
                        kind="async_function" if isinstance(item, ast.AsyncFunctionDef) else "function",
                        name=item.name,
                        signature=_format_sig(item),
                        docstring=(ast.get_docstring(item) or "")[:500],
                        calls=_extract_calls(item),
                        lineno=item.lineno,
                        end_lineno=getattr(item, "end_lineno", item.lineno),
                        complexity=_branch_complexity(item),
                        path=norm_path,
                    )
                )

        total_complexity = sum(s.complexity for s in symbols) if symbols else _branch_complexity(tree)
        return ModuleAnalysis(
            path=norm_path,
            module_name=module_name,
            imports=tuple(imports),
            symbols=tuple(symbols),
            complexity=total_complexity,
            line_count=line_count,
        )


class CodebaseIndex:
    """In-memory AST + TF-IDF code intelligence graph for search, architecture, and impact analysis."""

    def __init__(self, files: Mapping[str, str] | None = None) -> None:
        self.analyzer = PythonAstAnalyzer()
        self.files: dict[str, str] = {}
        self.modules: dict[str, ModuleAnalysis] = {}
        self.module_to_path: dict[str, str] = {}
        self.dependency_graph: dict[str, set[str]] = defaultdict(set)
        self.reverse_dependencies: dict[str, set[str]] = defaultdict(set)
        self.call_graph: dict[str, set[str]] = defaultdict(set)
        self.reverse_callers: dict[str, set[str]] = defaultdict(set)
        self._documents: list[tuple[str, str | None, str, str, dict[str, float]]] = []
        self._idf: dict[str, float] = {}
        if files:
            self.index_files(files)

    @classmethod
    def from_directory(
        cls,
        root: Path,
        *,
        extensions: tuple[str, ...] = (".py", ".md"),
        max_files: int = 500,
    ) -> CodebaseIndex:
        collected: dict[str, str] = {}
        for ext in extensions:
            for file_path in sorted(root.rglob(f"*{ext}")):
                rel = file_path.relative_to(root).as_posix()
                if rel.startswith((".venv/", ".git/", "node_modules/", "__pycache__/")):
                    continue
                if len(collected) >= max_files:
                    break
                try:
                    collected[rel] = file_path.read_text(encoding="utf-8")
                except OSError:
                    continue
        return cls(collected)

    def index_files(self, files: Mapping[str, str]) -> None:
        self.files = {path.replace("\\", "/"): text for path, text in files.items()}
        self.modules.clear()
        self.module_to_path.clear()
        self.dependency_graph.clear()
        self.reverse_dependencies.clear()
        self.call_graph.clear()
        self.reverse_callers.clear()
        self._documents.clear()

        for path, text in self.files.items():
            if path.endswith(".py"):
                analysis = self.analyzer.analyze(path, text)
                self.modules[path] = analysis
                self.module_to_path[analysis.module_name] = path

        for analysis in self.modules.values():
            mod = analysis.module_name
            for imp in analysis.imports:
                if imp in self.module_to_path or any(
                    m.startswith(imp + ".") or imp.startswith(m + ".")
                    for m in self.module_to_path
                ):
                    self.dependency_graph[mod].add(imp)
                    self.reverse_dependencies[imp].add(mod)
            for sym in analysis.symbols:
                for call in sym.calls:
                    short_call = call.rsplit(".", 1)[-1]
                    self.call_graph[sym.qualified_name].add(short_call)
                    self.reverse_callers[short_call].add(sym.qualified_name)

        raw_docs: list[tuple[str, str | None, str, str, list[str]]] = []
        df: dict[str, int] = defaultdict(int)

        for path, text in self.files.items():
            mod_analysis = self.modules.get(path)
            if mod_analysis and mod_analysis.symbols:
                for sym in mod_analysis.symbols:
                    weighted = (
                        tokenize_code(sym.qualified_name) * 3
                        + tokenize_code(sym.signature) * 2
                        + tokenize_code(sym.docstring) * 2
                        + tokenize_code(" ".join(sym.calls))
                    )
                    raw_docs.append((
                        path,
                        sym.qualified_name,
                        sym.kind,
                        f"{sym.name}{sym.signature}: {sym.docstring or path}",
                        weighted,
                    ))
                    for tok in set(weighted):
                        df[tok] += 1
            else:
                tokens = tokenize_code(path) * 2 + tokenize_code(text[:4000])
                raw_docs.append((path, None, "file", text.strip().splitlines()[0][:200] if text.strip() else path, tokens))
                for tok in set(tokens):
                    df[tok] += 1

        total_docs = max(1, len(raw_docs))
        self._idf = {
            tok: math.log((total_docs + 1.0) / (freq + 1.0)) + 1.0
            for tok, freq in df.items()
        }
        for path, symbol, kind, snippet, tokens in raw_docs:
            counts: dict[str, int] = defaultdict(int)
            for tok in tokens:
                counts[tok] += 1
            vec: dict[str, float] = {}
            norm_sq = 0.0
            for tok, tf in counts.items():
                w = (1.0 + math.log(tf)) * self._idf.get(tok, 1.0)
                vec[tok] = w
                norm_sq += w * w
            norm = math.sqrt(norm_sq) or 1.0
            self._documents.append((path, symbol, kind, snippet, {k: v / norm for k, v in vec.items()}))

    def search(
        self,
        query: str,
        *,
        top_k: int = 8,
        path_prefix: str | None = None,
    ) -> list[CodeSearchHit]:
        q_tokens = tokenize_code(query)
        if not q_tokens or not self._documents:
            return []
        q_counts: dict[str, int] = defaultdict(int)
        for tok in q_tokens:
            q_counts[tok] += 1
        q_vec: dict[str, float] = {}
        norm_sq = 0.0
        for tok, tf in q_counts.items():
            w = (1.0 + math.log(tf)) * self._idf.get(tok, 1.0)
            q_vec[tok] = w
            norm_sq += w * w
        q_norm = math.sqrt(norm_sq) or 1.0
        q_unit = {k: v / q_norm for k, v in q_vec.items()}

        scored: list[CodeSearchHit] = []
        for path, symbol, kind, snippet, doc_vec in self._documents:
            if path_prefix and not path.startswith(path_prefix):
                continue
            dot = sum(weight * doc_vec.get(tok, 0.0) for tok, weight in q_unit.items())
            if dot > 0.0:
                scored.append(
                    CodeSearchHit(
                        path=path,
                        symbol=symbol,
                        kind=kind,
                        score=round(dot, 4),
                        snippet=snippet[:240],
                    )
                )
        scored.sort(key=lambda h: (-h.score, h.path, h.symbol or ""))
        return scored[: max(1, top_k)]

    def find_dependency_cycles(self) -> list[tuple[str, ...]]:
        """Detect simple directed module dependency cycles."""
        cycles: list[tuple[str, ...]] = []
        visited: set[str] = set()
        stack: list[str] = []
        on_stack: set[str] = set()

        def dfs(node: str) -> None:
            visited.add(node)
            stack.append(node)
            on_stack.add(node)
            for nxt in sorted(self.dependency_graph.get(node, ())):
                if nxt in on_stack:
                    idx = stack.index(nxt)
                    cycles.append(tuple(stack[idx:] + [nxt]))
                elif nxt not in visited and nxt in self.module_to_path:
                    dfs(nxt)
            stack.pop()
            on_stack.remove(node)

        for mod in sorted(self.module_to_path):
            if mod not in visited:
                dfs(mod)
        return cycles

    def architecture_map(self) -> dict[str, Any]:
        """Summarize module relationships, top dependency hubs, and complexity hotspots."""
        fan_in = {mod: len(self.reverse_dependencies.get(mod, ())) for mod in self.module_to_path}
        fan_out = {mod: len(self.dependency_graph.get(mod, ())) for mod in self.module_to_path}
        hubs = sorted(fan_in.items(), key=lambda item: (-item[1], item[0]))[:10]
        top_modules = sorted(
            self.modules.values(),
            key=lambda m: (-m.complexity, m.path),
        )[:10]
        hotspots = [
            {"path": m.path, "module": m.module_name, "complexity": m.complexity, "symbols": len(m.symbols)}
            for m in top_modules
        ]
        packages: dict[str, int] = defaultdict(int)
        for mod in self.module_to_path:
            pkg = mod.rsplit(".", 1)[0] if "." in mod else mod
            packages[pkg] += 1
        return {
            "total_files": len(self.files),
            "python_modules": len(self.modules),
            "symbol_count": sum(len(m.symbols) for m in self.modules.values()),
            "packages": dict(sorted(packages.items())),
            "top_hubs": [{"module": m, "dependents": deg, "imports": fan_out.get(m, 0)} for m, deg in hubs],
            "complexity_hotspots": hotspots,
            "dependency_cycles": [list(c) for c in self.find_dependency_cycles()],
        }

    def compare_revisions(
        self,
        new_files: Mapping[str, str],
    ) -> RevisionDiffSummary:
        """Compare indexed baseline files against candidate new files at AST symbol level."""
        old_syms: dict[str, SymbolInfo] = {}
        for mod in self.modules.values():
            for sym in mod.symbols:
                old_syms[sym.qualified_name] = sym

        new_index = CodebaseIndex(new_files)
        new_syms: dict[str, SymbolInfo] = {}
        for mod in new_index.modules.values():
            for sym in mod.symbols:
                new_syms[sym.qualified_name] = sym

        added_syms = tuple(sorted(set(new_syms) - set(old_syms)))
        removed_syms = tuple(sorted(set(old_syms) - set(new_syms)))
        modified: list[dict[str, str]] = []
        for qname in sorted(set(old_syms) & set(new_syms)):
            if old_syms[qname].signature != new_syms[qname].signature:
                modified.append({
                    "symbol": qname,
                    "before": old_syms[qname].signature,
                    "after": new_syms[qname].signature,
                })
        return RevisionDiffSummary(
            added_symbols=added_syms,
            removed_symbols=removed_syms,
            modified_signatures=tuple(modified),
            added_files=tuple(sorted(set(new_index.files) - set(self.files))),
            removed_files=tuple(sorted(set(self.files) - set(new_index.files))),
        )

    def analyze_change_impact(self, changed_paths: list[str] | tuple[str, ...]) -> ChangeImpactReport:
        """Compute direct symbols, transitive reverse module dependents, and affected tests."""
        norm_paths = tuple(sorted({p.replace("\\", "/") for p in changed_paths}))
        changed_modules: list[str] = []
        direct_symbols: list[str] = []
        callers: set[str] = set()

        for p in norm_paths:
            mod = self.modules.get(p)
            if mod is None:
                continue
            changed_modules.append(mod.module_name)
            for sym in mod.symbols:
                direct_symbols.append(sym.qualified_name)
                callers.update(self.reverse_callers.get(sym.name, ()))

        downstream: set[str] = set()
        queue: deque[str] = deque(changed_modules)
        seen = set(changed_modules)
        while queue:
            cur = queue.popleft()
            for dep in self.reverse_dependencies.get(cur, ()):
                if dep not in seen:
                    seen.add(dep)
                    downstream.add(dep)
                    queue.append(dep)

        impacted_tests = tuple(
            sorted(
                self.module_to_path[mod]
                for mod in (downstream | set(changed_modules))
                if mod in self.module_to_path and self.module_to_path[mod].startswith("tests/")
            )
        )
        return ChangeImpactReport(
            changed_paths=norm_paths,
            changed_modules=tuple(sorted(changed_modules)),
            direct_symbols=tuple(sorted(direct_symbols)),
            downstream_modules=tuple(sorted(downstream)),
            impacted_tests=impacted_tests,
            callers_impacted=tuple(sorted(callers)),
            blast_radius_count=len(downstream) + len(impacted_tests),
        )
