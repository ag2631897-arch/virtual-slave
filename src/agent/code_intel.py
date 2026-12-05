"""Stdlib AST code outlining and algorithmic / backend quality static analysis."""

from __future__ import annotations

import ast
import fnmatch
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from agent.paths import check_path

if TYPE_CHECKING:
    from agent.context import ToolContext

SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".venv",
        "venv",
        "dist",
        "build",
        ".tox",
        ".next",
        "target",
        ".agent",
    }
)

_CODE_EXTS: frozenset[str] = frozenset(
    {
        ".py",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".go",
        ".rs",
        ".java",
        ".c",
        ".cc",
        ".cpp",
        ".h",
        ".hpp",
        ".cs",
        ".rb",
    }
)

_GENERIC_SYMBOL_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "class",
        re.compile(
            r"^\s*(?:export\s+)?(?:abstract\s+)?"
            r"(?:class|interface|struct|enum|trait)\s+([A-Za-z_]\w*)"
        ),
    ),
    (
        "fn",
        re.compile(
            r"^\s*(?:export\s+)?(?:default\s+)?(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?"
            r"(?:function|func|fn|def)\s+(?:\([^)]*\)\s+)?([A-Za-z_]\w*)\s*\([^)]*\)"
        ),
    ),
    (
        "fn",
        re.compile(
            r"^\s*(?:export\s+)?(?:const|let)\s+([A-Za-z_]\w*)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>"
        ),
    ),
)

_MEMO_DECORATORS: frozenset[str] = frozenset({"cache", "lru_cache", "cached_property"})
_HTTP_CALLS: frozenset[str] = frozenset(
    {"get", "post", "put", "patch", "delete", "head", "request", "urlopen"}
)
_HTTP_OWNER_HINTS: tuple[str, ...] = ("requests", "httpx", "http", "session", "client", "urllib")
_SQL_KEYWORDS_RE = re.compile(
    r"(?i)\b(?:SELECT|INSERT\s+INTO|UPDATE|DELETE\s+FROM|DROP\s+TABLE)\b"
)
_LIST_LINEAR_METHODS: frozenset[str] = frozenset({"index", "remove", "count"})


@dataclass(frozen=True)
class Finding:
    """One actionable static analysis finding."""

    severity: str  # "error" | "warn" | "perf"
    line: int
    category: str
    message: str

    def format(self, path_label: str = "") -> str:
        prefix = f"{path_label}:" if path_label else "L"
        return f"[{self.severity}/{self.category}] {prefix}{self.line}: {self.message}"


def should_skip_dir(name: str) -> bool:
    """True for generated, VCS, cache or environment directories."""
    return name in SKIP_DIRS or name.endswith(".egg-info")


def _format_args(args: ast.arguments) -> str:
    parts: list[str] = []
    posonly = list(args.posonlyargs)
    regular = list(args.args)
    all_pos = posonly + regular
    defaults = [None] * (len(all_pos) - len(args.defaults)) + list(args.defaults)
    for idx, (arg, default) in enumerate(zip(all_pos, defaults, strict=True)):
        piece = arg.arg
        if arg.annotation is not None:
            piece += f": {ast.unparse(arg.annotation)}"
        if default is not None:
            piece += "=..."
        parts.append(piece)
        if posonly and idx == len(posonly) - 1:
            parts.append("/")
    if args.vararg is not None:
        v = f"*{args.vararg.arg}"
        if args.vararg.annotation is not None:
            v += f": {ast.unparse(args.vararg.annotation)}"
        parts.append(v)
    elif args.kwonlyargs:
        parts.append("*")
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        piece = arg.arg
        if arg.annotation is not None:
            piece += f": {ast.unparse(arg.annotation)}"
        if default is not None:
            piece += "=..."
        parts.append(piece)
    if args.kwarg is not None:
        k = f"**{args.kwarg.arg}"
        if args.kwarg.annotation is not None:
            k += f": {ast.unparse(args.kwarg.annotation)}"
        parts.append(k)
    return ", ".join(parts)


def _format_func_sig(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    end = getattr(node, "end_lineno", node.lineno)
    decs = [ast.unparse(d) for d in node.decorator_list]
    dec_prefix = f"[@{', @'.join(decs)}] " if decs else ""
    args_str = _format_args(node.args)
    return f"{dec_prefix}{prefix} {node.name}({args_str}){ret}  (L{node.lineno}-L{end})"


def outline_python_source(source: str, label: str) -> str:
    """Return a compact AST symbol map of a Python source file."""
    lines_count = len(source.splitlines())
    try:
        tree = ast.parse(source, filename=label)
    except SyntaxError as exc:
        return f"{label} ({lines_count} lines) [syntax error L{exc.lineno}: {exc.msg}]"

    imports: list[str] = []
    symbols: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = "." * node.level + (node.module or "")
            imports.append(mod)
        elif isinstance(node, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            base_str = f"({bases})" if bases else ""
            end = getattr(node, "end_lineno", node.lineno)
            symbols.append(f"  class {node.name}{base_str}  (L{node.lineno}-L{end})")
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols.append(f"    {_format_func_sig(item)}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.append(f"  {_format_func_sig(node)}")

    header = f"{label} ({lines_count} lines)"
    out = [header]
    if imports:
        unique_imports = list(dict.fromkeys(imports))
        shown = ", ".join(unique_imports[:12])
        if len(unique_imports) > 12:
            shown += f", +{len(unique_imports) - 12} more"
        out.append(f"  imports: {shown}")
    if symbols:
        out.extend(symbols)
    else:
        out.append("  (no top-level classes or functions)")
    return "\n".join(out)


def outline_generic_source(source: str, label: str) -> str:
    """Return a lightweight regex symbol outline for non-Python source files."""
    lines = source.splitlines()
    found: list[str] = []
    for lineno, line in enumerate(lines, start=1):
        for kind, regex in _GENERIC_SYMBOL_RES:
            match = regex.match(line)
            if match:
                sig = line.strip()[:100]
                found.append(f"  L{lineno} [{kind}] {sig}")
                break
    out = [f"{label} ({len(lines)} lines)"]
    if found:
        out.extend(found[:60])
        if len(found) > 60:
            out.append(f"  ... (+{len(found) - 60} more symbols)")
    else:
        out.append("  (no top-level symbols detected)")
    return "\n".join(out)


def outline_file(path: Path, label: str) -> str:
    """Outline one source file using AST for Python and regex for other code languages."""
    raw = path.read_bytes()
    if b"\x00" in raw[:8192]:
        return f"{label} [binary file skipped]"
    text = raw.decode("utf-8", errors="replace")
    if path.suffix.lower() == ".py":
        return outline_python_source(text, label)
    return outline_generic_source(text, label)


def collect_code_files(
    target: Path,
    ctx: ToolContext,
    *,
    glob: str | None = None,
    max_files: int = 40,
    python_only: bool = False,
) -> tuple[list[Path], bool]:
    """Collect allowed code files under target, respecting protected paths and skip dirs."""
    if target.is_file():
        return ([target], False)
    collected: list[Path] = []
    truncated = False
    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not should_skip_dir(d)
            and check_path((Path(dirpath) / d).resolve(), ctx.config) is None
        )
        for fname in sorted(filenames):
            candidate = Path(dirpath) / fname
            resolved = candidate.resolve()
            if check_path(resolved, ctx.config) is not None:
                continue
            ext = candidate.suffix.lower()
            if python_only and ext != ".py":
                continue
            if not python_only and glob is None and ext not in _CODE_EXTS:
                continue
            if glob is not None:
                rel_str = candidate.relative_to(target).as_posix()
                if not (fnmatch.fnmatch(fname, glob) or fnmatch.fnmatch(rel_str, glob)):
                    continue
            if len(collected) >= max_files:
                truncated = True
                break
            collected.append(candidate)
        if truncated:
            break
    return collected, truncated


def _cyclomatic_complexity(node: ast.AST) -> int:
    """Compute McCabe cyclomatic complexity for a single function body (excluding nested defs)."""
    score = 1
    stack = list(ast.iter_child_nodes(node))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(
            cur,
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.ExceptHandler,
                ast.With,
                ast.AsyncWith,
                ast.IfExp,
                ast.comprehension,
            ),
        ):
            score += 1
        elif isinstance(cur, ast.BoolOp):
            score += max(0, len(cur.values) - 1)
        elif isinstance(cur, ast.Match):
            score += max(0, len(cur.cases) - 1)
        stack.extend(ast.iter_child_nodes(cur))
    return score


def _decorator_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    names: set[str] = set()
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, ast.Attribute):
            names.add(target.attr)
    return names


def _call_name(call: ast.Call) -> tuple[str, str]:
    """Return (owner_or_empty, func_name) for a Call node."""
    func = call.func
    if isinstance(func, ast.Name):
        return ("", func.id)
    if isinstance(func, ast.Attribute):
        owner = ast.unparse(func.value) if isinstance(func.value, (ast.Name, ast.Attribute)) else ""
        return (owner, func.attr)
    return ("", "")


def _infer_collection_types(fn_node: ast.AST) -> dict[str, str]:
    """Best-effort local variable type inference (list/set/dict/str) inside one function."""
    inferred: dict[str, str] = {}
    if isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for arg in [*fn_node.args.posonlyargs, *fn_node.args.args, *fn_node.args.kwonlyargs]:
            if arg.annotation is not None:
                ann = ast.unparse(arg.annotation).lower()
                if ann.startswith(("list", "sequence", "tuple")):
                    inferred[arg.arg] = "list"
                elif ann.startswith(("set", "frozenset")):
                    inferred[arg.arg] = "set"
                elif ann.startswith(("dict", "mapping")):
                    inferred[arg.arg] = "dict"
                elif ann == "str":
                    inferred[arg.arg] = "str"
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(
            node.targets[0], ast.Name
        ):
            name = node.targets[0].id
            val = node.value
            if isinstance(val, (ast.List, ast.ListComp)):
                inferred[name] = "list"
            elif isinstance(val, (ast.Set, ast.SetComp)):
                inferred[name] = "set"
            elif isinstance(val, (ast.Dict, ast.DictComp)):
                inferred[name] = "dict"
            elif isinstance(val, ast.Constant) and isinstance(val.value, str):
                inferred[name] = "str"
            elif isinstance(val, ast.Call) and isinstance(val.func, ast.Name):
                if val.func.id in ("list", "set", "dict", "str", "deque"):
                    inferred[name] = val.func.id
    return inferred


def _analyze_function(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    findings: list[Finding],
) -> tuple[str, int, int, int]:
    """Analyze one Python function; return (name, lineno, max_loop_depth, cyclomatic_complexity)."""
    end = getattr(fn, "end_lineno", fn.lineno)
    length = end - fn.lineno + 1
    cc = _cyclomatic_complexity(fn)
    inferred = _infer_collection_types(fn)

    # 1. Mutable default arguments
    all_defaults = list(fn.args.defaults) + [d for d in fn.args.kw_defaults if d is not None]
    for default in all_defaults:
        if isinstance(default, (ast.List, ast.Dict, ast.Set)):
            findings.append(
                Finding(
                    "warn",
                    fn.lineno,
                    "correctness",
                    f"{fn.name}(): mutable default argument; use None and initialize inside body.",
                )
            )
            break

    # 2. Complexity / maintainability thresholds
    if cc > 12:
        findings.append(
            Finding(
                "warn",
                fn.lineno,
                "maintainability",
                f"{fn.name}(): high cyclomatic complexity ({cc}); split into smaller pure helpers.",
            )
        )
    if length > 80:
        findings.append(
            Finding(
                "warn",
                fn.lineno,
                "maintainability",
                f"{fn.name}(): {length} lines long; consider extracting focused helpers.",
            )
        )

    # 3. Walk statements tracking loop depth, recursion count, and in-loop hot patterns
    max_depth = 0
    deepest_line = fn.lineno
    self_calls = 0
    seen_loop_patterns: set[tuple[int, str]] = set()

    def record_once(line: int, category: str, msg: str, severity: str = "perf") -> None:
        key = (line, msg)
        if key not in seen_loop_patterns:
            seen_loop_patterns.add(key)
            findings.append(Finding(severity, line, category, msg))

    def _loop_local_assigns(loop_node: ast.AST) -> set[str]:
        names: set[str] = set()
        for stmt in getattr(loop_node, "body", ()):
            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        names.add(tgt.id)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                names.add(stmt.target.id)
        return names

    def walk(node: ast.AST, loop_depth: int, loop_locals: frozenset[str] = frozenset()) -> None:
        nonlocal max_depth, deepest_line, self_calls
        nested_scope = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        if node is not fn and isinstance(node, nested_scope):
            return

        next_depth = loop_depth
        next_locals = loop_locals
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            next_depth = loop_depth + 1
            next_locals = loop_locals | frozenset(_loop_local_assigns(node))
            if next_depth > max_depth:
                max_depth = next_depth
                deepest_line = getattr(node, "lineno", fn.lineno)

        if isinstance(node, ast.ExceptHandler):
            if node.type is None:
                record_once(
                    node.lineno,
                    "reliability",
                    "Bare 'except:' catches SystemExit/KeyboardInterrupt; catch specific errors.",
                    severity="warn",
                )
            elif len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                record_once(
                    node.lineno,
                    "reliability",
                    "Silent 'except ...: pass' hides failures; log, handle, or narrow it.",
                    severity="warn",
                )

        if isinstance(node, ast.Compare) and next_depth >= 1:
            for op, comp in zip(node.ops, node.comparators, strict=True):
                if isinstance(op, (ast.In, ast.NotIn)):
                    is_list = isinstance(comp, (ast.List, ast.ListComp)) or (
                        isinstance(comp, ast.Name) and inferred.get(comp.id) == "list"
                    )
                    if is_list:
                        record_once(
                            node.lineno,
                            "complexity",
                            "Linear 'in list' lookup in loop (O(n^2) risk); "
                            "pre-index into a set/dict for O(1).",
                        )

        if isinstance(node, ast.AugAssign) and next_depth >= 1 and isinstance(node.op, ast.Add):
            if isinstance(node.target, ast.Name) and node.target.id not in next_locals:
                kind = inferred.get(node.target.id)
                if kind == "str" or (
                    isinstance(node.value, (ast.JoinedStr, ast.Constant))
                    and (isinstance(node.value, ast.JoinedStr) or isinstance(node.value.value, str))
                ):
                    record_once(
                        node.lineno,
                        "complexity",
                        f"Repeated string '+=' on '{node.target.id}' in loop (O(n^2)); "
                        "collect parts and ''.join().",
                    )

        if isinstance(node, ast.Call):
            owner, cname = _call_name(node)
            owner_low = owner.lower()
            is_http_owner = any(hint in owner_low for hint in _HTTP_OWNER_HINTS)
            if cname == fn.name and (owner in ("", "self", "cls")):
                self_calls += 1

            # Missing timeout on HTTP calls
            if cname in _HTTP_CALLS and (is_http_owner or cname == "urlopen"):
                if not any(kw.arg == "timeout" for kw in node.keywords):
                    record_once(
                        node.lineno,
                        "reliability",
                        f"{cname}() called without explicit timeout=; always bound network I/O.",
                        severity="warn",
                    )

            # SQL string interpolation check
            if cname in ("execute", "executemany") and node.args:
                first_arg = node.args[0]
                is_concat = isinstance(first_arg, ast.BinOp) and isinstance(
                    first_arg.op, (ast.Mod, ast.Add)
                )
                if isinstance(first_arg, ast.JoinedStr) or is_concat:
                    sql_text = ast.unparse(first_arg)
                    if _SQL_KEYWORDS_RE.search(sql_text):
                        record_once(
                            node.lineno,
                            "security",
                            "Dynamic SQL string interpolation in execute(); "
                            "use parameterized queries.",
                            severity="error",
                        )

            if next_depth >= 1:
                if cname == "pop" and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and arg0.value == 0:
                        if not owner or inferred.get(owner) != "deque":
                            record_once(
                                node.lineno,
                                "complexity",
                                "list.pop(0) in loop is O(n) -> O(n^2); "
                                "use collections.deque.popleft() for O(1).",
                            )
                elif cname == "insert" and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and arg0.value == 0:
                        record_once(
                            node.lineno,
                            "complexity",
                            "list.insert(0, ...) in loop is O(n) -> O(n^2); "
                            "use collections.deque.appendleft() or reverse.",
                        )
                elif cname in _LIST_LINEAR_METHODS and owner and inferred.get(owner) == "list":
                    record_once(
                        node.lineno,
                        "complexity",
                        f"list.{cname}() in loop is O(n) -> O(n^2); "
                        "use dict/set/Counter indexing.",
                    )
                elif cname == "compile" and owner == "re":
                    record_once(
                        node.lineno,
                        "complexity",
                        "re.compile() inside loop; hoist compiled regex to module/function scope.",
                    )
                elif cname == "sorted" and next_depth >= 1:
                    record_once(
                        node.lineno,
                        "complexity",
                        "sorted() inside loop (O(n^2 log n) risk); "
                        "sort once outside loop or maintain a heapq.",
                    )
                elif cname in ("execute", "urlopen") or (
                    cname in ("get", "post") and is_http_owner
                ):
                    record_once(
                        node.lineno,
                        "backend",
                        f"Possible N+1 I/O pattern: {cname}() inside loop; "
                        "consider batching or bulk fetch.",
                        severity="warn",
                    )

        for child in ast.iter_child_nodes(node):
            walk(child, next_depth, next_locals)

    walk(fn, 0)

    if max_depth >= 3:
        findings.append(
            Finding(
                "perf",
                deepest_line,
                "complexity",
                f"{fn.name}(): loop nesting depth {max_depth} (O(n^{max_depth}) risk); "
                "consider hash indexing, prefix sums, sorting + two pointers, or DP.",
            )
        )
    elif max_depth == 2:
        findings.append(
            Finding(
                "perf",
                deepest_line,
                "complexity",
                f"{fn.name}(): nested loop depth 2 (O(n^2) risk); verify if hash map, "
                "sliding window, binary search, or monotonic queue achieves O(n) or O(n log n).",
            )
        )

    if self_calls >= 2 and not (_decorator_names(fn) & _MEMO_DECORATORS):
        findings.append(
            Finding(
                "perf",
                fn.lineno,
                "complexity",
                f"{fn.name}(): branching recursion ({self_calls} self-calls) without memoization "
                "(O(2^n) risk); consider @functools.lru_cache / @cache or bottom-up DP.",
            )
        )

    return (fn.name, fn.lineno, max_depth, cc)


def analyze_python_source(source: str, label: str) -> tuple[list[Finding], list[str]]:
    """Run AST syntax, complexity and backend quality checks on Python source text."""
    findings: list[Finding] = []
    metrics: list[str] = []
    try:
        tree = ast.parse(source, filename=label)
        compile(tree, label, "exec")
    except SyntaxError as exc:
        lineno = exc.lineno or 1
        findings.append(Finding("error", lineno, "syntax", f"SyntaxError: {exc.msg}"))
        return findings, metrics

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name, lineno, depth, cc = _analyze_function(node, findings)
            if depth >= 2 or cc >= 8:
                metrics.append(f"{name}@L{lineno} (loop_depth={depth}, cc={cc})")

    findings.sort(key=lambda f: ({"error": 0, "perf": 1, "warn": 2}.get(f.severity, 3), f.line))
    return findings, metrics


def quick_python_feedback(path: Path, source: str) -> str:
    """Compact one-line syntax and algorithmic feedback appended after editing a .py file."""
    if path.suffix.lower() != ".py":
        return ""
    findings, _ = analyze_python_source(source, path.name)
    errors = [f for f in findings if f.severity == "error"]
    if errors:
        first = errors[0]
        return f" [CHECK FAILED L{first.line}: {first.message}]"
    perfs = [f for f in findings if f.severity == "perf"]
    if perfs:
        shown = "; ".join(f"L{f.line} {f.message}" for f in perfs[:2])
        extra = f" (+{len(perfs) - 2} more)" if len(perfs) > 2 else ""
        return f" [syntax: ok | perf hint: {shown}{extra}]"
    return " [syntax: ok | complexity: clean]"


def analyze_path(
    target: Path,
    ctx: ToolContext,
    *,
    glob: str | None = None,
    max_files: int = 30,
) -> str:
    """Analyze one file or a directory of Python files and return a compact engineering report."""
    files, truncated = collect_code_files(
        target, ctx, glob=glob, max_files=max_files, python_only=target.is_dir()
    )
    if not files:
        return f"No analyzable source files found under {ctx.display(target)}."

    total_findings: list[str] = []
    hotspots: list[str] = []
    error_count = 0
    perf_count = 0
    warn_count = 0

    for file_path in files:
        label = ctx.display(file_path.resolve())
        try:
            raw = file_path.read_bytes()
        except OSError as exc:
            total_findings.append(f"[error/io] {label}: {exc}")
            error_count += 1
            continue
        if b"\x00" in raw[:8192]:
            continue
        text = raw.decode("utf-8", errors="replace")
        if file_path.suffix.lower() != ".py":
            total_findings.append(
                f"[info] {label}: deep AST complexity check supports Python; "
                "use run_shell with the language's linter/compiler for static checks."
            )
            continue
        findings, metrics = analyze_python_source(text, label)
        for item in findings:
            total_findings.append(item.format(label))
            if item.severity == "error":
                error_count += 1
            elif item.severity == "perf":
                perf_count += 1
            else:
                warn_count += 1
        for metric in metrics:
            hotspots.append(f"{label}: {metric}")

    header = (
        f"Analyzed {len(files)} file(s): "
        f"{error_count} error(s), {perf_count} complexity/perf finding(s), {warn_count} warning(s)."
    )
    lines = [header]
    if truncated:
        lines.append(f"(Stopped at max_files={max_files}; pass a narrower path or glob for more.)")
    if total_findings:
        lines.append("Findings:")
        lines.extend(f"  {item}" for item in total_findings[:80])
        if len(total_findings) > 80:
            lines.append(f"  ... (+{len(total_findings) - 80} more findings)")
    else:
        lines.append(
            "All checks clean: syntax valid, no complexity or backend anti-patterns found."
        )
    if hotspots:
        lines.append("Hotspots: " + ", ".join(hotspots[:12]))
    return "\n".join(lines)
