"""Compare full-source mypy diagnostics and suppression sites in one environment."""

import argparse
import ast
import copy
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import tokenize
from collections import Counter
from pathlib import Path
from typing import Any

SOURCE_ROOT = Path("src/structax")

MYPY_FLAGS = (
    "--no-incremental",
    "--cache-dir",
    os.devnull,
    "--check-untyped-defs",
    "--output",
    "json",
)

REQUIRED_FIELDS = ("file", "code", "message", "severity")
VALID_SEVERITIES = frozenset({"error", "warning", "note"})

IGNORE_COMMENT_RE = re.compile(r"#\s*(type|pyright):\s*ignore(?:\s*\[([^\]]*)\])?(?![\w-])")
MYPY_PRAGMA_RE = re.compile(r"#\s*mypy:\s*([^\n#]+)")
PYRIGHT_PRAGMA_RE = re.compile(r"#\s*pyright:\s*([^\n#]+)")

TRY_STMTS: tuple[type[ast.AST], ...] = (
    (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
)

COMPOUND_STMTS: tuple[type[ast.AST], ...] = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    *TRY_STMTS,
    ast.Match,
)

TYPING_MODULES = frozenset({"typing", "typing_extensions"})


def mypy_command(config_file: Path, python_executable: str = sys.executable) -> list[str]:
    """Build the pinned, config-isolated mypy command used on both base and head."""
    return [
        python_executable,
        "-m",
        "mypy",
        "--config-file",
        str(config_file),
        *MYPY_FLAGS,
        SOURCE_ROOT.as_posix(),
    ]


def _validate_item(item: object, index: int) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError(f"mypy JSON record {index} must be a JSON object")
    missing = [field for field in REQUIRED_FIELDS if field not in item]
    if missing:
        raise ValueError(f"mypy JSON record {index} missing required fields: {', '.join(missing)}")
    if not isinstance(item["file"], str) or not item["file"]:
        raise ValueError(f"mypy JSON record {index} has invalid 'file' field")
    if item["code"] is not None and not isinstance(item["code"], str):
        raise ValueError(f"mypy JSON record {index} has invalid 'code' field")
    if not isinstance(item["message"], str):
        raise ValueError(f"mypy JSON record {index} has invalid 'message' field")
    if not isinstance(item["severity"], str) or item["severity"] not in VALID_SEVERITIES:
        raise ValueError(f"mypy JSON record {index} has invalid 'severity' field")
    return item


def parse_mypy_output(output: str) -> list[dict[str, Any]]:
    """Parse line-delimited mypy JSON, skipping blank lines and failing closed on malformed data."""
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(output.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed mypy JSON on line {lineno}: {exc}") from exc
        records.append(_validate_item(raw, lineno))
    return records


def errors(report: list[dict[str, Any]]) -> Counter[tuple[str, str | None, str]]:
    """Keep multiplicity and messages. Moving the same line within a file is harmless."""
    validated = [_validate_item(item, index) for index, item in enumerate(report, start=1)]
    return Counter(
        (item["file"], item["code"], item["message"])
        for item in validated
        if item["severity"] == "error"
    )


def validate_mypy_run(
    returncode: int,
    stdout: str,
    stderr: str = "",
    *,
    label: str = "mypy",
) -> Counter[tuple[str, str | None, str]]:
    """Validate mypy exit status and JSON output fail-closed."""
    detail = f": {stderr.strip()}" if stderr.strip() else ""
    if returncode not in (0, 1):
        raise RuntimeError(f"mypy failed to check {label} (exit {returncode}){detail}")
    report = parse_mypy_output(stdout)
    result = errors(report)
    expected = int(bool(result))
    if returncode != expected:
        raise RuntimeError(
            f"mypy exit code {returncode} disagrees with {result.total()} parsed error(s) "
            f"for {label}{detail}"
        )
    return result


def run_mypy(
    root: Path,
    target: Path,
    *,
    command: list[str] | None = None,
) -> Counter[tuple[str, str | None, str]]:
    """Run pinned mypy in `root`, persist raw JSON output to `target`, and return error multiset."""
    root = Path(root)
    if not (root / SOURCE_ROOT / "__init__.py").is_file():
        raise ValueError(f"Missing Structax source in {root}")
    if command is not None:
        run = subprocess.run(
            list(command), cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            config_file = Path(tmpdir) / "mypy.ini"
            config_file.write_text("[mypy]\n", encoding="utf-8")
            run = subprocess.run(
                mypy_command(config_file),
                cwd=root,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
    target.write_text(run.stdout, encoding="utf-8")
    return validate_mypy_run(run.returncode, run.stdout, run.stderr, label=str(root))


def _node_span(node: ast.AST) -> tuple[int, int]:
    start = getattr(node, "lineno", 0)
    decorators = getattr(node, "decorator_list", ())
    if decorators:
        start = min(start, *(d.lineno for d in decorators))
    end = getattr(node, "end_lineno", start) or start
    return start, end


def _header_text(node: ast.AST) -> str:
    """Normalize a compound statement header without embedding its body."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        stub = copy.copy(node)
        stub.decorator_list = []
        stub.body = [ast.Pass()]
        lines = ast.unparse(stub).splitlines()
        return "\n".join(lines[:-1]) if len(lines) > 1 else lines[0]
    if isinstance(node, ast.If):
        return f"if {ast.unparse(node.test)}:"
    if isinstance(node, ast.For):
        return f"for {ast.unparse(node.target)} in {ast.unparse(node.iter)}:"
    if isinstance(node, ast.AsyncFor):
        return f"async for {ast.unparse(node.target)} in {ast.unparse(node.iter)}:"
    if isinstance(node, ast.While):
        return f"while {ast.unparse(node.test)}:"
    if isinstance(node, ast.With):
        return f"with {', '.join(ast.unparse(item) for item in node.items)}:"
    if isinstance(node, ast.AsyncWith):
        return f"async with {', '.join(ast.unparse(item) for item in node.items)}:"
    if isinstance(node, TRY_STMTS):
        return "try:"
    if isinstance(node, ast.ExceptHandler):
        if node.type is None:
            return "except:"
        target = f" as {node.name}" if node.name else ""
        return f"except {ast.unparse(node.type)}{target}:"
    if isinstance(node, ast.Match):
        return f"match {ast.unparse(node.subject)}:"
    if isinstance(node, ast.match_case):
        guard = f" if {ast.unparse(node.guard)}" if node.guard else ""
        return f"case {ast.unparse(node.pattern)}{guard}:"
    return ast.unparse(node)


def _line_clause_keyword(source_lines: list[str], lineno: int, keyword: str) -> bool:
    if 1 <= lineno <= len(source_lines):
        code = source_lines[lineno - 1].split("#", 1)[0].strip()
        return code == f"{keyword}:"
    return False


def _find_in_stmts(
    stmts: list[ast.stmt],
    lineno: int,
    scope: tuple[str, ...],
    source_lines: list[str],
) -> tuple[str, str] | None:
    matching = [stmt for stmt in stmts if _node_span(stmt)[0] <= lineno <= _node_span(stmt)[1]]
    if not matching:
        return None
    if not any(isinstance(stmt, COMPOUND_STMTS) for stmt in matching):
        decl = ".".join(scope) if scope else "<module>"
        return decl, "; ".join(ast.unparse(stmt) for stmt in matching)
    for stmt in matching:
        if isinstance(stmt, COMPOUND_STMTS):
            return _find_in_compound(stmt, lineno, scope, source_lines)
    return None


def _find_in_compound(
    node: ast.stmt,
    lineno: int,
    scope: tuple[str, ...],
    source_lines: list[str],
) -> tuple[str, str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        inner_scope = (*scope, node.name)
        decl = ".".join(inner_scope)
        for dec in node.decorator_list:
            dec_start, dec_end = _node_span(dec)
            if dec_start <= lineno <= dec_end:
                return decl, "@" + ast.unparse(dec)
        if node.lineno == node.end_lineno == lineno:
            body_text = "; ".join(ast.unparse(stmt) for stmt in node.body)
            return decl, f"{_header_text(node)} {body_text}"
        found = _find_in_stmts(node.body, lineno, inner_scope, source_lines)
        if found is not None:
            return found
        if node.body and lineno < _node_span(node.body[0])[0]:
            return decl, _header_text(node)
        return decl, "<standalone>"

    decl = ".".join(scope) if scope else "<module>"
    if isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While)):
        found = _find_in_stmts(node.body, lineno, scope, source_lines)
        if found is not None:
            return found
        found = _find_in_stmts(node.orelse, lineno, scope, source_lines)
        if found is not None:
            return found
        if node.body and lineno < _node_span(node.body[0])[0]:
            return decl, _header_text(node)
        if node.orelse and _line_clause_keyword(source_lines, lineno, "else"):
            return decl, "else:"
        return decl, "<standalone>"

    if isinstance(node, (ast.With, ast.AsyncWith)):
        found = _find_in_stmts(node.body, lineno, scope, source_lines)
        if found is not None:
            return found
        if node.body and lineno < _node_span(node.body[0])[0]:
            return decl, _header_text(node)
        return decl, "<standalone>"

    if isinstance(node, TRY_STMTS):
        found = _find_in_stmts(node.body, lineno, scope, source_lines)
        if found is not None:
            return found
        for handler in node.handlers:
            h_start, h_end = _node_span(handler)
            if h_start <= lineno <= h_end:
                found = _find_in_stmts(handler.body, lineno, scope, source_lines)
                if found is not None:
                    return found
                if handler.body and lineno < _node_span(handler.body[0])[0]:
                    return decl, _header_text(handler)
                return decl, "<standalone>"
        found = _find_in_stmts(node.orelse, lineno, scope, source_lines)
        if found is not None:
            return found
        found = _find_in_stmts(node.finalbody, lineno, scope, source_lines)
        if found is not None:
            return found
        if node.body and lineno < _node_span(node.body[0])[0]:
            return decl, _header_text(node)
        if node.orelse and _line_clause_keyword(source_lines, lineno, "else"):
            return decl, "else:"
        if node.finalbody and _line_clause_keyword(source_lines, lineno, "finally"):
            return decl, "finally:"
        return decl, "<standalone>"

    if isinstance(node, ast.Match):
        for case in node.cases:
            c_start = case.pattern.lineno
            c_end = max(
                case.pattern.end_lineno or c_start,
                case.body[-1].end_lineno if case.body else c_start,
            )
            if c_start <= lineno <= c_end:
                found = _find_in_stmts(case.body, lineno, scope, source_lines)
                if found is not None:
                    return found
                if case.body and lineno < _node_span(case.body[0])[0]:
                    return decl, _header_text(case)
                return decl, "<standalone>"
        if node.cases and lineno < node.cases[0].pattern.lineno:
            return decl, _header_text(node)
        return decl, "<standalone>"

    return decl, ast.unparse(node)


def _site_for_line(tree: ast.Module, lineno: int, source_lines: list[str]) -> tuple[str, str]:
    found = _find_in_stmts(tree.body, lineno, (), source_lines)
    if found is not None:
        return found
    return "<module>", "<standalone>"


def _comment_suppression_kinds(comment: str) -> list[str]:
    """Extract normalized suppression kinds from a Python COMMENT token."""
    kinds: list[str] = []
    for match in IGNORE_COMMENT_RE.finditer(comment):
        tool, codes = match.group(1), match.group(2)
        if codes is None:
            kinds.append(f"{tool}:ignore")
        else:
            normalized = ",".join(sorted(c.strip() for c in codes.split(",") if c.strip()))
            kinds.append(f"{tool}:ignore[{normalized}]")

    for match in MYPY_PRAGMA_RE.finditer(comment):
        for raw_opt in match.group(1).split(","):
            opt = raw_opt.strip()
            if not opt:
                continue
            key, sep, val = opt.partition("=")
            norm_key = key.strip().lower().replace("-", "_")
            norm_val = val.strip().lower().strip("\"'") if sep else ""
            if (
                (norm_key == "ignore_errors" and norm_val not in {"false", "0"})
                or norm_key == "disable_error_code"
                or (norm_key == "check_untyped_defs" and norm_val in {"false", "0"})
                or (norm_key == "follow_imports" and norm_val in {"silent", "skip"})
            ):
                normalized_opt = f"{norm_key}={norm_val}" if sep else norm_key
                kinds.append(f"mypy:{normalized_opt}")

    for match in PYRIGHT_PRAGMA_RE.finditer(comment):
        body = match.group(1).strip()
        if re.match(r"^ignore(?:\s*\[|$|\s)", body):
            continue
        for raw_opt in body.split(","):
            opt = raw_opt.strip()
            if not opt:
                continue
            key, sep, val = opt.partition("=")
            norm_key = key.strip()
            norm_val = val.strip().lower().strip("\"'") if sep else ""
            if (norm_key.startswith("report") and norm_val in {"false", "none"}) or (
                not sep and norm_key.lower() in {"basic", "off"}
            ):
                normalized_opt = f"{norm_key}={norm_val}" if sep else norm_key.lower()
                kinds.append(f"pyright:{normalized_opt}")

    return kinds


def _extract_cast_args(node: ast.Call) -> tuple[ast.expr, ast.expr] | None:
    if len(node.args) == 2 and not node.keywords:
        return node.args[0], node.args[1]
    if len(node.args) + len(node.keywords) != 2:
        return None
    if any(kw.arg is None for kw in node.keywords):
        return None
    bound: dict[str, ast.expr] = {}
    for name, arg in zip(("typ", "val"), node.args):
        bound[name] = arg
    for kw in node.keywords:
        assert kw.arg is not None
        if kw.arg not in {"typ", "val"} or kw.arg in bound:
            return None
        bound[kw.arg] = kw.value
    if "typ" in bound and "val" in bound:
        return bound["typ"], bound["val"]
    return None


def _is_any_expr(
    node: ast.expr,
    typing_mods: set[str],
    any_names: set[str],
    *,
    allow_string: bool = True,
) -> bool:
    if isinstance(node, ast.Name):
        return node.id in any_names
    if isinstance(node, ast.Attribute):
        return (
            node.attr == "Any" and isinstance(node.value, ast.Name) and node.value.id in typing_mods
        )
    if allow_string and isinstance(node, ast.Constant) and isinstance(node.value, str):
        text = node.value.strip()
        if not text:
            return False
        try:
            parsed = ast.parse(text, mode="eval").body
        except SyntaxError:
            return False
        return _is_any_expr(
            parsed,
            typing_mods | TYPING_MODULES,
            any_names | {"Any"},
            allow_string=False,
        )
    return False


class _CastAnyVisitor(ast.NodeVisitor):
    """Collect normalized `cast(Any, ...)` sites with scope-aware import tracking."""

    def __init__(self, rel_path: str) -> None:
        self.rel_path = rel_path
        self.counts: Counter[tuple[str, str, str, str]] = Counter()
        self.scope: list[str] = []
        self.typing_mods: set[str] = set()
        self.cast_names: set[str] = set()
        self.any_names: set[str] = set()

    def _discard_name(self, name: str) -> None:
        self.typing_mods.discard(name)
        self.cast_names.discard(name)
        self.any_names.discard(name)

    def _discard_target(self, target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            self._discard_name(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._discard_target(elt)
        elif isinstance(target, ast.Starred):
            self._discard_target(target.value)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            bound = alias.asname or alias.name.split(".")[0]
            self._discard_name(bound)
            if alias.name in TYPING_MODULES and (alias.asname or alias.name == bound):
                self.typing_mods.add(bound)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module in TYPING_MODULES:
            for alias in node.names:
                if alias.name == "*":
                    self.cast_names.add("cast")
                    self.any_names.add("Any")
                    continue
                bound = alias.asname or alias.name
                self._discard_name(bound)
                if alias.name == "cast":
                    self.cast_names.add(bound)
                elif alias.name == "Any":
                    self.any_names.add(bound)
        else:
            for alias in node.names:
                if alias.name != "*":
                    self._discard_name(alias.asname or alias.name)

    def _is_cast_expr(self, node: ast.expr) -> bool:
        return (isinstance(node, ast.Name) and node.id in self.cast_names) or (
            isinstance(node, ast.Attribute)
            and node.attr == "cast"
            and isinstance(node.value, ast.Name)
            and node.value.id in self.typing_mods
        )

    def _bind_alias(self, target: ast.AST, value: ast.expr) -> None:
        if isinstance(target, ast.Name):
            is_mod = isinstance(value, ast.Name) and value.id in self.typing_mods
            is_cast = self._is_cast_expr(value)
            is_any = _is_any_expr(value, self.typing_mods, self.any_names, allow_string=False)
            self._discard_name(target.id)
            if is_mod:
                self.typing_mods.add(target.id)
            elif is_cast:
                self.cast_names.add(target.id)
            elif is_any:
                self.any_names.add(target.id)
        else:
            self._discard_target(target)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for target in node.targets:
            self.visit(target)
            self._bind_alias(target, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.annotation is not None:
            self.visit(node.annotation)
        if node.value is not None:
            self.visit(node.value)
        self.visit(node.target)
        if node.value is not None:
            self._bind_alias(node.target, node.value)

    def _visit_scoped(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        saved = (self.typing_mods.copy(), self.cast_names.copy(), self.any_names.copy())
        self.scope.append(node.name)
        for dec in node.decorator_list:
            self.visit(dec)
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                self.visit(base)
            for kw in node.keywords:
                self.visit(kw)
            self.typing_mods, self.cast_names, self.any_names = (
                saved[0].copy(),
                saved[1].copy(),
                saved[2].copy(),
            )
            for stmt in node.body:
                self.visit(stmt)
        else:
            self.visit(node.args)
            if node.returns is not None:
                self.visit(node.returns)
            self.typing_mods, self.cast_names, self.any_names = (
                saved[0].copy(),
                saved[1].copy(),
                saved[2].copy(),
            )
            self._discard_name(node.name)
            for arg in ast.walk(node.args):
                if isinstance(arg, ast.arg):
                    self._discard_name(arg.arg)
            for stmt in node.body:
                self.visit(stmt)
        self.scope.pop()
        self.typing_mods, self.cast_names, self.any_names = saved
        # Defining `def cast` / `class Any` shadows outer names in the enclosing scope.
        self._discard_name(node.name)

    visit_FunctionDef = _visit_scoped
    visit_AsyncFunctionDef = _visit_scoped
    visit_ClassDef = _visit_scoped

    def visit_Call(self, node: ast.Call) -> None:
        if self._is_cast_expr(node.func):
            extracted = _extract_cast_args(node)
            if extracted is not None:
                typ_node, val_node = extracted
                if _is_any_expr(typ_node, self.typing_mods, self.any_names):
                    decl = ".".join(self.scope) if self.scope else "<module>"
                    self.counts[(self.rel_path, decl, "cast(Any)", ast.unparse(val_node))] += 1
        self.generic_visit(node)


def file_suppressions(rel_path: str, source: str) -> Counter[tuple[str, str, str, str]]:
    """Extract normalized suppression sites from a single Python source file."""
    tree = ast.parse(source, filename=rel_path)
    source_lines = source.splitlines()
    counts: Counter[tuple[str, str, str, str]] = Counter()

    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type != tokenize.COMMENT:
            continue
        kinds = _comment_suppression_kinds(tok.string)
        if not kinds:
            continue
        decl, normalized = _site_for_line(tree, tok.start[0], source_lines)
        for kind in kinds:
            counts[(rel_path, decl, kind, normalized)] += 1

    visitor = _CastAnyVisitor(rel_path)
    visitor.visit(tree)
    counts.update(visitor.counts)
    return counts


def collect_suppressions(root: Path) -> Counter[tuple[str, str, str, str]]:
    """Collect normalized suppression sites across all `src/structax/**/*.py` files in `root`."""
    root = Path(root)
    src_dir = root / SOURCE_ROOT
    if not (src_dir / "__init__.py").is_file():
        raise ValueError(f"Missing Structax source in {root}")
    counts: Counter[tuple[str, str, str, str]] = Counter()
    for path in sorted(src_dir.rglob("*.py")):
        rel_path = path.relative_to(root).as_posix()
        counts.update(file_suppressions(rel_path, path.read_text(encoding="utf-8")))
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--head", default=None, type=Path)
    parser.add_argument("--reports", required=True, type=Path)
    args = parser.parse_args(argv)
    head = Path.cwd() if args.head is None else args.head
    args.reports.mkdir(parents=True, exist_ok=True)

    before = run_mypy(args.base, args.reports / "before.jsonl")
    after = run_mypy(head, args.reports / "after.jsonl")
    added = after - before
    print(
        f"Full-source mypy reported {after.total()} errors, previously {before.total()}. "
        f"{(before - after).total()} removed, {added.total()} added."
    )
    for (file, code, message), count in sorted(added.items()):
        print(f"{file} [{code}] {message} ({count} added)")

    before_suppressions = collect_suppressions(args.base)
    after_suppressions = collect_suppressions(head)
    added_suppressions = after_suppressions - before_suppressions
    print(
        f"Source type suppressions: {after_suppressions.total()}, "
        f"previously {before_suppressions.total()}. "
        f"{(before_suppressions - after_suppressions).total()} removed, "
        f"{added_suppressions.total()} added."
    )
    for (file, decl, kind, expr), count in sorted(added_suppressions.items()):
        print(f"{file}::{decl} [{kind}] {expr} ({count} added)")

    if added and added_suppressions:
        raise SystemExit("New source type errors and type suppressions")
    if added:
        raise SystemExit("New source type errors")
    if added_suppressions:
        raise SystemExit("New source type suppressions")


if __name__ == "__main__":
    main()
