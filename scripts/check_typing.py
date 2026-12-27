"""Compare full-source mypy diagnostics and suppression sites in one environment.

Both error and suppression comparisons use normalized multisets so harmless line
shifts and formatting edits pass while new errors, new suppressions, and
same-count suppression swaps are blocked. Renaming a declaration or variable
inside an existing suppressed statement is flagged conservatively per #204.
"""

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
from dataclasses import dataclass, field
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
LINE_REF_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|'
    r"(\b(?:already defined|defined|declared|imported|see)\s+on\s+line\s+|"
    r"\b(?:from|see|at)\s+line\s+)\d+\b",
    re.IGNORECASE,
)

IGNORE_COMMENT_RE = re.compile(r"#\s*(type|pyright):\s*ignore(?:\s*\[([^\]]*)\])?(?![\w-])")
MYPY_COMMENT_PREFIX = "# mypy:"
PYRIGHT_PRAGMA_RE = re.compile(r"#\s*pyright:\s*([^\n#]+)")

TRUTHY_FLAG_VALUES = frozenset({"true", "1", "yes", "on"})
FALSY_FLAG_VALUES = frozenset({"false", "0", "no", "off"})

# Inline `# mypy:` boolean options that strictly strengthen checking when True.
MYPY_STRENGTHEN_TRUE = frozenset(
    {
        "check_untyped_defs",
        "strict_optional",
        "strict_equality",
        "strict_concatenate",
        "strict_bytes",
        "warn_return_any",
        "warn_unused_ignores",
        "warn_redundant_casts",
        "warn_unreachable",
        "warn_no_return",
        "warn_incomplete_stub",
        "disallow_untyped_defs",
        "disallow_untyped_calls",
        "disallow_incomplete_defs",
        "disallow_untyped_decorators",
        "disallow_any_generics",
        "disallow_any_unimported",
        "disallow_any_expr",
        "disallow_any_decorated",
        "disallow_any_explicit",
        "disallow_subclassing_any",
        "extra_checks",
    }
)

# Inline `# mypy:` boolean options that strictly strengthen checking when False.
MYPY_STRENGTHEN_FALSE = frozenset(
    {
        "ignore_errors",
        "allow_redefinition",
        "allow_redefinition_new",
        "allow_untyped_globals",
        "implicit_optional",
        "implicit_reexport",
    }
)

MYPY_ALLOW_TO_DISALLOW = frozenset(
    {
        "untyped_defs",
        "untyped_calls",
        "incomplete_defs",
        "untyped_decorators",
        "any_generics",
        "any_unimported",
        "any_expr",
        "any_decorated",
        "any_explicit",
        "subclassing_any",
    }
)

DECL_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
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


def normalize_message(message: str) -> str:
    """Normalize genuine mypy location line references outside quoted type/literal text."""
    return LINE_REF_RE.sub(
        lambda m: f"{m.group(1)}<N>" if m.group(1) is not None else m.group(0),
        message,
    )


def _validate_item(item: object, index: int) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError(f"mypy JSON record {index} must be a JSON object")
    missing = [name for name in REQUIRED_FIELDS if name not in item]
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
    """Keep multiplicity and normalized messages. Moving lines within a file is harmless."""
    validated = [_validate_item(item, index) for index, item in enumerate(report, start=1)]
    return Counter(
        (item["file"], item["code"], normalize_message(item["message"]))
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


def _block_span(node: ast.AST) -> tuple[int, int]:
    if isinstance(node, ast.match_case):
        start = node.pattern.lineno
        end = max(
            node.pattern.end_lineno or start,
            node.body[-1].end_lineno if node.body else start,
        )
        return start, end
    start = getattr(node, "lineno", 0)
    decorators = getattr(node, "decorator_list", ())
    if decorators:
        start = min(start, *(d.lineno for d in decorators))
    end = getattr(node, "end_lineno", start) or start
    return start, end


def _child_blocks(node: ast.AST) -> list[ast.AST]:
    blocks: list[ast.AST] = []
    for attr in ("body", "handlers", "orelse", "finalbody", "cases"):
        value = getattr(node, attr, None)
        if isinstance(value, list):
            blocks.extend(value)
    return blocks


def _header_text(node: ast.AST) -> str:
    """Normalize a compound statement header without embedding its body."""
    if isinstance(node, DECL_NODES):
        stub = copy.copy(node)
        stub.decorator_list = []
        stub.body = [ast.Pass()]
        lines = ast.unparse(stub).splitlines()
        return "\n".join(lines[:-1]) if len(lines) > 1 else lines[0]
    if isinstance(node, ast.If):
        return f"if {ast.unparse(node.test)}:"
    if isinstance(node, (ast.For, ast.AsyncFor)):
        prefix = "async " if isinstance(node, ast.AsyncFor) else ""
        return f"{prefix}for {ast.unparse(node.target)} in {ast.unparse(node.iter)}:"
    if isinstance(node, ast.While):
        return f"while {ast.unparse(node.test)}:"
    if isinstance(node, (ast.With, ast.AsyncWith)):
        prefix = "async " if isinstance(node, ast.AsyncWith) else ""
        return f"{prefix}with {', '.join(ast.unparse(item) for item in node.items)}:"
    if isinstance(node, (ast.Try, ast.TryStar)):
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


def _locate_in_nodes(
    nodes: list[ast.AST],
    lineno: int,
    scope: tuple[str, ...],
    source_lines: list[str],
) -> tuple[str, str] | None:
    """Walk generically to the innermost AST statement or header containing `lineno`."""
    matching = [n for n in nodes if _block_span(n)[0] <= lineno <= _block_span(n)[1]]
    if not matching:
        return None
    if all(not _child_blocks(n) for n in matching):
        decl = ".".join(scope) if scope else "<module>"
        return decl, "; ".join(ast.unparse(n) for n in matching)
    node = next(n for n in matching if _child_blocks(n))
    inner_scope = (*scope, node.name) if isinstance(node, DECL_NODES) else scope
    decl = ".".join(inner_scope) if inner_scope else "<module>"
    for dec in getattr(node, "decorator_list", ()):
        if _block_span(dec)[0] <= lineno <= _block_span(dec)[1]:
            return decl, "@" + ast.unparse(dec)
    children = _child_blocks(node)
    found = _locate_in_nodes(children, lineno, inner_scope, source_lines)
    if found is not None:
        return found
    if lineno < min(_block_span(c)[0] for c in children):
        return decl, _header_text(node)
    code = (
        source_lines[lineno - 1].split("#", 1)[0].strip()
        if 1 <= lineno <= len(source_lines)
        else ""
    )
    if code in {"else:", "finally:"}:
        return decl, code
    return decl, "<standalone>"


def _site_for_line(tree: ast.Module, lineno: int, source_lines: list[str]) -> tuple[str, str]:
    found = _locate_in_nodes(list(tree.body), lineno, (), source_lines)
    if found is not None:
        return found
    first_line = _block_span(tree.body[0])[0] if tree.body else None
    if first_line is None or lineno < first_line:
        return "<module>", "<module-ignore>"
    return "<module>", "<standalone>"


def _split_top_level_commas(text: str) -> list[str]:
    """Split `text` on commas outside single or double quotes."""
    parts: list[str] = []
    current: list[str] = []
    quote: str | None = None
    for ch in text:
        if quote is not None:
            current.append(ch)
            if ch == quote:
                quote = None
        elif ch in {"'", '"'}:
            quote = ch
            current.append(ch)
        elif ch == ",":
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return parts


def _strip_quotes(raw: str) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1].strip()
    return value


def _parse_bool(raw: str) -> bool | None:
    lowered = raw.lower()
    if lowered in TRUTHY_FLAG_VALUES:
        return True
    if lowered in FALSY_FLAG_VALUES:
        return False
    return None


class _MypyPragmaState:
    """Compute effective per-file `# mypy: ` pragma state matching mypy's own precedence."""

    def __init__(self) -> None:
        self.options: dict[str, bool | str] = {}
        self.disabled_codes: set[str] = set()
        self.enabled_codes: set[str] = set()

    def apply_comment(self, comment: str) -> None:
        if not comment.startswith(MYPY_COMMENT_PREFIX):
            return
        body = comment[len(MYPY_COMMENT_PREFIX) :]
        # Mirror mypy_comments_to_config_map: collapse repeated keys on one line (last wins)
        # before applying them to the per-file option and error-code sets.
        line_entries: dict[str, tuple[bool, str, bool | None]] = {}
        for raw_opt in _split_top_level_commas(body):
            opt = raw_opt.strip()
            if not opt:
                continue
            key, sep, raw_val = opt.partition("=")
            norm_key = key.strip().lower().replace("-", "_")
            val_text = _strip_quotes(raw_val) if sep else ""
            if norm_key in {"disable_error_code", "enable_error_code"}:
                line_entries[norm_key] = (bool(sep), val_text, None)
                continue
            bool_val: bool | None = True if not sep else _parse_bool(val_text)
            if bool_val is not None:
                canonical_key, canonical_val = self._canonicalize_bool(norm_key, bool_val)
                line_entries[canonical_key] = (bool(sep), val_text, canonical_val)
            else:
                line_entries[norm_key] = (bool(sep), val_text, None)

        for key, (_has_sep, val_text, canonical_bool) in line_entries.items():
            if key == "disable_error_code":
                codes = [c.strip().lower() for c in val_text.split(",") if c.strip()]
                if codes:
                    self.disabled_codes.update(codes)
                else:
                    self.options[key] = val_text.lower()
            elif key == "enable_error_code":
                codes = [c.strip().lower() for c in val_text.split(",") if c.strip()]
                self.enabled_codes.update(codes)
            elif canonical_bool is not None:
                self.options[key] = canonical_bool
            else:
                self.options[key] = val_text.lower()

    @staticmethod
    def _canonicalize_bool(key: str, value: bool) -> tuple[str, bool]:
        if key.startswith("no_"):
            base = key[3:]
            if base in MYPY_STRENGTHEN_TRUE or base in MYPY_STRENGTHEN_FALSE:
                return base, not value
        if key.startswith("allow_") and key[6:] in MYPY_ALLOW_TO_DISALLOW:
            return f"disallow_{key[6:]}", not value
        return key, value

    def suppression_kinds(self) -> list[str]:
        kinds: list[str] = []
        for key, value in sorted(self.options.items()):
            if key in MYPY_STRENGTHEN_TRUE and value is True:
                continue
            if key in MYPY_STRENGTHEN_FALSE and value is False:
                continue
            if value is True:
                kinds.append(f"mypy:{key}")
            elif value is False:
                kinds.append(f"mypy:{key}=false")
            else:
                kinds.append(f"mypy:{key}={value}")
        # In mypy's Options.apply_changes, explicit enable_error_code overrides
        # disable_error_code regardless of directive order.
        for code in sorted(self.disabled_codes - self.enabled_codes):
            kinds.append(f"mypy:disable_error_code={code}")
        return kinds


def _comment_suppression_kinds(comment: str) -> list[str]:
    """Extract per-line `# type: ignore` and `# pyright:` suppression kinds from a COMMENT token."""
    kinds: list[str] = []
    for match in IGNORE_COMMENT_RE.finditer(comment):
        tool, codes = match.group(1), match.group(2)
        if codes is None:
            kinds.append(f"{tool}:ignore")
        else:
            normalized = ",".join(sorted(c.strip() for c in codes.split(",") if c.strip()))
            kinds.append(f"{tool}:ignore[{normalized}]")

    for match in PYRIGHT_PRAGMA_RE.finditer(comment):
        body = match.group(1).strip()
        if re.match(r"^ignore(?:\s*\[|$|\s)", body):
            continue
        for raw_opt in _split_top_level_commas(body):
            opt = raw_opt.strip()
            if not opt:
                continue
            key, sep, val = opt.partition("=")
            norm_key = key.strip()
            norm_val = _strip_quotes(val).lower() if sep else ""
            if (norm_key.startswith("report") and norm_val in {"false", "none", "off", "no"}) or (
                not sep and norm_key.lower() in {"basic", "off"}
            ):
                kinds.append(
                    f"pyright:{norm_key}={norm_val}" if sep else f"pyright:{norm_key.lower()}"
                )

    return kinds


def _direct_arg_names(args: ast.arguments) -> list[str]:
    """Return only parameter names directly bound by `args`, never nested defaults."""
    names = [arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    if args.vararg is not None:
        names.append(args.vararg.arg)
    if args.kwarg is not None:
        names.append(args.kwarg.arg)
    return names


def _extract_cast_args(node: ast.Call) -> tuple[ast.expr, ast.expr] | None:
    if len(node.args) == 2 and not node.keywords:
        return node.args[0], node.args[1]
    if len(node.args) + len(node.keywords) != 2 or any(kw.arg is None for kw in node.keywords):
        return None
    bound: dict[str, ast.expr] = dict(zip(("typ", "val"), node.args))
    for kw in node.keywords:
        assert kw.arg is not None
        if kw.arg not in {"typ", "val"} or kw.arg in bound:
            return None
        bound[kw.arg] = kw.value
    return (bound["typ"], bound["val"]) if "typ" in bound and "val" in bound else None


@dataclass
class _ScopeEnv:
    typing_mods: set[str] = field(default_factory=set)
    cast_names: set[str] = field(default_factory=set)
    any_names: set[str] = field(default_factory=set)
    no_type_check_names: set[str] = field(default_factory=set)

    def copy(self) -> "_ScopeEnv":
        return _ScopeEnv(
            self.typing_mods.copy(),
            self.cast_names.copy(),
            self.any_names.copy(),
            self.no_type_check_names.copy(),
        )

    def update(self, other: "_ScopeEnv") -> None:
        self.typing_mods.update(other.typing_mods)
        self.cast_names.update(other.cast_names)
        self.any_names.update(other.any_names)
        self.no_type_check_names.update(other.no_type_check_names)

    def discard(self, name: str) -> None:
        self.typing_mods.discard(name)
        self.cast_names.discard(name)
        self.any_names.discard(name)
        self.no_type_check_names.discard(name)

    def is_typing_attr(self, node: ast.expr, attr: str, direct_names: set[str]) -> bool:
        return (isinstance(node, ast.Name) and node.id in direct_names) or (
            isinstance(node, ast.Attribute)
            and node.attr == attr
            and isinstance(node.value, ast.Name)
            and node.value.id in self.typing_mods
        )

    def is_any(self, node: ast.expr, *, allow_string: bool = True) -> bool:
        if self.is_typing_attr(node, "Any", self.any_names):
            return True
        if allow_string and isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value.strip()
            if not text:
                return False
            try:
                parsed = ast.parse(text, mode="eval").body
            except SyntaxError:
                return False
            ref_env = _ScopeEnv(
                typing_mods=self.typing_mods | TYPING_MODULES,
                any_names=self.any_names | {"Any"},
            )
            return ref_env.is_any(parsed, allow_string=False)
        return False


class _AstSuppressionVisitor(ast.NodeVisitor):
    """Collect `cast(Any, ...)` and `@no_type_check` sites with Python lexical scoping."""

    def __init__(self, rel_path: str) -> None:
        self.rel_path = rel_path
        self.counts: Counter[tuple[str, str, str, str]] = Counter()
        self.scope: list[str] = []
        self.env = _ScopeEnv()
        # Class bodies are not lexical closures for methods or comprehensions.
        self.lexical_env = self.env
        self.current_site = "<module>"

    def _set_env(self, env: _ScopeEnv, *, sync_lexical: bool) -> None:
        self.env = env
        if sync_lexical:
            self.lexical_env = env

    def _discard_target(self, target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            self.env.discard(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._discard_target(elt)
        elif isinstance(target, ast.Starred):
            self._discard_target(target.value)

    def _bind_alias(self, target: ast.AST, value: ast.expr) -> None:
        if not isinstance(target, ast.Name):
            self._discard_target(target)
            return
        is_mod = isinstance(value, ast.Name) and value.id in self.env.typing_mods
        is_cast = self.env.is_typing_attr(value, "cast", self.env.cast_names)
        is_any = self.env.is_any(value, allow_string=False)
        is_ntc = self.env.is_typing_attr(value, "no_type_check", self.env.no_type_check_names)
        self.env.discard(target.id)
        if is_mod:
            self.env.typing_mods.add(target.id)
        elif is_cast:
            self.env.cast_names.add(target.id)
        elif is_any:
            self.env.any_names.add(target.id)
        elif is_ntc:
            self.env.no_type_check_names.add(target.id)

    def _visit_stmts(self, stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            prev_site = self.current_site
            self.current_site = _header_text(stmt) if _child_blocks(stmt) else ast.unparse(stmt)
            self.visit(stmt)
            self.current_site = prev_site

    def visit_Module(self, node: ast.Module) -> None:
        self._visit_stmts(node.body)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            bound = alias.asname or alias.name.split(".")[0]
            self.env.discard(bound)
            if alias.name in TYPING_MODULES and (alias.asname or alias.name == bound):
                self.env.typing_mods.add(bound)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module in TYPING_MODULES:
            for alias in node.names:
                if alias.name == "*":
                    self.env.cast_names.add("cast")
                    self.env.any_names.add("Any")
                    self.env.no_type_check_names.add("no_type_check")
                    continue
                bound = alias.asname or alias.name
                self.env.discard(bound)
                if alias.name == "cast":
                    self.env.cast_names.add(bound)
                elif alias.name == "Any":
                    self.env.any_names.add(bound)
                elif alias.name == "no_type_check":
                    self.env.no_type_check_names.add(bound)
        else:
            for alias in node.names:
                if alias.name != "*":
                    self.env.discard(alias.asname or alias.name)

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

    def visit_If(self, node: ast.If) -> None:
        prev_site = self.current_site
        self.current_site = _header_text(node)
        self.visit(node.test)
        sync_lexical = self.env is self.lexical_env
        base_env = self.env.copy()

        # Union typing bindings across branches so runtime `else:` fallbacks cannot
        # erase `if TYPE_CHECKING:` imports of `cast`, `Any`, or `no_type_check`.
        body_env = base_env.copy()
        self._set_env(body_env, sync_lexical=sync_lexical)
        self._visit_stmts(node.body)
        merged = self.env.copy()

        if node.orelse:
            else_env = base_env.copy()
            self._set_env(else_env, sync_lexical=sync_lexical)
            self._visit_stmts(node.orelse)
            merged.update(self.env)
        else:
            merged.update(base_env)

        self._set_env(merged, sync_lexical=sync_lexical)
        self.current_site = prev_site

    def _visit_try(self, node: ast.Try | ast.TryStar) -> None:
        prev_site = self.current_site
        self.current_site = _header_text(node)
        sync_lexical = self.env is self.lexical_env
        base_env = self.env.copy()

        try_env = base_env.copy()
        self._set_env(try_env, sync_lexical=sync_lexical)
        self._visit_stmts(node.body)
        if node.orelse:
            self._visit_stmts(node.orelse)
        merged = self.env.copy()

        for handler in node.handlers:
            handler_env = base_env.copy()
            self._set_env(handler_env, sync_lexical=sync_lexical)
            self.current_site = _header_text(handler)
            if handler.type is not None:
                self.visit(handler.type)
            if handler.name:
                self.env.discard(handler.name)
            self._visit_stmts(handler.body)
            merged.update(self.env)

        self._set_env(merged, sync_lexical=sync_lexical)
        if node.finalbody:
            self._visit_stmts(node.finalbody)
        self.current_site = prev_site

    visit_Try = visit_TryStar = _visit_try

    def visit_Match(self, node: ast.Match) -> None:
        prev_site = self.current_site
        self.current_site = _header_text(node)
        self.visit(node.subject)
        sync_lexical = self.env is self.lexical_env
        base_env = self.env.copy()
        merged = _ScopeEnv()
        for case in node.cases:
            case_env = base_env.copy()
            self._set_env(case_env, sync_lexical=sync_lexical)
            self.current_site = _header_text(case)
            self.visit(case.pattern)
            if case.guard is not None:
                self.visit(case.guard)
            self._visit_stmts(case.body)
            merged.update(self.env)
        if not node.cases:
            merged = base_env
        self._set_env(merged, sync_lexical=sync_lexical)
        self.current_site = prev_site

    def _visit_linear_compound(self, node: ast.AST) -> None:
        prev_site = self.current_site
        self.current_site = _header_text(node)
        for field_name, value in ast.iter_fields(node):
            if field_name in {"body", "orelse"} and isinstance(value, list):
                self._visit_stmts(value)
            elif isinstance(value, ast.AST):
                self.visit(value)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        self.visit(item)
        self.current_site = prev_site

    visit_For = visit_AsyncFor = visit_While = visit_With = visit_AsyncWith = _visit_linear_compound

    def _visit_comprehension(
        self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
    ) -> None:
        # Outermost iterable evaluates in the current (possibly class) scope;
        # remaining clauses and element expressions skip enclosing class bodies.
        self.visit(node.generators[0].iter)
        saved_env, saved_lexical = self.env, self.lexical_env
        comp_env = saved_lexical.copy()
        self.env = self.lexical_env = comp_env
        for idx, gen in enumerate(node.generators):
            if idx > 0:
                self.visit(gen.iter)
            self._discard_target(gen.target)
            self.visit(gen.target)
            for if_expr in gen.ifs:
                self.visit(if_expr)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)
        self.env, self.lexical_env = saved_env, saved_lexical

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _visit_comprehension

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in (*node.args.defaults, *node.args.kw_defaults):
            if default is not None:
                self.visit(default)
        saved_env, saved_lexical = self.env, self.lexical_env
        body_env = saved_lexical.copy()
        for name in _direct_arg_names(node.args):
            body_env.discard(name)
        self.env = self.lexical_env = body_env
        self.visit(node.body)
        self.env, self.lexical_env = saved_env, saved_lexical

    def _visit_scoped(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        saved_env, saved_lexical = self.env, self.lexical_env
        prev_site = self.current_site
        header = _header_text(node)
        self.scope.append(node.name)
        decl = ".".join(self.scope)

        for dec in node.decorator_list:
            if self.env.is_typing_attr(dec, "no_type_check", self.env.no_type_check_names):
                self.counts[(self.rel_path, decl, "no_type_check", header)] += 1
            self.current_site = "@" + ast.unparse(dec)
            self.visit(dec)

        self.current_site = header
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                self.visit(base)
            for kw in node.keywords:
                self.visit(kw)
            # Class body gets its own namespace, separate from lexical_env for methods.
            self.env = saved_lexical.copy()
            self._visit_stmts(node.body)
        else:
            self.visit(node.args)
            if node.returns is not None:
                self.visit(node.returns)
            # Function/method body resolves closures from enclosing non-class scope.
            body_env = saved_lexical.copy()
            if saved_env is saved_lexical:
                body_env.discard(node.name)
            for name in _direct_arg_names(node.args):
                body_env.discard(name)
            self.env = self.lexical_env = body_env
            self._visit_stmts(node.body)

        self.scope.pop()
        self.current_site = prev_site
        self.env, self.lexical_env = saved_env, saved_lexical
        self.env.discard(node.name)

    visit_FunctionDef = _visit_scoped
    visit_AsyncFunctionDef = _visit_scoped
    visit_ClassDef = _visit_scoped

    def visit_Call(self, node: ast.Call) -> None:
        if self.env.is_typing_attr(node.func, "cast", self.env.cast_names):
            extracted = _extract_cast_args(node)
            if extracted is not None:
                typ_node, _ = extracted
                if self.env.is_any(typ_node):
                    decl = ".".join(self.scope) if self.scope else "<module>"
                    self.counts[(self.rel_path, decl, "cast(Any)", self.current_site)] += 1
        self.generic_visit(node)


def file_suppressions(rel_path: str, source: str) -> Counter[tuple[str, str, str, str]]:
    """Extract normalized suppression sites from a single Python source file."""
    tree = ast.parse(source, filename=rel_path)
    source_lines = source.splitlines()
    counts: Counter[tuple[str, str, str, str]] = Counter()
    mypy_state = _MypyPragmaState()

    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type != tokenize.COMMENT:
            continue
        # Match mypy 2.4.1 CLI: only standalone column-0 `# mypy:` lines apply
        # (space after `#`, optional space after `:`).
        if tok.start[1] == 0 and tok.string.startswith(MYPY_COMMENT_PREFIX):
            mypy_state.apply_comment(tok.string)
        kinds = _comment_suppression_kinds(tok.string)
        if not kinds:
            continue
        decl, normalized = _site_for_line(tree, tok.start[0], source_lines)
        for kind in kinds:
            counts[(rel_path, decl, kind, normalized)] += 1

    for kind in mypy_state.suppression_kinds():
        counts[(rel_path, "<module>", kind, "<mypy-pragma>")] += 1

    visitor = _AstSuppressionVisitor(rel_path)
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
