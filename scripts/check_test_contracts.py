"""Compare test obligations in two Git trees without importing either tree.

Run the copy from the base commit. A failure identifies a removed obligation
or a potential relaxation to resolve before merging. Review notes cover
changes for which syntax alone cannot establish the direction of the change.
"""

import argparse
import ast
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from html import escape
from pathlib import Path

TOLERANCES = {"rtol", "atol", "eps_multiple"}


@dataclass(frozen=True)
class Finding:
    path: str
    scope: str
    reason: str
    blocking: bool = True

    def __str__(self):
        detail = self.reason.replace("\n", " ")[:240]
        return f"{'BLOCK' if self.blocking else 'REVIEW'} {self.path}::{self.scope} — {detail}"


def scopes(tree, prefix=""):
    """Retain class ownership, module markers and helper functions."""
    yield prefix or "<module>", tree
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            yield from scopes(node, prefix + node.name + ".")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield prefix + node.name, node


def expressions(scope):
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return ast.walk(scope)
    # Methods are compared separately. Only class decorators and module-level
    # expressions belong to the enclosing scope.
    return (
        child
        for node in (*getattr(scope, "decorator_list", ()), *scope.body)
        if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        for child in ast.walk(node)
    )


def bounds(node):
    if isinstance(node, ast.arguments):
        args = [*node.posonlyargs, *node.args]
        pairs = zip(reversed(args), reversed(node.defaults))
        for arg, value in (*pairs, *zip(node.kwonlyargs, node.kw_defaults)):
            if value and arg.arg in TOLERANCES:
                yield arg.arg, value
    elif isinstance(node, ast.Call):
        if ast.unparse(node.func).split(".")[-1] in {"assert_allclose", "isclose", "allclose"}:
            yield from zip(("rtol", "atol"), node.args[2:4])
        for arg in node.keywords:
            if arg.arg in TOLERANCES:
                yield arg.arg, arg.value


def bindings(scope, outer):
    """Track direct local constants. Ignore ambiguous writes and never evaluate calls."""
    names = outer.copy()
    writes = Counter(
        n.id for n in expressions(scope) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    )
    for name in writes:
        names.pop(name, None)
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for arg in ast.walk(scope.args):
            if isinstance(arg, ast.arg):
                names.pop(arg.arg, None)
    for statement in scope.body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            target = statement.target
        else:
            continue
        if isinstance(target, ast.Name) and writes[target.id] == 1:
            value = resolve(statement.value, names)
            if number(value) is not None:
                names[target.id] = value
    return names


def resolve(node, names):
    return names.get(node.id, node) if isinstance(node, ast.Name) else node


def parameter_range(node, names):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
        args = [number(resolve(arg, names)) for arg in node.args]
        if 1 <= len(args) <= 3 and all(type(n) is int for n in args):
            return range(*args)
    return None


def covers(new, old):
    """Check the endpoints and stride without materializing the ranges."""
    return not old or (old[0] in new and old[-1] in new and (old[0] == old[-1] or old[1] in new))


def obligations(scope, outer):
    """Record normalized expressions. Ignore locations, messages and formatting."""
    facts = defaultdict(Counter)
    names = bindings(scope, outer)
    for node in expressions(scope):
        if isinstance(node, ast.Assert):
            facts["assert"][ast.unparse(node.test)] += 1
        elif isinstance(node, ast.If):
            for child in ast.walk(node):
                if isinstance(child, ast.Assert):
                    facts["conditional"][ast.unparse(child.test)] += 1
        elif isinstance(node, ast.Attribute) and node.attr in {"slow", "skip", "skipif", "xfail"}:
            if ast.unparse(node.value).split(".")[-1] == "mark":
                facts["mark"][node.attr] += 1
        elif isinstance(node, ast.ExceptHandler):
            if isinstance(node.body[0], (ast.Pass, ast.Return, ast.Continue)):
                facts["silenced exception"][ast.unparse(node.type) if node.type else "*"] += 1
        elif isinstance(node, ast.Return):
            facts["return"][ast.unparse(node)] += 1
        elif isinstance(node, ast.Call):
            name = ast.unparse(node.func).split(".")[-1]
            if name.startswith("assert_"):
                facts["check"][ast.unparse(node)] += 1
            if name in {"skip", "skipif", "xfail", "importorskip", "raises"}:
                facts[name][ast.unparse(node)] += 1
            if name == "parametrize" and len(node.args) >= 2:
                values = node.args[1]
                if isinstance(values, (ast.List, ast.Tuple)):
                    for value in values.elts:
                        facts["case"][ast.unparse(value)] += 1
                elif (items := parameter_range(values, outer)) is not None:
                    facts["range"][ast.unparse(node.args[0]), items] += 1
                else:
                    facts["parameter source"][ast.unparse(values)] += 1
        for name, value in bounds(node):
            # Defaults and decorators see the enclosing scope.
            source = outer if isinstance(node, ast.arguments) else names
            facts[name][ast.unparse(resolve(value, source))] += 1
    return facts


def number(expr):
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.USub, ast.UAdd)):
        value = number(expr.operand)
        if value is not None:
            return -value if isinstance(expr.op, ast.USub) else value
    if isinstance(expr, ast.Constant) and type(expr.value) in (float, int):
        return expr.value
    return None


def parse(text):
    return ast.parse(f"({text})", mode="eval").body


def relaxed_assertion(previous, expr):
    if isinstance(expr, ast.Constant) and expr.value:
        return "constant assertion"
    if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.Or):
        return "disjunction"
    for old in previous:
        if isinstance(old, ast.BoolOp) and isinstance(old.op, ast.And):
            if any(ast.unparse(part) == ast.unparse(expr) for part in old.values):
                return "dropped conjunct"
    if not isinstance(expr, ast.Compare) or len(expr.ops) != 1:
        return None
    op = expr.ops[0]
    for old in previous:
        if not isinstance(old, ast.Compare) or len(old.ops) != 1:
            continue
        was = old.ops[0]
        if isinstance(was, ast.Eq) and isinstance(op, (ast.LtE, ast.GtE, ast.In)):
            return "weaker comparison"
        if isinstance(op, (ast.Gt, ast.GtE)) and isinstance(expr.left, ast.BinOp):
            if isinstance(expr.left.op, ast.Add) and not isinstance(old.left, ast.BinOp):
                return "sum in lower bound"
        if ast.unparse(expr.left) != ast.unparse(old.left):
            continue
        x, y = number(old.comparators[0]), number(expr.comparators[0])
        if x is None or y is None:
            continue
        if isinstance(was, (ast.Lt, ast.LtE)) and isinstance(op, (ast.Lt, ast.LtE)):
            if y > x or (y == x and isinstance(was, ast.Lt) and isinstance(op, ast.LtE)):
                return "increased upper bound"
        if isinstance(was, (ast.Gt, ast.GtE)) and isinstance(op, (ast.Gt, ast.GtE)):
            if y < x or (y == x and isinstance(was, ast.Gt) and isinstance(op, ast.GtE)):
                return "decreased lower bound"
    return None


def changes(old, new):
    def removed(key):
        return old[key] - new[key]

    def added(key):
        return new[key] - old[key]

    for key in ("mark", "skip", "skipif", "xfail", "silenced exception"):
        for value in added(key):
            yield f"added {key}: {value}", True
    for value in added("conditional") & old["assert"]:
        yield f"made assertion conditional: {value}", True
    for label, items in removed("range"):
        if not any(k == label and covers(other, items) for k, other in new["range"]):
            yield f"removed parameter coverage: {label} {items}", True
    for value in removed("case"):
        yield f"removed parameter case: {value}", True
    for key in ("importorskip", "parameter source"):
        if added(key):
            yield f"changed {key}", False
    if added("return"):
        yield "new return path", bool(old["assert"] or old["check"])
    for value in removed("raises"):
        yield f"removed exception expectation: {value}", True
    lost = sum(removed(k).total() for k in ("assert", "check"))
    gained = sum(added(k).total() for k in ("assert", "check"))
    if lost > gained:
        yield "fewer assertions", True
    if removed("check"):
        yield "changed assertion calls", False
    for key in sorted(TOLERANCES):
        before, after = removed(key), added(key)
        if not before:
            continue
        previous = [number(parse(v)) for v in before.elements()]
        current = [number(parse(v)) for v in after.elements()]
        if after.total() < before.total():
            yield f"removed explicit {key}: {list(before)}", True
        elif None in previous or None in current:
            yield f"changed {key}: {list(before)} -> {list(after)}", False
        elif any(y > x for x, y in zip(sorted(previous), sorted(current))):
            yield f"increased {key}: {previous} -> {current}", True

    if removed("assert"):
        previous = [parse(value) for value in removed("assert")]
        for value in added("assert"):
            reason = relaxed_assertion(previous, parse(value))
            yield f"{reason or 'changed assertion'}: {value}", bool(reason)


def compare(path, before, after):
    old = dict(scopes(ast.parse(before, filename=path)))
    new = dict(scopes(ast.parse(after, filename=path)))
    old_globals = bindings(old["<module>"], {})
    new_globals = bindings(new["<module>"], {})
    for name, scope in old.items():
        if name not in new:
            if name.split(".")[-1].startswith("test_"):
                yield Finding(path, name, "removed test")
            continue
        for reason, blocking in changes(
            obligations(scope, old_globals), obligations(new[name], new_globals)
        ):
            yield Finding(path, name, reason, blocking)


def git(*args):
    return subprocess.check_output(["git", *args])


def source(ref, path):
    if git("--literal-pathspecs", "ls-tree", ref, "--", path):
        return git("show", f"{ref}:{path}")
    return b""


def inspect_trees(base, head):
    base, head = (
        git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()
        for ref in (base, head)
    )
    paths = git("diff", "--name-only", "--no-renames", "-z", base, head, "--")
    for path in sorted(filter(None, paths.decode().split("\0"))):
        if path.startswith(
            ("scripts/", ".github/", "tests/support/", "tests/architecture/", "lean/")
        ) or path in {"tests/conftest.py", "pyproject.toml"}:
            yield Finding(path, "<file>", "changed review surface", False)
        if path.startswith("tests/") and path.endswith(".py"):
            yield from compare(path, source(base, path), source(head, path))


def summary(title, findings):
    blocked = sum(f.blocking for f in findings)
    details = escape("\n".join(map(str, findings)))
    return (
        f"### {title}\n\n{blocked} potential regressions, "
        f"{len(findings) - blocked} review notes.\n\n<pre>{details}</pre>\n\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("head", nargs="?", default="HEAD")
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--earlier", help="Report the migration before the enforcement baseline")
    args = parser.parse_args()
    findings = list(inspect_trees(args.base, args.head))
    if args.summary:
        report = summary("Enforced test comparison", findings)
        if args.earlier:
            history = list(inspect_trees(args.earlier, args.base))
            report += summary("Prior migration for review only", history)
        args.summary.write_text(report)
    for finding in findings:
        print(finding)
    raise SystemExit(int(any(f.blocking for f in findings)))
