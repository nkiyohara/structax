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
        for arg in node.keywords:
            if arg.arg in TOLERANCES:
                yield arg.arg, arg.value


def obligations(scope):
    """Record normalized expressions. Ignore locations, messages and formatting."""
    facts = defaultdict(Counter)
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
                else:
                    facts["parameter source"][ast.unparse(values)] += 1
        for name, value in bounds(node):
            facts[name][ast.unparse(value)] += 1
    return facts


def number(expr):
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
    for name, scope in old.items():
        if name not in new:
            if name.split(".")[-1].startswith("test_"):
                yield Finding(path, name, "removed test")
            continue
        for reason, blocking in changes(obligations(scope), obligations(new[name])):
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("head", nargs="?", default="HEAD")
    args = parser.parse_args()
    findings = list(inspect_trees(args.base, args.head))
    for finding in findings:
        print(finding)
    raise SystemExit(int(any(f.blocking for f in findings)))
