"""Compare test obligations in two Git trees without importing either tree.

Run the copy from the base commit. A failure identifies a removed obligation
or a potential relaxation to resolve before merging. Review notes cover
changes for which syntax alone cannot establish the direction of the change.
"""

import argparse
import ast
import math
import re
import subprocess
import tomllib
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from fractions import Fraction
from functools import cache
from html import escape
from importlib.util import resolve_name
from pathlib import Path

TOLERANCES = {"rtol", "atol", "eps_multiple", "rel", "abs", "tol"}
POSITIONAL = {"assert_allclose", "isclose", "allclose"}
MUTATORS = {
    "append",
    "clear",
    "extend",
    "insert",
    "pop",
    "popitem",
    "remove",
    "reverse",
    "setdefault",
    "sort",
    "update",
    "__delitem__",
    "__setitem__",
    "__iadd__",
    "__imul__",
    "__ior__",
}
BLOCKING_DIRECTIVES = (
    "mark",
    "skip",
    "skipif",
    "xfail",
    "silenced exception",
    "disabled collection",
    "vacuous comparison",
    "nonfinite bound",
    "contract mutation",
)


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
            yield from nested_scopes(node, prefix + node.name + ".<locals>.")


def nested_scopes(scope, prefix):
    for child in ast.iter_child_nodes(scope):
        if isinstance(child, DEFINITIONS):
            yield prefix + child.name, child
            yield from nested_scopes(child, prefix + child.name + ".<locals>.")
        else:
            yield from nested_scopes(child, prefix)


def reraises(handler):
    """A terminal raise is unconditional only when no earlier path exits."""
    for statement in handler.body:
        if isinstance(statement, ast.Raise):
            return statement.exc is None or (
                isinstance(statement.exc, ast.Name) and statement.exc.id == handler.name
            )
        if any(isinstance(n, (ast.Return, ast.Break, ast.Continue)) for n in ast.walk(statement)):
            return False
    return False


def catches_assertions(handler, visible):
    exceptions = {"AssertionError", "Exception", "BaseException"}
    return handler.type is None or any(
        isinstance(n, (ast.Name, ast.Attribute))
        and (
            ast.unparse(n).split(".")[-1] in exceptions
            or not exceptions.isdisjoint(visible.get(ast.unparse(n), ()))
        )
        for n in ast.walk(handler.type)
    )


def loop_domain(node, render, names):
    items = parameter_range(node, names)
    if items is not None:
        return items
    if isinstance(node, (ast.List, ast.Tuple)) and all(
        isinstance(item, ast.Constant) or number(item) is not None for item in node.elts
    ):
        return tuple(map(render, node.elts))
    return render(node)


def guard(node, field, render, names, visible):
    """Identify the edge into a guarded suite, independently of its contents."""
    if isinstance(node, (ast.If, ast.IfExp, ast.While)) and field != "test":
        return type(node).__name__, field, render(node.test)
    if isinstance(node, (ast.For, ast.AsyncFor)) and field in {"body", "orelse"}:
        return "loop", field, loop_domain(node.iter, render, names)
    if isinstance(node, (ast.With, ast.AsyncWith)) and field == "body":
        for item in node.items:
            call = item.context_expr
            if isinstance(call, ast.Call) and (
                ast.unparse(call.func).split(".")[-1] == "suppress"
                or ("contextlib", "suppress") in visible.get(ast.unparse(call.func), ())
            ):
                return "suppress", render(call)
    if isinstance(node, ast.Try) or type(node).__name__ == "TryStar":
        if field == "body" and any(
            catches_assertions(h, visible) and not reraises(h) for h in node.handlers
        ):
            return ("swallowed exception",)
        if field == "orelse":
            return ("try else",)
    if isinstance(node, ast.ExceptHandler):
        return "except", render(node.type) if node.type else "*"
    if isinstance(node, ast.match_case):
        return "case", render(node.pattern), render(node.guard) if node.guard else ""
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        return type(node).__name__, tuple(map(render, node.generators))
    if isinstance(node, ast.Lambda):
        return ("lambda",)


def expressions(scope, render=ast.unparse, names=None, visible=None):
    """Walk this scope only. A deferred function body cannot discharge its parent's checks."""

    def walk(node, path, owner):
        if node is not scope and isinstance(node, DEFINITIONS):
            yield node, path, None
            return
        if isinstance(node, ast.Assert):
            owner = node.test
        elif isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1].startswith(
            "assert_"
        ):
            owner = node
        yield node, path, owner
        for attribute, value in ast.iter_fields(node):
            edge = guard(node, attribute, render, names or {}, visible or {})
            context = path + (edge,) if edge else path
            children = value if isinstance(value, list) else [value]
            for child in children:
                if isinstance(child, ast.AST):
                    yield from walk(child, context, owner)
                    if isinstance(node, ast.BoolOp):
                        context += ((type(node.op).__name__, render(child)),)
                    if isinstance(child, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
                        context += (("unreachable",),)

    yield from walk(scope, (), None)


def bounds(node, names):
    if isinstance(node, ast.arguments):
        args = [*node.posonlyargs, *node.args]
        pairs = zip(reversed(args), reversed(node.defaults))
        for arg, value in (*pairs, *zip(node.kwonlyargs, node.kw_defaults)):
            if value and arg.arg in TOLERANCES:
                yield arg.arg, value
    elif isinstance(node, ast.Call):
        if ast.unparse(node.func).split(".")[-1] in POSITIONAL:
            yield from zip(("rtol", "atol"), node.args[2:4])
        for arg in node.keywords:
            if arg.arg in TOLERANCES:
                yield arg.arg, arg.value
            elif arg.arg is None and isinstance(mapping := resolve(arg.value, names), ast.Dict):
                for key, value in zip(mapping.keys, mapping.values):
                    if literal(key) in TOLERANCES:
                        yield literal(key), value


def bindings(scope, outer):
    """Track direct local constants. Ignore ambiguous writes and never evaluate calls."""
    names = outer.copy()
    writes = Counter(
        n.id
        for n, _, _ in expressions(scope)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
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
            if (
                number(value) is not None
                or isinstance(value, (ast.List, ast.Tuple, ast.Dict))
                or nonfinite(value)
            ):
                names[target.id] = value
    return names


def resolve(node, names):
    if isinstance(node, ast.Name):
        return names.get(node.id, node)
    if isinstance(node, ast.Subscript) and (key := literal(node.slice)):
        mapping = resolve(node.value, names)
        if isinstance(mapping, ast.Dict):
            for dict_key, value in reversed(list(zip(mapping.keys, mapping.values))):
                if literal(dict_key) == key:
                    return value
    return node


def nonfinite(node):
    if isinstance(node, ast.UnaryOp):
        return nonfinite(node.operand)
    if isinstance(node, ast.Constant) and isinstance(node.value, float):
        return not math.isfinite(node.value)
    if isinstance(node, ast.Name):
        return node.id.lower() in {"inf", "infinity", "nan"}
    if isinstance(node, ast.Attribute):
        return node.attr.lower() in {"inf", "infinity", "nan"}
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "float" and len(node.args) == 1:
        return (literal(node.args[0]) or "").strip().lower().lstrip("+-") in {
            "inf",
            "infinity",
            "nan",
        }
    return False


def parameter_range(node, names):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
        args = [number(resolve(arg, names)) for arg in node.args]
        if 1 <= len(args) <= 3 and all(type(n) is int for n in args):
            if len(args) < 3 or args[2] != 0:
                return range(*args)
    return None


def covers(new, old):
    """Check the endpoints and stride without materializing the ranges."""
    return not old or (old[0] in new and old[-1] in new and (old[0] == old[-1] or old[1] in new))


class Operands(ast.NodeTransformer):
    """Compare operands independently of bounds, which have their own ordering."""

    def visit_Call(self, node):
        if ast.unparse(node.func).split(".")[-1] in POSITIONAL:
            del node.args[2:4]
        node.keywords = [kw for kw in node.keywords if kw.arg not in TOLERANCES]
        return self.generic_visit(node)


def operands(node, render):
    return ast.unparse(Operands().visit(parse(render(node))))


def scale(node, names, render):
    """Factor products and numeric divisors without executing candidate code."""
    coefficient = Fraction(1)
    factors = []

    def factor(expr):
        nonlocal coefficient
        expr = resolve(expr, names)
        value = number(expr)
        if value is not None and abs(value) != float("inf"):
            coefficient *= Fraction(str(value))
        elif isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
            factor(expr.left)
            factor(expr.right)
        elif (
            isinstance(expr, ast.BinOp)
            and isinstance(expr.op, ast.Div)
            and (divisor := number(resolve(expr.right, names)))
            and abs(divisor) != float("inf")
        ):
            coefficient /= Fraction(str(divisor))
            factor(expr.left)
        else:
            factors.append(render(expr))

    factor(node)
    return tuple(sorted(factors)), coefficient


def assignments(node):
    """Share qualified writes between collection and helper binding checks."""
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and node.value:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            yield ast.unparse(target), node.value
    elif (
        isinstance(node, ast.Call)
        and ast.unparse(node.func).split(".")[-1] == "setattr"
        and len(node.args) == 3
    ):
        obj, attr, value = node.args
        yield f"{ast.unparse(obj)}.{literal(attr) or '*'}", value


def helper_bindings(scope):
    """Record possible shadows, including imports, parameters and qualified writes."""
    result = defaultdict(Counter)
    for node, _, _ in expressions(scope):
        if node is not scope and isinstance(node, DEFINITIONS):
            result[node.name]["definition"] += 1
        elif isinstance(node, ast.arg):
            result[node.arg]["argument"] += 1
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for name, target in imports(node, ""):
                result[name][target] += 1
        elif isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Store):
            result[ast.unparse(node)]["store"] += 1
        elif isinstance(node, ast.ExceptHandler) and node.name:
            result[node.name]["handler"] += 1
        for target, value in assignments(node):
            result[target][ast.unparse(value)] += 1
    return result


def mutation_targets(node):
    """Keep the entire write for comparison, including its new value."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in MUTATORS:
            yield node.func.value
    elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            yield node.target
        targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
        for target in targets:
            for part in ast.walk(target):
                if isinstance(part, ast.Subscript) and not isinstance(part.ctx, ast.Load):
                    yield part.value


@dataclass
class Obligations:
    counts: dict = field(default_factory=lambda: defaultdict(Counter))
    execution: Counter = field(default_factory=Counter)
    limits: dict = field(default_factory=lambda: defaultdict(Counter))
    helpers: dict = field(default_factory=dict)
    calls: dict = field(default_factory=lambda: defaultdict(list))
    generator: bool = False
    sites: dict = field(default_factory=dict)
    module_calls: list = field(default_factory=list)
    sources: set = field(default_factory=set)
    case_sources: set = field(default_factory=set)
    mutations: list = field(default_factory=list)
    globals: set = field(default_factory=set)

    def record(self, kind, value, path):
        self.counts[kind][value] += 1
        self.execution[kind, value, path] += 1


def obligations(scope, outer, render, local, visible, tolerance_dicts):
    """Record normalized expressions. Ignore locations, messages and formatting."""
    result = Obligations()
    facts = result.counts
    names = bindings(scope, outer)
    managers = set()
    awaited = set()
    for node, path, owner in expressions(scope, render, names, visible):
        if isinstance(node, ast.Global):
            result.globals.update(node.names)
        for target in mutation_targets(node):
            while isinstance(target, ast.Subscript):
                target = target.value
            if isinstance(target, ast.Name):
                result.mutations.append((target.id, path, render(node)))
        for target, value in assignments(node):
            if target.split(".")[-1] == "__test__" and not (
                isinstance(value, ast.Constant) and value.value is True
            ):
                facts["disabled collection"][target] += 1
        if isinstance(node, ast.Await):
            awaited.add(node.value)
        elif isinstance(node, (ast.Yield, ast.YieldFrom)):
            result.generator = True
        elif isinstance(node, ast.withitem):
            managers.add(node.context_expr)
        elif isinstance(node, ast.Assert):
            expr = node.test
            for part in ast.walk(expr):
                if isinstance(part, ast.Compare):
                    lefts = [part.left, *part.comparators[:-1]]
                    for left, op, right in zip(lefts, part.ops, part.comparators):
                        if (
                            isinstance(op, (ast.Eq, ast.Is, ast.LtE, ast.GtE))
                            and ast.dump(left) == ast.dump(right)
                            and not any(isinstance(n, ast.Call) for n in ast.walk(right))
                        ):
                            facts["vacuous comparison"][render(part)] += 1
                        if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) and any(
                            nonfinite(resolve(n, names))
                            for operand in (left, right)
                            for n in ast.walk(operand)
                        ):
                            facts["nonfinite bound"][render(part)] += 1
                if (
                    isinstance(part, ast.Call)
                    and ast.unparse(part.func).split(".")[-1] == "isfinite"
                ):
                    facts["finite check"][render(part)] += 1
            if (
                isinstance(expr, ast.Compare)
                and len(expr.ops) == 1
                and isinstance(expr.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE))
            ):
                op = expr.ops[0]
                upper = isinstance(op, (ast.Lt, ast.LtE))
                inclusive = isinstance(op, (ast.LtE, ast.GtE))
                # Keep the direction for comparison changes. Strictness is part of
                # the ordered bound, so a tightening keeps the same identity.
                site = f"({operands(expr.left, render)})" + (" <= ..." if upper else " >= ...")
                symbols, value = scale(expr.comparators[0], names, render)
                key = "upper bound" if upper else "lower bound"
                result.limits[key, site, path][symbols, value if upper else -value, inclusive] += 1
                result.record("assert", site, path)
            else:
                result.record("assert", operands(expr, render), path)
        elif isinstance(node, ast.Attribute) and node.attr in {"slow", "skip", "skipif", "xfail"}:
            if ast.unparse(node.value).split(".")[-1] == "mark":
                facts["mark"][node.attr] += 1
        elif isinstance(node, ast.ExceptHandler):
            if isinstance(node.body[0], (ast.Pass, ast.Return, ast.Continue)):
                facts["silenced exception"][ast.unparse(node.type) if node.type else "*"] += 1
        elif isinstance(node, ast.Return):
            facts["return"][render(node)] += 1
        elif isinstance(node, ast.Call):
            name = ast.unparse(node.func).split(".")[-1]
            for kw in node.keywords:
                if kw.arg is None and isinstance(kw.value, ast.Name):
                    if kw.value.id in tolerance_dicts:
                        result.sources.add(kw.value.id)
            site = operands(node, render)
            if owner is not None and owner is not node:
                site = (operands(owner, render), site)
            result.sites[site] = render(node.func)
            if isinstance(node.func, ast.Name) and local.get(name) == {"definition": 1}:
                result.calls[name].append((path, node in awaited))
            elif (
                isinstance(node.func, ast.Name)
                and name not in local
                and visible.get(name) == {"definition": 1}
            ):
                result.module_calls.append((name, site, path, node in awaited))
            if name.startswith("assert_"):
                result.record("check", site, path)
            if name == "raises":
                # Constructing the context manager alone checks nothing.
                mode = "with " if node in managers else ""
                result.record("raises", mode + render(node), path)
            if name.startswith("assert_") or name == "raises":
                target = node.func
                while isinstance(target, (ast.Name, ast.Attribute)):
                    spelling = ast.unparse(target)
                    for key in (spelling, spelling + ".*"):
                        result.helpers[key] = visible.get(key)
                    if isinstance(target, ast.Name):
                        break
                    target = target.value
            if name in {"skip", "skipif", "xfail", "importorskip"}:
                facts[name][ast.unparse(node)] += 1
            if name == "parametrize":
                options = {kw.arg: kw.value for kw in node.keywords}
                label = node.args[0] if node.args else options.get("argnames")
                source = node.args[1] if len(node.args) > 1 else options.get("argvalues")
                if label is None or source is None:
                    continue
                for part in ast.walk(source):
                    if isinstance(part, ast.Name):
                        result.case_sources.add(part.id)
                values = resolve(source, outer)
                if isinstance(values, (ast.List, ast.Tuple)):
                    for value in values.elts:
                        facts["case"][render(label), render(resolve(value, outer))] += 1
                elif (items := parameter_range(values, outer)) is not None:
                    facts["range"][ast.unparse(label), items] += 1
                else:
                    facts["parameter source"][ast.unparse(values)] += 1
        for name, value in bounds(node, names):
            for part in ast.walk(value):
                if isinstance(part, ast.Subscript) and isinstance(part.value, ast.Name):
                    result.sources.add(part.value.id)
            if any(nonfinite(resolve(part, names)) for part in ast.walk(value)):
                facts["nonfinite bound"][render(value)] += 1
            if isinstance(node, ast.Call) and (
                isinstance(value, ast.Subscript) or any(kw.arg is None for kw in node.keywords)
            ):
                if number(resolve(value, names)) is not None:
                    facts["literal tolerance"][name, site] += 1
            # Defaults and decorators see the enclosing scope.
            source = outer if isinstance(node, ast.arguments) else names
            if isinstance(node, ast.arguments):
                site = "default"
            symbols, coefficient = scale(value, source, render)
            result.limits[name, site, path][symbols, coefficient, False] += 1
    return result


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
    return None


def bound_changes(key, before, after, rewritten):
    parameter, site, _ = key
    if parameter not in TOLERANCES and not after:
        # A different check cannot stand in for a finite numerical guarantee.
        if any(not symbols for symbols, _, _ in before):
            yield f"removed finite {parameter} at {site}", True
        return
    if after.total() < before.total():
        yield f"removed explicit {parameter} at {site}", True
        return
    # Match the tightest available bounds first within each symbolic scale.
    # An extra, looser check cannot invalidate one that still holds.
    for symbols in {entry[0] for entry in before}:
        previous = sorted((v, eq) for s, v, eq in before.elements() if s == symbols)
        current = sorted((v, eq) for s, v, eq in after.elements() if s == symbols)
        if any(y > x for x, y in zip(previous, current)):
            direction = "decreased" if parameter == "lower bound" else "increased"
            yield f"{direction} {parameter} at {site}: {symbols}", True
        elif len(current) < len(previous):
            changed = any(token in part for part in symbols for token in rewritten)
            yield f"changed {parameter} at {site}: {symbols}", changed


def loop_coverage(old, new):
    if isinstance(new, (tuple, range)) and not new:
        return False
    if isinstance(old, range) and isinstance(new, range):
        return covers(new, old)
    if isinstance(old, tuple) and isinstance(new, tuple):
        return Counter(old) <= Counter(new)
    return None


def path_coverage(old, new):
    """A removed guard broadens execution. Unknown loop domains need review."""
    if len(new) > len(old):
        return False
    remaining = list(old)
    coverage = True
    for edge in reversed(new):
        if edge in remaining:
            while remaining.pop() != edge:
                pass
        elif remaining and edge[0] == "loop" and remaining[-1][:2] == edge[:2]:
            verdict = loop_coverage(remaining.pop()[2], edge[2])
            if verdict is False:
                return False
            if verdict is None:
                coverage = None
        else:
            return False
    return coverage


def execution_changes(before, after):
    added = after.execution - before.execution
    previous = Counter(path for _, _, path in before.execution.elements())
    current = Counter(path for _, _, path in after.execution.elements())
    for kind, value, path in (before.execution - after.execution).elements():
        matches = [key for key in added if key[:2] == (kind, value)]
        if not matches and current[path] < previous[path] and not after.counts[kind][value]:
            matches = list(added)
        if not matches:
            continue
        # Prefer a provably covering site to an unrelated extra guarded check.
        rank = {True: 0, None: 1, False: 2}
        match = min(matches, key=lambda item: rank[path_coverage(path, item[2])])
        added[match] -= 1
        if not added[match]:
            del added[match]
        coverage = path_coverage(path, match[2])
        if coverage is False:
            yield f"made assertion conditional: {value} under {match[2]}", True
        elif coverage is None:
            yield f"changed loop iterable for {value} under {match[2]}", False


def renamed_sites(before, after):
    """Pair unmatched calls by callee and source order, independently of tolerances."""

    def unmatched(left, right):
        groups = defaultdict(list)
        for site, function in left.items():
            if site not in right:
                groups[function].append(site)
        return groups

    removed = unmatched(before, after)
    added = unmatched(after, before)
    return {
        old: new for function, sites in removed.items() for old, new in zip(sites, added[function])
    }


def limit_changes(before, after, rewritten):
    # Reserve unchanged sites first. A tolerance added elsewhere must not
    # compensate for a relaxation or deletion at an existing operand.
    renamed = renamed_sites(before.sites, after.sites)
    available = dict(after.limits)
    for key in before.limits.keys() & after.limits.keys():
        current = available.pop(key)
        previous = before.limits[key]
        if previous - current:
            yield from bound_changes(key, previous, current, rewritten)

    for key, previous in before.limits.items():
        if key in after.limits:
            continue
        parameter, site, path = key
        target = renamed.get(site, site)
        candidates = [
            other
            for other in available
            if other[:2] == (parameter, target) and path_coverage(path, other[2]) is not False
        ]
        current = Counter()
        if candidates:
            match = min(candidates, key=lambda other: (previous - available[other]).total())
            current = available.pop(match)
            if site != match[1]:
                yield f"changed {parameter} operands: {site} -> {match[1]}", False
        yield from bound_changes(key, previous, current, rewritten)


def changes(before, after, rewritten=()):
    old, new = before.counts, after.counts

    def changed_reference(key):
        return any(token in value for value in (*removed(key), *added(key)) for token in rewritten)

    def removed(key):
        return old[key] - new[key]

    def added(key):
        return new[key] - old[key]

    for key in BLOCKING_DIRECTIVES:
        for value in added(key):
            yield f"added {key}: {value}", True
    yield from execution_changes(before, after)
    for name in sorted(before.helpers.keys() & after.helpers.keys()):
        if before.helpers[name] != after.helpers[name]:
            yield f"changed assertion helper binding: {name}", True
    for label, items in removed("range"):
        if not any(k == label and covers(other, items) for k, other in new["range"]):
            yield f"removed parameter coverage: {label} {items}", True
    for value in removed("case"):
        yield f"removed parameter case: {value}", True
    for key in ("importorskip", "parameter source"):
        if added(key):
            yield f"changed {key}", False
    if added("return"):
        yield "new return path", bool(before.execution or changed_reference("return"))
    for key in ("helper call", "finite check", "literal tolerance"):
        for value in removed(key):
            yield f"removed {key}: {value}", True
    for value in removed("raises"):
        yield f"removed exception expectation: {value}", True
    lost = sum(removed(k).total() for k in ("assert", "check"))
    gained = sum(added(k).total() for k in ("assert", "check"))
    if lost > gained:
        yield "fewer assertions", True
    if removed("check"):
        yield "changed assertion calls", changed_reference("check")
    yield from limit_changes(before, after, rewritten)

    if removed("assert"):
        previous = [parse(value) for value in removed("assert")]
        for value in added("assert"):
            reason = relaxed_assertion(previous, parse(value))
            yield (
                f"{reason or 'changed assertion'}: {value}",
                bool(reason or changed_reference("assert")),
            )


def collect(tree, render):
    module = tree["<module>"]
    constants = bindings(module, {})
    # Augmented assignment invalidates constant resolution but still mutates
    # the module binding. Track its identity separately from its literal value.
    assigned = {key: value for stmt in module.body for key, value in assignments(stmt)}
    tolerance_dicts = {
        key
        for key, value in (assigned | constants).items()
        if isinstance(value, ast.Dict) and any(literal(k) in TOLERANCES for k in value.keys)
    }
    module_names = {}
    sources = set()
    # Resolve the binding seen by a call, independent of import placement.
    # Nested functions inherit their enclosing function's namespace.
    environments = {}
    results = {}
    for name, scope in tree.items():
        parent = name.rpartition(".<locals>.")[0] or "<module>"
        local = helper_bindings(scope)
        visible = environments.get(parent, {}) | local
        environments[name] = visible
        result = obligations(scope, constants, render, local, visible, tolerance_dicts)
        results[name] = result
        outer = module_names.get(parent, assigned.keys())
        module_names[name] = outer if scope is module else (outer - local.keys()) | result.globals
        # Decorators read the outer scope before parameters can shadow it.
        sources.update(result.case_sources & outer)
        sources.update(result.sources & module_names[name])
    # New helpers and fixtures have no previous scope to compare. Keep their
    # writes with the module even when the consumer is in a different scope.
    for name, result in results.items():
        for target, path, write in result.mutations:
            if target in sources and target in module_names[name]:
                results["<module>"].counts["contract mutation"][name, path, write] += 1
    # Keep each direct call as an execution obligation. Comparing the callee
    # separately preserves its checks without expanding recursive call graphs.
    reachable = {name for name, result in results.items() if result.execution}
    while True:
        prior = len(reachable)
        for name, result in results.items():
            if any(child in reachable for child, *_ in result.module_calls) or any(
                f"{name}.<locals>.{child}" in reachable for child in result.calls
            ):
                reachable.add(name)
        if len(reachable) == prior:
            break
    for result in results.values():
        for child, site, path, awaited in result.module_calls:
            if (
                child in reachable
                and not results[child].generator
                and (
                    isinstance(tree[child], ast.FunctionDef)
                    or (isinstance(tree[child], ast.AsyncFunctionDef) and awaited)
                )
            ):
                result.record("helper call", site, path)
    # Project a nested check onto its direct call path, from the inside out.
    # Merely constructing a coroutine or generator never runs its body.
    for name, result in reversed(results.items()):
        parent, separator, child = name.rpartition(".<locals>.")
        if not separator:
            continue
        caller = results[parent]
        paths = [
            path
            for path, awaited in caller.calls[child]
            if not result.generator
            and (
                isinstance(tree[name], ast.FunctionDef)
                or (isinstance(tree[name], ast.AsyncFunctionDef) and awaited)
            )
        ]
        prefix = min(paths, key=len) if paths else (("deferred", child),)
        for (kind, value, path), count in result.execution.items():
            caller.execution[kind, value, prefix + path] += count
        if paths:
            caller.sites.update(result.sites)
            for key, binding in result.helpers.items():
                caller.helpers.setdefault(key, binding)
            for kind in (
                "assert",
                "check",
                "raises",
                "importorskip",
                "helper call",
                *BLOCKING_DIRECTIVES,
            ):
                caller.counts[kind].update(result.counts[kind])
            # A final return completes the helper normally. Retain all earlier
            # exits, even when they return the same value as the final one.
            exits = result.counts["return"].copy()
            last = tree[name].body[-1]
            if isinstance(last, ast.Return):
                exits[render(last)] -= 1
            caller.counts["return"].update(exits)
            for (key, site, path), limits in result.limits.items():
                caller.limits[key, site, prefix + path].update(limits)
    return results


def compare(path, before, after, base=None, head=None):
    old = dict(scopes(ast.parse(before, filename=path)))
    new = dict(scopes(ast.parse(after, filename=path)))
    render_old = render_new = ast.unparse
    rewritten = set()
    display = {}
    if base and head:
        # Use fresh parseable identifiers so candidate text cannot impersonate a binding.
        prefix = "_structax_ref_"
        contents = ast.dump(old["<module>"]) + ast.dump(new["<module>"])
        while prefix in contents:
            prefix += "_"
        tokens = {}
        left = References(base, tokens, prefix, promoted=head)
        right = References(head, tokens, prefix, left)
        left.visit(old["<module>"])
        right.visit(new["<module>"])
        # Preserve unchanged public paths even if their implementation moved.
        # A local binding change or a shadow is a different spelling.
        for spelling in left.sites.keys() & right.sites.keys():
            if left.sites[spelling].keys() != right.sites[spelling].keys():
                for side in (left, right):
                    for token, nodes in side.sites[spelling].items():
                        side.spellings[token].discard(spelling)
                        for node in nodes:
                            side.replacements.pop(id(node))
        right.align_literals(rewritten)
        render_old, render_new = left.render, right.render
        for (module, symbol), token in tokens.items():
            display[token] = symbol if module.startswith("?") else f"{module}.{symbol}"
            # A new symbol in an additional assertion is not an import rewrite.
            if left.spellings[token] and left.spellings[token] != right.spellings[token]:
                rewritten.add(token)
        common = [
            f"{m}.{s}"
            for (m, s), t in tokens.items()
            if t in rewritten and left.spellings[t] and right.spellings[t]
        ]
        if right.literal_moves:
            common.append("string literals")
            for text, marker in right.literal_moves.items():
                display.setdefault(repr(marker), repr(text))
        if common:
            yield Finding(path, "<file>", "equivalent import rewrite: " + ", ".join(common), False)
    previous = collect(old, render_old)
    current = collect(new, render_new)
    for name, scope in previous.items():
        if name not in current:
            if name.split(".")[-1].startswith("test_"):
                yield Finding(path, name, "removed test")
            continue
        for reason, blocking in changes(scope, current[name], rewritten):
            for token, original in display.items():
                reason = reason.replace(token, original)
            yield Finding(path, name, reason, blocking)


def git(*args):
    return subprocess.check_output(["git", *args])


def source(ref, path):
    if git("--literal-pathspecs", "ls-tree", ref, "--", path):
        return git("show", f"{ref}:{path}")
    return b""


RETIREMENT = re.compile(
    r"Retires-Test:\s+(tests/(?:[\w.-]+/)*[\w.-]+\.py)::"
    r"((?:[^\W\d]\w*\.)*test_\w+)\s+#([1-9]\d*)"
)


def retirements(base, head):
    messages = git("log", "--format=%B", f"{base}..{head}").decode(errors="replace")
    for line in messages.splitlines():
        if line.lstrip().startswith("Retires-Test:"):
            match = RETIREMENT.fullmatch(line)
            if match and not {"..", "."}.intersection(match[1].split("/")):
                yield Finding(match[1], match[2], f"retired test #{match[3]}", False)
            else:
                yield Finding("<commit>", "<message>", f"malformed retirement: {line}")


def move_signatures(tree, names):
    """Index the module once even when an entire file is relocated."""
    module = tree["<module>"]
    # Pytest can invoke fixtures by string or implicitly, and import-time
    # statements can mutate cases, tolerances or collection. Preserve the
    # ordered module context even when no test body names these statements.
    context = []
    positions = {}
    dependencies = defaultdict(list)
    for stmt in module.body:
        if isinstance(stmt, DEFINITIONS):
            # Decorators read module state at definition time.
            positions[stmt.name] = len(context)
        if not (
            isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
            and stmt.name.startswith("test_")
            and not any(
                isinstance(node, (ast.Name, ast.Attribute))
                and ast.unparse(node).split(".")[-1] == "fixture"
                for decorator in stmt.decorator_list
                for node in ast.walk(decorator)
            )
        ):
            context.append(ast.dump(stmt))
        for key in writes(stmt):
            dependencies[key].append(stmt)
    bindings = helper_bindings(module)
    module_context = tuple(context)
    return {
        name: (module_context, positions.get(name.split(".")[0]), signature)
        for name in sorted(names)
        if name.split(".")[-1].startswith("test_")
        and (signature := move_signature(tree, name, dependencies, bindings)) is not None
    }


def move_signature(tree, name, dependencies, module_bindings):
    """Require identical executable syntax and the same reachable module bindings."""
    test = tree[name]
    if not isinstance(test, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    module = tree["<module>"]
    owners = [module]
    parent = ""
    for part in name.split(".")[:-1]:
        parent = f"{parent}.{part}" if parent else part
        if not part.startswith("Test") or not isinstance(tree[parent + "."], ast.ClassDef):
            return None
        owners.append(tree[parent + "."])
    context = []
    pending = [test]
    for owner in owners:
        bindings = module_bindings if owner is module else helper_bindings(owner)
        if "__test__" in bindings or any(k.endswith(".__test__") for k in bindings):
            return None
        if isinstance(owner, ast.ClassDef):
            if "__init__" in bindings or "__new__" in bindings:
                return None
            # Preserve class markers, fixtures and methods reached through self.
            members = [
                stmt
                for stmt in owner.body
                if not (isinstance(stmt, DEFINITIONS) and stmt.name.startswith("test_"))
            ]
            parts = [*owner.decorator_list, *owner.bases, *owner.keywords, *members]
            pending.extend(parts)
            context.append(tuple(map(ast.dump, parts)))
    if bindings[test.name] != {"definition": 1}:
        return None
    seen = set()
    required = {"pytestmark", "setup_module", "setup_function"}
    required.update(arg.arg for arg in ast.walk(test.args) if isinstance(arg, ast.arg))
    while pending:
        node = pending.pop()
        required.update(n.id for n in ast.walk(node) if isinstance(n, ast.Name))
        for key in sorted(required - seen):
            seen.add(key)
            for definition in dependencies[key]:
                pending.append(definition)
                context.append(ast.dump(definition))
    normalized = deepcopy(test)
    normalized.name = "test_moved"
    return ast.dump(normalized), tuple(context)


def required_entries(data):
    """Index literal cases and generator clauses without executing either script."""
    tree = ast.parse(data)
    constants = {}
    entries = set()

    def record(group, values):
        if isinstance(values, (ast.Set, ast.List, ast.Tuple)):
            for item in values.elts:
                record_item(group, item)
        elif isinstance(values, ast.BinOp) and isinstance(values.op, ast.BitOr):
            record(group, values.left)
            record(group, values.right)
        else:
            record_item(group, values)

    def record_item(group, item):
        refs = {n.id for n in ast.walk(item) if isinstance(n, ast.Name)}
        bindings = tuple((key, constants[key]) for key in sorted(refs & constants.keys()))
        entries.add((group, ast.unparse(item), bindings))

    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            constants[stmt.name] = ast.unparse(stmt)
        for key, value in assignments(stmt):
            if key == "REQUIRED":
                if isinstance(value, ast.Dict):
                    for group, cases in zip(value.keys, value.values):
                        record(ast.unparse(group) if group else "**", cases)
                else:
                    record(key, value)
            elif key.startswith("REQUIRED["):
                record(key, value)
            else:
                constants[key] = ast.unparse(value)
    return entries


# Pytest defaults plus the unconditional cache directory exclusion.
EXCLUDED_DIRS = (
    "*.egg",
    ".*",
    "_darcs",
    "build",
    "CVS",
    "dist",
    "node_modules",
    "venv",
    "{arch}",
    "__pycache__",
)


def collection_patterns(head):
    config = tomllib.loads(source(head, "pyproject.toml").decode())
    pytest = config.get("tool", {}).get("pytest", {})
    options = pytest.get("ini_options", pytest)
    patterns = options.get("norecursedirs", [])
    if isinstance(patterns, str):
        patterns = patterns.split()
    return (*EXCLUDED_DIRS, *patterns)


def collection_files(ref):
    """Index fixture scopes and virtual environment markers without checking out code."""
    entries = git("ls-tree", "-rz", ref, "--", "tests", "conftest.py")
    files = {}
    for entry in entries.split(b"\0"):
        if entry:
            metadata, path = entry.split(b"\t", 1)
            if path.endswith((b"conftest.py", b"pyvenv.cfg", b"conda-meta/history")):
                files[Path(path.decode())] = metadata
    return files


def fixture_scope(path, files):
    return tuple(
        (parent, files[config])
        for parent in Path(path).parents
        if (config := parent / "conftest.py") in files
    )


def collected_path(path, patterns, files):
    target = Path(path)
    for directory in target.parents:
        if directory / "pyvenv.cfg" in files or directory / "conda-meta/history" in files:
            return False
        if any(fnmatchcase(directory.name, p) or directory.match(p) for p in patterns):
            return False
    return target.match("test_*.py")


def inspect_trees(base, head):
    base, head = (
        git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()
        for ref in (base, head)
    )
    catalogs = Catalog(base), Catalog(head)
    retired = {}
    for declaration in retirements(base, head):
        if declaration.blocking:
            yield declaration
            continue
        path, name = declaration.path, declaration.scope
        if name in dict(scopes(ast.parse(source(head, path)))):
            yield Finding(path, name, "retired test still exists")
        elif name not in dict(scopes(ast.parse(source(base, path)))):
            yield Finding(path, name, "retirement absent from both trees", False)
        else:
            retired[path, name] = declaration

    patterns = collection_patterns(head)
    old_files, new_files = collection_files(base), collection_files(head)
    destinations = defaultdict(list)
    new_modules = {}
    deletions = []
    paths = git("diff", "--name-only", "--no-renames", "-z", base, head, "--")
    for path in sorted(filter(None, paths.decode().split("\0"))):
        if path.startswith(
            ("scripts/", ".github/", "tests/support/", "tests/architecture/", "lean/")
        ) or path in {"tests/conftest.py", "pyproject.toml"}:
            yield Finding(path, "<file>", "changed review surface", False)
        if path == "scripts/check_test_results.py":
            removed = required_entries(source(base, path)) - required_entries(source(head, path))
            for group, entry, refs in sorted(removed):
                yield Finding(path, "REQUIRED", f"removed REQUIRED {group}: {entry} {refs}", False)
        if not path.startswith("tests/") or not path.endswith(".py"):
            continue
        before, after = source(base, path), source(head, path)
        old, new = (dict(scopes(ast.parse(data))) for data in (before, after))
        removed = move_signatures(old, old.keys() - new.keys())
        if collected_path(path, patterns, new_files):
            for name, signature in move_signatures(new, new.keys() - old.keys()).items():
                destinations[fixture_scope(path, new_files), signature].append((path, name))
        if not before:
            new_modules[path] = after
            continue
        for finding in compare(path, before, after, *catalogs):
            if finding.reason != "removed test":
                yield finding
            elif (path, finding.scope) in retired:
                yield retired[path, finding.scope]
            else:
                deletions.append((finding, removed.get(finding.scope)))
    for finding, signature in deletions:
        matches = destinations[fixture_scope(finding.path, old_files), signature]
        if matches:
            target, name = matches.pop()
            # A byte-identical module move carries its existing mutations with it.
            if target in new_modules and new_modules[target] == source(base, finding.path):
                del new_modules[target]
            yield Finding(finding.path, finding.scope, f"moved test to {target}::{name}", False)
        else:
            yield finding
    for path, after in new_modules.items():
        yield from compare(path, b"", after, *catalogs)


def summary(title, findings):
    blocked = sum(f.blocking for f in findings)
    details = escape("\n".join(map(str, findings)))
    return (
        f"### {title}\n\n{blocked} potential regressions, "
        f"{len(findings) - blocked} review notes.\n\n<pre>{details}</pre>\n\n"
    )


DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def literal(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def writes(node):
    """Include conditional and implicit bindings, stopping at nested scopes."""
    if isinstance(node, DEFINITIONS):
        yield node.name
        for part in node.decorator_list:
            yield from writes(part)
        if not isinstance(node, ast.ClassDef):
            yield from writes(node.args)
        return
    if isinstance(node, ast.alias):
        yield node.asname or node.name.split(".")[0]
    elif isinstance(node, (ast.Global, ast.Nonlocal)):
        yield from node.names
    elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
        yield node.name
    elif isinstance(node, ast.MatchMapping) and node.rest:
        yield node.rest
    elif isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)) and not isinstance(
        node.ctx, ast.Load
    ):
        while isinstance(node, (ast.Attribute, ast.Subscript)):
            node = node.value
        if isinstance(node, ast.Name):
            yield node.id
        else:
            yield from writes(node)
        return
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in {"exec", "eval", "globals", "locals", "vars"}:
            yield "*"
        if node.func.id in {"setattr", "delattr"} and node.args:
            target = node.args[0]
            yield target.id if isinstance(target, ast.Name) else "*"
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if isinstance(node.func.value, ast.Name) and node.func.value.id in {
            "_EXPORTS",
            "_NAMESPACES",
        }:
            yield node.func.value.id
    for child in ast.iter_child_nodes(node):
        yield from writes(child)


def imports(statement, package):
    """A None symbol denotes a module, distinct from a definition in it."""
    if isinstance(statement, ast.Import):
        for item in statement.names:
            name = item.asname or item.name.split(".")[0]
            yield name, (item.name if item.asname else name, None)
    elif isinstance(statement, ast.ImportFrom):
        try:
            module = resolve_name("." * statement.level + (statement.module or ""), package)
        except ImportError:
            return
        for item in statement.names:
            yield item.asname or item.name, (module, item.name)


def loader(node, helpers):
    """Recognize only literal Structax loaders, including their named helpers."""
    if isinstance(node, ast.Name):
        return helpers.get(node.id)
    if isinstance(node, ast.Lambda) and not list(ast.iter_child_nodes(node.args)):
        node = node.body
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id == "_operator_exports" and len(node.args) == 1:
            node = node.args[0]
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_import_module"
            and len(node.args) == 2
            and not node.keywords
            and isinstance(node.args[1], ast.Name)
            and node.args[1].id == "__name__"
            and (path := literal(node.args[0]))
            and path.startswith(".")
            and all(part.isidentifier() for part in path[1:].split("."))
        ):
            return "structax" + path
    return None


def lazy_exports(table, value, helpers):
    if isinstance(value, ast.Dict):
        for key, target in zip(value.keys, value.values):
            if not (name := literal(key)):
                yield "*", None
                return
            module = loader(target, helpers)
            yield name, (module, name if table == "_EXPORTS" else None) if module else None
    elif table == "_EXPORTS" and isinstance(value, ast.DictComp):
        # {name: load for load, names in (...) for name in names.split()}
        if len(value.generators) != 2:
            return
        first, second = value.generators
        if (
            ast.unparse(value.key) != "name"
            or ast.unparse(value.value) != "load"
            or ast.unparse(first.target) != "(load, names)"
            or ast.unparse(second.target) != "name"
            or ast.unparse(second.iter) != "names.split()"
            or first.ifs
            or second.ifs
            or not isinstance(first.iter, ast.Tuple)
        ):
            return
        for pair in first.iter.elts:
            if not isinstance(pair, ast.Tuple) or len(pair.elts) != 2:
                yield "*", None
                return
            target, names = pair.elts
            if not (text := literal(names)):
                yield "*", None
                return
            module = loader(target, helpers)
            for name in text.split():
                yield name, (module, name) if module else None


class Catalog:
    """Read reachable modules lazily from one immutable Git tree."""

    def __init__(self, ref):
        self.ref = ref

    @cache
    def exports(self, module):
        if module != "structax" and not module.startswith("structax."):
            return {}
        path = "src/" + module.replace(".", "/")
        package = module
        data = source(self.ref, path + "/__init__.py")
        if not data:
            package = module.rpartition(".")[0]
            data = source(self.ref, path + ".py")
        tree = ast.parse(data, filename=path)
        body = [
            stmt
            for stmt in tree.body
            if not (
                isinstance(stmt, ast.If)
                and not stmt.orelse
                and ast.unparse(stmt.test) == "TYPE_CHECKING"
            )
        ]
        counts = Counter(name for stmt in body for name in writes(stmt))
        if "*" in counts:
            return {}
        exports = {}
        helpers = {}
        tables = {}
        public = None
        explicit = set()
        for stmt in body:
            if isinstance(stmt, ast.ImportFrom):
                explicit.update(item.asname for item in stmt.names if item.asname)
            for name, target in imports(stmt, package):
                if target != (module, name):
                    exports[name] = target
            if isinstance(stmt, DEFINITIONS):
                if (
                    exports.get("overload") == ("typing", "overload")
                    and counts["overload"] == 1
                    and [ast.unparse(d) for d in stmt.decorator_list] == ["overload"]
                    and len(stmt.body) == 1
                    and ast.unparse(stmt.body[0]) == "..."
                    and isinstance(stmt, ast.FunctionDef)
                ):
                    # A typing stub is never a terminal definition.
                    counts[stmt.name] -= 1
                    continue
                exports[stmt.name] = (module, stmt.name)
                if (
                    module == "structax"
                    and counts[stmt.name] == 1
                    and isinstance(stmt, ast.FunctionDef)
                    and not stmt.decorator_list
                    and isinstance(stmt.body[-1], ast.Return)
                ):
                    if sum(isinstance(n, ast.Return) for n in ast.walk(stmt)) == 1:
                        helpers[stmt.name] = loader(stmt.body[-1].value, {})
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target = stmt.targets[0]
                if not isinstance(target, ast.Name):
                    continue
                if target.id in {"_EXPORTS", "_NAMESPACES"} and module == "structax":
                    tables[target.id] = stmt.value
                elif target.id == "__all__" and isinstance(stmt.value, (ast.List, ast.Tuple)):
                    public = {literal(item) for item in stmt.value.elts}
                elif (
                    isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id in {"Property", "matrix_function"}
                    and exports.get(stmt.value.func.id) == (module, stmt.value.func.id)
                    and counts[stmt.value.func.id] == 1
                    and stmt.value.args
                    and literal(stmt.value.args[0]) == target.id
                ):
                    # These factories declare a named value at this module's binding.
                    exports[target.id] = (module, target.id)
                elif module == "structax.api.defaults":
                    if (
                        isinstance(stmt.value, ast.Call)
                        and ast.unparse(stmt.value.func) == "Library.compose"
                    ):
                        exports[target.id] = (module, target.id)
                    elif ast.unparse(stmt.value) in {
                        "default_library.rules",
                        "default_library.codecs",
                    }:
                        exports[target.id] = (module, target.id)
        # __all__ alone cannot prove a binding. Follow explicit re-exports only.
        exports = {
            name: target
            for name, target in exports.items()
            if counts[name] == 1
            and (
                name == "_import_module"
                or not public
                or name in public
                or name in explicit
                or target[0] == module
            )
        }
        if counts["_import_module"] and exports.get("_import_module") != (
            "importlib",
            "import_module",
        ):
            return exports
        for table, value in tables.items():
            if counts[table] == 1:
                for name, target in lazy_exports(table, value, helpers):
                    if name == "*":
                        return {}
                    counts[name] += 1
                    if target:
                        exports[name] = target
        return {name: target for name, target in exports.items() if counts[name] == 1}

    def resolve(self, module, symbol):
        seen = set()
        while symbol is not None:
            key = module, symbol
            target = self.exports(module).get(symbol)
            if not target or key in seen:
                return None
            if target == key:
                return key
            seen.add(key)
            module, symbol = target
        return module, None


QUALIFIED = re.compile(r"\bstx(\\?\.)(\w+)\1(\w+)\b")


class References(ast.NodeVisitor):
    """Index substitutions without modifying the AST used by the detectors."""

    def __init__(self, catalog, tokens, prefix, base=None, promoted=None):
        self.catalog = catalog
        self.tokens = tokens
        self.prefix = prefix
        self.base = base
        self.promoted = promoted
        self.names = {}
        self.enclosing = {}
        self.declarations = {}
        self.replacements = {}
        self.spellings = defaultdict(set)
        self.sites = defaultdict(lambda: defaultdict(list))
        self.literals = defaultdict(list)
        self.literal_moves = {}

    def scope(self, node):
        outer, enclosing = self.names, self.enclosing
        body = [node.body] if isinstance(node, ast.Lambda) else node.body
        counts = Counter(name for stmt in body for name in writes(stmt))
        if isinstance(node, (*DEFINITIONS, ast.Lambda)):
            for decorator in getattr(node, "decorator_list", ()):
                self.visit(decorator)
            if not isinstance(node, ast.ClassDef):
                self.visit(node.args)
                counts.update(arg.arg for arg in ast.walk(node.args) if isinstance(arg, ast.arg))
        # A class namespace is visible to decorators, but is not a closure for methods.
        self.names = {k: v for k, v in enclosing.items() if not counts[k]}
        declarations = self.declarations
        self.declarations = declarations.copy()
        if "*" in counts:
            self.names = {}
        for stmt in body:
            for name, target in imports(stmt, ""):
                if target[0].split(".")[0] == "structax":
                    self.declarations[name] = target
                if counts[name] == 1 and "*" not in counts:
                    self.names[name] = (target, stmt.lineno)
        if not isinstance(node, ast.ClassDef):
            self.enclosing = self.names
        for stmt in body:
            self.visit(stmt)
        self.names, self.enclosing = outer, enclosing
        self.declarations = declarations

    visit_Module = visit_ClassDef = visit_Lambda = scope
    visit_FunctionDef = visit_AsyncFunctionDef = scope

    def substitute(self, node, key, binding):
        token = self.tokens.setdefault(key, f"{self.prefix}{len(self.tokens)}_")
        spelling = binding, ast.unparse(node)
        self.spellings[token].add(spelling)
        self.sites[spelling][token].append(node)
        self.replacements[id(node)] = ast.Name(id=token, ctx=ast.Load())

    def resolve(self, module, symbol):
        key = self.catalog.resolve(module, symbol)
        # Existing package submodules can be imported before promotion into
        # _NAMESPACES. Never infer a new namespace on the candidate side.
        if self.base is None and not key and module == "structax" and symbol:
            child = f"{module}.{symbol}"
            promoted = self.promoted.resolve(module, symbol)
            if promoted == (child, None) and self.catalog.exports(child):
                return child, None
        return key

    def visit_Attribute(self, node):
        root = node
        parts = []
        while isinstance(root, ast.Attribute):
            parts.append(root.attr)
            root = root.value
        if isinstance(root, ast.Name) and root.id in self.names and isinstance(node.ctx, ast.Load):
            target, line = self.names[root.id]
            if line < node.lineno and target[0].split(".")[0] == "structax":
                key = self.resolve(*target)
                for part in reversed(parts):
                    if not key or key[1] is not None:
                        break
                    key = self.resolve(key[0], part)
                else:
                    if key and key[1] is not None:
                        self.substitute(node, key, target)
                        return
        if isinstance(node, ast.Name) and node.id in self.declarations:
            # Preserve both spelling and import source when identity is unknown.
            # An unchanged local name must not hide an unprovable provider swap.
            target = self.declarations[node.id]
            self.substitute(node, (f"?{target}", node.id), (target, "unresolved"))
        self.generic_visit(node)

    visit_Name = visit_Attribute

    def visit_keyword(self, node):
        if node.arg == "match" and literal(node.value):
            if "pytest" not in self.names or self.names["pytest"][0] != ("pytest", None):
                return
        self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, str) and "stx" in node.value:
            self.literals[node.value].append(node)

    def visit_JoinedStr(self, node):
        # Literal fragments of f-strings are not standalone string literals.
        for part in node.values:
            if isinstance(part, ast.FormattedValue):
                self.visit(part)

    def align_literals(self, rewritten):
        """Pair whole literals, preserving existing qualified names on either side."""

        def shorten(match):
            dot, namespace, symbol = match.groups()
            old = self.base.catalog.resolve("structax", symbol)
            module = self.catalog.resolve("structax", namespace)
            if old and old[1] and module and module[1] is None:
                if self.catalog.resolve(module[0], symbol) == old:
                    return "stx" + dot + symbol
            return match[0]

        # Match identical literals first. Use a shared, fresh marker for the whole
        # string only when removing proven insertions recovers a base literal.
        for text in self.literals.keys() - self.base.literals.keys():
            if not QUALIFIED.search(text):
                continue
            original = QUALIFIED.sub(shorten, text)
            if original == text or original not in self.base.literals:
                rewritten.add(repr(text))
                continue
            marker = self.literal_moves.setdefault(
                original, f"{self.prefix}literal_{len(self.literal_moves)}_"
            )
            self.literal_moves[text] = marker
            rewritten.add(marker)
        # A removed mention must not evade comparison by dropping the name entirely.
        for text in self.base.literals.keys() - self.literals.keys() - self.literal_moves.keys():
            for name in re.findall(r"\bstx\\?\.(\w+)", text):
                if self.base.catalog.resolve("structax", name) and not self.catalog.resolve(
                    "structax", name
                ):
                    rewritten.add(repr(text))
                    break
        for side in (self.base, self):
            for text, marker in self.literal_moves.items():
                for node in side.literals.get(text, ()):
                    side.replacements[id(node)] = ast.Constant(value=marker)

    def render(self, node):
        return ast.unparse(deepcopy(node, self.replacements.copy()))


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
