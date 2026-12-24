"""Compare test obligations in two Git trees without importing either tree.

Run the copy from the base commit. A failure identifies a removed obligation
or a potential relaxation to resolve before merging. Review notes cover
changes for which syntax alone cannot establish the direction of the change.
"""

import argparse
import ast
import re
import subprocess
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from functools import cache
from html import escape
from importlib.util import resolve_name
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


def obligations(scope, outer, render=ast.unparse):
    """Record normalized expressions. Ignore locations, messages and formatting."""
    facts = defaultdict(Counter)
    names = bindings(scope, outer)
    for node in expressions(scope):
        if isinstance(node, ast.Assert):
            facts["assert"][render(node.test)] += 1
        elif isinstance(node, ast.If):
            for child in ast.walk(node):
                if isinstance(child, ast.Assert):
                    facts["conditional"][render(child.test)] += 1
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
            if name.startswith("assert_"):
                facts["check"][render(node)] += 1
            if name in {"skip", "skipif", "xfail", "importorskip", "raises"}:
                facts[name][render(node) if name == "raises" else ast.unparse(node)] += 1
            if name == "parametrize" and len(node.args) >= 2:
                values = node.args[1]
                if isinstance(values, (ast.List, ast.Tuple)):
                    for value in values.elts:
                        facts["case"][render(value)] += 1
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


def changes(old, new, rewritten=()):
    def changed_reference(key):
        return any(token in value for value in (*removed(key), *added(key)) for token in rewritten)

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
        yield "new return path", bool(old["assert"] or old["check"] or changed_reference("return"))
    for value in removed("raises"):
        yield f"removed exception expectation: {value}", True
    lost = sum(removed(k).total() for k in ("assert", "check"))
    gained = sum(added(k).total() for k in ("assert", "check"))
    if lost > gained:
        yield "fewer assertions", True
    if removed("check"):
        yield "changed assertion calls", changed_reference("check")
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
            yield (
                f"{reason or 'changed assertion'}: {value}",
                bool(reason or changed_reference("assert")),
            )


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
    old_globals = bindings(old["<module>"], {})
    new_globals = bindings(new["<module>"], {})
    for name, scope in old.items():
        if name not in new:
            if name.split(".")[-1].startswith("test_"):
                yield Finding(path, name, "removed test")
            continue
        for reason, blocking in changes(
            obligations(scope, old_globals, render_old),
            obligations(new[name], new_globals, render_new),
            rewritten,
        ):
            for token, original in display.items():
                reason = reason.replace(token, original)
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
    catalogs = Catalog(base), Catalog(head)
    paths = git("diff", "--name-only", "--no-renames", "-z", base, head, "--")
    for path in sorted(filter(None, paths.decode().split("\0"))):
        if path.startswith(
            ("scripts/", ".github/", "tests/support/", "tests/architecture/", "lean/")
        ) or path in {"tests/conftest.py", "pyproject.toml"}:
            yield Finding(path, "<file>", "changed review surface", False)
        if path.startswith("tests/") and path.endswith(".py"):
            yield from compare(path, source(base, path), source(head, path), *catalogs)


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
                    if isinstance(stmt.value, ast.Call) and ast.unparse(stmt.value.func) in {
                        "Library.compose",
                        "Rules.compose",
                    }:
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
    parser.add_argument("head", nargs="?")
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--earlier", help="Report the migration before the enforcement baseline")
    args = parser.parse_args()
    if ".." in args.base:
        base, _, head = args.base.partition("..")
        if args.head is not None or not base or not head or head.startswith(".") or ".." in head:
            parser.error("expected BASE..HEAD or separate BASE and HEAD revisions")
        args.base, args.head = base, head
    elif args.head is None:
        args.head = "HEAD"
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
