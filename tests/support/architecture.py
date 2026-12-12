"""Standard-library checks shared by CI and the local architecture hook."""

import ast
from collections import Counter
from graphlib import TopologicalSorter
from importlib.util import resolve_name

FRAMEWORKS = {"torch", "jax", "jaxlib", "scipy", "cupy", "tensorflow"}
CORE = {"planner", "egraph", "ir"}
BOUNDARIES = {"backends", "interop"}
FOUNDATION = {"fields", "errors", "limits", "result"}


def qualified(node, bindings):
    if isinstance(node, ast.Name):
        return bindings.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        return f"{qualified(node.value, bindings)}.{node.attr}"
    return ""


def dynamic_import(node, bindings, package, module):
    """Resolve literal importlib and builtin imports, including relative aliases."""
    if not isinstance(node, ast.Call):
        return None
    target = qualified(node.func, bindings)
    if target not in {"importlib.import_module", "__import__", "builtins.__import__"}:
        return None
    if not node.args or not isinstance(node.args[0], ast.Constant):
        return "<computed>"
    name = node.args[0].value
    if not isinstance(name, str):
        return "<computed>"
    if name.startswith(".") and len(node.args) >= 2:
        base = node.args[1]
        if isinstance(base, ast.Constant):
            package = base.value
        elif isinstance(base, ast.Name) and base.id == "__name__":
            package = module
    return resolve_name(name, package)


def family_order(requires, observed):
    """Check the declared direct graph before deriving a deterministic load order."""
    if requires.keys() != observed.keys():
        raise ValueError(f"Missing or stale families: {requires.keys() ^ observed.keys()}")
    for name, targets in requires.items():
        if set(targets) - requires.keys():
            raise ValueError(f"Unknown dependency of {name}")
        if set(targets) != observed[name]:
            raise ValueError(
                f"Wrong direct dependencies of {name}: {set(targets) ^ observed[name]}"
            )
    return tuple(TopologicalSorter(requires).static_order())


def concrete_types(modules):
    """Discover concrete descendants rather than maintaining a list of family names."""
    bases = {"Leaf", "Operator", "Entrywise"}
    parents = {}
    for module, (path, _) in modules.items():
        if module.split(".")[1:2] not in (["operators"], ["structures"]):
            continue
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.ClassDef):
                parents[node.name] = {qualified(b, {}).split(".")[-1] for b in node.bases}
    known = bases.copy()
    while new := {n for n, parent in parents.items() if parent & known} - known:
        known.update(new)
    return known - bases


class Inspection(ast.NodeVisitor):
    def __init__(self, module, package, concrete):
        self.module = module
        self.package = package
        self.owner = module.split(".")[1] if "." in module else ""
        self.concrete = concrete
        self.bindings = {}
        self.scope = []
        self.sites = Counter()

    def record(self, kind, symbol):
        site = ".".join(self.scope) or "<module>"
        self.sites[f"{self.module}:{site}:{kind}:{symbol}"] += 1

    def visit_FunctionDef(self, node):
        previous = self.bindings.copy()
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()
        self.bindings = previous

    visit_AsyncFunctionDef = visit_ClassDef = visit_FunctionDef

    def dependency(self, target):
        root, _, path = target.partition(".")
        if (
            root in FRAMEWORKS
            and self.owner not in BOUNDARIES
            and self.module != "structax.api.torch_capture"
        ):
            self.record("framework", target)
        if root != "structax":
            return
        package = path.partition(".")[0]
        if self.owner in FOUNDATION and package not in FOUNDATION:
            self.record("upward", target)
        if self.owner in CORE and (
            package == "structures"
            or package == "operators"
            and path.split(".")[-1] in self.concrete
        ):
            self.record("provider", target)

    def visit_Import(self, node):
        for alias in node.names:
            root = alias.name.split(".")[0]
            self.bindings[alias.asname or root] = alias.name if alias.asname else root
            self.dependency(alias.name)

    def visit_ImportFrom(self, node):
        origin = resolve_name("." * node.level + (node.module or ""), self.package)
        for alias in node.names:
            target = f"{origin}.{alias.name}"
            self.bindings[alias.asname or alias.name] = target
            self.dependency(target)

    def visit_Call(self, node):
        target = dynamic_import(node, self.bindings, self.package, self.module)
        if target is not None:
            if target == "<computed>":
                self.record("dynamic", ast.unparse(node))
            self.dependency(target)
        if self.owner in CORE and qualified(node.func, self.bindings) in {
            "isinstance",
            "issubclass",
        }:
            for arg in node.args[1:]:
                self.dispatch(arg)
        self.generic_visit(node)

    def dispatch(self, node):
        for part in ast.walk(node):
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                symbol = part.value
            else:
                symbol = qualified(part, self.bindings)
            if symbol.split(".")[-1] in self.concrete:
                self.record("dispatch", symbol)

    def visit_Compare(self, node):
        if self.owner in CORE:
            self.dispatch(node)
        self.generic_visit(node)

    def visit_MatchClass(self, node):
        if self.owner in CORE:
            self.dispatch(node.cls)
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if self.owner in CORE and node.attr == "name":
            base = qualified(node.value, self.bindings)
            if (
                base.endswith("backend")
                or isinstance(node.value, ast.Call)
                and qualified(node.value.func, self.bindings).endswith("backend_of")
            ):
                self.record("backend", ast.unparse(node))
        self.generic_visit(node)


def violations(modules):
    concrete = concrete_types(modules)
    result = Counter()
    for module, (path, package) in modules.items():
        visitor = Inspection(module, package, concrete)
        visitor.visit(ast.parse(path.read_text()))
        result.update(visitor.sites)
    return result
