"""Standard-library checks shared by CI and the local architecture hook."""

import ast
from collections import Counter
from graphlib import TopologicalSorter
from importlib.util import resolve_name

FRAMEWORKS = {"torch", "jax", "jaxlib", "scipy", "cupy", "tensorflow"}
CORE = {"planner", "egraph", "ir"}
LANGUAGE = {"operators", "queries", "methods", "tensors", "algebra", "rules", "properties"}
BOUNDARIES = {"backends", "interop"}
FOUNDATION = {"fields", "errors", "limits", "result"}


# The root loads each public domain lazily. Neither the structure catalog nor
# the shared facade may pull those optional modules into a cold import.
DOMAINS = (
    "sparsity",
    "randomized",
    "factor_updates",
    "_domain",
    "distributions",
    "curvature",
    "implicit",
    "riccati",
    "state_space",
    "scaling",
    "interop",
)

BACKEND_NAMES = FRAMEWORKS | {"numpy"}


def names_backend(node):
    """Look through literal alternatives without interpreting arbitrary expressions."""
    if isinstance(node, ast.Constant):
        return node.value in BACKEND_NAMES
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return any(map(names_backend, node.elts))
    if isinstance(node, ast.Dict):
        return any(map(names_backend, node.keys))
    return False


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
    parameters = (
        ("name", "package")
        if target == "importlib.import_module"
        else ("name", "globals", "locals", "fromlist", "level")
    )
    arguments = dict(zip(parameters, node.args, strict=False))
    arguments.update({keyword.arg: keyword.value for keyword in node.keywords})
    if None in arguments or any(isinstance(value, ast.Starred) for value in node.args):
        return "<computed>"  # Unpacked arguments can hide the package.
    name = getattr(arguments.get("name"), "value", None)
    level = getattr(arguments.get("level", ast.Constant(0)), "value", None)
    if not isinstance(name, str) or not isinstance(level, int):
        return "<computed>"
    name = "." * level + name
    base = arguments.get("package")
    if name.startswith(".") and base is not None:
        if isinstance(base, ast.Constant) and isinstance(base.value, str):
            package = base.value
        elif isinstance(base, ast.Name) and base.id == "__name__":
            package = module
        elif not (isinstance(base, ast.Name) and base.id == "__package__"):
            return "<computed>"
    return resolve_name(name, package)


def family_order(requires, observed):
    """Check the declared direct graph before deriving a deterministic load order."""
    if requires.keys() != observed.keys():
        raise ValueError(f"Missing or stale families: {requires.keys() ^ observed.keys()}")
    for name, targets in requires.items():
        if len(set(targets)) != len(targets):
            raise ValueError(f"Duplicate prerequisite of {name}")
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
        if module.split(".")[1:2] not in (["operators"], ["families"]):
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
        if root in FRAMEWORKS and self.owner not in BOUNDARIES:
            self.record("framework", target)
        if root != "structax":
            return
        package = path.partition(".")[0]
        if package == "backends" and self.owner not in BOUNDARIES:
            parts = path.split(".")
            if len(parts) > 1 and parts[1].split("_")[0] in FRAMEWORKS | {"numpy"}:
                self.record("framework", target)
        if self.owner in FOUNDATION and package not in FOUNDATION:
            self.record("upward", target)
        if self.owner in CORE and (
            package
            in {"structures", "families", "integrations", "generic", "functions", "preconditioning"}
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

    def is_backend(self, node):
        if isinstance(node, ast.Call):
            factory = qualified(node.func, self.bindings).split(".")[-1]
            return factory in {"backend_of", "native_backend_of", "tree_backend", "by_name"}
        return qualified(node, self.bindings).endswith("backend")

    def visit_Assign(self, node):
        self.generic_visit(node)
        for target in node.targets:
            if isinstance(target, ast.Name) and self.is_backend(node.value):
                self.bindings[target.id] = "backend"

    def framework_lookup(self, key):
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            self.dependency(key.value)

    def visit_Subscript(self, node):
        if qualified(node.value, self.bindings) == "sys.modules":
            self.framework_lookup(node.slice)
        self.generic_visit(node)

    def visit_Call(self, node):
        function = qualified(node.func, self.bindings)
        if (
            function in {"setattr", "object.__setattr__", "builtins.setattr", "delattr"}
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "__code__"
        ):
            self.record("compiler", ast.unparse(node))
        if function == "sys.modules.get" and node.args:
            self.framework_lookup(node.args[0])
        if (
            self.owner not in BOUNDARIES
            and function in {"getattr", "builtins.getattr"}
            and len(node.args) >= 2
            and self.is_backend(node.args[0])
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "name"
        ):
            self.record("backend", ast.unparse(node))
        if self.owner not in BOUNDARIES and function.split(".")[-1] in {
            "is_torch_array",
            "is_jax_array",
            "is_jax_namespace",
            "is_torch_namespace",
            "is_numpy_namespace",
        }:
            self.record("backend", ast.unparse(node))
        target = dynamic_import(node, self.bindings, self.package, self.module)
        if target is not None:
            if target == "<computed>":
                self.record("dynamic", ast.unparse(node))
            self.dependency(target)
        if self.owner in CORE | LANGUAGE and qualified(node.func, self.bindings) in {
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
        for left, op, right in zip(
            (node.left, *node.comparators[:-1]), node.ops, node.comparators, strict=True
        ):
            if (
                isinstance(op, (ast.In, ast.NotIn))
                and qualified(right, self.bindings) == "sys.modules"
            ):
                self.framework_lookup(left)
        if self.owner not in BOUNDARIES:
            for term in (node.left, *node.comparators):
                if names_backend(term):
                    self.record("backend", ast.unparse(node))
            # Metadata is permitted at binding time. Dispatch must use capabilities.
            for part in ast.walk(node):
                if (
                    isinstance(part, ast.Attribute)
                    and part.attr == "name"
                    and self.is_backend(part.value)
                ):
                    self.record("backend", ast.unparse(part))
        if self.owner in CORE | LANGUAGE:
            self.dispatch(node)
        self.generic_visit(node)

    def visit_Match(self, node):
        if self.owner not in BOUNDARIES:
            subject = node.subject
            if (
                isinstance(subject, ast.Attribute)
                and subject.attr == "name"
                and self.is_backend(subject.value)
            ):
                self.record("backend", ast.unparse(subject))
            for case in node.cases:
                for part in ast.walk(case.pattern):
                    if isinstance(part, ast.MatchValue) and names_backend(part.value):
                        self.record("backend", ast.unparse(part))
        self.generic_visit(node)

    def visit_MatchClass(self, node):
        if self.owner in CORE | LANGUAGE:
            self.dispatch(node.cls)
        self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, str) and node.value.startswith("_torchdynamo_"):
            self.record("compiler", ast.unparse(node))

    def visit_Attribute(self, node):
        if node.attr.startswith("_torchdynamo_") or (
            node.attr == "__code__" and isinstance(node.ctx, (ast.Store, ast.Del))
        ):
            self.record("compiler", ast.unparse(node))
        if (
            self.owner not in BOUNDARIES
            and node.attr in {"set", "add", "multiply", "min", "max"}
            and isinstance(node.value, ast.Subscript)
            and isinstance(node.value.value, ast.Attribute)
            and node.value.value.attr == "at"
        ):
            self.record("backend", ast.unparse(node))
        if (
            (self.owner in CORE or self.owner in (set(DOMAINS) - BOUNDARIES))
            and node.attr == "name"
            and self.is_backend(node.value)
        ):
            self.record("backend", ast.unparse(node))
        self.generic_visit(node)


def violations(modules):
    concrete = concrete_types(modules)
    # The expression language may reason about its own constructors. Structured
    # leaf identities and provider implementations belong outside that language.
    family_kinds = concrete_types(
        {
            n: rec
            for n, rec in modules.items()
            if n.startswith("structax.families.") or n == "structax.operators.leaves"
        }
    ) - {"Dense", "Diagonal", "Identity", "Zero", "Linear"}
    result = Counter()
    for module, (path, package) in modules.items():
        layer = module.partition(".")[2].partition(".")[0]
        visitor = Inspection(module, package, family_kinds if layer in LANGUAGE else concrete)
        visitor.visit(ast.parse(path.read_text()))
        result.update(visitor.sites)
    return result


def provider_graph(modules, edges):
    """All implementation modules inherit the identity of their provider package."""

    def owner(module):
        parts = module.split(".")
        if parts[1:2] and parts[1] in {"preconditioning", "generic", "functions"}:
            return ".".join(parts[:2])
        if len(parts) < 3:
            return None
        if parts[1] in ("families", "integrations") and parts[1:3] != ["families", "graph"]:
            return ".".join(parts[1:3])
        return None

    graph = {name: set() for m in modules if (name := owner(m))}
    for source, targets in edges.items():
        origin = owner(source)
        for target in targets:
            if origin and (
                target == "structax.structures" or target.startswith("structax.structures.")
            ):
                raise ValueError(f"Prohibited catalog import from {source}")
            dependency = owner(target)
            if not dependency or origin == dependency:
                continue
            if dependency.startswith("integrations.") and (
                origin or source.startswith("structax.rules")
            ):
                raise ValueError(f"Prohibited integration import from {source}")
            if origin:
                graph[origin].add(dependency)
    return graph
