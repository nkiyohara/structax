"""The layers of Structax, from lowest to highest, and ratchet checks that prevent
upward imports, new intra-layer cycles, and new cross-package private imports."""

import ast
import tomllib
from collections import defaultdict
from functools import lru_cache
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

import pytest
from support.architecture import dynamic_import, family_order, violations

LAYERS = (
    (("fields", "errors", "limits"), ()),
    (("result",), ("fields", "errors")),
    (("backends",), ("fields", "errors", "limits", "result")),
    (("kernels",), ("backends",)),
    (("checks",), ("kernels",)),
    (("algebra", "tensors", "operators", "properties", "queries", "methods"), ("kernels",)),
    (("ir", "planner.internal_queries"), ("operators",)),
    (("egraph.contraction", "planner.contraction"), ("algebra", "ir", "checks")),
    (
        (
            "rules",
            "structures",
            "families",
            "functions",
            "preconditioning",
            "generic",
            "calculus",
            "integrations",
        ),
        ("ir", "checks", "egraph.contraction"),
    ),
    (("egraph",), ("rules", "egraph.contraction")),
    (("planner",), ("rules", "egraph")),
    (("api", "structure_suggestion", "serialization", "facade", "structax"), ("planner",)),
    (
        (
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
        ),
        ("api",),
    ),
)

LEDGER = tomllib.loads(Path(__file__).with_name("legacy_ledger.toml").read_text())
ALLOWED_CYCLE_EDGES = frozenset(tuple(edge.split(" -> ")) for edge in LEDGER["cycles"])

ALLOWED_CROSS_PACKAGE_PRIVATE_IMPORTS: frozenset[tuple[str, str, str]] = frozenset()


def _is_type_checking_guard(node: ast.AST) -> bool:
    return (isinstance(node, ast.Name) and node.id == "TYPE_CHECKING") or (
        isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING"
    )


def _iter_runtime_import_nodes(tree: ast.AST, package="", module=""):
    """Yield Import/ImportFrom nodes executed at runtime (excluding `if TYPE_CHECKING:`)."""

    bindings = {}

    def walk(node: ast.AST):
        if isinstance(node, ast.If) and _is_type_checking_guard(node.test):
            for child in node.orelse:
                yield from walk(child)
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if isinstance(node, ast.Import):
                    source = alias.name if alias.asname else alias.name.split(".")[0]
                else:
                    source = f"{node.module}.{alias.name}"
                bindings[alias.asname or alias.name] = source
            yield node
        elif (target := dynamic_import(node, bindings, package, module)) and target.startswith(
            "structax."
        ):
            yield ast.copy_location(ast.Import(names=[ast.alias(name=target)]), node)
        for child in ast.iter_child_nodes(node):
            yield from walk(child)

    yield from walk(tree)


@lru_cache(maxsize=1)
def _structax_modules():
    root = Path(__file__).resolve().parents[2] / "src" / "structax"
    modules = {}
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root.parent).with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        package = ".".join(parts[:-1])
        modules[module] = (path, package)
    return modules


def test_structax_imports_follow_the_layers():
    allowed = {}
    for peers, dependencies in LAYERS:
        imports = set(peers) if dependencies else set()
        for base in dependencies:
            imports.add(base)
            imports.update(allowed[base])
        allowed.update(dict.fromkeys(peers, imports))

    def layer(module):
        parts = module.split(".")
        specific = ".".join(parts[1:3])
        return specific if specific in allowed else parts[1] if len(parts) > 1 else module

    modules, _, _, imports = _import_model()
    violations = []
    for module in modules:
        owner = layer(module)
        if owner not in allowed:
            violations.append(f"{module} has no declared layer")
            continue
        for line, name in imports[module]:
            target = layer(name)
            if target not in allowed[owner]:
                violations.append(f"{module}:{line} imports {name}")
    assert not violations, "\n" + "\n".join(violations)


def _owner(module):
    parts = module.split(".")
    # Structure families have independent internal boundaries.
    return ".".join(
        parts[:3] if parts[1:2] in (["structures"], ["families"], ["integrations"]) else parts[:2]
    )


def _private_layer_peer(source, target):
    source_parts, target_parts = source.split("."), target.split(".")
    return (
        len(source_parts) >= 2
        and len(target_parts) == 2
        and source_parts[0] == target_parts[0]
        and _private(target_parts[1])
        and any(source_parts[1] in peers and target_parts[1] in peers for peers, _ in LAYERS)
    )


def _private(name):
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


@lru_cache(maxsize=1)
def _import_model():
    """Parse each module once for layering, cycles, and qualified private access."""
    modules = _structax_modules()
    edges = defaultdict(set)
    private = set()
    imports = defaultdict(list)
    for module, (path, package) in modules.items():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        bindings = {}
        for node in _iter_runtime_import_nodes(tree, package, module):
            if isinstance(node, ast.Import):
                targets = [(alias.name, None) for alias in node.names]
                for alias in node.names:
                    bindings[alias.asname or alias.name.split(".")[0]] = (
                        alias.name if alias.asname else alias.name.split(".")[0]
                    )
            else:
                source = resolve_name("." * node.level + (node.module or ""), package)
                targets = []
                for alias in node.names:
                    target = f"{source}.{alias.name}"
                    if target in modules:
                        bindings[alias.asname or alias.name] = target
                    else:
                        target = source
                    targets.append((target, alias.name))
                    if (
                        source in modules
                        and _private(alias.name)
                        and _owner(source) != _owner(module)
                    ):
                        private.add((module, source, alias.name))
            for target, symbol in targets:
                if target == "structax" or target.startswith("structax."):
                    imports[module].append((node.lineno, target))
                    if target in modules and target != module:
                        edges[module].add(target)
                    # Modules in one layer can share a package-private
                    # module. Private symbols still belong to the declaring module.
                    if (
                        _owner(target) != _owner(module)
                        and any(
                            _private(part)
                            for part in target.removeprefix(
                                "structax.structures._semiseparable."
                            ).split(".")
                        )
                        and target != "structax.structures._semiseparable"
                        and not _private_layer_peer(module, target)
                    ):
                        private.add((module, target, symbol or "<module>"))
        private.update(_qualified_private_accesses(tree, module, bindings, modules))
        # Type-only dependencies still obey layers, but never create runtime cycles.
        runtime = {id(node) for node in _iter_runtime_import_nodes(tree, package, module)}
        for node in ast.walk(tree):
            if id(node) in runtime:
                continue
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                source = resolve_name("." * node.level + (node.module or ""), package)
                targets = [
                    f"{source}.{alias.name}" if f"{source}.{alias.name}" in modules else source
                    for alias in node.names
                ]
            else:
                continue
            imports[module].extend(
                (node.lineno, target)
                for target in targets
                if target == "structax" or target.startswith("structax.")
            )
    return modules, edges, private, imports


def _qualified_private_accesses(tree, module, bindings, modules):
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        parts = [node.attr]
        base = node.value
        while isinstance(base, ast.Attribute):
            parts.insert(0, base.attr)
            base = base.value
        if not isinstance(base, ast.Name) or base.id not in bindings:
            continue
        source = bindings[base.id]
        for part in parts:
            if source not in modules:
                break  # Further attributes belong to an object, not a module.
            if _private(part) and _owner(source) != _owner(module):
                yield module, source, part
            source += "." + part


def _runtime_graph_and_private_imports():
    return _import_model()[:3]


def _strongly_connected_components(nodes, edges):
    counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(v: str):
        nonlocal counter
        indices[v] = lowlink[v] = counter
        counter += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(edges.get(v, ())):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            scc = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == v:
                    break
            if len(scc) > 1:
                sccs.append(sorted(scc))

    for node in sorted(nodes):
        if node not in indices:
            strongconnect(node)
    return sccs


def test_no_new_intra_layer_import_cycles():
    modules, edges, _ = _runtime_graph_and_private_imports()
    sccs = _strongly_connected_components(modules, edges)
    cycle_edges = {
        (u, v) for scc in sccs for u in scc for v in edges.get(u, ()) if v in frozenset(scc)
    }
    new_edges = sorted(cycle_edges - ALLOWED_CYCLE_EDGES)
    assert not new_edges, (
        "New intra-layer import cycle edge(s) introduced (break the cycle instead of expanding "
        "ALLOWED_CYCLE_EDGES):\n" + "\n".join(f"  {u} -> {v}" for u, v in new_edges)
    )
    stale_edges = sorted(ALLOWED_CYCLE_EDGES - cycle_edges)
    assert not stale_edges, (
        "Resolved intra-layer cycle edge(s) still listed in ALLOWED_CYCLE_EDGES (remove them to "
        "tighten the ratchet):\n" + "\n".join(f"  {u} -> {v}" for u, v in stale_edges)
    )


def test_no_new_cross_package_private_imports():
    _, _, cross_pkg_private = _runtime_graph_and_private_imports()
    new_private = sorted(cross_pkg_private - ALLOWED_CROSS_PACKAGE_PRIVATE_IMPORTS)
    assert not new_private, (
        "New cross-package `_private` import(s) introduced (promote shared helpers to public "
        "internal names instead):\n"
        + "\n".join(f"  {mod} imports {src}.{sym}" for mod, src, sym in new_private)
    )
    stale_private = sorted(ALLOWED_CROSS_PACKAGE_PRIVATE_IMPORTS - cross_pkg_private)
    assert not stale_private, (
        "Resolved cross-package `_private` import(s) still listed in "
        "ALLOWED_CROSS_PACKAGE_PRIVATE_IMPORTS (remove them to tighten the ratchet):\n"
        + "\n".join(f"  {mod} imports {src}.{sym}" for mod, src, sym in stale_private)
    )


def _concrete_dependency(source, target):
    generic = (
        "calculus",
        "rules",
        "generic",
        "functions",
        "operators",
        "tensors",
        "algebra",
        "planner",
        "egraph",
        "serialization",
    )
    package = source.partition(".")[2].partition(".")[0]
    return package in generic and (
        target == "structax.families"
        or target.startswith("structax.families.")
        or package in ("rules", "generic", "functions", "calculus")
        and (target == "structax.structures" or target.startswith("structax.structures."))
    )


def test_generic_reader_dependency_controls():
    assert _concrete_dependency("structax.planner.search", "structax.families.dense")
    assert _concrete_dependency("structax.rules.forms", "structax.structures.toeplitz")
    assert _concrete_dependency("structax.generic.structured", "structax.families.diagonal")
    assert _concrete_dependency("structax.functions.spectral", "structax.structures.toeplitz")
    assert not _concrete_dependency("structax.rules.forms", "structax.operators")
    assert not _concrete_dependency("structax.families.dense", "structax.families.triangular")


def test_rules_do_not_import_structures():
    """Keep core rules independent of concrete structure families."""
    _, _, _, imports = _import_model()
    violations = sorted(
        (src, line, tgt)
        for src, targets in imports.items()
        for line, tgt in targets
        if _concrete_dependency(src, tgt)
    )
    assert not violations, (
        "D4(b) violation: core rules import concrete structure packages:\n"
        + "\n".join(f"  {src}:{line} imports {tgt}" for src, line, tgt in violations)
    )


@pytest.mark.parametrize(
    "module",
    [
        "factor_updates",
        "randomized",
        "families.dense.factor_updates",
        "families.sketch.randomized_ops",
    ],
)
def test_builder_modules_do_not_import_their_planner_rules(module):
    _, _, _, imports = _import_model()
    # Eager randomized builders retain the same promise checks as planned actions.
    allowed = (
        {"structax.calculus.soundness"} if module == "families.sketch.randomized_ops" else set()
    )
    violations = sorted(
        (line, target)
        for line, target in imports[f"structax.{module}"]
        if target.startswith(("structax.rules", "structax.generic", "structax.calculus"))
        and target not in allowed
    )
    assert not violations, "\n" + "\n".join(
        f"  structax.{module}:{line} imports {target}" for line, target in violations
    )


def test_structure_capabilities_live_outside_operator():
    from structax.operators import Operator

    capability_names = {
        "directly_solvable",
        "is_directly_solvable",
        "is_structured_block_bidiagonal",
        "has_specialized_apply",
        "is_scalar_triangular",
        "inverse_diagonal_guards",
        "supports_principal_slice",
        "slice_principal",
        "principal_slice",
        "has_stored_frobenius_parts",
        "stored_frobenius_parts",
    }
    assert capability_names.isdisjoint(vars(Operator))


def test_fields_has_no_backend_specific_cache_keys():
    path, _ = _structax_modules()["structax.fields"]
    source = path.read_text(encoding="utf-8")
    assert "_jax_" not in source and "_torch_" not in source


def test_structures_form_an_acyclic_dag():
    """Require exact edges for every implementation and optional integration."""
    modules, edges, _ = _runtime_graph_and_private_imports()

    from support.architecture import provider_graph

    from structax.families.graph import manifest

    declarations = manifest()
    actual = provider_graph(modules, edges)
    declared = {
        "families." + k: ["families." + v for v in row["requires"]]
        for k, row in declarations["families"].items()
    }
    declared.update(
        {"integrations." + k: row["requires"] for k, row in declarations["integrations"].items()}
    )
    family_order(declared, actual)


@pytest.mark.parametrize("module", ["rules.forms", "rules.core", "rules", "generic.structured"])
def test_rules_have_no_runtime_structure_imports(module):
    _, edges, _ = _runtime_graph_and_private_imports()
    owner = f"structax.{module}"
    assert not {
        target
        for target in edges[owner]
        if target.startswith("structax.structures") or target == "structax.preconditioning"
    }


@pytest.mark.parametrize(
    "family", ["block_banded", "displacement", "lti_state_space", "hierarchical"]
)
def test_structure_family_import_order(family):
    modules, edges, _ = _runtime_graph_and_private_imports()
    package = f"structax.families.{family}"
    order = {f"{package}.{name}": i for i, name in enumerate(("operators", "algorithms", "rules"))}
    order[package] = 3
    assert {name for name in modules if name == package or name.startswith(package + ".")} == set(
        order
    )
    for source in order:
        for target in edges[source]:
            if target in order:
                assert order[target] < order[source], (source, target)


def test_structure_packages_use_public_dependencies():
    modules, edges, private = _runtime_graph_and_private_imports()
    members = {name for name in modules if name.startswith("structax.families.")}
    graph = {name: edges[name] & members for name in members}
    assert (
        "structax.families.tensor_train.tensor_trains"
        in graph["structax.families.tensor_network.tensor_ops"]
    )
    assert set(TopologicalSorter(graph).static_order()) == members
    assert not {entry for entry in private if entry[0] in members}


def test_functions_dependency_dag():
    modules, edges, _ = _runtime_graph_and_private_imports()
    members = {
        name
        for name in modules
        if name == "structax.functions" or name.startswith("structax.functions.")
    }
    assert {
        "structax.functions.spectral",
        "structax.functions.probing",
        "structax.functions.matrix_functions",
    } <= members
    expected = {
        f"structax.functions.matrix_functions.{name}"
        for name in (
            "_common",
            "scalar",
            "exact",
            "taylor",
            "chebyshev",
            "schur_parlett",
            "krylov",
            "derivatives",
        )
    }
    assert expected <= members
    cycles = _strongly_connected_components(modules, edges)
    assert not [cycle for cycle in cycles if members.intersection(cycle)]


def test_spectral_modules_follow_their_dependency_order():
    modules, edges, _ = _runtime_graph_and_private_imports()
    package = "structax.functions.spectral"
    dependencies = {
        "_common": set(),
        "queries": set(),
        "krylov": {"_common", "queries"},
        "svd": {"_common", "queries"},
        "definite_pencils": {"_common", "queries"},
        "eigen": {"_common", "queries", "krylov"},
        "derivatives": {"_common", "queries", "svd"},
    }
    members = {name for name in modules if name.startswith(package + ".")}
    assert members == {f"{package}.{name}" for name in dependencies}
    assert edges[package] & members == members
    for name, imports in dependencies.items():
        assert edges[f"{package}.{name}"] & members == {f"{package}.{dep}" for dep in imports}


def test_shared_scans_do_not_import_semiseparable():
    modules, edges, _ = _runtime_graph_and_private_imports()
    sources = {"structax.backends.scans", "structax.kernels.scans"}
    sources.update(name for name in modules if name.startswith("structax.families.block_banded"))
    assert not {
        (source, target)
        for source in sources
        for target in edges[source]
        if target.startswith("structax.families.semiseparable")
    }


def test_rules_define_no_operator_or_query_subclasses():
    from importlib import import_module

    for module in _structax_modules():
        if module.startswith("structax.rules."):
            import_module(module)
    from structax.operators import Operator
    from structax.queries import Query

    def subclasses(base):
        for cls in base.__subclasses__():
            yield cls
            yield from subclasses(cls)

    assert not [
        cls
        for base in (Operator, Query)
        for cls in subclasses(base)
        if cls.__module__.startswith("structax.rules.")
    ]


def test_test_layout_and_names():
    """Keep domain tests discoverable and shared helpers independent of test modules."""
    root = Path(__file__).resolve().parents[1]
    assert {p.name for p in root.glob("*.py")} == {"conftest.py"}
    assert not list(root.rglob("test_v0*.py"))
    assert not [p for p in root.rglob("test_*.py") if "_and_" in p.name]
    assert not list((root / "support").rglob("test_*.py"))
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            assert not any(
                part.startswith("test_") for name in modules for part in name.split(".")
            ), path


@pytest.mark.parametrize("expression", ["helpers._secret()", "pkg.helpers._secret()"])
def test_import_model_detects_qualified_private_attributes(expression):
    modules = {"structax.fields", "structax.fields.helpers"}
    tree = ast.parse(expression)
    bindings = {"helpers": "structax.fields.helpers", "pkg": "structax.fields"}
    assert set(
        _qualified_private_accesses(tree, "structax.functions.example", bindings, modules)
    ) == {("structax.functions.example", "structax.fields.helpers", "_secret")}


def test_hierarchical_family_retains_its_dependency_chain():
    _, edges, _ = _runtime_graph_and_private_imports()
    package = "structax.families.hierarchical"
    assert f"{package}.operators" in edges[f"{package}.algorithms"]
    assert f"{package}.algorithms" in edges[f"{package}.rules"]
    assert f"{package}.rules" in edges[package]


def test_lti_displacement_dependencies_have_one_direction():
    modules, edges, _ = _runtime_graph_and_private_imports()
    members = {
        name
        for name in modules
        if _owner(name) in ("structax.families.lti_state_space", "structax.families.displacement")
    }
    cross = {
        (_owner(source), _owner(target))
        for source in members
        for target in edges[source] & members
        if _owner(source) != _owner(target)
    }
    assert cross == {("structax.families.lti_state_space", "structax.families.displacement")}


def test_semiseparable_family_dependencies_are_explicit():
    modules, edges, _ = _runtime_graph_and_private_imports()
    package = "structax.families.semiseparable"
    members = {name for name in modules if _owner(name) == package}
    assert members == {
        package,
        *(f"{package}.{name}" for name in ("operators", "algorithms", "mimo", "rules")),
    }
    assert not edges[f"{package}.mimo"] & members
    assert edges[f"{package}.algorithms"] & members == {f"{package}.mimo"}
    assert edges[f"{package}.operators"] & members == {f"{package}.algorithms"}
    assert edges[f"{package}.rules"] & members == {
        f"{package}.operators",
        f"{package}.algorithms",
        f"{package}.mimo",
    }


def test_no_new_or_stale_exceptions():
    allowed = LEDGER["sites"]
    assert violations(_structax_modules()) == allowed


def _forwarding_module(source):
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom):
            continue
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            continue
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "__all__"
        ):
            names = ast.literal_eval(node.value)
            if isinstance(names, (list, tuple)) and all(isinstance(name, str) for name in names):
                continue
        return False
    return True


def test_legacy_structure_imports_only_forward_names():
    assert _forwarding_module("from .operators import CauchyLike as CauchyLike")
    assert not _forwarding_module("class CauchyLike: pass")
    assert not _forwarding_module("register_kinds()")
    for name, (path, _) in _structax_modules().items():
        if name.startswith("structax.structures."):
            assert _forwarding_module(path.read_text()), name
