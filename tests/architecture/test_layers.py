"""The layers of Structax, from lowest to highest, and ratchet checks that prevent
upward imports, new intra-layer cycles, and new cross-package private imports."""

import ast
from collections import defaultdict
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

import jax
import pytest

from structax.structures import hierarchical

LAYERS = (
    (("fields", "errors", "limits"), ()),
    (("backends",), ("fields", "errors", "limits")),
    (("kernels",), ("backends",)),
    (("checks",), ("kernels",)),
    (("operators", "properties", "queries", "methods", "answers"), ("kernels",)),
    (("ir",), ("operators",)),
    (
        (
            "rules",
            "structures",
            "functions",
            "preconditioning",
        ),
        ("ir", "checks"),
    ),
    (("planner",), ("rules",)),
    (("api", "diagnostics", "serialization", "structax"), ("planner",)),
    (
        (
            "distributions",
            "curvature",
            "implicit",
            "_implicit_coords",
            "riccati",
            "interop",
            "experimental",
        ),
        ("api",),
    ),
)

ALLOWED_CYCLE_EDGES = frozenset(
    {
        ("structax.methods", "structax.operators"),
        ("structax.operators", "structax.operators.base"),
        ("structax.operators", "structax.operators.builders"),
        ("structax.operators", "structax.operators.differential"),
        ("structax.operators", "structax.operators.expressions"),
        ("structax.operators", "structax.operators.leaves"),
        ("structax.operators.base", "structax.operators.builders"),
        ("structax.operators.base", "structax.operators.conversion"),
        ("structax.operators.base", "structax.operators.display"),
        ("structax.operators.base", "structax.operators.expressions"),
        ("structax.operators.base", "structax.operators.leaves"),
        ("structax.operators.base", "structax.queries"),
        ("structax.operators.builders", "structax.operators.base"),
        ("structax.operators.builders", "structax.operators.expressions"),
        ("structax.operators.builders", "structax.operators.leaves"),
        ("structax.operators.conversion", "structax.operators.base"),
        ("structax.operators.conversion", "structax.operators.expressions"),
        ("structax.operators.conversion", "structax.operators.leaves"),
        ("structax.operators.differential", "structax.operators.base"),
        ("structax.operators.differential", "structax.operators.builders"),
        ("structax.operators.display", "structax.operators.base"),
        ("structax.operators.display", "structax.operators.expressions"),
        ("structax.operators.display", "structax.operators.leaves"),
        ("structax.operators.expressions", "structax.operators.base"),
        ("structax.operators.expressions", "structax.operators.builders"),
        ("structax.operators.expressions", "structax.operators.leaves"),
        ("structax.operators.leaves", "structax.operators.base"),
        ("structax.queries", "structax.methods"),
        ("structax.queries", "structax.operators"),
    }
)

ALLOWED_CROSS_PACKAGE_PRIVATE_IMPORTS: frozenset[tuple[str, str, str]] = frozenset()


def _is_type_checking_guard(node: ast.AST) -> bool:
    return (isinstance(node, ast.Name) and node.id == "TYPE_CHECKING") or (
        isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING"
    )


def _iter_runtime_import_nodes(tree: ast.AST):
    """Yield Import/ImportFrom nodes executed at runtime (excluding `if TYPE_CHECKING:`)."""

    def walk(node: ast.AST):
        if isinstance(node, ast.If) and _is_type_checking_guard(node.test):
            for child in node.orelse:
                walk(child)
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        for child in ast.iter_child_nodes(node):
            yield from walk(child)

    yield from walk(tree)


def _structax_modules():
    root = Path(__file__).resolve().parents[2] / "src" / "structax"
    modules = {}
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root.parent).with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        package = ".".join(parts[:-1])
        modules[module] = (path, package)
    return modules


def _imports(path, package, submodules):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            names = (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            source = resolve_name("." * node.level + (node.module or ""), package)
            if source == "structax":
                # A submodule has its own layer. A re-export belongs to the package root.
                names = (
                    f"structax.{alias.name}" if alias.name in submodules else source
                    for alias in node.names
                )
            else:
                names = (source,)
        else:
            continue
        for name in names:
            if name == "structax" or name.startswith("structax."):
                yield node.lineno, name


def test_structax_imports_follow_the_layers():
    allowed = {}
    for peers, dependencies in LAYERS:
        imports = set(peers) if dependencies else set()
        for base in dependencies:
            imports.add(base)
            imports.update(allowed[base])
        allowed.update(dict.fromkeys(peers, imports))

    submodules = allowed.keys() - {"structax"}
    violations = []
    for module, (path, package) in _structax_modules().items():
        owner = module.split(".")[1] if "." in module else module
        if owner not in allowed:
            violations.append(f"{module} has no declared layer")
            continue
        for line, name in _imports(path, package, submodules):
            target = name.split(".")[1] if "." in name else name
            if target not in allowed[owner]:
                violations.append(f"{module}:{line} imports {name}")
    assert not violations, "\n" + "\n".join(violations)


def _runtime_graph_and_private_imports():
    modules = _structax_modules()
    edges: dict[str, set[str]] = defaultdict(set)
    cross_pkg_private: set[tuple[str, str, str]] = set()
    for mod, (path, package) in modules.items():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        src_owner = mod.split(".")[1] if "." in mod else mod
        for node in _iter_runtime_import_nodes(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in modules and alias.name != mod:
                        edges[mod].add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                source = resolve_name("." * node.level + (node.module or ""), package)
                if not (source == "structax" or source.startswith("structax.")):
                    continue
                for alias in node.names:
                    sym = alias.name
                    sub = f"{source}.{sym}"
                    target_mod = sub if sub in modules else (source if source in modules else None)
                    if target_mod and target_mod != mod:
                        edges[mod].add(target_mod)
                    if sym.startswith("_") and not (sym.startswith("__") and sym.endswith("__")):
                        tgt_owner = source.split(".")[1] if "." in source else source
                        if tgt_owner != src_owner:
                            cross_pkg_private.add((mod, source, sym))
    return modules, edges, cross_pkg_private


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


def test_rules_do_not_import_structures():
    """D4(b): `structax.rules.*` must not import concrete `structax.structures.*` modules."""
    _, edges, _ = _runtime_graph_and_private_imports()
    violations = sorted(
        (src, tgt)
        for src, targets in edges.items()
        if src == "structax.rules" or src.startswith("structax.rules.")
        for tgt in targets
        if tgt == "structax.structures" or tgt.startswith("structax.structures.")
    )
    assert not violations, (
        "D4(b) violation: core rules must depend on declarative Operator capabilities, "
        "not concrete structure packages:\n"
        + "\n".join(f"  {src} -> {tgt}" for src, tgt in violations)
    )


def test_structures_form_an_acyclic_dag():
    """D4(b): Structure families under `structax.structures.*` must form an acyclic DAG."""
    modules, edges, _ = _runtime_graph_and_private_imports()

    def family(mod: str) -> str | None:
        parts = mod.split(".")
        if len(parts) >= 3 and parts[0] == "structax" and parts[1] == "structures":
            return parts[2]
        return None

    families = {fam for mod in modules if (fam := family(mod)) is not None}
    family_edges: dict[str, set[str]] = defaultdict(set)
    for src, targets in edges.items():
        sf = family(src)
        if sf is None:
            continue
        for tgt in targets:
            tf = family(tgt)
            if tf is not None and tf != sf:
                family_edges[sf].add(tf)
    sccs = _strongly_connected_components(families, family_edges)
    assert not sccs, (
        "D4(b) violation: mutual cycle between structure families under structax.structures:\n"
        + "\n".join(f"  {' <-> '.join(scc)}" for scc in sccs)
    )


ROOT = Path(__file__).resolve().parents[2] / "src" / "structax"


def runtime_imports(node):
    if isinstance(node, ast.If) and (
        isinstance(node.test, ast.Name)
        and node.test.id == "TYPE_CHECKING"
        or isinstance(node.test, ast.Attribute)
        and node.test.attr == "TYPE_CHECKING"
    ):
        for child in node.orelse:
            yield from runtime_imports(child)
        return
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        yield node
    for child in ast.iter_child_nodes(node):
        yield from runtime_imports(child)


@pytest.mark.parametrize("module", ["shapes", "structured", "__init__"])
def test_rules_have_no_runtime_structure_imports(module):
    forbidden = {
        "block_banded",
        "displacement",
        "hierarchical",
        "lti_ssm",
        "semiseparable",
        "sparse_direct",
        "preconditioning",
        "matrix_functions",
        "spectral_decompositions",
        "tensor_train",
        "tiled",
    }
    tree = ast.parse((ROOT / "rules" / f"{module}.py").read_text())
    for node in runtime_imports(tree):
        if module == "__init__":
            assert isinstance(node, ast.ImportFrom) and node.level == 1
        names = [alias.name for alias in node.names]
        if isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
        assert not forbidden.intersection(part for name in names for part in name.split("."))


PACKAGE = "structax.structures.block_banded"

_d1_block_banded_ROOT = Path(__file__).resolve().parents[2]

DIRECTORY = _d1_block_banded_ROOT / "src/structax/structures/block_banded"


def _d1_block_banded_imports():
    for path in DIRECTORY.glob("*.py"):
        module = PACKAGE if path.stem == "__init__" else f"{PACKAGE}.{path.stem}"
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                source = resolve_name("." * node.level + (node.module or ""), PACKAGE)
                for alias in node.names:
                    yield module, source, alias.name
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    yield module, alias.name, None


def test_internal_imports_follow_an_acyclic_order():
    order = {f"{PACKAGE}.{name}": i for i, name in enumerate(("operators", "algorithms", "rules"))}
    order[PACKAGE] = 3
    assert {p.stem for p in DIRECTORY.glob("*.py")} == {
        "operators",
        "algorithms",
        "rules",
        "__init__",
    }
    for module, source, symbol in _d1_block_banded_imports():
        target = f"{source}.{symbol}" if f"{source}.{symbol}" in order else source
        if target in order:
            assert order[target] < order[module], (module, target)


_d1_disp_lti_ROOT = Path(__file__).resolve().parents[2] / "src" / "structax" / "structures"

FAMILIES = ("displacement", "lti_ssm")


def _d1_disp_lti_imports():
    for family in FAMILIES:
        package = f"structax.structures.{family}"
        for path in sorted((_d1_disp_lti_ROOT / family).glob("*.py")):
            module = package if path.stem == "__init__" else f"{package}.{path.stem}"
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    source = resolve_name("." * node.level + (node.module or ""), package)
                    for alias in node.names:
                        yield module, source, alias.name
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        yield module, alias.name, None


def test_structure_packages_have_acyclic_ordered_dependencies():
    modules = {
        f"structax.structures.{family}" + ("" if path.stem == "__init__" else f".{path.stem}")
        for family in FAMILIES
        for path in (_d1_disp_lti_ROOT / family).glob("*.py")
    }
    graph = {name: set() for name in modules}
    slots = {"operators": 0, "algorithms": 1, "rules": 2, "__init__": 3}
    for module, source, symbol in _d1_disp_lti_imports():
        target = f"{source}.{symbol}" if f"{source}.{symbol}" in modules else source
        if target not in modules:
            continue
        graph[module].add(target)
        owner, dependency = module.split(".")[2], target.split(".")[2]
        if owner == dependency:
            own_slot = module.split(".")[3] if module.count(".") == 3 else "__init__"
            target_slot = target.split(".")[3] if target.count(".") == 3 else "__init__"
            assert slots[target_slot] < slots[own_slot], (module, target)
        else:
            assert (owner, dependency) == ("lti_ssm", "displacement")
    assert len(tuple(TopologicalSorter(graph).static_order())) == len(modules)
    assert any(
        module.startswith("structax.structures.lti_ssm.")
        and "structax.structures.displacement" in dependencies
        for module, dependencies in graph.items()
    )


def test_structure_packages_do_not_import_cross_package_private_names():
    violations = []
    for module, source, symbol in _d1_disp_lti_imports():
        package = ".".join(module.split(".")[:3])
        if source == package or source.startswith(package + "."):
            continue
        if (symbol and symbol.startswith("_")) or any(
            part.startswith("_") for part in source.split(".")
        ):
            violations.append((module, source, symbol))
    assert not violations


_d1_functions_PACKAGE = "structax.functions"

MATRIX_MODULES = (
    "_common",
    "scalar",
    "exact",
    "taylor",
    "chebyshev",
    "schur_parlett",
    "krylov",
    "derivatives",
)


def test_functions_dependency_dag():
    modules, edges, _ = _runtime_graph_and_private_imports()
    members = {
        name
        for name in modules
        if name == _d1_functions_PACKAGE or name.startswith(_d1_functions_PACKAGE + ".")
    }
    expected = {
        _d1_functions_PACKAGE,
        f"{_d1_functions_PACKAGE}.matrix_functions",
        f"{_d1_functions_PACKAGE}.spectral",
    }
    expected.update(f"{_d1_functions_PACKAGE}.matrix_functions.{name}" for name in MATRIX_MODULES)
    assert expected <= members
    # Include paths that leave this package and re-enter through another package.
    cycles = _strongly_connected_components(modules, edges)
    assert not [cycle for cycle in cycles if members.intersection(cycle)]
    assert not {
        (source, target)
        for source in members
        for target in edges[source]
        if target == "structax.spectral_decompositions"
        or target == "structax.matrix_functions"
        or target.startswith("structax.matrix_functions.")
    }


_d1_hierarchical_PACKAGE = "structax.structures.hierarchical"

_d1_hierarchical_ROOT = Path(hierarchical.__file__).parent


def test_internal_imports_follow_an_acyclic_dependency_order():
    order = {"operators": 0, "algorithms": 1, "rules": 2, "__init__": 3}
    edges = set()
    assert {path.stem for path in _d1_hierarchical_ROOT.glob("*.py")} == set(order)
    for path in _d1_hierarchical_ROOT.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                source = resolve_name(
                    "." * node.level + (node.module or ""), _d1_hierarchical_PACKAGE
                )
                targets = [source, *(f"{source}.{alias.name}" for alias in node.names)]
            elif isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            else:
                continue
            for target in targets:
                if target == _d1_hierarchical_PACKAGE:
                    dependency = "__init__"
                elif target.startswith(_d1_hierarchical_PACKAGE + "."):
                    dependency = target.removeprefix(_d1_hierarchical_PACKAGE + ".").split(".")[0]
                else:
                    continue
                if dependency in order:
                    assert order[dependency] < order[path.stem], (path.stem, dependency)
                    edges.add((path.stem, dependency))
    assert {("algorithms", "operators"), ("rules", "algorithms"), ("__init__", "rules")} <= edges


_d1_semiseparable_PACKAGE = "structax.structures.semiseparable"

_d1_semiseparable_ROOT = (
    Path(__file__).resolve().parents[2] / "src" / "structax" / "structures" / "semiseparable"
)


@pytest.fixture(autouse=False)
def precision():
    with jax.enable_x64():
        yield


@pytest.mark.usefixtures("precision")
def test_internal_imports_are_acyclic_and_external_imports_are_public():
    paths = {_d1_semiseparable_PACKAGE: _d1_semiseparable_ROOT / "__init__.py"}
    paths.update(
        {
            f"{_d1_semiseparable_PACKAGE}.{name}": _d1_semiseparable_ROOT / f"{name}.py"
            for name in ("operators", "algorithms", "rules")
        }
    )
    graph = {name: set() for name in paths}
    for module, path in paths.items():
        package = _d1_semiseparable_PACKAGE
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                source = resolve_name("." * node.level + (node.module or ""), package)
                for alias in node.names:
                    target = f"{source}.{alias.name}"
                    target = target if target in paths else source
                    if target in paths:
                        graph[module].add(target)
                    else:
                        assert not alias.name.startswith("_"), (module, source, alias.name)
                        assert not any(part.startswith("_") for part in source.split("."))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in paths:
                        graph[module].add(alias.name)
                    else:
                        assert not any(part.startswith("_") for part in alias.name.split("."))
    assert len(tuple(TopologicalSorter(graph).static_order())) == 4
    assert graph[f"{_d1_semiseparable_PACKAGE}.algorithms"] == set()
    assert graph[f"{_d1_semiseparable_PACKAGE}.operators"] == {
        f"{_d1_semiseparable_PACKAGE}.algorithms"
    }
    assert graph[f"{_d1_semiseparable_PACKAGE}.rules"] == {
        f"{_d1_semiseparable_PACKAGE}.operators",
        f"{_d1_semiseparable_PACKAGE}.algorithms",
    }


_d1_sparse_tiled_tt_ROOT = Path(__file__).resolve().parents[2] / "src" / "structax"

MODULES = (
    "sparse_direct",
    "sparse_direct.analysis",
    "sparse_direct.kernels",
    "sparse_direct.factor",
    "sparse_direct.selected_inverse",
    "sparse_direct.updates",
    "tiled",
    "tensor_train",
)


def _sources():
    for suffix in MODULES:
        name = f"structax.structures.{suffix}"
        path = _d1_sparse_tiled_tt_ROOT.parent.joinpath(*name.split("."))
        path = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        yield name, package, ast.parse(path.read_text())


def test_structure_imports_are_acyclic_and_use_public_dependencies():
    sources = list(_sources())
    graph = {name: set() for name, _, _ in sources}
    private_imports = []
    for name, package, tree in sources:
        owner = (
            name.split(".sparse_direct")[0] + ".sparse_direct" if ".sparse_direct" in name else name
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                graph[name].update(alias.name for alias in node.names if alias.name in graph)
            elif isinstance(node, ast.ImportFrom):
                source = resolve_name("." * node.level + (node.module or ""), package)
                for alias in node.names:
                    target = f"{source}.{alias.name}"
                    target = target if target in graph else source
                    if target in graph:
                        graph[name].add(target)
                    if (
                        alias.name.startswith("_")
                        and source.startswith("structax.")
                        and not (source == owner or source.startswith(owner + "."))
                    ):
                        private_imports.append((name, source, alias.name))
    assert not private_imports
    assert set(TopologicalSorter(graph).static_order()) == set(graph)


_kernels_scans_ROOT = Path(__file__).resolve().parents[2] / "src" / "structax"


@pytest.mark.parametrize("module", ["block_banded"])
def test_shared_scans_do_not_import_semiseparable(module):
    for path in (
        _kernels_scans_ROOT / "backends" / "scans.py",
        _kernels_scans_ROOT / "kernels" / "scans.py",
        *sorted((_kernels_scans_ROOT / "structures" / module).rglob("*.py")),
    ):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert "semiseparable" not in (node.module or "").split(".")
            elif isinstance(node, ast.Import):
                assert all("semiseparable" not in alias.name.split(".") for alias in node.names)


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


class TestBlockBandedDependencies:
    @staticmethod
    def test_no_cross_package_private_imports():
        for module, source, symbol in _d1_block_banded_imports():
            if source == PACKAGE or source.startswith(PACKAGE + "."):
                continue
            assert not any(part.startswith("_") for part in source.split(".")), (module, source)
            assert symbol is None or not symbol.startswith("_"), (module, source, symbol)


class TestHierarchicalDependencies:
    @staticmethod
    def test_no_cross_package_private_imports():
        for path in _d1_hierarchical_ROOT.glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    source = resolve_name(
                        "." * node.level + (node.module or ""), _d1_hierarchical_PACKAGE
                    )
                    if source == _d1_hierarchical_PACKAGE or source.startswith(
                        _d1_hierarchical_PACKAGE + "."
                    ):
                        continue
                    names = [source, *(alias.name for alias in node.names)]
                elif isinstance(node, ast.Import):
                    names = [
                        alias.name
                        for alias in node.names
                        if not alias.name.startswith(_d1_hierarchical_PACKAGE)
                    ]
                else:
                    continue
                assert not any(
                    part.startswith("_") for name in names for part in name.split(".")
                ), (
                    path,
                    names,
                )
