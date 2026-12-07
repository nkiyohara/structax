"""The layers of Structax, from lowest to highest, and ratchet checks that prevent
upward imports, new intra-layer cycles, and new cross-package private imports."""

import ast
from collections import defaultdict
from importlib.util import resolve_name
from pathlib import Path

# Each group can use its peers and the dependencies listed for it, transitively.
# The bottom group has no imports from Structax, even among its members.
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
            "tensor_train",
            "spectral_decompositions",
            "matrix_functions",
            "preconditioning",
            "semiseparable",
            "lti_ssm",
            "block_banded",
            "sparse_direct",
            "tiled",
            "displacement",
            "hierarchical",
        ),
        ("ir", "checks"),
    ),
    (("planner",), ("rules",)),
    (("api", "diagnostics", "serialization", "structax"), ("planner",)),
    (("distributions", "curvature", "implicit", "interop", "experimental"), ("api",)),
)

# Ratchet allowlist of existing runtime intra-layer import cycle edges (excluding
# TYPE_CHECKING). Shrink this set as cycles are eliminated; never add new edges.
ALLOWED_CYCLE_EDGES = frozenset(
    {
        ("structax.block_banded", "structax.rules.closure"),
        ("structax.block_banded", "structax.rules.shapes"),
        ("structax.block_banded", "structax.rules.structured"),
        ("structax.block_banded", "structax.semiseparable"),
        ("structax.displacement", "structax.rules.shapes"),
        ("structax.hierarchical", "structax.rules.shapes"),
        ("structax.lti_ssm", "structax.displacement"),
        ("structax.lti_ssm", "structax.rules.closure"),
        ("structax.lti_ssm", "structax.rules.shapes"),
        ("structax.lti_ssm", "structax.semiseparable"),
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
        ("structax.planner.assemble", "structax.planner.diagnose"),
        ("structax.planner.diagnose", "structax.planner.extract"),
        ("structax.planner.diagnose", "structax.planner.report"),
        ("structax.planner.diagnose", "structax.planner.search"),
        ("structax.planner.extract", "structax.planner.assemble"),
        ("structax.planner.extract", "structax.planner.diagnose"),
        ("structax.planner.report", "structax.planner.assemble"),
        ("structax.planner.report", "structax.planner.extract"),
        ("structax.planner.search", "structax.planner.assemble"),
        ("structax.planner.search", "structax.planner.extract"),
        ("structax.preconditioning", "structax.rules"),
        ("structax.queries", "structax.methods"),
        ("structax.queries", "structax.operators"),
        ("structax.rules", "structax.preconditioning"),
        ("structax.rules.closure", "structax.rules.factorizations"),
        ("structax.rules.closure", "structax.rules.rewrites"),
        ("structax.rules.closure", "structax.rules.shapes"),
        ("structax.rules.factorizations", "structax.rules.shapes"),
        ("structax.rules.rewrites", "structax.rules.shapes"),
        ("structax.rules.shapes", "structax.block_banded"),
        ("structax.rules.shapes", "structax.displacement"),
        ("structax.rules.shapes", "structax.hierarchical"),
        ("structax.rules.shapes", "structax.semiseparable"),
        ("structax.rules.shapes", "structax.sparse_direct"),
        ("structax.rules.structured", "structax.lti_ssm"),
        ("structax.rules.structured", "structax.rules.closure"),
        ("structax.rules.structured", "structax.rules.factorizations"),
        ("structax.rules.structured", "structax.rules.shapes"),
        ("structax.rules.structured", "structax.semiseparable"),
        ("structax.semiseparable", "structax.rules.shapes"),
        ("structax.sparse_direct", "structax.sparse_direct.factor"),
        ("structax.sparse_direct", "structax.sparse_direct.selected_inverse"),
        ("structax.sparse_direct", "structax.sparse_direct.updates"),
        ("structax.sparse_direct.factor", "structax.rules.shapes"),
        ("structax.sparse_direct.selected_inverse", "structax.rules.closure"),
        ("structax.sparse_direct.selected_inverse", "structax.rules.shapes"),
        ("structax.sparse_direct.selected_inverse", "structax.sparse_direct.factor"),
        ("structax.sparse_direct.updates", "structax.sparse_direct.factor"),
    }
)

# Ratchet allowlist of existing cross-package `_private` imports (excluding TYPE_CHECKING).
# Promote shared helpers to public internal APIs instead of adding new entries here.
ALLOWED_CROSS_PACKAGE_PRIVATE_IMPORTS = frozenset(
    {
        ("structax.block_banded", "structax.operators.builders", "_permutation_from_bijection"),
        ("structax.block_banded", "structax.operators.helpers", "_array"),
        ("structax.block_banded", "structax.operators.helpers", "_promote"),
        ("structax.block_banded", "structax.operators.helpers", "_static_size"),
        ("structax.block_banded", "structax.rules.closure", "_determinant_of_part"),
        ("structax.block_banded", "structax.semiseparable", "_register_scans"),
        ("structax.block_banded", "structax.semiseparable", "_scan_memory"),
        ("structax.block_banded", "structax.semiseparable", "_scan_regions"),
        ("structax.block_banded", "structax.semiseparable", "_scan_results"),
        ("structax.block_banded", "structax.semiseparable", "_scan_work"),
        ("structax.block_banded", "structax.semiseparable", "_semiseparable_factor_scan"),
        ("structax.block_banded", "structax.semiseparable", "_semiseparable_scan"),
        ("structax.displacement", "structax.operators.helpers", "_array"),
        ("structax.hierarchical", "structax.operators.helpers", "_array"),
        ("structax.hierarchical", "structax.operators.helpers", "_promote"),
        ("structax.implicit", "structax.backends.jax_loops", "_norm"),
        ("structax.implicit", "structax.backends.torch_loops", "_norm"),
        ("structax.implicit", "structax.interop.torch", "_split"),
        ("structax.interop.lean", "structax.planner.report", "_selected"),
        ("structax.lti_ssm", "structax.operators.helpers", "_array"),
        ("structax.lti_ssm", "structax.operators.helpers", "_in_orientation"),
        ("structax.lti_ssm", "structax.operators.helpers", "_orientations"),
        ("structax.lti_ssm", "structax.operators.helpers", "_promote"),
        ("structax.lti_ssm", "structax.operators.helpers", "_static_size"),
        ("structax.lti_ssm", "structax.operators.helpers", "_transposed_properties"),
        ("structax.lti_ssm", "structax.semiseparable", "_length"),
        ("structax.lti_ssm", "structax.semiseparable", "_register_scans"),
        ("structax.lti_ssm", "structax.semiseparable", "_semiseparable_associative_scan"),
        ("structax.lti_ssm", "structax.semiseparable", "_semiseparable_scan"),
        ("structax.matrix_functions", "structax.queries", "_square"),
        ("structax.matrix_functions", "structax.queries", "_vector_shape"),
        ("structax.matrix_functions", "structax.rules.named", "_mean"),
        (
            "structax.matrix_functions",
            "structax.spectral_decompositions",
            "_register_krylov_kernel",
        ),
        ("structax.planner.structure", "structax.operators.helpers", "_coordinate_input"),
        ("structax.preconditioning", "structax.rules.named", "_product"),
        ("structax.preconditioning", "structax.rules.schur", "_axes"),
        ("structax.preconditioning", "structax.rules.structured", "_circulant_column"),
        ("structax.queries", "structax.operators.helpers", "_spectral_rank"),
        ("structax.rules.algebra_extra", "structax.matrix_functions", "_atomic_blocks"),
        ("structax.rules.algebra_extra", "structax.matrix_functions", "_cluster_labels"),
        ("structax.rules.algebra_extra", "structax.matrix_functions", "_function_result"),
        ("structax.rules.algebra_extra", "structax.matrix_functions", "_hermite"),
        ("structax.rules.algebra_extra", "structax.matrix_functions", "_parlett"),
        ("structax.rules.algebra_extra", "structax.matrix_functions", "_polynomial_action"),
        ("structax.rules.algebra_extra", "structax.matrix_functions", "_reorder"),
        ("structax.rules.algebra_extra", "structax.matrix_functions", "_spectrum"),
        (
            "structax.rules.algebra_extra",
            "structax.operators.builders",
            "_permutation_from_bijection",
        ),
        ("structax.rules.cosine_shifted", "structax.operators.helpers", "_action_input"),
        ("structax.rules.cosine_shifted", "structax.operators.helpers", "_array"),
        ("structax.rules.cosine_shifted", "structax.operators.helpers", "_promote"),
        ("structax.rules.cosine_shifted", "structax.queries", "_square"),
        ("structax.rules.cosine_shifted", "structax.queries", "_vector_shape"),
        ("structax.rules.cosine_shifted", "structax.spectral_decompositions", "_matrix_array"),
        (
            "structax.rules.cosine_shifted",
            "structax.spectral_decompositions",
            "_register_krylov_kernel",
        ),
        (
            "structax.rules.factorizations",
            "structax.operators.builders",
            "_permutation_from_bijection",
        ),
        ("structax.rules.facts", "structax.operators.expressions", "_ProductExpression"),
        ("structax.rules.kron_block", "structax.operators.builders", "_permutation_from_bijection"),
        ("structax.rules.shapes", "structax.operators.expressions", "_ProductExpression"),
        ("structax.rules.structured", "structax.sparse_direct.analysis", "_indices"),
        ("structax.rules.structured", "structax.sparse_direct.analysis", "_pattern"),
        ("structax.semiseparable", "structax.backends.jax_parallel", "_MIN_PARALLEL_SIZE"),
        ("structax.semiseparable", "structax.backends.jax_parallel", "_magnitude"),
        ("structax.semiseparable", "structax.backends.jax_parallel", "_on_cpu"),
        ("structax.semiseparable", "structax.operators.helpers", "_array"),
        ("structax.semiseparable", "structax.operators.helpers", "_promote"),
        ("structax.semiseparable", "structax.operators.helpers", "_static_size"),
        ("structax.sparse_direct.analysis", "structax.operators.helpers", "_array"),
        ("structax.sparse_direct.analysis", "structax.operators.helpers", "_static_size"),
        ("structax.sparse_direct.analysis", "structax.queries", "_action_dtype"),
        (
            "structax.sparse_direct.factor",
            "structax.operators.builders",
            "_permutation_from_bijection",
        ),
        ("structax.sparse_direct.updates", "structax.operators.helpers", "_array"),
        ("structax.spectral_decompositions", "structax.queries", "_complex_dtype"),
        ("structax.spectral_decompositions", "structax.queries", "_count"),
        ("structax.spectral_decompositions", "structax.queries", "_real_dtype"),
        ("structax.spectral_decompositions", "structax.queries", "_spectral_count"),
        ("structax.spectral_decompositions", "structax.queries", "_square"),
        ("structax.spectral_decompositions", "structax.queries", "_vector_shape"),
        ("structax.spectral_decompositions", "structax.rules.named", "_precondition"),
        ("structax.spectral_decompositions", "structax.rules.named", "_ritz_count"),
        ("structax.spectral_decompositions", "structax.rules.named", "_start"),
        ("structax.tensor_train", "structax.operators.helpers", "_array"),
        ("structax.tensor_train", "structax.operators.helpers", "_promote"),
        ("structax.tensor_train", "structax.operators.helpers", "_static_size"),
        ("structax.tiled", "structax.operators.base", "_Entrywise"),
        ("structax.tiled", "structax.operators.expressions", "_ProductExpression"),
        ("structax.tiled", "structax.operators.helpers", "_promote"),
        ("structax.tiled", "structax.operators.helpers", "_static_size"),
    }
)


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
    root = Path(__file__).resolve().parents[1] / "src" / "structax"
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
