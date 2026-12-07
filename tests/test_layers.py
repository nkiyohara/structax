"""The layers of Structax, from lowest to highest, and a check that no module imports
from a layer above its own."""

import ast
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

    root = Path(__file__).resolve().parents[1] / "src" / "structax"
    submodules = allowed.keys() - {"structax"}
    violations = []
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root.parent).with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        package = ".".join(parts[:-1])
        owner = module.split(".")[1] if "." in module else module
        if owner not in allowed:
            violations.append(f"{module} has no declared layer")
            continue
        for line, name in _imports(path, package, submodules):
            target = name.split(".")[1] if "." in name else name
            if target not in allowed[owner]:
                violations.append(f"{module}:{line} imports {name}")
    assert not violations, "\n" + "\n".join(violations)
