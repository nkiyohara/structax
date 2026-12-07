"""Relocated structures keep their dependency DAG and numerical behavior."""

import ast
from graphlib import TopologicalSorter
from importlib import import_module
from importlib.util import resolve_name
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

import structax as sx
from structax.structures import sparse_direct, tensor_train, tiled

ROOT = Path(__file__).resolve().parents[1] / "src" / "structax"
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
    for prefix in ("structax", "structax.structures"):
        for suffix in MODULES:
            name = f"{prefix}.{suffix}"
            path = ROOT.parent.joinpath(*name.split("."))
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


@pytest.mark.parametrize("suffix", MODULES)
def test_direct_imports_and_compatibility_redirects(suffix):
    relocated = import_module(f"structax.structures.{suffix}")
    legacy = import_module(f"structax.{suffix}")
    for name, value in vars(relocated).items():
        # Importing a legacy submodule installs its redirect on the parent package.
        if not name.startswith("__") and not isinstance(value, ModuleType):
            assert getattr(legacy, name) is value
    with pytest.raises(AttributeError):
        getattr(legacy, "missing_structure_attribute")


def test_legacy_explicit_imports_preserve_internal_identity():
    from structax.sparse_direct.analysis import StaticSparse, stored_values
    from structax.sparse_direct.factor import _SparsePermutation
    from structax.sparse_direct.kernels import _register_sparse_backend
    from structax.sparse_direct.selected_inverse import _SelectedSparseTriangular

    assert StaticSparse is sparse_direct.StaticSparse
    assert stored_values is sparse_direct.analysis.stored_values
    assert _SparsePermutation is sparse_direct.factor._SparsePermutation
    assert _register_sparse_backend is sparse_direct.kernels._register_sparse_backend
    assert _SelectedSparseTriangular is sparse_direct.selected_inverse._SelectedSparseTriangular


def test_sparse_direct_solve_and_selected_inverse():
    matrix = np.array([[4.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 3.0]], dtype=np.float32)
    rows, cols = np.nonzero(matrix)
    operator = sparse_direct.static_sparse(
        matrix[rows, cols], rows, cols, matrix.shape, sx.positive_definite
    )
    assert type(operator).__module__ == "structax.structures.sparse_direct.analysis"
    rhs = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    queries = (sx.solve(operator, rhs), sx.diagonal(sx.inv(operator)), sx.logdet(operator))
    plan = sx.plan(queries, limits=sx.Limits(form=0))
    answers = plan(queries)
    assert all(answer.ok for answer in answers)
    assert "sparse_cholesky" in {rule.name for rule in plan.rules_used}
    for answer, expected in zip(
        answers,
        (
            np.linalg.solve(matrix, rhs),
            np.diag(np.linalg.inv(matrix)),
            np.linalg.slogdet(matrix)[1],
        ),
        strict=True,
    ):
        np.testing.assert_allclose(answer.value, expected, rtol=2e-6, atol=2e-7)


def test_tiled_kernel_apply_and_diagonal():
    points = np.arange(5, dtype=np.float64)

    def block(x, y):
        assert len(x) <= 2 and len(y) <= 2
        return 1 + x[:, None] * y[None, :]

    operator = tiled.tiled_kernel(block, points, tile_size=2)
    assert type(operator).__module__ == "structax.structures.tiled"
    matrix = 1 + points[:, None] * points[None, :]
    queries = (operator @ points, sx.diagonal(operator))
    answers = sx.compute(queries, limits=sx.Limits(form=0))
    assert all(answer.ok for answer in answers)
    np.testing.assert_allclose(answers[0].value, matrix @ points)
    np.testing.assert_allclose(answers[1].value, np.diag(matrix))


def test_tensor_train_apply_and_trace():
    left = np.array([[2.0, 1.0], [0.0, 3.0]])
    right = np.array([[4.0, -1.0], [2.0, 5.0]])
    operator = tensor_train.tensor_train((left[None, :, :, None], right[None, :, :, None]))
    assert type(operator).__module__ == "structax.structures.tensor_train"
    matrix = np.kron(left, right)
    rhs = np.arange(4, dtype=np.float64)
    answers = sx.compute((operator @ rhs, sx.trace(operator)), limits=sx.Limits(form=0))
    assert all(answer.ok for answer in answers)
    np.testing.assert_allclose(answers[0].value, matrix @ rhs)
    np.testing.assert_allclose(answers[1].value, np.trace(matrix))
