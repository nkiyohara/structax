"""Direct function-package imports, dependency boundaries and dense references."""

import importlib
import subprocess
import sys

import numpy as np
import pytest
from test_layers import _runtime_graph_and_private_imports, _strongly_connected_components

import structax as sx
from structax import functions
from structax.backends import use_backend
from structax.functions import matrix_functions as mf
from structax.functions import spectral
from structax.functions.matrix_functions import cos, inv_sqrt
from structax.functions.spectral import eigenpairs, singular_triplets

PACKAGE = "structax.functions"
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
    members = {name for name in modules if name == PACKAGE or name.startswith(PACKAGE + ".")}
    expected = {PACKAGE, f"{PACKAGE}.matrix_functions", f"{PACKAGE}.spectral"}
    expected.update(f"{PACKAGE}.matrix_functions.{name}" for name in MATRIX_MODULES)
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


def test_functions_have_no_cross_package_private_imports():
    _, _, private_imports = _runtime_graph_and_private_imports()
    assert not {
        (source, target, name)
        for source, target, name in private_imports
        if source == PACKAGE
        or source.startswith(PACKAGE + ".")
        or target == PACKAGE
        or target.startswith(PACKAGE + ".")
    }


def test_direct_exports_and_rule_identity():
    assert cos is mf.cos is functions.cos is sx.cos
    assert eigenpairs is spectral.eigenpairs is functions.eigenpairs is sx.eigenpairs
    assert singular_triplets is functions.singular_triplets is sx.singular_triplets
    assert cos.__module__ == f"{PACKAGE}.matrix_functions.scalar"
    assert spectral.Eigenpairs.__module__ == f"{PACKAGE}.spectral"
    assert mf.LanczosFunction.__module__ == f"{PACKAGE}.matrix_functions.krylov"
    assert functions.rules == (*mf.rules, *spectral.rules)
    assert len(mf.rules) == 24
    assert len(spectral.rules) == 17
    for rule in functions.rules:
        assert sum(candidate is rule for candidate in sx.rules.default_rules) == 1
    for name in functions.__all__:
        assert getattr(functions, name) is not None
    for name in MATRIX_MODULES:
        module = importlib.import_module(f"{PACKAGE}.matrix_functions.{name}")
        assert module.__name__ == f"{PACKAGE}.matrix_functions.{name}"


@pytest.mark.parametrize(
    "module",
    ("spectral", "matrix_functions", *(f"matrix_functions.{name}" for name in MATRIX_MODULES)),
)
def test_cold_direct_imports(module):
    script = f"""
import importlib
module = importlib.import_module("{PACKAGE}.{module}")
from structax.functions import rules
from structax.rules import default_rules
assert importlib.import_module(module.__name__) is module
assert len(rules) == 41
assert all(sum(candidate is rule for candidate in default_rules) == 1 for rule in rules)
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_direct_hermitian_matrix_function_and_eigenpairs():
    matrix = np.array([[2.0, 0.4, 0.0], [0.4, 3.0, 0.2], [0.0, 0.2, 4.0]])
    expected_values, expected_vectors = np.linalg.eigh(matrix)
    expected_function = (expected_vectors / np.sqrt(expected_values)) @ expected_vectors.T
    with use_backend("numpy"):
        operator = sx.dense(matrix, sx.positive_definite)
        actual = sx.compute(sx.matrix(inv_sqrt(operator))).unwrap()
        values, vectors = sx.compute(eigenpairs(operator)).unwrap()
    np.testing.assert_allclose(actual, expected_function, atol=1e-13)
    np.testing.assert_allclose(values, expected_values, atol=1e-13)
    np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=1e-13)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(3), atol=1e-13)


def test_direct_singular_triplets():
    matrix = np.array([[1.0, 2.0], [-0.5, 3.0], [2.0, 0.4]])
    with use_backend("numpy"):
        left, values, right = sx.compute(singular_triplets(sx.dense(matrix))).unwrap()
    np.testing.assert_allclose(values, np.linalg.svd(matrix, compute_uv=False), atol=1e-13)
    np.testing.assert_allclose((left * values) @ right.T, matrix, atol=1e-13)
    np.testing.assert_allclose(left.T @ left, np.eye(2), atol=1e-13)
    np.testing.assert_allclose(right.T @ right, np.eye(2), atol=1e-13)


def test_direct_matrix_function_schur_parlett():
    nilpotent = np.array([[0.0, 0.7, -0.2], [0.0, 0.0, 0.5], [0.0, 0.0, 0.0]])
    matrix = 0.3 * np.eye(3) + nilpotent
    expected = (
        np.cos(0.3) * np.eye(3)
        - np.sin(0.3) * nilpotent
        - np.cos(0.3) / 2 * (nilpotent @ nilpotent)
    )
    with use_backend("numpy"):
        query = sx.matrix(cos(sx.dense(matrix)))
        plan = sx.plan(query)
        assert "matrix_function_schur" in plan.explain()
        np.testing.assert_allclose(plan(query).unwrap(), expected, atol=1e-13)


def test_direct_general_eigenpairs_through_schur():
    matrix = np.array([[1.0, -4.0, 0.5], [1.0, 1.0, 0.2], [0.0, 0.0, -3.0]])
    with use_backend("numpy"):
        query = eigenpairs(sx.dense(matrix))
        plan = sx.plan(query)
        assert any(instruction.op == "schur" for instruction in plan.program.body)
        values, vectors = plan(query).unwrap()
    np.testing.assert_allclose(np.sort_complex(values), np.sort_complex(np.linalg.eigvals(matrix)))
    np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=1e-13)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=0), 1, atol=1e-13)
