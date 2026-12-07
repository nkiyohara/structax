"""Package boundaries and numerical contracts for the semiseparable split."""

import ast
import importlib
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

import jax
import numpy as np
import pytest

import structax as sx
from structax.kernels.scans import semiseparable_associative_scan, semiseparable_scan
from structax.structures.semiseparable import (
    Semiseparable,
    SemiseparableTriangular,
    causal_ssm,
    rules,
    semiseparable,
    semiseparable_triangular,
)

PACKAGE = "structax.structures.semiseparable"
ROOT = Path(__file__).resolve().parents[1] / "src" / "structax" / "structures" / "semiseparable"


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64():
        yield


def test_internal_imports_are_acyclic_and_external_imports_are_public():
    paths = {PACKAGE: ROOT / "__init__.py"}
    paths.update(
        {f"{PACKAGE}.{name}": ROOT / f"{name}.py" for name in ("operators", "algorithms", "rules")}
    )
    graph = {name: set() for name in paths}
    for module, path in paths.items():
        package = PACKAGE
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
    assert graph[f"{PACKAGE}.algorithms"] == set()
    assert graph[f"{PACKAGE}.operators"] == {f"{PACKAGE}.algorithms"}
    assert graph[f"{PACKAGE}.rules"] == {f"{PACKAGE}.operators", f"{PACKAGE}.algorithms"}


def test_public_exports_redirect_and_scan_aliases():
    package = importlib.import_module(PACKAGE)
    redirect = importlib.import_module("structax.semiseparable")
    assert redirect.__all__ == package.__all__
    for name in package.__all__:
        assert getattr(redirect, name) is getattr(package, name)
        assert name in dir(redirect)
    assert Semiseparable.__module__ == f"{PACKAGE}.operators"
    assert SemiseparableTriangular.__module__ == f"{PACKAGE}.operators"
    assert sx.semiseparable is semiseparable
    assert sx.semiseparable_triangular is semiseparable_triangular
    assert sx.causal_ssm is causal_ssm
    assert redirect.semiseparable_scan is package.semiseparable_scan is semiseparable_scan
    assert (
        redirect.semiseparable_associative_scan
        is package.semiseparable_associative_scan
        is semiseparable_associative_scan
    )
    for name in ("_semiseparable_scan", "_semiseparable_associative_scan"):
        assert getattr(redirect, name) is getattr(package, name)
        assert getattr(package, name).__name__ == name
    assert len(rules) == 16
    assert len({rule.name for rule in rules}) == 16
    assert all(rule in sx.rules.default_rules for rule in rules)


@pytest.mark.parametrize("chunk_size", [None, 3])
@pytest.mark.parametrize("shift", [0.0, 0.25])
def test_solve_logdet_and_diagonal_without_dense_formation(chunk_size, shift):
    n = 7
    diagonal = np.linspace(2.0, 3.0, n)
    u = np.linspace(0.1, 0.2, n)[:, None]
    v = np.linspace(0.2, 0.3, n)[:, None]
    transitions = np.full((n - 1, 1), 0.5)
    lower = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            lower[i, j] = u[i, 0] * 0.5 ** (i - j) * v[j, 0]
    matrix = np.diag(diagonal + shift) + lower + lower.T
    operator = semiseparable(
        diagonal, u, v, transitions, sx.positive_definite, chunk_size=chunk_size
    )
    if shift:
        operator = sx.assume(operator + sx.diag(np.full(n, shift)), sx.positive_definite)
    rhs = np.arange(2 * n, dtype=float).reshape(n, 2) / n
    inverse = sx.inv(operator)
    cases = (
        (sx.apply(operator, rhs), matrix @ rhs),
        (sx.solve(operator, rhs), np.linalg.solve(matrix, rhs)),
        (sx.logdet(operator), np.linalg.slogdet(matrix)[1]),
        (sx.diagonal(operator), np.diag(matrix)),
        (sx.diagonal(inverse), np.diag(np.linalg.inv(matrix))),
    )
    for query, expected in cases:
        result = sx.compute(query, limits=sx.Limits(form=0))
        assert result.ok
        np.testing.assert_allclose(result.value, expected, rtol=1e-12, atol=1e-12)
