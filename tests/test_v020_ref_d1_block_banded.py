"""Package boundaries, compatibility, and numerical checks for block-banded operators."""

import ast
from collections import Counter
from importlib import import_module
from importlib.util import resolve_name
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx
from structax.backends import use_backend
from structax.structures.block_banded import (
    BandedQ,
    BlockBanded,
    BlockBidiagonal,
    CyclicReduction,
    block_banded,
    block_bidiagonal,
    block_tridiagonal,
    bordered_block_banded,
    periodic_block_tridiagonal,
    rules,
)

PACKAGE = "structax.structures.block_banded"
ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "src/structax/structures/block_banded"
RULE_NAMES = (
    "diagonal_block_bidiagonal",
    "trace_block_bidiagonal",
    "diagonal_inv_block_bidiagonal",
    "combine_block_banded_terms",
    "multiply_block_banded",
    "combine_block_diagonal_terms",
    "combine_stack_diagonal",
    "multiply_aligned_block_diagonal",
    "through_block_closure",
    "block_closure_form",
    "apply_structured_block_bidiagonal",
    "empty_block_banded",
    "block_tridiagonal_cholesky",
    "block_tridiagonal_lu",
    "solve_block_bidiagonal",
    "solve_structured_block_bidiagonal",
    "solve_dplr_block_bidiagonal",
    "slogdet_structured_block_bidiagonal",
    "logdet_structured_block_bidiagonal",
    "trace_bidiagonal_inverse_product",
    "slogdet_block_bidiagonal",
    "diagonal_inv_block_tridiagonal",
    "solve_cyclic_reduction",
    "banded_qr",
    "least_squares_banded",
    "solvable_banded_qr",
    "slogdet_banded_q",
    "projected_inverse_qr",
)


def _imports():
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
    for module, source, symbol in _imports():
        target = f"{source}.{symbol}" if f"{source}.{symbol}" in order else source
        if target in order:
            assert order[target] < order[module], (module, target)


def test_no_cross_package_private_imports():
    for module, source, symbol in _imports():
        if source == PACKAGE or source.startswith(PACKAGE + "."):
            continue
        assert not any(part.startswith("_") for part in source.split(".")), (module, source)
        assert symbol is None or not symbol.startswith("_"), (module, source, symbol)


def test_exports_and_rule_inventory_are_preserved():
    package = import_module(PACKAGE)
    legacy = import_module("structax.block_banded")
    exported = (
        BandedQ,
        BlockBanded,
        BlockBidiagonal,
        CyclicReduction,
        block_banded,
        block_bidiagonal,
        block_tridiagonal,
        bordered_block_banded,
        periodic_block_tridiagonal,
    )
    for value in exported:
        assert getattr(package, value.__name__) is value
        assert getattr(legacy, value.__name__) is value
        assert value.__name__ in package.__all__
    assert legacy.rules is rules is import_module(f"{PACKAGE}.rules").rules
    assert tuple(rule.name for rule in rules) == RULE_NAMES
    assert Counter(rule.kind for rule in rules) == {
        "reduction": 16,
        "factorization": 11,
        "rewrite": 1,
    }
    assert all(rule in sx.default_rules for rule in rules)
    assert set(package.__all__) <= set(dir(legacy))


def test_redirect_covers_existing_api_and_test_imports():
    legacy = import_module("structax.block_banded")
    package = import_module(PACKAGE)
    paths = [ROOT / "src/structax/api.py", ROOT / "src/structax/__init__.py"]
    paths.extend((ROOT / "tests").glob("test_*.py"))
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module in {
                "structax.block_banded",
                "block_banded",
            }:
                for alias in node.names:
                    assert getattr(legacy, alias.name) is getattr(package, alias.name)


@pytest.mark.parametrize("backend", ("numpy", "jax"))
@pytest.mark.parametrize("positive", (False, True))
def test_solve_logdet_and_cyclic_reduction(backend, positive):
    convert = np.asarray if backend == "numpy" else jnp.asarray
    rng = np.random.default_rng(82)
    lower = rng.normal(scale=0.1, size=(4, 2, 2))
    diagonal = np.repeat(np.array([[[4.0, 0.2], [0.2, 3.0]]]), 5, axis=0)
    upper = lower.swapaxes(-1, -2) if positive else lower * 0.3
    matrix = np.zeros((10, 10))
    for i, d in enumerate(diagonal):
        matrix[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = d
    for i, (lo, up) in enumerate(zip(lower, upper, strict=True)):
        matrix[2 * i + 2 : 2 * i + 4, 2 * i : 2 * i + 2] = lo
        matrix[2 * i : 2 * i + 2, 2 * i + 2 : 2 * i + 4] = up
    rhs = rng.normal(size=(10, 2))
    with jax.enable_x64(), use_backend(backend):
        properties = (sx.positive_definite,) if positive else ()
        operator = block_tridiagonal(convert(lower), convert(diagonal), convert(upper), *properties)
        queries = (
            sx.solve(operator, convert(rhs)),
            sx.solve(operator, convert(rhs), method=CyclicReduction()),
            sx.logdet(operator) if positive else sx.slogdet(operator),
        )
        plan = sx.plan(queries, limits=sx.Limits(form=0))
        assert "solve_cyclic_reduction" in {r.name for r in plan.rules_used}
        results = plan(queries)
        assert all(np.all(np.asarray(r.ok)) for r in results)
        for result in results[:2]:
            np.testing.assert_allclose(result.value, np.linalg.solve(matrix, rhs), atol=2e-13)
        expected = np.linalg.slogdet(matrix)[1] if positive else np.linalg.slogdet(matrix)
        np.testing.assert_allclose(results[2].value, expected, atol=2e-13)


@pytest.mark.parametrize("backend", ("numpy", "jax"))
def test_bordered_block_banded_solve_and_determinant(backend):
    convert = np.asarray if backend == "numpy" else jnp.asarray
    main = np.array([4.0, 5.0, 6.0])
    off = np.array([0.2, -0.3])
    core = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
    border = np.array([[0.1, 0.3, -0.2]])
    corner = np.array([[2.0]])
    matrix = np.block([[core, border.T], [border, corner]])
    rhs = np.arange(4.0)
    with jax.enable_x64(), use_backend(backend):
        operator = block_tridiagonal(convert(off[:, None, None]), convert(main[:, None, None]))
        bordered = bordered_block_banded(operator, convert(border), boundary_block=convert(corner))
        queries = sx.solve(bordered, convert(rhs)), sx.slogdet(bordered)
        plan = sx.plan(queries, limits=sx.Limits(form=0))
        assert "eliminate_block" in {r.name for r in plan.rules_used}
        solution, determinant = plan(queries)
        assert np.all(solution.ok) and np.all(determinant.ok)
        np.testing.assert_allclose(solution.value, np.linalg.solve(matrix, rhs), atol=2e-13)
        np.testing.assert_allclose(determinant.value, np.linalg.slogdet(matrix), atol=2e-13)
