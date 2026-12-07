"""Conceptual rule modules preserve the registry and public helper boundaries."""

import hashlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_layers import _runtime_graph_and_private_imports, _strongly_connected_components

import structax as sx
from structax import preconditioning as pc
from structax.rules import (
    core_rules,
    default_rules,
    kronecker_exponential,
    least_squares,
    lowrank_complement,
    periodic_circulant,
    sampling,
    shifted_spectral,
    unitary_algebra,
)
from structax.rules.structured import circulant_column

# Captured before the reorganization: fingerprints include registry order, names and proofs.
CORE_NAMES_SHA256 = "145c86dd4d4e404e2b0beb3677420f1fe5d35e66a00f0778f0ab5c23ac241895"
CORE_PROOFS_SHA256 = "392932011de9d20ff4083b06bc0ff6a03abb9320aae2a1227e00f3a9cbf1e752"


def test_exact_core_registry_and_proofs_preserved():
    names = tuple(rule.name for rule in core_rules)
    assert len(names) == len(set(names)) == 348
    assert hashlib.sha256("\n".join(names).encode()).hexdigest() == CORE_NAMES_SHA256
    proofs = "\n".join(f"{rule.name}:{rule.proof}" for rule in core_rules)
    assert hashlib.sha256(proofs.encode()).hexdigest() == CORE_PROOFS_SHA256
    assert len(default_rules.rules) == len({rule.name for rule in default_rules}) == 504
    for module in (
        least_squares,
        sampling,
        shifted_spectral,
        unitary_algebra,
        kronecker_exponential,
        periodic_circulant,
        lowrank_complement,
    ):
        for rule in module.rules:
            assert rule.body.__module__ == module.__name__
            assert sum(candidate is rule for candidate in core_rules) == 1
            assert sum(candidate is rule for candidate in default_rules) == 1


def test_no_cross_package_private_imports_in_changed_modules():
    _, _, private = _runtime_graph_and_private_imports()
    callers = {
        "structax.preconditioning",
        "structax.rules.shapes",
        "structax.rules.least_squares",
        "structax.rules.sampling",
        "structax.rules.shifted_spectral",
        "structax.rules.unitary_algebra",
        "structax.rules.kronecker_exponential",
        "structax.rules.periodic_circulant",
        "structax.rules.lowrank_complement",
    }
    assert not {entry for entry in private if entry[0] in callers}
    assert not {entry for entry in private if entry[2] == "_circulant_column"}


def test_rules_are_acyclic_including_paths_outside_the_package():
    modules, edges, _ = _runtime_graph_and_private_imports()
    cycles = _strongly_connected_components(modules, edges)
    assert not [
        cycle for cycle in cycles if any(name.startswith("structax.rules") for name in cycle)
    ]


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64():
        yield


@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
def test_public_circulant_column_respects_orientation(orientation):
    column = np.array([4.0, 0.5 + 0.2j, -0.1j])
    matrix = column[(np.arange(3)[:, None] - np.arange(3)) % 3]
    if orientation in ("transpose", "adjoint"):
        matrix = matrix.T
    if orientation in ("conjugate", "adjoint"):
        matrix = matrix.conj()
    operator = sx.operators.Circulant(column, orientation=orientation)
    np.testing.assert_array_equal(circulant_column(operator), matrix[:, 0])


def test_circulant_kronecker_adi_uses_public_helpers():
    column = np.array([4.0, -0.5, -0.5])
    left = column[(np.arange(3)[:, None] - np.arange(3)) % 3]
    right = np.array([1.0, 2.0])
    operator = sx.kron(sx.circulant(jnp.asarray(column)).H, sx.identity(2)) + sx.kron(
        sx.identity(3), sx.diag(jnp.asarray(right))
    )
    rhs = jnp.arange(1.0, 7.0)
    method = pc.ADI(shifts=(jnp.asarray(np.linalg.eigvalsh(left)), -1.0), rtol=1e-12)
    query = sx.solve(operator, rhs, method=method)
    plan = sx.plan(query, limits=sx.Limits(form=0))
    assert "solve_adi" in plan.explain()
    matrix = np.kron(left, np.eye(2)) + np.kron(np.eye(3), np.diag(right))
    np.testing.assert_allclose(plan(query).unwrap(), np.linalg.solve(matrix, rhs), atol=1e-12)


def test_block_schur_preconditioner_solves_original_system():
    diagonal, coupling = np.array([2.0, 3.0]), np.array([0.5, 1.0])
    a, b = sx.diag(jnp.asarray(diagonal)), sx.diag(jnp.asarray(coupling))
    operator = sx.block(((a, b), (b.H, None)))
    rhs = jnp.arange(1.0, 5.0)
    method = sx.GMRES(
        preconditioner=pc.block_schur_preconditioner(operator), rtol=1e-12, max_iterations=4
    )
    matrix = np.block(
        [[np.diag(diagonal), np.diag(coupling)], [np.diag(coupling), np.zeros((2, 2))]]
    )
    answer = sx.compute(sx.solve(operator, rhs, method=method), limits=sx.Limits(form=0))
    np.testing.assert_allclose(answer.unwrap(), np.linalg.solve(matrix, rhs), atol=1e-12)


def test_graph_probing_uses_public_operator_product():
    matrix = np.array([[4.0, -1.0, 0.0], [-1.0, 3.0, -1.0], [0.0, -1.0, 2.0]])
    rows, columns = np.nonzero(matrix)
    method = pc.GraphProbing(rows, columns)
    answer = sx.compute(sx.diagonal(sx.dense(jnp.asarray(matrix)), method=method))
    np.testing.assert_array_equal(answer.unwrap(), np.diag(matrix))


def test_block_least_squares_matches_dense_reference():
    blocks = np.array([[[1.0], [2.0]], [[3.0], [-1.0]]])
    matrix = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 3.0], [0.0, -1.0]])
    operator = sx.stack(lambda block: sx.dense(block, sx.full_column_rank), jnp.asarray(blocks))
    rhs = jnp.arange(1.0, 5.0)
    query = sx.lstsq(operator, rhs)
    plan = sx.plan(query, limits=sx.Limits(form=2))
    assert "lstsq_stack" in plan.explain()
    np.testing.assert_allclose(
        plan(query).unwrap(), np.linalg.lstsq(matrix, rhs, rcond=None)[0], atol=1e-12
    )


def test_precision_sampling_preserves_the_draw_and_solve():
    diagonal, column = jnp.arange(2.0, 6.0), jnp.ones((4, 1))
    precision = sx.diag(diagonal, sx.positive_definite) + sx.low_rank(column)
    key = jax.random.key(7)
    rules = default_rules.without("root_inverse", "sample_inverse_whitened_update")
    query = sx.sample(sx.inv(precision), key, count=2)
    plan = sx.plan(query, rules=rules, limits=sx.Limits(form=2))
    assert "sample_precision" in plan.explain()
    rhs = sx.compute(sx.sample(precision, key, count=2), rules=rules).unwrap()
    matrix = np.diag(diagonal) + np.ones((4, 4))
    np.testing.assert_allclose(matrix @ plan(query).unwrap(), rhs, atol=1e-12)


def test_cosine_reflective_solve_and_determinant_polynomial():
    n = 5
    modes = np.arange(n)[:, None]
    basis = np.sqrt(2 / n) * np.cos(modes * (np.arange(n) + 0.5) * np.pi / n)
    basis[0] /= np.sqrt(2)
    rhs = np.arange(1.0, n + 1)
    np.testing.assert_allclose(sx.compute(sx.cosine(n) @ rhs).unwrap(), basis @ rhs, atol=1e-12)
    operator = sx.reflective_tridiagonal(n, center=3.0, neighbor=-1.0)
    matrix = np.diag([2.0, 3.0, 3.0, 3.0, 2.0]) - np.eye(n, k=1) - np.eye(n, k=-1)
    query = sx.solve(operator, rhs)
    plan = sx.plan(query, limits=sx.Limits(form=0))
    assert "diagonalize_reflective" in plan.explain()
    np.testing.assert_allclose(plan(query).unwrap(), np.linalg.solve(matrix, rhs), atol=1e-12)
    coefficients = sx.compute(sx.det_poly(operator, n), limits=sx.Limits(form=0)).unwrap()
    for shift in (0.0, 0.5, 2.0):
        np.testing.assert_allclose(
            np.polynomial.polynomial.polyval(shift, coefficients),
            np.linalg.det(np.eye(n) + shift * matrix),
            rtol=1e-12,
        )


def test_shifted_solves_share_the_krylov_space():
    diagonal = jnp.arange(1.0, 5.0)
    operator = sx.linear(
        lambda x, d: d * x, (4, 4), diagonal.dtype, sx.hermitian, inputs=(diagonal,)
    )
    rhs = jnp.ones(4)
    shifts = (0.5, 2.0)
    queries = sx.shifted_solves(
        operator, rhs, shifts, method=sx.CG(preconditioner=None, max_iterations=4, rtol=1e-12)
    )
    plan = sx.plan(queries, limits=sx.Limits(form=0))
    assert "shared_shifted_lanczos" in plan.explain()
    for result, shift in zip(plan(queries), shifts, strict=True):
        np.testing.assert_allclose(result.unwrap(), np.asarray(rhs) / (diagonal + shift))


def test_unitary_cancellation_and_lowrank_complement():
    basis, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(6, 6)))
    unitary = sx.dense(basis, sx.unitary)
    rhs = np.arange(1.0, 7.0)
    query = (unitary @ unitary.H) @ rhs
    plan = sx.plan(query, limits=sx.Limits(form=0))
    assert "apply_unitary_cancellation" in plan.explain()
    np.testing.assert_allclose(plan(query).unwrap(), basis @ basis.T @ rhs, atol=1e-12)
    column = np.linspace(0.1, 0.6, 6)[:, None]
    complement = sx.identity(6) - sx.inv(sx.identity(6) + sx.low_rank(column))
    query = complement @ rhs
    plan = sx.plan(query, limits=sx.Limits(form=1))
    assert "lowrank_inverse_complement" in plan.explain()
    expected = (np.eye(6) - np.linalg.inv(np.eye(6) + column @ column.T)) @ rhs
    np.testing.assert_allclose(plan(query).unwrap(), expected, atol=1e-12)


def test_kronecker_exponential_matches_dense_eigendecomposition():
    left, right = np.array([[0.2, 0.1], [0.1, -0.3]]), np.array([[0.4, 0.2], [0.2, 0.1]])
    operator = sx.kron(sx.dense(left), sx.identity(2)) + sx.kron(sx.identity(2), sx.dense(right))
    matrix = np.kron(left, np.eye(2)) + np.kron(np.eye(2), right)
    values, basis = np.linalg.eigh(matrix)
    rhs = np.arange(1.0, 5.0)
    query = sx.exp(operator) @ rhs
    plan = sx.plan(query, limits=sx.Limits(form=4))
    assert "exponential_kronecker_sum" in plan.explain()
    expected = (basis * np.exp(values)) @ basis.T @ rhs
    np.testing.assert_allclose(plan(query).unwrap(), expected, atol=1e-12)


def test_periodic_restriction_preserves_circulant_action():
    column = np.exp(-np.arange(12.0))
    restriction = sx.kron(sx.identity(4), sx.select(np.array([1]), 3))
    query = (restriction @ sx.circulant(column) @ restriction.H) @ np.ones(4)
    plan = sx.plan(query, limits=sx.Limits(form=0))
    assert "subsample_circulant" in plan.explain()
    matrix = column[(np.arange(12)[:, None] - np.arange(12)) % 12]
    indices = np.arange(1, 12, 3)
    np.testing.assert_allclose(plan(query).unwrap(), matrix[np.ix_(indices, indices)] @ np.ones(4))
