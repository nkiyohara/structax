"""Phase 1, second slice: least squares, singular values and matrix functions, on JAX
in float64, against dense references on small synthetic matrices."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sla

import structax as stx
from structax.backends import use_backend
from structax.functions.spectral import eigenpairs, singular_triplets
from structax.operators import exp, log, power, sqrt
from structax.queries import SVDvals, lstsq

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(3)


def spd(size):
    x = rng.standard_normal((size, size))
    return x @ x.T + size * np.eye(size)


tall = rng.standard_normal((9, 4))

wide = rng.standard_normal((3, 7))

deficient = rng.standard_normal((8, 2)) @ rng.standard_normal((2, 5))

p, q = spd(4), spd(3)


def test_least_squares_of_a_tall_matrix():
    A = stx.dense(tall, stx.full_column_rank)
    b = rng.standard_normal(9)
    x = stx.compute(lstsq(A, b), return_result=True)
    assert x.ok and np.allclose(x.value, np.linalg.lstsq(tall, b, rcond=None)[0])
    assert "qr" in stx.explain(lstsq(A, b))


def test_minimum_norm_solution_of_a_wide_matrix():
    A = stx.dense(wide, stx.full_row_rank)
    b = rng.standard_normal((3, 2))
    x = stx.compute(lstsq(A, b), return_result=True)
    assert x.ok and np.allclose(x.value, np.linalg.pinv(wide) @ b)


def test_rank_deficient_least_squares_with_a_stated_truncation():
    b = rng.standard_normal(8)
    x = stx.compute(lstsq(stx.dense(deficient), b, rtol=1e-10), return_result=True)
    assert x.ok and np.allclose(x.value, np.linalg.pinv(deficient, rcond=1e-10) @ b)


def test_least_squares_through_a_kronecker_product():
    A = stx.kron(stx.dense(tall, stx.full_column_rank), stx.dense(p, stx.positive_definite))
    b = rng.standard_normal(36)
    x = stx.compute(lstsq(A, b), return_result=True)
    assert x.ok and np.allclose(x.value, np.linalg.lstsq(np.kron(tall, p), b, rcond=None)[0])


def test_a_least_squares_residual_is_checked_for_orthogonality():
    x = stx.compute(
        lstsq(stx.dense(tall, stx.full_column_rank), rng.standard_normal(9)), return_result=True
    )
    assert x.diagnostics.backward_error < 1e-14


def test_singular_values():
    query = stx.svdvals(stx.dense(deficient))
    plan = stx.plan(query)
    assert isinstance(query, SVDvals) and repr(query).startswith("SVDvals(")
    assert plan.explain().splitlines()[0] == "svdvals(K)"
    values = plan(query)
    assert np.allclose(values, np.linalg.svd(deficient, compute_uv=False))
    kron_values = stx.compute(stx.svdvals(stx.kron(stx.dense(tall), stx.dense(wide))))
    reference = np.linalg.svd(np.kron(tall, wide), compute_uv=False)
    assert np.allclose(kron_values, reference[: kron_values.shape[0]])


@pytest.mark.parametrize(
    "function,reference",
    [
        (sqrt, sla.sqrtm),
        (exp, sla.expm),
        (log, sla.logm),
        (lambda a: power(a, -0.5), lambda m: np.linalg.inv(sla.sqrtm(m))),
    ],
)
def test_functions_of_a_positive_definite_matrix(function, reference):
    A = stx.dense(p, stx.positive_definite)
    y = rng.standard_normal(4)
    value = stx.compute(stx.apply(function(A), y))
    assert np.allclose(value, np.real(reference(p)) @ y)


def test_a_function_of_a_kronecker_product_stays_factored():
    A = stx.kron(stx.dense(p, stx.positive_definite), stx.dense(q, stx.positive_definite))
    y = rng.standard_normal(12)
    value = stx.compute(stx.apply(sqrt(A), y))
    assert np.allclose(value, np.real(sla.sqrtm(np.kron(p, q))) @ y)
    assert "form_matrix" not in stx.explain(stx.apply(sqrt(A), y))


def test_an_eigenvalue_outside_the_domain_is_violated():
    indefinite = stx.dense(np.diag([1.0, -2.0, 3.0]), stx.hermitian)
    answer = stx.compute(stx.apply(log(indefinite), np.ones(3)), return_result=True)
    assert answer.status == stx.Status.VIOLATED and np.all(np.isnan(answer.value))


def test_gradients_of_least_squares_and_of_a_matrix_function():
    b = jnp.asarray(rng.standard_normal(9))
    y = jnp.asarray(rng.standard_normal(4))

    def fit(m):
        return jnp.sum(stx.compute(lstsq(stx.dense(m, stx.full_column_rank), b)) ** 2)

    def dense_fit(m):
        return jnp.sum(jnp.linalg.lstsq(m, b)[0] ** 2)

    def root(m):
        return jnp.sum(stx.compute(stx.apply(sqrt(stx.dense(m, stx.positive_definite)), y)))

    def dense_root(m):
        values, vectors = jnp.linalg.eigh(m)
        return jnp.sum(vectors @ (jnp.sqrt(values) * (vectors.T @ y)))

    assert np.allclose(jax.grad(fit)(jnp.asarray(tall)), jax.grad(dense_fit)(jnp.asarray(tall)))
    gradient, reference = jax.grad(root)(jnp.asarray(p)), jax.grad(dense_root)(jnp.asarray(p))
    assert np.allclose(gradient + gradient.T, reference + reference.T)


def test_direct_singular_triplets():
    matrix = np.array([[1.0, 2.0], [-0.5, 3.0], [2.0, 0.4]])
    with use_backend("numpy"):
        left, values, right = stx.compute(
            singular_triplets(stx.dense(matrix)), return_result=True
        ).unwrap()
    np.testing.assert_allclose(values, np.linalg.svd(matrix, compute_uv=False), atol=1e-13)
    np.testing.assert_allclose((left * values) @ right.T, matrix, atol=1e-13)
    np.testing.assert_allclose(left.T @ left, np.eye(2), atol=1e-13)
    np.testing.assert_allclose(right.T @ right, np.eye(2), atol=1e-13)


def test_direct_general_eigenpairs_through_schur():
    matrix = np.array([[1.0, -4.0, 0.5], [1.0, 1.0, 0.2], [0.0, 0.0, -3.0]])
    with use_backend("numpy"):
        query = eigenpairs(stx.dense(matrix))
        plan = stx.plan(query)
        assert any(instruction.op == "schur" for instruction in plan._program.body)
        values, vectors = plan(query, return_result=True).unwrap()
    np.testing.assert_allclose(np.sort_complex(values), np.sort_complex(np.linalg.eigvals(matrix)))
    np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=1e-13)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=0), 1, atol=1e-13)
