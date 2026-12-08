"""Phase 1, first slice: structured matrices, on JAX in float64.

Each case is checked against a dense reference on small synthetic matrices.
"""

from functools import cache
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sla
from support.cases import representative_cases

import structax as sx
from structax.operators import banded, circulant, direct_sum, fourier, sine, toeplitz

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(1)

m, n = 5, 8


def spd(size):
    x = rng.standard_normal((size, size))
    return x @ x.T + size * np.eye(size)


def symmetric_circulant_column(size, shift):
    column = np.zeros(size)
    column[0], column[1], column[-1] = shift, 1.0, 1.0
    return column


def band_matrix(bands, offsets, size):
    return sum(np.diag(b, k) for b, k in zip(bands, offsets, strict=True))


def test_mapped_banded_solves_keep_the_shared_pivot_check():
    def query(pivot):
        upper = banded((np.array([pivot, 2.0, 4.0]), np.array([0.5, 0.5])), (0, 1))
        return sx.diagonal(sx.inv(upper))

    plan = sx.plan(query(1.0), limits=sx.Limits(form=0))
    good = plan(query(1.0))
    assert good.ok
    np.testing.assert_allclose(good.value, [1.0, 0.5, 0.25])
    unresolved = plan(query(1e-30))
    assert unresolved.status == sx.Status.UNRESOLVED
    assert np.isnan(unresolved.value).all()


a, c = spd(m), spd(m)

cp, cq = symmetric_circulant_column(n, 4.0), symmetric_circulant_column(n, 3.0)

general_column = rng.standard_normal(n)

toeplitz_column = 0.5 ** np.arange(n)

tri = [np.full(n, 4.0), np.full(n - 1, -1.0), np.full(n - 1, -1.0)]

general_bands = [rng.standard_normal(n) + 4, rng.standard_normal(n - 1), rng.standard_normal(n - 2)]

blocks = np.stack([spd(3) for _ in range(4)])


@cache
def operators():
    """The operators, each built only when its own test runs."""
    A = sx.dense(a, sx.positive_definite)
    C = sx.dense(c, sx.positive_semidefinite)

    def P():
        return circulant(cp, sx.positive_definite)

    def Q():
        return circulant(cq, sx.positive_semidefinite)

    def T2():
        return toeplitz(np.array([4.0, -1.0]), sx.positive_definite, n=n)

    def T3():
        return toeplitz(np.array([1.0, 0.5]), sx.positive_semidefinite, n=n)

    cases = {
        "circulant": lambda: (P(), sla.circulant(cp)),
        "general circulant": lambda: (
            circulant(general_column + np.eye(n)[0] * 6),
            sla.circulant(general_column + np.eye(n)[0] * 6),
        ),
        "Toeplitz": lambda: (
            toeplitz(toeplitz_column, sx.positive_definite),
            sla.toeplitz(toeplitz_column),
        ),
        "tridiagonal Toeplitz": lambda: (T2(), sla.toeplitz(np.r_[4.0, -1.0, np.zeros(n - 2)])),
        "banded": lambda: (
            banded(tri, [0, 1, -1], sx.positive_definite),
            band_matrix(tri, [0, 1, -1], n),
        ),
        "general banded": lambda: (
            banded(general_bands, [0, -1, 2]),
            band_matrix(general_bands, [0, -1, 2], n),
        ),
        "Kronecker sum over circulants": lambda: (
            sx.kron(A, P()) + sx.kron(C, Q()),
            np.kron(a, sla.circulant(cp)) + np.kron(c, sla.circulant(cq)),
        ),
        "Kronecker sum over a sine axis": lambda: (
            sx.kron(A, T2()) + sx.kron(C, T3()),
            np.kron(a, sla.toeplitz(np.r_[4.0, -1.0, np.zeros(n - 2)]))
            + np.kron(c, sla.toeplitz(np.r_[1.0, 0.5, np.zeros(n - 2)])),
        ),
        "direct_sum": lambda: (
            direct_sum(lambda block: sx.dense(block, sx.positive_definite), blocks),
            sla.block_diag(*blocks),
        ),
    }
    return SimpleNamespace(A=A, C=C, cases=cases)


CASES = [
    "circulant",
    "general circulant",
    "Toeplitz",
    "tridiagonal Toeplitz",
    "banded",
    "general banded",
    "Kronecker sum over circulants",
    "Kronecker sum over a sine axis",
    "direct_sum",
]

DEFINITE = [
    "circulant",
    "Toeplitz",
    "tridiagonal Toeplitz",
    "banded",
    "Kronecker sum over circulants",
    "direct_sum",
]


@pytest.mark.slow
@pytest.mark.parametrize("name", CASES)
def test_solve_and_determinant_match_the_dense_reference(name):
    operator, reference = operators().cases[name]()
    y = rng.standard_normal(reference.shape[0])
    x, determinant = sx.compute((sx.solve(operator, y), sx.slogdet(operator)))
    assert x.ok and np.allclose(x.value, np.linalg.solve(reference, y))
    assert determinant.ok
    assert np.allclose(determinant.value[1], np.linalg.slogdet(reference)[1])


@pytest.mark.parametrize("name", DEFINITE)
def test_log_determinant_and_inverse_diagonal(name):
    operator, reference = operators().cases[name]()
    logdet, variances = sx.compute((sx.logdet(operator), sx.diagonal(sx.inv(operator))))
    assert logdet.ok and np.allclose(logdet.value, np.linalg.slogdet(reference)[1])
    assert variances.ok and np.allclose(variances.value, np.diag(np.linalg.inv(reference)))


def test_no_structured_matrix_is_formed():
    """The default limit allows nothing larger than an input array, which for a
    Toeplitz matrix is its first column."""
    large = toeplitz(0.5 ** np.arange(64), sx.positive_definite)
    plan = sx.plan(sx.solve(large, np.ones(64)))
    assert "solve_toeplitz" in plan.explain()


def test_a_general_toeplitz_matrix_says_what_would_work():
    from structax.structures.displacement import rules as displacement_rules

    matrix = toeplitz(general_column, row=general_column[::-1])
    without_displacement = sx.rules.default_rules.without(*(r.name for r in displacement_rules))
    with pytest.raises(sx.PlanningError, match=r"Limits\(form="):
        sx.plan(sx.solve(matrix, np.ones(n)), rules=without_displacement)
    answer = sx.compute(sx.solve(matrix, np.ones(n)))
    assert answer.ok


def test_eigenvalues_of_a_tridiagonal_toeplitz_matrix():
    T = toeplitz(np.array([4.0, -1.0]), sx.positive_definite, n=n)
    values = sx.compute(sx.eigvals(T)).value
    k = np.arange(1, n + 1)
    assert np.allclose(np.sort(values), np.sort(4.0 - 2.0 * np.cos(k * np.pi / (n + 1))))


def test_transforms_are_unitary_leaves():
    F, S = fourier(n), sine(n)
    x = rng.standard_normal(n)
    assert np.allclose(np.asarray(F.matvec(x)), np.fft.fft(x, norm="ortho"))
    assert np.allclose(np.asarray(S.matvec(S.matvec(x))), x)
    assert sx.unitary in sx.rules.infer(F, sx.rules.default_rules)


def test_cost_of_a_circulant_solve_is_n_log_n():
    P = circulant(cp, sx.positive_definite)
    report = str(sx.cost(sx.solve(P, np.ones(n)), names=[(P, "n")]))
    assert "log₂(n)" in report and "n^2" not in report


def test_gradient_of_a_circulant_log_determinant():
    def loss(column):
        return sx.compute(sx.logdet(circulant(column, sx.positive_definite))).value

    def reference(column):
        index = (jnp.arange(n)[:, None] - jnp.arange(n)[None, :]) % n
        return jnp.linalg.slogdet(column[index])[1]

    assert np.allclose(jax.grad(loss)(jnp.asarray(cp)), jax.grad(reference)(jnp.asarray(cp)))


def test_gradient_of_a_banded_log_determinant():
    def loss(diagonal):
        bands = [diagonal, tri[1], tri[2]]
        return sx.compute(sx.logdet(banded(bands, [0, 1, -1], sx.positive_definite))).value

    def reference(diagonal):
        matrix = jnp.diag(diagonal) + jnp.diag(tri[1], 1) + jnp.diag(tri[2], -1)
        return jnp.linalg.slogdet(matrix)[1]

    assert np.allclose(
        jax.grad(loss)(jnp.asarray(tri[0])), jax.grad(reference)(jnp.asarray(tri[0]))
    )


@pytest.mark.parametrize(*representative_cases(("name", CASES)))
def test_solve_and_determinant_match_the_dense_reference_smoke(name):
    test_solve_and_determinant_match_the_dense_reference(name)
