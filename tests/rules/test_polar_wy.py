"""Thin Gram reductions and costed compact rank-one updates."""

from functools import reduce
from operator import matmul

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax.rules import polar_wy

RULES = stx.rules.default_rules


@pytest.fixture(autouse=True)
def double_precision():
    with jax.enable_x64():
        yield


def _polar(a, side, function):
    x = stx.dense(a)
    return x @ function(x.H @ x) if side == "right" else function(x @ x.H) @ x


@pytest.mark.parametrize("side,shape", [("right", (7, 3)), ("left", (3, 7))])
@pytest.mark.parametrize("power", [False, True])
def test_polar_apply_uses_thin_svd(side, shape, power):
    rng = np.random.default_rng(15)
    x = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    rhs = jnp.asarray(rng.normal(size=(shape[1], 2)))
    function = (lambda a: stx.power(a, -0.5)) if power else stx.inv_sqrt
    query = stx.apply(_polar(x, side, function), rhs)
    planned = stx.plan(query, limits=stx.Limits(form=0), rules=RULES)
    assert planned.forward.assembled.choice[planned.forward.graph.roots[0][0]].rule is (
        polar_wy.apply_polar
    )
    (svd,) = (ins for ins in planned.forward.assembled.program.body if ins.op == "svd")
    assert svd.inputs[0].shape == (max(shape), min(shape))
    answer = planned(query, return_result=True)
    assert np.all(answer.ok)
    u, _, vh = np.linalg.svd(x, full_matrices=False)
    np.testing.assert_allclose(answer.value, u @ vh @ rhs, atol=2e-12)


@pytest.mark.parametrize(
    "singular,status", [(0.0, stx.Status.VIOLATED), (1e-20, stx.Status.UNRESOLVED)]
)
def test_polar_reports_singular_or_unresolved_gram(singular, status):
    x = jnp.array([[1.0, 0], [0.0, singular], [0.0, 0.0]])
    query = stx.apply(_polar(x, "right", stx.inv_sqrt), jnp.ones(2))
    answer = stx.compute(query, limits=stx.Limits(form=0), rules=RULES, return_result=True)
    assert answer.status == status
    assert np.isnan(answer.value).all()


@pytest.mark.parametrize("side,shape", [("right", (5, 2)), ("left", (2, 5)), ("right", (2, 2))])
def test_polar_derivative_at_repeated_singular_values(side, shape):
    rng = np.random.default_rng(7)
    x = jnp.eye(*shape, dtype=jnp.complex128) * (1 + 1j)
    rhs = jnp.asarray(rng.normal(size=shape[1]) + 1j * rng.normal(size=shape[1]))
    dx = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    db = 0.3 * rhs.conj()

    def query(a, b):
        return stx.apply(_polar(a, side, stx.inv_sqrt), b)

    planned = stx.plan(query(x, rhs), limits=stx.Limits(form=0), rules=RULES)
    function = jax.jit(lambda a, b: planned(query(a, b)))
    _, tangent = jax.jvp(function, (x, rhs), (dx, db))

    def reference(a, b):
        u, _, vh = np.linalg.svd(a, full_matrices=False)
        return u @ vh @ b

    eps = 1e-5
    expected = (
        reference(x + eps * dx, rhs + eps * db) - reference(x - eps * dx, rhs - eps * db)
    ) / (2 * eps)
    np.testing.assert_allclose(tangent, expected, atol=3e-9)
    _, pullback = jax.vjp(function, x, rhs)
    seed = jnp.array(rng.normal(size=shape[0]) + 1j * rng.normal(size=shape[0]))
    a_bar, b_bar = pullback(seed)
    np.testing.assert_allclose(
        jnp.sum(a_bar * dx).real + jnp.sum(b_bar * db).real,
        jnp.sum(seed * tangent).real,
        atol=2e-12,
    )


def test_trace_gram_root_without_forming_gram():
    rng = np.random.default_rng(2)
    a = jnp.asarray(rng.normal(size=(13, 3)))
    x = stx.dense(a)
    query = stx.trace(stx.sqrt(x @ x.H))
    answer = stx.compute(query, limits=stx.Limits(form=0), rules=RULES, return_result=True)
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.svd(a, compute_uv=False).sum(), atol=2e-12)


def test_trace_gram_root_of_a_product():
    rng = np.random.default_rng(4)
    r = jnp.asarray(rng.normal(size=(10, 6)))
    s = jnp.asarray(rng.normal(size=(10, 2)))
    x = stx.dense(r).H @ stx.dense(s)
    query = stx.trace(stx.sqrt(x @ x.H))
    answer = stx.compute(query, limits=stx.Limits(form=12), rules=RULES, return_result=True)
    assert answer.ok
    np.testing.assert_allclose(
        answer.value, np.linalg.svd(r.T @ s, compute_uv=False).sum(), atol=2e-12
    )


@pytest.mark.parametrize(
    "columns,form,compact", [(1, None, False), (32, 96, True), (32, 95, False)]
)
def test_compact_wy_cost_limits_and_singular_steps(columns, form, compact):
    n = 32
    rng = np.random.default_rng(3)
    u = rng.normal(size=(n, 3)) / 10 + 1j * rng.normal(size=(n, 3)) / 10
    v = rng.normal(size=(n, 3)) / 10 + 1j * rng.normal(size=(n, 3)) / 10
    u[:, 0] = v[:, 0] = np.eye(n)[:, 0]
    weights = (1, 0.4 + 0.2j, -0.3)
    steps = [
        stx.identity(n)
        - w * stx.low_rank(jnp.asarray(u[:, i : i + 1]), jnp.asarray(v[:, i : i + 1]))
        for i, w in enumerate(weights)
    ]
    explicit = [np.eye(n) - w * np.outer(u[:, i], v[:, i].conj()) for i, w in enumerate(weights)]
    rhs = jnp.asarray(rng.normal(size=(n,) if columns == 1 else (n, columns)))
    query = stx.apply(reduce(matmul, steps), rhs)
    planned = stx.plan(query, limits=stx.Limits(form=form), rules=RULES)
    assert (
        planned.forward.assembled.choice[planned.forward.graph.roots[0][0]].rule
        is (polar_wy.apply_compact_wy)
    ) == compact
    answer = planned(query, return_result=True)
    assert np.all(answer.ok)
    np.testing.assert_allclose(answer.value, reduce(matmul, explicit) @ rhs, atol=2e-12)


@pytest.mark.slow
@pytest.mark.parametrize("side,shape", [("left", (2, 3)), ("right", (3, 2)), ("right", (2, 2))])
def test_polar_matrix_derivatives_in_the_orientation_of_the_shorter_basis(side, shape):
    rng = np.random.default_rng(91)
    a = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    direction = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    seed = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))

    def materialize(x):
        return stx.to_dense(_polar(x, side, stx.inv_sqrt))

    def dense(x):
        u, _, vh = jnp.linalg.svd(x, full_matrices=False)
        return u @ vh

    actual, tangent = jax.jvp(materialize, (a,), (direction,))
    wanted, expected = jax.jvp(dense, (a,), (direction,))
    np.testing.assert_allclose(actual, wanted, atol=2e-12)
    np.testing.assert_allclose(tangent, expected, atol=2e-12)
    np.testing.assert_allclose(
        jax.vjp(materialize, a)[1](seed), jax.vjp(dense, a)[1](seed), atol=2e-12
    )


@pytest.mark.parametrize(
    *representative_cases(("side,shape", [("left", (2, 3)), ("right", (3, 2)), ("right", (2, 2))]))
)
def test_polar_matrix_derivatives_in_the_orientation_of_the_shorter_basis_smoke(side, shape):
    test_polar_matrix_derivatives_in_the_orientation_of_the_shorter_basis(side, shape)
