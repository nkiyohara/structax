"""A full-grid diagonal can be combined with one diagonal Kronecker axis."""

from math import prod

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax import preconditioning as pc
from structax.ir.program import Region
from structax.operators import Product
from structax.rules.identities import factor_out_kronecker
from structax.rules.kron_block import (
    distribute_kron_lowrank_over_diagonal,
    kron_diagonal_to_stack,
    query_kron_blocks,
)

RULES = stx.rules.default_rules

PD = stx.positive_definite


@pytest.fixture(autouse=False)
def enable_x64():
    with jax.enable_x64():
        yield


def inputs(m, n, *, complex_data=False):
    rng = np.random.default_rng(61)
    d, e = (rng.uniform(2, 4, k) for k in (m, n))
    u, v = (rng.normal(size=(k, 1)) / 2 for k in (m, n))
    noise = rng.uniform(0.1, 1, m * n)
    y = rng.normal(size=m * n)
    if complex_data:
        u = u + 0.3j * rng.normal(size=u.shape)
        v = v + 0.3j * rng.normal(size=v.shape)
        y = y + 1j * rng.normal(size=y.shape)
    return d, u, e, v, noise, y


def coefficient(d, u, e, v, noise):
    a = stx.diag(d, PD) + stx.low_rank(u)
    b = stx.diag(e, PD) + stx.low_rank(v)
    return stx.kron(a, b) + stx.diag(noise, PD)


def dense_coefficient(d, u, e, v, noise, *, xp=np):
    a = xp.diag(d) + u @ u.conj().T
    b = xp.diag(e) + v @ v.conj().T
    return xp.kron(a, b) + xp.diag(noise)


def solve_and_logdet(k, y):
    return stx.solve(k, y), stx.logdet(k)


def check_solve_and_logdet(results, expected, y):
    solve, logdet = results
    assert solve.ok and logdet.ok
    assert solve.diagnostics.backward_error < 2 * np.finfo(np.float64).eps
    np.testing.assert_allclose(solve.value, np.linalg.solve(expected, y), rtol=2e-14, atol=2e-15)
    np.testing.assert_allclose(logdet.value, np.linalg.slogdet(expected)[1], rtol=2e-14)


def instructions(body, *, nested=False):
    for instruction in body:
        yield instruction, nested
        for value in instruction.inputs:
            if isinstance(value, Region):
                yield from instructions(value.body, nested=True)


def factor_sizes(plan, *, nested_only=False):
    return {
        tuple(map(int, inst.inputs[0].shape))
        for inst, nested in instructions(plan._program.body)
        if inst.op in ("cholesky", "eigh", "lu", "svd") and (nested or not nested_only)
    }


@pytest.mark.slow
@pytest.mark.usefixtures("enable_x64")
@pytest.mark.parametrize(
    ("m", "n", "form", "axis", "complex_data"),
    [
        (6, 5, None, 0, False),
        (12, 4, 144, 0, False),
        (4, 12, 144, 1, False),
        pytest.param(20, 15, 400, 0, False, marks=pytest.mark.slow),
        (6, 5, None, 0, True),
    ],
)
def test_joint_lowrank_plan(m, n, form, axis, complex_data):
    *parts, y = inputs(m, n, complex_data=complex_data)
    queries = solve_and_logdet(coefficient(*parts), y)
    limits = stx.Limits() if form is None else stx.Limits(form=form)
    plan = stx.plan(queries, rules=RULES, limits=limits)
    steps = [
        step for step in plan.rewrite_steps if step.rule is distribute_kron_lowrank_over_diagonal
    ]
    assert steps and {step.choice[1] for step in steps} == {axis}
    assert f"[axis {axis} of K.terms[0]]" in plan.explain()
    assert kron_diagonal_to_stack in plan.rules_used
    small = min(m, n)
    sizes = factor_sizes(plan)
    assert (small, small) in sizes
    assert max(map(prod, sizes)) <= small**2
    assert factor_sizes(plan, nested_only=True) <= {(1, 1)}
    check_solve_and_logdet(plan(queries, return_result=True), dense_coefficient(*parts), y)


@pytest.mark.slow
@pytest.mark.usefixtures("enable_x64")
@pytest.mark.parametrize("axis", [0, 1])
def test_direct_sum_queries(axis):
    rng = np.random.default_rng(2)
    widths = (6, 5)
    m, n = widths[axis], widths[1 - axis]
    d = rng.uniform(1, 2, size=m)
    x = rng.normal(size=(n, n))
    b = x @ x.T + np.eye(n)
    c = np.eye(n) + 0.15
    noise = rng.uniform(1, 3, size=m * n)
    y = jnp.asarray(rng.normal(size=m * n))

    def ordered(first, second):
        return (second, first) if axis else (first, second)

    k = stx.assume(
        0.7 * stx.kron(*ordered(stx.diag(d), stx.dense(b)))
        + 0.2 * stx.kron(*ordered(stx.identity(m), stx.dense(c)))
        + stx.diag(noise)
        - 0.1 * stx.identity(m * n),
        PD,
    )
    matrix = (
        0.7 * np.kron(*ordered(np.diag(d), b))
        + 0.2 * np.kron(*ordered(np.eye(m), c))
        + np.diag(noise - 0.1)
    )
    count = 20_000
    queries = (
        *solve_and_logdet(k, y),
        stx.diagonal(stx.inv(k)),
        stx.sample(k, jax.random.key(axis), count=count),
    )
    plan = stx.plan(queries, rules=RULES, limits=stx.Limits(form=n**2))
    assert kron_diagonal_to_stack in plan.rules_used and query_kron_blocks in plan.rules_used
    solve, logdet, inverse_diagonal, sample = plan(queries, return_result=True)
    check_solve_and_logdet((solve, logdet), matrix, y)
    assert inverse_diagonal.ok and sample.ok
    np.testing.assert_allclose(inverse_diagonal.value, np.diag(np.linalg.inv(matrix)), rtol=2e-14)
    np.testing.assert_allclose(np.cov(sample.value), matrix, atol=0.04 * np.max(np.abs(matrix)))
    np.testing.assert_array_equal(plan(queries)[-1], sample.value)


@pytest.mark.usefixtures("enable_x64")
def test_array_scalar_weight_on_identity_axis_reuses_block_plan():
    block = jnp.eye(3) + 0.05
    noise = jnp.arange(12) + 1.0
    rhs = jnp.ones(12)
    limits = stx.Limits(form=9)

    def queries(weight):
        a = weight * stx.kron(stx.identity(4), stx.dense(block)) + stx.diag(noise)
        return stx.solve(a, rhs), stx.slogdet(a)

    array_queries = queries(jnp.asarray(1.5))
    plan = stx.plan(array_queries, limits=limits)
    assert kron_diagonal_to_stack in plan.rules_used
    python_results = stx.compute(queries(1.5), limits=limits, return_result=True)
    for array, python in zip(plan(array_queries, return_result=True), python_results, strict=True):
        assert array.ok and python.ok
        np.testing.assert_allclose(array.value, python.value, rtol=2e-14)

    new_queries = queries(jnp.asarray(2.5))
    assert stx.plan(new_queries, limits=limits) is plan
    solve, determinant = plan(new_queries, return_result=True)
    expected = np.kron(np.eye(4), 2.5 * np.asarray(block)) + np.diag(noise)
    assert solve.ok and determinant.ok
    np.testing.assert_allclose(solve.value, np.linalg.solve(expected, rhs), rtol=2e-14)
    np.testing.assert_allclose(determinant.value, np.linalg.slogdet(expected), rtol=2e-14)


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.parametrize("axis", [0, 1])
def test_indefinite_blocks_violate_positive_definiteness(axis):
    diagonal = stx.diag(jnp.ones(6))
    block = stx.dense(jnp.diag(jnp.array([-2.0, -1.0, 1.0, 2.0, 3.0])))
    parts = (block, diagonal) if axis else (diagonal, block)
    k = stx.assume(stx.kron(*parts) + stx.diag(jnp.full(30, 0.25)), PD)
    queries = stx.logdet(k), stx.sample(k, jax.random.key(0))
    results = stx.compute(queries, rules=RULES, limits=stx.Limits(form=25), return_result=True)
    for result in results:
        assert result.status == stx.Status.VIOLATED
        assert np.isnan(result.value).all()


@pytest.mark.usefixtures("enable_x64")
def test_multiple_weighted_updates_are_products_and_rank_must_decrease():
    rng = np.random.default_rng(17)

    def lowrank_factor(size):
        u = stx.dense(rng.normal(size=(size, 1)) + 1j * rng.normal(size=(size, 1)))
        v = stx.dense(rng.normal(size=(size, 1)))
        return 0.8 * stx.identity(size) + 0.4 * (u @ v.H) + (u @ stx.diag([2j]) @ u.H)

    other = stx.dense(rng.normal(size=(3, 3)))
    for size in (2, 5):
        k = 1.2 * stx.kron(lowrank_factor(size), other) + stx.diag(rng.uniform(1, 2, 3 * size))
        choices = tuple(distribute_kron_lowrank_over_diagonal.choices(k))
        if size == 2:
            assert not choices
            continue
        ((_, choice),) = choices
        (rewritten,) = distribute_kron_lowrank_over_diagonal.body(k, choice=choice)
        assert sum(isinstance(term, Product) for term in rewritten.terms) == 2
        assert not tuple(distribute_kron_lowrank_over_diagonal.choices(rewritten))
        assert not tuple(factor_out_kronecker.body(rewritten))
        y = rng.normal(size=3 * size)
        np.testing.assert_allclose(rewritten.matvec(y), k.matvec(y), rtol=2e-14, atol=2e-14)


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.slow
def test_jax_jit_grad_and_jvp():
    _check_jax_jit_grad_and_jvp(6, 5)


@pytest.mark.usefixtures("enable_x64")
def test_jax_jit_grad_and_jvp_smoke():
    _check_jax_jit_grad_and_jvp(2, 2, distributed=False)


def _check_jax_jit_grad_and_jvp(m, n, *, distributed=True):
    d, u, e, v, noise, y = map(jnp.asarray, inputs(m, n))

    def planned(noise):
        if distributed:
            matrix = coefficient(d, u, e, v, noise)
        else:
            axis = stx.dense(jnp.diag(e) + v @ v.T, PD)
            matrix = stx.kron(stx.diag(d, PD), axis) + stx.diag(noise, PD)
        queries = solve_and_logdet(matrix, y)
        x, logdet = stx.compute(queries, rules=RULES)
        return y @ x + logdet

    def reference(noise):
        matrix = (
            dense_coefficient(d, u, e, v, noise, xp=jnp)
            if distributed
            else jnp.kron(jnp.diag(d), jnp.diag(e) + v @ v.T) + jnp.diag(noise)
        )
        return y @ jnp.linalg.solve(matrix, y) + jnp.linalg.slogdet(matrix)[1]

    value, gradient = jax.jit(jax.value_and_grad(planned))(noise)
    expected, expected_grad = jax.value_and_grad(reference)(noise)
    np.testing.assert_allclose(value, expected, rtol=2e-14)
    np.testing.assert_allclose(gradient, expected_grad, rtol=2e-13, atol=2e-14)
    direction = jnp.sin(noise)
    _, tangent = jax.jvp(planned, (noise,), (direction,))
    np.testing.assert_allclose(tangent, expected_grad @ direction, rtol=2e-13)


@pytest.mark.usefixtures("enable_x64")
def test_torch_cpu():
    torch = pytest.importorskip("torch")
    *parts, y = inputs(6, 5)
    arrays = [torch.tensor(part, device="cpu") for part in parts]
    queries = solve_and_logdet(coefficient(*arrays), torch.tensor(y, device="cpu"))
    plan = stx.plan(queries, rules=RULES)
    assert kron_diagonal_to_stack in plan.rules_used
    results = plan(queries, return_result=True)
    assert all(isinstance(result.value, torch.Tensor) for result in results)
    check_solve_and_logdet(results, dense_coefficient(*parts), y)


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.slow
def test_kron_block_composes_with_grouped_lowrank_updates():
    _check_grouped_lowrank_updates(6, 5)


def _check_grouped_lowrank_updates(m, n):
    rng = np.random.default_rng(77)
    d, e = rng.uniform(2, 4, m), rng.uniform(2, 4, n)
    u1, u2 = rng.normal(size=(m, 1)) / 2, rng.normal(size=(m, 1)) / 2
    v1, v2 = rng.normal(size=(n, 1)) / 2, rng.normal(size=(n, 1)) / 2
    noise = rng.uniform(0.1, 1, m * n)
    y = rng.normal(size=m * n)
    a = stx.diag(d, PD) + stx.low_rank(u1) + stx.low_rank(u2)
    b = stx.diag(e, PD) + stx.low_rank(v1) + stx.low_rank(v2)
    k = stx.kron(a, b) + stx.diag(noise, PD)
    expected = np.kron(
        np.diag(d) + u1 @ u1.T + u2 @ u2.T,
        np.diag(e) + v1 @ v1.T + v2 @ v2.T,
    ) + np.diag(noise)
    queries = solve_and_logdet(k, y)
    plan = stx.plan(queries, limits=stx.Limits(form=100))
    assert kron_diagonal_to_stack in plan.rules_used
    assert "grouped update" in plan.explain()
    check_solve_and_logdet(plan(queries, return_result=True), expected, y)


@pytest.fixture(autouse=False)
def precision():
    with jax.enable_x64():
        yield


@pytest.mark.usefixtures("precision")
def test_circulant_kronecker_adi_uses_public_helpers():
    column = np.array([4.0, -0.5, -0.5])
    left = column[(np.arange(3)[:, None] - np.arange(3)) % 3]
    right = np.array([1.0, 2.0])
    operator = stx.kron(stx.circulant(jnp.asarray(column)).H, stx.identity(2)) + stx.kron(
        stx.identity(3), stx.diag(jnp.asarray(right))
    )
    rhs = jnp.arange(1.0, 7.0)
    method = pc.ADI(shifts=(jnp.asarray(np.linalg.eigvalsh(left)), -1.0), rtol=1e-12)
    query = stx.solve(operator, rhs, method=method)
    plan = stx.plan(query, limits=stx.Limits(form=0))
    assert "solve_adi" in plan.explain()
    matrix = np.kron(left, np.eye(2)) + np.kron(np.eye(3), np.diag(right))
    np.testing.assert_allclose(
        plan(query, return_result=True).unwrap(), np.linalg.solve(matrix, rhs), atol=1e-12
    )


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.parametrize(
    *representative_cases(
        (
            ("m", "n", "form", "axis", "complex_data"),
            [
                (6, 5, None, 0, False),
                (12, 4, 144, 0, False),
                (4, 12, 144, 1, False),
                pytest.param(20, 15, 400, 0, False, marks=pytest.mark.slow),
                (6, 5, None, 0, True),
            ],
        )
    )
)
def test_joint_lowrank_plan_smoke(m, n, form, axis, complex_data):
    test_joint_lowrank_plan(m, n, form, axis, complex_data)


@pytest.mark.usefixtures("enable_x64")
@pytest.mark.parametrize(*representative_cases(("axis", [0, 1])))
def test_direct_sum_queries_smoke(axis):
    test_direct_sum_queries(axis)
