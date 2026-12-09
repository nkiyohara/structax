"""Mapped storage, selected inverse contractions and diagonal state recurrences."""

from math import factorial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.backends import use_backend
from structax.fields import array_leaves

LIMITS = stx.Limits(form=0, column_loops=0)


@pytest.fixture(params=["numpy", "jax", "torch"])
def backend(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")

        def array(x):
            return torch.as_tensor(np.array(x))
    else:
        array = np.asarray if name == "numpy" else jnp.asarray
    with jax.enable_x64(), use_backend(name):
        yield name, array


def host(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def close(value, expected, tol=2e-11):
    np.testing.assert_allclose(host(value), host(expected), rtol=tol, atol=tol)


def flops(cost):
    return float(
        cost.factor.flops + cost.checks.flops + sum(w.flops for w in cost.queries.values())
    )


def storage(cost):
    return float(
        cost.factor.memory + cost.checks.memory + sum(w.memory for w in cost.queries.values())
    )


def value(query):
    return stx.unwrap(stx.compute(query, limits=LIMITS, return_result=True))


def derivatives(name, function, point, direction):
    if name == "jax":
        return jax.jvp(function, (point,), (direction,)), jax.grad(function)(point)
    torch = pytest.importorskip("torch")
    return torch.func.jvp(function, (point,), (direction,)), torch.func.grad(function)(point)


def band_data(n=4, complex_=False):
    rng = np.random.default_rng(17)
    diagonal = np.broadcast_to(4 * np.eye(2), (n, 2, 2)).copy()
    lower = rng.normal(size=(n - 1, 2, 2)) / 10
    if complex_:
        lower = lower + 1j * rng.normal(size=lower.shape) / 10
        diagonal = diagonal.astype(complex)
    return diagonal, lower


def band_matrix(diagonal, lower):
    n, b, _ = diagonal.shape
    matrix = np.zeros((n * b, n * b), dtype=np.result_type(diagonal, lower))
    for i in range(n):
        matrix[i * b : (i + 1) * b, i * b : (i + 1) * b] = diagonal[i]
    for i in range(n - 1):
        matrix[(i + 1) * b : (i + 2) * b, i * b : (i + 1) * b] = lower[i]
        matrix[i * b : (i + 1) * b, (i + 1) * b : (i + 2) * b] = lower[i].conj().T
    return matrix


def test_implicit_upper_mapped_constructors(backend):
    _, array = backend
    d, lower = band_data(complex_=True)
    ds, ls = np.stack((d, 2 * d)), np.stack((lower, 2 * lower))
    rhs = np.arange(16.0).reshape(2, 8) + 1
    expected = np.stack([np.linalg.solve(band_matrix(x, y), z) for x, y, z in zip(ds, ls, rhs)])
    query = stx.batch(
        lambda d, lower, b: stx.solve(stx.block_tridiagonal(d, lower, stx.positive_definite), b),
        *map(array, (ds, ls, rhs)),
    )
    close(value(query), expected)
    op = stx.direct_sum(
        lambda d, lower: stx.block_tridiagonal(d, lower, stx.positive_definite),
        array(ds),
        array(ls),
    )
    close(value(stx.solve(op, array(rhs.reshape(-1)))), expected.reshape(-1))


@pytest.mark.parametrize("complex_", [False, True])
def test_joint_selected_inverse_derivatives(backend, complex_):
    name, array = backend
    d, lower = band_data(3, complex_)
    rhs = array(np.arange(6.0) + 1)
    direction = array(np.broadcast_to(np.eye(2), d.shape).astype(d.dtype))
    lower = array(lower)

    def query(diagonal):
        op = stx.block_tridiagonal(diagonal, lower, stx.positive_definite)
        return stx.solve(op, rhs), stx.inverse_blocks(op), stx.inverse_blocks(op, 1), stx.logdet(op)

    def objective(diagonal):
        solution, blocks, upper, log = value(query(diagonal))
        return solution.real.sum() + blocks.real.sum() + upper.real.sum() + log

    point = array(d)
    for mode in ["forward", "reverse"]:
        stx.cost(query(point), derivative=mode, limits=LIMITS)
    matrix = band_matrix(d, host(lower))
    inverse = np.linalg.inv(matrix)
    expected = (
        np.linalg.solve(matrix, host(rhs)).real.sum()
        + sum(inverse[2 * i : 2 * i + 2, 2 * i : 2 * i + 2].real.sum() for i in range(3))
        + sum(inverse[2 * i : 2 * i + 2, 2 * i + 2 : 2 * i + 4].real.sum() for i in range(2))
        + np.linalg.slogdet(matrix)[1]
    )
    close(objective(point), expected)
    if name == "numpy":
        return
    (primal, tangent), grad = derivatives(name, objective, point, direction)
    h = 1e-5
    expected_tangent = (
        host(objective(point + h * direction)) - host(objective(point - h * direction))
    ) / (2 * h)
    close(primal, expected)
    close(tangent, expected_tangent, 2e-9)
    pairing = (
        np.sum(host(grad) * host(direction))
        if name == "jax"
        else np.sum(host(grad).conj() * host(direction))
    )
    close(pairing.real, tangent)


@pytest.mark.parametrize("query_name", ["logdet", "logabsdet", "slogdet"])
def test_banded_determinant_linear_cost(backend, query_name):
    _, array = backend
    for mode in ["forward", "reverse"]:
        costs, entries = [], []
        for n in [8, 16, 32]:
            d, lower = band_data(n)
            op = stx.block_tridiagonal(array(d), array(lower), stx.positive_definite)
            query = getattr(stx, query_name)(op)
            cost = stx.cost(query, derivative=mode, limits=LIMITS)
            costs.append(flops(cost))
            entries.append(storage(cost))
        assert 1.7 < costs[-1] / costs[-2] < 2.3, costs
        assert 1.7 < entries[-1] / entries[-2] < 2.3, entries


@pytest.mark.parametrize("complex_", [False, True])
def test_triangular_mapped_ad_and_determinants(backend, complex_):
    name, array = backend
    rng = np.random.default_rng(22)
    d = np.arange(10.0).reshape(2, 5) / 10 + 2
    if complex_:
        d = d + 0.2j
    u, v = (array(rng.normal(size=(2, 5, 2)) / 10) for _ in range(2))
    rhs = array(np.arange(10.0) / 5)
    direction = array(np.ones_like(d) * (1 + 0.3j if complex_ else 1))

    def action(diagonal):
        op = stx.direct_sum(stx.semiseparable_triangular, diagonal, u, v)
        return value(stx.apply(op, rhs)).real.sum()

    point = array(d)
    if name != "numpy":
        (_, tangent), grad = derivatives(name, action, point, direction)
        close(tangent, np.sum(host(direction).reshape(-1).real * host(rhs)))
        close(grad, host(rhs).reshape(d.shape))
    for query_name in ["logabsdet", "slogdet"]:
        query_fn = getattr(stx, query_name)

        def objective(diagonal):
            op = stx.semiseparable_triangular(diagonal, u[0], v[0])
            answer = value(query_fn(op))
            return answer[1] + 0.7 * answer[0].real if query_name == "slogdet" else answer

        if name != "numpy":
            (_, tangent), grad = derivatives(name, objective, point[0], direction[0])
            ratio = np.sum(host(direction[0]) / d[0])
            phase = np.prod(d[0] / np.abs(d[0]))
            expected = ratio.real + (
                0.7 * (1j * phase * ratio.imag).real if query_name == "slogdet" else 0
            )
            close(tangent, expected)
            assert np.all(np.isfinite(host(grad)))
        for mode in ["forward", "reverse"]:
            costs = []
            for n in [16, 32, 64]:
                op = stx.semiseparable_triangular(
                    array(np.ones(n) * 2), array(np.ones((n, 2))), array(np.ones((n, 2)))
                )
                costs.append(flops(stx.cost(query_fn(op), derivative=mode, limits=LIMITS)))
            assert 1.8 < costs[-1] / costs[-2] < 2.2, costs


@pytest.mark.parametrize("complex_", [False, True])
def test_zoh_small_argument_value_and_first_derivative(backend, complex_):
    name, array = backend
    z = np.array([0.0, 1e-20, 1e-12, 1e-6, 1.0])
    if complex_:
        z = z * (1 + 0.2j)
    expected = sum(z**j / factorial(j + 1) for j in range(35))
    derivative = sum(j * z ** (j - 1) / factorial(j + 1) for j in range(1, 35))
    b = array(np.ones_like(z))

    def output(z):
        return stx.zoh_step(stx.diag(z), b, 1.0)[1]

    point, direction = array(z), array(np.ones_like(z))
    close(output(point), expected, 4e-16)
    if name == "numpy":
        return
    (_, tangent), grad = derivatives(name, lambda z: output(z).real.sum(), point, direction)
    close(tangent, derivative.real.sum(), 5e-16)
    close(grad, derivative if name == "jax" else derivative.conj(), 5e-16)


def test_diagonal_block_state_storage_action_and_scaling(backend):
    _, array = backend
    costs = []
    for r in [16, 32]:
        n, p, q = 7, 2, 3
        rng = np.random.default_rng(31)
        a = rng.uniform(0.2, 0.8, (n, r)) + 0.05j
        b = rng.normal(size=(n, r, p)) / r
        c = rng.normal(size=(n, q, r)) / r
        d = rng.normal(size=(q, p))
        x = rng.normal(size=(n * p, 2))
        op = stx.block_causal_ssm(*map(array, (a, b, c, d)))
        assert op.transitions.shape == (n, r)
        matrix = np.zeros((n * q, n * p), dtype=complex)
        state = np.zeros((r, n * p), dtype=complex)
        for t in range(n):
            state = a[t, :, None] * state
            state[:, t * p : (t + 1) * p] += b[t]
            matrix[t * q : (t + 1) * q] = c[t] @ state
            matrix[t * q : (t + 1) * q, t * p : (t + 1) * p] += d
        close(value(stx.apply(op, array(x))), matrix @ x)
        y = array(rng.normal(size=(n * q, 2)))
        close(value(stx.apply(op.H, y)), matrix.conj().T @ host(y))
        costs.append(flops(stx.cost(stx.apply(op, array(x)), limits=LIMITS)))
        lti = stx.lti_ssm(stx.diag(array(a[0])), array(b[0]), array(c[0]), length=n, d=array(d))
        assert isinstance(lti.transitions, stx.operators.Diagonal)
        assert lti.transitions.shape == (r, r)
        assert not any(x.shape == (n, r, r) for x in array_leaves(lti))
        constant = stx.block_causal_ssm(
            array(np.broadcast_to(a[0], a.shape)),
            array(np.broadcast_to(b[0], b.shape)),
            array(np.broadcast_to(c[0], c.shape)),
            array(d),
        )
        close(value(stx.apply(lti, array(x))), value(stx.apply(constant, array(x))))
    assert 1.8 < costs[1] / costs[0] < 2.1, costs


@pytest.mark.parametrize("n", [1, 2, 4])
def test_periodic_mapped_construction(backend, n):
    _, array = backend
    diagonal, lower = band_data(n)
    upper = np.swapaxes(lower, -1, -2)
    corner_lower = np.array([[0.1, 0.2], [0.3, 0.4]])
    corner_upper = corner_lower.T / 2
    matrix = band_matrix(diagonal, lower)
    matrix[-2:, :2] += corner_lower
    matrix[:2, -2:] += corner_upper
    inputs = tuple(
        array(np.stack((x, x))) for x in (lower, diagonal, upper, corner_lower, corner_upper)
    )
    op = stx.direct_sum(stx.periodic_block_tridiagonal, *inputs)
    rhs = array(np.arange(4 * n, dtype=float))
    expected = np.concatenate((matrix @ host(rhs)[: 2 * n], matrix @ host(rhs)[2 * n :]))
    close(value(stx.apply(op, rhs)), expected)


@pytest.mark.parametrize("query_name", ["logabsdet", "slogdet"])
def test_wide_complex_band_determinant_variation(backend, query_name):
    name, array = backend
    rng = np.random.default_rng(58)
    n, width = 4, 2
    offsets = (-2, -1, 0, 1, 2)
    bands = [
        (
            rng.normal(size=(n - abs(offset), width, width))
            + 1j * rng.normal(size=(n - abs(offset), width, width))
        )
        / 20
        for offset in offsets
    ]
    bands[2] += 3 * np.eye(width)
    matrix = np.zeros((n * width, n * width), dtype=complex)
    change = np.zeros_like(matrix)
    for offset, band in zip(offsets, bands, strict=True):
        for t, entry in enumerate(band):
            i, j = t + max(-offset, 0), t + max(offset, 0)
            matrix[i * width : (i + 1) * width, j * width : (j + 1) * width] = entry
            if offset == -1:
                change[i * width : (i + 1) * width, j * width : (j + 1) * width] = entry
    native = tuple(map(array, bands))
    query_fn = getattr(stx, query_name)

    def objective(t):
        op = stx.block_banded((native[0], t * native[1], *native[2:]), offsets).H
        answer = value(query_fn(op))
        return (
            answer[1] + 0.4 * answer[0].real + 0.6 * answer[0].imag
            if query_name == "slogdet"
            else answer
        )

    sign, log = np.linalg.slogdet(matrix.conj().T)
    close(
        objective(array(1.0)),
        log + (0.4 * sign.real + 0.6 * sign.imag if query_name == "slogdet" else 0),
    )
    if name != "numpy":
        (_, tangent), grad = derivatives(name, objective, array(1.0), array(1.0))
        trace = np.trace(np.linalg.solve(matrix, change)).conj()
        turn = 1j * sign * trace.imag
        expected = trace.real + (
            0.4 * turn.real + 0.6 * turn.imag if query_name == "slogdet" else 0
        )
        close(tangent, expected)
        close(grad, expected)


def test_two_leading_axes_symmetric_band_derivatives(backend):
    name, array = backend
    diagonal, lower = band_data(3)
    diagonal = array(np.broadcast_to(diagonal, (2, 2, *diagonal.shape)))
    lower = array(np.broadcast_to(lower, (2, 2, *lower.shape)))
    rhs = array(np.ones((2, 2, 6)))

    def query(diagonal):
        return stx.batch(
            lambda d, lwr, b: (
                stx.solve(stx.block_tridiagonal(d, lwr, stx.positive_definite), b),
                stx.logdet(stx.block_tridiagonal(d, lwr, stx.positive_definite)),
            ),
            diagonal,
            lower,
            rhs,
            ndims=2,
        )

    def objective(diagonal):
        solution, log = value(query(diagonal))
        return solution.sum() + log.sum()

    for mode in ["forward", "reverse"]:
        stx.cost(query(diagonal), derivative=mode, limits=LIMITS)
    if name != "numpy":
        direction = array(np.broadcast_to(np.eye(2), diagonal.shape).copy())
        (_, tangent), grad = derivatives(name, objective, diagonal, direction)
        h = 1e-5
        close(
            tangent,
            (objective(diagonal + h * direction) - objective(diagonal - h * direction)) / (2 * h),
            1e-9,
        )
        close((grad * direction).sum(), tangent)


def test_diagonal_state_transition_derivatives(backend):
    name, array = backend
    rng = np.random.default_rng(63)
    n, r = 5, 3
    point = array(rng.uniform(0.2, 0.7, (n, r)) + 0.05j)
    direction = array(rng.normal(size=(n, r)) + 0.1j)
    b = array(rng.normal(size=(n, r, 2)))
    c = array(rng.normal(size=(n, 2, r)))
    x = array(rng.normal(size=(2 * n,)))
    direct = array(np.broadcast_to(np.eye(2), (n, 2, 2)).copy())

    def objective(a):
        op = stx.block_causal_ssm(a, b, c, direct)
        return value(stx.apply(op.H, x)).real.sum()

    if name != "numpy":
        (_, tangent), grad = derivatives(name, objective, point, direction)
        h = 1e-5
        close(
            tangent,
            (objective(point + h * direction) - objective(point - h * direction)) / (2 * h),
            1e-9,
        )
        pair = host(grad) if name == "jax" else host(grad).conj()
        close(np.sum(pair * host(direction)).real, tangent)


def test_long_diagonal_affine_prefix(backend, monkeypatch):
    name, array = backend
    if name == "jax":
        # Exercise the parallel tree on CPU as well as its native JVP/VJP.
        monkeypatch.setattr("structax.backends.scans.use_parallel_scan", lambda n, a: True)
    n, rank = 65, 3
    a = np.broadcast_to(np.array([0.3, 0.5, 0.7]), (n, rank)).copy()
    b = array(np.ones((n, rank, 1)))
    c = array(np.ones((n, 1, rank)))
    x = np.linspace(0.5, 1.5, n)
    rhs = array(x)
    direct = array(np.zeros((n, 1, 1)))
    transitions = array(a)

    def objective(t):
        return value(stx.apply(stx.block_causal_ssm(t * transitions, b, c, direct), rhs)).sum()

    state = np.zeros(rank)
    tangent_state = np.zeros(rank)
    expected = expected_tangent = 0.0
    for transition, entry in zip(a, x, strict=True):
        tangent_state = transition * (state + tangent_state)
        state = transition * state + entry
        expected += state.sum()
        expected_tangent += tangent_state.sum()
    close(objective(array(1.0)), expected)
    if name != "numpy":
        (_, tangent), grad = derivatives(name, objective, array(1.0), array(1.0))
        close(tangent, expected_tangent)
        close(grad, expected_tangent)


def test_empty_band_determinant_derivatives(backend):
    name, array = backend
    point = array(np.empty((0, 2, 2)))

    def objective(diagonal):
        return value(stx.logdet(stx.block_tridiagonal(diagonal, point, stx.positive_definite)))

    close(objective(point), 0.0)
    if name != "numpy":
        (_, tangent), grad = derivatives(name, objective, point, point)
        close(tangent, 0.0)
        assert tuple(grad.shape) == tuple(point.shape)
