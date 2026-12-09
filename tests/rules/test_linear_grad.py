"""Selected band derivatives and unitary contractions of tensor inverse diagonals."""

from functools import reduce

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax.backends import use_backend
from structax.ir.program import column_loops


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64():
        yield


@pytest.fixture(params=("numpy", "jax", "torch"))
def backend(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")

        def convert(x):
            return torch.as_tensor(np.asarray(x).copy())
    else:
        convert = np.asarray if name == "numpy" else jnp.asarray
    with use_backend(name):
        yield name, convert


def host(x):
    return x.detach().resolve_conj().numpy() if hasattr(x, "detach") else np.asarray(x)


def bands(n, width, complex_data):
    rng = np.random.default_rng(872)
    values = [4 + rng.uniform(size=n)]
    offsets = [0]
    for offset in range(1, width + 1):
        value = rng.normal(size=n - offset) * 0.07
        if complex_data:
            value = value + 0.05j * rng.normal(size=value.shape)
        values.extend((value, value.conj()))
        offsets.extend((-offset, offset))
    if complex_data:
        values = [v.astype(complex) for v in values]
    return tuple(values), tuple(offsets)


def dense_bands(values, offsets, xp):
    return sum(xp.diag(v, k) for v, k in zip(values, offsets, strict=True))


def orient(a, orientation):
    return {"plain": lambda: a, "transpose": lambda: a.T, "adjoint": lambda: a.H}[orientation]()


@pytest.mark.slow
@pytest.mark.parametrize(
    "width", (1, pytest.param(2, marks=pytest.mark.slow), pytest.param(3, marks=pytest.mark.slow))
)
@pytest.mark.parametrize("complex_data", (False, True))
@pytest.mark.parametrize("orientation", ("plain", "transpose", "adjoint"))
def test_banded_logdet_derivatives(backend, width, complex_data, orientation):
    name, convert = backend
    raw, offsets = bands(7, width, complex_data)
    inputs = tuple(map(convert, raw))
    limits = stx.Limits(form=0, column_loops=0)

    def action(*values):
        a = orient(stx.banded(values, offsets, stx.positive_definite), orientation)
        return stx.compute(stx.logdet(a), limits=limits)

    def reference(*values):
        xp = jnp if name == "jax" else np
        a = dense_bands(values, offsets, xp)
        if orientation == "transpose":
            a = a.T
        elif orientation == "adjoint":
            a = a.conj().T
        return xp.linalg.slogdet(a)[1]

    np.testing.assert_allclose(host(action(*inputs)), reference(*raw), atol=1e-12, rtol=0)
    if name == "jax":
        actual = jax.grad(action, tuple(range(len(inputs))))(*inputs)
        expected = jax.grad(reference, tuple(range(len(inputs))))(*inputs)
        for x, y in zip(actual, expected, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)
        directions = tuple(
            jnp.ones_like(v) * (0.01 + (0.02j if complex_data else 0)) for v in inputs
        )
        np.testing.assert_allclose(
            jax.jvp(action, inputs, directions)[1],
            jax.jvp(reference, inputs, directions)[1],
            atol=1e-12,
            rtol=0,
        )
    elif name == "torch":
        torch = pytest.importorskip("torch")
        inputs = tuple(v.requires_grad_() for v in inputs)
        actual = torch.autograd.grad(action(*inputs), inputs)
        matrix = sum(torch.diag(v, k) for v, k in zip(inputs, offsets, strict=True))
        expected = torch.autograd.grad(torch.linalg.slogdet(matrix)[1], inputs)
        for x, y in zip(actual, expected, strict=True):
            np.testing.assert_allclose(host(x), host(y), atol=1e-12, rtol=0)


def flops(cost):
    return sum(float(w.flops) for w in (cost.factor, cost.checks, *cost.queries.values()))


@pytest.mark.parametrize("width", (1, 2, 3))
def test_banded_reverse_cost_is_linear(width):
    costs = []
    with use_backend("numpy"):
        for n in (256, 1024):
            values, offsets = bands(n, width, False)
            query = stx.logdet(stx.banded(values, offsets, stx.positive_definite))
            plan = stx.plan(query, limits=stx.Limits(form=0, column_loops=0))
            costs.append(flops(plan.cost(derivative="reverse")))
            assert column_loops(plan.reverse.scalar_program) == 0
            assert column_loops(plan.forward.program) == 0
    assert 3.8 < costs[1] / costs[0] < 4.2


def small_axis(convert, complex_data):
    a = np.array([[2.0, 0.13], [0.13, 3.0]])
    if complex_data:
        a = a + np.array([[0, 0.08j], [-0.08j, 0]])
    return stx.dense(convert(a), stx.positive_definite), a


def large_axis(convert, n, structure, complex_data):
    values, offsets = bands(n, 2, complex_data)
    matrix = dense_bands(values, offsets, np)
    if structure == "banded":
        operator = stx.banded(tuple(map(convert, values)), offsets, stx.positive_definite)
    elif structure == "dense":
        operator = stx.dense(convert(matrix), stx.positive_definite)
    elif structure == "diagonal":
        matrix = np.diag(values[0])
        operator = stx.diag(convert(values[0]), stx.positive_definite)
    else:
        column = np.array([4, 0.15 + (0.08j if complex_data else 0), *([0] * (n - 2))])
        matrix = np.diag(np.repeat(column[0], n))
        matrix += np.diag(np.repeat(column[1], n - 1), -1)
        matrix += np.diag(np.repeat(column[1].conj(), n - 1), 1)
        operator = stx.toeplitz(convert(column), stx.positive_definite)
    return operator, matrix


def dense_sum(arrays):
    return sum(
        reduce(np.kron, [a if i == j else np.eye(len(b)) for j, b in enumerate(arrays)])
        for i, a in enumerate(arrays)
    )


@pytest.mark.slow
@pytest.mark.parametrize("structure", ("banded", "diagonal", "toeplitz", "dense"))
@pytest.mark.parametrize("complex_data", (False, True))
@pytest.mark.parametrize("axis", (0, pytest.param(1, marks=pytest.mark.slow)))
def test_kron_inverse_contractions(backend, structure, complex_data, axis):
    _, convert = backend
    small, a = small_axis(convert, complex_data)
    large, b = large_axis(convert, 7, structure, complex_data)
    operators, arrays = ((small, large), (a, b)) if axis == 0 else ((large, small), (b, a))
    operator = stx.kron_sum(*operators) + 0.37 * stx.identity(14)
    reference = np.linalg.inv(dense_sum(arrays) + 0.37 * np.eye(14))
    limits = stx.Limits(form=49 if structure == "dense" else 4, column_loops=0)
    for query, expected in (
        (stx.diagonal(stx.inv(operator)), np.diag(reference)),
        (stx.trace(stx.inv(operator)), np.trace(reference)),
    ):
        plan = stx.plan(query, limits=limits)
        result = plan(query, return_result=True)
        assert np.all(host(result.ok))
        assert column_loops(plan._program) == 0
        np.testing.assert_allclose(host(result.value), expected, atol=1e-12, rtol=0)


@pytest.mark.slow
@pytest.mark.parametrize("complex_data", (False, pytest.param(True, marks=pytest.mark.slow)))
def test_three_axes(backend, complex_data):
    _check_three_axes(backend, complex_data, 5)


def _check_three_axes(backend, complex_data, n):
    _, convert = backend
    a, ma = small_axis(convert, complex_data)
    b, mb = large_axis(convert, n, "banded", complex_data)
    op = stx.kron_sum(a, b, a) + 0.2 * stx.identity(4 * n)
    query = stx.diagonal(stx.inv(op))
    result = stx.compute(query, limits=stx.Limits(form=4, column_loops=0), return_result=True)
    assert np.all(host(result.ok))
    expected = np.diag(np.linalg.inv(dense_sum((ma, mb, ma)) + 0.2 * np.eye(4 * n)))
    np.testing.assert_allclose(host(result.value), expected, atol=1e-12, rtol=0)


def test_kron_diagonal_cost_is_linear():
    costs = []
    with use_backend("numpy"):
        for n in (256, 1024):
            a, _ = small_axis(np.asarray, True)
            b, _ = large_axis(np.asarray, n, "banded", True)
            q = stx.diagonal(stx.inv(stx.kron_sum(a, b)))
            costs.append(flops(stx.cost(q, limits=stx.Limits(form=4, column_loops=0))))
    assert 3.8 < costs[1] / costs[0] < 4.2


@pytest.mark.slow
@pytest.mark.parametrize("complex_data", (False, True))
def test_kron_diagonal_ad(backend, complex_data):
    name, convert = backend
    if name == "numpy":
        return
    _, raw = small_axis(np.asarray, complex_data)
    x = convert(raw)
    weights = convert(np.arange(6.0) / 6)

    def action(x):
        a = stx.dense((x + x.conj().T) * 0.5, stx.positive_definite)
        b = stx.banded(
            (convert(np.full(3, 4.0)), convert(np.full(2, 0.1)), convert(np.full(2, 0.1))),
            (0, -1, 1),
            stx.positive_definite,
        )
        return stx.compute(stx.diagonal(stx.inv(stx.kron_sum(a, b))), limits=stx.Limits(form=4))

    if name == "jax":

        def reference(x):
            b = (
                jnp.diag(jnp.full(3, 4.0))
                + jnp.diag(jnp.full(2, 0.1), 1)
                + jnp.diag(jnp.full(2, 0.1), -1)
            )
            return jnp.diag(
                jnp.linalg.inv(jnp.kron((x + x.conj().T) / 2, jnp.eye(3)) + jnp.kron(jnp.eye(2), b))
            )

        np.testing.assert_allclose(
            jax.jvp(action, (x,), (x,))[1], jax.jvp(reference, (x,), (x,))[1], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            jax.grad(lambda x: jnp.real(weights @ action(x)))(x),
            jax.grad(lambda x: jnp.real(weights @ reference(x)))(x),
            atol=1e-12,
            rtol=0,
        )
    else:
        torch = pytest.importorskip("torch")
        x.requires_grad_()
        actual = torch.autograd.grad(torch.real(weights.to(x.dtype) @ action(x)), x)[0]
        b = (
            torch.diag(torch.full((3,), 4.0, dtype=x.dtype))
            + torch.diag(torch.full((2,), 0.1, dtype=x.dtype), 1)
            + torch.diag(torch.full((2,), 0.1, dtype=x.dtype), -1)
        )
        matrix = torch.kron(
            ((x + x.conj().T) / 2).contiguous(), torch.eye(3, dtype=x.dtype)
        ) + torch.kron(torch.eye(2, dtype=x.dtype), b)
        expected = torch.autograd.grad(
            torch.real(weights.to(x.dtype) @ torch.diagonal(torch.linalg.inv(matrix))), x
        )[0]
        np.testing.assert_allclose(host(actual), host(expected), atol=1e-12, rtol=0)


def test_weighted_axes_and_shift(backend):
    _, convert = backend
    a, ma = small_axis(convert, True)
    b, mb = large_axis(convert, 7, "banded", True)
    wa, wb, shift = map(convert, (0.6, 1.3, 0.2))
    op = (
        wa * stx.kron(a, stx.identity(7))
        + wb * stx.kron(stx.identity(2), b)
        + shift * stx.identity(14)
    )
    op = stx.assume(op, stx.positive_definite)
    result = stx.compute(
        stx.diagonal(stx.inv(op)), limits=stx.Limits(form=4, column_loops=0), return_result=True
    )
    expected = np.diag(
        np.linalg.inv(
            0.6 * np.kron(ma, np.eye(7)) + 1.3 * np.kron(np.eye(2), mb) + 0.2 * np.eye(14)
        )
    )
    assert np.all(host(result.ok))
    np.testing.assert_allclose(host(result.value), expected, atol=1e-12, rtol=0)


def test_banded_logdet_compiled_gradient():
    raw, offsets = bands(7, 3, True)
    inputs = tuple(map(jnp.asarray, raw))

    def action(*values):
        return stx.compute(
            stx.logdet(stx.banded(values, offsets, stx.positive_definite)),
            limits=stx.Limits(form=0, column_loops=0),
        )

    actual = jax.jit(jax.grad(action, tuple(range(len(inputs)))))(*inputs)
    expected = jax.grad(
        lambda *values: jnp.linalg.slogdet(dense_bands(values, offsets, jnp))[1],
        tuple(range(len(inputs))),
    )(*inputs)
    for x, y in zip(actual, expected, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)


def test_banded_logdet_keeps_quadrature_derivative():
    key = jax.random.key(29)
    direction = jnp.array([0.4, -0.2, 0.3, 0.1])
    x = jnp.array([4.0, 5.0, 6.0, 7.0])

    def action(x):
        edge = jnp.full(3, 0.15)
        a = stx.banded((x, edge, edge), (0, -1, 1), stx.positive_definite)
        return stx.compute(
            stx.logdet(a, method=stx.SLQ(3, steps=2), key=key), limits=stx.Limits(form=0)
        )

    epsilon = 1e-5
    expected = (action(x + epsilon * direction) - action(x - epsilon * direction)) / (2 * epsilon)
    actual = jax.grad(action)(x) @ direction
    np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=0)


@pytest.mark.parametrize(
    *representative_cases(
        ("orientation", ("plain", "transpose", "adjoint")),
        ("complex_data", (False, True)),
        (
            "width",
            (1, pytest.param(2, marks=pytest.mark.slow), pytest.param(3, marks=pytest.mark.slow)),
        ),
    )
)
def test_banded_logdet_derivatives_smoke(backend, width, complex_data, orientation):
    test_banded_logdet_derivatives(backend, width, complex_data, orientation)


@pytest.mark.parametrize(
    *representative_cases(
        ("axis", (0, pytest.param(1, marks=pytest.mark.slow))),
        ("complex_data", (False, True)),
        ("structure", ("banded", "diagonal", "toeplitz", "dense")),
    )
)
def test_kron_inverse_contractions_smoke(backend, structure, complex_data, axis):
    test_kron_inverse_contractions(backend, structure, complex_data, axis)


@pytest.mark.parametrize(
    *representative_cases(("complex_data", (False, pytest.param(True, marks=pytest.mark.slow))))
)
def test_three_axes_smoke(backend, complex_data):
    _check_three_axes(backend, complex_data, 3)


@pytest.mark.parametrize(*representative_cases(("complex_data", (False, True))))
def test_kron_diagonal_ad_smoke(backend, complex_data):
    test_kron_diagonal_ad(backend, complex_data)
