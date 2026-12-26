"""Tustin discretization with independent input columns."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close, to_host_array

import structax as stx
from structax.state_space import bilinear_step

KINDS = ("identity", "diagonal", "dplr", "dense")


def _transition(kind, n, array):
    drift = -np.arange(1.0, n + 1)
    if kind == "identity":
        return stx.identity(n), np.eye(n)
    if kind == "diagonal":
        return stx.diag(array(drift)), np.diag(drift)
    u, v = drift[:, None] / 5, (1 + 0.2j * drift[:, None]) / 3
    matrix = np.diag(drift) - u @ v.conj().T
    if kind == "dplr":
        return stx.diag(array(drift)) - stx.low_rank(array(u), array(v)), matrix
    return stx.dense(array(matrix)), matrix


def _reference(matrix, b, dt):
    unit = np.eye(len(matrix))
    system = unit - dt * matrix / 2
    return np.linalg.solve(system, unit + dt * matrix / 2), np.linalg.solve(system, dt * b)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n,p", [(2, 1), (2, 2), (2, 3), (4, 3), (2, 0), (0, 3), (0, 1), (0, 0)])
def test_bilinear_input_rank(backend, kind, n, p):
    transition, matrix = _transition(kind, n, backend.array)
    b = np.arange(1.0, n * p + 1).reshape(n, p)
    if p == 3:
        b = b + 0.5j
    for inputs in (b[:, 0], b) if p == 1 else (b,):
        actual, actual_b = bilinear_step(transition, backend.array(inputs), 0.25)
        assert actual.shape == (n, n)
        assert actual_b.shape == inputs.shape
        expected = _reference(matrix, inputs, 0.25)
        unit = backend.array(np.eye(n, dtype=expected[0].dtype))
        assert_close((actual.matvec(unit), actual_b), expected, rtol=5e-13, atol=5e-13)


@pytest.mark.parametrize(
    "shape,message", [((3, 2), "match b"), ((), "vector"), ((2, 1, 1), "vector")]
)
def test_bilinear_invalid_inputs(shape, message):
    with stx.use_backend("numpy"), pytest.raises(ValueError, match=message):
        bilinear_step(stx.identity(2), np.ones(shape), 0.25)


def test_bilinear_scales_in_working_precision():
    with stx.use_backend("numpy"):
        drift = np.array([-1.0, -2.0], dtype=np.float64)
        b = np.full((2, 3), 40000, dtype=np.float16)
        _, inputs = bilinear_step(stx.diag(drift), b, np.array(2.0, dtype=np.float16))
        assert inputs.dtype == drift.dtype
        expected = _reference(np.diag(drift), b.astype(np.float64), 2.0)
        assert_close(inputs, expected[1], rtol=5e-13, atol=5e-13)


@pytest.mark.parametrize("p", [0, 3])
def test_bilinear_failed_transition(p):
    with stx.use_backend("numpy"):
        result = bilinear_step.results(stx.diag(np.array([1.0, -1.0])), np.ones((2, p)), 2.0)
        assert result.status.shape == ((p,) if p else ())
        assert np.all(result.status == stx.Status.UNRESOLVED)
        transition, inputs = result.value
        assert np.isnan(transition.values).all()
        assert np.isnan(inputs).all()


@pytest.mark.parametrize("kind", KINDS)
def test_bilinear_failed_input_column(backend, kind):
    transition, matrix = _transition(kind, 2, backend.array)
    b = np.array([[1.0, np.nan, 2.0], [3.0, 4.0, 5.0]])
    result = bilinear_step.results(transition, backend.array(b), 0.25)
    assert result.status_axes == ("column",)
    np.testing.assert_array_equal(
        to_host_array(result.status), [stx.Status.OK, stx.Status.UNRESOLVED, stx.Status.OK]
    )
    actual, actual_b = stx.values(result)
    expected = _reference(matrix, b[:, ::2], 0.25)
    unit = backend.array(np.eye(2, dtype=matrix.dtype))
    assert_close((actual.matvec(unit), actual_b[:, ::2]), expected, rtol=5e-13, atol=5e-13)
    assert np.isnan(to_host_array(actual_b)[:, 1]).all()


def test_bilinear_removable_pole():
    with stx.use_backend("numpy"), np.errstate(divide="raise", invalid="raise"):
        transition = stx.diag(np.array([1.0, -1.0])) - stx.low_rank(np.array([[1.0], [0.0]]))
        b = np.arange(1.0, 7.0).reshape(2, 3)
        actual, actual_b = bilinear_step(transition, b, 2.0)
        expected = _reference(np.diag([0.0, -1.0]), b, 2.0)
        assert_close((actual.matvec(np.eye(2)), actual_b), expected, rtol=5e-13, atol=5e-13)


@pytest.mark.parametrize("kind", ["diagonal", "dplr", "dense"])
def test_bilinear_matrix_derivatives(autodiff_backend, kind):
    array = autodiff_backend.array
    drift = array([-1.0, -2.0])
    b = array(np.arange(1.0, 7.0).reshape(2, 3))
    dt = array(0.25)
    unit = array(np.eye(2))
    u = array([[0.3], [-0.4]])
    update = u @ u.T if kind != "diagonal" else 0

    def actual(drift, b, dt):
        transition = stx.diag(drift)
        if kind == "dplr":
            transition = transition - stx.low_rank(u)
        elif kind == "dense":
            transition = stx.dense(unit * drift - update)
        a, inputs = bilinear_step(transition, b, dt)
        return a.matvec(unit).sum() + (inputs**2).sum()

    def expected(drift, b, dt):
        half = dt * (unit * drift - update) / 2
        a = solve(unit - half, unit + half)
        inputs = solve(unit - half, dt * b)
        return a.sum() + (inputs**2).sum()

    points = (drift, b, dt)
    if autodiff_backend.name == "jax":
        solve = jnp.linalg.solve
        directions = tuple(x * 0.3 for x in points)
        assert_close(
            jax.jvp(jax.jit(actual), points, directions),
            jax.jvp(expected, points, directions),
            rtol=5e-13,
            atol=5e-13,
        )
        gradients = jax.grad(actual, argnums=(0, 1, 2))(*points)
        reference = jax.grad(expected, argnums=(0, 1, 2))(*points)
    else:
        import torch

        solve = torch.linalg.solve
        for x in points:
            x.requires_grad_()
        actual(*points).backward()
        gradients = tuple(x.grad for x in points)
        reference = torch.autograd.grad(expected(*points), points)
    assert_close(gradients, reference, rtol=5e-13, atol=5e-13)


def _step_pair(kind, array, reference=False):
    unit = array(np.eye(2))
    u = array([[0.3], [-0.4]])
    update = u @ u.T if kind in ("dense", "dplr") else 0

    def pair(drift, b, dt):
        if reference:
            matrix = unit if kind == "identity" else unit * drift - update
            half = dt * matrix / 2
            return jnp.linalg.solve(unit - half, unit + half), jnp.linalg.solve(unit - half, dt * b)
        if kind == "identity":
            transition = stx.identity(2)
        elif kind == "diagonal":
            transition = stx.diag(drift)
        elif kind == "dplr":
            transition = stx.diag(drift) - stx.low_rank(u)
        else:
            transition = stx.dense(unit * drift - update)
        a, inputs = bilinear_step(transition, b, dt)
        return a.matvec(unit), inputs

    return pair


def _gradients(backend, loss, points, *, jit):
    if backend.name == "jax":
        grad = jax.grad(loss, argnums=(0, 1, 2))
        return (jax.jit(grad) if jit else grad)(*points)
    args = tuple(x.detach().requires_grad_() for x in points)
    loss(*args).backward()
    return tuple(x.grad if x.grad is not None else x.new_zeros(x.shape) for x in args)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("invalid", [np.nan, np.inf])
@pytest.mark.parametrize("vector", [True, False])
def test_bilinear_failed_output_gradients(autodiff_backend, kind, invalid, vector):
    array = autodiff_backend.array
    pair = _step_pair(kind, array)
    b = [invalid, 2.0] if vector else [[1.0, invalid, 2.0], [3.0, 4.0, 5.0]]
    points = (array([-1.0, -3.0]), array(b), array(0.25))

    def loss(*args):
        return pair(*args)[1].sum()

    for jit in (False, True) if autodiff_backend.name == "jax" else (False,):
        gradients = _gradients(autodiff_backend, loss, points, jit=jit)
        for grad in gradients[1:] if kind == "identity" else gradients:
            assert np.isnan(to_host_array(grad)).all()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("only_transition", [True, False])
def test_bilinear_independent_output_gradients(autodiff_backend, kind, only_transition):
    array = autodiff_backend.array
    pair = _step_pair(kind, array)
    reference = _step_pair(kind, jnp.asarray, reference=True)
    b = np.array([[1.0, np.nan, 2.0], [3.0, 4.0, 5.0]])
    points = (array([-1.0, -3.0]), array(b), array(0.25))

    def loss(*args):
        a, inputs = pair(*args)
        return a.sum() if only_transition else a.sum() + inputs[:, ::2].sum()

    def expected(drift, b, dt):
        a, inputs = reference(drift, b[:, ::2], dt)
        return a.sum() if only_transition else a.sum() + inputs.sum()

    host = tuple(jnp.asarray(to_host_array(x)) for x in points)
    correct = jax.grad(expected, argnums=(0, 1, 2))(*host)
    for jit in (False, True) if autodiff_backend.name == "jax" else (False,):
        gradients = _gradients(autodiff_backend, loss, points, jit=jit)
        assert_close(gradients, correct, rtol=5e-13, atol=5e-13)
        assert np.all(to_host_array(gradients[1])[:, 1] == 0)


# The Torch implicit core solve supports first derivatives only.
@pytest.mark.parametrize(
    "autodiff_backend,kind",
    [("jax", kind) for kind in KINDS] + [("torch", "identity"), ("torch", "diagonal")],
    indirect=["autodiff_backend"],
)
def test_bilinear_curvature(autodiff_backend, kind):
    pair = _step_pair(kind, autodiff_backend.array)
    reference = _step_pair(kind, jnp.asarray, reference=True)
    points = (np.array([-1.0, -3.0]), np.arange(1.0, 7.0).reshape(2, 3), np.array(0.25))
    directions = tuple(0.3 * x for x in points)

    def objective(step):
        def loss(*args):
            a, inputs = step(*args)
            return (a**2).sum() + (inputs**2).sum()

        return loss

    def curvature(step):
        grad = jax.grad(objective(step), argnums=(0, 1, 2))
        return jax.jvp(grad, points, directions)[1]

    if autodiff_backend.name == "jax":
        actual = curvature(pair)
    else:
        import torch

        _, actual = torch.autograd.functional.hvp(
            objective(pair), autodiff_backend.array(points), autodiff_backend.array(directions)
        )
    assert_close(actual, curvature(reference), rtol=5e-13, atol=5e-13)


@pytest.mark.parametrize("kind", KINDS)
def test_bilinear_batched_tangents(kind):
    pair = _step_pair(kind, jnp.asarray)
    reference = _step_pair(kind, jnp.asarray, reference=True)
    b = jnp.arange(1.0, 7.0).reshape(2, 3)
    points = (jnp.array([-1.0, -3.0]), b, jnp.array(0.25))
    directions = tuple(0.3 * x for x in points)

    def tangent(inputs):
        return jax.jvp(pair, (points[0], inputs, points[2]), directions)[1]

    transitions, inputs = jax.jit(jax.vmap(tangent))(jnp.stack([b, b.at[0, 1].set(jnp.nan)]))
    expected_a, expected_b = jax.jvp(reference, points, directions)[1]
    assert_close(transitions, jnp.stack([expected_a, expected_a]), rtol=5e-13, atol=5e-13)
    assert_close(inputs[0], expected_b, rtol=5e-13, atol=5e-13)
    assert_close(inputs[1, :, ::2], expected_b[:, ::2], rtol=5e-13, atol=5e-13)
    assert np.isnan(inputs[1, :, 1]).all()


DTYPES = ("float32", "float64", "complex64", "complex128")


def _overflowing_input(dtype):
    """Healthy outer columns beside a finite one whose solution overflows."""
    large = 2e38 if np.finfo(dtype).bits == 32 else 1e308
    a = np.diag([1.0, 0.0]).astype(dtype)
    b = np.array([[1.0, large, 2.0], [3.0, 0.0, 5.0]], dtype=dtype)
    if a.dtype.kind == "c":
        a[1, 1] = 0.5j
        b[:, 0] += 1j
        b[0, 1] *= 1j
    return a, b, np.ones((), dtype=np.finfo(dtype).dtype)


def _dense_pair(a, b, dt):
    transition, inputs = bilinear_step(stx.dense(a), b, dt)
    return transition.matrix, inputs


def _jax_reference(a, b, dt):
    unit = jnp.eye(len(a), dtype=a.dtype)
    system = unit - dt * a / 2
    return jnp.linalg.solve(system, unit + dt * a / 2), jnp.linalg.solve(system, dt * b)


def _energy(*arrays):
    return sum((abs(x) ** 2).sum() for x in arrays)


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_bilinear_overflow_reproducer(backend, dtype):
    large = 2e38 if dtype == "float32" else 1e308
    a = backend.array(np.diag([1.0, 0.0]).astype(dtype))
    b = backend.array(np.array([[1.0, large], [3.0, 0.0]], dtype=dtype))
    result = bilinear_step.results(stx.dense(a), b, dt=1.0)
    np.testing.assert_array_equal(to_host_array(result.status), [0, stx.Status.UNRESOLVED])
    transition, inputs = stx.values(result)
    np.testing.assert_array_equal(to_host_array(transition.matrix), np.diag([3.0, 1.0]))
    np.testing.assert_array_equal(to_host_array(inputs), [[2.0, np.nan], [3.0, np.nan]])


@pytest.mark.parametrize("dtype", DTYPES)
def test_bilinear_overflowing_column(backend, dtype):
    a, b, dt = _overflowing_input(dtype)
    expected = _reference(a, b[:, ::2], dt)
    rtol = 16 * np.finfo(dtype).eps

    def step(a, b, dt):
        result = bilinear_step.results(stx.dense(a), b, dt)
        transition, inputs = stx.values(result)
        return result.status, transition.matrix, inputs

    for run in (step, jax.jit(step)) if backend.name == "jax" else (step,):
        status, transition, inputs = run(*map(backend.array, (a, b, dt)))
        np.testing.assert_array_equal(to_host_array(status), [0, stx.Status.UNRESOLVED, 0])
        assert_close((transition, inputs[:, ::2]), expected, rtol=rtol, atol=0)
        assert np.isnan(to_host_array(inputs)[:, 1]).all()


def test_bilinear_overflowing_vector(backend):
    a, b, _ = _overflowing_input("float64")
    result = bilinear_step.results(stx.dense(backend.array(a)), backend.array(b[:, 1]), 1.0)
    assert result.status.shape == ()
    assert int(result.status) == stx.Status.UNRESOLVED


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("target", ["transition", "inputs", "both"])
def test_bilinear_overflow_independent_gradients(autodiff_backend, dtype, target):
    points = _overflowing_input(dtype)
    healthy = np.array([0, 2])

    def select(transition, inputs):
        return {"transition": (transition,), "inputs": (inputs,)}.get(target, (transition, inputs))

    def loss(a, b, dt):
        transition, inputs = _dense_pair(a, b, dt)
        return _energy(*select(transition, inputs[:, healthy]))

    def expected(a, b, dt):
        return _energy(*select(*_jax_reference(a, b[:, healthy], dt)))

    correct = jax.grad(expected, argnums=(0, 1, 2))(*map(jnp.asarray, points))
    rtol = 64 * np.finfo(dtype).eps
    for jit in (False, True) if autodiff_backend.name == "jax" else (False,):
        actual = _gradients(autodiff_backend, loss, autodiff_backend.array(points), jit=jit)
        # Torch and JAX use conjugate conventions for complex cotangents.
        if autodiff_backend.name == "torch":
            actual = tuple(x.conj() for x in actual)
        assert_close(actual, correct, rtol=rtol, atol=rtol)
        assert np.all(to_host_array(actual[1])[:, 1] == 0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_bilinear_overflow_failed_gradients(autodiff_backend, dtype):
    points = autodiff_backend.array(_overflowing_input(dtype))

    def loss(a, b, dt):
        return _dense_pair(a, b, dt)[1][:, 1].sum().real

    for jit in (False, True) if autodiff_backend.name == "jax" else (False,):
        for gradient in _gradients(autodiff_backend, loss, points, jit=jit):
            assert np.isnan(to_host_array(gradient)).all()


@pytest.mark.parametrize("dtype", ("float32", "float64"))
@pytest.mark.parametrize("jit", [False, True])
def test_bilinear_overflow_hessian(dtype, jit):
    a, b, dt = map(jnp.asarray, _overflowing_input(dtype))
    healthy = np.array([0, 2])

    def objective(pair, columns):
        def loss(a, dt):
            transition, inputs = pair(a, b[:, columns], dt)
            inputs = inputs[:, healthy] if len(columns) == 3 else inputs
            return _energy(transition, inputs)

        return loss

    hessian = jax.hessian(objective(_dense_pair, np.arange(3)), argnums=(0, 1))
    actual = (jax.jit(hessian) if jit else hessian)(a, dt)
    expected = jax.hessian(objective(_jax_reference, healthy), argnums=(0, 1))(a, dt)
    rtol = 64 * np.finfo(dtype).eps
    assert_close(actual, expected, rtol=rtol, atol=100 * rtol)


@pytest.mark.parametrize("dtype", DTYPES)
def test_bilinear_overflow_batched_gradients(dtype):
    a, b, dt = map(jnp.asarray, _overflowing_input(dtype))
    healthy = np.array([0, 2])

    def loss(pair):
        def energy(a, b, dt):
            transition, inputs = pair(a, b, dt)
            return _energy(transition, inputs[:, healthy])

        return energy

    batch = jnp.stack([b, b.at[:, 1].set(1.0)])
    gradient = jax.grad(loss(_dense_pair), argnums=(0, 1, 2))
    actual = jax.jit(jax.vmap(gradient, in_axes=(None, 0, None)))(a, batch, dt)
    expected = jax.grad(loss(_jax_reference), argnums=(0, 1, 2))(a, batch[1], dt)
    rtol = 64 * np.finfo(dtype).eps
    for index in range(2):
        assert_close(tuple(x[index] for x in actual), expected, rtol=rtol, atol=rtol)


def test_bilinear_dense_pole_invalidates_columns(backend):
    a = backend.array(np.diag([1.0, -1.0]))
    b = backend.array(np.array([[1.0, 1e308, 0.0], [3.0, 0.0, 0.0]]))
    result = bilinear_step.results(stx.dense(a), b, 2.0)
    np.testing.assert_array_equal(to_host_array(result.status), [stx.Status.UNRESOLVED] * 3)
    transition, inputs = stx.values(result)
    assert np.isnan(to_host_array(transition.matrix)).all()
    assert np.isnan(to_host_array(inputs)).all()


@pytest.mark.parametrize("dtype", DTYPES)
def test_bilinear_dense_extreme_columns(backend, dtype):
    """Keep representable extreme, zero and widely graded columns accurate."""
    info = np.finfo(dtype)
    huge, tiny = float(info.max) / 8, float(info.tiny) * 8
    a = np.array([[1.0, 0.0], [0.0, -2.0]], dtype=dtype)
    b = np.array([[huge, tiny, 0.0, 1.0], [huge, tiny, 0.0, tiny]], dtype=dtype)
    result = bilinear_step.results(stx.dense(backend.array(a)), backend.array(b), 1.0)
    np.testing.assert_array_equal(to_host_array(result.status), [0, 0, 0, 0])
    expected = b * np.array([[2.0], [0.5]], dtype=dtype)
    assert_close(stx.values(result)[1], expected, rtol=4 * info.eps, atol=0)


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_bilinear_dense_graded_columns(backend, dtype):
    """Keep normal entries far below the largest entry of their column."""
    column = [1e35, 1e-32] if dtype == "float32" else [1e300, 1e-200]
    b = np.array([column, column[::-1]], dtype=dtype).T
    cases = [(np.zeros((2, 2), dtype=dtype), b, b)]
    if dtype == "float64":
        # The input survives any moderate shift here, but the small answer does not.
        graded = np.array([[1e300], [1.0]])
        cases.append((-2e200 * np.eye(2), graded, graded / 1e200))

    def step(a, b):
        result = bilinear_step.results(stx.dense(a), b, 1.0)
        return result.status, stx.values(result)[1]

    for a, inputs, expected in cases:
        for run in (step, jax.jit(step)) if backend.name == "jax" else (step,):
            status, actual = run(backend.array(a), backend.array(inputs))
            assert np.all(to_host_array(status) == stx.Status.OK)
            assert_close(actual, expected, rtol=4 * np.finfo(dtype).eps, atol=0)


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_bilinear_dense_derivatives_ignore_input_scale(autodiff_backend, dtype):
    """The step is linear in B, so its derivatives do not depend on the size of B."""
    large = 1e35 if dtype == "float32" else 1e300
    values = np.zeros((2, 2)), [[large], [0]], [[1 / large], [0]]
    a, b, tangent = autodiff_backend.array(tuple(np.array(x, dtype=dtype) for x in values))

    def step(b):
        return bilinear_step(stx.dense(a), b, 1.0)[1]

    def loss(b):
        return (large * step(b)[1]).sum()

    if autodiff_backend.name == "jax":
        for transform in (lambda f: f, jax.jit):
            gradient = transform(jax.grad(loss))(b)
            change = transform(lambda b, t: jax.jvp(step, (b,), (t,))[1])(b, tangent)
            assert_close(gradient, np.array([[0], [large]], dtype=dtype), rtol=0, atol=0)
            assert_close(change, tangent, rtol=0, atol=0)
    else:
        import torch

        source = b.clone().requires_grad_()
        loss(source).backward()
        change = torch.func.jvp(step, (b,), (tangent,))[1]
        assert_close(source.grad, np.array([[0], [large]], dtype=dtype), rtol=0, atol=0)
        assert_close(change, tangent, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ("float32", "float64"))
@pytest.mark.parametrize("drift,dt", [([1.0, 0.0], 1.0), ([0.0, 0.0], 2.0)])
def test_bilinear_dense_overflow_is_silent(dtype, drift, dt):
    """An overflowing column gives a status even when NumPy raises on overflow."""
    large = 2e38 if dtype == "float32" else 1e308
    a = np.diag(drift).astype(dtype)
    b = np.array([[1.0, large], [3.0, 0.0]], dtype=dtype)
    with stx.use_backend("numpy"):
        with np.errstate(over="raise", invalid="raise"):
            result = bilinear_step.results(stx.dense(a), b, dt)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bilinear_step.results(stx.dense(a), b, dt)
    np.testing.assert_array_equal(result.status, [0, stx.Status.UNRESOLVED])
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
