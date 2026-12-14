from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jla
import numpy as np
import pytest
from scipy.linalg import solve_triangular
from support.cases import representative_cases

import structax as stx
from structax.backends import by_name, jax_parallel
from structax.backends.jax_parallel import _candidate
from structax.backends.structured import Recurrences

REFERENCE = Recurrences(jnp, jax.lax.scan, asarray=jnp.asarray).banded_substitution

SUBSTITUTE = by_name("jax").kernels["banded_substitution"]

SOLVE = jax.jit(partial(SUBSTITUTE, width=1), static_argnames=("orientation",))

TRIAL = jax.jit(_candidate)

DTYPES = (np.float32, np.float64, np.complex64, np.complex128)


@pytest.fixture(autouse=True)
def force_parallel_scan(monkeypatch):
    monkeypatch.setattr(jax_parallel, "_on_cpu", lambda _: False)


def _pack(diagonal, off):
    return jnp.stack((diagonal, jnp.pad(off, (0, 1))))


def _poisson_factor(n, dtype):
    """Analytic Cholesky factor of the Dirichlet stencil, with optional edge phases."""
    index = np.arange(1, n + 1, dtype=np.float64)
    diagonal = np.sqrt((index + 1) / index)
    off = -1 / diagonal[:-1]
    if np.issubdtype(dtype, np.complexfloating):
        off = off * np.exp(0.3j * np.cos(index[:-1]))
    return _pack(jnp.asarray(diagonal, dtype), jnp.asarray(off, dtype))


def _matrix(factor, orientation):
    diagonal, off = np.asarray(factor)
    lower = np.diag(diagonal) + np.diag(off[:-1], -1)
    if orientation in ("transpose", "adjoint"):
        lower = lower.T
    if orientation in ("conjugate", "adjoint"):
        lower = lower.conj()
    return lower


def _trial(factor, rhs, orientation="plain"):
    if orientation in ("adjoint", "conjugate"):
        factor = factor.conj()
    if orientation in ("transpose", "adjoint"):
        factor = _pack(factor[0, ::-1], factor[1, -2::-1])
        rhs = rhs[::-1]
    rhs = rhs[:, None] if rhs.ndim == 1 else rhs
    return TRIAL(factor[0, :, None], jnp.pad(factor[1, :-1], (1, 0))[:, None], rhs)


def _compare(factor, rhs, orientation):
    value = SOLVE(factor, rhs, orientation=orientation)
    sequential = REFERENCE(factor, rhs, width=1, orientation=orientation)
    dense = solve_triangular(
        _matrix(factor, orientation), np.asarray(rhs), lower=orientation in ("plain", "conjugate")
    )
    tolerance = 1e-12 if np.finfo(factor.dtype).eps < 1e-10 else 3e-5
    assert value.dtype == factor.dtype and value.shape == rhs.shape
    np.testing.assert_allclose(value, sequential, rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(value, dense, rtol=tolerance, atol=tolerance)


@pytest.mark.slow
@pytest.mark.parametrize(
    "n",
    [
        1,
        2,
        3,
        7,
        8,
        15,
        16,
        63,
        64,
        pytest.param(513, marks=pytest.mark.slow),
        pytest.param(2000, marks=pytest.mark.slow),
    ],
)
def test_poisson_lengths(n):
    factor = _poisson_factor(n, np.float64)
    rhs = jnp.linspace(0.5, 1.5, n)
    _compare(factor, rhs, "plain")
    if n >= 64:
        assert _trial(factor, rhs)[1]


@pytest.mark.slow
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
@pytest.mark.parametrize("columns", [None, 3])
def test_orientations_and_right_hand_sides(dtype, orientation, columns):
    n = 65
    # The final storage slot is padding in every orientation.
    factor = _poisson_factor(n, dtype).at[1, -1].set(jnp.nan)
    rhs = jnp.cos(jnp.arange(n) / 3).astype(dtype)
    if jnp.iscomplexobj(rhs):
        rhs = rhs + (0.2j * rhs[::-1])
    if columns is not None:
        rhs = jnp.stack((rhs, rhs[::-1], rhs + 1), axis=1)
    assert _trial(factor, rhs, orientation)[1]
    _compare(factor, rhs, orientation)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", DTYPES)
def test_empty_axes(dtype):
    for shape in ((0,), (0, 2), (64, 0)):
        factor = jnp.zeros((2, shape[0]), dtype=dtype)
        rhs = jnp.zeros(shape, dtype=dtype)
        for orientation in ("plain", "transpose", "adjoint", "conjugate"):
            actual = SOLVE(factor, rhs, orientation=orientation)
            expected = REFERENCE(factor, rhs, width=1, orientation=orientation)
            assert actual.shape == shape and actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)


def _public_answers(monkeypatch, make_query, args):
    plan = stx.plan(make_query(*args), limits=stx.Limits(max_dense_entries=0))
    assert any(step.op == "banded_substitution" for step in plan._program.body)
    result = jax.jit(lambda *xs: plan.results(make_query(*xs)))(*args)
    with monkeypatch.context() as patch:
        patch.setattr(
            by_name("jax"), "kernels", {**by_name("jax").kernels, "banded_substitution": REFERENCE}
        )
        reference = stx.plan(make_query(*args), limits=plan.limits)
        sequential = jax.jit(lambda *xs: reference.results(make_query(*xs)))(*args)
    return result, sequential


def _triangle_query(diagonal, off, rhs):
    return stx.solve(stx.banded((off, diagonal), (-1, 0)), rhs)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("ratio", [2.0, 0.01])
def test_unsafe_multiplier_ranges_use_reference(monkeypatch, dtype, ratio):
    n = 1000
    # Keep the exact recurrence representable while the growing reductions overflow.
    exponent = 80 if np.finfo(dtype).eps > 1e-10 else 600
    scale = 2.0**exponent if ratio > 1 else 1.0
    diagonal = jnp.ones(n, dtype=dtype)
    off = jnp.full((n - 1,), -ratio, dtype=dtype)
    rhs = jnp.full((n,), (1 - ratio) * scale, dtype=dtype).at[0].set(scale)
    factor = _pack(diagonal, off)
    assert not _trial(factor, rhs)[1]
    np.testing.assert_array_equal(SOLVE(factor, rhs), REFERENCE(factor, rhs, width=1))
    np.testing.assert_allclose(SOLVE(factor, rhs), scale, rtol=1e-12, atol=1e-12)
    result, sequential = _public_answers(monkeypatch, _triangle_query, (diagonal, off, rhs))
    assert result.ok and sequential.ok
    np.testing.assert_array_equal(result.value, sequential.value)
    np.testing.assert_array_equal(
        result.diagnostics.backward_error, sequential.diagnostics.backward_error
    )
    assert result.diagnostics.backward_error <= 8 * n * np.finfo(dtype).eps


@pytest.mark.slow
@pytest.mark.parametrize(
    "bad_input", ["zero pivot", "infinite pivot", "nan band", "nan rhs", "overflow"]
)
def test_breakdown_and_status_match_reference(monkeypatch, bad_input):
    diagonal = jnp.full((65,), 2.0)
    off = jnp.full((64,), -1.0)
    rhs = jnp.ones((65, 2))
    if bad_input == "zero pivot":
        diagonal = diagonal.at[17].set(0)
    elif bad_input == "infinite pivot":
        diagonal = diagonal.at[17].set(jnp.inf)
    elif bad_input == "nan band":
        off = off.at[11].set(jnp.nan)
    elif bad_input == "nan rhs":
        rhs = rhs.at[17, 0].set(jnp.nan)
    else:
        off = jnp.full_like(off, -(2.0**22))
    factor = _pack(diagonal, off)
    assert not _trial(factor, rhs)[1]
    for orientation in ("plain", "transpose"):
        np.testing.assert_array_equal(
            SOLVE(factor, rhs, orientation=orientation),
            REFERENCE(factor, rhs, width=1, orientation=orientation),
        )
    result, sequential = _public_answers(monkeypatch, _triangle_query, (diagonal, off, rhs))
    assert np.any(result.status == stx.Status.UNRESOLVED)
    np.testing.assert_array_equal(result.status, sequential.status)
    np.testing.assert_array_equal(result.value, sequential.value)
    assert np.isnan(result.value[:, 0]).all()


def test_jit_vmap_jvp_and_grad_across_guard_outcomes():
    n = 65
    factor = _poisson_factor(n, np.complex128)
    small = factor.at[1].multiply(1e-12)
    rhs = jnp.sin(jnp.arange(n)) + 0.4j
    inputs = jnp.stack((factor, small)), jnp.stack((rhs, rhs[::-1]))
    assert _trial(factor, rhs, "adjoint")[1]
    assert not _trial(small, rhs[::-1], "adjoint")[1]
    direction = (0.03j * inputs[0], 0.2 * inputs[1])

    def exercise(substitution):
        def value(f, b):
            return substitution(f, b, width=1, orientation="adjoint")

        def loss(f, b):
            return jnp.vdot(rhs, value(f, b)).real

        values, tangents = jax.jit(lambda args, dots: jax.jvp(jax.vmap(value), args, dots))(
            inputs, direction
        )
        gradient = jax.jit(jax.vmap(jax.grad(loss, argnums=(0, 1))))(*inputs)
        return values, tangents, gradient

    for actual, expected in zip(
        jax.tree.leaves(exercise(SUBSTITUTE)), jax.tree.leaves(exercise(REFERENCE)), strict=True
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("operation", ["solve", "sample", "sample inverse"])
def test_public_solve_and_sample_differentiation(operation):
    n = 65
    diagonal = jnp.full(n, 2.125)
    off = jnp.full(n - 1, -1.0)
    key = jax.random.key(47)
    rhs = jnp.cos(jnp.arange(n) / 3)

    def bands(t):
        return diagonal + 0.1 * t, off - 0.03 * t

    def query(t):
        d, o = bands(t)
        operator = stx.banded((o, d, o), (-1, 0, 1), stx.positive_definite)
        if operation == "solve":
            return stx.solve(operator, rhs)
        return stx.sample(stx.inv(operator) if operation == "sample inverse" else operator, key)

    plan = stx.plan(query(0.0), limits=stx.Limits(max_dense_entries=0))
    steps = {step.op for step in plan._program.body}
    assert "banded_cholesky" in steps
    if operation != "sample":
        assert "banded_substitution" in steps
    assert plan.results(query(0.0)).ok

    def value(t):
        return plan(query(t))

    def dense(t):
        d, o = bands(t)
        matrix = jnp.diag(d) + jnp.diag(o, 1) + jnp.diag(o, -1)
        if operation == "solve":
            return jnp.linalg.solve(matrix, rhs)
        draw = jax.random.normal(key, (n,), dtype=d.dtype)
        root = jnp.linalg.cholesky(matrix)
        if operation == "sample inverse":
            return jla.solve_triangular(root.T, draw, lower=False)
        return root @ draw

    def exercise(function):
        t = jnp.array(0.2)

        def loss(point):
            return jnp.vdot(rhs, function(point))

        return (
            jax.jit(jax.vmap(function))(jnp.array([0.2, -0.1])),
            jax.jit(lambda x: jax.jvp(function, (x,), (jnp.ones_like(x),)))(t),
            jax.jit(jax.grad(loss))(t),
        )

    for actual, expected in zip(
        jax.tree.leaves(exercise(value)), jax.tree.leaves(exercise(dense)), strict=True
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "n", [64, pytest.param(513, marks=pytest.mark.slow), pytest.param(8192, marks=pytest.mark.slow)]
)
def test_parallel_jaxpr_halves_the_system_at_each_stage(n):
    factor = jax.ShapeDtypeStruct((2, n), jnp.float64)
    rhs = jax.ShapeDtypeStruct((n,), jnp.float64)
    outer = jax.make_jaxpr(partial(SUBSTITUTE.__wrapped__, width=1))(factor, rhs).jaxpr
    (linear_solve,) = (eq for eq in outer.eqns if eq.primitive.name == "custom_linear_solve")
    for solve in (
        linear_solve.params["jaxprs"].solve,
        linear_solve.params["jaxprs"].transpose_solve,
    ):
        names = {eq.primitive.name for eq in solve.jaxpr.eqns}
        assert names.isdisjoint({"scan", "while"})
        (guard,) = (eq for eq in solve.jaxpr.eqns if eq.primitive.name == "cond")
        fallback, parallel = guard.params["branches"]
        (scan,) = (eq for eq in fallback.jaxpr.eqns if eq.primitive.name == "scan")
        assert scan.params["length"] == n
        assert {eq.primitive.name for eq in parallel.jaxpr.eqns}.isdisjoint({"scan", "while"})

        # Each reduction multiplies two coefficient slices with length floor(n/2).
        products = [
            eq.outvars[0].aval.shape[0]
            for eq in solve.jaxpr.eqns
            if eq.primitive.name == "mul" and all(var.aval.ndim == 2 for var in eq.invars)
        ]
        assert products[: 2 * (n.bit_length() - 1) : 2] == [
            n >> shift for shift in range(1, n.bit_length())
        ]


def test_cpu_default_uses_sequential_reference(monkeypatch):
    monkeypatch.undo()
    n = 128
    factor = jax.ShapeDtypeStruct((2, n), jnp.float64)
    rhs = jax.ShapeDtypeStruct((n,), jnp.float64)
    jaxpr = jax.make_jaxpr(partial(SUBSTITUTE.__wrapped__, width=1))(factor, rhs).jaxpr
    names = {eq.primitive.name for eq in jaxpr.eqns}
    assert "scan" in names and "custom_linear_solve" not in names


@pytest.mark.parametrize(
    *representative_cases(
        ("columns", [None, 3]),
        ("orientation", ["plain", "transpose", "adjoint", "conjugate"]),
        ("dtype", DTYPES),
    )
)
def test_orientations_and_right_hand_sides_smoke(dtype, orientation, columns):
    test_orientations_and_right_hand_sides(dtype, orientation, columns)


@pytest.mark.parametrize(*representative_cases(("ratio", [2.0, 0.01]), ("dtype", DTYPES)))
def test_unsafe_multiplier_ranges_use_reference_smoke(monkeypatch, dtype, ratio):
    test_unsafe_multiplier_ranges_use_reference(monkeypatch, dtype, ratio)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "n",
            [
                1,
                2,
                3,
                7,
                8,
                15,
                16,
                63,
                64,
                pytest.param(513, marks=pytest.mark.slow),
                pytest.param(2000, marks=pytest.mark.slow),
            ],
        )
    )
)
def test_poisson_lengths_smoke(n):
    test_poisson_lengths(n)


@pytest.mark.parametrize(*representative_cases(("dtype", DTYPES)))
def test_empty_axes_smoke(dtype):
    test_empty_axes(dtype)


@pytest.mark.parametrize(
    *representative_cases(
        ("bad_input", ["zero pivot", "infinite pivot", "nan band", "nan rhs", "overflow"])
    )
)
def test_breakdown_and_status_match_reference_smoke(monkeypatch, bad_input):
    test_breakdown_and_status_match_reference(monkeypatch, bad_input)


@pytest.mark.parametrize(
    *representative_cases(("operation", ["solve", "sample", "sample inverse"]))
)
def test_public_solve_and_sample_differentiation_smoke(operation):
    test_public_solve_and_sample_differentiation(operation)
