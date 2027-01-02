"""Student-t densities keep their precision for every positive degree of freedom."""

from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from math import comb, log, pi

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_ok_value, to_host_array

import structax as stx
from structax import Status
from structax.distributions import Gaussian, StudentT

DTYPES = [np.float32, np.float64]
DIMENSIONS = [1, 2, 3, 50, 1001]
# The density changes its evaluation at df = 16, and in high dimensions again
# where df is a small multiple of n.
DEGREES = [1e-3, 0.5, 4.0, 15.99, 16.0, 16.01, 100.0, 1e3, 3.7e3, 1e4, 1e6, 2.0**26, 1e12]
PI = Decimal("3.14159265358979323846264338327950288419716939937510582097494459")


def bernoulli_numbers(count):
    numbers = [Fraction(1)]
    for m in range(1, count):
        numbers.append(-sum(comb(m + 1, k) * numbers[k] for k in range(m)) / (m + 1))
    return numbers


BERNOULLI = bernoulli_numbers(27)


def log_gamma(z):
    """Shift the argument past 40, where the Stirling series resolves 36 digits."""
    shift = Decimal(0)
    while z < 40:
        shift, z = shift + z.ln(), z + 1
    series = sum(
        Decimal(b.numerator) / (b.denominator * k * (k - 1) * z ** (k - 1))
        for k, b in enumerate(BERNOULLI)
        if k >= 2 and b
    )
    return (z - Decimal("0.5")) * z.ln() - z + (2 * PI).ln() / 2 + series - shift


def reference(df, n, quadratic):
    """The defining formula at unit scale, in 60-digit arithmetic."""
    normalizer = log_gamma((df + n) / 2) - log_gamma(df / 2) - (df * PI).ln() * n / 2
    return normalizer - (df + n) / 2 * (1 + quadratic / df).ln()


def exact_density(df, x):
    """The log density and its derivative in df at the stored inputs."""
    df = Decimal(float(df))
    with localcontext() as context:
        # The log-gamma values grow with df and cancel.
        context.prec, n = 60 + 2 * max(0, df.adjusted()), len(x)
        quadratic = sum(Decimal(float(v)) ** 2 for v in x)
        step = df * Decimal("1e-12")
        slope = reference(df + step, n, quadratic) - reference(df - step, n, quadratic)
        return float(reference(df, n, quadratic)), float(slope / (2 * step))


def observations(n, dtype):
    """The center, a typical event and one far in the tail."""
    pattern = np.resize([1.0, -0.5, 0.25], n)
    return [np.asarray(c * pattern, dtype=dtype) for c in (0.0, 1.0, 30.0)]


def unit_law(backend, df, n, dtype, form="scale"):
    build = StudentT.from_scale if form == "scale" else StudentT.from_inverse_scale
    return build(df, stx.diag(backend.array(np.ones(n, dtype)), stx.positive_definite))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("df", [1e-3, 4.0, 1e3, 1e6, 2.0**26, 1e12])
def test_center_density_in_two_dimensions_is_independent_of_df(backend, dtype, df):
    law = unit_law(backend, df, 2, dtype)
    answer = law.log_prob.results(backend.array(np.zeros(2, dtype)))
    assert to_host_array(answer.value).dtype == dtype
    assert_ok_value(answer, -log(2 * pi), rtol=np.finfo(dtype).eps, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", DIMENSIONS)
@pytest.mark.parametrize("form", ["scale", "inverse_scale"])
def test_density_matches_the_exact_formula(backend, form, n, dtype):
    x = np.stack(observations(n, dtype), axis=1)
    for df in DEGREES:
        df = dtype(df)
        answer = unit_law(backend, backend.array(df), n, dtype, form).log_prob.results(
            backend.array(x)
        )
        expected = [exact_density(df, column)[0] for column in x.T]
        assert_ok_value(answer, expected, rtol=32 * np.finfo(dtype).eps, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("form", ["scale", "inverse_scale"])
def test_large_df_reaches_the_gaussian_density(backend, form, dtype):
    matrix = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.25], [0.0, 0.25, 1.5]], dtype)
    operator = stx.dense(backend.array(matrix), stx.positive_definite)
    loc, x = (backend.array(np.array(v, dtype)) for v in ([1.0, -0.5, 0.25], [0.5, 2.0, -1.0]))
    if form == "scale":
        build, gaussian = StudentT.from_scale, Gaussian.from_covariance(operator, mean=loc)
    else:
        build, gaussian = StudentT.from_inverse_scale, Gaussian.from_precision(operator, mean=loc)
    expected = to_host_array(gaussian.log_prob(x))
    for df in (1e20, 1e37):
        law = build(df, operator, loc=loc)
        assert_ok_value(law.log_prob.results(x), expected, rtol=8 * np.finfo(dtype).eps, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_an_underflowing_ratio_keeps_the_gaussian_gradient(autodiff_backend, dtype):
    # quadratic / df underflows to zero, while the gradient in x stays -x.
    backend, tiny = autodiff_backend, np.finfo(dtype).tiny
    x = np.array([np.sqrt(64 * tiny)], dtype)
    law = unit_law(backend, backend.array(dtype(0.25 / tiny)), 1, dtype)
    if backend.name == "jax":
        gradient = jax.grad(law.log_prob)(backend.array(x))
    else:
        import torch

        gradient = torch.func.grad(law.log_prob)(backend.array(x))
    np.testing.assert_allclose(to_host_array(gradient), -x, rtol=8 * np.finfo(dtype).eps)


def df_derivatives(backend, density):
    """Forward and reverse derivatives in df, compiled once for dynamic arguments in JAX."""
    if backend.name == "jax":

        def forward(t, *args):
            return jax.jvp(lambda t: density(t, *args), (t,), (jnp.ones_like(t),))[1]

        return jax.jit(forward), jax.jit(jax.grad(density))
    import torch

    def forward(t, *args):
        return torch.func.jvp(lambda t: density(t, *args), (t,), (torch.ones_like(t),))[1]

    return forward, torch.func.grad(density)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", DIMENSIONS)
def test_df_derivatives_match_the_exact_formula(autodiff_backend, n, dtype):
    backend = autodiff_backend
    for x in observations(n, dtype)[:2]:
        point = backend.array(x)
        derivatives = df_derivatives(
            backend, lambda t, x: unit_law(backend, t, n, dtype).log_prob(x)
        )
        for df in map(dtype, DEGREES):
            expected = exact_density(df, x)[1]
            for derivative in derivatives:
                actual = to_host_array(derivative(backend.array(df), point))
                if n == 2 and not x.any():
                    assert actual == 0
                else:
                    tolerance = 4096 * np.finfo(dtype).eps
                    np.testing.assert_allclose(actual, expected, rtol=tolerance, err_msg=str(df))


@pytest.mark.parametrize("form", ["scale", "inverse_scale"])
@pytest.mark.parametrize("dtype,df", [(np.float32, 1e20), (np.float32, 1e37), (np.float64, 1e300)])
def test_density_and_df_derivatives_at_extreme_degrees(autodiff_backend, form, dtype, df):
    # Neither 1/df² nor quadratic/df² is a normal number. The ratio itself moves
    # across 1/4, where the derivative changes its evaluation.
    backend, df = autodiff_backend, dtype(df)
    edge = dtype(np.sqrt(df / 4))
    points = [edge, np.nextafter(edge, dtype(0)), np.nextafter(edge, dtype(np.inf))]
    points += [dtype(c * np.sqrt(df)) for c in (1e-3, 0.1, 0.3, 1.0, 3.0)]
    derivatives = df_derivatives(
        backend, lambda t, x: unit_law(backend, t, 2, dtype, form).log_prob(x)
    )
    for point in points:
        x = np.array([point, 0], dtype)
        value, expected = exact_density(df, x)
        law = unit_law(backend, backend.array(df), 2, dtype, form)
        answer = law.log_prob.results(backend.array(x))
        assert_ok_value(answer, value, rtol=8 * np.finfo(dtype).eps, atol=0)
        for derivative in derivatives:
            actual = to_host_array(derivative(backend.array(df), backend.array(x)))
            np.testing.assert_allclose(actual, expected, rtol=64 * np.finfo(dtype).eps)


# At df = 1e-3 the ratio quadratic / df of these events is finite, but
# quadratic / df² overflows.
DISTANT_EVENTS = [(np.float32, 1.6e16), (np.float64, 1e151)]


@pytest.mark.parametrize("form", ["scale", "inverse_scale"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_event_hessian_tracks_the_operator_scale(form, dtype):
    build = StudentT.from_scale if form == "scale" else StudentT.from_inverse_scale

    def density(x, entry):
        operator = stx.diag(entry[None], stx.positive_definite)
        return build(4.0, operator).log_prob(x[None])

    large = [1e10, 1e12, 10**12.75, 1e13, 1e15] if dtype == np.float32 else [1e80, 1e100]
    # Equal scales, far outside the scale and far inside it.
    x = np.array([*large, large[-1], 1.0], dtype)
    sd = np.array([*large, large[0], large[-1]], dtype)
    entry = sd * sd if form == "scale" else 1 / (sd * sd)
    variance = entry.astype(np.float64)
    if form == "inverse_scale":
        variance = 1 / variance
    square = x.astype(np.float64) ** 2
    denominator = 4 * variance + square
    expected = (5 / denominator) * ((square - 4 * variance) / denominator)
    for mode in (jax.jacfwd, jax.jacrev):
        hessian = jax.jit(jax.vmap(mode(jax.grad(density))))
        np.testing.assert_allclose(
            hessian(x, entry), expected, rtol=32 * np.finfo(dtype).eps, atol=0
        )


UNRESOLVED_EVENTS = [
    (np.float32, 1e10, 1e-10, 4.0),
    (np.float64, 1e155, 1, 4.0),
    # The quadratic itself is finite, but dividing by df overflows.
    (np.float32, 1e18, 1, 1e-3),
    (np.float64, 1e153, 1, 1e-3),
]


def _check_unresolved_tail(array, grad, dtype, x, sd, df):
    args = array(dtype(x)), array(dtype(sd**2))

    def density(x, scale):
        operator = stx.diag(scale[None], stx.positive_definite)
        return StudentT.from_scale(df, operator).log_prob.results(x[None])

    answer = density(*args)
    assert to_host_array(answer.status) == Status.UNRESOLVED
    assert np.isnan(to_host_array(answer.value))
    fallback = replace(answer, value=array(dtype(0)), status=answer.status * 0)

    def loss(x, scale, recover):
        result = density(x, scale)
        return stx.recover(result, fallback).value if recover else result.value

    derivative = grad(loss, argnums=(0, 1))
    for gradient in derivative(*args, False):
        assert np.isnan(to_host_array(gradient))
    for gradient in derivative(*args, True):
        assert to_host_array(gradient) == 0


@pytest.mark.parametrize("dtype,x,sd,df", UNRESOLVED_EVENTS)
def test_unresolved_tail_gradients(dtype, x, sd, df):
    _check_unresolved_tail(jnp.asarray, jax.grad, dtype, x, sd, df)


@pytest.mark.torch
@pytest.mark.parametrize("dtype,x,sd,df", UNRESOLVED_EVENTS)
def test_torch_unresolved_tail_gradients(dtype, x, sd, df):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        _check_unresolved_tail(torch.as_tensor, torch.func.grad, dtype, x, sd, df)


@pytest.mark.torch
@pytest.mark.parametrize("mode", ["vmap_grad", "jacfwd"])
def test_torch_event_transforms(mode):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        unit = stx.diag(torch.ones(2, dtype=torch.float64), stx.positive_definite)
        density = StudentT.from_scale(4.0, unit).log_prob
        x = torch.tensor([[3.0, 1.0], [0.5, -1.0]], dtype=torch.float64)
        if mode == "vmap_grad":
            actual = torch.func.vmap(torch.func.grad(density))(x)
        else:
            actual = torch.func.jacfwd(density)(x[0])
            x = x[0]
        expected = -6 * x / (4 + (x * x).sum(dim=-1, keepdim=True))
        torch.testing.assert_close(actual, expected, rtol=1e-14, atol=0)


def _check_mixed_events(array, grad, axis, bad):
    rows = np.array([[3.0, 1.0], [bad, 0.0], [1.0, 2.0]])
    if axis == 0:
        # The second batch has no failures. The event axis precedes both batch axes.
        rows = np.stack((rows, rows[[2, 0, 2]]))
    events = np.moveaxis(rows, -1, axis)
    args = array(events.copy()), array(np.eye(2)), array(np.float64(4))

    def loss(x, scale, df, target):
        law = StudentT.from_scale(df, stx.dense(scale), event_axis=axis)
        if target == "sum":
            return law.log_prob(x).sum()
        if target == "first":
            return law.log_prob(x).reshape(-1)[0]
        answer = law.log_prob.results(x)
        fallback = replace(answer, value=array(np.zeros(rows.shape[:-1])), status=answer.status * 0)
        return stx.recover(answer, fallback).value.sum()

    derivative = grad(loss, argnums=(0, 1, 2))
    dx, dscale, ddf = derivative(*args, "sum")
    flat = rows.reshape(-1, 2).copy()
    flat[1] = 0
    q = (flat**2).sum(axis=1)
    weight = 6 / (4 + q)
    expected = -weight[:, None] * flat
    expected[1] = np.nan

    def event_rows(dx):
        return np.moveaxis(to_host_array(dx), axis, -1).reshape(-1, 2)

    np.testing.assert_allclose(event_rows(dx), expected, rtol=1e-14, atol=0)
    assert np.isnan(to_host_array(dscale)).all()
    assert np.isnan(to_host_array(ddf))

    # In two dimensions the normalizer is independent of df.
    dx, dscale, ddf = derivative(*args, "first")
    np.testing.assert_allclose(event_rows(dx)[0], expected[0], rtol=1e-14, atol=0)
    np.testing.assert_array_equal(event_rows(dx)[1:], 0)
    matrix = (weight[0] * np.outer(flat[0], flat[0]) - np.eye(2)) / 2
    slope = (weight[0] * q[0] / 4 - np.log1p(q[0] / 4)) / 2
    np.testing.assert_allclose(to_host_array(dscale), matrix, rtol=1e-14, atol=0)
    np.testing.assert_allclose(to_host_array(ddf), slope, rtol=1e-14, atol=0)

    expected[1] = 0
    recovered, _, _ = derivative(*args, "recover")
    np.testing.assert_allclose(event_rows(recovered), expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize("axis", [-1, 0])
@pytest.mark.parametrize("bad", [np.nan, np.inf, 1e200])
def test_mixed_event_gradients(axis, bad):
    _check_mixed_events(jnp.asarray, jax.grad, axis, bad)


@pytest.mark.torch
@pytest.mark.parametrize("axis", [-1, 0])
@pytest.mark.parametrize("bad", [np.nan, np.inf, 1e200])
def test_torch_mixed_event_gradients(axis, bad):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        _check_mixed_events(torch.as_tensor, torch.func.grad, axis, bad)


@pytest.mark.parametrize("form", ["scale", "inverse_scale"])
@pytest.mark.parametrize("dtype,far", DISTANT_EVENTS)
@pytest.mark.parametrize("mode", [jax.jacfwd, jax.jacrev])
def test_event_hessian_in_the_tail(form, dtype, far, mode):
    unit = stx.diag(jnp.ones(1, dtype), stx.positive_definite)
    build = StudentT.from_scale if form == "scale" else StudentT.from_inverse_scale

    def density(x, df):
        return build(df, unit).log_prob(x[None])

    gradient = jax.grad(density)
    hessian = mode(gradient)
    evaluate = jax.jit(jax.vmap(lambda x, df: (gradient(x, df), hessian(x, df)), (0, None)))
    if dtype == np.float32:
        tail = [1e10, 1e12, 10**12.75, 1e15]
    else:
        tail = [1e70, 1e80, 1e100, 1e103, 1e110, 1e120, 1e139]
    points = np.array([0, 0.125, -3, *tail, -far], dtype)
    x = points.astype(np.float64)
    for df in (dtype(1e-3), dtype(4), dtype(0.25 / np.finfo(dtype).tiny)):
        slope, curvature = evaluate(points, df)
        # Divide twice to avoid squaring a denominator near the dtype limit.
        denominator = float(df) + x * x
        weight = (float(df) + 1) / denominator
        expected = weight * ((x * x - float(df)) / denominator)
        tolerance = 16 * np.finfo(dtype).eps
        np.testing.assert_allclose(slope, -weight * x, rtol=tolerance, atol=0)
        np.testing.assert_allclose(curvature, expected, rtol=tolerance, atol=0)


@pytest.mark.parametrize("form", ["scale", "inverse_scale"])
@pytest.mark.parametrize("dtype,far", DISTANT_EVENTS)
def test_df_derivatives_of_a_distant_event_are_finite(autodiff_backend, form, dtype, far):
    backend, df, x = autodiff_backend, dtype(1e-3), np.array([far, 0], dtype)
    value, slope = exact_density(df, x)
    t, point, tolerance = backend.array(df), backend.array(x), 16 * np.finfo(dtype).eps
    answer = unit_law(backend, t, 2, dtype, form).log_prob.results(point)
    assert_ok_value(answer, value, rtol=tolerance, atol=0)
    for derivative in df_derivatives(
        backend, lambda t: unit_law(backend, t, 2, dtype, form).log_prob(point)
    ):
        np.testing.assert_allclose(to_host_array(derivative(t)), slope, rtol=tolerance)


@pytest.mark.parametrize("form", ["scale", "inverse_scale"])
@pytest.mark.parametrize("dtype,far", DISTANT_EVENTS)
def test_forward_derivative_in_a_distant_event_is_finite(autodiff_backend, form, dtype, far):
    backend, df = autodiff_backend, dtype(1e-3)
    law = unit_law(backend, backend.array(df), 2, dtype, form)
    point = backend.array(np.array([far, 0], dtype))
    # Scale the event about the center, which gives x · ∇ log p = -(df + n) here.
    forward, _ = df_derivatives(backend, lambda c: law.log_prob(c * point))
    actual = to_host_array(forward(backend.array(dtype(1))))
    np.testing.assert_allclose(actual, -(float(df) + 2), rtol=16 * np.finfo(dtype).eps)


@pytest.mark.parametrize("form", ["scale", "inverse_scale"])
@pytest.mark.parametrize("dtype,far", DISTANT_EVENTS)
def test_a_distant_event_leaves_its_neighbor_differentiable(autodiff_backend, form, dtype, far):
    backend, df = autodiff_backend, dtype(1e-3)
    events = backend.array(np.array([[1, far], [0, 0]], dtype))
    slope = exact_density(df, np.array([1, 0], dtype))[1]
    for derivative in df_derivatives(
        backend, lambda t: unit_law(backend, t, 2, dtype, form).log_prob(events)[0]
    ):
        actual = to_host_array(derivative(backend.array(df)))
        np.testing.assert_allclose(actual, slope, rtol=16 * np.finfo(dtype).eps)


@pytest.mark.parametrize("dtype", DTYPES)
def test_mapped_center_derivative_in_two_dimensions_is_exactly_zero(dtype):
    scale = stx.diag(jnp.ones(2, dtype), stx.positive_definite)

    def density(df, x):
        answer = StudentT.from_scale(df, scale).log_prob.results(x)
        return answer.value, answer.status

    df = jnp.asarray(np.resize([1e3, 2.0**26], 8), dtype)
    mapped = jax.jit(jax.vmap(jax.value_and_grad(density, has_aux=True)))
    (value, status), derivative = mapped(df, jnp.zeros((8, 2), dtype))
    np.testing.assert_array_equal(status, int(Status.OK))
    np.testing.assert_allclose(value, -log(2 * pi), rtol=np.finfo(dtype).eps)
    np.testing.assert_array_equal(derivative, 0)


@pytest.mark.parametrize("df", [2.5, 40.0])
@pytest.mark.parametrize("scale", [0.1, 3.0])
def test_second_derivatives_match_differences_of_the_first(df, scale):
    x = scale * np.array([1.0, -0.5, 0.25])
    law = stx.diag(jnp.ones(3), stx.positive_definite)
    second = jax.hessian(lambda t: StudentT.from_scale(t, law).log_prob(jnp.asarray(x)))(df)
    step = 2.0**-16
    expected = (exact_density(df + step, x)[1] - exact_density(df - step, x)[1]) / (2 * step)
    np.testing.assert_allclose(second, expected, rtol=1e-7)


@pytest.mark.parametrize("dtype", DTYPES)
def test_one_compiled_density_serves_every_df(dtype):
    x = jnp.zeros(2, dtype)
    scale = stx.diag(jnp.ones(2, dtype), stx.positive_definite)
    traces = []

    @jax.jit
    def density(df):
        traces.append(df)
        return StudentT.from_scale(df, scale).log_prob.results(x)

    for df in (1e-3, 4.0, 1e3, 1e6, 2.0**26, 1e12):
        assert_ok_value(density(dtype(df)), -log(2 * pi), rtol=np.finfo(dtype).eps, atol=0)
    assert len(traces) == 1


def test_trace_size_does_not_grow_with_the_dimension():
    def equations(n):
        scale = stx.diag(jnp.ones(n), stx.positive_definite)

        def density(df):
            return StudentT.from_scale(df, scale).log_prob(jnp.zeros(n))

        return len(jax.make_jaxpr(density)(5.0).eqns)

    assert equations(100_000) == equations(3)


@pytest.mark.parametrize("df", [-1.0, 0.0, np.nan, np.inf])
def test_invalid_df_is_masked_without_nan_derivatives(autodiff_backend, df):
    backend = autodiff_backend
    df, x = backend.array(np.float64(df)), backend.array(np.array([0.5, -1.0, 2.0]))
    answer = unit_law(backend, df, 3, np.float64).log_prob.results(x)
    assert to_host_array(answer.status) == Status.VIOLATED
    assert np.isnan(to_host_array(answer.value))

    def density(t):
        return unit_law(backend, t, 3, np.float64).log_prob(x)

    for derivative in df_derivatives(backend, density):
        assert to_host_array(derivative(df)) == 0
