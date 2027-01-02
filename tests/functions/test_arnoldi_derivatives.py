"""Generic Arnoldi derivatives are accurate or visibly failed, never silently wrong."""

from dataclasses import replace
from functools import partial
from math import factorial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as la
from support.arrays import to_host_array

import structax as stx

LIMITS = stx.Limits(max_dense_entries=0, max_column_loops=0)
DTYPES = [np.float32, np.float64, np.complex64, np.complex128]
# The steps == n case is not special: 40/35 and 60/40 use partial bases. Planning
# each shape and dtype dominates the cost, so the cases cover each of them once.
# In an arbitrary node order, all four give finite derivatives of the Laplacian
# with a relative error above 1e5.
CASES = [
    (30, 30, np.complex64),
    (40, 35, np.float32),
    (40, 40, np.float64),
    (60, 40, np.complex128),
]


def _laplacian(n):
    return 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)


def _convection(n, drift=0.5):
    """A nonnormal tridiagonal operator whose Schur nodes are ill conditioned."""
    return _laplacian(n) + drift * (np.eye(n, k=1) - np.eye(n, k=-1))


# Strong enough to lose the single-precision derivative in ten steps.
_steep = partial(_convection, drift=0.9)


def _data(matrix, n, dtype):
    rng = np.random.default_rng(182)
    a = matrix(n).astype(dtype)
    b, bar = rng.normal(size=(2, n))
    e = rng.normal(size=(n, n))
    if np.issubdtype(dtype, np.complexfloating):
        # A diagonal unitary similarity keeps the spectrum and makes A complex.
        phase = np.exp(1j * np.arange(n))
        a = phase[:, None] * a * phase.conj()
        b, bar, e = b * phase, bar * phase[::-1], e + 1j * rng.normal(size=(n, n))
    return tuple(x.astype(dtype) for x in (a, b, e, bar))


def _basis(a, b, steps):
    """An independent Krylov basis in double precision."""
    a = a.astype(np.result_type(a.dtype, np.float64))
    q = np.zeros((len(b), steps), dtype=a.dtype)
    q[:, 0] = b / la.norm(b)
    for j in range(1, steps):
        w = a @ q[:, j - 1]
        for _ in range(3):
            w = w - q[:, :j] @ (q[:, :j].conj().T @ w)
        q[:, j] = w / la.norm(w)
    return q


def _reference(a, b, e, bar, steps):
    """The derivative of Q exp(Qᴴ A Q) Qᴴ b at fixed Q, by scaling and squaring."""
    q = _basis(a, b, steps)
    h = q.conj().T @ a @ q
    rhs, seed = q.conj().T @ b, q.conj().T @ bar
    tangent = la.expm_frechet(h, q.conj().T @ e @ q, compute_expm=False) @ rhs
    gradient = la.expm_frechet(h.conj().T, np.outer(seed, rhs.conj()), compute_expm=False)
    return q @ tangent, q @ gradient @ q.conj().T


def _action(a, b, steps, rtol=None):
    method = stx.methods.ArnoldiFunction(num_steps=steps, rtol=rtol)
    return stx.apply(stx.expm(stx.dense(a)), b, method=method)


def _value_tolerance(dtype):
    """Keep the value of a partial projection clear of its rounding level.

    In single precision the stopping indicator of a partial basis can lie within
    rounding of the default tolerance. The primal status would then depend on
    the backend.
    """
    return 1e-3 if np.finfo(dtype).bits == 32 else None


def _derivatives(a, b, e, bar, steps):
    """Forward and reverse derivatives in the operator, with the primal value."""
    rtol = _value_tolerance(a.dtype)
    a, b, e, bar = map(jnp.asarray, (a, b, e, bar))

    def action(x):
        return stx.compute(_action(x, b, steps, rtol), limits=LIMITS)

    value, back = jax.vjp(action, a)
    _, tangent = jax.jvp(action, (a,), (e,))
    # JAX pairs cotangents without conjugation.
    (gradient,) = back(bar.conj())
    return tuple(map(np.asarray, (value, tangent, gradient.conj())))


def _fallback(result, value):
    """An accepted record with the structure of `result`."""
    return replace(result, value=value, status=result.status * 0)


def _relative_error(actual, expected):
    return la.norm(actual - expected) / la.norm(expected)


def _accurate_or_nan(actual, expected, dtype):
    if np.isnan(actual).any():
        assert np.isnan(actual).all()
        return False
    # The perturbed evaluation agrees to √ε. The reference allows a small multiple.
    assert _relative_error(actual, expected) < 10 * np.finfo(dtype).eps ** 0.5
    return True


def _check_contract(matrix, n, steps, dtype, data, results):
    """Every finite derivative is accurate, and the normal operator has one."""
    value, *derivatives = results
    accurate = [
        _accurate_or_nan(actual, target, dtype)
        for actual, target in zip(derivatives, _reference(*data, steps), strict=True)
    ]
    if matrix is _laplacian:
        # A normal compression has well-conditioned nodes, so refusing it
        # would hide the defect instead of fixing it.
        assert np.isfinite(value).all()
        assert all(accurate)
    elif steps == n:
        # The value is complete, but its nodes are too ill conditioned for
        # a derivative in any order.
        assert np.isfinite(value).all()
        assert not any(accurate)
    elif not np.isfinite(value).all():
        # A partial projection that has not converged fails as a whole.
        assert not any(accurate)


@pytest.mark.parametrize("n,steps,dtype", CASES)
def test_no_silent_instability(n, steps, dtype):
    for matrix in (_laplacian, _convection):
        data = _data(matrix, n, dtype)
        _check_contract(matrix, n, steps, dtype, data, _derivatives(*data, steps))


@pytest.mark.parametrize(
    "n,steps,dtype",
    [*((10, 10, dtype) for dtype in DTYPES), (40, 8, np.float32), (40, 8, np.complex128)],
)
def test_small_projections_stay_accurate(n, steps, dtype):
    for matrix in (_laplacian, _convection):
        a, b, e, bar = _data(matrix, n, dtype)
        # A short time lets the partial projection converge.
        a = a / 16 if steps < n else a
        value, tangent, gradient = _derivatives(a, b, e, bar, steps)
        assert np.isfinite(value).all()
        expected = _reference(a, b, e, bar, steps)
        for actual, target in zip((tangent, gradient), expected, strict=True):
            assert _accurate_or_nan(actual, target, dtype)


def test_full_jacobians_match():
    # Unit directions include entries with a negligible response.
    n = 8
    a, b = _laplacian(n), np.eye(n)[0]

    def action(x):
        return stx.compute(_action(x, jnp.asarray(b), n), limits=LIMITS)

    expected = np.stack(
        [la.expm_frechet(a.T, np.outer(row, b), compute_expm=False) for row in np.eye(n)]
    )
    for jacobian in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(jacobian(action)(jnp.asarray(a)), expected, atol=1e-12)


def test_unstable_column_does_not_affect_its_neighbour():
    steps, dtype = 10, np.float32
    n = 2 * steps
    a = la.block_diag(_steep(steps), _laplacian(steps) / 4).astype(dtype)
    e = np.random.default_rng(182).normal(size=(n, n)).astype(dtype)
    # A unit start makes the Krylov basis of a tridiagonal block exact, so each
    # compression is its own block and both projections close at ten steps.
    rhs = jnp.asarray(np.eye(n, dtype=dtype)[:, [0, steps]])

    def action(x):
        return stx.compute(_action(x, rhs, steps), limits=LIMITS)

    value, tangent = jax.jvp(action, (jnp.asarray(a),), (jnp.asarray(e),))
    assert np.isfinite(value).all()
    assert np.isnan(tangent[:, 0]).all()
    assert np.isfinite(tangent[:, 1]).all()
    # Reverse mode shares one operator gradient. A column outside the loss
    # cannot contaminate it, and a column inside the loss must.
    _, back = jax.vjp(action, jnp.asarray(a))
    ones = jnp.ones(n, dtype=dtype)
    (alone,) = back(jnp.column_stack([0 * ones, ones]))
    (both,) = back(jnp.column_stack([ones, ones]))
    assert np.isfinite(alone).all() and np.any(alone != 0)
    assert np.isnan(both).all()


def test_zero_directions_have_zero_derivatives():
    n, dtype = 10, np.float32
    a, b, e, bar = _data(_steep, n, dtype)

    def action(x, y):
        return stx.compute(_action(x, y, n), limits=LIMITS)

    arrays = jnp.asarray(a), jnp.asarray(b)
    _, tangent = jax.jvp(action, arrays, (jnp.zeros_like(arrays[0]), jnp.asarray(e[0])))
    np.testing.assert_allclose(tangent, la.expm(a) @ e[0], rtol=1e-3)
    _, back = jax.vjp(action, *arrays)
    for gradient in back(jnp.zeros(n, dtype=dtype)):
        np.testing.assert_array_equal(gradient, 0)
    # The same point fails as soon as the operator derivative is used.
    assert np.isnan(back(jnp.asarray(bar))[0]).all()


def _remote(big):
    """A Laplacian beside one remote eigenvalue that b cannot reach."""
    rng = np.random.default_rng(7)
    e = np.zeros((7, 7))
    e[1:, 1:] = rng.normal(size=(6, 6))
    b, bar = np.pad(rng.normal(size=(2, 6)), ((0, 0), (1, 0)))
    return la.block_diag([[big]], _laplacian(6)), b, e, bar


def _corner(a):
    """The entry reached only through the highest Newton coefficient."""
    first, last = np.eye(len(a))[[0, -1]]
    return a, first, np.outer(first, last), last


def _large_corner(a, size):
    """The same entry with inputs large enough to lift it out of the underflow range."""
    return a, *(size * x for x in _corner(a)[1:])


def _spectral_reference(a, b, e, bar, f, slope):
    """Daleckii–Krein formula for a symmetric block-diagonal operator."""
    w, u = la.eigh(a)
    gap = w[:, None] - w
    same = gap == 0
    table = np.where(same, slope(w)[:, None], (f(w)[:, None] - f(w)) / np.where(same, 1, gap))

    def frechet(x):
        return u @ (table * (u.T @ x @ u)) @ u.T

    return frechet(e) @ b, frechet(np.outer(bar, b))


def _trigonometric_reference(a, b, e, bar, part):
    def frechet(x, y):
        return part(la.expm_frechet(1j * x, 1j * y, compute_expm=False))

    return frechet(a, e) @ b, frechet(a.T, np.outer(bar, b))


def _shifted_reference(a, b, e, bar):
    """Derivatives of exp, with exp of the shift and the input sizes applied last.

    The exponential of the shift alone can underflow even in double precision.
    """
    shift = a[0, 0]
    chain = a - shift * np.eye(len(a))
    size, width, seed = (abs(x).max() for x in (b, e, bar))

    def frechet(x, y):
        return la.expm_frechet(x, y, compute_expm=False)

    tangent = frechet(chain, e / width) @ (b / size)
    gradient = frechet(chain.T, np.outer(bar / seed, b / size))
    return (
        tangent * np.exp(shift + np.log(width) + np.log(size)),
        gradient * np.exp(shift + np.log(seed) + np.log(size)),
    )


_TWO_CLUSTERS = np.eye(6, k=-1) + np.diag([0, 1, 1, 0, 1, 0]) / 32
_EXP = np.exp, np.exp
_ROOT = (lambda x: x**-0.5), (lambda x: -0.5 * x**-1.5)
_LOG = np.log, (lambda x: 1 / x)
_TANH = np.tanh, (lambda x: np.cosh(x) ** -2.0)
_SHIFT = "shift"
# The coefficients exp(−80) / 7! and exp(−730) / 7! underflow in their dtype.
_SHIFTED_CHAIN = 40 * np.eye(4, k=-1) - 80 * np.eye(4)
_SHIFTED_CHAIN_DOUBLE = 300 * np.eye(4, k=-1) - 730 * np.eye(4)
# In each case two evaluations of the interpolant can agree, or their difference
# can hide below a slope elsewhere in the spectrum, while both are wrong.
UNRELIABLE = {
    "remote-40": (stx.expm, _remote(40), np.float64, _EXP),
    "remote-50": (stx.expm, _remote(50), np.float64, _EXP),
    "remote-25-single": (stx.expm, _remote(25), np.float32, _EXP),
    "small-root": (stx.linalg.inv_sqrtm, _remote(1e-10), np.float64, _ROOT),
    "small-log": (stx.linalg.logm, _remote(1e-12), np.float64, _LOG),
    "clusters-exp": (stx.expm, _corner(_TWO_CLUSTERS), np.float64, None),
    "clusters-sin": (stx.linalg.sinm, _corner(_TWO_CLUSTERS), np.float64, np.imag),
    "clusters-cos": (stx.linalg.cosm, _corner(_TWO_CLUSTERS), np.float64, np.real),
    "underflow": (stx.expm, _corner(36 * np.eye(20, k=-1)), np.float32, None),
}
# Here the coefficient is lost before or while the two evaluations are compared.
LOST = {
    "shifted-underflow": (stx.expm, _large_corner(_SHIFTED_CHAIN, 1e13), np.float32, _SHIFT),
    "shifted-underflow-double": (
        stx.expm,
        _large_corner(_SHIFTED_CHAIN_DOUBLE, 1e150),
        np.float64,
        _SHIFT,
    ),
    "saturated-slope": (stx.linalg.tanhm, _corner(np.array([[10.0]])), np.float32, _TANH),
}


def _hard_case(name):
    function, data, dtype, form = (UNRELIABLE | LOST)[name]
    a, b, e, bar = data
    if form is None:
        reference = (
            la.expm_frechet(a, e, compute_expm=False) @ b,
            la.expm_frechet(a.T, np.outer(bar, b), compute_expm=False),
        )
    elif form is _SHIFT:
        reference = _shifted_reference(*data)
    elif isinstance(form, tuple):
        reference = _spectral_reference(*data, *form)
    else:
        reference = _trigonometric_reference(*data, form)
    method = stx.methods.ArnoldiFunction(num_steps=len(a))

    def action(x, rhs):
        return stx.compute(stx.apply(function(stx.dense(x)), rhs, method=method), limits=LIMITS)

    return action, tuple(x.astype(dtype) for x in data), reference


def test_hard_references_match_known_entries():
    # The corner entry of a chain of length n is a divided difference on 2n nodes.
    (_, _, clusters), (_, _, chain) = map(_hard_case, ("clusters-exp", "underflow"))
    np.testing.assert_allclose(clusters[0][-1], 2.5446860633e-8, rtol=1e-8)
    np.testing.assert_allclose(chain[0][-1], 36**38 / factorial(39), rtol=1e-8)


@pytest.mark.parametrize("name", UNRELIABLE)
def test_unreliable_interpolation_never_passes(name):
    action, (a, b, e, bar), expected = _hard_case(name)
    a, b, e, bar = map(jnp.asarray, (a, b, e, bar))
    value, back = jax.vjp(lambda x: action(x, b), a)
    _, tangent = jax.jvp(lambda x: action(x, b), (a,), (e,))
    assert np.isfinite(value).all()
    for actual, target in zip((tangent, back(bar)[0]), expected, strict=True):
        _accurate_or_nan(np.asarray(actual), target, a.dtype)


@pytest.mark.parametrize(
    "name,shift,link,size",
    [("shifted-underflow", 80, 40, 1e13), ("shifted-underflow-double", 730, 300, 1e150)],
)
def test_shifted_chain_references_match_known_entries(name, shift, link, size):
    _, _, expected = _hard_case(name)
    entry = np.exp(6 * np.log(link) + 2 * np.log(size) - shift) / factorial(7)
    np.testing.assert_allclose(expected[0][-1], entry, rtol=1e-8)


@pytest.mark.parametrize("name", LOST)
def test_lost_coefficients_never_pass(name):
    action, (a, b, e, bar), expected = _hard_case(name)
    a, b, e, bar = map(jnp.asarray, (a, b, e, bar))
    _, tangent = jax.jvp(lambda x: action(x, b), (a,), (e,))
    _, back = jax.vjp(lambda x: action(x, b), a)
    for actual, target in zip((tangent, back(bar)[0]), expected, strict=True):
        _accurate_or_nan(np.asarray(actual), target, a.dtype)


# Here exp and its slope are still normal numbers, and so is every entry of the
# forward derivative. Only the higher Taylor coefficients underflow.
NEARLY_LOST = [(np.float32, 85, 31.0), (np.float64, 706, 1e3)]


def _nearly_lost_case(dtype, shift, size):
    data = _large_corner(2 * np.eye(4, k=-1) - shift * np.eye(4), size)
    expected = _shifted_reference(*data)
    assert np.exp(-float(shift)) > np.finfo(dtype).tiny
    assert abs(expected[0]).min() > np.finfo(dtype).tiny
    return tuple(x.astype(dtype) for x in data), expected


def _check_nearly_lost(derivatives, expected, dtype):
    for actual, target in zip(derivatives, expected, strict=True):
        # The squares in a norm would underflow at this size.
        size = abs(target).max()
        _accurate_or_nan(actual / size, target / size, dtype)


@pytest.mark.parametrize("dtype,shift,size", NEARLY_LOST)
def test_normal_slopes_do_not_excuse_lost_coefficients(dtype, shift, size):
    data, expected = _nearly_lost_case(dtype, shift, size)
    _, *derivatives = _derivatives(*data, 4)
    _check_nearly_lost(derivatives, expected, dtype)


# The product of the direction and the right-hand side leaves the range of the
# dtype in the first three cases, although the derivative itself does not. Strong
# decay alone is no reason to fail.
SCALARS = [
    (np.float32, 87.0, 1e-19),
    (np.float32, 87.0, 1e-23),
    (np.float64, 707.0, 1e-154),
    (np.float32, -20.0, 1e19),
    (np.float32, -80.0, 1.0),
    (np.float32, -100.0, 1.0),
    (np.float64, -800.0, 1.0),
]


def _scalar_case(dtype, exponent, size):
    """Data for exp on a 1×1 matrix, and d exp(a) e b in an order that stays in range."""
    a = np.array([[exponent]], dtype=dtype)
    small = np.array([size], dtype=dtype)
    return (a, small, small[:, None], small), np.exp(exponent) * size * size


def _check_scalar(actual, expected, dtype):
    info = np.finfo(dtype)
    # Below the normal range only the absolute size is meaningful.
    np.testing.assert_allclose(actual, expected, rtol=20 * info.eps, atol=info.tiny)


@pytest.mark.parametrize("dtype,exponent,size", SCALARS)
def test_extreme_scales_keep_the_derivative(dtype, exponent, size):
    data, expected = _scalar_case(dtype, exponent, size)
    _, tangent, gradient = _derivatives(*data, 1)
    _check_scalar(tangent[0], expected, dtype)
    _check_scalar(gradient[0, 0], expected, dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scaling_does_not_hide_an_unreliable_derivative(dtype):
    # The verdict depends on the operator only, not on the size of the inputs.
    size = 1e-15 if dtype == np.float32 else 1e-100
    a, b, e, bar = (x.astype(dtype) for x in _corner(_TWO_CLUSTERS))
    _, *derivatives = _derivatives(a, size * b, size * e, size * bar, len(a))
    for derivative in derivatives:
        assert np.isnan(derivative).all()


STATIONARY = [
    (function, n, dtype, size)
    for function in ("cosm", "coshm")
    for n, dtype, size in [
        (1, np.float32, 1.0),
        (1, np.float64, 1.0),
        (3, np.float32, 1e6),
        (3, np.float64, 1.0),
    ]
]


def _stationary_action(function, n):
    method = stx.methods.ArnoldiFunction(num_steps=n)
    f = getattr(stx.linalg, function)
    return lambda x, b: stx.compute(stx.apply(f(stx.dense(x)), b, method=method), limits=LIMITS)


@pytest.mark.parametrize("function,n,dtype,size", STATIONARY)
def test_stationary_points_have_zero_derivatives(function, n, dtype, size):
    action = _stationary_action(function, n)
    zero, identity = jnp.zeros((n, n), dtype=dtype), jnp.eye(n, dtype=dtype)
    first = identity[0]
    _, tangent = jax.jvp(lambda x: action(x, first), (zero,), (size * identity,))
    _, back = jax.vjp(lambda x: action(x, first), zero)
    np.testing.assert_array_equal(tangent, 0)
    np.testing.assert_array_equal(back(size * first)[0], 0)


@pytest.mark.parametrize("compiled", [False, True])
def test_recover_on_failed_primal_lanes(compiled):
    # One step cannot converge from e₂, while e₁ spans an invariant subspace.
    matrix = jnp.array([[0.2, 1.0], [0.0, -0.1]])
    vectors = jnp.eye(2)

    def loss(a, b, shared):
        result = stx.results(_action(a, shared * b, 1), limits=LIMITS)
        return stx.recover(result, _fallback(result, shared * jnp.array([2.0, 3.0]))).value.sum()

    run = jax.vmap(jax.grad(loss, argnums=(0, 1, 2)), in_axes=(None, 0, None))
    ga, gb, gs = (jax.jit(run) if compiled else run)(matrix, vectors, 1.5)
    assert np.isfinite(ga[0]).all() and np.any(ga[0] != 0)
    np.testing.assert_allclose(gs[0], np.exp(0.2), rtol=1e-12)
    np.testing.assert_array_equal(ga[1], 0)
    np.testing.assert_array_equal(gb[1], 0)
    np.testing.assert_allclose(gs[1], 5.0)

    def active(a, b):
        return stx.compute(_action(a, b, 1), limits=LIMITS).sum()

    for gradient in jax.grad(active, argnums=(0, 1))(matrix, vectors[1]):
        assert np.isnan(gradient).all()


@pytest.mark.parametrize("n", [20, 40])
def test_timed_exponential_derivative_is_unaffected(n):
    a, b, e, bar = _data(_laplacian, n, np.float64)

    def action(x):
        (query,) = stx.functions.matrix_functions.exp_action(
            stx.dense(x), jnp.asarray(b), times=(1.0,), steps=n
        )
        return stx.compute(query, limits=LIMITS)

    _, tangent = jax.jvp(action, (jnp.asarray(a),), (jnp.asarray(e),))
    gradient = jax.grad(lambda x: jnp.vdot(bar, action(x)))(jnp.asarray(a))
    expected = _reference(a, b, e, bar, n)
    np.testing.assert_allclose(tangent, expected[0], rtol=1e-8)
    np.testing.assert_allclose(gradient, expected[1], rtol=1e-8, atol=1e-10)


def test_numpy_value_keeps_its_status():
    # The derivative check never downgrades a converged value.
    a, b, _, _ = _data(_convection, 20, np.float32)
    with stx.use_backend("numpy"):
        result = stx.results(_action(a, b, 20), limits=LIMITS)
    assert result.status == stx.Status.OK
    expected = la.expm(a.astype(np.float64)) @ b.astype(np.float64)
    expected_norm = np.linalg.norm(expected)
    assert np.linalg.norm(result.value - expected) <= 5e-4 * expected_norm
    np.testing.assert_allclose(
        result.value,
        expected,
        rtol=1e-3,
        atol=8 * np.finfo(np.float32).eps * expected_norm,
    )


@pytest.mark.torch
@pytest.mark.parametrize("n,steps,dtype", CASES)
def test_torch_parity(n, steps, dtype):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        for matrix in (_laplacian, _convection):
            data = _data(matrix, n, dtype)
            x, rhs, direction, seed = map(torch.tensor, data)

            def action(x, rhs=rhs):
                query = _action(x, rhs, steps, _value_tolerance(dtype))
                return stx.compute(query, limits=LIMITS)

            with torch.autograd.forward_ad.dual_level():
                dual = torch.autograd.forward_ad.make_dual(x, direction)
                tangent = torch.autograd.forward_ad.unpack_dual(action(dual)).tangent
                tangent = to_host_array(tangent)
            value = action(x.requires_grad_())
            (gradient,) = torch.autograd.grad((seed.conj() * value).real.sum(), x)
            results = (to_host_array(value.detach()), tangent, to_host_array(gradient))
            _check_contract(matrix, n, steps, dtype, data, results)


@pytest.mark.torch
def test_torch_recover_on_failed_primal_lane():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        a = torch.tensor([[0.2, 1.0], [0.0, -0.1]], dtype=torch.float64, requires_grad=True)
        shared = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
        b = torch.tensor([0.0, 1.0], dtype=torch.float64)
        fallback = torch.tensor([2.0, 3.0], dtype=torch.float64)
        result = stx.results(_action(a, shared * b, 1), limits=LIMITS)
        value = stx.recover(result, _fallback(result, shared * fallback)).value.sum()
        ga, gs = torch.autograd.grad(value, (a, shared))
        np.testing.assert_array_equal(to_host_array(ga), 0)
        np.testing.assert_allclose(to_host_array(gs), 5.0)
        (active,) = torch.autograd.grad(stx.compute(_action(a, b, 1), limits=LIMITS).sum(), a)
        assert torch.isnan(active).all()


@pytest.mark.torch
@pytest.mark.parametrize("name", UNRELIABLE)
def test_torch_unreliable_interpolation_never_passes(name):
    torch = pytest.importorskip("torch")
    forward = torch.autograd.forward_ad
    with stx.use_backend("torch"):
        action, arrays, expected = _hard_case(name)
        a, b, e, bar = map(torch.tensor, arrays)
        with forward.dual_level():
            tangent = forward.unpack_dual(action(forward.make_dual(a, e), b)).tangent
            tangent = to_host_array(tangent)
        value = action(a.requires_grad_(), b)
        assert torch.isfinite(value).all()
        (gradient,) = torch.autograd.grad(value, a, bar)
        for actual, target in zip((tangent, to_host_array(gradient)), expected, strict=True):
            _accurate_or_nan(actual, target, arrays[0].dtype)


@pytest.mark.torch
@pytest.mark.parametrize("transform", ["jacfwd", "jacrev", "vmap-grad", "vmap-jvp"])
def test_torch_function_transforms(transform):
    torch = pytest.importorskip("torch")
    n = 3
    matrix, start = _laplacian(n), np.eye(n)[1]
    # Entry [i, j, k] differentiates output i with respect to A[j, k].
    jacobian = np.stack(
        [la.expm_frechet(matrix, np.outer(row, start), compute_expm=False) for row in np.eye(n)]
    )
    directions = np.random.default_rng(182).normal(size=(4, n, n))
    shifts = np.array([0.0, 0.5])
    with stx.use_backend("torch"):
        a, b = torch.tensor(matrix), torch.tensor(start)

        def action(x):
            return stx.compute(_action(x, b, n), limits=LIMITS)

        if transform in ("jacfwd", "jacrev"):
            actual, expected = getattr(torch.func, transform)(action)(a), jacobian
        elif transform == "vmap-grad":
            batch = a + torch.tensor(shifts)[:, None, None] * torch.eye(n, dtype=a.dtype)
            actual = torch.func.vmap(torch.func.grad(lambda x: action(x).sum()))(batch)
            expected = np.exp(shifts)[:, None, None] * jacobian.sum(0)
        else:
            actual = torch.func.vmap(lambda e: torch.func.jvp(action, (a,), (e,))[1])(
                torch.tensor(directions)
            )
            expected = np.einsum("ijk,bjk->bi", jacobian, directions)
        np.testing.assert_allclose(to_host_array(actual), expected, rtol=1e-10, atol=1e-12)


def _torch_derivatives(torch, action, a, b, e, bar):
    forward = torch.autograd.forward_ad
    with forward.dual_level():
        tangent = forward.unpack_dual(action(forward.make_dual(a, e), b)).tangent
        tangent = to_host_array(tangent)
    a = a.clone().requires_grad_()
    (gradient,) = torch.autograd.grad(action(a, b), a, bar)
    return tangent, to_host_array(gradient)


@pytest.mark.torch
@pytest.mark.parametrize("name", LOST)
def test_torch_lost_coefficients_never_pass(name):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        action, arrays, expected = _hard_case(name)
        derivatives = _torch_derivatives(torch, action, *map(torch.tensor, arrays))
        for actual, target in zip(derivatives, expected, strict=True):
            _accurate_or_nan(actual, target, arrays[0].dtype)


@pytest.mark.torch
@pytest.mark.parametrize("dtype,shift,size", NEARLY_LOST)
def test_torch_normal_slopes_do_not_excuse_lost_coefficients(dtype, shift, size):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        data, expected = _nearly_lost_case(dtype, shift, size)

        def action(x, rhs):
            return stx.compute(_action(x, rhs, 4), limits=LIMITS)

        derivatives = _torch_derivatives(torch, action, *map(torch.tensor, data))
        _check_nearly_lost(derivatives, expected, dtype)


@pytest.mark.torch
@pytest.mark.parametrize("dtype,exponent,size", SCALARS)
def test_torch_extreme_scales_keep_the_derivative(dtype, exponent, size):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        data, expected = _scalar_case(dtype, exponent, size)

        def action(x, rhs):
            return stx.compute(_action(x, rhs, 1), limits=LIMITS)

        tangent, gradient = _torch_derivatives(torch, action, *map(torch.tensor, data))
        _check_scalar(tangent[0], expected, dtype)
        _check_scalar(gradient[0, 0], expected, dtype)


@pytest.mark.torch
@pytest.mark.parametrize("function,n,dtype,size", STATIONARY)
def test_torch_stationary_points_have_zero_derivatives(function, n, dtype, size):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        identity = torch.tensor(np.eye(n, dtype=dtype))
        first = identity[0]
        derivatives = _torch_derivatives(
            torch, _stationary_action(function, n), 0 * identity, first, size * identity, first
        )
        for derivative in derivatives:
            np.testing.assert_array_equal(derivative, 0)
