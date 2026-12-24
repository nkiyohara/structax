"""Reverse-mode gradients of solve(T, b) and bᴴ T⁻¹ b for a Toeplitz T at extreme scales.

With T of size t, x = T⁻¹ b and the adjoint λ both have the size 1/t, and the gradient by
the stored entries of T, a sum of products of λ and x, has the size 1/t². In float32 at
t = 1e18 that is 1e-36, so the products and the sums that form it can underflow, though
the gradient does not. Each case compares the real and imaginary parts separately with
a complex128 gradient at unit scale, rescaled one factor of t at a time.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx

PD = stx.positive_definite
N = 8
TURNS = {
    "plain": (lambda a: a, lambda m: m),
    "transpose": (lambda a: a.T, lambda m: m.T),
    "adjoint": (lambda a: a.H, lambda m: jnp.conj(m).T),
    "conjugate": (lambda a: a.conj(), lambda m: jnp.conj(m)),
    "factored": (lambda a: stx.factor(a), lambda m: m),
}
EXTREMES = ((1e18, "f4"), (1e-18, "f4"), (1e150, "f8"), (1e-150, "f8"))


def entries(definite, complex_data):
    """The stored column and row of a well conditioned T at unit scale."""
    column, row = np.zeros(N, complex), np.zeros(N, complex)
    column[:3], row[:3] = (2, 0.5, 0.25), (2, -0.375, 0.125)
    if complex_data:
        column[1:3] += (0.3j, -0.2j)
        row[1:3] += (0.25j, 0.1j)
    if definite:
        row = column.conj()
    return column, row


def lags(n):
    return np.arange(n)[:, None] - np.arange(n)


def dense(column, row):
    upper = jnp.conj(column) if row is None else row
    lag = lags(column.shape[0])
    return jnp.where(lag >= 0, column[np.abs(lag)], upper[np.abs(lag)])


def loss(kind, turn, reference):
    """Re Σ conj(w) ⊙ y for y = solve(T, b), or for the quadratic forms y = bᴴ T⁻¹ b."""
    structured, matrix = TURNS[turn]

    def f(column, row, b, w):
        if reference:
            inverse_b = jnp.linalg.solve(matrix(dense(column, row)), b)
        else:
            a = stx.toeplitz(column, PD) if row is None else stx.toeplitz(column, row=row)
            a = structured(a)
        if kind == "solve":
            y = inverse_b if reference else stx.compute(stx.solve(a, b))
        elif reference:
            y = jnp.sum(jnp.conj(b) * inverse_b, axis=0)
        else:
            y = stx.compute(stx.quadratic_form(stx.inv(a), b))
        return jnp.sum(jnp.real(jnp.conj(w) * y))

    return f


def arguments(definite, complex_data, scale, dtype, b, w):
    """The stored arrays at scale t, and the complex128 ones at unit scale."""
    column, row = entries(definite, complex_data)
    stored = np.result_type(dtype, 1j) if complex_data else np.dtype(dtype)

    def at(values, factor=1.0, kind=stored):
        values = values if complex_data else values.real
        return jnp.asarray((values * factor).astype(kind))

    wide = np.complex128 if complex_data else np.float64
    actual = (at(column, scale), None if definite else at(row, scale), at(b), at(w))
    unit = (at(column, 1, wide), None if definite else at(row, 1, wide), at(b, 1, wide))
    return actual, (*unit, at(w, 1, wide))


def compare(actual, expected, scale, dtype, power, hermitian_diagonal=False):
    """Compare a gradient at scale t with t⁻ᵖ times the one at unit scale."""
    actual, expected = np.array(actual, complex), np.array(expected, complex)
    for _ in range(power):
        # Rescale in double precision, one factor at a time.
        actual = actual * scale
    if hermitian_diagonal:
        # The promise makes the diagonal real, so only that part is defined.
        actual[0], expected[0] = actual[0].real, expected[0].real
    finfo = np.finfo(dtype)
    parts = np.stack((actual.real, actual.imag)), np.stack((expected.real, expected.imag))
    # Each part is compared where it is a normal number at scale t.
    size = np.abs(parts[1]) / scale**power
    representable = (size > 4 * float(finfo.tiny)) & (size < float(finfo.max) / 4)
    assert representable.sum() >= 2
    tolerance = 200 * float(finfo.eps) * np.max(np.abs(parts[1][representable]))
    for found, wanted, kept in zip(*parts, representable, strict=True):
        np.testing.assert_allclose(found[kept], wanted[kept], rtol=0, atol=tolerance)


def check(kind, definite, complex_data, scale, dtype, b, w, *, turn="plain", run=None):
    actual, unit = arguments(definite, complex_data, scale, dtype, b, w)
    argnums = (0, 2) if definite else (0, 1, 2)
    differentiate = run or (lambda f, *a: jax.grad(f, argnums=argnums)(*a))
    found = differentiate(loss(kind, turn, False), *actual)
    expected = jax.grad(loss(kind, turn, True), argnums=argnums)(*unit)
    powers = (2, 1) if definite else (2, 2, 1)
    for i, (g, e, p) in enumerate(zip(found, expected, powers, strict=True)):
        compare(g, e, scale, dtype, p, hermitian_diagonal=definite and complex_data and i == 0)


def draws(complex_data, shape, *, seed=0):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=shape)
    return values + 1j * rng.normal(size=shape) if complex_data else values + 0j


@pytest.mark.parametrize("scale,dtype", EXTREMES)
@pytest.mark.parametrize("complex_data", (False, True))
@pytest.mark.parametrize("definite", (True, False))
@pytest.mark.parametrize("kind", ("solve", "quadratic"))
def test_gradients_at_extreme_scales(kind, definite, complex_data, scale, dtype):
    """Issue #129. In float32 at t = 1e18 these were off by 0.05% to 1%, real T as well."""
    b = draws(complex_data, (N,))
    w = draws(complex_data, (N,) if kind == "solve" else (), seed=1)
    check(kind, definite, complex_data, scale, dtype, b, w)


@pytest.mark.parametrize("turn", TURNS)
@pytest.mark.parametrize("definite", (True, False))
@pytest.mark.parametrize("kind", ("solve", "quadratic"))
def test_gradients_of_turned_matrices(kind, definite, turn):
    """The transpose, adjoint and conjugate of a complex T at t = 1e18 in float32."""
    b, w = draws(True, (N, 2)), draws(True, (N, 2) if kind == "solve" else (2,), seed=1)
    check(kind, definite, True, 1e18, "f4", b, w, turn=turn)


# Columns of b and w of very different sizes. Their products have one size, so each column
# adds as much to the gradient. Scaling all columns by one factor would leave the small
# columns of x times the small ones of λ below the range.
MIXED = (
    ("solve", 1e18, "f4", (1e12, 1.0, 1e-12), (1e-12, 1.0, 1e12)),
    ("solve", 1.0, "f4", (1e20, 1.0, 1e-20), (1e-20, 1.0, 1e20)),
    ("solve", 1.0, "f8", (1e155, 1.0, 1e-155), (1e-155, 1.0, 1e155)),
    ("solve", 1e150, "f8", (1e100, 1.0, 1e-100), (1e-100, 1.0, 1e100)),
    ("quadratic", 1e18, "f4", (1e9, 1.0, 1e-9), (1e-18, 1.0, 1e18)),
    ("quadratic", 1.0, "f4", (1e10, 1.0, 1e-10), (1e-20, 1.0, 1e20)),
    ("quadratic", 1e150, "f8", (1e50, 1.0, 1e-50), (1e-100, 1.0, 1e100)),
)


@pytest.mark.parametrize("kind,scale,dtype,sizes,weights", MIXED)
@pytest.mark.parametrize("complex_data", (False, True))
@pytest.mark.parametrize("definite", (True, False))
def test_columns_of_opposite_sizes(definite, complex_data, kind, scale, dtype, sizes, weights):
    b = draws(complex_data, (N, 3)) * np.array(sizes)
    w = draws(complex_data, (N, 3) if kind == "solve" else (3,), seed=1) * np.array(weights)
    check(kind, definite, complex_data, scale, dtype, b, w)


def differentiated(f, argnums, mode, column, row, b, w):
    """The gradient of f eagerly, compiled, or mapped over two copies of b and w, which
    must agree."""
    gradient = jax.grad(f, argnums=argnums)
    if mode == "jit":
        return jax.jit(gradient)(column, row, b, w)
    if mode == "eager":
        return gradient(column, row, b, w)
    copies = (jnp.stack((v, v)) for v in (b, w))
    found = jax.vmap(gradient, in_axes=(None, None, 0, 0))(column, row, *copies)
    for g in found:
        np.testing.assert_array_equal(g[0], g[1])
    return tuple(g[0] for g in found)


def each_lag(kind, definite, scale, dtype, b, w, turn="plain", mode="eager", real=False):
    """The gradients for T = t I, each entry compared with its own size. The order of T is
    the length of b, and its entries, b and w are complex unless `real`.

    With T a multiple of the identity, each lag of the gradient is a short sum without
    cancellation, so an entry that is lost, or scaled by the wrong power, fails on its own.
    The reference is the dense complex128 gradient at the same scale."""
    stored = np.dtype(dtype if real else np.result_type(dtype, 1j))
    column = np.zeros(len(b), stored)
    column[0] = scale
    arrays = [column, None if definite else column.copy(), np.asarray(b), np.asarray(w)]
    actual = [None if a is None else jnp.asarray(a.astype(stored)) for a in arrays]
    wide = [None if a is None else jnp.asarray(np.asarray(a, complex)) for a in actual]
    argnums = (0, 2) if definite else (0, 1, 2)
    found = differentiated(loss(kind, turn, False), argnums, mode, *actual)
    expected = jax.grad(loss(kind, turn, True), argnums=argnums)(*wide)
    finfo = np.finfo(dtype)
    checked = 0
    for i, (g, e) in enumerate(zip(found, expected, strict=True)):
        g, e = np.array(g, complex).ravel(), np.array(e, complex).ravel()
        if real:
            # The gradient by a real entry is the real part of the complex one.
            e = e.real + 0j
        if definite and i == 0:
            # The promise makes the diagonal real, so only that part is defined.
            g[0], e[0] = g[0].real, e[0].real
        for found_part, wanted in ((g.real, e.real), (g.imag, e.imag)):
            # A NaN anywhere is a failure, also where the gradient is zero.
            assert np.all(np.isfinite(found_part[np.isfinite(wanted)]))
            normal = (np.abs(wanted) >= float(finfo.tiny)) & (np.abs(wanted) <= float(finfo.max))
            checked += normal.sum()
            np.testing.assert_allclose(found_part[normal], wanted[normal], rtol=64 * finfo.eps)
    assert checked
    return found


def unit(k, scale=1.0, n=N):
    return scale * np.eye(n)[k]


# A Hermitian T: its solve with T = I is exact. The general solve leaves rounding of eps
# times x in the other entries, which the large column carries to every lag at 2¹⁰⁰ eps.
def test_columns_far_apart_keep_their_own_lags():
    """The columns pair at 2¹⁰⁰ and 2⁻¹⁰⁰, on different lags. A shared scale for both
    would flush the lag that only the small column feeds, though −2⁻¹⁰⁰ is normal."""
    b = np.stack((unit(0, 2.0**50), unit(1, 2.0**-50)), axis=1)
    w = np.stack((unit(0, 2.0**50), unit(0, 2.0**-50)), axis=1)
    each_lag("solve", True, 1.0, "f4", b, w)


def test_quadratic_columns_far_apart_keep_their_own_lags():
    b = np.stack((unit(0, 2.0**50), (unit(0) + unit(1)) * 2.0**-25), axis=1)
    each_lag("quadratic", True, 1.0, "f4", b, np.ones(2))


@pytest.mark.parametrize("definite", (True, False))
@pytest.mark.parametrize("seed", (1e20, 1e25, 1e30, 1e35))
def test_a_zero_column_does_not_set_the_scale(seed, definite):
    """A column of b that is zero adds nothing, whatever its seed. Its seed must not set
    the scale at which the other columns are added."""
    b = np.stack((np.zeros(N), unit(0, 1.5)), axis=1)
    w = np.stack((unit(0, seed), unit(0)), axis=1)
    (column, *_) = each_lag("solve", definite, 1e18, "f4", b, w)
    np.testing.assert_allclose(np.asarray(column)[0].real, -1.5e-36, rtol=1e-6)


@pytest.mark.parametrize(
    "scale,dtype,seed,size",
    ((1e18, "f4", 1e20, 1.0), (1e18, "f4", 1e35, 1.0), (1.0, "f4", 1e35, 1e-18)),
)
@pytest.mark.parametrize("complex_data", (False, True))
@pytest.mark.parametrize("definite", (True, False))
def test_zero_columns_with_large_seeds(definite, complex_data, scale, dtype, seed, size):
    b = draws(complex_data, (N, 2)) * size
    w = draws(complex_data, (N, 2), seed=1) * size
    b[:, 0], w[:, 0] = 0, seed
    check("solve", definite, complex_data, scale, dtype, b, w)


def test_zero_columns_with_large_seeds_in_double_precision():
    b, w = draws(True, (N, 2)), draws(True, (N, 2), seed=1)
    b[:, 0], w[:, 0] = 0, 1e300
    for definite in (True, False):
        check("solve", definite, True, 1e150, "f8", b, w)


@pytest.mark.parametrize("definite", (True, False))
def test_quadratic_weights_near_overflow(definite):
    """A weight near the largest float32 times z at unit scale would overflow, so the weight
    is brought to unit scale by itself first."""
    (column, *_) = each_lag("quadratic", definite, 1e18, "f4", unit(0, 1.5), np.array(3e38))
    np.testing.assert_allclose(np.asarray(column)[0].real, -675, rtol=1e-6)
    b = draws(True, (N, 2))
    w = np.array([1 + 0.5j, -0.8 + 0.6j]) * 2.5e38
    check("quadratic", definite, True, 1e18, "f4", b, w)


@pytest.mark.parametrize("kind", ("solve", "quadratic"))
def test_compiled_and_mapped_gradients(kind):
    """Under jit, and under vmap over matrices at t = 1e18 and t = 1e-18."""
    b, w = draws(True, (N, 2)), draws(True, (N, 2) if kind == "solve" else (2,), seed=1)

    def compiled(f, *a):
        return jax.jit(jax.grad(f, argnums=(0, 1, 2)))(*a)

    check(kind, False, True, 1e18, "f4", b, w, run=compiled)

    actual = []
    for scale in (1e18, 1e-18):
        args, unit = arguments(False, True, scale, "f4", b, w)
        actual.append(args)
    stacked = jax.tree.map(lambda *x: jnp.stack(x), *actual)
    mapped = jax.jit(jax.vmap(jax.grad(loss(kind, "plain", False), argnums=(0, 1, 2))))
    found = mapped(*stacked)
    expected = jax.grad(loss(kind, "plain", True), argnums=(0, 1, 2))(*unit)
    for i, scale in enumerate((1e18, 1e-18)):
        for g, e, p in zip(found, expected, (2, 2, 1), strict=True):
            compare(g[i], e, scale, "f4", p)


@pytest.mark.parametrize("definite", (True, False))
@pytest.mark.parametrize("kind", ("solve", "quadratic"))
def test_zero_columns(kind, definite):
    """A zero column of b, or of w, keeps its scale and adds nothing. A zero w gives zero."""
    b = draws(True, (N, 3)) * np.array([1e3, 0.0, 1e-3])
    w = draws(True, (N, 3) if kind == "solve" else (3,), seed=1)
    w[..., 2] = 0
    check(kind, definite, True, 1e18, "f4", b, w)
    actual, _ = arguments(definite, True, 1e18, "f4", b, w)
    zeros = jnp.zeros_like(actual[3])
    argnums = (0, 2) if definite else (0, 1, 2)
    for g in jax.grad(loss(kind, "plain", False), argnums=argnums)(*actual[:3], zeros):
        assert not np.any(np.asarray(g))


@pytest.mark.parametrize("definite", (True, False))
@pytest.mark.parametrize("kind", ("solve", "quadratic"))
def test_nonfinite_columns_reach_the_gradient(kind, definite):
    """A NaN or infinite column of b with a seed is not hidden by the scaling."""
    for bad in (np.nan, np.inf):
        b = draws(True, (N, 2))
        w = draws(True, (N, 2) if kind == "solve" else (2,), seed=1)
        column, row, b, w = arguments(definite, True, 1e18, "f4", b, w)[0]
        column = jax.grad(loss(kind, "plain", False))(column, row, b.at[3, 1].set(bad), w)
        assert np.all(np.isnan(np.asarray(column)))


@pytest.mark.parametrize("kind", ("solve", "quadratic"))
def test_failed_solves_give_nan_gradients(kind):
    """A singular T fails, and the gradient is NaN, not a gradient at some other scale."""
    zero = jnp.zeros(N, jnp.complex64)
    b = jnp.asarray(draws(True, (N, 2)), jnp.complex64)
    w = jnp.asarray(draws(True, (N, 2) if kind == "solve" else (2,), seed=1), jnp.complex64)
    a = stx.toeplitz(zero, row=zero)
    query = stx.solve(a, b) if kind == "solve" else stx.quadratic_form(stx.inv(a), b)
    assert not stx.results(query).ok
    for g in jax.grad(loss(kind, "plain", False), argnums=(0, 1, 2))(zero, zero, b, w):
        assert np.all(np.isnan(np.asarray(g)))


@pytest.mark.parametrize(
    "structure,scale,dtype",
    (
        ("dense", 1.0, "f4"),
        ("dense", 1e150, "f8"),
        ("circulant", 1.0, "f4"),
        ("circulant", 1e150, "f8"),
    ),
)
def test_other_structures_keep_their_pullback(structure, scale, dtype):
    """Solves with other operators are controls: their pullback is not the Toeplitz one."""
    column, row = entries(False, True)
    if structure == "dense":
        source, build = np.asarray(dense(jnp.asarray(column), jnp.asarray(row))), stx.dense
    else:
        source, build = column, stx.circulant
    index = (np.arange(N)[:, None] - np.arange(N)) % N

    def f(a, b, w, reference=False):
        if reference:
            y = jnp.linalg.solve(a if structure == "dense" else a[index], b)
        else:
            y = stx.compute(stx.solve(build(a), b))
        return jnp.sum(jnp.real(jnp.conj(w) * y))

    stored = np.result_type(dtype, 1j)
    b, w = draws(True, (N, 2)), draws(True, (N, 2), seed=1)
    found = jax.grad(f, argnums=(0, 1))(*(jnp.asarray(v, stored) for v in (source * scale, b, w)))
    unit = (jnp.asarray(v) for v in (source, b, w))
    expected = jax.grad(partial(f, reference=True), argnums=(0, 1))(*unit)
    for g, e, p in zip(found, expected, (2, 1), strict=True):
        compare(g, e, scale, dtype, p)


@pytest.mark.torch
@pytest.mark.parametrize("definite", (True, False))
@pytest.mark.parametrize("kind", ("solve", "quadratic"))
def test_torch_gradients_at_extreme_scales(kind, definite):
    torch = pytest.importorskip("torch")
    scale = 1e18
    column, row = (torch.tensor(v, dtype=torch.complex128) for v in entries(definite, True))
    b = torch.tensor(draws(True, (N, 2)), dtype=torch.complex128)
    w = torch.tensor(draws(True, (N, 2) if kind == "solve" else (2,), seed=1))
    index = torch.tensor(np.abs(lags(N)))
    lower = torch.tensor(lags(N) >= 0)

    def value(column, row, b, w, structured):
        if structured:
            a = stx.toeplitz(column, PD) if definite else stx.toeplitz(column, row=row)
            y = stx.compute(
                stx.solve(a, b) if kind == "solve" else stx.quadratic_form(stx.inv(a), b)
            )
        else:
            upper = column.conj() if definite else row
            x = torch.linalg.solve(torch.where(lower, column[index], upper[index]), b)
            y = x if kind == "solve" else torch.sum(b.conj() * x, dim=0)
        return torch.sum(torch.real(w.conj() * y))

    def gradients(arrays, structured):
        leaves = [a.detach().requires_grad_() for a in arrays]
        column, row, b, w = leaves[0], None if definite else leaves[1], leaves[-2], leaves[-1]
        inputs = (column, b) if definite else (column, row, b)
        return torch.autograd.grad(value(column, row, b, w, structured), inputs)

    with stx.use_backend("torch"):
        sides = (column,) if definite else (column, row)
        stored = [*(s * scale for s in sides), b, w]
        found = gradients([a.to(torch.complex64) for a in stored], True)
    expected = gradients([*sides, b, w], False)
    powers = (2, 1) if definite else (2, 2, 1)
    for i, (g, e, p) in enumerate(zip(found, expected, powers, strict=True)):
        compare(g.numpy(), e.numpy(), scale, "f4", p, hermitian_diagonal=definite and i == 0)


# Cases where a scale chosen for one column, or for the largest entry of a column, would
# lose a lag that is a normal number. Each is (kind, t, dtype, b, w), for T = t I. Entries
# of b and w spread far apart are checked on a Hermitian T only: the general solve leaves
# rounding of eps times the largest entry of x in the others, which is not in the pullback.
B, Q = 2.0, np.array
LAGS = {
    "zero column beside a seed of 2¹²⁷": (
        "solve",
        1.0,
        "f4",
        np.stack((0 * unit(0), unit(0, 1.5 * B**-64)), axis=1),
        np.stack((unit(0, B**127), unit(0, 1.5 * B**-63)), axis=1),
    ),
    "zero column beside a seed of 2¹⁰²³": (
        "solve",
        1.0,
        "f8",
        np.stack((0 * unit(0), unit(0, 1.5 * B**-512)), axis=1),
        np.stack((unit(0, B**1023), unit(0, 1.5 * B**-509)), axis=1),
    ),
    "zero quadratic column beside a weight of 2¹²⁷": (
        "quadratic",
        1.0,
        "f4",
        np.stack((0 * unit(0), unit(0, 1.5 * B**-63)), axis=1),
        Q([B**127, 1.0]),
    ),
    "complex weight past the largest modulus": (
        "quadratic",
        1e18,
        "f4",
        unit(0, 1.5),
        Q(3e38 + 2.5e38j),
    ),
    "one column from 2⁸⁰ to 2⁻⁸⁰": ("solve", 1.0, "f4", unit(0, B**80) + unit(1, B**-80), unit(0)),
    "one quadratic column from 2⁶⁰ to 2⁻¹⁰⁰": (
        "quadratic",
        1.0,
        "f4",
        unit(0, B**60) + unit(1, B**-100),
        Q(1.0),
    ),
    "two columns 63 bits apart": (
        "solve",
        1.0,
        "f4",
        np.stack((unit(0, B**50), (unit(0) + unit(1, B**-90)) * B**20), axis=1),
        np.stack((unit(0, B**50), unit(0, B**17)), axis=1),
    ),
    "three columns at 2¹⁰⁰, 2⁰ and 2⁻¹⁰⁰": (
        "solve",
        1.0,
        "f4",
        np.stack((unit(0, B**50), unit(1), unit(2, B**-50)), axis=1),
        np.stack((unit(0, B**50), unit(0), unit(0, B**-50)), axis=1),
    ),
    "two columns at t = 1e18": (
        "solve",
        1e18,
        "f4",
        np.stack((unit(0, 1.5), unit(1, 3.0)), axis=1),
        np.stack((unit(0), unit(0, 0.5)), axis=1),
    ),
}
SPREAD = {
    "one column from 2⁸⁰ to 2⁻⁸⁰",
    "one quadratic column from 2⁶⁰ to 2⁻¹⁰⁰",
    "two columns 63 bits apart",
    "three columns at 2¹⁰⁰, 2⁰ and 2⁻¹⁰⁰",
}
# The general solve of T⁻ᴴ w with a seed near the largest number fails. Its gradients are
# NaN before this pullback, as on bac9cd91.
SEEDS_NEAR_OVERFLOW = {"zero column beside a seed of 2¹²⁷", "zero column beside a seed of 2¹⁰²³"}
LAG_CASES = [
    (case, definite)
    for case in LAGS
    for definite in (True, False)
    if definite or case not in SPREAD | SEEDS_NEAR_OVERFLOW
]


@pytest.mark.parametrize("turn", ("plain", "factored"))
@pytest.mark.parametrize("case,definite", LAG_CASES)
def test_each_lag_keeps_its_scale(case, definite, turn):
    """No shift of a column, and no scale shared by columns, may lose a lag that the base
    gradient has: zero columns beside large seeds, weights whose modulus overflows, single
    columns with a span of 160 bits, and columns of different sizes."""
    kind, scale, dtype, b, w = LAGS[case]
    each_lag(kind, definite, scale, dtype, b, w, turn=turn)


def test_complex_weight_past_the_largest_modulus_on_a_general_matrix():
    b = draws(True, (N, 2))
    w = np.array([3e38 + 2.5e38j, -2.5e38 + 3e38j])
    check("quadratic", False, True, 1e18, "f4", b, w)


def torch_each_lag(kind, definite, scale, dtype, b, w):
    """`each_lag` by PyTorch autograd, against a dense complex128 reference."""
    torch = pytest.importorskip("torch")
    stored = torch.complex64 if dtype == "f4" else torch.complex128
    lower = torch.tensor(lags(len(b)) >= 0)
    index = torch.tensor(np.abs(lags(len(b))))

    def gradients(dtype, structured):
        column = torch.zeros(len(b), dtype=dtype)
        column[0] = scale
        column.requires_grad_()
        row = None if definite else column
        rhs, seed = (torch.tensor(np.asarray(v), dtype=dtype) for v in (b, w))
        if structured:
            a = stx.toeplitz(column, PD) if definite else stx.toeplitz(column, row=row)
            query = stx.solve(a, rhs) if kind == "solve" else stx.quadratic_form(stx.inv(a), rhs)
            y = stx.compute(query)
        else:
            upper = column.conj() if definite else row
            x = torch.linalg.solve(torch.where(lower, column[index], upper[index]), rhs)
            y = x if kind == "solve" else torch.sum(rhs.conj() * x, dim=0)
        value = torch.sum(torch.real(seed.conj() * y))
        return torch.autograd.grad(value, column)[0].numpy()

    with stx.use_backend("torch"):
        found = gradients(stored, True)
    expected = gradients(torch.complex128, False)
    finfo = np.finfo(dtype)
    if definite:
        found, expected = found.copy(), expected.copy()
        found[0], expected[0] = found[0].real, expected[0].real
    checked = 0
    for part in (np.real, np.imag):
        wanted = part(expected)
        assert np.all(np.isfinite(part(found)[np.isfinite(wanted)]))
        normal = (np.abs(wanted) >= float(finfo.tiny)) & (np.abs(wanted) <= float(finfo.max))
        checked += normal.sum()
        np.testing.assert_allclose(part(found)[normal], wanted[normal], rtol=64 * finfo.eps)
    assert checked


@pytest.mark.torch
@pytest.mark.parametrize("case,definite", LAG_CASES)
def test_torch_each_lag_keeps_its_scale(case, definite):
    kind, scale, dtype, b, w = LAGS[case]
    torch_each_lag(kind, definite, scale, dtype, b, w)


@pytest.mark.torch
def test_torch_far_columns_and_large_weights():
    """The cases above that a shared scale or an unscaled weight lose, by PyTorch autograd."""
    torch = pytest.importorskip("torch")

    def gradient(kind, scale, b, w):
        column = torch.zeros(N, dtype=torch.complex64)
        column[0] = scale
        column.requires_grad_()
        with stx.use_backend("torch"):
            a = stx.toeplitz(column, PD)
            b = torch.tensor(b, dtype=torch.complex64)
            y = stx.compute(
                stx.solve(a, b) if kind == "solve" else stx.quadratic_form(stx.inv(a), b)
            )
            value = torch.sum(torch.real(torch.tensor(w, dtype=torch.complex64).conj() * y))
            return torch.autograd.grad(value, column)[0].numpy()

    b = np.stack((unit(0, 2.0**50), unit(1, 2.0**-50)), axis=1)
    w = np.stack((unit(0, 2.0**50), unit(0, 2.0**-50)), axis=1)
    found = gradient("solve", 1.0, b, w)
    np.testing.assert_allclose(found[:2].real, [-(2.0**100), -(2.0**-100)], rtol=1e-6)
    found = gradient("quadratic", 1e18, unit(0, 1.5), np.array(3e38))
    np.testing.assert_allclose(found[0].real, -675, rtol=1e-6)


# A factor whose largest part is near the ceiling may have small parts near the bottom of
# the range. Lowering it by its top alone flushes them, and the lags that only they feed,
# though those are normal numbers. Each is (kind, t, b, w) for T = t I in float32, of the
# order of b, with T Hermitian: the entries spread over the whole range. A T of order 16
# acts by circulant embedding, whose transforms grow more than a stencil does, so the
# growth is larger there, and a gradient near the largest number must not overflow on the
# way. Its transforms mix the lags, so they cannot keep lags 2¹⁰⁰ apart in general; with
# one entry in each of b and w they are exact, and so must be their pullback. None of
# these products overflows as it is, so no part that is a normal number may be flushed,
# also where ‖λ‖₁ ‖x‖₁ passes the largest number though no sum of the pullback does.
ROOM = {
    "a zero column beside a lag at 2⁻⁷⁰": (
        "solve",
        1.0,
        np.stack((unit(0, B**57, 4) + unit(1, B**-126, 4), np.zeros(4)), axis=1),
        np.stack((unit(0, B**56, 4), np.zeros(4)), axis=1),
    ),
    "a quadratic lag at 2⁻⁶³": (
        "quadratic",
        1.0,
        unit(0, B**60, 4) + unit(1, B**-124, 4),
        Q(1.0),
    ),
    "a lag at 2⁻⁶² for t = 1e18": (
        "solve",
        1e18,
        1e18 * (unit(0, B**62, 4) + unit(1, B**-122, 4)),
        1e18 * unit(0, B**60, 4),
    ),
    "a lag at (1 + 2⁻¹¹) 2⁻⁶⁴": (
        "solve",
        1.0,
        unit(0, B**64, 4) + unit(1, (1 + B**-11) * B**-126, 4),
        unit(0, B**62, 4),
    ),
    "a lag at 2⁻⁶² beside one at 2¹²⁶ for t = 1e18": (
        "solve",
        1e18,
        1e18 * (unit(0, B**63, 4) + unit(1, B**-125, 4)),
        1e18 * (unit(0, B**63, 4) + unit(2, B**-125, 4)),
    ),
    "a quadratic lag at 2⁻⁶³ beside one at 2¹²⁴": (
        "quadratic",
        1.0,
        unit(0, B**62, 4) + unit(1, B**-126, 4),
        Q(1.0),
    ),
    **{
        f"an imaginary lag at 2⁻⁵¹ through a circulant embedding of order {n}": (
            "solve",
            1.0,
            unit(n // 2, B**62 + 1j * B**-114, n),
            unit(0, B**62 - 1j * B**-114, n),
        )
        for n in (16, 32, 64, 128, 256)
    },
    **{
        f"lags at 2⁻⁶² beside a 1-norm bound past the largest number for t = {t:g}": (
            "solve",
            t,
            t * (B**63 * (unit(0, 1, 4) + unit(1, 1, 4)) + unit(3, B**-126, 4)),
            t * (B**63 * (unit(0, 1, 4) + unit(1, 1, 4)) + unit(3, B**-126, 4)),
        )
        for t in (1.0, 1e18)
    },
    "quadratic lags at 2⁻⁶² beside a 1-norm bound past the largest number": (
        "quadratic",
        1.0,
        B**63 * (unit(0, 1, 4) + unit(1, 1, 4)) + unit(3, B**-126, 4),
        Q(1.0),
    ),
    "an imaginary lag at 2⁻⁵⁵ beside a 1-norm bound past the largest number": (
        "solve",
        1.0,
        unit(16, (2 - B**-17) * B**63 + 1j * B**-120, 32),
        unit(0, (2 - B**-17) * B**63 - 1j * B**-120, 32),
    ),
    **{
        f"products at the least normal number for t = {t:g}": (
            "solve",
            t,
            t * np.array([B**-63, B**63, B**63, B**-63]),
            t * np.array([B**-63, B**63, B**63, B**-63]),
        )
        for t in (1.0, 1e18)
    },
    "quadratic products at the least normal number": (
        "quadratic",
        1.0,
        np.array([B**-63, B**63, B**63, B**-63]),
        Q(1.0),
    ),
    "a lag near the largest number by stencil": (
        "solve",
        1.0,
        unit(0, 1.5 * B**63, 4),
        unit(0, 1.25 * B**63, 4),
    ),
    "a lag near the largest number through a circulant embedding": (
        "solve",
        1.0,
        unit(0, 1.5 * B**63, 16),
        unit(0, 1.25 * B**63, 16),
    ),
}


@pytest.mark.parametrize("mode", ("eager", "jit", "vmap"))
@pytest.mark.parametrize("turn", ("plain", "factored"))
@pytest.mark.parametrize("case", ROOM)
def test_lags_at_the_bottom_of_the_range_keep_their_scale(case, turn, mode):
    """The excess over the ceiling comes from the factor with room below its smallest part,
    and a zero column does not lower the ceiling."""
    kind, scale, b, w = ROOM[case]
    each_lag(kind, True, scale, "f4", b, w, turn=turn, mode=mode)


# Parts at the least normal number, which a circulant embedding divides by its order. XLA
# flushes the quotient to zero, on bac9cd91 as well; PyTorch keeps it as a subnormal number,
# so no shift may lower such a part.
SUBNORMAL_QUOTIENTS = {
    "an imaginary lag at (1 + 2⁻¹²) 2⁻⁶³ through a circulant embedding": (
        "solve",
        1.0,
        unit(16, B**62 + 1j * (1 + B**-12) * B**-126, 32),
        unit(0, B**62 - 1j * (1 + B**-12) * B**-126, 32),
    ),
}


# The reverse transform of PyTorch overflows to NaN for this product as it is, on bac9cd91
# as well. Lowering it past its room would flush the imaginary lag in JAX, which keeps it.
TORCH_TRANSFORM_OVERFLOW = {
    "an imaginary lag at 2⁻⁵⁵ beside a 1-norm bound past the largest number",
}


@pytest.mark.torch
@pytest.mark.parametrize(
    "case", [c for c in {**ROOM, **SUBNORMAL_QUOTIENTS} if c not in TORCH_TRANSFORM_OVERFLOW]
)
def test_torch_lags_at_the_bottom_of_the_range_keep_their_scale(case):
    kind, scale, b, w = {**ROOM, **SUBNORMAL_QUOTIENTS}[case]
    torch_each_lag(kind, True, scale, "f4", b, w)


@pytest.mark.parametrize("definite", (True, False))
@pytest.mark.parametrize("n", (16, 32))
def test_dense_columns_past_the_largest_number_are_lowered(n, definite):
    """At t = 1e-18, x and λ of ones have 1-norms whose product passes the largest number
    in float32 through a circulant embedding, though the gradient, about 2n 10³⁶, does not."""
    each_lag("solve", definite, 1e-18, "f4", np.ones(n), np.ones(n))


@pytest.mark.torch
@pytest.mark.parametrize("n", (16, 32))
def test_torch_dense_columns_past_the_largest_number_are_lowered(n):
    torch_each_lag("solve", True, 1e-18, "f4", np.ones(n), np.ones(n))


# Each part of [2⁻ᵉ, 2ᵉ, 2ᵉ, 2⁻ᵉ] has room, but the product of its smallest parts is the least
# normal number, 2⁻¹²⁶ in float32 and 2⁻¹⁰²² in float64, and feeds the lag of order 3.
PRODUCTS = {
    "solve at t = 1": ("solve", 1.0),
    "solve at t = 1e18": ("solve", 1e18),
    "quadratic": ("quadratic", 1.0),
}


@pytest.mark.parametrize("mode", ("eager", "jit", "vmap"))
@pytest.mark.parametrize("turn", ("plain", "factored"))
@pytest.mark.parametrize("dtype,real", (("f4", True), ("f8", False), ("f8", True)))
@pytest.mark.parametrize("case", PRODUCTS)
def test_products_at_the_least_normal_number(case, dtype, real, turn, mode):
    """With complex float32 in `ROOM`. The pair is not lowered past the room of that
    product, though the 1-norm bound of the pair passes the largest number."""
    kind, scale = PRODUCTS[case]
    e = 63 if dtype == "f4" else 511
    u = np.array([B**-e, B**e, B**e, B**-e])
    b, w = (scale * u, scale * u) if kind == "solve" else (u, Q(1.0))
    each_lag(kind, True, scale, dtype, b, w, turn=turn, mode=mode, real=real)


@pytest.mark.torch
@pytest.mark.parametrize("case", PRODUCTS)
def test_torch_products_at_the_least_normal_number_in_double_precision(case):
    kind, scale = PRODUCTS[case]
    u = np.array([B**-511, B**511, B**511, B**-511])
    b, w = (scale * u, scale * u) if kind == "solve" else (u, Q(1.0))
    torch_each_lag(kind, True, scale, "f8", b, w)


def cancelling(kind, scale, dtype):
    """b and w for a lag a² − 1.25 a² at the least normal number, beside products at 2²ᴬ
    whose 1-norm bound passes the largest number."""
    e = 63 if dtype == "f4" else 511
    a, big = B ** (1 - e), B**e
    if kind == "solve":
        return scale * np.array([a, big, big, a]), scale * np.array([a, big, big, -1.25 * a])
    return np.array([a, a, big, big, -a, 1.25 * a]), Q(1.0)


CANCELLATIONS = {
    "solve at t = 1": ("solve", 1.0),
    "solve at t = 1e18": ("solve", 1e18),
    "quadratic": ("quadratic", 1.0),
}


@pytest.mark.parametrize("mode", ("eager", "jit", "vmap"))
@pytest.mark.parametrize("turn", ("plain", "factored"))
@pytest.mark.parametrize("dtype,real", [(d, r) for d in ("f4", "f8") for r in (False, True)])
@pytest.mark.parametrize("case", CANCELLATIONS)
def test_partial_cancellations_by_stencil_keep_their_scale(case, dtype, real, turn, mode):
    """A stencil adds the products of a lag at the scale of its factors, so lowering either
    factor below its own scale flushes a lag that cancels in part, though it is normal."""
    kind, scale = CANCELLATIONS[case]
    b, w = cancelling(kind, scale, dtype)
    each_lag(kind, True, scale, dtype, b, w, turn=turn, mode=mode, real=real)


@pytest.mark.torch
@pytest.mark.parametrize("dtype", ("f4", "f8"))
@pytest.mark.parametrize("case", CANCELLATIONS)
def test_torch_partial_cancellations_by_stencil_keep_their_scale(case, dtype):
    kind, scale = CANCELLATIONS[case]
    b, w = cancelling(kind, scale, dtype)
    torch_each_lag(kind, True, scale, dtype, b, w)


# bᴴ T⁻¹ b / 1024 for T = t I and b = 32 e₀, with t small enough that x b̄ / t, about 2¹²⁹ in
# float32 at t = 1e-18, overflows unless the weight 2⁻¹⁰ is applied first. The pullback
# raises the weight to 2⁰ before it multiplies z; the pair must then be lowered back.
RAISED_WEIGHTS = {
    "by stencil": (4, 32.0),
    "through a circulant embedding": (32, 32 + 1j * B**-120),
}


@pytest.mark.parametrize("mode", ("eager", "jit", "vmap"))
@pytest.mark.parametrize("turn", ("plain", "factored"))
@pytest.mark.parametrize("dtype,real", [(d, r) for d in ("f4", "f8") for r in (False, True)])
def test_a_raised_weight_is_lowered_back_by_stencil(dtype, real, turn, mode):
    n, entry = RAISED_WEIGHTS["by stencil"]
    scale = 1e-18 if dtype == "f4" else B**-510
    b, w = unit(0, entry, n), Q(1 / 1024)
    each_lag("quadratic", True, scale, dtype, b, w, turn=turn, mode=mode, real=real)


@pytest.mark.parametrize("mode", ("eager", "jit", "vmap"))
@pytest.mark.parametrize("turn", ("plain", "factored"))
def test_a_raised_weight_is_lowered_back_through_a_circulant_embedding(turn, mode):
    n, entry = RAISED_WEIGHTS["through a circulant embedding"]
    each_lag("quadratic", True, 1e-18, "f4", unit(0, entry, n), Q(1 / 1024), turn=turn, mode=mode)


@pytest.mark.torch
@pytest.mark.parametrize(
    "case,dtype",
    [("by stencil", "f4"), ("by stencil", "f8"), ("through a circulant embedding", "f4")],
)
def test_torch_a_raised_weight_is_lowered_back(case, dtype):
    n, entry = RAISED_WEIGHTS[case]
    scale = 1e-18 if dtype == "f4" else B**-510
    torch_each_lag("quadratic", True, scale, dtype, unit(0, entry, n), Q(1 / 1024))
