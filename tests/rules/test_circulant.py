"""Circulant rounding, checked scalar composition, and actionable solve diagnostics."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array
from support.cases import representative_cases

import structax as stx
from structax.calculus.structured import circulant_column
from structax.rules.core import infer

PD = stx.positive_definite


def circulant_dense(column):
    return np.column_stack([np.roll(column, i) for i in range(len(column))])


def test_large_float32_circulant_accepts_accumulated_fft_roundoff():
    n = 2**20
    column = np.zeros(n, dtype=np.float32)
    column[:2] = [1, -15 / 16]
    rhs = np.random.default_rng(42).standard_normal(n, dtype=np.float32)
    with stx.use_backend("numpy"):
        query = stx.solve(stx.circulant(column), rhs)
        result = stx.results(query, limits=stx.Limits(max_dense_entries=0))

    assert result.status == stx.Status.OK
    assert result.value.dtype == np.float32
    # Apply I − (15/16) P directly in float64, independently of both FFTs.
    x = result.value.astype(np.float64)
    residual = x - (15 / 16) * np.roll(x, 1) - rhs
    eps = np.finfo(np.float32).eps
    assert np.linalg.norm(residual) < 16 * eps * np.linalg.norm(rhs)
    assert result.diagnostics.backward_error < 16 * eps


@pytest.mark.parametrize("scale", [1e-20, 1.0, 1e20])
def test_rounded_hermitian_circulant_solve(backend, scale):
    convert = backend.array
    n = 9
    rng = np.random.default_rng(0)
    lam = 1 + rng.uniform(0, 1, n)
    lam = (lam + np.roll(lam[::-1], 1)) / 2
    c = np.real(np.fft.ifft(lam)) * scale
    result = stx.results(stx.solve(stx.circulant(convert(c), PD), convert(np.ones(n))))
    assert result.ok
    np.testing.assert_allclose(
        to_host_array(result.value), np.linalg.solve(circulant_dense(c), np.ones(n)), rtol=3e-14
    )


@pytest.mark.parametrize("complex_column", [False, True])
def test_circulant_rejects_genuine_hermitian_violations(backend, complex_column):
    convert = backend.array
    c = np.array([3.0, 0.2, 0.0, 0.2])
    if complex_column:
        c = c.astype(complex)
        c[0] += 1e-3j
    else:
        c[1] += 1e-3
    result = stx.results(stx.solve(stx.circulant(convert(c), PD), convert(np.ones(4))))
    assert result.status == stx.Status.VIOLATED


def test_complex_hermitian_circulant_retains_complex_actions(backend):
    convert = backend.array
    eigenvalues = 1 + np.random.default_rng(4).uniform(size=9)
    column = np.fft.ifft(eigenvalues)
    rhs = np.arange(1.0, 10.0)
    result = stx.results(stx.solve(stx.circulant(convert(column), PD), convert(rhs)))
    assert result.ok and to_host_array(result.value).dtype.kind == "c"
    np.testing.assert_allclose(
        to_host_array(result.value),
        np.linalg.solve(circulant_dense(column), rhs),
        rtol=3e-14,
        atol=3e-14,
    )


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["logdet", "inverse_trace"])
def test_circulant_shift_update_value_and_reverse_derivative(backend, kind):
    name, convert = backend.name, backend.array
    n = 12
    k = np.arange(n)
    c = np.exp(-np.minimum(k, n - k) / 2.0) + (k == 0)
    u = np.random.default_rng(0).standard_normal((n, 3)) / 4
    base = circulant_dense(c) + u @ u.T

    def f(s):
        a = (
            stx.circulant(convert(c), PD)
            + stx.positive_scalar(s) * stx.identity(n)
            + stx.low_rank(convert(u))
        )
        query = stx.logdet(a) if kind == "logdet" else stx.trace(stx.inv(a))
        return stx.compute(query)

    s = convert(0.7)
    inverse = np.linalg.inv(base + 0.7 * np.eye(n))
    expected = (
        np.linalg.slogdet(base + 0.7 * np.eye(n))[1] if kind == "logdet" else np.trace(inverse)
    )
    derivative = np.trace(inverse) if kind == "logdet" else -np.trace(inverse @ inverse)
    np.testing.assert_allclose(to_host_array(f(s)), expected, rtol=3e-14)
    if name == "jax":
        actual = jax.jit(jax.grad(f))(s)
    elif name == "torch":
        s.requires_grad_()
        actual = pytest.importorskip("torch").autograd.grad(f(s), s)[0]
    else:
        # NumPy supplies primal arithmetic; its derivative is checked by differences.
        actual = (f(s + 1e-5) - f(s - 1e-5)) / 2e-5
    np.testing.assert_allclose(
        to_host_array(actual), derivative, rtol=2e-9 if name == "numpy" else 3e-14, atol=3e-14
    )


def sample_base(kind, convert):
    d = np.array([1.3, 1.8])
    t = np.array([[2.0, 0.2], [0.2, 2.0]])
    diagonal = stx.diag(convert(d), PD)
    tridiagonal = stx.toeplitz(convert([2.0, 0.2]), PD, n=2)
    if kind == "diag":
        return stx.diag(convert(np.tile(d, 2)), PD), np.diag(np.tile(d, 2))
    if kind == "circulant":
        c = np.array([2.0, 0.2, 0.1, 0.2])
        return stx.circulant(convert(c), PD), circulant_dense(c)
    if kind == "tridiag":
        matrix = 2 * np.eye(4) + 0.2 * (np.eye(4, k=1) + np.eye(4, k=-1))
        return stx.toeplitz(convert([2.0, 0.2]), PD, n=4), matrix
    if kind == "kron_tt":
        return stx.kron(tridiagonal, tridiagonal), np.kron(t, t)
    if kind == "kron_dd":
        return stx.kron(diagonal, diagonal), np.diag(np.kron(d, d))
    if kind == "kron_sum":
        return stx.kron_sum(tridiagonal, tridiagonal), np.kron(t, np.eye(2)) + np.kron(np.eye(2), t)
    return stx.block_diag(diagonal, tridiagonal), np.block(
        [[np.diag(d), np.zeros((2, 2))], [np.zeros((2, 2)), t]]
    )


SAMPLE_CASES = [
    (kind, composition)
    for kind in ("diag", "circulant", "tridiag", "kron_tt", "kron_dd", "kron_sum", "block_diag")
    for composition in ("weighted_update", "shift_update")
] + [("kron_dd", "scaled")]


@pytest.mark.slow
@pytest.mark.parametrize("kind,composition", SAMPLE_CASES)
def test_positive_samples_exact_covariance_and_derivatives(backend, kind, composition):
    name, convert, key = backend.name, backend.array, backend.key(31)
    base, matrix = sample_base(kind, convert)
    u = np.random.default_rng(2).standard_normal((4, 2)) / 4
    update = stx.low_rank(convert(u))

    def covariance(s):
        weight = stx.positive_scalar(s)
        if composition == "weighted_update":
            return base + weight * update
        if composition == "shift_update":
            return base + weight * stx.identity(4) + update
        return weight * base

    expected = (
        matrix + 0.7 * u @ u.T
        if composition == "weighted_update"
        else matrix + 0.7 * np.eye(4) + u @ u.T
        if composition == "shift_update"
        else 0.7 * matrix
    )
    query = stx.sample(covariance(convert(0.7)), key, num_samples=64)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    if composition != "scaled":
        assert "sample_sum" in plan.explain()
    # Replay the actual sampling program on orthogonal independent noise coordinates.
    # Their output Gram matrix is the exact covariance, without Monte Carlo error.
    position = 0

    def normal(key, *, shape, dtype):
        nonlocal position
        rows, columns = map(int, shape)
        complex_draw = np.dtype(dtype).kind == "c"
        width = rows * (2 if complex_draw else 1)
        assert position + width <= columns
        real = np.eye(columns)[position : position + rows]
        if complex_draw:
            real = (real + 1j * np.eye(columns)[position + rows : position + width]) / np.sqrt(2)
        position += width
        return convert(real.astype(dtype))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plan.backend, "kernels", {**plan.backend.kernels, "normal": normal})
        replay = stx.plan(query, limits=plan.limits)
        assert [i.op for i in replay._program.body] == [i.op for i in plan._program.body]
        output = replay.results(query)
    assert int(to_host_array(output.status)) == stx.Status.OK
    z = to_host_array(output.value)
    np.testing.assert_allclose(z @ z.T, expected, rtol=3e-14, atol=3e-14)

    def f(s):
        return stx.compute(
            stx.sample(covariance(s), key, num_samples=3), limits=stx.Limits(max_dense_entries=0)
        ).sum()

    s = convert(0.7)
    difference = (to_host_array(f(s + 1e-5)) - to_host_array(f(s - 1e-5))) / 2e-5
    if name == "jax":
        derivative = jax.grad(f)(s)
        np.testing.assert_allclose(
            jax.jvp(f, (s,), (convert(1.0),))[1], derivative, rtol=3e-13, atol=3e-13
        )
    elif name == "torch":
        s.requires_grad_()
        derivative = pytest.importorskip("torch").autograd.grad(f(s), s)[0]
    else:
        derivative = (f(s + 2e-5) - f(s - 2e-5)) / 4e-5
    np.testing.assert_allclose(to_host_array(derivative), difference, rtol=2e-8, atol=2e-9)
    for bad in (0.0, -0.1, np.nan, np.inf):
        failed = plan.results(stx.sample(covariance(convert(bad)), key, num_samples=64))
        assert failed.status == stx.Status.VIOLATED
        assert np.isnan(to_host_array(failed.value)).all()


@pytest.mark.slow
@pytest.mark.parametrize("n", [8, 16])
def test_positive_scaled_inverse_uses_kronecker_diagonal(backend, n):
    convert = backend.array
    a = stx.toeplitz(convert([3.0, 0.2]), PD, n=n)
    base = stx.kron(a, a)
    literal = stx.plan(stx.diagonal(stx.inv(2.0 * base)), limits=stx.Limits(max_dense_entries=0))
    query = stx.diagonal(stx.inv(stx.positive_scalar(convert(2.0)) * base))
    promised = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    assert "diagonal_kron" in promised.explain()
    assert "diagonal_by_columns" not in promised.explain()
    # The only extra work is the fixed-size runtime scalar promise check.
    assert promised._program.work.flops.value == literal._program.work.flops.value + 6
    np.testing.assert_allclose(
        to_host_array(promised(query)),
        to_host_array(literal(stx.diagonal(stx.inv(2.0 * base)))),
        rtol=3e-14,
    )
    for bad in (0.0, -1.0, np.nan, np.inf):
        failed = promised.results(stx.diagonal(stx.inv(stx.positive_scalar(convert(bad)) * base)))
        assert failed.status == stx.Status.VIOLATED
        assert np.isnan(to_host_array(failed.value)).all()


@pytest.mark.slow
@pytest.mark.parametrize("offset", [-2, 0, 3])
def test_scaled_inverse_diagonal_offsets_and_derivative(offset):
    a = stx.toeplitz(jnp.array([3.0, 0.2]), PD, n=3)
    base = stx.kron(a, a)
    dense = np.kron(
        3 * np.eye(3) + 0.2 * (np.eye(3, k=1) + np.eye(3, k=-1)),
        3 * np.eye(3) + 0.2 * (np.eye(3, k=1) + np.eye(3, k=-1)),
    )
    expected = np.diagonal(np.linalg.inv(dense), offset=offset).sum()

    def f(s):
        return stx.compute(
            stx.diagonal(stx.inv(stx.positive_scalar(s) * base), offset=offset)
        ).sum()

    np.testing.assert_allclose(f(jnp.asarray(2.0)), expected / 2, rtol=3e-14, atol=1e-15)
    np.testing.assert_allclose(jax.grad(f)(jnp.asarray(2.0)), -expected / 4, rtol=3e-14, atol=1e-15)


def test_unconstrained_array_shift_gets_positive_guidance():
    a = stx.toeplitz(jnp.exp(-jnp.arange(5.0)), PD)
    with pytest.raises(stx.PlanningError) as error:
        stx.plan(
            stx.solve(a + jnp.asarray(0.7) * stx.identity(5), jnp.ones(5), method=stx.methods.CG()),
            limits=stx.Limits(max_dense_entries=0),
        )
    assert any("stx.positive_scalar(s)" in option for option in error.value.options)
    constrained = a + stx.positive_scalar(jnp.asarray(0.7)) * stx.identity(5)
    assert PD in infer(constrained, stx.api.default_rules)
    assert stx.results(
        stx.solve(constrained, jnp.ones(5), method=stx.methods.CG()),
        limits=stx.Limits(max_dense_entries=0),
    ).ok


def test_toeplitz_diagonal_sum_infers_pd_and_suggests_cg_and_circulants():
    a = stx.toeplitz(jnp.exp(-jnp.arange(5.0)), PD) + stx.diag(jnp.arange(1.0, 6.0), PD)
    assert PD in infer(a, stx.api.default_rules)
    with pytest.raises(stx.PlanningError) as error:
        stx.plan(stx.solve(a, jnp.ones(5)), limits=stx.Limits(max_dense_entries=0))
    options = " ".join(error.value.options)
    assert "stx.methods.CG()" in options
    assert (
        "stx.preconditioning.chan_preconditioner" in options
        and "stx.preconditioning.strang_preconditioner" in options
    )
    preconditioner = stx.preconditioning.chan_preconditioner(a.terms[0])
    assert stx.results(
        stx.solve(a, jnp.ones(5), method=stx.methods.CG(preconditioner=preconditioner)),
        limits=stx.Limits(max_dense_entries=0),
    ).ok


@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint", "conjugate"])
def test_public_circulant_column_respects_orientation(orientation):
    column = np.array([4.0, 0.5 + 0.2j, -0.1j])
    matrix = column[(np.arange(3)[:, None] - np.arange(3)) % 3]
    if orientation in ("transpose", "adjoint"):
        matrix = matrix.T
    if orientation in ("conjugate", "adjoint"):
        matrix = matrix.conj()
    operator = stx.operators.Circulant(column, orientation=orientation)
    np.testing.assert_array_equal(circulant_column(operator), matrix[:, 0])


@pytest.mark.parametrize(*representative_cases(("kind", ["logdet", "inverse_trace"])))
def test_circulant_shift_update_value_and_reverse_derivative_smoke(backend, kind):
    test_circulant_shift_update_value_and_reverse_derivative(backend, kind)


@pytest.mark.parametrize(*representative_cases(("kind,composition", SAMPLE_CASES)))
def test_positive_samples_exact_covariance_and_derivatives_smoke(backend, kind, composition):
    test_positive_samples_exact_covariance_and_derivatives(backend, kind, composition)


@pytest.mark.parametrize(*representative_cases(("n", [8, 16])))
def test_positive_scaled_inverse_uses_kronecker_diagonal_smoke(backend, n):
    test_positive_scaled_inverse_uses_kronecker_diagonal(backend, n)


@pytest.mark.parametrize(*representative_cases(("offset", [-2, 0, 3])))
def test_scaled_inverse_diagonal_offsets_and_derivative_smoke(offset):
    test_scaled_inverse_diagonal_offsets_and_derivative(offset)
