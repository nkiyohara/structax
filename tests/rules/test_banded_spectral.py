"""Compact band reductions, spectral equations, and selected inverse blocks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax.backends import by_name, use_backend
from structax.backends.banded_spectral import register_banded_spectral
from structax.kernels.banded_spectral import (
    block_cyclic_selected,
    block_cyclic_slogdet,
    block_cyclic_solve,
)
from structax.kernels.declare import describe
from structax.structures.block_banded import block_banded, block_tridiagonal, inverse_blocks

RULES = stx.rules.default_rules

PARALLEL = stx.TargetProfile(
    "parallel", flops_per_second=1e15, bytes_per_second=1e15, depth_seconds=1
)


@pytest.fixture(autouse=True)
def registration():
    for name in ("numpy", "jax"):
        register_banded_spectral(by_name(name), np.dtype)
    with jax.enable_x64():
        yield


@pytest.fixture(params=("numpy", "jax", "torch"))
def backend(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")
        from structax.backends.torch import numpy_dtype

        register_banded_spectral(by_name(name), numpy_dtype)
        convert = torch.as_tensor
    else:
        convert = np.asarray if name == "numpy" else jnp.asarray
    with use_backend(name):
        yield name, convert


def host(value):
    return (
        value.detach().cpu().resolve_conj().numpy()
        if hasattr(value, "detach")
        else np.asarray(value)
    )


def result(query, *, target=None, form=0):
    plan = stx.plan(query, rules=RULES, limits=stx.Limits(form=form, target=target))
    answer = plan(query)
    assert np.all(host(answer.ok)), answer
    return answer.value, plan


def dense_blocks(bands, offsets, shape):
    b = bands[0].shape[-1]
    a = np.zeros((shape[0] * b, shape[1] * b), dtype=np.result_type(*bands))
    for offset, band in zip(offsets, bands, strict=True):
        for t, value in enumerate(band):
            i, j = t + max(-offset, 0), t + max(offset, 0)
            a[i * b : (i + 1) * b, j * b : (j + 1) * b] = value
    return a


def triangle(n, b, complex=True, positive=True):
    rng = np.random.default_rng(132)
    d = rng.normal(size=(n, b, b)) * 0.1 + 4 * np.eye(b)
    lower = rng.normal(size=(n - 1, b, b)) * 0.1
    if complex:
        d = d + 0.1j * rng.normal(size=d.shape)
        lower = lower + 0.1j * rng.normal(size=lower.shape)
    if positive:
        d = (d + d.conj().swapaxes(1, 2)) / 2
        upper = lower.conj().swapaxes(1, 2)
    else:
        upper = lower * 0.4
    return lower, d, upper


@pytest.mark.slow
@pytest.mark.parametrize("n", [1, 2, 5, 8])
@pytest.mark.parametrize("positive", [False, True])
def test_cyclic_kernels(backend, n, positive):
    _, convert = backend
    b = 2
    bands = triangle(n, b, positive=positive)
    a = dense_blocks(bands, (-1, 0, 1), (n, n))
    lower, d, upper = map(convert, bands)
    rhs = np.arange(n * b * 3).reshape(n, b, 3) + 0.2j
    x, valid = block_cyclic_solve(lower, d, upper, convert(rhs), positive=positive)
    assert host(valid)
    np.testing.assert_allclose(
        host(x).reshape(n * b, 3), np.linalg.solve(a, rhs.reshape(n * b, 3)), atol=2e-13
    )
    phase, log, valid = block_cyclic_slogdet(lower, d, upper, positive=positive)
    assert host(valid)
    expected = np.linalg.slogdet(a)
    np.testing.assert_allclose(host(phase), expected[0], atol=1e-13)
    np.testing.assert_allclose(host(log), expected[1], atol=1e-13)
    dd, ll, uu, valid = block_cyclic_selected(lower, d, upper, positive=positive)
    assert host(valid)
    inverse = np.linalg.inv(a)
    for offset, actual in zip((0, -1, 1), (dd, ll, uu), strict=True):
        for t in range(n - abs(offset)):
            i, j = t + max(-offset, 0), t + max(offset, 0)
            np.testing.assert_allclose(
                host(actual)[t], inverse[i * b : (i + 1) * b, j * b : (j + 1) * b], atol=2e-13
            )


def test_cyclic_rejects_bad_pivots_and_false_pd(backend):
    _, convert = backend
    empty = convert(np.zeros((0, 2, 2)))
    for matrix in [np.diag([1.0, 0.0]), np.diag([1.0, -1.0]), np.array([[2.0, 1.0], [0.0, 2.0]])]:
        _, _, valid = block_cyclic_slogdet(empty, convert(matrix[None]), empty, positive=True)
        assert not host(valid)


@pytest.mark.slow
@pytest.mark.parametrize("width", [1, 2, 3])
def test_scalar_reblocking_and_spectrum(backend, width):
    _, convert = backend
    n = 11
    bands = [np.arange(n, dtype=float) * 0.2 + 4]
    offsets = [0]
    for j in range(1, width + 1):
        edge = np.full(n - j, 0.1 + 0.03j * j)
        bands.extend((edge, edge.conj()))
        offsets.extend((-j, j))
    a = block_dense = np.diag(bands[0]).astype(complex)
    for j, band in zip(offsets[1:], bands[1:], strict=True):
        block_dense += np.diag(band, j)
    op = stx.banded(tuple(map(convert, bands)), offsets, stx.positive_definite)
    rhs = convert(np.arange(n, dtype=float))
    x, plan = result(stx.solve(op, rhs), target=PARALLEL)
    np.testing.assert_allclose(host(x), np.linalg.solve(a, host(rhs)), atol=2e-12)
    ld, _ = result(stx.logdet(op), target=PARALLEL)
    np.testing.assert_allclose(host(ld), np.linalg.slogdet(a)[1], atol=2e-12)
    values, _ = result(stx.eigvals(op))
    np.testing.assert_allclose(host(values), np.linalg.eigvalsh(a), atol=2e-12)
    (values, basis), _ = result(stx.eigenpairs(op), form=n * n)
    values, basis = host(values), host(basis)
    np.testing.assert_allclose(basis.conj().T @ basis, np.eye(n), atol=2e-12)
    np.testing.assert_allclose(a @ basis, basis * values, atol=2e-12)


def test_parallel_depth_and_planner_choice():
    with use_backend("numpy"):
        bands = triangle(64, 2, complex=False)
        op = block_tridiagonal(bands[1], bands[0], stx.positive_definite, upper=bands[2])
        query = stx.solve(op, np.ones(128))
        _, parallel = result(query, target=PARALLEL)
        assert "solve_block_cyclic_auto" in {r.name for r in parallel.rules_used}
        _, sequential = result(query)
        assert "block_tridiagonal_cholesky" in {r.name for r in sequential.rules_used}
        _, small = describe("block_cyclic_solve", *bands, np.ones((64, 2, 1)))
        big = tuple(
            np.zeros((2 * x.shape[0] + (1 if i != 1 else 0), 2, 2)) for i, x in enumerate(bands)
        )
        _, large = describe("block_cyclic_solve", *big, np.ones((128, 2, 1)))
        assert float(large.depth) < 1.3 * float(small.depth)


@pytest.mark.parametrize("offset", [-2, -1, 0, 1, 2])
def test_selected_inverse_envelope(backend, offset):
    _, convert = backend
    n, b = 5, 2
    bands = list(triangle(n, b))
    far = np.full((n - 2, b, b), 0.03 + 0.02j)
    bands.extend((far, far.conj().swapaxes(1, 2)))
    offsets = (-1, 0, 1, -2, 2)
    dense = dense_blocks(bands, offsets, (n, n))
    op = block_banded(tuple(map(convert, bands)), offsets, stx.positive_definite)
    blocks, _ = result(inverse_blocks(op, offset))
    inverse = np.linalg.inv(dense)
    for t in range(n - abs(offset)):
        i, j = t + max(-offset, 0), t + max(offset, 0)
        np.testing.assert_allclose(
            host(blocks)[t], inverse[i * b : (i + 1) * b, j * b : (j + 1) * b], atol=3e-13
        )


@pytest.mark.slow
@pytest.mark.parametrize("rho", [-2.0, 0.0, 1.0])
@pytest.mark.parametrize("rank", [1, 2])
def test_deflated_secular(backend, rho, rank):
    _, convert = backend
    n = 7
    rng = np.random.default_rng(75)
    d = np.arange(n, dtype=float)
    d[:3] = 1
    u = rng.normal(size=(n, rank)) + 0.2j * rng.normal(size=(n, rank))
    u[2] = 0
    dense = np.diag(d) + rho * u @ u.conj().T
    update = stx.dense(convert(u))
    for weight in (rho, convert(np.array(rho))) if rho == 0.0 else (rho,):
        op = stx.assume(stx.diag(convert(d)) + weight * (update @ update.H), stx.hermitian)
        values, _ = result(stx.eigvals(op))
        np.testing.assert_allclose(host(values), np.linalg.eigvalsh(dense), atol=3e-12)
        (values, basis), _ = result(stx.eigenpairs(op), form=n * n)
        values, basis = host(values), host(basis)
        np.testing.assert_allclose(basis.conj().T @ basis, np.eye(n), atol=3e-12)
        np.testing.assert_allclose(dense @ basis, basis * values, atol=3e-12)


def test_rectangular_qr_and_rank_failure(backend):
    _, convert = backend
    rng = np.random.default_rng(39)
    m, n, b = 6, 4, 2
    offsets = (-2, -1, 0, 1)
    bands = [rng.normal(size=(min(m - max(-d, 0), n - max(d, 0)), b, b)) for d in offsets]
    dense = dense_blocks(bands, offsets, (m, n))
    rhs = rng.normal(size=(m * b, 2))
    op = block_banded(tuple(map(convert, bands)), offsets, block_shape=(m, n))
    value, plan = result(stx.lstsq(op, convert(rhs)))
    assert "least_squares_banded" in {r.name for r in plan.rules_used}
    np.testing.assert_allclose(host(value), np.linalg.lstsq(dense, rhs, rcond=None)[0], atol=2e-12)
    zero = block_banded((convert(np.zeros((n, b, b))),), (0,), block_shape=(m, n))
    query = stx.lstsq(zero, convert(rhs))
    answer = stx.plan(query, rules=RULES, limits=stx.Limits(form=0))(query)
    assert not np.all(host(answer.ok))


def test_spectral_equation_derivatives_jax():
    with use_backend("jax"):
        d = jnp.arange(6.0) + 2
        edge = jnp.full(5, 0.1 + 0.03j)

        def objective(t):
            a = stx.banded((d, edge * t, edge.conj() * t), (0, -1, 1), stx.hermitian)
            values = stx.compute(stx.eigvals(a), rules=RULES, limits=stx.Limits(form=0)).value
            return jnp.sum(values**2)

        t = jnp.asarray(0.7)
        expected = 4 * t * jnp.sum(jnp.abs(edge) ** 2)
        np.testing.assert_allclose(jax.jit(jax.grad(objective))(t), expected, atol=2e-12)
        np.testing.assert_allclose(
            jax.jit(lambda t: jax.jvp(objective, (t,), (jnp.ones_like(t),))[1])(t),
            expected,
            atol=2e-12,
        )


def test_cyclic_equation_derivatives_jax():
    with use_backend("jax"):
        lower, d, upper = map(jnp.asarray, triangle(5, 2, complex=False))
        rhs = jnp.arange(10.0)

        def objective(t):
            a = block_tridiagonal(d + t * jnp.eye(2), lower, stx.positive_definite, upper=upper)
            return jnp.sum(
                stx.compute(
                    stx.solve(a, rhs), rules=RULES, limits=stx.Limits(form=0, target=PARALLEL)
                ).value
            )

        dense = dense_blocks(tuple(map(np.asarray, (lower, d, upper))), (-1, 0, 1), (5, 5))
        t = 0.2
        inverse = np.linalg.inv(dense + t * np.eye(10))
        expected = -np.ones(10) @ inverse @ inverse @ np.arange(10.0)
        np.testing.assert_allclose(jax.jit(jax.grad(objective))(t), expected, atol=2e-12)


def test_selected_entries_and_inverse_block_derivatives():
    with use_backend("jax"):
        bands = tuple(map(jnp.asarray, triangle(3, 2, complex=False)))
        dense = dense_blocks(tuple(map(np.asarray, bands)), (-1, 0, 1), (3, 3))
        op = block_tridiagonal(bands[1], bands[0], stx.positive_definite, upper=bands[2])
        entries, _ = result(stx.matrix(stx.inv(op)[0:2, 2:4]), target=PARALLEL, form=4)
        np.testing.assert_allclose(host(entries), np.linalg.inv(dense)[:2, 2:4], atol=1e-13)

        def objective(t):
            a = block_tridiagonal(
                bands[1] + t * jnp.eye(2), bands[0], stx.positive_definite, upper=bands[2]
            )
            return jnp.sum(
                stx.compute(inverse_blocks(a, 1), rules=RULES, limits=stx.Limits(form=0)).value
            )

        point = 0.3
        inverse = np.linalg.inv(dense + point * np.eye(6))
        derivative = -inverse @ inverse
        expected = derivative[:2, 2:4].sum() + derivative[2:4, 4:6].sum()
        np.testing.assert_allclose(jax.jit(jax.grad(objective))(point), expected, atol=1e-12)
        np.testing.assert_allclose(
            jax.jit(lambda t: jax.jvp(objective, (t,), (jnp.ones_like(t),))[1])(point),
            expected,
            atol=1e-12,
        )


def test_secular_and_band_spectral_gradients_torch():
    torch = pytest.importorskip("torch")
    from structax.backends.torch import numpy_dtype

    register_banded_spectral(by_name("torch"), numpy_dtype)
    with use_backend("torch"):
        point = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
        d = torch.arange(6, dtype=torch.float64) + 2
        u = torch.tensor(
            np.random.default_rng(17).normal(size=(6, 2)) + 0.1j, dtype=torch.complex128
        )
        update = stx.dense(u)
        a = stx.assume(stx.diag(d) + point * (update @ update.H), stx.hermitian)
        values = stx.compute(stx.eigvals(a), rules=RULES, limits=stx.Limits(form=0)).value
        objective = (values**2).sum()
        objective.backward()
        uu = host(u) @ host(u).conj().T
        expected = 2 * np.trace((np.diag(host(d)) + 0.4 * uu) @ uu).real
        np.testing.assert_allclose(host(point.grad), expected, atol=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_spectral_precision(backend, dtype):
    _, convert = backend
    d = np.arange(5, dtype=np.float64) + 2
    edge = np.full(4, 0.1, dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        edge += 0.03j
    for bands, offsets in [
        ((d.astype(dtype),), (0,)),
        ((d.astype(dtype), edge, edge.conj()), (0, -1, 1)),
    ]:
        a = stx.banded(tuple(map(convert, bands)), offsets, stx.hermitian)
        (values, basis), _ = result(stx.eigenpairs(a), form=25)
        assert host(basis).dtype == dtype
        assert host(values).dtype == np.empty((), dtype=dtype).real.dtype
        np.testing.assert_allclose(host(basis).conj().T @ host(basis), np.eye(5), atol=2e-5)

    update = stx.dense(convert(np.ones((5, 1), dtype=dtype) * 0.2))
    a = stx.assume(stx.diag(convert(d.astype(dtype))) + update @ update.H, stx.hermitian)
    values, _ = result(stx.eigvals(a))
    (paired_values, basis), _ = result(stx.eigenpairs(a), form=25)
    assert host(values).dtype == np.empty((), dtype=dtype).real.dtype
    assert host(basis).dtype == dtype
    np.testing.assert_allclose(host(values), host(paired_values), atol=2e-5)


def test_values_only_limits_and_complex_gradient():
    with use_backend("jax"):
        n = 24
        d = jnp.arange(n, dtype=float) + 2
        edge = jnp.full(n - 1, 0.1 + 0.03j)
        a = stx.banded((d, edge, edge.conj()), (0, -1, 1), stx.hermitian)
        query = stx.eigvals(a)
        plan = stx.plan(query, rules=RULES, limits=stx.Limits(form=0, memory=100 * n))
        assert "eigvals_hermitian_banded" in {rule.name for rule in plan.rules_used}
        assert bool(plan(query).ok)

        def objective(z):
            a = stx.banded((d, z, z.conj()), (0, -1, 1), stx.hermitian)
            return jnp.sum(
                stx.compute(stx.eigvals(a), rules=RULES, limits=stx.Limits(form=0)).value ** 2
            )

        np.testing.assert_allclose(jax.jit(jax.grad(objective))(edge), 4 * edge.conj(), atol=1e-11)


def test_secular_tiny_pole_distances():
    from structax.backends.banded_spectral import _secular_eigh

    d = np.arange(5, dtype=float)
    for tiny in (1e-8, 1e-14, 0.0):
        z = np.array([1.0, tiny, 0.4, 0.2, 0.0])[:, None]
        for rho in (1.0, -1.0):
            w, q = _secular_eigh(d, z, np.array(rho), vectors=True)
            a = np.diag(d) + rho * z @ z.T
            np.testing.assert_allclose(a @ q, q * w, atol=1e-12)
            np.testing.assert_allclose(q.T @ q, np.eye(5), atol=1e-12)


@pytest.mark.parametrize(*representative_cases(("positive", [False, True]), ("n", [1, 2, 5, 8])))
def test_cyclic_kernels_smoke(backend, n, positive):
    test_cyclic_kernels(backend, n, positive)


@pytest.mark.parametrize(*representative_cases(("rank", [1, 2]), ("rho", [-2.0, 0.0, 1.0])))
def test_deflated_secular_smoke(backend, rho, rank):
    test_deflated_secular(backend, rho, rank)


@pytest.mark.parametrize(*representative_cases(("width", [1, 2, 3])))
def test_scalar_reblocking_and_spectrum_smoke(backend, width):
    test_scalar_reblocking_and_spectrum(backend, width)


@pytest.mark.parametrize(
    *representative_cases(("dtype", [np.float32, np.float64, np.complex64, np.complex128]))
)
def test_spectral_precision_smoke(backend, dtype):
    test_spectral_precision(backend, dtype)
