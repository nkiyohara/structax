"""Compact band reductions, spectral equations, and selected inverse blocks."""

from importlib.util import find_spec
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array
from support.cases import representative_cases

import structax as stx
from structax.backends import by_name, use_backend
from structax.families.block_banded import block_banded, block_tridiagonal, inverse_blocks
from structax.kernels import describe
from structax.kernels.banded_spectral import (
    block_cyclic_selected,
    block_cyclic_slogdet,
    block_cyclic_solve,
    hermitian_banded_eigh,
    secular_eigh,
)

RULES = stx.api.default_rules

PARALLEL = stx.api.HardwareProfile(
    "parallel", flops_per_second=1e15, bytes_per_second=1e15, depth_seconds=1
)


def result(query, *, target=None, form=0):
    plan = stx.plan(
        query, rules=RULES, limits=stx.Limits(max_dense_entries=form, cost_model=target)
    )
    answer = plan.results(query)
    assert np.all(to_host_array(answer.ok)), answer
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
    convert = backend.array
    b = 2
    bands = triangle(n, b, positive=positive)
    a = dense_blocks(bands, (-1, 0, 1), (n, n))
    lower, d, upper = map(convert, bands)
    rhs = np.arange(n * b * 3).reshape(n, b, 3) + 0.2j
    x, valid = block_cyclic_solve(lower, d, upper, convert(rhs), positive=positive)
    assert to_host_array(valid)
    np.testing.assert_allclose(
        to_host_array(x).reshape(n * b, 3), np.linalg.solve(a, rhs.reshape(n * b, 3)), atol=2e-13
    )
    phase, log, valid = block_cyclic_slogdet(lower, d, upper, positive=positive)
    assert to_host_array(valid)
    expected = np.linalg.slogdet(a)
    np.testing.assert_allclose(to_host_array(phase), expected[0], atol=1e-13)
    np.testing.assert_allclose(to_host_array(log), expected[1], atol=1e-13)
    dd, ll, uu, valid = block_cyclic_selected(lower, d, upper, positive=positive)
    assert to_host_array(valid)
    inverse = np.linalg.inv(a)
    for offset, actual in zip((0, -1, 1), (dd, ll, uu), strict=True):
        for t in range(n - abs(offset)):
            i, j = t + max(-offset, 0), t + max(offset, 0)
            np.testing.assert_allclose(
                to_host_array(actual)[t],
                inverse[i * b : (i + 1) * b, j * b : (j + 1) * b],
                atol=2e-13,
            )


def test_cyclic_rejects_bad_pivots_and_false_pd(backend):
    convert = backend.array
    empty = convert(np.zeros((0, 2, 2)))
    for matrix in [np.diag([1.0, 0.0]), np.diag([1.0, -1.0]), np.array([[2.0, 1.0], [0.0, 2.0]])]:
        _, _, valid = block_cyclic_slogdet(empty, convert(matrix[None]), empty, positive=True)
        assert not to_host_array(valid)


@pytest.mark.slow
@pytest.mark.parametrize("width", [1, 2, 3])
def test_scalar_reblocking_and_spectrum(backend, width):
    convert = backend.array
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
    np.testing.assert_allclose(to_host_array(x), np.linalg.solve(a, to_host_array(rhs)), atol=2e-12)
    ld, _ = result(stx.logdet(op), target=PARALLEL)
    np.testing.assert_allclose(to_host_array(ld), np.linalg.slogdet(a)[1], atol=2e-12)
    values, _ = result(stx.eigvals(op))
    np.testing.assert_allclose(to_host_array(values), np.linalg.eigvalsh(a), atol=2e-12)
    (values, basis), _ = result(stx.eigenpairs(op), form=n * n)
    values, basis = to_host_array(values), to_host_array(basis)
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
    convert = backend.array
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
            to_host_array(blocks)[t], inverse[i * b : (i + 1) * b, j * b : (j + 1) * b], atol=3e-13
        )


@pytest.mark.slow
@pytest.mark.parametrize("rho", [-2.0, 0.0, 1.0])
@pytest.mark.parametrize("rank", [1, 2])
def test_deflated_secular(backend, rho, rank):
    convert = backend.array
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
        np.testing.assert_allclose(to_host_array(values), np.linalg.eigvalsh(dense), atol=3e-12)
        (values, basis), _ = result(stx.eigenpairs(op), form=n * n)
        values, basis = to_host_array(values), to_host_array(basis)
        np.testing.assert_allclose(basis.conj().T @ basis, np.eye(n), atol=3e-12)
        np.testing.assert_allclose(dense @ basis, basis * values, atol=3e-12)


def test_rectangular_qr_and_rank_failure(backend):
    convert = backend.array
    rng = np.random.default_rng(39)
    m, n, b = 6, 4, 2
    offsets = (-2, -1, 0, 1)
    bands = [rng.normal(size=(min(m - max(-d, 0), n - max(d, 0)), b, b)) for d in offsets]
    dense = dense_blocks(bands, offsets, (m, n))
    rhs = rng.normal(size=(m * b, 2))
    op = block_banded(tuple(map(convert, bands)), offsets, block_shape=(m, n))
    value, plan = result(stx.lstsq(op, convert(rhs)))
    assert "least_squares_banded" in {r.name for r in plan.rules_used}
    np.testing.assert_allclose(
        to_host_array(value), np.linalg.lstsq(dense, rhs, rcond=None)[0], atol=2e-12
    )
    zero = block_banded((convert(np.zeros((n, b, b))),), (0,), block_shape=(m, n))
    query = stx.lstsq(zero, convert(rhs))
    answer = stx.plan(query, rules=RULES, limits=stx.Limits(max_dense_entries=0)).results(query)
    assert not np.all(to_host_array(answer.ok))


def test_spectral_equation_derivatives_jax():
    with use_backend("jax"):
        d = jnp.arange(6.0) + 2
        edge = jnp.full(5, 0.1 + 0.03j)

        def objective(t):
            a = stx.banded((d, edge * t, edge.conj() * t), (0, -1, 1), stx.hermitian)
            values = stx.compute(
                stx.eigvals(a), rules=RULES, limits=stx.Limits(max_dense_entries=0)
            )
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
                    stx.solve(a, rhs),
                    rules=RULES,
                    limits=stx.Limits(max_dense_entries=0, cost_model=PARALLEL),
                )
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
        entries, _ = result(
            stx.linalg.dense_entries(stx.inv(op)[0:2, 2:4]), target=PARALLEL, form=4
        )
        np.testing.assert_allclose(
            to_host_array(entries), np.linalg.inv(dense)[:2, 2:4], atol=1e-13
        )

        def objective(t):
            a = block_tridiagonal(
                bands[1] + t * jnp.eye(2), bands[0], stx.positive_definite, upper=bands[2]
            )
            return jnp.sum(
                stx.compute(
                    inverse_blocks(a, 1), rules=RULES, limits=stx.Limits(max_dense_entries=0)
                )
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


@pytest.mark.torch
def test_secular_and_band_spectral_gradients_torch():
    torch = pytest.importorskip("torch")
    with use_backend("torch"):
        point = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
        d = torch.arange(6, dtype=torch.float64) + 2
        u = torch.tensor(
            np.random.default_rng(17).normal(size=(6, 2)) + 0.1j, dtype=torch.complex128
        )
        update = stx.dense(u)
        a = stx.assume(stx.diag(d) + point * (update @ update.H), stx.hermitian)
        values = stx.compute(stx.eigvals(a), rules=RULES, limits=stx.Limits(max_dense_entries=0))
        objective = (values**2).sum()
        objective.backward()
        uu = to_host_array(u) @ to_host_array(u).conj().T
        expected = 2 * np.trace((np.diag(to_host_array(d)) + 0.4 * uu) @ uu).real
        np.testing.assert_allclose(to_host_array(point.grad), expected, atol=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_spectral_precision(backend, dtype):
    convert = backend.array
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
        assert to_host_array(basis).dtype == dtype
        assert to_host_array(values).dtype == np.empty((), dtype=dtype).real.dtype
        np.testing.assert_allclose(
            to_host_array(basis).conj().T @ to_host_array(basis), np.eye(5), atol=2e-5
        )

    update = stx.dense(convert(np.ones((5, 1), dtype=dtype) * 0.2))
    a = stx.assume(stx.diag(convert(d.astype(dtype))) + update @ update.H, stx.hermitian)
    values, _ = result(stx.eigvals(a))
    (paired_values, basis), _ = result(stx.eigenpairs(a), form=25)
    assert to_host_array(values).dtype == np.empty((), dtype=dtype).real.dtype
    assert to_host_array(basis).dtype == dtype
    np.testing.assert_allclose(to_host_array(values), to_host_array(paired_values), atol=2e-5)


def test_values_only_limits_and_complex_gradient():
    with use_backend("jax"):
        n = 24
        d = jnp.arange(n, dtype=float) + 2
        edge = jnp.full(n - 1, 0.1 + 0.03j)
        a = stx.banded((d, edge, edge.conj()), (0, -1, 1), stx.hermitian)
        query = stx.eigvals(a)
        plan = stx.plan(
            query, rules=RULES, limits=stx.Limits(max_dense_entries=0, max_stored_entries=100 * n)
        )
        assert "eigvals_hermitian_banded" in {rule.name for rule in plan.rules_used}
        assert bool(plan.results(query).ok)

        def objective(z):
            a = stx.banded((d, z, z.conj()), (0, -1, 1), stx.hermitian)
            return jnp.sum(
                stx.compute(stx.eigvals(a), rules=RULES, limits=stx.Limits(max_dense_entries=0))
                ** 2
            )

        np.testing.assert_allclose(jax.jit(jax.grad(objective))(edge), 4 * edge.conj(), atol=1e-11)


def test_secular_tiny_pole_distances():
    d = np.arange(5, dtype=float)
    with use_backend("numpy"):
        for tiny in (1e-8, 1e-14, 0.0):
            z = np.array([1.0, tiny, 0.4, 0.2, 0.0])[:, None]
            for rho in (1.0, -1.0):
                w, q = secular_eigh(d, z, np.array(rho), vectors=True)
                a = np.diag(d) + rho * z @ z.T
                np.testing.assert_allclose(a @ q, q * w, atol=1e-12)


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


def lower_band(n, width, dtype, *, seed=7, blocks=1):
    """Lower band storage ab[i, j] = A[j + i, j] and its dense Hermitian matrix.

    Several blocks repeat one decoupled band, so every eigenvalue is repeated.
    """
    rng = np.random.default_rng(seed)
    size = n // blocks
    ab = np.zeros((width + 1, size), dtype=dtype)
    ab[0] = rng.normal(size=size) + 3
    for offset in range(1, width + 1):
        edge = rng.normal(size=size - offset)
        if np.issubdtype(dtype, np.complexfloating):
            edge = edge + 1j * rng.normal(size=size - offset)
        ab[offset, : size - offset] = 0.4 * edge
    ab = np.tile(ab, (1, blocks))
    dense = np.zeros((n, n), dtype=dtype)
    for offset in range(width + 1):
        band = ab[offset, : n - offset]
        dense += np.diag(band, -offset)
        if offset:
            dense += np.diag(band.conj(), offset)
    return ab, dense


@pytest.mark.parametrize("width", [1, 2, 3])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128, np.complex64])
def test_band_eigh_kernel_matches_dense_spectrum(backend, width, dtype):
    n = 13
    ab, dense = lower_band(n, width, dtype)
    atol = 2e-4 if dtype == np.complex64 else 5e-12
    values = to_host_array(hermitian_banded_eigh(backend.array(ab), vectors=False))
    assert values.dtype == np.empty((), dtype=dtype).real.dtype
    np.testing.assert_allclose(values, np.linalg.eigvalsh(dense), atol=atol)
    paired, basis = map(to_host_array, hermitian_banded_eigh(backend.array(ab), vectors=True))
    assert basis.dtype == dtype
    np.testing.assert_allclose(paired, values, atol=atol)
    np.testing.assert_allclose(basis.conj().T @ basis, np.eye(n), atol=atol)
    np.testing.assert_allclose(dense @ basis, basis * paired, atol=atol)


def test_band_eigh_kernel_resolves_repeated_eigenvalues(backend):
    n = 12
    ab, dense = lower_band(n, 2, np.complex128, blocks=3)
    values, basis = map(to_host_array, hermitian_banded_eigh(backend.array(ab), vectors=True))
    np.testing.assert_allclose(values, np.linalg.eigvalsh(dense), atol=5e-12)
    np.testing.assert_allclose(basis.conj().T @ basis, np.eye(n), atol=5e-12)
    np.testing.assert_allclose(dense @ basis, basis * values, atol=5e-12)


def test_band_eigh_kernel_reports_nonfinite_bands(backend):
    ab, _ = lower_band(6, 2, np.float64)
    ab[1, 2] = np.inf
    values, basis = map(to_host_array, hermitian_banded_eigh(backend.array(ab), vectors=True))
    assert np.isnan(values).all() and np.isnan(basis).all()


@pytest.mark.torch
def test_band_kernels_sit_below_rules_on_every_backend():
    assert find_spec("structax.rules.banded_spectral_algorithms") is None
    from structax.families.block_banded import algorithms

    assert "rules.banded_spectral" not in Path(algorithms.__file__).read_text()
    for name in ("numpy", "jax", "torch"):
        if name == "torch":
            pytest.importorskip("torch")
        assert "hermitian_banded_eigh" in by_name(name).kernels


@pytest.mark.torch
def test_torch_band_eigh_is_native_and_compiles_fullgraph(monkeypatch):
    torch = pytest.importorskip("torch")
    from scipy import linalg

    def host(*args, **kwargs):
        raise AssertionError("the PyTorch band eigensolver left the tensor graph")

    n = 8
    ab, dense = lower_band(n, 2, np.complex128)
    offsets = (0, -1, 1, -2, 2)
    bands = (ab[0], ab[1, : n - 1], ab[1, : n - 1].conj(), ab[2, : n - 2], ab[2, : n - 2].conj())
    expected = np.linalg.eigvalsh(dense)
    with use_backend("torch"):
        operator = stx.banded(tuple(map(torch.from_numpy, bands)), offsets, stx.hermitian)
        query = stx.eigvals(operator)
        plan = stx.plan(query)
        assert "eigvals_hermitian_banded" in {rule.name for rule in plan.rules_used}
        monkeypatch.setattr(torch.Tensor, "numpy", host)
        monkeypatch.setattr(linalg, "eig_banded", host)
        monkeypatch.setattr(linalg, "eigh_tridiagonal", host)
        eager = plan(query)
        compiled = plan.compile(fullgraph=True)(query)
        monkeypatch.undo()
        np.testing.assert_allclose(to_host_array(eager), expected, atol=5e-12)
        np.testing.assert_allclose(to_host_array(compiled), expected, atol=5e-12)


@pytest.mark.torch
def test_torch_band_eigh_batches_under_vmap():
    torch = pytest.importorskip("torch")
    from structax.backends.torch_banded import hermitian_banded_eigh as native

    stacks = [lower_band(9, 2, np.float64, seed=seed) for seed in (1, 2, 3)]
    ab = torch.from_numpy(np.stack([band for band, _ in stacks]))
    values = torch.func.vmap(native)(ab)
    for row, (_, dense) in zip(values, stacks, strict=True):
        np.testing.assert_allclose(to_host_array(row), np.linalg.eigvalsh(dense), atol=5e-12)


def secular_case(n, rank, *, seed=3):
    rng = np.random.default_rng(seed)
    d = np.sort(rng.normal(size=n))
    d[1] = d[0]
    u = rng.normal(size=(n, rank)) + 0.3j * rng.normal(size=(n, rank))
    return d, u


def test_secular_program_stays_compact_at_scale():
    n, rank = 128, 2
    d, u = secular_case(n, rank)
    with use_backend("jax"):

        def spectrum(d, u, rho):
            return secular_eigh(d, u, rho, vectors=False)

        arrays = jnp.asarray(d), jnp.asarray(u), jnp.asarray(0.7)
        lowered = jax.jit(spectrum).lower(*arrays).as_text()
        # Python loops over the roots and the columns once emitted 31,297 lines.
        assert len(lowered.splitlines()) < 2000
        np.testing.assert_allclose(
            jax.jit(spectrum)(*arrays),
            np.linalg.eigvalsh(np.diag(d) + 0.7 * u @ u.conj().T),
            atol=2e-11,
        )


@pytest.mark.parametrize("rho", [0.7, -1.3])
def test_secular_roots_span_several_blocks(backend, rho):
    # 150 roots need two blocks of root-pole pairs.
    n, rank = 150, 2
    d, u = secular_case(n, rank)
    dense = np.diag(d) + rho * u @ u.conj().T
    arrays = backend.array(d), backend.array(u), backend.array(np.array(rho))
    values = to_host_array(secular_eigh(*arrays, vectors=False))
    np.testing.assert_allclose(values, np.linalg.eigvalsh(dense), atol=2e-11)
    paired, basis = map(to_host_array, secular_eigh(*arrays, vectors=True))
    np.testing.assert_allclose(paired, values, atol=2e-11)
    np.testing.assert_allclose(basis.conj().T @ basis, np.eye(n), atol=2e-10)
    np.testing.assert_allclose(dense @ basis, basis * paired, atol=2e-10)


@pytest.mark.parametrize("scale", [0.0, 1e-290, 1e230])
@pytest.mark.parametrize("width", [1, 2])
def test_banded_eigenpairs_across_exponents(autodiff_backend, scale, width):
    band = np.array([[3.0, 6.0, 1.0], [0.5, -0.25, 0.0], [0.125, 0.0, 0.0]])[: width + 1]
    expected = np.diag(band[0])
    for i in range(1, width + 1):
        lower = np.diag(band[i, :-i], -i)
        expected += lower + lower.T
    kernel = by_name(autodiff_backend.name).kernels["hermitian_banded_eigh"]
    values, vectors = kernel(autodiff_backend.array(scale * band), vectors=True)
    values, vectors = map(to_host_array, (values, vectors))
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(3), atol=1e-12)
    if scale:
        np.testing.assert_allclose(values / scale, np.linalg.eigvalsh(expected), rtol=1e-12)
        np.testing.assert_allclose(expected @ vectors, vectors * (values / scale), atol=1e-12)
    else:
        np.testing.assert_array_equal(values, np.zeros(3))


def _band(offsets, n, seed, *, positive=False, complex_=False):
    """A random band, shifted and symmetrized into a positive definite one on request."""
    rng = np.random.default_rng(seed)
    dense = np.zeros((n, n), complex if complex_ else float)
    for offset in offsets:
        values = rng.normal(size=n - abs(offset))
        values = values + 1j * rng.normal(size=values.shape) if complex_ else values
        dense += np.diag(values, offset)
    if positive:
        dense = dense + dense.conj().T
        dense += np.diag(1 + np.abs(dense).sum(axis=1))
    return dense


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize(
    "offsets,change",
    [((0, 1, -1), (0, 1, -1)), ((0, 2, 1, -1, -2), (0, 1)), ((0, 1, -1), (3, 0, -2)), ((0,), (0,))],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_trace_of_inverse_times_band_reads_selected_entries(
    backend, offsets, change, reverse, complex_
):
    n = 203  # not a multiple of any bandwidth, and too large for a loop over columns
    k = _band(offsets, n, 1, positive=True, complex_=complex_)
    b = _band(change, n, 2, complex_=complex_)

    def banded(dense, offsets, *properties):
        bands = tuple(backend.array(np.diagonal(dense, i).copy()) for i in offsets)
        return stx.banded(bands, offsets, *properties)

    inverse = stx.inv(banded(k, offsets, stx.positive_definite))
    product = banded(b, change)
    query = stx.trace(product @ inverse if reverse else inverse @ product)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
    if len(offsets) > 1:
        assert "trace_inverse_band_product" in str(plan.explain())
    assert "column loop" not in str(plan.explain())
    expected = np.trace(np.linalg.solve(k, b))
    np.testing.assert_allclose(to_host_array(plan(query)), expected, rtol=1e-12)
