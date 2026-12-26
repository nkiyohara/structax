"""Dense-reference checks for Toeplitz statistics and multilevel convolution."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_ok_value, to_host_array
from support.cases import representative_cases
from support.toeplitz import dense_grid, dense_toeplitz

import structax as stx
from structax.api import default_rules
from structax.backends import use_backend
from structax.families.toeplitz import (
    bccb,
    block_circulant,
    block_toeplitz,
    bttb,
)
from structax.families.toeplitz.algorithms import (
    toeplitz_grid_sample,
    toeplitz_gs_diagonal,
    toeplitz_innovations,
)
from structax.families.toeplitz.operators import same_grid
from structax.families.toeplitz.rules import multiply_bccb
from structax.methods import CirculantEmbedding
from structax.preconditioning import circulant_preconditioner

RULES = default_rules

LIMITS = stx.Limits(max_dense_entries=0)


@pytest.mark.slow
@pytest.mark.parametrize("complex_entries", [False, True])
def test_grid_actions_diagonals_norms(backend, complex_entries):
    convert = backend.array
    rng = np.random.default_rng(41)

    def values(shape):
        x = rng.normal(size=shape)
        return x + 1j * rng.normal(size=shape) if complex_entries else x

    periodic = values((2, 3, 2, 2))
    signed = values((3, 5))
    col, row = values((3, 2, 3)), values((3, 2, 3))
    examples = [
        (block_circulant(convert(periodic)), dense_grid(periodic, (2, 3), True)),
        (bccb(convert(periodic[..., 0, 0])), dense_grid(periodic[..., 0:1, 0:1], (2, 3), True)),
        (bttb(convert(signed), shape=(2, 3)), dense_grid(signed[..., None, None], (2, 3), False)),
        (
            block_toeplitz(convert(col), row=convert(row)),
            dense_grid(np.concatenate((row[:0:-1], col)), (3,), False),
        ),
    ]
    for a, matrix in examples:
        for op, target in [
            (a, matrix),
            (a.T, matrix.T),
            (a.H, matrix.conj().T),
            (a.conj(), matrix.conj()),
        ]:
            rhs = values((target.shape[1], 2))
            assert_ok_value(
                stx.results(stx.apply(op, convert(rhs)), limits=LIMITS),
                target @ rhs,
                rtol=2e-11,
                atol=2e-11,
            )
            for offset in (-2, 0, 3):
                assert_ok_value(
                    stx.results(stx.diagonal(op, offset=offset), limits=LIMITS),
                    np.diagonal(target, offset=offset),
                    rtol=2e-11,
                    atol=2e-11,
                )
            assert_ok_value(
                stx.results(stx.norm(op), limits=LIMITS),
                np.linalg.norm(target),
                rtol=2e-11,
                atol=2e-11,
            )
            assert float(to_host_array(op.norm_bound())) >= np.linalg.norm(target, 2) - 1e-12
            if target.shape[0] == target.shape[1]:
                assert_ok_value(
                    stx.results(stx.trace(op), limits=LIMITS),
                    np.trace(target),
                    rtol=2e-11,
                    atol=2e-11,
                )


@pytest.mark.slow
@pytest.mark.parametrize("complex_entries", [False, True])
def test_block_toeplitz_implicit_row(backend, complex_entries):
    convert = backend.array
    col = np.array([[[3.0, 0.2], [0.2, 4.0]], [[0.1, 0.2], [-0.1, 0.1]], [[0.05, 0], [0.1, 0.05]]])
    if complex_entries:
        col = col.astype(complex)
        col[1] += 0.1j
    a = block_toeplitz(convert(col), stx.positive_definite, stx.hermitian, row=None)
    h = np.concatenate((col[:0:-1].conj().swapaxes(-1, -2), col))
    expected = dense_grid(h, (3,), False)
    assert_ok_value(
        stx.results(stx.apply(a, convert(np.ones(6))), limits=LIMITS),
        expected @ np.ones(6),
        rtol=2e-11,
        atol=2e-11,
    )
    pre = circulant_preconditioner(a)
    q = stx.solve(
        a,
        convert(np.arange(6.0)),
        method=stx.methods.CG(preconditioner=pre, rtol=1e-10, max_iterations=30),
    )
    assert_ok_value(
        stx.results(q, limits=LIMITS),
        np.linalg.solve(expected, np.arange(6.0)),
        rtol=2e-8,
        atol=2e-8,
    )


@pytest.mark.slow
@pytest.mark.parametrize("complex_entries", [False, True])
def test_bccb_solve_statistics_spectrum(backend, complex_entries):
    convert = backend.array
    h = np.zeros((3, 2, 2), dtype=complex if complex_entries else float)
    h[0] = [[5, 0.3], [0.3, 4]]
    h[1] = [[0.2, 0.1], [-0.1, 0.15]]
    if complex_entries:
        h[1] += 0.1j
    h[2] = h[1].conj().T
    a = block_circulant(convert(h), stx.hermitian, stx.positive_definite)
    matrix = dense_grid(h, (3,), True)
    for op, target in [(a, matrix), (a.T, matrix.T), (a.H, matrix.conj().T)]:
        rhs = np.arange(12.0).reshape(6, 2)
        assert_ok_value(
            stx.results(stx.solve(op, convert(rhs)), limits=LIMITS),
            np.linalg.solve(target, rhs),
            rtol=2e-11,
            atol=2e-11,
        )
        inv = np.linalg.inv(target)
        assert_ok_value(
            stx.results(stx.diagonal(stx.inv(op)), limits=LIMITS),
            np.diag(inv),
            rtol=2e-11,
            atol=2e-11,
        )
        assert_ok_value(
            stx.results(stx.trace(stx.inv(op)), limits=LIMITS),
            np.trace(inv),
            rtol=2e-11,
            atol=2e-11,
        )
        det = stx.results(stx.slogdet(op), limits=LIMITS)
        assert np.all(to_host_array(det.ok))
        np.testing.assert_allclose(
            to_host_array(det.value[0]), np.linalg.slogdet(target)[0], atol=1e-12
        )
        np.testing.assert_allclose(
            to_host_array(det.value[1]), np.linalg.slogdet(target)[1], atol=1e-12
        )
        assert_ok_value(
            stx.results(stx.logdet(op), limits=LIMITS),
            np.linalg.slogdet(target)[1],
            rtol=2e-11,
            atol=2e-11,
        )
        assert_ok_value(
            stx.results(stx.eigvals(op), limits=LIMITS),
            np.linalg.eigvalsh(target),
            rtol=2e-11,
            atol=2e-11,
        )
        assert_ok_value(
            stx.results(stx.svdvals(op), limits=LIMITS),
            np.linalg.svd(target, compute_uv=False),
            rtol=2e-11,
            atol=2e-11,
        )


@pytest.mark.slow
@pytest.mark.parametrize("complex_entries", [False, True])
def test_toeplitz_inverse_statistics(backend, complex_entries):
    convert = backend.array
    c = np.array([3.0, 0.2, -0.15, 0.1, 0.03])
    r = np.array([100.0, -0.1, 0.3, 0.05, -0.02])
    if complex_entries:
        c = c.astype(complex)
        r = r.astype(complex)
        c[1:] += 0.1j
        r[1:] -= 0.05j
    for row in (None, r):
        a = stx.toeplitz(
            convert(c),
            *((stx.positive_definite,) if row is None else ()),
            row=None if row is None else convert(row),
        )
        matrix = dense_toeplitz(c, row)
        for op, target in [(a, matrix), (a.T, matrix.T), (a.H, matrix.conj().T)]:
            assert_ok_value(
                stx.results(stx.diagonal(stx.inv(op)), limits=LIMITS),
                np.diag(np.linalg.inv(target)),
                rtol=2e-11,
                atol=2e-11,
            )
            assert_ok_value(
                stx.results(stx.trace(stx.inv(op)), limits=LIMITS),
                np.trace(np.linalg.inv(target)),
                rtol=2e-11,
                atol=2e-11,
            )


@pytest.mark.parametrize("complex_entries", [False, True])
def test_innovations_exact_root_covariance(backend, complex_entries):
    convert = backend.array
    # This PD covariance has a negative minimal zero-padded embedding eigenvalue.
    c = np.array([1.0, 0.9, 0.81, 0.729])
    if complex_entries:
        c = c * np.exp(0.4j * np.arange(4))
    matrix = dense_toeplitz(c)
    for inverse in (False, True):
        root, refuted, resolved = toeplitz_innovations(
            convert(c), convert(np.eye(4, dtype=c.dtype)), inverse=inverse
        )
        assert not to_host_array(refuted) and to_host_array(resolved)
        root = to_host_array(root)
        np.testing.assert_allclose(
            root @ root.conj().T, np.linalg.inv(matrix) if inverse else matrix, atol=2e-12
        )


@pytest.mark.slow
@pytest.mark.parametrize("complex_entries", [False, True])
def test_sampling_covariances_and_determinism(backend, complex_entries):
    convert, key = backend.array, backend.key(42)
    c = np.array([2.0, 0.3, 0.1])
    if complex_entries:
        c = c * np.exp(0.4j * np.arange(3))
    h = np.concatenate((c, c[1:][::-1].conj()))
    examples = [
        (stx.toeplitz(convert(c), stx.positive_definite), dense_toeplitz(c)),
        (
            bccb(convert(h), stx.positive_definite, stx.hermitian),
            dense_grid(h[:, None, None], (5,), True),
        ),
    ]
    for a, matrix in examples:
        for inverse in (False, True):
            op = stx.inv(a) if inverse else a
            q = stx.sample(op, key, num_samples=20000)
            result = stx.results(q, limits=LIMITS)
            assert np.all(to_host_array(result.ok))
            values = to_host_array(result.value)
            np.testing.assert_allclose(
                values @ values.conj().T / values.shape[1],
                np.linalg.inv(matrix) if inverse else matrix,
                atol=0.055,
                rtol=0.055,
            )
            np.testing.assert_array_equal(to_host_array(stx.compute(q, limits=LIMITS)), values)


def test_embedding_and_false_promises(backend):
    convert, key = backend.array, backend.key(42)
    a = stx.toeplitz(convert(np.array([1.0, 0.9, 0.81, 0.729])), stx.positive_definite)
    assert np.all(to_host_array(stx.results(stx.sample(a, key), limits=LIMITS).ok))
    bad = stx.results(stx.sample(a, key, method=CirculantEmbedding()), limits=LIMITS)
    assert int(to_host_array(bad.status)) == int(stx.Status.VIOLATED)
    assert np.all(np.isnan(to_host_array(bad.value)))
    good = stx.toeplitz(convert(np.array([2.0, 0.2, 0.1])), stx.positive_definite)
    assert np.all(
        to_host_array(
            stx.results(stx.sample(good, key, method=CirculantEmbedding()), limits=LIMITS).ok
        )
    )
    assert np.all(
        to_host_array(
            stx.results(
                stx.sample(stx.inv(good), key, method=CirculantEmbedding()), limits=LIMITS
            ).ok
        )
    )
    for c in ([1.0, 2.0, 0.0], [-1.0, 0.0, 0.0]):
        bad = stx.toeplitz(convert(np.array(c)), stx.positive_definite)
        result = stx.results(stx.sample(bad, key), limits=LIMITS)
        assert int(to_host_array(result.status)) == int(stx.Status.VIOLATED)
        assert np.all(np.isnan(to_host_array(result.value)))
    first = convert(np.array([0.0, 1.0]))
    _, valid = toeplitz_gs_diagonal(first, first)
    assert not to_host_array(valid)


def test_closures_and_chan(backend):
    convert = backend.array
    h = np.array([[3.0, 0.1, 0.2], [0.2, 0.3, 0.1]])
    a = bccb(convert(h))
    b = bccb(convert(h * 0.3))
    dense = dense_grid(h[..., None, None], (2, 3), True)
    rhs = np.arange(6.0)
    for op, matrix in [
        (a + b, 1.3 * dense),
        (a @ b, 0.3 * dense @ dense),
        (a + 2 * stx.identity(6), dense + 2 * np.eye(6)),
    ]:
        assert_ok_value(
            stx.results(stx.apply(op, convert(rhs)), limits=LIMITS),
            matrix @ rhs,
            rtol=2e-11,
            atol=2e-11,
        )
        assert_ok_value(
            stx.results(stx.diagonal(op), limits=LIMITS), np.diag(matrix), rtol=2e-11, atol=2e-11
        )
    signed = np.arange(15.0).reshape(3, 5) / 100
    t = bttb(convert(signed), shape=(2, 3))
    matrix = dense_grid(signed[..., None, None], (2, 3), False)
    pre = circulant_preconditioner(t)
    result = to_host_array(pre.matvec(convert(np.eye(6))))
    # Nearest circulant is the average over simultaneous periodic translations.
    expected = np.zeros_like(matrix)
    coords = np.arange(6).reshape(2, 3)
    for i in range(2):
        for j in range(3):
            perm = np.roll(coords, (i, j), (0, 1)).ravel()
            expected += matrix[np.ix_(perm, perm)] / 6
    np.testing.assert_allclose(result, expected, atol=1e-13)


def test_jax_jit_grad_vmap():
    c = jnp.array([3.0, 0.2, 0.1])

    def objective(c):
        return jnp.sum(bccb(c).matvec(jnp.arange(3.0)) ** 2)

    actual = jax.jit(jax.grad(objective))(c)
    reference = jax.grad(
        lambda c: jnp.sum((c[(jnp.arange(3)[:, None] - jnp.arange(3)) % 3] @ jnp.arange(3.0)) ** 2)
    )(c)
    np.testing.assert_allclose(actual, reference, atol=1e-12)
    result = jax.jit(jax.vmap(lambda x: bccb(x).matvec(jnp.arange(3.0))))(jnp.stack((c, 2 * c)))
    np.testing.assert_allclose(result[1], 2 * result[0])

    def root_loss(c):
        root, _, _ = toeplitz_innovations(c, jnp.eye(3), inverse=True)
        return jnp.sum(root**2)

    np.testing.assert_allclose(
        jax.jit(jax.grad(root_loss))(c),
        jax.grad(
            lambda c: jnp.trace(jnp.linalg.inv(c[jnp.abs(jnp.arange(3)[:, None] - jnp.arange(3))]))
        )(c),
        atol=1e-12,
    )
    q = stx.diagonal(stx.inv(stx.toeplitz(c, stx.positive_definite)))
    plan = stx.plan(q, rules=RULES, limits=LIMITS)
    assert_ok_value(
        jax.jit(lambda q: plan.results(q))(q),
        np.diag(np.linalg.inv(dense_toeplitz(np.asarray(c)))),
        rtol=2e-11,
        atol=2e-11,
    )


@pytest.mark.torch
def test_torch_autograd():
    torch = pytest.importorskip("torch")

    with use_backend("torch"):
        c = torch.tensor([3.0, 0.2, 0.1], dtype=torch.float64, requires_grad=True)
        root, _, _ = toeplitz_innovations(c, torch.eye(3, dtype=c.dtype), inverse=True)
        loss = (root**2).sum()
        actual = torch.autograd.grad(loss, c)[0]
        ix = torch.abs(torch.arange(3)[:, None] - torch.arange(3))
        expected = torch.autograd.grad(torch.trace(torch.linalg.inv(c[ix])), c)[0]
        torch.testing.assert_close(actual, expected)
        value = bccb(c).matvec(torch.arange(3, dtype=c.dtype)).square().sum()
        assert torch.isfinite(torch.autograd.grad(value, c)[0]).all()


def test_cost_and_limits():
    with use_backend("numpy"):
        a = stx.toeplitz(np.array([3.0, 0.2, 0.1]), stx.positive_definite)
        q = stx.diagonal(stx.inv(a))
        plan = stx.plan(q, rules=RULES, limits=LIMITS)
        instructions = [i for i in plan._program.body if i.op == "toeplitz_gs_diagonal"]
        assert instructions and instructions[0].work.flops == 24
        with pytest.raises(stx.PlanningError):
            stx.plan(
                stx.sample(a, np.array(2)),
                rules=RULES,
                limits=stx.Limits(max_dense_entries=0, max_flops=1),
            )


@pytest.mark.parametrize("complex_entries", [False, True])
def test_block_fourier_root_covariance(backend, complex_entries):
    convert = backend.array
    h = np.zeros((3, 2, 2), dtype=complex if complex_entries else float)
    h[0] = [[3.0, 0.2], [0.2, 4.0]]
    h[1] = [[0.2, 0.1], [-0.1, 0.15]]
    if complex_entries:
        h[1] += 0.05j
    h[2] = h[1].conj().T
    matrix = dense_grid(h, (3,), True)
    for inverse in (False, True):
        root, herm, refuted, resolved = toeplitz_grid_sample(
            convert(h),
            convert(np.eye(6, dtype=h.dtype)),
            grid=(3,),
            orientation="plain",
            inverse=inverse,
        )
        assert to_host_array(herm) and not to_host_array(refuted) and to_host_array(resolved)
        root = to_host_array(root)
        np.testing.assert_allclose(
            root @ root.conj().T, np.linalg.inv(matrix) if inverse else matrix, atol=2e-12
        )


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("complex_entries", [False, True])
@pytest.mark.parametrize("limits", [stx.Limits(), LIMITS], ids=["default", "no_dense"])
def test_rectangular_block_circulant_products(n, complex_entries, limits):
    h = np.arange(6.0 * n).reshape(n, 2, 3)
    if complex_entries:
        h = h.swapaxes(1, 2) + 1j * h[::-1].swapaxes(1, 2)
    other = h + 1
    with use_backend("numpy"):
        a, e = block_circulant(h), block_circulant(other)
        x, y = dense_grid(h, (n,), True), dense_grid(other, (n,), True)
        for op, target in (
            (a @ a.H, x @ x.conj().T),
            (a.H @ a, x.conj().T @ x),
            (a @ e.H, x @ y.conj().T),
            (a.T @ a, x.T @ x),
        ):
            rhs = np.arange(float(target.shape[1]))
            for query, expected in (
                (stx.trace(op), np.trace(target)),
                (stx.diagonal(op), np.diag(target)),
                (stx.apply(op, rhs), target @ rhs),
            ):
                assert_ok_value(stx.results(query, limits=limits), expected, rtol=2e-11, atol=2e-11)


def test_block_circulant_sum_matches_oriented_blocks():
    h = np.arange(12.0).reshape(2, 2, 3)
    a, b = block_circulant(h), block_circulant(h.swapaxes(1, 2))
    assert not same_grid((a, a.T))
    assert not same_grid((a, stx.identity(4)))
    assert same_grid((a, b.T))
    assert_ok_value(
        stx.results(stx.diagonal(a + b.T), limits=LIMITS),
        2 * np.diag(dense_grid(h, (2,), True)),
        rtol=2e-11,
        atol=2e-11,
    )


def test_square_block_circulant_product_uses_fourier_rewrite():
    h = np.arange(12.0).reshape(3, 2, 2)
    a = block_circulant(h)
    x = dense_grid(h, (3,), True)
    query = stx.svdvals(a @ a.H)
    plan = stx.plan(query, limits=LIMITS)
    assert any(step.rule is multiply_bccb for step in plan.rewrite_steps)
    expected = np.linalg.svd(x @ x.T, compute_uv=False)
    assert_ok_value(plan.results(query), expected, rtol=2e-11, atol=2e-11)


def test_rectangular_singular_and_general_eigenvalues(backend):
    convert = backend.array
    h = np.arange(12.0).reshape(2, 2, 3) / 10
    a = block_circulant(convert(h))
    dense = dense_grid(h, (2,), True)
    assert_ok_value(
        stx.results(stx.svdvals(a), limits=LIMITS),
        np.linalg.svd(dense, compute_uv=False),
        rtol=2e-11,
        atol=2e-11,
    )
    assert_ok_value(
        stx.results(stx.svdvals(a.T), limits=LIMITS),
        np.linalg.svd(dense.T, compute_uv=False),
        rtol=2e-11,
        atol=2e-11,
    )
    assert_ok_value(
        stx.results(stx.diagonal(a.T + a.T), limits=LIMITS),
        2 * np.diag(dense.T),
        rtol=2e-11,
        atol=2e-11,
    )
    c = np.array([2.0 + 0.3j, 0.2 + 0.1j, -0.1 + 0.15j, 0.1 - 0.2j])
    expected = np.fft.fft(c)
    expected = expected[np.lexsort((-expected.imag, -expected.real, -abs(expected)))]
    assert_ok_value(
        stx.results(stx.eigvals(bccb(convert(c))), limits=LIMITS), expected, rtol=2e-11, atol=2e-11
    )


def test_zero_endpoint_singular_and_nonfinite(backend):
    convert, key = backend.array, backend.key(42)
    a = stx.toeplitz(convert(np.array([0.0, 1.0])), row=convert(np.array([0.0, 1.0])))
    answer = stx.results(
        stx.diagonal(stx.inv(a)),
        rules=RULES.without("diagonal_by_columns"),
        limits=LIMITS,
    )
    assert int(to_host_array(answer.status)) == int(stx.Status.UNRESOLVED)
    assert np.isnan(to_host_array(answer.value)).all()
    singular = bccb(convert(np.zeros(3)))
    answer = stx.results(stx.solve(singular, convert(np.ones(3))), limits=LIMITS)
    assert not np.all(to_host_array(answer.ok)) and np.isnan(to_host_array(answer.value)).all()
    a = stx.toeplitz(convert(np.array([2.0, np.inf, 0.1])), stx.positive_definite)
    answer = stx.results(stx.sample(a, key), limits=LIMITS)
    assert int(to_host_array(answer.status)) == int(stx.Status.UNRESOLVED)


def test_planned_gradients_and_dense_fallback():
    c = jnp.array([3.0, 0.2, 0.2])

    def objective(c):
        a = bccb(c, stx.positive_definite, stx.hermitian)
        return stx.compute(stx.logdet(a), limits=LIMITS) + jnp.sum(
            stx.compute(stx.solve(a, jnp.arange(3.0)), limits=LIMITS)
        )

    def reference(c):
        matrix = c[(jnp.arange(3)[:, None] - jnp.arange(3)) % 3]
        return jnp.linalg.slogdet(matrix)[1] + jnp.sum(jnp.linalg.solve(matrix, jnp.arange(3.0)))

    np.testing.assert_allclose(jax.jit(jax.grad(objective))(c), jax.grad(reference)(c), atol=2e-12)
    with use_backend("numpy"):
        c = np.array([[[3.0, 0.2], [-0.1, 4.0]], [[0.1, 0.2], [-0.1, 0.15]]])
        r = c * 0.3
        a = block_toeplitz(c, row=r)
        dense = dense_grid(np.concatenate((r[:0:-1], c)), (2,), False)
        result = stx.results(
            stx.solve(a, np.arange(4.0)),
            rules=RULES,
            limits=stx.Limits(max_dense_entries=16),
        )
        assert_ok_value(result, np.linalg.solve(dense, np.arange(4.0)), rtol=2e-11, atol=2e-11)


def test_complex_weighted_closure(backend):
    convert = backend.array
    c = convert(np.array([3.0, 0.1, 0.1]))
    a = bccb(c, stx.positive_definite, stx.hermitian)
    matrix = dense_grid(to_host_array(c)[:, None, None], (3,), True)
    assert_ok_value(
        stx.results(stx.diagonal(a + (1 + 0.3j) * bccb(c)), limits=LIMITS),
        (2 + 0.3j) * np.diag(matrix),
        rtol=2e-11,
        atol=2e-11,
    )
    assert_ok_value(
        stx.results(stx.logdet(a + stx.identity(3)), limits=LIMITS),
        np.linalg.slogdet(matrix + np.eye(3))[1],
        rtol=2e-11,
        atol=2e-11,
    )


def test_explicit_embedding_jit():
    q = stx.sample(
        stx.toeplitz(jnp.array([3.0, 0.2, 0.1]), stx.positive_definite),
        jax.random.key(3),
        method=CirculantEmbedding(),
    )
    plan = stx.plan(q, rules=RULES, limits=LIMITS)
    assert_ok_value(
        jax.jit(lambda q: plan.results(q))(q),
        to_host_array(plan(q)),
        rtol=2e-11,
        atol=2e-11,
    )


@pytest.mark.parametrize(*representative_cases(("complex_entries", [False, True])))
def test_grid_actions_diagonals_norms_smoke(backend, complex_entries):
    test_grid_actions_diagonals_norms(backend, complex_entries)


@pytest.mark.parametrize(*representative_cases(("complex_entries", [False, True])))
def test_block_toeplitz_implicit_row_smoke(backend, complex_entries):
    test_block_toeplitz_implicit_row(backend, complex_entries)


@pytest.mark.parametrize(*representative_cases(("complex_entries", [False, True])))
def test_bccb_solve_statistics_spectrum_smoke(backend, complex_entries):
    test_bccb_solve_statistics_spectrum(backend, complex_entries)


@pytest.mark.parametrize(*representative_cases(("complex_entries", [False, True])))
def test_toeplitz_inverse_statistics_smoke(backend, complex_entries):
    test_toeplitz_inverse_statistics(backend, complex_entries)


@pytest.mark.parametrize(*representative_cases(("complex_entries", [False, True])))
def test_sampling_covariances_and_determinism_smoke(backend, complex_entries):
    test_sampling_covariances_and_determinism(backend, complex_entries)
