"""Exact contractions retain factor and transform scaling in both AD directions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import circulant, toeplitz
from support.arrays import to_host_array

import structax as stx

LIMITS = stx.Limits(max_dense_entries=0, max_column_loops=0)


def _array(backend):
    if backend == "torch":
        return pytest.importorskip("torch").as_tensor
    return jnp.asarray if backend == "jax" else np.asarray


def _check(function, reference, backend, point=0.17):
    expected = reference(point)
    step = 1e-5
    slope = (reference(point + step) - reference(point - step)) / (2 * step)
    convert = _array(backend)
    t = convert(np.array(point))
    actual = function(t)
    np.testing.assert_allclose(to_host_array(actual), expected, rtol=2e-9, atol=2e-10)
    if backend == "jax":
        np.testing.assert_allclose(jax.grad(function)(t), slope, rtol=2e-7, atol=2e-8)
        tangent = jax.jvp(function, (t,), (jnp.ones_like(t),))[1]
        np.testing.assert_allclose(tangent, slope, rtol=2e-7, atol=2e-8)
    elif backend == "torch":
        torch = pytest.importorskip("torch")
        t.requires_grad_()
        (gradient,) = torch.autograd.grad(function(t), t)
        np.testing.assert_allclose(to_host_array(gradient), slope, rtol=2e-7, atol=2e-8)
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(t, torch.ones_like(t))
            tangent = torch.autograd.forward_ad.unpack_dual(function(dual)).tangent
        np.testing.assert_allclose(to_host_array(tangent), slope, rtol=2e-7, atol=2e-8)


def _quantity(a, kind):
    if kind in ("logdet", "logabsdet", "slogdet"):
        return getattr(stx, kind)(a)
    return stx.trace(stx.inv(a)) if kind == "trace" else stx.diagonal(stx.inv(a))


def _contract(value, kind, convert):
    if kind == "slogdet":
        return value[1] + 0.3 * value[0]
    if kind == "diagonal":
        return (value * convert(np.linspace(0.3, 1.2, len(value)))).sum()
    return value


def _reference(matrix, kind):
    if kind == "slogdet":
        phase, magnitude = np.linalg.slogdet(matrix)
        return magnitude + 0.3 * phase
    if kind in ("logdet", "logabsdet"):
        return np.linalg.slogdet(matrix)[1]
    inverse = np.linalg.inv(matrix)
    if kind == "trace":
        return np.trace(inverse)
    return np.diag(inverse) @ np.linspace(0.3, 1.2, len(matrix))


def _structured(kind, t, convert):
    if kind in ("reflect", "dirichlet"):
        kernel = convert(np.array([0.2, 2.0, 0.2])) + t * convert(np.array([0.03, 0.1, 0.03]))
        return stx.structures.convolution(kernel, (5,), stx.positive_definite, boundary=kind)
    if kind in ("circulant", "toeplitz"):
        c = convert(np.array([3.0, 0.2, 0.05, 0.2])) + t * convert(
            np.array([0.2, 0.03, 0.01, 0.03])
        )
        return getattr(stx, kind)(c, stx.positive_definite)
    if kind == "kron_sum":
        a = stx.structures.tridiagonal_toeplitz(3, diagonal=2.0 + t, off_diagonal=-0.2)
        b = stx.structures.reflective_tridiagonal(
            4, diagonal=3.0 + 0.3 * t, off_diagonal=convert(np.array(-0.1))
        )
        return stx.assume(
            stx.kron(a, stx.identity(4)) + stx.kron(stx.identity(3), b), stx.positive_definite
        )
    raise AssertionError(kind)


def _matrix(kind, t):
    if kind in ("reflect", "dirichlet"):
        off = 0.2 + 0.03 * t
        a = (
            np.diag(np.full(5, 2.0 + 0.1 * t))
            + np.diag(np.full(4, off), 1)
            + np.diag(np.full(4, off), -1)
        )
        if kind == "reflect":
            a[0, 0] += off
            a[-1, -1] += off
        return a
    if kind in ("circulant", "toeplitz"):
        c = np.array([3.0, 0.2, 0.05, 0.2]) + t * np.array([0.2, 0.03, 0.01, 0.03])
        return (circulant if kind == "circulant" else toeplitz)(c)
    a = np.diag(np.full(3, 2.0 + t)) + np.diag(np.full(2, -0.2), 1) + np.diag(np.full(2, -0.2), -1)
    b = (
        np.diag(np.full(4, 3.0 + 0.3 * t))
        + np.diag(np.full(3, -0.1), 1)
        + np.diag(np.full(3, -0.1), -1)
    )
    b[0, 0] -= 0.1
    b[-1, -1] -= 0.1
    return np.kron(a, np.eye(4)) + np.kron(np.eye(3), b)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("family", ["reflect", "dirichlet", "circulant", "toeplitz", "kron_sum"])
@pytest.mark.parametrize("quantity", ["logdet", "trace", "diagonal"])
def test_inverse_and_determinant_contractions(backend, family, quantity):
    convert = _array(backend)
    with stx.use_backend(backend):

        def function(t):
            q = _quantity(_structured(family, t, convert), quantity)
            return _contract(stx.compute(q, limits=LIMITS), quantity, convert)

        _check(function, lambda t: _reference(_matrix(family, t), quantity), backend)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("quantity", ["logdet", "logabsdet", "slogdet"])
@pytest.mark.parametrize("family", ["blocks", "stack", "product", "sparse"])
def test_determinants_contract_each_factor_or_sparse_support(backend, quantity, family):
    convert = _array(backend)
    base = np.array([[[2.0, 0.2], [0.2, 3.0]], [[4.0, 0.1], [0.1, 2.0]]])
    with stx.use_backend(backend):

        def matrix(t):
            blocks = base + t * np.eye(2)[None, :, :]
            a = np.zeros((4, 4))
            a[:2, :2], a[2:, 2:] = blocks
            return a @ a.T if family == "product" else a

        def operator(t):
            blocks = convert(base) + t * convert(np.eye(2)[None, :, :])
            if family == "stack":
                return stx.structures.mapped_direct_sum(
                    lambda m: stx.dense(m, stx.positive_definite), blocks
                )
            if family == "sparse":
                rows, cols = np.nonzero(matrix(0.0))
                values = convert(matrix(0.0)[rows, cols]) + t * convert(
                    (rows == cols).astype(float)
                )
                return stx.sparsity.static_sparse(
                    values, tuple(rows), tuple(cols), (4, 4), stx.positive_definite
                )
            a = stx.block_diag(*(stx.dense(blocks[i], stx.positive_definite) for i in range(2)))
            return stx.assume(a @ a.H, stx.positive_definite) if family == "product" else a

        def function(t):
            q = _quantity(operator(t), quantity)
            return _contract(stx.compute(q, limits=LIMITS), quantity, convert)

        _check(function, lambda t: _reference(matrix(t), quantity), backend)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("family", ["reflect", "bccb"])
def test_normal_equation_closure_and_preconditioner(backend, family):
    convert = _array(backend)
    with stx.use_backend(backend):
        if family == "reflect":
            a = _structured("reflect", convert(np.array(0.0)), convert)
            dense = _matrix("reflect", 0.0)
        else:
            kernel = np.array([[2.0, 0.1, 0.05], [0.2, 0.0, 0.0]])
            a = stx.structures.bccb(convert(kernel))
            coordinates = list(np.ndindex(kernel.shape))
            dense = np.array(
                [
                    [kernel[(i[0] - j[0]) % 2, (i[1] - j[1]) % 3] for j in coordinates]
                    for i in coordinates
                ]
            )
        n = len(dense)
        p = a.H @ a @ a.H @ a + 0.2 * stx.identity(n)
        expected = dense.T @ dense @ dense.T @ dense + 0.2 * np.eye(n)
        rhs = convert(np.linspace(0.2, 1.0, n))
        direct = stx.results(stx.solve(p, rhs), limits=LIMITS)
        assert direct.ok
        np.testing.assert_allclose(
            to_host_array(direct.value), np.linalg.solve(expected, to_host_array(rhs)), atol=1e-10
        )
        iterative = stx.results(
            stx.solve(
                stx.assume(p, stx.positive_definite),
                rhs,
                method=stx.methods.CG(preconditioner=p, rtol=1e-10, max_iterations=10),
            ),
            limits=LIMITS,
        )
        assert iterative.ok
        np.testing.assert_allclose(
            to_host_array(iterative.value), to_host_array(direct.value), atol=1e-9
        )


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_block_solve_retains_diagonal_pivot_eligibility(backend):
    convert = _array(backend)
    n, m = 32, 4
    constraints = np.random.default_rng(34).normal(size=(m, n))
    direction = np.linspace(-0.2, 0.3, n)
    rhs = np.linspace(0.2, 1.0, n + m)
    weights = np.linspace(-0.3, 0.7, n + m)
    with stx.use_backend(backend):

        def function(t):
            h = stx.diag(convert(np.ones(n)) + t * convert(direction), stx.positive_definite)
            c = stx.dense(convert(constraints) * (1 + 0.03 * t))
            a = stx.assume(stx.block([[h, c.H], [c, None]]), stx.hermitian)
            value = stx.compute(
                stx.solve(a, convert(rhs) * (1 + 0.1 * t)),
                limits=stx.Limits(max_dense_entries=n * m),
            )
            return (value * convert(weights)).sum()

        def reference(t):
            c = constraints * (1 + 0.03 * t)
            a = np.block([[np.diag(1 + t * direction), c.T], [c, np.zeros((m, m))]])
            return weights @ np.linalg.solve(a, rhs * (1 + 0.1 * t))

        _check(function, reference, backend)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_exact_embedding_sample_derivatives(backend):
    convert = _array(backend)
    with stx.use_backend(backend):
        key = jax.random.key(3) if backend == "jax" else convert(np.array(3, dtype=np.int64))

        def function(t):
            column = convert(np.array([1.0, 0.2, 0.04])) + t * convert(np.array([0.1, 0.03, 0.01]))
            return stx.compute(
                stx.sample(
                    stx.toeplitz(column, stx.positive_definite),
                    key,
                    method=stx.methods.CirculantEmbedding(),
                ),
                limits=LIMITS,
            ).sum()

        # Same key, so finite differences differentiate the identical exact draw.
        _check(function, lambda t: float(to_host_array(function(convert(np.array(t))))), backend)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint"])
def test_sparse_complex_phase_and_duplicate_support(backend, orientation):
    convert = _array(backend)
    matrix = np.array([[2 + 0.1j, 0.2, 0], [-0.3j, 3 - 0.2j, 0.1], [0, 0.4j, 4 + 0.3j]])
    rows, cols = np.nonzero(matrix)
    entries = matrix[rows, cols].copy()
    entries[0] /= 2
    entries = np.concatenate((entries, entries[:1]))
    rows, cols = (*rows, rows[0]), (*cols, cols[0])
    direction = np.linspace(0.01, 0.05, len(entries)) * (1 + 0.3j)

    def orient(a):
        return a if orientation == "plain" else a.T if orientation == "transpose" else a.conj().T

    with stx.use_backend(backend):

        def function(t):
            a = stx.sparsity.static_sparse(
                convert(entries) + t * convert(direction), rows, cols, (3, 3)
            )
            a = a if orientation == "plain" else a.T if orientation == "transpose" else a.H
            phase, magnitude = stx.compute(stx.slogdet(a), limits=LIMITS)
            return magnitude + 0.3 * phase.real + 0.2 * phase.imag

        def reference(t):
            a = np.zeros((3, 3), dtype=complex)
            np.add.at(a, (rows, cols), entries + t * direction)
            phase, magnitude = np.linalg.slogdet(orient(a))
            return magnitude + 0.3 * phase.real + 0.2 * phase.imag

        _check(function, reference, backend)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("quantity", ["logdet", "trace", "diagonal"])
def test_complex_toeplitz_lag_contractions(backend, quantity):
    convert = _array(backend)
    column = np.array([3.0, 0.2 + 0.1j, 0.03 - 0.04j, 0.01 + 0.02j])
    direction = np.array([0.2, 0.04 + 0.01j, -0.01 + 0.02j, 0.03j])
    with stx.use_backend(backend):

        def function(t):
            a = stx.toeplitz(convert(column) + t * convert(direction), stx.positive_definite)
            value = stx.compute(_quantity(a, quantity), limits=LIMITS)
            return _contract(value, quantity, convert).real

        _check(
            function, lambda t: _reference(toeplitz(column + t * direction), quantity).real, backend
        )


@pytest.mark.parametrize("family", ["circulant", "toeplitz", "sparse"])
@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_contraction_cost_grows_quasilinearly(family, mode):
    costs = []
    with stx.use_backend("numpy"):
        for n in (16, 32):
            if family == "sparse":
                matrix = (
                    np.diag(np.full(n, 3.0))
                    + np.diag(np.full(n - 1, -0.2), 1)
                    + np.diag(np.full(n - 1, -0.2), -1)
                )
                rows, cols = np.nonzero(matrix)
                a = stx.sparsity.static_sparse(
                    matrix[rows, cols],
                    tuple(rows),
                    tuple(cols),
                    matrix.shape,
                    stx.positive_definite,
                )
            else:
                column = 0.3 ** np.arange(n)
                column[0] = 2.0
                if family == "circulant":
                    column = column + np.concatenate((np.zeros(1), column[:0:-1]))
                a = getattr(stx, family)(column, stx.positive_definite)
            cost = stx.cost(stx.logdet(a), derivative=mode, limits=LIMITS)
            costs.append(
                sum(float(w.flops) for name, w in cost.queries.items() if "derivative" in name)
            )
        assert costs[1] / costs[0] < 3.1


@pytest.mark.parametrize("family", ["blocks", "stack", "product"])
@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_direct_sum_derivative_cost_grows_with_block_count(family, mode):
    costs = []
    with stx.use_backend("numpy"):
        for count in (4, 8):
            matrices = np.array([[[2.0 + i, 0.1], [0.1, 3.0 + i]] for i in range(count)])
            if family == "stack":
                a = stx.structures.mapped_direct_sum(
                    lambda m: stx.dense(m, stx.positive_definite), matrices
                )
            else:
                a = stx.block_diag(*(stx.dense(m, stx.positive_definite) for m in matrices))
            if family == "product":
                permutation = stx.permutation(np.roll(np.arange(2 * count), 1))
                a = a @ permutation @ a @ permutation.H
            cost = stx.cost(stx.logabsdet(a), derivative=mode, limits=LIMITS)
            costs.append(
                sum(float(w.flops) for name, w in cost.queries.items() if "derivative" in name)
            )
        assert costs[1] / costs[0] < 2.5
