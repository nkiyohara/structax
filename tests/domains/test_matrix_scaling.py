"""Balanced scaling, anchored potential sensitivities, and verification of both marginals."""

from contextlib import contextmanager

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.scaling import matrix_scaling

P = np.array([[0.13, 0.18, 0.07], [0.21, 0.11, 0.30]])
R, C = P.sum(axis=1), P.sum(axis=0)


@contextmanager
def arrays(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        xp = torch

        def array(x):
            return torch.as_tensor(x, dtype=torch.float64)
    else:
        xp = np if backend == "numpy" else jnp
        array = xp.asarray
    with stx.use_backend(backend), jax.enable_x64():
        yield xp, array


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("kind", ["dense", "log", "blocks"])
def test_known_plan_and_transport_cost(backend, kind):
    extreme = kind != "dense"
    f = np.array([900.0, -800.0]) if extreme else np.array([0.7, -0.2])
    g = np.array([0.0, -750.0, 1100.0]) if extreme else np.array([0.0, 0.4, -0.8])
    log_kernel = np.log(P) - f[:, None] - g
    with arrays(backend) as (xp, array):
        L, r, c = map(array, (log_kernel, R, C))
        if kind == "dense":
            opts = dict(kernel=stx.dense(xp.exp(L)))
        elif kind == "log":
            opts = dict(log_kernel=L)
        else:

            def log_block(i, j, entries):
                assert len(i) <= 2 and len(j) <= 2
                return entries[i[:, None], j]

            opts = dict(log_kernel=log_block, parameters=(L,), tile_size=2)
        ans = matrix_scaling.results(**opts, row_sums=r, col_sums=c, rtol=1e-12)
        assert ans.status == stx.Status.OK
        sol = ans.value
        assert sol.log_v[0] == 0
        assert 0 < sol.iterations < 100
        assert sol.row_residual <= 1e-12 and sol.col_residual <= 1e-12
        np.testing.assert_allclose(sol.log_u, f, atol=2e-11)
        np.testing.assert_allclose(sol.log_v, g, atol=2e-11)
        if kind == "dense":
            np.testing.assert_allclose(sol.u, np.exp(f), rtol=1e-11)
            np.testing.assert_allclose(sol.v, np.exp(g), rtol=1e-11)
        x = np.arange(6.0).reshape(3, 2) - 1
        np.testing.assert_allclose(sol.matvec(array(x)), P @ x, atol=2e-12)
        np.testing.assert_allclose(sol.rmatvec(array([1.0, -2.0])), P.T @ [1.0, -2.0], atol=2e-12)
        np.testing.assert_allclose(sol.inner(array(x.T)), np.sum(P * x.T), atol=2e-12)
        cost = -0.4 * log_kernel
        expected = np.sum(P * (cost + 0.4 * (np.log(P) - 1)))
        np.testing.assert_allclose(sol.entropic_cost(0.4), expected, atol=2e-10)


def test_matrix_free_actions_and_iteration_budget():
    with arrays("numpy"):

        class Actions:
            def __init__(self, matrix):
                self.matrix = matrix

            def __call__(self, x):
                assert x.ndim == 1
                return self.matrix @ x

        kernel = stx.linear(Actions(P), P.shape, P.dtype, adjoint=Actions(P.T))
        ans = matrix_scaling.results(R, C, kernel=kernel, max_iterations=0)
        assert ans.ok and ans.value.iterations == 0
        assert isinstance(ans.value.operator, stx.operators.Product)
        np.testing.assert_allclose(ans.value.matvec(np.ones(3)), R)
        ans = matrix_scaling.results(R[::-1], C, kernel=kernel, max_iterations=1, rtol=1e-14)
        assert ans.status == stx.Status.NOT_CONVERGED
        assert ans.value.iterations == 1 and ans.value.row_residual > 1e-14
        assert np.isnan(ans.value.log_u).all()


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_invalid_marginals(backend):
    with arrays(backend) as (_, array):
        for rows in ([0.0, 1.0], [1.5, -0.5], [1.0, 1.0], [np.nan, 1.0]):
            ans = matrix_scaling.results(
                row_sums=array(rows),
                col_sums=array(C),
                log_kernel=array(np.log(P)),
            )
            assert ans.status == stx.Status.VIOLATED
            assert ans.value.iterations == 0
        with pytest.raises(ValueError, match="match"):
            matrix_scaling(row_sums=array(R), col_sums=array(C), log_kernel=array(P.T))


def test_integer_masses_and_single_column():
    with arrays("numpy"):
        ans = matrix_scaling.results(row_sums=[1, 3], col_sums=[4], log_kernel=[[0], [0]])
        assert ans.ok
        np.testing.assert_allclose(ans.value.u, [1, 3])
        assert ans.value.v[0] == 1


def _log_block(i, j, t):
    return -1000.0 + t * (i[:, None] - j) ** 2


def _kernel(kind, t, xp, array):
    grid = array(np.arange(4.0))
    if kind == "blocks":
        return dict(log_kernel=_log_block, parameters=(t,), tile_size=2)
    if kind == "tiled":
        op = stx.structures.tiled_kernel(
            lambda i, j, a: xp.exp(a * (i[:, None] - j) ** 2), grid, parameters=(t,), tile_size=2
        )
    elif kind == "kron":
        axis = array([[1.0, 0.5], [0.7, 1.2]])
        op = stx.kron(stx.dense(axis), stx.dense(xp.exp(t * axis)))
    elif kind == "extreme":
        return dict(log_kernel=_log_block(grid, grid, t))
    else:
        op = stx.dense(xp.exp(t * (grid[:, None] - grid) ** 2))
    return dict(kernel=op)


def _reference(kind, theta, rows, cols, probe, weight):
    """Independent value-space scaling after removing the known scalar log offset."""
    axis = np.array([[1.0, 0.5], [0.7, 1.2]])
    grid = np.arange(4)
    K = (
        np.kron(axis, np.exp(theta * axis))
        if kind == "kron"
        else np.exp(theta * (grid[:, None] - grid) ** 2)
    )
    v = np.ones(4)
    for _ in range(150):
        u = rows / (K @ v)
        v = cols / (K.T @ u)
    u, v = u * v[0], v / v[0]
    f = np.log(u) + (1000.0 if kind in ("blocks", "extreme") else 0.0)
    plan = u[:, None] * K * v
    return weight @ f + probe @ np.log(v) + weight @ plan @ probe


@pytest.mark.parametrize("kind", ["dense", "extreme", "blocks", "tiled", "kron"])
@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_implicit_potential_and_plan_derivatives(backend, kind):
    rows = np.array([0.19, 0.33, 0.21, 0.27])
    cols = np.array([0.11, 0.25, 0.34, 0.30])
    dr = np.array([0.3, -0.2, 0.0, 0.2])
    dc = np.array([0.2, -0.3, 0.1, 0.3])
    probe, weight = np.array([0.3, -0.1, 0.7, 0.5]), np.array([0.2, 1.5, -0.4, 0.1])
    theta, dt, h = -0.3, 0.7, 2e-5
    fd = (
        _reference(kind, theta + h * dt, rows + h * dr, cols + h * dc, probe, weight)
        - _reference(kind, theta - h * dt, rows - h * dr, cols - h * dc, probe, weight)
    ) / (2 * h)
    with arrays(backend) as (xp, array):

        def objective(t, r, c):
            opts = _kernel(kind, t, xp, array)
            sol = matrix_scaling(
                **opts,
                row_sums=r,
                col_sums=c,
                rtol=3e-13,
                derivative_method=stx.methods.CG(preconditioner=None, rtol=1e-12),
            )
            return (
                array(weight) @ sol.log_u
                + array(probe) @ sol.log_v
                + array(weight) @ sol.matvec(array(probe))
            )

        inputs = tuple(map(array, (theta, rows, cols)))
        directions = tuple(map(array, (dt, dr, dc)))
        if backend == "jax":
            primal, tangent = jax.jit(lambda x, dx: jax.jvp(objective, x, dx))(inputs, directions)
            grads = jax.jit(jax.grad(objective, argnums=(0, 1, 2)))(*inputs)
        else:
            primal, tangent = xp.func.jvp(objective, inputs, directions)
            for x in inputs:
                x.requires_grad_()
            grads = xp.autograd.grad(objective(*inputs), inputs)
        reverse = sum((a * b).sum() for a, b in zip(grads, directions, strict=True))
        np.testing.assert_allclose(
            primal, _reference(kind, theta, rows, cols, probe, weight), atol=1e-9
        )
        np.testing.assert_allclose(tangent, fd, atol=5e-7)
        np.testing.assert_allclose(reverse, fd, atol=5e-7)


@pytest.mark.torch
def test_torch_derivatives_need_no_backend_context():
    """The anchored Jacobian indexes on the marginals' backend, not the default one."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(4)
    kernel = rng.uniform(0.5, 1.5, size=(3, 4))
    rows, cols = np.array([0.2, 0.3, 0.5]), np.array([0.1, 0.2, 0.3, 0.4])
    weight, probe = np.array([0.2, 1.5, -0.4]), np.array([0.3, -0.1, 0.7, 0.5])
    dk = rng.normal(size=kernel.shape)
    dr, dc = np.array([0.3, -0.2, -0.1]), np.array([0.2, -0.3, 0.1, 0.0])

    def reference(k, r, c):
        v = np.ones(4)
        for _ in range(400):
            u = r / (k @ v)
            v = c / (k.T @ u)
        return weight @ np.log(u * v[0]) + probe @ np.log(v / v[0])

    h = 1e-6
    fd = (
        reference(kernel + h * dk, rows + h * dr, cols + h * dc)
        - reference(kernel - h * dk, rows - h * dr, cols - h * dc)
    ) / (2 * h)

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float64)

    def objective(k, r, c):
        solution = matrix_scaling(
            kernel=stx.dense(k),
            row_sums=r,
            col_sums=c,
            rtol=3e-13,
            derivative_method=stx.methods.CG(preconditioner=None, rtol=1e-12),
        )
        return tensor(weight) @ solution.log_u + tensor(probe) @ solution.log_v

    inputs = tuple(map(tensor, (kernel, rows, cols)))
    directions = tuple(map(tensor, (dk, dr, dc)))
    primal, tangent = torch.func.jvp(objective, inputs, directions)
    for x in inputs:
        x.requires_grad_()
    grads = torch.autograd.grad(objective(*inputs), inputs)
    reverse = sum((a * b).sum() for a, b in zip(grads, directions, strict=True))
    np.testing.assert_allclose(primal, reference(kernel, rows, cols), atol=1e-9)
    np.testing.assert_allclose(tangent, fd, atol=5e-7)
    np.testing.assert_allclose(reverse.detach(), fd, atol=5e-7)


def test_jit_vmap_result_and_one_column_derivative():
    with arrays("jax") as (_, array):

        def evaluate(r):
            return matrix_scaling.results(
                row_sums=r,
                col_sums=r.sum(keepdims=True),
                log_kernel=array([[0.1], [0.3]]),
            )

        rows = array([[0.2, 0.8], [0.3, 0.2]])
        result = jax.jit(jax.vmap(evaluate))(rows)
        np.testing.assert_array_equal(result.status, [stx.Status.OK, stx.Status.OK])
        np.testing.assert_allclose(result.value.log_u, np.log(rows) - [0.1, 0.3])
        np.testing.assert_allclose(
            jax.grad(lambda r: evaluate(r).value.log_u.sum())(rows[0]), 1 / rows[0]
        )


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_failed_solves_guard_derivatives(backend):
    with arrays(backend) as (xp, array):

        def objective(t, short):
            opts = (
                dict(max_iterations=1)
                if short
                else dict(
                    derivative_method=stx.methods.CG(
                        max_iterations=1, preconditioner=None, rtol=1e-14
                    ),
                )
            )
            ans = matrix_scaling(
                row_sums=array(R),
                col_sums=array(C),
                log_kernel=t * array(np.log(P)),
                rtol=1e-12,
                **opts,
            )
            return ans.log_u.sum()

        for short in (False, True):
            t = array(0.4)
            if backend == "jax":
                tangent = jax.jvp(lambda t: objective(t, short), (t,), (array(1.0),))[1]
                reverse = jax.grad(lambda t: objective(t, short))(t)
            else:
                tangent = xp.func.jvp(lambda t: objective(t, short), (t,), (array(1.0),))[1]
                t.requires_grad_()
                (reverse,) = xp.autograd.grad(objective(t, short), (t,))
            assert xp.isnan(tangent) and xp.isnan(reverse)


def test_cold_kernel_crossing_and_gmres_derivative():
    # exp(-cost/epsilon) rounds to the identity, which cannot transfer 0.22 units
    # across its off-diagonal. In log space the required entry survives.
    with arrays("jax") as (_, array):
        cost = array([[0.0, 1.2], [0.85, 0.0]])
        rows, cols = array([0.62, 0.38]), array([0.4, 0.6])

        def evaluate(scale):
            return matrix_scaling.results(
                row_sums=rows,
                col_sums=cols,
                log_kernel=-scale * cost / 1e-3,
                rtol=3e-13,
                max_iterations=4000,
                derivative_method=stx.methods.GMRES(preconditioner=None, restart=3, rtol=1e-12),
            )

        result = jax.jit(evaluate)(array(1.0))
        assert result.ok
        assert result.value.iterations > 1000
        np.testing.assert_allclose(
            result.value.matvec(jnp.eye(2)), [[0.4, 0.22], [0.0, 0.38]], atol=3e-13
        )

        def free_potential(scale):
            return evaluate(scale).value.log_v[1]

        fd = (free_potential(1.00001) - free_potential(0.99999)) / 2e-5
        np.testing.assert_allclose(jax.jit(jax.grad(free_potential))(1.0), fd, atol=1e-6)
        np.testing.assert_allclose(fd, 1200.0, atol=1e-6)


@pytest.mark.parametrize("kind", ["low_rank", "circulant", "sparse"])
def test_positive_structured_actions(kind):
    with arrays("numpy"):
        if kind == "low_rank":
            L = np.array([[0.4, 0.6], [0.1, 0.9], [0.2, 0.4]])
            op, matrix = stx.low_rank(L), L @ L.T
        elif kind == "circulant":
            first = np.array([0.25, 0.5, 1.0])
            op, matrix = (
                stx.circulant(first),
                np.stack([np.roll(first, j) for j in range(3)], axis=1),
            )
        else:
            matrix = np.arange(1.0, 10.0).reshape(3, 3)
            i, j = np.indices(matrix.shape)
            op = stx.sparse(matrix.ravel(), i.ravel(), j.ravel(), matrix.shape)
        u, v = np.array([1.3, 1.5, 0.4]), np.array([1.0, 0.3, 2.2])
        expected = u[:, None] * matrix * v
        sol = matrix_scaling(
            expected.sum(axis=1), expected.sum(axis=0), kernel=op, rtol=1e-12, errors="raise"
        )
        np.testing.assert_allclose(sol.u, u, atol=1e-10)
        np.testing.assert_allclose(sol.v, v, atol=1e-10)
        np.testing.assert_allclose(
            sol.matvec(np.arange(3.0)), expected @ np.arange(3.0), atol=1e-10
        )


@pytest.mark.parametrize("logarithmic", [True, False])
def test_numpy_explicit_derivatives(logarithmic):
    with arrays("numpy"):
        K = np.array([[0.3, 0.9, 1.8], [0.8, 0.2, 0.5]])
        dK = np.array([[0.04, -0.03, 0.02], [0.01, 0.01, -0.02]])
        dr, dc = np.array([0.03, 0.05]), np.array([0.01, 0.04, 0.03])
        a, b = [0.5, -0.2], [0.3, -0.2, 0.6]
        a, b = np.array(a), np.array(b)

        def at(t):
            kernel = K * np.exp(t * dK) if logarithmic else K + t * dK
            return matrix_scaling(
                R + t * dr,
                C + t * dc,
                kernel=stx.dense(kernel),
                rtol=1e-14,
                derivative_method=stx.methods.CG(preconditioner=None, rtol=1e-13),
                errors="raise",
            )

        h = 1e-5
        pos, neg, sol = at(h), at(-h), at(0)
        opts = dict(log_kernel_tangent=dK) if logarithmic else dict(kernel_tangent=stx.dense(dK))
        df, dg = sol.potential_jvp(dr, dc, **opts)
        np.testing.assert_allclose(df, (pos.log_u - neg.log_u) / (2 * h), atol=2e-10)
        np.testing.assert_allclose(dg, (pos.log_v - neg.log_v) / (2 * h), atol=2e-10)
        gr, gc, gk = sol.potential_vjp(a, b, logarithmic=logarithmic)
        gradient = stx.compute(stx.apply(gk, np.eye(3)))
        np.testing.assert_allclose(
            gr @ dr + gc @ dc + np.sum(gradient * dK), a @ df + b @ dg, atol=1e-12
        )


def test_operator_rescales_before_applying_near_overflow():
    with arrays("numpy"):
        entries = np.array([[1.1, 1.2, 1.3], [1.0, 0.9, 1.1]])
        expected = entries * np.array([0.2, 0.4])[:, None]
        kernel = stx.dense(entries * 1e308)
        with np.errstate(over="raise"):
            sol = matrix_scaling(
                expected.sum(axis=1),
                expected.sum(axis=0),
                kernel=kernel,
                rtol=1e-12,
                errors="raise",
            )
            np.testing.assert_allclose(sol.matvec(np.ones(3)), expected.sum(axis=1), atol=2e-12)


def test_signed_structured_kernel_with_positive_marginals():
    with arrays("numpy"):
        kernel = stx.low_rank(np.array([[2.0, 0.0], [-0.5, 2.0]]))
        result = matrix_scaling.results(np.array([3.0, 3.25]), np.array([3.0, 3.25]), kernel=kernel)
        assert result.status == stx.Status.VIOLATED


def test_float32_default_and_direct_marginal_sensitivities():
    with arrays("numpy"):
        rows, cols = R.astype(np.float32), C.astype(np.float32)
        kernel = stx.dense(np.array([[0.4, 0.9, 0.3], [0.2, 0.1, 0.5]], dtype=np.float32))
        sol = matrix_scaling(rows, cols, kernel=kernel, derivative_method="direct", errors="raise")
        dr = np.array([0.3, -0.3], dtype=np.float32)
        dc = np.zeros_like(cols)
        df, dg = sol.potential_jvp(dr, dc)
        plan = sol.matvec(np.eye(3, dtype=np.float32))
        weighted = (df[:, None] + dg) * plan
        np.testing.assert_allclose(weighted.sum(axis=1), dr, atol=3e-6)
        np.testing.assert_allclose(weighted.sum(axis=0), dc, atol=3e-6)
        dc[0] = 1
        with pytest.raises(stx.NumericalError, match="equal total mass"):
            sol.potential_jvp(dr, dc)


@pytest.mark.parametrize(
    "options", [{"rules": stx.rules.Rules(())}, {"limits": stx.Limits(max_flops=0)}]
)
def test_scaling_uses_caller_planning_options(options):
    with arrays("numpy"), pytest.raises(stx.PlanningError):
        matrix_scaling(R, C, kernel=stx.dense(P), **options)


@pytest.mark.parametrize("code", (stx.Status.NOT_CONVERGED, stx.Status.UNRESOLVED))
def test_scaling_preserves_failed_kernel_status(backend, code):
    with stx.use_backend(backend.name):
        k = stx.dense(backend.array(np.ones((2, 2))))
        result = matrix_scaling.results(
            kernel=stx.operators.Factored(k, k, backend.array(np.array(code, dtype=np.int32))),
            row_sums=backend.array(np.ones(2)),
            col_sums=backend.array(np.ones(2)),
        )
        assert result.status == code


@pytest.mark.parametrize("kind", ["dense", "log", "circulant"])
def test_numpy_marginals_default_jax(kind):
    rows = np.arange(1.0, 5.0)
    if kind == "circulant":
        cols = np.full(4, 2.5)
        options = dict(kernel=stx.circulant(np.array([2.0, 1.0, 1.0, 1.0])))
    else:
        cols = np.full(5, 2.0)
        kernel = np.arange(1.0, 21.0).reshape(4, 5)
        if kind == "dense":
            options = dict(kernel=stx.dense(kernel))
        else:
            options = dict(log_kernel=np.log(kernel))
    result = matrix_scaling.results(rows, cols, **options, rtol=1e-12)
    assert result.ok
    assert isinstance(result.value.log_u, jax.Array)
    np.testing.assert_allclose(result.value.matvec(np.ones_like(cols)), rows, rtol=1e-11)
    np.testing.assert_allclose(result.value.rmatvec(np.ones_like(rows)), cols, rtol=1e-11)
