"""Second variations of real scalar objectives at the public query boundary."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.families.block_banded import block_tridiagonal
from structax.ir.program import column_loops

PD = stx.positive_definite
LIMITS = stx.Limits(max_dense_entries=0, max_column_loops=0)


def _hvp(f, x, v):
    return jax.jvp(jax.grad(f), (x,), (v,))[1]


def _log(d):
    return stx.logdet(stx.diag(d, PD))


@pytest.mark.parametrize("optimize", ["forward", "joint"])
def test_linear_diagonal(optimize):
    def f(d):
        return stx.compute(_log(d), limits=LIMITS, optimize=optimize)

    def run(d, v):
        return _hvp(f, d, v)

    with stx.use_backend("jax"):
        measured = []
        for n in (16, 256):
            d = jnp.arange(1.0, n + 1.0)
            v = jnp.sin(d)
            np.testing.assert_allclose(jax.jit(run)(d, v), -v / d**2, rtol=1e-12)
            graph = jax.make_jaxpr(run)(d, v).jaxpr
            assert max(np.prod(out.aval.shape) for eq in graph.eqns for out in eq.outvars) <= n
            actual = jax.jit(run).lower(d, v).cost_analysis()["flops"]
            p = stx.plan(_log(d), limits=LIMITS, optimize=optimize)
            cost = p.cost(derivative="hvp")
            work = cost.queries["HVP sweeps (estimate)"]
            measured.append([actual, float(work.flops), float(work.stored_entries)])
            h = p.cost(derivative="hessian")
            assert int(h.queries["Hessian output"].stored_entries) == n * n
            assert h.queries["HVP sweeps (estimate)"].flops == n * work.flops
            assert "Hessian output" in p.explain(derivative="hessian")
            assert "HVP" in stx.explain(_log(d), derivative="hvp")
        ratio = np.divide(*reversed(measured))
        assert np.all(ratio > 12)
        assert np.all(ratio < 18)


def test_joint_prices_do_not_restrict_mixed_derivatives():
    def build(d, b):
        return stx.solve(stx.diag(d), b)

    with stx.use_backend("jax"):
        x = jnp.arange(2.0, 6.0)
        v = jnp.cos(x)
        builder = stx.compute(build, optimize="joint", argnums=1)

        def bound(d, b):
            return stx.compute(build(d, b), optimize="joint", wrt=(b,))

        for call in (builder, bound):

            def loss(d, call=call):
                return jnp.sum(call(d, x) ** 2)

            np.testing.assert_allclose(_hvp(loss, x, v), 6 * v / x**2, rtol=1e-12)


@pytest.mark.parametrize("kind", ["banded", "block", "sparse"])
def test_selected_inverse(kind):
    n = 6
    with stx.use_backend("jax"):
        d = jnp.arange(2.0, n + 2.0)
        e = jnp.full(n - 1, 0.125)
        v = jnp.sin(d)

        def query(x):
            if kind == "banded":
                a = stx.banded((x, e, e), (0, -1, 1), PD)
            elif kind == "block":
                blocks = jax.vmap(jnp.diag)(x.reshape(-1, 2))
                blocks = blocks + jnp.array([[0.0, 0.125], [0.125, 0.0]])
                off = jnp.tile(jnp.array([[0.0, 0.125], [0.0, 0.0]]), (2, 1, 1))
                a = block_tridiagonal(blocks, off, None, PD)
            else:
                rows = (*range(n), *range(n - 1), *range(1, n))
                cols = (*range(n), *range(1, n), *range(n - 1))
                a = stx.sparsity.static_sparse(jnp.concatenate((x, e, e)), rows, cols, (n, n), PD)
            return stx.logdet(a)

        def f(x):
            return stx.compute(query(x), limits=LIMITS)

        p = stx.plan(query(d), limits=LIMITS)
        for program in (p._reverse.scalar_program, p._second.scalar_program):
            assert column_loops(program) == 0
            assert all("cholesky" not in i.op for i in program.body)
        a = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
        inverse = np.linalg.inv(a)
        np.testing.assert_allclose(_hvp(f, d, v), -(inverse**2) @ v, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kind", ["woodbury", "kron", "repeated"])
def test_jacobi(kind):
    with stx.use_backend("jax"):
        x = jnp.arange(2.0, 7.0)
        v = jnp.sin(x)

        def f(d):
            if kind == "woodbury":
                u = stx.dense((d * 0.2)[:, None])
                a = stx.assume(stx.diag(d, PD) + u @ u.T, PD)
            elif kind == "kron":
                a = stx.kron(stx.diag(d, PD), stx.diag(d[:2], PD))
            else:
                a = stx.dense(jnp.diag(d - x + 3), PD)
            return stx.compute(stx.logdet(a))

        def ref(d):
            if kind == "woodbury":
                a = jnp.diag(d) + jnp.outer(0.2 * d, 0.2 * d)
            elif kind == "kron":
                a = jnp.kron(jnp.diag(d), jnp.diag(d[:2]))
            else:
                a = jnp.diag(d - x + 3)
            return jnp.linalg.slogdet(a)[1]

        h = jax.hessian(f)(x)
        np.testing.assert_allclose(h, jax.hessian(ref)(x), rtol=1e-10, atol=1e-12)
        delta = 1e-5
        fd = (jax.grad(ref)(x + delta * v) - jax.grad(ref)(x - delta * v)) / (2 * delta)
        np.testing.assert_allclose(_hvp(f, x, v), fd, rtol=1e-7, atol=1e-10)


def test_failure_isolation():
    with stx.use_backend("jax"):

        def loss(d):
            return stx.compute(_log(d), errors="nan")

        x = jnp.array([[1.0, 2.0], [0.0, 2.0], [-1.0, 2.0]])
        for bad in x[1:]:
            assert int(stx.results(_log(bad)).status) != 0
        hv = jax.jit(jax.vmap(lambda d: _hvp(loss, d, jnp.ones_like(d))))(x)
        np.testing.assert_allclose(hv[0], [-1.0, -0.25])
        assert jnp.isnan(hv[1:]).all()


def test_gauge_sensitive_refusal():
    with stx.use_backend("jax"):

        def f(x):
            return stx.compute(stx.eigvals(stx.dense(jnp.diag(x), stx.hermitian)))[0]

        x = jnp.ones(3)
        with pytest.raises(stx.Unsupported, match="second derivatives"):
            _hvp(f, x, x)


@pytest.mark.torch
@pytest.mark.parametrize("compiler", ["eager", "aot_eager"])
def test_torch_scalar_double_backward(compiler):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        x = torch.arange(1.0, 5.0, dtype=torch.float64, requires_grad=True)
        v = torch.cos(x.detach())
        p = stx.plan(_log(x))
        y = p(_log(x))
        (g,) = torch.autograd.grad(y, x, create_graph=True)
        (hv,) = torch.autograd.grad(g, x, v)
        torch.testing.assert_close(hv, -v / x**2)
        compiled = p.compile(backend=compiler, fullgraph=True)
        torch.testing.assert_close(torch.autograd.grad(compiled(_log(x)), x)[0], 1 / x)
        with pytest.raises(stx.Unsupported, match="second derivatives"):
            torch.autograd.grad(compiled(_log(x)), x, create_graph=True)


def test_scalar_mixed_jvp():
    with stx.use_backend("jax"):
        d = jnp.arange(1.0, 6.0)
        v = jnp.cos(d)

        def tangent(x):
            return jax.jvp(lambda y: stx.compute(_log(y)), (x,), (v,))[1]

        np.testing.assert_allclose(jax.jvp(tangent, (d,), (d,))[1], -jnp.sum(v / d), rtol=1e-12)


@pytest.mark.parametrize("kind", ["woodbury", "kron"])
def test_solve_mixed_action(kind):
    with stx.use_backend("jax"):
        x = jnp.arange(1.0, 5.0)
        b = jnp.sin(x)

        def f(d):
            if kind == "kron":
                a = stx.kron(stx.diag(d[:2]), stx.diag(d[2:]))
            else:
                a = stx.diag(d, PD) + stx.low_rank((0.2 * d)[:, None])
            return jnp.sum(stx.compute(stx.solve(a, b)) ** 2)

        def ref(d):
            if kind == "kron":
                a = jnp.kron(jnp.diag(d[:2]), jnp.diag(d[2:]))
            else:
                a = jnp.diag(d) + jnp.outer(0.2 * d, 0.2 * d)
            return jnp.sum(jnp.linalg.solve(a, b) ** 2)

        np.testing.assert_allclose(_hvp(f, x, b), _hvp(ref, x, b), rtol=1e-10, atol=1e-12)


def test_zero_seed_has_nonzero_change():
    with stx.use_backend("jax"):

        def loss(d):
            return stx.compute(_log(d)) ** 2

        x = jnp.ones(3)
        np.testing.assert_allclose(_hvp(loss, x, x), jnp.full_like(x, 6.0), rtol=1e-12)


def test_failed_rhs_isolated_in_hvp():
    with stx.use_backend("jax"):
        b = jnp.array([[1.0, jnp.nan], [2.0, 1.0]])
        d = jnp.array([2.0, 3.0])

        def loss(x):
            return stx.compute(stx.solve(stx.diag(x), b), errors="nan")[:, 0].sum()

        np.testing.assert_allclose(_hvp(loss, d, d), 2 * b[:, 0] / d**2, rtol=1e-12)


@pytest.mark.parametrize("kind", ["woodbury", "kron"])
def test_structured_hvp_storage(kind):
    with stx.use_backend("jax"):

        def loss(x):
            a = stx.diag(x, PD)
            if kind == "woodbury":
                a = a + stx.low_rank(jnp.stack((x, jnp.sqrt(x)), axis=1))
            else:
                a = stx.kron(a, stx.diag(x + 1, PD))
            return stx.compute(stx.logdet(a))

        def run(x, v):
            return _hvp(loss, x, v)

        flops = []
        for n in (12, 96):
            x = jnp.arange(1.0, n + 1.0)
            graph = jax.make_jaxpr(run)(x, x).jaxpr
            assert max(np.prod(out.aval.shape) for eq in graph.eqns for out in eq.outvars) <= 2 * n
            flops.append(jax.jit(run).lower(x, x).cost_analysis()["flops"])
        assert 6 < flops[1] / flops[0] < 10


@pytest.mark.parametrize("kind", ["logdet", "logabsdet"])
@pytest.mark.parametrize("small", [2.0**-30, 2.0**-54, 1e-6, 1e-8, 1e-12, 1e-200])
def test_woodbury_small_pivot(kind, small):
    with stx.use_backend("jax"):
        if small in (2.0**-30, 2.0**-54):
            d = jnp.array([small, 1.0, 1.0, 1.0])
            u = jnp.eye(4, 1)
            v = u[:, 0]
        else:
            d = jnp.array([small, 2.0, 3.0, 4.0])
            u = jnp.array([[1.0], [0.5], [-0.3], [0.8]])
            v = jnp.ones_like(d)

        def f(x):
            if kind == "logdet":
                q = stx.logdet(stx.assume(stx.diag(x) + stx.low_rank(u), PD))
            else:
                q = stx.logabsdet(stx.diag(x) + stx.dense(u) @ stx.dense(u.T))
            return stx.compute(q, limits=stx.Limits(max_dense_entries=16))

        def reference(x):
            return jnp.linalg.slogdet(jnp.diag(x) + u @ u.T)[1]

        np.testing.assert_allclose(_hvp(f, d, v), _hvp(reference, d, v), rtol=1e-12, atol=1e-14)


def test_banded_hvp_linear_work():
    def run(d, v):
        e = jnp.full(d.size - 1, 0.1)

        def f(x):
            return stx.compute(stx.logdet(stx.banded((x, e, e), (0, -1, 1), PD)))

        return _hvp(f, d, v)

    with stx.use_backend("jax"):
        flops = []
        pads = []
        for n in (16, 128):
            d = jnp.arange(2.0, n + 2)
            args = (d, jnp.cos(d))
            flops.append(jax.jit(run).lower(*args).cost_analysis()["flops"])
            graph = jax.make_jaxpr(run)(*args).jaxpr
            pads.append(
                sum(
                    np.prod(out.aval.shape)
                    for eq in graph.eqns
                    if eq.primitive.name == "pad"
                    for out in eq.outvars
                )
            )
        assert 5 < flops[1] / flops[0] < 10
        assert pads[1] <= 10 * pads[0]


def _general_band(d):
    return stx.banded((jnp.full(d.size - 1, 0.5), d, -jnp.ones(d.size - 1)), (-1, 0, 1))


@pytest.mark.parametrize("kind", ["diagonal", "trace"])
def test_general_band_inverse_hessian(kind):
    def f(d):
        inverse = stx.inv(_general_band(d))
        query = stx.trace(inverse) if kind == "trace" else stx.diagonal(inverse)
        return jnp.sum(stx.compute(query, limits=LIMITS) ** 2)

    def reference(d):
        n = d.size
        inverse = jnp.linalg.inv(jnp.diag(d) + 0.5 * jnp.eye(n, k=-1) - jnp.eye(n, k=1))
        entries = jnp.trace(inverse) if kind == "trace" else jnp.diag(inverse)
        return jnp.sum(entries**2)

    with stx.use_backend("jax"):
        # An indefinite diagonal, so that no positive definite rule applies.
        d = jnp.array([2.0, -1.5, 0.1, 3.0, -2.0, 1.0])
        expected = jax.hessian(reference)(d)
        np.testing.assert_allclose(jax.hessian(f)(d), expected, rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(_hvp(f, d, d), expected @ d, rtol=1e-9, atol=1e-11)


def test_general_band_inverse_failure_isolation():
    def f(d):
        query = stx.diagonal(stx.inv(_general_band(d)))
        return jnp.sum(stx.compute(query, errors="nan", limits=LIMITS) ** 2)

    with stx.use_backend("jax"):
        good = jnp.array([2.0, -1.5, 3.0])
        # det = d₀ d₁ d₂ + (d₀ + d₂) / 2, so a zero diagonal of odd length is singular.
        points = jnp.stack((good, jnp.zeros(3), jnp.array([1.0, -1.0, 1.0])))
        gradients = jax.jit(jax.vmap(jax.grad(f)))(points)
        products = jax.jit(jax.vmap(lambda d: _hvp(f, d, jnp.ones(3))))(points)
        assert jnp.isfinite(gradients[0]).all() and jnp.isfinite(products[0]).all()
        assert jnp.isnan(gradients[1:]).all() and jnp.isnan(products[1:]).all()


def test_reverse_over_reverse_boundary():
    def loss(x):
        y = stx.compute(stx.solve(stx.dense(jnp.diag(x)), jnp.ones_like(x)))
        return (y**2).sum()

    with stx.use_backend("jax"):
        d = jnp.arange(2.0, 6.0)
        with pytest.raises(stx.Unsupported, match="reverse-over-reverse"):
            jax.jacrev(jax.grad(loss))(d)
        np.testing.assert_allclose(jax.hessian(loss)(d), jnp.diag(6 / d**4), rtol=1e-12)
        h = jax.jacrev(jax.grad(lambda x: stx.compute(_log(x))))(d)
        np.testing.assert_allclose(h, jnp.diag(-1 / d**2), rtol=1e-12)


def test_batch_hessian():
    def loss(x):
        return stx.compute(stx.batch(_log, x)).sum()

    with stx.use_backend("jax"):
        d = jnp.arange(2.0, 14.0).reshape(3, 4)
        v = jnp.cos(d)
        np.testing.assert_allclose(_hvp(loss, d, v), -v / d**2, rtol=1e-12)
        h = jax.hessian(loss)(d)
        np.testing.assert_allclose(h.reshape(12, 12), jnp.diag(-1 / d.ravel() ** 2), rtol=1e-12)
        query = stx.batch(_log, d)
        cost = stx.cost(query, derivative="hessian")
        assert int(cost.queries["Hessian output"].stored_entries) == h.size
        assert "Hessian output" in stx.explain(query, derivative="hessian")


@pytest.mark.parametrize("compiled", [False, True])
def test_woodbury_small_pivot_changing_seed(compiled):
    with stx.use_backend("jax"):
        u = jnp.eye(4, 1)
        d = jnp.array([2.0**-54, 1.0, 1.0, 1.0])
        v = u[:, 0]

        def f(x):
            return stx.compute(stx.logdet(stx.assume(stx.diag(x) + stx.low_rank(u), PD)))

        def run(x, direction):
            return (
                jax.grad(f)(x),
                jax.jvp(f, (x,), (direction,))[1],
                _hvp(lambda y: 0.5 * f(y) ** 2, x, direction),
            )

        grad, tangent, hvp = (jax.jit(run) if compiled else run)(d, v)
        np.testing.assert_allclose(grad, jnp.ones_like(d), rtol=1e-12)
        np.testing.assert_allclose(tangent, 1.0, rtol=1e-12)
        np.testing.assert_allclose(hvp, jnp.ones_like(d), rtol=1e-12)


@pytest.mark.parametrize("kind, pivot", [("diagonal", -1.0), ("diagonal", 0.0), ("woodbury", 0.0)])
def test_reverse_hessian_failure(kind, pivot):
    with stx.use_backend("jax"):
        u = jnp.eye(4, 1)
        d = jnp.array([pivot, 1.0, 1.0, 1.0])

        def f(x):
            if kind == "woodbury":
                q = stx.logabsdet(stx.diag(x) + stx.dense(u) @ stx.dense(u.T))
            else:
                q = _log(x)
            return stx.compute(q, errors="nan")

        assert jnp.isnan(f(d))
        assert jnp.isnan(jax.jacrev(jax.grad(f))(d)).all()


def test_banded_reverse_hessian_refusal():
    with stx.use_backend("jax"):
        d = jnp.arange(2.0, 7.0)

        def f(e):
            return stx.compute(stx.logdet(stx.banded((d, e, e), (0, -1, 1), PD)))

        e = jnp.full(4, 0.1)
        with pytest.raises(stx.Unsupported, match="reverse-over-reverse"):
            jax.jacrev(jax.grad(f))(e)
        assert jnp.isfinite(jax.hessian(f)(e)).all()


@pytest.mark.parametrize("pivot", [1e-12, 2.0**-54, 1e-200])
def test_rank_two_changing_seed(pivot):
    rng = np.random.default_rng(1)
    rng.normal(size=(4, 1))
    with stx.use_backend("jax"):
        u = jnp.asarray(rng.normal(size=(4, 2)))
        d = jnp.array([pivot, 1.0, 1.5, 2.0])

        def f(x):
            return stx.compute(stx.logdet(stx.assume(stx.diag(x) + stx.low_rank(u), PD)))

        def reference(x):
            return jnp.linalg.slogdet(jnp.diag(x) + u @ u.T)[1]

        def loss(x):
            return 0.5 * f(x) ** 2

        def dense_loss(x):
            return 0.5 * reference(x) ** 2

        np.testing.assert_allclose(f(d), reference(d), rtol=1e-12)
        np.testing.assert_allclose(jax.grad(f)(d), jax.grad(reference)(d), rtol=1e-12)
        for v in (jnp.eye(4)[0], jnp.asarray(rng.normal(size=4))):
            np.testing.assert_allclose(
                _hvp(loss, d, v), _hvp(dense_loss, d, v), rtol=1e-12, atol=1e-13
            )
        np.testing.assert_allclose(
            jax.hessian(loss)(d), jax.hessian(dense_loss)(d), rtol=1e-12, atol=1e-13
        )


@pytest.mark.parametrize("kind", ["logdet", "logabsdet"])
def test_reverse_hessian_changing_seed(kind):
    with stx.use_backend("jax"):
        u = jnp.array([[1.0], [0.5], [-0.3], [0.8]])
        d = jnp.array([0.5, 1.0, 1.5, 2.0])

        def loss(x):
            if kind == "logdet":
                query = stx.logdet(stx.assume(stx.diag(x) + stx.low_rank(u), PD))
            else:
                query = stx.logabsdet(stx.diag(x) + stx.dense(u) @ stx.dense(u.T))
            return 0.5 * stx.compute(query) ** 2

        def reference(x):
            return 0.5 * jnp.linalg.slogdet(jnp.diag(x) + u @ u.T)[1] ** 2

        np.testing.assert_allclose(
            jax.jacrev(jax.grad(loss))(d), jax.hessian(reference)(d), rtol=1e-12, atol=1e-13
        )


@pytest.mark.parametrize("rank", [1, 2])
def test_shared_gram_high_leverage(rank):
    with stx.use_backend("jax"):
        d = jnp.array([2.0**-54, 1.0, 1.5, 2.0])
        u = jnp.array([[1.0, 0.0], [0.5, 1.0], [-0.3, 0.4], [0.8, 0.2]])[:, :rank]

        def f(x, basis):
            return stx.compute(stx.logdet(stx.diag(x, PD) + stx.low_rank(basis)))

        def dense(x, basis):
            return jnp.linalg.slogdet(jnp.diag(x) + basis @ basis.T)[1]

        expected = jax.grad(dense, (0, 1))(d, u)
        actual = jax.grad(f, (0, 1))(d, u)
        for left, right in zip(actual, expected, strict=True):
            np.testing.assert_allclose(left, right, rtol=1e-12, atol=1e-13)
        directions = (jnp.eye(4)[0], jnp.cos(u))
        np.testing.assert_allclose(
            jax.jvp(f, (d, u), directions)[1],
            jax.jvp(dense, (d, u), directions)[1],
            rtol=1e-12,
            atol=1e-13,
        )


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("pivot", [2.0**-54, 1e-200])
def test_shared_gram_two_small_pivots(pivot, compiled):
    with stx.use_backend("jax"):
        u = jnp.array([[1.0, 1.0], [1.0, -1.0], [0.0, 0.0], [0.0, 0.0]])
        d = jnp.array([pivot, pivot, 1.0, 1.0])
        v = jnp.eye(4)[0]

        def f(x):
            return stx.compute(stx.logdet(stx.diag(x, PD) + stx.low_rank(u)))

        def loss(x):
            return 0.5 * f(x) ** 2

        def run(x, direction):
            return (
                jax.grad(f)(x),
                jax.jvp(f, (x,), (direction,))[1],
                _hvp(loss, x, direction),
                jax.hessian(loss)(x),
                jax.jacrev(jax.grad(loss))(x),
            )

        grad, tangent, hvp, forward, reverse = (jax.jit(run) if compiled else run)(d, v)
        # U Uᵀ = diag(2,2,0,0). For L = f²/2, H(L) = ggᵀ + f H(f).
        entries = d + jnp.array([2.0, 2.0, 0.0, 0.0])
        g = 1 / entries
        h = jnp.outer(g, g) - jnp.log(entries).sum() * jnp.diag(g**2)
        np.testing.assert_allclose(grad, g, rtol=1e-12)
        np.testing.assert_allclose(tangent, g[0], rtol=1e-12)
        np.testing.assert_allclose(hvp, h @ v, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(forward, h, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(reverse, h, rtol=1e-12, atol=1e-13)
