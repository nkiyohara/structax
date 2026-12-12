"""Experiments at the planning and backend boundaries."""

import numpy as np
import pytest

import structax as stx
from structax.api.experimental import plan

LIMITS = stx.Limits(max_dense_entries=0, max_column_loops=0)


def query(d, b):
    return stx.solve(stx.diag(d, stx.positive_definite), b)


def test_forward_does_not_build_reverse_and_joint_uses_actual_slots():
    with stx.use_backend("numpy"):
        d = np.arange(1.0, 5.0)
        b = np.ones_like(d)
        q = query(d, b)
        trial = plan(q, arguments=(d, b), limits=LIMITS)
        assert trial.backward is None and "_compiled" not in vars(trial.plan._reverse)
        prices = []
        for wrt, slots in ((None, (0, 1)), ((0,), (0,)), ((1,), (1,))):
            trial = plan(q, arguments=(d, b), optimize="joint", wrt=wrt, limits=LIMITS)
            assert trial.objective.selected == slots
            assert "slots=" + str(list(slots)) in trial.explain()
            np.testing.assert_allclose(trial.plan(q), b / d)
            prices.append(int(trial.backward.flops))
        assert prices[0] > max(prices[1:]) > 0


def test_transforms_aliases_and_unknowns_are_distinct_from_deduplication():
    with stx.use_backend("numpy"):
        t = np.arange(4.0)
        b = np.ones_like(t)
        d = np.exp(t)
        e = d + b

        def trial(a, derived, *, wrt=(1,)):
            return plan(
                query(a, b),
                arguments=({"theta": t}, b),
                derived=derived,
                optimize="joint",
                wrt=wrt,
                limits=LIMITS,
            )

        assert trial(d, [(d, (t,))]).objective.selected == (1,)
        assert trial(e, [(d, (t,)), (e, (d, b))]).objective.selected == (0, 1)
        assert trial(d, [(d, ())], wrt=(0,)).objective.selected == ()
        opaque = trial(d, [])
        assert opaque.objective.selected == (0, 1)
        assert "opaque (widened)" in opaque.explain()
        alias = plan(query(b, b), arguments=(b, b), optimize="joint", wrt=(1,), limits=LIMITS)
        assert alias.objective.selected == (0,)
        assert alias.objective.origins[0].arguments == {0, 1}


def _symbolic_solve(jax, seen):
    @jax.custom_jvp
    def solve(d, b):
        return stx.compute(query(d, b), limits=LIMITS)

    def derivative(args, directions):
        active = tuple(
            i
            for i, v in enumerate(directions)
            if not isinstance(v, jax.custom_derivatives.SymbolicZero)
        )

        # Bind inside jvp. Repeated concrete inputs can acquire different tangents.
        def evaluate(*inputs):
            q = query(*inputs)
            trial = plan(q, arguments=inputs, optimize="joint", wrt=active, limits=LIMITS)
            seen.append(trial.objective.selected)
            return trial.plan(q)

        tangents = tuple(
            v if i in active else jax.numpy.zeros_like(args[i]) for i, v in enumerate(directions)
        )
        return jax.jvp(evaluate, args, tangents)

    solve.defjvp(derivative, symbolic_zeros=True)
    return solve


@pytest.mark.parametrize("order", ["grad", "jit-grad", "grad-jit", "vmap-grad", "grad-vmap"])
@pytest.mark.parametrize("shared", [False, True])
def test_symbolic_zeros_at_builder_boundary(order, shared):
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    d = jnp.arange(1.0, 5.0)
    if "vmap" in order:
        d = jnp.stack((d, 2 * d))
    # The same array can fill two independently differentiable argument positions.
    b = d if shared else jnp.ones_like(d)
    seen = []
    solve = _symbolic_solve(jax, seen)

    def loss(d, b):
        return solve(d, b).sum()

    with stx.use_backend("jax"):
        for indices in ((0,), (1,), (0, 1)):
            seen.clear()
            grad = jax.grad(loss, argnums=indices)
            if order == "jit-grad":
                grad = jax.jit(grad)
            elif order == "grad-jit":
                grad = jax.grad(jax.jit(loss), argnums=indices)
            elif order == "vmap-grad":
                grad = jax.vmap(grad)
            elif order == "grad-vmap":
                grad = jax.grad(lambda d, b: jax.vmap(loss)(d, b).sum(), argnums=indices)
            actual = grad(d, b)
            assert set(seen) == {indices}
            for value, i in zip(actual, indices, strict=True):
                np.testing.assert_allclose(value, (-b / d**2, 1 / d)[i], rtol=1e-5)


def test_symbolic_zeros_preserve_live_zero_tangents_and_shared_gradients():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    d = jnp.arange(1.0, 5.0)
    seen = []
    solve = _symbolic_solve(jax, seen)
    with stx.use_backend("jax"):
        _, tangent = jax.jvp(solve, (d, d), (jnp.zeros_like(d), d))
        assert seen[-1] == (0, 1)
        np.testing.assert_allclose(tangent, 1, rtol=1e-5)
        # Differentiating one variable used in both positions must sum both contributions.
        grad = jax.grad(lambda x: solve(x, x).sum())(d)
        np.testing.assert_allclose(grad, 0, atol=1e-6)


def test_positive_diagonal_logdet_hvp_crosses_the_plan_primitive():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    with stx.use_backend("jax"):
        sizes = []
        for n in (8, 128):
            d = jnp.arange(1.0, n + 1.0)
            v = jnp.sin(d)
            p = stx.plan(stx.logdet(stx.diag(d, stx.positive_definite)), limits=LIMITS)
            call = p.backend.implicit(
                p._primal, vjp=p._backward, jvp=p._tangent, linearize_pullback=True
            )

            def loss(x, call=call):
                return call(x)[0][0][0]

            def hvp(x, w, loss=loss):
                return jax.jvp(jax.grad(loss), (x,), (w,))[1]

            np.testing.assert_allclose(jax.jit(hvp)(d, v), -v / d**2, rtol=2e-5)
            lowered = jax.jit(hvp).lower(d, v)
            sizes.append(lowered.cost_analysis()["flops"])
        assert 12 < sizes[1] / sizes[0] < 18


@pytest.mark.torch
def test_torch_higher_order_boundary():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        d = torch.arange(1.0, 5.0, requires_grad=True)

        def loss(x):
            return stx.compute(stx.logdet(stx.diag(x, stx.positive_definite)), limits=LIMITS)

        torch.testing.assert_close(torch.autograd.grad(loss(d), d)[0], 1 / d)
        with pytest.raises(stx.Unsupported, match="second derivatives"):
            torch.autograd.functional.hvp(loss, d, d, strict=True)
