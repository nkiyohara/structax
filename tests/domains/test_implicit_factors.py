"""Retained final factors and independently controlled implicit linear solves."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.implicit import find_root, roots


@pytest.mark.parametrize("at_root", [False, True])
def test_final_factor_reused_for_derivatives(autodiff_backend, at_root):
    backend = autodiff_backend.name
    array = autodiff_backend.array
    if backend == "torch":
        torch = pytest.importorskip("torch")
    matrix = array([[2.0, 0.2], [0.1, 3.0]])
    expected = array([0.4, -0.6])
    rhs = matrix @ expected + 0.1 * expected**3
    initial = expected if at_root else array([0.0, 0.0])

    def solve(p):
        def jacobian(x, p):
            diagonal = torch.diag(0.3 * x**2) if backend == "torch" else jnp.diag(0.3 * x**2)
            return stx.dense(matrix + diagonal)

        return find_root.results(
            lambda x, p: matrix @ x + 0.1 * x**3 - p,
            initial,
            p,
            jacobian=jacobian,
            limits=stx.Limits(max_dense_entries=4),
            atol=1e-12,
        )

    if backend == "jax":

        def with_aux(p):
            result = solve(p)
            return result.value, result.diagnostics.iterations

        # Eager control flow records every Newton step, including the final factor at the root.
        with jax.disable_jit(), stx.api.record_plans() as primal:
            eager = solve(rhs)
        value, pullback, iterations = jax.vjp(with_aux, rhs, has_aux=True)
        np.testing.assert_allclose(value, eager.value)
        assert iterations == eager.diagnostics.iterations
        with stx.api.record_plans() as reverse:
            first, second = (pullback(seed)[0] for seed in (jnp.ones(2), jnp.array([2.0, -1.0])))
        _, pushforward = jax.linearize(lambda p: solve(p).value, rhs)
        with stx.api.record_plans() as repeated:
            push = jax.jit(pushforward)
            dx, dy = push(jnp.ones(2)), push(jnp.array([2.0, -1.0]))
        assert all(call.cost.factor.flops == 0 for call in repeated.calls)
        assert repeated.calls
    else:
        rhs.requires_grad_()
        with stx.api.record_plans() as primal:
            answer = solve(rhs)
        iterations = answer.diagnostics.iterations
        seeds = torch.ones_like(rhs), rhs.new_tensor([2.0, -1.0])
        with stx.api.record_plans() as reverse:
            first = torch.autograd.grad(answer.value, rhs, seeds[0], retain_graph=True)[0]
            second = torch.autograd.grad(answer.value, rhs, seeds[1])[0]
        with stx.api.record_plans() as tangent:
            _, dx = torch.func.jvp(lambda p: solve(p).value, (rhs,), (seeds[0],))
        assert len(tangent.calls) == len(primal.calls) + 1
        assert [call.cost for call in tangent.calls[:-1]] == [call.cost for call in primal.calls]
        assert tangent.calls[-1].cost.factor.flops == 0
        _, dy = torch.func.jvp(lambda p: solve(p).value, (rhs,), (seeds[1],))

    assert int(iterations) == 0 if at_root else int(iterations) > 0
    assert len(primal.calls) == int(iterations) + 1
    for call in primal.calls:
        assert [rule.name for rule in call.plan.rules_used].count("lu") == 1
        assert call.cost.factor.flops > 0
    assert reverse.calls and not reverse.formed_dense_matrix
    assert all(call.cost.factor.flops == 0 for call in reverse.calls)
    reference = np.asarray(matrix) + np.diag(0.3 * np.asarray(expected) ** 2)
    for tangent, adjoint, seed in ((dx, first, [1.0, 1.0]), (dy, second, [2.0, -1.0])):
        np.testing.assert_allclose(to_host_array(tangent), np.linalg.solve(reference, seed))
        np.testing.assert_allclose(to_host_array(adjoint), np.linalg.solve(reference.T, seed))


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_derivative_method_tolerance_is_independent(monkeypatch, backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        array = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    else:
        array = jnp.asarray
    observed = []
    original = roots.linear_solve

    def solve_query(operator, rhs, **kwargs):
        observed.append(kwargs.get("method"))
        return original(operator, rhs, **kwargs)

    monkeypatch.setattr(roots, "linear_solve", solve_query)
    diagonal = array([2.0, 3.0, 5.0])
    p = array([1.0, 2.0, 3.0])
    derivative_method = stx.methods.GMRES(rtol=0.5, preconditioner=None)

    def solve(p):
        return find_root(
            lambda x, p: diagonal * x - p,
            array([0.0, 0.0, 0.0]),
            p,
            atol=1e-6,
            derivative_method=derivative_method,
            derivative_rtol=1e-12,
        )

    if backend == "jax":
        value, pullback = jax.vjp(solve, p)
        forward_methods = observed.copy()
        gradient = pullback(jnp.ones(3))[0]
        np.testing.assert_allclose(gradient, 1 / np.asarray(diagonal), atol=1e-12)
        _, tangent = jax.jvp(solve, (p,), (jnp.ones_like(p),))
        np.testing.assert_allclose(tangent, 1 / np.asarray(diagonal), atol=1e-12)
    else:
        with stx.use_backend("torch"):
            p.requires_grad_()
            value = solve(p)
            forward_methods = observed.copy()
            gradient = torch.autograd.grad(value.sum(), p)[0]
            torch.testing.assert_close(gradient, 1 / diagonal, atol=1e-12, rtol=0)
            _, tangent = torch.func.jvp(solve, (p,), (torch.ones_like(p),))
            torch.testing.assert_close(tangent, 1 / diagonal, atol=1e-12, rtol=0)
    assert forward_methods and all(method is None for method in forward_methods)
    selected = [method for method in observed if method is not None]
    assert selected and all(
        isinstance(method, stx.methods.GMRES) and method.rtol == 1e-12 for method in selected
    )
    assert derivative_method.rtol == 0.5  # The caller's method is immutable.


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_derivative_failure_preserves_primal_status(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        array = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    else:
        array = jnp.asarray
    diagonal = array([1.0, 2.0, 4.0])
    p, unused = array([1.0, 2.0, 4.0]), array(3.0)

    def solve(p, unused):
        return find_root.results(
            lambda x, p, unused: diagonal * x - p,
            array([1.0, 1.0, 1.0]),
            p,
            unused,
            derivative_method=stx.methods.GMRES(max_iterations=1, restart=1, preconditioner=None),
            derivative_rtol=1e-14,
        )

    if backend == "jax":
        answer = jax.jit(solve)(p, unused)
        grads = jax.grad(lambda p, u: solve(p, u).value.sum(), argnums=(0, 1))(p, unused)
        tangent = jax.jvp(lambda p: solve(p, unused).value, (p,), (jnp.ones_like(p),))[1]
        assert all(np.isnan(value).all() for value in (*grads, tangent))
    else:
        with stx.use_backend("torch"):
            p.requires_grad_()
            unused.requires_grad_()
            answer = solve(p, unused)
            grads = torch.autograd.grad(answer.value.sum(), (p, unused))
            tangent = torch.func.jvp(lambda p: solve(p, unused).value, (p,), (torch.ones_like(p),))[
                1
            ]
            assert all(value.isnan().all() for value in (*grads, tangent))
    assert answer.ok and answer.diagnostics.iterations == 0


@pytest.mark.parametrize("rtol", [-1, np.inf, np.nan])
def test_adjoint_tolerance_validation(rtol):
    with pytest.raises(ValueError, match="derivative_rtol"):
        find_root(lambda x: x, jnp.zeros(1), derivative_rtol=rtol)
    with pytest.raises(ValueError, match="iterative"):
        find_root(lambda x: x, jnp.zeros(1), derivative_rtol=1e-4)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_direct_derivatives_override_iterative_newton(monkeypatch, backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        array = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    else:
        array = jnp.asarray
    methods = []
    original = roots.linear_solve

    def solve_query(operator, rhs, **kwargs):
        methods.append(kwargs.get("method"))
        return original(operator, rhs, **kwargs)

    monkeypatch.setattr(roots, "linear_solve", solve_query)
    diagonal = array([2.0, 3.0])
    parameter = array([1.0, -2.0])
    forward_method = stx.methods.GMRES(rtol=1e-12, preconditioner=None)

    def solve(p):
        return find_root(
            lambda x, p: diagonal * x + x**3 - p,
            array([0.0, 0.0]),
            p,
            inner_method=forward_method,
            derivative_method="direct",
            limits=stx.Limits(max_dense_entries=4),
            atol=1e-12,
        )

    with stx.use_backend(backend):
        if backend == "jax":
            value, pullback = jax.vjp(solve, parameter)
            assert any(method is forward_method for method in methods)
            methods.clear()
            derivative = pullback(jnp.ones(2))[0]
            tangent = jax.jvp(solve, (parameter,), (jnp.ones(2),))[1]
            np.testing.assert_allclose(tangent, 1 / (diagonal + 3 * value**2), atol=1e-11)
        else:
            parameter.requires_grad_()
            value = solve(parameter)
            assert any(method is forward_method for method in methods)
            methods.clear()
            derivative = torch.autograd.grad(value.sum(), parameter)[0]
            value, derivative = value.detach().numpy(), derivative.detach().numpy()
            diagonal = diagonal.numpy()
        assert any(method is None for method in methods)
        np.testing.assert_allclose(derivative, 1 / (diagonal + 3 * value**2), atol=1e-11)


def test_direct_derivative_controls_validation():
    for method, tolerance, message in [
        ("unknown", None, "derivative_method"),
        ("direct", 1e-5, "iterative"),
    ]:
        with pytest.raises(ValueError, match=message):
            find_root(
                lambda x: x, jnp.zeros(1), derivative_method=method, derivative_rtol=tolerance
            )
