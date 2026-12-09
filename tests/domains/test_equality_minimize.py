"""Equality-constrained optima, full primal-dual sensitivities and failures."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.implicit import minimize

jax.config.update("jax_enable_x64", True)


def _data():
    return (
        np.array([1.5, 2.0, 3.0]),
        np.array([0.2, -0.4, 0.7]),
        np.array([[1.0, 0.5, -0.2]]),
        np.array([0.3]),
    )


def _reference(d, c, a, b):
    k = np.block([[np.diag(d), a.T], [a, np.zeros((len(b), len(b)))]])
    return np.linalg.solve(k, np.concatenate((c, b)))


def _finite_grad(parameters, weights):
    result = []
    eps = 1e-5
    for i, parameter in enumerate(parameters):
        derivative = np.zeros_like(parameter)
        for index in np.ndindex(parameter.shape):
            plus, minus = [p.copy() for p in parameters], [p.copy() for p in parameters]
            plus[i][index] += eps
            minus[i][index] -= eps
            derivative[index] = weights @ (_reference(*plus) - _reference(*minus)) / (2 * eps)
        result.append(derivative)
    return result


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("representation", ["array", "operator", "static_sparse"])
def test_kkt_primal_dual_derivatives(backend, representation):
    parameters = _data()
    weights = np.array([0.4, -0.6, 0.2, 1.3])
    directions = tuple(np.full_like(p, 0.2 + i / 10) for i, p in enumerate(parameters))
    expected_gradient = _finite_grad(parameters, weights)
    if backend == "torch":
        torch = pytest.importorskip("torch")

        def convert(p):
            return torch.tensor(p, dtype=torch.float64, requires_grad=True)

        def concat(pair):
            return torch.cat(pair)

        def extract(p):
            return p.detach().numpy()
    else:
        convert, concat, extract = jnp.asarray, jnp.concatenate, np.asarray

    def solve(d, c, a, b):
        if representation == "operator":
            a = stx.dense(a)
        elif representation == "static_sparse":
            a = stx.static_sparse(a.reshape(-1), (0, 0, 0), (0, 1, 2), (1, 3))
        return minimize(
            lambda x, d, c: (d * x**2 / 2 - c * x).sum(),
            d * 0,
            d,
            c,
            constraints=(a, b),
            hessian=lambda x, d, c: stx.diag(d, stx.positive_definite),
            limits=stx.Limits(form=0 if representation == "static_sparse" else 16),
            atol=1e-12,
            return_result=True,
        )

    with stx.use_backend(backend):
        inputs = tuple(map(convert, parameters))
        with stx.inspect() as report:
            answer = jax.jit(solve)(*inputs) if backend == "jax" else solve(*inputs)
        assert answer.ok
        if representation == "static_sparse":
            assert not report.has_form_matrix
        np.testing.assert_allclose(
            extract(concat(answer.value)), _reference(*parameters), atol=1e-11
        )
        assert answer.diagnostics.residual_norm <= 1e-12
        if backend == "jax":

            def loss(*p):
                return concat(solve(*p).value) @ jnp.asarray(weights)

            gradients = jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3)))(*inputs)
            _, tangent = jax.jit(
                lambda *p: jax.jvp(
                    lambda *p: concat(solve(*p).value), p, tuple(map(jnp.asarray, directions))
                )
            )(*inputs)
            eps = 1e-5
            expected_tangent = (
                _reference(*(p + eps * v for p, v in zip(parameters, directions, strict=True)))
                - _reference(*(p - eps * v for p, v in zip(parameters, directions, strict=True)))
            ) / (2 * eps)
            np.testing.assert_allclose(tangent, expected_tangent, atol=1e-9)
        else:
            gradients = torch.autograd.grad(concat(answer.value), inputs, torch.tensor(weights))
        for actual, expected in zip(gradients, expected_gradient, strict=True):
            np.testing.assert_allclose(extract(actual), expected, atol=1e-9)


@pytest.mark.parametrize(
    "method",
    [None, stx.MINRES(rtol=1e-12, preconditioner=None), stx.GMRES(rtol=1e-12, preconditioner=None)],
    ids=["direct", "minres", "gmres"],
)
def test_default_hessian_kkt_solvers(method):
    d, c, a, b = map(jnp.asarray, _data())

    def solve(c):
        return minimize(
            lambda x, d, c: (d * x**2 / 2 - c * x).sum(),
            jnp.zeros(3),
            d,
            c,
            constraints=(a, b),
            linear_method=method,
            limits=stx.Limits(form=16),
            atol=1e-12,
            return_result=True,
        )

    answer = jax.jit(solve)(c)
    assert answer.ok
    np.testing.assert_allclose(jnp.concatenate(answer.value), _reference(d, c, a, b), atol=1e-11)
    derivative = jax.jit(jax.grad(lambda c: solve(c).value[1].sum()))(c)
    np.testing.assert_allclose(
        derivative,
        (
            np.linalg.solve(
                np.block([[np.diag(d), a.T], [a, np.zeros((1, 1))]]).T,
                np.array([0.0, 0.0, 0.0, 1.0]),
            )[:3]
        ),
        atol=1e-11,
    )


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("kind", ["singular", "nonconvex", "exhausted", "nonfinite"])
def test_failed_kkt_values_derivatives(backend, kind):
    if backend == "torch":
        torch = pytest.importorskip("torch")

        def convert(x):
            return torch.tensor(x, dtype=torch.float64)

        def extract(x):
            return x.detach().numpy()
    else:
        convert, extract = jnp.asarray, np.asarray
    d = convert([1.0, -1.0 if kind == "nonconvex" else 1.0])
    a = convert([[0.0, 0.0]] if kind == "singular" else [[1.0, 0.0]])
    b = convert([1.0 if kind == "exhausted" else float("inf") if kind == "nonfinite" else 0.0])
    p = convert(0.0)
    if backend == "torch":
        p.requires_grad_()
    expected = {
        "singular": stx.Status.UNRESOLVED,
        "nonconvex": stx.Status.VIOLATED,
        "exhausted": stx.Status.NOT_CONVERGED,
        "nonfinite": stx.Status.UNRESOLVED,
    }[kind]

    def solve(p):
        return minimize(
            lambda x, p: (d * x**2 / 2 - p * x).sum(),
            d * 0,
            p,
            constraints=(a, b),
            max_iterations=0,
            return_result=True,
        )

    with stx.use_backend(backend):
        answer = solve(p)
        assert answer.status == expected
        assert all(np.isnan(extract(v)).all() for v in answer.value)
        gradient = (
            jax.grad(lambda p: solve(p).value[0].sum())(p)
            if backend == "jax"
            else torch.autograd.grad(answer.value[0].sum(), p)[0]
        )
        assert np.isnan(extract(gradient)).all()


def test_constrained_minimum_with_singular_objective_hessian():
    answer = jax.jit(
        lambda: minimize(
            lambda x: x[1] ** 2,
            jnp.zeros(2),
            constraints=(jnp.array([[1.0, 0.0]]), jnp.array([2.0])),
            return_result=True,
        )
    )()
    assert answer.ok
    np.testing.assert_allclose(answer.value[0], [2.0, 0.0], atol=1e-12)


def test_constraints_validation():
    def f(x):
        return (x**2).sum()

    with pytest.raises(ValueError, match="constraints require"):
        minimize(f, jnp.ones(3), constraints=(jnp.ones((2, 4)), jnp.ones(2)))
    with pytest.raises(stx.PlanningError):
        minimize(
            f, jnp.zeros(3), constraints=(jnp.ones((1, 3)), jnp.zeros(1)), limits=stx.Limits(form=0)
        )


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("sparse", [False, True])
def test_redundant_constraints_at_stationary_initial_point(backend, sparse):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        x = torch.zeros(2, dtype=torch.float64)
        a = torch.ones((2, 2), dtype=x.dtype, requires_grad=True)
    else:
        x, a = jnp.zeros(2), jnp.ones((2, 2))
    with stx.use_backend(backend):
        operator = (
            stx.static_sparse(a.reshape(-1), (0, 0, 1, 1), (0, 1, 0, 1), (2, 2)) if sparse else a
        )
        answer = minimize(
            lambda x: (x**2).sum(),
            x,
            constraints=(operator, x),
            hessian=lambda x: stx.diag(x * 0 + 2),
            limits=stx.Limits(form=0 if sparse else 16),
            return_result=True,
        )
        assert answer.status == stx.Status.UNRESOLVED
        assert all(
            np.isnan(v.detach().numpy() if backend == "torch" else v).all() for v in answer.value
        )


def test_nonlinear_constrained_solution_uses_exact_hessian():
    d = jnp.array([1.0, 2.0, 3.0])
    a, b = jnp.array([[1.0, 1.0, 1.0]]), jnp.array([0.6])
    target, multiplier = jnp.array([0.1, 0.2, 0.3]), jnp.array([0.4])
    c = d * target + target**3 + a.T @ multiplier

    def solve(c):
        return minimize(
            lambda x, c: (d * x**2 / 2 + x**4 / 4 - c * x).sum(),
            jnp.zeros(3),
            c,
            constraints=(a, b),
            atol=1e-12,
            return_result=True,
        )

    result = jax.jit(solve)(c)
    assert result.ok
    np.testing.assert_allclose(result.value[0], target, atol=1e-12)
    np.testing.assert_allclose(result.value[1], multiplier, atol=1e-12)
    tangent = jax.jvp(
        lambda c: jnp.concatenate(solve(c).value), (c,), (jnp.array([1.0, -0.2, 0.3]),)
    )[1]
    expected = np.linalg.solve(
        np.block([[np.diag(d + 3 * target**2), a.T], [a, np.zeros((1, 1))]]),
        np.array([1.0, -0.2, 0.3, 0.0]),
    )
    np.testing.assert_allclose(tangent, expected, atol=1e-12)


def test_constraint_operator_can_contain_an_inverse():
    a = stx.inv(stx.dense(jnp.array([[2.0, 0.1], [0.1, 1.0]]), stx.positive_definite))
    result = minimize(
        lambda x: (x**2).sum(),
        jnp.zeros(2),
        constraints=(a, jnp.array([1.0, 2.0])),
        limits=stx.Limits(form=16),
        return_result=True,
    )
    assert result.ok
    np.testing.assert_allclose(result.value[0], [2.2, 2.1], atol=1e-12)


def test_constraint_identity_without_declared_dtype():
    target = jnp.array([1.0, 2.0])
    answer = minimize(
        lambda x: (x * x).sum(),
        jnp.zeros(2),
        constraints=(stx.identity(2), target),
        return_result=True,
    )
    assert answer.ok
    np.testing.assert_allclose(answer.value[0], target, atol=1e-12)
    np.testing.assert_allclose(answer.value[1], -2 * target, atol=1e-12)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_constraint_coordinates_restore_tree_and_dual(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        array = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    else:
        array = jnp.asarray
    initial = {"a": array(0.0), "b": array([[0.0]])}
    target = array([1.5])
    if backend == "torch":
        target.requires_grad_()

    def solve(target):
        return minimize(
            lambda x: x["a"] ** 2 + x["b"].sum() ** 2,
            initial,
            constraints=(array([[1.0, 1.0]]), target),
            return_result=True,
        )

    with stx.use_backend(backend):
        answer = solve(target)
        assert answer.ok
        if backend == "jax":
            derivative = jax.grad(lambda b: solve(b).value[1].sum())(target)
            x, dual = answer.value
        else:
            derivative = torch.autograd.grad(answer.value[1].sum(), target)[0].numpy()
            x = {key: item.detach().numpy() for key, item in answer.value[0].items()}
            dual = answer.value[1].detach().numpy()
        np.testing.assert_allclose(x["a"], 0.75, atol=1e-10)
        np.testing.assert_allclose(x["b"], [[0.75]], atol=1e-10)
        np.testing.assert_allclose(dual, [-1.5], atol=1e-10)
        np.testing.assert_allclose(derivative, [-1.0], atol=1e-10)
