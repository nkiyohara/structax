"""Quasi-Newton histories and implicit optima against independent dense algebra."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.curvature import bfgs, bfgs_inverse
from structax.implicit import minimize
from structax.methods import BFGS, LBFGS


def _reference(s, y, scale, inverse):
    matrix = scale * np.eye(s.shape[0])
    for step, change in zip(s.T, y.T, strict=True):
        if not np.any(step) and not np.any(change):
            continue
        rho = 1 / (step @ change)
        if inverse:
            v = np.eye(len(step)) - rho * np.outer(step, change)
            matrix = v @ matrix @ v.T + rho * np.outer(step, step)
        else:
            product = matrix @ step
            matrix += rho * np.outer(change, change) - np.outer(product, product) / (step @ product)
    return matrix


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("inverse", [False, True])
def test_compact_history_operator(backend, inverse):
    rng = np.random.default_rng(21)
    s = rng.normal(size=(9, 3))
    q = rng.normal(size=(9, 9))
    y = (q @ q.T + np.eye(9)) @ s
    rhs = rng.normal(size=(9, 2))
    scale = 0.7
    expected = _reference(s, y, scale, inverse)
    if backend == "torch":
        torch = pytest.importorskip("torch")

        def convert(x):
            return torch.tensor(x, dtype=torch.float64)

        def extract(x):
            return x.detach().numpy()
    else:
        convert, extract = (np.asarray if backend == "numpy" else jnp.asarray), np.asarray
    builder = bfgs_inverse if inverse else bfgs
    with stx.use_backend(backend):
        op = builder(
            convert(s),
            convert(y),
            **{"inverse_scale" if builder is bfgs_inverse else "scale": scale},
        )
        assert isinstance(op, stx.Operator)
        with stx.api.record_plans() as report:
            answer = stx.results(
                stx.apply(op, convert(rhs)), limits=stx.Limits(max_dense_entries=0)
            )
        assert answer.ok and not report.formed_dense_matrix
        np.testing.assert_allclose(extract(answer.value), expected @ rhs, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(extract(stx.to_dense(op)), expected, rtol=1e-12, atol=1e-12)
        # The inverse/Hessian scale conventions agree; solves use the existing
        # Woodbury machinery with only a small formation budget.
        solve = stx.results(stx.solve(op, convert(rhs)), limits=stx.Limits(max_dense_entries=36))
        assert solve.ok
        np.testing.assert_allclose(extract(solve.value), np.linalg.solve(expected, rhs), atol=1e-10)
        padded = builder(
            convert(np.pad(s, ((0, 0), (2, 0)))),
            convert(np.pad(y, ((0, 0), (2, 0)))),
            **{"inverse_scale" if builder is bfgs_inverse else "scale": scale},
        )
        np.testing.assert_allclose(extract(padded.matvec(convert(rhs))), expected @ rhs, atol=1e-11)


@pytest.mark.parametrize("builder", [bfgs, bfgs_inverse])
def test_history_validation(builder):
    with pytest.raises(ValueError, match="same"):
        builder(jnp.ones((2, 1)), jnp.ones((3, 1)))
    for y, scale in [
        (jnp.array([[-1.0], [0.0]]), 1.0),
        (jnp.zeros((2, 1)), 1.0),
        (jnp.ones((2, 1)), 0.0),
    ]:
        answer = jax.jit(
            lambda y: stx.results(
                stx.apply(
                    builder(
                        jnp.ones((2, 1)),
                        y,
                        **{"inverse_scale" if builder is bfgs_inverse else "scale": scale},
                    ),
                    jnp.ones(2),
                ),
            )
        )(y)
        assert not answer.ok and np.isnan(answer.value).all()
    empty = builder(
        jnp.zeros((3, 0)),
        jnp.zeros((3, 0)),
        **{"inverse_scale" if builder is bfgs_inverse else "scale": 2.0},
    )
    np.testing.assert_allclose(stx.to_dense(empty), 2 * np.eye(3))


def test_history_builder_derivatives():
    s = jnp.array([[1.0, 0.3], [0.2, 1.0], [0.4, -0.2]])
    y = s * jnp.array([1.0, 2.0, 3.0])[:, None]
    rhs = jnp.array([0.2, -0.4, 1.0])
    direction = jnp.arange(6.0).reshape(3, 2) / 10

    def function(y):
        return stx.compute(stx.apply(bfgs_inverse(s, y), rhs))

    value, tangent = jax.jit(lambda y, dy: jax.jvp(function, (y,), (dy,)))(y, direction)
    epsilon = 1e-5
    expected = (
        (
            _reference(np.asarray(s), np.asarray(y + epsilon * direction), 1.0, True)
            - _reference(np.asarray(s), np.asarray(y - epsilon * direction), 1.0, True)
        )
        @ rhs
        / (2 * epsilon)
    )
    np.testing.assert_allclose(tangent, expected, atol=1e-9)
    bar = jax.jit(jax.grad(lambda y: function(y).sum()))(y)
    np.testing.assert_allclose(jnp.sum(bar * direction), tangent.sum(), atol=1e-12)
    assert np.isfinite(value).all()


@pytest.mark.parametrize("method", [LBFGS(history_size=3), BFGS()])
def test_jax_quasi_newton_exact_implicit_derivatives(method):
    diagonal = jnp.array([1.0, 2.0, 4.0])
    target = jnp.array([0.3, -0.2, 0.5])
    rhs = diagonal * target + target**3

    def objective(x, parameters):
        d, c = parameters
        return (d * x**2 / 2 + x**4 / 4 - c * x).sum()

    def solve(c):
        return minimize.results(
            objective,
            jnp.zeros(3),
            (diagonal, c),
            method=method,
            max_iterations=30,
            atol=1e-10,
        )

    answer = jax.jit(solve)(rhs)
    assert answer.ok
    np.testing.assert_allclose(answer.value, target, atol=1e-10)
    assert 0 < answer.diagnostics.iterations <= 30
    expected = 1 / (diagonal + 3 * target**2)
    _, tangent = jax.jit(lambda c: jax.jvp(lambda c: solve(c).value, (c,), (jnp.ones_like(c),)))(
        rhs
    )
    np.testing.assert_allclose(tangent, expected, atol=1e-10)
    np.testing.assert_allclose(
        jax.jit(jax.grad(lambda c: solve(c).value.sum()))(rhs), expected, atol=1e-10
    )


@pytest.mark.torch
def test_torch_quasi_newton_autograd():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        diagonal = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64)
        target = torch.tensor([0.3, -0.2, 0.5], dtype=torch.float64)
        rhs = (diagonal * target + target**3).requires_grad_()

        def objective(x, parameters):
            return (parameters["d"] * x**2 / 2 + x**4 / 4 - parameters["c"] * x).sum()

        answer = minimize.results(
            objective,
            torch.zeros_like(rhs),
            {"d": diagonal, "c": rhs},
            method=LBFGS(history_size=3),
            max_iterations=50,
        )
        assert answer.ok
        torch.testing.assert_close(answer.value, target, atol=1e-10, rtol=0)
        (gradient,) = torch.autograd.grad(answer.value.sum(), rhs)
        torch.testing.assert_close(gradient, 1 / (diagonal + 3 * target**2), atol=1e-10, rtol=0)


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("kind", ["nonconvex", "singular", "exhausted"])
def test_failed_quasi_newton_has_nan_derivatives(backend, kind):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        p = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        initial = torch.zeros(2, dtype=p.dtype)
    else:
        p, initial = jnp.array(0.0), jnp.zeros(2)
    coefficient = -1 if kind == "nonconvex" else 0 if kind == "singular" else 1
    expected = {
        "nonconvex": stx.Status.VIOLATED,
        "singular": stx.Status.UNRESOLVED,
        "exhausted": stx.Status.NOT_CONVERGED,
    }[kind]

    def solve(p):
        return minimize.results(
            lambda x, p: (coefficient * x**2 / 2 - (p + (kind == "exhausted")) * x).sum(),
            initial,
            p,
            method=LBFGS(history_size=2),
            max_iterations=0,
        )

    with stx.use_backend(backend):
        answer = solve(p)
        assert answer.status == expected
        assert np.isnan(
            np.asarray(answer.value.detach() if backend == "torch" else answer.value)
        ).all()
        gradient = (
            torch.autograd.grad(answer.value.sum(), p)[0]
            if backend == "torch"
            else jax.grad(lambda p: solve(p).value.sum())(p)
        )
        assert np.isnan(float(gradient))


def test_roundoff_at_a_stationary_trial_does_not_stall_lbfgs():
    # Algebraically 1 + x²/2. The rounded starting value is just below 1.
    def objective(x):
        return ((1 + x) - x + x * x / 2).sum()

    x = jnp.array([1.35e-9], dtype=jnp.float64)
    answer = minimize.results(objective, x, method=LBFGS(), atol=1e-12, max_iterations=1)
    assert answer.ok and answer.diagnostics.residual_norm <= 1e-12
    np.testing.assert_allclose(answer.value, 0, atol=1e-12)
    # A smaller step cannot claim convergence just because the loss is tied.
    short = minimize.results(
        objective, x, method=LBFGS(inverse_scale=0.5), atol=1e-12, max_iterations=1
    )
    assert short.status == stx.Status.NOT_CONVERGED


def test_structured_hessian_needs_no_dense_formation():
    d = jnp.linspace(1.0, 2.0, 12)
    target = jnp.linspace(-0.2, 0.3, 12)
    c = d * target + target**3

    def solve(c):
        return minimize.results(
            lambda x, c: (d * x**2 / 2 + x**4 / 4 - c * x).sum(),
            jnp.zeros_like(c),
            c,
            method=LBFGS(history_size=4),
            hessian=lambda x, c: stx.diag(d + 3 * x**2),
            limits=stx.Limits(max_dense_entries=0),
            atol=1e-10,
        )

    with stx.api.record_plans() as report:
        answer = jax.jit(solve)(c)
        gradient = jax.jit(jax.grad(lambda c: solve(c).value.sum()))(c)
    assert answer.ok and not report.formed_dense_matrix
    np.testing.assert_allclose(answer.value, target, atol=1e-10)
    np.testing.assert_allclose(gradient, 1 / (d + 3 * target**2), atol=1e-10)


@pytest.mark.torch
def test_torch_history_autograd():
    torch = pytest.importorskip("torch")
    s = np.array([[1.0, 0.3], [0.2, 1.0], [0.4, -0.2]])
    y = s * np.array([1.0, 2.0, 3.0])[:, None]
    rhs = np.array([0.2, -0.4, 1.0])
    direction = np.arange(6.0).reshape(3, 2) / 10
    epsilon = 1e-5
    expected = (
        (
            _reference(s, y + epsilon * direction, 1.0, True)
            - _reference(s, y - epsilon * direction, 1.0, True)
        )
        @ rhs
    ).sum() / (2 * epsilon)
    with stx.use_backend("torch"):
        inputs = torch.tensor(y, dtype=torch.float64, requires_grad=True)
        operator = bfgs_inverse(torch.tensor(s), inputs)
        answer = stx.results(stx.apply(operator, torch.tensor(rhs)))
        assert answer.ok
        (gradient,) = torch.autograd.grad(answer.value.sum(), inputs)
        np.testing.assert_allclose(
            (gradient * torch.tensor(direction)).sum().item(), expected, atol=1e-9
        )


@pytest.mark.parametrize("optimizer", [BFGS, LBFGS])
def test_optimizer_configuration_is_validated(optimizer):
    for scale in [0, -1, float("inf"), float("nan")]:
        with pytest.raises(ValueError, match="positive"):
            optimizer(inverse_scale=scale)
    if optimizer is LBFGS:
        with pytest.raises(ValueError, match="history_size"):
            optimizer(history_size=0)


@pytest.mark.parametrize("method", [None, BFGS(), LBFGS(history_size=2)])
@pytest.mark.parametrize(
    "curvature,status", [(-1.0, stx.Status.VIOLATED), (0.0, stx.Status.UNRESOLVED)]
)
def test_all_minimizers_certify_stationary_initial_points(method, curvature, status):
    objective = lambda x: curvature * (x**2).sum()  # noqa: E731
    answer = minimize.results(objective, jnp.zeros(2), method=method)
    assert answer.status == status
    assert np.isnan(answer.value).all()
    stationary = minimize.results(objective, jnp.zeros(2), method=method, verify_minimum=False)
    assert stationary.ok
    np.testing.assert_array_equal(stationary.value, np.zeros(2))


@pytest.mark.parametrize("method", [BFGS(), LBFGS(history_size=2)])
def test_quasi_newton_constraints_are_rejected(method):
    with pytest.raises(ValueError, match="unconstrained"):
        minimize(
            lambda x: (x**2).sum(),
            jnp.zeros(2),
            method=method,
            constraints=(jnp.ones((1, 2)), jnp.zeros(1)),
        )


def test_structured_minimum_certificate_avoids_spectrum(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("a diagonal Hessian has direct inertia")

    from structax.implicit import minimization

    monkeypatch.setattr(minimization, "eigvals", forbidden)
    answer = minimize.results(
        lambda x: (x**2).sum(),
        jnp.zeros(2),
        hessian=lambda x: stx.diag(jnp.ones(2) * 2),
        limits=stx.Limits(max_dense_entries=0),
    )
    assert answer.ok


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("method", [None, BFGS(), LBFGS(history_size=2)])
def test_minimizers_share_tree_and_complex_coordinates(backend, method):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        p = torch.tensor([0.3, -0.2], dtype=torch.float64, requires_grad=True)
        initial = {
            "a": torch.zeros((), dtype=p.dtype),
            "z": torch.zeros((), dtype=torch.complex128),
        }
    else:
        p = jnp.array([0.3, -0.2])
        initial = {"a": jnp.array(0.0), "z": jnp.array(0j)}

    def objective(x, p):
        return (x["a"] - p[0]) ** 2 + (x["z"].real - p[0]) ** 2 + (x["z"].imag - p[1]) ** 2

    def solve(p):
        return minimize.results(objective, initial, p, method=method, max_iterations=5)

    with stx.use_backend(backend):
        answer = solve(p)
        assert answer.ok
        if backend == "jax":
            derivative = jax.grad(lambda p: solve(p).value["a"] + solve(p).value["z"].imag)(p)
            value = answer.value
        else:
            derivative = torch.autograd.grad(answer.value["a"] + answer.value["z"].imag, p)[
                0
            ].numpy()
            value = {key: item.detach().numpy() for key, item in answer.value.items()}
        np.testing.assert_allclose(value["a"], 0.3, atol=1e-10)
        np.testing.assert_allclose(value["z"], 0.3 - 0.2j, atol=1e-10)
        np.testing.assert_allclose(derivative, [1.0, 1.0], atol=1e-10)
