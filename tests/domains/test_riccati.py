"""Independent dense references and first derivatives of algebraic Riccati solves."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import solve_continuous_are as scipy_care
from scipy.linalg import solve_discrete_are as scipy_dare

import structax as stx
from structax.riccati import solve_continuous_are, solve_discrete_are


def problem(discrete=False, complex=False):
    rng = np.random.default_rng(73)
    a = rng.normal(size=(3, 3)) * 0.1 + np.eye(3) * (0.4 if discrete else -1.3)
    b = rng.normal(size=(3, 2)) * 0.3
    c = rng.normal(size=(3, 3))
    d = rng.normal(size=(2, 2))
    if complex:
        a = a + 0.1j * rng.normal(size=a.shape)
        b = b + 0.1j * rng.normal(size=b.shape)
        c = c + 0.1j * rng.normal(size=c.shape)
        d = d + 0.1j * rng.normal(size=d.shape)
    return a, b, c.conj().T @ c, d.conj().T @ d + np.eye(2)


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("complex", [False, True])
def test_jax_reference(discrete, complex):
    args = problem(discrete, complex)
    solver = solve_discrete_are if discrete else solve_continuous_are
    reference = scipy_dare if discrete else scipy_care
    result = jax.jit(lambda *args: solver.results(*args))(*map(jnp.asarray, args))
    assert result.ok, result
    assert result.diagnostics.residual_norm < 1e-10
    assert result.diagnostics.stability_margin > 0
    np.testing.assert_allclose(result.value, reference(*args), atol=2e-10, rtol=2e-10)


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("complex", [False, True])
def test_jax_implicit_derivatives(discrete, complex):
    args = problem(discrete, complex)
    solver = solve_discrete_are if discrete else solve_continuous_are
    reference = scipy_dare if discrete else scipy_care
    rng = np.random.default_rng(64)
    directions = [rng.normal(size=x.shape) * 0.1 for x in args]
    if complex:
        directions = [x + 0.1j * rng.normal(size=x.shape) for x in directions]
    directions[2:] = [(x + x.conj().T) / 2 for x in directions[2:]]
    inputs, tangents = tuple(map(jnp.asarray, args)), tuple(map(jnp.asarray, directions))
    run = jax.jit(lambda *p: solver(*p))
    _, dx = jax.jvp(run, inputs, tangents)
    step = 1e-5
    plus = reference(*(x + step * d for x, d in zip(args, directions, strict=True)))
    minus = reference(*(x - step * d for x, d in zip(args, directions, strict=True)))
    np.testing.assert_allclose(dx, (plus - minus) / (2 * step), atol=3e-8, rtol=3e-7)
    bar = jnp.asarray(rng.normal(size=(3, 3)) + (0.2j if complex else 0.0))
    grads = jax.jit(jax.grad(lambda *p: jnp.real(jnp.vdot(bar, run(*p))), (0, 1, 2, 3)))(*inputs)
    actual = sum(jnp.real(jnp.sum(g * d)) for g, d in zip(grads, tangents, strict=True))
    np.testing.assert_allclose(actual, jnp.real(jnp.vdot(bar, dx)), atol=2e-9, rtol=2e-9)


@pytest.mark.torch
@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("complex", [False, True])
def test_torch_reference_autograd(discrete, complex):
    torch = pytest.importorskip("torch")
    args = problem(discrete, complex)
    solver = solve_discrete_are if discrete else solve_continuous_are
    reference = scipy_dare if discrete else scipy_care
    tensors = tuple(torch.tensor(x, requires_grad=True) for x in args)
    with stx.use_backend("torch"):
        result = solver.results(*tensors)
        assert result.ok, result
        np.testing.assert_allclose(result.value.detach().numpy(), reference(*args), atol=2e-10)
        gradients = torch.autograd.grad(result.value.real.sum(), tensors)
    rng = np.random.default_rng(48)
    directions = [rng.normal(size=x.shape) * 0.1 for x in args]
    if complex:
        directions = [x + 0.1j * rng.normal(size=x.shape) for x in directions]
    directions[2:] = [(x + x.conj().T) / 2 for x in directions[2:]]
    step = 1e-5
    plus = reference(*(x + step * d for x, d in zip(args, directions, strict=True)))
    minus = reference(*(x - step * d for x, d in zip(args, directions, strict=True)))
    actual = sum(
        np.vdot(g.detach().numpy(), d).real for g, d in zip(gradients, directions, strict=True)
    )
    np.testing.assert_allclose(actual, ((plus - minus) / (2 * step)).real.sum(), atol=2e-8)


@pytest.mark.parametrize("solver", [solve_continuous_are, solve_discrete_are])
def test_stabilizing_branch_and_invalid_promises(solver):
    one = jnp.ones((1, 1))
    a = one * (1.0 if solver is solve_continuous_are else 1.2)
    result = solver.results(a, one, one, one, x0=2 * one)
    assert result.ok
    reference = scipy_care if solver is solve_continuous_are else scipy_dare
    np.testing.assert_allclose(result.value, reference(a, one, one, one), atol=1e-10)
    for result in (
        solver.results(a, one, one, one),
        solver.results(-one * 0.5, one, -one, one),
        solver.results(-one * 0.5, one, one, -one),
        solver.results(-one * 0.5, one, one, 0 * one),
    ):
        assert not result.ok
        assert np.isnan(result.value).all()


def test_zero_residual_is_not_a_stability_certificate():
    zero, one = jnp.zeros((1, 1)), jnp.ones((1, 1))
    for solver, a in ((solve_continuous_are, one), (solve_discrete_are, 2 * one)):
        result = jax.jit(lambda *args: solver.results(*args))(a, zero, zero, one)
        assert result.status == stx.Status.VIOLATED
        assert np.isnan(result.value).all()
    for solver, a in ((solve_continuous_are, -1e-16 * one), (solve_discrete_are, one)):
        result = solver.results(a, zero, zero, one)
        assert result.status == stx.Status.UNRESOLVED


def test_tangent_plan_is_one_matrix_equation():
    from structax._domain import equation_operator

    closed = jnp.array([[-1.0, 0.3], [0.1, -1.5]])
    for discrete, rule in ((False, "solve_sylvester_"), (True, "solve_stein_schur")):
        plan = stx.plan(
            stx.solve(equation_operator(closed, discrete), jnp.ones(4)),
            limits=stx.Limits(max_dense_entries=0),
        )
        assert rule in plan.explain()
        assert all(getattr(v, "shape", ()) != (4, 4) for v in plan._program.inputs)


@pytest.mark.parametrize("solver", [solve_continuous_are, solve_discrete_are])
def test_failure_status_and_derivative(solver):
    one = jnp.ones((1, 1))
    a = -0.5 * one
    result = solver.results(a, one, one, one, max_iterations=0)
    assert result.status == stx.Status.NOT_CONVERGED
    assert result.diagnostics.residual_norm > 0
    assert np.isnan(result.value).all()
    gradient = jax.grad(lambda t: solver(a, one, t * one, one, max_iterations=0).sum())(1.0)
    assert np.isnan(gradient)
    for q, r in ((one * jnp.nan, one), (one, one * jnp.nan)):
        result = solver.results(a, one, q, r)
        assert result.status == stx.Status.UNRESOLVED
        assert np.isnan(result.value).all()


@pytest.mark.parametrize("solver", [solve_continuous_are, solve_discrete_are])
def test_single_precision_and_initial_guess_derivative(solver):
    one = jnp.ones((2, 2), dtype=jnp.float32)
    a, q, r = -0.5 * jnp.eye(2, dtype=jnp.float32), one, jnp.eye(2, dtype=jnp.float32)
    result = solver.results(a, one * 0.1, q, r)
    assert result.ok
    assert result.value.dtype == jnp.float32
    derivative = jax.grad(lambda t: solver(a, one * 0.1, q, r, x0=t * q, atol=1e-5).sum())(0.1)
    assert derivative == 0


def test_nonhermitian_input_is_not_silently_changed():
    a, b, q, r = problem()
    q[0, 1] += 1
    result = solve_continuous_are.results(*map(jnp.asarray, (a, b, q, r)))
    assert result.status == stx.Status.VIOLATED
    assert np.isnan(result.value).all()


@pytest.mark.torch
@pytest.mark.parametrize("solver", [solve_continuous_are, solve_discrete_are])
def test_torch_invalid_input(solver):
    torch = pytest.importorskip("torch")
    one = torch.ones((1, 1), dtype=torch.float64)
    with stx.use_backend("torch"):
        for q, r in ((one, -one), (one, one * 0), (one * float("nan"), one)):
            result = solver.results(-0.5 * one, one, q, r)
            assert not result.ok
            assert torch.isnan(result.value).all()


def test_final_stability_rejection_invalidates_derivatives():
    one = jnp.ones((1, 1))

    def solve(q):
        return solve_continuous_are.results(
            -one, one, q * one, one, x0=10 * one, stability_margin=2.0
        )

    assert solve(1.0).status == stx.Status.UNRESOLVED
    assert np.isnan(jax.grad(lambda q: solve(q).value.sum())(1.0))


def test_unresolved_definite_input_is_distinct_from_false_promise():
    eye = jnp.eye(2)
    for solver in (solve_continuous_are, solve_discrete_are):
        result = solver.results(-0.5 * eye, eye, eye, jnp.diag(jnp.array([1.0, 1e-16])))
        assert result.status == stx.Status.UNRESOLVED


@pytest.mark.parametrize("solver", [solve_continuous_are, solve_discrete_are])
def test_split_riccati_derivative_controls(solver):
    one = jnp.ones((1, 1))
    a = -0.5 * one

    def solve(q, method):
        return solver(
            a,
            one,
            q * one,
            one,
            derivative_method=method,
            derivative_rtol=1e-12 if method != "direct" else None,
        ).sum()

    direct = jax.grad(lambda q: solve(q, "direct"))(1.0)
    iterative = jax.grad(lambda q: solve(q, stx.methods.GMRES(preconditioner=None)))(1.0)
    np.testing.assert_allclose(iterative, direct, atol=1e-10)


def test_numpy_riccati_requires_an_autodiff_backend():
    with stx.use_backend("numpy"), pytest.raises(stx.Unsupported, match="JAX or PyTorch"):
        solve_continuous_are(-np.eye(1), np.eye(1), np.eye(1), np.eye(1))


def test_domain_modules_import_without_jax():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\nsys.modules['jax'] = None\nsys.modules['jaxlib'] = None\n"
            "from structax import riccati, state_space",
        ],
        check=True,
    )


@pytest.mark.parametrize("code", (stx.Status.NOT_CONVERGED, stx.Status.UNRESOLVED))
def test_riccati_preserves_feedback_solve_failure(monkeypatch, code):
    from structax.riccati import are

    def failed(a, b, limits, rules, verify_residuals):
        assert verify_residuals is True
        return stx.Result(
            jnp.full_like(b, jnp.nan),
            jnp.full(b.shape[1:], int(code), jnp.int32),
            stx.Diagnostics(),
        )

    monkeypatch.setattr(are, "_checked_solve", failed)
    result = solve_continuous_are.results(*map(jnp.asarray, problem()))
    assert result.status == code
    assert np.isnan(result.value).all()
