import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax.implicit import find_root, minimize
from structax.implicit._iteration import _norm


def test_scalar_root_and_implicit_derivatives():
    def residual(x, theta):
        return x**2 - theta

    def solve(theta):
        return find_root.results(residual, jnp.array([0.1]), theta, atol=1e-13)

    answer = jax.jit(solve)(4.0)
    assert isinstance(answer, stx.Result)
    assert answer.ok
    assert answer.diagnostics.residual_norm <= 1e-13
    assert 0 < answer.diagnostics.iterations < 50
    np.testing.assert_allclose(answer.value, [2.0], atol=1e-13)

    def value(theta):
        return solve(theta).value[0]

    theta = jnp.array(4.0)
    _, direction = jax.jit(lambda t: jax.jvp(value, (t,), (jnp.ones_like(t),)))(theta)
    np.testing.assert_allclose(direction, 0.25, atol=1e-13)
    np.testing.assert_allclose(jax.jit(jax.grad(value))(theta), 0.25, atol=1e-13)

    def at_root(theta):
        return find_root.results(residual, jnp.array([2.0]), theta)

    assert at_root(theta).diagnostics.iterations == 0
    np.testing.assert_allclose(jax.grad(lambda t: at_root(t).value[0])(theta), 0.25, atol=1e-13)


def test_default_jacobian_accepts_pytree_parameters():
    def residual(x, params):
        return params["scale"] * x**2 - params["target"]

    def value(theta):
        params = {"scale": jnp.int32(2), "target": theta}
        return find_root(residual, jnp.ones(1), params)[0]

    theta = jnp.array(8.0)
    x, dx = jax.jvp(value, (theta,), (jnp.ones_like(theta),))
    np.testing.assert_allclose(x, 2.0, atol=1e-12)
    np.testing.assert_allclose(dx, 1 / 8, atol=1e-12)
    np.testing.assert_allclose(jax.jit(jax.grad(value))(theta), 1 / 8, atol=1e-12)


def test_empty_vector_is_already_a_root():
    answer = find_root.results(lambda x: x, jnp.empty(0), limits=stx.Limits(max_dense_entries=0))
    assert answer.ok and answer.value.shape == (0,)
    assert answer.diagnostics.iterations == 0
    assert answer.diagnostics.residual_norm == 0


def test_an_unconverged_roots_diagnostic_has_zero_derivative():
    def diagnostic(target):
        answer = find_root.results(lambda x, t: x - t, jnp.zeros(1), target, max_iterations=0)
        return answer.diagnostics.residual_norm

    target = jnp.array([2.0])
    assert diagnostic(target) == 2
    assert jax.jvp(diagnostic, (target,), (jnp.ones_like(target),))[1] == 0
    np.testing.assert_array_equal(jax.jit(jax.grad(diagnostic))(target), [0.0])


def _tridiagonal_action(x, diagonal, lower, upper):
    return (diagonal * x).at[1:].add(lower * x[:-1]).at[:-1].add(upper * x[1:])


def _tridiagonal_matrix(diagonal, lower, upper):
    return np.diag(diagonal) + np.diag(lower, -1) + np.diag(upper, 1)


def test_nonsymmetric_banded_root_and_transpose_under_jit():
    target = jnp.linspace(-0.7, 1.1, 6)
    diagonal = jnp.linspace(2.0, 3.0, target.size)
    lower = jnp.full(target.size - 1, -0.5)
    upper = jnp.full(target.size - 1, 0.2)
    alpha = jnp.array(0.6)

    def residual(x, rhs, cubic):
        return _tridiagonal_action(x, diagonal, lower, upper) + cubic * x**3 - rhs

    def jacobian(x, rhs, cubic):
        return stx.banded((diagonal + 3 * cubic * x**2, lower, upper), (0, -1, 1))

    def solve(rhs, cubic):
        return find_root.results(
            residual,
            jnp.zeros_like(target),
            rhs,
            cubic,
            jacobian=jacobian,
            limits=stx.Limits(max_dense_entries=0),
            atol=1e-12,
        )

    rhs = residual(target, jnp.zeros_like(target), alpha)
    answer = jax.jit(solve)(rhs, alpha)
    assert answer.ok
    np.testing.assert_allclose(answer.value, target, atol=1e-12)

    def value(rhs, cubic):
        return solve(rhs, cubic).value

    @jax.jit
    def derivatives(rhs, cubic, rhs_direction, cubic_direction, cotangent):
        primals = rhs, cubic
        directions = rhs_direction, cubic_direction
        _, dx = jax.jvp(value, primals, directions)
        _, pullback = jax.vjp(value, *primals)
        return dx, pullback(cotangent)

    rhs_direction = jnp.linspace(1.0, -2.0, target.size)
    cubic_direction = jnp.array(-0.8)
    cotangent = jnp.linspace(-2.0, 0.4, target.size)
    dx, (rhs_bar, cubic_bar) = derivatives(rhs, alpha, rhs_direction, cubic_direction, cotangent)
    matrix = _tridiagonal_matrix(diagonal + 3 * alpha * target**2, lower, upper)
    np.testing.assert_allclose(
        dx, np.linalg.solve(matrix, rhs_direction - cubic_direction * target**3)
    )
    np.testing.assert_allclose(rhs_bar, np.linalg.solve(matrix.T, cotangent))
    np.testing.assert_allclose(cubic_bar, -rhs_bar @ target**3)
    np.testing.assert_allclose(
        cotangent @ dx, rhs_bar @ rhs_direction + cubic_bar * cubic_direction, rtol=1e-13
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "method",
    [
        stx.methods.CG(rtol=1e-13, preconditioner=None),
        stx.methods.GMRES(rtol=1e-13, preconditioner=None),
    ],
    ids=["cg", "gmres"],
)
def test_sparse_root_uses_named_iteration_under_form_limit(method):
    target = jnp.linspace(-0.8, 0.6, 7)
    n = target.size
    diagonal = jnp.linspace(2.0, 4.0, n)
    off = jnp.full(n - 1, -0.3)
    indices = jnp.arange(n)
    rows = jnp.concatenate((indices, indices[1:], indices[:-1]))
    cols = jnp.concatenate((indices, indices[:-1], indices[1:]))
    cubic = 0.5

    def residual(x, rhs):
        return _tridiagonal_action(x, diagonal, off, off) + cubic * x**3 - rhs

    def jacobian(x, rhs):
        entries = jnp.concatenate((diagonal + 3 * cubic * x**2, off, off))
        return stx.sparse(entries, rows, cols, (n, n), stx.positive_definite)

    rhs = residual(target, jnp.zeros_like(target))

    def solve(rhs):
        return find_root.results(
            residual,
            jnp.zeros_like(rhs),
            rhs,
            jacobian=jacobian,
            inner_method=method,
            limits=stx.Limits(max_dense_entries=0),
            atol=1e-12,
        )

    answer = jax.jit(solve)(rhs)
    assert answer.ok
    np.testing.assert_allclose(answer.value, target, atol=1e-12)

    direction = jnp.linspace(1.0, 2.0, n)
    matrix = _tridiagonal_matrix(diagonal + 3 * cubic * target**2, off, off)
    expected = np.linalg.solve(matrix, direction)
    _, dx = jax.jvp(lambda rhs: solve(rhs).value, (rhs,), (direction,))
    gradient = jax.jit(jax.grad(lambda rhs: direction @ solve(rhs).value))(rhs)
    np.testing.assert_allclose(dx, expected, atol=1e-12)
    np.testing.assert_allclose(gradient, expected, atol=1e-12)


def test_minimize_with_banded_hessian():
    target = jnp.linspace(-0.4, 0.9, 5)
    diagonal = jnp.full_like(target, 2.0)
    off = jnp.full(target.size - 1, -0.3)
    alpha = jnp.array(1.1)
    rhs = _tridiagonal_action(target, diagonal, off, off) + alpha * target**3

    def objective(x, cubic):
        quadratic = x @ _tridiagonal_action(x, diagonal, off, off) / 2
        return quadratic + cubic * jnp.sum(x**4) / 4 - rhs @ x

    def hessian(x, cubic):
        return stx.banded(
            (diagonal + 3 * cubic * x**2, off, off), (0, -1, 1), stx.positive_definite
        )

    def solve(cubic):
        return minimize.results(
            objective,
            jnp.zeros_like(target),
            cubic,
            hessian=hessian,
            limits=stx.Limits(max_dense_entries=0),
            atol=1e-12,
        )

    answer = jax.jit(solve)(alpha)
    assert answer.ok
    np.testing.assert_allclose(answer.value, target, atol=1e-12)
    matrix = _tridiagonal_matrix(diagonal + 3 * alpha * target**2, off, off)
    expected = np.linalg.solve(matrix, -(target**3))
    _, dx = jax.jvp(lambda a: solve(a).value, (alpha,), (jnp.ones_like(alpha),))
    np.testing.assert_allclose(dx, expected, atol=1e-12)
    weights = jnp.linspace(1.0, 2.0, target.size)
    np.testing.assert_allclose(
        jax.jit(jax.grad(lambda a: weights @ solve(a).value))(alpha), weights @ expected
    )
    optimum = jax.jit(jax.grad(lambda a: objective(solve(a).value, a)))
    np.testing.assert_allclose(optimum(alpha), jnp.sum(target**4) / 4)


def test_minimize_defaults_to_hessian():
    def objective(x, theta):
        return jnp.sum(x**4) / 4 - theta * x[0]

    def value(theta):
        return minimize(objective, jnp.ones(1), theta)[0]

    np.testing.assert_allclose(value(8.0), 2.0, atol=1e-12)
    np.testing.assert_allclose(jax.grad(value)(8.0), 1 / 12, atol=1e-12)


def test_complex_linear_jacobian_uses_jax_cotangent_convention():
    target = jnp.array(1.5 + 0.4j)
    theta = target**2
    seed = jnp.array(-0.5 + 0.2j)

    def residual(x, theta):
        return x**2 - theta

    def jacobian(x, theta):
        return stx.diag(2 * x)

    def value(theta):
        return find_root(residual, jnp.array([1 + 0.2j]), theta, jacobian=jacobian)[0]

    actual, dx = jax.jvp(value, (theta,), (seed,))
    _, pullback = jax.vjp(value, theta)
    np.testing.assert_allclose(actual, target, atol=1e-12)
    np.testing.assert_allclose(dx, seed / (2 * target), atol=1e-12)
    np.testing.assert_allclose(pullback(seed)[0], dx, atol=1e-12)


def test_failed_roots_keep_status_and_residual_diagnostics():
    exhausted = find_root.results(lambda x: x**2 - 4, jnp.ones(1), max_iterations=1)
    assert not exhausted.ok
    assert exhausted.status == stx.Status.NOT_CONVERGED
    assert exhausted.diagnostics.iterations == 1
    np.testing.assert_allclose(exhausted.diagnostics.residual_norm, 2.25)
    assert np.isnan(exhausted.value).all()

    x0 = jnp.zeros(1, dtype=jnp.float32)
    singular = jax.jit(lambda x: find_root.results(lambda u: u**2 + 1, x))(x0)
    assert not singular.ok
    assert singular.status == stx.Status.UNRESOLVED
    assert singular.diagnostics.iterations == 1
    assert singular.diagnostics.residual_norm == 1
    assert singular.value.shape == x0.shape and singular.value.dtype == x0.dtype
    assert np.isnan(singular.value).all()

    nonfinite = find_root.results(lambda x: jnp.zeros_like(x), jnp.array([jnp.inf]))
    assert nonfinite.status == stx.Status.UNRESOLVED
    assert nonfinite.diagnostics.iterations == 0
    assert np.isnan(nonfinite.value).all()


def test_implicit_is_opt_in_and_does_not_load_torch():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import structax\n"
            "assert 'structax.implicit' not in sys.modules\n"
            "assert 'implicit' in structax.__all__\n"
            "import structax.implicit\n"
            "assert 'torch' not in sys.modules",
        ],
        check=True,
    )


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


@pytest.mark.torch
@pytest.mark.parametrize("dtype,atol", [("float32", 1e-6), ("float64", 1e-13)])
def test_torch_scalar_root_and_pytree_gradient(torch, dtype, atol):
    theta = torch.tensor(4.0, dtype=getattr(torch, dtype), requires_grad=True)
    unused = torch.ones_like(theta, requires_grad=True)
    x0 = theta.new_tensor([0.1], requires_grad=True)

    def residual(x, params):
        scale, target, _ = params["values"]
        assert params["model"] == ("square", True)
        return scale * x.square() - target

    params = {"values": [torch.tensor(2), theta, unused], "model": ("square", True)}
    answer = find_root.results(residual, x0, params, atol=atol)
    assert answer.ok
    assert 0 < answer.diagnostics.iterations < 50
    assert answer.diagnostics.residual_norm <= atol
    assert not answer.diagnostics.residual_norm.requires_grad
    expected = theta.detach().new_tensor([2.0]).sqrt()
    torch.testing.assert_close(answer.value, expected)
    dtheta, dunused, dx0 = torch.autograd.grad(answer.value, (theta, unused, x0), allow_unused=True)
    torch.testing.assert_close(dtheta, (0.25 / expected).squeeze())
    torch.testing.assert_close(dunused, torch.zeros_like(unused))
    assert dx0 is None


def _torch_tridiagonal_action(torch, x, diagonal, lower, upper):
    return (
        diagonal * x
        + torch.cat((x.new_zeros(1), lower * x[:-1]))
        + torch.cat((upper * x[1:], x.new_zeros(1)))
    )


@pytest.mark.torch
def test_torch_nonsymmetric_banded_root_and_adjoint(torch):
    target = torch.linspace(-0.7, 1.1, 6, dtype=torch.float64)
    diagonal = torch.linspace(2.0, 3.0, target.numel(), dtype=target.dtype)
    lower = target.new_full((target.numel() - 1,), -0.5)
    upper = torch.full_like(lower, 0.2)
    cubic = target.new_tensor(0.6, requires_grad=True)
    rhs = _torch_tridiagonal_action(torch, target, diagonal, lower, upper)
    rhs = (rhs + cubic.detach() * target**3).requires_grad_()
    grad_modes = []

    def residual(x, rhs, alpha):
        grad_modes.append(torch.is_grad_enabled())
        return _torch_tridiagonal_action(torch, x, diagonal, lower, upper) + alpha * x**3 - rhs

    def jacobian(x, rhs, alpha):
        assert not torch.is_grad_enabled()
        return stx.banded((diagonal + 3 * alpha * x**2, lower, upper), (0, -1, 1))

    cotangent = torch.linspace(-2.0, 0.4, target.numel(), dtype=target.dtype)
    with stx.api.record_plans() as report:
        answer = find_root.results(
            residual,
            torch.zeros_like(target),
            rhs,
            cubic,
            jacobian=jacobian,
            limits=stx.Limits(max_dense_entries=0),
            atol=1e-12,
        )
        assert answer.ok and grad_modes and not any(grad_modes)
        grad_modes.clear()
        rhs_bar, cubic_bar = torch.autograd.grad(answer.value, (rhs, cubic), cotangent)
    assert grad_modes == [True]
    # Newton solves, one retained final factor, and a solve using that factor.
    assert len(report.calls) == answer.diagnostics.iterations + 2
    assert not report.formed_dense_matrix
    torch.testing.assert_close(answer.value, target, atol=1e-12, rtol=0)
    matrix = torch.diag(diagonal + 3 * cubic.detach() * target**2)
    matrix = matrix + torch.diag(lower, -1) + torch.diag(upper, 1)
    dual = torch.linalg.solve(matrix.mT, cotangent)
    torch.testing.assert_close(rhs_bar, dual)
    torch.testing.assert_close(cubic_bar, -dual @ target**3)


@pytest.mark.torch
@pytest.mark.parametrize(
    "method",
    [
        stx.methods.CG(rtol=1e-13, preconditioner=None),
        stx.methods.GMRES(rtol=1e-13, preconditioner=None),
    ],
    ids=["cg", "gmres"],
)
def test_torch_sparse_root_uses_named_iteration_under_form_limit(torch, method):
    n = 7
    target = torch.linspace(-0.8, 0.6, n, dtype=torch.float64)
    diagonal = torch.linspace(2.0, 4.0, n, dtype=target.dtype)
    off = target.new_full((n - 1,), -0.3)
    indices = torch.arange(n)
    rows = torch.cat((indices, indices[1:], indices[:-1]))
    cols = torch.cat((indices, indices[:-1], indices[1:]))
    cubic = 0.5

    def residual(x, rhs):
        return _torch_tridiagonal_action(torch, x, diagonal, off, off) + cubic * x**3 - rhs

    def jacobian(x, rhs):
        entries = torch.cat((diagonal + 3 * cubic * x**2, off, off))
        return stx.sparse(entries, rows, cols, (n, n), stx.positive_definite)

    rhs = residual(target, torch.zeros_like(target)).requires_grad_()
    seed = torch.linspace(1.0, 2.0, n, dtype=target.dtype)
    with stx.api.record_plans() as report:
        answer = find_root.results(
            residual,
            torch.zeros_like(rhs),
            rhs,
            jacobian=jacobian,
            inner_method=method,
            limits=stx.Limits(max_dense_entries=0),
            atol=1e-12,
        )
        assert answer.ok
        (gradient,) = torch.autograd.grad(answer.value, rhs, seed)
    assert len(report.calls) == answer.diagnostics.iterations + 1
    assert not report.formed_dense_matrix
    matrix = torch.diag(diagonal + 3 * cubic * target**2) + torch.diag(off, -1) + torch.diag(off, 1)
    torch.testing.assert_close(answer.value, target, atol=1e-12, rtol=0)
    torch.testing.assert_close(gradient, torch.linalg.solve(matrix, seed), atol=1e-12, rtol=0)


@pytest.mark.torch
@pytest.mark.parametrize("structured", [True, False], ids=["banded", "default"])
def test_torch_minimize_hyperparameter_gradient(torch, structured):
    target = torch.linspace(-0.4, 0.9, 5, dtype=torch.float64)
    diagonal = torch.full_like(target, 2.0)
    off = target.new_full((target.numel() - 1,), -0.3)
    alpha = target.new_tensor(1.1, requires_grad=True)
    rhs = _torch_tridiagonal_action(torch, target, diagonal, off, off) + alpha.detach() * target**3

    def objective(x, params):
        quadratic = x @ _torch_tridiagonal_action(torch, x, diagonal, off, off) / 2
        return quadratic + params["cubic"] * x.pow(4).sum() / 4 - rhs @ x

    def hessian(x, params):
        bands = diagonal + 3 * params["cubic"] * x**2, off, off
        return stx.banded(bands, (0, -1, 1), stx.positive_definite)

    weights = torch.linspace(1.0, 2.0, target.numel(), dtype=target.dtype)
    with stx.api.record_plans() as report:
        answer = minimize.results(
            objective,
            torch.zeros_like(target),
            {"cubic": alpha},
            hessian=hessian if structured else None,
            limits=stx.Limits(max_dense_entries=0 if structured else target.numel() ** 2),
            atol=1e-12,
        )
        assert answer.ok
        (gradient,) = torch.autograd.grad(answer.value, alpha, weights)
    assert report.formed_dense_matrix == (not structured)
    matrix = torch.diag(diagonal + 3 * alpha.detach() * target**2)
    matrix = matrix + torch.diag(off, -1) + torch.diag(off, 1)
    expected = -weights @ torch.linalg.solve(matrix, target**3)
    torch.testing.assert_close(answer.value, target, atol=1e-12, rtol=0)
    torch.testing.assert_close(gradient, expected)


@pytest.mark.torch
def test_torch_complex_root_uses_conjugate_adjoint(torch):
    target = torch.tensor(1.5 + 0.4j, dtype=torch.complex128)
    theta = target.square().requires_grad_()
    seed = target.new_tensor([-0.5 + 0.2j])
    answer = find_root.results(
        lambda x, theta: x.square() - theta,
        target.new_tensor([1 + 0.2j]),
        theta,
        jacobian=lambda x, theta: stx.diag(2 * x),
        limits=stx.Limits(max_dense_entries=0),
    )
    assert answer.ok
    (gradient,) = torch.autograd.grad(answer.value, theta, seed)
    torch.testing.assert_close(answer.value[0], target)
    torch.testing.assert_close(gradient, seed[0] / (2 * target.conj()))


@pytest.mark.torch
@pytest.mark.parametrize(
    "initial,max_iterations,status,iterations,norm",
    [
        (1.0, 1, stx.Status.NOT_CONVERGED, 1, 2.25),
        (0.0, 50, stx.Status.UNRESOLVED, 1, 4.0),
        (float("inf"), 50, stx.Status.UNRESOLVED, 0, float("nan")),
    ],
    ids=["exhausted", "singular", "nonfinite"],
)
def test_torch_failed_roots_return_nan_values_and_gradients(
    torch,
    initial,
    max_iterations,
    status,
    iterations,
    norm,
):
    x0 = torch.tensor([initial], dtype=torch.float32)
    theta = x0.new_tensor(4.0, requires_grad=True)
    answer = find_root.results(
        lambda x, p: x.square() - p["theta"],
        x0,
        {"theta": theta},
        max_iterations=max_iterations,
    )
    assert not answer.ok and answer.status == status
    assert answer.diagnostics.iterations == iterations
    torch.testing.assert_close(
        answer.diagnostics.residual_norm, x0.new_tensor(norm), equal_nan=True
    )
    assert answer.value.shape == x0.shape
    assert answer.value.dtype == x0.dtype and answer.value.device == x0.device
    assert answer.value.isnan().all()
    (gradient,) = torch.autograd.grad(answer.value, theta)
    assert gradient.isnan()


def _ridge_problem():
    design = np.array([[1.0, 0.5], [-0.3, 0.2], [0.4, -1.0]])
    labels = np.array([0.3, -0.2, 0.7])
    strength = 0.7
    seed = np.array([1.0, -2.0])
    matrix = design.T @ design + strength * np.eye(2)
    optimum = np.linalg.solve(matrix, design.T @ labels)
    dual = np.linalg.solve(matrix, seed)
    return (design, labels, strength, seed), (optimum, design @ dual, -optimum @ dual)


def test_equinox_space_minimize_and_data_gradients():
    eqx = pytest.importorskip("equinox")
    from structax.interop import equinox as sxe

    data, expected = _ridge_problem()
    design, labels, strength, seed = map(jnp.asarray, data)
    model = eqx.nn.Linear(2, 1, use_bias=False, dtype=design.dtype, key=jax.random.key(0))
    parameters = sxe.module_coordinates(model)

    def loss(candidate, labels, strength):
        error = jax.vmap(candidate)(design).ravel() - labels
        return (error @ error + strength * jnp.sum(candidate.weight**2)) / 2

    def objective(x, *args):
        return loss(parameters.unravel(x), *args)

    def hessian(x, *args):
        return stx.assume(parameters.hessian(loss, *args), stx.positive_definite)

    @jax.jit
    def solve(labels, strength):
        return minimize.results(
            objective,
            parameters.vector,
            labels,
            strength,
            hessian=hessian,
            inner_method=stx.methods.CG(preconditioner=None, rtol=1e-13),
            verify_minimum=False,
            limits=stx.Limits(max_dense_entries=0),
        )

    answer = solve(labels, strength)
    assert answer.ok
    grads = jax.grad(lambda y, s: seed @ solve(y, s).value, argnums=(0, 1))(labels, strength)
    for actual, exact in zip((answer.value, *grads), expected, strict=True):
        np.testing.assert_allclose(actual, exact, atol=1e-12, rtol=0)


@pytest.mark.torch
def test_torch_space_minimize_and_data_gradients(torch):
    from structax.interop import torch as sxt

    data, expected = _ridge_problem()
    design, labels, strength, seed = (torch.as_tensor(value, dtype=torch.float64) for value in data)
    labels.requires_grad_()
    strength.requires_grad_()
    model = torch.nn.Linear(2, 1, bias=False, dtype=design.dtype)
    parameters = sxt.module_coordinates(model)

    def loss(candidate, labels, strength):
        error = candidate(design).ravel() - labels
        return (error.square().sum() + strength * candidate.weight.square().sum()) / 2

    def objective(x, labels, strength):
        state = parameters.unravel(x)
        error = torch.func.functional_call(model, state, (design,)).ravel() - labels
        return (error.square().sum() + strength * state["weight"].square().sum()) / 2

    def hessian(x, *args):
        return stx.assume(parameters.hessian(loss, *args), stx.positive_definite)

    answer = minimize.results(
        objective,
        parameters.vector,
        labels,
        strength,
        hessian=hessian,
        inner_method=stx.methods.CG(preconditioner=None, rtol=1e-13),
        verify_minimum=False,
        limits=stx.Limits(max_dense_entries=0),
    )
    assert answer.ok
    grads = torch.autograd.grad(answer.value, (labels, strength), seed)
    for actual, exact in zip((answer.value, *grads), expected, strict=True):
        torch.testing.assert_close(actual, actual.new_tensor(exact), atol=1e-12, rtol=0)
    torch.testing.assert_close(parameters.ravel(model), parameters.vector)


@pytest.mark.torch
def test_torch_root_forward_mode_jvp_and_transpose(torch):
    target = torch.linspace(-0.7, 1.1, 6, dtype=torch.float64)
    diagonal = torch.linspace(2.0, 3.0, target.numel(), dtype=torch.float64)
    lower = torch.full((target.numel() - 1,), -0.5, dtype=torch.float64)
    upper = torch.full((target.numel() - 1,), 0.2, dtype=torch.float64)
    alpha = torch.tensor(0.6, dtype=torch.float64)

    def action(x):
        out = diagonal * x
        out[1:] = out[1:] + lower * x[:-1]
        out[:-1] = out[:-1] + upper * x[1:]
        return out

    def residual(x, rhs, cubic):
        return action(x) + cubic * x**3 - rhs

    def jacobian(x, rhs, cubic):
        return stx.banded((diagonal + 3 * cubic * x**2, lower, upper), (0, -1, 1))

    rhs = residual(target, torch.zeros_like(target), alpha)
    rhs_dir = torch.linspace(1.0, -2.0, target.numel(), dtype=torch.float64)
    cubic_dir = torch.tensor(-0.8, dtype=torch.float64)
    cotangent = torch.linspace(-2.0, 0.4, target.numel(), dtype=torch.float64)

    def solve_val(b, c):
        return find_root(
            residual,
            torch.zeros_like(target),
            b,
            c,
            jacobian=jacobian,
            limits=stx.Limits(max_dense_entries=0),
            atol=1e-12,
        )

    val, dx = torch.func.jvp(solve_val, (rhs, alpha), (rhs_dir, cubic_dir))
    torch.testing.assert_close(val, target, atol=1e-12, rtol=0)
    rhs_req = rhs.clone().requires_grad_()
    alpha_req = alpha.clone().requires_grad_()
    rhs_bar, alpha_bar = torch.autograd.grad(
        solve_val(rhs_req, alpha_req), (rhs_req, alpha_req), cotangent
    )
    torch.testing.assert_close(
        cotangent @ dx, rhs_bar @ rhs_dir + alpha_bar * cubic_dir, atol=1e-12, rtol=1e-12
    )

    with torch.autograd.forward_ad.dual_level():
        dual_rhs = torch.autograd.forward_ad.make_dual(rhs, rhs_dir)
        dual_alpha = torch.autograd.forward_ad.make_dual(alpha, cubic_dir)
        dual_out = solve_val(dual_rhs, dual_alpha)
        primal_out, tangent_out = torch.autograd.forward_ad.unpack_dual(dual_out)
    torch.testing.assert_close(primal_out, target, atol=1e-12, rtol=0)
    torch.testing.assert_close(tangent_out, dx, atol=1e-12, rtol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("n", [0, 1, 2, 3, 8, 16])
@pytest.mark.parametrize("complex_values", [False, True])
def test_default_vector_root_jax(n, complex_values):
    target = jnp.linspace(1.0, 2.0, n)
    if complex_values:
        target = target + 0.2j
    theta = target**2

    def solve(t):
        return find_root.results(lambda x, p: x**2 - p, jnp.ones_like(t) * 0.5, t)

    answer = jax.jit(solve)(theta)
    assert answer.ok
    np.testing.assert_allclose(answer.value, target, atol=1e-10)
    seed = jnp.ones_like(theta)
    _, dx = jax.jvp(lambda t: solve(t).value, (theta,), (seed,))
    gradient = jax.grad(lambda t: jnp.real(solve(t).value).sum())(theta)
    np.testing.assert_allclose(dx, 1 / (2 * target), atol=1e-10)
    np.testing.assert_allclose(gradient, 1 / (2 * target), atol=1e-10)


@pytest.mark.torch
@pytest.mark.parametrize("n", [0, 1, 2, 3, 8, 16])
@pytest.mark.parametrize("complex_values", [False, True])
def test_default_vector_root_torch(torch, n, complex_values):
    target = torch.linspace(1.0, 2.0, n, dtype=torch.float64)
    if complex_values:
        target = target + 0.2j
    theta = target.square().requires_grad_()

    def solve(t):
        return find_root.results(lambda x, p: x.square() - p, torch.ones_like(t) * 0.5, t)

    answer = solve(theta)
    assert answer.ok
    torch.testing.assert_close(answer.value, target, atol=1e-10, rtol=1e-10)
    seed = torch.ones_like(theta)
    _, dx = torch.func.jvp(lambda t: solve(t).value, (theta.detach(),), (seed,))
    (gradient,) = torch.autograd.grad(answer.value, theta, seed)
    torch.testing.assert_close(dx, 1 / (2 * target), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(gradient, 1 / (2 * target.conj()), atol=1e-10, rtol=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize("n", [0, 1, 2, 3, 8, 16])
def test_default_vector_minimize_jax(n):
    target = jnp.linspace(-1.0, 2.0, n)

    def solve(t):
        return minimize.results(lambda x, p: jnp.sum((x - p) ** 2), jnp.zeros_like(t), t)

    answer = jax.jit(solve)(target)
    assert answer.ok
    np.testing.assert_allclose(answer.value, target, atol=1e-10)
    _, dx = jax.jvp(lambda t: solve(t).value, (target,), (jnp.ones_like(target),))
    np.testing.assert_allclose(dx, jnp.ones_like(target))
    np.testing.assert_allclose(
        jax.grad(lambda t: solve(t).value.sum())(target), jnp.ones_like(target)
    )


@pytest.mark.torch
@pytest.mark.parametrize("n", [0, 1, 2, 3, 8, 16])
def test_default_vector_minimize_torch(torch, n):
    target = torch.linspace(-1.0, 2.0, n, dtype=torch.float64).requires_grad_()

    def solve(t):
        return minimize.results(lambda x, p: (x - p).square().sum(), torch.zeros_like(t), t)

    answer = solve(target)
    assert answer.ok
    torch.testing.assert_close(answer.value, target)
    _, dx = torch.func.jvp(lambda t: solve(t).value, (target.detach(),), (torch.ones_like(target),))
    torch.testing.assert_close(dx, torch.ones_like(target))
    (gradient,) = torch.autograd.grad(answer.value.sum(), target)
    torch.testing.assert_close(gradient, torch.ones_like(target))


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("kind", ["root", "minimize"])
def test_implicit_default_budget_respects_explicit_controls(backend, kind):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        x = torch.ones(3, dtype=torch.float64)

        def sum_squares(x):
            return x.square().sum()
    else:
        x = jnp.ones(3)

        def sum_squares(x):
            return jnp.sum(x**2)

    solve, function, derivative_name = (
        (find_root, lambda x: x**2 - 4, "jacobian")
        if kind == "root"
        else (minimize, sum_squares, "hessian")
    )
    with pytest.raises(stx.PlanningError):
        solve(function, x, limits=stx.Limits(max_dense_entries=0))
    with pytest.raises(stx.PlanningError):
        solve(function, x, limits=stx.Limits())
    derivative = stx.jacobian if kind == "root" else stx.hessian
    with pytest.raises(stx.PlanningError):
        solve(function, x, **{derivative_name: lambda point: derivative(function, point)})
    # A matrix-free stationarity solve does not request a minimum certificate.
    options = {"verify_minimum": False} if kind == "minimize" else {}
    assert solve.results(
        function,
        x,
        inner_method=stx.methods.GMRES(preconditioner=None),
        limits=stx.Limits(max_dense_entries=0),
        **options,
    ).ok


def test_implicit_default_dense_cap_is_explicit():
    with pytest.raises(stx.PlanningError, match="default dense cap of 256"):
        find_root(lambda x: x, jnp.ones(257))
    with pytest.raises(stx.PlanningError, match="hessian="):
        minimize(lambda x: jnp.sum(x * x), jnp.ones(257))


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([], 0),
        ([0.0, 0.0], 0),
        ([3.0, 4.0], 5),
        ([3j, 4], 5),
        ([3e200, 4e200], 5e200),
        ([3e-200, 4e-200], 5e-200),
    ],
    ids=["empty", "zero", "real", "complex", "large", "small"],
)
def test_implicit_residual_norm_preserves_scaling(backend, values, expected):
    values = np.asarray(values, dtype=np.complex128 if np.iscomplexobj(values) else np.float64)
    if backend == "torch":
        torch = pytest.importorskip("torch")
        actual = _norm(torch.as_tensor(values)).numpy()
    else:
        with jax.enable_x64():
            actual = np.asarray(jax.jit(_norm)(jnp.asarray(values)))
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize(
    *representative_cases(("complex_values", [False, True]), ("n", [0, 1, 2, 3, 8, 16]))
)
def test_default_vector_root_jax_smoke(n, complex_values):
    test_default_vector_root_jax(n, complex_values)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "method",
            [
                stx.methods.CG(rtol=1e-13, preconditioner=None),
                stx.methods.GMRES(rtol=1e-13, preconditioner=None),
            ],
        )
    )
)
def test_sparse_root_uses_named_iteration_under_form_limit_smoke(method):
    test_sparse_root_uses_named_iteration_under_form_limit(method)


@pytest.mark.parametrize(*representative_cases(("n", [0, 1, 2, 3, 8, 16])))
def test_default_vector_minimize_jax_smoke(n):
    test_default_vector_minimize_jax(n)


@pytest.mark.parametrize("code", (stx.Status.NOT_CONVERGED, stx.Status.UNRESOLVED))
def test_constrained_minimum_inherits_action_failure(code):
    d = stx.dense(jnp.array([[1.0, 1.0]]))
    constraint = stx.operators.guard_operator(d, jnp.int32(code))
    result = minimize.results(
        lambda x: jnp.vdot(x, x).real,
        jnp.ones(2),
        hessian=lambda x: stx.identity(2) * 2,
        constraints=(constraint, jnp.ones(1)),
        limits=stx.Limits(max_dense_entries=9),
    )
    assert result.status == code
    assert all(np.isnan(v).all() for v in result.value)
