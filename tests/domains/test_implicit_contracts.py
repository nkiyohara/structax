"""Implicit solvers certify the state they return and differentiate only through args."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.implicit import find_root, fixed_point, minimize
from structax.methods import BFGS

CLOSED_OVER = r"implicit solvers differentiate only through \*args"


def _square_root(x, target):
    return x**2 - target


def _closures(parameter):
    """One residual per way of capturing a parameter outside the arguments."""

    def helper(x):
        return x**2 - parameter

    def default(x, target=parameter):
        return x**2 - target

    def keyword(x, *, target=parameter):
        return x**2 - target

    holder = {"targets": (parameter,)}
    return {
        "cell": lambda x: x**2 - parameter,
        "partial": partial(_square_root, target=parameter),
        "positional partial": partial(lambda target, x: x**2 - target, parameter),
        "default": default,
        "keyword default": keyword,
        "container": lambda x: x**2 - holder["targets"][0],
        "captured function": lambda x: helper(x),
    }


CAPTURES = tuple(_closures(None))


@pytest.mark.parametrize("capture", CAPTURES)
def test_jax_transforms_refuse_captured_parameters(capture):
    x0 = jnp.asarray(1.0)

    def solve(parameter):
        return find_root(_closures(parameter)[capture], x0)

    for transform in (jax.grad, jax.jit, lambda f: jax.jit(jax.grad(f)), jax.jacfwd):
        with pytest.raises(ValueError, match=CLOSED_OVER):
            transform(solve)(jnp.asarray(4.0))
    with pytest.raises(ValueError, match=CLOSED_OVER):
        jax.vmap(solve)(jnp.asarray([4.0, 9.0]))
    # A concrete captured array is a constant of the equation.
    np.testing.assert_allclose(solve(jnp.asarray(4.0)), 2.0)


@pytest.mark.torch
@pytest.mark.parametrize("capture", CAPTURES)
def test_torch_autograd_refuses_captured_parameters(capture):
    torch = pytest.importorskip("torch")
    x0 = torch.tensor(1.0, dtype=torch.float64)
    parameter = torch.tensor(4.0, dtype=torch.float64, requires_grad=True)
    with pytest.raises(ValueError, match=CLOSED_OVER):
        find_root(_closures(parameter)[capture], x0)
    constant = torch.tensor(4.0, dtype=torch.float64)
    np.testing.assert_allclose(to_host_array(find_root(_closures(constant)[capture], x0)), 2.0)

    def solve(parameter):
        return find_root(_closures(parameter)[capture], x0)

    with pytest.raises(ValueError, match=CLOSED_OVER):
        torch.func.jvp(solve, (constant,), (torch.ones_like(constant),))
    with pytest.raises(ValueError, match=CLOSED_OVER):
        torch.func.grad(solve)(constant)


def test_every_solver_refuses_captured_parameters_and_differentiates_arguments():
    x0 = jnp.asarray(3.0)

    def root(p):
        return find_root(lambda x: x**2 - p, x0)

    def minimum(p):
        return minimize(lambda x: (x**2 - p) ** 2, x0)

    def quasi_newton(p):
        return minimize(lambda x: (x**2 - p) ** 2, x0, method=BFGS())

    def fixed(p):
        return fixed_point(lambda x: (x + p / x) / 2, x0)

    for solve in (root, minimum, quasi_newton, fixed):
        with pytest.raises(ValueError, match=CLOSED_OVER):
            jax.grad(solve)(jnp.asarray(4.0))

    explicit = (
        lambda p: find_root(lambda x, p: x**2 - p, x0, p),
        lambda p: minimize(lambda x, p: (x**2 - p) ** 2, x0, p),
        lambda p: minimize(lambda x, p: (x**2 - p) ** 2, x0, p, method=BFGS(), atol=1e-9),
        lambda p: fixed_point(lambda x, p: (x + p / x) / 2, x0, p),
    )
    for solve in explicit:
        # Either square root is a solution; each has derivative 1 / (2 x).
        root = solve(jnp.asarray(4.0))
        np.testing.assert_allclose(abs(root), 2.0, rtol=1e-6)
        gradient = jax.jit(jax.grad(solve))(jnp.asarray(4.0))
        np.testing.assert_allclose(gradient, 1 / (2 * root), rtol=1e-6)


@pytest.mark.torch
def test_torch_arguments_carry_the_implicit_gradient():
    torch = pytest.importorskip("torch")
    x0 = torch.tensor(1.0, dtype=torch.float64)
    parameter = torch.tensor(4.0, dtype=torch.float64, requires_grad=True)
    for solve in (
        lambda p: find_root(lambda x, p: x**2 - p, x0, p),
        lambda p: fixed_point(lambda x, p: (x + p / x) / 2, x0, p),
    ):
        (gradient,) = torch.autograd.grad(solve(parameter), parameter)
        np.testing.assert_allclose(to_host_array(gradient), 0.25, rtol=1e-8)


@pytest.mark.torch
def test_torch_states_flatten_with_the_torch_registry(monkeypatch):
    torch = pytest.importorskip("torch")
    from torch.utils import _pytree

    class Pair:
        def __init__(self, first, second):
            self.first, self.second = first, second

    _pytree.register_pytree_node(
        Pair, lambda pair: ([pair.first, pair.second], None), lambda leaves, _: Pair(*leaves)
    )

    def refuse(*args, **kwargs):
        raise AssertionError("a PyTorch state reached the JAX PyTree registry")

    for name in ("flatten", "leaves", "map"):
        monkeypatch.setattr(jax.tree, name, refuse)

    def tensor(x):
        return torch.tensor(x, dtype=torch.float64)

    def residual(state, target):
        return Pair(state.first**2 - target, state.second - 3 * target)

    # JAX would read this unregistered container as one leaf that is not an array.
    target = tensor(4.0).requires_grad_()
    answer = find_root.results(residual, Pair(tensor([1.0, 1.5]), tensor(1.0)), target)
    assert int(answer.status) == stx.Status.OK
    np.testing.assert_allclose(to_host_array(answer.value.first), [2.0, 2.0])
    np.testing.assert_allclose(to_host_array(answer.value.second), 12.0)
    (gradient,) = torch.autograd.grad(answer.value.first.sum() + answer.value.second, target)
    np.testing.assert_allclose(to_host_array(gradient), 3.5)

    batched = find_root.results(
        lambda state, target: Pair(state.first - target, state.second - 2 * target),
        Pair(tensor([[0.0], [0.0]]), tensor([0.0, 0.0])),
        tensor([1.0, 5.0]),
        ndims=1,
        in_axes=0,
    )
    np.testing.assert_allclose(to_host_array(batched.value.first), [[1.0], [5.0]])
    np.testing.assert_allclose(to_host_array(batched.value.second), [2.0, 10.0])
    assert to_host_array(batched.status).shape == (2,)


@pytest.mark.torch
def test_torch_dict_coordinates_keep_insertion_order():
    torch = pytest.importorskip("torch")

    def tensor(x):
        return torch.tensor(x, dtype=torch.float64)

    # "late" precedes "early" in the state, so it owns the first coordinate.
    initial = {"late": tensor(0.0), "early": tensor(0.0)}

    def residual(state):
        return {"late": state["late"] - 1.0, "early": 4 * state["early"] - 8.0}

    answer = find_root.results(
        residual, initial, jacobian=lambda state: stx.diag(tensor([1.0, 4.0])), atol=1e-12
    )
    assert int(answer.status) == stx.Status.OK
    assert int(answer.diagnostics.iterations) == 1
    assert list(answer.value) == ["late", "early"]
    np.testing.assert_allclose(to_host_array(answer.value["late"]), 1.0)
    np.testing.assert_allclose(to_host_array(answer.value["early"]), 2.0)


@pytest.fixture(params=["jax", "torch"])
def mixed(request):
    """A float32 leaf beside a float64 leaf, on one array library."""
    if request.param == "torch":
        torch = pytest.importorskip("torch")
        with stx.use_backend("torch"):
            yield lambda x, dtype: torch.tensor(x, dtype=getattr(torch, dtype))
    else:
        yield lambda x, dtype: jnp.asarray(x, dtype=dtype)


def _contraction(state, offset):
    # The float64 offset promotes the image of the float32 leaf: its exact
    # fixed point 2 * offset is not a float32 number.
    return {"single": 0.5 * state["single"] + offset, "double": 0.5 * state["double"] + 1.0}


def _fixed_point_residual(value, offset):
    single = np.float64(to_host_array(value["single"]))
    double = np.float64(to_host_array(value["double"]))
    return np.hypot(single - (0.5 * single + offset), double - (0.5 * double + 1.0))


def test_mixed_dtype_fixed_point_certifies_the_returned_state(mixed):
    initial = {"single": mixed(0.0, "float32"), "double": mixed(0.0, "float64")}
    offset = mixed(0.1, "float64")
    resolved = fixed_point.results(_contraction, initial, offset, atol=1e-8)
    assert int(resolved.status) == stx.Status.OK
    assert to_host_array(resolved.value["single"]).dtype == np.float32
    assert to_host_array(resolved.value["double"]).dtype == np.float64
    residual = _fixed_point_residual(resolved.value, 0.1)
    assert residual <= 1e-8
    np.testing.assert_allclose(to_host_array(resolved.diagnostics.residual_norm), residual)
    # float32 cannot bring x - f(x) below 1e-10 here. The flat float64
    # coordinates can, which once reported OK for a state that violates atol.
    strict = fixed_point.results(_contraction, initial, offset, atol=1e-10)
    assert int(strict.status) == stx.Status.NOT_CONVERGED
    assert np.isnan(to_host_array(strict.value["single"]))
    assert float(to_host_array(strict.diagnostics.residual_norm)) > 1e-10


def test_mixed_dtype_fixed_point_linearizes_at_the_returned_state():
    initial = {"single": jnp.asarray(0.0, jnp.float32), "double": jnp.asarray(0.0, jnp.float64)}

    def total(offset):
        value = fixed_point(_contraction, initial, offset, atol=1e-8)
        return value["single"].astype(jnp.float64) + value["double"]

    np.testing.assert_allclose(jax.grad(total)(jnp.asarray(0.1)), 2.0, rtol=1e-6)


def _nonfinite_objective(xp, x):
    # The constant has no derivative: the gradient and Hessian stay finite.
    return xp.sum((x - 1.0) ** 2) + float("nan")


@pytest.mark.parametrize("verify_minimum", [True, False])
@pytest.mark.parametrize("constrained", [False, True])
def test_newton_minimize_rejects_a_nonfinite_objective(mixed, verify_minimum, constrained):
    x0 = mixed([0.0, 0.0], "float64")
    xp = jnp if isinstance(x0, jax.Array) else pytest.importorskip("torch")
    options = {"verify_minimum": verify_minimum}
    if constrained:
        options["constraints"] = (mixed([[1.0, 1.0]], "float64"), mixed([1.0], "float64"))

    def finite(x):
        return xp.sum((x - 1.0) ** 2)

    reference = minimize.results(finite, x0, **options)
    assert int(reference.status) == stx.Status.OK
    answer = minimize.results(partial(_nonfinite_objective, xp), x0, **options)
    assert int(answer.status) == stx.Status.UNRESOLVED
    value = answer.value[0] if constrained else answer.value
    assert np.isnan(to_host_array(value)).all()


def test_quasi_newton_and_jit_reject_a_nonfinite_objective():
    x0 = jnp.zeros(2)
    objective = partial(_nonfinite_objective, jnp)
    assert int(minimize.results(objective, x0, method=BFGS()).status) != stx.Status.OK
    jitted = jax.jit(lambda x: minimize.results(objective, x))(x0)
    assert int(jitted.status) == stx.Status.UNRESOLVED


def _checked_residual(code):
    def residual(x, shift):
        status = jnp.asarray(int(code), dtype=jnp.int32)
        return stx.Result(x - shift, status, stx.Diagnostics())

    return residual


@pytest.mark.parametrize("code", [stx.Status.VIOLATED, stx.Status.UNRESOLVED, stx.Status.OK])
def test_empty_roots_report_the_checked_residual_status(code):
    empty = jnp.zeros((0,))
    for solve in (find_root.results, jax.jit(partial(find_root.results, _checked_residual(code)))):
        if solve is find_root.results:
            answer = solve(_checked_residual(code), empty, empty)
        else:
            answer = solve(empty, empty)
        assert int(answer.status) == code
        assert answer.value.shape == (0,)
        assert int(answer.diagnostics.iterations) == 0


@pytest.mark.torch
def test_empty_torch_roots_report_the_checked_residual_status():
    torch = pytest.importorskip("torch")
    empty = torch.zeros((0,), dtype=torch.float64)

    def residual(x, shift):
        status = torch.tensor(int(stx.Status.VIOLATED), dtype=torch.int32)
        return stx.Result(x - shift, status, stx.Diagnostics())

    answer = find_root.results(residual, empty, empty)
    assert int(answer.status) == stx.Status.VIOLATED


def test_empty_minimize_rejects_a_nonfinite_objective():
    empty = jnp.zeros((0,))
    assert int(minimize.results(lambda x: jnp.sum(x**2), empty).status) == stx.Status.OK
    answer = minimize.results(lambda x: jnp.sum(x**2) + jnp.nan, empty)
    assert int(answer.status) == stx.Status.UNRESOLVED
