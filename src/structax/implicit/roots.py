"""Damped Newton solves and reusable linearizations at the returned root."""

from typing import Any, Literal

from array_api_compat import array_namespace

from ..api import factor
from ..api import results as execute_results
from ..api.defaults import default_rules
from ..api.domain_functions import implicit_function
from ..backends import CachedFactors, array_dtype, backend_of, canonical_dtype, implicit_kernel
from ..kernels.callbacks import OperatorFactory, TreeCallback
from ..limits import Limits, strict_bool
from ..methods import Method, resolve_derivative_method
from ..operators import Operator, jacobian, linear
from ..queries import solve as linear_solve
from ..result import Diagnostics, Result, Status
from ..rules import Rules
from ._iteration import (
    _default_limits,
    _iteration_result,
    _norm,
    _Point,
    _validate_iteration,
)
from .coordinates import batch_solve, coordinate_solve, require_explicit_parameters


def _save_linear(operator, method, limits, rules, backend):
    # Newton's last step used the Jacobian at the PREVIOUS point. Factor at the
    # returned point once, in the primal, and retain it for every derivative solve.
    # Iterative methods retain the operator without forcing a dense factorization.
    saved = (
        factor(operator, for_queries=linear_solve, limits=limits, rules=rules)
        if method is None
        else operator
    )
    return CachedFactors.capture(backend, saved)


def _root_jacobian(function, x, *params):
    if array_dtype(x).kind != "c":
        return jacobian(function, x, *params)

    # The general differential operator API accepts real coordinates only.
    def action(vector, point, *parameters):
        return backend_of(point).jvp(lambda u: function(u, *parameters), point, vector)

    def adjoint(vector, point, *parameters):
        return backend_of(point).vjp(lambda u: function(u, *parameters), point, vector)

    return linear(
        action,
        (x.shape[0], x.shape[0]),
        canonical_dtype(x),
        adjoint=adjoint,
        inputs=(x, *params),
    )


def _backtrack(backend, xp, evaluate, point, direction, atol):
    def trial(scale, previous):
        candidate = evaluate(point.x + scale * direction, previous)
        target = (1 - 1e-4 * scale) * point.norm
        accepted = (candidate.checked_status(xp) == int(Status.OK)) & (
            (candidate.norm <= atol) | (candidate.norm < target)
        )
        return candidate, accepted

    def halve(state):
        attempts, scale, previous, _ = state
        scale = scale / 2
        return attempts + 1, scale, *trial(scale, previous)

    scale = xp.ones_like(xp.real(point.x[0]))
    attempts = backend.asarray(1, like=point.x, dtype=xp.int32)
    _, _, candidate, accepted = backend.while_loop(
        lambda state: (state[0] < 20) & ~state[3], halve, (attempts, scale, *trial(scale, point))
    )
    return candidate, accepted


def _newton(backend, evaluate, step, x0, atol, max_iterations):
    xp = array_namespace(x0)

    def more(state):
        point, iterations, status = state
        return (status == int(Status.OK)) & (point.norm > atol) & (iterations < max_iterations)

    def advance(state):
        point, iterations, _ = state
        direction = step(point.x, -point.residual)

        def search():
            candidate, accepted = _backtrack(
                backend, xp, evaluate, point, xp.astype(direction.value, x0.dtype), atol
            )
            rejected = xp.where(
                candidate.status == int(Status.OK), int(Status.NOT_CONVERGED), candidate.status
            )
            status = xp.astype(xp.where(accepted, int(Status.OK), rejected), xp.int32)
            next_point = _Point(
                *(xp.where(accepted, new, old) for new, old in zip(candidate, point, strict=True))
            )
            return next_point, status

        point, status = backend.cond(direction.ok, search, lambda: (point, direction.status))
        return point, iterations + 1, status

    point = evaluate(x0)
    iterations = backend.asarray(0, like=x0, dtype=xp.int32)
    state = point, iterations, point.checked_status(xp)
    if max_iterations and x0.shape[0]:
        state = backend.while_loop(more, advance, state)
    point, iterations, status = state
    return _iteration_result(xp, point, status, iterations, atol)


def _vector_root(
    residual,
    x0,
    *args,
    jacobian=None,
    method=None,
    limits=None,
    atol=1e-10,
    max_iterations=50,
    rules=None,
    verify_residuals=True,
    derivative_method: Method | Literal["direct"] | None = None,
    iteration=None,
    primal_solver=None,
    certify=None,
    accept=None,
    origin="find_root",
) -> Result:
    """Vector root primitive with pluggable primal iteration and final certificate.

    ``accept(x, params)`` returns a status for a solution of any size, including
    none. ``certify`` then inspects the linearization of a nonempty solution.
    """
    xp = array_namespace(x0)
    if x0.ndim != 1 or not xp.isdtype(x0.dtype, ("real floating", "complex floating")):
        raise TypeError("x0 must be a one-dimensional inexact array")

    max_iterations = _validate_iteration(atol, max_iterations)
    derivative_method = resolve_derivative_method(method, derivative_method)
    limits = _default_limits(x0.shape[0], jacobian, method, limits)
    rules = default_rules if rules is None else rules
    backend = backend_of(x0)
    restore, params = backend.split_args(args)
    initial = backend.stop_gradient(x0)
    n = initial.shape[0]

    def accepted(x, status, arrays):
        if accept is None:
            return status
        return backend.cond(
            status == int(Status.OK), lambda: accept(x, restore(arrays)), lambda: status
        )

    def evaluate_residual(x, arrays):
        result = residual(x, *restore(arrays))
        return (result.value, result.status) if isinstance(result, Result) else (result, 0)

    def residual_value(x, *arrays):
        return evaluate_residual(x, arrays)[0]

    # An abstract output spec preserves the residual's precision for the adjoint.
    spec = backend.output_spec(residual_value, initial, *params, abstract_only=True)
    residual_dtype = None
    if spec is not None:
        shape, residual_dtype = spec
        if (
            shape != initial.shape
            or not xp.isdtype(residual_dtype, ("real floating", "complex floating"))
            or xp.isdtype(residual_dtype, "complex floating")
            != xp.isdtype(initial.dtype, "complex floating")
        ):
            raise TypeError("residual must return an inexact array with the shape and field of x0")
        if not n:
            # No coordinate can violate the equation, but its checks still can.
            _, code = evaluate_residual(initial, params)
            status = accepted(initial, backend.asarray(code, like=initial, dtype=xp.int32), params)
            zero = backend.asarray(0, like=initial, dtype=xp.int32)
            norm = _norm(xp.zeros_like(initial, dtype=residual_dtype))
            return _root_result(initial, status, zero, norm, origin)

    def operator_at(x, *arrays):
        if jacobian is None:
            return _root_jacobian(residual_value, x, *arrays)
        return jacobian(x, *restore(arrays))

    def solve(operator, rhs, selected=method):
        return execute_results(
            linear_solve(operator, rhs, method=selected),
            limits=limits,
            verify_residuals=verify_residuals,
            rules=rules,
        )

    def primal(initial, arrays):
        def evaluate(x, previous=None):
            # Eager Newton skips residual calls at nonfinite trial points. Keep the
            # last evaluated status if the remaining trial coordinates are invalid.
            if spec is None and iteration is None and not xp.all(xp.isfinite(x)):
                if previous is not None:
                    return previous._replace(x=x)
                norm = backend.asarray(float("nan"), like=x, dtype=xp.real(x).dtype)
                zero = backend.asarray(0, like=x, dtype=xp.int32)
                return _Point(x, x, norm, zero)
            f, status = evaluate_residual(x, arrays)
            return _Point(x, f, _norm(f), backend.asarray(status, like=x, dtype=xp.int32))

        if primal_solver is None:
            x, status, iterations, norm = (iteration or _newton)(
                backend,
                evaluate,
                lambda x, rhs: solve(operator_at(x, *arrays), rhs),
                initial,
                atol,
                max_iterations,
            )
        else:
            x, status, iterations, norm = primal_solver(initial, restore(arrays))
        status = accepted(x, status, arrays)
        if n and certify is not None:
            status = backend.cond(
                status == int(Status.OK), lambda: certify(x, restore(arrays)), lambda: status
            )
        saved = (
            _save_linear(operator_at(x, *arrays), derivative_method, limits, rules, backend)
            if n
            else ()
        )
        return xp.where(status == int(Status.OK), x, float("nan")), status, iterations, norm, saved

    def tangent(inputs, directions, result):
        _, arrays = inputs
        _, darrays = directions
        x, status, _, _, saved = result

        def differentiate():
            if not n:
                return xp.zeros_like(x)
            df = backend.jvp(lambda p: residual_value(x, *p), arrays, darrays, like=x)
            dx = solve(saved.restore(), -df, derivative_method)
            return xp.where(dx.ok, xp.astype(dx.value, x.dtype), float("nan"))

        dx = backend.cond(
            status == int(Status.OK), differentiate, lambda: xp.full_like(x, float("nan"))
        )
        return dx, None, None, None, backend.tree_map(lambda _: None, saved)

    def pullback(inputs, result, cotangents):
        _, arrays = inputs
        x, status, _, _, saved = result
        bar, _, _, _, _ = cotangents
        if bar is None:
            return None, (None,) * len(arrays)

        def failed():
            # Recovery sends a zero seed for the entire rejected solve.
            return backend.cond(
                xp.all(bar == 0),
                lambda: backend.cotangent_fill(arrays, 0),
                lambda: backend.cotangent_fill(arrays, float("nan")),
            )

        def differentiate():
            if not n:
                return backend.cotangent_fill(arrays, 0)
            rhs = (
                xp.astype(bar, xp.result_type(x.dtype, residual_dtype))
                if residual_dtype is not None
                else bar
            )
            dual = solve(saved.restore().H, rhs, derivative_method)

            def transpose():
                seed = -dual.value
                if residual_dtype is not None:
                    seed = xp.astype(seed, residual_dtype)
                return backend.vjp(lambda p: residual_value(x, *p), arrays, seed)

            return backend.cond(dual.ok, transpose, failed)

        return None, backend.cond(status == int(Status.OK), differentiate, failed)

    solve_root = backend.implicit(primal, jvp=tangent, vjp=pullback)
    x, status, iterations, norm, _ = solve_root(initial, params)
    return _root_result(x, status, iterations, backend.stop_gradient(norm), origin)


def _root_result(x, status, iterations, norm, origin):
    missing = array_namespace(norm).full_like(norm, float("nan"))
    return Result(
        x, status, Diagnostics(missing, iterations, missing, residual_norm=norm, origin=origin)
    )


@implicit_function
def find_root(
    residual: TreeCallback[Any],
    x0: Any,
    *args: Any,
    jacobian: OperatorFactory[Operator] | None = None,
    inner_method: Method | None = None,
    atol: float = 1e-10,
    max_iterations: int = 50,
    derivative_method: Method | Literal["direct"] | None = None,
    holomorphic: bool = True,
    ndims: int = 0,
    in_axes: int | None | tuple[int | None, ...] = None,
    rules: Rules | None = None,
    limits: Limits | None = None,
    verify_residuals: bool = True,
) -> Result[Any]:
    """Solve ``residual(x, *args) = 0`` by damped Newton iteration.

    States may be scalars, ND arrays or PyTrees of inexact arrays. The residual
    preserves their tree, leaf shapes and fields. ``jacobian(x, *args)`` returns
    an operator on flattened coordinates in the tree order of the state's array
    library, with each leaf in row-major order: JAX sorts dict keys, and PyTorch
    states use PyTorch's own PyTree registry, which keeps insertion order.
    The default uses AD. Up to 256 default coordinates receive
    a dense formation budget; larger systems need structure, an iterative
    ``inner_method`` or explicit ``limits``.

    Complex states are holomorphic by default. ``holomorphic=False`` represents
    each complex leaf by its real entries followed by its imaginary entries;
    mixed real/complex trees are then allowed. A supplied Jacobian must act on
    these real coordinates. Returned values retain the original shapes/dtypes.

    ``ndims`` identifies independent leading state axes. The function sees
    one state at a time. Arguments are shared unless ``in_axes=0`` maps every
    argument, or a tuple of None/0 selects mapped arguments. Mapped argument
    leaves share the state batch shape. Status and diagnostics have that shape.
    JAX maps solves with vmap. Eager PyTorch ndims batches execute sequentially.
    Native torch.func.vmap and torch.compile use masked dense iterations for
    float32 or float64 tensor states of 1–256 coordinates with default direct
    solvers and pure tensor callbacks. For compiled batches, use ndims and
    in_axes. Compiled reverse mode uses autograd.grad. Apply torch.func
    transforms to the eager function.

    Success requires a finite state and residual norm <= ``atol``. Failures
    return NaN values and first derivatives with the failure status. Derivatives
    with respect to ``args`` use the implicit equation at the returned point;
    ``x0`` only selects a solution branch and has zero derivative.

    Derivatives flow through ``args`` only. Pass every parameter you
    differentiate, trace or map as an argument: a PyTorch tensor that requires a
    gradient or a JAX tracer captured by the residual's closure, its default
    values or ``functools.partial`` raises ``ValueError`` instead of silently
    receiving a zero derivative.

    ``inner_method`` controls Newton's linear solves. ``derivative_method`` defaults to
    that method; ``derivative_method="direct"`` explicitly selects direct solves
    for both JVP and VJP. Direct derivatives retain one factor at the final
    point, including when no Newton steps are needed, and never refactor in AD.
    Iterative derivatives retain the operator. Diagnostics are nondifferentiable.
    Only first derivatives are supported.

    Examples:
        Square roots, and the derivative of a root with respect to its argument:

        >>> import jax
        >>> from structax.implicit import find_root
        >>> def residual(x, c):
        ...     return x**2 - c
        >>> print(find_root(residual, np.ones(2), np.array([4.0, 9.0])))
        [2. 3.]
        >>> print(jax.grad(lambda c: find_root(residual, np.ones(1), c)[0])(np.array([4.0])))
        [0.25]
    """
    verify_residuals = strict_bool(verify_residuals)
    if inner_method is not None and not isinstance(inner_method, Method):
        raise TypeError("inner_method must be a Method or None")
    require_explicit_parameters(residual)
    kernel = implicit_kernel(x0, args)
    if kernel is not None:
        return kernel(
            "find_root",
            residual,
            x0,
            args,
            ndims,
            in_axes,
            atol,
            max_iterations,
            (jacobian, inner_method, limits, rules),
            derivative_method,
        )
    options = dict(
        method=inner_method,
        limits=limits,
        atol=atol,
        max_iterations=max_iterations,
        verify_residuals=verify_residuals,
        rules=rules,
        derivative_method=derivative_method,
    )
    return batch_solve(
        lambda initial, *params: coordinate_solve(
            _vector_root,
            residual,
            initial,
            params,
            jacobian,
            not holomorphic,
            options,
            residual=True,
        ),
        x0,
        args,
        ndims,
        in_axes,
    )
