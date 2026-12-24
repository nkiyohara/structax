"""Fixed-point residuals and Anderson acceleration."""

from functools import partial
from math import isfinite
from operator import index
from typing import Any, Literal

from array_api_compat import array_namespace, device

from ..api.domain_functions import implicit_function
from ..backends import implicit_kernel
from ..kernels.callbacks import OperatorFactory, TreeCallback
from ..limits import Limits, strict_bool
from ..methods import Method, resolve_derivative_method
from ..operators import Operator
from ..result import Result, Status
from ..rules import Rules
from ._iteration import _iteration_result
from .coordinates import batch_solve, coordinate_solve, require_explicit_parameters
from .roots import _vector_root


def _anderson_weights(xp, residuals, active, regularization):
    """Constrained least squares on a small, scaled residual Gram matrix."""
    # Keep the ridge above Gram rounding error for collinear finite histories.
    capacity = residuals.shape[0]
    regularization = max(
        regularization, 10 * capacity * float(xp.finfo(xp.real(residuals).dtype).eps)
    )
    scale = xp.max(xp.abs(residuals))
    residuals = residuals / xp.where(scale > 0, scale, 1)
    gram = xp.conj(residuals) @ xp.linalg.matrix_transpose(residuals)
    scale = xp.max(xp.abs(gram))
    gram = gram / xp.where(scale > 0, scale, 1)
    diagonal = xp.astype(xp.where(active, regularization, 1), gram.dtype)
    identity = xp.eye(capacity, dtype=gram.dtype, device=device(gram))
    weights = xp.linalg.solve(gram + identity * diagonal, xp.astype(active, gram.dtype))
    return weights / xp.sum(weights)


def _anderson(
    backend, evaluate, step, initial, atol, max_iterations, *, history_size, damping, regularization
):
    del step  # Fixed-point iteration never requests a Newton step.
    xp = array_namespace(initial)
    capacity = max(1, min(history_size, initial.shape[0] + 1))
    slots = xp.arange(capacity, dtype=xp.int32, device=device(initial))

    def more(state):
        point, iterations, _, _ = state
        return (
            (point.checked_status(xp) == int(Status.OK))
            & (point.norm > atol)
            & (iterations < max_iterations)
        )

    def advance(state):
        point, iterations, points, images = state
        candidate = xp.astype(point.x - damping * point.residual, initial.dtype)
        if capacity > 1:
            slot = (slots == iterations % capacity)[:, None]
            points = xp.where(slot, point.x, points)
            image = xp.astype(point.x - point.residual, initial.dtype)
            images = xp.where(slot, image, images)

            def accelerate():
                weights = _anderson_weights(
                    xp, images - points, slots <= iterations, regularization
                )
                accelerated = weights @ ((1 - damping) * points + damping * images)
                return xp.astype(
                    xp.where(xp.all(xp.isfinite(accelerated)), accelerated, candidate),
                    initial.dtype,
                )

            candidate = backend.cond(iterations > 0, accelerate, lambda: candidate)
        return evaluate(candidate), iterations + 1, points, images

    storage = xp.zeros((capacity, initial.shape[0]), dtype=initial.dtype, device=device(initial))
    iterations = backend.asarray(0, like=initial, dtype=xp.int32)
    state = evaluate(initial), iterations, storage, storage
    if max_iterations and initial.shape[0]:
        state = backend.while_loop(more, advance, state)
    point, iterations, _, _ = state
    return _iteration_result(xp, point, point.checked_status(xp), iterations, atol)


@implicit_function
def fixed_point(
    function: TreeCallback[Any],
    x0: Any,
    *args: Any,
    residual_jacobian: OperatorFactory[Operator] | None = None,
    history_size: int = 5,
    damping: Any = 1.0,
    regularization: Any = 1e-8,
    atol: float = 1e-10,
    max_iterations: int = 50,
    derivative_method: Method | Literal["direct"] | None = None,
    derivative_rtol: float | None = None,
    holomorphic: bool = True,
    ndims: int = 0,
    in_axes: int | None | tuple[int | None, ...] = None,
    rules: Rules | None = None,
    limits: Limits | None = None,
    verify_residuals: bool = True,
) -> Result[Any]:
    """Solve ``x = function(x, *args)`` with Anderson acceleration.

    Coordinates and batches follow `find_root`. ``history_size=0`` selects
    ordinary damped fixed-point iteration; otherwise at most ``history_size``
    recent points are mixed by a regularized residual least-squares solve.
    ``damping`` is in (0, 1], and ``regularization`` is positive, relative to the
    largest Gram entry, with a dtype-dependent rounding floor. The small history
    system uses O(history_size**2) storage,
    besides O(history_size * coordinates) for the points. Nonfinite accelerated
    proposals fall back to one damped fixed-point step.

    AD solves ``(I - J_function) dx = d_function`` at the returned point, without
    differentiating the iteration history. An optional ``residual_jacobian`` supplies the
    Jacobian of the RESIDUAL ``x - function(x, *args)`` in flattened coordinates.
    ``derivative_method`` controls both derivative directions; direct derivatives
    save a factor in the primal. Success requires the fixed-point residual norm
    <= ``atol``. Divergence/exhaustion returns a failure status and NaN values
    and derivatives. Anderson acceleration does not guarantee convergence.

    The residual is measured at the state the function receives and the solver
    returns, with every leaf in its own dtype. A float32 leaf beside float64
    leaves therefore converges only as far as float32 resolves ``x - function(x)``;
    choose ``atol`` accordingly. As in `find_root`, a differentiable array
    captured by ``function`` raises ``ValueError``; pass it as an argument.

    Anderson, *Iterative Procedures for Nonlinear Integral Equations*, JACM 1965,
    DOI: 10.1145/321296.321305.
    """
    verify_residuals = strict_bool(verify_residuals)
    require_explicit_parameters(function)
    kernel = implicit_kernel(x0, args)
    if kernel is not None:
        return kernel(
            "fixed_point",
            function,
            x0,
            args,
            ndims,
            in_axes,
            atol,
            max_iterations,
            (residual_jacobian, limits, rules, derivative_rtol),
            derivative_method,
            history=history_size,
            damping=damping,
            ridge=regularization,
        )
    derivative_method = resolve_derivative_method(None, derivative_method, derivative_rtol)
    derivative_rtol = None
    history_size = index(history_size)
    if history_size < 0:
        raise ValueError("history_size must be nonnegative")
    if not isfinite(damping) or not 0 < damping <= 1:
        raise ValueError("damping must be finite and in (0, 1]")
    if not isfinite(regularization) or regularization <= 0:
        raise ValueError("regularization must be finite and positive")
    iteration = partial(
        _anderson, history_size=history_size, damping=damping, regularization=regularization
    )
    options = dict(
        method=derivative_method,
        derivative_method=derivative_method,
        derivative_rtol=derivative_rtol,
        limits=limits,
        verify_residuals=verify_residuals,
        rules=rules,
        atol=atol,
        max_iterations=max_iterations,
        iteration=iteration,
        origin="fixed_point",
    )

    return batch_solve(
        lambda initial, *params: coordinate_solve(
            _vector_root,
            function,
            initial,
            params,
            residual_jacobian,
            not holomorphic,
            options,
            residual=True,
            fixed=True,
        ),
        x0,
        args,
        ndims,
        in_axes,
    )
