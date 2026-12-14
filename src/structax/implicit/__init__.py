"""Roots, stationary points and accelerated fixed points with implicit derivatives.

`find_root`, `minimize` and `fixed_point` run an iteration forward and
differentiate its answer by the implicit function theorem: the derivative is one
planned linear solve with the Jacobian at the solution, so no iteration is
differentiated. `BFGS` and `LBFGS` name quasi-Newton solvers for `minimize`.
Call the function’s `.results(...)` method to retain status and diagnostics with the solution.
"""

from functools import partial
from math import isfinite
from operator import index
from typing import Any, Literal

from ..api.domain_functions import domain_function
from ..kernels.callbacks import OperatorFactory, TreeCallback
from ..limits import Limits as Limits
from ..methods import Method as Method
from ..operators import Operator as Operator
from ..result import Result
from ..rules import Rules as Rules
from ._coords import batch_solve, coordinate_solve
from ._solvers import (
    BFGS,
    LBFGS,
    _anderson,
    _derivative_method,
    _vector_minimize,
    _vector_root,
    require_explicit_parameters,
)


@domain_function
def find_root(
    residual: TreeCallback[Any],
    x0: Any,
    *args: Any,
    jacobian: OperatorFactory[Operator] | None = None,
    inner_method: Method | None = None,
    limits: Limits | None = None,
    atol: float = 1e-10,
    max_iterations: int = 50,
    rules: Rules | None = None,
    derivative_method: Method | Literal["direct"] | None = None,
    derivative_rtol: float | None = None,
    holomorphic: bool = True,
    ndims: int = 0,
    in_axes: int | None | tuple[int | None, ...] = None,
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
    JAX maps solves with vmap; PyTorch executes the batch sequentially.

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
    that method; ``derivative_method="direct"`` explicitly selects direct solves.
    ``derivative_rtol`` overrides the iterative relative tolerance
    for both JVP and VJP. Direct derivatives retain one factor at the final
    point, including when no Newton steps are needed, and never refactor in AD.
    Iterative derivatives retain the operator. Diagnostics are nondifferentiable.
    Only first derivatives are supported.
    """
    if inner_method is not None and not isinstance(inner_method, Method):
        raise TypeError("inner_method must be a Method or None")
    require_explicit_parameters(residual)
    options = dict(
        method=inner_method,
        limits=limits,
        atol=atol,
        max_iterations=max_iterations,
        rules=rules,
        derivative_method=derivative_method,
        derivative_rtol=derivative_rtol,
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


@domain_function
def minimize(
    objective: TreeCallback[Any],
    x0: Any,
    *args: Any,
    hessian: OperatorFactory[Operator] | None = None,
    method: BFGS | LBFGS | None = None,
    inner_method: Method | None = None,
    constraints: tuple[Operator, Any] | None = None,
    verify_minimum: bool = True,
    limits: Limits | None = None,
    atol: float = 1e-10,
    max_iterations: int = 50,
    rules: Rules | None = None,
    derivative_method: Method | Literal["direct"] | None = None,
    derivative_rtol: float | None = None,
    ndims: int = 0,
    in_axes: int | None | tuple[int | None, ...] = None,
) -> Result[Any]:
    """Minimize a real scalar objective, optionally subject to ``A @ x = b``.

    States may be arrays or PyTrees, with the batching controls of `find_root`.
    Complex leaves use real coordinates; Hessians and constraint columns act on
    that flattened order (real then imaginary per complex leaf). Constraints
    are shared across independent batches. Constrained results are
    ``(state, multiplier)``, satisfying ``grad(f) + A.H @ multiplier = 0``.
    Arguments and the numeric leaves of ``constraints=(A, b)`` are differentiable.
    As in `find_root`, a differentiable array captured by the objective raises
    ``ValueError``; pass it as an argument.

    ``BFGS()`` and ``LBFGS(history_size=10)`` select Armijo quasi-Newton iterations.
    When both the predicted decrease and the observed increase fit within
    twice machine epsilon times the objective magnitude, a finite descent
    step may finish if its gradient norm already meets ``atol``.
    `method=None` selects Newton, with `inner_method` choosing its linear solver.
    Constraints cannot be combined
    with BFGS or LBFGS. Every method differentiates the exact final Hessian/KKT
    equation, using the same derivative controls as `find_root`.

    By default, Hessian/KKT inertia certifies strict local minimality, including
    stationary initial states. Singular solutions are UNRESOLVED and negative
    feasible curvature is VIOLATED. Set ``verify_minimum=False`` to request only
    stationarity, useful for matrix-free solves without a certificate budget.
    Certificates obey ``limits`` and do not establish global convexity.
    Every method also evaluates the objective at the returned state: a nonfinite
    value is UNRESOLVED, even when its gradient and Hessian are finite.
    """
    if inner_method is not None and not isinstance(inner_method, Method):
        raise TypeError("inner_method must be a Method or None")
    require_explicit_parameters(objective)
    options = dict(
        method=method,
        inner_method=inner_method,
        constraints=constraints,
        verify_minimum=verify_minimum,
        limits=limits,
        atol=atol,
        max_iterations=max_iterations,
        rules=rules,
        derivative_method=derivative_method,
        derivative_rtol=derivative_rtol,
    )
    return batch_solve(
        lambda initial, *params: coordinate_solve(
            _vector_minimize, objective, initial, params, hessian, True, options
        ),
        x0,
        args,
        ndims,
        in_axes,
    )


@domain_function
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
    limits: Limits | None = None,
    rules: Rules | None = None,
    holomorphic: bool = True,
    ndims: int = 0,
    in_axes: int | None | tuple[int | None, ...] = None,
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
    derivative_method = _derivative_method(None, derivative_method, derivative_rtol)
    derivative_rtol = None
    require_explicit_parameters(function)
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


__all__ = ["find_root", "minimize", "fixed_point", "BFGS", "LBFGS"]
