"""Stationary points, equality constraints and local inertia certificates."""

from typing import Any, Literal

from array_api_compat import array_namespace

from ..api import results as execute_results
from ..api.defaults import default_rules
from ..api.domain_functions import implicit_function
from ..backends import array_dtype, backend_of, implicit_kernel
from ..errors import PlanningError
from ..kernels.callbacks import OperatorFactory, TreeCallback
from ..limits import Limits, strict_bool
from ..methods import Method
from ..operators import Operator, block, dense, hessian
from ..properties import assume, hermitian
from ..queries import apply, eigvals, inertia
from ..result import Diagnostics, Result, Status
from ..rules import Rules
from ._iteration import _default_limits, _validate_iteration
from .coordinates import batch_solve, coordinate_solve, require_explicit_parameters
from .quasi_newton import BFGS, LBFGS, _quasi_newton
from .roots import _vector_root


def _minimum_certificate(operator, positive, negative, limits, rules, verify_residuals):
    operator = assume(operator, hermitian)
    try:
        # Prefer algebraic sign counts and checked sparse LDL. Dense eigh can
        # also supply a congruence, so exclude it here: rounded eigenvalues need
        # the scale-relative resolution check below, even in inertia queries.
        counts = execute_results(
            inertia(operator),
            limits=limits,
            verify_residuals=verify_residuals,
            rules=rules.without("inertia_spectral", "eigh"),
        )
    except PlanningError:
        spectrum = execute_results(
            eigvals(operator), limits=limits, verify_residuals=verify_residuals, rules=rules
        )
        xp = array_namespace(spectrum.value)
        values = xp.real(spectrum.value)
        # A tiny computed eigenvalue of a rank-deficient KKT matrix is not a
        # certificate of regularity. This is a resolution check, not truncation
        # or regularization of the solve.
        scale = xp.max(xp.abs(values)) if values.shape[0] else xp.sum(values)
        threshold = values.shape[0] * xp.finfo(values.dtype).eps * scale
        p, n = (
            xp.sum(xp.astype(values > threshold, xp.int32)),
            xp.sum(xp.astype(values < -threshold, xp.int32)),
        )
        z = values.shape[0] - p - n
        status = spectrum.status
    else:
        xp = array_namespace(counts.value)
        p, n, z = counts.value
        status = counts.status
    code = xp.where(
        z > 0,
        int(Status.UNRESOLVED),
        xp.where(
            (p == positive) & (n == negative),
            int(Status.OK),
            int(Status.VIOLATED),
        ),
    )
    return xp.astype(xp.where(status == int(Status.OK), code, status), xp.int32)


def _objective_hessian(objective, backend):
    def coefficient(x, *params):
        restore, arrays = backend.split_args(params)
        return hessian(lambda u, *p: objective(u, *restore(p)), x, *arrays)

    return coefficient


def _vector_minimize(
    objective,
    x0,
    *args,
    hessian=None,
    method: BFGS | LBFGS | None = None,
    inner_method: Method | None = None,
    constraints=None,
    limits=None,
    atol=1e-10,
    max_iterations=50,
    rules=None,
    verify_residuals=True,
    derivative_method: Method | Literal["direct"] | None = None,
    derivative_rtol=None,
    verify_minimum=True,
) -> Result:
    """One vector-coordinate minimization path for all primal methods."""
    if method is not None and not isinstance(method, BFGS):
        raise TypeError(
            "minimize method must be BFGS(), LBFGS(), or None; use inner_method for Newton solves"
        )
    optimizer = method
    if optimizer is not None and constraints is not None:
        raise ValueError("BFGS and LBFGS currently support unconstrained minimization only")
    max_iterations = _validate_iteration(atol, max_iterations)
    rules = default_rules if rules is None else rules
    backend = backend_of(x0)
    gradient = backend.grad(objective)
    if x0.ndim != 1 or array_dtype(x0).kind != "f":
        raise TypeError("minimize needs a one-dimensional real floating point x0")
    xp = array_namespace(x0)
    n = x0.shape[0]
    if optimizer is not None:
        if inner_method is not None:
            raise ValueError(
                "inner_method applies to Newton; use BFGS.inner_method for derivative solves"
            )
        inner_method = optimizer.inner_method
    if constraints is None:
        m = 0
    else:
        a, b = constraints
        a = a if isinstance(a, Operator) else dense(a)
        m = a.shape[0]
        if a.shape[1] != n or getattr(b, "shape", None) != (m,):
            raise ValueError("constraints require A of shape (m, n) and b of shape (m,)")
        if (a.dtype not in (None, "real") and array_dtype(a.dtype).kind != "f") or array_dtype(
            b
        ).kind != "f":
            raise TypeError("constraints must be real floating point")
    limits = _default_limits(n + m, hessian, inner_method, limits)
    if hessian is None:
        hessian = _objective_hessian(objective, backend)

    def finite_objective(x, params):
        # Newton reads only the gradient and Hessian. A stationary point of a
        # nonfinite objective is not a minimizer of it.
        finite = xp.all(xp.isfinite(objective(x, *params)))
        return xp.astype(xp.where(finite, int(Status.OK), int(Status.UNRESOLVED)), xp.int32)

    if constraints is None:

        def certify(x, params):
            return _minimum_certificate(hessian(x, *params), n, 0, limits, rules, verify_residuals)

        def quasi_newton(initial, params):
            return _quasi_newton(
                objective,
                gradient,
                initial,
                params,
                optimizer,
                atol,
                max_iterations,
                rules,
                limits,
                verify_residuals,
            )

        return _vector_root(
            gradient,
            x0,
            *args,
            jacobian=hessian,
            method=inner_method,
            limits=limits,
            atol=atol,
            max_iterations=max_iterations,
            verify_residuals=verify_residuals,
            rules=rules,
            primal_solver=quasi_newton if optimizer is not None else None,
            certify=certify if verify_minimum else None,
            accept=finite_objective,
            derivative_method=derivative_method,
            derivative_rtol=derivative_rtol,
            origin="minimize",
        )

    def residual(z, params, operator, target):
        x, multiplier = z[:n], z[n:]
        primal, dual = execute_results(
            (apply(operator, x), apply(operator.H, multiplier)),
            limits=limits,
            verify_residuals=verify_residuals,
            rules=rules,
        )
        value = xp.concat((gradient(x, *params) + dual.value, primal.value - target))
        return Result(value, xp.maximum(primal.status, dual.status), Diagnostics())

    def kkt(z, params, operator, target):
        return assume(
            block(
                [
                    [hessian(z[:n], *params), operator.H],
                    [operator, None],
                ]
            ),
            hermitian,
        )

    def certify_kkt(z, params):
        return _minimum_certificate(kkt(z, *params), n, m, limits, rules, verify_residuals)

    initial = xp.concat((x0, xp.zeros_like(b)))
    answer = _vector_root(
        residual,
        initial,
        args,
        a,
        b,
        jacobian=kkt,
        method=inner_method,
        limits=limits,
        atol=atol,
        max_iterations=max_iterations,
        verify_residuals=verify_residuals,
        rules=rules,
        certify=certify_kkt if verify_minimum else None,
        accept=lambda z, params: finite_objective(z[:n], params[0]),
        derivative_method=derivative_method,
        derivative_rtol=derivative_rtol,
        origin="minimize",
    )
    return Result((answer.value[:n], answer.value[n:]), answer.status, answer.diagnostics)


@implicit_function
def minimize(
    objective: TreeCallback[Any],
    x0: Any,
    *args: Any,
    hessian: OperatorFactory[Operator] | None = None,
    method: BFGS | LBFGS | None = None,
    inner_method: Method | None = None,
    constraints: tuple[Operator, Any] | None = None,
    verify_minimum: bool = True,
    atol: float = 1e-10,
    max_iterations: int = 50,
    derivative_method: Method | Literal["direct"] | None = None,
    derivative_rtol: float | None = None,
    ndims: int = 0,
    in_axes: int | None | tuple[int | None, ...] = None,
    rules: Rules | None = None,
    limits: Limits | None = None,
    verify_residuals: bool = True,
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
    verify_residuals = strict_bool(verify_residuals)
    if inner_method is not None and not isinstance(inner_method, Method):
        raise TypeError("inner_method must be a Method or None")
    require_explicit_parameters(objective)
    kernel = implicit_kernel(x0, args)
    if kernel is not None:
        return kernel(
            "minimize",
            objective,
            x0,
            args,
            ndims,
            in_axes,
            atol,
            max_iterations,
            (hessian, method, inner_method, constraints, limits, rules, derivative_rtol),
            derivative_method,
            verify=verify_minimum,
        )
    options = dict(
        method=method,
        inner_method=inner_method,
        constraints=constraints,
        verify_minimum=verify_minimum,
        limits=limits,
        atol=atol,
        max_iterations=max_iterations,
        verify_residuals=verify_residuals,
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
