"""Roots, stationary points and accelerated fixed points with implicit derivatives."""

import sys
from dataclasses import dataclass, field, replace
from functools import partial
from math import isfinite
from operator import index
from types import FunctionType, MethodType
from typing import Any, Literal, NamedTuple

from array_api_compat import array_namespace, device, is_torch_array

from ..api import factor
from ..api import results as execute_results
from ..api.defaults import default_rules
from ..backends import backend_of, canonical_dtype, register_kinds
from ..curvature import bfgs_inverse
from ..errors import PlanningError
from ..fields import static
from ..limits import Limits
from ..methods import Method
from ..operators import Operator, block, dense, hessian, jacobian, linear
from ..properties import assume, hermitian
from ..queries import apply, eigvals, inertia
from ..queries import solve as linear_solve
from ..result import Diagnostics, Result, Status
from ._coords import Trees

_CLOSED_OVER = (
    "implicit solvers differentiate only through *args; pass closed-over parameters as arguments"
)


def _differentiated(value):
    """Whether an array is being traced or differentiated by its library."""
    if is_torch_array(value):
        if value.requires_grad:
            return True
        from torch.autograd.forward_ad import unpack_dual

        return unpack_dual(value).tangent is not None
    jax = sys.modules.get("jax")
    return jax is not None and isinstance(value, jax.core.Tracer)


def require_explicit_parameters(function):
    """Refuse differentiable arrays that a solver function captures.

    The implicit derivative pairs the solution with ``args`` only. A captured
    PyTorch tensor that requires a gradient, or a captured JAX tracer, would
    silently receive a zero derivative. Closure cells, default values and
    ``functools.partial`` bindings are searched, through tuples, lists, dicts
    and captured functions.
    """
    pending, seen = [function], set()
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if _differentiated(value):
            raise ValueError(_CLOSED_OVER)
        if isinstance(value, (tuple, list)):
            pending.extend(value)
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, partial):
            pending.extend((value.func, *value.args, *value.keywords.values()))
        elif isinstance(value, MethodType):
            pending.append(value.__func__)
        elif isinstance(value, FunctionType):
            for cell in value.__closure__ or ():
                try:
                    pending.append(cell.cell_contents)
                except ValueError:  # A cell that is still empty holds nothing.
                    pass
            pending.extend(value.__defaults__ or ())
            pending.extend((value.__kwdefaults__ or {}).values())


@dataclass(frozen=True)
class BFGS(Method):
    """BFGS primal iterations; implicit derivatives use the exact final Hessian.

    ``scale`` is the positive initial inverse-Hessian scale. ``inner_method`` optionally
    names the linear method used for implicit derivatives, such as ``stx.CG()``.
    The full history is retained, bounded by ``max_iterations``.
    """

    scale: float = static(default=1.0)
    inner_method: Method | None = None

    def __post_init__(self):
        self._real("scale", positive=True)
        if self.inner_method is not None and not isinstance(self.inner_method, Method):
            raise TypeError("BFGS inner_method must be a Method or None")


@dataclass(frozen=True)
class LBFGS(BFGS):
    """BFGS with only the most recent ``history_size`` curvature pairs."""

    history_size: int = static(default=10)

    def __post_init__(self):
        super().__post_init__()
        self._count("history_size")


@dataclass(frozen=True)
class _LinearState:
    arrays: tuple
    structure: object = field(metadata={"static": True})
    indices: tuple[int, ...] = field(metadata={"static": True})
    torch: bool = field(default=False, metadata={"static": True})

    @property
    def operator(self):
        leaves = tuple(self.arrays[i] for i in self.indices)
        return Trees(self.torch).unflatten(self.structure, leaves)


register_kinds(_LinearState, BFGS, LBFGS)


def _derivative_method(method, derivative_method, derivative_rtol):
    selected = method if derivative_method is None else derivative_method
    if isinstance(selected, str):
        if selected != "direct":
            raise ValueError('derivative_method must be a linear method, "direct", or None')
        selected = None
    if selected is not None and not isinstance(selected, Method):
        raise TypeError("derivative_method must be a Method, direct, or None")
    if derivative_rtol is not None:
        if not isfinite(derivative_rtol) or derivative_rtol < 0:
            raise ValueError("derivative_rtol must be finite and nonnegative")
        if selected is None or not hasattr(selected, "rtol"):
            raise ValueError("derivative_rtol requires an iterative method or derivative_method")
        selected = replace(selected, rtol=derivative_rtol)
    return selected


def _save_linear(operator, method, limits, rules, torch):
    # Newton's last step used the Jacobian at the PREVIOUS point. Factor at the
    # returned point once, in the primal, and retain it for every derivative solve.
    # Iterative methods retain the operator without forcing a dense factorization.
    saved = (
        factor(operator, for_queries=linear_solve, limits=limits, rules=rules)
        if method is None
        else operator
    )
    arrays, structure = Trees(torch).flatten(saved)
    # AD transforms each pytree leaf independently. Store a shared array only
    # once so reconstruction preserves Gram and adjoint identities after AD.
    positions, unique, indices = {}, [], []
    for array in arrays:
        if id(array) not in positions:
            positions[id(array)] = len(unique)
            unique.append(array)
        indices.append(positions[id(array)])
    return _LinearState(tuple(unique), structure, tuple(indices), torch)


def _default_limits(n, coefficient, method, limits):
    """Budget only the implicit solver's unconfigured default dense derivative."""
    if coefficient is None and method is None and limits is None:
        if n > 256:
            raise PlanningError(
                "implicit Newton solve",
                "default derivative",
                (f"{n} coordinates exceed the default dense cap of 256",),
                (
                    "supply a structured jacobian= or hessian=",
                    "select inner_method=stx.GMRES() (or stx.MINRES() for a Hermitian Hessian)",
                    "set limits=stx.Limits(max_dense_entries=n*n) to allow a larger dense solve",
                ),
            )
        return Limits(max_dense_entries=n * n)
    return Limits() if limits is None else limits


def _root_jacobian(function, x, *params):
    if canonical_dtype(x).kind != "c":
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


def _norm(vector):
    """A scaled Euclidean residual norm."""
    xp = array_namespace(vector)
    magnitudes = xp.abs(vector)
    if 0 in vector.shape:
        return xp.sum(magnitudes)
    scale = xp.max(magnitudes)
    normalized = vector / xp.where(scale == 0, 1, scale)
    return scale * xp.linalg.vector_norm(normalized)


class _Point(NamedTuple):
    x: Any
    residual: Any
    norm: Any
    status: Any

    def checked_status(self, xp):
        finite = xp.all(xp.isfinite(self.x)) & xp.isfinite(self.norm)
        code = xp.where(finite, int(Status.OK), int(Status.UNRESOLVED))
        return xp.astype(xp.where(self.status == int(Status.OK), code, self.status), xp.int32)


def _iteration_result(xp, point, status, iterations, atol):
    status = xp.where(
        (status == int(Status.OK)) & (point.norm > atol), int(Status.NOT_CONVERGED), status
    )
    return point.x, xp.astype(status, xp.int32), iterations, point.norm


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
    derivative_method: Method | Literal["direct"] | None = None,
    derivative_rtol=None,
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
    derivative_method = _derivative_method(method, derivative_method, derivative_rtol)
    limits = _default_limits(x0.shape[0], jacobian, method, limits)
    rules = default_rules if rules is None else rules
    backend = backend_of(x0)
    trees = Trees(backend.name == "torch")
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

    if jacobian is None:
        operator_at = partial(_root_jacobian, residual_value)
    else:

        def operator_at(x, *arrays):
            return jacobian(x, *restore(arrays))

    def solve(operator, rhs, selected=method):
        return execute_results(
            linear_solve(operator, rhs, method=selected),
            limits=limits,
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
            _save_linear(operator_at(x, *arrays), derivative_method, limits, rules, trees.torch)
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
            dx = solve(saved.operator, -df, derivative_method)
            return xp.where(dx.ok, xp.astype(dx.value, x.dtype), float("nan"))

        dx = backend.cond(
            status == int(Status.OK), differentiate, lambda: xp.full_like(x, float("nan"))
        )
        return dx, None, None, None, trees.map(lambda _: None, saved)

    def pullback(inputs, result, cotangents):
        _, arrays = inputs
        x, status, _, _, saved = result
        bar, _, _, _, _ = cotangents
        if bar is None:
            return None, (None,) * len(arrays)

        def failed():
            return backend.cotangent_fill(arrays, float("nan"))

        def differentiate():
            if not n:
                return backend.cotangent_fill(arrays, 0)
            rhs = (
                xp.astype(bar, xp.result_type(x.dtype, residual_dtype))
                if residual_dtype is not None
                else bar
            )
            dual = solve(saved.operator.H, rhs, derivative_method)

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


def _quasi_newton(
    objective, gradient, initial, params, optimizer, atol, max_iterations, rules, limits
):
    xp = array_namespace(initial)
    backend = backend_of(initial)
    capacity = (
        min(optimizer.history_size, max_iterations)
        if isinstance(optimizer, LBFGS)
        else max_iterations
    )
    capacity = max(1, capacity)
    history = xp.broadcast_to(xp.zeros_like(initial)[:, None], (initial.shape[0], capacity))

    def evaluate(x):
        g = gradient(x, *params)
        return x, g, _norm(g), objective(x, *params)

    def finite(point):
        x, _, norm, value = point
        return xp.all(xp.isfinite(x)) & xp.isfinite(norm) & xp.isfinite(value)

    def advance(state):
        point, steps, changes, iterations, _ = state
        x, g, norm, value = point
        approximation = bfgs_inverse(steps, changes, scale=optimizer.scale)
        direction = execute_results(
            apply(approximation, -g),
            rules=rules,
            limits=replace(limits, max_dense_entries=0),
        )
        delta = xp.astype(direction.value, initial.dtype)
        slope = g @ delta

        def trial(scale):
            candidate = evaluate(x + scale * delta)
            # The two rounded objective values can reverse order at a minimum.
            # Only break a roundoff tie if the gradient already meets atol.
            decrease = -scale * slope
            resolution = 2 * xp.finfo(value.dtype).eps * xp.abs(value)
            stationary = (
                (candidate[2] <= atol)
                & (decrease <= resolution)
                & (candidate[3] - value <= resolution)
            )
            accepted = finite(candidate) & ((candidate[3] <= value - 1e-4 * decrease) | stationary)
            return candidate, accepted

        def halve(search):
            attempts, scale, _, _ = search
            scale = scale / 2
            return attempts + 1, scale, *trial(scale)

        one = xp.ones_like(norm)
        _, _, candidate, accepted = backend.while_loop(
            lambda search: (search[0] < 25) & ~search[3],
            halve,
            (0, one, *trial(one)),
        )
        accepted = accepted & (slope < 0) & direction.ok
        step, change = candidate[0] - x, candidate[1] - g
        curvature = step @ change
        reliable = accepted & (curvature > 1e-12 * _norm(step) * _norm(change))
        steps = xp.where(reliable, xp.concat((steps[:, 1:], step[:, None]), axis=1), steps)
        changes = xp.where(reliable, xp.concat((changes[:, 1:], change[:, None]), axis=1), changes)
        point = tuple(
            xp.where(accepted, new, old) for new, old in zip(candidate, point, strict=True)
        )
        status = xp.astype(xp.where(accepted, int(Status.OK), int(Status.NOT_CONVERGED)), xp.int32)
        status = xp.maximum(status, direction.status)
        return point, steps, changes, iterations + 1, status

    point = evaluate(initial)
    status = xp.astype(xp.where(finite(point), int(Status.OK), int(Status.UNRESOLVED)), xp.int32)
    iterations = xp.astype(xp.zeros_like(point[2]), xp.int32)
    point, _, _, iterations, status = (
        backend.while_loop(
            lambda state: (
                (state[4] == int(Status.OK)) & (state[0][2] > atol) & (state[3] < max_iterations)
            ),
            advance,
            (point, history, history, iterations, status),
        )
        if max_iterations
        else (point, history, history, iterations, status)
    )
    status = xp.astype(
        xp.where(
            (status == int(Status.OK)) & (point[2] > atol),
            int(Status.NOT_CONVERGED),
            status,
        ),
        xp.int32,
    )
    return xp.where(status == int(Status.OK), point[0], float("nan")), status, iterations, point[2]


def _minimum_certificate(operator, positive, negative, limits, rules):
    operator = assume(operator, hermitian)
    try:
        # Prefer algebraic sign counts and checked sparse LDL. Dense eigh can
        # also supply a congruence, so exclude it here: rounded eigenvalues need
        # the scale-relative resolution check below, even in inertia queries.
        counts = execute_results(
            inertia(operator),
            limits=limits,
            rules=rules.without("inertia_spectral", "eigh"),
        )
    except PlanningError:
        spectrum = execute_results(eigvals(operator), limits=limits, rules=rules)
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
    if x0.ndim != 1 or canonical_dtype(x0).kind != "f":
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
        if (
            a.dtype not in (None, "real") and canonical_dtype(a.dtype).kind != "f"
        ) or canonical_dtype(b).kind != "f":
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
            return _minimum_certificate(hessian(x, *params), n, 0, limits, rules)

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

    def certify(z, params):
        return _minimum_certificate(kkt(z, *params), n, m, limits, rules)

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
        rules=rules,
        certify=certify if verify_minimum else None,
        accept=lambda z, params: finite_objective(z[:n], params[0]),
        derivative_method=derivative_method,
        derivative_rtol=derivative_rtol,
        origin="minimize",
    )
    return Result((answer.value[:n], answer.value[n:]), answer.status, answer.diagnostics)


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


def _root_result(x, status, iterations, norm, origin):
    missing = array_namespace(norm).full_like(norm, float("nan"))
    return Result(
        x, status, Diagnostics(missing, iterations, missing, residual_norm=norm, origin=origin)
    )


def _validate_iteration(atol, max_iterations):
    max_iterations = index(max_iterations)
    if not isfinite(atol) or atol < 0 or max_iterations < 0:
        raise ValueError(
            "atol must be finite and nonnegative, and max_iterations must be nonnegative"
        )
    return max_iterations
