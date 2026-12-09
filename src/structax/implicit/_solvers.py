"""Roots, stationary points and accelerated fixed points with implicit derivatives."""

from dataclasses import dataclass, field, replace
from functools import partial
from math import isfinite
from operator import index
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from array_api_compat import array_namespace, is_torch_array

from ..api import factor
from ..api import results as execute_results
from ..api.registry import default_rules
from ..backends import backend_of, by_name, canonical_dtype, register_kinds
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


@dataclass(frozen=True)
class BFGS(Method):
    """BFGS primal iterations; implicit derivatives use the exact final Hessian.

    ``scale`` is the positive initial inverse-Hessian scale. ``solve`` optionally
    names the linear method used for implicit derivatives, such as ``stx.CG()``.
    The full history is retained, bounded by ``max_iterations``.
    """

    scale: float = static(default=1.0)
    solve: Method | None = None

    def __post_init__(self):
        self._real("scale", positive=True)
        if self.solve is not None and not isinstance(self.solve, Method):
            raise TypeError("BFGS solve must be a Method or None")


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

    @property
    def operator(self):
        return self.structure.unflatten(tuple(self.arrays[i] for i in self.indices))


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


def _save_linear(operator, method, limits, rules):
    # Newton's last step used the Jacobian at the PREVIOUS point. Factor at the
    # returned point once, in the primal, and retain it for every derivative solve.
    # Iterative methods retain the operator without forcing a dense factorization.
    saved = (
        factor(operator, for_queries=linear_solve, limits=limits, rules=rules)
        if method is None
        else operator
    )
    arrays, structure = jax.tree.flatten(saved)
    # AD transforms each pytree leaf independently. Store a shared array only
    # once so reconstruction preserves Gram and adjoint identities after AD.
    positions, unique, indices = {}, [], []
    for array in arrays:
        if id(array) not in positions:
            positions[id(array)] = len(unique)
            unique.append(array)
        indices.append(positions[id(array)])
    return _LinearState(tuple(unique), structure, tuple(indices))


def _no_tangent(tree):
    def zero(x):
        if is_torch_array(x):
            import torch

            return torch.zeros_like(x)
        return jnp.zeros_like(x)

    return jax.tree.map(zero, tree)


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
                    "select linear_method=stx.GMRES() (or stx.MINRES() for a Hermitian Hessian)",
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
    """A scaled Euclidean residual norm, including empty JAX and PyTorch vectors."""
    if is_torch_array(vector):
        import torch

        scale = vector.abs().amax() if vector.numel() else vector.real.new_zeros(())
        scale = torch.where(scale == 0, 1, scale)
        return scale * torch.linalg.vector_norm(vector / scale)
    scale = jnp.max(jnp.abs(vector), initial=0)
    normalized = vector / jnp.where(scale == 0, 1, scale)
    return scale * jnp.sqrt(jnp.vdot(normalized, normalized).real)


class _Point(NamedTuple):
    x: jax.Array
    residual: jax.Array
    norm: jax.Array
    status: jax.Array

    def finite(self):
        return (self.status == 0) & jnp.all(jnp.isfinite(self.x)) & jnp.isfinite(self.norm)


def _backtrack(evaluate, point, direction, atol):
    def trial(scale):
        candidate = evaluate(point.x + scale * direction)
        target = (1 - 1e-4 * scale) * point.norm
        accepted = candidate.finite() & ((candidate.norm <= atol) | (candidate.norm < target))
        return candidate, accepted

    def halve(state):
        attempts, scale, _, _ = state
        scale = scale / 2
        return attempts + 1, scale, *trial(scale)

    scale = jnp.ones((), dtype=point.x.real.dtype)
    _, _, candidate, accepted = jax.lax.while_loop(
        lambda state: (state[0] < 20) & ~state[3], halve, (1, scale, *trial(scale))
    )
    return candidate, accepted


def _newton(evaluate, step, x0, atol, max_iterations):
    def more(state):
        point, iterations, status = state
        return (status == int(Status.OK)) & (point.norm > atol) & (iterations < max_iterations)

    def advance(state):
        point, iterations, _ = state
        direction = step(point.x, -point.residual)

        def search():
            candidate, accepted = _backtrack(
                evaluate, point, direction.value.astype(x0.dtype), atol
            )
            status = jnp.where(accepted, int(Status.OK), int(Status.NOT_CONVERGED)).astype(
                jnp.int32
            )
            status = jnp.where(candidate.status != 0, candidate.status, status)
            next_point = jax.tree.map(
                lambda new, old: jnp.where(accepted, new, old), candidate, point
            )
            return next_point, status

        point, status = jax.lax.cond(direction.ok, search, lambda: (point, direction.status))
        return point, iterations + 1, status

    point = evaluate(x0)
    status = jnp.where(point.finite(), jnp.int32(Status.OK), jnp.int32(Status.UNRESOLVED))
    status = jnp.where(point.status != 0, point.status, status)
    state = point, jnp.int32(0), status
    point, iterations, status = (
        jax.lax.while_loop(more, advance, state) if max_iterations else state
    )
    status = jnp.where(
        (status == int(Status.OK)) & (point.norm > atol), jnp.int32(Status.NOT_CONVERGED), status
    )
    return point.x, status, iterations, point.norm


def _operator_at(derivative, function, args):
    leaves, tree = jax.tree.flatten(args)
    if tree == jax.tree.structure(tuple(leaves)):
        return partial(derivative, function)

    # Structax differential operators take their parameter arrays as separate inputs.
    def evaluate(x, *arrays):
        return function(x, *tree.unflatten(arrays))

    def coefficient(x, *params):
        return derivative(evaluate, x, *tree.flatten_up_to(params))

    return coefficient


def _torch_newton(evaluate, step, x, atol, max_iterations):
    if not x.isfinite().all():
        return x, int(Status.UNRESOLVED), 0, x.real.new_full((), float("nan"))

    result = evaluate(x)
    residual = result.value if isinstance(result, Result) else result
    norm = _norm(residual)
    if isinstance(result, Result) and not result.ok:
        return x, int(result.status), 0, norm
    if not norm.isfinite():
        return x, int(Status.UNRESOLVED), 0, norm

    iterations = 0
    while norm > atol and iterations < max_iterations:
        direction = step(x, -residual)
        iterations += 1
        if not direction.ok:
            return x, int(direction.status), iterations, norm

        delta = direction.value.to(x.dtype)
        scale = 1.0
        for _ in range(20):
            candidate = x + scale * delta
            if candidate.isfinite().all():
                result = evaluate(candidate)
                trial = result.value if isinstance(result, Result) else result
                trial_norm = _norm(trial)
                target = (1 - 1e-4 * scale) * norm
                ok = not isinstance(result, Result) or result.ok
                if ok and trial_norm.isfinite() and (trial_norm <= atol or trial_norm < target):
                    x, residual, norm = candidate, trial, trial_norm
                    break
            scale /= 2
        else:
            if isinstance(result, Result) and not result.ok:
                return x, int(result.status), iterations, norm
            break

    status = Status.OK if norm <= atol else Status.NOT_CONVERGED
    return x, status, iterations, norm


def _torch_root(
    residual,
    x0,
    args,
    coefficient,
    *,
    method,
    limits,
    atol,
    max_iterations,
    rules,
    derivative_method: Method | Literal["direct"] | None = None,
    derivative_rtol=None,
    iteration=None,
    primal_solver=None,
    certify=None,
    origin="find_root",
):
    import torch

    from ..interop.torch import split_args

    if x0.ndim != 1 or not (x0.is_floating_point() or x0.is_complex()):
        raise TypeError("x0 must be a one-dimensional inexact array")

    backend = by_name("torch")
    restore, arrays = split_args(args)

    def evaluate(x, params, *, checked=False):
        result = residual(x, *restore(params))
        f = result.value if isinstance(result, Result) else result
        if (
            not is_torch_array(f)
            or f.shape != x.shape
            or not (f.is_floating_point() or f.is_complex())
            or f.is_complex() != x.is_complex()
            or f.device != x.device
        ):
            raise TypeError(
                "residual must return an inexact tensor with the shape, field and device of x0"
            )
        return result if checked else f

    if coefficient is None:

        def flat_function(x, *params):
            return evaluate(x, params)

        operator_at = partial(_root_jacobian, flat_function)
    else:

        def operator_at(x, *params):
            return coefficient(x, *restore(params))

    def solve(operator, rhs, selected=method):
        return execute_results(
            linear_solve(operator, rhs, method=selected),
            limits=limits,
            rules=rules,
        )

    def primal(initial, params):
        with torch.no_grad():
            if primal_solver is None:
                x, status, iterations, norm = (iteration or _torch_newton)(
                    lambda x: evaluate(x, params, checked=iteration is None),
                    lambda x, rhs: solve(operator_at(x, *params), rhs),
                    initial,
                    atol,
                    max_iterations,
                )
            else:
                x, status, iterations, norm = primal_solver(initial, restore(params))
            if status == int(Status.OK) and certify is not None:
                status = int(certify(x, restore(params)))
            saved = (
                _save_linear(operator_at(x, *params), derivative_method, limits, rules)
                if x.numel()
                else ()
            )
            if status != int(Status.OK):
                x = torch.full_like(x, float("nan"))
        return (
            x,
            torch.as_tensor(status, dtype=torch.int32, device=x.device),
            torch.as_tensor(iterations, dtype=torch.int32, device=x.device),
            norm,
            saved,
        )

    def pullback(inputs, result, cotangents):
        _, params = inputs
        x, status, _, _, saved = result
        bar, _, _, _, _ = cotangents
        if bar is None:
            return None, (None,) * len(params)
        if status == int(Status.OK):
            if not x.numel():
                return None, tuple(torch.zeros_like(p) if p.requires_grad else None for p in params)
            dual = solve(saved.operator.H, bar, derivative_method)
            if dual.ok:
                return None, backend.vjp(lambda p: evaluate(x, p), params, -dual.value)

        return None, tuple(
            torch.full_like(p, float("nan")) if p.requires_grad else None for p in params
        )

    def tangent(inputs, directions, result):
        _, params = inputs
        _, dparams = directions
        x, status, _, _, saved = result
        zeros = _no_tangent(saved)
        if status == int(Status.OK):
            if not x.numel():
                return torch.zeros_like(x), None, None, None, zeros
            from torch.autograd import forward_ad

            diff_indices = [
                i for i, p in enumerate(params) if p.is_floating_point() or p.is_complex()
            ]
            if not diff_indices:
                df = torch.zeros_like(x)
            elif forward_ad._current_level < 0:

                def on_diff(*active):
                    merged = list(params)
                    for idx, val in zip(diff_indices, active, strict=True):
                        merged[idx] = val
                    return evaluate(x, tuple(merged))

                primals = tuple(params[i] for i in diff_indices)
                tangents = tuple(dparams[i] for i in diff_indices)
                _, df = torch.func.jvp(on_diff, primals, tangents)
            else:
                with forward_ad._set_fwd_grad_enabled(True):
                    dual_params = tuple(
                        forward_ad.make_dual(p, dp) if i in diff_indices else p
                        for i, (p, dp) in enumerate(zip(params, dparams, strict=True))
                    )
                    _, df = forward_ad.unpack_dual(evaluate(x, dual_params))
                    if df is None:
                        df = torch.zeros_like(x)
            dx = solve(saved.operator, -df, derivative_method)
            if dx.ok:
                return dx.value.to(x.dtype), None, None, None, zeros
        return torch.full_like(x, float("nan")), None, None, None, zeros

    solve_root = backend.implicit(primal, vjp=pullback, jvp=tangent)
    x, status, iterations, norm, _ = solve_root(x0.detach(), arrays)
    norm = norm.detach()
    return _root_result(x, status, iterations, norm, origin)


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
    origin="find_root",
) -> Result:
    """Vector root primitive with pluggable primal iteration and final certificate."""
    max_iterations, derivative_method, limits, rules = _normalize_options(
        x0,
        jacobian,
        method,
        limits,
        rules,
        atol,
        max_iterations,
        derivative_method,
        derivative_rtol,
    )
    if is_torch_array(x0):
        return _torch_root(
            residual,
            x0,
            args,
            jacobian,
            method=method,
            limits=limits,
            atol=atol,
            max_iterations=max_iterations,
            rules=rules,
            derivative_method=derivative_method,
            derivative_rtol=None,
            iteration=iteration,
            primal_solver=primal_solver,
            certify=certify,
            origin=origin,
        )

    x0 = jnp.asarray(x0)
    if x0.ndim != 1 or not jnp.issubdtype(x0.dtype, jnp.inexact):
        raise TypeError("x0 must be a one-dimensional inexact array")

    def residual_value(x, *params):
        result = residual(x, *params)
        return result.value if isinstance(result, Result) else result

    spec = jax.eval_shape(residual_value, x0, *args)
    if (
        not isinstance(spec, jax.ShapeDtypeStruct)
        or spec.shape != x0.shape
        or not jnp.issubdtype(spec.dtype, jnp.inexact)
        or jnp.iscomplexobj(spec) != jnp.iscomplexobj(x0)
    ):
        raise TypeError("residual must return an inexact array with the shape and field of x0")

    backend = by_name("jax")
    if jacobian is None:
        jacobian = _operator_at(_root_jacobian, residual_value, args)

    def solve(operator, rhs, selected=method):
        return execute_results(
            linear_solve(operator, rhs, method=selected),
            limits=limits,
            rules=rules,
        )

    def primal(initial, params):
        def evaluate(x):
            result = residual(x, *params)
            f = result.value if isinstance(result, Result) else result
            code = jnp.int32(result.status if isinstance(result, Result) else 0)
            return _Point(x, f, _norm(f), code)

        if primal_solver is None:
            x, status, iterations, norm = (iteration or _newton)(
                evaluate,
                lambda x, rhs: solve(jacobian(x, *params), rhs),
                initial,
                atol,
                max_iterations,
            )
        else:
            x, status, iterations, norm = primal_solver(initial, params)
        if certify is not None:
            status = jax.lax.cond(
                status == int(Status.OK), lambda: certify(x, params), lambda: status
            )
        saved = _save_linear(jacobian(x, *params), derivative_method, limits, rules)
        return jnp.where(status == int(Status.OK), x, jnp.nan), status, iterations, norm, saved

    def tangent(inputs, directions, result):
        _, params = inputs
        _, dparams = directions
        x, status, _, _, saved = result

        def differentiate():
            _, df = jax.jvp(lambda p: residual_value(x, *p), (params,), (dparams,))
            return solve(saved.operator, -df, derivative_method).value.astype(x.dtype)

        dx = jax.lax.cond(
            status == int(Status.OK), differentiate, lambda: jnp.full_like(x, jnp.nan)
        )
        return dx, None, None, None, _no_tangent(saved)

    def pullback(inputs, result, cotangents):
        _, params = inputs
        x, status, _, _, saved = result
        bar, _, _, _, _ = cotangents
        if bar is None:
            return None, jax.tree.map(lambda _: None, params)

        def differentiate():
            rhs = bar.astype(jnp.result_type(x.dtype, spec.dtype))
            dual = solve(saved.operator.H, rhs, derivative_method)
            return jax.lax.cond(
                dual.ok,
                lambda: backend.vjp(
                    lambda p: residual_value(x, *p), params, -dual.value.astype(spec.dtype)
                ),
                failed,
            )

        def failed():
            def invalid(p):
                dtype = jnp.result_type(p)
                if jnp.issubdtype(dtype, jnp.inexact):
                    return jnp.full_like(p, jnp.nan)
                return jnp.zeros(jnp.shape(p), dtype=jax.dtypes.float0)

            return jax.tree.map(invalid, params)

        return None, jax.lax.cond(status == int(Status.OK), differentiate, failed)

    initial = jax.lax.stop_gradient(x0)
    if initial.size:
        solve_root = backend.implicit(primal, jvp=tangent, vjp=pullback)
        x, status, iterations, norm, _ = solve_root(initial, args)
    else:
        x, status, iterations = initial, jnp.int32(Status.OK), jnp.int32(0)
        norm = _norm(jnp.empty((0,), dtype=spec.dtype))
    return _root_result(x, status, iterations, norm, origin)


def _loop(predicate, body, state, torch_mode):
    if torch_mode:
        while predicate(state):
            state = body(state)
        return state
    return jax.lax.while_loop(predicate, body, state)


def _quasi_newton(
    objective, gradient, initial, params, optimizer, atol, max_iterations, rules, limits
):
    xp = array_namespace(initial)
    torch_mode = is_torch_array(initial)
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
            accepted = finite(candidate) & (candidate[3] <= value + 1e-4 * scale * slope)
            return candidate, accepted

        def halve(search):
            attempts, scale, _, _ = search
            scale = scale / 2
            return attempts + 1, scale, *trial(scale)

        one = xp.ones_like(norm)
        _, _, candidate, accepted = _loop(
            lambda search: (search[0] < 25) & ~search[3],
            halve,
            (0, one, *trial(one)),
            torch_mode,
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
        _loop(
            lambda state: (
                (state[4] == int(Status.OK)) & (state[0][2] > atol) & (state[3] < max_iterations)
            ),
            advance,
            (point, history, history, iterations, status),
            torch_mode,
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


def _objective_hessian(objective, args, torch_mode):
    if not torch_mode:
        return _operator_at(hessian, objective, args)
    from ..interop.torch import split_args

    def coefficient(x, *params):
        restore, arrays = split_args(params)
        return hessian(lambda u, *p: objective(u, *restore(p)), x, *arrays)

    return coefficient


def _vector_minimize(
    objective,
    x0,
    *args,
    hessian=None,
    method: BFGS | LBFGS | None = None,
    linear_method: Method | None = None,
    constraints=None,
    limits=None,
    atol=1e-10,
    max_iterations=50,
    rules=None,
    derivative_method: Method | Literal["direct"] | None = None,
    derivative_rtol=None,
    check_minimum=True,
) -> Result:
    """One vector-coordinate minimization path for all primal methods."""
    if method is not None and not isinstance(method, BFGS):
        raise TypeError(
            "minimize method must be BFGS(), LBFGS(), or None; use linear_method for Newton solves"
        )
    optimizer = method
    if optimizer is not None and constraints is not None:
        raise ValueError("BFGS and LBFGS currently support unconstrained minimization only")
    max_iterations = _validate_iteration(atol, max_iterations)
    rules = default_rules if rules is None else rules
    torch_mode = is_torch_array(x0)
    if torch_mode:
        import torch

        # Register operators as tensor pytrees even without an outer backend context.
        by_name("torch")
        gradient = torch.func.grad(objective)
    else:
        x0 = jnp.asarray(x0)
        gradient = jax.grad(objective)
    if x0.ndim != 1 or canonical_dtype(x0).kind != "f":
        raise TypeError("minimize needs a one-dimensional real floating point x0")
    xp = array_namespace(x0)
    n = x0.shape[0]
    if optimizer is not None:
        if linear_method is not None:
            raise ValueError(
                "linear_method applies to Newton; use BFGS.solve for derivative solves"
            )
        linear_method = optimizer.solve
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
    limits = _default_limits(n + m, hessian, linear_method, limits)
    if hessian is None:
        hessian = _objective_hessian(objective, args, torch_mode)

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
            method=linear_method,
            limits=limits,
            atol=atol,
            max_iterations=max_iterations,
            rules=rules,
            primal_solver=quasi_newton if optimizer is not None else None,
            certify=certify if check_minimum else None,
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
        method=linear_method,
        limits=limits,
        atol=atol,
        max_iterations=max_iterations,
        rules=rules,
        certify=certify if check_minimum else None,
        derivative_method=derivative_method,
        derivative_rtol=derivative_rtol,
        origin="minimize",
    )
    return Result((answer.value[:n], answer.value[n:]), answer.status, answer.diagnostics)


def _anderson_weights(residuals, active, regularization):
    """Constrained least squares on a small, scaled residual Gram matrix."""
    # Scale before squaring and keep the ridge above Gram rounding error. This
    # prevents finite, collinear float32 histories from producing a singular solve.
    regularization = max(
        regularization, 10 * residuals.shape[0] * float(jnp.finfo(canonical_dtype(residuals)).eps)
    )
    if is_torch_array(residuals):
        import torch

        scale = residuals.abs().amax()
        residuals = residuals / torch.where(scale > 0, scale, 1)
        gram = residuals.conj() @ residuals.mT
        scale = gram.abs().amax()
        gram = gram / torch.where(scale > 0, scale, 1)
        diagonal = torch.where(active, regularization, 1).to(gram.dtype)
        weights = torch.linalg.solve(gram + torch.diag(diagonal), active.to(gram.dtype))
        return weights / weights.sum()
    scale = jnp.max(jnp.abs(residuals), initial=0)
    residuals = residuals / jnp.where(scale > 0, scale, 1)
    gram = residuals.conj() @ residuals.T
    scale = jnp.max(jnp.abs(gram), initial=0)
    gram = gram / jnp.where(scale > 0, scale, 1)
    diagonal = jnp.where(active, regularization, 1).astype(gram.dtype)
    weights = jnp.linalg.solve(gram + jnp.diag(diagonal), active.astype(gram.dtype))
    return weights / jnp.sum(weights)


def _anderson(
    evaluate, step, initial, atol, max_iterations, *, history_size, damping, regularization
):
    del step  # Fixed-point iteration never requests a Newton step.
    capacity = max(1, min(history_size, initial.shape[0] + 1))
    if is_torch_array(initial):
        import torch

        x = initial
        residual = evaluate(x)
        norm = _norm(residual)
        iterations, points, images = 0, [], []
        while (
            x.isfinite().all() and norm.isfinite() and norm > atol and iterations < max_iterations
        ):
            image = (x - residual).to(initial.dtype)
            points = [*points, x][-capacity:]
            images = [*images, image][-capacity:]
            if history_size and len(points) > 1:
                xs, fs = torch.stack(points), torch.stack(images)
                weights = _anderson_weights(
                    fs - xs,
                    torch.ones(len(points), dtype=torch.bool, device=x.device),
                    regularization,
                )
                candidate = weights @ ((1 - damping) * xs + damping * fs)
                x = torch.where(candidate.isfinite().all(), candidate, x - damping * residual)
            else:
                x = x - damping * residual
            x = x.to(initial.dtype)
            residual = evaluate(x)
            norm = _norm(residual)
            iterations += 1
        finite = x.isfinite().all() and norm.isfinite()
        status = (
            Status.UNRESOLVED if not finite else Status.OK if norm <= atol else Status.NOT_CONVERGED
        )
        return x, status, iterations, norm

    def more(state):
        point, iterations, _, _ = state
        return point.finite() & (point.norm > atol) & (iterations < max_iterations)

    def advance(state):
        point, iterations, points, images = state
        slot = iterations % capacity
        points = points.at[slot].set(point.x)
        images = images.at[slot].set((point.x - point.residual).astype(initial.dtype))
        candidate = point.x - damping * point.residual
        if history_size:
            active = jnp.arange(capacity) <= iterations
            weights = _anderson_weights(images - points, active, regularization)
            accelerated = weights @ ((1 - damping) * points + damping * images)
            candidate = jnp.where(jnp.all(jnp.isfinite(accelerated)), accelerated, candidate)
        return evaluate(candidate.astype(initial.dtype)), iterations + 1, points, images

    storage = jnp.zeros((capacity, initial.size), dtype=initial.dtype)
    state = evaluate(initial), jnp.int32(0), storage, storage
    point, iterations, _, _ = jax.lax.while_loop(more, advance, state) if max_iterations else state
    status = jnp.where(
        ~point.finite(),
        int(Status.UNRESOLVED),
        jnp.where(point.norm <= atol, int(Status.OK), int(Status.NOT_CONVERGED)),
    ).astype(jnp.int32)
    return point.x, status, iterations, point.norm


def _normalize_options(
    x0, coefficient, method, limits, rules, atol, max_iterations, derivative_method, derivative_rtol
):
    """One validation and derivative policy for the JAX and Torch adapters."""
    max_iterations = _validate_iteration(atol, max_iterations)
    return (
        max_iterations,
        _derivative_method(method, derivative_method, derivative_rtol),
        _default_limits(x0.shape[0], coefficient, method, limits),
        default_rules if rules is None else rules,
    )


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
