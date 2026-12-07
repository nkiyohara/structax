"""Damped Newton solves with first-order implicit derivatives on JAX and PyTorch."""

from functools import partial
from math import isfinite
from operator import index
from typing import NamedTuple

import jax
import jax.numpy as jnp
from array_api_compat import is_torch_array

import structax as sx

from .backends import backend_of, by_name, canonical_dtype


def _default_limits(n, coefficient, method, limits):
    """Budget only the implicit solver's unconfigured default dense derivative."""
    if coefficient is None and method is None and limits is None:
        if n > 256:
            raise sx.PlanningError(
                "implicit Newton solve",
                "default derivative",
                (f"{n} coordinates exceed the default dense cap of 256",),
                (
                    "supply a structured jacobian= or hessian=",
                    "select method=sx.GMRES() (or sx.MINRES() for a Hermitian Hessian)",
                    "set limits=sx.Limits(form=n*n) to allow a larger dense solve",
                ),
            )
        return sx.Limits(form=n * n)
    return sx.Limits() if limits is None else limits


def _root_jacobian(function, x, *params):
    if canonical_dtype(x).kind != "c":
        return sx.jacobian(function, x, *params)

    # The general differential operator API accepts real coordinates only.
    def action(vector, point, *parameters):
        return backend_of(point).jvp(lambda u: function(u, *parameters), point, vector)

    def adjoint(vector, point, *parameters):
        return backend_of(point).vjp(lambda u: function(u, *parameters), point, vector)

    return sx.linear(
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

    def finite(self):
        return jnp.all(jnp.isfinite(self.x)) & jnp.isfinite(self.norm)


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
        return (status == sx.Status.OK) & (point.norm > atol) & (iterations < max_iterations)

    def advance(state):
        point, iterations, _ = state
        direction = step(point.x, -point.residual)

        def search():
            candidate, accepted = _backtrack(
                evaluate, point, direction.value.astype(x0.dtype), atol
            )
            status = jnp.where(accepted, sx.Status.OK, sx.Status.NOT_CONVERGED).astype(jnp.int32)
            next_point = jax.tree.map(
                lambda new, old: jnp.where(accepted, new, old), candidate, point
            )
            return next_point, status

        point, status = jax.lax.cond(direction.ok, search, lambda: (point, direction.status))
        return point, iterations + 1, status

    point = evaluate(x0)
    status = jnp.where(point.finite(), jnp.int32(sx.Status.OK), jnp.int32(sx.Status.UNRESOLVED))
    state = point, jnp.int32(0), status
    point, iterations, status = (
        jax.lax.while_loop(more, advance, state) if max_iterations else state
    )
    status = jnp.where(
        (status == sx.Status.OK) & (point.norm > atol), jnp.int32(sx.Status.NOT_CONVERGED), status
    )
    return jnp.where(status == sx.Status.OK, point.x, jnp.nan), status, iterations, point.norm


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
        return x, sx.Status.UNRESOLVED, 0, x.real.new_full((), float("nan"))

    residual = evaluate(x)
    norm = _norm(residual)
    if not norm.isfinite():
        return x, sx.Status.UNRESOLVED, 0, norm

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
                trial = evaluate(candidate)
                trial_norm = _norm(trial)
                target = (1 - 1e-4 * scale) * norm
                if trial_norm.isfinite() and (trial_norm <= atol or trial_norm < target):
                    x, residual, norm = candidate, trial, trial_norm
                    break
            scale /= 2
        else:
            break

    status = sx.Status.OK if norm <= atol else sx.Status.NOT_CONVERGED
    return x, status, iterations, norm


def _torch_root(
    residual, x0, args, coefficient, *, method, limits, atol, max_iterations, rules, objective=None
):
    import torch

    from .interop.torch import split_args

    if x0.ndim != 1 or not (x0.is_floating_point() or x0.is_complex()):
        raise TypeError("x0 must be a one-dimensional inexact array")
    max_iterations = index(max_iterations)
    if not isfinite(atol) or atol < 0 or max_iterations < 0:
        raise ValueError(
            "atol must be finite and nonnegative, and max_iterations must be nonnegative"
        )

    backend = by_name("torch")
    limits = _default_limits(x0.shape[0], coefficient, method, limits)
    rules = sx.rules.default_rules if rules is None else rules
    restore, arrays = split_args(args)

    def evaluate(x, params):
        f = residual(x, *restore(params))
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
        return f

    if coefficient is None:
        derivative, function = (
            (_root_jacobian, residual) if objective is None else (sx.hessian, objective)
        )
        if all(is_torch_array(p) for p in args):
            operator_at = partial(derivative, function)
        else:

            def flat_function(x, *params):
                return function(x, *restore(params))

            operator_at = partial(derivative, flat_function)
    else:

        def operator_at(x, *params):
            return coefficient(x, *restore(params))

    def solve(operator, rhs):
        return sx.compute(sx.solve(operator, rhs, method=method), limits=limits, rules=rules)

    def primal(initial, params):
        with torch.no_grad():
            x, status, iterations, norm = _torch_newton(
                lambda x: evaluate(x, params),
                lambda x, rhs: solve(operator_at(x, *params), rhs),
                initial,
                atol,
                max_iterations,
            )
            if status != sx.Status.OK:
                x = torch.full_like(x, float("nan"))
        return (
            x,
            x.new_tensor(status, dtype=torch.int32),
            x.new_tensor(iterations, dtype=torch.int32),
            norm,
        )

    def pullback(inputs, result, cotangents):
        _, params = inputs
        x, status, _, _ = result
        bar, _, _, _ = cotangents
        if bar is None:
            return None, (None,) * len(params)
        if status == sx.Status.OK:
            if not x.numel():
                return None, tuple(torch.zeros_like(p) if p.requires_grad else None for p in params)
            dual = solve(operator_at(x, *params).H, bar)
            if dual.ok:
                return None, backend.vjp(lambda p: evaluate(x, p), params, -dual.value)

        return None, tuple(
            torch.full_like(p, float("nan")) if p.requires_grad else None for p in params
        )

    def tangent(inputs, directions, result):
        _, params = inputs
        _, dparams = directions
        x, status, _, _ = result
        if status == sx.Status.OK:
            if not x.numel():
                return torch.zeros_like(x), None, None, None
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
            dx = solve(operator_at(x, *params), -df)
            if dx.ok:
                return dx.value.to(x.dtype), None, None, None
        return torch.full_like(x, float("nan")), None, None, None

    solve_root = backend.implicit(primal, vjp=pullback, jvp=tangent)
    x, status, iterations, norm = solve_root(x0.detach(), arrays)
    norm = norm.detach()
    missing = torch.full_like(norm, float("nan"))
    return sx.Result(
        x, status, sx.Diagnostics(missing, iterations, missing, residual_norm=norm, origin="root")
    )


def root(
    residual,
    x0,
    *args,
    jacobian=None,
    method=None,
    limits=None,
    atol=1e-10,
    max_iterations=50,
    rules=None,
) -> sx.Result:
    """Solve ``residual(x, *args) = 0`` with damped Newton steps.

    The residual and ``x0`` are inexact vectors of the same shape and field. Supply
    ``jacobian(x, *args)`` as a Structax operator to use structure. The default
    Jacobian uses automatic differentiation. Complex residuals must be holomorphic.
    When ``jacobian``, ``method`` and ``limits`` are all omitted, up to 256 coordinates
    get a dense formation budget of ``n*n``. Larger problems require a structured
    ``jacobian=``, an iterative ``method=`` such as ``sx.GMRES()``, or explicit
    ``limits=sx.Limits(form=n*n)``. Explicit controls retain their usual limits.

    Success requires a finite point with residual norm at most ``atol``. Diagnostics
    give the final ``residual_norm`` and the number of Newton steps attempted.
    ``max_iterations`` bounds the number of Newton steps.
    At a regular root, first-order derivatives with respect to ``args`` use the
    Jacobian at the solution. The initial guess selects the solution branch. Pass
    changing parameters through ``args`` and close over fixed configuration.
    PyTorch tensors support forward and reverse mode through ``torch.autograd``
    and ``torch.func.jvp``.
    """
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
        )

    x0 = jnp.asarray(x0)
    if x0.ndim != 1 or not jnp.issubdtype(x0.dtype, jnp.inexact):
        raise TypeError("x0 must be a one-dimensional inexact array")
    max_iterations = index(max_iterations)
    if not isfinite(atol) or atol < 0 or max_iterations < 0:
        raise ValueError(
            "atol must be finite and nonnegative, and max_iterations must be nonnegative"
        )

    spec = jax.eval_shape(residual, x0, *args)
    if (
        not isinstance(spec, jax.ShapeDtypeStruct)
        or spec.shape != x0.shape
        or not jnp.issubdtype(spec.dtype, jnp.inexact)
        or jnp.iscomplexobj(spec) != jnp.iscomplexobj(x0)
    ):
        raise TypeError("residual must return an inexact array with the shape and field of x0")

    backend = by_name("jax")
    limits = _default_limits(x0.shape[0], jacobian, method, limits)
    rules = sx.rules.default_rules if rules is None else rules
    if jacobian is None:
        jacobian = _operator_at(_root_jacobian, residual, args)

    def solve(operator, rhs):
        return sx.compute(sx.solve(operator, rhs, method=method), limits=limits, rules=rules)

    def primal(initial, params):
        def evaluate(x):
            f = residual(x, *params)
            return _Point(x, f, _norm(f))

        return _newton(
            evaluate, lambda x, rhs: solve(jacobian(x, *params), rhs), initial, atol, max_iterations
        )

    def tangent(inputs, directions, result):
        _, params = inputs
        _, dparams = directions
        x, status, _, _ = result

        def differentiate():
            _, df = jax.jvp(lambda p: residual(x, *p), (params,), (dparams,))
            return solve(jacobian(x, *params), -df).value.astype(x.dtype)

        dx = jax.lax.cond(status == sx.Status.OK, differentiate, lambda: jnp.full_like(x, jnp.nan))
        return dx, None, None, None

    def pullback(inputs, result, cotangents):
        _, params = inputs
        x, status, _, _ = result
        bar, _, _, _ = cotangents
        if bar is None:
            return None, jax.tree.map(lambda _: None, params)

        def differentiate():
            rhs = bar.astype(jnp.result_type(x.dtype, spec.dtype))
            dual = solve(jacobian(x, *params).H, rhs).value.astype(spec.dtype)
            return backend.vjp(lambda p: residual(x, *p), params, -dual)

        def failed():
            def invalid(p):
                dtype = jnp.result_type(p)
                if jnp.issubdtype(dtype, jnp.inexact):
                    return jnp.full_like(p, jnp.nan)
                return jnp.zeros(jnp.shape(p), dtype=jax.dtypes.float0)

            return jax.tree.map(invalid, params)

        return None, jax.lax.cond(status == sx.Status.OK, differentiate, failed)

    initial = jax.lax.stop_gradient(x0)
    if initial.size:
        solve_root = backend.implicit(primal, jvp=tangent, vjp=pullback)
        x, status, iterations, norm = solve_root(initial, args)
    else:
        x, status, iterations = initial, jnp.int32(sx.Status.OK), jnp.int32(0)
        norm = _norm(jnp.empty((0,), dtype=spec.dtype))
    missing = jnp.full_like(norm, jnp.nan)
    return sx.Result(
        x, status, sx.Diagnostics(missing, iterations, missing, residual_norm=norm, origin="root")
    )


def minimize(
    objective,
    x0,
    *args,
    hessian=None,
    method=None,
    limits=None,
    atol=1e-10,
    max_iterations=50,
    rules=None,
) -> sx.Result:
    """Find a stationary point of a real scalar objective in real coordinates.

    Supply ``hessian(x, *args)`` as a Structax operator to use structure. The default
    is ``sx.hessian``. Success requires a gradient norm at most ``atol``, within
    ``max_iterations`` Newton steps. A stationary point is a minimum when the
    objective is strictly convex around it.

    When ``hessian``, ``method`` and ``limits`` are all omitted, up to 256 coordinates
    get a dense formation budget of ``n*n``. Larger problems require a structured
    ``hessian=``, an iterative ``method=`` such as ``sx.MINRES()``, or explicit
    ``limits=sx.Limits(form=n*n)``. Explicit controls retain their usual limits.
    """
    if is_torch_array(x0):
        import torch

        if x0.is_complex():
            raise TypeError("minimize needs real coordinates")
        return _torch_root(
            torch.func.grad(objective),
            x0,
            args,
            hessian,
            method=method,
            limits=limits,
            atol=atol,
            max_iterations=max_iterations,
            rules=rules,
            objective=objective,
        )

    if jnp.iscomplexobj(x0):
        raise TypeError("minimize needs real coordinates")
    limits = _default_limits(jnp.size(x0), hessian, method, limits)
    if hessian is None:
        hessian = _operator_at(sx.hessian, objective, args)

    return root(
        jax.grad(objective),
        x0,
        *args,
        jacobian=hessian,
        method=method,
        limits=limits,
        atol=atol,
        max_iterations=max_iterations,
        rules=rules,
    )


__all__ = ["minimize", "root"]
