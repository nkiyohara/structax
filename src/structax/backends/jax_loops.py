from typing import NamedTuple

import jax
import jax.numpy as jnp


def map_slices(function, *arrays, count, column_loop=False):
    if not arrays or any(x.shape[0] != count for x in arrays):
        raise ValueError("Every mapped array must have count entries on its leading axis")
    return jax.lax.map(lambda slices: function(*slices), arrays)


class _State(NamedTuple):
    iteration: jax.Array
    x: jax.Array
    residual: jax.Array
    direction: jax.Array
    rho: jax.Array
    norm: jax.Array
    status: jax.Array


def _unit(x):
    return jnp.where(x == 0, 1, x)


def _norm(vector):
    scale = jnp.max(jnp.abs(vector), initial=0)
    normalized = vector / _unit(scale)
    return scale * jnp.sqrt(jnp.vdot(normalized, normalized).real)


def _identity(x):
    return x, jnp.int32(0)


def conjugate_gradient(action, b, precondition=None, *, rtol, atol, max_iterations):
    if min(rtol, atol, max_iterations) < 0:
        raise ValueError("Tolerances and the iteration limit must be nonnegative")
    b = jnp.asarray(b)
    if b.ndim not in (1, 2) or not jnp.issubdtype(b.dtype, jnp.inexact):
        raise ValueError("CG needs a real or complex vector, or a matrix of right-hand sides")

    apply_m = _identity if precondition is None else precondition

    def unused_direction(r):
        return jnp.zeros_like(r), jnp.int32(0)

    def column(rhs):
        # Scale the homogeneous system and the preconditioner independently.
        scale = _unit(jnp.max(jnp.abs(rhs), initial=0))
        residual = rhs / scale
        rhs_norm = _norm(residual)
        threshold = rtol * rhs_norm + atol / scale
        z, status = jax.lax.cond(
            (rhs_norm > threshold) & (max_iterations > 0), apply_m, unused_direction, residual
        )
        m_scale = _unit(jnp.max(jnp.abs(z), initial=0))
        direction = z / m_scale
        rho = jnp.vdot(residual, direction).real
        initial = _State(
            jnp.int32(0), jnp.zeros_like(direction), residual, direction, rho, rhs_norm, status
        )

        def active(state):
            return (
                (state.iteration < max_iterations)
                & (state.norm > threshold)
                & (state.rho > 0)
                & jnp.isfinite(state.rho)
                & (state.status == 0)
            )

        def step(state):
            image, action_status = action(state.direction)
            curvature = jnp.vdot(state.direction, image).real
            usable = (curvature > 0) & jnp.isfinite(curvature)
            alpha = jnp.where(usable, state.rho / _unit(curvature), 0)
            x = state.x + alpha * state.direction
            residual = state.residual - alpha * image
            norm = _norm(residual)

            another_step = state.iteration + 1 < max_iterations
            z, m_status = jax.lax.cond(
                another_step & (norm > threshold) & usable & (action_status == 0),
                apply_m,
                unused_direction,
                residual,
            )
            z = z / m_scale
            rho = jnp.vdot(residual, z).real
            direction = z + (rho / _unit(state.rho)) * state.direction
            status = jnp.maximum(state.status, jnp.maximum(action_status, m_status))
            return _State(state.iteration + 1, x, residual, direction, rho, norm, status)

        state = jax.lax.while_loop(active, step, initial)
        x = state.x * scale
        image, last_status = action(x)
        # Only the original action decides convergence; recurrence residuals can drift.
        error = _norm((rhs - image) / scale)
        status = jnp.maximum(state.status, last_status)
        converged = jnp.isfinite(error) & (error <= threshold) & (status == 0)
        return x, converged, state.iteration, status

    if b.ndim == 1:
        return column(b)
    values, *info = jax.lax.map(column, b.T)
    return (values.T, *info)
