from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.lax import associative_scan as associative_scan
from jax.lax import cond as cond
from jax.lax import fori_loop as fori_loop

from .jax_scaling import accuracy


def checkpointed_repeat(step, initial, steps, *, group_size, groups):
    """Run up to groups × group_size steps with static bounds for reverse AD.

    Skip inactive groups and rematerialize active ones in the pullback.
    """

    def group(i, value):
        def active(value):
            def body(j, value):
                return cond(group_size * i + j < steps, step, lambda x: x, value)

            return fori_loop(0, group_size, body, value)

        return cond(group_size * i < steps, active, lambda x: x, value)

    return fori_loop(0, groups, jax.checkpoint(group), initial)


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


def conjugate_gradient(action, b, precondition=None, *, rtol, atol, max_iterations, x0=None):
    if min(rtol, atol, max_iterations) < 0:
        raise ValueError("Tolerances and the iteration limit must be nonnegative")
    b = jnp.asarray(b)
    if b.ndim not in (1, 2) or not jnp.issubdtype(b.dtype, jnp.inexact):
        raise ValueError("CG needs a real or complex vector, or a matrix of right-hand sides")

    if x0 is not None and (x0.shape != b.shape or x0.dtype != b.dtype):
        raise ValueError("x0 must have the RHS shape and dtype")

    apply_m = _identity if precondition is None else precondition

    def unused_direction(r):
        return jnp.zeros_like(r), jnp.int32(0)

    def column(rhs, guess=None):
        # Scale the homogeneous system and the preconditioner independently.
        scale = _unit(jnp.max(jnp.abs(rhs), initial=0))
        residual = rhs / scale
        rhs_norm = _norm(residual)
        threshold = rtol * rhs_norm + atol / scale
        initial_x = jnp.zeros_like(rhs) if guess is None else guess / scale
        initial_status = jnp.int32(0)
        if guess is not None:
            image, initial_status = action(guess)
            residual = (rhs - image) / scale
        residual_norm = _norm(residual)
        z, status = jax.lax.cond(
            (residual_norm > threshold) & (max_iterations > 0), apply_m, unused_direction, residual
        )
        m_scale = _unit(jnp.max(jnp.abs(z), initial=0))
        direction = z / m_scale
        rho = jnp.vdot(residual, direction).real
        initial = _State(
            jnp.int32(0),
            initial_x,
            residual,
            direction,
            rho,
            residual_norm,
            jnp.maximum(status, initial_status),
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
        # Only the original action and the unscaled equation decide convergence. Recurrence
        # residuals drift, and rows far below the largest one vanish when divided by scale.
        accurate = accuracy.within_tolerance(image, rhs, rtol, atol)
        status = jnp.maximum(state.status, last_status)
        return x, accurate & (status == 0), state.iteration, status

    if b.ndim == 1:
        return column(b, x0)
    if x0 is None:
        values, *info = jax.lax.map(column, b.T)
    else:
        values, *info = jax.lax.map(lambda pair: column(*pair), (b.T, x0.T))
    return (values.T, *info)
