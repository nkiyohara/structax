"""Backend implementations of state recurrences."""

from functools import partial

import numpy as np


def use_parallel_scan(n, array):
    from .jax_parallel import _MIN_PARALLEL_SIZE, _on_cpu

    return n >= _MIN_PARALLEL_SIZE and not _on_cpu(array)


def jax_affine_scan(sequential, step, state, *arrays, block_sources=False, dense_transfers=False):
    if np.dtype(state.dtype).kind not in "fc" or not use_parallel_scan(
        arrays[0].shape[0], arrays[0]
    ):
        return sequential(step, state, *arrays)

    from jax import lax
    from jax import numpy as jnp

    from .jax_parallel import _magnitude

    def transport(a, b):
        return a @ b if dense_transfers else a * b

    def compose(left, right):
        p, q = left
        a, b = right
        return transport(a, p), transport(a, q) + b

    def in_range(value):
        precision = jnp.finfo(value.dtype)
        magnitude = _magnitude(value)
        # Conservatively leave room for every product and rank-sized sum. This
        # also rejects subnormal products before a zero can hide underflow.
        low = jnp.sqrt(4 * precision.tiny)
        high = jnp.sqrt(precision.max) / (4 * max(state.shape[0], 1))
        return jnp.all(
            jnp.isfinite(value) & ((value == 0) | ((magnitude >= low) & (magnitude <= high))),
            axis=(-2, -1),
        )

    def checked_compose(left, right):
        p, q, good_left = left
        a, b, good_right = right
        product, source = a @ p, a @ q + b
        good = good_left & good_right & in_range(product) & in_range(source)
        return product, source, good

    def prefix(*arrays):
        if block_sources:
            source, *transfers = arrays
        else:
            _, v, rhs, *transfers = arrays
            source = v[:, :, None] * rhs[:, None, :]
        if not transfers:
            ends = lax.associative_scan(jnp.add, source)
            return ends, source, source, None, True
        transfer = transfers[0] if dense_transfers else transfers[0][:, :, None]
        injection = source if block_sources else transfer * source
        if dense_transfers:
            safe = in_range(transfer) & in_range(injection)
            _, ends, safe = lax.associative_scan(checked_compose, (transfer, injection, safe))
            return ends, source, injection, transfer, jnp.all(safe)
        _, ends = lax.associative_scan(compose, (transfer, injection))
        return ends, source, injection, transfer, True

    def starts(ends, state):
        return jnp.concatenate((state[None], ends[:-1]))

    def valid(state, *arrays):
        ends, source, injection, transfer, safe = prefix(*arrays)
        incoming = starts(ends, state)
        transported = incoming if transfer is None else transport(transfer, incoming)
        expected = (
            transfer * (incoming + source)
            if transfer is not None and not block_sources
            else transported + injection
        )
        scale = jnp.maximum(_magnitude(transported), _magnitude(injection))
        scale = jnp.maximum(scale, _magnitude(expected))
        return safe & jnp.all(
            jnp.isfinite(ends)
            & jnp.isfinite(scale)
            & (_magnitude(ends - expected) <= (32 * jnp.finfo(ends.dtype).eps) * scale)
        )

    def parallel():
        ends, *_ = prefix(*arrays)
        incoming = starts(ends, state)
        outputs = incoming if block_sources else (arrays[0][:, None, :] @ incoming)[:, 0, :]
        return ends[-1], outputs, jnp.zeros((ends.shape[0],), dtype=jnp.int32)

    arrays = tuple(map(jnp.asarray, arrays))
    # Reassociation can exceed the working range even when the original sweep succeeds.
    # Keep the trial out of autodiff so a discarded infinity cannot corrupt cotangents.
    safe = valid(*map(lax.stop_gradient, (state, *arrays)))
    return lax.cond(safe, parallel, lambda: sequential(step, state, *arrays))


def register_scans(backend, scan):
    """Install the complete scan family when a backend is constructed."""

    def block_solve(a, b):
        solve = backend.kernels["solve_triangular"]
        if backend.name == "numpy":
            return np.stack([solve(x, y, lower=True) for x, y in zip(a, b, strict=True)])
        return solve(a, b, lower=True)

    def solve_trial(trial, fallback, *arrays):
        if backend.name == "jax":
            from jax import core, lax

            if any(isinstance(x, core.Tracer) for x in arrays):
                # A rejected trial can contain infinities. Keep it outside AD,
                # including for the operator action in the equation derivative.
                (_, valid), _ = trial(*map(lax.stop_gradient, arrays))

                def accepted():
                    (value, _), status = trial(*arrays)
                    return value, status

                return lax.cond(valid, accepted, lambda: fallback(*arrays))
        (value, valid), status = trial(*arrays)
        return (value, status) if valid else fallback(*arrays)

    backend.kernels["_semiseparable_block_solve"] = block_solve
    backend.kernels["_semiseparable_chunk_trial"] = solve_trial
    name = "_semiseparable_associative_scan"

    def sequential(step, state, *arrays):
        def advance(carry, rows):
            (next_state, *outputs), status = step(carry, *rows)
            return next_state, (*outputs, status)

        final, outputs = scan(advance, state, arrays)
        return final, *outputs

    backend.kernels["_semiseparable_scan"] = sequential
    backend.kernels["_semiseparable_factor_scan"] = sequential

    def diagonal_prefix(transfer, source):
        if not source.shape[0]:
            return source
        state = backend.kernels["zeros"](shape=source.shape[1:], dtype=source.dtype)
        status = backend.kernels["constant"](value=0, dtype="int32")

        def step(state, injection, transfer):
            return (transfer[:, None] * state + injection, state), status

        # CPU sweeps do O(T r H) work. JAX's tree scan has the same work bound;
        # its range check falls back to this sweep when reassociation overflows.
        scan_prefix = partial(jax_affine_scan, sequential) if backend.name == "jax" else None
        if scan_prefix is not None:
            return scan_prefix(step, state, source, transfer, block_sources=True)[1]
        return sequential(step, state, source, transfer)[1]

    backend.kernels["diagonal_affine_prefix"] = diagonal_prefix

    def affine_scan(step, state, *arrays, block_sources=False, dense_transfers=False):
        return sequential(step, state, *arrays)

    backend.kernels[name] = (
        partial(jax_affine_scan, sequential) if backend.name == "jax" else affine_scan
    )

    if backend.name == "jax":
        from .jax_parallel import structured_bidiagonal_scan

        structured = partial(structured_bidiagonal_scan, sequential)
    else:
        structured = sequential
    backend.kernels["_structured_bidiagonal_scan"] = structured
