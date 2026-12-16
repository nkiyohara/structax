"""Alternating direction iteration execution for array backends."""

import numpy as np


def register_adi(backend):
    """Install ADI execution routines on a newly constructed backend."""
    name = backend.name

    def sequential(step, solution, left, right):
        worst = xp.zeros((), dtype=xp.int32, device=getattr(solution, "device", None))
        for p, q in zip(left, right, strict=True):
            solution, status = step(solution, p, q)
            worst = xp.maximum(worst, status)
        return solution, worst

    if name == "jax":
        from jax import core, jit, lax
        from jax import numpy as xp

        for op, options in (
            ("banded_cholesky", ("width",)),
            ("banded_substitution", ("width", "orientation")),
            ("banded_lu", ("lower", "upper")),
            ("banded_lu_solve", ("lower", "upper", "orientation", "unit_upper")),
            ("banded_inverse_diagonal", ("width",)),
        ):
            backend.kernels[op] = jit(backend.kernels[op], static_argnames=options)

        def run(step, solution, left, right):
            if not isinstance(solution, core.Tracer):
                # The interpreter supplies a fresh callback on each invocation. Eager
                # execution reuses the banded executables instead of recompiling that closure.
                return sequential(step, solution, left, right)

            def advance(carry, inputs):
                x, worst = carry
                x, status = step(x, *inputs)
                return (x, xp.maximum(worst, status)), None

            initial = solution, xp.zeros((), dtype=xp.int32)
            final, _ = lax.scan(advance, initial, (left, right))
            return final
    else:
        if name == "torch":
            from array_api_compat import torch as xp
        else:
            from array_api_compat import numpy as xp
        run = sequential

    def array(like, *, values, dtype):
        return backend.kernels["astype"](
            xp.asarray(np.asarray(values, dtype=dtype), device=getattr(like, "device", None)),
            dtype=dtype,
        )

    backend.kernels["_adi_shift_array"] = array
    backend.kernels["_adi_scan"] = run
