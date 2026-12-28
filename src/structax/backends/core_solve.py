"""Checked small-system solves with equation-based derivatives."""

from .accuracy import Accuracy, stored_norm_lower_bound
from .operations import Operations


def register_core_solve(backend, dtype_of):
    k = Operations(backend.kernels)

    def canonical_dtype(value):
        return dtype_of(getattr(value, "dtype", value))

    accuracy = Accuracy(
        k, canonical_dtype, lambda: backend.default_dtype, backend_name=lambda *_: backend.name
    )

    def _eye(n, like):
        return k.one_hot(k.arange(like, n=n), n=n, dtype=canonical_dtype(like))

    def _solve_core(core, rhs, *, linear_solve=None, stop_gradient=None):
        size = int(core.shape[0])
        if not size:
            return rhs, k.all(k.isfinite(rhs))
        fixed = core if stop_gradient is None else stop_gradient(core)
        unit = _eye(size, fixed)
        finite = k.all(k.isfinite(fixed))
        packed, pivots = k.lu(k.where(finite, fixed, unit))
        pivots_size = k.abs(k.diagonal(packed))
        magnitude = k.abs(fixed)
        scale = k.max(magnitude)
        valid = finite & k.all(
            k.isfinite(pivots_size)
            & (pivots_size > accuracy.pivot_tolerance(size, core.dtype) * scale)
        )
        packed = k.where(valid, packed, unit)
        permutation = k.pivots_to_permutation(pivots)

        def substitute(_, source):
            ordered = k.gather(source, permutation)
            value = k.solve_triangular(packed, ordered, lower=True, unit=True)
            return k.solve_triangular(packed, value, lower=False)

        def substitute_transpose(_, source):
            value = k.solve_triangular(packed, source, lower=False, orientation="transpose")
            value = k.solve_triangular(
                packed, value, lower=True, unit=True, orientation="transpose"
            )
            return k.gather(value, k.inverse_permutation(permutation))

        safe_rhs = k.where(valid, rhs, 0)
        if linear_solve is None:
            value = substitute(None, safe_rhs)
        else:
            # Differentiate A x = b by solving A dx = db − dA x with the same factors.
            matrix = k.where(valid, core, unit)
            value = linear_solve(matrix, safe_rhs, substitute, substitute_transpose)
        # Pivot tests keep their entry scale. Residuals use spectral norm evidence.
        lower = stored_norm_lower_bound(k, magnitude, scale, size, canonical_dtype(magnitude))
        error = accuracy.backward_error(k.matmul(core, value), value, rhs, lower)
        return value, valid & k.all(error <= accuracy.solve_tolerance(size, core.dtype))

    if backend.name == "jax":
        from jax.lax import custom_linear_solve, stop_gradient

        def linear_solve(matrix, rhs, substitute, transpose):
            return custom_linear_solve(lambda x: k.matmul(matrix, x), rhs, substitute, transpose)

        def solve(core, rhs):
            return _solve_core(core, rhs, linear_solve=linear_solve, stop_gradient=stop_gradient)
    elif backend.name == "torch":
        from torch import Tensor

        def linear_solve(matrix, rhs, substitute, transpose):
            if not (backend.is_differentiated(matrix) or backend.is_differentiated(rhs)):
                return substitute(None, rhs)

            # Torch cotangents solve the adjoint equation. The packed LU
            # transpose substitution is bilinear, as required by JAX.
            def adjoint(_, source):
                return k.conj(transpose(None, k.conj(source)))

            return backend.linear_solve(
                lambda x: k.matmul(matrix, x), rhs, substitute, adjoint, symmetric=False
            )

        def solve(core, rhs):
            return _solve_core(core, rhs, linear_solve=linear_solve, stop_gradient=Tensor.detach)
    else:
        solve = _solve_core
    backend.kernels["_core_solve"] = solve
