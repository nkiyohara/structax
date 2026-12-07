"""Checked small-system solves with equation-based derivatives."""

import numpy as np

from .operations import Operations


def register_core_solve(backend, dtype_of):
    k = Operations(backend.kernels)

    def canonical_dtype(value):
        return dtype_of(getattr(value, "dtype", value))

    def tolerance(n, dtype):
        return 8 * int(n) * np.finfo(dtype_of(dtype)).eps

    def _eye(n, like):
        return k.one_hot(k.arange(like, n=n), n=n, dtype=canonical_dtype(like))

    def _scalar_like(value, array):
        return k.ones((), dtype=canonical_dtype(array), like=array) * value

    def _scaled_residual(a_x, b):
        b_max = _column_max(b)
        _, exponent = k.frexp(k.maximum(b_max, _column_max(a_x)))
        # A common binary scale keeps adjacent inputs distinct and opposite extremes finite.
        difference = k.sub(k.ldexp(b, -exponent), k.ldexp(a_x, -exponent))
        r_power, r_length = _length(difference)
        b_power, b_length = _length(b, b_max)
        return k.ldexp(r_length, r_power), k.ldexp(b_length, b_power - exponent), exponent

    def _column_max(x):
        magnitude = k.component_abs(x) if canonical_dtype(x).kind == "c" else k.abs(x)
        return (k.max if int(x.shape[0]) else k.sum)(magnitude, axis=0)

    def _nonzero(x):
        return k.where(k.eq(x, 0), 1, x)

    def _length(x, largest=None):
        """The binary exponent and the Euclidean length in units of that power, per column."""
        # Safe scaling before summing squares: Blue (1978), Anderson (2017, Algorithm 978).
        if largest is None:
            largest = _column_max(x)
        _, exponent = k.frexp(largest)
        unit = k.ldexp(x, -exponent)
        return exponent, k.sqrt(k.sum_squares(unit))

    def backward_error(a_x, x, b, norm):
        """‖b − A x‖ / (norm ‖x‖ + ‖b‖) per column, in the 2-norm, with 0/0 = 0,
        where `norm` is an upper bound on ‖A‖ (Rigal and Gaches, Journal of the ACM 14,
        1967). With `norm=None`, ‖A x‖ stands in for ‖A‖ ‖x‖; that is stricter and can
        reject a stable solve of an ill-conditioned system, so it is used only when no
        bound exists.
        """
        residual, rhs_norm, exponent = _scaled_residual(a_x, b)
        if norm is None:
            power, length = _length(a_x)
            bound = k.ldexp(length, power - exponent)
        else:
            power, length = _length(x)
            if np.isscalar(norm):
                norm = _scalar_like(norm, length)
            fraction, norm_power = k.frexp(norm)
            fraction = k.where(k.isfinite(norm), fraction, float("nan"))
            length = length * fraction
            power = power + norm_power - exponent
            # Put a large bound in its own units before adding or dividing.
            shift = k.where(k.eq(length, 0), 0, k.maximum(power, 0))
            bound = k.ldexp(length, power - shift)
            residual = k.ldexp(residual, -shift)
            rhs_norm = k.ldexp(rhs_norm, -shift)
        return k.div(residual, _nonzero(bound + rhs_norm))

    def _solve_core(core, rhs, *, linear_solve=None, stop_gradient=None):
        size = int(core.shape[0])
        if not size:
            return rhs, k.all(k.isfinite(rhs))
        fixed = core if stop_gradient is None else stop_gradient(core)
        unit = _eye(size, fixed)
        finite = k.all(k.isfinite(fixed))
        packed, pivots = k.lu(k.where(finite, fixed, unit))
        pivots_size = k.abs(k.diagonal(packed))
        scale = k.max(k.abs(fixed))
        valid = finite & k.all(
            k.isfinite(pivots_size) & (pivots_size > tolerance(size, core.dtype) * scale)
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
        error = backward_error(k.matmul(core, value), value, rhs, k.sum(k.abs(core)))
        return value, valid & k.all(error <= tolerance(size, core.dtype))

    if backend.name == "jax":
        from jax.lax import custom_linear_solve, stop_gradient

        def linear_solve(matrix, rhs, substitute, transpose):
            return custom_linear_solve(lambda x: k.matmul(matrix, x), rhs, substitute, transpose)

        def solve(core, rhs):
            return _solve_core(core, rhs, linear_solve=linear_solve, stop_gradient=stop_gradient)
    elif backend.name == "torch":
        from torch import Tensor
        from torch.linalg import solve as torch_solve

        def linear_solve(matrix, rhs, _substitute, _transpose):
            return torch_solve(matrix, rhs)

        def solve(core, rhs):
            return _solve_core(core, rhs, linear_solve=linear_solve, stop_gradient=Tensor.detach)
    else:
        solve = _solve_core
    backend.kernels["_core_solve"] = solve
