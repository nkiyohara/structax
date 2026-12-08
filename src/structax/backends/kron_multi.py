"""Backend implementations of multidimensional triangular substitution."""

from math import prod

import numpy as np

from .operations import Operations


def register_kron_multi(backend, dtype_of):
    """Install tensor substitution on an initialized NumPy, JAX or Torch backend."""
    k = Operations(backend.kernels)

    def solve(rhs, shift, *axes, product=False):
        sizes = tuple(int(t.shape[0]) for t in axes)
        n = prod(sizes)
        dtype = np.result_type(dtype_of(rhs.dtype), *(dtype_of(t.dtype) for t in axes))
        rhs = k.astype(rhs, dtype=dtype)
        axes = tuple(k.astype(t, dtype=dtype) for t in axes)
        indices = k.arange(rhs, n=n)
        strides = tuple(prod(sizes[j + 1 :]) for j in range(len(sizes)))
        coords = tuple((indices // stride) % size for stride, size in zip(strides, sizes))
        pivots = 1 if product else 0
        scale = 1 if product else 0
        for t, coord in zip(axes, coords, strict=True):
            diagonal = k.gather(k.diagonal(t), coord)
            pivots = pivots * diagonal if product else pivots + diagonal
            bound = k.max(k.abs(t))
            scale = scale * bound if product else scale + bound
        pivots = pivots + shift
        scale = scale + k.abs(shift)
        valid = k.all(k.isfinite(pivots) & (k.abs(pivots) > 8 * n * np.finfo(dtype).eps * scale))
        safe = k.where(valid, pivots, 1)
        value = k.zeros(rhs.shape, dtype=dtype, like=rhs)

        def step(step_index, x):
            i = n - 1 - step_index
            row_coords = tuple((i // stride) % size for stride, size in zip(strides, sizes))
            residual = rhs[i]
            if product:
                row = k.ones((n,), dtype=dtype, like=rhs)
                for t, coord, j in zip(axes, coords, row_coords, strict=True):
                    row = row * k.gather(t[j], coord)
                row = k.where(indices > i, row, 0)
                residual = residual - k.matmul(row, x)
            else:
                for t, stride, size, j in zip(axes, strides, sizes, row_coords, strict=True):
                    columns = k.arange(rhs, n=size)
                    positions = i + (columns - j) * stride
                    row = k.where(columns > j, t[j], 0)
                    residual = residual - k.matmul(row, k.gather(x, positions))
            entry = k.astype(residual / safe[i], dtype=dtype)
            if backend.name == "jax":
                return x.at[i].set(entry)
            # Under Torch vmap, entry can be batched while the initial zeros are not.
            entry = k.reshape(entry, shape=(1, *x.shape[1:]))
            return k.concatenate((x[:i], entry, x[i + 1 :]))

        if backend.name == "jax":
            from jax.lax import fori_loop

            value = fori_loop(0, n, step, value)
        else:
            for i in range(n):
                value = step(i, value)
        valid = valid & k.all(k.isfinite(value), axis=0)
        return k.where(valid, value, float("nan")), valid

    backend.kernels["kron_multi_triangular"] = solve

    if backend.name == "jax":
        from jax.scipy.linalg import expm
    elif backend.name == "torch":
        from torch import matrix_exp as expm
    else:
        from scipy.linalg import expm
    backend.kernels["kron_axis_exponential"] = expm
