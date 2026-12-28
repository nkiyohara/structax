"""Leading-axis NumPy kernels; unfamiliar operations use the scalar implementation.

The axis of independent problems is always first. Core axes retain their scalar
meaning, including reductions, transposes and independent RHS columns.
"""

import numpy as np

_ELEMENTWISE = frozenset(
    "add sub mul div neg conj abs real imag log sqrt cos exp lt le gt ge eq ne "
    "logical_and isfinite where maximum ldexp frexp power astype complex component_abs "
    "is_zero".split()
)


def batch_kernel(table, name, arrays, shapes, options, count):
    """Return a native batched result, or NotImplemented for scalar dispatch."""
    if name in _ELEMENTWISE:
        rank = max(map(len, shapes), default=0)
        aligned = tuple(
            a.reshape((count,) + (1,) * (rank - len(s)) + tuple(s))
            for a, s in zip(arrays, shapes, strict=True)
        )
        return table[name](*aligned, **options)
    if name in ("all", "sum", "prod", "max"):
        axis = options.get("axis")
        rank = len(shapes[0])
        axes = range(rank) if axis is None else axis if isinstance(axis, tuple) else (axis,)
        return table[name](arrays[0], axis=tuple(a % rank + 1 for a in axes))
    if name == "transpose":
        return arrays[0].transpose((0, *range(len(shapes[0]), 0, -1)))
    if name == "reshape":
        return arrays[0].reshape((count, *map(int, options["shape"])))
    if name == "broadcast_to":
        shape = tuple(map(int, options["shape"]))
        value = arrays[0].reshape((count,) + (1,) * (len(shape) - len(shapes[0])) + shapes[0])
        return np.broadcast_to(value, (count, *shape))
    if name == "moveaxis":
        rank = len(shapes[0])

        def core_axes(axis):
            axes = axis if isinstance(axis, tuple) else (axis,)
            return tuple(a % rank + 1 for a in axes)

        return np.moveaxis(
            arrays[0], core_axes(options["source"]), core_axes(options["destination"])
        )
    if name == "concatenate":
        return np.concatenate(arrays, axis=options.get("axis", 0) % len(shapes[0]) + 1)
    if name == "matmul":
        a, b = arrays
        left, right = len(shapes[0]), len(shapes[1])
        rank = max(left, right, 2)
        if left == 1:
            a = a[:, None, :]
        if right == 1:
            b = b[..., None]
        a = a.reshape((count,) + (1,) * (rank + 1 - a.ndim) + a.shape[1:])
        b = b.reshape((count,) + (1,) * (rank + 1 - b.ndim) + b.shape[1:])
        result = table[name](a, b)
        if left == 1:
            result = np.squeeze(result, axis=-2)
        return np.squeeze(result, axis=-1) if right == 1 else result
    if name == "outer":
        return table["mul"](arrays[0].reshape(count, -1, 1), arrays[1].reshape(count, 1, -1))
    if name == "sum_squares":
        # The scalar kernel contracts its first axis in an inexact dtype. Squaring
        # in the stored dtype would wrap an int8 at 128.
        return table[name](np.moveaxis(arrays[0], 0, 1))
    if name == "backward_error_metrics":
        a_x, x, b = arrays[:3]
        if len(shapes[0]) >= 1 and shapes[0] == shapes[2] and len(shapes[1]) >= 1:
            if len(arrays) == 3:
                return table[name](
                    np.moveaxis(a_x, 0, 1), np.moveaxis(x, 0, 1), np.moveaxis(b, 0, 1)
                )
            if len(arrays) == 4 and shapes[3] == ():
                norm = arrays[3].reshape((count,) + (1,) * (len(shapes[2]) - 1))
                return table[name](
                    np.moveaxis(a_x, 0, 1), np.moveaxis(x, 0, 1), np.moveaxis(b, 0, 1), norm
                )
        return NotImplemented
    if name == "diagonal":
        return np.diagonal(arrays[0], axis1=1, axis2=2, **options)
    if name in ("tril", "triu", "sort", "argsort"):
        return table[name](*arrays, **options)
    if name in ("check", "verify", "guard", "freeze"):
        return table[name](*arrays, **options)
    if name == "getitem":
        return table[name](arrays[0], index=(("slice", None, None, None), *options["index"]))
    if name == "pad":
        return np.pad(
            arrays[0],
            ((0, 0), (int(options.get("before", 0)), int(options.get("after", 0))))
            + ((0, 0),) * (len(shapes[0]) - 1),
        )
    if name in ("constant", "zeros", "ones", "eye", "arange"):
        value = table[name](**options)
        return np.broadcast_to(value, (count, *value.shape))
    if name == "cholesky":
        # One scalar factorization per lane. A stacked LAPACK call answers every
        # lane or none, from a different library and with other dtype rules, so a
        # failing neighbour would decide which answer a valid lane receives.
        return np.stack([table[name](lane) for lane in arrays[0]])
    if name == "solve_triangular":
        a, b = arrays
        if not np.isfinite(a).all() or (
            not options.get("unit", False) and np.any(np.diagonal(a, axis1=-2, axis2=-1) == 0)
        ):
            return NotImplemented
        vector = len(shapes[1]) == 1
        result = table[name](a, b[..., None] if vector else b, **options)
        return result[..., 0] if vector else result
    if name in ("banded_cholesky", "banded_substitution", "banded_inverse_diagonal"):
        # These kernels accept leading axes directly, with the scalar dtype policy.
        return table[name](*arrays, **options)
    return NotImplemented


def collect_chunks(chunks, count):
    """Copy records straight into their final buffers, releasing each chunk."""

    def allocate(x):
        if isinstance(x, tuple):
            return tuple(map(allocate, x))
        return np.empty((count, *x.shape[1:]), dtype=x.dtype)

    def store(target, x, start):
        if isinstance(x, tuple):
            for dest, part in zip(target, x, strict=True):
                store(dest, part, start)
        else:
            target[start : start + len(x)] = x

    output = None
    for start, records in chunks:
        if output is None:
            output = allocate(records)
        store(output, records, start)
        del records
    return output
