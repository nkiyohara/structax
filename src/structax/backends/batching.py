"""Leading-axis execution policy for programs with custom derivatives.

JAX maps primal and derivative programs natively. PyTorch maps primal and reverse
programs with its usual warned fallback for unsupported batching rules; forward
programs explicitly use scalar slices because dual construction cannot be vmapped.
NumPy dispatches instructions in ir.run instead. None derivative leaves survive
flattening in every path. Empty programs use supplied output metadata, never samples.
"""

from . import canonical_dtype


def map_batch(function, arguments, backend, *, sequential=False):
    """Map a pure scalar function over axis zero of every array in its arguments."""

    # Native registries differ on whether None is a leaf. A batch consists
    # only of tensors, but absent cotangents must survive the round trip.
    def flatten(tree):
        leaves, structure = backend.tree_flatten(tree)
        present = tuple(leaf is not None for leaf in leaves)

        def restore(values):
            values = iter(values)
            return structure.unflatten([next(values) if keep else None for keep in present])

        return tuple(leaf for leaf in leaves if leaf is not None), restore

    arrays, inputs = flatten(arguments)
    output = None

    def flat(*values):
        nonlocal output
        leaves, definition = flatten(function(*inputs(values)))
        output = definition
        return tuple(leaves)

    if backend.name == "jax":
        import jax

        values = jax.vmap(flat)(*arrays)
    elif backend.name == "torch":
        values = backend.kernels["map"](
            flat, *arrays, count=arrays[0].shape[0], sequential=sequential
        )
    else:
        raise ValueError(f"No program mapping policy for {backend.name!r}")
    return output(values)


def batch_implicit(backend, value, vjp, jvp, *, validate, empty):
    """Put the custom derivative outside the map, retaining the scalar plan's rules.

    In particular this does not ask PyTorch to vmap a custom autograd.Function.
    Broadcast inputs are expanded before this boundary, so their native broadcast
    pullbacks sum gradients back into the original shared or singleton dimensions.
    """

    def zero(array):
        dtype = canonical_dtype(array)
        if dtype == "key" or dtype.kind not in "fc":
            return None
        return backend.kernels["zeros"](array, shape=array.shape, dtype=dtype)

    def derivative(function, mode, arguments):
        if arguments[0][0].shape[0] == 0:
            return backend.tree_map(zero, arguments[0] if mode == "reverse" else arguments[2])
        validate(mode, arguments[0][0].shape[0])
        return map_batch(
            function, arguments, backend, sequential=backend.name == "torch" and mode == "forward"
        )

    return backend.implicit(
        lambda *args: empty(*args) if args[0].shape[0] == 0 else map_batch(value, args, backend),
        vjp=lambda *args: derivative(vjp, "reverse", args),
        jvp=lambda *args: derivative(jvp, "forward", args),
    )
