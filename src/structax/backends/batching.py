"""Leading-axis execution policy for programs with custom derivatives.

JAX maps primal and derivative programs natively. PyTorch maps primal and reverse
programs with its usual warned fallback for unsupported batching rules; forward
programs explicitly use scalar slices because dual construction cannot be vmapped.
NumPy dispatches instructions in ir.run instead. None derivative leaves survive
flattening in every path. Empty programs use supplied output metadata, never samples.
"""

from . import canonical_dtype


def column_call(backend, packed, independent, mapped_outputs, arrays):
    """Keep a packed scalar call until a JAX map introduces a batch axis."""
    if backend.name != "jax" or all(map(backend.is_concrete, arrays)):
        return packed(*arrays)

    import jax
    from jax.custom_batching import custom_vmap

    call = custom_vmap(packed)

    @call.def_vmap
    def batch(size, mapped, *args):
        # Replay the independent dataflow under the native map. Each enclosing
        # map can then see the true dependencies too, even across a jit boundary.
        outputs = mapped_outputs(mapped)
        inputs = tuple(0 if flag else None for flag in mapped)
        axes = tuple(0 if flag else None for flag in outputs)
        return jax.vmap(independent, in_axes=inputs, out_axes=axes, axis_size=size)(*args), outputs

    return call(*arrays)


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


def batch_implicit(backend, value, vjp, jvp, second, *, input_count, validate, empty):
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
            return backend.tree_map(zero, arguments[0] if mode != "forward" else arguments[2])
        validate(mode, arguments[0][0].shape[0])
        return map_batch(
            function, arguments, backend, sequential=backend.name == "torch" and mode == "forward"
        )

    # Extra arguments are retained SSA values, never differentiation slots.
    # The scalar plan already accounts for the dependence on original inputs.
    def reverse(args, outputs, bars, *activity):
        grads = derivative(
            lambda *xs: vjp(*xs, *activity), "reverse", (args[:input_count], outputs, bars)
        )
        return tuple(grads) + (None,) * (len(args) - input_count)

    def forward(args, directions, outputs, *activity):
        return derivative(
            lambda *xs: jvp(*xs, *activity),
            "forward",
            (args[:input_count], directions[:input_count], outputs),
        )

    def mixed(args, outputs, bars, directions):
        grads = derivative(
            second, "hvp", (args[:input_count], outputs, bars, directions[:input_count])
        )
        return tuple(grads) + (None,) * (len(args) - input_count)

    mixed.activity = getattr(second, "activity", False)
    mixed.refusal = getattr(second, "refusal", None)
    mixed.estimated = getattr(second, "estimated", False)
    mixed.floating_outputs = getattr(second, "floating_outputs", 1)
    return backend.implicit(
        lambda *args: empty(*args) if args[0].shape[0] == 0 else map_batch(value, args, backend),
        vjp=reverse,
        jvp=forward,
        second=mixed,
    )


def execute_chunks(backend, function, arrays, ndims, shape, width, fixed):
    """Slice before expanding inputs. Only finished answer records cross chunks."""
    from math import prod

    import numpy as np

    count = prod(shape)
    table = backend.kernels

    def chunk(start, size, retained):
        def lanes(a, n):
            core = tuple(a.shape[n:])
            if size == count:
                expanded = table["broadcast_to"](a, shape=shape + core)
                return table["reshape"](expanded, shape=(size, *core))
            if prod(a.shape[:n]) == 1:
                return table["broadcast_to"](a.reshape(core), shape=(size, *core))
            if n == 1 and tuple(a.shape[:1]) == shape:
                if backend.name == "jax":
                    import jax

                    return jax.lax.dynamic_slice_in_dim(a, start, size)
                return a[start : start + size]
            # A reshape of a partially broadcast tensor can copy the whole
            # batch. Gather just this chunk using row-major coordinates.
            if backend.name == "jax":
                import jax.numpy as jnp

                indices = jnp.unravel_index(start + jnp.arange(size), shape)
            else:
                indices = np.unravel_index(np.arange(start, start + size), shape)
            return a[
                tuple(0 if d == 1 else i for i, d in zip(indices[-n:], a.shape[:n], strict=True))
            ]

        inputs = tuple(lanes(a, n) for a, n in zip(arrays, ndims, strict=True))
        held = tuple(table["broadcast_to"](a, shape=(size, *a.shape)) for a in retained)
        return function(*inputs, *held)

    if width >= count:
        return chunk(0, count, fixed)
    if not backend.supports_implicit_ad:
        from .numpy_batching import collect_chunks

        return collect_chunks(
            ((i, chunk(i, min(width, count - i), fixed)) for i in range(0, count, width)), count
        )
    if backend.name == "jax":
        import jax
        import jax.numpy as jnp

        groups, tail = divmod(count, width)

        def step(retained, i):
            return retained, chunk(i * width, width, retained)

        fixed, blocks = jax.lax.scan(step, fixed, jnp.arange(groups))
        full = jax.tree.map(lambda x: x.reshape(groups * width, *x.shape[2:]), blocks)
        if not tail:
            return full
        parts = (full, chunk(groups * width, tail, fixed))
    else:
        parts = tuple(chunk(i, min(width, count - i), fixed) for i in range(0, count, width))
    return backend.tree_map(lambda *xs: table["concatenate"](*xs, axis=0), *parts)
