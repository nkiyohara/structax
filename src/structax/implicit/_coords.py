"""Internal state coordinates and independent batching for implicit solvers."""

import sys
from dataclasses import replace
from math import prod
from operator import index

from array_api_compat import is_torch_array

from ..backends import canonical_dtype
from ..result import Result


def holds_torch(tree):
    """Whether a tree holds PyTorch tensors, read with PyTorch's own registry."""
    if "torch" not in sys.modules:
        return False
    from torch.utils._pytree import tree_leaves

    return any(is_torch_array(x) for x in tree_leaves(tree))


class Trees:
    """PyTree operations of the array library that owns the leaves.

    JAX does not know containers registered with PyTorch, and it orders dict
    keys where PyTorch keeps insertion order. Each library flattens its own.
    """

    def __init__(self, torch):
        self.torch = torch

    def flatten(self, tree):
        if self.torch:
            from torch.utils._pytree import tree_flatten

            return tree_flatten(tree)
        import jax

        return jax.tree.flatten(tree)

    def unflatten(self, structure, leaves):
        if self.torch:
            from torch.utils._pytree import tree_unflatten

            return tree_unflatten(list(leaves), structure)
        return structure.unflatten(leaves)

    def leaves(self, tree):
        return self.flatten(tree)[0]

    def map(self, function, tree, *rest):
        if self.torch:
            from torch.utils._pytree import tree_map

            return tree_map(function, tree, *rest)
        import jax

        return jax.tree.map(function, tree, *rest)

    def map_present(self, function, tree, *rest):
        """Map leaves that hold a value. PyTorch counts None as a leaf; JAX does not."""
        if not self.torch:
            return self.map(function, tree, *rest)
        return self.map(lambda x, *xs: None if x is None else function(x, *xs), tree, *rest)


class Coordinates:
    """A static, invertible array-tree layout; no values enter solver planning."""

    def __init__(self, initial, *, realify=False):
        self.torch = holds_torch(initial)
        self.trees = Trees(self.torch)
        leaves, self.tree = self.trees.flatten(initial)
        if not leaves:
            raise TypeError("x0 must contain at least one inexact array")
        if self.torch:
            if not all(is_torch_array(x) for x in leaves):
                raise TypeError("x0 leaves must use the same array backend")
        else:
            import jax.numpy as jnp

            if any(is_torch_array(x) for x in leaves):
                raise TypeError(
                    "x0 holds PyTorch tensors in a container PyTorch does not flatten; "
                    "use tuples, lists and dicts, or register it with torch.utils._pytree"
                )
            leaves = [jnp.asarray(x) for x in leaves]
        if any(canonical_dtype(x).kind not in "fc" for x in leaves):
            raise TypeError("x0 leaves must be inexact arrays")
        self.shapes = tuple(tuple(x.shape) for x in leaves)
        self.dtypes = tuple(x.dtype for x in leaves)
        self.complex = tuple(canonical_dtype(x).kind == "c" for x in leaves)
        self.device = leaves[0].device if self.torch else None
        if self.torch and any(x.device != self.device for x in leaves):
            raise TypeError("x0 leaves must be on the same device")
        if any(self.complex) and not all(self.complex) and not realify:
            raise TypeError("mixed real and complex states require holomorphic=False")
        self.realify = realify
        self.initial = self.pack(self.trees.unflatten(self.tree, leaves))

    def pack(self, state):
        leaves, tree = self.trees.flatten(state)
        if tree != self.tree:
            raise TypeError("residual must preserve the state PyTree structure")
        if not self.torch:
            import jax.numpy as jnp
        parts = []
        for x, shape, complex_ in zip(leaves, self.shapes, self.complex, strict=True):
            if is_torch_array(x) != self.torch:
                raise TypeError("residual must preserve the state array backend")
            if not self.torch:
                x = jnp.asarray(x)
            if (
                tuple(x.shape) != shape
                or canonical_dtype(x).kind not in "fc"
                or (canonical_dtype(x).kind == "c") != complex_
                or (self.torch and x.device != self.device)
            ):
                raise TypeError("residual must preserve each leaf's shape, field and device")
            flat = x.reshape(-1)
            parts.extend((flat.real, flat.imag) if self.realify and complex_ else (flat,))
        if self.torch:
            import torch

            return torch.cat(parts)
        return jnp.concatenate(parts)

    def unpack(self, vector):
        leaves, start = [], 0
        for shape, dtype, complex_ in zip(self.shapes, self.dtypes, self.complex, strict=True):
            size = prod(shape)
            part = vector[start : start + size]
            start += size
            if self.realify and complex_:
                part = part + 1j * vector[start : start + size]
                start += size
            part = part.to(dtype) if self.torch else part.astype(dtype)
            leaves.append(part.reshape(shape))
        return self.trees.unflatten(self.tree, leaves)


def batch_solve(solve, x0, args, ndims, in_axes):
    """Map independent solves; parameter axes are explicit, never guessed."""
    ndims = index(ndims)
    if ndims < 0:
        raise ValueError("ndims must be nonnegative")
    if not ndims:
        if in_axes is not None:
            raise ValueError("in_axes requires ndims > 0")
        return solve(x0, *args)
    trees = Trees(holds_torch(x0))
    leaves = trees.leaves(x0)
    if not leaves or any(getattr(x, "ndim", 0) < ndims for x in leaves):
        raise ValueError("every state leaf needs ndims leading axes")
    shape = tuple(leaves[0].shape[:ndims])
    if any(tuple(x.shape[:ndims]) != shape for x in leaves):
        raise ValueError("state leaves must have identical leading batch shapes")
    count = prod(shape)
    if not count:
        raise ValueError("empty leading batches are not supported")
    axes = (in_axes,) * len(args) if in_axes is None or isinstance(in_axes, int) else tuple(in_axes)
    if len(axes) != len(args) or any(axis not in (None, 0) for axis in axes):
        raise ValueError("in_axes must be None, 0, or one None/0 per positional argument")

    def collapse(x):
        if tuple(x.shape[:ndims]) != shape:
            raise ValueError("mapped argument leaves must match the leading batch shape")
        return x.reshape((count, *x.shape[ndims:]))

    initial = trees.map(collapse, x0)
    params = tuple(
        trees.map(collapse, arg) if axis == 0 else arg for arg, axis in zip(args, axes, strict=True)
    )
    if trees.torch:
        import torch

        answers = [
            solve(
                trees.map(lambda x: x[i], initial),
                *(
                    trees.map(lambda x: x[i], arg) if axis == 0 else arg
                    for arg, axis in zip(params, axes, strict=True)
                ),
            )
            for i in range(count)
        ]
        place = leaves[0].device
        result = trees.map_present(
            lambda *xs: torch.stack([torch.as_tensor(x, device=place) for x in xs]), *answers
        )
    else:
        import jax

        result = jax.vmap(solve, in_axes=(0, *axes))(initial, *params)
    return trees.map_present(lambda x: x.reshape((*shape, *x.shape[1:])), result)


def coordinate_solve(
    solver, function, initial, args, coefficient, realify, options, *, residual=False, fixed=False
):
    space = Coordinates(initial, realify=realify)

    def flat_function(vector, *params):
        state = space.unpack(vector)
        value = function(state, *params)
        if residual:
            packed = space.pack(value.value if isinstance(value, Result) else value)
            if fixed:
                # Unpacking rounds each coordinate to its leaf dtype. The fixed
                # point is certified for that state, the one the function saw
                # and the one returned, not for the wider flat coordinates.
                packed = space.pack(state) - packed
            return replace(value, value=packed) if isinstance(value, Result) else packed
        return value

    flat_coefficient = None
    if coefficient is not None:

        def flat_coefficient(vector, *params):
            return coefficient(space.unpack(vector), *params)

    keyword = "jacobian" if residual else "hessian"
    result = solver(flat_function, space.initial, *args, **{keyword: flat_coefficient}, **options)
    value = result.value
    if options.get("constraints") is not None:
        value = (space.unpack(value[0]), value[1])
    else:
        value = space.unpack(value)
    # Each flat solver has already masked its failed coordinates before unpacking.
    return replace(result, value=value, _masked=True)
