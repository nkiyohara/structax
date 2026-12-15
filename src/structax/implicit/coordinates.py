"""Internal state coordinates and independent batching for implicit solvers."""

from dataclasses import replace
from functools import partial
from math import prod
from operator import index
from types import FunctionType, MethodType

from array_api_compat import array_namespace

from ..backends import array_dtype, capturing_graph, native_backend_of, tree_backend
from ..result import Result

_CLOSED_OVER = (
    "implicit solvers differentiate only through *args; pass closed-over parameters as arguments"
)


def require_explicit_parameters(function):
    """Refuse differentiable arrays that a solver function captures.

    The implicit derivative pairs the solution with ``args`` only. A captured
    PyTorch tensor that requires a gradient, or a captured JAX tracer, would
    silently receive a zero derivative. Closure cells, default values and
    ``functools.partial`` bindings are searched, through tuples, lists, dicts
    and captured functions.
    """
    if capturing_graph():
        # The captured kernel checks the residual with every explicit input detached.
        return
    pending, seen = [function], set()
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if hasattr(value, "dtype") and native_backend_of(value).is_differentiated(value):
            raise ValueError(_CLOSED_OVER)
        if isinstance(value, (tuple, list)):
            pending.extend(value)
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, partial):
            pending.extend((value.func, *value.args, *value.keywords.values()))
        elif isinstance(value, MethodType):
            pending.append(value.__func__)
        elif isinstance(value, FunctionType):
            for cell in value.__closure__ or ():
                try:
                    pending.append(cell.cell_contents)
                except ValueError:  # A cell that is still empty holds nothing.
                    pass
            pending.extend(value.__defaults__ or ())
            pending.extend((value.__kwdefaults__ or {}).values())


class Coordinates:
    """A static, invertible array-tree layout; no values enter solver planning."""

    def __init__(self, initial, *, realify=False):
        self.backend = tree_backend(initial)
        leaves, self.tree = self.backend.tree_flatten(initial)
        if not leaves:
            raise TypeError("x0 must contain at least one inexact array")
        leaves = [self.backend.state_array(x) for x in leaves]
        if any(array_dtype(x).kind not in "fc" for x in leaves):
            raise TypeError("x0 leaves must be inexact arrays")
        self.shapes = tuple(tuple(x.shape) for x in leaves)
        self.dtypes = tuple(x.dtype for x in leaves)
        self.complex = tuple(array_dtype(x).kind == "c" for x in leaves)
        devices = {self.backend.device_of(x) for x in leaves} - {None}
        if len(devices) > 1:
            raise TypeError("x0 leaves must be on the same device")
        self.device = next(iter(devices), None)
        if any(self.complex) and not all(self.complex) and not realify:
            raise TypeError("mixed real and complex states require holomorphic=False")
        self.realify = realify
        self.initial = self._pack(leaves)

    def pack(self, state):
        leaves, tree = self.backend.tree_flatten(state)
        if tree != self.tree:
            raise TypeError("residual must preserve the state PyTree structure")
        return self._pack([self.backend.state_array(x) for x in leaves])

    def _pack(self, leaves):
        parts = []
        for x, shape, complex_ in zip(leaves, self.shapes, self.complex, strict=True):
            if (
                tuple(x.shape) != shape
                or array_dtype(x).kind not in "fc"
                or (array_dtype(x).kind == "c") != complex_
                or (
                    self.device is not None and self.backend.device_of(x) not in (None, self.device)
                )
            ):
                raise TypeError("residual must preserve each leaf's shape, field and device")
            flat = x.reshape(-1)
            parts.extend((flat.real, flat.imag) if self.realify and complex_ else (flat,))
        return array_namespace(*parts).concat(parts)

    def unpack(self, vector):
        leaves, start = [], 0
        for shape, dtype, complex_ in zip(self.shapes, self.dtypes, self.complex, strict=True):
            size = prod(shape)
            part = vector[start : start + size]
            start += size
            if self.realify and complex_:
                part = part + 1j * vector[start : start + size]
                start += size
            part = array_namespace(part).astype(part, dtype, copy=False)
            leaves.append(part.reshape(shape))
        return self.tree.unflatten(leaves)


def batch_solve(solve, x0, args, ndims, in_axes):
    """Map independent solves; parameter axes are explicit, never guessed."""
    ndims = index(ndims)
    if ndims < 0:
        raise ValueError("ndims must be nonnegative")
    if not ndims:
        if in_axes is not None:
            raise ValueError("in_axes requires ndims > 0")
        return solve(x0, *args)
    backend = tree_backend(x0)
    leaves, _ = backend.tree_flatten(x0)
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

    initial = backend.tree_map(collapse, x0)
    params = tuple(
        backend.tree_map(collapse, arg) if axis == 0 else arg
        for arg, axis in zip(args, axes, strict=True)
    )
    result = backend.map_leading(solve, (initial, *params), (0, *axes), count=count, like=leaves[0])

    def restore(x):
        return None if x is None else x.reshape((*shape, *x.shape[1:]))

    return backend.tree_map(restore, result)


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
