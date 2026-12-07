"""Exact matrix product operators and their contractions."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import reduce
from itertools import accumulate
from math import prod
from operator import mul
from typing import ClassVar

from . import kernels
from .backends import arithmetic_dtype, canonical_dtype, register_kinds, working_dtype
from .errors import Unsupported
from .operators import Array, Leaf
from .operators.helpers import _array, _orientations, _promote, _static_size
from .properties import Property, assume
from .queries import Diag, Trace
from .rules.core import reduction

_REFERENCE = (
    "I. V. Oseledets, Tensor-Train Decomposition, SIAM J. Sci. Comput. 33 (2011), §4; "
    "A. Novikov et al., Tensorizing Neural Networks, NeurIPS 28 (2015), §3"
)


@dataclass(frozen=True, repr=False, eq=False)
class TensorTrain(Leaf):
    """A matrix product operator with cores of shape `(left, rows, columns, right)`."""

    serializable: ClassVar[bool] = True

    cores: tuple[Array, ...]

    def __post_init__(self):
        if not self.cores:
            raise ValueError("tensor_train needs at least one core")
        previous = 1
        for i, core in enumerate(self.cores):
            if len(core.shape) != 4:
                raise ValueError(f"tensor-train core {i} must be 4D, got shape {core.shape}")
            left, _, _, right = (_static_size(n, f"core {i} dimension") for n in core.shape)
            if left == 0 or right == 0:
                raise ValueError(f"tensor-train core {i} must have positive bond ranks")
            if left != previous:
                if i == 0:
                    raise ValueError("the first tensor-train core must have left bond rank 1")
                raise ValueError(
                    f"tensor-train bond before core {i} has ranks {previous} and {left}"
                )
            if canonical_dtype(core) == "key" or arithmetic_dtype(core).kind not in "iufc":
                raise TypeError(f"tensor-train core {i} needs an arithmetic dtype")
            previous = right
        if previous != 1:
            raise ValueError("the last tensor-train core must have right bond rank 1")

    @property
    def shape(self):
        return self._size(tuple(prod(core.shape[i] for core in self.cores) for i in (1, 2)))

    @property
    def dtype(self):
        return _promote(*(canonical_dtype(core) for core in self.cores))

    def conj(self):
        """Conjugate the operator by changing its orientation."""
        return replace(
            self, orientation=_orientations[True][_orientations[False][self.orientation]]
        )

    def oriented(self, core):
        """Read a core in this orientation, keeping its bonds in place."""
        if self.orientation in ("transpose", "adjoint"):
            core = kernels.moveaxis(core, source=1, destination=2)
        return self._conjugate(core)

    def _conjugate(self, value):
        return kernels.conj(value) if self.orientation in ("adjoint", "conjugate") else value

    def norm_bound(self):
        """The product of the core Frobenius norms bounds the spectral norm."""
        dtype = working_dtype(self.dtype)
        if 0 in self.shape:
            return kernels.zeros((), dtype="real", like=self.cores[0])
        return reduce(kernels.mul, (_frobenius(_cast(core, dtype)) for core in self.cores))

    def matvec(self, x):
        dtype = _promote(self.dtype, canonical_dtype(x))
        result_shape = (self.shape[0], *x.shape[1:])
        if 0 in self.shape or 0 in x.shape[1:]:
            return kernels.zeros(result_shape, dtype=dtype, like=x)

        shapes = tuple(
            (left, *self._size((m, n)), right)
            for left, m, n, right in (core.shape for core in self.cores)
        )
        rows = tuple(shape[1] for shape in shapes)
        columns = tuple(shape[2] for shape in shapes)
        left = tuple(zip(_prefix_products(rows), _suffix_products(columns), strict=True))
        right = tuple(zip(_prefix_products(columns), _suffix_products(rows), strict=True))
        left_to_right = _sweep_cost(shapes, left, 3) < _sweep_cost(shapes, right, 0)
        grid = _cast(x, dtype)
        width = prod(x.shape[1:])
        indices = range(len(shapes))
        for k in indices if left_to_right else reversed(indices):
            left_rank, m, n, right_rank = shapes[k]
            core = _cast(self.oriented(self.cores[k]), dtype)
            # Pair the incoming bond with the input mode and the outgoing bond with the row.
            if left_to_right:
                core = kernels.moveaxis(core, source=(1, 3), destination=(0, 1))
                contracted, emitted = left_rank * n, m * right_rank
                before, after = left[k]
            else:
                contracted, emitted = n * right_rank, left_rank * m
                before, after = right[k]
            step = kernels.reshape(core, shape=(emitted, contracted))
            grid = kernels.reshape(grid, shape=(before, contracted, after * width))
            grid = kernels.matmul(step, grid)
        return kernels.reshape(grid, shape=result_shape)


def tensor_train(cores: Sequence[Array], *properties: Property) -> TensorTrain:
    """Build an exact tensor-train matrix with row-major row and column modes."""
    train = TensorTrain(tuple(_array(core, 4, entries=False) for core in cores))
    return assume(train, *properties) if properties else train


def tensor_train_vector(cores: Sequence[Array], *properties: Property) -> TensorTrain:
    """Build a column vector from cores of shape `(left, rows, right)`."""
    arrays = tuple(_array(core, 3, entries=False) for core in cores)
    return tensor_train(
        tuple(kernels.reshape(core, shape=(*core.shape[:2], 1, core.shape[2])) for core in arrays),
        *properties,
    )


def _cast(x, dtype):
    return x if canonical_dtype(x) == dtype else kernels.astype(x, dtype=dtype)


def _frobenius(core):
    absolute = kernels.abs(core)
    scale = kernels.max(absolute)
    divisor = kernels.where(kernels.eq(scale, 0), 1, scale)
    unit = kernels.div(absolute, divisor)
    return kernels.mul(scale, kernels.sqrt(kernels.sum(kernels.mul(unit, unit))))


def _prefix_products(sizes):
    return tuple(accumulate(sizes, mul, initial=1))[:-1]


def _suffix_products(sizes):
    return _prefix_products(sizes[::-1])[::-1]


def _sweep_cost(shapes, grids, outgoing):
    flops, peak = 0, 0
    for shape, (before, after) in zip(shapes, grids, strict=True):
        other_modes = int(before) * int(after)
        flops += other_modes * prod(map(int, shape))
        peak = max(peak, other_modes * int(shape[1]) * int(shape[outgoing]))
    return flops, peak


def _square_modes(a):
    return all(m == n for _, m, n, _ in (core.shape for core in a.cores))


def _mode_diagonal(core):
    left, m, _, right = core.shape
    physical_first = kernels.moveaxis(core, source=(1, 2), destination=(0, 1))
    flattened = kernels.reshape(physical_first, shape=(m * m, left, right))
    positions = kernels.mul(kernels.arange(core, n=m), int(m) + 1)
    return kernels.moveaxis(kernels.gather(flattened, positions), source=0, destination=1)


@reduction(Trace, where=_square_modes, proof="Structax.TensorTrain.trace", reference=_REFERENCE)
def trace_tensor_train(a: TensorTrain) -> Array:
    """Sum each core over its mode diagonal, then contract the transfer matrices."""
    if 0 in a.shape:
        return kernels.zeros((), dtype=a.dtype, like=a.cores[0])
    dtype = a.dtype
    transfers = (kernels.sum(_mode_diagonal(_cast(core, dtype)), axis=1) for core in a.cores)
    result = next(transfers)
    for transfer in transfers:
        result = kernels.matmul(result, transfer)
    return a._conjugate(kernels.reshape(result, shape=()))


@reduction(Diag, where=_square_modes, proof="Structax.TensorTrain.diagonal", reference=_REFERENCE)
def diagonal_tensor_train(a: TensorTrain, offset: int) -> Array:
    """Contract the bonds of the mode diagonals, retaining every physical index."""
    if offset:
        raise Unsupported("tensor-train diagonal contraction needs offset zero")
    (size, _) = a.shape
    dtype = a.dtype
    if not size:
        return kernels.zeros((0,), dtype=dtype, like=a.cores[0])
    front = _mode_diagonal(_cast(a.cores[0], dtype))
    for core in a.cores[1:]:
        left, m, _, right = core.shape
        prefix = prod(front.shape[:-1])
        front = kernels.reshape(front, shape=(prefix, left))
        mode = kernels.reshape(_mode_diagonal(_cast(core, dtype)), shape=(left, m * right))
        front = kernels.reshape(kernels.matmul(front, mode), shape=(prefix * m, right))
    return a._conjugate(kernels.reshape(front, shape=(size,)))


def tensor_train_add(a: TensorTrain, b: TensorTrain) -> TensorTrain:
    """Form the exact sum, adding the two ranks at each interior bond."""
    if len(a.cores) != len(b.cores) or any(
        a._size(x.shape[1:3]) != b._size(y.shape[1:3])
        for x, y in zip(a.cores, b.cores, strict=True)
    ):
        raise ValueError("tensor_train_add needs matching row and column sizes at every mode")
    dtype = _promote(a.dtype, b.dtype)
    cores = []
    last = len(a.cores) - 1
    for i, (x, y) in enumerate(zip(a.cores, b.cores, strict=True)):
        x, y = _cast(a.oriented(x), dtype), _cast(b.oriented(y), dtype)
        if last == 0:
            core = kernels.add(x, y)
        elif i == 0 or i == last:
            core = kernels.concatenate((x, y), axis=3 if i == 0 else 0)
        else:
            xl, m, n, xr = x.shape
            yl, _, _, yr = y.shape
            top = kernels.concatenate(
                (x, kernels.zeros((xl, m, n, yr), dtype=dtype, like=x)), axis=3
            )
            bottom = kernels.concatenate(
                (kernels.zeros((yl, m, n, xr), dtype=dtype, like=y), y), axis=3
            )
            core = kernels.concatenate((top, bottom), axis=0)
        cores.append(core)
    return TensorTrain(tuple(cores))


def tensor_train_matmul(a: TensorTrain, b: TensorTrain) -> TensorTrain:
    """Form the exact product, multiplying the two ranks at each interior bond."""
    if len(a.cores) != len(b.cores) or any(
        a._size(x.shape[1:3])[1] != b._size(y.shape[1:3])[0]
        for x, y in zip(a.cores, b.cores, strict=True)
    ):
        raise ValueError("tensor_train_matmul needs matching contracted sizes at every mode")
    dtype = _promote(a.dtype, b.dtype)
    cores = []
    for x, y in zip(a.cores, b.cores, strict=True):
        x, y = _cast(a.oriented(x), dtype), _cast(b.oriented(y), dtype)
        xl, m, shared, xr = x.shape
        yl, _, n, yr = y.shape
        left = kernels.reshape(
            kernels.moveaxis(x, source=2, destination=3), shape=(xl * m * xr, shared)
        )
        right = kernels.reshape(
            kernels.moveaxis(y, source=1, destination=0), shape=(shared, yl * n * yr)
        )
        product = kernels.reshape(kernels.matmul(left, right), shape=(xl, m, xr, yl, n, yr))
        paired = kernels.moveaxis(product, source=(3, 2), destination=(1, 4))
        cores.append(kernels.reshape(paired, shape=(xl * yl, m, n, xr * yr)))
    return TensorTrain(tuple(cores))


rules = (trace_tensor_train, diagonal_tensor_train)

# Also register the leaf when this module is loaded after the package's initial registration.
register_kinds()
