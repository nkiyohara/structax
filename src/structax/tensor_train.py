"""Exact matrix product operators and their contractions."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import reduce
from itertools import accumulate
from math import prod
from operator import mul
from typing import Any, ClassVar

from . import kernels
from .backends import arithmetic_dtype, canonical_dtype, register_kinds, working_dtype
from .errors import Unsupported
from .ir import ask
from .operators import Array, Leaf, Product, Sum
from .operators.helpers import _array, _orientations, _promote, _static_size
from .properties import Property, assume
from .queries import Apply, Diag, Query, Trace
from .rules import shapes
from .rules.core import factorization, properties_of, reduction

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


def _matching_trains(a):
    parts = a.terms if isinstance(a, Sum) else a.factors
    if not all(isinstance(t, TensorTrain) for t in parts):
        return False
    if len({len(t.cores) for t in parts}) != 1:
        return False
    modes = [tuple(t._size(c.shape[1:3]) for c in t.cores) for t in parts]
    if isinstance(a, Sum):
        return all(m == modes[0] for m in modes)
    return all(
        all(x[1] == y[0] for x, y in zip(xs, ys, strict=True)) for xs, ys in zip(modes, modes[1:])
    )


@factorization(shapes.leaf, where=_matching_trains, proof="Structax.TensorTrain.add")
def combine_tensor_train_terms(a: Sum) -> TensorTrain:
    """A weighted tensor-train sum is an exact direct sum of its bond spaces."""
    terms = []
    for weight, term in zip(a.weights, a.terms, strict=True):
        cores = tuple(_cast(term.oriented(c), a.dtype) for c in term.cores)
        terms.append(TensorTrain((weight * cores[0], *cores[1:])))
    return replace(reduce(tensor_train_add, terms), properties=properties_of(a))


@factorization(shapes.leaf, where=_matching_trains, proof="Structax.TensorTrain.matmul")
def multiply_tensor_train_terms(a: Product) -> TensorTrain:
    """Multiply matching tensor-train modes exactly, pairing their bond spaces."""
    return replace(reduce(tensor_train_matmul, a.factors), properties=properties_of(a))


def _tt_closure_requests(a):
    if isinstance(a, (Sum, Product)) and _matching_trains(a):
        return (shapes.Request(a, shapes.leaf),)
    return ()


@reduction(
    (Apply, Diag, Trace),
    forms=_tt_closure_requests,
    where=lambda q: bool(_tt_closure_requests(q.operator)),
    proof="Structax.Closure.through_a_form",
)
def through_tensor_train_closure(query: Query, forms: Any) -> Array:
    """Contract an exact tensor-train closure when cheaper than its separate actions."""
    return ask(replace(query, operator=forms[0]))


def _trace_pair(a):
    return (
        len(a.factors) == 2
        and _matching_trains(a)
        and all(
            x._size(cx.shape[1:3])[0] == y._size(cy.shape[1:3])[1]
            for x, y in (a.factors,)
            for cx, cy in zip(x.cores, y.cores, strict=True)
        )
    )


@reduction(Trace, where=_trace_pair, proof="Structax.TensorTrain.trace_product")
def trace_tensor_train_product(a: Product) -> Array:
    """Contract a two-train trace through a two-bond environment without forming product cores."""
    x, y = a.factors
    environment = kernels.ones((1, 1), dtype=a.dtype, like=x.cores[0])
    for cx, cy in zip(x.cores, y.cores, strict=True):
        cx, cy = _cast(x.oriented(cx), a.dtype), _cast(y.oriented(cy), a.dtype)
        xl, m, n, xr = cx.shape
        yl, _, _, yr = cy.shape
        # E[a,b] X[a,i,j,c] Y[b,j,i,d] -> E'[c,d], in two matrix products.
        first = kernels.matmul(
            kernels.transpose(environment), kernels.reshape(cx, shape=(xl, m * n * xr))
        )
        first = kernels.reshape(first, shape=(yl, m, n, xr))
        first = kernels.reshape(
            kernels.moveaxis(first, source=3, destination=0), shape=(xr, yl * m * n)
        )
        second = kernels.reshape(
            kernels.moveaxis(cy, source=1, destination=2), shape=(yl * m * n, yr)
        )
        environment = kernels.matmul(first, second)
    return kernels.reshape(environment, shape=())


def tensor_train_round(
    a: TensorTrain, *, max_rank: int | None = None, rtol: float | None = None
) -> TensorTrain:
    """Explicit TT-SVD compression; never an equality rewrite.

    Right orthogonalization followed by left SVD truncation bounds the relative
    Frobenius error by ``rtol`` unless ``max_rank`` forces additional truncation.
    Tolerance-based ranks depend on values and require eager arrays; fixed ranks
    can be used under AD/JIT. Truncation clears promises about the original map.
    """
    import math
    from operator import index

    import numpy as np

    if not isinstance(a, TensorTrain):
        raise TypeError("tensor_train_round expects a TensorTrain")
    if max_rank is not None:
        max_rank = index(max_rank)
        if max_rank < 1:
            raise ValueError("max_rank must be positive")
    if rtol is not None and (not math.isfinite(rtol) or rtol < 0):
        raise ValueError("rtol must be finite and nonnegative")
    cores = [_cast(a.oriented(c), working_dtype(a.dtype)) for c in a.cores]
    if 0 in a.shape:
        return TensorTrain(
            tuple(
                kernels.zeros((1, c.shape[1], c.shape[2], 1), dtype=working_dtype(a.dtype), like=c)
                for c in cores
            )
        )
    for i in range(len(cores) - 1, 0, -1):
        left_rank, m, n, r = cores[i].shape
        matrix = kernels.reshape(cores[i], shape=(left_rank, m * n * r))
        q, upper = kernels.qr(kernels.conj(kernels.transpose(matrix)))
        rank = q.shape[1]
        cores[i] = kernels.reshape(kernels.conj(kernels.transpose(q)), shape=(rank, m, n, r))
        previous = cores[i - 1]
        joined = kernels.matmul(
            kernels.reshape(previous, shape=(-1, left_rank)), kernels.conj(kernels.transpose(upper))
        )
        cores[i - 1] = kernels.reshape(joined, shape=(*previous.shape[:3], rank))
    budget = None
    if rtol is not None and len(cores) > 1:
        norm = kernels.sum(kernels.abs(cores[0]) ** 2)
        if hasattr(norm, "detach"):
            norm = norm.detach().cpu()
        budget = float(np.asarray(norm)) * rtol**2 / (len(cores) - 1)
    for i in range(len(cores) - 1):
        left_rank, m, n, r = cores[i].shape
        u, s, vh = kernels.svd(kernels.reshape(cores[i], shape=(left_rank * m * n, r)))
        rank = min(s.shape[0], max_rank) if max_rank is not None else s.shape[0]
        if budget is not None:
            values = s.detach().cpu().numpy() if hasattr(s, "detach") else np.asarray(s)
            tail = np.cumsum((values**2)[::-1])[::-1]
            required = next((j for j in range(1, len(values)) if tail[j] <= budget), len(values))
            rank = min(rank, required)
        cores[i] = kernels.reshape(u[:, :rank], shape=(left_rank, m, n, rank))
        transfer = s[:rank, None] * vh[:rank]
        following = cores[i + 1]
        cores[i + 1] = kernels.reshape(
            kernels.matmul(transfer, kernels.reshape(following, shape=(r, -1))),
            shape=(rank, *following.shape[1:]),
        )
    return TensorTrain(tuple(cores))


rules = (
    trace_tensor_train,
    diagonal_tensor_train,
    combine_tensor_train_terms,
    multiply_tensor_train_terms,
    trace_tensor_train_product,
    through_tensor_train_closure,
)

# Also register the leaf when this module is loaded after the package's initial registration.
register_kinds()
