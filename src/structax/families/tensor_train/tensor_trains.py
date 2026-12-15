"""Exact matrix product operators and their contractions."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import accumulate, pairwise
from math import prod
from operator import mul
from typing import Any, ClassVar

import numpy as np

from ... import kernels
from ...algebra import TensorNetwork
from ...backends import arithmetic_dtype, canonical_dtype, register_kinds, working_dtype
from ...errors import Unsupported
from ...fields import literal_one
from ...operators import Array, Leaf, Product, Sum
from ...operators.expressions import column_norm_product
from ...operators.helpers import array_input, promote_dtypes, static_size
from ...operators.positive_scalars import PositiveScalar, checked_positive
from ...properties import Property, assume
from ...queries import Apply, DiagonalEntries, Norm, Query, Trace, real_dtype, working_precision
from ...rules import forms as factored_forms
from ...rules.core import factorization, properties_of, reduction
from ...rules.forwarding import forward_query

_REFERENCE = (
    "I. V. Oseledets, Tensor-Train Decomposition, SIAM J. Sci. Comput. 33 (2011), §4; "
    "A. Novikov et al., Tensorizing Neural Networks, NeurIPS 28 (2015), §3"
)


@dataclass(frozen=True, repr=False, eq=False)
class TensorTrain(Leaf):
    """A matrix product operator with cores of shape `(left, rows, columns, right)`."""

    _serializable: ClassVar[bool] = True

    cores: tuple[Array, ...]

    def __post_init__(self):
        if not self.cores:
            raise ValueError("tensor_train needs at least one core")
        previous = 1
        for i, core in enumerate(self.cores):
            if len(core.shape) != 4:
                raise ValueError(f"tensor-train core {i} must be 4D, got shape {core.shape}")
            left, _, _, right = (static_size(n, f"core {i} dimension") for n in core.shape)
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
        return promote_dtypes(*(canonical_dtype(core) for core in self.cores))

    def in_orientation(self, core):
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
        return column_norm_product(
            kernels.reshape(_cast(core, dtype), shape=(prod(core.shape),)) for core in self.cores
        )

    def matvec(self, x):
        dtype = promote_dtypes(self.dtype, canonical_dtype(x))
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
            core = _cast(self.in_orientation(self.cores[k]), dtype)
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
    train = TensorTrain(tuple(array_input(core, 4, entries=False) for core in cores))
    return assume(train, *properties) if properties else train


def tensor_train_vector(cores: Sequence[Array], *properties: Property) -> TensorTrain:
    """Build a column vector from cores of shape `(left, rows, right)`."""
    arrays = tuple(array_input(core, 3, entries=False) for core in cores)
    return tensor_train(
        tuple(kernels.reshape(core, shape=(*core.shape[:2], 1, core.shape[2])) for core in arrays),
        *properties,
    )


def _cast(x, dtype):
    return x if canonical_dtype(x) == dtype else kernels.astype(x, dtype=dtype)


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


@reduction(
    DiagonalEntries,
    where=_square_modes,
    proof="Structax.TensorTrain.diagonal",
    reference=_REFERENCE,
)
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
    """Form the exact sum, adding the two ranks at each interior bond.

    Use ``a + b`` to let the planner choose how to evaluate the sum.
    """
    if _train_modes(a) != _train_modes(b):
        raise ValueError("tensor_train_add needs matching row and column sizes at every mode")
    dtype = promote_dtypes(a.dtype, b.dtype)
    return TensorTrain(_add_cores(_oriented_cores(a, dtype), _oriented_cores(b, dtype)))


def _oriented_cores(a, dtype):
    return tuple(_cast(a.in_orientation(core), dtype) for core in a.cores)


def _add_cores(left, right):
    cores = []
    last = len(left) - 1
    for i, (x, y) in enumerate(zip(left, right, strict=True)):
        if last == 0:
            core = kernels.add(x, y)
        elif i == 0 or i == last:
            core = kernels.concatenate((x, y), axis=3 if i == 0 else 0)
        else:
            dtype = canonical_dtype(x)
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
    return tuple(cores)


def tensor_train_matmul(a: TensorTrain, b: TensorTrain) -> TensorTrain:
    """Form the exact product, multiplying the two ranks at each interior bond.

    Use ``a @ b`` to let the planner choose how to evaluate the product.
    """
    if not _contracted_modes_match(_train_modes(a), _train_modes(b)):
        raise ValueError("tensor_train_matmul needs matching contracted sizes at every mode")
    dtype = promote_dtypes(a.dtype, b.dtype)
    return TensorTrain(_multiply_cores(_oriented_cores(a, dtype), _oriented_cores(b, dtype)))


def _multiply_cores(left_cores, right_cores):
    cores = []
    for x, y in zip(left_cores, right_cores, strict=True):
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
    return tuple(cores)


def _contracted_modes_match(left, right):
    return len(left) == len(right) and all(
        n == m for (_, n), (m, _) in zip(left, right, strict=True)
    )


def _train_modes(a):
    if isinstance(a, TensorTrain):
        return tuple(a._size(core.shape[1:3]) for core in a.cores)
    if isinstance(a, Sum):
        first = _train_modes(a.terms[0])
        if first is not None and all(_train_modes(term) == first for term in a.terms[1:]):
            return first
    elif isinstance(a, Product):
        modes = tuple(map(_train_modes, a.factors))
        if all(mode is not None for mode in modes) and all(
            _contracted_modes_match(left, right) for left, right in pairwise(modes)
        ):
            return tuple((m, n) for (m, _), (_, n) in zip(modes[0], modes[-1], strict=True))
    return None


def _matching_trains(a):
    return _train_modes(a) is not None


def _train_part_requests(a):
    parts = a.terms if isinstance(a, Sum) else a.factors
    return tuple(
        factored_forms.FormRequest(part, factored_forms.leaf)
        for part in parts
        if not isinstance(part, TensorTrain)
    )


def _weighted_cores(cores, weight, dtype):
    """Scale a train by a sum weight through its first core."""
    if literal_one(weight):
        return cores
    if isinstance(weight, PositiveScalar):
        weight = checked_positive(weight, dtype=dtype)
    scalar = (
        _cast(weight, dtype)
        if hasattr(weight, "dtype")
        else kernels.constant(cores[0], value=weight, dtype=dtype)
    )
    return (kernels.mul(scalar, cores[0]), *cores[1:])


def _closure_cores(a, dtype):
    """The cores of a train, or of an exact sum or product of mode-aligned trains."""
    if isinstance(a, TensorTrain):
        return _oriented_cores(a, dtype)
    if isinstance(a, Sum):
        return reduce(
            _add_cores,
            (
                _weighted_cores(_closure_cores(term, dtype), weight, dtype)
                for weight, term in zip(a.weights, a.terms, strict=True)
            ),
        )
    return reduce(_multiply_cores, (_closure_cores(part, dtype) for part in a.factors))


def _train_parts(parts, forms, dtype):
    formed = iter(forms)
    for part in parts:
        train = part if isinstance(part, TensorTrain) else next(formed)
        if not isinstance(train, TensorTrain):
            raise Unsupported("the mode-aligned closure needs a tensor-train form")
        yield _oriented_cores(train, dtype)


@factorization(
    factored_forms.leaf,
    where=_matching_trains,
    forms=_train_part_requests,
    proof="Structax.TensorTrain.add",
)
def combine_tensor_train_terms(a: Sum, forms=()) -> TensorTrain:
    """A weighted tensor-train sum is an exact direct sum of its bond spaces."""
    dtype = a.dtype
    terms = (
        _weighted_cores(cores, weight, dtype)
        for weight, cores in zip(a.weights, _train_parts(a.terms, forms, dtype), strict=True)
    )
    return TensorTrain(reduce(_add_cores, terms), properties=properties_of(a))


@factorization(
    factored_forms.leaf,
    where=_matching_trains,
    forms=_train_part_requests,
    proof="Structax.TensorTrain.matmul",
)
def multiply_tensor_train_terms(a: Product, forms=()) -> TensorTrain:
    """Multiply matching tensor-train modes exactly, pairing their bond spaces."""
    cores = reduce(_multiply_cores, _train_parts(a.factors, forms, a.dtype))
    return TensorTrain(cores, properties=properties_of(a))


def _tt_closure_requests(a):
    if isinstance(a, (Sum, Product)) and _matching_trains(a):
        return (factored_forms.FormRequest(a, factored_forms.leaf),)
    return ()


@reduction(
    (Apply, DiagonalEntries, Trace, Norm),
    batchable=True,
    forms=_tt_closure_requests,
    where=lambda q: (
        (not isinstance(q, Norm) or q.ord == "fro") and bool(_tt_closure_requests(q.operator))
    ),
    proof="Structax.Closure.through_a_form",
)
def through_tensor_train_closure(query: Query, forms: Any) -> Array:
    """Contract an exact tensor-train closure when cheaper than its separate actions."""
    (train,) = forms
    if not isinstance(train, TensorTrain):
        raise Unsupported("the mode-aligned closure needs a tensor-train form")
    return forward_query(query, train)


def _scaled_core(core):
    _, exponent = kernels.frexp(kernels.max(kernels.component_abs(core)))
    return kernels.ldexp(core, -exponent), exponent


@reduction(
    Norm,
    where=lambda q: isinstance(q.operator, TensorTrain) and q.ord == "fro",
    proof="Structax.SelectionLowRank.qr_root",
)
def norm_tensor_train(query: Norm) -> Array:
    """Thin QR preserves the Gram at each bond and leaves the Frobenius norm in the final core."""
    a = query.operator
    dtype = working_precision(a)
    result_dtype = real_dtype(a)
    if 0 in a.shape:
        return kernels.zeros((), dtype=result_dtype, like=a.cores[0])
    if dtype == np.dtype(np.float16):
        dtype = np.dtype(np.float32)
    first, exponent = _scaled_core(_cast(a.cores[0], dtype))
    front = kernels.reshape(first, shape=(prod(first.shape[:-1]), first.shape[-1]))
    for raw_core in a.cores[1:]:
        _, transfer = kernels.qr(front)
        core, power = _scaled_core(_cast(raw_core, dtype))
        left, m, n, right = core.shape
        joined = kernels.matmul(transfer, kernels.reshape(core, shape=(left, m * n * right)))
        joined, shift = _scaled_core(joined)
        exponent = exponent + power + shift
        front = kernels.reshape(joined, shape=(transfer.shape[0] * m * n, right))
    return _cast(column_norm_product((front[:, 0],), exponent=exponent), result_dtype)


def _trace_pair(a):
    if len(a.factors) != 2 or not all(isinstance(part, TensorTrain) for part in a.factors):
        return False
    left, right = map(_train_modes, a.factors)
    return _contracted_modes_match(left, right) and _contracted_modes_match(right, left)


@reduction(Trace, where=_trace_pair, proof="Structax.TensorTrain.trace_product")
def trace_tensor_train_product(a: Product) -> Array:
    """Contract a two-train trace through a two-bond environment without forming product cores."""
    x, y = a.factors
    environment = kernels.ones((1, 1), dtype=a.dtype, like=x.cores[0])
    for cx, cy in zip(x.cores, y.cores, strict=True):
        cx, cy = _cast(x.in_orientation(cx), a.dtype), _cast(y.in_orientation(cy), a.dtype)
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


def _hadamard_trains(a):
    """The two trains of X ∘ Y when both have the same square physical modes."""
    parts = a._entrywise_operands
    if not parts or not all(isinstance(p, TensorTrain) and _square_modes(p) for p in parts):
        return None
    left, right = parts
    return parts if _train_modes(left) == _train_modes(right) else None


@reduction(
    Trace,
    where=lambda a: _hadamard_trains(a) is not None,
    proof="Structax.BandedTensorTrain.trace_hadamard",
    reference=_REFERENCE,
)
def trace_tensor_train_hadamard(a: TensorNetwork) -> Array:
    """tr(X ∘ Y) = Σᵢ Xᵢᵢ Yᵢᵢ, carrying one bond of each train from core to core.

    An environment E absorbs a mode as E' = Σᵢ X[i, i]ᵀ E Y[i, i], so a mode of size n
    costs O(n r s (r + s)) for ranks r and s. The bonds are never paired, and no vector
    of the N diagonal entries is formed. `Structax.BandedTensorTrain.hadamard_environment`
    equates this step with the transfer matrix on the paired bonds.
    """
    x, y = _hadamard_trains(a)
    dtype = a.dtype
    if 0 in a.shape:
        return kernels.zeros((), dtype=dtype, like=x.cores[0])
    environment = kernels.ones((1, 1), dtype=dtype, like=x.cores[0])
    for cores in zip(x.cores, y.cores, strict=True):
        cx, cy = (
            train._conjugate(_mode_diagonal(_cast(core, dtype)))
            for train, core in zip((x, y), cores, strict=True)
        )
        (xl, m, xr), (yl, _, yr) = cx.shape, cy.shape
        # Absorb first the core that leaves the smaller intermediate sum.
        swap = xl * yr * (yl + xr) < yl * xr * (xl + yr)
        if swap:
            cx, cy, environment = cy, cx, kernels.transpose(environment)
            xl, xr, yl, yr = yl, yr, xl, xr
        carried = kernels.matmul(
            kernels.transpose(environment), kernels.reshape(cx, shape=(xl, m * xr))
        )
        carried = kernels.reshape(carried, shape=(yl * m, xr))
        environment = kernels.matmul(
            kernels.transpose(carried), kernels.reshape(cy, shape=(yl * m, yr))
        )
        if swap:
            environment = kernels.transpose(environment)
    return kernels.reshape(environment, shape=())


def _retained_rank(values, budget):
    """The fewest leading singular values whose discarded squares fit the budget."""
    count = values.shape[0]
    later = kernels.triu(kernels.ones((count, count), dtype=canonical_dtype(values), like=values))
    # tail[j] sums the squares from j on. It does not increase with j.
    tail = kernels.matmul(later, kernels.mul(values, values))
    kept = kernels.sum(kernels.astype(kernels.gt(tail, budget), dtype="index"))
    try:
        return max(1, int(kept))
    except TypeError as error:
        raise TypeError(
            "tensor_train_round chooses ranks for rtol from concrete values; "
            "pass max_rank when the cores are traced"
        ) from error


def tensor_train_round(
    a: TensorTrain | Sum | Product, *, max_rank: int | None = None, rtol: float | None = None
) -> TensorTrain:
    """Explicit TT-SVD compression; never an equality rewrite.

    ``a`` is a tensor train, or a sum or product of trains with matching modes.
    A sum or product is first merged exactly: its ranks add or multiply at every
    bond, as in `tensor_train_add` and `tensor_train_matmul`.

    Right orthogonalization followed by left SVD truncation bounds the relative
    Frobenius error by ``rtol`` unless ``max_rank`` forces additional truncation.
    The sweeps hold the train to a shared power-of-two scale, so the tolerance is
    met for every train whose Frobenius norm is representable, whatever the scales
    of its cores. Tolerance-based ranks depend on values and require eager arrays;
    fixed ranks can be used under AD/JIT. Truncation clears promises about the
    original map.
    """
    import math
    from operator import index

    if _train_modes(a) is None:
        raise TypeError(
            "tensor_train_round expects a TensorTrain, "
            "or a sum or product of tensor trains with matching modes"
        )
    if max_rank is not None:
        max_rank = index(max_rank)
        if max_rank < 1:
            raise ValueError("max_rank must be positive")
    if rtol is not None and (not math.isfinite(rtol) or rtol < 0):
        raise ValueError("rtol must be finite and nonnegative")
    dtype = working_dtype(a.dtype)
    cores = list(_closure_cores(a, dtype))
    if 0 in a.shape:
        return TensorTrain(
            tuple(kernels.zeros((1, c.shape[1], c.shape[2], 1), dtype=dtype, like=c) for c in cores)
        )
    if len(cores) == 1:
        return TensorTrain(tuple(cores))
    # Each core, and each product of the sweep, is held near one. The binary
    # exponents add up to the scale of the whole train, which returns at the end.
    cores[-1], exponent = _scaled_core(cores[-1])
    for i in range(len(cores) - 1, 0, -1):
        left_rank, m, n, r = cores[i].shape
        matrix = kernels.reshape(cores[i], shape=(left_rank, m * n * r))
        q, upper = kernels.qr(kernels.conj(kernels.transpose(matrix)))
        rank = q.shape[1]
        cores[i] = kernels.reshape(kernels.conj(kernels.transpose(q)), shape=(rank, m, n, r))
        previous, power = _scaled_core(cores[i - 1])
        joined = kernels.matmul(
            kernels.reshape(previous, shape=(-1, left_rank)), kernels.conj(kernels.transpose(upper))
        )
        joined, shift = _scaled_core(joined)
        exponent = exponent + power + shift
        cores[i - 1] = kernels.reshape(joined, shape=(*previous.shape[:3], rank))
    budget = None
    if rtol is not None:
        # Behind right-orthogonal cores, the first core holds the norm of the
        # scaled train, and every later singular value is at most that norm.
        budget = kernels.sum(kernels.abs(cores[0]) ** 2) * (rtol**2 / (len(cores) - 1))
    for i in range(len(cores) - 1):
        left_rank, m, n, r = cores[i].shape
        u, s, vh = kernels.svd(kernels.reshape(cores[i], shape=(left_rank * m * n, r)))
        rank = min(s.shape[0], max_rank) if max_rank is not None else s.shape[0]
        if budget is not None:
            rank = min(rank, _retained_rank(s, budget))
        cores[i] = kernels.reshape(u[:, :rank], shape=(left_rank, m, n, rank))
        transfer = s[:rank, None] * vh[:rank]
        following = cores[i + 1]
        cores[i + 1] = kernels.reshape(
            kernels.matmul(transfer, kernels.reshape(following, shape=(r, -1))),
            shape=(rank, *following.shape[1:]),
        )
    cores[-1] = kernels.ldexp(cores[-1], exponent)
    return TensorTrain(tuple(cores))


rules = (
    trace_tensor_train,
    diagonal_tensor_train,
    combine_tensor_train_terms,
    multiply_tensor_train_terms,
    trace_tensor_train_product,
    trace_tensor_train_hadamard,
    through_tensor_train_closure,
    norm_tensor_train,
)

# Also register the leaf when this module is loaded after the package's initial registration.
register_kinds()
