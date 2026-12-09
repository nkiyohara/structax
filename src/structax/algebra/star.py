"""Contractions of side_matrices incident on a single common Frobenius spider."""

from dataclasses import dataclass
from functools import reduce
from math import prod
from operator import mul

from .. import kernels
from ..backends import canonical_dtype
from ..operators.expressions import column_norm_product


@dataclass(frozen=True)
class StarIncidence:
    """Incidence of a star. A boundary equal to the rank_wire passes rank coordinates directly."""

    rank_wire: int
    row_labels: tuple | None
    column_labels: tuple | None

    @classmethod
    def match(cls, ports, outputs, inputs):
        if not ports or any(len(p) != 2 or p[0] == p[1] for p in ports):
            return None
        for w in ports[0]:
            if any(w not in p for p in ports):
                continue
            ends = {p[1 - p.index(w)]: (i, p[0] == w) for i, p in enumerate(ports)}
            boundary = outputs + inputs
            if (
                len(ends) != len(ports)
                or len(set(boundary)) != len(boundary)
                or set(boundary) - {w} != set(ends)
                or (w in boundary and (w,) not in (outputs, inputs))
            ):
                continue

            def side(labels):
                return None if labels == (w,) else tuple(ends[v] for v in labels)

            return cls(w, side(outputs), side(inputs))
        return None

    def side_matrices(self, entries):
        def side(indices):
            if indices is None:
                return None
            return tuple(
                kernels.transpose(entries[i]) if transposed else entries[i]
                for i, transposed in indices
            )

        return side(self.row_labels), side(self.column_labels)


def apply_star(rows, cols, weights, rank, shape, x):
    if not rank or 0 in shape or 0 in x.shape[1:]:
        return kernels.zeros((shape[0], *x.shape[1:]), dtype=canonical_dtype(x), like=x)
    coords = contract_side(cols, x, rank, project=True)
    if weights is not None:
        coords = coords * (weights if x.ndim == 1 else weights[:, None])
    return contract_side(rows, coords, rank, project=False)


def star_norm_bound(rows, cols, weights, rank):
    factors = (rows or ()) + (cols or ())
    if not rank:
        return kernels.real(kernels.zeros((), like=factors[0], dtype=canonical_dtype(factors[0])))
    if weights is not None:
        factors += (weights[None, :],)
    norms = column_norm_product(factors)
    if rows is None or cols is None:
        return column_norm_product((norms,))
    return kernels.sum(norms)


def gram_matrix(nodes):
    """Gram of a columnwise tensor product, computed entirely in rank coordinates."""
    return reduce(mul, (kernels.matmul(kernels.conj(kernels.transpose(f)), f) for f in nodes))


def contract_side(factors, x, rank, *, project):
    """Project onto, or expand from, rank coordinates with the given mode factors."""
    if factors is None:
        return x
    if not factors:
        if project:
            return kernels.broadcast_to(x, shape=(rank, *x.shape[1:]))
        return kernels.reshape(kernels.sum(x, axis=0), shape=(1, *x.shape[1:]))
    if len(factors) == 1:
        (factor,) = factors
        return kernels.matmul(kernels.transpose(factor) if project else factor, x)
    # Project the largest mode first and expand it last. The intermediate rank
    # grid excludes that mode, and the final matmul emits only the output.
    dims = tuple(int(factor.shape[0]) for factor in factors)
    largest = max(range(len(dims)), key=dims.__getitem__)
    order = (largest, *(i for i in range(len(dims)) if i != largest))

    def permute(value, *, reverse=False):
        shape = tuple(dims[i] for i in order) if reverse else dims
        grid = kernels.reshape(value, shape=(*shape, *value.shape[1:]))
        source, destination = (0, largest) if reverse else (largest, 0)
        moved = kernels.moveaxis(grid, source=source, destination=destination)
        return kernels.reshape(moved, shape=value.shape)

    first, *tail = (factors[i] for i in order)
    width = prod(x.shape[1:])
    if project:
        grid = kernels.reshape(
            permute(x), shape=(dims[largest], prod(dims) // dims[largest] * width)
        )
        grid = kernels.matmul(kernels.transpose(first), grid)
        tail_sizes = tuple(dims[i] for i in order[1:])
        for i, (factor, n) in enumerate(zip(tail, tail_sizes, strict=True)):
            grid = kernels.reshape(grid, shape=(rank, n, prod(tail_sizes[i + 1 :]) * width))
            grid = kernels.sum(grid * kernels.transpose(factor)[:, :, None], axis=1)
        return kernels.reshape(grid, shape=(rank, *x.shape[1:]))

    grid = kernels.reshape(x, shape=(rank, width))
    for factor in reversed(tail):
        grid = kernels.transpose(factor)[:, :, None] * grid[:, None, :]
        grid = kernels.reshape(grid, shape=(rank, prod(grid.shape[1:])))
    output = kernels.reshape(kernels.matmul(first, grid), shape=(prod(dims), *x.shape[1:]))
    return permute(output, reverse=True)


def star_matrix(rows, cols, weights, rank):
    """Form an explicitly requested matrix from the two columnwise products."""
    like = ((rows or ()) + (cols or ()))[0]

    def columns(factors):
        if not factors:
            return kernels.ones((1, rank), dtype=canonical_dtype(like), like=like)
        grid = factors[0]
        for f in factors[1:]:
            grid = kernels.reshape(
                grid[:, None, :] * f[None, :, :], shape=(grid.shape[0] * f.shape[0], rank)
            )
        return grid

    if rows is None:
        right = columns(cols)
        return kernels.transpose(right if weights is None else right * weights)
    left = columns(rows)
    if weights is not None:
        left = left * weights
    if cols is None:
        return left
    return kernels.matmul(left, kernels.transpose(columns(cols)))


def sequential_normal(rank, row_sizes):
    """Two actions can be cheaper than a rank-square Gram on a tall rowwise product."""
    return rank * sum(row_sizes) > 2 * prod(row_sizes)


def apply_gram(rows, cols, weights, rank, shape):
    """Build the rank-space normal action, sharing its row-side Gram across right-hand sides."""
    if not rank or 0 in shape:
        return lambda x: kernels.zeros(x.shape, dtype=canonical_dtype(x), like=x)
    if cols is None and rows and sequential_normal(rank, [f.shape[0] for f in rows]):
        adjoints = tuple(kernels.conj(f) for f in rows)
        conjugate = None if weights is None else kernels.conj(weights)

        def apply_pair(x):
            image = apply_star(rows, None, weights, rank, shape, x)
            return apply_star(None, adjoints, conjugate, rank, shape[::-1], image)

        return apply_pair
    core = gram_matrix(rows) if rows else None
    conjugates = None if cols is None else tuple(kernels.conj(f) for f in cols)

    def apply(x):
        projected = contract_side(cols, x, rank, project=True)
        w = weights if weights is None or x.ndim == 1 else weights[:, None]
        if w is not None:
            projected = projected * w
        if core is not None:
            projected = kernels.matmul(core, projected)
        elif rows == ():
            projected = kernels.broadcast_to(kernels.sum(projected, axis=0), shape=projected.shape)
        if w is not None:
            projected = projected * kernels.conj(w)
        return contract_side(conjugates, projected, rank, project=False)

    return apply
