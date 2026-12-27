"""Composite linear maps and derived quantities."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from functools import reduce
from math import frexp, prod
from math import sqrt as scalar_sqrt
from numbers import Real
from operator import add, mul
from typing import ClassVar, Literal

import numpy as np

from .. import kernels
from ..backends import array_dtype, canonical_dtype, working_dtype
from ..errors import Unsupported
from ..fields import (
    LiteralFields,
    PyTreeNode,
    array_leaves,
    map_leaves,
    static,
)
from ..properties import Property
from .base import Operator, Orientation, bounded, same
from .helpers import (
    Array,
    _combine_bounds,
    _conjugate,
    _euclidean_bound,
    _inexact_kind,
    _Slice,
    _square,
    _weight,
    in_orientation,
    orientations,
    promote_dtypes,
    spectral_rank,
    stored_matrix_lower_bound,
    transposed_properties,
    weight_dtype,
)
from .leaves import Dense, Diagonal, Identity, Zero
from .positive_scalars import PositiveScalar, checked_positive
from .traversal import NormBounds


def _binary_parts(value):
    """A mantissa and binary exponent for real or complex entries."""
    if hasattr(value, "dtype") and array_dtype(value).kind == "c":
        _, exponent = kernels.frexp(kernels.component_abs(value))
        return kernels.ldexp(value, -exponent), exponent
    return kernels.frexp(value)


def _product_parts(values, *, exponent=0, divisor=None):
    """Multiply broadcastable factors, keeping the final binary scale separate."""
    values = iter(values)
    fraction, power = _binary_parts(next(values))
    exponent = exponent + power
    for value in values:
        part, power = _binary_parts(value)
        fraction, shift = _binary_parts(fraction * part)
        exponent = exponent + power + shift
    if divisor is not None:
        part, power = _binary_parts(divisor)
        fraction, shift = _binary_parts(fraction / part)
        exponent = exponent - power + shift
    return fraction, exponent


def _norm_endpoint(fraction, exponent, *, lower):
    """Rescale a nonnegative norm product in the direction of its bound."""
    info = np.finfo(array_dtype(fraction))
    # Zero factors annihilate the product even if the other exponents are
    # huge. Preserve nonfinite inputs so they cannot certify a solve.
    positive = kernels.logical_and(kernels.isfinite(fraction), kernels.gt(fraction, 0))
    exponent = kernels.where(positive, exponent, 0)
    if lower:
        # Below the normal range round down to a power of two or zero.
        fraction = kernels.where(kernels.le(exponent, info.minexp), 0.5, fraction)
    # A normalized fraction is in [1/2, 1). At larger exponents the
    # largest finite number is a lower bound, but only +∞ is an upper bound.
    overflow = kernels.gt(exponent, info.maxexp)
    value = kernels.ldexp(fraction, kernels.where(overflow, 0, exponent))
    return kernels.where(overflow, float(info.max) if lower else float("inf"), value)


def column_norm_product(columns, *, divisor=None, exponent=0):
    """Product of column lengths, scaled by 2**exponent, with a shared final rescaling."""
    lengths = []
    for array in columns:
        magnitude = kernels.component_abs(array)
        largest = (kernels.max if int(array.shape[0]) else kernels.sum)(magnitude, axis=0)
        _, power = kernels.frexp(largest)
        unit = kernels.ldexp(array, -power)
        # A long sum of unit-sized squares can exceed half precision's range.
        widen = canonical_dtype(unit) == np.float16
        squares = kernels.sum_squares(kernels.astype(unit, dtype=np.float32) if widen else unit)
        zero = kernels.eq(squares, 0)
        # The zero column contributes zero with a finite zero subgradient.
        length = kernels.where(zero, 0, kernels.sqrt(kernels.where(zero, 1, squares)))
        if widen:
            length, shift = kernels.frexp(length)
            length = kernels.astype(length, dtype=np.float16)
            power = power + shift
        lengths.append(length)
        exponent = exponent + power
    return _norm_endpoint(*_product_parts(lengths, exponent=exponent, divisor=divisor), lower=False)


def product_bound(bounds, *, lower=False, scale=1):
    """Combine norm endpoints and a nonnegative scalar before rescaling once."""
    if len(bounds) == 1 and scale == 1:
        return bounds[0]
    # Static multiplicities must become IR constants before binary decomposition.
    dtype = next((canonical_dtype(b) for b in bounds if hasattr(b, "dtype")), "real")
    factors = [
        kernels.constant(value=float(b), dtype=getattr(b, "dtype", dtype)) if np.isscalar(b) else b
        for b in bounds
    ]
    exponent = 0
    if scale != 1:
        mantissa, exponent = frexp(scale)
        factors.append(kernels.constant(factors[0], value=mantissa, dtype=dtype))
    return _norm_endpoint(*_product_parts(factors, exponent=exponent), lower=lower)


def _combined_norm_bounds(parts, dtype, lower, upper):
    bounds = tuple(part.norm_bounds() for part in parts)
    lows = tuple(b.lower for b in bounds)
    highs = tuple(b.upper for b in bounds)
    # Implicit zero and identity blocks use the backend's default real type.
    # Use coefficient precision before checking the product's exponent.
    # A product that fits the default type may overflow on a final cast.
    if isinstance(dtype, np.dtype) and dtype.kind in "fc":
        target = real_dtype(dtype)
        lows = tuple(
            kernels.astype(x, dtype=target)
            if hasattr(x, "dtype") and canonical_dtype(x) != target
            else x
            for x in lows
        )
    low = None if any(x is None for x in lows) else lower(lows)
    return NormBounds(low, None if any(x is None for x in highs) else upper(highs))


def _max_bound(bounds):
    return reduce(kernels.maximum, bounds)


@dataclass(frozen=True, repr=False, eq=False)
class Sum(Operator):
    """`weights[0] * terms[0] + weights[1] * terms[1] + …`."""

    weights: tuple[Array, ...]
    terms: tuple[Operator, ...]

    def __post_init__(self):
        _promote_identities(self, "terms")

    @property
    def shape(self):
        return self.terms[0].shape

    @property
    def dtype(self):
        return promote_dtypes(
            *(a.dtype for a in self.terms),
            *(weight_dtype(w) for w in self.weights),
        )

    def norm_bounds(self):
        """Bound a shifted Gram from its entries, or a sum by the triangle inequality.

        Coercivity constants of the Hermitian parts add
        (`Structax.ErrorBounds.Stability.add_coercive`). The form of a Gram is a squared
        length (`Structax.ErrorBounds.Stability.gram_form`), so D + U Uᴴ keeps the
        constant of D (`Structax.ErrorBounds.Stability.lowrank_coercive`) and its norm is
        at most ‖D‖ + ‖U‖² (`Structax.ErrorBounds.Stability.lowrank_norm_le`). The singular
        values of an indefinite D do not survive this update
        (`Structax.ErrorBounds.Stability.lowrank_stable_alone`). For A ⊗ I + I ⊗ B the
        constants add (`Structax.ErrorBounds.Stability.kron_sum_coercive`), as do the
        upper norm bounds (`Structax.ErrorBounds.Stability.kron_sum_norm_le`).
        """
        # For I + Xᴴ D X a diagonal entry can be read without forming the Gram.
        if len(self.terms) == 2 and all(type(w) is int and w == 1 for w in self.weights):
            for unit, update in (self.terms, self.terms[::-1]):
                if (
                    not isinstance(unit, Identity)
                    or not isinstance(update, Product)
                    or len(update.factors) != 3
                ):
                    continue
                left, middle, right = update.factors
                if (
                    isinstance(right, Dense)
                    and isinstance(middle, Diagonal)
                    and same(left, right.H)
                    and int(right.shape[1])
                ):
                    entries = right.in_orientation(right.matrix)
                    diagonal = middle.checked_values()
                    if middle.orientation in ("adjoint", "conjugate"):
                        diagonal = kernels.conj(diagonal)
                    terms = kernels.conj(entries) * diagonal[:, None] * entries
                    lower = kernels.max(kernels.abs(1 + kernels.sum(terms, axis=0)))
                    if int(right.shape[0]) and array_dtype(entries).kind in "fc":
                        # If Re D ≥ 0, the Hermitian part dominates each
                        # I + Re(dᵢ) xᵢᴴ xᵢ. Its largest Rayleigh quotient
                        # bounds the original spectral norm from below.
                        rows = kernels.max(kernels.real(kernels.sum(terms, axis=1)))
                        positive = kernels.all(kernels.real(diagonal) >= 0)
                        lower = kernels.maximum(lower, kernels.where(positive, 1 + rows, 0))
                    return NormBounds(lower, self.norm_bound())
            # Reverse triangle inequality for a diagonal shift. Both
            # endpoints must be on the correct side of their own norms.
            for shift, update in (self.terms, self.terms[::-1]):
                if not isinstance(shift, Diagonal):
                    continue
                bounds = update.norm_bounds()
                if bounds.lower is not None:
                    size = shift.norm_bound()
                    lower = kernels.maximum(bounds.lower - size, 0)
                    # Either summand may dominate, including in a highly
                    # anisotropic prior added to a thin Gram.
                    if bounds.upper is not None:
                        lower = kernels.maximum(lower, size - bounds.upper)
                    return NormBounds(lower, self.norm_bound())
        return super().norm_bounds()

    def norm_bound(self):
        return _combine_bounds(
            self.terms,
            lambda bounds: sum(
                (
                    checked_positive(weight)
                    if isinstance(weight, PositiveScalar)
                    else kernels.abs(weight)
                    if hasattr(weight, "dtype")
                    else abs(weight)
                )
                * bound
                for weight, bound in zip(self.weights, bounds, strict=True)
            ),
        )

    def _apply_parts(self, vector, action):
        return reduce(
            add,
            (
                _weight(w, action(term, vector))
                for w, term in zip(self.weights, self.terms, strict=True)
            ),
        )

    def _transform(self, adjoint):
        weights = tuple(_conjugate(w) for w in self.weights) if adjoint else self.weights
        return Sum(
            weights,
            tuple(part.H if adjoint else part.T for part in self.terms),
            properties=transposed_properties(self.properties),
        )

    @property
    def weighted_terms(self):
        return self.weights, self.terms

    def labelled_parts(self):
        return "term", self.terms


@dataclass(frozen=True, repr=False, eq=False)
class Product(Operator):
    """`factors[0] @ factors[1] @ …`."""

    _serializable: ClassVar[bool] = True

    # A Gram product stores U once across the plain and adjoint views.
    _preserve_sharing: ClassVar[bool] = True

    factors: tuple[Operator, ...]

    def __post_init__(self):
        _promote_identities(self, "factors")

    @property
    def shape(self):
        return (self.factors[0].shape[0], self.factors[-1].shape[1])

    @property
    def dtype(self):
        return promote_dtypes(*(part.dtype for part in self.factors))

    def norm_bounds(self):
        """Bound a Gram from its factor. Other products have only an upper endpoint here.

        A lower bound on ‖B‖ carries over to A B only with the smallest singular value of A
        (`Structax.ErrorBounds.Stability.comp_norm_ge`). Lower bounds on the smallest
        singular values multiply (`Structax.ErrorBounds.Stability.comp_stable`).
        """
        # For U Uᴴ, test U and Uᴴ on coordinate vectors and U on the
        # normalized all-ones vector. Each squared length bounds ‖U‖₂²
        # from below, without forming either Gram matrix.
        if len(self.factors) == 2:
            left, right = self.factors
            entries = left.stored_matrix
            if (
                entries is not None
                and array_dtype(entries).kind in "fc"
                and all(map(int, left.shape))
                and same(left, right.H)
            ):
                u = left.in_orientation(entries)
                squared = kernels.sum_squares(u)
                columns = kernels.max(squared)
                rows = kernels.max(kernels.sum_squares(kernels.transpose(u)))
                probe = kernels.sum(u, axis=1) / scalar_sqrt(int(left.shape[1]))
                lower = kernels.maximum(kernels.maximum(rows, columns), kernels.sum_squares(probe))
                # The trace bounds the largest eigenvalue from above.
                return NormBounds(lower, kernels.sum(squared))
        return super().norm_bounds()

    def norm_bound(self):
        groups = self._action_groups()
        bounds = []
        for group in groups:
            if len(group) == 1:
                bounds.append(group[0].norm_bound())
            else:
                left, grid, right = group
                # Each selection has at most as many copies of an index as it has picks.
                bound = grid.norm_bound()
                picks = int(left.shape[0]) * int(right.shape[1])
                bounds.extend((scalar_sqrt(picks), bound))
        return None if any(bound is None for bound in bounds) else product_bound(bounds)

    def _apply_parts(self, x, action):
        for group in reversed(tuple(self._action_groups())):
            if len(group) == 1:
                x = action(group[0], x)
            else:
                left, grid, right = group
                x = grid.apply_selected(left, right, x, action)
        return x

    def _action_groups(self):
        factors = self.factors
        start = 0
        for i in selected_kronecker_positions(factors):
            if i >= start:
                yield from ((part,) for part in factors[start:i])
                yield factors[i : i + 3]
                start = i + 3
        yield from ((part,) for part in factors[start:])

    def _transform(self, adjoint):
        factors = tuple(part.H if adjoint else part.T for part in reversed(self.factors))
        return Product(factors, properties=transposed_properties(self.properties))

    @property
    def composition(self):
        return self.factors

    def canonical(self):
        return self._syntax.product(self.factors)

    def labelled_parts(self):
        return "factor", self.factors


@dataclass(frozen=True, repr=False, eq=False)
class Kronecker(Operator):
    """`factors[0] ⊗ factors[1] ⊗ …`, acting on row-major flattened arrays."""

    factors: tuple[Operator, ...]

    def __post_init__(self):
        _promote_identities(self, "factors")

    @property
    def shape(self):
        return tuple(prod(factor.shape[axis] for factor in self.factors) for axis in (0, 1))

    @property
    def dtype(self):
        return promote_dtypes(*(part.dtype for part in self.factors))

    def norm_bounds(self):
        """Norms multiply, since the singular values are the pairwise products.

        `Structax.ErrorBounds.Stability.kron_norm` proves it for the 2-norm, and
        `Structax.ErrorBounds.Stability.kron_stable` for the smallest singular values.
        Coercivity constants multiply for Hermitian factors
        (`Structax.ErrorBounds.Stability.kron_coercive`) and not in general
        (`Structax.ErrorBounds.Stability.kron_coercive_alone`).
        """
        return _combined_norm_bounds(
            self.factors,
            self.dtype,
            lambda bounds: product_bound(bounds, lower=True),
            product_bound,
        )

    def norm_bound(self):
        return _combine_bounds(self.factors, product_bound)

    def matvec(self, x):
        if not all(isinstance(p, Diagonal) for p in self.factors):
            return super().matvec(x)
        dtype = promote_dtypes(self.dtype, canonical_dtype(x))
        if dtype.kind not in "fc":
            return super().matvec(x)
        # Diagonal axes multiply independently at each grid point. Balance the
        # factors with the RHS so a finite residual action stays representable.
        dims = tuple(p.shape[0] for p in self.factors)
        grid = kernels.reshape(kernels.astype(x, dtype=dtype), shape=(*dims, *x.shape[1:]))
        entries = []
        for axis, part in enumerate(self.factors):
            values = kernels.astype(part.checked_values(), dtype=dtype)
            if part.orientation in ("adjoint", "conjugate"):
                values = kernels.conj(values)
            shape = [1] * grid.ndim
            shape[axis] = dims[axis]
            entries.append(kernels.reshape(values, shape=tuple(shape)))
        return kernels.reshape(kernels.ldexp(*_product_parts((grid, *entries))), shape=x.shape)

    def _apply_parts(self, vector, action):
        """The operator applied to `vector`, given `action(part, x)` for applying one part:
        the one place that says how the whole acts through its parts."""
        widths = tuple(part.shape[1] for part in self.factors)
        grid = kernels.reshape(vector, shape=(*widths, *vector.shape[1:]))
        # Actions on distinct axes commute. Apply zero maps first so they
        # cannot discard a later factor's nonfinite value or failed guard.
        axes = range(len(self.factors))
        for axis in sorted(axes, key=lambda i: not self.factors[i].zero_map):
            grid = self.apply_axis(axis, grid, action)
        return kernels.reshape(grid, shape=(self.shape[0], *vector.shape[1:]))

    def apply_axis(self, axis, grid, action):
        """Apply one Kronecker factor along its axis of an unfolded right-hand side."""
        part = self.factors[axis]
        leading = kernels.moveaxis(grid, source=axis, destination=0)
        rest = leading.shape[1:]
        columns = kernels.reshape(leading, shape=(part.shape[1], prod(rest)))
        applied = kernels.reshape(action(part, columns), shape=(part.shape[0], *rest))
        return kernels.moveaxis(applied, source=0, destination=axis)

    def apply_selected(self, left, right, vector, action):
        """Apply selected rows of this grid to a vector on its selected columns."""
        rows, columns = left.checked_indices(), right.checked_indices()
        dtype = promote_dtypes(self.dtype, canonical_dtype(vector))
        count = rows.shape[0]
        if not int(count) or not int(columns.shape[0]):
            shape = (count, *vector.shape[1:])
            zero = kernels.zeros(shape, dtype=dtype, like=vector)
            return (
                zero
                + kernels.zeros((), dtype=dtype, like=rows)
                + kernels.zeros((), dtype=dtype, like=columns)
            )

        row_coordinates = kernels.grid_coordinates(rows, (part.shape[0] for part in self.factors))
        col_coordinates = kernels.grid_coordinates(
            columns, (part.shape[1] for part in self.factors)
        )

        def apply_row(*coords):
            return kernels.matmul(self.selected_row(coords, col_coordinates, dtype, action), vector)

        return kernels.map(apply_row, row_coordinates, count=count)

    def selected_row(self, row, columns, dtype, action):
        """The entries of one row at the given columns, indexed by grid coordinates."""
        entries = (
            _selected_axis_row(part, i, j, dtype, action)
            for part, i, j in zip(self.factors, row, columns, strict=True)
        )
        return reduce(mul, entries)

    def _transform(self, adjoint):
        return Kronecker(
            tuple(p.H if adjoint else p.T for p in self.factors),
            properties=transposed_properties(self.properties),
        )

    def canonical(self):
        return self._syntax.kronecker(*self.factors)

    def labelled_parts(self):
        return "factor", self.factors


def selected_kronecker_positions(factors):
    """Start positions of a row selection, a Kronecker product, and a column selection."""
    for i, (left, middle, right) in enumerate(zip(factors, factors[1:], factors[2:])):
        if (
            left.axis_support is not None
            and left.orientation in ("plain", "conjugate")
            and isinstance(middle, Kronecker)
            and right.axis_support is not None
            and right.orientation in ("adjoint", "transpose")
        ):
            yield i


def _selected_axis_row(part, row, columns, dtype, action):
    if isinstance(part, Identity):
        return kernels.astype(kernels.eq(row, columns), dtype=dtype)
    if isinstance(part, Diagonal):
        value = kernels.gather(part.values, row)
        if part.orientation in ("adjoint", "conjugate"):
            value = kernels.conj(value)
        return kernels.where(kernels.eq(row, columns), value, 0)
    if isinstance(part, Dense):
        matrix = part.matrix
        if part.orientation in ("transpose", "adjoint"):
            matrix = kernels.transpose(matrix)
        entries = kernels.gather(kernels.gather(matrix, row), columns)
        return kernels.conj(entries) if part.orientation in ("conjugate", "adjoint") else entries
    unit = kernels.one_hot(row, n=part.shape[0], dtype=dtype)
    return kernels.conj(kernels.gather(action(part.H, unit), columns))


def split_block_inputs(blocks, vector):
    """Split a right-hand side at the column boundaries of a row of blocks."""
    return kernels.split(vector, sizes=tuple(block.shape[1] for block in blocks))


@dataclass(frozen=True, repr=False, eq=False)
class BlockDiagonal(Operator):
    """The direct sum `blocks[0] ⊕ blocks[1] ⊕ …`."""

    blocks: tuple[Operator, ...]

    def __post_init__(self):
        _promote_identities(self, "blocks")

    @property
    def shape(self):
        return tuple(sum(part.shape[axis] for part in self.blocks) for axis in (0, 1))

    @property
    def dtype(self):
        return promote_dtypes(*(part.dtype for part in self.blocks))

    def norm_bounds(self):
        """The largest endpoint of the blocks, on each side.

        A bound for all blocks bounds the whole
        (`Structax.ErrorBounds.Stability.block_norm_le`), which attains the norm of each
        block (`Structax.ErrorBounds.Stability.block_norm_ge`).
        `Structax.ErrorBounds.Composition.block_enclosure` combines the two. The smallest
        singular value and the smallest coercivity constant of the blocks also hold for the
        whole (`Structax.ErrorBounds.Stability.block_stable` and `block_coercive`).
        """
        return _combined_norm_bounds(self.blocks, self.dtype, _max_bound, _max_bound)

    def norm_bound(self):
        return _combine_bounds(self.blocks, _max_bound)

    variation_from_operands: ClassVar[bool] = True

    def action_variation(self, x, *, apply_operand, vary_operand, storage_tangent):
        return self._apply_parts(x, vary_operand, storage_tangent)

    def _apply_parts(self, vector, action, *aligned):
        """Apply each block to its input slice, optionally alongside matching blocks."""
        pieces = split_block_inputs(self.blocks, vector)
        blocks = zip(self.blocks, *(op.blocks for op in aligned), strict=True)
        return kernels.concatenate(
            tuple(action(*parts, x) for parts, x in zip(blocks, pieces, strict=True))
        )

    def _transform(self, adjoint):
        return BlockDiagonal(
            tuple(p.H if adjoint else p.T for p in self.blocks),
            properties=transposed_properties(self.properties),
        )

    def canonical(self):
        return self._syntax.direct_sum(*self.blocks)

    def labelled_parts(self):
        return "block", self.blocks


@dataclass(frozen=True, repr=False, eq=False)
class Block(Operator):
    """A block matrix given by rows of blocks. `None` is a zero block."""

    # Promised log determinants need the original grid to check pivot cancellation.
    preserve_logdet_operand: ClassVar[bool] = True
    rows: tuple[tuple[Operator | None, ...], ...]

    @property
    def shape(self):
        return sum(row[0].shape[0] for row in self.rows), sum(p.shape[1] for p in self.rows[0])

    @property
    def dtype(self):
        return promote_dtypes(*(part.dtype for row in self.rows for part in row))

    def norm_bounds(self):
        # Restrict the input to one column block and project onto one row block.
        parts = (part for row in self.rows for part in row)
        return _combined_norm_bounds(parts, self.dtype, _max_bound, _euclidean_bound)

    def norm_bound(self):
        return _combine_bounds((part for row in self.rows for part in row), _euclidean_bound)

    variation_from_operands: ClassVar[bool] = True

    def action_variation(self, x, *, apply_operand, vary_operand, storage_tangent):
        return self._apply_parts(x, vary_operand, storage_tangent)

    def _apply_parts(self, vector, action, *aligned):
        """Sum the block actions in each row, optionally alongside matching blocks."""
        pieces = split_block_inputs(self.rows[0], vector)
        rows = zip(self.rows, *(op.rows for op in aligned), strict=True)
        return kernels.concatenate(
            tuple(
                reduce(add, (action(*parts, x) for *parts, x in zip(*row, pieces, strict=True)))
                for row in rows
            )
        )

    def _transform(self, adjoint):
        return Block(
            tuple(
                tuple(p.H if adjoint else p.T for p in column)
                for column in zip(*self.rows, strict=True)
            ),
            properties=transposed_properties(self.properties),
        )


@dataclass(frozen=True, repr=False, eq=False)
class MappedDirectSum(Operator):
    """The direct sum of `num_blocks` operators of one structure: `block` is built on
    arrays that carry a leading axis of length `num_blocks`, and slice i of every array gives
    the i-th block. Queries on it run once per block, as a map, so a batch of small
    systems costs `num_blocks` times one of them and holds one at a time. `orientation` is
    applied to each block when it is rebuilt, so taking .T or .H of a stack touches no array."""

    block: Operator
    num_blocks: int = static()
    orientation: Orientation = static(default="plain")

    @property
    def shape(self):
        return tuple(self.num_blocks * n for n in self.bind_block().shape)

    @property
    def dtype(self):
        return self.bind_block().dtype

    def arrays(self) -> tuple[Array, ...]:
        """The arrays of the blocks, each with the leading axis, in field order without repeats."""
        return array_leaves(self.block)

    def bind_block(self, arrays: tuple[Array, ...] | None = None) -> Operator:
        """The block rebuilt on one slice of each of its arrays. Without arrays, only
        the block's shapes and dtypes are available."""
        inputs = self.arrays()
        slices = (
            tuple(_Slice(a.shape[1:], canonical_dtype(a)) for a in inputs)
            if arrays is None
            else arrays
        )
        replacements = dict(zip(map(id, inputs), slices, strict=True))
        block = map_leaves(self.block, lambda _, a: replacements[id(a)])
        block = in_orientation(block, self.orientation)
        if arrays is not None and isinstance(block, Inverse) and not block.properties:
            return self._syntax.inverse(block.operand)
        return block

    def norm_bounds(self):
        # Each stacked entry occurs once in the direct sum.
        entries = self.block.stored_matrix
        if entries is None:
            return super().norm_bounds()
        return NormBounds(stored_matrix_lower_bound(entries, self.shape), self.norm_bound())

    def norm_bound(self):
        if not bounded(self.block):
            return None
        arrays = self.arrays()
        if not arrays:
            return self.bind_block(()).norm_bound()
        return kernels.max(
            kernels.map(lambda *xs: self.bind_block(xs).norm_bound(), arrays, count=self.num_blocks)
        )

    def _apply_parts(self, vector, action):
        """The operator applied to `vector`, given `action(part, x)` for applying one part:
        the one place that says how the whole acts through its parts."""
        rows, columns = self.bind_block().shape
        rhs = kernels.reshape(vector, shape=(self.num_blocks, columns, *vector.shape[1:]))

        def apply_block(*parts):
            return action(self.bind_block(parts[:-1]), parts[-1])

        result = kernels.map(apply_block, (*self.arrays(), rhs), count=self.num_blocks)
        return kernels.reshape(result, shape=(self.num_blocks * rows, *vector.shape[1:]))

    def _transform(self, adjoint):
        return replace(
            self,
            orientation=orientations[adjoint][self.orientation],
            properties=transposed_properties(self.properties),
        )

    @property
    def mapped_blocks(self):
        return self

    def with_block(self, block):
        return MappedDirectSum(block, self.num_blocks)


@dataclass(frozen=True, eq=False)
class MatrixFunction(LiteralFields):
    """A function of a matrix, one of a fixed named set, so that plans can be cached and
    every backend and derivative rule knows it.

    `name` is "sqrtm", "expm", "logm" or "fractional_matrix_power". For a power,
    `exponent` is its exponent. `domain` is
    where the scalar function is defined on the eigenvalues; an eigenvalue outside it
    makes the answer `VIOLATED`.
    """

    name: Literal["sqrtm", "expm", "logm", "fractional_matrix_power"]
    exponent: float | None = None

    def __post_init__(self):
        if self.name not in ("sqrtm", "expm", "logm", "fractional_matrix_power"):
            raise ValueError(f"unknown matrix function {self.name!r}")
        if self.name == "fractional_matrix_power":
            if not isinstance(self.exponent, Real) or not np.isfinite(self.exponent):
                raise ValueError("power needs a finite real exponent")
        elif self.exponent is not None:
            raise ValueError("only power takes an exponent")

    @property
    def domain(self) -> Literal["complex", "nonnegative", "positive"]:
        """Where the scalar function is defined on the eigenvalues: all of ℂ for exp and for
        integer powers, except zero for a negative one; [0, ∞) for sqrt and for positive
        non-integer powers; (0, ∞) for log and for negative non-integer powers."""
        if self.name == "sqrtm":
            return "nonnegative"
        if self.name == "logm":
            return "positive"
        if self.name == "expm" or float(self.exponent).is_integer():
            return "complex"
        return "positive" if self.exponent < 0 else "nonnegative"

    def __call__(self, a: Operator) -> Operator:
        """`f(a)`."""
        if not _square(a):
            raise ValueError("a matrix function needs a square operator")
        return AppliedFunction(a, self)

    def scalar(self, values):
        """The scalar function evaluated on the eigenvalues."""
        if self.name == "fractional_matrix_power":
            return kernels.power(values, exponent=self.exponent)
        return {"sqrtm": kernels.sqrt, "logm": kernels.log, "expm": kernels.exp}[self.name](values)

    def slope(self, values):
        """The derivative of the scalar function on the eigenvalues, for divided
        differences between equal ones."""
        if self.name == "expm":
            return self.scalar(values)
        if self.name == "sqrtm":
            return 0.5 / kernels.sqrt(values)
        if self.name == "logm":
            return 1 / values
        if self.exponent == 0:
            return kernels.zeros(values.shape, dtype=values.dtype)
        return self.exponent * kernels.power(values, exponent=self.exponent - 1)


@dataclass(frozen=True, repr=False, eq=False)
class AppliedFunction(Operator):
    """`function(operand)` for a scalar matrix function. It has no direct action:
    applying it is a query, answered through an eigenbasis or Schur form."""

    operand: Operator
    function: MatrixFunction = static()

    bounded: ClassVar[bool] = False

    @property
    def shape(self):
        return self.operand.shape

    @property
    def dtype(self):
        return _inexact_kind(self.operand.dtype)

    def _transform(self, adjoint):
        return replace(
            self,
            operand=self.operand.H if adjoint else self.operand.T,
            properties=transposed_properties(self.properties),
        )

    variation_basis = "spectral"


@dataclass(frozen=True, eq=False)
class FixedExpression(PyTreeNode):
    """A fixed defining expression together with any saved ``Factored`` nodes.

    This is derivative data, not an interchangeable operator representation.
    Array traversal still binds its leaves, but operator substitution stops at
    this container: replacing a defining expression by an equal matrix loses
    the curve whose variation is being composed. Saved factors remain paired
    with their originals until an ordinary action asks the planner to use them.
    """

    expression: Operator


@dataclass(frozen=True, repr=False, eq=False)
class ActionVariation(Operator):
    """A generator's first variation used as a compact action in a contraction."""

    fixed: FixedExpression
    varied: Operator

    bounded = False

    @property
    def shape(self):
        return self.varied.shape

    @property
    def dtype(self):
        return self.varied.dtype

    def _transform(self, adjoint):
        fixed, varied = self.fixed.expression, self.varied
        fixed, varied = (fixed.H, varied.H) if adjoint else (fixed.T, varied.T)
        return ActionVariation(FixedExpression(fixed), varied)


@dataclass(frozen=True, repr=False, eq=False)
class FunctionVariation(Operator):
    """Internal first variation of a matrix function with its primal forms held.

    ``varied`` contains the original input slots. Its first variation is composed
    recursively before applying the Fréchet map of the fixed function. This linear
    surrogate is consumed by the derivative program, not by a new factorization.
    """

    fixed: FixedExpression
    varied: AppliedFunction

    bounded = False

    @property
    def shape(self):
        return self.fixed.expression.shape

    @property
    def dtype(self):
        return self.fixed.expression.dtype

    def _transform(self, adjoint):
        return FunctionVariation(
            FixedExpression(self.fixed.expression.H if adjoint else self.fixed.expression.T),
            self.varied.H if adjoint else self.varied.T,
        )


@dataclass(frozen=True, repr=False, eq=False)
class Inverse(Operator):
    """`operand⁻¹`, as a map. It has no `matvec`: applying it is a query to plan."""

    bounded = False

    requires_domain_check: ClassVar[bool] = True
    operand: Operator

    @property
    def shape(self):
        return self.operand.shape[::-1]

    @property
    def dtype(self):
        return _inexact_kind(self.operand.dtype)

    def _transform(self, adjoint):
        return Inverse(
            self.operand.H if adjoint else self.operand.T,
            properties=transposed_properties(self.properties),
        )

    @property
    def inverse_source(self):
        return self.operand

    def canonical(self):
        return self._syntax.inverse(self.operand)


@dataclass(frozen=True, repr=False, eq=False)
class Pseudoinverse(Operator):
    """The Moore–Penrose pseudoinverse, applied by a minimum-norm least-squares query."""

    requires_domain_check: ClassVar[bool] = True
    operand: Operator
    rtol: float | None = static(default=None)
    rank: int | None = static(default=None)

    bounded = False

    def __post_init__(self):
        object.__setattr__(self, "rank", spectral_rank(self.operand, self.rtol, self.rank))

    @property
    def shape(self):
        return self.operand.shape[::-1]

    @property
    def dtype(self):
        return _inexact_kind(self.operand.dtype) or "real"

    def _transform(self, adjoint):
        return replace(
            self,
            operand=self.operand.H if adjoint else self.operand.T,
            properties=transposed_properties(self.properties),
        )

    variation_basis = "singular"

    def canonical(self):
        return self._syntax.pseudoinverse(self.operand, rtol=self.rtol, rank=self.rank)


@dataclass(frozen=True, repr=False, eq=False)
class NullSpace(Operator):
    """The orthogonal projector onto the kernel of its operand."""

    requires_domain_check: ClassVar[bool] = True
    operand: Operator
    rtol: float | None = static(default=None)
    rank: int | None = static(default=None)

    _bound_fields = ()

    @property
    def shape(self):
        n = self.operand.shape[1]
        return n, n

    @property
    def dtype(self):
        return _inexact_kind(self.operand.dtype) or "real"

    def norm_bound(self):
        return kernels.constant(value=1, dtype="real")

    def _transform(self, adjoint):
        if adjoint:
            return self
        return replace(
            self, operand=self.operand.T.H, properties=transposed_properties(self.properties)
        )

    variation_basis = "singular"


@dataclass(frozen=True, repr=False, eq=False)
class SpectralProjector(Operator):
    """The orthogonal projector onto selected eigenspaces of a Hermitian operand.

    `interval` selects the eigenvalues in [lower, upper). Otherwise `rank` and
    `which` select a number of eigenvalues from one end of the spectrum. The
    operator depends on the selected eigenspaces, never on a basis of them.
    """

    operand: Operator
    interval: tuple[float, float] | None = static(default=None)
    rank: int | None = static(default=None)
    which: str = static(default="largest")

    _bound_fields = ()
    variation_basis = "spectral"

    @property
    def shape(self):
        return self.operand.shape

    @property
    def dtype(self):
        return _inexact_kind(self.operand.dtype) or "real"

    def norm_bound(self):
        return kernels.constant(value=1, dtype="real")

    def _transform(self, adjoint):
        return replace(
            self,
            operand=self.operand.H if adjoint else self.operand.T,
            properties=transposed_properties(self.properties),
        )

    def action_variation(self, x, *, apply_operand, vary_operand, storage_tangent):
        variation = ProjectorVariation(FixedExpression(self), storage_tangent)
        return apply_operand(variation, x, columns=True)


@dataclass(frozen=True, repr=False, eq=False)
class RitzProjector(Operator):
    """A spectral projector realized by a named iteration from a starting subspace.

    `separation` is the caller's bound on the unselected eigenvalues. It is a premise
    of the projector's error bound. The iteration cannot establish it.
    """

    operand: Operator
    start: Array
    method: object
    rank: int = static()
    separation: float = static()
    which: str = static(default="largest")
    conjugate: bool = static(default=False)

    _bound_fields = ()

    @property
    def shape(self):
        return self.operand.shape

    @property
    def dtype(self):
        return promote_dtypes(
            _inexact_kind(self.operand.dtype), _inexact_kind(canonical_dtype(self.start))
        )

    def norm_bound(self):
        return kernels.constant(value=1, dtype="real")

    def _transform(self, adjoint):
        if adjoint:
            return self
        return replace(
            self,
            operand=self.operand.T.H,
            conjugate=not self.conjugate,
            properties=transposed_properties(self.properties),
        )

    def action_variation(self, x, *, apply_operand, vary_operand, storage_tangent):
        raise Unsupported(
            "an iterative projector is differentiable in its action, diagonal and quadratic "
            "form, and as a top-level factor of a product. Other expressions need the exact "
            "projector, without a method"
        )


@dataclass(frozen=True, repr=False, eq=False)
class ProjectorVariation(Operator):
    """Internal first variation of a spectral projector with its eigenspaces held."""

    fixed: FixedExpression
    varied: Operator

    bounded = False

    @property
    def shape(self):
        return self.fixed.expression.shape

    @property
    def dtype(self):
        return self.fixed.expression.dtype

    def _transform(self, adjoint):
        fixed, varied = self.fixed.expression, self.varied
        fixed, varied = (fixed.H, varied.H) if adjoint else (fixed.T, varied.T)
        return ProjectorVariation(FixedExpression(fixed), varied)


@dataclass(frozen=True, repr=False, eq=False)
class Factored(Operator):
    """An operator and its retained factorization for particular input values.

    `factorization` is the primary representation. `cached_factorizations` holds additional pairs
    of an operand and its precomputed factorization. Queries measure backward errors against
    `operator` and inherit `status`, so a factorization that
    refuted a promise still answers `VIOLATED` later.
    Every answer to a query on an expression that contains it inherits its status,
    even one that its stored values do not affect.
    """

    _display_wrapped = True
    _bound_fields = ("operator",)

    operator: Operator
    factorization: Operator
    status: Array
    verified: tuple[tuple[str, Property], ...] = static(default=())
    relied_on: tuple[tuple[str, Property], ...] = static(default=())
    cached_factorizations: tuple[tuple[Operator | tuple, Operator | tuple], ...] = ()

    # One stored factor can occur several times, as in S @ S.H. Transform its
    # array once and retain these references when reconstructing the operator.
    _preserve_sharing: ClassVar[bool] = True

    @property
    def stored_statuses(self):
        return (self.status,)

    @property
    def ok(self) -> Array:
        """Whether the factorization succeeded."""
        return kernels.all(kernels.eq(self.status, 0))

    @property
    def shape(self):
        return self.operator.shape

    @property
    def dtype(self):
        return self.operator.dtype

    def norm_bound(self):
        return self.operator.norm_bound()

    def _apply_parts(self, vector, action):
        return action(self.operator, vector)

    def _transform(self, adjoint):
        def orient(a):
            if isinstance(a, tuple):
                return tuple(orient(part) for part in a)
            return a.H if adjoint else a.T

        operator = orient(self.operator)
        return replace(
            self,
            operator=operator,
            factorization=orient(self.factorization),
            cached_factorizations=tuple(
                (operator if same(source, self.operator) else orient(source), orient(factorization))
                for source, factorization in self.cached_factorizations
            ),
            properties=transposed_properties(self.properties),
        )

    @property
    def retained_factor(self):
        return self.factorization


_part_fields = {Sum: "terms", Product: "factors", Kronecker: "factors", BlockDiagonal: "blocks"}


def _promote_identities(operator, field_name):
    """A typeless part takes the dtype of the operator it is part of,
    keeping its promises."""
    unread = object()
    dtype = unread

    def promote(part):
        nonlocal dtype
        nested_field = _part_fields.get(type(part))
        if nested_field is None and not part.implicit_coefficients:
            return part
        current = part.dtype
        if isinstance(current, np.dtype):
            return part
        if dtype is unread:
            dtype = operator.dtype
        if dtype is None or isinstance(dtype, str) and current == dtype:
            return part
        if part.implicit_coefficients:
            return replace(part, scalar_type=dtype)
        children = getattr(part, nested_field)
        promoted = tuple(map(promote, children))
        if all(new is old for new, old in zip(promoted, children, strict=True)):
            return part
        return replace(part, **{nested_field: promoted})

    object.__setattr__(operator, field_name, tuple(map(promote, getattr(operator, field_name))))


def _summands(a):
    return (a.weights, a.terms) if isinstance(a, Sum) and not a.properties else ((1,), (a,))


def _factors(a):
    return a.factors if isinstance(a, Product) and not a.properties else (a,)


def operators_in(value, *, nested=True, mapped=True):
    """Walk operators, optionally stopping before unbound mapped block templates."""
    if isinstance(value, Operator):
        yield value
        if not nested or (not mapped and value.mapped_blocks is not None):
            return
        if isinstance(value, Factored):
            yield from operators_in(value.operator, mapped=mapped)
            return
    if isinstance(value, PyTreeNode):
        for f in fields(value):
            if not f.metadata.get("static"):
                yield from operators_in(getattr(value, f.name), nested=nested, mapped=mapped)
    elif isinstance(value, (tuple, list, dict)):
        for part in value.values() if isinstance(value, dict) else value:
            yield from operators_in(part, nested=nested, mapped=mapped)


def checks_indices(value) -> bool:
    """Whether an expression stores indices whose validity only an execution can decide."""
    return any(part.requires_index_check for part in operators_in(value))


def checked_parts(value):
    """Yield the outermost operators that hold every index and status check of a value."""
    for part in operators_in(value, nested=False):
        if (
            part.requires_index_check
            or part.stored_statuses
            or part.mapped_blocks is not None
            and any(op.requires_index_check or op.stored_statuses for op in operators_in(part))
        ):
            yield part
        else:
            yield from checked_parts(
                tuple(getattr(part, f.name) for f in fields(part) if not f.metadata.get("static"))
            )


def index_statuses(value):
    """Yield the index checks of every operator in an expression, reduced over mapped blocks."""
    for part in operators_in(value, nested=False):
        if not checks_indices(part):
            continue
        if (stack := part.mapped_blocks) is not None:

            def block_status(*slices, stack=stack):
                return reduce(kernels.maximum, index_statuses(stack.bind_block(slices)))

            yield kernels.max(kernels.map(block_status, stack.arrays(), count=stack.num_blocks))
            continue
        yield from part.index_checks()
        # A retained factorization answers for its original operator.
        children = (
            part.operator
            if isinstance(part, Factored)
            else tuple(getattr(part, f.name) for f in fields(part) if not f.metadata.get("static"))
        )
        yield from index_statuses(children)


def is_real(dtype):
    return dtype is None or dtype == "real" or isinstance(dtype, np.dtype) and dtype.kind != "c"


def real_dtype(dtype):
    if is_real(dtype):
        return dtype
    return "real" if isinstance(dtype, str) else np.empty((), dtype=dtype).real.dtype


@dataclass(frozen=True, repr=False, eq=False)
class _ComplexPart:
    """An entrywise component of a leaf or a non-polynomial operator."""

    operand: Operator
    imaginary: ClassVar[bool]

    @property
    def shape(self):
        return self.operand.shape

    @property
    def dtype(self):
        return real_dtype(self.operand.dtype)

    def norm_bound(self):
        return self.operand.norm_bound()

    def _apply_parts(self, vector, action):
        part = kernels.imag if self.imaginary else kernels.real
        real = part(action(self.operand, kernels.real(vector)))
        if array_dtype(vector).kind != "c":
            return real
        return real + 1j * part(action(self.operand, kernels.imag(vector)))

    def _transform(self, adjoint):
        return _complex_part(self.operand.T, self.imaginary)


@dataclass(frozen=True, repr=False, eq=False)
class RealPart(_ComplexPart, Operator):
    imaginary = False


@dataclass(frozen=True, repr=False, eq=False)
class ImagPart(_ComplexPart, Operator):
    imaginary = True


def real_part(a):
    return _complex_part(a, False)


def imag_part(a):
    return _complex_part(a, True)


def _complex_part(a, imaginary):
    """Distribute components over sums, blocks and bilinear products."""
    if is_real(a.dtype):
        # The zero map, unless the operator has an index, domain or status check to keep.
        zero = a._syntax.canonical_sum
        return zero((0,), (a,), shape=a.shape, dtype=a.dtype) if imaginary else a
    if isinstance(a, (Identity, Zero)):
        if isinstance(a, Zero):
            return replace(a, scalar_type=real_dtype(a.dtype))
        return Zero(a.shape, real_dtype(a.dtype)) if imaginary else a.to(dtype=real_dtype(a.dtype))
    if isinstance(a, Sum):
        terms = []
        for weight, term in zip(a.weights, a.terms, strict=True):
            if hasattr(weight, "dtype"):
                wr, wi = kernels.real(weight), kernels.imag(weight)
            else:
                wr, wi = weight.real, weight.imag
            terms.append(wr * _complex_part(term, imaginary))
            if not is_real(canonical_dtype(weight if hasattr(weight, "dtype") else type(weight))):
                terms.append((wi if imaginary else -wi) * _complex_part(term, not imaginary))
        return sum(terms[1:], terms[0])
    if isinstance(a, BlockDiagonal):
        return BlockDiagonal(tuple(_complex_part(p, imaginary) for p in a.blocks))
    if isinstance(a, Block):
        return Block(tuple(tuple(_complex_part(p, imaginary) for p in row) for row in a.rows))
    if isinstance(a, (Product, Kronecker)):
        multiply = (lambda x, y: x @ y) if isinstance(a, Product) else a._syntax.kronecker
        real, imag = a.factors[0].real, a.factors[0].imag
        for part in a.factors[1:]:
            real, imag = (
                multiply(real, part.real) - multiply(imag, part.imag),
                multiply(real, part.imag) + multiply(imag, part.real),
            )
        return imag if imaginary else real
    return ImagPart(a) if imaginary else RealPart(a)


@dataclass(frozen=True, repr=False, eq=False)
class SingularValueFunction(Operator):
    """A polar factor or a scalar map evaluated in paired singular bases."""

    operand: Operator
    function: MatrixFunction | None = static(default=None)
    rank: int | None = static(default=None)
    rtol: float | None = static(default=None)
    bounded = False

    @property
    def shape(self):
        return self.operand.shape

    @property
    def dtype(self):
        return working_dtype(self.operand.dtype)

    def _transform(self, adjoint):
        return replace(
            self,
            operand=self.operand.H if adjoint else self.operand.T,
            properties=transposed_properties(self.properties),
        )


def raw_inverse(coefficient):
    """An inverse node without distributing the inverse into the coefficient."""
    return Inverse(coefficient)


def retain_factor(*args, **kwargs):
    """Keep the defining expression alongside its evaluated representation."""
    return Factored(*args, **kwargs)
