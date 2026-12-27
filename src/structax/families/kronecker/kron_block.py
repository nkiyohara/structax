"""Block forms and low-rank updates on one axis of a Kronecker product."""

from collections.abc import Iterator
from functools import reduce
from math import prod
from operator import add, matmul
from typing import Any

import numpy as np

from ... import kernels
from ...backends import working_dtype
from ...calculus.cancellation import (
    axis_tolerance,
    resolved_diagonal,
    resolved_modes,
    term_scale,
)
from ...calculus.factorizations import diagonal_values as _diagonal_values
from ...calculus.kronecker import kron_axes
from ...calculus.schur import triangular_schur as _triangular_schur
from ...calculus.schur import upper_core as _upper_core
from ...calculus.schur_values import magnitude_order
from ...calculus.symmetry import hermitian_evidence
from ...checks import column_norm, pivot_tolerance, resolved
from ...errors import Unsupported
from ...fields import map_leaves
from ...ir import ask, guard, require, verify_promise
from ...kernels.kron_multi import kron_multi_triangular
from ...operators import (
    Diagonal,
    Identity,
    Inverse,
    Kronecker,
    MappedDirectSum,
    Operator,
    Permutation,
    Product,
    Sum,
    identity,
    inv,
    kron,
    same,
)
from ...operators.builders import permutation_from_bijection
from ...operators.helpers import weight_value
from ...properties import (
    hermitian,
    implied,
    positive_definite,
    positive_semidefinite,
    unitary,
)
from ...queries import (
    Apply,
    DiagonalEntries,
    Eigenvalues,
    LogDet,
    Query,
    Sample,
    SLogDet,
    Trace,
    apply,
    complex_dtype,
    dense_entries,
    diagonal,
    sample,
    slogdet,
    working_precision,
)
from ...rules import core
from ...rules import forms as factored_forms
from ...rules.core import factorization, properties_of, reduction, rewrite
from ...rules.forwarding import as_original

_DIAGONAL = (Diagonal, Identity)


def _grid(a):
    """The axes that are diagonal in every Kronecker term, and the width of every axis."""
    if not isinstance(a, Sum):
        return None
    terms = a.terms
    products = tuple(term for term in terms if isinstance(term, Kronecker))
    if not products or any(not isinstance(term, (*_DIAGONAL, Kronecker)) for term in terms):
        return None
    factors = products[0].factors
    if len(factors) < 2 or any(
        int(part.shape[0]) != int(part.shape[1]) or not int(part.shape[0]) for part in factors
    ):
        return None
    sizes = tuple(part.shape for part in factors)
    if any(tuple(part.shape for part in term.factors) != sizes for term in products):
        return None
    if len(factors) > 2 and kron_axes(a) is not None:
        # A shifted sum or product of three or more axes is solved axis by axis.
        return None
    axes = tuple(
        axis
        for axis in range(len(sizes))
        if all(isinstance(term.factors[axis], _DIAGONAL) for term in products)
    )
    if not axes:
        return None
    # One axis always stays inside the blocks.
    return axes[: len(sizes) - 1], tuple(rows for rows, _ in sizes)


def _block_entries(values, widths, axes):
    """Arrange grid entries with one row per block: the given axes move to the front."""
    values = kernels.reshape(values, shape=widths)
    for position, axis in enumerate(axes):
        if axis != position:
            values = kernels.moveaxis(values, source=axis, destination=position)
    count = prod(widths[axis] for axis in axes)
    return kernels.reshape(values, shape=(count, -1))


def _weighted(left, right):
    if type(left) is int and left == 1:
        return right
    return left if type(right) is int and right == 1 else left * right


def _on_axis(axis, selected, remaining):
    return kron(remaining, selected) if axis else kron(selected, remaining)


def _tensor(parts):
    return parts[0] if len(parts) == 1 else kron(*parts)


def _tensor_values(parts):
    return reduce(kernels.kron, (_diagonal_values(part) for part in parts))


@factorization(
    factored_forms.blockwise,
    where=lambda a: _grid(a) is not None,
    proof="Structax.KronBlock.diagonal_kron_blockwise",
)
def kron_diagonal_to_mapped_direct_sum(a: Sum) -> Operator:
    """Diagonal Kronecker axes give one block per coordinate on those axes.
    A full-grid diagonal contributes its matching entries to each block.

    The diagonal axes can stand anywhere among three or more, and the other axes stay a
    Kronecker product inside each block (`Structax.MatFuncKron.diagonal_axis_blockwise`).
    A definite sum is `UNRESOLVED` where its diagonal cancels to the rounding of its terms."""
    axes, widths = _grid(a)
    count = prod(widths[axis] for axis in axes)
    others = tuple(axis for axis in range(len(widths)) if axis not in axes)
    batched_weights, batched_terms = [], []
    diagonal_weights, diagonal_terms, diagonal_values = [], [], []
    arrays = {}

    def broadcast(value):
        if id(value) not in arrays:
            arrays[id(value)] = kernels.broadcast_to(value, shape=(count, *value.shape))
        return arrays[id(value)]

    def add_diagonal(weight, term, values):
        diagonal_weights.append(weight)
        diagonal_terms.append(term)
        diagonal_values.append(_weighted(weight, values))

    for weight, term in zip(a.weights, a.terms, strict=True):
        if isinstance(term, Kronecker):
            selected = tuple(term.factors[axis] for axis in axes)
            remaining = tuple(term.factors[axis] for axis in others)
            identities = all(isinstance(part, Identity) for part in selected)
            entries = None if identities else _tensor_values(selected)
            (first, *more) = remaining
            parts: tuple[tuple[Any, tuple[Operator, ...]], ...]
            if not more and isinstance(first, Sum) and not first.properties:
                parts = tuple(
                    (w, (part,)) for w, part in zip(first.weights, first.terms, strict=True)
                )
            else:
                parts = ((1, remaining),)
            for w, part in parts:
                w = _weighted(weight, w)
                if all(isinstance(factor, _DIAGONAL) for factor in part):
                    values = _tensor_values(part)
                    values = broadcast(values) if entries is None else entries[:, None] * values
                    factors = dict(zip((*axes, *others), (*selected, *part), strict=True))
                    add_diagonal(w, kron(*(factors[axis] for axis in range(len(widths)))), values)
                else:
                    if entries is not None:
                        w = _weighted(w, entries)
                    elif hasattr(w, "shape"):
                        w = broadcast(w)
                    batched_weights.append(w)
                    batched_terms.append(map_leaves(_tensor(part), lambda _, v: broadcast(v)))
        else:
            add_diagonal(weight, term, _block_entries(_diagonal_values(term), widths, axes))

    definiteness = (hermitian, positive_semidefinite, positive_definite)
    if diagonal_terms:
        original = Sum(tuple(diagonal_weights), tuple(diagonal_terms))
        properties = core.properties_of(original).intersection(definiteness)
        values = reduce(add, diagonal_values)
        if len(a.terms) > 1 and int(a.shape[0]) and positive_definite in properties_of(a):
            values = guard(values, require(resolved_diagonal(a)))
        batched_weights.append(1)
        batched_terms.append(Diagonal(values, properties=properties))
    properties = core.properties_of(a).intersection(definiteness)
    body = Sum(tuple(batched_weights), tuple(batched_terms), properties=properties)
    if body.dtype != a.dtype:
        width = prod(widths[axis] for axis in others)
        batched_terms[0] = identity(width, dtype=a.dtype) @ batched_terms[0]
        body = Sum(tuple(batched_weights), tuple(batched_terms), properties=properties)
    blocks = MappedDirectSum(body, count)
    if axes == tuple(range(len(axes))):
        return blocks
    size = a.shape[0]
    indices = _block_entries(kernels.arange(n=size), widths, axes)
    basis = permutation_from_bijection(kernels.reshape(indices, shape=(size,))).H
    return basis @ blocks @ basis.H


def _blockwise_query(query):
    a = query.operator
    if isinstance(query, DiagonalEntries):
        return query.offset == 0 and isinstance(a, Inverse) and _grid(a.operand) is not None
    return isinstance(query, (SLogDet, Sample)) and _grid(a) is not None


@reduction(
    Query,
    where=_blockwise_query,
    forms=lambda a: (
        factored_forms.FormRequest(
            a.operand if isinstance(a, Inverse) else a, factored_forms.blockwise
        ),
    ),
    proof="Structax.KronBlock.permute_kron_diagonal_blockwise",
)
def query_kron_blocks(query: Query, forms: Any):
    """A permutation preserves determinants and moves the samples and diagonal entries
    of the direct sum back to the original order."""
    basis, blocks = factored_forms.blockwise.parts(forms[0])
    if not isinstance(basis, (Identity, Permutation)):
        raise Unsupported("the block basis must be a permutation")
    if isinstance(query, SLogDet):
        statuses = resolved_modes(query.operator)
        parts: Any = ask(slogdet(blocks))
        return tuple(guard(part, *statuses) for part in parts)
    if isinstance(query, Sample):
        return ask(
            apply(basis, ask(sample(blocks, query.key, num_samples=query.num_samples))),
            per_column=True,
        )
    values: Any = ask(apply(basis, ask(diagonal(inv(blocks)))))
    return guard(values, *resolved_modes(query.operator))


def _split(factor):
    if not isinstance(factor, Sum) or len(factor.terms) < 2:
        return None
    order = int(factor.shape[0])
    base = None
    rank = 0
    for i, term in enumerate(factor.terms):
        if isinstance(term, _DIAGONAL) and base is None:
            base = i
        elif isinstance(term, Product):
            rows = int(term.factors[-1].shape[0])
            columns = int(term.factors[0].shape[1])
            if max(rows, columns) >= order:
                return None
            rank += min(rows, columns)
        else:
            return None
    return (base, rank) if base is not None else None


def _split_choices(a):
    if not any(isinstance(term, Diagonal) for term in a.terms):
        return
    for index, term in enumerate(a.terms):
        if not isinstance(term, Kronecker) or len(term.factors) != 2:
            continue
        if any(int(part.shape[0]) != int(part.shape[1]) for part in term.factors):
            continue
        for axis, factor in enumerate(term.factors):
            split = _split(factor)
            if split is None:
                continue
            base, rank = split
            if rank * int(term.factors[1 - axis].shape[0]) < int(a.shape[0]):
                yield (f"axis {axis} of", term), (index, axis, base)


@rewrite(choices=_split_choices, proof="Structax.KronBlock.split_axis_lowrank")
def distribute_kron_lowrank_over_diagonal(
    a: Sum, *, choice: tuple[int, int, int]
) -> Iterator[Operator]:
    """Distribute one axis into a diagonal Kronecker term and explicit low-rank products.
    The products cannot be collected back into the Kronecker sum."""
    index, axis, base = choice
    factor, other = a.terms[index].factors[axis], a.terms[index].factors[1 - axis]
    unit = identity(other.shape[0], dtype=other.dtype)

    weight = a.weights[index]
    terms, weights = list(a.terms), list(a.weights)
    terms[index] = _on_axis(axis, factor.terms[base], other)
    weights[index] = _weighted(weight, factor.weights[base])
    for i, (inner_weight, update) in enumerate(zip(factor.weights, factor.terms, strict=True)):
        if i == base:
            continue
        left, *center, right = update.factors
        middle = reduce(matmul, center) if center else identity(left.shape[1], dtype=update.dtype)
        terms.append(
            _on_axis(axis, left, unit) @ _on_axis(axis, middle, other) @ _on_axis(axis, right, unit)
        )
        weights.append(_weighted(weight, inner_weight))
    yield Sum(tuple(weights), tuple(terms), properties=a.properties)


def _multi_forms(a):
    coefficient = a.operand if isinstance(a, Inverse) else a
    axes, _, _, _ = kron_axes(coefficient)
    return tuple(factored_forms.FormRequest(axis, _triangular_schur) for axis in axes)


def _multi_parts(coefficient, forms):
    _, weights, shift, product = kron_axes(coefficient)
    bases, cores = [], []
    for form in forms:
        basis, core = _triangular_schur.parts(form)
        entries, reverse = _upper_core(core)
        if reverse:
            from ...operators import dense

            basis = basis @ dense(
                kernels.flip(kernels.eye(n=core.shape[0], dtype=core.dtype), axis=0)
            )
        bases.append(basis)
        cores.append(entries)
    # Identity axes disappear from the Schur forms but still contribute precision.
    # Keep the factorization precision for pivot checks and iterative refinement.
    epsilon = max(float(np.finfo(core.dtype).eps) for core in cores)
    dtype = working_dtype(working_precision(coefficient), *(core.dtype for core in cores))
    weighted = tuple(
        weight_value(weight, dtype) * as_original(core, dtype)
        for weight, core in zip(weights, cores, strict=True)
    )
    return kron(*bases), weighted, weight_value(shift, dtype), product, epsilon


def _multi_spectrum(parts):
    _, cores, shift, product, epsilon = parts
    values = kernels.diagonal(cores[0])
    for triangular_core in cores[1:]:
        other = kernels.diagonal(triangular_core)
        values = values[:, None] * other if product else values[:, None] + other
        values = kernels.reshape(values, shape=(-1,))
    scale = 1 if product else 0
    for triangular_core in cores:
        bound = kernels.max(kernels.abs(triangular_core))
        scale = scale * bound if product else scale + bound
    values = values + shift
    # The tolerance follows the dtype of the pivots, and a core can be less precise.
    return values, (scale + kernels.abs(shift)) * (epsilon / float(np.finfo(values.dtype).eps))


def _solve_multi(a, forms, vector):
    parts = _multi_parts(a.operand, forms)
    basis, cores, shift, product, epsilon = parts
    dtype = working_precision(a, vector)

    def substitute(rhs):
        reduced = basis.H.matvec(rhs)
        value, valid = kron_multi_triangular(reduced, shift, *cores, product=product)
        result = basis.matvec(guard(value, require(valid, per_column=vector.ndim == 2)))
        return as_original(result, dtype)

    result = substitute(vector)
    if epsilon > np.finfo(dtype).eps:
        result += substitute(vector - a.operand.matvec(result))
        result = guard(result, require(resolved(*_multi_spectrum(parts))))
    return result


@reduction(
    Apply,
    batchable=True,
    where=lambda a: kron_axes(a.operand) is not None,
    forms=_multi_forms,
    proof="Structax.KronMulti.solve",
    reference="R. H. Bartels and G. W. Stewart, CACM 15 (1972), doi:10.1145/361573.361582",
)
def solve_kron_multi(a: Inverse, forms: Any, vector):
    """Schur reduction and tensor back substitution for shifted sums and products."""
    return _solve_multi(a, forms, vector)


@reduction(
    SLogDet,
    where=lambda a: kron_axes(a) is not None,
    forms=_multi_forms,
    proof="Structax.KronMulti.spectrum",
)
def slogdet_kron_multi(a: Sum, forms: Any):
    """Multiply phases and add log magnitudes of the tensor Schur pivots."""
    values, scale = _multi_spectrum(_multi_parts(a, forms))
    magnitude = kernels.abs(values)
    valid = require(resolved(values, scale))
    phase = kernels.prod(values / kernels.where(magnitude > 0, magnitude, 1))
    return as_original(guard(phase, valid), working_precision(a)), guard(
        kernels.sum(kernels.log(magnitude)), valid
    )


@reduction(
    LogDet,
    when=positive_definite,
    where=lambda a: kron_axes(a) is not None,
    forms=_multi_forms,
    proof="Structax.KronMulti.spectrum",
)
def logdet_kron_multi(a: Sum, forms: Any):
    """Read a positive-definite tensor determinant from the Schur diagonal."""
    values, scale = _multi_spectrum(_multi_parts(a, forms))
    valid = require(resolved(values, scale))
    positive = verify_promise(positive_definite, a, kernels.all(kernels.real(values) > 0))
    total = kernels.sum(kernels.log(kernels.abs(values)))
    return guard(total, valid, positive, *_promise_evidence(a))


@reduction(
    Eigenvalues,
    where=lambda a: kron_axes(a) is not None and hermitian not in properties_of(a),
    forms=_multi_forms,
    proof="Structax.KronMulti.spectrum",
)
def eigvals_kron_multi(a: Sum, forms: Any, k: int | None, which: str):
    """The outer sum or product of the scalar Schur diagonals is the spectrum."""
    values, _ = _multi_spectrum(_multi_parts(a, forms))
    values = as_original(values, complex_dtype(a))
    values = guard(values, require(kernels.all(kernels.isfinite(values))))
    ordered = kernels.gather(values, magnitude_order(values, "largest" if k is None else which)[:k])
    return kernels.reshape(ordered, shape=(k or a.shape[0],))


@reduction(
    DiagonalEntries,
    where=lambda a: kron_axes(a.operand) is not None,
    forms=_multi_forms,
    proof="Structax.KronMulti.inverse_diagonal",
)
def diagonal_inverse_kron_multi(a: Inverse, forms: Any, offset: int):
    """Extract inverse entries one column at a time with linear workspace."""
    if offset:
        raise Unsupported("tensor inverse diagonal requires offset zero")
    n = a.shape[0]
    indices = kernels.arange(n=n)

    def entry(i):
        rhs = kernels.astype(kernels.eq(indices, i), dtype=working_precision(a))
        return kernels.gather(_solve_multi(a, forms, rhs), i)

    return kernels.map(entry, indices, count=n, column_loop=True)


def _inverse_sum(a):
    parts = kron_axes(a.operand)
    return (
        parts is not None
        and not parts[3]
        and any(hermitian in properties_of(axis) for axis in parts[0])
    )


def _inverse_sum_forms(a):
    axes, _, _, _ = kron_axes(a.operand)
    for axis in axes:
        if hermitian in properties_of(axis):
            yield (factored_forms.FormRequest(axis, factored_forms.eigen),)


def _inverse_sum_blocks(a, forms, requests):
    axes, weights, shift, _ = kron_axes(a.operand)
    selected = next(i for i, axis in enumerate(axes) if same(axis, requests[0].operators))
    basis, eigenvalues = factored_forms.eigen.parts(forms[0])
    if unitary not in properties_of(basis):
        raise Unsupported("the separated eigenbasis must be unitary")
    values = weights[selected] * _diagonal_values(eigenvalues) + shift
    remaining = axes[:selected] + axes[selected + 1 :]
    other_weights = weights[:selected] + weights[selected + 1 :]
    sizes = tuple(axis.shape[0] for axis in remaining)
    terms = tuple(
        kron(*(axis if i == j else identity(size, dtype=a.dtype) for j, size in enumerate(sizes)))
        for i, axis in enumerate(remaining)
    )
    count = basis.shape[0]
    batched = map_leaves(terms, lambda _, x: kernels.broadcast_to(x, shape=(count, *x.shape)))
    properties = properties_of(a.operand).intersection(
        (hermitian, positive_semidefinite, positive_definite)
    )
    batched_weights = tuple(
        kernels.broadcast_to(w, shape=(count,)) if hasattr(w, "shape") else w for w in other_weights
    )
    block = Sum(
        (*batched_weights, values),
        (*batched, identity(int(a.shape[0]) // int(count), dtype=a.dtype)),
        properties=properties,
    )
    return selected, basis, MappedDirectSum(block, count), tuple(axis.shape[0] for axis in axes)


@reduction(
    DiagonalEntries,
    where=_inverse_sum,
    forms=_inverse_sum_forms,
    proof="Structax.KronMulti.unitary_block_diagonal",
)
def diagonal_inverse_kron_sum(a: Inverse, forms: Any, offset: int, *, requests: Any):
    """Mix shifted inverse diagonals by squared unitary eigenvector magnitudes."""
    if offset:
        raise Unsupported("the unitary block contraction requires the main diagonal")
    axis, basis, blocks, sizes = _inverse_sum_blocks(a, forms, requests)
    entries = kernels.reshape(ask(diagonal(inv(blocks))), shape=(basis.shape[0], -1))
    q = ask(dense_entries(basis))
    values = (kernels.real(q * kernels.conj(q))) @ entries
    values = kernels.reshape(values, shape=(sizes[axis], *sizes[:axis], *sizes[axis + 1 :]))
    values = kernels.reshape(kernels.moveaxis(values, source=0, destination=axis), shape=(-1,))
    statuses = _separated_blocks(a.operand, entries)
    return guard(values, *statuses, *_promise_evidence(a.operand))


@reduction(
    Trace,
    where=_inverse_sum,
    forms=_inverse_sum_forms,
    proof="Structax.KronMulti.unitary_block_trace",
)
def trace_inverse_kron_sum(a: Inverse, forms: Any, *, requests: Any):
    """Unitary similarity preserves the sum of the shifted block inverse traces."""
    _, basis, blocks, _ = _inverse_sum_blocks(a, forms, requests)
    entries = kernels.reshape(ask(diagonal(inv(blocks))), shape=(basis.shape[0], -1))
    statuses = _separated_blocks(a.operand, entries)
    return guard(kernels.sum(entries), *statuses, *_promise_evidence(a.operand))


def _separated_blocks(a, entries):
    """Whether the inverse of a Kronecker sum A stays bounded under the rounding error of its
    axes. Their spectra can cancel, and each block only shows what is left. The trace of a
    definite inverse block, from a row of its diagonal entries, bounds its norm. Entries of
    an indefinite one can cancel, so the largest is only a lower bound."""
    rounding = axis_tolerance(kron_axes(a)[0])
    if positive_definite in properties_of(a):
        growth = kernels.max(kernels.sum(kernels.abs(entries), axis=1))
        return (require(growth * term_scale(a) * rounding < 1),)
    growth = kernels.max(kernels.abs(entries))
    return require(growth * term_scale(a) * rounding < 1), *resolved_modes(a)


def _promise_evidence(a):
    """Compare a sum promised Hermitian as a whole with its adjoint. The spectra of its
    axes cannot show the promise to be false."""
    return hermitian_evidence(a) if hermitian in implied(a.properties) else ()


def _nonnormal_inverse_sum(a):
    parts = kron_axes(a.operand)
    return (
        parts is not None
        and not parts[3]
        and any(hermitian not in properties_of(axis) for axis in parts[0])
    )


def _inverse_growth(cores, shift):
    """A lower estimate of ‖C⁻¹‖ for C = shift I + a sum of triangular cores, from one
    solve with C and one with Cᴴ. Both use the tensor substitution, in linear storage."""
    total = reduce(lambda rows, core: rows * core.shape[0], cores, 1)
    dtype = np.result_type(*(core.dtype for core in cores))
    probe = kernels.astype(1 + kernels.cos(kernels.arange(n=total) * 1.0), dtype=dtype)
    forward, _ = kron_multi_triangular(probe, shift, *cores)
    adjoint = tuple(
        kernels.flip(kernels.conj(kernels.transpose(core)), axis=(0, 1)) for core in cores
    )
    # Reversing every axis makes each adjoint core upper triangular again.
    backward, _ = kron_multi_triangular(
        kernels.flip(forward, axis=0), kernels.conj(shift), *adjoint
    )
    lengths = [column_norm(vector[:, None])[0] for vector in (probe, forward, backward)]
    return kernels.maximum(lengths[1] / lengths[0], lengths[2] / lengths[1])


@reduction(
    Trace,
    where=_nonnormal_inverse_sum,
    forms=_multi_forms,
    proof="Structax.MatFuncKron.inverse_kronecker_sum_trace",
    reference="R. H. Bartels and G. W. Stewart, CACM 15 (1972), doi:10.1145/361573.361582",
)
def trace_inverse_kron_multi(a: Inverse, forms: Any):
    """Sum the reciprocals of the tensor Schur pivots of a nonnormal Kronecker sum.

    The pivots alone can hide a nearly singular nonnormal sum, so two triangular tensor
    solves estimate the inverse. Where a perturbation of rounding size could make the sum
    singular the trace is `UNRESOLVED`. A sum promised Hermitian is compared with its
    adjoint on each axis, since a nonnormal sum can have positive pivots."""
    parts = _multi_parts(a.operand, forms)
    _, cores, shift, _, _ = parts
    values, scale = _multi_spectrum(parts)
    pivots = resolved(values, scale)
    order = max(int(core.shape[0]) for core in cores)
    growth = _inverse_growth(cores, shift)
    separated = growth * scale * pivot_tolerance(order, growth.dtype, c=64) < 1
    statuses = [require(pivots & separated), *_promise_evidence(a.operand)]
    if positive_definite in properties_of(a.operand):
        positive = kernels.all(kernels.real(values) > 0)
        statuses.append(verify_promise(positive_definite, a.operand, positive))
    total = kernels.sum(1 / kernels.where(kernels.abs(values) > 0, values, 1))
    return as_original(guard(total, *statuses), working_precision(a))


rules = (
    trace_inverse_kron_multi,
    diagonal_inverse_kron_sum,
    trace_inverse_kron_sum,
    solve_kron_multi,
    slogdet_kron_multi,
    logdet_kron_multi,
    eigvals_kron_multi,
    diagonal_inverse_kron_multi,
    kron_diagonal_to_mapped_direct_sum,
    query_kron_blocks,
    distribute_kron_lowrank_over_diagonal,
)
