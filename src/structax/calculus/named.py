"""Shared Krylov starts, preconditioning and probe estimators."""

from collections.abc import Callable
from functools import reduce
from operator import add
from typing import Any

from .. import kernels
from ..errors import MissingQueryKey, Unsupported
from ..ir import ask, hold, measure
from ..ir.statistics import sample_mean
from ..ir.trace import current
from ..kernels import streams
from ..methods import (
    Auto,
    Hutchinson,
    HutchPP,
    XDiag,
    XTrace,
    complete_sweep,
)
from ..operators import Operator, Product, Sum, coefficient
from ..properties import hermitian
from ..queries import (
    DiagonalEntries,
    Trace,
    apply,
    solve,
    working_precision,
)
from ..rules.core import properties_of, reduction

Array = Any


def apply_preconditioner(method, *, columns=False):
    """Build a preconditioner solve action, or return None when none is specified."""
    if method.preconditioner is None:
        return None

    def action(v):
        if columns and int(v.shape[1]) == 1:
            return ask(solve(method.preconditioner, v[:, 0]))[:, None]
        return ask(solve(method.preconditioner, v), per_column=columns)

    return action


def start_vector(a, key, shape, *, tag=streams.KRYLOV):
    """Draw starting vectors in the operator's working precision; require a key."""
    if key is None:
        raise MissingQueryKey("pass key= for the iteration's starting vectors")
    return kernels.normal(kernels.fold_in(key, tag=tag), shape=shape, dtype=working_precision(a))


def ritz_count(k, dimension):
    """Reserve one extra Ritz vector when the dimension permits a partial spectrum."""
    if k is None:
        raise Unsupported("an iterative spectrum requires a partial count k")
    return min(k + 1, int(dimension))


def _probe_key(key):
    if key is None:
        raise MissingQueryKey("pass key= for the estimator's probes")
    return key


def operator_product(a: Operator, method: Any) -> Callable[[Array], Array]:
    """v ↦ A v for an estimator's probes. When `method.inner_method` is named, each part at the
    top of A (A itself, or a factor of a product or a term of a sum there) that is an
    inverse is one solve by that method: an explicit inverse with its own operand, and a
    pure inverse written apart, as inv(kron(K, L)) is, with its whole coefficient.
    Without `solve`, and for every other part of A, products are exact."""

    integral = getattr(a.dtype, "kind", None) in ("b", "i", "u")
    if integral and isinstance(method, (Hutchinson, HutchPP, XTrace, XDiag)):
        raise Unsupported(
            "an estimator needs a floating-point operator; pass a floating-point array"
        )
    inner = method.inner_method
    if inner is None:
        return lambda vector: ask(apply(a, vector))
    if isinstance(a, (Product, Sum)):
        parts = a.factors if isinstance(a, Product) else a.terms
        steps = tuple((part, inner if coefficient(part) is not None else None) for part in parts)
        if any(solver is not None for _, solver in steps):
            if isinstance(a, Product):

                def product(vector):
                    for part, solver in reversed(steps):
                        vector = ask(apply(part, vector, method=solver))
                    return vector

                return product

            def weighted_sum(vector):
                return reduce(
                    add,
                    (
                        weight * ask(apply(part, vector, method=solver))
                        for weight, (part, solver) in zip(a.weights, steps, strict=True)
                    ),
                )

            return weighted_sum
    solver = inner if coefficient(a) is not None else None
    return lambda vector: ask(apply(a, vector, method=solver))


def sign_probes(a, key, count, *, tag=streams.HUTCHINSON):
    """`count` probe vectors of random signs, as the columns of an n × count block."""
    key = kernels.fold_in(_probe_key(key), tag=tag)
    return kernels.rademacher(key, shape=(a.shape[1], count), dtype=working_precision(a))


def diagonal_probe_samples(query, probes, images):
    """Pair each row of the image with the requested column's probe signs."""
    if not query.offset:
        length = min(query.operator.shape, key=int)
        return kernels.conj(probes[:length]) * images[:length]
    row, col, length = query.span()
    return kernels.conj(probes[col : col + length]) * images[row : row + length]


@reduction(
    Trace,
    method=HutchPP,
    proof="Structax.Estimators.control_variate",
    offer=lambda q: (
        HutchPP(num_probes=q.method.num_probes, inner_method=q.method)
        if isinstance(q.method, Auto) and q.method.num_probes >= 3
        else None
    ),
    reference="R. A. Meyer, C. Musco, C. Musco and D. P. Woodruff, SOSA (2021)",
)
def trace_hutchpp(a: Operator, method: HutchPP, key: Array) -> Array:
    """tr A = tr(Qᴴ A Q) + tr((I − Q Qᴴ) A (I − Q Qᴴ)) for Q an orthonormal basis of the
    range of A S, with S a third of the probes; the first term is exact and the second
    is Hutchinson's estimate from another third."""
    count = method.num_probes // 3
    range_key, remainder_key = kernels.split_key(_probe_key(key), count=2)
    action = operator_product(a, method)
    basis, _ = kernels.qr(action(sign_probes(a, range_key, count, tag=streams.HUTCH_PP)))
    hold("basis", basis)
    exact = kernels.sum(kernels.conj(basis) * action(basis))
    probes = sign_probes(a, remainder_key, count, tag=streams.HUTCH_PP)
    residual = probes - basis @ (kernels.conj(basis).T @ probes)
    samples = kernels.sum(kernels.conj(residual) * action(residual), axis=0)
    return exact + sample_mean(samples)


XTRACE_REFERENCE = "E. N. Epperly, J. A. Tropp and R. J. Webber, SIMAX 45(1), 1–23 (2024)"


def complete_sketch(a, method):
    """A sketch as wide as the domain can visit every coordinate deterministically."""
    return complete_sweep(method, int(a.shape[1]), current().limits)


def on_coordinates(a, evaluate):
    """Visit each canonical vector without forming the operator or an identity matrix."""
    n, dtype = a.shape[1], working_precision(a)
    if not int(n):
        return kernels.zeros((n,), dtype=dtype)

    def entry(i):
        return evaluate(i, kernels.one_hot(i, n=n, dtype=dtype))

    return kernels.map(entry, kernels.arange(n=n), count=n, column_loop=True)


def coordinate_diagonal(a, action):
    return on_coordinates(a, lambda i, unit: kernels.gather(action(unit), i))


def complete_estimate(a, method, key, *, diagonal):
    _probe_key(key)
    entries = coordinate_diagonal(a, operator_product(a, method))
    value = entries if diagonal else kernels.sum(entries)
    measure("standard_error", kernels.zeros(value.shape, dtype=kernels.real(value).dtype))
    return value


def exchangeable_sketch(a, method, key):
    # A forbidden coordinate sweep leaves the original randomized method
    # available. Keep the thin sketch strictly narrower than the operator.
    count = min(method.num_probes // 2, max(1, int(a.shape[1]) - 1))
    probes = sign_probes(a, key, count, tag=streams.EXCHANGEABLE)
    images = operator_product(a, method)(probes)
    basis, triangular = kernels.qr(images)
    hold("basis", basis)
    # In full rank these projectors are I − sᵢ sᵢᴴ, with normalized
    # sᵢ = R⁻ᴴ eᵢ. In deficient rank, retain the actual leave-one-out range.
    projectors = hold("leave_one_out", kernels.leave_one_out(triangular))
    return probes, images, basis, projectors


def exchangeable_mean(samples):
    """Leave-one-out samples are correlated, even for independent probe directions."""
    return sample_mean(samples, exchangeable=True)


def exchangeable_samples(probes, images, basis, projectors, projected, *, diagonal):
    """Leave-one-out control variates, with a two-sided residual for the trace."""
    samples = []
    for i in range(int(probes.shape[1])):
        q = basis @ projectors[i]
        if diagonal:
            remainder = images[:, i] - q @ (kernels.conj(basis).T @ images[:, i])
            exact = kernels.sum(q * kernels.conj(projected), axis=1)
            sample = exact + kernels.conj(probes[:, i]) * remainder
        else:
            exact = kernels.sum(kernels.conj(q) * projected)
            coordinates = projectors[i] @ (kernels.conj(basis).T @ probes[:, i])
            residual = probes[:, i] - basis @ coordinates
            residual_image = images[:, i] - projected @ coordinates
            sample = exact + kernels.sum(kernels.conj(residual) * residual_image)
        samples.append(sample)
    return kernels.concatenate(tuple(sample[..., None] for sample in samples), axis=-1)


@reduction(
    Trace, method=XTrace, proof="Structax.Estimators.projected_trace", reference=XTRACE_REFERENCE
)
def trace_xtrace(a: Operator, method: XTrace, key: Array) -> Array:
    """Estimate tr A from exchangeable leave-one-out range projectors."""
    if complete_sketch(a, method):
        return complete_estimate(a, method, key, diagonal=False)
    probes, images, basis, projectors = exchangeable_sketch(a, method, key)
    return exchangeable_mean(
        exchangeable_samples(
            probes,
            images,
            basis,
            projectors,
            operator_product(a, method)(basis),
            diagonal=False,
        ),
    )


@reduction(
    DiagonalEntries,
    method=XDiag,
    proof="Structax.Estimators.control_variate",
    reference=XTRACE_REFERENCE,
)
def diagonal_xdiag(a: Operator, method: XDiag, key: Array, offset: int) -> Array:
    """Estimate diag A from exchangeable leave-one-out range projectors."""
    if offset != 0:
        raise Unsupported("XDiag estimates the main diagonal; use Hutchinson for offset diagonals")
    if a.shape[0] != a.shape[1]:
        raise Unsupported("XDiag needs a square operator; use Hutchinson for rectangular diagonals")
    if complete_sketch(a, method):
        return complete_estimate(a, method, key, diagonal=True)
    probes, images, basis, projectors = exchangeable_sketch(a, method, key)
    adjoint = a if hermitian in properties_of(a) else a.H
    return exchangeable_mean(
        exchangeable_samples(
            probes,
            images,
            basis,
            projectors,
            operator_product(adjoint, method)(basis),
            diagonal=True,
        ),
    )
