"""Approximations for named preconditioners and `preconditioner="auto"`.

A preconditioner is an operator M close to K whose inverse has an exact plan. Choosing
one is not an equality between expressions, so it is not a rule: it lives here, on the
planner side, as an ordered list of factories. For a query whose method asks for
"auto", the planner tries each factory in order and keeps the first M that meets the
method's requirement, shown from structure and promises, and whose `inv(M) @ r` plans
within the limits; when none does, the iteration runs without one. `explain` names the
factory chosen and why each one before it was skipped.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from itertools import groupby

import numpy as np

from .. import kernels
from ..answers import Status
from ..checks import tolerance
from ..errors import Unsupported
from ..fields import literal_one, map_nodes
from ..ir import ask, check, guard
from ..methods import Nystrom, PivotedCholesky
from ..operators import Operator, Sum, Toeplitz, circulant, dense, diag, identity, inv
from ..properties import Property, assume, positive_definite, positive_semidefinite
from ..queries import apply, diagonal, working_precision
from .structure import split

Factory = Callable[[Operator], Operator | None]
"""A function from a coefficient to an approximation of it, or `None` when it does not
apply to that coefficient."""


@dataclass(frozen=True)
class PreconditionerChoice:
    name: str | None
    skipped: tuple[str, ...] = ()
    requires: Property | None = None
    reference: str | None = None

    @property
    def factory(self):
        return f"{self.name}, {self.reference}" if self.reference else self.name


def nystrom(a: Operator, method: Nystrom, *, source_properties: frozenset[Property]) -> Operator:
    """The inverse preconditioner from Algorithm 2.1 and Eq. (5.3) of Frangella,
    Tropp and Udell, SIAM J. Matrix Anal. Appl. 44 (2023), expressed as a solve.
    """
    n = int(a.shape[0])
    rank = int(method.rank)
    if method.key is None:
        raise Unsupported("pass key=... to sx.Nystrom to draw its sketch")
    if a.shape[0] != a.shape[1] or rank >= n:
        raise Unsupported(f"Nystrom rank must be smaller than the square operator's order {n}")
    if positive_semidefinite not in source_properties:
        raise Unsupported("Nystrom needs a positive semidefinite coefficient")

    omega, _ = kernels.qr(kernels.normal(method.key, shape=(n, rank), dtype=working_precision(a)))
    sketch = ask(apply(a, omega))
    scale = kernels.max(kernels.abs(sketch))
    scale = kernels.where(scale > 0, scale, 1)
    sketch = sketch / scale
    magnitudes = kernels.abs(sketch)
    eps = np.finfo(magnitudes.dtype).eps
    jitter = float(8 * eps) * kernels.maximum(kernels.sqrt(kernels.sum(magnitudes * magnitudes)), 1)
    gram = kernels.conj(omega).T @ sketch
    adjoint = kernels.conj(gram).T
    hermitian_gram = (gram + adjoint) / 2
    chol = kernels.cholesky(hermitian_gram + jitter * kernels.eye(n=rank, dtype=omega.dtype))
    shifted = sketch + jitter * omega
    normalized = kernels.solve_triangular(chol, kernels.conj(shifted).T, lower=True)
    vectors, singular, _ = kernels.svd(kernels.conj(normalized).T)
    eigenvalues = kernels.maximum(singular * singular - jitter, 0)

    # In the sketched subspace the inverse scales by (lambda_min + shift) / (lambda + shift).
    # Floor the shift at the rounding scale so the correction to I stays greater than -1.
    shift = kernels.maximum(jitter, float(8 * eps) * eigenvalues[0])
    if method.shift is not None:
        shift = kernels.maximum(shift, float(method.shift) / scale)
    values = eigenvalues + shift
    correction = (eigenvalues[-1] - eigenvalues) / values
    # A failed projected check refutes the promise. Passing only tests the sketched subspace.
    scale_gram = kernels.maximum(kernels.max(kernels.abs(gram)), 1)
    hermitian = kernels.max(kernels.abs(gram - adjoint)) <= tolerance(n, gram.dtype) * scale_gram
    projected_psd = hermitian & kernels.all(kernels.isfinite(chol))
    consistent = kernels.where(kernels.all(kernels.isfinite(gram)), projected_psd, True)
    violated = check(consistent, Status.VIOLATED)
    resolved = check(kernels.all(kernels.isfinite(correction)))
    basis = dense(vectors)
    eye = identity(n, omega.dtype)
    inverse = eye + basis @ diag(guard(correction, violated, resolved)) @ basis.H
    return inv(assume(inverse, positive_definite))


def pivoted_cholesky(
    a: Operator, method: PivotedCholesky, *, source_properties: frozenset[Property]
) -> Operator:
    """Harbrecht, Peters and Schneider's partial Cholesky factor of a PSD operator."""
    n, rank = int(a.shape[0]), int(method.rank)
    if a.shape[0] != a.shape[1] or rank >= n:
        raise Unsupported(
            f"PivotedCholesky rank must be smaller than the square operator's order {n}"
        )
    if positive_semidefinite not in source_properties:
        raise Unsupported("PivotedCholesky needs a positive semidefinite coefficient")

    entries = kernels.astype(ask(diagonal(a)), dtype=working_precision(a))
    # Use the actual adjoint to check the sampled rows even when A was promised Hermitian.
    adjoint = map_nodes(a, lambda part: replace(part, properties=frozenset())).H
    factor, remainder, consistent = kernels.pivoted_cholesky(
        lambda unit: (ask(apply(a, unit)), ask(apply(adjoint, unit))), entries, rank=rank
    )
    violated = check(consistent, Status.VIOLATED)
    scale = kernels.max(kernels.abs(entries))
    eps = float(np.finfo(scale.dtype).eps)
    shift = (
        kernels.maximum(remainder, eps**0.5 * kernels.where(scale > 0, scale, 1))
        if method.shift is None
        else kernels.constant(value=float(method.shift), dtype=scale.dtype)
    )
    # Diagonalize only the thin factor. The spectral form evaluates the Woodbury
    # inverse and the determinant lemma without asking to form even a small dense goal.
    vectors, singular, _ = kernels.svd(factor)
    update = singular * singular
    values = shift + update
    resolved = check(
        (shift > 0) & kernels.isfinite(remainder) & kernels.all(kernels.isfinite(values))
    )
    eye, basis = identity(n, entries.dtype), dense(vectors)
    shift = guard(shift, violated, resolved)
    inverse = (eye + basis @ diag(guard(-update / values, violated, resolved)) @ basis.H) * (
        1 / shift
    )
    return inv(assume(inverse, positive_definite))


def _off_diagonals(a):
    lower = kernels.pad(a.column[1:], after=a.n - a.column.shape[0])
    if a.row is None:
        return lower, kernels.conj(lower)
    return lower, kernels.pad(a.row[1:], after=a.n - a.row.shape[0])


def strang(a: Operator) -> Operator | None:
    """For a Toeplitz matrix, the circulant that keeps its central diagonals (G. Strang,
    Stud. Appl. Math. 74, 1986)."""
    if not isinstance(a, Toeplitz):
        return None
    lower, upper = _off_diagonals(a)
    n = int(a.n)
    half = (n - 1) // 2
    # Leave the tied diagonal at n/2 zero for even order.
    middle = kernels.pad(lower[:half], after=int(n % 2 == 0))
    column = kernels.concatenate((a.column[:1], middle, kernels.flip(upper[:half])))
    return a.in_orientation(circulant(column))


def chan(a: Operator, *, source_properties: frozenset[Property] = frozenset()) -> Operator | None:
    """For a Toeplitz matrix, the circulant nearest in the Frobenius norm (T. F. Chan,
    SIAM J. Sci. Stat. Comput. 9, 1988). It is the average of the cyclic unitary
    conjugates of the input, so it is positive definite when the input is
    (Structax.Preconditioners.chan_posDef)."""
    if not isinstance(a, Toeplitz):
        return None
    lower, upper = _off_diagonals(a)
    n = int(a.n)
    # Offset k occurs n-k times below the diagonal and k times across the wrap.
    counts = n - kernels.arange(a.column, n=a.n)[1:]
    fractional = a.dtype.kind in "fc"
    dtype = np.result_type(a.dtype, np.float32) if fractional else "real"
    weights = kernels.astype(counts, dtype=dtype) / n
    off_diagonals = weights * lower + kernels.flip(weights * upper)
    if fractional and dtype != a.dtype:
        off_diagonals = kernels.astype(off_diagonals, dtype=a.dtype)
    column = kernels.concatenate((a.column[:1], off_diagonals))
    guarantees = source_properties.intersection((positive_definite,))
    return a.in_orientation(circulant(column, *guarantees))


def _structural_order(value):
    """A deterministic order without object addresses or unordered-set reprs."""
    kind = type(value)
    tag = (kind.__module__, kind.__qualname__)
    if is_dataclass(value) and not isinstance(value, type):
        content = tuple((f.name, _structural_order(getattr(value, f.name))) for f in fields(value))
    elif isinstance(value, (tuple, list)):
        content = tuple(map(_structural_order, value))
    elif isinstance(value, (set, frozenset)):
        content = tuple(sorted(map(_structural_order, value)))
    elif isinstance(value, dict):
        content = tuple(
            sorted((_structural_order(k), _structural_order(v)) for k, v in value.items())
        )
    elif isinstance(value, type) or callable(value):
        content = (getattr(value, "__module__", ""), getattr(value, "__qualname__", ""))
    elif value is None or isinstance(value, (str, bool, int, float, complex, np.dtype)):
        content = (str(value),)
    else:
        # Unknown static descriptors tie rather than acquire an address-based order.
        content = ()
    return tag, content


def _ordered_terms(a):
    """Order by structure only, never by values or input-slot discovery order."""

    def key(pair):
        weight, term = pair
        structure, _ = split(term, backend="numpy")
        # Equal structures remain a group: a prefix must never arbitrarily pick
        # one of several indistinguishable operands.
        return _structural_order(structure.tree)

    return tuple(
        tuple(group)
        for _, group in groupby(sorted(zip(a.weights, a.terms, strict=True), key=key), key=key)
    )


def _prefixes(a):
    groups = _ordered_terms(a)
    for count in range(len(groups) - 1, 0, -1):
        pairs = tuple(pair for group in groups[:count] for pair in group)
        weights, terms = zip(*pairs, strict=True)
        ordered = Sum(weights, terms)
        yield _prefix(ordered, len(terms))


def _prefix(a, count):
    if count == 1:
        term, weight = a.terms[0], a.weights[0]
        return term if literal_one(weight) else term * weight
    return Sum(a.weights[:count], a.terms[:count])


def leading_terms(a: Operator) -> Operator | None:
    """The longest proper structural prefix, preserving weights and tied groups."""
    if isinstance(a, Sum) and len(a.terms) > 1:
        return next(_prefixes(a), None)
    return None


def jacobi(a: Operator, *, source_properties: frozenset[Property] = frozenset()) -> Operator | None:
    """The diagonal of the coefficient, when it has a structured exact plan. A positive
    definite coefficient has positive diagonal entries, so this diagonal is positive
    definite too (Structax.Preconditioners.jacobi_posDef)."""
    if a.shape[0] != a.shape[1]:
        return None
    return diag(ask(diagonal(a)), *source_properties.intersection((positive_definite,)))


AUTOMATIC: Sequence[Factory] = (chan, leading_terms, jacobi)
"""The factories tried for "auto", in order."""


def choose(
    a: Operator, accept: Callable[[Factory, Operator], bool], *, source_properties=frozenset()
) -> tuple[Factory, Operator] | None:
    """The first factory and approximation that `accept` admits, or `None`.

    Structural prefixes are tried longest first, keeping equal structures together.
    """
    if a.shape[0] != a.shape[1]:
        return None
    for factory in AUTOMATIC:
        if factory is leading_terms:
            if not isinstance(a, Sum):
                continue
            candidates = _prefixes(a)
        else:
            candidates = (factory(a, source_properties=source_properties),)
        for candidate in candidates:
            if candidate is not None and accept(factory, candidate):
                return factory, candidate
    return None
