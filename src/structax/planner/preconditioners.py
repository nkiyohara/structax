"""Approximations for named preconditioners and `preconditioner="auto"`.

A preconditioner is an operator M close to K whose inverse has an exact plan. Choosing
one is not an equality between expressions, so it is not a rule: it lives here, on the
planner side. With a resource context, candidates are ranked by estimated setup
and repeated inverse work, optionally priced by the target profile. Each trial must
meet the method's structural requirement and have an exact `inv(M) @ r` plan within
the limits; when none does, the iteration runs without one. `explain` names the chosen
factory and the reasons earlier candidates were skipped.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from itertools import groupby
from math import log2

import numpy as np

from .. import kernels
from ..backends import backend_of
from ..checks import tolerance
from ..errors import Unsupported
from ..fields import literal_one, map_nodes
from ..ir import ask, guard, require
from ..ir.trace import current
from ..limits import ExecutionCost, Limits, price_cost
from ..methods import Nystrom, PivotedCholesky
from ..operators import (
    Circulant,
    Operator,
    Sum,
    Toeplitz,
    circulant,
    dense,
    diag,
    identity,
    inv,
)
from ..preconditioning import (
    block_jacobi_preconditioner,
    incomplete_cholesky_preconditioner,
    kronecker_nearest_preconditioner,
    toeplitz_circulant_column,
)
from ..properties import Property, assume, positive_definite, positive_semidefinite
from ..queries import apply, diagonal, working_precision
from ..result import Status
from .structure import separate_inputs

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
        raise Unsupported("pass key=... to stx.preconditioning.Nystrom to draw its sketch")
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
    violated = require(consistent, Status.VIOLATED)
    resolved = require(kernels.all(kernels.isfinite(correction)))
    basis = dense(vectors)
    eye = identity(n, dtype=omega.dtype)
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
    violated = require(consistent, Status.VIOLATED)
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
    resolved = require(
        (shift > 0) & kernels.isfinite(remainder) & kernels.all(kernels.isfinite(values))
    )
    eye, basis = identity(n, dtype=entries.dtype), dense(vectors)
    shift = guard(shift, violated, resolved)
    inverse = (eye + basis @ diag(guard(-update / values, violated, resolved)) @ basis.H) * (
        1 / shift
    )
    return inv(assume(inverse, positive_definite))


def strang(a: Operator) -> Operator | None:
    """For a Toeplitz matrix, the circulant that keeps its central diagonals (G. Strang,
    Stud. Appl. Math. 74, 1986)."""
    if not isinstance(a, Toeplitz):
        return None
    column = toeplitz_circulant_column(a, kind="strang")
    return a.in_orientation(circulant(column))


def chan(a: Operator, *, source_properties: frozenset[Property] = frozenset()) -> Operator | None:
    """For a Toeplitz matrix, the circulant nearest in the Frobenius norm (T. F. Chan,
    SIAM J. Sci. Stat. Comput. 9, 1988). It is the average of the cyclic unitary
    conjugates of the input, so it is positive definite when the input is."""
    if not isinstance(a, Toeplitz):
        return None
    column = toeplitz_circulant_column(a, kind="chan")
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
        structure, _ = separate_inputs(term, backend="numpy")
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
    definite too."""
    if a.shape[0] != a.shape[1]:
        return None
    return diag(ask(diagonal(a)), *source_properties.intersection((positive_definite,)))


def block_jacobi(a, *, source_properties=frozenset()):
    """Stored diagonal blocks, with inherited positive-definite promises."""
    from ..operators import Block, BlockDiagonal
    from ..structures.block_bands.operators import BlockBanded

    if not isinstance(a, (Block, BlockDiagonal, BlockBanded)):
        return None
    return block_jacobi_preconditioner(assume(a, *source_properties))


def nearest_kronecker(a, *, source_properties=frozenset()):
    """Thin nearest-product approximation for compatible Kronecker summands."""
    from ..operators import Kronecker

    if not isinstance(a, Sum) or not all(isinstance(t, Kronecker) for t in a.terms):
        return None
    try:
        return kronecker_nearest_preconditioner(a)
    except (TypeError, ValueError):
        return None


def incomplete_cholesky(a, *, source_properties=frozenset()):
    """Zero-fill factorization on a declared positive-definite sparse pattern."""
    from ..operators import Banded
    from ..structures.sparse_direct.analysis import StaticSparse

    if positive_definite not in source_properties or not isinstance(a, (Banded, StaticSparse)):
        return None
    return incomplete_cholesky_preconditioner(a)


AUTOMATIC: Sequence[Factory] = (
    chan,
    leading_terms,
    jacobi,
    block_jacobi,
    nearest_kronecker,
    incomplete_cholesky,
)
"""The candidate factories for automatic preconditioning."""


def choose(
    a: Operator,
    accept: Callable[[Factory, Operator], bool],
    *,
    source_properties=frozenset(),
    limits: Limits | None = None,
    iterations: int | None = None,
    providers=(),
) -> tuple[Factory, Operator] | None:
    """The least estimated-work admissible factory, or None.

    The iteration budget prices setup plus at least one solve for each candidate.
    `accept` remains responsible for proving requirements and compiling an
    exact inverse within the limits. Equal structural terms stay together.
    """
    if a.shape[0] != a.shape[1]:
        return None
    n = int(a.shape[0])
    count = 10 * n if iterations is None else iterations
    if isinstance(count, bool) or not isinstance(count, int) or count < 0 or (n and count == 0):
        raise ValueError("iterations must be a positive integer")
    # Empty systems have a zero default budget but still need a setup price.
    count = max(count, 1)
    limits = limits or Limits()
    trials = []
    for rule in providers:
        if not rule.matches(a, budget=limits.search_budget):
            continue
        required = (rule.when,) if isinstance(rule.when, Property) else rule.when
        if not set(required) <= source_properties:
            continue
        try:
            candidate = rule.invoke(a)
        except Unsupported:
            continue
        if candidate is not None:
            price = _price_work(_inverse_work(candidate), a, count, limits)
            trials.append((price, rule.body, candidate))
    for factory in AUTOMATIC:
        if factory is leading_terms:
            if not isinstance(a, Sum):
                continue
            for candidate in _prefixes(a):
                estimate = _price_work(_inverse_work(candidate), a, count, limits)
                trials.append((estimate, factory, candidate))
        else:
            estimate = estimated_work(a, factory, count, limits)[0]
            trials.append((estimate, factory, None))
    # Rank structured preconditioners ahead of scalar diagonal fallback, then by
    # estimated work. Stable ties retain the canonical structural grouping.
    trials.sort(key=lambda trial: (1 if trial[1] is jacobi else 0, trial[0], trial[1].__name__))
    for _, factory, candidate in trials:
        if candidate is None:
            candidate = factory(a, source_properties=source_properties)
        if candidate is not None and accept(factory, candidate):
            return factory, candidate
    return None


def estimated_work(a, factory, iterations, limits):
    """Estimate setup plus repeated inverse applications from stored structure.

    Exact feasibility remains the caller's trial compilation: it enforces form,
    peak memory and work limits. These estimates only order those trials and do
    not infer convergence from uninspected array values. The same iteration
    budget is charged to each candidate. Target profiles price arithmetic and
    logical traffic separately.
    """
    n = int(a.shape[0])
    if factory is jacobi:
        if isinstance(a, (Toeplitz, Circulant)):
            return float("inf"), factory.__name__
        setup, step, storage, instructions = _diagonal_work(a) + n, n, n, 3
    elif factory is chan and isinstance(a, Toeplitz):
        setup, step, storage, instructions = (
            4 * n + 5 * n * log2(max(n, 2)),
            10 * n * log2(max(n, 2)),
            3 * n,
            9,
        )
    elif factory is leading_terms and isinstance(a, Sum):
        candidate = leading_terms(a)
        if candidate is None:
            return float("inf"), factory.__name__
        setup, step, storage, instructions = _inverse_work(candidate)
    elif factory is block_jacobi:
        from ..operators import Block, BlockDiagonal
        from ..structures.block_bands.operators import BlockBanded

        if isinstance(a, BlockBanded):
            width = int(a.bands[0].shape[1])
            blocks = int(a.blocks[0])
            return _price_work(
                (blocks * width**3 / 3, 2 * n * width, n * width, 3 * blocks), a, iterations, limits
            ), factory.__name__
        if isinstance(a, BlockDiagonal):
            parts = a.blocks
        elif isinstance(a, Block) and len(a.rows) == len(a.rows[0]):
            parts = tuple(row[i] for i, row in enumerate(a.rows))
        else:
            return float("inf"), factory.__name__
        costs = tuple(_inverse_work(part) for part in parts)
        setup, step, storage, instructions = tuple(sum(c[i] for c in costs) for i in range(4))
    elif factory is incomplete_cholesky:
        from ..operators import Banded
        from ..structures.sparse_direct.analysis import StaticSparse

        if isinstance(a, Banded):
            width = max((abs(o) for o in a.offsets), default=0) + 1
            nnz = sum(int(b.shape[0]) for b in a.bands)
        elif isinstance(a, StaticSparse):
            nnz = len(a.rows)
            width = max((sum(row == i for row in a.rows) for i in range(n)), default=0)
        else:
            return float("inf"), factory.__name__
        setup, step, storage, instructions = nnz * width, 2 * nnz, nnz, n
    elif factory is nearest_kronecker:
        from ..operators import Kronecker

        if not isinstance(a, Sum) or not all(
            isinstance(t, Kronecker) and len(t.factors) == 2 for t in a.terms
        ):
            return float("inf"), factory.__name__
        sizes = tuple(int(f.shape[0]) for f in a.terms[0].factors)
        terms = len(a.terms)
        storage = sum(d * d for d in sizes) * terms
        setup = storage * terms + terms**3 + sum(d**3 / 3 for d in sizes)
        step, instructions = 2 * n * sum(sizes), 12
    else:
        return float("inf"), factory.__name__
    return _price_work(
        (setup, step, storage, instructions), a, iterations, limits
    ), factory.__name__


def _price_work(work, a, iterations, limits):
    setup, step, storage, instructions = work
    flops = setup + iterations * step
    dtype = working_precision(a)
    if not isinstance(dtype, np.dtype):
        try:
            dtype = current().dtype(dtype)
        except LookupError:
            real = backend_of().default_dtype
            dtype = np.result_type(real, np.complex64) if dtype == "complex" else real
    itemsize = np.dtype(dtype).itemsize
    traffic = itemsize * storage * (1 + iterations)
    return (
        price_cost(
            limits.cost_model, ExecutionCost(flops, traffic, instructions * (1 + iterations))
        )
        if limits.cost_model is not None
        else flops
    )


def _inverse_work(a):
    """Setup, solve flops, retained entries and instruction count for a trial."""
    declared = a.direct_cost("solve")
    if declared is not None:
        setup = declared.factor
        steps = tuple(declared.queries.values())
        return (
            int(setup.flops),
            sum(int(w.flops) for w in steps),
            int(setup.stored_entries) + sum(int(w.stored_entries) for w in steps),
            1 + len(steps),
        )
    from ..operators import (
        Banded,
        BlockDiagonal,
        Circulant,
        Diagonal,
        Identity,
        Kronecker,
        Triangular,
    )

    n = int(a.shape[0])
    if isinstance(a, Identity):
        return 0, 0, 0, 0
    if isinstance(a, Diagonal):
        return n, n, n, 2
    if isinstance(a, Triangular):
        return 0, n * n, n * (n + 1) // 2, 1
    if isinstance(a, Circulant):
        transform = 5 * n * log2(max(n, 2))
        return transform, 2 * transform + n, 3 * n, 4
    if isinstance(a, Toeplitz):
        return 0, 4 * n * n, 4 * n, n
    if isinstance(a, Banded):
        width = max((abs(o) for o in a.offsets), default=0) + 1
        return n * width * width, 4 * n * width, n * width, 3
    if isinstance(a, BlockDiagonal):
        costs = tuple(_inverse_work(part) for part in a.blocks)
        return tuple(sum(c[i] for c in costs) for i in range(4))
    if isinstance(a, Kronecker):
        costs = tuple(_inverse_work(part) for part in a.factors)
        return (
            sum(c[0] for c in costs),
            sum(
                c[1] * n // max(1, int(part.shape[0]))
                for c, part in zip(costs, a.factors, strict=True)
            ),
            sum(c[2] for c in costs),
            sum(c[3] for c in costs),
        )
    return n**3 / 3, 2 * n**2, n**2, 3


def _diagonal_work(a):
    """Read or contract a diagonal, including the work of composite operands."""
    from ..operators import Block, BlockDiagonal, Kronecker, Product

    n = min(map(int, a.shape))
    if isinstance(a, Sum):
        return sum(_diagonal_work(t) for t in a.terms) + 2 * n * len(a.terms)
    if isinstance(a, Kronecker):
        return sum(_diagonal_work(t) for t in a.factors) + n * len(a.factors)
    if isinstance(a, BlockDiagonal):
        return sum(_diagonal_work(t) for t in a.blocks)
    if isinstance(a, Block) and len(a.rows) == len(a.rows[0]):
        return sum(_diagonal_work(row[i]) for i, row in enumerate(a.rows))
    if isinstance(a, Product):
        # Close the outer row/column contraction without forming the product.
        width = int(a.factors[0].shape[1])
        middle = sum(int(t.shape[0]) * int(t.shape[1]) for t in a.factors[1:-1])
        return 2 * n * (width + middle)
    return n
