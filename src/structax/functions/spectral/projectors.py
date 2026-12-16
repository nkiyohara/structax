"""Orthogonal projectors onto isolated spectral subspaces of Hermitian operators."""

from dataclasses import replace
from functools import partial, reduce
from math import isfinite
from numbers import Integral, Real
from operator import and_, matmul
from typing import Any, NamedTuple

from ... import checks, kernels
from ...calculus import derivatives, norms, tangents
from ...calculus.derivatives import operator_variation
from ...calculus.lowrank import thin_parts
from ...calculus.spectral import singular_parts
from ...errors import Unsupported
from ...ir import ask, guard, require, verify_promise
from ...methods import LOBPCG, Arnoldi, Method
from ...operators import (
    Array,
    Dense,
    Diagonal,
    FixedExpression,
    Operator,
    Orthonormal,
    Product,
    ProjectorVariation,
    RitzProjector,
    SpectralProjector,
    Sum,
    diag,
    identity,
    operators_in,
    orthonormal,
)
from ...operators.expressions import ActionVariation
from ...properties import hermitian, implied, positive_semidefinite, require_operator, unitary
from ...queries import (
    Apply,
    DenseEntries,
    DiagonalEntries,
    Entries,
    Norm,
    QuadraticForm,
    Query,
    Trace,
    apply,
    diagonal,
    is_square,
    real_dtype,
    require_method,
    working_precision,
)
from ...result import Status
from ...rules import forms as factored_forms
from ...rules.core import (
    Pullback,
    derivative,
    fact,
    factorization,
    properties_of,
    reduction,
    tangent,
)
from ...rules.forwarding import as_original, forward_query
from ._common import (
    _action,
    _adjoint,
    _at_two_scales,
    _binary_exponent,
    _entered,
    _has_adjoint,
    _headroom,
    _hermitian_entries,
    _on_pair,
    _ordinary,
    _pair,
    _pair_adjoint,
    _rescaled,
    _scale_before_cancellation,
    _scaled,
    _scaled_image,
    _stored_entries,
    _symmetric_action,
    _weighted_product,
    matrix_array,
)
from .queries import End, _end

KATO = "T. Kato, Perturbation Theory for Linear Operators, 1995, §II.4"
FUNCTION = "Structax.Functions.of_eigen"
VARIATION = "Structax.Derivatives.function"


def _selected_interval(interval):
    try:
        lower, upper = interval
    except (TypeError, ValueError):
        raise ValueError("interval must be a pair (lower, upper)") from None
    for bound in (lower, upper):
        if isinstance(bound, bool) or not isinstance(bound, Real):
            raise TypeError("interval endpoints must be real numbers")
    lower, upper = float(lower), float(upper)
    if not lower < upper:
        raise ValueError("interval needs lower < upper")
    return lower, upper


def _selected_rank(rank, n):
    if isinstance(rank, bool) or not isinstance(rank, Integral):
        raise ValueError("rank must be an integer")
    if not 0 <= rank <= n:
        raise ValueError(f"rank must be between 0 and {n}")
    return int(rank)


def spectral_projector(
    a: Operator,
    *,
    interval: tuple[float, float] | None = None,
    rank: int | None = None,
    which: End = "largest",
    method: Method | None = None,
    start: Array | None = None,
    separation: float | None = None,
) -> Operator:
    """The orthogonal projector P onto selected eigenspaces of a Hermitian operator.

    P is a lazy operator. Its queries share one eigendecomposition and never form P
    as a matrix unless its entries are asked for. P depends only on the selected
    eigenspaces, so repeated eigenvalues are allowed inside the selection and
    outside it. They may not be split by it.

    Give exactly one of `interval` and `rank`:

    - ``interval=(lower, upper)`` selects every eigenvalue with lower ≤ λ < upper.
      An infinite endpoint selects a half-line.
    - ``rank=k`` selects the k algebraically largest eigenvalues, counted with
      multiplicity, or the k smallest with ``which="smallest"``.

    A selection is answered only when it is separated from the rest of the spectrum.
    With n rows and unit roundoff ε, an eigenvalue closer than 8 n ε ‖A‖₂ to a finite
    endpoint, or a gap no larger than that at a rank cut, gives status
    ``UNRESOLVED`` with NaN values and derivatives. For a sum of operators, the norms of
    the terms take the place of ‖A‖₂, since eigenvalues that remain after a cancellation
    keep the rounding error of the terms. The inclusion of `lower` states the definition.
    Place endpoints inside spectral gaps.

    First derivatives solve the Sylvester equation between the selected and unselected
    subspaces. They use no eigenvector derivative, so they hold at repeated eigenvalues.
    They grow in proportion to the inverse of the gap at the selection's boundary.

    With a method, P = V Vᴴ is realized from products with `a` alone. It carries an
    error bound in place of an identity, under a premise that you supply. The premise is
    that at most k eigenvalues lie on the selected side of `separation`. Let δ be the
    distance from `separation` to the nearest of the k Ritz values Θ. The error of P is
    then at most ‖A V − V Θ‖/δ in norm (Davis and Kahan, 1970), and an answer is ``OK``
    only if this is within the method's `rtol`. The diagnostics report the residual as
    `residual_norm` and the bound as `error_indicator`. The iteration cannot prove the
    premise. It reports ``VIOLATED`` if a further Ritz value refutes it, so `start`
    needs at least k + 1 columns. Derivatives cover products that contain P as a factor
    and the trace, norm, main diagonal, quadratic forms and dense entries of P.

    Args:
        a: A square operator that carries or implies the `stx.hermitian` promise. Stored
            entries are compared with their adjoints pair by pair, and other operators
            through products with A and Aᴴ. A refuted promise gives ``VIOLATED``. The plan
            lists the promise as relied on where only part of A was compared: for an
            iterative projector of an operator without stored entries, and for a
            `stx.linear` map without `adjoint`, which one fixed vector tests in place
            of Aᴴ. A low-rank product needs `adjoint` for each such factor.
        interval: Keyword-only. Real endpoints ``(lower, upper)`` with lower < upper.
        rank: Keyword-only. The number of selected eigenvalues.
        which: The end of the spectrum that `rank` counts from, ``"largest"`` or
            ``"smallest"``.
        method: `stx.LOBPCG` or `stx.Arnoldi` for a matrix-free projector with a
            `rank`. By default P is exact up to rounding.
        start: With a method, an ``(n, m)`` array with m > k whose columns span the
            starting subspace.
        separation: With a method, a real number between the selected eigenvalues and
            the others.

    Returns:
        A lazy Hermitian operator with the shape of `a`.

    Raises:
        ValueError: If the selection, or the arguments for a method, are incomplete or
            inconsistent.

    Examples:
        >>> A = stx.dense(np.array([[2.0, 1.0], [1.0, 2.0]]), stx.hermitian)
        >>> P = stx.spectral_projector(A, interval=(2.0, 4.0))
        >>> x = np.array([1.0, 0.0])
        >>> image, rank = stx.compute((P @ x, stx.trace(P)))
        >>> print(np.round(image, 4), np.round(rank, 4))
        [0.5 0.5] 1.0
        >>> Q = stx.spectral_projector(
        ...     A, rank=1, method=stx.LOBPCG(), start=np.eye(2), separation=2.0
        ... )
        >>> print(np.round(stx.compute(Q @ x), 4))
        [0.5 0.5]
    """
    require_operator("spectral_projector", a)
    require_method("spectral_projector", method)
    is_square(a)
    _end(which)
    if (interval is None) == (rank is None):
        raise ValueError("give exactly one of interval and rank")
    if method is None and (start is not None or separation is not None):
        raise ValueError("start and separation apply to a method, such as stx.LOBPCG()")
    if interval is not None:
        if which != "largest":
            raise ValueError("which applies to rank, not to interval")
        if method is not None:
            raise ValueError("an iterative projector needs rank, not interval")
        return SpectralProjector(a, interval=_selected_interval(interval))
    rank = _selected_rank(rank, int(a.shape[0]))
    if method is None:
        return SpectralProjector(a, rank=rank, which=which)
    return _iterative_projector(a, rank, which, method, start, separation)


def _iterative_projector(a, rank, which, method, start, separation):
    if not isinstance(method, (LOBPCG, Arnoldi)):
        raise ValueError("an iterative projector needs stx.LOBPCG() or stx.Arnoldi()")
    if start is None or separation is None:
        raise ValueError("an iterative projector needs start= and separation=")
    n = int(a.shape[0])
    if not 1 <= rank < n:
        raise ValueError(f"an iterative projector needs a rank between 1 and {n - 1}")
    shape = getattr(start, "shape", None)
    if shape is None or len(shape) != 2 or int(shape[0]) != n or not rank < int(shape[1]) <= n:
        raise ValueError(f"start must be an array with {n} rows and {rank + 1} to {n} columns")
    if isinstance(separation, bool) or not isinstance(separation, Real):
        raise TypeError("separation must be a real number")
    if not isfinite(separation):
        raise ValueError("separation must be finite")
    return RitzProjector(a, start, method, rank=rank, separation=float(separation), which=which)


class _Spectrum(NamedTuple):
    """A = B diag(values) Bᴴ and P = null I + B diag(selected - null) Bᴴ.

    A complete basis has null = 0. A thin basis spans the range of A, and null says
    whether the kernel of A is selected.
    """

    basis: Operator
    values: Array
    selected: Array
    null: Array | int
    statuses: tuple

    @property
    def thin(self):
        return self.basis.shape[1] < self.basis.shape[0]

    @property
    def weights(self):
        return guard(self.selected - self.null, *self.statuses)

    @property
    def operator(self):
        core = self.basis @ diag(self.weights) @ self.basis.H
        if not self.thin:
            return core
        n = self.basis.shape[0]
        return identity(n, dtype=self.values.dtype) * guard(self.null, *self.statuses) + core


def _basis_request(a):
    """The range of a thin product lies in the range of its left factor."""
    thin = thin_parts(a.operand)
    if thin is None:
        return (factored_forms.FormRequest(a.operand, factored_forms.eigen),)
    return (factored_forms.FormRequest(thin[0], factored_forms.isometric),)


def _projector_forms(a):
    """Ask for a declared symmetry where the spectrum cannot establish it.

    A unitary eigen form with real eigenvalues and a thin product with A Q = Aᴴ Q
    are Hermitian, as the numerical checks confirm.
    """
    thin = thin_parts(a.operand) is not None
    if thin and not _has_adjoint(a.operand):
        raise Unsupported(
            "the projector of a low-rank product compares A Q with Aᴴ Q. Supply adjoint to "
            "each stx.linear factor"
        )
    known = thin or factored_forms.eigen.parts(a.operand)
    if not known and hermitian not in properties_of(a.operand):
        raise Unsupported(
            "a spectral projector needs a Hermitian operator. Declare a known symmetry "
            "with stx.assume(A, stx.hermitian)"
        )
    return _basis_request(a)


def _selection(a, values, count):
    """Select eigenvalues once the whole spectrum shows a resolved gap at each cut.

    The gap is measured against the largest eigenvalue and against the terms that the
    operand sums, since eigenvalues left by a cancellation keep the error of the terms.
    """
    n = int(values.shape[0])
    finite = kernels.all(kernels.isfinite(values))
    scale = kernels.max(kernels.abs(values)) if n else 0
    if n and not isinstance(a.operand, Dense):
        scale = kernels.maximum(scale, _scale_before_cancellation(a.operand))
        scale = as_original(scale, values.dtype)
    gap = checks.gap_tolerance(count, values.dtype) * scale
    if a.interval is not None:
        lower, upper = a.interval
        selected = (values >= lower) & (values < upper)
        resolved = reduce(
            and_,
            (
                kernels.all(kernels.abs(values - end) > gap)
                for end in a.interval
                if abs(end) != float("inf")
            ),
            True,
        )
        return selected, finite & resolved
    if a.rank in (0, n):
        return values * 0 + a.rank > 0, finite
    ordered = kernels.sort(values)
    cut = n - a.rank if a.which == "largest" else a.rank
    below, above = ordered[cut - 1], ordered[cut]
    middle = below * 0.5 + above * 0.5
    selected = values > middle if a.which == "largest" else values < middle
    return selected, finite & (above - below > gap)


def _symmetric(operand, holds):
    """Report a refuted symmetry, as a promise when the operand declares or implies one.

    The plan keeps relying on the promise where a map without `adjoint` could only refute it.
    """
    if hermitian in properties_of(operand) and _has_adjoint(operand):
        return verify_promise(hermitian, operand, holds)
    return require(holds, Status.VIOLATED)


def stored_promises(operand):
    """Compare both triangles of every stored matrix or sum declared Hermitian.

    Each pair of entries has its own scale. One large entry would otherwise hide a skew
    part that moves the small eigenvalues.
    """
    for part in dict.fromkeys(operators_in(operand)):
        if hermitian not in implied(part.properties) or not int(part.shape[0]):
            continue
        if isinstance(part, Dense):
            finite = kernels.all(kernels.isfinite(part.matrix))
            symmetric = checks.hermitian_pairs(part.matrix)
        elif isinstance(part, Diagonal):
            finite = kernels.all(kernels.isfinite(part.values))
            symmetric = _real_entries(part.values, int(part.shape[0]))
        elif isinstance(part, Sum) and (stored := _stored_entries(part, working_precision(part))):
            finite = kernels.all(kernels.isfinite(stored[0]))
            symmetric = _hermitian_entries(*stored)
        else:
            continue
        yield verify_promise(hermitian, part, symmetric | ~finite)
        yield require(finite)


def _real_entries(values, n):
    rounding = checks.structure_tolerance(n, values.dtype) * kernels.abs(values)
    return kernels.all(kernels.abs(kernels.imag(values)) <= rounding)


def _complete_spectrum(a, form, *, check):
    operand = a.operand
    basis, middle = factored_forms.eigen.parts(form)
    if unitary not in properties_of(basis):
        raise Unsupported("a spectral projector needs a unitary eigenbasis")
    values = ask(diagonal(middle))
    n = int(a.shape[0])
    statuses = []
    real = as_original(values, real_dtype(a))
    if check and n:
        statuses.extend(stored_promises(operand))
        finite = kernels.all(kernels.isfinite(values))
        if values.dtype.kind == "c":
            if factored_forms.diagonal_expression(operand):
                on_axis = _real_entries(values, n)
            else:
                scale = kernels.max(kernels.abs(values))
                rounding = checks.structure_tolerance(n, values.dtype) * scale
                on_axis = kernels.all(kernels.abs(kernels.imag(values)) <= rounding)
            statuses.append(_symmetric(operand, on_axis | ~finite))
        if (
            isinstance(basis, Orthonormal)
            and not isinstance(operand, Dense)
            and hermitian in implied(operand.properties)
        ):
            # An eigendecomposition reads one triangle. Its vectors are a complete basis.
            vectors = matrix_array(basis, working_precision(a))
            statuses.append(_symmetric(operand, _symmetric_action(operand, vectors) | ~finite))
    selected, resolved = _selection(a, real, n)
    statuses.append(require(resolved))
    return _Spectrum(basis, real, kernels.astype(selected, dtype=real.dtype), 0, tuple(statuses))


def _thin_spectrum(a, form, *, check):
    """Rotate an orthonormal basis Q containing the range of A to eigenvectors of Qᴴ A Q."""
    operand = a.operand
    dtype = working_precision(a)
    parts = factored_forms.isometric.parts(form)
    q = matrix_array(singular_parts(form)[0] if parts is None else parts[0], dtype)
    n, r = map(int, q.shape)
    image = _action(operand, q)
    compressed = _adjoint(q) @ image
    values, rotation = kernels.eigh(compressed * 0.5 + _adjoint(compressed) * 0.5)
    statuses = []
    if check:
        statuses.extend(stored_promises(operand))
        finite = kernels.all(kernels.isfinite(values)) & kernels.all(kernels.isfinite(q))
        statuses.append(require(finite))
        if r:
            # A = Q Qᴴ A, so A is Hermitian exactly when A Q = Aᴴ Q.
            statuses.append(_symmetric(operand, _symmetric_action(operand, q) | ~finite))
    # Appending the kernel makes a rank selection count its zero eigenvalues.
    kernel = kernels.zeros((n - r,), dtype=values.dtype, like=values)
    selected, resolved = _selection(a, kernels.concatenate((values, kernel)), n)
    statuses.append(require(resolved))
    selected = kernels.astype(selected, dtype=values.dtype)
    null = selected[r] if r < n else 0
    return _Spectrum(orthonormal(q @ rotation), values, selected[:r], null, tuple(statuses))


def _spectrum(a, forms, *, check=True):
    read = _complete_spectrum if thin_parts(a.operand) is None else _thin_spectrum
    return read(a, forms[0], check=check)


@fact(positive_semidefinite, proof="Structax.Algebra.mul_conjTranspose_posSemidef")
def projector_is_positive_semidefinite(a: SpectralProjector):
    """An orthogonal projector satisfies P = P Pᴴ."""
    return ()


@factorization(
    factored_forms.eigen,
    where=lambda a: thin_parts(a.operand) is None,
    forms=_projector_forms,
    proof=FUNCTION,
    reference=KATO,
)
def eigen_projector(a: SpectralProjector, forms: Any) -> Operator:
    """A projector has the operand's eigenbasis and the eigenvalues zero and one."""
    return _spectrum(a, forms).operator


_READOUTS = (Apply, Trace, DiagonalEntries, QuadraticForm, Entries, DenseEntries)


def _projector_query(q):
    return q.method is None and isinstance(q.operator, SpectralProjector)


@reduction(
    Query,
    batchable=True,
    where=lambda q: (
        _projector_query(q)
        and (isinstance(q, _READOUTS) or isinstance(q, Norm) and q.ord in ("fro", 2))
    ),
    forms=_projector_forms,
    proof=FUNCTION,
    reference=KATO,
)
def projector_query(query: Query, forms: Any):
    """Answer with the indicator of the selected eigenvalues in a retained eigenbasis."""
    spectrum = _spectrum(query.operator, forms)
    if isinstance(query, (Trace, Norm)):
        value = kernels.sum(spectrum.weights) + spectrum.null * int(query.operator.shape[0])
        if isinstance(query, Norm):
            value = kernels.sqrt(
                value if query.ord == "fro" else kernels.where(value > 0, 1, value)
            )
        return as_original(value, query.output_spec(properties_of(query.operator))[1])
    return forward_query(query, spectrum.operator)


def _quotients(row_values, row_selected, values, selected):
    """(fᵢ - fⱼ)/(λᵢ - λⱼ) for an indicator f: zero unless exactly one is selected."""
    change = row_selected - selected
    across = kernels.ne(change, 0)
    return kernels.where(across, change / kernels.where(across, row_values - values, 1), 0)


def _variation_spectrum(a, forms):
    fixed, varied = a.fixed.expression, a.varied
    if type(fixed) is not type(varied):
        raise Unsupported("a projector variation needs the original projector")
    return fixed, varied, _spectrum(fixed, forms, check=False)


def _variation_forms(a):
    # The held form of an operand need not repeat its declared symmetry.
    return _basis_request(a.fixed.expression)


def _varied_headroom(fixed, varied, dtype):
    """`_headroom` where the held form of an operand can be a product for a stored matrix."""
    return _headroom(varied if isinstance(varied, Dense) else fixed, dtype)


def _variation_terms(fixed, varied, spectrum, dtype):
    """dP = Σ L (K ∘ W) R / 2^e with the eigenbasis held, as (terms, e).

    Each K is linear in dA and a pair of two scales. Each W has the quotients between a
    selected and an unselected space, formed from eigenvalues scaled to order one. A repeated
    eigenvalue inside either space has weight zero, so no eigenvector derivative appears. The
    complement of a thin basis has eigenvalue zero. An L or R of `None` is the identity.
    """
    u = matrix_array(spectrum.basis, dtype)
    inward, outward = partial(matmul, _adjoint(u)), partial(matmul, u)
    selected, exponent = spectrum.selected, _binary_exponent(spectrum.values)
    values = _rescaled(spectrum.values, -exponent)

    def entered(fixed, varied):
        scale = _varied_headroom(fixed, varied, u.dtype)
        return _entered(operator_variation(fixed, varied, _at_two_scales(u, scale)), scale)

    image = entered(fixed.operand, varied.operand)
    compressed = _on_pair(inward, image)
    quotients = _quotients(values[:, None], selected[:, None], values, selected)
    terms = [(u, compressed, quotients, _adjoint(u))]
    if spectrum.thin:
        null = _quotients(values, selected, values * 0, spectrum.null)
        adjoint_image = entered(fixed.operand.H, varied.operand.H)
        inner = adjoint_image - _on_pair(outward, _on_pair(inward, adjoint_image))
        outer = image - _on_pair(outward, compressed)
        terms.append((None, outer, null[None, :], _adjoint(u)))
        terms.append((u, _pair_adjoint(inner), null[:, None], None))
    return terms, exponent


def _variation_action(terms, exponent, vectors):
    """Σ L (K ∘ W) R X / 2^e, with a separate exponent for each component of R X."""
    vectors, total = _scaled(vectors), None
    for left, k, weights, right in terms:
        inner = vectors if right is None else _scaled_image(partial(matmul, right), vectors)
        image = _weighted_product(k, inner, -exponent, weights)
        image = image if left is None else _on_pair(partial(matmul, left), image)
        total = image if total is None else total + image
    return _ordinary(total)


def _variation_factors(terms, exponent):
    """The factors of dP = L R with the inner dimensions of the terms side by side."""
    lefts, rights = [], []
    for left, k, weights, right in terms:
        shape = tuple(map(int, k.shape[1:]))
        size = shape[0] * shape[1]
        one = _scaled(kernels.ones((1, 1), dtype=weights.dtype))
        weights = kernels.broadcast_to(weights, shape=shape)
        # Every entry is a product with one term.
        core = _weighted_product(
            kernels.reshape(k, shape=(2, size, 1)),
            one,
            -exponent[None, None],
            kernels.reshape(weights, shape=(size, 1)),
        )
        core = kernels.reshape(core, shape=(2, *shape))
        if right is None:
            lefts.append(left)
            rights.append(_ordinary(core))
        else:
            lefts.append(_ordinary(core if left is None else _on_pair(partial(matmul, left), core)))
            rights.append(right)
    return kernels.concatenate(lefts, axis=1), kernels.concatenate(rights, axis=0)


def _variation_trace(terms, exponent, rest):
    """tr(dP R) = Σ tr((K ∘ W) (Rᵢ R Lᵢ)) / 2^e."""
    total = None
    for left, k, weights, right in terms:
        if left is None:
            inner = _scaled(_adjoint(_action(rest.H, _adjoint(right))))
        elif right is None:
            inner = _scaled(_action(rest, left))
        else:
            inner = _scaled_image(partial(matmul, right), _scaled(_action(rest, left)))
        shape = tuple(map(int, k.shape[1:]))
        size = shape[0] * shape[1]
        weights = kernels.reshape(kernels.broadcast_to(weights, shape=shape), shape=(1, size))
        inner = tuple(
            (phase, *(kernels.reshape(part.T, shape=(size, 1)) for part in parts))
            for phase, *parts in inner
        )
        # The trace of a product is the product of a row and a column of entries.
        k = kernels.reshape(k, shape=(2, 1, size))
        value = _weighted_product(k, inner, -exponent, weights)
        total = value if total is None else total + value
    return _ordinary(total)[0, 0]


def _structured_variation_action(fixed, varied, spectrum, vectors):
    """The action of dP through actions of the eigenbasis, one row of K at a time."""
    basis, selected = spectrum.basis, spectrum.selected
    inward, outward = partial(_action, basis.H), partial(_action, basis)
    size = _binary_exponent(spectrum.values)
    values = _rescaled(spectrum.values, -size)
    n = int(values.shape[0])
    coordinates = _scaled_image(inward, _scaled(vectors))
    held, variable, dtype = fixed.operand.H, varied.operand.H, basis.dtype or values.dtype
    exponent = _varied_headroom(held, variable, dtype)

    def row(i):
        column = outward(kernels.one_hot(i, n=n, dtype=dtype))
        change = operator_variation(held, variable, _at_two_scales(column[:, None], exponent))
        quotients = _quotients(
            kernels.gather(values, i), kernels.gather(selected, i), values, selected
        )
        entries = _pair_adjoint(_on_pair(inward, _entered(change, exponent)))
        return _weighted_product(entries, coordinates, -size, quotients[None, :])[:, 0]

    rows = kernels.map(row, kernels.arange(n=n), count=n, column_loop=True)
    return _ordinary(_on_pair(outward, _pair(rows[:, 0], rows[:, 1])))


def _stored_basis(spectrum):
    return spectrum.thin or isinstance(spectrum.basis, Orthonormal)


@reduction(Apply, batchable=True, forms=_variation_forms, proof=VARIATION, reference=KATO)
def apply_projector_variation(a: ProjectorVariation, forms: Any, vector: Array) -> Array:
    """Apply dP from the Sylvester equation between selected and unselected spaces."""
    fixed, varied, spectrum = _variation_spectrum(a, forms)
    dtype = apply(a, vector).output_spec(frozenset())[1]
    vectors = vector[:, None] if vector.ndim == 1 else vector
    if not int(vectors.shape[0]) or not int(vectors.shape[1]):
        return as_original(vector * 0, dtype)
    if _stored_basis(spectrum):
        terms, exponent = _variation_terms(fixed, varied, spectrum, working_precision(a, vector))
        result = _variation_action(terms, exponent, vectors)
    else:
        result = _structured_variation_action(fixed, varied, spectrum, vectors)
    result = result[:, 0] if vector.ndim == 1 else result
    return as_original(result, dtype)


@reduction(
    Query,
    where=lambda q: (
        isinstance(q, DiagonalEntries)
        and isinstance(q.operator, ProjectorVariation)
        and q.method is None
    ),
    forms=_variation_forms,
    proof=VARIATION,
    reference=KATO,
)
def diagonal_projector_variation(query: DiagonalEntries, forms: Any) -> Array:
    """Pair the rows and columns of the two variation factors."""
    a = query.operator
    fixed, varied, spectrum = _variation_spectrum(a, forms)
    if not _stored_basis(spectrum):
        raise Unsupported("a structured eigenbasis reads a diagonal one column at a time")
    terms, exponent = _variation_terms(fixed, varied, spectrum, working_precision(a))
    left, right = _variation_factors(terms, exponent)
    row, col, length = query.span()
    entries = kernels.sum(left[row : row + length] * right.T[col : col + length], axis=1)
    return as_original(entries, query.output_spec(frozenset())[1])


def _projector_index(a):
    if any(isinstance(part, RitzProjector) for part in a.factors):
        return None
    return next(
        (
            i
            for i, part in enumerate(a.factors)
            if isinstance(part, (SpectralProjector, ProjectorVariation))
        ),
        None,
    )


def _rest(a, i):
    """The factors after the projector in cyclic order."""
    return reduce(matmul, a.factors[i + 1 :] + a.factors[:i])


def _product_forms(a):
    part = a.factors[_projector_index(a)]
    return (_variation_forms if isinstance(part, ProjectorVariation) else _projector_forms)(part)


@reduction(
    Trace,
    where=lambda a: _projector_index(a) is not None,
    forms=_product_forms,
    proof="Structax.Derivatives.trace_cyclic_function_product",
    reference=KATO,
)
def trace_projected_product(a: Product, forms: Any) -> Array:
    """tr(P R) is the sum of vᴴ R v over an orthonormal basis of the selected space."""
    i = _projector_index(a)
    part, rest = a.factors[i], _rest(a, i)
    dtype = working_precision(a)
    if isinstance(part, ProjectorVariation):
        fixed, varied, spectrum = _variation_spectrum(part, forms)
        if not _stored_basis(spectrum):
            raise Unsupported("a structured eigenbasis needs one action for each coordinate")
        terms, exponent = _variation_terms(fixed, varied, spectrum, dtype)
        value = _variation_trace(terms, exponent, rest)
    else:
        spectrum = _spectrum(part, forms)
        if not _stored_basis(spectrum):
            value = ask(Trace(operator=spectrum.operator @ rest))
        else:
            u = matrix_array(spectrum.basis, dtype)
            value = kernels.sum(kernels.conj(u) * _action(rest, u) * spectrum.weights)
            if spectrum.thin:
                value += guard(spectrum.null, *spectrum.statuses) * ask(Trace(operator=rest))
    value = guard(value, require(kernels.isfinite(value)))
    return as_original(value, Trace(operator=a).output_spec(frozenset())[1])


def _any_projector(q):
    return q.method is None and isinstance(q.operator, (SpectralProjector, RitzProjector))


def _constant_differentials():
    """The selected dimension is constant while every gap stays open."""

    def forward(query, value, d):
        """Trace and norm depend only on the rank, constant while its gaps stay open."""
        return kernels.zeros(value.shape, dtype=value.dtype)

    def reverse(query, value, cotangent):
        """Trace and norm depend only on the rank, constant while its gaps stay open."""
        fixed = query.operator.operand
        probe = kernels.ones((fixed.shape[1],), dtype=working_precision(fixed))

        def scalar(operator):
            # The zero keeps its dependence on the operand, so an unresolved
            # selection refuses the gradient instead of returning zero.
            change = operator_variation(fixed, operator.operand, probe)
            return kernels.real(cotangent * kernels.sum(change)) * 0

        return Pullback({}, scalar)

    for query, name, forward_base, reverse_base, where in (
        (
            Trace,
            "trace",
            tangents.nested_trace_tangent,
            derivatives.nested_trace_pullback,
            _any_projector,
        ),
        (
            Norm,
            "frobenius_norm",
            norms.norm_tangent,
            norms.norm_pullback,
            lambda q: _any_projector(q) and q.ord == "fro",
        ),
        (
            Norm,
            "spectral_norm",
            norms.spectral_norm_tangent,
            norms.spectral_norm_pullback,
            lambda q: _any_projector(q) and q.ord == 2,
        ),
    ):
        for kind, decorator, body, base in (
            ("tangent", tangent, forward, forward_base),
            ("pullback", derivative, reverse, reverse_base),
        ):
            rule = decorator(
                query, where=where, specializes=base, proof="Structax.Derivatives.trace_curve"
            )(body)
            yield replace(rule, name=f"projector_{name}_{kind}")


def _projected_trace(q):
    return (
        q.method is None
        and isinstance(q.operator, Product)
        and _projector_index(q.operator) is not None
    )


def _trace_change(fixed, varied):
    """d tr(P R) = tr(dP R) + tr(P dR), with the other factor held in each term."""
    i = _projector_index(fixed)
    projector, rest = fixed.factors[i], _rest(fixed, i)
    change = ProjectorVariation(FixedExpression(projector), varied.factors[i])
    rest_change = ActionVariation(FixedExpression(rest), _rest(varied, i))
    return ask(Trace(operator=change @ rest)) + ask(Trace(operator=projector @ rest_change))


@tangent(
    Trace,
    where=_projected_trace,
    specializes=tangents.nested_trace_tangent,
    proof="Structax.Derivatives.trace_cyclic_function_product",
    reference=KATO,
)
def projected_product_trace_tangent(query: Trace, value: Array, d: Any) -> Array:
    """Contract the projector and coefficient variations in the retained eigenbasis."""
    return d(lambda q: as_original(_trace_change(query.operator, q.operator), value.dtype))


@derivative(
    Trace,
    where=_projected_trace,
    specializes=derivatives.nested_trace_pullback,
    proof="Structax.Derivatives.trace_cyclic_function_product",
    reference=KATO,
)
def projected_product_trace_pullback(query: Trace, value: Array, cotangent: Array) -> Pullback:
    """Contract the projector and coefficient variations in the retained eigenbasis."""

    def scalar(operator):
        change = as_original(_trace_change(query.operator, operator), value.dtype)
        return kernels.real(kernels.conj(cotangent) * change)

    return Pullback({}, scalar)


def _diagonal_differentials():
    def variation(query, varied):
        change = ProjectorVariation(FixedExpression(query.operator), varied)
        return ask(replace(query, operator=change))

    @tangent(
        DiagonalEntries,
        where=_projector_query,
        specializes=tangents.diagonal_tangent,
        proof=VARIATION,
        reference=KATO,
    )
    def projector_diagonal_tangent(query, value, d):
        """Read the diagonal of dP from its two factors."""
        return d(lambda q: as_original(variation(query, q.operator), value.dtype))

    @derivative(
        DiagonalEntries,
        where=_projector_query,
        specializes=derivatives.diagonal_pullback,
        proof=VARIATION,
        reference=KATO,
    )
    def projector_diagonal_pullback(query, value, cotangent):
        """Pair the cotangent with the diagonal of dP."""
        return Pullback({}, lambda a: derivatives.pair(cotangent, variation(query, a)))

    return projector_diagonal_tangent, projector_diagonal_pullback


rules = (
    projector_is_positive_semidefinite,
    eigen_projector,
    projector_query,
    apply_projector_variation,
    diagonal_projector_variation,
    trace_projected_product,
    *_constant_differentials(),
    projected_product_trace_tangent,
    projected_product_trace_pullback,
    *_diagonal_differentials(),
)
