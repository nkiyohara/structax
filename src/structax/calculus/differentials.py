"""The mathematics that derivatives and tangents share: the variations of determinants,
traces and diagonals, divided differences for functions of matrices, and Ritz directions
with their separation. Each is stated once and read in either direction."""

from dataclasses import replace
from functools import reduce
from operator import mul

import numpy as np

from .. import kernels
from ..backends import canonical_dtype
from ..checks import gap_tolerance, midpoint_tolerance, pivot_tolerance
from ..errors import Unsupported
from ..ir import ask, guard, require
from ..kernels import streams
from ..kernels.safe_math import guarded_branch
from ..methods import SLQ, Hutchinson, Lanczos, iteration_tolerance
from ..operators import (
    BlockDiagonal,
    Dense,
    Factored,
    Identity,
    Inverse,
    Kronecker,
    Toeplitz,
    ToeplitzLevinson,
    Triangular,
    diag,
    inv,
    kron,
    same,
)
from ..queries import (
    DiagonalEntries,
    SingularValues,
    Trace,
    apply,
    diagonal,
    solve,
    working_precision,
)
from ..rules import forms
from ..rules.forwarding import as_original
from . import spectral
from .named import sign_probes, start_vector
from .schur_values import magnitude_order
from .unitary_algebra import transform_basis, transform_diagonal

PSEUDOINVERSE_DERIVATIVE = (
    "G. H. Golub and V. Pereyra, SIAM J. Numer. Anal. 10 (1973); "
    "V. Noferini, SIAM J. Matrix Anal. Appl. 38 (2017)"
)


def spectral_value_derivative(query):
    """Exact singular triplets and converged Lanczos triplets give this derivative."""
    return query.method is None or isinstance(query.method, Lanczos)


def pseudoinverse_rank_checks(a):
    """For an unstated rank, require full rank of every isometric core."""
    if isinstance(a, (Kronecker, BlockDiagonal)):
        axes = a.factors if isinstance(a, Kronecker) else a.blocks
        return tuple(status for axis in axes for status in pseudoinverse_rank_checks(axis))
    parts = forms.isometric.parts(a)
    if parts is None:
        raise Unsupported("the pseudoinverse derivative needs saved isometric factors")
    _, core, _ = parts
    if isinstance(core, (Identity, Triangular)):
        # The triangular solve has already checked its pivots.
        return ()
    _, sigma, _ = spectral.singular_parts(a)
    return (require(kernels.all(spectral.resolved_singular_values(a, sigma))),)


def least_squares_rank_checks(query):
    """An unstated exact rank must be full for the least-squares variation."""
    a = query.operator
    full_rank = min(map(int, a.shape))
    if query.rank is not None or query.rtol is not None or not full_rank:
        return ()
    form = a.factorization if isinstance(a, Factored) else a
    parts = forms.isometric.parts(form)
    if parts is None:
        return (_least_squares_projection_check(query),)
    if min(map(int, parts[1].shape)) < full_rank:
        return (require(kernels.constant(value=False, dtype="bool")),)
    return pseudoinverse_rank_checks(form)


def _least_squares_projection_check(query):
    """Certify rank from the projector on the smaller side using the selected fit."""
    a = query.operator
    if a.shape[0] < a.shape[1]:
        a = a.H
    n = a.shape[1]

    def error(index):
        unit = kernels.one_hot(index, n=n, dtype=working_precision(a, query.vector))
        rhs = ask(apply(a, unit))
        projected = ask(replace(query, operator=a, vector=rhs))
        difference = kernels.abs(projected - unit)
        return kernels.sum(difference * difference)

    errors = kernels.map(error, (kernels.arange(n=n),), count=n, column_loop=True)
    # A deficient projector has Frobenius distance at least one from identity.
    # Leave a margin for rounding and errors in an iterative fit.
    return require(kernels.sum(errors) < 0.25)


def jacobi_variation(query, operator):
    """tr(K₀⁻¹ K), the variation of log det K at the query's K₀ along K, asked as a trace
    with K₀'s factors held, or as −tr(L₀⁻¹ L) when K = L⁻¹. SLQ's `derivative="logdet"`
    uses this trace with `solve=None`, or estimates it with `solve` on the same probes."""
    fixed = query.operator
    if query.method is None and isinstance(operator, Dense):
        inverse = ask(
            solve(fixed, kernels.eye(n=operator.shape[0], dtype=operator.dtype)), per_column=True
        )
        return kernels.sum(kernels.transpose(inverse) * operator.in_orientation(operator.matrix))
    if query.method is None and _shared_transform(fixed, operator) is not None:
        return kernels.sum(transform_diagonal(operator) / transform_diagonal(fixed))
    if query.method is None and isinstance(operator, Toeplitz) and _hermitian_toeplitz_form(fixed):
        lags = inverse_lag_sums(fixed)
        column, row = toeplitz_coordinates(operator)
        return column[0] * lags[0] + kernels.sum(
            column[1:] * kernels.conj(lags[1:]) + row[1:] * lags[1:]
        )
    if isinstance(query.method, SLQ) and query.method.inner_method is not None:
        method = query.method
        probes = sign_probes(fixed, query.key, method.num_probes, tag=streams.SLQ)
        if isinstance(fixed, Inverse):
            right = ask(solve(fixed.operand, probes, method=method.inner_method))
            left, image = probes, -ask(apply(operator.operand, right))
        else:
            left = ask(solve(fixed.H, probes, method=method.inner_method))
            image = ask(apply(operator, probes))
        return kernels.sum(kernels.sum(kernels.conj(left) * image, axis=0) / method.num_probes)
    if isinstance(fixed, Inverse):
        return -ask(Trace(operator=fixed @ operator.operand))
    return ask(Trace(operator=inv(fixed) @ operator))


def trace_or_diagonal_variation(query, operator, size=None):
    """The trace or diagonal the query asks for, of A, or of −K₀⁻¹ K K₀⁻¹ when the query's
    operator is K₀⁻¹, with the query's method and key, so an estimate varies on the probes
    it drew. With a size, the operand of the varied operator is a copy of K from
    `unit_copies`."""
    fixed = query.operator
    if isinstance(fixed, Inverse):
        fast = inverse_transform_variation(query, operator, size)
        if fast is not None:
            return fast
        varied, right = operator.operand, fixed
        if size is not None:
            # The factor s²/p can overflow when s does not, so dK takes an exact part of it.
            part = kernels.where(size > 1, 4, 1)
            varied = scaled_toeplitz(varied, part)
            right = fixed * (size / part * (size / power_below(size)))
        return -ask(replace(query, operator=fixed @ varied @ right))
    return ask(replace(query, operator=operator))


def inverse_transform_variation(query, operator, size=None):
    """d f(A) in a fixed transform basis, for f(t) = 1/t.

    For a Toeplitz A the products and sums are formed at unit scale. A caller that gives the
    size of A has already scaled dA, by `unit_copies`."""
    if query.method is not None or not isinstance(operator, Inverse):
        return None
    fixed, varied = query.operator.operand, operator.operand
    basis = _shared_transform(fixed, varied)
    if basis is None:
        if isinstance(varied, Toeplitz) and _hermitian_toeplitz_form(fixed):
            if isinstance(query, Trace):
                return kernels.sum(inverse_diagonal_variation(fixed, varied, size=size))
            return inverse_diagonal_variation(fixed, varied, query.offset, size=size)
        return None
    values = transform_diagonal(fixed)
    if isinstance(varied, Toeplitz):
        if size is None:
            size = _largest(values)
            varied = _unit_variation(varied, size)
        values = values / size
    change = -transform_diagonal(varied) / (values * values)
    if isinstance(query, Trace):
        change = kernels.sum(change)
    else:
        change = ask(replace(query, operator=basis @ diag(change) @ basis.H))
    # Last, so that in reverse the cotangent is divided before the sums above.
    return change if size is None else change / power_below(size)


def _shared_transform(fixed, varied):
    """Retained congruence factors need not be the original unitary eigenform."""
    basis = transform_basis(varied)
    held_basis = transform_basis(fixed)
    return (
        basis if basis is not None and held_basis is not None and same(basis, held_basis) else None
    )


def _hermitian_toeplitz_form(a):
    while isinstance(a, Factored):
        a = a.factorization
    return isinstance(a, ToeplitzLevinson)


def has_toeplitz_diagonal_variation(fixed, t):
    """Whether `inverse_transform_variation` covers the inverse of this Toeplitz matrix, whose
    saved form is fixed. Otherwise each entry of the variation needs its own column."""
    return _shared_transform(fixed, t) is not None or _hermitian_toeplitz_form(fixed)


def inverse_probe_solutions(query):
    """The probes z of a Hutchinson estimate on a whole inverse K₀⁻¹ with a named solve,
    and the fixed solutions K₀⁻¹ z by that method; None for any other query. Both
    directions start from these, so they share one draw and one solve."""
    method = query.method
    if not isinstance(query.operator, Inverse) or not isinstance(method, Hutchinson):
        return None
    if method.inner_method is None:
        return None
    probes = sign_probes(query.operator, query.key, method.num_probes)
    return probes, ask(apply(query.operator, probes, method=method.inner_method))


def eigenvalue_variation(fixed, value, k, which, *, original):
    """dλᵢ = (X⁻¹ dA X)ᵢᵢ with the eigenvectors X of the plan's eigen form held fixed, and
    −λᵢ² (X⁻¹ dK X)ᵢᵢ for an inverse A = K⁻¹, in the order of the requested spectrum."""
    parts = _eigen_parts(fixed)
    if parts is None:
        if forms.gram_factor(original) is not None:
            raise Unsupported(
                "the derivative of a Gram spectrum needs its eigenvectors, "
                "which this plan does not form"
            )
        raise Unsupported("the derivative needs the saved eigenvectors")
    basis, middle = parts
    eigenvalues = ask(diagonal(middle))
    values = as_original(eigenvalues, value.dtype)
    hermitian = value.dtype.kind != "c"
    if hermitian:
        order = kernels.argsort(values)
        if k is not None and which == "largest":
            order = kernels.flip(order)
        ordered = kernels.gather(values, order)
        statuses = [require(hermitian_spectral_separation(ordered, k=k, full_n=values.shape[0]))]
    else:
        statuses = [eigenvalue_separation(values)]
        order = magnitude_order(values, "largest" if k is None else which)
        n = int(values.shape[0])
        if n > 1:
            magnitudes = kernels.abs(kernels.gather(values, order))
            gap = gap_tolerance(n, magnitudes.dtype) * kernels.max(magnitudes)
            # Include the first omitted magnitude, since a tie there changes selection.
            magnitudes = magnitudes if k is None else magnitudes[: k + 1]
            separated = kernels.abs(magnitudes[1:] - magnitudes[:-1]) > gap
            statuses.append(require(kernels.all(separated)))
    order = order[:k]

    def variation(operator):
        inverse = isinstance(operator, Inverse)
        varied = operator.operand if inverse else operator
        changes = ask(DiagonalEntries(operator=inv(basis) @ varied @ basis))
        if inverse:
            changes = -eigenvalues * changes * eigenvalues
        return as_original(kernels.gather(changes, order), value.dtype)

    return variation, statuses


def _eigen_parts(a):
    if not isinstance(a, Kronecker):
        return forms.eigen.parts(a)
    # Exact Kronecker spectra can be read from the axes without saving a whole form.
    parts = tuple(_eigen_parts(axis) for axis in a.factors)
    if any(part is None for part in parts):
        return None
    bases, middles = zip(*parts, strict=True)
    return kron(*bases), diag(reduce(kernels.kron, (ask(diagonal(m)) for m in middles)))


def hermitian_spectral_separation(
    ordered,
    *,
    k: int | None = None,
    full_n: int | None = None,
    full_scale=None,
    extra_tolerance: float = 0.0,
):
    """Whether a real ordered spectrum is separated within the selection and at its boundary.

    ``ordered`` must be sorted in query order (ascending for full spectra or
    ``which="smallest"``, descending for ``which="largest"``). When ``k`` is not None,
    only ``ordered[:k + 1]`` is checked against the full spectral scale so omitted-only
    ties do not invalidate the derivative while a tie across the cutoff still does.
    ``extra_tolerance`` (e.g. Ritz residual slack ``2 * rtol``) scales by the local
    retained spectrum scale rather than inflating with ``full_scale``.
    """
    n = ordered.shape[0] if full_n is None else full_n
    local_scale = kernels.max(kernels.abs(ordered)) if int(ordered.shape[0]) else 0
    scale = local_scale if full_scale is None else full_scale
    window = ordered if k is None else ordered[: k + 1]
    gap = gap_tolerance(n, ordered.dtype) * scale + extra_tolerance * local_scale
    apart = kernels.gt(kernels.abs(window[1:] - window[:-1]), gap)
    return kernels.all(apart)


def eigenvalue_separation(values):
    """OK when every two eigenvalues are separated beyond rounding, UNRESOLVED otherwise:
    there the derivative of each one is not defined."""
    n = values.shape[0]
    if values.dtype.kind == "c":
        gap = gap_tolerance(n, values.dtype) * (kernels.max(kernels.abs(values)) if int(n) else 0)
        indices = kernels.arange(n=n)

        def separated(index, lam):
            apart = kernels.gt(kernels.abs(values - lam), gap)
            return kernels.all(kernels.where(kernels.eq(indices, index), True, apart))

        return require(kernels.all(kernels.map(separated, (indices, values), count=n)))
    return require(hermitian_spectral_separation(kernels.sort(values), full_n=n))


def singular_value_separation(ordered, inactive, dimension):
    """OK when the selected singular values are positive and separated from each other
    and from the rest beyond rounding, UNRESOLVED otherwise."""
    scale = kernels.max(ordered) if int(ordered.shape[0]) else 0
    gap = gap_tolerance(dimension, ordered.dtype) * scale
    floor = pivot_tolerance(dimension, ordered.dtype) * scale
    apart = kernels.gt(ordered[:-1] - ordered[1:], gap)
    distinct = kernels.all(kernels.where(inactive[:-1] & inactive[1:], True, apart))
    positive = kernels.all(kernels.where(inactive, True, kernels.gt(ordered, floor)))
    return require(distinct & positive)


def _vector_2norm(v):
    """Scale-safe Euclidean norm of a non-empty 1-D vector in IR."""
    abs_v = kernels.abs(v)
    peak = kernels.max(abs_v)
    scaled = guarded_branch(peak > 0, lambda a, p: a / p, 0, abs_v, peak, safe_true=(None, 1))
    return peak * kernels.sqrt(kernels.sum(scaled * scaled))


def _ritz_full_scale(query, theta):
    """Full spectral scale for Ritz separation: max(|theta|, lower bound on ‖A‖₂)."""
    scale = kernels.max(kernels.abs(theta)) if int(theta.shape[0]) else 0
    if isinstance(query, SingularValues) or not int(query.operator.shape[0]):
        return scale
    lower = query.operator.norm_bounds().lower
    if lower is not None:
        return kernels.maximum(scale, kernels.astype(lower, dtype=theta.dtype))
    # Matrix-free operators without a stored norm lower bound: one probe action bounds
    # ‖A‖₂ from below via ‖A z‖₂ / ‖z‖₂ without forming A.
    probe = start_vector(query.operator, query.key, (query.operator.shape[1],))
    probe_norm = _vector_2norm(probe)
    image = ask(apply(query.operator, probe))
    image_norm = _vector_2norm(image)
    estimate = guarded_branch(
        probe_norm > 0,
        lambda num, den: num / den,
        0,
        image_norm,
        probe_norm,
        safe_true=(None, 1),
    )
    return kernels.maximum(scale, kernels.astype(estimate, dtype=theta.dtype))


def ritz_directions(query, held):
    """The held left and right directions of a partial spectrum, with a status that is OK
    only when the guard pair converged, the requested singular values are positive, and
    the last requested value is separated from the next."""
    theta, vectors, converged = held["values"], held["vectors"], held["converged"]
    k = query.k
    scale = _ritz_full_scale(query, theta)
    rtol = iteration_tolerance(query.method, theta.dtype)
    separated = hermitian_spectral_separation(
        theta,
        k=k,
        full_n=query.operator.shape[1],
        full_scale=scale,
        extra_tolerance=2 * rtol,
    )
    valid = kernels.all(converged[: k + 1] if k is not None else converged) & separated
    right = vectors[:, :k]
    left = right
    if isinstance(query, SingularValues):
        floor = (2 * rtol + pivot_tolerance(query.operator.shape[1], theta.dtype)) * scale
        positive = kernels.gt(theta[:k], floor)
        valid = valid & kernels.all(positive)
        singular = kernels.sqrt(kernels.where(positive, theta[:k], 1))
        left = ask(apply(query.operator, right)) / singular[None, :]
    return left, right, require(valid)


def divided_differences(function, values, f, lam, f_lam):
    """Column j of the first divided differences of f on the eigenvalues:
    (f(λᵢ) − f(λⱼ)) / (λᵢ − λⱼ), and f′(λᵢ) where λᵢ = λⱼ."""
    if function.name == "sqrtm":
        # The square root has no bounded Fréchet derivative on a zero
        # eigenspace. Do not evaluate a reciprocal at that pole, even in AD.
        denominator = f + f_lam
        regular = kernels.ne(denominator, 0) & kernels.isfinite(denominator)
        return guard(
            guarded_branch(regular, lambda d: 1 / d, 1, denominator, safe_true=1),
            require(kernels.all(regular)),
        )
    delta = values - lam
    # The midpoint slope has quadratic relative error in a close pair. It also
    # gives the derivative on an entire repeated-eigenvalue subspace.
    scale = 1 if function.name == "expm" else kernels.maximum(kernels.abs(values), kernels.abs(lam))
    near = kernels.le(kernels.abs(delta), midpoint_tolerance(values.dtype) * scale)
    return guarded_branch(
        near,
        lambda d: function.slope(lam + 0.5 * d),
        lambda d: (f - f_lam) / d,
        delta,
        safe_false=1,
    )


def inverse_endpoints(a):
    """First and last inverse columns, reusing saved Levinson generators."""
    form = a.factorization if isinstance(a, Factored) else a
    if isinstance(form, ToeplitzLevinson):
        last = form.last / form.variances[-1]
        if form.orientation in ("transpose", "conjugate"):
            last = kernels.conj(last)
        return kernels.conj(kernels.flip(last)), last
    n = a.shape[0]
    first = ask(solve(a, kernels.one_hot(0, n=n, dtype=a.dtype)))
    last = ask(solve(a, kernels.one_hot(n - 1, n=n, dtype=a.dtype)))
    return first, last


def _common_scale(first, last, *changes):
    """The largest entry of the end columns of T⁻¹, and every column divided by it. Products
    of unscaled columns can overflow, or underflow, when T itself is representable."""
    scale = kernels.maximum(kernels.max(kernels.abs(first)), kernels.max(kernels.abs(last)))
    scale = kernels.where(scale > 0, scale, 1)
    return scale, tuple(column / scale for column in (first, last, *changes))


def inverse_lag_sums(a):
    """Lower lag sums of a Hermitian Toeplitz inverse by weighted FFT correlations.

    Gohberg–Semencul gives L(x)L(x)ᴴ − L(z)L(z)ᴴ, divided by x[0].
    Along lag h, each generator product occurs n-h-j times.
    """
    first, last = inverse_endpoints(a)
    scale, (first, last) = _common_scale(first, last)
    n = first.shape[0]
    shifted = kernels.pad(last[:-1], before=1)
    weight = int(n) - kernels.arange(first, n=n)

    def correlation(x):
        left = kernels.fft(kernels.pad(weight * x, after=n))
        right = kernels.fft(kernels.pad(x, after=n))
        return kernels.fft(left * kernels.conj(right), inverse=True)[:n] * int(2 * n) ** 0.5

    return (correlation(first) - correlation(shifted)) / first[0] * scale


def generator_products(k, first, last, offset):
    """Steps of x₀ T⁻¹ along one diagonal, from the first and last columns x, y of T⁻¹.

    Gohberg–Semencul gives x₀ (T⁻¹)ᵢⱼ = Σₗ xₗ₊ₐ yₙ₋₁₋ᵦ₋ₗ − yₗ₊ₐ₋₁ xₙ₋ᵦ₋ₗ over
    0 ≤ l ≤ min(i, j), with a = max(i − j, 0), b = max(j − i, 0) and no second product
    at l = 0. Each entry adds one step to the entry before it on the diagonal. The first row
    of T⁻¹ is y reversed, by `Structax.ToeplitzSelection.inverse_persymmetric`.
    """
    below, above = max(-offset, 0), max(offset, 0)
    length = int(first.shape[0]) - below - above
    products = first[below : below + length] * k.flip(last)[above : above + length]
    shifted = last[below : below + length - 1] * k.flip(first)[above : above + length - 1]
    return products - k.concatenate((first[:1] * 0, shifted))


def inverse_diagonal_variation(fixed, varied, offset=0, *, size=None):
    """Differentiate a Gohberg–Semencul diagonal through two endpoint solves.

    The generators of T/s are those of T with the variances over s. The variation is
    (1/p) d diag((T/s)⁻¹) along p dT/s², so all products and sums are formed at unit scale.
    Here p is the power of two below s. In reverse mode a cotangent w passes through w/p,
    which does not round, and ends at w/s², the size of the gradient. No step leaves the
    range between the two ends. With a size s, varied is p dT/s² already."""
    if isinstance(fixed, Factored):
        fixed = fixed.factorization
    if size is None:
        # No entry of a positive definite T exceeds its diagonal, the first variance.
        size = fixed.variances[0]
        varied = _unit_variation(varied, size)
    fixed = replace(fixed, variances=fixed.variances / size)
    first, last = inverse_endpoints(fixed)
    dx = -ask(solve(fixed, ask(apply(varied, first))))
    dy = -ask(solve(fixed, ask(apply(varied, last))))
    steps = generator_products(kernels, first, last, offset)
    changes = generator_products(kernels, dx, last, offset)
    changes += generator_products(kernels, first, dy, offset)
    terms = (changes - steps * (dx[0] / first[0])) / first[0]
    return kernels.prefix_sum(terms) / power_below(size)


def times_real(x, *factors):
    """x times these real factors, one by one. Each part of a complex x is multiplied by
    itself. A complex product, which some versions of JAX also use for a real factor, would
    turn an infinite part into NaN in the other one, here and in the transpose."""

    def scaled(part):
        return reduce(mul, factors, part)

    if x.dtype.kind != "c":
        return scaled(x)
    return kernels.complex(scaled(kernels.real(x)), scaled(kernels.imag(x)))


def scaled_toeplitz(a: Toeplitz, factor):
    """The Toeplitz matrix with its stored entries multiplied by a positive factor."""
    row = None if a.row is None else times_real(a.row, factor)
    return replace(a, column=times_real(a.column, factor), row=row)


def _largest(*values):
    """The largest modulus over some arrays, or one when that is zero or not finite."""
    size = reduce(kernels.maximum, (kernels.max(kernels.abs(value)) for value in values))
    return kernels.where((size > 0) & kernels.isfinite(size), size, 1)


def power_below(size):
    """The largest power of two that is at most this positive size. Division by it does not
    round, so terms that cancel before the division also cancel after it. Near overflow it is
    smaller, so that its reciprocal is a normal number."""
    most = np.finfo(canonical_dtype(size.dtype)).maxexp - 2
    exponent = kernels.frexp(size)[1] - 1
    exponent = kernels.where(exponent > most, most, exponent)
    return kernels.ldexp(kernels.ones((), dtype=size.dtype), exponent)


def _unit_variation(varied: Toeplitz, size):
    """p dT/s² for the size s of T and the power of two p below it."""
    return scaled_toeplitz(scaled_toeplitz(varied, power_below(size) / size), 1 / size)


def balanced_action(varied, rhs):
    """dT and x with the size of a held x moved to the entries of dT.

    The gradient with respect to T adds products of a cotangent and x. With x at unit scale
    the sums have the size of the cotangent, and only their result takes the size of x.
    Otherwise small terms of the sum can underflow when the sum itself does not. The size is
    a power of two, so x does not round."""
    if not isinstance(varied, Toeplitz) or not all(map(int, rhs.shape)):
        return varied, rhs
    size = power_below(_largest(rhs))
    return scaled_toeplitz(varied, size), rhs / size


# Room in each term of a pullback for transforms and for the conditioning of T, which enters
# through two actions of its inverse.
_SUM_HEADROOM = 4096


def inverted_toeplitz(query):
    """The Toeplitz matrix T of a query on T⁻¹, or None for any other operator."""
    a = query.operator
    return a.operand if isinstance(a, Inverse) and isinstance(a.operand, Toeplitz) else None


def toeplitz_size(t: Toeplitz):
    """The largest modulus among the stored entries of T."""
    return _largest(t.column) if t.row is None else _largest(t.column, t.row)


def real_parts(cotangent):
    """The real part of a cotangent, and the imaginary part of a complex one, stacked."""
    if cotangent.dtype.kind != "c":
        return cotangent[None]
    return kernels.stack((kernels.real(cotangent), kernels.imag(cotangent)))


def times_power(x, exponent):
    """x times two to this exponent, without rounding. The power itself need not be
    representable, so it is applied as two factors that are."""
    real = np.empty((), dtype=canonical_dtype(x.dtype)).real.dtype
    one, most = kernels.ones((), dtype=real), np.finfo(real).maxexp - 2
    first = kernels.where(exponent > most, most, exponent)
    first = kernels.where(first < -most, -most, first)
    return times_real(x, kernels.ldexp(one, first), kernels.ldexp(one, exponent - first))


def toeplitz_times_power(t: Toeplitz, exponent):
    """The Toeplitz matrix with its stored entries multiplied by 2ᵉ, by `times_power`."""
    row = None if t.row is None else times_power(t.row, exponent)
    return replace(t, column=times_power(t.column, exponent), row=row)


def part_size(x, axis=None):
    """The largest modulus of a real or imaginary part of x, over an axis or entrywise. Unlike
    |x| it does not overflow for a finite complex x."""
    if x.dtype.kind == "c":
        x = kernels.maximum(kernels.abs(kernels.real(x)), kernels.abs(kernels.imag(x)))
    else:
        x = kernels.abs(x)
    return x if axis is None else kernels.max(x, axis=axis)


def _least_part(x, axis=None):
    """The smallest nonzero modulus of a real or imaginary part of x, over an axis or
    entrywise, or infinity where there is none."""
    parts = (kernels.real(x), kernels.imag(x)) if x.dtype.kind == "c" else (x,)
    nonzero = (kernels.where(kernels.abs(p) > 0, kernels.abs(p), float("inf")) for p in parts)
    least = -reduce(kernels.maximum, (-p for p in nonzero))
    return least if axis is None else -kernels.max(-least, axis=axis)


def exponent_range(x, axis=None):
    """The top exponent e of x, with 2ᵉ ≤ size < 2ᵉ⁺¹ for its `part_size`, or 0 where that is
    zero or not finite; the exponent of its smallest nonzero part less the least normal
    one, or 0 where it has none; |Re| + |Im| of each entry of x times 2⁻ᵉ, below 4; and
    whether x is not zero. NaN and infinity count as not zero."""
    real = np.empty((), dtype=canonical_dtype(x.dtype)).real.dtype
    size, least = part_size(x, axis), _least_part(x, axis)
    top = kernels.frexp(kernels.where((size > 0) & kernels.isfinite(size), size, 1))[1] - 1
    usable = kernels.isfinite(least)
    bottom = kernels.frexp(kernels.where(usable, least, 1))[1] - 1
    room = kernels.where(usable, bottom - np.finfo(real).minexp, 0)
    scaled = times_power(x, -top)
    if x.dtype.kind == "c":
        scaled = kernels.abs(kernels.real(scaled)) + kernels.abs(kernels.imag(scaled))
    else:
        scaled = kernels.abs(scaled)
    return top, room, scaled, kernels.ne(size, 0)


def _least(a, b):
    return -kernels.maximum(-a, -b)


def _bound_exponent(first, second, delta):
    """The exponent b with (1 + δ) times the product of two sizes below 2ᵇ, for sizes that
    are 1 where they are zero or not finite."""
    sizes = (kernels.where(kernels.isfinite(s) & (s > 0), s, 1) for s in (first, second))
    return kernels.frexp(reduce(mul, sizes) * (1 + delta))[1]


def pair_shifts(first, second, bound, real, growth=0, margin=0, raised=0):
    """Exponents for two factors, each given by its top exponent and room from
    `exponent_range`, whose products, and the sums the pullback forms of them, are below
    2ᵇ for the bound b of the factors as they are. The first factor may come raised
    already, by `raised` bits, which count as raised here too.

    A factor whose top is below 2⁰ is raised to it, which never rounds an entry. Only what
    the bound, raised and with `growth` bits for the transforms of an action, passes the
    largest exponent by is lowered, and as little of it as overflow allows. A factor may
    be lowered by what it was raised, which leaves it as it was. Without growth, by a
    stencil or an entrywise product, that is all: a sum that cancels in part, such as
    a² − 1.25 a², is formed at the scale of its terms, and with any factor below its own
    scale it can flush where it is a normal number. With growth, a factor may also be
    lowered until its smallest nonzero part is `margin` bits above the least normal
    number. That allowance is taken first from the factor with more of it, until both
    have the same, and the rest is split between them, never past it. Nor is the pair
    lowered further than the product of their smallest nonzero parts, at least 2 to the
    sum of their exponents, allows by the same rule. So a part that is a normal number
    stays one, and so does a product of two parts, and the products are lowered at least
    as far as they were raised, so an action overflows only where it would unscaled. The
    bound can be far above the largest sum, so lowering past the allowance could flush a
    normal part where nothing overflows."""
    finfo = np.finfo(real)
    (first_top, first_room), (second_top, second_room) = first, second
    first_raise, second_raise = kernels.maximum(-first_top, 0), kernels.maximum(-second_top, 0)
    excess = kernels.maximum(bound + growth + first_raise + second_raise - finfo.maxexp, 0)
    # The rooms are exponents above the least normal one, so the product of the smallest
    # parts has the sum of the rooms less |minexp| above it.
    product_room = kernels.maximum(first_room + second_room + finfo.minexp - margin, 0)
    product_room = first_raise + second_raise + product_room
    undone = first_raise + raised
    product_room = kernels.maximum(product_room, undone + second_raise)
    first_room = kernels.maximum(undone, first_room + first_raise - margin)
    second_room = kernels.maximum(second_raise, second_room + second_raise - margin)
    if not growth:
        first_room, second_room = undone, second_raise
    excess = _least(excess, _least(first_room + second_room, product_room))
    gap = first_room - second_room
    first_lower = _least(excess, kernels.maximum(gap, 0))
    second_lower = _least(excess, kernels.maximum(-gap, 0))
    rest = excess - first_lower - second_lower
    # Half the rest, rounded down. It is a small integer, exact in floating point.
    half = kernels.astype(kernels.astype(rest, dtype=real) * 0.5, dtype=rest.dtype)
    return (
        first_raise - first_lower - (rest - half),
        second_raise - second_lower - half,
    )


def _action_growth(varied: Toeplitz):
    """Bits of growth over ‖λ‖₁ ‖x‖₁ in the reverse pass of the action of dT, and the bits
    a part of λ or x needs above the least normal number to stay normal through it.

    An entry of the gradient by the stencil is a sum of λᵢ x̄ⱼ over the pairs with i − j
    equal to a lag or its negative. The pairs are distinct, so it and its partial sums are
    at most ‖λ‖₁ ‖x‖₁. A circulant embedding of order m = 2n transforms λ and x, each to at
    most its 1-norm, multiplies them and transforms again, at most m ‖λ‖₁ ‖x‖₁ before a
    division by m; two more bits allow for the complex product and the algorithm of the
    transform. The division by m, at most 2ᵒ for o = ⌈log₂ m⌉, needs o + 1 bits."""
    if varied.acts_by_stencil:
        return 0, 0
    order = (2 * int(varied.n) - 1).bit_length()
    return order + 2, order + 1


def balanced_pairing(varied: Toeplitz, adjoint, value, action, weight=None):
    """Re Σ conj(λ) ⊙ (dT x) over the columns of λ and x, for a Toeplitz dT. With a
    weight w, one entry for each column, λ is w z for the columns z of `adjoint`.

    The gradient with respect to dT adds products of λ and x. For a solve with T of size t,
    both have the size 1/t, so in float32 at t = 1e18 those products and the sums of the
    transposed action underflow, though the gradient, of size 1/t², does not. Each column
    of λ and of x is multiplied by a power of two by `pair_shifts`, which raises a small
    column, and lowers the pair only as far as ‖λ‖₁ ‖x‖₁ and the growth of the transposed
    action would overflow, taking that from the factor whose smallest parts have the most
    room. The 1-norms are measured at the scale of the largest part of each column, so they
    do not overflow and a sparse column counts once. The column pairs with its own copy of
    dT times 2⁻ˢ for its total shift s, so the pairing is unchanged and only the scale of
    its sums is. The exponents are integers, and `times_power` applies each as two
    representable factors one after the other, so no product of scales over- or underflows.

    The copies share dT times 2⁻ʳ, where r is the least total shift of a column less the
    bits of the number c of columns, or zero if that is negative, and each takes 2ʳ⁻ˢ on
    its own. So the reverse pass adds columns at 2ʳ times the size of the gradient, which is
    never below it: an entry of the gradient that is a normal number is one while the
    columns are added, also where one column cancels another. Where r is above zero, each
    column is lowered by more than log₂ c bits, so their sum does not overflow either. A
    column where λ or x is zero adds nothing, and takes no shift of its own, and the shifts
    of a column do not depend on the others.

    A weight and z are shifted by the same rule before they multiply, with the largest
    entry of z in place of its 1-norm, and the larger of the parts of a complex number
    gives its top, so neither overflows for finite entries."""
    real = np.empty((), dtype=canonical_dtype(varied.dtype)).real.dtype
    count = int(value.shape[1]) if len(value.shape) == 2 else 1
    # Rounding of the 1-norms and of the sums the pullback forms of λ and x.
    delta = (8 * int(varied.n) + 16) * float(np.finfo(real).eps)
    lam_top, lam_room, lam_sizes, lam_active = exponent_range(adjoint, 0)
    lam, lam_shift = adjoint, 0
    if weight is not None:
        weight_top, weight_room, weight_size, _ = exponent_range(weight)
        bound = _bound_exponent(weight_size, kernels.max(lam_sizes, axis=0), delta)
        weight_shift, lam_shift = pair_shifts(
            (weight_top, weight_room), (lam_top, lam_room), bound + weight_top + lam_top, real
        )
        lam = times_power(weight, weight_shift) * times_power(adjoint, lam_shift)
        lam_shift = weight_shift + lam_shift
        lam_top, lam_room, lam_sizes, lam_active = exponent_range(lam, 0)
    x_top, x_room, x_sizes, x_active = exponent_range(value, 0)
    bound = _bound_exponent(kernels.sum(lam_sizes, axis=0), kernels.sum(x_sizes, axis=0), delta)
    growth, margin = _action_growth(varied)
    # λ = w z is lowered back at most to its own scale, which stage one may have raised.
    shifts = pair_shifts(
        (lam_top, lam_room),
        (x_top, x_room),
        bound + lam_top + x_top,
        real,
        growth,
        margin,
        raised=kernels.maximum(lam_shift, 0) if weight is not None else 0,
    )
    lam, x = times_power(lam, shifts[0]), times_power(value, shifts[1])
    active = lam_active & x_active
    total = lam_shift + shifts[0] + shifts[1]
    absent = 2**24
    least = -kernels.max(kernels.where(active, -total, -absent))
    common = kernels.maximum(least - count.bit_length(), 0)
    common = kernels.where(kernels.eq(least, absent), 0, common)
    relative = kernels.where(active, common - total, 0)
    shared = toeplitz_times_power(varied, -common)

    def pairing(lam, x, relative):
        product = action(toeplitz_times_power(shared, relative), x)
        return kernels.real(kernels.sum(kernels.conj(lam) * product))

    if count == 1:
        return pairing(lam, x, relative)
    columns = kernels.transpose(lam), kernels.transpose(x), relative
    return kernels.sum(kernels.map(pairing, columns, count=count))


def unit_copies(varied: Toeplitz, size, powers):
    """p dT/s² for the size s of T and the power of two p below it, once for each group of a
    cotangent, with the factor 2⁻ᵉ that undoes the factor 2ᵉ of its group. Each part of the
    cotangent has its own list of exponents, which starts with the small group.

    The caller divides by p and uses T/s, which is exact for a multiple of the identity. So
    large seeds reach this unrounded, and their sum is zero if they cancel. The reverse pass
    runs through this last. It divides by a p above one before it undoes the factors, which
    leaves more room. It divides by a p below one, and by (s/p)², which can round, after it
    has added the groups.

    Seeds of two groups can cancel, though each sum alone would overflow without its factor.
    So the reverse pass starts from the large group and brings its sum only to the scale of
    the next group before it adds that one. What the next group can cancel fits there, and a
    sum that does not fit belongs to a gradient that overflows. A raised group, with e > 0,
    is added without its factor, since the sum so far may not fit at that scale."""
    power, ratio = power_below(size), power_below(size) / size
    below, above = kernels.where(power < 1, power, 1), kernels.where(power > 1, power, 1)

    def copies(exponents):
        shared, held = scaled_toeplitz(varied, ratio * ratio / below), 0
        for exponent in exponents:
            lowered = kernels.where(exponent < 0, exponent, 0)
            shared, held = toeplitz_times_power(shared, held - lowered), lowered
            yield scaled_toeplitz(toeplitz_times_power(shared, lowered - exponent), 1 / above)

    return tuple(copy for exponents in powers for copy in copies(exponents))


def cotangent_ranges(t: Toeplitz, parts, *, divided_first=True):
    """Three groups of the entries of a real cotangent w, for a pullback through T⁻¹, and the
    exponent e of a factor 2ᵉ for each. The small group comes first, as `unit_copies` needs.
    The real and imaginary parts of a cotangent have their own groups and exponents.

    The pullback adds terms of size |w|/|T|, and its result has size |w|/|T|². It is bilinear
    in w and T, so w can take 2ᵉ while the stored entries of T, which the pullback reaches
    last, take 2⁻ᵉ. One factor for all of w would push its small entries to zero when large
    ones need e < 0, and would leave them there when large ones forbid e > 0.

    The large group has the entries close to the largest one. The middle group has the same
    for the largest of the others, and the small group has the rest. So large seeds that
    cancel do so before much smaller ones are added, and those are not rounded away beside
    some of them. Inside a group the sums follow ordinary floating-point addition. NaN and
    infinity are in the middle group.

    Seeds in two groups can cancel too, so a factor must not round: it is a power of two. The
    tests compare exponents, since |w|/|T| itself can overflow. A pullback that adds terms
    of size |w| before it divides by |T| needs room for those too."""
    size = toeplitz_size(t)
    top = np.finfo(canonical_dtype(size.dtype)).maxexp
    limit = top - (_SUM_HEADROOM * int(t.n)).bit_length()

    def exponent(x):
        return kernels.frexp(x)[1]

    scale = exponent(size)
    below, above = kernels.where(scale < 0, scale, 0), kernels.where(scale > 0, scale, 0)
    room = limit + (scale if divided_first else below)
    moderate, smallest = top // 2 + 2 * below, above - top // 2
    smallest = kernels.where(smallest < moderate, smallest, moderate)
    magnitude = kernels.abs(parts)
    finite = kernels.isfinite(magnitude)
    magnitude = kernels.where(finite, magnitude, 0)
    # Sums of powers of two do not round inside a group of this width.
    digits = np.finfo(canonical_dtype(size.dtype)).nmant + 1
    width = max(digits - int(parts.shape[-1]).bit_length(), 2)

    def largest(group):
        values = kernels.where(group, magnitude, 0)
        values = kernels.max(values, axis=1) if parts.ndim > 1 else values
        # An empty group has only zero weights, so any factor is harmless.
        return exponent(kernels.where(values > 0, values, 1))

    def beside(peak):
        return exponent(magnitude) > (peak[:, None] if parts.ndim > 1 else peak) - width

    def power(peak, raised_below):
        raised = kernels.where(peak < raised_below, moderate - peak, 0)
        return kernels.where(peak > room, room - peak, raised)

    high_peak = largest(finite)
    high = finite & beside(high_peak)
    middle_peak = largest(finite & ~high)
    middle = ~high & (beside(middle_peak) | ~finite)
    low = ~(high | middle)
    # The small group can be wide, so it is raised whenever there is room.
    return (
        (low, power(largest(low), moderate)),
        (middle, power(middle_peak, smallest)),
        (high, power(high_peak, smallest)),
    )


def balanced_pullback(query, cotangent, scalar_of):
    """The scalar of a pullback through a Toeplitz inverse, for a cotangent of any size.

    The pullback is linear in the cotangent, so it runs once for each range of its real and
    of its imaginary part, and the results add. A single seed needs one run for each part."""
    t = inverted_toeplitz(query)
    if t is None or not all(map(int, cotangent.shape)):
        return scalar_of(cotangent)
    parts, size = real_parts(cotangent), toeplitz_size(t)
    ranges = cotangent_ranges(t, parts, divided_first=query.method is None)
    if not cotangent.shape:
        ranges = ranges[-1:]
    scalars, powers = [], []
    for i in range(int(parts.shape[0])):
        powers.append([power[i] for _, power in ranges])
        for group, power in ranges:
            seed = kernels.where(group[i], parts[i], 0) if cotangent.shape else parts[i]
            seed = times_power(seed, power[i])
            scalars.append(scalar_of(kernels.complex(0, seed) if i else seed, size))

    def balanced(operator):
        copies = unit_copies(operator.operand, size, powers)
        return reduce(
            lambda x, y: x + y,
            (
                scalar(replace(operator, operand=varied))
                for scalar, varied in zip(scalars, copies, strict=True)
            ),
        )

    return balanced


def toeplitz_coordinates(a: Toeplitz):
    """The full first column and row in the operator's orientation."""
    column = kernels.pad(kernels.astype(a.column, dtype=a.dtype), after=a.n - a.column.shape[0])
    row = (
        kernels.conj(column)
        if a.row is None
        else kernels.pad(kernels.astype(a.row, dtype=a.dtype), after=a.n - a.row.shape[0])
    )
    row = kernels.concatenate((column[:1], row[1:]))
    if a.orientation in ("transpose", "adjoint"):
        column, row = row, column
    if a.orientation in ("conjugate", "adjoint"):
        column, row = kernels.conj(column), kernels.conj(row)
    return column, row
