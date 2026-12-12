"""Thin polar and Gram spectral queries, and compact rank-one update products."""

from dataclasses import replace
from functools import reduce
from operator import matmul
from typing import Any

from .. import checks, kernels
from ..calculus import derivatives, norms, protocols, spectral, tangents
from ..calculus.closure_parts import weighted_dense_parts
from ..calculus.derivatives import apply_pullback, operator_variation
from ..calculus.derivatives import columns as _columns
from ..calculus.derivatives import pair as _pair
from ..calculus.lowrank import thin_parts
from ..calculus.protocols import coordinates
from ..calculus.references import WY
from ..calculus.tangents import apply_tangent
from ..fields import array_leaves, map_leaves, map_nodes
from ..ir import ask, guard, hold, require, verify_promise
from ..operators import (
    AppliedFunction,
    Block,
    Dense,
    Diagonal,
    Identity,
    MatrixFunction,
    Product,
    SingularValueFunction,
    Sum,
    block,
    dense,
    diag,
    operators_in,
    same,
)
from ..planner.internal_queries import ResidualAction
from ..properties import full_column_rank, invertible, isometric, positive_definite, unitary
from ..queries import (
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
    svdvals,
    working_precision,
)
from ..result import Status
from ..rules import forms as factored_forms
from ..rules.core import Pullback, derivative, fact, factorization, reduction, tangent
from ..rules.forwarding import as_original, forward_query
from .matrix_functions import inv_sqrtm
from .singular_values import singular_nodes
from .spectral import matrix_array, singular_triplets

Array = Any
POLAR = "N. J. Higham, SIAM J. Sci. Stat. Comput. 7 (1986), 1160–1174"


def polar_argument(a):
    """X and the inverse-root expression when its Gram acts on the shorter side."""
    if isinstance(a, Product):
        for i in (-1, 0):
            function = a.factors[i]
            if not isinstance(function, AppliedFunction):
                continue
            x = reduce(matmul, a.factors[:-1] if i == -1 else a.factors[1:])
            gram = factored_forms.gram_factor(function.operand)
            if i == -1 and x.shape[1] <= x.shape[0] and gram is not None and same(gram, x.H):
                return x, function
            if i == 0 and x.shape[0] <= x.shape[1] and gram is not None and same(gram, x):
                return x, function
    return None


def _is_polar(a):
    if isinstance(a, SingularValueFunction):
        return _full_polar(a) and a.rank != 0
    parts = polar_argument(a)
    if parts is None:
        return False
    function = parts[1].function
    return function is inv_sqrtm or function == MatrixFunction("fractional_matrix_power", -0.5)


def _singular_forms(a):
    x = a.operand if isinstance(a, SingularValueFunction) else polar_argument(a)[0]
    if isinstance(x, (Diagonal, Identity)):
        return (factored_forms.FormRequest(x, factored_forms.isometric),)
    return (
        factored_forms.FormRequest(
            x, factored_forms.isometric if thin_parts(x) is not None else factored_forms.dense
        ),
    )


def _singular_basis(x, stored):
    if isinstance(stored, Dense):
        if x.shape[0] >= x.shape[1]:
            return kernels.svd(stored.in_orientation(stored.matrix))
        adjoint = stored.H
        v, sigma, uh = kernels.svd(adjoint.in_orientation(adjoint.matrix))
        return uh.conj().T, sigma, v.conj().T

    left, sigma, right = spectral.singular_parts(stored)
    dtype = working_precision(x)
    order = kernels.argsort(-sigma)
    u = kernels.gather(matrix_array(left, dtype).T, order).T
    vh = kernels.gather(matrix_array(right, dtype).conj().T, order)
    return u, kernels.gather(sigma, order), vh


def _full_polar(a):
    return a.function is None and a.rtol is None and a.rank in (None, min(a.shape))


@fact(
    unitary,
    when=invertible,
    where=lambda a: _full_polar(a) and a.shape[0] == a.shape[1],
    proof="Structax.PolarSVD.square_unitary",
)
def square_polar_unitary(a: SingularValueFunction):
    """A full square polar factor of an invertible map is unitary."""
    return (a.operand,)


@fact(
    isometric,
    when=full_column_rank,
    where=lambda a: _full_polar(a) and a.shape[0] > a.shape[1],
    proof="Structax.PolarSVD.compact_polar",
)
def tall_polar_isometric(a: SingularValueFunction):
    """A full tall polar factor of a full-column-rank map has orthonormal columns."""
    return (a.operand,)


@reduction(
    Apply,
    batchable=True,
    where=_is_polar,
    forms=_singular_forms,
    proof="Structax.PolarWY.polar",
    reference=POLAR,
)
def apply_polar(a: Product | SingularValueFunction, forms: Any, vector: Array) -> Array:
    """Apply the thin polar factor U Vᴴ of X without forming its Gram matrix."""
    x, function = (a.operand, None) if isinstance(a, SingularValueFunction) else polar_argument(a)
    dtype = apply(a, vector).output_spec(frozenset())[1]
    u, sigma, vh = _singular_basis(x, forms[0])
    finite = kernels.all(kernels.isfinite(sigma))
    positive = kernels.all(kernels.where(finite, sigma > 0, True)) & (
        int(sigma.shape[0]) == min(map(int, x.shape))
    )
    domain = (
        require(positive, Status.VIOLATED)
        if function is None
        else verify_promise(positive_definite, function.operand, positive)
    )
    valid = require(
        finite
        & kernels.all(kernels.isfinite(u))
        & kernels.all(kernels.isfinite(vh))
        & kernels.all(spectral.resolved_singular_values(x, sigma))
    )
    hold("u", u)
    hold("sigma", guard(sigma, valid, domain))
    hold("vh", vh)
    value = u @ (vh @ vector)
    resolved = require(kernels.all(kernels.isfinite(value), axis=0), per_column=vector.ndim == 2)
    return as_original(guard(value, valid, domain, resolved), dtype)


def polar_variation(varied, rhs, held, fixed):
    """Apply the polar tangent through the Sylvester equation in singular coordinates."""
    x = varied.operand if isinstance(varied, SingularValueFunction) else polar_argument(varied)[0]
    u, sigma, vh = held["u"], held["sigma"], held["vh"]
    # A nested inverse or matrix function needs the saved input for its own variation.
    if isinstance(fixed, SingularValueFunction):
        fixed_x = fixed.operand
    else:
        parts = polar_argument(fixed)
        fixed_x = parts[0] if parts is not None else None
    n = sigma.shape[0]
    if not int(n):
        return kernels.zeros((x.shape[0], *rhs.shape[1:]), dtype=working_precision(x, rhs))
    uh, v = u.conj().T, vh.conj().T
    rhs_columns = _columns(rhs)
    coordinates = vh @ rhs_columns

    def row(i, s):
        vi = kernels.gather(vh, i).conj()
        ui = kernels.gather(uh, i).conj()
        column = uh @ operator_variation(fixed_x, x, vi)
        adjoint_column = vh @ operator_variation(
            fixed_x.H if fixed_x is not None else None, x.H, ui
        )
        scale = kernels.maximum(s, sigma)
        skew = adjoint_column.conj() / scale - column.conj() / scale
        omega = skew / (s / scale + sigma / scale)
        return kernels.sum(omega[:, None] * coordinates, axis=0)

    result = u @ kernels.map(row, (kernels.arange(n=n), sigma), count=n)
    if x.shape[0] > x.shape[1]:
        change = operator_variation(fixed_x, x, v @ (coordinates / sigma[:, None]))
        result += change - u @ (uh @ change)
    elif x.shape[0] < x.shape[1]:
        change = operator_variation(fixed_x, x, rhs_columns - v @ coordinates)
        result += u @ ((uh @ change) / sigma[:, None])
    return as_original(result[:, 0] if rhs.ndim == 1 else result, working_precision(x, rhs))


@tangent(
    Apply,
    specializes=apply_tangent,
    producers=(apply_polar,),
    proof="Structax.PolarWY.sylvester",
    reference="E. S. Gawlik and M. Leok, SIAM J. Matrix Anal. Appl. 38 (2017), 1354–1379",
)
def polar_tangent(query: Apply, value: Array, d: Any, *, held) -> Array:
    """Solve the polar Sylvester equation in the held singular bases."""
    u, vh = held["u"], held["vh"]
    return d(
        lambda q: (
            u @ (vh @ q.vector) + polar_variation(q.operator, query.vector, held, query.operator)
        )
    )


@derivative(
    Apply,
    specializes=apply_pullback,
    producers=(apply_polar,),
    proof="Structax.PolarWY.sylvester",
    reference="E. S. Gawlik and M. Leok, SIAM J. Matrix Anal. Appl. 38 (2017), 1354–1379",
)
def polar_pullback(query: Apply, value: Array, cotangent: Array, *, held) -> Pullback:
    """Transpose the polar variation with the singular bases and values fixed."""
    u, vh = held["u"], held["vh"]
    b = query.vector
    adjoint = vh.conj().T @ (u.conj().T @ cotangent)
    return Pullback(
        {"vector": as_original(adjoint, b.dtype)},
        lambda operator: _pair(cotangent, polar_variation(operator, b, held, query.operator)),
    )


def _empty_basis(a):
    dtype = working_precision(a)
    u = kernels.zeros((a.shape[0], 0), dtype=dtype)
    s = kernels.real(kernels.zeros((0,), dtype=dtype))
    vh = kernels.zeros((0, a.shape[1]), dtype=dtype)
    return u, s, vh, s


def _map_weights(a, s, statuses):
    finite = kernels.all(kernels.isfinite(s))
    if a.function is None:
        if a.rtol is not None:
            kept = spectral.kept_singular_values(s, a.rtol)
        else:
            rank = min(map(int, a.shape)) if a.rank is None else a.rank
            order = kernels.sort(s)
            retained = order[-rank:] if rank else order[:0]
            enough = (rank <= int(s.shape[0])) & kernels.all(retained > 0)
            statuses.append(require(kernels.where(finite, enough, True), Status.VIOLATED))
            threshold = checks.tolerance(max(a.shape), s.dtype) * (
                order[-1] if int(s.shape[0]) else 0
            )
            tail = order[-rank - 1] if rank < int(s.shape[0]) else 0
            separated = retained[0] - tail > threshold if int(retained.shape[0]) else True
            statuses.append(require(kernels.where(finite, separated, True)))
            statuses.append(
                require(kernels.where(finite & separated, tail <= threshold, True), Status.VIOLATED)
            )
            kept = s > threshold
        return kernels.astype(kept, dtype=s.dtype)

    weights, allowed, resolved = singular_nodes(a, s)
    zero = kernels.zeros((1,), dtype=s.dtype, like=s)
    f0, allowed0, finite0 = singular_nodes(a, zero)
    vanishes = kernels.all(allowed0 & finite0 & kernels.eq(f0, 0))
    square_basis = a.shape[0] == a.shape[1] == s.shape[0]
    statuses.extend(
        (
            require(
                kernels.all(allowed)
                & kernels.where(vanishes, True, kernels.all(s > 0) & square_basis),
                Status.VIOLATED,
            ),
            require(
                kernels.all(resolved)
                & kernels.where(
                    vanishes, True, kernels.all(spectral.resolved_singular_values(a, s))
                )
            ),
        )
    )
    return weights


@reduction(
    (Apply, Trace, Norm, Entries, QuadraticForm, DiagonalEntries, DenseEntries),
    where=lambda q: (
        isinstance(q.operator, SingularValueFunction)
        and isinstance(q.operator.operand, (Diagonal, Identity))
    ),
    batchable=True,
    proof="Structax.PolarSVD.singular_function",
)
def diagonal_singular_value_function(query: Query):
    """Map the magnitudes of diagonal entries while retaining their complex phases."""
    a = query.operator
    entries = kernels.astype(ask(diagonal(a.operand)), dtype=working_precision(a))
    s = kernels.abs(entries)
    statuses = [require(kernels.all(kernels.isfinite(s)))]
    weights = _map_weights(a, s, statuses)
    phase = kernels.where(s > 0, entries / kernels.where(s > 0, s, 1), 1)
    hold("phase", phase)
    hold("sigma", s)
    hold("weights", weights)
    diagonal_values = guard(phase * weights, *statuses)
    return forward_query(query, diag(diagonal_values))


@reduction(ResidualAction, batchable=True, proof="Structax.PolarSVD.singular_function")
def residual_singular_value_function(a: SingularValueFunction, vector):
    """Evaluate the defining singular map on the candidate solution."""
    return ask(apply(a, vector), per_column=True)


def _map_data(a, forms):
    u, s, vh = _singular_basis(a.operand, forms[0])
    finite = kernels.all(kernels.isfinite(s))
    statuses = [require(finite)]
    weights = _map_weights(a, s, statuses)
    hold("u", u)
    hold("sigma", s)
    hold("vh", vh)
    weights = guard(weights, *statuses)
    hold("weights", weights)
    return u, s, vh, weights


@reduction(
    Apply,
    batchable=True,
    where=lambda a: not _full_polar(a) or a.rank == 0,
    forms=_singular_forms,
    proof="Structax.PolarSVD.singular_function",
)
def apply_singular_value_function(a: SingularValueFunction, forms, vector):
    """Scale paired singular coordinates, including only resolved retained modes."""
    u, _, vh, weights = _map_data(a, forms)
    return as_original((u * weights) @ (vh @ vector), working_precision(a, vector))


def _scalar_slope(fn, s):
    if getattr(fn, "derivative", True) is None and fn.taylor is None:
        return kernels.directional(
            lambda x: fn.scalar(x) + 0 * x, (s,), (kernels.ones(s.shape, dtype=s.dtype),)
        )
    return fn.slope(s)


def _variation_factors(varied, held, fixed, *, centered=False):
    """Two low-rank terms dF = L Vᴴ + U Rᴴ, including both normal components."""
    u, s, vh, w = (held[name] for name in ("u", "sigma", "vh", "weights"))
    v, uh = vh.conj().T, u.conj().T
    x = varied.operand

    def change(base, op, vectors):
        image = operator_variation(base, op, vectors)
        return image - operator_variation(base, base, vectors) if centered else image

    image = change(fixed.operand, x, v)
    projected = uh @ image
    herm = (projected + projected.conj().T) / 2
    skew = (projected - projected.conj().T) / 2
    gap = s[:, None] - s
    scale = kernels.maximum(s[:, None], s)
    equal = kernels.eq(gap, 0)
    zeros = kernels.eq(scale, 0)
    safe = kernels.where(zeros, 1, scale)
    diff = (w[:, None] - w) / kernels.where(equal, 1, gap)
    total = s[:, None] / safe + s / safe
    plus = (w[:, None] / safe + w / safe) / kernels.where(zeros, 1, total)
    slope = 0
    if varied.function is not None:
        slope = _scalar_slope(varied.function, s)
        # A rotation of a repeated singular space can split its computed nodes
        # by a few ulps. The midpoint slope avoids subtractive cancellation.
        close = kernels.abs(gap) <= checks.tolerance(max(varied.shape), s.dtype) * scale
        midpoint = s[:, None] + (s - s[:, None]) / 2
        diff = kernels.where(close, _scalar_slope(varied.function, midpoint), diff)
    core = kernels.where(equal, slope, diff) * herm + kernels.where(zeros, slope, plus) * skew

    left = u @ core
    ratio = kernels.where(s > 0, w / kernels.where(s > 0, s, 1), slope)
    if u.shape[0] > s.shape[0]:
        left += (image - u @ projected) * ratio
    if v.shape[0] > s.shape[0]:
        right = (change(fixed.operand.H, x.H, u) - v @ projected.conj().T) * ratio
    else:
        right = kernels.zeros(v.shape, dtype=v.dtype)
    return left, right


def linearize_nested_singular_maps(query, primal_slots):
    """Keep nested singular bases on the primal side of a directional or adjoint program.

    A containing sum or product needs both F(A) and its first variation. In its
    differentiated expression use F(A₀) + DF(A₀)[A − A₀], which has the same
    value and differential at A₀. Only the factor actions depend on moving slots.
    A root singular-map rule already has its own saved bases and differential.
    """
    if isinstance(query.operator, SingularValueFunction) or not any(
        isinstance(part, SingularValueFunction) for part in operators_in(query.operator)
    ):
        return query

    def linearize(node):
        if not isinstance(node, SingularValueFunction):
            return node
        if all(slot not in primal_slots for slot in array_leaves(node)):
            return node
        fixed = map_leaves(node, lambda _, slot: primal_slots.get(slot, slot))
        parts = thin_parts(fixed.operand)
        count = None if parts is None else int(parts[0].shape[1])
        if count == 0:
            return fixed
        u, s, v = ask(singular_triplets(fixed.operand, k=count))
        statuses = []
        w = guard(_map_weights(fixed, s, statuses), *statuses)
        data = {"u": u, "sigma": s, "vh": v.conj().T, "weights": w}
        # Center the variation before the outer product rule: its value at
        # the primal point is zero even when the operand is itself nonlinear.
        left, right = _variation_factors(node, data, fixed, centered=True)
        return dense(u * w + left) @ dense(v).H + dense(u) @ dense(right).H

    return replace(query, operator=map_nodes(query.operator, linearize))


def _diagonal_data(held):
    if "phase" not in held:
        return held
    eye = kernels.eye(n=held["sigma"].shape[0], dtype=held["phase"].dtype)
    return {**held, "u": eye * held["phase"], "vh": eye}


def _singular_variation(varied, rhs, held, fixed):
    left, right = _variation_factors(varied, held, fixed)
    return left @ (held["vh"] @ rhs) + held["u"] @ (right.conj().T @ rhs)


@tangent(
    Apply,
    specializes=apply_tangent,
    producers=(apply_singular_value_function, diagonal_singular_value_function),
    proof="Structax.PolarSVD.loewner_blocks",
)
def singular_value_function_tangent(query: Apply, value, d, *, held):
    """Differentiate the scalar images and paired singular subspaces."""
    if query.operator.rank == 0:
        return kernels.zeros(value.shape, dtype=value.dtype)
    held = _diagonal_data(held)
    basis = held["u"] * held["weights"]
    return d(
        lambda q: (
            basis @ (held["vh"] @ q.vector)
            + _singular_variation(q.operator, query.vector, held, query.operator)
        )
    )


@derivative(
    Apply,
    specializes=apply_pullback,
    producers=(apply_singular_value_function, diagonal_singular_value_function),
    proof="Structax.PolarSVD.loewner_blocks",
)
def singular_value_function_pullback(query: Apply, value, cotangent, *, held):
    """Transpose the real-linear singular-value differential with held bases."""
    if query.operator.rank == 0:
        return Pullback(
            {"vector": kernels.zeros(query.vector.shape, dtype=query.vector.dtype)}, None
        )
    held = _diagonal_data(held)
    adjoint = held["vh"].conj().T @ ((held["u"] * held["weights"]).conj().T @ cotangent)
    return Pullback(
        {"vector": as_original(adjoint, query.vector.dtype)},
        lambda op: _pair(cotangent, _singular_variation(op, query.vector, held, query.operator)),
    )


def _mapped_query(q):
    return isinstance(q.operator, SingularValueFunction) and q.method is None


def _fixed_data(query, held):
    if "weights" in held:
        return _diagonal_data(held)
    if query.operator.rank == 0:
        return dict(zip(("u", "sigma", "vh", "weights"), _empty_basis(query.operator), strict=True))
    # Another reduction can win for a readout. Recover only fixed coordinates
    # in that case, so differentiating a scalar query never varies an SVD.
    u, s, v = ask(singular_triplets(query.operator.operand))
    a = query.operator
    if a.rtol is not None:
        w = kernels.astype(spectral.kept_singular_values(s, a.rtol), dtype=s.dtype)
    elif a.function is not None:
        w = singular_nodes(a, s)[0]
    else:
        rank = min(map(int, a.shape)) if a.rank is None else a.rank
        w = kernels.astype(kernels.arange(n=s.shape[0]) < rank, dtype=s.dtype)
    return {"u": u, "sigma": s, "vh": v.conj().T, "weights": w}


@reduction(
    QuadraticForm, forms=_singular_forms, batchable=True, proof="Structax.PolarSVD.singular_quad"
)
def quadratic_form_singular_value_function(a: SingularValueFunction, forms, vector):
    """Contract bᴴ U diag(f(s)) Vᴴ b in the paired bases."""
    u, _, vh, w = _map_data(a, forms)
    return kernels.sum(vector.conj() * ((u * w) @ (vh @ vector)), axis=0)


@reduction(Trace, forms=_singular_forms, proof="Structax.PolarSVD.singular_trace")
def trace_singular_value_function(a: SingularValueFunction, forms):
    """Contract paired columns to read the trace in singular coordinates."""
    u, _, vh, w = _map_data(a, forms)
    return kernels.sum((u * w) * vh.T)


@reduction(Entries, forms=_singular_forms, proof="Structax.PolarSVD.singular_entry")
def entries_singular_value_function(a: SingularValueFunction, forms, rows, cols):
    """Gather the requested basis rows and contract their singular coordinates."""
    u, _, vh, w = _map_data(a, forms)
    rows, cols, statuses = coordinates(a, rows, cols)
    if not all(map(int, a.shape)):
        return guard(kernels.zeros(rows.shape, dtype=working_precision(a)), *statuses)
    return guard(
        kernels.sum(kernels.gather(u, rows) * w * kernels.gather(vh.T, cols), axis=1), *statuses
    )


@reduction(Norm, forms=_singular_forms, proof="Structax.SelectionLowRank.frobenius_singular")
def norm_singular_value_function(a: SingularValueFunction, forms, ord):
    """Unitary invariance reduces both norms to the mapped singular values."""
    _, _, _, w = _map_data(a, forms)
    if not int(w.shape[0]):
        return kernels.sum(w)
    return checks.column_norm(w) if ord == "fro" else kernels.max(kernels.abs(w))


def _read_variation(q, a, value, data):
    if a.rank == 0 or min(a.shape) == 0:
        return kernels.zeros(value.shape, dtype=value.dtype)
    u, vh, w = data["u"], data["vh"], data["weights"]
    if isinstance(q, Norm):
        if a.function is None:
            return kernels.zeros((), dtype=value.dtype)
        image = operator_variation(q.operator.operand, a.operand, vh.conj().T)
        ds = kernels.real(kernels.sum(u.conj() * image, axis=0))
        dw = ds * _scalar_slope(a.function, data["sigma"])
        if q.ord == "fro":
            return guard(
                kernels.sum(dw * (w / kernels.where(value > 0, value, 1))), require(value > 0)
            )
        magnitudes = kernels.abs(w)
        top = kernels.max(magnitudes)
        leading = top - magnitudes <= checks.tolerance(max(a.shape), w.dtype) * top
        unique = kernels.eq(kernels.sum(kernels.astype(leading, dtype="index")), 1)
        return guard(
            kernels.sum(kernels.where(leading, dw * kernels.where(w >= 0, 1, -1), 0)),
            require(unique & (value > 0)),
        )
    left, right = _variation_factors(a, data, q.operator)
    if isinstance(q, Trace):
        return kernels.sum(left * vh.T) + kernels.sum(u * right.conj())
    if isinstance(q, Entries):
        rows, cols, statuses = coordinates(a, q.rows, q.cols)
        return guard(
            kernels.sum(
                kernels.gather(left, rows) * kernels.gather(vh.T, cols)
                + kernels.gather(u, rows) * kernels.gather(right.conj(), cols),
                axis=1,
            ),
            *statuses,
        )
    change = left @ (vh @ q.vector) + u @ (right.conj().T @ q.vector)
    return kernels.sum(q.vector.conj() * change, axis=0)


def _quad_actions(b, data):
    weighted = data["u"] * data["weights"]
    vh = data["vh"]
    return weighted @ (vh @ b), vh.conj().T @ (weighted.conj().T @ b)


def _read_tangent(query, value, d, *, held, original):
    """Contract the singular-value differential with the requested scalar or entry functional."""
    data = _fixed_data(original, held)
    if isinstance(query, QuadraticForm):
        image, adjoint = _quad_actions(query.vector, data)
        return d(
            lambda q: (
                kernels.sum(q.vector.conj() * image + adjoint.conj() * q.vector, axis=0)
                + _read_variation(original, q.operator, value, data)
            )
        )
    return d(lambda q: _read_variation(original, q.operator, value, data))


def _read_pullback(query, value, cotangent, *, held, original):
    """Transpose the contraction of the singular-value differential in the real pairing."""
    data = _fixed_data(original, held)
    arguments = {}
    if isinstance(query, QuadraticForm):
        image, adjoint = _quad_actions(query.vector, data)
        arguments["vector"] = as_original(
            image * cotangent.conj() + adjoint * cotangent, query.vector.dtype
        )
    return Pullback(
        arguments, lambda a: _pair(cotangent, _read_variation(original, a, value, data))
    )


def _readout_differentials():
    for query, forward, reverse, predicate in (
        (Trace, tangents.trace_tangent, derivatives.trace_pullback, _mapped_query),
        (Entries, protocols.entries_tangent, protocols.entries_pullback, _mapped_query),
        (
            QuadraticForm,
            tangents.quadratic_form_tangent,
            derivatives.quadratic_form_pullback,
            _mapped_query,
        ),
        (
            Norm,
            norms.norm_tangent,
            norms.norm_pullback,
            lambda q: _mapped_query(q) and q.ord == "fro",
        ),
        (
            Norm,
            norms.spectral_norm_tangent,
            norms.spectral_norm_pullback,
            lambda q: _mapped_query(q) and q.ord == 2,
        ),
    ):
        for base, decorator, body in (
            (forward, tangent, _read_tangent),
            (reverse, derivative, _read_pullback),
        ):
            rule = decorator(
                query, where=predicate, specializes=base, proof="Structax.PolarSVD.loewner_blocks"
            )(body)
            yield replace(rule, name="singular_value_function_" + base.name)


@reduction(
    Trace,
    where=lambda a: (
        a.function in (MatrixFunction("sqrtm"), MatrixFunction("fractional_matrix_power", 0.5))
        and factored_forms.gram_factor(a.operand) is not None
    ),
    proof="Structax.PolarWY.trace_sqrt_gram",
    reference=POLAR,
)
def trace_sqrt_gram(a: AppliedFunction) -> Array:
    """The trace of the square root of a Gram matrix is the sum of the singular values."""
    values = ask(svdvals(factored_forms.gram_factor(a.operand)))
    result = kernels.sum(values)
    return as_original(
        guard(result, require(kernels.isfinite(result))),
        Trace(operator=a).output_spec(frozenset())[1],
    )


def _rank_one_steps(a):
    if not isinstance(a, Product):
        return None
    left, right = [], []
    for factor in a.factors:
        if not isinstance(factor, Sum) or len(factor.terms) != 2:
            return None
        identity, update = factor.terms
        one, weight = factor.weights
        if not isinstance(identity, Identity):
            identity, update = update, identity
            one, weight = weight, one
        if (
            not isinstance(identity, Identity)
            or type(one) not in (int, float, complex)
            or one != 1
            or not isinstance(update, Product)
            or len(update.factors) != 2
        ):
            return None
        u, vh = update.factors
        if u.shape[1] != 1:
            return None
        left.append(-weight * u)
        right.append(vh.H)
    return block((left,)), block((right,))


def _panel_columns(a):
    if len(a.rows) != 1:
        return None
    columns = []
    for part in a.rows[0]:
        stored = weighted_dense_parts(part)
        if stored is None or stored[0].shape[1] != 1:
            return None
        part, weight = stored
        columns.append((part, weight))
    return columns


@factorization(
    factored_forms.dense,
    where=lambda a: _panel_columns(a) is not None,
    proof="Structax.PolarWY.panel_entries",
)
def pack_columns(a: Block) -> Dense:
    """Form a row of stored column blocks by concatenating its weighted columns."""
    columns = (weight * part.in_orientation(part.matrix) for part, weight in _panel_columns(a))
    return dense(kernels.concatenate(tuple(columns), axis=1))


def _panel_cross(a):
    if len(a.factors) != 2:
        return None
    left, right = a.factors
    if isinstance(left, Block) and isinstance(right, Block):
        if _panel_columns(left.H) is not None and _panel_columns(right) is not None:
            return left.H, right
    return None


@factorization(
    factored_forms.dense,
    where=lambda a: _panel_cross(a) is not None,
    forms=lambda a: tuple(
        factored_forms.FormRequest(p, factored_forms.dense) for p in _panel_cross(a)
    ),
    proof="Structax.PolarWY.panel_cross",
)
def cross_columns(a: Product, forms: Any) -> Dense:
    """Multiply two packed panels as Vᴴ U."""
    v, u = (stored.in_orientation(stored.matrix) for stored in forms)
    return dense(v.conj().T @ u)


def _wy_forms(a):
    u, v = _rank_one_steps(a)
    return tuple(factored_forms.FormRequest(p, factored_forms.dense) for p in (u, v, v.H @ u))


@reduction(
    Apply,
    batchable=True,
    where=lambda a: _rank_one_steps(a) is not None,
    forms=_wy_forms,
    proof="Structax.PolarWY.wy_append",
    reference=WY,
)
def apply_compact_wy(a: Product, forms: Any, vector: Array) -> Array:
    """Apply I − U T Vᴴ with T the inverse of I + strictUpper(Vᴴ U)."""
    u, v, cross = (stored.in_orientation(stored.matrix) for stored in forms)
    # Substitution with a unit upper triangle only reads the strict upper entries.
    coordinates = kernels.solve_triangular(cross, v.conj().T @ vector, lower=False, unit=True)
    result = vector - u @ coordinates
    finite = kernels.isfinite(result)
    status = require(kernels.all(finite, axis=0), per_column=vector.ndim == 2)
    return as_original(guard(result, status), apply(a, vector).output_spec(frozenset())[1])


rules = (
    quadratic_form_singular_value_function,
    trace_singular_value_function,
    entries_singular_value_function,
    norm_singular_value_function,
    *_readout_differentials(),
    square_polar_unitary,
    tall_polar_isometric,
    diagonal_singular_value_function,
    residual_singular_value_function,
    apply_singular_value_function,
    singular_value_function_tangent,
    singular_value_function_pullback,
    apply_polar,
    polar_tangent,
    polar_pullback,
    trace_sqrt_gram,
    pack_columns,
    cross_columns,
    apply_compact_wy,
)
