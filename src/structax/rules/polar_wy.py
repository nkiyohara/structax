"""Thin polar and Gram spectral queries, and compact rank-one update products."""

from functools import reduce
from operator import matmul
from typing import Any

from .. import kernels
from ..functions.matrix_functions import inv_sqrt
from ..ir import ask, check, guard, hold, verify
from ..operators import (
    Applied,
    Block,
    Dense,
    Identity,
    MatrixFunction,
    Product,
    Sum,
    block,
    dense,
    same,
)
from ..properties import positive_definite
from ..queries import Apply, Trace, apply, svdvals, working_precision
from . import shapes, spectral
from .closure_parts import weighted_dense_parts
from .core import Pullback, derivative, factorization, reduction, tangent
from .derivatives import _apply, _columns, _pair, apply_pullback
from .forwarding import as_original
from .tangents import apply_tangent

Array = Any
POLAR = "N. J. Higham, SIAM J. Sci. Stat. Comput. 7 (1986), 1160–1174"
WY = "R. Schreiber and C. Van Loan, SIAM J. Sci. Stat. Comput. 10 (1989), 53–57"


def polar_argument(a):
    """X and the inverse-root expression when its Gram acts on the shorter side."""
    if isinstance(a, Product):
        for i in (-1, 0):
            function = a.factors[i]
            if not isinstance(function, Applied):
                continue
            x = reduce(matmul, a.factors[:-1] if i == -1 else a.factors[1:])
            gram = shapes.gram_factor(function.operand)
            if i == -1 and x.shape[1] <= x.shape[0] and gram is not None and same(gram, x.H):
                return x, function
            if i == 0 and x.shape[0] <= x.shape[1] and gram is not None and same(gram, x):
                return x, function
    return None


def _is_polar(a):
    parts = polar_argument(a)
    if parts is None:
        return False
    function = parts[1].function
    return function is inv_sqrt or function == MatrixFunction("power", -0.5)


@reduction(
    Apply,
    batchable=True,
    where=_is_polar,
    forms=lambda a: (shapes.Request(polar_argument(a)[0], shapes.dense),),
    proof="Structax.PolarWY.polar",
    reference=POLAR,
)
def apply_polar(a: Product, forms: Any, vector: Array) -> Array:
    """Apply the thin polar factor U Vᴴ of X without forming its Gram matrix."""
    x, function = polar_argument(a)
    (stored,) = forms
    m, n = x.shape
    dtype = apply(a, vector).result(frozenset())[1]
    if m >= n:
        u, sigma, vh = kernels.svd(stored.oriented(stored.matrix))
    else:
        adjoint = stored.H
        v, sigma, uh = kernels.svd(adjoint.oriented(adjoint.matrix))
        u, vh = uh.conj().T, v.conj().T
    finite = kernels.all(kernels.isfinite(sigma))
    domain = verify(
        positive_definite, function.operand, kernels.all(kernels.where(finite, sigma > 0, True))
    )
    valid = check(
        finite
        & kernels.all(kernels.isfinite(u))
        & kernels.all(kernels.isfinite(vh))
        & kernels.all(spectral.resolved_singular_values(x, sigma))
    )
    hold("u", u)
    hold("sigma", guard(sigma, valid, domain))
    hold("vh", vh)
    value = u @ (vh @ vector)
    resolved = check(kernels.all(kernels.isfinite(value), axis=0), per_column=vector.ndim == 2)
    return as_original(guard(value, valid, domain, resolved), dtype)


def polar_variation(varied, rhs, held):
    """Apply the polar tangent through the Sylvester equation in singular coordinates."""
    x, _ = polar_argument(varied)
    u, sigma, vh = held["u"], held["sigma"], held["vh"]
    n = sigma.shape[0]
    if not int(n):
        return kernels.zeros((x.shape[0], *rhs.shape[1:]), dtype=working_precision(x, rhs))
    uh, v = u.conj().T, vh.conj().T
    rhs_columns = _columns(rhs)
    coordinates = vh @ rhs_columns

    def row(i, s):
        vi = kernels.gather(vh, i).conj()
        ui = kernels.gather(uh, i).conj()
        column = uh @ _apply(x, vi)
        adjoint_column = vh @ _apply(x.H, ui)
        scale = kernels.maximum(s, sigma)
        skew = adjoint_column.conj() / scale - column.conj() / scale
        omega = skew / (s / scale + sigma / scale)
        return kernels.sum(omega[:, None] * coordinates, axis=0)

    result = u @ kernels.map(row, (kernels.arange(n=n), sigma), count=n)
    if x.shape[0] > x.shape[1]:
        change = _apply(x, v @ (coordinates / sigma[:, None]), columns=True)
        result += change - u @ (uh @ change)
    elif x.shape[0] < x.shape[1]:
        change = _apply(x, rhs_columns - v @ coordinates, columns=True)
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
    return d(lambda q: u @ (vh @ q.vector) + polar_variation(q.operator, query.vector, held))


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
        lambda operator: _pair(cotangent, polar_variation(operator, b, held)),
    )


@reduction(
    Trace,
    where=lambda a: (
        a.function in (MatrixFunction("sqrt"), MatrixFunction("power", 0.5))
        and shapes.gram_factor(a.operand) is not None
    ),
    proof="Structax.PolarWY.trace_sqrt_gram",
    reference=POLAR,
)
def trace_sqrt_gram(a: Applied) -> Array:
    """The trace of the square root of a Gram matrix is the sum of the singular values."""
    values = ask(svdvals(shapes.gram_factor(a.operand)))
    result = kernels.sum(values)
    return as_original(
        guard(result, check(kernels.isfinite(result))), Trace(operator=a).result(frozenset())[1]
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
    shapes.dense,
    where=lambda a: _panel_columns(a) is not None,
    proof="Structax.PolarWY.panel_entries",
)
def pack_columns(a: Block) -> Dense:
    """Form a row of stored column blocks by concatenating its weighted columns."""
    columns = (weight * part.oriented(part.matrix) for part, weight in _panel_columns(a))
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
    shapes.dense,
    where=lambda a: _panel_cross(a) is not None,
    forms=lambda a: tuple(shapes.Request(p, shapes.dense) for p in _panel_cross(a)),
    proof="Structax.PolarWY.panel_cross",
)
def cross_columns(a: Product, forms: Any) -> Dense:
    """Multiply two packed panels as Vᴴ U."""
    v, u = (stored.oriented(stored.matrix) for stored in forms)
    return dense(v.conj().T @ u)


def _wy_forms(a):
    u, v = _rank_one_steps(a)
    return tuple(shapes.Request(p, shapes.dense) for p in (u, v, v.H @ u))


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
    u, v, cross = (stored.oriented(stored.matrix) for stored in forms)
    # Substitution with a unit upper triangle only reads the strict upper entries.
    coordinates = kernels.solve_triangular(cross, v.conj().T @ vector, lower=False, unit=True)
    result = vector - u @ coordinates
    finite = kernels.isfinite(result)
    status = check(kernels.all(finite, axis=0), per_column=vector.ndim == 2)
    return as_original(guard(result, status), apply(a, vector).result(frozenset())[1])


rules = (
    apply_polar,
    polar_tangent,
    polar_pullback,
    trace_sqrt_gram,
    pack_columns,
    cross_columns,
    apply_compact_wy,
)
