"""Mixed variations of actions and Jacobi contractions over held solves."""

from .. import kernels as k
from ..errors import Unsupported
from ..fields import literal_one
from ..ir import ask
from ..operators import (
    Banded,
    Dense,
    Diagonal,
    Inverse,
    Kronecker,
    Product,
    Sum,
    dense,
    inverse_operand,
)
from ..properties import positive_definite
from ..queries import apply, solve
from ..rules.core import Pullback, properties_of
from .update_parts import adjoint_update_bases, lowrank_core


def _matrix(a):
    return a.in_orientation(a.matrix)


def _update(a):
    if isinstance(a, Sum) and len(a.terms) == 2 and all(map(literal_one, a.weights)):
        for i, base in enumerate(a.terms):
            update = a.terms[1 - i]
            if (
                isinstance(base, Diagonal)
                and isinstance(update, Product)
                and len(update.factors) == 2
                and all(isinstance(p, Dense) for p in update.factors)
            ):
                left, right = update.factors
                if base.orientation in ("adjoint", "conjugate"):
                    return k.conj(base.values), _matrix(left), _matrix(right)
                return base.values, _matrix(left), _matrix(right)
    return None


def _border(d, rank):
    """Keep up to rank small pivots out of the diagonal inverse."""
    indices = k.arange(d, n=d.shape[0])
    available = k.isfinite(d)
    magnitude = k.abs(d)
    columns = []
    for _ in range(min(int(rank), int(d.shape[0]))):
        smallest = -k.max(k.where(available, -magnitude, -k.max(magnitude)))
        pivot = k.max(k.where(available & k.eq(magnitude, smallest), indices, -1))
        selected = k.eq(indices, pivot)
        available = available & ~selected
        columns.append(k.astype(selected, dtype=d.dtype)[:, None])
    safe = k.where(available, d, 1)
    return k.concatenate(tuple(columns), axis=1), k.where(available, 1 / safe, 0), safe


def _horizontal(a, b):
    return k.concatenate((a, b), axis=1)


def bordered_core(d, u, v):
    """Isolate small pivots in a system of order at most 2r.

    For E selecting those pivots and H the reciprocal on the rest,
    x = H b + E y - H U z, y = Eᵀ x, z = V x. Thus the inverse is
    H + [E, -HU] B⁻¹ [Eᵀ; VH] for the bordered system B below.
    """
    rank = u.shape[1]
    select, h, remainder = _border(d, rank)
    hu = h[:, None] * u
    # Each selector column is one-hot. Only the diagonal survives Eᵀ D E.
    pivots = k.sum(d[:, None] * select, axis=0)
    top = _horizontal(
        k.eye(n=select.shape[1], dtype=d.dtype) * pivots,
        k.einsum(select, u, subscripts="np,nr->pr"),
    )
    bottom = _horizontal(
        -k.einsum(v, select, subscripts="rn,np->rp"),
        k.eye(n=rank, dtype=u.dtype) + k.einsum(v, hu, subscripts="rn,ns->rs"),
    )
    core = dense(k.concatenate((top, bottom)))
    return core, remainder, select, h, hu


def _bordered_inverse(d, u, v):
    core, _, select, h, hu = bordered_core(d, u, v)
    inverse = ask(solve(core, k.eye(n=core.shape[0], dtype=core.dtype)))
    return select, h, hu, inverse


def _excluded_rows(leverage, rank):
    # Sum of leverages is tr(I - C⁻¹) < r. At most r rows can exceed
    # r/(r+1), so r masked reductions suffice without a prefix scan.
    indices = k.arange(leverage, n=leverage.shape[0])
    remaining = leverage > (rank / (rank + 1))
    for _ in range(rank):
        row = k.max(k.where(remaining, indices, -1))
        selected = k.eq(indices, row)
        yield selected
        remaining = remaining & ~selected


def _abs2(x):
    return k.real(k.conj(x) * x)


def _deleted_action(d, u, high):
    """Return u Cᵢ⁻¹ and its row quadratic forms, excluding row i from C.

    Orthogonalize the columns of [I; D⁻¹ᐟ² U] with row i omitted. The
    second squared norm is a sum of squares, even when the Gram determinant
    would subtract two nearly equal or overflowing products.
    """
    weights = k.where(high, 0, 1 / k.real(d))
    x = u[:, 0]
    mass = _abs2(x) * weights
    a = 1 + k.sum(mass)
    if int(u.shape[1]) == 1:
        return u / a, _abs2(x) / a

    # Center the projection at the largest entry of the first column
    # (including its identity row). Set its residual to zero exactly:
    # even a rounding error there could be amplified by another tiny d.
    y = u[:, 1]
    indices = k.arange(d, n=d.shape[0])
    pivot = k.max(k.where(k.eq(mass, k.max(mass)) & (mass > 1), indices, -1))
    chosen = k.eq(indices, pivot)
    origin = k.sum(k.where(chosen, y, 0)) / k.where(pivot >= 0, k.sum(k.where(chosen, x, 0)), 1)
    residual = k.where(chosen, 0, y - x * origin)
    correction = (k.sum(k.conj(x) * residual * weights) - origin) / a
    projection = origin + correction
    residual = residual - x * correction
    norm = 1 + _abs2(projection) + k.sum(_abs2(residual) * weights)
    second = residual / norm
    first = x / a - k.conj(projection) * second
    return _horizontal(first[:, None], second[:, None]), _abs2(x) / a + _abs2(residual) / norm


def _gram_trace(source, d, u, e, f, g):
    """Share the positive capacitance factor for rank-one and rank-two Grams.

    For a row of high leverage compute the diagonal and thin action from
    the row-deleted capacitance Cᵢ. Higher orders use the bordered solve.
    """
    index = 0 if isinstance(source.terms[0], Diagonal) else 1
    base = source.terms[index]
    left, right = source.terms[1 - index].factors
    if positive_definite not in properties_of(base) or not adjoint_update_bases(left, right):
        return None
    rank = u.shape[1]
    core = lowrank_core(base, left, right, source.weights[1 - index], source.dtype)
    inverse = ask(solve(core, k.eye(n=rank, dtype=source.dtype)))
    w = (u @ inverse) / d[:, None]
    leverage = k.real(k.sum(w * k.conj(u), axis=1))
    # At high leverage use the Schur complement dᵢ + uᵢ Cᵢ⁻¹ uᵢᴴ.
    diagonal = (1 - leverage) / d
    for high in _excluded_rows(leverage, int(rank)):
        action, quadratic = _deleted_action(d, u, high)
        denominator = k.where(high, d + quadratic, 1)
        diagonal = k.where(high, 1 / denominator, diagonal)
        w = k.where(high[:, None], action / denominator[:, None], w)
    return k.sum(diagonal * e) + k.sum(k.conj(w) * f) + k.sum(w * g.T)


def woodbury_trace(source, varied):
    """Contract the fixed inverse with the varied diagonal and thin product."""
    fixed = _update(source)
    moving = _update(varied)
    if fixed is None or moving is None:
        return None
    d, u, v = fixed
    e, f, g = moving
    if not int(u.shape[1]) or not int(d.shape[0]):
        return k.sum(e / d)
    if int(u.shape[1]) <= 2:
        shared = _gram_trace(source, d, u, e, f, g)
        if shared is not None:
            return shared
    select, h, hu, inverse = _bordered_inverse(d, u, v)
    cut = select.shape[1]
    # Write B⁻¹ in blocks P,Q,R,S. Since H E = 0, the only diagonal
    # contributions are H, E P Eᵀ and -H U S V H. The thin actions are
    # A⁻¹ U = H U S - E Q and V A⁻¹ = R Eᵀ + S V H.
    p, q = inverse[:cut, :cut], inverse[:cut, cut:]
    r, s = inverse[cut:, :cut], inverse[cut:, cut:]
    hus = hu @ s
    diagonal = h + k.sum(select * k.diagonal(p), axis=1) - k.sum(hus * (v * h).T, axis=1)
    w = hus - k.einsum(select, q, subscripts="np,pr->nr")
    z = k.einsum(r, select, subscripts="rp,np->nr") + k.einsum(s, v * h, subscripts="rs,sn->nr")
    return k.sum(diagonal * e) + k.sum(z * f) + k.sum(w * g.T)


def _woodbury(source, direction, varied):
    """Differentiate the bordered solve at fixed pivot indices."""
    fixed = _update(source)
    if fixed is None:
        raise Unsupported("second derivatives require a diagonal plus a thin two-factor update")
    d, u, v = fixed
    dd, du, dv = _update(direction)
    e, f, g = _update(varied)
    if not int(u.shape[1]) or not int(d.shape[0]):
        return -k.sum((dd / d) * (e / d))
    select, h, hu, inverse = _bordered_inverse(d, u, v)
    dh = -(dd * h) * h
    dhu = dh[:, None] * u + h[:, None] * du
    dtop = _horizontal(select.T @ (dd[:, None] * select), select.T @ du)
    dbottom = _horizontal(-(dv @ select), dv @ hu + v @ dhu)
    dinverse = -inverse @ k.concatenate((dtop, dbottom)) @ inverse
    # Keep the two row blocks separate. No n by 2r temporary is needed.
    cut = select.shape[1]
    vh = v * h
    dvh = dv * h + v * dh
    change = dh
    dw = dhu
    dz = dvh
    for left, dleft, rows in (
        (select, select * 0, slice(None, cut)),
        (-hu, -dhu, slice(cut, None)),
    ):
        right = inverse[rows, :cut] @ select.T + inverse[rows, cut:] @ vh
        dright = (
            dinverse[rows, :cut] @ select.T + dinverse[rows, cut:] @ vh + inverse[rows, cut:] @ dvh
        )
        change = change + k.sum(dleft * right.T + left * dright.T, axis=1)
        dw = dw + dleft @ (right @ u) + left @ (dright @ u + right @ du)
        dz = dz + (dv @ left + v @ dleft) @ right + (v @ left) @ dright
    return k.sum(change * e) + k.sum(dz.T * f) + k.sum(dw * g.T)


def _jacobi(fixed, source, direction, varied):
    if isinstance(source, Diagonal):
        return -k.sum((direction.values / source.values) * (varied.values / source.values))
    if isinstance(source, Dense):
        x = ask(solve(fixed, _matrix(direction)))
        y = ask(solve(fixed, _matrix(varied)))
        return -k.sum(x.T * y)
    if isinstance(source, Kronecker) and isinstance(fixed, Kronecker):
        return sum(
            (int(source.shape[0]) // int(a.shape[0])) * _jacobi(h, a, v, e)
            for h, a, v, e in zip(
                fixed.factors, source.factors, direction.factors, varied.factors, strict=True
            )
        )
    if isinstance(source, Sum):
        return _woodbury(source, direction, varied)
    raise Unsupported("second derivatives of a plan require a structured Jacobi variation")


def determinant(query, original, direction, bar):
    return Pullback(
        {},
        lambda varied: (
            bar * k.real(_jacobi(query.operator, original.operator, direction.operator, varied))
        ),
    )


def _terms(source, first, other=None):
    """Multilinear action with one or two distinct factor positions varied."""
    leaves = (Dense, Diagonal, Banded)
    if isinstance(source, leaves):
        if other is None:
            yield first
        return
    if isinstance(source, Sum) and all(map(literal_one, source.weights)):
        for i, part in enumerate(source.terms):
            yield from _terms(part, first.terms[i], None if other is None else other.terms[i])
        return
    if isinstance(source, (Product, Kronecker)) and all(
        isinstance(p, leaves) for p in source.factors
    ):
        for i, part in enumerate(first.factors):
            factors = list(source.factors)
            factors[i] = part
            if other is None:
                yield type(source)(tuple(factors))
            else:
                for j, second in enumerate(other.factors):
                    if j != i:
                        factors[j] = second
                        yield type(source)(tuple(factors))
                        factors[j] = source.factors[j]
        return
    raise Unsupported("second derivatives of a plan require a multilinear coefficient variation")


def action(query, original, direction, value, bar):
    """Differentiate A x=b and Aᴴ λ=bar, keeping the numerical solver fixed.

    For direct diagonal action the first product rule is
    `Structax.Diagonal.action_derivative` on each real coordinate.
    """
    a = direction.operator
    inverse = isinstance(a, Inverse)
    source = inverse_operand(original.operator) if inverse else original.operator
    along = a.operand if inverse else a
    da = tuple(_terms(source, along))

    def pair(x, y):
        return k.real(k.sum(k.conj(x) * y))

    def act(op, x):
        return ask(apply(op, x), per_column=True)

    def mixed(e, x, dx):
        first = sum(act(op, dx) for op in _terms(source, e))
        return sum((act(op, x) for op in _terms(source, e, along)), first)

    if not inverse:
        return Pullback(
            {"vector": sum(act(op.H, bar) for op in da)},
            lambda e: pair(bar, mixed(e, query.vector, direction.vector)),
        )
    fixed = query.operator.operand
    adjoint = ask(solve(fixed.H, bar), per_column=True)
    dx = ask(solve(fixed, direction.vector - sum(act(op, value) for op in da)), per_column=True)
    dl = ask(solve(fixed.H, -sum(act(op.H, adjoint) for op in da)), per_column=True)

    def scalar(e):
        return -pair(dl, sum(act(op, value) for op in _terms(source, e.operand))) - pair(
            adjoint, mixed(e.operand, value, dx)
        )

    return Pullback({"vector": dl}, scalar)
