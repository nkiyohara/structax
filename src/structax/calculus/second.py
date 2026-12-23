"""Mixed variations of actions and Jacobi contractions over held solves."""

import numpy as np

from .. import kernels as k
from ..errors import Unsupported
from ..fields import literal_one
from ..ir import ask
from ..operators import (
    Banded,
    Dense,
    Diagonal,
    Factored,
    Inverse,
    Kronecker,
    Operator,
    Product,
    Sum,
    dense,
    inverse_operand,
    same,
)
from ..properties import hermitian, positive_definite
from ..queries import apply, solve
from ..rules.core import Pullback, properties_of
from .update_parts import adjoint_update_bases, lowrank_core


def _matrix(a):
    return a.in_orientation(a.matrix)


def _coefficient(a):
    """The operator a retained factorization stands for.

    Its variation is that of the operator it holds. A factorization supplies
    solves at the current values, never a variation of its own.
    """
    while isinstance(a, Factored):
        a = a.operator
    return a


def _update(a):
    a = _coefficient(a)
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


def _capacitance(source, retained=None):
    """C = I + V D⁻¹ U of a diagonal plus thin update, with any factor `retained` for it."""
    index = 0 if isinstance(source.terms[0], Diagonal) else 1
    base = source.terms[index]
    left, right = source.terms[1 - index].factors
    core = lowrank_core(base, left, right, source.weights[1 - index], source.dtype)
    return _held(retained, core)


def _gram_trace(source, d, u, e, f, g, retained=None):
    """Share the positive capacitance factor for rank-one and rank-two Grams.

    For a row of high leverage compute the diagonal and thin action from
    the row-deleted capacitance Cᵢ. Higher orders contract the retained factor
    or solve the bordered system.
    """
    index = 0 if isinstance(source.terms[0], Diagonal) else 1
    base = source.terms[index]
    left, right = source.terms[1 - index].factors
    if positive_definite not in properties_of(base) or not adjoint_update_bases(left, right):
        return None
    rank = u.shape[1]
    # A factor handle retained the capacitance factor of its own solves.
    inverse = ask(solve(_capacitance(source, retained), k.eye(n=rank, dtype=source.dtype)))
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
    retained, source = source, _coefficient(source)
    fixed = _update(source)
    moving = _update(varied)
    if fixed is None or moving is None:
        return None
    d, u, v = fixed
    e, f, g = moving
    if not int(u.shape[1]) or not int(d.shape[0]):
        return k.sum(e / d)
    if int(u.shape[1]) <= 2:
        shared = _gram_trace(source, d, u, e, f, g, retained)
        if shared is not None:
            return shared
    shift, u, v, (moving,) = _equilibrated(u, v, moving)
    if isinstance(core := _capacitance(source, retained), Factored):
        return _retained(
            core, d, u, v, lambda inverse: _trace(_times(inverse, _linear(moving, u, v))), 1, shift
        )
    return _bordered_trace(d, u, v, moving)


def _equilibrated(u, v, *changes):
    """U 2ˢ and 2⁻ˢ V toward like binary exponents, with one power of two per update term,
    and each variation (e, f, g) to match.

    D + U V is unchanged exactly. A term held as U 2ᵐ and 2⁻ᵐ V would otherwise carry
    products such as H U out of range long before A leaves it. A term with a zero
    column of U or row of V keeps s = 0. Otherwise |s| is at most a quarter q of the
    exponent range, and s stops where a nonzero real or imaginary part of an entry of
    U or V would leave the middle half of the range, keeping a quarter on either side
    for the products a contraction forms with it. A part already outside the middle
    half stays within the middle three quarters, keeping an eighth on either side, and
    one outside those moves no further out. The variations only follow s: a contraction
    stays linear in them.
    """
    info = np.finfo(u.dtype)
    q = (info.maxexp - info.minexp) // 4
    largest_u = k.max(k.component_abs(u), axis=0)
    largest_v = k.max(k.component_abs(v), axis=1)
    _, up = k.frexp(k.sqrt(largest_v))
    _, down = k.frexp(k.sqrt(largest_u))
    shift = k.where((largest_u > 0) & (largest_v > 0), up - down, 0)
    shift = k.maximum(-k.maximum(-shift, -q), -q)
    # U moves by 2ˢ and V by 2⁻ˢ, each within the room of its parts.
    lower_u, upper_u = _room(u, 0, info, q)
    lower_v, upper_v = _room(v, 1, info, q)
    least = k.maximum(lower_u, -upper_v)
    most = -k.maximum(-upper_u, lower_v)
    shift = k.maximum(-k.maximum(-shift, -k.maximum(most, 0)), -k.maximum(-least, 0))
    shifted = tuple(_shifted(change, shift) for change in changes)
    return shift, k.ldexp(u, shift), k.ldexp(v, -shift[:, None]), shifted


def _room(x, axis, info, q):
    """The least and the most σ that keep each nonzero part 2ᵉ⁻¹ ≤ |x| < 2ᵉ of x 2^σ,
    along `axis`, within the middle half minexp + q < e + σ ≤ maxexp − q of the range,
    or within the middle three quarters, with q / 2 for q, if it starts outside it.

    A part outside both bounds σ past zero, so it moves no further out."""
    inner, outer = info.minexp + q + 1, info.maxexp - q
    # Under flush to zero, a part at the edge of the normal range would lose its
    # product with any entry below one.
    near, wide = info.minexp + q // 2 + 1, info.maxexp - q // 2
    far = 1 << 16
    lower = upper = None
    parts = (k.real(x), k.imag(x)) if np.dtype(x.dtype).kind == "c" else (x,)
    for part in parts:
        _, e = k.frexp(part)
        stored = (k.abs(part) > 0) & k.isfinite(part)
        floor = k.where(e >= inner, inner - e, near - e)
        ceiling = k.where(e <= outer, e - outer, e - wide)
        low = k.max(k.where(stored, floor, -far), axis=axis)
        high = -k.max(k.where(stored, ceiling, -far), axis=axis)
        lower = low if lower is None else k.maximum(lower, low)
        upper = high if upper is None else -k.maximum(-upper, -high)
    return lower, upper


def _shifted(change, shift):
    """The variation (e, f, g) of D + U V, for U 2ˢ and 2⁻ˢ V."""
    e, f, g = change
    return e, k.ldexp(f, shift), k.ldexp(g, -shift[:, None])


def _bordered_trace(d, u, v, moving):
    e, f, g = moving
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


def _times(a, b):
    """The product of two diagonals plus thin terms, again one."""
    p, s, t = a
    q, u, w = b
    return p * q, _horizontal(p[:, None] * u, s), k.concatenate((w, t * q + (t @ u) @ w))


def _trace(a):
    p, s, t = a
    return k.sum(p) + k.sum(s * t.T)


def _linear(change, u, v):
    """diag(e) + f V + U g, the coefficient variation (e, f, g) of D + U V."""
    e, f, g = change
    return e, _horizontal(f, u), k.concatenate((v, g))


def _retained(core, d, u, v, contract, order, shift):
    """Contract A⁻¹ = H − H U C⁻¹ V H, H = D⁻¹, held as a diagonal plus thin term.

    The retained factor of C = I + V H U supplies C⁻¹, and products of such terms
    cost O(n r²) with no other factorization. Row i keeps hᵢ (1 − ℓᵢ) of its
    diagonal entry, ℓᵢ = hᵢ uᵢ C⁻¹ vᵢ. Rounding in ℓᵢ costs that entry about

        δᵢ = ε (1 + hᵢ |uᵢ| |C⁻¹| |vᵢ|) / |1 − ℓᵢ|

    relatively, ε / cancelᵢ for cancelᵢ = |1 − ℓᵢ| / (1 + |ℓᵢ|) when the entries
    of C⁻¹ do not cancel among themselves, more when they do. A first variation
    loses δᵢ and a second δᵢ / cancelᵢ. The contraction is NaN unless every row
    keeps them within ε^¼ and ε^⅕ respectively.

    A rank-one update borders its row of least cancellation in closed form, which
    loses nothing there. Its other rows are checked as above.

    U and V arrive as U 2ˢ and 2⁻ˢ V, so the factor of C supplies 2⁻ˢ C⁻¹ 2ˢ exactly.
    """
    c = ask(solve(core, k.eye(n=u.shape[1], dtype=core.dtype)))
    c = k.ldexp(c, shift[None, :] - shift[:, None])
    h = 1 / d
    hu = h[:, None] * u
    ell = k.sum((hu @ c) * v.T, axis=1)
    gap = k.abs(1 - ell)
    cancel = gap / (1 + k.abs(ell))
    eps = float(np.finfo(gap.dtype).eps)
    loss = eps * (1 + k.sum((k.abs(hu) @ k.abs(c)) * k.abs(v).T, axis=1)) / gap
    if order == 2:
        loss = loss / cancel
    # A failed factor gives NaN leverages, which keep no row.
    kept = k.isfinite(ell) & (loss <= eps ** (0.25 if order == 1 else 0.2))
    # A contraction is linear in what it contracts. A factor scaled by NaN keeps
    # NaN in its derivatives, where a selected NaN would leave zeros.
    if int(u.shape[1]) == 1:
        bordered = _least(cancel)
        resolved = k.all(kept | (bordered & k.isfinite(ell)))
        return contract(_bordered_rank_one(d, u, v, bordered)) * _failed_unless(resolved)
    return contract((h, -hu @ c, v * h)) * _failed_unless(k.all(kept))


def _failed_unless(holds):
    return k.where(holds, 1.0, float("nan"))


def _least(score):
    """The last row of least score."""
    indices = k.arange(score, n=score.shape[0])
    least = -k.max(-score)
    return k.eq(indices, k.max(k.where(k.eq(score, least), indices, -1)))


def _bordered_rank_one(d, u, v, bordered):
    """A⁻¹ = H + [e, −H u] B⁻¹ [eᵀ; v H] in closed form, bordering one row.

    B = [[dₛ, uₛ], [−vₛ, ρ]] has entries of the scales dₛ, √dₛ and one. Balancing
    it as diag(2ᵖ, 1) B̃ diag(2ᵖ, 1), with 2ᵖ⁻¹ ≤ max(√|dₛ|, √|uₛ| √|vₛ|) < 2ᵖ, keeps
    every entry of B̃ and every product of two within range, at any scale of the row.
    A power of two scales exactly, so dₛ ρ and uₛ vₛ cancel in det B̃ as they would
    unscaled.
    """
    select = k.astype(bordered, dtype=d.dtype)[:, None]
    h = k.where(bordered, 0, 1 / k.where(bordered, 1, d))
    pivot = k.sum(d[:, None] * select, axis=0)
    left = k.sum(select * u, axis=0)
    right = k.sum(v.T * select, axis=0)
    rest = 1 + k.sum((v * h) @ u, axis=0)
    alpha = k.maximum(k.sqrt(k.abs(pivot)), k.sqrt(k.abs(left)) * k.sqrt(k.abs(right)))
    _, power = k.frexp(alpha)

    def balanced(x, times):
        # B⁻¹ = diag(2⁻ᵖ, 1) B̃⁻¹ diag(2⁻ᵖ, 1). Scale by 2⁻ᵖ twice, never forming 2²ᵖ det B̃.
        for _ in range(times):
            x = k.ldexp(x, -power)
        return x

    pivot, left, right = balanced(pivot, 2), balanced(left, 1), balanced(right, 1)
    determinant = pivot * rest + left * right
    corner = balanced(rest / determinant, 2)
    side, below = balanced(-left / determinant, 1), balanced(right / determinant, 1)
    top = _horizontal(corner[:, None], side[:, None])
    bottom = _horizontal(below[:, None], (pivot / determinant)[:, None])
    middle = k.concatenate((top, bottom))
    return h, _horizontal(select, -(h[:, None] * u)), middle @ k.concatenate((select.T, v * h))


def _woodbury(source, direction, varied, retained=None):
    """Differentiate the bordered solve at fixed pivot indices.

    A factor handle that retained its capacitance factor reuses it instead.
    """
    fixed = _update(source)
    if fixed is None:
        raise Unsupported("second derivatives require a diagonal plus a thin two-factor update")
    d, u, v = fixed
    change = _update(direction)
    moving = _update(varied)
    if not int(u.shape[1]) or not int(d.shape[0]):
        return -k.sum((change[0] / d) * (moving[0] / d))
    shift, u, v, (change, moving) = _equilibrated(u, v, change, moving)
    if not isinstance(core := _capacitance(source, retained), Factored):
        return _bordered_woodbury(d, u, v, change, moving)
    e, f, g = moving
    _, du, dv = change

    def contract(inverse):
        # E = diag(e) + f V + U g moves with U and V along the direction, so
        # −tr(A⁻¹ dA A⁻¹ E) gains tr(A⁻¹ (f dV + dU g)).
        moved = (e * 0, _horizontal(f, du), k.concatenate((dv, g)))
        step = _times(inverse, _linear(change, u, v))
        return _trace(_times(inverse, moved)) - _trace(
            _times(step, _times(inverse, _linear(moving, u, v)))
        )

    return _retained(core, d, u, v, contract, 2, shift)


def _bordered_woodbury(d, u, v, change, moving):
    dd, du, dv = change
    e, f, g = moving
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


def _held(fixed, operator):
    """`operator` with the factorization that `fixed` retained for it, if any."""
    if isinstance(fixed, Factored):
        for source, form in fixed.cached_factorizations:
            if isinstance(source, Operator) and same(source, operator):
                return Factored(operator, form, fixed.status)
    return operator


def _held_factors(fixed):
    """Each Kronecker factor of `fixed`, with a retained factorization where it has one."""
    operator = _coefficient(fixed)
    if not isinstance(operator, Kronecker):
        return None
    return tuple(_held(fixed, a) for a in operator.factors)


def _jacobi(fixed, source, direction, varied):
    source, direction, varied = map(_coefficient, (source, direction, varied))
    if isinstance(source, Diagonal):
        return -k.sum((direction.values / source.values) * (varied.values / source.values))
    if isinstance(source, Dense):
        x = ask(solve(fixed, _matrix(direction)))
        y = ask(solve(fixed, _matrix(varied)))
        return -k.sum(x.T * y)
    held = _held_factors(fixed) if isinstance(source, Kronecker) else None
    if held is not None:
        return sum(
            (int(source.shape[0]) // int(a.shape[0])) * _jacobi(h, a, v, e)
            for h, a, v, e in zip(
                held, source.factors, direction.factors, varied.factors, strict=True
            )
        )
    if isinstance(source, Sum):
        return _woodbury(source, direction, varied, fixed)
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
    source, first = _coefficient(source), _coefficient(first)
    other = None if other is None else _coefficient(other)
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


def quadratic(query, original, direction, product, bar):
    """Differentiate q = bᴴ A b at fixed solvers, with x = A b and z = Aᴴ b.

    The first variation pairs b̄ = conj(q̄) x + q̄ z and Re(conj(q̄) bᴴ E b). For
    A = K⁻¹ it is −Re(conj(q̄) zᴴ E x), with K x = b and Kᴴ z = b solved by the
    held factors of K. Each held solve is reused along the direction.
    """
    a = direction.operator
    inverse = isinstance(a, Inverse)
    source = inverse_operand(original.operator) if inverse else original.operator
    along = a.operand if inverse else a
    da = tuple(_terms(source, along))
    b, db = query.vector, direction.vector
    weight = k.conj(bar)

    def act(op, x):
        return ask(apply(op, x), per_column=True)

    def pair(x, y):
        return k.real(k.sum(weight * k.conj(x) * y))

    def varied(e, x, dx):
        # The variation of E x along the direction, for a multilinear E.
        first = sum(act(op, dx) for op in _terms(source, e))
        return sum((act(op, x) for op in _terms(source, e, along)), first)

    x = product
    if not inverse:
        dx = act(query.operator, db) + sum(act(op, b) for op in da)
        dz = act(query.operator.H, db) + sum(act(op.H, b) for op in da)

        def scalar(e):
            change = sum(act(op, b) for op in _terms(source, e))
            return pair(db, change) + pair(b, varied(e, b, db))

        return Pullback({"vector": weight * dx + bar * dz}, scalar)
    fixed = query.operator.operand
    held = fixed if hermitian in properties_of(fixed) else fixed.H
    z = x if held is fixed else ask(solve(held, b), per_column=True)
    dx = ask(solve(fixed, db - sum(act(op, x) for op in da)), per_column=True)
    dz = ask(solve(held, db - sum(act(op.H, z) for op in da)), per_column=True)

    def inverse_scalar(e):
        e = e.operand
        return -pair(dz, sum(act(op, x) for op in _terms(source, e))) - pair(z, varied(e, x, dx))

    return Pullback({"vector": weight * dx + bar * dz}, inverse_scalar)
