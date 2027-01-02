"""Mixed variations of actions and Jacobi contractions over held solves."""

from typing import Any, NamedTuple

import numpy as np

from .. import kernels as k
from ..backends import canonical_dtype
from ..checks import resolved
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


def _row_tiles(x):
    """Keep the extra thin products in the fallback local to a row tile."""
    n = x.shape[0]
    rows = min(n, 1024)
    count = (n + rows - 1) // rows
    return k.pad(x, after=count * rows - n).reshape((count, rows, *x.shape[1:]))


def _close_columns(root):
    """Find the pair whose weighted difference is smallest relative to its energy."""
    rank = root.shape[1]
    gram = k.real(k.conj(root).T @ root)
    energy = k.diagonal(gram)
    # 1 − similarity is ‖Rᵢ − Rⱼ‖² / (‖Rᵢ‖² + ‖Rⱼ‖²). Below √ε,
    # form the difference before solving so rounding in the common
    # component cannot swamp the much smaller difference.
    similarity = k.triu(2 * gram / (energy[:, None] + energy[None, :]), k=1)
    pair = k.argsort(-similarity.reshape(-1))[:1]
    close = k.max(similarity) > 1 - float(np.finfo(canonical_dtype(energy)).eps) ** 0.5
    return close, pair // rank, pair % rank


def _rotate_columns(x, pair):
    """Self-inverse orthogonal change of basis for nearly identical columns."""
    close, i, j = pair
    a, b = k.gather(x.T, i)[0], k.gather(x.T, j)[0]
    rotated = k.set_at(x.T, i[0], k.where(close, (a - b) / 2**0.5, a))
    return k.set_at(rotated, j[0], k.where(close, (-a - b) / 2**0.5, b)).T


def _border_rows(d, u, unit):
    """Select the highest leverages, then order the pivots as in _border."""
    # C may be too ill-conditioned to rank the rows using its inverse.
    # With [D⁻¹ᐟ² U; I] = Q R, leverage is the squared row norm of Q.
    n, rank = u.shape
    weighted = u / k.sqrt(k.real(d))[:, None]
    q, root = k.qr(k.concatenate((weighted, unit)))
    leverage = k.sum(_abs2(q[:n]), axis=1)
    rows = n - 1 - k.argsort(-k.flip(leverage))[:rank]
    # The LU pivot checks depend on the order, even for the same set of rows.
    return k.gather(rows, k.argsort(k.abs(k.gather(d, rows)))), _close_columns(root)


def _bordered_gram_inverse(z, d, size, indices):
    """Invert the equilibrated bordered system with the usual LU checks."""
    rank = z.shape[1]
    selected = k.gather(z, indices) / size[:, None]
    top = _horizontal(k.diag(k.gather(d, indices) / size / size), selected)
    bottom = _horizontal(-k.conj(selected).T, k.eye(z, n=rank, dtype=z.dtype))
    core = k.concatenate((top, bottom))
    packed, pivots = k.lu(core)
    scale = k.max(k.abs(k.triu(packed)), axis=1)
    valid = k.all(k.isfinite(packed)) & resolved(k.diagonal(packed), scale)
    unit = k.eye(core, n=2 * rank, dtype=core.dtype)
    rhs = k.gather(unit, k.pivots_to_permutation(pivots))
    lower = k.solve_triangular(packed, rhs, lower=True, unit=True)
    inverse = k.solve_triangular(packed, lower, lower=False)
    return k.where(valid & k.all(k.isfinite(inverse)), inverse, float("nan"))


def _bordered_gram_actions(u, d):
    """Compute diag(A⁻¹) and A⁻¹ U without subtracting nearly equal terms."""
    n, rank = u.shape
    unit = k.eye(u, n=rank, dtype=u.dtype)
    indices, pair = _border_rows(d, u, unit)
    u = _rotate_columns(u, pair)
    selected = k.scatter_add(k.ones((rank,), dtype=d.dtype, like=d), indices, n=n)
    high = k.real(selected) > 0
    h = k.where(high, 0, 1 / k.where(high, 1, d))

    # For H the reciprocal outside the border, factor I + Uᴴ H U = Rᴴ R
    # without forming the Gram. Congruence by diag(1/size, R⁻¹) makes
    # the lower block identity and normalizes the selected Schur diagonals.
    _, root = k.qr(k.concatenate((k.sqrt(k.real(h))[:, None] * u, unit)))
    z = k.solve_triangular(root.T, u.T, lower=True).T
    size = k.sqrt(k.real(k.gather(d, indices)) + k.sum(_abs2(k.gather(z, indices)), axis=1))
    bordered = _bordered_gram_inverse(z, d, size, indices)
    # The first block column solves for the bordered rows directly.
    # Its lower block is the negative adjoint of the upper-right block.
    p, lower = bordered[:rank, :rank], bordered[rank:, :rank]

    def apply_tile(s, block):
        basis, weight = block
        return s, (weight[:, None] * basis) @ s

    _, tiles = k.scan(apply_tile, bordered[rank:, rank:], (_row_tiles(z), _row_tiles(h)))
    w = tiles.reshape((-1, rank))[:n]
    gap = 1 - k.real(k.sum(w * k.conj(z), axis=1))
    valid = _failed_unless(k.all(gap > float(np.finfo(canonical_dtype(gap)).eps) ** 0.5))
    diagonal = h * gap * valid + k.scatter_add(k.diagonal(p) / size / size, indices, n=n)
    # Undo the congruence: A⁻¹ U = (H Z S + E diag(1/size) lowerᴴ) R⁻ᴴ.
    w = w * valid + k.scatter_add(k.conj(lower).T / size[:, None], indices, n=n)
    action = k.solve_triangular(k.conj(root), w.T, lower=False)
    return k.concatenate((diagonal[None, :], _rotate_columns(action.T, pair).T))


def _gram_actions(d, u, inverse):
    """Use the thin action both for leverage and for the basis derivative."""
    n, rank = u.shape
    u = k.astype(u, dtype=inverse.dtype)
    w = (u @ inverse) / d[:, None]
    leverage = k.real(k.sum(w * k.conj(u), axis=1))
    # tr(C) tr(C⁻¹) bounds the condition number without rejecting a
    # uniformly large, well-conditioned capacitance on signal-rich data.
    mass = k.sum(_abs2(u), axis=1) / k.real(d)
    bound = (int(rank) + k.sum(mass)) * k.sum(k.real(k.diagonal(inverse)))
    safe = k.all(leverage < 0.5) & (bound < float(np.finfo(mass.dtype).eps) ** -0.5)
    fallback = k.call_if(
        ~safe, _bordered_gram_actions, u, d, shape=(rank + 1, n), dtype=inverse.dtype
    )
    return k.where(safe, (1 - leverage) / d, fallback[0]), k.where(safe, w, fallback[1:].T)


def _gram_trace(source, d, u, e, f, g, retained=None):
    """Share the forward capacitance factor for positive Gram updates."""
    index = 0 if isinstance(source.terms[0], Diagonal) else 1
    base = source.terms[index]
    left, right = source.terms[1 - index].factors
    if positive_definite not in properties_of(base) or not adjoint_update_bases(left, right):
        return None
    rank = u.shape[1]
    # Explicit handles have their own cancellation checks at both orders.
    if int(rank) > 2 and (isinstance(retained, Factored) or int(rank) >= int(d.shape[0])):
        return None
    inverse = ask(solve(_capacitance(source, retained), k.eye(n=rank, dtype=source.dtype)))
    if int(rank) <= 2:
        diagonal, w = _small_gram_actions(d, u, inverse)
    else:
        diagonal, w = _gram_actions(d, u, inverse)
    return k.sum(diagonal * e) + k.sum(k.conj(w) * f) + k.sum(w * g.T)


def _small_gram_actions(d, u, inverse):
    """At ranks one and two the row-deleted system has a closed form."""
    rank = u.shape[1]
    w = (u @ inverse) / d[:, None]
    leverage = k.real(k.sum(w * k.conj(u), axis=1))
    # At high leverage use the Schur complement dᵢ + uᵢ Cᵢ⁻¹ uᵢᴴ.
    diagonal = (1 - leverage) / d
    for high in _excluded_rows(leverage, int(rank)):
        action, quadratic = _deleted_action(d, u, high)
        denominator = k.where(high, d + quadratic, 1)
        diagonal = k.where(high, 1 / denominator, diagonal)
        w = k.where(high[:, None], action / denominator[:, None], w)
    return diagonal, w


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
    shared = _gram_trace(source, d, u, e, f, g, retained)
    if shared is not None:
        return shared
    if isinstance(core := _capacitance(source, retained), Factored):
        half, d, u, v = _congruent(d, u, v)

        def contract(inverse):
            diagonal, _, _, x, y, _ = _unscaled(inverse, u, half)
            return k.sum(diagonal * e) + k.sum(y.T * f) + k.sum(x * g.T)

        return _retained(core, d, u, v, contract, 1)
    return _bordered_trace(d, u, v, moving)


def _congruent(d, u, v):
    """k, D₀, U₀ and V₀ of D + U V = S (D₀ + U₀ V₀) S for S = diag(2ᵏ).

    kᵢ = ⌊eᵢ / 2⌋ for 2^(eᵢ−1) ≤ |dᵢ| < 2^eᵢ, so ½ ≤ |D₀| < 2, and kᵢ = 0 where dᵢ is zero
    or not finite. D₀ = S⁻¹ D S⁻¹, U₀ = S⁻¹ U and V₀ = V S⁻¹ are exact powers of two away,
    and C = I + V₀ D₀⁻¹ U₀ is C = I + V D⁻¹ U itself, so A⁻¹ = S⁻¹ M S⁻¹ for
    M = (D₀ + U₀ V₀)⁻¹. k follows the primal D alone.
    """
    size = k.abs(d)
    _, e = k.frexp(size)
    # The exponent of √|dᵢ| is ⌈eᵢ / 2⌉ unless the square root rounds up to a power of two.
    _, root = k.frexp(k.sqrt(size))
    half = e - root
    rest = e - half - half
    half = k.where(rest > 1, half + 1, k.where(rest < 0, half - 1, half))
    half = k.where((size > 0) & k.isfinite(size), half, 0)
    return half, _twice(d, half), k.ldexp(u, -half[:, None]), k.ldexp(v, -half[None, :])


def _twice(x, half):
    """x S⁻², in two steps of 2⁻ᵏ, where one step of 2⁻²ᵏ could leave the range of k."""
    return k.ldexp(k.ldexp(x, -half), -half)


class _Inverse(NamedTuple):
    """M = (D₀ + U₀ V₀)⁻¹ = diag(p) + s t, with s t = left · middle · right, where `middle`
    is None for s t = left · right, and its actions M U₀ and V₀ M."""

    p: Any
    s: Any
    t: Any
    left: Any
    middle: Any
    right: Any
    mu: Any
    vm: Any


def _unscaled(inverse, u, half):
    """A⁻¹ = S⁻¹ M S⁻¹ in the units of A, from M of `_congruent`.

    Return its diagonal, its thin factors S⁻¹ left and right S⁻¹ around `middle`,
    A⁻¹ U = S⁻¹ (M U₀), V A⁻¹ = (V₀ M) S⁻¹ and V A⁻¹ U = V₀ M U₀. The products with U₀
    and V₀ form in the units of M. The variations of A then contract in their own
    units: scaling them by S⁻¹ first could leave the range in a product such as 2⁻ᵏ dV.
    """
    diagonal = _twice(inverse.p + k.sum(inverse.s * inverse.t.T, axis=1), half)
    left = k.ldexp(inverse.left, -half[:, None])
    right = k.ldexp(inverse.right, -half[None, :])
    x = k.ldexp(inverse.mu, -half[:, None])
    y = k.ldexp(inverse.vm, -half[None, :])
    return diagonal, left, right, x, y, inverse.vm @ u


def _paired(a, b):
    """tr(a b) without forming a b."""
    return k.sum(a * b.T)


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


def _retained(core, d, u, v, contract, order):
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

    D, U and V arrive as D₀, U₀ and V₀ of `_congruent`, whose C is that of the factor.
    `contract` receives M = (D₀ + U₀ V₀)⁻¹ as an `_Inverse`.
    """
    c = ask(solve(core, k.eye(n=u.shape[1], dtype=core.dtype)))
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
    s, t = -hu @ c, v * h
    inverse = _Inverse(h, s, t, s, None, t, hu + s @ (t @ u), t + (v @ s) @ t)
    return contract(inverse) * _failed_unless(k.all(kept))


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
    hu, vh = h[:, None] * u, v * h
    left, right = _horizontal(select, -hu), k.concatenate((select.T, vh))
    # M U₀ = H U₀ S − E Q and V₀ M = R Eᵀ + S V₀ H for B⁻¹ = [[P, Q], [R, S]], read from
    # B⁻¹ itself rather than through left · B⁻¹ · right, where an entry such as Q (V₀ H)ᵢ
    # could underflow.
    last = pivot / determinant
    mu = hu * last - select * side
    vm = below[:, None] * select.T + last[:, None] * vh
    return _Inverse(h, left, middle @ right, left, middle, right, mu, vm)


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
    if not isinstance(core := _capacitance(source, retained), Factored):
        return _bordered_woodbury(d, u, v, change, moving)
    half, d, u, v = _congruent(d, u, v)
    e, f, g = moving
    dd, du, dv = change

    def contract(inverse):
        # −tr(N dA N E) + tr(N (f dV + dU g)) for N = A⁻¹, dA = diag(dd) + dU V + U dV
        # and E = diag(e) + f V + U g, which moves with U and V along the direction.
        _, left, right, x, y, w = _unscaled(inverse, u, half)
        p, s, t, _, middle, *_ = inverse
        # N = diag(S⁻² p) + (S⁻¹ left) middle (right S⁻¹), the same split as M.
        base = _twice(p, half)

        def inner(b):
            # middle (right b), so that the middle factor meets only thin products.
            return right @ b if middle is None else middle @ (right @ b)

        def form(a, b):
            # a N b for thin a and b in the units of A.
            return (a * base) @ b + (a @ left) @ inner(b)

        def traced(a, b):
            return k.sum((a * base) * b.T) + _paired(a @ left, inner(b))

        # The diagonal pair Σᵢⱼ ddⱼ eᵢ Nᵢⱼ Nⱼᵢ forms in the units of M, where S cancels.
        # tr((P + s T)(Q + s R)) for P = diag(p dd), Q = diag(p e), T = t dd and R = t e.
        de, ee = _twice(dd, half), _twice(e, half)
        near, far = p * de, p * ee
        pair = k.sum(near * far) + k.sum(near[:, None] * s * (t * ee).T)
        pair = pair + k.sum(s * ((t * de) * far + ((t * de) @ s) @ (t * ee)).T)
        crossed = traced(y * dd, f) + traced(g, dd[:, None] * x)
        crossed = crossed + traced(y * e, du) + traced(dv, e[:, None] * x)
        thin = _paired(y @ du, y @ f) + _paired(form(g, du), w) + _paired(w, form(dv, f))
        thin = thin + _paired(dv @ x, g @ x)
        return traced(dv, f) + traced(g, du) - pair - crossed - thin

    return _retained(core, d, u, v, contract, 2)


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
