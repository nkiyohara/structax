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
from ..queries import apply, solve
from ..rules.core import Pullback


def _matrix(a):
    return a.in_orientation(a.matrix)


def _update(a):
    if len(a.terms) == 2 and all(map(literal_one, a.weights)):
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
    raise Unsupported("second derivatives require a diagonal plus a thin two-factor update")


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
    return k.concatenate(tuple(columns), axis=1), k.where(available, 1 / safe, 0)


def _woodbury(source, direction, varied):
    """Differentiate a bordered solve without subtracting nearly equal inverses.

    For E selecting the smallest pivots and H the reciprocal on the rest,
    x = H b + E y - H U z, y = Eᵀ x, z = V x. Solve for (y,z) in a
    system of order at most 2r. The inverse is H + L R with thin L,R.
    """
    d, u, v = _update(source)
    dd, du, dv = _update(direction)
    e, f, g = _update(varied)
    rank = u.shape[1]
    if not int(rank) or not int(d.shape[0]):
        return -k.sum((dd / d) * (e / d))
    select, h = _border(d, rank)
    dh = -(dd * h) * h
    hu = h[:, None] * u
    dhu = dh[:, None] * u + h[:, None] * du

    def horizontal(a, b):
        return k.concatenate((a, b), axis=1)

    top = horizontal(select.T @ (d[:, None] * select), select.T @ u)
    bottom = horizontal(-(v @ select), k.eye(n=rank, dtype=u.dtype) + v @ hu)
    core = dense(k.concatenate((top, bottom)))
    inverse = ask(solve(core, k.eye(n=core.shape[0], dtype=core.dtype)))
    dtop = horizontal(select.T @ (dd[:, None] * select), select.T @ du)
    dbottom = horizontal(-(dv @ select), dv @ hu + v @ dhu)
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
