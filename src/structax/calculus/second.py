"""Mixed variations of actions and Jacobi contractions over held solves."""

from .. import kernels as k
from ..errors import Unsupported
from ..fields import literal_one
from ..ir import ask
from ..operators import Banded, Dense, Diagonal, Inverse, Kronecker, Product, Sum, inverse_operand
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


def _woodbury(fixed, source, direction, varied):
    # W=A⁻¹U and Z=A⁻ᵀVᵀ suffice for both thin gradients and diag(A⁻¹).
    d, u, v = _update(source)
    dd, du, dv = _update(direction)
    e, f, g = _update(varied)
    w = ask(solve(fixed, u))
    z = ask(solve(fixed.T, v.T))
    dw = ask(solve(fixed, du - dd[:, None] * w - du @ (v @ w) - u @ (dv @ w)))
    dz = ask(solve(fixed.T, dv.T - dd[:, None] * z - dv.T @ (u.T @ z) - v.T @ (du.T @ z)))
    diagonal = (1 - k.sum(w * v.T, axis=1)) / d
    change = -(dd * diagonal + k.sum(dw * v.T + w * dv.T, axis=1)) / d
    return k.sum(change * e) + k.sum(dz * f) + k.sum(dw * g.T)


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
        return _woodbury(fixed, source, direction, varied)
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
