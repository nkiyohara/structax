"""Paid reductions across scalar query operands."""

from typing import Any

from .. import kernels
from ..calculus.update_parts import adjoint_update_bases
from ..checks import hermitian_pairs, resolved
from ..errors import Unsupported
from ..fields import literal_one
from ..ir import guard, require, verify_promise
from ..ir.trace import current
from ..operators import Dense, Diagonal, Product, Sum, Triangular, same
from ..properties import hermitian, positive_definite
from ..queries import LogDet, ScalarExpression, working_precision
from ..rules import core
from ..rules import forms as factored_forms
from ..rules.core import reduction


def _ratio_parts(query):
    if query.op != "-" or len(query.children) != 2:
        return None
    numerator, denominator = query.children
    if any(
        type(q) is not LogDet or q.method is not None or q.key is not None for q in query.children
    ):
        return None
    a, base = numerator.operator, denominator.operator
    if not (
        isinstance(a, Sum)
        and len(a.terms) == 2
        and all(map(literal_one, a.weights))
        and isinstance(base, (Dense, Diagonal))
        and base.orientation == "plain"
    ):
        return None
    for b, update in (a.terms, a.terms[::-1]):
        if same(b, base) and isinstance(update, Product) and len(update.factors) == 2:
            u, v = update.factors
            if (
                isinstance(u, Dense)
                and 0 < int(u.shape[1]) < int(u.shape[0])
                and adjoint_update_bases(u, v)
            ):
                return base, u
    return None


def _ratio_forms(a):
    return tuple(factored_forms.sqrt_factor.of(b) for b in a.terms if isinstance(b, Dense))


@reduction(
    ScalarExpression,
    where=lambda q: _ratio_parts(q) is not None,
    forms=_ratio_forms,
    proof="Structax.Updates.logdet_update",
)
def logdet_ratio(query: ScalarExpression, forms: Any) -> Any:
    """For B = L Lᴴ positive definite and W = L⁻¹ U,
    log det(B + U Uᴴ) − log det B = log det(I + Wᴴ W)."""
    base, basis = _ratio_parts(query)
    if positive_definite not in core.properties_of(base):
        raise Unsupported("the determinant ratio needs a positive definite base")
    rank = basis.shape[1]
    limit = current().dense_entry_limit
    if limit is not None and int(rank) ** 2 > limit:
        raise Unsupported("the determinant ratio core exceeds the formation limit")
    dtype = working_precision(query.operator)
    u = kernels.astype(basis.in_orientation(basis.matrix), dtype=dtype)
    if isinstance(base, Diagonal):
        d = base.values
        real = kernels.real(kernels.astype(d, dtype=dtype))
        positive = (real > 0) & kernels.eq(kernels.imag(d), 0)
        valid = verify_promise(positive_definite, base, kernels.all(positive))
        w = u / kernels.sqrt(kernels.where(positive, real, 1))[:, None]
        checks = (valid, require(kernels.all(kernels.isfinite(d))))
    else:
        parts = factored_forms.sqrt_factor.parts(forms[0])
        if parts is None:
            raise Unsupported("missing square-root factor")
        (root,) = parts
        if not isinstance(root, Triangular) or not root.lower or root.orientation != "plain":
            raise Unsupported("the determinant ratio needs a lower Cholesky factor")
        lower = root.entries()
        pivots = kernels.real(kernels.diagonal(lower))
        checks = (
            verify_promise(hermitian, base, hermitian_pairs(base.matrix)),
            require(resolved(pivots * pivots, kernels.diagonal(base.matrix))),
        )
        w = kernels.solve_triangular(kernels.astype(lower, dtype=dtype), u, lower=True)
    gram = w.conj().T @ w
    small = gram + kernels.eye(gram, n=rank, dtype=dtype)
    factor = kernels.cholesky(small)
    pivots = kernels.real(kernels.diagonal(factor))
    value = 2 * kernels.sum(kernels.log(kernels.where(pivots > 0, pivots, 1)))
    # A nonzero update can round away when adding the identity or taking its root.
    reliable = resolved(value, 1) | kernels.all(kernels.eq(u, 0))
    return guard(
        value,
        *checks,
        require(kernels.all(kernels.isfinite(w))),
        require(kernels.all(kernels.isfinite(factor)) & kernels.all(pivots > 0)),
        require(resolved(pivots * pivots, kernels.diagonal(small))),
        require(reliable),
    )


rules = (logdet_ratio,)
