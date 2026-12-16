"""Paid reductions across scalar query operands."""

from typing import Any

from .. import kernels
from ..calculus.scalar import logdet_ratio_parts
from ..checks import pivot_tolerance, resolved
from ..errors import Unsupported
from ..ir import Value, guard, require, verify_promise
from ..ir.trace import current
from ..operators import Dense, Diagonal, Triangular
from ..properties import positive_definite
from ..queries import ScalarExpression, working_precision
from ..rules import core
from ..rules import forms as factored_forms
from ..rules.core import reduction


def _ratio_forms(a):
    return tuple(factored_forms.sqrt_factor.of(b) for b in a.terms if isinstance(b, Dense))


@reduction(
    ScalarExpression,
    where=lambda q: logdet_ratio_parts(q) is not None,
    forms=_ratio_forms,
    proof="Structax.Updates.logdet_update",
)
def logdet_ratio(query: ScalarExpression, forms: Any) -> Any:
    """For B = L Lᴴ positive definite and W = L⁻¹ U,
    log det(B + U Uᴴ) − log det B = log det(I + Wᴴ W)."""
    base, basis = logdet_ratio_parts(query)
    if positive_definite not in core.properties_of(base):
        raise Unsupported("the determinant ratio needs a positive definite base")
    rank = basis.shape[1]
    limit = current().dense_entry_limit
    if limit is not None and int(rank) ** 2 > limit:
        raise Unsupported("the determinant ratio core exceeds the formation limit")
    dtype = working_precision(query.operator)
    u = kernels.astype(basis.in_orientation(basis.matrix), dtype=dtype)
    checks: tuple[Value, ...]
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
        # The shared dense Cholesky verifies symmetry. The ratio solve
        # additionally requires the size-dependent pivot bound.
        checks = (require(resolved(pivots * pivots, kernels.diagonal(base.matrix))),)
        w = kernels.solve_triangular(kernels.astype(lower, dtype=dtype), u, lower=True)
    gram = w.conj().T @ w
    small = gram + kernels.eye(gram, n=rank, dtype=dtype)
    factor = kernels.cholesky(small)
    pivots = kernels.real(kernels.diagonal(factor))
    value = 2 * kernels.sum(kernels.log(kernels.where(pivots > 0, pivots, 1)))
    # A nonzero update can round away when adding the identity or taking its root.
    zero = kernels.all(kernels.eq(u, 0))
    reliable = (kernels.abs(value) > pivot_tolerance(1, value.dtype)) | zero
    return guard(
        value,
        *checks,
        require(kernels.all(kernels.isfinite(w))),
        require(kernels.all(kernels.isfinite(factor)) & kernels.all(pivots > 0)),
        require(resolved(pivots * pivots, kernels.diagonal(small))),
        require(reliable),
    )


rules = (logdet_ratio,)
