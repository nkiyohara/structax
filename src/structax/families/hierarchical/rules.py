"""Planning rules for exact binary hierarchical matrices."""

from dataclasses import replace
from numbers import Number
from typing import Any

from ... import kernels as k
from ...fields import literal_one
from ...ir import ask
from ...operators import Array, Diagonal, Identity, Inverse, Operator, Product, Sum, inv, same
from ...properties import hermitian, positive_definite, symmetric
from ...queries import Apply, DiagonalEntries, Query, SLogDet, Trace, diagonal
from ...rules import forms as factored_forms
from ...rules.core import factorization, properties_of, reduction
from ...rules.forwarding import forward_query
from .algorithms import add_hodlr, selected_general_hss, selected_hodlr, selected_hss
from .algorithms import hodlr_cholesky as _hodlr_cholesky
from .algorithms import hodlr_woodbury as _hodlr_woodbury
from .algorithms import hss_cholesky as _hss_cholesky
from .algorithms import hss_nested_inverse as _hss_ulv
from .algorithms import slogdet_hodlr_sqrt_factor as _slogdet_hodlr_root
from .algorithms import slogdet_hodlr_woodbury as _slogdet_hodlr_woodbury
from .algorithms import slogdet_hss_sqrt_factor as _slogdet_hss_root
from .algorithms import slogdet_hss_ulv as _slogdet_hss_ulv
from .algorithms import solve_hodlr_sqrt_factor as _solve_hodlr_root
from .algorithms import solve_hodlr_woodbury as _solve_hodlr_woodbury
from .algorithms import solve_hss_sqrt_factor as _solve_hss_root
from .algorithms import solve_hss_ulv as _solve_hss_ulv
from .operators import (
    HODLR,
    HSS,
    HSSULV,
    HODLRFactor,
    HODLRWoodbury,
    HSSRoot,
    _adjoint,
    _cast,
    _join,
)

_HODLR = "S. Ambikasaran et al., IEEE TPAMI 38 (2016), 252–265, §3"
_ULV = "S. Chandrasekaran, M. Gu and T. Pals, SIAM J. Matrix Anal. Appl. 28 (2006), 603–622"


@reduction(
    DiagonalEntries,
    where=lambda q: isinstance(q.operator, (HODLR, HSS)) and q.offset == 0,
    proof="Structax.Hierarchical.diagonal",
)
def diagonal_hierarchical(q: DiagonalEntries) -> Array:
    """The main diagonal lies entirely in the stored diagonal blocks."""
    a = q.operator
    blocks = a.diagonal_blocks if isinstance(a, HODLR) else a.diagonals
    dtype = a.dtype
    values = _join(k.diagonal(_cast(x, dtype)) for x in blocks)
    return k.conj(values) if a.orientation in ("adjoint", "conjugate") else values


@reduction(Trace, proof="Structax.Hierarchical.trace")
def trace_hierarchical(a: HODLR | HSS) -> Array:
    """Add the traces of the diagonal blocks."""
    return _cast(k.sum(ask(diagonal(a))), a.dtype)


@factorization(
    factored_forms.sqrt_factor,
    when=(hermitian, positive_definite),
    proof="Structax.Hierarchical.hodlr_cholesky",
    reference=_HODLR,
)
def hodlr_cholesky(a: HODLR) -> Operator:
    "Whiten each sibling pair and factor the interaction in its thin QR bases."
    return _hodlr_cholesky(a)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, HODLRFactor),
    proof="Structax.Hierarchical.hodlr_root_solve",
)
def solve_hodlr_sqrt_factor(a: Inverse, vector: Array) -> Array:
    "Invert each local triangular factor in reverse product order."
    return _solve_hodlr_root(a, vector)


@reduction(SLogDet, proof="Structax.Hierarchical.hodlr_root_det")
def slogdet_hodlr_sqrt_factor(a: HODLRFactor) -> tuple[Array, Array]:
    "Only the triangular leaf and core factors contribute to the determinant."
    return _slogdet_hodlr_root(a)


@factorization(
    factored_forms.solvable,
    where=lambda a: positive_definite not in properties_of(a),
    proof="Structax.KktHodlr.sibling_factor",
    reference=_HODLR,
)
def hodlr_woodbury(a: HODLR) -> Operator:
    """[[A₁, U₁ V₂ᴴ], [U₂ V₁ᴴ, A₂]] = (A₁ ⊕ A₂)(I + W V), with W = A₁⁻¹ U₁ ⊕ A₂⁻¹ U₂ and one
    pivoted core I + V W per sibling pair. Leaves and cores are checked as they are factored."""
    return _hodlr_woodbury(a)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, HODLRWoodbury),
    proof="Structax.KktHodlr.sibling_solve",
)
def solve_hodlr_woodbury(a: Inverse, vector: Array) -> Array:
    """Solve both children, then subtract W (I + V W)⁻¹ V from their solution. An adjoint
    system reads the same factors in reverse (`Structax.KktHodlr.sibling_adjoint_solve`)."""
    return _solve_hodlr_woodbury(a, vector)


@reduction(SLogDet, proof="Structax.KktHodlr.sibling_det")
def slogdet_hodlr_woodbury(a: HODLRWoodbury) -> tuple[Array, Array]:
    """The determinant multiplies those of the leaves and of every sibling core."""
    return _slogdet_hodlr_woodbury(a)


@factorization(
    factored_forms.sqrt_factor,
    when=(hermitian, positive_definite),
    where=lambda a: positive_definite in properties_of(a),
    proof="Structax.HierarchicalSelected.hss_root",
    reference=_ULV,
)
def hss_cholesky(a: HSS) -> Operator:
    "Eliminate the orthogonal complement of each nested interface symmetrically."
    return _hss_cholesky(a)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, HSSRoot),
    proof="Structax.HierarchicalSelected.hss_root_solve",
)
def solve_hss_sqrt_factor(a: Inverse, vector: Array) -> Array:
    "Substitute through the shared symmetric elimination tree."
    return _solve_hss_root(a, vector)


@reduction(SLogDet, proof="Structax.HierarchicalSelected.hss_root_det")
def slogdet_hss_sqrt_factor(a: HSSRoot) -> tuple[Array, Array]:
    "Sum the local pivot log determinants of the symmetric tree."
    return _slogdet_hss_root(a)


def _selected_root(a):
    if not isinstance(a, Product) or len(a.factors) != 2:
        return None
    left, right = a.factors
    if (
        isinstance(left, Inverse)
        and isinstance(right, Inverse)
        and isinstance(right.operand, (HODLRFactor, HSSRoot))
        and right.operand.orientation in ("plain", "conjugate")
        and same(left.operand, right.operand.H)
    ):
        return right.operand
    return None


@reduction(
    DiagonalEntries,
    where=lambda q: q.offset == 0 and _selected_root(q.operator) is not None,
    proof="Structax.HierarchicalSelected.inverse_diagonal",
    reference=_ULV,
)
def diagonal_inverse_sqrt_factor(q: DiagonalEntries) -> Array:
    "Select the inverse leaf blocks by the factor's tree recursion."
    root = _selected_root(q.operator)
    values = selected_hodlr(root.tree) if isinstance(root, HODLRFactor) else selected_hss(root)
    return _cast(values, q.operator.dtype)


@reduction(
    Trace,
    where=lambda a: _selected_root(a) is not None,
    proof="Structax.HierarchicalSelected.inverse_trace",
)
def trace_inverse_sqrt_factor(a: Product) -> Array:
    "Sum the selected inverse diagonal using the same root factor."
    return k.sum(ask(diagonal(a)))


@factorization(
    factored_forms.solvable,
    where=lambda a: positive_definite not in properties_of(a),
    proof="Structax.HierarchicalSelected.nested_factor",
    reference=_ULV,
)
def hss_ulv(a: HSS) -> Operator:
    "Eliminate nested sibling updates while retaining inverse interface maps."
    return _hss_ulv(a)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, HSSULV),
    proof="Structax.HierarchicalSelected.nested_solve",
)
def solve_hss_ulv(a: Inverse, vector: Array) -> Array:
    "Sweep the local eliminations up to the root and recover the solution."
    return _solve_hss_ulv(a, vector)


@reduction(SLogDet, proof="Structax.HierarchicalSelected.nested_det")
def slogdet_hss_ulv(a: HSSULV) -> tuple[Array, Array]:
    "Multiply pivot and unitary phases, and add local log-magnitudes."
    return _slogdet_hss_ulv(a)


@reduction(
    DiagonalEntries,
    where=lambda q: (
        q.offset == 0
        and isinstance(q.operator, Inverse)
        and isinstance(q.operator.operand, HSSULV)
        and bool(q.operator.operand.inverse_tree)
    ),
    proof="Structax.HierarchicalSelected.general_inverse_diagonal",
)
def diagonal_inverse_hss_ulv(q: DiagonalEntries) -> Array:
    "Propagate inverse interface corrections down a general HSS tree."
    return selected_general_hss(q.operator.operand)


@reduction(
    Trace,
    where=lambda a: isinstance(a.operand, HSSULV) and bool(a.operand.inverse_tree),
    proof="Structax.HierarchicalSelected.general_inverse_trace",
)
def trace_inverse_hss_ulv(a: Inverse) -> Array:
    "Sum the selected diagonal of the shared general HSS factor."
    return k.sum(ask(diagonal(a)))


def _diagonal_sum(a, kind):
    return sum(isinstance(t, kind) for t in a.terms) == 1 and all(
        isinstance(t, (kind, Diagonal, Identity)) for t in a.terms
    )


def _hodlr_sum(a):
    trees = tuple(t for t in a.terms if isinstance(t, HODLR))
    return (
        len(trees) >= 2
        and all(isinstance(t, (HODLR, Diagonal, Identity)) for t in a.terms)
        and all(
            tuple(d.shape[0] for d in t.diagonal_blocks)
            == tuple(d.shape[0] for d in trees[0].diagonal_blocks)
            and len(t.off_diagonal) == len(trees[0].off_diagonal)
            for t in trees[1:]
        )
    )


@factorization(
    factored_forms.leaf,
    where=_hodlr_sum,
    proof="Structax.HierarchicalSelected.hodlr_sum",
)
def sum_hodlr(a: Sum) -> Operator:
    """Combine matching HODLR partitions, including any diagonal shifts."""
    trees, weights, shifts, shift_weights = [], [], [], []
    for weight, term in zip(a.weights, a.terms, strict=True):
        if isinstance(term, HODLR):
            trees.append(term)
            weights.append(weight)
        else:
            shifts.append(term)
            shift_weights.append(weight)
    props = properties_of(a)
    if all(symmetric in properties_of(t) for t in a.terms):
        props = props | {symmetric}
    tree = replace(add_hodlr(trees, weights, a.dtype), properties=props)
    if shifts:
        combined = Sum((1, *shift_weights), (tree, *shifts), properties=props)
        return _shifted_hierarchy(combined, HODLR)
    return tree


def _shifted_hierarchy(a, kind):
    base = next(t for t in a.terms if isinstance(t, kind))
    weight = a.weights[a.terms.index(base)]
    conjugated = base.orientation in ("adjoint", "conjugate")
    if conjugated:
        weight = weight.conjugate() if isinstance(weight, Number) else k.conj(weight)
    blocks = base.diagonal_blocks if isinstance(base, HODLR) else base.diagonals
    shift = k.zeros((a.shape[0],), dtype=a.dtype, like=blocks[0])
    for w, term in zip(a.weights, a.terms, strict=True):
        if term is base:
            continue
        values = (
            k.ones((a.shape[0],), dtype=a.dtype, like=blocks[0])
            if isinstance(term, Identity)
            else term.in_orientation(term.values)
        )
        shift = shift + w * _cast(values, a.dtype)
    if conjugated:
        shift = k.conj(shift)
    updated, start = [], 0
    for block in blocks:
        n = block.shape[0]
        index = k.arange(block, n=n)
        entries = _cast(block, a.dtype)
        if not literal_one(weight):
            entries = entries * weight
        # Update the stored block without forming a separate dense shift.
        diagonal = k.eq(index[:, None], index)
        updated.append(k.where(diagonal, entries + shift[start : start + n, None], entries))
        start += n
    if literal_one(weight):
        field = "diagonal_blocks" if isinstance(base, HODLR) else "diagonals"
        return replace(base, **{field: tuple(updated)}, properties=properties_of(a))
    if isinstance(base, HODLR):
        levels = tuple(
            tuple(
                (
                    (weight * _cast(up[0], a.dtype), up[1]),
                    (weight * _cast(down[0], a.dtype), down[1]),
                )
                for up, original_down in level
                for down in (original_down if original_down is not None else (up[1], up[0]),)
            )
            for level in base.off_diagonal
        )
        return replace(
            base, diagonal_blocks=tuple(updated), off_diagonal=levels, properties=properties_of(a)
        )
    levels = tuple(
        tuple(
            (
                weight * _cast(up, a.dtype),
                weight * _cast(down if down is not None else _adjoint(up), a.dtype),
            )
            for up, down in level
        )
        for level in base.b_generators
    )
    return replace(base, diagonals=tuple(updated), b_generators=levels, properties=properties_of(a))


@factorization(
    factored_forms.leaf,
    where=lambda a: _diagonal_sum(a, HODLR),
    proof="Structax.Hierarchical.absorb_diagonal",
)
def sum_hodlr_diagonal(a: Sum) -> Operator:
    """Absorb a weighted diagonal shift into the diagonal leaves of a HODLR matrix."""
    return _shifted_hierarchy(a, HODLR)


@factorization(
    factored_forms.leaf,
    where=lambda a: _diagonal_sum(a, HSS),
    proof="Structax.Hierarchical.absorb_diagonal",
)
def sum_hss_diagonal(a: Sum) -> Operator:
    """Absorb a weighted diagonal shift into the diagonal leaves of an HSS matrix."""
    return _shifted_hierarchy(a, HSS)


@factorization(
    (factored_forms.solvable, factored_forms.sqrt_factor, factored_forms.congruence),
    where=lambda a: _hodlr_sum(a) or _diagonal_sum(a, HODLR) or _diagonal_sum(a, HSS),
    forms=lambda a, *, shape: (
        factored_forms.FormRequest(factored_forms.FormRequest(a, factored_forms.leaf), shape),
    ),
    proof="Structax.Closure.factor_through_form",
)
def shifted_hierarchy_form(a: Sum, forms: Any) -> Operator:
    """A combined hierarchy inherits the hierarchy's exact forms."""
    return forms[0]


def _shifted_hierarchy_request(a):
    subject = a.operand if isinstance(a, Inverse) else a
    if isinstance(subject, Sum) and (
        _hodlr_sum(subject) or _diagonal_sum(subject, HODLR) or _diagonal_sum(subject, HSS)
    ):
        return (factored_forms.FormRequest(subject, factored_forms.leaf),)
    return ()


@reduction(
    Query,
    batchable=True,
    forms=_shifted_hierarchy_request,
    where=lambda q: bool(_shifted_hierarchy_request(q.operator)),
    proof="Structax.Closure.through_a_form",
)
def through_shifted_hierarchy(query: Query, forms: Any) -> Any:
    """Evaluate a query after combining compatible hierarchical terms and diagonal shifts."""
    form = inv(forms[0]) if isinstance(query.operator, Inverse) else forms[0]
    return forward_query(query, form)


rules = (
    sum_hodlr,
    through_shifted_hierarchy,
    sum_hodlr_diagonal,
    sum_hss_diagonal,
    shifted_hierarchy_form,
    diagonal_hierarchical,
    trace_hierarchical,
    hodlr_cholesky,
    solve_hodlr_sqrt_factor,
    slogdet_hodlr_sqrt_factor,
    hodlr_woodbury,
    solve_hodlr_woodbury,
    slogdet_hodlr_woodbury,
    hss_cholesky,
    solve_hss_sqrt_factor,
    slogdet_hss_sqrt_factor,
    diagonal_inverse_sqrt_factor,
    trace_inverse_sqrt_factor,
    hss_ulv,
    diagonal_inverse_hss_ulv,
    trace_inverse_hss_ulv,
    solve_hss_ulv,
    slogdet_hss_ulv,
)
