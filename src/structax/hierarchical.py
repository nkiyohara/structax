"""Exact binary hierarchical matrices and their structured direct factors."""

from dataclasses import dataclass, replace
from itertools import chain
from numbers import Number
from typing import Any, ClassVar

from . import kernels as k
from .backends import canonical_dtype, register_kinds, working_dtype
from .checks import resolved, tolerance
from .errors import Unsupported
from .fields import Structured, literal_one, static
from .ir import ask, check, guard, verify
from .operators import Array, Diagonal, Identity, Inverse, Leaf, Operator, Sum, inv
from .operators.helpers import _array, _orientations, _promote
from .properties import Property, assume, hermitian, positive_definite
from .queries import Apply, Diag, LogDet, Query, SLogDet, Trace, diagonal
from .rules import shapes
from .rules.core import factorization, properties_of, reduction

_HODLR = "S. Ambikasaran et al., IEEE TPAMI 38 (2016), 252–265, §3"
_ULV = "S. Chandrasekaran, M. Gu and T. Pals, SIAM J. Matrix Anal. Appl. 28 (2006), 603–622"


def _join(items, axis=0):
    items = tuple(items)
    return items[0] if len(items) == 1 else k.concatenate(items, axis=axis)


def _pairs(items):
    return zip(items[::2], items[1::2], strict=True)


def _adjoint(a):
    return k.conj(k.moveaxis(a, source=-1, destination=-2))


def _cast(a, dtype):
    return a if canonical_dtype(a) == dtype else k.astype(a, dtype=dtype)


def _identity(size, like):
    return k.one_hot(k.arange(like, n=size), n=size, dtype=like.dtype)


def _dtype(arrays):
    return _promote(*(canonical_dtype(x) for x in arrays))


def _conj(a):
    orientation = _orientations[True][_orientations[False][a.orientation]]
    return replace(a, orientation=orientation)


def _adjointed(a):
    return a.orientation in ("transpose", "adjoint")


def _conjugated_action(a):
    return a.orientation in ("transpose", "conjugate")


def _on_columns(x, action):
    if len(x.shape) == 1:
        return action(x[:, None])[:, 0]
    return action(x)


def _sizes(diagonals):
    return tuple(d.shape[0] for d in diagonals)


def _validate_tree(diagonals, levels):
    count = len(diagonals)
    if count < 1 or count & (count - 1):
        raise ValueError("the binary tree needs a power-of-two number of diagonal blocks")
    if any(len(d.shape) != 2 or d.shape[0] != d.shape[1] or not int(d.shape[0]) for d in diagonals):
        raise ValueError("diagonal blocks must be nonempty square matrices")
    if tuple(map(len, levels)) != tuple(count >> i for i in range(1, count.bit_length())):
        raise ValueError("give sibling levels in leaf-to-root order")


def _pair_of_matrices(pair):
    if len(pair) != 2:
        raise ValueError("expected a pair of matrices")
    return tuple(_array(matrix, 2) for matrix in pair)


def _matrix_input(value):
    if hasattr(value, "shape"):
        return len(value.shape) == 2
    return isinstance(value, (tuple, list)) and bool(value) and isinstance(value[0], (tuple, list))


@dataclass(frozen=True, repr=False, eq=False)
class HODLR(Leaf):
    """Diagonal leaves and low-rank sibling interactions."""

    serializable: ClassVar[bool] = True

    diagonal_blocks: tuple[Array, ...]
    off_diagonal: tuple[tuple[tuple, ...], ...]

    def __post_init__(self):
        _validate_tree(self.diagonal_blocks, self.off_diagonal)
        sizes = _sizes(self.diagonal_blocks)
        for level in self.off_diagonal:
            for (upper, lower), (left, right) in zip(level, _pairs(sizes), strict=True):
                blocks = ((upper, (left, right)),)
                if lower is not None:
                    blocks += ((lower, (right, left)),)
                for (u, v), (m, n) in blocks:
                    if (u.shape[0], v.shape[0]) != (m, n) or u.shape[1] != v.shape[1]:
                        raise ValueError("off-diagonal factors must match sibling sizes and rank")
            sizes = tuple(left + right for left, right in _pairs(sizes))

    @property
    def shape(self):
        return (sum(_sizes(self.diagonal_blocks)),) * 2

    @property
    def dtype(self):
        factors = (
            x
            for level in self.off_diagonal
            for node in level
            for pair in node
            if pair
            for x in pair
        )
        return _dtype(chain(self.diagonal_blocks, factors))

    def conj(self):
        """Conjugate the represented matrix."""
        return _conj(self)

    def matvec(self, x):
        return _hierarchical_action(self, x, _hodlr_apply)

    def norm_bound(self):
        dtype = working_dtype(self.dtype)
        bound = _maximum(_matrix_bound(_cast(d, dtype)) for d in self.diagonal_blocks)
        for level in self.off_diagonal:
            bound = bound + _maximum(
                _matrix_bound(_cast(u, dtype)) * _matrix_bound(_cast(v, dtype))
                for upper, lower in level
                for u, v in (upper, lower or upper)
            )
        return bound


def hodlr(diagonal_blocks, off_diagonal, *properties: Property) -> HODLR:
    """Build a HODLR matrix from diagonal leaves and levels in leaf-to-root order.

    Each sibling entry is a pair U_left, V_right for the upper block U_left V_rightᴴ.
    Supply a pair of pairs to store both blocks. An omitted lower block is the
    adjoint of the upper block.
    """

    def entry(node):
        first, second = node
        if isinstance(first, (tuple, list)) and len(first) == 2 and all(map(_matrix_input, first)):
            return _pair_of_matrices(first), None if second is None else _pair_of_matrices(second)
        return _pair_of_matrices(node), None

    blocks = tuple(_array(d, 2) for d in diagonal_blocks)
    levels = tuple(tuple(entry(node) for node in level) for level in off_diagonal)
    return assume(HODLR(blocks, levels), *properties)


@dataclass(frozen=True, repr=False, eq=False)
class HSS(Leaf):
    """Diagonal leaves, nested column and row bases, and sibling generators."""

    serializable: ClassVar[bool] = True

    diagonals: tuple[Array, ...]
    u_bases: tuple[Array, ...]
    v_bases: tuple[Array, ...] | None
    b_generators: tuple[tuple[tuple, ...], ...]
    r_transfers: tuple[tuple[tuple, ...], ...]
    w_transfers: tuple[tuple[tuple, ...], ...] | None

    def __post_init__(self):
        _validate_tree(self.diagonals, self.b_generators)
        u, v = self.u_bases, self.row_bases
        sizes = _sizes(self.diagonals)
        if len(u) != len(sizes) or len(v) != len(sizes):
            raise ValueError("give a column and row basis at every leaf")
        if any(x.shape[0] != m or y.shape[0] != m for x, y, m in zip(u, v, sizes, strict=True)):
            raise ValueError("leaf bases must match the diagonal block sizes")
        column_ranks = tuple(x.shape[1] for x in u)
        row_ranks = tuple(x.shape[1] for x in v)
        counts = tuple(map(len, self.b_generators[:-1]))
        if (
            tuple(map(len, self.r_transfers)) != counts
            or tuple(map(len, self.row_transfers)) != counts
        ):
            raise ValueError("give two transfers at every internal node below the root")
        for i, level in enumerate(self.b_generators):
            for (up, down), (ul, ur), (vl, vr) in zip(
                level, _pairs(column_ranks), _pairs(row_ranks), strict=True
            ):
                lower_shape = (ur, vl) if down is not None else (vl, ur)
                if up.shape != (ul, vr) or (up if down is None else down).shape != lower_shape:
                    raise ValueError("sibling generators must match their column and row ranks")
            if i < len(counts):
                column_ranks = _transfer_ranks(self.r_transfers[i], column_ranks)
                row_ranks = _transfer_ranks(self.row_transfers[i], row_ranks)

    @property
    def row_bases(self):
        return self.u_bases if self.v_bases is None else self.v_bases

    @property
    def row_transfers(self):
        return self.r_transfers if self.w_transfers is None else self.w_transfers

    @property
    def shape(self):
        return (sum(_sizes(self.diagonals)),) * 2

    @property
    def dtype(self):
        factors = (
            x
            for levels in (self.b_generators, self.r_transfers, self.w_transfers or ())
            for level in levels
            for pair in level
            for x in pair
            if x is not None
        )
        return _dtype(chain(self.diagonals, self.u_bases, self.v_bases or (), factors))

    def conj(self):
        """Conjugate the represented matrix."""
        return _conj(self)

    def matvec(self, x):
        return _hierarchical_action(self, x, _hss_apply)

    def norm_bound(self):
        return _hss_norm_bound(self)


def _transfer_ranks(transfers, ranks):
    result = []
    for (left, right), (lrank, rrank) in zip(transfers, _pairs(ranks), strict=True):
        if (left.shape[0], right.shape[0]) != (lrank, rrank) or left.shape[1] != right.shape[1]:
            raise ValueError("transfers must match child ranks and share a parent rank")
        result.append(left.shape[1])
    return tuple(result)


def hss(
    diagonals,
    u_bases,
    v_bases=None,
    b_generators=(),
    r_transfers=(),
    w_transfers=None,
    *properties: Property,
) -> HSS:
    """Build an HSS matrix with U_left B_left_right V_rightᴴ between siblings.

    Levels run from leaf parents to the root. Give one generator per sibling
    pair to mirror its adjoint, or an upper and lower pair. Transfers at each
    internal node except the root are left and right matrices that map parent
    basis coefficients into the children. Omitted row bases and transfers
    share their column counterparts.
    """

    def interactions(node):
        if isinstance(node, (tuple, list)) and len(node) == 2 and _matrix_input(node[0]):
            upper, lower = node
            return _array(upper, 2), _array(lower, 2) if lower is not None else None
        return _array(node, 2), None

    def matrices(items):
        return tuple(_array(x, 2) for x in items)

    def transfers(levels):
        return tuple(tuple(_pair_of_matrices(node) for node in level) for level in levels)

    result = HSS(
        matrices(diagonals),
        matrices(u_bases),
        None if v_bases is None else matrices(v_bases),
        tuple(tuple(interactions(node) for node in level) for level in b_generators),
        transfers(r_transfers),
        None if w_transfers is None else transfers(w_transfers),
    )
    return assume(result, *properties)


def _hierarchical_action(a, x, action):
    def apply(rhs):
        dtype = _promote(a.dtype, canonical_dtype(rhs))
        rhs = _cast(rhs, dtype)
        if _conjugated_action(a):
            return k.conj(action(a, k.conj(rhs), _adjointed(a), dtype))
        return action(a, rhs, _adjointed(a), dtype)

    return _on_columns(x, apply)


def _hss_norm_bound(a):
    dtype = working_dtype(a.dtype)
    ones = k.ones((a.shape[0], 1), dtype=dtype, like=a.diagonals[0])
    row = k.max(k.real(_hss_apply(a, ones, False, dtype, absolute=True)))
    column = k.max(k.real(_hss_apply(a, ones, True, dtype, absolute=True)))
    return k.sqrt(row) * k.sqrt(column)


def _batch(function, rows):
    """Batch a level if each item uses the same core dimensions."""
    first, *rest = rows
    if not rest:
        return (function(*first),)
    shapes = tuple(x.shape for x in first)
    if any(tuple(x.shape for x in row) != shapes for row in rest):
        return tuple(function(*row) for row in rows)
    stacked = tuple(_join(x[None, ...] for x in column) for column in zip(*rows, strict=True))
    result = function(*stacked)
    if isinstance(result, tuple):
        return tuple(tuple(x[i] for x in result) for i in range(len(rows)))
    return tuple(result[i] for i in range(len(rows)))


def _entries(dtype, absolute):
    def convert(x):
        x = _cast(x, dtype)
        return _cast(k.abs(x), dtype) if absolute else x

    return convert


def _hodlr_apply(a, rhs, adjoint, dtype):
    entries = _entries(dtype, False)
    blocks = tuple(entries(x) for x in a.diagonal_blocks)
    x = k.split(rhs, sizes=_sizes(blocks))
    y = _batch(
        k.matmul, tuple(zip(tuple(map(_adjoint, blocks)) if adjoint else blocks, x, strict=True))
    )

    def sibling(ul, vr, ur, vl, left, right, yl, yr):
        yl = yl + k.matmul(ul, k.matmul(_adjoint(vr), right))
        yr = yr + k.matmul(ur, k.matmul(_adjoint(vl), left))
        return _join((yl, yr), axis=-2)

    for level in a.off_diagonal:
        rows = []
        for (upper, lower), (left, right), (yl, yr) in zip(
            level, _pairs(x), _pairs(y), strict=True
        ):
            lower = upper[::-1] if lower is None else lower
            upper, lower = (lower[::-1], upper[::-1]) if adjoint else (upper, lower)
            rows.append((*map(entries, (*upper, *lower)), left, right, yl, yr))
        y = _batch(sibling, rows)
        if len(y) > 1:
            x = tuple(_join(pair) for pair in _pairs(x))
    return _join(y)


def _hss_data(a, adjoint, dtype, absolute=False):
    entries = _entries(dtype, absolute)
    blocks = tuple(entries(x) for x in a.diagonals)
    u = tuple(map(entries, a.u_bases))
    v = tuple(map(entries, a.row_bases))
    b = tuple(
        tuple(
            (entries(top), _adjoint(entries(top)) if bottom is None else entries(bottom))
            for top, bottom in level
        )
        for level in a.b_generators
    )

    def transfers(levels):
        return tuple(tuple(tuple(map(entries, pair)) for pair in level) for level in levels)

    r, w = transfers(a.r_transfers), transfers(a.row_transfers)
    if adjoint:
        blocks = tuple(map(_adjoint, blocks))
        u, v, r, w = v, u, w, r
        b = tuple(tuple((_adjoint(down), _adjoint(up)) for up, down in level) for level in b)
    return blocks, u, v, b, r, w


def _hss_apply(a, rhs, adjoint, dtype, absolute=False):
    blocks, u, v, b, r, w = _hss_data(a, adjoint, dtype, absolute)
    if not b:
        return k.matmul(blocks[0], rhs)
    x = k.split(rhs, sizes=_sizes(blocks))
    sources = [_batch(lambda basis, x: k.matmul(_adjoint(basis), x), tuple(zip(v, x, strict=True)))]

    def outgoing(wl, wr, left, right):
        return k.matmul(_adjoint(wl), left) + k.matmul(_adjoint(wr), right)

    for level in w:
        rows = tuple(
            (*transfer, *children)
            for transfer, children in zip(level, _pairs(sources[-1]), strict=True)
        )
        sources.append(_batch(outgoing, rows))

    def interact(up, down, left, right):
        return k.matmul(up, right), k.matmul(down, left)

    def propagate(rl, rr, state, left, right):
        return left + k.matmul(rl, state), right + k.matmul(rr, state)

    incoming = None
    for i in reversed(range(len(b))):
        rows = tuple(
            (*pair, *children) for pair, children in zip(b[i], _pairs(sources[i]), strict=True)
        )
        output = _batch(interact, rows)
        if incoming is not None:
            rows = tuple(
                (*transfer, state, *children)
                for transfer, state, children in zip(r[i], incoming, output, strict=True)
            )
            output = _batch(propagate, rows)
        incoming = tuple(chain.from_iterable(output))

    def leaf(block, basis, rhs, response):
        return k.matmul(block, rhs) + k.matmul(basis, response)

    return _join(_batch(leaf, tuple(zip(blocks, u, x, incoming, strict=True))))


@reduction(
    Diag,
    where=lambda q: isinstance(q.operator, (HODLR, HSS)) and q.offset == 0,
    proof="Structax.Hierarchical.diagonal",
)
def diagonal_hierarchical(q: Diag) -> Array:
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


@dataclass(frozen=True, repr=False, eq=False)
class HODLRFactor(Leaf):
    """A block-diagonal leaf Cholesky factor followed by low-rank updates."""

    serializable: ClassVar[bool] = True

    tree: tuple

    @property
    def shape(self):
        return (_root_size(self.tree),) * 2

    @property
    def dtype(self):
        return canonical_dtype(self.tree[-1])

    def conj(self):
        """Conjugate the represented factor."""
        return _conj(self)

    def matvec(self, x):
        return _hierarchical_action(self, x, _hodlr_factor_apply)

    def norm_bound(self):
        return _root_bound(self.tree)


def _root_size(tree):
    if len(tree) == 1:
        return tree[0].shape[0]
    _, _, ql, qr, _, _ = tree
    return ql.shape[0] + qr.shape[0]


def _root_bound(tree):
    if len(tree) == 1:
        return _matrix_bound(tree[0])
    left, right, _, _, coupling, core = tree
    bound = k.maximum(_root_bound(left), _root_bound(right))
    if not int(core.shape[0]):
        return bound
    return bound * (k.maximum(1, _matrix_bound(core)) + _matrix_bound(coupling))


def _matrix_bound(x):
    magnitude = k.abs(x)
    if not min(map(int, x.shape)):
        return k.sum(magnitude)
    return k.sqrt(k.max(k.sum(magnitude, axis=0))) * k.sqrt(k.max(k.sum(magnitude, axis=1)))


def _maximum(values):
    return k.max(_join(value[None] for value in values))


def _root_action(tree, b, *, inverse, adjoint):
    orientation = "adjoint" if adjoint else "plain"
    if len(tree) == 1:
        (leaf,) = tree
        if inverse:
            return k.solve_triangular(leaf, b, lower=True, orientation=orientation)
        return k.matmul(_adjoint(leaf) if adjoint else leaf, b)
    left, right, ql, qr, coupling, core = tree

    def children(b):
        near, far = k.split(b, sizes=(ql.shape[0], qr.shape[0]))
        return _join(
            (
                _root_action(left, near, inverse=inverse, adjoint=adjoint),
                _root_action(right, far, inverse=inverse, adjoint=adjoint),
            )
        )

    def update(b):
        if not int(core.shape[0]):
            return b + k.sum(core)
        bl, br = k.split(b, sizes=(ql.shape[0], qr.shape[0]))
        cr = k.matmul(_adjoint(qr), br)
        if adjoint:
            transformed = (
                k.solve_triangular(core, cr, lower=True, orientation=orientation)
                if inverse
                else k.matmul(_adjoint(core), cr)
            )
            cl = -k.matmul(coupling, transformed) if inverse else k.matmul(coupling, cr)
            bl = bl + k.matmul(ql, cl)
        else:
            cl = k.matmul(_adjoint(coupling), k.matmul(_adjoint(ql), bl))
            transformed = (
                k.solve_triangular(core, cr - cl, lower=True)
                if inverse
                else k.matmul(core, cr) + cl
            )
        return _join((bl, br + k.matmul(qr, transformed - cr)))

    return update(children(b)) if inverse != adjoint else children(update(b))


def _hodlr_factor_apply(a, rhs, adjoint, dtype):
    return _root_action(a.tree, rhs, inverse=False, adjoint=adjoint)


def _thin_qr(x):
    return k.qr(k.where(k.all(k.isfinite(x)), x, 0))


def _hermitian_leaf(a, d):
    return verify(hermitian, a, k.all(k.eq(d, _adjoint(d))))


def _hermitian_siblings(upper, lower):
    """Compare the two blocks in the span of both pairs of generators."""
    ul, vr = upper
    ur, vl = lower
    ru = ul.shape[1]
    if not (int(ru) or int(ur.shape[1])):
        return k.all(k.isfinite(ul))
    finite = k.all(k.isfinite(ul)) & k.all(k.isfinite(vr))
    finite = finite & k.all(k.isfinite(ur)) & k.all(k.isfinite(vl))
    _, rl = _thin_qr(_join((ul, vl), axis=1))
    _, rr = _thin_qr(_join((vr, ur), axis=1))
    top = k.matmul(rl[:, :ru], _adjoint(rr[:, :ru]))
    bottom_h = k.matmul(rl[:, ru:], _adjoint(rr[:, ru:]))
    scale = k.maximum(k.max(k.abs(top)), k.max(k.abs(bottom_h)))
    gap = k.max(k.abs(top - bottom_h))
    return finite & (gap <= tolerance(max(ul.shape[0], ur.shape[0]), gap.dtype) * scale)


def _hodlr_root(a, blocks, levels):
    trees = []
    for block in blocks:
        root = k.cholesky(block)
        trees.append(
            (
                guard(
                    root,
                    _hermitian_leaf(a, block),
                    verify(positive_definite, a, k.all(k.isfinite(root))),
                ),
            )
        )
    for level in levels:
        parents = []
        for (upper, lower), (left, right) in zip(level, _pairs(trees), strict=True):
            ul, vr = upper
            if int(ul.shape[1]):
                whitened_l = _root_action(left, ul, inverse=True, adjoint=False)
                whitened_r = _root_action(right, vr, inverse=True, adjoint=False)
                ql, rl = _thin_qr(whitened_l)
                qr, rr = _thin_qr(whitened_r)
                coupling = k.matmul(rl, _adjoint(rr))
                schur = _identity(qr.shape[1], vr) - k.matmul(_adjoint(coupling), coupling)
                core = k.cholesky(schur)
                finite = k.all(k.isfinite(whitened_l)) & k.all(k.isfinite(whitened_r))
            else:
                ql, qr = ul, vr
                coupling = core = k.zeros((0, 0), dtype=ul.dtype, like=ul)
                finite = k.all(k.isfinite(ul))
            statuses = [verify(positive_definite, a, finite & k.all(k.isfinite(core)))]
            if lower is not None:
                statuses.append(verify(hermitian, a, _hermitian_siblings(upper, lower)))
            parents.append((left, right, ql, qr, coupling, guard(core, *statuses)))
        trees = parents
    return HODLRFactor(trees[0])


@factorization(
    shapes.root,
    when=(hermitian, positive_definite),
    verifies=(hermitian, positive_definite),
    proof="Structax.Hierarchical.hodlr_cholesky",
    reference=_HODLR,
)
def hodlr_cholesky(a: HODLR) -> Operator:
    """Whiten each sibling pair and factor the interaction in its thin QR bases."""
    entries = _entries(working_dtype(a.dtype), False)
    blocks = tuple(map(entries, a.diagonal_blocks))
    levels = tuple(
        tuple(
            (tuple(map(entries, up)), None if down is None else tuple(map(entries, down)))
            for up, down in level
        )
        for level in a.off_diagonal
    )
    root = _hodlr_root(a, blocks, levels)
    if _conjugated_action(a):
        root = root.conj()
    return root @ root.H


@reduction(
    Apply,
    where=lambda a: isinstance(a.operand, HODLRFactor),
    proof="Structax.Hierarchical.hodlr_root_solve",
)
def solve_hodlr_root(a: Inverse, vector: Array) -> Array:
    """Invert each local triangular factor in reverse product order."""

    def action(factor, rhs, adjoint, dtype):
        return _root_action(factor.tree, rhs, inverse=True, adjoint=adjoint)

    factor = a.operand
    x = _cast(vector, working_dtype(factor.dtype, canonical_dtype(vector)))
    return _hierarchical_action(factor, x, action)


def _root_logabsdet(tree):
    if len(tree) == 1:
        return k.sum(k.log(k.real(k.diagonal(tree[0]))))
    left, right, _, _, _, core = tree
    return _root_logabsdet(left) + _root_logabsdet(right) + k.sum(k.log(k.real(k.diagonal(core))))


@reduction(SLogDet, proof="Structax.Hierarchical.hodlr_root_det")
def slogdet_hodlr_root(a: HODLRFactor) -> tuple[Array, Array]:
    """Only the triangular leaf and core factors contribute to the determinant."""
    magnitude = _root_logabsdet(a.tree)
    return k.ones((), dtype=a.dtype, like=magnitude), magnitude


@reduction(
    LogDet,
    when=(hermitian, positive_definite),
    proof="Structax.Hierarchical.hss_logdet",
    reference=_HODLR,
)
def logdet_hss(a: HSS) -> Array:
    """Factor the exact sibling bases to check positive definiteness for logdet."""
    blocks, u, v, b, r, w = _hss_data(a, False, working_dtype(a.dtype))
    shared = a.v_bases is None and a.w_transfers is None
    levels = []

    def parents(children, transfers):
        return tuple(
            _join((k.matmul(left, tl), k.matmul(right, tr)))
            for (left, right), (tl, tr) in zip(_pairs(children), transfers, strict=True)
        )

    for i, pairs in enumerate(b):
        levels.append(
            tuple(
                (
                    (k.matmul(ul, top), vr),
                    None if shared and stored[1] is None else (k.matmul(ur, bottom), vl),
                )
                for (top, bottom), stored, (ul, ur), (vl, vr) in zip(
                    pairs, a.b_generators[i], _pairs(u), _pairs(v), strict=True
                )
            )
        )
        if i < len(r):
            u = parents(u, r[i])
            v = u if shared else parents(v, w[i])
    return 2 * _root_logabsdet(_hodlr_root(a, blocks, levels).tree)


@dataclass(frozen=True)
class _ULVNode(Structured):
    # Q rotates the rows, Z rotates the columns. The first local coordinates
    # decouple from every active column after both rotations.
    q: Array
    z: Array
    pivot: Array
    column: Array
    eliminated_basis: Array
    children: tuple
    interactions: tuple
    transfers: tuple
    size: int = static()


@dataclass(frozen=True, repr=False, eq=False)
class HSSULV(Leaf):
    """The local rotations and elimination factors of an HSS matrix."""

    serializable: ClassVar[bool] = True

    original: HSS
    nodes: tuple
    interactions: tuple
    lu: Array
    pivots: Array
    phase: Array
    magnitude: Array

    @property
    def shape(self):
        return self.original.shape

    @property
    def dtype(self):
        return canonical_dtype(self.lu)

    def conj(self):
        """Conjugate the represented factor."""
        return _conj(self)

    def matvec(self, x):
        return self.in_orientation(self.original).matvec(x)

    def norm_bound(self):
        return self.original.norm_bound()


def _lu(matrix):
    size = matrix.shape[0]
    if not int(size):
        empty = k.arange(matrix, n=0)
        return matrix, empty, k.ones((), dtype=matrix.dtype, like=matrix), k.sum(k.real(matrix))
    lu, pivots = k.lu(matrix)
    values = k.diagonal(lu)
    absolute = k.abs(values)
    valid = k.all(k.isfinite(lu)) & resolved(values, k.max(k.abs(matrix)))
    real_log = k.sum(k.log(absolute))
    swaps = k.ne(pivots, k.arange(pivots, n=size))
    parity = k.prod(k.where(swaps, -1, 1))
    phase = parity * k.prod(values / k.where(absolute > 0, absolute, 1))
    status = check(valid)
    return guard(lu, status), pivots, guard(phase, status), guard(real_log, status)


def _unitary_phase(q):
    return _lu(q)[2]


def _complete_qr(a):
    """Complete a thin basis using the identity after its supplied columns."""
    return _thin_qr(_join((a, _identity(a.shape[0], a)), axis=1))


def _eliminate(matrix, u, v, children=(), interactions=(), transfers=()):
    n, rank = u.shape
    active = min(n, rank)
    count = n - active
    if int(count):
        q = _complete_qr(u)[0] if int(rank) else _identity(n, matrix)
        q = _join((q[:, active:], q[:, :active]), axis=1)
        rotated = k.matmul(_adjoint(q), matrix)
        z, triangular = _complete_qr(_adjoint(rotated[:count]))
        lower = _adjoint(triangular[:count, :count])
        lower_rows = k.matmul(rotated[count:], z)
        v = k.matmul(_adjoint(z), v)
        u = k.matmul(_adjoint(q[:, count:]), u)
        phase = _unitary_phase(q) * k.conj(_unitary_phase(z))
    else:
        q = z = _identity(n, matrix)
        lower = matrix[:0, :0]
        lower_rows = matrix
        phase = k.ones((), dtype=matrix.dtype, like=matrix)
    diag = k.diagonal(lower)
    absolute = k.abs(diag)
    valid = k.all(k.isfinite(lower))
    if int(count):
        valid = valid & resolved(diag, k.max(k.abs(rotated[:count])))
    status = check(valid)
    phase = guard(phase * k.prod(diag / k.where(absolute > 0, absolute, 1)), status)
    magnitude = guard(k.sum(k.log(absolute)), status)
    node = _ULVNode(
        q,
        z,
        guard(lower, status),
        lower_rows[:, :count],
        v[:count],
        children,
        interactions,
        transfers,
        sum(child.size for child in children) if children else n,
    )
    return node, lower_rows[:, count:], u, v[count:], phase, magnitude


def _merge(left, right, generators):
    lnode, dl, ul, vl, *_ = left
    rnode, dr, ur, vr, *_ = right
    up, down = generators
    couplers = k.matmul(ul, up), k.matmul(ur, down)
    first = _join((dl, k.matmul(couplers[0], _adjoint(vr))), axis=1)
    second = _join((k.matmul(couplers[1], _adjoint(vl)), dr), axis=1)
    return _join((first, second)), (lnode, rnode), couplers


@factorization(shapes.solvable, proof="Structax.Hierarchical.hss_ulv", reference=_ULV)
def hss_ulv(a: HSS) -> Operator:
    """Rotate away the external column basis, then eliminate the decoupled rows."""
    dtype = working_dtype(a.dtype)
    blocks, u, v, b, r, w = _hss_data(a, _adjointed(a), dtype)
    if _conjugated_action(a):
        blocks, u, v, b, r, w = _conjugate_data(blocks, u, v, b, r, w)
    if not b:
        matrix, nodes, interactions = blocks[0], (), ()
        local_phases, local_logs = [], []
    else:
        level = tuple(
            _eliminate(d, left, right) for d, left, right in zip(blocks, u, v, strict=True)
        )
        local_phases = [entry[-2] for entry in level]
        local_logs = [entry[-1] for entry in level]
        for generators, rt, wt in zip(b[:-1], r, w, strict=True):
            parents = []
            for (left, right), pair, (rl, rr), (wl, wr) in zip(
                _pairs(level), generators, rt, wt, strict=True
            ):
                d, children, couplers = _merge(left, right, pair)
                u = _join((k.matmul(left[2], rl), k.matmul(right[2], rr)))
                v = _join((k.matmul(left[3], wl), k.matmul(right[3], wr)))
                parent = _eliminate(d, u, v, children, couplers, (wl, wr))
                parents.append(parent)
                local_phases.append(parent[-2])
                local_logs.append(parent[-1])
            level = tuple(parents)
        if sum(entry[1].shape[0] for entry in level) == a.shape[0]:
            raise Unsupported("the HSS ranks leave a full-size root; allow a dense factorization")
        matrix, nodes, interactions = _merge(*level, b[-1][0])
    lu, pivots, phase, magnitude = _lu(matrix)
    if local_phases:
        phase = phase * k.prod(_join(x[None] for x in local_phases))
        magnitude = magnitude + k.sum(_join(x[None] for x in local_logs))
    return HSSULV(a, nodes, interactions, lu, pivots, phase, magnitude)


def _conjugate_data(blocks, u, v, b, r, w):
    def levels(items):
        return tuple(tuple(tuple(map(k.conj, pair)) for pair in level) for level in items)

    return (
        tuple(map(k.conj, blocks)),
        tuple(map(k.conj, u)),
        tuple(map(k.conj, v)),
        (levels(b)),
        levels(r),
        levels(w),
    )


def _solve_lu(lu, pivots, rhs, adjoint):
    if not int(lu.shape[0]):
        return rhs
    p = k.pivots_to_permutation(pivots)
    if adjoint:
        y = k.solve_triangular(lu, rhs, lower=False, orientation="adjoint")
        x = k.solve_triangular(lu, y, lower=True, unit=True, orientation="adjoint")
        return k.gather(x, k.inverse_permutation(p))
    y = k.solve_triangular(lu, k.gather(rhs, p), lower=True, unit=True)
    return k.solve_triangular(lu, y, lower=False)


def _local_solve(pivot, rhs, adjoint=False):
    if not int(pivot.shape[0]):
        return rhs
    return k.solve_triangular(pivot, rhs, lower=True, orientation="adjoint" if adjoint else "plain")


def _active_size(node):
    return node.column.shape[0]


def _merge_rhs(interactions, left, right):
    up, down = interactions
    return _join((left[0] - k.matmul(up, right[1]), right[0] - k.matmul(down, left[1])))


def _ulv_up(node, rhs):
    """Eliminate local coordinates and send their source and reduced RHS upward."""
    if node.children:
        near, far = k.split(rhs, sizes=tuple(child.size for child in node.children))
        left, right = (
            _ulv_up(child, b) for child, b in zip(node.children, (near, far), strict=True)
        )
        rhs = _merge_rhs(node.interactions, left, right)
        states = (left[2], right[2])
    else:
        states = ()
    count = node.pivot.shape[0]
    rotated = k.matmul(_adjoint(node.q), rhs)
    local = _local_solve(node.pivot, rotated[:count])
    active = rotated[count:] - k.matmul(node.column, local)
    source = k.matmul(_adjoint(node.eliminated_basis), local)
    if node.children:
        wl, wr = node.transfers
        source = source + k.matmul(_adjoint(wl), left[1]) + k.matmul(_adjoint(wr), right[1])
    return active, source, (local, states)


def _ulv_down(node, state, active):
    """Recover the original coordinates from the root solution and local coordinates."""
    local, states = state
    x = k.matmul(node.z, _join((local, active)))
    if not node.children:
        return x
    parts = k.split(x, sizes=tuple(map(_active_size, node.children)))
    return _join(_ulv_down(n, s, p) for n, s, p in zip(node.children, states, parts, strict=True))


def _ulv_down_adjoint(node, rhs):
    if node.children:
        parts = k.split(rhs, sizes=tuple(child.size for child in node.children))
        left, right = (_ulv_down_adjoint(n, p) for n, p in zip(node.children, parts, strict=True))
        rhs = _join((left[0], right[0]))
        states = (left[1], right[1])
    else:
        states = ()
    result = k.matmul(_adjoint(node.z), rhs)
    count = node.pivot.shape[0]
    return result[count:], (result[:count], states)


def _split_adjoint(nodes, interactions, rhs):
    left, right = k.split(rhs, sizes=tuple(map(_active_size, nodes)))
    up, down = interactions
    return (left, right), (-k.matmul(_adjoint(down), right), -k.matmul(_adjoint(up), left))


def _ulv_up_adjoint(node, active, source, state):
    local, states = state
    local = (
        local - k.matmul(_adjoint(node.column), active) + k.matmul(node.eliminated_basis, source)
    )
    rhs = k.matmul(node.q, _join((_local_solve(node.pivot, local, adjoint=True), active)))
    if not node.children:
        return rhs
    children, local_sources = _split_adjoint(node.children, node.interactions, rhs)
    sources = tuple(
        s + k.matmul(w, source) for s, w in zip(local_sources, node.transfers, strict=True)
    )
    return _join(
        _ulv_up_adjoint(n, x, g, s)
        for n, x, g, s in zip(node.children, children, sources, states, strict=True)
    )


def _ulv_solve(a, rhs, adjoint, dtype):
    if not a.nodes:
        return _solve_lu(a.lu, a.pivots, rhs, adjoint)
    near, far = k.split(rhs, sizes=tuple(node.size for node in a.nodes))
    if adjoint:
        xl, sl = _ulv_down_adjoint(a.nodes[0], near)
        xr, sr = _ulv_down_adjoint(a.nodes[1], far)
        root = _solve_lu(a.lu, a.pivots, _join((xl, xr)), adjoint=True)
        active, sources = _split_adjoint(a.nodes, a.interactions, root)
        return _join(
            _ulv_up_adjoint(n, x, g, s)
            for n, x, g, s in zip(a.nodes, active, sources, (sl, sr), strict=True)
        )
    left, right = _ulv_up(a.nodes[0], near), _ulv_up(a.nodes[1], far)
    root = _solve_lu(a.lu, a.pivots, _merge_rhs(a.interactions, left, right), adjoint=False)
    parts = k.split(root, sizes=tuple(map(_active_size, a.nodes)))
    return _join(
        _ulv_down(n, s, p) for n, s, p in zip(a.nodes, (left[2], right[2]), parts, strict=True)
    )


@reduction(
    Apply,
    where=lambda a: isinstance(a.operand, HSSULV),
    proof="Structax.Hierarchical.hss_ulv_solve",
)
def solve_hss_ulv(a: Inverse, vector: Array) -> Array:
    """Sweep the local eliminations up to the root and recover the solution."""
    factor = a.operand
    x = _cast(vector, working_dtype(factor.dtype, canonical_dtype(vector)))
    return _hierarchical_action(factor, x, _ulv_solve)


@reduction(SLogDet, proof="Structax.Hierarchical.hss_ulv_det")
def slogdet_hss_ulv(a: HSSULV) -> tuple[Array, Array]:
    """Multiply pivot and unitary phases, and add local log-magnitudes."""
    phase = k.conj(a.phase) if a.orientation in ("adjoint", "conjugate") else a.phase
    return phase, a.magnitude


def _diagonal_sum(a, kind):
    return sum(isinstance(t, kind) for t in a.terms) == 1 and all(
        isinstance(t, (kind, Diagonal, Identity)) for t in a.terms
    )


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
            else term.oriented(term.values)
        )
        shift = shift + w * _cast(values, a.dtype)
    if conjugated:
        shift = k.conj(shift)
    updated, start = [], 0
    for block in blocks:
        n = block.shape[0]
        unit = k.one_hot(k.arange(block, n=n), n=n, dtype=a.dtype)
        entries = _cast(block, a.dtype)
        if not literal_one(weight):
            entries = entries * weight
        updated.append(entries + shift[start : start + n, None] * unit)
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
    shapes.leaf,
    where=lambda a: _diagonal_sum(a, HODLR),
    proof="Structax.Hierarchical.absorb_diagonal",
)
def sum_hodlr_diagonal(a: Sum) -> Operator:
    """Absorb a weighted diagonal shift into the diagonal leaves of a HODLR matrix."""
    return _shifted_hierarchy(a, HODLR)


@factorization(
    shapes.leaf,
    where=lambda a: _diagonal_sum(a, HSS),
    proof="Structax.Hierarchical.absorb_diagonal",
)
def sum_hss_diagonal(a: Sum) -> Operator:
    """Absorb a weighted diagonal shift into the diagonal leaves of an HSS matrix."""
    return _shifted_hierarchy(a, HSS)


@factorization(
    (shapes.solvable, shapes.root, shapes.congruence),
    where=lambda a: _diagonal_sum(a, HODLR) or _diagonal_sum(a, HSS),
    forms=lambda a, *, shape: (shapes.Request(shapes.Request(a, shapes.leaf), shape),),
    proof="Structax.Structured.through_combined_leaf",
)
def shifted_hierarchy_form(a: Sum, forms: Any) -> Operator:
    """A hierarchy with an absorbed diagonal shift inherits the hierarchy's exact forms."""
    return forms[0]


def _shifted_hierarchy_request(a):
    subject = a.operand if isinstance(a, Inverse) else a
    if isinstance(subject, Sum) and (_diagonal_sum(subject, HODLR) or _diagonal_sum(subject, HSS)):
        return (shapes.Request(subject, shapes.leaf),)
    return ()


@reduction(
    Query,
    forms=_shifted_hierarchy_request,
    where=lambda q: bool(_shifted_hierarchy_request(q.operator)),
    proof="Structax.Closure.through_a_form",
)
def through_shifted_hierarchy(query: Query, forms: Any) -> Any:
    """Evaluate a query on the hierarchy after absorbing its diagonal shift."""
    form = inv(forms[0]) if isinstance(query.operator, Inverse) else forms[0]
    return ask(replace(query, operator=form))


rules = (
    through_shifted_hierarchy,
    sum_hodlr_diagonal,
    sum_hss_diagonal,
    shifted_hierarchy_form,
    diagonal_hierarchical,
    trace_hierarchical,
    hodlr_cholesky,
    solve_hodlr_root,
    slogdet_hodlr_root,
    logdet_hss,
    hss_ulv,
    solve_hss_ulv,
    slogdet_hss_ulv,
)
register_kinds(_ULVNode)
