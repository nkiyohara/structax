"""Exact binary hierarchical operators, constructors and matrix actions."""

from dataclasses import dataclass
from itertools import chain
from typing import ClassVar

from ... import kernels as k
from ...backends import canonical_dtype, register_kinds, working_dtype
from ...fields import Structured, static
from ...operators import Array, Leaf
from ...operators.helpers import array_input, promote_dtypes
from ...properties import Property, assume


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
    return promote_dtypes(*(canonical_dtype(x) for x in arrays))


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
    return tuple(array_input(matrix, 2) for matrix in pair)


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

    blocks = tuple(array_input(d, 2) for d in diagonal_blocks)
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
            return array_input(upper, 2), array_input(lower, 2) if lower is not None else None
        return array_input(node, 2), None

    def matrices(items):
        return tuple(array_input(x, 2) for x in items)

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
        dtype = promote_dtypes(a.dtype, canonical_dtype(rhs))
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


@dataclass(frozen=True, repr=False, eq=False)
class HODLRFactor(Leaf):
    """A block-diagonal leaf Cholesky factor followed by low-rank updates."""

    serializable: ClassVar[bool] = True

    tree: tuple

    directly_solvable: ClassVar[bool] = True

    @property
    def shape(self):
        return (_root_size(self.tree),) * 2

    @property
    def dtype(self):
        return canonical_dtype(self.tree[-1])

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


def _root_action(tree, b, *, adjoint):
    if len(tree) == 1:
        (leaf,) = tree
        return k.matmul(_adjoint(leaf) if adjoint else leaf, b)
    left, right, ql, qr, coupling, core = tree

    def children(b):
        near, far = k.split(b, sizes=(ql.shape[0], qr.shape[0]))
        return _join(
            (_root_action(left, near, adjoint=adjoint), _root_action(right, far, adjoint=adjoint))
        )

    def update(b):
        if not int(core.shape[0]):
            return b + k.sum(core)
        bl, br = k.split(b, sizes=(ql.shape[0], qr.shape[0]))
        cr = k.matmul(_adjoint(qr), br)
        if adjoint:
            transformed = k.matmul(_adjoint(core), cr)
            cl = k.matmul(coupling, cr)
            bl = bl + k.matmul(ql, cl)
        else:
            cl = k.matmul(_adjoint(coupling), k.matmul(_adjoint(ql), bl))
            transformed = k.matmul(core, cr) + cl
        return _join((bl, br + k.matmul(qr, transformed - cr)))

    return update(children(b)) if adjoint else children(update(b))


def _hodlr_factor_apply(a, rhs, adjoint, dtype):
    return _root_action(a.tree, rhs, adjoint=adjoint)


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

    directly_solvable: ClassVar[bool] = True

    @property
    def shape(self):
        return self.original.shape

    @property
    def dtype(self):
        return canonical_dtype(self.lu)

    def matvec(self, x):
        return self.in_orientation(self.original).matvec(x)

    def norm_bound(self):
        return self.original.norm_bound()


register_kinds(_ULVNode)
