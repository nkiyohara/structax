"""Exact binary hierarchical operators, constructors and matrix actions."""

from dataclasses import dataclass
from itertools import chain
from typing import ClassVar

from ... import kernels as k
from ...backends import canonical_dtype, query_key, register_kinds, working_dtype
from ...fields import PyTreeNode, static
from ...kernels import streams
from ...operators import Array, Leaf
from ...operators.capabilities import is_directly_solvable
from ...operators.helpers import array_input, promote_dtypes, static_size
from ...properties import Property, assume, hermitian, implied, validate_builder


def _join(items, axis=0):
    items = tuple(items)
    return items[0] if len(items) == 1 else k.concatenate(items, axis=axis)


def _pairs(items):
    return zip(items[: len(items) - len(items) % 2 : 2], items[1::2], strict=True)


def _carry(items):
    return tuple(items[-1:]) if len(items) % 2 else ()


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
    if count < 1:
        raise ValueError("the binary tree needs at least one diagonal block")
    if any(len(d.shape) != 2 or d.shape[0] != d.shape[1] or not int(d.shape[0]) for d in diagonals):
        raise ValueError("diagonal blocks must be nonempty square matrices")
    counts = []
    while count > 1:
        counts.append(count // 2)
        count = (count + 1) // 2
    if tuple(map(len, levels)) != tuple(counts):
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

    _serializable: ClassVar[bool] = True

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
            sizes = tuple(left + right for left, right in _pairs(sizes)) + _carry(sizes)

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
    """A hierarchically off-diagonal low-rank (HODLR) matrix.

    For leaves of bounded size and off-diagonal rank r, a positive definite HODLR
    matrix is solved and its log determinant found by a hierarchical Cholesky
    factorization in O(n r² log² n), never the n³ of a dense one. Any other HODLR
    matrix is eliminated at the same order by a two-sided Woodbury recursion. It
    requires every diagonal leaf and every sibling core to be invertible, and
    reports `UNRESOLVED` otherwise. When `Limits.max_dense_entries` allows the whole
    matrix to be formed, a pivoted dense LU is used, which needs neither. That route
    does not estimate conditioning, so only an exactly singular pivot is certain to fail.

    The diagonal leaves come first, then the levels in leaf-to-root order. Each
    sibling entry is a pair U_left, V_right for the upper block U_left V_rightᴴ.
    Supply a pair of pairs to store both blocks. An omitted lower block is the
    adjoint of the upper block. At each level adjacent nodes merge; an unmatched
    final node carries unchanged to the next level. Leaf counts and leaf sizes need
    not be powers of two.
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

    _serializable: ClassVar[bool] = True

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
    return tuple(result) + _carry(ranks)


def hss(
    diagonals,
    u_bases,
    *properties: Property,
    v_bases=None,
    b_generators=(),
    r_transfers=(),
    w_transfers=None,
) -> HSS:
    """Build an HSS matrix with U_left B_left_right V_rightᴴ between siblings.

    Levels run from leaf parents to the root. Give one generator per sibling
    pair to mirror its adjoint, or an upper and lower pair. Transfers at each
    internal node except the root are left and right matrices that map parent
    basis coefficients into the children. Omitted row bases and transfers
    share their column counterparts. An unmatched final node carries to the
    next level without a generator or transfer, allowing arbitrary leaf counts.
    """

    validate_builder(
        properties,
        diagonals=diagonals,
        u_bases=u_bases,
        v_bases=v_bases,
        b_generators=b_generators,
        r_transfers=r_transfers,
        w_transfers=w_transfers,
    )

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
        y = _batch(sibling, rows) + _carry(y)
        if len(y) > 1:
            x = tuple(_join(pair) for pair in _pairs(x)) + _carry(x)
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
        sources.append(_batch(outgoing, rows) + _carry(sources[-1]))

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
                for transfer, state, children in zip(
                    r[i], incoming[: len(output)], output, strict=True
                )
            )
            output = _batch(propagate, rows)
        tail = ()
        if len(sources[i]) % 2:
            tail = (incoming[-1],)
        incoming = tuple(chain.from_iterable(output)) + tail

    def leaf(block, basis, rhs, response):
        return k.matmul(block, rhs) + k.matmul(basis, response)

    return _join(_batch(leaf, tuple(zip(blocks, u, x, incoming, strict=True))))


@dataclass(frozen=True, repr=False, eq=False)
class HODLRFactor(Leaf):
    """A block-diagonal leaf Cholesky factor followed by low-rank updates."""

    _serializable: ClassVar[bool] = True

    tree: tuple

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


@dataclass(frozen=True, repr=False, eq=False)
class HODLRWoodbury(Leaf):
    """A two-sided Woodbury elimination of a HODLR matrix, from the leaves to the root.

    A leaf of ``tree`` is a pivoted LU. A parent holds its two children, the column
    bases solved against them, the row bases as stored and the LU of the small core
    that couples the sibling blocks. ``phase`` and ``magnitude`` give the determinant
    together with its own checks.
    """

    _serializable: ClassVar[bool] = True

    original: HODLR
    tree: tuple
    phase: Array
    magnitude: Array

    @property
    def shape(self):
        return self.original.shape

    @property
    def dtype(self):
        return canonical_dtype(self.tree[-2])

    def matvec(self, x):
        return self.in_orientation(self.original).matvec(x)

    def norm_bound(self):
        return self.original.norm_bound()


@dataclass(frozen=True)
class _ULVNode(PyTreeNode):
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
    """An HSS elimination factor, including optional nested inverse interfaces."""

    _serializable: ClassVar[bool] = True

    original: HSS
    nodes: tuple
    interactions: tuple
    lu: Array
    pivots: Array
    phase: Array
    magnitude: Array
    inverse_tree: tuple = ()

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


@dataclass(frozen=True)
class _SymmetricNode(PyTreeNode):
    q: Array
    pivot: Array
    cross: Array
    children: tuple
    size: int = static()

    @property
    def active(self):
        return self.cross.shape[0]


def _symmetric_up(node, rhs, inverse):
    """Physical coordinates to eliminated coordinates and the active interface."""
    states = ()
    if node.children:
        parts = k.split(rhs, sizes=tuple(child.size for child in node.children))
        results = tuple(
            _symmetric_up(c, p, inverse) for c, p in zip(node.children, parts, strict=True)
        )
        rhs = _join(result[0] for result in results)
        states = tuple(result[1] for result in results)
    rotated = k.matmul(_adjoint(node.q), rhs)
    count = node.pivot.shape[0]
    local, active = rotated[:count], rotated[count:]
    if inverse:
        local = k.solve_triangular(node.pivot, local, lower=True) if int(count) else local
        active = active - k.matmul(node.cross, local)
    else:
        local = k.matmul(_adjoint(node.pivot), local) + k.matmul(_adjoint(node.cross), active)
    return active, (local, states)


def _symmetric_down(node, state, active, inverse):
    local, states = state
    if inverse:
        local = local - k.matmul(_adjoint(node.cross), active)
        if int(node.pivot.shape[0]):
            local = k.solve_triangular(node.pivot, local, lower=True, orientation="adjoint")
    else:
        active = active + k.matmul(node.cross, local)
        local = k.matmul(node.pivot, local)
    x = k.matmul(node.q, _join((local, active)))
    if not node.children:
        return x
    parts = k.split(x, sizes=tuple(child.active for child in node.children))
    return _join(
        _symmetric_down(c, s, p, inverse)
        for c, s, p in zip(node.children, states, parts, strict=True)
    )


def _pack_state(state):
    local, children = state
    return _join((*(_pack_state(child) for child in children), local))


def _unpack_state(node, rhs):
    sizes = tuple(child.size - child.active for child in node.children)
    parts = k.split(rhs, sizes=(*sizes, node.pivot.shape[0]))
    return parts[-1], tuple(
        _unpack_state(c, p) for c, p in zip(node.children, parts[:-1], strict=True)
    )


def _symmetric_root_action(a, rhs, adjoint, dtype, inverse=False):
    node, root = a.node, a.root
    # The root uses postorder coordinates: every eliminated coordinate, then
    # the surviving root coordinates. No global permutation is materialized.
    if adjoint != inverse:
        active, state = _symmetric_up(node, rhs, inverse)
        active = (
            k.solve_triangular(root, active, lower=True)
            if inverse
            else k.matmul(_adjoint(root), active)
        )
        return _join((_pack_state(state), active))
    local, active = k.split(rhs, sizes=(node.size - node.active, node.active))
    active = (
        k.solve_triangular(root, active, lower=True, orientation="adjoint")
        if inverse
        else k.matmul(root, active)
    )
    return _symmetric_down(node, _unpack_state(node, local), active, inverse)


@dataclass(frozen=True, repr=False, eq=False)
class HSSRoot(Leaf):
    """A symmetric HSS elimination root in postorder noise coordinates."""

    _serializable: ClassVar[bool] = True
    node: _SymmetricNode
    root: Array
    phase: Array

    @property
    def shape(self):
        return (self.node.size,) * 2

    @property
    def dtype(self):
        return canonical_dtype(self.root)

    def matvec(self, x):
        return _hierarchical_action(self, x, _symmetric_root_action)

    def norm_bound(self):
        def bound(node):
            local = k.maximum(1, _matrix_bound(node.pivot)) + _matrix_bound(node.cross)
            if node.children:
                local = local * _maximum(bound(child) for child in node.children)
            return local

        return bound(self.node) * k.maximum(1, _matrix_bound(self.root))


@is_directly_solvable.register
def _hierarchical_factor_solve(op: HODLRFactor | HODLRWoodbury | HSSULV | HSSRoot) -> bool:
    return True


register_kinds(_SymmetricNode)


def _compression_setup(op, splits, rank, oversampling):
    sizes = tuple(static_size(size, "leaf size") for size in splits)
    if op.shape[0] != op.shape[1] or sum(sizes) != op.shape[0] or not sizes or min(sizes) < 1:
        raise ValueError("splits must be positive leaf sizes summing to the square operator size")
    static_size(rank, "rank")
    static_size(oversampling, "oversampling")
    spans, start = [], 0
    for size in sizes:
        spans.append((start, start + size))
        start += size
    return tuple(spans)


def _embed(x, span, n):
    start, stop = span
    return _join(
        (
            k.zeros((start, x.shape[1]), dtype=x.dtype, like=x),
            x,
            k.zeros((n - stop, x.shape[1]), dtype=x.dtype, like=x),
        )
    )


def _compression_block(op, rows, columns, like):
    size = columns[1] - columns[0]
    probe = _identity(size, like)
    return op.matvec(_embed(probe, columns, op.shape[0]))[rows[0] : rows[1]]


def _range_basis(sample, rank):
    if not rank or not min(sample.shape):
        return sample[:, :0]
    u, _, _ = k.svd(sample)
    return u[:, : min(rank, sample.shape[0], sample.shape[1])]


def hodlr_compress(a, rank, *, splits, key, oversampling=8):
    """Explicit randomized HODLR approximation using operator and adjoint actions.

    ``splits`` contains positive leaf sizes (their sum is the operator order).
    At each level adjacent nodes merge and an unmatched final node carries to
    the next level. Each off-diagonal block uses a two-sided randomized range
    finder of width ``rank + oversampling``. Diagonal leaves are exact. This
    opt-in approximation does not transfer promises from the input operator.
    The key, partition, rank and oversampling determine all random probes.
    """
    spans = _compression_setup(a, splits, rank, oversampling)
    key = k.fold_in(query_key(key, a), tag=streams.HODLR)
    keys = iter(k.split_key(key, count=max(1, 2 * (len(spans) - 1) + 1)))
    like = k.normal(next(keys), shape=(1, 1), dtype=a.dtype)
    blocks = tuple(_compression_block(a, span, span, like) for span in spans)

    def compress(rows, columns):
        width = min(rank + oversampling, columns[1] - columns[0])
        omega = k.normal(next(keys), shape=(columns[1] - columns[0], width), dtype=a.dtype)
        sample = a.matvec(_embed(omega, columns, a.shape[0]))[rows[0] : rows[1]]
        q = k.qr(sample)[0] if width else sample
        projected = a.H.matvec(_embed(q, rows, a.shape[0]))[columns[0] : columns[1]]
        u, values, vh = k.svd(_adjoint(projected))
        keep = min(rank, values.shape[0])
        return k.matmul(q, u[:, :keep]) * values[:keep], _adjoint(vh[:keep])

    levels = []
    while len(spans) > 1:
        levels.append(
            tuple((compress(left, right), compress(right, left)) for left, right in _pairs(spans))
        )
        spans = tuple((left[0], right[1]) for left, right in _pairs(spans)) + _carry(spans)
    return hodlr(blocks, levels)


def hss_compress(a, rank, *, splits, key, oversampling=8):
    """Explicit randomized nested-basis approximation from matrix-free actions.

    ``splits`` is a sequence of leaf sizes. Outside each node, independent
    Gaussian probes sample its block row and block column. Internal ranges
    are projected onto their children's bases before truncation, giving exact
    nesting in the returned approximation. Stored sibling generators are
    Galerkin projections and diagonal leaves are exact. No input promise is
    inherited; callers may explicitly assert properties of the approximation.
    A declared Hermitian input uses shared row and column bases and adjoint
    sibling couplings.
    """
    spans = _compression_setup(a, splits, rank, oversampling)
    key = k.fold_in(query_key(key, a), tag=streams.HSS)
    keys = iter(k.split_key(key, count=4 * len(spans) + 1))
    like = k.normal(next(keys), shape=(1, 1), dtype=a.dtype)
    blocks = tuple(_compression_block(a, span, span, like) for span in spans)
    n = a.shape[0]

    def sample(operator, span):
        width = min(rank + oversampling, n - (span[1] - span[0]))
        omega = k.normal(next(keys), shape=(n, width), dtype=a.dtype)
        start, stop = span
        omega = _join(
            (
                omega[:start],
                k.zeros((stop - start, width), dtype=a.dtype, like=omega),
                omega[stop:],
            )
        )
        return operator.matvec(omega)[start:stop]

    shared = hermitian in implied(a.properties)
    u = tuple(_range_basis(sample(a, span), rank) for span in spans)
    v = u if shared else tuple(_range_basis(sample(a.H, span), rank) for span in spans)
    leaves_u, leaves_v = u, v
    generators, column_transfers, row_transfers = [], [], []
    while len(spans) > 1:
        level, rt, wt, next_u, next_v = [], [], [], [], []
        for (left, right), (ul, ur), (vl, vr) in zip(
            _pairs(spans), _pairs(u), _pairs(v), strict=True
        ):
            upper = k.matmul(_adjoint(ul), a.matvec(_embed(vr, right, n))[left[0] : left[1]])
            lower = (
                None
                if shared
                else k.matmul(_adjoint(ur), a.matvec(_embed(vl, left, n))[right[0] : right[1]])
            )
            level.append((upper, lower))
            if len(spans) > 2:
                parent = (left[0], right[1])
                size = left[1] - left[0]
                tasks = ((a, (ul, ur), rt, next_u),)
                if not shared:
                    tasks += ((a.H, (vl, vr), wt, next_v),)
                for operator, bases, transfers, expanded in tasks:
                    y = sample(operator, parent)
                    lbase, rbase = bases
                    projected = _join(
                        (k.matmul(_adjoint(lbase), y[:size]), k.matmul(_adjoint(rbase), y[size:]))
                    )
                    basis = _range_basis(projected, rank)
                    tl, tr = basis[: lbase.shape[1]], basis[lbase.shape[1] :]
                    transfers.append((tl, tr))
                    expanded.append(_join((k.matmul(lbase, tl), k.matmul(rbase, tr))))
        if shared:
            wt, next_v = rt, next_u
        generators.append(tuple(level))
        if len(spans) > 2:
            column_transfers.append(tuple(rt))
            row_transfers.append(tuple(wt))
        spans = tuple((left[0], right[1]) for left, right in _pairs(spans)) + _carry(spans)
        u, v = tuple(next_u) + _carry(u), tuple(next_v) + _carry(v)
    return hss(
        blocks,
        leaves_u,
        v_bases=None if shared else leaves_v,
        b_generators=generators,
        r_transfers=column_transfers,
        w_transfers=None if shared else row_transfers,
    )


@dataclass(frozen=True)
class _InverseNode(PyTreeNode):
    children: tuple
    lu: Array
    pivots: Array
    u: Array
    v: Array
    left: Array
    right: Array
    gram: Array
    correction: Array
    column_transfer: Array
    row_transfer: Array
    size: int = static()


register_kinds(_InverseNode)


# Version-one checkpoint components, independent of implementation class discovery.
CHECKPOINT_RECORDS = (_ULVNode, _SymmetricNode, _InverseNode)
