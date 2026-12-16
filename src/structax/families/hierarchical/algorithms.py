"""Structured hierarchical factorization, solve and determinant routines."""

from ... import kernels as k
from ...backends import array_dtype, canonical_dtype, working_dtype
from ...calculus.regularity import certify_inverse
from ...checks import pivot_tolerance, resolved, structure_tolerance
from ...errors import Unsupported
from ...ir import guard, require, verify_promise
from ...ir.trace import current
from ...kernels.declare import composite_kernel, inexact
from ...kernels.library import Kernels
from ...operators import Array, Inverse, Operator
from ...properties import hermitian, positive_definite
from .operators import (
    HODLR,
    HSS,
    HSSULV,
    HODLRFactor,
    HODLRWoodbury,
    _adjoint,
    _adjointed,
    _carry,
    _cast,
    _conjugated_action,
    _entries,
    _hierarchical_action,
    _hss_data,
    _identity,
    _join,
    _pairs,
    _ULVNode,
)


def _root_solve(tree, b, *, adjoint):
    orientation = "adjoint" if adjoint else "plain"
    if len(tree) == 1:
        (leaf,) = tree
        return k.solve_triangular(leaf, b, lower=True, orientation=orientation)
    left, right, ql, qr, coupling, core = tree

    def children(b):
        near, far = k.split(b, sizes=(ql.shape[0], qr.shape[0]))
        return _join(
            (_root_solve(left, near, adjoint=adjoint), _root_solve(right, far, adjoint=adjoint))
        )

    def update(b):
        if not int(core.shape[0]):
            return b + k.sum(core)
        bl, br = k.split(b, sizes=(ql.shape[0], qr.shape[0]))
        cr = k.matmul(_adjoint(qr), br)
        if adjoint:
            transformed = k.solve_triangular(core, cr, lower=True, orientation=orientation)
            cl = -k.matmul(coupling, transformed)
            bl = bl + k.matmul(ql, cl)
        else:
            cl = k.matmul(_adjoint(coupling), k.matmul(_adjoint(ql), bl))
            transformed = k.solve_triangular(core, cr - cl, lower=True)
        return _join((bl, br + k.matmul(qr, transformed - cr)))

    return update(children(b)) if not adjoint else children(update(b))


def _thin_qr(x):
    return k.qr(k.where(k.all(k.isfinite(x)), x, 0))


def _hermitian_leaf(a, d):
    return verify_promise(hermitian, a, k.all(k.eq(d, _adjoint(d))))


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
    return finite & (gap <= structure_tolerance(max(ul.shape[0], ur.shape[0]), gap.dtype) * scale)


def _hodlr_root(a, blocks, levels):
    trees = []
    for block in blocks:
        root = k.cholesky(block)
        trees.append(
            (
                guard(
                    root,
                    _hermitian_leaf(a, block),
                    verify_promise(positive_definite, a, k.all(k.isfinite(root))),
                ),
            )
        )
    for level in levels:
        parents = []
        for (upper, lower), (left, right) in zip(level, _pairs(trees), strict=True):
            ul, vr = upper
            if int(ul.shape[1]):
                whitened_l = _root_solve(left, ul, adjoint=False)
                whitened_r = _root_solve(right, vr, adjoint=False)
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
            statuses = [verify_promise(positive_definite, a, finite & k.all(k.isfinite(core)))]
            if lower is not None:
                statuses.append(verify_promise(hermitian, a, _hermitian_siblings(upper, lower)))
            parents.append((left, right, ql, qr, coupling, guard(core, *statuses)))
        trees = parents + list(_carry(trees))
    return HODLRFactor(trees[0])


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


def solve_hodlr_sqrt_factor(a: Inverse, vector: Array) -> Array:
    """Invert each local triangular factor in reverse product order."""

    def action(factor, rhs, adjoint, dtype):
        return _root_solve(factor.tree, rhs, adjoint=adjoint)

    factor = a.operand
    x = _cast(vector, working_dtype(factor.dtype, canonical_dtype(vector)))
    return _hierarchical_action(factor, x, action)


def _root_logabsdet(tree):
    if len(tree) == 1:
        return k.sum(k.log(k.real(k.diagonal(tree[0]))))
    left, right, _, _, _, core = tree
    return _root_logabsdet(left) + _root_logabsdet(right) + k.sum(k.log(k.real(k.diagonal(core))))


def slogdet_hodlr_sqrt_factor(a: HODLRFactor) -> tuple[Array, Array]:
    """Only the triangular leaf and core factors contribute to the determinant."""
    magnitude = _root_logabsdet(a.tree)
    return k.ones((), dtype=a.dtype, like=magnitude), magnitude


def logdet_hss(a: HSS) -> Array:
    """Factor the exact sibling bases to check positive definiteness for logdet."""
    blocks, u, v, b, r, w = _hss_data(a, False, working_dtype(a.dtype))
    shared = a.v_bases is None and a.w_transfers is None
    levels = []

    def parents(children, transfers):
        return tuple(
            _join((k.matmul(left, tl), k.matmul(right, tr)))
            for (left, right), (tl, tr) in zip(_pairs(children), transfers, strict=True)
        ) + _carry(children)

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


def _lu(matrix):
    """A pivoted LU with its determinant, certified as in `_certified_lu`."""
    return _certified_lu(matrix)[:4]


def _certified_lu(matrix):
    """A pivoted LU, its determinant and the certificate of its inverse. Every pivot must
    also stand clear of the rounding in the entries.

    A determinant has no residual to reveal a loss of digits, so its pivots must also keep
    half of them on average. The bound adds one rounding term per pivot, and a limit that
    ignored the order would refuse large, well conditioned blocks in single precision."""
    size = matrix.shape[0]
    if not int(size):
        empty = k.arange(matrix, n=0)
        one = k.ones((), dtype=matrix.dtype, like=matrix)
        return matrix, empty, one, k.sum(k.real(matrix)), certify_inverse(matrix, matrix)
    lu, pivots = k.lu(matrix)
    certificate = certify_inverse(matrix, _solve_lu(lu, pivots, _identity(size, matrix), False))
    resolves = k.all(k.isfinite(lu)) & resolved(k.diagonal(lu), k.max(k.abs(matrix)))
    status = require(resolves & certificate.valid)
    phase, real_log = _pivot_determinant(lu, pivots)
    digits = pivot_tolerance(int(size), real_log.dtype) ** 0.5
    checks = status, require(certificate.trace <= int(size) * digits)
    return guard(lu, status), pivots, guard(phase, *checks), guard(real_log, *checks), certificate


def _pivot_determinant(lu, pivots):
    values = k.diagonal(lu)
    absolute = k.abs(values)
    swaps = k.ne(pivots, k.arange(pivots, n=lu.shape[0]))
    parity = k.prod(k.where(swaps, -1, 1))
    phase = parity * k.prod(values / k.where(absolute > 0, absolute, 1))
    return phase, k.sum(k.log(absolute))


def _unitary_phase(q):
    return _pivot_determinant(*k.lu(q))[0]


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
    status = require(valid)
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
            level = tuple(parents) + _carry(level)
        if sum(entry[1].shape[0] for entry in level) == a.shape[0]:
            raise Unsupported("the HSS ranks leave a full-size root; allow a dense factorization")
        matrix, nodes, interactions = _merge(*level, b[-1][0])
    lu, pivots, phase, magnitude = _lu(matrix)
    if local_phases:
        phase = phase * k.prod(_join(x[None] for x in local_phases))
        magnitude = magnitude + k.sum(_join(x[None] for x in local_logs))
    return HSSULV(a, nodes, interactions, lu, pivots, phase, magnitude)


def _woodbury_solve(tree, b, *, adjoint):
    """Substitute through the children and the interface core, in either orientation."""
    *node, lu, pivots = tree
    if not node:
        return _solve_lu(lu, pivots, b, adjoint)
    left, right, wl, wr, vl, vr = node
    near, far = k.split(b, sizes=(wl.shape[0], wr.shape[0]))
    if adjoint:
        if int(lu.shape[0]):
            source = _join((k.matmul(_adjoint(wl), near), k.matmul(_adjoint(wr), far)))
            upper, lower = k.split(
                _solve_lu(lu, pivots, source, True), sizes=(wl.shape[1], wr.shape[1])
            )
            near, far = near - k.matmul(vl, lower), far - k.matmul(vr, upper)
        return _join(
            (_woodbury_solve(left, near, adjoint=True), _woodbury_solve(right, far, adjoint=True))
        )
    near = _woodbury_solve(left, near, adjoint=False)
    far = _woodbury_solve(right, far, adjoint=False)
    if int(lu.shape[0]):
        source = _join((k.matmul(_adjoint(vr), far), k.matmul(_adjoint(vl), near)))
        upper, lower = k.split(
            _solve_lu(lu, pivots, source, False), sizes=(wl.shape[1], wr.shape[1])
        )
        near, far = near - k.matmul(wl, upper), far - k.matmul(wr, lower)
    return _join((near, far))


def _subtree_action(source, x, *, adjoint=False, absolute=False):
    """Apply a diagonal subtree, or the entrywise magnitudes of its stored factors."""
    part = k.abs if absolute else (lambda a: a)
    if len(source) == 1:
        block = part(source[0])
        return k.matmul(_adjoint(block) if adjoint else block, x)
    left, right, ul, vr, ur, vl = source
    if adjoint:
        ul, vr, ur, vl = vl, ur, vr, ul
    near, far = k.split(x, sizes=(ul.shape[0], ur.shape[0]))
    upper = k.matmul(part(ul), k.matmul(_adjoint(part(vr)), far))
    lower = k.matmul(part(ur), k.matmul(_adjoint(part(vl)), near))
    return _join(
        (
            _subtree_action(left, near, adjoint=adjoint, absolute=absolute) + upper,
            _subtree_action(right, far, adjoint=adjoint, absolute=absolute) + lower,
        )
    )


def _residual_bound(source, x, b, *, adjoint=False):
    """An entrywise bound on |b − A x| that includes the rounding of its evaluation."""
    tolerance = pivot_tolerance(int(b.shape[0]), k.abs(b).dtype)
    size = _subtree_action(source, k.abs(x), adjoint=adjoint, absolute=True) + k.abs(b)
    return k.abs(b - _subtree_action(source, x, adjoint=adjoint)) + tolerance * size


def _inherited_error(child, w, v, residual):
    """Bound the error of Vᴴ W against Vᴴ A⁻¹ U for a computed solution W of A W = U.

    With R = U − A W it is Vᴴ A⁻¹ R (`Structax.KktHodlr.interface_error`). A computed
    solution Z of Aᴴ Z = V splits it into Zᴴ R + (V − Aᴴ Z)ᴴ A⁻¹ R. The second term stays,
    because cancellation can remove a whole entry of Z. The certificates of the child
    bound the inverse there."""
    tree, source, bound = child
    z = _woodbury_solve(tree, v, adjoint=True)
    dual = _residual_bound(source, z, v, adjoint=True)
    tolerance = pivot_tolerance(int(v.shape[0]), dual.dtype)
    return (
        k.matmul(k.transpose(k.abs(z)), residual)
        + k.matmul(k.transpose(dual), bound(residual))
        + tolerance * k.matmul(k.transpose(k.abs(v)), k.abs(w))
    )


def _parent_bound(near, far, wl, wr, vl, vr, certificate):
    """Bound |A⁻¹| y ≤ |D⁻¹| y + |D⁻¹ U| |K⁻¹| |V|ᴴ |D⁻¹| y from the bounds of both children D,
    bounds on the solved bases and the certificate of the core K."""

    def bound(y):
        top, bottom = k.split(y, sizes=(wl.shape[0], wr.shape[0]))
        top, bottom = near(top), far(bottom)
        source = _join(
            (
                k.matmul(k.transpose(k.abs(vr)), bottom),
                k.matmul(k.transpose(k.abs(vl)), top),
            )
        )
        upper, lower = k.split(certificate.bound(source), sizes=(wl.shape[1], wr.shape[1]))
        return _join((top + k.matmul(wl, upper), bottom + k.matmul(wr, lower)))

    return bound


def _join_siblings(left, right, ul, vr, ur, vl):
    """Factor K = [[I, V₂ᴴ A₂⁻¹ U₂], [V₁ᴴ A₁⁻¹ U₁, I]] and certify that it is invertible,
    including the rounding inherited from the two children.

    A child is its factor tree, its stored blocks and a bound on its inverse. Return the
    parent in the same form with its determinant. Solves and determinants read the same
    certified factor. A determinant has no residual to reveal a loss of digits, so it
    must also keep half of them.
    """
    wl = _woodbury_solve(left[0], ul, adjoint=False)
    wr = _woodbury_solve(right[0], ur, adjoint=False)
    p, q = int(ul.shape[1]), int(ur.shape[1])
    core = _join(
        (
            _join((_identity(p, ul), k.matmul(_adjoint(vr), wr)), axis=1),
            _join((k.matmul(_adjoint(vl), wl), _identity(q, ul)), axis=1),
        )
    )
    source = (left[1], right[1], ul, vr, ur, vl)
    near, far = _residual_bound(left[1], wl, ul), _residual_bound(right[1], wr, ur)
    error = None
    if p and q:
        upper = _inherited_error(right, wr, vr, far)
        lower = _inherited_error(left, wl, vl, near)
        error = _join(
            (
                _join((k.zeros((p, p), dtype=upper.dtype, like=upper), upper), axis=1),
                _join((lower, k.zeros((q, q), dtype=lower.dtype, like=lower)), axis=1),
            )
        )
    if p + q:
        lu, pivots = k.lu(core)
        inverse = _solve_lu(lu, pivots, _identity(p + q, core), False)
        certificate = certify_inverse(core, inverse, error)
        status = require(k.all(k.isfinite(lu)) & certificate.valid)
        phase, magnitude = _pivot_determinant(lu, pivots)
        size = int(ul.shape[0]) + int(ur.shape[0])
        digits = pivot_tolerance(size, magnitude.dtype) ** 0.5
        resolves = require(certificate.trace <= digits)
        lu = guard(lu, status)
        phase, magnitude = guard(phase, status, resolves), guard(magnitude, status, resolves)
    else:
        lu, pivots, phase, magnitude, certificate = _certified_lu(core)
    bases = k.abs(wl) + left[2](near), k.abs(wr) + right[2](far)
    bound = _parent_bound(left[2], right[2], *bases, vl, vr, certificate)
    tree = (left[0], right[0], wl, wr, vl, vr, lu, pivots)
    return (tree, source, bound), phase, magnitude


def hodlr_woodbury(a: HODLR) -> Operator:
    """Eliminate sibling interactions from the leaves to the root through both children."""
    limit = current().dense_entry_limit
    if limit is not None and int(a.shape[0]) ** 2 <= limit:
        # A nonsingular matrix can have a singular leaf or sibling core. When the
        # whole matrix fits, a pivoted factorization avoids that extra premise.
        raise Unsupported("a whole-matrix solve avoids the unverified hierarchical pivots")
    entries = _entries(working_dtype(a.dtype), False)
    nodes, phases, logs = [], [], []
    for block in map(entries, a.diagonal_blocks):
        lu, pivots, phase, magnitude, certificate = _certified_lu(block)
        nodes.append(((lu, pivots), (block,), certificate.bound))
        phases.append(phase)
        logs.append(magnitude)
    for level in a.off_diagonal:
        parents = []
        for (upper, lower), (left, right) in zip(level, _pairs(nodes), strict=True):
            ul, vr = map(entries, upper)
            ur, vl = (vr, ul) if lower is None else map(entries, lower)
            parent, phase, magnitude = _join_siblings(left, right, ul, vr, ur, vl)
            parents.append(parent)
            phases.append(phase)
            logs.append(magnitude)
        nodes = parents + list(_carry(nodes))
    factor = HODLRWoodbury(
        HODLR(a.diagonal_blocks, a.off_diagonal),
        nodes[0][0],
        k.prod(_join(x[None] for x in phases)),
        k.sum(_join(x[None] for x in logs)),
    )
    return factor.oriented(a.orientation)


def solve_hodlr_woodbury(a: Inverse, vector: Array) -> Array:
    """Substitute through the retained children and cores, with one correction."""

    def action(factor, rhs, adjoint, dtype):
        return _woodbury_solve(factor.tree, rhs, adjoint=adjoint)

    factor = a.operand
    x = _cast(vector, working_dtype(factor.dtype, canonical_dtype(vector)))
    result = _hierarchical_action(factor, x, action)
    # A child can be less well conditioned than its parent. One correction on the
    # original matrix removes that growth whenever the factor is still accurate.
    return result + _hierarchical_action(factor, x - factor.matvec(result), action)


def slogdet_hodlr_woodbury(a: HODLRWoodbury) -> tuple[Array, Array]:
    """Multiply the pivot phases and add the log magnitudes of the leaves and cores."""
    phase = k.conj(a.phase) if a.orientation in ("adjoint", "conjugate") else a.phase
    return phase, a.magnitude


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


def solve_hss_ulv(a: Inverse, vector: Array) -> Array:
    """Sweep the local eliminations up to the root and recover the solution."""
    factor = a.operand
    x = _cast(vector, working_dtype(factor.dtype, canonical_dtype(vector)))
    return _hierarchical_action(factor, x, solve_nested_hss if factor.inverse_tree else _ulv_solve)


def slogdet_hss_ulv(a: HSSULV) -> tuple[Array, Array]:
    """Multiply pivot and unitary phases, and add local log-magnitudes."""
    phase = k.conj(a.phase) if a.orientation in ("adjoint", "conjugate") else a.phase
    return phase, a.magnitude


@composite_kernel(
    name="hierarchical_row_product",
    result=lambda a, b: ((a.shape[0],), inexact(a, b)),
    flops=lambda a, b: 2 * a.shape[0] * a.shape[1],
)
def _row_product(a, b, *, backend):
    """Diagonal of a @ b.H from corresponding rows."""
    return backend.kernels["sum"](a * backend.kernels["conj"](b), axis=-1)


def selected_hodlr(tree):
    """Propagate inverse Schur updates top-down to the diagonal leaves.

    An incoming pair represents ``U M U.H`` in the local root coordinates.
    Only diagonal child blocks of the inverse covariance are retained. No
    global identity or inverse columns are formed. For fixed leaf size the
    conservative bound is O(n r² depth²), since ancestor bases need not nest.
    """

    def descend(tree, incoming):
        if len(tree) == 1:
            leaf = tree[0]
            inverse = k.solve_triangular(leaf, _identity(leaf.shape[0], leaf), lower=True)
            diagonal = k.sum(k.real(k.conj(inverse) * inverse), axis=0)
            for basis, weight in incoming:
                mapped = k.solve_triangular(leaf, basis, lower=True, orientation="adjoint")
                diagonal = diagonal + k.real(_row_product(k.matmul(mapped, weight), mapped))
            return diagonal
        left, right, ql, qr, coupling, core = tree
        near, far = [], []
        for basis, weight in incoming:
            bl, br = k.split(basis, sizes=(ql.shape[0], qr.shape[0]))
            if int(core.shape[0]):
                cr = k.matmul(_adjoint(qr), br)
                transformed = k.solve_triangular(core, cr, lower=True, orientation="adjoint")
                bl = bl - k.matmul(ql, k.matmul(coupling, transformed))
                br = br + k.matmul(qr, transformed - cr)
            near.append((bl, weight))
            far.append((br, weight))
        if int(core.shape[0]):
            unit = _identity(core.shape[0], core)
            inverse = k.solve_triangular(core, unit, lower=True)
            schur_inverse = k.matmul(_adjoint(inverse), inverse)
            near.append((ql, k.matmul(k.matmul(coupling, schur_inverse), _adjoint(coupling))))
            far.append((qr, schur_inverse - unit))
        return _join((descend(left, near), descend(right, far))) + k.real(k.sum(core)) * 0

    return descend(tree, ())


def _symmetric_eliminate(a, matrix, u, v, children=(), shared=True):
    from .operators import _SymmetricNode

    basis = u if shared else _join((u, v), axis=1)
    n, rank = basis.shape
    active = min(n, rank)
    count = n - active
    q = _complete_qr(basis)[0] if int(rank) else _identity(n, matrix)
    q = _join((q[:, active:], q[:, :active]), axis=1)
    rotated = k.matmul(k.matmul(_adjoint(q), matrix), q)
    pivot = k.cholesky(rotated[:count, :count]) if int(count) else rotated[:0, :0]
    pivot = guard(pivot, verify_promise(positive_definite, a, k.all(k.isfinite(pivot))))
    cross = (
        _adjoint(k.solve_triangular(pivot, _adjoint(rotated[count:, :count]), lower=True))
        if int(count)
        else rotated[count:, :0]
    )
    schur = rotated[count:, count:] - k.matmul(cross, _adjoint(cross))
    node = _SymmetricNode(
        q, pivot, cross, children, sum(c.size for c in children) if children else n
    )
    return node, schur, k.matmul(_adjoint(q[:, count:]), u), k.matmul(_adjoint(q[:, count:]), v)


def hss_cholesky(a):
    """Symmetric ULV: eliminate only coordinates outside the nested interface."""
    from .operators import HSSRoot, _SymmetricNode

    blocks, u, v, b, r, w = _hss_data(a, False, working_dtype(a.dtype))
    blocks = tuple(guard(d, _hermitian_leaf(a, d)) for d in blocks)
    shared = a.v_bases is None and a.w_transfers is None
    if not b:
        matrix, children = blocks[0], ()
    else:
        level = tuple(
            _symmetric_eliminate(a, d, x, y, shared=shared)
            for d, x, y in zip(blocks, u, v, strict=True)
        )
        for i, generators in enumerate(b):
            parents = []
            for j, ((left, right), (up, down)) in enumerate(
                zip(_pairs(level), generators, strict=True)
            ):
                ln, dl, ul, vl = left
                rn, dr, ur, vr = right
                upper = k.matmul(k.matmul(ul, up), _adjoint(vr))
                lower = k.matmul(k.matmul(ur, down), _adjoint(vl))
                gap = (
                    k.max(k.abs(upper - _adjoint(lower)))
                    if min(upper.shape)
                    else k.sum(k.abs(upper))
                )
                scale = k.maximum(_matrix_scale(dl), _matrix_scale(dr))
                status = verify_promise(
                    hermitian,
                    a,
                    gap <= structure_tolerance(dl.shape[0] + dr.shape[0], gap.dtype) * scale,
                )
                matrix = guard(
                    _join((_join((dl, upper), axis=1), _join((lower, dr), axis=1))), status
                )
                children = (ln, rn)
                if i + 1 == len(b) and matrix.shape[0] == a.shape[0]:
                    raise Unsupported(
                        "the HSS ranks leave a full-size root; allow a dense factorization"
                    )
                if i + 1 < len(b):
                    rl, rr = r[i][j]
                    wl, wr = w[i][j]
                    pu = _join((k.matmul(ul, rl), k.matmul(ur, rr)))
                    pv = _join((k.matmul(vl, wl), k.matmul(vr, wr)))
                    parents.append(_symmetric_eliminate(a, matrix, pu, pv, children, shared))
            level = tuple(parents) + _carry(level)
    root = k.cholesky(matrix) if matrix.shape[0] else matrix
    root = guard(root, verify_promise(positive_definite, a, k.all(k.isfinite(root))))
    n = matrix.shape[0]
    node = _SymmetricNode(_identity(n, matrix), matrix[:0, :0], matrix[:, :0], children, a.shape[0])

    def phase(node):
        value = _unitary_phase(node.q)
        for child in node.children:
            value = value * phase(child)
        if node.children:
            left, right = node.children
            # Postorder noise coordinates move the left active interface past
            # the right child's eliminated coordinates.
            if int(left.active * (right.size - right.active)) % 2:
                value = -value
        return value

    factor = HSSRoot(node, root, phase(node))
    if _conjugated_action(a):
        factor = factor.conj()
    return factor @ factor.H


def _matrix_scale(a):
    return k.max(k.abs(a)) if min(a.shape) else k.sum(k.abs(a))


def solve_hss_sqrt_factor(a, vector):
    from .operators import _symmetric_root_action

    factor = a.operand
    x = _cast(vector, working_dtype(factor.dtype, canonical_dtype(vector)))
    return _hierarchical_action(
        factor, x, lambda f, b, adj, dtype: _symmetric_root_action(f, b, adj, dtype, inverse=True)
    )


def slogdet_hss_sqrt_factor(a):
    def logdet(node):
        value = k.sum(k.log(k.real(k.diagonal(node.pivot))))
        return value + sum((logdet(child) for child in node.children), 0)

    value = logdet(a.node) + k.sum(k.log(k.real(k.diagonal(a.root))))
    phase = k.conj(a.phase) if a.orientation in ("adjoint", "conjugate") else a.phase
    return phase, value


def selected_hss(a):
    """Propagate active inverse blocks down the symmetric elimination tree."""

    def descend(node, active):
        count = node.pivot.shape[0]
        inverse = (
            k.solve_triangular(node.pivot, _identity(count, node.pivot), lower=True)
            if int(count)
            else node.pivot
        )
        # x_local = L^-H e - L^-H C^H x_active.
        lifted = -k.matmul(_adjoint(inverse), _adjoint(node.cross))
        top = k.matmul(_adjoint(inverse), inverse) + k.matmul(
            k.matmul(lifted, active), _adjoint(lifted)
        )
        off = k.matmul(lifted, active)
        local = _join((_join((top, off), axis=1), _join((_adjoint(off), active), axis=1)))
        physical = k.matmul(k.matmul(node.q, local), _adjoint(node.q))
        if not node.children:
            return k.real(k.diagonal(physical))
        values, start = [], 0
        for child in node.children:
            stop = start + child.active
            values.append(descend(child, physical[start:stop, start:stop]))
            start = stop
        return _join(values)

    inverse = (
        k.solve_triangular(a.root, _identity(a.root.shape[0], a.root), lower=True)
        if int(a.root.shape[0])
        else a.root
    )
    return descend(a.node, k.matmul(_adjoint(inverse), inverse))


def _block_diagonal(left, right):
    z = k.zeros((left.shape[0], right.shape[1]), dtype=left.dtype, like=left)
    w = k.zeros((right.shape[0], left.shape[1]), dtype=left.dtype, like=left)
    return _join((_join((left, z), axis=1), _join((w, right), axis=1)))


def hss_nested_inverse(a):
    """Nested Woodbury elimination retaining inverse interface maps.

    No expanded bases are retained. At every internal node the two interface
    Gramians and the inverse sibling update suffice for both substitution and
    selected inversion. General matrices require resolved principal pivots.
    """
    from .operators import _InverseNode

    dtype = working_dtype(a.dtype)
    blocks, us, vs, bs, rs, ws = _hss_data(a, _adjointed(a), dtype)
    if _conjugated_action(a):
        blocks, us, vs, bs, rs, ws = _conjugate_data(blocks, us, vs, bs, rs, ws)
    phases, logs, level = [], [], []
    for d, u, v in zip(blocks, us, vs, strict=True):
        lu, pivots, phase, magnitude = _lu(d)
        left = _solve_lu(lu, pivots, u, False)
        right = _solve_lu(lu, pivots, v, True)
        gram = k.matmul(_adjoint(v), left)
        empty = d[:0, :0]
        level.append(
            _InverseNode((), lu, pivots, u, v, left, right, gram, empty, empty, empty, d.shape[0])
        )
        phases.append(phase)
        logs.append(magnitude)
    for i, generators in enumerate(bs):
        if (
            i + 1 == len(bs)
            and sum(min(node.size, node.u.shape[1]) for node in level) == a.shape[0]
        ):
            raise Unsupported("the HSS ranks leave a full-size root; allow a dense factorization")
        parents = []
        for j, ((left, right), (up, down)) in enumerate(
            zip(_pairs(level), generators, strict=True)
        ):
            gram = _block_diagonal(left.gram, right.gram)
            z1 = k.zeros((up.shape[0], down.shape[1]), dtype=dtype, like=up)
            z2 = k.zeros((down.shape[0], up.shape[1]), dtype=dtype, like=up)
            coupling = _join((_join((z1, up), axis=1), _join((down, z2), axis=1)))
            if coupling.shape[0] <= gram.shape[0]:
                small = _identity(coupling.shape[0], coupling) + k.matmul(coupling, gram)
                lu, pivots, phase, magnitude = _lu(small)
                correction = -_solve_lu(lu, pivots, coupling, False)
            else:
                small = _identity(gram.shape[0], gram) + k.matmul(gram, coupling)
                lu, pivots, phase, magnitude = _lu(small)
                correction = -_adjoint(_solve_lu(lu, pivots, _adjoint(coupling), True))
            if i + 1 < len(bs):
                rt = _join(rs[i][j])
                wt = _join(ws[i][j])
            else:
                rt = coupling[:, :0]
                wt = gram[:, :0]
            p = rt + k.matmul(correction, k.matmul(gram, rt))
            q = wt + k.matmul(_adjoint(correction), k.matmul(_adjoint(gram), wt))
            reduced = k.matmul(_adjoint(wt), k.matmul(gram, p))
            parents.append(
                _InverseNode(
                    (left, right),
                    lu,
                    pivots,
                    rt,
                    wt,
                    p,
                    q,
                    reduced,
                    correction,
                    rt,
                    wt,
                    left.size + right.size,
                )
            )
            phases.append(phase)
            logs.append(magnitude)
        level = parents + list(_carry(level))
    root = level[0]
    return HSSULV(
        a,
        (),
        (),
        root.lu,
        root.pivots,
        k.prod(_join(x[None] for x in phases)),
        k.sum(_join(x[None] for x in logs)),
        (root,),
    )


def _nested_up(node, rhs, adjoint):
    if not node.children:
        x = _solve_lu(node.lu, node.pivots, rhs, adjoint)
        source = k.matmul(_adjoint(node.u if adjoint else node.v), x)
        return source, (x, ())
    parts = k.split(rhs, sizes=tuple(child.size for child in node.children))
    results = tuple(_nested_up(c, b, adjoint) for c, b in zip(node.children, parts, strict=True))
    source = _join(result[0] for result in results)
    correction = _adjoint(node.correction) if adjoint else node.correction
    local = k.matmul(correction, source)
    # Project the corrected solution onto the external nested row basis.
    gram = _block_diagonal(*(child.gram for child in node.children))
    gram = _adjoint(gram) if adjoint else gram
    transfer = node.column_transfer if adjoint else node.row_transfer
    outgoing = k.matmul(_adjoint(transfer), source + k.matmul(gram, local))
    return outgoing, (local, tuple(result[1] for result in results))


def _nested_down(node, state, coefficients, adjoint):
    local, states = state
    basis = node.right if adjoint else node.left
    if not node.children:
        return local + k.matmul(basis, coefficients)
    local = local + k.matmul(basis, coefficients)
    sizes = tuple((c.v if adjoint else c.u).shape[1] for c in node.children)
    parts = k.split(local, sizes=sizes)
    return _join(
        _nested_down(c, s, p, adjoint) for c, s, p in zip(node.children, states, parts, strict=True)
    )


def solve_nested_hss(factor, rhs, adjoint, dtype):
    node = factor.inverse_tree[0]
    _, state = _nested_up(node, rhs, adjoint)
    rank = (node.v if adjoint else node.u).shape[1]
    return _nested_down(node, state, k.zeros((rank, rhs.shape[1]), dtype=dtype, like=rhs), adjoint)


def selected_general_hss(factor):
    def descend(node, incoming):
        if not node.children:
            inverse = _solve_lu(node.lu, node.pivots, _identity(node.size, node.lu), False)
            return k.diagonal(inverse) + _row_product(k.matmul(node.left, incoming), node.right)
        update = node.correction + k.matmul(k.matmul(node.left, incoming), _adjoint(node.right))
        values, row, column = [], 0, 0
        for child in node.children:
            nr, nc = child.u.shape[1], child.v.shape[1]
            values.append(descend(child, update[row : row + nr, column : column + nc]))
            row, column = row + nr, column + nc
        return _join(values)

    node = factor.inverse_tree[0]
    incoming = k.zeros((node.u.shape[1], node.v.shape[1]), dtype=factor.dtype, like=node.lu)
    values = descend(node, incoming)
    return k.conj(values) if factor.orientation in ("adjoint", "conjugate") else values


def add_hodlr(terms, weights, dtype):
    """Add matching trees by concatenating their oriented sibling factors exactly."""
    blocks = tuple(
        sum(
            w * _cast(a.in_orientation(d), dtype)
            for a, w, d in zip(terms, weights, leaves, strict=True)
        )
        for leaves in zip(*(a.diagonal_blocks for a in terms), strict=True)
    )
    real_weights = all(
        array_dtype(w if hasattr(w, "dtype") else type(w)).kind != "c" for w in weights
    )

    def oriented(a, node):
        upper, lower = node
        lower = upper[::-1] if lower is None else lower
        if a.orientation in ("transpose", "adjoint"):
            upper, lower = lower[::-1], upper[::-1]

        def convert(x):
            return _cast(k.conj(x) if _conjugated_action(a) else x, dtype)

        return tuple(map(convert, upper)), tuple(map(convert, lower))

    levels = []
    for nodes in zip(*(a.off_diagonal for a in terms), strict=True):
        level = []
        for siblings in zip(*nodes, strict=True):
            pairs = tuple(oriented(a, node) for a, node in zip(terms, siblings, strict=True))

            def combine(side):
                return (
                    _join(
                        (w * pair[side][0] for w, pair in zip(weights, pairs, strict=True)), axis=1
                    ),
                    _join((pair[side][1] for pair in pairs), axis=1),
                )

            implicit = real_weights and all(node[1] is None for node in siblings)
            level.append((combine(0), None if implicit else combine(1)))
        levels.append(tuple(level))
    return HODLR(blocks, tuple(levels))


KERNELS = Kernels(
    _row_product,
)

_row_product = KERNELS.entry(_row_product)
