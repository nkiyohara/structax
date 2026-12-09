"""Execute one extracted DAG using its selected actions, factors and contraction trees."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import cached_property, reduce
from math import prod
from operator import mul
from string import ascii_letters

import numpy as np
from array_api_compat import array_namespace

from .. import checks
from .. import kernels as k
from ..algebra import Axis, Signature, Space
from ..algebra.evaluate import permute_action
from ..algebra.spokes import gram, normal_action, star_action, star_matrix
from ..algebra.topology import permutation_sign
from ..answers import Diagnostics, Result, Status
from ..backends import backend_of, canonical_dtype, working_dtype
from ..errors import PlanningError
from ..fields import array_leaves, map_leaves
from ..kernels.declare import resolve_dtype
from ..kernels.kron_multi import kron_axis_exponential, kron_multi_triangular
from ..limits import Limits
from ..operators import (
    Banded,
    Circulant,
    Dense,
    Diagonal,
    MatrixFunction,
    Operator,
    Orthonormal,
    Selection,
    Triangular,
)
from ..operators.helpers import promote_dtypes
from ..queries import promoted_working_dtype
from .extract import ExtractedPlan, extract
from .graph import (
    AtomNode,
    DirectSumNode,
    FactoredNode,
    FunctionNode,
    HypergraphNode,
    InverseNode,
    QueryNode,
    SumNode,
    children,
)
from .rewrites import saturate


def _status(ok, otherwise=Status.UNRESOLVED):
    return k.astype(~ok, dtype=np.int32) * int(otherwise)


def _h(a):
    return a.conj().T


def _magnitude(a):
    return k.max(k.abs(a)) if prod(a.shape) else k.zeros((), dtype="real", like=a)


def _det_pivots(d):
    mag = k.abs(d)
    safe = k.where(mag > 0, mag, 1)
    log = k.sum(k.log(safe))
    return k.prod(d / safe), k.where(k.all((mag > 0) & k.isfinite(d)), log, float("nan"))


def _stack(items, axis=0):
    return array_namespace(items[0]).stack(tuple(items), axis=axis)


def _inexact(a):
    return k.astype(a, dtype=working_dtype(canonical_dtype(a)))


@dataclass
class _Map:
    """Flat matrix actions internally, typed tensor coordinates at the public boundary."""

    sig: Signature
    like: object
    action: Callable
    solve: Callable | None = None
    determinant: Callable | None = None
    adjoint: Callable | None = None
    diagonal: object = None
    stored: object = None
    spokes: tuple | None = None
    status: object = 0
    # Keep the forward action when saturation rewrites a solve as an inverse apply.
    forward: Callable | None = None
    rhs: _Map | None = None
    norm_bound: Callable | None = None
    # A Tucker solve retains each original mode equation for a root residual.
    equation: tuple | None = None
    verify_root: Callable | None = None
    fourier_basis: bool = False
    real_fourier: bool = False
    hermitian: bool = False
    cholesky: object = None
    schur: tuple | None = None
    error: object = None
    iterations: object = None
    per_column: bool = False
    permutation: tuple | None = None

    @cached_property
    def matrix(self):
        if self.stored is not None:
            return self.stored
        if self.diagonal is not None:
            return array_namespace(self.diagonal).diag(self.diagonal)
        if self.spokes is not None:
            rows, cols, weights, rank, _ = self.spokes
            return star_matrix(rows, cols, weights, rank)
        n = self.sig.dom.size
        if not n:
            return k.zeros((self.sig.cod.size, 0), dtype=canonical_dtype(self.like), like=self.like)
        grid = k.arange(self.like, n=n)
        # Form only the requested output, including for wide, thin maps.
        return k.concatenate(
            tuple(
                self.action(k.astype(grid == i, dtype=canonical_dtype(self.like))[:, None])
                for i in range(n)
            ),
            axis=1,
        )

    def apply_h(self, x):
        if self.adjoint:
            return self.adjoint(x)
        if self.diagonal is not None:
            return self.diagonal.conj()[:, None] * x
        if self.stored is not None:
            return k.matmul(_h(self.stored), x)
        # A user-supplied isometry can itself be an unformed network.
        # Project onto individual columns without allocating its matrix.
        n = self.sig.dom.size
        if not n:
            return k.zeros((0, x.shape[1]), dtype=canonical_dtype(x), like=x)
        grid = k.arange(self.like, n=n)
        rows = []
        for j in range(n):
            column = self.action(k.astype(grid == j, dtype=canonical_dtype(self.like))[:, None])
            rows.append(k.matmul(_h(column), x))
        return k.concatenate(tuple(rows), axis=0)

    @property
    def tensor(self):
        return self.matrix.reshape(self.sig.cod.shape + self.sig.dom.shape)


def _matrix_bound(a):
    return checks.column_norm(_inexact(a).reshape((-1,)))


def _dense(sig, a):
    m = a.reshape((sig.cod.size, sig.dom.size))
    return _Map(
        sig,
        a,
        lambda x: k.matmul(m, x),
        stored=m,
        norm_bound=lambda: _matrix_bound(m),
    )


def _diag(sig, d):
    return _Map(
        sig,
        d,
        lambda x: d[:, None] * x,
        lambda x: x / k.where((d != 0) & k.isfinite(d), _inexact(d), float("nan"))[:, None],
        lambda: _det_pivots(d),
        diagonal=d,
        status=_status(k.all(k.isfinite(d))),
        norm_bound=lambda: _magnitude(d),
    )


def _axis_action(action, a, axis, output):
    x = k.moveaxis(a, source=axis, destination=0)
    cols = prod(x.shape[1:])
    y = action(x.reshape((x.shape[0], cols))).reshape((output, *x.shape[1:]))
    return k.moveaxis(y, source=0, destination=axis)


def _modes(parts, x, operation="action"):
    sizes = [p.sig.dom.size for p in parts]
    tensor = x.reshape((*sizes, x.shape[1]))
    for axis, part in enumerate(parts):
        tensor = _axis_action(getattr(part, operation), tensor, axis, part.sig.cod.size)
    return tensor.reshape((prod(p.sig.cod.size for p in parts), x.shape[1]))


def _einsum(values, labels, output):
    # Renumber at each step, so total network size does not exhaust einsum labels.
    wires = dict.fromkeys(w for p in labels for w in p)
    symbols = dict(zip(wires, ascii_letters))

    def fmt(p):
        return "".join(symbols[w] for w in p)

    equation = ",".join(fmt(p) for p in labels) + "->" + fmt(output)
    xp = array_namespace(*values)
    dtype = xp.result_type(*(v.dtype for v in values))
    return xp.einsum(equation, *(xp.astype(v, dtype, copy=False) for v in values))


def _wire(binding, weights, xp):
    key, conjugated = binding
    a = xp.asarray(weights[key])
    return a.conj() if conjugated else a


def _network(node, tree, parts, bindings, like):
    """Reconstruct the planner's leaf order and surviving wires at every binary step."""
    sources = [p.like for p in parts] + [bindings[w[0]] for w in node.wire_weights if w is not None]
    if sources:
        dtype = promote_dtypes(*(canonical_dtype(s) for s in sources))
        like = (
            sources[0]
            if canonical_dtype(sources[0]) == dtype
            else k.ones((), like=sources[0], dtype=dtype)
        )
    xp = array_namespace(like)
    ports = list(node.ports)
    used = set(sum(node.ports, ()))
    if tree.action:
        used.update(node.dom_ports)
    constants = []
    for i, weight in enumerate(node.wire_weights):
        if weight is not None or i not in used:
            ports.append((i,))
            constants.append(
                _wire(weight, bindings, xp)
                if weight is not None
                else k.ones((node.wire_axes[i].size,), dtype=canonical_dtype(like), like=like)
            )
    if tree.action:
        ports.append(node.dom_ports)
    if not ports:
        ports.append(())
        constants.append(k.ones((), dtype=canonical_dtype(like), like=like))
    outputs = node.cod_ports if tree.action else node.cod_ports + node.dom_ports
    unique = tuple(dict.fromkeys(outputs))

    def lower(t):
        inside = frozenset(t.factors)
        outside = set(outputs).union(*(p for i, p in enumerate(ports) if i not in inside))
        boundary = tuple(sorted(outside.intersection(w for i in inside for w in ports[i])))
        if t.left is None:
            (i,) = t.factors
            p = ports[i]

            def project(a):
                return a if p == boundary else _einsum((a,), (p,), boundary)

            if tree.action and i == len(ports) - 1:
                return lambda x: project(x.reshape(node.signature.dom.shape)), boundary
            if i < len(parts):
                a = parts[i].tensor
                if node.conjugated[i]:
                    a = a.conj()
            else:
                a = constants[i - len(parts)]
            value = project(a)
            return lambda x: value, boundary
        if t.kernel == "factor action":
            i = t.acting_factor
            other, labels = lower(t.right if i in t.left.factors else t.left)
            part = parts[i]
            cut = len(part.sig.cod)
            rows, cols = ports[i][:cut], ports[i][cut:]
            extra = tuple(w for w in labels if w not in cols)
            after = rows + extra
            extra_shape = tuple(node.wire_axes[w].size for w in extra)

            def apply_factor(x):
                b = _einsum((other(x),), (labels,), cols + extra)
                b = b.reshape((part.sig.dom.size, prod(extra_shape)))
                a = part.action(b.conj()).conj() if node.conjugated[i] else part.action(b)
                return _einsum((a.reshape(part.sig.cod.shape + extra_shape),), (after,), boundary)

            return apply_factor, boundary
        left, lp = lower(t.left)
        right, rp = lower(t.right)
        return lambda x: _einsum((left(x), right(x)), (lp, rp), boundary), boundary

    run, labels = lower(tree)

    def evaluate(x):
        value = run(x)
        if labels != unique:
            value = _einsum((value,), (labels,), unique)
        # Diagonal embedding only at an explicitly repeated output port.
        current = list(unique)
        for pos, w in enumerate(outputs):
            if w in outputs[:pos]:
                size = node.wire_axes[w].size
                grid = k.arange(value, n=size)
                shape = [1] * (len(current) + 1)
                shape[current.index(w)] = shape[pos] = size
                mask = (grid[:, None] == grid).reshape(tuple(shape))
                value = xp.expand_dims(value, axis=pos) * mask
                current.insert(pos, w)
        if node.scalar == 0:
            return xp.zeros_like(value)
        return value if node.scalar == 1 else value * node.scalar

    if not tree.action:
        return _dense(node.signature, evaluate(None))

    def action(b):
        if b.shape[1] == 0:
            return k.zeros((node.signature.cod.size, 0), dtype=canonical_dtype(b), like=b)
        return _stack([evaluate(b[:, j]).reshape((-1,)) for j in range(b.shape[1])], axis=1)

    return _Map(node.signature, like, action)


def _permutation(node, like):
    axes = node.permutation_axes
    sig = node.signature
    inverse = tuple(axes.index(i) for i in range(len(axes)))

    def action(x):
        return permute_action(x, sig.dom.shape, axes)

    def adjoint(x):
        return permute_action(x, sig.cod.shape, inverse)

    def determinant():
        return (
            k.constant(value=permutation_sign(sig.dom.shape, axes), dtype="real"),
            k.constant(value=0, dtype="real"),
        )

    return _Map(sig, like, action, adjoint, determinant, adjoint, permutation=(sig.dom.shape, axes))


def _spider_map(node, parts, bindings, like):
    sig = node.signature
    layout = node.spokes
    entries = [
        p.tensor.conj() if c else p.tensor for p, c in zip(parts, node.conjugated, strict=True)
    ]
    weight = node.wire_weights[layout.center]
    if weight is not None:
        weight = _wire(weight, bindings, array_namespace(like))
    dtype = promote_dtypes(
        *(canonical_dtype(a) for a in entries),
        canonical_dtype(weight) if weight is not None else None,
    )
    entries = [k.astype(a, dtype=dtype) for a in entries]
    rows, cols = layout.matrices(entries)
    weights = None if weight is None else k.astype(weight, dtype=dtype)
    data = rows, cols, weights, node.wire_axes[layout.center].size, (sig.cod.size, sig.dom.size)

    def action(x):
        return star_action(*data, k.astype(x, dtype=promote_dtypes(dtype, canonical_dtype(x))))

    return _Map(sig, entries[0], action, spokes=data)


def _spider_squared(data):
    rows, cols, weights, rank, shape = data
    factors = (rows or ()) + (cols or ())
    factors = tuple(_inexact(f) for f in factors)
    if weights is not None:
        weights = _inexact(weights)
    if not rank or 0 in shape:
        return k.real(k.zeros((), dtype=canonical_dtype(factors[0]), like=factors[0])), 0
    if rows is None or cols is None:
        norms = reduce(mul, (k.sum(k.real(f.conj() * f), axis=0) for f in factors))
        if weights is not None:
            norms = norms * k.real(weights.conj() * weights)
        return k.sum(norms), 0
    if len(factors) == 1:
        columns = factors[0] if weights is None else factors[0] * weights
        entries = k.sum(columns, axis=1)
        squared = k.sum(k.real(entries.conj() * entries))
        scale = k.max(k.sum(k.abs(columns), axis=1))
        return squared, _status(
            (scale == 0) | (k.max(k.abs(entries)) > checks.tolerance(rank, entries.dtype) * scale)
        )
    core = gram(factors)
    if weights is not None:
        core = weights.conj()[:, None] * core * weights
    squared = k.real(k.sum(core))
    magnitude = k.sum(k.abs(core))
    terms = rank**2 + sum(f.shape[0] for f in factors)
    return squared, _status(
        ((magnitude == 0) | (squared > checks.tolerance(terms, core.dtype) * magnitude))
        & k.isfinite(magnitude)
    )


def _spider_variance(parts, identity_weight):
    rows, cols, weights, rank, shape = parts[0].spokes
    d = parts[1].diagonal
    if rows is None:
        factors = cols
        if parts[2:]:
            factors = tuple(
                q.apply_h(f.conj()).conj() for q, f in zip(parts[2:], factors, strict=True)
            )
        if weights is not None:
            d = d * k.real(weights.conj() * weights)
        squares = tuple(k.real(f.conj() * f) for f in factors)
        return star_action(squares, None, None, rank, (prod(f.shape[0] for f in factors), rank), d)
    squares = tuple(k.real(f.conj() * f) for f in rows)
    if identity_weight:
        values = reduce(mul, (k.sum(s, axis=0) for s in squares))
    else:
        values = star_action(None, squares, None, rank, (rank, shape[0]), d)
    return values if weights is None else values * k.real(weights.conj() * weights)


def _atom(node, bindings, like):
    sig, kind, key = node.signature, node.kind, node.key
    n = sig.dom.size
    xp = array_namespace(like)
    if kind == "status":
        code = xp.asarray(bindings[key], dtype=xp.int32, device=getattr(like, "device", None))
        worst = xp.max(code) if prod(code.shape) else k.zeros((), like=like, dtype=np.int32)
        return _dense(sig, worst)
    if kind == "key":
        return bindings[key]
    if kind == "axis_order":
        return key
    if kind == "scalar":
        return _dense(sig, xp.asarray(key, device=getattr(like, "device", None)))
    if kind in ("fourier", "fourier_adjoint"):
        return _Map(
            sig,
            like,
            lambda x: k.fft(x, inverse=kind == "fourier_adjoint"),
            adjoint=lambda x: k.fft(x, inverse=kind == "fourier"),
            fourier_basis=True,
        )
    if kind in ("identity", "zero") and sig.dom == sig.cod:
        fn = k.ones if kind == "identity" else k.zeros
        return _diag(sig, fn((n,), like=like, dtype=canonical_dtype(like)))
    if kind == "zero":
        return _Map(
            sig,
            like,
            lambda x: k.zeros((sig.cod.size, x.shape[1]), like=x, dtype=canonical_dtype(x)),
        )
    if kind == "diagonal" and isinstance(key, tuple) and key[:1] == ("spider",):
        value = _wire(key[2], bindings, xp)
    else:
        value = bindings[key]
    if kind == "circulant_column" and isinstance(value, Circulant):
        column = value.column
        if value.orientation in ("adjoint", "transpose"):
            column = k.concatenate((column[:1], k.flip(column[1:], axis=0)))
        value = column.conj() if value.orientation in ("adjoint", "conjugate") else column
    if kind == "circulant" and not isinstance(value, Operator):
        value = Circulant(xp.asarray(value))
    if isinstance(value, (Dense, Orthonormal)):
        value = value.oriented(value.matrix)
    if isinstance(value, Diagonal):
        value = (
            value.values.conj() if value.orientation in ("adjoint", "conjugate") else value.values
        )
    elif isinstance(value, Operator) and dict(node.meta).get("bandwidth") == (0, 0):
        value = value.matvec(k.ones((n,), like=like, dtype=value.dtype or "real"))
    if kind == "triangular":
        meta = dict(node.meta)
        lower = meta.get("triangular_axis", (0, "lower" if meta.get("lower", True) else "upper"))[1]
        a = value.entries() if isinstance(value, Triangular) else xp.asarray(value)
        a = k.tril(a) if lower == "lower" else k.triu(a)
        v = _dense(sig, a)
        v.solve = lambda x: k.solve_triangular(a, x, lower=lower == "lower")
        v.determinant = lambda: _det_pivots(k.diagonal(a))
        v.status = _status(k.all(k.isfinite(a)))
        return v
    if isinstance(value, Operator):
        v = _Map(sig, like, value.matvec, adjoint=value.H.matvec, norm_bound=value.norm_bound)
        if isinstance(value, Selection):
            v.status = value.index_status()
        elif isinstance(inverse := value.explicit_inverse(), Banded):
            pivots, off = inverse.bands
            v.status = _status(k.all((pivots != 0) & k.isfinite(pivots)) & k.all(k.isfinite(off)))
        return v
    a = xp.asarray(value)
    meta = dict(node.meta)
    if kind == "diagonal" or meta.get("bandwidth") == (0, 0):
        d = a.reshape((n,)) if prod(a.shape) == n else k.diagonal(a.reshape((n, n)))
        v = _diag(sig, d)
        if meta.get("positive_definite"):
            valid = k.all((k.real(d) > 0) & (k.imag(d) == 0))
            v.status = k.maximum(v.status, _status(valid | ~k.all(k.isfinite(d)), Status.VIOLATED))
        return v
    if a.shape != sig.cod.shape + sig.dom.shape:
        raise ValueError(
            f"Binding {key!r} has shape {a.shape}, expected {sig.cod.shape + sig.dom.shape}"
        )
    v = _dense(sig, a)
    v.hermitian = (
        kind in ("hermitian", "positive_definite")
        or meta.get("hermitian", False)
        or meta.get("positive_definite", False)
    )
    return v


def _complex(a):
    return k.astype(a, dtype=np.promote_types(canonical_dtype(a), np.complex64))


def _real_result(a, *sources):
    return a if any(canonical_dtype(s).kind == "c" for s in sources) else k.real(a)


def _eye(a):
    return array_namespace(a).eye(a.shape[0], dtype=a.dtype, device=getattr(a, "device", None))


def _hermitian_status(a):
    finite = k.all(k.isfinite(a))
    symmetric = _magnitude(a - _h(a)) <= checks.tolerance(len(a), a.dtype) * _magnitude(a)
    return k.maximum(_status(finite), _status(symmetric | ~finite, Status.VIOLATED))


def _factor(form, op):
    a = _inexact(op.matrix)
    sig = op.sig
    if form == "cholesky":
        lower = k.cholesky(a)
        d = k.diagonal(lower)

        def solve(x):
            y = k.solve_triangular(lower, x, lower=True)
            return k.solve_triangular(lower, y, lower=True, orientation="adjoint")

        def det():
            return k.ones((), dtype=canonical_dtype(a), like=a), 2 * k.sum(k.log(k.real(d)))

        finite = k.all(k.isfinite(a))
        pd = k.all(k.isfinite(d) & (k.real(d) > 0))
        status = k.maximum(_hermitian_status(a), _status(pd | ~finite, Status.VIOLATED))
        return _Map(sig, a, op.action, solve, det, status=status, cholesky=lower)
    if form == "lu":
        lu, pivots = k.lu(a)
        d = k.diagonal(lu)
        permutation = k.pivots_to_permutation(pivots)

        def solve(x):
            y = k.solve_triangular(lu, k.gather(x, permutation), lower=True, unit=True)
            return k.solve_triangular(lu, y, lower=False)

        def det():
            phase, log = _det_pivots(d)
            swaps = k.sum(k.astype(pivots != k.arange(pivots, n=len(pivots)), dtype=np.int32))
            return (1 - 2 * (swaps % 2)) * phase, log

        return _Map(
            sig, a, op.action, solve, det, status=_status(checks.resolved(d, _magnitude(a)))
        )
    if form == "qr":
        q, r = k.qr(a)

        def solve(x):
            return k.solve_triangular(r, k.matmul(_h(q), x), lower=False)

        def det():
            phase, log = _det_pivots(k.diagonal(r))
            return array_namespace(q).linalg.slogdet(q)[0] * phase, log

        v = _Map(sig, a, op.action, solve, det)
        if sig.dom == sig.cod:
            v.status = _status(checks.resolved(k.diagonal(r), _magnitude(a)))
        return v
    if form == "eigh":
        d, q = k.eigh(a)

        def solve(x):
            return k.matmul(q, k.matmul(_h(q), x) / d[:, None])

        return _Map(
            sig,
            a,
            op.action,
            solve,
            lambda: _det_pivots(d),
            status=k.maximum(_hermitian_status(a), _status(k.all(k.isfinite(d)))),
        )
    t, q, status = k.schur(_complex(a))

    def solve(x):
        z = k.solve_triangular(t, k.matmul(_h(q), x), lower=False)
        return _real_result(k.matmul(q, z), a, x)

    return _Map(
        sig, a, op.action, solve, lambda: _det_pivots(k.diagonal(t)), schur=(t, q), status=status
    )


def _triangular_sqrt(t):
    """Principal triangular square root by superdiagonal substitution."""
    xp = array_namespace(t)
    n = len(t)
    d = xp.sqrt(k.diagonal(t))
    s = xp.diag(d)
    for gap in range(1, n):
        count = n - gap
        rows = k.arange(t, n=count)
        cross = k.sum(s[:count] * s.T[gap:], axis=1)
        numerator = t[rows, rows + gap] - cross
        den = d[:count] + d[gap:]
        entries = numerator / k.where((den == 0) & (numerator == 0), 1, den)
        s = s + k.scatter_add(entries, rows * (n + 1) + gap, n=n * n).reshape(t.shape)
    return s


def _function_domain(function, d):
    finite = k.all(k.isfinite(d))
    real = k.real(d)
    if function.domain == "complex":
        allowed = k.all(d != 0) if function.name == "power" and function.exponent < 0 else finite
    else:
        on_axis = k.abs(k.imag(d)) <= checks.tolerance(len(d), d.dtype) * _magnitude(d)
        allowed = k.all(on_axis & (real > 0 if function.domain == "positive" else real >= 0))
    return k.maximum(_status(finite), _status(allowed | ~finite, Status.VIOLATED))


def _triangular_function(function, t):
    if function.name == "sqrt":
        return _triangular_sqrt(t)
    # Inverse scaling and squaring brings the nonzero roots close to one.
    # The resolvent integrals also apply to repeated roots and Jordan blocks.
    s = t
    steps = 8
    for _ in range(steps):
        s = _triangular_sqrt(s)
    eye = _eye(t)
    if function.name == "log":
        z = s - eye
        roots, weights = np.polynomial.legendre.leggauss(12)
        f = (
            sum(
                float(w) / 2 * k.solve_triangular(eye + float((r + 1) / 2) * z, z, lower=False)
                for r, w in zip(roots, weights, strict=True)
            )
            * 2**steps
        )
    else:
        from scipy.special import roots_jacobi

        # Stieltjes integral for the fractional part. A semisimple zero
        # eigenvalue contributes zero without taking its logarithm.
        p = function.exponent
        integer = int(np.floor(p))
        fraction = p - integer
        # SciPy's recurrence evaluates an unused 0/0 at the first Jacobi node.
        with np.errstate(invalid="ignore"):
            roots, weights = roots_jacobi(12, -fraction, fraction - 1)
        f = sum(
            float(w)
            * k.solve_triangular(float((r + 1) / 2) * eye + float((1 - r) / 2) * s, s, lower=False)
            for r, w in zip(roots, weights / weights.sum(), strict=True)
        )
        if integer < 0:
            s = k.solve_triangular(s, eye, lower=False)
        f = f @ array_namespace(s).linalg.matrix_power(s, abs(integer))
        for _ in range(steps):
            f = f @ f
    # Scalar evaluation avoids cancellation in the diagonal after scaling.
    return f + array_namespace(t).diag(function.scalar(k.diagonal(t)) - k.diagonal(f))


def _function(node, op):
    function = MatrixFunction(node.name, *node.params)
    if op.diagonal is not None:
        d = _inexact(op.diagonal)
        v = _diag(node.signature, function.scalar(d))
        v.status = k.maximum(v.status, _function_domain(function, d))
        return v
    a = _inexact(op.matrix)
    if function.name == "exp":
        return _dense(node.signature, kron_axis_exponential(a))
    if function.name == "power" and float(function.exponent).is_integer():
        p = int(function.exponent)
        if p < 0:
            inverse = _factor("lu", op)
            value = inverse.solve(_eye(a))
            v = _dense(node.signature, array_namespace(a).linalg.matrix_power(value, -p))
            v.status = inverse.status
            return v
        return _dense(node.signature, array_namespace(a).linalg.matrix_power(a, p))
    if op.hermitian:
        d, q = k.eigh(a)
        v = _dense(node.signature, k.matmul(q * function.scalar(d), _h(q)))
        v.status = k.maximum(_hermitian_status(a), _function_domain(function, d))
        return v
    t, q, status = k.schur(_complex(a))
    f = _triangular_function(function, t)
    v = _dense(node.signature, _real_result(k.matmul(k.matmul(q, f), _h(q)), a))
    v.status = k.maximum(status, _function_domain(function, k.diagonal(t)))
    return v


def _inverse(op, strategy):
    if strategy == "diagonal inverse":
        d = op.diagonal
        v = _diag(op.sig, 1 / k.where((d != 0) & k.isfinite(d), _inexact(d), float("nan")))
        v.real_fourier = op.real_fourier
    elif strategy == "dense inverse":
        solver = _factor("lu", op)
        v = _dense(op.sig, solver.solve(_eye(solver.like)))
        v.status = solver.status
    else:
        v = _Map(op.sig, op.like, op.solve, op.action)
    v.forward = op.action
    return v


def _sum(node, parts, strategy, like):
    sig = node.signature
    weights = [w for w, _ in node.terms]

    def combine(values):
        return sum(w * a for w, a in zip(weights, values, strict=True))

    if strategy == "diagonal sum":
        d = (
            combine(p.diagonal for p in parts)
            if parts
            else k.zeros((sig.dom.size,), like=like, dtype=canonical_dtype(like))
        )
        v = _diag(sig, d)
        v.real_fourier = all(p.real_fourier for p in parts) and all(
            complex(w).imag == 0 for w in weights
        )
        return v
    if strategy == "sum":
        a = (
            combine(p.matrix for p in parts)
            if parts
            else k.zeros((sig.cod.size, sig.dom.size), like=like, dtype=canonical_dtype(like))
        )
        return _dense(sig, a)
    if not parts:
        return _Map(
            sig,
            like,
            lambda x: k.zeros((sig.cod.size, x.shape[1]), like=x, dtype=canonical_dtype(x)),
        )
    return _Map(sig, like, lambda x: combine(p.action(x) for p in parts))


def _block(node, parts, strategy, like):
    if not parts:
        return _dense(node.signature, k.zeros((0, 0), like=like, dtype=canonical_dtype(like)))
    cuts = np.cumsum([0] + [p.sig.dom.size for p in parts]).tolist()

    def action(x):
        return k.concatenate(
            tuple(p.action(x[i:j]) for p, i, j in zip(parts, cuts[:-1], cuts[1:], strict=True)),
            axis=0,
        )

    v = _Map(node.signature, like, action)
    if strategy == "direct sum array":
        rows = [
            k.pad(p.matrix.T, before=i, after=cuts[-1] - j).T
            for p, i, j in zip(parts, cuts[:-1], cuts[1:], strict=True)
        ]
        return _dense(node.signature, k.concatenate(tuple(rows), axis=0))
    return v


def _sylvester(form, sig, parts):
    product = form == "shifted_kron_schur"
    shift = parts[0].tensor
    axes = parts[2:] if product else parts[1:]
    weight = parts[1].tensor if product else 1
    cores, bases = zip(*(a.schur for a in axes), strict=True)
    cores = (weight * cores[0], *cores[1:])
    rotations = [_dense(a.sig, q) for a, q in zip(axes, bases, strict=True)]

    def solve(x):
        z = _modes(rotations, x, "apply_h")
        y, valid = kron_multi_triangular(z, shift, *cores, product=product)
        return _real_result(
            _modes(rotations, k.where(valid, y, float("nan"))),
            x,
            shift,
            *(a.like for a in parts[1:]),
        )

    def action(x):
        if product:
            return shift * x + weight * _modes(axes, x)
        shape = tuple(a.sig.cod.size for a in axes) + (x.shape[1],)
        b = x.reshape(shape)
        return shift * x + sum(
            _axis_action(a.action, b, i, shape[i]).reshape(x.shape) for i, a in enumerate(axes)
        )

    def det():
        d = k.diagonal(cores[0])
        for t in cores[1:]:
            other = k.diagonal(t)
            d = (d[:, None] * other if product else d[:, None] + other).reshape((-1,))
        return _det_pivots(d + shift)

    return _Map(sig, axes[0].like, action, solve, det)


def _det_answer(sig, sign, log, signed):
    if signed:
        return _dense(sig, _stack((sign, log)))
    v = _dense(sig, k.real(log))
    valid = k.abs(sign - 1) <= checks.tolerance(1, sign.dtype, c=64)
    resolved = k.isfinite(sign) & (sign != 0)
    v.status = k.maximum(_status(resolved), _status(valid | ~resolved, Status.VIOLATED))
    return v


def _factored(node, parts, strategy, like):
    sig, form = node.signature, node.form
    if form == "kron_parts" and not parts:
        return _diag(sig, k.ones((1,), like=like, dtype=canonical_dtype(like)))
    a = parts[0]
    if form == "with_status":
        status = a.status
        for part in parts[1:]:
            status = k.maximum(status, part.tensor)
        return replace(a, status=status)
    if form == "spider_normal":
        return _Map(sig, a.like, normal_action(*a.spokes))
    if form in ("spider_norm", "spider_trace"):
        squared, status = _spider_squared(a.spokes)
        value = (
            k.sqrt(k.maximum(squared, 0))
            if form == "spider_norm"
            else k.astype(squared, dtype=canonical_dtype(a.like))
        )
        result = _dense(sig, value)
        result.status = status
        return result
    if form == "spider_variance":
        values = _spider_variance(parts, strategy == "spider row norms")
        dtype = promote_dtypes(*(canonical_dtype(p.like) for p in parts))
        return _dense(sig, k.astype(values, dtype=dtype))
    if form == "checked_identity":
        return _diag(sig, k.ones((sig.cod.size,), like=like, dtype=canonical_dtype(like)))
    if form == "sample_update":
        # In whitened coordinates the covariance differs from identity only
        # on range(U). Factor its restriction there and check the complement.
        base, left, right, key = parts
        key = key.tensor if isinstance(key, _Map) else key
        d = k.sqrt(k.real(base.diagonal))
        q, r = k.qr(left.matrix / d[:, None])
        update = r @ (right.matrix / d[None, :])
        small = update @ q
        tol = checks.tolerance(len(d), d.dtype)
        symmetric = _magnitude(update - small @ _h(q)) <= tol * (1 + _magnitude(update))
        chol = _factor(
            "cholesky", _dense(Signature(left.sig.dom, left.sig.dom), _eye(small) + small)
        )
        z = k.normal(
            key,
            shape=(len(d), *sig.dom.shape),
            dtype=working_dtype(
                canonical_dtype(left.like), canonical_dtype(right.like), canonical_dtype(d)
            ),
        ).reshape((len(d), sig.dom.size))
        thin = _h(q) @ z
        draw = _dense(sig, d[:, None] * (z + q @ (chol.cholesky @ thin - thin)))
        draw.status = k.maximum(chol.status, _status(symmetric, Status.VIOLATED))
        return draw
    if form == "scale":
        scale, op = a.tensor, parts[1]
        return _Map(sig, op.like, lambda x: scale * op.action(x))
    if form == "reshape":
        return replace(a, sig=sig)
    if form in ("real", "imag"):
        component = k.real if form == "real" else k.imag
        return _dense(sig, component(a.matrix))
    if form == "quadratic":
        rhs, image = parts
        v = _dense(sig, k.sum(rhs.matrix.conj() * image.matrix, axis=0))
        v.per_column = True
        v.error = image.error
        v.iterations = image.iterations
        return v
    if form in ("lu", "qr", "cholesky", "schur", "eigh"):
        v = _factor(form, a)
        v.norm_bound = a.norm_bound or (lambda matrix=v.like: _matrix_bound(matrix))
        return v
    if form == "fourier_spectrum":
        v = _diag(sig, k.fft(a.tensor) * sig.dom.size**0.5)
        v.real_fourier = canonical_dtype(a.like).kind != "c"
        return v
    if form in ("basis", "fft_diag"):
        q, middle = parts

        def basis(fn, x):
            result = q.action(fn(q.apply_h(x)))
            return _real_result(result, x) if q.fourier_basis and middle.real_fourier else result

        v = _Map(
            sig,
            middle.like,
            lambda x: basis(middle.action, x),
            lambda x: basis(middle.solve, x),
            middle.determinant,
        )
        if middle.forward is not None:
            v.forward = lambda x: basis(middle.forward, x)
        return v
    if form == "product":
        if strategy == "diagonal product":
            v = _diag(sig, reduce(mul, (p.diagonal for p in parts)))
            v.real_fourier = all(p.real_fourier for p in parts)
            return v

        def action(x):
            for p in reversed(parts):
                x = p.action(x)
            return x

        return _Map(sig, like, action)
    if form == "kron_parts":
        v = _Map(sig, like, lambda x: _modes(parts, x), lambda x: _modes(parts, x, "solve"))
        if all(p.forward for p in parts):
            v.forward = lambda x: _modes(parts, x, "forward")
        return v
    if form == "permuted_kron":
        op, order = parts
        reverse = tuple(np.argsort(order))

        def permute(fn, x):
            cols = x.shape[1]

            def reindex(v, shape, perm):
                return (
                    array_namespace(v)
                    .permute_dims(v.reshape((*shape, cols)), (*perm, len(shape)))
                    .reshape((prod(shape), cols))
                )

            return reindex(fn(reindex(x, sig.dom.shape, order)), op.sig.cod.shape, reverse)

        v = _Map(sig, op.like, lambda x: permute(op.action, x), lambda x: permute(op.solve, x))
        if op.forward:
            v.forward = lambda x: permute(op.forward, x)
        return v
    if form == "solve_columns":
        if strategy == "solve after action":
            rhs = parts[1]
            return _Map(sig, a.like, lambda x: a.solve(rhs.action(x)), rhs=rhs)
        v = _dense(sig, a.solve(parts[1].matrix))
        v.rhs = parts[1]
        return v
    if form == "capacitance":
        if strategy == "stream capacitance columns":
            n = sig.dom.size
            grid = k.arange(like, n=n)
            cols = [
                a.action(parts[1].action(k.astype(grid == j, dtype=canonical_dtype(like))[:, None]))
                for j in range(n)
            ]
            v = (
                k.concatenate(tuple(cols), axis=1)
                if n
                else k.zeros((0, 0), like=like, dtype=canonical_dtype(like))
            )
        else:
            v = a.action(parts[1].matrix)
        return _dense(
            sig,
            v
            + array_namespace(v).eye(
                sig.dom.size, dtype=v.dtype, device=getattr(v, "device", None)
            ),
        )
    if form == "woodbury":
        base, left, core, right = parts

        def action(y):
            z = base.solve(y)
            return z - left.action(core.solve(right.action(z)))

        return _Map(
            sig, like, action, forward=lambda x: base.action(x) + left.rhs.action(right.action(x))
        )
    if form in ("slogdet_lemma", "logdet_lemma", "kron_slogdet", "kron_logdet"):
        if form.startswith("kron"):
            count = len(parts) // 2
            terms = [
                (p.tensor, w.tensor) for p, w in zip(parts[:count], parts[count:], strict=True)
            ]
        else:
            terms = [(p.tensor, 1) for p in parts]
        phase = reduce(mul, (p[0] ** w for p, w in terms))
        log = sum(k.real(p[1]) * w for p, w in terms)
        return _det_answer(sig, phase, log, "slogdet" in form)
    if form == "eigenvalue_products":
        d = a.tensor.reshape((-1,))
        for part in parts[1:]:
            d = (d[:, None] * part.matrix[:, 0]).reshape((-1,))
        return _dense(sig, d)
    if form in ("sylvester_schur", "shifted_kron_schur"):
        return _sylvester(form, sig, parts)
    if form == "inverse_diagonal":
        grid = k.arange(a.like, n=a.sig.dom.size)
        d = [
            a.solve(k.astype(grid == j, dtype=canonical_dtype(a.like))[:, None])[j, 0]
            for j in range(len(grid))
        ]
        return _dense(sig, _stack(d) if d else grid)
    if form == "tucker":

        def action(x):
            return _modes(parts[1:], a.action(x))

        v = _Map(sig, like, action)
        modes = parts[1:]
        if modes and all(part.equation for part in modes):
            original, rhs = zip(*(part.equation for part in modes), strict=True)

            def verify(result):
                _verify(result, _modes(original, result.matrix), _modes(rhs, a.matrix))

            v.verify_root = verify
        return v
    raise ValueError(f"Unknown factored representation {form!r}")


def _verify(v, image, rhs, norm=None):
    v.error = checks.backward_error(image, v.matrix, rhs, norm)
    v.status = k.maximum(
        v.status, _status(v.error <= checks.tolerance(v.sig.cod.size, v.matrix.dtype))
    )
    v.per_column = True


def _permutation_query(op, kind, offset):
    dims, axes = op.permutation
    n = prod(dims)
    if kind == "eigvals":
        # A permutation cycle of length m contributes all m-th roots of unity.
        indices = np.arange(n).reshape(dims).transpose(axes).ravel()
        visited = np.zeros(n, dtype=bool)
        roots = []
        for i in range(n):
            if visited[i]:
                continue
            length = 0
            while not visited[i]:
                visited[i] = True
                i = indices[i]
                length += 1
            roots.extend(np.exp((2j * np.pi / length) * np.arange(length)))
        xp = array_namespace(op.like)
        dtype = getattr(xp, np.promote_types(canonical_dtype(op.like), np.complex64).name)
        value = xp.asarray(roots, dtype=dtype, device=getattr(op.like, "device", None))
        return _dense(Signature(cod=op.sig.cod), value)
    offset = offset or 0
    rows = k.arange(op.like, n=max(n - abs(offset), 0)) + max(-offset, 0)
    columns = op.action(k.arange(op.like, n=n)[:, None])[:, 0]
    d = k.astype(k.gather(columns, rows) == rows + offset, dtype=canonical_dtype(op.like))
    if kind == "trace":
        return _dense(Signature(), k.sum(d))
    return _dense(Signature(cod=Space((Axis(d.shape[0]),))), d)


def _query(node, parts, strategy, check):
    op = parts[0]
    sig = op.sig
    kind = node.kind
    if kind in ("apply", "solve"):
        rhs = parts[1]
        b = rhs.matrix
        out = Signature(rhs.sig.dom, sig.cod if kind == "apply" else sig.dom)
        status, iterations = 0, None
        if strategy in ("cg", "gmres"):
            b = k.astype(b, dtype=working_dtype(canonical_dtype(b), canonical_dtype(op.like)))
            n = sig.dom.size
            options = dict(atol=0.0, rtol=checks.tolerance(n, b.dtype), max_iterations=n)
            solver = "conjugate_gradient" if strategy == "cg" else "gmres"
            if strategy == "gmres":
                options["restart"] = max(n, 1)
            ok = k.zeros((), like=b, dtype=np.int32)

            def action(x):
                return op.action(x[:, None])[:, 0], ok

            x, converged, iterations, status = backend_of(b).kernels[solver](action, b, **options)
            status = k.maximum(status, _status(converged, Status.NOT_CONVERGED))
        else:
            x = op.solve(b) if kind == "solve" else op.action(b)
        v = _dense(out, x)
        v.per_column = True
        v.status, v.iterations = status, iterations
        forward = op.action if kind == "solve" else op.forward
        if check and forward is not None:
            bound = op.norm_bound() if kind == "solve" and op.norm_bound else None
            _verify(v, forward(x), b, bound)
            v.equation = (op if kind == "solve" else _Map(op.sig, op.like, forward), rhs)
        return v
    if strategy.startswith("permutation "):
        return _permutation_query(op, kind, node.parameter)
    if kind == "offset_diagonal":
        d = array_namespace(op.like).diagonal(op.matrix, offset=node.parameter)
        return _dense(Signature(cod=Space((Axis(d.shape[0]),))), d)
    if kind == "contract":
        return _dense(sig, op.matrix)
    if kind in ("trace", "diagonal", "eigvals"):
        d = op.diagonal
        if d is None:
            if kind == "eigvals":
                if strategy == "Hermitian eigvals":
                    a = _inexact(op.matrix)
                    v = _dense(Signature(cod=sig.cod), array_namespace(a).linalg.eigvalsh(a))
                    v.status = _hermitian_status(a)
                    return v
                t, _, status = k.schur(_complex(op.matrix))
                v = _dense(Signature(cod=sig.cod), k.diagonal(t))
                v.status = status
                return v
            d = k.diagonal(op.matrix)
        if kind == "trace":
            return _dense(Signature(), k.sum(d))
        return _dense(Signature(cod=sig.cod), d)
    if kind in ("logdet", "slogdet"):
        if strategy == "positive diagonal logdet":
            d = op.diagonal
            valid = k.all((k.real(d) > 0) & (k.imag(d) == 0))
            result = _dense(Signature(), k.sum(k.log(k.real(_inexact(d)))))
            result.status = _status(valid | ~k.all(k.isfinite(d)), Status.VIOLATED)
            return result
        if strategy == "Cholesky logdet" or op.determinant is None:
            factor = _factor("cholesky" if kind == "logdet" else "lu", op)
        else:
            factor = op
        phase, log = factor.determinant()
        signed = kind == "slogdet"
        out = Signature(cod=Space((Axis(2),))) if signed else Signature()
        v = _det_answer(out, phase, log, signed)
        if not isinstance(factor.status, int):
            v.status = k.maximum(v.status, factor.status)
        return v
    if kind == "sample":
        a = _factor("cholesky", op)
        if len(parts) == 2:
            key = parts[1].tensor if isinstance(parts[1], _Map) else parts[1]
        elif backend_of(op.like).name == "jax":
            from jax.random import key as make_key

            key = make_key(0)
        else:
            key = k.zeros((), like=op.like, dtype=np.int32)
        columns = Space((Axis(node.parameter),)) if node.parameter is not None else Space()
        z = k.normal(
            key, shape=(sig.cod.size, *columns.shape), dtype=working_dtype(canonical_dtype(op.like))
        )
        v = _dense(Signature(columns, sig.cod), k.matmul(a.cholesky, z))
        v.status = a.status
        return v
    raise ValueError(f"Unknown query {kind!r}")


def _result(v, dtype=None):
    if v.verify_root is not None:
        v.verify_root(v)
    a = v.matrix
    finite = k.all(k.isfinite(a), axis=0 if v.per_column else None)
    if dtype is not None and dtype != canonical_dtype(a):
        a = k.astype(k.real(a) if dtype.kind != "c" else a, dtype=dtype)
        finite = finite & k.all(k.isfinite(a), axis=0 if v.per_column else None)
    status = k.maximum(v.status, _status(finite))
    missing = k.zeros((), dtype="real", like=a) + float("nan")
    invalid = (
        k.zeros((), dtype=canonical_dtype(a), like=a)
        if canonical_dtype(a).kind in "biu"
        else float("nan")
    )
    value = k.where(status == 0, a, invalid).reshape(v.sig.cod.shape + v.sig.dom.shape)
    shape = v.sig.dom.shape if v.per_column else ()
    status = status.reshape(shape)
    diagnostics = Diagnostics(
        backward_error=missing if v.error is None else v.error.reshape(shape),
        iterations=missing if v.iterations is None else v.iterations.reshape(shape),
        standard_error=missing,
        error_indicator=missing,
        residual_norm=missing,
        rhs_norm=missing,
        condition_estimate=missing,
    )
    return Result(value, status, diagnostics)


def _storage_dtype(node, inputs, bindings, default, strategy):
    """Scalar field of an unpromoted, directly constructed relational expression."""
    if isinstance(node, AtomNode):
        key = node.key
        if node.kind == "diagonal" and isinstance(key, tuple) and key[:1] == ("spider",):
            key = key[2][0]
        if node.kind in ("key", "status", "axis_order"):
            return None
        if node.kind == "scalar":
            return "complex" if isinstance(key, complex) else None
        value = bindings.get(key)
        return (
            value.dtype
            if isinstance(value, Operator)
            else canonical_dtype(value)
            if value is not None
            else None
        )
    if isinstance(node, HypergraphNode):
        inputs = [
            *inputs,
            *(canonical_dtype(bindings[w[0]]) for w in node.wire_weights if w is not None),
        ]
        if isinstance(node.scalar, complex):
            inputs.append("complex")
    elif isinstance(node, SumNode) and any(isinstance(w, complex) for w, _ in node.terms):
        inputs = [*inputs, "complex"]
    dtype = promote_dtypes(*inputs)
    if (
        isinstance(node, (InverseNode, FunctionNode))
        or isinstance(node, QueryNode)
        and node.kind in ("solve", "eigvals", "logdet", "slogdet", "sample")
    ):
        dtype = working_dtype(dtype)
    dtype = resolve_dtype(dtype, (), default)
    if isinstance(node, QueryNode):
        if node.kind == "eigvals" and strategy != "Hermitian eigvals":
            return np.promote_types(dtype, np.complex64)
        if node.kind == "logdet" or strategy == "Hermitian eigvals":
            return np.empty((), dtype=dtype).real.dtype
    if isinstance(node, FactoredNode) and node.form in (
        "real",
        "imag",
        "spider_norm",
        "kron_logdet",
        "logdet_lemma",
    ):
        return np.empty((), dtype=dtype).real.dtype
    return dtype


def execute(
    plan: ExtractedPlan, bindings: Mapping | None = None, *, check: bool | None = None
) -> tuple[Result, ...]:
    """Run a topologically ordered plan once, returning answers in requested root order.

    Bind atom and wire storage keys to arrays or Operator leaves. For a lifted
    OpenHypergraph pass the graph's storage mapping. Tensor outputs follow the
    signature (codomain axes then domain axes). A slogdet is its typed two-entry
    tensor [phase, log magnitude]. Multi-RHS solves have one status per column.
    check=False omits the optional solve residual while retaining factor and
    finiteness checks. Explicit results materialize their requested output.
    """
    bindings = {} if bindings is None else bindings
    keys, metadata_keys = [], []
    for node in plan.chosen.values():
        if isinstance(node, HypergraphNode):
            keys.extend(w[0] for w in node.wire_weights if w is not None)
        elif isinstance(node, AtomNode):
            key = node.key
            if node.kind == "diagonal" and isinstance(key, tuple) and key[:1] == ("spider",):
                key = key[2][0]
            if key in bindings:
                (metadata_keys if node.kind in ("key", "status") else keys).append(key)
    arrays = array_leaves(tuple(bindings[key] for key in dict.fromkeys(keys)))
    metadata = array_leaves(tuple(bindings[key] for key in dict.fromkeys(metadata_keys)))
    backend = backend_of(*arrays, *metadata)
    if check is None:
        check = plan._check
    original = bindings
    dtypes = {}
    if plan._working_dtype is not None:
        memo = {}

        def promote(_, x):
            dtype = canonical_dtype(x)
            if getattr(dtype, "kind", None) not in ("f", "c"):
                return x
            if id(x) not in memo:
                wider = promoted_working_dtype(dtype, plan._working_dtype)
                memo[id(x)] = k.astype(x, dtype=wider) if wider != dtype else x
            return memo[id(x)]

        if backend.name == "jax":
            import jax

            if not jax.config.x64_enabled and np.dtype(plan._working_dtype).name in (
                "float64",
                "complex128",
            ):
                raise PlanningError(
                    "execute",
                    "working_dtype",
                    ("requested working precision requires jax_enable_x64",),
                    ("enable jax_enable_x64 before planning",),
                )
        bindings = map_leaves(bindings, promote)
    source = next((a for a in arrays if hasattr(a, "dtype") and canonical_dtype(a) != "key"), None)
    dtype = canonical_dtype(source) if source is not None else backend.default_dtype
    if plan._working_dtype is not None:
        dtype = promoted_working_dtype(dtype, plan._working_dtype)
    like = k.ones(
        (), dtype=dtype, like=source if source is not None else next(iter(metadata), None)
    )
    values = {}
    for i, node in plan.chosen.items():
        args = [values[j] for j in children(node)]
        strategy = plan.strategies[i]
        if plan._working_dtype is not None and not plan._output_dtypes:
            dtypes[i] = _storage_dtype(
                node, [dtypes[j] for j in children(node)], original, backend.default_dtype, strategy
            )
        match node:
            case AtomNode():
                v = _atom(node, bindings, like)
            case HypergraphNode():
                if strategy == "boundary permutation":
                    v = _permutation(node, like)
                elif strategy == "spider action":
                    v = _spider_map(node, args, bindings, like)
                else:
                    v = _network(node, plan.contraction_trees[i], args, bindings, like)
            case InverseNode():
                v = _inverse(args[0], strategy)
            case FunctionNode():
                v = _function(node, args[0])
            case SumNode():
                v = _sum(node, args, strategy, like)
            case DirectSumNode():
                v = _block(node, args, strategy, like)
            case FactoredNode():
                v = _factored(node, args, strategy, like)
            case QueryNode():
                v = _query(node, args, strategy, check)
        if isinstance(v, _Map):
            for j, p in enumerate(args):
                if isinstance(p, _Map) and not isinstance(p.status, int):
                    inherited = p.status
                    if getattr(inherited, "ndim", 0) and not (
                        v.per_column
                        and (
                            j == 1
                            or isinstance(node, FactoredNode)
                            and node.form == "with_status"
                            and j == 0
                        )
                    ):
                        inherited = k.max(inherited) if prod(inherited.shape) else 0
                    v.status = k.maximum(v.status, inherited)
        values[i] = v
    # Public plans carry the declared query dtype. Lower-level plans resolve it from bindings.
    boundary = plan._output_dtypes or dtypes
    results = {i: _result(values[i], boundary.get(i)) for i in dict.fromkeys(plan.roots)}
    return tuple(results[i] for i in plan.roots)


def compile_plan(graph, roots, limits=Limits(), *, check=True):
    """Saturate and extract once. The returned callable accepts storage-key overrides.

    Bindings from add_hypergraph are captured at compile time. To differentiate
    or batch an input, pass its replacement array in the callable's mapping.
    """
    saturate(graph)
    plan = extract(graph, roots, limits, check=check)
    storage = dict(graph.storage)

    def run(bindings=None):
        return execute(plan, storage if bindings is None else storage | bindings, check=check)

    return run
