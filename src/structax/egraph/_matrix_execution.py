"""Stored matrix generators, decompositions and matrix functions."""

from __future__ import annotations

from math import prod

import numpy as np
from array_api_compat import array_namespace

from .. import checks
from .. import kernels as k
from ..backends import canonical_dtype
from ..kernels.kron_multi import kron_axis_exponential, kron_multi_triangular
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
from ..properties import hermitian, positive_definite
from ..result import Status
from ._linear_map import (
    ExecutableLinearMap,
    _axis_action,
    _dense,
    _det_pivots,
    _diag,
    _h,
    _inexact,
    _magnitude,
    _modes,
    _stack,
    _status,
)
from ._wire_execution import _wire


def _leaf(node, bindings, like):
    sig, kind, key = node.signature, node.kind, node.key
    n = sig.inputs.size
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
        return ExecutableLinearMap(
            sig,
            like,
            lambda x: k.fft(x, inverse=kind == "fourier_adjoint"),
            adjoint=lambda x: k.fft(x, inverse=kind == "fourier"),
            fourier_basis=True,
        )
    if kind in ("identity", "zero") and sig.inputs == sig.outputs:
        fn = k.ones if kind == "identity" else k.zeros
        return _diag(sig, fn((n,), like=like, dtype=canonical_dtype(like)))
    if kind == "zero":
        return ExecutableLinearMap(
            sig,
            like,
            lambda x: k.zeros((sig.outputs.size, x.shape[1]), like=x, dtype=canonical_dtype(x)),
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
        v = ExecutableLinearMap(
            sig, like, value.matvec, adjoint=value.H.matvec, norm_bound=value.norm_bound
        )
        if isinstance(value, Selection):
            v.status = value.index_status()
        elif isinstance(inverse := value.known_inverse(), Banded):
            pivots, off = inverse.bands
            v.status = _status(k.all((pivots != 0) & k.isfinite(pivots)) & k.all(k.isfinite(off)))
        return v
    a = xp.asarray(value)
    meta = dict(node.meta)
    if kind == "diagonal" or meta.get("bandwidth") == (0, 0):
        d = a.reshape((n,)) if prod(a.shape) == n else k.diagonal(a.reshape((n, n)))
        v = _diag(sig, d)
        if positive_definite in meta.get("properties", ()):
            valid = k.all((k.real(d) > 0) & (k.imag(d) == 0))
            v.status = k.maximum(v.status, _status(valid | ~k.all(k.isfinite(d)), Status.VIOLATED))
        return v
    if a.shape != sig.outputs.shape + sig.inputs.shape:
        raise ValueError(
            f"Binding {key!r} has shape {a.shape}, expected {sig.outputs.shape + sig.inputs.shape}"
        )
    v = _dense(sig, a)
    v.hermitian = hermitian in meta.get("properties", ())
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
        return ExecutableLinearMap(sig, a, op.action, solve, det, status=status, cholesky=lower)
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

        return ExecutableLinearMap(
            sig, a, op.action, solve, det, status=_status(checks.resolved(d, _magnitude(a)))
        )
    if form == "qr":
        q, r = k.qr(a)

        def solve(x):
            return k.solve_triangular(r, k.matmul(_h(q), x), lower=False)

        def det():
            phase, log = _det_pivots(k.diagonal(r))
            return array_namespace(q).linalg.slogdet(q)[0] * phase, log

        v = ExecutableLinearMap(sig, a, op.action, solve, det)
        if sig.inputs == sig.outputs:
            v.status = _status(checks.resolved(k.diagonal(r), _magnitude(a)))
        return v
    if form == "eigh":
        d, q = k.eigh(a)

        def solve(x):
            return k.matmul(q, k.matmul(_h(q), x) / d[:, None])

        return ExecutableLinearMap(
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

    return ExecutableLinearMap(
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
        v = ExecutableLinearMap(op.sig, op.like, op.solve, op.action)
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
            else k.zeros((sig.inputs.size,), like=like, dtype=canonical_dtype(like))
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
            else k.zeros(
                (sig.outputs.size, sig.inputs.size), like=like, dtype=canonical_dtype(like)
            )
        )
        return _dense(sig, a)
    if not parts:
        return ExecutableLinearMap(
            sig,
            like,
            lambda x: k.zeros((sig.outputs.size, x.shape[1]), like=x, dtype=canonical_dtype(x)),
        )
    return ExecutableLinearMap(sig, like, lambda x: combine(p.action(x) for p in parts))


def _block(node, parts, strategy, like):
    if not parts:
        return _dense(node.signature, k.zeros((0, 0), like=like, dtype=canonical_dtype(like)))
    cuts = np.cumsum([0] + [p.sig.inputs.size for p in parts]).tolist()

    def action(x):
        return k.concatenate(
            tuple(p.action(x[i:j]) for p, i, j in zip(parts, cuts[:-1], cuts[1:], strict=True)),
            axis=0,
        )

    v = ExecutableLinearMap(node.signature, like, action)
    if strategy == "direct sum array":
        rows = [
            k.pad(p.matrix.T, before=i, after=cuts[-1] - j).T
            for p, i, j in zip(parts, cuts[:-1], cuts[1:], strict=True)
        ]
        return _dense(node.signature, k.concatenate(tuple(rows), axis=0))
    return v


def _sylvester(form, sig, parts):
    product = form == "shifted_kronecker_schur"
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
        shape = tuple(a.sig.outputs.size for a in axes) + (x.shape[1],)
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

    return ExecutableLinearMap(sig, axes[0].like, action, solve, det)


def _det_answer(sig, sign, log, signed):
    if signed:
        return _dense(sig, _stack((sign, log)))
    v = _dense(sig, k.real(log))
    valid = k.abs(sign - 1) <= checks.tolerance(1, sign.dtype, c=64)
    resolved = k.isfinite(sign) & (sign != 0)
    v.status = k.maximum(_status(resolved), _status(valid | ~resolved, Status.VIOLATED))
    return v
