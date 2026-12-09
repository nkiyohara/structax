"""Numerical actions of structured network operations."""

from __future__ import annotations

from dataclasses import replace
from functools import reduce
from math import prod
from operator import mul

import numpy as np
from array_api_compat import array_namespace

from .. import checks
from .. import kernels as k
from ..algebra import Signature
from ..algebra.star import apply_gram
from ..backends import canonical_dtype, working_dtype
from ..operators.helpers import promote_dtypes
from ..result import Status
from ._linear_map import (
    ExecutableLinearMap,
    _dense,
    _diag,
    _h,
    _magnitude,
    _matrix_bound,
    _modes,
    _stack,
    _status,
    _verify,
)
from ._matrix_execution import _det_answer, _eye, _factor, _real_result, _sylvester
from ._wire_execution import _wire_squared, _wire_variance
from .graph import FactorizationNode


def _factored(node, parts, strategy, like):
    sig = node.signature
    form = node.method if isinstance(node, FactorizationNode) else node.op
    if form == "kronecker" and not parts:
        return _diag(sig, k.ones((1,), like=like, dtype=canonical_dtype(like)))
    a = parts[0]
    if form == "with_status":
        status = a.status
        for part in parts[1:]:
            status = k.maximum(status, part.tensor)
        return replace(a, status=status)
    if form == "wire_normal":
        return ExecutableLinearMap(sig, a.like, apply_gram(*a.star_incidence))
    if form in ("wire_norm", "wire_trace"):
        squared, status = _wire_squared(a.star_incidence)
        value = (
            k.sqrt(k.maximum(squared, 0))
            if form == "wire_norm"
            else k.astype(squared, dtype=canonical_dtype(a.like))
        )
        result = _dense(sig, value)
        result.status = status
        return result
    if form == "wire_variance":
        values = _wire_variance(parts, strategy == "spider row norms")
        dtype = promote_dtypes(*(canonical_dtype(p.like) for p in parts))
        return _dense(sig, k.astype(values, dtype=dtype))
    if form == "checked_identity":
        return _diag(sig, k.ones((sig.outputs.size,), like=like, dtype=canonical_dtype(like)))
    if form == "sample_update":
        # In whitened coordinates the covariance differs from identity only
        # on range(U). TensorNode its restriction there and check the complement.
        base, left, right, key = parts
        key = key.tensor if isinstance(key, ExecutableLinearMap) else key
        d = k.sqrt(k.real(base.diagonal))
        q, r = k.qr(left.matrix / d[:, None])
        update = r @ (right.matrix / d[None, :])
        small = update @ q
        tol = checks.tolerance(len(d), d.dtype)
        symmetric = _magnitude(update - small @ _h(q)) <= tol * (1 + _magnitude(update))
        chol = _factor(
            "cholesky",
            _dense(Signature(inputs=left.sig.inputs, outputs=left.sig.inputs), _eye(small) + small),
        )
        z = k.normal(
            key,
            shape=(len(d), *sig.inputs.shape),
            dtype=working_dtype(
                canonical_dtype(left.like), canonical_dtype(right.like), canonical_dtype(d)
            ),
        ).reshape((len(d), sig.inputs.size))
        thin = _h(q) @ z
        draw = _dense(sig, d[:, None] * (z + q @ (chol.cholesky @ thin - thin)))
        draw.status = k.maximum(chol.status, _status(symmetric, Status.VIOLATED))
        return draw
    if form == "scale":
        scale, op = a.tensor, parts[1]
        return ExecutableLinearMap(sig, op.like, lambda x: scale * op.action(x))
    if form == "reshape":
        return replace(a, sig=sig)
    if form in ("real", "imag"):
        component = k.real if form == "real" else k.imag
        return _dense(sig, component(a.matrix))
    if form == "quadratic_form":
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
        v = _diag(sig, k.fft(a.tensor) * sig.inputs.size**0.5)
        v.real_fourier = canonical_dtype(a.like).kind != "c"
        return v
    if form in ("basis_congruence", "fourier_diagonalization"):
        q, middle = parts

        def basis(fn, x):
            result = q.action(fn(q.apply_h(x)))
            return _real_result(result, x) if q.fourier_basis and middle.real_fourier else result

        v = ExecutableLinearMap(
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

        return ExecutableLinearMap(sig, like, action)
    if form == "kronecker":
        v = ExecutableLinearMap(
            sig, like, lambda x: _modes(parts, x), lambda x: _modes(parts, x, "solve")
        )
        if all(p.forward for p in parts):
            v.forward = lambda x: _modes(parts, x, "forward")
        return v
    if form == "permuted_kronecker":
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

            return reindex(fn(reindex(x, sig.inputs.shape, order)), op.sig.outputs.shape, reverse)

        v = ExecutableLinearMap(
            sig, op.like, lambda x: permute(op.action, x), lambda x: permute(op.solve, x)
        )
        if op.forward:
            v.forward = lambda x: permute(op.forward, x)
        return v
    if form == "solve_columns":
        if strategy == "solve after action":
            rhs = parts[1]
            return ExecutableLinearMap(sig, a.like, lambda x: a.solve(rhs.action(x)), rhs=rhs)
        v = _dense(sig, a.solve(parts[1].matrix))
        v.rhs = parts[1]
        return v
    if form == "capacitance":
        if strategy == "stream capacitance columns":
            n = sig.inputs.size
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
                sig.inputs.size, dtype=v.dtype, device=getattr(v, "device", None)
            ),
        )
    if form == "woodbury":
        base, left, core, right = parts

        def action(y):
            z = base.solve(y)
            return z - left.action(core.solve(right.action(z)))

        return ExecutableLinearMap(
            sig, like, action, forward=lambda x: base.action(x) + left.rhs.action(right.action(x))
        )
    if form in ("slogdet_lemma", "logdet_lemma", "kronecker_slogdet", "kronecker_logdet"):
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
    if form in ("sylvester_schur", "shifted_kronecker_schur"):
        return _sylvester(form, sig, parts)
    if form == "inverse_diagonal":
        grid = k.arange(a.like, n=a.sig.inputs.size)
        d = [
            a.solve(k.astype(grid == j, dtype=canonical_dtype(a.like))[:, None])[j, 0]
            for j in range(len(grid))
        ]
        return _dense(sig, _stack(d) if d else grid)
    if form == "tucker":

        def action(x):
            return _modes(parts[1:], a.action(x))

        v = ExecutableLinearMap(sig, like, action)
        modes = parts[1:]
        if modes and all(part.equation for part in modes):
            original, rhs = zip(*(part.equation for part in modes), strict=True)

            def verify(result):
                _verify(result, _modes(original, result.matrix), _modes(rhs, a.matrix))

            v.verify_root = verify
        return v
    raise ValueError(f"Unknown factored representation {form!r}")
