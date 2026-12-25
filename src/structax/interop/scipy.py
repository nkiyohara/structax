"""SciPy sparse arrays and host NumPy ``LinearOperator`` bridges.

SciPy callbacks execute eagerly on host NumPy arrays. Use ``stx.use_backend("numpy")``
when wrapping and computing with a NumPy action, for example
``stx.compute(a @ x, limits=stx.Limits(max_dense_entries=0))``. These callbacks are neither
JAX-traceable nor differentiable; the selected backend receives their outputs.
"""

from dataclasses import dataclass, fields, replace
from typing import Protocol, TypeGuard

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import LinearOperator

from .. import kernels
from ..api import factor, plan
from ..api.defaults import default_rules
from ..backends import backend_key, by_name, canonical_dtype, register_kinds, use_backend
from ..families.block_banded import BlockBanded
from ..families.sparse.direct import StaticSparse, static_sparse
from ..fields import static
from ..limits import Limits, strict_bool
from ..operators import (
    Banded,
    BlockDiagonal,
    Diagonal,
    Factored,
    Identity,
    Inverse,
    Kronecker,
    Leaf,
    Linear,
    Operator,
    Permutation,
    Selection,
    Sparse,
    Sum,
    Zero,
    sparse,
)
from ..operators.helpers import promote_dtypes
from ..planner.structure import bind_inputs, separate_inputs
from ..properties import Property, assume
from ..queries import apply, solve
from ..rules import Rules


def _concrete(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().resolve_conj().resolve_neg().numpy()
    return np.array(value, copy=True)


class _SparseInput(Protocol):
    @property
    def ndim(self) -> int: ...
    def tocoo(self) -> sp.coo_array | sp.coo_matrix: ...


def _is_sparse(value: object) -> TypeGuard[_SparseInput]:
    return sp.issparse(value)


def from_scipy_sparse(
    matrix: sp.spmatrix | sp.sparray,
    *properties: Property,
    backend: str | None = None,
    static_pattern: bool = False,
) -> Operator:
    """Wrap a two-dimensional SciPy sparse matrix or array by its COO entries.

    Duplicate entries add. Pass promises as to `stx.sparse`. Values use the selected
    or ambient backend. Set `static_pattern=True` to build a
    `StaticSparse` operator for sparse direct plans.
    """
    if not _is_sparse(matrix):
        raise TypeError("from_scipy_sparse expects a SciPy sparse matrix or array")
    if matrix.ndim != 2:
        raise ValueError("from_scipy_sparse expects a two-dimensional sparse matrix or array")
    coo = matrix.tocoo()
    rows, cols = coo.shape
    backend = backend_key() if backend is None else backend
    asarray = by_name(backend).asarray
    if backend == "jax":
        import jax

        if not jax.config.x64_enabled:
            limit = np.iinfo(np.int32).max
            wide = (
                max(coo.shape) > limit + 1
                and max(coo.row.max(initial=0), coo.col.max(initial=0)) > limit
            )
            if jax.dtypes.canonicalize_dtype(coo.dtype) != coo.dtype or wide:
                raise ValueError(
                    "Enable JAX x64 or choose another backend to preserve SciPy values and indices"
                )
    if static_pattern:
        return static_sparse(
            asarray(coo.data),
            tuple(coo.row.tolist()),
            tuple(coo.col.tolist()),
            (rows, cols),
            *properties,
        )
    return sparse(asarray(coo.data), asarray(coo.row), asarray(coo.col), (rows, cols), *properties)


@dataclass(frozen=True, repr=False, eq=False, kw_only=True)
class _ScipyLinear(Linear):
    """A Linear leaf whose callback also accepts a whole matrix of columns."""

    output_backend: str = static()

    def matvec(self, x):
        if self.output_backend != "numpy" and backend_key() == "numpy":
            raise TypeError(
                f"This SciPy action returns {self.output_backend} arrays. "
                'For NumPy execution, use from_scipy_linear_operator(op, backend="numpy").'
            )
        conjugated = self.orientation in ("transpose", "conjugate")
        vector = kernels.conj(x) if conjugated else x
        function = self.adjoint if self.orientation in ("transpose", "adjoint") else self.function
        result = kernels.call(
            function,
            vector,
            shape=(self.shape[0], *x.shape[1:]),
            dtype=promote_dtypes(self.dtype, canonical_dtype(x)),
        )
        return kernels.conj(result) if conjugated else result


register_kinds(_ScipyLinear)


def from_scipy_linear_operator(
    op: LinearOperator, *properties: Property, backend: str | None = None
) -> Linear:
    """Wrap a SciPy action and its adjoint without forming its matrix.

    Both vectors and matrices use SciPy's corresponding native methods, including
    its column-wise fallback when no matrix method was supplied. Inputs are copied
    to host NumPy. The output backend is fixed at wrapping time and defaults
    to the ambient backend. For NumPy execution, wrap inside ``use_backend("numpy")``
    or pass ``backend="numpy"``. Missing SciPy adjoint methods
    raise ``NotImplementedError`` when requested, just as on the original operator.
    """
    if not isinstance(op, LinearOperator):
        raise TypeError("from_scipy_linear_operator expects a SciPy LinearOperator")
    backend = backend_key() if backend is None else backend
    convert = by_name(backend).asarray

    def forward(x):
        x = _concrete(x)
        return convert(op.matvec(x) if x.ndim == 1 else op.matmat(x))

    def adjoint(x):
        x = _concrete(x)
        return convert(op.rmatvec(x) if x.ndim == 1 else op.rmatmat(x))

    wrapped = _ScipyLinear(
        (), forward, op.shape, np.dtype(op.dtype), adjoint, output_backend=backend
    )
    return assume(wrapped, *properties)


def to_scipy_linear_operator(
    operator: Operator,
    *,
    rules: Rules | None = None,
    limits: Limits | None = None,
    verify_residuals: bool = True,
) -> LinearOperator:
    """Snapshot any plannable Structax operator as a host SciPy LinearOperator.

    Stored arrays (including saved factors) are copied to NumPy. Forward and adjoint
    vector plans and one-column matrix plans are prepared immediately; each new
    matrix width or input dtype gets a cached plan on first use. Factorizations
    required by inverse actions are saved once and reused. No dense conversion is
    requested: the planner respects ``limits`` (including ``Limits(max_dense_entries=0)``).
    Callbacks closed over by black-box operators must accept NumPy inputs.

    Non-OK results raise ``RuntimeError`` through ``Result.unwrap()``. SciPy solvers
    can use the result directly, including CG, GMRES, eigsh, svds and lsqr.
    """
    if not isinstance(operator, Operator):
        raise TypeError("to_scipy_linear_operator expects a Structax Operator")
    verify_residuals = strict_bool(verify_residuals)
    limits = Limits() if limits is None else limits
    rules = default_rules if rules is None else rules
    with use_backend("numpy"):
        structure, arrays = separate_inputs(operator, backend="numpy")
        current = bind_inputs(structure, tuple(_concrete(a) for a in arrays))
        current = _save_inverse_factors(current, limits, rules)
        dtype = kernels.resolve_dtype(current.dtype or "real", (), np.dtype("float64"))
        operators = (current, current.H)
        plans = {}

        def prepared(adjoint, shape, dtype):
            key = (adjoint, shape, np.dtype(dtype))
            if key not in plans:
                query = apply(operators[adjoint], np.zeros(shape, dtype=dtype))
                plans[key] = plan(
                    query, limits=limits, verify_residuals=verify_residuals, rules=rules
                )
            return plans[key]

        for adjoint, op in enumerate(operators):
            for shape in ((op.shape[1],), (op.shape[1], 1)):
                prepared(adjoint, shape, dtype)

    def action(x, adjoint=False):
        with use_backend("numpy"):
            x = _concrete(x)
            query = apply(operators[adjoint], x)
            return _concrete(prepared(adjoint, x.shape, x.dtype).results(query).unwrap())

    return LinearOperator(
        operator.shape,
        dtype=dtype,
        matvec=action,
        matmat=action,
        rmatvec=lambda x: action(x, True),
        rmatmat=lambda x: action(x, True),
    )


def _save_inverse_factors(operator, limits, rules):
    # Factor only inverse operands. Wrapping an already Factored expression again
    # can hide its saved forms, and ordinary applications need no factorization.
    memo = {}

    def visit(value):
        if isinstance(value, tuple):
            return tuple(visit(part) for part in value)
        if not isinstance(value, Operator) or isinstance(value, Factored):
            return value
        if id(value) not in memo:
            updated = replace(
                value,
                **{
                    item.name: visit(getattr(value, item.name))
                    for item in fields(value)
                    if not item.metadata.get("static")
                },
            )
            if isinstance(updated, Inverse) and not isinstance(updated.operand, Factored):
                saved = factor(
                    updated.operand,
                    for_queries=(solve, lambda a, x: solve(a.H, x)),
                    limits=limits,
                    rules=rules,
                )
                updated = replace(updated, operand=saved)
            memo[id(value)] = updated
        return memo[id(value)]

    return visit(operator)


_SparseOutput = sp.coo_array | sp.csr_array | sp.csc_array


def to_scipy_sparse(a: Operator, *, format: str = "coo") -> _SparseOutput:
    """Copy stored sparse structure to a SciPy array without forming a dense matrix.

    Supports Sparse, StaticSparse, Diagonal, Identity, Zero, Banded, Permutation,
    Selection, BlockDiagonal, BlockBanded, and sparse-convertible Kronecker and Sum
    expressions, in every orientation. Duplicate entries add. Torch tensors are
    detached and copied to the CPU. ``format`` is "coo", "csr" or "csc".
    """
    result: _SparseOutput
    if format not in ("coo", "csr", "csc"):
        raise ValueError('format must be "coo", "csr" or "csc"')
    if isinstance(a, BlockDiagonal):
        result = sp.block_diag([to_scipy_sparse(block) for block in a.blocks])
    elif isinstance(a, Kronecker):
        factors = iter(a.factors)
        result = to_scipy_sparse(next(factors))
        for part in factors:
            result = sp.kron(result, to_scipy_sparse(part), format="coo")
    elif isinstance(a, Sum):
        parts = [
            _concrete(w) * to_scipy_sparse(term) for w, term in zip(a.weights, a.terms, strict=True)
        ]
        result = parts[0]
        for part in parts[1:]:
            result = result + part
    elif isinstance(a, Leaf):
        result = _sparse_leaf(a)
        if a.orientation in ("transpose", "adjoint"):
            result = result.T
        if a.orientation in ("adjoint", "conjugate"):
            result = result.conj()
    else:
        raise _unsupported_sparse(a)
    coo = sp.coo_array(result)
    if format == "csr":
        return coo.tocsr()
    if format == "csc":
        return coo.tocsc()
    return coo


def _sparse_leaf(a):
    if isinstance(a, (Sparse, StaticSparse)):
        values, rows, cols = map(_concrete, (a.values, a.rows, a.cols))
        if isinstance(a, StaticSparse) and a.coalesce is not None:
            rows, cols = rows[list(a.coalesce)], cols[list(a.coalesce)]
        shape = a.shape[::-1] if a.orientation in ("transpose", "adjoint") else a.shape
        return sp.coo_array((values, (rows, cols)), shape=shape)
    if isinstance(a, Diagonal):
        return sp.diags_array(_concrete(a.values), shape=a.shape)
    if isinstance(a, Identity):
        return sp.eye_array(
            a.n, dtype=kernels.resolve_dtype(a.dtype or "real", (), np.dtype("float64"))
        )
    if isinstance(a, Zero):
        return sp.coo_array(
            a.size, dtype=kernels.resolve_dtype(a.dtype or "real", (), np.dtype("float64"))
        )
    if isinstance(a, Banded):
        return sp.diags_array(tuple(map(_concrete, a.bands)), offsets=a.offsets, shape=a.shape)
    if isinstance(a, (Permutation, Selection)):
        cols = _concrete(a.indices)
        rows = np.arange(len(cols))
        width = a.n if isinstance(a, Selection) else len(cols)
        return sp.coo_array(
            (
                np.ones(
                    len(cols),
                    dtype=kernels.resolve_dtype(a.dtype or "real", (), np.dtype("float64")),
                ),
                (rows, cols),
            ),
            shape=(len(cols), width),
        )
    if isinstance(a, BlockBanded):
        values, rows, cols = [], [], []
        p, q = a.bands[0].shape[1:]
        for band, offset in zip(a.bands, a.offsets, strict=True):
            band = _concrete(band)
            block, row, col = np.indices(band.shape)
            rows.append(((block + max(0, -offset)) * p + row).ravel())
            cols.append(((block + max(0, offset)) * q + col).ravel())
            values.append(band.ravel())
        return sp.coo_array(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=(a.blocks[0] * p, a.blocks[1] * q),
        )
    raise _unsupported_sparse(a)


def _unsupported_sparse(a):
    return TypeError(
        f"to_scipy_sparse cannot export {type(a).__name__} as stored sparse entries; "
        "use stx.to_dense(a) for dense conversion or to_scipy_linear_operator(a) for its action"
    )


__all__ = [
    "from_scipy_sparse",
    "to_scipy_sparse",
    "from_scipy_linear_operator",
    "to_scipy_linear_operator",
]
