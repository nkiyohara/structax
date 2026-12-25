"""QueryTree: the quantities you can ask of an operator.

A query is lazy. `stx.logdet(K)` is the statement "the log determinant of K", and
`stx.compute` answers it. Asking several queries together lets them share their work.

A solve is an application of `inv(K)`, and `diagonal(inv(K))` gives the inverse diagonal.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields
from math import isfinite
from numbers import Real
from operator import index
from typing import Any, Literal

import numpy as np

from .backends import (
    arithmetic_dtype,
    array_dtype,
    backend_of,
    canonical_dtype,
    query_key,
    working_dtype,
)
from .backends import register_kinds as _register_kinds
from .fields import PyTreeNode, array_leaves, coordinate_field, key_field, map_leaves, static
from .methods import CG, GMRES, MINRES, Auto, HagerHigham, Method
from .operators.base import Leaf, Operator
from .operators.builders import identity, inv
from .operators.expressions import ImagPart, Inverse, RealPart, Sum
from .operators.helpers import array_input, spectral_rank, static_size, weight_dtype
from .operators.restricted import RestrictedInverse
from .properties import Property, assume, hermitian, positive_definite, require_operator

Array = Any


def require_method(name: str, method: object) -> None:
    if method is None or isinstance(method, Method):
        return
    if isinstance(method, type) and issubclass(method, Method):
        raise TypeError(f"{name} needs a Method instance. Pass {method._constructor_name()}().")
    raise TypeError(
        f"{name} method must be a Method instance or None, got {type(method).__name__}."
    )


@dataclass(frozen=True, repr=False, kw_only=True)
class Query(PyTreeNode):
    """A quantity of `operator`, answered exactly unless a `method` is named.

    `key` supplies randomness to queries or methods that need it.
    """

    _pending = "query"

    operator: Operator
    method: Method | None = None
    key: Array | None = key_field(default=None)

    def __post_init__(self):
        name = type(self).__name__
        require_operator(name, self.operator)
        require_method(name, self.method)
        if self.key is not None:
            object.__setattr__(self, "key", query_key(self.key, self.operator))
        if self.method is not None:
            method = map_leaves(
                self.method,
                lambda _, x: x,
                key_function=lambda _, key: query_key(key, self.operator),
            )
            if method is not self.method:
                object.__setattr__(self, "method", method)

    def __repr__(self):
        parts = [repr(self.operator)]
        for item in fields(self):
            if item.name == "operator":
                continue
            value = getattr(self, item.name)
            if value is None:
                continue
            if isinstance(value, Method):
                text = value.describe()
            elif hasattr(value, "shape") and hasattr(value, "dtype"):
                text = f"{tuple(value.shape)} {canonical_dtype(value)}"
            elif value == item.default:
                continue
            else:
                text = repr(value)
            parts.append(f"{item.name}={text}")
        return f"{type(self).__name__}({', '.join(parts)})"

    __array_priority__ = 1000

    def _arithmetic(self, *args):
        raise TypeError(
            "Only scalar queries support sums and scaling by finite real constants. "
            "Use stx.compute(query) for arithmetic."
        )

    def _expression(self, op, other):
        children = (self,)
        constant = None
        if isinstance(other, Query) and op in ("+", "-"):
            children += (other,)
        elif isinstance(other, Real) and not isinstance(other, bool) and isfinite(other):
            constant = float(other)
            if op == "/" and constant == 0:
                raise ZeroDivisionError("scalar query division by zero")
        else:
            self._arithmetic()
        expr = ScalarExpression(operator=self.operator, children=children, op=op, constant=constant)
        expr.output_spec(frozenset())
        return expr

    def __add__(self, other):
        return self._expression("+", other)

    __radd__ = __add__

    def __sub__(self, other):
        return self._expression("-", other)

    def __rsub__(self, other):
        return self._expression("r-", other)

    def __neg__(self):
        return self._expression("*", -1)

    def __mul__(self, other):
        return self._expression("*", other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._expression("/", other)

    __rtruediv__ = _arithmetic
    __floordiv__ = __rfloordiv__ = __mod__ = __rmod__ = _arithmetic
    __pow__ = __rpow__ = __divmod__ = __rdivmod__ = _arithmetic
    __matmul__ = __pos__ = __abs__ = _arithmetic

    def __rmatmul__(self, left):
        if isinstance(left, Operator) and isinstance(self, Apply):
            raise TypeError("Write A @ B @ b to compose the operators, then call stx.compute.")
        return self._arithmetic()

    def output_spec(self, properties: frozenset[Property]) -> Any:
        """The shape and dtype of this query's answer, as a pair, or a tuple of pairs when the
        answer has several parts. `properties` are those of the operator, as the planner
        inferred them."""
        raise NotImplementedError


@dataclass(frozen=True, repr=False, kw_only=True)
class ScalarExpression(Query):
    """One scalar operation. The first child's operator anchors rule matching."""

    children: tuple[Query, ...]
    op: str = static()
    constant: float | None = static()

    def output_spec(self, properties):
        types = []
        for child in self.children:
            spec = child.output_spec(frozenset())
            if len(spec) != 2 or spec[0] != ():
                self._arithmetic()
            types.append(spec[1])
        return (), working_dtype(*types)


def scalar_terms(query):
    if isinstance(query, ScalarExpression):
        for child in query.children:
            yield from scalar_terms(child)
    else:
        yield query


@dataclass(frozen=True, repr=False, kw_only=True)
class Apply(Query):
    """`operator @ vector`, for `vector` of shape `(n,)` or `(n, k)`."""

    vector: Array

    def output_spec(self, properties: frozenset[Property]):
        rows, columns = action_shape(self.operator, self.vector)
        return (*rows, *columns), action_dtype(self.operator, self.vector)


@dataclass(frozen=True, repr=False, kw_only=True)
class QuadraticForm(Query):
    """`vectorᴴ @ operator @ vector`, per column."""

    vector: Array

    def output_spec(self, properties: frozenset[Property]):
        _, columns = action_shape(self.operator, self.vector)
        return columns, action_dtype(self.operator, self.vector)


@dataclass(frozen=True, repr=False, kw_only=True)
class DiagonalEntries(Query):
    """One diagonal of `operator`, with columns minus rows equal to `offset`."""

    offset: int = static(default=0)

    def __post_init__(self):
        super().__post_init__()
        if type(self.offset) is not int:
            object.__setattr__(self, "offset", index(self.offset))

    def span(self):
        """The starting row, starting column and length of the diagonal."""
        m, n = self.operator.shape
        k = self.offset
        if k == 0:
            return 0, 0, min((m, n), key=int)
        row, col = max(-k, 0), max(k, 0)
        length = min((m - row, n - col), key=int)
        return row, col, length if int(length) > 0 else 0

    def output_spec(self, properties: frozenset[Property]):
        length = self.span()[2] if self.offset else min(self.operator.shape, key=int)
        return (length,), entry_dtype(self.operator)


@dataclass(frozen=True, repr=False, kw_only=True)
class DenseEntries(Query):
    """The entries of the operator, in its declared orientation."""

    def output_spec(self, properties: frozenset[Property]):
        return self.operator.shape, entry_dtype(self.operator)


@dataclass(frozen=True, repr=False, kw_only=True)
class TensorEntries(Query):
    """The entries of the operator in its tensor coordinates."""

    def output_spec(self, properties: frozenset[Property]):
        return self.operator.tensor_shape, entry_dtype(self.operator)


@dataclass(frozen=True, repr=False, kw_only=True)
class Trace(Query):
    """The trace of `operator`."""

    def output_spec(self, properties: frozenset[Property]):
        return (), entry_dtype(self.operator)


@dataclass(frozen=True, repr=False, kw_only=True)
class Norm(Query):
    """The Frobenius or spectral norm of an operator."""

    ord: str | int = static(default="fro")

    def output_spec(self, properties: frozenset[Property]):
        return (), real_dtype(self.operator)


@dataclass(frozen=True, repr=False, kw_only=True)
class SqrtFactor(Query):
    """A square factor S such that operator = S Sᴴ."""

    def output_spec(self, properties: frozenset[Property]):
        return self.operator.shape, working_precision(self.operator)


@dataclass(frozen=True, repr=False, kw_only=True)
class LogDet(Query):
    """`log det operator`, for a positive definite operator."""

    def output_spec(self, properties: frozenset[Property]):
        return (), real_dtype(self.operator)


@dataclass(frozen=True, repr=False, kw_only=True)
class LogAbsDet(Query):
    """log |det A|, for a square operator."""

    def output_spec(self, properties: frozenset[Property]):
        return (), real_dtype(self.operator)


@dataclass(frozen=True, repr=False, kw_only=True)
class SLogDet(Query):
    """`(phase, log |det operator|)`, for any square operator."""

    def output_spec(self, properties: frozenset[Property]):
        return ((), working_precision(self.operator)), ((), real_dtype(self.operator))


@dataclass(frozen=True, repr=False, kw_only=True)
class LogPDet(Query):
    """The log pseudo-determinant of B Bᴴ for the factor B = `operator` of exact `rank`."""

    rank: int = static()

    def __post_init__(self):
        super().__post_init__()
        limit = min(map(int, self.operator.shape))
        if type(self.rank) is not int or not 0 < self.rank <= limit:
            raise ValueError("rank must be a positive integer within the factor dimensions")

    def output_spec(self, properties: frozenset[Property]):
        return (), real_dtype(self.operator)


@dataclass(frozen=True, repr=False, kw_only=True)
class ConstrainedSolve(Query):
    """The x with C x = d where A x − b is orthogonal to ker C, for a `RestrictedInverse`
    of A and C. No `values` d means d = 0."""

    vector: Array
    values: Array | None = None

    def output_spec(self, properties: frozenset[Property]):
        data = (self.vector,) if self.values is None else (self.vector, self.values)
        return self.vector.shape, working_precision(self.operator, *data)


@dataclass(frozen=True, repr=False, kw_only=True)
class RestrictedLogDet(Query):
    """log det(Zᴴ A Z) for an orthonormal basis Z of ker C, for a `RestrictedInverse` of
    A and C."""

    def output_spec(self, properties: frozenset[Property]):
        return (), real_dtype(self.operator)


@dataclass(frozen=True, repr=False, kw_only=True)
class LeastSquares(Query):
    """The minimum-norm solution x of min ‖b − A x‖, for `vector` b of shape `(m,)` or
    `(m, k)`.

    With `rtol`, singular values of A at or below `rtol · σ_max` count as zero, and that
    truncation is part of the problem stated. A solution is `OK` when its residual is
    orthogonal to the range of A to working precision: ‖Aᴴ (b − A x)‖ is at the level
    of rounding relative to ‖A‖ (‖A‖ ‖x‖ + ‖b‖). With `rtol`, the residual must be
    orthogonal to the kept left singular vectors instead.

    Alternatively, `rank` promises the exact rank. Singular values within rounding
    of zero can be discarded only if they are beyond the promised rank.
    """

    vector: Array
    rtol: float | None = static(default=None)
    rank: int | None = static(default=None)

    def output_spec(self, properties: frozenset[Property]):
        return (self.operator.shape[1], *self.vector.shape[1:]), working_precision(
            self.operator, self.vector
        )


@dataclass(frozen=True, repr=False, kw_only=True)
class SingularValues(Query):
    """The singular values of `operator`, in decreasing order, or the `k` largest."""

    k: int | None = static(default=None)

    def output_spec(self, properties: frozenset[Property]):
        return (self.k or min(self.operator.shape, key=int),), real_dtype(self.operator)


@dataclass(frozen=True, repr=False, kw_only=True)
class Eigenvalues(Query):
    """The eigenvalues of `operator`, or the `k` at one end of a Hermitian spectrum. A
    full Hermitian spectrum is in ascending order. A general spectrum is in decreasing
    magnitude order, breaking ties by decreasing real then imaginary part."""

    k: int | None = static(default=None)
    which: Literal["largest", "smallest"] = static(default="largest")

    def output_spec(self, properties: frozenset[Property]):
        dtype = (
            real_dtype(self.operator) if hermitian in properties else complex_dtype(self.operator)
        )
        return (self.k or self.operator.shape[0],), dtype


@dataclass(frozen=True, repr=False, kw_only=True)
class Sample(Query):
    """`S z` with `operator = S Sᴴ` and standard normal z: a draw from N(0, operator).
    Its `key` is required."""

    num_samples: int | None = static(default=None)

    def output_spec(self, properties: frozenset[Property]):
        n = self.operator.shape[0]
        return ((n,) if self.num_samples is None else (n, self.num_samples)), working_precision(
            self.operator
        )


def apply(
    a: Operator, b: Array, *, method: Method | None = None, key: Array | None = None
) -> Apply:
    """`a @ b`, planned and checked.

    Args:
        a: An m × n operator.
        b: An array of shape ``(n,)`` or ``(n, k)``.
        method: A `stx.methods.Method` naming the algorithm, such as `stx.methods.CG()`. By default
            the planner chooses an exact one from the structure.
        key: A random key, for a method that draws random vectors.

    Returns:
        A lazy query. `stx.compute` answers it with an array of shape ``(m,)`` or
        ``(m, k)``.

    Examples:
        ``A @ b`` builds the same query:

        >>> A = stx.dense(np.array([[1.0, 2.0], [3.0, 4.0]]))
        >>> print(stx.compute(stx.apply(A, np.ones(2))), stx.compute(A @ np.ones(2)))
        [3. 7.] [3. 7.]
    """
    require_operator("apply", a)
    vector_shape(a, b)
    return Apply(operator=a, vector=b, method=method, key=key)


def solve(
    a: Operator, b: Array, *, method: Method | None = None, key: Array | None = None
) -> Apply:
    """`a⁻¹ b`: the same query as `apply(inv(a), b)`.

    A direct solve is `OK` only after its residual is checked against `a` as
    written, unless `stx.compute` is called with ``verify_residuals=False``.

    Args:
        a: A square operator.
        b: An array of shape ``(n,)`` or ``(n, k)``.
        method: A `stx.methods.Method` naming the algorithm, such as `stx.methods.CG()`. By default
            the planner chooses an exact one from the structure.
        key: A random key, for a method that draws random vectors.

    Returns:
        A lazy query, answered by `stx.compute`.

    Examples:
        The columns of a two-dimensional ``b`` are separate right-hand sides:

        >>> K = stx.dense(np.array([[4.0, 2.0], [2.0, 2.0]]), stx.positive_definite)
        >>> b = np.array([6.0, 4.0])
        >>> print(stx.compute(stx.solve(K, np.stack([b, 2 * b], axis=1))))
        [[1. 2.]
         [1. 2.]]
        >>> print(np.round(stx.compute(stx.solve(K, b, method=stx.methods.CG(rtol=1e-6))), 4))
        [1. 1.]
    """
    require_operator("solve", a)
    return apply(inv(a), b, method=method, key=key)


def quadratic_form(
    a: Operator, b: Array, *, method: Method | None = None, key: Array | None = None
) -> QuadraticForm:
    """`bᴴ a b`, one value per column of `b`.

    With ``inv(K)`` this is the quadratic form bᴴ K⁻¹ b of a Gaussian density.

    Args:
        a: A square operator.
        b: An array of shape ``(n,)`` or ``(n, k)``.
        method: A `stx.methods.Method` naming the algorithm, such as `stx.methods.CG()`. By default
            the planner chooses an exact one from the structure.
        key: A random key, for a method that draws random vectors.

    Examples:
        >>> K = stx.diag(np.array([2.0, 4.0]), stx.positive_definite)
        >>> print(stx.compute(stx.quadratic_form(stx.inv(K), np.array([2.0, 2.0]))))
        3.0
        >>> print(stx.compute(stx.quadratic_form(K, np.eye(2))))
        [2. 4.]
    """
    require_operator("quadratic_form", a)
    is_square(a)
    vector_shape(a, b)
    return QuadraticForm(operator=a, vector=b, method=method, key=key)


def diagonal(
    a: Operator, offset: int = 0, *, method: Method | None = None, key: Array | None = None
) -> DiagonalEntries:
    """Read the entries of `a` whose column minus row is `offset`.

    Positive offsets are above the main diagonal and negative offsets are below it.
    Offsets outside the matrix give an empty vector. With ``inv(K)`` this asks for
    the diagonal of K⁻¹, such as the marginal variances of a Gaussian with
    precision K.

    Args:
        a: Any operator.
        offset: The static diagonal offset, column index minus row index.
        method: A `stx.methods.Method` naming the algorithm, such as `stx.methods.CG()`. By default
            the planner chooses an exact one from the structure.
        key: A random key, for a method that draws random vectors.

    Examples:
        >>> A = stx.dense(np.array([[1.0, 2.0], [3.0, 4.0]]))
        >>> print(stx.compute(stx.diagonal(A)), stx.compute(stx.diagonal(A, offset=1)))
        [1. 4.] [2.]
        >>> P = stx.dense(np.array([[2.0, 1.0], [1.0, 2.0]]), stx.positive_definite)
        >>> print(np.round(stx.compute(stx.diagonal(stx.inv(P))), 4))
        [0.6667 0.6667]
    """
    require_operator("diagonal", a)
    return DiagonalEntries(operator=a, offset=offset, method=method, key=key)


def dense_entries(a: Operator) -> DenseEntries:
    """Read the whole matrix, subject to the plan's formation and work limits."""
    require_operator("dense_entries", a)
    return DenseEntries(operator=a)


def trace(a: Operator, *, method: Method | None = None, key: Array | None = None) -> Trace:
    """The trace of a square operator.

    Args:
        a: A square operator.
        method: A `stx.methods.Method` naming the algorithm, such as `stx.methods.CG()`. By default
            the planner chooses an exact one from the structure.
        key: A random key, for a method that draws random vectors. A stochastic
            estimator such as `stx.methods.Hutchinson()` needs one.

    Examples:
        >>> K_inv = stx.inv(stx.diag(np.array([1.0, 2.0, 4.0])))
        >>> print(stx.compute(stx.trace(K_inv)))
        1.75
    """
    require_operator("trace", a)
    is_square(a)
    return Trace(operator=a, method=method, key=key)


def logdet(a: Operator, *, method: Method | None = None, key: Array | None = None) -> LogDet:
    """`log det a` for positive definite `a`. An indefinite `a` answers `VIOLATED`.

    For other square operators, use `logabsdet` or `slogdet`.

    Args:
        a: A square operator, promised or inferred positive definite.
        method: A `stx.methods.Method` naming the algorithm, such as `stx.methods.CG()`. By default
            the planner chooses an exact one from the structure.
        key: A random key, for a method that draws random vectors. Stochastic
            Lanczos quadrature, `stx.methods.SLQ()`, needs one.

    Examples:
        >>> K = stx.dense(np.array([[2.0, 1.0], [1.0, 2.0]]), stx.positive_definite)
        >>> print(round(float(stx.compute(stx.logdet(K))), 4))
        1.0986

        A symmetric matrix with a negative eigenvalue has no real log determinant:

        >>> S = stx.dense(np.array([[1.0, 2.0], [2.0, 1.0]]), stx.symmetric)
        >>> print(stx.results(stx.logdet(S)).status_name)
        VIOLATED
    """
    require_operator("logdet", a)
    is_square(a)
    return LogDet(operator=a, method=method, key=key)


def logabsdet(a: Operator, *, method: Method | None = None, key: Array | None = None) -> LogAbsDet:
    """log |det A|, for a square operator.

    Args:
        a: A square operator.
        method: A `stx.methods.Method` naming the algorithm, such as `stx.methods.CG()`. By default
            the planner chooses an exact one from the structure.
        key: A random key, for a method that draws random vectors.
    """
    require_operator("logabsdet", a)
    is_square(a)
    return LogAbsDet(operator=a, method=method, key=key)


def slogdet(a: Operator, *, method: Method | None = None, key: Array | None = None) -> SLogDet:
    """The phase of `det a` and `log |det a|`, as a pair.

    The phase is det a / |det a|: ±1 for a real operator, a unit complex number
    otherwise. Structured powers return `Status.UNRESOLVED` when estimated angular
    error exceeds √ε (about 724 factors in complex64 or 1.7 × 10⁷ in complex128),
    except for real signs and exact axis or diagonal phases certified by the
    stored scalar weight or the diagonal entries of a leaf.

    Args:
        a: A square operator.
        method: A `stx.methods.Method` naming the algorithm, such as `stx.methods.CG()`. By default
            the planner chooses an exact one from the structure.
        key: A random key, for a method that draws random vectors.
    """
    require_operator("slogdet", a)
    is_square(a)
    return SLogDet(operator=a, method=method, key=key)


def log_pdet(b: Operator, *, rank: int) -> LogPDet:
    """The log pseudo-determinant of the covariance `b bᴴ`, from its factor `b`.

    This is 2 Σ log σᵢ over the `rank` nonzero singular values of `b`. The
    covariance is not formed, so its squared condition number does not enter.
    The answer shares one thin SVD with `pinv(b, rank=rank)`.

    The derivative is 2 Re tr(b⁺ db) while the rank stays constant. Repeated
    singular values need no separation. Second derivatives are not supported.

    Args:
        b: An m × k operator.
        rank: The exact rank of `b`, a positive integer. A factor of higher rank,
            or with too few nonzero singular values, answers `VIOLATED`. An
            active singular value within rounding of zero answers `UNRESOLVED`.

    Examples:
        A redundant factor of a rank-one covariance:

        >>> B = stx.dense(np.array([[3.0, 4.0], [0.0, 0.0]]))
        >>> print(round(float(stx.compute(stx.linalg.log_pdet(B, rank=1))), 4))
        3.2189
        >>> print(stx.results(stx.linalg.log_pdet(B, rank=2)).status_name)
        VIOLATED
    """
    require_operator("log_pdet", b)
    return LogPDet(operator=b, rank=rank)


def _restriction(name, a, constraints, rank):
    require_operator(name, a)
    require_operator(name, constraints)
    is_square(a)
    m, n = map(int, constraints.shape)
    if n != int(a.shape[0]):
        raise ValueError(f"the constraint needs {a.shape[0]} columns, got {constraints.shape}")
    rank = m if rank is None else static_size(rank, "rank")
    if not 0 < rank <= min(m, n):
        raise ValueError(
            f"rank must be between 1 and {min(m, n)} for a constraint of shape {constraints.shape}"
        )
    return RestrictedInverse(a, constraints, rank)


def constrained_solve(
    a: Operator,
    b: Array,
    *,
    constraints: Operator,
    values: Array | None = None,
    rank: int | None = None,
    method: Method | None = None,
) -> ConstrainedSolve:
    """Solve `a x = b` for x with exactly `constraints x = values`.

    The equation holds up to a force of the constraint: x is the leading part of the
    solution of

        [[A, Cᴴ], [C, 0]] [x; λ] = [b; d],

    and minimizes ½ xᴴ A x − Re bᴴ x over C x = d when `a` is positive semidefinite.
    `a` may be singular, like the precision of an intrinsic Gaussian Markov random field
    or an elliptic operator with pure Neumann boundary conditions. It only has to be
    positive definite on the kernel of the constraint. No jitter is added.

    An answer is `VIOLATED` if `a` is indefinite on that kernel, if the constraint does
    not have the promised rank, or if no x satisfies redundant constraints. A null
    direction of `a` that remains on the kernel is `VIOLATED` or `UNRESOLVED`, depending
    on the sign of its rounding error, and `UNRESOLVED` also means that one cannot be
    ruled out in this precision. A failed right-hand side does not affect other columns.

    Args:
        a: An n × n operator, declared or inferred `stx.hermitian`. With
            `stx.positive_semidefinite`, a banded, sparse or Kronecker structure is kept.
        b: An array of shape ``(n,)`` or ``(n, k)``.
        constraints: An m × n operator C. A sum-to-zero constraint is
            ``stx.dense(np.ones((1, n)))``.
        values: The d of C x = d, of shape ``(m,)`` or ``(m, k)`` like `b`. Defaults to
            zero.
        rank: The exact rank of C, for redundant constraints. Defaults to m.
        method: `stx.methods.CG()`, `stx.methods.MINRES()` or `stx.methods.GMRES()`
            for a matrix-free solve.
            That `a` is positive definite on the kernel is then a promise, and CG needs
            `a` to be positive semidefinite. Defaults to a direct solve.

    Returns:
        A lazy query whose value has the shape of `b`.

    Examples:
        A chain of three nodes has the constant vectors as its null space:

        >>> L = stx.dense(
        ...     np.array([[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]]),
        ...     stx.positive_semidefinite,
        ... )
        >>> total = stx.dense(np.ones((1, 3)))
        >>> b = np.array([1.0, 1.0, -2.0])
        >>> print(np.round(stx.compute(stx.linalg.constrained_solve(L, b, constraints=total)), 4))
        [ 1.3333  0.3333 -1.6667]
        >>> x = stx.linalg.constrained_solve(L, b, constraints=total, values=np.array([8.0]))
        >>> print(np.round(stx.compute(x), 4))
        [4. 3. 1.]
    """
    operator = _restriction("constrained_solve", a, constraints, rank)
    vector_shape(a, b)
    if values is not None:
        _require_array(values)
        arithmetic_dtype(values)
        expected = (constraints.shape[0], *b.shape[1:])
        if tuple(values.shape) != tuple(expected):
            raise ValueError(f"values must have shape {expected}, got {values.shape}")
    if method is not None and not isinstance(method, (CG, MINRES, GMRES)):
        raise ValueError("constrained_solve supports CG, MINRES and GMRES")
    return ConstrainedSolve(operator=operator, vector=b, values=values, method=method)


def restricted_logdet(
    a: Operator, *, constraints: Operator, rank: int | None = None
) -> RestrictedLogDet:
    """The log determinant of `a` on the kernel of `constraints`.

    This is log det(Zᴴ A Z) for any orthonormal basis Z of the kernel of C, so `a` may be
    singular outside it. It normalizes the density of an intrinsic Gaussian field with
    precision `a` under C x = d. When C removes exactly the null space of `a`, it is the
    log pseudo-determinant of `a`. It shares its factorization with `constrained_solve`.

    The derivative is Re tr(X dA) − 2 Re tr(dC X A C⁺) with X = Z (Zᴴ A Z)⁻¹ Zᴴ, while
    the rank of C stays constant. Second derivatives are not supported.

    Args:
        a: An n × n operator, declared or inferred `stx.hermitian`.
        constraints: An m × n operator C. Scaling or mixing its rows changes nothing.
        rank: The exact rank of C, for redundant constraints. Defaults to m.

    Examples:
        The three-node chain has the eigenvalues 0, 1 and 3:

        >>> L = stx.dense(
        ...     np.array([[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]]),
        ...     stx.positive_semidefinite,
        ... )
        >>> total = stx.dense(np.ones((1, 3)))
        >>> print(round(float(stx.compute(stx.linalg.restricted_logdet(L, constraints=total))), 4))
        1.0986
        >>> first = stx.dense(np.array([[1.0, 0.0, 0.0]]))
        >>> print(round(float(stx.compute(stx.linalg.restricted_logdet(L, constraints=first))), 4))
        0.0
    """
    return RestrictedLogDet(operator=_restriction("restricted_logdet", a, constraints, rank))


def lstsq(
    a: Operator,
    b: Array,
    *,
    rtol: float | None = None,
    rank: int | None = None,
    method: Method | None = None,
    key: Array | None = None,
) -> LeastSquares:
    """The minimum-norm least-squares solution of `a x ≈ b`, for any shape of `a`.

    Args:
        a: An m × n operator.
        b: An array of shape ``(m,)`` or ``(m, k)``.
        rtol: Treat singular values at or below ``rtol · σ_max`` as zero. The
            truncation is part of the problem stated.
        rank: Promise the exact rank of `a`. Exclusive with `rtol`.
        method: A `stx.methods.Method` naming the algorithm, such as `stx.methods.CG()`. By default
            the planner chooses an exact one from the structure.
        key: A random key, for a method that draws random vectors.

    Returns:
        A lazy query whose value has shape ``(n,)`` or ``(n, k)``. It is `OK` when
        the residual is orthogonal to the range of `a` to working precision.

    Examples:
        An overdetermined and an underdetermined system:

        >>> A = stx.dense(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
        >>> print(np.round(stx.compute(stx.lstsq(A, np.array([1.0, 1.0, 0.0]))), 4))
        [0.3333 0.3333]
        >>> print(np.round(stx.compute(stx.lstsq(A.T, np.array([1.0, 1.0]))), 4))
        [0.3333 0.3333 0.6667]
    """
    require_operator("lstsq", a)
    _require_array(b)
    arithmetic_dtype(b)
    if len(b.shape) not in (1, 2) or int(b.shape[0]) != int(a.shape[0]):
        raise ValueError(f"least squares needs a right-hand side with {a.shape[0]} rows")
    rank = spectral_rank(a, rtol, rank)
    return LeastSquares(operator=a, vector=b, rtol=rtol, rank=rank, method=method, key=key)


def svdvals(
    a: Operator, *, k: int | None = None, method: Method | None = None, key: Array | None = None
) -> SingularValues:
    """The singular values of `a`, in decreasing order.

    Args:
        a: Any operator.
        k: The number of largest singular values to return. Defaults to all of them.
        method: An iterative method for a few of them, such as `stx.methods.Lanczos()` or
            `stx.methods.RandomizedSVD()`.
        key: A random key for the iterative method's start.
    """
    require_operator("svdvals", a)
    k = spectral_count(k, min(a.shape, key=int), method)
    return SingularValues(operator=a, k=k, method=method, key=key)


def eigvals(
    a: Operator,
    *,
    k: int | None = None,
    which: Literal["largest", "smallest"] = "largest",
    method: Method | None = None,
    key: Array | None = None,
) -> Eigenvalues:
    """The eigenvalues of a square operator.

    A full Hermitian spectrum is real and in ascending order. A general spectrum is
    complex, in decreasing magnitude order.

    Args:
        a: A square operator.
        k: The number of eigenvalues at one end of a Hermitian spectrum. Defaults to
            all of them.
        which: ``"largest"`` or ``"smallest"``, for `k`.
        method: An iterative method for a few of them, such as `stx.methods.Lanczos()` or
            `stx.methods.LOBPCG()`.
        key: A random key for the iterative method's start.
    """
    require_operator("eigvals", a)
    is_square(a)
    k = spectral_count(k, a.shape[0], method)
    if which not in ("largest", "smallest"):
        raise ValueError("which must be 'largest' or 'smallest'")
    return Eigenvalues(operator=a, k=k, which=which, method=method, key=key)


def sample(
    a: Operator, key: Array, *, num_samples: int | None = None, method: Method | None = None
) -> Sample:
    """A draw from the Gaussian with covariance `a`, or `num_samples` draws as columns.

    The draw is S z for a factor S with a = S Sᴴ and standard normal z. Its
    derivative with respect to `a` is that of the chosen factor.

    Args:
        a: A square positive semidefinite operator.
        key: A random key for z.
        num_samples: The number of independent draws. With the default, one draw of
            shape ``(n,)``; otherwise an array of shape ``(n, num_samples)``.
        method: A `stx.methods.Method` for the draw, such as `stx.methods.CG()` for the
            perturbation solve of ``sample(inv(P), key)`` with precision P, or
            `stx.methods.CirculantEmbedding()` for a Toeplitz covariance.
    """
    require_operator("sample", a)
    is_square(a)
    if num_samples is not None:
        if isinstance(num_samples, bool) or not isinstance(num_samples, int):
            raise TypeError("num_samples must be a nonnegative int or None, excluding bool")
        if num_samples < 0:
            raise ValueError("num_samples must be nonnegative")
    return Sample(operator=a, key=key, num_samples=num_samples, method=method)


def _require_array(b):
    if not (hasattr(b, "shape") and hasattr(b, "dtype")):
        raise TypeError(f"expected an array vector or matrix, got {type(b).__name__}")


def action_signature(a):
    """The tensor domain and codomain of a typed action, including inverse maps."""
    operator = a.operand if isinstance(a, Inverse) else a
    signature = getattr(operator, "signature", None)
    return signature.T if signature is not None and isinstance(a, Inverse) else signature


def action_shape(a, b):
    """Output coordinates and trailing RHS axes for a matrix or a typed map."""
    sig = action_signature(a)
    rhs = getattr(b, "signature", None)
    shape = tuple(ax.size for ax in rhs.axes) if rhs is not None else b.shape
    if sig is not None and len(sig.inputs) > 1 and shape[: len(sig.inputs)] == sig.inputs.shape:
        columns = shape[len(sig.inputs) :]
        if len(columns) <= 1:
            return sig.outputs.shape, columns
    if len(shape) not in (1, 2) or int(shape[0]) != int(a.shape[1]):
        raise ValueError(f"expected a vector or matrix with {a.shape[1]} rows, got {shape}")
    return (a.shape[0],), shape[1:]


def vector_shape(a, b):
    """Validate an arithmetic vector or matrix with one row per operator column."""
    _require_array(b)
    arithmetic_dtype(b)
    action_shape(a, b)


def is_square(a):
    """Require a square operator, raising ValueError otherwise."""
    if int(a.shape[0]) != int(a.shape[1]):
        raise ValueError(f"expected a square operator, got {a.shape}")


def spectral_count(k, size, method):
    """Validate a spectral method's requested count and return an integer or None."""
    require_method("spectral query", method)
    if k is None:
        if method is not None and not isinstance(method, Auto):
            raise ValueError("a named spectral method needs k")
        return None
    if isinstance(k, (bool, np.bool_)):
        raise ValueError("k must be an integer")
    try:
        k = index(k)
    except TypeError:
        raise ValueError("k must be an integer") from None
    count_arg(k, size)
    return k


def count_arg(k, size):
    """Require an optional count to lie between one and the available size."""
    if k is not None and not 1 <= k <= int(size):
        raise ValueError(f"k must be between 1 and {size}")


def promoted_working_dtype(base_dtype, target_working_dtype):
    """Elevate precision, retaining complex components and wider input precision.

    Integer arithmetic may be promoted by callers, but index and key slots must
    remain untouched. Widthless kinds resolve against the requested precision.
    """
    if target_working_dtype is None:
        return base_dtype
    target = np.dtype(target_working_dtype)
    if base_dtype is None or isinstance(base_dtype, str) and base_dtype in ("real", "complex"):
        return np.result_type(target, np.complex64) if base_dtype == "complex" else target
    base = np.dtype(base_dtype)
    # NumPy does not define promotion between ml_dtypes.bfloat16 and all its types.
    if base.name == "bfloat16":
        base = np.dtype("float32")
    return np.result_type(base, target)


def working_precision(operator, *arrays):
    """The inexact dtype a computation on `operator` works in, given the other `arrays`
    it meets, such as a right-hand side. `operator.dtype` is the type of its entries;
    this is where a solve, a spectrum, a probe or a starting vector works, and a rule
    that makes up a vector draws it in this dtype."""
    others = tuple(canonical_dtype(array) for array in arrays)
    kind = operator.dtype
    if not isinstance(kind, str):
        return working_dtype(kind, *others)

    # Widthless kinds can retain sized inputs. Component nodes delimit a real
    # computation even when their underlying storage is complex.
    def sources(part):
        if isinstance(part, (RealPart, ImagPart)):
            dtype = working_precision(part.operand)
            yield "real" if isinstance(dtype, str) else np.empty((), dtype=dtype).real.dtype
        elif isinstance(part, Leaf):
            yield part.dtype
        elif isinstance(part, Operator):
            if isinstance(part, Sum):
                yield from (weight_dtype(w) for w in part.weights)
            for item in fields(part):
                if not item.metadata.get("static"):
                    yield from sources(getattr(part, item.name))
        elif isinstance(part, (tuple, list)):
            for child in part:
                yield from sources(child)

    return working_dtype(kind, *others, *sources(operator))


def entry_dtype(operator):
    """The dtype of the entries, resolving a weak operator in its working precision."""
    dtype = operator.dtype
    return dtype if isinstance(dtype, np.dtype) else working_precision(operator)


def real_dtype(operator):
    """Return the real component dtype of the operator's working precision."""
    dtype = working_precision(operator)
    return "real" if isinstance(dtype, str) else np.empty((), dtype=dtype).real.dtype


def complex_dtype(operator):
    """Return a complex dtype compatible with the operator's working precision."""
    return working_dtype(working_precision(operator), "complex")


def action_dtype(operator, vector):
    """Return the result dtype for applying an operator to a vector or matrix."""
    dtype = canonical_dtype(vector)
    scalar = operator.dtype
    if scalar is None:
        return dtype
    if isinstance(scalar, str) or scalar.kind in "fc" or dtype.kind in "fc":
        return working_precision(operator, vector)
    return np.result_type(scalar, dtype)


def norm(a: Operator, ord: str | int = "fro") -> Norm:
    """The Frobenius (``ord="fro"``) or spectral (``ord=2``) norm.

    Frobenius reductions use scaled sums of squares and stored structure.
    Other orders are not supported.
    """
    require_operator("norm", a)
    if ord not in ("fro", 2):
        raise ValueError("norm supports only ord='fro' and ord=2")
    return Norm(operator=a, ord=ord)


def sqrt_factor(a: Operator, *, method: Method | None = None) -> SqrtFactor:
    """A square covariance factor S with A = S Sᴴ, subject to formation limits."""
    require_operator("sqrt_factor", a)
    is_square(a)
    return SqrtFactor(operator=a, method=method)


@dataclass(frozen=True, repr=False, kw_only=True)
class Entries(Query):
    """Paired indexed entries, with runtime bounds checks (no negative indexing)."""

    rows: Array = coordinate_field(lambda q: q.operator.shape[0])
    cols: Array = coordinate_field(lambda q: q.operator.shape[1])
    static_coordinates: tuple[tuple[int, ...], tuple[int, ...]] | None = static(default=None)

    def output_spec(self, properties):
        return self.rows.shape, entry_dtype(self.operator)


def entries(a: Operator, rows, cols) -> Entries:
    """Ask for ``a[rows[i], cols[i]]`` without forming the full matrix.

    Indices are equally sized integer vectors. Out-of-bounds indices return
    ``VIOLATED`` at execution, including under compilation. Repeats are allowed.
    Structured rules read stored entries; the fallback applies individual selected
    basis vectors and obeys the plan's resource limits.
    Integer tuples also supply static coordinates, allowing sparse selected
    inversion when the requested pairs lie in the filled factor pattern.
    """
    require_operator("entries", a)
    coordinates = (
        (tuple(map(index, rows)), tuple(map(index, cols)))
        if isinstance(rows, tuple)
        and isinstance(cols, tuple)
        and all(isinstance(i, (int, np.integer)) for i in (*rows, *cols))
        else None
    )
    rows, cols = (array_input(x, 1, entries=False) for x in (rows, cols))
    if any(array_dtype(x).kind not in "iu" for x in (rows, cols)):
        raise TypeError("entries needs integer index vectors")
    if rows.shape != cols.shape:
        raise ValueError("entries needs equally sized row and column vectors")
    if coordinates is not None:
        backend = backend_of(*array_leaves(a))
        rows, cols = (
            backend.kernels["constant"](value=values, dtype=canonical_dtype(values))
            for values in (rows, cols)
        )
    return Entries(operator=a, rows=rows, cols=cols, static_coordinates=coordinates)


@dataclass(frozen=True, repr=False, kw_only=True)
class Inertia(Query):
    """Counts (positive, negative, zero), using an absolute eigenvalue cutoff."""

    atol: float = static(default=0.0)

    def output_spec(self, properties):
        return (3,), "index"


def inertia(a: Operator, *, atol: float = 0.0) -> Inertia:
    """Count Hermitian eigenvalues above ``atol``, below ``-atol``, and between.

    The default zero cutoff admits congruence, scaling and Kronecker sign rules.
    A positive cutoff uses spectral evaluation where these identities do not
    preserve eigenvalue magnitudes. Dense spectral work remains subject to Limits.
    """
    require_operator("inertia", a)
    if a.shape[0] != a.shape[1]:
        raise ValueError("inertia requires a square operator")
    if not isinstance(atol, (int, float)) or not isfinite(atol) or atol < 0:
        raise ValueError("atol must be a finite nonnegative literal")
    return Inertia(operator=a, atol=float(atol))


@dataclass(frozen=True, repr=False, kw_only=True)
class ConditionNumber(Query):
    """A condition number, or its reciprocal, with an optional explicit estimator."""

    ord: Literal[1, 2] | None = static(default=None)
    reciprocal: bool = static(default=False)

    def __post_init__(self):
        name = "rcond" if self.reciprocal else "cond"
        require_operator(name, self.operator)
        require_method(name, self.method)
        if self.method is not None and not isinstance(self.method, HagerHigham):
            raise TypeError(f"{name} method must be HagerHigham() or None")
        is_square(self.operator)
        if not int(self.operator.shape[0]):
            raise ValueError(f"{name} requires a nonempty operator")
        ord = self.ord
        if ord is None:
            ord = 2 if self.method is None else 1
        if ord not in (1, 2):
            raise ValueError(f"{name} supports ord=1 or ord=2")
        if self.method is not None and ord != 1:
            raise ValueError("HagerHigham requires ord=1")
        object.__setattr__(self, "ord", ord)

    def output_spec(self, properties):
        return (), real_dtype(self.operator)


def cond(
    a: Operator, *, ord: Literal[1, 2] | None = None, method: HagerHigham | None = None
) -> ConditionNumber:
    """Compute a condition number. The default uses the 2-norm and singular values.

    With ``method=HagerHigham()``, the default is matrix-free 1-norm estimation.

    The deterministic Hager–Higham estimate is a lower estimate, not a certified
    bound on forward error. Unitary matrices have κ₂=1, but generally κ₁>1.
    """
    return ConditionNumber(operator=a, ord=ord, method=method)


def rcond(
    a: Operator, *, ord: Literal[1, 2] | None = None, method: HagerHigham | None = None
) -> ConditionNumber:
    """Reciprocal condition estimate, zero when an exact reduction detects singularity.

    The norm defaults to 2, or to 1 with ``method=HagerHigham()``.
    Matrix-free estimates retain failed solve statuses: a singular or unresolved
    factorization returns UNRESOLVED/NaN instead of asserting a trustworthy zero.
    """
    return ConditionNumber(operator=a, ord=ord, reciprocal=True, method=method)


@dataclass(frozen=True, repr=False, kw_only=True)
class DetPolynomial(Query):
    """The ascending coefficients of det(I + t A), through a specified degree."""

    degree: int = static()

    def output_spec(self, properties):
        return (self.degree + 1,), working_precision(self.operator)


def det_polynomial(a: Operator, degree: int) -> DetPolynomial:
    """Return [e₀, …, e_degree] with zeros beyond the degree of det(I + t A)."""
    require_operator("det_polynomial", a)
    is_square(a)
    degree = index(degree)
    if degree < 0:
        raise ValueError("degree must be nonnegative")
    return DetPolynomial(operator=a, degree=degree)


@dataclass(frozen=True, repr=False, kw_only=True)
class ShiftedSolve(Query):
    """One member of a shifted positive definite family with the same right-hand side."""

    vector: Array
    shifts: tuple[float, ...] = static()
    methods: tuple[CG, ...] = static()
    index: int = static()

    def output_spec(self, properties):
        return self.vector.shape, working_precision(self.operator, self.vector)


def shifted_operator(a, shift, method):
    coefficient = a + shift * identity(a.shape[0])
    return assume(coefficient, positive_definite) if type(method) is CG else coefficient


def shifted_solves(
    a: Operator,
    b: Array,
    shifts: Sequence[float],
    *,
    method: Method | Sequence[Method | None] | None = None,
) -> tuple[Query, ...]:
    """Build solves of (A + σI)x = b, sharing unpreconditioned CG for one vector.

    A must be Hermitian. Each shifted coefficient supplied to CG must be positive
    definite. Pass one method or a sequence with one entry per shift.
    ``method=None`` runs ordinary solves. Pass ``CG(preconditioner=None)`` to
    share the recurrence across shifts.
    """
    require_operator("shifted_solves", a)
    is_square(a)
    vector_shape(a, b)
    shifts = tuple(shifts)
    if any(not isinstance(v, Real) or not isfinite(v) for v in shifts):
        raise ValueError("shifts must be finite real numbers")
    shifts = tuple(map(float, shifts))
    if isinstance(method, Iterable) and not isinstance(method, (Method, str, bytes)):
        methods = tuple(method)
        for item in methods:
            require_method("shifted_solves", item)
    else:
        require_method("shifted_solves", method)
        methods = (method,) * len(shifts)
    if len(shifts) != len(methods):
        raise ValueError("specify one method for every shift")
    group = {
        i: m
        for i, m in enumerate(methods)
        if type(m) is CG and m.preconditioner is None and b.ndim == 1 and int(b.shape[0])
    }

    family = {}
    if len(group) > 1:
        shared_shifts = tuple(shifts[i] for i in group)
        shared_methods = tuple(group.values())
        family = {
            i: ShiftedSolve(
                operator=a, vector=b, shifts=shared_shifts, methods=shared_methods, index=j
            )
            for j, i in enumerate(group)
        }
    result: list[Query] = []
    for i, (shift, m) in enumerate(zip(shifts, methods, strict=True)):
        if i in family:
            result.append(family[i])
            continue
        result.append(solve(shifted_operator(a, shift, m), b, method=m))
    return tuple(result)


_QUERY_NAMES = {
    ScalarExpression: "scalar",
    TensorEntries: "tensor_entries",
    QuadraticForm: "quadratic_form",
    DenseEntries: "dense_entries",
    SqrtFactor: "sqrt_factor",
    SingularValues: "svdvals",
    Eigenvalues: "eigvals",
    ConditionNumber: "cond",
    DetPolynomial: "det_polynomial",
    DiagonalEntries: "diagonal",
    LeastSquares: "lstsq",
    LogPDet: "log_pdet",
    ConstrainedSolve: "constrained_solve",
    RestrictedLogDet: "restricted_logdet",
    ShiftedSolve: "shifted_solve",
}


def query_name(kind):
    return _QUERY_NAMES.get(kind, getattr(kind, "_query_name", kind.__name__.lower()))


__all__ = [
    "Apply",
    "QuadraticForm",
    "DiagonalEntries",
    "DenseEntries",
    "Trace",
    "Norm",
    "SqrtFactor",
    "LogDet",
    "LogAbsDet",
    "SLogDet",
    "LogPDet",
    "ConstrainedSolve",
    "RestrictedLogDet",
    "LeastSquares",
    "SingularValues",
    "Eigenvalues",
    "Sample",
    "Entries",
    "Inertia",
    "ConditionNumber",
    "DetPolynomial",
    "ShiftedSolve",
]

_register_kinds(Query)

PLAN_TYPES = (
    Query,
    ScalarExpression,
    Apply,
    QuadraticForm,
    DiagonalEntries,
    DenseEntries,
    TensorEntries,
    Trace,
    Norm,
    SqrtFactor,
    LogDet,
    LogAbsDet,
    SLogDet,
    LogPDet,
    ConstrainedSolve,
    RestrictedLogDet,
    LeastSquares,
    SingularValues,
    Eigenvalues,
    Sample,
    Entries,
    Inertia,
    ConditionNumber,
    DetPolynomial,
    ShiftedSolve,
)
