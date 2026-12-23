"""Spectral queries and their structured pencil and metric operands."""

from dataclasses import dataclass, replace
from numbers import Integral
from typing import ClassVar, Literal

from ...backends import working_dtype
from ...fields import static
from ...kernels.declare import real_inexact
from ...methods import LOBPCG, Arnoldi, Auto, Lanczos, Method
from ...operators import Array, Operator, identity
from ...properties import Property, hermitian, require_operator
from ...queries import (
    Query,
    complex_dtype,
    count_arg,
    is_square,
    real_dtype,
    require_method,
    spectral_count,
    vector_shape,
    working_precision,
)
from ...queries import eigvals as ordinary_eigvals

End = Literal["largest", "smallest"]


@dataclass(frozen=True, repr=False, kw_only=True, init=False)
class Eigenpairs(Query):
    """Eigenvalues and right eigenvectors, with an optional normalization metric."""

    k: int | None = static(default=None)
    which: End = static(default="largest")

    def __init__(self, *, operator, k=None, which="largest", method=None, key=None, metric=None):
        require_operator("eigenpairs", operator)
        require_method("eigenpairs", method)
        if metric is not None:
            require_operator("eigenpairs metric", metric)
            if metric.shape != operator.shape:
                raise ValueError("the metric must have the same shape as the coefficient")
            if method is not None and not isinstance(method, (LOBPCG, Auto)):
                raise ValueError("generalized eigenpairs need an exact pencil or LOBPCG")
            if isinstance(method, LOBPCG) and method.preconditioner == "auto":
                method = replace(method, preconditioner=None)
            operator = _Pencil(operator, metric)
        object.__setattr__(self, "operator", operator)
        object.__setattr__(self, "method", method)
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "k", k)
        object.__setattr__(self, "which", which)

    @property
    def metric(self):
        """The metric of the generalized eigenproblem, when supplied."""
        return self.operator.b if isinstance(self.operator, _Pencil) else None

    def output_spec(self, properties: frozenset[Property]):
        n = self.operator.shape[0]
        count = n if self.k is None else self.k
        if hermitian in properties:
            return ((count,), real_dtype(self.operator)), (
                (n, count),
                working_precision(self.operator),
            )
        dtype = complex_dtype(self.operator)
        return ((count,), dtype), ((n, count), dtype)


@dataclass(frozen=True, repr=False, kw_only=True)
class MetricEigenvalues(Query):
    """Finite eigenvalues λ of K v = λ M v for a positive definite metric M."""

    k: int | None = static(default=None)
    which: End = static(default="largest")

    def output_spec(self, properties: frozenset[Property]):
        count = self.operator.shape[0] if self.k is None else self.k
        real = hermitian in properties
        return (count,), (real_dtype if real else complex_dtype)(self.operator)


@dataclass(frozen=True, repr=False, kw_only=True)
class PencilEigenvalues(Query):
    """The homogeneous eigenvalues of a square pencil, without its eigenvectors."""

    def output_spec(self, properties: frozenset[Property]):
        return (2, self.operator.shape[0]), complex_dtype(self.operator)


@dataclass(frozen=True, repr=False, kw_only=True)
class PencilEigenpairs(Query):
    """The full homogeneous spectrum and right eigenvectors of a square pencil."""

    def output_spec(self, properties: frozenset[Property]):
        a = self.operator
        return ((2, a.shape[0]), complex_dtype(a)), (a.shape, complex_dtype(a))


@dataclass(frozen=True, repr=False, kw_only=True)
class SingularTriplets(Query):
    """Thin left singular vectors, singular values and right singular vectors."""

    k: int | None = static(default=None)

    def output_spec(self, properties: frozenset[Property]):
        m, n = self.operator.shape
        count = min((m, n), key=int) if self.k is None else self.k
        dtype = working_precision(self.operator)
        return ((m, count), dtype), ((count,), real_dtype(self.operator)), ((n, count), dtype)


@dataclass(frozen=True, repr=False, kw_only=True)
class KrylovProjection(Query):
    """An unrestarted Arnoldi or Lanczos basis, core, final residual and active mask."""

    vector: Array
    steps: int = static()
    function_action: bool = static(default=False)

    def output_spec(self, properties):
        n, width = self.operator.shape[0], self.steps
        dtype = working_precision(self.operator, self.vector)
        if self.function_action:
            # The completed basis has fixed width. Return its recurrence
            # norms, including the final residual norm, to all consumers.
            return ((n, width), dtype), ((width, width), dtype), ((width,), real_inexact(dtype))
        return ((n, width), dtype), ((width, width), dtype), ((n,), dtype), ((width,), bool)


def _end(which):
    if not isinstance(which, str) or which not in ("largest", "smallest"):
        raise ValueError("which must be 'largest' or 'smallest'")


def square_pencil(a, b):
    """Bind two square operators of one shape as the pencil A − λ B."""
    is_square(a)
    if a.shape != b.shape:
        raise ValueError("both pencil members must have the same square shape")
    return _Pencil(a, b)


def _homogeneous_pencil(name, a, metric, *, k, which, method, key):
    """The pencil of a homogeneous query, which always reports its whole spectrum."""
    _end(which)
    if k is not None or which != "largest" or method is not None or key is not None:
        raise ValueError(
            f"{name} with homogeneous=True computes the whole spectrum by QZ. "
            "Leave out k, which, method and key."
        )
    if metric is None:
        is_square(a)
        metric = identity(a.shape[0], dtype=a.dtype)
    require_operator(f"{name} metric", metric)
    return square_pencil(a, metric)


def eigvals(
    a: Operator,
    *,
    k: int | None = None,
    which: End = "largest",
    method: Method | None = None,
    key: Array | None = None,
    metric: Operator | None = None,
    homogeneous: bool = False,
) -> Query:
    """The eigenvalues of a square operator, or of a pencil when `metric` is given.

    A full Hermitian spectrum is real and in ascending order. A general spectrum is
    complex, in decreasing magnitude order. With a positive definite metric M these are
    the λ with K v = λ M v for some v ≠ 0, in the same order.

    With ``homogeneous=True`` the metric B can be any square operator, also a singular
    one. Each eigenvalue is then a pair (α, β) with λ = α / β, as `eigenpairs` describes,
    and β = 0 is an infinite eigenvalue.

    Args:
        a: A square operator.
        k: The number of eigenvalues at one end of a Hermitian spectrum. Defaults to
            all of them.
        which: ``"largest"`` or ``"smallest"``, for `k`.
        method: An iterative method for a few of them, such as `stx.methods.Lanczos()` or
            `stx.methods.LOBPCG()`.
        key: A random key for the iterative method's start.
        metric: A square operator of the same shape. It must carry or imply the
            `stx.positive_definite` promise unless `homogeneous` is true.
        homogeneous: Return the pairs (α, β) of the whole spectrum.

    Returns:
        A lazy query whose value has shape ``(n,)`` or ``(k,)``, or ``(2, n)`` with rows
        α and β when `homogeneous` is true.

    Examples:
        The second eigenvalue of this pencil is infinite:

        >>> A, B = stx.diag(np.array([6.0, 5.0])), stx.diag(np.array([2.0, 0.0]))
        >>> alpha, beta = stx.compute(stx.eigvals(A, metric=B, homogeneous=True))
        >>> print(alpha.real, beta.real)
        [6. 5.] [2. 0.]
    """
    require_operator("eigvals", a)
    require_method("eigvals", method)
    if homogeneous:
        return PencilEigenvalues(
            operator=_homogeneous_pencil(
                "eigvals", a, metric, k=k, which=which, method=method, key=key
            )
        )
    if metric is None:
        return ordinary_eigvals(a, k=k, which=which, method=method, key=key)
    is_square(a)
    _end(which)
    require_operator("eigvals metric", metric)
    k = spectral_count(k, a.shape[0], method)
    pairs = Eigenpairs(operator=a, k=k, which=which, method=method, key=key, metric=metric)
    return MetricEigenvalues(
        operator=pairs.operator, k=pairs.k, which=which, method=pairs.method, key=key
    )


def eigenpairs(
    a: Operator,
    *,
    k: int | None = None,
    which: End = "largest",
    method: Method | None = None,
    key: Array | None = None,
    metric: Operator | None = None,
    homogeneous: bool = False,
) -> Eigenpairs | PencilEigenpairs:
    """Return (values, vectors), with unit-norm right eigenvectors as columns.

    A full Hermitian spectrum is algebraically ascending. Partial results start
    at the requested end. General eigenvalues are sorted by decreasing magnitude
    for a full spectrum, with ties in decreasing real and then imaginary order.
    Partial general spectra use magnitude at the requested end, largest by default.

    With a positive definite metric M, solve K V = M V Λ with unit M-norm
    columns. Hermitian K gives Vᴴ M V = I and also admits named LOBPCG.

    For ordinary Hermitian or normal eigenpairs, the columns form an orthonormal
    basis. First derivatives are available for full exact Hermitian spectra, also
    with a metric, whose derivatives include its variation, and for full exact general
    spectra with a metric. They need separated eigenvalues and a locally fixed column
    phase.

    With ``homogeneous=True`` the metric B can be any square operator, also a singular
    one, and the value is ``(pairs, V)`` for the whole spectrum. Column i of `pairs`
    holds α and β with β A v = α B v for the unit vector v in column i of V, so that
    λ = α / β, and β = 0 is an infinite eigenvalue. The pair has the scale of the
    pencil: |α| = ‖A v‖ and |β| = ‖B v‖. β is real and positive, except near an
    infinite eigenvalue, where |β| relative to the largest one is less than half of
    |α| relative to the largest one. There α is real and positive instead.

    The pairs are in the order of the decomposition. A pencil with det(A − λ B) = 0 for
    every λ has no spectrum and is `UNRESOLVED`, also when only rounding separates it
    from such a pencil. QZ runs on the CPU, as in `generalized_schur`. First derivatives
    are available at separated eigenvalues, also at an infinite one.

    Examples:
        >>> K = stx.dense(np.array([[2.0, 1.0], [1.0, 2.0]]), stx.hermitian)
        >>> values, vectors = stx.compute(stx.eigenpairs(K))
        >>> print(np.round(values, 4), np.abs(np.asarray(vectors)).round(4))
        [1. 3.] [[0.7071 0.7071]
         [0.7071 0.7071]]
        >>> values, vectors = stx.compute(stx.eigenpairs(K, k=1))
        >>> print(np.round(values, 4), vectors.shape)
        [3.] (2, 1)
    """
    require_operator("eigenpairs", a)
    if homogeneous:
        require_method("eigenpairs", method)
        return PencilEigenpairs(
            operator=_homogeneous_pencil(
                "eigenpairs", a, metric, k=k, which=which, method=method, key=key
            )
        )
    is_square(a)
    _end(which)
    k = spectral_count(k, a.shape[0], method)
    return Eigenpairs(operator=a, k=k, which=which, method=method, key=key, metric=metric)


def singular_triplets(
    a: Operator,
    *,
    k: int | None = None,
    left_metric: Operator | None = None,
    right_metric: Operator | None = None,
    method: Method | None = None,
    key: Array | None = None,
) -> SingularTriplets:
    """The singular triplets (U, s, V) of a, in decreasing singular-value order.

    With metrics M on the output space and N on the input space, the bases satisfy
    Uᴴ M U = Vᴴ N V = I, A V = U diag(s) and Aᴴ M U = N V diag(s). An omitted
    metric is the identity. With ordinary inner products the full thin SVD
    reconstructs A = U diag(s) Vᴴ.

    Exact triplets have first derivatives at separated, positive singular values
    with a locally fixed column phase. Metric derivatives include variations of
    both inner products. `stx.methods.RandomizedSVD` triplets have no derivative rules.

    Args:
        a: An m × n operator.
        k: Keyword-only. The number of largest triplets. Defaults to all
            min(m, n) of them.
        left_metric: An m × m metric M, which must carry or imply the
            `stx.positive_definite` promise.
        right_metric: An n × n metric N, which must carry or imply the
            `stx.positive_definite` promise.
        method: An iterative method for a few triplets, such as
            `stx.methods.RandomizedSVD()`.
        key: A random key for the iterative method's start.

    Returns:
        A lazy query whose value is ``(U, s, V)`` with shapes ``(m, k)``, ``(k,)``
        and ``(n, k)``.
    """
    require_operator("singular_triplets", a)
    require_method("singular_triplets", method)
    if left_metric is not None or right_metric is not None:
        metrics = []
        for metric, size in zip((left_metric, right_metric), a.shape, strict=True):
            if metric is None:
                metric = identity(size, dtype=a.dtype)
            else:
                require_operator("singular_triplets metric", metric)
            if metric.shape != (size, size):
                raise ValueError(f"expected a square metric of shape {(size, size)}")
            metrics.append(metric)
        a = _MetricMap(a, *metrics)
    k = spectral_count(k, min(a.shape, key=int), method)
    return SingularTriplets(operator=a, k=k, method=method, key=key)


def krylov_projection(
    a: Operator, b: Array, *, method: Arnoldi | Lanczos, steps: int | None = None
) -> KrylovProjection:
    """The Krylov decomposition A Q = Q H + r eᴴ started from the vector b.

    Q has orthonormal columns spanning the Krylov space of b, H is upper Hessenberg
    (tridiagonal for `stx.methods.Lanczos`), and r is the residual at the last active
    column. Unused columns and rows are zero after breakdown.

    Args:
        a: A square operator.
        b: The starting vector, of shape ``(n,)``.
        method: Unrestarted `stx.methods.Arnoldi()` or `stx.methods.Lanczos()`. Restarted Arnoldi
            returns Ritz pairs rather than this projection.
        steps: The number of Krylov steps. Defaults to the method's subspace size
            or iteration count.

    Returns:
        A lazy query whose value is ``(Q, H, r, active)``.
    """
    require_operator("krylov_projection", a)
    require_method("krylov_projection", method)
    is_square(a)
    vector_shape(a, b)
    if len(b.shape) != 1:
        raise ValueError("a Krylov projection needs one starting vector")
    if isinstance(method, Arnoldi):
        if method.num_restarts != 1:
            raise ValueError("a Krylov projection needs unrestarted Arnoldi")
        default = method.subspace_dim
    elif isinstance(method, Lanczos):
        default = method.max_iterations
    else:
        raise TypeError("a Krylov projection needs Arnoldi or Lanczos")
    width = (int(a.shape[0]) if default is None else default) if steps is None else steps
    if isinstance(width, bool) or not isinstance(width, Integral):
        raise ValueError("steps must be an integer")
    count_arg(width, a.shape[0])
    return KrylovProjection(operator=a, vector=b, steps=int(width), method=method)


# The planner binds both operands through the coefficient of the query.
@dataclass(frozen=True, repr=False, eq=False)
class _Pencil(Operator):
    _serializable: ClassVar[bool] = False
    bounded = False

    a: Operator
    b: Operator

    @property
    def shape(self):
        return self.a.shape

    @property
    def dtype(self):
        return working_dtype(self.a.dtype, self.b.dtype)


@dataclass(frozen=True, repr=False, eq=False)
class _MetricMap(Operator):
    """Bind both inner products to the coefficient for planning and differentiation."""

    coefficient: Operator
    left: Operator
    right: Operator
    bounded = False
    _serializable: ClassVar[bool] = False

    @property
    def shape(self):
        return self.coefficient.shape

    @property
    def dtype(self):
        return working_dtype(self.coefficient.dtype, self.left.dtype, self.right.dtype)
