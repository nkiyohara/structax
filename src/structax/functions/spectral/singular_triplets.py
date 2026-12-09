"""Exact, metric, and randomized thin singular triplets."""

from dataclasses import dataclass
from typing import ClassVar

from ... import kernels
from ...backends import working_dtype
from ...errors import Unsupported
from ...fields import static
from ...ir import ask, guard, hold, require, verify_promise
from ...methods import Method, RandomizedSVD
from ...operators import Array, Dense, Diagonal, Fourier, Identity, Operator, identity, inv
from ...properties import Property, hermitian, positive_definite
from ...queries import (
    Query,
    complex_dtype,
    diagonal,
    matrix,
    real_dtype,
    solve,
    spectral_count,
    working_precision,
)
from ...result import Status
from ...rules import shapes
from ...rules.core import fact, reduction
from ...rules.named import start_vector
from ...rules.spectral import singular_parts
from ._common import (
    _GOLUB,
    _accurate,
    _action,
    _adjoint,
    _columns,
    _finite,
    _nonzero,
    _orthonormal,
    _phase,
    _positive_metric,
    _real_fourier_columns,
    _rounding,
    matrix_array,
)

_HALKO = "N. Halko, P.-G. Martinsson and J. A. Tropp, SIAM Rev. 53 (2011), Algs. 4.4 and 5.1"


@dataclass(frozen=True, repr=False, eq=False)
class _MetricMap(Operator):
    """Bind both inner products to the coefficient for planning and differentiation."""

    coefficient: Operator
    left: Operator
    right: Operator
    bounded = False
    serializable: ClassVar[bool] = False

    @property
    def shape(self):
        return self.coefficient.shape

    @property
    def dtype(self):
        return working_dtype(self.coefficient.dtype, self.left.dtype, self.right.dtype)


@dataclass(frozen=True, repr=False, kw_only=True)
class SingularTriplets(Query):
    """Thin left singular vectors, singular values and right singular vectors."""

    __module__ = __package__

    k: int | None = static(default=None)

    def result(self, properties: frozenset[Property]):
        m, n = self.operator.shape
        count = min((m, n), key=int) if self.k is None else self.k
        dtype = working_precision(self.operator)
        return ((m, count), dtype), ((count,), real_dtype(self.operator)), ((n, count), dtype)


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
    both inner products. `stx.RandomizedSVD` triplets have no derivative rules.

    Args:
        a: An m × n operator.
        k: Keyword-only. The number of largest triplets. Defaults to all
            min(m, n) of them.
        left_metric: An m × m metric M, which must carry or imply the
            `stx.positive_definite` promise.
        right_metric: An n × n metric N, which must carry or imply the
            `stx.positive_definite` promise.
        method: An iterative method for a few triplets, such as
            `stx.RandomizedSVD()`.
        key: A random key for the iterative method's start.

    Returns:
        A lazy query whose value is ``(U, s, V)`` with shapes ``(m, k)``, ``(k,)``
        and ``(n, k)``.
    """
    if left_metric is not None or right_metric is not None:
        metrics = []
        for metric, size in zip((left_metric, right_metric), a.shape, strict=True):
            if metric is None:
                metric = identity(size, dtype=a.dtype)
            if metric.shape != (size, size):
                raise ValueError(f"expected a square metric of shape {(size, size)}")
            metrics.append(metric)
        a = _MetricMap(a, *metrics)
    k = spectral_count(k, min(a.shape, key=int), method)
    return SingularTriplets(operator=a, k=k, method=method, key=key)


@fact(_positive_metric, when=positive_definite, proof="Structax.PolarSVD.metric_equivalence")
def positive_singular_metrics(a: _MetricMap):
    """Both inner products must be positive definite."""
    return a.left, a.right


def _metric_forms(a):
    return tuple(shapes.Request(metric, shapes.root) for metric in (a.left, a.right))


def _metric_result(a, left, values, right, k, *, approximate=False):
    phase = _phase(right)
    left, right = left * phase, right * phase
    mu, nv = _action(a.left, left), _action(a.right, right)
    tol = _rounding(a, left.dtype)
    eye = kernels.eye(n=values.shape[0], dtype=left.dtype)
    orthogonal = kernels.all(kernels.abs(_adjoint(left) @ mu - eye) <= tol) & kernels.all(
        kernels.abs(_adjoint(right) @ nv - eye) <= tol
    )
    valid = require(_finite(left, values, right) & orthogonal)
    op = a.coefficient
    accurate = _accurate(op, _action(op, right), right, left * values, tol) & _accurate(
        op.H, _action(op.H, mu), mu, nv * values, tol
    )
    residual = require(accurate, Status.NOT_CONVERGED if approximate else Status.UNRESOLVED)
    if not approximate:
        for name, item in (("left", left), ("values", values), ("right", right), ("mu", mu)):
            hold(name, item)
    symmetry = []
    for metric in (a.left, a.right):
        if isinstance(metric, Dense) and int(metric.shape[0]):
            stored = metric.oriented(metric.matrix)
            error = kernels.abs(stored - _adjoint(stored))
            symmetry.append(
                verify_promise(
                    hermitian,
                    metric,
                    kernels.where(
                        _finite(stored),
                        kernels.all(error <= tol * kernels.max(kernels.abs(stored))),
                        True,
                    ),
                )
            )
    return left[:, :k], guard(values[:k], valid, residual, *symmetry), right[:, :k]


@reduction(
    SingularTriplets,
    when=_positive_metric,
    where=lambda a: all(
        isinstance(part, (Diagonal, Identity)) for part in (a.coefficient, a.left, a.right)
    ),
    proof="Structax.PolarSVD.metric_equivalence",
)
def diagonal_metric_triplets(a: _MetricMap, k):
    """Whiten the diagonal entries and normalize the coordinate vectors in each metric."""
    entries, left, right = (ask(diagonal(x)) for x in (a.coefficient, a.left, a.right))

    def metric_scale(values, subject):
        finite = _finite(values)
        positive = kernels.all((values.real > 0) & kernels.eq(values.imag, 0))
        valid = verify_promise(positive_definite, subject, kernels.where(finite, positive, True))
        return guard(
            kernels.sqrt(kernels.where(values.real > 0, values.real, 1)), require(finite), valid
        )

    c, d = metric_scale(left, a.left), metric_scale(right, a.right)
    magnitudes = kernels.abs(entries)
    phase = kernels.where(magnitudes > 0, entries / _nonzero(magnitudes), 1)
    # Compute |a| c / d with a shared binary scale so either intermediate
    # product can exceed the working range while the final value is finite.
    ma, ea = kernels.frexp(magnitudes)
    mc, ec = kernels.frexp(c)
    md, ed = kernels.frexp(d)
    values = kernels.ldexp(ma * mc / md, ea + ec - ed)
    order = kernels.argsort(-values)
    eye = kernels.eye(n=a.shape[0], dtype=working_precision(a))
    u = _columns(eye * (phase / c), order)
    v = _columns(eye / d, order)
    s = kernels.gather(values, order)
    for name, item in (
        ("left", u),
        ("values", s),
        ("right", v),
        ("mu", _columns(eye * (phase * c), order)),
    ):
        hold(name, item)
    return u[:, :k], guard(s[:k], require(_finite(u, s, v))), v[:, :k]


@reduction(
    SingularTriplets,
    when=_positive_metric,
    forms=_metric_forms,
    proof="Structax.PolarSVD.metric_equivalence",
)
def metric_singular_triplets(a: _MetricMap, forms, k):
    """Reduce C A D⁻¹ to an ordinary SVD using factor actions and triangular solves."""
    c, d = (shapes.root.parts(form)[0].H for form in forms)
    # Request the coefficient through its dense form, charging its materialization.
    ca = _action(c, ask(matrix(a.coefficient)))
    transformed = _adjoint(ask(solve(d.H, _adjoint(ca))))
    u, values, vh = kernels.svd(transformed)
    return _metric_result(a, ask(solve(c, u)), values, ask(solve(d, _adjoint(vh))), k)


@reduction(
    SingularTriplets,
    forms=_metric_forms,
    when=_positive_metric,
    reference=_HALKO,
    method=RandomizedSVD,
    proof="Structax.PolarSVD.metric_equivalence",
)
def randomized_metric_triplets(a: _MetricMap, forms, k, method, key):
    """Sketch the transformed operator and verify the triplets in the original metrics."""
    c, d = (shapes.root.parts(form)[0].H for form in forms)
    transformed = c @ a.coefficient @ inv(d)
    u, values, v = ask(singular_triplets(transformed, k=k, method=method, key=key))
    return _metric_result(a, ask(solve(c, u)), values, ask(solve(d, v)), k, approximate=True)


def _svd_forms(a):
    yield (shapes.Request(a, shapes.isometric),)
    yield (shapes.Request(a, shapes.dense),)


@reduction(
    SingularTriplets,
    where=lambda a: not isinstance(a, _MetricMap),
    forms=_svd_forms,
    proof="Structax.Dense.svd",
    reference=f"{_GOLUB}, §8.6",
)
def exact_singular_triplets(a: Operator, forms, k: int | None, *, requests):
    """Read the thin SVD and verify both singular-vector equations on the operator."""
    (form,) = forms
    if requests[0].shape == shapes.isometric:
        left, values, right = singular_parts(form)
        requested = min(map(int, a.shape)) if k is None else k
        if int(values.shape[0]) < requested:
            raise Unsupported("thin triplets need a complete basis for the zero singular values")
        dtype = working_precision(a)
        if dtype == real_dtype(a) and isinstance(right, Fourier):
            # The phase-shifted left columns and the right Fourier columns
            # are conjugate pairs, including for nonsymmetric real circulants.
            left, right = (
                _real_fourier_columns(matrix_array(b, complex_dtype(a))) for b in (left, right)
            )
        elif dtype == real_dtype(a) and any(
            working_precision(b) != real_dtype(b) for b in (left, right)
        ):
            raise Unsupported("the real SVD needs a real singular basis")
        else:
            left, right = matrix_array(left, dtype), matrix_array(right, dtype)
        if int(values.shape[0]):
            order = kernels.argsort(-values)
            left, values, right = (
                _columns(left, order),
                kernels.gather(values, order),
                _columns(right, order),
            )
    else:
        left, values, vh = kernels.svd(form.oriented(form.matrix))
        right = _adjoint(vh)

    phase = _phase(right)
    left, right = left * phase, right * phase
    rounding = _rounding(a, values.dtype)
    valid = require(
        _finite(left, values, right)
        & _orthonormal(left)
        & _orthonormal(right)
        & _accurate(a, _action(a, right), right, left * values, rounding)
        & _accurate(a.H, _action(a.H, left), left, right * values, rounding)
    )
    if k is not None:
        hold("left", left)
        hold("values", values)
        hold("right", right)
    return left[:, :k], guard(values[:k], valid), right[:, :k]


@reduction(
    SingularTriplets,
    where=lambda a: not isinstance(a, _MetricMap),
    method=RandomizedSVD,
    proof="Structax.Dense.svd",
    reference=_HALKO,
)
def randomized_singular_triplets(a: Operator, k: int, method: RandomizedSVD, key: Array):
    """Read the thin triplets of the same keyed projection used by randomized svdvals."""
    dimension = min(map(int, a.shape))
    if k is None or not 0 < k < dimension:
        raise Unsupported(f"RandomizedSVD needs a partial count k smaller than {dimension}")
    width = min(k + int(method.oversampling), dimension - 1)
    wide = a.shape[0] < a.shape[1]
    if wide:
        a = a.H
    omega = start_vector(a, key, (a.shape[1], width))
    basis, _ = kernels.qr(_action(a, omega))
    for _ in range(method.power_iterations):
        right, _ = kernels.qr(_action(a.H, basis))
        basis, _ = kernels.qr(_action(a, right))
    projected = _action(a.H, basis)
    right, all_values, vh = kernels.svd(projected)
    coordinates = _adjoint(vh)[:, :k]
    left, values, right = basis @ coordinates, all_values[:k], right[:, :k]
    # AᴴU = VΣ is exact on the sketched range. The other equation has a
    # projection error controlled by the named sketch and power iterations.
    valid = require(
        _finite(left, all_values, right)
        & _orthonormal(left)
        & _orthonormal(right)
        & _accurate(a.H, projected @ coordinates, left, right * values, _rounding(a, values.dtype))
    )
    if wide:
        left, right = right, left
    phase = _phase(right)
    return left * phase, guard(values, valid), right * phase
