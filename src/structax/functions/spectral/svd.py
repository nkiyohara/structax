"""Exact and randomized singular triplets with optional metrics."""

from ... import kernels
from ...calculus.named import start_vector
from ...calculus.spectral import singular_parts
from ...errors import Unsupported
from ...ir import ask, guard, hold, require, verify_promise
from ...kernels import streams
from ...methods import RandomizedSVD
from ...operators import DFT, Array, Dense, Diagonal, Identity, Operator, inv
from ...properties import hermitian, positive_definite
from ...queries import complex_dtype, dense_entries, diagonal, real_dtype, solve, working_precision
from ...result import Status
from ...rules import forms as factored_forms
from ...rules.core import fact, reduction
from ._common import (
    _GOLUB,
    _accurate,
    _action,
    _adjoint,
    _columns,
    _finite,
    _nonzero,
    _orthogonality_tolerance,
    _orthonormal,
    _phase,
    _positive_metric,
    _real_fourier_columns,
    _relation_tolerance,
    _structure_tolerance,
    matrix_array,
)
from .queries import SingularTriplets, _MetricMap, singular_triplets

_HALKO = "N. Halko, P.-G. Martinsson and J. A. Tropp, SIAM Rev. 53 (2011), Algs. 4.4 and 5.1"


@fact(
    _positive_metric,
    when=positive_definite,
    proof="Structax.SpectralExtra.positive_singular_metrics",
)
def positive_singular_metrics(a: _MetricMap):
    """Both inner products must be positive definite."""
    return a.left, a.right


def _metric_forms(a):
    return tuple(
        factored_forms.FormRequest(metric, factored_forms.sqrt_factor)
        for metric in (a.left, a.right)
    )


def _metric_result(a, left, values, right, k, *, approximate=False):
    phase = _phase(right)
    left, right = left * phase, right * phase
    mu, nv = _action(a.left, left), _action(a.right, right)
    tol = _relation_tolerance(a, left.dtype)
    eye = kernels.eye(n=values.shape[0], dtype=left.dtype)
    gram_tol = _orthogonality_tolerance(a, left.dtype)
    orthogonal = kernels.all(kernels.abs(_adjoint(left) @ mu - eye) <= gram_tol) & kernels.all(
        kernels.abs(_adjoint(right) @ nv - eye) <= gram_tol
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
            stored = metric.in_orientation(metric.matrix)
            error = kernels.abs(stored - _adjoint(stored))
            symmetry.append(
                verify_promise(
                    hermitian,
                    metric,
                    kernels.where(
                        _finite(stored),
                        kernels.all(
                            error
                            <= _structure_tolerance(a, left.dtype)
                            * kernels.max(kernels.abs(stored))
                        ),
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
    c, d = (factored_forms.sqrt_factor.parts(form)[0].H for form in forms)
    # Request the coefficient through its dense form, charging its materialization.
    ca = _action(c, ask(dense_entries(a.coefficient)))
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
    c, d = (factored_forms.sqrt_factor.parts(form)[0].H for form in forms)
    transformed = c @ a.coefficient @ inv(d)
    u, values, v = ask(singular_triplets(transformed, k=k, method=method, key=key))
    return _metric_result(a, ask(solve(c, u)), values, ask(solve(d, v)), k, approximate=True)


def _svd_forms(a):
    yield (factored_forms.FormRequest(a, factored_forms.isometric),)
    yield (factored_forms.FormRequest(a, factored_forms.dense),)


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
    if requests[0].shape == factored_forms.isometric:
        left, values, right = singular_parts(form)
        requested = min(map(int, a.shape)) if k is None else k
        if int(values.shape[0]) < requested:
            raise Unsupported("thin triplets need a complete basis for the zero singular values")
        dtype = working_precision(a)
        if dtype == real_dtype(a) and isinstance(right, DFT):
            # The phase-shifted left columns and the right DFT columns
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
        left, values, vh = kernels.svd(form.in_orientation(form.matrix))
        right = _adjoint(vh)

    phase = _phase(right)
    left, right = left * phase, right * phase
    rounding = _relation_tolerance(a, values.dtype)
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
    proof="Structax.RandNLA.randomized_svd_projection",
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
    omega = start_vector(a, key, (a.shape[1], width), tag=streams.RANDOMIZED_SVD)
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
        & _accurate(
            a.H, projected @ coordinates, left, right * values, _relation_tolerance(a, values.dtype)
        )
    )
    if wide:
        left, right = right, left
    phase = _phase(right)
    return left * phase, guard(values, valid), right * phase
