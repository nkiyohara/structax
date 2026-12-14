"""Principal angles between orthonormal frames."""

from dataclasses import dataclass
from math import pi, sqrt
from typing import ClassVar

from .. import checks, kernels
from ..backends import register_kinds, working_dtype
from ..fields import array_leaves
from ..ir import guard, hold, require, verify_promise
from ..operators import Array, Dense, Operator, Orthonormal, dense
from ..properties import isometric, unitary
from ..queries import Query, real_dtype, working_precision
from ..result import Status
from ..rules import forms as factored_forms
from ..rules.core import Pullback, derivative, properties_of, reduction, tangent
from .spectral import matrix_array

_PROOF = "Structax.SymplecticAngles."
_BJORCK_GOLUB = (
    "Å. Björck and G. H. Golub, Numerical Methods for Computing Angles between Linear "
    "Subspaces, Math. Comp. (1973), https://doi.org/10.1090/S0025-5718-1973-0348991-3"
)


@dataclass(frozen=True, repr=False, eq=False)
class _Frames(Operator):
    _serializable: ClassVar[bool] = False
    bounded = False

    wide: Operator
    narrow: Operator

    @property
    def shape(self):
        return self.narrow.shape

    @property
    def dtype(self):
        return working_dtype(self.wide.dtype, self.narrow.dtype)


@dataclass(frozen=True, repr=False, kw_only=True)
class PrincipalAngles(Query):
    """Ascending angles in radians between the column spaces of two frames."""

    def output_spec(self, properties):
        return self.operator.shape[1:], real_dtype(self.operator)


def principal_angles(u: Operator | Array, v: Operator | Array) -> Query:
    """The principal angles between the column spaces of orthonormal frames U and V.

    The cosines of the angles are the singular values of Uᴴ V (Björck and Golub,
    1973). Derivatives are defined for separated angles in the interior of
    [0, π/2].

    Args:
        u: An n × p array or operator with orthonormal columns.
        v: An n × q array or operator with orthonormal columns.

    Returns:
        A lazy query whose value holds min(p, q) angles in radians, in ascending
        order and in [0, π/2].

    Raises:
        ValueError: If the frames have different numbers of rows.
    """
    u = u if isinstance(u, Operator) else dense(u)
    v = v if isinstance(v, Operator) else dense(v)
    if u.shape[0] != v.shape[0]:
        raise ValueError("principal angle frames must have the same number of rows")
    wide, narrow = (u, v) if int(u.shape[1]) >= int(v.shape[1]) else (v, u)
    return PrincipalAngles(operator=_Frames(wide, narrow))


def _frame_matrix(frame):
    return matrix_array(frame, working_precision(frame))


def _frame_check(frame, entries):
    gram = entries.conj().T @ entries
    eye = kernels.eye(n=gram.shape[0], dtype=gram.dtype)
    tolerance = min(0.25, checks.orthogonality_tolerance(entries.shape[0], entries.dtype))
    finite = kernels.all(kernels.isfinite(entries))
    valid = kernels.all(kernels.isfinite(gram)) & kernels.all(
        kernels.abs(gram - eye) <= tolerance * kernels.maximum(1, kernels.abs(gram))
    )
    valid = kernels.where(finite, valid, True)
    if isinstance(frame, Orthonormal) and frame.orientation in ("plain", "conjugate"):
        return require(finite), verify_promise(isometric, frame, valid)
    return require(finite), require(valid, Status.VIOLATED)


def _arcsin(x):
    # The imaginary part is the angle of a point on the unit circle.
    # The selected arguments are at most 1/√2.
    return kernels.log(kernels.sqrt((1 - x) * (1 + x)) + 1j * x).imag


def _stored(frame):
    return isinstance(frame, (Dense, Orthonormal))


def _frame_forms(a):
    if int(a.wide.shape[1]) > int(a.wide.shape[0]):
        return ()
    return tuple(
        factored_forms.FormRequest(frame, factored_forms.dense)
        for frame in (a.wide, a.narrow)
        if not _stored(frame)
    )


def _full_frame(a):
    for frame, other in ((a.wide, a.narrow), (a.narrow, a.wide)):
        if frame.shape[0] == frame.shape[1] and unitary in properties_of(frame):
            if _stored(other) or isometric in properties_of(other):
                return True
    return False


def _needs_verification(frame):
    return _stored(frame) or bool(array_leaves(frame))


@reduction(
    PrincipalAngles,
    where=_full_frame,
    forms=lambda a: tuple(
        factored_forms.FormRequest(frame, factored_forms.dense)
        for frame in (a.wide, a.narrow)
        if _needs_verification(frame) and not _stored(frame)
    ),
    proof=_PROOF + "principal_angles_complement",
)
def full_space_angles(a: _Frames, forms):
    """Every column of an orthonormal frame belongs to the full space."""
    formed = iter(forms)
    statuses = []
    for frame in (a.wide, a.narrow):
        if _needs_verification(frame):
            entries = _frame_matrix(frame if _stored(frame) else next(formed))
            statuses.extend(_frame_check(frame, entries))
    return guard(kernels.zeros(a.shape[1:], dtype=real_dtype(a)), *statuses)


@reduction(
    PrincipalAngles,
    forms=_frame_forms,
    proof=_PROOF + "principal_angles_complement",
    reference=_BJORCK_GOLUB,
)
def frame_principal_angles(a: _Frames, forms):
    """Match descending overlap singular values with ascending residual singular values."""
    if int(a.wide.shape[1]) > int(a.wide.shape[0]):
        values = kernels.zeros(a.shape[1:], dtype=real_dtype(a))
        return guard(values, require(kernels.constant(value=False, dtype=bool), Status.VIOLATED))
    formed = iter(forms)
    u, v = (
        _frame_matrix(frame if _stored(frame) else next(formed)) for frame in (a.wide, a.narrow)
    )
    statuses = (*_frame_check(a.wide, u), *_frame_check(a.narrow, v))
    if not int(v.shape[1]):
        return guard(kernels.zeros((0,), dtype=real_dtype(a), like=v), *statuses)

    dtype = working_precision(a)
    u, v = kernels.astype(u, dtype=dtype), kernels.astype(v, dtype=dtype)
    cross = u.conj().T @ v
    residual = v - u @ cross
    left, cosine, right_h = kernels.svd(cross)
    r_left, reversed_sine, r_right_h = kernels.svd(residual)
    sine = kernels.flip(reversed_sine)
    small = cosine > 1 / sqrt(2)
    small_sine = kernels.where(small, -kernels.maximum(-1 / sqrt(2), -sine), 0)
    large_cosine = kernels.where(small, 0, cosine)
    small_angles = -kernels.maximum(-pi / 4, -_arcsin(small_sine))
    large_angles = kernels.maximum(pi / 4, pi / 2 - _arcsin(large_cosine))
    angles = kernels.where(small, small_angles, large_angles)

    hold("wide", u)
    hold("narrow", v)
    hold("cosine", cosine)
    hold("sine", sine)
    hold("small", small)
    hold("cross_left", left)
    hold("cross_right", right_h.conj().T)
    hold("residual_left", r_left)
    hold("residual_right", r_right_h.conj().T)
    return guard(angles, *statuses)


def _singular_change(left, change, right):
    return kernels.sum((left.conj() * (change @ right)).real, axis=0)


def _angle_variation(value, held, varied):
    u, v = held["wide"], held["narrow"]
    du = matrix_array(varied.wide, u.dtype)
    dv = matrix_array(varied.narrow, v.dtype)
    overlap_change = du.conj().T @ v + u.conj().T @ dv
    residual_change = dv - du @ (u.conj().T @ v) - u @ overlap_change
    ds = kernels.flip(
        _singular_change(held["residual_left"], residual_change, held["residual_right"])
    )
    dc = _singular_change(held["cross_left"], overlap_change, held["cross_right"])
    small = held["small"]
    # Mask the unused branch before taking a square root.
    argument = kernels.where(small, held["sine"], held["cosine"])
    rounding = checks.gap_tolerance(max(u.shape, key=int), value.dtype)
    floor = checks.pivot_tolerance(max(u.shape, key=int), value.dtype)
    interior = (held["sine"] > floor) & (held["cosine"] > floor)
    separated = kernels.all(value[1:] - value[:-1] > rounding)
    valid = require(kernels.all(interior) & separated)
    slopes = kernels.where(small, ds, -dc) / kernels.sqrt((1 - argument) * (1 + argument))
    return guard(slopes, valid)


@tangent(PrincipalAngles, proof=_PROOF + "principal_angles_variation")
def principal_angles_tangent(query: PrincipalAngles, value, d, *, held):
    """Differentiate each selected singular value against its fixed singular vectors."""
    if not held:
        return value
    return d(lambda q: _angle_variation(value, held, q.operator))


@derivative(PrincipalAngles, proof=_PROOF + "principal_angles_variation")
def principal_angles_pullback(query: PrincipalAngles, value, cotangent, *, held):
    """Transpose the singular-value variation in the real inner product."""
    if not held:
        return Pullback({}, lambda _: kernels.zeros((), dtype=value.dtype))
    return Pullback({}, lambda a: kernels.sum(cotangent * _angle_variation(value, held, a)))


rules = (
    full_space_angles,
    frame_principal_angles,
    principal_angles_tangent,
    principal_angles_pullback,
)


register_kinds()
