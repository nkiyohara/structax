"""LTI state-space transformations and numerical algorithms."""

from ... import kernels as k
from ...errors import Unsupported
from ...ir import ask
from ...operators import (
    Array,
    Dense,
    Diagonal,
    Identity,
    Operator,
    diag,
    identity,
    inv,
    low_rank,
)
from ...operators.helpers import (
    array_input,
)
from ...queries import (
    apply,
    diagonal,
    working_precision,
)
from .operators import (
    _CONJUGATED,
    _core_solve,
    _diagonal_values,
    _direct,
    _dplr_arrays,
    _dplr_indices,
    _dplr_inverse_parts,
    _dplr_resolved,
    _eye,
    _feedthrough,
    _scalar,
)


def _planned(a, x):
    return ask(apply(a, x), columns=True)


def _constant_diagonal(a):
    dtype = diagonal(a).result(frozenset())[1]
    b, c = k.astype(a.b, dtype=dtype), k.astype(a.c, dtype=dtype)
    value = k.sum(c * b) + _feedthrough(a, dtype)
    return k.conj(value) if a.orientation in _CONJUGATED else value


def _step_inputs(transition, b, dt):
    if not isinstance(transition, Operator):
        raise TypeError("transition must be a Structax operator")
    b = array_input(b, 1)
    dt = _scalar(dt, b)
    if transition.shape != (b.shape[0], b.shape[0]):
        raise ValueError("transition must be square and match b")
    return b, dt, working_precision(transition, b, dt)


def bilinear_step(transition: Operator, b, dt) -> tuple[Operator, Array]:
    """Discretize a continuous transition and input by the bilinear transform."""
    b, dt, dtype = _step_inputs(transition, b, dt)
    if not b.shape[0] and isinstance(transition, Dense):
        return identity(0, dtype), k.astype(b, dtype=dtype)
    half = k.astype(dt, dtype=dtype) / 2
    if isinstance(transition, (Diagonal, Identity)):
        scaled = half * _diagonal_values(transition, b, dtype)
        return diag((1 + scaled) / (1 - scaled)), dt * b / (1 - scaled)
    if (base := _dplr_indices(transition)) is not None:
        lam, u, w = _dplr_arrays(transition, base, b, dtype, _direct)
        scaled, u = half * lam, half * u
        denominator = 1 - scaled
        inverse, left, right, core, valid = _dplr_inverse_parts(
            denominator, u, w, k.maximum(1, k.abs(scaled))
        )
        right, solved = _core_solve(core, right)
        right = k.where(valid & solved, right, float("nan"))
        discrete = diag(2 * inverse - 1) + low_rank(2 * left, k.conj(k.transpose(right)))
        rhs = k.astype(dt * b, dtype=dtype)
        value = inverse * rhs + k.matmul(left, k.matmul(right, rhs))
        resolved = _dplr_resolved(denominator, u, w, value, rhs)
        return discrete, k.where(valid & solved & resolved, value, float("nan"))
    if isinstance(transition, Dense):
        matrix = k.astype(transition.oriented(transition.matrix), dtype=dtype)
        unit = identity(transition.shape[0], dtype)
        scaled = transition * half
        system = _eye(transition.shape[0], b) - half * matrix
        discrete_b, valid = _core_solve(system, k.astype(dt * b, dtype=dtype))
        discrete_b = k.where(valid, discrete_b, float("nan"))
        return inv(unit - scaled) @ (unit + scaled), discrete_b
    raise Unsupported("bilinear_step requires a diagonal, DPLR, or dense transition")


@k.kernel(result=lambda x: (x.shape, x.dtype), flops=lambda x: x.shape[0])
def _lti_expm1(x):
    """Evaluate exp(x) − 1 accurately near zero."""


def zoh_step(transition: Operator, b, dt) -> tuple[Operator, Array]:
    """Discretize a diagonal continuous transition by zero-order hold."""
    b, dt, dtype = _step_inputs(transition, b, dt)
    if not isinstance(transition, (Diagonal, Identity)):
        raise ValueError("zero-order hold needs a diagonal transition")
    lam = _diagonal_values(transition, b, dtype)
    exponent = dt * lam
    zero = k.eq(exponent, 0)
    ratio = _lti_expm1(exponent) / k.where(zero, 1, exponent)
    return diag(k.exp(exponent)), dt * b * k.where(zero, 1 + exponent / 2, ratio)
