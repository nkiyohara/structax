"""LTI state-space transformations and numerical algorithms."""

from math import factorial

import numpy as np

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


def _step_inputs(transition, b, dt, *, matrix_input=False):
    if not isinstance(transition, Operator):
        raise TypeError("transition must be a Structax operator")
    dimensions = len(np.shape(b)) if matrix_input else 1
    if dimensions not in (1, 2):
        raise ValueError("input must be a vector or a matrix")
    b = array_input(b, dimensions)
    dt = _scalar(dt, b)
    if transition.shape != (b.shape[0], b.shape[0]):
        raise ValueError("transition must be square and match b")
    return b, dt, working_precision(transition, b, dt)


def bilinear_step(transition: Operator, b, dt) -> tuple[Operator, Array]:
    """Discretize a continuous transition and input by the bilinear transform."""
    b, dt, dtype = _step_inputs(transition, b, dt)
    if not b.shape[0] and isinstance(transition, Dense):
        return identity(0, dtype=dtype), k.astype(b, dtype=dtype)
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
        unit = identity(transition.shape[0], dtype=dtype)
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
    """Discretize diagonal, DPLR or dense transitions exactly by zero-order hold."""
    b, dt, dtype = _step_inputs(transition, b, dt, matrix_input=True)
    if not isinstance(transition, (Diagonal, Identity)):
        from ...kernels.semisep_mimo import semisep_matrix_exponential

        if not isinstance(transition, Dense) and _dplr_indices(transition) is None:
            raise ValueError("zero-order hold needs a diagonal, DPLR, or dense transition")
        vector = len(b.shape) == 1
        inputs = b[:, None] if vector else b
        r, p = inputs.shape
        matrix = k.astype(_direct(transition, _eye(r, k.astype(b, dtype=dtype))), dtype=dtype)
        top = k.concatenate((matrix, k.astype(inputs, dtype=dtype)), axis=1)
        bottom = k.zeros((p, r + p), dtype=dtype, like=b)
        exponential = semisep_matrix_exponential(
            k.astype(dt, dtype=dtype) * k.concatenate((top, bottom))
        )
        discrete_b = exponential[:r, r:]
        return Dense(exponential[:r, :r]), discrete_b[:, 0] if vector else discrete_b
    lam = _diagonal_values(transition, b, dtype)
    exponent = dt * lam
    small = k.abs(exponent) <= 0.5
    # phi_1(z) = sum z^j/(j+1)!. Horner evaluation avoids the cancellation
    # in the quotient's derivative. At |z| <= 1/2, degree 16 resolves both
    # the value and its derivative to double precision, including z = 0.
    series = 1 / 355687428096000  # 1 / 17!
    argument = k.where(small, exponent, 0)
    for j in range(15, -1, -1):
        series = 1 / factorial(j + 1) + argument * series
    # Keep the inactive quotient finite in both forward and reverse AD.
    safe = k.where(small, 1, exponent)
    ratio = _lti_expm1(safe) / safe
    scale = dt * k.where(small, series, ratio)
    return diag(k.exp(exponent)), b * (scale[:, None] if len(b.shape) == 2 else scale)


def van_loan_step(drift, diffusion, dt) -> tuple[Array, Array]:
    """Return the exact transition and integrated diffusion of a linear SDE.

    ``drift`` and ``diffusion`` are square arrays; diffusion is the instantaneous
    covariance, not its square root. ``dt`` is a real, nonnegative scalar or a
    vector of intervals. Vector intervals add a leading axis to both outputs.
    The caller promises that diffusion is Hermitian positive semidefinite.

    Van Loan, *Computing Integrals Involving the Matrix Exponential*, IEEE TAC
    23 (1978), https://doi.org/10.1109/TAC.1978.1101743.

    The upper-right block is the variation-of-constants integral
    M12 = integral exp(-(dt-s) A) Q exp(s A.H) ds. Consequently F M12 is
    integral exp(s A) Q exp(s A.H) ds, which is Hermitian without projection.
    No symmetrization, jitter, or division by dt is used, including at dt=0.
    """
    from ...backends import canonical_dtype
    from ...kernels.semisep_mimo import semisep_matrix_exponential

    drift, diffusion = array_input(drift, 2), array_input(diffusion, 2)
    n = drift.shape[0]
    if not n or drift.shape != (n, n) or diffusion.shape != (n, n):
        raise ValueError("drift and diffusion must have the same nonempty square shape")
    if not hasattr(dt, "shape"):
        dt = _scalar(dt, k.real(drift))
    if len(dt.shape) not in (0, 1) or canonical_dtype(dt).kind == "c":
        raise ValueError("dt must be a real scalar or a one-dimensional array")
    dtype = np.result_type(canonical_dtype(drift), canonical_dtype(diffusion))
    if dtype.kind not in "fc":
        dtype = np.dtype("float64")
    drift, diffusion = k.astype(drift, dtype=dtype), k.astype(diffusion, dtype=dtype)
    top = k.concatenate((-drift, diffusion), axis=1)
    bottom = k.concatenate(
        (k.zeros((n, n), dtype=dtype, like=drift), k.conj(k.transpose(drift))), axis=1
    )
    generator = k.concatenate((top, bottom))
    if len(dt.shape) == 1 and not dt.shape[0]:
        empty = k.zeros((0, n, n), dtype=dtype, like=drift)
        return empty, empty

    def step(interval):
        exponential = semisep_matrix_exponential(k.astype(interval, dtype=dtype) * generator)
        transition = k.conj(k.transpose(exponential[n:, n:]))
        covariance = k.matmul(transition, exponential[:n, n:])
        valid = k.isfinite(interval) & (interval >= 0)
        return tuple(k.where(valid, value, float("nan")) for value in (transition, covariance))

    if not len(dt.shape):
        return step(dt)
    # Native batching keeps JAX's compiled program independent of the interval count.
    from ...backends import backend_of

    if backend_of(drift).name == "jax":
        from jax import vmap

        return vmap(step)(dt)
    rows = [step(dt[i]) for i in range(dt.shape[0])]
    return tuple(k.concatenate(tuple(row[j][None] for row in rows)) for j in (0, 1))
