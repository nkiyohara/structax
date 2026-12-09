"""LTI state-space transformations and numerical algorithms."""

from math import factorial

import numpy as np

from ... import kernels as k
from ...answers import Diagnostics, Result, Status
from ...backends import canonical_dtype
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
    """Discretize ẋ = A x + B u by the bilinear (Tustin) transform with step dt.

    The discrete pair is Ā = (I − dt A/2)⁻¹ (I + dt A/2) and
    B̄ = (I − dt A/2)⁻¹ dt B.

    Args:
        transition: A diagonal, diagonal-plus-low-rank or dense operator A.
        b: The input matrix or vector B.
        dt: The real step.

    Returns:
        The pair ``(Ā, B̄)``: an operator of A's structure where possible, and an
        array.
    """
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
    """Discretize ẋ = A x + B u exactly by zero-order hold with step dt.

    The discrete pair is Ā = exp(dt A) and B̄ = ∫₀^dt exp(s A) ds B, which is exact
    when u is constant over each step.

    Args:
        transition: A diagonal, diagonal-plus-low-rank or dense operator A.
        b: The input matrix or vector B.
        dt: The real step.

    Returns:
        The pair ``(Ā, B̄)``.
    """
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


def time_scan(step, initial, arrays, *, reverse=False):
    """One linear-work recurrence, with a compiled loop on JAX."""
    import jax
    from array_api_compat import array_namespace

    from ...backends import backend_of

    if backend_of(initial).name == "jax":
        return jax.lax.scan(step, initial, arrays, reverse=reverse)
    xp = array_namespace(jax.tree.leaves(initial)[0])
    n = arrays[0].shape[0]
    carry, rows = initial, []
    for i in reversed(range(n)) if reverse else range(n):
        carry, row = step(carry, tuple(a[i] for a in arrays))
        rows.append(row)
    if reverse:
        rows.reverse()
    return carry, jax.tree.map(lambda *xs: xp.stack(xs), *rows)


def _double_covariance(pair):
    """Compose two steps using `Structax.ControlGramians.covariance_doubling`."""
    a, q = pair
    q = a @ q @ k.conj(k.transpose(a)) + q
    # Split large pairs before adding them. Small pairs can be added first,
    # which also preserves subnormal diagonal and off-diagonal entries.
    large = k.component_abs(q) > np.finfo(canonical_dtype(q)).max / 2
    large = large | k.transpose(large)
    small = k.where(large, 0, q)
    half = 0.5 * k.where(large, q, 0)
    return a @ a, 0.5 * (small + k.conj(k.transpose(small))) + (half + k.conj(k.transpose(half)))


def _compose_doublings(pair, steps, backend):
    if backend != "jax":
        for _ in range(int(steps)):
            pair = _double_covariance(pair)
        return pair

    from jax import checkpoint, lax

    # Static loop bounds support reverse AD. Skip inactive groups and rematerialize
    # active ones in the pullback. 64² covers products of finite float64 inputs.
    def group(i, pair):
        def active(pair):
            def body(j, pair):
                return lax.cond(64 * i + j < steps, _double_covariance, lambda p: p, pair)

            return lax.fori_loop(0, 64, body, pair)

        return lax.cond(64 * i < steps, active, lambda p: p, pair)

    return lax.fori_loop(0, 64, checkpoint(group), pair)


def van_loan_step(
    drift, diffusion, dt, *, scaling="auto", return_result: bool = False
) -> tuple[Array, Array] | Result[tuple[Array, Array]]:
    """The exact transition and integrated diffusion of a linear SDE over dt.

    For dx = A x dt + dβ with diffusion Q = Cov(dβ)/dt, the transition is
    F = exp(dt A) and the covariance is ∫₀^dt exp(s A) Q exp(s Aᴴ) ds, computed
    from one block matrix exponential (C. F. Van Loan, *Computing Integrals
    Involving the Matrix Exponential*, IEEE TAC 23 (1978),
    https://doi.org/10.1109/TAC.1978.1101743). The result is checked: negative
    intervals and violations of Hermitian positive semidefiniteness report
    `VIOLATED`, and nonfinite inputs or outputs report `UNRESOLVED`.

    The upper-right block is the variation-of-constants integral
    M₁₂ = ∫₀^dt exp(−(dt − s) A) Q exp(s Aᴴ) ds, so F M₁₂ is the covariance above,
    Hermitian without projection. Small intervals retain the literal Van Loan
    product.

    Args:
        drift: The square drift matrix A.
        diffusion: The square diffusion matrix Q, the instantaneous covariance
            rather than its square root.
        dt: A real, nonnegative scalar, or a vector of intervals. Vector intervals
            add a leading axis to both outputs.
        scaling: ``"auto"`` evaluates stiff steps on a shorter interval and
            composes them by covariance doubling; ``"none"`` evaluates the original
            block exponential.

    Returns:
        The pair ``(transition, covariance)``. Pass `return_result=True` for a
        checked `Result` with one status per interval.
    """
    from array_api_compat import array_namespace

    from ...backends import backend_of, canonical_dtype
    from ...kernels.semisep_mimo import semisep_matrix_exponential

    if scaling not in ("auto", "none"):
        raise ValueError("scaling must be 'auto' or 'none'")
    drift, diffusion = array_input(drift, 2), array_input(diffusion, 2)
    n = drift.shape[0]
    if not n or drift.shape != (n, n) or diffusion.shape != (n, n):
        raise ValueError("drift and diffusion must have the same nonempty square shape")
    dtype = np.result_type(canonical_dtype(drift), canonical_dtype(diffusion))
    if dtype.kind not in "fc":
        dtype = np.dtype("float64")
    elif dtype == np.float16:
        dtype = np.dtype("float32")
    drift, diffusion = k.astype(drift, dtype=dtype), k.astype(diffusion, dtype=dtype)
    xp = array_namespace(drift)
    if hasattr(dt, "shape"):
        if len(dt.shape) not in (0, 1) or canonical_dtype(dt).kind == "c":
            raise ValueError("dt must be a real scalar or a one-dimensional array")
        nonnegative, finite_dt = dt >= 0, xp.isfinite(dt)
    else:
        # A negative Python interval can round to signed zero in the working dtype.
        supplied = np.asarray(dt)
        if supplied.ndim not in (0, 1) or supplied.dtype.kind not in "biuf":
            raise ValueError("dt must be a real scalar or a one-dimensional array")
        device = getattr(drift, "device", None)
        nonnegative = xp.asarray(supplied >= 0, device=device)
        finite_dt = xp.asarray(np.isfinite(supplied), device=device)
        dt = xp.asarray(supplied, dtype=xp.real(drift).dtype, device=device)
    finite = xp.all(xp.isfinite(drift)) & xp.all(xp.isfinite(diffusion))
    diffusion = xp.where(finite, diffusion, xp.zeros_like(diffusion))
    drift = xp.where(finite, drift, xp.zeros_like(drift))
    scale = xp.max(xp.abs(xp.real(diffusion)))
    if dtype.kind == "c":
        scale = xp.maximum(scale, xp.max(xp.abs(xp.imag(diffusion))))
    normalized = diffusion / xp.where(scale > 0, scale, 1)
    tol = 8 * n * np.finfo(dtype).eps
    hermitian = xp.max(xp.abs(normalized - k.conj(k.transpose(normalized)))) <= tol
    diagonal_ok = xp.all(k.real(k.diagonal(diffusion)) >= 0)
    least = xp.min(xp.linalg.eigvalsh(xp.where(hermitian, normalized, xp.zeros_like(normalized))))
    status = xp.where(least < 0, int(Status.UNRESOLVED), int(Status.OK))
    admissible = hermitian & diagonal_ok & (least >= -tol) & nonnegative
    status = xp.where(admissible, status, int(Status.VIOLATED))
    status = xp.astype(
        xp.where(finite & finite_dt & xp.isfinite(least), status, int(Status.UNRESOLVED)),
        xp.int32,
    )
    status = xp.where((status == 0) & ~xp.isfinite(dt), int(Status.UNRESOLVED), status)
    diagnostics = Diagnostics(origin="van_loan_step")
    backend = backend_of(drift).name
    if scaling == "auto":
        magnitude = xp.max(xp.abs(drift))
        unit = xp.where(magnitude > 0, magnitude, 1)
        row_norm = xp.max(xp.sum(xp.abs(drift / unit), axis=1))
        log_norm = xp.log2(unit) + xp.log2(xp.where(row_norm > 0, row_norm, 1))
        max_diffusion = xp.max(xp.abs(diffusion))

    if len(dt.shape) == 1 and not dt.shape[0]:
        empty = k.zeros((0, n, n), dtype=dtype, like=drift)
        return Result((empty, empty), status, diagnostics) if return_result else (empty, empty)

    def step(interval):
        h = interval
        amplitude = 1
        if scaling == "auto":
            # Size the drift step in logarithms: ||F|| * dt can overflow even
            # when exp(F dt) and the covariance are both representable.
            log_dt = xp.log2(xp.where(xp.abs(interval) > 0, xp.abs(interval), 1))
            exponent = xp.ceil(xp.maximum(0, log_norm + log_dt))
            steps = xp.astype(
                xp.where((magnitude > 0) & (interval != 0) & xp.isfinite(exponent), exponent, 0),
                xp.int32,
            )
            half = steps // 2
            h = interval * xp.exp2(-xp.astype(half, xp.real(drift).dtype))
            h = h * xp.exp2(-xp.astype(steps - half, xp.real(drift).dtype))
            # Balance the off-diagonal block separately. Its scale is linear
            # in the answer, including for weak drift over very long intervals.
            load = xp.abs(h) * max_diffusion
            exponent = xp.minimum(
                np.finfo(dtype).maxexp - 1, xp.ceil(xp.log2(xp.maximum(load / 4, 1)))
            )
            amplitude = xp.exp2(exponent)
        top = k.concatenate((-drift, diffusion / amplitude), axis=1)
        bottom = k.concatenate(
            (k.zeros((n, n), dtype=dtype, like=drift), k.conj(k.transpose(drift))), axis=1
        )
        exponential = semisep_matrix_exponential(
            k.astype(h, dtype=dtype) * k.concatenate((top, bottom))
        )
        transition = k.conj(k.transpose(exponential[n:, n:]))
        covariance = k.matmul(transition, exponential[:n, n:])
        if scaling == "auto":
            transition, covariance = _compose_doublings((transition, covariance), steps, backend)
            covariance = covariance * amplitude
        return transition, covariance

    def checked(interval, code):
        if backend == "jax":
            from jax import lax

            def invalid(t):
                missing = xp.full_like(drift, float("nan"))
                return missing, missing

            f, q = lax.cond(code == 0, step, invalid, interval)
        elif code == 0:
            f, q = step(interval)
        else:
            missing = xp.full_like(drift, float("nan"))
            return missing, missing, code
        resolved = xp.all(xp.isfinite(f)) & xp.all(xp.isfinite(q))
        code = xp.where((code == 0) & ~resolved, int(Status.UNRESOLVED), code)
        return xp.where(code == 0, f, float("nan")), xp.where(code == 0, q, float("nan")), code

    if not len(dt.shape):
        f, q, status = checked(dt, status)
    elif backend == "jax":
        from jax import lax

        f, q, status = lax.map(lambda pair: checked(*pair), (dt, status))
    else:
        rows = [checked(t, code) for t, code in zip(dt, status, strict=True)]
        f, q, status = (xp.stack(column) for column in zip(*rows, strict=True))
    return Result((f, q), status, diagnostics) if return_result else (f, q)
