"""Finite-horizon feedback gains, affine controls and values."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
from typing import Any

from array_api_compat import array_namespace

from .._domain import adjoint as _adjoint
from .._domain import default_rtol, pd_status
from .._domain import stop_gradient as _stop
from ..api.defaults import default_rules
from ..api.domain_functions import domain_function
from ..backends import array_dtype, backend_of, register_kinds
from ..families.lti_state_space.algorithms import time_scan
from ..fields import PyTreeNode, array_leaves, map_leaves
from ..limits import Limits, strict_bool
from ..operators import Array
from ..result import Diagnostics, Result, Status
from ..rules import Rules
from ._numerics import _checked_solve, _norm, _unit


@dataclass(frozen=True)
class FiniteHorizonLQR(PyTreeNode):
    """The solution of a finite-horizon LQR problem over T stages.

    Attributes:
        value_matrices: The value-function Hessians P[t], of shape ``(T + 1, n, n)``.
        value_vectors: The value-function gradients p[t], of shape ``(T + 1, n)``.
        gains: The feedback gains K[t], of shape ``(T, m, n)``.
        offsets: The feedforward offsets k[t], of shape ``(T, m)``.
        states: The optimal states, of shape ``(T + 1, n)``, when `initial_state` was given.
        controls: The optimal controls, of shape ``(T, m)``, when `initial_state` was given.
        cost: The optimal total cost, when `initial_state` was given.
    """

    value_matrices: Any
    value_vectors: Any
    gains: Any
    offsets: Any
    states: Any
    controls: Any
    cost: Any


register_kinds(FiniteHorizonLQR)


@domain_function
def finite_horizon_lqr(
    a: Array,
    b: Array,
    q: Array,
    r: Array,
    *,
    terminal_q: Array | None = None,
    cross_cost: Array | None = None,
    linear_state: Array | None = None,
    linear_control: Array | None = None,
    terminal_linear: Array | None = None,
    offset: Array | None = None,
    initial_state: Array | None = None,
    horizon: int | None = None,
    rules: Rules | None = None,
    limits: Limits | None = None,
    verify_residuals: bool = True,
) -> Result[FiniteHorizonLQR]:
    """Minimize a finite-horizon quadratic cost with affine dynamics and costs.

    The stage cost is xᴴqx + uᴴru + 2 Re(xᴴsu + linear_stateᴴx + linear_controlᴴu).
    Dynamics are x[t+1] = a[t] x[t] + b[t] u[t] + offset[t]. Stage arrays may
    be constant or vary over a common horizon (default one for constant inputs).
    The terminal quadratic defaults to the final q and terminal_linear to zero.
    The optimal policy is u[t] = −K[t] x[t] − k[t]. Each minimizing step uses
    `Structax.ControlGramians.bellman_minimum`.

    Args:
        a: The state matrix, ``(n, n)`` or ``(T, n, n)``.
        b: The input matrix, ``(n, m)`` or ``(T, n, m)``.
        q: The state weight, ``(n, n)`` or ``(T, n, n)``.
        r: The control weight, ``(m, m)`` or ``(T, m, m)``.
        terminal_q: The terminal state weight, ``(n, n)``.
        cross_cost: The cross weight, ``(n, m)`` or ``(T, n, m)``.
        linear_state: The linear state cost, ``(n,)`` or ``(T, n)``.
        linear_control: The linear control cost, ``(m,)`` or ``(T, m)``.
        terminal_linear: The linear terminal cost, ``(n,)``.
        offset: The dynamics offset, ``(n,)`` or ``(T, n)``.
        initial_state: An initial state, to also return the optimal trajectory and its cost.
        horizon: The number of stages T, when every stage array is constant.
        limits: Resource limits for the constituent plans.
        rules: The rules the constituent plans may use.

    Returns:
        A `FiniteHorizonLQR`, or its checked `Result` with `.results(...)`.
    """
    verify_residuals = strict_bool(verify_residuals)
    arguments = (
        a,
        b,
        q,
        r,
        terminal_q,
        cross_cost,
        linear_state,
        linear_control,
        terminal_linear,
        offset,
        initial_state,
    )
    backend = backend_of(*arguments)
    values = tuple(None if v is None else backend.asarray(v) for v in arguments)
    (
        a,
        b,
        q,
        r,
        terminal_q,
        cross_cost,
        linear_state,
        linear_control,
        terminal_linear,
        offset,
        initial_state,
    ) = values
    xp = array_namespace(*(v for v in values if v is not None))
    if b.ndim not in (2, 3):
        raise ValueError("b must be a matrix or a sequence of matrices")
    n, m = b.shape[-2:]
    if not n or not m or any(array_dtype(v).kind not in "fc" for v in values if v is not None):
        raise ValueError("LQR requires nonempty state and control dimensions and inexact arrays")
    dtype = xp.result_type(*(v.dtype for v in values if v is not None))
    specs = (
        (a, (n, n)),
        (b, (n, m)),
        (q, (n, n)),
        (r, (m, m)),
        (cross_cost, (n, m)),
        (linear_state, (n,)),
        (linear_control, (m,)),
        (offset, (n,)),
    )
    times = [v.shape[0] for v, shape in specs if v is not None and v.ndim == len(shape) + 1]
    T = index(horizon) if horizon is not None else next(iter(times), 1)
    if T <= 0 or any(t != T for t in times):
        raise ValueError("expected a positive common horizon")

    def stages(v, shape):
        if v is None:
            v = xp.zeros(shape, dtype=dtype, device=getattr(a, "device", None))
        v = xp.astype(v, dtype)
        if v.shape not in (shape, (T, *shape)):
            raise ValueError(f"expected {shape} or {(T, *shape)}, got {v.shape}")
        return xp.broadcast_to(v, (T, *shape))

    a, b, weights, controls, cross_cost, linear_state, linear_control, c = (
        stages(v, shape) for v, shape in specs
    )
    terminal_p = (
        xp.zeros_like(c[0]) if terminal_linear is None else xp.astype(terminal_linear, dtype)
    )
    terminal = weights[-1] if terminal_q is None else xp.astype(terminal_q, dtype)
    if (
        terminal.shape != (n, n)
        or terminal_p.shape != (n,)
        or (initial_state is not None and initial_state.shape != (n,))
    ):
        raise ValueError("expected terminal_q (n,n), terminal_linear (n,) and initial_state (n,)")
    eps = default_rtol(dtype, max(n, m))
    limits = Limits() if limits is None else limits
    rules = default_rules if rules is None else rules

    def hermitian_status(v):
        close = _norm(v - _adjoint(v)) <= eps * _norm(v)
        return xp.where(
            xp.all(xp.isfinite(v)), xp.where(close, 0, int(Status.VIOLATED)), int(Status.UNRESOLVED)
        )

    def backward(carry, row):
        p_next, linear = carry
        at, bt, qt, rt, st, q_linear, r_linear, drift_offset = row
        drift = p_next @ drift_offset + linear
        hessian = rt + _adjoint(bt) @ p_next @ bt
        cross = _adjoint(bt) @ p_next @ at + _adjoint(st)
        load = xp.concat((cross, (_adjoint(bt) @ drift + r_linear)[:, None]), axis=1)
        code = pd_status(_stop(hessian), positive=True)
        safe = xp.where(code == 0, hessian, _unit(hessian))
        answer = _checked_solve(safe, load, limits, rules, verify_residuals)
        policy = answer.value
        code = xp.maximum(code, xp.max(answer.status))
        residual = _norm(hessian @ policy - load)
        scale = _norm(hessian) * _norm(policy) + _norm(load)
        error = residual / xp.where(scale > 0, scale, 1)
        gain, offset = policy[:, :n], policy[:, n]
        closed = at - bt @ gain
        # Substitute the policy into the cost before rounding the Hermitian pair.
        mixed = st @ gain
        value = (
            qt
            - mixed
            - _adjoint(mixed)
            + _adjoint(gain) @ rt @ gain
            + _adjoint(closed) @ p_next @ closed
        )
        value = (value + _adjoint(value)) / 2
        linear = q_linear + _adjoint(closed) @ drift - _adjoint(gain) @ r_linear
        code = xp.maximum(code, xp.maximum(hermitian_status(qt), hermitian_status(rt)))
        return (value, linear), (value, linear, gain, offset, code, error)

    _, (P, p, K, k, codes, errors) = time_scan(
        backward,
        (terminal, terminal_p),
        (a, b, weights, controls, cross_cost, linear_state, linear_control, c),
        reverse=True,
    )
    P = xp.concat((P, terminal[None]))
    p = xp.concat((p, terminal_p[None]))
    status = xp.maximum(xp.max(codes), hermitian_status(terminal))
    error = xp.max(errors)
    x = u = cost = None
    if initial_state is not None:

        def forward(state, row):
            at, bt, offset, gain, control_offset = row
            action = -gain @ state - control_offset
            state = at @ state + bt @ action + offset
            return state, (state, action)

        initial = xp.astype(initial_state, dtype)
        _, (tail, u) = time_scan(forward, initial, (a, b, c, K, k))
        x = xp.concat((initial[None], tail))

        def inner(left, right):
            return xp.real(xp.sum(left.conj() * right))

        def quadratic(left, weight, right):
            return inner(left, (weight @ right[..., None])[..., 0])

        cost = (
            quadratic(x[:-1], weights, x[:-1])
            + quadratic(u, controls, u)
            + 2
            * (
                quadratic(x[:-1], cross_cost, u)
                + inner(linear_state, x[:-1])
                + inner(linear_control, u)
            )
            + quadratic(x[-1], terminal, x[-1])
            + 2 * inner(terminal_p, x[-1])
        )
    value = FiniteHorizonLQR(P, p, K, k, x, u, cost)
    finite = xp.all(xp.stack([xp.all(xp.isfinite(v)) for v in array_leaves(value)]))
    status = xp.maximum(status, xp.where(finite & (error <= eps), 0, int(Status.UNRESOLVED)))
    value = map_leaves(value, lambda _, v: xp.where(status == 0, v, float("nan")))

    return Result(value, status, Diagnostics(backward_error=error, origin="finite_horizon_lqr"))
