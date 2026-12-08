"""Balanced scaling of positive kernels by alternating marginal normalization."""

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, replace
from math import isfinite, log
from operator import index
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from array_api_compat import array_namespace, is_torch_array

from .answers import Diagnostics, Result, Status
from .api import compute
from .backends import backend_of, canonical_dtype, register_kinds
from .fields import Structured, array_leaves, map_leaves, static
from .limits import Limits
from .methods import CG, Method
from .operators import Dense, Operator, block, dense, diag, low_rank, select
from .properties import assume, positive_definite
from .queries import apply, solve
from .structures.tiled import tiled_kernel

__all__ = ["ScalingSolution", "matrix_scaling"]

Array = Any


def _indices(like, n):
    xp = array_namespace(like)
    options = {"device": like.device} if is_torch_array(like) else {}
    return xp.arange(n, dtype=xp.int32, **options)


@dataclass(frozen=True)
class _ScaledBlock:
    function: Callable

    def __call__(self, i, j, f, g, *params):
        entries = self.function(i, j, *params)
        return array_namespace(f).exp((entries + f[i][:, None]) + g[j])


@dataclass(frozen=True)
class _LogKernel(Structured):
    entries: Array
    function: Callable | None = static()
    params: tuple
    tile_size: int = static()

    def operator(self, f, g):
        xp = array_namespace(f)
        if self.entries is not None:
            return dense(xp.exp((self.entries + f[:, None]) + g))
        return tiled_kernel(
            _ScaledBlock(self.function),
            _indices(f, len(f)),
            _indices(g, len(g)),
            tile_size=self.tile_size,
            parameters=(f, g, *self.params),
            dtype=canonical_dtype(f),
        )

    def log_action(self, weights, target, transpose):
        """Log of the action on exp(weights), reducing one Cartesian tile at a time."""
        xp = array_namespace(weights)

        def reduce(entries):
            peak = xp.max(entries, axis=1)
            return peak + xp.log(xp.sum(xp.exp(entries - peak[:, None]), axis=1))

        if self.entries is not None:
            entries = self.entries.T if transpose else self.entries
            return reduce(entries + weights)

        left, right = _indices(target, len(target)), _indices(weights, len(weights))
        width = self.tile_size
        result = []
        for start in range(0, len(target), width):
            i = left[start : start + width]
            total = None
            for offset in range(0, len(weights), width):
                j = right[offset : offset + width]
                entries = (
                    self.function(j, i, *self.params).T
                    if transpose
                    else self.function(i, j, *self.params)
                )
                if entries.shape != (len(i), len(j)):
                    raise ValueError("log_kernel must return the Cartesian block for its indices")
                part = reduce(entries + weights[offset : offset + width])
                part = xp.where(xp.all(xp.isfinite(entries)), part, float("nan"))
                total = part if total is None else xp.logaddexp(total, part)
            result.append(total)
        return xp.concat(result)


@dataclass(frozen=True)
class ScalingSolution(Structured):
    """Canonical log potentials (log_v[0] = 0) and the operator with the given marginals.

    The log potentials are the primary coordinates. Their exponentials can exceed
    the floating-point range for a log-kernel. Operator actions in that case still
    use the combined log entries. Residuals are relative infinity norms.
    """

    log_u: Array
    log_v: Array
    operator: Operator
    rows: Array
    cols: Array
    row_residual: Array
    col_residual: Array
    iterations: Array
    derivative_method: Method

    @property
    def u(self):
        return array_namespace(self.log_u).exp(self.log_u)

    @property
    def v(self):
        return array_namespace(self.log_v).exp(self.log_v)

    def apply(self, x):
        """Apply the scaled plan to a vector or a matrix of columns."""
        return compute(apply(self.operator, x)).value

    def rmatvec(self, y):
        """Apply the transpose of the scaled plan."""
        return compute(apply(self.operator.T, y)).value

    def _column_panels(self):
        xp = array_namespace(self.log_v)
        n = len(self.log_v)
        indices = _indices(self.log_v, n)
        width = min(64, (n + 1) // 2)
        for start in range(0, n, width):
            span = slice(start, start + width)
            basis = xp.astype(indices[:, None] == indices[span], self.log_u.dtype)
            yield span, self.apply(basis)

    def inner(self, cost):
        """Evaluate the transport cost sum(P * cost) in panels of columns."""
        if cost.shape != self.operator.shape:
            raise ValueError("cost must have the shape of the scaled kernel")
        xp = array_namespace(cost)
        return sum(xp.sum(panel * cost[:, span]) for span, panel in self._column_panels())

    def _potentials_solve(self, left, right):
        xp = array_namespace(self.log_u)
        if left.shape != self.rows.shape or right.shape != self.cols.shape:
            raise ValueError("potential and marginal directions must match the marginal shapes")
        # The first column equation is redundant on the equal-total-mass domain.
        rhs = xp.concat((left, right[1:]))
        row = self.apply(xp.ones_like(self.cols))
        col = self.rmatvec(xp.ones_like(self.rows))
        system = _anchored_jacobian(self.operator, row, col)
        valid = xp.all(xp.isfinite(self.log_u))
        result = _sensitivity(system, rhs, self.derivative_method, valid)
        return result[: len(left)], xp.concat((xp.zeros_like(right[:1]), result[len(left) :]))

    def potential_jvp(self, drows, dcols, *, kernel_tangent=None, log_kernel_tangent=None):
        """Explicit (d log_u, d log_v), including on NumPy.

        Supply equal-total marginal directions. A kernel variation can be an
        operator dK or an array d(log K). Omit both for a pure marginal change.
        """
        if kernel_tangent is not None and log_kernel_tangent is not None:
            raise ValueError("supply at most one kernel variation")
        xp = array_namespace(self.log_u)
        if kernel_tangent is not None:
            if (
                not isinstance(kernel_tangent, Operator)
                or kernel_tangent.shape != self.operator.shape
            ):
                raise ValueError("kernel_tangent must be an operator with the kernel shape")
            dp = _balanced_operator(kernel_tangent, None, self.log_u, self.log_v)
            drows = drows - compute(apply(dp, xp.ones_like(self.cols))).value
            dcols = dcols - compute(apply(dp.T, xp.ones_like(self.rows))).value
        if log_kernel_tangent is not None:
            if log_kernel_tangent.shape != self.operator.shape:
                raise ValueError("log_kernel_tangent must have the kernel shape")
            columns = []
            for span, panel in self._column_panels():
                dp = panel * log_kernel_tangent[:, span]
                drows = drows - xp.sum(dp, axis=1)
                columns.append(xp.sum(dp, axis=0))
            dcols = dcols - xp.concat(columns)
        return self._potentials_solve(drows, dcols)

    def potential_vjp(self, bar_log_u, bar_log_v, *, logarithmic=True):
        """Return row, column, and kernel cotangents for a pairing with the potentials.

        The last result is a lazy operator of entry cotangents for log K
        (logarithmic=True) or K (False). Its pairing with a kernel variation is
        the Frobenius inner product. The anchored column cotangent is zero.
        """
        a, b = self._potentials_solve(bar_log_u, bar_log_v)
        if logarithmic:
            gradient = -(diag(a) @ self.operator + self.operator @ diag(b))
        else:
            xp = array_namespace(a)
            left = xp.stack((a, xp.ones_like(a)), axis=1)
            right = xp.stack((xp.ones_like(b), b), axis=1)
            gradient = -_balanced_operator(low_rank(left, right), None, self.log_u, self.log_v)
        return a, b, gradient

    def entropic_cost(self, epsilon=1.0):
        """For K = exp(-cost/epsilon), return <P,cost> + epsilon sum(P (log P - 1)).

        The Sinkhorn divergence subtracts half the sum of both self-transport
        costs from the cross-transport cost, using the same epsilon throughout.
        """
        return epsilon * (self.rows @ self.log_u + self.cols @ self.log_v - self.rows.sum())


register_kinds(ScalingSolution)


def _operator_action(kernel, weights, transpose):
    # Limit the input one-norm before applying K. A positive K then produces
    # weighted averages within its entry range, even for a very large kernel.
    xp = array_namespace(weights)
    peak = xp.max(weights)
    normalized = xp.exp(weights - peak) / len(weights)
    image = compute(apply(kernel.T if transpose else kernel, normalized)).value
    return (xp.log(xp.where(image > 0, image, float("nan"))) + log(len(weights))) + peak


def _balanced_operator(kernel, logs, f, g):
    if logs is not None:
        return logs.operator(f, g)
    xp = array_namespace(f)
    # Gauge invariance permits balanced exponents in the operator even when
    # the user-facing canonical u or v overflows (Structax.MatrixScaling.gauge).
    shift = 0.5 * xp.max(f) - 0.5 * xp.max(g)
    u, v = xp.exp(f - shift), xp.exp(g + shift)
    return diag(xp.where(u > 0, u, float("nan"))) @ kernel @ diag(xp.where(v > 0, v, float("nan")))


def _iterate(kernel, logs, rows, cols, rtol, limit, valid, backend):
    xp = array_namespace(rows)
    lr, lc = xp.log(xp.where(valid, rows, 1)), xp.log(xp.where(valid, cols, 1))
    one_r, one_c = xp.ones_like(rows), xp.ones_like(cols)

    def log_action(weights, target, transpose):
        if logs is None:
            return _operator_action(kernel, weights, transpose)
        return logs.log_action(weights, target, transpose)

    def errors(f, g):
        plan = _balanced_operator(kernel, logs, f, g)
        ar, ac = compute((apply(plan, one_c), apply(plan.T, one_r)))
        return (
            xp.max(xp.abs(ar.value - rows)) / xp.max(rows),
            xp.max(xp.abs(ac.value - cols)) / xp.max(cols),
        )

    def advance(state):
        count, _, g, _, _ = state
        f = lr - log_action(g, rows, False)
        g = lc - log_action(f, cols, True)
        f, g = f + g[0], g - g[0]
        return count + 1, f, g, *errors(f, g)

    def more(state):
        count, _, _, er, ec = state
        error = xp.maximum(er, ec)
        return valid & (count < limit) & ((count == 0) | (xp.isfinite(error) & (error > rtol)))

    f, g = xp.zeros_like(rows), xp.zeros_like(cols)
    count = xp.astype(xp.zeros_like(rows[0]), xp.int32)
    inf = xp.full_like(rows[0], float("inf"))
    state = count, f, g, inf, inf
    if limit == 0:
        state = count, f, g, *errors(f, g)
    elif backend == "jax":
        state = jax.lax.while_loop(more, advance, state)
    else:
        while more(state):
            state = advance(state)
    count, f, g, er, ec = state
    err = xp.maximum(er, ec)
    code = xp.where(
        valid,
        xp.where(
            xp.isfinite(err),
            xp.where(err <= rtol, Status.OK, Status.NOT_CONVERGED),
            Status.UNRESOLVED,
        ),
        Status.VIOLATED,
    )
    return count, f, g, er, ec, xp.astype(code, xp.int32)


def _anchored_jacobian(plan, row, col):
    # The quadratic form is sum_ij P_ij (df_i + dg_j)^2 with dg[0]=0.
    # The JVP and VJP rules use Structax.MatrixScaling.anchored_posDef
    # and Structax.MatrixScaling.anchored_injective.
    if len(col) == 1:
        coefficient = diag(row)
    else:
        cross = plan @ select(slice(1, None), len(col)).T
        coefficient = block([[diag(row), cross], [cross.T, diag(col[1:])]])
    return assume(coefficient, positive_definite)


def _sensitivity(system, rhs, method, valid):
    def resolved():
        return compute(solve(system, rhs, method=method), limits=Limits(form=0)).value

    def failed():
        return array_namespace(rhs).full_like(rhs, float("nan"))

    if backend_of(rhs).name == "jax":
        return jax.lax.cond(valid, resolved, failed)
    return resolved() if valid else failed()


def _attach_derivative(kernel, logs, f, g, rows, cols, status, method, backend):
    """Differentiate the marginal equations at fixed potentials, then solve for df,dg."""
    xp = array_namespace(f)
    plan = _balanced_operator(kernel, logs, f, g)
    ar, ac = compute((apply(plan, xp.ones_like(g)), apply(plan.T, xp.ones_like(f))))
    rhs = xp.concat((rows - ar.value, (cols - ac.value)[1:]))
    point = xp.where(status == Status.OK, xp.concat((f, g[1:])), float("nan"))
    leaves, tree = jax.tree.flatten(_anchored_jacobian(plan, ar.value, ac.value))

    def sensitivity(inputs, direction):
        _, _, code, *arrays = inputs
        return _sensitivity(tree.unflatten(arrays), direction, method, code == Status.OK)

    def tangent(inputs, directions, result):
        return sensitivity(inputs, directions[1])

    def pullback(inputs, result, cotangent):
        return None, sensitivity(inputs, cotangent), None, *(None for _ in leaves)

    attach = backend.implicit(lambda point, rhs, status, *arrays: point, jvp=tangent, vjp=pullback)
    point = attach(point, rhs, status, *leaves)
    anchor = xp.where(status == Status.OK, xp.zeros_like(g[:1]), float("nan"))
    return point[: len(f)], xp.concat((anchor, point[len(f) :]))


def matrix_scaling(
    kernel: Operator | None = None,
    rows: Array = None,
    cols: Array = None,
    *,
    log_kernel: Array | Callable | None = None,
    rtol: float = 1e-8,
    max_iterations: int = 1000,
    derivative_method: Method | None = None,
    derivative_rtol: float | None = None,
    tile_size: int = 64,
    log_kernel_parameters: tuple = (),
) -> Result[ScalingSolution]:
    """Balance a positive real kernel to positive row and column sums of equal mass.

    Supply a structured operator, a matrix of finite log entries, or a callable
    `log_kernel(i, j, *log_kernel_parameters)` on two vectors of integer indices.
    A callable returns their Cartesian block. Pass differentiable block parameters
    explicitly. The operator interface assumes entrywise positivity and uses only
    forward and adjoint actions. Log entries support kernels outside the value range.

    The derivative fixes log_v[0] at zero and uses Structax CG by default. Valid
    marginal perturbations preserve equal total mass. The omitted column equation
    chooses a representative of the cotangent on this constrained domain.
    """
    if (kernel is None) == (log_kernel is None):
        raise ValueError("supply exactly one of kernel and log_kernel")
    if kernel is not None and not isinstance(kernel, Operator):
        raise TypeError("kernel must be an Operator")
    if rows is None or cols is None:
        raise ValueError("rows and cols are required")
    if not isfinite(rtol) or rtol < 0 or index(max_iterations) < 0:
        raise ValueError("rtol must be finite and nonnegative and max_iterations nonnegative")
    if index(tile_size) < 1:
        raise ValueError("tile_size must be positive")
    if derivative_method is not None and not isinstance(derivative_method, Method):
        raise TypeError("derivative_method must be a Structax Method")
    method = CG(preconditioner=None) if derivative_method is None else derivative_method
    if derivative_rtol is not None:
        if not isfinite(derivative_rtol) or derivative_rtol < 0 or not hasattr(method, "rtol"):
            raise ValueError("derivative_rtol requires a finite nonnegative iterative tolerance")
        method = replace(method, rtol=derivative_rtol)
    arrays = array_leaves((rows, cols, kernel, log_kernel, log_kernel_parameters))
    backend = backend_of(arrays)
    if backend.name == "torch":
        import torch

        reference = next((a for a in arrays if is_torch_array(a)), None)
        device = getattr(reference, "device", None)
        rows, cols = (torch.as_tensor(a, device=device) for a in (rows, cols))
    else:
        asarray = np.asarray if backend.name == "numpy" else jnp.asarray
        rows, cols = asarray(rows), asarray(cols)
    xp = array_namespace(rows, cols)
    if rows.ndim != 1 or cols.ndim != 1 or not len(rows) or not len(cols):
        raise ValueError("rows and cols must be nonempty vectors")
    if any(canonical_dtype(a).kind not in "fiu" for a in (rows, cols)):
        raise TypeError("rows and cols must be real numeric vectors")
    shape = len(rows), len(cols)
    if kernel is not None and kernel.shape != shape:
        raise ValueError("kernel shape must match the marginals")
    if (
        kernel is not None
        and kernel.dtype not in (None, "real")
        and canonical_dtype(kernel.dtype).kind == "c"
    ):
        raise TypeError("kernel must be real")
    # Infer one working dtype, including the output precision of a block callable.
    value_dtype = rows.dtype
    logs = None
    if callable(log_kernel):
        sample = log_kernel(_indices(rows, 1), _indices(cols, 1), *log_kernel_parameters)
        if sample.shape != (1, 1) or canonical_dtype(sample).kind not in "fiu":
            raise ValueError("log_kernel must return real Cartesian blocks")
        value_dtype = sample.dtype
        logs = _LogKernel(None, log_kernel, tuple(log_kernel_parameters), tile_size)
    elif log_kernel is not None:
        if backend.name == "torch":
            entries = torch.as_tensor(log_kernel, device=rows.device)
        else:
            entries = xp.asarray(log_kernel)
        if entries.shape != shape or canonical_dtype(entries).kind not in "fiu":
            raise ValueError("log_kernel must be a real matrix matching the marginals")
        value_dtype = entries.dtype
        logs = _LogKernel(entries, None, (), tile_size)
    elif kernel.dtype not in (None, "real"):
        value_dtype = getattr(xp, canonical_dtype(kernel.dtype).name)
    if log_kernel_parameters and not callable(log_kernel):
        raise ValueError("log_kernel_parameters require a callable log_kernel")
    dtype = xp.result_type(rows, cols, value_dtype)
    if canonical_dtype(dtype).kind != "f":
        dtype = getattr(xp, backend.default_dtype.name)
    rows, cols = xp.astype(rows, dtype, copy=False), xp.astype(cols, dtype, copy=False)

    # Do not trace the iteration history, including in eager forward AD. Restore
    # parameter dependence below through the two converged marginal equations.
    primal = (kernel, logs, rows, cols)
    if backend.name == "jax":
        primal = map_leaves(primal, lambda _, a: jax.lax.stop_gradient(a))
    elif backend.name == "torch":
        primal = map_leaves(primal, lambda _, a: a.detach() if is_torch_array(a) else a)
    context = torch.no_grad() if backend.name == "torch" else nullcontext()
    with context:
        mr, mc = xp.sum(rows), xp.sum(cols)
        valid = (
            xp.all(rows > 0)
            & xp.all(cols > 0)
            & xp.isfinite(mr)
            & xp.isfinite(mc)
            & (xp.abs(mr - mc) <= 8 * xp.finfo(dtype).eps * xp.maximum(mr, mc))
        )
        if logs is not None and logs.entries is not None:
            valid = valid & xp.all(xp.isfinite(logs.entries))
        if isinstance(kernel, Dense):
            valid = valid & xp.all(kernel.matrix > 0) & xp.all(xp.isfinite(kernel.matrix))
        count, f, g, er, ec, status = _iterate(*primal, rtol, max_iterations, valid, backend.name)
    if backend.name != "numpy":
        f, g = _attach_derivative(kernel, logs, f, g, rows, cols, status, method, backend)
    else:
        f = xp.where(status == Status.OK, f, float("nan"))
        g = xp.where(status == Status.OK, g, float("nan"))
    solution = ScalingSolution(
        f, g, _balanced_operator(kernel, logs, f, g), rows, cols, er, ec, count, method
    )
    diagnostics = Diagnostics(
        iterations=count, residual_norm=xp.maximum(er, ec), origin="matrix_scaling"
    )
    return Result(solution, status, diagnostics)
