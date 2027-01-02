"""Balanced scaling of positive kernels by alternating marginal normalization.

`matrix_scaling` finds positive vectors u and v such that diag(u) K diag(v) has
prescribed row and column sums, by Sinkhorn–Knopp iteration in log coordinates.
The kernel may be a structured operator, stored log entries, or a callable that
evaluates log entries block by block, so a large K need not be stored. The answer
is a `ScalingSolution` with implicit first derivatives.
"""

from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from functools import partial
from math import isfinite, log
from operator import index
from typing import Any, Literal

from array_api_compat import array_namespace

from . import kernels as k
from ._domain import guard_derivatives, stop_gradient
from .api import compute
from .api import results as execute_results
from .api.defaults import default_rules
from .api.domain_functions import domain_function
from .backends import array_dtype, backend_of, canonical_dtype, register_kinds
from .checks import relation_tolerance
from .families.tiled.tiled import tiled_kernel
from .fields import STATIC_METADATA, PyTreeNode, array_leaves, map_leaves, static
from .kernels.callbacks import TileCallback
from .limits import Limits, strict_bool
from .methods import CG, Method, resolve_derivative_method
from .operators import Circulant, Dense, Operator, Selection, block, dense, diag, low_rank
from .properties import assume, positive_definite
from .queries import apply, solve
from .result import Diagnostics, Result, Status
from .rules import Rules

__all__ = ["matrix_scaling", "ScalingSolution"]

Array = Any


def _indices(like, n):
    xp = array_namespace(like)
    return xp.arange(n, dtype=xp.int32, device=backend_of(like).device_of(like))


@dataclass(frozen=True)
class _ScaledBlock:
    function: Callable

    def __call__(self, i, j, f, g, *params):
        entries = self.function(i, j, *params)
        return array_namespace(f).exp((entries + f[i][:, None]) + g[j])


@dataclass(frozen=True)
class _LogKernel(PyTreeNode):
    entries: Array
    function: Callable | None = dataclass_field(metadata=STATIC_METADATA)
    params: tuple
    tile_size: int = dataclass_field(metadata=STATIC_METADATA)

    def operator(self, f, g, valid):
        if self.entries is not None:
            return dense(_plan_exp((self.entries + f[:, None]) + g, valid))
        return tiled_kernel(
            _ScaledBlock(self.function),
            _indices(f, len(f)),
            right=_indices(g, len(g)),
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
class ScalingSolution(PyTreeNode):
    """Canonical log potentials (log_v[0] = 0) and the operator with the given marginals.

    The log potentials are the primary coordinates. Their exponentials can exceed
    the floating-point range for a log-kernel. Operator actions in that case still
    use the combined log entries. Residuals are relative infinity norms.
    """

    _result_tree_leaf = True

    log_u: Array
    log_v: Array
    operator: Operator
    row_sums: Array
    col_sums: Array
    row_residual: Array
    col_residual: Array
    iterations: Array
    derivative_method: Method | None
    limits: Limits = static()
    rules: Rules = static()
    verify_residuals: bool = static()

    @property
    def u(self):
        return array_namespace(self.log_u).exp(self.log_u)

    @property
    def v(self):
        return array_namespace(self.log_v).exp(self.log_v)

    def matvec(self, x):
        """Apply the scaled plan to a vector or a matrix of columns."""
        return compute(
            apply(self.operator, x),
            verify_residuals=self.verify_residuals,
            rules=self.rules,
            limits=self.limits,
        )

    def rmatvec(self, y):
        """Apply the transpose of the scaled plan."""
        return compute(
            apply(self.operator.T, y),
            verify_residuals=self.verify_residuals,
            rules=self.rules,
            limits=self.limits,
        )

    def _column_panels(self):
        xp = array_namespace(self.log_v)
        n = len(self.log_v)
        indices = _indices(self.log_v, n)
        width = min(64, (n + 1) // 2)
        for start in range(0, n, width):
            span = slice(start, start + width)
            basis = xp.astype(indices[:, None] == indices[span], self.log_u.dtype)
            yield span, self.matvec(basis)

    def inner(self, cost):
        """Evaluate the transport cost sum(P * cost) in panels of columns."""
        if cost.shape != self.operator.shape:
            raise ValueError("cost must have the shape of the scaled kernel")
        xp = array_namespace(cost)
        return sum(xp.sum(panel * cost[:, span]) for span, panel in self._column_panels())

    def _potentials_solve(self, left, right):
        xp = array_namespace(self.log_u)
        if left.shape != self.row_sums.shape or right.shape != self.col_sums.shape:
            raise ValueError("potential and marginal directions must match the marginal shapes")
        # The first column equation is redundant on the equal-total-mass domain.
        rhs = xp.concat((left, right[1:]))
        row = self.matvec(xp.ones_like(self.col_sums))
        col = self.rmatvec(xp.ones_like(self.row_sums))
        system = _anchored_jacobian(self.operator, row, col)
        valid = xp.all(xp.isfinite(self.log_u))
        result = _sensitivity(
            system,
            rhs,
            self.derivative_method,
            valid,
            self.limits,
            self.rules,
            self.verify_residuals,
        )
        return result[: len(left)], xp.concat((xp.zeros_like(right[:1]), result[len(left) :]))

    def potential_jvp(self, d_rows, d_cols, *, kernel_tangent=None, log_kernel_tangent=None):
        """Explicit (d log_u, d log_v), including on NumPy.

        Supply equal-total marginal directions. A kernel variation can be an
        operator dK or an array d(log K). Omit both for a pure marginal change.
        """
        if kernel_tangent is not None and log_kernel_tangent is not None:
            raise ValueError("supply at most one kernel variation")
        xp = array_namespace(self.log_u)
        if d_rows.shape != self.row_sums.shape or d_cols.shape != self.col_sums.shape:
            raise ValueError("marginal directions must match the marginal shapes")
        scale = xp.maximum(xp.max(xp.abs(d_rows)), xp.max(xp.abs(d_cols)))
        scale = xp.where(scale > 0, scale, 1)
        dr, dc = d_rows / scale, d_cols / scale
        discrepancy = xp.abs(xp.sum(dr) - xp.sum(dc))
        magnitude = xp.maximum(xp.sum(xp.abs(dr)), xp.sum(xp.abs(dc)))
        allowed = relation_tolerance(max(len(dr), len(dc)), self.log_u.dtype) * magnitude
        status = xp.where(discrepancy <= allowed, int(Status.OK), int(Status.VIOLATED))
        Result(
            None, status, Diagnostics(origin="marginal directions must have equal total mass")
        ).unwrap()
        if kernel_tangent is not None:
            if (
                not isinstance(kernel_tangent, Operator)
                or kernel_tangent.shape != self.operator.shape
            ):
                raise ValueError("kernel_tangent must be an operator with the kernel shape")
            dp = _balanced_operator(kernel_tangent, None, self.log_u, self.log_v)
            row_change, col_change = compute(
                (apply(dp, xp.ones_like(self.col_sums)), apply(dp.T, xp.ones_like(self.row_sums))),
                limits=self.limits,
                verify_residuals=self.verify_residuals,
                rules=self.rules,
            )
            d_rows = d_rows - row_change
            d_cols = d_cols - col_change
        if log_kernel_tangent is not None:
            if log_kernel_tangent.shape != self.operator.shape:
                raise ValueError("log_kernel_tangent must have the kernel shape")
            columns = []
            for span, panel in self._column_panels():
                dp = panel * log_kernel_tangent[:, span]
                d_rows = d_rows - xp.sum(dp, axis=1)
                columns.append(xp.sum(dp, axis=0))
            d_cols = d_cols - xp.concat(columns)
        return self._potentials_solve(d_rows, d_cols)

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
        return epsilon * (
            self.row_sums @ self.log_u + self.col_sums @ self.log_v - self.row_sums.sum()
        )


register_kinds(ScalingSolution)


def _operator_action(kernel, weights, transpose, evaluate):
    # Limit the input one-norm before applying K. A positive K then produces
    # weighted averages within its entry range, even for a very large kernel.
    xp = array_namespace(weights)
    peak = xp.max(weights)
    normalized = xp.exp(weights - peak) / len(weights)
    action = evaluate(apply(kernel.T if transpose else kernel, normalized))
    image = action.value
    return (
        xp.log(xp.where(image > 0, image, float("nan"))) + log(len(weights))
    ) + peak, action.status


def _plan_exp(x, valid, *, positive=False):
    xp = array_namespace(x)
    # An unselected operator sends zero through exp. Keep its saved output finite
    # and guard the failed value separately so an active derivative still fails.
    value = xp.exp(x if valid is None else xp.where(valid, x, 0))
    if positive:
        value = xp.where(value > 0, value, float("nan"))
    if valid is None:
        return value
    return guard_derivatives(xp.where(valid, value, float("nan")), valid, (x,))


def _balanced_operator(kernel, logs, f, g, valid=None):
    """Construct the same operator after balancing its log factors.

    Opposite shifts cancel in every entry (Structax.MatrixScaling.gauge).
    A canonical factor can overflow even when both shifted factors are finite.
    """
    if logs is not None:
        return logs.operator(f, g, valid)
    xp = array_namespace(f)
    # Shift the log factors in opposite directions before exponentiating.
    left, right = (f, g) if valid is None else (xp.where(valid, f, 0), xp.where(valid, g, 0))
    shift = 0.5 * xp.max(left) - 0.5 * xp.max(right)
    u = _plan_exp(f - shift, valid, positive=True)
    v = _plan_exp(g + shift, valid, positive=True)
    return diag(u) @ kernel @ diag(v)


def _iterate(kernel, logs, rows, cols, rtol, limit, valid, evaluate):
    xp = array_namespace(rows)
    lr, lc = xp.log(xp.where(valid, rows, 1)), xp.log(xp.where(valid, cols, 1))
    one_r, one_c = xp.ones_like(rows), xp.ones_like(cols)

    ok = xp.zeros_like(rows[0], dtype=xp.int32)

    def log_action(weights, target, transpose):
        if logs is None:
            return _operator_action(kernel, weights, transpose, evaluate)
        return logs.log_action(weights, target, transpose), ok

    def errors(f, g):
        plan = _balanced_operator(kernel, logs, f, g)
        row, col = evaluate((apply(plan, one_c), apply(plan.T, one_r)))
        ar, ac = row.value, col.value
        return (
            xp.where(xp.all(ar > 0), xp.max(xp.abs(ar - rows)) / xp.max(rows), float("nan")),
            xp.where(xp.all(ac > 0), xp.max(xp.abs(ac - cols)) / xp.max(cols), float("nan")),
            xp.maximum(row.status, col.status),
        )

    def advance(state):
        count, _, g, _, _, _ = state
        row, row_status = log_action(g, rows, False)
        f = lr - row
        col, col_status = log_action(f, cols, True)
        g = lc - col
        f, g = f + g[0], g - g[0]
        er, ec, error_status = errors(f, g)
        code = xp.where(
            row_status != 0, row_status, xp.where(col_status != 0, col_status, error_status)
        )
        return count + 1, f, g, er, ec, code

    def more(state):
        count, _, _, er, ec, status = state
        error = xp.maximum(er, ec)
        return (
            valid
            & (status == 0)
            & (count < limit)
            & ((count == 0) | (xp.isfinite(error) & (error > rtol)))
        )

    f, g = xp.zeros_like(rows), xp.zeros_like(cols)
    count = xp.astype(xp.zeros_like(rows[0]), xp.int32)
    inf = xp.full_like(rows[0], float("inf"))
    state = count, f, g, inf, inf, ok
    if limit == 0:
        state = count, f, g, *errors(f, g)
    else:
        state = k.while_loop(more, advance, state)
    count, f, g, er, ec, action_status = state
    err = xp.maximum(er, ec)
    if logs is None:
        # The canonical factors of a value-space plan must remain positive.
        representable = xp.all(xp.exp(xp.minimum(f, 0)) > 0) & xp.all(xp.exp(xp.minimum(g, 0)) > 0)
        err = xp.where(representable, err, float("nan"))
    code = xp.where(
        valid,
        xp.where(
            xp.isfinite(err),
            xp.where(err <= rtol, int(Status.OK), int(Status.NOT_CONVERGED)),
            int(Status.UNRESOLVED),
        ),
        int(Status.VIOLATED),
    )
    return (
        count,
        f,
        g,
        er,
        ec,
        xp.astype(xp.where(valid & (action_status != 0), action_status, code), xp.int32),
    )


def _anchored_jacobian(plan, row, col):
    """Fix dg[0] to remove the gauge freedom from the JVP and VJP systems.

    For strictly positive weights the quadratic form is the sum of
    P_ij (df_i + dg_j)^2. See Structax.MatrixScaling.anchored_posDef
    and Structax.MatrixScaling.anchored_injective.
    """
    count = len(col)
    if count == 1:
        coefficient = diag(row)
    else:
        # A static slice would index on the default backend. Keep the indices on
        # the backend and device of the marginals, and the interval for planning.
        free = Selection(_indices(col, count)[1:], count, distinct=True, interval=(1, count))
        cross = plan @ free.T
        coefficient = block([[diag(row), cross], [cross.T, diag(col[1:])]])
    return assume(coefficient, positive_definite)


def _sensitivity(system, rhs, method, valid, limits, rules, verify_residuals):
    def resolved():
        return compute(
            solve(system, rhs, method=method),
            limits=limits,
            verify_residuals=verify_residuals,
            rules=rules,
        )

    def failed():
        return array_namespace(rhs).full_like(rhs, float("nan"))

    return backend_of(rhs).cond(valid, resolved, failed)


def _attach_derivative(
    kernel, logs, f, g, rows, cols, status, method, backend, limits, rules, verify_residuals
):
    """Differentiate the marginal equations at fixed potentials, then solve for df,dg."""
    xp = array_namespace(f)
    plan = _balanced_operator(kernel, logs, f, g)
    row, column = execute_results(
        (apply(plan, xp.ones_like(g)), apply(plan.T, xp.ones_like(f))),
        limits=limits,
        verify_residuals=verify_residuals,
        rules=rules,
    )
    ar, ac = row.value, column.value
    status = xp.maximum(status, xp.maximum(row.status, column.status))
    rhs = xp.concat((rows - ar, (cols - ac)[1:]))
    point = xp.where(status == int(Status.OK), xp.concat((f, g[1:])), float("nan"))
    system = _anchored_jacobian(plan, ar, ac)
    restore, leaves = backend.split_args(system)

    def sensitivity(inputs, direction):
        _, _, code, *arrays = inputs
        return _sensitivity(
            restore(arrays),
            direction,
            method,
            code == int(Status.OK),
            limits,
            rules,
            verify_residuals,
        )

    def tangent(inputs, directions, result):
        return sensitivity(inputs, directions[1])

    def pullback(inputs, result, cotangent):
        # A rejected solution has no sensitivity to propagate through the marginals.
        bar = backend.cond(
            xp.all(cotangent == 0),
            lambda: xp.zeros_like(cotangent),
            lambda: sensitivity(inputs, cotangent),
        )
        return None, bar, None, *(None for _ in leaves)

    attach = backend.implicit(lambda point, rhs, status, *arrays: point, jvp=tangent, vjp=pullback)
    point = attach(point, rhs, status, *leaves)
    anchor = xp.where(status == int(Status.OK), xp.zeros_like(g[:1]), float("nan"))
    return point[: len(f)], xp.concat((anchor, point[len(f) :])), status


@domain_function
def matrix_scaling(
    row_sums: Array,
    col_sums: Array,
    *,
    kernel: Operator | None = None,
    log_kernel: Array | TileCallback | None = None,
    parameters: tuple[Any, ...] = (),
    rtol: float | None = None,
    max_iterations: int = 1000,
    derivative_method: Method | Literal["direct"] | None = None,
    tile_size: int = 64,
    rules: Rules | None = None,
    limits: Limits | None = None,
    verify_residuals: bool = True,
) -> Result[ScalingSolution]:
    """Balance a positive real kernel to positive row and column sums of equal mass.

    Supply a structured operator, a matrix of finite log entries, or a callable
    `log_kernel(i, j, *parameters)` on two vectors of integer indices.
    A callable returns their Cartesian block. Pass differentiable block parameters
    explicitly. Stored kernels are checked directly. Other operators are checked one
    column at a time using their action. Log entries support kernels outside the value range.

    The derivative fixes log_v[0] at zero and uses Structax CG by default. Valid
    marginal perturbations preserve equal total mass. The omitted column equation
    chooses a representative of the cotangent on this constrained domain.

    Args:
        row_sums: The positive row sums, of length m.
        col_sums: The positive column sums, of length n, with the same total.
        kernel: An m × n operator with positive real entries. Exclusive with
            `log_kernel`.
        log_kernel: An m × n array of finite log entries, or a callable
            ``log_kernel(i, j, *parameters)`` returning the block of log entries
            for index vectors i and j.
        parameters: Arrays passed to a callable `log_kernel`, to differentiate
            through.
        rtol: The relative tolerance on the marginal residuals.
        max_iterations: The largest number of alternating normalizations.
        limits: Resource limits for the constituent plans.
        rules: The rules the constituent plans may use.
        derivative_method: The method for the implicit derivative's solve, or
            ``"direct"``. Defaults to unpreconditioned `stx.methods.CG`.
        tile_size: The block size for a callable `log_kernel`.

    Returns:
        A `ScalingSolution`, or its checked `Result` with `.results(...)`.

    Raises:
        ValueError: If neither or both of `kernel` and `log_kernel` are given, or
            the shapes disagree.
    """
    verify_residuals = strict_bool(verify_residuals)
    if (kernel is None) == (log_kernel is None):
        raise ValueError("supply exactly one of kernel and log_kernel")
    if kernel is not None and not isinstance(kernel, Operator):
        raise TypeError("kernel must be an Operator")
    rows, cols = row_sums, col_sums
    if (rtol is not None and (not isfinite(rtol) or rtol < 0)) or index(max_iterations) < 0:
        raise ValueError("rtol must be finite and nonnegative and max_iterations nonnegative")
    if index(tile_size) < 1:
        raise ValueError("tile_size must be positive")
    method = resolve_derivative_method(CG(preconditioner=None), derivative_method)
    arrays = array_leaves((rows, cols, kernel, log_kernel, parameters))
    backend = backend_of(arrays)
    reference = arrays[0] if arrays else None
    rows, cols = (backend.asarray(a, like=reference) for a in (rows, cols))
    xp = array_namespace(rows, cols)
    if rows.ndim != 1 or cols.ndim != 1 or not len(rows) or not len(cols):
        raise ValueError("rows and cols must be nonempty vectors")
    if any(array_dtype(a).kind not in "fiu" for a in (rows, cols)):
        raise TypeError("rows and cols must be real numeric vectors")
    shape = len(rows), len(cols)
    if kernel is not None and kernel.shape != shape:
        raise ValueError("kernel shape must match the marginals")
    if (
        kernel is not None
        and kernel.dtype not in (None, "real")
        and array_dtype(kernel.dtype).kind == "c"
    ):
        raise TypeError("kernel must be real")
    # Infer one working dtype, including the output precision of a block callable.
    value_dtype = rows.dtype
    logs = None
    if callable(log_kernel):
        sample = log_kernel(_indices(rows, 1), _indices(cols, 1), *parameters)
        if sample.shape != (1, 1) or array_dtype(sample).kind not in "fiu":
            raise ValueError("log_kernel must return real Cartesian blocks")
        value_dtype = sample.dtype
        logs = _LogKernel(None, log_kernel, tuple(parameters), tile_size)
    elif log_kernel is not None:
        entries = backend.asarray(log_kernel, like=rows)
        if entries.shape != shape or array_dtype(entries).kind not in "fiu":
            raise ValueError("log_kernel must be a real matrix matching the marginals")
        value_dtype = entries.dtype
        logs = _LogKernel(entries, None, (), tile_size)
    elif kernel is not None and kernel.dtype not in (None, "real"):
        value_dtype = getattr(xp, array_dtype(kernel.dtype).name)
    if parameters and not callable(log_kernel):
        raise ValueError("parameters require a callable log_kernel")
    dtype = xp.result_type(rows, cols, value_dtype)
    if array_dtype(dtype).kind != "f":
        dtype = getattr(xp, backend.default_dtype.name)
    rows, cols = xp.astype(rows, dtype, copy=False), xp.astype(cols, dtype, copy=False)

    if rtol is None:
        rtol = relation_tolerance(max(shape), dtype)
    if limits is None:
        # Direct sensitivities can form the anchored marginal Jacobian.
        limits = Limits(max_dense_entries=(sum(shape) - 1) ** 2) if method is None else Limits()
    rules = default_rules if rules is None else rules
    evaluate = partial(
        execute_results, limits=limits, verify_residuals=verify_residuals, rules=rules
    )

    # Do not trace the iteration history, including in eager forward AD. Restore
    # parameter dependence below through the two converged marginal equations.
    fixed_kernel, fixed_logs, fixed_rows, fixed_cols = map_leaves(
        (kernel, logs, rows, cols), lambda _, a: stop_gradient(a)
    )
    with backend.no_grad():
        mr, mc = xp.sum(rows), xp.sum(cols)
        valid = (
            xp.all(rows > 0)
            & xp.all(cols > 0)
            & xp.isfinite(mr)
            & xp.isfinite(mc)
            & (xp.abs(mr - mc) <= 8 * xp.finfo(dtype).eps * xp.maximum(mr, mc))
        )
        input_status = xp.zeros_like(rows[0], dtype=xp.int32)
        if logs is not None and logs.entries is not None:
            valid = valid & xp.all(xp.isfinite(logs.entries))
        if isinstance(kernel, (Dense, Circulant)):
            stored = kernel.matrix if isinstance(kernel, Dense) else kernel.column
            valid = valid & xp.all((stored > 0) & xp.isfinite(stored))
        elif kernel is not None:
            indices = _indices(cols, len(cols))

            def check_column(j, state):
                positive, status = state
                basis = xp.astype(indices == j, dtype)
                column = evaluate(apply(fixed_kernel, basis))
                positive = positive & (
                    ~column.ok | xp.all(xp.isfinite(column.value) & (column.value > 0))
                )
                return positive, xp.maximum(status, column.status)

            valid, input_status = k.fori_loop(0, len(cols), check_column, (valid, input_status))
        count, f, g, er, ec, status = _iterate(
            fixed_kernel,
            fixed_logs,
            fixed_rows,
            fixed_cols,
            rtol,
            max_iterations,
            valid & (input_status == 0),
            evaluate,
        )
        status = xp.where(valid & (input_status != 0), input_status, status)
    if backend.supports_implicit_ad:
        f, g, status = _attach_derivative(
            kernel, logs, f, g, rows, cols, status, method, backend, limits, rules, verify_residuals
        )
    else:
        f = xp.where(status == int(Status.OK), f, float("nan"))
        g = xp.where(status == int(Status.OK), g, float("nan"))
    solution = ScalingSolution(
        f,
        g,
        _balanced_operator(kernel, logs, f, g, status == int(Status.OK)),
        rows,
        cols,
        er,
        ec,
        count,
        method,
        limits,
        rules,
        verify_residuals,
    )
    diagnostics = Diagnostics(
        iterations=count, residual_norm=xp.maximum(er, ec), origin="matrix_scaling"
    )
    return Result(solution, status, diagnostics)
