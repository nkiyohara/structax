"""BFGS and L-BFGS updates with a common stationary-point check."""

from dataclasses import dataclass, replace

from array_api_compat import array_namespace

from ..api import results as execute_results
from ..backends import backend_of, register_kinds
from ..curvature import bfgs_inverse
from ..fields import static
from ..methods import Method
from ..queries import apply
from ..result import Status
from ._iteration import _norm


@dataclass(frozen=True)
class BFGS(Method):
    """BFGS forward iterations with implicit derivatives of the exact final Hessian.

    ``scale`` is the positive initial inverse-Hessian scale. ``inner_method`` optionally
    names the linear method used for implicit derivatives, such as ``stx.methods.CG()``.
    The full history is retained, bounded by ``max_iterations``.
    """

    scale: float = static(default=1.0)
    inner_method: Method | None = None

    def __post_init__(self):
        self._real("scale", positive=True)
        if self.inner_method is not None and not isinstance(self.inner_method, Method):
            raise TypeError("BFGS inner_method must be a Method or None")


@dataclass(frozen=True)
class LBFGS(BFGS):
    """BFGS with only the most recent ``history_size`` curvature pairs."""

    history_size: int = static(default=10)

    def __post_init__(self):
        super().__post_init__()
        self._count("history_size")


register_kinds(BFGS, LBFGS)


def _quasi_newton(
    objective,
    gradient,
    initial,
    params,
    optimizer,
    atol,
    max_iterations,
    rules,
    limits,
    verify_residuals,
):
    xp = array_namespace(initial)
    backend = backend_of(initial)
    capacity = (
        min(optimizer.history_size, max_iterations)
        if isinstance(optimizer, LBFGS)
        else max_iterations
    )
    capacity = max(1, capacity)
    history = xp.broadcast_to(xp.zeros_like(initial)[:, None], (initial.shape[0], capacity))

    def evaluate(x):
        g = gradient(x, *params)
        return x, g, _norm(g), objective(x, *params)

    def finite(point):
        x, _, norm, value = point
        return xp.all(xp.isfinite(x)) & xp.isfinite(norm) & xp.isfinite(value)

    def advance(state):
        point, steps, changes, iterations, _ = state
        x, g, norm, value = point
        approximation = bfgs_inverse(steps, changes, scale=optimizer.scale)
        direction = execute_results(
            apply(approximation, -g),
            verify_residuals=verify_residuals,
            rules=rules,
            limits=replace(limits, max_dense_entries=0),
        )
        delta = xp.astype(direction.value, initial.dtype)
        slope = g @ delta

        def trial(scale):
            candidate = evaluate(x + scale * delta)
            # The two rounded objective values can reverse order at a minimum.
            # Only break a roundoff tie if the gradient already meets atol.
            decrease = -scale * slope
            resolution = 2 * xp.finfo(value.dtype).eps * xp.abs(value)
            stationary = (
                (candidate[2] <= atol)
                & (decrease <= resolution)
                & (candidate[3] - value <= resolution)
            )
            accepted = finite(candidate) & ((candidate[3] <= value - 1e-4 * decrease) | stationary)
            return candidate, accepted

        def halve(search):
            attempts, scale, _, _ = search
            scale = scale / 2
            return attempts + 1, scale, *trial(scale)

        one = xp.ones_like(norm)
        _, _, candidate, accepted = backend.while_loop(
            lambda search: (search[0] < 25) & ~search[3],
            halve,
            (0, one, *trial(one)),
        )
        accepted = accepted & (slope < 0) & direction.ok
        step, change = candidate[0] - x, candidate[1] - g
        curvature = step @ change
        reliable = accepted & (curvature > 1e-12 * _norm(step) * _norm(change))
        steps = xp.where(reliable, xp.concat((steps[:, 1:], step[:, None]), axis=1), steps)
        changes = xp.where(reliable, xp.concat((changes[:, 1:], change[:, None]), axis=1), changes)
        point = tuple(
            xp.where(accepted, new, old) for new, old in zip(candidate, point, strict=True)
        )
        status = xp.astype(xp.where(accepted, int(Status.OK), int(Status.NOT_CONVERGED)), xp.int32)
        status = xp.maximum(status, direction.status)
        return point, steps, changes, iterations + 1, status

    point = evaluate(initial)
    status = xp.astype(xp.where(finite(point), int(Status.OK), int(Status.UNRESOLVED)), xp.int32)
    iterations = xp.astype(xp.zeros_like(point[2]), xp.int32)
    point, _, _, iterations, status = (
        backend.while_loop(
            lambda state: (
                (state[4] == int(Status.OK)) & (state[0][2] > atol) & (state[3] < max_iterations)
            ),
            advance,
            (point, history, history, iterations, status),
        )
        if max_iterations
        else (point, history, history, iterations, status)
    )
    status = xp.astype(
        xp.where(
            (status == int(Status.OK)) & (point[2] > atol),
            int(Status.NOT_CONVERGED),
            status,
        ),
        xp.int32,
    )
    return xp.where(status == int(Status.OK), point[0], float("nan")), status, iterations, point[2]
