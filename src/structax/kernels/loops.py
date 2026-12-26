"""Kernels that run a region: iterations and maps."""

from collections.abc import Callable
from functools import wraps
from math import prod
from operator import index
from typing import Any, NamedTuple

import numpy as np

from ..backends import canonical_dtype
from .cost import Poly, Work
from .declare import RegionArgument, kernel
from .library import Kernels

Array = Any
Action = Callable[[Array], Array]


class Iterate(NamedTuple):
    """The result of an iteration, per column."""

    value: Array
    converged: Array
    iterations: Array


def _body_work(region):
    return sum((instruction.work for instruction in region.body), Work())


class BatchedCG(NamedTuple):
    """Solve information per column and the tridiagonals of the tracked columns."""

    value: Array
    converged: Array
    iterations: Array
    diagonal: Array
    off_diagonal: Array


def _batched_cg_regions(action, b, precondition=None, *, max_iterations, steps, **options):
    shape = np.shape(b)
    if len(shape) != 2:
        raise ValueError("Batched CG needs a matrix of right-hand sides")
    count = Poly.symbol("iters", max(max_iterations, steps))
    params = ((b, shape),)
    return (
        RegionArgument(0, "action", params, count + 1, independent_columns=True),
        RegionArgument(2, "precondition", params, count, independent_columns=True),
    )


def _batched_cg_types(action, b, precondition=None, *, steps, probe_columns, **options):
    _, width = b.shape
    tracked = width if probe_columns is None else probe_columns
    if not 0 <= tracked <= width:
        raise ValueError("The probe columns must fit within the batch")
    for region in (action, precondition):
        if region is not None:
            (value,) = region.results
            if value.shape != b.shape or value.dtype != b.dtype:
                raise ValueError("The batched action must preserve the block shape and dtype")
    return (
        (b.shape, b.dtype),
        ((width,), "bool"),
        ((width,), "index"),
        ((steps, tracked), "real"),
        ((max(0, steps - 1), tracked), "real"),
        ((), "index"),
    )


def _batched_cg_flops(action, b, precondition=None, **options):
    forward, pre = _batched_cg_regions(action, b, precondition, **options)
    step = 20 * prod(b.shape)
    if precondition is not None:
        step += _body_work(precondition).flops
    return forward.times * _body_work(action).flops + pre.times * step + 10 * prod(b.shape)


def _batched_cg_memory(action, b, precondition=None, **options):
    workspace = _body_work(action).stored_entries
    if precondition is not None:
        workspace = max(workspace, _body_work(precondition).stored_entries)
    outputs = _batched_cg_types(action, b, precondition, **options)
    return 8 * prod(b.shape) + workspace + sum(prod(shape) for shape, _ in outputs)


def _cg_regions(action, b, precondition=None, *, max_iterations, **options):
    shape = np.shape(b)
    columns = prod(shape[1:])
    steps = Poly.symbol("iters", int(max_iterations))
    parameters = ((b, shape[:1]),)
    return (
        RegionArgument(
            0,
            "action",
            parameters,
            (steps + 1) * columns,
            independent_columns=True,
            depth_times=steps + 1,
        ),
        RegionArgument(
            2,
            "precondition",
            parameters,
            steps * columns,
            independent_columns=True,
            depth_times=steps,
        ),
    )


def _cg_types(action, b, precondition=None, **options):
    regions = (action,) if precondition is None else (action, precondition)
    if len(b.shape) not in (1, 2):
        raise ValueError("The iteration needs a vector or a matrix of right-hand sides")
    for region in regions:
        (value,) = region.results
        if value.shape != (b.shape[0],) or value.dtype != b.dtype:
            raise ValueError("The action must preserve its vector's shape and dtype")
    info = b.shape[1:]
    return (b.shape, b.dtype), (info, "bool"), (info, "index"), (info, "index")


def _cg_flops(action, b, precondition=None, **options):
    action_arg, precondition_arg = _cg_regions(action, b, precondition, **options)
    step = 5 * b.shape[0]
    if precondition is not None:
        step += _body_work(precondition).flops
    return (
        action_arg.times * _body_work(action).flops
        + precondition_arg.times * step
        + 6 * prod(b.shape)
    )


def _cg_memory(action, b, precondition=None, **options):
    values = _cg_types(action, b, precondition)
    workspace = _body_work(action).stored_entries
    if precondition is not None:
        workspace = max(workspace, _body_work(precondition).stored_entries)
    return 5 * b.shape[0] + workspace + sum(prod(shape) for shape, _ in values)


def _returns(record):
    def decorate(operation):
        @wraps(operation)
        def run(*args, **options):
            x0 = options.pop("x0", None)
            if x0 is not None:
                name = operation.__name__
                if name == "lsmr":
                    return warm_lsmr(*args, x0, **options)
                solvers = {"conjugate_gradient": "cg", "minres": "minres", "gmres": "gmres"}
                if name not in solvers:
                    raise TypeError(f"{name} does not accept x0")
                action, rhs, *precondition = args
                pre = options.pop("precondition", precondition[0] if precondition else None)
                return iterative_solve(
                    action, rhs, x0, 1.0, 1.0, pre, solver=solvers[name], **options
                )
            if "precondition" in options:
                if len(args) > 2:
                    raise TypeError("The preconditioner was specified twice")
                args = (*args, options.pop("precondition"))
            return record(*operation(*args, **options))

        return run

    return decorate


@_returns(Iterate)
@kernel(
    result=_cg_types,
    flops=_cg_flops,
    memory=_cg_memory,
    kind="iteration",
    regions=_cg_regions,
    per_column_status=True,
)
def conjugate_gradient(
    action: Action,
    b: Array,
    *,
    precondition: Action | None,
    rtol: float,
    atol: float,
    max_iterations: int,
) -> Iterate:
    """Preconditioned conjugate gradients, column by column. The flops are the vector
    work of one iteration; the regions `action` and `precondition` add theirs.
    `action` and `precondition` return a value; the statuses of what they compute travel with it.
    `converged` refers to the true residual b − A x, recomputed once after the recurrence stops.

    M. R. Hestenes and E. Stiefel, Journal of Research of the NBS 49 (1952).
    """


@_returns(BatchedCG)
@kernel(
    result=_batched_cg_types,
    flops=_batched_cg_flops,
    memory=_batched_cg_memory,
    kind="iteration",
    regions=_batched_cg_regions,
)
def batched_conjugate_gradient(
    action: Action,
    b: Array,
    *,
    precondition: Action | None = None,
    rtol: float,
    atol: float,
    max_iterations: int,
    steps: int = 0,
    probe_columns: int | None = None,
) -> BatchedCG:
    """Modified batched CG with one matrix action per step and a final residual check.

    By default every column is a solve and is tracked for `steps` Lanczos steps.
    With `probe_columns` specified, the trailing columns are only tracked and the
    rest solve to the given tolerance and budget. With preconditioning by P⁻¹, the
    tridiagonals represent P⁻¹ᐟ² A P⁻¹ᐟ² started at P⁻¹ᐟ² b. Gardner et al. (2018).
    `Structax.Krylov.cgJacobi` derives the three-term recurrence for the normalized
    residuals from two consecutive CG steps.
    """


class CGLanczos(NamedTuple):
    value: Array
    converged: Array
    iterations: Array
    diagonal: Array
    off_diagonal: Array
    solve_status: Array
    probe_status: Array


def _cg_lanczos_regions(rhs, starts, status, *actions, steps, max_iterations, **_):
    n, columns = rhs.shape
    joint = (n, columns + starts.shape[1])
    phases = [
        ("action", ((rhs, joint),), Poly.symbol("iters", min(max_iterations, steps)), True),
        ("action", ((rhs, rhs.shape),), max(0, max_iterations - steps) + 1, True),
        (
            "precondition",
            ((rhs, rhs.shape),),
            Poly.symbol("iters", max_iterations),
            int(columns) > 1,
        ),
    ]
    if steps > max_iterations:
        phases.append(("action", ((starts, starts.shape),), steps - max_iterations, True))
    # In the instruction, the numerical inputs are followed by the compiled calls in phase order.
    first = len((rhs, starts, status))
    return tuple(RegionArgument(i, *phase) for i, phase in enumerate(phases, start=first))


def _cg_lanczos_types(rhs, starts, status, *actions, steps, **options):
    n, columns = rhs.shape
    size, probes = starts.shape
    if size != n or not 1 <= steps <= n or not columns or not probes or starts.dtype != rhs.dtype:
        raise ValueError("CG and Lanczos need compatible nonempty blocks")
    if status.shape not in ((), (columns,)) or status.dtype != np.int32:
        raise ValueError("CG needs a scalar or per-column initial status")
    phases = _cg_lanczos_regions(rhs, starts, status, steps=steps, **options)
    for region, phase in zip(actions, phases, strict=True):
        ((source, shape),) = phase.parameters
        if tuple((v.shape, v.dtype) for v in region.results) != ((shape, source.dtype),):
            raise ValueError("CG and Lanczos actions must preserve block shape and dtype")
    return (
        (rhs.shape, rhs.dtype),
        ((columns,), "bool"),
        ((columns,), "index"),
        ((steps, probes), "real"),
        ((steps - 1, probes), "real"),
        ((columns,), "index"),
        ((), "index"),
        ((), "index"),
    )


def _cg_lanczos_flops(rhs, starts, status, *actions, **options):
    phases = _cg_lanczos_regions(rhs, starts, status, **options)
    work = sum(s.times * _body_work(a).flops for s, a in zip(phases, actions, strict=True))
    cg_steps = next(s.times for s in phases if s.name == "precondition")
    return (
        work
        + 20 * cg_steps * prod(rhs.shape)
        + 4 * options["steps"] ** 2 * prod(starts.shape)
        + 10 * prod(rhs.shape)
    )


def _cg_lanczos_memory(rhs, starts, status, *actions, **options):
    workspace = max(_body_work(action).stored_entries for action in actions)
    outputs = _cg_lanczos_types(rhs, starts, status, *actions, **options)
    return (
        8 * prod(rhs.shape)
        + (3 * options["steps"] + 6) * prod(starts.shape)
        + workspace
        + sum(prod(shape) for shape, _ in outputs)
    )


@kernel(
    name="cg_lanczos",
    result=_cg_lanczos_types,
    flops=_cg_lanczos_flops,
    memory=_cg_lanczos_memory,
    kind="iteration",
    regions=_cg_lanczos_regions,
    per_column_status=True,
)
def _cg_lanczos(rhs, starts, status, *actions, rtol, atol, max_iterations, steps):
    """Run the coefficient and preconditioner regions at their declared column widths."""


def cg_lanczos(
    action: Action,
    rhs: Array,
    starts: Array,
    status: Array,
    *,
    precondition: Action | None = None,
    rtol: float,
    atol: float,
    max_iterations: int,
    steps: int,
) -> CGLanczos:
    """Apply a common coefficient to PCG and Lanczos columns during their overlapping steps.

    Each remaining step uses only its own block. The solve columns use the preconditioner.
    Lanczos uses the original probes and reorthogonalizes them against their previous basis.
    """
    callbacks = {
        "action": action,
        "precondition": (lambda v: v) if precondition is None else precondition,
    }
    options = dict(steps=steps, max_iterations=max_iterations, rtol=rtol, atol=atol)
    phases = _cg_lanczos_regions(rhs, starts, status, **options)
    return CGLanczos(
        *_cg_lanczos(rhs, starts, status, *(callbacks[s.name] for s in phases), **options)
    )


def _pivoted_regions(action, diagonal, *, rank, **options):
    return (RegionArgument(0, "action", ((diagonal, diagonal.shape),), rank),)


def _pivoted_types(action, diagonal, *, rank):
    if len(diagonal.shape) != 1 or not 1 <= rank < diagonal.shape[0]:
        raise ValueError("Pivoted Cholesky needs a diagonal and a rank smaller than its length")
    if tuple((v.shape, v.dtype) for v in action.results) != ((diagonal.shape, diagonal.dtype),) * 2:
        raise ValueError("The pivot action must return two columns of the working type")
    return ((diagonal.shape[0], rank), diagonal.dtype), ((), "real"), ((), "bool"), ((), "index")


@kernel(
    result=_pivoted_types,
    flops=lambda action, diagonal, *, rank: (
        rank * _body_work(action).flops + (4 * rank + 14) * rank * diagonal.shape[0]
    ),
    memory=lambda action, diagonal, *, rank: (
        (2 * rank + 8) * diagonal.shape[0] + _body_work(action).stored_entries
    ),
    kind="factorization",
    regions=_pivoted_regions,
)
def pivoted_cholesky(action: Action, diagonal: Array, *, rank: int) -> Any:
    """Partial pivoted Cholesky from a diagonal and a column action.

    The action returns the selected column and its adjoint counterpart. Return
    the factor, largest remaining diagonal and whether the entries seen agree
    with positive semidefiniteness. Harbrecht, Peters and Schneider (2012).
    """


def _map_regions(function, *arrays, count, column_loop=False):
    parameters = tuple((array, array.shape[1:]) for array in arrays)
    return (RegionArgument(0, "function", parameters, count, depth_times=int(count != 0)),)


def _mapped_types(function, *arrays, count, column_loop=False):
    if not arrays or any(not x.shape or x.shape[0] != count for x in arrays):
        raise ValueError("Every mapped array must have count entries on its leading axis")
    values = tuple(((count, *v.shape), v.dtype) for v in function.results)
    return (*values, ((count,), "index"))


def _mapped_memory(function, *arrays, count, column_loop=False):
    outputs = _mapped_types(function, *arrays, count=count)
    return _body_work(function).stored_entries + sum(prod(shape) for shape, _ in outputs)


def _map_inputs(operation):
    @wraps(operation)
    def mapped(function, inputs, *, count, column_loop=False):
        arrays = inputs if isinstance(inputs, tuple) else (inputs,)
        return operation(function, *arrays, count=count, column_loop=column_loop)

    return mapped


@_map_inputs
@kernel(
    result=_mapped_types,
    flops=lambda function, *arrays, count, column_loop=False: count * _body_work(function).flops,
    memory=_mapped_memory,
    regions=_map_regions,
)
def map(function: Callable[..., Any], inputs: Any, *, count: int, column_loop: bool = False) -> Any:
    """`function` applied to each slice of `inputs` along the leading axis, `count`
    times, with the results stacked. It costs `count` times its region and holds one
    slice of workspace at a time. Set column_loop for a traversal of matrix
    columns, so resource limits can distinguish it from ordinary batch maps."""


def _minres_regions(action, b, precondition=None, *, max_iterations, **options):
    columns = prod(b.shape[1:])
    steps = Poly.symbol("iters", int(max_iterations))
    parameters = ((b, b.shape[:1]),)
    return (
        RegionArgument(
            0,
            "action",
            parameters,
            (steps + 1) * columns,
            independent_columns=True,
            depth_times=steps + 1,
        ),
        RegionArgument(
            2,
            "precondition",
            parameters,
            (steps + 1) * columns,
            independent_columns=True,
            depth_times=steps + 1,
        ),
    )


def _minres_flops(action, b, precondition=None, **options):
    forward, pre = _minres_regions(action, b, precondition, **options)
    work = forward.times * _body_work(action).flops + pre.times * 56 * b.shape[0]
    return work if precondition is None else work + pre.times * _body_work(precondition).flops


@_returns(Iterate)
@kernel(
    result=_cg_types,
    flops=_minres_flops,
    memory=lambda action, b, precondition=None, **options: (
        _cg_memory(action, b, precondition) + 13 * b.shape[0] + 20
    ),
    kind="iteration",
    regions=_minres_regions,
    per_column_status=True,
)
def minres(
    action: Action,
    b: Array,
    precondition: Action | None = None,
    *,
    rtol: float,
    atol: float,
    max_iterations: int,
) -> Iterate:
    """Preconditioned Hermitian MINRES with constant vector storage and true residual checks.

    C. C. Paige and M. A. Saunders, SIAM J. Numer. Anal. 12(4), 617–629 (1975).
    """


def _gmres_flops(action, b, precondition=None, **options):
    steps = Poly.symbol("iters", options["max_iterations"])
    width = min(options["restart"], options["max_iterations"], b.shape[0])
    return _cg_flops(action, b, precondition, **options) + steps * (
        (6 * width + 12) * b.shape[0] + 4 * width
    ) * prod(b.shape[1:])


def _gmres_memory(action, b, precondition=None, **options):
    width = min(options["restart"], options["max_iterations"], b.shape[0])
    return _cg_memory(action, b, precondition) + 2 * width * (b.shape[0] + 2)


@_returns(Iterate)
@kernel(
    result=_cg_types,
    flops=_gmres_flops,
    memory=_gmres_memory,
    kind="iteration",
    regions=_cg_regions,
    per_column_status=True,
)
def gmres(
    action: Action,
    b: Array,
    precondition: Action | None = None,
    *,
    rtol: float,
    atol: float,
    max_iterations: int,
    restart: int,
) -> Iterate:
    """Restarted GMRES with right preconditioning, column by column, with the same
    conventions as `conjugate_gradient`. Y. Saad and M. H. Schultz (1986)."""


def _lsmr_regions(action, adjoint, b, *, columns, max_iterations, **options):
    count = prod(b.shape[1:])
    steps = Poly.symbol("iters", int(max_iterations))
    return (
        RegionArgument(0, "action", ((b, (columns,)),), (steps + 1) * count, depth_times=steps + 1),
        RegionArgument(
            1, "adjoint", ((b, b.shape[:1]),), (steps + 2) * count, depth_times=steps + 2
        ),
    )


class LeastSquaresIterate(NamedTuple):
    """The solution and a direction witnessing a lower bound on the operator norm."""

    value: Array
    norm_direction: Array
    converged: Array
    iterations: Array


def _lsmr_types(action, adjoint, b, *, columns, **options):
    if len(b.shape) not in (1, 2):
        raise ValueError("LSMR needs a vector or matrix of right-hand sides")
    for region, shape in ((action, b.shape[:1]), (adjoint, (columns,))):
        (v,) = region.results
        if v.shape != shape or v.dtype != b.dtype:
            raise ValueError("LSMR actions must map between their declared vector spaces")
    info = b.shape[1:]
    vector = ((columns, *info), b.dtype)
    return (vector, vector, (info, "bool"), (info, "index"), (info, "index"))


def _lsmr_flops(action, adjoint, b, *, columns, **options):
    forward, reverse = _lsmr_regions(action, adjoint, b, columns=columns, **options)
    return (
        forward.times * (_body_work(action).flops + 18 * (b.shape[0] + columns))
        + reverse.times * _body_work(adjoint).flops
    )


def _lsmr_memory(action, adjoint, b, *, columns, **options):
    return (
        10 * (columns + b.shape[0])
        + columns
        + (2 * columns + 3) * prod(b.shape[1:])
        + max(_body_work(action).stored_entries, _body_work(adjoint).stored_entries)
    )


@_returns(LeastSquaresIterate)
@kernel(
    result=_lsmr_types,
    flops=_lsmr_flops,
    memory=_lsmr_memory,
    kind="iteration",
    regions=_lsmr_regions,
    per_column_status=True,
)
def lsmr(
    action: Action,
    adjoint: Action,
    b: Array,
    *,
    columns: int,
    rtol: float,
    atol: float,
    max_iterations: int,
) -> LeastSquaresIterate:
    """LSMR for the minimum-norm least-squares solution, from the actions of A and Aᴴ,
    column by column. Stops when ‖r‖ ≤ atol + rtol (‖b‖ + ‖A‖ ‖x‖) or
    ‖Aᴴ r‖ ≤ atol + rtol ‖A‖ ‖r‖, measured again from the actions after the
    recurrence, with ‖A‖ estimated from below. D. C.-L. Fong and M. Saunders (2011).
    Proved in `Structax.Krylov.least_squares_minimal_residual`."""


class Ritz(NamedTuple):
    """Approximate eigenpairs of a Hermitian operator."""

    values: Array
    vectors: Array
    converged: Array
    iterations: Array


def _ritz_types(action, start, precondition=None, *, k=None, **options):
    n = start.shape[0]
    count = start.shape[1] if k is None else k
    if not 1 <= count <= n:
        raise ValueError("The requested number of Ritz pairs must lie between one and n")
    for region in (action, precondition):
        if region is not None:
            (v,) = region.results
            if v.shape != (n,) or v.dtype != start.dtype:
                raise ValueError("A Ritz action must preserve its vector's shape and dtype")
    return (
        ((count,), "real"),
        ((n, count), start.dtype),
        ((count,), "bool"),
        ((), "index"),
        ((), "index"),
    )


def _lanczos_regions(action, start, *, k, max_iterations, **options):
    size = min(start.shape[0], max_iterations)
    return (RegionArgument(0, "action", ((start, start.shape),), size + min(k, size)),)


def _lanczos_flops(action, start, *, k, max_iterations, **options):
    size = min(start.shape[0], max_iterations)
    (region,) = _lanczos_regions(action, start, k=k, max_iterations=max_iterations)
    return (
        region.times * _body_work(action).flops
        + (8 * size + k + 8) * size * start.shape[0]
        + 9 * size**3
    )


def _lanczos_memory(action, start, *, k, max_iterations, **options):
    size = min(start.shape[0], max_iterations)
    return (size + 4 * k + 5) * start.shape[0] + 4 * size**2 + _body_work(action).stored_entries


@_returns(Ritz)
@kernel(
    result=_ritz_types,
    flops=_lanczos_flops,
    memory=_lanczos_memory,
    kind="iteration",
    regions=_lanczos_regions,
)
def lanczos(
    action: Action, start: Array, *, k: int, largest: bool, rtol: float, max_iterations: int
) -> Ritz:
    """The k extreme eigenpairs of a Hermitian operator by Lanczos iteration with full
    reorthogonalization from the starting vector `start`. A pair is converged when its
    residual ‖A v − θ v‖, recomputed from the action, is at most rtol · max |θ|."""


def _lobpcg_regions(action, start, precondition=None, *, max_iterations, **options):
    if len(start.shape) != 2:
        raise ValueError("LOBPCG needs a block of starting vectors")
    n, count = start.shape
    steps = Poly.symbol("iters", int(max_iterations))
    parameters = ((start, (n,)),)
    return (
        RegionArgument(
            0, "action", parameters, 2 * count + min(n, 2 * count) * steps, depth_times=2 + steps
        ),
        RegionArgument(2, "precondition", parameters, count * steps, depth_times=steps),
    )


def _lobpcg_flops(action, start, precondition=None, **options):
    forward, pre = _lobpcg_regions(action, start, precondition, **options)
    n, count = start.shape
    steps = Poly.symbol("iters", int(options["max_iterations"]))
    width = count + min(n, 2 * count)
    local = 12 * n * (2 * count) ** 2 + 8 * n * width**2 + 9 * width**3
    flops = (
        forward.times * _body_work(action).flops + steps * local + 6 * n * count**2 + 9 * count**3
    )
    return flops if precondition is None else flops + pre.times * _body_work(precondition).flops


def _lobpcg_memory(action, start, precondition=None, **options):
    n, count = start.shape
    space = _body_work(action).stored_entries
    if precondition is not None:
        space = max(space, _body_work(precondition).stored_entries)
    return 16 * n * count + 5 * (count + min(n, 2 * count)) ** 2 + space


@_returns(Ritz)
@kernel(
    result=_ritz_types,
    flops=_lobpcg_flops,
    memory=_lobpcg_memory,
    kind="iteration",
    regions=_lobpcg_regions,
)
def lobpcg(
    action: Action,
    start: Array,
    precondition: Action | None = None,
    *,
    largest: bool,
    rtol: float,
    max_iterations: int,
) -> Ritz:
    """The extreme eigenpairs of a Hermitian operator by LOBPCG from the block of
    starting vectors `start`, one pair per column, converged as for `lanczos`."""


class Tridiagonal(NamedTuple):
    """The Lanczos tridiagonal matrices of several starting vectors, one per column:
    `diagonal` of shape (steps, m) and `off_diagonal` of shape (steps − 1, m)."""

    diagonal: Array
    off_diagonal: Array


def _tridiagonal_types(action, starts, *, steps):
    n, m = starts.shape
    (value,) = action.results
    if value.shape != (n,) or value.dtype != starts.dtype:
        raise ValueError("The Lanczos action must preserve its vector's shape and dtype")
    return ((steps, m), "real"), ((steps - 1, m), "real"), ((), "index")


def _tridiagonal_regions(action, starts, *, steps):
    if len(starts.shape) != 2:
        raise ValueError("Lanczos needs a matrix with one starting vector per column")
    n, m = starts.shape
    try:
        count = index(steps)
    except TypeError:
        raise ValueError("Lanczos steps must be an integer") from None
    if isinstance(steps, (bool, np.bool_)) or not 1 <= count <= int(n):
        raise ValueError("Lanczos needs an integer number of steps between one and n")
    return (
        RegionArgument(
            0, "action", ((starts, (n,)),), steps * m, independent_columns=True, depth_times=steps
        ),
    )


def _tridiagonal_flops(action, starts, *, steps):
    (region,) = _tridiagonal_regions(action, starts, steps=steps)
    n, m = starts.shape
    return region.times * _body_work(action).flops + 4 * steps**2 * n * m


def _tridiagonal_memory(action, starts, *, steps):
    n, m = starts.shape
    workspace = (steps + 4) * n + 4 * steps + _body_work(action).stored_entries
    return (workspace if int(m) else 0) + 2 * steps * m + 1


@_returns(Tridiagonal)
@kernel(
    result=_tridiagonal_types,
    flops=_tridiagonal_flops,
    memory=_tridiagonal_memory,
    kind="iteration",
    regions=_tridiagonal_regions,
)
def lanczos_tridiagonal(action: Action, starts: Array, *, steps: int) -> Tridiagonal:
    """`steps` Lanczos steps with full reorthogonalization from each column of `starts`,
    on a Hermitian operator. When a column's Krylov space is exhausted early, its
    remaining entries are chosen so that the Gauss quadrature of that column is exact."""


def _log_factor_regions(action, starts, *, steps):
    (region,) = _tridiagonal_regions(action, starts, steps=steps)
    n, m = starts.shape
    extra = max(0, index(steps) - 2) if steps < int(n) else 0
    return (region._replace(times=region.times + extra * m),)


def _log_factor_types(action, starts, *, steps):
    _tridiagonal_types(action, starts, steps=steps)
    n, m = starts.shape
    factors = ((n, m * steps), starts.dtype)
    return factors, factors, ((), "index")


def _log_factor_flops(action, starts, *, steps):
    n, m = starts.shape
    (region,) = _log_factor_regions(action, starts, steps=steps)
    return region.times * (_body_work(action).flops + 8 * n * steps) + m * (
        2 * n * steps**2 + 12 * n * steps + 13 * steps**3 + 10 * steps**2
    )


def _log_factor_memory(action, starts, *, steps):
    n, m = starts.shape
    workspace = (2 * steps + 7) * n + 8 * steps**2 + _body_work(action).stored_entries
    return 2 * n * steps * m + (workspace if int(m) else 0) + 1


@kernel(
    result=_log_factor_types,
    flops=_log_factor_flops,
    memory=_log_factor_memory,
    kind="iteration",
    regions=_log_factor_regions,
)
def log_quadrature_factors(action: Action, starts: Array, *, steps: int) -> tuple[Array, Array]:
    """Left and right factors of the differential of fixed-start Gauss log quadrature.
    For Hermitian dA the sum of the probe differentials is Re tr(leftᴴ dA right).
    Each start supplies one column pair per step, grouped in start order. An exhausted
    Krylov space gives the Fréchet derivative on that invariant subspace."""


def _directional_dtype(value, name):
    dtype = canonical_dtype(value) if hasattr(value, "dtype") else None
    if getattr(dtype, "kind", None) not in ("f", "c"):
        raise ValueError(f"directional {name} must be a floating or complex array")
    return dtype


def _check_directions(points, tangents):
    if len(points) != len(tangents):
        raise ValueError("directional needs one tangent for each point")
    for i, (point, tangent) in enumerate(zip(points, tangents, strict=True)):
        dtype = _directional_dtype(point, f"point {i}")
        tangent_dtype = _directional_dtype(tangent, f"tangent {i}")
        if point.shape != tangent.shape or dtype != tangent_dtype:
            raise ValueError(f"directional tangent {i} must have its point's shape and dtype")


def _directional_regions(function, *arrays):
    points = arrays[: len(arrays) // 2]
    return (RegionArgument(0, "function", tuple((x, x.shape) for x in points), 1),)


def _directional_types(function, *arrays):
    half = len(arrays) // 2
    _check_directions(arrays[:half], arrays[half:])
    outputs = (
        (v.shape, _directional_dtype(v, f"result {i}")) for i, v in enumerate(function.results)
    )
    return (*outputs, (function.status.shape, "index"))


def _directional_inputs(operation):
    @wraps(operation)
    def directional(function, points, tangents):
        _check_directions(points, tangents)
        result = operation(function, *points, *tangents)
        for i, v in enumerate(result if isinstance(result, tuple) else (result,)):
            _directional_dtype(v, f"result {i}")
        return result

    return directional


@_directional_inputs
@kernel(
    result=_directional_types,
    flops=lambda function, *arrays: 3 * _body_work(function).flops,
    memory=lambda function, *arrays: 2 * _body_work(function).stored_entries,
    regions=_directional_regions,
    per_column_status=True,
)
def directional(function: Callable[..., Any], points: Any, tangents: Any) -> Any:
    """The derivative of the region `function` at `points` along `tangents`, all of
    floating or complex arrays, by the
    backend's forward mode. The region holds no factorization or iteration on its
    parameters, which the planner checks, so this differentiates only products,
    sums and other operations that are exact."""


def _iterative_regions(action, b, x0, low, high, precondition=None, *, max_iterations, **options):
    steps = Poly.symbol("iters", int(max_iterations))
    count = prod(b.shape[1:])
    # Two warm-start checks and one terminal residual check. Block and
    # restarted methods also need actions at projection/restart boundaries.
    solver = options.get("solver")
    per_step = {"bicgstab": 2, "flexible_cg": 1, "chebyshev": 1}.get(solver, 4)
    actions = per_step * steps + (2 if solver == "chebyshev" else 3)
    inverse = per_step * steps
    parameters = ((b, b.shape[:1]),)
    return (
        RegionArgument(0, "action", parameters, actions * count, depth_times=actions),
        RegionArgument(5, "precondition", parameters, inverse * count, depth_times=inverse),
    )


def _iterative_types(action, b, x0, low, high, precondition=None, **options):
    if any(getattr(bound, "shape", ()) != () for bound in (low, high)):
        raise ValueError("Chebyshev bounds must be scalars")
    if x0.shape != b.shape or x0.dtype != b.dtype:
        raise ValueError("x0 must have the solution's shape and working dtype")
    return _cg_types(action, b, precondition)


def _iterative_width(b, *, solver, max_iterations, restart=30, history_size=30, **options):
    """Basis vectors held by the backend's solver, per column or for a whole block."""
    n, block = b.shape[0], len(b.shape) == 2
    if solver == "block_cg" and block:
        return n
    if solver == "block_gmres" and block:
        # The backend allocates one shared basis without an iteration cap.
        return min(n, max(1, restart * b.shape[1]))
    if solver in ("gmres", "flexible_gmres", "block_gmres"):
        return min(restart, max_iterations, n)
    if solver == "flexible_cg":
        return min(history_size, max(1, max_iterations), max(1, n))
    return 1


def _iterative_flops(action, b, x0, low, high, precondition=None, **options):
    regions = _iterative_regions(action, b, x0, low, high, precondition, **options)
    work = regions[0].times * _body_work(action).flops
    if precondition is not None:
        work += regions[1].times * _body_work(precondition).flops
    # The region count already includes every column.
    return work + regions[0].times * (30 + 16 * _iterative_width(b, **options)) * b.shape[0]


def _iterative_memory(action, b, x0, low, high, precondition=None, **options):
    width = _iterative_width(b, **options)
    return _cg_memory(action, b, precondition) + (4 * width + 20) * prod(b.shape)


@_returns(Iterate)
@kernel(
    result=_iterative_types,
    flops=_iterative_flops,
    memory=_iterative_memory,
    regions=_iterative_regions,
    kind="iteration",
    per_column_status=True,
)
def iterative_solve(
    action,
    b,
    x0,
    low,
    high,
    precondition=None,
    *,
    solver,
    rtol,
    atol,
    max_iterations,
    restart=30,
    history_size=30,
):
    """Warm-start Krylov iteration; x0 and polynomial bounds are runtime operands."""


def _warm_lsmr_regions(action, adjoint, b, x0, *, columns, max_iterations, **options):
    return _lsmr_regions(action, adjoint, b, columns=columns, max_iterations=max_iterations + 3)


def _warm_lsmr_types(action, adjoint, b, x0, *, columns, **options):
    if x0.shape != (columns, *b.shape[1:]) or x0.dtype != b.dtype:
        raise ValueError("x0 must have the least-squares solution's shape and dtype")
    return _lsmr_types(action, adjoint, b, columns=columns)


@_returns(LeastSquaresIterate)
@kernel(
    result=_warm_lsmr_types,
    regions=_warm_lsmr_regions,
    flops=lambda action, adjoint, b, x0, **kw: _lsmr_flops(
        action, adjoint, b, **dict(kw, max_iterations=kw["max_iterations"] + 3)
    ),
    memory=lambda action, adjoint, b, x0, **kw: _lsmr_memory(action, adjoint, b, **kw),
    kind="iteration",
    per_column_status=True,
)
def warm_lsmr(action, adjoint, b, x0, *, columns, rtol, atol, max_iterations):
    """Residual-shifted LSMR with an original-operator optimality check."""


def _shifted_gmres_regions(action, b, shifts, *, max_iterations, **options):
    calls = min(b.shape[0], max_iterations) + shifts.shape[0]
    return (RegionArgument(0, "action", ((b, b.shape),), calls),)


def _shifted_gmres_flops(action, b, shifts, *, max_iterations, **options):
    n, s = b.shape[0], shifts.shape[0]
    m = min(n, max_iterations)
    # Two projections per basis vector, plus one triangular direction
    # update and a sequence of Givens rotations per shift.
    return (m + s) * _body_work(action).flops + (8 + 2 * s) * n * m * m + 8 * s * (m * m + n * m)


def _shifted_gmres_memory(action, b, shifts, *, max_iterations, **options):
    n, s = b.shape[0], shifts.shape[0]
    m = min(n, max_iterations)
    return _body_work(action).stored_entries + n * (m + 1) + s * m * (n + 2) + 4 * n * s


@kernel(
    result=lambda action, b, shifts, **kw: (
        ((b.shape[0], shifts.shape[0]), b.dtype),
        ((shifts.shape[0],), "index"),
        ((shifts.shape[0],), "index"),
        ((), "index"),
    ),
    regions=_shifted_gmres_regions,
    flops=_shifted_gmres_flops,
    memory=_shifted_gmres_memory,
    kind="iteration",
)
def shifted_gmres(action, b, shifts, *, limits, tolerances, absolute, max_iterations):
    """One Arnoldi basis for unpreconditioned shifted minimum-residual solves."""


KERNELS = Kernels(
    _cg_lanczos,
    pivoted_cholesky,
    log_quadrature_factors,
    shifted_gmres,
    conjugate_gradient,
    batched_conjugate_gradient,
    map,
    minres,
    gmres,
    lsmr,
    lanczos,
    lobpcg,
    lanczos_tridiagonal,
    directional,
    iterative_solve,
    warm_lsmr,
)
