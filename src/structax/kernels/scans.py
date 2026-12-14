"""State recurrence declarations and shared shape and cost helpers."""

from math import prod

from . import array as k_array
from .cost import Poly
from .declare import RegionArgument, kernel
from .library import Kernels


@kernel(
    name="_semiseparable_block_solve",
    result=lambda a, b: (b.shape, b.dtype),
    flops=lambda a, b: prod(a.shape) * b.shape[-1],
    kernel_class="trsm",
    memory=lambda a, b: prod(a.shape) + 2 * prod(b.shape),
)
def semiseparable_block_solve(a, b):
    """Solve independent lower triangular blocks along the leading axis."""


def _trial_regions(trial, fallback, *arrays):
    parameters = tuple((x, x.shape) for x in arrays)
    return tuple(
        RegionArgument(i, name, parameters, 2 if i == 0 else 1)
        for i, name in enumerate(("trial", "fallback"))
    )


@kernel(
    name="_semiseparable_chunk_trial",
    result=lambda trial, fallback, *xs: (
        (fallback.results[0].shape, fallback.results[0].dtype),
        ((), "index"),
    ),
    flops=lambda trial, fallback, *xs: sum(
        ins.work.flops for region in (trial, trial, fallback) for ins in region.body
    ),
    memory=lambda trial, fallback, *xs: sum(
        ins.work.stored_entries for region in (trial, trial, fallback) for ins in region.body
    ),
    regions=_trial_regions,
)
def semiseparable_chunk_trial(trial, fallback, *arrays):
    """Use chunk arithmetic when its checks pass, otherwise sweep row by row."""


def scan_regions(step, state, *arrays, **_):
    parameters = ((state, state.shape), *((x, x.shape[1:]) for x in arrays))
    return (RegionArgument(0, "step", parameters, arrays[0].shape[0]),)


def scan_results(step, state, *arrays, **_):
    count = arrays[0].shape[0]
    if any(x.shape[0] != count for x in arrays):
        raise ValueError("recurrence inputs must have the same leading size")
    carry, *rows = step.results
    if carry.shape != state.shape or carry.dtype != state.dtype:
        raise ValueError("the recurrence must preserve the state shape and dtype")
    return (
        (state.shape, state.dtype),
        *(((count, *v.shape), v.dtype) for v in rows),
        ((count,), "index"),
    )


def scan_work(step, state, *arrays):
    return arrays[0].shape[0] * sum(ins.work.flops for ins in step.body)


def scan_memory(step, state, *arrays):
    return sum(ins.work.stored_entries for ins in step.body) + sum(
        prod(shape) for shape, _ in scan_results(step, state, *arrays)
    )


@kernel(
    name="_semiseparable_scan",
    result=scan_results,
    flops=scan_work,
    memory=scan_memory,
    regions=scan_regions,
)
def semiseparable_scan(step, state, *arrays):
    """Run one state recurrence, stacking the outputs of its steps."""


@kernel(
    name="_semiseparable_factor_scan",
    result=scan_results,
    flops=scan_work,
    memory=scan_memory,
    kind="factorization",
    regions=scan_regions,
)
def semiseparable_factor_scan(step, state, *arrays):
    """Run the Cholesky state recurrence as a factorization kernel."""


def _affine_scan_size(state, arrays):
    # Budget both parallel passes and the range check in addition to substitution.
    return arrays[0].shape[0] * prod(state.shape)


@kernel(
    name="_semiseparable_associative_scan",
    result=scan_results,
    flops=lambda step, state, *xs, dense_transfers=False, **_: (
        scan_work(step, state, *xs)
        + 32 * _affine_scan_size(state, xs)
        + (
            xs[0].shape[0]
            * (8 * state.shape[0] ** 2 + 96 * state.shape[0])
            * (state.shape[0] + state.shape[1])
            if dense_transfers
            else 0
        )
    ),
    memory=lambda step, state, *xs, dense_transfers=False, **_: (
        scan_memory(step, state, *xs)
        + 32 * _affine_scan_size(state, xs)
        + (32 * xs[0].shape[0] * state.shape[0] ** 2 if dense_transfers else 0)
    ),
    regions=scan_regions,
    depth=lambda step, state, *xs, **_: (
        Poly.log2(max(1, xs[0].shape[0]), ceiling=True) * sum(ins.work.depth for ins in step.body)
    ),
)
def semiseparable_associative_scan(
    step, state, *arrays, block_sources=False, dense_transfers=False
):
    """Scan affine steps from zero state, with diagonal or dense transfers."""


def length(x):
    magnitude = k_array.abs(x)
    scale = k_array.max(magnitude) if int(x.shape[0]) else k_array.sum(magnitude)
    unit = magnitude / k_array.where(k_array.eq(scale, 0), 1, scale)
    return k_array.where(
        k_array.isfinite(scale), scale * k_array.sqrt(k_array.sum(unit * unit)), scale
    )


def _parallel_work(step, state, *arrays):
    # Exact composition retains the sum of the ranks; it never compresses or
    # forms a block. Budget all levels and the sequential fallback.
    n, b, r = map(int, arrays[2].shape)
    columns = state.shape[1]
    work = scan_work(step, state, *arrays)
    while n > 1:
        pairs = n // 2
        work += pairs * (4 * b * r * r + 12 * b * r + 8 * b * (r + 1) * columns)
        n, r = pairs, 2 * r
    return work + 64 * prod(arrays[-1].shape) + 16 * prod(arrays[2].shape)


def _parallel_memory(step, state, *arrays):
    n, b, r = map(int, arrays[2].shape)
    memory = scan_memory(step, state, *arrays)
    while n > 1:
        memory += 16 * n * b * (r + state.shape[1] + 1) + 4 * n * r * r
        n, r = n // 2, 2 * r
    return memory


@kernel(
    name="_structured_bidiagonal_scan",
    result=scan_results,
    flops=_parallel_work,
    depth=lambda step, state, *xs: (
        Poly.log2(max(1, xs[0].shape[0]), ceiling=True) * sum(ins.work.depth for ins in step.body)
    ),
    memory=_parallel_memory,
    regions=scan_regions,
)
def structured_bidiagonal_scan(step, state, *arrays):
    """Exact DPLR affine reduction, retaining every generated rank."""


KERNELS = Kernels(
    semiseparable_block_solve,
    semiseparable_chunk_trial,
    semiseparable_scan,
    semiseparable_factor_scan,
    semiseparable_associative_scan,
    structured_bidiagonal_scan,
)
