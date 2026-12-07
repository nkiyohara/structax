"""Semiseparable matrices stored as generators of state recurrences."""

from dataclasses import dataclass, replace
from functools import partial
from math import prod
from typing import Any, ClassVar

import numpy as np

from . import kernels as k
from .backends import backend_of, canonical_dtype, register_kinds, working_dtype
from .fields import static
from .ir import ask, check, guard, verify
from .operators import (
    Array,
    Banded,
    Diagonal,
    Identity,
    Inverse,
    Leaf,
    Operator,
    Product,
    Sum,
    diag,
    identity,
    inv,
    same,
)
from .operators.helpers import _array, _orientations, _promote, _static_size
from .properties import Property, assume, hermitian, positive_definite
from .queries import Apply, Diag, LogAbsDet, LogDet, Query, SLogDet, Trace, logabsdet, slogdet
from .rules import shapes
from .rules.core import fact, factorization, properties_of, reduction, rewrite

_CELERITE = (
    "D. Foreman-Mackey et al., AJ 154 (2017), 220, §5, arXiv:1703.09710; "
    "J.-B. Delisle et al., A&A 638 (2020), A95, doi:10.1051/0004-6361/201936906"
)
_PARALLEL_SSM = (
    "J. T. H. Smith et al., Simplified State Space Layers for Sequence Modeling, ICLR 2023"
)
_CHUNKED_SSM = "T. Dao and A. Gu, Transformers are SSMs, ICML 2024, §6, arXiv:2405.21060"


@k.kernel(
    result=lambda a, b: (b.shape, b.dtype),
    flops=lambda a, b: prod(a.shape) * b.shape[-1],
    kernel_class="trsm",
    memory=lambda a, b: prod(a.shape) + 2 * prod(b.shape),
)
def _semiseparable_block_solve(a, b):
    """Solve independent lower triangular blocks along the leading axis."""


def _trial_regions(trial, fallback, *arrays):
    parameters = tuple((x, x.shape) for x in arrays)
    return tuple(
        k.RegionArgument(i, name, parameters, 2 if i == 0 else 1)
        for i, name in enumerate(("trial", "fallback"))
    )


@k.kernel(
    result=lambda trial, fallback, *xs: (
        (fallback.results[0].shape, fallback.results[0].dtype),
        ((), "index"),
    ),
    flops=lambda trial, fallback, *xs: sum(
        ins.work.flops for region in (trial, trial, fallback) for ins in region.body
    ),
    memory=lambda trial, fallback, *xs: sum(
        ins.work.memory for region in (trial, trial, fallback) for ins in region.body
    ),
    regions=_trial_regions,
)
def _semiseparable_chunk_trial(trial, fallback, *arrays):
    """Use chunk arithmetic when its checks pass, otherwise sweep row by row."""


def _scan_regions(step, state, *arrays, **_):
    parameters = ((state, state.shape), *((x, x.shape[1:]) for x in arrays))
    return (k.RegionArgument(0, "step", parameters, arrays[0].shape[0]),)


def _scan_results(step, state, *arrays, **_):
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


def _scan_work(step, state, *arrays):
    return arrays[0].shape[0] * sum(ins.work.flops for ins in step.body)


def _scan_memory(step, state, *arrays):
    return sum(ins.work.memory for ins in step.body) + sum(
        prod(shape) for shape, _ in _scan_results(step, state, *arrays)
    )


@k.kernel(result=_scan_results, flops=_scan_work, memory=_scan_memory, regions=_scan_regions)
def _semiseparable_scan(step, state, *arrays):
    """Run one state recurrence, stacking the outputs of its steps."""


@k.kernel(
    result=_scan_results,
    flops=_scan_work,
    memory=_scan_memory,
    kind="factorization",
    regions=_scan_regions,
)
def _semiseparable_factor_scan(step, state, *arrays):
    """Run the Cholesky state recurrence as a factorization kernel."""


def _affine_scan_size(state, arrays):
    # Budget both parallel passes and the range check in addition to substitution.
    return arrays[0].shape[0] * prod(state.shape)


@k.kernel(
    result=_scan_results,
    flops=lambda step, state, *xs, dense_transfers=False, **_: (
        _scan_work(step, state, *xs)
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
        _scan_memory(step, state, *xs)
        + 32 * _affine_scan_size(state, xs)
        + (32 * xs[0].shape[0] * state.shape[0] ** 2 if dense_transfers else 0)
    ),
    regions=_scan_regions,
    depth=lambda step, state, *xs, **_: (
        k.Poly.log2(max(1, xs[0].shape[0]), ceiling=True) * sum(ins.work.depth for ins in step.body)
    ),
)
def _semiseparable_associative_scan(
    step, state, *arrays, block_sources=False, dense_transfers=False
):
    """Scan affine steps from zero state, with diagonal or dense transfers."""


def _use_parallel_scan(n, array):
    from .backends.jax_parallel import _MIN_PARALLEL_SIZE, _on_cpu

    return n >= _MIN_PARALLEL_SIZE and not _on_cpu(array)


def _jax_affine_scan(sequential, step, state, *arrays, block_sources=False, dense_transfers=False):
    if canonical_dtype(state).kind not in "fc" or not _use_parallel_scan(
        arrays[0].shape[0], arrays[0]
    ):
        return sequential(step, state, *arrays)

    from jax import lax
    from jax import numpy as jnp

    from .backends.jax_parallel import _magnitude

    def transport(a, b):
        return a @ b if dense_transfers else a * b

    def compose(left, right):
        p, q = left
        a, b = right
        return transport(a, p), transport(a, q) + b

    def in_range(value):
        precision = jnp.finfo(value.dtype)
        magnitude = _magnitude(value)
        # Conservatively leave room for every product and rank-sized sum. This
        # also rejects subnormal products before a zero can hide underflow.
        low = jnp.sqrt(4 * precision.tiny)
        high = jnp.sqrt(precision.max) / (4 * max(state.shape[0], 1))
        return jnp.all(
            jnp.isfinite(value) & ((value == 0) | ((magnitude >= low) & (magnitude <= high))),
            axis=(-2, -1),
        )

    def checked_compose(left, right):
        p, q, good_left = left
        a, b, good_right = right
        product, source = a @ p, a @ q + b
        good = good_left & good_right & in_range(product) & in_range(source)
        return product, source, good

    def prefix(*arrays):
        if block_sources:
            source, *transfers = arrays
        else:
            _, v, rhs, *transfers = arrays
            source = v[:, :, None] * rhs[:, None, :]
        if not transfers:
            ends = lax.associative_scan(jnp.add, source)
            return ends, source, source, None, True
        transfer = transfers[0] if dense_transfers else transfers[0][:, :, None]
        injection = source if block_sources else transfer * source
        if dense_transfers:
            safe = in_range(transfer) & in_range(injection)
            _, ends, safe = lax.associative_scan(checked_compose, (transfer, injection, safe))
            return ends, source, injection, transfer, jnp.all(safe)
        _, ends = lax.associative_scan(compose, (transfer, injection))
        return ends, source, injection, transfer, True

    def starts(ends, state):
        return jnp.concatenate((state[None], ends[:-1]))

    def valid(state, *arrays):
        ends, source, injection, transfer, safe = prefix(*arrays)
        incoming = starts(ends, state)
        transported = incoming if transfer is None else transport(transfer, incoming)
        expected = (
            transfer * (incoming + source)
            if transfer is not None and not block_sources
            else transported + injection
        )
        scale = jnp.maximum(_magnitude(transported), _magnitude(injection))
        scale = jnp.maximum(scale, _magnitude(expected))
        return safe & jnp.all(
            jnp.isfinite(ends)
            & jnp.isfinite(scale)
            & (_magnitude(ends - expected) <= (32 * jnp.finfo(ends.dtype).eps) * scale)
        )

    def parallel():
        ends, *_ = prefix(*arrays)
        incoming = starts(ends, state)
        outputs = incoming if block_sources else (arrays[0][:, None, :] @ incoming)[:, 0, :]
        return ends[-1], outputs, jnp.zeros((ends.shape[0],), dtype=jnp.int32)

    arrays = tuple(map(jnp.asarray, arrays))
    # Reassociation can exceed the working range even when the original sweep succeeds.
    # Keep the trial out of autodiff so a discarded infinity cannot corrupt cotangents.
    safe = valid(*map(lax.stop_gradient, (state, *arrays)))
    return lax.cond(safe, parallel, lambda: sequential(step, state, *arrays))


def _register_sequential_scans(backend):
    if backend.name == "torch":
        from .backends.torch_loops import scan
    elif backend.name == "numpy":

        def scan(advance, init, xs):
            count = len(xs[0]) if xs else 0
            carry = init
            collected = []
            for i in range(count):
                carry, out = advance(carry, tuple(arr[i] for arr in xs))
                collected.append(out)
            if not collected:
                return carry, ()
            return carry, tuple(
                np.stack([row[j] for row in collected], axis=0) for j in range(len(collected[0]))
            )
    else:
        from jax.lax import scan

    def run(step, state, *arrays):
        def advance(carry, rows):
            (next_state, *outputs), status = step(carry, *rows)
            return next_state, (*outputs, status)

        final, outputs = scan(advance, state, arrays)
        return final, *outputs

    backend.kernels.setdefault(_semiseparable_factor_scan.__name__, run)
    backend.kernels.setdefault(_semiseparable_scan.__name__, run)


def _register_scans(like=None):
    # Keep the declarations local until kernels exposes a scan with a carried state.
    backend = backend_of() if like is None else backend_of(like)

    def block_solve(a, b):
        solve = backend.kernels["solve_triangular"]
        if backend.name == "numpy":
            return np.stack([solve(x, y, lower=True) for x, y in zip(a, b, strict=True)])
        return solve(a, b, lower=True)

    def solve_trial(trial, fallback, *arrays):
        if backend.name == "jax":
            from jax import core, lax

            if any(isinstance(x, core.Tracer) for x in arrays):
                # A rejected trial can contain infinities. Keep it outside AD,
                # including for the operator action in the equation derivative.
                (_, valid), _ = trial(*map(lax.stop_gradient, arrays))

                def accepted():
                    (value, _), status = trial(*arrays)
                    return value, status

                return lax.cond(valid, accepted, lambda: fallback(*arrays))
        (value, valid), status = trial(*arrays)
        return (value, status) if valid else fallback(*arrays)

    backend.kernels.setdefault(_semiseparable_block_solve.__name__, block_solve)
    backend.kernels.setdefault(_semiseparable_chunk_trial.__name__, solve_trial)
    name = _semiseparable_associative_scan.__name__
    if name in backend.kernels:
        return
    if _semiseparable_scan.__name__ not in backend.kernels:
        _register_sequential_scans(backend)
    sequential = backend.kernels[_semiseparable_scan.__name__]

    def affine_scan(step, state, *arrays, block_sources=False, dense_transfers=False):
        return sequential(step, state, *arrays)

    backend.kernels.setdefault(
        name, partial(_jax_affine_scan, sequential) if backend.name == "jax" else affine_scan
    )


@dataclass(frozen=True, repr=False, eq=False)
class Semiseparable(Leaf):
    """A diagonal and two strict triangles stored in generator form."""

    serializable: ClassVar[bool] = True

    diagonal: Array
    u: Array
    v: Array
    transitions: Array | None = None
    upper_u: Array | None = None
    upper_v: Array | None = None
    upper_transitions: Array | None = None
    chunk_size: int | None = static(default=None)

    def __post_init__(self):
        _validate(self.diagonal, self.u, self.v, self.transitions, self.chunk_size)
        if self.upper_u is not None and self.upper_v is not None:
            _validate(self.diagonal, self.upper_u, self.upper_v, self.upper_transitions, None)
        elif any(x is not None for x in (self.upper_u, self.upper_v, self.upper_transitions)):
            raise ValueError("supply both upper generators to specify the upper triangle")

    @property
    def shape(self):
        return (self.diagonal.shape[0],) * 2

    @property
    def dtype(self):
        return _dtype(self.diagonal, *self._lower(), *self._upper_storage())

    def conj(self):
        """Conjugate every entry by changing the orientation."""
        return _conjugate(self)

    def _lower(self):
        return self.u, self.v, self.transitions

    def _upper_storage(self):
        return self.upper_u, self.upper_v, self.upper_transitions

    def _sides(self):
        lower = self._lower()
        upper = _orient(lower, "adjoint") if self.upper_u is None else self._upper_storage()
        return _orient(lower, self.orientation), _orient(upper, self.orientation)

    def matvec(self, x):
        return _apply(self, x)

    def norm_bound(self):
        dtype = working_dtype(self.dtype)
        lower = _side_bound(self._lower(), False, dtype)
        upper = lower if self.upper_u is None else _side_bound(self._upper_storage(), True, dtype)
        return _length(_cast(self.diagonal, dtype)) + lower + upper


@dataclass(frozen=True, repr=False, eq=False)
class SemiseparableTriangular(Leaf):
    """A triangular matrix stored as a diagonal and a strict-triangle recurrence."""

    serializable: ClassVar[bool] = True

    diagonal: Array
    u: Array
    v: Array
    transitions: Array | None = None
    lower: bool = static(default=True)
    chunk_size: int | None = static(default=None)

    def __post_init__(self):
        if not isinstance(self.lower, (bool, np.bool_)):
            raise TypeError("lower must be a static Boolean")
        _validate(self.diagonal, self.u, self.v, self.transitions, self.chunk_size)

    @property
    def shape(self):
        return (self.diagonal.shape[0],) * 2

    @property
    def dtype(self):
        return _dtype(self.diagonal, self.u, self.v, self.transitions)

    def conj(self):
        """Conjugate every entry by changing the orientation."""
        return _conjugate(self)

    def _stored(self):
        return self.u, self.v, self.transitions

    def _sides(self):
        return (_orient(self._stored(), self.orientation),)

    def matvec(self, x):
        return _apply(self, x)

    def norm_bound(self):
        dtype = working_dtype(self.dtype)
        return _length(_cast(self.diagonal, dtype)) + _side_bound(
            self._stored(), not self.lower, dtype
        )


def semiseparable(
    diagonal,
    u,
    v,
    transitions=None,
    *properties: Property,
    upper_u=None,
    upper_v=None,
    upper_transitions=None,
    chunk_size=None,
) -> Semiseparable:
    """Build a semiseparable matrix with generators of shape `(n, r)`.

    Below the diagonal, row i and column j give u[i]ᵀ A[i-1] … A[j] v[j].
    Above it, the optional upper generators use the same row and column indexing
    with the transitions in reverse traversal order. By default the upper triangle
    is the adjoint of the lower. Omitted transitions are identities.

    Long diagonal sweeps use a parallel scan on JAX accelerators. A `chunk_size`
    strictly between one and n batches the local work into blocks.
    """
    lower = _inputs(u, v, transitions)
    upper = _inputs(upper_u, upper_v, upper_transitions)
    result = Semiseparable(_array(diagonal, 1), *lower, *upper, chunk_size=chunk_size)
    return assume(result, *properties) if properties else result


def semiseparable_triangular(
    diagonal, u, v, transitions=None, *, lower=True, chunk_size=None
) -> SemiseparableTriangular:
    """Build a triangular matrix using the corresponding side of `semiseparable`."""
    return SemiseparableTriangular(
        _array(diagonal, 1), *_inputs(u, v, transitions), lower=lower, chunk_size=chunk_size
    )


def causal_ssm(a, b, c, d=None, *, chunk_size=None) -> SemiseparableTriangular:
    """Build the causal state-space map with input b, output c and direct term d.

    The state starts at zero. The transition can include the unused step into
    the first row, or start with the step from row zero to row one.
    """
    c, b, a = _inputs(c, b, a)
    n = b.shape[0]
    if a is not None and a.shape[0] == n:
        a = a[1:]
    dtype = _dtype(b, c)
    diagonal = k.sum(_cast(c, dtype) * _cast(b, dtype), axis=1)
    if d is not None:
        shape = np.shape(d)
        if shape not in ((), (n,)):
            raise ValueError("the direct term must be scalar or have one entry per step")
        direct = d if type(d) in (int, float, complex) else _array(d, len(shape))
        diagonal = k.add(diagonal, direct)
    return SemiseparableTriangular(diagonal, c, b, a, chunk_size=chunk_size)


def _inputs(u, v, transitions):
    if transitions is not None:
        transitions = _array(transitions, len(np.shape(transitions)))
    return tuple(_array(x, 2) if x is not None else None for x in (u, v)) + (transitions,)


def _validate(diagonal, u, v, transitions, chunk_size):
    if len(diagonal.shape) != 1 or u is None or v is None or len(u.shape) != 2:
        raise ValueError("expected a vector diagonal and two matrix generators")
    n, rank = map(int, u.shape)
    if v.shape != u.shape or diagonal.shape != (n,):
        raise ValueError("the generators must have matching shape (n, rank)")
    if transitions is not None and transitions.shape not in (
        (max(0, n - 1), rank),
        (max(0, n - 1), rank, rank),
    ):
        raise ValueError("transitions must have shape (n - 1, rank) or (n - 1, rank, rank)")
    if chunk_size is not None and not _static_size(chunk_size, "chunk_size"):
        raise ValueError("chunk_size must be positive")
    _register_scans(u)


def _dtype(*arrays):
    return _promote(*(canonical_dtype(x) for x in arrays if x is not None))


def _cast(x, dtype):
    return x if x is None or canonical_dtype(x) == dtype else k.astype(x, dtype=dtype)


def _conjugate(a):
    return replace(a, orientation=_orientations[True][_orientations[False][a.orientation]])


def _transposed(a):
    return a.orientation in ("transpose", "adjoint")


def _transpose(x):
    return k.moveaxis(x, source=-1, destination=-2)


def _orient(generators, orientation):
    u, v, transitions = generators
    if orientation in ("transpose", "adjoint"):
        u, v = v, u
        if transitions is not None and len(transitions.shape) == 3:
            transitions = _transpose(transitions)
    if orientation in ("conjugate", "adjoint"):
        return tuple(k.conj(x) if x is not None else None for x in (u, v, transitions))
    return u, v, transitions


def _ordered(generators, reverse, dtype):
    return tuple(_cast(k.flip(x) if reverse and x is not None else x, dtype) for x in generators)


def _diagonal(a):
    return _oriented_entries(a, a.diagonal)


def _oriented_entries(a, values):
    return k.conj(values) if a.orientation in ("conjugate", "adjoint") else values


def _directions(a):
    directions = (False, True) if isinstance(a, Semiseparable) else (not a.lower,)
    return (reverse ^ _transposed(a) for reverse in directions)


def _apply(a, x):
    dtype = _promote(a.dtype, canonical_dtype(x))
    x = _cast(x, dtype)
    n = int(a.shape[0])
    vector = len(x.shape) == 1
    if vector:
        x = k.reshape(x, shape=(n, 1))
    out = _cast(_diagonal(a), dtype)[:, None] * x
    if n > 1 and int(x.shape[1]):
        for generators, reverse in zip(a._sides(), _directions(a), strict=True):
            u, _, _ = generators
            if not int(u.shape[1]):
                continue
            generators = _ordered(generators, reverse, dtype)
            rhs = k.flip(x) if reverse else x
            block = a.chunk_size or 1
            part = (
                _checked_chunked(generators, rhs, block)
                if 1 < block < n
                else _substitute(generators, rhs)
            )
            out = out + (k.flip(part) if reverse else part)
    return k.reshape(out, shape=(n,)) if vector else out


def _advance(a, state, *, diagonal):
    if a is None:
        return state
    return a[..., :, None] * state if diagonal else k.matmul(a, state)


def _steps(transitions):
    return transitions is not None and len(transitions.shape) == 2


def _diagonal_steps(transitions):
    return transitions is None or _steps(transitions)


def _substitute(generators, rhs, pivots=None, *, parallel=True):
    """Sweep in traversal order, carrying the state of previously visited columns."""
    u, v, transitions = generators
    n, rank = u.shape
    if not int(n):
        return rhs
    state = k.zeros((rank, rhs.shape[1]), dtype=rhs.dtype, like=rhs)
    diagonal = _steps(transitions)

    def step(state, u, v, x, *extra):
        emitted = k.matmul(u, state)
        if pivots is None:
            value, source = emitted, x
        else:
            pivot, *extra = extra
            value = source = (x - emitted) / pivot
        transition = extra[0] if extra else None
        return _advance(transition, state + v[:, None] * source, diagonal=diagonal), value

    values = (u, v, rhs) if pivots is None else (u, v, rhs, pivots)
    scan = (
        _semiseparable_associative_scan
        if parallel and pivots is None and _diagonal_steps(transitions)
        else _semiseparable_scan
    )
    _, result = scan(step, state, *values, *_outgoing_steps(transitions))
    return result


def _identity_steps(a, count):
    rank = a.shape[-1]
    unit = (
        k.ones((1, rank), dtype=a.dtype, like=a)
        if _steps(a)
        else k.one_hot(k.arange(a, n=rank), n=rank, dtype=a.dtype)[None, :, :]
    )
    return k.broadcast_to(unit, shape=(count, *unit.shape[1:]))


def _outgoing_steps(transitions):
    if transitions is None:
        return ()
    return (k.concatenate((transitions, _identity_steps(transitions, 1))),)


def _product_range(x, width):
    """Leave normal-range headroom for products and sums of width terms."""
    if np.dtype(x.dtype).kind not in "fc":
        return k.all(k.isfinite(x))
    precision = np.finfo(x.dtype)
    magnitude = k.component_abs(x)
    low, high = np.sqrt(4 * precision.tiny), np.sqrt(precision.max) / (4 * max(width, 1))
    return k.all(
        k.logical_and(
            k.isfinite(x),
            k.where(k.eq(x, 0), True, k.logical_and(k.ge(magnitude, low), k.le(magnitude, high))),
        )
    )


def _checked_chunked(generators, rhs, block, pivots=None):
    u, v, transitions = generators
    diagonal = () if pivots is None else (pivots,)
    steps = () if transitions is None else (transitions,)

    def trial(u, v, rhs, *extra):
        diagonal = extra[:1] if pivots is not None else ()
        steps = extra[1:] if diagonal else extra
        return _chunked((u, v, steps[0] if steps else None), rhs, block, *diagonal)

    def fallback(u, v, rhs, *extra):
        diagonal = extra[:1] if pivots is not None else ()
        steps = extra[1:] if diagonal else extra
        return _substitute((u, v, steps[0] if steps else None), rhs, *diagonal, parallel=False)

    return _semiseparable_chunk_trial(trial, fallback, u, v, rhs, *diagonal, *steps)


def _chunked(generators, rhs, block, pivots=None):
    """Batch the local triangle, incoming response and outgoing state products.

    The local triangles have at most block² entries each. The inter-block sweep
    carries a state between blocks (Dao and Gu, ICML 2024, §6). With pivots,
    eliminate each block before propagating its closed-loop state transition.
    Return the result and whether the block arithmetic stayed in range.
    """
    u, v, transitions = generators
    n, rank = u.shape
    n = int(n)
    count = (n + block - 1) // block
    pad = count * block - n

    def blocks(x):
        return k.reshape(k.pad(x, after=pad), shape=(count, block, *x.shape[1:]))

    u, v, x = map(blocks, (u, v, rhs))
    width = max(block, int(rank), int(rhs.shape[1]))
    safe = k.logical_and(_product_range(u, width), _product_range(v, width))
    safe = k.logical_and(safe, _product_range(x, width))
    diagonal = _steps(transitions)
    if transitions is None:
        injection = _transpose(v)
        local = k.tril(k.matmul(u, injection), k=-1)
        incoming = u
        transfer = None
    else:
        t = k.concatenate((_identity_steps(transitions, 1), transitions))
        if pad:
            t = k.concatenate((t, _identity_steps(transitions, pad)))
        t = k.reshape(t, shape=(count, block, *t.shape[1:]))
        local, incoming, injection, transfer, valid = _chunk_coefficients(u, v, t, transitions)
        safe = k.logical_and(safe, valid)

    if pivots is not None:
        unit = k.one_hot(k.arange(u, n=block), n=block, dtype=rhs.dtype)
        padded = k.concatenate((pivots, k.ones((pad,), dtype=rhs.dtype, like=rhs)))
        d = k.reshape(padded, shape=(count, block))
        local = local + d[:, :, None] * unit
        solved = _semiseparable_block_solve(local, k.concatenate((x, incoming), axis=2))
        y, response = solved[:, :, : rhs.shape[1]], solved[:, :, rhs.shape[1] :]
        unit = k.one_hot(k.arange(u, n=rank), n=rank, dtype=rhs.dtype)
        if transfer is None:
            transfer = k.broadcast_to(unit, shape=(count, rank, rank))
        elif diagonal:
            transfer = transfer[:, :, None] * unit
        transfer = transfer - k.matmul(injection, response)
        source = k.matmul(injection, y)
        state = k.zeros((rank, rhs.shape[1]), dtype=rhs.dtype, like=rhs)

        def inter_block(state, source, transfer):
            return k.matmul(transfer, state) + source, state

        _, starts = _semiseparable_associative_scan(
            inter_block, state, source, transfer, block_sources=True, dense_transfers=True
        )
        out = y - k.matmul(response, starts)
        # Check elimination before accepting it, including with check=False. A
        # local coefficient or response can overflow even when substitution works.
        left, coupling = k.matmul(local, out), k.matmul(incoming, starts)
        scale = k.maximum(k.abs(x), k.maximum(k.abs(left), k.abs(coupling)))
        tolerance = 32 * (block + int(rank)) * np.finfo(rhs.dtype).eps
        valid = k.all(
            k.logical_and(
                k.logical_and(k.isfinite(out), k.isfinite(scale)),
                k.le(k.abs((x - coupling) - left), tolerance * scale),
            )
        )
        return k.reshape(out, shape=(count * block, rhs.shape[1]))[:n], k.logical_and(safe, valid)

    local = k.matmul(local, x)
    source = k.matmul(injection, x)
    state = k.zeros((rank, rhs.shape[1]), dtype=rhs.dtype, like=rhs)

    def inter_block(state, source, *step):
        transition = step[0] if step else None
        return _advance(transition, state, diagonal=diagonal) + source, state

    transfers = () if transfer is None else (transfer,)
    if _diagonal_steps(transitions):
        _, starts = _semiseparable_associative_scan(
            inter_block, state, source, *transfers, block_sources=True
        )
    else:
        _, starts = _semiseparable_scan(inter_block, state, source, *transfers)
    out = local + k.matmul(incoming, starts)
    return k.reshape(out, shape=(count * block, rhs.shape[1]))[:n], k.logical_and(
        safe, k.all(k.isfinite(out))
    )


def _chunk_coefficients(u, v, steps, transitions):
    """Propagate local input columns and the incoming state basis in parallel.

    A boundary state follows the last generator injection of its chunk; the
    first transition in the next chunk transports it to that chunk's first row.
    """
    count, block, rank = u.shape
    diagonal = _steps(transitions)
    transfer = _identity_steps(transitions, count)
    unit = k.one_hot(k.arange(u, n=block), n=block, dtype=u.dtype)
    state = k.zeros((count, rank, block), dtype=u.dtype, like=u)
    width = max(int(block), int(rank))
    valid = _product_range(steps, width)
    local, incoming = [], []
    for i in range(int(block)):
        step, row = steps[:, i], u[:, i : i + 1]
        state = _advance(step, state, diagonal=diagonal)
        local.append(k.matmul(row, state))
        if diagonal:
            transfer = step * transfer
            incoming.append(row * transfer[:, None, :])
        else:
            transfer = k.matmul(step, transfer)
            incoming.append(k.matmul(row, transfer))
        state = state + v[:, i, :, None] * unit[i]
        valid = k.logical_and(valid, _product_range(transfer, width))
        valid = k.logical_and(valid, _product_range(state, width))
    return (
        k.concatenate(tuple(local), axis=1),
        k.concatenate(tuple(incoming), axis=1),
        state,
        transfer,
        valid,
    )


def _length(x):
    magnitude = k.abs(x)
    scale = k.max(magnitude) if int(x.shape[0]) else k.sum(magnitude)
    unit = magnitude / k.where(k.eq(scale, 0), 1, scale)
    return k.where(k.isfinite(scale), scale * k.sqrt(k.sum(unit * unit)), scale)


def _side_bound(generators, reverse, dtype):
    u, v, transitions = (
        k.abs(x) if x is not None else None for x in _ordered(generators, reverse, dtype)
    )
    n, rank = map(int, u.shape)
    if n < 2 or not rank:
        return k.sum(u[:0])
    state = k.zeros((rank, 1), dtype=u.dtype, like=u)

    def step(state, u, v, *a):
        transition = a[0] if a else None
        updated = _advance(transition, state + v[:, None], diagonal=_steps(transitions))
        return updated, k.matmul(u, updated)

    steps = () if transitions is None else (transitions,)
    _, rows = _semiseparable_scan(step, state, u[1:], v[:-1], *steps)
    # An absolute row sum bounds the row's Euclidean length.
    return _length(rows)


def _is_triangle_inverse(a):
    return isinstance(a.operand, SemiseparableTriangular)


def _has_diagonal_sweep(a):
    if isinstance(a, Semiseparable):
        return _diagonal_steps(a.transitions) or (
            a.upper_u is not None and _diagonal_steps(a.upper_transitions)
        )
    return isinstance(a, SemiseparableTriangular) and _diagonal_steps(a.transitions)


@reduction(
    Apply,
    where=_has_diagonal_sweep,
    batchable=True,
    proof="Structax.Semiseparable.affine_scan_assoc",
    reference=_PARALLEL_SSM,
)
def apply_semiseparable_diagonal(
    a: Semiseparable | SemiseparableTriangular, vector: Array
) -> Array:
    """Apply the generators using associative composition of diagonal affine steps."""
    return a.matvec(vector)


def _valid_pivots(pivots):
    return k.all(k.logical_and(k.isfinite(pivots), k.ne(pivots, 0)))


def _has_chunks(triangle):
    return 1 < (triangle.chunk_size or 1) < int(triangle.shape[0])


@reduction(
    Apply,
    where=lambda a: _is_triangle_inverse(a) and _has_chunks(a.operand),
    batchable=True,
    proof="Structax.Semiseparable.chunked_triangular_solve",
    reference=_CHUNKED_SSM,
)
def solve_semiseparable_triangular(a: Inverse, vector: Array) -> Array:
    """Eliminate local blocks, then propagate their rank-sized boundary states."""
    return _solve_triangle(a.operand, vector)


@reduction(
    Apply,
    where=lambda a: _is_triangle_inverse(a) and not _has_chunks(a.operand),
    batchable=True,
    proof="Structax.Semiseparable.triangular_solve",
)
def substitute_semiseparable_triangular(a: Inverse, vector: Array) -> Array:
    """Substitute row by row when no chunk decomposition was requested."""
    return _solve_triangle(a.operand, vector)


def _solve_triangle(triangle, vector):
    (reverse,) = _directions(triangle)
    dtype = working_dtype(triangle.dtype, canonical_dtype(vector))
    values = _cast(_diagonal(triangle), dtype)
    rhs = _cast(vector, dtype)
    rhs = k.flip(rhs) if reverse else rhs
    pivots = k.flip(values) if reverse else values
    generators = _ordered(triangle._sides()[0], reverse, dtype)
    if len(vector.shape) == 1:
        rhs = rhs[:, None]
    block = triangle.chunk_size or 1
    if 1 < block < triangle.shape[0] and int(generators[0].shape[1]) and int(rhs.shape[1]):
        result = _checked_chunked(generators, rhs, block, pivots)
    else:
        result = _substitute(generators, rhs, pivots)
    if len(vector.shape) == 1:
        result = result[:, 0]
    return guard(k.flip(result) if reverse else result, check(_valid_pivots(pivots)))


@fact(
    hermitian,
    where=lambda a: a.upper_u is None and canonical_dtype(a.diagonal).kind != "c",
    proof="Structax.Semiseparable.hermitian_of_mirrored",
)
def mirrored_semiseparable_is_hermitian(a: Semiseparable) -> tuple[Operator, ...]:
    """A real diagonal and adjoint strict triangles give a Hermitian matrix."""
    return ()


def _congruence(a, state, *, diagonal):
    if a is None:
        return state
    if diagonal:
        return (a[:, None] * state) * k.conj(a)
    return k.matmul(k.matmul(a, state), k.conj(_transpose(a)))


@factorization(
    shapes.root,
    when=(hermitian, positive_definite),
    verifies=(positive_definite,),
    proof="Structax.Semiseparable.cholesky",
    reference=_CELERITE,
)
def cholesky_semiseparable(a: Semiseparable) -> Operator:
    """Compute L Lᴴ by carrying the rank-sized Gram matrix of the eliminated columns."""
    dtype = working_dtype(a.dtype)
    u, v, transitions = _ordered(a._lower(), False, dtype)
    diagonal = _cast(a.diagonal, dtype)
    n, rank = map(int, u.shape)
    state = k.zeros((rank, rank), dtype=dtype, like=u)

    def step(state, u, v, diagonal, *a):
        correction = k.matmul(state, k.conj(u))
        pivot = k.sqrt(k.real(diagonal) - k.real(k.matmul(u, correction)))
        column = (v - correction) / pivot
        transition = a[0] if a else None
        updated = _congruence(
            transition, state + k.outer(column, k.conj(column)), diagonal=_steps(transitions)
        )
        return updated, pivot, column

    if n:
        _, root, columns = _semiseparable_factor_scan(
            step, state, u, v, diagonal, *_outgoing_steps(transitions)
        )
    else:
        root, columns = k.real(diagonal), v
    real_diagonal = k.all(k.eq(k.imag(diagonal), 0))
    valid = k.logical_and(real_diagonal, k.all(k.logical_and(k.isfinite(root), k.gt(root, 0))))
    status = verify(positive_definite, a, valid)
    lower = SemiseparableTriangular(
        guard(root, status), u, guard(columns, status), transitions, chunk_size=a.chunk_size
    )
    return a.in_orientation(lower @ lower.H)


@reduction(
    Query,
    where=lambda q: (
        q.offset == 0 and isinstance(q.operator, (Semiseparable, SemiseparableTriangular))
    ),
    proof="Structax.Semiseparable.diagonal",
)
def diagonal_semiseparable(query: Diag) -> Array:
    """The main diagonal is stored directly."""
    return _cast(_diagonal(query.operator), query.operator.dtype)


@reduction(Trace, proof="Structax.Semiseparable.trace")
def trace_semiseparable(a: Semiseparable | SemiseparableTriangular) -> Array:
    """Sum the stored diagonal."""
    return k.sum(_cast(_diagonal(a), a.dtype))


@reduction(SLogDet, proof="Structax.Semiseparable.triangular_det")
def slogdet_semiseparable_triangular(a: SemiseparableTriangular) -> tuple[Array, Array]:
    """The determinant of a triangle is the product of its pivots."""
    return ask(slogdet(diag(_cast(_diagonal(a), working_dtype(a.dtype)))))


@reduction(LogAbsDet, proof="Structax.Semiseparable.triangular_det")
def logabsdet_semiseparable_triangular(a: SemiseparableTriangular) -> Array:
    """The log absolute determinant is the sum of the log absolute pivots."""
    return ask(logabsdet(diag(_cast(_diagonal(a), working_dtype(a.dtype)))))


@reduction(LogDet, when=hermitian, proof="Structax.Semiseparable.triangular_logdet")
def logdet_semiseparable_triangular(a: SemiseparableTriangular) -> Array:
    """A Hermitian triangle is diagonal, with log det given by its positive pivots."""
    pivots = _cast(_diagonal(a), working_dtype(a.dtype))
    values = k.real(pivots)
    valid = k.all((values > 0) & k.isfinite(values) & k.eq(k.imag(pivots), 0))
    return guard(k.sum(k.log(values)), verify(positive_definite, a, valid))


def _inverse_root(a):
    if not isinstance(a, Product) or len(a.factors) != 2:
        return False
    left, right = a.factors
    return (
        isinstance(left, Inverse)
        and isinstance(right, Inverse)
        and isinstance(right.operand, SemiseparableTriangular)
        and same(left.operand, right.operand.H)
    )


@reduction(
    Query,
    where=lambda q: q.offset == 0 and _inverse_root(q.operator),
    proof="Structax.Semiseparable.inverse_diagonal",
    reference=_CELERITE,
)
def diagonal_inv_semiseparable(query: Diag) -> Array:
    """Accumulate the squared norms of columns of L⁻¹ with a backward state Gramian."""
    factor = query.operator.factors[1].operand
    (reverse,) = _directions(factor)
    dtype = working_dtype(factor.dtype)
    u, v, transitions = _ordered(factor._sides()[0], reverse, dtype)
    n, rank = map(int, u.shape)
    pivots = _cast(_diagonal(factor), dtype)
    pivots = k.flip(pivots) if reverse else pivots
    gram = k.zeros((rank, rank), dtype=dtype, like=u)

    def step(gram, u, v, pivot, *a):
        image = k.matmul(gram, v)
        energy = k.real(k.matmul(k.conj(v), image))
        inverse_pivot = 1 / k.abs(pivot)
        value = ((1 + energy) * inverse_pivot) * inverse_pivot
        row = u / pivot
        cross = k.outer(image, row)
        rank_one = k.outer(k.conj(row), row)
        updated = gram - cross - k.conj(_transpose(cross)) + (1 + energy) * rank_one
        transition = a[0] if a else None
        return _congruence(transition, updated, diagonal=_steps(transitions)), value

    if n:
        # Propagate the tail Gramian backward by Aᴴ G A.
        steps = ()
        if transitions is not None:
            adjoint = k.conj(transitions if _steps(transitions) else _transpose(transitions))
            steps = _outgoing_steps(k.flip(adjoint))
        _, diagonal = _semiseparable_scan(step, gram, k.flip(u), k.flip(v), k.flip(pivots), *steps)
        if not reverse:
            diagonal = k.flip(diagonal)
    else:
        diagonal = k.real(pivots)
    valid = _valid_pivots(pivots) & k.all(k.isfinite(diagonal) & (diagonal >= 0))
    return guard(_cast(diagonal, query.result(frozenset())[1]), check(valid))


def _fusion_choices(a):
    for i, term in enumerate(a.terms):
        if isinstance(term, Semiseparable) and all(
            isinstance(t, (Diagonal, Banded)) for j, t in enumerate(a.terms) if j != i
        ):
            yield ("semiseparable term", term), i


def _band_values(a):
    if isinstance(a, Diagonal):
        yield 0, _oriented_entries(a, a.values)
    else:
        for offset, values in zip(a.offsets, a.bands, strict=True):
            yield -offset if _transposed(a) else offset, _oriented_entries(a, values)


def _band_generators(bands, n, dtype, like):
    """Color positions modulo width + 1 and expire the previous value of that color."""
    if not bands:
        return None
    rank = max(bands) + 1
    unit = k.one_hot(k.arange(like, n=rank), n=rank, dtype=dtype)
    repeat = (n + rank - 1) // rank
    colors = k.reshape(
        k.broadcast_to(unit, shape=(repeat, rank, rank)), shape=(repeat * rank, rank)
    )[:n]
    u = sum(
        k.pad(values[:, None] * colors[: n - offset], before=offset)
        for offset, values in bands.items()
    )
    return u, colors, 1 - colors[1:]


def _augment(base, bands, n, dtype):
    if not bands:
        return base
    u, v, t = base
    fused_u = k.concatenate((u, bands[0]), axis=1)
    fused_v = k.concatenate((v, bands[1]), axis=1)
    if t is None:
        t = k.ones((max(n - 1, 0), u.shape[1]), dtype=dtype, like=u)
    if _steps(t):
        transition = k.concatenate((t, bands[2]), axis=1)
    else:
        rank, extra = t.shape[1], bands[2].shape[1]
        unit = k.one_hot(k.arange(u, n=extra), n=extra, dtype=dtype)
        band_transition = bands[2][:, :, None] * unit
        left = k.pad(k.moveaxis(t, source=-1, destination=0), after=extra)
        right = k.pad(k.moveaxis(band_transition, source=-1, destination=0), before=rank)
        transition = k.moveaxis(k.concatenate((left, right), axis=2), source=0, destination=-1)
    return fused_u, fused_v, transition


@rewrite(choices=_fusion_choices, proof="Structax.Semiseparable.add_banded")
def fuse_semiseparable_bands(a: Sum, *, choice: int):
    """Add bands to the diagonal and independent generator states for the two sides."""
    base = a.terms[choice]
    n = int(base.shape[0])
    dtype = a.dtype
    weight = a.weights[choice]
    main = _cast(_diagonal(base), dtype) * weight
    bands = {}
    for i, (w, term) in enumerate(zip(a.weights, a.terms, strict=True)):
        if i == choice:
            continue
        for offset, values in _band_values(term):
            weighted = _cast(values, dtype) * w
            if offset:
                bands[offset] = bands[offset] + weighted if offset in bands else weighted
            else:
                main = main + weighted

    # The upper side is encoded in reverse traversal order by the same construction.
    sides = base._sides()[::-1] if _transposed(base) else base._sides()
    fused = []
    for reverse, (u, v, t) in enumerate(sides):
        u, v, t = (_cast(x, dtype) for x in (u, v, t))
        selected = {
            abs(d): k.flip(entries) if reverse else entries
            for d, entries in bands.items()
            if (d > 0) == bool(reverse)
        }
        extra = _band_generators(selected, n, dtype, main)
        if reverse and extra is not None:
            extra = tuple(k.flip(x) for x in extra)
        fused.append(_augment((u * weight, v, t), extra, n, dtype))
    yield Semiseparable(
        main, *fused[0], *fused[1], chunk_size=base.chunk_size, properties=properties_of(a)
    )


@rewrite(
    where=lambda a: int(a.shape[0]) == 0,
    proof="Structax.Semiseparable.empty_eq_identity",
)
def empty_semiseparable(a: Semiseparable | SemiseparableTriangular):
    """The unique linear map on the zero-dimensional space is the identity."""
    yield identity(0, a.dtype)


def _semiseparable_shift(a):
    return sum(isinstance(t, Semiseparable) for t in a.terms) == 1 and all(
        isinstance(t, (Semiseparable, Diagonal, Identity)) for t in a.terms
    )


@factorization(
    shapes.leaf, where=_semiseparable_shift, proof="Structax.Semiseparable.absorb_diagonal"
)
def sum_semiseparable_diagonal(a: Sum) -> Operator:
    """A diagonal shift changes only the diagonal of a semiseparable matrix."""
    base = next(t for t in a.terms if isinstance(t, Semiseparable))
    weight = a.weights[a.terms.index(base)]
    main = _cast(_diagonal(base), a.dtype) * weight
    for w, term in zip(a.weights, a.terms, strict=True):
        if term is base:
            continue
        values = (
            k.ones((a.shape[0],), dtype=a.dtype, like=base.diagonal)
            if isinstance(term, Identity)
            else term.oriented(term.values)
        )
        main = main + w * _cast(values, a.dtype)
    sides = base._sides()[::-1] if _transposed(base) else base._sides()
    sides = tuple(
        (weight * _cast(u, a.dtype), _cast(v, a.dtype), None if t is None else _cast(t, a.dtype))
        for u, v, t in sides
    )
    return Semiseparable(
        main, *sides[0], *sides[1], chunk_size=base.chunk_size, properties=properties_of(a)
    )


@factorization(
    (shapes.solvable, shapes.root, shapes.congruence),
    where=_semiseparable_shift,
    forms=lambda a, *, shape: (shapes.Request(shapes.Request(a, shapes.leaf), shape),),
    proof="Structax.Structured.through_combined_leaf",
)
def shifted_semiseparable_form(a: Sum, forms: Any) -> Operator:
    """A semiseparable matrix with its diagonal shift absorbed retains its exact forms."""
    return forms[0]


def _shifted_semiseparable_request(a):
    subject = a.operand if isinstance(a, Inverse) else a
    if isinstance(subject, Sum) and _semiseparable_shift(subject):
        return (shapes.Request(subject, shapes.leaf),)
    return ()


@reduction(
    Query,
    forms=_shifted_semiseparable_request,
    where=lambda q: bool(_shifted_semiseparable_request(q.operator)),
    proof="Structax.Closure.through_a_form",
)
def through_shifted_semiseparable(query: Query, forms: Any) -> Any:
    """Evaluate a query on a semiseparable matrix with the shift absorbed."""
    form = inv(forms[0]) if isinstance(query.operator, Inverse) else forms[0]
    return ask(replace(query, operator=form))


rules = (
    through_shifted_semiseparable,
    sum_semiseparable_diagonal,
    shifted_semiseparable_form,
    mirrored_semiseparable_is_hermitian,
    apply_semiseparable_diagonal,
    solve_semiseparable_triangular,
    substitute_semiseparable_triangular,
    cholesky_semiseparable,
    diagonal_semiseparable,
    trace_semiseparable,
    slogdet_semiseparable_triangular,
    logabsdet_semiseparable_triangular,
    logdet_semiseparable_triangular,
    diagonal_inv_semiseparable,
    fuse_semiseparable_bands,
    empty_semiseparable,
)

register_kinds()
_register_scans()
