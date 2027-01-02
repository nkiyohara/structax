"""A fixed set of observation slots and a Woodbury solve on their row space."""

from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Integral
from typing import Any

import numpy as np

from .. import kernels as k
from .._domain import eye_like, pd_status, stop_gradient
from ..api import results
from ..backends import array_dtype, backend_of, canonical_dtype, native_backend_of, register_kinds
from ..fields import PyTreeNode, array_leaves
from ..kernels.safe_math import Gate
from ..operators import Dense, Diagonal, Operator, guard_operator, low_rank
from ..operators.helpers import checked_index_data
from ..properties import assume, positive_definite
from ..queries import apply, working_precision
from ..result import Status
from ._common import _adjoint, _columns, _connect, _restore_batch, _result, _shift_columns, _worst
from ._online_noise import (
    DiagonalWhitener,
    _cast,
    _exact_nonzero,
    _exponent,
    _floor_exp,
    _is_subnormal,
    _normal,
    _rows,
    _scaled,
    is_correlated,
    prepare_whitener,
)
from ._online_rows import describe_local, prepare_dense_rows
from ._online_update import Buffer, Slot, Storage

_ABSENT = -(1 << 20)
"""An exponent below that of any number, for entries that are zero."""


@dataclass(frozen=True, eq=False)
class Window(PyTreeNode):
    """Prior moments and scaled observations in slot order.

    Rows from a correlated update retain their noise covariance after row
    scaling. The covariance correction uses matched Cholesky factors for
    positive weights and a residual update for zero precision derivatives.

    Slot k observes `2^exponent[k] * design[k]` with target
    `2^exponent[k] * targets[k]` at precision `weight[k]`. Dividing a row by its
    noise deviation can leave the range of the dtype, so the power of two stays
    apart. The row and the target are the bits that the caller passed. Read them
    through `_scaled`, since the processor may take a subnormal entry for zero. `residual`
    holds `D C_post` for the rows D of `_standardize`.

    Slots that were observed together under correlated noise share a positive
    `group`. Their correlation can have a derivative even where it is zero.
    """

    covariance: Operator
    location: Any
    spread: Any
    design: Any
    targets: Any
    weight: Any
    exponent: Any
    group: Any
    correlation: Any
    active: Any
    root: Any
    residual: Any
    reference_mean: Any
    variance: Any


register_kinds(Window)


def _storage(size: int, shape: tuple[int, ...], mix: tuple[int, ...] | None = None) -> Storage:
    """Budget the carry and rebuild together, including the K-column prior action.

    `mix` is the shape of a dense factor in front of a selection. Repeated
    selections can make it wider than the rows that it expands to.
    """
    n = shape[0]
    mixed = () if mix is None else (Slot({"mix": Buffer(mix, formed=True)}),)
    return Storage(
        (
            Slot({"rows": Buffer((size, n))}, copies=8),
            Slot({"targets": Buffer((size, *shape[1:]))}, copies=3),
            Slot({"weight": Buffer((size,))}, copies=2),
            Slot({"exponent": Buffer((size,))}, copies=2),
            Slot({"group": Buffer((size,))}, copies=2),
            Slot({"capacitance": Buffer((size, size), formed=True)}, copies=6),
            Slot({"mean": Buffer(shape)}, copies=3),
            Slot({"variance": Buffer((n,))}, copies=2),
            Slot({"status": Buffer(())}),
            *mixed,
        ),
        hint="reduce max_observations= or increase Limits",
    )


def initialize(cls, prior, size):
    parameter = prior._parameter_result().value
    shape = tuple(parameter.shape)
    storage = _storage(size, shape)
    storage.require(prior.limits, (prior.operator, parameter), shape[0])
    model, code = prior._checked_prior()
    mean = model.mean.results()
    variance = model.variance.results()
    gate = Gate.start(_worst(mean.status)).merge(_worst(variance.status))
    if code is not None:
        gate = gate.merge(code)
    dtype = working_precision(model.operator, parameter)
    location = gate.sanitize(k.astype(mean.value, dtype=dtype))
    spread = gate.sanitize(_cast(variance.value, k.real(location)))
    design = k.zeros((size, shape[0]), dtype=dtype, like=location)
    window = Window(
        model.covariance,
        location,
        spread,
        design,
        k.zeros((size, *shape[1:]), dtype=dtype, like=location),
        k.zeros((size,), dtype=spread.dtype, like=location),
        k.zeros((size,), dtype=np.int32, like=location),
        k.zeros((size,), dtype=np.int32, like=location),
        eye_like(size, location),
        k.zeros((size,), dtype=np.bool_, like=location),
        design,
        design,
        location,
        spread,
    )
    return cls(
        window,
        location,
        gate.status,
        "window",
        type(prior),
        prior.limits,
        prior.errors,
        prior.event_axis,
        prior.verify_residuals,
        prior._rules,
    )


def _matrix(values):
    """View one channel as a matrix with one column."""
    return values[:, None] if values.ndim == 1 else values


def _restore_mix(local, mix, design, used, gate):
    """Put back subnormal entries of a mix that the sum over its selection flushed.

    An entry that no other one is added to keeps its bits. A sum can only be resolved
    if the normal entries in it hide the subnormal ones, or if the row is not `used`.
    """
    n = design.shape[1]
    indices, _ = checked_index_data(local.selection.indices, n)
    size = indices.shape[0]
    count = k.scatter_add(k.ones((size,), like=indices, dtype=np.int32), indices, n=n)
    last = k.scatter_add(k.astype(k.arange(indices, n=size), dtype=np.int32), indices, n=n)
    single = count == 1
    source = k.transpose(k.gather(k.transpose(mix), k.where(single, last, 0)))
    faint = _is_subnormal(source) & single[None, :]
    info = np.finfo(canonical_dtype(k.real(design)))
    subnormal = k.astype(_is_subnormal(mix), dtype=info.dtype)
    touched = k.transpose(k.scatter_add(k.transpose(subnormal), indices, n=n)) > 0
    hidden = k.component_abs(stop_gradient(design)) >= float(info.tiny / info.eps**2)
    gate = gate.require(k.all(~touched | single[None, :] | hidden | ~used[:, None]))
    return k.where(faint & gate.ok, source, design), gate


def _block(state, observation, y, noise, noise_precision, gate, hold):
    """Scale each row separately so any principal submatrix still represents its slots."""
    m = observation.shape[0]
    like = state._rhs
    # Validate diagonal variances as strictly positive entries. Inverting the
    # variance before taking its square root can overflow the reciprocal VJP
    # even with a zero seed from recover.
    variance = noise is not None and not is_correlated(noise)
    whitener, gate = prepare_whitener(
        m,
        like,
        None if variance else noise,
        noise if variance else noise_precision,
        state._entries,
        gate.status,
        strict=variance,
    )
    eye = eye_like(m, like)
    correlation = eye
    if not isinstance(whitener, DiagonalWhitener):
        # Whitening mixes observations. Recover a covariance root and retain
        # its normalized Gram matrix so deletion marginalizes the original noise.
        root, gate = gate.check_finite(whitener.root, fallback=eye)
        inverse = k.solve_triangular(root, eye, lower=noise is not None)
        inverse, gate = gate.check_finite(inverse, fallback=eye)
        peak = k.max(k.component_abs(stop_gradient(inverse)), axis=1)
        peak, gate = gate.check(peak, k.all(peak > 0), fallback=1)
        exponent = -_floor_exp(peak)
        unit = k.ldexp(inverse, exponent[:, None])
        correlation = unit @ _adjoint(unit)
        whitener = DiagonalWhitener(k.ones((m,), dtype=peak.dtype, like=like))
    else:
        exponent = None

    local = describe_local(observation, like.shape[0])
    mixes = []

    def held(name, value):
        value = hold(name, value)
        if name == "mix":
            mixes.append(value)
        return value

    rows = prepare_dense_rows(
        observation,
        local,
        y,
        like,
        whitener,
        state._entries,
        gate,
        held,
    )
    design, gate = rows.design, rows.gate
    if local is not None and local.columns is not None:
        design, gate = _restore_mix(local, mixes[0], design, _exact_nonzero(rows.weight), gate)
    tiny = float(np.finfo(array_dtype(rows.weight)).tiny)
    weight = rows.weight
    # Only a power of two leaves the weight, which then lies in [1, 4], or
    # below one for a subnormal precision. The rows keep
    # their entries, which the mantissa could push out of range.
    if variance:
        # The reciprocal VJP squares the inverse scale. Mask subnormal
        # variances first, even when recover will send a zero cotangent.
        safe, gate = gate.check(weight, k.all(weight >= tiny), fallback=1)
        half = _floor_exp(safe) // 2
        exponent = -k.where(stop_gradient(k.ldexp(safe, -2 * half)) > 1, half + 1, half)
        weight = 1 / k.ldexp(safe, 2 * exponent)
    elif exponent is None:
        # Scaling a subnormal precision all the way to one would overflow its derivative.
        # It stays below one, where `_balance` leaves it linear, just like zero.
        half = k.maximum(_exponent(weight) // 2, np.finfo(array_dtype(weight)).minexp // 2)
        exponent = k.where(_exact_nonzero(weight), half, 0)
        weight = _scaled(weight, -2 * exponent)
        # A comparison can take a negative subnormal number for zero.
        gate = gate.require(k.all(weight >= 0), failure=Status.VIOLATED)
    weight, gate = gate.check_finite(weight, fallback=1)
    return (
        design,
        rows.observed,
        weight,
        k.astype(exponent, dtype=np.int32),
        correlation,
        gate,
    )


def condition(state, observation, y, noise, noise_precision):
    window = state._factor
    m, n = observation.shape
    if m < 1:
        raise ValueError("a window update requires at least one observation")
    size = window.active.shape[0]
    gate = Gate.start(state.status)
    sources = (state._rhs, observation, y, noise, noise_precision)
    if m > size:
        metric = noise if noise is not None else noise_precision
        if isinstance(metric, Operator):
            if metric.shape != (m, m):
                raise ValueError("noise shape must match observation rows")
        elif getattr(metric, "shape", ()) not in ((), (m,)):
            raise ValueError("noise must be scalar, diagonal or a square operator")
        rejected = replace(state, status=gate.merge(int(Status.VIOLATED)).status)
        return _commit(rejected, *sources)
    local = describe_local(observation, n)
    mix = local.mix.shape if local is not None and isinstance(local.mix, Dense) else None
    storage = _storage(size, tuple(state._rhs.shape), mix)
    storage.require(state.limits, window, n)
    free = ~window.active
    rank = k.prefix_sum(k.astype(free, dtype=np.int32))
    gate = gate.require(rank[-1] >= m, failure=Status.VIOLATED)
    design, targets, weight, exponent, correlation, gate = _block(
        state,
        observation,
        y,
        noise,
        noise_precision,
        gate,
        lambda name, value: storage.hold(name, value) if name == "mix" else value,
    )
    # A partial permutation inserts the block into the lowest free slots.
    insert = free & (rank <= m) & gate.ok
    source = k.where(insert, rank - 1, 0)
    mapping = insert[:, None] & (source[:, None] == k.arange(free, n=m)[None, :])
    scatter = k.astype(mapping, dtype=design.dtype)
    block = scatter @ correlation @ _adjoint(scatter)
    group = 0
    if is_correlated(noise if noise is not None else noise_precision):
        # A free slot leaves at least one of the labels 1, ..., size without a group.
        labels = k.arange(free, n=size) + 1
        taken = ~k.all(window.group[:, None] != labels[None, :], axis=0)
        group = k.max(k.where(taken, 0, labels))

    def placed(new, old):
        # Indexing copies subnormal entries, which a product may flush.
        new = k.gather(new, source)
        return k.where(insert[:, None] if new.ndim == 2 else insert, new, old)

    candidate = replace(
        window,
        design=placed(design, window.design),
        targets=placed(targets, window.targets),
        weight=placed(weight, window.weight),
        exponent=placed(exponent, window.exponent),
        group=k.astype(k.where(insert, group, window.group), dtype=np.int32),
        correlation=k.where(insert[:, None] & insert[None, :], block, window.correlation),
        active=window.active | insert,
    )
    return _commit(_rebuild(state, candidate, gate, storage), *sources)


def remove(state, index):
    window = state._factor
    active = window.active
    size = active.shape[0]
    gate = Gate.start(state.status)
    storage = _storage(size, tuple(state._rhs.shape))
    storage.require(state.limits, window, state._rhs.shape[0])
    if isinstance(index, Integral):
        index = (index,)
    if isinstance(index, (tuple, list)):
        if not index or any(isinstance(i, bool) or not isinstance(i, Integral) for i in index):
            raise ValueError("provide a nonempty sequence of integer slots")
        indices = k.constant(
            active, value=tuple(int(i) if 0 <= int(i) < size else -1 for i in index), dtype=np.int32
        )
    else:
        if getattr(index, "ndim", -1) not in (0, 1) or array_dtype(index).kind not in "iu":
            raise ValueError("provide an integer slot or vector of slots")
        indices = index[None] if index.ndim == 0 else index
    count = indices.shape[0]
    if not count:
        raise ValueError("provide at least one slot")
    if count > size:
        return _commit(replace(state, status=gate.merge(int(Status.VIOLATED)).status), state._rhs)
    indices, code = checked_index_data(indices, size)
    matches = indices[:, None] == k.arange(active, n=size)[None, :]
    drop = ~k.all(~matches, axis=0)
    valid = k.sum(k.astype(drop & active, dtype=np.int32)) == count
    gate = gate.merge(code).require(valid, failure=Status.VIOLATED)
    keep = ~(drop & gate.ok)
    candidate = replace(
        window,
        design=k.where(keep[:, None], window.design, 0),
        targets=k.where(_rows(keep, window.targets), window.targets, 0),
        weight=k.where(keep, window.weight, 0),
        exponent=k.where(keep, window.exponent, 0),
        group=k.where(keep, window.group, 0),
        correlation=k.where(
            keep[:, None] & keep[None, :], window.correlation, eye_like(size, window.design)
        ),
        active=active & keep,
    )
    return _commit(_rebuild(state, candidate, gate, storage), state._rhs)


def _extent(exponent, present, axis=None):
    """The largest and smallest exponent of the present entries, over an axis or all."""
    shown = k.where(present, exponent, _ABSENT)
    negated = k.where(present, -exponent, _ABSENT)
    if axis is None:
        return k.max(shown), -k.max(negated)
    return k.max(shown, axis=axis), -k.max(negated, axis=axis)


def _fit(high, low, info, bound):
    """The power of two to divide by so that magnitudes fit, or zero if they do.

    The result is at most `2^bound` and at least `2^-bound` in its largest entry.
    Within that, the smallest entry and its digits become normal where there is room.
    """
    down = k.maximum(high - bound, 0)
    short = k.maximum(k.maximum(info.minexp + 2 * info.nmant - low, -bound - high), 0)
    room = k.maximum(bound - high, 0)
    up = -k.maximum(-short, -room)
    return k.where(high > _ABSENT // 2, down - up, 0)


def _balance(window):
    """Split each weight into `side^2 * change`, where `side` is a constant in [1, 2].

    Rows that carry `side` have a weight of one, up to its derivative, which makes the
    system Hermitian. A weight below one is zero or came from a subnormal precision.
    It is its own `change`, since dividing by it could overflow the derivative.
    """
    fixed = stop_gradient(window.weight)
    normal = fixed >= 1
    fixed = k.where(normal, fixed, 1)
    # For a variance, this rounds like dividing the row by the noise deviation.
    return 1 / k.sqrt(1 / fixed), k.where(normal, window.weight / fixed, window.weight)


def _standardize(window, side):
    """Write `side[k]` times row k as `2^(shift[k] + exponent[k]) * rows[k]`.

    Entry j of a row acts on the mean through the deviation `2^deviation[j]` of
    its coordinate. Shift a row only if its standardized entries are extreme.
    Then neither `C rowsᴴ` nor `rows C rowsᴴ` leaves the range of the dtype.
    """
    info = np.finfo(array_dtype(window.spread))
    deviation = _floor_exp(window.spread) // 2
    present = _exact_nonzero(window.design)
    entry = _exponent(window.design)
    high, _ = _extent(entry + deviation, present, axis=1)
    # The prior multiplies an entry by the square of its deviation.
    smallest = entry - k.maximum(-2 * deviation, 0)
    _, low = _extent(smallest, present, axis=1)
    shift = _fit(high, low, info, info.maxexp // 4)
    return side[:, None] * _scaled(window.design, -shift[:, None]), deviation, shift


@dataclass(frozen=True)
class _Whitened:
    """The factor that decorrelates the slots, with a power of two for each slot.

    With L Lᴴ the noise correlation, the whitened slots are
    `2^scale * mixing @ rows`. A slot takes the largest scale of those that
    it mixes, so `mixing` has no entry above those of L⁻¹. `joined` also holds
    the entries of L⁻¹ that are zero but can have a derivative.
    """

    inverse: Any
    linked: Any
    joined: Any
    source: Any
    scale: Any

    @property
    def mixing(self):
        return k.ldexp(
            self.inverse, k.where(self.joined, self.source[None, :] - self.scale[:, None], 0)
        )


def _whiten(window, source, gate):
    eye = eye_like(window.active.shape[0], window.design)
    gate = gate.merge(pd_status(window.correlation))
    lower = k.cholesky(gate.sanitize(window.correlation, fallback=eye))
    inverse, gate = gate.check_finite(k.solve_triangular(lower, eye, lower=True), fallback=eye)
    linked = _exact_nonzero(inverse)
    slots = k.arange(window.active, n=window.active.shape[0])
    together = (window.group[:, None] == window.group[None, :]) & (window.group[:, None] > 0)
    joined = (together & (slots[:, None] > slots[None, :])) | (slots[:, None] == slots[None, :])
    # An entry of L⁻¹ or of a row can be zero and still have a derivative. So each column
    # moves by its own power of two in all of them, and only the choice of `scale` may
    # depend on which entries are zero. The last bound keeps every power in range.
    live = ~k.all(~_exact_nonzero(window.design), axis=1)
    joint = k.max(k.where(linked & live[None, :], source[None, :], _ABSENT), axis=1)
    scale = k.where(joint == _ABSENT, source, joint)
    bound = np.finfo(array_dtype(window.spread)).maxexp // 4
    scale = k.maximum(scale, k.max(k.where(joined, source[None, :], _ABSENT), axis=1) - bound)
    return _Whitened(inverse, linked, joined, source, scale), gate


@dataclass(frozen=True)
class _Innovation:
    """`side * (targets - design @ mean)` of the whitened slots.

    Slot k holds its values in units of `2^own[k]`, and `unit` suits all of
    those with a weight. `lost` bounds the exponent of what underflow took from
    each of these, and is hugely negative if nothing was.
    """

    values: Any
    own: Any
    unit: Any
    lost: Any

    def weighted(self, weight):
        """The weighted values in units of `2^unit`."""
        return k.ldexp(weight[:, None] * self.values, (self.own - self.unit)[:, None])


def _innovate(window, side, basis, deviation, shift, whitened, gate):
    """Combine targets and predictions at one scale per slot, so neither vanishes alone.

    Whitening comes last. It can hide a faint row behind one that it is mixed with.
    """
    info = np.finfo(array_dtype(window.spread))
    wide = 3 * info.maxexp // 4
    location, targets = _matrix(window.location), _matrix(window.targets)

    mean_exp = _exponent(location) - deviation[:, None]
    high, low = _extent(mean_exp, _exact_nonzero(location))
    center = _fit(high, low, info, info.maxexp // 4)
    unit_mean = _scaled(location, -deviation[:, None] - center)
    rows = k.ldexp(basis, deviation[None, :])
    predicted, gate = gate.check_finite(rows @ unit_mean)
    lift = shift + window.exponent + center

    # Exponents of the two parts of each slot, before choosing its unit.
    present = _exact_nonzero(targets)
    target_exp = _exponent(targets) + window.exponent[:, None]
    predicted_exp = _floor_exp(predicted) + lift[:, None]
    target_high, target_low = _extent(target_exp, present, axis=1)
    high, low = _extent(predicted_exp, _normal(predicted), axis=1)
    high, low = k.maximum(high, target_high), -k.maximum(-low, -target_low)
    # A slot with zero weight keeps its own unit, which only its derivative sees.
    # It has independent noise, so the slots that whitening mixes share one unit.
    used = _exact_nonzero(window.weight)
    unit = _fit(_extent(high, used)[0], _extent(low, used)[1], info, wide)
    own = k.where(used, unit, _fit(high, low, info, wide))
    values = side[:, None] * _scaled(targets, (window.exponent - own)[:, None]) - k.ldexp(
        predicted, (lift - own)[:, None]
    )
    values, gate = gate.check_finite(values)
    values, gate = gate.check_finite(whitened.inverse @ values)

    # Underflow of a target, of a prediction, or of a term inside a prediction.
    target_lost = present & (target_exp - own[:, None] < info.minexp)
    target_lost = k.max(k.where(target_lost, target_exp, _ABSENT), axis=1)
    predicted_lost = _normal(predicted) & (predicted_exp - own[:, None] < info.minexp)
    predicted_lost = k.max(k.where(predicted_lost, predicted_exp, _ABSENT), axis=1)
    largest, smallest = _extent(mean_exp - center, _exact_nonzero(location), axis=1)
    entry = _exponent(window.design) - shift[:, None]
    relative = entry + deviation[None, :]
    # The entry itself, its standardized value and its products must all be normal.
    lowest = k.maximum(k.maximum(-entry, -relative), -relative - smallest[None, :])
    flushed = _exact_nonzero(window.design) & (-lowest < info.minexp)
    term_lost = k.max(k.where(flushed, relative + largest[None, :] + 1, _ABSENT), axis=1) + lift
    lost = k.maximum(target_lost, k.maximum(predicted_lost, term_lost))
    lost = k.where(used, lost, _ABSENT)
    lost = k.max(k.where(whitened.linked, lost[None, :], _ABSENT), axis=1)
    return _Innovation(values, own, unit, lost), gate


@dataclass(frozen=True)
class _System:
    """The whitened rows, their action under the prior and the capacitance they span.

    Row k of the whitened design, in units of the prior deviations `2^deviation`, is
    `2^scale[k] * rows[k]`. `action` holds the rows times the prior covariance in the
    units of the state, and `projection` the same in units of the deviations. `gram` and
    `scaled`, the Gram matrix and the projection, already carry `scale`. `gram_exp` holds
    the exponents of `gram` from before that scaling could flush them.
    """

    weight: Any
    deviation: Any
    shift: Any
    whitened: _Whitened
    innovation: _Innovation
    rows: Any
    action: Any
    projection: Any
    gram: Any
    gram_exp: Any
    scaled: Any

    @property
    def scale(self):
        return self.whitened.scale

    @property
    def fixed(self):
        """The weight without its derivative."""
        return stop_gradient(self.weight)

    @property
    def occupied(self):
        """Slots whose row has an entry. The others only carry derivatives."""
        return ~k.all(~_exact_nonzero(self.rows), axis=1)


def _assemble(state, window, gate):
    """Apply the prior covariance to the whitened rows and form their Gram matrix."""
    eye = eye_like(window.active.shape[0], window.design)
    side, weight = _balance(window)
    basis, deviation, shift = _standardize(window, side)
    whitened, gate = _whiten(window, shift + window.exponent, gate)
    scale = whitened.scale
    innovation, gate = _innovate(window, side, basis, deviation, shift, whitened, gate)
    mixing, gate = gate.check_finite(whitened.mixing, fallback=eye)
    basis, gate = gate.check_finite(mixing @ basis)
    rows, gate = gate.check_finite(k.ldexp(basis, deviation[None, :]))
    applied = results(
        apply(window.covariance, _adjoint(basis)),
        limits=state.limits,
        rules=state._rules,
        verify_residuals=state.verify_residuals,
    )
    action, gate = gate.merge(_worst(applied.status)).check_finite(_adjoint(applied.value))
    projection, gate = gate.check_finite(k.ldexp(action, -deviation[None, :]))
    gram, gate = gate.check_finite(rows @ _adjoint(projection))
    both = scale[:, None] + scale[None, :]
    gram_exp = k.where(_normal(gram), _floor_exp(gram), _ABSENT) + both
    gram, gate = gate.check_finite(k.ldexp(gram, both))
    scaled, gate = gate.check_finite(k.ldexp(projection, scale[:, None]))
    system = _System(
        weight,
        deviation,
        shift,
        whitened,
        innovation,
        rows,
        action,
        projection,
        gram,
        gram_exp,
        scaled,
    )
    return system, gate


@dataclass(frozen=True)
class _Elimination:
    """Solves with `I + W G` for the Gram matrix G, balanced by powers of two.

    With E = diag(2^scale), G = E rows C rowsᴴ E and W = diag(weight), solve
    (I + W G) A = W E rows C. Keeping W on one side gives the finite derivative at zero
    precision. E on both sides keeps the pivots in order.

    Powers of two bring the pivots near one, so that elimination keeps the order
    of slots with very different precisions and small components stay accurate.
    """

    gram: Any
    pivot: Any
    empty: Any
    storage: Storage

    @classmethod
    def build(cls, system, storage):
        diagonal = k.real(k.diagonal(system.gram))
        pivot = k.maximum(_floor_exp(1 + stop_gradient(system.weight * diagonal)), 0)
        # A slot with little or no precision only has to stay out of the way. Its column can
        # dwarf the pivots of the others, and elimination would then start with its row.
        # Balance it like the root of its weight would, as far as its own size requires.
        fixed = system.fixed
        span = _floor_exp(diagonal) // 2 + 1
        span = k.where(fixed > 0, -k.maximum(-span, _floor_exp(fixed) // 2), span)
        return cls(system.gram, pivot, k.where(fixed < 1, k.maximum(span, 0), 0), storage)

    def solve(self, gate, weight, *columns):
        """Solve for the joined columns, which already carry `weight`."""
        eye = eye_like(self.gram.shape[0], self.gram)
        half, empty = self.pivot // 2, self.empty
        matrix = self.storage.hold("capacitance", eye + weight[:, None] * self.gram)
        matrix = k.ldexp(matrix, (empty - half)[:, None] - (empty + half)[None, :])
        right = k.transpose(k.concatenate(tuple(k.transpose(part) for part in columns)))
        solution, solved = backend_of(self.gram).kernels["solve_checked"](
            gate.sanitize(matrix, fallback=eye),
            gate.sanitize(k.ldexp(right, (empty - half)[:, None])),
        )
        return gate.check(k.ldexp(solution, -(empty + half)[:, None]), solved)


@dataclass(frozen=True)
class _MeanPart:
    """The prior action of one group of slots, lifted to the unit that suits their duals."""

    group: Any
    unit: Any
    lifted: Any
    rest: Any


def _mean_parts(system, dual_exp, present, gate):
    """Choose the units in which each group of slots adds to the mean.

    Each slot adds `2^(scale + unit) * projectionᴴ dual`. Collect the powers in one unit,
    then move it onto the projection where it grows, so that the product underflows only
    if the mean does. A zero row adds nothing except its derivative, so its target must
    not choose the unit of the others.
    """
    info = np.finfo(canonical_dtype(k.real(system.action)))
    parts = []
    for group in (system.occupied, ~system.occupied):
        high, low = _extent(dual_exp, present & group[:, None])
        unit = _fit(high, low, info, 3 * info.maxexp // 4)
        growth = system.deviation + unit
        onto = -k.maximum(-k.maximum(growth, 0), -(info.maxexp // 2))
        lifted = k.ldexp(system.action, (onto - system.deviation)[None, :])
        lifted, gate = gate.check_finite(lifted)
        parts.append(_MeanPart(group, unit, lifted, (growth - onto)[:, None]))
    return parts, gate


def _posterior_mean(window, system, parts, dual):
    """Add the change that `dual` makes to the prior mean."""
    info = np.finfo(array_dtype(window.spread))
    prior = _matrix(window.location)
    highest = k.where(_exact_nonzero(prior), _exponent(prior), _ABSENT)
    changes = []
    for part in parts:
        values = k.where(part.group[:, None], dual, 0)
        values = k.ldexp(values, (system.scale + system.innovation.unit - part.unit)[:, None])
        change = _adjoint(part.lifted) @ values
        size = k.where(_normal(change), _floor_exp(change) + part.rest, _ABSENT)
        highest = k.maximum(highest, size)
        changes.append((change, part.rest))

    def total(up):
        mean = _scaled(prior, up)
        for change, rest in changes:
            mean = mean + k.ldexp(change, rest + up)
        return k.ldexp(mean, -up)

    # Terms that are subnormal can have a normal sum, so add those further up.
    # Derivatives can be large where the terms are tiny or zero, so never shift them.
    up = k.where(highest < info.minexp + 2 * info.nmant, 3 * info.nmant, 0)
    direct = total(0 * up)
    mean = stop_gradient(total(up)) + (direct - stop_gradient(direct))
    return mean[:, 0] if window.location.ndim == 1 else mean


def _covariance_root(system, root_weight, gate):
    """The root of the covariance correction, and what it leaves of `rows C`.

    Matched Cholesky factors preserve Hermiticity without an explicit inverse.
    """
    eye = eye_like(system.gram.shape[0], system.gram)
    symmetric = eye + root_weight[:, None] * system.gram * root_weight[None, :]
    gate = gate.require(pd_status(symmetric) == 0)
    lower = k.cholesky(gate.sanitize(symmetric, fallback=eye))
    root, gate = gate.check_finite(
        k.solve_triangular(lower, gate.sanitize(root_weight[:, None] * system.scaled), lower=True)
    )
    residual = system.projection - (system.rows @ _adjoint(root)) @ root
    residual, gate = gate.check_finite(residual)
    root, gate = gate.check_finite(k.ldexp(root, system.deviation[None, :]))
    residual, gate = gate.check_finite(k.ldexp(residual, system.deviation[None, :]))
    return root, residual, gate


def _posterior_variance(window, system, root_weight, gain, gate):
    """The marginal variances, required to keep half of their digits."""
    deviation = system.deviation
    reduction = k.sum(k.real(k.conj(system.scaled) * gain), axis=0)
    variance, gate = gate.check_finite(window.spread - k.ldexp(reduction, 2 * deviation))
    # Same half-precision resolution criterion as noisy batch conditioning.
    post = stop_gradient(variance)
    unit_deviation = k.sqrt(k.ldexp(k.where(post > 0, post, 0), -2 * deviation))
    measured = k.ldexp(
        stop_gradient(system.rows) * (root_weight[:, None] * unit_deviation[None, :]),
        system.scale[:, None],
    )
    limit = np.finfo(array_dtype(window.spread)).eps ** -0.5
    # Also bound the digits lost in prior minus correction. Compare without
    # dividing by a possibly zero or negative posterior variance.
    resolved = (post > 0) & (stop_gradient(window.spread) / limit <= post)
    gate = gate.require(k.all(resolved & (k.sum(k.abs(measured) ** 2, axis=0) <= limit)))
    return variance, gate


def _dual_losses(window, system, pivot, unit, dual_exp, present):
    """Bound the exponent of the error that underflow left in the dual of each slot.

    The parts are the innovation, entries out of reach of the common `unit`, and the
    effect of a slot on another one. Return the largest exponent of each dual, the bound
    on its own error, and the bound on errors inside the capacitance.
    """
    info = np.finfo(array_dtype(window.spread))
    innovation, scale, fixed = system.innovation, system.scale, system.fixed
    present = present & system.occupied[:, None]
    dual_high, dual_low = _extent(dual_exp, present, axis=1)
    flushed = present & (dual_exp - unit < info.minexp)
    lost = k.maximum(
        innovation.lost + scale - pivot, k.max(k.where(flushed, dual_exp, _ABSENT), axis=1)
    )
    # A small weight or a large pivot can take a small innovation out of range.
    error = stop_gradient(innovation.values)
    error_exp = _floor_exp(error) + (_floor_exp(fixed) + innovation.own - innovation.unit)[:, None]
    sunk = _normal(error) & (fixed > 0)[:, None] & (error_exp - pivot[:, None] < info.minexp)
    sunk = k.max(k.where(sunk, error_exp + 1, _ABSENT), axis=1)
    lost = k.maximum(lost, sunk + innovation.unit + scale - pivot)
    # Underflow in G, whose terms have a factor of at most `2^peak`, grows with E. A zero
    # that normal terms cancel to is exact, so look for terms that can underflow.
    gram_exp, both = system.gram_exp, scale[:, None] + scale[None, :]
    peak = k.maximum(_extent(_floor_exp(system.rows) + 1, _normal(system.rows), axis=1)[0], 0)
    gram_lost = k.maximum(k.maximum(peak[:, None], peak[None, :]) + 1 + both, 0) + info.minexp
    faint = (_risky_products(window, system) & (gram_exp < gram_lost + info.nmant)) | (
        (gram_exp > _ABSENT // 2) & (gram_exp < info.minexp)
    )
    coupled = k.max(k.where(faint, gram_lost + (dual_high - scale)[None, :], _ABSENT), axis=1)
    # A normal entry can still meet a dual so small that their product is lost.
    product = gram_exp + (dual_low - scale)[None, :] - innovation.unit
    drowned = (gram_exp > _ABSENT // 2) & (product < info.minexp)
    drowned = ~k.all(~(drowned & (dual_high > _ABSENT // 2)[None, :]), axis=1)
    lost = k.maximum(
        lost, k.where(drowned, info.minexp + 1 + innovation.unit + scale - pivot, _ABSENT)
    )
    # Nothing is lost from a dual that a zero weight makes zero.
    lost, coupled = (k.where(fixed > 0, bound, _ABSENT) for bound in (lost, coupled))
    return dual_high, lost, coupled + scale


def _risky_products(window, system):
    """Pairs of whitened slots with a term in `rows @ projectionᴴ` that can underflow.

    Both factors above half the range, with room for the digits that whitening can
    cancel, have a normal product.
    """
    info = np.finfo(array_dtype(window.spread))
    limit = info.minexp // 2 + info.nmant
    linked, scale = system.whitened.linked, system.whitened.scale
    spread = _floor_exp(window.spread)
    real = array_dtype(window.spread)
    present = _exact_nonzero(window.design)
    entry = _exponent(window.design) - system.shift[:, None]
    source = system.whitened.source
    drop = k.max(k.where(linked, scale[:, None] - source[None, :], _ABSENT), axis=0)
    entry = entry - drop[:, None]
    small = (entry + spread // 2 < limit) | (entry - k.maximum(-spread, 0) < info.minexp)

    def mixed(mask):
        return k.astype(linked, dtype=real) @ k.astype(mask, dtype=real)

    held, small = mixed(present), mixed(present & small)
    reached, faint = held, small
    if not isinstance(window.covariance, Diagonal):
        projection = system.projection
        normal = _normal(projection)
        reached = held + k.astype(normal, dtype=real)
        faint = small + k.astype(normal & (_floor_exp(projection) < limit), dtype=real)
    return (small @ k.transpose(reached)) + (held @ k.transpose(faint)) > 0


def _mean_resolved(window, system, dual_exp, lost, coupled, mean):
    """Whether underflow on the way to the mean has left its digits alone.

    Slot k adds `action[k]ᴴ dual[k]`, and `lost[k]` bounds the exponent of the
    error in `dual[k]`. Compare the exponent of each missing part with those of the
    mean and of the smallest normal number. `coupled` bounds products inside the
    capacitance. Products inside the action of a structured prior are out of sight,
    and an entry of zero may be exact, so compare those with the prior deviation too.
    """
    info = np.finfo(array_dtype(window.spread))
    whitened, action = system.whitened, stop_gradient(system.action)
    linked, source, scale = whitened.linked, whitened.source, whitened.scale
    spread = _floor_exp(window.spread)
    mean = _matrix(mean)
    smallest = -k.max(k.where(_exact_nonzero(mean), -_floor_exp(mean), -_ABSENT), axis=1)

    # Entries of a row that vanish while mixing or under the prior action.
    entry = _exponent(window.design) - system.shift[:, None]
    drop = k.max(k.where(linked, scale[:, None] - source[None, :], _ABSENT), axis=0)
    lowest = entry - drop[:, None] - k.maximum(-spread, 0)
    flushed = _exact_nonzero(window.design) & (lowest < info.minexp)
    carried = source + k.max(k.where(linked, (dual_exp - scale)[:, None], _ABSENT), axis=0)
    entry_lost = k.where(flushed, entry + spread + 1 + carried[:, None], _ABSENT)
    reach = k.where(_exact_nonzero(action), _floor_exp(action) + 1, _ABSENT)
    missing = k.max(k.maximum(entry_lost, reach + lost[:, None]), axis=0)
    resolved = (missing < info.minexp) | (missing < smallest - info.nmant)

    bits = int(window.design.shape[1]).bit_length()
    missing = k.max(reach + coupled[:, None], axis=0) + bits
    resolved = resolved & ((missing < info.minexp) | (missing < smallest - info.nmant))
    if not isinstance(window.covariance, Diagonal):
        small = reach < info.minexp + bits + info.nmant
        hidden = k.where(small, info.minexp + dual_exp[:, None], _ABSENT)
        missing = k.max(hidden, axis=0) + bits
        floor = k.maximum(smallest, spread // 2) - info.nmant
        resolved = resolved & ((missing < info.minexp) | (missing < floor))
    return k.all(resolved)


def _rebuild(state, window: Window, gate: Gate, storage: Storage):
    """Apply C only to K columns. Empty slots contribute identity pivots.

    Work with rows in units of the prior deviations, and with coordinates of the
    state in those units too. Powers of two keep both exact. Slot k then enters
    the capacitance through `2^scale[k]`, its size relative to the noise.
    """
    window = replace(
        window, design=gate.sanitize(window.design), targets=gate.sanitize(window.targets)
    )
    system, gate = _assemble(state, window, gate)
    elimination = _Elimination.build(system, storage)
    weight, fixed, innovation = system.weight, system.fixed, system.innovation

    # The reference solves with detached weights. Its mean and projected covariance
    # allow exact likelihood reweighting, even at zero precision.
    values, gate = gate.check_finite(innovation.weighted(weight))
    reference_values = gate.sanitize(innovation.weighted(fixed))
    solution, gate = elimination.solve(gate, weight, weight[:, None] * system.scaled, values)
    n = window.design.shape[1]
    gain, dual = solution[:, :n], solution[:, n:]
    reference_dual, gate = elimination.solve(gate, fixed, reference_values)

    dual_exp = _floor_exp(dual) + (system.scale + innovation.unit)[:, None]
    present = _normal(dual)
    parts, gate = _mean_parts(system, dual_exp, present, gate)
    location, gate = gate.check_finite(_posterior_mean(window, system, parts, dual))
    reference_mean, gate = gate.check_finite(_posterior_mean(window, system, parts, reference_dual))

    # Take the square root of the weight only after detaching, also at zero.
    root_weight = k.sqrt(fixed)
    root, residual, gate = _covariance_root(system, root_weight, gate)
    variance, gate = _posterior_variance(window, system, root_weight, gain, gate)
    dual_high, lost, coupled = _dual_losses(
        window, system, elimination.pivot, parts[0].unit, dual_exp, present
    )
    gate = gate.require(_mean_resolved(window, system, dual_high, lost, coupled, location))
    updated = replace(
        window,
        root=storage.hold("rows", root),
        residual=storage.hold("rows", residual),
        reference_mean=storage.hold("mean", reference_mean),
        variance=storage.hold("variance", variance),
    )
    return replace(
        state,
        _factor=updated,
        _rhs=storage.hold("mean", location),
        status=storage.hold("status", gate.status),
    )


def _commit(state, *sources):
    """Connect a failed state to the inputs that masking has cut it off from.

    The mean takes on a zero whose derivative is NaN in all of `sources`. It already
    varies with each of them. The covariance root does not, and making it vary would
    rule out second derivatives of the density. The mean before the update stands for
    the earlier state, whose failure or derivative it carries. A constant from another
    array library has no derivative, and the derivative boundary may not accept it.
    """
    ok = state.ok
    xp = native_backend_of(ok)
    native = native_backend_of(state._rhs)
    sources = tuple(a for a in array_leaves(sources) if native_backend_of(a) is native)
    zero = k.zeros((), dtype=state._rhs.dtype, like=state._rhs)

    def guarded():
        return _connect(zero, ok, *sources)

    # On success, the sources keep their ordinary derivatives, including higher orders.
    link = guarded() if xp.is_compiling() else xp.cond(ok, lambda: zero, guarded)
    return replace(state, _rhs=k.where(ok, state._rhs, state._rhs + link))


def checked(answer, state):
    """Keep the ordinary array derivative on success, including higher orders."""
    ok = answer.status == 0
    xp = native_backend_of(ok)

    def guarded():
        return _connect(answer.value, ok, state)

    value = guarded() if xp.is_compiling() else xp.cond(k.all(ok), lambda: answer.value, guarded)
    return replace(answer, value=value, _masked=True)


def _law(state, covariance, mean):
    return state._law.from_covariance(
        guard_operator(covariance, state.status),
        mean=mean,
        limits=state.limits,
        rules=state._rules,
        errors=state.errors,
        event_axis=state.event_axis,
        verify_residuals=state.verify_residuals,
    )


def _reweight(state):
    """A precision change dW about the Cholesky posterior, zero in value.

    Keeping dW linear gives the exact derivatives of the likelihood and
    covariance without differentiating sqrt(w) at zero. Only slots with
    independent noise have a weight to change, so no row needs whitening.
    Return dW, `dW D C_post` in units of the rows D, those rows, their scales and
    the system.
    """
    window = state._factor
    gate = Gate.start(state.status)
    window = replace(window, design=gate.sanitize(window.design))
    side, weight = _balance(window)
    basis, _, shift = _standardize(window, side)
    scale = shift + window.exponent
    change = gate.sanitize(weight - stop_gradient(weight))
    # The residual of a sharp row is small, so scale it before the change.
    weighted = change[:, None] * k.ldexp(window.residual, 2 * scale[:, None])
    eye = eye_like(change.shape[0], window.design)
    system = eye + weighted @ _adjoint(basis)
    return change, weighted, side, basis, scale, system


def _misfit(targets, side, exponent, predicted, scale):
    """`side * 2^exponent * targets - 2^scale * predicted`, and a power of two for each slot."""
    info = np.finfo(canonical_dtype(k.real(predicted)))
    high, low = _extent(_exponent(targets) + exponent[:, None], _exact_nonzero(targets), axis=1)
    other_high, other_low = _extent(
        _floor_exp(predicted) + scale[:, None], _normal(predicted), axis=1
    )
    high, low = k.maximum(high, other_high), -k.maximum(-low, -other_low)
    unit = _fit(high, low, info, info.maxexp // 4)
    values = side[:, None] * _scaled(targets, (exponent - unit)[:, None]) - k.ldexp(
        predicted, (scale - unit)[:, None]
    )
    return values, unit


def log_prob(state, x, event_axis):
    window = state._factor

    # Evaluate the matched-factor density at the reference precision. The
    # log likelihood ratio for dW is zero in value and carries its derivatives.
    covariance = window.covariance - low_rank(_adjoint(window.root))
    reference = _law(state, covariance, window.reference_mean)
    answer = reference.log_prob.results(x, event_axis=event_axis)
    change, _, side, basis, scale, system = _reweight(state)
    axis = state.event_axis if event_axis is None else event_axis
    columns, batch = _columns(x, window.location.shape[0], axis)
    dtype = working_precision(window.covariance, window.design, columns)
    predicted = k.astype(basis, dtype=dtype) @ k.astype(columns, dtype=dtype)
    targets = _shift_columns(window.targets, predicted, batch)
    residual, unit = _misfit(_matrix(targets), side, window.exponent, _matrix(predicted), scale)
    error = k.sum(
        k.ldexp(change[:, None] * k.real(k.conj(residual) * residual), 2 * unit[:, None]), axis=0
    )
    if predicted.ndim == 1:
        error = error[0]
    # The normalizer uses the two innovation vectors before and after
    # reweighting, since (I + H C_post Hᴴ dW) after = before.
    (before, first), (after, second) = (
        _misfit(_matrix(window.targets), side, window.exponent, _matrix(basis @ mean), scale)
        for mean in (window.reference_mean, state._rhs)
    )
    quadratic = k.sum(
        k.ldexp(change[:, None] * k.real(k.conj(before) * after), (first + second)[:, None]),
        axis=0,
    )
    if window.targets.ndim == 1:
        quadratic = quadratic[0]
    _, logdet = k.slogdet(system)
    if quadratic.ndim and len(batch) > 1:
        quadratic = k.reshape(quadratic, shape=(batch[0], *((1,) * (len(batch) - 1))))
    factor = 1 if array_dtype(predicted).kind == "c" else 0.5
    value = answer.value + factor * (logdet + quadratic - _restore_batch(error, batch))
    return checked(_result(value, answer), state)


def as_gaussian(state):
    window = state._factor
    _, weighted, _, _, _, system = _reweight(state)
    solve = backend_of(system).kernels["solve_checked"]
    gain, valid = solve(system, weighted)
    # The correction is zero in value, so the prior retains its PD promise.
    correction = low_rank(_adjoint(window.residual), _adjoint(gain))
    base = guard_operator(
        assume(window.covariance - correction, positive_definite),
        Gate.start(state.status).require(valid).status,
    )
    return _law(state, base - low_rank(_adjoint(window.root)), state.mean.results())
