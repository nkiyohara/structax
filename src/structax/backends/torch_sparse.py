"""PyTorch sparse recurrences, batched over the levels of their dependency graphs.

The kernels compute the recurrences of `backends.sparse` column by column in exact
arithmetic, but take all independent columns of one shape at once. Each column has a
dense front over its diagonal and later neighbors. Elimination adds a column's update
to the front of its parent, and selected inversion reads the inverse of the later
neighbors out of it.

Every index comes from a static schedule and never from a tensor, so a compiler can
record the loops. The packed tables become fresh constants in each recording. A
tensor saved while recording would belong to that graph and break the next one.
"""

from weakref import WeakKeyDictionary

import numpy as np
import torch

from .sparse_schedule import PROBES, elimination_levels, substitution_levels

_placed: WeakKeyDictionary = WeakKeyDictionary()


def _tables(schedule, like):
    """The packed tables on the device of `like`, kept between eager calls."""
    tables = schedule.tables
    if torch.compiler.is_compiling():
        return type(tables)(*(torch.tensor(v, device=like.device) for v in tables))
    if like.device.type == "cpu":
        return type(tables)(*map(torch.from_numpy, tables))
    devices = _placed.setdefault(schedule, {})
    if like.device not in devices:
        devices[like.device] = type(tables)(*(torch.tensor(v, device=like.device) for v in tables))
    return devices[like.device]


def _can_mutate(*arrays):
    """Compilers, functional transforms and autograd need a new value for every update."""
    return not (
        torch.compiler.is_compiling()
        or torch._C._are_functorch_transforms_active()
        or torch.is_grad_enabled()
        and any(x.requires_grad for x in arrays)
    )


def _tolerance(values):
    return 8 * torch.finfo(values.dtype).eps


def _conj(x):
    return x.conj().resolve_conj()


def _outer(column, row):
    return column[:, :, None] * row[:, None, :]


def _times(matrix, vector):
    return (matrix @ vector[:, :, None])[:, :, 0]


def _front(corner, row, column, rest):
    """Assemble square fronts from their first row, first column and trailing block."""
    top = torch.cat((corner[:, None, None], row[:, None, :]), dim=2)
    return torch.cat((top, torch.cat((column[:, :, None], rest), dim=2)), dim=1)


class _Fronts:
    """Dense fronts in one flat buffer, whose blocks the schedule reuses."""

    def __init__(self, schedule, like, *, mutate):
        self.entries = like.new_zeros((schedule.layout.workspace,))
        self.mutate = mutate

    def read(self, step):
        width = step.neighbors + 1
        block = self.entries.narrow(0, step.front, step.size)
        return block.reshape(step.count, width, width)

    def write(self, step, value):
        """Replace a block. Leaves have none, because no column reads their fronts."""
        if step.front is None:
            return
        if self.mutate:
            self.entries.narrow(0, step.front, step.size).copy_(value.reshape(-1))
            return
        end = step.front + step.size
        self.entries = torch.cat(
            (self.entries[: step.front], value.reshape(-1), self.entries[end:])
        )

    def collect(self, step, like):
        """The sum of updates to a batch of fronts. Clears their block for reuse."""
        width = step.neighbors + 1
        if step.front is None:
            return like.new_zeros((step.count, width, width))
        block = self.read(step)
        if self.mutate:
            block = block.clone()
        self.write(step, torch.zeros_like(block))
        return block

    def add(self, positions, value):
        update = self.entries.index_add_ if self.mutate else self.entries.index_add
        self.entries = update(0, positions.reshape(-1), value.reshape(-1))

    def take(self, positions):
        return self.entries.index_select(0, positions.reshape(-1)).reshape(positions.shape)


class _Sweep:
    """The batches of one schedule and the packed order of its factor entries."""

    def __init__(self, schedule, rows, ptr, *arrays):
        if schedule is None:
            schedule = elimination_levels(tuple(rows.tolist()), tuple(ptr.tolist()))
        self.schedule = schedule
        self.steps = schedule.layout.steps
        self.tables = _tables(schedule, arrays[0])
        self.mutate = _can_mutate(*arrays)

    def fronts(self, like):
        return _Fronts(self.schedule, like, mutate=self.mutate)

    def pack(self, values):
        """Split stored entries into one matrix per batch, with a row for each column."""
        packed = values.index_select(0, self.tables.slots)
        return [
            packed.narrow(0, s.entries, s.count * (s.neighbors + 1)).reshape(
                s.count, s.neighbors + 1
            )
            for s in self.steps
        ]

    def unpack(self, batches):
        """Return to stored order."""
        packed = torch.cat([batch.reshape(-1) for batch in batches])
        return packed.index_select(0, self.tables.unpack)

    def columns(self, step):
        return self.tables.columns[step.start : step.stop]

    def positions(self, step):
        """Where the later neighbors of each column lie in the front of its parent."""
        d = step.neighbors
        first = step.entries - step.start
        relative = self.tables.relative.narrow(0, first, step.count * d).reshape(step.count, d)
        base = self.tables.parent_front[step.start : step.stop, None, None]
        width = self.tables.parent_width[step.start : step.stop, None, None]
        return base + relative[:, :, None] * width + relative[:, None, :]


def _balance(sweep, lower, upper):
    """Weights αⱼ = ρⱼ / κⱼ for which |aᵢⱼ| / (ρᵢ κⱼ) has rows and columns of similar size.

    Any positive weights give a valid bound below. These keep it tight for a general
    matrix with badly scaled rows or columns.
    """
    lower, upper = (torch.cat([x.reshape(-1) for x in part]).abs() for part in (lower, upper))
    rows = sweep.tables.rows
    cols = torch.cat(
        [sweep.columns(s)[:, None].expand(-1, s.neighbors + 1).reshape(-1) for s in sweep.steps]
    )
    none = lower.new_zeros(sweep.tables.columns.shape)
    row_scale = col_scale = torch.ones_like(none)
    for _ in range(3):
        below = lower / (row_scale[rows] * col_scale[cols])
        above = upper / (row_scale[cols] * col_scale[rows])
        row_sum = none.index_add(0, rows, below).index_add(0, cols, above)
        col_sum = none.index_add(0, cols, below).index_add(0, rows, above)
        row_scale = row_scale * torch.where(row_sum > 0, row_sum, 1).sqrt()
        col_scale = col_scale * torch.where(col_sum > 0, col_sum, 1).sqrt()
    return row_scale / col_scale


def _error_root(sweep, factor, weights, diagonal, slack):
    """√δ for the error δⱼ = Σᵢ |Mⱼᵢ|² eᵢ of each pivot, with M the inverse of a unit factor.

    Row i of the factor gives eᵢ = slackᵢ (|aᵢᵢ| + Σₖ |lᵢₖ|² weightₖ). The term i = j is
    the roundoff of the sum for pivot j. The others carry the errors of earlier pivots
    to it. They equal the mean square of M √e z over random signs z, so a substitution
    with a few of them estimates every δⱼ. A recursion on |lⱼₖ| would also bound δ, but
    it ignores cancellation and can grow exponentially on a well-conditioned matrix.
    """
    tables, steps = sweep.tables, sweep.steps
    terms = []
    for step, tail in zip(steps, factor, strict=True):
        size = tail.abs()
        weight = weights[step.start : step.stop, None]
        head = diagonal[step.start : step.stop, None]
        terms.append(torch.cat((head, size * (size * weight)), dim=1).reshape(-1))
    terms = torch.cat(terms)
    local = slack * terms.new_zeros(slack.shape).index_add(0, tables.rows, terms)
    bits = torch.arange(PROBES, device=terms.device)
    signs = 1 - 2 * ((tables.signs[:, None] >> bits) & 1)
    state = (local.sqrt()[:, None] * signs).to(factor[0].dtype)
    mutate = _can_mutate(state)
    for step, tail in zip(steps, factor, strict=True):
        if not step.neighbors:
            continue
        solved = state.index_select(0, sweep.columns(step))
        width = step.neighbors + 1
        rows = tables.rows.narrow(0, step.entries, step.count * width)
        rows = rows.reshape(step.count, width)[:, 1:].reshape(-1)
        change = (tail[:, :, None] * solved[:, None, :]).reshape(-1, PROBES)
        update = state.index_add_ if mutate else state.index_add
        state = update(0, rows, change, alpha=-1)
    return torch.maximum(local, state.abs().square().mean(dim=1)).sqrt()


def _resolved(sweep, lower, upper, pivots, largest, below, beside):
    """Whether every pivot exceeds its error, to first order in the roundoff.

    The updates to a pivot are summed before its original entry, so they can cancel
    after they have absorbed it. The scale of its own sum is therefore
    |aⱼⱼ| + Σₖ |lⱼₖ dₖ uₖⱼ| and not the net change. Each of its m additions can lose eps/2
    of that scale. The perturbation E of the matrix changes pivot j by (M E N)ⱼⱼ with M
    and N the inverses of both unit factors. Bound |Eᵢₖ| by the product of a row and a
    column norm, weighted by `_balance`. For a Hermitian matrix the two norms agree.
    """
    lower, below, beside = ([x.detach() for x in part] for part in (lower, below, beside))
    pivots, largest = torch.cat(pivots).detach().abs(), torch.cat(largest).detach()
    diagonal = torch.cat([x[:, 0] for x in lower]).abs()
    columns = sweep.tables.columns
    eps = torch.finfo(pivots.dtype).eps
    slack = (8 + sweep.tables.updates.to(pivots.dtype) / 2) * eps
    if beside:
        balance = _balance(sweep, lower, [x.detach() for x in upper])[columns]
        left = _error_root(sweep, below, pivots * balance, diagonal * balance, slack)
        right = _error_root(sweep, beside, pivots / balance, diagonal / balance, slack)
    else:
        left = right = _error_root(sweep, below, pivots, diagonal, slack)
    error = torch.maximum((left * right)[columns], slack[columns] * largest)
    return (pivots > error).all()


def eliminate(values, rows, ptr, upper, *, kind, work, depth, schedule=None):
    """Factor the filled pattern from the leaves of its elimination tree to the roots."""
    general, cholesky = kind == "lu", kind == "cholesky"
    good = torch.ones((), dtype=torch.bool, device=values.device)
    if not values.shape[0]:
        return values, upper, good
    sweep = _Sweep(schedule, rows, ptr, values, upper)
    fronts = sweep.fronts(values)
    entries = sweep.pack(values)
    above = sweep.pack(upper) if general else sweep.steps
    lower_batches, upper_batches = [], []
    pivots, largest, below, beside = [], [], [], []
    for step, original, row in zip(sweep.steps, entries, above, strict=True):
        updates = fronts.collect(step, values)
        column = original + updates[:, :, 0]
        pivot = column[:, 0] if general else column[:, 0].real
        valid = torch.isfinite(pivot) & (pivot > 0 if cholesky else pivot != 0)
        good = good & valid.all()
        divisor = torch.where(valid, pivot, 1)
        if cholesky:
            divisor = divisor.sqrt()
        tail = column[:, 1:] / divisor[:, None]
        head = divisor if cholesky else pivot
        lower_batches.append(torch.cat((head[:, None].to(values.dtype), tail), dim=1))
        if general:
            multiplier = (row + updates[:, 0, :])[:, 1:]
            upper_batches.append(torch.cat((pivot[:, None], multiplier), dim=1))
            beside.append(multiplier / divisor[:, None])
        else:
            multiplier = _conj(tail) if cholesky else _conj(tail) * divisor[:, None]
        fronts.add(sweep.positions(step), updates[:, 1:, 1:] - _outer(tail, multiplier))
        pivots.append(pivot)
        largest.append(original[:, 0].abs() if cholesky else original.abs().amax(dim=1))
        below.append(tail / divisor[:, None] if cholesky else tail)
    good = good & _resolved(sweep, entries, above, pivots, largest, below, beside)
    lower = sweep.unpack(lower_batches)
    if general:
        upper = sweep.unpack(upper_batches)
    return lower, upper, good & torch.isfinite(lower).all() & torch.isfinite(upper).all()


def selected(lower, upper, rows, ptr, *, kind, unit, work, depth, schedule=None):
    """Compute the inverse on the filled pattern from the roots of the tree to the leaves."""
    general, cholesky = kind == "lu", kind == "cholesky"
    other = lower.new_zeros((lower.shape[0] if general else 0,))
    if not lower.shape[0]:
        return torch.zeros_like(lower), other
    sweep = _Sweep(schedule, rows, ptr, lower, upper)
    fronts = sweep.fronts(lower)
    columns = sweep.pack(lower)
    above = sweep.pack(upper) if general else sweep.steps
    # The squares of magnitudes in this band, and their reciprocals, are normal numbers.
    small = float(np.sqrt(torch.finfo(lower.dtype).tiny))
    lower_batches, upper_batches = [], []
    for step, column, row in reversed(list(zip(sweep.steps, columns, above, strict=True))):
        scale = torch.ones_like(column[:, 0]) if unit else column[:, 0]
        if cholesky:
            pivot = torch.ones_like(scale)
        else:
            pivot = row[:, 0] if general else upper.index_select(0, sweep.columns(step))
        if unit:
            corner = 1 / pivot
        else:
            # Divide by the pivot last unless the square of the factor diagonal leaves
            # the normal range. `backends.sparse` states why the order matters.
            scaled = 1 / scale
            if cholesky:
                corner = scaled / _conj(scale)
            else:
                size = scale.abs()
                corner = torch.where(
                    (size >= small) & (size <= 1 / small),
                    (scaled / _conj(scale)) / pivot,
                    (scaled / pivot) / _conj(scale),
                )
        tail = column[:, 1:] / scale[:, None]
        rest = fronts.take(sweep.positions(step))
        below = -_times(rest, tail)
        if general:
            beside = -_times(rest.mT, row[:, 1:] / pivot[:, None])
            corner = corner - (beside * tail).sum(dim=1)
            upper_batches.append(torch.cat((torch.zeros_like(corner)[:, None], beside), dim=1))
        else:
            beside = _conj(below)
            corner = corner - (beside * tail).sum(dim=1).real
        lower_batches.append(torch.cat((corner[:, None], below), dim=1))
        fronts.write(step, _front(corner, beside, below, rest))
    entries = sweep.unpack(lower_batches[::-1])
    return entries, sweep.unpack(upper_batches[::-1]) if general else other


def _hermitian_factor(sweep, lower, upper, *, kind, unit):
    """Read the unit lower factor L and pivots D of A = L D Lᴴ, in batches."""
    tails, pivots = [], []
    for step, column in zip(sweep.steps, sweep.pack(lower), strict=True):
        scale = torch.ones_like(column[:, 0]) if unit else column[:, 0]
        tails.append(column[:, 1:] / scale[:, None])
        if unit:
            pivots.append(upper.index_select(0, sweep.columns(step)))
            continue
        magnitude = (scale * _conj(scale)).real
        if kind == "cholesky":
            pivots.append(magnitude)
        else:
            pivots.append(upper.index_select(0, sweep.columns(step)) * magnitude)
    return tails, pivots


def _inverse_front(inverse, rest):
    return _front(inverse[:, 0], _conj(inverse[:, 1:]), inverse[:, 1:], rest)


def selected_tangent(
    lower, upper, inverse, below, above, rows, ptr, *, kind, unit, work, depth, schedule=None
):
    """Linearize elimination and selected inversion, as `_run_selected_tangent` does.

    With l the tail of a column and S its Schur front, the first sweep computes
    dS −= dsᵪ lᴴ + l dsᵣᵀ − l lᴴ dD in the front of the parent. The second computes
    dzᵪ = −dZ l − Z dl and dzᵣᵀ = −duᵀ Z − lᴴ dZ from the inverse Z over the later
    neighbors. Column parts have subscript c and row parts subscript r.
    """
    if not lower.shape[0]:
        return torch.zeros_like(below), torch.zeros_like(above)
    sweep = _Sweep(schedule, rows, ptr, lower, upper, inverse, below, above)
    tails, pivots = _hermitian_factor(sweep, lower, upper, kind=kind, unit=unit)
    fronts = sweep.fronts(below)
    changes = []
    for step, tail, ds_c, ds_r in zip(
        sweep.steps, tails, sweep.pack(below), sweep.pack(above), strict=True
    ):
        updates = fronts.collect(step, below)
        ds_c = ds_c + updates[:, :, 0]
        ds_r = (ds_r + updates[:, 0, :])[:, 1:]
        d_pivot, ds_c = ds_c[:, 0], ds_c[:, 1:]
        lower_change = ds_c - tail * d_pivot[:, None]
        changes.append((d_pivot, lower_change, ds_r - _conj(tail) * d_pivot[:, None]))
        fronts.add(
            sweep.positions(step),
            updates[:, 1:, 1:] - _outer(lower_change, _conj(tail)) - _outer(tail, ds_r),
        )

    inverses, variations = sweep.fronts(inverse), sweep.fronts(below)
    lower_batches, upper_batches = [], []
    for step, tail, pivot, (d_pivot, lower_change, upper_change), z in reversed(
        list(zip(sweep.steps, tails, pivots, changes, sweep.pack(inverse), strict=True))
    ):
        positions = sweep.positions(step)
        rest, d_rest = inverses.take(positions), variations.take(positions)
        dl, du = lower_change / pivot[:, None], upper_change / pivot[:, None]
        dz_c = -_times(d_rest, tail) - _times(rest, dl)
        dz_r = -_times(rest.mT, du) - _times(d_rest.mT, _conj(tail))
        corner = -(d_pivot / pivot) / pivot - (du * z[:, 1:] + _conj(tail) * dz_c).sum(dim=1)
        lower_batches.append(torch.cat((corner[:, None], dz_c), dim=1))
        upper_batches.append(torch.cat((torch.zeros_like(corner)[:, None], dz_r), dim=1))
        inverses.write(step, _inverse_front(z, rest))
        variations.write(step, _front(corner, dz_r, dz_c, d_rest))
    return sweep.unpack(lower_batches[::-1]), sweep.unpack(upper_batches[::-1])


def selected_adjoint(
    lower,
    upper,
    inverse,
    seed_below,
    seed_above,
    rows,
    ptr,
    *,
    kind,
    unit,
    work,
    depth,
    schedule=None,
):
    """Transpose `selected_tangent` under the real pairing Re⟨x̄, x⟩.

    The first sweep adds the cotangents of the inverse into later columns, which needs
    no entries of the inverse. The second visits parents before children. It reads the
    inverse Z and the cotangent H of the Schur front over the later neighbors.
    """
    if not lower.shape[0]:
        return torch.zeros_like(seed_below), torch.zeros_like(seed_above)
    sweep = _Sweep(schedule, rows, ptr, lower, upper, inverse, seed_below, seed_above)
    tails, pivots = _hermitian_factor(sweep, lower, upper, kind=kind, unit=unit)
    fronts = sweep.fronts(seed_below)
    seeds = []
    for step, tail, z_c, z_r in zip(
        sweep.steps, tails, sweep.pack(seed_below), sweep.pack(seed_above), strict=True
    ):
        updates = fronts.collect(step, seed_below)
        z_c = z_c + updates[:, :, 0]
        z_r = (z_r + updates[:, 0, :])[:, 1:]
        corner = z_c[:, 0]
        z_c = z_c[:, 1:] - tail * corner[:, None]
        seeds.append((corner, z_c, z_r))
        fronts.add(
            sweep.positions(step), updates[:, 1:, 1:] - _outer(z_c, _conj(tail)) - _outer(tail, z_r)
        )

    inverses, cotangents = sweep.fronts(inverse), sweep.fronts(seed_below)
    lower_batches, upper_batches = [], []
    for step, tail, pivot, (corner, z_c, z_r), z in reversed(
        list(zip(sweep.steps, tails, pivots, seeds, sweep.pack(inverse), strict=True))
    ):
        positions = sweep.positions(step)
        rest, h = inverses.take(positions), cotangents.take(positions)
        bar_l = -_times(rest, z_c)
        bar_u = -_conj(z[:, 1:]) * corner[:, None] - _times(rest.mT, z_r)
        h_l = _times(h, tail)
        s_c = bar_l / pivot[:, None] - h_l
        s_r = bar_u / pivot[:, None] - _times(h.mT, _conj(tail))
        s_pivot = (
            -(corner / pivot) / pivot
            - (_conj(tail) * bar_l + tail * bar_u).sum(dim=1) / pivot
            + (_conj(tail) * h_l).sum(dim=1)
        )
        lower_batches.append(torch.cat((s_pivot[:, None], s_c), dim=1))
        upper_batches.append(torch.cat((torch.zeros_like(s_pivot)[:, None], s_r), dim=1))
        inverses.write(step, _inverse_front(z, rest))
        cotangents.write(step, _front(s_pivot, s_r, s_c, h))
    return sweep.unpack(lower_batches[::-1]), sweep.unpack(upper_batches[::-1])


def substitute(
    values,
    vector,
    rows,
    cols,
    ptr,
    pivots,
    reverse_slots,
    reverse_ptr,
    *,
    lower,
    unit,
    schedule=None,
):
    """Solve a triangular system one dependency level at a time."""
    good = torch.ones((), dtype=torch.bool, device=vector.device)
    if not vector.shape[0]:
        return vector, good
    if schedule is None:
        schedule = substitution_levels(tuple(cols.tolist()), tuple(ptr.tolist()), lower)
    tables = _tables(schedule, vector)
    _, steps = schedule.layout
    trailing = (1,) * (vector.ndim - 1)
    entries = values.index_select(0, tables.slots)
    if not unit:
        diagonal = pivots.index_select(0, tables.order)
        valid = torch.isfinite(diagonal) & (diagonal.abs() > 0)
        # Each entry of a row must leave its pivot above roundoff.
        bound = diagonal.abs().index_select(0, tables.targets)
        good = valid.all() & (bound > _tolerance(values) * entries.abs()).all()
        diagonal = torch.where(valid, diagonal, 1).reshape(-1, *trailing)
    entries = entries.reshape(-1, *trailing)
    solution = vector.index_select(0, tables.order)
    # Solved levels, when updates must not overwrite their input.
    solved = None if _can_mutate(values, vector, pivots) else solution[:0]
    for start, stop, first, last in steps:
        level = solution[start:stop]
        if last > first:
            known = solution if solved is None else solved
            products = known.index_select(0, tables.sources[first:last]) * entries[first:last]
            targets = tables.targets[first:last]
            if solved is None:
                solution.index_add_(0, targets, products, alpha=-1)
            else:
                level = level.index_add(0, targets - start, -products)
        if not unit:
            level = (
                level.div_(diagonal[start:stop])
                if solved is None
                else (level / diagonal[start:stop])
            )
        if solved is not None:
            solved = torch.cat((solved, level))
    return (solution if solved is None else solved).index_select(0, tables.restore), good
