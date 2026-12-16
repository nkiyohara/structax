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

from .sparse_schedule import elimination_levels, substitution_levels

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


def _join(batches):
    return torch.cat([batch.reshape(-1) for batch in batches])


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
            updates = block.clone()
            block.zero_()
            return updates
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
        return self.split(values.index_select(0, self.tables.slots))

    def split(self, packed):
        return [
            packed.narrow(0, s.entries, s.count * (s.neighbors + 1)).reshape(
                s.count, s.neighbors + 1
            )
            for s in self.steps
        ]

    def unpack(self, batches):
        """Return to stored order."""
        return _join(batches).index_select(0, self.tables.unpack)

    def columns(self, step):
        return self.tables.columns[step.start : step.stop]

    def rows(self, step):
        width = step.neighbors + 1
        packed = self.tables.rows.narrow(0, step.entries, step.count * width)
        return packed.reshape(step.count, width)

    def positions(self, step):
        """Where the later neighbors of each column lie in the front of its parent."""
        d = step.neighbors
        first = step.entries - step.start
        relative = self.tables.relative.narrow(0, first, step.count * d).reshape(step.count, d)
        base = self.tables.parent_front[step.start : step.stop, None, None]
        width = self.tables.parent_width[step.start : step.stop, None, None]
        return base + relative[:, :, None] * width + relative[:, None, :]


def _balance(rows, cols, lower, upper, n):
    """Scales ρ and κ for which |aᵢₖ| / (ρᵢ κₖ) has rows and columns of similar size.

    Any positive scales give a valid bound below. These keep it tight for a general
    matrix with badly scaled rows or columns. A Hermitian matrix gets ρ = κ.
    """
    none = lower.new_zeros((n,))
    row_scale = col_scale = torch.ones_like(none)
    for _ in range(3):
        below = lower / (row_scale[rows] * col_scale[cols])
        above = upper / (row_scale[cols] * col_scale[rows])
        row_sum = none.index_add(0, rows, below).index_add(0, cols, above)
        col_sum = none.index_add(0, cols, below).index_add(0, rows, above)
        row_scale = row_scale * torch.where(row_sum > 0, row_sum, 1).sqrt()
        col_scale = col_scale * torch.where(col_sum > 0, col_sum, 1).sqrt()
    return row_scale, col_scale


def _inherited(sweep, factor, local):
    """The diagonal of M D Mᴴ for the inverse M of a unit factor and D = diag(local).

    The factor comes in batches and the diagonal leaves in schedule order.
    Eliminate the columns of the factor from both sides of D. The fronts of the same
    schedule hold every entry that a later column reads.
    """
    fronts = _Fronts(sweep.schedule, factor[0], mutate=sweep.mutate)
    diagonal = []
    for step, column in zip(sweep.steps, factor, strict=True):
        tail = column[:, 1:]
        block = fronts.collect(step, tail)
        corner = block[:, 0, 0].real.clamp(min=0) + local[sweep.columns(step)]
        diagonal.append(corner)
        # With h the corner and s the column below it, subtract s lᴴ + l sᴴ − h l lᴴ.
        half = block[:, 1:, 0] - tail * (corner / 2)[:, None]
        left, right = torch.stack((half, tail), dim=2), torch.stack((tail, half), dim=1)
        rest = torch.baddbmm(block[:, 1:, 1:], left, _conj(right), alpha=-1)
        fronts.add(sweep.positions(step), rest)
    return torch.cat(diagonal)


class _PivotErrors:
    """A bound on the error of every pivot, to first order in the roundoff.

    The computed factors are exact for a matrix A + E, which moves pivot j by (M E N)ⱼⱼ
    with M and N the inverses of both unit factors. If a step of the elimination adds at
    most Bᵢₖ to |Eᵢₖ|, then by the inequality of Cauchy and Schwarz it moves the pivot by
    at most the geometric mean of

        Σᵢ |Mⱼᵢ|² Σₖ Bᵢₖ xᵢ / yₖ   and   Σₖ |Nₖⱼ|² Σᵢ Bᵢₖ yₖ / xᵢ

    for any positive x and y. Add the inner sums of all steps, then apply the inverses in
    `_inherited`. All terms are nonnegative, so errors of different columns cannot cancel.
    The inverses keep their signs, since a recursion on magnitudes can grow exponentially
    on a well-conditioned matrix.

    The bound stays near the error if x and y follow the size of the updates. `sizes`
    holds xᵢ² = Σₖ |lᵢₖ|² |dₖ| ωₖ over the columns so far and yᵢ² = Σₖ |uᵢₖ|² |dₖ| / ωₖ for
    the other factor. The weight ω = ρ / κ from `_balance` is one for a Hermitian matrix.
    """

    def __init__(self, sweep, entries):
        tables, n = sweep.tables, sweep.schedule.n
        self.sweep, rows = sweep, tables.rows
        self.owner = torch.repeat_interleave(
            torch.arange(n, device=rows.device), tables.widths, output_size=rows.shape[0]
        )
        self.cols = tables.columns[self.owner]
        entries = [x.detach().abs() for x in entries]
        self.scales = _balance(rows, self.cols, entries[0], entries[-1], n)[: len(entries)]
        omega = (self.scales[0] / self.scales[-1])[tables.columns]
        self.weights = (omega, 1 / omega)[: len(entries)]
        limits = torch.finfo(omega.dtype)
        self.eps, self.additions = limits.eps, limits.eps / 2 * tables.siblings[:, None]
        # Rows without updates keep a positive size, and their fronts hold zeros.
        self.sizes = [torch.full_like(omega, limits.tiny) for _ in entries]
        self.summed = [torch.zeros_like(omega) for _ in entries]
        self.pivots, self.tails = [], [[] for _ in entries]

    def record(self, step, pivot, tails, rest):
        """Add the roundoff of summing `rest`, given the tails of its unit factors.

        Each entry was rounded once and then takes part in at most one addition less than
        its parent has children. One addition loses at most ε/2 of its result.
        """
        pivot, rest = pivot.detach().abs(), rest.detach().abs()
        self.pivots.append(pivot)
        if not step.neighbors:
            return
        rows = self.sweep.rows(step)[:, 1:]
        flat, roots = rows.reshape(-1), []
        for side, (tail, weight) in enumerate(zip(tails, self.weights)):
            tail = tail.detach()
            self.tails[side].append(tail)
            size = tail.abs()
            terms = size * size * (pivot * weight[step.start : step.stop])[:, None]
            self._add(self.sizes, side, flat, terms)
            roots.append(self.sizes[side][flat].sqrt().reshape(rows.shape))
        additions = self.additions[step.start : step.stop]
        for side, root in enumerate(roots):
            total = _times(rest.mT if side else rest, 1 / roots[-1 - side])
            self._add(self.summed, side, flat, total * root * additions)

    def _add(self, totals, side, rows, value):
        update = totals[side].index_add_ if self.sweep.mutate else totals[side].index_add
        totals[side] = update(0, rows, value.reshape(-1))

    def _factor(self, side, pivots):
        """Entries of one unit factor of the scaled matrix in batches, and the inner sums.

        The rank-one term l d uᵀ of a column loses at most 2ε of itself, or 4ε in complex
        arithmetic. For x = |l| √|d| and y = |u| √|d|, its w columns give 2ε w |lᵢ|² |d|.
        """
        rows, scale = self.sweep.tables.rows, self.scales[side]
        tails, batches = iter(self.tails[side]), []
        for step in self.sweep.steps:
            head = pivots.new_ones((step.count, 1))
            batches.append(torch.cat((head, next(tails)), dim=1) if step.neighbors else head)
        unit = _join(batches) * (scale[self.cols] / scale[rows])
        size = unit.abs()
        rounding = (4 if unit.is_complex() else 2) * self.eps * self.sweep.tables.widths
        terms = size * size * (pivots * rounding)[self.owner]
        summed = self.summed[side] / scale / scale
        return self.sweep.split(unit), summed.index_add(0, rows, terms)

    def resolved(self):
        """Whether every pivot exceeds its error."""
        columns = self.sweep.tables.columns
        pivots = torch.cat(self.pivots) / (self.scales[0] * self.scales[-1])[columns]
        squares = [
            _inherited(self.sweep, *self._factor(side, pivots)) for side in range(len(self.tails))
        ]
        return (pivots > (squares[0] * squares[-1]).sqrt()).all()


def eliminate(values, rows, ptr, upper, *, kind, work, depth, schedule=None):
    """Factor the filled pattern from the leaves of its elimination tree to the roots."""
    general, cholesky = kind == "lu", kind == "cholesky"
    good = torch.ones((), dtype=torch.bool, device=values.device)
    if not values.shape[0]:
        return values, upper, good
    sweep = _Sweep(schedule, rows, ptr, values, upper)
    fronts = sweep.fronts(values)
    entries = [x.index_select(0, sweep.tables.slots) for x in (values, upper)[: 1 + general]]
    above = sweep.split(entries[1]) if general else sweep.steps
    errors = _PivotErrors(sweep, entries)
    lower_batches, upper_batches = [], []
    batches = zip(sweep.steps, sweep.split(entries[0]), above, strict=True)
    for step, original, row in batches:
        updates = fronts.collect(step, values)
        column = original + updates[:, :, 0]
        pivot = column[:, 0] if general else column[:, 0].real
        largest = original[:, 0].abs() if cholesky else original.abs().amax(dim=1)
        valid = torch.isfinite(pivot) & (pivot > 0 if cholesky else pivot != 0)
        good = good & (valid & (pivot.abs() > _tolerance(pivot) * largest)).all()
        divisor = torch.where(valid, pivot, 1)
        if cholesky:
            divisor = divisor.sqrt()
        tail = column[:, 1:] / divisor[:, None]
        head = divisor if cholesky else pivot
        lower_batches.append(torch.cat((head[:, None].to(values.dtype), tail), dim=1))
        if general:
            multiplier = (row + updates[:, 0, :])[:, 1:]
            upper_batches.append(torch.cat((pivot[:, None], multiplier), dim=1))
            tails = tail, multiplier / divisor[:, None]
        else:
            multiplier = _conj(tail) if cholesky else _conj(tail) * divisor[:, None]
            tails = (tail / divisor[:, None] if cholesky else tail,)
        rest = updates[:, 1:, 1:] - _outer(tail, multiplier)
        fronts.add(sweep.positions(step), rest)
        errors.record(step, pivot, tails, rest)
    lower = sweep.unpack(lower_batches)
    if general:
        upper = sweep.unpack(upper_batches)
    # The error bound reuses the memory of the fronts and batches.
    del fronts, updates, rest, lower_batches, upper_batches
    good = good & errors.resolved()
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
