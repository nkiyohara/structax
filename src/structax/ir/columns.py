"""Pack sibling actions after assembly, when common operands have SSA identity.

A projection of a stored basis may first appear in a factorization, while the
other columns come from the solve. Matching their actual instructions preserves
the planner's choices of factors, failure predicates and working precision.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from .. import kernels
from .program import Value, dependencies, live
from .trace import Builder, guard


@dataclass(frozen=True)
class _Grid:
    left: Value
    right: Value

    def apply(self, columns):
        """For each row-major X compute A X Bᵀ. The RHS index stays last."""
        m, n = self.left.shape
        p, q = self.right.shape
        width = columns.shape[1:]
        x = columns.reshape((n, q * (width[0] if width else 1)))
        rows = (self.left @ x).reshape((m, q, *width))
        if width:
            # Broadcast B over the leading rows, keeping independent RHS columns.
            result = self.right @ rows
        else:
            result = kernels.einsum(rows, self.right, subscripts="ij,kj->ik")
        return result.reshape((m * p, *width))


def _grid(defs, uses, result):
    """Recognize the two axis actions only when all intermediate views are private."""
    value = result

    def read(op, **options):
        nonlocal value
        ins = defs.get(value)
        if ins is None or ins.op != op or (value is not result and uses[value] != 1):
            raise LookupError
        if options and dict(ins.static) != options:
            raise LookupError
        if op == "matmul" and any(v.ndim != 2 for v in ins.inputs):
            raise LookupError
        value = ins.inputs[-1]
        return ins

    try:
        read("reshape")
        read("moveaxis", source=0, destination=1)
        restored = value.shape
        width = result.shape[1:]
        if width:
            read("reshape")
        right = read("matmul").inputs[0]
        if width:
            read("reshape")
        read("moveaxis", source=1, destination=0)
        shape = value.shape
        if width:
            read("reshape")
        left = read("matmul").inputs[0]
        read("reshape")
    except LookupError:
        return None
    if value.ndim != result.ndim or value.shape[1:] != width:
        return None
    if any(v.dtype.kind not in "fc" for v in (value, left, right)):
        return None
    if shape != (left.shape[0], right.shape[1], *width):
        return None
    if restored != (right.shape[0], left.shape[0], *width):
        return None
    if result.shape[0] != left.shape[0] * right.shape[0]:
        return None
    return value, _Grid(left, right)


@dataclass(frozen=True)
class _Solve:
    projection: _Grid
    divisor: Value
    statuses: tuple[Value, ...]
    reconstruction: _Grid

    def apply(self, columns):
        projected = self.projection.apply(columns)
        scaled = guard(projected / self.divisor[:, None], *self.statuses)
        return self.reconstruction.apply(scaled)


def _siblings(grids, defs, inputs):
    """Identify equal column maps by SSA identity, including every guard.

    Only a shared diagonal and shared scalar checks may intervene between
    the two contractions. RHS-dependent tests stay in their original scope.
    """
    groups = defaultdict(list)
    for out, (scaled, reconstruction) in grids.items():
        check = defs.get(scaled)
        if check is None or check.op != "guard":
            continue
        quotient, *statuses = check.inputs
        div = defs.get(quotient)
        if div is None or div.op != "div" or div.inputs[0] not in grids:
            continue
        projected, divisor = div.inputs
        x, projection = grids[projected]
        if x not in inputs or 0 in x.shape or any(s.shape or s.per_column for s in statuses):
            continue
        if x.ndim == 2:
            view = defs.get(divisor)
            if (
                view is None
                or view.op != "getitem"
                or dict(view.static)["index"] != (("slice", None, None, None), None)
            ):
                continue
            divisor = view.inputs[0]
        if divisor.shape != projected.shape[:1] or x.shape[1:] != out.shape[1:]:
            continue
        solve = _Solve(projection, divisor, tuple(statuses), reconstruction)
        groups[solve, x.dtype].append((x, out))
    return {pairs[0][1]: (solve, pairs) for (solve, _), pairs in groups.items() if len(pairs) > 1}


def _pack(solve, pairs):
    """Fuse only the numerical work. Each slice keeps its own original SSA slot."""
    inputs = tuple(x for x, _ in pairs)
    with Builder((*inputs, solve.divisor, *solve.statuses)) as builder:
        columns = [x if x.ndim == 2 else x[:, None] for x, _ in pairs]
        solved = solve.apply(kernels.concatenate(columns, axis=1))
        start = 0
        for column, (_, out) in zip(columns, pairs, strict=True):
            stop = start + int(column.shape[1])
            part = solved[:, start:stop].reshape(out.shape)
            _bind(builder, part, out)
            start = stop
    return builder.body


def _bind(builder, value, slot):
    """Retain the consumer-visible slot and its original guard metadata."""
    last = builder.body[-1]
    if last.outputs != (value,) or value.shape != slot.shape or value.dtype != slot.dtype:
        raise ValueError("Column lowering changed the result layout")
    builder.body[-1] = replace(last, outputs=(slot,))


def lower_columns(program, checks):
    """Keep existing result slots, guards and all observations of shared layouts."""
    if not any(i.op == "moveaxis" for i in program.body):
        return program, checks
    defs = {v: i for i in program.body for v in i.outputs}
    uses = Counter(v for i in program.body for v in dependencies(i.inputs))
    uses.update(v for r in program.results for v in r.leaves())
    grids = {}
    for ins in program.body:
        if ins.op == "reshape" and len(ins.outputs[0].shape) in (1, 2):
            out = ins.outputs[0]
            if (step := _grid(defs, uses, out)) is not None:
                grids[out] = step
    if not grids:
        return program, checks
    groups = _siblings(grids, defs, program.inputs)
    # Validate the independent arithmetic as well. It is the schedule used
    # when a transform maps only some of the packed columns.
    independent = None
    if groups:
        independent, _ = _lower(program, checks, grids, {})
    lowered, checks = _lower(program, checks, grids, groups)
    if independent is not None:
        lowered = replace(lowered, independent=independent)
    return lowered, checks


def _lower(program, checks, grids, groups):
    body = []
    packed: set[Value] = set()
    checked = set(map(id, checks))
    # Keep the layout of a product shared by multiple consumers, including
    # published intermediates. Output validation alone is not another use.
    consumers = Counter(
        v for i in program.body if id(i) not in checked for v in dependencies(i.inputs)
    )
    for ins in program.body:
        if not ins.outputs:
            body.append(ins)
            continue
        out = ins.outputs[0]
        if out in packed:
            continue
        if out in groups:
            solve, pairs = groups[out]
            body.extend(_pack(solve, pairs))
            packed.update(y for _, y in pairs)
            continue
        if out not in grids or consumers[out] > 1:
            body.append(ins)
            continue
        x, grid = grids[out]
        with Builder((x, grid.left, grid.right)) as builder:
            _bind(builder, grid.apply(x), out)
        if id(ins) in checked:
            checked.update(map(id, builder.body))
        body.extend(builder.body)
    body, _ = live(body, (v for r in program.results for v in r.leaves()), program.inputs)
    return replace(program, body=body), tuple(i for i in body if id(i) in checked)
