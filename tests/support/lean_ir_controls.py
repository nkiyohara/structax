"""Shared block and Woodbury IR program builders and mutation controls."""

from dataclasses import replace

import numpy as np

import structax as stx

BLOCK_LIMIT = stx.Limits(max_dense_entries=16)
WOODBURY_LIMIT = stx.Limits(max_dense_entries=4)


def edit_instruction(program, ins, **changes):
    new = replace(ins, **changes)
    assert new != ins and any(i is ins for i in program.body)
    return replace(program, body=tuple(new if i is ins else i for i in program.body))


def producer_of(program, v):
    return next(i for i in program.body if v in i.outputs)


def insert_before(program, before, ins):
    offset = program.body.index(before)
    return replace(program, body=(*program.body[:offset], ins, *program.body[offset:]))


def block_arrays(p, q, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((p, p)) + 4 * np.eye(p)
    b = rng.standard_normal((p, q))
    c = rng.standard_normal((q, p))
    d = rng.standard_normal((q, q)) + 4 * np.eye(q)
    return a, b, c, d, rng.standard_normal((p + q, 3))


def block_query(a, b, c, d, rhs):
    blocks = ((stx.dense(a), stx.dense(b)), (stx.dense(c), stx.dense(d)))
    return stx.solve(stx.block(blocks), rhs)


def block_plan(p, q):
    return stx.plan(block_query(*block_arrays(p, q)), limits=BLOCK_LIMIT)


def block_lus(program):
    pivot, schur = (i for i in program.body if i.op == "lu")
    return pivot, schur


def block_uses(program, lu):
    """Forward substitutions through one factorization, in program order."""
    (guarded,) = (
        i.outputs[0] for i in program.body if i.op == "guard" and i.inputs[0] is lu.outputs[0]
    )
    return [
        i
        for i in program.body
        if i.op == "solve_triangular" and dict(i.static)["unit"] and i.inputs[0] is guarded
    ]


def block_constant(program, value, near):
    """A fresh real scalar defined just before `near`."""
    (minus,) = [
        i
        for i in program.body
        if i.op == "constant" and dict(i.static)["value"] == -1 and i.outputs[0].dtype == np.float64
    ]
    out = replace(minus.outputs[0])
    ins = replace(
        minus,
        outputs=(out,),
        static=tuple((k, value if k == "value" else v) for k, v in minus.static),
    )
    return insert_before(program, near, ins), out


def block_answer_blocks(p):
    """The two row blocks concatenated into the returned solution."""
    record = p.results[0]
    where = producer_of(p, record.value)
    guarded = producer_of(p, where.inputs[1])
    raw = producer_of(p, guarded.inputs[0]).inputs[0]
    return producer_of(p, raw)


def _swapped_factor(p):
    """The interior substitution reads the pivot factors of the same shape."""
    lu_pivot, lu_schur = block_lus(p)
    (interior,) = block_uses(p, lu_schur)
    guarded = block_uses(p, lu_pivot)[0].inputs[0]
    return edit_instruction(p, interior, inputs=(guarded, interior.inputs[1]))


def _wrong_rows(p):
    """Gather the interior RHS with the row map of the other factorization."""
    lu_pivot, lu_schur = block_lus(p)
    (interior,) = block_uses(p, lu_schur)
    gather = producer_of(p, interior.inputs[1])
    rows = next(
        i for i in p.body if i.op == "pivots_to_permutation" and i.inputs[0] is lu_pivot.outputs[1]
    )
    return edit_instruction(p, gather, inputs=(gather.inputs[0], rows.outputs[0]))


def _recomputed(p):
    """The residual acts on a recomputed copy of a returned row block."""
    concat = block_answer_blocks(p)
    action = next(
        i
        for i in p.body
        if i.op == "matmul"
        and producer_of(p, i.inputs[1]).op == "getitem"
        and producer_of(p, i.inputs[1]).inputs == concat.outputs
    )
    piece = producer_of(p, action.inputs[1])
    start, _stop = (int(x) for x in dict(piece.static)["index"][0][1:3])
    block = concat.inputs[0] if start == 0 else concat.inputs[1]
    original = producer_of(p, block)
    clone = replace(block)
    p = insert_before(p, action, replace(original, outputs=(clone,)))
    return edit_instruction(p, action, inputs=(action.inputs[0], clone))


def _stale(p):
    """Factor the Schur complement before its coupling update."""
    _, lu_schur = block_lus(p)
    (schur,) = lu_schur.inputs
    stale = next(x for x in producer_of(p, schur).inputs if producer_of(p, x).op == "matmul")
    return edit_instruction(p, lu_schur, inputs=(stale,))


def _record_status(p):
    """Expose the Schur factor under the pivot checks only."""
    record, *rest = p.results
    last = rest[-1]
    return replace(p, results=(record, *rest[:-1], replace(last, status=rest[2].status)))


def _record_value(p):
    """Swap the recorded Schur complement for the pivot block."""
    lu_pivot, _ = block_lus(p)
    record, *rest = p.results
    rest[2] = replace(rest[2], value=lu_pivot.inputs[0])
    return replace(p, results=(record, *rest))


def _guard_status(p):
    """Guard the interior solution with a duplicate of the pivot status."""
    lu_pivot, lu_schur = block_lus(p)
    (interior,) = block_uses(p, lu_schur)
    back = next(
        i for i in p.body if i.op == "solve_triangular" and i.inputs[1] is interior.outputs[0]
    )
    guard = next(i for i in p.body if i.op == "guard" and i.inputs[0] is back.outputs[0])
    statuses = list(guard.inputs[1:])
    statuses[-1] = statuses[0]
    return edit_instruction(p, guard, inputs=(guard.inputs[0], *statuses))


BLOCK_PYTHON_MUTATIONS = {
    "swapped_factor": _swapped_factor,
    "wrong_rows": _wrong_rows,
    "recomputed": _recomputed,
    "stale": _stale,
    "record_status": _record_status,
    "record_value": _record_value,
    "guard_status": _guard_status,
}


def _static(ins, **changes):
    return tuple((k, changes.get(k, v)) for k, v in ins.static)


def _eye_size(p):
    """Execute a 3 × 3 identity where the registers declare 2 × 2."""
    (eye,) = (i for i in p.body if i.op == "eye")
    return edit_instruction(p, eye, static=_static(eye, n=3))


def _zeros_shape(p):
    """Execute a 3 × 3 zero block where the registers declare 2 × 3."""
    zeros = next(i for i in p.body if i.op == "zeros")
    return edit_instruction(p, zeros, static=_static(zeros, shape=(3, 3)))


def _slice_float(p):
    """Start the first RHS row block at 0.5 instead of 0."""
    rows = next(i for i in p.body if i.op == "getitem" and i.inputs == (p.inputs[-1],))
    ((kind, _, stop, step),) = dict(rows.static)["index"]
    return edit_instruction(p, rows, static=_static(rows, index=((kind, 0.5, stop, step),)))


def _loose(op, key, convert, pick=lambda program, ins: True):
    """Replace one static argument with a value of another type that compares equal."""

    def mutate(p):
        ins = next(i for i in p.body if i.op == op and key in dict(i.static) and pick(p.body, i))
        old = dict(ins.static)[key]
        static = tuple((k, convert(v) if k == key else v) for k, v in ins.static)
        new = replace(ins, static=static)
        assert new == ins and repr(dict(new.static)[key]) != repr(old)
        return replace(p, body=tuple(new if i is ins else i for i in p.body))

    return mutate


def _read_by(reader):
    """A constant read only by `reader`, such as the threshold of a predicate."""

    def pick(body, ins):
        (out,) = ins.outputs
        return {i.op for i in body if out in i.inputs} == {reader}

    return pick


BLOCK_STATIC_MUTATIONS = {
    "eye_size": _eye_size,
    "zeros_shape": _zeros_shape,
    "slice_float": _slice_float,
    "axis_float": _loose("concatenate", "axis", float),
    "axis_bool": _loose("concatenate", "axis", bool),
    "max_axis_float": _loose("max", "axis", float),
    "max_axis_bool": _loose("max", "axis", bool),
    "all_axis_float": _loose("all", "axis", lambda axes: tuple(map(float, axes))),
    "predicate_dtype": _loose("constant", "dtype", lambda dtype: None, _read_by("ge")),
}


def woodbury_case():
    d = np.ones(6)
    u = np.eye(6, 2)
    w = np.array([[-1.0, 1.0, 1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    b = np.arange(12.0).reshape(6, 2)
    return d, u, w, b


def woodbury_solve(d, u, w, b):
    return stx.solve(stx.diag(d) + stx.dense(u) @ stx.dense(w), b)


def woodbury_plan():
    return stx.plan(woodbury_solve(*woodbury_case()), limits=WOODBURY_LIMIT)


def woodbury_wrong_sign(program):
    (minus,) = [
        i
        for i in program.body
        if i.op == "constant"
        and dict(i.static)["value"] == -1
        and np.issubdtype(i.outputs[0].dtype, np.floating)
    ]
    return edit_instruction(
        program, minus, static=tuple((k, 1 if k == "value" else v) for k, v in minus.static)
    )


def woodbury_mutations(p):
    yield "correction", woodbury_wrong_sign(p)
    lu = next(i for i in p.body if i.op == "lu")
    gather = next(i for i in p.body if i.op == "gather")
    assert lu.inputs[0].shape[0].value == gather.inputs[0].shape[1].value
    changed = edit_instruction(p, lu, inputs=(gather.inputs[0],))
    yield "exchanged", edit_instruction(changed, gather, inputs=(lu.inputs[0], gather.inputs[1]))
    multiply = [i for i in p.body if i.op == "matmul" and i.inputs[0] is p.inputs[1]][-1]
    yield "residual", edit_instruction(p, multiply, inputs=(p.inputs[-1], multiply.inputs[1]))
    first, last = [i for i in p.body if i.op == "eq" and i.inputs[0].per_column]
    yield "mask", edit_instruction(p, last, inputs=first.inputs)
    record, *retained = p.results
    yield "reported", replace(p, results=(replace(record, status=first.inputs[0]), *retained))
