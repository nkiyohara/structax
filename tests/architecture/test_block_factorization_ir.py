"""Share each LU witness across the substitutions of a 2 × 2 block elimination."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax.errors import Unsupported
from structax.interop import lean
from structax.interop.lean import _block, _checked, _woodbury
from structax.planner.verification import ProofRejected

ROOT = Path(__file__).resolve().parents[2] / "lean"
LIMIT = stx.Limits(max_dense_entries=16)


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


def _arrays(p, q, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((p, p)) + 4 * np.eye(p)
    b = rng.standard_normal((p, q))
    c = rng.standard_normal((q, p))
    d = rng.standard_normal((q, q)) + 4 * np.eye(q)
    return a, b, c, d, rng.standard_normal((p + q, 3))


def _query(a, b, c, d, rhs):
    blocks = ((stx.dense(a), stx.dense(b)), (stx.dense(c), stx.dense(d)))
    return stx.solve(stx.block(blocks), rhs)


def _plan(p, q):
    return stx.plan(_query(*_arrays(p, q)), limits=LIMIT)


def _alter(plan, program):
    return replace(plan, _assembled=replace(plan._assembled, program=program))


def _edit(program, ins, **changes):
    new = replace(ins, **changes)
    assert new != ins and any(i is ins for i in program.body)
    return replace(program, body=tuple(new if i is ins else i for i in program.body))


def _producer(program, v):
    return next(i for i in program.body if v in i.outputs)


def _lus(program):
    pivot, schur = (i for i in program.body if i.op == "lu")
    return pivot, schur


def _uses(program, lu):
    """Forward substitutions through one factorization, in program order."""
    (guarded,) = (
        i.outputs[0] for i in program.body if i.op == "guard" and i.inputs[0] is lu.outputs[0]
    )
    return [
        i
        for i in program.body
        if i.op == "solve_triangular" and dict(i.static)["unit"] and i.inputs[0] is guarded
    ]


def _insert(program, before, ins):
    offset = program.body.index(before)
    return replace(program, body=(*program.body[:offset], ins, *program.body[offset:]))


def _constant(program, value, near):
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
    return _insert(program, near, ins), out


@pytest.mark.parametrize(
    ("p", "q", "orientation"), [(4, 2, "Lower"), (3, 3, "Upper"), (2, 2, "Upper")]
)
def test_lowering_names_the_eliminated_block(p, q, orientation):
    plan = _plan(p, q)
    ops = [i.op for i in plan._program.body]
    assert ops.count("lu") == 2 and ops.count("solve_triangular") == 10
    source = _block._source(plan._layout, plan._program)
    rest, pivot = (p, q) if orientation == "Lower" else (q, p)
    assert f"def plan : Plan inputs finished {rest} {pivot} 3 :=" in source
    assert f"{orientation}.sound query plan (by decide +kernel)" in source
    # The lowering hands each kernel result to Lean as an opaque start slot.
    assert "lu" not in source.split("def plan", 1)[0].split("def program", 1)[1]


def _check(source):
    _checked._check(source + _checked._CONFIRM, _checked._environment(ROOT), 600)


@pytest.mark.slow
@pytest.mark.parametrize(("p", "q"), [(4, 2), (3, 3)])
def test_block_solve_shares_two_factorizations(p, q, lean_library):
    a, b, c, d, rhs = _arrays(p, q)
    plan = _plan(p, q)
    checked = lean.check(plan, lean_root=ROOT, require="exact", timeout=600)
    full = np.block([[a, b], [c, d]])
    out = checked.results(_query(a, b, c, d, rhs))
    np.testing.assert_array_equal(out.status, [0, 0, 0])
    np.testing.assert_allclose(full @ out.value, rhs, atol=1e-12)
    # Positive control: clean new values run the frozen program, and a fresh
    # check of a plan for the new values accepts the same certificate.
    a2, b2, c2, d2, rhs2 = _arrays(p, q, seed=7)
    changed = checked.results(_query(a2, b2, c2, d2, rhs2))
    np.testing.assert_array_equal(changed.status, [0, 0, 0])
    np.testing.assert_allclose(np.block([[a2, b2], [c2, d2]]) @ changed.value, rhs2, atol=1e-12)
    assert not np.allclose(changed.value, out.value)
    fresh = stx.plan(_query(a2, b2, c2, d2, rhs2), limits=LIMIT)
    again = lean.check(fresh, lean_root=ROOT, require="exact", timeout=600)
    assert again.source == checked.source and again.fingerprint == checked.fingerprint
    # A failed column keeps its own status and mask.
    rhs2[0, 1] = np.nan
    with np.errstate(invalid="ignore"):
        failed = checked.results(_query(a2, b2, c2, d2, rhs2))
    np.testing.assert_array_equal(failed.status, [0, 2, 0])
    assert np.isnan(failed.value[:, 1]).all() and np.isfinite(failed.value[:, ::2]).all()


def _schur_sign(p):
    """Add the coupling term to the Schur complement instead of subtracting it."""
    lu_pivot, lu_schur = _lus(p)
    (schur,) = lu_schur.inputs
    add = _producer(p, schur)
    term = next(x for x in add.inputs if _producer(p, x).op == "mul")
    scale = _producer(p, term)
    p, one = _constant(p, 1, scale)
    scale = _producer(p, term)
    return _edit(p, scale, inputs=(one, scale.inputs[1]))


def _answer_blocks(p):
    """The two row blocks concatenated into the returned solution."""
    record = p.results[0]
    where = _producer(p, record.value)
    guarded = _producer(p, where.inputs[1])
    raw = _producer(p, guarded.inputs[0]).inputs[0]
    return _producer(p, raw)


def _substituted(p):
    """Return the interior RHS in place of the interior solution."""
    lu_pivot, lu_schur = _lus(p)
    (interior,) = _uses(p, lu_schur)
    projected = _producer(p, interior.inputs[1]).inputs[0]
    concat = _answer_blocks(p)
    padded = next(
        _producer(p, x)
        for x in concat.inputs
        if any(_producer(p, y).op == "zeros" for y in _producer(p, x).inputs)
    )
    zero = next(y for y in padded.inputs if _producer(p, y).op == "zeros")
    inputs = tuple(y if y is zero else projected for y in padded.inputs)
    return _edit(p, padded, inputs=inputs)


def _exchanged_block(p):
    """Factor the other diagonal block of the same shape."""
    lu_pivot, _ = _lus(p)
    (core,) = lu_pivot.inputs
    other = p.inputs[3] if core is p.inputs[0] else p.inputs[0]
    return _edit(p, lu_pivot, inputs=(other,))


def _reported(p):
    record, *rest = p.results
    prior = next(i for i in p.body if i.op == "eq" and i.inputs[0].per_column).inputs[0]
    return replace(p, results=(replace(record, status=prior), *rest))


def _mask(p):
    first, last = [i for i in p.body if i.op == "eq" and i.inputs[0].per_column]
    return _edit(p, last, inputs=first.inputs)


LEAN_MUTATIONS = {
    "schur_sign": _schur_sign,
    "substituted": _substituted,
    "exchanged_block": _exchanged_block,
    "reported": _reported,
    "mask": _mask,
}


@pytest.mark.slow
def test_lean_refuses_well_typed_block_mutations(lean_library):
    # Equal block sizes: every exchanged operand still has the right shape.
    plan = _plan(3, 3)
    cases = [
        "import Structax.IR.Block\nimport Lean\n",
        'run_cmd IO.println s!"ready with Lean {Lean.versionString}"\n',
    ]
    for name, mutate in {"baseline": None, **LEAN_MUTATIONS}.items():
        program = plan._program if mutate is None else mutate(plan._program)
        _checked._bindings(program, _block.CheckedBlockSolve._primitives)
        source = _block._source(plan._layout, program)
        body = source.split("open Structax.IR.Block\n", 1)[1].split("theorem checked", 1)[0]
        side = "Lower" if "Lower.sound" in source else "Upper"
        decision = str(mutate is None).lower()
        cases.append(f"""
namespace Case_{name}
open Structax.IR Structax.IR.Block
{body}
example : {side}.check query plan = {decision} := by decide +kernel
end Case_{name}
""")
    _check("".join(cases))
    with pytest.raises(ProofRejected, match="check query plan"):
        lean.check(_alter(plan, _schur_sign(plan._program)), lean_root=ROOT, require="exact")


def _swapped_factor(p):
    """The interior substitution reads the pivot factors of the same shape."""
    lu_pivot, lu_schur = _lus(p)
    (interior,) = _uses(p, lu_schur)
    guarded = _uses(p, lu_pivot)[0].inputs[0]
    return _edit(p, interior, inputs=(guarded, interior.inputs[1]))


def _wrong_rows(p):
    """Gather the interior RHS with the row map of the other factorization."""
    lu_pivot, lu_schur = _lus(p)
    (interior,) = _uses(p, lu_schur)
    gather = _producer(p, interior.inputs[1])
    rows = next(
        i for i in p.body if i.op == "pivots_to_permutation" and i.inputs[0] is lu_pivot.outputs[1]
    )
    return _edit(p, gather, inputs=(gather.inputs[0], rows.outputs[0]))


def _recomputed(p):
    """The residual acts on a recomputed copy of a returned row block."""
    concat = _answer_blocks(p)
    action = next(
        i
        for i in p.body
        if i.op == "matmul"
        and _producer(p, i.inputs[1]).op == "getitem"
        and _producer(p, i.inputs[1]).inputs == concat.outputs
    )
    piece = _producer(p, action.inputs[1])
    start, stop = (int(x) for x in dict(piece.static)["index"][0][1:3])
    block = concat.inputs[0] if start == 0 else concat.inputs[1]
    original = _producer(p, block)
    clone = replace(block)
    p = _insert(p, action, replace(original, outputs=(clone,)))
    return _edit(p, action, inputs=(action.inputs[0], clone))


def _stale(p):
    """Factor the Schur complement before its coupling update."""
    _, lu_schur = _lus(p)
    (schur,) = lu_schur.inputs
    stale = next(x for x in _producer(p, schur).inputs if _producer(p, x).op == "matmul")
    return _edit(p, lu_schur, inputs=(stale,))


def _record_status(p):
    """Expose the Schur factor under the pivot checks only."""
    record, *rest = p.results
    last = rest[-1]
    return replace(p, results=(record, *rest[:-1], replace(last, status=rest[2].status)))


def _record_value(p):
    """Swap the recorded Schur complement for the pivot block."""
    lu_pivot, _ = _lus(p)
    record, *rest = p.results
    rest[2] = replace(rest[2], value=lu_pivot.inputs[0])
    return replace(p, results=(record, *rest))


def _guard_status(p):
    """Guard the interior solution with a duplicate of the pivot status."""
    lu_pivot, lu_schur = _lus(p)
    (interior,) = _uses(p, lu_schur)
    back = next(
        i for i in p.body if i.op == "solve_triangular" and i.inputs[1] is interior.outputs[0]
    )
    guard = next(i for i in p.body if i.op == "guard" and i.inputs[0] is back.outputs[0])
    statuses = list(guard.inputs[1:])
    statuses[-1] = statuses[0]
    return _edit(p, guard, inputs=(guard.inputs[0], *statuses))


PYTHON_MUTATIONS = {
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
    return _edit(p, eye, static=_static(eye, n=3))


def _zeros_shape(p):
    """Execute a 3 × 3 zero block where the registers declare 2 × 3."""
    zeros = next(i for i in p.body if i.op == "zeros")
    return _edit(p, zeros, static=_static(zeros, shape=(3, 3)))


def _slice_float(p):
    """Start the first RHS row block at 0.5 instead of 0."""
    rows = next(i for i in p.body if i.op == "getitem" and i.inputs == (p.inputs[-1],))
    ((kind, _, stop, step),) = dict(rows.static)["index"]
    return _edit(p, rows, static=_static(rows, index=((kind, 0.5, stop, step),)))


def _loose(op, key, convert, pick=lambda program, ins: True):
    """Replace one static argument with a value of another type that compares equal.

    `_edit` cannot express this: 0.0 == 0, False == 0, (0.0,) == (0,) and
    dtype("float64") == None, so the edited call compares equal to the
    original. Replace the static pair directly.
    """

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


# Static arguments decide what the kernels execute. Declared shapes alone cannot.
STATIC_MUTATIONS = {
    "eye_size": _eye_size,
    "zeros_shape": _zeros_shape,
    "slice_float": _slice_float,
    "axis_float": _loose("concatenate", "axis", float),
    "axis_bool": _loose("concatenate", "axis", bool),
    # Numerical predicates match their pattern call by call.
    "max_axis_float": _loose("max", "axis", float),
    "max_axis_bool": _loose("max", "axis", bool),
    "all_axis_float": _loose("all", "axis", lambda axes: tuple(map(float, axes))),
    "predicate_dtype": _loose("constant", "dtype", lambda dtype: None, _read_by("ge")),
}


@pytest.mark.parametrize("fault", sorted(PYTHON_MUTATIONS) + sorted(STATIC_MUTATIONS))
def test_malformed_block_solve_cannot_reach_checker(fault, monkeypatch):
    # Equal 2 + 2 blocks keep every mutated static argument well typed for 3 columns.
    plan = _plan(2, 2) if fault in STATIC_MUTATIONS else _plan(3, 3)
    assert "theorem checked" in _block._source(plan._layout, plan._program)
    bad = {**PYTHON_MUTATIONS, **STATIC_MUTATIONS}[fault](plan._program)

    def unexpected(*args):
        pytest.fail("a broken kernel binding reached Lean")

    monkeypatch.setattr(_checked, "_check", unexpected)
    match = {
        "recomputed": "reads the returned register",
        "eye_size": "integer static size|identity of the remaining block",
        "zeros_shape": "conforming zero blocks",
        "slice_float": "integer static size",
        "axis_float": "concatenate",
        "axis_bool": "concatenate",
        "max_axis_float": "max",
        "max_axis_bool": "max",
        "all_axis_float": "all",
        "predicate_dtype": "constant",
    }.get(fault)
    with pytest.raises((Unsupported, ValueError), match=match):
        lean.check(_alter(plan, bad), lean_root=ROOT, require="exact")


@pytest.mark.slow
def test_kernel_equations_imply_the_original_block_equation(lean_library):
    # State the coefficient through Mathlib's fromBlocks and read the answer with
    # Program.run. Only factor and substitution equations are supplied.
    plan = _plan(4, 2)
    source = _block._source(plan._layout, plan._program)
    statement = """
open scoped Matrix
example (σ : Env (Val ℝ) start) (f : Witness 4 2 ℝ) (t : Observations 3) (j : Fin 3)
    (base : Lower.Base query plan σ) (h : plan.Premises σ f j)
    (ok : code plan.wires.status (t.column j) = 0) :
    let a : Mat 4 4 ℝ := σ (skip extra (reg inputs 0))
    let b : Mat 4 2 ℝ := σ (skip extra (reg inputs 1))
    let c : Mat 2 4 ℝ := σ (skip extra (reg inputs 2))
    let d : Mat 2 2 ℝ := σ (skip extra (reg inputs 3))
    let r : Mat (4 + 2) 3 ℝ := σ (skip extra (reg inputs 4))
    let x : Mat (4 + 2) 3 ℝ :=
      Block.stack (plan.program.run σ plan.other) (plan.program.run σ plan.pivotRows)
    (Matrix.fromBlocks a b c d).submatrix finSumFinEquiv.symm finSumFinEquiv.symm * col x j =
      col r j :=
  ((checked σ f t j base fun _ => h).2 ok).1

"""
    _check(source + statement + _checked._audit("checked"))


@pytest.mark.slow
@pytest.mark.parametrize("joint", [False, True], ids=["solve", "pair"])
def test_woodbury_consumes_the_shared_factorization(joint, lean_library):
    # The existing Woodbury programs, unchanged, through one factorization witness.
    d = np.arange(1.0, 9.0)
    u = np.eye(8, 2)
    w = np.zeros((2, 8))
    w[:, :2] = [[2, 2], [2, 5]]
    b = np.arange(24.0).reshape(8, 3)
    a = stx.diag(d) + stx.dense(u) @ stx.dense(w)
    if joint:
        a = stx.assume(a, stx.positive_definite)
        query = (stx.solve(a, b), stx.logdet(a))
    else:
        query = stx.solve(a, b)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=4))
    source = _woodbury._source(plan._layout, plan._program, joint=joint)
    source = source.replace(
        "import Structax.IR.", "import Structax.IR.Factor\nimport Structax.IR.", 1
    )
    if joint:
        statement = """
example (ρ : Env (Val ℝ) inputs) (f : Factorization 2 ℝ) (u v : Substitution 2 3 ℝ)
    (t : Observations 3)
    (hs : ∀ j, code (.finiteSolve :: method.solveSites) (t.column j) = 0 →
      (∀ i, diagonal query ρ i ≠ 0) ∧
      f.Factors (program.prepare.run (initial query ρ) program.core) ∧
      f.Substitutes u (program.prepare.run (initial query ρ) program.projected) j)
    (hd : code (.finiteLog :: method.logSites) t.scalar = 0 →
      FactorSpec method query program ρ (f.use u))
    (ok : code program.gates.logdet.status t.scalar = 0) :
    program.gates.magnitude.eval (diagonal query ρ) (f.use v) =
      Real.log (coefficient query ρ).det :=
  (Joint.shared method query program (by decide +kernel) ρ f u t hs hd).2 v ok
"""
    else:
        statement = """
example {K : Type} [RCLike K] (ρ : Env (Val K) inputs) (f : Factorization 2 K)
    (u : Substitution 2 3 K) (t : Tests) (j : Fin 3)
    (h : t.code = 0 → (∀ i, diagonal query ρ i ≠ 0) ∧
      f.Factors (program.prepare.run (initial query ρ) program.core) ∧
      f.Substitutes u (program.prepare.run (initial query ρ) program.projected) j) :
    Woodbury.Agrees query program ρ (f.use u) t j :=
  Woodbury.shared query program (by decide +kernel) ρ f u t j h
"""
    _check(source + statement + _checked._audit("checked"))
