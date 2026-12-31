"""Share each LU witness across the substitutions of a 2 × 2 block elimination."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from support.lean_ir_controls import (
    BLOCK_LIMIT as LIMIT,
)
from support.lean_ir_controls import (
    BLOCK_PYTHON_MUTATIONS as PYTHON_MUTATIONS,
)
from support.lean_ir_controls import (
    BLOCK_STATIC_MUTATIONS as STATIC_MUTATIONS,
)
from support.lean_ir_controls import (
    block_answer_blocks as _answer_blocks,
)
from support.lean_ir_controls import (
    block_arrays as _arrays,
)
from support.lean_ir_controls import (
    block_constant as _constant,
)
from support.lean_ir_controls import (
    block_lus as _lus,
)
from support.lean_ir_controls import (
    block_plan as _plan,
)
from support.lean_ir_controls import (
    block_query as _query,
)
from support.lean_ir_controls import (
    block_uses as _uses,
)
from support.lean_ir_controls import (
    edit_instruction as _edit,
)
from support.lean_ir_controls import (
    producer_of as _producer,
)

import structax as stx
from structax.errors import Unsupported
from structax.interop import lean
from structax.interop.lean import _block, _checked, _woodbury
from structax.planner.verification import ProofRejected

ROOT = Path(__file__).resolve().parents[2] / "lean"


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


def _alter(plan, program):
    return replace(plan, _assembled=replace(plan._assembled, program=program))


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
