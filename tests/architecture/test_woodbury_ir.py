"""Cross the actual LU boundary, including the gather, residual and failure gates."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax.errors import Unsupported
from structax.interop import lean
from structax.interop.lean import _checked, _woodbury
from structax.planner.verification import ProofRejected

ROOT = Path(__file__).resolve().parents[2] / "lean"
LIMIT = stx.Limits(max_dense_entries=4)


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


def _case():
    d = np.ones(6)
    u = np.eye(6, 2)
    w = np.array([[-1.0, 1.0, 1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    b = np.arange(12.0).reshape(6, 2)
    return d, u, w, b


def _solve(d, u, w, b):
    return stx.solve(stx.diag(d) + stx.dense(u) @ stx.dense(w), b)


def _plan():
    return stx.plan(_solve(*_case()), limits=LIMIT)


def _alter(plan, program):
    return replace(plan, _assembled=replace(plan._assembled, program=program))


def _edit(program, ins, **changes):
    new = replace(ins, **changes)
    assert new != ins and any(i is ins for i in program.body)
    return replace(program, body=tuple(new if i is ins else i for i in program.body))


@pytest.mark.slow
def test_pivoted_example_and_column_failures(lean_library, monkeypatch):
    monkeypatch.chdir(ROOT.parent)
    page = ROOT.parent / "docs/concepts/lean-proofs.md"
    block = page.read_text().split("## Checking a Woodbury solve", 1)[1]
    scope = {}
    exec(compile(block.split("```py\n", 1)[1].split("```", 1)[0], str(page), "exec"), scope)
    checked = scope["checked"]
    assert isinstance(checked, lean.CheckedWoodburySolve)
    assert "Woodbury.sound query program (by decide +kernel)" in checked.source
    d, u, w, b = (scope[k] for k in ("d", "u", "w", "b"))
    np.testing.assert_array_equal(np.eye(2) + w @ (u / d[:, None]), [[0, 1], [2, 1]])
    ops = [ins.op for ins in checked._program.body]
    assert ops.count("lu") == 1 and ops.count("solve_triangular") == 2
    assert ops.count("gather") == 1
    calls = []
    execute = _woodbury.run

    def observe(program, arrays, backend):
        calls.append(program)
        return execute(program, arrays, backend)

    monkeypatch.setattr(_woodbury, "run", observe)
    b[0, 1] = np.nan
    with np.errstate(invalid="ignore"):
        out = checked.results(_solve(d, u, w, b))
    assert len(calls) == 1 and calls[0] is checked._program
    assert out.status_axes == ("column",)
    np.testing.assert_array_equal(out.status, [0, 2, 0])
    assert np.isnan(out.value[:, 1]).all()
    np.testing.assert_array_equal((np.diag(d) + u @ w) @ out.value[:, ::2], b[:, ::2])
    np.testing.assert_array_equal(out.diagnostics.residual_norm[::2], 0)
    np.testing.assert_array_equal(out.diagnostics.backward_error[::2], 0)
    b[0, 1] = 1.0
    # This core is exactly singular although both update factors have full rank.
    w[:] = -u.T
    singular = checked.results(_solve(d, u, w, b))
    np.testing.assert_array_equal(singular.status, [2, 2, 2])
    assert np.isnan(singular.value).all()
    # Here the full system is invertible, but the chosen diagonal pivot fails.
    w[:] = u.T
    d[0] = 0
    assert np.linalg.det(np.diag(d) + u @ w) != 0
    invalid = checked.results(_solve(d, u, w, b))
    np.testing.assert_array_equal(invalid.status, [2, 2, 2])
    assert np.isnan(invalid.value).all()


@pytest.mark.slow
def test_shared_transpose_after_reload(lean_library, tmp_path):
    rng = np.random.default_rng(123)
    d = np.arange(1, 14, dtype=np.float32)
    u = rng.normal(size=(13, 2)).astype(np.float32) / 8
    b = rng.normal(size=(13, 3)).astype(np.float32)
    q = stx.solve(stx.diag(d) + stx.low_rank(u), b)
    path = tmp_path / "plan.json"
    stx.serialization.save_plan(stx.plan(q, limits=LIMIT), path)
    restored = stx.serialization.load_plan(path)
    checked = lean.CheckedWoodburySolve(restored, lean_root=ROOT)
    assert checked.source.count(".bind (.trans") == 1
    d[1] = 4
    out = checked.results(stx.solve(stx.diag(d) + stx.low_rank(u), b))
    assert out.value.dtype == np.float32
    reference = np.linalg.solve(np.diag(d.astype(float)) + u.astype(float) @ u.T, b)
    np.testing.assert_allclose(out.value, reference, atol=2e-7, rtol=6e-7)
    np.testing.assert_array_equal(out.status, [0, 0, 0])
    with pytest.raises(ValueError, match="query differs"):
        checked.results(stx.solve(stx.diag(d) + stx.dense(u) @ stx.dense(u.copy()).T, b))
    object.__setattr__(checked, "_program", _wrong_sign(checked._program))
    with pytest.raises(ValueError, match="changed"):
        checked.results(q)


def _wrong_sign(program):
    (minus,) = [i for i in program.body if i.op == "constant" and dict(i.static)["value"] == -1]
    return _edit(
        program, minus, static=tuple((k, 1 if k == "value" else v) for k, v in minus.static)
    )


def _mutations(p):
    yield "correction", _wrong_sign(p)
    lu = next(i for i in p.body if i.op == "lu")
    gather = next(i for i in p.body if i.op == "gather")
    assert lu.inputs[0].shape[0].value == gather.inputs[0].shape[1].value
    # The two kernel operands have the same size, but different meanings.
    changed = _edit(p, lu, inputs=(gather.inputs[0],))
    yield "exchanged", _edit(changed, gather, inputs=(lu.inputs[0], gather.inputs[1]))
    # Use B instead of U on the left of the residual action. Same shape, wrong map.
    multiply = [i for i in p.body if i.op == "matmul" and i.inputs[0] is p.inputs[1]][-1]
    yield "residual", _edit(p, multiply, inputs=(p.inputs[-1], multiply.inputs[1]))
    first, last = [i for i in p.body if i.op == "eq" and i.inputs[0].per_column]
    yield "mask", _edit(p, last, inputs=first.inputs)
    # The finite test still reaches the guard and the mask, but not the public status.
    record, *retained = p.results
    yield "reported", replace(p, results=(replace(record, status=first.inputs[0]), *retained))


@pytest.mark.slow
def test_lean_refuses_well_typed_woodbury_mutations(lean_library):
    plan = _plan()
    bodies = [
        "import Structax.IR.Woodbury\nimport Lean\n",
        'run_cmd IO.println s!"ready with Lean {Lean.versionString}"\n',
    ]
    altered = dict(_mutations(plan._program))
    assert set(altered) == {"correction", "exchanged", "residual", "mask", "reported"}
    for name, program in {"baseline": plan._program, **altered}.items():
        _checked._bindings(program, lean.CheckedWoodburySolve._primitives)
        source = _woodbury._source(plan._layout, program)
        body = source.split("open Structax.IR\n", 1)[1].split("theorem checked", 1)[0]
        decision = str(name == "baseline").lower()
        bodies.append(f"""
namespace Case_{name}
open Structax.IR
{body}
example : Woodbury.check query program = {decision} := by decide +kernel
end Case_{name}
""")
    _checked._check("".join(bodies) + _checked._CONFIRM, ROOT, 120)
    wrong = _alter(plan, altered["correction"])
    with pytest.raises(ProofRejected, match="Woodbury.check query program"):
        lean.CheckedWoodburySolve(wrong, lean_root=ROOT)


@pytest.mark.parametrize(
    "fault",
    [
        "permutation",
        "triangular",
        "diagonal",
        "diagnostic",
        "threshold",
        "sentinel",
        "finite",
        "pivot",
        "residual_input",
        "recomputed",
        "columns",
    ],
)
def test_malformed_solve_cannot_reach_checker(fault, monkeypatch):
    plan = _plan()
    p = plan._program
    record, *other = p.results

    def first(name):
        return next(i for i in p.body if i.op == name)

    if fault == "permutation":
        i = first("gather")
        bad = _edit(p, i, inputs=(i.inputs[0], first("lu").outputs[1]))
    elif fault == "triangular":
        i = first("solve_triangular")
        bad = _edit(p, i, static=tuple((k, False if k == "unit" else v) for k, v in i.static))
    elif fault == "diagonal":
        bad = _edit(p, first("getitem"), static=(("index", (None, ("slice", None, None, None))),))
    elif fault == "diagnostic":
        values = dict(record.diagnostics)
        values["rhs_norm"] = values["residual_norm"]
        bad = replace(p, results=(replace(record, diagnostics=tuple(values.items())), *other))
    elif fault == "threshold":
        bound = first("le").inputs[1]
        i = next(i for i in p.body if bound in i.outputs)
        bad = _edit(p, i, static=tuple((k, 1 if k == "value" else v) for k, v in i.static))
    elif fault == "sentinel":
        i = next(i for i in p.body if record.value in i.outputs)
        bad = _edit(p, i, inputs=(*i.inputs[:2], first("constant").outputs[0]))
    elif fault == "finite":
        i = [i for i in p.body if i.op == "isfinite"][-1]
        bad = _edit(p, i, inputs=(p.inputs[-1],))
    elif fault == "pivot":
        i = first("gt")
        bad = _edit(p, i, inputs=i.inputs[::-1])
    elif fault == "recomputed":
        # Recomputing an equal expression loses the identity of the returned value.
        action = [i for i in p.body if i.op == "matmul" and i.inputs[0] is p.inputs[2]][-1]
        (x,) = action.inputs[1:]
        answer = next(i for i in p.body if x in i.outputs)
        clone = replace(x)
        duplicate = replace(answer, outputs=(clone,))
        offset = p.body.index(action)
        extended = replace(p, body=(*p.body[:offset], duplicate, *p.body[offset:]))
        bad = _edit(extended, action, inputs=(action.inputs[0], clone))
    elif fault == "residual_input":
        i = first("sub")
        bad = _edit(p, i, inputs=(i.inputs[0], i.inputs[0]))
    else:
        i = [i for i in p.body if i.op == "all"][-1]
        bad = _edit(p, i, static=(("axis", (1,)),))

    def unexpected(*args):
        pytest.fail("a broken kernel binding reached Lean")

    monkeypatch.setattr(_checked, "_check", unexpected)
    match = "returned solve register" if fault == "recomputed" else None
    with pytest.raises(Unsupported, match=match):
        lean.CheckedWoodburySolve(_alter(plan, bad), lean_root=ROOT)


@pytest.mark.slow
def test_kernel_contracts_imply_the_original_column_equation(lean_library):
    # Spell out the coefficient and the *local* LU hypotheses directly. A failed
    # column below also has to typecheck with no nonsingularity or LU assumptions.
    d, u, w, b = np.ones(8), np.ones((8, 2)), np.ones((2, 8)), np.ones((8, 3))
    plan = stx.plan(_solve(d, u, w, b), limits=LIMIT)
    source = _woodbury._source(plan._layout, plan._program)
    statement = """
open scoped Matrix
example (d : Fin 8 → ℝ) (u : Mat 8 2 ℝ) (v : Mat 2 8 ℝ) (b : Mat 8 3 ℝ)
    (w : PivotedSolve 2 3 ℝ) (j : Fin 3)
    (hd : ∀ i, d i ≠ 0)
    (hlu : w.Contracts (1 + v * (Matrix.diagonal (fun i => (d i)⁻¹) * u))
      (v * (Matrix.diagonal (fun i => (d i)⁻¹) * b)) j) :
    let ρ : Env (Val ℝ) inputs :=
      Env.bind (s := ⟨8, none⟩)
        (Env.bind (s := rect 8 2) (Env.bind (s := rect 2 8)
          (Env.bind (s := rect 8 3) (fun r => nomatch r) b) v) u)
        (Matrix.of fun i _ => d i)
    let env : Env (Val ℝ) finished := finalEnv query program ρ w
    (Matrix.diagonal d + u * v) * col (env program.answer) j = col b j ∧
    col (env program.reapplied) j = col b j := by
  intro ρ env
  let t : Tests := ⟨true, true, true, true, true⟩
  have h := checked ρ w t j (fun _ => ⟨hd, hlu⟩)
  exact h.2.2.2 (h.2.1.trans rfl)

example (ρ : Env (Val ℝ) inputs) (w : PivotedSolve 2 3 ℝ) (j : Fin 3) :
    let t : Tests := ⟨true, true, true, false, true⟩
    program.gates.status t = 2 ∧ program.gates.mask t = 2 := by
  intro t
  have h := checked ρ w t j (fun impossible => by contradiction)
  exact ⟨h.2.1, h.2.2.1⟩
"""
    _checked._check(source + statement + _checked._audit("checked") + _checked._CONFIRM, ROOT, 120)
