"""Cross the actual LU boundary, including the gather, residual and failure gates."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax.errors import Unsupported
from structax.interop import lean
from structax.interop.lean import _checked, _diagonal, _dispatch, _woodbury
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


@pytest.mark.parametrize("update", [False, True], ids=["diagonal", "woodbury"])
def test_large_float32_solve_rejects_a_stale_unit_threshold(update):
    # Broadcast scalar storage to inspect the actual SSA at 8 n ε = 1 cheaply.
    n = 2**20
    a = stx.diag(np.broadcast_to(np.float32(2), (n,)))
    if update:
        u = stx.dense(np.broadcast_to(np.float32(1), (n, 2)))
        w = stx.dense(np.broadcast_to(np.float32(3), (2, n)))
        a = a + u @ w
    rhs = np.broadcast_to(np.float32(4), (n, 2))
    plan = stx.plan(stx.solve(a, rhs), limits=LIMIT)
    program = plan._program
    emit = _woodbury._source if update else _diagonal.solve_source
    assert "theorem checked" in emit(plan._layout, program)

    error = dict(program.results[0].diagnostics)["backward_error"]
    bound = next(i.inputs[1] for i in program.body if i.op == "le" and i.inputs[0] is error)
    literal = next(i for i in program.body if bound in i.outputs)
    # At 8 n ε = 1 the reciprocal budget is 1 + 1/√ε.
    expected = np.float32(1 / (1 + 2**11.5))
    assert dict(literal.static)["value"] == float(expected)
    stale = _edit(
        program, literal, static=tuple((k, 1.0 if k == "value" else v) for k, v in literal.static)
    )
    reason = (
        "constant in the numerical predicate" if update else "backward error and standard tolerance"
    )
    with pytest.raises(Unsupported, match=reason):
        emit(plan._layout, stale)


@pytest.mark.slow
def test_pivoted_example_and_column_failures(lean_library, monkeypatch):
    monkeypatch.chdir(ROOT.parent)
    page = ROOT.parent / "docs/concepts/lean-proofs.md"
    block = page.read_text().split("## Checking a Woodbury solve", 1)[1]
    scope = {}
    exec(compile(block.split("```py\n", 1)[1].split("```", 1)[0], str(page), "exec"), scope)
    checked = scope["checked"]
    assert isinstance(checked._execution, _woodbury.CheckedWoodburySolve)
    assert "Woodbury.sound query program (by decide +kernel)" in checked.source
    d, u, w, b = (scope[k] for k in ("d", "u", "w", "b"))
    np.testing.assert_array_equal(np.eye(2) + w @ (u / d[:, None]), [[0, 1], [2, 1]])
    ops = [ins.op for ins in checked._execution._program.body]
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
    assert len(calls) == 1 and calls[0] is checked._execution._program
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
    checked = lean.check(restored, lean_root=ROOT, require="exact")
    assert checked.source.count(".bind (.trans") == 1
    d[1] = 4
    out = checked.results(stx.solve(stx.diag(d) + stx.low_rank(u), b))
    assert out.value.dtype == np.float32
    reference = np.linalg.solve(np.diag(d.astype(float)) + u.astype(float) @ u.T, b)
    np.testing.assert_allclose(out.value, reference, atol=2e-7, rtol=6e-7)
    np.testing.assert_array_equal(out.status, [0, 0, 0])
    with pytest.raises(ValueError, match="query differs"):
        checked.results(stx.solve(stx.diag(d) + stx.dense(u) @ stx.dense(u.copy()).T, b))
    assert isinstance(checked, _dispatch.Issued)
    object.__setattr__(checked._execution, "_program", _wrong_sign(checked._execution._program))
    with pytest.raises(ValueError, match="changed"):
        checked.results(q)


def _wrong_sign(program):
    # The residual check has an integer −1, a power of two. The sign has the matrix dtype.
    (minus,) = [
        i
        for i in program.body
        if i.op == "constant"
        and dict(i.static)["value"] == -1
        and np.issubdtype(i.outputs[0].dtype, np.floating)
    ]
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
        _checked._bindings(program, _woodbury.CheckedWoodburySolve._primitives)
        source = _woodbury._source(plan._layout, program)
        body = source.split("open Structax.IR\n", 1)[1].split("theorem checked", 1)[0]
        query = body.partition("def start")[0]
        if name == "baseline":
            specification = query
        assert "def query" in query and query == specification
        decision = str(name == "baseline").lower()
        bodies.append(f"""
namespace Case_{name}
open Structax.IR
{body}
example : Woodbury.check query program = {decision} := by decide +kernel
end Case_{name}
""")
    _checked._check("".join(bodies) + _checked._CONFIRM, _checked._environment(ROOT), 120)
    wrong = _alter(plan, altered["correction"])
    with pytest.raises(ProofRejected, match="Woodbury.check query program"):
        lean.check(wrong, lean_root=ROOT, require="exact")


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
        i = first("backward_error_metrics")
        bad = _edit(p, i, inputs=(i.inputs[2], *i.inputs[1:]))
    else:
        i = [i for i in p.body if i.op == "all"][-1]
        bad = _edit(p, i, static=(("axis", (1,)),))

    def unexpected(*args):
        pytest.fail("a broken kernel binding reached Lean")

    monkeypatch.setattr(_checked, "_check", unexpected)
    match = "returned solve register" if fault == "recomputed" else None
    with pytest.raises(Unsupported, match=match):
        lean.check(_alter(plan, bad), lean_root=ROOT, require="exact")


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
    _checked._check(
        source + statement + _checked._audit("checked") + _checked._CONFIRM,
        _checked._environment(ROOT),
        120,
    )


def _pair(d, u, w, b):
    if w is None:
        a = stx.assume(stx.diag(d), stx.positive_definite) + stx.low_rank(u)
    else:
        a = stx.assume(stx.diag(d) + stx.dense(u) @ stx.dense(w), stx.positive_definite)
    return stx.solve(a, b), stx.logdet(a)


def _pair_inputs(chol, dtype=np.float64):
    d = np.arange(1, 9, dtype=dtype)
    b = np.arange(24, dtype=dtype).reshape(8, 3)
    if chol:
        return d, (np.arange(16, dtype=dtype).reshape(8, 2) % 7) / 8, None, b
    # A is positive definite although both the base and the core have negative
    # determinant. Pivoting is necessary to recover the correct sign.
    d[:2] = [-1, 1]
    u = np.eye(8, 2, dtype=dtype)
    w = np.zeros((2, 8), dtype=dtype)
    w[:, :2] = [[2, 2], [2, 5]]
    return d, u, w, b


def _pair_plan(chol):
    return stx.plan(_pair(*_pair_inputs(chol)), limits=LIMIT)


@pytest.mark.slow
@pytest.mark.parametrize("chol", [False, True], ids=["lu", "cholesky"])
def test_pair_rebinds_factors_and_checks_aliases(chol, lean_library):
    d, u, w, b = _pair_inputs(chol)
    queries = _pair(d, u, w, b)
    plan = stx.plan(queries, limits=LIMIT)
    checked = lean.check(plan, lean_root=ROOT, require="exact")
    # Change the coefficient and RHS in the same buffers. The checked program
    # can be reused, but neither the old factors nor old observations can.
    for shift in (0.0, 0.5):
        d += shift
        b += shift
        a = np.diag(d) + u @ (u.T if chol else w)
        solution, logdet = checked.results(queries)
        np.testing.assert_array_equal(solution.status, [0, 0, 0])
        assert logdet.status == 0
        np.testing.assert_allclose(solution.value, np.linalg.solve(a, b), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(logdet.value, np.linalg.slogdet(a)[1], rtol=1e-12, atol=1e-12)

    # A second, currently equal buffer breaks the original sharing contract.
    _, other_logdet = _pair(d, u.copy(), w, b)
    with pytest.raises(ValueError, match="query differs"):
        checked.results((queries[0], other_logdet))


def test_lu_does_not_infer_positive_definiteness_from_determinant_sign():
    d = np.ones(8)
    u = np.eye(8, 2)
    w = -2 * u.T
    a = np.diag(d) + u @ w
    assert np.linalg.slogdet(a)[0] == 1
    assert np.count_nonzero(np.linalg.eigvalsh(a) < 0) == 2
    plan = stx.plan(_pair(d, u, w, np.ones((8, 3))), limits=LIMIT)
    assert ("K", stx.positive_definite) in plan.relied_on
    assert ("K", stx.positive_definite) not in plan.verified


def test_changed_residual_failure_code_is_rejected(monkeypatch):
    plan = _pair_plan(False)
    program = plan._program
    definitions = {v: ins for ins in program.body for v in ins.outputs}
    (residual,) = [
        ins
        for ins in program.body
        if ins.op == "check" and ins.outputs[0].per_column and definitions[ins.inputs[0]].op == "le"
    ]
    assert dict(residual.static)["otherwise"] == 2
    changed = _edit(program, residual, static=(("otherwise", 3),))

    def unexpected(*args):
        pytest.fail("a changed residual failure code reached Lean")

    monkeypatch.setattr(_checked, "_check", unexpected)
    with pytest.raises(Unsupported, match="Expected check with 1 operands"):
        lean.check(_alter(plan, changed), lean_root=ROOT, require="exact")


@pytest.mark.slow
def test_joint_gram_example_and_independent_failures(lean_library, monkeypatch):
    monkeypatch.chdir(ROOT.parent)
    page = ROOT.parent / "docs/concepts/lean-proofs.md"
    block = page.read_text().split("## Checking a Woodbury solve and logdet together", 1)[1]
    scope = {}
    exec(compile(block.split("```py\n", 1)[1].split("```", 1)[0], str(page), "exec"), scope)
    checked = scope["checked"]
    assert isinstance(checked._execution, _woodbury.CheckedWoodburyPair)
    ops = [i.op for i in checked.program().body]
    assert ops.count("cholesky") == 1 and ops.count("solve_triangular") == 2
    assert (
        "lu" not in ops and "Joint.sound method query program (by decide +kernel)" in checked.source
    )
    calls = []
    execute = _woodbury.run

    def observe(program, arrays, backend):
        calls.append(program)
        return execute(program, arrays, backend)

    monkeypatch.setattr(_woodbury, "run", observe)
    d, u, _, b = _pair_inputs(True)
    b[0, 1] = np.nan
    with np.errstate(invalid="ignore"):
        solved, log = checked.results(_pair(d, u, None, b))
    assert len(calls) == 1 and calls[0] is checked._execution._program
    assert solved.status_axes == ("column",) and log.status_axes == ()
    np.testing.assert_array_equal(solved.status, [0, 2, 0])
    np.testing.assert_array_equal(solved.value[:, ::2], scope["solution"].value[:, ::2])
    assert np.isnan(solved.value[:, 1]).all()
    assert log.status == 0 and log.value == scope["logdet"].value
    b[0, 1] = 1
    d[0] = -1
    with np.errstate(invalid="ignore"):
        solved, log = checked.results(_pair(d, u, None, b))
    np.testing.assert_array_equal(solved.status, [3, 3, 3])
    assert log.status == 3 and np.isnan(log.value) and np.isnan(solved.value).all()


@pytest.mark.slow
def test_joint_lu_parity_reversed_after_reload(lean_library, tmp_path):
    d, u, w, b = _pair_inputs(False, np.float32)
    queries = _pair(d, u, w, b)[::-1]
    path = tmp_path / "pair.json"
    stx.serialization.save_plan(stx.plan(queries, limits=LIMIT), path)
    checked = lean.check(stx.serialization.load_plan(path), lean_root=ROOT, require="exact")
    ops = [i.op for i in checked.program().body]
    assert ops.count("lu") == ops.count("permutation_sign") == ops.count("gather") == 1
    assert ops.count("solve_triangular") == 2
    np.testing.assert_array_equal(np.eye(2) + w @ (u / d[:, None]), [[-1, 2], [-2, 6]])
    log, solved = checked.results(queries)
    assert log.status == 0 and solved.value.dtype == log.value.dtype == np.float32
    np.testing.assert_array_equal(solved.status, [0, 0, 0])
    a = np.diag(d.astype(float)) + u @ w
    np.testing.assert_allclose(log.value, np.linalg.slogdet(a)[1], rtol=2e-7)
    np.testing.assert_allclose(solved.value, np.linalg.solve(a, b), rtol=2e-7)
    # The sign check can fail independently of all three successful solves.
    w[1, 1] = 1
    log, solved = checked.results(_pair(d, u, w, b)[::-1])
    a = np.diag(d.astype(float)) + u @ w
    assert np.linalg.det(a) < 0 and log.status == 3 and np.isnan(log.value)
    np.testing.assert_array_equal(solved.status, [0, 0, 0])
    np.testing.assert_allclose(solved.value, np.linalg.solve(a, b), rtol=2e-7)
    with pytest.raises(ValueError, match="query differs"):
        checked.results(_pair(d, u, w, b))
    # A singular core fails both paths, even with a nonsingular base.
    w[1, 1] = 3
    with np.errstate(divide="ignore", invalid="ignore"):
        log, solved = checked.results(_pair(d, u, w, b)[::-1])
    assert log.status == 3 and np.isnan(log.value)
    np.testing.assert_array_equal(solved.status, [2, 2, 2])
    assert np.isnan(solved.value).all()


def _joint_mutations(p, chol):
    defs = {v: i for i in p.body for v in i.outputs}
    solve, log, *others = p.results
    if chol:
        (two,) = [
            i
            for i in p.body
            if i.op == "constant"
            and i.outputs[0].dtype == p.inputs[0].dtype
            and dict(i.static)["value"] == 2
        ]
        yield (
            "scale",
            _edit(p, two, static=tuple((k, 1 if k == "value" else v) for k, v in two.static)),
        )
    else:
        (parity,) = [i for i in p.body if i.op == "permutation_sign"]
        (cast,) = [i for i in p.body if i.inputs == parity.outputs]
        (signed,) = [i for i in p.body if i.op == "mul" and i.inputs[0] is cast.outputs[0]]
        yield "sign", _edit(p, signed, op="add")
        (total,) = [
            i for i in p.body if i.op == "add" and not i.outputs[0].shape and i.inputs[0].guards
        ]
        yield "logProduct", _edit(p, total, op="mul")
    prior = defs[log.status].inputs[0]
    yield "status", replace(p, results=(solve, replace(log, status=prior), *others))
    mask = defs[defs[log.value].inputs[0]]
    yield "mask", _edit(p, mask, inputs=(prior, mask.inputs[1]))
    yield "correction", _wrong_sign(p)


@pytest.mark.slow
def test_lean_rejects_joint_arithmetic_and_status_mutations(lean_library):
    cases = [
        "import Structax.IR.Joint\nimport Lean\n",
        'run_cmd IO.println s!"ready with Lean {Lean.versionString}"\n',
    ]
    for chol in (True, False):
        plan = _pair_plan(chol)
        changes = dict(_joint_mutations(plan._program, chol))
        scalar = {"scale"} if chol else {"sign", "logProduct"}
        assert set(changes) == scalar | {"status", "mask", "correction"}
        for name, p in {"baseline": plan._program, **changes}.items():
            _checked._bindings(p, _woodbury.CheckedWoodburyPair._primitives)
            source = _woodbury._source(plan._layout, p, joint=True)
            body = source.split("open Structax.IR\n", 1)[1].split("theorem checked", 1)[0]
            query = body.partition("def start")[0]
            if name == "baseline":
                specification = query
            assert "def query" in query and query == specification
            decision = str(name == "baseline").lower()
            cases.append(f"""
namespace Case_{chol}_{name}
open Structax.IR
{body}
example : Joint.check method query program = {decision} := by decide +kernel
end Case_{chol}_{name}
""")
    _checked._check("".join(cases) + _checked._CONFIRM, _checked._environment(ROOT), 120)
    with pytest.raises(ProofRejected, match="Joint.check method query program"):
        lean.check(_alter(plan, changes["sign"]), lean_root=ROOT, require="exact")


@pytest.mark.slow
def test_logdet_requires_no_successful_solve(lean_library):
    plan = _pair_plan(True)
    source = _woodbury._source(plan._layout, plan._program, joint=True)
    # Ask for the determinant of the original full matrix while every column
    # fails. Only positive diagonal entries and a Cholesky relation are supplied.
    statement = """
open scoped Matrix
example (d : Fin 8 → ℝ) (u : Mat 8 2 ℝ) (b : Mat 8 3 ℝ)
    (l : Mat 2 2 ℝ) (hl : l.IsLowerTriangular) (hd : ∀ i, 0 < d i)
    (h : l * lᵀ = 1 + uᵀ * (Matrix.diagonal (fun i => (d i)⁻¹) * u)) :
    let a := Matrix.diagonal d + u * uᵀ
    a.PosDef ∧ (∑ i, Real.log (d i)) + 2 * (∑ i, Real.log |l i i|) = Real.log a.det := by
  intro a
  let ρ : Env (Val ℝ) inputs :=
    Env.bind (s := ⟨8, none⟩)
      (Env.bind (s := rect 8 2) (Env.bind (s := rect 8 3) (fun r => nomatch r) b) u)
      (Matrix.of fun i _ => d i)
  let t : Observations 3 := ⟨fun _ => 0, fun _ => 2, fun _ => 0⟩
  let w : PivotedSolve 2 3 ℝ := ⟨1, l, lᵀ, 0, 0⟩
  have hs : ∀ j, code (.finiteSolve :: method.solveSites) (t.column j) = 0 →
      Premises query program ρ w j := by
    intro j fail
    change 2 = (0 : ℕ) at fail
    contradiction
  have fact : FactorSpec method query program ρ w := by
    refine ⟨?_, hl, hd, rfl, rfl⟩
    rw [core_eq query program (by decide +kernel)]
    exact h
  have ok := (checked ρ w t hs (fun _ => fact)).2.2 (by decide +kernel)
  refine ⟨ok.1, ?_⟩
  have eq := ok.2.1
  change Scalar.eval d w (.add (.add (.literal 0) .logPositive) (.mul (.literal 2) .logLower))
    = Real.log a.det at eq
  simpa only [Scalar.eval, Int.cast_zero, zero_add, Int.cast_ofNat, ite_eq_left (hd _)] using eq
"""
    _checked._check(
        source + statement + _checked._audit("checked") + _checked._CONFIRM,
        _checked._environment(ROOT),
        120,
    )


@pytest.mark.parametrize(
    "fault",
    [
        "coefficient",
        "factor",
        "permutation",
        "sign_threshold",
        "safe_log",
        "positive_base",
        "finite_log",
        "finite_guard",
        "forward",
        "substitution",
        "pivot_axis",
        "adjoint",
    ],
)
def test_malformed_pair_cannot_reach_checker(fault, monkeypatch):
    chol = fault not in ("permutation", "sign_threshold")
    plan = _pair_plan(chol)
    p = plan._program
    defs = {v: i for i in p.body for v in i.outputs}
    _, log, *_ = p.results

    def one(op):
        (ins,) = [i for i in p.body if i.op == op]
        return ins

    def unexpected(*args):
        pytest.fail("an unbound joint query or kernel reached Lean")

    monkeypatch.setattr(_checked, "_check", unexpected)
    if fault == "coefficient":
        # Structurally equal, with a copied update. Its separate storage can diverge.
        d, u, _, b = _pair_inputs(True)
        first, _ = _pair(d, u, None, b)
        _, other = _pair(d, u.copy(), None, b)
        unrelated = stx.plan((first, other), limits=LIMIT)
        with pytest.raises(Unsupported, match="same coefficient"):
            lean.check(unrelated, lean_root=ROOT, require="exact")
        return
    if fault == "factor":
        # The diagonal of the unfactored core has exactly the right shape.
        bad = _edit(p, one("diagonal"), inputs=one("cholesky").inputs)
    elif fault == "permutation":
        bad = _edit(p, one("permutation_sign"), inputs=(one("lu").outputs[1],))
    elif fault == "sign_threshold":
        (sign,) = [i for i in p.body if i.op == "le" and not i.outputs[0].shape]
        bad = _edit(p, sign, inputs=(sign.inputs[0], sign.inputs[0]))
    elif fault == "safe_log":
        base_log = next(i for i in p.body if i.op == "log")
        bad = _edit(p, base_log, inputs=(p.inputs[0],))
    elif fault == "positive_base":
        positive = next(i for i in p.body if i.op == "verify")
        bad = _edit(p, positive, static=(("otherwise", 2), ("property", "positive_definite")))
    elif fault == "finite_log":
        finite = [i for i in p.body if i.op == "isfinite"][-1]
        bad = _edit(p, finite, inputs=defs[finite.inputs[0]].inputs[:1])
    elif fault == "finite_guard":
        final = defs[log.value]
        bad = _edit(
            p, final, inputs=(final.inputs[0], defs[final.inputs[1]].inputs[0], final.inputs[2])
        )
    elif fault == "pivot_axis":
        (lower,) = [i for i in p.body if i.op == "abs" and i.inputs == one("tril").outputs]
        (scale,) = [
            i
            for i in p.body
            if i.op == "max" and i.inputs == lower.outputs and dict(i.static).get("axis") == 0
        ]
        bad = _edit(p, scale, static=(("axis", 1),))
    else:
        lower, adjoint = [i for i in p.body if i.op == "solve_triangular"]
        if fault == "forward":
            bad = _edit(p, adjoint, inputs=(adjoint.inputs[0], lower.outputs[0]))
        elif fault == "substitution":
            raw = adjoint.outputs[0]
            (action,) = [i for i in p.body if i.op == "matmul" and i.inputs[1].source is raw]
            bad = _edit(p, action, inputs=(action.inputs[0], raw))
        else:
            bad = _edit(p, adjoint, static=lower.static)
    with pytest.raises(Unsupported):
        lean.check(_alter(plan, bad), lean_root=ROOT, require="exact")


def test_exchanged_failure_codes():
    plan = _pair_plan(False)
    program = plan._program
    _woodbury._source(plan._layout, program, joint=True)
    codes = set()
    for ins in program.body:
        attrs = dict(ins.static)
        if attrs.get("otherwise") in (2, 3):
            codes.add(attrs["otherwise"])
            attrs["otherwise"] = 5 - attrs["otherwise"]
            program = _edit(program, ins, static=tuple(attrs.items()))
    assert codes == {2, 3}
    with pytest.raises(Unsupported):
        _woodbury._source(plan._layout, program, joint=True)
