"""Exercise scoped programs, independently lowered queries and column behavior."""

import subprocess
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax.errors import Unsupported
from structax.interop import lean
from structax.interop.lean import _actions, _checked, _dispatch
from structax.planner.verification import ProofRejected

ROOT = Path(__file__).resolve().parents[2] / "lean"


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


def _compile(path, source):
    path.write_text(source)
    return subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", path],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=120,
    )


def _alter(plan, program):
    return replace(plan, _assembled=replace(plan._assembled, program=program))


def _replace_operation(program, name, change):
    body = list(program.body)
    index = next(i for i, op in enumerate(body) if op.op == name)
    body[index] = change(body[index])
    return replace(program, body=tuple(body))


def _shared(a, b, x):
    left, right = stx.dense(a), stx.dense(b)
    return stx.apply(left @ right, x), stx.apply(right, x)


@pytest.mark.slow
def test_dense_action_example(lean_library, monkeypatch):
    monkeypatch.chdir(ROOT.parent)
    page = ROOT.parent / "docs/concepts/lean-proofs.md"
    block = page.read_text().split("## Checking dense actions before execution", 1)[1]
    example = block.split("```py\n", 1)[1].split("```", 1)[0]
    scope = {}
    exec(compile(example, str(page), "exec"), scope)
    assert isinstance(scope["checked"]._execution, _actions.CheckedActions)
    assert scope["checked"].source.count(".bind (.mul") == 2


@pytest.mark.slow
def test_reloaded_shared_program_preserves_column_failures(lean_library, tmp_path, monkeypatch):
    a = np.array([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]])
    b = np.array([[2.0, 1.0], [3.0, 4.0], [5.0, 7.0]])
    x = np.array([[1.0, 0.0, 2.0], [4.0, 3.0, 1.0]])
    plan = stx.plan(_shared(a, b, x))
    stx.serialization.save_plan(plan, tmp_path / "plan.json")
    restored = stx.serialization.load_plan(tmp_path / "plan.json")
    checked = lean.check(restored, lean_root=ROOT, require="exact")
    assert checked.source.count(".bind (.mul") == 2
    assert "sound program query outputs" in checked.source
    assert "sorry" not in checked.source and "native_decide" not in checked.source
    calls = []
    execute = _actions.run

    def observe(program, arrays, backend):
        calls.append(program)
        return execute(program, arrays, backend)

    monkeypatch.setattr(_actions, "run", observe)
    a[0, 0] = 4.0
    left, right = checked.results(_shared(a, b, x))
    assert isinstance(checked, _dispatch.Issued)
    assert len(calls) == 1 and calls[0] is checked._execution._program
    np.testing.assert_array_equal(left.value, (a @ b) @ x)
    np.testing.assert_array_equal(right.value, b @ x)
    np.testing.assert_array_equal(left.status, [0, 0, 0])
    x[0, 1] = np.inf
    with np.errstate(invalid="ignore"):
        left, right = checked.results(_shared(a, b, x))
    for record, op in ((left, a @ b), (right, b)):
        np.testing.assert_array_equal(record.status, [0, 2, 0])
        assert record.status_axes == ("column",)
        assert np.isnan(record.value[:, 1]).all()
        np.testing.assert_array_equal(record.value[:, ::2], op @ x[:, ::2])
    # Changing the RHS alias pattern would invalidate the shared computation.
    with pytest.raises(ValueError, match="query differs"):
        checked.results((_shared(a, b, x)[0], stx.apply(stx.dense(b), x.copy())))
    assert len(calls) == 2


@pytest.mark.slow
def test_complex_orientation_and_rounded_weight(lean_library):
    a = np.array([[1 + 1j, 3], [1j, -2j], [4, 5 - 1j]], dtype=np.complex64)
    b = np.array([[1, 2, 4j], [3j, 4, 1]], dtype=np.complex64)
    x = np.array([1 + 1j, 3, 2], dtype=np.complex64)
    q = stx.apply(0.1 * stx.dense(a).H + stx.dense(b), x)
    checked = lean.check(stx.plan(q), lean_root=ROOT, require="exact")
    assert "(13421773 / 134217728)" in checked.source
    result = checked.results(q)
    assert result.value.dtype == np.complex64 and result.status == 0
    np.testing.assert_array_equal(result.value, np.float32(0.1) * (a.conj().T @ x) + b @ x)


@pytest.mark.slow
def test_symbolic_size_needs_no_coordinate_expansion(lean_library):
    a = np.arange(400.0).reshape(20, 20)
    x = np.arange(20.0)
    query = stx.apply(stx.dense(a), x)
    checked = lean.check(stx.plan(query), lean_root=ROOT, require="exact")
    assert checked.source.count(".bind (.mul") == 1
    assert "Agrees program" in checked.source
    assert "fin_cases" not in checked.source
    result = checked.results(query)
    np.testing.assert_array_equal(result.value, a @ x)
    assert result.status == 0
    assert isinstance(checked, _dispatch.Issued)
    p = checked._execution._program
    object.__setattr__(p, "body", p.body[:-1])
    with pytest.raises(ValueError, match="changed|unbound"):
        checked.results(query)


def _two_roots():
    # All values agree on this sample. Their input identities are independent.
    a, b, x = np.eye(3), np.eye(3), np.ones(3)
    return stx.plan((stx.apply(stx.dense(a), x), stx.apply(stx.dense(b), x)))


def _mutations(program):
    first, second = program.results
    yield "order", replace(program, results=(second, first))
    yield "status", replace(program, results=(replace(first, status=second.status), second))
    yield (
        "operand",
        _replace_operation(
            program, "matmul", lambda ins: replace(ins, inputs=(program.inputs[2], ins.inputs[1]))
        ),
    )
    yield (
        "finite",
        _replace_operation(
            program, "isfinite", lambda ins: replace(ins, inputs=(program.inputs[1],))
        ),
    )
    yield (
        "failure",
        _replace_operation(program, "check", lambda ins: replace(ins, static=(("otherwise", 1),))),
    )

    for name in ("guard", "mask"):
        p = deepcopy(program)
        first, second = p.results
        mask = next(i for i in p.body if i.outputs == (second.value,))
        if name == "guard":
            op = next(i for i in p.body if i.outputs == (mask.inputs[1],))
            object.__setattr__(op.outputs[0], "guards", (first.status,))
            object.__setattr__(second.value, "guards", (first.status,))
            changed = replace(op, inputs=(op.inputs[0], first.status))
        else:
            op = next(i for i in p.body if i.outputs == mask.inputs[:1])
            changed = replace(op, inputs=(first.status, op.inputs[1]))
        yield name, replace(p, body=tuple(changed if i is op else i for i in p.body))
    p = deepcopy(program)
    product = next(i for i in p.body if i.op == "matmul")
    (v,) = product.outputs
    temp = replace(v)
    doubled = replace(product, op="add", inputs=(temp, temp))
    first_ops = list(p.body)
    location = first_ops.index(product)
    first_ops[location : location + 1] = [replace(product, outputs=(temp,)), doubled]
    yield "double", replace(p, body=tuple(first_ops))


@pytest.mark.slow
def test_lean_decides_false_on_modified_final_programs(lean_library, tmp_path):
    """The mutations must elaborate and reduce to false. A compiler failure cannot pass."""
    plan = _two_roots()
    program = plan._program
    cases = [("original", program, True), *((name, p, False) for name, p in _mutations(program))]
    chunks = ["import Structax.IR\nopen Structax.IR\n"]
    assert {name for name, _, _ in cases} == {
        "original",
        "order",
        "status",
        "operand",
        "finite",
        "failure",
        "guard",
        "mask",
        "double",
    }
    for name, candidate, expected in cases:
        _checked._bindings(candidate, _actions.CheckedActions._primitives)
        source = _actions._source(plan._layout, candidate)
        definitions = source.split("open Structax.IR\n", 1)[1].split("theorem checked", 1)[0]
        query = definitions.partition("def scope")[0]
        if name == "original":
            specification = query
        assert "def query" in query and query == specification
        chunks.append(f"namespace Case_{name}\n{definitions}")
        answer = str(expected).lower()
        chunks.append(f"example : check program query outputs = {answer} := by decide +kernel\n")
        chunks.append(f"end Case_{name}\n")
    result = _compile(tmp_path / "Decisions.lean", "".join(chunks))
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.slow
def test_wrong_output_order_cannot_issue_an_executable(lean_library):
    plan = _two_roots()
    swapped = replace(plan._program, results=plan._program.results[::-1])
    with pytest.raises(ProofRejected, match="check program query outputs"):
        lean.check(_alter(plan, swapped), lean_root=ROOT, require="exact")


@pytest.mark.parametrize("mutation", ["column", "nan", "guard", "constant", "dtype", "scope"])
def test_malformed_boundary_is_rejected_before_lean(mutation, monkeypatch):
    def unexpected(*args):
        pytest.fail("malformed SSA reached Lean")

    monkeypatch.setattr(_checked, "_check", unexpected)
    q = stx.apply(stx.dense(np.eye(2)), np.ones((2, 2)))
    plan = stx.plan(q)
    p = deepcopy(plan._program)
    if mutation == "column":
        p = _replace_operation(p, "all", lambda i: replace(i, static=(("axis", (1,)),)))
    elif mutation == "scope":
        object.__setattr__(p.results[0].status, "per_column", False)
    elif mutation == "nan":
        sentinel = next(i.inputs[2] for i in p.body if i.outputs == (p.results[0].value,))
        p = replace(
            p,
            body=tuple(
                replace(i, static=(("dtype", sentinel.dtype), ("value", 0.0)))
                if i.outputs == (sentinel,)
                else i
                for i in p.body
            ),
        )
    elif mutation == "guard":
        p = _replace_operation(p, "guard", lambda i: replace(i, inputs=i.inputs[:1]))
    elif mutation == "constant":
        p = _replace_operation(
            p,
            "constant",
            lambda i: replace(i, static=(("dtype", i.outputs[0].dtype), ("value", 1))),
        )
    else:
        op = next(i for i in p.body if i.op == "matmul")
        object.__setattr__(op.outputs[0], "dtype", np.dtype("float32"))
    with pytest.raises(Unsupported):
        lean.check(_alter(plan, p), lean_root=ROOT, require="exact")


def test_unsupported_input_contracts_have_no_fallback():
    x = np.ones(3)
    for q in (stx.apply(stx.diag(x), x), stx.apply(stx.dense(np.eye(3)), x.astype(np.float32))):
        with pytest.raises(Unsupported):
            lean.check(stx.plan(q), lean_root=ROOT, require="exact")


@pytest.mark.slow
def test_consume_agreement_as_matrix_and_column_equalities(lean_library, tmp_path):
    # Independently spell out the promised conclusion using ordinary matrices.
    a, b, x = np.ones((3, 4)), np.ones((4, 2)), np.ones((2, 2))
    plan = stx.plan(stx.apply(stx.dense(a) @ stx.dense(b), x))
    source = _actions._source(plan._layout, plan._program)
    witness = """

section
variable (a : Matrix (Fin 3) (Fin 4) ℝ) (b : Matrix (Fin 4) (Fin 2) ℝ)
  (x : Matrix (Fin 2) (Fin 2) ℝ) (finite : ℕ → Bool)

def data : Env (Val ℝ) inputs :=
  Env.bind (Env.bind (Env.bind (fun r => nomatch r) x) b) a

example : a * (b * x) = a * b * x :=
  (checked (data a b x) (fun _ _ => true)).1

example (j : Fin 2) :
    let code := if finite j.val then 0 else 2
    (⟨code, code, if code = 0 then some (fun i => (a * (b * x)) i j) else none⟩ : Column ℝ 3) =
      if finite j.val then ⟨0, 0, some (fun i => (a * b * x) i j)⟩ else ⟨2, 2, none⟩ :=
  (checked (data a b x) (fun _ i => finite i.val)).2.1 j
end
"""
    result = _compile(tmp_path / "Matrices.lean", source + witness)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.slow
def test_out_of_scope_and_wrong_rank_cannot_elaborate(lean_library, tmp_path):
    inputs = """import Structax.IR
open Structax.IR
def inputs : List Shape := [⟨2, some 2⟩, ⟨2, none⟩]
"""
    # A vector cannot be used as a one-column matrix. An out-of-range slot
    # cannot be silently reduced modulo the number of inputs.
    for name, declaration, reason in [
        ("Rank", "def bad : Ref inputs ⟨2, some 1⟩ := reg inputs 1", "Type mismatch"),
        ("Range", "def bad := reg inputs 2", "is false"),
    ]:
        result = _compile(tmp_path / f"{name}.lean", inputs + declaration + "\n")
        assert result.returncode != 0
        assert reason in result.stdout + result.stderr, result.stdout + result.stderr


# ---------------------------------------------------------------------------
# Issue #143 Phase 2 Go/No-Go prototype tests (Relational SSA + success_cone)
# ---------------------------------------------------------------------------


def _proto_guard(tr, val, *extra):
    return tr.emit("guard", val, *dict.fromkeys((*val.guards, *extra)))[0]


def _proto_lu_factor(tr, mat):
    from structax import checks
    from structax import kernels as k

    packed, piv = k.lu(mat)
    rows = k.pivots_to_permutation(piv)
    st_f = tr.emit("check", k.all(k.isfinite(packed)), otherwise=2)[0]
    gd = _proto_guard(tr, packed, st_f)
    res = checks.resolved(k.abs(k.diagonal(gd)), k.max(k.abs(k.triu(gd)), axis=1))
    st_p = tr.emit("check", res, otherwise=2)[0]
    return gd, rows, st_f, st_p


def _proto_lu_solve(tr, gd, rows, st_p, rhs):
    from structax import kernels as k

    y = k.solve_triangular(gd, k.gather(rhs, rows), lower=True, orientation="plain", unit=True)
    raw = k.solve_triangular(gd, y, lower=False, orientation="plain", unit=False)
    return _proto_guard(tr, raw, st_p)


def _proto_diag_prep(tr, d_vec, dt):
    from structax import kernels as k

    nz = k.logical_and(k.isfinite(d_vec), k.ne(d_vec, k.constant(value=0.0, dtype=dt)))
    prot = k.where(nz, d_vec, k.constant(value=1.0, dtype=dt))
    st_d = tr.emit("check", k.all(nz), otherwise=2)[0]
    return prot[:, None], st_d


def _proto_finalize(tr, val, dt):
    from structax import kernels as k
    from structax.ir import Output

    i32 = np.dtype(np.int32)
    cols = val.shape[1:]
    prior = tr.result(val, columns=cols).status
    ok_p = k.eq(prior, k.constant(value=0, dtype=i32))
    t_lit = k.constant(value=True, dtype=np.dtype(bool))
    holds = k.logical_and(t_lit, k.all(k.isfinite(val), axis=(0,)))
    test = k.where(ok_p, holds, t_lit)
    st_fin = tr.emit("check", test, otherwise=2, per_column=True)[0]
    vg = _proto_guard(tr, val, st_fin)
    res = tr.result(vg, columns=cols)
    ok_t = k.eq(res.status, k.constant(value=0, dtype=i32))
    masked = k.where(ok_t, vg, k.constant(value=np.nan, dtype=dt))
    return Output(masked, res.status)


def _proto_kept_lu(tr, core, rows, gd, ins):
    recs = (tr.result(rows, columns=()), tr.result(gd, columns=()))
    return recs if core in ins else (tr.result(core, columns=()), *recs)


def _woodbury_on_block_bundle():
    """Compose Woodbury on top of 2x2 Block elimination from a real `stx.ir.Program`."""
    from structax import kernels as k
    from structax.interop.lean import _relational as rel
    from structax.ir import Builder, Value

    dt = np.dtype(np.float64)
    p, q, r, m = 2, 2, 2, 2
    n = p + q
    ins = tuple(Value(sh, dt) for sh in ((p, p), (p, q), (q, p), (q, q), (n, r), (r, n), (n, m)))
    a, b, c, d, u, v, rhs = ins
    with Builder(ins, default_dtype=dt) as tr:
        d_gd, d_rows, _, st_dp = _proto_lu_factor(tr, d)
        k_sol = _proto_lu_solve(tr, d_gd, d_rows, st_dp, c)
        schur = k.add(a, k.neg(k.matmul(b, k_sol)))
        s_gd, s_rows, _, st_sp = _proto_lu_factor(tr, schur)
        u_top, u_bot = u[0:p], u[p:n]
        wu = _proto_lu_solve(tr, d_gd, d_rows, st_dp, u_bot)
        srhs_u = k.add(u_top, k.neg(k.matmul(b, wu)))
        xu1 = _proto_lu_solve(tr, s_gd, s_rows, st_sp, srhs_u)
        xu2 = k.add(wu, k.neg(k.matmul(k_sol, xu1)))
        base_u = k.concatenate((xu1, xu2), axis=0)
        b_top, b_bot = rhs[0:p], rhs[p:n]
        wb = _proto_lu_solve(tr, d_gd, d_rows, st_dp, b_bot)
        srhs_b = k.add(b_top, k.neg(k.matmul(b, wb)))
        xb1 = _proto_lu_solve(tr, s_gd, s_rows, st_sp, srhs_b)
        xb2 = k.add(wb, k.neg(k.matmul(k_sol, xb1)))
        base_b = k.concatenate((xb1, xb2), axis=0)
        eye = k.eye(n=r, dtype=dt)
        core = k.add(eye, k.matmul(v, base_u))
        proj = k.matmul(v, base_b)
        c_gd, c_rows, _, st_cp = _proto_lu_factor(tr, core)
        z = _proto_lu_solve(tr, c_gd, c_rows, st_cp, proj)
        ans = k.add(base_b, k.neg(k.matmul(base_u, z)))
        out = _proto_finalize(tr, ans, dt)
        kept = (
            *_proto_kept_lu(tr, d, d_rows, d_gd, ins),
            *_proto_kept_lu(tr, schur, s_rows, s_gd, ins),
            *_proto_kept_lu(tr, core, c_rows, c_gd, ins),
        )
    trace = rel.encode_program(tr.finish((out, *kept)))
    op = rel.UpdateOp(
        rel.BlockOp(
            rel.InputMatrix(0, p, p),
            rel.InputMatrix(1, p, q),
            rel.InputMatrix(2, q, p),
            rel.InputMatrix(3, q, q),
        ),
        rel.InputMatrix(4, n, r),
        rel.InputMatrix(5, r, n),
    )
    goal = rel.SolveGoal(op, 6, n, m)
    deriv = rel.WoodburyHint(
        "top",
        "eye0",
        ("in4", "in5", "in6", "s16", "s17", "s20"),
        base_u=rel.SchurHint(
            "u",
            "split0",
            "stack0",
            ("in1", "in2", "in3", "s5", "s6", "s8"),
            coupling=rel.FactorHint("k", "sol0", all_cols=True),
            forward=rel.FactorHint("wu", "sol1", all_cols=True),
            schur=rel.FactorHint("su", "sol2", all_cols=True),
            all_cols=True,
            schur_reg="s2",
            a_reg="in0",
        ),
        base_b=rel.SchurHint(
            "b",
            "split1",
            "stack1",
            ("in1", "in2", "in3", "s11", "s12", "s14"),
            coupling=rel.FactorHint("kb", "sol0", all_cols=True),
            forward=rel.FactorHint("wb", "sol3"),
            schur=rel.FactorHint("sb", "sol4"),
            schur_reg="s2",
            a_reg="in0",
        ),
        core=rel.FactorHint("core", "sol5"),
    )
    return trace, (rel.OutputBundle(goal, "out0", deriv),)


def _schur_by_woodbury_bundle():
    """Compose Schur complement solved by Woodbury from a real `stx.ir.Program`."""
    from structax import kernels as k
    from structax.interop.lean import _relational as rel
    from structax.ir import Builder, Value

    dt = np.dtype(np.float64)
    p, q, m = 3, 2, 2
    n = p + q
    ins = tuple(Value(sh, dt) for sh in ((p,), (p, q), (q, p), (q, q), (n, m)))
    d_vec, b, c, d_mat, rhs = ins
    with Builder(ins, default_dtype=dt) as tr:
        d_gd, d_rows, _, st_dp = _proto_lu_factor(tr, d_mat)
        k_sol = _proto_lu_solve(tr, d_gd, d_rows, st_dp, c)
        b_top, b_bot = rhs[0:p], rhs[p:n]
        w_sol = _proto_lu_solve(tr, d_gd, d_rows, st_dp, b_bot)
        srhs = k.add(b_top, k.neg(k.matmul(b, w_sol)))
        d_row, st_div = _proto_diag_prep(tr, d_vec, dt)
        base_u = _proto_guard(tr, k.div(k.neg(b), d_row), st_div)
        base_b = _proto_guard(tr, k.div(srhs, d_row), st_div)
        eye = k.eye(n=q, dtype=dt)
        core = k.add(eye, k.matmul(k_sol, base_u))
        proj = k.matmul(k_sol, base_b)
        c_gd, c_rows, _, st_cp = _proto_lu_factor(tr, core)
        z = _proto_lu_solve(tr, c_gd, c_rows, st_cp, proj)
        x1 = k.add(base_b, k.neg(k.matmul(base_u, z)))
        x2 = k.add(w_sol, k.neg(k.matmul(k_sol, x1)))
        ans = k.concatenate((x1, x2), axis=0)
        out = _proto_finalize(tr, ans, dt)
        kept = (
            *_proto_kept_lu(tr, d_mat, d_rows, d_gd, ins),
            *_proto_kept_lu(tr, core, c_rows, c_gd, ins),
        )
    trace = rel.encode_program(tr.finish((out, *kept)))
    op = rel.BlockOp(
        rel.InputDiag(0, p),
        rel.InputMatrix(1, p, q),
        rel.InputMatrix(2, q, p),
        rel.InputMatrix(3, q, q),
    )
    goal = rel.SolveGoal(op, 4, n, m)
    deriv = rel.SchurHint(
        "top",
        "split0",
        "stack0",
        ("in1", "in2", "in3", "s2", "s12", "s14"),
        coupling=rel.FactorHint("k", "sol0", all_cols=True),
        forward=rel.FactorHint("w", "sol1"),
        schur=rel.WoodburyHint(
            "wb",
            "eye0",
            ("s3", "sol0", "s2", "s7", "s8", "s11"),
            base_u=rel.DiagHint("du", "dinv0", "s4", all_cols=True),
            base_b=rel.DiagHint("db", "dinv0", "s5"),
            core=rel.FactorHint("core", "sol2"),
            neg_left_from="in1",
        ),
    )
    return trace, (rel.OutputBundle(goal, "out0", deriv),)


def _mixed_plan_program():
    """Real planner `#137` mixed plan (equal 2x2 axes, 2+2 blocks)."""
    import structax as stx

    rng = np.random.default_rng(0)
    ma, mb, mx = (
        rng.standard_normal((2, 2)),
        rng.standard_normal((2, 2)),
        rng.standard_normal((4, 2)),
    )
    vd, mt = np.array([2.0, -3.0]), rng.standard_normal((2, 2)) + 6.0 * np.eye(2)
    with stx.use_backend("numpy"):
        kop = stx.kron(stx.dense(ma), stx.dense(mb))
        bd = stx.block_diag(stx.diag(vd), stx.dense(mt))
        return stx.plan((stx.apply(kop, mx), stx.apply(stx.inv(bd) @ kop, mx)))._program


def _mixed_plan_bundle(program=None, *, solve_reads_in2: bool = False):
    """#137 mixed plan bundle backed directly by the real planner `stx.ir.Program`."""
    from structax.interop.lean import _relational as rel

    prog = _mixed_plan_program() if program is None else program
    if solve_reads_in2:
        guarded = next(i for i in prog.body if prog.results[0].value in i.outputs).inputs[1]
        shared = next(i for i in prog.body if guarded in i.outputs).inputs[0]
        body = tuple(
            replace(i, inputs=(prog.inputs[2],))
            if i.op == "getitem" and i.inputs == (shared,)
            else i
            for i in prog.body
        )
        prog = replace(prog, body=body)
    m, n, p, q, r = 2, 2, 2, 2, 2
    a, b = 2, 2
    trace = rel.encode_program(prog)
    act_goal = rel.ActionGoal(
        rel.KronOp(rel.InputMatrix(0, m, p), rel.InputMatrix(1, n, q)), 2, p * q, m * n, r
    )
    solve_goal = rel.SharedSolveGoal(
        rel.BlockDiagOp(rel.InputDiag(3, a), rel.InputMatrix(4, b, b)), act_goal
    )
    d0 = rel.KronActionHint("k", ("in0", "in1", "in2"), ("cast0", "cast1", "cast2"))
    d1 = rel.BlockDiagHint(
        "bd",
        "split0",
        "stack0",
        upper=rel.DiagHint("diag", "dinv0", "s2"),
        lower=rel.FactorHint("blk", "sol0"),
    )
    return trace, (rel.OutputBundle(act_goal, "out0", d0), rel.OutputBundle(solve_goal, "out1", d1))


def _planner_dense_bundle():
    """Standalone real planner dense LU solve bundle (Critic & Opus B4)."""
    import structax as stx
    from structax.interop.lean import _relational as rel

    rng = np.random.default_rng(11)
    a = rng.standard_normal((2, 2)) + 5.0 * np.eye(2)
    b = rng.standard_normal((2, 2))
    with stx.use_backend("numpy"):
        pl = stx.plan(stx.apply(stx.inv(stx.dense(a)), b))
    trace = rel.encode_program(pl._program, layout=pl._layout)
    goal = rel.SolveGoal(rel.InputMatrix(0, 2, 2), 1, 2, 2)
    return trace, (rel.OutputBundle(goal, "out0", rel.FactorHint("den", "sol0")),)


def _planner_diagonal_bundle():
    """Standalone real planner diagonal solve bundle."""
    import structax as stx
    from structax.interop.lean import _relational as rel

    dv = np.array([2.0, -3.0])
    b = np.ones((2, 2))
    with stx.use_backend("numpy"):
        pl = stx.plan(stx.apply(stx.inv(stx.diag(dv)), b))
    trace = rel.encode_program(pl._program, layout=pl._layout)
    goal = rel.SolveGoal(rel.InputDiag(0, 2), 1, 2, 2)
    return trace, (rel.OutputBundle(goal, "out0", rel.DiagHint("diag", "dinv0", "s0")),)


def _planner_block_diag_bundle():
    """Standalone real planner block-diagonal solve bundle."""
    import structax as stx
    from structax.interop.lean import _relational as rel

    rng = np.random.default_rng(12)
    dv = np.array([2.0, -3.0])
    d = rng.standard_normal((2, 2)) + 5.0 * np.eye(2)
    b = rng.standard_normal((4, 2))
    with stx.use_backend("numpy"):
        bd = stx.block_diag(stx.diag(dv), stx.dense(d))
        pl = stx.plan(stx.apply(stx.inv(bd), b))
    trace = rel.encode_program(pl._program, layout=pl._layout)
    goal = rel.SolveGoal(rel.BlockDiagOp(rel.InputDiag(0, 2), rel.InputMatrix(1, 2, 2)), 2, 4, 2)
    deriv = rel.BlockDiagHint(
        "bd",
        "split0",
        "stack0",
        upper=rel.DiagHint("diag", "dinv0", "s0"),
        lower=rel.FactorHint("blk", "sol0"),
    )
    return trace, (rel.OutputBundle(goal, "out0", deriv),)


@pytest.mark.slow
def test_relational_prototype_certifies_composed_queries(lean_library):
    """Go/No-Go Criterion 1: Woodbury-on-Block, Schur-by-Woodbury, #137 mixed, dense/diag/bd."""
    from structax.interop.lean import _relational as rel

    for name, builder in (
        ("woodbury_on_block", _woodbury_on_block_bundle),
        ("schur_by_woodbury", _schur_by_woodbury_bundle),
        ("mixed_tensor_plan", _mixed_plan_bundle),
        ("planner_dense", _planner_dense_bundle),
        ("planner_diagonal", _planner_diagonal_bundle),
        ("planner_block_diag", _planner_block_diag_bundle),
    ):
        trace, bundles = builder()
        source = rel.emit_certificate(trace, bundles)
        assert "sorry" not in source and "native_decide" not in source
        result = rel.verify_certificate(source, ROOT)
        assert result.ok, f"{name} failed:\n{result.stdout}\n{result.stderr}"


@pytest.mark.slow
def test_relational_prototype_rejects_all_negative_and_mutation_controls(lean_library, tmp_path):
    """Go/No-Go Criterion 2: 100% rejection of step-order, operand, witness, cone, #137 controls."""
    from structax.interop.lean import _relational as rel

    wb_trace, wb_bundles = _woodbury_on_block_bundle()
    sw_trace, sw_bundles = _schur_by_woodbury_bundle()
    mx_prog = _mixed_plan_program()
    mx_trace, mx_bundles = _mixed_plan_bundle(mx_prog)

    def defs_only(source: str) -> str:
        body = source.split("open Structax.IR.KroneckerPencil (Machine Cast View skip)\n", 1)[1]
        return body.split("noncomputable def rho", 1)[0]

    wb_src = rel.emit_certificate(wb_trace, wb_bundles)
    sw_src = rel.emit_certificate(sw_trace, sw_bundles)
    mx_src = rel.emit_certificate(mx_trace, mx_bundles)

    def patch(source: str, old: str, new: str) -> str:
        assert old in source, f"Expected {old!r} in emitted certificate"
        return source.replace(old, new, 1)

    def _edit_prog(prog, ins, **changes):
        new = replace(ins, **changes)
        return replace(prog, body=tuple(new if i is ins else i for i in prog.body))

    def _plain_cast_prog(prog, at):
        ex = [i for i in prog.body if i.op == "moveaxis"][at]
        rs = next(i for i in prog.body if i.op == "reshape" and i.inputs == ex.outputs)
        p2 = _edit_prog(prog, rs, inputs=ex.inputs)
        return replace(p2, body=tuple(i for i in p2.body if i is not ex))

    def _exchanged_regions_prog(prog):
        gd = next(i for i in prog.body if prog.results[0].value in i.outputs).inputs[1]
        sh = next(i for i in prog.body if gd in i.outputs).inputs[0]
        r0, r1 = [i for i in prog.body if i.op == "getitem" and i.inputs == (sh,)]
        return _edit_prog(_edit_prog(prog, r0, static=r1.static), r1, static=r0.static)

    def _factor_order_prog(prog):
        a0, b0, *_ = prog.inputs
        l0, r0 = [i for i in prog.body if i.op == "matmul"]
        return _edit_prog(
            _edit_prog(prog, l0, inputs=(b0, l0.inputs[1])), r0, inputs=(a0, r0.inputs[1])
        )

    def _changed_reduction_prog(prog):
        a0, *_ = prog.inputs
        _, r0 = [i for i in prog.body if i.op == "matmul"]
        return _edit_prog(prog, r0, inputs=(a0, r0.inputs[1]))

    def _substituted_block_prog(prog):
        lu_i = next(i for i in prog.body if i.op == "lu")
        return _edit_prog(prog, lu_i, inputs=prog.inputs[1:2])

    decidable_controls = [
        # Derived allSites controls: mutate FactorStep / DiagStep / OutputPort directly!
        (
            "b1a_wb_schur_core_claim_d_sites",
            patch(
                patch(wb_src, ", 26, ⟨3⟩, ⟨4⟩,", ", 26, ⟨1⟩, ⟨2⟩,"),
                ", 82, ⟨5⟩, ⟨6⟩,",
                ", 82, ⟨1⟩, ⟨2⟩,",
            ),
            "decide allSites.Nodup",
        ),
        (
            "b1b_mx_divisor_claims_block_site",
            patch(mx_src, ", 19, 20, 23, ⟨1⟩, [⟨1⟩]⟩", ", 19, 20, 23, ⟨2⟩, [⟨2⟩]⟩"),
            "decide allSites.Nodup",
        ),
        (
            "crit_r2_mx_fk_f0_site_3_to_2",
            patch(
                patch(mx_src, ", 25, ⟨2⟩, ⟨3⟩, []⟩", ", 25, ⟨2⟩, ⟨2⟩, []⟩"),
                ", 26, 32, 47, [⟨2⟩, ⟨3⟩]⟩",
                ", 26, 32, 47, [⟨2⟩]⟩",
            ),
            "decide allSites.Nodup",
        ),
        (
            "mx_duplicate_output_sites",
            patch(mx_src, "[⟨1⟩, ⟨2⟩, ⟨3⟩, ⟨5⟩], ⟨5⟩⟩⟩", "[⟨1⟩, ⟨2⟩, ⟨3⟩, ⟨4⟩], ⟨4⟩⟩⟩"),
            "decide allSites.Nodup",
        ),
        # Derived step-order controls: child step fields flow directly into parent rules!
        (
            "wb_step_order_factor_after_solve",
            patch(wb_src, ", 82, ⟨5⟩, ⟨6⟩,", ", 999, ⟨5⟩, ⟨6⟩,"),
            "u_core.check fk_f2 cone_0",
        ),
        (
            "b2_wb_base_solve_after_answer",
            patch(wb_src, ", (reg startScope 2), 60⟩", ", (reg startScope 2), 999⟩"),
            "w_top.check machine",
        ),
        (
            "wb_step_order_core_before_base",
            patch(wb_src, ", 83, 101, 103, [⟨1⟩", ", 83, 101, 50, [⟨1⟩"),
            "w_top.check machine",
        ),
        (
            "sw_step_order_schur_before_pivot",
            patch(sw_src, "u_core.step, 74⟩", "u_core.step, 20⟩"),
            "sc_top.check machine",
        ),
        (
            "crit_mx_child_steps_900_901",
            patch(
                patch(mx_src, ", 25, ⟨2⟩, ⟨3⟩, []⟩", ", 900, ⟨2⟩, ⟨3⟩, []⟩"),
                ", 26, 32, 47, [⟨2⟩, ⟨3⟩]⟩",
                ", 901, 902, 903, [⟨2⟩, ⟨3⟩]⟩",
            ),
            "bd_bd.check machine",
        ),
        (
            "crit_r2_mx_skipped_pivot_conversion",
            patch(mx_src, ", 26, 32, 47, [⟨2⟩, ⟨3⟩]⟩", ", 25, 32, 47, [⟨2⟩, ⟨3⟩]⟩"),
            "u_blk.check fk_f0 cone_1",
        ),
        (
            "crit_r2_mx_skipped_lower_solve",
            patch(mx_src, ", 26, 32, 47, [⟨2⟩, ⟨3⟩]⟩", ", 26, 26, 47, [⟨2⟩, ⟨3⟩]⟩"),
            "u_blk.check fk_f0 cone_1",
        ),
        (
            "crit_r2_mx_removed_divisor_guard_step",
            patch(mx_src, ", 19, 20, 23, ⟨1⟩, [⟨1⟩]⟩", ", 19, 20, 20, ⟨1⟩, [⟨1⟩]⟩"),
            "d_diag.check machine cone_1",
        ),
        (
            "crit_r2_mx_removed_divisor_guard_site",
            patch(mx_src, ", 19, 20, 23, ⟨1⟩, [⟨1⟩]⟩", ", 19, 20, 23, ⟨1⟩, []⟩"),
            "d_diag.check machine cone_1",
        ),
        (
            "wb_wrong_correction_sign",
            rel.emit_certificate(
                replace(
                    wb_trace,
                    steps=tuple(
                        replace(s, weight="(1)") if s.name == "s19" else s for s in wb_trace.steps
                    ),
                ),
                wb_bundles,
            ),
            "w_top.check machine",
        ),
        (
            "sw_wrong_schur_rhs_sign",
            rel.emit_certificate(
                replace(
                    sw_trace,
                    steps=tuple(
                        replace(s, weight="(1)") if s.name == "s1" else s for s in sw_trace.steps
                    ),
                ),
                sw_bundles,
            ),
            "sc_top.check machine",
        ),
        (
            "wb_missing_pivot_site_in_guard",
            patch(
                wb_src,
                ", 83, 101, 103, [⟨1⟩, ⟨2⟩, ⟨3⟩, ⟨4⟩, ⟨5⟩, ⟨6⟩]⟩",
                ", 83, 101, 103, [⟨1⟩, ⟨2⟩, ⟨3⟩, ⟨4⟩, ⟨5⟩]⟩",
            ),
            "u_core.check fk_f2 cone_0",
        ),
        (
            "crit_wb_oor_factor_guard_999",
            patch(
                wb_src,
                ", 82, ⟨5⟩, ⟨6⟩, [⟨1⟩, ⟨2⟩, ⟨3⟩, ⟨4⟩]⟩",
                ", 82, ⟨5⟩, ⟨6⟩, [⟨1⟩, ⟨2⟩, ⟨3⟩, ⟨4⟩, ⟨999⟩]⟩",
            ),
            "u_core.check fk_f2 cone_0",
        ),
        (
            "sw_missing_divisor_site_in_guard",
            patch(
                sw_src,
                ", 40, 44, 45, d_du.divisorSite, [⟨3⟩]⟩",
                ", 40, 44, 45, d_du.divisorSite, []⟩",
            ),
            "d_db.check machine cone_0",
        ),
        (
            "wb_non_sound_cone_dropped_site",
            patch(
                wb_src,
                "[⟨1⟩, ⟨2⟩, ⟨3⟩, ⟨4⟩, ⟨5⟩, ⟨6⟩, ⟨7⟩], ⟨7⟩⟩⟩",
                "[⟨1⟩, ⟨2⟩, ⟨3⟩, ⟨4⟩, ⟨5⟩, ⟨7⟩], ⟨7⟩⟩⟩",
            ),
            "port_0.check cone_0",
        ),
        # Real-planner #137 structural mutations encoded straight through encode_program!
        (
            "mx_axis_reversal",
            rel.emit_certificate(*_mixed_plan_bundle(_plain_cast_prog(mx_prog, 0))),
            "kr_k.check machine",
        ),
        (
            "mx_flatten_without_exchange",
            rel.emit_certificate(*_mixed_plan_bundle(_plain_cast_prog(mx_prog, 1))),
            "kr_k.check machine",
        ),
        (
            "mx_exchanged_regions",
            rel.emit_certificate(*_mixed_plan_bundle(_exchanged_regions_prog(mx_prog))),
            "bd_bd.check machine",
        ),
        (
            "mx_status_of_solve_on_contraction",
            patch(
                mx_src,
                "⟨[], [⟨4⟩], [⟨4⟩], [⟨4⟩], ⟨4⟩⟩",
                "⟨[], [⟨4⟩], [⟨1⟩, ⟨2⟩, ⟨3⟩, ⟨5⟩], [⟨4⟩], ⟨4⟩⟩",
            ),
            "port_0.check cone_0",
        ),
        (
            "mx_status_of_contraction_on_solve",
            patch(
                mx_src,
                "⟨[⟨1⟩, ⟨2⟩, ⟨3⟩], [⟨1⟩, ⟨2⟩, ⟨3⟩, ⟨5⟩], [⟨1⟩, ⟨2⟩, ⟨3⟩, ⟨5⟩]",
                "⟨[⟨1⟩, ⟨2⟩, ⟨3⟩], [⟨1⟩, ⟨2⟩, ⟨3⟩, ⟨5⟩], [⟨4⟩]",
            ),
            "port_1.check cone_1",
        ),
    ]
    chunks = [
        "import Structax.IR.Relational\n"
        "open Structax.IR Structax.IR.Relational\n"
        "open Structax.IR.KroneckerPencil (Machine Cast View skip)\n"
    ]
    for name, src, expr in decidable_controls:
        inputs_line = next(line for line in src.splitlines() if line.startswith("def inputs"))
        chunks.append(
            f"namespace Ctrl_{name}\n{inputs_line}\n{defs_only(src)}\n"
            f"example : ({expr}) = false := by decide +kernel\n"
            f"end Ctrl_{name}\n"
        )
    compiled = _compile(tmp_path / "RelationalControls.lean", "\n".join(chunks))
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    mx_in2_trace, mx_in2_bundles = _mixed_plan_bundle(mx_prog, solve_reads_in2=True)
    mx_fo_trace, mx_fo_bundles = _mixed_plan_bundle(_factor_order_prog(mx_prog))
    mx_cr_trace, mx_cr_bundles = _mixed_plan_bundle(_changed_reduction_prog(mx_prog))
    mx_sb_trace, mx_sb_bundles = _mixed_plan_bundle(_substituted_block_prog(mx_prog))
    wb_b0 = wb_bundles[0]
    sw_b0 = sw_bundles[0]
    semantic_controls = [
        (
            "forged_query_drops_update",
            wb_trace,
            (wb_b0._replace(goal=wb_b0.goal._replace(operator=wb_b0.goal.operator.base)),),
            "Type mismatch",
        ),
        (
            "swapped_bc_blocks",
            sw_trace,
            (
                sw_b0._replace(
                    goal=sw_b0.goal._replace(
                        operator=sw_b0.goal.operator._replace(
                            b=rel.InputMatrix(2, 2, 3), c=rel.InputMatrix(1, 3, 2)
                        )
                    )
                ),
            ),
            "Type mismatch",
        ),
        (
            "mx_solve_reads_in2",
            mx_in2_trace,
            mx_in2_bundles,
            "Tactic `rewrite` failed",
        ),
        (
            "mx_factor_order",
            mx_fo_trace,
            mx_fo_bundles,
            "KronRule.check machine kr_k",
        ),
        (
            "mx_changed_reduction",
            mx_cr_trace,
            mx_cr_bundles,
            "KronRule.check machine kr_k",
        ),
        (
            "mx_substituted_block",
            mx_sb_trace,
            mx_sb_bundles,
            "Type mismatch",
        ),
    ]
    for name, tr, bundles, expected_reason in semantic_controls:
        src = rel.emit_certificate(tr, bundles)
        res = rel.verify_certificate(src, ROOT)
        assert not res.ok, f"Semantic negative control {name!r} unexpectedly passed Lean!"
        diag = res.stdout + res.stderr
        assert expected_reason.lower() in diag.lower(), (
            f"{name!r} failed with unexpected Lean output (expected {expected_reason!r}):\n{diag}"
        )


@pytest.mark.slow
def test_relational_prototype_premises_are_satisfiable(lean_library, tmp_path):
    """Prove `certified` premises are concretely satisfiable (non-vacuous) on real matrices."""
    from structax.interop.lean import _relational as rel

    sw_trace, sw_bundles = _schur_by_woodbury_bundle()
    cert_src = rel.emit_certificate(sw_trace, sw_bundles).split("open Lean\nrun_cmd", 1)[0]
    witness_check = """
section SatisfiablePremises
open scoped Matrix

private def onesVal {r c : ℕ} : Val ℝ (rect r c) := fun _ _ => 1
private def zeroVal {r c : ℕ} : Val ℝ (rect r c) := (0 : Mat r c ℝ)
private def eyeVal {n : ℕ} : Val ℝ (rect n n) := (1 : Mat n n ℝ)
private def idFac : Factorization 2 ℝ := ⟨Equiv.refl _, 1, 1⟩
private def idRec : Reciprocal 3 ℝ := ⟨fun _ => 1⟩

private def testEnv : Env (Val ℝ) startScope :=
  Env.bind (Env.bind (Env.bind (Env.bind (Env.bind (Env.bind (Env.bind
    (Env.bind (Env.bind (Env.bind (Env.bind (Env.bind (Env.bind (fun r => nomatch r)
      (onesVal (r := 5) (c := 2)))
      (eyeVal (n := 2)))
      (zeroVal (r := 2) (c := 3)))
      (zeroVal (r := 3) (c := 2)))
      (fun (_ : Fin 3) (_ : Fin 1) => (1 : ℝ)))
      (zeroVal (r := 2) (c := 2)))
      (eyeVal (n := 3)))
      (onesVal (r := 2) (c := 2)))
      (zeroVal (r := 2) (c := 3)))
      (onesVal (r := 5) (c := 2)))
      (eyeVal (n := 2)))
      (onesVal (r := 2) (c := 2)))
      (onesVal (r := 3) (c := 2))

private lemma idFac_factors : idFac.Factors (1 : Mat 2 2 ℝ) := by
  simp [idFac, Factorization.Factors]

private lemma idFac_subst {c : ℕ} (x : Mat 2 c ℝ) (j : Fin c) :
    idFac.Substitutes ⟨x, x⟩ x j := by
  simp [idFac, Factorization.Substitutes]

private lemma f_core_eq : toMat (program.run testEnv fk_f1.matrix) = 1 := by
  rw [← congrFun (congrFun (program.eval_expand testEnv) _) fk_f1.matrix]
  change (1 : Mat 2 2 ℝ) +
    (0 : Mat 2 3 ℝ) * ((1 : Mat 3 3 ℝ) * (((-1 : ℚ) : ℝ) • (0 : Mat 3 2 ℝ))) = 1
  simp

private lemma u_core_eq : toMat (program.run testEnv u_core.rhs) = 0 := by
  rw [← congrFun (congrFun (program.eval_expand testEnv) _) u_core.rhs]
  change (0 : Mat 2 3 ℝ) *
    ((1 : Mat 3 3 ℝ) *
      ((onesVal (r := 3) (c := 2)) +
        ((-1 : ℚ) : ℝ) • ((0 : Mat 3 2 ℝ) * (onesVal (r := 2) (c := 2))))) = 0
  simp

private lemma upper_eq : toMat (program.run testEnv sc_top.outStack.upper) = onesVal := by
  rw [← congrFun (congrFun (program.eval_expand testEnv) _) sc_top.outStack.upper]
  change ((1 : Mat 3 3 ℝ) *
      ((onesVal (r := 3) (c := 2)) +
        ((-1 : ℚ) : ℝ) • ((0 : Mat 3 2 ℝ) * (onesVal (r := 2) (c := 2))))) +
    ((-1 : ℚ) : ℝ) • (((1 : Mat 3 3 ℝ) * (((-1 : ℚ) : ℝ) • (0 : Mat 3 2 ℝ))) * (0 : Mat 2 2 ℝ)) =
    onesVal
  simp

private lemma lower_eq : toMat (program.run testEnv sc_top.outStack.lower) = onesVal := by
  change (onesVal (r := 2) (c := 2)) +
    ((-1 : ℚ) : ℝ) • ((0 : Mat 2 3 ℝ) * toMat (program.run testEnv sc_top.outStack.upper)) = onesVal
  simp

example (j : Fin 2) :
    (Block.blocks (Matrix.diagonal fun _ : Fin 3 => (1 : ℝ)) (0 : Mat 3 2 ℝ)
      (0 : Mat 2 3 ℝ) (1 : Mat 2 2 ℝ)) *
      col (toMat (program.run testEnv port_0.value)) j =
      col (onesVal (r := 5) (c := 2)) j := by
  have hCert := certified testEnv (fun _ => 0) j idFac idFac
    rfl
    (by
      constructor
      · ext i c
        change (1 : ℝ) = if h : 0 + i.1 < 5 then 1 else 0
        rw [dite_eq_left (by omega)]
      · ext i c
        change (1 : ℝ) = if h : 3 + i.1 < 5 then 1 else 0
        rw [dite_eq_left (by omega)])
    (by
      change (onesVal (r := 5) (c := 2)) =
        Block.stack (toMat (program.run testEnv sc_top.outStack.upper))
          (toMat (program.run testEnv sc_top.outStack.lower))
      rw [upper_eq, lower_eq]
      ext i c
      dsimp [Block.stack, onesVal]
      refine Fin.addCases (m := 3) (n := 2) (fun _ => ?_) (fun _ => ?_) i <;> simp)
    (by
      intro _ _
      refine ⟨idFac_factors, fun c => ⟨zeroVal, idFac_subst zeroVal c⟩⟩)
    (by
      intro _ _
      refine ⟨idFac_factors, ⟨onesVal, idFac_subst onesVal j⟩⟩)
    (by
      intro _ _
      exact ⟨idRec, Matrix.diagonal_one.symm, fun _ => one_mul 1⟩)
    (by
      intro _ _
      exact ⟨idRec, Matrix.diagonal_one.symm, fun _ => one_mul 1⟩)
    (by
      intro _ _
      rw [f_core_eq, u_core_eq]
      exact ⟨idFac_factors, ⟨0, idFac_subst 0 j⟩⟩)
  have hOk : coneCode port_0.gate.status (fun _ => 0) = 0 := by
    simp [coneCode, port_0]
  have hSol := hCert.2.2 hOk
  exact hSol

end SatisfiablePremises
"""
    compiled = _compile(tmp_path / "SatisfiablePremises.lean", cert_src + witness_check)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
