"""Python-side tests for the Issue #143 relational SSA verification prototype."""

from __future__ import annotations

import ast
import re
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax import checks
from structax import kernels as k
from structax.backends import by_name
from structax.errors import Unsupported
from structax.interop.lean import _relational as rel
from structax.ir import Builder, Output, Program, Value, run

ROOT = Path(__file__).resolve().parents[2]
LEAN_RELATIONAL = ROOT / "lean/Structax/IR/Relational.lean"
PY_RELATIONAL = ROOT / "src/structax/interop/lean/_relational.py"
_DT = np.dtype(np.float64)
_I32 = np.dtype(np.int32)


def _mk_inputs(*shapes: tuple[int, ...]) -> tuple[Value, ...]:
    return tuple(Value(sh, _DT) for sh in shapes)


def _guard(tr: Builder, val: Value, *extra: Value) -> Value:
    return tr.emit("guard", val, *dict.fromkeys((*val.guards, *extra)))[0]


def _lu_factor(tr: Builder, mat: Value) -> tuple[Value, Value, Value, Value]:
    packed, piv = k.lu(mat)
    rows = k.pivots_to_permutation(piv)
    st_f = tr.emit("check", k.all(k.isfinite(packed)), otherwise=2)[0]
    gd = _guard(tr, packed, st_f)
    res = checks.resolved(k.abs(k.diagonal(gd)), k.max(k.abs(k.triu(gd)), axis=1))
    st_p = tr.emit("check", res, otherwise=2)[0]
    return gd, rows, st_f, st_p


def _lu_solve(tr: Builder, gd: Value, rows: Value, st_p: Value, rhs: Value) -> Value:
    y = k.solve_triangular(gd, k.gather(rhs, rows), lower=True, orientation="plain", unit=True)
    raw = k.solve_triangular(gd, y, lower=False, orientation="plain", unit=False)
    return _guard(tr, raw, st_p)


def _diag_prep(tr: Builder, d_vec: Value) -> tuple[Value, Value]:
    nz = k.logical_and(k.isfinite(d_vec), k.ne(d_vec, k.constant(value=0.0, dtype=_DT)))
    prot = k.where(nz, d_vec, k.constant(value=1.0, dtype=_DT))
    st_d = tr.emit("check", k.all(nz), otherwise=2)[0]
    return prot[:, None], st_d


def _diag_solve(tr: Builder, row: Value, st_d: Value, rhs: Value) -> Value:
    return _guard(tr, k.div(rhs, row), st_d)


def _finalize(tr: Builder, val: Value, *, mask: bool = True) -> Output:
    cols = val.shape[1:]
    prior = tr.result(val, columns=cols).status
    ok_p = k.eq(prior, k.constant(value=0, dtype=_I32))
    t_lit = k.constant(value=True, dtype=np.dtype(bool))
    holds = k.logical_and(t_lit, k.all(k.isfinite(val), axis=(0,)))
    test = k.where(ok_p, holds, t_lit)
    st_fin = tr.emit("check", test, otherwise=2, per_column=True)[0]
    vg = _guard(tr, val, st_fin)
    res = tr.result(vg, columns=cols)
    if not mask:
        return Output(vg, res.status)
    ok_t = k.eq(res.status, k.constant(value=0, dtype=_I32))
    masked = k.where(ok_t, vg, k.constant(value=np.nan, dtype=_DT))
    return Output(masked, res.status)


def _edit(program: Program, ins, **changes) -> Program:
    new = replace(ins, **changes)
    assert new != ins and any(i is ins for i in program.body)
    return replace(program, body=tuple(new if i is ins else i for i in program.body))


def _only(program: Program, op: str, at: int = 0, **static):
    found = [i for i in program.body if i.op == op and static.items() <= dict(i.static).items()]
    return found[at]


def _producer(program: Program, v: Value):
    return next(i for i in program.body if v in i.outputs)


def _shared_contraction(program: Program) -> Value:
    guarded = _producer(program, program.results[0].value).inputs[1]
    return _producer(program, guarded).inputs[0]


def _regions(program: Program):
    shared = _shared_contraction(program)
    return [i for i in program.body if i.op == "getitem" and i.inputs == (shared,)]


def _appended(program: Program, ins, **changes) -> Program:
    changes.setdefault("outputs", tuple(replace(v) for v in ins.outputs))
    return replace(program, body=(*program.body, replace(ins, **changes)))


def build_woodbury_on_block_program(*, extra_dead_op: bool = False) -> Program:
    """Build a real executable `stx.ir.Program` for Woodbury on top of 2x2 Block elimination."""
    p, q, r, m = 2, 2, 2, 2
    n = p + q
    ins = _mk_inputs((p, p), (p, q), (q, p), (q, q), (n, r), (r, n), (n, m))
    a, b, c, d, u, v, rhs = ins
    with Builder(ins, default_dtype=_DT) as tr:
        d_gd, d_rows, _, st_dp = _lu_factor(tr, d)
        k_sol = _lu_solve(tr, d_gd, d_rows, st_dp, c)
        schur = k.add(a, k.neg(k.matmul(b, k_sol)))
        s_gd, s_rows, _, st_sp = _lu_factor(tr, schur)
        u_top, u_bot = u[0:p], u[p:n]
        wu = _lu_solve(tr, d_gd, d_rows, st_dp, u_bot)
        srhs_u = k.add(u_top, k.neg(k.matmul(b, wu)))
        xu1 = _lu_solve(tr, s_gd, s_rows, st_sp, srhs_u)
        xu2 = k.add(wu, k.neg(k.matmul(k_sol, xu1)))
        base_u = k.concatenate((xu1, xu2), axis=0)
        b_top, b_bot = rhs[0:p], rhs[p:n]
        wb = _lu_solve(tr, d_gd, d_rows, st_dp, b_bot)
        srhs_b = k.add(b_top, k.neg(k.matmul(b, wb)))
        xb1 = _lu_solve(tr, s_gd, s_rows, st_sp, srhs_b)
        xb2 = k.add(wb, k.neg(k.matmul(k_sol, xb1)))
        base_b = k.concatenate((xb1, xb2), axis=0)
        eye = k.eye(n=r, dtype=_DT)
        core = k.add(eye, k.matmul(v, base_u))
        proj = k.matmul(v, base_b)
        c_gd, c_rows, _, st_cp = _lu_factor(tr, core)
        z = _lu_solve(tr, c_gd, c_rows, st_cp, proj)
        ans = k.add(base_b, k.neg(k.matmul(base_u, z)))
        out = _finalize(tr, ans)
    prog = tr.finish((out,))
    if extra_dead_op:
        prog = _appended(prog, _only(prog, "add"))
    return prog


def build_schur_by_woodbury_program() -> Program:
    """Build a real executable `stx.ir.Program` for Schur complement solved by Woodbury."""
    p, q, m = 3, 2, 2
    n = p + q
    ins = _mk_inputs((p,), (p, q), (q, p), (q, q), (n, m))
    d_vec, b, c, d_mat, rhs = ins
    with Builder(ins, default_dtype=_DT) as tr:
        d_gd, d_rows, _, st_dp = _lu_factor(tr, d_mat)
        k_sol = _lu_solve(tr, d_gd, d_rows, st_dp, c)
        b_top, b_bot = rhs[0:p], rhs[p:n]
        w_sol = _lu_solve(tr, d_gd, d_rows, st_dp, b_bot)
        srhs = k.add(b_top, k.neg(k.matmul(b, w_sol)))
        d_row, st_div = _diag_prep(tr, d_vec)
        base_u = _diag_solve(tr, d_row, st_div, k.neg(b))
        base_b = _diag_solve(tr, d_row, st_div, srhs)
        eye = k.eye(n=q, dtype=_DT)
        core = k.add(eye, k.matmul(k_sol, base_u))
        proj = k.matmul(k_sol, base_b)
        c_gd, c_rows, _, st_cp = _lu_factor(tr, core)
        z = _lu_solve(tr, c_gd, c_rows, st_cp, proj)
        x1 = k.add(base_b, k.neg(k.matmul(base_u, z)))
        x2 = k.add(w_sol, k.neg(k.matmul(k_sol, x1)))
        ans = k.concatenate((x1, x2), axis=0)
        out = _finalize(tr, ans)
    return tr.finish((out,))


def build_mixed_plan_program(
    *,
    status_mutation: str | None = None,
    solve_reads_in2: bool = False,
    drop_mask: bool = False,
) -> Program:
    """Build the real planner `#137` mixed plan (equal 2x2 axes, 2+2 blocks)."""
    rng = np.random.default_rng(0)
    ma = rng.standard_normal((2, 2))
    mb = rng.standard_normal((2, 2))
    mx = rng.standard_normal((4, 2))
    vd = np.array([2.0, -3.0])
    mt = rng.standard_normal((2, 2)) + 6.0 * np.eye(2)
    with stx.use_backend("numpy"):
        kop = stx.kron(stx.dense(ma), stx.dense(mb))
        bd = stx.block_diag(stx.diag(vd), stx.dense(mt))
        prog = stx.plan((stx.apply(kop, mx), stx.apply(stx.inv(bd) @ kop, mx)))._program
    if solve_reads_in2:
        for reg_ins in _regions(prog):
            prog = _edit(prog, reg_ins, inputs=(prog.inputs[2],))
    if drop_mask:
        first, *rest = prog.results
        unmasked = _producer(prog, first.value).inputs[1]
        prog = replace(prog, results=(replace(first, value=unmasked), *rest))
    if status_mutation == "solve_on_contraction":
        first, second, *rest = prog.results
        prog = replace(prog, results=(replace(first, status=second.status), second, *rest))
    elif status_mutation == "contraction_on_solve":
        first, second, *rest = prog.results
        prog = replace(prog, results=(first, replace(second, status=first.status), *rest))
    elif status_mutation == "exchanged":
        first, second, *rest = prog.results
        swapped = (replace(first, status=second.status), replace(second, status=first.status))
        prog = replace(prog, results=(*swapped, *rest))
    return prog


def _woodbury_on_block_case():
    p, q, r, m = 2, 2, 2, 2
    n = p + q
    trace = rel.encode_program(build_woodbury_on_block_program())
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


def _schur_by_woodbury_case():
    p, q, m = 3, 2, 2
    n = p + q
    trace = rel.encode_program(build_schur_by_woodbury_program())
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


def _mixed_plan_case(**kwargs):
    m, n, p, q, r = 2, 2, 2, 2, 2
    a, b = 2, 2
    trace = rel.encode_program(build_mixed_plan_program(**kwargs))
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


def test_prototype_loc_cap_and_import_isolation():
    """Prototype stays strictly under 1,500 LOC and imports no Lane 1 modules."""
    lean_loc = len(LEAN_RELATIONAL.read_text(encoding="utf-8").splitlines())
    py_loc = len(PY_RELATIONAL.read_text(encoding="utf-8").splitlines())
    assert lean_loc + py_loc < 1500, (lean_loc, py_loc)

    forbidden = {"_guarantees", "_rationals", "_enclosures", "_budgets", "_dyadic", "_checked"}
    tree = ast.parse(PY_RELATIONAL.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not any(part in forbidden for part in mod.split(".")), mod
            for alias in node.names:
                assert alias.name not in forbidden, alias.name


def test_independent_query_rendering_handles_arbitrary_nesting():
    wb_op = rel.UpdateOp(
        rel.BlockOp(
            rel.InputMatrix(0, 2, 2),
            rel.InputMatrix(1, 2, 2),
            rel.InputMatrix(2, 2, 2),
            rel.InputMatrix(3, 2, 2),
        ),
        rel.InputMatrix(4, 4, 2),
        rel.InputMatrix(5, 2, 4),
    )
    sw_op = rel.BlockOp(
        rel.InputDiag(0, 3),
        rel.InputMatrix(1, 3, 2),
        rel.InputMatrix(2, 2, 3),
        rel.InputMatrix(3, 2, 2),
    )
    assert rel.op_dim(wb_op) == 4
    assert rel.op_dim(sw_op) == 5
    assert rel.op_slots(wb_op) == {0, 1, 2, 3, 4, 5}
    assert rel.op_slots(sw_op) == {0, 1, 2, 3}
    assert "Block.blocks" in rel.render_op_matrix(wb_op)
    assert "Matrix.diagonal" in rel.render_op_matrix(sw_op)


def test_emitted_certificates_compose_local_contracts_with_zero_per_combo_code():
    for builder, required_theorems in (
        (
            _woodbury_on_block_case,
            (
                "Program.Holds",
                "success_cone",
                "allSites.Nodup",
                "woodbury_solves",
                "schur_solves",
                "factors_solves",
            ),
        ),
        (
            _schur_by_woodbury_case,
            (
                "Program.Holds",
                "success_cone",
                "allSites.Nodup",
                "schur_solves",
                "woodbury_solves",
                "diag_solves",
                "factors_solves",
            ),
        ),
        (
            _mixed_plan_case,
            (
                "Program.Holds",
                "success_cone",
                "allSites.Nodup",
                "kron_action_holds",
                "block_diag_solves",
                "diag_solves",
                "factors_solves",
            ),
        ),
    ):
        trace, bundles = builder()
        source = rel.emit_certificate(trace, bundles)
        for token in required_theorems:
            assert token in source, token
        assert "decide +kernel" in source
        assert "collectAxioms" in source
        assert "sorry" not in source and "native_decide" not in source


def test_numerical_agreement_for_composed_algorithms():
    """Execute all three real `stx.ir.Program`s on NumPy and verify exact agreement."""
    rng = np.random.default_rng(143)
    np_be = by_name("numpy")

    # (a) Woodbury on Block
    a = rng.standard_normal((2, 2)) + 4.0 * np.eye(2)
    b = rng.standard_normal((2, 2)) * 0.2
    c = rng.standard_normal((2, 2)) * 0.2
    d = rng.standard_normal((2, 2)) + 4.0 * np.eye(2)
    u = rng.standard_normal((4, 2)) * 0.3
    v = rng.standard_normal((2, 4)) * 0.3
    rhs = rng.standard_normal((4, 2))
    (out_wb,) = run(build_woodbury_on_block_program(), (a, b, c, d, u, v, rhs), backend=np_be)
    assert not np.any(out_wb.status)
    np.testing.assert_allclose(
        out_wb.value,
        np.linalg.solve(np.block([[a, b], [c, d]]) + u @ v, rhs),
        rtol=1e-12,
        atol=1e-12,
    )

    # (b) Schur solved by Woodbury
    d_vec = np.array([2.5, -3.0, 4.0])
    b2 = rng.standard_normal((3, 2)) * 0.3
    c2 = rng.standard_normal((2, 3)) * 0.3
    d2 = rng.standard_normal((2, 2)) + 5.0 * np.eye(2)
    rhs2 = rng.standard_normal((5, 2))
    (out_sw,) = run(build_schur_by_woodbury_program(), (d_vec, b2, c2, d2, rhs2), backend=np_be)
    assert not np.any(out_sw.status)
    np.testing.assert_allclose(
        out_sw.value,
        np.linalg.solve(np.block([[np.diag(d_vec), b2], [c2, d2]]), rhs2),
        rtol=1e-12,
        atol=1e-12,
    )

    # (c) #137 mixed plan (real planner): Kronecker action + BlockDiag solve
    ma = rng.standard_normal((2, 2))
    mb = rng.standard_normal((2, 2))
    mx = rng.standard_normal((4, 2))
    vd = np.array([2.0, -3.0])
    mt = rng.standard_normal((2, 2)) + 4.0 * np.eye(2)
    o0, o1, *_ = run(build_mixed_plan_program(), (ma, mb, mx, vd, mt), backend=np_be)
    assert not np.any(o0.status) and not np.any(o1.status)
    y_ref = np.kron(ma, mb) @ mx
    z_ref = np.linalg.solve(
        np.block([[np.diag(vd), np.zeros((2, 2))], [np.zeros((2, 2)), mt]]), y_ref
    )
    np.testing.assert_allclose(o0.value, y_ref, rtol=1e-12)
    np.testing.assert_allclose(o1.value, z_ref, rtol=1e-12)


@pytest.mark.parametrize(
    "mutation",
    [
        "empty_inputs",
        "non_contiguous_slots",
        "duplicate_extra",
        "undefined_operand",
        "wrong_arity",
        "missing_scale_weight",
        "duplicate_port",
        "undefined_port_reg",
    ],
)
def test_validate_trace_rejects_malformed_ssa(mutation):
    patterns = {
        "empty_inputs": "input slots",
        "non_contiguous_slots": "0..n-1",
        "duplicate_extra": "Duplicate register",
        "undefined_operand": "undefined register",
        "wrong_arity": "expected 2 operands",
        "missing_scale_weight": "Invalid rational weight",
        "duplicate_port": "Duplicate output port",
        "undefined_port_reg": "undefined reg",
    }
    trace, _ = _schur_by_woodbury_case()
    if mutation == "empty_inputs":
        bad = replace(trace, input_slots=())
    elif mutation == "non_contiguous_slots":
        bad = replace(
            trace, input_slots=(replace(trace.input_slots[0], index=2), *trace.input_slots[1:])
        )
    elif mutation == "duplicate_extra":
        dup = replace(trace.views[0], step=999)
        bad = replace(trace, views=(*trace.views, dup))
    elif mutation == "undefined_operand":
        bad = replace(
            trace, steps=(*trace.steps, rel.ArithStep("bad", 999, "add", ("ghost", "in0"), (3, 3)))
        )
    elif mutation == "wrong_arity":
        bad = replace(
            trace, steps=(*trace.steps, rel.ArithStep("bad", 999, "mul", ("in1",), (3, 2)))
        )
    elif mutation == "missing_scale_weight":
        bad = replace(
            trace,
            steps=(*trace.steps, rel.ArithStep("bad", 999, "scale", ("in1",), (3, 2), weight=None)),
        )
    elif mutation == "duplicate_port":
        bad = replace(trace, ports=(trace.ports[0], replace(trace.ports[0], finite_site=99)))
    else:
        bad = replace(trace, ports=(replace(trace.ports[0], value_reg="missing"),))
    with pytest.raises(Unsupported) as exc_info:
        rel.validate_trace(bad)
    assert re.search(patterns[mutation], str(exc_info.value)), exc_info.value


def test_r1_blockers_site_witness_guard_step_and_port_binding():
    """Assert specific rejection reasons for every Critic R1 and Opus B1-B3 blocker."""
    wb_trace, wb_bundles = _woodbury_on_block_case()
    mx_trace, mx_bundles = _mixed_plan_case()

    # Opus B1a: Woodbury-on-Block where Schur & core factorizations both claim D's sites (1, 2)
    b1a = replace(
        wb_trace,
        kernels=tuple(
            replace(x, sites=(1, 2)) if x.name in ("f1", "f2") else x for x in wb_trace.kernels
        ),
    )
    with pytest.raises(Unsupported, match="Duplicate status site"):
        rel.emit_certificate(b1a, wb_bundles)

    # Opus B1b: #137 mixed plan where divisor claims block's site 2
    b1b = replace(
        mx_trace,
        kernels=tuple(replace(x, sites=(2,)) if x.name == "dinv0" else x for x in mx_trace.kernels),
    )
    with pytest.raises(Unsupported, match="Duplicate status site"):
        rel.emit_certificate(b1b, mx_bundles)

    # Critic: factor_site = divisor_site = 3
    crit_dup = replace(
        mx_trace,
        kernels=tuple(replace(x, sites=(3, 2)) if x.name == "f0" else x for x in mx_trace.kernels),
    )
    with pytest.raises(Unsupported, match="Duplicate status site"):
        rel.emit_certificate(crit_dup, mx_bundles)

    # Opus B1c: core witness colliding with D's witness ("wF0")
    b1c = replace(
        wb_trace,
        kernels=tuple(replace(x, witness="wF0") if x.name == "f2" else x for x in wb_trace.kernels),
    )
    with pytest.raises(Unsupported, match="Duplicate witness"):
        rel.emit_certificate(b1c, wb_bundles)

    # Critic: empty factor_guard on dependent Schur factorization (f1 depends on D's sites 1, 2)
    empty_fg = replace(
        wb_trace,
        kernels=tuple(replace(x, guard=()) if x.name == "f1" else x for x in wb_trace.kernels),
    )
    with pytest.raises(Unsupported, match="missing upstream sites"):
        rel.emit_certificate(empty_fg, wb_bundles)

    # Critic: out-of-range (999) factor_guard
    oor_fg = replace(
        wb_trace,
        kernels=tuple(
            replace(x, guard=(1, 2, 999)) if x.name == "f1" else x for x in wb_trace.kernels
        ),
    )
    with pytest.raises(Unsupported, match="unknown/future sites"):
        rel.emit_certificate(oor_fg, wb_bundles)

    # Critic: steps 900/901 on BlockDiag children before stack
    steps_900 = replace(
        mx_trace,
        steps=tuple(
            replace(x, step=900, guard_step=902) if x.name == "s2" else x for x in mx_trace.steps
        ),
        kernels=tuple(replace(x, step=901) if x.name == "sol0" else x for x in mx_trace.kernels),
    )
    with pytest.raises(Unsupported, match="stack 'stack0' reads undefined register"):
        rel.emit_certificate(steps_900, mx_bundles)

    # Opus B2: base-solve stacks placed at step 999 after the answer
    b2 = replace(
        wb_trace,
        views=tuple(replace(x, step=999) if x.name == "stack0" else x for x in wb_trace.views),
    )
    with pytest.raises(Unsupported, match="s15 reads undefined register 'stack0'"):
        rel.emit_certificate(b2, wb_bundles)

    # Opus B3 & Critic: ALL THREE #137 real-Program status swaps rejected (none byte-identical)
    for mut, pat in (
        ("solve_on_contraction", "Port 'out0' status"),
        ("contraction_on_solve", "Port 'out1' status"),
        ("exchanged", "Port 'out0' status"),
    ):
        with pytest.raises(Unsupported, match=pat):
            rel.emit_certificate(*_mixed_plan_case(status_mutation=mut))

    # Critic: real-Program dropped safety mask rejected by encode_program
    with pytest.raises(Unsupported, match="Primary outputs must precede kept factor records"):
        rel.encode_program(build_mixed_plan_program(drop_mask=True))

    # Critic: real-Program solve -> in2 emits a DISTINCT cert (referencing in2, not cast2)
    good_src = rel.emit_certificate(mx_trace, mx_bundles)
    in2_tr, in2_b = _mixed_plan_case(solve_reads_in2=True)
    in2_src = rel.emit_certificate(in2_tr, in2_b)
    assert in2_src != good_src

    # Opus B3: declared output register mismatching bundle port
    bad_reg = replace(wb_trace, ports=(replace(wb_trace.ports[0], value_reg="stack1"),))
    with pytest.raises(Unsupported, match="Port 'out0' value"):
        rel.emit_certificate(bad_reg, wb_bundles)

    # Opus B3: leftover/unused instruction rejected in BOTH real IRProgram AND SSATrace
    with pytest.raises(Unsupported, match="every instruction accounted for"):
        rel.encode_program(build_woodbury_on_block_program(extra_dead_op=True))
    extra_step = replace(
        wb_trace,
        steps=(*wb_trace.steps, rel.ArithStep("dead0", 999, "add", ("in0", "in0"), (2, 2))),
    )
    with pytest.raises(Unsupported, match="Unused/leftover trace entries"):
        rel.emit_certificate(extra_step, wb_bundles)

    # Critic: identifier / witness / weight / view injection rejected
    bad_tag_b = (wb_bundles[0]._replace(derivation=wb_bundles[0].derivation._replace(tag="sorry")),)
    with pytest.raises(Unsupported, match="Invalid derivation tag"):
        rel.emit_certificate(wb_trace, bad_tag_b)
    bad_wit = replace(
        wb_trace,
        kernels=tuple(
            replace(x, witness="w; sorry") if x.name == "f0" else x for x in wb_trace.kernels
        ),
    )
    with pytest.raises(Unsupported, match="Invalid factor witness"):
        rel.emit_certificate(bad_wit, wb_bundles)
    bad_wt = replace(
        wb_trace,
        steps=tuple(replace(x, weight="1; sorry") if x.name == "s1" else x for x in wb_trace.steps),
    )
    with pytest.raises(Unsupported, match="Invalid rational weight"):
        rel.emit_certificate(bad_wt, wb_bundles)
    bad_vw = replace(
        mx_trace,
        views=tuple(
            replace(x, spec=".reshape; sorry") if x.name == "cast0" else x for x in mx_trace.views
        ),
    )
    with pytest.raises(Unsupported, match="Invalid cast view"):
        rel.emit_certificate(bad_vw, mx_bundles)


def test_real_planner_programs_encode_and_reject_unsupported_shapes_cleanly():
    """Opus B2: encode real `stx.plan` outputs and raise `Unsupported` on bad ops/shapes."""
    rng = np.random.default_rng(7)
    a = rng.standard_normal((2, 2)) + 5.0 * np.eye(2)
    b = rng.standard_normal((2, 2)) * 0.2
    c = rng.standard_normal((2, 2)) * 0.2
    d = rng.standard_normal((2, 2)) + 5.0 * np.eye(2)
    u = rng.standard_normal((4, 2)) * 0.2
    v = rng.standard_normal((2, 4)) * 0.2
    rhs4 = rng.standard_normal((4, 2))
    rhs2 = rng.standard_normal((2, 2))
    dv3 = np.array([2.5, -3.0, 4.0])
    b32 = rng.standard_normal((3, 2)) * 0.2
    c23 = rng.standard_normal((2, 3)) * 0.2
    rhs5 = rng.standard_normal((5, 2))
    with stx.use_backend("numpy"):
        blk = stx.block([[stx.dense(a), stx.dense(b)], [stx.dense(c), stx.dense(d)]])
        wb = blk + stx.low_rank(u, v.T)
        sw = stx.block([[stx.diag(dv3), stx.dense(b32)], [stx.dense(c23), stx.dense(d)]])
        kop = stx.kron(stx.dense(a), stx.dense(d))
        bd = stx.block_diag(stx.diag(np.array([2.0, -3.0])), stx.dense(d))
        planner_progs = {
            "mixed137": stx.plan(
                (stx.apply(kop, rhs4), stx.apply(stx.inv(bd) @ kop, rhs4))
            )._program,
            "dense": stx.plan(stx.apply(stx.inv(stx.dense(a)), rhs2))._program,
            "diagonal": stx.plan(
                stx.apply(stx.inv(stx.diag(dv3)), rng.standard_normal((3, 2)))
            )._program,
            "block": stx.plan(stx.apply(stx.inv(blk), rhs4))._program,
            "woodbury_on_block": stx.plan(stx.apply(stx.inv(wb), rhs4))._program,
            "schur_by_woodbury": stx.plan(stx.apply(stx.inv(sw), rhs5))._program,
        }
        for name, prog in planner_progs.items():
            tr = rel.encode_program(prog)
            assert tr.ports, name

        # Unsupported shapes / ops / dtypes must raise Unsupported cleanly (never raw errors)
        bad_progs = [
            stx.plan(stx.apply(stx.inv(stx.dense(a + 0j)), rhs2 + 0j))._program,
            stx.plan(stx.apply(stx.inv(stx.dense(a)), rhs2[:, 0]))._program,
            stx.plan(
                stx.apply(stx.inv(stx.assume(stx.dense(a @ a.T), stx.positive_definite)), rhs2)
            )._program,
        ]
        for bad in bad_progs:
            with pytest.raises(Unsupported):
                rel.encode_program(bad)


def test_real_program_kernel_and_predicate_mutations_are_rejected():
    """Critic R2 & Opus B1: reject all kernel, pivot, guard, and predicate mutations."""
    base = build_mixed_plan_program()
    low = _only(base, "solve_triangular", lower=True)
    up = _only(base, "solve_triangular", lower=False)
    lu_ins = _only(base, "lu")
    gather = _only(base, "gather")
    div_ins = _only(base, "div")
    div_gd = next(i for i in base.body if i.op == "guard" and i.inputs[0] is div_ins.outputs[0])
    diag_ins = _only(base, "diagonal")
    triu_ins = _only(base, "triu")
    max_ins = _only(base, "max", axis=1)
    gt_ins = _only(base, "gt")
    ne_ins = _only(base, "ne")

    def _with_static(ins, **updates):
        st = {**dict(ins.static), **updates}
        return tuple(st.items())

    # 1. Both solve_triangular transposed
    p_both_t = _edit(
        _edit(base, low, static=_with_static(low, orientation="transpose")),
        up,
        static=_with_static(up, orientation="transpose"),
    )
    # 2. Upper-only solve_triangular transposed
    p_up_t = _edit(base, up, static=_with_static(up, orientation="transpose"))
    # 3. gather reads raw LU pivots instead of pivots_to_permutation
    p_raw_piv = _edit(base, gather, inputs=(gather.inputs[0], lu_ins.outputs[1]))
    # 4. check with otherwise=0 on factor finite, factor pivot, and divisor checks
    chks = [i for i in base.body if i.op == "check" and not i.outputs[0].per_column]
    p_zero_checks = [_edit(base, ch, static=(("otherwise", 0),)) for ch in chks]
    # 5. Skipped lower solve (upper reads gather directly)
    p_skip_low = replace(
        _edit(base, up, inputs=(up.inputs[0], gather.outputs[0])),
        body=tuple(
            i
            for i in _edit(base, up, inputs=(up.inputs[0], gather.outputs[0])).body
            if i is not low
        ),
    )
    # 6. Skipped pivots_to_permutation (removed + gather reads raw piv)
    p2p = _only(base, "pivots_to_permutation")
    p_skip_p2p = replace(p_raw_piv, body=tuple(i for i in p_raw_piv.body if i is not p2p))
    # 7. Removed divisor guard (guard drops divisor check)
    p_drop_div_gd = _edit(
        base,
        div_gd,
        inputs=(div_gd.inputs[0],),
        outputs=(replace(div_gd.outputs[0], guards=()),),
    )
    # 8. Wrong diagonal offset=1
    p_diag_off = _edit(base, diag_ins, static=(("offset", 1),))
    # 9. Wrong triu k=5
    p_triu_k = _edit(base, triu_ins, static=(("k", 5),))
    # 10. Wrong max axis=0 (pivot scale over rows)
    p_max_ax = _edit(base, max_ins, static=(("axis", 0),))
    # 11. Weakened / inverted pivot predicate (gt -> ge, and abs(diag) >= 0)
    p_gt_to_ge = _edit(base, gt_ins, op="ge")
    zero_f = Value((), _DT)
    p_ge_zero = _edit(base, gt_ins, op="ge", inputs=(gt_ins.inputs[0], zero_f))
    # 12. Inverted divisor predicate (ne -> eq)
    p_ne_to_eq = _edit(base, ne_ins, op="eq")

    mutations = [
        ("both_solve_triangular_transpose", p_both_t),
        ("upper_solve_triangular_transpose", p_up_t),
        ("gather_raw_lu_pivots", p_raw_piv),
        *[(f"check_otherwise_0_{idx}", p) for idx, p in enumerate(p_zero_checks)],
        ("skipped_lower_solve", p_skip_low),
        ("skipped_pivots_to_permutation", p_skip_p2p),
        ("removed_divisor_guard", p_drop_div_gd),
        ("diagonal_offset_1", p_diag_off),
        ("triu_k_5", p_triu_k),
        ("pivot_scale_axis_0", p_max_ax),
        ("pivot_gt_to_ge", p_gt_to_ge),
        ("pivot_ge_zero", p_ge_zero),
        ("divisor_ne_to_eq", p_ne_to_eq),
    ]
    for name, mutated in mutations:
        with pytest.raises(Unsupported, match=".*") as exc_info:
            rel.encode_program(mutated)
        assert str(exc_info.value), name


def test_issue_137_controls_at_program_level():
    """Run all #137 SPELLINGS, BROKEN, LEFTOVERS, and MUTATIONS on real planner program."""
    base = build_mixed_plan_program()
    _, bundles = _mixed_plan_case()
    baseline_src = rel.emit_certificate(rel.encode_program(base), bundles)

    def _respelled(prog, op, key, value, spelling, dtype=None):
        body = []
        for ins in prog.body:
            st = dict(ins.static)
            old = st.get(key)
            if ins.op == op and type(old) is type(value) and old == value:
                if dtype is None or st["dtype"] == np.dtype(dtype):
                    st[key] = spelling
                    ins = replace(ins, static=tuple(st.items()))
            body.append(ins)
        return replace(prog, body=tuple(body))

    def _first_row(spelling, prog):
        region, _ = _regions(prog)
        (((kind, _, stop, step),),) = dict(region.static).values()
        st = (("index", ((kind, spelling, stop, step),)),)
        return replace(
            prog, body=tuple(replace(i, static=st) if i is region else i for i in prog.body)
        )

    st_kw = {"op": "constant", "key": "value", "value": 0, "dtype": "int32"}
    spellings = {
        "float_row": partial(_first_row, 0.0),
        "bool_row": partial(_first_row, False),
        "float_axis": partial(_respelled, op="all", key="axis", value=(0,), spelling=(0.0,)),
        "bool_axis": partial(_respelled, op="all", key="axis", value=(0,), spelling=(False,)),
        "float_status": partial(_respelled, **st_kw, spelling=0.0),
        "bool_status": partial(_respelled, **st_kw, spelling=False),
        "bool_stack": partial(_respelled, op="concatenate", key="axis", value=0, spelling=False),
        "integer_flag": partial(
            _respelled, op="solve_triangular", key="unit", value=True, spelling=1
        ),
        "float_code": partial(_respelled, op="check", key="otherwise", value=2, spelling=2.0),
        "bool_exchange": partial(_respelled, op="moveaxis", key="source", value=0, spelling=False),
    }
    for name, fn in spellings.items():
        with pytest.raises(Unsupported):
            rel.encode_program(fn(base))

    def _other_axis(op, axis, prog):
        ins = _only(prog, op, axis=axis)
        return _edit(prog, ins, static=(("axis", (1,) if axis == (0,) else 0),))

    def _other_prior(prog, make):
        final = _producer(prog, prog.results[0].value).inputs[1].guards[-1]
        test = _producer(prog, _producer(prog, final).inputs[0])
        cmp_i = _producer(prog, test.inputs[0])
        extra, prior = make(cmp_i.inputs[0])
        body = []
        for i in prog.body:
            if i is cmp_i:
                body.extend(extra)
                i = replace(i, inputs=(prior, i.inputs[1]))
            body.append(i)
        return replace(prog, body=tuple(body))

    def _incompat_zeros(prog):
        zs = _only(prog, "zeros")

        def make(prior):
            st = {**dict(zs.static), "shape": (3,)}
            longer = replace(
                zs, static=tuple(st.items()), outputs=(replace(zs.outputs[0], shape=(3,)),)
            )
            join = _producer(prog, prior)
            join = replace(join, inputs=(*longer.outputs, prior), outputs=(replace(prior),))
            return (longer, join), join.outputs[0]

        return _other_prior(prog, make)

    def _sub_rows(prog):
        first, _ = _regions(prog)
        g = _only(prog, "gather")
        return _edit(prog, g, inputs=(first.outputs[0], g.inputs[1]))

    def _recomp(prog):
        shared = _shared_contraction(prog)
        first, _ = _regions(prog)
        cast = _producer(prog, shared)
        again = replace(cast, outputs=(replace(shared),))
        body = []
        for i in prog.body:
            body.append(replace(i, inputs=again.outputs) if i is first else i)
            if i is cast:
                body.append(again)
        return replace(prog, body=tuple(body))

    def _in_region(prog):
        first, _ = _regions(prog)
        q = next(i for i in prog.body if i.op == "div" and i.inputs[0] is first.outputs[0])
        return _edit(prog, q, inputs=(prog.inputs[0], q.inputs[1]))

    broken = {
        "incompatible_zeros": _incompat_zeros,
        "input_as_status": lambda p: replace(
            p, results=(replace(p.results[0], status=p.inputs[3]), *p.results[1:])
        ),
        "input_as_prior": lambda p: _other_prior(p, lambda _: ((), p.inputs[3])),
        "input_as_region": _in_region,
        "finite_test_over_columns": partial(_other_axis, "all", (0,)),
        "pivot_scale_over_rows": partial(_other_axis, "max", 1),
        "substituted_rows": _sub_rows,
        "recomputed_register": _recomp,
    }
    for name, fn in broken.items():
        with pytest.raises(Unsupported):
            rel.encode_program(fn(base))

    leftovers = {
        "reshape": lambda p: _appended(p, _only(p, "reshape")),
        "moveaxis": lambda p: _appended(p, _only(p, "moveaxis")),
        "matmul": lambda p: _appended(p, _only(p, "matmul")),
        "region": lambda p: _appended(p, _regions(p)[0]),
        "constant": lambda p: _appended(p, _only(p, "constant")),
        "zeros": lambda p: _appended(p, _only(p, "zeros")),
        "check": lambda p: _appended(p, _only(p, "check")),
        "no_result": lambda p: _appended(p, _only(p, "reshape"), outputs=()),
    }
    for name, fn in leftovers.items():
        with pytest.raises(Unsupported):
            rel.encode_program(fn(base))

    def _plain_cast(prog, at):
        ex = _only(prog, "moveaxis", at)
        rs = next(i for i in prog.body if i.op == "reshape" and i.inputs == ex.outputs)
        p2 = _edit(prog, rs, inputs=ex.inputs)
        return replace(p2, body=tuple(i for i in p2.body if i is not ex))

    def _exch_reg(prog):
        r0, r1 = _regions(prog)
        return _edit(_edit(prog, r0, static=r1.static), r1, static=r0.static)

    def _fac_ord(prog):
        a0, b0, *_ = prog.inputs
        l0, r0 = [i for i in prog.body if i.op == "matmul"]
        return _edit(_edit(prog, l0, inputs=(b0, l0.inputs[1])), r0, inputs=(a0, r0.inputs[1]))

    def _chg_red(prog):
        a0, *_ = prog.inputs
        _, r0 = [i for i in prog.body if i.op == "matmul"]
        return _edit(prog, r0, inputs=(a0, r0.inputs[1]))

    def _sub_blk(prog):
        return _edit(prog, _only(prog, "lu"), inputs=prog.inputs[1:2])

    # 6 structural/arithmetic mutations must emit strictly distinct Lean certs (verified in Lean)
    for name, fn in (
        ("axis_reversal", partial(_plain_cast, at=0)),
        ("flatten_without_exchange", partial(_plain_cast, at=1)),
        ("exchanged_regions", _exch_reg),
        ("factor_order", _fac_ord),
        ("changed_reduction", _chg_red),
        ("substituted_block", _sub_blk),
    ):
        src = rel.emit_certificate(rel.encode_program(fn(base)), bundles)
        assert src != baseline_src, name
