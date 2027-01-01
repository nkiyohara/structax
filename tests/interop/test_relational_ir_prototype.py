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
    return tuple(Value(tuple(map(k.Poly.constant, sh)), _DT) for sh in shapes)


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
    value = program.results[0].value
    assert isinstance(value, Value)
    guarded = _producer(program, value).inputs[1]
    return _producer(program, guarded).inputs[0]


def _regions(program: Program):
    shared = _shared_contraction(program)
    return [i for i in program.body if i.op == "getitem" and i.inputs == (shared,)]


def _appended(program: Program, ins, **changes) -> Program:
    changes.setdefault("outputs", tuple(replace(v) for v in ins.outputs))
    return replace(program, body=(*program.body, replace(ins, **changes)))


def _kept_lu(
    tr: Builder, core: Value, rows: Value, gd: Value, ins: tuple[Value, ...]
) -> tuple[Output, ...]:
    recs = (tr.result(rows, columns=()), tr.result(gd, columns=()))
    return recs if core in ins else (tr.result(core, columns=()), *recs)


def build_woodbury_on_block_program(
    *, extra_dead_op: bool = False, drop_mask: bool = False
) -> Program:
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
        out = _finalize(tr, ans, mask=not drop_mask)
        kept = (
            *_kept_lu(tr, d, d_rows, d_gd, ins),
            *_kept_lu(tr, schur, s_rows, s_gd, ins),
            *_kept_lu(tr, core, c_rows, c_gd, ins),
        )
    prog = tr.finish((out, *kept))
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
        kept = (
            *_kept_lu(tr, d_mat, d_rows, d_gd, ins),
            *_kept_lu(tr, core, c_rows, c_gd, ins),
        )
    return tr.finish((out, *kept))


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
        assert isinstance(first.value, Value)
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
    out_wb, *_ = run(build_woodbury_on_block_program(), (a, b, c, d, u, v, rhs), backend=np_be)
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
    out_sw, *_ = run(build_schur_by_woodbury_program(), (d_vec, b2, c2, d2, rhs2), backend=np_be)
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
        kernels=tuple(
            replace(x, sites=(2,), guard=(2,)) if x.name == "dinv0" else x for x in mx_trace.kernels
        ),
    )
    with pytest.raises(Unsupported, match="Duplicate status site"):
        rel.emit_certificate(b1b, mx_bundles)

    # Critic: factor_site = divisor_site = 1
    crit_dup = replace(
        mx_trace,
        kernels=tuple(replace(x, sites=(1, 3)) if x.name == "f0" else x for x in mx_trace.kernels),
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
    with pytest.raises(Unsupported, match="missing safety mask"):
        rel.encode_program(build_woodbury_on_block_program(drop_mask=True))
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
    with pytest.raises(Unsupported, match="Unused/leftover instruction"):
        rel.encode_program(build_woodbury_on_block_program(extra_dead_op=True))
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
        planner_plans = {
            "mixed137": stx.plan((stx.apply(kop, rhs4), stx.apply(stx.inv(bd) @ kop, rhs4))),
            "dense": stx.plan(stx.apply(stx.inv(stx.dense(a)), rhs2)),
            "diagonal": stx.plan(stx.apply(stx.inv(stx.diag(dv3)), rng.standard_normal((3, 2)))),
            "block": stx.plan(stx.apply(stx.inv(blk), rhs4)),
            "woodbury_on_block": stx.plan(stx.apply(stx.inv(wb), rhs4)),
            "schur_by_woodbury": stx.plan(stx.apply(stx.inv(sw), rhs5)),
        }
        for name, pl in planner_plans.items():
            tr = rel.encode_program(pl._program, layout=pl._layout)
            assert tr.ports, name
            if pl._program.results[0].diagnostics:
                with pytest.raises(Unsupported, match="Residual diagnostics require layout"):
                    rel.encode_program(pl._program)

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
        ("both_solve_triangular_transpose", p_both_t, "Expected solve_triangular|missing pivot"),
        ("upper_solve_triangular_transpose", p_up_t, "Expected solve_triangular"),
        ("gather_raw_lu_pivots", p_raw_piv, "gather must read pivots_to_permutation|Bad LU wiring"),
        *[
            (f"check_otherwise_0_{idx}", p, "Expected check|Unused/leftover|missing pivot|guard")
            for idx, p in enumerate(p_zero_checks)
        ],
        ("skipped_lower_solve", p_skip_low, "missing pivot check site|Unused/leftover"),
        ("skipped_pivots_to_permutation", p_skip_p2p, "One row map and one guarded copy"),
        (
            "removed_divisor_guard",
            p_drop_div_gd,
            "Diagonal division missing divisor guard|nonempty value guard",
        ),
        ("diagonal_offset_1", p_diag_off, "Expected diagonal"),
        ("triu_k_5", p_triu_k, "Expected triu"),
        ("pivot_scale_axis_0", p_max_ax, "Expected max"),
        ("pivot_gt_to_ge", p_gt_to_ge, "Expected gt"),
        ("pivot_ge_zero", p_ge_zero, "Expected gt"),
        ("divisor_ne_to_eq", p_ne_to_eq, "Expected ne"),
    ]
    for name, mutated, pattern in mutations:
        with pytest.raises(Unsupported, match=".*") as exc_info:
            rel.encode_program(mutated)
        assert str(exc_info.value), name
        assert re.search(pattern, str(exc_info.value)), (name, exc_info.value)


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
        "float_row": (partial(_first_row, 0.0), "integer static size"),
        "bool_row": (partial(_first_row, False), "integer static size"),
        "float_axis": (
            partial(_respelled, op="all", key="axis", value=(0,), spelling=(0.0,)),
            "Expected all",
        ),
        "bool_axis": (
            partial(_respelled, op="all", key="axis", value=(0,), spelling=(False,)),
            "Expected all",
        ),
        "float_status": (
            partial(_respelled, **st_kw, spelling=0.0),
            "Expected constant|status compared to OK",
        ),
        "bool_status": (
            partial(_respelled, **st_kw, spelling=False),
            "Expected constant|status compared to OK",
        ),
        "bool_stack": (
            partial(_respelled, op="concatenate", key="axis", value=0, spelling=False),
            "Expected concatenate",
        ),
        "integer_flag": (
            partial(_respelled, op="solve_triangular", key="unit", value=True, spelling=1),
            "Expected solve_triangular|missing pivot check site",
        ),
        "float_code": (
            partial(_respelled, op="check", key="otherwise", value=2, spelling=2.0),
            "Expected check",
        ),
        "bool_exchange": (
            partial(_respelled, op="moveaxis", key="source", value=0, spelling=False),
            "exchange of the two leading axes|Unused/leftover",
        ),
    }
    for name, (fn, pat) in spellings.items():
        with pytest.raises(Unsupported) as exc_info:
            rel.encode_program(fn(base))
        assert re.search(pat, str(exc_info.value)), (name, exc_info.value)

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
        "incompatible_zeros": (_incompat_zeros, "OK status|status scope|column-preserving"),
        "input_as_status": (
            lambda p: replace(
                p, results=(replace(p.results[0], status=p.inputs[3]), *p.results[1:])
            ),
            "status compared to OK|Expected eq|status scope|Unused/leftover",
        ),
        "input_as_prior": (
            lambda p: _other_prior(p, lambda _: ((), p.inputs[3])),
            "status scope|status compared to OK|final finite|Unused/leftover",
        ),
        "input_as_region": (_in_region, "Unused/leftover"),
        "finite_test_over_columns": (partial(_other_axis, "all", (0,)), "Expected all"),
        "pivot_scale_over_rows": (partial(_other_axis, "max", 1), "Expected max"),
        "substituted_rows": (_sub_rows, "Unused/leftover"),
        "recomputed_register": (_recomp, "Unused/leftover|Expected paired row slices"),
    }
    for name, (fn, pat) in broken.items():
        with pytest.raises(Unsupported) as exc_info:
            rel.encode_program(fn(base))
        assert re.search(pat, str(exc_info.value)), (name, exc_info.value)

    leftovers = {
        "reshape": (lambda p: _appended(p, _only(p, "reshape")), "Unused/leftover"),
        "moveaxis": (lambda p: _appended(p, _only(p, "moveaxis")), "Unused/leftover"),
        "matmul": (lambda p: _appended(p, _only(p, "matmul")), "Unused/leftover"),
        "region": (lambda p: _appended(p, _regions(p)[0]), "Expected paired row slices"),
        "constant": (lambda p: _appended(p, _only(p, "constant")), "Unused/leftover"),
        "zeros": (lambda p: _appended(p, _only(p, "zeros")), "Unused/leftover"),
        "check": (lambda p: _appended(p, _only(p, "check")), "Unused/leftover"),
        "no_result": (
            lambda p: _appended(p, _only(p, "reshape"), outputs=()),
            "Leftover zero-output instruction",
        ),
    }
    for name, (fn, pat) in leftovers.items():
        with pytest.raises(Unsupported) as exc_info:
            rel.encode_program(fn(base))
        assert re.search(pat, str(exc_info.value)), (name, exc_info.value)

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


def test_r3_residual_kept_records_and_zero_fold_controls():
    """Critic & Opus R3 B2-B3: residual binding, kept records, block/Woodbury, zero-fold."""
    rng = np.random.default_rng(143)
    with stx.use_backend("numpy"):
        # 1. Critic R3: diag([2, 4]) solve — swap RHS b for x, and set tolerance to -1
        d_plan = stx.plan(stx.apply(stx.inv(stx.diag(np.array([2.0, 4.0]))), np.ones((2, 2))))
        dp = d_plan._program
        bem_d = _only(dp, "backward_error_metrics")
        swap_bx = _edit(
            dp, bem_d, inputs=(bem_d.inputs[0], bem_d.inputs[1], bem_d.inputs[1], bem_d.inputs[3])
        )
        le_d = _only(dp, "le")
        tol_c = _producer(dp, le_d.inputs[1])
        neg_tol = _edit(
            dp, tol_c, static=tuple((kk, -1.0 if kk == "value" else vv) for kk, vv in tol_c.static)
        )
        for bad_d, pat_d in (
            (swap_bx, "Residual must bind RHS|Residual diagnostics require layout"),
            (neg_tol, "Expected constant|Residual"),
        ):
            for lay in (None, d_plan._layout):
                with pytest.raises(Unsupported, match=pat_d):
                    rel.encode_program(bad_d, layout=lay)

        # 2. Critic R3: #137 duplicate kept records & empty kept records
        mx_prog = build_mixed_plan_program()
        dup_kept = replace(
            mx_prog, results=(*mx_prog.results[:2], mx_prog.results[2], mx_prog.results[2])
        )
        no_kept = replace(mx_prog, results=mx_prog.results[:2])
        with pytest.raises(Unsupported, match="Unexpected or duplicate kept factor record"):
            rel.encode_program(dup_kept)
        with pytest.raises(Unsupported, match="Missing kept factor result records"):
            rel.encode_program(no_kept)

        # 3. Opus R3: planner dense threshold
        a2 = rng.standard_normal((2, 2)) + 5.0 * np.eye(2)
        den_plan = stx.plan(stx.apply(stx.inv(stx.dense(a2)), np.ones((2, 2))))
        den_p = den_plan._program
        den_tol = _producer(den_p, _only(den_p, "le").inputs[1])
        den_bad = _edit(
            den_p,
            den_tol,
            static=tuple((kk, 1.0 if kk == "value" else vv) for kk, vv in den_tol.static),
        )
        for lay in (None, den_plan._layout):
            with pytest.raises(Unsupported, match="Expected constant|Residual"):
                rel.encode_program(den_bad, layout=lay)

        # 4. Opus R3: block controls (recomputed, predicate_dtype)
        b2 = rng.standard_normal((2, 2)) * 0.2
        c2 = rng.standard_normal((2, 2)) * 0.2
        d2 = rng.standard_normal((2, 2)) + 5.0 * np.eye(2)
        blk_op = stx.block([[stx.dense(a2), stx.dense(b2)], [stx.dense(c2), stx.dense(d2)]])
        blk_plan = stx.plan(
            stx.apply(stx.inv(blk_op), np.ones((4, 2))), limits=stx.Limits(max_dense_entries=8)
        )
        bp = blk_plan._program
        assert rel.encode_program(bp, layout=blk_plan._layout).ports
        bp_where = _producer(bp, bp.results[0].value)
        bp_guarded = _producer(bp, bp_where.inputs[1])
        concat = _producer(bp, _producer(bp, bp_guarded.inputs[0]).inputs[0])
        action = next(
            i
            for i in bp.body
            if i.op == "matmul"
            and _producer(bp, i.inputs[1]).op == "getitem"
            and _producer(bp, i.inputs[1]).inputs == concat.outputs
        )
        piece = _producer(bp, action.inputs[1])
        start = int(dict(piece.static)["index"][0][1])
        blk_val = concat.inputs[0] if start == 0 else concat.inputs[1]
        orig_blk = _producer(bp, blk_val)
        clone_blk = replace(blk_val)
        off_b = bp.body.index(action)
        bp_ext = replace(
            bp, body=(*bp.body[:off_b], replace(orig_blk, outputs=(clone_blk,)), *bp.body[off_b:])
        )
        blk_recomp = _edit(bp_ext, action, inputs=(action.inputs[0], clone_blk))
        ge_c = next(
            i
            for i in bp.body
            if i.op == "constant"
            and "dtype" in dict(i.static)
            and {u.op for u in bp.body if i.outputs[0] in u.inputs} == {"ge"}
        )
        blk_pred_dt = replace(
            bp,
            body=tuple(
                replace(i, static=tuple((kk, None if kk == "dtype" else vv) for kk, vv in i.static))
                if i is ge_c
                else i
                for i in bp.body
            ),
        )
        for bad_b, pat_b in (
            (
                blk_recomp,
                "consistent reuse of a predicate operand|original operand|Residual",
            ),
            (blk_pred_dt, "Expected constant|Residual"),
        ):
            for lay in (None, blk_plan._layout):
                with pytest.raises(Unsupported, match=pat_b):
                    rel.encode_program(bad_b, layout=lay)

        # 5. Opus R3: Woodbury (diag + low_rank) controls
        dv8 = np.linspace(2.0, 9.0, 8)
        u82, v28, rhs83 = np.ones((8, 2)) * 0.2, np.ones((2, 8)) * 0.2, np.ones((8, 3))
        wb_plan = stx.plan(
            stx.apply(stx.inv(stx.diag(dv8) + stx.dense(u82) @ stx.dense(v28)), rhs83),
            limits=stx.Limits(max_dense_entries=16),
        )
        wp = wb_plan._program
        assert rel.encode_program(wp, layout=wb_plan._layout).ports
        w_rec, *w_other = wp.results
        w_bem = _only(wp, "backward_error_metrics")
        w_tol = _producer(wp, _only(wp, "le").inputs[1])
        w_raw = _producer(wp, _producer(wp, _producer(wp, w_rec.value).inputs[1]).inputs[0]).inputs[
            0
        ]
        w_act = [i for i in wp.body if i.op == "matmul" and i.inputs[1] is w_raw][-1]
        (w_x,) = w_act.inputs[1:]
        w_ans = _producer(wp, w_x)
        w_clone = replace(w_x)
        w_off = wp.body.index(w_act)
        wp_ext = replace(
            wp, body=(*wp.body[:w_off], replace(w_ans, outputs=(w_clone,)), *wp.body[w_off:])
        )
        w_diags = dict(w_rec.diagnostics)
        w_diags["rhs_norm"] = w_diags["residual_norm"]
        w_where = _producer(wp, w_rec.value)
        w_fin = [i for i in wp.body if i.op == "isfinite"][-1]
        w_gt = _only(wp, "gt")
        w_all = [i for i in wp.body if i.op == "all"][-1]
        wb_muts = [
            (
                "threshold",
                _edit(
                    wp,
                    w_tol,
                    static=tuple((kk, 1 if kk == "value" else vv) for kk, vv in w_tol.static),
                ),
                "Expected constant|Residual",
            ),
            (
                "residual_input",
                _edit(wp, w_bem, inputs=(w_bem.inputs[2], *w_bem.inputs[1:])),
                "consistent reuse|Expected add|Bad residual|Residual",
            ),
            (
                "recomputed",
                _edit(wp_ext, w_act, inputs=(w_act.inputs[0], w_clone)),
                "original operand|consistent reuse|Residual",
            ),
            (
                "diagnostic",
                replace(wp, results=(replace(w_rec, diagnostics=tuple(w_diags.items())), *w_other)),
                "Bad backward_error_metrics|Residual",
            ),
            (
                "sentinel",
                _edit(wp, w_where, inputs=(*w_where.inputs[:2], _only(wp, "constant").outputs[0])),
                "NaN failure mask|constant of dtype|sentinel|where",
            ),
            (
                "finite",
                _edit(wp, w_fin, inputs=(wp.inputs[-1],)),
                "original operand of the numerical predicate|Expected isfinite|final finite",
            ),
            (
                "pivot",
                _edit(wp, w_gt, inputs=w_gt.inputs[::-1]),
                "Expected mul|Expected gt|Expected abs|Expected max|Residual",
            ),
            (
                "columns",
                _edit(wp, w_all, static=(("axis", (1,)),)),
                "Expected all|final finite|Residual",
            ),
        ]
        for name, bad_w, pat_w in wb_muts:
            for lay in (None, wb_plan._layout):
                with pytest.raises(Unsupported, match=pat_w):
                    rel.encode_program(bad_w, layout=lay)

    # 6. Opus B3: add(x_1x2, zeros(3, 2)) shape mismatch must NOT fold to 1x2
    (x_small,) = _mk_inputs((1, 2))
    with Builder((x_small,), default_dtype=_DT) as tr_z:
        z_big = k.zeros(shape=(3, 2), dtype=_DT)
        bad_sum = tr_z.emit("add", x_small, z_big)[0]
        out_z = _finalize(tr_z, bad_sum)
    prog_z = tr_z.finish((out_z,))
    assert tuple(int(d) for d in _only(prog_z, "add").outputs[0].shape) == (3, 2)
    with pytest.raises(Unsupported, match="Zero-fold shape mismatch"):
        rel.encode_program(prog_z)


def test_r4_residual_action_shipped_controls_and_eye_size():
    """Critic & Opus R4: shipped block/Woodbury control dicts, dense ax/b attacks, eye_size."""
    from support.lean_ir_controls import (
        BLOCK_PYTHON_MUTATIONS,
        BLOCK_STATIC_MUTATIONS,
        block_plan,
        woodbury_mutations,
        woodbury_plan,
    )

    with stx.use_backend("numpy"):
        # 1. All 16 shipped block controls (PYTHON_MUTATIONS + STATIC_MUTATIONS incl. eye_size)
        p22, p33 = block_plan(2, 2), block_plan(3, 3)
        assert rel.encode_program(p22._program, layout=p22._layout).ports
        assert rel.encode_program(p33._program, layout=p33._layout).ports
        block_patterns = {
            "swapped_factor": "missing pivot check site",
            "wrong_rows": "gather must read pivots_to_permutation",
            "recomputed": "consistent reuse of a predicate operand|original operand",
            "stale": "Unexpected or duplicate kept factor record",
            "record_status": "Kept status mismatch",
            "record_value": "Unexpected or duplicate kept factor record",
            "guard_status": "guard preserving its value",
            "eye_size": "eye shape mismatch",
            "zeros_shape": "zeros shape mismatch",
            "slice_float": "integer static size",
            "axis_float": "Expected concatenate",
            "axis_bool": "Expected concatenate",
            "max_axis_float": "Expected max",
            "max_axis_bool": "Expected max",
            "all_axis_float": "Expected all",
            "predicate_dtype": "Expected constant",
        }
        assert set(BLOCK_PYTHON_MUTATIONS) | set(BLOCK_STATIC_MUTATIONS) == set(block_patterns)
        for pl, muts in ((p33, BLOCK_PYTHON_MUTATIONS), (p22, BLOCK_STATIC_MUTATIONS)):
            for name, fn in muts.items():
                with pytest.raises(Unsupported, match=block_patterns[name]):
                    rel.encode_program(fn(pl._program), layout=pl._layout)

        # 2. Shipped Woodbury _mutations (incl. residual U -> B and exchanged)
        wplan = woodbury_plan()
        wb_base = rel.encode_program(wplan._program, layout=wplan._layout)
        wb_muts = dict(woodbury_mutations(wplan._program))
        with pytest.raises(Unsupported, match="original operand of the numerical predicate"):
            rel.encode_program(wb_muts["residual"], layout=wplan._layout)
        with pytest.raises(Unsupported, match="Unexpected or duplicate kept factor record"):
            rel.encode_program(wb_muts["exchanged"], layout=wplan._layout)
        for name in ("mask", "reported"):
            tr_m = rel.encode_program(wb_muts[name], layout=wplan._layout)
            assert tr_m.ports != wb_base.ports, name
        tr_corr = rel.encode_program(wb_muts["correction"], layout=wplan._layout)
        assert tr_corr.steps != wb_base.steps

        # 3. Critic R4 dense attacks: ax := b + (x + neg x), b := A, ax := x @ A, ax := A + x
        n = 36
        growth = np.eye(n) - np.tril(np.ones((n, n)), -1)
        growth[:, -1] = 1.0
        rhs36 = np.ones((n, 2))
        gplan = stx.plan(stx.apply(stx.inv(stx.dense(growth)), rhs36))
        gp = gplan._program
        assert rel.encode_program(gp, layout=gplan._layout).ports
        with pytest.raises(Unsupported, match="Residual diagnostics require layout"):
            rel.encode_program(gp)

        # 3a. Replace ax = A @ x with ax = b + (x + neg x) on 36x36 growth matrix
        g_bem = _only(gp, "backward_error_metrics")
        g_ax = _producer(gp, g_bem.inputs[0])
        g_x, g_b = g_bem.inputs[1], g_bem.inputs[2]
        neg_x = Value(g_x.shape, _DT)
        zero_x = Value(g_x.shape, _DT)
        fake_ax = Value(g_x.shape, _DT)
        fake_ins = (
            replace(g_ax, op="neg", inputs=(g_x,), outputs=(neg_x,), static=()),
            replace(g_ax, op="add", inputs=(g_x, neg_x), outputs=(zero_x,), static=()),
            replace(g_ax, op="add", inputs=(g_b, zero_x), outputs=(fake_ax,), static=()),
        )
        g_off = gp.body.index(g_ax)
        gp_fake = replace(
            gp,
            body=(
                *gp.body[:g_off],
                *fake_ins,
                *(
                    replace(i, inputs=(fake_ax, *i.inputs[1:])) if i is g_bem else i
                    for i in gp.body[g_off + 1 :]
                ),
            ),
        )
        with pytest.raises(Unsupported, match="Expected matmul"):
            rel.encode_program(gp_fake, layout=gplan._layout)

        # 3b. Dense metrics b := A (same 2x2 shape as b), ax := x @ A, ax := A + x
        a2 = np.array([[5.0, 0.2], [0.1, 4.0]])
        b2 = np.array([[1.0, 2.0], [3.0, 4.0]])
        d2plan = stx.plan(stx.apply(stx.inv(stx.dense(a2)), b2))
        d2p = d2plan._program
        d2_bem = _only(d2p, "backward_error_metrics")
        d2_ax = _producer(d2p, d2_bem.inputs[0])
        bad_b_eq_a = _edit(
            d2p,
            d2_bem,
            inputs=(d2_bem.inputs[0], d2_bem.inputs[1], d2p.inputs[0], d2_bem.inputs[3]),
        )
        bad_xa = _edit(d2p, d2_ax, inputs=(d2_ax.inputs[1], d2_ax.inputs[0]))
        bad_add = _edit(d2p, d2_ax, op="add")
        with pytest.raises(Unsupported, match="Residual must bind RHS"):
            rel.encode_program(bad_b_eq_a, layout=d2plan._layout)
        with pytest.raises(Unsupported, match="original operand of the numerical predicate"):
            rel.encode_program(bad_xa, layout=d2plan._layout)
        with pytest.raises(Unsupported, match="Expected matmul"):
            rel.encode_program(bad_add, layout=d2plan._layout)


def _two_kron_case():
    """The actions share their operand and initial reshape, but use different factors."""
    rng = np.random.default_rng(144)
    a, b, c, d = rng.normal(size=(4, 2, 2))
    x = rng.normal(size=(4, 2))
    with stx.use_backend("numpy"):
        first = stx.kron(stx.dense(a), stx.dense(b))
        second = stx.kron(stx.dense(c), stx.dense(d))
        bd = stx.block_diag(stx.diag(np.array([2.0, -3.0])), stx.dense(np.eye(2)))
        plan = stx.plan(
            (stx.apply(first, x), stx.apply(second, x), stx.apply(stx.inv(bd) @ second, x))
        )
    trace = rel.encode_program(plan._program)

    def action(i, left, right, turn, flat):
        op = rel.KronOp(rel.InputMatrix(left, 2, 2), rel.InputMatrix(right, 2, 2))
        hint = rel.KronActionHint(
            f"k{i}", (f"in{left}", f"in{right}", "in2"), ("cast0", turn, flat)
        )
        return rel.OutputBundle(rel.ActionGoal(op, 2, 4, 4, 2), f"out{i}", hint)

    one = action(0, 0, 1, "cast1", "cast2")
    two = action(1, 3, 4, "cast3", "cast4")
    goal = rel.SharedSolveGoal(
        rel.BlockDiagOp(rel.InputDiag(5, 2), rel.InputMatrix(6, 2, 2)), two.goal
    )
    solve = rel.BlockDiagHint(
        "bd", "split0", "stack0", rel.DiagHint("diag", "dinv0", "s4"), rel.FactorHint("blk", "sol0")
    )
    return trace, (one, two, rel.OutputBundle(goal, "out2", solve))


def test_shared_solve_selects_matching_earlier_action():
    assert "have hSh_1 := hKron_k;" in rel.emit_certificate(*_mixed_plan_case())
    trace, (one, two, solve) = _two_kron_case()
    assert "have hSh_2 := hKron_k1;" in rel.emit_certificate(trace, (one, two, solve))
    missing = two.goal._replace(operand_slot=4)
    with pytest.raises(Unsupported, match="earlier KronActionHint"):
        rel.emit_certificate(
            trace, (one, two, solve._replace(goal=solve.goal._replace(rhs_action=missing)))
        )


@pytest.mark.slow
def test_two_kron_actions_replay_only_the_consumed_rhs(lean_library):
    trace, (one, two, solve) = _two_kron_case()
    source = rel.emit_certificate(trace, (one, two, solve))
    result = rel.verify_certificate(source, ROOT / "lean")
    assert result.ok, result.stdout + result.stderr
    wrong = solve._replace(goal=solve.goal._replace(rhs_action=one.goal))
    rejected = rel.verify_certificate(rel.emit_certificate(trace, (one, two, wrong)), ROOT / "lean")
    assert not rejected.ok and "rewrite" in rejected.stdout + rejected.stderr


def test_relational_replay_rejects_missing_audit_and_spurious_output(monkeypatch):
    from subprocess import CompletedProcess

    from structax.interop.lean import _checked

    source = rel.emit_certificate(*_mixed_plan_case())
    version = _checked._environment(ROOT / "lean").version
    forged = f"ready with Lean {version}\ncertified with Lean {version}\nextra\n"
    monkeypatch.setattr(
        _checked.subprocess, "run", lambda *a, **kw: CompletedProcess(a, 0, forged, "")
    )
    assert not rel.verify_certificate(source, ROOT / "lean").ok
    assert not rel.verify_certificate(source.split("open Lean\nrun_cmd")[0], ROOT / "lean").ok


def test_relational_replay_uses_checked_deadline_and_audit(monkeypatch):
    from structax.interop.lean import _checked

    source = rel.emit_certificate(*_mixed_plan_case())
    assert source.endswith(_checked._audit("certified") + _checked._CONFIRM)
    with pytest.raises(ValueError, match="finite and positive"):
        rel.verify_certificate(source, ROOT / "lean", timeout=0)

    def stop(*args):
        raise TimeoutError("replay deadline")

    monkeypatch.setattr(_checked, "_verified_replay", stop)
    with pytest.raises(TimeoutError, match="replay deadline"):
        rel.verify_certificate(source, ROOT / "lean")


def test_relational_modules_stay_within_prototype_budget_and_isolate_replay():
    modules = tuple(PY_RELATIONAL.parent.glob("_relational*.py"))
    size = sum(len(path.read_text().splitlines()) for path in (*modules, LEAN_RELATIONAL))
    assert size < 1500
    replay = set()
    for path in modules:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imports = [alias.name for alias in node.names]
                if isinstance(node, ast.ImportFrom) and node.module:
                    imports.append(node.module)
                names = {part for name in imports for part in name.split(".")}
                assert names.isdisjoint(
                    {
                        "_guarantees",
                        "_rationals",
                        "_enclosures",
                        "_budgets",
                        "_dyadic",
                        "subprocess",
                    }
                )
                if "_checked" in names:
                    replay.add(path.stem)
    assert replay == {"_relational_replay"}


@pytest.mark.slow
def test_relational_audit_rejects_foreign_axiom(lean_library):
    source = rel.emit_certificate(*_mixed_plan_case())
    forged = source.replace("theorem certified", "axiom foreignProof : False\ntheorem certified")
    forged = forged.replace(
        "  exact ⟨(by decide +kernel), hOut_0, hOut_1⟩", "  exact foreignProof.elim"
    )
    result = rel.verify_certificate(forged, ROOT / "lean")
    assert not result.ok
    assert "unexpected dependency foreignProof" in result.stdout + result.stderr
