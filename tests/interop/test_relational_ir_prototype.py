"""Python-side tests for the Issue #143 relational SSA verification prototype."""

from __future__ import annotations

import ast
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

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


def _mk_inputs(*shapes: tuple[int, ...]) -> tuple[Value, ...]:
    return tuple(Value(sh, _DT) for sh in shapes)


def _lu_factor(tr: Builder, mat: Value) -> tuple[Value, Value, Value]:
    packed, piv = k.lu(mat)
    st_f = tr.emit("check", k.all(k.isfinite(packed)), otherwise=1)[0]
    res = checks.resolved(k.abs(k.diagonal(packed)), k.max(k.abs(k.triu(packed)), axis=1))
    st_p = tr.emit("check", res, otherwise=2)[0]
    st = k.maximum(st_f, st_p)
    return tr.emit("guard", packed, st)[0], piv, st


def _lu_solve(packed_g: Value, piv: Value, rhs: Value) -> Value:
    perm = k.pivots_to_permutation(piv)
    y = k.solve_triangular(packed_g, k.gather(rhs, perm), lower=True, unit=True)
    return k.solve_triangular(packed_g, y, lower=False, unit=False)


def _finalize(tr: Builder, val: Value, prior_st: Value | None, *, mask: bool = True) -> Output:
    st_fin = tr.emit("check", k.all(k.isfinite(val)), otherwise=1)[0]
    st = st_fin if prior_st is None else k.maximum(prior_st, st_fin)
    vg = tr.emit("guard", val, st)[0]
    if not mask:
        return Output(vg, st)
    ok = k.eq(st, k.constant(value=0, dtype=np.dtype("int32")))
    masked = k.where(ok, vg, k.constant(value=np.nan, dtype=_DT))
    return Output(masked, st)


def build_woodbury_on_block_program(*, extra_dead_op: bool = False) -> Program:
    """Build a real executable `stx.ir.Program` for Woodbury on top of 2x2 Block elimination."""
    p, q, r, m = 2, 2, 2, 2
    n = p + q
    ins = _mk_inputs((p, p), (p, q), (q, p), (q, q), (n, r), (r, n), (n, m))
    a, b, c, d, u, v, rhs = ins
    with Builder(ins) as tr:
        d_pk, d_piv, st_d = _lu_factor(tr, d)
        k_sol = _lu_solve(d_pk, d_piv, c)
        schur = k.add(a, k.neg(k.matmul(b, k_sol)))
        s_pk, s_piv, st_s = _lu_factor(tr, schur)
        u_top, u_bot = u[0:p], u[p:n]
        wu = _lu_solve(d_pk, d_piv, u_bot)
        srhs_u = k.add(u_top, k.neg(k.matmul(b, wu)))
        xu1 = _lu_solve(s_pk, s_piv, srhs_u)
        xu2 = k.add(wu, k.neg(k.matmul(k_sol, xu1)))
        base_u = k.concatenate((xu1, xu2), axis=0)
        b_top, b_bot = rhs[0:p], rhs[p:n]
        wb = _lu_solve(d_pk, d_piv, b_bot)
        srhs_b = k.add(b_top, k.neg(k.matmul(b, wb)))
        xb1 = _lu_solve(s_pk, s_piv, srhs_b)
        xb2 = k.add(wb, k.neg(k.matmul(k_sol, xb1)))
        base_b = k.concatenate((xb1, xb2), axis=0)
        eye = k.eye(n=r, dtype=_DT)
        core = k.add(eye, k.matmul(v, base_u))
        proj = k.matmul(v, base_b)
        c_pk, c_piv, st_c = _lu_factor(tr, core)
        z = _lu_solve(c_pk, c_piv, proj)
        ans = k.add(base_b, k.neg(k.matmul(base_u, z)))
        if extra_dead_op:
            _ = k.add(a, a)
        out = _finalize(tr, ans, k.maximum(k.maximum(st_d, st_s), st_c))
    return Program(tr.inputs, tuple(tr.body), (out,))


def build_schur_by_woodbury_program() -> Program:
    """Build a real executable `stx.ir.Program` for Schur complement solved by Woodbury."""
    p, q, m = 3, 2, 2
    n = p + q
    ins = _mk_inputs((p,), (p, q), (q, p), (q, q), (n, m))
    d_vec, b, c, d_mat, rhs = ins
    with Builder(ins) as tr:
        d_pk, d_piv, st_d = _lu_factor(tr, d_mat)
        k_sol = _lu_solve(d_pk, d_piv, c)
        b_top, b_bot = rhs[0:p], rhs[p:n]
        w_sol = _lu_solve(d_pk, d_piv, b_bot)
        srhs = k.add(b_top, k.neg(k.matmul(b, w_sol)))
        nz = k.all(k.gt(k.abs(d_vec), k.constant(value=0.0, dtype=_DT)))
        st_div = tr.emit("check", nz, otherwise=2)[0]
        d_g = tr.emit("guard", d_vec, st_div)[0]
        inv_d = k.diag(k.div(k.constant(value=1.0, dtype=_DT), d_g))
        base_u = k.matmul(inv_d, k.neg(b))
        base_b = k.matmul(inv_d, srhs)
        eye = k.eye(n=q, dtype=_DT)
        core = k.add(eye, k.matmul(k_sol, base_u))
        proj = k.matmul(k_sol, base_b)
        c_pk, c_piv, st_c = _lu_factor(tr, core)
        z = _lu_solve(c_pk, c_piv, proj)
        x1 = k.add(base_b, k.neg(k.matmul(base_u, z)))
        x2 = k.add(w_sol, k.neg(k.matmul(k_sol, x1)))
        ans = k.concatenate((x1, x2), axis=0)
        out = _finalize(tr, ans, k.maximum(k.maximum(st_d, st_div), st_c))
    return Program(tr.inputs, tuple(tr.body), (out,))


def build_mixed_plan_program(
    *,
    status_mutation: str | None = None,
    solve_reads_in2: bool = False,
    drop_mask: bool = False,
) -> Program:
    """Build a real executable `#137`-style mixed plan (Kron action + BlockDiag solve)."""
    m, n, p, q, r = 2, 2, 2, 2, 2
    a, b = 2, 2
    ins = _mk_inputs((m, p), (n, q), (p * q, r), (a,), (b, b))
    ma, mb, mx, vd, mt = ins
    with Builder(ins) as tr:
        grid0 = k.reshape(mx, shape=(p, q * r))
        left_p = k.matmul(ma, grid0)
        t1 = k.moveaxis(k.reshape(left_p, shape=(m, q, r)), source=0, destination=1)
        grid1 = k.reshape(t1, shape=(q, m * r))
        right_p = k.matmul(mb, grid1)
        t2 = k.moveaxis(k.reshape(right_p, shape=(n, m, r)), source=0, destination=1)
        y_flat = k.reshape(t2, shape=(m * n, r))
        rhs_src = mx if solve_reads_in2 else y_flat
        y_top, y_bot = rhs_src[0:a], rhs_src[a : a + b]
        nz = k.all(k.gt(k.abs(vd), k.constant(value=0.0, dtype=_DT)))
        st_div = tr.emit("check", nz, otherwise=2)[0]
        vd_g = tr.emit("guard", vd, st_div)[0]
        inv_d = k.diag(k.div(k.constant(value=1.0, dtype=_DT), vd_g))
        z_top = k.matmul(inv_d, y_top)
        t_pk, t_piv, st_t = _lu_factor(tr, mt)
        z_bot = _lu_solve(t_pk, t_piv, y_bot)
        z_stack = k.concatenate((z_top, z_bot), axis=0)
        out0 = _finalize(tr, y_flat, None, mask=not drop_mask)
        out1 = _finalize(tr, z_stack, k.maximum(st_div, st_t), mask=not drop_mask)
        if status_mutation == "solve_on_contraction":
            out0 = Output(out0.value, out1.status)
        elif status_mutation == "contraction_on_solve":
            out1 = Output(out1.value, out0.status)
        elif status_mutation == "exchanged":
            out0, out1 = Output(out0.value, out1.status), Output(out1.value, out0.status)
    return Program(tr.inputs, tuple(tr.body), (out0, out1))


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
    assert int(out_wb.status) == 0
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
    assert int(out_sw.status) == 0
    np.testing.assert_allclose(
        out_sw.value,
        np.linalg.solve(np.block([[np.diag(d_vec), b2], [c2, d2]]), rhs2),
        rtol=1e-12,
        atol=1e-12,
    )

    # (c) #137 mixed plan: Kronecker action + BlockDiag solve
    ma = rng.standard_normal((2, 2))
    mb = rng.standard_normal((2, 2))
    mx = rng.standard_normal((4, 2))
    vd = np.array([2.0, -3.0])
    mt = rng.standard_normal((2, 2)) + 4.0 * np.eye(2)
    o0, o1 = run(build_mixed_plan_program(), (ma, mb, mx, vd, mt), backend=np_be)
    assert int(o0.status) == 0 and int(o1.status) == 0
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

    # Opus B1b: #137 mixed plan where divisor claims block's site 3
    b1b = replace(
        mx_trace,
        kernels=tuple(replace(x, sites=(3,)) if x.name == "dinv0" else x for x in mx_trace.kernels),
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
        steps=tuple(replace(x, step=900) if x.name == "s2" else x for x in mx_trace.steps),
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
        ("solve_on_contraction", "Duplicate status site 5"),
        ("contraction_on_solve", "Duplicate status site 4"),
        ("exchanged", "Port 'out0' tested"),
    ):
        with pytest.raises(Unsupported, match=pat):
            rel.emit_certificate(*_mixed_plan_case(status_mutation=mut))

    # Critic: real-Program dropped safety mask rejected by encode_program
    with pytest.raises(Unsupported, match="missing safety mask"):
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
