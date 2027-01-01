"""Decode a closed program and its status and residual checks into a relational trace."""

from collections import Counter
from typing import Literal

import numpy as np

from ... import checks
from ...errors import Unsupported
from ...ir import Builder, Output, Program, Value
from ...ir.layout import InputLayout, InputSlot, bind_inputs
from ...operators import Operator, coefficient
from . import _relational_trace as ssa
from ._block import _ancestors, _factor_tests
from ._kernel import Factors, Graph, _size, _sizes, _static, require, row_slice, row_stack
from ._kronecker import _ROW, _casts, _moved
from ._kronecker import _leaves as _scalar_leaves
from ._registers import real_weight
from ._relational_trace import ArithStep, KernelEntry, ViewEntry, _req
from ._solve_gates import divisor_test, result_gates
from ._tensor import _shape as _ir_shape

_REAL = (np.dtype("float32"), np.dtype("float64"))


def _psh(v: Value) -> tuple[int, ...]:
    _req(bool(sh := _ir_shape(v)) and all(c > 0 for c in sh), f"Expected positive shape, got {sh}")
    return sh


def encode_program(
    program: Program,
    *,
    input_slots: tuple[InputSlot, ...] | None = None,
    layout: InputLayout | None = None,
) -> ssa.SSATrace:
    """Lower a real `structax.ir.Program` into `ssa.SSATrace` via shipped `Graph` matchers."""
    ins_p = program.inputs
    _req(bool(ins_p) and bool(program.results), "Program needs inputs and results")
    _req(all(i.outputs for i in program.body), "Leftover zero-output instruction")
    slots = input_slots or tuple(InputSlot(i, _psh(v), v.dtype) for i, v in enumerate(ins_p))
    dt, i32 = slots[0].dtype, np.dtype("int32")
    _req(len(slots) == len(ins_p) and dt in _REAL, "Input slots/dtype mismatch")
    _req(all(s.dtype == dt for s in slots), "Expected one real dtype")
    for i, (v, sl) in enumerate(zip(ins_p, slots, strict=True)):
        _req(_psh(v) == sl.shape and v.dtype == sl.dtype, f"Input {i} mismatch")
    graph, body, ins_s = Graph(program), program.body, set(ins_p)
    sl_ok = all(
        not v.repeats and (v.source is None or i.op == "guard") for v, i in graph.defs.items()
    )
    require(sl_ok, "a straight-line program")
    step_of = {o: i for i, ins in enumerate(body) for o in ins.outputs}
    readers = Counter(x for i in body for x in i.inputs)
    for r in program.results:
        readers.update(r.leaves())

    def ap(op: Operator, v: Value) -> Value:
        return op.action(v, ap)

    def audit_diag(idx_o: int, rec: Output, raw_s: Value, cmp_v: Value) -> set[Value]:
        _req(layout is not None, "Residual diagnostics require layout to verify operator action")
        assert layout is not None
        nms = ("backward_error", "residual_norm", "rhs_norm")
        _req(tuple(nm for nm, _ in rec.diagnostics) == nms, "Bad solve diagnostics")
        d_outs = tuple(v for _, v in rec.diagnostics)
        bem = graph.defs.get(d_outs[0])
        _req(bem is not None and bem.op == "backward_error_metrics", "Bad backward_error_metrics")
        assert bem is not None
        _req(bem.outputs == d_outs and len(bem.inputs) in (3, 4), "Bad backward_error_metrics")
        ax, b_arg = bem.inputs[0], bem.inputs[2]
        tree = bind_inputs(layout, ins_p)
        qs = tree if type(tree) is tuple else (tree,)
        _req(idx_o < len(qs), "Output index exceeds layout")
        q = qs[idx_o]
        coef = coefficient(getattr(q, "operator", None))
        q_vec = getattr(q, "vector", None)
        _req(isinstance(coef, Operator) and isinstance(q_vec, Value), "Residual needs solve layout")
        assert isinstance(coef, Operator) and isinstance(q_vec, Value)
        upstream = _ancestors(graph, raw_s)
        _req(q_vec in ins_s and b_arg is q_vec and q_vec in upstream, "Residual must bind RHS")
        with Builder((*ins_p, raw_s), default_dtype=dt) as tr_m:
            ax_ref = ap(coef, raw_s)
            m_ref = checks.backward_error_metrics(ax_ref, raw_s, q_vec, coef.norm_bounds().lower)
            v_ref = m_ref[0] <= checks.solve_tolerance(int(raw_s.shape[0]), dt)
        pre_used = set(graph.used)
        matched = graph.match(
            tr_m, ((ax_ref, ax), *zip(m_ref, d_outs, strict=True), (v_ref, cmp_v))
        )
        graph.used.intersection_update(pre_used)
        return set(matched.values()).intersection(graph.defs) - upstream

    prim_recs, kept_recs = list[tuple[Output, Value]](), list[tuple[Output, Value]]()
    for r in program.results:
        _req(isinstance(r, Output) and isinstance(r.value, Value), "Expected Value output")
        assert isinstance(r.value, Value)
        if (ri := graph.defs.get(r.value)) is not None and ri.op == "where":
            _req(not kept_recs, "Primary outputs must precede kept factor records")
            prim_recs.append((r, r.value))
        else:
            kept_recs.append((r, r.value))
    _req(bool(prim_recs), "Program output missing safety mask")
    gates_l = [result_gates(graph, r, _psh(rv), dt) for r, rv in prim_recs]
    diag_vals, res_sites, port_subjs = set[Value](), list[Value](), list[Value]()
    for idx_o, ((rec, rv), gt) in enumerate(zip(prim_recs, gates_l, strict=True)):
        subj = gt.subject
        _req(_psh(subj) == _psh(rv), "Output subject shape mismatch")
        if rec.diagnostics:
            _req(bool(subj.guards), "Missing residual check guard")
            raw_s, rs = graph.unguard(subj), subj.guards[-1]
            _req(_psh(raw_s) == _psh(rv), "Unguarded subject shape mismatch")
            (cmp_v,) = graph.read(rs, "check", 1, otherwise=2)
            d_only = audit_diag(idx_o, rec, raw_s, cmp_v) | {rs}
            res_sites.append(rs)
            diag_vals.update(d_only)
            graph.used.update(d_only)
            subj = raw_s
        port_subjs.append(subj)

    casts = _casts(program, matched=frozenset(diag_vals))
    _req(casts.keys().isdisjoint(ins_p), "Casts cannot alias inputs")
    graph.used.update(cast_steps := _moved(casts))
    sids: dict[Value, int] = {}

    def assign(v: Value) -> int:
        _req(v not in sids, "Duplicate status site binding")
        sids[v] = len(sids) + 1
        return sids[v]

    tris = [i for i in body if i.op == "solve_triangular"]
    p2ps = [i for i in body if i.op == "pivots_to_permutation"]
    st_f = {"lower": True, "orientation": "plain", "unit": True}
    st_b = {"lower": False, "orientation": "plain", "unit": False}
    gds_in, slc = dict[Value, list[Value]](), dict[Value, list[tuple[int, int, int, Value]]]()
    for idx, ins in enumerate(body):
        ov = ins.outputs[0]
        if ins.op == "guard":
            gds_in.setdefault(ins.inputs[0], []).append(ov)
        elif ov not in diag_vals and ov not in graph.used and ins.op == "getitem":
            if dict(ins.static).get("index") != _ROW:
                slc.setdefault(ins.inputs[0], []).append(
                    (*row_slice(graph, ov, ins.inputs[0]), idx, ov)
                )
    spl: dict[int, tuple[Value, tuple[int, int, int, Value], tuple[int, int, int, Value]]] = {}
    for src, bkt in slc.items():
        _req(len(bkt) == 2, f"Expected paired row slices, got {len(bkt)}")
        (a0, e0, i0, _), (a1, e1, i1, _) = bkt
        n0 = _psh(src)[0]
        _req((a0 == 0 and e0 == a1 and e1 == n0) or (a1 == 0 and e1 == a0 and e0 == n0), "Split")
        spl[min(i0, i1)] = (src, bkt[0], bkt[1])

    vreg: dict[Value, str] = {v: f"in{i}" for i, v in enumerate(program.inputs)}
    zvals, cnt = set[Value](), dict[str, int]()
    kernels, views, steps = list[KernelEntry](), list[ViewEntry](), list[ArithStep]()
    gd_lu: dict[Value, tuple[str, Value, Value, Value]] = {}
    drow: dict[Value, tuple[str, Value]] = {}
    kept_ok: dict[Value, frozenset[Value]] = {}
    umap: dict[str, Literal["scale", "conj", "trans"]] = {
        "neg": "scale",
        "conj": "conj",
        "transpose": "trans",
    }

    def fresh(p: str) -> str:
        cnt[p] = cnt.get(p, 0) + 1
        return f"{p}{cnt[p] - 1}"

    def reg(v: Value) -> str:
        _req(v in vreg, "Instruction reads unencoded register")
        return vreg[v]

    def gtuple(gs: tuple[Value, ...]) -> tuple[int, ...]:
        _req(all(g in sids for g in gs), "Guard references unverified site")
        return tuple(sorted({sids[g] for g in gs}))

    for idx, ins in enumerate(body):
        if all(o in diag_vals for o in ins.outputs):
            continue
        out, op = ins.outputs[0], ins.op
        if out in casts:
            cs, vreg[out] = casts[out], (nm := fresh("cast"))
            ve = ViewEntry(nm, "cast", idx, (reg(cs.source),), (nm,), (_psh(out),), cs.view)
            views.append(ve)
        elif idx in spl:
            src, (a0, e0, _, v0), (a1, e1, _, v1) = spl[idx]
            cw, sp = _psh(src)[1], fresh("split")
            slt, sht = (f"{sp}_u", f"{sp}_l"), ((e0 - a0, cw), (e1 - a1, cw))
            views.append(ViewEntry(sp, "split", idx, (reg(src),), slt, sht, f"{a0},{a1}"))
            vreg[v0], vreg[v1] = slt
        elif op == "lu":
            _req(not ins.static and len(ins.inputs) == 1 and len(ins.outputs) == 2, "Bad lu op")
            (core,), (pk, piv) = ins.inputs, ins.outputs
            sh = _psh(core)
            _req(len(sh) == 2 and sh[0] == sh[1] and core.dtype == dt, "LU needs square real mat")
            maps, gds = [i.outputs[0] for i in p2ps if i.inputs == (piv,)], gds_in.get(pk, [])
            _req(len(maps) == 1 and len(gds) == 1, "One row map and one guarded copy per LU")
            rows, gd = maps[0], gds[0]
            ok_m = graph.read(rows, "pivots_to_permutation", 1) == (piv,)
            ok_p = graph.unguard(gd) is pk and pk.dtype == gd.dtype == dt and _psh(pk) == _psh(gd)
            ok_r = piv.dtype == rows.dtype == i32 and _psh(piv) == _psh(rows) == (sh[0],)
            ok_a = ok_m and ok_p and _psh(pk) == sh and bool(gd.guards) and ok_r
            _req(ok_a and readers[pk] == 2 and readers[piv] == 1, "Bad LU wiring")
            fs, skip_g = gd.guards[-1], set(gd.guards) | set(core.guards) | set(res_sites)
            fws = [i.outputs[0] for i in tris if i.inputs[:1] == (gd,) and _static(i, st_f)]
            bks = [i.outputs[0] for y in fws for i in tris if i.inputs == (gd, y)]
            cp = [s for b in bks for g in gds_in.get(b, ()) for s in g.guards if s not in skip_g]
            fn = fresh("f")
            _req(bool(cp), f"LU factor {fn} missing pivot check site")
            _factor_tests(graph, Factors(core, pk, pk, gd, gd, rows, None), fs, cp[0])
            graph.used.update(ins.outputs)
            s_fs, s_ps = assign(fs), assign(cp[0])
            gd_lu[gd] = (fn, rows, fs, cp[0])
            wi, fg = sum(1 for k in kernels if k.kind == "factor"), gtuple(core.guards)
            ke = KernelEntry(fn, "factor", idx, (reg(core),), (s_fs, s_ps), fg, sh, "", f"wF{wi}")
            kernels.append(ke)
            up = frozenset(s for s in core.guards if s in sids)
            kept_ok[rows], kept_ok[gd] = up, up | {fs}
            if core not in ins_s:
                kept_ok[core] = up
        elif op == "solve_triangular" and dict(ins.static).get("lower"):
            gd, perm = graph.read(out, "solve_triangular", 2, **st_f)
            _req(gd in gd_lu, "solve_triangular must read guarded LU factor")
            fn, f_rows, f_fs, f_ps = gd_lu[gd]
            rhs, r_in = graph.read(perm, "gather", 2)
            _req(r_in is f_rows, "gather must read pivots_to_permutation of the same LU")
            bks = [i.outputs[0] for i in tris if i.inputs == (gd, out)]
            _req(len(bks) == 1, "Expected one upper solve_triangular per lower solve")
            _req(graph.read(bks[0], "solve_triangular", 2, **st_b) == (gd, out), "Bad upper solve")
            sol, rsh, bk = graph.guarded_result(bks[0]), _psh(rhs), bks[0]
            ok_u = readers[perm] == readers[out] == readers[bk] == 1
            ok_s = len(rsh) == 2 and all(v.dtype == dt and _psh(v) == rsh for v in (perm, out, bk))
            _req(ok_u and {f_fs, f_ps} <= set(sol.guards) and ok_s, "Bad LU solve")
            vreg[sol], sg, ps = (nm := fresh("sol")), gtuple(sol.guards), step_of[f_rows]
            ke = KernelEntry(nm, "solve", step_of[sol], (reg(rhs),), (), sg, rsh, fn, "", (ps, idx))
            kernels.append(ke)
        elif op == "div":
            rhs, row = graph.read(out, "div", 2)
            (prot,) = graph.read(row, "getitem", 1, index=_ROW)
            gd = graph.guarded_result(out)
            _req(bool(gd.guards), "Diagonal division missing divisor guard")
            if row not in drow:
                pi = graph.defs.get(prot)
                _req(pi is not None and pi.op == "where", "Expected protected divisor")
                assert pi is not None
                dv, sk = pi.inputs[1], set(rhs.guards) | set(pi.inputs[1].guards) | set(res_sites)
                cands = [s for s in gd.guards if s not in sk]
                _req(bool(cands), "Diagonal division missing divisor guard")
                divisor_test(graph, dv, prot, cands[-1])
                s_ds, dn, sz = assign(cands[-1]), fresh("dinv"), _psh(dv)[0]
                dg = tuple(sorted({*gtuple(dv.guards), s_ds}))
                ke = KernelEntry(dn, "diag_inv", step_of[row], (reg(dv),), (s_ds,), dg, (sz, sz))
                kernels.append(ke)
                drow[row] = (dn, cands[-1])
            dn, ds = drow[row]
            rsh = _psh(rhs)
            ok_d = ds in gd.guards and rhs.dtype == out.dtype == dt and len(rsh) == 2
            _req(ok_d and _psh(row) == (rsh[0], 1), "Bad div")
            vreg[gd] = nm = fresh("s")
            steps.append(ArithStep(nm, idx, "mul", (dn, reg(rhs)), _psh(gd), None, step_of[gd]))
        elif out in cast_steps or out in graph.used:
            continue
        elif op == "eye":
            graph.read(out, "eye", 0, dtype=dt, n=(nr := dict(ins.static).get("n")))
            ns, vreg[out] = _size(nr), (nm := fresh("eye"))
            _req((ns, ns) == _psh(out), "eye shape mismatch")
            views.append(ViewEntry(nm, "eye", idx, (), (nm,), ((ns, ns),)))
        elif op == "zeros" and out.dtype == dt:
            graph.read(out, "zeros", 0, dtype=dt, shape=(sr := dict(ins.static).get("shape")))
            _req(_sizes(sr) == _psh(out), "zeros shape mismatch")
            zvals.add(out)
        elif op == "concatenate":
            u, lo = row_stack(graph, out)
            vreg[out] = nm = fresh("stack")
            views.append(ViewEntry(nm, "stack", idx, (reg(u), reg(lo)), (nm,), (_psh(out),)))
        elif op in ("matmul", "add"):
            a, b = graph.read(out, op, 2)
            if op == "add" and (b in zvals or a in zvals):
                keep, drop = (a, b) if b in zvals else (b, a)
                _req(_psh(keep) == _psh(drop) == _psh(out), "Zero-fold shape mismatch")
                vreg[out] = reg(keep)
            else:
                vreg[out] = nm = fresh("s")
                ak: Literal["mul", "add"] = "mul" if op == "matmul" else "add"
                steps.append(ArithStep(nm, idx, ak, (reg(a), reg(b)), _psh(out)))
        elif op == "mul":
            a, b = graph.read(out, "mul", 2)
            cv, xv = (a, b) if (not a.shape and a in graph.defs) else (b, a)
            _req(cv.dtype == dt, "Scalar multiplier dtype mismatch")
            w, vreg[out] = real_weight(graph.literal(cv, cv.dtype), dt), (nm := fresh("s"))
            steps.append(ArithStep(nm, idx, "scale", (reg(xv),), _psh(out), w))
        elif op in umap:
            (a,) = graph.read(out, op, 1)
            _req(op != "transpose" or len(_psh(a)) == 2, "Only 2D transpose supported")
            uw, vreg[out] = ("(-1)" if op == "neg" else None), (nm := fresh("s"))
            steps.append(ArithStep(nm, idx, umap[op], (reg(a),), _psh(out), uw))
        elif op == "guard":
            vreg[out] = reg(graph.unguard(out))

    extras = tuple(assign(rs) for rs in res_sites)
    for gt in gates_l:
        assign(gt.final)
    known_s = frozenset(sids)
    for kr, kv in kept_recs:
        _req(not kr.diagnostics and kv in kept_ok, "Unexpected or duplicate kept factor record")
        _req(_scalar_leaves(graph, kr.status, known_s) == kept_ok.pop(kv), "Kept status mismatch")
    _req(not kept_ok, "Missing kept factor result records")

    ports: list[ssa.PortSpec] = []
    for i, (gt, subj) in enumerate(zip(gates_l, port_subjs, strict=True)):
        groups = gt.site_groups(graph, known_s)
        sites = tuple(tuple(sorted({sids[v] for v in group})) for group in groups)
        # Follow the matched finite predicate independently back to its operand.
        test = graph.defs[gt.final].inputs[0]
        finite = graph.defs[test].inputs[1]
        check = graph.defs[graph.defs[finite].inputs[1]]
        tested = graph.defs[check.inputs[0]].inputs[0] if check.op == "all" else check.inputs[0]
        if tested is gt.subject:  # Strip only the audited residual guard.
            tested = subj
        ports.append(ssa.PortSpec(f"out{i}", reg(subj), reg(tested), sids[gt.final], *sites))
    try:
        graph.close()
    except Unsupported as exc:
        raise Unsupported(f"Unused/leftover instruction: {exc}") from exc
    kernels.sort(key=lambda k: k.step)
    trace = ssa.SSATrace(slots, tuple(kernels), tuple(views), tuple(steps), tuple(ports), extras)
    ssa.validate_trace(trace)
    return trace
