"""Emit a relational Lean certificate from independent goals and a validated SSA trace."""

from typing import TypeVar

import numpy as np

from ...ir import Value
from ...kernels.cost import Poly
from ._registers import Registers, ir_header, shape_type
from ._relational_encoder import encode_program as encode_program
from ._relational_goals import (
    ActionGoal,
    BlockDiagHint,
    DiagHint,
    FactorHint,
    KronActionHint,
    OutputBundle,
    OutputHint,
    SchurHint,
    SharedSolveGoal,
    SolveGoal,
    SolveHint,
    WoodburyHint,
    _gsh,
    _in_mat,
    goal_slots,
    render_op_matrix,
)
from ._relational_goals import BlockDiagOp as BlockDiagOp
from ._relational_goals import BlockOp as BlockOp
from ._relational_goals import Goal as Goal
from ._relational_goals import InputDiag as InputDiag
from ._relational_goals import InputMatrix as InputMatrix
from ._relational_goals import KronOp as KronOp
from ._relational_goals import OpNode as OpNode
from ._relational_goals import UpdateOp as UpdateOp
from ._relational_goals import op_dim as op_dim
from ._relational_goals import op_slots as op_slots
from ._relational_replay import VerificationResult as VerificationResult
from ._relational_replay import audit
from ._relational_replay import verify_certificate as verify_certificate
from ._relational_trace import ArithStep as ArithStep
from ._relational_trace import KernelEntry, SSATrace, _ident, _req, _weight, validate_trace
from ._relational_trace import PortSpec as PortSpec
from ._relational_trace import ViewEntry as ViewEntry

_T = TypeVar("_T")


def emit_certificate(trace: SSATrace, outputs: tuple[OutputBundle, ...]) -> str:
    """Emit a self-contained Lean 4 certificate from independent query, audited trace, and hints."""
    shapes, rstep = validate_trace(trace)
    _req(len(outputs) == len(trace.ports), "Output bundles must match trace output ports")
    header = ir_header(trace.input_slots, "IR.Relational", "IR.Relational")
    dt: np.dtype[np.float64] = np.dtype(np.float64)
    extras = [p for vw in trace.views for p in zip(vw.slots, vw.shapes, strict=True)]
    extras.extend((k.name, k.shape) for k in trace.kernels if k.kind != "factor")
    eidx, kmap = {nm: i for i, (nm, _) in enumerate(extras)}, {k.name: k for k in trace.kernels}
    vmap, amap = {v.name: v for v in trace.views}, {a.name: a for a in trace.steps}
    in_s = [(f"in{s.index}", s.shape) for s in trace.input_slots]
    env = {nm: Value(tuple(Poly.constant(d) for d in sh), dt) for nm, sh in (*extras, *in_s)}
    regs = Registers(list(env.values()), "startScope")
    for st in trace.steps:
        val = Value(tuple(Poly.constant(d) for d in st.shape), dt)
        ops = " ".join(regs.ref(env[o]) for o in st.operands)
        w = _weight(st.weight, st.name) if st.kind == "scale" else ""
        regs.bind(val, f".scale {w} {ops}" if st.kind == "scale" else f".{st.kind} {ops}")
        env[st.name] = val
    ex_sh = ", ".join(shape_type(sh) for _, sh in extras)
    s0 = f"def extraScope : List Shape := [{ex_sh}]\n"
    prog_src = s0 + "def startScope : List Shape := extraScope ++ inputs\n"
    prog_src += regs.region("program", "finished", typed=True)
    used, tags, defs = set[str](), set[str](), list[str]()
    wits, eyes, fac_defs, diag_owner = (dict[str, str]() for _ in range(4))
    casts, kerns = list[tuple[str, str]](), list[tuple[str, str]]()
    sc, pr = "startScope finished", "program.run σ"
    _s = lambda st: "[" + ", ".join(f"⟨{s}⟩" for s in st) + "]"  # noqa: E731
    _c = lambda ex: f"(by decide +kernel : {ex} = true)"  # noqa: E731
    ddef = lambda nm, ty, b: defs.append(f"def {nm} : {ty} := ⟨{b}⟩")  # noqa: E731

    def sref(nm: str) -> str:
        _req(nm in eidx, f"Expected start-scope slot, got {nm!r}")
        return f"(reg startScope {eidx[nm]})"

    def fref(nm: str) -> str:
        _req(nm in env, f"Undefined register {nm!r}")
        return regs.ref(env[nm], "finished")

    def rhs_rw(pid: str, ref: str, rg: str) -> list[str]:
        if rg not in eidx:
            return []
        eq = f"toMat ({pr} {ref}) = toMat (σ {sref(rg)})"
        return [f"  have {pid}_rhs : {eq} := rfl\n  rw [{pid}_rhs] at {pid}"]

    def utag(t: str) -> str:
        _req(_ident(t, "derivation tag") not in tags, f"Duplicate derivation tag {t!r}")
        tags.add(t)
        return t

    def get(tbl: dict[str, _T], key: str, kind: str) -> _T:
        _req(key in tbl and getattr(tbl[key], "kind") == kind, f"Unknown {kind} {key!r}")
        return tbl[key]

    def mark(*names: str) -> None:
        for nm in names:
            if nm in amap and nm not in used:
                used.add(nm)
                mark(*amap[nm].operands)

    def ensure_fac(fk: KernelEntry) -> str:
        if fk.name not in fac_defs:
            a = f"{fref(fk.regs[0])}, {fk.step}, ⟨{fk.sites[0]}⟩, ⟨{fk.sites[1]}⟩, {_s(fk.guard)}"
            ddef(fd := f"fk_{fk.name}", f"FactorStep finished {fk.shape[0]}", a)
            fac_defs[fk.name] = fd
        return fac_defs[fk.name]

    def info(d: OutputHint) -> tuple[str, set[int], list[str]]:
        if isinstance(d, FactorHint):
            sk = get(kmap, d.solve_id, "solve")
            fk = get(kmap, sk.ref_id, "factor")
            od = [f"fk_{fk.name}", f"u_{d.tag}"]
            return sk.name, set(sk.guard) | set(fk.guard) | set(fk.sites), od
        if isinstance(d, DiagHint):
            dk = get(kmap, d.inv_id, "diag_inv")
            return d.mul_reg, set(dk.guard) | set(dk.sites), [f"d_{d.tag}"]
        if isinstance(d, WoodburyHint):
            (_, cu, du), (_, cb, _), (_, cc, _) = info(d.base_u), info(d.base_b), info(d.core)
            return d.regs[5], cu | cb | cc, (du if d.neg_left_from else [f"w_{d.tag}", *du])
        if isinstance(d, SchurHint):
            (_, ck, _), (_, cf, _), (_, cs, ds) = info(d.coupling), info(d.forward), info(d.schur)
            od = [f"sc_{d.tag}", *([] if d.schur_reg else ds)]
            return get(vmap, d.stack_id, "stack").slots[0], ck | cf | cs, od
        if isinstance(d, BlockDiagHint):
            (_, cu, du), (_, cl, dl) = info(d.upper), info(d.lower)
            return get(vmap, d.stack_id, "stack").slots[0], cu | cl, [f"bd_{d.tag}", *du, *dl]
        return get(vmap, d.casts[2], "cast").slots[0], set(), [f"kr_{d.tag}"]

    def split_stack(sp_id: str, st_id: str, tag: str, dn: str):
        sp, st = get(vmap, sp_id, "split"), get(vmap, st_id, "stack")
        used.update((sp.name, st.name))
        mark(*sp.regs, *st.regs)
        f0, f1 = (int(x) for x in sp.spec.split(",")) if "," in sp.spec else (0, sp.shapes[0][0])
        a = f"{fref(sp.regs[0])}, {sref(sp.slots[0])}, {sref(sp.slots[1])}, {f0}, {f1}, {sp.step}"
        st_s = f"⟨{fref(st.regs[0])}, {fref(st.regs[1])}, {sref(st.slots[0])}, {st.step}⟩"
        hs, hst = f"hSplit_{tag}", f"hStack_{tag}"
        casts.append((hs, f"{dn}.rhsSplit.Holds σ ({pr})"))
        casts.append((hst, f"{dn}.outStack.Holds σ ({pr})"))
        return sp, st, f"⟨{a}⟩", st_s, hs, hst

    def eq_lem(nm: str, sh: str, rg: str, ex: str, eq: str, evs: list[tuple[str, str]], sp: str):
        he = f"holds_eq (M := machine) (s := {sh}) (r := {rg}) (e := {ex}) holds"
        pf = "congrFun (congrFun (program.eval_expand σ)"
        ev = [f"    have hE{i} := {pf} ({s0})) {r0}" for i, (s0, r0) in enumerate(evs)]
        hs = ", ".join(f"hE{i}" for i in range(len(evs)))
        h1 = f"  have {nm} : {eq} := by\n    have h := {he} (by decide +kernel)"
        return [h1, *ev, f"    simpa [{sp}, {hs}] using h"]

    def emit_s(d: SolveHint, cone: str, j_e: str) -> tuple[list[str], str, str]:
        tag, pid = utag(d.tag), f"hSol_{d.tag}"
        if isinstance(d, FactorHint):
            sk = get(kmap, d.solve_id, "solve")
            fk = get(kmap, sk.ref_id, "factor")
            used.update((fk.name, sk.name))
            mark(fk.regs[0], sk.regs[0])
            fd, ud, (r, c), (ps, ls) = ensure_fac(fk), f"u_{tag}", sk.shape, sk.substeps
            uf = f"{sref(sk.name)}, {fref(sk.regs[0])}, {ps}, {ls}, {sk.step}, {_s(sk.guard)}"
            ddef(ud, f"SolveStep {sc} {r} {c}", uf)
            w = fk.witness
            wits.setdefault(w, f"Factorization {r} ℝ")
            bd = f"{w}.Substitutes ⟨y, toMat (σ {ud}.slot)⟩ (toMat ({pr} {ud}.rhs))"
            sub = f"∀ c, ∃ y, {bd} c" if d.all_cols else f"∃ y, {bd} {j_e}"
            g = f"(∀ s ∈ {fd}.sites, obs s = 0) → (∀ s ∈ {ud}.guard, obs s = 0)"
            kerns.append((f"hKern_{tag}", f"{g} → {w}.Factors (toMat ({pr} {fd}.matrix)) ∧ {sub}"))
            thm = "factors_solves_all" if d.all_cols else "factors_solves"
            eq = f"toMat ({pr} (s := rect {r} {c}) {fref(sk.name)}) = toMat (σ {ud}.slot)"
            l1 = f"  have {pid} := {thm} {_c(f'{ud}.check {fd} {cone}')} hCone {w} hKern_{tag}"
            l2 = f"  have {pid}_slot : {eq} := rfl\n  rw [← {pid}_slot] at {pid}"
            return [l1, l2, *rhs_rw(pid, f"{ud}.rhs", sk.regs[0])], pid, f"{ud}.step"
        if isinstance(d, DiagHint):
            dk = get(kmap, d.inv_id, "diag_inv")
            _req(d.mul_reg in amap, f"Unknown diag mul step {d.mul_reg!r}")
            st = amap[d.mul_reg]
            ok = st.kind == "mul" and st.operands[0] == dk.name and st.guard_step is not None
            _req(ok, "DiagHint mul_reg mismatch or missing divisor guard")
            assert st.guard_step is not None
            rhs_r, cols, sz = st.operands[1], st.shape[1], dk.shape[0]
            used.add(dk.name)
            mark(d.mul_reg, dk.regs[0])
            dd, own = f"d_{tag}", diag_owner.get(dk.name)
            se = f"{own}.divisorSite" if own else f"⟨{dk.sites[0]}⟩"
            diag_owner.setdefault(dk.name, dd)
            da = f"{fref(dk.regs[0])}, {sref(dk.name)}, {fref(rhs_r)}, {fref(d.mul_reg)}"
            db = f"{dk.step}, {st.step}, {st.guard_step}, {se}, {_s(dk.guard)}"
            ddef(dd, f"DiagStep {sc} {sz} {cols}", f"{da}, {db}")
            g = f"obs {dd}.divisorSite = 0 → (∀ s ∈ {dd}.guard, obs s = 0)"
            ex = f"∃ w : Reciprocal {sz} ℝ, toMat (σ {dd}.inverse) = w.matrix ∧"
            kerns.append((f"hDiag_{tag}", f"{g} → {ex} w.Contracts fun i => {pr} {dd}.divisor i 0"))
            thm, tl = ("diag_solves_all", "") if d.all_cols else ("diag_solves", f" {j_e}")
            ck = _c(f"{dd}.check machine {cone}")
            l1 = f"  have {pid} := {thm} (M := machine) holds {ck} hCone hDiag_{tag}{tl}"
            return [l1, *rhs_rw(pid, f"{dd}.rhs", rhs_r)], pid, f"{dd}.guardStep"
        if isinstance(d, WoodburyHint):
            eye = get(vmap, d.eye_id, "eye")
            used.add(eye.name)
            l_r, r_r, rhs_r, core_r, proj_r, ans_r = d.regs
            bu, bb, cs = info(d.base_u)[0], info(d.base_b)[0], info(d.core)[0]
            mark(*d.regs)
            n, r, m = *shapes[l_r], shapes[rhs_r][1]
            s_bu, s_bb, s_c, s_a = (rstep[x] for x in (bu, bb, cs, ans_r))
            _req(s_bu < s_c and s_bb < s_c and s_c < s_a, f"Woodbury {tag!r} violates step order")
            lu, pu, su_e = emit_s(d.base_u, cone, j_e)
            lb, pb, sb_e = emit_s(d.base_b, cone, j_e)
            lc, pc, sc_e = emit_s(d.core, cone, j_e)
            wd, eye_h = f"w_{tag}", f"hEye_{eye.name}"
            w_rs = (l_r, r_r, rhs_r, bu, bb, core_r, proj_r, cs, ans_r)
            wf = ", ".join([sref(eye.slots[0]), *map(fref, w_rs), su_e, sb_e, sc_e, str(s_a)])
            ddef(wd, f"WoodburyRule {sc} {n} {r} {m}", wf)
            eyes.setdefault(eye_h, f"toMat (σ {sref(eye.slots[0])}) = (1 : Mat {r} {r} ℝ)")
            thm = "woodbury_solves_all" if d.all_cols else "woodbury_solves"
            ck = _c(f"{wd}.check machine")
            hv = f"  have {pid} := {thm} (M := machine) holds {ck} {eye_h} {pu} {pb} {pc}"
            ln = [*lu, *lb, *lc, hv]
            if d.neg_left_from is not None:
                mark(d.neg_left_from)
                src, sh = fref(d.neg_left_from), f"rect {n} {r}"
                eq = f"toMat ({pr} {wd}.left) = -toMat ({pr} (s := {sh}) {src})"
                ex = f".scale (-1) (program.expand (s := {sh}) {src})"
                sp = "toMat, Expr.eval, Rat.cast_neg, Rat.cast_one, neg_one_smul"
                ln.extend(eq_lem(f"{pid}_neg", sh, f"{wd}.left", ex, eq, [(sh, src)], sp))
                ln.append(f"  rw [{pid}_neg, Matrix.neg_mul, ← sub_eq_add_neg] at {pid}")
            return ln, pid, f"{wd}.answerStep"
        if isinstance(d, SchurHint):
            sd = f"sc_{tag}"
            lk, pk, _ = emit_s(d.coupling, cone, j_e)
            lw, pw, sw_e = emit_s(d.forward, cone, j_e)
            l_sc, p_sc, ss_e = emit_s(d.schur, cone, j_e)
            sp_v, st_v, sp_s, st_s, hs, hst = split_stack(d.split_id, d.stack_id, tag, sd)
            p, q, m = sp_v.shapes[0][0], sp_v.shapes[1][0], sp_v.shapes[0][1]
            b_r, c_r, d_r, srhs_r, back_r, piv_r = d.regs
            kr, w_r, or_ = info(d.coupling)[0], info(d.forward)[0], info(d.schur)[0]
            mark(*d.regs)
            s1, s2, s3 = rstep[w_r], rstep[or_], rstep[back_r]
            _req(sp_v.step < s1 < s2 < s3 < st_v.step, f"Schur {tag!r} violates step ordering")
            r1 = ", ".join(map(fref, (b_r, c_r, d_r)))
            r2 = ", ".join(map(fref, (kr, w_r, srhs_r, or_, back_r, piv_r)))
            sf = f"{r1}, {sp_s}, {r2}, {st_s}, {fref(st_v.slots[0])}, {sw_e}, {ss_e}, {s3}"
            ddef(sd, f"SchurRule {sc} {p} {q} {m}", sf)
            ln = [*lk, *lw, *l_sc]
            if d.schur_reg is not None and d.a_reg is not None:
                mark(d.schur_reg, d.a_reg)
                ra, sr, sh = fref(d.a_reg), fref(d.schur_reg), f"rect {p} {p}"
                pa = f"toMat ({pr} (s := {sh}) {ra})"
                pbc = f"toMat ({pr} {sd}.b) * toMat ({pr} {sd}.coupling)"
                eb = f"(.mul (program.expand {sd}.b) (program.expand {sd}.coupling))"
                ex = f".add (program.expand (s := {sh}) {ra}) (.scale (-1) {eb})"
                eq = f"toMat ({pr} (s := {sh}) {sr}) = {pa} - {pbc}"
                evs = [(sh, ra), (f"rect {p} {q}", f"{sd}.b"), (f"rect {q} {p}", f"{sd}.coupling")]
                sp2 = "toMat, Expr.eval, Rat.cast_neg, Rat.cast_one, neg_one_smul, ← sub_eq_add_neg"
                ck, tl = ("SolvesAll", "") if d.all_cols else ("Solves", " _")
                ln.extend(eq_lem(f"hSEq_{tag}", sh, sr, ex, eq, evs, sp2))
                c_s = f"  change {ck} (toMat ({pr} (s := {sh}) {sr})) _ _{tl} at {p_sc}"
                ln.append(f"{c_s}\n  rw [hSEq_{tag}] at {p_sc}")
            thm = "schur_solves_all" if d.all_cols else "schur_solves"
            bd = "back_direct (M := machine) holds (by decide +kernel)"
            bk, ck = (
                (f"(fun c => {bd} c)" if d.all_cols else f"({bd} {j_e})"),
                _c(f"{sd}.check machine"),
            )
            hv = f"  have {pid} := {thm} (M := machine) holds {ck} {hs} {hst} {pk} {pw} {p_sc} {bk}"
            return [*ln, hv], pid, f"{sd}.outStack.step"
        (u_r, l_r), bd = (info(d.upper)[0], info(d.lower)[0]), f"bd_{tag}"
        (lu, pu, su_e), (ll, pl, sl_e) = emit_s(d.upper, cone, j_e), emit_s(d.lower, cone, j_e)
        sp_v, st_v, sp_s, st_s, hs, hst = split_stack(d.split_id, d.stack_id, tag, bd)
        ok_o = sp_v.step < rstep[u_r] < st_v.step and sp_v.step < rstep[l_r] < st_v.step
        _req(ok_o, f"BlockDiag {tag!r} order")
        dims = f"{sp_v.shapes[0][0]} {sp_v.shapes[1][0]} {sp_v.shapes[0][1]}"
        bf = f"{sp_s}, {fref(u_r)}, {fref(l_r)}, {st_s}, {fref(st_v.slots[0])}, {su_e}, {sl_e}"
        ddef(bd, f"BlockDiagRule {sc} {dims}", bf)
        ck = _c(f"{bd}.check machine")
        hv = f"  have {pid} := block_diag_solves (M := machine) holds {ck} {hs} {hst} {pu} {pl}"
        return [*lu, *ll, hv], pid, f"{bd}.outStack.step"

    proofs, concls = list[str](), list[str]()
    # Use the original factors and operand. Lean still checks the actual SSA register.
    kron_proofs: dict[ActionGoal, tuple[str, str]] = {}
    for i, (bundle, pt) in enumerate(zip(outputs, trace.ports, strict=True)):
        _req(bundle.port_name == pt.name, f"Bundle {i} port {bundle.port_name!r} != {pt.name!r}")
        d_reg, cset, odefs = info(bundle.derivation)
        _req(pt.value_reg == d_reg, f"Port {pt.name!r} value {pt.value_reg!r} != {d_reg!r}")
        _req(pt.tested_reg == pt.value_reg, f"Port {pt.name!r} tested {pt.tested_reg!r} != value")
        _req(shapes[pt.value_reg] == _gsh(bundle.goal), f"Port {pt.name!r} shape mismatch")
        cone = tuple(sorted(cset | (set(trace.extra_sites) & set(pt.prior))))
        full = set(cone) | {pt.finite_site}
        _req(set(pt.prior) == set(cone), f"Port {pt.name!r} prior {pt.prior} != cone {cone}")
        for lb, act in (("guard", pt.guard), ("status", pt.status), ("mask", pt.mask)):
            _req(set(act) == full, f"Port {pt.name!r} {lb} {act} != {sorted(full)}")
        sh, pn, cn = shape_type(shapes[pt.value_reg]), f"port_{i}", f"cone_{i}"
        st_l = ", ".join(_s(x) for x in (pt.prior, pt.guard, pt.status, pt.mask))
        pf_b = f"{fref(pt.value_reg)}, {fref(pt.tested_reg)}, ⟨{st_l}, ⟨{pt.finite_site}⟩⟩"
        ddef(pn, f"OutputPort finished {sh}", pf_b)
        defs.append(f"def {cn} : List Site := {_s(cone)}")
        goal = bundle.goal
        rw_in = ", ".join(f"hIn{idx}" for idx in sorted(goal_slots(goal)))
        unfold = ", ".join(["toMat", *odefs])
        val_e, ok_g = f"toMat ({pr} {pn}.value)", f"coneCode {pn}.gate.status obs = 0"
        if isinstance(bundle.derivation, KronActionHint):
            _req(isinstance(goal, ActionGoal), "KronActionHint requires ActionGoal")
            assert isinstance(goal, ActionGoal)
            d_k, tag = bundle.derivation, utag(bundle.derivation.tag)
            c1, c2, c3 = (get(vmap, x, "cast") for x in d_k.casts)
            _req(c1.step < c2.step < c3.step, f"Kron {tag!r} violates cast step ordering")
            used.update((c1.name, c2.name, c3.name))
            l_r, r_r, op_r = d_k.regs
            mark(*d_k.regs, c1.regs[0], c2.regs[0], c3.regs[0])
            m, p, n, q, r = *shapes[l_r], *shapes[r_r], shapes[op_r][1]
            kd, kid = f"kr_{tag}", f"hKron_{tag}"
            cs = ", ".join(
                f"⟨{fref(c.regs[0])}, {sref(c.slots[0])}, {c.spec}⟩" for c in (c1, c2, c3)
            )
            ka = f"{fref(l_r)}, {fref(r_r)}, {fref(op_r)}, {cs}"
            kb = f"{fref(c3.slots[0])}, {c1.step}, {c2.step}, {c3.step}"
            ddef(kd, f"KronRule {sc} {m} {n} {p} {q} {r}", f"{ka}, {kb}")
            hs_k = (f"hStart_{tag}", f"hTurn_{tag}", f"hFlat_{tag}")
            for h, fl in zip(hs_k, ("start", "turn", "flat"), strict=True):
                casts.append((h, f"{kd}.{fl}.Holds machine σ"))
            kron_proofs[goal] = (kid, kd)
            hk_a = f"kron_action_holds (M := machine) holds {_c(f'{kd}.check machine')}"
            proofs.append(f"  have {kid} := {hk_a} {hs_k[0]} {hs_k[1]} {hs_k[2]}")
            op_m = render_op_matrix(goal.operator)
            rhs_e = _in_mat(goal.in_rows, goal.cols, goal.operand_slot)
            concl = f"{pn}.Agrees {cn} obs ∧ ({ok_g} → {val_e} = ({op_m} * {rhs_e}))"
            b1 = f"    have hk := {kid}; simp only [{unfold}, {rw_in}] at hk"
            body, ok_v = [f"{b1}; dsimp only [toMat, {pn}]; exact hk"], "_"
        else:
            s_lines, pid, _ = emit_s(bundle.derivation, cn, "j")
            if isinstance(goal, SolveGoal):
                rhs_m, sh_lines = f"({_in_mat(goal.rows, goal.cols, goal.rhs_slot)})", []
            else:
                assert isinstance(goal, SharedSolveGoal)
                ra = goal.rhs_action
                ra_r = _in_mat(ra.in_rows, ra.cols, ra.operand_slot)
                rhs_m = f"({render_op_matrix(ra.operator)} * {ra_r})"
                sk = kron_proofs.get(ra)
                _req(sk is not None, "SharedSolveGoal requires an earlier KronActionHint output")
                assert sk is not None
                sh1 = f"    have hSh_{i} := {sk[0]}; simp only [toMat, {sk[1]}] at hSh_{i}"
                sh_lines = [f"{sh1}; rw [hSh_{i}] at {pid}"]
            eq_s = f"{render_op_matrix(goal.operator)} * col ({val_e}) j = col {rhs_m} j"
            concl = f"{pn}.Agrees {cn} obs ∧ ({ok_g} → {eq_s})"
            t1 = f"    rw [Solves] at {pid}; simp only [{unfold}] at {pid}"
            t2 = f"    simp only [{rw_in}] at {pid}; dsimp only [toMat, {pn}]; exact {pid}"
            ind = [f"  {ln}" for x in s_lines for ln in x.splitlines()]
            hc = f"    have hCone := (hPort_{i}.2 hOk).2.1"
            body, ok_v = [hc, *ind, t1, *sh_lines, t2], "hOk"
        sc_a = f"(p := program) (σ := σ) (env := {pr}) (port := {pn})"
        h_p = f"  have hPort_{i} := success_cone {sc_a} holds {_c(f'{pn}.check {cn}')} obs"
        o_l = f"{h_p}\n  have hOut_{i} : {concl} := by\n    refine ⟨hPort_{i}.1, fun {ok_v} => ?_⟩"
        proofs.append("\n".join([o_l, *body]))
        concls.append(f"({concl})")

    all_n = {k.name for k in trace.kernels} | {v.name for v in trace.views}
    leftover = sorted((all_n | {a.name for a in trace.steps}) - used)
    _req(not leftover, f"Unused/leftover trace entries not certified: {leftover}")
    p_s = ", ".join(f"port_{i}.gate.finite" for i in range(len(outputs)))
    e_s = ", ".join(f"⟨{s}⟩" for s in trace.extra_sites)
    sparts = [*(f"{x}.sites" for x in (*fac_defs.values(), *diag_owner.values()))]
    sparts.append("[" + ", ".join(x for x in (e_s, p_s) if x) + "]")
    s_g = [b.goal for b in outputs if isinstance(b.goal, (SolveGoal, SharedSolveGoal))]
    col_dims = {g.cols if isinstance(g, SolveGoal) else g.rhs_action.cols for g in s_g}
    _req(len(col_dims) <= 1, "Solve outputs in one certificate must share column width")
    params = ["(σ : Env (Val ℝ) startScope)", "(obs : Site → ℕ)"]
    params += [f"(j : Fin {next(iter(col_dims))})"] if col_dims else []
    params.extend(f"({k} : {v})" for k, v in (*wits.items(), *eyes.items(), *casts, *kerns))
    in_lines = []
    for i in sorted(set().union(*(goal_slots(b.goal) for b in outputs))):
        st_i = shape_type(shapes[f"in{i}"])
        lhs_i = f"{pr} (s := {st_i}) {fref(f'in{i}')}"
        in_lines.append(f"  have hIn{i} : {lhs_i} = rho σ (s := {st_i}) (reg inputs {i}) := rfl")
    concl_t = " ∧\n    ".join(["allSites.Nodup", *concls])
    ftup = ", ".join(["(by decide +kernel)", *(f"hOut_{i}" for i in range(len(outputs)))])
    r_sig = "(σ : Env (Val ℝ) startScope) {s : Shape} (r : Ref inputs s)"
    rho_d = f"noncomputable def rho {r_sig} : Val ℝ s := σ (skip extraScope r)"
    h_h = f"  have holds : Program.Holds program σ ({pr}) :=\n"
    h_h += f"    (Relational.Program.holds_iff program σ ({pr})).mpr rfl\n"
    thm = f"{rho_d}\n\ntheorem certified\n    " + "\n    ".join(params)
    thm += f" :\n    {concl_t} := by\n{h_h}" + "\n".join([*in_lines, *proofs, f"  exact ⟨{ftup}⟩"])
    hdr = [header, "open Structax.IR.KroneckerPencil (Machine Cast View skip)", prog_src]
    mid = ["def machine : Machine startScope finished := ⟨program⟩", *defs]
    asd = f"def allSites : List Site := {' ++ '.join(sparts)}"
    return "\n\n".join([*hdr, *mid, asd, thm]) + "\n" + audit()
