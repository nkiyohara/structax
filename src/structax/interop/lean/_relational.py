"""Compositional relational-SSA verification prototype (Issue #143).

Independent query trees, real `structax.ir.Program` lowering into an audited
`SSATrace` (kernel/view/step/port tables), and untrusted local derivation hints
(`FactorHint`, `DiagHint`, `WoodburyHint`, `SchurHint`, `BlockDiagHint`,
`KronActionHint`) compose generically into Lean 4 proofs under `Program.Holds`
and `success_cone`.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from math import isnan
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, NamedTuple, TypeVar, Union

import numpy as np

from ...errors import Unsupported
from ...ir import Program as IRProgram
from ...ir import Value
from ...ir.layout import InputSlot
from ...kernels.cost import Poly
from ._registers import Registers, ir_header, real_weight, shape_type

_T = TypeVar("_T")
_ALLOWED_AXIOMS = ("propext", "Classical.choice", "Quot.sound")
_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_WEIGHT_RE = re.compile(r"^\(?(-?[0-9]+)(?:\s*/\s*([1-9][0-9]*))?\)?$")
_VIEW_RE = re.compile(r"^(?:\.reshape|\.swap\s+[1-9][0-9]*\s+[1-9][0-9]*\s+[1-9][0-9]*)$")
_LEAN_KW = frozenset(
    "abbrev admit axiom by def do else end false fun if import in inductive lemma let match "
    "namespace native_decide open sorry structure then theorem true where with".split()
)
_PRED_U = frozenset({"isfinite", "diagonal", "abs", "triu", "all", "max"})
_PRED_O = frozenset({"ne", "gt", "ge", "lt", "le", "logical_and", "logical_or", "logical_not"})


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise Unsupported(msg)


def _ident(name: str, kind: str) -> str:
    _req(bool(_IDENT_RE.fullmatch(name)) and name not in _LEAN_KW, f"Invalid {kind} {name!r}")
    return name


def _weight(w: str | None, name: str) -> str:
    m = _WEIGHT_RE.fullmatch(w.strip()) if w is not None else None
    _req(m is not None, f"Invalid rational weight {w!r} on step {name!r}")
    assert m is not None
    n, d = int(m.group(1)), int(m.group(2)) if m.group(2) else 1
    return f"({n} / {d})" if d != 1 else f"({n})"


def _shape(v: Value) -> tuple[int, ...]:
    out = [d.value if isinstance(d, Poly) else d for d in v.shape]
    _req(all(type(c) is int and c > 0 for c in out), f"Expected positive shape, got {v.shape}")
    return tuple(int(c) for c in out if isinstance(c, int))


class InputMatrix(NamedTuple):
    slot: int
    rows: int
    cols: int


class InputDiag(NamedTuple):
    slot: int
    size: int


class UpdateOp(NamedTuple):
    base: OpNode
    left: InputMatrix
    right: InputMatrix


class BlockOp(NamedTuple):
    a: OpNode
    b: InputMatrix
    c: InputMatrix
    d: OpNode


class BlockDiagOp(NamedTuple):
    a: OpNode
    d: OpNode


class KronOp(NamedTuple):
    left: InputMatrix
    right: InputMatrix


OpNode = Union[InputMatrix, InputDiag, UpdateOp, BlockOp, BlockDiagOp, KronOp]


class SolveGoal(NamedTuple):
    operator: OpNode
    rhs_slot: int
    rows: int
    cols: int


class ActionGoal(NamedTuple):
    operator: KronOp
    operand_slot: int
    in_rows: int
    out_rows: int
    cols: int


class SharedSolveGoal(NamedTuple):
    operator: OpNode
    rhs_action: ActionGoal


Goal = Union[SolveGoal, ActionGoal, SharedSolveGoal]


def op_dim(node: OpNode) -> int:
    if isinstance(node, InputMatrix):
        _req(node.rows == node.cols, "Expected square matrix")
        return node.rows
    if isinstance(node, InputDiag):
        return node.size
    if isinstance(node, UpdateOp):
        return op_dim(node.base)
    _req(isinstance(node, (BlockOp, BlockDiagOp)), "KronOp is not a square solve operator")
    assert isinstance(node, (BlockOp, BlockDiagOp))
    return op_dim(node.a) + op_dim(node.d)


def op_slots(node: OpNode) -> set[int]:
    if isinstance(node, (InputMatrix, InputDiag)):
        return {node.slot}
    if isinstance(node, UpdateOp):
        return op_slots(node.base) | {node.left.slot, node.right.slot}
    if isinstance(node, BlockOp):
        return op_slots(node.a) | {node.b.slot, node.c.slot} | op_slots(node.d)
    if isinstance(node, BlockDiagOp):
        return op_slots(node.a) | op_slots(node.d)
    return {node.left.slot, node.right.slot}


def goal_slots(goal: Goal) -> set[int]:
    if isinstance(goal, SolveGoal):
        return op_slots(goal.operator) | {goal.rhs_slot}
    sub = {goal.operand_slot} if isinstance(goal, ActionGoal) else goal_slots(goal.rhs_action)
    return op_slots(goal.operator) | sub


def _in_mat(r: int, c: int, slot: int, env: str = "rho σ") -> str:
    return f"toMat ({env} (s := rect {r} {c}) (reg inputs {slot}))"


def render_op_matrix(node: OpNode, env: str = "rho σ") -> str:
    """Render the independent Lean matrix expression of `node` over `inputs`."""

    def _r(x: OpNode) -> str:
        return render_op_matrix(x, env)

    if isinstance(node, InputMatrix):
        return f"({_in_mat(node.rows, node.cols, node.slot, env)})"
    if isinstance(node, InputDiag):
        e = f"({env} (s := ⟨{node.size}, none⟩) (reg inputs {node.slot})) i 0"
        return f"(Matrix.diagonal (fun i : Fin {node.size} => {e}))"
    if isinstance(node, UpdateOp):
        return f"({_r(node.base)} + {_r(node.left)} * {_r(node.right)})"
    if isinstance(node, BlockOp):
        return f"(Block.blocks {_r(node.a)} {_r(node.b)} {_r(node.c)} {_r(node.d)})"
    if isinstance(node, BlockDiagOp):
        return f"(Block.blocks {_r(node.a)} 0 0 {_r(node.d)})"
    return f"(KroneckerPencil.kron {_r(node.left)} {_r(node.right)})"


@dataclass(frozen=True, slots=True)
class KernelEntry:
    name: str
    kind: Literal["factor", "solve", "diag_inv"]
    step: int
    regs: tuple[str, ...]
    sites: tuple[int, ...]
    guard: tuple[int, ...]
    shape: tuple[int, ...]
    ref_id: str = ""
    witness: str = ""


@dataclass(frozen=True, slots=True)
class ViewEntry:
    name: str
    kind: Literal["eye", "split", "stack", "cast"]
    step: int
    regs: tuple[str, ...]
    slots: tuple[str, ...]
    shapes: tuple[tuple[int, ...], ...]
    spec: str = ""


@dataclass(frozen=True, slots=True)
class ArithStep:
    name: str
    step: int
    kind: Literal["mul", "add", "scale", "trans", "conj"]
    operands: tuple[str, ...]
    shape: tuple[int, ...]
    weight: str | None = None


@dataclass(frozen=True, slots=True)
class PortSpec:
    name: str
    value_reg: str
    tested_reg: str
    finite_site: int
    prior: tuple[int, ...]
    guard: tuple[int, ...]
    status: tuple[int, ...]
    mask: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SSATrace:
    input_slots: tuple[InputSlot, ...]
    kernels: tuple[KernelEntry, ...]
    views: tuple[ViewEntry, ...]
    steps: tuple[ArithStep, ...]
    ports: tuple[PortSpec, ...]


def validate_trace(trace: SSATrace) -> tuple[dict[str, tuple[int, ...]], dict[str, int]]:
    """Validate kernel/view/step tables, distinct sites/witnesses, guards, and causal order."""
    _req(bool(trace.input_slots) and bool(trace.ports), "Trace needs input slots and output ports")
    shapes: dict[str, tuple[int, ...]] = {}
    rstep: dict[str, int] = {}
    rsites: dict[str, set[int]] = {}
    for i, sl in enumerate(trace.input_slots):
        _req(sl.index == i, f"Input slots must be 0..n-1, got {sl.index} at {i}")
        shape_type(sl.shape)
        shapes[f"in{i}"], rstep[f"in{i}"], rsites[f"in{i}"] = sl.shape, -1, set()
    seen_s: dict[int, str] = {}
    fmap: dict[str, KernelEntry] = {}
    wits: set[str] = set()
    seen_p: set[str] = set()

    def claim(site: int, who: str) -> None:
        _req(site >= 0, f"Status site must be non-negative on {who}, got {site}")
        _req(site not in seen_s, f"Duplicate status site {site} ({seen_s.get(site)}, {who})")
        seen_s[site] = who

    for k in trace.kernels:
        _ident(k.name, f"{k.kind} kernel")
        exp = {"factor": 2, "diag_inv": 1, "solve": 0}[k.kind]
        _req(len(k.sites) == exp and len(k.regs) == 1, f"{k.kind} {k.name!r} arity mismatch")
        if k.kind == "factor":
            _ident(k.witness, "factor witness")
            _req(k.name not in fmap, f"Duplicate factor kernel {k.name!r}")
            _req(k.witness not in wits, f"Duplicate witness {k.witness!r} across factors")
            wits.add(k.witness)
            fmap[k.name] = k
        for s in k.sites:
            claim(s, f"{k.kind} {k.name}")
    for pt in trace.ports:
        _ident(pt.name, "output port")
        _req(pt.name not in seen_p, f"Duplicate output port {pt.name!r}")
        seen_p.add(pt.name)
        claim(pt.finite_site, f"port {pt.name}")

    seen_st: set[int] = set()
    def_s: set[int] = set()

    def def_r(nm: str, sh: tuple[int, ...], sn: int, st: set[int]) -> None:
        _ident(nm, "register")
        shape_type(sh)
        _req(nm not in shapes, f"Duplicate register {nm!r}")
        shapes[nm], rstep[nm], rsites[nm] = sh, sn, set(st)

    def rd(nm: str, sn: int, who: str) -> tuple[tuple[int, ...], set[int]]:
        _req(nm in shapes, f"{who} reads undefined register {nm!r}")
        _req(rstep[nm] < sn, f"{who} at step {sn} reads future register {nm!r}")
        return shapes[nm], rsites[nm]

    def chk_g(g: tuple[int, ...], need: set[int], who: str) -> None:
        gs = set(g)
        _req(gs <= def_s, f"{who} guard has unknown/future sites {sorted(gs - def_s)}")
        _req(need <= gs, f"{who} guard missing upstream sites {sorted(need - gs)}")

    evs: list[KernelEntry | ViewEntry | ArithStep] = sorted(
        (*trace.kernels, *trace.views, *trace.steps), key=lambda e: e.step
    )
    for it in evs:
        sn = it.step
        _req(sn >= 0 and sn not in seen_st, f"Invalid or duplicate step {sn}")
        seen_st.add(sn)
        if isinstance(it, KernelEntry):
            sh, up = rd(it.regs[0], sn, f"{it.kind} {it.name!r}")
            if it.kind == "factor":
                _req(sh == it.shape and sh[0] == sh[1], f"Factor {it.name!r} needs square mat")
                chk_g(it.guard, up, f"Factor {it.name!r}")
                def_s.update(it.sites)
            elif it.kind == "solve":
                _req(it.ref_id in fmap, f"Solve {it.name!r} unknown factor {it.ref_id!r}")
                fk = fmap[it.ref_id]
                _req(fk.step < sn and fk.shape[0] == it.shape[0] and sh == it.shape, "Solve bad")
                chk_g(it.guard, up | set(fk.guard) | set(fk.sites), f"Solve {it.name!r}")
                def_r(it.name, it.shape, sn, set(it.guard))
            else:
                _req(sh == (it.shape[0],) and it.shape[0] == it.shape[1], "DiagInv shape mismatch")
                def_s.update(it.sites)
                chk_g(it.guard, up | set(it.sites), f"DiagInv {it.name!r}")
                def_r(it.name, it.shape, sn, set(it.guard))
        elif isinstance(it, ViewEntry):
            _ident(it.name, f"{it.kind} view")
            rsh = [rd(r, sn, f"{it.kind} {it.name!r}") for r in it.regs]
            up_v = set().union(*(u for _, u in rsh)) if rsh else set()
            if it.kind == "eye":
                _req(not rsh and len(it.slots) == 1, "Eye expects 0 inputs, 1 slot")
            elif it.kind == "split":
                su, sh_l = it.shapes
                _req(rsh[0][0] == (su[0] + sh_l[0], su[1]) and su[1] == sh_l[1], "Split mismatch")
            elif it.kind == "stack":
                (su, _), (sh_l, _) = rsh
                _req((su[0] + sh_l[0], su[1]) == it.shapes[0] and su[1] == sh_l[1], "Stack bad")
            else:
                _req(bool(_VIEW_RE.fullmatch(it.spec)), f"Invalid cast view {it.spec!r}")
            for sl_n, sh_v in zip(it.slots, it.shapes, strict=True):
                def_r(sl_n, sh_v, sn, up_v)
        else:
            ar = 2 if it.kind in ("mul", "add") else 1
            _req(len(it.operands) == ar, f"Step {it.name!r} expected {ar} operands")
            if it.kind == "scale":
                _weight(it.weight, it.name)
            def_r(it.name, it.shape, sn, set().union(*(rd(o, sn, it.name)[1] for o in it.operands)))
    for pt in trace.ports:
        _req(pt.value_reg in shapes and pt.tested_reg in shapes, f"Port {pt.name!r} undefined reg")
    return shapes, rstep


def encode_program(
    program: IRProgram, *, input_slots: tuple[InputSlot, ...] | None = None
) -> SSATrace:
    """Lower a real `structax.ir.Program` into an audited `SSATrace` with kernel/view tables."""
    _req(bool(program.inputs) and bool(program.results), "Program needs inputs and results")
    slots = input_slots or tuple(
        InputSlot(i, _shape(v), v.dtype) for i, v in enumerate(program.inputs)
    )
    _req(len(slots) == len(program.inputs), "InputSlot count must match program.inputs")
    vreg: dict[Value, str] = {}
    vg: dict[Value, set[int]] = {}
    for i, (v, sl) in enumerate(zip(program.inputs, slots, strict=True)):
        _req(_shape(v) == sl.shape, f"Input {i} shape mismatch")
        vreg[v], vg[v] = f"in{i}", set()
    needed = {v for res in program.results for v in res.leaves()}
    live: set[int] = set()
    for idx in range(len(program.body) - 1, -1, -1):
        ins = program.body[idx]
        if any(o in needed for o in ins.outputs):
            live.add(idx)
            needed.update(a for a in ins.inputs if isinstance(a, Value))
    for idx, ins in enumerate(program.body):
        _req(idx in live, f"Unused/leftover instruction {ins.op!r} at step {idx}")

    consts: dict[Value, object] = {}
    sites_of: dict[Value, set[int]] = {}
    prior_of: dict[Value, tuple[set[int], int]] = {}
    pred_m: dict[Value, tuple[Value, bool]] = {}
    chk: dict[int, tuple[Value, bool]] = {}
    vlink: dict[Value, Value] = {}
    gated: dict[Value, tuple[Value, set[int]]] = {}
    masks: dict[Value, tuple[Value, set[int]]] = {}
    lu_st: dict[Value, int] = {}
    div_site: dict[Value, int] = {}
    tri_l: dict[Value, tuple[int, Value, set[int]]] = {}
    slices: dict[Value, list[tuple[int, int, int, Value]]] = {}
    cast3d: dict[Value, tuple[Value, tuple[int, int, int], bool]] = {}
    f_raw: list[tuple[str, int, str, list[int | None], tuple[int, ...], tuple[int, ...]]] = []
    kernels: list[KernelEntry] = []
    views: list[ViewEntry] = []
    steps: list[ArithStep] = []
    cnt: dict[str, int] = {}
    next_site = 1

    def fresh(p: str) -> str:
        cnt[p] = cnt.get(p, 0) + 1
        return f"{p}{cnt[p] - 1}"

    def reg(v: Value) -> str:
        _req(v in vreg, "Instruction reads unencoded register")
        return vreg[v]

    def peel(v: Value) -> Value:
        while v in gated:
            v = gated[v][0]
        return v

    for idx, ins in enumerate(program.body):
        op, st, ins_in, ins_out = ins.op, dict(ins.static), ins.inputs, ins.outputs
        if op == "constant":
            consts[ins_out[0]] = st["value"]
            if st["value"] == 0 and ins_out[0].dtype == np.dtype("int32"):
                sites_of[ins_out[0]] = set()
        elif op in _PRED_U:
            rt, fn = pred_m.get(ins_in[0], (ins_in[0], False))
            pred_m[ins_out[0]] = (rt, op == "isfinite" or (op == "all" and fn))
        elif op in _PRED_O:
            rts = [pred_m.get(a, (a, False))[0] for a in ins_in if a not in consts]
            if rts:
                pred_m[ins_out[0]] = (rts[0], False)
        elif op == "eq":
            a, b = ins_in
            for x, y in ((a, b), (b, a)):
                if y in consts and consts[y] == 0 and x in sites_of:
                    vlink[ins_out[0]] = x
                    break
        elif op == "check":
            _req(ins_in[0] in pred_m, f"Check at step {idx} has unrecognized predicate")
            raw_s, is_fin = pred_m[ins_in[0]]
            subj, sid, next_site = peel(raw_s), next_site, next_site + 1
            sites_of[ins_out[0]], chk[sid] = {sid}, (subj, is_fin)
            if subj in lu_st:
                fi, pos = lu_st[subj], (0 if is_fin else 1)
                _req(f_raw[fi][3][pos] is None, f"Duplicate check on factor f{fi}")
                f_raw[fi][3][pos] = sid
            elif not is_fin and len(_shape(subj)) == 1:
                div_site[subj] = sid
        elif op == "maximum":
            sa, sb = sites_of[ins_in[0]], sites_of[ins_in[1]]
            sites_of[ins_out[0]] = sa | sb
            for pre, cand in ((sa, sb), (sb, sa)):
                if len(cand) == 1:
                    s0 = next(iter(cand))
                    if s0 not in pre and chk[s0][1] and chk[s0][0] not in lu_st:
                        prior_of[ins_out[0]] = (pre, s0)
                        break
        elif op == "guard":
            out, (val, status) = ins_out[0], ins_in
            st_s = set(sites_of[status])
            gated[out], vg[out] = (val, st_s), vg.get(val, set()) | st_s
            if val in vreg:
                vreg[out] = vreg[val]
            if val in lu_st:
                lu_st[out] = lu_st[val]
            if val in vlink:
                vlink[out] = vlink[val]
        elif op == "where":
            cond, val, fill = ins_in
            fv = consts.get(fill)
            _req(cond in vlink and isinstance(fv, float) and isnan(fv), f"Bad where at {idx}")
            masks[ins_out[0]] = (val, set(sites_of[vlink[cond]]))
        elif op == "lu":
            packed, piv = ins_out
            sh = _shape(ins_in[0])
            _req(len(sh) == 2 and sh[0] == sh[1], f"LU expects square matrix at step {idx}")
            fi, g0 = len(f_raw), tuple(sorted(vg.get(ins_in[0], set())))
            f_raw.append((f"f{fi}", idx, reg(ins_in[0]), [None, None], g0, sh))
            lu_st[packed] = lu_st[piv] = fi
        elif op == "pivots_to_permutation":
            lu_st[ins_out[0]] = lu_st[ins_in[0]]
        elif op == "gather":
            tri_l[ins_out[0]] = (lu_st[ins_in[1]], ins_in[0], set())
        elif op == "solve_triangular":
            out, (pk, ri) = ins_out[0], ins_in
            fi, lo, un = lu_st[pk], st.get("lower"), st.get("unit")
            g_fi, orig, gset = tri_l[ri]
            _req(g_fi == fi and lo is un, f"Unsupported/mismatched solve_triangular at step {idx}")
            ag = gset | vg.get(pk, set()) | vg.get(orig, set())
            if lo is True:
                tri_l[out] = (fi, orig, ag)
            else:
                nm, gt, sh = fresh("sol"), tuple(sorted(ag)), _shape(out)
                kernels.append(KernelEntry(nm, "solve", idx, (reg(orig),), (), gt, sh, f"f{fi}"))
                vreg[out], vg[out] = nm, ag
        elif op == "div":
            _req(consts.get(ins_in[0]) == 1.0, f"Only reciprocal 1/d supported at step {idx}")
            vlink[ins_out[0]] = ins_in[1]
        elif op == "diag":
            _req(ins_in[0] in vlink, f"diag at step {idx} must wrap reciprocal 1/d")
            den, raw_d = vlink[ins_in[0]], peel(vlink[ins_in[0]])
            _req(raw_d in div_site, f"Diagonal divisor missing check at step {idx}")
            ds, nm, sz = div_site[raw_d], fresh("dinv"), _shape(raw_d)[0]
            ag = vg.get(ins_in[0], set()) | vg.get(den, set()) | {ds}
            gt = tuple(sorted(ag))
            kernels.append(KernelEntry(nm, "diag_inv", idx, (reg(den),), (ds,), gt, (sz, sz)))
            vreg[ins_out[0]], vg[ins_out[0]] = nm, ag
        elif op == "eye":
            nm, d = fresh("eye"), _shape(ins_out[0])[0]
            views.append(ViewEntry(nm, "eye", idx, (), (nm,), ((d, d),)))
            vreg[ins_out[0]], vg[ins_out[0]] = nm, set()
        elif op == "getitem":
            out, src, ix = ins_out[0], ins_in[0], st.get("index")
            _req(isinstance(ix, tuple) and len(ix) == 1, "Row slice only")
            assert isinstance(ix, tuple)
            slc = ix[0]
            _req(isinstance(slc, tuple) and len(slc) == 4 and slc[0] == "slice", "Row slice only")
            assert isinstance(slc, tuple)
            r0 = slc[1].value if isinstance(slc[1], Poly) else slc[1]
            r1 = slc[2].value if isinstance(slc[2], Poly) else slc[2]
            _req(type(r0) is int and type(r1) is int and slc[3] is None, "Unit int slice only")
            assert isinstance(r0, int) and isinstance(r1, int)
            slices.setdefault(src, []).append((r0, r1, idx, out))
            bkt = slices[src]
            if len(bkt) == 2:
                (a0, e0, i0, v0), (a1, e1, i1, v1) = sorted(bkt, key=lambda t: t[0])
                sh = _shape(src)
                _req(a0 == 0 and e0 == a1 and e1 == sh[0], f"Row slices must partition {sh[0]}")
                sp = fresh("split")
                sl_t, sh_t = (f"{sp}_u", f"{sp}_l"), ((e0, sh[1]), (e1 - e0, sh[1]))
                views.append(ViewEntry(sp, "split", max(i0, i1), (reg(src),), sl_t, sh_t))
                vreg[v0], vg[v0] = sl_t[0], set(vg.get(src, set()))
                vreg[v1], vg[v1] = sl_t[1], set(vg.get(src, set()))
                del slices[src]
        elif op == "concatenate":
            _req(st.get("axis", 0) == 0 and len(ins_in) == 2, "Expected axis=0 binary concat")
            u, lo, nm = ins_in[0], ins_in[1], fresh("stack")
            sh_o = _shape(ins_out[0])
            views.append(ViewEntry(nm, "stack", idx, (reg(u), reg(lo)), (nm,), (sh_o,)))
            vreg[ins_out[0]], vg[ins_out[0]] = nm, vg.get(u, set()) | vg.get(lo, set())
        elif op == "reshape":
            out, src, sh = ins_out[0], ins_in[0], _shape(ins_out[0])
            if len(sh) == 3:
                cast3d[out] = (src, (sh[0], sh[1], sh[2]), False)
            elif len(sh) == 2:
                orig, sp_s = (src, ".reshape")
                if src in cast3d and cast3d[src][2]:
                    orig, (a, b, r), _ = cast3d.pop(src)
                    sp_s = f".swap {a} {b} {r}"
                nm = fresh("cast")
                views.append(ViewEntry(nm, "cast", idx, (reg(orig),), (nm,), (sh,), sp_s))
                vreg[out], vg[out] = nm, set(vg.get(orig, set()))
            else:
                raise Unsupported(f"Unsupported reshape {sh} at step {idx}")
        elif op == "moveaxis" and ins_in[0] in cast3d and not cast3d[ins_in[0]][2]:
            _req((st.get("source"), st.get("destination")) in ((0, 1), (1, 0)), "Bad moveaxis")
            orig, dims, _ = cast3d.pop(ins_in[0])
            cast3d[ins_out[0]] = (orig, dims, True)
        elif op in ("matmul", "add", "neg", "mul", "conj", "transpose"):
            out = ins_out[0]
            if op == "mul" and any(a in pred_m for a in ins_in):
                pred_m[out] = (next(pred_m[a][0] for a in ins_in if a in pred_m), False)
                continue
            nm, sh = fresh("s"), _shape(out)
            if op in ("matmul", "add"):
                a, b = ins_in
                ak: Literal["mul", "add"] = "mul" if op == "matmul" else "add"
                steps.append(ArithStep(nm, idx, ak, (reg(a), reg(b)), sh))
                vreg[out], vg[out] = nm, vg.get(a, set()) | vg.get(b, set())
            elif op == "mul":
                cv, xv = (ins_in[0], ins_in[1]) if ins_in[0] in consts else (ins_in[1], ins_in[0])
                _req(cv in consts, f"mul at step {idx} requires a static rational scalar")
                w = real_weight(consts[cv], xv.dtype)
                steps.append(ArithStep(nm, idx, "scale", (reg(xv),), sh, w))
                vreg[out], vg[out] = nm, set(vg.get(xv, set()))
            else:
                a = ins_in[0]
                _req(op != "transpose" or len(_shape(a)) == 2, f"Unsupported transpose at {idx}")
                uk: Literal["scale", "conj", "trans"] = (
                    "scale" if op == "neg" else "conj" if op == "conj" else "trans"
                )
                steps.append(ArithStep(nm, idx, uk, (reg(a),), sh, "(-1)" if op == "neg" else None))
                vreg[out], vg[out] = nm, set(vg.get(a, set()))
        else:
            raise Unsupported(f"Unsupported IR instruction {op!r} at step {idx}")

    _req(not slices and not cast3d, "Unpaired slice or incomplete 3D cast in program")
    for fi, (fn, fstep, fm, fs, fg, fsh) in enumerate(f_raw):
        _req(fs[0] is not None and fs[1] is not None, f"Factor {fn} missing finite/pivot check")
        assert fs[0] is not None and fs[1] is not None
        ke = KernelEntry(fn, "factor", fstep, (fm,), (fs[0], fs[1]), fg, fsh, witness=f"wF{fi}")
        kernels.append(ke)
    kernels.sort(key=lambda k: k.step)
    ports: list[PortSpec] = []
    for i, res in enumerate(program.results):
        val = res.value
        _req(isinstance(val, Value) and val in masks, f"Output {i} is missing safety mask")
        assert isinstance(val, Value)
        gv, msites = masks[val]
        _req(gv in gated, f"Output {i} is missing guard edge")
        rv, gsites = gated[gv]
        st_s = sites_of[res.status]
        pr, fsid = prior_of.get(res.status, (set(), next(iter(st_s)) if len(st_s) == 1 else -1))
        _req(fsid >= 0 and chk[fsid][1], f"Output {i} status must join prior cone with finite")
        t = tuple(tuple(sorted(x)) for x in (pr, gsites, st_s, msites))
        ports.append(PortSpec(f"out{i}", reg(rv), reg(chk[fsid][0]), fsid, t[0], t[1], t[2], t[3]))
    trace = SSATrace(slots, tuple(kernels), tuple(views), tuple(steps), tuple(ports))
    validate_trace(trace)
    return trace


class FactorHint(NamedTuple):
    tag: str
    solve_id: str
    all_cols: bool = False


class DiagHint(NamedTuple):
    tag: str
    inv_id: str
    mul_reg: str
    all_cols: bool = False


class WoodburyHint(NamedTuple):
    tag: str
    eye_id: str
    regs: tuple[str, str, str, str, str, str]  # (left, right, rhs, core, proj, ans)
    base_u: SolveHint
    base_b: SolveHint
    core: SolveHint
    all_cols: bool = False
    neg_left_from: str | None = None


class SchurHint(NamedTuple):
    tag: str
    split_id: str
    stack_id: str
    regs: tuple[str, str, str, str, str, str]  # (b, c, d, schur_rhs, back, pivot_rows)
    coupling: SolveHint
    forward: SolveHint
    schur: SolveHint
    all_cols: bool = False
    schur_reg: str | None = None
    a_reg: str | None = None


class BlockDiagHint(NamedTuple):
    tag: str
    split_id: str
    stack_id: str
    upper: SolveHint
    lower: SolveHint


class KronActionHint(NamedTuple):
    tag: str
    regs: tuple[str, str, str]  # (left, right, operand)
    casts: tuple[str, str, str]  # (start_id, turn_id, flat_id)


SolveHint = Union[FactorHint, DiagHint, WoodburyHint, SchurHint, BlockDiagHint]
OutputHint = Union[SolveHint, KronActionHint]


class OutputBundle(NamedTuple):
    goal: Goal
    port_name: str
    derivation: OutputHint


def _sites(sites: tuple[int, ...]) -> str:
    return "[" + ", ".join(f"⟨{s}⟩" for s in sites) + "]"


def _chk(expr: str) -> str:
    return f"(by decide +kernel : {expr} = true)"


def emit_certificate(trace: SSATrace, outputs: tuple[OutputBundle, ...]) -> str:
    """Emit a self-contained Lean 4 certificate from independent query, audited trace, and hints."""
    shapes, rstep = validate_trace(trace)
    _req(len(outputs) == len(trace.ports), "Output bundles must match trace output ports")
    header = ir_header(trace.input_slots, "IR.Relational", "IR.Relational")
    dt: np.dtype[np.float64] = np.dtype(np.float64)
    extras = [p for vw in trace.views for p in zip(vw.slots, vw.shapes, strict=True)]
    extras.extend((k.name, k.shape) for k in trace.kernels if k.kind != "factor")
    eidx = {nm: i for i, (nm, _) in enumerate(extras)}
    kmap = {k.name: k for k in trace.kernels}
    vmap = {v.name: v for v in trace.views}
    amap = {a.name: a for a in trace.steps}
    env: dict[str, Value] = {
        nm: Value(tuple(Poly.constant(d) for d in sh), dt)
        for nm, sh in (*extras, *((f"in{s.index}", s.shape) for s in trace.input_slots))
    }
    regs = Registers(list(env.values()), "startScope")
    for st in trace.steps:
        val = Value(tuple(Poly.constant(d) for d in st.shape), dt)
        ops = " ".join(regs.ref(env[o]) for o in st.operands)
        w = _weight(st.weight, st.name) if st.kind == "scale" else ""
        regs.bind(val, f".scale {w} {ops}" if st.kind == "scale" else f".{st.kind} {ops}")
        env[st.name] = val
    ex_sh = ", ".join(shape_type(sh) for _, sh in extras)
    s0 = f"def extraScope : List Shape := [{ex_sh}]\n"
    s1 = "def startScope : List Shape := extraScope ++ inputs\n"
    prog_src = s0 + s1 + regs.region("program", "finished", typed=True)
    used: set[str] = set()
    tags: set[str] = set()
    defs: list[str] = []
    wits: dict[str, str] = {}
    eyes: dict[str, str] = {}
    casts: list[tuple[str, str]] = []
    kerns: list[tuple[str, str]] = []

    def utag(t: str) -> str:
        _ident(t, "derivation tag")
        _req(t not in tags, f"Duplicate derivation tag {t!r}")
        tags.add(t)
        return t

    def get(tbl: dict[str, _T], key: str, kind: str) -> _T:
        _req(key in tbl and getattr(tbl[key], "kind") == kind, f"Unknown {kind} {key!r}")
        return tbl[key]

    def sref(nm: str) -> str:
        _req(nm in eidx, f"Expected start-scope slot, got {nm!r}")
        return f"(reg startScope {eidx[nm]})"

    def fref(nm: str) -> str:
        _req(nm in env, f"Undefined register {nm!r}")
        return regs.ref(env[nm], "finished")

    def mark(*names: str) -> None:
        for nm in names:
            if nm in amap and nm not in used:
                used.add(nm)
                mark(*amap[nm].operands)

    def info(d: OutputHint) -> tuple[str, set[int], list[str]]:
        if isinstance(d, FactorHint):
            sk = get(kmap, d.solve_id, "solve")
            fk = get(kmap, sk.ref_id, "factor")
            return sk.name, set(sk.guard) | set(fk.guard) | set(fk.sites), [f"f_{d.tag}"]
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

    def rhs_rw(pid: str, ref: str, rg: str) -> list[str]:
        if rg not in eidx:
            return []
        eq = f"toMat (program.run σ {ref}) = toMat (σ {sref(rg)})"
        return [f"  have {pid}_rhs : {eq} := rfl\n  rw [{pid}_rhs] at {pid}"]

    def split_stack(sp_id: str, st_id: str, tag: str, dn: str) -> tuple[str, str, str, str]:
        sp, st = get(vmap, sp_id, "split"), get(vmap, st_id, "stack")
        used.update((sp.name, st.name))
        mark(*sp.regs, *st.regs)
        a = f"{fref(sp.regs[0])}, {sref(sp.slots[0])}, {sref(sp.slots[1])}, 0, {sp.shapes[0][0]}"
        sp_s = f"⟨{a}, {sp.step}⟩"
        st_s = f"⟨{fref(st.regs[0])}, {fref(st.regs[1])}, {sref(st.slots[0])}, {st.step}⟩"
        hs, hst = f"hSplit_{tag}", f"hStack_{tag}"
        casts.append((hs, f"{dn}.rhsSplit.Holds σ (program.run σ)"))
        casts.append((hst, f"{dn}.outStack.Holds σ (program.run σ)"))
        return sp_s, st_s, hs, hst

    def eq_lem(
        nm: str, sh: str, rg: str, ex: str, eq: str, evs: list[tuple[str, str]], sp: str
    ) -> list[str]:
        he = f"holds_eq (M := machine) (s := {sh}) (r := {rg}) (e := {ex}) holds"
        pf = "congrFun (congrFun (program.eval_expand σ)"
        ev = [f"    have hE{i} := {pf} ({s0})) {r0}" for i, (s0, r0) in enumerate(evs)]
        hs = ", ".join(f"hE{i}" for i in range(len(evs)))
        h1 = f"  have {nm} : {eq} := by\n    have h := {he} (by decide +kernel)"
        return [h1, *ev, f"    simpa [{sp}, {hs}] using h"]

    def hv_m(pid: str, thm: str, rule: str, rest: str) -> str:
        return f"  have {pid} := {thm} (M := machine) holds {_chk(f'{rule}.check machine')} {rest}"

    def emit_s(d: SolveHint, cone: str, j_e: str) -> tuple[list[str], str]:
        if isinstance(d, FactorHint):
            tag, sk = utag(d.tag), get(kmap, d.solve_id, "solve")
            fk = get(kmap, sk.ref_id, "factor")
            used.update((fk.name, sk.name))
            mark(fk.regs[0], sk.regs[0])
            fd, ud, (rows, cols) = f"f_{tag}", f"u_{tag}", sk.shape
            f_a = f"{fref(fk.regs[0])}, {fk.step}, ⟨{fk.sites[0]}⟩, ⟨{fk.sites[1]}⟩"
            defs.append(f"def {fd} : FactorStep finished {rows} := ⟨{f_a}, {_sites(fk.guard)}⟩")
            u_f = f"{sref(sk.name)}, {fref(sk.regs[0])}, {sk.step}, {_sites(sk.guard)}"
            defs.append(f"def {ud} : SolveStep startScope finished {rows} {cols} := ⟨{u_f}⟩")
            w = fk.witness
            wits.setdefault(w, f"Factorization {rows} ℝ")
            bd = f"{w}.Substitutes ⟨y, toMat (σ {ud}.slot)⟩ (toMat (program.run σ {ud}.rhs))"
            sub = f"∀ c, ∃ y, {bd} c" if d.all_cols else f"∃ y, {bd} {j_e}"
            g = f"(∀ s ∈ {fd}.sites, obs s = 0) → (∀ s ∈ {ud}.guard, obs s = 0)"
            kerns.append(
                (f"hKern_{tag}", f"{g} → {w}.Factors (toMat (program.run σ {fd}.matrix)) ∧ {sub}")
            )
            thm, pid = ("factors_solves_all" if d.all_cols else "factors_solves"), f"hSol_{tag}"
            sh = f"rect {rows} {cols}"
            eq = f"toMat (program.run σ (s := {sh}) {fref(sk.name)}) = toMat (σ {ud}.slot)"
            l1 = f"  have {pid} := {thm} {_chk(f'{ud}.check {fd} {cone}')} hCone {w} hKern_{tag}"
            l2 = f"  have {pid}_slot : {eq} := rfl\n  rw [← {pid}_slot] at {pid}"
            return [l1, l2, *rhs_rw(pid, f"{ud}.rhs", sk.regs[0])], pid
        if isinstance(d, DiagHint):
            tag, dk = utag(d.tag), get(kmap, d.inv_id, "diag_inv")
            _req(d.mul_reg in amap, f"Unknown diag mul step {d.mul_reg!r}")
            step = amap[d.mul_reg]
            _req(step.kind == "mul" and step.operands[0] == dk.name, "DiagHint mul_reg mismatch")
            rhs_r, cols, sz = step.operands[1], step.shape[1], dk.shape[0]
            used.add(dk.name)
            mark(d.mul_reg, dk.regs[0])
            dd = f"d_{tag}"
            d_a = f"{fref(dk.regs[0])}, {sref(dk.name)}, {fref(rhs_r)}, {fref(d.mul_reg)}"
            d_b = f"{dk.step}, {step.step}, ⟨{dk.sites[0]}⟩, {_sites(dk.guard)}"
            defs.append(f"def {dd} : DiagStep startScope finished {sz} {cols} := ⟨{d_a}, {d_b}⟩")
            g = f"obs {dd}.divisorSite = 0 → (∀ s ∈ {dd}.guard, obs s = 0)"
            ex = f"∃ w : Reciprocal {sz} ℝ, toMat (σ {dd}.inverse) = w.matrix ∧"
            kerns.append(
                (f"hDiag_{tag}", f"{g} → {ex} w.Contracts fun i => program.run σ {dd}.divisor i 0")
            )
            pid, thm = f"hSol_{tag}", ("diag_solves_all" if d.all_cols else "diag_solves")
            tl, ck = ("" if d.all_cols else f" {j_e}"), _chk(f"{dd}.check machine {cone}")
            l1 = f"  have {pid} := {thm} (M := machine) holds {ck} hCone hDiag_{tag}{tl}"
            return [l1, *rhs_rw(pid, f"{dd}.rhs", rhs_r)], pid
        if isinstance(d, WoodburyHint):
            tag, eye = utag(d.tag), get(vmap, d.eye_id, "eye")
            used.add(eye.name)
            l_r, r_r, rhs_r, core_r, proj_r, ans_r = d.regs
            bu, bb, cs = info(d.base_u)[0], info(d.base_b)[0], info(d.core)[0]
            mark(*d.regs)
            n, r, m = *shapes[l_r], shapes[rhs_r][1]
            s_bu, s_bb, s_c, s_a = (rstep[x] for x in (bu, bb, cs, ans_r))
            _req(s_bu < s_c and s_bb < s_c and s_c < s_a, f"Woodbury {tag!r} violates step order")
            wd, eye_h = f"w_{tag}", f"hEye_{eye.name}"
            wf = ", ".join(
                [
                    sref(eye.slots[0]),
                    *map(fref, (l_r, r_r, rhs_r, bu, bb, core_r, proj_r, cs, ans_r)),
                    f"{s_bu}, {s_bb}, {s_c}, {s_a}",
                ]
            )
            defs.append(f"def {wd} : WoodburyRule startScope finished {n} {r} {m} := ⟨{wf}⟩")
            eyes.setdefault(eye_h, f"toMat (σ {sref(eye.slots[0])}) = (1 : Mat {r} {r} ℝ)")
            (lu, pu), (lb, pb), (lc, pc) = (
                emit_s(x, cone, j_e) for x in (d.base_u, d.base_b, d.core)
            )
            pid, thm = f"hSol_{tag}", ("woodbury_solves_all" if d.all_cols else "woodbury_solves")
            ln = [*lu, *lb, *lc, hv_m(pid, thm, wd, f"{eye_h} {pu} {pb} {pc}")]
            if d.neg_left_from is not None:
                mark(d.neg_left_from)
                src, sh = fref(d.neg_left_from), f"rect {n} {r}"
                eq = f"toMat (program.run σ {wd}.left) = -toMat (program.run σ (s := {sh}) {src})"
                ex = f".scale (-1) (program.expand (s := {sh}) {src})"
                sp = "toMat, Expr.eval, Rat.cast_neg, Rat.cast_one, neg_one_smul"
                ln.extend(eq_lem(f"{pid}_neg", sh, f"{wd}.left", ex, eq, [(sh, src)], sp))
                ln.append(f"  rw [{pid}_neg, Matrix.neg_mul, ← sub_eq_add_neg] at {pid}")
            return ln, pid
        if isinstance(d, SchurHint):
            tag, sd = utag(d.tag), f"sc_{d.tag}"
            sp_s, st_s, hs, hst = split_stack(d.split_id, d.stack_id, tag, sd)
            sp_v, st_v = get(vmap, d.split_id, "split"), get(vmap, d.stack_id, "stack")
            p, q, m = sp_v.shapes[0][0], sp_v.shapes[1][0], sp_v.shapes[0][1]
            b_r, c_r, d_r, srhs_r, back_r, piv_r = d.regs
            kr, wr, or_ = info(d.coupling)[0], info(d.forward)[0], info(d.schur)[0]
            mark(*d.regs)
            s1, s2, s3 = rstep[wr], rstep[or_], rstep[back_r]
            _req(sp_v.step < s1 < s2 < s3 < st_v.step, f"Schur {tag!r} violates step ordering")
            sa_r, sb_r = map(fref, (b_r, c_r, d_r)), map(fref, (kr, wr, srhs_r, or_, back_r, piv_r))
            sf = ", ".join([*sa_r, sp_s, *sb_r, st_s, fref(st_v.slots[0]), f"{s1}, {s2}, {s3}"])
            defs.append(f"def {sd} : SchurRule startScope finished {p} {q} {m} := ⟨{sf}⟩")
            (lk, pk), (lw, pw), (ls, ps) = (
                emit_s(x, cone, j_e) for x in (d.coupling, d.forward, d.schur)
            )
            ln = [*lk, *lw, *ls]
            if d.schur_reg is not None and d.a_reg is not None:
                mark(d.schur_reg, d.a_reg)
                ra, sr, sh = fref(d.a_reg), fref(d.schur_reg), f"rect {p} {p}"
                pa = f"toMat (program.run σ (s := {sh}) {ra})"
                pbc = f"toMat (program.run σ {sd}.b) * toMat (program.run σ {sd}.coupling)"
                eb = f"(.mul (program.expand {sd}.b) (program.expand {sd}.coupling))"
                ex = f".add (program.expand (s := {sh}) {ra}) (.scale (-1) {eb})"
                eq = f"toMat (program.run σ (s := {sh}) {sr}) = {pa} - {pbc}"
                evs = [(sh, ra), (f"rect {p} {q}", f"{sd}.b"), (f"rect {q} {p}", f"{sd}.coupling")]
                sp2 = "toMat, Expr.eval, Rat.cast_neg, Rat.cast_one, neg_one_smul, ← sub_eq_add_neg"
                ck, tl = ("SolvesAll", "") if d.all_cols else ("Solves", " _")
                ln.extend(eq_lem(f"hSEq_{tag}", sh, sr, ex, eq, evs, sp2))
                c_s = f"  change {ck} (toMat (program.run σ (s := {sh}) {sr})) _ _{tl} at {ps}"
                ln.append(f"{c_s}\n  rw [hSEq_{tag}] at {ps}")
            pid, thm = f"hSol_{tag}", ("schur_solves_all" if d.all_cols else "schur_solves")
            bd = "back_direct (M := machine) holds (by decide +kernel)"
            bk = f"(fun c => {bd} c)" if d.all_cols else f"({bd} {j_e})"
            return [*ln, hv_m(pid, thm, sd, f"{hs} {hst} {pk} {pw} {ps} {bk}")], pid
        tag, bd = utag(d.tag), f"bd_{d.tag}"
        sp_s, st_s, hs, hst = split_stack(d.split_id, d.stack_id, tag, bd)
        sp_v, st_v = get(vmap, d.split_id, "split"), get(vmap, d.stack_id, "stack")
        u_r, l_r = info(d.upper)[0], info(d.lower)[0]
        su, sl = rstep[u_r], rstep[l_r]
        _req(sp_v.step < su < st_v.step and sp_v.step < sl < st_v.step, f"BlockDiag {tag!r} order")
        dims = f"{sp_v.shapes[0][0]} {sp_v.shapes[1][0]} {sp_v.shapes[0][1]}"
        bf = f"{sp_s}, {fref(u_r)}, {fref(l_r)}, {st_s}, {fref(st_v.slots[0])}, {su}, {sl}"
        defs.append(f"def {bd} : BlockDiagRule startScope finished {dims} := ⟨{bf}⟩")
        (lu, pu), (ll, pl) = emit_s(d.upper, cone, j_e), emit_s(d.lower, cone, j_e)
        pid = f"hSol_{tag}"
        return [*lu, *ll, hv_m(pid, "block_diag_solves", bd, f"{hs} {hst} {pu} {pl}")], pid

    proofs: list[str] = []
    concls: list[str] = []
    kron_ids: dict[int, tuple[str, str]] = {}
    for i, (bundle, pt) in enumerate(zip(outputs, trace.ports, strict=True)):
        _req(bundle.port_name == pt.name, f"Bundle {i} port {bundle.port_name!r} != {pt.name!r}")
        d_reg, cset, odefs = info(bundle.derivation)
        _req(pt.value_reg == d_reg, f"Port {pt.name!r} value {pt.value_reg!r} != {d_reg!r}")
        _req(pt.tested_reg == pt.value_reg, f"Port {pt.name!r} tested {pt.tested_reg!r} != value")
        cone, full = tuple(sorted(cset)), cset | {pt.finite_site}
        _req(set(pt.prior) == cset, f"Port {pt.name!r} prior {pt.prior} != cone {cone}")
        for lb, act in (("guard", pt.guard), ("status", pt.status), ("mask", pt.mask)):
            _req(set(act) == full, f"Port {pt.name!r} {lb} {act} != {sorted(full)}")
        sh = shape_type(shapes[pt.value_reg])
        st_l = ", ".join(_sites(x) for x in (pt.prior, pt.guard, pt.status, pt.mask))
        pn, cn = f"port_{i}", f"cone_{i}"
        p_f = f"{fref(pt.value_reg)}, {fref(pt.tested_reg)}, ⟨{st_l}, ⟨{pt.finite_site}⟩⟩"
        defs.append(f"def {pn} : OutputPort finished {sh} := ⟨{p_f}⟩")
        defs.append(f"def {cn} : List Site := {_sites(cone)}")
        goal = bundle.goal
        rw_in = ", ".join(f"hIn{idx}" for idx in sorted(goal_slots(goal)))
        unfold = ", ".join(["toMat", *odefs])
        val_e, ok_g = f"toMat (program.run σ {pn}.value)", f"coneCode {pn}.gate.status obs = 0"
        if isinstance(bundle.derivation, KronActionHint):
            _req(isinstance(goal, ActionGoal), "KronActionHint requires ActionGoal")
            assert isinstance(goal, ActionGoal)
            d_k = bundle.derivation
            tag = utag(d_k.tag)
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
            ks = f"{fref(c3.slots[0])}, {c1.step}, {c2.step}, {c3.step}"
            kf = f"{fref(l_r)}, {fref(r_r)}, {fref(op_r)}, {cs}, {ks}"
            defs.append(f"def {kd} : KronRule startScope finished {m} {n} {p} {q} {r} := ⟨{kf}⟩")
            hs_k = (f"hStart_{tag}", f"hTurn_{tag}", f"hFlat_{tag}")
            for h, fl in zip(hs_k, ("start", "turn", "flat"), strict=True):
                casts.append((h, f"{kd}.{fl}.Holds machine σ"))
            kron_ids[i] = (kid, kd)
            hk_a = f"kron_action_holds (M := machine) holds {_chk(f'{kd}.check machine')}"
            proofs.append(f"  have {kid} := {hk_a} {hs_k[0]} {hs_k[1]} {hs_k[2]}")
            op_m = render_op_matrix(goal.operator)
            rhs_e = _in_mat(goal.in_rows, goal.cols, goal.operand_slot)
            concl = f"{pn}.Agrees {cn} obs ∧ ({ok_g} → {val_e} = ({op_m} * {rhs_e}))"
            b1 = f"    have hk := {kid}; simp only [{unfold}, {rw_in}] at hk"
            body, ok_v = [f"{b1}; dsimp only [toMat, {pn}]; exact hk"], "_"
        else:
            s_lines, pid = emit_s(bundle.derivation, cn, "j")
            target_m = render_op_matrix(goal.operator)
            if isinstance(goal, SolveGoal):
                rhs_m, sh_lines = f"({_in_mat(goal.rows, goal.cols, goal.rhs_slot)})", []
            else:
                assert isinstance(goal, SharedSolveGoal)
                ra = goal.rhs_action
                ra_m = render_op_matrix(ra.operator)
                rhs_m = f"({ra_m} * {_in_mat(ra.in_rows, ra.cols, ra.operand_slot)})"
                sk = next(iter(kron_ids.values()), None)
                _req(sk is not None, "SharedSolveGoal requires an earlier KronActionHint output")
                assert sk is not None
                sh1 = f"    have hSh_{i} := {sk[0]}; simp only [toMat, {sk[1]}] at hSh_{i}"
                sh_lines = [f"{sh1}; rw [hSh_{i}] at {pid}"]
            eq_s = f"{target_m} * col ({val_e}) j = col {rhs_m} j"
            concl = f"{pn}.Agrees {cn} obs ∧ ({ok_g} → {eq_s})"
            t1 = f"    rw [Solves] at {pid}; simp only [{unfold}] at {pid}"
            t2 = f"    simp only [{rw_in}] at {pid}; dsimp only [toMat, {pn}]; exact {pid}"
            h_c = f"    have hCone := (hPort_{i}.2 hOk).2.1"
            ind = [f"  {ln}" for x in s_lines for ln in x.splitlines()]
            body, ok_v = [h_c, *ind, t1, *sh_lines, t2], "hOk"
        h_p = f"  have hPort_{i} := success_cone holds {_chk(f'{pn}.check {cn}')} obs"
        o_l = f"{h_p}\n  have hOut_{i} : {concl} := by\n    refine ⟨hPort_{i}.1, fun {ok_v} => ?_⟩"
        proofs.append("\n".join([o_l, *body]))
        concls.append(f"({concl})")

    all_n = (
        {x.name for x in trace.kernels}
        | {x.name for x in trace.views}
        | {x.name for x in trace.steps}
    )
    leftover = sorted(all_n - used)
    _req(not leftover, f"Unused/leftover trace entries not certified: {leftover}")
    all_s = tuple(
        [s for k in trace.kernels for s in k.sites] + [p.finite_site for p in trace.ports]
    )
    col_dims = {
        b.goal.cols if isinstance(b.goal, SolveGoal) else b.goal.rhs_action.cols
        for b in outputs
        if isinstance(b.goal, (SolveGoal, SharedSolveGoal))
    }
    _req(len(col_dims) <= 1, "Solve outputs in one certificate must share column width")
    col_dim = next(iter(col_dims), None)
    params = ["(σ : Env (Val ℝ) startScope)", "(obs : Site → ℕ)"]
    if col_dim is not None:
        params.append(f"(j : Fin {col_dim})")
    params.extend(f"({k} : {v})" for k, v in (*wits.items(), *eyes.items(), *casts, *kerns))
    in_lines = [
        f"  have hIn{i} : program.run σ (s := {shape_type(shapes[f'in{i}'])}) {fref(f'in{i}')} = "
        f"rho σ (s := {shape_type(shapes[f'in{i}'])}) (reg inputs {i}) := rfl"
        for i in sorted(set().union(*(goal_slots(b.goal) for b in outputs)))
    ]
    concl_t = " ∧\n    ".join(["allSites.Nodup", *concls])
    ftup = ", ".join(["(by decide +kernel)", *(f"hOut_{i}" for i in range(len(outputs)))])
    rho_s = "(σ : Env (Val ℝ) startScope) {s : Shape} (r : Ref inputs s)"
    rho_d = f"noncomputable def rho {rho_s} : Val ℝ s := σ (skip extraScope r)"
    h_body = "\n".join([*in_lines, *proofs, f"  exact ⟨{ftup}⟩"])
    thm = (
        f"{rho_d}\n\ntheorem certified\n    " + "\n    ".join(params) + f" :\n    {concl_t} := by\n"
        "  have holds : Program.Holds program σ (program.run σ) :=\n"
        f"    (Relational.Program.holds_iff program σ (program.run σ)).mpr rfl\n{h_body}"
    )
    ax_s = ", ".join(f"``{ax}" for ax in _ALLOWED_AXIOMS)
    audit = (
        "open Lean\nrun_cmd do\n  for decl in #[``certified] do\n"
        '    unless (← getEnv).find? decl matches some (.thmInfo _) do throwError "bad {decl}"\n'
        f"    for ax in ← collectAxioms decl do\n      unless #[{ax_s}].contains ax do\n"
        '        throwError "unexpected dependency {ax}"\n'
        'run_cmd IO.println s!"certified with Lean {Lean.versionString}"'
    )
    top = [header, "open Structax.IR.KroneckerPencil (Machine Cast View skip)", prog_src]
    mid = ["def machine : Machine startScope finished := ⟨program⟩", *defs]
    tail = [f"def allSites : List Site := {_sites(all_s)}", thm, audit]
    return "\n\n".join([*top, *mid, *tail]) + "\n"


class VerificationResult(NamedTuple):
    ok: bool
    returncode: int
    stdout: str
    stderr: str


def verify_certificate(
    source: str, lean_root: str | Path, *, timeout: float = 240.0
) -> VerificationResult:
    """Compile and axiom-audit `source` with `lake env lean -DwarningAsError=true`."""
    with TemporaryDirectory() as directory:
        path = Path(directory) / "PrototypeCert.lean"
        path.write_text(source, encoding="utf-8")
        cmd = ["lake", "env", "lean", "-DwarningAsError=true", str(path)]
        res = subprocess.run(
            cmd, cwd=Path(lean_root).resolve(), text=True, capture_output=True, timeout=timeout
        )
    ok = (
        res.returncode == 0
        and not res.stderr
        and all(s in res.stdout for s in ("ready with Lean", "certified with Lean"))
    )
    return VerificationResult(ok, res.returncode, res.stdout, res.stderr)
