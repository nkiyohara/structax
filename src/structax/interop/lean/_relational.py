"""Compositional relational-SSA verification prototype (Issue #143)."""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, NamedTuple, TypeVar, Union

import numpy as np

from ...errors import Unsupported
from ...ir import Instruction, Output, Value
from ...ir import Program as IRProgram
from ...ir.layout import InputSlot
from ...kernels.cost import Poly
from ._block import _factor_tests
from ._kernel import Factors, Graph, _size, _sizes, _static, require, row_slice, row_stack
from ._kronecker import _ROW, _casts, _moved
from ._kronecker import _leaves as _scalar_leaves
from ._registers import Registers, ir_header, real_weight, shape_type
from ._solve_gates import ResultGates, _starts_ok, divisor_test, result_gates
from ._tensor import _shape as _ir_shape

_T = TypeVar("_T")
_ALLOWED_AXIOMS = ("propext", "Classical.choice", "Quot.sound")
_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_WEIGHT_RE = re.compile(r"^\(?(-?[0-9]+)(?:\s*/\s*([1-9][0-9]*))?\)?$")
_VIEW_RE = re.compile(r"^(?:\.reshape|\.swap\s+[1-9][0-9]*\s+[1-9][0-9]*\s+[1-9][0-9]*)$")
_LEAN_KW = frozenset(
    "abbrev admit axiom by def do else end false fun if import in inductive lemma let match "
    "namespace native_decide open sorry structure then theorem true where with".split()
)
_REAL_DTYPES = (np.dtype("float32"), np.dtype("float64"))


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


def _pos_shape(v: Value) -> tuple[int, ...]:
    sh = _ir_shape(v)
    _req(bool(sh) and all(c > 0 for c in sh), f"Expected positive shape, got {sh}")
    return sh


InputMatrix = NamedTuple("InputMatrix", [("slot", int), ("rows", int), ("cols", int)])
InputDiag = NamedTuple("InputDiag", [("slot", int), ("size", int)])
KronOp = NamedTuple("KronOp", [("left", InputMatrix), ("right", InputMatrix)])
UpdateOp = NamedTuple(
    "UpdateOp", [("base", "OpNode"), ("left", InputMatrix), ("right", InputMatrix)]
)
BlockOp = NamedTuple(
    "BlockOp", [("a", "OpNode"), ("b", InputMatrix), ("c", InputMatrix), ("d", "OpNode")]
)
BlockDiagOp = NamedTuple("BlockDiagOp", [("a", "OpNode"), ("d", "OpNode")])
OpNode = Union[InputMatrix, InputDiag, UpdateOp, BlockOp, BlockDiagOp, KronOp]
SolveGoal = NamedTuple(
    "SolveGoal", [("operator", OpNode), ("rhs_slot", int), ("rows", int), ("cols", int)]
)
ActionGoal = NamedTuple(
    "ActionGoal",
    [
        ("operator", KronOp),
        ("operand_slot", int),
        ("in_rows", int),
        ("out_rows", int),
        ("cols", int),
    ],
)
SharedSolveGoal = NamedTuple("SharedSolveGoal", [("operator", OpNode), ("rhs_action", ActionGoal)])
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
    substeps: tuple[int, ...] = ()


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
    guard_step: int | None = None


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
    extra_sites: tuple[int, ...] = ()


def validate_trace(trace: SSATrace) -> tuple[dict[str, tuple[int, ...]], dict[str, int]]:
    """Validate kernel/view/step tables, distinct sites/witnesses, guards, and causal order."""
    _req(bool(trace.input_slots) and bool(trace.ports), "Trace needs input slots and output ports")
    shapes, rstep, rsites = dict[str, tuple[int, ...]](), dict[str, int](), dict[str, set[int]]()
    for i, sl in enumerate(trace.input_slots):
        _req(sl.index == i, f"Input slots must be 0..n-1, got {sl.index} at {i}")
        shape_type(sl.shape)
        shapes[f"in{i}"], rstep[f"in{i}"], rsites[f"in{i}"] = sl.shape, -1, set()
    seen_s, fmap = dict[int, str](), dict[str, KernelEntry]()
    wits, seen_p = set[str](), set[str]()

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
            _req(k.name not in fmap and k.witness not in wits, f"Duplicate witness {k.witness!r}")
            wits.add(k.witness)
            fmap[k.name] = k
        for s in k.sites:
            claim(s, f"{k.kind} {k.name}")
    for es in trace.extra_sites:
        claim(es, "extra check")
    for pt in trace.ports:
        _ident(pt.name, "output port")
        _req(pt.name not in seen_p, f"Duplicate output port {pt.name!r}")
        seen_p.add(pt.name)
        claim(pt.finite_site, f"port {pt.name}")

    seen_st, def_s = set[int](), set(trace.extra_sites)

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
                _req(it.ref_id in fmap and len(it.substeps) == 2, f"Solve {it.name!r} bad ref")
                fk, (ps, ls) = fmap[it.ref_id], it.substeps
                ok_s = fk.step < ps < ls < sn and fk.shape[0] == it.shape[0] and sh == it.shape
                _req(ok_s, f"Solve {it.name!r} bad order/shape")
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
            _req(it.guard_step is None or sn < it.guard_step, f"Step {it.name!r} bad guard_step")
            end_s = it.guard_step if it.guard_step is not None else sn
            def_r(
                it.name, it.shape, end_s, set().union(*(rd(o, sn, it.name)[1] for o in it.operands))
            )
    for pt in trace.ports:
        _req(pt.value_reg in shapes and pt.tested_reg in shapes, f"Port {pt.name!r} undefined reg")
    return shapes, rstep


def _tested_val(graph: Graph, gates: ResultGates) -> Value:
    (test,) = graph.defs[gates.final].inputs
    _, finite, _ = graph.defs[test].inputs
    _, every = graph.defs[finite].inputs
    ins = graph.defs[every]
    (x,) = graph.defs[ins.inputs[0]].inputs if ins.op == "all" else ins.inputs
    return x


def _port_leaves(
    graph: Graph, v: Value, cols: tuple[int, ...], sids: dict[Value, int], fin: Value
) -> list[int]:
    if _starts_ok(graph, v, cols):
        return []
    ok_s = _ir_shape(v) in ((), cols) and v.dtype == np.dtype("int32")
    require(ok_s and v.per_column == (bool(v.shape) or v is fin), "status scope")
    if v in sids:
        return [sids[v]]
    ins = graph.defs.get(v)
    if not cols and ins is not None and ins.op == "max":
        (sc,) = graph.read(v, "max", 1)
        require(sc is fin, "a reduction of the final scalar test")
        return _port_leaves(graph, sc, cols, sids, fin)
    lhs, rhs = graph.read(v, "maximum", 2)
    require(bool(v.shape) == bool(lhs.shape or rhs.shape), "column-preserving joins")
    return _port_leaves(graph, lhs, cols, sids, fin) + _port_leaves(graph, rhs, cols, sids, fin)


def _anc(defs: dict[Value, Instruction], roots: list[Value]) -> set[Value]:
    seen, stk = set[Value](), list(roots)
    while stk:
        cur = stk.pop()
        if cur not in seen:
            seen.add(cur)
            if cur in defs:
                stk.extend(defs[cur].inputs)
    return seen


def encode_program(
    program: IRProgram, *, input_slots: tuple[InputSlot, ...] | None = None
) -> SSATrace:
    """Lower a real `structax.ir.Program` into `SSATrace` via shipped `Graph` matchers."""
    _req(bool(program.inputs) and bool(program.results), "Program needs inputs and results")
    _req(all(len(i.outputs) > 0 for i in program.body), "Leftover zero-output instruction")
    slots = input_slots or tuple(
        InputSlot(i, _pos_shape(v), v.dtype) for i, v in enumerate(program.inputs)
    )
    _req(len(slots) == len(program.inputs), "InputSlot count must match program.inputs")
    dt, i32 = slots[0].dtype, np.dtype("int32")
    _req(dt in _REAL_DTYPES and all(s.dtype == dt for s in slots), "Expected one real dtype")
    for i, (v, sl) in enumerate(zip(program.inputs, slots, strict=True)):
        _req(_pos_shape(v) == sl.shape and v.dtype == sl.dtype, f"Input {i} mismatch")
    graph, body = Graph(program), program.body
    ok_sl = all(
        not v.repeats and (v.source is None or i.op == "guard") for v, i in graph.defs.items()
    )
    require(ok_sl, "a straight-line program")
    step_of: dict[Value, int] = {v: -1 for v in program.inputs}
    for idx, ins in enumerate(body):
        for o in ins.outputs:
            step_of[o] = idx
    readers: Counter[Value] = Counter(x for i in body for x in i.inputs)
    for r in program.results:
        readers.update(r.leaves())

    prim_recs: list[tuple[Output, Value]] = []
    kept_recs: list[tuple[Output, Value]] = []
    for r in program.results:
        _req(isinstance(r, Output) and isinstance(r.value, Value), "Expected Value output")
        assert isinstance(r.value, Value)
        r_ins = graph.defs.get(r.value)
        if r_ins is not None and r_ins.op == "where":
            _req(not kept_recs, "Primary outputs must precede kept factor records")
            prim_recs.append((r, r.value))
        else:
            kept_recs.append((r, r.value))
    _req(bool(prim_recs), "Program must have at least one masked primary output")
    gates_l = [result_gates(graph, r, _pos_shape(rv), dt) for r, rv in prim_recs]
    diag_vals, res_sites, port_subjs = set[Value](), list[Value](), list[Value]()
    for (rec, _), gt in zip(prim_recs, gates_l, strict=True):
        subj = gt.subject
        if rec.diagnostics:
            dns = tuple(nm for nm, _ in rec.diagnostics)
            _req(dns == ("backward_error", "residual_norm", "rhs_norm"), "Bad solve diagnostics")
            be, d_outs = rec.diagnostics[0][1], tuple(v for _, v in rec.diagnostics)
            bem = graph.defs.get(be)
            ok_m = bem is not None and bem.op == "backward_error_metrics" and bem.outputs == d_outs
            _req(ok_m and bool(subj.guards), "Bad metrics or missing residual guard")
            assert bem is not None
            raw_s, rs = graph.unguard(subj), subj.guards[-1]
            (cmp_v,) = graph.read(rs, "check", 1, otherwise=2)
            _req(graph.read(cmp_v, "le", 2)[0] is be, "Residual check must test backward_error")
            res_sites.append(rs)
            d_anc = _anc(graph.defs, [*bem.inputs, *bem.outputs, cmp_v, rs])
            d_only = {v for v in d_anc - _anc(graph.defs, [raw_s]) if v in graph.defs}
            diag_vals.update(d_only)
            graph.used.update(d_only)
            subj = raw_s
        port_subjs.append(subj)

    casts = _casts(program, matched=frozenset(diag_vals))
    _req(casts.keys().isdisjoint(program.inputs), "Casts cannot alias inputs")
    cast_steps = _moved(casts)
    graph.used.update(cast_steps)
    sids: dict[Value, int] = {}

    def assign_site(v: Value) -> int:
        _req(v not in sids, "Duplicate status site binding")
        sids[v] = len(sids) + 1
        return sids[v]

    def _chk_r(x: Value, y: Value, sh: tuple[int, ...]) -> bool:
        return x.dtype == dt and y.dtype == dt and _pos_shape(x) == sh and _pos_shape(y) == sh

    lu_info: list[tuple[str, int, Value, Value, Value, Value, Value, Value]] = []
    gd_to_lu, by_op = dict[Value, int](), dict[str, list[Instruction]]()
    st_fwd = {"lower": True, "orientation": "plain", "unit": True}
    st_bk = {"lower": False, "orientation": "plain", "unit": False}
    for ins in body:
        by_op.setdefault(ins.op, []).append(ins)
    gds_by_in: dict[Value, list[Value]] = {}
    for gi in by_op.get("guard", ()):
        gds_by_in.setdefault(gi.inputs[0], []).append(gi.outputs[0])
    tris = by_op.get("solve_triangular", ())
    for fi, ins in enumerate(by_op.get("lu", ())):
        _req(not ins.static and len(ins.inputs) == 1 and len(ins.outputs) == 2, "Bad lu op")
        (core,), (pk, piv) = ins.inputs, ins.outputs
        sh = _pos_shape(core)
        _req(len(sh) == 2 and sh[0] == sh[1] and core.dtype == dt, "LU needs square real mat")
        maps = [i.outputs[0] for i in by_op.get("pivots_to_permutation", ()) if i.inputs == (piv,)]
        gds = gds_by_in.get(pk, [])
        _req(len(maps) == 1 and len(gds) == 1, "One row map and one guarded copy per LU")
        rows, gd = maps[0], gds[0]
        ok_w = graph.read(rows, "pivots_to_permutation", 1) == (piv,) and graph.unguard(gd) is pk
        _req(ok_w and readers[pk] == 2 and readers[piv] == 1, "Bad LU wiring or leak")
        ok_p = (
            piv.dtype == i32
            and rows.dtype == i32
            and _pos_shape(piv) == _pos_shape(rows) == (sh[0],)
        )
        _req(_chk_r(pk, gd, sh) and ok_p and bool(gd.guards), "LU factor shape/dtype or guard bad")
        fs, skip_g = gd.guards[-1], set(gd.guards) | set(core.guards) | set(res_sites)
        fws = [i.outputs[0] for i in tris if i.inputs[:1] == (gd,) and _static(i, st_fwd)]
        bks = [i.outputs[0] for y in fws for i in tris if i.inputs == (gd, y)]
        bg = [s for b in bks for g in gds_by_in.get(b, ()) for s in g.guards]
        cp = [s for s in dict.fromkeys(bg) if s not in skip_g]
        _req(bool(cp), f"LU factor f{fi} missing pivot check site")
        ps_v = cp[0]
        _factor_tests(graph, Factors(core, pk, pk, gd, gd, rows, None), fs, ps_v)
        graph.used.update(ins.outputs)
        assign_site(fs)
        assign_site(ps_v)
        gd_to_lu[gd] = len(lu_info)
        lu_info.append((f"f{fi}", step_of[pk], core, pk, rows, gd, fs, ps_v))

    solve_out: dict[Value, tuple[int, Value, int, int]] = {}
    diag_row: dict[Value, tuple[str, Value, Value, int]] = {}
    div_out: dict[Value, tuple[str, Value, int, int]] = {}
    raw_sl: dict[Value, list[tuple[int, int, int, Value]]] = {}
    for idx, ins in enumerate(body):
        ov = ins.outputs[0]
        if ov in diag_vals:
            continue
        if ins.op == "solve_triangular" and dict(ins.static).get("lower"):
            gd, perm = graph.read(ov, "solve_triangular", 2, **st_fwd)
            _req(gd in gd_to_lu, "solve_triangular must read guarded LU factor")
            li = gd_to_lu[gd]
            f_rows, f_fs, f_ps = lu_info[li][4], lu_info[li][6], lu_info[li][7]
            rhs, r_in = graph.read(perm, "gather", 2)
            _req(r_in is f_rows, "gather must read pivots_to_permutation of the same LU")
            bks = [i.outputs[0] for i in tris if i.inputs == (gd, ov)]
            _req(len(bks) == 1, "Expected one upper solve_triangular per lower solve")
            raw = bks[0]
            _req(graph.read(raw, "solve_triangular", 2, **st_bk) == (gd, ov), "Bad upper solve")
            sol = graph.guarded_result(raw)
            ok_u = readers[perm] == 1 and readers[ov] == 1 and readers[raw] == 1
            _req(ok_u and {f_fs, f_ps} <= set(sol.guards), "Bad LU solve reuse or guard")
            rsh = _pos_shape(rhs)
            ok_sh = len(rsh) == 2 and all(
                v.dtype == dt and _pos_shape(v) == rsh for v in (perm, ov, raw)
            )
            _req(ok_sh, "Bad LU solve shape or dtype")
            solve_out[sol] = (li, rhs, step_of[f_rows], step_of[ov])
        elif ins.op == "div":
            rhs, row = graph.read(ov, "div", 2)
            (prot,) = graph.read(row, "getitem", 1, index=_ROW)
            gd = graph.guarded_result(ov)
            _req(bool(gd.guards), "Diagonal division missing divisor guard")
            if row not in diag_row:
                pi = graph.defs.get(prot)
                _req(pi is not None and pi.op == "where", "Expected protected divisor")
                assert pi is not None
                dv = pi.inputs[1]
                skip_d = set(rhs.guards) | set(dv.guards) | set(res_sites)
                cands = [s for s in gd.guards if s not in skip_d]
                _req(bool(cands), "Diagonal division missing divisor guard")
                ds = cands[-1]
                divisor_test(graph, dv, prot, ds)
                assign_site(ds)
                diag_row[row] = (f"dinv{len(diag_row)}", dv, ds, step_of[row])
            dn, _, ds, _ = diag_row[row]
            rsh = _pos_shape(rhs)
            ok_d = ds in gd.guards and rhs.dtype == dt and ov.dtype == dt and len(rsh) == 2
            _req(ok_d and _pos_shape(row) == (rsh[0], 1), "Bad div shape or guard")
            div_out[gd] = (dn, rhs, step_of[ov], step_of[gd])
        elif ins.op == "getitem" and ov not in graph.used and dict(ins.static).get("index") != _ROW:
            src = ins.inputs[0]
            raw_sl.setdefault(src, []).append((*row_slice(graph, ov, src), idx, ov))

    split_at: dict[int, tuple[Value, tuple[int, int, int, Value], tuple[int, int, int, Value]]] = {}
    for src, bkt in raw_sl.items():
        _req(len(bkt) == 2, f"Expected paired row slices, got {len(bkt)}")
        (a0, e0, i0, _), (a1, e1, i1, _) = bkt[0], bkt[1]
        n0 = _pos_shape(src)[0]
        ok_p = (a0 == 0 and e0 == a1 and e1 == n0) or (a1 == 0 and e1 == a0 and e0 == n0)
        _req(ok_p, "Bad row partition")
        split_at[min(i0, i1)] = (src, bkt[0], bkt[1])

    extra_sids = tuple(assign_site(rs) for rs in res_sites)
    for gt in gates_l:
        assign_site(gt.final)
    known_s = frozenset(sids)
    kept_ok: dict[Value, frozenset[Value]] = {}
    for _, _, core, _, rows, gd, fs, _ in lu_info:
        up = frozenset(s for s in core.guards if s in sids)
        kept_ok[rows], kept_ok[gd] = up, up | {fs}
        if core not in program.inputs:
            kept_ok[core] = up
    for kr, kv in kept_recs:
        _req(not kr.diagnostics and kv in kept_ok, "Unexpected kept result")
        _req(_scalar_leaves(graph, kr.status, known_s) == kept_ok[kv], "Kept status mismatch")

    vreg: dict[Value, str] = {v: f"in{i}" for i, v in enumerate(program.inputs)}
    zvals, cnt = set[Value](), dict[str, int]()
    kernels, views, steps = list[KernelEntry](), list[ViewEntry](), list[ArithStep]()

    def fresh(p: str) -> str:
        cnt[p] = cnt.get(p, 0) + 1
        return f"{p}{cnt[p] - 1}"

    def reg(v: Value) -> str:
        _req(v in vreg, "Instruction reads unencoded register")
        return vreg[v]

    def gtuple(gs: tuple[Value, ...]) -> tuple[int, ...]:
        _req(all(g in sids for g in gs), "Guard references unverified site")
        return tuple(sorted({sids[g] for g in gs}))

    lu_by_pk = {x[3]: x for x in lu_info}
    umap: dict[str, Literal["scale", "conj", "trans"]] = {
        "neg": "scale",
        "conj": "conj",
        "transpose": "trans",
    }
    for idx, ins in enumerate(body):
        if all(o in diag_vals for o in ins.outputs):
            continue
        out, op = ins.outputs[0], ins.op
        if out in casts:
            cs, nm = casts[out], fresh("cast")
            ve = ViewEntry(nm, "cast", idx, (reg(cs.source),), (nm,), (_pos_shape(out),), cs.view)
            views.append(ve)
            vreg[out] = nm
        elif out in cast_steps or out in graph.used:
            if idx in split_at:
                src, (a0, e0, _, v0), (a1, e1, _, v1) = split_at[idx]
                cw, sp = _pos_shape(src)[1], fresh("split")
                slt, sht = (f"{sp}_u", f"{sp}_l"), ((e0 - a0, cw), (e1 - a1, cw))
                views.append(ViewEntry(sp, "split", idx, (reg(src),), slt, sht, f"{a0},{a1}"))
                vreg[v0], vreg[v1] = slt
            elif out in lu_by_pk:
                fn, fst, core, _, _, _, fs, psv = lu_by_pk[out]
                wi = sum(1 for k in kernels if k.kind == "factor")
                f_s, f_g, f_sh = (sids[fs], sids[psv]), gtuple(core.guards), _pos_shape(core)
                ke = KernelEntry(fn, "factor", fst, (reg(core),), f_s, f_g, f_sh, "", f"wF{wi}")
                kernels.append(ke)
            elif out in diag_row:
                dn, dv, ds, dstep = diag_row[out]
                sz, dg = _pos_shape(dv)[0], tuple(sorted({*gtuple(dv.guards), sids[ds]}))
                ke = KernelEntry(dn, "diag_inv", dstep, (reg(dv),), (sids[ds],), dg, (sz, sz))
                kernels.append(ke)
                vreg[out] = dn
            elif out in solve_out:
                li, rhs, ps, ls = solve_out[out]
                nm, sg, ssh = fresh("sol"), gtuple(out.guards), _pos_shape(out)
                fid = lu_info[li][0]
                ke = KernelEntry(nm, "solve", idx, (reg(rhs),), (), sg, ssh, fid, "", (ps, ls))
                kernels.append(ke)
                vreg[out] = nm
            elif out in div_out:
                dn, rhs, ms, gsi = div_out[out]
                nm = fresh("s")
                steps.append(ArithStep(nm, ms, "mul", (dn, reg(rhs)), _pos_shape(out), None, gsi))
                vreg[out] = nm
        elif op == "eye":
            nr = dict(ins.static).get("n")
            graph.read(out, "eye", 0, dtype=dt, n=nr)
            ns, nm = _size(nr), fresh("eye")
            views.append(ViewEntry(nm, "eye", idx, (), (nm,), ((ns, ns),)))
            vreg[out] = nm
        elif op == "zeros" and out.dtype == dt:
            sr = dict(ins.static).get("shape")
            graph.read(out, "zeros", 0, dtype=dt, shape=sr)
            _req(_sizes(sr) == _pos_shape(out), "zeros shape mismatch")
            zvals.add(out)
        elif op == "concatenate":
            u, lo = row_stack(graph, out)
            nm = fresh("stack")
            views.append(ViewEntry(nm, "stack", idx, (reg(u), reg(lo)), (nm,), (_pos_shape(out),)))
            vreg[out] = nm
        elif op in ("matmul", "add"):
            a, b = graph.read(out, op, 2)
            if op == "add" and (b in zvals or a in zvals):
                vreg[out] = reg(a if b in zvals else b)
            else:
                ak: Literal["mul", "add"] = "mul" if op == "matmul" else "add"
                nm = fresh("s")
                steps.append(ArithStep(nm, idx, ak, (reg(a), reg(b)), _pos_shape(out)))
                vreg[out] = nm
        elif op == "mul":
            a, b = graph.read(out, "mul", 2)
            cv, xv = (a, b) if (not a.shape and a in graph.defs) else (b, a)
            _req(cv.dtype == dt, "Scalar multiplier dtype mismatch")
            nm, w = fresh("s"), real_weight(graph.literal(cv, cv.dtype), dt)
            steps.append(ArithStep(nm, idx, "scale", (reg(xv),), _pos_shape(out), w))
            vreg[out] = nm
        elif op in umap:
            (a,) = graph.read(out, op, 1)
            _req(op != "transpose" or len(_pos_shape(a)) == 2, "Only 2D transpose supported")
            nm, uw = fresh("s"), ("(-1)" if op == "neg" else None)
            steps.append(ArithStep(nm, idx, umap[op], (reg(a),), _pos_shape(out), uw))
            vreg[out] = nm
        elif op == "guard":
            raw = graph.unguard(out)
            _req(raw in vreg, "Guard wraps unencoded register")
            vreg[out] = vreg[raw]
        elif op not in ("constant", "zeros", "maximum", "max"):
            raise Unsupported(f"Unsupported IR instruction {op!r} at step {idx}")

    ports: list[PortSpec] = []
    for i, (gt, subj) in enumerate(zip(gates_l, port_subjs, strict=True)):
        cols, fin = _ir_shape(gt.reported), gt.final
        p_t = tuple(
            tuple(sorted({s for v in vs for s in _port_leaves(graph, v, cols, sids, fin)}))
            for vs in ((gt.prior,), gt.guarded.guards, (gt.reported,), (gt.mask,))
        )
        tv = _tested_val(graph, gt)
        tv = subj if (tv is gt.subject and subj is not gt.subject) else tv
        ports.append(PortSpec(f"out{i}", reg(subj), reg(tv), sids[fin], *p_t))

    graph.close()
    kernels.sort(key=lambda k: k.step)
    trace = SSATrace(slots, tuple(kernels), tuple(views), tuple(steps), tuple(ports), extra_sids)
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
    regs: tuple[str, str, str, str, str, str]
    base_u: SolveHint
    base_b: SolveHint
    core: SolveHint
    all_cols: bool = False
    neg_left_from: str | None = None


class SchurHint(NamedTuple):
    tag: str
    split_id: str
    stack_id: str
    regs: tuple[str, str, str, str, str, str]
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


KronActionHint = NamedTuple(
    "KronActionHint",
    [("tag", str), ("regs", tuple[str, str, str]), ("casts", tuple[str, str, str])],
)
SolveHint = Union[FactorHint, DiagHint, WoodburyHint, SchurHint, BlockDiagHint]
OutputHint = Union[SolveHint, KronActionHint]
OutputBundle = NamedTuple(
    "OutputBundle", [("goal", Goal), ("port_name", str), ("derivation", OutputHint)]
)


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
    s1 = "def startScope : List Shape := extraScope ++ inputs\n"
    prog_src = s0 + s1 + regs.region("program", "finished", typed=True)
    used, tags, defs = set[str](), set[str](), list[str]()
    wits, eyes = dict[str, str](), dict[str, str]()
    fac_defs, diag_owner = dict[str, str](), dict[str, str]()
    casts, kerns = list[tuple[str, str]](), list[tuple[str, str]]()

    def _s(st: tuple[int, ...]) -> str:
        return "[" + ", ".join(f"⟨{s}⟩" for s in st) + "]"

    def _c(expr: str) -> str:
        return f"(by decide +kernel : {expr} = true)"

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

    def ensure_fac(fk: KernelEntry) -> str:
        if fk.name not in fac_defs:
            fd = f"fk_{fk.name}"
            a = f"{fref(fk.regs[0])}, {fk.step}, ⟨{fk.sites[0]}⟩, ⟨{fk.sites[1]}⟩"
            defs.append(f"def {fd} : FactorStep finished {fk.shape[0]} := ⟨{a}, {_s(fk.guard)}⟩")
            fac_defs[fk.name] = fd
        return fac_defs[fk.name]

    def info(d: OutputHint) -> tuple[str, set[int], list[str]]:
        if isinstance(d, FactorHint):
            sk = get(kmap, d.solve_id, "solve")
            fk = get(kmap, sk.ref_id, "factor")
            return sk.name, set(sk.guard) | set(fk.guard) | set(fk.sites), [f"fk_{fk.name}"]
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

    def split_stack(
        sp_id: str, st_id: str, tag: str, dn: str
    ) -> tuple[ViewEntry, ViewEntry, str, str, str, str]:
        sp, st = get(vmap, sp_id, "split"), get(vmap, st_id, "stack")
        used.update((sp.name, st.name))
        mark(*sp.regs, *st.regs)
        f0, f1 = (int(x) for x in sp.spec.split(",")) if "," in sp.spec else (0, sp.shapes[0][0])
        a = f"{fref(sp.regs[0])}, {sref(sp.slots[0])}, {sref(sp.slots[1])}, {f0}, {f1}"
        st_s = f"⟨{fref(st.regs[0])}, {fref(st.regs[1])}, {sref(st.slots[0])}, {st.step}⟩"
        hs, hst = f"hSplit_{tag}", f"hStack_{tag}"
        casts.append((hs, f"{dn}.rhsSplit.Holds σ (program.run σ)"))
        casts.append((hst, f"{dn}.outStack.Holds σ (program.run σ)"))
        return sp, st, f"⟨{a}, {sp.step}⟩", st_s, hs, hst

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
        return f"  have {pid} := {thm} (M := machine) holds {_c(f'{rule}.check machine')} {rest}"

    def emit_s(d: SolveHint, cone: str, j_e: str) -> tuple[list[str], str, str]:
        if isinstance(d, FactorHint):
            tag, sk = utag(d.tag), get(kmap, d.solve_id, "solve")
            fk = get(kmap, sk.ref_id, "factor")
            used.update((fk.name, sk.name))
            mark(fk.regs[0], sk.regs[0])
            fd, ud, (rows, cols) = ensure_fac(fk), f"u_{tag}", sk.shape
            ps_i, ls_i = sk.substeps
            u_f = f"{sref(sk.name)}, {fref(sk.regs[0])}, {ps_i}, {ls_i}, {sk.step}, {_s(sk.guard)}"
            defs.append(f"def {ud} : SolveStep startScope finished {rows} {cols} := ⟨{u_f}⟩")
            w = fk.witness
            wits.setdefault(w, f"Factorization {rows} ℝ")
            bd = f"{w}.Substitutes ⟨y, toMat (σ {ud}.slot)⟩ (toMat (program.run σ {ud}.rhs))"
            sub = f"∀ c, ∃ y, {bd} c" if d.all_cols else f"∃ y, {bd} {j_e}"
            g = f"(∀ s ∈ {fd}.sites, obs s = 0) → (∀ s ∈ {ud}.guard, obs s = 0)"
            kf_h = f"{g} → {w}.Factors (toMat (program.run σ {fd}.matrix)) ∧ {sub}"
            kerns.append((f"hKern_{tag}", kf_h))
            thm, pid = ("factors_solves_all" if d.all_cols else "factors_solves"), f"hSol_{tag}"
            sh = f"rect {rows} {cols}"
            eq = f"toMat (program.run σ (s := {sh}) {fref(sk.name)}) = toMat (σ {ud}.slot)"
            l1 = f"  have {pid} := {thm} {_c(f'{ud}.check {fd} {cone}')} hCone {w} hKern_{tag}"
            l2 = f"  have {pid}_slot : {eq} := rfl\n  rw [← {pid}_slot] at {pid}"
            return [l1, l2, *rhs_rw(pid, f"{ud}.rhs", sk.regs[0])], pid, f"{ud}.step"
        if isinstance(d, DiagHint):
            tag, dk = utag(d.tag), get(kmap, d.inv_id, "diag_inv")
            _req(d.mul_reg in amap, f"Unknown diag mul step {d.mul_reg!r}")
            step = amap[d.mul_reg]
            ok_d = (
                step.kind == "mul" and step.operands[0] == dk.name and step.guard_step is not None
            )
            _req(ok_d, "DiagHint mul_reg mismatch or missing divisor guard")
            assert step.guard_step is not None
            rhs_r, cols, sz = step.operands[1], step.shape[1], dk.shape[0]
            used.add(dk.name)
            mark(d.mul_reg, dk.regs[0])
            dd, own = f"d_{tag}", diag_owner.get(dk.name)
            se = f"{own}.divisorSite" if own else f"⟨{dk.sites[0]}⟩"
            diag_owner.setdefault(dk.name, dd)
            d_a = f"{fref(dk.regs[0])}, {sref(dk.name)}, {fref(rhs_r)}, {fref(d.mul_reg)}"
            d_b = f"{dk.step}, {step.step}, {step.guard_step}, {se}, {_s(dk.guard)}"
            defs.append(f"def {dd} : DiagStep startScope finished {sz} {cols} := ⟨{d_a}, {d_b}⟩")
            g = f"obs {dd}.divisorSite = 0 → (∀ s ∈ {dd}.guard, obs s = 0)"
            ex = f"∃ w : Reciprocal {sz} ℝ, toMat (σ {dd}.inverse) = w.matrix ∧"
            kerns.append(
                (f"hDiag_{tag}", f"{g} → {ex} w.Contracts fun i => program.run σ {dd}.divisor i 0")
            )
            pid, thm = f"hSol_{tag}", ("diag_solves_all" if d.all_cols else "diag_solves")
            tl, ck = ("" if d.all_cols else f" {j_e}"), _c(f"{dd}.check machine {cone}")
            l1 = f"  have {pid} := {thm} (M := machine) holds {ck} hCone hDiag_{tag}{tl}"
            return [l1, *rhs_rw(pid, f"{dd}.rhs", rhs_r)], pid, f"{dd}.guardStep"
        if isinstance(d, WoodburyHint):
            tag, eye = utag(d.tag), get(vmap, d.eye_id, "eye")
            used.add(eye.name)
            l_r, r_r, rhs_r, core_r, proj_r, ans_r = d.regs
            bu, bb, cs = info(d.base_u)[0], info(d.base_b)[0], info(d.core)[0]
            mark(*d.regs)
            n, r, m = *shapes[l_r], shapes[rhs_r][1]
            s_bu, s_bb, s_c, s_a = (rstep[x] for x in (bu, bb, cs, ans_r))
            _req(s_bu < s_c and s_bb < s_c and s_c < s_a, f"Woodbury {tag!r} violates step order")
            (lu, pu, su_e), (lb, pb, sb_e), (lc, pc, sc_e) = [
                emit_s(x, cone, j_e) for x in (d.base_u, d.base_b, d.core)
            ]
            wd, eye_h = f"w_{tag}", f"hEye_{eye.name}"
            w_regs = (l_r, r_r, rhs_r, bu, bb, core_r, proj_r, cs, ans_r)
            wf = ", ".join([sref(eye.slots[0]), *map(fref, w_regs), su_e, sb_e, sc_e, str(s_a)])
            defs.append(f"def {wd} : WoodburyRule startScope finished {n} {r} {m} := ⟨{wf}⟩")
            eyes.setdefault(eye_h, f"toMat (σ {sref(eye.slots[0])}) = (1 : Mat {r} {r} ℝ)")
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
            return ln, pid, f"{wd}.answerStep"
        if isinstance(d, SchurHint):
            tag, sd = utag(d.tag), f"sc_{d.tag}"
            (lk, pk, _), (lw, pw, sw_e), (l_sc, p_sc, ss_e) = [
                emit_s(x, cone, j_e) for x in (d.coupling, d.forward, d.schur)
            ]
            sp_v, st_v, sp_s, st_s, hs, hst = split_stack(d.split_id, d.stack_id, tag, sd)
            p, q, m = sp_v.shapes[0][0], sp_v.shapes[1][0], sp_v.shapes[0][1]
            b_r, c_r, d_r, srhs_r, back_r, piv_r = d.regs
            kr, w_r, or_ = info(d.coupling)[0], info(d.forward)[0], info(d.schur)[0]
            mark(*d.regs)
            s1, s2, s3 = rstep[w_r], rstep[or_], rstep[back_r]
            _req(sp_v.step < s1 < s2 < s3 < st_v.step, f"Schur {tag!r} violates step ordering")
            sa_r, sb_r = (
                map(fref, (b_r, c_r, d_r)),
                map(fref, (kr, w_r, srhs_r, or_, back_r, piv_r)),
            )
            sf = ", ".join([*sa_r, sp_s, *sb_r, st_s, fref(st_v.slots[0]), sw_e, ss_e, str(s3)])
            defs.append(f"def {sd} : SchurRule startScope finished {p} {q} {m} := ⟨{sf}⟩")
            ln = [*lk, *lw, *l_sc]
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
                c_s = f"  change {ck} (toMat (program.run σ (s := {sh}) {sr})) _ _{tl} at {p_sc}"
                ln.append(f"{c_s}\n  rw [hSEq_{tag}] at {p_sc}")
            pid, thm = f"hSol_{tag}", ("schur_solves_all" if d.all_cols else "schur_solves")
            bd = "back_direct (M := machine) holds (by decide +kernel)"
            bk = f"(fun c => {bd} c)" if d.all_cols else f"({bd} {j_e})"
            hv = hv_m(pid, thm, sd, f"{hs} {hst} {pk} {pw} {p_sc} {bk}")
            return [*ln, hv], pid, f"{sd}.outStack.step"
        tag, bd = utag(d.tag), f"bd_{d.tag}"
        (lu, pu, su_e), (ll, pl, sl_e) = emit_s(d.upper, cone, j_e), emit_s(d.lower, cone, j_e)
        sp_v, st_v, sp_s, st_s, hs, hst = split_stack(d.split_id, d.stack_id, tag, bd)
        u_r, l_r = info(d.upper)[0], info(d.lower)[0]
        su, sl = rstep[u_r], rstep[l_r]
        _req(sp_v.step < su < st_v.step and sp_v.step < sl < st_v.step, f"BlockDiag {tag!r} order")
        dims = f"{sp_v.shapes[0][0]} {sp_v.shapes[1][0]} {sp_v.shapes[0][1]}"
        bf = f"{sp_s}, {fref(u_r)}, {fref(l_r)}, {st_s}, {fref(st_v.slots[0])}, {su_e}, {sl_e}"
        defs.append(f"def {bd} : BlockDiagRule startScope finished {dims} := ⟨{bf}⟩")
        pid = f"hSol_{tag}"
        hv = hv_m(pid, "block_diag_solves", bd, f"{hs} {hst} {pu} {pl}")
        return [*lu, *ll, hv], pid, f"{bd}.outStack.step"

    proofs, concls, kron_ids = list[str](), list[str](), dict[int, tuple[str, str]]()
    for i, (bundle, pt) in enumerate(zip(outputs, trace.ports, strict=True)):
        _req(bundle.port_name == pt.name, f"Bundle {i} port {bundle.port_name!r} != {pt.name!r}")
        d_reg, cset, odefs = info(bundle.derivation)
        _req(pt.value_reg == d_reg, f"Port {pt.name!r} value {pt.value_reg!r} != {d_reg!r}")
        _req(pt.tested_reg == pt.value_reg, f"Port {pt.name!r} tested {pt.tested_reg!r} != value")
        cone = tuple(sorted(cset | (set(trace.extra_sites) & set(pt.prior))))
        full = set(cone) | {pt.finite_site}
        _req(set(pt.prior) == set(cone), f"Port {pt.name!r} prior {pt.prior} != cone {cone}")
        for lb, act in (("guard", pt.guard), ("status", pt.status), ("mask", pt.mask)):
            _req(set(act) == full, f"Port {pt.name!r} {lb} {act} != {sorted(full)}")
        sh = shape_type(shapes[pt.value_reg])
        st_l = ", ".join(_s(x) for x in (pt.prior, pt.guard, pt.status, pt.mask))
        pn, cn = f"port_{i}", f"cone_{i}"
        p_f = f"{fref(pt.value_reg)}, {fref(pt.tested_reg)}, ⟨{st_l}, ⟨{pt.finite_site}⟩⟩"
        defs.extend(
            (
                f"def {pn} : OutputPort finished {sh} := ⟨{p_f}⟩",
                f"def {cn} : List Site := {_s(cone)}",
            )
        )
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
            hk_a = f"kron_action_holds (M := machine) holds {_c(f'{kd}.check machine')}"
            proofs.append(f"  have {kid} := {hk_a} {hs_k[0]} {hs_k[1]} {hs_k[2]}")
            op_m = render_op_matrix(goal.operator)
            rhs_e = _in_mat(goal.in_rows, goal.cols, goal.operand_slot)
            concl = f"{pn}.Agrees {cn} obs ∧ ({ok_g} → {val_e} = ({op_m} * {rhs_e}))"
            b1 = f"    have hk := {kid}; simp only [{unfold}, {rw_in}] at hk"
            body, ok_v = [f"{b1}; dsimp only [toMat, {pn}]; exact hk"], "_"
        else:
            s_lines, pid, _ = emit_s(bundle.derivation, cn, "j")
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
        h_p = f"  have hPort_{i} := success_cone holds {_c(f'{pn}.check {cn}')} obs"
        o_l = f"{h_p}\n  have hOut_{i} : {concl} := by\n    refine ⟨hPort_{i}.1, fun {ok_v} => ?_⟩"
        proofs.append("\n".join([o_l, *body]))
        concls.append(f"({concl})")

    all_n = {k.name for k in trace.kernels} | {v.name for v in trace.views}
    leftover = sorted((all_n | {a.name for a in trace.steps}) - used)
    _req(not leftover, f"Unused/leftover trace entries not certified: {leftover}")
    sparts = [f"{fd}.sites" for fd in fac_defs.values()] + [
        f"{dd}.sites" for dd in diag_owner.values()
    ]
    p_s = ", ".join(f"port_{i}.gate.finite" for i in range(len(outputs)))
    e_s = ", ".join(f"⟨{s}⟩" for s in trace.extra_sites)
    sparts.append("[" + ", ".join(x for x in (e_s, p_s) if x) + "]")
    all_sites_expr = " ++ ".join(sparts)
    s_goals = [b.goal for b in outputs if isinstance(b.goal, (SolveGoal, SharedSolveGoal))]
    col_dims = {g.cols if isinstance(g, SolveGoal) else g.rhs_action.cols for g in s_goals}
    _req(len(col_dims) <= 1, "Solve outputs in one certificate must share column width")
    col_dim = next(iter(col_dims), None)
    params = ["(σ : Env (Val ℝ) startScope)", "(obs : Site → ℕ)"]
    if col_dim is not None:
        params.append(f"(j : Fin {col_dim})")
    params.extend(f"({k} : {v})" for k, v in (*wits.items(), *eyes.items(), *casts, *kerns))
    in_ids = sorted(set().union(*(goal_slots(b.goal) for b in outputs)))
    in_lines = [
        f"  have hIn{i} : program.run σ (s := {shape_type(shapes[f'in{i}'])}) {fref(f'in{i}')} = "
        f"rho σ (s := {shape_type(shapes[f'in{i}'])}) (reg inputs {i}) := rfl"
        for i in in_ids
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
    hdr = [header, "open Structax.IR.KroneckerPencil (Machine Cast View skip)", prog_src]
    mid = ["def machine : Machine startScope finished := ⟨program⟩", *defs]
    return (
        "\n\n".join([*hdr, *mid, f"def allSites : List Site := {all_sites_expr}", thm, audit])
        + "\n"
    )


VerificationResult = NamedTuple(
    "VerificationResult", [("ok", bool), ("returncode", int), ("stdout", str), ("stderr", str)]
)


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
    has_ok = all(s in res.stdout for s in ("ready with Lean", "certified with Lean"))
    ok = res.returncode == 0 and not res.stderr and has_ok
    return VerificationResult(ok, res.returncode, res.stdout, res.stderr)
